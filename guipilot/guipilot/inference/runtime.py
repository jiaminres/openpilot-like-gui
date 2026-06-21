from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from guipilot.actions import GuiActionDecodeConfig, GuiActionDecodeResult, GuiActionTokenController
from guipilot.capture.preprocess import rgb_frames_to_yuv420_history_clips
from guipilot.inference.prompt import GuiPrompt, GuiVisualMemorySlot, build_gui_prompt
from guipilot.inference.qwen_action import generate_gui_action_from_prompt


@dataclass(frozen=True, slots=True)
class GuiAgentRuntimeConfig:
  # task_token_ids 是本轮 agent 循环固定保留的用户任务 token。
  task_token_ids: tuple[int, ...]

  # visual_memory_slots 是 openpilot_like 历史视觉槽位数量。
  visual_memory_slots: int = 2

  # dt_ms 是相邻历史帧默认时间间隔，用于 prompt token 和 bridge side metadata。
  dt_ms: int = 50

  # max_action_history_tokens 限制历史 action token 长度，避免上下文无限增长。
  max_action_history_tokens: int = 512

  # include_current_image_block 控制 prompt 是否包含当前 Qwen 原生视觉块。
  include_current_image_block: bool = True

  # device 是模型推理和张量构造目标设备。
  device: str | torch.device = "cpu"

  # decode_config 控制 GUI action token 的生成长度、终止符等解码参数。
  decode_config: GuiActionDecodeConfig | None = None

  @classmethod
  def from_sequences(
    cls,
    *,
    task_token_ids: Sequence[int],
    visual_memory_slots: int = 2,
    dt_ms: int = 50,
    max_action_history_tokens: int = 512,
    include_current_image_block: bool = True,
    device: str | torch.device = "cpu",
    decode_config: GuiActionDecodeConfig | None = None,
  ) -> "GuiAgentRuntimeConfig":
    # task_token_ids 从任意 Sequence 规范化为不可变 tuple，便于配置对象复用。
    task = tuple(_validate_non_negative_int(token_id, f"task_token_ids[{index}]") for index, token_id in enumerate(task_token_ids))
    # 推理任务不能为空，否则模型不知道本轮 GUI 操作目标。
    if not task:
      raise ValueError("task_token_ids cannot be empty")
    # 至少需要一个视觉 memory 槽位，才能形成历史视觉上下文。
    if visual_memory_slots <= 0:
      raise ValueError("visual_memory_slots must be positive")
    # 时间间隔必须为正，后续会离散化为 dt bucket。
    if dt_ms <= 0:
      raise ValueError("dt_ms must be positive")
    # action history 上限允许为 0，表示完全不保留动作历史。
    if max_action_history_tokens < 0:
      raise ValueError("max_action_history_tokens cannot be negative")
    # 返回冻结配置，运行时不在 step 内修改这些参数。
    return cls(
      task_token_ids=task,
      visual_memory_slots=visual_memory_slots,
      dt_ms=dt_ms,
      max_action_history_tokens=max_action_history_tokens,
      include_current_image_block=include_current_image_block,
      device=device,
      decode_config=decode_config,
    )


@dataclass(frozen=True, slots=True)
class GuiAgentStepResult:
  # step_index 是当前推理循环的帧序号。
  step_index: int

  # prompt 保存本步实际输入模型的结构化 token 序列。
  prompt: GuiPrompt

  # history_clips_shape 记录送入 openpilot_like 历史视觉编码器的 clip 张量形状。
  history_clips_shape: tuple[int, ...]

  # action_result 是模型输出 token 解码后的控制计划。
  action_result: GuiActionDecodeResult

  # events 是 executor 执行动作后回传的外部事件日志。
  events: tuple[str, ...]

  # action_history_token_count_before/after 用于观察本步动作历史增长和裁剪情况。
  action_history_token_count_before: int
  action_history_token_count_after: int


class GuiVisualMemoryBuffer:
  def __init__(self, slots: int):
    # slots 必须为正，因为 deque(maxlen=0) 会丢弃所有历史帧。
    if slots <= 0:
      raise ValueError("slots must be positive")
    # slots 是固定历史窗口长度。
    self.slots = slots

    # _frames 保存最近 slots 张 RGB 帧，append 时复制，避免外部数组后续被改写。
    self._frames: deque[np.ndarray] = deque(maxlen=slots)

    # _frame_indices 与 _frames 对齐，记录原始流里的帧序号。
    self._frame_indices: deque[int] = deque(maxlen=slots)

  def append(self, rgb_frame: np.ndarray, *, frame_index: int) -> None:
    # 先校验 RGB 帧形状和偶数尺寸，保证 YUV420 转换可用。
    frame = _validate_rgb_frame(rgb_frame)
    # copy 后写入 buffer，运行时不依赖调用方持有的 numpy 内存。
    self._frames.append(frame.copy())
    self._frame_indices.append(frame_index)

  def clips_and_slots(self, *, dt_ms: int) -> tuple[torch.Tensor, tuple[GuiVisualMemorySlot, ...]]:
    # 至少要有一帧才能构造历史视觉输入。
    if not self._frames:
      raise ValueError("visual memory buffer is empty")
    # 转成 list 便于在前侧补齐不足的历史槽位。
    frames = list(self._frames)
    frame_indices = list(self._frame_indices)
    # 启动初期历史不足 slots 时，复制最早帧到左侧，使模型始终看到固定槽位数。
    while len(frames) < self.slots:
      frames.insert(0, frames[0])
      frame_indices.insert(0, frame_indices[0])
    # 输出 clips: [M, 12, H/2, W/2]，随后补 batch 维得到 [1, M, 12, H/2, W/2]。
    clips = rgb_frames_to_yuv420_history_clips(frames)
    # slots 元数据与 clips 的 M 维一一对应。
    slots = tuple(GuiVisualMemorySlot(dt_ms=dt_ms, frame_index=index) for index in frame_indices)
    return torch.from_numpy(clips).unsqueeze(0), slots


class GuiAgentRuntime:
  def __init__(
    self,
    *,
    model: Any,
    executor: Any,
    controller: GuiActionTokenController | None = None,
    config: GuiAgentRuntimeConfig,
  ):
    # model 是可调用推理模型，通常是 GuiVLARuntimeModel 或测试脚本模型。
    self.model = model

    # executor 负责把解码后的控制动作真正发往 GUI/测试环境。
    self.executor = executor

    # controller 负责把 GUI action token 序列解析成控制计划。
    self.controller = controller or GuiActionTokenController()

    # config 固定本运行时的任务、历史窗口、设备和解码参数。
    self.config = config

    # visual_memory 保存最近帧，并在每步生成 openpilot_like 历史视觉输入。
    self.visual_memory = GuiVisualMemoryBuffer(config.visual_memory_slots)

    # action_history_token_ids 保存此前模型输出过的 GUI action token。
    self.action_history_token_ids: list[int] = []

    # step_index 作为帧序号递增，也写入视觉 memory side metadata。
    self.step_index = 0

  def step(self, rgb_frame: np.ndarray) -> GuiAgentStepResult:
    # 当前帧先进入历史 buffer；本步 prompt 会使用包含当前帧在内的最近历史。
    self.visual_memory.append(rgb_frame, frame_index=self.step_index)

    # history_clips 是 openpilot_like 历史视觉输入，visual_slots 是对应帧序号和 dt 元数据。
    history_clips, visual_slots = self.visual_memory.clips_and_slots(dt_ms=self.config.dt_ms)

    # 记录本步之前的动作历史长度，便于结果和测试校验。
    history_before = len(self.action_history_token_ids)

    # 构造结构化 prompt：任务 + 历史视觉 pad + 可选当前图像块 + 历史动作。
    prompt = build_gui_prompt(
      task_token_ids=self.config.task_token_ids,
      visual_memory_slots=visual_slots,
      action_history_token_ids=tuple(self.action_history_token_ids),
      include_current_image_block=self.config.include_current_image_block,
    )

    # 调用模型生成 GUI action token，并解码为控制计划。
    action_result = generate_gui_action_from_prompt(
      self.model,
      prompt,
      history_clips=history_clips,
      decode_config=self.config.decode_config,
      controller=self.controller,
      device=self.config.device,
    )

    # 逐条执行控制计划；executor 内部决定是真实鼠标键盘还是测试替身。
    for control in action_result.control_plan.controls:
      self.executor.execute(control)

    # drain 读取本步执行产生的事件，避免事件在 executor 中无限堆积。
    events = tuple(self.executor.drain())

    # 模型输出的 action token 进入历史上下文，供下一步推理使用。
    self._append_action_history(action_result.token_ids)

    # StepResult 汇总本步 prompt、视觉输入形状、动作结果和历史长度变化。
    result = GuiAgentStepResult(
      step_index=self.step_index,
      prompt=prompt,
      history_clips_shape=tuple(history_clips.shape),
      action_result=action_result,
      events=events,
      action_history_token_count_before=history_before,
      action_history_token_count_after=len(self.action_history_token_ids),
    )
    # step_index 在结果创建后递增，保证结果中的 index 对应本次输入帧。
    self.step_index += 1
    return result

  def _append_action_history(self, token_ids: Sequence[int]) -> None:
    # 上限为 0 时彻底禁用动作历史。
    if self.config.max_action_history_tokens == 0:
      return
    # token_ids 统一转 int，兼容 numpy/torch 标量。
    self.action_history_token_ids.extend(int(token_id) for token_id in token_ids)
    # overflow 表示超出 max_action_history_tokens 的左侧旧 token 数量。
    overflow = len(self.action_history_token_ids) - self.config.max_action_history_tokens
    if overflow > 0:
      # 只裁剪最旧的动作历史，保留最近模型输出。
      del self.action_history_token_ids[:overflow]


def _validate_rgb_frame(rgb_frame: np.ndarray) -> np.ndarray:
  # np.asarray 允许调用方传入兼容 array-like，同时不强制 copy。
  frame = np.asarray(rgb_frame)
  # RGB 帧必须是 H x W x 3，最后一维固定三个颜色通道。
  if frame.ndim != 3 or frame.shape[2] != 3:
    raise ValueError("rgb_frame must have shape H x W x 3")
  # YUV420 下采样要求高宽为偶数。
  if frame.shape[0] % 2 or frame.shape[1] % 2:
    raise ValueError("rgb_frame height and width must be even")
  return frame


def _validate_non_negative_int(value: int, name: str) -> int:
  # bool 不是合法 token id，避免 True 被当成 1。
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"{name} must be an integer")
  # token id 和计数类配置均不能为负。
  if value < 0:
    raise ValueError(f"{name} must be non-negative")
  return int(value)
