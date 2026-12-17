from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import wraps
import threading
from typing import Any

import numpy as np
import torch

from guipilot.actions import GuiActionDecodeConfig, GuiActionDecodeResult, GuiActionTokenController
from guipilot.capture.preprocess import rgb_frames_to_yuv420_history_clips, rgb_to_yuv420_6ch
from guipilot.capture.preprocess import rgb_frame_to_qwen_native_image_features
from guipilot.executor.plan import ControlPlanScheduler, ActionPlanCancelled
from guipilot.inference.prompt import (
  GuiConversationHistoryTurn,
  GuiPrompt,
  build_gui_prompt,
  build_qwen_gui_conversation_prompt,
)
from guipilot.inference.conversation import encode_raw_text
from guipilot.inference.qwen_action import INTENTION_MODES, generate_gui_action_from_prompt
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.inference.conversation import history_turn_ids, system_message_ids, task_message_ids
from guipilot.model_training_mode import JOINT, history_images_enabled, normalize_training_mode
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation
from guipilot.inference.native_action import NativeActionDecodeResult, generate_native_action_from_prompt


@dataclass(frozen=True, slots=True)
class GuiAgentRuntimeConfig:
  # task_token_ids 是本轮 agent 循环固定保留的用户任务 token。
  task_token_ids: tuple[int, ...]

  # visual_memory_slots 是 openpilot_like 历史视觉槽位数量。
  visual_memory_slots: int = 2

  # max_action_history_tokens 限制历史 action token 长度，避免上下文无限增长。
  max_action_history_tokens: int = 512

  # include_current_image_block 控制 prompt 是否包含当前 Qwen 原生视觉块。
  include_current_image_block: bool = True

  # device 是模型推理和张量构造目标设备。
  device: str | torch.device = "cpu"

  # decode_config 控制 GUI action token 的生成长度、终止符等解码参数。
  decode_config: GuiActionDecodeConfig | None = None

  # Text-mode runtime uses the production Qwen role/tool-response conversation protocol.
  tokenizer: Any | None = None
  system_prompt: str = ""
  task_text: str = ""
  use_incremental_cache: bool = True
  token_schema: GuiTokenSchema = GuiTokenSchema()
  intention_mode: str = "disabled"
  max_intention_tokens: int = 64
  max_history_prefix_tokens: int = 32768
  action_protocol: dict[str, Any] | None = None
  training_mode: str | None = None
  action_representation: str | None = None
  max_native_new_tokens: int = 2048

  @classmethod
  def from_sequences(
    cls,
    *,
    task_token_ids: Sequence[int],
    visual_memory_slots: int = 2,
    max_action_history_tokens: int = 512,
    include_current_image_block: bool = True,
    device: str | torch.device = "cpu",
    decode_config: GuiActionDecodeConfig | None = None,
    training_mode: str | None = None,
    action_representation: str | None = None,
    max_native_new_tokens: int = 2048,
  ) -> "GuiAgentRuntimeConfig":
    # task_token_ids 从任意 Sequence 规范化为不可变 tuple，便于配置对象复用。
    task = tuple(_validate_non_negative_int(token_id, f"task_token_ids[{index}]") for index, token_id in enumerate(task_token_ids))
    # 推理任务不能为空，否则模型不知道本轮 GUI 操作目标。
    if not task:
      raise ValueError("task_token_ids cannot be empty")
    # 至少需要一个视觉 memory 槽位，才能形成历史视觉上下文。
    if visual_memory_slots <= 0:
      raise ValueError("visual_memory_slots must be positive")
    # action history 上限允许为 0，表示完全不保留动作历史。
    if max_action_history_tokens < 0:
      raise ValueError("max_action_history_tokens cannot be negative")
    # 返回冻结配置，运行时不在 step 内修改这些参数。
    return cls(
      task_token_ids=task,
      visual_memory_slots=visual_memory_slots,
      max_action_history_tokens=max_action_history_tokens,
      include_current_image_block=include_current_image_block,
      device=device,
      decode_config=decode_config,
      training_mode=None if training_mode is None else normalize_training_mode(training_mode),
      action_representation=None if action_representation is None else normalize_action_representation(action_representation),
      max_native_new_tokens=max_native_new_tokens,
    )

  @classmethod
  def from_text(
    cls,
    *,
    tokenizer: Any,
    system_prompt: str,
    task_text: str,
    visual_memory_slots: int = 2,
    max_action_history_tokens: int = 512,
    device: str | torch.device = "cpu",
    decode_config: GuiActionDecodeConfig | None = None,
    use_incremental_cache: bool = True,
    token_schema: GuiTokenSchema | None = None,
    intention_mode: str = "optional",
    max_intention_tokens: int = 64,
    max_history_prefix_tokens: int = 32768,
    action_protocol=None,
    training_mode: str | None = None,
    action_representation: str | None = None,
    max_native_new_tokens: int = 2048,
  ) -> "GuiAgentRuntimeConfig":
    system = str(system_prompt).strip()
    task = str(task_text).strip()
    if not system:
      raise ValueError("system_prompt cannot be empty")
    if not task:
      raise ValueError("task_text cannot be empty")
    if visual_memory_slots <= 0:
      raise ValueError("visual_memory_slots must be positive")
    if max_action_history_tokens < 0:
      raise ValueError("max_action_history_tokens cannot be negative")
    if intention_mode not in INTENTION_MODES:
      raise ValueError(f"intention_mode must be one of {tuple(sorted(INTENTION_MODES))}")
    if isinstance(max_intention_tokens, bool) or not isinstance(max_intention_tokens, int) or max_intention_tokens < 0:
      raise ValueError("max_intention_tokens must be a non-negative integer")
    if type(max_history_prefix_tokens) is not int or max_history_prefix_tokens <= 0:
      raise ValueError("max_history_prefix_tokens must be a positive integer")
    return cls(
      task_token_ids=(1,),
      visual_memory_slots=visual_memory_slots,
      max_action_history_tokens=max_action_history_tokens,
      include_current_image_block=True,
      device=device,
      decode_config=decode_config,
      tokenizer=tokenizer,
      system_prompt=system,
      task_text=task,
      use_incremental_cache=use_incremental_cache,
      token_schema=token_schema or GuiTokenSchema(),
      intention_mode=intention_mode,
      max_intention_tokens=max_intention_tokens,
      max_history_prefix_tokens=max_history_prefix_tokens,
      action_protocol=action_protocol,
      training_mode=None if training_mode is None else normalize_training_mode(training_mode),
      action_representation=None if action_representation is None else normalize_action_representation(action_representation),
      max_native_new_tokens=max_native_new_tokens,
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
  action_result: GuiActionDecodeResult | NativeActionDecodeResult

  # events 是 executor 执行动作后回传的外部事件日志。
  events: tuple[str, ...]

  # action_history_token_count_before/after 用于观察本步动作历史增长和裁剪情况。
  action_history_token_count_before: int
  action_history_token_count_after: int

  inference_elapsed_ms: float = 0.0
  scheduled_wait_ms: float = 0.0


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
    self._transition_clips: deque[np.ndarray] = deque(maxlen=slots)

  def append(self, rgb_frame: np.ndarray, *, frame_index: int) -> None:
    # 先校验 RGB 帧形状和偶数尺寸，保证 YUV420 转换可用。
    frame = _validate_rgb_frame(rgb_frame)
    # copy 后写入 buffer，运行时不依赖调用方持有的 numpy 内存。
    self._frames.append(frame.copy())
    self._frame_indices.append(frame_index)

  def clips_and_frame_indices(self, *, pad_to_slots: bool = True) -> tuple[torch.Tensor, tuple[int, ...]]:
    if self._transition_clips:
      return torch.from_numpy(np.stack(tuple(self._transition_clips))).unsqueeze(0), tuple(self._frame_indices)
    # 至少要有一帧才能构造历史视觉输入。
    if not self._frames:
      raise ValueError("visual memory buffer is empty")
    # 转成 list 便于在前侧补齐不足的历史槽位。
    frames = list(self._frames)
    frame_indices = list(self._frame_indices)
    # 启动初期历史不足 slots 时，复制最早帧到左侧，使模型始终看到固定槽位数。
    while pad_to_slots and len(frames) < self.slots:
      frames.insert(0, frames[0])
      frame_indices.insert(0, frame_indices[0])
    # Each image independently yields C6, then add the batch axis.
    clips = rgb_frames_to_yuv420_history_clips(frames)
    # frame_indices 与 clips 的 M 维一一对应，无需再包装成单字段对象。
    return torch.from_numpy(clips).unsqueeze(0), tuple(frame_indices)

  def append_transition(self, start: np.ndarray, end: np.ndarray, *, frame_index: int) -> None:
    start, end = _validate_rgb_frame(start), _validate_rgb_frame(end)
    if start.shape != end.shape:
      raise ValueError("completed transition frame sizes must match")
    # B only closes the causal A→B transition. The memory token contains A
    # alone, even after Compact; B must not be mixed into this token.
    clip = rgb_to_yuv420_6ch(start)
    self._transition_clips.append(clip)
    self._frame_indices.append(frame_index)

  def drop_oldest(self) -> None:
    if self._transition_clips:
      self._transition_clips.popleft()
      self._frame_indices.popleft()
      return
    if self._frames:
      self._frames.popleft()
      self._frame_indices.popleft()


class GuiAgentRuntime:
  def __init__(
    self,
    *,
    model: Any,
    executor: Any,
    controller: GuiActionTokenController | None = None,
    config: GuiAgentRuntimeConfig,
    scheduler: ControlPlanScheduler | None = None,
    before_dispatch=None,
    on_logits=None,
    on_native_token=None,
  ):
    # model 是可调用推理模型，通常是 GuiVLARuntimeModel 或测试脚本模型。
    self.model = model

    # executor 负责把解码后的控制动作真正发往 GUI/测试环境。
    self.executor = executor

    # controller 负责把 GUI action token 序列解析成控制计划。
    self.controller = controller or GuiActionTokenController()

    # config 固定本运行时的任务、历史窗口、设备和解码参数。
    self.config = config
    saved_representation = getattr(model, "action_representation", None)
    if saved_representation is None:
      saved_representation = getattr(getattr(getattr(model, "model", model), "config", None), "action_representation", None)
    if saved_representation is not None:
      saved_representation = normalize_action_representation(saved_representation)
      if config.action_representation is not None and config.action_representation != saved_representation:
        raise ValueError("runtime action representation disagrees with the saved model")
    self.action_representation = saved_representation or config.action_representation or GUI_TOKENS_V1
    if self.action_representation == NATIVE_TEXT_V1:
      if config.tokenizer is None:
        raise ValueError("native_text_v1 inference requires the unchanged native tokenizer")
      if type(config.max_native_new_tokens) is not int or not 1 <= config.max_native_new_tokens <= 16384:
        raise ValueError("max_native_new_tokens must be in [1,16384]")
    saved_mode = getattr(model, "training_mode", None)
    if saved_mode is None:
      owner = getattr(model, "model", model)
      saved_mode = getattr(getattr(owner, "config", None), "training_mode", None)
    if saved_mode is not None:
      saved_mode = normalize_training_mode(saved_mode)
      if config.training_mode is not None and normalize_training_mode(config.training_mode) != saved_mode:
        raise ValueError("runtime training_mode disagrees with the saved model")
    self.training_mode = normalize_training_mode(saved_mode or config.training_mode or JOINT)
    self.history_images_enabled = history_images_enabled(self.training_mode)
    from guipilot.action_protocol import ActionProtocol
    configured_protocol = config.action_protocol
    if isinstance(configured_protocol, ActionProtocol):
      configured_protocol = configured_protocol.to_dict()
    if configured_protocol is not None:
      configured_protocol = ActionProtocol.from_dict(configured_protocol).to_dict()
    if hasattr(model, "action_protocol"):
      saved_protocol = model.action_protocol
      if isinstance(saved_protocol, ActionProtocol):
        saved_protocol = saved_protocol.to_dict()
      if saved_protocol is not None:
        saved_protocol = ActionProtocol.from_dict(saved_protocol).to_dict()
      if configured_protocol is not None and configured_protocol != saved_protocol:
        raise ValueError("runtime action protocol disagrees with the model checkpoint")
      self.action_protocol = saved_protocol
    else:
      self.action_protocol = configured_protocol
    if (self.action_representation == GUI_TOKENS_V1 and config.tokenizer is not None and getattr(model, "train_start_tokens", True) is False
        and config.intention_mode == "optional"):
      raise ValueError("This checkpoint did not train start tokens; select direct action or required intention")
    self.scheduler = scheduler or ControlPlanScheduler()
    self.before_dispatch = before_dispatch
    self.on_logits = on_logits
    self.on_native_token = on_native_token

    # visual_memory 保存最近帧，并在每步生成 openpilot_like 历史视觉输入。
    self.visual_memory = (GuiVisualMemoryBuffer(
      config.visual_memory_slots if config.tokenizer is None else config.max_history_prefix_tokens)
      if self.history_images_enabled else None)
    self._pending_transition: tuple[np.ndarray | None, tuple[int, ...], int] | None = None

    # action_history_token_ids 保存此前模型输出过的 GUI action token。
    self.action_history_token_ids: list[int] = []
    self.history_turns: deque[GuiConversationHistoryTurn] = deque()

    # step_index 作为帧序号递增，也写入视觉 memory side metadata。
    self.step_index = 0

  def step(
    self,
    rgb_frame: np.ndarray,
    *,
    cancel_event: threading.Event | None = None,
    observation_started_at: float | None = None,
  ) -> GuiAgentStepResult:
    watchdog = None
    try:
      create_watchdog = getattr(self.executor, "create_window_watchdog", None)
      if create_watchdog is not None:
        watchdog = create_watchdog(cancel_event)
        if watchdog is not None:
          watchdog.start()
      return self._step_impl(rgb_frame, cancel_event=cancel_event,
                             observation_started_at=observation_started_at, watchdog=watchdog)
    except BaseException:
      self.executor.release_all_best_effort()
      raise
    finally:
      if watchdog is not None:
        watchdog.close()

  def _step_impl(
    self, rgb_frame: np.ndarray, *, cancel_event: threading.Event | None,
    observation_started_at: float | None, watchdog,
  ) -> GuiAgentStepResult:
    observation_started_at = (
      self.scheduler.now()
      if observation_started_at is None
      else float(observation_started_at)
    )
    frame = _validate_rgb_frame(rgb_frame)
    assert_safe_target = getattr(self.executor, "assert_safe_target", None)
    if assert_safe_target is not None:
      assert_safe_target()

    native = None
    if self.config.tokenizer is not None:
      if self._pending_transition is not None:
        start, assistant_ids, source_frame_index = self._pending_transition
        self._append_completed_transition(start, frame, assistant_ids, source_frame_index=source_frame_index)
        self._pending_transition = None
      self._compact_history_prefix()
      native = rgb_frame_to_qwen_native_image_features(
        frame, image_token_id=self.config.token_schema.image_pad_id)

    # Only completed prior observations enter compressed history; the current frame stays native.
    history_clips = None
    visual_frame_indices: tuple[int, ...] = ()
    if self.config.tokenizer is None and self.history_images_enabled:
      # Legacy token-only tests historically treated the current frame as a padded memory clip.
      assert self.visual_memory is not None
      self.visual_memory.append(frame, frame_index=self.step_index)
      history_clips, visual_frame_indices = self.visual_memory.clips_and_frame_indices()
    elif self.history_turns and self.history_images_enabled:
      assert self.visual_memory is not None
      history_clips, visual_frame_indices = self.visual_memory.clips_and_frame_indices(pad_to_slots=False)

    # 记录本步之前的动作历史长度，便于结果和测试校验。
    history_before = len(self.action_history_token_ids)

    model_kwargs: dict[str, Any] | None = None
    mm_token_type_ids = None
    if self.config.tokenizer is not None:
      assert native is not None
      prompt = build_qwen_gui_conversation_prompt(
        tokenizer=self.config.tokenizer,
        system_prompt=self.config.system_prompt,
        task_text=self.config.task_text,
        history_turns=tuple(self.history_turns),
        current_image_token_count=native.image_token_count,
        token_schema=self.config.token_schema,
        action_protocol=self.action_protocol,
        include_history_visual_memory=self.history_images_enabled,
        action_representation=self.action_representation,
      )
      mm_token_type_ids = torch.zeros((1, len(prompt.token_ids)), dtype=torch.int32)
      mm_token_type_ids[
        0,
        torch.tensor(prompt.token_ids) == self.config.token_schema.image_pad_id,
      ] = 1
      model_kwargs = {
        "pixel_values": torch.from_numpy(native.pixel_values),
        "image_grid_thw": torch.from_numpy(native.image_grid_thw).view(1, 3),
      }
    else:
      # Backward-compatible token-only test path.
      prompt = build_gui_prompt(
        task_token_ids=self.config.task_token_ids,
        visual_memory_frame_indices=visual_frame_indices,
        action_history_token_ids=tuple(self.action_history_token_ids),
        include_current_image_block=self.config.include_current_image_block,
      )

    @wraps(self.model)
    def interruptible_model(**kwargs):
      # An in-flight device kernel cannot be preempted here, but Stop/focus
      # loss must prevent the NEXT token call rather than waiting for the plan.
      if cancel_event is not None and cancel_event.is_set():
        raise ActionPlanCancelled("GUI model generation was cancelled")
      if watchdog is not None:
        watchdog.raise_if_failed()
      outputs = self.model(**kwargs)
      if self.on_logits is not None:
        self.on_logits(outputs, kwargs)
      return outputs

    interruptible_model.supports_cpu_history_clips = getattr(self.model, "supports_cpu_history_clips", False)
    interruptible_model.train_start_tokens = getattr(self.model, "train_start_tokens", True)
    try:
      # 调用模型生成 GUI action token，并解码为控制计划。
      generator = (generate_native_action_from_prompt if self.action_representation == NATIVE_TEXT_V1
                   else generate_gui_action_from_prompt)
      extras = ({"tokenizer": self.config.tokenizer, "max_new_tokens": self.config.max_native_new_tokens,
                 "schema": self.config.token_schema} if self.action_representation == NATIVE_TEXT_V1 else {
        "intention_separator_token_ids": (() if self.config.tokenizer is None
                                         else encode_raw_text(self.config.tokenizer, "\n"))})
      if self.action_representation == NATIVE_TEXT_V1 and self.on_native_token is not None:
        extras["on_token"] = self.on_native_token
      action_result = generator(
        interruptible_model,
        prompt,
        history_clips=history_clips,
        model_kwargs=model_kwargs,
        mm_token_type_ids=mm_token_type_ids,
        decode_config=self.config.decode_config,
        controller=self.controller,
        device=self.config.device,
        use_incremental_cache=self.config.use_incremental_cache,
        intention_mode=self.config.intention_mode,
        max_intention_tokens=self.config.max_intention_tokens,
        **extras,
      )
      if watchdog is not None:
        watchdog.raise_if_failed()
    except BaseException:
      self.executor.release_all_best_effort()
      raise

    if self.before_dispatch is not None:
      self.before_dispatch(action_result)
    execution = self.scheduler.execute_plan(
      self.executor,
      action_result.controls,
      observation_started_at=observation_started_at,
      cancel_event=cancel_event,
    )
    events = execution.events

    if self.config.tokenizer is None:
      self._append_action_history(action_result.token_ids)
    else:
      assistant_ids = tuple(int(value) for value in action_result.token_ids)
      if assistant_ids and assistant_ids[-1] == self.config.token_schema.im_end_id:
        assistant_ids = assistant_ids[:-1]
      # The result image does not exist until the NEXT real observation. Do
      # not archive a fabricated (current,current) completed transition now.
      self._pending_transition = (frame.copy() if self.history_images_enabled else None, assistant_ids, self.step_index)

    # StepResult 汇总本步 prompt、视觉输入形状、动作结果和历史长度变化。
    result = GuiAgentStepResult(
      step_index=self.step_index,
      prompt=prompt,
      history_clips_shape=() if history_clips is None else tuple(history_clips.shape),
      action_result=action_result,
      events=events,
      action_history_token_count_before=history_before,
      action_history_token_count_after=len(self.action_history_token_ids),
      inference_elapsed_ms=execution.inference_elapsed_ms,
      scheduled_wait_ms=execution.waited_ms,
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

  def _append_completed_transition(self, start: np.ndarray | None, end: np.ndarray,
                                   token_ids: Sequence[int], *, source_frame_index: int) -> None:
    assistant_ids = tuple(int(token_id) for token_id in token_ids)
    if self.history_images_enabled:
      if start is None or self.visual_memory is None:
        raise RuntimeError("historical image mode has no pending source image")
      self.visual_memory.append_transition(start, end, frame_index=source_frame_index)
    self.history_turns.append(
      GuiConversationHistoryTurn(
        frame_index=source_frame_index,
        assistant_token_ids=assistant_ids,
      )
    )
    self.action_history_token_ids.extend(assistant_ids)

  def _compact_history_prefix(self) -> None:
    tokenizer = self.config.tokenizer
    schema = self.config.token_schema
    common = {"action_representation": self.action_representation} if self.action_representation == NATIVE_TEXT_V1 else {}
    fixed = len(system_message_ids(tokenizer, self.config.system_prompt, schema=schema,
                                  protocol=self.action_protocol)) + len(
      task_message_ids(tokenizer, self.config.task_text, schema=schema, **common))
    cap = self.config.max_history_prefix_tokens
    if fixed > cap:
      raise ValueError("system and current task exceed the history-prefix budget")
    lengths = [len(history_turn_ids(tokenizer, assistant_token_ids=turn.assistant_token_ids,
                                   schema=schema, include_visual_memory=self.history_images_enabled, **common))
               for turn in self.history_turns]
    if fixed + sum(lengths) <= cap:
      return
    budget = min(int(cap * 0.3), cap - fixed)
    keep, used = 0, 0
    for length in reversed(lengths):
      if used + length > budget:
        break
      used += length
      keep += 1
    while len(self.history_turns) > keep:
      removed = self.history_turns.popleft()
      del self.action_history_token_ids[:len(removed.assistant_token_ids)]
      if self.visual_memory is not None:
        self.visual_memory.drop_oldest()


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
