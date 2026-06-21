from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel, GuiVLAModelConfig
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, gui_token_id
from guipilot.training import (
  TrainingScheduleConfig,
  build_qwen_safetensors_resident_manager,
  load_qwen_non_backbone_resident,
)


# SCRIPTED_ACTION_OFFSETS 是测试/演示模型循环输出的 GUI token offset 序列。
SCRIPTED_ACTION_OFFSETS: tuple[int, ...] = (4399, 34, 15, 18, 2217 + 520, 3241 + 512, 21)


@dataclass(frozen=True, slots=True)
class RuntimeModelHandle:
  # name 记录当前 runtime model 类型，例如 scripted 或 gui-vla。
  name: str

  # model 是真实可调用对象，签名需兼容 QwenActionLogitsProvider。
  model: Any

  # device 是该模型期望输入张量所在设备。
  device: str

  # expected_rgb_width/height 用于 live runtime 校验输入帧尺寸。
  expected_rgb_width: int | None = None
  expected_rgb_height: int | None = None

  @property
  def call_count(self) -> int | None:
    # scripted 和 gui-vla 都暴露 call_count；其它模型可不提供。
    return getattr(self.model, "call_count", None)

  @property
  def last_history_shape(self):
    # 测试用：查看最近一次传入模型的历史视觉张量形状。
    return getattr(self.model, "last_history_shape", None)

  @property
  def last_frame_indices(self):
    # 测试用：查看最近一次传入模型的 frame_indices。
    return getattr(self.model, "last_frame_indices", None)

  @property
  def last_dt_buckets(self):
    # 测试用：查看最近一次传入模型的 dt_buckets。
    return getattr(self.model, "last_dt_buckets", None)

  def close(self) -> None:
    # 生产模型持有 resident manager，需要显式 close；脚本模型没有 close 时直接跳过。
    close = getattr(self.model, "close", None)
    if close is not None:
      close()


def build_runtime_model(
  name: str,
  *,
  steps: int,
  device: str = "cpu",
  checkpoint_path: str | Path | None = None,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  qwen_resident_chunk_layers: int = 6,
  cuda_safety_margin_gb: float = 5.0,
) -> RuntimeModelHandle:
  # 生产 runtime 暂不允许外部 checkpoint_path 注入，避免旧 checkpoint 语义混入当前路径。
  if checkpoint_path is not None:
    raise ValueError("checkpoint_path is not supported by production runtime models")

  # scripted 是确定性测试模型，不加载 Qwen 权重。
  if name == "scripted":
    model = ScriptedRuntimeModel(list(SCRIPTED_ACTION_OFFSETS) * max(1, steps))
    return RuntimeModelHandle(name=name, model=model, device="cpu")

  # gui-vla 是真实生产推理模型，使用 resident manager 按需加载 Qwen 主干参数。
  if name == "gui-vla":
    model = GuiVLARuntimeModel(
      model_path=model_path,
      device=device,
      qwen_resident_chunk_layers=qwen_resident_chunk_layers,
      cuda_safety_margin_gb=cuda_safety_margin_gb,
    )
    # vision 配置决定 live 输入尺寸；当前预处理期望录制区域按 2x 缩放到模型输入。
    vision = GuiVLAModelConfig().vision
    return RuntimeModelHandle(
      name=name,
      model=model,
      device=model.device,
      expected_rgb_width=vision.image_width * 2,
      expected_rgb_height=vision.image_height * 2,
    )

  # 其它名称不是当前 runtime 支持的生产入口。
  raise ValueError(f"Unsupported runtime model: {name}")


class ScriptedRuntimeModel:
  def __init__(self, best_offsets: list[int]):
    # best_offsets 是每次调用时写入最高 logit 的 GUI token offset 列表。
    self.best_offsets = best_offsets

    # call_index 指向下一次调用应输出的 token。
    self.call_index = 0

    # 以下 last_* 字段仅供测试确认 runtime 是否传递了视觉 memory side metadata。
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None

  @property
  def call_count(self) -> int:
    # call_index 正好等于模型已经被调用的次数。
    return self.call_index

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices, dt_buckets):
    # 解码器每步只需要最后一个 token 的 logits。
    if logits_to_keep != 1:
      raise ValueError("ScriptedRuntimeModel expects logits_to_keep=1")

    # attention_mask 与 input_ids 必须逐 token 对齐。
    if attention_mask.shape != input_ids.shape:
      raise ValueError("attention_mask must match input_ids shape")

    # 记录传入的视觉历史和 side metadata，供测试断言。
    self.last_history_shape = list(history_clips.shape)
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist()

    # logits 形状为 [B=1, logits_to_keep=1, vocab]，默认全低分。
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32, device=input_ids.device)

    # 当前 scripted token 的 logit 置高，使 greedy 解码稳定选择它。
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0

    # 下次调用输出下一个 scripted token。
    self.call_index += 1
    return SimpleNamespace(logits=logits)


class GuiVLARuntimeModel:
  def __init__(
    self,
    *,
    model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    qwen_resident_chunk_layers: int = 6,
    cuda_safety_margin_gb: float = 5.0,
  ) -> None:
    # resident chunk 层数必须为正，推理时至少要能 materialize 一层 Qwen 主干。
    if qwen_resident_chunk_layers <= 0:
      raise ValueError("qwen_resident_chunk_layers must be positive")

    # model_path 指向本地 Qwen3.6 模型目录。
    self.model_path = Path(model_path)

    # device 先解析为实际可用 torch.device；不可用 CUDA 会降到 CPU。
    self.device = str(_resolve_device(device))
    self.torch_device = torch.device(self.device)

    # dtype 控制 resident 权重加载到设备后的计算精度。
    self.dtype = dtype

    # call_count 记录模型调用次数，用于 runtime 监控和测试。
    self.call_count = 0

    # last_* 字段记录最近一次调用的视觉 metadata。
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None

    # _closed 防止 close 后继续使用已释放 resident manager。
    self._closed = False

    # safety_margin_bytes 传给 resident 加载路径，避免一次 materialize 占满显存。
    safety_margin_bytes = int(cuda_safety_margin_gb * 1024**3)

    # 构造 meta 模型骨架，真实权重由 resident manager 和非主干加载器填充。
    self.model = GuiVLAModel.from_config_on_meta(
      model_path=self.model_path,
    )

    # 非主干参数常驻设备，包括 embedding/lm_head/视觉与 GUI 扩展模块等。
    self.non_backbone = load_qwen_non_backbone_resident(
      self.model,
      model_path=self.model_path,
      device=self.torch_device,
      dtype=dtype,
      include_visual=False,
      cuda_safety_margin_bytes=safety_margin_bytes,
    )

    # 推理 resident schedule 只关心每次驻留的 Qwen 主干层 chunk 数。
    schedule = TrainingScheduleConfig(gpu_resident_chunk_layers=qwen_resident_chunk_layers)

    # resident_manager 负责 Qwen 主干 safetensors 权重的按层 materialize/evict。
    self.resident_manager = build_qwen_safetensors_resident_manager(
      self.model,
      model_path=self.model_path,
      schedule=schedule,
      device=self.torch_device,
      dtype=dtype,
      cuda_safety_margin_bytes=safety_margin_bytes,
    )

  def __call__(self, **kwargs):
    # close 后 resident 权重可能已被 evict，不能继续 forward。
    if self._closed:
      raise RuntimeError("GuiVLARuntimeModel is closed")

    # 每次模型调用都计数，用于 live runtime 观测。
    self.call_count += 1

    # 读取并记录视觉历史 side metadata；真实 forward 仍通过 kwargs 原样传入。
    history_clips = kwargs.get("history_clips")
    frame_indices = kwargs.get("frame_indices")
    dt_buckets = kwargs.get("dt_buckets")
    self.last_history_shape = list(history_clips.shape) if history_clips is not None else None
    self.last_frame_indices = frame_indices.detach().cpu().tolist() if frame_indices is not None else None
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist() if dt_buckets is not None else None

    # GuiVLAModel.forward 通过 resident_controller 按需加载/释放主干层。
    return self.model(
      resident_controller=self.resident_manager,
      **kwargs,
    )

  def close(self) -> None:
    # close 是幂等操作，重复调用不再访问已释放资源。
    if self._closed:
      return

    # 先关闭主干 resident manager，释放按层驻留权重。
    self.resident_manager.close()

    # 再从模型对象上 evict 非主干常驻参数，避免 runtime 结束后继续占用显存。
    self.non_backbone.store.evict_from_model(
      self.model,
      self.non_backbone.names,
      allow_first_dim_padding=True,
    )

    # 标记关闭状态，后续 __call__ 会直接报错。
    self._closed = True


def _resolve_device(device: str | torch.device) -> torch.device:
  # 统一转换为 torch.device，调用方可传字符串或已有 device 对象。
  resolved = torch.device(device)
  # 测试环境没有 CUDA 时，显式把 cuda 请求降到 cpu，避免构造 runtime 直接失败。
  if resolved.type == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return resolved
