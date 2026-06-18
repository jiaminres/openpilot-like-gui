from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from guipilot.models import build_tiny_gui_vla_model
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel, GuiVLAModelConfig
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, gui_token_id
from guipilot.training import (
  TrainingScheduleConfig,
  build_qwen_safetensors_resident_manager,
  gui_vla_layerwise_forward,
  load_qwen_non_backbone_resident,
)


SCRIPTED_ACTION_OFFSETS: tuple[int, ...] = (4399, 34, 15, 18, 2217 + 520, 3241 + 512, 21)


@dataclass(frozen=True, slots=True)
class RuntimeModelHandle:
  name: str
  model: Any
  device: str
  expected_rgb_width: int | None = None
  expected_rgb_height: int | None = None

  @property
  def call_count(self) -> int | None:
    return getattr(self.model, "call_count", None)

  @property
  def last_history_shape(self):
    return getattr(self.model, "last_history_shape", None)

  @property
  def last_frame_indices(self):
    return getattr(self.model, "last_frame_indices", None)

  @property
  def last_dt_buckets(self):
    return getattr(self.model, "last_dt_buckets", None)

  def close(self) -> None:
    close = getattr(self.model, "close", None)
    if close is not None:
      close()


def build_runtime_model(
  name: str,
  *,
  steps: int,
  device: str = "cpu",
  seed: int = 123,
  checkpoint_path: str | Path | None = None,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  qwen_window_size: int = 6,
  cuda_safety_margin_gb: float = 5.0,
) -> RuntimeModelHandle:
  if checkpoint_path is not None and name != "tiny-vla":
    raise ValueError("checkpoint_path is currently supported only for tiny-vla runtime models")
  if name == "scripted":
    model = ScriptedRuntimeModel(list(SCRIPTED_ACTION_OFFSETS) * max(1, steps))
    return RuntimeModelHandle(name=name, model=model, device="cpu")
  if name == "tiny-vla":
    torch.manual_seed(seed)
    model = build_tiny_gui_vla_model().to(device)
    if checkpoint_path is not None:
      from guipilot.training import load_training_checkpoint

      load_training_checkpoint(Path(checkpoint_path), model, optimizer=None, map_location=device)
    model.eval()
    return RuntimeModelHandle(
      name=name,
      model=InstrumentedRuntimeModel(model),
      device=device,
      expected_rgb_width=128,
      expected_rgb_height=64,
    )
  if name == "qwen-layerwise":
    model = QwenLayerwiseRuntimeModel(
      model_path=model_path,
      device=device,
      qwen_window_size=qwen_window_size,
      cuda_safety_margin_gb=cuda_safety_margin_gb,
    )
    vision = GuiVLAModelConfig().vision
    return RuntimeModelHandle(
      name=name,
      model=model,
      device=model.device,
      expected_rgb_width=vision.image_width * 2,
      expected_rgb_height=vision.image_height * 2,
    )
  raise ValueError(f"Unsupported runtime model: {name}")


class InstrumentedRuntimeModel:
  def __init__(self, model: Any):
    self.model = model
    self.call_count = 0
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None

  def __call__(self, **kwargs):
    self.call_count += 1
    history_clips = kwargs.get("history_clips")
    frame_indices = kwargs.get("frame_indices")
    dt_buckets = kwargs.get("dt_buckets")
    self.last_history_shape = list(history_clips.shape) if history_clips is not None else None
    self.last_frame_indices = frame_indices.detach().cpu().tolist() if frame_indices is not None else None
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist() if dt_buckets is not None else None
    return self.model(**kwargs)


class ScriptedRuntimeModel:
  def __init__(self, best_offsets: list[int]):
    self.best_offsets = best_offsets
    self.call_index = 0
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None

  @property
  def call_count(self) -> int:
    return self.call_index

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices, dt_buckets):
    if logits_to_keep != 1:
      raise ValueError("ScriptedRuntimeModel expects logits_to_keep=1")
    if attention_mask.shape != input_ids.shape:
      raise ValueError("attention_mask must match input_ids shape")
    self.last_history_shape = list(history_clips.shape)
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist()
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32, device=input_ids.device)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


class QwenLayerwiseRuntimeModel:
  def __init__(
    self,
    *,
    model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    qwen_window_size: int = 6,
    cuda_safety_margin_gb: float = 5.0,
  ) -> None:
    if qwen_window_size <= 0:
      raise ValueError("qwen_window_size must be positive")
    self.model_path = Path(model_path)
    self.device = str(_resolve_device(device))
    self.torch_device = torch.device(self.device)
    self.dtype = dtype
    self.call_count = 0
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_dt_buckets = None
    self._closed = False
    safety_margin_bytes = int(cuda_safety_margin_gb * 1024**3)
    self.model = GuiVLAModel.from_config_on_meta(
      model_path=self.model_path,
      materialize_gui_modules=True,
      gui_modules_dtype=dtype,
    )
    self.non_backbone = load_qwen_non_backbone_resident(
      self.model,
      model_path=self.model_path,
      device=self.torch_device,
      dtype=dtype,
      include_visual=False,
      cuda_safety_margin_bytes=safety_margin_bytes,
    )
    schedule = TrainingScheduleConfig(train_layer_window_size=qwen_window_size)
    self.resident_manager = build_qwen_safetensors_resident_manager(
      self.model,
      model_path=self.model_path,
      schedule=schedule,
      device=self.torch_device,
      dtype=dtype,
      cuda_safety_margin_bytes=safety_margin_bytes,
    )

  def __call__(self, **kwargs):
    if self._closed:
      raise RuntimeError("QwenLayerwiseRuntimeModel is closed")
    self.call_count += 1
    history_clips = kwargs.get("history_clips")
    frame_indices = kwargs.get("frame_indices")
    dt_buckets = kwargs.get("dt_buckets")
    self.last_history_shape = list(history_clips.shape) if history_clips is not None else None
    self.last_frame_indices = frame_indices.detach().cpu().tolist() if frame_indices is not None else None
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist() if dt_buckets is not None else None
    return gui_vla_layerwise_forward(
      self.model,
      resident_controller=self.resident_manager,
      **kwargs,
    )

  def close(self) -> None:
    if self._closed:
      return
    self.resident_manager.close()
    self.non_backbone.store.evict_from_model(
      self.model,
      self.non_backbone.names,
      allow_first_dim_padding=True,
    )
    self._closed = True


def _resolve_device(device: str | torch.device) -> torch.device:
  resolved = torch.device(device)
  if resolved.type == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return resolved
