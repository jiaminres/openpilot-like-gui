from __future__ import annotations

from dataclasses import dataclass


DEFAULT_QWEN36_LAYER_TYPES: tuple[str, ...] = tuple(
  "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)


@dataclass(frozen=True, slots=True)
class LayerWindow:
  index: int
  start: int
  end_exclusive: int
  steps: int
  layer_types: tuple[str, ...]

  @property
  def layer_indices(self) -> tuple[int, ...]:
    return tuple(range(self.start, self.end_exclusive))

  @property
  def size(self) -> int:
    return self.end_exclusive - self.start


@dataclass(frozen=True, slots=True)
class TrainingScheduleConfig:
  num_layers: int = 40
  train_layer_window_size: int = 1
  train_layer_window_steps: int = 100
  gradient_bucket_layers: int = 4
  gpu_resident_chunk_layers: int = 1
  checkpoint_recompute_layers: int = 4
  h2d_prefetch_distance_layers: int = 1
  backbone_prefetch_layers: int | None = None
  gradient_accumulation_steps: int = 1
  layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES

  def __post_init__(self) -> None:
    if self.backbone_prefetch_layers is None:
      object.__setattr__(self, "backbone_prefetch_layers", self.gpu_resident_chunk_layers)
      return
    if self.gpu_resident_chunk_layers != 1 or self.checkpoint_recompute_layers != 4:
      raise ValueError(
        "backbone_prefetch_layers is a deprecated alias; do not combine it with "
        "gpu_resident_chunk_layers or checkpoint_recompute_layers"
      )
    object.__setattr__(self, "gpu_resident_chunk_layers", self.backbone_prefetch_layers)
    object.__setattr__(self, "checkpoint_recompute_layers", self.backbone_prefetch_layers)

  def validate(self) -> None:
    if self.num_layers <= 0:
      raise ValueError("num_layers must be positive")
    if len(self.layer_types) != self.num_layers:
      raise ValueError(f"layer_types length {len(self.layer_types)} != num_layers {self.num_layers}")
    if self.train_layer_window_size <= 0:
      raise ValueError("train_layer_window_size must be positive")
    if self.train_layer_window_size > self.num_layers:
      raise ValueError("train_layer_window_size cannot exceed num_layers")
    if self.train_layer_window_steps <= 0:
      raise ValueError("train_layer_window_steps must be positive")
    if self.gradient_bucket_layers < 4 or self.gradient_bucket_layers % 4 != 0:
      raise ValueError("gradient_bucket_layers must be a multiple of 4 and >= 4")
    if self.gpu_resident_chunk_layers < 1:
      raise ValueError("gpu_resident_chunk_layers must be positive")
    if self.checkpoint_recompute_layers < 1:
      raise ValueError("checkpoint_recompute_layers must be positive")
    if self.h2d_prefetch_distance_layers < 1:
      raise ValueError("h2d_prefetch_distance_layers must be positive")
    if self.gradient_accumulation_steps <= 0:
      raise ValueError("gradient_accumulation_steps must be positive")

  def windows(self) -> tuple[LayerWindow, ...]:
    return build_layer_windows(self)


def build_layer_windows(config: TrainingScheduleConfig = TrainingScheduleConfig()) -> tuple[LayerWindow, ...]:
  config.validate()
  windows: list[LayerWindow] = []
  start = 0
  window_index = 0
  while start < config.num_layers:
    end = min(start + config.train_layer_window_size, config.num_layers)
    windows.append(
      LayerWindow(
        index=window_index,
        start=start,
        end_exclusive=end,
        steps=config.train_layer_window_steps,
        layer_types=config.layer_types[start:end],
      )
    )
    start = end
    window_index += 1
  return tuple(windows)


def estimate_resident_parameter_slot_layers(config: TrainingScheduleConfig) -> int:
  """GPU layer-parameter ring size for the active resident chunk."""

  config.validate()
  return config.gpu_resident_chunk_layers


def estimate_h2d_staging_slot_layers(config: TrainingScheduleConfig) -> int:
  """Pinned H2D staging ring size for layer-parameter copies."""

  config.validate()
  return config.gpu_resident_chunk_layers
