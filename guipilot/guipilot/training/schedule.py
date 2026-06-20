from __future__ import annotations

from dataclasses import dataclass

DEFAULT_QWEN36_LAYER_TYPES: tuple[str, ...] = tuple(
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)


@dataclass(frozen=True, slots=True)
class LayerWindow:
    """Contiguous Qwen layer range used only as a resident/prefetch chunk."""

    index: int
    start: int
    end_exclusive: int
    layer_types: tuple[str, ...]

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.end_exclusive))

    @property
    def size(self) -> int:
        return self.end_exclusive - self.start


@dataclass(frozen=True, slots=True)
class TrainingScheduleConfig:
    """Runtime resident schedule for frozen Qwen backbone parameters.

    The old train-layer-window policy has been removed. Qwen backbone weights are
    frozen; trainable state lives in resident LoRA adapters and non-backbone
    modules. This config only controls how frozen backbone parameters are
    materialized, prefetched, and recomputed.
    """

    num_layers: int = 40
    gpu_resident_chunk_layers: int = 1
    checkpoint_recompute_layers: int = 4
    h2d_prefetch_distance_layers: int = 1
    gradient_accumulation_steps: int = 1
    layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES

    def validate(self) -> None:
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if len(self.layer_types) != self.num_layers:
            raise ValueError(f"layer_types length {len(self.layer_types)} != num_layers {self.num_layers}")
        if self.gpu_resident_chunk_layers < 1:
            raise ValueError("gpu_resident_chunk_layers must be positive")
        if self.gpu_resident_chunk_layers > self.num_layers:
            raise ValueError("gpu_resident_chunk_layers cannot exceed num_layers")
        if self.checkpoint_recompute_layers < 1:
            raise ValueError("checkpoint_recompute_layers must be positive")
        if self.h2d_prefetch_distance_layers < 0:
            raise ValueError("h2d_prefetch_distance_layers cannot be negative")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")

    def windows(self) -> tuple[LayerWindow, ...]:
        """Return resident chunks.

        The method name stays for the resident manager API. It no longer means
        "training windows".
        """

        self.validate()
        return build_layer_windows(self)


def build_layer_windows(config: TrainingScheduleConfig = TrainingScheduleConfig()) -> tuple[LayerWindow, ...]:
    """Build frozen-backbone resident chunks from gpu_resident_chunk_layers."""

    config.validate()
    windows: list[LayerWindow] = []
    for start in range(0, config.num_layers, config.gpu_resident_chunk_layers):
        end = min(start + config.gpu_resident_chunk_layers, config.num_layers)
        windows.append(
            LayerWindow(
                index=len(windows),
                start=start,
                end_exclusive=end,
                layer_types=config.layer_types[start:end],
            )
        )
    return tuple(windows)


def estimate_resident_parameter_bucket_slots(config: TrainingScheduleConfig) -> int:
    """Return how many GPU parameter bucket slots the runtime should keep."""

    config.validate()
    return 1 + config.h2d_prefetch_distance_layers


def estimate_resident_parameter_slot_layers(config: TrainingScheduleConfig) -> int:
    """Compatibility name for resident bucket slot count."""

    return estimate_resident_parameter_bucket_slots(config)


def estimate_h2d_staging_bucket_slots(config: TrainingScheduleConfig) -> int:
    """Return how many pinned H2D staging bucket slots the runtime should keep."""

    return estimate_resident_parameter_bucket_slots(config)


def estimate_h2d_staging_slot_layers(config: TrainingScheduleConfig) -> int:
    """Compatibility name for H2D staging bucket slot count."""

    return estimate_h2d_staging_bucket_slots(config)
