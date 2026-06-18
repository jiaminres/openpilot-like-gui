from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from guipilot.training.gradient_bucket import LayerGradientBucket
from guipilot.training.optimizer import build_adamw_for_layer_window
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.trainer import BatchFactory, default_tiny_batch_factory, save_training_checkpoint


@dataclass(frozen=True, slots=True)
class WindowedTrainerConfig:
  learning_rate: float = 1e-3
  max_steps: int = 4
  seed: int = 7
  device: str = "cuda"
  output_dir: Path = Path("outputs") / "windowed-tiny-train"
  master_dtype: torch.dtype = torch.float32
  train_non_backbone: bool = True

  def validate(self) -> None:
    if self.learning_rate <= 0:
      raise ValueError("learning_rate must be positive")
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")


@dataclass(slots=True)
class WindowedTrainerState:
  global_step: int = 0
  losses: list[float] = field(default_factory=list)
  visited_windows: list[int] = field(default_factory=list)
  gradient_bucket_events: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class WindowedTrainingResult:
  state: WindowedTrainerState
  checkpoint_path: Path
  cpu_store: CpuMasterParameterStore


def train_windowed_supervised(
  model: nn.Module,
  schedule: TrainingScheduleConfig,
  config: WindowedTrainerConfig = WindowedTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
) -> WindowedTrainingResult:
  config.validate()
  schedule.validate()
  device = _resolve_device(config.device)
  torch.manual_seed(config.seed)
  model.to(device)
  model.train()

  cpu_store = CpuMasterParameterStore.from_model(model, dtype=config.master_dtype)
  bucket = LayerGradientBucket(schedule.gradient_bucket_layers)
  batch_factory = batch_factory or default_tiny_batch_factory()
  state = WindowedTrainerState()
  config.output_dir.mkdir(parents=True, exist_ok=True)

  for window in schedule.windows():
    if state.global_step >= config.max_steps:
      break

    window_names = cpu_store.names_for_layers(window.layer_indices)
    cpu_store.load_to_model(model, window_names, device=device)
    bundle = build_adamw_for_layer_window(
      model,
      window,
      lr=config.learning_rate,
      weight_decay=0.0,
      train_non_backbone=config.train_non_backbone,
    )

    for _ in range(window.steps):
      if state.global_step >= config.max_steps:
        break

      batch = batch_factory(state.global_step, device)
      bundle.optimizer.zero_grad(set_to_none=True)
      outputs = model(**batch)
      if outputs.loss is None:
        raise RuntimeError("model did not return a loss")
      outputs.loss.backward()

      for layer_index, layer_type in zip(window.layer_indices, window.layer_types, strict=True):
        slot = bucket.acquire_from_model(model, layer_index=layer_index, layer_type=layer_type)
        state.gradient_bucket_events.append((slot.layer_index, slot.tensor_count, slot.numel))
        bucket.release(slot.slot_id)

      bundle.optimizer.step()
      cpu_store.sync_from_model(model, window_names)
      state.global_step += 1
      state.losses.append(float(outputs.loss.detach().cpu()))
      state.visited_windows.append(window.index)

  checkpoint_path = config.output_dir / "checkpoint-final.pt"
  # The regular tiny checkpoint stores model/optimizer state. Here optimizer is
  # window-local, so persist model plus a compact windowed trainer state.
  optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.0)
  save_training_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    state=_as_trainer_state(state),
    extra={
      "windowed": True,
      "visited_windows": list(state.visited_windows),
      "gradient_bucket_events": list(state.gradient_bucket_events),
      "cpu_master": cpu_store.state_dict(),
    },
  )
  return WindowedTrainingResult(state=state, checkpoint_path=checkpoint_path, cpu_store=cpu_store)


def _as_trainer_state(state: WindowedTrainerState):
  from guipilot.training.trainer import TrainerState

  return TrainerState(
    step=state.global_step,
    last_loss=state.losses[-1] if state.losses else None,
    losses=list(state.losses),
  )


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return torch.device(device)
