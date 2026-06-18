from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore
from guipilot.training.gradient_bucket import LayerGradientBucket
from guipilot.training.layers import set_trainability_for_layer_window
from guipilot.training.optimizer import release_optimizer_references
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import LayerWindow, TrainingScheduleConfig
from guipilot.training.trainer import BatchFactory, default_tiny_batch_factory, save_training_checkpoint


@dataclass(frozen=True, slots=True)
class LayerwiseWindowTrainerConfig:
  learning_rate: float = 1e-3
  max_steps: int = 4
  train_window_index: int = 0
  seed: int = 7
  device: str = "cuda"
  output_dir: Path = Path("outputs") / "layerwise-window-train"
  train_non_backbone: bool = False
  checkpoint_frozen_suffix: bool = True
  use_cpu_optimizer: bool = False

  def validate(self) -> None:
    if self.learning_rate <= 0:
      raise ValueError("learning_rate must be positive")
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")
    if self.train_window_index < 0:
      raise ValueError("train_window_index cannot be negative")


@dataclass(slots=True)
class LayerwiseWindowTrainerState:
  step: int = 0
  losses: list[float] = field(default_factory=list)
  train_window_indices: list[int] = field(default_factory=list)
  trainable_parameter_names: tuple[str, ...] = ()
  gradient_parameter_names: tuple[str, ...] = ()
  cpu_optimizer_updates: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LayerwiseWindowTrainingResult:
  state: LayerwiseWindowTrainerState
  checkpoint_path: Path


def train_tiny_layerwise_window_supervised(
  model: nn.Module,
  schedule: TrainingScheduleConfig,
  config: LayerwiseWindowTrainerConfig = LayerwiseWindowTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
) -> LayerwiseWindowTrainingResult:
  config.validate()
  schedule.validate()
  windows = schedule.windows()
  if config.train_window_index >= len(windows):
    raise ValueError(f"train_window_index must be in [0, {len(windows) - 1}]")

  torch.manual_seed(config.seed)
  device = _resolve_device(config.device)
  model.to(device)
  model.train()
  window = windows[config.train_window_index]
  trainability = set_trainability_for_layer_window(model, window, train_non_backbone=config.train_non_backbone)
  named_trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
  if not named_trainable:
    raise ValueError("No trainable parameters for selected layer window")

  window_names = tuple(name for name, _ in named_trainable)
  optimizer = None
  cpu_store = None
  cpu_optimizer = None
  gradient_bucket = None
  if config.use_cpu_optimizer:
    cpu_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    cpu_optimizer = CpuAdamWStateStore(
      cpu_store,
      window_names,
      CpuAdamWConfig(learning_rate=config.learning_rate, weight_decay=0.0),
    )
    gradient_bucket = LayerGradientBucket(max(4, schedule.gradient_bucket_layers))
  else:
    optimizer = torch.optim.AdamW((parameter for _, parameter in named_trainable), lr=config.learning_rate, weight_decay=0.0)
  batch_factory = batch_factory or default_tiny_batch_factory()
  state = LayerwiseWindowTrainerState(trainable_parameter_names=window_names)
  config.output_dir.mkdir(parents=True, exist_ok=True)

  for _ in range(config.max_steps):
    batch = batch_factory(state.step, device)
    if optimizer is not None:
      optimizer.zero_grad(set_to_none=True)
    else:
      model.zero_grad(set_to_none=True)
    outputs = tiny_layerwise_window_forward(
      model,
      batch=batch,
      window=window,
      checkpoint_frozen_suffix=config.checkpoint_frozen_suffix,
    )
    if outputs.loss is None:
      raise RuntimeError("layerwise window forward did not return a loss")
    outputs.loss.backward()
    state.gradient_parameter_names = tuple(
      name for name, parameter in model.named_parameters() if parameter.grad is not None and parameter.grad.numel() > 0
    )
    if optimizer is not None:
      optimizer.step()
    else:
      assert cpu_store is not None
      assert cpu_optimizer is not None
      assert gradient_bucket is not None
      gradients: dict[str, torch.Tensor] = {}
      for layer_index, layer_type in zip(window.layer_indices, window.layer_types, strict=True):
        slot = gradient_bucket.acquire_from_model(
          model,
          layer_index=layer_index,
          layer_type=layer_type,
          clear_model_grads=True,
        )
        gradients.update(gradient_bucket.gradients(slot.slot_id))
        gradient_bucket.release(slot.slot_id)
      summary = cpu_optimizer.apply_gradients(gradients)
      state.cpu_optimizer_updates.append((summary.step, summary.updated_tensors, summary.updated_params))
      cpu_store.load_to_model(model, window_names, device=device, dtype=next(model.parameters()).dtype)
      model.zero_grad(set_to_none=True)

    state.losses.append(float(outputs.loss.detach().cpu()))
    state.train_window_indices.append(window.index)
    state.step += 1

  checkpoint_path = config.output_dir / "checkpoint-final.pt"
  save_training_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    state=_as_trainer_state(state),
    extra={
      "layerwise_window": True,
      "train_window_index": window.index,
      "trainability": {
        "trainable_params": trainability.trainable_params,
        "trainable_layer_indices": trainability.trainable_layer_indices,
      },
      "trainable_parameter_names": state.trainable_parameter_names,
      "gradient_parameter_names": state.gradient_parameter_names,
      "cpu_optimizer_updates": state.cpu_optimizer_updates,
      "use_cpu_optimizer": config.use_cpu_optimizer,
    },
  )
  if optimizer is not None:
    release_optimizer_references(optimizer)
  return LayerwiseWindowTrainingResult(state=state, checkpoint_path=checkpoint_path)


def tiny_layerwise_window_forward(
  model: nn.Module,
  *,
  batch: dict[str, torch.Tensor],
  window: LayerWindow,
  checkpoint_frozen_suffix: bool = True,
) -> SimpleNamespace:
  input_ids = batch["input_ids"]
  labels = batch.get("labels")
  inputs_embeds = model.prepare_inputs_embeds(
    input_ids=input_ids,
    history_clips=batch.get("history_clips"),
    frame_indices=batch.get("frame_indices"),
    dt_buckets=batch.get("dt_buckets"),
  )

  qwen = model.qwen
  text_model = qwen.model.language_model
  hidden_states = inputs_embeds
  for layer_index, layer in enumerate(text_model.layers):
    if layer_index < window.start:
      with torch.no_grad():
        hidden_states = _tiny_layer_forward(layer, hidden_states)
      hidden_states = hidden_states.detach()
      continue

    if layer_index < window.end_exclusive:
      hidden_states = _tiny_layer_forward(layer, hidden_states)
      continue

    if checkpoint_frozen_suffix and hidden_states.requires_grad:
      hidden_states = checkpoint(lambda hidden, frozen_layer=layer: _tiny_layer_forward(frozen_layer, hidden), hidden_states, use_reentrant=False)
    else:
      hidden_states = _tiny_layer_forward(layer, hidden_states)

  logits = qwen.lm_head(hidden_states)
  loss = None
  if labels is not None:
    logits_for_loss = logits[:, :-1, :]
    labels_for_loss = labels[:, 1:]
    loss = torch.nn.functional.cross_entropy(
      logits_for_loss.reshape(-1, logits.shape[-1]),
      labels_for_loss.reshape(-1),
      ignore_index=-100,
    )
  return SimpleNamespace(logits=logits, loss=loss, hidden_states=hidden_states)


def _tiny_layer_forward(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
  return hidden_states + layer(hidden_states)


def _as_trainer_state(state: LayerwiseWindowTrainerState):
  from guipilot.training.trainer import TrainerState

  return TrainerState(
    step=state.step,
    last_loss=state.losses[-1] if state.losses else None,
    losses=list(state.losses),
  )


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return torch.device(device)
