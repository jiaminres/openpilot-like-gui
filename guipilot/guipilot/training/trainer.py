from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from guipilot.data import GuiTextPairBatch, GuiTextPairSample, SequencePackingConfig, build_text_pair_batch
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID, gui_token_id


@dataclass(frozen=True, slots=True)
class SupervisedTrainerConfig:
  learning_rate: float = 1e-3
  max_steps: int = 10
  checkpoint_interval: int = 0
  seed: int = 7
  device: str = "cuda"
  output_dir: Path = Path("outputs") / "tiny-train"

  def validate(self) -> None:
    if self.learning_rate <= 0:
      raise ValueError("learning_rate must be positive")
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")
    if self.checkpoint_interval < 0:
      raise ValueError("checkpoint_interval cannot be negative")


@dataclass(slots=True)
class TrainerState:
  step: int = 0
  last_loss: float | None = None
  losses: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TrainingResult:
  state: TrainerState
  checkpoint_path: Path


BatchFactory = Callable[[int, torch.device], dict[str, torch.Tensor]]


def batch_factory_from_cycler(cycler) -> BatchFactory:
  def make_batch(step: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = cycler.batch_for_step(step)
    return batch_to_model_kwargs(batch, device=device)

  return make_batch


def batch_to_model_kwargs(batch: GuiTextPairBatch, *, device: torch.device) -> dict[str, torch.Tensor]:
  output = {
    "input_ids": batch.input_ids.to(device=device),
    "attention_mask": batch.attention_mask.to(device=device),
    "labels": batch.labels.to(device=device),
  }
  if batch.history_clips is not None:
    output["history_clips"] = batch.history_clips.to(device=device)
  if batch.frame_indices is not None:
    output["frame_indices"] = batch.frame_indices.to(device=device)
  if batch.dt_buckets is not None:
    output["dt_buckets"] = batch.dt_buckets.to(device=device)
  if batch.pixel_values is not None:
    output["pixel_values"] = batch.pixel_values.to(device=device)
  if batch.pixel_values_videos is not None:
    output["pixel_values_videos"] = batch.pixel_values_videos.to(device=device)
  if batch.image_grid_thw is not None:
    output["image_grid_thw"] = batch.image_grid_thw.to(device=device)
  if batch.video_grid_thw is not None:
    output["video_grid_thw"] = batch.video_grid_thw.to(device=device)
  if batch.mm_token_type_ids is not None:
    output["mm_token_type_ids"] = batch.mm_token_type_ids.to(device=device)
  return output


def default_tiny_batch_factory(sequence: SequencePackingConfig | None = None) -> BatchFactory:
  sequence = sequence or SequencePackingConfig(max_context_tokens=64, max_target_loss_tokens=8)
  sample = GuiTextPairSample.from_sequences(
    context_ids=[
      248_044,
      gui_token_id(4),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(30),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(30),
      gui_token_id(6),
      GUI_FRAME_MEMORY_PAD_ID,
      gui_token_id(5),
      gui_token_id(11),
    ],
    target_ids=[
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(34),
      gui_token_id(2217 + 512),
      gui_token_id(3241 + 512),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ],
  )

  def make_batch(step: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = build_text_pair_batch([sample], sequence, target_chunk_start=0)
    history = _deterministic_history(step=step).to(device=device)
    return {
      "input_ids": batch.input_ids.to(device=device),
      "attention_mask": batch.attention_mask.to(device=device),
      "labels": batch.labels.to(device=device),
      "history_clips": history,
      "frame_indices": torch.tensor([[0, 1, 2]], dtype=torch.long, device=device),
      "dt_buckets": torch.tensor([[0, 4, 6]], dtype=torch.long, device=device),
    }

  return make_batch


def _deterministic_history(step: int) -> torch.Tensor:
  values = torch.arange(1 * 3 * 12 * 32 * 64, dtype=torch.int64).reshape(1, 3, 12, 32, 64)
  values = (values + step) % 256
  return values.to(dtype=torch.uint8)


def train_supervised(
  model: nn.Module,
  optimizer: torch.optim.Optimizer,
  config: SupervisedTrainerConfig = SupervisedTrainerConfig(),
  *,
  batch_factory: BatchFactory | None = None,
  initial_state: TrainerState | None = None,
) -> TrainingResult:
  config.validate()
  device = _resolve_device(config.device)
  torch.manual_seed(config.seed)
  model.to(device)
  model.train()

  state = initial_state or TrainerState()
  batch_factory = batch_factory or default_tiny_batch_factory()
  config.output_dir.mkdir(parents=True, exist_ok=True)

  while state.step < config.max_steps:
    batch = batch_factory(state.step, device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(**batch)
    if outputs.loss is None:
      raise RuntimeError("model did not return a loss")
    outputs.loss.backward()
    optimizer.step()

    loss = float(outputs.loss.detach().cpu())
    state.step += 1
    state.last_loss = loss
    state.losses.append(loss)

    if config.checkpoint_interval and state.step % config.checkpoint_interval == 0:
      save_training_checkpoint(config.output_dir / f"checkpoint-step-{state.step}.pt", model, optimizer, state)

  final_path = config.output_dir / "checkpoint-final.pt"
  save_training_checkpoint(final_path, model, optimizer, state)
  return TrainingResult(state=state, checkpoint_path=final_path)


def save_training_checkpoint(
  path: Path,
  model: nn.Module,
  optimizer: torch.optim.Optimizer | None,
  state: TrainerState,
  *,
  extra: dict[str, Any] | None = None,
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict() if optimizer is not None else {},
    "state": {
      "step": state.step,
      "last_loss": state.last_loss,
      "losses": list(state.losses),
    },
    "extra": extra or {},
  }
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  torch.save(payload, tmp_path)
  tmp_path.replace(path)


def load_training_checkpoint(
  path: Path,
  model: nn.Module,
  optimizer: torch.optim.Optimizer | None = None,
  *,
  map_location: str | torch.device = "cpu",
) -> TrainerState:
  payload = torch.load(path, map_location=map_location)
  model.load_state_dict(payload["model"])
  if optimizer is not None:
    optimizer.load_state_dict(payload["optimizer"])
  raw_state = payload["state"]
  return TrainerState(
    step=int(raw_state["step"]),
    last_loss=None if raw_state["last_loss"] is None else float(raw_state["last_loss"]),
    losses=[float(loss) for loss in raw_state["losses"]],
  )


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return torch.device(device)
