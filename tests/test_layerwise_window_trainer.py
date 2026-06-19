import torch

from guipilot.models import build_tiny_gui_vla_model
from guipilot.training import (
  LayerwiseWindowTrainerConfig,
  TrainingScheduleConfig,
  tiny_layerwise_window_forward,
  train_tiny_layerwise_window_supervised,
)
from guipilot.training.trainer import default_tiny_batch_factory


def tiny_schedule() -> TrainingScheduleConfig:
  return TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=1,
    train_layer_window_steps=1,
    gradient_bucket_layers=4,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    gradient_accumulation_steps=1,
    layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
  )


def test_tiny_layerwise_window_forward_returns_loss():
  model = build_tiny_gui_vla_model()
  schedule = tiny_schedule()
  batch = default_tiny_batch_factory()(0, torch.device("cpu"))

  outputs = tiny_layerwise_window_forward(model, batch=batch, window=schedule.windows()[1])

  assert outputs.loss is not None
  assert outputs.loss.isfinite()
  assert outputs.logits.shape[:2] == batch["input_ids"].shape


def test_tiny_layerwise_window_training_updates_only_selected_window(tmp_path):
  torch.manual_seed(11)
  model = build_tiny_gui_vla_model()
  before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

  result = train_tiny_layerwise_window_supervised(
    model,
    tiny_schedule(),
    LayerwiseWindowTrainerConfig(
      max_steps=1,
      train_window_index=1,
      device="cpu",
      output_dir=tmp_path,
    ),
  )

  changed = {
    name
    for name, parameter in model.named_parameters()
    if not torch.equal(parameter.detach(), before[name])
  }

  assert result.state.step == 1
  assert result.state.train_window_indices == [1]
  assert result.checkpoint_path.exists()
  assert changed
  assert any(name.startswith("qwen.model.language_model.layers.1.") for name in changed)
  assert any(not name.startswith("qwen.model.language_model.layers.") for name in changed)
  assert not any(
    name.startswith("qwen.model.language_model.layers.")
    and not name.startswith("qwen.model.language_model.layers.1.")
    for name in changed
  )
  assert set(result.state.gradient_parameter_names).issubset(set(result.state.trainable_parameter_names))
  assert any(
    not name.startswith("qwen.model.language_model.layers.")
    for name in result.state.gradient_parameter_names
  )


def test_tiny_layerwise_window_training_can_checkpoint_frozen_suffix_off(tmp_path):
  model = build_tiny_gui_vla_model()

  result = train_tiny_layerwise_window_supervised(
    model,
    tiny_schedule(),
    LayerwiseWindowTrainerConfig(
      max_steps=2,
      train_window_index=2,
      device="cpu",
      output_dir=tmp_path,
      checkpoint_frozen_suffix=False,
    ),
  )

  assert result.state.step == 2
  assert len(result.state.losses) == 2
  assert all(torch.isfinite(torch.tensor(loss)) for loss in result.state.losses)


def test_tiny_layerwise_window_training_supports_cpu_optimizer_path(tmp_path):
  torch.manual_seed(11)
  model = build_tiny_gui_vla_model()
  before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

  result = train_tiny_layerwise_window_supervised(
    model,
    tiny_schedule(),
    LayerwiseWindowTrainerConfig(
      max_steps=2,
      train_window_index=1,
      device="cpu",
      output_dir=tmp_path,
      use_cpu_optimizer=True,
    ),
  )

  changed = {
    name
    for name, parameter in model.named_parameters()
    if not torch.equal(parameter.detach(), before[name])
  }

  assert result.state.step == 2
  assert [step for step, _, _ in result.state.cpu_optimizer_updates] == [1, 2]
  assert changed
  assert any(name.startswith("qwen.model.language_model.layers.1.") for name in changed)
  assert any(not name.startswith("qwen.model.language_model.layers.") for name in changed)
  assert not any(
    name.startswith("qwen.model.language_model.layers.")
    and not name.startswith("qwen.model.language_model.layers.1.")
    for name in changed
  )
  assert all(parameter.grad is None for parameter in model.parameters())
