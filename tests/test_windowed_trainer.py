import torch

from guipilot.models import build_tiny_gui_vla_model
from guipilot.training import TrainingScheduleConfig, WindowedTrainerConfig, train_windowed_supervised


def tiny_schedule(steps: int = 1) -> TrainingScheduleConfig:
  return TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=steps,
    gradient_bucket_layers=4,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    gradient_accumulation_steps=1,
    layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
  )


def test_windowed_trainer_visits_layer_windows_and_uses_gradient_bucket(tmp_path):
  model = build_tiny_gui_vla_model()
  result = train_windowed_supervised(
    model,
    tiny_schedule(steps=1),
    WindowedTrainerConfig(max_steps=2, device="cpu", output_dir=tmp_path),
  )

  assert result.state.global_step == 2
  assert result.state.visited_windows == [0, 1]
  assert len(result.state.losses) == 2
  assert result.checkpoint_path.exists()
  assert len(result.state.gradient_bucket_events) == 4
  assert [event[0] for event in result.state.gradient_bucket_events] == [0, 1, 2, 3]
  assert all(event[1] > 0 for event in result.state.gradient_bucket_events)


def test_windowed_trainer_syncs_updated_window_weights_to_cpu_store(tmp_path):
  model = build_tiny_gui_vla_model()
  initial = model.qwen.model.language_model.layers[0][1].weight.detach().clone()

  result = train_windowed_supervised(
    model,
    tiny_schedule(steps=1),
    WindowedTrainerConfig(max_steps=1, device="cpu", output_dir=tmp_path),
  )

  name = "qwen.model.language_model.layers.0.1.weight"
  stored = result.cpu_store.tensor(name)
  assert not torch.equal(stored, initial.to(dtype=stored.dtype))
  assert torch.allclose(stored.float(), model.qwen.model.language_model.layers[0][1].weight.detach().float())


def test_tiny_model_exposes_qwen_style_layer_parameter_names():
  model = build_tiny_gui_vla_model()
  names = [name for name, _ in model.named_parameters()]

  assert any(name.startswith("qwen.model.language_model.layers.0.") for name in names)
  assert any(name.startswith("qwen.model.language_model.layers.3.") for name in names)
