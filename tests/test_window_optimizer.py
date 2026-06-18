import torch
from torch import nn

from guipilot.training import TrainingScheduleConfig, build_adamw_for_layer_window, release_optimizer_references


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(4)])


class FakeRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeWrappedQwen(nn.Module):
  def __init__(self):
    super().__init__()
    self.model = FakeRoot()
    self.bridge = nn.Linear(2, 2, bias=False)


def test_build_adamw_for_layer_window_uses_requires_grad_parameters():
  model = FakeWrappedQwen()
  window = TrainingScheduleConfig(num_layers=4, train_layer_window_size=2, layer_types=("a", "b", "c", "d")).windows()[1]

  bundle = build_adamw_for_layer_window(model, window, lr=1e-3, train_non_backbone=True)

  assert "model.language_model.layers.2.weight" in bundle.parameter_names
  assert "model.language_model.layers.3.weight" in bundle.parameter_names
  assert "model.language_model.layers.0.weight" not in bundle.parameter_names
  assert "bridge.weight" in bundle.parameter_names
  assert bundle.parameter_count == bundle.trainability.trainable_params
  assert len(bundle.optimizer.param_groups[0]["params"]) == len(bundle.parameter_names)


def test_build_adamw_for_layer_window_can_exclude_non_backbone():
  model = FakeWrappedQwen()
  window = TrainingScheduleConfig(num_layers=4, train_layer_window_size=2, layer_types=("a", "b", "c", "d")).windows()[0]

  bundle = build_adamw_for_layer_window(model, window, lr=1e-3, train_non_backbone=False)

  assert "bridge.weight" not in bundle.parameter_names
  assert "model.language_model.layers.0.weight" in bundle.parameter_names
  assert "model.language_model.layers.2.weight" not in bundle.parameter_names


def test_release_optimizer_references_clears_param_groups_and_state():
  model = FakeWrappedQwen()
  window = TrainingScheduleConfig(num_layers=4, train_layer_window_size=2, layer_types=("a", "b", "c", "d")).windows()[0]
  bundle = build_adamw_for_layer_window(model, window, lr=1e-3, train_non_backbone=False)
  loss = sum(parameter.sum() for parameter in model.parameters() if parameter.requires_grad)
  loss.backward()
  bundle.optimizer.step()

  assert bundle.optimizer.param_groups
  assert bundle.optimizer.state

  release_optimizer_references(bundle.optimizer)

  assert bundle.optimizer.param_groups == []
  assert len(bundle.optimizer.state) == 0
