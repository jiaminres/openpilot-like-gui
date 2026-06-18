import torch
from torch import nn

from guipilot.training import TrainingScheduleConfig, parameter_layer_index, set_trainability_for_layer_window


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(4)])


class FakeModelRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeQwen(nn.Module):
  def __init__(self):
    super().__init__()
    self.model = FakeModelRoot()
    self.embed_tokens = nn.Embedding(8, 2)


class FakeGuiModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.qwen = FakeQwen()
    self.memory_bridge = nn.Linear(2, 2, bias=False)


def test_parameter_layer_index_matches_qwen_and_wrapped_names():
  assert parameter_layer_index("model.language_model.layers.3.mlp.experts.down_proj") == 3
  assert parameter_layer_index("qwen.model.language_model.layers.12.linear_attn.out_proj.weight") == 12
  assert parameter_layer_index("qwen.model.embed_tokens.weight") is None


def test_set_trainability_for_layer_window_freezes_outside_window():
  model = FakeGuiModel()
  window = TrainingScheduleConfig(num_layers=4, train_layer_window_size=2, layer_types=("a", "b", "c", "d")).windows()[1]

  summary = set_trainability_for_layer_window(model, window)

  assert summary.trainable_layer_indices == (2, 3)
  assert model.qwen.model.language_model.layers[0].weight.requires_grad is False
  assert model.qwen.model.language_model.layers[1].weight.requires_grad is False
  assert model.qwen.model.language_model.layers[2].weight.requires_grad is True
  assert model.qwen.model.language_model.layers[3].weight.requires_grad is True
  assert model.qwen.embed_tokens.weight.requires_grad is True
  assert model.memory_bridge.weight.requires_grad is True
  assert summary.trainable_params < summary.total_params
  assert summary.trainable_non_backbone_params == model.qwen.embed_tokens.weight.numel() + model.memory_bridge.weight.numel()


def test_set_trainability_can_freeze_non_backbone():
  model = FakeGuiModel()
  window = TrainingScheduleConfig(num_layers=4, train_layer_window_size=2, layer_types=("a", "b", "c", "d")).windows()[0]

  set_trainability_for_layer_window(model, window, train_non_backbone=False)

  assert model.qwen.embed_tokens.weight.requires_grad is False
  assert model.memory_bridge.weight.requires_grad is False
  assert model.qwen.model.language_model.layers[0].weight.requires_grad is True
  assert model.qwen.model.language_model.layers[2].weight.requires_grad is False
