import torch
from torch import nn

from guipilot.training import parameter_layer_index, set_trainability_for_lora_resident_training


class FakeDecoderLayer(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(2, 2))
    self.lora_a = nn.Parameter(torch.ones(2, 1))
    self.lora_b = nn.Parameter(torch.ones(1, 2))


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([FakeDecoderLayer() for _ in range(4)])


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


def test_lora_resident_trainability_freezes_base_backbone_and_trains_lora():
  model = FakeGuiModel()

  summary = set_trainability_for_lora_resident_training(model)

  assert summary.trainable_layer_indices == (0, 1, 2, 3)
  for layer in model.qwen.model.language_model.layers:
    assert layer.weight.requires_grad is False
    assert layer.lora_a.requires_grad is True
    assert layer.lora_b.requires_grad is True
  assert model.qwen.embed_tokens.weight.requires_grad is True
  assert model.memory_bridge.weight.requires_grad is True
  assert summary.trainable_backbone_params == summary.trainable_lora_params
  assert summary.trainable_non_backbone_params == model.qwen.embed_tokens.weight.numel() + model.memory_bridge.weight.numel()
