from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from guipilot.models.qwen_lora import (
  LoRALinear,
  attach_qwen_text_qkv_lora,
  iter_lora_module_names,
)
from guipilot.training.layers import set_trainability_for_lora_resident_training


def test_unit_scale_training_merge_keeps_base_and_all_gradients_exact():
  torch.manual_seed(41)
  layer = LoRALinear(nn.Linear(8, 16, dtype=torch.bfloat16), rank=4)
  nn.init.normal_(layer.lora_b)
  x = torch.randn(2, 5, 8, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
  inputs = (x, layer.lora_a, layer.lora_b)
  reference = layer(x)
  dy = torch.randn_like(reference)
  expected = torch.autograd.grad(reference, inputs, dy)
  base = nn.functional.linear(x, layer.weight, layer.bias)
  snapshot = base.detach().clone()
  layer.frozen_compute = SimpleNamespace(project=lambda module, value: base)
  actual = layer(x)
  assert torch.equal(actual, reference)
  assert torch.equal(base, snapshot)
  for grad, want in zip(torch.autograd.grad(actual, inputs, dy), expected, strict=True):
    assert torch.equal(grad, want)


class _FakeFullAttention(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.q_proj = nn.Linear(8, 8, bias=False)
    self.k_proj = nn.Linear(8, 4, bias=False)
    self.v_proj = nn.Linear(8, 4, bias=False)
    self.o_proj = nn.Linear(8, 8, bias=False)


class _FakeLinearAttention(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.in_proj_qkv = nn.Linear(8, 16, bias=False)
    self.out_proj = nn.Linear(8, 8, bias=False)


class _FakeMlp(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.gate_proj = nn.Linear(8, 16, bias=False)


class _FakeDecoderLayer(nn.Module):
  def __init__(self, *, linear_attention: bool = False) -> None:
    super().__init__()
    if linear_attention:
      self.layer_type = "linear_attention"
      self.linear_attn = _FakeLinearAttention()
    else:
      self.layer_type = "full_attention"
      self.self_attn = _FakeFullAttention()
    self.mlp = _FakeMlp()


class _FakeGuiVlaRoot(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    language_model = nn.Module()
    language_model.layers = nn.ModuleList(
      (
        _FakeDecoderLayer(linear_attention=False),
        _FakeDecoderLayer(linear_attention=True),
      )
    )
    model = nn.Module()
    model.language_model = language_model
    self.qwen = nn.Module()
    self.qwen.model = model
    self.lm_head = nn.Linear(8, 32, bias=False)
    self.memory_bridge = nn.Linear(8, 8, bias=False)
    self.config = SimpleNamespace()


def test_attach_qwen_text_qkv_lora_targets_only_non_moe_qkv_projections():
  model = _FakeGuiVlaRoot()

  summary = attach_qwen_text_qkv_lora(model, rank=2)

  assert summary.module_names == (
    "qwen.model.language_model.layers.0.self_attn.q_proj",
    "qwen.model.language_model.layers.0.self_attn.k_proj",
    "qwen.model.language_model.layers.0.self_attn.v_proj",
    "qwen.model.language_model.layers.1.linear_attn.in_proj_qkv",
  )
  assert tuple(iter_lora_module_names(model)) == summary.module_names
  assert isinstance(model.qwen.model.language_model.layers[0].self_attn.q_proj, LoRALinear)
  assert isinstance(model.qwen.model.language_model.layers[1].linear_attn.in_proj_qkv, LoRALinear)
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_a.dtype is torch.bfloat16
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_b.dtype is torch.bfloat16
  assert not isinstance(model.qwen.model.language_model.layers[0].self_attn.o_proj, LoRALinear)
  assert not isinstance(model.qwen.model.language_model.layers[0].mlp.gate_proj, LoRALinear)
  assert summary.parameter_count == 2 * ((8 + 8) + (8 + 4) + (8 + 4) + (8 + 16))

  parameter_names = tuple(name for name, _ in model.named_parameters())
  assert "qwen.model.language_model.layers.0.self_attn.q_proj.weight" in parameter_names
  assert "qwen.model.language_model.layers.0.self_attn.q_proj.lora_a" in parameter_names
  assert "qwen.model.language_model.layers.0.self_attn.q_proj.lora_b" in parameter_names
  assert "qwen.model.language_model.layers.0.self_attn.o_proj.lora_a" not in parameter_names
  assert "qwen.model.language_model.layers.0.mlp.gate_proj.lora_a" not in parameter_names


def test_attach_qwen_text_qkv_lora_keeps_lora_parameters_on_meta_device():
  with torch.device("meta"):
    model = _FakeGuiVlaRoot()

  attach_qwen_text_qkv_lora(model, rank=2)

  q_proj = model.qwen.model.language_model.layers[0].self_attn.q_proj
  assert isinstance(q_proj, LoRALinear)
  assert q_proj.weight.is_meta is True
  assert q_proj.lora_a.is_meta is True
  assert q_proj.lora_b.is_meta is True


def test_lora_resident_trainability_freezes_base_backbone_and_trains_lora_plus_non_backbone():
  model = _FakeGuiVlaRoot()
  attach_qwen_text_qkv_lora(model, rank=2)

  summary = set_trainability_for_lora_resident_training(model)

  params = dict(model.named_parameters())
  assert params["qwen.model.language_model.layers.0.self_attn.q_proj.weight"].requires_grad is False
  assert params["qwen.model.language_model.layers.0.self_attn.q_proj.lora_a"].requires_grad is True
  assert params["qwen.model.language_model.layers.0.self_attn.q_proj.lora_b"].requires_grad is True
  assert params["qwen.model.language_model.layers.0.self_attn.o_proj.weight"].requires_grad is False
  assert params["qwen.model.language_model.layers.0.mlp.gate_proj.weight"].requires_grad is False
  assert params["lm_head.weight"].requires_grad is True
  assert params["memory_bridge.weight"].requires_grad is True
  assert summary.trainable_lora_params == summary.lora_params
  assert set(summary.trainable_layer_indices) == {0, 1}
