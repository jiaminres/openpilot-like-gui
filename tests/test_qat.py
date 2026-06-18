import torch
from torch import nn

from guipilot.quant import (
  W4A16QATConfig,
  fake_quantize_routed_expert_parameters_inplace_,
  fake_quantize_w4a16_inplace_,
  fake_quantize_w4a16_ste,
)
from guipilot.quant.qat import is_routed_expert_qat_parameter, summarize_qat_parameters


def test_w4a16_fake_quant_preserves_shape_dtype_and_ste_gradient():
  weight = torch.linspace(-1.0, 1.0, steps=15, dtype=torch.float32).reshape(3, 5).requires_grad_(True)
  config = W4A16QATConfig(group_size=4, group_dim=1)

  out = fake_quantize_w4a16_ste(weight, config)
  assert out.shape == weight.shape
  assert out.dtype == weight.dtype

  out.sum().backward()
  assert torch.allclose(weight.grad, torch.ones_like(weight))


def test_w4a16_default_group_dim_matches_stacked_expert_k_axis():
  expert_weight = torch.randn(2, 3, 9, dtype=torch.float32, requires_grad=True)

  out = fake_quantize_w4a16_ste(expert_weight, W4A16QATConfig(group_size=4))

  assert out.shape == expert_weight.shape
  out.square().mean().backward()
  assert expert_weight.grad is not None


def test_w4a16_inplace_mutates_working_copy_only():
  original = torch.tensor([[0.0, 0.1, 0.2, 0.3, 1.0]], dtype=torch.float32)
  working = original.clone()

  returned = fake_quantize_w4a16_inplace_(working, W4A16QATConfig(group_size=4, group_dim=1))

  assert returned is working
  assert torch.equal(original, torch.tensor([[0.0, 0.1, 0.2, 0.3, 1.0]], dtype=torch.float32))
  assert working.shape == original.shape


def test_routed_expert_qat_parameter_filter():
  assert is_routed_expert_qat_parameter("model.language_model.layers.0.mlp.experts.gate_up_proj.weight")
  assert is_routed_expert_qat_parameter("model.language_model.layers.0.mlp.experts.down_proj.weight")
  assert not is_routed_expert_qat_parameter("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")
  assert not is_routed_expert_qat_parameter("model.language_model.layers.0.self_attn.q_proj.weight")
  assert not is_routed_expert_qat_parameter("model.language_model.layers.0.mlp.gate.weight")
  assert not is_routed_expert_qat_parameter("model.language_model.mtp.layers.0.mlp.experts.down_proj")


def test_qat_parameter_summary_counts_only_targets():
  class FakeParam:
    def __init__(self, count):
      self._count = count

    def numel(self):
      return self._count

  class FakeModel:
    def named_parameters(self):
      return iter(
        [
          ("model.language_model.layers.0.mlp.experts.gate_up_proj", FakeParam(10)),
          ("model.language_model.layers.0.mlp.experts.down_proj", FakeParam(20)),
          ("model.language_model.layers.0.mlp.shared_expert.down_proj.weight", FakeParam(30)),
        ]
      )

  summary = summarize_qat_parameters(FakeModel())

  assert summary.total_params == 60
  assert summary.target_params == 30
  assert summary.target_tensors == 2


def test_fake_quantize_routed_expert_parameters_inplace_only_mutates_targets():
  model = FakeQwenExpertModel()
  target_name = "qwen.model.language_model.layers.0.mlp.experts.gate_up_proj.weight"
  non_target_name = "qwen.model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
  with torch.no_grad():
    dict(model.named_parameters())[target_name].copy_(torch.linspace(-1.0, 1.0, steps=15).reshape(3, 5))
    dict(model.named_parameters())[non_target_name].fill_(0.125)
  target_before = dict(model.named_parameters())[target_name].detach().clone()
  non_target_before = dict(model.named_parameters())[non_target_name].detach().clone()

  summary = fake_quantize_routed_expert_parameters_inplace_(
    model,
    (target_name, non_target_name),
    W4A16QATConfig(group_size=4, group_dim=1),
  )

  assert summary.quantized_tensors == 1
  assert summary.quantized_params == 15
  assert summary.skipped_tensors == 1
  assert not torch.equal(dict(model.named_parameters())[target_name], target_before)
  assert torch.equal(dict(model.named_parameters())[non_target_name], non_target_before)


class FakeQwenExpertModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.qwen = nn.Module()
    self.qwen.model = nn.Module()
    self.qwen.model.language_model = nn.Module()
    self.qwen.model.language_model.layers = nn.ModuleList([FakeQwenExpertLayer()])


class FakeQwenExpertLayer(nn.Module):
  def __init__(self):
    super().__init__()
    self.mlp = nn.Module()
    self.mlp.experts = nn.Module()
    self.mlp.experts.gate_up_proj = nn.Linear(5, 3, bias=False)
    self.mlp.shared_expert = nn.Module()
    self.mlp.shared_expert.down_proj = nn.Linear(5, 3, bias=False)
