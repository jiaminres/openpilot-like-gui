from __future__ import annotations

from dataclasses import dataclass
import re

import torch
from torch import nn


QAT_TARGET_NAME_FRAGMENTS: tuple[str, ...] = (
  ".mlp.experts.gate_up_proj",
  ".mlp.experts.down_proj",
)

MAIN_BACKBONE_LAYER_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.\d+\.")


@dataclass(frozen=True, slots=True)
class W4A16QATConfig:
  group_size: int = 128
  group_dim: int = -1
  quant_min: int = -8
  quant_max: int = 7
  eps: float = 1e-8

  def validate(self) -> None:
    if self.group_size <= 0:
      raise ValueError("group_size must be positive")
    if self.quant_min >= 0 or self.quant_max <= 0:
      raise ValueError("signed int4 quantization requires negative and positive bounds")
    if self.quant_max - self.quant_min + 1 != 16:
      raise ValueError("W4 quantization must have exactly 16 integer levels")
    if self.eps <= 0:
      raise ValueError("eps must be positive")


@dataclass(frozen=True, slots=True)
class QATParameterSummary:
  total_params: int
  target_params: int
  target_tensors: int
  sample_target_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QATMaterializationSummary:
  quantized_tensors: int
  quantized_params: int
  skipped_tensors: int


class _FakeQuantizeW4A16STE(torch.autograd.Function):
  @staticmethod
  def forward(ctx, weight: torch.Tensor, group_size: int, group_dim: int, quant_min: int, quant_max: int, eps: float):
    del ctx
    config = W4A16QATConfig(
      group_size=int(group_size),
      group_dim=int(group_dim),
      quant_min=int(quant_min),
      quant_max=int(quant_max),
      eps=float(eps),
    )
    return _fake_quantize_w4a16(weight, config)

  @staticmethod
  def backward(ctx, grad_output: torch.Tensor):
    del ctx
    return grad_output, None, None, None, None, None


def fake_quantize_w4a16_ste(weight: torch.Tensor, config: W4A16QATConfig = W4A16QATConfig()) -> torch.Tensor:
  config.validate()
  return _FakeQuantizeW4A16STE.apply(
    weight,
    config.group_size,
    config.group_dim,
    config.quant_min,
    config.quant_max,
    config.eps,
  )


def fake_quantize_w4a16_inplace_(working_copy: torch.Tensor, config: W4A16QATConfig = W4A16QATConfig()) -> torch.Tensor:
  config.validate()
  with torch.no_grad():
    working_copy.copy_(_fake_quantize_w4a16(working_copy, config))
  return working_copy


def is_routed_expert_qat_parameter(name: str) -> bool:
  if MAIN_BACKBONE_LAYER_RE.search(name) is None:
    return False
  if "shared_expert" in name or ".gate." in name or "router" in name:
    return False
  return any(fragment in name for fragment in QAT_TARGET_NAME_FRAGMENTS)


def summarize_qat_parameters(model: nn.Module, *, sample_limit: int = 8) -> QATParameterSummary:
  total_params = 0
  target_params = 0
  target_tensors = 0
  sample_names: list[str] = []

  for name, parameter in model.named_parameters():
    count = parameter.numel()
    total_params += count
    if not is_routed_expert_qat_parameter(name):
      continue
    target_params += count
    target_tensors += 1
    if len(sample_names) < sample_limit:
      sample_names.append(name)

  return QATParameterSummary(
    total_params=total_params,
    target_params=target_params,
    target_tensors=target_tensors,
    sample_target_names=tuple(sample_names),
  )


def fake_quantize_routed_expert_parameters_inplace_(
  model: nn.Module,
  names: tuple[str, ...],
  config: W4A16QATConfig = W4A16QATConfig(),
) -> QATMaterializationSummary:
  config.validate()
  params = dict(model.named_parameters())
  quantized_tensors = 0
  quantized_params = 0
  skipped_tensors = 0
  for name in names:
    if not is_routed_expert_qat_parameter(name):
      skipped_tensors += 1
      continue
    parameter = params[name]
    if parameter.is_meta:
      raise RuntimeError(f"QAT target parameter is still on meta device: {name}")
    fake_quantize_w4a16_inplace_(parameter.data, config)
    quantized_tensors += 1
    quantized_params += parameter.numel()
  return QATMaterializationSummary(
    quantized_tensors=quantized_tensors,
    quantized_params=quantized_params,
    skipped_tensors=skipped_tensors,
  )


def _fake_quantize_w4a16(weight: torch.Tensor, config: W4A16QATConfig) -> torch.Tensor:
  if weight.ndim < 2:
    raise ValueError("W4A16 expert weight quantization expects at least a 2D tensor")

  group_dim = config.group_dim if config.group_dim >= 0 else weight.ndim + config.group_dim
  if group_dim < 0 or group_dim >= weight.ndim:
    raise ValueError(f"group_dim {config.group_dim} out of range for tensor rank {weight.ndim}")

  moved = weight.movedim(group_dim, -1)
  original_group_dim = moved.shape[-1]
  pad = (-original_group_dim) % config.group_size
  if pad:
    moved = torch.nn.functional.pad(moved, (0, pad))

  grouped = moved.reshape(*moved.shape[:-1], -1, config.group_size)
  max_abs = grouped.abs().amax(dim=-1, keepdim=True)
  scale = torch.clamp(max_abs / float(config.quant_max), min=config.eps)
  quantized = torch.round(grouped / scale).clamp(config.quant_min, config.quant_max)
  dequantized = quantized * scale
  restored = dequantized.reshape(*moved.shape[:-1], moved.shape[-1])
  if pad:
    restored = restored[..., :original_group_dim]
  return restored.movedim(-1, group_dim).to(dtype=weight.dtype)
