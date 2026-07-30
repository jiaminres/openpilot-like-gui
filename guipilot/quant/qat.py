from __future__ import annotations

from dataclasses import dataclass
import re

import torch
from torch import nn


# QAT_TARGET_NAME_FRAGMENTS 标记需要做 W4A16 fake quant 的 routed expert 权重。
QAT_TARGET_NAME_FRAGMENTS: tuple[str, ...] = (
  ".mlp.experts.gate_up_proj",
  ".mlp.experts.down_proj",
)

# MAIN_BACKBONE_LAYER_RE 限定 QAT 只作用在 Qwen decoder layer 主干内。
MAIN_BACKBONE_LAYER_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.\d+\.")


@dataclass(frozen=True, slots=True)
class W4A16QATConfig:
  # group_size 是按多少个权重元素一组计算 scale。
  group_size: int = 128

  # group_dim 是分组所在维度，-1 表示最后一维。
  group_dim: int = -1

  # quant_min/quant_max 对应 signed int4 的 [-8, 7]。
  quant_min: int = -8
  quant_max: int = 7

  # eps 防止 scale 为 0。
  eps: float = 1e-8

  def validate(self) -> None:
    # group_size 必须为正。
    if self.group_size <= 0:
      raise ValueError("group_size must be positive")

    # signed int4 必须覆盖负数和正数。
    if self.quant_min >= 0 or self.quant_max <= 0:
      raise ValueError("signed int4 quantization requires negative and positive bounds")

    # W4 恰好有 16 个整数 level。
    if self.quant_max - self.quant_min + 1 != 16:
      raise ValueError("W4 quantization must have exactly 16 integer levels")

    # eps 必须为正。
    if self.eps <= 0:
      raise ValueError("eps must be positive")


@dataclass(frozen=True, slots=True)
class QATParameterSummary:
  # total_params 是模型全部参数元素数。
  total_params: int

  # target_params 是被识别为 QAT 目标的参数元素数。
  target_params: int

  # target_tensors 是 QAT 目标 tensor 数量。
  target_tensors: int

  # sample_target_names 保存前若干个目标名，便于日志检查。
  sample_target_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QATMaterializationSummary:
  # quantized_tensors 是实际 fake quant 的 tensor 数量。
  quantized_tensors: int

  # quantized_params 是实际 fake quant 的参数元素数。
  quantized_params: int

  # skipped_tensors 是 names 中不是 QAT 目标而跳过的 tensor 数。
  skipped_tensors: int


class _FakeQuantizeW4A16STE(torch.autograd.Function):
  @staticmethod
  def forward(ctx, weight: torch.Tensor, group_size: int, group_dim: int, quant_min: int, quant_max: int, eps: float):
    # forward 不需要保存 ctx，backward 使用 STE 直接传梯度。
    del ctx

    # 运行时参数组装成配置对象，复用同一个 fake quant 实现。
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
    # STE: 反向对 weight 直接透传 grad_output，其它超参数无梯度。
    del ctx
    return grad_output, None, None, None, None, None


def fake_quantize_w4a16_ste(weight: torch.Tensor, config: W4A16QATConfig = W4A16QATConfig()) -> torch.Tensor:
  # 训练图中使用 STE fake quant，forward 量化，backward 近似恒等。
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
  # materialize 后可用 inplace fake quant 修改工作副本，不建立 autograd 图。
  config.validate()
  with torch.no_grad():
    working_copy.copy_(_fake_quantize_w4a16(working_copy, config))
  return working_copy


def is_routed_expert_qat_parameter(name: str) -> bool:
  # 只允许 Qwen decoder layer 主干内的参数参与 QAT。
  if MAIN_BACKBONE_LAYER_RE.search(name) is None:
    return False

  # shared expert、router/gate 不属于当前 routed expert W4 目标。
  if "shared_expert" in name or ".gate." in name or "router" in name:
    return False

  # 只匹配 experts 的 gate_up_proj/down_proj。
  return any(fragment in name for fragment in QAT_TARGET_NAME_FRAGMENTS)


def summarize_qat_parameters(model: nn.Module, *, sample_limit: int = 8) -> QATParameterSummary:
  # 汇总模型中 QAT 目标参数量。
  total_params = 0
  target_params = 0
  target_tensors = 0
  sample_names: list[str] = []

  # 遍历全部参数，筛选 routed expert QAT 目标。
  for name, parameter in model.named_parameters():
    count = parameter.numel()
    total_params += count
    if not is_routed_expert_qat_parameter(name):
      continue
    target_params += count
    target_tensors += 1
    if len(sample_names) < sample_limit:
      sample_names.append(name)

  # 返回统计摘要。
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
  # 对已 materialize 的 routed expert 参数执行 inplace fake quant。
  config.validate()
  params = dict(model.named_parameters())
  quantized_tensors = 0
  quantized_params = 0
  skipped_tensors = 0
  for name in names:
    # 非目标 tensor 计入 skipped，不报错。
    if not is_routed_expert_qat_parameter(name):
      skipped_tensors += 1
      continue
    parameter = params[name]

    # meta 参数没有真实存储，不能 fake quant。
    if parameter.is_meta:
      raise RuntimeError(f"QAT target parameter is still on meta device: {name}")

    # 对 parameter.data 的工作副本做 fake quant。
    fake_quantize_w4a16_inplace_(parameter.data, config)
    quantized_tensors += 1
    quantized_params += parameter.numel()

  # 返回本次 materialization 后处理统计。
  return QATMaterializationSummary(
    quantized_tensors=quantized_tensors,
    quantized_params=quantized_params,
    skipped_tensors=skipped_tensors,
  )


def _fake_quantize_w4a16(weight: torch.Tensor, config: W4A16QATConfig) -> torch.Tensor:
  # expert weight 至少应为矩阵，低于 2D 没有分组量化意义。
  if weight.ndim < 2:
    raise ValueError("W4A16 expert weight quantization expects at least a 2D tensor")

  # group_dim 允许负索引，先转为正索引。
  group_dim = config.group_dim if config.group_dim >= 0 else weight.ndim + config.group_dim
  if group_dim < 0 or group_dim >= weight.ndim:
    raise ValueError(f"group_dim {config.group_dim} out of range for tensor rank {weight.ndim}")

  # 把分组维挪到最后，便于 reshape 成 [..., groups, group_size]。
  moved = weight.movedim(group_dim, -1)
  original_group_dim = moved.shape[-1]

  # 若最后一维不能整除 group_size，则右侧补零。
  pad = (-original_group_dim) % config.group_size
  if pad:
    moved = torch.nn.functional.pad(moved, (0, pad))

  # grouped 形状为 [..., group_count, group_size]。
  grouped = moved.reshape(*moved.shape[:-1], -1, config.group_size)

  # 每组用 max abs 计算 scale。
  max_abs = grouped.abs().amax(dim=-1, keepdim=True)
  scale = torch.clamp(max_abs / float(config.quant_max), min=config.eps)

  # round+clamp 得到 int4 数值，再乘 scale 反量化回浮点。
  quantized = torch.round(grouped / scale).clamp(config.quant_min, config.quant_max)
  dequantized = quantized * scale

  # 展平回移动后的形状，并去掉 padding。
  restored = dequantized.reshape(*moved.shape[:-1], moved.shape[-1])
  if pad:
    restored = restored[..., :original_group_dim]

  # 维度移回原位，并保持原 dtype。
  return restored.movedim(-1, group_dim).to(dtype=weight.dtype)
