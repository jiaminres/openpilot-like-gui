from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _extension_module():
  # 生产构建会把 C++ 扩展编译成 guipilot._cpu_adamw_ext；这里不触发运行时 JIT。
  try:
    from guipilot import _cpu_adamw_ext
  except ImportError:
    return None
  return _cpu_adamw_ext


def fused_cpu_adamw_available() -> bool:
  # 只报告扩展是否已经构建并可导入，不在检查函数里悄悄退回慢路径。
  return _extension_module() is not None


def adamw_bf16_grad_fp32_master_(
  *,
  parameter: torch.Tensor,
  gradient: torch.Tensor,
  exp_avg: torch.Tensor,
  exp_avg_sq: torch.Tensor,
  beta1: float,
  beta2: float,
  eps: float,
  step_size: float,
  bias_correction2_sqrt: float,
  weight_decay_scale: float | None,
) -> None:
  # 该 fused op 只覆盖生产热路径：CPU fp32 master/m/v + CPU bf16 gradient。
  extension = _extension_module()
  if extension is None:
    raise RuntimeError(
      "guipilot._cpu_adamw_ext is not built; set GUIPILOT_BUILD_CPU_ADAMW_EXT=1 "
      "and run `python setup.py build_ext --inplace`"
    )

  # Python 层先做 dtype 断言，错误信息比 C++ 层更贴近调用方。
  if parameter.dtype is not torch.float32:
    raise TypeError("fused CPU AdamW requires float32 parameter")
  if gradient.dtype is not torch.bfloat16:
    raise TypeError("fused CPU AdamW requires bfloat16 gradient")
  if exp_avg.dtype is not torch.float32 or exp_avg_sq.dtype is not torch.float32:
    raise TypeError("fused CPU AdamW requires float32 moment tensors")

  extension.adamw_bf16_grad_fp32_master_(
    parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    float(beta1),
    float(beta2),
    float(eps),
    float(step_size),
    float(bias_correction2_sqrt),
    weight_decay_scale,
  )


def adamw_bf16_grad_fp32_master_tensors_(
  *,
  parameters: list[torch.Tensor],
  gradients: list[torch.Tensor],
  exp_avgs: list[torch.Tensor],
  exp_avg_sqs: list[torch.Tensor],
  beta1: float,
  beta2: float,
  eps: float,
  step_size: float,
  bias_correction2_sqrt: float,
  weight_decay_scale: float | None,
) -> None:
  # 整组参数一次进入 C++，避免 Python 按 chunk/按参数反复调度。
  extension = _extension_module()
  if extension is None:
    raise RuntimeError(
      "guipilot._cpu_adamw_ext is not built; set GUIPILOT_BUILD_CPU_ADAMW_EXT=1 "
      "and run `python setup.py build_ext --inplace`"
    )

  extension.adamw_bf16_grad_fp32_master_tensors_(
    parameters,
    gradients,
    exp_avgs,
    exp_avg_sqs,
    float(beta1),
    float(beta2),
    float(eps),
    float(step_size),
    float(bias_correction2_sqrt),
    weight_decay_scale,
  )
