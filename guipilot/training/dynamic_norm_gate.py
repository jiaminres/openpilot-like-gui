"""Project-owned dynamic-row candidate for the current FLA RMS+SiLU norm.

This module is not wired into the native model. It implements only the actual
installed ``FusedRMSNormGated`` configuration used by Qwen: RMS normalization
of x, affine weight, then a SiLU output gate::

    r = 1 / sqrt(mean(float32(x)**2, dim=-1) + eps)
    y = cast_x_dtype((float32(x) * r * float32(weight))
                     * float32(gate) * sigmoid(float32(gate)))

It does NOT gate x before computing the norm. There is no group_size or
norm_before_gate option in this API, nor bias, residual, dropout, prenorm, or
output-dtype override. A caller must leave unsupported module configurations
on their existing implementation; this candidate never silently changes them.

Backward saves input-dtype x/gate, weight, and FP32 rstd, like FLA. It recomputes
the ungated normalized activation and sigmoid in FP32, computes dx/dgate in
FP32 then casts to x/gate dtype, and reduces weight feedback in FP32 before
casting to weight dtype. This differs from using a rounded forward y in the
gate derivative. First-order autograd returns an ordinary small weight-gradient
tensor; it never writes .grad, owns a Parameter, or uses a gradient side channel.

Rows and eps are nonspecializing runtime arguments. D/dtypes/fixed tiles
specialize; there is no autotuning or NB. Weight-gradient reduction uses at
most min(SM count, 256, ceil(rows/16)) row partitions. Each program loops over
its large contiguous row range, accumulates FP32 partials in registers, and
writes one [D] partial. A deterministic second kernel reduces these partials,
without atomic operations. Global backward workspace is at most 256*D*4 bytes
(128 KiB at D=128); it is not one [D] partial per 16 input rows. At zero rows
the weight gradient is zero. Output/gradient tensors are owned and contiguous.

FP16/BF16/FP32, D=1..512 and flattenable leading dimensions are supported.
Inputs/gate must have equal dtype; weight may use any of these three dtypes.
Strided inputs/upstream gradients are made contiguous, matching input_guard.
There is no padding mask: callers retain their existing padding/loss semantics.
CUDA entry points have no CPU fallback; the separate CPU-only reference is a
small-test oracle. Importing this module does not import FLA or initialize CUDA.

Algorithm reference: FLA fused_norm_gate, Copyright (c) 2023-2025 Songlin Yang,
Yu Zhang, https://github.com/fla-org/flash-linear-attention . This independent
implementation uses fixed masked pointer tiles and runtime partition extents.
"""
from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_FEATURES = 512
_ROWS_PER_TILE = 16
_MAX_PARTIALS = 256
_WEIGHT_REDUCE_COLUMNS = 32


if triton is not None:
    @triton.jit(do_not_specialize=["ROWS", "EPS"])
    def _forward(X, G, W, Y, RSTD, ROWS, EPS,
                 D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
        row = tl.program_id(0) * BT + tl.arange(0, BT)
        col = tl.arange(0, BD)
        offsets = row[:, None] * D + col[None, :]
        valid = (row[:, None] < ROWS) & (col[None, :] < D)
        value = tl.load(X + offsets, valid, 0).to(tl.float32)
        gate = tl.load(G + offsets, valid, 0).to(tl.float32)
        weight = tl.load(W + col, col < D, 0).to(tl.float32)
        inverse_norm = 1. / tl.sqrt(tl.sum(value * value, 1) / D + EPS)
        normalized = value * inverse_norm[:, None]
        output = normalized * weight[None, :]
        # Preserve the native order: (xhat*w)*gate*sigmoid(gate), no
        # low-precision intermediate between normalization and gating.
        output = output * gate * tl.sigmoid(gate)
        tl.store(Y + offsets, output, valid)
        tl.store(RSTD + row, inverse_norm, row < ROWS)

    @triton.jit(do_not_specialize=["ROWS", "ROWS_PER_PART"])
    def _backward(X, G, W, RSTD, DY, DX, DG, DW_PARTS, ROWS, ROWS_PER_PART,
                  D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
        partition = tl.program_id(0)
        col = tl.arange(0, BD)
        weight = tl.load(W + col, col < D, 0).to(tl.float32)
        partial = tl.zeros((BT, BD), dtype=tl.float32)
        end = tl.minimum((partition + 1) * ROWS_PER_PART, ROWS)
        for start in range(partition * ROWS_PER_PART, end, BT):
            row = start + tl.arange(0, BT)
            offsets = row[:, None] * D + col[None, :]
            valid = (row[:, None] < end) & (col[None, :] < D)
            value = tl.load(X + offsets, valid, 0).to(tl.float32)
            gate = tl.load(G + offsets, valid, 0).to(tl.float32)
            grad = tl.load(DY + offsets, valid, 0).to(tl.float32)
            inverse_norm = tl.load(RSTD + row, row < end, 0).to(tl.float32)
            normalized = value * inverse_norm[:, None]
            normalized = tl.where(col[None, :] < D, normalized, 0.)
            ungated = normalized * weight[None, :]
            sigmoid = tl.sigmoid(gate)
            dgate = grad * ungated * (sigmoid + gate * sigmoid * (1. - sigmoid))
            gate_grad = grad * gate * sigmoid
            weighted_grad = gate_grad * weight[None, :]
            correction = tl.sum(normalized * weighted_grad, 1) / D
            dx = (weighted_grad - normalized * correction[:, None]) * inverse_norm[:, None]
            partial += tl.where(valid, gate_grad * normalized, 0.)
            tl.store(DX + offsets, dx, valid)
            tl.store(DG + offsets, dgate, valid)
        tl.store(DW_PARTS + partition * D + col, tl.sum(partial, 0), col < D)

    @triton.jit(do_not_specialize=["PARTS"])
    def _reduce_weight(DW_PARTS, DW, PARTS, D: tl.constexpr,
                       BP: tl.constexpr, BC: tl.constexpr):
        part = tl.arange(0, BP)
        col = tl.program_id(0) * BC + tl.arange(0, BC)
        value = tl.load(DW_PARTS + part[:, None] * D + col[None, :],
                        (part[:, None] < PARTS) & (col[None, :] < D), 0).to(tl.float32)
        tl.store(DW + col, tl.sum(value, 0), col < D)


def _validate(x, gate, weight, eps, *, cuda):
    if not all(isinstance(value, torch.Tensor) for value in (x, gate, weight)):
        raise TypeError("x, gate, and weight must be tensors")
    if any(value.layout != torch.strided or value.dtype not in _DTYPES for value in (x, gate, weight)):
        raise ValueError("x, gate, and weight must be strided FP16/BF16/FP32 tensors")
    if x.ndim == 0 or not 1 <= x.shape[-1] <= _MAX_FEATURES:
        raise ValueError("feature width must be in [1,512]")
    if gate.shape != x.shape or gate.dtype != x.dtype:
        raise ValueError("gate must match input shape and dtype")
    if weight.shape != (x.shape[-1],):
        raise ValueError("weight must have shape [feature_width]")
    if gate.device != x.device or weight.device != x.device:
        raise ValueError("input, gate, and weight must share a device")
    if isinstance(eps, bool) or not isinstance(eps, (float, int)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not 2**-149 <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("eps must be representable as positive finite FP32")
    device = "cuda" if cuda else "cpu"
    if x.device.type != device:
        raise ValueError(f"this operation requires {device.upper()} tensors")
    if cuda and triton is None:
        raise RuntimeError("dynamic norm gate requires Triton")
    return float(eps)


def _partial_plan(rows: int, max_partials: int):
    """CPU-testable row partition layout; independent of token/NB bins."""
    if type(rows) is not int or rows < 0:
        raise ValueError("rows must be a nonnegative integer")
    if type(max_partials) is not int or not 1 <= max_partials <= _MAX_PARTIALS:
        raise ValueError("max_partials must be in [1,256]")
    if not rows:
        return 0, 0
    parts = min(max_partials, (rows + _ROWS_PER_TILE - 1) // _ROWS_PER_TILE)
    return parts, (rows + parts - 1) // parts


@torch.no_grad()
def dynamic_norm_gate_forward(x: torch.Tensor, gate: torch.Tensor,
                              weight: torch.Tensor, *, eps: float = 1e-6):
    """Low-level CUDA forward -> owned contiguous (input-dtype y, FP32 rstd).

    rstd has shape x.shape[:-1]. This call is not an autograd operation.
    """
    eps = _validate(x, gate, weight, eps, cuda=True)
    x, gate, weight = (value.contiguous() for value in (x, gate, weight))
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    rows, d = x.numel() // x.shape[-1], x.shape[-1]
    if rows:
        with torch.cuda.device(x.device):
            _forward[(triton.cdiv(rows, _ROWS_PER_TILE),)](
                x, gate, weight, y, rstd, rows, eps, d, triton.next_power_of_2(d),
                _ROWS_PER_TILE, num_warps=4, num_stages=1)
    return y, rstd


@torch.no_grad()
def dynamic_norm_gate_backward(x: torch.Tensor, gate: torch.Tensor,
                               weight: torch.Tensor, rstd: torch.Tensor,
                               grad_output: torch.Tensor):
    """Low-level first-order CUDA VJP -> new contiguous (dx, dgate, dweight).

    Saved x/gate/weight and FP32 rstd must be unmodified forward inputs/state.
    Weight feedback is an ordinary returned tensor, never an in-place .grad
    update. Global partial workspace is bounded by SM count and 256*D*4 bytes.
    """
    _validate(x, gate, weight, 1e-6, cuda=True)
    if (not isinstance(rstd, torch.Tensor) or rstd.shape != x.shape[:-1]
            or rstd.device != x.device or rstd.dtype != torch.float32 or not rstd.is_contiguous()):
        raise ValueError("rstd must be the contiguous FP32 forward row state")
    if (not isinstance(grad_output, torch.Tensor) or grad_output.layout != torch.strided
            or grad_output.shape != x.shape or grad_output.device != x.device or grad_output.dtype != x.dtype):
        raise ValueError("output gradient must match input shape, dtype, and device")
    x, gate, weight, grad_output = (value.contiguous() for value in (x, gate, weight, grad_output))
    dx, dg = (torch.empty(x.shape, dtype=x.dtype, device=x.device) for _ in range(2))
    dw = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    rows, d = x.numel() // x.shape[-1], x.shape[-1]
    if not rows:
        dw.zero_()
        return dx, dg, dw
    with torch.cuda.device(x.device):
        cap = min(_MAX_PARTIALS, torch.cuda.get_device_properties(x.device).multi_processor_count)
        parts, rows_per_part = _partial_plan(rows, cap)
        partials = torch.empty((parts, d), dtype=torch.float32, device=x.device)
        _backward[(parts,)](x, gate, weight, rstd, grad_output, dx, dg, partials,
            rows, rows_per_part, d, triton.next_power_of_2(d), _ROWS_PER_TILE,
            num_warps=4, num_stages=1)
        _reduce_weight[(triton.cdiv(d, _WEIGHT_REDUCE_COLUMNS),)](
            partials, dw, parts, d, _MAX_PARTIALS, _WEIGHT_REDUCE_COLUMNS,
            num_warps=4, num_stages=1)
    return dx, dg, dw


class _DynamicNormGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        x, gate, weight = (value.contiguous() for value in (x, gate, weight))
        y, rstd = dynamic_norm_gate_forward(x, gate, weight, eps=eps)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None
        x, gate, weight, rstd = ctx.saved_tensors
        return (*dynamic_norm_gate_backward(x, gate, weight, rstd, grad_output), None)


def dynamic_norm_gate(x: torch.Tensor, gate: torch.Tensor,
                      weight: torch.Tensor, *, eps: float = 1e-6):
    """CUDA-only first-order FLA-compatible RMS(x)*weight*SiLU(gate).

    This narrow candidate has no effect on any native module until explicitly
    integrated. It accepts existing weight tensors without registering any
    parameters or modifying their persistent gradient storage.
    """
    eps = _validate(x, gate, weight, eps, cuda=True)
    return _DynamicNormGate.apply(x, gate, weight, eps)


class _ReferenceNormGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps):
        x, gate, weight = (value.contiguous() for value in (x, gate, weight))
        xf, gf, wf = x.float(), gate.float(), weight.float()
        rstd = 1. / torch.sqrt((xf * xf).mean(-1) + eps)
        y = ((xf * rstd.unsqueeze(-1) * wf) * gf * torch.sigmoid(gf)).to(x.dtype)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None
        x, gate, weight, rstd = ctx.saved_tensors
        xf, gf, wf, df = x.float(), gate.float(), weight.float(), grad_output.contiguous().float()
        inverse_norm = rstd.unsqueeze(-1)
        normalized = xf * inverse_norm
        sigmoid = torch.sigmoid(gf)
        dg = df * (normalized * wf) * (sigmoid + gf * sigmoid * (1. - sigmoid))
        gate_grad = df * gf * sigmoid
        weighted_grad = gate_grad * wf
        dx = (weighted_grad - normalized * (normalized * weighted_grad).mean(-1, keepdim=True)) * inverse_norm
        dw = (gate_grad * normalized).reshape(-1, x.shape[-1]).sum(0).to(weight.dtype)
        return dx.to(x.dtype), dg.to(gate.dtype), dw, None


def reference_dynamic_norm_gate(x: torch.Tensor, gate: torch.Tensor,
                                weight: torch.Tensor, *, eps: float = 1e-6):
    """CPU-only small-test oracle with the explicit FLA first-order contract."""
    eps = _validate(x, gate, weight, eps, cuda=False)
    return _ReferenceNormGate.apply(x, gate, weight, eps)
