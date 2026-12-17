"""First-order L2 normalization with a nonspecializing row count.

This is a project-owned candidate for the Qwen linear-attention chunk path;
it is not enabled in the native model or in production by importing it. Its
arithmetic contract matches FLA's separate ``l2norm_fwd/l2norm_bwd`` kernels:
FP32 sum of squares, ``1 / sqrt(sum + eps)``, an input-dtype normalized output,
and backward computed from that *already rounded* output and FP32 rstd. That
backward is intentionally not the exact derivative of an unrounded FP32 norm.

Only contiguous, owned output/gradient storage is allocated. A strided input
or upstream gradient is made contiguous, matching FLA's input guard. Forward
stores one input-dtype output plus one FP32 scalar per row; backward allocates
one input-dtype gradient. No dense Jacobian, autotuning, or row-sized global
scratch is used. Rows (including 1 and non-aligned counts) and eps are runtime
arguments; dtype/feature width and the fixed tile specialize. Feature widths
1..512 and FP16/BF16/FP32 are supported. Empty leading dimensions are allowed.

``dynamic_l2norm`` is CUDA-only and never silently falls back to PyTorch.
``reference_dynamic_l2norm`` is a CPU-test-only custom-autograd oracle with the
same rounded-output backward contract. Both APIs support first derivatives
only. There is no implicit padding mask: even a zero row has local derivative
``dy / sqrt(eps)``. Callers must retain their existing padding/loss semantics.

Algorithm reference: FLA's L2 norm, Copyright (c) 2023-2025 Songlin Yang,
Yu Zhang, https://github.com/fla-org/flash-linear-attention . This implementation
uses explicit masked pointer arithmetic and fixed launch choices rather than
FLA's shape-specialized block pointers and autotuned NB bins.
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
_ROWS_PER_BLOCK = 16
_NUM_WARPS = 4


if triton is not None:
    @triton.jit(do_not_specialize=["ROWS", "EPS"])
    def _forward(X, Y, RSTD, ROWS, EPS, D: tl.constexpr,
                 BD: tl.constexpr, BT: tl.constexpr):
        row = tl.program_id(0) * BT + tl.arange(0, BT)
        col = tl.arange(0, BD)
        offset = row[:, None] * D + col[None, :]
        valid = (row[:, None] < ROWS) & (col[None, :] < D)
        value = tl.load(X + offset, valid, 0).to(tl.float32)
        inverse_norm = 1. / tl.sqrt(tl.sum(value * value, 1) + EPS)
        normalized = value * inverse_norm[:, None]
        tl.store(Y + offset, normalized, valid)
        tl.store(RSTD + row, inverse_norm, row < ROWS)

    @triton.jit(do_not_specialize=["ROWS"])
    def _backward(Y, RSTD, DY, DX, ROWS, D: tl.constexpr,
                  BD: tl.constexpr, BT: tl.constexpr):
        row = tl.program_id(0) * BT + tl.arange(0, BT)
        col = tl.arange(0, BD)
        offset = row[:, None] * D + col[None, :]
        valid = (row[:, None] < ROWS) & (col[None, :] < D)
        # Read the rounded forward output, not the original input. This is
        # FLA's low-precision backward policy, including its rounding error.
        normalized = tl.load(Y + offset, valid, 0).to(tl.float32)
        grad = tl.load(DY + offset, valid, 0).to(tl.float32)
        inverse_norm = tl.load(RSTD + row, row < ROWS, 0).to(tl.float32)
        result = (grad * inverse_norm[:, None]
                  - tl.sum(grad * normalized, 1)[:, None]
                  * normalized * inverse_norm[:, None])
        tl.store(DX + offset, result, valid)


def _validate_input(x, eps, *, cuda):
    if not isinstance(x, torch.Tensor):
        raise TypeError("input must be a torch tensor")
    if x.layout != torch.strided or x.dtype not in _DTYPES:
        raise ValueError("input must be a strided FP16/BF16/FP32 tensor")
    if x.ndim == 0 or not 1 <= x.shape[-1] <= _MAX_FEATURES:
        raise ValueError("feature width must be in [1,512]")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    # This API deliberately preserves FP32 arithmetic. A Python float that
    # rounds to zero/inf in FP32 would silently invalidate the eps contract.
    if not 2**-149 <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("eps must be representable as positive finite FP32")
    required_device = "cuda" if cuda else "cpu"
    if x.device.type != required_device:
        raise ValueError(f"this operation requires {required_device.upper()} tensors")
    if cuda and triton is None:
        raise RuntimeError("dynamic L2 normalization requires Triton")
    return float(eps)


def _validate_backward(y, rstd, grad_output, *, cuda):
    _validate_input(y, 1e-6, cuda=cuda)
    if not y.is_contiguous():
        raise ValueError("normalized output must be contiguous")
    if (not isinstance(rstd, torch.Tensor) or rstd.shape != y.shape[:-1]
            or rstd.dtype != torch.float32 or rstd.device != y.device
            or not rstd.is_contiguous()):
        raise ValueError("rstd must be the contiguous FP32 per-row forward result")
    if (not isinstance(grad_output, torch.Tensor) or grad_output.shape != y.shape
            or grad_output.dtype != y.dtype or grad_output.device != y.device
            or grad_output.layout != torch.strided):
        raise ValueError("output gradient must match normalized output shape, dtype, and device")


@torch.no_grad()
def dynamic_l2norm_forward(x: torch.Tensor, *, eps: float = 1e-6):
    """Low-level CUDA forward, returning owned contiguous ``(y, rstd)``.

    Shapes are ``x.shape`` and ``x.shape[:-1]`` respectively; rstd is FP32.
    This is not an autograd operation. Use ``dynamic_l2norm`` for training.
    """
    eps = _validate_input(x, eps, cuda=True)
    x = x.contiguous()
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    rows = x.numel() // x.shape[-1]
    if rows:
        with torch.cuda.device(x.device):
            _forward[(triton.cdiv(rows, _ROWS_PER_BLOCK),)](
                x, y, rstd, rows, eps, x.shape[-1],
                triton.next_power_of_2(x.shape[-1]), _ROWS_PER_BLOCK,
                num_warps=_NUM_WARPS, num_stages=1)
    return y, rstd


@torch.no_grad()
def dynamic_l2norm_backward(y: torch.Tensor, rstd: torch.Tensor,
                           grad_output: torch.Tensor):
    """Low-level first-order CUDA VJP into a new contiguous gradient tensor.

    The y/rstd must be the forward results and must remain unmodified. A
    strided upstream gradient is supported by making one contiguous copy.
    """
    _validate_backward(y, rstd, grad_output, cuda=True)
    grad_output = grad_output.contiguous()
    dx = torch.empty(y.shape, dtype=y.dtype, device=y.device)
    rows = y.numel() // y.shape[-1]
    if rows:
        with torch.cuda.device(y.device):
            _backward[(triton.cdiv(rows, _ROWS_PER_BLOCK),)](
                y, rstd, grad_output, dx, rows, y.shape[-1],
                triton.next_power_of_2(y.shape[-1]), _ROWS_PER_BLOCK,
                num_warps=_NUM_WARPS, num_stages=1)
    return dx


class _DynamicL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        y, rstd = dynamic_l2norm_forward(x, eps=eps)
        ctx.save_for_backward(y, rstd)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        y, rstd = ctx.saved_tensors
        return dynamic_l2norm_backward(y, rstd, grad_output), None


def dynamic_l2norm(x: torch.Tensor, *, eps: float = 1e-6):
    """CUDA-only differentiable L2 norm with FLA-compatible first-order VJP.

    No padding handling, dtype override, in-place mutation, or CPU fallback is
    performed. Original strided-input autograd connectivity is preserved.
    """
    eps = _validate_input(x, eps, cuda=True)
    return _DynamicL2Norm.apply(x, eps)


class _ReferenceDynamicL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        x32 = x.contiguous().float()
        rstd = 1. / torch.sqrt((x32 * x32).sum(-1) + eps)
        y = (x32 * rstd.unsqueeze(-1)).to(x.dtype)
        ctx.save_for_backward(y, rstd)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        y, rstd = ctx.saved_tensors
        y32, grad32 = y.float(), grad_output.contiguous().float()
        dx = (grad32 * rstd.unsqueeze(-1)
              - (grad32 * y32).sum(-1, keepdim=True)
              * y32 * rstd.unsqueeze(-1))
        return dx.to(y.dtype), None


def reference_dynamic_l2norm(x: torch.Tensor, *, eps: float = 1e-6):
    """CPU-test-only rounded-output VJP oracle; never production fallback.

    Numerical gradcheck of the unrounded mathematical norm is not its
    contract. Compare the explicit first-order FLA formula instead.
    """
    eps = _validate_input(x, eps, cuda=False)
    return _ReferenceDynamicL2Norm.apply(x, eps)
