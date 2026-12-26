"""Experimental SM120 projection kernels. Never imported by the trainer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from guipilot.inference.w4a8_ops import _unpack_prmt
from guipilot.quant.training_kernels import _mx_unpack, mx_quant


@triton.jit
def _fold_quant(DY, FACTORS, Q, S, K: tl.constexpr, SR, SK, WIDTH: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, WIDTH)
    x = tl.load(DY + r * SR + c * SK, c < K, 0.0).to(tl.float32)
    x *= tl.load(FACTORS + c, c < K, 0.0)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-30) * (1.0 / 448.0)
    tl.store(S + r, scale)
    # Match torch.reciprocal even on E4M3 halfway cases.
    inverse = tl.div_rn(tl.full((), 1.0, tl.float32), scale)
    tl.store(Q + r * K + c, (x * inverse).to(tl.float8e4nv), c < K)


def fold_quant(x, factors):
    """FP32 multiplication + dynamic quantization, without a full intermediate dY."""
    m, k = x.shape
    if factors.shape != (k,) or factors.dtype != torch.float32 or not factors.is_contiguous():
        raise ValueError("Need the forward W row factors")
    q = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((m,), dtype=torch.float32)
    _fold_quant[(m,)](
        x, factors, q, scale, k, *x.stride(), triton.next_power_of_2(k), num_warps=4 if k <= 4096 else 8
    )
    return q, scale


def weight_factors(packed, scales, *, transpose=True):
    """Reuse only the original measurement pass, with no full FP8 allocation."""
    n, k = packed.shape[0], packed.shape[1] * 8
    factors = torch.zeros(k if transpose else n, device=packed.device, dtype=torch.float32)
    # MEASURE is compile-time True: the Q pointer is unused.
    _mx_unpack[(n // 32, k // 128)](packed, scales, None, factors, n, k, transpose, True)
    return factors


@triton.jit
def _indices(M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    if GROUP:
        start = (pid // (GROUP * (N // BN))) * GROUP
        local = pid % (GROUP * (N // BN))
        span = tl.minimum(tl.cdiv(M, BM) - start, GROUP)
        return start + local % span, local // span
    else:
        return pid // (N // BN), pid % (N // BN)


@triton.jit
def _fused_fwd(
    X,
    SX,
    W,
    SW,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP: tl.constexpr,
):
    im, jn = _indices(M, N, BM, BN, GROUP)
    rows = im * BM + tl.arange(0, BM)
    cols = jn * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    sa = tl.full((BM, 4), 127, tl.uint8)
    sb = tl.full((BN, 4), 127, tl.uint8)
    for g in range(K // 128):
        x = tl.load(X + rows[:, None] * K + g * 128 + tl.arange(0, 128)[None, :], rows[:, None] < M, 0.0)
        raw = tl.load(W + cols[:, None] * (K // 2) + g * 64 + tl.arange(0, 64)[None, :])
        b = _unpack_prmt(raw)
        scale = tl.load(SW + cols * (K // 128) + g).to(tl.float32)
        partial = tl.dot_scaled(x, sa, "e4m3", tl.trans(b), sb, "e4m3")
        acc += partial * scale[None, :]
    acc *= tl.load(SX + rows, rows < M, 0.0)[:, None]
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _exact_fwd(
    X,
    SX,
    W,
    SW,
    ROW,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Control: fuse the existing weight rounding into the GEMM, leaving
    # only the global intermediate storage different from the baseline.
    im, jn = _indices(M, N, BM, BN, GROUP)
    rows = im * BM + tl.arange(0, BM)
    cols = jn * BN + tl.arange(0, BN)
    scale = tl.load(ROW + cols)
    inv = 1.0 / scale
    acc = tl.full((BM, BN), 0.0, tl.float32)
    sa = tl.full((BM, 4), 127, tl.uint8)
    sb = tl.full((BN, 4), 127, tl.uint8)
    for g in range(K // 128):
        x = tl.load(X + rows[:, None] * K + g * 128 + tl.arange(0, 128)[None, :], rows[:, None] < M, 0.0)
        raw = tl.load(W + cols[:, None] * (K // 2) + g * 64 + tl.arange(0, 64)[None, :])
        sf = tl.load(SW + cols * (K // 128) + g).to(tl.float32)
        tile = (_unpack_prmt(raw).to(tl.float32) * sf[:, None]).to(tl.bfloat16).to(tl.float32)
        b = (tile * inv[:, None]).to(tl.float8e4nv)
        acc = tl.dot_scaled(x, sa, "e4m3", tl.trans(b), sb, "e4m3", acc=acc)
    acc *= tl.load(SX + rows, rows < M, 0.0)[:, None]
    acc *= scale[None, :]
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


@triton.jit
def _direct_dx(
    DY,
    SY,
    W,
    SW,
    COL,
    DX,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    PACKED: tl.constexpr,
):
    # Here N = original input width, K = original output width. Both
    # candidates read W in its original order, never W.T.contiguous().
    im, jn = _indices(M, N, BM, BN, GROUP)
    rows = im * BM + tl.arange(0, BM)
    cols = jn * BN + tl.arange(0, BN)
    sa = tl.full((BM, BK // 32), 127, tl.uint8)
    sb = tl.full((BN, BK // 32), 127, tl.uint8)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    if PACKED:
        # All columns of this tile lie in one original group. Distinct
        # REDUCTION rows have distinct W4 scales, so fold BEFORE the MMA.
        tl.static_assert(128 % BN == 0)
        sc = tl.load(COL + cols)
        inv = 1.0 / sc
    for g in range(K // BK):
        z = g * BK + tl.arange(0, BK)
        dy = tl.load(DY + rows[:, None] * K + z[None, :], rows[:, None] < M, 0.0)
        if PACKED:
            raw = tl.load(W + z[:, None] * (N // 2) + jn * (BN // 2) + tl.arange(0, BN // 2)[None, :])
            sf = tl.load(SW + z * (N // 128) + (jn * BN) // 128).to(tl.float32)
            weight = _unpack_prmt(raw).to(tl.float32)
            tile = (weight * sf[:, None]).to(tl.bfloat16).to(tl.float32)
            b = (tile * inv[None, :]).to(tl.float8e4nv)
        else:
            b = tl.load(W + z[:, None] * N + cols[None, :])
        acc = tl.dot_scaled(dy, sa, "e4m3", b, sb, "e4m3", acc=acc)
    acc *= tl.load(SY + rows, rows < M, 0.0)[:, None]
    if PACKED:
        acc *= sc[None, :]
    tl.store(DX + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


def project(mode, x, w, scales, *, factors=None, tile=None, debug=None):
    """Forward: fused W4 group scales or exact baseline rounding. dX: saved W8 or packed W4."""
    m, k = x.shape
    forward = mode in ("fused", "exact")
    n = w.shape[0] if forward else w.shape[1] * (8 if mode == "packed" else 1)
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not w.is_contiguous()
        or w.device != x.device
        or n % 128
        or k % 128
        or not min(m, n, k)
        or max(m * k, m * n, n * k) >= 2**31
    ):
        raise ValueError("Unaligned SM120 test projection")
    if mode == "reuse":
        if w.dtype != torch.float8_e4m3fn or w.shape != (k, n) or factors is None or factors.device != x.device:
            raise ValueError("Expected saved W8[K,N] and forward row factors")
    elif mode in ("packed", "fused", "exact"):
        shape = (n, k) if forward else (k, n)
        if (
            w.dtype != torch.int32
            or w.shape != (shape[0], shape[1] // 8)
            or not scales.is_contiguous()
            or scales.device != x.device
            or scales.shape != (shape[0], shape[1] // 128)
            or scales.dtype != torch.bfloat16
        ):
            raise ValueError("Expected native packed W4 groups")
        if mode != "fused" and (
            factors is None
            or factors.device != x.device
            or factors.dtype != torch.float32
            or not factors.is_contiguous()
            or factors.shape != (n,)
        ):
            raise ValueError("Expected one scale per output channel")
    else:
        raise ValueError(mode)
    bm, bn, bk, warps, stages = tile or layout(mode, m, n, k)
    if n % bn or k % bk or (forward and bk != 128):
        raise ValueError("Incompatible tile")
    group = 32 if m >= 8192 and k >= 4096 else 0
    grid = (triton.cdiv(m, bm) * (n // bn),)
    a, sa = fold_quant(x, factors) if mode == "reuse" else mx_quant(x)
    out = x.new_empty((m, n))
    if mode == "fused":
        kernel = _fused_fwd[grid](
            a, sa, w.view(torch.uint8), scales, out, m, n, k, bm, bn, group, num_warps=warps, num_stages=stages
        )
    elif mode == "exact":
        kernel = _exact_fwd[grid](
            a,
            sa,
            w.view(torch.uint8),
            scales,
            factors,
            out,
            m,
            n,
            k,
            bm,
            bn,
            group,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        kernel = _direct_dx[grid](
            a,
            sa,
            w.view(torch.uint8) if mode == "packed" else w,
            scales,
            factors,
            out,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            group,
            mode == "packed",
            num_warps=warps,
            num_stages=stages,
        )
    if debug is not None:
        debug.update(kernel=kernel, tile=(bm, bn, bk, warps, stages))
    return out


def layout(mode, m, n, k):
    if mode == "reuse":
        return (128 if m >= 2048 else 64, 128, 64, 4, 3)
    if mode in ("fused", "exact"):
        if m >= 2048:
            return (128, 128, 128, 8, 3)
        return (64, 128, 128, 4, 3)
    if m <= 256 and n <= 6144:
        return (128, 32, 128, 4, 2)
    return (128, 128, 64, 4, 3)
