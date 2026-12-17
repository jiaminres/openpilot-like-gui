"""Training-only projection kernels. E4M3 values, E8M0 scales, FP32 accumulation."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(W, S, OUT, N: tl.constexpr, K: tl.constexpr, TRANS: tl.constexpr):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    word = tl.load(W + i[:, None] * (K // 8) + j[None, :] // 8, i[:, None] < N, 0)
    scale = tl.load(S + i * (K // 128) + tl.program_id(1), i < N, 0.)
    q = ((word >> (4 * (j[None, :] % 8))) & 15) - 8
    w = q.to(tl.float32) * scale[:, None].to(tl.float32)
    if TRANS:
        tl.store(OUT + j[:, None] * N + i[None, :], tl.trans(w), i[None, :] < N)
    else:
        tl.store(OUT + i[:, None] * K + j[None, :], w, i[:, None] < N)


def unpack(packed, scale, transpose=False):
    n, words = packed.shape
    k = words * 8
    out = torch.empty((k, n) if transpose else (n, k), dtype=torch.bfloat16, device=packed.device)
    _unpack[(triton.cdiv(n, 32), k // 128)](packed.contiguous(), scale.contiguous(), out, n, k, transpose)
    return out


@triton.jit
def _mx_exponent(groups):
    maximum = tl.max(tl.abs(groups), 1)
    exp = tl.ceil(tl.log2(tl.maximum(maximum, 1.e-30) / 448.))
    return tl.maximum(-126., tl.minimum(exp, 127.))


@triton.jit
def _mx_quant(X, Q, S, COUNT, BLOCK: tl.constexpr, REUSE: tl.constexpr):
    block = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = block[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + offsets, block[:, None] < COUNT, 0.).to(tl.float32)
    if REUSE:
        exponent = tl.load(S + block, block < COUNT, 127).to(tl.float32) - 127.
    else:
        exponent = _mx_exponent(x)
        tl.store(S + block, (exponent + 127.).to(tl.uint8), block < COUNT)
    scaled = x * tl.exp2(-exponent)[:, None]
    tl.store(Q + offsets, scaled.to(tl.float8e4nv), block[:, None] < COUNT)


def _mx_scales(x, shape, cached):
    if cached is None:
        return torch.empty(shape, dtype=torch.uint8, device=x.device)
    if (cached.dtype != torch.uint8 or cached.device != x.device
            or not cached.is_contiguous() or cached.shape != shape):
        raise ValueError("MXFP8 scale cache does not match the projection")
    return cached


@triton.jit
def _mx_strided(X, Q, S, M, K: tl.constexpr, OUT_M, OUT_K: tl.constexpr,
                ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
                REUSE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # Fuse padding and, for dX, transposition into the E4M3 store. This
    # avoids a temporary BF16 copy of a visual MLP matrix or its input.
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    x = tl.load(X + i[:, None] * ROW_STRIDE + j[None, :] * COL_STRIDE,
                (i[:, None] < M) & (j[None, :] < K), 0.).to(tl.float32)
    groups = tl.reshape(x, (BM * (BK // 32), 32))
    col = tl.program_id(1) * (BK // 32) + tl.arange(0, BK // 32)
    offsets = i[:, None] * (OUT_K // 32) + col[None, :]
    if REUSE:
        raw = tl.load(S + offsets, i[:, None] < OUT_M, 127)
        exponent = tl.reshape(raw.to(tl.float32), (BM * (BK // 32),)) - 127.
    else:
        exponent = _mx_exponent(groups)
        raw = tl.reshape((exponent + 127.).to(tl.uint8), (BM, BK // 32))
        tl.store(S + offsets, raw, i[:, None] < OUT_M)
    q = tl.reshape((groups * tl.exp2(-exponent)[:, None]).to(tl.float8e4nv), (BM, BK))
    tl.store(Q + i[:, None] * OUT_K + j[None, :], q, i[:, None] < OUT_M)


def mx_quant(x, *, cached=None, padded_shape=None):
    if x.ndim != 2 or not x.is_cuda or not x.numel():
        raise ValueError("Expected nonempty CUDA matrix")
    rows, k = x.shape if padded_shape is None else padded_shape
    if k % 32 or k < x.shape[1] or rows < x.shape[0]:
        raise ValueError("Expected CUDA matrix with complete MX groups of 32")
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = _mx_scales(x, (rows, k // 32), cached)
    if x.is_contiguous() and (rows, k) == x.shape:
        _mx_quant[(triton.cdiv(scales.numel(), 32),)](x, q, scales, scales.numel(), 32, cached is not None)
    else:
        bm, bk = (64, 32) if x.stride(0) == 1 or k % 128 else (16, 128)
        _mx_strided[(triton.cdiv(rows, bm), k // bk)](
            x, q, scales, *x.shape, rows, k, *x.stride(), cached is not None, bm, bk, num_warps=4)
    return q, scales


@triton.jit
def _mx_unpack(W, S, Q, QS, N: tl.constexpr, K: tl.constexpr, TRANS: tl.constexpr,
               REUSE: tl.constexpr):
    # A 32x128 tile fits exactly one W4 scale group per input row and
    # contains entire MX groups in either direction, including dX.
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    word = tl.load(W + row[:, None] * (K // 8) + col[None, :] // 8)
    scale = tl.load(S + row * (K // 128) + tl.program_id(1))
    value = ((word >> (4 * (col[None, :] % 8))) & 15) - 8
    # Preserve the BF16 rounding of the reference, without materializing it.
    tile = (value.to(tl.float32) * scale[:, None].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if TRANS:
        groups = tl.trans(tile)
        offsets = col * (N // 32) + tl.program_id(0)
    else:
        groups = tl.reshape(tile, (128, 32))
        offsets = tl.reshape(row[:, None] * (K // 32) + tl.program_id(1) * 4
                             + tl.arange(0, 4)[None, :], (128,))
    if REUSE:
        exponent = tl.load(QS + offsets).to(tl.float32) - 127.
    else:
        exponent = _mx_exponent(groups)
        tl.store(QS + offsets, (exponent + 127.).to(tl.uint8))
    scaled = (groups * tl.exp2(-exponent)[:, None]).to(tl.float8e4nv)
    if TRANS:
        tl.store(Q + col[:, None] * N + row[None, :], scaled)
    else:
        tl.store(Q + row[:, None] * K + col[None, :], tl.reshape(scaled, (32, 128)))


def mx_packed(packed, scale, transpose=False, *, cached=None):
    n, words = packed.shape
    k = words * 8
    if (not packed.is_cuda or packed.dtype != torch.int32 or scale.dtype != torch.bfloat16
            or n % 32 or k % 128 or scale.shape != (n, k // 128) or scale.device != packed.device):
        raise ValueError("Expected SM120 W4 group-128 packed weights and BF16 scales")
    rows, cols = (k, n) if transpose else (n, k)
    q = torch.empty((rows, cols), device=packed.device, dtype=torch.float8_e4m3fn)
    s = _mx_scales(packed, (rows, cols // 32), cached)
    _mx_unpack[(n // 32, k // 128)](
        packed.contiguous(), scale.contiguous(), q, s, n, k, transpose, cached is not None)
    return q, s


@triton.jit
def _mx_mm(A, AS, B, BS, C, M, N: tl.constexpr, K: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr = 0):
    if GROUP:
        # Walk adjacent B tiles within a bounded row band, so both operands
        # can be reused in L2 even when M is much longer than a private batch.
        pid = tl.program_id(0)
        nblocks = tl.cdiv(N, BN)
        start = (pid // (GROUP * nblocks)) * GROUP
        local = pid % (GROUP * nblocks)
        span = tl.minimum(tl.cdiv(M, BM) - start, GROUP)
        i = (start + local % span) * BM + tl.arange(0, BM)
        j = (local // span) * BN + tl.arange(0, BN)
    else:
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for step in range(K // BK):
        col = step * BK + tl.arange(0, BK)
        group = step * (BK // 32) + tl.arange(0, BK // 32)
        a = tl.load(A + i[:, None] * K + col[None, :], i[:, None] < M, 0.)
        b = tl.load(B + j[:, None] * K + col[None, :], j[:, None] < N, 0.)
        sa = tl.load(AS + i[:, None] * (K // 32) + group[None, :], i[:, None] < M, 127)
        sb = tl.load(BS + j[:, None] * (K // 32) + group[None, :], j[:, None] < N, 127)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc=acc)
    tl.store(C + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


def mx_linear(x, weight, *, inspect=None):
    k = x.shape[1]
    if k % 128 or weight.shape[1] != k or not x.is_cuda or weight.device != x.device:
        raise ValueError("Expected aligned CUDA matrices [M,K] [N,K]")
    return mx_apply(x, *mx_quant(weight), inspect=inspect)


def mx_apply(x, b, sb, *, inspect=None):
    """Quantize dynamic X or dY on every call. Only the weight side may be reused."""
    m, k = x.shape
    n = b.shape[0]
    if (b.shape != (n, k) or k % 128 or not k or not n or not m
            or b.dtype != torch.float8_e4m3fn or not b.is_contiguous()
            or sb.shape != (n, k // 32) or sb.dtype != torch.uint8 or not sb.is_contiguous()
            or x.device != b.device or sb.device != x.device):
        raise ValueError("Bad MXFP8 operand or block scale layout")
    a, sa = mx_quant(x)
    result = x.new_empty(m, n)
    # SM120: larger M tiles reuse B on long prefills and batched suffixes.
    # Small history deltas need more independent CTAs, especially narrow K/V.
    bm = 128 if m >= 1024 else 64
    bn = 64 if m < 1024 and n <= 1024 else 128
    group = 32 if m >= 8192 and k >= 4096 else 0
    rows, cols = triton.cdiv(m, bm), triton.cdiv(n, bn)
    grid = (rows * cols,) if group else (rows, cols)
    kernel = _mx_mm[grid](
        a, sa, b, sb, result, m, n, k, bm, bn, 128, group,
        num_warps=4, num_stages=3 if m < 256 or bn == 64 else 2)
    if inspect is not None:
        inspect["kernel"] = kernel
        inspect["tile"] = (bm, bn, 128)
        inspect["group"] = group
    return result


def mx_packed_linear(x, packed, scale, *, transpose):
    b, sb = mx_packed(packed, scale, transpose)
    if x.device != b.device or x.ndim != 2 or x.shape[1] != b.shape[1] or b.shape[1] % 128:
        raise ValueError("W4 projection and input size mismatch")
    return mx_apply(x, b, sb)
