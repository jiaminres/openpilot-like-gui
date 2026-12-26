"""Training projections: E4M3 operands, unit MMA scales, FP32 row factors and accumulation."""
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
def _row_quant(X, Q, S, K: tl.constexpr, STRIDE_R, STRIDE_K, WIDTH: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    x = tl.load(X + i*STRIDE_R + j*STRIDE_K, j < K, 0.).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1.e-30) * (1. / 448.)
    tl.store(S+i, scale)
    tl.store(Q+i*K+j, (x * (1. / scale)).to(tl.float8e4nv), j < K)


@triton.jit
def _reuse_rows(X, Q, S, COUNT, K: tl.constexpr, STRIDE_R, STRIDE_K,
                BLOCK: tl.constexpr, CONTIGUOUS: tl.constexpr):
    j = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    i = j // K
    offset = j if CONTIGUOUS else i*STRIDE_R + (j % K)*STRIDE_K
    x = tl.load(X + offset, j < COUNT, 0.).to(tl.float32)
    scale = tl.load(S + i, j < COUNT, 1.)
    tl.store(Q + j, (x * (1. / scale)).to(tl.float8e4nv), j < COUNT)


def _check_scales(x, rows, cached):
    if (cached.dtype != torch.float32 or cached.device != x.device
            or not cached.is_contiguous() or cached.shape != (rows,)):
        raise ValueError("MXFP8 requires one FP32 row factor per output channel")


def mx_quant(x, *, cached=None, padded_shape=None):
    """BF16 -> E4M3 and a single FP32 factor per complete reduction row."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.numel():
        raise ValueError("Expected nonempty BF16 CUDA matrix")
    rows, k = x.shape if padded_shape is None else padded_shape
    if k % 32 or k < x.shape[1] or rows < x.shape[0]:
        raise ValueError("Expected CUDA matrix with complete MX groups of 32")
    if (rows, k) != x.shape:
        x = torch.nn.functional.pad(x, (0, k - x.shape[1], 0, rows - x.shape[0]))
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    if cached is None:
        scales = torch.empty(rows, dtype=torch.float32, device=x.device)
        _row_quant[(rows,)](x, q, scales, k, *x.stride(), triton.next_power_of_2(k),
                            num_warps=4 if k <= 4096 else 8)
    else:
        _check_scales(x, rows, cached)
        scales = cached
        _reuse_rows[(triton.cdiv(x.numel(), 1024),)](
            x, q, scales, x.numel(), k, *x.stride(), 1024, x.is_contiguous())
    return q, scales


@triton.jit
def _mx_unpack(W, S, Q, QS, N: tl.constexpr, K: tl.constexpr, TRANS: tl.constexpr,
               MEASURE: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    word = tl.load(W + row[:, None] * (K // 8) + col[None, :] // 8)
    scale = tl.load(S + row * (K // 128) + tl.program_id(1))
    value = ((word >> (4 * (col[None, :] % 8))) & 15) - 8
    # The source is W4 with group-128 BF16 factors. Preserve the rounding
    # of that reconstruction without ever storing a full BF16 matrix.
    tile = (value.to(tl.float32) * scale[:, None].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if MEASURE:
        # One cold pass per orientation. Nonnegative maxima are order independent.
        if TRANS:
            peak = tl.max(tl.abs(tile), 0)
            tl.atomic_max(QS + col, tl.maximum(peak, 1.e-30) * (1. / 448.), sem="relaxed")
        else:
            peak = tl.max(tl.abs(tile), 1)
            tl.atomic_max(QS + row, tl.maximum(peak, 1.e-30) * (1. / 448.), sem="relaxed")
    elif TRANS:
        inv = 1. / tl.load(QS + col)
        tl.store(Q + col[:, None] * N + row[None, :], (tl.trans(tile) * inv[:, None]).to(tl.float8e4nv))
    else:
        inv = 1. / tl.load(QS + row)
        tl.store(Q + row[:, None] * K + col[None, :], (tile * inv[:, None]).to(tl.float8e4nv))


def mx_packed(packed, scale, transpose=False, *, cached=None):
    # 原始逻辑矩阵 W[N,K]：一个 INT32 打包 8 个 W4；scale 形状是 [N,K/128]。
    n, words = packed.shape
    k = words * 8
    if (not packed.is_cuda or packed.dtype != torch.int32 or scale.dtype != torch.bfloat16
            or not n or not k or n % 32 or k % 128 or scale.shape != (n, k // 128) or scale.device != packed.device):
        raise ValueError("Expected SM120 W4 group-128 packed weights and BF16 scales")
    rows, cols = (k, n) if transpose else (n, k)
    # 即使命中行缩放缓存，本次调用仍申请完整 FP8 输出 q（全局显存）。
    q = torch.empty((rows, cols), device=packed.device, dtype=torch.float8_e4m3fn)
    packed, scale = packed.contiguous(), scale.contiguous()
    grid = (n // 32, k // 128)
    # 每个 program 处理原矩阵的 32×128 小块。True 只统计缩放，False 才写 q。
    # 缓存命中只跳过第一次扫描，不跳过下面的解包、量化和写回。
    if cached is None:
        cached = torch.zeros(rows, dtype=torch.float32, device=packed.device)
        _mx_unpack[grid](packed, scale, q, cached, n, k, transpose, True)
    else:
        _check_scales(packed, rows, cached)
    _mx_unpack[grid](packed, scale, q, cached, n, k, transpose, False)
    return q, cached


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
    # 小写 sa/sb 是 MMA 的分组缩放，E8M0 编码 127 表示 1。
    # 真正的逐行缩放来自大写 AS/BS，沿 K 累加结束后才乘回去。
    sa = tl.full((BM, BK // 32), 127, tl.uint8)
    sb = tl.full((BN, BK // 32), 127, tl.uint8)
    for step in range(K // BK):
        col = step * BK + tl.arange(0, BK)
        a = tl.load(A + i[:, None] * K + col[None, :], i[:, None] < M, 0.)
        b = tl.load(B + j[:, None] * K + col[None, :], j[:, None] < N, 0.)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc=acc)
    ra = tl.load(AS + i, i < M, 0.)
    rb = tl.load(BS + j, j < N, 0.)
    acc *= ra[:, None]
    acc *= rb[None, :]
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
            or sb.shape != (n,) or sb.dtype != torch.float32 or not sb.is_contiguous()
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
