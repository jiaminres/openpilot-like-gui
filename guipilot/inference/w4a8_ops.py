"""Shared inference-only FP8 / unit-scale MXFP8 MMA, INT4 K-packed groups of 128."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _finish_split(PART, OUT, N: tl.constexpr, SPLIT: tl.constexpr, BS: tl.constexpr):
    j = tl.program_id(0) * BS + tl.arange(0, BS)
    i = tl.arange(0, SPLIT)
    parts = tl.load(PART + i[:, None] * N + j[None, :])
    tl.store(OUT + j, tl.sum(parts, axis=0).to(tl.bfloat16))


def _base_plan(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return BM, BN, K-splits, num_warps, num_stages. No timing in the live path."""
    if m == 1:
        # Spread decode across the card even for K/V projections with N=1024.
        splits = 16 if n <= 2048 else 8 if n <= 8192 else 4
        return 16, 64, min(splits, triton.next_power_of_2(k // 128)), 2, 3
    if m <= 16:
        return 16, 64, 1, 2, 3
    if m <= 64:
        return 32, 64, 1, 4, 3
    return 64, 128, 1, 4, 3


def _plan(m, n, k):
    # Measured on a single RTX 5090, cycling through independent packed
    # projections under graph replay. Keep generic test shapes unchanged.
    if m == 1 and k in (5120, 6144, 17408) and n >= 1024:
        if n == 10240:
            return 16, 64, 8, 2, 2
        return 16, 16 if n in (1024, 6144) else 32, 16, 1, 2
    if (m,n,k) in ((734,5120,17408), (1024,6144,5120)):
        return 64, 128, 1, 4, 4
    return _base_plan(m, n, k)


@triton.jit
def _quantize_token(X, Q, XS, K: tl.constexpr, WIDTH: tl.constexpr):
    token = tl.program_id(0)
    idx = tl.arange(0, WIDTH)
    x = tl.load(X + token * K + idx, mask=idx < K, other=0.).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1.e-12) / 448.
    q = tl.minimum(tl.maximum(x / scale, -448.), 448.).to(tl.float8e4nv)
    tl.store(Q + token * K + idx, q, mask=idx < K)
    tl.store(XS + token, scale)


@triton.jit
def _unpack_prmt(data):
    # All E4M3 encodings of [-8..7] have a zero LSB. Store each byte >> 1,
    # so PRMT's sign-replicate mode produces zero for every unselected entry.
    # Flipping selector bit 3 switches the two halves of the 16-entry LUT.
    # Deinterleave within the register: Triton may pack any four input bytes.
    low, high = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 inv, hi, ihi, a, b, c, d, lo4, hi4;
            xor.b32 inv, $2, 0x88888888;
            shr.u32 hi, $2, 16;
            shr.u32 ihi, inv, 16;
            prmt.b32 a, 0x65666768, 0x5c606264, $2;
            prmt.b32 b, 0x22201c00, 0x27262524, inv;
            prmt.b32 c, 0x65666768, 0x5c606264, hi;
            prmt.b32 d, 0x22201c00, 0x27262524, ihi;
            or.b32 lo4, a, b;
            or.b32 hi4, c, d;
            shl.b32 lo4, lo4, 1;
            shl.b32 hi4, hi4, 1;
            prmt.b32 $0, lo4, hi4, 0x6420;
            prmt.b32 $1, lo4, hi4, 0x7531;
        }
        """,
        constraints="=r,=r,r", args=[data], dtype=(tl.uint8, tl.uint8), is_pure=True, pack=4,
    )
    return tl.interleave(low, high).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _test_prmt_kernel(X, Y):
    offset = tl.program_id(0) * 256 + tl.arange(0, 256)
    encoded = _unpack_prmt(tl.load(X + offset))
    tl.store(Y + tl.program_id(0) * 512 + tl.arange(0, 512), encoded.to(tl.uint8, bitcast=True))


@triton.jit
def _w4a8(Q, PACKED_BYTES, XS, WS, OUT, M, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr, SINGLE: tl.constexpr,
          FAST_UNPACK: tl.constexpr = False, UNIT_MX: tl.constexpr = False):
    pid, split = tl.program_id(0), tl.program_id(1)
    if SINGLE:
        mb, nb = 0, pid
    else:
        bands = tl.cdiv(N, BN)
        group = pid // (8 * bands)
        span = tl.minimum(tl.cdiv(M, BM) - group * 8, 8)
        local = pid % (8 * bands)
        mb, nb = group * 8 + local % span, local // span
    row = mb * BM + tl.arange(0, BM)
    col = nb * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, 128)
    offs_b = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0., tl.float32)
    if UNIT_MX:
        # Four K=32 MMA groups per W4 group. UE8M0 127 means 1, not
        # another approximation of the original BF16 group scale.
        sa = tl.full((BM, 4), 127, tl.uint8)
        sb = tl.full((BN, 4), 127, tl.uint8)
    for g in range(split, K // 128, SPLIT):
        if SINGLE:
            q = tl.load(Q + g * 128 + offs_k)
            a = tl.broadcast_to(q[None, :], (BM, 128))
        else:
            a = tl.load(Q + row[:, None] * K + g * 128 + offs_k[None, :],
                        mask=row[:, None] < M, other=0.)
        # Each byte contains (code[k+1] << 4) | code[k]. Decode only the
        # current 128-column block; group scales are independent for each N.
        data = tl.load(PACKED_BYTES + col[:, None] * (K // 2) + g * 64 + offs_b[None, :],
                       mask=col[:, None] < N, other=0x88)
        if FAST_UNPACK:
            b = _unpack_prmt(data)
        else:
            codes = tl.interleave(data & 15, data >> 4)
            b = (codes.to(tl.float16) - 8.).to(tl.float8e4nv)
        ws = tl.load(WS + col * (K // 128) + g, mask=col < N, other=0.).to(tl.float32)
        if UNIT_MX:
            block = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", out_dtype=tl.float32)
        else:
            block = tl.dot(a, tl.trans(b), out_dtype=tl.float32)
        acc += block * ws[None, :]
    if SINGLE:
        acc *= tl.load(XS)
    else:
        acc *= tl.load(XS + row, mask=row < M, other=0.)[:, None]
    tl.store(OUT + (split * M + row[:, None]) * N + col[None, :], acc,
             mask=(row[:, None] < M) & (col[None, :] < N))


def _launch(x, packed, scales, *, fast_unpack=False, unit_mx=False, debug=None, projection_widths=()):
    n = packed.shape[0]
    k = x.shape[-1]
    x = x.contiguous()
    m = x.numel() // k
    out = x.new_empty((*x.shape[:-1], n))
    if not m:
        return out
    qx = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    xs = x.new_empty((m,), dtype=torch.float32)
    width = triton.next_power_of_2(k)
    _quantize_token[(m,)](x, qx, xs, k, width, num_warps=8 if width >= 16384 else 4)
    # Different output widths can select different split-K reductions during
    # decode (notably 8 for GDN QKV and 16 for Z). Changing FP32 summation order
    # occasionally changes a rounded BF16 value. Keep both original reductions
    # in that case, still reading just one per-token quantization of x.
    if m == 1 and projection_widths and any(
        _plan(1, width, k)[2] != _plan(1, n, k)[2] for width in projection_widths
    ):
        for p, s, y in zip(packed.split(projection_widths), scales.split(projection_widths),
                           out.split(projection_widths, dim=-1), strict=True):
            _project(qx, xs, p, s, y, m, k, fast_unpack, unit_mx, debug)
    else:
        _project(qx, xs, packed, scales, out, m, k, fast_unpack, unit_mx, debug)
    return out


def _project(qx, xs, packed, scales, out, m, k, fast_unpack, unit_mx, debug):
    n = packed.shape[0]
    bm, bn, split, warps, stages = _plan(m, n, k)
    # Even 48-output linear-attention projections are supported.
    partial = out if split == 1 else out.new_empty((split, n), dtype=torch.float32)
    kernel = _w4a8[(triton.cdiv(m, bm)*triton.cdiv(n, bn), split)](
        qx, packed.view(torch.uint8), xs, scales, partial, m, n, k, bm, bn, split, m == 1, fast_unpack, unit_mx,
        num_warps=warps, num_stages=stages)
    if split > 1:
        block = min(128, n & -n)
        _finish_split[(n // block,)](partial, out, n, split, block, num_warps=4)
    if debug is not None:
        debug.update(qx=qx, xs=xs, kernel=kernel)


def w4a8_linear(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
               *, fast_unpack: bool = False, unit_mx: bool = False, projection_widths: tuple[int,...] = (),
               _debug: dict | None = None) -> torch.Tensor:
    """x[...,K] BF16, packed[N,K/8] INT32, scales[N,K/128] -> [...,N] BF16."""
    if not x.is_cuda or packed.device != x.device or scales.device != x.device:
        raise ValueError("Expected three tensors on the same CUDA device")
    if x.dtype != torch.bfloat16 or packed.dtype != torch.int32:
        raise ValueError("Expected BF16 activations and INT32 packed INT4 weights")
    if scales.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Expected BF16, FP16 or FP32 weight scales")
    n, words = packed.shape
    k = x.shape[-1]
    if projection_widths and (sum(projection_widths) != n or any(
            width <= 0 or width % 16 for width in projection_widths)):
        raise ValueError("Expected aligned projection widths covering all output rows")
    if n <= 0 or n % 16 or not (0 < k <= 32768) or k % 128 or words*8 != k or scales.shape != (n, k // 128):
        raise ValueError("Expected N divisible by 16 and aligned 128-wide compressed-tensors groups")
    if not packed.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Make packed weights/scales contiguous once at model initialization")
    if max(x.numel(), (x.numel() // k)*n, n*(k//2)) >= 2**31:
        raise ValueError("Chunk prefill for 32-bit indexing")
    return _launch(x, packed, scales, fast_unpack=fast_unpack, unit_mx=unit_mx,
                   projection_widths=projection_widths, debug=_debug)
