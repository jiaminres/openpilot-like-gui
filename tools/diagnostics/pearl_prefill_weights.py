"""Read Quack 0.6.5 INT4SMF directly. No duplicate resident 27B base.

The comparison is between two consumers of the same folded weights, NOT
original offset-binary QDA vs sign-magnitude Quack. Round the effective
Quack weight to BF16 before applying the Pearl prequantization contract.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tools.diagnostics.pearl_static_weight import _mix


def folded_addresses(row, col, k):
    """Byte addresses from Quack's 64x128 repack (also used by CPU tests)."""
    tile = row // 64 * (k // 128) + col // 128
    lane = (row // 16 % 4) * 32 + (row % 8) * 4 + (col // 4 % 4)
    byte = (col // 32 % 4) * 8 + (row // 8 % 2) * 2 + (col // 16 % 2) * 4 + col // 2 % 2
    sf = (row // 16 % 4) * 16 + (row % 8) * 2 + row // 8 % 2
    return tile * 4096 + lane * 32 + byte, tile * 64 + sf


@triton.jit
def _folded_tile(W, S, CHANNEL, i, j, K: tl.constexpr):
    tile = (i // 64) * (K // 128) + tl.program_id(1)
    lane = (i // 16 % 4) * 32 + (i % 8) * 4
    byte = (j // 4 % 4) * 32 + (j // 32 % 4) * 8 + (j // 16 % 2) * 4 + j // 2 % 2
    src = tile * 4096 + lane * 32 + (i // 8 % 2) * 2
    data = tl.load(W + src[:, None] + byte[None, :]).to(tl.int32)
    nib = (data >> ((j[None, :] % 2) * 4)) & 15
    q = tl.where(nib < 8, nib, 8 - nib)
    sf = tl.load(S + tile * 64 + (i // 16 % 4) * 16 + (i % 8) * 2 + i // 8 % 2)
    channel = tl.load(CHANNEL + i)
    rounded = (q.to(tl.float32) * sf[:, None].to(tl.float32)).to(tl.float8e4nv)
    return (rounded.to(tl.float32) * channel[:, None]).to(tl.bfloat16)


@triton.jit
def _quack_weight(W, S, CHANNEL, OUT, E, F, ALPHA, BETA, L2,
                  K: tl.constexpr, PRIME: tl.constexpr):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    tile = _folded_tile(W, S, CHANNEL, i, j, K)
    dst = i[:, None] * K + j[None, :]
    if not PRIME:
        tl.store(OUT + dst, tile)
    else:
        values = tl.reshape(tile.to(tl.float32), (512, 8))
        peak = tl.maximum(tl.max(tl.abs(values), 1), 7.888609052210118e-31)
        scale = (peak * (1.0 / 127.0)).to(tl.bfloat16)
        inv = libdevice.rcp_rn(scale.to(tl.float32))
        code = libdevice.float2int_rn(values * inv[:, None])
        code = tl.minimum(tl.maximum(code, -127), 127)
        r = tl.arange(0, 32)
        e = tl.load(E + i[:, None] * 32 + r[None, :])
        f = tl.load(F + j[:, None] * 32 + r[None, :])
        noise = tl.dot(e, tl.trans(f), out_dtype=tl.float32)
        alpha = tl.load(ALPHA + i).to(tl.float32)
        beta = tl.load(BETA + i).to(tl.float32)
        rms = tl.load(L2 + i).to(tl.float32)
        bits = _mix(code, scale, noise, alpha, beta, rms, 32, 128)
        tl.store(OUT + dst, bits.to(tl.uint8))


def weight_view(op, dst=None, factors=None):
    """Return BF16 at setup/proof time or rebuild only the current FP8 tile at runtime."""
    n, k = op.n, op.k
    args = (op.blob, op.sf, op.channel_scale)
    if (k % 512 or n % 128 or op.blob.shape != (n // 64, k // 128, 128, 32)
            or op.sf.shape != (n // 64, k // 128, 32, 2) or op.channel_scale.shape != (n,)
            or op.blob.dtype != torch.uint8 or op.sf.dtype != torch.bfloat16
            or op.channel_scale.dtype != torch.float32
            or any(not a.is_contiguous() or a.device != op.blob.device for a in args)):
        raise ValueError("Expected folded INT4SMF weights in Quack layout")
    if factors is None:
        if dst is not None:
            raise ValueError("Only primed matrices use a shared workspace")
        dst = torch.empty((n, k), device=op.blob.device, dtype=torch.bfloat16)
        extra = (None,) * 5
        target = dst
    else:
        if (dst is None or dst.shape != (n, k) or dst.device != op.blob.device or
                dst.dtype != torch.float8_e4m3fn or not dst.is_contiguous()):
            raise ValueError("Invalid B prime slot")
        extra = factors
        target = dst.view(torch.uint8)
    _quack_weight[(n // 32, k // 128)](
        *args, target, *extra, k, factors is not None, num_warps=4, num_stages=1)
    return dst
