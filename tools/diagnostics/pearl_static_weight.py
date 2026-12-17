"""Offline SM120 study of frozen QDA W4 -> Pearl FP10. No network or live jobs.

Static W4: 8 offset-binary nibbles per word, 128 weights per BF16 scale.
Pearl: 8 signed bytes per BF16 scale; match reference BF16 rounding before
computing amax, then fp32 reciprocal + multiply and ties-to-even.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def build_tables(device="cpu", *, compact=False):
    """Rows index [positive scale bits, max absolute nibble, biased nibble].

    For normal scales with exponents -80..80 multiplication by powers of two
    commutes with each BF16/FP32 rounding here. The floor only matters for
    zero groups (handled separately). Thus the 7 mantissa bits suffice.
    """
    if compact:
        bits = torch.arange(128, dtype=torch.int16) + (127 << 7)
    else:
        bits = torch.arange(0x7F80, dtype=torch.int16)
    base = bits.view(torch.bfloat16).float()
    # Entries that would overflow a BF16 weight aren't valid inputs.
    peak = (base[:, None] * torch.arange(9)).bfloat16().float()
    scale = (peak.clamp_min(2.0**-100) * (1.0 / 127.0)).bfloat16()
    value = (base[:, None, None] * torch.arange(-8, 8)).bfloat16().float()
    code = (value * scale[:, :, None].float().reciprocal()).round().clamp(-127, 127)
    return code.nan_to_num().to(device=device, dtype=torch.int8).contiguous(), scale.to(device)


@triton.jit
def _convert(word, s, TC, TS, STRATEGY: tl.constexpr):
    lane = tl.arange(0, 8)
    nibbles = (word[:, None] >> (lane[None, :] * 4)) & 15
    q = nibbles - 8
    if STRATEGY == "direct":
        value = (q.to(tl.float32) * s[:, None].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(value), 1), 7.888609052210118e-31)
        scale = (peak * (1.0 / 127.0)).to(tl.bfloat16)
        inv = libdevice.rcp_rn(scale.to(tl.float32))
        code = libdevice.float2int_rn(value * inv[:, None])
        # Retain signed int32 in registers until FP10 store. Narrowing
        # followed by widening before the MMA epilogue is unnecessary.
        code = tl.minimum(tl.maximum(code, -127), 127)
    else:
        # One int32 load covers one eight-wide Pearl block.
        peak_i = tl.max(tl.abs(q), 1)
        bits = s.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
        key = ((bits & 127) if STRATEGY == "compact" else bits) * 9 + peak_i
        scale = tl.load(TS + key)
        if STRATEGY == "compact":
            e = ((bits >> 7) - 127) << 7
            raw = scale.to(tl.uint16, bitcast=True).to(tl.int32)
            encoded = tl.where(peak_i == 0, raw, raw + e)
            scale = encoded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        code = tl.load(TC + key[:, None] * 16 + nibbles).to(tl.int32)
    return code, scale


@triton.jit
def _fp10(W, S, C, SC, TC, TS, WORDS, STRATEGY: tl.constexpr, BLOCK: tl.constexpr):
    w = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(W + w, w < WORDS, 0)
    s = tl.load(S + w // 16, w < WORDS, 0.0)
    lane = tl.arange(0, 8)
    code, scale = _convert(word, s, TC, TS, STRATEGY)
    tl.store(SC + w, scale, w < WORDS)
    tl.store(C + w[:, None] * 8 + lane[None, :], code, w[:, None] < WORDS)


@triton.jit
def _mix(code, scale, noise, a, b, l2, BM: tl.constexpr, BK: tl.constexpr):
    # SM120, r=32: retain the exact W4->BF16->FP10 rounding contract,
    # and one RNE FMA for the sum. The strip uses the group's first word.
    coeff = a[:, None] * tl.reshape(scale.to(tl.float32), (BM, BK // 8))
    clean = tl.reshape(coeff[:, :, None] * tl.reshape(code.to(tl.float32), (BM, BK // 8, 8)), (BM, BK))
    mix = tl.fma(b[:, None] + tl.full((BM, BK), 0.0, tl.float32), noise, clean)
    scaled = a * l2
    threshold = (scaled * tl.where(scaled < 8.0, 0.1, 0.08)).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    exponent = (((scaled.to(tl.uint32, bitcast=True) >> 23) - 129) & 15) << 3
    bits = mix.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    coin = tl.max(
        tl.where(
            tl.arange(0, 4)[None, None, :] == 0,
            tl.reshape(mix.to(tl.int32, bitcast=True) & 0x7000, (BM, BK // 4, 4)),
            0,
        ),
        2,
    )
    bound = tl.where(coin != 0x7000, threshold[:, None].to(tl.int32), 0)
    m = tl.reshape(bits.to(tl.int32), (BM, BK // 4, 4))
    replacement = (m & 135) | exponent[:, None, None].to(tl.int32) | 1
    final = tl.reshape(tl.where((m & 127) < bound[:, :, None], replacement, m), (BM, BK))
    return final


@triton.jit
def _rebuild(
    W,
    S,
    TC,
    TS,
    E,
    F,
    ALPHA,
    BETA,
    L2,
    OUT,
    K: tl.constexpr,
    MODE: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Tiled reconstruction only: B' is the sole full-size output, no
    # expanded BF16 weights, int8 codes, scales or dense noise in HBM.
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    r = tl.arange(0, 32)
    e = tl.load(E + i[:, None] * 32 + r[None, :])
    f = tl.load(F + j[:, None] * 32 + r[None, :])
    noise = tl.dot(e, tl.trans(f), out_dtype=tl.float32)
    w = tl.arange(0, BM * (BK // 8))
    word_addr = (
        (tl.program_id(0) * BM + w // (BK // 8)) * (K // 8) + tl.program_id(1) * (BK // 8) + w % (BK // 8)
    )
    word = tl.load(W + word_addr)
    s = tl.load(S + word_addr // 16)
    code, scale = _convert(word, s, TC, TS, MODE)
    a = tl.load(ALPHA + i).to(tl.float32)
    b = tl.load(BETA + i).to(tl.float32)
    l2 = tl.load(L2 + i).to(tl.float32)
    final = _mix(code, scale, noise, a, b, l2, BM, BK)
    tl.store(OUT + i[:, None] * K + j[None, :], final.to(tl.uint8))


def _check_table(mode, tables, device):
    if mode == "direct":
        if tables is not None:
            raise ValueError("The direct path does not take lookup tables")
        return
    if mode not in ("compact", "table") or tables is None:
        raise ValueError("Unknown method or missing lookup tables")
    codes, scales = tables
    rows = 128 if mode == "compact" else 32640
    if (
        codes.shape != (rows, 9, 16)
        or scales.shape != (rows, 9)
        or codes.dtype != torch.int8
        or scales.dtype != torch.bfloat16
        or any(t.device != device or not t.is_contiguous() for t in tables)
    ):
        raise ValueError("Incorrect lookup table shape, device, layout or dtype")


def rebuild(w, s, factors, dst, mode="direct", tables=None):
    # Fixed audited tile. Do not autotune: some 16-value/thread SM120
    # layouts gave wrong bytes in the arithmetic epilogue on this compiler.
    bm, bk, warps = 32, 128, 4
    _check_table(mode, tables, w.device)
    n, k = w.shape[0], w.shape[1] * 8
    if (
        n % bm
        or k % bk
        or dst.shape != (n, k)
        or dst.dtype != torch.float8_e4m3fn
        or not dst.is_contiguous()
        or dst.device != w.device
    ):
        raise ValueError("Rebuild requires full tiles and a contiguous FP8 destination")
    expected = ((n, 32), (k, 32), (n,), (n,), (n,))
    if len(factors) != 5 or any(
        t.shape != shape
        or not t.is_contiguous()
        or t.device != w.device
        or t.dtype != (torch.float8_e4m3fn if i < 2 else torch.bfloat16)
        for i, (t, shape) in enumerate(zip(factors, expected, strict=True))
    ):
        raise ValueError("Invalid static B factors")
    return _rebuild[(n // bm, k // bk)](
        w,
        s,
        *(tables or (None, None)),
        *factors,
        dst.view(torch.uint8),
        k,
        mode,
        bm,
        bk,
        num_warps=warps,
        num_stages=1,
    )


def validate_source(w, s, *, compact=False):
    if (
        w.dtype != torch.int32
        or w.ndim != 2
        or not w.is_contiguous()
        or not w.numel()
        or w.shape[1] % 16
        or s.shape != (w.shape[0], w.shape[1] // 16)
        or s.dtype != torch.bfloat16
        or not s.is_contiguous()
        or w.device != s.device
    ):
        raise ValueError("Expected contiguous QDA group-128 W4 weights and BF16 group scales")
    if bool((~torch.isfinite(s) | (s < 0) | (s > torch.finfo(torch.bfloat16).max / 8)).any()):
        raise ValueError("Expected finite non-negative scales that cannot overflow W4 decoding")
    if compact and bool(((s < 2.0**-80) | (s >= 2.0**81)).any()):
        raise ValueError("Scale outside compact table range")


def outputs(w):
    return (
        torch.empty((w.shape[0], w.shape[1] * 8), device=w.device, dtype=torch.int8),
        torch.empty(w.shape, device=w.device, dtype=torch.bfloat16),
    )


def launch(w, s, dst, strategy, tables=None, *, block=256):
    """Internal hot path after input validation; preallocated disjoint outputs."""
    _check_table(strategy, tables, w.device)
    codes, scales = dst
    if (
        codes.shape != (w.shape[0], w.shape[1] * 8)
        or scales.shape != w.shape
        or codes.dtype != torch.int8
        or scales.dtype != torch.bfloat16
        or any(not t.is_contiguous() or t.device != w.device for t in dst)
    ):
        raise ValueError("Invalid FP10 output planes")
    return _fp10[(triton.cdiv(w.numel(), block),)](
        w, s, *dst, *(tables or (None, None)), w.numel(), strategy, block, num_warps=4
    )
