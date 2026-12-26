"""Project-owned causal shared-prefix GQA, without expanded history K/V.

Layout: Q/new K/V are [batch, suffix, heads, dim]; history K/V are
[prefix, kv_heads, dim]. Only suffix queries are evaluated. Right-padding
lengths mask both suffix keys and queries; padded outputs/gradients are zero.

The tiled online-softmax/recomputed-backward algorithm follows the principles
of FlashAttention (Dao et al.) and Triton's fused-attention tutorial:
https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
This implementation is project-owned, not a fork of flash-attn. In particular,
one KV-tile program reduces all query heads AND all batch rows into each shared
prefix gradient tile in FP32 registers, then stores it once. There are no
atomics, batch-replicated prefix tensors, head-expanded KV gradients, or dense
attention matrices. MXFP8 uses one E4M3 vector and one FP32
factor per token/head for Q, K, V and dO. The CPU cache stores K/V in that
same format. The MMA scale operands are constant 1.0; weighted products fold
the right-hand row scales into the left operand and quantize one local row
at a time. Softmax statistics and accumulators use FP32, output and cache
cotangents use BF16. Backward treats quantization as straight-through.
For 256-wide MX history, Q/dO and their factors are packed directly into
[KV head, batch, group head, token] order. Internal LSE and delta follow that
layout. No row reordering buffer or cross-sample private attention is needed.
Batch/sequence/prefix extents and all input stride values are nonspecializing
runtime arguments. Changing a microbatch's token count does not compile a new
kernel; only dtype/head geometry, padding presence, tile and layout classes
specialize. The unit-inner/aligned-row class preserves vectorized loads while
leaving shape-dependent outer strides dynamic.

``prefix_grad_mode='direct'`` is an explicit first-order cache integration
contract: the supplied buffers are OVERWRITTEN, and autograd returns None for
prefix inputs. The caller owns marking its lease touched, accumulating other
consumers (if any), and keeping buffers alive/exclusive until backward ends.
Never use direct mode for a graph-connected prefix requiring normal VJP.
Default ``'return'`` uses ordinary autograd, including prefix history VJP.
Only zero-dropout causal attention without bias/sliding masks is implemented.
"""
from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU reference and CPU-only test environments stay usable.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _query_row(b, h, m, B, S, GROUP: tl.constexpr):
        # [KV head, batch, group head, token]. Never combine local quantization
        # groups across heads, even when S isn't a multiple of the query tile.
        return (((h // GROUP) * B + b) * GROUP + h % GROUP) * S + m

    @triton.jit(do_not_specialize=["S", "STRIDES", "ROWS", "B"])
    def _pack_rows(X, OUT, FACTOR, STRIDES, S, ROWS, B, H: tl.constexpr, D: tl.constexpr,
                   BD: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
        # One independent scale per token/head; never share a scale with
        # future positions. The multiplication can use either orientation.
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        j = tl.arange(0, BD)
        if len(STRIDES) == 4:
            ptr = (r // (H*S)) * STRIDES[0] + (r // H % S) * STRIDES[1] + (r % H) * STRIDES[2]
            offsets = ptr[:, None] + j[None, :] * STRIDES[3]
        else:
            ptr = (r // H) * STRIDES[0] + (r % H) * STRIDES[1]
            offsets = ptr[:, None] + j[None, :] * STRIDES[2]
        valid = r < ROWS
        mask = valid[:, None] & (j[None, :] < D)
        x = tl.load(X + offsets, mask, 0.).to(tl.float32)
        factor = tl.maximum(tl.max(tl.abs(x), 1), 1.e-30) * (1. / 448.)
        y = tl.minimum(tl.maximum(x / factor[:, None], -448.), 448.).to(tl.float8e4nv)
        if GROUP:
            dst = _query_row(r // (S*H), r % H, r // H % S, B, S, GROUP)
        else:
            dst = r
        tl.store(OUT + dst[:, None] * D + j[None, :], y, mask)
        tl.store(FACTOR + dst, factor, valid)

    @triton.jit
    def _pair(a, b, fa, fb, MX: tl.constexpr):
        if MX:
            ua = tl.full((a.shape[0], a.shape[1] // 32), 127, tl.uint8)
            ub = tl.full((b.shape[0], b.shape[1] // 32), 127, tl.uint8)
            value = tl.dot_scaled(a, ua, "e4m3", tl.trans(b), ub, "e4m3")
            return value * fa[:, None] * fb[None, :]
        else:
            return tl.dot(a, tl.trans(b), input_precision="ieee")

    @triton.jit
    def _weighted_value(p, v, factor, MX: tl.constexpr):
        if MX:
            # V carries a separate scale for each key. Fold it into the
            # matching probability column before row-wise quantization.
            weighted = p * factor[None, :]
            row_scale = tl.maximum(tl.max(tl.abs(weighted), 1), 1.e-30) * (1. / 448.)
            p8 = (weighted * (1. / row_scale)[:, None]).to(tl.float8e4nv)
            pa = tl.full((p.shape[0], p.shape[1] // 32), 127, tl.uint8)
            vb = tl.full((v.shape[1], v.shape[0] // 32), 127, tl.uint8)
            value = tl.dot_scaled(p8, pa, "e4m3", v, vb, "e4m3")
            return value * row_scale[:, None]
        else:
            return tl.dot(p.to(v.dtype), v, input_precision="ieee")

    @triton.jit
    def _factors(ptr, rows, mask, MX: tl.constexpr):
        if MX:
            return tl.load(ptr + rows, mask, 0.)
        else:
            return 1.

    @triton.jit
    def _key_scales(KF, VF, n, b, h, count, heads, PREFIX: tl.constexpr, MX: tl.constexpr):
        start = 0 if PREFIX else b * count
        idx = (n + start)*heads + h
        return _factors(KF, idx, n < count, MX), _factors(VF, idx, n < count, MX)

    @triton.jit
    def _unit_d_stride(strides):
        # A layout class, not a shape specialization. Retaining a unit inner
        # stride in IR lets the compiler vectorize loads without specializing
        # the batch/sequence-dependent outer strides. Host validation of this
        # class guarantees all outer strides are multiples of 16 elements.
        if len(strides) == 5:
            return strides  # grouped Q and dO have explicit contiguous row addressing
        if len(strides) == 4:
            return (tl.multiple_of(strides[0], 16), tl.multiple_of(strides[1], 16), tl.multiple_of(strides[2], 16), 1)
        else:
            return (tl.multiple_of(strides[0], 16), tl.multiple_of(strides[1], 16), 1)

    @triton.jit
    def _fwd_piece(q, K, V, fq, KF, VF, HK, acc, maximum, denom, b, h, m, d, length,
                   KS, VS, COUNT,
                   SCALE: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                   PREFIX: tl.constexpr, MX: tl.constexpr):
        # Prefix has no batch stride; suffix is private to the current row.
        stop = COUNT
        if not PREFIX:
            stop = tl.minimum(COUNT, (tl.program_id(0)+1) * q.shape[0])
        for start in range(0, tl.cdiv(stop, BN)):
            n = start * BN + tl.arange(0, BN)
            if PREFIX:
                kp = K + n[:, None]*KS[0] + h*KS[1] + d[None, :]*KS[2]
                vp = V + n[:, None]*VS[0] + h*VS[1] + d[None, :]*VS[2]
                visible = n[None, :] < COUNT
            else:
                kp = K + b*KS[0] + n[:, None]*KS[1] + h*KS[2] + d[None, :]*KS[3]
                vp = V + b*VS[0] + n[:, None]*VS[1] + h*VS[2] + d[None, :]*VS[3]
                visible = (n[None, :] < length) & (n[None, :] <= m[:, None])
            k = tl.load(kp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
            v = tl.load(vp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
            fk, fv = _key_scales(KF, VF, n, b, h, COUNT, HK, PREFIX, MX)
            score = _pair(q, k, fq, fk, MX) * SCALE
            score = tl.where(visible, score, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(score, 1))
            # All-masked rows must not form -inf - -inf.
            safe_max = tl.where(next_max == -float("inf"), 0., next_max)
            prob = tl.exp(score-safe_max[:, None])
            alpha = tl.exp(maximum-safe_max)
            acc = acc*alpha[:, None] + _weighted_value(prob, v, fv, MX)
            denom = denom*alpha + tl.sum(prob, 1)
            maximum = next_max
        return acc, maximum, denom

    @triton.jit(do_not_specialize=["QS", "KS", "VS", "KPS", "VPS", "S", "P"])
    def _forward(Q, K, V, KP, VP, QF, KF, VF, KPF, VPF, LENGTHS, OUT, LSE,
                 QS, KS, VS, KPS, VPS, S, P, HQ: tl.constexpr,
                 GROUP: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                 HAS_LENGTHS: tl.constexpr, UNIT_D: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr, BD: tl.constexpr, MX: tl.constexpr, GROUPED: tl.constexpr):
        if UNIT_D:
            QS, KS, VS = _unit_d_stride(QS), _unit_d_stride(KS), _unit_d_stride(VS)
            KPS, VPS = _unit_d_stride(KPS), _unit_d_stride(VPS)
        m = tl.program_id(0)*BM + tl.arange(0, BM)
        h = tl.program_id(1)
        b = tl.program_id(2)
        d = tl.arange(0, BD)
        length = tl.load(LENGTHS+b) if HAS_LENGTHS else S
        if GROUPED:
            index = _query_row(b, h, m, tl.num_programs(2), S, GROUP)
            q = tl.load(Q+index[:, None]*D+d[None, :], m[:, None] < S, 0.)
            fq = _factors(QF, index, m < S, MX)
        else:
            index = (b*HQ+h)*S+m
            q = tl.load(Q+b*QS[0]+m[:, None]*QS[1]+h*QS[2]+d[None, :]*QS[3],
                        (m[:, None] < S) & (d[None, :] < D), 0.)
            fq = _factors(QF, (b*S+m)*HQ+h, m < S, MX)
        acc = tl.full((BM, BD), 0., tl.float32)
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0., tl.float32)
        acc, maximum, denom = _fwd_piece(q, KP, VP, fq, KPF, VPF, HQ//GROUP, acc, maximum, denom,
            b, h//GROUP, m, d, length, KPS, VPS, P, SCALE, D, BN, True, MX)
        acc, maximum, denom = _fwd_piece(q, K, V, fq, KF, VF, HQ//GROUP, acc, maximum, denom,
            b, h//GROUP, m, d, length, KS, VS, S, SCALE, D, BN, False, MX)
        good = (m < length) & (denom > 0)
        out = tl.where(good[:, None], acc/tl.maximum(denom[:, None], 1.e-30), 0.)
        tl.store(OUT+((b*S+m[:, None])*HQ+h)*D+d[None, :], out,
                 (m[:, None] < S) & (d[None, :] < D))
        lse = tl.where(good, maximum+tl.log(tl.maximum(denom, 1.e-30)), float("inf"))
        tl.store(LSE+index, lse, m < S)

    @triton.jit(do_not_specialize=["DOS", "S"])
    def _delta(OUT, DO, DELTA, DOS, S,
               HQ: tl.constexpr, D: tl.constexpr, UNIT_D: tl.constexpr,
               BM: tl.constexpr, BD: tl.constexpr, QUERY_GROUP: tl.constexpr):
        if UNIT_D:
            DOS = _unit_d_stride(DOS)
        m = tl.program_id(0)*BM + tl.arange(0, BM)
        h = tl.program_id(1)
        b = tl.program_id(2)
        d = tl.arange(0, BD)
        o = tl.load(OUT+((b*S+m[:, None])*HQ+h)*D+d[None, :],
                    (m[:, None] < S) & (d[None, :] < D), 0).to(tl.float32)
        do = tl.load(DO+b*DOS[0]+m[:, None]*DOS[1]+h*DOS[2]+d[None, :]*DOS[3],
                     (m[:, None] < S) & (d[None, :] < D), 0).to(tl.float32)
        if QUERY_GROUP:
            index = _query_row(b, h, m, tl.num_programs(2), S, QUERY_GROUP)
        else:
            index = (b*HQ+h)*S+m
        tl.store(DELTA+index, tl.sum(o*do, 1), m < S)

    @triton.jit
    def _dq_piece(q, do, lse, delta, K, V, fq, fdo, KF, VF, HK, dq, b, h, m, d, length,
                  KS, VS, COUNT,
                  SCALE: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                  PREFIX: tl.constexpr, MX: tl.constexpr):
        stop = COUNT
        if not PREFIX:
            stop = tl.minimum(COUNT, (tl.program_id(0)+1) * q.shape[0])
        for start in range(0, tl.cdiv(stop, BN)):
            n = start*BN + tl.arange(0, BN)
            if PREFIX:
                kp = K+n[:, None]*KS[0]+h*KS[1]+d[None, :]*KS[2]
                vp = V+n[:, None]*VS[0]+h*VS[1]+d[None, :]*VS[2]
                visible = n[None, :] < COUNT
            else:
                kp = K+b*KS[0]+n[:, None]*KS[1]+h*KS[2]+d[None, :]*KS[3]
                vp = V+b*VS[0]+n[:, None]*VS[1]+h*VS[2]+d[None, :]*VS[3]
                visible = (n[None, :] < length) & (n[None, :] <= m[:, None])
            k = tl.load(kp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
            v = tl.load(vp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
            fk, fv = _key_scales(KF, VF, n, b, h, COUNT, HK, PREFIX, MX)
            score = _pair(q, k, fq, fk, MX)*SCALE
            p = tl.where(visible, tl.exp(score-lse[:, None]), 0.)
            dp = _pair(do, v, fdo, fv, MX)
            ds = p*(dp-delta[:, None])*SCALE
            dq += _weighted_value(ds, k, fk, MX)
        return dq

    @triton.jit(do_not_specialize=["QS", "KS", "VS", "KPS", "VPS", "DOS", "S", "P"])
    def _backward_q(Q, K, V, KP, VP, QF, KF, VF, KPF, VPF, DOF, LENGTHS, DO, LSE, DELTA, DQ,
                    QS, KS, VS, KPS, VPS, DOS, S, P, HQ: tl.constexpr,
                    GROUP: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                    HAS_LENGTHS: tl.constexpr, UNIT_D: tl.constexpr, BM: tl.constexpr,
                    BN: tl.constexpr, BD: tl.constexpr, MX: tl.constexpr, GROUPED: tl.constexpr):
        if UNIT_D:
            QS, KS, VS = _unit_d_stride(QS), _unit_d_stride(KS), _unit_d_stride(VS)
            KPS, VPS, DOS = _unit_d_stride(KPS), _unit_d_stride(VPS), _unit_d_stride(DOS)
        m = tl.program_id(0)*BM+tl.arange(0, BM)
        h = tl.program_id(1)
        b = tl.program_id(2)
        d = tl.arange(0, BD)
        length = tl.load(LENGTHS+b) if HAS_LENGTHS else S
        if GROUPED:
            index = _query_row(b, h, m, tl.num_programs(2), S, GROUP)
            offset = index[:, None]*D + d[None, :]
            q = tl.load(Q+offset, m[:, None] < S, 0.)
            do = tl.load(DO+offset, m[:, None] < S, 0.)
            fq = _factors(QF, index, m < S, MX)
            fdo = _factors(DOF, index, m < S, MX)
        else:
            index = (b*HQ+h)*S+m
            q = tl.load(Q+b*QS[0]+m[:, None]*QS[1]+h*QS[2]+d[None, :]*QS[3],
                        (m[:, None] < S) & (d[None, :] < D), 0.)
            do = tl.load(DO+b*DOS[0]+m[:, None]*DOS[1]+h*DOS[2]+d[None, :]*DOS[3],
                         (m[:, None] < S) & (d[None, :] < D), 0.)
            fq = _factors(QF, (b*S+m)*HQ+h, m < S, MX)
            fdo = _factors(DOF, (b*S+m)*HQ+h, m < S, MX)
        lse = tl.load(LSE+index, m < S, float("inf"))
        delta = tl.load(DELTA+index, m < S, 0)
        dq = tl.full((BM, BD), 0., tl.float32)
        dq = _dq_piece(q, do, lse, delta, KP, VP, fq, fdo, KPF, VPF, HQ//GROUP, dq, b, h//GROUP, m, d,
                       length, KPS, VPS, P, SCALE, D, BN, True, MX)
        dq = _dq_piece(q, do, lse, delta, K, V, fq, fdo, KF, VF, HQ//GROUP, dq, b, h//GROUP, m, d,
                       length, KS, VS, S, SCALE, D, BN, False, MX)
        dq = tl.where(m[:, None] < length, dq, 0.)
        tl.store(DQ+((b*S+m[:, None])*HQ+h)*D+d[None, :], dq,
                 (m[:, None] < S) & (d[None, :] < D))

    @triton.jit(do_not_specialize=["QS", "KS", "VS", "DOS", "B", "S", "COUNT"])
    def _backward_kv(Q, K, V, QF, KF, VF, DOF, LENGTHS, DO, LSE, DELTA, DK, DV,
                     QS, KS, VS, DOS, B, S, COUNT, HQ: tl.constexpr, HK: tl.constexpr,
                     GROUP: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                     HAS_LENGTHS: tl.constexpr, PREFIX: tl.constexpr, UNIT_D: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, MX: tl.constexpr,
                     GROUPED: tl.constexpr, FULL_TILES: tl.constexpr):
        if UNIT_D:
            QS, KS, VS, DOS = _unit_d_stride(QS), _unit_d_stride(KS), _unit_d_stride(VS), _unit_d_stride(DOS)
        n = tl.program_id(0)*BN+tl.arange(0, BN)
        kh = tl.program_id(1)
        d = tl.arange(0, BD)
        row = tl.program_id(2)
        if PREFIX:
            kp = K+n[:, None]*KS[0]+kh*KS[1]+d[None, :]*KS[2]
            vp = V+n[:, None]*VS[0]+kh*VS[1]+d[None, :]*VS[2]
        else:
            kp = K+row*KS[0]+n[:, None]*KS[1]+kh*KS[2]+d[None, :]*KS[3]
            vp = V+row*VS[0]+n[:, None]*VS[1]+kh*VS[2]+d[None, :]*VS[3]
        k = tl.load(kp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
        v = tl.load(vp, (n[:, None] < COUNT) & (d[None, :] < D), 0.)
        fk, fv = _key_scales(KF, VF, n, row, kh, COUNT, HK, PREFIX, MX)
        dk = tl.full((BN, BD), 0., tl.float32)
        dv = tl.full((BN, BD), 0., tl.float32)
        if GROUPED:
            # A shared KV block reduces B*GROUP heads. Private KV reduces
            # only its own sample's GROUP heads and keeps the causal mask.
            batches = B if PREFIX else 1
            tiles = tl.cdiv(S, BM)
            first = 0 if PREFIX else tl.program_id(0) * BN // BM
            start = kh*B*GROUP*S if PREFIX else (kh*B+row)*GROUP*S
            for i in range(0, batches*GROUP*(tiles-first)):
                if PREFIX and FULL_TILES:
                    # Sequential, no per-iteration division on aligned rows.
                    r = start + i*BM + tl.arange(0, BM)
                    valid = tl.full((BM,), True, tl.int1)
                    visible = n[:, None] < COUNT
                else:
                    # Tile boundaries always restart at each sample/head.
                    # Mask the tail instead of reading rows of the next head.
                    head = i // (tiles-first)
                    m = (first + i % (tiles-first))*BM + tl.arange(0, BM)
                    r = start + head*S + m
                    b = head // GROUP if PREFIX else row
                    length = tl.load(LENGTHS+b) if HAS_LENGTHS else S
                    valid = m < length
                    visible = (n[:, None] < COUNT) & valid[None, :]
                    if not PREFIX:
                        visible = visible & (n[:, None] <= m[None, :])
                offset = r[:, None]*D + d[None, :]
                q = tl.load(Q+offset, valid[:, None], 0.)
                do = tl.load(DO+offset, valid[:, None], 0.)
                lse = tl.load(LSE+r, valid, float("inf"))
                delta = tl.load(DELTA+r, valid, 0.)
                fq = tl.load(QF+r, valid, 0.)
                fdo = tl.load(DOF+r, valid, 0.)
                score = tl.trans(_pair(q, k, fq, fk, True))*SCALE
                p = tl.where(visible, tl.exp(score-lse[None, :]), 0.)
                dv += _weighted_value(p, do, fdo, True)
                dp = tl.trans(_pair(do, v, fdo, fv, True))
                ds = p*(dp-delta[None, :])*SCALE
                dk += _weighted_value(ds, q, fq, True)
        else:
            # Native layout for roots and reference kernels.
            for batch_index in range(0, B if PREFIX else 1):
                b = batch_index if PREFIX else row
                length = tl.load(LENGTHS+b) if HAS_LENGTHS else S
                for group_index in range(0, GROUP):
                    h = kh*GROUP+group_index
                    first = 0
                    if not PREFIX:
                        first = tl.program_id(0) * BN // BM
                    for query_block in range(first, tl.cdiv(S, BM)):
                        m = query_block*BM+tl.arange(0, BM)
                        q = tl.load(Q+b*QS[0]+m[:, None]*QS[1]+h*QS[2]+d[None, :]*QS[3],
                                    (m[:, None] < S) & (d[None, :] < D), 0.)
                        do = tl.load(DO+b*DOS[0]+m[:, None]*DOS[1]+h*DOS[2]+d[None, :]*DOS[3],
                                     (m[:, None] < S) & (d[None, :] < D), 0.)
                        lse = tl.load(LSE+(b*HQ+h)*S+m, m < S, float("inf"))
                        delta = tl.load(DELTA+(b*HQ+h)*S+m, m < S, 0)
                        fq = _factors(QF, (b*S+m)*HQ+h, m < S, MX)
                        fdo = _factors(DOF, (b*S+m)*HQ+h, m < S, MX)
                        score = tl.trans(_pair(q, k, fq, fk, MX))*SCALE
                        visible = (n[:, None] < COUNT) & (m[None, :] < length)
                        if not PREFIX:
                            visible = visible & (n[:, None] <= m[None, :]) & (n[:, None] < length)
                        p = tl.where(visible, tl.exp(score-lse[None, :]), 0.)
                        dv += _weighted_value(p, do, fdo, MX)
                        dp = tl.trans(_pair(do, v, fdo, fv, MX))
                        ds = p*(dp-delta[None, :])*SCALE
                        dk += _weighted_value(ds, q, fq, MX)
        if PREFIX:
            offset = (n[:, None]*HK+kh)*D+d[None, :]
        else:
            offset = ((row*S+n[:, None])*HK+kh)*D+d[None, :]
        tl.store(DK+offset, dk, (n[:, None] < COUNT) & (d[None, :] < D))
        tl.store(DV+offset, dv, (n[:, None] < COUNT) & (d[None, :] < D))


def _validate(q, k, v, kp, vp, lengths, scale, *, cuda, prefix_scales=None):
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape or kp.ndim != 3 or vp.shape != kp.shape:
        raise ValueError("expected Q/new KV [B,S,H,D] and prefix KV [P,Hkv,D]")
    b, s, h, d = q.shape
    if b < 1 or h < 1 or k.shape[2] < 1 or d < 1 or d > 256:
        raise ValueError("batch/heads must be positive and head dimension must be in [1,256]")
    if k.shape[:2] != (b, s) or k.shape[-1] != d or kp.shape[1:] != k.shape[2:] or h % k.shape[2]:
        raise ValueError("incompatible shared-prefix GQA geometry")
    if any(t.device != q.device for t in (k, v, kp, vp)) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q and new KV must share dtype; all operands must be on the same device")
    if prefix_scales is None:
        if kp.dtype != q.dtype or vp.dtype != q.dtype:
            raise ValueError("unpacked prefix KV must match Q dtype")
    else:
        if len(prefix_scales) != 2:
            raise ValueError("expected K and V scales")
        for x, factor in zip((kp, vp), prefix_scales, strict=True):
            if (x.dtype != torch.float8_e4m3fn or not x.is_contiguous() or x.requires_grad
                    or factor.dtype != torch.float32 or factor.device != q.device or factor.requires_grad
                    or not factor.is_contiguous() or factor.shape != x.shape[:-1]):
                raise ValueError("packed prefix requires detached contiguous E4M3 and FP32 [token,head] scales")
    if any(any(st < 0 for st in t.stride()) for t in (q, k, v, kp, vp)):
        raise ValueError("negative strides are unsupported")
    if cuda and (not q.is_cuda or triton is None or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("production shared-prefix attention requires CUDA Triton and fp16/bf16/fp32")
    scale = d**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if lengths is not None:
        if lengths.ndim != 1 or lengths.shape[0] != b or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("valid_suffix_lengths must be an integer [B] tensor")
        # GPU-side assertion avoids a host synchronization in every layer.
        valid = ((lengths >= 0) & (lengths <= s)).all()
        if lengths.is_cuda:
            torch._assert_async(valid, "valid suffix length outside [0,S]")
        elif not bool(valid):
            raise ValueError("valid suffix length outside [0,S]")
        lengths = lengths.to(device=q.device).contiguous()
    return lengths, scale


def _byte_ranges_overlap(left, right):
    """Conservative public-stride check, allowing disjoint arena siblings.

    Storage-identity overlap tests reject disjoint set_ roots in one arena.
    Outputs are contiguous; positive-stride input spans may conservatively
    reject an interleaved alias, which is safer than permitting a write race.
    """
    if left.device != right.device or not left.numel() or not right.numel():
        return False
    def interval(tensor):
        start = tensor.data_ptr()
        extent = 1 + sum((size-1)*stride for size, stride in zip(tensor.shape, tensor.stride()))
        return start, start+extent*tensor.element_size()
    lstart, lend = interval(left)
    rstart, rend = interval(right)
    return max(lstart, rstart) < min(lend, rend)


def _prefix_buffers(kp, vp, buffers, dtype=None):
    dtype = kp.dtype if dtype is None else dtype
    if buffers is None:
        return tuple(torch.empty(x.shape, device=x.device, dtype=dtype) for x in (kp, vp))
    if len(buffers) != 2:
        raise ValueError("prefix_grad_buffers must contain dK and dV")
    for out, value in zip(buffers, (kp, vp)):
        if out.shape != value.shape or out.device != value.device or out.dtype != dtype or not out.is_contiguous() or out.requires_grad:
            raise ValueError("prefix gradient outputs must be non-grad contiguous matching tensors")
        # Buffers must be exclusive, not aliases of values or each other.
        if out.numel() and any(_byte_ranges_overlap(out, other) for other in (kp, vp)):
            raise ValueError("prefix gradient outputs may not alias input values")
    if buffers[0].numel() and _byte_ranges_overlap(*buffers):
        raise ValueError("prefix dK/dV outputs may not overlap")
    return tuple(buffers)


def _tiles(q, prefix_length, *, backward=False):
    # Measured on the supported training target (RTX5090/SM120). Long-prefix
    # replay has few CTAs and benefits from eight warps; large direct batches
    # instead benefit from a taller dQ tile. Avoid unsupported large-shared-
    # memory configurations for fp32/other head sizes. No runtime autotuning
    # or benchmark allocations are performed in a training layer.
    b, s, _, d = q.shape
    if q.dtype in (torch.float16, torch.bfloat16) and d == 256 and prefix_length >= 4096:
        if b <= 2 and s >= 64:
            return 32, 64, 8
        if backward and b >= 4 and s >= 256:
            return 64, 32, 4
    return 32, 32, 4


def _unit_d_layout(*tensors):
    # Static layout class only: tensor extent/outer-stride VALUES stay runtime.
    return all(t.stride(-1) == 1 and all(st % 16 == 0 for st in t.stride()[:-1]) for t in tensors)


def _attention_operand(x, mx, query_group=0):
    if not mx:
        return x, None
    s, h, d = x.shape[-3:]
    rows = x.numel() // d
    # Store the physical layout explicitly: no permute().contiguous() copy.
    b = x.shape[0] if x.ndim == 4 else 1
    shape = (h // query_group, b, query_group, s, d) if query_group else x.shape
    values = torch.empty(shape, dtype=torch.float8_e4m3fn, device=x.device)
    factors = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        _pack_rows[(triton.cdiv(rows, 16),)](x, values, factors, x.stride(), s, rows, b, h, d,
                                             triton.next_power_of_2(d), 16, query_group, num_warps=4)
    return values, factors


def _check_mx(q, enabled):
    if enabled and (not q.is_cuda or q.dtype != torch.bfloat16 or q.shape[-1] % 32 or
                    torch.cuda.get_device_capability(q.device) != (12, 0)):
        raise ValueError("MX attention requires SM120, BF16 inputs and 32-aligned head width")


def _operands(q, k, v, kp, vp, mx, prefix_scales=None):
    """Each value has one flat FP32 scale array in token/head order."""
    with torch.cuda.device(q.device):
        # Only history dK/dV benefits from grouped Q. Avoid changing the
        # much larger root replay and the ordinary non-MX reference path.
        group = q.shape[2] // k.shape[2] if mx and kp.shape[0] and q.shape[-1] == 256 else 0
        packed = [_attention_operand(q, mx, group), _attention_operand(k, mx), _attention_operand(v, mx)]
        if prefix_scales is None:
            packed.extend(_attention_operand(x, mx) for x in (kp, vp))
        else:
            packed.extend((x, sc.view(-1)) for x, sc in zip((kp, vp), prefix_scales, strict=True))
    values, factors = zip(*packed, strict=True)
    return (*values, *factors)


def _logical_query_shape(q):
    if q.ndim == 5:
        hk, b, group, s, d = q.shape
        return b, s, hk*group, d
    return q.shape


def _forward_packed(operands, lengths, scale, dtype, mxfp8):
    q, k_new, v_new, k_prefix, v_prefix, qf, kf, vf, kpf, vpf = operands
    b, s, h, d = _logical_query_shape(q)
    grouped = q.ndim == 5
    out = torch.empty((b, s, h, d), device=q.device, dtype=dtype)
    lse = torch.empty(q.shape[:-1] if grouped else (b, h, s), device=q.device, dtype=torch.float32)
    if s:
        bm, bn, warps = (32, 64, 4) if mxfp8 else _tiles(q, k_prefix.shape[0])
        unit_d = mxfp8 or _unit_d_layout(q, k_new, v_new, k_prefix, v_prefix)
        with torch.cuda.device(q.device):
            _forward[(triton.cdiv(s, bm), h, b)](q, k_new, v_new, k_prefix, v_prefix,
                qf, kf, vf, kpf, vpf, q if lengths is None else lengths, out, lse,
                q.stride(), k_new.stride(), v_new.stride(), k_prefix.stride(), v_prefix.stride(),
                s, k_prefix.shape[0], h, h//k_new.shape[2], d, scale, lengths is not None, unit_d,
                bm, bn, max(16, triton.next_power_of_2(d)), mxfp8, grouped, num_warps=warps, num_stages=1)
    return out, lse


def shared_prefix_attention_forward(q, k_new, v_new, k_prefix, v_prefix, *,
                                    valid_suffix_lengths=None, softmax_scale=None, mxfp8=False):
    """Low-level CUDA forward; returns contiguous (output, FP32 logsumexp).

    LSE has shape [B,Hq,S]. This call is not an autograd operation; use
    shared_prefix_attention for ordinary training.
    """
    lengths, scale = _validate(q, k_new, v_new, k_prefix, v_prefix,
                               valid_suffix_lengths, softmax_scale, cuda=True)
    _check_mx(q, mxfp8)
    out, lse = _forward_packed(_operands(q, k_new, v_new, k_prefix, v_prefix, mxfp8),
                               lengths, scale, q.dtype, mxfp8)
    if lse.ndim == 4:  # Public low-level API always exposes [B,H,S].
        lse = lse.permute(1, 0, 2, 3).reshape(q.shape[0], q.shape[2], q.shape[1]).contiguous()
    return out, lse


def shared_prefix_attention_backward(q, k_new, v_new, k_prefix, v_prefix, output,
                                     lse, grad_output, *, valid_suffix_lengths=None,
                                     softmax_scale=None, prefix_grad_buffers=None, mxfp8=False):
    """First-order CUDA backward, returning dQ/dKnew/dVnew/dKprefix/dVprefix.

    Explicit prefix outputs are overwritten (not accumulated), and returned
    by identity. No autograd leaf is modified; callers manage any cache hooks.
    """
    lengths, scale = _validate(q, k_new, v_new, k_prefix, v_prefix,
                               valid_suffix_lengths, softmax_scale, cuda=True)
    b, s, h, _ = q.shape
    _check_mx(q, mxfp8)
    if output.shape != q.shape or not output.is_contiguous() or output.device != q.device or output.dtype != q.dtype:
        raise ValueError("output must be the contiguous forward result")
    if lse.shape != (b, h, s) or lse.dtype != torch.float32 or lse.device != q.device or not lse.is_contiguous():
        raise ValueError("invalid forward logsumexp")
    if grad_output.shape != q.shape or grad_output.device != q.device or grad_output.dtype != q.dtype:
        raise ValueError("invalid output gradient")
    dkp, dvp = _prefix_buffers(k_prefix, v_prefix, prefix_grad_buffers)
    if prefix_grad_buffers is not None and any(
            buffer.numel() and _byte_ranges_overlap(buffer, value)
            for buffer in prefix_grad_buffers for value in (q, k_new, v_new, output, lse, grad_output)):
        raise ValueError("prefix gradient outputs must be exclusive of forward/backward inputs")
    packed = _operands(q, k_new, v_new, k_prefix, v_prefix, mxfp8)
    if packed[0].ndim == 5:
        hk = k_new.shape[2]
        lse = lse.reshape(b, hk, h//hk, s).permute(1, 0, 2, 3).contiguous()
    return _backward_packed(packed, output, lse, grad_output, lengths, scale, (dkp, dvp), mxfp8)


def _backward_packed(operands, output, lse, grad_output, lengths, scale, buffers, mxfp8):
    q, k_new, v_new, k_prefix, v_prefix, qf, kf, vf, kpf, vpf = operands
    b, s, h, d = _logical_query_shape(q)
    grouped = q.ndim == 5
    hk, p = k_new.shape[2], k_prefix.shape[0]
    dkp, dvp = buffers
    dq = torch.empty_like(output)
    dk, dv = (torch.empty(t.shape, device=t.device, dtype=output.dtype) for t in (k_new, v_new))
    if not s:
        dkp.zero_()
        dvp.zero_()
        return dq, dk, dv, dkp, dvp
    delta = torch.empty_like(lse, memory_format=torch.contiguous_format)
    bd = max(16, triton.next_power_of_2(d))
    lp = q if lengths is None else lengths
    bm, bn, warps = (32, 64, 4) if mxfp8 else _tiles(q, p, backward=True)
    unit_d = mxfp8 or _unit_d_layout(q, k_new, v_new, k_prefix, v_prefix, grad_output)
    with torch.cuda.device(q.device):
        _delta[(triton.cdiv(s, 32), h, b)](output, grad_output, delta,
            grad_output.stride(), s, h, d, _unit_d_layout(grad_output), 32, bd,
            h//hk if grouped else 0, num_warps=4)
        grad_output, dof = _attention_operand(grad_output, mxfp8, h//hk if grouped else 0)
        _backward_q[(triton.cdiv(s, bm), h, b)](q, k_new, v_new, k_prefix, v_prefix,
            qf, kf, vf, kpf, vpf, dof, lp, grad_output, lse, delta, dq, q.stride(), k_new.stride(), v_new.stride(),
            k_prefix.stride(), v_prefix.stride(), grad_output.stride(), s, p, h, h//hk,
            d, scale, lengths is not None, unit_d, bm, bn, bd, mxfp8, grouped, num_warps=warps, num_stages=1)
        for prefix, k, v, dkt, dvt, count in ((True, k_prefix, v_prefix, dkp, dvp, p),
                                            (False, k_new, v_new, dk, dv, s)):
            if count:
                # The long shared prefix can amortize wider KV tiles. Keep
                # private/short tiles small, and dQ independent (no atomics).
                wide = mxfp8 and prefix and count >= 4096 and d == 256
                kv_rows, kv_warps = (64, 8) if wide else (32, 4)
                _backward_kv[(triton.cdiv(count, kv_rows), hk, 1 if prefix else b)](
                    q, k, v, qf, kpf if prefix else kf, vpf if prefix else vf, dof,
                    lp, grad_output, lse, delta, dkt, dvt, q.stride(),
                    k.stride(), v.stride(), grad_output.stride(), b, s, count, h, hk,
                    h//hk, d, scale, lengths is not None, prefix, unit_d, 32, kv_rows, bd, mxfp8,
                    grouped, grouped and prefix and lengths is None and s % 32 == 0,
                    num_warps=kv_warps, num_stages=1)
    return dq, dk, dv, dkp, dvp


class _SharedPrefixAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kp, vp, lengths, scale, buffers, direct, ready, mx,
                prefix_scales, capture_kv):
        packed = _operands(q, k, v, kp, vp, mx, prefix_scales)
        out, lse = _forward_packed(packed, lengths, scale, q.dtype, mx)
        if capture_kv is not None:
            # Only the designated history slice is published by the caller.
            _, k8, v8, _, _, _, ks, vs, _, _ = packed
            capture_kv(k8, v8, ks.view(k.shape[:-1]), vs.view(v.shape[:-1]))
        ctx.save_for_backward(*packed, out, lse, lengths)
        ctx.mx, ctx.scale, ctx.buffers, ctx.direct = mx, scale, buffers, direct
        ctx.ready = ready
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do):
        if do is None:
            return (None,) * 13
        *packed, out, lse, lengths = ctx.saved_tensors
        buffers = _prefix_buffers(packed[3], packed[4], ctx.buffers, out.dtype)
        if ctx.buffers is not None and any(
                _byte_ranges_overlap(buf, value) for buf in buffers
                for value in (*packed, out, lse, do) if value is not None):
            raise ValueError("prefix gradient outputs must be exclusive of forward/backward inputs")
        dq, dk, dv, dkp, dvp = _backward_packed(
            packed, out, lse, do, lengths, ctx.scale, buffers, ctx.mx)
        if ctx.ready is not None:
            ctx.ready()
        return (dq, dk, dv, None if ctx.direct else dkp, None if ctx.direct else dvp) + (None,) * 8


def shared_prefix_attention(q, k_new, v_new, k_prefix, v_prefix, *,
                            valid_suffix_lengths=None, softmax_scale=None,
                            prefix_grad_buffers=None, prefix_grad_mode="return",
                            prefix_grad_ready=None, mxfp8=False, prefix_scales=None, capture_kv=None):
    """Differentiable CUDA causal shared-prefix GQA (first-order only).

    See the module ownership contract before choosing direct gradient mode.
    Supplying buffers in return mode is allowed only for unbound scratch:
    do not supply buffers already bound to prefix leaf .grad, because autograd
    would accumulate a gradient into itself. Direct mode avoids that path.
    Packed prefix values are detached E4M3 rows plus two [P, Hkv] FP32 scales.
    Their BF16 gradients must use direct mode. The optional capture_kv callback
    consumes the new rows once, before publishing the selected history slice.
    """
    if prefix_grad_mode not in ("return", "direct"):
        raise ValueError("prefix_grad_mode must be 'return' or 'direct'")
    if prefix_grad_mode == "direct" and prefix_grad_buffers is None:
        raise ValueError("direct mode requires explicit prefix gradient buffers")
    if prefix_grad_mode == "direct" and torch.is_grad_enabled() and not any(x.requires_grad for x in (q, k_new, v_new)):
        raise ValueError("direct mode training needs a differentiable Q/new KV input")
    if prefix_grad_ready is not None and (prefix_grad_mode != "direct" or not callable(prefix_grad_ready)):
        raise ValueError("prefix_grad_ready requires direct mode and a callable")
    _check_mx(q, mxfp8)
    if prefix_scales is not None and (not mxfp8 or (torch.is_grad_enabled() and prefix_grad_mode != "direct")):
        raise ValueError("packed history requires MXFP8 and direct gradients for training")
    if capture_kv is not None and (not mxfp8 or not callable(capture_kv)):
        raise ValueError("capture_kv requires MXFP8 and a callable")
    lengths, scale = _validate(q, k_new, v_new, k_prefix, v_prefix,
                               valid_suffix_lengths, softmax_scale, cuda=True, prefix_scales=prefix_scales)
    if prefix_grad_buffers is not None:
        _prefix_buffers(k_prefix, v_prefix, prefix_grad_buffers, q.dtype)
        if any(buffer.numel() and _byte_ranges_overlap(buffer, value)
               for buffer in prefix_grad_buffers for value in (q, k_new, v_new)):
            raise ValueError("prefix gradient outputs may not alias Q/new KV values")
        if prefix_grad_mode == "return":
            for value, buffer in zip((k_prefix, v_prefix), prefix_grad_buffers):
                if value.is_leaf and value.grad is not None and _byte_ranges_overlap(value.grad, buffer):
                    raise ValueError("return-mode buffers must not alias a prefix leaf .grad")
    return _SharedPrefixAttention.apply(q, k_new, v_new, k_prefix, v_prefix,
        lengths, scale, prefix_grad_buffers, prefix_grad_mode == "direct", prefix_grad_ready, mxfp8,
        prefix_scales, capture_kv)


def reference_shared_prefix_attention(q, k_new, v_new, k_prefix, v_prefix, *,
                                      valid_suffix_lengths=None, softmax_scale=None):
    """Small-test-only pure Torch dense oracle; never production fallback."""
    lengths, scale = _validate(q, k_new, v_new, k_prefix, v_prefix,
                               valid_suffix_lengths, softmax_scale, cuda=False)
    b, s, h, d = q.shape
    p, hk = k_prefix.shape[:2]
    if not s:
        return q + (k_new.sum()+v_new.sum()+k_prefix.sum()+v_prefix.sum())*0
    k = torch.cat((k_prefix.unsqueeze(0).expand(b, -1, -1, -1), k_new), 1)
    v = torch.cat((v_prefix.unsqueeze(0).expand(b, -1, -1, -1), v_new), 1)
    k = k.repeat_interleave(h//hk, dim=2).transpose(1, 2)
    v = v.repeat_interleave(h//hk, dim=2).transpose(1, 2)
    score = (q.transpose(1, 2) @ k.transpose(-1, -2))*scale
    mi = torch.arange(s, device=q.device)
    ni = torch.arange(p+s, device=q.device)
    mask = ni[None, :] <= p+mi[:, None]
    if lengths is not None:
        mask = mask[None, None] & (ni[None, None, None, :] < p+lengths[:, None, None, None])
    score = score.masked_fill(~mask, -float("inf"))
    # A zero-length row with P=0 is all masked. Avoid NaN backward entirely.
    any_key = mask.any(-1, keepdim=True)
    score = torch.where(any_key, score, torch.zeros_like(score))
    prob = torch.softmax(score, -1)*any_key
    out = (prob @ v).transpose(1, 2)
    if lengths is not None:
        out = out*(mi[None, :, None, None] < lengths[:, None, None, None])
    return out
