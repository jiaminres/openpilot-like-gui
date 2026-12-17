"""Experimental single-stream SM120 unit-MX GQA. Does not replace production attention.

- Q and K are quantized per token and head *after* RoPE.
- FP8 KV keeps per-token/head FP32 scales; V is physically transposed for
  native k-major operand loads. The prefix cursor lives on the device.
- Online softmax statistics and output accumulators stay in FP32.
- V scales are absorbed into the unnormalized numerator only.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from tools.diagnostics.qwen38_unit_mx import mx_dispatch, verify_kernel


@triton.jit
def _kv_put(K, V, Key, Value, KS, VS, Pos, S0:tl.constexpr, S1:tl.constexpr,
            V0:tl.constexpr, V1:tl.constexpr, CAP:tl.constexpr, T:tl.constexpr,
            D:tl.constexpr, B:tl.constexpr):
    h = tl.program_id(1)
    t = tl.program_id(0)*B + tl.arange(0,B)
    d = tl.arange(0,D)
    idx = tl.load(Pos) + t
    mask = (t < T) & (idx < CAP)
    k = tl.load(K + t[:,None]*S0 + h*S1 + d[None,:], mask=t[:,None]<T, other=0.).to(tl.float32)
    v = tl.load(V + t[:,None]*V0 + h*V1 + d[None,:], mask=t[:,None]<T, other=0.).to(tl.float32)
    sk = tl.maximum(tl.max(tl.abs(k),1), 1.e-12) / 448.
    sv = tl.maximum(tl.max(tl.abs(v),1), 1.e-12) / 448.
    k8 = tl.minimum(tl.maximum(k / sk[:,None], -448.),448.).to(tl.float8e4nv)
    v8 = tl.minimum(tl.maximum(v / sv[:,None], -448.),448.).to(tl.float8e4nv)
    tl.store(Key + h*CAP*D + idx[:,None]*D + d[None,:], k8, mask=mask[:,None])
    tl.store(Value + h*CAP*D + idx[:,None] + d[None,:]*CAP, v8, mask=mask[:,None])
    tl.store(KS+h*CAP+idx, sk, mask=mask)
    tl.store(VS+h*CAP+idx, sv, mask=mask)


@triton.jit
def _attn_range(q8, sq, Key, Value, KS, VS, acc, m_i, l_i, qi, start,
                kvh, lo, hi, Scale, T:tl.constexpr, CAP:tl.constexpr, D:tl.constexpr,
                BN:tl.constexpr, MASK:tl.constexpr):
    n = tl.arange(0,BN)
    d = tl.arange(0,D)
    qscale = sq * (Scale * 1.4426950408889634)
    for b in range(lo, hi):
        j = b*BN + n
        base = kvh * CAP
        if MASK:
            active = j < start+T
        else:
            active = tl.full((BN,), 1, tl.int1)
        k = tl.load(Key + (base+j[:,None])*D + d[None,:], mask=active[:,None],other=0.)
        ks = tl.load(KS+base+j, mask=active,other=0.)
        s = tl.dot(q8, tl.trans(k), out_dtype=tl.float32)
        s = s * qscale[:,None] * ks[None,:]
        if MASK and T == 1:
            s = tl.where(active[None,:],s,-float("inf"))
        elif MASK:
            s = tl.where(j[None,:] <= start + qi[:,None],s,-float("inf"))
        mx = tl.maximum(m_i, tl.max(s,1))
        alpha = tl.exp2(m_i - mx)
        p = tl.exp2(s - mx[:,None])
        l_i = l_i * alpha + tl.sum(p,1)
        v = tl.load(Value + base*D + d[None,:]*CAP + j[:,None], mask=active[:,None],other=0.)
        vs = tl.load(VS+base+j, mask=active,other=0.)
        raw_p = p * vs[None,:]
        sp = tl.maximum(tl.max(raw_p,1),1.e-30)/448.
        p8 = tl.minimum(raw_p/sp[:,None],448.).to(tl.float8e4nv)
        pv = tl.dot(p8, v, out_dtype=tl.float32)
        acc = acc * alpha[:,None] + pv * sp[:,None]
        m_i = mx
    return acc, m_i, l_i


@triton.jit
def _attention_mx(Q, Key, Value, KS, VS, Pos, Output, Stats, Scale,
                  T:tl.constexpr, H:tl.constexpr, G:tl.constexpr, CAP:tl.constexpr,
                  S0:tl.constexpr, S1:tl.constexpr, D:tl.constexpr, SPLITS:tl.constexpr,
                  BM:tl.constexpr, BN:tl.constexpr, FAST:tl.constexpr):
    head = tl.program_id(0)
    block = tl.program_id(1)
    m = tl.arange(0, BM)
    n = tl.arange(0, BN)
    d = tl.arange(0, D)
    start = tl.load(Pos)
    if T == 1:
        # Group all Q heads that share this KV head; multiple CTAs scan disjoint KV spans.
        kvh = head
        qi = head*G + m
        valid = m < G
        qoff = qi*S1
        out_idx = block*H + qi
        stride = tl.cdiv(start + 1, SPLITS * BN)
        lo = block * stride
        hi = tl.minimum(lo + stride, tl.cdiv(start+1, BN))
    else:
        kvh = head // G
        qi = block*BM + m
        valid = qi < T
        qoff = qi*S0 + head*S1
        out_idx = qi*H + head
        lo = 0
        hi = tl.cdiv(start + tl.minimum((block+1)*BM,T),BN)
    q = tl.load(Q + qoff[:,None] + d[None,:], mask=valid[:,None], other=0.).to(tl.float32)
    sq = tl.maximum(tl.max(tl.abs(q),1), 1.e-12) / 448.
    q8 = tl.minimum(tl.maximum(q/sq[:,None], -448.),448.).to(tl.float8e4nv)
    m_i = tl.full((BM,), -float("inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM,D),tl.float32)
    if FAST and T > 1:
        last = (start+block*BM)//BN
        acc, m_i, l_i = _attn_range(q8, sq, Key, Value, KS, VS, acc, m_i, l_i, qi, start,
            kvh, lo, last, Scale, T, CAP, D, BN, False)
        lo = last
    acc, m_i, l_i = _attn_range(q8, sq, Key, Value, KS, VS, acc, m_i, l_i, qi, start,
        kvh, lo, hi, Scale, T, CAP, D, BN, True)
    if T == 1:
        tl.store(Stats + out_idx * 2, m_i, mask=valid)
        tl.store(Stats + out_idx * 2 + 1, l_i, mask=valid)
    else:
        acc = acc / l_i[:,None]
    tl.store(Output + out_idx[:,None]*D + d[None,:], acc, mask=valid[:,None])


@triton.jit
def _merge_mx(Part, Stats, Out, H:tl.constexpr, D:tl.constexpr, SPLITS:tl.constexpr,
              WIDTH:tl.constexpr):
    h = tl.program_id(0)
    d = tl.program_id(1)*WIDTH + tl.arange(0, WIDTH)
    idx = tl.arange(0, SPLITS)*H+h
    maxima = tl.load(Stats + idx*2)
    denom = tl.load(Stats + idx*2 + 1)
    factors = tl.exp2(maxima - tl.max(maxima, 0))
    total = tl.sum(factors * denom, 0)
    x = tl.load(Part + idx[:,None] * D + d[None,:])
    y = tl.sum(x * factors[:,None], 0) / total
    tl.store(Out + h * D + d, y)


@dataclass(frozen=True)
class Config:
    block_m: int = 32
    block_n: int = 64
    warps: int = 4
    stages: int = 2
    splits: int = 128
    decode_n: int = 64
    decode_warps: int = 2
    decode_stages: int = 2
    fast: bool = True


class KV:
    def __init__(self, capacity, device, config=Config(), *, mx=True):
        if capacity <= 0 or capacity % 32 or torch.cuda.get_device_capability(device) != (12,0):
            raise ValueError("Expected an aligned SM120 cache")
        self.capacity, self.config, self.mx = capacity, config, mx
        self.k = torch.empty((4,capacity,256),device=device,dtype=torch.float8_e4m3fn)
        self.v = torch.empty((4,256,capacity),device=device,dtype=self.k.dtype)
        self.ks = torch.empty((4,capacity),device=device,dtype=torch.float32)
        self.vs = torch.empty_like(self.ks)
        self.audit = {}

    def nbytes(self):
        return sum(t.nbytes for t in (self.k,self.v,self.ks,self.vs))

    def __call__(self, q, k, v, length, scale):
        t = q.shape[1]
        if (t <= 0 or q.shape != (1,t,24,256) or k.shape != (1,t,4,256) or v.shape != k.shape
                or any(x.dtype != torch.bfloat16 or x.stride(-1)!=1 or x.device != self.k.device for x in (q,k,v))
                or length.shape!=(1,) or length.dtype != torch.int32 or length.device != q.device):
            raise ValueError("Expected batch-one Qwen-27B BF16 Q,K,V and device int32[1] cursor")
        h, d, c, cap = 24, 256, self.config, self.capacity
        chunk = 1 if t==1 else 16
        _kv_put[(triton.cdiv(t,chunk),4)](k, v, self.k, self.v, self.ks, self.vs, length,
            k.stride(1), k.stride(2), v.stride(1), v.stride(2), cap, t, d, chunk,
            num_warps=1 if t==1 else 4)
        out = torch.empty(q.shape,device=q.device,dtype=q.dtype)
        if t == 1:
            bm,bn,nw,stages = 16,c.decode_n,c.decode_warps,c.decode_stages
            grid = (4,c.splits)
            dest = torch.empty((c.splits,h,d),device=q.device,dtype=torch.float32)
            scratch = torch.empty((c.splits,h,2),device=q.device,dtype=torch.float32)
        else:
            bm,bn,nw,stages = c.block_m,c.block_n,c.warps,c.stages
            grid, dest, scratch = (h,triton.cdiv(t,bm)),out,self.ks
        with mx_dispatch(self.mx, entry="_attention_mx"):
            obj = _attention_mx[grid](q, self.k, self.v, self.ks, self.vs, length, dest, scratch, float(scale),
                t,h,6,cap,q.stride(1),q.stride(2),d,c.splits,bm,bn,c.fast,num_warps=nw,num_stages=stages)
        if t == 1:
            _merge_mx[(h,8)](dest,scratch,out,h,d,c.splits,32,num_warps=2)
        if t not in self.audit:
            self.audit[t] = verify_kernel(obj, self.mx)
        return out
