"""Offline Pearl V4 projections for the cached-image latency diagnostic only.

No gateway, wallet, background workers, online jobs or proof export. Ordinary
calls are unchanged outside the exact captured prefill shape. The GPU latch
is armed for every image, including timed calls.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from guipilot.quant.pearl_ops import _commit, _job_constants, _noise, _signal_class, admissible_stats
from guipilot.quant.pearl_proof import work_from_job, verify_candidate
from guipilot.quant.pearl_pool import PoolRehearsal
from tools.diagnostics.pearl_pool_replay import fixture
from tools.diagnostics.pearl_prefill_weights import weight_view


def launch_shape(m, n, k, *, vision):
    """Only pad inside GEMM. M=1 is never eligible, irrespective of alignment."""
    if min(m, n, k) <= 0 or m < 4:
        return None
    if vision:
        k = 4352 if k == 4304 else k
        n = 4352 if n == 4304 else n
    if (n % 64 or n >= 2**24 or k < 1024 or k > 42496
            or (k % 512 and not (vision and k in (1152, 3456, 4352)))):
        return None
    return (m + 31) // 32 * 32, n, k


@dataclass
class Projection:
    name: str
    op: object
    vision: bool
    real: tuple
    shape: tuple
    seed: torch.Tensor
    f1: torch.Tensor
    f2_t: torch.Tensor
    inv: torch.Tensor
    peel: torch.Tensor
    factors: tuple | None
    prime: torch.Tensor | None
    key: torch.Tensor
    threshold: torch.Tensor
    params: bytes
    zero: torch.Tensor | None
    usable: bool

    def weight(self):
        if not self.vision:
            return weight_view(self.op)
        _, n, k = self.shape
        return pad2d(self.op.weight, n, k)

    def prepared(self, slot):
        if self.prime is not None:
            return self.prime
        _, n, k = self.shape
        return weight_view(self.op, slot[:n*k].view(n, k), self.factors)


def pad2d(x, n, k):
    if x.shape == (n, k):
        return x.contiguous()
    if x.ndim != 2 or n < x.size(0) or k < x.size(1):
        raise ValueError("Cannot truncate projection input")
    return F.pad(x, (0, k-x.size(1), 0, n-x.size(0))).contiguous()


def _setup(g, work, name, op, rows, vision, slot):
    from miner_base import protocol
    from guipilot.quant.pearl_seed import derive_on_device
    n0, k0 = (op.out_features, op.in_features) if vision else (op.n, op.k)
    m, n, k = launch_shape(rows, n0, k0, vision=vision)
    weight = pad2d(op.weight, n, k) if vision else weight_view(op)
    device = weight.device
    cfg = protocol.default_mining_config(k, 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
    ka, kb, threshold, _ = _job_constants(work, k, device, torch.cuda.current_stream(device).cuda_stream)
    bc, bs, roots, stats, _ = _commit(g, weight, kb)
    usable = admissible_stats(stats, k)
    zero = weight[:n0].abs().amax(1) == 0
    if not zero.any().item():
        zero = None
    seed, noise = derive_on_device(roots, kb, cfg.p_b(n))
    f1 = torch.empty((k, 32), device=device, dtype=torch.float8_e4m3fn)
    f2 = torch.empty_like(f1)
    g.noise_lines(noise, g.LABEL_F1, f1)
    g.noise_lines(noise, g.LABEL_F2, f2)
    if vision:
        prime, peel, alpha = _noise(g, bc, bs, noise, stats, f1, f2, side_b=True)
        factors = None
    else:
        alpha = torch.empty(n, device=device, dtype=torch.bfloat16)
        beta = torch.empty_like(alpha)
        e = torch.empty((n, 32), device=device, dtype=f1.dtype)
        peel = torch.empty((n, 64), device=device, dtype=alpha.dtype)
        ref = torch.empty((n, k), device=device, dtype=f1.dtype)
        gram = torch.empty((32, 32), device=device, dtype=torch.float32)
        g.noisy_quant_b(bc, bs, noise, stats, f2.view(torch.int8), f1.T.contiguous(),
                        alpha, beta, e, ref, peel, gram)
        sums = torch.zeros(n, device=device)
        partials = stats.view(n, -1, 2)
        for chunk in range(partials.shape[1]):
            sums.add_(partials[:, chunk, 0])
        rms = (sums / k).sqrt().bfloat16()
        rms = ((rms.view(torch.int16) + 2) & -4).view(torch.bfloat16).clamp_min(2.**-32)
        factors = (e, f2, alpha, beta, rms)
        test = weight_view(op, slot[:n*k].view(n, k), factors)
        if not torch.equal(test.view(torch.uint8), ref.view(torch.uint8)):
            raise RuntimeError(f"Static B reconstruction mismatch: {name}")
        prime = None
    return Projection(name, op, vision, (rows, n0, k0), (m, n, k), seed.clone(), f1.view(torch.int8),
                      f2.T.contiguous(), alpha.float().reciprocal(), peel, factors, prime, ka, threshold,
                      cfg.p_a(m), zero, usable)

class PrefillOps:
    """A single-stream offline job; all CUDA-graph addresses stay owned until exit."""
    def __init__(self, projections):
        import pearl_gemm as g
        self.g = g
        self.pool = PoolRehearsal()
        self.task = self.pool.use_v4_fixture(fixture())
        self.job = self.task.mining_job()
        self.work = work_from_job(self.job)
        # Timing exercises the normal, vanishingly rare hit path. A separate
        # untimed replay writes a real candidate on this same graph.
        difficult = replace(self.work, target=1)
        self.config = replace(g.default_mixed_gemm_config(), ltile_cols=64, tile_k=128)
        self.projections = []
        self.calls = Counter()
        self.discover = False
        self.nonfinite = set()
        self.excluded = set()
        self.enabled = set()
        self.device = dev = torch.device("cuda", torch.cuda.current_device())
        self.slot = torch.empty(max((op.k*op.n for _, op, _, vis in projections if not vis), default=0),
                                device=dev, dtype=torch.float8_e4m3fn)
        for name, op, rows, vision in projections:
            proj = _setup(g, difficult, name, op, rows, vision, self.slot)
            if not proj.usable:
                self.excluded.add(len(self.projections))
            self.projections.append(proj)
        self.bad = torch.zeros(len(projections), device=dev, dtype=torch.bool)
        self.signal = _signal_class(g)(dev)
        self.signal.codes_payload = torch.empty(max(p.shape[0]*p.shape[2] for p in self.projections),
                                                device=dev, dtype=torch.int8)
        self.signal.scales_payload = torch.empty(self.signal.codes_payload.numel()//8,
                                                 device=dev, dtype=torch.bfloat16)
        # Cached job constants must never be modified, even for the hit test.
        self.hard = {p.shape[2]: p.threshold for p in self.projections}
        for p in self.projections:
            p.threshold = p.threshold.clone()
        self.easy = {k: _job_constants(self.work, k, dev, torch.cuda.current_stream().cuda_stream)[2]
                     for k in self.hard}

    def reset(self):
        self.signal.record.zero_()
        self.signal.lock.zero_()
        self.bad.zero_()

    def test_target(self, index, *, easy):
        p = self.projections[index]
        p.threshold.copy_((self.easy if easy else self.hard)[p.shape[2]])

    def errors(self):
        return set(self.bad.nonzero().flatten().tolist())

    def apply(self, index, x, fallback):
        p = self.projections[index]
        m0, n0, k0 = p.real
        m, n, k = p.shape
        rows = x.numel() // k0
        if x.shape[-1] != k0 or x.dtype != torch.bfloat16 or x.device != self.device:
            raise ValueError(f"Unexpected input: {p.name}")
        if rows == 1 or index not in self.enabled or index in self.excluded:
            self.calls["decode" if rows == 1 else "fallback"] += 1
            return fallback(x)
        if rows != m0:
            raise ValueError(f"Changed prefill geometry for {p.name}: {rows} vs {m0}")
        a = pad2d(x.reshape(rows, k0), m, k)
        codes, scales, _, stats, keys = _commit(self.g, a, p.key, seed=p.seed, params=p.params)
        if k > 8192:
            # The host does not synchronize per layer. Discovery removes outliers
            # before capture; reject a changed guard on ANY measured replay.
            parts = stats.view(m, -1, 2)
            rms = (parts[..., 0].sum(1) / k).sqrt().clamp_min(2.**-32)
            self.bad[index].copy_(~(parts[..., 1].amax(1) <= 104.*rms).all())
            if self.discover and self.bad[index].item():
                # Never propagate a rejected activation into later layers.
                # Only the dry run synchronizes here, never the captured path.
                self.excluded.add(index)
                return fallback(x)
        self.calls["vision" if p.vision else "text"] += 1
        aa, beta = scales.new_empty(m), scales.new_empty(m)
        e, ap = p.f1.new_empty((m, 32), dtype=torch.float8_e4m3fn), p.f1.new_empty(
            (m, k), dtype=torch.float8_e4m3fn)
        peel = scales.new_empty((m, 64))
        if stats is None:
            from guipilot.quant.pearl_vision import prepare_128
            prepare_128(codes, scales, keys[32:64], p.f1, p.f2_t, aa, beta, e, ap, peel, side_b=False)
        else:
            self.g.noisy_quant(codes, scales, keys[32:64], stats, p.f1, p.f2_t, aa, beta, e, ap, peel)
        bp = p.prepared(self.slot)
        out = x.new_empty((m, n))
        self.g.mixed_gemm(ap, bp, peel, p.peel, aa, p.inv, keys[64:96], p.threshold, out,
                          self.signal, codes, scales, p.seed, config=self.config, layer_id=index,
                          record_hits=True)
        y = out[:m0, :n0]
        y.masked_fill_((a[:m0].abs().amax(1) == 0)[:, None], 0.)
        if p.zero is not None:
            y.masked_fill_(p.zero[None, :], 0.)
        if p.vision and p.op.bias is not None:
            y = y + p.op.bias
        if self.discover and not torch.isfinite(y).all().item():
            if not torch.isfinite(x).all().item():
                raise RuntimeError(f"Non-finite input to {p.name}")
            self.nonfinite.add(index)
            self.excluded.add(index)
            print(f"Non-finite output, excluding {p.name} {p.real}", flush=True)
            return fallback(x)
        return y.reshape(*x.shape[:-1], n0)

    def verify_latched(self, allowed):
        """Recreate the winning committed planes locally; never export any private input."""
        from guipilot.quant.pearl_ops import Candidate
        old = self.signal.record
        try:
            self.signal.record = old.cpu()
            if not self.signal.record[0].item():
                raise RuntimeError("Expected a device hit in the easy-target replay")
            hit, payload = self.signal._parse_record_locked()
        finally:
            self.signal.record = old
        if not hit.valid or not payload or hit.layer_id not in allowed:
            raise RuntimeError("No payload, invalid hit or unexpected projection")
        p = self.projections[hit.layer_id]
        m, n, k = p.shape
        if ((hit.m, hit.n, hit.k) != (m, n, k) or (hit.ltile_rows, hit.ltile_cols) != (4, 64)
                or hit.commitment_hash_B != bytes(p.seed.cpu()) or hit.target != bytes(self.easy[k].cpu())):
            raise RuntimeError("Stale anchor, wrong tile or incorrect target")
        ac = self.signal.codes_payload[:m*k].view(m, k)
        at = self.signal.scales_payload[:m*k//8].view(m, k//8)
        weight = p.weight()
        bc = torch.empty_like(weight, dtype=torch.int8)
        bt = weight.new_empty((n, k//8))
        self.g.pre_quant(weight.view(-1, 512), bc.view(-1, 512), bt.view(-1, 64))
        candidate = Candidate(self.work, 4*hit.tile_row, 64*hit.tile_column,
                              (ac.cpu(), at.cpu(), bc.cpu(), bt.cpu()))
        proof = verify_candidate(candidate, self.job)
        if proof is None:
            return None
        self.pool.preview(self.task, proof, kind="plain")
        return dict(name=p.name, shape=p.shape, actual=p.real, verified=True, submitted=False)
