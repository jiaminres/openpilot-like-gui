"""Projection-local Pearl v4 pipeline. No resident per-layer FP10 copies."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import os
import torch


class InadmissibleScale(Exception):
    """Finite input outside the V4 exponent strip; never publish this product."""


def admissible_stats(stats, k):
    # For K <= 8192, peak/RMS <= sqrt(K) < 91, so no finite normal
    # row can approach the V4 lower bound of 4 after scaling. Larger
    # contractions (notably Qwen's 17408-wide down projection) can.
    if k <= 8192:
        return True
    pairs = stats.view(-1, k // 512, 2)
    l2 = (pairs[..., 0].sum(1) / k).sqrt().clamp_min(2.**-32)
    linf = pairs[..., 1].amax(1).clamp_min(2.**-32)
    # Guard before rounding: margin over the consensus 4.0 threshold
    # covers BF16/grid rounding and the addition order across 512-blocks.
    return bool((linf <= 104. * l2).all())


@dataclass(frozen=True)
class Work:
    header: bytes
    ancestor: bytes
    target: int

    def __post_init__(self):
        if (not isinstance(self.header, bytes) or len(self.header) != 76
                or not isinstance(self.ancestor, bytes) or len(self.ancestor) != 108
                or type(self.target) is not int or not 0 < self.target < 2**256):
            raise ValueError("Invalid Pearl v4 job")


@lru_cache(maxsize=1)
def _signal_class(g):
    # Keep both dynamic FP10 planes live through the status read. There is no
    # need for a second M*K payload, an asynchronous host latch or libatomic.
    from pearl_gemm.pow._hit_signal import RECORD_WORDS

    class LocalHit(g.HitSignal):
        def __init__(self, device):
            self.device = device
            self._poisoned_error = None
            self.record = torch.zeros(RECORD_WORDS, device=device, dtype=torch.uint32)
            self.lock = torch.zeros(1, device=device, dtype=torch.int32)
            self.codes_payload = torch.empty(0, device=device, dtype=torch.int8)
            self.scales_payload = torch.empty(0, device=device, dtype=torch.bfloat16)

    return LocalHit


@lru_cache(maxsize=64)
def _job_constants(work, k, device, stream):
    # Only public, small header constants are cached; never activations,
    # original weights or slot addresses. The stream key orders H2D use.
    from miner_base import protocol as v4
    key_a, key_b = v4.commitment_keys(work.header, work.ancestor)
    threshold = min(2**256 - 1, work.target * 4 * 64 * k).to_bytes(32, "little")
    words = torch.frombuffer(bytearray(key_a + key_b + threshold), dtype=torch.uint8)
    data = words.to(device)
    return data[:32], data[32:64], data[64:], threshold


def _commit(g, x, key, *, seed=None, params=None):
    rows, k = x.shape
    # k128 rows are concatenated in the same byte order solely for the
    # prequant and Merkle planes. Groups of eight never cross row boundaries.
    # CuTe consumes a DLPack view, which cannot be exported with requires_grad.
    # _FrozenProjection owns dX; do not detach the LoRA branch or checkpoint input.
    flat = x.detach() if k % 512 == 0 else x.detach().view(-1, 512)
    codes = torch.empty_like(flat, dtype=torch.int8)
    scales = flat.new_empty(flat.shape[0], flat.shape[1] // 8)
    g.pre_quant(flat, codes, scales)
    roots = torch.empty((2, 32), device=x.device, dtype=torch.uint8)
    cfg = g.TensorHashConfig(chunk_size=1024)
    scratch = roots.new_empty(g.tensor_hash_workspace_bytes(*flat.shape, cfg))
    stats = (torch.empty(2 * (rows * k // 512), device=x.device, dtype=torch.float32)
             if k % 512 == 0 else None)
    keys = None
    if seed is None:
        g.tensor_hash_plus_stats_b(codes, scales, key, roots[0], roots[1], scratch, stats, config=cfg)
    else:
        keys = roots.new_empty(96)
        g.tensor_hash_plus_stats(codes, scales, key, seed, roots[0], roots[1], scratch,
                                 keys, stats, p_a=params, config=cfg)
    return codes.view(rows, k), scales.view(rows, k // 8), roots, stats, keys


def _noise(g, codes, scales, key, stats, f1, f2, *, side_b):
    rows, k = codes.shape
    alpha, beta = scales.new_empty(rows), scales.new_empty(rows)
    lines = f1.new_empty(rows, 32)
    primed = f1.new_empty(rows, k)
    peel = scales.new_empty(rows, 64)
    packed, raw = (f2, f1) if side_b else (f1, f2)
    factor = packed.view(torch.int8)
    other = raw.T.contiguous()
    if stats is None:
        from .pearl_vision import prepare_128
        prepare_128(codes, scales, key, factor, other, alpha, beta,
                    lines, primed, peel, side_b=side_b)
    elif side_b:
        gram = torch.empty((32, 32), device=codes.device, dtype=torch.float32)
        g.noisy_quant_b(codes, scales, key, stats, factor, other, alpha, beta,
                        lines, primed, peel, gram)
    else:
        g.noisy_quant(codes, scales, key, stats, factor, other, alpha, beta,
                      lines, primed, peel)
    if os.getenv("GUIPILOT_PROJECTION_AUDIT") == "1":
        for label, tensor in (("codes", scales), ("alpha", alpha), ("beta", beta),
                              ("lines", lines), ("primed", primed), ("peel", peel)):
            bad = ~torch.isfinite(tensor.float())
            if bad.any():
                loc = bad.nonzero()[0]
                row = loc[0]
                raise RuntimeError(
                    f"bad {label} {tuple(codes.shape)} side_b={side_b} at {loc.tolist()}, "
                    f"count={int(bad.sum())}, code_absmax={int(codes[row].abs().max())}, "
                    f"scale_absmax={float(scales[row].abs().max())}, "
                    f"alpha={alpha[row].item()}, beta={beta[row].item()}")
    return primed, peel, alpha


@dataclass(frozen=True)
class Candidate:
    work: Work
    row: int
    col: int
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class _Opening:
    work: Work
    signal: object
    threshold: bytes
    commitment: torch.Tensor
    seed: torch.Tensor
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    def result(self):
        signal = self.signal
        if not signal.record[0].item():
            return None
        hit, has_payload = signal._parse_record_locked()
        ac, ass, bc, bs = self.planes
        m, k = ac.shape
        if (not hit.valid or has_payload or (hit.m, hit.n, hit.k) != (m, bc.shape[0], k)
                or (hit.ltile_rows, hit.ltile_cols) != (4, 64) or hit.target != self.threshold
                or hit.commitment_hash_A != bytes(self.commitment.cpu())
                or hit.commitment_hash_B != bytes(self.seed.cpu())):
            raise RuntimeError("Mismatched Pearl GPU result")
        return Candidate(self.work, hit.tile_row * 4, hit.tile_column * 64,
                         (ac.cpu(), ass.cpu(), bc.cpu(), bs.cpu()))


class HitReader:
    """Delay the status wait by one launch; never retain a graph or a weight slot."""
    def __init__(self, offer, limit=224 << 20):
        self.offer = offer
        self.limit = limit
        self.pending = self.host = None
        self.deferred = self.blocking = 0

    def drain(self):
        if self.pending is not None:
            event, item = self.pending
            event.synchronize()
            self.pending = None
            hit = item.result()
            if hit is not None:
                self.offer(hit)

    def capture(self, item):
        # All kernels for the next projection are already enqueued. Only
        # now wait for the previous one; the CPU buffer has a single owner.
        self.drain()
        record = item.signal.record
        size = sum(p.numel() * p.element_size() for p in item.planes)
        if size > self.limit:
            self.blocking += 1
            item.signal.record = record.cpu()
            return item.result()
        if self.host is None:
            self.host = torch.empty_like(record, device="cpu", pin_memory=True)
        self.host.copy_(record, non_blocking=True)
        event = torch.cuda.current_stream(record.device).record_event()
        item.signal.record = self.host
        self.pending = event, item
        self.deferred += 1
        return None


@torch.no_grad()
def pearl_linear(x, weight, work: Work, *, record=True, reader=None):
    """One actual dense GEMM; returns an unverified opening only on a device hit."""
    import pearl_gemm as g
    from miner_base import protocol as v4

    m, k = x.shape
    n = weight.shape[0]
    device = x.device
    if (not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or device != weight.device or torch.cuda.get_device_capability(device) != (12, 0)
            or not m or m % 32 or n <= 0 or n % 64 or weight.shape != (n, k)
            or not 1024 <= k <= 42496 or (k % 512 and k not in (1152, 3456, 4352))):
        raise ValueError("Invalid SM120 Pearl projection matrix")
    cfg = v4.default_mining_config(k, 32, ltile_cols=64, device=v4.Device.BLACKWELL)
    from .pearl_seed import derive_on_device
    key_a, key_b, threshold_gpu, threshold = _job_constants(
        work, k, device, torch.cuda.current_stream(device).cuda_stream)
    bc, bs, roots, stats, _ = _commit(g, weight.contiguous(), key_b)
    if not admissible_stats(stats, k):
        raise InadmissibleScale("B: row peak/RMS outside the safe V4 range")
    seed_gpu, kb = derive_on_device(roots, key_b, cfg.p_b(n))
    f1 = torch.empty((k, 32), dtype=torch.float8_e4m3fn, device=device)
    f2 = torch.empty_like(f1)
    g.noise_lines(kb, g.LABEL_F1, f1)
    g.noise_lines(kb, g.LABEL_F2, f2)
    b, peel_b, alpha_b = _noise(g, bc, bs, kb, stats, f1, f2, side_b=True)
    ac, ass, _, stats, keys = _commit(g, x.contiguous(), key_a, seed=seed_gpu,
                                     params=cfg.p_a(m))
    if not admissible_stats(stats, k):
        raise InadmissibleScale("A: row peak/RMS outside the safe V4 range")
    a, peel_a, alpha_a = _noise(g, ac, ass, keys[32:64], stats, f1, f2, side_b=False)
    signal = _signal_class(g)(device)
    out = x.new_empty(m, n)
    audit = os.getenv("GUIPILOT_PROJECTION_AUDIT") == "1"
    if audit:
        for name, val in (("input", x), ("weight", weight), ("alpha_a", alpha_a), ("alpha_b", alpha_b),
                          ("peel_a", peel_a), ("peel_b", peel_b), ("A", a), ("B", b)):
            if not torch.isfinite(val.float()).all():
                raise RuntimeError(f"Pearl {name} not finite at {(m,n,k)}")
    config = replace(g.default_mixed_gemm_config(), ltile_cols=64, tile_k=128)
    if not record:
        from .pearl_replay import replay_gemm
        replay_gemm(a, b, peel_a, peel_b, alpha_a, alpha_b.float().reciprocal(),
                    keys[64:96], threshold_gpu, out, signal, seed_gpu, config)
    else:
        g.mixed_gemm(a, b, peel_a, peel_b, alpha_a, alpha_b.float().reciprocal(),
                     keys[64:96], threshold_gpu, out, signal, ac, ass, seed_gpu,
                     config=config, record_hits=True)
    # The protocol floors RMS even for all-zero rows. Low precision peel
    # leaves tiny nonzero residues there. Never leak those into masked dX.
    out.masked_fill_((x.abs().amax(dim=1) == 0)[:, None], 0.)
    out.masked_fill_((weight.abs().amax(dim=1) == 0)[None, :], 0.)
    if audit:
        sample = torch.linspace(0, m-1, 16, device=device).long()
        expected = x[sample] @ weight.T
        relative = (out[sample] - expected).float().norm() / expected.float().norm().clamp_min(1e-9)
        if not torch.isfinite(out).all() or not relative < .35:
            raise RuntimeError(f"Pearl {(m,n,k)} rel={relative.item()} "
                               f"ref={expected.abs().max().item()} out={out.abs().max().item()}")
    if not record:
        return out, None
    opening = _Opening(work, signal, threshold, keys[64:96], seed_gpu, (ac, ass, bc, bs))
    if reader is not None:
        return out, reader.capture(opening)
    signal.record = signal.record.cpu()
    return out, opening.result()
