"""Offline validation of resident static B factors on SM120. No worker or network."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

from tools.diagnostics.pearl_static_bench import sizes
from tools.diagnostics.w4_bench_common import benchmark, layers


@dataclass(frozen=True)
class Resident:
    # An immutable version of one W4 projection, valid only with its
    # original ancestor and pB parameters, never a rolling training slot.
    name: str
    w: object
    s: object
    anchor: bytes
    params: bytes
    seed: object
    factors: tuple
    f1: object
    peel: object
    inverse: object
    usable: bool

    def valid_for(self, job, params):
        return self.usable and self.params == params and job.keeps_ancestor(self.anchor)

    def bytes(self):
        return sum(t.nbytes for t in (*self.factors, self.f1, self.peel, self.inverse, self.seed))


class Arena:
    """Static, sequential, byte-exact slices. No training leases or reuse."""

    def __init__(self, size, device):
        import torch

        self.storage = torch.empty(size, dtype=torch.uint8, device=device)
        self.used = 0

    def put(self, t):
        if self.used % 16 or self.used + t.nbytes > self.storage.nbytes:
            raise ValueError("Resident cache size/alignment mismatch")
        target = self.storage.narrow(0, self.used, t.nbytes).view(t.dtype).view(t.shape)
        target.copy_(t)
        self.used += t.nbytes
        return target

    def finish(self):
        if self.used != self.storage.nbytes:
            raise ValueError("Incomplete static allocation")


def _pack_context(item, static, epoch):
    # An anchor change invalidates E2/F1/F2, seed and correction, not the
    # W4 input or the exact norm/row constants.
    e, f, a, b, l2 = item.factors
    return replace(
        item,
        seed=epoch.put(item.seed),
        f1=epoch.put(item.f1),
        peel=epoch.put(item.peel),
        inverse=static.put(item.inverse),
        factors=(epoch.put(e), epoch.put(f), static.put(a), static.put(b), static.put(l2)),
    )


def prepare(name, w, s, work):
    import torch
    import pearl_gemm as g
    from miner_base import protocol
    from guipilot.quant.pearl_ops import _commit, _job_constants, admissible_stats
    from guipilot.quant.pearl_seed import derive_on_device
    from guipilot.quant.training_kernels import unpack

    d = w.device
    n, k = w.shape[0], w.shape[1] * 8
    cfg = protocol.default_mining_config(k, 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
    _, key, _, _ = _job_constants(work, k, d, torch.cuda.current_stream(d).cuda_stream)
    c, t, roots, stats, _ = _commit(g, unpack(w, s), key)
    usable = admissible_stats(stats, k)
    seed, kb = derive_on_device(roots, key, cfg.p_b(n))
    f1 = torch.empty((k, 32), dtype=torch.float8_e4m3fn, device=d)
    f2 = torch.empty_like(f1)
    g.noise_lines(kb, g.LABEL_F1, f1)
    g.noise_lines(kb, g.LABEL_F2, f2)
    a = torch.empty(n, device=d, dtype=torch.bfloat16)
    b = torch.empty_like(a)
    e = torch.empty((n, 32), device=d, dtype=f1.dtype)
    peel = torch.empty((n, 64), device=d, dtype=a.dtype)
    prime = torch.empty((n, k), device=d, dtype=f1.dtype)
    gram = torch.empty((32, 32), device=d, dtype=torch.float32)
    g.noisy_quant_b(c, t, kb, stats, f2.view(torch.int8), f1.T.contiguous(), a, b, e, prime, peel, gram)
    # Match the pinned ascending order of 512-value partial sums.
    partials = stats.view(n, -1, 2)
    sums = torch.zeros(n, device=d)
    for chunk in range(partials.shape[1]):
        sums.add_(partials[:, chunk, 0])
    rms = (sums / k).sqrt().bfloat16()
    rms = ((rms.view(torch.int16) + 2) & -4).view(torch.bfloat16).clamp_min(2.0**-32)
    record = Resident(
        name,
        w,
        s,
        work.ancestor,
        cfg.p_b(n),
        seed.clone(),
        (e, f2, a, b, rms),
        f1,
        peel,
        a.float().reciprocal(),
        usable,
    )
    return record, prime


def _check(rows, tables, slot):
    from tools.diagnostics.pearl_static_weight import rebuild
    import torch

    for item, ref in rows:
        n, k = ref.shape
        dst = slot[: n * k].view(n, k)
        for mode, lookup in tables.items():
            kernel = rebuild(item.w, item.s, item.factors, dst, mode, lookup)
            if not torch.equal(dst.view(torch.uint8), ref.view(torch.uint8)):
                bad = dst.view(torch.uint8) != ref.view(torch.uint8)
                raise RuntimeError(
                    f"{mode} {item.name}: {bad.sum().item()} errors, "
                    f"{bad.any(1).sum().item()} rows, "
                    f"first={bad.nonzero()[:5].tolist()}"
                )
            if "mma.sync." not in kernel.asm["ptx"]:
                raise RuntimeError("Expected SM120 tensor core noise product")


def _run(args):
    import torch
    from guipilot.quant.pearl_runtime import require_pearl

    require_pearl()
    from tools.diagnostics.pearl_fixture import offline_work
    from tools.diagnostics.pearl_static_weight import build_tables, validate_source, rebuild

    torch.set_num_threads(3)
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("Requires CUDA SM120")
    initial_free = torch.cuda.mem_get_info()[0]
    work = offline_work()
    with ExitStack() as stack:
        weights = list(layers(stack, args.model))
        shapes = Counter((w.shape[0], w.shape[1] * 8) for _, w, _ in weights)
        if not shapes or any(n % 64 or k % 512 or k > 42496 or k < 1024 for n, k in shapes):
            raise ValueError("Unexpected W4 layout")
        report = sizes(shapes)
        need = sum(
            v for key, v in report["bytes"].items() if key not in {"fp10_codes", "fp10_scales", "primed"}
        )
        if initial_free < need + 6 * 2**30:
            raise RuntimeError("Not enough VRAM for static W4 weights and scratch")
        device = torch.device("cuda:0")
        tab = {m: build_tables(device, compact=m == "compact") for m in ("compact", "table")}
        tab["direct"] = None
        slot = torch.empty(max(n * k for n, k in shapes), dtype=torch.float8_e4m3fn, device=device)
        torch.cuda.synchronize()
        mark = torch.cuda.memory_allocated()
        request_mark = torch.cuda.memory_stats()["requested_bytes.all.current"]
        torch.cuda.reset_peak_memory_stats()
        data = []
        start = time.perf_counter()
        if args.arena:
            footprint = report["bytes"]
            w4 = Arena(footprint["w4_and_group_scale"], device)
            static = Arena(footprint["alpha_beta"] + footprint["l2"] + footprint["inverse_alpha"], device)
            epoch = Arena(need - w4.storage.nbytes - static.storage.nbytes, device)
        for i, (stem, w, s) in enumerate(weights):
            w, s = (w4.put(w), w4.put(s)) if args.arena else (w.to(device), s.to(device))
            validate_source(w, s, compact=True)
            item, ref = prepare(stem, w, s, work)
            if args.arena:
                item = _pack_context(item, static, epoch)
            _check([(item, ref)], tab, slot)
            data.append(item)
            del ref
            if (i + 1) % 25 == 0:
                print("verified", i + 1, "seconds", round(time.perf_counter() - start, 2), flush=True)
        if args.arena:
            for arena in (w4, static, epoch):
                arena.finish()
        torch.cuda.synchronize()
        report.update(
            arena=args.arena,
            checked=len(data),
            eligible=sum(i.usable for i in data),
            requested_delta=torch.cuda.memory_stats()["requested_bytes.all.current"] - request_mark,
            initial_free_bytes=initial_free,
            slot_bytes=slot.nbytes,
            peak_bytes=torch.cuda.max_memory_allocated(),
            resident_delta=torch.cuda.memory_allocated() - mark,
            payload=sum(i.bytes() for i in data),
            w4_bytes=sum(i.w.nbytes + i.s.nbytes for i in data),
            prepare_and_check_s=time.perf_counter() - start,
        )
        print("resident", report["payload"], report["resident_delta"], report["eligible"], flush=True)

        def generate(i, mode):
            state = data[i]
            n, k = state.w.shape[0], state.w.shape[1] * 8
            rebuild(state.w, state.s, state.factors, slot[: n * k].view(n, k), mode, tab[mode])

        report["full_sweep"] = benchmark(
            {m: lambda i, m=m: generate(i, m) for m in tab},
            repeats=args.repeats,
            copies=len(data),
            captures=1,
        )
        report["sweep_ms"] = {
            m: stats["median_us"] * len(data) / 1000 for m, stats in report["full_sweep"].items()
        }
        if args.verify_proofs:
            from tools.diagnostics.pearl_static_proof import verify_jobs

            cases = {}
            for item in data:
                cases.setdefault(tuple(item.w.shape), (item.name, item.w, item.s))
            report["job_checks"] = verify_jobs(cases.values(), work, tab, slot)
            report["submissions"] = 0
            print("proofs verified", sum(x["verified"] for x in report["job_checks"]), flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument(
        "--arena", action="store_true", help="Separate W4 / row constants / job factor arenas"
    )
    parser.add_argument("--verify-proofs", action="store_true", help="Local synthetic jobs, never sent")
    parser.add_argument("--repeats", default=16, type=int, choices=range(4, 65))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.allow_gpu or args.output.exists():
        parser.error("Use --allow-gpu and a new output file")
    args.model = args.model.resolve(strict=True)
    from guipilot.config_defaults import runtime_cache_environment
    import os

    os.environ.update(runtime_cache_environment())
    import torch

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        report = _run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["sweep_ms"])


if __name__ == "__main__":
    main()
