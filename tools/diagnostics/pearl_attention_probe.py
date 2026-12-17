"""Offline SM120 study: real Pearl kernels on synthetic attention intermediates.

No network, real sessions, user weights or payout data. Deliberately separate
from the training dispatcher: no score tensor is exported by training.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
from time import perf_counter


def shapes(prefix, queries, *, group=6, d=256, tile=1024):
    """Report exact logical GEMMs, before optional reduction-axis slicing."""
    if not queries or min(queries) <= 0 or prefix < 0 or min(group, d, tile) <= 0:
        raise ValueError("Invalid attention geometry")
    q = sum(queries)
    return {
        "qk_dp_common": d,
        "shared_pv_dq": [q * group, prefix, d],
        "shared_dk_dv": [prefix, q * group, d],
        "private_pv_dq": [[s * group, s, d] for s in queries],
        "private_dk_dv": [[s, s * group, d] for s in queries],
        "complete_shared_kv_chunks": divmod(prefix, tile),
        "complete_shared_query_chunks": divmod(q*group, tile),
    }


def _products(q, k, v, do, *, causal):
    import torch
    scale = q.shape[1] ** -.5
    scores = (q.float() @ k.float().T) * scale
    if causal:
        scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    p = scores.softmax(1)
    dp = do.float() @ v.float().T
    ds = p * (dp - (dp * p).sum(1, keepdim=True)) * scale
    p, ds = p.bfloat16(), ds.bfloat16()
    return {
        "PV": (p, v.T.contiguous()), "dQ": (ds, k.T.contiguous()),
        "dK": (ds.T.contiguous(), q.T.contiguous()), "dV": (p.T.contiguous(), do.T.contiguous()),
    }

def _online_pv(q, k, v, multiply, width=1024):
    """One live score block; apply a single softmax across the whole prefix."""
    import torch
    if width <= 0 or k.shape != v.shape or not len(k):
        raise ValueError("Expected a positive block and matching K/V")
    m = q.new_full((len(q),), -torch.inf, dtype=torch.float32)
    denom = torch.zeros_like(m)
    acc = q.new_zeros(q.shape, dtype=torch.float32)
    full = 0
    for start in range(0, len(k), width):
        keys, values = k[start:start+width], v[start:start+width]
        s = (q @ keys.T).float() * q.shape[-1]**-.5
        new_m = torch.maximum(m, s.amax(dim=-1))
        alpha = torch.exp(m - new_m)
        p = torch.exp(s - new_m[:, None])
        denom = denom * alpha + p.sum(dim=-1)
        if len(keys) == width:
            block = multiply(p.to(v.dtype), values)
            full += 1
        else:
            block = p.to(v.dtype) @ values
        acc = acc * alpha[:, None] + block.float()
        m = new_m
    return acc / denom[:, None], full


def _prefix_example(generator, work):
    """No causal diagonal here: the shared history is all visible."""
    import torch
    from guipilot.quant.pearl_ops import pearl_linear

    q, k, v = [torch.randn(n, 256, generator=generator, dtype=torch.bfloat16, device="cuda")
               for n in (1024,31710,31710)]
    def ordinary(p, values):
        return p @ values

    def pearl(p, values):
        return pearl_linear(p, values.T.contiguous(), work, record=True)[0]

    cases = (("bf16", ordinary), ("pearl", pearl))
    timings = {name: [] for name, _ in cases}
    answers = {}
    for _, op in cases:
        _online_pv(q, k, v, op)
    for iteration in range(6):
        for name, op in (cases if iteration % 2 == 0 else reversed(cases)):
            torch.cuda.synchronize()
            start = perf_counter()
            answers[name], full = _online_pv(q, k, v, op)
            torch.cuda.synchronize()
            timings[name].append((perf_counter()-start)*1000)
    result = {name+"_ms": statistics.median(times) for name, times in timings.items()}
    result["samples_ms"] = timings
    result.update(query_rows=len(q), prefix=len(k), full_tiles=full, tail=len(k)%1024,
                  pearl_vs_bf16=float((answers["pearl"]-answers["bf16"]).norm()/answers["bf16"].norm()))
    return result


def _study(trials):
    import torch
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    from guipilot.quant.pearl_ops import pearl_linear
    from guipilot.quant.pearl_proof import verify_candidate, work_from_job
    from tools.diagnostics.pearl_pool_replay import fixture
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("The attention probe requires SM120")
    task = fixture()
    job = task.mining_job()
    work = work_from_job(job)
    quiet = replace(work, target=1)
    rng = torch.Generator(device="cuda").manual_seed(17)
    rows = []
    for masked in (False, True):
        for i in range(trials):
            q, k, v, do = (torch.randn(1024, 256, generator=rng, dtype=torch.bfloat16,
                                       device="cuda") for _ in range(4))
            products = _products(q, k, v, do, causal=masked)
            for name, (a, b) in products.items():
                # Test through the actual GPU candidate and CPU plain-proof checks.
                y, hit = pearl_linear(a, b, work, record=True)
                ref = a.float() @ b.float().T
                error = float((y.float()-ref).norm()/ref.norm())
                passed = hit is not None and verify_candidate(hit, job) is not None
                rows.append(dict(product=name, causal=masked, trial=i, gpu_hit=hit is not None,
                                 verified=passed, relative_error=error))
    # Isolate the cost of a full 1024-wide PV contraction, including Pearl's
    # hash, packing and status read. This does not include computing P.
    a, b = products["PV"]
    times = {}
    for name, op in (("bf16", lambda: a @ b.T), ("pearl", lambda: pearl_linear(a, b, quiet))):
        op()
        torch.cuda.synchronize()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(13)]
        events[0].record()
        for e in events[1:]:
            op()
            e.record()
        torch.cuda.synchronize()
        times[name] = statistics.median(t.elapsed_time(u) for t, u in zip(events, events[1:]))
    return {"offline": True, "submissions": 0, "mkn": [1024,1024,256],
            "tile": [4,64], "tests": rows, "pv_contraction_ms": times,
            "online_pv": _prefix_example(rng, quiet)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--trials", type=int, default=3, choices=range(1,9))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.allow_gpu:
        parser.error("Use --allow-gpu for the local CUDA test")
    if args.output and args.output.exists():
        parser.error("Select a new result file")
    result = _study(args.trials)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
