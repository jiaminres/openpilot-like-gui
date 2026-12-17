"""Offline SM120 training benchmark. No data capture, optimizer or network."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

from tools.diagnostics.w4_bench_common import benchmark, layers


def _verify(w, s, tr):
    import torch
    from guipilot.quant.training_kernels import mx_quant, mx_packed, unpack
    ref, factors = mx_quant(unpack(w, s, tr))
    cold, scales = mx_packed(w, s, tr)
    hot, reused = mx_packed(w, s, tr, cached=scales)
    if not (reused is scales and torch.equal(factors, scales)
            and torch.equal(ref.view(torch.uint8), cold.view(torch.uint8))
            and torch.equal(cold.view(torch.uint8), hot.view(torch.uint8))):
        raise RuntimeError("MXFP8 immutable weight cache differs from dynamic BF16 reference")


def _time_pack(data, tr, repeats):
    from guipilot.quant.training_kernels import mx_packed
    bank = []
    for weight, original_scale in data:
        w, s = weight.cuda(), original_scale.cuda()
        _, factors = mx_packed(w, s, tr)
        bank.append((w, s, factors))

    def op(i, use_cache):
        w, s, factors = bank[i]
        return mx_packed(w, s, tr, cached=factors if use_cache else None)

    timing = benchmark({"dynamic": lambda i: op(i, False), "cache": lambda i: op(i, True)},
                       repeats=repeats, copies=len(bank), captures=3)
    return {key: result["median_us"] for key, result in timing.items()}


def _time_projection(w, s, tr, m, repeats):
    import torch
    import triton
    from guipilot.quant.training_kernels import mx_packed, mx_quant, mx_apply, _mx_mm
    w, s = w.cuda(), s.cuda()
    b, sb = mx_packed(w, s, tr)
    n, k = b.shape
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    debug = {}
    buf = torch.empty(m, n, device=x.device, dtype=x.dtype)

    def old(_):
        ww, ws = mx_packed(w, s, tr)
        a, sa = mx_quant(x)
        _mx_mm[(triton.cdiv(m, 64), triton.cdiv(n, 128))](
            a, sa, ww, ws, buf, m, n, k, 64, 128, 128, num_warps=4, num_stages=2)
        return buf

    def new(_):
        return mx_apply(x, *mx_packed(w, s, tr))

    def hot(_):
        return mx_apply(x, *mx_packed(w, s, tr, cached=sb))

    expected = old(0)
    if not torch.equal(expected, mx_apply(x, b, sb, inspect=debug)) or not torch.equal(expected, hot(0)):
        raise RuntimeError(f"Projection output changed: {m,n,k}")
    if "kind::mxf8f6f4.block_scale" not in debug["kernel"].asm["ptx"]:
        raise RuntimeError("MXFP8 instruction not found")
    methods = benchmark({"original": old, "tiled": new, "cached": hot},
                        repeats=repeats, copies=1, captures=1 if m > 1024 else 4)
    return dict(rows=m, tile=debug["tile"], group=debug["group"],
                **{key: v["median_us"] for key, v in methods.items()})


def run(args):
    import torch
    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.mem_get_info()[0] < 8*2**30:
        raise RuntimeError("SM120 and 8 GiB free required")
    torch.manual_seed(17)
    torch.set_num_threads(3)
    result = dict(repeats=args.repeats, matrices=0, elements=0, comparisons=0, timings_us=[])
    with ExitStack() as stack, torch.cuda.stream(torch.cuda.Stream()):
        by_shape = defaultdict(list)
        for name, w, s in layers(stack, args.model.resolve()):
            by_shape[(w.shape[0], w.shape[1]*8)].append((name, w, s))
        if not by_shape:
            raise ValueError("Missing packed W4 projections")
        for (n, k), items in sorted(by_shape.items()):
            data = []
            for name, w, s in items:
                packed, scale = w.cuda(), s.cuda()
                for tr in (False, True):
                    try:
                        _verify(packed, scale, tr)
                    except Exception as e:
                        raise RuntimeError(f"Failed to verify {name}, transpose={tr}") from e
                    result["comparisons"] += 1
                result["matrices"] += 1
                result["elements"] += n*k
                if len(data) < 8:
                    data.append((w, s))
                del packed, scale
            for tr in (False, True):
                timing = _time_pack(data, tr, args.repeats)
                gemm = [_time_projection(*data[0], tr, m, args.repeats) for m in args.rows]
                row = dict(n=n, k=k, transpose=tr, count=len(items), pack=timing, projections=gemm)
                result["timings_us"].append(row)
                print(json.dumps(row), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-gpu", action="store_true", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--rows", type=int, nargs="*", default=[129, 3780, 31581])
    args = p.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("Choose a new JSON file inside an existing directory")
    if not 1 <= args.repeats <= 100 or any(not 1 <= m <= 32768 for m in args.rows):
        p.error("Invalid measurement range")
    report = run(args)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print({k: v for k, v in report.items() if k != "timings_us"})


if __name__ == "__main__":
    main()
