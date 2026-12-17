"""Bounded offline 5090 study, read-only checkpoint, no client/wallet/network access."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time

from tools.diagnostics.w4_bench_common import benchmark, layers


def sizes(shapes):
    count, rows, inner, elements = 0, 0, 0, 0
    for (n, k), num in shapes.items():
        count += num
        rows += n * num
        inner += k * num
        elements += n * k * num
    return dict(
        matrix_count=count,
        rows=rows,
        elements=elements,
        bytes={
            "w4_and_group_scale": elements // 2 + elements // 64,
            "fp10_codes": elements,
            "fp10_scales": elements // 4,
            "alpha_beta": 4 * rows,
            "l2": 2 * rows,
            "inverse_alpha": 4 * rows,
            "seed": 32 * count,
            "E2": 32 * rows,
            "F1_F2": 64 * inner,
            "peel": 128 * rows,
            "primed": elements,
        },
    )


def _run(args):
    import torch
    from guipilot.quant.pearl_runtime import require_pearl

    require_pearl()
    import pearl_gemm as g
    from guipilot.quant.training_kernels import _unpack
    from tools.diagnostics.pearl_static_weight import build_tables, launch, outputs, validate_source

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("SM120 required")
    free = torch.cuda.mem_get_info()[0]
    if free < 6 * 2**30:
        raise RuntimeError("Insufficient free VRAM; other applications will not be stopped")
    start = time.perf_counter()
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(3)
    strategies = {
        "direct": None,
        "table": build_tables(device),
        "compact": build_tables(device, compact=True),
    }
    tables = {key: sum(x.nbytes for x in (t or ())) for key, t in strategies.items()}
    report = dict(
        device=torch.cuda.get_device_name(),
        initial_free=free,
        tables=tables,
        repetitions=args.repeats,
        results=[],
        verified=0,
        compared_weights=0,
    )
    shapes = Counter()
    with ExitStack() as stack:
        grouped = {}
        for stem, w, s in layers(stack, args.model):
            shape = (w.shape[0], w.shape[1] * 8)
            if shape[0] % 64 or shape[1] % 512:
                raise ValueError("Unsupported fixed matrix")
            shapes[shape] += 1
            grouped.setdefault(shape, []).append((stem, w, s))
        if not shapes:
            raise RuntimeError("No QDA W4 layers")
        report.update(sizes(shapes))

        for (n, k), entries in sorted(grouped.items()):
            raw = torch.empty((n, k), dtype=torch.bfloat16, device=device)
            data = []
            ref = outputs(entries[0][1].to(device))

            def official(w, s, dst, *, n=n, k=k, raw=raw):
                _unpack[((n + 31) // 32, k // 128)](w, s, raw, n, k, False)
                g.pre_quant(raw, *dst)

            # For tiny matrices make the input+output bank larger than L2.
            copies = min(len(entries), max(3, min(24, (192 * 2**20) // (n * k) + 1)))
            for i, (stem, weight, scales) in enumerate(entries):
                w, s = weight.to(device), scales.to(device)
                validate_source(w, s, compact=True)
                dst = outputs(w) if i < copies else data[0][2]
                official(w, s, ref)
                for strategy, table in strategies.items():
                    launch(w, s, dst, strategy, table)
                    if not torch.equal(ref[0], dst[0]) or not torch.equal(ref[1], dst[1]):
                        raise RuntimeError(
                            f"Reference mismatch: {strategy}, {stem}, "
                            f"code={int(torch.count_nonzero(ref[0] != dst[0]))}, "
                            f"scale={int(torch.count_nonzero(ref[1] != dst[1]))}"
                        )
                report["verified"] += 1
                report["compared_weights"] += n * k
                if i < copies:
                    data.append((w, s, dst))
                if report["verified"] % 40 == 0:
                    print("verified", report["verified"], flush=True)
            ops = {"official": lambda i, f=official, bank=data: f(*bank[i])}
            for mode, table in strategies.items():
                ops[mode] = lambda i, m=mode, t=table, bank=data: launch(*bank[i], m, t)
            times = benchmark(
                ops,
                repeats=args.repeats,
                copies=copies,
                captures=max(1, min(4, int(352 * 2**20 / (n * k * copies)))),
            )
            row = dict(n=n, k=k, count=len(entries), copies=copies, methods=times)
            print("us", n, k, {k: round(v["median_us"], 3) for k, v in times.items()}, flush=True)
            report["results"].append(row)
            del data, ref, raw, w, s, dst, ops, official
    report["weighted_ms"] = {
        m: sum(row["count"] * row["methods"][m]["median_us"] for row in report["results"]) / 1000
        for m in times
    }
    report["peak_allocated"] = torch.cuda.max_memory_allocated()
    report["elapsed_s"] = time.perf_counter() - start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=16, choices=range(4, 65))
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
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["weighted_ms"], report["peak_allocated"], flush=True)


if __name__ == "__main__":
    main()
