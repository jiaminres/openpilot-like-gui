"""Real, local W4 rows: FP32 reference and interleaved, hot-scale GPU timings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

from tools.diagnostics.w4_bench_common import benchmark, layers


def distance(value, reference):
    import torch

    x, y = value.double().flatten(), reference.double().flatten()
    return {
        "rel": float(torch.linalg.vector_norm(x - y) / torch.linalg.vector_norm(y)),
        "cos": float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
        "identical": torch.equal(value, reference),
    }


def accuracy(w, s, b, sb, st, m=64):
    import torch
    from guipilot.quant.training_kernels import mx_apply, mx_packed
    from tools.diagnostics.mx_w4_kernels import project

    n, k = b.shape
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    # Independent nibble extraction, original group scales, no re-quantization.
    # Keep FP32 throughout the reference GEMMs (TF32 disabled by run()).
    ref = torch.empty((n, k), device="cuda", dtype=torch.float32)
    for r in range(0, n, 256):
        part = w[r : r + 256].view(torch.uint8)
        nib = torch.stack((part & 15, part >> 4), dim=-1).reshape(-1, k // 128, 128)
        ref[r : r + 256].copy_(((nib.float() - 8) * s[r : r + 256, :, None].float()).flatten(1))
    yref = x.float() @ ref.T
    dxref = dy.float() @ ref
    del ref
    y = mx_apply(x, b, sb)
    dx = mx_apply(dy, *mx_packed(w, s, True, cached=st))
    fused = project("fused", x, w, s)
    if not torch.equal(project("exact", x, w, s, factors=sb), y):
        raise RuntimeError("The rounding-preserving control changed the baseline Y")
    reuse = project("reuse", dy, b, None, factors=sb)
    packed = project("packed", dy, w, s, factors=st)
    if not torch.equal(packed, dx):
        raise RuntimeError("The fused transpose changed the baseline dX")
    return dict(
        y_base_fp32=distance(y, yref),
        y_fused_fp32=distance(fused, yref),
        y_fused_base=distance(fused, y),
        dx_base_fp32=distance(dx, dxref),
        dx_reuse_fp32=distance(reuse, dxref),
        dx_reuse_base=distance(reuse, dx),
        dx_packed_base=distance(packed, dx),
    )


def timings(bank, m, repeats):
    import torch
    from guipilot.quant.training_kernels import mx_apply, mx_packed
    from tools.diagnostics.mx_w4_kernels import project

    n, k = bank[0][2].shape
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

    def base(i, tr):
        w, s, b, sb, st = bank[i]
        return mx_apply(dy if tr else x, *mx_packed(w, s, tr, cached=st if tr else sb))

    def alt(i, mode):
        w, s, b, sb, st = bank[i]
        if mode == "reuse":
            return project(mode, dy, b, None, factors=sb)
        if mode == "packed":
            return project(mode, dy, w, s, factors=st)
        if mode == "exact":
            return project(mode, x, w, s, factors=sb)
        return project(mode, x, w, s)

    # Separate hot forward, freshly generated transpose and retained
    # non-transposed dX. No W expansion is omitted from the baseline.
    methods = dict(
        base_y=lambda i: base(i, False),
        fused_y=lambda i: alt(i, "fused"),
        exact_y=lambda i: alt(i, "exact"),
        base_dx=lambda i: base(i, True),
        reuse_dx=lambda i: alt(i, "reuse"),
        fused_dx=lambda i: alt(i, "packed"),
    )
    return benchmark(methods, repeats=repeats, copies=len(bank), captures=3 if m < 1500 else 1)


def run(args):
    import torch
    from tools.diagnostics.mx_w4_kernels import weight_factors
    from guipilot.quant.training_kernels import mx_packed

    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.mem_get_info()[0] < 24 * 2**30:
        raise RuntimeError("SM120 with 24 GiB free required")
    torch.cuda.set_per_process_memory_fraction(0.73)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(3)
    result = dict(seed=17, rows=args.rows, repeats=args.repeats, device=torch.cuda.get_device_name(), shapes=[])
    with ExitStack() as stack, torch.cuda.stream(torch.cuda.Stream()):
        shapes = defaultdict(list)
        for name, w, s in layers(stack, args.model.resolve()):
            shapes[w.shape[0], w.shape[1] * 8].append((name, w, s))
        if not shapes:
            raise ValueError("No packed weights")
        for (n, k), items in sorted(shapes.items()):
            count = len(items)
            names, bank, checks = [], [], []
            for i in (0, count // 2, count - 1):
                name, wp, sp = items[i]
                w, s = wp.cuda(), sp.cuda()
                b, sb = mx_packed(w, s)
                st = weight_factors(w, s)
                names.append(name)
                bank.append((w, s, b, sb, st))
                checks.append(accuracy(w, s, b, sb, st))
            data = {}
            for m in args.rows:
                data[m] = timings(bank if m <= 2048 else bank[:1], m, args.repeats)
                print(n, k, m, {j: round(v["median_us"], 1) for j, v in data[m].items()}, flush=True)
            result["shapes"].append(dict(n=n, k=k, count=count, names=names, errors=checks, timings=data))
            del bank, w, s, b, sb, st
            torch.cuda.empty_cache()
    result["peak_bytes"] = torch.cuda.max_memory_allocated()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-gpu", action="store_true", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--rows", type=int, nargs="+", default=[129, 1080, 4838, 8504, 26866])
    args = p.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("Choose a new JSON file in an existing directory")
    if not 3 <= args.repeats <= 40 or any(not 1 <= m <= 40000 for m in args.rows):
        p.error("Invalid measurement range")
    from guipilot.config_defaults import training_runtime_environment
    import os

    os.environ.update(training_runtime_environment())
    report = run(args)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
