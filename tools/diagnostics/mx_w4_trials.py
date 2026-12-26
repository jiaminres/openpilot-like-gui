"""Isolated one-window tests of W4 training projections; never change production defaults."""

from __future__ import annotations

import argparse
from ast import literal_eval
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import weakref


@contextmanager
def replay_tuning(snapshot):
    """Replay local FLA choices in this probe only, without modifying disk caches."""
    from triton.runtime.autotuner import Autotuner
    from unittest.mock import patch

    tuning = json.loads(snapshot.read_text(encoding="utf8"))["fla_tuning"]
    if not tuning or any(not name.startswith("fla.") for name in tuning):
        raise ValueError("Missing FLA calibration")
    old_run = Autotuner.run
    saved = {}

    def run(tuner, *args, **kwargs):
        name = tuner.base_fn.__module__ + "." + tuner.base_fn.__name__
        if name in tuning and tuner not in saved:
            options = {str(c): c for c in tuner.configs}
            saved[tuner] = tuner.cache
            tuner.cache = {literal_eval(k): options[v] for k, v in tuning[name].items()}
        return old_run(tuner, *args, **kwargs)

    try:
        with patch.object(Autotuner, "run", run):
            yield
    finally:
        for tuner, cache in saved.items():
            tuner.cache = cache


@contextmanager
def experiment(variant):
    """Intercept only packed, aligned text projections. No persistent training switches."""
    from unittest.mock import patch

    import torch
    from guipilot.quant.training_kernels import mx_packed, mx_apply
    from guipilot.training import frozen_compute as fc
    from tools.diagnostics.mx_w4_kernels import weight_factors, project

    if variant not in ("reuse", "fused", "exact"):
        raise ValueError(variant)
    default = fc._FrozenProjection
    stats = dict(
        variant=variant,
        saved_live=0,
        saved_peak=0,
        saved_tensors=0,
        dx=0,
        nograd=0,
        replays=0,
        column_builds=0,
        row_builds=0,
        full_expansions=0,
    )

    def release(size):
        stats["saved_live"] -= size

    def count(base, m, n, k, transpose):
        for key in ("total", "mx", "text"):
            base.work_mac[key] += m * n * k
        base.counts["mx"] += 1
        base.counts["mx_dx" if transpose else "mx_forward"] += 1
        base.counts["trial_" + variant] += 1

    class Trial(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, s, base, name, keep):
            n, k = w.shape[0], w.shape[1] * 8
            x2 = x.reshape(-1, k)
            ctx.base, ctx.name = base, name
            count(base, x2.shape[0], n, k, False)
            if variant == "reuse":
                cached, owner = base.cache.get((name, False), w, s)
                b, sb = mx_packed(w, s, cached=cached)
                base.cache.put((name, False), owner, sb)
                stats["full_expansions"] += 1
                base.counts["mx_fused_w4"] += 1
                if keep:
                    ctx.save_for_backward(b, sb)
                    stats["saved_live"] += b.nbytes
                    stats["saved_peak"] = max(stats["saved_peak"], stats["saved_live"])
                    stats["saved_tensors"] += 1
                    weakref.finalize(b, release, b.nbytes)
                y = mx_apply(x2, b, sb)
            else:
                if keep:
                    ctx.save_for_backward(w, s)
                row = None
                if variant == "exact":
                    row, owner = base.cache.get((name, False), w, s)
                    if row is None:
                        row = weight_factors(w, s, transpose=False)
                        base.cache.put((name, False), owner, row)
                        stats["row_builds"] += 1
                y = project(variant, x2, w, s, factors=row)
            return y.reshape(*x.shape[:-1], n)

        @staticmethod
        def backward(ctx, dy):
            weight, factors = ctx.saved_tensors
            dy2 = dy.reshape(-1, dy.shape[-1])
            if variant == "reuse":
                dx = project("reuse", dy2, weight, None, factors=factors)
            else:
                key = (ctx.name, True)
                cached, owner = ctx.base.cache.get(key, weight, factors)
                if cached is None:
                    cached = weight_factors(weight, factors)
                    ctx.base.cache.put(key, owner, cached)
                    stats["column_builds"] += 1
                dx = project("packed", dy2, weight, factors, factors=cached)
            stats["dx"] += 1
            count(ctx.base, *dy2.shape, dx.shape[1], True)
            return dx.reshape(*dy.shape[:-1], dx.shape[-1]), None, None, None, None, None

    class Dispatch:
        @staticmethod
        def apply(x, w, s, base, vision, name):
            if (
                s is None
                or vision
                or not x.numel()
                or base.summary_decode
                or fc.geometry(x.shape[-1], w.shape[0], False) is None
            ):
                return default.apply(x, w, s, base, vision, name)
            keep = torch.is_grad_enabled() and x.requires_grad
            stats["replays" if keep else "nograd"] += 1
            return Trial.apply(x, w, s, base, name, keep)

    with patch.object(fc, "_FrozenProjection", Dispatch):
        yield stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--variant", required=True, choices=("reference", "reuse", "fused", "exact"))
    parser.add_argument("--fla-snapshot", type=Path)
    args, rest = parser.parse_known_args(argv)
    if "--allow-gpu" not in rest or "--output-dir" not in rest or "--measure-replay" not in rest:
        parser.error("Specify --allow-gpu --output-dir DIR --measure-replay")
    output = Path(rest[rest.index("--output-dir") + 1])
    from guipilot.config_defaults import training_runtime_environment

    os.environ.update(training_runtime_environment())
    from tools import smoke_renewal_gpu

    trial = experiment(args.variant) if args.variant != "reference" else nullcontext({"variant": "reference"})
    calibration = replay_tuning(args.fla_snapshot) if args.fla_snapshot else nullcontext()
    with calibration, trial as stats:
        result = smoke_renewal_gpu.main(rest)
    if args.fla_snapshot:
        actual = json.loads((output / "measurement.json").read_text(encoding="utf8"))["fla_tuning"]
        if actual != json.loads(args.fla_snapshot.read_text(encoding="utf8"))["fla_tuning"]:
            raise RuntimeError("FLA choices differ from calibration")
    print(json.dumps(stats), flush=True)
    with (output / "projection_trial.json").open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
    if args.variant != "reference" and (not stats["dx"] or stats["saved_live"]):
        raise RuntimeError("Unmeasured dX or retained FP8 tensors outlived the trial")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
