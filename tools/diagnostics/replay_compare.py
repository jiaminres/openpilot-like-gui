"""Offline CPU comparison of pre-Adam gradients from matching --measure-replay runs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch


def group(name):
    if name.startswith("memory_encoder."):
        return "history_encoder"
    if name.startswith("memory_bridge."):
        return "history_bridge"
    if ".visual." in name:
        return "vision_lora"
    return "text_lora" if "lora_" in name else "other"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(folder):
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row["metrics"] for row in rows]


def summarize(folder):
    details = _load(folder / "measurement.json")
    run = _load(folder / "report.json")
    rows = _metrics(folder)
    if not rows or len(rows) != run["steps"] or len(details["captures"]) != 1:
        raise ValueError("Expected one complete measured update")
    last = rows[-1]
    mode = run.get("frozen_compute")
    measured = mode == "mxfp8" and run.get("measure_replay") is True
    if (not measured
            or not last["resident_optimizer_step_applied"]
            or sum(row["resident_optimizer_step_applied"] for row in rows) != 1
            or run["missing_gradient_roles"]):
        raise ValueError("Incomplete or non-offline gradient experiment")
    footprint = details["memory"]
    if not footprint["samples"] or footprint.get("sampling_error"):
        raise ValueError("Incomplete process, device or host sampling")
    capture = details["captures"][0]
    steps = [row["step_seconds"] for row in rows]
    wall = sum(steps) - capture["io_seconds"] - sum(run.get("gradient_check_seconds", ()))
    samples = sum(row.get("logical_batch_size", row["batch_size"]) for row in rows)
    work = last["frozen_projection_mac"]
    full = last.get("training_flops")
    counts = last["projection_counts"]
    tuning = details.get("fla_tuning")
    if (last.get("history_checkpoint_live_segments", 0) or last["cache_cpu_bytes_at_step_end"]
            or last.get("checkpoint_pinned_live_bytes", 0)):
        raise ValueError("History cache or checkpoint inputs still live after the update")
    if wall <= 0 or not samples or not work["total"]:
        raise ValueError("Missing time, batch, or projection metrics")
    return {
        "batch": run["micro_batch_size"], "accumulation": run["accumulation"],
        "input_key": details["input_key"], "seed": details["seed"],
        "initial_parameters_sha256": capture["before_sha256"],
        "fla_tuning_sha256": sha256(json.dumps(tuning, sort_keys=True).encode()).hexdigest() if tuning else None,
        "frozen_compute": mode, "mx_weight_cache": last.get("mx_weight_cache"),
        "checkpoint_policy": last.get("history_checkpoint_policy", "rebuild"),
        "resident_layers": last["max_resident_layers"], "pinned_frozen_gib": run["pinned_frozen_gib"],
        "history_limit": last["max_history_prefix_tokens"],
        "source_start": details["sample_start"], "padded_history": run["synthetic_history_tokens"],
        "max_history": max(r["history_prefix_tokens_max"] for r in rows),
        "samples": samples, "tokens": last["window_supervised_token_count"],
        "loss": last["window_loss"], "step_losses": run["losses"],
        "step_seconds": steps, "io_seconds": capture["io_seconds"], "seconds": wall,
        "seconds_per_sample": wall/samples,
        "vjp_seconds": last["profile"]["stage_seconds"]["streaming_cache.reverse_vjp"],
        "prefill_seconds": sum(m["profile"]["stage_seconds"].get("streaming_cache.prefill", 0) for m in rows),
        "cache_bank_final_bytes": last["cache_cpu_bytes_at_step_end"],
        "final_history_segments": last.get("history_checkpoint_live_segments"),
        "final_live_pinned_bytes": last.get("checkpoint_pinned_live_bytes"),
        "history_at_vjp": {name: last["cache_"+name+"_bytes_at_vjp"] for name in ("cpu_value","cpu_gradient")},
        "memory_gib": {k: v/2**30 for k, v in {
            "rss_peak": footprint["process_rss_max"], "private_peak": footprint["process_private_max"],
            "ram_free_min": footprint["physical_available_min"], "device_peak": footprint["device_used_max"],
            "device_free_min": footprint["device_free_min"], "device_start": footprint["device_used_start"],
            "process_gpu_peak": max(row["cuda_process_peak_used_bytes"] for row in rows),
            "active_peak": run["peak_allocated_bytes"], "reserved_peak": run["peak_reserved_bytes"],
            "checkpoint_peak": last["checkpoint_pinned_peak_bytes"],
            "checkpoint_reserved": last["checkpoint_pinned_reserved_bytes"],
            "checkpoint_pageable": last["checkpoint_pageable_transfer_bytes"]}.items()},
        "logical_mac": work, "training_flops": full,
        "mx_attention_calls": {k: v for k, v in counts.items() if k.startswith("mx_attention_")},
        "checkpoints": last.get("history_checkpoints"),
    }


def _arrays(folder, capture):
    path = folder / capture["filename"]
    if path.parent != folder or path.resolve().parent != folder.resolve():
        raise ValueError("Gradient path outside experiment")
    expected = 0
    dtype = None
    for spec in capture["tensors"].values():
        kind = {"torch.bfloat16": torch.bfloat16, "torch.float32": torch.float32}.get(spec["dtype"])
        if (kind is None or dtype not in (None, kind) or spec["offset"] != expected
                or not all(type(d) is int and d > 0 for d in spec["shape"])):
            raise ValueError("Unexpected gradient layout")
        dtype = kind
        expected += math.prod(spec["shape"]) * dtype.itemsize
    if not expected or expected != path.stat().st_size:
        raise ValueError("Missing or truncated gradient buffer")
    return torch.from_file(str(path), shared=False, size=expected//dtype.itemsize, dtype=dtype)


def compare(reference, variant):
    a, b = (_load(f / "measurement.json") for f in (reference, variant))
    if any(a[k] != b[k] for k in ("sample_start", "input_key", "seed")):
        raise ValueError("Different inputs or random seed")
    for left, right in zip(_metrics(reference), _metrics(variant), strict=True):
        if any(left[k] != right[k] for k in ("batch_size", "history_prefix_tokens_values",
                "logical_input_tokens_values", "supervised_token_count", "gradient_accumulation_steps")):
            raise ValueError("Different supervised rows")
    if len(a["captures"]) != 1 or len(b["captures"]) != 1:
        raise ValueError("Expected one update")
    a, b = a["captures"][0], b["captures"][0]
    if (a["before_sha256"] != b["before_sha256"]
            or {n:t["shape"] for n,t in a["tensors"].items()} != {n:t["shape"] for n,t in b["tensors"].items()}):
        raise ValueError("Different initialization or trainable parameter set")
    x, y = _arrays(reference, a), _arrays(variant, b)
    sums = defaultdict(lambda: [0., 0., 0., 0., 0, 0, 0, 0])
    for name, spec in a["tensors"].items():
        offset, n = spec["offset"]//x.element_size(), math.prod(spec["shape"])
        other = b["tensors"][name]["offset"]//y.element_size()
        u, v = x[offset:offset+n].double(), y[other:other+n].double()
        d = u - v
        # Products of two BF16 numbers are safe in float64, even for
        # subnormals. Exclude inactive LoRA rows and exact zeros from signs.
        product = u * v
        both = int(torch.count_nonzero(product))
        opposite = int(torch.count_nonzero(product < 0))
        values = [u.dot(u).item(), v.dot(v).item(), d.dot(d).item(), u.dot(v).item(),
                  n, 1, both, opposite]
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite gradients")
        for key in ("all", group(name)):
            sums[key] = [p+q for p, q in zip(sums[key], values, strict=True)]
    return {name: dict(reference_norm=math.sqrt(nx), norm=math.sqrt(ny),
                       relative_error=math.sqrt(nd/nx) if nx else None,
                       cosine=max(-1., min(1., xy/math.sqrt(nx*ny))) if nx and ny else None,
                       elements=num, tensors=nt, nonzero_in_both=both, opposite_sign=opposite,
                       opposite_sign_fraction=opposite/both if both else None)
            for name, (nx, ny, nd, xy, num, nt, both, opposite) in sums.items()}


def pair_conditions(a, b):
    """Matching scalar losses don't imply identical internal states or backward passes."""
    for key in ("batch", "accumulation", "resident_layers", "pinned_frozen_gib", "history_limit",
                "padded_history", "samples", "tokens", "max_history"):
        if a[key] != b[key]:
            raise ValueError(f"Different run conditions: {key}")
    ta, tb = a["fla_tuning_sha256"], b["fla_tuning_sha256"]
    return {"same_recorded_tuning": (ta == tb if ta and tb else None),
            "same_step_losses": a["step_losses"] == b["step_losses"],
            "seconds_change_pct": 100 * (b["seconds"] / a["seconds"] - 1),
            "vjp_change_pct": 100 * (b["vjp_seconds"] / a["vjp_seconds"] - 1),
            "projection_mac_change_pct": 100 * (b["logical_mac"]["total"] / a["logical_mac"]["total"] - 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.runs) < 2 or len({p.name for p in args.runs}) != len(args.runs):
        parser.error("Run labels must be distinct")
    torch.set_num_threads(2)
    results = {"runs": {p.name: summarize(p) for p in args.runs}, "gradients": {}, "conditions": {}}
    for i, a in enumerate(args.runs):
        for b in args.runs[i+1:]:
            key = f"{a.name}_to_{b.name}"
            results["conditions"][key] = pair_conditions(results["runs"][a.name], results["runs"][b.name])
            results["gradients"][key] = compare(a, b)
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
