"""Fixed-layer diagnostic for the M sweep; no model edits or external PRL I/O.

Project real QDA weights (one per text geometry) with nested, seeded synthetic
inputs in three paths: Quack, Pearl including B' construction, and Pearl with
B' retained. Never estimate a model latency by summing these timings.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import statistics


MATRICES = {
    "linear_qkvz": ("0.linear_attn.in_proj_qkv", "0.linear_attn.in_proj_z"),
    "full_qkv": ("3.self_attn.q_proj", "3.self_attn.k_proj", "3.self_attn.v_proj"),
    "out": ("3.self_attn.o_proj",),
    "gate_up": ("0.mlp.gate_proj", "0.mlp.up_proj"),
    "down": ("0.mlp.down_proj",),
}
PATHS = ("quack", "rebuild", "resident")


def build(model, max_m, qa, torch):
    from tools.diagnostics.w4_bench_common import layers
    from tools.diagnostics.pearl_prefill_ops import PrefillOps
    root = "model.language_model.layers."
    parts = {root+t for names in MATRICES.values() for t in names}
    # Same QDA offset binary -> sign magnitude conversion as QuackAudit.
    def encode(n):
        return 8 + min(7, 8-n) if n < 8 else n-8
    lut = torch.tensor([encode(i%16) + 16*encode(i//16) for i in range(256)],
                       device="cuda", dtype=torch.uint8)
    ops = qa.load_ops()
    changed = torch.zeros((), device="cuda", dtype=torch.int64)
    projections = []
    with ExitStack() as stack:
        tensors = {name.removeprefix(root):(w, s) for name, w, s in layers(stack, model) if name in parts}
        for label, names in MATRICES.items():
            w = torch.cat([tensors[name][0] for name in names]).cuda()
            s = torch.cat([tensors[name][1] for name in names]).cuda()
            original = qa.ab.entry.PackedLinear(w, s, (w.size(0), w.size(1)*8))
            folded = qa.Folded(original, lut, ops, changed)
            projections.append((label, folded, max_m, False))
            del original, w, s
    prepared = PrefillOps(projections)
    if prepared.excluded:
        raise ValueError(f"Static guard rejected matrices: {prepared.excluded}")
    prepared.enabled = set(range(len(projections)))
    return prepared, ops[0]


def capture(prepared, xs, torch):
    graphs = {}
    outputs = {}
    resident = [p.prepared(prepared.slot).clone() for p in prepared.projections]
    for mode in PATHS:
        for p, cached in zip(prepared.projections, resident, strict=True):
            p.prime = cached if mode == "resident" else None
        def work():
            prepared.reset()
            result = []
            for i, p in enumerate(prepared.projections):
                x = xs[p.real[2]][:p.real[0]]
                result.append(p.op(x) if mode == "quack" else prepared.apply(i, x, p.op))
            return result
        work()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs[mode] = work()
        graph.replay()
        torch.cuda.synchronize()
        if prepared.errors() or prepared.signal.record[0].item():
            raise RuntimeError("Invalid activation or unexpected hit in synthetic benchmark")
        if not all(torch.isfinite(t).all().item() for t in outputs[mode]):
            raise RuntimeError("Nonfinite projection")
        graphs[mode] = graph
    for p in prepared.projections:
        p.prime = None
    for a, b in zip(outputs["rebuild"], outputs["resident"], strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("B' paths disagree")
    # Keep operands and output pools live throughout replay.
    return graphs, outputs, resident


def bench(prepared, xs, m, count, copies, guard, torch):
    from tools.diagnostics.qwen38_pearl_rows import set_rows
    set_rows(prepared, m)
    graphs, outputs, resident = capture(prepared, xs, torch)
    orders = list(itertools.permutations(PATHS))
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    rows = []
    for idx in range(count+2):
        guard()
        order = orders[idx % 6]
        marks[0].record()
        for j, mode in enumerate(order):
            for _ in range(copies):
                graphs[mode].replay()
            marks[j+1].record()
        marks[-1].synchronize()
        if idx >= 2:
            rows.append({mode:marks[j].elapsed_time(marks[j+1])/copies for j, mode in enumerate(order)})
    guard()
    stats = {p:statistics.median(r[p] for r in rows) for p in PATHS}
    stats["rebuild_extra_pct"] = 100*(stats["rebuild"]/stats["quack"]-1)
    stats["resident_extra_pct"] = 100*(stats["resident"]/stats["quack"]-1)
    stats["b_delta_ms"] = stats["rebuild"]-stats["resident"]
    return dict(m=m, copies=copies, paths_equal=True, summary=stats, rows=rows)


def main():
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared-gpu", action="store_true", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[734, 768, 1024, 2048, 4096, 8192])
    parser.add_argument("--repeats", type=int, default=24)
    a = parser.parse_args()
    if (min(a.sizes) < 4 or max(a.sizes)>16384 or len(set(a.sizes)) != len(a.sizes)
            or a.repeats<6 or a.repeats%6 or a.output.exists()):
        parser.error("Use 4..16384 distinct M, multiples of six trials, and a new output")
    os.environ.update(CUTE_DSL_ARCH="sm_120a", QUACK_CACHE_ENABLED="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from tools.diagnostics import qwen38_quack_ab as qa
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    import torch
    import pynvml as nv
    from importlib.metadata import version
    if torch.cuda.get_device_capability() != (12, 0) or version("quack-kernels") != "0.6.5":
        raise RuntimeError("Expected SM120 and pinned Quack")
    torch.set_num_threads(4)
    miners = [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith("srbminer")]
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    cap = nv.nvmlDeviceGetEnforcedPowerLimit(h)

    def guard():
        if not miners or not all(p.is_running() for p in miners):
            raise RuntimeError("Requires existing independent miner")
        if nv.nvmlDeviceGetEnforcedPowerLimit(h) != cap:
            raise RuntimeError("Changed power limit")

    guard()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        ops, w4 = build(a.model.resolve(), max(a.sizes), qa, torch)
        sizes = sorted({p.real[2] for p in ops.projections})
        rng = torch.Generator(device="cuda").manual_seed(14817)
        xs = {k:torch.randn((max(a.sizes), k), dtype=torch.bfloat16, device="cuda", generator=rng)
              for k in sizes}
        report = dict(schema="fixed-five-v1", limit_w=cap/1000, matrices=MATRICES,
                      nk={p.name:p.real[1:] for p in ops.projections}, results=[])
        with qa.select_mma(w4, True):
            for m in a.sizes:
                row = bench(ops, xs, m, a.repeats, max(1, 4096//m), guard, torch)
                report["results"].append(row)
                print(m, row["summary"], flush=True)
        report["memory"] = qa.ab.base.mem()
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=1, allow_nan=False)
    nv.nvmlShutdown()


if __name__ == "__main__":
    main()
