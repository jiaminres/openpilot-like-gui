"""Compare W4A8 current-image latency starting at an identical cache boundary.

One resident model; a single history replay. These numbers isolate the hot
path only. Run the normal benchmark for end-to-end and token throughput.
"""

from __future__ import annotations

import json
import torch
from tools.diagnostics import qwen38_fp8_latency as base
from tools.diagnostics.qwen38_w4a8_fusion import fuse_shared_inputs


def compare(runner, args):
    runner.history()
    snapshot = runner.cache.snapshot()
    base.emit("compare_history_ready", **base.mem())
    results = {}

    def timed(name, eager):
        runner.cache.rewind(snapshot)
        base.sync()
        row = {}
        if eager:
            first, logits = base.Run.image(runner, row)
        else:
            first, logits = runner.image(row)
        if (
            runner.cache.length.item() != runner.total
            or runner.cache.cursor != runner.total
        ):
            raise RuntimeError("Prefill advanced the wrong number of positions")
        if name:
            torch.testing.assert_close(logits, reference, rtol=0, atol=0)
            results.setdefault(name, []).append(row)
        return first, logits

    def unpack(fast):
        for op in runner.model.modules():
            if hasattr(op, "fast_unpack"):
                op.fast_unpack = fast

    def alternate(arms):
        # Alternate order to reduce drift; switch unpack only on the eager path.
        for i in range(args.repeats):
            for label, fast, graph in arms[::-1] if i % 2 else arms:
                unpack(fast)
                timed(label, not graph)
            base.emit(
                "comparison",
                round=i + 1,
                **{
                    label: round(results[label][-1]["hot_ms"], 2)
                    for label, _, _ in arms
                },
            )

    def decode_check(seed, eager):
        runner.capture_decode(seed)
        try:
            first, _ = timed(None, eager)
            ids, seconds = runner.sequence(first, args.tokens)
            end = next((i + 1 for i,t in enumerate(ids) if t in (248044,248046)), len(ids))
            return {"ids":ids[:end], "fixed_tps":(args.tokens - 1)/seconds}
        finally:
            # Never replay a graph referencing packed rows after fusion.
            base.sync()
            runner.graph = None
            runner.next_id = None

    first, reference = timed(None, True)
    ref_ids, _ = runner.sequence(first, 6)
    before = decode_check(ref_ids[-1], True)
    unpack(True)
    timed(None, True)
    monitor = base.DeviceMonitor()
    alternate([("baseline", False, False), ("unpack", True, False)])
    unpack(False)
    fusion = fuse_shared_inputs(runner.model)
    torch.cuda.empty_cache()
    timed(None, True)
    unpack(True)
    first, ref_fused = timed(None, True)
    torch.testing.assert_close(ref_fused, reference, rtol=0, atol=0)
    ids, _ = runner.sequence(first, 6)
    if ids != ref_ids:
        raise RuntimeError("Fusion changed initial tokens")
    runner.details["shared_input_fusion"] = fusion
    runner.capture_prefill(snapshot, ref_fused, ids)
    alternate([("fusion", False, False), ("both", True, False), ("all", True, True)])
    unpack(True)
    after = decode_check(ids[-1], False)
    telemetry = monitor.finish()
    if before["ids"] != after["ids"]:
        raise RuntimeError(f"First response changed: {before['ids']} -> {after['ids']}")
    base.emit("response_check", tokens=len(before["ids"]), equal=True)
    metrics = {
        name: {key: base.summarize([row[key] for row in rows]) for key in rows[0]}
        for name, rows in results.items()
    }
    report = dict(
        sample=runner.sample["metadata"],
        backend=runner.details,
        metrics=metrics,
        gpu=torch.cuda.get_device_name(),
        nvml=telemetry,
        first_ids=ref_ids,
        decode_baseline=before,
        decode_all=after,
        logit_check="bit-identical all positions in first response distribution",
    )
    with args.output.open("x", encoding="utf8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    base.emit(
        "complete",
        output=str(args.output),
        medians={name: r["hot_ms"]["median"] for name, r in metrics.items()},
    )
