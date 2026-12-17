"""Paired W4A8 vs Pearl prefill sweep (offline local work, no wallet or pool).

Keeps the same 720 image rows and cached history. Extend the user text,
not the answer, to vary the actual rows seen by every language projection.
A separate opt-in permits measuring alongside an independent SRBMiner.
"""
from __future__ import annotations

import argparse
from copy import copy
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from tools.diagnostics import qwen38_pearl_prefill as hot


def add_rows(ids, types, prefix, rows, source):
    import torch
    n = ids.shape[1]
    extra = rows - (n - prefix)
    if ids.shape != types.shape or extra < 0 or not source or prefix <= 0:
        raise ValueError("Invalid extension")
    if not extra:
        return ids, types
    # Add ordinary text after the vision end marker, before the user turn
    # closes. Do not alter history, image rows, or the assistant prompt.
    split = int(types[0].nonzero()[-1].item()) + 2
    if not prefix < split < n or types[0, split-1:].any():
        raise ValueError("Expected one image inside the user message")
    text = ids.new_tensor(source).repeat(math.ceil(extra / len(source)))[:extra][None, :]
    return (torch.cat((ids[:, :split], text, ids[:, split:]), 1),
            torch.cat((types[:, :split], types.new_zeros(1, extra), types[:, split:]), 1))


def reshape_run(runner, rows, source):
    import torch
    run = copy(runner)
    sample = run.sample = dict(runner.sample)
    run.total = run.prefix + rows
    ids, kinds = add_rows(sample["input_ids"].cpu(), sample["mm_token_type_ids"].cpu(),
                          run.prefix, rows, source)
    pos, delta = run.model.model.get_rope_index(
        ids, mm_token_type_ids=kinds, image_grid_thw=sample["image_grid_thw"].cpu())
    run.pos = pos.contiguous().cuda()
    run.delta = int(delta.item())
    sample["input_ids"] = ids.cuda()
    sample["mm_token_type_ids"] = kinds
    idx = (kinds[0, run.prefix:] == 1).nonzero().flatten()
    if (not torch.equal(run.pos[..., :run.prefix], runner.pos[..., :runner.prefix])
            or not torch.equal(idx, runner.img_indices.cpu()) or run.total != ids.size(1)
            or run.total + 8 > run.cache.capacity):
        raise ValueError("History/image layout changed or cache too small")
    return run


def set_rows(ops, rows):
    from miner_base import protocol
    from tools.diagnostics.pearl_prefill_ops import launch_shape
    # Called between synchronized, disjoint graph lifetimes. Static B
    # commitments depend on N,K, not M. Only the A-side parameters change.
    for p in ops.projections:
        if p.vision:
            continue
        _, n, k = p.real
        p.real = rows, n, k
        p.shape = launch_shape(rows, n, k, vision=False)
        m = p.shape[0]
        if m * k > ops.signal.codes_payload.numel() or m * k // 8 > ops.signal.scales_payload.numel():
            raise RuntimeError("Hit snapshot too small")
        cfg = protocol.default_mining_config(k, 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
        p.params = cfg.p_a(m)
    ops.reset()


def summarize(pairs, field):
    a = [p["baseline"][field] for p in pairs]
    b = [p["vision_text_prl"][field] for p in pairs]
    if not a or any(not math.isfinite(x) or x <= 0 for x in a+b):
        raise ValueError("Invalid timing")
    med = statistics.median
    def p95(v):
        return sorted(v)[math.ceil(.95*len(v))-1]
    rel = [(y/x-1)*100 for x, y in zip(a, b, strict=True)]
    return dict(base=med(a), pearl=med(b), extra=med(b)-med(a), percent=100*(med(b)/med(a)-1),
                paired_percent=med(rel), paired_iqr=statistics.quantiles(rel, n=4, method="inclusive"),
                p95_base=p95(a), p95_pearl=p95(b), slower=sum(r>0 for r in rel))

def measure(runner, rows, source, ops, snapshot, ab, count, guard):
    base = ab.base
    set_rows(ops, rows)
    run = reshape_run(runner, rows, source)
    labels = ("baseline", "vision_text_prl")
    arms, expected = {}, {}
    for name in labels:
        arms[name] = hot.capture(ab, run, snapshot, ops, name)
        for _ in range(2):
            run.cache.rewind(snapshot)
            token, logits = arms[name].image({})
            expected[name] = token
    del logits
    # Also test a language projection's proof with this exact M. The
    # original joint capture already verified a vision projection.
    joint = arms[labels[1]]
    proof = verify_text(joint, ops, snapshot, expected[labels[1]])
    if not proof["verified"]:
        raise RuntimeError("No verified text proof")
    base.emit("sweep_warm", m=rows, audit=joint.audit["calls"], proof=proof, **base.mem())
    stats = []
    meter = base.DeviceMonitor()
    try:
        for i in range(count):
            order = labels if i%2 == 0 else labels[::-1]
            pair = dict(index=i, first=order[0])
            for label in order:
                guard()
                run.cache.rewind(snapshot)
                base.sync()
                sample = {}
                cap = meter.nv.nvmlDeviceGetEnforcedPowerLimit(meter.h)
                token, logits = arms[label].image(sample)
                if (token != expected[label] or run.cache.length.item() != run.total
                        or cap != meter.nv.nvmlDeviceGetEnforcedPowerLimit(meter.h)):
                    raise RuntimeError("Sample output, cache cursor or power cap changed")
                sample["limit_w"] = cap / 1000
                pair[label] = sample
            stats.append(pair)
            if i%4==3 or i==count-1:
                s = summarize(stats, "hot_ms")
                base.emit("progress", m=rows, pairs=i+1, ms=[round(s[k], 2) for k in ("base", "pearl")],
                          pct=round(s["percent"], 2))
    finally:
        telemetry = meter.finish()
    guard()
    summary = {key:summarize(stats, key) for key in ("hot_ms", "current_text_ms", "vision_ms")}
    summary["preprocessing"] = {name:statistics.median(p[name]["preprocess_ms"] for p in stats) for name in labels}
    ab.emit("result", m=rows, hot=summary["hot_ms"], text=summary["current_text_ms"])
    return dict(rows=rows, padded_m=ops.projections[0].shape[0], pairs=stats, summary=summary,
                monitor=telemetry, audit=joint.audit, text_proof=proof, first_token=expected,
                attention_layers=sum(rows in s.mx_kv.audit for s in run.cache.layers if hasattr(s,"mx_kv")),
                memory=base.mem())


def verify_text(arm, ops, snapshot, token):
    candidates = [i for i, p in enumerate(ops.projections) if not p.vision and i not in ops.excluded]
    for i in candidates[:16]:
        try:
            arm.expect_hit = True
            ops.test_target(i, easy=True)
            arm.cache.rewind(snapshot)
            seen, _ = arm.image({})
            if seen != token:
                raise RuntimeError("Target changed prediction")
            proof = ops.verify_latched({i})
            if proof:
                return proof
        finally:
            arm.expect_hit = False
            ops.test_target(i, easy=False)
            ops.reset()
    return {"verified": False}

def benchmark(runner, args, *, audit_cls, sizes, guard, ab, qa):
    import torch
    from transformers import AutoTokenizer
    from tools.diagnostics.qwen38_mx_attention import KV
    from tools.diagnostics.pearl_prefill_ops import PrefillOps

    if (runner.prefix, runner.total-runner.prefix) != (32759, 734) or (
            hashlib.sha256(runner.rgb.tobytes()).hexdigest() != hot.FRAME):
        raise ValueError("Wrong source")
    features = runner.live_history.encode()
    similarity = torch.nn.functional.cosine_similarity(
        runner.sample["history_embeddings"].float(), features.float()).mean().item()
    if not similarity > .99:
        raise ValueError("History feature mismatch")
    runner.sample["history_embeddings"] = features
    runner.live_history = None
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # Use actual ordinary Qwen text, not zero rows or copies of visual IDs.
    source = tokenizer.encode(Path("docs/prediction-windows.md").read_text(encoding="utf8"),
                              add_special_tokens=False)
    special = set(tokenizer.all_special_ids)
    source = [v for v in source if v not in special and v < 248044]
    capacity = math.ceil((runner.prefix + max(sizes) + 128)/256)*256
    runner.cache = ab.base.Cache(runner.text, capacity, kv_factory=lambda cap, dev: KV(cap, dev))
    gc.collect()
    torch.cuda.empty_cache()
    with qa.select_mma(audit_cls.ops, True):
        runner.history()
        snapshot = runner.cache.snapshot()
        if runner.cache.cursor != runner.prefix or runner.cache.length.item() != runner.prefix:
            raise RuntimeError("Wrong prefix")
        ab.emit("sweep_history", capacity=capacity, similarity=similarity, **ab.base.mem())
        items = hot.inventory(runner.model, qa.Folded, max(sizes), runner.sample["image_grid_thw"].prod().item())
        ops = PrefillOps(items)
        ab.emit("sweep_static", layers=len(items), **ab.base.mem())
        for index, m in enumerate(sizes):
            guard()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ab.emit("start_shape", m=m, **ab.base.mem())
            result = measure(runner, m, source, ops, snapshot, ab, args.repeats, guard)
            if result["attention_layers"] != 16:
                raise RuntimeError("Wrong attention coverage")
            result.update(prefix=runner.prefix, source_sha=hashlib.sha256(str(source).encode()).hexdigest(),
                          rgb_sha=hot.FRAME, history_cosine=similarity, model=ab.entry.MODEL_ID,
                          time=time.time(), sequence=index, cap=capacity, weights=runner.details,
                          note="Shared GPU with external miner; local synthetic PRL V4, no submission.")
            path = args.output.with_name(f"{args.output.stem}-m{m}.json")
            with path.open("x", encoding="utf8") as f:
                json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)
            ab.emit("saved", artifact=str(path))
            ab.base.sync()


def main():
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[734, 768, 1024, 2048, 4096, 8192])
    parser.add_argument("--shared-gpu", action="store_true", required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args, rest = parser.parse_known_args()
    if (len(set(args.sizes)) != len(args.sizes) or min(args.sizes)<734 or max(args.sizes)>16384
            or args.repeats < 4 or args.repeats%2):
        parser.error("Use distinct sizes 734..16384 and even pairs >=4")
    miners = [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith("srbminer")]
    if not miners:
        parser.error("Expected a pre-existing independent miner on the shared GPU")

    def guard():
        if not all(p.is_running() for p in miners):
            raise RuntimeError("Background changed: independent miner exited")

    os.environ.update(CUTE_DSL_ARCH="sm_120a", QUACK_CACHE_ENABLED="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from tools.diagnostics import qwen38_mx_ab as ab, qwen38_quack_ab as qa
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    if ab.torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("SM120 required")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if any(args.output.with_name(f"{args.output.stem}-m{m}.json").exists() for m in args.sizes):
        parser.error("Choose a fresh output prefix")
    trial = partial(benchmark, sizes=args.sizes, guard=guard, ab=ab, qa=qa)
    ab.entry.main(benchmark=partial(qa.compare, benchmark=trial),
                  argv=[*rest, "--repeats", str(args.repeats), "--output", str(args.output)])


if __name__ == "__main__":
    main()
