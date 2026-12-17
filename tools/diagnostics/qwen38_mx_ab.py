"""Single-process QDA Qwen3.8 27B W4A8, paired plain vs unit-scale MX MMA.

Run as python -m tools.diagnostics.qwen38_mx_ab using the flags of
qwen38_w4a8_latency. The history, weight bits, capture, sampling and split-K
order are identical. No game, remote calls, user settings or mining APIs.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import copy
import gc
import hashlib
import json
import math
import statistics
import time

from tools.diagnostics import qwen38_w4a8_latency as entry
from tools.diagnostics.qwen38_prefill_graph import GraphRun
from tools.diagnostics.qwen38_unit_mx import mx_dispatch, verify_kernel
from guipilot.inference import w4a8_ops as ops
from guipilot.inference.native_action import analyze_native_generated_tokens
import torch
import triton

base = entry.base
emit = base.emit
ARMS = ("plain", "unit_mx")
STOPS = (248044, 248046)


def stats(values):
    s = sorted(values)
    return {"median":statistics.median(s), "mean":statistics.mean(s),
            "p95":s[math.ceil(len(s)*.95)-1], "min":s[0], "max":s[-1]}


def order(repeats):
    for pair in range(repeats):
        yield from (ARMS if pair%2 == 0 else ARMS[::-1])


class Audit:
    """Audit the actual JIT specializations during eager warmup and graph capture."""
    def __init__(self, mx):
        self.mx = mx
        self.seen = {}
        self.records = {}
        self.calls = Counter()

    @contextmanager
    def enabled(self):
        original = ops._project

        def project(qx, xs, packed, scales, out, m, k, fast_unpack, debug):
            info = debug if debug is not None else {}
            with mx_dispatch(self.mx):
                original(qx, xs, packed, scales, out, m, k, fast_unpack, info)
            kernel = info["kernel"]
            if id(kernel) not in self.seen:
                record = verify_kernel(kernel, self.mx)
                self.records[record["cubin"]] = record
                self.seen[id(kernel)] = (kernel, record["cubin"])
            shape = f"{m}x{packed.shape[0]}x{k}"
            self.calls[shape] += 1
        ops._project = project
        try:
            yield
        finally:
            ops._project = original


class PairedRun(GraphRun):
    def decode_step(self):
        hidden = self.forward(self.embedding, self.decode_pos)
        self.decode_logits = self.output(hidden)
        return self.decode_logits.argmax()


def capture(runner, snapshot, name, audit_cls=Audit):
    # Share only weights, cache and inputs. Each replay graph owns its output tensors.
    arm = PairedRun.__new__(PairedRun)
    arm.__dict__.update(copy(runner.__dict__))
    arm.details = dict(runner.details)
    audit = audit_cls(name == ARMS[1])
    with audit.enabled():
        arm.cache.rewind(snapshot)
        first, ref = arm.image({})
        ref = ref.clone()
        ids, _ = arm.sequence(first, 6)
        emit("eager", arm=name, first=ids, **base.mem())
        arm.capture_prefill(snapshot, ref, ids)
        arm.capture_decode(ids[-1])
    if not any(s.startswith("1x") for s in audit.calls) or not any(
            s.startswith(f"{runner.total-runner.prefix}x") for s in audit.calls):
        raise AssertionError("Missing decode or image prefill")
    arm.audit = dict(kernels=list(audit.records.values()), calls=dict(audit.calls))
    emit("arm_compiled", arm=name, specializations=len(audit.records),
         max_spills=max((x.get("spills",-1) for x in audit.records.values()),default=-1), **base.mem())
    arm.kernel_owner = audit
    return arm


def trajectory(arm, snapshot, count, forced=None):
    arm.cache.rewind(snapshot)
    first, logits = arm.image({})
    rows = [logits.clone()]
    ids = [first]
    for i in range(count-1):
        ids.append(arm.decode(ids[-1] if forced is None else forced[i]))
        rows.append(arm.decode_logits.clone())
    if arm.cache.length.item() != arm.total+count-1:
        raise RuntimeError("KV cursor mismatch")
    values = torch.cat(rows, dim=0)
    if not torch.isfinite(values).all().item():
        raise RuntimeError("nonfinite score")
    return ids, values


def validate(arms, snapshot, count, tokenizer):
    results = {}
    for task, forced in (("greedy",None),("teacher",arms["plain"].targets)):
        n = count if forced is None else min(count, len(forced))
        a, la = trajectory(arms["plain"], snapshot, n, forced)
        b, lb = trajectory(arms["unit_mx"], snapshot, n, forced)
        diff = (la-lb).abs()
        result = dict(matches=sum(x==y for x,y in zip(a,b)), positions=n,
                      equal_scores=torch.equal(la,lb), max_abs=diff.max().item(),
                      mismatched_scores=int(torch.count_nonzero(diff).item()),
                      total_scores=la.numel(), reference_ids=a, mx_ids=b)
        if not result["equal_scores"] or a != b:
            raise RuntimeError(f"{task} mismatch: {result}")
        if forced is None:
            stop = next((i+1 for i,t in enumerate(a) if t in STOPS), None)
            result.update(stop=stop, text=tokenizer.decode(a[:stop]),
                          valid=analyze_native_generated_tokens(a[:stop],tokenizer)["strict_parse_ok"])
        emit("compare", task=task, positions=n, max_abs=result["max_abs"], matches=result["matches"])
        results[task] = result
        del la, lb, diff
    return results


def bench_one(arm, snapshot, target):
    arm.cache.rewind(snapshot)
    base.sync()
    # Use the same hot prefill in both arms. Arrival 2+ includes housekeeping
    # after the first readback; decode rate is timed separately from that work.
    row = {}
    t0 = base.clock()
    first, _ = arm.image(row)
    times = [row["hot_ms"]]
    ids = [first]
    d0 = base.clock()
    for _ in range(1,len(target)):
        ids.append(arm.decode(ids[-1]))
        times.append((base.clock()-t0)*1000)
    elapsed = (base.clock()-d0)*1000
    if ids != target or arm.cache.length.item() != arm.total+len(ids)-1:
        raise RuntimeError("graph replay did not reproduce the validated trajectory")
    stop = next((i for i,v in enumerate(ids) if v in STOPS), None)
    row.update(arrivals_ms=times, decode_ms=elapsed, ms_token=elapsed/(len(ids)-1),
               tps=(len(ids)-1)*1000/elapsed, eos_ms=times[stop] if stop is not None else None,
               arrived_250=sum(t <= 250 for t in times), arrived_320=sum(t <= 320 for t in times))
    return row


def summarize(rows):
    fields = ("hot_ms","current_text_ms","preprocess_ms","vision_ms","ms_token","tps","eos_ms")
    result = {k:stats([r[k] for r in rows]) for k in fields if all(r[k] is not None for r in rows)}
    result["arrival"] = [stats(list(vals)) for vals in zip(*(r["arrivals_ms"] for r in rows))]
    return result


def compare(runner, args, audit_cls=Audit):
    from transformers import AutoTokenizer
    if torch.cuda.get_device_capability() != (12,0):
        raise ValueError("SM120 only")
    sample = runner.sample
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    history_ref = sample["history_embeddings"]
    start = base.sync()
    runner.history()
    duration = base.sync()-start
    sim = torch.nn.functional.cosine_similarity(history_ref.float(), sample["history_embeddings"].float())
    if not sim.mean().item() > .99:
        raise RuntimeError("live history embedding validation failed")
    emit("shared_history", seconds=duration, cosine=sim.mean().item(), **base.mem())
    snapshot = runner.cache.snapshot()
    arms = {name:capture(runner, snapshot, name, audit_cls) for name in ARMS}
    if arms["plain"].audit["calls"] != arms["unit_mx"].audit["calls"]:
        raise RuntimeError("Different projection workload")
    verification = validate(arms, snapshot, args.tokens, tokenizer)
    target = verification["greedy"]["reference_ids"]
    gc.collect()
    torch.cuda.empty_cache()
    for name in ARMS:
        bench_one(arms[name], snapshot, target)
    torch.cuda.reset_peak_memory_stats()
    rows = {name:[] for name in arms}
    meter = base.DeviceMonitor()
    try:
        for i,name in enumerate(order(args.repeats)):
            row = bench_one(arms[name], snapshot, target)
            row["order"] = i
            rows[name].append(row)
            emit("sample", arm=name, i=i, ttft=round(row["hot_ms"],2), ms_token=round(row["ms_token"],3))
    finally:
        telemetry = meter.finish()
    result = dict(model=entry.MODEL_ID, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, parameters=runner.details, source=sample["metadata"],
                  prefix=runner.prefix, additional=runner.total-runner.prefix, token_count=args.tokens,
                  rgb_sha256=hashlib.sha256(runner.rgb.tobytes()).hexdigest(),
                  baseline_history_s_including_warmup=duration, timestamp=time.time(),
                  cached_input_shared=True, audit={k:v.audit for k,v in arms.items()},
                  verification=verification, rows=rows, monitor=telemetry,
                  summary={k:summarize(v) for k,v in rows.items()}, memory=base.mem())
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    emit("done", artifact=str(args.output), **base.mem())


if __name__ == "__main__":
    entry.main(benchmark=compare)
