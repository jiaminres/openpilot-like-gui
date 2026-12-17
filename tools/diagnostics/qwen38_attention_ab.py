"""Offline full-attention A/B; independent histories, same Quack MX projections."""
from __future__ import annotations

from copy import copy
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import os
import time

from tools.diagnostics import qwen38_quack_ab as qa
from tools.diagnostics import qwen38_mx_ab as ab
from tools.diagnostics.qwen38_mx_attention import Config, KV
from guipilot.inference.native_action import analyze_native_generated_tokens
import torch

base, emit = ab.base, ab.emit
ARMS = ("flash_bf16","mx_qk_pv")


def score_pair(logits, target):
    a,b = [logits[key] for key in ARMS]
    diff = b-a
    truth = torch.tensor(target,device=a.device)
    out = dict(tokens=len(target), same_top1=int((a.argmax(-1)==b.argmax(-1)).sum().item()),
               max_abs=float(diff.abs().max()), rel_l2=float(diff.norm()/a.norm()),
               min_cosine=float(torch.nn.functional.cosine_similarity(a,b).min()))
    for key in ARMS:
        lprobs = logits[key].log_softmax(-1)
        answer = lprobs.gather(1,truth[:,None])[:,0]
        out[key] = dict(top1=int((lprobs.argmax(-1)==truth).sum()),
                        mean_probability=float(answer.exp().mean()), ce=float(-answer.mean()),
                        top_ids=lprobs.argmax(-1).tolist(), probabilities=answer.exp().tolist())
    return out


def compare(runner, args, audit_cls):
    from transformers import AutoTokenizer
    if torch.cuda.get_device_capability() != (12,0):
        raise ValueError("SM120 required")
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    sample = runner.sample
    features = runner.live_history.encode()
    cosine = torch.nn.functional.cosine_similarity(sample["history_embeddings"].float(),features.float())
    if not cosine.mean().item()>.99:
        raise ValueError("Wrong historical input")
    sample["history_embeddings"]=features
    runner.live_history = None
    cfg = Config()
    arms, snapshots, audit, cache_bytes = {}, {}, {}, {}
    for name in ARMS:
        run = copy(runner)
        if name != ARMS[0]:
            run.cache = base.Cache(run.text, runner.cache.capacity,
                                   kv_factory=lambda cap,dev: KV(cap,dev,config=cfg))
        cache_bytes[name] = sum(s.mx_kv.nbytes() if hasattr(s,"mx_kv") else s.k.nbytes+s.v.nbytes
                                for s in run.cache.layers if hasattr(s,"k") or hasattr(s,"mx_kv"))
        # Model is shared, histories and the recorded graphs are not. No task
        # tokens from the target go into the prefix.
        emit("rebuilding", arm=name, kv_mib=cache_bytes[name]/2**20, **base.mem())
        t0=base.sync()
        run.history()
        snapshot = snapshots[name] = run.cache.snapshot()
        emit("history", arm=name, seconds_incl_compile=base.sync()-t0, **base.mem())
        if run.cache.cursor != run.prefix or int(run.cache.length.item()) != run.prefix:
            raise ValueError("Prefix length mismatch")
        arm = arms[name] = ab.capture(run, snapshot, "unit_mx", audit_cls)
        audit[name] = arm.audit
        torch.cuda.empty_cache()
    if audit[ARMS[0]]["calls"] != audit[ARMS[1]]["calls"]:
        raise ValueError("Projection workloads differ")
    attention = [s.mx_kv.audit for s in run.cache.layers if hasattr(s,"mx_kv")]
    if len(attention)!=16 or any(not {1,runner.total-runner.prefix,runner.chunk}.issubset(r) for r in attention):
        raise ValueError("Insufficient MXFP8 coverage")
    # Fixed teacher prefix to compare exactly the same input at every position.
    lengths = runner.targets
    verification = {}
    scores, references = {}, {}
    for key in ARMS:
        ids, values = ab.trajectory(arms[key], snapshots[key], args.tokens)
        stop = next((i+1 for i,v in enumerate(ids) if v in ab.STOPS),None)
        output = ids[:stop]
        row = dict(stop=stop, text=tokenizer.decode(output,skip_special_tokens=False),
                   valid=analyze_native_generated_tokens(output,tokenizer)["strict_parse_ok"])
        emit("response",arm=key,**row)
        verification[key] = dict(ids=ids, **row)
        references[key] = ids
        del values
        _, scores[key] = ab.trajectory(arms[key],snapshots[key],len(lengths),lengths)
    agreement = score_pair(scores, lengths)
    del scores
    emit("fixed_prefix", n=len(lengths), same_top1=agreement["same_top1"],
         relative_l2=agreement["rel_l2"], ce=[agreement[k]["ce"] for k in ARMS])
    gc.collect()
    torch.cuda.empty_cache()
    for key in ARMS:
        ab.bench_one(arms[key], snapshots[key], references[key])
    torch.cuda.reset_peak_memory_stats()
    meter=base.DeviceMonitor()
    rows={k:[] for k in ARMS}
    try:
        for i, label in enumerate(ab.order(args.repeats)):
            key=ARMS[ab.ARMS.index(label)]
            row=ab.bench_one(arms[key], snapshots[key], references[key])
            row["order"]=i
            rows[key].append(row)
            emit("timed",arm=key,order=i,ttft=round(row["hot_ms"],2),ms_token=round(row["ms_token"],3))
    finally:
        telemetry=meter.finish()
    result = dict(model=ab.entry.MODEL_ID,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                  triton=ab.triton.__version__,parameters=runner.details,source=sample["metadata"],
                  prefix=runner.prefix,additional=runner.total-runner.prefix,token_count=args.tokens,
                  rgb_sha256=hashlib.sha256(runner.rgb.tobytes()).hexdigest(),timestamp=time.time(),
                  configs=asdict(cfg),precisions="MX E4M3 QK/PV, FP32 scores/softmax, BF16 output",
                  cache_bytes=cache_bytes,audit=audit,attention=attention,
                  verification=verification,truth_tokens=lengths,agreement=agreement,rows=rows,monitor=telemetry,
                  summary={k:ab.summarize(v) for k,v in rows.items()},memory=base.mem())
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    emit("done",artifact=str(args.output), **base.mem())


def main():
    if os.environ.get("CUTE_DSL_KEEP")!="ptx,cubin" or not os.environ.get("CUTE_DSL_DUMP_DIR"):
        raise ValueError("Set CUTE_DSL_KEEP=ptx,cubin and CUTE_DSL_DUMP_DIR")
    Path(os.environ["CUTE_DSL_DUMP_DIR"]).mkdir(parents=True, exist_ok=True)
    ab.entry.main(benchmark=lambda runner,args:qa.compare(runner,args,benchmark=compare))


if __name__=="__main__":
    main()
