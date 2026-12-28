"""Offline timing of the actual execution prefill. No desktop capture or input.

Run as python -m tools.diagnostics.execution_prefill CHECKPOINT SESSION.
Use a short and a long contiguous part of the same recording; both arms
replay the same closed history, not the actions predicted by either arm.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
from time import perf_counter

from guipilot.config_defaults import runtime_cache_environment
from guipilot.mission.worker import check_training_owner


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("session", type=Path)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--history", type=int, nargs="+", default=[2048, 30000])
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--decode", type=int, default=2)
    p.add_argument("--exact", action="store_true", help="also compare unpadded prefill on the same static cache")
    args = p.parse_args()
    if not (args.samples >= 2 and args.warmup >= 1 and 0 <= args.decode <= 32 and args.offset >= 0):
        p.error("Expected >=2 samples, >=1 warmup, 0..32 decode tokens and nonnegative offset")
    return args


def make_history(runtime, cfg, task):
    from guipilot.mission.chat_history import ChatHistory
    from guipilot.mission.dialogue import Message
    h = ChatHistory(cfg, runtime)
    h.message(Message("user", task))
    return h


def sample_slice(turns, cfg, args, runtime, goal):
    """Materialize actual images once, including the unscored history."""
    from guipilot.capture.preprocess import rgb_to_yuv420_6ch
    from guipilot.data.session_training import history_entry_from_completed_turn, load_history_rgb
    from guipilot.mission.history import Turn
    from guipilot.subtask_text import subtask_prefix
    from guipilot.mission.timeline import Cut

    initial = turns[args.offset]
    history = make_history(runtime, cfg, initial.task_text)
    start = history.length
    events = []
    frames = []
    for t in turns[args.offset:]:
        if not t.executed_history_ids or (initial.task_id, initial.window_chain) != (t.task_id, t.window_chain):
            break
        entry = history_entry_from_completed_turn(cfg.tokenizer, t, include_visual_memory=history.visual,
                                                  action_representation=runtime.action_representation)
        if history.length + sum(len(v[0]) for v in events) + len(entry.ids) > cfg.max_history_prefix_tokens:
            break
        if history.length < goal:
            history._append(Turn(entry.ids, entry.frame_index, None))
            frames.append(t.current_frame_path)
        else:
            intent = subtask_prefix(t.assistant_intent_text, history=True)
            intent_ids = tuple(cfg.tokenizer.encode(intent, add_special_tokens=False)) if intent else ()
            events.append((entry.ids, t.current_frame_path, intent_ids, t.executed_history_ids,
                           Cut(prefix_ids=t.assistant_prefix_ids), t.action_token_ids))
            if len(events) == args.samples + args.warmup:
                break
    if len(events) < args.warmup + 2:
        raise ValueError(f"Not enough contiguous history at {args.offset} up to {goal}")

    def image(name):
        return load_history_rgb(initial.session_dir / name, height=runtime.model.config.vision.image_height * 2,
                                width=runtime.model.config.vision.image_width * 2)

    def history_frame(name):
        return rgb_to_yuv420_6ch(image(name)) if history.visual else None

    with ThreadPoolExecutor(max_workers=3) as pool:
        past = [Turn(source.ids, source.index, clip)
                for source, clip in zip(list(history.turns)[1:], pool.map(history_frame, frames), strict=True)]
        rows = [(keys, rgb, intent, executed, cut, targets)
                for (keys, _, intent, executed, cut, targets), rgb
                in zip(events, pool.map(image, [e[1] for e in events]), strict=True)]
    report("slice", requested=goal, start=start, history=history.length, history_frames=len(past),
           current=len(rows), warmup=args.warmup, pending=[len(row[4].prefix_ids) for row in rows])
    return past, rows


def run_arm(runtime, cfg, data, args, label):
    import torch
    import numpy as np
    from guipilot.mission.history import History
    from guipilot.mission.timeline import Cut
    from guipilot.actions.decoder import GuiActionLogitsRequest

    past, rows = data
    h = make_history(runtime, cfg, cfg.task_text)
    for turn in past:
        h._append(turn)
    h.sequence = len(past)
    times, outputs, hits, next_times = [], [], Counter(), []
    ctx = ThreadPoolExecutor(1) if label != "reference" else nullcontext()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with ctx as encoder:
        for i, (ids, frame, intent, executed, cut, targets) in enumerate(rows):
            start = perf_counter()
            h.observe(frame, i, Cut(), encoder=encoder)
            method = History.provider if label == "reference" else type(h).provider
            provider = method(h, runtime, frame, cut, local_qwen=runtime.model.qwen.model)
            first = provider(GuiActionLogitsRequest("window", (), ()))
            if not torch.isfinite(first).all().item():
                raise ValueError("Nonfinite logits")
            first.argmax().item()
            ready = perf_counter()
            snapshots = [first.clone()]
            for j in range(1, args.decode + 1):
                prefix = (targets + (357, 20) * args.decode)[:j]
                score = provider(GuiActionLogitsRequest("window", prefix, ()))
                if not torch.isfinite(score).all().item():
                    raise ValueError("Nonfinite decode")
                score.argmax().item()
                snapshots.append(score.clone())
            done = perf_counter()
            if i >= args.warmup:
                times.append((ready-start)*1000)
                next_times.append((done-ready)*1000)
                outputs.append(torch.stack(snapshots).cpu())
                if label != "reference":
                    hits[tuple(sorted(runtime.execution_prefill.last_sizes.items()))] += 1
            elif i == 0:
                report("cold", arm=label, ms=round((ready-start)*1000, 1), prefix=h.length)
            if i and not h.reused:
                raise AssertionError("Observation lost cached history")
            if h.cache.get_seq_length() != h.length:
                raise AssertionError("Unexecuted tokens committed")
            h.previous_intention_ids = intent
            h.seal(executed)
            if h.turns[-1].ids != ids:
                raise AssertionError("History projection differs from training")
            del provider
    report("hot", arm=label, n=len(times), history=h.length, buckets=str(hits),
           ms=np.round(times, 2).tolist(), p50_p95_ms=np.round(np.percentile(times, [50, 95]), 2).tolist(),
           extra_decode_ms=np.round(np.percentile(next_times, [50, 95]), 2).tolist(),
           peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
           reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 3))
    return torch.stack(outputs), times


def compare(expected, actual, pair="reference vs optimized"):
    import torch
    import numpy as np
    a, t0 = expected
    b, t1 = actual
    cosine = torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)
    equal = a.argmax(-1) == b.argmax(-1)
    report("comparison", pair=pair, samples=len(t0), same_first=int(equal[:, 0].sum()), same_total=int(equal.sum()),
           count=equal.numel(), worst_cos=round(cosine.min().item(), 8),
           max_error=(a.float()-b.float()).abs().max().item(),
           median_improvement_pct=round((1 - np.median(t1)/np.median(t0))*100, 2),
           first_differences=(~equal[:, 0]).nonzero().flatten().tolist())


def main():
    args = parse()
    check_training_owner(args.checkpoint)
    os.environ.update(runtime_cache_environment())
    import torch
    from guipilot.data.session_training import load_window_turns
    from guipilot.inference.cli import load_runtime_tokenizer, load_runtime_token_schema
    from guipilot.inference.runtime import GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import build_runtime_model
    from guipilot.inference.resident_prefill import prepare_execution_prefill
    from guipilot.models.backbone import ModelSpec

    schema = load_runtime_token_schema(args.checkpoint)
    tokenizer = load_runtime_tokenizer("gui-vla", args.checkpoint, token_schema=schema)
    turns = load_window_turns((args.session,), 500)[0]
    start = perf_counter()
    check_training_owner(args.checkpoint)
    handle = build_runtime_model("gui-vla", model_path=args.checkpoint, device="cuda",
                                 qwen_resident_chunk_layers=ModelSpec.from_model_path(args.checkpoint).num_layers)
    try:
        runtime = handle.model
        cfg = GuiAgentRuntimeConfig.from_text(
            tokenizer=tokenizer, system_prompt=turns[args.offset].system_prompt,
            task_text=turns[args.offset].task_text, device="cuda", token_schema=schema,
            action_representation=runtime.action_representation, training_mode=runtime.training_mode)
        torch.cuda.synchronize()
        report("load", model=args.checkpoint.name, gpu=torch.cuda.get_device_name(),
               seconds=round(perf_counter()-start, 2), allocated=round(torch.cuda.memory_allocated()/2**30, 3))
        with torch.inference_mode():
            for length in args.history:
                data = sample_slice(turns, cfg, args, runtime, length)
                baseline = run_arm(runtime, cfg, data, args, "reference")
                gc.collect()
                torch.cuda.empty_cache()
                start = perf_counter()
                if not prepare_execution_prefill(handle, tokenizer, schema):
                    raise RuntimeError("Graph path unavailable or insufficient free VRAM")
                report("warm", seconds=round(perf_counter()-start, 2),
                       allocated=round(torch.cuda.memory_allocated()/2**30, 3))
                result = run_arm(runtime, cfg, data, args, "optimized")
                compare(baseline, result)
                if args.exact:
                    engine = runtime.execution_prefill
                    engine.invalidate()
                    engine.graphs = {True: [], False: []}
                    exact = run_arm(runtime, cfg, data, args, "exact")
                    compare(baseline, exact, "reference vs exact")
                    compare(exact, result, "exact vs optimized")
                    del exact, engine
                runtime.execution_prefill = None
                del data, baseline, result
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        handle.close()


if __name__ == "__main__":
    main()
