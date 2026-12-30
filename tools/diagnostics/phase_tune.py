"""Bounded offline calibration. Called via smoke_renewal_gpu under its lock and capacity guards.

Never update model state or save raw tensors. Use one runtime per comparison
to keep the weights, preceding history, allocator and autotuner identical.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import json
import os
from statistics import median
from time import perf_counter

import torch


@contextmanager
def _setting(name, value):
    old = os.environ.get(name)
    os.environ[name] = str(value)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def _record(folder, row):
    line = json.dumps(row, allow_nan=False)
    with (folder / "calibration.jsonl").open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    print(line, flush=True)


def _rotate(options, repeat):
    """Alternate traversal direction and move the first case across repetitions."""
    n = len(options)
    start = (repeat // 2) % n
    direction = -1 if repeat % 2 else 1
    return [options[(start + j * direction) % n] for j in range(n)]


def _check(guard):
    if guard:
        raise MemoryError("Calibration stopped: " + guard[0])


def _reset(runtime, cursor, cycler):
    runtime.resident_optimizer.zero_grad(set_to_none=True)
    runtime.backbone_resident_manager.reset_execution_state()
    runtime.streaming_cache.begin_window(0)
    cycler.seek_sample_cursor(cursor)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _history(runtime, cycler, folder, guard):
    """Benchmark exactly this trainer's pixels -> encoder -> bridge -> backward -> FP32."""
    from guipilot.data.session_training import build_history_batch_tensors
    from guipilot.training.autograd_memory import training_backward_context

    ws = runtime.streaming_cache.workspace
    sample = cycler.samples[cycler.sample_cursor]
    count = min(sample.history_frame_count, 128)
    if count < 64:
        raise ValueError("select at least 64 real history frames")
    clips, indices = build_history_batch_tensors(
        [sample], loaded_history_start=sample.history_frame_count - count
    )
    width = ws.head.weight.shape[1]
    generator = torch.Generator(device="cpu").manual_seed(1730)
    dy = torch.randn(1, count, width, dtype=torch.bfloat16, generator=generator).to(ws.device)
    dy *= 1e-3
    durations = defaultdict(list)
    original = ws.history_chunk
    old_policy = ws.adaptive_history
    ws.adaptive_history = False
    reference = None
    try:
        for repeat in range(-1, 4):
            for chunk in _rotate([4, 5, 6, 7, 8], max(0, repeat)):
                _check(guard)
                ws.history_chunk = chunk
                runtime.resident_optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                with training_backward_context(ws.device):
                    result = ws.encode(clips, indices)
                    torch.autograd.backward(result, dy)
                ws.queue.drain()
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                peak = torch.cuda.max_memory_allocated()
                if not bool(result.isfinite().all()):
                    raise FloatingPointError("nonfinite history vector")
                if reference is None:
                    reference = result.detach().float()
                delta = float((result.detach().float() - reference).norm() / reference.norm())
                if repeat >= 0:
                    durations[chunk].append(elapsed)
                _record(
                    folder,
                    dict(
                        kind="history",
                        repeat=repeat,
                        chunk=chunk,
                        frames=count,
                        elapsed=elapsed,
                        peak=peak,
                        relative_vector_error=delta,
                        pictures_per_second=count / elapsed,
                    ),
                )
                del result
    finally:
        ws.history_chunk = original
        ws.adaptive_history = old_policy
    return {str(k): median(times) for k, times in durations.items()}


def _quiet_plan(cycler, gap, head_rows):
    """Omit supervision only, retaining the original linked history and raw IDs."""
    from guipilot.data.session_training import LazySessionTrainingInputPlan, SessionTrainingBatchCycler

    source = cycler.samples
    choices = source.decisions
    if cycler.sample_cursor or not 1 <= head_rows <= cycler.micro_batch_size:
        raise ValueError("expected a fresh calibration cursor")
    selected = choices[:head_rows] + choices[head_rows + gap :]
    if len(selected) < 2 * cycler.micro_batch_size:
        raise ValueError("not enough original decisions")
    plan = LazySessionTrainingInputPlan(selected, source.config, tokenizer=source.memory.tokenizer)
    test = SessionTrainingBatchCycler(
        samples=plan,
        max_context_tokens=cycler.max_context_tokens,
        context_budget_kind="history_prefix",
        micro_batch_size=cycler.micro_batch_size,
        training_mode="joint",
        train_start_tokens=True,
        action_protocol=cycler.action_protocol,
    )
    before, after = test.samples[head_rows - 1], test.samples[head_rows]
    if (
        after.turn.sequence_index - before.turn.sequence_index != gap + 1
        or after.history_frame_count - before.history_frame_count != gap + 1
        or after.continuous_segment_id != before.continuous_segment_id
    ):
        raise RuntimeError("synthetic gap must preserve each original historical image and action")
    return test


def _quiet(runtime, cycler, folder, guard):
    from guipilot.training.qwen_lora_resident_training import run_qwen_lora_resident_training_loop
    from guipilot.training.cpu_adamw import CpuAdamWUpdateSummary

    optimizer = runtime.resident_optimizer
    cursor = optimizer.checkpoint_step

    def no_update(**_):
        return CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=cursor)

    optimizer.step = no_update
    durations = defaultdict(list)
    real = bool(cycler.sample_cursor)
    cursor_start = cycler.sample_cursor
    for prefix_rows in (
        (cycler.micro_batch_size,) if real else (cycler.micro_batch_size // 2, cycler.micro_batch_size)
    ):
        for gap in (6,) if real else (4, 5, 6):
            test = cycler if real else _quiet_plan(cycler, gap, prefix_rows)
            if real:
                from guipilot.training.intent_summary import prepare_intent_memory

                summary = prepare_intent_memory(runtime, test)
                print(json.dumps(summary, allow_nan=False), flush=True)
                first = test.samples[cursor_start + prefix_rows]
                prev = test.samples[cursor_start + prefix_rows - 1]
                if (
                    first.turn.sequence_index - prev.turn.sequence_index != gap + 1
                    or first.continuous_segment_id != prev.continuous_segment_id
                ):
                    raise ValueError("expected a genuine matching gap between the two batches")
            baseline = None
            for rep in range(3):
                for threshold in _rotate([gap - 1, gap], rep):
                    _check(guard)
                    path = folder / f"s{prefix_rows}-{gap}-{threshold}-{rep}.jsonl"
                    _reset(runtime, cursor_start, test)
                    with _setting("GUIPILOT_SILENT_INLINE_GROUPS", threshold):
                        start = perf_counter()
                        run_qwen_lora_resident_training_loop(
                            runtime=runtime,
                            steps=2,
                            text_pair_cycler=test,
                            metrics_jsonl_path=path,
                            profile_enabled=False,
                        )
                        torch.cuda.synchronize()
                        elapsed = perf_counter() - start
                    rows = [
                        json.loads(line)["metrics"] for line in path.read_text(encoding="utf-8").splitlines()
                    ]
                    last = rows[-1]
                    evidence = [
                        (
                            r["sample_cursor"],
                            r["sequence_indices"],
                            r["history_prefix_tokens_values"],
                            r["supervised_token_count"],
                            r["supervised_weight_mass"],
                        )
                        for r in rows
                    ]
                    if baseline is None:
                        baseline = evidence
                    if (
                        baseline != evidence
                        or last["history_checkpoint_live_segments"]
                        or last["cache_cpu_bytes_at_step_end"]
                        or optimizer.checkpoint_step != cursor
                        or not last["prefix_vjp_flushed_before_optimizer"]
                    ):
                        raise RuntimeError("silent calibration altered the replay window")
                    append = [n for r in rows for n in r.get("silent_history_appends", ())]
                    if (threshold < gap) != bool(append):
                        raise RuntimeError("gap pressure guard overrode the intended comparison")
                    method = "split" if append else "inline"
                    if rep:
                        durations[f"{prefix_rows}-{gap}-{method}"].append(elapsed)
                    _record(
                        folder,
                        dict(
                            kind="silent",
                            actual=real,
                            head=prefix_rows,
                            gap=gap,
                            method=method,
                            rep=rep,
                            elapsed=elapsed,
                            peak=torch.cuda.max_memory_allocated(),
                            sup=last["window_supervised_token_count"],
                            loss=last["window_loss"],
                            appended=append,
                        ),
                    )
    return {k: median(times) for k, times in durations.items()}


def run_calibration(
    *,
    mode,
    guard,
    model_path,
    schedule,
    text_pair_cycler,
    metrics_jsonl_path,
    device,
    dtype,
    learning_rate,
    pinned_frozen_parameter_bytes,
    lora_rank,
    lora_recipe,
    native_vision_checkpointing,
    frozen_compute,
    training_mode,
    action_representation,
    **_,
):
    from guipilot.training.qwen_lora_resident_training import build_qwen_lora_resident_training_runtime

    runtime = build_qwen_lora_resident_training_runtime(
        model_path=model_path,
        requested_schedule=schedule,
        device=device,
        dtype=dtype,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        lora_recipe=lora_recipe,
        native_vision_checkpointing=native_vision_checkpointing,
        frozen_compute=frozen_compute,
        training_mode=training_mode,
        action_representation=action_representation,
        qat_routed_experts=False,
        pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
        max_context_tokens=text_pair_cycler.max_context_tokens,
    )
    try:
        if runtime.streaming_cache.workspace is None:
            raise RuntimeError("calibration needs the phase workspace")
        folder = metrics_jsonl_path.parent
        runner = {"history": _history, "silent": _quiet}[mode]
        result = runner(runtime, text_pair_cycler, folder, guard)
        _check(guard)
        with (folder / "medians.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(json.dumps(result), flush=True)
    finally:
        runtime.close()
