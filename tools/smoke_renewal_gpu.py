"""Explicit, bounded production GPU smoke run; NEVER called by CPU tests.

Requires a canonical recording, at least two samples, sufficient free VRAM and
--allow-gpu. It does not record the desktop, send input, stop other processes,
or save a multi-gigabyte checkpoint. Use the normal CLI later to verify saves.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import faulthandler
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
from time import perf_counter


@contextmanager
def sample_capacity(output, enabled):
    """Track whole-machine pressure separately from the process allocator."""
    if not enabled:
        yield None
        return
    from tools.live_memory_dashboard import Reader
    reader = Reader(0)
    stop = threading.Event()
    minima = {}
    pressure = []

    def poll():
        while not stop.is_set():
            snapshot = reader.sample()
            for name in ("ram", "gpu", "commit"):
                memory = snapshot[name]
                if memory is not None:
                    minima[name] = min(minima.get(name, memory.total), memory.available)
                    floor = {"ram": 8, "commit": 4, "gpu": 0.75}[name] * (1 << 30)
                    if memory.available < floor and not pressure:
                        pressure.append(f"{name} free {memory.available/(1 << 30):.2f} GiB")
            stop.wait(0.25)

    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield pressure
    finally:
        stop.set()
        worker.join()
        reader.close()
        with (output/"minimum_free_bytes.json").open("x", encoding="utf-8") as file:
            json.dump(minima, file)


@contextmanager
def smoke_diagnostics(debug_log: Path | None, traceback_after_seconds: float):
    """Optional, bounded-run diagnostics without changing production defaults."""
    logger = logging.getLogger("guipilot.training")
    previous_level = logger.level
    previous_bucket_trace = os.environ.get("GUIPILOT_TRAIN_BUCKET_LIVE")
    handler = None
    stream = None
    try:
        if debug_log is not None:
            debug_log.parent.mkdir(parents=True, exist_ok=True)
            # Diagnostics must never replace an earlier run's evidence.
            stream = debug_log.open("x", encoding="utf-8")
            handler = logging.StreamHandler(stream)
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
            os.environ["GUIPILOT_TRAIN_BUCKET_LIVE"] = "1"
        if traceback_after_seconds > 0:
            faulthandler.dump_traceback_later(
                traceback_after_seconds, repeat=True, file=stream or sys.stderr)
        yield
    finally:
        if traceback_after_seconds > 0:
            faulthandler.cancel_dump_traceback_later()
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
        if stream is not None:
            stream.close()
        logger.setLevel(previous_level)
        if previous_bucket_trace is None:
            os.environ.pop("GUIPILOT_TRAIN_BUCKET_LIVE", None)
        else:
            os.environ["GUIPILOT_TRAIN_BUCKET_LIVE"] = previous_bucket_trace


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, action="append", required=True)
    parser.add_argument("--steps", type=int, default=2, choices=range(2, 21))
    parser.add_argument("--accumulation", type=int, default=1, choices=range(1, 21))
    parser.add_argument("--rank", type=int, help="Override attention and dense MLP rank on fresh inputs")
    parser.add_argument("--frozen-compute", choices=("mxfp8",), default="mxfp8")
    parser.add_argument("--measure-replay", action="store_true",
                        help="Save one window of local pre-Adam gradients for MXFP8 comparison (sensitive)")
    parser.add_argument("--micro-batch-size", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--longest-history", action="store_true",
                        help="Use the longest actual contiguous prefix in the selected recordings")
    parser.add_argument("--worst-suffix", action="store_true",
                        help="Stress the widest private batch (including incremental history and padding)")
    parser.add_argument("--first-summary", action="store_true",
                        help="Start at a real subtask summary transition with a full training window")
    parser.add_argument("--most-frames", action="store_true",
                        help="Start at the largest real shared history image count supporting a full window")
    parser.add_argument("--silent-gap", action="store_true",
                        help="Choose a continuous native span with a real gap between supervised decisions")
    parser.add_argument("--compare-padding", action="store_true",
                        help="Three in-memory pre-Adam checks; never saves gradient data or applies an update")
    parser.add_argument("--throughput", action="store_true",
                        help="Disable synchronizing per-stage profiling; keep safety and mirror checks")
    parser.add_argument("--calibrate", choices=("history", "silent"),
                        help="Time isolated history groups or in-memory silent gaps, without applying updates")
    parser.add_argument("--sample-offset", type=int,
                        help="Start at an exact supervised sample (same segment and full window required)")
    parser.add_argument("--history-chunk", type=int, choices=range(1, 33))
    parser.add_argument("--inline-groups", type=int, choices=range(0, 65))
    parser.add_argument("--stress-fill-history", action="store_true",
                        help="Synthetic capacity test only: extend system text up to the history budget")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--max-resident-layers", type=int, default=None,
                        help="Maximum resident layers R; checkpoint width equals R (shared default when omitted)")
    parser.add_argument("--min-free-vram-gib", type=float, default=20.)
    parser.add_argument("--allocator-limit-gib", type=float, help="Isolate the probe with a PyTorch GPU cap")
    parser.add_argument("--pinned-frozen-gib", type=float, default=None,
                        help="Diagnostic override only; omitted uses the shared training default")
    parser.add_argument("--debug-log", type=Path,
                        help="New log file for training/bucket DEBUG output; never overwritten")
    parser.add_argument("--traceback-after-seconds", type=float, default=0.,
                        help="Repeat all-thread traceback dumps at this interval (0 disables)")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if not args.allow_gpu:
        parser.error("GPU execution is disabled. Explicitly pass --allow-gpu when ready.")
    if args.calibrate:
        if (args.compare_padding or args.measure_replay or args.first_summary or args.stress_fill_history
                or args.worst_suffix or args.silent_gap or args.most_frames or args.longest_history
                or args.allocator_limit_gib is None):
            parser.error("calibration needs an allocator cap and no other experiment")
        if args.calibrate == "silent" and (args.micro_batch_size != 8
                                            or args.steps != 2 or args.accumulation != 2):
            parser.error("silent calibration uses two B8 batches, accumulated together")
        if args.calibrate == "history" and args.sample_offset is None:
            args.sample_offset = 128
    if args.silent_gap or args.sample_offset is not None:
        if args.worst_suffix or args.first_summary or args.most_frames or args.longest_history:
            parser.error("Choose one diagnostic span")
        if args.silent_gap and args.sample_offset is not None:
            parser.error("Choose either a gap or a sample offset")
        args.longest_history = True
    if args.measure_replay and args.steps != args.accumulation:
        parser.error("--measure-replay requires --steps equal to --accumulation")
    if args.compare_padding and (args.measure_replay or args.steps != args.accumulation):
        parser.error("--compare-padding requires one complete window without gradient export")
    if (args.first_summary and (args.worst_suffix or args.stress_fill_history or args.longest_history or args.most_frames)
            or args.worst_suffix and args.most_frames):
        parser.error("Choose one diagnostic span")
    if args.worst_suffix or args.first_summary or args.most_frames:
        args.longest_history = True
    if args.stress_fill_history and not args.longest_history:
        parser.error("--stress-fill-history requires --longest-history")
    if not math.isfinite(args.min_free_vram_gib) or args.min_free_vram_gib < 1:
        parser.error("min-free-vram-gib must be a finite positive value")
    if args.allocator_limit_gib is not None and not 1 <= args.allocator_limit_gib <= 128:
        parser.error("Invalid allocator limit")
    if not 512 <= args.context_tokens <= 32768:
        parser.error("context-tokens must be in [512,32768]")
    if args.max_resident_layers is not None and args.max_resident_layers < 1:
        parser.error("max-resident-layers must be positive")
    if args.pinned_frozen_gib is not None and (
            not math.isfinite(args.pinned_frozen_gib) or args.pinned_frozen_gib < 0):
        parser.error("pinned-frozen-gib must be a finite nonnegative value")
    if not math.isfinite(args.traceback_after_seconds) or args.traceback_after_seconds < 0:
        parser.error("traceback-after-seconds must be a finite nonnegative value")
    receipt = args.model_path/"guipilot_download_receipt.json"
    if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "complete":
        parser.error("Model download is not complete; no GPU allocation was attempted")
    for source in (args.model_path, *args.session_dir):
        if not source.is_dir():
            parser.error(f"Directory does not exist: {source}")

    # Match the desktop child process before importing Torch, including the
    # Windows CPU allocator's handling of released checkpoint inputs.
    from guipilot.config_defaults import training_runtime_environment
    os.environ.update(training_runtime_environment())
    from guipilot.capture import recording_output_lock
    for source in args.session_dir:
        if not (source/"session.json").is_file():
            parser.error(f"Recording metadata does not exist: {source}")
    with ExitStack() as source_locks:
        for key, value in (("GUIPILOT_HISTORY_CHUNK", args.history_chunk),
                           ("GUIPILOT_SILENT_INLINE_GROUPS", args.inline_groups)):
            if value is not None:
                old = os.environ.get(key)
                if old is None:
                    source_locks.callback(os.environ.pop, key, None)
                else:
                    source_locks.callback(os.environ.__setitem__, key, old)
                os.environ[key] = str(value)
        for source in sorted({path.resolve() for path in args.session_dir}):
            source_locks.enter_context(recording_output_lock(source, kind="guipilot-gpu-smoke"))
        with smoke_diagnostics(args.debug_log, args.traceback_after_seconds):
            return run_smoke(args)


def run_smoke(args) -> int:

    # Import Torch only AFTER explicit consent and cheap path checks.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check the driver and CUDA_VISIBLE_DEVICES")
    free_bytes, _total_bytes = torch.cuda.mem_get_info()
    if free_bytes < args.min_free_vram_gib*1024**3:
        raise RuntimeError("Insufficient free VRAM. This tool will NOT stop mining or any other process.")
    cap = getattr(args, "allocator_limit_gib", None)
    if cap is not None:
        if cap*1024**3 > free_bytes:
            raise RuntimeError("Requested allocator limit exceeds current free VRAM")
        torch.cuda.set_per_process_memory_fraction(cap*1024**3/_total_bytes)
    from guipilot.config_defaults import TRAINING_DEFAULTS
    from guipilot.data import (
        SessionTrainingBuildConfig, build_session_training_cycler,
        load_qwen_tokenizer_for_gui,
    )
    from guipilot.models.backbone import ModelSpec
    from guipilot.models.qwen_lora import LoRARecipe
    from guipilot.training.qwen_lora_resident_training import (
        CpuResidentOptimizer, train_qwen_lora_resident_schedule,
    )
    from guipilot.training.schedule import TrainingScheduleConfig

    pinned_frozen_gib = (TRAINING_DEFAULTS.pinned_frozen_parameter_gb
                         if args.pinned_frozen_gib is None else args.pinned_frozen_gib)
    logging.getLogger("guipilot.training").info(
        "GPU smoke starting | steps=%s | context=%s | pinned_frozen_gib=%s",
        args.steps, args.context_tokens, pinned_frozen_gib)

    torch.manual_seed(17)
    spec = ModelSpec.from_model_path(args.model_path)
    config_payload = json.loads((args.model_path/"config.json").read_text(encoding="utf-8"))
    training_payload = config_payload.get("guipilot_training", {})
    recipe_payload = training_payload.get("lora_recipe")
    recipe = LoRARecipe.from_dict(recipe_payload) if recipe_payload is not None else LoRARecipe()
    if getattr(args, "rank", None) is not None:
        if recipe_payload is not None:
            raise ValueError("rank cannot change a saved adapter shape")
        recipe = LoRARecipe(attention_rank=args.rank, dense_mlp_rank=args.rank)
    vision_checkpointing = training_payload.get("training_options", {}).get(
        "native_vision_checkpointing", TRAINING_DEFAULTS.native_vision_checkpointing)
    from guipilot.action_representation import NATIVE_TEXT_V1, saved_action_representation
    from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS
    representation = saved_action_representation(training_payload) if training_payload else NATIVE_TEXT_V1
    native = representation == NATIVE_TEXT_V1
    options = dict(action_representation=representation, training_mode="joint",
                   prediction_window_ms=DEFAULT_PREDICTION_WINDOW_MS, loss_weighting="uniform") if native else {}
    tokenizer = load_qwen_tokenizer_for_gui(args.model_path, action_representation=representation)
    micro = getattr(args, "micro_batch_size", 1)
    cycler = build_session_training_cycler(
        args.session_dir, tokenizer=tokenizer,
        config=SessionTrainingBuildConfig(max_history_prefix_tokens=args.context_tokens, **options,
            train_start_tokens=training_payload.get("training_options", {}).get("train_start_tokens", True)),
        limit=(None if getattr(args, "longest_history", False) else
               max(32, args.steps*micro+1) if native else args.steps*micro+1), micro_batch_size=micro)
    start_sample = 0
    original_start = 0
    synthetic = 0
    if native:
        # Do not mistake two isolated, post-exclusion roots for a test of
        # delayed VJP. Choose the first complete run without crossing a cut.
        span = args.steps * micro
        spans = (i for i in range(len(cycler.samples)-span+1)
                 if cycler.samples[i].continuous_segment_id == cycler.samples[i+span-1].continuous_segment_id)
        def pressure(i):
            prefix = cycler.samples[i].continuous_prefix_token_count
            if getattr(args, "most_frames", False):
                return cycler.samples[i].history_frame_count, prefix
            if not getattr(args, "worst_suffix", False):
                return prefix
            # The first row is the shared root, later batches reuse up to the
            # last safe boundary of the preceding batch, not their first row.
            width = max(s.continuous_prefix_token_count + s.continuous_suffix_token_count -
                        cycler.samples[max(i, i + j // micro * micro - 1)].continuous_prefix_token_count
                        for j, s in enumerate(cycler.samples[i:i+span]))
            return width, prefix

        if getattr(args, "silent_gap", False):
            # Keep all branches of a decision together. Put a large gap in the first
            # microbatch; prefer a cheap root when equally large gaps are available.
            def gap(i):
                j = cycler._batch_end(i, i+span)
                width = max((cycler.samples[k].turn.sequence_index - cycler.samples[k-1].turn.sequence_index - 1
                             for k in range(i+1, j)), default=0)
                return width, -cycler.samples[i].continuous_prefix_token_count
            start_sample = max(spans, key=gap, default=None)
            if start_sample is None or gap(start_sample)[0] <= 0:
                raise RuntimeError("No continuous span with an in-batch silent gap")
            print(json.dumps(dict(silent_groups=gap(start_sample)[0])), flush=True)
        elif getattr(args, "sample_offset", None) is not None:
            start_sample = next((i for i in spans if i == args.sample_offset), None)
        else:
            start_sample = (max(spans, key=pressure, default=None)
                            if getattr(args, "longest_history", False) else next(spans, None))
        if start_sample is None:
            raise RuntimeError("No contiguous supervised span for the requested history probe")
        if getattr(args, "first_summary", False):
            start_sample = next((i for i in range(1, len(cycler.samples)-span+1)
                                if cycler.samples[i].intent_request is not None
                                and cycler.samples[i-1].continuous_segment_id != cycler.samples[i].continuous_segment_id
                                and cycler.samples[i].continuous_segment_id == cycler.samples[i+span-1].continuous_segment_id), None)
            if start_sample is None:
                raise RuntimeError("No real subtask summary boundary with a full probe window")
        original_start = start_sample
        print(json.dumps(dict(start_sample=original_start, pressure=pressure(original_start),
                              history_frames=cycler.samples[start_sample].history_frame_count)), flush=True)
        if getattr(args, "stress_fill_history", False):
            # Exercise the same real images and boundaries. The extra IDs are
            # a synthetic workload only and never enter any persisted samples.
            from guipilot.data.session_training import SessionTrainingBatchCycler
            selected = cycler.samples[start_sample:start_sample+span]
            synthetic = args.context_tokens - max(s.continuous_prefix_token_count+s.summary_reserve for s in selected)
            filler = tokenizer.encode("附加的历史文本，仅供显存容量测试。", add_special_tokens=False)
            extra = tuple((filler * (1 + synthetic // len(filler)))[:synthetic])
            def stress_sample(s):
                split = len(s.base_context_ids) - len(s.current_intent_ids) - 2
                return replace(s, base_context_ids=s.base_context_ids[:split]+extra+s.base_context_ids[split:],
                               continuous_prefix_token_count=s.continuous_prefix_token_count+synthetic)
            samples = tuple(stress_sample(s) for s in selected)
            from guipilot.data.session_training import LazySessionTrainingInputPlan
            class StressPlan(LazySessionTrainingInputPlan):
                def clear_cached_input_plan(self):
                    super().clear_cached_input_plan()
                    # Already planned slices must not pick up the full raw
                    # history before their cut when the cursor seeks to zero.
                    self._cache.extend(self.decisions)

            probe = StressPlan(samples, cycler.samples.config, tokenizer=tokenizer)
            cycler = SessionTrainingBatchCycler(
                samples=probe, max_context_tokens=args.context_tokens, context_budget_kind="history_prefix",
                micro_batch_size=micro, training_mode="joint", train_start_tokens=True,
                action_protocol=cycler.action_protocol)
            print(json.dumps(dict(synthetic_tokens=synthetic, original_start=start_sample)), flush=True)
            start_sample = 0
        print(json.dumps(dict(start_sample=start_sample,
                              prefix_tokens=cycler.samples[start_sample].continuous_prefix_token_count,
                              last_prefix_tokens=cycler.samples[start_sample+span-1].continuous_prefix_token_count)),
              flush=True)
        cycler.seek_sample_cursor(start_sample)
    if cycler.epoch_step_count < 2:
        raise RuntimeError("Need at least two training samples to exercise historical-encoder feedback")
    steps = min(args.steps, cycler.epoch_step_count)
    schedule = replace(TrainingScheduleConfig(), num_layers=spec.num_layers,
        layer_types=spec.layer_types, gradient_accumulation_steps=args.accumulation,
        max_resident_layers=(getattr(args, "max_resident_layers", None)
                             or TRAINING_DEFAULTS.max_resident_layers))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or Path("outputs")/f"renewal-gpu-smoke-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    if args.calibrate and (not native or any(output.iterdir())):
        raise ValueError("calibration requires native inputs and a new output directory")
    if args.compare_padding:
        if not native or any(output.iterdir()):
            raise ValueError("same-weight padding comparison requires native inputs and an empty output")
        from tools.diagnostics.phase_replay import compare_same_weights
        train_qwen_lora_resident_schedule = compare_same_weights
    if any((output/name).exists() for name in ("report.json", "metrics.jsonl", "minimum_free_bytes.json")):
        raise RuntimeError("Choose a new smoke output directory; existing report will not be overwritten")
    gradient_updates: list[dict] = []
    check_seconds: list[float] = []
    mirror_checks: list[dict] = []
    measurement = nullcontext()
    if getattr(args, "measure_replay", False):
        from tools.diagnostics.replay_measure import measure
        from hashlib import sha256
        if any(output.iterdir()):
            raise RuntimeError("Measurement requires a fresh output directory")
        key = sha256(repr([(s.continuous_prefix_token_count, getattr(s.turn, "window_id", None))
                           for s in cycler.samples[start_sample:start_sample+steps*micro]]).encode()).hexdigest()
        measurement = measure(output, CpuResidentOptimizer, start=original_start, seed=17, input_key=key)
    original_step = CpuResidentOptimizer.step

    def role_for(name):
        if name.startswith("memory_encoder."):
            return "history_encoder"
        if name.startswith("memory_bridge."):
            return "history_bridge"
        if ".visual." in name:
            return "native_vision"
        if ".lm_head." in name and "lora_" in name:
            return "head_lora"
        if name.endswith(".trainable_rows"):
            return "new_input_rows"
        return "backbone_lora" if "lora_" in name else "other_trainable"

    def checked_step(optimizer, *step_args, **step_kwargs):
        started = perf_counter()
        groups: dict[str, dict] = {}
        for name, parameter in optimizer.named_parameters().items():
            if not optimizer.has_gradient(parameter):
                continue
            group = groups.setdefault(role_for(name), {"gradient_tensors": 0, "nonzero_tensors": 0})
            gradient = parameter.grad
            if gradient is None:
                continue
            if not torch.isfinite(gradient).all().item():
                raise RuntimeError(f"Non-finite gradient: {name}")
            group["gradient_tensors"] += 1
            group["nonzero_tensors"] += int(bool(torch.count_nonzero(gradient).item()))
        gradient_updates.append(groups)
        check_seconds.append(perf_counter() - started)
        update = original_step(optimizer, *step_args, **step_kwargs)
        if getattr(optimizer, "workspace", None) is not None:
            checked_at = perf_counter()
            checked = 0
            for group in optimizer.workspace.groups:
                for item in group.items:
                    if item.master.grad is None:
                        continue
                    if not torch.equal(item.view(group.buffer), item.master.detach().bfloat16()):
                        raise RuntimeError("stale BF16 parameter after host Adam update")
                    checked += 1
            for name, p in optimizer.named_parameters().items():
                if p.data_ptr() != optimizer.parameter_store.tensor(name).data_ptr():
                    raise RuntimeError(f"optimizer master no longer matches the checkpoint source: {name}")
                if p.grad is not None and (p.grad.device.type != "cpu" or p.grad.dtype != torch.float32):
                    raise RuntimeError(f"expected FP32 host accumulation: {name}")
            mirror_checks.append(dict(step=optimizer.checkpoint_step, tensors=checked))
            check_seconds[-1] += perf_counter()-checked_at
        return update

    CpuResidentOptimizer.step = checked_step
    torch.cuda.reset_peak_memory_stats()
    peaks = {"summary": [], "training": []}
    def checkpoint_peak(stage):
        peaks[stage].append((torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()))
        torch.cuda.reset_peak_memory_stats()
    try:
        with measurement, sample_capacity(output, cap is not None) as pressure_warning, ExitStack() as safety:
            if args.throughput and not (args.calibrate or args.compare_padding or args.measure_replay):
                from guipilot.training import qwen_streaming_loop as stream
                prepare = stream.prepare_intent_memory
                def measure_summary(runtime, cycler):
                    plan = getattr(cycler, "samples", None)
                    request = None if not plan else plan[cycler.sample_cursor % len(plan)].intent_request
                    if request is None or request.key in plan.memory.messages:
                        return prepare(runtime, cycler)
                    checkpoint_peak("training")
                    try:
                        return prepare(runtime, cycler)
                    finally:
                        checkpoint_peak("summary")
                safety.callback(setattr, stream, "prepare_intent_memory", prepare)
                stream.prepare_intent_memory = measure_summary
            if cap is not None:
                # Abort only this isolated test at a safe layer boundary.
                from guipilot.training.parameter_residency import ParameterBucketResidentManager
                ensure = ParameterBucketResidentManager.ensure_bucket_ready

                def guarded(manager, *a, **kw):
                    if pressure_warning:
                        raise MemoryError("Capacity probe stopped: " + pressure_warning[0])
                    return ensure(manager, *a, **kw)

                safety.callback(setattr, ParameterBucketResidentManager, "ensure_bucket_ready", ensure)
                ParameterBucketResidentManager.ensure_bucket_ready = guarded
            if args.calibrate:
                from functools import partial
                from tools.diagnostics.phase_tune import run_calibration
                train_qwen_lora_resident_schedule = partial(
                    run_calibration, mode=args.calibrate, guard=pressure_warning)
            result = train_qwen_lora_resident_schedule(
                model_path=args.model_path, schedule=schedule, total_steps=steps,
                text_pair_cycler=cycler, metrics_jsonl_path=output/"metrics.jsonl",
                device="cuda", dtype=torch.bfloat16, learning_rate=TRAINING_DEFAULTS.learning_rate,
                pinned_frozen_parameter_bytes=int(pinned_frozen_gib*1024**3),
                epoch_steps=cycler.epoch_step_count, lora_rank=recipe.attention_rank,
                lora_recipe=recipe, native_vision_checkpointing=vision_checkpointing,
                frozen_compute=args.frozen_compute,
                **({"training_mode": "joint", "action_representation": representation} if native else {}),
                fixed_step_save_interval_steps=0, on_fixed_step_complete=None,
                on_epoch_complete=None, profile_enabled=not args.throughput, profile_steps=steps)
    finally:
        CpuResidentOptimizer.step = original_step
    if args.compare_padding or args.calibrate:
        return 0
    required = ("history_encoder", "history_bridge", "native_vision", "head_lora", "new_input_rows", "backbone_lora")
    if native:
        required = ("history_encoder", "history_bridge", "native_vision", "backbone_lora")
    missing = [role for role in required
               if not any(update.get(role, {}).get("nonzero_tensors", 0) > 0 for update in gradient_updates)]
    memory = getattr(cycler.samples, "memory", None)
    records = [json.loads(line)["metrics"] for line in
               (output/"metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    elapsed = sum(row["step_seconds"] for row in records)
    peaks["training"].append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
    training_peak, reserved = map(max, zip(*peaks["training"]))
    summary_peak, summary_reserved = map(max, zip(*(peaks["summary"] or [(0,0)])))
    decisions = sum(row.get("logical_batch_size", row["batch_size"]) for row in records)
    report = {"model_path": str(args.model_path.resolve()), "architecture": spec.manifest(),
              "gradient_check_seconds": check_seconds,
              "stage_profiling": not args.throughput,
              "phase_streaming": bool(records[-1].get("phase_workspace")),
              "verified_host_mirrors": mirror_checks,
              "logical_decisions": decisions, "step_seconds_including_checks": elapsed,
              "history_chunk": records[-1].get("phase_workspace", {}).get("history_chunk"),
              "inline_groups": (int(os.environ["GUIPILOT_SILENT_INLINE_GROUPS"])
                                if "GUIPILOT_SILENT_INLINE_GROUPS" in os.environ else "adaptive"),
              "seconds_per_decision_excluding_checks": (elapsed - sum(check_seconds)) / decisions,
              "summaries_generated": memory.generated_count if memory else 0,
              "allocator_limit_gib": cap, "max_resident_layers": schedule.max_resident_layers,
              "max_history_prefix_tokens": args.context_tokens,
              "root_history_frames": cycler.samples[start_sample].history_frame_count if native else None,
              "lora_recipe": recipe.to_dict(), "native_vision_checkpointing": vision_checkpointing,
              "steps": steps, "accumulation": args.accumulation, "losses": list(result.losses),
              "start_sample": start_sample, "micro_batch_size": micro,
              "synthetic_history_tokens": synthetic,
              "frozen_compute": args.frozen_compute,
              "measure_replay": getattr(args, "measure_replay", False),
              "original_start_sample": original_start,
              "pinned_frozen_gib": pinned_frozen_gib,
              "gradient_updates": gradient_updates, "missing_gradient_roles": missing,
              "torch_cpu_threads": torch.get_num_threads(),
              "timed_summary_seconds": sum(r.get("intent_summary_seconds",0) for r in records),
              "training_peak_bytes": training_peak if peaks["summary"] or not (memory and memory.generated_count) else None,
              "summary_peak_bytes": summary_peak or None,
              "peak_allocated_bytes": max(summary_peak, training_peak),
              "peak_reserved_bytes": max(summary_reserved, reserved),
              "checkpoint_saved": False, "real_desktop_input": False}
    (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if missing:
        raise RuntimeError(f"GPU smoke did not observe required nonzero gradient roles: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
