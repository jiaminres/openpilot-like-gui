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
    parser.add_argument("--steps", type=int, default=2, choices=range(2, 9))
    parser.add_argument("--accumulation", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--frozen-compute", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument("--measure-replay", action="store_true",
                        help="Save one window of local pre-Adam gradients for MXFP8 comparison (sensitive)")
    parser.add_argument("--micro-batch-size", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--longest-history", action="store_true",
                        help="Use the longest actual contiguous prefix in the selected recordings")
    parser.add_argument("--stress-fill-history", action="store_true",
                        help="Synthetic capacity test only: extend system text up to the history budget")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--max-resident-layers", type=int, default=None,
                        help="Maximum resident layers R; checkpoint width equals R (shared default when omitted)")
    parser.add_argument("--min-free-vram-gib", type=float, default=20.)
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
    if args.measure_replay and (args.frozen_compute != "mxfp8" or args.steps != args.accumulation):
        parser.error("--measure-replay requires --frozen-compute mxfp8 and --steps equal to --accumulation")
    if args.stress_fill_history and not args.longest_history:
        parser.error("--stress-fill-history requires --longest-history")
    if not math.isfinite(args.min_free_vram_gib) or args.min_free_vram_gib < 1:
        parser.error("min-free-vram-gib must be a finite positive value")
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

    from guipilot.config_defaults import runtime_cache_environment
    os.environ.update(runtime_cache_environment())
    from guipilot.capture import recording_output_lock
    for source in args.session_dir:
        if not (source/"session.json").is_file():
            parser.error(f"Recording metadata does not exist: {source}")
    with ExitStack() as source_locks:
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
        start_sample = (max(spans, key=lambda i: cycler.samples[i].continuous_prefix_token_count, default=None)
                        if getattr(args, "longest_history", False) else next(spans, None))
        if start_sample is None:
            raise RuntimeError("No contiguous supervised span for the requested history probe")
        original_start = start_sample
        if getattr(args, "stress_fill_history", False):
            # Exercise the same real images and boundaries. The extra IDs are
            # a synthetic workload only and never enter any persisted samples.
            from guipilot.data.session_training import SessionTrainingBatchCycler
            selected = cycler.samples[start_sample:start_sample+span]
            synthetic = args.context_tokens - max(s.continuous_prefix_token_count for s in selected)
            filler = tokenizer.encode("附加的历史文本，仅供显存容量测试。", add_special_tokens=False)
            extra = tuple((filler * (1 + synthetic // len(filler)))[:synthetic])
            samples = tuple(replace(s, base_context_ids=s.base_context_ids[:-2]+extra+s.base_context_ids[-2:],
                                    continuous_prefix_token_count=s.continuous_prefix_token_count+synthetic)
                            for s in selected)
            cycler = SessionTrainingBatchCycler(
                samples=samples, max_context_tokens=args.context_tokens, context_budget_kind="history_prefix",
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
    if (output/"report.json").exists():
        raise RuntimeError("Choose a new smoke output directory; existing report will not be overwritten")
    gradient_updates: list[dict] = []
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
        groups: dict[str, dict] = {}
        for name, parameter in optimizer.named_parameters().items():
            group = groups.setdefault(role_for(name), {"gradient_tensors": 0, "nonzero_tensors": 0})
            gradient = parameter.grad
            if gradient is None:
                continue
            if not torch.isfinite(gradient).all().item():
                raise RuntimeError(f"Non-finite gradient: {name}")
            group["gradient_tensors"] += 1
            group["nonzero_tensors"] += int(bool(torch.count_nonzero(gradient).item()))
        gradient_updates.append(groups)
        return original_step(optimizer, *step_args, **step_kwargs)

    CpuResidentOptimizer.step = checked_step
    torch.cuda.reset_peak_memory_stats()
    try:
        with measurement:
            result = train_qwen_lora_resident_schedule(
                model_path=args.model_path, schedule=schedule, total_steps=steps,
                text_pair_cycler=cycler, metrics_jsonl_path=output/"metrics.jsonl",
                device="cuda", dtype=torch.bfloat16, learning_rate=TRAINING_DEFAULTS.learning_rate,
                pinned_frozen_parameter_bytes=int(pinned_frozen_gib*1024**3),
                epoch_steps=cycler.epoch_step_count, lora_rank=recipe.attention_rank,
                lora_recipe=recipe, native_vision_checkpointing=vision_checkpointing,
                frozen_compute=getattr(args, "frozen_compute", "bf16"),
                **({"training_mode": "joint", "action_representation": representation} if native else {}),
                fixed_step_save_interval_steps=0, on_fixed_step_complete=None,
                on_epoch_complete=None, profile_enabled=True, profile_steps=steps)
    finally:
        CpuResidentOptimizer.step = original_step
    required = ("history_encoder", "history_bridge", "native_vision", "head_lora", "new_input_rows", "backbone_lora")
    if native:
        required = ("history_encoder", "history_bridge", "native_vision", "backbone_lora")
    missing = [role for role in required
               if not any(update.get(role, {}).get("nonzero_tensors", 0) > 0 for update in gradient_updates)]
    report = {"model_path": str(args.model_path.resolve()), "architecture": spec.manifest(),
              "lora_recipe": recipe.to_dict(), "native_vision_checkpointing": vision_checkpointing,
              "steps": steps, "accumulation": args.accumulation, "losses": list(result.losses),
              "start_sample": start_sample, "micro_batch_size": micro,
              "synthetic_history_tokens": synthetic,
              "frozen_compute": getattr(args, "frozen_compute", "bf16"),
              "measure_replay": getattr(args, "measure_replay", False),
              "original_start_sample": original_start,
              "pinned_frozen_gib": pinned_frozen_gib,
              "gradient_updates": gradient_updates, "missing_gradient_roles": missing,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "checkpoint_saved": False, "real_desktop_input": False}
    (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if missing:
        raise RuntimeError(f"GPU smoke did not observe required nonzero gradient roles: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
