"""Production microbatch loop for the CPU-authoritative layer cache backend.

Only immutable history replay batches live across microsteps. Native current
images and supervised targets remain private to their own training forward.
"""
from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from numbers import Integral
from time import perf_counter
from typing import Any

import torch

from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.training.autograd_memory import training_backward_context
from guipilot.training.cpu_cache_bank import CacheBoundaryId
from guipilot.training.context_budget import declared_model_position_limit
from guipilot.training.metrics import TrainingMetricsJsonlWriter, TrainingMetricsRecord
from guipilot.training.gradient_probes import cuda_device_allocator_stats
from guipilot.training.gradient_memory import cuda_gradient_memory_summary
from guipilot.training.qwen_streaming_cache import StreamingStepContext
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.intent_summary import prepare_intent_memory
from guipilot.training.silent_history import plan_slices, stage_slices, combine_steps
from guipilot.training.token_loss_policy import native_loss_formula


def _core():
    from guipilot.training import qwen_lora_resident_training
    return qwen_lora_resident_training


def _segment(batch) -> int:
    # Batches carry one identity per row; the singular field belongs to a
    # dataset sample, not GuiTextPairBatch. Reuse the real batch validator.
    return _core().continuous_segment_id(batch)


def _next_batch(core, cycler, base):
    if base is None:
        prepare = getattr(cycler, "prepare_streaming_window_start", None)
        if callable(prepare):
            prefix, suffix = prepare()
            return suffix, False, prefix
        return cycler.batch_for_step(), False, None
    raw_cursor, indices = cycler.next_batch_indices()
    batch = cycler.build_batch_for_indices(
        indices, loaded_history_start=base.history_count,
        loaded_prefix_token_count=base.token_count,
    )
    if _segment(batch) != base.segment_id:
        raise RuntimeError("an accumulation window crossed a session/compact/epoch segment")
    if any(core.batch_omitted_prefix_token_count(batch, row) != base.token_count
           for row in range(int(batch.input_ids.shape[0]))):
        raise RuntimeError("loaded streaming prefix does not match its CPU boundary")
    if base.history_count and (
            not batch.loaded_history_start_lengths
            or any(int(value) != base.history_count for value in batch.loaded_history_start_lengths)
    ):
        raise RuntimeError("loaded streaming visual history does not match its CPU boundary")
    cycler.commit_batch_indices(raw_cursor, indices)
    return batch, True, None


def _validate_batch(core, batch, maximum, *, context_budget_kind="total_context",
                    model_max_position_embeddings=None):
    if batch.input_ids.ndim != 2 or batch.input_ids.shape != batch.attention_mask.shape:
        raise ValueError("streaming batch ids and attention mask must have identical [B,T] shape")
    if batch.labels.shape != batch.input_ids.shape:
        raise ValueError("streaming batch labels do not match input ids")
    rows = int(batch.input_ids.shape[0])
    if rows <= 0 or int(batch.input_ids.shape[1]) <= 0:
        raise ValueError("streaming training requires a nonempty microbatch")
    if not batch.continuous_prefix_lengths or len(batch.continuous_prefix_lengths) != rows:
        raise ValueError("streaming batch is missing per-row continuous prefix lengths")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0
           for value in batch.continuous_prefix_lengths):
        raise ValueError("continuous prefix lengths must be nonnegative integers")
    if any(int(value) != int(batch.continuous_prefix_lengths[0])
           for value in batch.continuous_prefix_lengths):
        raise ValueError("streaming microbatch rows must share a continuous prefix")
    if context_budget_kind not in {"history_prefix", "total_context"}:
        raise ValueError("unknown streaming context budget kind")
    histories = tuple(getattr(batch, "continuous_safe_commit_lengths", ()))
    if context_budget_kind == "history_prefix" and len(histories) != rows:
        raise ValueError("history-prefix budget requires each row's complete historical prefix length")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in histories):
        raise ValueError("historical prefix lengths must be nonnegative integers")
    for row in range(rows):
        complete = (core.batch_omitted_prefix_token_count(batch, row)
                    + int(batch.attention_mask[row].sum().item()))
        if context_budget_kind == "total_context" and complete > maximum:
            raise ValueError(f"streaming row exceeds the context bound N: {complete} > {maximum}")
        if len(histories) == rows:
            history = int(histories[row])
            # Safe-commit coordinates are already absolute, even when the
            # cached root is omitted from this batch's local input tensor.
            if not int(batch.continuous_prefix_lengths[row]) <= history <= complete:
                raise ValueError("complete historical prefix is outside the row's logical input")
            if context_budget_kind == "history_prefix" and history > maximum:
                raise ValueError(f"streaming row historical prefix exceeds N: {history} > {maximum}")
        if model_max_position_embeddings is not None and complete > model_max_position_embeddings:
            raise ValueError(
                "streaming row exceeds model_max_position_embeddings: "
                f"{complete} > {model_max_position_embeddings}")


def _cache_metrics(engine):
    bank, arena = engine.bank, engine.arena
    return {
        "cache_backend": "cpu_authoritative_layer_streaming",
        "cache_cpu_value_bytes": int(bank.value_bytes),
        "cache_cpu_gradient_bytes": int(bank.gradient_bytes),
        "cache_cpu_boundary_count": int(bank.boundary_count),
        "cache_cpu_segment_count": int(bank.segment_count),
        "cache_gpu_value_arena_bytes": int(getattr(arena, "value_layout", arena.layout).arena_bytes),
        "cache_gpu_gradient_arena_bytes": int(arena.layout.arena_bytes),
        "cache_packed_kv": bool(getattr(engine, "packed_kv", False)),
        "cache_gpu_arena_bytes": int(arena.allocated_bytes),
        "cache_gpu_resident_layer_capacity": int(arena.layout.slot_count),
        "checkpoint_activation_storage": getattr(engine, "checkpoint_activation_storage", "gpu"),
        "shared_prefix_attention_enabled": bool(getattr(engine, "shared_prefix_attention_enabled", False)),
        "shared_prefix_attention_calls": int(getattr(engine, "shared_prefix_attention_calls", 0)),
        "dynamic_linear_norm_calls": int(getattr(engine, "dynamic_linear_norm_calls", 0)),
        "dynamic_norm_gate_calls": int(getattr(engine, "dynamic_norm_gate_calls", 0)),
        "cache_output_seed_storage": "borrowed_read_only_until_replay_backward_finishes",
        "root_retired_bank_cpu_value_bytes": int(getattr(engine, "root_retired_cpu_value_bytes", 0)),
        "root_replay_memory": {
            stage: dict(values) for stage, values in getattr(engine, "root_replay_memory", {}).items()
        },
        "private_checkpoint_idle_trims": {
            stage: dict(values) for stage, values in getattr(engine, "private_checkpoint_idle_trims", {}).items()
        },
    }


def _discard_window(engine):
    if hasattr(engine, "release_checkpoints"):
        engine.release_checkpoints()
    engine.bank.release_window()
    engine.transitions.clear()
    engine.base = None


def _release_idle_device_cache(device):
    """Memory-first phase boundary: keep live arenas, retire idle activations.

    Prefix lengths grow between windows. Retaining every old activation size
    can occupy the whole device (and WDDM host backing) despite stable live
    bytes. This never frees live weights, leases or their preallocated arenas.
    """
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return {}
    before = int(torch.cuda.memory_reserved(device))
    torch.cuda.empty_cache()
    return {
        "cuda_reserved_before_window_release": before,
        "cuda_reserved_after_window_release": int(torch.cuda.memory_reserved(device)),
    }


def _abort(engine, transaction, error):
    # Do not let cleanup replace the original model/save/metrics exception.
    for label, cleanup in (
            ("append transaction", None if transaction is None else transaction.rollback),
            ("streaming execution", engine.abort_execution),
            ("CPU cache window", lambda: _discard_window(engine)),
    ):
        if cleanup is None:
            continue
        try:
            cleanup()
        except BaseException as cleanup_error:
            error.add_note(f"Failed to clean {label}: {cleanup_error}")


def _flush_prefix(runtime, engine, profiler, cache_metrics, device):
    cache_metrics.update({
        "prefix_vjp_recorded_transitions": len(engine.transitions),
        "cache_cpu_value_bytes_at_vjp": int(engine.bank.value_bytes),
        "cache_cpu_gradient_bytes_at_vjp": int(engine.bank.gradient_bytes),
    })
    gradient_memory = cuda_gradient_memory_summary(runtime.model, enabled=profiler.enabled, device=device)
    if gradient_memory is not None:
        arena = getattr(runtime, "resident_gradient_arena", None)
        gradient_memory["persistent_slots"] = bool(arena is not None and getattr(arena, "persistent", False))
        if gradient_memory["persistent_slots"]:
            gradient_memory["touched_parameter_count"] = arena.touched_parameter_count
        cache_metrics["resident_gradient_memory"] = gradient_memory
    with profiler.stage("streaming_cache.release_idle_before_vjp"):
        trimmed = _release_idle_device_cache(device)
    if trimmed:
        cache_metrics.update({
            "cuda_reserved_before_prefix_vjp_trim": trimmed["cuda_reserved_before_window_release"],
            "cuda_reserved_after_prefix_vjp_trim": trimmed["cuda_reserved_after_window_release"],
        })
    with profiler.stage("streaming_cache.reverse_vjp"):
        engine.flush()
    cache_metrics["prefix_vjp_flushed_before_optimizer"] = True


def _unsupervised_streaming_step(*, runtime, core, cycler, metadata, engine, profiler,
        first, final, window_size, window_tokens, window_weight_mass, window_has_trainable_loss,
        has_future_supervision, budget_kind, history_budget, model_limit):
    """Consume the original batch now, but never decode its current native images."""
    if metadata.supervised_count != 0 or metadata.supervised_weight_mass != 0:
        raise RuntimeError("zero-supervision shortcut received active target positions")
    base = engine.base
    reused = base is not None
    if reused and metadata.segment_id != base.segment_id:
        raise RuntimeError("zero-supervision batch crossed a session/compact/epoch cache boundary")
    logical_lengths = tuple(int(value) for value in metadata.logical_lengths)
    if not logical_lengths or len(logical_lengths) != len(metadata.indices):
        raise RuntimeError("zero-supervision metadata is missing logical sample lengths")
    if (any(value > history_budget for value in metadata.prefix_lengths) and budget_kind == "history_prefix"
            or any(value > history_budget for value in logical_lengths) and budget_kind == "total_context"
            or model_limit is not None and max(logical_lengths) > model_limit):
        raise ValueError("zero-supervision metadata exceeds the declared history/model context budget")
    cache_metrics = {
        "continuous_cache_enabled": window_tokens > 0,
        "continuous_cache_prefix_reused": reused, "continuous_cache_prefix_replayed": False,
        "initial_shared_root_prepared_once": False, "cache_replay_prefix_tokens": 0,
        "cache_safe_commit_applied": False, "prefix_vjp_flushed_before_optimizer": False,
        "full_batch_seq_len": max(logical_lengths), "full_batch_nonpad_tokens": sum(logical_lengths),
        "logical_input_tokens_values": logical_lengths, "logical_input_tokens_max": max(logical_lengths),
        "loaded_batch_nonpad_tokens": 0, "loaded_input_width_tokens": 0,
        "context_budget_kind": budget_kind,
        "max_history_prefix_tokens": history_budget if budget_kind == "history_prefix" else None,
        "history_prefix_tokens_values": list(metadata.prefix_lengths),
        "history_prefix_tokens_max": max(metadata.prefix_lengths, default=0),
        "model_max_position_embeddings": model_limit, "cache_train_suffix_tokens": 0,
        "zero_supervision_fast_path": ("empty_window" if not window_tokens else "window_finalize" if final
                                       else "safe_history_only" if has_future_supervision else "empty_tail"),
        "private_native_visual_executed": False, "private_prediction_suffix_executed": False,
        "cache_history_forward_tokens": 0,
    }
    root = delta = None
    if has_future_supervision and not final:
        with profiler.stage("zero_supervision.prepare_safe_history"):
            root, delta = cycler.build_unsupervised_streaming_history(metadata,
                loaded_prefix_token_count=None if base is None else base.token_count,
                loaded_history_start=None if base is None else base.history_count,
                loaded_segment_id=None if base is None else base.segment_id)
    # As in ordinary batch preparation, the batch cursor is committed only
    # after all required CPU views have been built, before model execution.
    cycler.commit_batch_indices(metadata.raw_cursor, metadata.indices)
    batch_metrics = cycler.metrics_for_last_batch()
    if first:
        runtime.resident_optimizer.zero_grad(set_to_none=True)
    if root is not None:
        if base is not None:
            raise RuntimeError("cached zero-supervision history cannot replace an existing root")
        identity = CacheBoundaryId(metadata.segment_id, metadata.shared_prefix_token_count,
            metadata.shared_prefix_history_count, engine.parameter_version)
        with profiler.stage("zero_supervision.prefill_history_root"):
            engine.prefill(root, identity)
        cache_metrics.update(continuous_cache_prefix_replayed=True, initial_shared_root_prepared_once=True,
            cache_replay_prefix_tokens=identity.token_count)
        cache_metrics["cache_history_forward_tokens"] += int(root.input_ids.shape[1])
        base = engine.base
    # As in the supervised path, cold root prefill is outside train_step_seconds.
    started = perf_counter()
    if delta is not None:
        if engine.base is None:
            raise RuntimeError("zero-supervision history delta has no root")
        identity = CacheBoundaryId(metadata.segment_id, metadata.selected_safe_total_tokens,
            metadata.selected_safe_history_count, engine.base.parameter_version)
        with profiler.stage("zero_supervision.append_history_delta"):
            engine.append_history(delta, identity)
        cache_metrics.update(cache_safe_commit_applied=True, cache_safe_commit_total_tokens=identity.token_count,
            cache_safe_commit_history_slots=identity.history_count,
            cache_safe_commit_sample_index=metadata.selected_safe_sample_index)
        cache_metrics["cache_history_forward_tokens"] += int(delta.input_ids.shape[1])
    del root, delta
    cache_metrics.update(cache_base_seq_len=0 if base is None else base.token_count,
        cache_delta_tokens=0 if base is None else metadata.shared_prefix_token_count-base.token_count)
    profiler.start_process_memory_sampling()
    try:
        with training_backward_context(runtime.resolved_device):
            multithreading = torch.autograd.is_multithreading_enabled()
            step = core.qwen_skip_unsupervised_step(
                model=runtime.model, manager=runtime.backbone_resident_manager,
                resident_optimizer=runtime.resident_optimizer, profiler=profiler, batch_size=len(metadata.indices),
                reset_resident_gradients=False, apply_resident_optimizer=final,
                gradient_accumulation_scale=window_size, gradient_accumulation_supervised_tokens=window_tokens,
                gradient_accumulation_weight_mass=window_weight_mass,
                before_resident_optimizer_step=(lambda: _flush_prefix(
                    runtime, engine, profiler, cache_metrics, runtime.resolved_device)) if final and window_tokens else None,
                window_has_trainable_loss=window_has_trainable_loss)
    finally:
        profiler.stop_process_memory_sampling()
    train_seconds = perf_counter()-started
    cache_metrics["cache_invalidated_after_parameter_update"] = bool(step.resident_optimizer_step_applied)
    if final:
        _discard_window(engine)
        cache_metrics.update(_release_idle_device_cache(runtime.resolved_device))
    cache_metrics.update(_cache_metrics(engine))
    cache_metrics.update(cache_cpu_bytes_at_step_end=int(engine.bank.total_bytes),
        cache_cpu_bytes_after_window_release=int(engine.bank.total_bytes))
    return step, cache_metrics, batch_metrics, train_seconds, multithreading


def run_qwen_streaming_training_loop(
        *, runtime, steps: int = 2, text_pair_cycler,
        metrics_jsonl_path: str | Path,
        metrics_run_name: str = "qwen_lora_resident_training_loop",
        metrics_append: bool = False, metrics_step_offset: int = 0,
        metrics_epoch_steps: int | None = None, metrics_target_steps: int | None = None,
        continuous_cache_block_size_tokens: int = 128,
        profile_enabled: bool = False, profile_steps: int | None = 3,
        on_step_complete: Callable[[int, bool], None] | None = None,
        fixed_step_save_interval_steps: int = 0,
        fixed_save_interval_windows: int = 0,
        on_accumulation_window_complete: Callable[[int, int, float], None] | None = None,
        metrics_phase: dict[str, Any] | None = None,
        initial_epoch_step: int = 0,
        initial_dataset_start_global_step: int = 0,
):
    """Train without a global GPU cache pool or a precomputed suffix capacity."""
    from guipilot.training.qwen_lora_resident_training import (
        frozen_host_registration_metrics,
        resident_parameter_gradient_arena_metrics,
        wait_for_resident_parameter_gradient_arena_reuse,
            output_head_training_kind,
            input_embedding_initialization_kind,
    )
    core = _core()
    if steps <= 0:
        raise ValueError("steps must be positive")
    if metrics_jsonl_path is None:
        raise ValueError("streaming training requires metrics_jsonl_path")
    if metrics_step_offset < 0:
        raise ValueError("metrics_step_offset cannot be negative")
    if type(initial_dataset_start_global_step) is not int or initial_dataset_start_global_step < 0:
        raise ValueError("initial_dataset_start_global_step must be a nonnegative integer")
    if initial_dataset_start_global_step and metrics_phase is None:
        raise ValueError("data-phase coordinates require sample-progress metrics")
    if metrics_epoch_steps is not None and metrics_epoch_steps <= 0:
        raise ValueError("metrics_epoch_steps must be positive when provided")
    if metrics_target_steps is not None and metrics_target_steps <= 0:
        raise ValueError("metrics_target_steps must be positive when provided")
    if profile_steps is not None and profile_steps < 0:
        raise ValueError("profile_steps cannot be negative")
    if continuous_cache_block_size_tokens <= 0:
        raise ValueError("continuous_cache_block_size_tokens must be positive")
    if fixed_step_save_interval_steps < 0:
        raise ValueError("fixed_step_save_interval_steps cannot be negative")
    if type(fixed_save_interval_windows) is not int or fixed_save_interval_windows < 0:
        raise ValueError("fixed_save_interval_windows must be a nonnegative integer")
    if fixed_save_interval_windows and fixed_step_save_interval_steps:
        raise ValueError("window-based and legacy microstep-based checkpoint intervals are mutually exclusive")
    schedule, device = runtime.schedule, runtime.resolved_device
    schedule.validate()
    engine = runtime.streaming_cache
    if engine is None:
        raise RuntimeError("runtime has no CPU-authoritative streaming cache")
    maximum_accumulation = int(schedule.gradient_accumulation_steps)
    budget_kind = getattr(text_pair_cycler, "context_budget_kind", "total_context")
    history_budget = int(getattr(text_pair_cycler, "max_history_prefix_tokens",
                                 text_pair_cycler.max_context_tokens))
    model_limit = declared_model_position_limit(getattr(getattr(runtime.model, "qwen", None), "config", None))
    losses = []
    max_seq_len = max_batch_size = 0
    window_start = window_end = 0
    window_size = window_tokens = consumed_tokens = 0
    window_loss_sum = 0.0
    window_weight_mass = consumed_weight_mass = window_weighted_loss_sum = 0.0
    window_has_trainable_loss = False
    effective_loss_windows_completed = 0
    loss_weighting = getattr(text_pair_cycler, "loss_weighting", "uniform")
    progress = (None if metrics_phase is None else SampleProgress(
        text_pair_cycler.sample_fingerprint, text_pair_cycler.sample_cursor,
        text_pair_cycler.epoch_sample_count, metrics_step_offset, initial_epoch_step,
        dataset_start_global_step=initial_dataset_start_global_step))
    transaction = None
    qat = runtime.qat_post_materialize_hook
    with TrainingMetricsJsonlWriter(metrics_jsonl_path, append=metrics_append) as writer:
        for index in range(steps):
            stop_cursor = getattr(text_pair_cycler, "stop_sample_cursor", None)
            if stop_cursor is not None and text_pair_cycler.sample_cursor >= stop_cursor:
                break
            started = perf_counter()
            profiler = core._TrainStepProfiler(
                enabled=core.train_profile_enabled_for_loop_step(
                    index, profile_enabled=profile_enabled, profile_steps=profile_steps),
                device=device,
            )
            transaction = None
            prefix = train_batch = prepared_delta = delta = prepared_prefix = None
            try:
                first = index == window_end
                memory_metrics = {}
                if first:
                    if getattr(runtime, "resident_gradient_arena", None) is not None:
                        with profiler.stage("resident_parameter_grad_arena.wait_for_window"):
                            # Fixed grad storage cannot be overwritten while
                            # an old export still reads it on any stream.
                            wait_for_resident_parameter_gradient_arena_reuse(runtime)
                    distance = (
                        fixed_step_save_interval_steps-index % fixed_step_save_interval_steps
                        if fixed_step_save_interval_steps and on_step_complete is not None else None
                    )
                    window_size, window_tokens = text_pair_cycler.next_accumulation_window_size(
                        maximum_accumulation, steps-index, steps_until_save=distance,
                    )
                    window_weight_mass = float(window_tokens)
                    if loss_weighting == "inverse_frequency" or getattr(text_pair_cycler, "has_think_objective", False):
                        preview_weights = getattr(text_pair_cycler, "next_accumulation_window_weight_mass", None)
                        if not callable(preview_weights):
                            raise RuntimeError("weighted training requires an exact frozen weight-mass preview")
                        weight_window_size, window_weight_mass = preview_weights(
                            maximum_accumulation, steps-index, steps_until_save=distance,
                        )
                        if weight_window_size != window_size:
                            raise RuntimeError("weighted and token accumulation plans disagree")
                        window_weight_mass = float(window_weight_mass)
                    if not math.isfinite(window_weight_mass) or window_weight_mass < 0:
                        raise RuntimeError("accumulation weight mass must be finite and nonnegative")
                    if window_size <= 0:
                        raise RuntimeError("streaming planner returned an empty active window")
                    if window_tokens:
                        memory_metrics = prepare_intent_memory(runtime, text_pair_cycler)
                    window_start, window_end = index, index+window_size
                    consumed_tokens = 0
                    window_loss_sum = 0.0
                    consumed_weight_mass = window_weighted_loss_sum = 0.0
                    window_has_trainable_loss = False
                    engine.begin_window(window_start)
                final = index+1 == window_end
                metadata_reader = getattr(text_pair_cycler, "next_streaming_batch_metadata", None)
                metadata = metadata_reader() if callable(metadata_reader) else None
                if metadata is not None and metadata.supervised_count == 0:
                    if final and (consumed_tokens != window_tokens or not math.isclose(
                            consumed_weight_mass, window_weight_mass, rel_tol=1e-6, abs_tol=1e-6)):
                        raise RuntimeError("zero-supervision window token/weight preview mismatch")
                    step, cache_metrics, batch_metrics, train_seconds, backward_multithreading = _unsupervised_streaming_step(
                        runtime=runtime, core=core, cycler=text_pair_cycler, metadata=metadata, engine=engine,
                        profiler=profiler, first=first, final=final, window_size=window_size, window_tokens=window_tokens,
                        window_weight_mass=window_weight_mass, window_has_trainable_loss=window_has_trainable_loss,
                        has_future_supervision=consumed_tokens < window_tokens,
                        budget_kind=budget_kind, history_budget=history_budget, model_limit=model_limit)
                    current_weight_mass = raw_loss = loss_token_sum = weighted_loss_sum = 0.0
                else:
                    slices = (plan_slices(text_pair_cycler, metadata, engine.base)
                              if getattr(engine, "workspace", None) is not None and budget_kind == "history_prefix"
                              else ())
                    earlier, physical_metrics, prior_seconds = [], {}, 0.
                    def validate(batch):
                        _validate_batch(core, batch, history_budget, context_budget_kind=budget_kind,
                                        model_max_position_embeddings=model_limit)
                    if slices:
                        reused = engine.base is not None
                        profiler.start_process_memory_sampling()
                        batch, earlier, prior_seconds, physical_metrics = stage_slices(
                            text_pair_cycler, metadata, slices, engine, window_start,
                            core=core, runtime=runtime, profiler=profiler, first=first,
                            window_size=window_size, window_tokens=window_tokens, window_mass=window_weight_mass,
                            validate=validate)
                    else:
                        with profiler.stage("batch_for_step"):
                            batch, reused, prepared_prefix = _next_batch(core, text_pair_cycler, engine.base)
                            validate(batch)
                    cache_metrics: dict[str, Any] = {
                        "continuous_cache_enabled": True,
                        "continuous_cache_prefix_reused": reused,
                        "continuous_cache_prefix_replayed": not reused,
                        "full_batch_seq_len": int(batch.input_ids.shape[1]),
                        "full_batch_nonpad_tokens": int(batch.attention_mask.sum().item()),
                        "initial_shared_root_prepared_once": prepared_prefix is not None,
                        "cache_replay_prefix_tokens": 0,
                        "cache_safe_commit_applied": False,
                        "prefix_vjp_flushed_before_optimizer": False,
                        "zero_supervision_fast_path": None,
                        "private_native_visual_executed": bool(getattr(batch, "pixel_values", None) is not None
                            or getattr(batch, "pixel_values_videos", None) is not None),
                        "private_prediction_suffix_executed": True,
                    }
                    # The full logical row still includes its omitted cached
                    # root. It is NOT the history-only budget: report both.
                    logical_lengths = tuple(
                        core.batch_omitted_prefix_token_count(batch, row)
                        + int(batch.attention_mask[row].sum().item())
                        for row in range(int(batch.input_ids.shape[0]))
                    )
                    historical_lengths = tuple(int(value) for value in getattr(batch, "continuous_safe_commit_lengths", ()))
                    cache_metrics.update({
                        "context_budget_kind": budget_kind,
                        "max_history_prefix_tokens": history_budget if budget_kind == "history_prefix" else None,
                        "history_prefix_tokens_values": list(historical_lengths),
                        "history_prefix_tokens_max": max(historical_lengths, default=0),
                        "model_max_position_embeddings": model_limit,
                    })
                    cache_metrics.update(
                        full_batch_seq_len=max(logical_lengths),
                        full_batch_nonpad_tokens=sum(logical_lengths),
                        loaded_batch_nonpad_tokens=int(batch.attention_mask.sum().item()),
                        logical_input_tokens_values=logical_lengths,
                        logical_input_tokens_max=max(logical_lengths),
                        loaded_input_width_tokens=int(batch.input_ids.shape[1]),
                    )
                    original_prefix_tokens = int(batch.continuous_prefix_lengths[0])
                    with profiler.stage("continuous_cache_prepare"):
                        if engine.base is None:
                            if prepared_prefix is not None:
                                prefix, prepared_prefix = prepared_prefix, None
                                history = int(prefix.continuous_safe_commit_history_lengths[0])
                                train_batch = batch
                            else:
                                prefix = core.build_continuous_prefix_replay_batch(batch)
                                history = (int(batch.continuous_prefix_history_lengths[0])
                                           if batch.continuous_prefix_history_lengths else 0)
                                train_batch = core.build_continuous_suffix_batch(batch)
                            identity = CacheBoundaryId(
                                _segment(batch), original_prefix_tokens,
                                history, window_start,
                            )
                            # Preserve the original global-coordinate validation,
                            # but extract its small replay delta before letting the
                            # full B2 pixel storage go. No bank transaction may
                            # begin until prefill publishes this parent identity.
                            boundary = (core.select_qwen_continuous_safe_commit_boundary(
                                batch, base_prefix_token_count=identity.token_count,
                                base_prefix_history_count=identity.history_count,
                            ) if not final else None)
                            if boundary is not None and boundary.suffix_token_count > 0:
                                prepared_delta = core.build_qwen_safe_commit_delta_replay_batch(
                                    batch, boundary=boundary, base_identity=identity)
                            # The production prefix and delta builders own exact
                            # clones; the suffix builder owns a small padded history
                            # array. Keep only that suffix plus scalar metadata while
                            # the long prefix runs, not the full multi-row pixels.
                            batch = train_batch
                            with profiler.stage("streaming_cache.prefill"):
                                engine.prefill(prefix, identity)
                            cache_metrics["cache_replay_prefix_tokens"] = identity.token_count
                            prefix = None
                            # The numerical root is now owned by the CPU bank.
                            # Its long-Q no-grad workspaces are not an input to
                            # suffix training. Persistent model-gradient slots are
                            # already bound; the legacy path still allocates its
                            # first grads below. Retire unrelated prefill scratch.
                            with profiler.stage("streaming_cache.release_idle_after_prefill"):
                                trimmed = _release_idle_device_cache(device)
                            if trimmed:
                                cache_metrics.update({
                                    "cuda_reserved_before_prefill_trim": trimmed["cuda_reserved_before_window_release"],
                                    "cuda_reserved_after_prefill_trim": trimmed["cuda_reserved_after_window_release"],
                                })
                        else:
                            train_batch = batch
                            boundary = (core.select_qwen_continuous_safe_commit_boundary(
                                batch, base_prefix_token_count=engine.base.token_count,
                                base_prefix_history_count=engine.base.history_count,
                            ) if not final else None)
                        base = engine.base
                        cache_metrics.update({
                            "cache_base_seq_len": base.token_count,
                            "cache_delta_tokens": original_prefix_tokens-base.token_count,
                            "cache_train_suffix_tokens": int(train_batch.input_ids.shape[1]),
                        })
                        commit = None
                        if boundary is not None and boundary.suffix_token_count > 0:
                            commit = CacheBoundaryId(
                                base.segment_id, int(boundary.total_token_count),
                                int(boundary.history_count), base.parameter_version,
                            )
                            transaction = engine.bank.begin(commit, base)
                        context = StreamingStepContext(
                            engine, base, transaction,
                            commit_row=0 if boundary is None else int(boundary.sample_index),
                        )
                    current_tokens = int((train_batch.labels != IGNORE_INDEX).sum().item())
                    weights = getattr(train_batch, "loss_weights", None)
                    if loss_weighting == "inverse_frequency" and weights is None:
                        raise RuntimeError("inverse-frequency batch is missing its frozen target-position weights")
                    current_weight_mass = (float(current_tokens) if weights is None else
                                           float(weights.sum(dtype=torch.float64).item()))
                    current_weight_mass += sum(getattr(train_batch, "suppress_think_rows", ()))
                    current_weight_mass += sum(s.supervised_weight_mass for s in earlier)
                    current_tokens += sum(s.supervised_token_count for s in earlier)
                    if slices and (metadata.supervised_count != current_tokens or not math.isclose(
                            metadata.supervised_weight_mass, current_weight_mass, rel_tol=1e-6, abs_tol=1e-6)):
                        raise RuntimeError("silent partition changed logical supervision")
                    next_weight_mass = consumed_weight_mass + current_weight_mass
                    if (not math.isfinite(current_weight_mass) or current_weight_mass < 0
                            or next_weight_mass > window_weight_mass and not math.isclose(
                                next_weight_mass, window_weight_mass, rel_tol=1e-6, abs_tol=1e-6)
                            or final and not math.isclose(
                                next_weight_mass, window_weight_mass, rel_tol=1e-6, abs_tol=1e-6)):
                        raise RuntimeError("gradient accumulation loss weight-mass preview mismatch")
                    next_tokens = consumed_tokens+current_tokens
                    if next_tokens > window_tokens or (final and next_tokens != window_tokens):
                        raise RuntimeError(
                            "gradient accumulation supervised token preview mismatch: "
                            f"actual={next_tokens} previewed={window_tokens}")

                    def flush(profiler=profiler, cache_metrics=cache_metrics):
                        _flush_prefix(runtime, engine, profiler, cache_metrics, device)

                    train_started = perf_counter()
                    if not slices:
                        profiler.start_process_memory_sampling()
                    try:
                        # Includes the nested history VJP in flush(). Keep Windows
                        # pageable checkpoints' frees on their allocating caller,
                        # without changing gradients or CPU math thread counts.
                        with training_backward_context(device):
                            backward_multithreading = torch.autograd.is_multithreading_enabled()
                            step = core.qwen_train_step_once(
                                model=runtime.model, manager=runtime.backbone_resident_manager,
                                schedule=schedule, checkpoint_recompute_layers=schedule.max_resident_layers,
                                device=device, batch=train_batch, resident_optimizer=runtime.resident_optimizer,
                                all_layer_types=runtime.qwen_layer_types_by_index, profiler=profiler,
                                cache_params=context, streaming_context=context,
                                reset_resident_gradients=first and not earlier, apply_resident_optimizer=final,
                                gradient_accumulation_scale=window_size,
                                gradient_accumulation_supervised_tokens=window_tokens,
                                gradient_accumulation_weight_mass=window_weight_mass,
                                before_resident_optimizer_step=flush if final and window_tokens > 0 else None,
                            )
                    finally:
                        profiler.stop_process_memory_sampling()
                    train_seconds = perf_counter()-train_started + prior_seconds
                    if slices:
                        step = combine_steps([*earlier, step])
                        text_pair_cycler.commit_batch_indices(metadata.raw_cursor, metadata.indices)
                        cache_metrics.update(physical_metrics)
                        cache_metrics.update(
                            logical_input_tokens_values=metadata.logical_lengths,
                            logical_input_tokens_max=max(metadata.logical_lengths),
                            history_prefix_tokens_values=list(metadata.prefix_lengths),
                            history_prefix_tokens_max=max(metadata.prefix_lengths),
                            full_batch_nonpad_tokens=sum(metadata.logical_lengths),
                            full_batch_seq_len=max(metadata.logical_lengths),
                            loaded_input_width_tokens=step.seq_len,
                            initial_shared_root_prepared_once=not reused,
                            cache_replay_prefix_tokens=0 if reused else metadata.shared_prefix_token_count)
                    batch_metrics = text_pair_cycler.metrics_for_last_batch()
                    consumed_tokens = next_tokens
                    consumed_weight_mass = next_weight_mass
                    raw_loss = getattr(step, "unweighted_loss", None)
                    if raw_loss is None:
                        if loss_weighting == "inverse_frequency" and step.supervised_token_count > 0:
                            raise RuntimeError("weighted objective did not provide its unweighted CE diagnostic")
                        raw_loss = float(step.loss)
                    loss_token_sum = float(raw_loss) * int(step.supervised_token_count)
                    window_loss_sum += loss_token_sum
                    weighted_loss_sum = float(step.loss) * current_weight_mass
                    window_weighted_loss_sum += weighted_loss_sum
                    if commit is not None:
                        delta = (prepared_delta if prepared_delta is not None else
                                 core.build_qwen_safe_commit_delta_replay_batch(
                                     batch, boundary=boundary, base_identity=base))
                        transaction.publish()
                        engine.transitions[commit] = (base, delta)
                        engine.base = commit
                        cache_metrics.update({
                            "cache_safe_commit_applied": True,
                            "cache_safe_commit_total_tokens": commit.token_count,
                            "cache_safe_commit_history_slots": commit.history_count,
                            "cache_safe_commit_sample_index": int(boundary.sample_index) + sum(
                                earlier_step.batch_size for earlier_step in earlier),
                        })
                        del delta
                        prepared_delta = None
                    cache_metrics["cache_invalidated_after_parameter_update"] = bool(
                        step.resident_optimizer_step_applied)
                    if final:
                        _discard_window(engine)
                        with profiler.stage("streaming_cache.release_idle_device_cache"):
                            cache_metrics.update(_release_idle_device_cache(device))
                    elif device.type == "cuda" and not step.loss_skipped:
                        # Progressive KV lengths make large GQA backward
                        # workspaces slightly larger at every microbatch. Old
                        # whole blocks cannot satisfy those requests; retaining
                        # them until G=16 can overcommit WDDM before the VJP even
                        # starts. Live accumulated parameter/cache gradients stay
                        # allocated; only allocator-owned idle blocks are retired.
                        with profiler.stage("streaming_cache.release_idle_after_microbatch"):
                            trimmed = _release_idle_device_cache(device)
                        if trimmed:
                            cache_metrics.update({
                                "cuda_reserved_before_microbatch_trim": trimmed["cuda_reserved_before_window_release"],
                                "cuda_reserved_after_microbatch_trim": trimmed["cuda_reserved_after_window_release"],
                            })
                    # Current bytes must describe the state AFTER release. VJP
                    # entry sizes are separately captured by flush() above.
                    cache_metrics.update(_cache_metrics(engine))
                    cache_metrics["cache_cpu_bytes_at_step_end"] = int(engine.bank.total_bytes)
                    cache_metrics["cache_cpu_bytes_after_window_release"] = int(engine.bank.total_bytes)
                    # Release current image/token CPU storage before a potentially
                    # expensive full-save callback. Replay-only history batches
                    # needed later are deliberately owned by engine.transitions.
                    transaction = None
                    del train_batch, batch, context, boundary, commit, base
                if step.supervised_token_count > 0 and not getattr(step, "history_only_no_visual_dependency", False):
                    window_has_trainable_loss = True
                elapsed = perf_counter()-started
                profile = profiler.to_metrics()
                metric_step = metrics_step_offset+index+1
                effective_window_closed = bool(final and window_tokens > 0 and window_weight_mass > 0)
                if effective_window_closed:
                    effective_loss_windows_completed += 1
                payload = {
                    "batch_source": "training_cycler",
                    **memory_metrics,
                    "train_start_tokens": bool(text_pair_cycler.train_start_tokens),
                    "supervision_scope": getattr(text_pair_cycler, "supervision_scope", None),
                    "loss_weighting": loss_weighting,
                    "unweighted_loss": float(raw_loss),
                    "supervised_weight_mass": current_weight_mass,
                    "gradient_accumulation_weight_mass": window_weight_mass,
                    **(getattr(step, "idle_cache_trims", None) or {}),
                    "autograd_multithreading_enabled_for_backward": bool(backward_multithreading),
                    "trainable_parameter_policy": "role_lora_plus_full_vision_partitioned_input",
                    "output_head_kind": output_head_training_kind(runtime.model),
                    "input_embedding_initialization_kind": input_embedding_initialization_kind(runtime.model),
                    "frozen_backbone_layers": schedule.num_layers,
                    "max_resident_layers": schedule.max_resident_layers,
                    "checkpoint_recompute_layers": schedule.max_resident_layers,
                    "frozen_parameter_allocated_bytes": sum(runtime.parameter_transfer_pool.slot_capacities_bytes),
                    "seq_len": step.seq_len, "batch_size": step.batch_size,
                    "step_seconds": elapsed, "train_step_seconds": train_seconds,
                    "resident_update_params": step.resident_update_params,
                    "resident_optimizer_step_applied": step.resident_optimizer_step_applied,
                    "training_mode": getattr(getattr(runtime.model, "config", None), "training_mode", "joint"),
                    "history_only_no_visual_dependency": getattr(step, "history_only_no_visual_dependency", False),
                    "resident_gradient_max_abs": getattr(step, "resident_gradient_max_abs", None),
                    "gradient_accumulation_steps": maximum_accumulation,
                    "gradient_accumulation_scale": window_size,
                    "gradient_accumulation_position": index-window_start+1,
                    "gradient_accumulation_supervised_tokens": window_tokens,
                    "supervised_token_count": step.supervised_token_count,
                    "resident_optimizer_state_tensors": step.resident_optimizer_state_tensors,
                    "resident_optimizer_state_numel": step.resident_optimizer_state_numel,
                    "lora_rank": int(getattr(runtime.lora_summary, "rank",
                        getattr(getattr(runtime.lora_summary, "recipe", None), "attention_rank", 0))),
                    "lora_parameter_count": runtime.lora_summary.parameter_count,
                    "trainable_parameter_count": runtime.trainability.trainable_params,
                    "trainable_lora_parameter_count": runtime.trainability.trainable_lora_params,
                    "qat_routed_experts": qat is not None,
                    "qat_materialized_tensors": 0 if qat is None else qat.quantized_tensors,
                    "qat_materialized_params": 0 if qat is None else qat.quantized_params,
                    "cuda_allocated_bytes": core.cuda_allocated_bytes(device),
                    "cuda_peak_allocated_bytes": core.cuda_peak_allocated_bytes(device),
                    "cuda_reserved_bytes": core.cuda_reserved_bytes(device),
                    "cuda_peak_reserved_bytes": core.cuda_peak_reserved_bytes(device),
                    "cuda_process_used_bytes": int(profile.get("cuda_process_used_bytes", 0)),
                    "cuda_process_peak_used_bytes": int(profile.get("cuda_process_peak_used_bytes", 0)),
                    "cuda_process_sample_count": int(profile.get("cuda_process_sample_count", 0)),
                    "loss_skipped": step.loss_skipped,
                    "loss_skip_reason": "no_active_supervised_target_positions" if step.loss_skipped else None,
                    "empty_supervision_window": bool(window_tokens == 0),
                    "effective_loss_window_closed": effective_window_closed,
                    "effective_loss_windows_completed": effective_loss_windows_completed,
                    "fixed_save_interval_windows": fixed_save_interval_windows,
                    "checkpoint_interval_unit": ("effective_loss_windows" if fixed_save_interval_windows
                        else "legacy_microsteps" if fixed_step_save_interval_steps else "disabled"),
                    "periodic_window_checkpoint_due": bool(effective_window_closed and fixed_save_interval_windows
                        and effective_loss_windows_completed % fixed_save_interval_windows == 0),
                    "loss_token_sum": loss_token_sum,
                    "unweighted_loss_token_sum": loss_token_sum,
                    "weighted_loss_sum": weighted_loss_sum,
                    "window_loss_token_sum": window_loss_sum,
                    "window_supervised_token_count": consumed_tokens,
                    "window_weighted_loss_sum": window_weighted_loss_sum,
                    "window_weight_mass": consumed_weight_mass,
                    "window_loss": window_weighted_loss_sum / consumed_weight_mass if consumed_weight_mass else None,
                    "window_unweighted_loss": window_loss_sum / consumed_tokens if consumed_tokens else None,
                    "configured_micro_batch_size": int(getattr(text_pair_cycler, "micro_batch_size", step.batch_size)),
                    **batch_metrics, **cache_metrics,
                }
                if payload["output_head_kind"] == "native_frozen":
                    contract = getattr(text_pair_cycler, "sample_contract", None) or {}
                    payload["loss_formula"] = native_loss_formula(
                        contract.get("prediction_window_ms"), payload.get("supervision_scope"))
                optimizer_step = getattr(runtime.resident_optimizer, "checkpoint_step", None)
                if optimizer_step is not None:
                    payload["optimizer_step"] = int(optimizer_step)
                if getattr(step, "gradient_probes", None) is not None:
                    payload["gradient_probes"] = step.gradient_probes
                if profile.get("cuda_host_allocator") is not None:
                    payload["cuda_host_allocator"] = profile["cuda_host_allocator"]
                allocator = cuda_device_allocator_stats(enabled=profiler.enabled, device=device)
                if allocator is not None:
                    payload["cuda_device_allocator"] = allocator
                if profile:
                    payload["profile"] = profile
                if metrics_epoch_steps is not None:
                    payload.update(epoch=(metric_step-1)//metrics_epoch_steps+1,
                                   epoch_position=(metric_step-1) % metrics_epoch_steps+1,
                                   epoch_steps=metrics_epoch_steps)
                    if stop_cursor is not None:
                        payload["epoch_steps"] = text_pair_cycler.epoch_step_count
                if progress is not None:
                    row_epoch, row_epoch_step = progress.completed_epochs + 1, progress.current_epoch_step + 1
                    progress = progress.advance(text_pair_cycler.sample_cursor)
                    payload.update(progress.to_state())
                    payload.update(epoch=row_epoch, epoch_position=row_epoch_step,
                                   epoch_sample_cursor=progress.sample_cursor % progress.epoch_sample_count,
                                   **metrics_phase)
                    if payload.get("checkpoint_dataset_label"):
                        payload["phase_step"] = progress.stage_microsteps
                    # A phase describes the plan, not a replacement for this
                    # batch's measured coordinates or runtime configuration.
                    # In particular, a missing raw-config declaration must not
                    # overwrite the constructed model's known context limit.
                    for key in ("context_budget_kind", "max_history_prefix_tokens",
                                "history_prefix_tokens_values", "history_prefix_tokens_max",
                                "model_max_position_embeddings"):
                        payload[key] = cache_metrics[key]
                if metrics_target_steps is not None:
                    if stop_cursor is not None and text_pair_cycler.sample_cursor == stop_cursor:
                        # The actual number of microsteps can differ from the
                        # initial estimate when a new draw moves Compact cuts.
                        payload["target_steps"] = metric_step
                    else:
                        payload["target_steps"] = metrics_target_steps
                payload.update(resident_parameter_gradient_arena_metrics(runtime))
                payload.update(frozen_host_registration_metrics(runtime))
                compute = getattr(engine, "frozen_compute", None)
                launch = os.getenv("GUIPILOT_COMPUTE_LAUNCH")
                if launch and len(launch) == 32 and all(char in "0123456789abcdef" for char in launch):
                    payload["compute_launch_id"] = launch
                if compute is not None:
                    if hasattr(compute, "training_work"):
                        compute.training_work.finish_step(runtime.model.qwen.lm_head, int(step.supervised_token_count),
                                                          int(step.resident_update_params))
                    payload.update(compute.metrics())
                if hasattr(engine, "history_stats"):
                    payload["history_checkpoint_policy"] = "retain"
                    payload["history_checkpoints"] = dict(engine.history_stats)
                    payload["history_checkpoint_live_segments"] = engine.live_history_segments
                    workspace = getattr(engine, "workspace", None)
                    if workspace is not None:
                        payload["phase_workspace"] = dict(
                            bytes=workspace.buffer.nbytes, group_bytes=workspace.sizes,
                            loads=dict(workspace.loads), host_grad_dtype="float32",
                            grad_transfer_bytes=workspace.queue.transferred,
                            history_chunk=workspace.history_chunk, history_bytes=workspace.depot.history_bytes,
                            large_history_chunk=workspace.group_width(64),
                            shared_images=workspace.shared_images,
                            history_shared_bytes=workspace.depot.shared_bytes,
                            private_padding_bytes=workspace.depot.padding_bytes,
                            fixed_pinned_bytes=workspace.depot.fixed_pinned_bytes,
                            temporary_pinned_bytes=workspace.depot.reserved_bytes)
                depot = getattr(engine, "activation_depot", None)
                if depot is not None:
                    vision_owner = getattr(getattr(engine, "vision_residency", None), "registration", None)
                    payload["vision_registered_page_bytes"] = getattr(vision_owner, "page_covered_bytes", 0)
                    payload.update(checkpoint_pinned_live_bytes=depot.used_bytes,
                                   checkpoint_pinned_peak_bytes=depot.peak_bytes,
                                   checkpoint_pinned_reserved_bytes=depot.reserved_bytes,
                                   checkpoint_pin_limit_bytes=depot.limit_bytes,
                                   checkpoint_pageable_transfer_bytes=depot.pageable_bytes)
                visual = getattr(getattr(getattr(runtime.model, "qwen", None), "model", None), "visual", None)
                if getattr(visual, "uses_visual_lora", False):
                    payload["trainable_parameter_policy"] = "native_text_visual_lora"
                record = TrainingMetricsRecord(
                    run=metrics_run_name, step=metric_step, loss=step.loss, metrics=payload)
                if final and on_accumulation_window_complete is not None:
                    on_accumulation_window_complete(metric_step, window_tokens, window_weight_mass)
                if on_step_complete is not None:
                    on_step_complete(metric_step, final)
                writer.write(record)
                losses.append(step.loss)
                max_seq_len = max(max_seq_len, int(step.seq_len))
                max_batch_size = max(max_batch_size, int(step.batch_size))
                process_peak = (f"{profile['cuda_process_peak_used_bytes']/1024**3:.3f} GiB"
                                if profile.get('cuda_process_sample_count', 0) else "未采样")
                core.LOG.info(
                    "训练进度 | 步数：%d | 损失：%s | 总耗时：%.3f 秒 | 训练耗时：%.3f 秒 | "
                    "参数更新：%s | 批量：%d | 序列长度：%d | PyTorch训练累计峰值：%.3f GiB | "
                    "该步训练段进程采样峰值：%s",
                    payload.get("phase_step", metric_step), "跳过" if step.loss_skipped else f"{float(step.loss):.6f}",
                    elapsed, train_seconds, "是" if step.resident_optimizer_step_applied else "否",
                    step.batch_size, step.seq_len, payload['cuda_peak_allocated_bytes']/1024**3,
                    process_peak,
                )
            except BaseException as error:
                try:
                    profiler.stop_process_memory_sampling()
                except BaseException as cleanup_error:
                    error.add_note(f"Failed to stop step memory sampling: {cleanup_error}")
                # Also release pre-extracted payloads if prefill or training
                # fails before they are published into transitions.
                prefix = train_batch = prepared_delta = delta = batch = None
                del prefix, train_batch, prepared_delta, delta, batch
                _abort(engine, transaction, error)
                raise
    _discard_window(engine)
    optimizer = runtime.resident_optimizer
    return core.QwenLoraResidentTrainingLoopResult(
        model_path=runtime.model_path, device=str(device), dtype=str(runtime.dtype),
        seq_len=max_seq_len, batch_size=max_batch_size, steps=len(losses), losses=tuple(losses),
        metrics_path=Path(metrics_jsonl_path),
        resident_parameter_load_stats=runtime.resident_parameter_load_stats,
        backbone_resident=runtime.backbone_store_stats,
        resident_update_params=int(optimizer.last_update.updated_params),
        resident_optimizer_state_tensors=core.optimizer_state_tensor_count(optimizer),
        resident_optimizer_state_numel=core.optimizer_state_numel(optimizer),
        qat_materialized_tensors=0 if qat is None else qat.quantized_tensors,
        qat_materialized_params=0 if qat is None else qat.quantized_params,
        cuda_peak_allocated_bytes=core.cuda_peak_allocated_bytes(device),
        cuda_allocated_after_close_bytes=core.cuda_allocated_bytes(device),
    )


# Short production import name; retain the explicit name for diagnostic users.
run_streaming_training_loop = run_qwen_streaming_training_loop
