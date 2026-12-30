"""Physical scheduling for long unsupervised runs. Never alter the logical cursor."""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass, replace

from .cpu_cache_bank import CacheBoundaryId


@dataclass(frozen=True)
class Slice:
    indices: tuple[int, ...]
    append: bool


def inline_gap(gap, rows, tokens, *, between, override=None):
    """A B1 transition costs an extra full-tower pass and its own VJP.

    Measured B8 crossover was about four in-batch or five between-batch
    groups. Six short intervening commands (185 tokens) are cheaper to keep
    inline than a new boundary. Still cap replicated work independently.
    """
    threshold = 5 if between else 4
    if between and tokens <= 256:
        threshold = 6
    if override is not None:
        threshold = override
    return gap <= threshold and (rows - 1) * tokens <= 4096


def plan_slices(cycler, metadata, base):
    """Only gaps inside a continuous segment can become separate B=1 history.

    One ordinary supervised transition between samples is NOT silent. Bound both
    the number of skipped decisions and the additional padded token work. A short
    gap with an unusually long trajectory must not balloon a whole microbatch.
    """
    if metadata is None or not metadata.supervised_count or not hasattr(cycler, "_branch_counts"):
        return ()
    from guipilot.action_representation import NATIVE_TEXT_V1

    if getattr(cycler, "action_representation", None) != NATIVE_TEXT_V1:
        return ()
    indices = metadata.indices
    if not indices or not cycler.samples[indices[0]].turn.prediction_window_ms:
        return ()
    value = os.environ.get("GUIPILOT_SILENT_INLINE_GROUPS")
    threshold = None if value is None else int(value)
    if threshold is not None and threshold < 0:
        raise ValueError("GUIPILOT_SILENT_INLINE_GROUPS cannot be negative")
    rows = sum(cycler._branch_counts[i] for i in indices)
    if rows <= 1:
        return ()
    result = []
    start, append, excess = 0, False, 0
    previous = None
    if base is not None and indices[0] > 0 and base.segment_id == metadata.segment_id:
        previous = cycler.samples[indices[0] - 1].turn.sequence_index
    for row, i in enumerate(indices):
        sequence = cycler.samples[i].turn.sequence_index
        gap = 0 if previous is None else sequence - previous - 1
        previous = sequence
        if gap <= 0:
            continue
        tokens = metadata.prefix_lengths[row] - (
            metadata.prefix_lengths[row - 1] if row else base.token_count
        )
        if tokens <= 0:
            continue
        excess += tokens
        if inline_gap(gap, rows, excess, between=row == 0, override=threshold):
            continue
        if row != start:
            result.append(Slice(indices[start:row], append))
        start, append, excess = row, True, 0
    if not result and not append:
        return ()
    result.append(Slice(indices[start:], append))
    return tuple(result)


def build_slice(cycler, metadata, part, engine, version):
    from guipilot.data.session_training import _build_session_history_replay_view

    sample = cycler.samples[part.indices[0]]
    base = engine.base
    appended = 0
    if base is None or part.append:
        if base is not None and base.segment_id != metadata.segment_id:
            raise ValueError("silent append cannot cross a segment")
        start = 0 if base is None else base.token_count
        replay = _build_session_history_replay_view(
            sample,
            start_tokens=start,
            start_history=0 if base is None else base.history_count,
            segment_id=metadata.segment_id,
            weighted=False,
        )
        expected = int(sample.continuous_prefix_token_count)
        if replay is None or not start < expected <= cycler.max_history_prefix_tokens:
            raise ValueError("invalid silent replay range")
        identity = CacheBoundaryId(metadata.segment_id, expected, sample.history_frame_count, version)
        if base is None:
            engine.prefill(replay, identity)
        else:
            engine.append_history(replay, identity)
            appended = expected - start
        del replay
        base = engine.base
    # The temporary view sees the freshly published boundary. The real cycler's
    # cursor, epoch plan, source samples and previous batch stay untouched.
    view = copy(cycler)
    view._last_batch_segment_id = metadata.segment_id
    batch = view.build_batch_for_indices(
        part.indices, loaded_history_start=base.history_count, loaded_prefix_token_count=base.token_count
    )
    return batch, appended


def combine_steps(parts):
    raw = sum(s.unweighted_loss * s.supervised_token_count for s in parts)
    tokens = sum(s.supervised_token_count for s in parts)
    mass = sum(s.supervised_weight_mass for s in parts)
    weighted = sum(s.loss * s.supervised_weight_mass for s in parts)
    return replace(
        parts[-1],
        loss=weighted / mass,
        unweighted_loss=raw / tokens,
        supervised_token_count=tokens,
        supervised_weight_mass=mass,
        batch_size=sum(s.batch_size for s in parts),
        seq_len=max(s.seq_len for s in parts),
    )


def stage_slices(
    cycler,
    metadata,
    slices,
    engine,
    version,
    *,
    core,
    runtime,
    profiler,
    first,
    window_size,
    window_tokens,
    window_mass,
    validate,
):
    """Execute earlier slices without stepping. The last one rejoins the normal path."""
    from guipilot.training.autograd_memory import training_backward_context
    from .qwen_streaming_cache import StreamingStepContext
    from time import perf_counter

    steps, widths, appended = [], [], []
    nonpad = 0
    device = runtime.resolved_device
    elapsed = 0.0
    for i, part in enumerate(slices):
        started = perf_counter()
        with profiler.stage("silent_history.prepare"):
            batch, tokens = build_slice(cycler, metadata, part, engine, version)
            validate(batch)
            if tokens:
                appended.append(tokens)
            if any(
                core.batch_omitted_prefix_token_count(batch, r) != engine.base.token_count
                for r in range(batch.input_ids.shape[0])
            ):
                raise RuntimeError("silent slice does not start at its published boundary")
            widths.append(tuple(batch.input_ids.shape))
            nonpad += int(batch.attention_mask.sum().item())
        if i + 1 == len(slices):
            elapsed += perf_counter() - started
            return (
                batch,
                steps,
                elapsed,
                dict(
                    silent_history_appends=appended,
                    physical_batches=widths,
                    loaded_batch_nonpad_tokens=nonpad,
                    physical_supervised_slots=sum(b * t for b, t in widths),
                    cache_history_forward_tokens=sum(appended),
                ),
            )
        context = StreamingStepContext(engine, engine.base)
        with training_backward_context(device):
            step = core.qwen_train_step_once(
                model=runtime.model,
                manager=runtime.backbone_resident_manager,
                schedule=runtime.schedule,
                checkpoint_recompute_layers=runtime.schedule.max_resident_layers,
                device=device,
                batch=batch,
                resident_optimizer=runtime.resident_optimizer,
                all_layer_types=runtime.qwen_layer_types_by_index,
                profiler=profiler,
                cache_params=context,
                streaming_context=context,
                reset_resident_gradients=first and not steps,
                apply_resident_optimizer=False,
                gradient_accumulation_scale=window_size,
                gradient_accumulation_supervised_tokens=window_tokens,
                gradient_accumulation_weight_mass=window_mass,
            )
        steps.append(step)
        del context, batch
        elapsed += perf_counter() - started
    raise ValueError("empty slice plan")
