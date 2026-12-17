"""CPU-only parity and allocation checks for the first streaming microbatch."""
from __future__ import annotations

import gc
import random
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from guipilot.capture import GuiInputSnapshot
from guipilot.data import session_training as data
from guipilot.data.text_pair import (
    GuiTextPairBatch,
    build_continuous_prefix_replay_batch,
    build_continuous_suffix_batch,
)
from tests.canonical_recording_helpers import EventfulTestSessionWriter


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [1000 + ord(character) % 60000 for character in text]


def _record(path, *, count=80):
    with EventfulTestSessionWriter(
        path, system_prompt="Streaming test system", capture_width=16, capture_height=8, overwrite=True,
    ) as writer:
        writer.start_task("Preserve the original ordered inputs")
        for index in range(count + 1):
            writer.write_step(
                np.full((8, 16, 3), index % 256, dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=index * 0.13, cursor_x=index, cursor_y=index,
                    keys_down=("KEY_A",) if index % 2 else (),
                ),
                timestamp_ms=index * 130,
            )
        writer.finish_task(status="achieved")
    return path


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    root = tmp_path_factory.mktemp("initial-batch-recordings")
    return _record(root / "first"), _record(root / "second", count=24)


@pytest.fixture(scope="module")
def samples(recordings):
    return data.build_session_training_samples(
        recordings, tokenizer=Tokenizer(), config=data.SessionTrainingBuildConfig(
            training_mode="joint",
            max_history_prefix_tokens=100_000, history_frame_height=8, history_frame_width=16,
        ),
    )


@pytest.fixture(scope="module")
def long_samples(tmp_path_factory):
    recording = _record(tmp_path_factory.mktemp("long-initial-history") / "session", count=1517)
    return data.build_session_training_samples(
        (recording,), tokenizer=Tokenizer(), config=data.SessionTrainingBuildConfig(
            training_mode="joint",
            max_history_prefix_tokens=1_000_000, history_frame_height=8, history_frame_width=16,
        ),
    )


def _cycler(samples, batch_size, cursor, *, custom=False):
    cycler = data.SessionTrainingBatchCycler(
        samples=samples, max_context_tokens=100_000, context_budget_kind=data.HISTORY_PREFIX_BUDGET,
        micro_batch_size=batch_size, pad_token_id=456 if custom else 248_044,
        ignore_index=-321 if custom else -100,
    )
    cycler.seek_sample_cursor(cursor)
    return cycler


def _assert_batch_equal(actual, expected):
    for field in fields(GuiTextPairBatch):
        value, reference = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(reference, torch.Tensor):
            assert value.dtype == reference.dtype and value.shape == reference.shape, field.name
            assert torch.equal(value, reference), field.name
        else:
            assert value == reference, field.name


def _state(cycler):
    return (cycler.sample_cursor, cycler._last_sample_indices, cycler._last_batch_segment_id,
            cycler._last_batch_start_sample_cursor)


def _fingerprints(cycler):
    return (cycler.dataset_fingerprint, cycler.sample_fingerprint, cycler.ordered_data_fingerprint,
            cycler.input_plan_fingerprint, cycler.ordered_sample_keys)


@pytest.mark.parametrize("batch_size", [1, 2, 6, 8, 16])
@pytest.mark.parametrize("start", [0, 1, 37])
@pytest.mark.parametrize("generation", [0, 2])
def test_initial_split_matches_every_legacy_field_at_arbitrary_cursor(samples, batch_size, start, generation):
    cursor = generation * len(samples) + start
    legacy, actual = (_cycler(samples, batch_size, cursor) for _ in range(2))
    fingerprints = _fingerprints(actual)
    full_batch = legacy.batch_for_step()
    expected_root = build_continuous_prefix_replay_batch(full_batch)
    expected_suffix = build_continuous_suffix_batch(full_batch)

    root, suffix = actual.prepare_streaming_window_start()

    _assert_batch_equal(root, expected_root)
    _assert_batch_equal(suffix, expected_suffix)
    assert _state(actual) == _state(legacy)
    assert actual.metrics_for_last_batch() == legacy.metrics_for_last_batch()
    assert _fingerprints(actual) == fingerprints == _fingerprints(legacy)
    assert root.continuous_suffix_history_lengths == (start,)
    assert suffix.loaded_history_start_lengths == (start,) * batch_size
    for field in fields(GuiTextPairBatch):
        if isinstance(tensor := getattr(root, field.name), torch.Tensor):
            assert tensor.storage_offset() == 0, field.name
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size(), field.name


@pytest.mark.parametrize("batch_size", [1, 2, 6, 8, 16])
@pytest.mark.parametrize("case", ["same_segment", "new_segment", "new_session", "epoch", "no_loss", "custom_padding"])
def test_initial_split_ignores_old_cache_metadata_and_preserves_boundaries(samples, batch_size, case):
    selected, cursor = samples, 3
    if case == "new_session":
        cursor = next(index for index, sample in enumerate(samples) if sample.turn.session_index == 1)
    elif case == "epoch":
        cursor = len(samples)
    elif case == "no_loss":
        selected = tuple(replace(sample, turn=replace(sample.turn, training_mode=data.TrainingMode("exclude", "test")))
                         if index < cursor + batch_size else sample for index, sample in enumerate(samples))
    elif case == "new_segment":
        # A segment-bounded short batch cannot absorb the next session.
        cursor = next(index for index, sample in enumerate(samples) if sample.turn.session_index == 1) - 1
    legacy, actual = (_cycler(selected, batch_size, cursor, custom=case == "custom_padding") for _ in range(2))
    for cycler in (legacy, actual):
        cycler._last_sample_indices = (0,)
        cycler._last_batch_start_sample_cursor = 0
        cycler._last_batch_segment_id = (cycler._runtime_segment_id(cursor, cursor % len(samples))
                                        if case == "same_segment" else -999)
    full = legacy.batch_for_step()
    root, suffix = actual.prepare_streaming_window_start()
    _assert_batch_equal(root, build_continuous_prefix_replay_batch(full))
    _assert_batch_equal(suffix, build_continuous_suffix_batch(full))
    assert _state(actual) == _state(legacy)
    assert _fingerprints(actual) == _fingerprints(legacy)
    if case == "no_loss":
        assert not torch.any(suffix.labels != -100)


def test_actual_compact_boundary_and_history_disabled_match_legacy(recordings):
    for history_enabled in (True, False):
        samples = data.build_session_training_samples(
            recordings[:1], tokenizer=Tokenizer(), config=data.SessionTrainingBuildConfig(
                training_mode="joint" if history_enabled else "action_only",
                max_history_prefix_tokens=512, history_context_ratio=.3,
                include_history_visual_memory=history_enabled, history_frame_height=8, history_frame_width=16,
            ),
        )
        boundary = next(index for index in range(1, len(samples))
                        if samples[index].continuous_segment_id != samples[index - 1].continuous_segment_id)
        legacy, actual = (_cycler(samples, 16, boundary - 1) for _ in range(2))
        for _ in range(3):
            full = legacy.batch_for_step()
            root, suffix = actual.prepare_streaming_window_start()
            _assert_batch_equal(root, build_continuous_prefix_replay_batch(full))
            _assert_batch_equal(suffix, build_continuous_suffix_batch(full))
            assert _state(actual) == _state(legacy)
            if not history_enabled:
                assert root.history_clips is suffix.history_clips is None


@pytest.mark.parametrize("batch_size", [1, 2, 6, 8, 16])
def test_full_history_is_b1_and_parent_dies_before_suffix_without_gc(samples, monkeypatch, batch_size):
    _check_preparation_allocations(samples, monkeypatch, batch_size, history_count=37)


@pytest.mark.parametrize("batch_size", [8, 16])
def test_1500_frame_shared_history_never_allocates_b_wide_parent(long_samples, monkeypatch, batch_size):
    monkeypatch.setattr(data, "load_history_rgb", _fake_history_pixels)
    legacy = _cycler(long_samples, batch_size, 1500)
    full = legacy.batch_for_step()
    expected_root, expected_suffix = build_continuous_prefix_replay_batch(full), build_continuous_suffix_batch(full)
    del full
    root, suffix = _check_preparation_allocations(long_samples, monkeypatch, batch_size, history_count=1500)
    _assert_batch_equal(root, expected_root)
    _assert_batch_equal(suffix, expected_suffix)


def _fake_history_pixels(path, *, height, width):
    return np.full((height, width, 3), sum(path.name.encode()) % 256, dtype=np.uint8)


def _check_preparation_allocations(samples, monkeypatch, batch_size, history_count):
    cycler = _cycler(samples, batch_size, history_count)
    before_state, fingerprints = _state(cycler), _fingerprints(cycler)
    events, parent_refs, history_builds, pixel_loads = [], [], [], []
    build, history, replay = (data.build_session_training_batch, data.build_history_batch_tensors,
                              data.build_continuous_prefix_replay_batch)
    root_bytes = 0

    def fake_pixels(path, *, height, width):
        pixel_loads.append(path)
        return _fake_history_pixels(path, height=height, width=width)

    def observed_history(selected, *, loaded_history_start):
        slots = max(sample.history_frame_count - loaded_history_start for sample in selected)
        history_builds.append((len(selected), loaded_history_start, slots))
        # In particular a B16 parent with history_count+15 slots is forbidden.
        assert len(selected) == 1 or loaded_history_start == history_count
        return history(selected, loaded_history_start=loaded_history_start)

    def observed_build(selected, **kwargs):
        if events:
            assert events == ["parent", "replay"]
            assert all(reference.expired() for reference in parent_refs)
            assert _state(cycler) == before_state
            events.append("suffix")
        else:
            events.append("parent")
        result = build(selected, **kwargs)
        if len(events) == 1:
            assert len(selected) == 1
            parent_refs.extend(StorageWeakRef(value.untyped_storage()) for field in fields(GuiTextPairBatch)
                               if isinstance(value := getattr(result, field.name), torch.Tensor))
        return result

    def observed_replay(parent):
        nonlocal root_bytes
        result = replay(parent)
        root_bytes = result.history_clips.untyped_storage().nbytes()
        assert root_bytes == parent.history_clips.untyped_storage().nbytes()
        events.append("replay")
        return result

    monkeypatch.setattr(data, "load_history_rgb", fake_pixels)
    monkeypatch.setattr(data, "build_history_batch_tensors", observed_history)
    monkeypatch.setattr(data, "build_session_training_batch", observed_build)
    monkeypatch.setattr(data, "build_continuous_prefix_replay_batch", observed_replay)
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    enabled = gc.isenabled()
    gc.disable()
    try:
        root, suffix = cycler.prepare_streaming_window_start()
        assert events == ["parent", "replay", "suffix"]
        assert all(reference.expired() for reference in parent_refs)
        assert history_builds == [(1, 0, history_count), (batch_size, history_count, batch_size - 1)]
        # At replay construction only a B1 parent + B1 owned replay coexist;
        # suffix construction starts after that parent dies, not B*history.
        suffix_bytes = 0 if suffix.history_clips is None else suffix.history_clips.untyped_storage().nbytes()
        allocated_peak = max(2 * root_bytes, root_bytes + suffix_bytes)
        clip_bytes = 6 * 4 * 8  # one source image, never source+result
        assert allocated_peak == max(2 * history_count, history_count + batch_size * (batch_size - 1)) * clip_bytes
        assert all(path not in pixel_loads[history_count:] for path in pixel_loads[:history_count - 1])
        assert torch.equal(torch.get_rng_state(), rng[0])
        assert random.getstate() == rng[1]
        after_numpy = np.random.get_state()
        assert after_numpy[0] == rng[2][0] and np.array_equal(after_numpy[1], rng[2][1])
        assert after_numpy[2:] == rng[2][2:]
        assert _fingerprints(cycler) == fingerprints
        assert cycler.sample_cursor == history_count + batch_size
        assert root.continuous_safe_commit_history_lengths == (history_count,)
        if history_count == 1500:
            assert allocated_peak == 2 * root_bytes
            # Production-resolution byte count scales directly from this
            # tiny-pixel recording; no actual multi-GiB allocation is needed.
            assert allocated_peak / (batch_size * history_count * clip_bytes) == 2 / batch_size
        return root, suffix
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("failure", ["parent", "replay", "suffix"])
def test_initial_split_does_not_publish_cursor_or_segment_on_failure(samples, monkeypatch, failure):
    cycler = _cycler(samples, 16, len(samples) + 7)
    cycler._last_sample_indices = (1, 2)
    cycler._last_batch_start_sample_cursor = 1
    cycler._last_batch_segment_id = -99
    state, fingerprints = _state(cycler), _fingerprints(cycler)
    build, replay = data.build_session_training_batch, data.build_continuous_prefix_replay_batch

    def fail_build(selected, **kwargs):
        assert _state(cycler) == state
        if (len(selected) == 1) == (failure == "parent") and failure != "replay":
            raise RuntimeError("injected preparation failure")
        return build(selected, **kwargs)

    def fail_replay(parent):
        assert _state(cycler) == state
        if failure == "replay":
            raise RuntimeError("injected preparation failure")
        return replay(parent)

    monkeypatch.setattr(data, "build_session_training_batch", fail_build)
    monkeypatch.setattr(data, "build_continuous_prefix_replay_batch", fail_replay)
    with pytest.raises(RuntimeError, match="injected preparation failure"):
        cycler.prepare_streaming_window_start()
    assert _state(cycler) == state
    assert _fingerprints(cycler) == fingerprints
    monkeypatch.setattr(data, "build_session_training_batch", build)
    monkeypatch.setattr(data, "build_continuous_prefix_replay_batch", replay)
    legacy = _cycler(samples, 16, state[0])
    full = legacy.batch_for_step()
    root, suffix = cycler.prepare_streaming_window_start()
    _assert_batch_equal(root, build_continuous_prefix_replay_batch(full))
    _assert_batch_equal(suffix, build_continuous_suffix_batch(full))
    assert _state(cycler) == _state(legacy)


def test_empty_shared_prefix_preserves_legacy_error_without_consuming_samples(samples):
    first = replace(samples[0], continuous_prefix_token_count=0)
    cycler = _cycler((first,), 1, 0)
    before = _state(cycler)
    with pytest.raises(ValueError, match="nonzero prefix"):
        cycler.prepare_streaming_window_start()
    assert _state(cycler) == before


@pytest.mark.parametrize("corruption", ["base", "history"])
def test_mismatched_equal_length_prefix_tokens_are_rejected_without_pixels_or_commit(samples, monkeypatch, corruption):
    first, second = samples[3:5]
    if corruption == "base":
        second = replace(second, base_context_ids=(second.base_context_ids[0] + 1, *second.base_context_ids[1:]))
    else:
        # Rebuild an equal-length immutable chain, changing an entry inside
        # the first row's shared prefix rather than its private new history.
        state = None
        for index, entry in enumerate(data.history_context_entries(second.history_state)):
            if index == 0:
                entry = replace(entry, ids=(entry.ids[0] + 1, *entry.ids[1:]))
            state = data.append_history_context_state(state, entry)
        second = replace(second, history_state=state)
    assert first.continuous_segment_id == second.continuous_segment_id
    assert second.history_token_count == samples[4].history_token_count
    assert len(second.base_context_ids) == len(samples[4].base_context_ids)
    legacy, actual = (_cycler((first, second), 2, 0) for _ in range(2))
    raw_cursor, indices = legacy.next_batch_indices()
    full = legacy.build_batch_for_indices(indices)
    with pytest.raises(ValueError, match="identical prefix tokens"):
        build_continuous_prefix_replay_batch(full)
    assert legacy.sample_cursor == raw_cursor
    before, fingerprints = _state(actual), _fingerprints(actual)
    monkeypatch.setattr(data, "build_history_batch_tensors", lambda *_a, **_k: pytest.fail("prefix mismatch loaded pixels"))
    with pytest.raises(ValueError, match="identical prefix tokens"):
        actual.prepare_streaming_window_start()
    assert _state(actual) == before
    assert _fingerprints(actual) == fingerprints


def test_identical_prefix_with_different_base_history_partition_is_not_rejected(samples):
    first, second = samples[3:5]
    state = None
    for index, entry in enumerate(data.history_context_entries(second.history_state)):
        if index == 0:
            entry = replace(entry, ids=(second.base_context_ids[-1], *entry.ids))
        state = data.append_history_context_state(state, entry)
    repartitioned = replace(second, base_context_ids=second.base_context_ids[:-1], history_state=state)
    assert repartitioned.context_ids == second.context_ids
    legacy, actual = (_cycler((first, repartitioned), 2, 0) for _ in range(2))
    full = legacy.batch_for_step()
    root, suffix = actual.prepare_streaming_window_start()
    _assert_batch_equal(root, build_continuous_prefix_replay_batch(full))
    _assert_batch_equal(suffix, build_continuous_suffix_batch(full))
    assert _state(actual) == _state(legacy)
