"""Byte-equivalence and bounded ownership for batch-local history YUV reuse."""
from __future__ import annotations

import gc
import weakref
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import guipilot.data.session_training as sessions
from guipilot.capture.preprocess import rgb_to_yuv420_6ch


def _sample(root, pairs, *, height=4, width=6):
    state = sessions.append_history_context_state(None, sessions.HistoryContextEntry(
        ids=(11,), entry_kind=sessions.HistoryContextEntryKind.TASK, task_text="unchanged task"))
    for index, (previous, current) in enumerate(pairs):
        state = sessions.append_history_context_state(state, sessions.HistoryContextEntry(
            ids=(23, index), frame_pair=(f"f{previous}.png", f"f{current}.png"), frame_index=100 + 3 * index))
    return SimpleNamespace(
        turn=SimpleNamespace(session_dir=Path(root)), history_frame_count=len(pairs), history_state=state,
        history_frame_height=height, history_frame_width=width,
    )


def _images(samples):
    images = {}
    for sample in samples:
        for entry in sessions.history_visual_entries_from_offset(sample.history_state, 0):
            for relative in entry.frame_pair:
                path = sample.turn.session_dir / relative
                seed = sum(str(path).encode("utf-8"))
                pixels = np.arange(sample.history_frame_height * sample.history_frame_width * 3, dtype=np.int32)
                image = ((pixels * 37 + seed) % 256).astype(np.uint8).reshape(
                    sample.history_frame_height, sample.history_frame_width, 3)
                image.flags.writeable = False
                images[path] = image
    return images


def _single_source_oracle(samples, images, start):
    if not any(s.history_frame_count for s in samples):
        return None, None
    slots = max(s.history_frame_count - start for s in samples)
    if slots <= 0:
        return None, None
    clips = np.zeros((len(samples), slots, 6,
                      samples[0].history_frame_height // 2, samples[0].history_frame_width // 2), dtype=np.uint8)
    indices = np.zeros((len(samples), slots), dtype=np.int64)
    for batch, sample in enumerate(samples):
        for slot, entry in enumerate(sessions.history_visual_entries_from_offset(sample.history_state, start)):
            source = images[sample.turn.session_dir / entry.frame_pair[0]]
            clips[batch, slot] = rgb_to_yuv420_6ch(source)
            indices[batch, slot] = entry.frame_index
    return torch.from_numpy(clips), torch.from_numpy(indices)


def _run(monkeypatch, samples, *, start=0):
    images = _images(samples)
    untouched = {path: array.copy() for path, array in images.items()}
    oracle = _single_source_oracle(samples, images, start)
    calls = []
    decoded = []

    def load(path, *, height, width):
        decoded.append((path, height, width))
        assert images[path].shape == (height, width, 3)
        assert not images[path].flags.writeable
        return images[path]

    def convert(rgb):
        calls.append(int(rgb[0, 0, 0]))
        return rgb_to_yuv420_6ch(rgb)

    monkeypatch.setattr(sessions, "load_history_rgb", load)
    monkeypatch.setattr(sessions, "rgb_to_yuv420_6ch", convert)
    fingerprints = [sample.history_state.content_fingerprint for sample in samples]
    actual = sessions.build_history_batch_tensors(samples, loaded_history_start=start)
    for expected, result in zip(oracle, actual, strict=True):
        if expected is None:
            assert result is None
        else:
            assert torch.equal(result, expected)
            assert result.dtype == expected.dtype
    assert fingerprints == [sample.history_state.content_fingerprint for sample in samples]
    assert all(np.array_equal(images[path], original) and not images[path].flags.writeable
               for path, original in untouched.items())
    assert len(decoded) == len(calls)  # no additional RGB cache was introduced
    return actual, calls


@pytest.mark.parametrize(("pairs", "expected_conversions"), [
    ([(0, 1), (1, 2), (2, 3), (3, 4)], 4),
    ([(0, 0), (0, 1), (1, 2), (2, 3)], 3),
    ([(0, 3), (3, 8), (8, 11)], 3),
    ([(0, 3), (8, 11), (14, 16)], 3),
    ([(4, 4), (4, 4)], 1),
    ([(0, 1), (1, 2), (0, 1), (2, 3)], 3),
    ([(0, 1), (2, 3), (0, 4)], 2),  # same A is reusable even with a different archived B
])
def test_single_source_bytes_and_indices_match_converter_with_expected_callcount(
    tmp_path, monkeypatch, pairs, expected_conversions,
):
    _, calls = _run(monkeypatch, [_sample(tmp_path / "session", pairs)])
    assert len(calls) == expected_conversions


@pytest.mark.parametrize("start", [0, 1, 2])
def test_b2_pair_reuse_padding_and_loaded_history_offset_remain_exact(tmp_path, monkeypatch, start):
    pairs = [(0, 0), (0, 1), (1, 2), (2, 3)]
    samples = [_sample(tmp_path / "session", pairs[:2]), _sample(tmp_path / "session", pairs)]
    (clips, indices), calls = _run(monkeypatch, samples, start=start)
    assert clips is not None and indices is not None
    first_slots = max(0, 2 - start)
    assert torch.count_nonzero(clips[0, first_slots:]).item() == 0
    assert torch.count_nonzero(indices[0, first_slots:]).item() == 0
    assert len(calls) == (3 if start < 2 else 2)


def test_identical_relative_paths_from_different_sessions_are_not_reused(tmp_path, monkeypatch):
    samples = [_sample(tmp_path / name, [(0, 1)]) for name in ("session_a", "session_b")]
    (clips, _), calls = _run(monkeypatch, samples)
    assert len(calls) == 2
    assert not torch.equal(clips[0], clips[1])


def test_cache_is_local_to_each_batch_call(tmp_path, monkeypatch):
    samples = [_sample(tmp_path / "session", [(0, 1), (1, 2)])]
    _, first = _run(monkeypatch, samples)
    _, second = _run(monkeypatch, samples)
    assert len(first) == len(second) == 2


def test_completed_result_pixels_are_never_loaded_or_mixed_into_source_token(tmp_path, monkeypatch):
    sample = _sample(tmp_path, [(0, 99), (1, 100)])
    source = {tmp_path/f"f{i}.png": np.full((4,6,3), value, dtype=np.uint8)
              for i, value in ((0,30), (1,80))}
    loaded = []
    def load(path, **kwargs):
        loaded.append(path)
        # No result B pixel file is present in this pixel loader.
        return source[path]
    monkeypatch.setattr(sessions, "load_history_rgb", load)
    clips, indices = sessions.build_history_batch_tensors((sample,), loaded_history_start=0)
    assert clips.shape == (1,2,6,2,3)
    assert loaded == [tmp_path/"f0.png", tmp_path/"f1.png"]
    np.testing.assert_array_equal(clips[0,0].numpy(), rgb_to_yuv420_6ch(source[tmp_path/"f0.png"]))
    assert indices.tolist() == [[100,103]]


@pytest.mark.parametrize("sizes", [((4, 6), (6, 6)), ((4, 6), (4, 8))])
def test_mixed_history_dimensions_still_rejected(tmp_path, monkeypatch, sizes):
    samples = [_sample(tmp_path / f"session_{i}", [(0, 1)], height=shape[0], width=shape[1])
               for i, shape in enumerate(sizes)]
    images = _images(samples)
    monkeypatch.setattr(sessions, "load_history_rgb", lambda path, **kwargs: images[path])
    with pytest.raises(ValueError, match="dimensions must be identical"):
        sessions.build_history_batch_tensors(samples, loaded_history_start=0)


@pytest.mark.parametrize("count", [8, 80])
def test_yuv_arrays_and_cache_size_never_exceed_two_and_release_without_gc(tmp_path, monkeypatch, count):
    samples = [_sample(tmp_path / "session", [(i, i + 1) for i in range(count)])]
    images = _images(samples)
    monkeypatch.setattr(sessions, "load_history_rgb", lambda path, **kwargs: images[path])
    weak_arrays = []
    peak_live = 0
    peak_size = 0

    class TrackingOrderedDict(OrderedDict):
        def __setitem__(self, key, value):
            nonlocal peak_size
            super().__setitem__(key, value)
            peak_size = max(peak_size, len(self))
            assert len(self) <= 2

    def convert(rgb):
        nonlocal peak_live
        result = rgb_to_yuv420_6ch(rgb)
        weak_arrays.append(weakref.ref(result))
        peak_live = max(peak_live, sum(reference() is not None for reference in weak_arrays))
        assert peak_live <= 2  # includes new result, not just dict entries
        return result

    monkeypatch.setattr(sessions, "OrderedDict", TrackingOrderedDict)
    monkeypatch.setattr(sessions, "rgb_to_yuv420_6ch", convert)
    originally_enabled = gc.isenabled()
    gc.disable()
    try:
        clips, indices = sessions.build_history_batch_tensors(samples, loaded_history_start=0)
        assert len(weak_arrays) == count
        assert peak_live == peak_size == 2
        assert all(reference() is None for reference in weak_arrays)
        assert clips.shape[1] == indices.shape[1] == count
    finally:
        if originally_enabled:
            gc.enable()


@pytest.mark.parametrize("pairs, start", [([], 0), ([(0, 1)], 1)])
def test_no_unloaded_history_does_not_decode_or_convert(tmp_path, monkeypatch, pairs, start):
    result, calls = _run(monkeypatch, [_sample(tmp_path / "session", pairs)], start=start)
    assert result == (None, None) and calls == []


@pytest.mark.parametrize("start", [0, 2])
def test_parallel_unique_source_load_and_alias_slots(tmp_path, monkeypatch, start):
    monkeypatch.setenv("GUIPILOT_HISTORY_DECODE_WORKERS","4")
    pairs = [(i, i+40) for i in (1,2,2,3,4,2,5,6)]
    samples = [_sample(tmp_path/"a", pairs[:6], height=256, width=256),
               _sample(tmp_path/"a", pairs, height=256, width=256),
               _sample(tmp_path/"b", pairs[1:], height=256, width=256)]
    _, calls = _run(monkeypatch, samples, start=start)
    assert len(calls) == len(set(p[0] for p in pairs[start:])) + len(set(p[0] for p in pairs[1+start:]))


def test_parallel_loader_joins_all_workers_before_error(tmp_path, monkeypatch):
    import threading
    monkeypatch.setenv("GUIPILOT_HISTORY_DECODE_WORKERS","4")
    samples = [_sample(tmp_path, [(i, i+20) for i in range(12)], height=256, width=256)]
    def fail(path, **kwargs):
        if path.name == "f1.png":
            raise OSError("failed history image")
        return np.zeros((256,256,3), dtype=np.uint8)
    monkeypatch.setattr(sessions, "load_history_rgb", fail)
    with pytest.raises(OSError, match="failed history image"):
        sessions.build_history_batch_tensors(samples, loaded_history_start=0)
    assert not any(t.name.startswith("history-rgb") for t in threading.enumerate())
