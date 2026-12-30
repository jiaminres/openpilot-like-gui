from __future__ import annotations

from dataclasses import replace
import random
from types import SimpleNamespace

import pytest

from guipilot.recorder.review_timeline import ReviewTimeline
from guipilot.recorder.review_player import _nav_art
from guipilot.supervision_ranges import CaptureSupervision
from guipilot.window_samples import build_window_samples, project_window_annotations
from tests.test_window_samples import _event, _session, _step


def test_player_controls_are_antialiased_and_distinct_when_hovered():
    for size in (40, 56):
        normal = _nav_art(size, 1)
        assert normal.size == (size, size)
        assert normal.getpixel((0, 0))[-1] == 0
        assert len(set(normal.getchannel("A").getdata())) > 20
        assert normal.tobytes() != _nav_art(size, 1, True).tobytes()
        assert normal.tobytes() != _nav_art(size, -1).tobytes()


def test_overlaps_have_explicit_last_write_semantics_and_do_not_grow_unbounded():
    rng = random.Random(351)
    policy = CaptureSupervision({})
    expected = [None] * 50
    for _ in range(100):
        spans = [sorted(rng.sample(range(51), 2)) for _ in range(rng.randint(1, 4))]
        mode = rng.choice(("include", "exclude"))
        for start, end in spans:
            expected[start:end] = [mode] * (end-start)
        updated = policy.paint(spans, mode)
        policy = CaptureSupervision({"supervision_ranges_us": updated})
        assert [policy.at(i) for i in range(50)] == expected
        assert policy.paint(spans, mode) == updated
        assert policy.at(50) is policy.at(None) is None
        assert all(a["mode"] != b["mode"] or a["end_us"] < b["start_us"]
                   for a, b in zip(updated, updated[1:]))


@pytest.mark.parametrize("bad", [
    None, {}, [{"start_us": 1, "end_us": 1, "mode": "exclude"}],
    [{"start_us": True, "end_us": 3, "mode": "include"}],
    [{"start_us": 0, "end_us": 10, "mode": "inherit"}],
    [{"start_us": 0, "end_us": 4, "mode": "exclude"}, {"start_us": 2, "end_us": 5, "mode": "include"}],
])
def test_invalid_time_ranges_are_rejected(bad):
    with pytest.raises(ValueError):
        CaptureSupervision({"supervision_ranges_us": bad})


@pytest.mark.parametrize("width", [500, 750, 1000])
def test_range_uses_event_not_image_or_planned_cutoff(tmp_path, width):
    events = [_event(0, 50000, wheel=1), _event(1, 1820000, "KEY_A"), _event(2, 3000000)]
    events[1]["prediction_observation"] = dict(
        sample_us=1500000, capture_ended_us=1495000, observation_timestamp_us=1495000,
        frame=dict(path="predictions/event_00000001.png", width=16, height=8))
    steps = [_step(0, 0), _step(1, 1450000), _step(2, 2660000)]
    session = _session((0, 3, 0, 3, 3300000))
    session["frame_intent_overrides"] = {"1": {"mode": "text", "text": "旧帧意图"}}
    session["supervision_ranges_us"] = [{"start_us": 1495000, "end_us": 1495001, "mode": "exclude"}]
    cold, a, b = build_window_samples(session, tmp_path, steps=steps, events=events, window_ms=width)
    assert cold.loss_enabled and not cold.prefix_ids
    assert a.loss_enabled and a.image_timestamp_us == 1450000 and not a.subtask_intent
    assert b.loss_enabled and not b.history_break and a.executed_history_ids
    session["supervision_ranges_us"] = [{"start_us": 1820000, "end_us": 1820001, "mode": "exclude"}]
    assert [row.context_only for row in build_window_samples(
        session, tmp_path, steps=steps, events=events, window_ms=width)] == [False, True, False]
    invalid = replace(a, context_only=False, loss_enabled=False, skip_reason="缺少画面")
    session["supervision_ranges_us"] = [{"start_us": 0, "end_us": 2000000, "mode": "include"}]
    assert project_window_annotations((invalid,), session) == (invalid,)


def test_gallery_keeps_raw_order_and_selects_only_actual_starts_or_individual_edges():
    state = SimpleNamespace(steps=[_step(0, 10), _step(1, 200), _step(2, 400)],
                            decision_projection=None, decision_by_source={})
    # A training draw can reuse the first image or use an image not in the gallery.
    # Only groups 1 and 2 actually start on the same raw step.
    def picture(step, start, end, path):
        return SimpleNamespace(annotation_step=step, image_timestamp_us=10, image_path=path,
                               target_start_us=start, target_end_us=end)
    rows = [picture(0, 1010, 1200, "p"), picture(1, 1200, 1300, "p"), picture(1, 1300, 1600, "other")]
    for s in state.steps:
        s["input_observation"]["event_timestamp_us"] = s["input_observation"]["capture_ended_us"]+1000
    gallery = ReviewTimeline(state, rows)
    assert gallery.times == (10, 200, 400)
    assert [c.path for c in gallery.cards] == [s["frame"]["path"] for s in state.steps]
    assert gallery.by_group == {0: 0, 1: 1, 2: 1}
    assert gallery.cards[1].raw_step == 1 and gallery.cards[1].groups == (1, 2)
    assert gallery.cards[2].groups == ()
    assert gallery.selected_spans({2}) == [(1400, 1401)]
    assert gallery.selected_spans({0, 2}) == [(1010, 1200), (1400, 1401)]
    assert gallery.selected_spans({0, 1, 2}) == [(1010, 1600)]
    assert list(gallery.groups_in_spans(gallery.selected_spans({2}))) == [2]
