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
def test_range_uses_actual_image_not_action_source_or_planned_cutoff(tmp_path, width):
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
    assert a.context_only and a.image_timestamp_us == 1495000 and not a.subtask_intent
    assert b.loss_enabled and not b.history_break and a.executed_history_ids
    session["supervision_ranges_us"] = [{"start_us": 1, "end_us": 1495000, "mode": "exclude"},
                                         {"start_us": 1495001, "end_us": 2660000, "mode": "exclude"}]
    assert all(row.loss_enabled for row in build_window_samples(
        session, tmp_path, steps=steps, events=events, window_ms=width))
    invalid = replace(a, context_only=False, loss_enabled=False, skip_reason="缺少画面")
    session["supervision_ranges_us"] = [{"start_us": 0, "end_us": 2000000, "mode": "include"}]
    assert project_window_annotations((invalid,), session) == (invalid,)


def test_selection_includes_in_between_timestamps_but_not_future_appends():
    state = SimpleNamespace(steps=[_step(0, 10), _step(1, 200), _step(2, 400)], decision_projection=None)
    def picture(t, path):
        return SimpleNamespace(image_timestamp_us=t, image_path=path)
    rows = [picture(10, state.steps[0]["frame"]["path"]), picture(40, "p"), picture(40, "p"),
            picture(99, "p"), picture(None, "")]
    gallery = ReviewTimeline(state, rows)
    assert gallery.times == (10, 40, 99, 200, 400)
    assert gallery.by_group == {0: 0, 1: 1, 2: 1, 3: 2}
    assert gallery.cards[1].raw_step is None and gallery.cards[1].groups == (1, 2)
    assert gallery.selected_spans({1, 2, 4}) == [(40, 200), (400, 401)]
    assert gallery.selected_spans({0, 1, 2, 3, 4}) == [(10, 401)]
