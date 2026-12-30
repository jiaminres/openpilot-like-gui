"""Edge groups, independent event timeline and causal label boundaries."""
import subprocess
import sys

import pytest

from guipilot.window_actions import WINDOW_END_ID, WindowState, decode_window_actions
from guipilot.window_samples import build_window_samples, executed_between_observations


def _state(keys=(), *, x=0, buttons=(), wheel=0, focus=True):
    return dict(keys_down=list(keys), mouse_buttons_down=list(buttons),
                cursor=dict(x=x, y=0, reference_width=1500, reference_height=1500),
                wheel_delta=dict(dx=0, dy=wheel), focus=dict(focused=focus))


def _step(index, us, state=None, *, role="event_primary", available=None):
    return dict(step_index=index, timestamp_ms=us//1000, input_state=state or _state(),
                input_observation=dict(strategy=role, capture_ended_us=us,
                                       input_sample_timestamp_us=us if available is None else available),
                frame=dict(path=f"frames/frame_{index:06d}.png", width=16, height=8))


def _event(i, us, *keys, **kwargs):
    return dict(event_index=i, timestamp_us=us, timestamp_ms=us//1000,
                input_state=_state(keys, **kwargs))


def _session(*spans):
    recorder = {"recording_segments": [dict(start_step=a, end_step=b, start_event=c,
                                            end_event=d, end_us=end, history_break=True) for a, b, c, d, end in spans]}
    return dict(session=dict(recorder=recorder),
                task_segments=[dict(start_step=0, end_step=spans[-1][1] if spans else None,
                                    task_id="a", user_instruction="测试")])


def _decode(row):
    assert row.target_ids[-1] == WINDOW_END_ID and "<|im_end|>" not in row.target_text
    assert len(row.coordinate_mask) == len(row.target_ids) and not row.coordinate_mask[-1]
    groups = decode_window_actions(row.target_ids, initial_state=row.initial_state)
    assert groups[-1].state == WindowState.from_input(row.final_state)
    return [event for group in groups for event in group.events]


@pytest.mark.parametrize("note", ["<think>避开障碍</think>", "<think>目标已经靠近</think> 开始下一步", "", "打开列表"])
def test_child_boundary_looks_back_across_previous_task_without_replaying_prefix(tmp_path, note):
    doc = _session((0, 4, 0, 4, 2_300_000))
    doc["task_segments"] = [
        dict(start_step=0, end_step=2, task_id="a", user_instruction="长指令", is_parent=True),
        dict(start_step=2, end_step=4, task_id="b", user_instruction=note)]
    steps = [_step(i, t) for i, t in enumerate((0, 720_000, 980_000, 1_580_000))]
    events = [_event(0, 400_000, "KEY_A"), _event(1, 770_000, "KEY_A", x=750),
              _event(2, 1_000_000, x=750), _event(3, 1_600_000, "KEY_B", x=750)]
    events[2]["prediction_observation"] = dict(sample_us=680_000, capture_ended_us=674_000,
                                                frame=dict(path="pred.png", width=16, height=8))
    a, b, c = build_window_samples(doc, tmp_path, steps=steps, events=events)
    assert b.observation_us == 770_000 and b.image_path == steps[1]["frame"]["path"] and b.actual_lead_ms == 230
    assert b.source_step == 1 and b.annotation_step == 2 and b.task_id == "b" and b.parent_task_id == "a"
    assert b.queued_events == (events[1],) and b.target_events == (events[2],)
    assert b.subtask_intent == (note or None) and c.subtask_intent is None
    assert not b.history_break and " [500,0]" in b.prefix_text
    assert [e.kind for e in _decode(b)] == ["key_up"]
    closed = decode_window_actions((*a.executed_history_ids, WINDOW_END_ID), initial_state=a.source_state)
    assert [e.kind for g in closed for e in g.events] == ["key_down"]


def test_executed_history_promotes_only_observed_actions_at_microsecond_boundary(tmp_path):
    # Cold start at 1 ms, next actual observation at 501 ms; no edge in the final look-back.
    events = [_event(0, 1000, "KEY_A"), _event(1, 501000),
              _event(2, 820999, "KEY_B"), _event(3, 821000),
              _event(4, 1321000, "KEY_C")]
    a,b,c = build_window_samples(_session((0,1,0,5,1400000)),tmp_path,
                                  steps=[_step(0,0)],events=events)
    def archived(prev,cur):
        ids = executed_between_observations(prev,cur)
        groups = decode_window_actions((*ids, WINDOW_END_ID),initial_state=prev.source_state)
        assert sum(g.duration_ms for g in groups)==(cur.observation_us-prev.observation_us)//1000
        assert groups[-1].state == WindowState.from_input(cur.source_state)
        return [(e.kind,e.value) for g in groups for e in g.events]
    assert archived(a,b)==[("key_down","A")]
    assert [v["timestamp_us"] for v in b.queued_events]==[501000,820999]
    assert b.target_events[0]["timestamp_us"]==821000
    assert archived(b,c)==[("key_up","A"),("key_down","B"),("key_up","B")]
    with pytest.raises(ValueError):
        executed_between_observations(a,c)


def test_assistant_prefill_has_exact_timing_and_no_separator_or_eos(tmp_path):
    events = [_event(0, 1000, "KEY_SPACE"), _event(1, 524000),
              _event(2, 821000, "KEY_ESC"), _event(3, 896000)]
    first, second = build_window_samples(_session((0, 1, 0, 4, 1100000)), tmp_path,
                                         steps=[_step(0,0)], events=events)
    assert not first.prefix_ids and not first.prefix_text and first.duration_ms == 820
    assert second.prefix_text == " space9 Hold快 Hold伍" and second.actual_lead_ms == 297
    assert WINDOW_END_ID not in second.prefix_ids and 113165 not in second.prefix_ids
    combined = decode_window_actions(second.prefix_ids + second.target_ids, initial_state=second.source_state)
    assert [(e.offset_ms, e.kind, e.value) for g in combined for e in g.events] == [
        (0, "key_up", "SPACE"), (297, "key_down", "ESC"), (372, "key_up", "ESC")]
    assert second.target_text.startswith(" Esc3")


def test_half_open_us_boundaries_separate_queued_and_label_and_do_not_leak(tmp_path):
    steps = [_step(0, 0)]
    events = [_event(0, 2000, wheel=1), _event(1, 502000, x=40), _event(2, 821999, x=60),
              _event(3, 822000, "KEY_A", x=60), _event(4, 1321999, "KEY_C", x=60),
              _event(5, 1322000, x=60)]
    session = _session((0, 1, 0, 6, 1322200))
    cold, first, second = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert (first.observation_us, first.target_start_us, first.target_end_us) == (502000, 822000, 1322000)
    assert first.source_state["cursor"]["x"] == 0
    assert first.initial_state["cursor"]["x"] == 60
    assert first.final_state["keys_down"] == ["KEY_C"]
    assert "+319.999ms" in first.queued_text
    assert "C" not in first.initial_state_text + first.queued_text
    assert [e["event_index"] for e in first.queued_events] == [1, 2]
    assert [e["event_index"] for e in first.target_events] == [3, 4]
    assert [e["event_index"] for e in second.queued_events] == [4]
    assert [e["event_index"] for e in second.target_events] == [5]
    assert [(e.kind, e.value) for e in _decode(first)] == [("key_down", "A"), ("key_up", "A"), ("key_down", "C")]
    assert [(e.kind, e.value) for e in _decode(second)] == [("key_up", "C")]
    assert second.duration_ms == 1 and second.target_end_us == 1322200
    assert second.initial_state == first.final_state and not second.history_break


@pytest.mark.parametrize("ms", [500, 750, 1000])
@pytest.mark.parametrize("hold", [3000, 5000])
def test_long_hold_and_short_last_release_are_two_real_examples(tmp_path, ms, hold):
    start, end = 100000, 100000 + hold * 1000
    events = [_event(0, start, "KEY_A"), _event(1, start+800000, "KEY_A"), _event(2, end)]
    first, last = build_window_samples(_session((0, 1, 0, 3, end+3000)), tmp_path,
                                       steps=[_step(0, 1000, available=2000)], events=events, window_ms=ms)
    assert not first.warmup and first.actual_lead_us == 0 and first.observation_us == start
    assert not first.prefix_ids and first.image_age_us == 99000 and first.duration_ms == hold
    assert first.loss_enabled and first.history_break and last.loss_enabled and not last.history_break
    assert first.source_step == last.source_step and first.window_id != last.window_id
    assert first.window_ms == last.window_ms == ms
    assert not last.warmup and last.actual_lead_ms == 0 and not last.prefix_ids and last.duration_ms == 3
    assert [e.kind for e in _decode(first)] == ["key_down"] and [e.kind for e in _decode(last)] == ["key_up"]
    for row in (first, last):
        groups = decode_window_actions(row.target_ids, initial_state=row.initial_state)
        assert sum(group.duration_ms for group in groups) == row.duration_ms


def test_idle_auto_repeat_never_creates_motion_or_input_edges(tmp_path):
    start = _state(("KEY_A",), buttons=("MOUSE_LEFT",))
    events = [_event(i, 700000*i, "KEY_A", buttons=("MOUSE_LEFT",)) for i in range(6)]
    assert not build_window_samples(_session((0, 1, 0, 6, 5000000)), tmp_path,
                                    steps=[_step(0, 0, start)], events=events)


def test_width_changes_merge_threshold_not_a_periodic_sampling_grid(tmp_path):
    events = [_event(0, 400000, "KEY_A"), _event(1, 850000), _event(2, 1100000, "KEY_D"),
              _event(3, 1400000), _event(4, 2430000, wheel=1)]
    session = _session((0, 1, 0, 5, 2470000))
    for width, starts in ((500, [400, 1400, 2430]), (750, [400, 2430]), (1000, [400, 2430])):
        rows = build_window_samples(session, tmp_path, window_ms=width, steps=[_step(0, 0)], events=events)
        assert [r.target_start_us // 1000 for r in rows] == starts
        assert [r.target_end_us // 1000 for r in rows] == [*starts[1:], 2470]
        assert [e["event_index"] for r in rows for e in r.target_events] == list(range(5))
        assert [e.kind for e in _decode(rows[-1])] == ["absolute", "wheel"]


def test_last_available_picture_not_future_or_delayed_input_sample(tmp_path):
    steps = [_step(0, 0), _step(1, 481000), _step(2, 496000, available=501001),
             _step(3, 502000), _step(4, 1001000)]
    events = [_event(0, 1000, wheel=1), _event(1, 821000, "KEY_D"), _event(2, 1321000)]
    cold, *rows = build_window_samples(_session((0, 5, 0, 3, 1821000)), tmp_path, steps=steps, events=events)
    assert cold.source_step == 0 and cold.actual_lead_ms == 0
    assert [(r.source_step, r.image_age_us) for r in rows] == [(3, 319000), (4, 320000)]
    assert rows[0].image_path == "frames/frame_000003.png"


def test_drag_switch_hides_silent_path_but_keeps_it_as_history(tmp_path):
    events = [_event(0, 500000, buttons=("MOUSE_LEFT",)),
              dict(_event(1, 600000, x=120, buttons=("MOUSE_LEFT",)), context_only=True),
              dict(_event(2, 660000, x=300, buttons=("MOUSE_LEFT",)), context_only=True),
              _event(3, 800000, x=300)]
    press, drag, release = build_window_samples(
        _session((0, 1, 0, 4, 1000000)), tmp_path, steps=[_step(0, 0)], events=events)
    assert [e.kind for e in _decode(press)] == ["absolute", "button_down"] and press.loss_enabled
    assert [e.kind for e in _decode(drag)] == ["absolute", "absolute"] and drag.context_only
    assert [e.kind for e in _decode(release)] == ["button_up"] and release.loss_enabled
    assert not release.history_break and release.queued_events == tuple(events[:3])
    assert sum(press.coordinate_mask) == 5 and not any(release.coordinate_mask)
    assert sum(drag.coordinate_mask) == 13


def test_silent_same_timestamp_never_leaks_and_invalid_picture_still_breaks_history(tmp_path):
    events = [_event(0, 320000, "KEY_A"),
              dict(_event(1, 320000, "KEY_A", "KEY_B"), context_only=True),
              _event(2, 920000)]
    mixed, resumed = build_window_samples(
        _session((0, 1, 0, 3, 1200000)), tmp_path, steps=[_step(0, 0)], events=events)
    assert mixed.context_only and not mixed.loss_enabled and len(mixed.target_events) == 2
    assert not resumed.history_break and resumed.loss_enabled
    bad, resumed = build_window_samples(_session((0, 1, 0, 3, 1200000)), tmp_path,
                                        steps=[_step(0, 320000)], events=events)
    assert not bad.keep_in_context and not bad.context_only and bad.skip_reason
    assert resumed.loss_enabled and resumed.history_break


def test_first_unobserved_edge_is_audit_only_and_cannot_absorb_recovery(tmp_path):
    events = [_event(0, 0, "KEY_A"), _event(1, 390000)]
    first, next_row = build_window_samples(_session((0, 1, 0, 2, 400000)), tmp_path,
                                           steps=[_step(0, 0)], events=events)
    assert not first.loss_enabled and not first.image_path and first.image_age_us is None
    assert "预热" in first.skip_reason and first.duration_ms == 390
    assert next_row.history_break and next_row.loss_enabled
    assert _decode(next_row)[0].kind == "key_up"


def test_drag_continues_after_merge_interval_and_preserves_one_shot_wheel(tmp_path):
    events = [_event(0, 320000, buttons=("MOUSE_LEFT",)),
              _event(1, 330000, x=100, buttons=("MOUSE_LEFT",)),
              _event(2, 345000, x=200, buttons=("MOUSE_LEFT",), wheel=1),
              _event(3, 2100000, x=300, buttons=("MOUSE_LEFT",)),
              _event(4, 2990000, "KEY_A", x=300), _event(5, 2990000, x=300)]
    session = _session((0, 1, 0, 6, 3200000))
    row, middle, released = build_window_samples(session, tmp_path, steps=[_step(0, 0)], events=events)
    move = "absolute"
    decoded = _decode(row) + _decode(middle)
    assert middle.target_start_us == 2100000 and middle.actual_lead_ms == released.actual_lead_ms == 0
    assert [e.kind for e in decoded if e.kind != move] == ["button_down", "wheel"]
    assert [e.kind for e in _decode(released)] == ["key_down", "button_up", "key_up"]
    assert [e.value for e in decoded if e.kind == move] == (
        [(0, 0), (67, 0), (133, 0), (200, 0)])
    assert sum(middle.coordinate_mask) == 7 and row.duration_ms + middle.duration_ms == 2670
    assert not released.final_state["mouse_buttons_down"]
    assert "[200,0]" in released.initial_state_text


def test_no_event_log_does_not_invent_actions_from_picture_state(tmp_path):
    steps = [_step(i, us, _state(keys))
             for i, (us, keys) in enumerate([(0, ("KEY_A",)), (320000, ("KEY_A",)), (420000, ()), (820000, ())])]
    assert not build_window_samples(_session((0, 4, 0, 0, 820000)), tmp_path, steps=steps, events=[])


@pytest.mark.parametrize("ms", [500, 750, 1000])
@pytest.mark.parametrize("silent", [False, True])
def test_pause_tick_release_in_single_edge_span_is_archived_once(tmp_path, ms, silent):
    # Like session8: the entire middle span is one DOWN-arrow release at pause.
    # The following span starts less than 1 ms later, with its own real image.
    session = _session((0, 1, 0, 1, 150000), (1, 2, 1, 2, 300000), (2, 3, 2, 3, 320000))
    spans = session["session"]["recorder"]["recording_segments"]
    spans[1]["history_break"] = spans[2]["history_break"] = False
    steps = [_step(0, 0), _step(1, 294526, _state(("KEY_DOWN",))), _step(2, 300001)]
    events = [_event(0, 100000, "KEY_DOWN"), dict(_event(1, 300000), context_only=silent),
              _event(2, 300002, "KEY_G")]
    first, release, resumed = build_window_samples(session, tmp_path, steps=steps, events=events, window_ms=ms)
    assert first.history_break and not release.history_break and not resumed.history_break
    assert release.continued_history and resumed.continued_history
    assert release.target_events == (events[1],) and resumed.target_events == (events[2],)
    assert release.image_age_us == 5474 and release.duration_ms == 1
    assert release.loss_enabled is not silent and release.context_only is silent
    assert release.target_text == " down壹" and release.executed_history_ids == release.target_ids[:-1]
    assert not release.prefix_ids and not resumed.prefix_ids
    assert release.target_end_us <= resumed.observation_us
    assert spans[1]["end_us"] == events[1]["timestamp_us"] == 300000


@pytest.mark.parametrize("kind", ["key", "button", "wheel", "move"])
def test_last_edge_in_dense_group_survives_stop_and_matches_history(tmp_path, kind):
    session = _session((0, 1, 0, 2, 180000), (1, 2, 2, 3, 500000))
    session["session"]["recorder"]["recording_segments"][1]["history_break"] = False
    steps = [_step(0, 5000), _step(1, 230000)]
    tail = {"key": _event(1, 180000), "button": _event(1, 180000, "KEY_A", buttons=("MOUSE_LEFT",)),
            "wheel": _event(1, 180000, "KEY_A", wheel=1), "move": _event(1, 180000, "KEY_A", x=60)}
    events = [_event(0, 100000, "KEY_A"), tail[kind], _event(2, 320000, "KEY_B")]
    row, after = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert [e["event_index"] for e in row.target_events] == [0, 1]
    assert after.continued_history and not after.history_break
    expected = {"key": "key_up", "button": "button_down", "wheel": "wheel", "move": "absolute"}
    assert _decode(row)[-1].kind == expected[kind]
    groups = decode_window_actions((*row.executed_history_ids, WINDOW_END_ID), initial_state=row.source_state)
    assert [e.kind for g in groups for e in g.events] == [e.kind for e in _decode(row)]
    assert groups[-1].state == WindowState.from_input(tail[kind]["input_state"])


def test_unsealed_or_corrupt_tail_never_receives_a_synthetic_end(tmp_path):
    steps = [_step(0, 0), _step(1, 100000, _state(("KEY_A",)))]
    events = [_event(0, 10000, "KEY_A"), _event(1, 100000)]
    row, = build_window_samples(_session(), tmp_path, steps=steps, events=events)
    assert row.history_break and "缺少录制结束记录" in row.history_reason
    assert row.target_end_us == 100000 and row.target_events == (events[0],)
    with pytest.raises(ValueError, match="before its last event"):
        build_window_samples(_session((0, 2, 0, 2, 99999)), tmp_path, steps=steps, events=events)


@pytest.mark.parametrize("reset_at", [None, 1, 2])
def test_empty_linked_spans_preserve_history_and_pass_on_explicit_reset(tmp_path, reset_at):
    # No image for the release, then a focus-only change with no action group.
    session = _session((0, 1, 0, 1, 50000), (1, 1, 1, 2, 90000),
                       (1, 2, 2, 3, 110000), (2, 3, 3, 4, 200000))
    spans = session["session"]["recorder"]["recording_segments"]
    for index, span in enumerate(spans[1:], 1):
        span["history_break"] = index == reset_at
    steps = [_step(0, 0), _step(1, 95000), _step(2, 115000, _state(("KEY_DOWN",)))]
    events = [_event(0, 10000, "KEY_A"), _event(1, 90000), _event(2, 100000, focus=False),
              _event(3, 120000, "KEY_DOWN", "KEY_G")]
    first, resumed = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert first.target_end_us == 50000 and first.target_events == (events[0],)
    assert resumed.initial_state["keys_down"] == ["KEY_DOWN"]
    assert not resumed.prefix_ids and not resumed.queued_events
    assert [(e.kind, e.value) for e in _decode(resumed)] == [("key_down", "G")]
    if reset_at is None:
        assert resumed.continued_history and not resumed.history_break and not resumed.history_reason
        # History encodes the exact stop, whereas the prediction may round its last hold.
        archived = decode_window_actions((*first.executed_history_ids, WINDOW_END_ID),
                                         initial_state=first.source_state)
        assert sum(group.duration_ms for group in archived) == 40
        assert [(e.kind, e.value) for g in archived for e in g.events] == [("key_down", "A")]
    else:
        assert resumed.history_break and not resumed.continued_history and not first.executed_history_ids
        assert resumed.history_reason == "录制段指定重置"


def test_boundaries_never_mix_task_focus_exclusion_or_next_recording(tmp_path):
    steps = [_step(i, us) for i, us in enumerate([0, 820000, 1500000, 1800000, 2600000, 4500000])]
    events = [_event(0, 320000, "KEY_A"), _event(1, 1000000), _event(2, 1250000, "KEY_B"),
              _event(3, 1670000), _event(4, 2410000, "KEY_C", focus=False), _event(5, 2430000),
              _event(6, 3120000, "KEY_D"), _event(7, 4840000, "KEY_E")]
    session = _session((0, 5, 0, 7, 3320000), (5, 6, 7, 8, 5320000))
    session["task_segments"][0]["end_step"] = 1
    session["task_segments"].append(dict(start_step=1, end_step=6, task_id="b", user_instruction="第二"))
    session["frame_training_overrides"] = {"2": {"mode": "exclude"}}
    rows = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert [row.target_start_us for row in rows] == [320000, 1000000, 1670000, 2410000, 2430000, 3120000, 4840000]
    assert [r.target_end_us for r in rows[:3]] == [1000000, 1670000, 2410000]
    assert rows[0].task_id != rows[1].task_id and rows[1].observation_us == 1000000
    assert rows[1].image_timestamp_us == 820000 and not rows[1].prefix_ids
    assert rows[0].loss_enabled and rows[1].loss_enabled and not rows[1].history_break
    assert rows[2].context_only and not rows[2].history_break
    assert all(not r.keep_in_context for r in rows[3:5])
    assert all(r.loss_enabled and r.history_break for r in rows[5:])
    assert rows[-1].recording_segment_index == 1 and _decode(rows[-1])[0].value == "E"


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_new_task_restarts_prediction_not_history_even_for_identical_text(tmp_path, ms):
    start = 1_000_000
    end = start + (ms + 320) * 1000
    session = _session((0, 5, 0, 6, end+300000))
    session["task_segments"] = [dict(start_step=0, end_step=1, task_id="a", user_instruction=""),
                                dict(start_step=1, end_step=5, task_id="b", user_instruction="")]
    steps = [_step(0, 0), _step(1, 610000), _step(2, start-5800),
             _step(3, start-10, available=start), _step(4, end-330000)]
    events = [_event(0, 600000, "KEY_A"), _event(1, start),
              _event(2, start+ms*1000, "KEY_B"), _event(3, end-1),
              _event(4, end, "KEY_C"), _event(5, end+20000)]
    events[1]["prediction_observation"] = dict(sample_us=start-320000, capture_ended_us=start-320001,
                                                frame=dict(path="predictions/old.png", width=16, height=8))
    a, b, c = build_window_samples(session, tmp_path, window_ms=ms, steps=steps, events=events)
    assert a.target_end_us == b.observation_us == b.target_start_us == start
    assert b.source_step == b.annotation_step == 2 and b.image_timestamp_us == start-5800
    assert b.source_state == b.initial_state == a.final_state
    assert b.initial_state["keys_down"] == ["KEY_A"] and _decode(b)[0].kind == "key_up"
    assert not b.prefix_ids and not b.queued_events and not b.history_break and not b.warmup
    assert b.target_events == tuple(events[1:4]) and b.duration_ms == ms + 320
    assert c.target_start_us == end and c.actual_lead_ms == 320
    assert c.queued_events == tuple(events[2:4]) and c.prefix_ids and not c.history_break
    archived = decode_window_actions((*a.executed_history_ids, WINDOW_END_ID), initial_state=a.source_state)
    assert sum(g.duration_ms for g in archived) == 400
    assert [e.kind for g in archived for e in g.events] == ["key_down"]
    assert [e for row in (a, b, c) for e in row.target_events] == events


def test_pause_resets_sealed_timeline_and_cannot_borrow_a_tail(tmp_path):
    steps = [_step(i, us) for i, us in enumerate((0, 820000, 5000000, 5820000))]
    session = _session((0, 2, 0, 1, 820000), (2, 4, 1, 2, 5820000))
    session["pause_segments"] = [dict(resume_step=2)]
    rows = build_window_samples(session, tmp_path, steps=steps, events=[
        _event(0, 330000, "KEY_A"), _event(1, 5330000, "KEY_B")])
    assert [r.target_start_us for r in rows] == [330000, 5330000]
    assert [r.duration_ms for r in rows] == [490, 490]
    assert all(r.history_break for r in rows)
    assert _decode(rows[1])[0].value == "B"


def test_legacy_annotations_cannot_override_task_text_or_supply_intentions(tmp_path):
    steps = [_step(0, 0)]
    events = [_event(0, 10000, "KEY_A"), _event(1, 920000), _event(2, 1520000, "KEY_B"), _event(3, 2120000)]
    session = _session((0, 1, 0, 4, 2320000))
    rows = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert len({r.window_id for r in rows}) == 4 and all(r.window_id.startswith("edge-") for r in rows)
    session["window_annotations"] = {
        "w500-l320-s0-t0": {"mode": "exclude"},
        rows[0].window_id: {"intent": "打怪", "task": "清场"},
        rows[2].window_id: {"mode": "exclude"},
    }
    marked = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert marked[0].loss_enabled and marked[0].task_text == "测试" and not marked[0].subtask_intent
    assert "打怪" not in marked[0].initial_state_text + marked[0].queued_text + marked[0].target_text
    assert marked[1].task_text == "测试" and marked[1].subtask_intent is None
    assert not marked[1].history_break and not marked[2].loss_enabled
    assert marked[2].context_only and marked[2].keep_in_context and not marked[3].history_break
    wider = build_window_samples(session, tmp_path, window_ms=750, steps=steps, events=events)
    assert all(r.loss_enabled and not r.subtask_intent for r in wider)


def test_removed_prediction_assets_do_not_supply_an_observation(tmp_path):
    events = [_event(0, 1000, wheel=1), _event(1, 1820000, "KEY_A"), _event(2, 3000000)]
    events[1]["prediction_observation"] = dict(
        sample_us=1500000, capture_ended_us=1495000, observation_timestamp_us=1495000,
        frame=dict(path="predictions/event_00000000.png", width=16, height=8))
    steps = [_step(0, 0), _step(1, 1450000), _step(2, 2660000)]
    session = _session((0, 3, 0, 3, 3300000))
    cold, first, second = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert first.image_path == steps[1]["frame"]["path"] and first.observation_us == 1820000
    assert second.image_path == steps[-1]["frame"]["path"] and second.image_age_us == 340000
    assert not first.prefix_ids and not second.prefix_ids


def test_invalid_order_unknown_keys_and_unrepresentable_trajectory_never_silently_train(tmp_path):
    step = _step(0, 0)
    with pytest.raises(ValueError, match="倒序"):
        build_window_samples(_session(), tmp_path, steps=[step], events=[_event(0, 4), _event(1, 2)])
    with pytest.raises(ValueError, match="unsupported"):
        build_window_samples(_session((0, 1, 0, 1, 820000)), tmp_path, steps=[step],
                             events=[_event(0, 400000, "KEY_UNKNOWN")])
    events = [_event(i, 320000, "KEY_A", x=i*5) for i in range(100)]
    row, = build_window_samples(_session((0, 1, 0, 100, 321000)), tmp_path, steps=[step], events=events)
    assert row.loss_enabled and row.merged_pointer_points == 98
    assert len(row.target_events) == 100 and row.target_changes[0].kind == "absolute"
    assert row.target_changes[0].value == (round(495 * 1000/1500), 0)
    # A down/up pair on the same key is still two edges, not a pointer sample.
    events = [_event(0, 320000, "KEY_A"), _event(1, 320000)]
    row, = build_window_samples(_session((0, 1, 0, 2, 321000)), tmp_path, steps=[step], events=events)
    assert not row.loss_enabled and not row.target_ids and "无法完整编码" in row.skip_reason


def test_same_tick_motion_keeps_endpoint_button_edge_key_up_and_scroll_in_all_projections(tmp_path):
    from copy import deepcopy
    from guipilot.recorder.window_replay import WindowReplay
    from guipilot.window_actions import cursor_bins
    session = _session((0, 1, 0, 7, 1700000))
    events = [
        _event(0, 10000, "KEY_SPACE", x=100),
        _event(1, 610000, x=110),
        _event(2, 610000, x=145),
        _event(3, 610000, x=190, buttons=("MOUSE_LEFT",), wheel=1),
        _event(4, 610999, x=210, buttons=("MOUSE_LEFT",)),
        _event(5, 900000, x=210),
        _event(6, 1500000, "KEY_A", x=210),
    ]
    original = deepcopy(events)
    a, b, c = build_window_samples(session, tmp_path, steps=[_step(0, 0)], events=events)
    assert events == original and [a.history_break, b.history_break, c.history_break] == [True, False, False]
    assert a.merged_pointer_points == b.merged_pointer_points == 3
    assert all(r.loss_enabled for r in (a, b, c))
    assert len(b.queued_events) == 4
    replay = WindowReplay(b)
    assert b.actual_lead_ms == 290
    assert b.source_state["keys_down"] == ["KEY_SPACE"]
    # Previous motion and click change the initial state, not the replay timeline.
    assert not replay.start.keys_down and replay.start.mouse_buttons_down == ("left",)
    assert replay.cursor == cursor_bins(events[4]["input_state"])
    after = replay.at(0)
    assert after.ms == 0 and after.description == "松开 鼠标左键"
    assert not after.state.keys_down and not after.state.mouse_buttons_down
    assert after.cursor == replay.cursor and after.wheel == (0, 0)
    assert replay.duration == sum(g.duration_ms for g in decode_window_actions(
        b.target_ids, initial_state=b.initial_state))
    assert replay.adjacent(0, -1) == 0 and replay.adjacent(replay.duration, 1) == replay.duration
    expected = [(e.kind, e.value) for e in b.queued_changes]
    for ids, source in ((b.prefix_ids, b.source_state), (b.executed_history_ids, b.source_state)):
        decoded = decode_window_actions(ids + (WINDOW_END_ID,), initial_state=source)
        assert [(e.kind, e.value) for group in decoded for e in group.events][:len(expected)] == expected
    assert [(e.kind, e.value) for e in _decode(a)][-len(expected):] == expected


def test_right_click_with_one_source_stamp_keeps_supervision_and_history(tmp_path):
    from guipilot.recorder.window_replay import WindowReplay
    events = [_event(0, 10000, "KEY_A"), _event(1, 595000, "KEY_A", buttons=("MOUSE_RIGHT",), x=734),
              _event(2, 595000, "KEY_A", x=734), _event(3, 830000, x=734),
              _event(4, 1400000, "KEY_C", x=734)]
    a, b, c = build_window_samples(_session((0, 1, 0, 5, 1700000)), tmp_path,
                                   steps=[_step(0, 0)], events=events)
    assert [r.history_break for r in (a, b, c)] == [True, False, False]
    assert all(r.loss_enabled and not r.skip_reason for r in (a, b, c))
    assert [e["timestamp_us"] for e in b.queued_events] == [595000, 595000]
    assert [e.offset_ms for e in _decode(a) if e.kind.startswith("button")] == [585, 586]
    replay = WindowReplay(b)
    assert replay.start.mouse_buttons_down == ()
    assert replay.at(0).description == "松开 A" and not replay.at(0).state.keys_down
    assert all(not m.state.mouse_buttons_down for m in replay.moments)
    for ids in (b.prefix_ids, b.executed_history_ids):
        groups = decode_window_actions(ids + (WINDOW_END_ID,), initial_state=b.source_state)
        assert [e.offset_ms for g in groups for e in g.events if e.kind.startswith("button")] == [0, 1]


def test_pointer_reduction_never_crosses_the_prediction_cutoff_or_replaces_a_key_tap(tmp_path):
    events = [_event(0, 80000, "KEY_A"), _event(1, 899200, "KEY_A", x=20),
              _event(2, 899999, "KEY_A", x=50), _event(3, 900000, x=90)]
    first, second = build_window_samples(_session((0, 1, 0, 4, 1100000)), tmp_path,
                                          steps=[_step(0, 0)], events=events)
    assert first.loss_enabled and second.loss_enabled and not second.history_break
    assert second.queued_changes[-1].value == (round(50 * 1000/1500), 0)
    assert second.target_changes[0].value == (round(90 * 1000/1500), 0)
    assert second.queued_changes[-1].offset_ms == 0 and second.target_changes[0].offset_ms == 0


def test_unrepresentable_history_without_true_gap_must_give_a_visible_reason(tmp_path, monkeypatch):
    import guipilot.window_samples as samples
    def fail(*_args):
        raise ValueError("无法接续示例")
    monkeypatch.setattr(samples, "executed_between_observations", fail)
    first, last = build_window_samples(_session((0, 1, 0, 2, 1200000)), tmp_path,
        steps=[_step(0, 0)], events=[_event(0, 80000, "KEY_A"), _event(1, 900000)])
    assert first.history_reason == "会话开始"
    assert last.loss_enabled and last.history_break and "无法接续示例" in last.history_reason


def test_linked_motion_only_span_does_not_cut_completed_history_but_explicit_reset_still_does(tmp_path):
    session = _session((0, 1, 0, 1, 500000), (1, 2, 1, 2, 1000000), (2, 3, 2, 3, 1600000))
    spans = session["session"]["recorder"]["recording_segments"]
    spans[1]["history_break"] = spans[2]["history_break"] = False
    steps = [_step(0, 0), _step(1, 550000), _step(2, 1100000)]
    events = [_event(0, 320000, "KEY_A"), _event(1, 620000, x=25), _event(2, 1500000, "KEY_B")]
    first, motion, last = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert motion.continued_history and not motion.history_break and motion.loss_enabled
    assert last.continued_history and not last.history_break and first.executed_history_ids
    assert not last.initial_state["keys_down"] and not last.queued_events
    spans[1]["history_break"] = True
    first, motion, last = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert motion.history_break and not motion.continued_history and not first.executed_history_ids
    assert last.continued_history and not last.history_break


def test_import_avoids_torch_and_data_package():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys, guipilot.window_samples; "
                    "assert 'torch' not in sys.modules and 'guipilot.data' not in sys.modules"], check=True)
