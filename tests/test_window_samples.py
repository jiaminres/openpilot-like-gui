"""Edge groups, independent event timeline and causal label boundaries."""
import subprocess
import sys

import pytest

from guipilot.window_actions import WINDOW_END_ID, WindowState, decode_window_actions
from guipilot.window_samples import apply_window_annotation, build_window_samples, executed_between_observations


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
                                            end_event=d, end_us=end) for a, b, c, d, end in spans]}
    return dict(session=dict(recorder=recorder),
                task_segments=[dict(start_step=0, end_step=100, task_id="a", user_instruction="测试")])


def _decode(row):
    assert row.target_ids[-1] == WINDOW_END_ID and "<|im_end|>" not in row.target_text
    assert len(row.coordinate_mask) == len(row.target_ids) and not row.coordinate_mask[-1]
    groups = decode_window_actions(row.target_ids, initial_state=row.initial_state)
    assert groups[-1].state == WindowState.from_input(row.final_state)
    return [event for group in groups for event in group.events]


def test_executed_history_promotes_only_observed_actions_at_microsecond_boundary(tmp_path):
    # Three observations at 0, 500 and 1000ms. A is down in image 2;
    # its release at exactly 500ms is still queued, not executed.
    events = [_event(0, 320000, "KEY_A"), _event(1, 500000),
              _event(2, 819999, "KEY_B"), _event(3, 820000),
              _event(4, 1320000, "KEY_C")]
    a,b,c = build_window_samples(_session((0,1,0,5,1400000)),tmp_path,
                                  steps=[_step(0,0)],events=events)
    def archived(prev,cur):
        ids = executed_between_observations(prev,cur)
        groups = decode_window_actions((*ids, WINDOW_END_ID),initial_state=prev.source_state)
        assert sum(g.duration_ms for g in groups)==500
        assert groups[-1].state == WindowState.from_input(cur.source_state)
        return [(e.kind,e.value) for g in groups for e in g.events]
    assert archived(a,b)==[("key_down","A")]
    assert [v["timestamp_us"] for v in b.queued_events]==[500000,819999]
    assert b.target_events[0]["timestamp_us"]==820000
    assert archived(b,c)==[("key_up","A"),("key_down","B"),("key_up","B")]
    with pytest.raises(ValueError):
        executed_between_observations(a,c)


def test_assistant_prefill_has_exact_timing_and_no_separator_or_eos(tmp_path):
    events = [_event(0, 320000, "KEY_SPACE"), _event(1, 523000),
              _event(2, 820000, "KEY_ESC"), _event(3, 895000)]
    first, second = build_window_samples(_session((0, 1, 0, 4, 1100000)), tmp_path,
                                         steps=[_step(0,0)], events=events)
    assert first.prefix_text == " Hold延 Hold瞬 Hold肆"
    assert second.prefix_text == " Hold瞬 Hold柒 space9 Hold快 Hold伍"
    assert WINDOW_END_ID not in second.prefix_ids and 113165 not in second.prefix_ids
    combined = decode_window_actions(second.prefix_ids + second.target_ids, initial_state=second.source_state)
    assert [(e.offset_ms, e.kind, e.value) for g in combined for e in g.events] == [
        (23, "key_up", "SPACE"), (320, "key_down", "ESC"), (395, "key_up", "ESC")]
    assert second.target_text.startswith(" Esc3")


def test_half_open_us_boundaries_separate_queued_and_label_and_do_not_leak(tmp_path):
    steps = [_step(0, 2000)]
    events = [_event(0, 2000, x=40), _event(1, 321999, x=60),
              _event(2, 322000, "KEY_A", x=60), _event(3, 821999, "KEY_C", x=60),
              _event(4, 822000, x=60)]
    session = _session((0, 1, 0, 5, 822200))
    first, second = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert (first.observation_us, first.target_start_us, first.target_end_us) == (2000, 322000, 822000)
    assert first.source_state["cursor"]["x"] == 0
    assert first.initial_state["cursor"]["x"] == 60
    assert first.final_state["keys_down"] == ["KEY_C"]
    assert "+319.999ms" in first.queued_text
    assert "C" not in first.initial_state_text + first.queued_text
    assert [e["event_index"] for e in first.queued_events] == [0, 1]
    assert [e["event_index"] for e in first.target_events] == [2, 3]
    assert [e["event_index"] for e in second.queued_events] == [3]
    assert [e["event_index"] for e in second.target_events] == [4]
    assert [(e.kind, e.value) for e in _decode(first)] == [("key_down", "A"), ("key_up", "A"), ("key_down", "C")]
    assert [(e.kind, e.value) for e in _decode(second)] == [("key_up", "C")]
    assert second.duration_ms == 1 and second.target_end_us == 822200
    assert second.initial_state == first.final_state and not second.history_break


@pytest.mark.parametrize("ms", [500, 750, 1000])
@pytest.mark.parametrize("hold", [3000, 5000])
def test_long_hold_and_short_last_release_are_two_real_examples(tmp_path, ms, hold):
    start, end = 100000, 100000 + hold * 1000
    events = [_event(0, start, "KEY_A"), _event(1, start+800000, "KEY_A"), _event(2, end)]
    first, last = build_window_samples(_session((0, 1, 0, 3, end+3000)), tmp_path,
                                       steps=[_step(0, 1000, available=2000)], events=events, window_ms=ms)
    assert first.warmup and first.actual_lead_us == 98000 and first.observation_us == 2000
    assert first.image_age_us == 1000 and first.duration_ms == hold
    assert first.loss_enabled and first.history_break and last.loss_enabled and not last.history_break
    assert first.source_step == last.source_step and first.window_id != last.window_id
    assert first.window_ms == last.window_ms == ms
    assert not last.warmup and last.actual_lead_ms == 320 and last.duration_ms == 3
    assert [e.kind for e in _decode(first)] == ["key_down"] and [e.kind for e in _decode(last)] == ["key_up"]
    for row in (first, last):
        groups = decode_window_actions(row.target_ids, initial_state=row.initial_state)
        assert sum(group.duration_ms for group in groups) == row.duration_ms


def test_idle_auto_repeat_and_cursor_motion_never_create_input_edges(tmp_path):
    start = _state(("KEY_A",), buttons=("MOUSE_LEFT",))
    events = [_event(i, 700000*i, "KEY_A", buttons=("MOUSE_LEFT",), x=i) for i in range(6)]
    assert not build_window_samples(_session((0, 1, 0, 6, 5000000)), tmp_path,
                                    steps=[_step(0, 0, start)], events=events)


def test_width_changes_merge_threshold_not_a_periodic_sampling_grid(tmp_path):
    events = [_event(0, 400000, "KEY_A"), _event(1, 850000), _event(2, 1100000, "KEY_D"),
              _event(3, 1400000), _event(4, 2430000, wheel=1)]
    session = _session((0, 1, 0, 5, 2470000))
    for width, starts in ((500, [400, 1100, 2430]), (750, [400, 1400, 2430]), (1000, [400, 1400, 2430])):
        rows = build_window_samples(session, tmp_path, window_ms=width, steps=[_step(0, 0)], events=events)
        assert [r.target_start_us // 1000 for r in rows] == starts
        assert [r.target_end_us // 1000 for r in rows] == [*starts[1:], 2470]
        assert [e["event_index"] for r in rows for e in r.target_events] == list(range(5))
        assert _decode(rows[-1])[0].kind == "wheel"


def test_last_available_picture_not_future_or_delayed_input_sample(tmp_path):
    steps = [_step(0, 0), _step(1, 480000), _step(2, 495000, available=500001),
             _step(3, 501000), _step(4, 1000000)]
    events = [_event(0, 820000, "KEY_D"), _event(1, 1320000)]
    rows = build_window_samples(_session((0, 5, 0, 2, 1820000)), tmp_path, steps=steps, events=events)
    assert [(r.source_step, r.image_age_us) for r in rows] == [(1, 20000), (4, 0)]
    assert rows[0].image_path == "frames/frame_000001.png"


def test_first_unobserved_edge_is_audit_only_and_cannot_absorb_recovery(tmp_path):
    events = [_event(0, 0, "KEY_A"), _event(1, 390000)]
    first, next_row = build_window_samples(_session((0, 1, 0, 2, 400000)), tmp_path,
                                           steps=[_step(0, 0)], events=events)
    assert not first.loss_enabled and not first.image_path and first.image_age_us is None
    assert "预热" in first.skip_reason and first.duration_ms == 390
    assert next_row.history_break and next_row.loss_enabled
    assert _decode(next_row)[0].kind == "key_up"


@pytest.mark.parametrize("space", ["absolute_pointer", "relative_mouse"])
def test_drag_continues_after_merge_interval_and_preserves_one_shot_wheel(tmp_path, space):
    events = [_event(0, 320000, buttons=("MOUSE_LEFT",)),
              _event(1, 330000, x=100, buttons=("MOUSE_LEFT",)),
              _event(2, 345000, x=200, buttons=("MOUSE_LEFT",), wheel=1),
              _event(3, 2100000, x=300, buttons=("MOUSE_LEFT",)),
              _event(4, 2990000, "KEY_A", x=300), _event(5, 2990000, x=300)]
    session = _session((0, 1, 0, 6, 3200000))
    session["training"] = {"action_space": space}
    row, released = build_window_samples(session, tmp_path, steps=[_step(0, 0)], events=events)
    move = "absolute" if space == "absolute_pointer" else "relative"
    decoded = _decode(row)
    assert [e.kind for e in decoded] == ["button_down", move, move, "wheel", move]
    assert [e.kind for e in _decode(released)] == ["key_down", "button_up", "key_up"]
    assert [e.value for e in decoded if e.kind == move] == (
        [(68, 0), (136, 0), (205, 0)] if move == "absolute" else [(68, 0), (68, 0), (69, 0)])
    assert sum(row.coordinate_mask) == 12 and row.duration_ms == 2670
    assert not released.final_state["mouse_buttons_down"]
    assert "205,0" in released.initial_state_text


def test_legacy_without_edge_log_uses_observations_and_never_invents_initial_press(tmp_path):
    steps = [_step(i, us, _state(keys), role="migrated_snapshot")
             for i, (us, keys) in enumerate([(0, ("KEY_A",)), (320000, ("KEY_A",)), (420000, ()), (820000, ())])]
    row, = build_window_samples(_session(), tmp_path, steps=steps, events=[])
    assert [(e.kind, e.value) for e in _decode(row)] == [("key_up", "A")]
    assert row.target_start_us == 420000 and row.duration_ms == 400
    assert row.target_events[0]["event_type"] == "legacy_polled_state"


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
    assert [row.target_start_us for row in rows] == [e["timestamp_us"] for e in events]
    assert [r.target_end_us for r in rows[:4]] == [820000, 1250000, 1500000, 1800000]
    assert rows[0].loss_enabled and not rows[1].loss_enabled and rows[2].history_break
    assert all(not r.loss_enabled for r in rows[3:6])
    assert all(r.loss_enabled and r.history_break for r in rows[6:])
    assert rows[-1].recording_segment_index == 1 and _decode(rows[-1])[0].value == "E"


def test_pause_resets_old_unsealed_timeline_and_cannot_borrow_a_tail(tmp_path):
    steps = [_step(i, us) for i, us in enumerate((0, 820000, 5000000, 5820000))]
    session = _session()
    session["pause_segments"] = [dict(resume_step=2)]
    rows = build_window_samples(session, tmp_path, steps=steps, events=[
        _event(0, 330000, "KEY_A"), _event(1, 5330000, "KEY_B")])
    assert [r.target_start_us for r in rows] == [330000, 5330000]
    assert [r.duration_ms for r in rows] == [490, 490]
    assert all(r.history_break for r in rows)
    assert _decode(rows[1])[0].value == "B"


def test_window_annotations_are_unique_per_group_not_per_image(tmp_path):
    steps = [_step(0, 0)]
    events = [_event(0, 320000, "KEY_A"), _event(1, 920000), _event(2, 1520000, "KEY_B"), _event(3, 2120000)]
    session = _session((0, 1, 0, 4, 2320000))
    rows = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert len({r.window_id for r in rows}) == 4 and all(r.window_id.startswith("edge-") for r in rows)
    session["window_annotations"] = {
        "w500-l320-s0-t0": {"mode": "exclude"},
        rows[0].window_id: {"intent": "打怪", "task": "清场"},
        rows[2].window_id: {"mode": "exclude"},
    }
    marked = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert marked[0].loss_enabled and marked[0].task_text == "清场" and marked[0].intention_text == "打怪"
    assert "打怪" not in marked[0].initial_state_text + marked[0].queued_text + marked[0].target_text
    assert marked[1].task_text == "测试" and marked[1].intention_text is None
    assert marked[1].history_break and not marked[2].loss_enabled and marked[3].history_break
    assert apply_window_annotation(rows[0], {"task": None}) == rows[0]
    assert apply_window_annotation(rows[0], session["window_annotations"][rows[0].window_id]) == marked[0]
    wider = build_window_samples(session, tmp_path, window_ms=750, steps=steps, events=events)
    assert all(r.loss_enabled and not r.intention_text for r in wider)


def test_event_prediction_observation_wins_only_when_real_and_newer(tmp_path):
    events = [_event(0, 820000, "KEY_A"), _event(1, 2000000)]
    events[0]["prediction_observation"] = dict(
        sample_us=500000, capture_ended_us=495000, observation_timestamp_us=495000,
        frame=dict(path="predictions/event_00000000.png", width=16, height=8))
    steps = [_step(0, 0), _step(1, 450000), _step(2, 1660000)]
    session = _session((0, 3, 0, 2, 2300000))
    first, second = build_window_samples(session, tmp_path, steps=steps, events=events)
    assert first.image_path == "predictions/event_00000000.png" and first.image_age_us == 5000
    assert second.image_path == steps[-1]["frame"]["path"] and second.image_age_us == 20000
    events[0]["prediction_observation"]["capture_ended_us"] = 500001
    with pytest.raises(ValueError, match="未来"):
        build_window_samples(session, tmp_path, steps=steps, events=events)


def test_invalid_order_unknown_keys_and_unrepresentable_trajectory_never_silently_train(tmp_path):
    step = _step(0, 0)
    with pytest.raises(ValueError, match="倒序"):
        build_window_samples(_session(), tmp_path, steps=[step], events=[_event(0, 4), _event(1, 2)])
    with pytest.raises(ValueError, match="unsupported"):
        build_window_samples(_session((0, 1, 0, 1, 820000)), tmp_path, steps=[step],
                             events=[_event(0, 400000, "KEY_UNKNOWN")])
    events = [_event(i, 320000, "KEY_A", x=i*5) for i in range(100)]
    row, = build_window_samples(_session((0, 1, 0, 100, 321000)), tmp_path, steps=[step], events=events)
    assert not row.loss_enabled and not row.target_ids and "无法完整编码" in row.skip_reason


def test_import_avoids_torch_and_data_package():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys, guipilot.window_samples; "
                    "assert 'torch' not in sys.modules and 'guipilot.data' not in sys.modules"], check=True)
