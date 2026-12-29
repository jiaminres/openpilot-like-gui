"""Per-epoch edge draws must not move labels, silence or the logical cursor."""

import numpy as np
import pytest

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
from guipilot.data import session_training as st
from guipilot.window_actions import decode_window_actions, WINDOW_END_ID
from guipilot.window_policy import draw_lookback_ms
from guipilot.window_samples import build_window_samples
from tests.test_session_training import DeterministicTextTokenizer
from tests.test_window_samples import _step, _event, _session


@pytest.mark.parametrize(("bound", "expected"), [(320, 281), (200, 187), (187, 187), (186, 172),
                                                  (156, 156), (155, 0), (0, 0)])
def test_snap_to_earliest_real_edge_and_archive_each_event_once(tmp_path, monkeypatch, bound, expected):
    monkeypatch.setattr("guipilot.window_samples.draw_lookback_ms", lambda *a: bound)
    times = [100, 719, 800, 813, 828, 844, 1000, 1500]
    keys = [("KEY_A",), (), (), ("KEY_B",), (), ("KEY_C",), (), ("KEY_D",)]
    events = [_event(i, t*1000, *keys[i]) for i, t in enumerate(times)]
    steps = [_step(i, t*1000-1500) for i, t in enumerate(times)]
    # 800 ms repeats the same state, so is not eligible even for a 200 ms draw.
    doc = _session((0, len(steps), 0, len(events), 1_700_000))
    a, b, c = build_window_samples(doc, tmp_path, steps=steps, events=events, epoch=2)
    assert a.cold_start and not b.cold_start and not c.cold_start
    assert (b.target_start_us, b.target_end_us, b.actual_lead_ms) == (1_000_000, 1_500_000, expected)
    assert b.image_timestamp_us == b.observation_us-1500
    assert bool(b.prefix_ids) == bool(expected)
    assert c.actual_lead_ms == 0 and not c.prefix_ids
    assert not b.history_break and not c.history_break
    def actions(row):
        groups = decode_window_actions(row.executed_history_ids+(WINDOW_END_ID,), initial_state=row.source_state)
        return [(e.kind, e.value) for g in groups for e in g.events]
    assert actions(a)+actions(b) == [(f"key_{edge}", key) for key in "ABC" for edge in ("down", "up")]


def test_key_edge_cannot_smuggle_a_hover_but_drag_keeps_terminal_position(tmp_path):
    events = [dict(_event(0, 100000, "KEY_A", x=700), event_type="key_press"),
              dict(_event(1, 200000, "KEY_A", x=700, buttons=("MOUSE_LEFT",)), event_type="button_down"),
              dict(_event(2, 300000, x=1200, buttons=("MOUSE_LEFT",)), event_type="key_release"),
              dict(_event(3, 400000, x=1200), event_type="button_up")]
    row, = build_window_samples(_session((0,1,0,4,600000)), tmp_path, steps=[_step(0,0)], events=events)
    assert [(e.offset_ms, e.value) for e in row.target_changes if e.kind == "absolute"] == [
        (100, (467, 0)), (200, (800, 0))]
    assert [e.kind for e in row.target_changes if e.kind != "absolute"] == [
        "key_down", "button_down", "key_up", "button_up"]


def test_reproducible_draws_are_independent_per_epoch_and_group():
    draws = [draw_lookback_ms("test", str(i), 0) for i in range(4000)]
    assert draws == [draw_lookback_ms("test", str(i), 0) for i in range(4000)]
    assert all(0 <= n <= 320 for n in draws)
    assert 875 < draws.count(0) < 1125 and 1850 < draws.count(320) < 2150
    assert sum(x != draw_lookback_ms("test", str(i), 1) for i, x in enumerate(draws)) > 2300


def test_unrepresentable_known_tap_falls_back_without_erasing_a_valid_target(tmp_path):
    # A real tap occupies one raw millisecond. It fits in the long previous
    # group, but cannot be separated with exact timestamps in the prefix.
    events = [_event(0, 100000, "KEY_C"), _event(1, 200000),
              _event(2, 815100, "KEY_A"), _event(3, 815200), _event(4, 1000000, "KEY_B")]
    doc = _session((0, 3, 0, 5, 1200000))
    steps = [_step(0, 1000), _step(1, 810000), _step(2, 990000)]
    first, nxt = build_window_samples(doc, tmp_path, steps=steps, events=events)
    assert first.loss_enabled and nxt.loss_enabled and not nxt.history_break
    assert not nxt.prefix_ids and nxt.image_timestamp_us == 990000
    groups = decode_window_actions(first.executed_history_ids + (WINDOW_END_ID,), initial_state=first.source_state)
    assert [(e.kind, e.value) for g in groups for e in g.events] == [
        ("key_down", "C"), ("key_up", "C"), ("key_down", "A"), ("key_up", "A")]
    assert nxt.target_events == (events[-1],)


def _fixture(root):
    with RecordingSessionWriter(root, system_prompt="桌面助手", capture_width=16,
                                capture_height=8, overwrite=True) as writer:
        writer.start_task("连续按键")
        down = ()
        for i in range(100):
            t = 100 + i * 80
            writer.write_step(np.full((8, 16, 3), i, dtype=np.uint8), timestamp_ms=t-2,
                              input_snapshot=GuiInputSnapshot((t-2)/1000, 0, 0, keys_down=down))
            down = () if down else ("KEY_A",)
            writer.write_input_event(timestamp_ms=t, timestamp_us=t*1000,
                                     event_type="key_press" if down else "key_release",
                                     input_snapshot=GuiInputSnapshot(t/1000, 0, 0, keys_down=down))
        writer.finish_task(status="achieved")


def test_epoch_rollover_and_resume_restore_exact_inputs_not_last_epochs_summary(tmp_path, monkeypatch):
    monkeypatch.setattr("guipilot.window_actions.validate_window_tokenizer", lambda _: 5737)
    _fixture(tmp_path)
    config = st.SessionTrainingBuildConfig(max_history_prefix_tokens=32768, prediction_window_ms=500,
                                          training_mode="joint", action_representation=NATIVE_TEXT_V1)
    tokenizer = DeterministicTextTokenizer()
    def build():
        return st.build_session_training_cycler([tmp_path], tokenizer=tokenizer, config=config, micro_batch_size=4)
    def view(c):
        return [(s.turn.window_id, s.turn.source_observation_us, s.current_image_path,
                 s.context_ids, s.target_ids) for s in c.samples]
    c = build()
    first = view(c)
    n = len(first)
    digest = c.input_plan_fingerprint
    memory = c.samples.memory
    memory.epoch = 0
    memory.records["previous"] = "旧的摘要"
    last = c.next_streaming_batch_metadata()
    while c.sample_cursor < n:
        last = c.next_streaming_batch_metadata()
        c.commit_batch_indices(last.raw_cursor, last.indices)
    assert c.sample_cursor == n
    new = c.next_streaming_batch_metadata()
    assert new.segment_id != last.segment_id
    assert c.samples.memory is memory and memory.epoch == 1 and not memory.records
    second = view(c)
    assert c.input_plan_fingerprint == digest
    assert [(x[0],x[-1]) for x in first] == [(x[0],x[-1]) for x in second]
    assert any(a[1] != b[1] for a,b in zip(first,second))
    c.commit_batch_indices(new.raw_cursor, new.indices)
    resumed = build()
    resumed.seek_sample_cursor(c.sample_cursor)
    assert resumed.next_streaming_batch_metadata() == c.next_streaming_batch_metadata()
    assert view(resumed) == second
    rebatched = resumed.reconfigured_for_input_plan(micro_batch_size=3)
    assert rebatched.sample_cursor == c.sample_cursor and view(rebatched) == second
    rebatched.seek_sample_cursor(0)
    assert view(rebatched) == first
