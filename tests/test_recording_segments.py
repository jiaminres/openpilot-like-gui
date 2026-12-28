"""Production recording -> ordered samples, with explicit segment history flags."""

import numpy as np
import pytest

from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, load_recording_session
from guipilot.data.session_training import (
    SessionTrainingBuildConfig, build_session_training_cycler, history_context_entries, load_turns,
)
from tests.test_decision_sample_contract import Tokenizer
from tests.test_record_session import (
    _args, FakeFrameSource, SequenceInputPoller, run_test_recording_session,
)


def _record(path, key, press, *, link=False, task=None):
    args = _args(path, overwrite=False)
    args.continue_history = link
    args.initial_task = task
    return run_test_recording_session(
        args,
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller([
            GuiInputSnapshot(0., 0, 0),
            GuiInputSnapshot(press, 0, 0, keys_down=(key,), capture_reason="key_press"),
            GuiInputSnapshot(press + .100, 0, 0, capture_reason="key_release"),
        ]),
    )


@pytest.mark.parametrize("value", [None, "false", 0, False])
def test_first_recording_requires_explicit_history_break(tmp_path, value):
    from guipilot.capture import validate_session_payload
    _record(tmp_path, "KEY_A", .5)
    session = load_recording_session(tmp_path)
    first = session["session"]["recorder"]["recording_segments"][0]
    if value is None:
        del first["history_break"]
    else:
        first["history_break"] = value
    with pytest.raises(ValueError, match="recording_segments"):
        validate_session_payload(session)


def test_explicit_links_carry_history_only_and_review_marks_true_starts(tmp_path, monkeypatch):
    from guipilot.data.session_training import load_window_turns
    from guipilot.recorder.review_steps import load_desktop_review_state
    from guipilot.recorder.window_review import load_window_review
    from guipilot.window_actions import WINDOW_END_ID, decode_window_actions
    from tests.test_window_training_integration import _build

    root = tmp_path / "history"
    _record(root, "KEY_A", .5, task="打怪")
    original = load_window_review(root, 500).rows[0]
    _record(root, "KEY_B", 5., link=True, task="整理背包")
    _record(root, "KEY_C", .5, link=False, task="重新开始")
    _record(root, "KEY_D", .5, link=True, task="")
    session = load_recording_session(root)
    spans = session["session"]["recorder"]["recording_segments"]
    assert [s["history_break"] for s in spans] == [True, False, True, False]
    assert all("history_break" not in t for t in session["task_segments"])
    assert "window_annotations" not in session
    raw = load_desktop_review_state(root)
    assert raw.history_markers == ((0, True), (2, False), (4, True), (6, False))
    review = load_window_review(root, 500)
    assert review.history_starts == (0, 2) and review.history_links == (1, 3)
    a, b, c, d = review.rows
    assert (a.target_ids, a.duration_ms, a.target_end_us) == (original.target_ids, original.duration_ms, original.target_end_us)
    assert [w.task_text for w in (a, b, c, d)] == ["打怪", "整理背包", "重新开始", ""]
    assert not b.queued_events and not b.initial_state["keys_down"]
    assert b.image_path != a.image_path and b.image_timestamp_us > a.target_end_us
    executed = decode_window_actions(a.executed_history_ids + (WINDOW_END_ID,), initial_state=a.source_state)
    assert sum(g.duration_ms for g in executed) == (a.target_end_us - a.observation_us) // 1000
    assert [e.value for g in executed for e in g.events] == ["A", "A"]
    turns, _ = load_window_turns((root,), 500)
    assert turns[0].result_frame_path is None and turns[0].target_step is None
    assert turns[0].archived_at_stop and not turns[1].archived_at_stop
    assert [s.history_key for s in turns] == [(0, 0), (0, 0), (0, 1), (0, 1)]
    plan = _build(root, 500, monkeypatch)
    assert [s.history_frame_count for s in plan] == [0, 1, 0, 1]
    assert [s.continuous_segment_id for s in plan] == [0, 0, 1, 1]
    history = history_context_entries(plan[1].history_state)
    assert [e.task_text for e in history] == ["打怪", "打怪", "整理背包"]
    assert history[1].frame_pair == (a.image_path, None)
    assert not any(e.task_text == "打怪" for e in history_context_entries(plan[3].history_state))
    old_turns, _ = load_turns((root,))
    assert [turn.history_key[1] for turn in old_turns] == [0, 0, 0, 0, 2, 2, 2, 2]
    legacy_plan = build_session_training_cycler(
        [root], tokenizer=Tokenizer(), config=SessionTrainingBuildConfig(
            training_mode="joint", max_history_prefix_tokens=4096)).samples
    assert [s.history_frame_count for s in legacy_plan] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_input_only_linked_span_is_skipped_in_review_and_both_training_paths(tmp_path, monkeypatch):
    from guipilot.recorder.window_review import load_window_review
    from tests.test_window_training_integration import _build

    frame = np.zeros((8, 16, 3), np.uint8)
    with RecordingSessionWriter(tmp_path, system_prompt="demo", capture_width=16, capture_height=8,
                                overwrite=True) as writer:
        writer.start_task("继续操作")
        writer.write_step(frame, timestamp_ms=5, input_snapshot=GuiInputSnapshot(.005, 0, 0))
        writer.write_input_event(timestamp_ms=10, timestamp_us=10000, event_type="key_press",
                                 input_snapshot=GuiInputSnapshot(.010, 0, 0, keys_down=("KEY_A",)))
        writer.finish_recording_segment(end_us=50000, link_next=True)
        writer.write_input_event(timestamp_ms=90, timestamp_us=90000, event_type="key_release",
                                 input_snapshot=GuiInputSnapshot(.090, 0, 0))
        writer.finish_recording_segment(end_us=90000, link_next=True)
        writer.write_step(frame, timestamp_ms=110, input_snapshot=GuiInputSnapshot(.110, 0, 0))
        writer.write_input_event(timestamp_ms=120, timestamp_us=120000, event_type="key_press",
                                 input_snapshot=GuiInputSnapshot(.120, 0, 0, keys_down=("KEY_G",)))
        writer.finish_recording_segment(end_us=200000)
        writer.finish_task(status="achieved")

    review = load_window_review(tmp_path, 500)
    assert review.history_starts == (0,) and review.history_links == (1,)
    first, resumed = _build(tmp_path, 500, monkeypatch)
    assert resumed.continuous_segment_id == first.continuous_segment_id
    assert resumed.history_frame_count == 1 and first.turn.archived_at_stop
    raw, bounds = load_turns((tmp_path,))
    assert bounds[0].omitted_event_count == 1
    assert [t.recording_segment_index for t in raw] == [0, 2]
    assert raw[0].archived_at_stop and raw[0].history_key == raw[1].history_key
    assert raw[0].decision_end_us == 50000 and not raw[1].current_input_state["keys_down"]


def test_silent_run_can_feed_later_supervision_without_carrying_held_keys(tmp_path, monkeypatch):
    from tests.test_recording_window_observations import _record as simulate
    from tests.test_window_training_integration import _build
    from guipilot.recorder.window_review import load_window_review
    from guipilot.window_actions import decode_window_actions, WINDOW_END_ID

    simulate(tmp_path, stamps=[5, 25, 50, 170, 222, 395, 595, 725],
             controls=[("wheel_open", 20, 20), ("set_context_only", 40, True),
                       ("wheel_close", 120, 120), ("finish", 720)],
             events=[GuiInputSnapshot(.6, 0, 0, keys_down=("KEY_A",), capture_reason="key_press")])
    with pytest.raises(ValueError, match="静默"):
        _build(tmp_path, 500, monkeypatch)
    _record(tmp_path, "KEY_B", 3., link=True, task="继续操作")
    doc = load_window_review(tmp_path, 500)
    silent, normal = doc.rows
    assert silent.context_only and normal.loss_enabled and normal.continued_history
    assert not normal.queued_events and not normal.source_state["keys_down"]
    assert silent.final_state["keys_down"] == ["KEY_A"]
    groups = decode_window_actions(silent.executed_history_ids + (WINDOW_END_ID,), initial_state=silent.source_state)
    assert sum(g.duration_ms for g in groups) == 120
    assert [e.value for g in groups for e in g.events] == ["A"]
    sample, = _build(tmp_path, 500, monkeypatch)
    assert sample.turn.window_id == normal.window_id and sample.history_frame_count == 1
    assert not sample.turn.current_input_state["keys_down"]


def test_append_after_five_seconds_does_not_change_previous_action(tmp_path):
    path = tmp_path / "two"
    _record(path, "KEY_A", .100)
    before, _ = load_turns((path,))
    _record(path, "KEY_B", 5.)
    after, bounds = load_turns((path,))
    assert len(after) == 4 and after[:2] == before
    assert bounds[0].omitted_event_count == 0
    assert after[1].dt_ms == 30
    assert after[1].decision_end_us == 230_000
    assert after[1].result_observation_us is None
    assert [item.target_step for item in after] == [1, None, 3, None]
    assert [item.recording_segment_index for item in after] == [0, 0, 1, 1]
    assert after[2].previous_frame_path == after[2].current_frame_path
    assert after[2].raw_input_event_indices == (2,)


@pytest.mark.parametrize("mode", ["joint", "action_only"])
def test_history_batch_and_optimizer_window_stop_at_recording_boundary(tmp_path, mode):
    path = tmp_path / "two"
    _record(path, "KEY_A", .1)
    _record(path, "KEY_B", 5.)
    cycler = build_session_training_cycler(
        [path], tokenizer=Tokenizer(), micro_batch_size=12,
        config=SessionTrainingBuildConfig(training_mode=mode, max_history_prefix_tokens=4096))
    samples = cycler.samples
    assert [s.continuous_segment_id for s in samples] == [0, 0, 1, 1]
    assert [len(history_context_entries(s.history_state)) for s in samples] == [1, 2, 1, 2]
    assert [s.history_frame_count for s in samples] == ([0, 1, 0, 1] if mode == "joint" else [0]*4)
    assert samples[2].history_state.previous is None
    assert samples[2].uncropped_history_state.previous is None
    assert cycler.next_batch_indices() == (0, (0, 1))
    assert cycler.next_accumulation_window_size(6, 2)[0] == 1
    cycler.commit_batch_indices(0, (0, 1))
    assert cycler.next_batch_indices() == (2, (2, 3))
    cycler.seek_sample_cursor(2)
    assert len(history_context_entries(samples[2].history_state)) == 1
    assert cycler.next_batch_indices() == (2, (2, 3))


def test_missing_terminal_needs_stop_not_a_future_session_picture(tmp_path):
    from guipilot.decision_review import build_decision_review
    from guipilot.recorder.recording_quality import check_alignment
    from guipilot.recorder.review_steps import load_desktop_review_state

    root = tmp_path / "no-terminal"
    with RecordingSessionWriter(root, system_prompt="demo", capture_width=16, capture_height=8,
                                continuous_capture={"observation_timing": "pre_event"}) as writer:
        writer.write_step(np.zeros((8, 16, 3), np.uint8), timestamp_ms=95,
                          input_observation={"strategy": "initial_snapshot", "frame_role": "initial",
                                             "capture_ended_us": 95_000, "input_sample_timestamp_us": 95_010},
                          input_snapshot=GuiInputSnapshot(.095, 0, 0))
        writer.write_input_event(timestamp_ms=100, timestamp_us=100_000, event_type="key_press",
                                 input_snapshot=GuiInputSnapshot(.1, 0, 0, keys_down=("KEY_A",)))
        writer.finish_recording_segment(end_us=140_000)
    report = check_alignment(load_desktop_review_state(root), build_decision_review(root))
    assert report.checked == 1 and report.mean_age_us == 5_000 and not report.after_last
    _record(root, "KEY_A", 5.)
    cycler = build_session_training_cycler(
        [root], tokenizer=Tokenizer(), config=SessionTrainingBuildConfig(
            training_mode="joint", max_history_prefix_tokens=4096))
    first, next_run, _ = cycler.samples
    assert first.turn.dt_ms == 40 and first.turn.target_step is None
    assert first.turn.result_frame_path is first.turn.result_observation_us is None
    assert first.turn.post_event_observation_delay_ms is None
    assert not next_run.history_frame_count and next_run.turn.current_input_state["keys_down"] == []
    cycler.commit_batch_indices(*cycler.next_batch_indices())
    assert cycler.metrics_for_last_batch()["target_step"] is None
    assert cycler.sample_fingerprint
    assert cycler.ordered_sample_keys[0][-1] is None
