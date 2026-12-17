"""Production recording -> ordered samples, with a fresh history for every run."""
import json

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


def _record(path, key, press):
    return run_test_recording_session(
        _args(path, overwrite=False),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller([
            GuiInputSnapshot(0., 0, 0),
            GuiInputSnapshot(press, 0, 0, keys_down=(key,), capture_reason="key_press"),
            GuiInputSnapshot(press + .100, 0, 0, capture_reason="key_release"),
        ]),
    )


def _legacy(path):
    meta = load_recording_session(path)
    del meta["session"]["recorder"]["recording_segments"]
    (path / "session.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("legacy", [False, True])
def test_append_after_five_seconds_does_not_change_previous_action(tmp_path, legacy):
    path = tmp_path / "two"
    _record(path, "KEY_A", .100)
    if legacy:
        _legacy(path)
    before, _ = load_turns((path,))
    _record(path, "KEY_B", 5.)
    after, bounds = load_turns((path,))
    assert len(after) == 4 and after[:2] == before
    assert bounds[0].omitted_event_count == 0
    assert after[1].dt_ms == (40 if legacy else 30)
    assert after[1].decision_end_us == (240_000 if legacy else 230_000)
    assert after[1].result_observation_us == 240_000
    assert [item.target_step for item in after] == [2, 3, 6, 7]
    assert [item.recording_segment_index for item in after] == [0, 0, 1, 1]
    assert after[2].previous_frame_path == after[2].current_frame_path
    assert after[2].raw_input_event_indices == (2,)
    if legacy:
        # An all-legacy folder also works without a sealed segment anywhere.
        _legacy(path)
        old_both, _ = load_turns((path,))
        assert old_both[:2] == before and old_both[-1].dt_ms == 40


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
