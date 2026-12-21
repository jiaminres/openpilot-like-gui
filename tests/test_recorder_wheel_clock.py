"""Real writer and training planner, independent simulated desktop, input and UI clocks."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from guipilot.actions.parser import parse_gui_action_tokens
from guipilot.capture import (
    GuiInputSnapshot, iter_recording_input_events, iter_recording_steps, load_recording_session,
)
from guipilot.data.session_training import build_session_training_samples, load_turns
from guipilot.recorder import record_session as recorder
from tests.test_decision_sample_contract import Tokenizer, config
from tests.test_record_session import FakeFrameSource, SequenceInputPoller, _args


def _session(root, commands, *, release=200, press_b=5400, finish=5500, selected=None):
    """Times below are raw milliseconds from a nonzero perf_counter origin."""
    def stamp(ms):
        return 20 + ms / 1000

    inputs = [
        GuiInputSnapshot(stamp(0), 0, 0),
        GuiInputSnapshot(stamp(100), 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
        GuiInputSnapshot(stamp(release), 0, 0, capture_reason="key_release"),
        GuiInputSnapshot(stamp(press_b), 0, 0, keys_down=("KEY_B",), capture_reason="key_press"),
    ]
    now = [stamp(0)]

    class Poller(SequenceInputPoller):
        def wait_for_event(self, _timeout_s):
            return not self.exhausted and self.snapshots[self.index].timestamp_s <= now[0]

    poller = Poller(inputs)
    # Each entry gives the command name, physical UI time, and independent
    # command-queue delay. Only wheel edges carry the sender's timestamp.
    pending = deque([*commands, ("finish", finish, 0)])

    def consume(_path, *, allowed, control_generation):
        name, sent, delay = pending.popleft()
        now[0] = stamp(sent + delay)
        if name not in allowed:
            return None
        payload = {}
        if name in ("wheel_open", "wheel_close"):
            payload["boundary_perf_ns"] = round(stamp(sent) * 1_000_000_000)
        if name == "task_switch":
            payload["user_instruction"] = "整理背包"
        if name == "wheel_close" and selected is not None:
            payload["task"] = selected
        return recorder.RecorderControlCommand(name, payload)

    stamps = sorted({1, 95, 195, 295, 310, 1200, 1205, 2000, 2005, 5299, 5304, 5395, finish + 5})

    class Sampler:
        def __init__(self, *, timeline, **_):
            self.timeline = timeline

        def start(self):
            for i, ms in enumerate(stamps):
                state = next(item for item in reversed(inputs) if item.timestamp_s <= stamp(ms))
                self.timeline.publish_frame(
                    np.full((8, 16, 3), i, dtype=np.uint8),
                    capture_started_s=stamp(ms), capture_ended_s=stamp(ms),
                    input_snapshot=GuiInputSnapshot(stamp(ms), 0, 0, keys_down=state.keys_down),
                )

        def close(self):
            pass

    args = _args(root, overwrite=True)
    args.capture_callback_lateness_ms = 0
    args.controller_process_id = 12345
    with (
        patch.object(recorder, "configure_windows_dpi_awareness", return_value=True),
        patch.object(recorder, "create_recording_source", return_value=FakeFrameSource(width=16, height=8)),
        patch.object(recorder, "_default_input_poller", return_value=poller),
        patch.object(recorder, "ContinuousFrameSampler", Sampler),
        patch.object(recorder, "_consume_control_file_command", side_effect=consume),
        patch.object(recorder.time, "perf_counter", side_effect=lambda: now[0]),
        patch.object(recorder.time, "perf_counter_ns", side_effect=lambda: round(now[0] * 1_000_000_000)),
    ):
        payload = recorder.run_recording_session(args)
    session = load_recording_session(root)
    assert not session["pause_segments"]
    segment, = session["session"]["recorder"]["recording_segments"]
    steps = tuple(iter_recording_steps(root))
    observations = [s["input_observation"] for s in steps]
    assert all(o["frame_role"] != "resume_snapshot" for o in observations)
    return SimpleNamespace(
        steps=steps, segment=segment, observations=observations,
        frozen_us=payload["recording_metrics"]["wheel_frozen_us"],
        physical_frames=[stamps[o["frame_id"]] for o in observations],
        events=tuple(iter_recording_input_events(root)),
    )


@pytest.mark.parametrize("open_delay,close_delay", [(0, 0), (22, 7), (3, 125)])
def test_wheel_subtracts_only_visible_time_and_preserves_one_history(tmp_path, open_delay, close_delay):
    # The final case deliberately delivers close *after* B has already arrived.
    rec = _session(tmp_path, [
        ("wheel_open", 300, open_delay),
        ("wheel_close", 5300, close_delay),
    ])
    assert rec.frozen_us == 5_000_000
    assert [e["timestamp_us"] for e in rec.events] == [100_000, 200_000, 400_000]
    assert rec.segment["end_us"] == 500_000
    assert [s["timestamp_ms"] for s in rec.steps] == [95, 195, 395]
    assert rec.physical_frames == [95, 195, 5395]
    assert rec.observations[-1]["pre_event_frame_age_us"] == 5000
    assert all(o["frame_role"] == "event_primary" for o in rec.observations)
    turns, bounds = load_turns((tmp_path,))
    assert bounds[0].omitted_event_count == 0
    assert [turn.dt_ms for turn in turns] == [100, 200, 100]
    assert [step.dt_ms for step in parse_gui_action_tokens(turns[1].action_token_ids).steps] == [200]
    samples = build_session_training_samples([tmp_path], tokenizer=Tokenizer(), config=config())
    assert [s.history_frame_count for s in samples] == [0, 1, 2]
    assert len({s.continuous_segment_id for s in samples}) == 1


def test_multiple_openings_charge_each_interval_only_once(tmp_path):
    rec = _session(tmp_path, [
        ("wheel_open", 300, 0),
        ("wheel_open", 350, 0),
        ("wheel_close", 1200, 0),
        ("wheel_close", 1250, 0),
        ("wheel_open", 2200, 0),
        ("wheel_close", 5300, 0),
    ])
    assert rec.frozen_us == 4_000_000
    assert [e["timestamp_us"] for e in rec.events] == [100_000, 200_000, 1_400_000]
    assert rec.segment["end_us"] == 1_500_000


def test_task_switch_during_wheel_never_uses_covered_pixels_or_counts_editing(tmp_path):
    rec = _session(tmp_path, [
        ("wheel_open", 300, 0),
        ("task_switch", 1200, 0),
        ("task_switch", 2000, 0),
        ("wheel_close", 5300, 0),
    ])
    assert all(ms < 300 or ms >= 5300 for ms in rec.physical_frames)
    assert [o["capture_ended_us"] for o in rec.observations if o["frame_role"] == "task_boundary"] == []
    assert rec.events[-1]["timestamp_us"] == 400_000
    turns, _ = load_turns((tmp_path,))
    assert turns[0].task_text == "" and turns[-1].task_text == "整理背包"
    assert turns[-1].decision_start_us == 400_000
    assert all(t.dt_ms <= 200 for t in turns)


@pytest.mark.parametrize("selected", [None, "", "进入副本"])
def test_wheel_commit_one_boundary_only_for_explicit_final_choice(tmp_path, selected):
    rec = _session(tmp_path, [("wheel_open", 300, 0), ("wheel_close", 5300, 0)], selected=selected)
    tasks = load_recording_session(tmp_path)["task_segments"]
    assert len(tasks) == 1 + int(selected is not None)
    boundaries = [o for o in rec.observations if o["frame_role"] == "task_boundary"]
    assert not boundaries
    if selected is not None:
        assert tasks[-1]["user_instruction"] == selected
        assert tasks[-1]["start_step"] == 2 and rec.observations[2]["capture_ended_us"] == 395_000
    assert rec.events[-1]["timestamp_us"] == 400_000
    assert all(ms < 300 or ms >= 5300 for ms in rec.physical_frames)


def test_real_game_release_during_wheel_still_ends_hold_at_frozen_time(tmp_path):
    rec = _session(tmp_path, [
        ("wheel_open", 300, 0),
        ("wheel_close", 5300, 0),
    ], release=1200)
    assert [e["timestamp_us"] for e in rec.events] == [100_000, 300_000, 400_000]
    assert rec.events[1]["event_type"] == "key_release"
    assert rec.events[1]["input_state"]["keys_down"] == []
    assert all(ms < 300 or ms >= 5300 for ms in rec.physical_frames)
    turns, _ = load_turns((tmp_path,))
    assert turns[0].dt_ms == 200
    assert turns[1].dt_ms == 100


def test_stop_during_wheel_keeps_time_at_open(tmp_path):
    rec = _session(tmp_path, [("wheel_open", 300, 5)], finish=2000)
    assert rec.frozen_us == 1_700_000
    assert rec.segment["end_us"] == 300_000
    assert [e["timestamp_us"] for e in rec.events] == [100_000, 200_000]
    assert all(ms < 300 for ms in rec.physical_frames)
    turns, _ = load_turns((tmp_path,))
    assert turns[-1].dt_ms == 100
