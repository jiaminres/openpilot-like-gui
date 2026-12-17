"""Bound-window recording: synthetic foreground, FIFO and pixels; real disk pipeline."""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from guipilot.capture import (
    GuiInputSnapshot, iter_recording_input_events, iter_recording_steps, load_recording_session,
)
from guipilot.recorder import record_session as recorder
from guipilot.recorder import recording_focus
from guipilot.window_samples import build_window_samples
from tests.test_record_session import FakeFrameSource, SequenceInputPoller, _args


_HWND, _PID = 0x1234, 123456789
_OTHER_APP_PIXEL = 231


def _bound_args(folder):
    args = _args(folder, overwrite=True)
    args.controller_process_id = 123
    args.target_hwnd, args.target_pid = _HWND, _PID
    args.control_generation = "test-focus"
    args.control_file = folder.parent / "test-control.json"
    args.capture_callback_lateness_ms = 0
    return args


class _Watch:
    """Lose focus at 700 ms, regain it at 1500 ms, auto-stop at 2250 ms."""

    def __init__(self, reason="background"):
        self.ms = 0
        self.reason = reason
        self.started = self.closed = False
        self.calls = 0

    def start(self):
        assert not self.started
        self.started = True

    def close(self):
        self.closed = True

    def poll(self):
        assert self.started and not self.closed
        self.calls += 1
        assert self.calls < 200, "recording loop stalled"
        if self.ms >= 2250:
            return "closed", 2.250
        if self.ms >= 1500:
            return "active", 1.500
        if self.ms >= 700:
            return self.reason, .700
        return "active", 0.

    def now(self):
        return self.ms / 1000

    def sleep(self, _seconds):
        # Only the recorder loop sees this synthetic clock. No polling delay
        # is imposed on the real async writer or the test runner.
        self.ms = next((t for t in (900, 1100, 1500, 2300) if t > self.ms), 2300)


class _Input(SequenceInputPoller):
    def __init__(self, watch, *, switch_during_pop):
        self.watch = watch
        self.switch_during_pop = switch_during_pop
        self.resets = []
        super().__init__([
            GuiInputSnapshot(0., 0, 0),
            GuiInputSnapshot(.500, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
            # A genuine edge close to the physical loss. It is delivered
            # together with events for a different application 80 ms later.
            GuiInputSnapshot(.699, 0, 0, keys_down=("KEY_A", "KEY_B"), capture_reason="key_press"),
            GuiInputSnapshot(.720, 13, 6, capture_reason="key_release"),
            GuiInputSnapshot(.730, 13, 6, keys_down=("KEY_W",), capture_reason="key_press"),
            GuiInputSnapshot(.740, 13, 6, keys_down=("KEY_W",), mouse_buttons_down=("MOUSE_LEFT",),
                             wheel_delta_y=1, capture_reason="mouse_press"),
            GuiInputSnapshot(1.025, 0, 0, capture_reason="mouse_release"),
            GuiInputSnapshot(2., 0, 0, keys_down=("KEY_C",), capture_reason="key_press"),
            GuiInputSnapshot(2.075, 0, 0, capture_reason="key_release"),
            GuiInputSnapshot(2.260, 13, 6, keys_down=("KEY_W",), capture_reason="key_press"),
        ])

    def wait_for_event(self, _timeout):
        if self.exhausted:
            self.watch.ms = 2300
            return False
        stamp = self.snapshots[self.index].timestamp_s
        if stamp == .699:
            self.watch.ms = 699 if self.switch_during_pop else 780
        else:
            self.watch.ms = max(self.watch.ms, round(stamp * 1000))
        return True

    def snapshot(self, **kwargs):
        result = super().snapshot(**kwargs)
        if self.switch_during_pop and result.timestamp_s == .699:
            self.watch.ms = 780
        return result

    def begin_target_pause(self, cutoff_s):
        # As in the native poller, a pause must not empty the pre-cut FIFO.
        self.resets.append(("pause", cutoff_s))

    def discard_pending_events(self, *, timestamp_s=None):
        now = self.watch.now() if timestamp_s is None else timestamp_s
        self.drain_pending_events_through(now)
        return self.current_state_snapshot(timestamp_s=now)

    def end_target_pause(self, *, timestamp_s=None):
        result = self.discard_pending_events(timestamp_s=timestamp_s)
        self.resets.append(("resume", result.timestamp_s))
        return result


class _Sampler:
    def __init__(self, *, timeline, **_kwargs):
        self.timeline = timeline
        self.closed = False
        self.pauses = []

    def publish(self, ms, color, keys=()):
        t = ms / 1000
        self.timeline.publish_frame(
            np.full((8, 16, 3), color, dtype=np.uint8), capture_started_s=t-.0001,
            capture_ended_s=t, input_sample_timestamp_s=t,
            input_snapshot=GuiInputSnapshot(t, 0, 0, keys_down=keys),
        )

    def start(self):
        self.publish(5, 1)
        self.publish(179, 2)
        self.publish(495, 3)
        self.publish(698, 4, ("KEY_A",))
        # Capture already running when the loss notification is delivered.
        self.publish(715, _OTHER_APP_PIXEL)

    def set_paused(self, paused):
        self.pauses.append(paused)
        if paused:
            self.timeline.discard_before_resume()
        else:
            self.publish(1505, 5)
            self.publish(1679, 6)
            self.publish(1995, 7)
            self.publish(2074, 8, ("KEY_C",))
            self.publish(2251, _OTHER_APP_PIXEL)

    def close(self):
        self.closed = True


def _fake_desktop(monkeypatch, watch):
    def bind(hwnd, pid):
        assert (hwnd, pid) == (_HWND, _PID)
        return watch

    monkeypatch.setattr(recording_focus, "TargetWatch", bind)
    monkeypatch.setattr(recorder, "configure_windows_dpi_awareness", lambda: True)
    monkeypatch.setattr(recorder, "time", SimpleNamespace(perf_counter=watch.now, sleep=watch.sleep))
    monkeypatch.setattr(recorder, "RecordingSessionWriter", partial(recorder.RecordingSessionWriter, time_fn=watch.now))


@pytest.mark.parametrize("reason,switch_during_pop", [
    ("background", False), ("background", True), ("minimized", False), ("unknown", False),
])
def test_pause_fences_input_and_pixels_and_closes_without_a_stop_command(
        tmp_path, monkeypatch, reason, switch_during_pop):
    root = tmp_path / "recording"
    watch = _Watch(reason)
    _fake_desktop(monkeypatch, watch)
    poller = _Input(watch, switch_during_pop=switch_during_pop)
    samplers = []

    def sampler(**kwargs):
        samplers.append(_Sampler(**kwargs))
        return samplers[-1]

    def inputs(**kwargs):
        assert kwargs["target_hwnd"] == _HWND
        return poller

    monkeypatch.setattr(recorder, "create_recording_source", lambda **_: FakeFrameSource(width=16, height=8))
    monkeypatch.setattr(recorder, "_default_input_poller", inputs)
    monkeypatch.setattr(recorder, "ContinuousFrameSampler", sampler)
    result = recorder.run_recording_session(_bound_args(root))
    assert result["ok"] and watch.started and watch.closed and poller.closed
    assert result["recording_metrics"]["target_closed"]
    assert result["recording_metrics"]["focus_pauses"] == 1
    assert poller.resets[:2] == [("pause", .700), ("resume", 1.500)]
    assert len(samplers) == 1 and samplers[0].closed and samplers[0].pauses[:2] == [True, False]
    assert samplers[0].timeline.live_frame_bytes == 0

    session = load_recording_session(root)
    events = tuple(iter_recording_input_events(root))
    steps = tuple(iter_recording_steps(root))
    first, second = session["session"]["recorder"]["recording_segments"]
    assert (first["start_event"], first["end_event"], first["end_us"]) == (0, 2, 700000)
    assert (second["start_event"], second["end_event"], second["end_us"]) == (2, 4, 1450000)
    assert session["pause_segments"][0]["duration_ms"] == 800
    assert [e["timestamp_us"] for e in events] == [500000, 699000, 1200000, 1275000]
    assert [e["input_state"]["keys_down"] for e in events] == [
        ["KEY_A"], ["KEY_A", "KEY_B"], ["KEY_C"], [],
    ]
    assert all(not e["input_state"]["mouse_buttons_down"] and not e["input_state"]["wheel_delta"]["dy"]
               for e in events)
    assert first["end_step"] == second["start_step"]
    resume = steps[second["start_step"]]
    assert resume["input_observation"]["strategy"] == "resume_snapshot"
    assert resume["input_state"]["keys_down"] == []
    assert all(s["input_observation"]["strategy"] != "terminal_snapshot" for s in steps)
    for path in root.rglob("*.png"):
        with Image.open(path) as picture:
            assert picture.getpixel((0, 0))[0] != _OTHER_APP_PIXEL
    before, after = build_window_samples(session, root)
    assert before.duration_ms == 200 and after.duration_ms == 250
    assert after.history_break and not after.initial_state["keys_down"]
    assert before.recording_segment_index != after.recording_segment_index
    assert not (tmp_path / "test-control.json.focus.json").exists()


def test_target_closed_before_first_activation_does_not_open_output(tmp_path, monkeypatch):
    root = tmp_path / "not-started"
    watch = _Watch()
    watch.ms = 2300
    _fake_desktop(monkeypatch, watch)
    monkeypatch.setattr(recorder, "create_recording_source", lambda **_: pytest.fail("target not eligible"))
    monkeypatch.setattr(recorder, "_default_input_poller", lambda **_: pytest.fail("target not eligible"))
    result = recorder.run_recording_session(_bound_args(root))
    assert result["recording_not_started"] and result["recording_metrics"]["target_closed"]
    assert watch.started and watch.closed and not root.exists()


def test_manual_pause_while_background_requires_explicit_resume(tmp_path, monkeypatch):
    root = tmp_path / "manual"
    watch = _Watch()
    _fake_desktop(monkeypatch, watch)
    poller = _Input(watch, switch_during_pop=False)
    controls = []

    def control(_path, *, allowed, **_):
        if watch.ms == 900 and not controls:
            assert "pause" in allowed
            controls.append("pause")
            return recorder.RecorderControlCommand("pause")
        return None

    monkeypatch.setattr(recorder, "_consume_control_file_command", control)
    monkeypatch.setattr(recorder, "create_recording_source", lambda **_: FakeFrameSource(width=16, height=8))
    monkeypatch.setattr(recorder, "_default_input_poller", lambda **_: poller)
    monkeypatch.setattr(recorder, "ContinuousFrameSampler", _Sampler)
    result = recorder.run_recording_session(_bound_args(root))
    assert controls == ["pause"] and watch.closed and poller.closed
    assert result["recording_metrics"]["target_closed"]
    assert poller.resets == [("pause", .700)]
    segment, = load_recording_session(root)["session"]["recorder"]["recording_segments"]
    assert segment["end_us"] == 700000
    assert [e["timestamp_us"] for e in iter_recording_input_events(root)] == [500000, 699000]
