import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from guipilot.capture import (
    ContinuousCaptureConfig,
    ContinuousFrameTimeline,
    GuiInputSnapshot,
    RecordingSessionWriter,
    iter_recording_input_events,
    iter_recording_steps,
    load_recording_session,
)
from guipilot.recorder import record_session as recorder


def _capture_metadata():
    config = ContinuousCaptureConfig()
    return {
        "frames_per_second": config.frames_per_second,
        "observation_timing": "pre_event",
        "callback_lateness_ms": config.callback_lateness_ms,
        "ring_seconds": config.ring_seconds,
        "max_buffer_bytes": config.max_buffer_bytes,
        "calibration_status": "requires_hardware_validation",
    }


def test_unnamed_switch_has_no_gap_and_can_be_named_later(tmp_path):
    from guipilot.recorder.review_metadata import normalize_task_ranges, write_task_ranges

    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    with RecordingSessionWriter(tmp_path, overwrite=True, system_prompt="测试") as writer:
        def step(ms):
            writer.write_step(frame, timestamp_ms=ms, input_snapshot=GuiInputSnapshot(ms/1000, 0, 0))

        def switch(name, payload):
            return recorder.apply_live_task_control_command(
                recorder.RecorderControlCommand(name, payload), writer=writer,
                async_writer=SimpleNamespace(flush=lambda: None), args=SimpleNamespace())

        writer.switch_task("进入副本")
        step(0)
        with patch.object(writer, "write_session", wraps=writer.write_session) as persist:
            assert switch("task_switch", {"user_instruction": ""})
            persist.assert_called_once()
        old, blank = writer.session_payload["task_segments"]
        assert old["end_step"] == blank["start_step"] == 1
        assert old["status"] == "achieved" and blank["status"] == "active"
        assert blank["user_instruction"] == "" and blank["task_id"] != old["task_id"]
        # Changing one's mind before the wheel closes cannot add empty ranges.
        assert switch("task_switch", {"user_instruction": ""})
        assert len(writer.session_payload["task_segments"]) == 2
        step(100)
        assert switch("task_switch", {"user_instruction": ""})
        step(200)
        writer.finish_active_task()
    saved = load_recording_session(tmp_path)
    tasks = saved["task_segments"]
    assert [(t["start_step"], t["end_step"]) for t in tasks] == [(0, 1), (1, 2), (2, 3)]
    assert len({t["task_id"] for t in tasks}) == 3
    ranges = normalize_task_ranges(saved, 3)
    assert [t["user_instruction"] for t in ranges] == ["进入副本", "", ""]
    ranges[1]["user_instruction"] = "清理沿途怪物"
    write_task_ranges(tmp_path, ranges)
    edited = load_recording_session(tmp_path)["task_segments"]
    assert [t["user_instruction"] for t in edited] == ["进入副本", "清理沿途怪物", ""]
    assert [(t["start_step"], t["end_step"]) for t in edited] == [(0, 1), (1, 2), (2, 3)]


def test_capture_initialization_cleanup_preserves_original_error_and_closes_all():
    original = ValueError("sampler start or initial-frame failure")
    calls = []
    def resource(label):
        def close():
            calls.append(label)
            raise RuntimeError(label)
        return SimpleNamespace(close=close)
    recorder._close_capture_resources(
        resource("sampler"), resource("timeline"), resource("writer"),
        primary_error=original)
    assert calls == ["sampler", "timeline", "writer"]
    assert len(original.__notes__) == 3
    assert "async recording writer close also failed" in original.__notes__[-1]


def test_capture_cleanup_without_primary_error_raises_only_after_all_attempts():
    calls = []
    first = RuntimeError("sampler close failed")
    def close_sampler():
        calls.append("sampler")
        raise first
    def close_timeline():
        calls.append("timeline")
    def close_writer():
        calls.append("writer")
        raise RuntimeError("writer close failed")
    with pytest.raises(RuntimeError, match="sampler close failed") as error:
        recorder._close_capture_resources(
            SimpleNamespace(close=close_sampler), SimpleNamespace(close=close_timeline),
            SimpleNamespace(close=close_writer))
    assert error.value is first
    assert calls == ["sampler", "timeline", "writer"]
    assert "async recording writer" in first.__notes__[0]


def test_clock_probe_guards_the_selected_source_including_fallback():
    from unittest.mock import Mock

    from guipilot.capture import ScreenCaptureRegion
    from tools.diagnostics.recorder_clock_run import _guard_factory

    region = ScreenCaptureRegion(-30, 5, 16, 8)
    source = Mock()
    source.frame.side_effect = [b"first", b"fallback"]
    factory = Mock(return_value=source)
    visible = Mock(return_value=True)
    create = _guard_factory(factory, region.bbox, visible)
    for invalid in (None, ScreenCaptureRegion(-31, 5, 16, 8)):
        with pytest.raises(RuntimeError, match="does not match"):
            create(region=invalid)
    factory.assert_not_called()
    guarded = create(region=region)
    factory.assert_called_once_with(region=region)
    assert guarded.frame() == b"first"
    # If obstructed before a capture, don't grab anything. If it happens
    # during an internal fallback, don't return the pixels to the recorder.
    visible.side_effect = [False, True, False]
    with pytest.raises(RuntimeError, match="moved or covered"):
        guarded.frame()
    assert source.frame.call_count == 1
    with pytest.raises(RuntimeError, match="changed during grab"):
        guarded.frame()
    assert source.frame.call_count == 2
    guarded.close()
    source.close.assert_called_once_with()


@pytest.mark.parametrize("first_frame_s,publish_delay_s", (
    (.005, 0.),       # Already available fast startup frame.
    (.200, 0.),       # A cold capture finishes after both initial input edges.
    (.200, .150),     # Publication itself is delayed too.
    (None, 0.),       # Capture never produces an initial observation.
))
def test_initial_frame_has_its_own_bounded_startup_budget(
    tmp_path, first_frame_s, publish_delay_s,
):
    from time import monotonic
    output_dir = tmp_path / "startup"
    poller = SequenceInputPoller([
        GuiInputSnapshot(0., 0, 0),
        GuiInputSnapshot(.100, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
        GuiInputSnapshot(.150, 0, 0, capture_reason="key_release"),
    ])
    state = {"closed": False, "acquires": []}

    class ObservedTimeline(ContinuousFrameTimeline):
        def __init__(self, config):
            super().__init__(config)
            state["timeline"] = self

        def acquire_earliest_frame(self, **kwargs):
            state["acquires"].append(dict(kwargs))
            return super().acquire_earliest_frame(**kwargs)

    class StartupSampler:
        def __init__(self, *, timeline, **_kwargs):
            self.timeline = timeline
            self.timer = None

        def start(self):
            if first_frame_s is None:
                return

            def publish():
                for stamp, value in ((first_frame_s, 31), (.255, 47)):
                    self.timeline.publish_frame(
                        np.full((8, 16, 3), value, dtype=np.uint8),
                        capture_started_s=stamp, capture_ended_s=stamp,
                        input_sample_timestamp_s=stamp,
                        input_snapshot=GuiInputSnapshot(stamp, 0, 0))

            if publish_delay_s:
                self.timer = threading.Timer(publish_delay_s, publish)
                self.timer.start()
            else:
                publish()

        def set_paused(self, _paused):
            pass

        def close(self):
            if self.timer is not None:
                self.timer.cancel()
                self.timer.join(timeout=.5)
                assert not self.timer.is_alive()
            state["closed"] = True

    def control_or_finish(_path, *, allowed, control_generation=None):
        return "finish" if poller.exhausted and "finish" in allowed else None

    # Exercise a real timed wait in the no-frame case, without spending the
    # production two-second budget in each CPU regression run.
    budget_s = .030 if first_frame_s is None else recorder._INITIAL_FRAME_WAIT_SECONDS
    started = monotonic()
    with (
        patch.object(recorder, "_INITIAL_FRAME_WAIT_SECONDS", budget_s),
        patch.object(recorder, "ContinuousFrameTimeline", ObservedTimeline),
        patch.object(recorder, "ContinuousFrameSampler", StartupSampler),
        patch.object(recorder, "create_recording_source", return_value=FakeFrameSource(width=16, height=8)),
        patch.object(recorder, "_default_input_poller", return_value=poller),
        patch.object(recorder, "_consume_control_file_command", side_effect=control_or_finish),
        patch.object(recorder.time, "perf_counter", return_value=.250),
    ):
        if first_frame_s is None:
            with pytest.raises(RuntimeError, match="capture did not start within 0.03 seconds"):
                recorder.run_recording_session(_args(output_dir, overwrite=True))
        else:
            payload = recorder.run_recording_session(_args(output_dir, overwrite=True))

    assert state["closed"] and poller.closed
    assert state["timeline"].live_frame_bytes == 0
    # Inspect the ring once; acquiring the ready state does not enqueue a picture.
    assert state["acquires"] == [dict(started_at_s=0., ended_at_s=float("inf"), timeout_s=budget_s)]
    if first_frame_s is None:
        assert monotonic() - started < 1.
        assert tuple(iter_recording_steps(output_dir)) == ()
        assert tuple(iter_recording_input_events(output_dir)) == ()
        return

    assert payload["ok"] is True
    steps = tuple(iter_recording_steps(output_dir))
    assert len(steps) == int(first_frame_s < .150)
    if steps:
        assert steps[0]["input_observation"]["capture_ended_us"] == round(first_frame_s * 1_000_000)
        assert steps[0]["input_observation"]["frame_role"] == "event_primary"
    events = tuple(iter_recording_input_events(output_dir))
    metrics = payload["recording_metrics"]
    assert metrics["capture_warmup_count"] == 1
    if first_frame_s > .150:
        assert not events and not steps
        assert metrics["capture_warmup_events_discarded"] == 2
        assert "未记录首图前及同刻输入 2 条" in (output_dir / "recording.log").read_text(encoding="utf-8")
    else:
        assert metrics["capture_warmup_events_discarded"] == 0
        assert [event["event_index"] for event in events] == [0, 1]
        assert [event["timestamp_us"] for event in events] == [100_000, 150_000]
        assert [event["event_type"] for event in events] == ["key_press", "key_release"]
    capture_config = load_recording_session(output_dir)["session"]["recorder"]["continuous_capture"]
    assert "main_frame_window_ms" not in capture_config
    assert capture_config["callback_lateness_ms"] == 100


def test_record_session_run_with_fake_dependencies_writes_raw_timeline(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(output_dir, system_prompt="你是地下城桌面操作助手。", overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=10, cursor_y=20),
                GuiInputSnapshot(
                    timestamp_s=0.05, cursor_x=12, cursor_y=22, keys_down=("KEY_A",)
                ),
                GuiInputSnapshot(
                    timestamp_s=0.10,
                    cursor_x=18,
                    cursor_y=28,
                    mouse_buttons_down=("MOUSE_LEFT",),
                ),
            ]
        ),
    )

    session = load_recording_session(output_dir)
    steps = tuple(iter_recording_steps(output_dir))

    assert payload["ok"] is True
    assert payload["source"] == "screen"
    assert payload["input"] == "windows"
    assert payload["step_count"] == 2
    assert payload["frame_count"] == 2
    assert payload["thumbnail_count"] == 0
    first, = payload["task_segments"]
    assert first["task_id"] and first["user_instruction"] == ""
    assert (first["start_step"], first["end_step"], first["status"]) == (0, 2, "achieved")
    assert session["task_segments"] == [first]
    assert session["session"]["system_prompt"] == "你是地下城桌面操作助手。"
    assert session["session"]["recorder"]["frame_storage"]["format"] == "png"
    assert session["session"]["recorder"]["frame_storage"]["compression_level"] == 0
    assert session["session"]["recorder"]["thumbnail_enabled"] is False
    assert session["session"]["recorder"]["capture_mode"] == "continuous_frames_with_input_events"
    assert "version" not in session
    assert session["events_path"] == "events.jsonl"
    assert "interval_ms" not in session["session"]["recorder"]
    assert [step["timestamp_ms"] for step in steps] == [45, 95]
    assert [s["input_state"]["keys_down"] for s in steps] == [[], ["KEY_A"]]
    assert not steps[1]["input_state"]["mouse_buttons_down"]
    assert all(s["input_observation"]["strategy"] == "event_primary" for s in steps)
    obs = steps[0]["input_observation"]
    assert obs["event_index"] == 0 and obs["event_timestamp_ms"] == 50
    assert obs["observation_timestamp_us"] == 45000 and obs["pre_event_frame_age_us"] == 5000
    assert not obs.get("explicit_no_input", False)
    assert "pre_event_window_met" not in obs and "pre_event_target_window_us" not in obs
    events = tuple(iter_recording_input_events(output_dir))
    assert [event["timestamp_ms"] for event in events] == [50, 100]
    assert (
        steps[0]["input_state"]["cursor"]["coordinate"] == "capture_region_normalized"
    )
    assert steps[0]["input_state"]["cursor"]["reference_width"] == 1500
    assert steps[0]["input_state"]["cursor"]["reference_height"] == 1500
    assert (output_dir / "frames" / "frame_000000.png").exists()
    assert (output_dir / "steps.jsonl").exists()


def test_record_session_preserves_event_clock_separately_from_pre_event_frame_clock(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=1,
                    cursor_y=1,
                    keys_down=("KEY_A",),
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert [step["timestamp_ms"] for step in steps] == [125]
    assert [event["timestamp_ms"] for event in iter_recording_input_events(output_dir)] == [130]
    observation = steps[0]["input_observation"]
    assert observation["event_timestamp_us"] == 130_000
    assert observation["observation_timestamp_us"] == 125_000
    assert observation["capture_ended_us"] < observation["event_timestamp_us"]
    assert observation["input_sample_timestamp_us"] < observation["event_timestamp_us"]
    assert payload["recording_metrics"]["dt_max_ms"] is None  # No pair of pictures.


@pytest.mark.parametrize("device", ("keyboard", "mouse"))
def test_same_system_millisecond_press_release_edges_keep_fifo_order_without_discard(tmp_path, device):
    """Equal system-clock timestamps must not coalesce separate state edges."""
    output_dir = tmp_path / device
    initial = GuiInputSnapshot(timestamp_s=0., cursor_x=0, cursor_y=0)
    snapshots = [initial]
    for held in (True, False, True, False):
        snapshots.append(GuiInputSnapshot(
            timestamp_s=1., cursor_x=0, cursor_y=0,
            keys_down=("KEY_A",) if device == "keyboard" and held else (),
            mouse_buttons_down=("MOUSE_LEFT",) if device == "mouse" and held else (),
            capture_reason=("key_" if device == "keyboard" else "mouse_")
            + ("press" if held else "release")))
    payload = run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(snapshots))

    events = tuple(iter_recording_input_events(output_dir))
    prefix = "key_" if device == "keyboard" else "mouse_"
    state_field = "keys_down" if device == "keyboard" else "mouse_buttons_down"
    held_value = ["KEY_A"] if device == "keyboard" else ["MOUSE_LEFT"]
    assert payload["event_count"] == 4
    assert [event["event_index"] for event in events] == [0, 1, 2, 3]
    assert [event["timestamp_ms"] for event in events] == [1000] * 4
    assert [event["timestamp_us"] for event in events] == [1_000_000] * 4
    assert [event["event_type"] for event in events] == [
        prefix + "press", prefix + "release", prefix + "press", prefix + "release"]
    assert [event["input_state"][state_field] for event in events] == [held_value, [], held_value, []]
    # They share a real preceding picture; the recorder does not fabricate
    # four new pictures or manufacture +1ms timestamps to distinguish them.
    decisions = [step for step in iter_recording_steps(output_dir)
                 if step["input_observation"]["frame_role"] == "event_primary"]
    assert len(decisions) == 1
    assert decisions[0]["input_observation"]["event_index"] == 0
    assert decisions[0]["input_observation"]["capture_ended_us"] < 1_000_000


@pytest.mark.parametrize("publish_pre_event_frame_late", (False, True))
def test_delayed_input_consumption_uses_system_event_time_not_callback_time(
    tmp_path, publish_pre_event_frame_late,
):
    """A mapped 100ms message is consumed at 250ms; 105/249ms images are invalid."""
    output_dir = tmp_path / "delayed-system-event"
    poller = SequenceInputPoller([
        GuiInputSnapshot(timestamp_s=100., cursor_x=0, cursor_y=0),
        GuiInputSnapshot(timestamp_s=100.100, cursor_x=0, cursor_y=0,
                         keys_down=("KEY_A",), capture_reason="key_press"),
    ])
    capture = {}

    class ExplicitFrameSampler:
        def __init__(self, *, timeline, **_kwargs):
            self.timeline = timeline
            capture["timeline"] = timeline

        def start(self):
            publish(.001, .005, 1)
            publish(.018, .020, 20)
            if not publish_pre_event_frame_late:
                publish_rest()

        def set_paused(self, _paused):
            pass

        def close(self):
            pass

    def publish(started, ended, value):
        capture["timeline"].publish_frame(
            np.full((8, 16, 3), value, dtype=np.uint8),
            capture_started_s=100. + started, capture_ended_s=100. + ended,
            # The 105ms readback also presented before the 100ms event.
            # Its input sample is still too late to make it eligible.
            desktop_present_s=100. + ended - .009,
            desktop_unchanged=(value == 99),
            input_sample_timestamp_s=100. + ended,
            input_snapshot=GuiInputSnapshot(100. + ended, 0, 0))

    def publish_rest():
        publish(.095, .099, 99)
        publish(.102, .105, 105)
        publish(.245, .249, 249)
        publish(.251, .255, 255)

    def control_or_finish(_path, *, allowed, control_generation=None):
        if poller.exhausted and "finish" in allowed:
            if publish_pre_event_frame_late:
                # This frame was captured before 100ms but published only
                # after open_event(). It can replace the stale 20ms candidate.
                assert capture["timeline"].open_event_timestamp_s == pytest.approx(100.100)
                publish_rest()
            return "finish"
        return None

    args = _args(output_dir, overwrite=True)
    args.capture_callback_lateness_ms = 0
    with (
        patch.object(recorder, "create_recording_source", return_value=FakeFrameSource(width=16, height=8)),
        patch.object(recorder, "_default_input_poller", return_value=poller),
        patch.object(recorder, "ContinuousFrameSampler", ExplicitFrameSampler),
        patch.object(recorder, "_consume_control_file_command", side_effect=control_or_finish),
        patch.object(recorder.time, "perf_counter", return_value=100.250),
    ):
        payload = recorder.run_recording_session(args)

    events = tuple(iter_recording_input_events(output_dir))
    steps = tuple(iter_recording_steps(output_dir))
    assert payload["event_count"] == 1
    assert events[0]["timestamp_ms"] == 100
    assert events[0]["timestamp_us"] == 100_000
    decisions = [step for step in steps if step["input_observation"]["frame_role"] == "event_primary"]
    assert len(decisions) == 1
    observation = decisions[0]["input_observation"]
    assert observation["event_timestamp_us"] == 100_000
    assert observation["observation_timestamp_us"] == 99_000
    assert observation["capture_ended_us"] == 99_000
    assert observation["desktop_present_age_us"] == 9_000
    assert observation["desktop_unchanged"] is True
    assert observation["input_sample_timestamp_us"] == 99_000
    assert observation["pre_event_frame_age_us"] == 1_000
    assert "pre_event_window_met" not in observation
    assert "pre_event_target_window_us" not in observation
    from PIL import Image
    with Image.open(output_dir / decisions[0]["frame"]["path"]) as image:
        assert image.getpixel((0, 0)) == (99, 99, 99)
    # The 250ms callback/consumer clock and the tempting 249ms picture are
    # neither substituted for the system event nor persisted as diagnostics.
    for record in (*events, *(step["input_observation"] for step in steps)):
        assert not any("callback" in name.lower() or "dispatch" in name.lower() for name in record)


def test_record_session_long_key_hold_has_only_pre_event_decisions_and_terminal_result(tmp_path):
    output_dir = tmp_path / "session"

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.01,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=("KEY_A",),
                    capture_reason="key_press",
                ),
                GuiInputSnapshot(
                    timestamp_s=8.01,
                    cursor_x=0,
                    cursor_y=0,
                    capture_reason="key_release",
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert [s["timestamp_ms"] for s in steps] == [5, 8005]
    assert [s["dt_from_previous_observation_ms"] for s in steps] == [0, 8000]
    assert [s["input_state"]["keys_down"] for s in steps] == [[], ["KEY_A"]]
    assert all(s["input_observation"]["frame_role"] == "event_primary" for s in steps)
    assert [event["timestamp_ms"] for event in iter_recording_input_events(output_dir)] == [10, 8_010]


def test_continuous_recording_keeps_unframed_edges_and_orders_selected_observations(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "continuous-session"
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0),
            GuiInputSnapshot(
                timestamp_s=0.100,
                cursor_x=10,
                cursor_y=0,
                keys_down=("KEY_A",),
                capture_reason="key_press",
            ),
            GuiInputSnapshot(
                timestamp_s=0.105,
                cursor_x=10,
                cursor_y=0,
                capture_reason="key_release",
            ),
            GuiInputSnapshot(
                timestamp_s=2.000,
                cursor_x=50,
                cursor_y=0,
                keys_down=("KEY_B",),
                capture_reason="key_press",
            ),
        ]
    )
    poller.current_state_snapshot = lambda *, timestamp_s=None: GuiInputSnapshot(
        timestamp_s=0.0 if timestamp_s is None else timestamp_s,
        cursor_x=0,
        cursor_y=0,
    )

    class DeterministicSampler:
        def __init__(self, *, timeline, **_kwargs):
            self.timeline = timeline

        def start(self):
            samples = (
                (0.001, 0.005, 1, GuiInputSnapshot(0.005, 0, 0)),
                (0.106, 0.110, 2, GuiInputSnapshot(0.110, 10, 0)),
                (1.896, 1.900, 3, GuiInputSnapshot(1.900, 48, 0)),
                (
                    2.006,
                    2.010,
                    4,
                    GuiInputSnapshot(2.010, 50, 0, keys_down=("KEY_B",)),
                ),
                (2.036, 2.040, 5, GuiInputSnapshot(2.040, 50, 0, keys_down=("KEY_B",))),
            )
            for started, ended, value, snapshot in samples:
                frame = np.full((8, 16, 3), value, dtype=np.uint8)
                self.timeline.publish_frame(
                    frame,
                    capture_started_s=started,
                    capture_ended_s=ended,
                    input_snapshot=snapshot,
                )

        def set_paused(self, _paused):
            pass

        def close(self):
            pass

    args = _args(output_dir, overwrite=True)
    args.continuous_capture_fps = 60.0
    args.capture_callback_lateness_ms = 0
    args.capture_ring_seconds = 1.0

    consume_control_command = recorder._consume_control_file_command

    def consume_control_or_finish(
        control_file, *, allowed, control_generation=None
    ):
        command = consume_control_command(
            control_file,
            allowed=allowed,
            control_generation=control_generation,
        )
        if command is not None:
            return command
        if poller.exhausted and "finish" in allowed:
            return "finish"
        return None

    with (
        patch.object(
            recorder,
            "create_recording_source",
            return_value=FakeFrameSource(width=16, height=8),
        ),
        patch.object(recorder, "_default_input_poller", return_value=poller),
        patch.object(recorder, "ContinuousFrameSampler", DeterministicSampler),
        patch.object(recorder.time, "perf_counter", side_effect=lambda: (
            poller.current_snapshot.timestamp_s + .03 if poller.current_snapshot is not None else 0.0)),
        patch.object(
            recorder,
            "_consume_control_file_command",
            side_effect=consume_control_or_finish,
        ),
    ):
        payload = recorder.run_recording_session(args)

    session = load_recording_session(output_dir)
    events = tuple(iter_recording_input_events(output_dir))
    steps = tuple(iter_recording_steps(output_dir))
    assert "version" not in session
    assert payload["event_count"] == 3
    assert payload["recording_metrics"]["continuous_capture_byte_budget"] == (
        512 * 1024 * 1024
    )
    assert payload["recording_metrics"]["continuous_capture_peak_live_bytes"] > 0
    assert [event["event_type"] for event in events] == [
        "key_press",
        "key_release",
        "key_press",
    ]
    assert [event["timestamp_ms"] for event in events] == [100, 105, 2_000]
    assert [step["timestamp_ms"] for step in steps] == [5, 1_900]
    assert all("dt_ms" not in step for step in steps)
    assert [s["dt_from_previous_observation_ms"] for s in steps] == [0, 1895]
    assert [s["input_observation"]["event_index"] for s in steps] == [0, 2]
    assert all(s["input_observation"]["strategy"] == "event_primary" for s in steps)
    assert steps[1]["input_observation"]["event_index"] == 2
    assert steps[1]["input_observation"]["event_timestamp_us"] == 2_000_000
    assert steps[1]["input_observation"]["pre_event_frame_age_us"] == 100_000
    assert "pre_event_window_met" not in steps[1]["input_observation"]
    assert "pre_event_target_window_us" not in steps[1]["input_observation"]
    assert [step["input_state"]["keys_down"] for step in steps] == [[], []]
    assert all(not any(s["input_state"]["wheel_delta"][axis] for axis in ("dx","dy")) for s in steps)


def test_drag_path_stays_in_events_but_wheel_is_a_potential_group_start(tmp_path):
    output_dir = tmp_path / "trajectory"
    snapshots = [
        GuiInputSnapshot(timestamp_s=0., cursor_x=10, cursor_y=10),
        GuiInputSnapshot(timestamp_s=.010, cursor_x=10, cursor_y=10,
                         mouse_buttons_down=("MOUSE_LEFT",), capture_reason="mouse_press"),
        GuiInputSnapshot(timestamp_s=.011, cursor_x=20, cursor_y=15,
                         mouse_buttons_down=("MOUSE_LEFT",), capture_reason="mouse_drag"),
        GuiInputSnapshot(timestamp_s=.012, cursor_x=10, cursor_y=25,
                         mouse_buttons_down=("MOUSE_LEFT",), capture_reason="mouse_drag"),
        GuiInputSnapshot(timestamp_s=.013, cursor_x=40, cursor_y=5,
                         mouse_buttons_down=("MOUSE_LEFT",), capture_reason="mouse_drag"),
        GuiInputSnapshot(timestamp_s=.014, cursor_x=40, cursor_y=5,
                         mouse_buttons_down=("MOUSE_LEFT",), wheel_delta_y=1, capture_reason="wheel"),
        GuiInputSnapshot(timestamp_s=.015, cursor_x=50, cursor_y=45, capture_reason="mouse_release"),
    ]
    args = _args(output_dir, overwrite=True)
    args.mouse_move_interval_ms = 0  # Explicit full-rate capture for this FIFO test.
    payload = run_test_recording_session(
        args, frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(snapshots))
    events = tuple(iter_recording_input_events(output_dir))
    observations = tuple(iter_recording_steps(output_dir))
    assert payload["event_count"] == 6
    assert [event["timestamp_us"] for event in events] == [10_000, 11_000, 12_000, 13_000, 14_000, 15_000]
    assert [event["event_type"] for event in events] == [
        "mouse_press", "mouse_drag", "mouse_drag", "mouse_drag", "wheel", "mouse_release"]
    points = [event["input_state"]["cursor"] for event in events]
    assert points[1]["x"] > points[2]["x"] and points[3]["x"] > points[1]["x"]
    assert points[3]["y"] < points[1]["y"] < points[2]["y"]
    assert [event["input_state"]["wheel_delta"]["dy"] for event in events] == [0, 0, 0, 0, 1, 0]
    assert [event["input_state"]["mouse_buttons_down"] for event in events] == [["MOUSE_LEFT"]] * 5 + [[]]
    assert [s["input_observation"]["event_index"] for s in observations] == list(range(6))
    assert all(s["input_observation"]["frame_role"] == "event_primary" for s in observations)
    assert len(tuple((output_dir / "frames").glob("frame_*.png"))) == 6
    assert all(step["input_state"]["wheel_delta"]["dy"] == 0 for step in observations)


@pytest.mark.parametrize("key", ["KEY_F8", "KEY_F7"])
def test_record_session_does_not_write_annotation_hotkey_edges(tmp_path, key):
    # Both recording shortcuts must disappear from game input and held snapshots.
    output_dir = tmp_path / "session"

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(
                    timestamp_s=0.0,
                    cursor_x=0,
                    cursor_y=0,
                ),
                GuiInputSnapshot(
                    timestamp_s=0.1,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=(key,),
                    capture_reason="key_press",
                ),
                GuiInputSnapshot(
                    timestamp_s=0.2,
                    cursor_x=0,
                    cursor_y=0,
                    capture_reason="key_release",
                ),
                GuiInputSnapshot(
                    timestamp_s=0.3,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=("KEY_A", key),
                    capture_reason="key_press",
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert len(steps) == 1 and steps[0]["timestamp_ms"] == 295
    assert not steps[0]["input_state"]["keys_down"]


def test_record_session_resume_overwrites_session_system_prompt(tmp_path):
    # 续录使用当前 GUI 值覆盖会话旧值，历史和新增 Step 训练时都读取同一字段。
    output_dir = tmp_path / "session"
    with RecordingSessionWriter(
        output_dir,
        system_prompt="旧系统提示词",
        source="screen",
        continuous_capture=_capture_metadata(),
    ):
        pass

    payload = run_test_recording_session(
        _args(output_dir, system_prompt="  新系统提示词  "),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0), GuiInputSnapshot(.1, 0, 0, keys_down=("KEY_A",))]
        ),
    )

    session = load_recording_session(output_dir)
    first, = payload["task_segments"]
    assert first["user_instruction"] == "" and first["start_step"] == 0
    assert first["end_step"] == payload["step_count"]
    assert session["session"]["system_prompt"] == "新系统提示词"
    recorder_payload = session["session"]["recorder"]
    assert recorder_payload["capture_mode"] == "continuous_frames_with_input_events"
    assert "interval_ms" not in recorder_payload


def test_record_session_refuses_to_append_pre_event_capture_to_old_timing_without_mutating_history(tmp_path):
    output_dir = tmp_path / "old-session"
    old_capture = {**_capture_metadata(), "observation_timing": "post_event", "main_frame_window_ms": 30,
                   "long_interval_threshold_ms": 1000, "late_observation_margin_ms": 30}
    with RecordingSessionWriter(output_dir, system_prompt="old", source="screen", continuous_capture=old_capture):
        pass
    original = (output_dir / "session.json").read_bytes()
    exported_capture = load_recording_session(output_dir)["session"]["recorder"]["continuous_capture"]
    assert exported_capture["observation_timing"] == "post_event"
    assert "long_interval_threshold_ms" not in exported_capture
    assert "late_observation_margin_ms" not in exported_capture
    with pytest.raises(ValueError, match="continuous capture config does not match"):
        run_test_recording_session(
            _args(output_dir, system_prompt="new"), frame_source=FakeFrameSource(width=16, height=8),
            input_poller=SequenceInputPoller([GuiInputSnapshot(timestamp_s=0., cursor_x=0, cursor_y=0)]))
    assert (output_dir / "session.json").read_bytes() == original
    assert tuple(iter_recording_input_events(output_dir)) == ()
    assert tuple(iter_recording_steps(output_dir)) == ()


def test_record_session_normal_finish_closes_existing_active_task(tmp_path):
    # 正常保存必须把仍活动的任务封闭到最终已提交 Step，形成可训练左闭右开区间。
    output_dir = tmp_path / "session"
    with RecordingSessionWriter(
        output_dir,
        system_prompt="旧系统提示词",
        source="screen",
        continuous_capture=_capture_metadata(),
    ) as writer:
        writer.start_task("进图杀怪")

    run_test_recording_session(
        _args(output_dir, system_prompt="新系统提示词"),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0), GuiInputSnapshot(.1, 0, 0, keys_down=("KEY_A",))]
        ),
    )

    session = load_recording_session(output_dir)
    assert session["session"]["system_prompt"] == "新系统提示词"
    assert session["task_segments"][0]["status"] == "achieved"
    assert session["task_segments"][0]["end_step"] == 1
    assert len(tuple(iter_recording_steps(output_dir))) == 1


def test_record_session_capture_region_defines_normalized_coordinate_space(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(
            output_dir,
            left=10,
            top=20,
            capture_width=16,
            capture_height=8,
            overwrite=True,
        ),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20), GuiInputSnapshot(.1, 10, 20, keys_down=("KEY_A",))]
        ),
    )

    session = load_recording_session(output_dir)
    steps = tuple(iter_recording_steps(output_dir))
    assert payload["ok"] is True
    assert session["session"]["capture"]["region"] == {
        "left": 10,
        "top": 20,
        "width": 16,
        "height": 8,
    }
    assert "recording_viewport" not in session["session"]["capture"]
    assert session["session"]["capture"]["coordinate_space"]["reference_width"] == 1500
    assert steps[0]["input_state"]["cursor"] == {
        "mode": "absolute_pointer",
        "x": 0,
        "y": 0,
        "coordinate": "capture_region_normalized",
        "reference_width": 1500,
        "reference_height": 1500,
    }


@pytest.mark.parametrize("initial_fps,initial_mib", ((60., 256), (120., 512)))
def test_record_session_append_continues_timestamp_without_process_gap(tmp_path, initial_fps, initial_mib):
    output_dir = tmp_path / "session"
    initial = _args(output_dir, overwrite=True)
    initial.continuous_capture_fps = initial_fps
    initial.capture_max_buffer_mib = initial_mib

    run_test_recording_session(
        initial,
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=1,
                    cursor_y=1,
                    keys_down=("KEY_A",),
                ),
            ]
        ),
    )
    original = {path: path.read_bytes() for path in (output_dir / "steps.jsonl", output_dir / "events.jsonl")}
    pictures = {path: path.read_bytes() for path in (output_dir / "frames").glob("*.png")}
    appended = run_test_recording_session(
        _args(output_dir, overwrite=False),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=3, cursor_y=3),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=4,
                    cursor_y=4,
                    keys_down=("KEY_B",),
                ),
            ]
        ),
    )

    assert all(path.read_bytes().startswith(data) for path, data in original.items())
    assert len(pictures) == 1 and all(path.read_bytes() == data for path, data in pictures.items())
    assert appended["recording_metrics"]["run_start_step"] == 1
    assert appended["recording_metrics"]["run_start_event"] == 1
    metadata = load_recording_session(output_dir)["session"]["recorder"]
    # Identical capture settings must not fuse separate recording runs.
    # Each run adds one real picture. Only the stop clock determines the append offset.
    assert metadata["recording_segments"] == [
        dict(start_step=0, end_step=1, start_event=0, end_event=1, end_us=160_000, history_break=True),
        dict(start_step=1, end_step=2, start_event=1, end_event=2, end_us=321_000, history_break=True),
    ]
    capture = metadata["continuous_capture"]
    assert capture["frames_per_second"] == 120.
    assert capture["max_buffer_bytes"] == 512 * 1024 * 1024
    assert "main_frame_window_ms" not in capture
    if initial_fps == 60.:
        previous, current = metadata["capture_segments"]
        assert previous["continuous_capture"]["frames_per_second"] == initial_fps
        assert previous["continuous_capture"]["max_buffer_bytes"] == initial_mib * 1024 * 1024
        assert (current["start_step"], current["start_event"]) == (1, 1)
        assert current["continuous_capture"] == capture
    steps = tuple(iter_recording_steps(output_dir))
    assert [step["step_index"] for step in steps] == [0, 1]
    assert [step["timestamp_ms"] for step in steps] == [125, 286]
    assert [step["dt_from_previous_observation_ms"] for step in steps] == [0, 161]
    assert [event["timestamp_ms"] for event in iter_recording_input_events(output_dir)] == [130, 291]


def test_next_recording_timestamp_ms_resolves_millisecond_rounding_collisions():
    # 首帧保留真实候选值；后续相同或倒退的取整结果至少前进 1ms。
    assert recorder.next_recording_timestamp_ms(0, previous_timestamp_ms=None) == 0
    assert recorder.next_recording_timestamp_ms(10, previous_timestamp_ms=10) == 11
    assert recorder.next_recording_timestamp_ms(9, previous_timestamp_ms=10) == 11
    assert recorder.next_recording_timestamp_ms(25, previous_timestamp_ms=10) == 25


def test_record_session_closes_internally_created_input_poller(tmp_path):
    output_dir = tmp_path / "session"
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
        ]
    )
    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=poller,
    )

    assert poller.closed is True


def test_input_poller_close_error_does_not_replace_recording_error():
    class FailingClosePoller:
        def close(self):
            raise OSError("close failed")

    with pytest.raises(ValueError, match="recording failed") as caught:
        with recorder.input_poller_lifetime(FailingClosePoller()):
            raise ValueError("recording failed")

    assert any(
        "input poller close also failed" in note
        for note in getattr(caught.value, "__notes__", ())
    )


def test_recording_output_lock_rejects_a_second_writer_and_releases_kernel_lock(
    tmp_path,
):
    # 同一 session 目录同时只能有一个录制进程，避免 PNG、JSONL 和 metadata 交叉写入。
    output_dir = tmp_path / "session"

    with recorder.recording_output_lock(output_dir):
        assert (output_dir / "recording.lock").exists()
        with pytest.raises(RuntimeError, match="already locked"):
            with recorder.recording_output_lock(output_dir):
                pass

    # 锁文件可长期保留，真正所有权由随文件句柄自动释放的操作系统锁决定。
    assert (output_dir / "recording.lock").exists()

    # 上一个上下文退出后，同一目录可以立即重新取得锁。
    with recorder.recording_output_lock(output_dir):
        pass


def test_recording_output_lock_reuses_unlocked_incomplete_lock_file(tmp_path):
    # 崩溃残留空文件没有内核锁，下一次录制应直接复用，而不是永久阻塞该目录。
    output_dir = tmp_path / "session"
    output_dir.mkdir()
    (output_dir / "recording.lock").write_text("", encoding="utf-8")

    with recorder.recording_output_lock(output_dir):
        # Windows 会阻止第二个文件句柄读取已锁定字节；能够进入上下文本身已经证明残留空文件可复用。
        pass

    # 锁释放后再读取诊断 payload，避免把 Windows 字节锁的共享读取限制误判成实现错误。
    payload = json.loads((output_dir / "recording.lock").read_text(encoding="utf-8"))
    assert payload["kind"] == "guipilot-production-recording"

    assert (output_dir / "recording.lock").exists()


def test_record_session_preserves_loop_error_when_async_writer_close_also_fails(
    tmp_path, monkeypatch
):
    # 清理失败不能覆盖截图线程的原始异常，否则现场只剩次生错误。
    original_async_writer = recorder.AsyncRecordingStepWriter
    class FailingAsyncWriter(original_async_writer):
        def close(self):
            super().close()
            raise OSError("异步写入器关闭失败")

    def fail_event_loop(*_args, **_kwargs):
        raise ValueError("事件消费失败")

    monkeypatch.setattr(recorder, "AsyncRecordingStepWriter", FailingAsyncWriter)
    monkeypatch.setattr(recorder, "_sample_next_input_state", fail_event_loop)

    with pytest.raises(ValueError, match="事件消费失败") as exc_info:
        run_test_recording_session(
            _args(tmp_path / "session", overwrite=True),
            frame_source=FakeFrameSource(width=16, height=8),
            input_poller=SequenceInputPoller(
                [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
            ),
        )

    assert any(
        "异步写入器关闭失败" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )


def test_record_session_control_file_pause_is_control_event_not_input_change(tmp_path):
    control_file = tmp_path / "control.json"
    control_file.write_text('{"command":"pause"}', encoding="utf-8")
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(
                timestamp_s=0.001, cursor_x=5, cursor_y=6, keys_down=("KEY_A",)
            ),
        ]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert snapshot == baseline
    assert control_action == "pause"
    assert observation["strategy"] == "control_pause_after_frame"
    assert not control_file.exists()


def test_record_session_control_file_finish_is_process_control_not_input_change(
    tmp_path,
):
    control_file = tmp_path / "control.json"
    control_file.write_text("finish", encoding="utf-8")
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [GuiInputSnapshot(timestamp_s=0.001, cursor_x=5, cursor_y=6)]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert snapshot == baseline
    assert control_action == "finish"
    assert observation["strategy"] == "control_finish_after_frame"
    assert not control_file.exists()


def test_record_session_consumes_queued_control_commands_in_filename_order(tmp_path):
    control_file = tmp_path / "control.json"
    pause_path = tmp_path / "control.json.00000000000000000001.a.command"
    resume_path = tmp_path / "control.json.00000000000000000002.b.command"
    pause_path.write_text('{"command":"pause"}', encoding="utf-8")
    resume_path.write_text('{"command":"resume"}', encoding="utf-8")

    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"pause", "finish"}
        )
        == "pause"
    )
    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"resume", "finish"}
        )
        == "resume"
    )
    assert not pause_path.exists()
    assert not resume_path.exists()


def test_record_session_control_command_survives_claim_cleanup_failure(
    tmp_path, monkeypatch
):
    control_file = tmp_path / "control.json"
    command_path = tmp_path / "control.json.00000000000000000001.a.command"
    command_path.write_text('{"command":"pause"}', encoding="utf-8")
    original_unlink = Path.unlink

    def fail_claim_cleanup(path: Path, *args, **kwargs) -> None:
        # 模拟 Windows 杀毒软件或索引器在读取后短暂占用已经认领的临时文件。
        if path.name.endswith(".consuming"):
            raise PermissionError("claim file is temporarily busy")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_claim_cleanup)

    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"pause", "finish"}
        )
        == "pause"
    )
    assert not command_path.exists()


def test_record_session_preserves_and_consumes_only_current_control_generation(
    tmp_path,
):
    control_file = tmp_path / "control.json"
    stale_path = tmp_path / "control.json.old.0001.a.command"
    current_path = tmp_path / "control.json.current.0002.b.command"
    stale_path.write_text('{"command":"finish","generation":"old"}', encoding="utf-8")
    current_path.write_text(
        '{"command":"pause","generation":"current"}', encoding="utf-8"
    )

    recorder.clear_control_file(control_file, preserve_generation="current")

    assert not stale_path.exists()
    assert current_path.exists()
    assert (
        recorder._consume_control_file_command(
            control_file,
            allowed={"pause", "finish"},
            control_generation="current",
        )
        == "pause"
    )


def test_sample_next_input_state_returns_hover_motion_before_later_button_edge():
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(timestamp_s=0.001, cursor_x=10, cursor_y=0),
            GuiInputSnapshot(
                timestamp_s=0.002,
                cursor_x=20,
                cursor_y=0,
                mouse_buttons_down=("MOUSE_LEFT",),
            ),
        ]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=None)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert control_action is None
    assert snapshot.cursor_x == 10
    assert snapshot.timestamp_s == .001
    assert snapshot.mouse_buttons_down == ()
    assert observation["strategy"] == "input_event"
    assert observation["changed"] is True
    pressed, _observation, action = recorder._sample_next_input_state(
        poller, baseline=snapshot, args=args, frame_step=3, frame_timestamp_ms=30)
    assert action is None
    assert pressed.timestamp_s == .002 and pressed.cursor_x == 20
    assert pressed.mouse_buttons_down == ("MOUSE_LEFT",)


def test_cursor_only_motion_without_held_button_requires_capture():
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    moved = GuiInputSnapshot(
        timestamp_s=0.003,
        cursor_x=30,
        cursor_y=0,
    )

    assert recorder._snapshot_requires_capture(baseline, moved) is True


def test_mouse_drag_middle_points_also_open_visual_decisions():
    # press 已经形成上一张严格对齐的事件帧。
    pressed = GuiInputSnapshot(
        timestamp_s=1.0,
        cursor_x=10,
        cursor_y=10,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_press",
    )

    # 快速拖拽和慢速拖拽都按实际消息取图。
    dense_drag = GuiInputSnapshot(
        timestamp_s=1.02,
        cursor_x=20,
        cursor_y=20,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_drag",
    )

    # 没有额外节流。
    sampled_drag = GuiInputSnapshot(
        timestamp_s=1.05,
        cursor_x=40,
        cursor_y=40,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_drag",
    )

    # release 是离散边沿，即使紧跟上一帧也必须捕获。
    released = GuiInputSnapshot(
        timestamp_s=1.021,
        cursor_x=21,
        cursor_y=21,
        mouse_buttons_down=(),
        capture_reason="mouse_release",
    )

    assert recorder._snapshot_requires_capture(pressed, dense_drag) is True
    assert recorder._snapshot_requires_capture(pressed, sampled_drag) is True
    assert recorder._snapshot_requires_capture(pressed, released) is True


def test_record_session_pause_until_resume_records_pause_segment(tmp_path):
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    session_dir = tmp_path / "session"
    control_file = tmp_path / "control.json"
    control_file.write_text("resume", encoding="utf-8")
    poller = SequenceInputPoller(
        [GuiInputSnapshot(timestamp_s=0.001, cursor_x=1, cursor_y=2)]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    with RecordingSessionWriter(
        session_dir,
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(timestamp_s=0, cursor_x=0, cursor_y=0),
            timestamp_ms=0,
        )
        snapshot, finish_requested, pause_duration_ms = (
            recorder._pause_until_resume_or_finish(
                writer,
                poller,
                args=args,
            )
        )

    session = load_recording_session(session_dir)
    assert finish_requested is False
    assert pause_duration_ms >= 0
    assert snapshot.cursor_x == 1
    assert len(session["pause_segments"]) == 1


def test_recording_loop_never_writes_pictures_without_input(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "session"
    operation_order: list[str] = []
    original_write_step = recorder.AsyncRecordingStepWriter.write_step

    def record_write_step(self, *args, **kwargs):
        operation_order.append("write")
        return original_write_step(self, *args, **kwargs)

    def request_finish(_poller, *, baseline, **_kwargs):
        operation_order.append("wait")
        return (
            baseline,
            {"strategy": "control_finish_after_frame", "changed": False},
            "finish",
        )

    monkeypatch.setattr(
        recorder.AsyncRecordingStepWriter, "write_step", record_write_step
    )
    monkeypatch.setattr(recorder, "_sample_next_input_state", request_finish)

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
        ),
    )

    assert operation_order == ["wait"]
    assert len(tuple(iter_recording_steps(output_dir))) == 0


def test_record_session_parser_no_longer_exposes_test_backend_switches(capsys):
    with pytest.raises(SystemExit) as exc_info:
        recorder.main(["--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--source" not in output
    assert "--input {" not in output
    assert "--input INPUT" not in output
    assert "--action-window-ms" not in output
    assert "--max-steps" not in output


def test_record_session_parser_uses_shared_continuous_capture_defaults(tmp_path):
    args = recorder.build_arg_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path / "session"),
            "--system-prompt",
            "测试系统提示词",
        ]
    )
    assert not hasattr(args, "continuous_capture_enabled")
    assert args.continuous_capture_fps == 120.0
    assert recorder._continuous_capture_config_from_args(args) == ContinuousCaptureConfig()
    assert ContinuousCaptureConfig().ring_capacity == 242
    assert not hasattr(args, "event_main_frame_window_ms")
    assert not hasattr(args, "long_interval_threshold_ms")
    assert not hasattr(args, "late_observation_margin_ms")
    assert args.capture_callback_lateness_ms == 100
    assert args.capture_ring_seconds == 2.0
    assert args.capture_max_buffer_mib == 512


@pytest.mark.parametrize("legacy_flag", ("--continuous-capture", "--no-continuous-capture"))
def test_record_session_parser_has_one_capture_path_not_a_format_switch(tmp_path, legacy_flag):
    with pytest.raises(SystemExit) as caught:
        recorder.build_arg_parser().parse_args([
            "--output-dir", str(tmp_path / "session"),
            "--system-prompt", "测试系统提示词", legacy_flag,
        ])
    assert caught.value.code == 2


@pytest.mark.parametrize("legacy_flag", (
    "--long-interval-threshold-ms", "--late-observation-margin-ms", "--event-main-frame-window-ms",
))
def test_record_session_parser_rejects_removed_capture_controls(tmp_path, legacy_flag):
    with pytest.raises(SystemExit) as error:
        recorder.build_arg_parser().parse_args([
            "--output-dir", str(tmp_path), "--system-prompt", "test", legacy_flag, "30"])
    assert error.value.code == 2
    assert not (tmp_path / "session").exists()


def test_wheel_interval_event_is_detected_only_on_the_new_snapshot():
    consumed = GuiInputSnapshot(
        timestamp_s=1.0,
        cursor_x=10,
        cursor_y=20,
        wheel_delta_y=1,
    )
    idle = GuiInputSnapshot(timestamp_s=1.1, cursor_x=10, cursor_y=20)
    new_wheel = GuiInputSnapshot(
        timestamp_s=1.2,
        cursor_x=10,
        cursor_y=20,
        wheel_delta_y=-1,
    )

    # 已消费增量从 1 回到 0 不是新事件，不能额外生成一帧。
    assert recorder._snapshots_differ(consumed, idle) is False
    assert recorder._snapshot_has_non_cursor_input_change(consumed, idle) is False

    # 新 snapshot 携带非零增量时才触发当前 transition 的滚轮事件。
    assert recorder._snapshots_differ(idle, new_wheel) is True
    assert recorder._snapshot_has_non_cursor_input_change(idle, new_wheel) is True


def test_validate_args_requires_control_file_for_generation(tmp_path):
    # generation 只用于隔离 control file 队列，不能作为孤立 CLI 参数出现。
    args = _args(tmp_path / "session")
    args.control_generation = "generation-1"

    with pytest.raises(ValueError, match="requires control-file"):
        recorder._validate_args(args)


@pytest.mark.parametrize("generation", ("", "bad generation", "../escape", "中文"))
def test_validate_args_rejects_unsafe_control_generation(tmp_path, generation):
    # generation 会进入文件名，生产 CLI 仅接受不会改变目录或 glob 语义的 ASCII 字符。
    args = _args(tmp_path / "session")
    args.control_file = tmp_path / "recording-control.json"
    args.control_generation = generation

    with pytest.raises(ValueError, match="ASCII letters"):
        recorder._validate_args(args)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("input_poll_ms", "5", "input-poll-ms must be an integer"),
        (
            "coordinate_reference_width",
            False,
            "coordinate reference width/height must be integers",
        ),
        ("capture_width", 16.5, "viewport coordinates and dimensions must be integers"),
        (
            "system_prompt",
            None,
            "title, description, and system-prompt must be strings",
        ),
        ("overwrite", 1, "overwrite must be a boolean"),
    ),
)
def test_validate_args_rejects_lossy_type_coercion(tmp_path, field, value, message):
    args = _args(
        tmp_path / "session",
        left=0,
        top=0,
        capture_width=16,
        capture_height=8,
    )
    setattr(args, field, value)

    with pytest.raises(ValueError, match=message):
        recorder._validate_args(args)


def test_record_session_refuses_unconfirmed_dpi_coordinate_mode(tmp_path, monkeypatch):
    # DPI awareness 失败时继续录制会让选框、截图和鼠标坐标使用不同单位，必须在创建 session 前停止。
    monkeypatch.setattr(recorder, "configure_windows_dpi_awareness", lambda: False)

    with pytest.raises(RuntimeError, match="DPI"):
        run_test_recording_session(
            _args(tmp_path / "session"),
            frame_source=FakeFrameSource(width=16, height=8),
            input_poller=SequenceInputPoller(
                [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
            ),
        )

    assert not (tmp_path / "session").exists()


@pytest.mark.parametrize("queue_size", (True, 1.5, "4"))
def test_async_recording_writer_rejects_non_integer_queue_capacity(
    tmp_path, queue_size
):
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        with pytest.raises(ValueError, match="must be an integer"):
            recorder.AsyncRecordingStepWriter(writer, max_queue_size=queue_size)


def test_async_recording_writer_fails_when_queue_stays_full_after_recovery_window(
    tmp_path,
):
    # 不启动真实消费者，构造“线程存活且队列持续满载”的状态，验证生产对齐保护分支。
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        async_writer = recorder.AsyncRecordingStepWriter(
            writer,
            max_queue_size=1,
        )
        async_writer.started = True
        async_writer.thread.is_alive = lambda: True
        async_writer.queue.put_nowait(object())

        with pytest.raises(RuntimeError, match="input/frame misalignment"):
            async_writer.write_step(
                frame=np.zeros((8, 16, 3), dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=0.0, cursor_x=0, cursor_y=0
                ),
                timestamp_ms=0,
                input_observation={"strategy": "input_event", "changed": True},
            )

        # 测试直接操纵内部状态，手工恢复后再离开 writer context。
        async_writer.started = False
        async_writer.closed = True


def test_async_recording_writer_recovers_from_transient_full_queue(
    tmp_path,
    monkeypatch,
):
    # 第一帧写入被短暂挂起，用容量为 1 的队列稳定制造瞬时满载。
    first_write_started = threading.Event()
    release_first_write = threading.Event()

    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        original_write_step = writer.write_step

        def delayed_first_write(*args, **kwargs):
            if not first_write_started.is_set():
                first_write_started.set()
                if not release_first_write.wait(timeout=1.0):
                    raise RuntimeError("test writer release timed out")
            return original_write_step(*args, **kwargs)

        monkeypatch.setattr(writer, "write_step", delayed_first_write)

        async_writer = recorder.AsyncRecordingStepWriter(
            writer,
            max_queue_size=1,
        )
        async_writer.start()

        frame = np.zeros((8, 16, 3), dtype=np.uint8)

        # 第一帧由消费者取走后停在测试屏障中。
        async_writer.write_step(
            frame=frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=0,
                cursor_y=0,
            ),
            timestamp_ms=0,
            input_observation={"strategy": "input_event", "changed": True},
        )
        assert first_write_started.wait(timeout=1.0)

        # 第二帧占满唯一队列槽。
        async_writer.write_step(
            frame=frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.001,
                cursor_x=1,
                cursor_y=1,
            ),
            timestamp_ms=1,
            input_observation={"strategy": "input_event", "changed": True},
        )

        # 20ms 后恢复消费者；第三帧应在生产恢复窗口内成功入队，而不是立即终止录制。
        release_timer = threading.Timer(0.02, release_first_write.set)
        release_timer.start()
        try:
            async_writer.write_step(
                frame=frame,
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=0.002,
                    cursor_x=2,
                    cursor_y=2,
                ),
                timestamp_ms=2,
                input_observation={"strategy": "input_event", "changed": True},
            )
        finally:
            release_timer.join(timeout=1.0)

        async_writer.close()

    assert len(tuple(iter_recording_steps(tmp_path / "session"))) == 3


def test_async_recording_writer_cannot_restart_after_close(tmp_path):
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        async_writer = recorder.AsyncRecordingStepWriter(writer)
        async_writer.close()

        with pytest.raises(RuntimeError, match="is closed"):
            async_writer.start()


def test_async_writer_releases_continuous_frame_lease_after_persist_ack(tmp_path):
    timeline = ContinuousFrameTimeline(
        ContinuousCaptureConfig(
            frames_per_second=60,
            callback_lateness_ms=0,
            ring_seconds=1.0,
        )
    )
    timeline.publish_frame(
        np.zeros((8, 16, 3), dtype=np.uint8),
        capture_started_s=0.0,
        capture_ended_s=0.01,
        input_snapshot=GuiInputSnapshot(0.01, 0, 0),
    )
    lease = timeline.acquire_earliest_frame(
        started_at_s=0.0,
        ended_at_s=0.02,
        timeout_s=0.0,
    )
    assert lease is not None

    with RecordingSessionWriter(
        tmp_path / "continuous-ack",
        system_prompt="测试系统提示词",
        overwrite=True,
        continuous_capture={
            "frames_per_second": 60.0,
            "observation_timing": "pre_event",
            "callback_lateness_ms": 0,
            "ring_seconds": 1.0,
        },
        capture_width=16,
        capture_height=8,
    ) as writer:
        persist_started = threading.Event()
        allow_persist = threading.Event()
        original_write_step = writer.write_step

        def delayed_write_step(*args, **kwargs):
            persist_started.set()
            if not allow_persist.wait(timeout=1.0):
                raise RuntimeError("persist test barrier timed out")
            return original_write_step(*args, **kwargs)

        writer.write_step = delayed_write_step
        async_writer = recorder.AsyncRecordingStepWriter(writer)
        async_writer.start()
        async_writer.write_step(
            frame=lease.rgb_frame,
            input_snapshot=lease.input_snapshot,
            timestamp_ms=10,
            input_observation={
                "strategy": "event_primary",
                "frame_role": "event_primary",
                "changed": True,
            },
            frame_lease=lease,
        )
        assert persist_started.wait(timeout=1.0)
        timeline.close()
        assert timeline.live_frame_bytes > 0
        allow_persist.set()
        async_writer.close()

    assert lease.released is True
    assert timeline.live_frame_bytes == 0
    with pytest.raises(RuntimeError, match="lease was released"):
        _ = lease.rgb_frame


def run_test_recording_session(
    args,
    *,
    frame_source,
    input_poller,
):
    # Both independent input and frame sources are deterministic. The production
    # continuous timeline still selects/persists its own PRE-event/terminal frames.
    consume_control_command = recorder._consume_control_file_command

    class DeterministicSampler:
        def __init__(self, *, timeline, **_kwargs):
            self.timeline = timeline

        def start(self):
            samples = []
            snapshots = input_poller.snapshots
            for index, snapshot in enumerate(snapshots):
                if index:
                    previous = snapshots[index - 1]
                    gap = snapshot.timestamp_s - previous.timestamp_s
                    # A sampler sees the held PRE-event state, not the action
                    # that the later Raw Input callback will report.
                    before_s = snapshot.timestamp_s - min(.005, max(0., gap) / 2)
                    samples.append((before_s, previous))
                samples.append((snapshot.timestamp_s + .0001, snapshot))
            samples.append((snapshots[-1].timestamp_s + .04, snapshots[-1]))
            for capture_s, snapshot in sorted(samples, key=lambda item: item[0]):
                sampled_state = GuiInputSnapshot(
                    timestamp_s=capture_s, cursor_x=snapshot.cursor_x, cursor_y=snapshot.cursor_y,
                    keys_down=snapshot.keys_down, mouse_buttons_down=snapshot.mouse_buttons_down,
                )
                self.timeline.publish_frame(
                    frame_source.frame(),
                    capture_started_s=capture_s,
                    capture_ended_s=capture_s,
                    input_sample_timestamp_s=capture_s,
                    input_snapshot=sampled_state,
                )

        def set_paused(self, _paused):
            pass

        def close(self):
            pass

    def consume_control_or_finish(
        control_file,
        *,
        allowed,
        control_generation=None,
    ):
        command = consume_control_command(
            control_file,
            allowed=allowed,
            control_generation=control_generation,
        )
        if command is not None:
            return command
        if input_poller.exhausted and "finish" in allowed:
            return "finish"
        return None

    # 只替换生产依赖的构造结果；run_recording_session 仍执行唯一生产代码路径。
    with (
        patch.object(
            recorder,
            "create_recording_source",
            return_value=frame_source,
        ) as factory,
        patch.object(
            recorder,
            "_default_input_poller",
            return_value=input_poller,
        ),
        patch.object(recorder, "ContinuousFrameSampler", DeterministicSampler),
        patch.object(recorder.time, "perf_counter", side_effect=lambda: (
            input_poller.current_snapshot.timestamp_s + .03
            if input_poller.current_snapshot is not None else 0.0
        )),
        patch.object(
            recorder,
            "_consume_control_file_command",
            side_effect=consume_control_or_finish,
        ),
    ):
        result = recorder.run_recording_session(args)
        factory.assert_called_once_with(region=recorder._region_from_args(args))
        return result


def _args(
    output_dir,
    *,
    input_poll_ms=5,
    left=None,
    top=None,
    capture_width=None,
    capture_height=None,
    system_prompt="测试系统提示词",
    overwrite=False,
):
    return SimpleNamespace(
        output_dir=output_dir,
        input_poll_ms=input_poll_ms,
        control_file=None,
        left=left,
        top=top,
        capture_width=capture_width,
        capture_height=capture_height,
        coordinate_reference_width=1500,
        coordinate_reference_height=1500,
        title="",
        description="",
        system_prompt=system_prompt,
        overwrite=overwrite,
        json_output=False,
    )


class FakeFrameSource:
    def __init__(self, *, width: int, height: int):
        self.width = width
        self.height = height
        self.step_index = 0

    def frame(self):
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = self.step_index
        self.step_index += 1
        return frame


class SequenceInputPoller:
    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.index = 0
        self.current_snapshot = None
        self.closed = False

    @property
    def exhausted(self):
        return self.index >= len(self.snapshots)

    def wait_for_event(self, _timeout_s):
        return not self.exhausted

    def snapshot(self, *, timestamp_s=None):
        if self.index >= len(self.snapshots):
            raise StopIteration
        snapshot = self.snapshots[self.index]
        self.index += 1
        self.current_snapshot = snapshot
        if timestamp_s is None:
            return snapshot
        return GuiInputSnapshot(
            timestamp_s=timestamp_s,
            cursor_x=snapshot.cursor_x,
            cursor_y=snapshot.cursor_y,
            keys_down=snapshot.keys_down,
            mouse_buttons_down=snapshot.mouse_buttons_down,
            wheel_delta_x=snapshot.wheel_delta_x,
            wheel_delta_y=snapshot.wheel_delta_y,
            capture_reason=snapshot.capture_reason,
        )

    def discard_pending_events(self):
        if not self.exhausted:
            return self.snapshot()
        if self.current_snapshot is None:
            raise StopIteration
        return self.current_snapshot

    def current_state_snapshot(self, *, timestamp_s=None):
        # The sampler does not consume queued edges when observing held state.
        snapshot = self.current_snapshot or self.snapshots[0]
        return GuiInputSnapshot(
            timestamp_s=snapshot.timestamp_s if timestamp_s is None else timestamp_s,
            cursor_x=snapshot.cursor_x,
            cursor_y=snapshot.cursor_y,
            keys_down=snapshot.keys_down,
            mouse_buttons_down=snapshot.mouse_buttons_down,
        )

    def drain_pending_events_through(self, cutoff_s):
        drained = []
        while not self.exhausted and self.snapshots[self.index].timestamp_s <= cutoff_s:
            drained.append(self.snapshot())
        return tuple(drained)

    def close(self):
        self.closed = True
