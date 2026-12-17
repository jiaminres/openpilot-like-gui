from collections import deque
from types import SimpleNamespace
import threading
from unittest.mock import patch

import numpy as np
import pytest

from guipilot.capture import ContinuousCaptureConfig, ContinuousFrameTimeline, GuiInputSnapshot
from guipilot.capture import iter_recording_input_events, iter_recording_steps, load_recording_session
from guipilot.capture.input_state import RawInputStateEvent, WindowsRawInputStatePoller
from guipilot.recorder import record_session as recorder
from guipilot.recorder.recording_page import RecordingPageMixin
from guipilot.recorder.review_loading import ReviewLoadingMixin
from guipilot.recorder.review_player import ReviewPlayerMixin
from tests.test_record_session import SequenceInputPoller, FakeFrameSource, _args, run_test_recording_session


class Value:
    def __init__(self, value):
        self.value = value
    def get(self):
        return self.value
    def set(self, value):
        self.value = value


def test_atomic_boundary_drain_preserves_future_edges_and_frozen_data():
    poller = WindowsRawInputStatePoller.__new__(WindowsRawInputStatePoller)
    poller._error = None
    poller._lock = threading.Lock()
    poller.cursor_backend = SimpleNamespace(cursor_pos=lambda: (999, 999))
    down = RawInputStateEvent(("KEY_A",), (), .100, "key_press", (10, 20))
    up = RawInputStateEvent((), (), .105, "key_release", (12, 24), wheel_delta_y=1)
    future = RawInputStateEvent(("KEY_B",), (), .200, "key_press", (50, 60))
    poller.pending_state_events = deque((down, up, future))
    drained = poller.drain_pending_events_through(.110)
    assert [s.timestamp_s for s in drained] == [.100, .105]
    assert [s.keys_down for s in drained] == [("KEY_A",), ()]
    assert [(s.cursor_x, s.cursor_y) for s in drained] == [(10, 20), (12, 24)]
    assert drained[-1].wheel_delta_y == 1
    assert list(poller.pending_state_events) == [future]


def test_paused_edges_are_discarded_not_replayed_as_recorded_input():
    poller = WindowsRawInputStatePoller.__new__(WindowsRawInputStatePoller)
    poller._error = None
    poller._lock = threading.Lock()
    poller.cursor_backend = SimpleNamespace(cursor_pos=lambda: (10, 20))
    poller.keys_down, poller.mouse_buttons_down = {"KEY_B"}, set()
    poller.wheel_raw_delta_x = poller.wheel_raw_delta_y = 0
    poller.pending_state_events = deque((
        RawInputStateEvent(("KEY_A",), (), .1, "key_press"),
        RawInputStateEvent((), (), .11, "key_release"),
        RawInputStateEvent(("KEY_B",), (), .15, "key_press"),
    ))
    before_pause = poller.drain_pending_events_through(.12)
    resumed = poller.discard_pending_events(timestamp_s=.2)
    assert [event.timestamp_s for event in before_pause] == [.1, .11]
    assert resumed.keys_down == ("KEY_B",)
    assert not poller.pending_state_events
    assert poller.drain_pending_events_through(.3) == ()


def _run_boundary_session(tmp_path, *, task=False, idle=False, first_event=False, noop_task=False,
                          missing_terminal=False):
    root = tmp_path / "session"
    snapshots = [GuiInputSnapshot(0., 0, 0)]
    if not idle:
        snapshots += [GuiInputSnapshot(.1, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                      GuiInputSnapshot(.105, 0, 0, capture_reason="key_release"),
                      GuiInputSnapshot(.125, 0, 0, keys_down=("KEY_B",), capture_reason="key_press")]
    elif first_event:
        snapshots.append(GuiInputSnapshot(10.,0,0,keys_down=("KEY_B",),capture_reason="key_press"))
    poller = SequenceInputPoller(snapshots)
    poller.discard_calls = 0
    original_discard = poller.discard_pending_events
    def discard():
        poller.discard_calls += 1
        return original_discard()
    poller.discard_pending_events = discard
    clock = [.1 if noop_task else 10.04 if first_event else 10. if idle else .12 if task else .110]

    class Sampler:
        def __init__(self, *, timeline, **kwargs):
            self.timeline = timeline
        def start(self):
            # The visual clock is independent of Raw Input. In particular the
            # loading-ready frame predates the first click and is not an idle
            # auxiliary observation. Supply a real post-finish frame as well.
            if idle:
                stamps = [(.001, ()), (9.95, ()), (10.01, ("KEY_B",) if first_event else ())]
                if first_event and not missing_terminal:
                    stamps.append((10.05, ("KEY_B",)))
            else:
                stamps = [(.001, ()), (.095, ()), (.102, ("KEY_A",)), (.111, ()), (.115, ()),
                          (.120, ()), (.130, ("KEY_B",)), (.260, ("KEY_B",))]
            for index, (time, keys) in enumerate(stamps):
                self.timeline.publish_frame(np.full((8, 16, 3), index+1, dtype=np.uint8),
                    capture_started_s=time, capture_ended_s=time,
                    input_snapshot=GuiInputSnapshot(time, 0, 0, keys_down=keys))
        def close(self):
            pass
        def set_paused(self, value):
            pass

    controls = deque([recorder.RecorderControlCommand("task_switch", {"user_instruction": "next"}),
                      recorder.RecorderControlCommand("finish")]) if task else deque([recorder.RecorderControlCommand("finish")])
    if noop_task:
        controls.appendleft(recorder.RecorderControlCommand("task_end"))
    def command(*_args, **_kwargs):
        if task and len(controls) == 1:
            clock[0] = .25
        if noop_task and len(controls) == 1:
            clock[0] = 10.
        return controls.popleft()
    args = _args(root, overwrite=True)
    args.capture_callback_lateness_ms = 0
    with patch.object(recorder, "create_recording_source", return_value=FakeFrameSource(width=16,height=8)), \
         patch.object(recorder, "_default_input_poller", return_value=poller), \
         patch.object(recorder, "ContinuousFrameSampler", Sampler), \
         patch.object(recorder, "_consume_control_file_command", side_effect=command), \
         patch.object(recorder.time, "perf_counter", side_effect=lambda: clock[0]):
        payload = recorder.run_recording_session(args)
    return root, poller, payload


def test_finish_saves_queued_down_up_before_cutoff_and_not_future_input(tmp_path):
    root, poller, _payload = _run_boundary_session(tmp_path)
    events = tuple(iter_recording_input_events(root))
    assert [event["timestamp_us"] for event in events] == [100_000, 105_000]
    assert [event["input_state"]["keys_down"] for event in events] == [["KEY_A"], []]
    assert poller.index == 3  # KEY_B at 125ms remains after the 110ms stop cutoff.
    assert poller.discard_calls == 1  # Only the initial pre-recording reset.
    # The stop at 110ms takes the 111ms frame, not a delayed observation
    # shifted to 115ms by the last edge (105ms) plus a quality threshold.
    terminal = tuple(iter_recording_steps(root))[-1]["input_observation"]
    assert terminal["frame_role"] == "terminal_snapshot"
    assert terminal["capture_ended_us"] == 111_000
    assert load_recording_session(root)["session"]["recorder"]["recording_segments"] == [
        dict(start_step=0, end_step=4, start_event=0, end_event=2, end_us=110_000)]


def test_task_boundary_preserves_future_fifo_and_does_not_duplicate_same_frame(tmp_path):
    root, poller, _payload = _run_boundary_session(tmp_path, task=True)
    events = tuple(iter_recording_input_events(root))
    steps = tuple(iter_recording_steps(root))
    assert [event["timestamp_us"] for event in events] == [100_000, 105_000, 125_000]
    assert poller.discard_calls == 1
    frame_ids = [step["input_observation"]["frame_id"] for step in steps]
    assert len(set(frame_ids)) == len(frame_ids)
    assert [step["timestamp_ms"] for step in steps] == [1, 95, 102, 120, 260]
    assert steps[-1]["input_observation"]["frame_role"] == "terminal_snapshot"
    assert load_recording_session(root)["task_segments"][0]["user_instruction"] == "next"


def test_idle_finish_saves_only_real_terminal_without_dummy_input_or_late_observation(tmp_path):
    root, _poller, payload = _run_boundary_session(tmp_path, idle=True)
    steps = tuple(iter_recording_steps(root))
    assert [step["timestamp_ms"] for step in steps] == [1, 10010]
    assert steps[-1]["input_observation"]["frame_role"] == "terminal_snapshot"
    assert "event_index" not in steps[-1]["input_observation"]
    assert list(iter_recording_input_events(root)) == []
    assert payload["event_count"] == 0
    assert payload["recording_metrics"]["terminal_observation_available"] is True


def test_initial_loading_ready_before_first_click_is_kept(tmp_path):
    root, _poller, payload = _run_boundary_session(tmp_path, idle=True, first_event=True)
    steps = tuple(iter_recording_steps(root))
    assert [step["timestamp_ms"] for step in steps] == [1, 9950, 10050]
    observation = steps[1]["input_observation"]
    assert observation["frame_role"] == "event_primary"
    assert observation["event_index"] == 0
    assert observation["pre_event_frame_age_us"] == 50_000
    assert "pre_event_window_met" not in observation
    assert "pre_event_target_window_us" not in observation
    assert steps[-1]["input_observation"]["frame_role"] == "terminal_snapshot"
    # Frame2 is the actual ready screen, not the post-click frame3. It appears
    # only when the click opens a decision, never as an extra idle sample.
    from PIL import Image
    with Image.open(root / steps[1]["frame"]["path"]) as image:
        assert np.asarray(image)[0, 0].tolist() == [2, 2, 2]
    events = tuple(iter_recording_input_events(root))
    assert len(events) == 1 and events[0]["timestamp_us"] == 10_000_000
    assert payload["event_count"] == 1


def test_missing_terminal_uses_real_timeout_not_a_frozen_frame_clock(tmp_path):
    root, _poller, payload = _run_boundary_session(
        tmp_path, idle=True, first_event=True, missing_terminal=True)
    steps = tuple(iter_recording_steps(root))
    assert [step["timestamp_ms"] for step in steps] == [1, 9950]
    assert all(step["input_observation"]["frame_role"] != "terminal_snapshot" for step in steps)
    assert payload["recording_metrics"]["terminal_observation_available"] is False
    assert payload["recording_metrics"]["terminal_frame_missing"] is True
    assert [event["timestamp_us"] for event in iter_recording_input_events(root)] == [10_000_000]
    previous, = load_recording_session(root)["session"]["recorder"]["recording_segments"]
    assert previous == dict(start_step=0, end_step=2, start_event=0, end_event=1, end_us=10_040_000)
    # The next run starts after the stop, not the earlier last saved frame/event.
    run_test_recording_session(
        _args(root), frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller([GuiInputSnapshot(0., 0, 0)]))
    first, second = load_recording_session(root)["session"]["recorder"]["recording_segments"]
    assert first == previous and second["start_step"] == 2 and second["start_event"] == 1
    initial = tuple(iter_recording_steps(root))[2]["input_observation"]
    assert initial["capture_ended_us"] > first["end_us"]


def test_failed_terminal_grab_keeps_stop_clock_and_propagates_capture_error(tmp_path):
    original = ContinuousFrameTimeline.acquire_earliest_frame

    def fail_on_terminal(self, **options):
        if options["started_at_s"] > 0:
            raise RuntimeError("terminal capture failed")
        return original(self, **options)

    with patch.object(ContinuousFrameTimeline, "acquire_earliest_frame", fail_on_terminal):
        with pytest.raises(RuntimeError, match="terminal capture failed"):
            _run_boundary_session(tmp_path)
    root = tmp_path / "session"
    segment, = load_recording_session(root)["session"]["recorder"]["recording_segments"]
    assert segment == dict(start_step=0, end_step=3, start_event=0, end_event=2, end_us=110_000)
    assert len(tuple(iter_recording_steps(root))) == 3


def test_task_end_without_active_task_does_not_destroy_initial_wait_span(tmp_path):
    root, _poller, _payload = _run_boundary_session(tmp_path, idle=True, noop_task=True)
    assert [step["timestamp_ms"] for step in iter_recording_steps(root)] == [1,10010]
    assert tuple(iter_recording_input_events(root)) == ()


@pytest.mark.parametrize("finish_while_paused", [False, True])
def test_full_pause_boundary_saves_before_pause_but_not_paused_edges(tmp_path, finish_while_paused):
    root = tmp_path / "paused-session"
    clock = [.120126]
    class Poller(SequenceInputPoller):
        def discard_pending_events(self):
            if self.index == 0:
                return self.snapshot()
            while not self.exhausted and self.snapshots[self.index].timestamp_s <= clock[0]:
                self.snapshot()
            return GuiInputSnapshot(clock[0], 0, 0, keys_down=self.current_snapshot.keys_down)
        def wait_for_event(self, timeout):
            if not self.exhausted:
                clock[0] = max(clock[0], self.snapshots[self.index].timestamp_s)
            return not self.exhausted
    poller = Poller([
        GuiInputSnapshot(0.,0,0),
        GuiInputSnapshot(.1,0,0,keys_down=("KEY_A",),capture_reason="key_press"),
        GuiInputSnapshot(.105,0,0,capture_reason="key_release"),
        GuiInputSnapshot(.15,0,0,keys_down=("KEY_B",),capture_reason="key_press"),
        GuiInputSnapshot(.3,0,0,keys_down=("KEY_B","KEY_C"),capture_reason="key_press"),
        GuiInputSnapshot(.5,0,0,keys_down=("KEY_D",),capture_reason="key_press"),
    ])
    class Sampler:
        def __init__(self, *, timeline, **kwargs):
            self.timeline = timeline
        def start(self):
            for stamp, keys in ((.001,()),(.095,()),(.102,("KEY_A",)),(.115,()),(.21,("KEY_B",)),
                                (.295,("KEY_B",)),(.31,("KEY_B","KEY_C")),(.36,("KEY_B","KEY_C"))):
                self.timeline.publish_frame(np.zeros((8,16,3),dtype=np.uint8),capture_started_s=stamp,
                    capture_ended_s=stamp,input_snapshot=GuiInputSnapshot(stamp,0,0,keys_down=keys))
        def close(self):
            pass
        def set_paused(self, paused):
            pass
    calls = [0]
    def command(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            return recorder.RecorderControlCommand("pause")
        if calls[0] == 2:
            return recorder.RecorderControlCommand("finish" if finish_while_paused else "resume")
        if calls[0] == 3:
            return None
        clock[0] = .35
        return recorder.RecorderControlCommand("finish")
    args = _args(root, overwrite=True)
    args.capture_callback_lateness_ms = 0
    with patch.object(recorder,"create_recording_source",return_value=FakeFrameSource(width=16,height=8)), \
         patch.object(recorder,"_default_input_poller",return_value=poller), \
         patch.object(recorder,"ContinuousFrameSampler",Sampler), \
         patch.object(recorder,"_consume_control_file_command",side_effect=command), \
         patch.object(recorder.time,"perf_counter",side_effect=lambda:clock[0]), \
         patch.object(recorder.time,"sleep",side_effect=lambda seconds:clock.__setitem__(0,.2)):
        recorder.run_recording_session(args)
    events = tuple(iter_recording_input_events(root))
    session = load_recording_session(root)
    segments = session["session"]["recorder"]["recording_segments"]
    assert segments[0] == dict(start_step=0, end_step=3, start_event=0, end_event=2, end_us=120_126)
    assert session["pause_segments"][0]["duration_ms"] == 80
    if finish_while_paused:
        assert len(segments) == 1
        assert len(tuple(iter_recording_steps(root))) == 3
        assert [event["timestamp_us"] for event in events] == [100_000, 105_000]
        return
    # Do not round away the 126us remainder when the pause is excluded.
    assert segments[1:] == [
        dict(start_step=3, end_step=6, start_event=2, end_event=3, end_us=270_126)]
    assert [event["timestamp_us"] for event in events] == [100_000,105_000,220_126]
    assert [event["input_state"]["keys_down"] for event in events] == [["KEY_A"],[],["KEY_B","KEY_C"]]
    steps = tuple(iter_recording_steps(root))
    assert [step["timestamp_ms"] for step in steps] == [1,95,102,130,215,280]
    assert steps[3]["input_observation"]["frame_role"] == "resume_snapshot"
    assert steps[-1]["input_observation"]["frame_role"] == "terminal_snapshot"
    assert poller.index == 5 and poller.snapshots[poller.index].timestamp_s == .5


def test_pre_event_frame_lease_survives_close_until_explicit_persist_ack():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(callback_lateness_ms=0))
    timeline.publish_frame(np.zeros((8, 16, 3),dtype=np.uint8),capture_started_s=9.94,
                           capture_ended_s=9.95,input_snapshot=GuiInputSnapshot(9.95, 0, 0))
    timeline.open_event(event_index=0, event_timestamp_s=10.)
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=10.1,wait_for_watermark=False)
    assert selection.event_index == 0
    assert selection.primary_frame.capture_timestamp_s == 9.95
    assert not hasattr(selection, "late_frame")
    timeline.close()
    assert timeline.live_frame_bytes > 0
    assert selection.primary_frame.rgb_frame.shape == (8, 16, 3)
    selection.release()
    assert timeline.live_frame_bytes == 0


@pytest.mark.parametrize("value", ("inf", "nan", "1e309", "-inf", "1e308"))
def test_nonfinite_gallery_interval_resets_to_default(value):
    controller = SimpleNamespace(
        review_state=SimpleNamespace(steps=(),session={},input_events=(),decision_projection=None),
        keyframe_interval_s=Value(value),gallery_photo_cache={},gallery_cache_lock=threading.Lock(),
        gallery_render_after_id=None,_start_gallery_cache_build=lambda: None,render_gallery=lambda: None)
    ReviewLoadingMixin.rebuild_gallery(controller)
    assert controller.keyframe_interval_s.get() == "10"


@pytest.mark.parametrize("value", ("inf", "nan", "1e309", "-inf"))
def test_nonfinite_playback_speed_uses_safe_real_time(value):
    controller = SimpleNamespace(speed=Value(value),fast_forward_active=False)
    assert ReviewPlayerMixin._speed_factor(controller) == 1.


def test_recording_refuses_active_training_source_before_any_window_change(tmp_path):
    root = tmp_path / "training-source"
    app = SimpleNamespace(recording_process=None,training_process=SimpleNamespace(poll=lambda:None),
        active_training_session_dirs=(root,),output_dir=Value(str(root)),status=Value(""))
    with patch("guipilot.recorder.recording_page.messagebox.showerror") as error:
        RecordingPageMixin.start_recording(app)
    assert "正在训练" in app.status.get()
    error.assert_called_once()


def test_recording_refuses_active_execution_before_any_window_change():
    app = SimpleNamespace(recording_process=None,execution_process=SimpleNamespace(poll=lambda:None),status=Value(""))
    with patch("guipilot.recorder.recording_page.messagebox.showerror") as error:
        RecordingPageMixin.start_recording(app)
    assert "执行" in app.status.get()
    error.assert_called_once()


@pytest.mark.parametrize("with_event", (False, True))
def test_buffered_idle_picture_is_not_a_decision_until_a_real_event_opens(with_event):
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(callback_lateness_ms=0))
    if with_event:
        timeline.open_event(event_index=0, event_timestamp_s=1.)
    timeline.publish_frame(np.zeros((8,16,3),dtype=np.uint8),capture_started_s=.94,capture_ended_s=.95,
                           input_snapshot=GuiInputSnapshot(.95,0,0))
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=1.1,wait_for_watermark=False)
    if with_event:
        assert selection.primary_frame.capture_timestamp_s == .95
        selection.release()
    else:
        assert selection is None
    timeline.close()


def test_empty_review_directory_is_rejected_before_background_loader():
    app = SimpleNamespace(steps_write_lock=threading.Lock(),steps_write_running=False,
                          pending_step_replacements={},session_dir=Value("  "),status=Value(""))
    with patch("guipilot.recorder.review_loading.messagebox.showerror") as error:
        ReviewLoadingMixin.load_session(app)
    assert "请选择" in app.status.get()
    error.assert_called_once()
