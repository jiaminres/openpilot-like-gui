"""CPU-only source-time boundary checks; no Windows registration or real capture."""

from collections import deque
import threading
from types import SimpleNamespace

import pytest

from guipilot.capture import GuiInputSnapshot, iter_recording_input_events
from guipilot.capture import input_state
from guipilot.capture.input_state import WindowsRawInputStatePoller
from tests.test_record_session import SequenceInputPoller
from tests.test_recorder_control_boundaries import _run_boundary_session


def poller():
    value = WindowsRawInputStatePoller.__new__(WindowsRawInputStatePoller)
    value._error = None
    value._lock = threading.Lock()
    value._event_condition = threading.Condition(value._lock)
    value._stop_event = threading.Event()
    value.cursor_backend = SimpleNamespace(cursor_pos=lambda: (10, 20))
    value.keys_down = set()
    value.mouse_buttons_down = set()
    value.wheel_raw_delta_x = value.wheel_raw_delta_y = 0
    value.pending_state_events = deque()
    value.event_count = value.mouse_event_count = value.keyboard_event_count = 0
    return value


def edge(value, timestamp, *, down=True):
    value._on_raw_mouse(
        event_timestamp_s=timestamp, dx=0, dy=0,
        button_flags=(input_state._RI_MOUSE_LEFT_BUTTON_DOWN if down
                      else input_state._RI_MOUSE_LEFT_BUTTON_UP),
        button_data=0,
    )


def test_start_reset_drops_older_os_message_without_changing_its_timestamp():
    value = poller()
    snapshot = value.discard_pending_events(timestamp_s=10.)
    edge(value, 9.995)
    assert snapshot.timestamp_s == 10.
    assert not value.pending_state_events
    # Recording edges are rejected, but real held state is still maintained.
    assert value.mouse_buttons_down == {"MOUSE_LEFT"}
    assert value.boundary_diagnostics()["raw_input_pre_epoch_events_dropped"] == 1
    assert value._error is None and not value._stop_event.is_set()
    edge(value, 10.001, down=False)
    assert value.snapshot().timestamp_s == 10.001


def test_control_drain_seals_source_time_and_counts_later_dispatch():
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    edge(value, 1.005)
    drained = value.drain_pending_events_through(1.010)
    assert [snapshot.timestamp_s for snapshot in drained] == [1.005]
    edge(value, 1.009, down=False)  # Late dispatch of a pre-control source event.
    assert not value.pending_state_events
    assert value.mouse_buttons_down == set()
    edge(value, 1.020)
    assert value.snapshot().timestamp_s == 1.020
    assert value.boundary_diagnostics()["raw_input_late_control_boundary_events_dropped"] == 1
    assert value._error is None and not value._stop_event.is_set()


def test_same_message_tick_preserves_fifo_before_boundary_and_is_not_fatal_after():
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    edge(value, 1.005)
    edge(value, 1.005, down=False)
    drained = value.drain_pending_events_through(1.005)
    assert [snapshot.timestamp_s for snapshot in drained] == [1.005, 1.005]
    assert [snapshot.capture_reason for snapshot in drained] == ["mouse_press", "mouse_release"]
    edge(value, 1.005)
    assert not value.pending_state_events
    assert value.boundary_diagnostics()["raw_input_late_control_boundary_events_dropped"] == 1
    assert value._error is None


def test_pause_and_resume_reject_late_paused_sources_but_accept_new_sources():
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    edge(value, 1.05)
    value.drain_pending_events_through(1.10)
    value.discard_pending_events(timestamp_s=1.11)
    edge(value, 1.15, down=False)  # Paused activity, cleared by the pause loop.
    value.discard_pending_events(timestamp_s=1.20)
    edge(value, 1.18)  # Its source predates the most recent pause-loop reset.
    value.discard_pending_events(timestamp_s=1.30)  # Resume baseline.
    edge(value, 1.25, down=False)  # Delayed old pause release cannot leak after resume.
    edge(value, 1.31)
    snapshots = value.drain_pending_events_through(1.32)
    assert [snapshot.timestamp_s for snapshot in snapshots] == [1.31]
    stats = value.boundary_diagnostics()
    assert stats["raw_input_pre_epoch_events_dropped"] == 2
    assert stats["raw_input_queued_reset_events_discarded"] == 1
    assert value._error is None


def test_pending_future_event_survives_source_boundary_seal():
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    edge(value, 1.010)
    edge(value, 1.020, down=False)
    assert [s.timestamp_s for s in value.drain_pending_events_through(1.015)] == [1.010]
    assert [event.timestamp_s for event in value.pending_state_events] == [1.020]
    assert value.snapshot().timestamp_s == 1.020


@pytest.mark.parametrize("use_control_boundary", [False, True])
def test_late_half_wheel_does_not_merge_into_new_epoch_or_clear_valid_remainder(use_control_boundary):
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    if use_control_boundary:
        value.drain_pending_events_through(1.1)

    def wheel(stamp):
        value._on_raw_mouse(event_timestamp_s=stamp, dx=0, dy=0,
                            button_flags=input_state._RI_MOUSE_WHEEL, button_data=60)

    wheel(1.2)  # Valid fresh half-detent is retained.
    wheel(.9)  # Late old half-detent must neither complete nor clear it.
    assert not value.pending_state_events
    assert value.wheel_raw_delta_y == 60
    wheel(1.3)
    event = value.snapshot()
    assert event.timestamp_s == 1.3 and event.wheel_delta_y == 1
    assert value.wheel_raw_delta_y == 0
    key = ("raw_input_late_control_boundary_events_dropped" if use_control_boundary
           else "raw_input_pre_epoch_events_dropped")
    assert value.boundary_diagnostics()[key] == 1


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), float("-inf")])
def test_invalid_reset_does_not_clear_valid_pending_edges(timestamp):
    value = poller()
    edge(value, 1.01)
    with pytest.raises(ValueError, match="finite"):
        value.discard_pending_events(timestamp_s=timestamp)
    assert [event.timestamp_s for event in value.pending_state_events] == [1.01]


def test_backwards_reset_does_not_change_epoch_or_clear_fifo():
    value = poller()
    value.discard_pending_events(timestamp_s=1.)
    edge(value, 1.02)
    with pytest.raises(ValueError, match="backwards"):
        value.discard_pending_events(timestamp_s=.99)
    assert value._input_epoch_started_s == 1.
    assert [event.timestamp_s for event in value.pending_state_events] == [1.02]


def test_boundaries_keep_constant_size_watermarks_not_an_unbounded_history():
    value = poller()
    for index in range(100):
        value.discard_pending_events(timestamp_s=float(index))
        value.drain_pending_events_through(float(index) + .5)
    assert value._input_epoch_started_s == 99.
    assert value._sealed_input_cutoff_s == 99.5
    assert not value.pending_state_events
    assert not any("boundary_history" in name or "sealed_ranges" in name for name in vars(value))


def test_recorder_does_not_assign_late_pre_task_source_to_new_task(tmp_path, monkeypatch):
    original = SequenceInputPoller.drain_pending_events_through

    def drain(value, cutoff):
        result = original(value, cutoff)
        # The recorder also drains the queue when the first image is ready.
        # Inject only after the 120 ms task cutoff, not during that warm-up.
        if cutoff == pytest.approx(.120):
            # Deliberately bypass the production poller gate. The recorder
            # itself must not relabel a source from before the task cutoff.
            value.snapshots.insert(value.index, GuiInputSnapshot(
                .115, 0, 0, keys_down=("KEY_C",), capture_reason="key_press"))
        return result

    monkeypatch.setattr(SequenceInputPoller, "drain_pending_events_through", drain)
    root, _value, payload = _run_boundary_session(tmp_path, task=True)
    events = tuple(iter_recording_input_events(root))
    assert [event["timestamp_us"] for event in events] == [100_000, 105_000, 125_000]
    assert payload["recording_metrics"]["recorder_late_source_boundary_events_discarded"] == 1


def test_recorder_does_not_clamp_pre_origin_event_into_time_zero(tmp_path, monkeypatch):
    original = SequenceInputPoller.drain_pending_events_through

    def drain(value, cutoff):
        result = original(value, cutoff)
        if cutoff == pytest.approx(.110):  # finish, after the first-frame gate
            return (GuiInputSnapshot(-.001, 0, 0, keys_down=("KEY_C",)), *result)
        return result

    monkeypatch.setattr(SequenceInputPoller, "drain_pending_events_through", drain)
    root, _value, payload = _run_boundary_session(tmp_path)
    assert [event["timestamp_us"] for event in iter_recording_input_events(root)] == [100_000, 105_000]
    # Events predating the first usable picture are counted separately.
    assert payload["recording_metrics"]["capture_warmup_events_discarded"] == 1
    assert payload["recording_metrics"]["recorder_late_source_boundary_events_discarded"] == 0


def test_poller_boundary_diagnostics_are_exposed_in_recording_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(SequenceInputPoller, "boundary_diagnostics", lambda self: {
        "raw_input_boundary_policy": "discard_late_source_events_and_count",
        "raw_input_late_control_boundary_events_dropped": 2,
        "raw_input_pre_epoch_events_dropped": 3,
        "raw_input_queued_reset_events_discarded": 4,
    }, raising=False)
    _root, _value, payload = _run_boundary_session(tmp_path)
    stats = payload["recording_metrics"]
    assert stats["raw_input_late_control_boundary_events_dropped"] == 2
    assert stats["raw_input_pre_epoch_events_dropped"] == 3
    assert stats["raw_input_queued_reset_events_discarded"] == 4
