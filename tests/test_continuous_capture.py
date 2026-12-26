import threading

import numpy as np
import pytest

from guipilot.capture import (
    ContinuousCaptureBufferError,
    ContinuousCaptureConfig,
    ContinuousFrameTimeline,
    GuiInputSnapshot,
)
from guipilot.capture.input_state import WindowsRawInputStatePoller


def _snapshot(timestamp_s: float, *, cursor_x: int = 0) -> GuiInputSnapshot:
    return GuiInputSnapshot(
        timestamp_s=timestamp_s,
        cursor_x=cursor_x,
        cursor_y=0,
    )


def _frame(value: int) -> np.ndarray:
    return np.full((4, 6, 3), value, dtype=np.uint8)


def _publish(timeline, color, start, end, sampled=None):
    return timeline.publish_frame(
        _frame(color), capture_started_s=start, capture_ended_s=end,
        input_snapshot=_snapshot(end if sampled is None else sampled),
        input_sample_timestamp_s=sampled,
    )


def test_pause_clears_ready_watermark_without_invalidating_writer_lease():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig())
    timeline.publish_frame(_frame(1), capture_started_s=.05, capture_ended_s=.06,
                           input_snapshot=_snapshot(.06))
    with timeline.acquire_latest_before(.07) as lease:
        timeline.discard_before_resume()
        assert timeline.ring_size == 0 and not lease.released
        assert not timeline.wait_for_capture_watermark(.05, timeout_s=0)
        assert timeline.acquire_earliest_frame(started_at_s=.05, ended_at_s=1., timeout_s=0) is None
    assert timeline.live_frame_bytes == 0
    timeline.close()


def test_first_edge_must_still_have_an_eligible_picture_when_it_is_consumed():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(max_buffer_bytes=_frame(1).nbytes))
    _publish(timeline, 1, 0., .01)
    _publish(timeline, 2, .11, .12)  # Evicts the ready frame before the delayed 100 ms event.
    assert not timeline.open_event(event_index=0, event_timestamp_s=.1, require_primary=True)
    assert timeline.open_event_timestamp_s is None
    assert timeline.open_event(event_index=0, event_timestamp_s=.13, require_primary=True)
    selected = timeline.finalize_before_next_event(next_event_timestamp_s=.14, wait_for_watermark=False)
    assert selected.event_index == 0 and selected.primary_frame.capture_ended_s == .12
    selected.release()
    timeline.close()
    assert timeline.live_frame_bytes == 0


def test_wheel_close_keeps_writer_lease_and_already_captured_post_wheel_frames():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig())
    assert timeline.acquire_latest_before(.3) is None
    _publish(timeline, 1, .28, .29)
    _publish(timeline, 2, .29, .299, .300)  # Input sampling reached the event.
    _publish(timeline, 3, .299, .300)
    _publish(timeline, 4, 1., 1.01)
    _publish(timeline, 5, 5.29, 5.31)  # In flight across Esc at 5.30.
    first = _publish(timeline, 6, 5.30, 5.315)
    _publish(timeline, 7, 5.28, 5.29, 5.32)  # Published out of order.
    second = _publish(timeline, 8, 5.32, 5.328)
    with timeline.acquire_latest_before(.3) as pre:
        assert pre.capture_ended_s == .29
        timeline.ignore_capture_interval(started_at_s=.3, ended_at_s=5.30)
        assert timeline.ring_size == 2
        assert timeline.live_frame_bytes == 3 * _frame(0).nbytes
        assert pre.rgb_frame[0, 0, 0] == 1
        assert timeline.acquire_latest_before(5.31) is None
        with timeline.acquire_earliest_frame(started_at_s=0, ended_at_s=6, timeout_s=0) as boundary:
            assert boundary.frame_id == first
        with timeline.acquire_latest_before(5.4) as eligible:
            assert eligible.frame_id == second
        assert timeline.capture_watermark_s == 5.328
    assert timeline.live_frame_bytes == 2 * _frame(0).nbytes
    timeline.close()
    assert timeline.live_frame_bytes == 0


def test_late_wheel_samples_do_not_replace_game_picture_or_advance_watermark():
    size = _frame(0).nbytes
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(max_buffer_bytes=size))
    timeline.ignore_capture_interval(.3, 5.3)
    timeline.ignore_capture_interval(6., 7.)
    timeline.ignore_capture_interval(.3, 5.3)  # Must not move the floor backwards.
    valid = _publish(timeline, 1, 7., 7.01)
    timeline.open_event(event_index=3, event_timestamp_s=7.1)
    assert _publish(timeline, 2, 6.999, 7.05) is None
    assert _publish(timeline, 3, 7.02, 7.04, 6.99) is None
    assert _publish(timeline, 4, 6.98, 7.2) is None
    assert not timeline.wait_for_capture_watermark(7.1, timeout_s=0)
    assert timeline.ring_size == 1 and timeline.rejected_frame_count == 0
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=7.2, wait_for_watermark=False)
    assert selection.primary_frame.frame_id == valid
    selection.release()
    timeline.close()
    assert timeline.live_frame_bytes == 0


def test_zero_duration_wheel_and_invalid_or_unfinalized_boundaries():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig())
    _publish(timeline, 1, 1., 1.01)
    timeline.ignore_capture_interval(2., 2.)
    assert timeline.ring_size == 1
    with pytest.raises(ValueError):
        timeline.ignore_capture_interval(2., 1.)
    with pytest.raises(ValueError):
        timeline.ignore_capture_interval(2., float("nan"))
    with pytest.raises(ValueError):
        timeline.acquire_latest_before(float("inf"))
    timeline.open_event(event_index=1, event_timestamp_s=1.2)
    with pytest.raises(RuntimeError, match="finalize"):
        timeline.ignore_capture_interval(2., 3.)
    selected = timeline.finalize_before_next_event(next_event_timestamp_s=2., wait_for_watermark=False)
    timeline.ignore_capture_interval(2., 3.)
    assert timeline.ring_size == 0
    assert selected.primary_frame.rgb_frame[0, 0, 0] == 1
    selected.release()
    assert timeline.live_frame_bytes == 0
    timeline.close()


def test_continuous_timeline_selects_latest_pre_event_and_never_adds_idle_frame():
    config = ContinuousCaptureConfig(
        frames_per_second=60,
        callback_lateness_ms=0,
        ring_seconds=1.0,
    )
    timeline = ContinuousFrameTimeline(config)
    timeline.publish_frame(
        _frame(1),
        capture_started_s=0.980,
        capture_ended_s=0.985,
        input_snapshot=_snapshot(0.985, cursor_x=10),
    )
    timeline.open_event(event_index=4, event_timestamp_s=1.0)
    # A delayed callback can supply an even closer completed PRE-event frame.
    timeline.publish_frame(_frame(2), capture_started_s=0.990, capture_ended_s=0.995,
                           input_snapshot=_snapshot(0.995, cursor_x=20))

    # A long idle interval does not generate any auxiliary observation.
    for offset, timestamp_s in enumerate((9.80, 9.90, 9.94, 9.98, 10.01), start=2):
        timeline.publish_frame(
            _frame(offset),
            capture_started_s=timestamp_s,
            capture_ended_s=timestamp_s + 0.002,
            input_snapshot=_snapshot(timestamp_s + 0.002, cursor_x=offset),
        )

    selection = timeline.finalize_before_next_event(
        next_event_timestamp_s=10.0,
        wait_for_watermark=False,
    )
    assert selection is not None
    assert selection.primary_frame is not None
    assert selection.primary_frame.capture_timestamp_s == pytest.approx(0.995)
    assert selection.primary_frame.input_snapshot.cursor_x == 20
    assert [role for role, _lease in selection.leases_in_timestamp_order()] == [
        "event_primary",
    ]
    selection.release()
    timeline.close()


def test_continuous_timeline_keeps_raw_interval_without_inventing_primary_frame():
    timeline = ContinuousFrameTimeline(
        ContinuousCaptureConfig(
            frames_per_second=60,
            callback_lateness_ms=0,
            ring_seconds=1.0,
        )
    )
    timeline.open_event(event_index=0, event_timestamp_s=0.100)

    # A 5ms down/up interval contains no completed captured frame.  A later
    # frame cannot be moved backward or copied to manufacture one.
    timeline.publish_frame(
        _frame(7),
        capture_started_s=0.106,
        capture_ended_s=0.120,
        input_snapshot=_snapshot(0.120),
    )
    selection = timeline.finalize_before_next_event(
        next_event_timestamp_s=0.105,
        wait_for_watermark=False,
    )
    assert selection is not None
    assert selection.event_index == 0
    assert selection.primary_frame is None
    selection.release()
    timeline.close()


def test_continuous_timeline_reports_capture_watermark_timeout():
    timeline = ContinuousFrameTimeline(
        ContinuousCaptureConfig(
            frames_per_second=60,
            callback_lateness_ms=0,
            ring_seconds=1.0,
        )
    )
    timeline.open_event(event_index=0, event_timestamp_s=1.0)
    selection = timeline.finalize_before_next_event(
        next_event_timestamp_s=1.1,
        wait_for_watermark=True,
    )
    assert selection is not None
    assert selection.capture_watermark_reached is False
    assert selection.primary_frame is None
    selection.release()
    timeline.close()


@pytest.mark.parametrize("ended,sampled,expected_pixel", [
    (1.000, .999, 1), (.999, 1.000, 1), (.999, 1.001, 1), (.999, .999, 2),
])
def test_pre_event_selection_requires_both_capture_and_input_sample_strictly_before_event(
    ended, sampled, expected_pixel,
):
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(callback_lateness_ms=0))
    timeline.publish_frame(_frame(1), capture_started_s=.975, capture_ended_s=.980,
                           input_snapshot=_snapshot(.980), input_sample_timestamp_s=.980)
    timeline.open_event(event_index=0, event_timestamp_s=1.0)
    timeline.publish_frame(_frame(2), capture_started_s=.990, capture_ended_s=ended,
                           input_snapshot=_snapshot(sampled), input_sample_timestamp_s=sampled)
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=1.1, wait_for_watermark=False)
    assert selection is not None and selection.primary_frame is not None
    primary = selection.primary_frame
    assert int(primary.rgb_frame[0, 0, 0]) == expected_pixel
    assert max(primary.capture_ended_s, primary.input_sample_timestamp_s) < 1.0
    assert not hasattr(selection, "late_frame")
    selection.release()
    timeline.close()
    assert timeline.live_frame_bytes == 0


def test_latest_available_pre_event_picture_keeps_its_true_age():
    timeline = ContinuousFrameTimeline(ContinuousCaptureConfig(callback_lateness_ms=0))
    timeline.publish_frame(_frame(1), capture_started_s=.795, capture_ended_s=.800,
                           input_snapshot=_snapshot(.800))
    timeline.open_event(event_index=0, event_timestamp_s=1.)
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=1.1, wait_for_watermark=False)
    assert selection is not None and selection.primary_frame is not None
    assert selection.primary_frame.capture_timestamp_s == pytest.approx(.800)
    assert 1. - selection.primary_frame.capture_timestamp_s == pytest.approx(.200)
    selection.release()
    timeline.close()


def test_pinned_primary_survives_ring_eviction_until_persist_ack_release():
    config = ContinuousCaptureConfig(
        frames_per_second=2,
        callback_lateness_ms=0,
        ring_seconds=1.0,
    )
    timeline = ContinuousFrameTimeline(config)
    timeline.publish_frame(
        _frame(3),
        capture_started_s=0.01,
        capture_ended_s=0.02,
        input_snapshot=_snapshot(0.02),
    )
    timeline.open_event(event_index=0, event_timestamp_s=0.03)

    for index in range(config.ring_capacity + 3):
        timestamp_s = 1.0 + index
        timeline.publish_frame(
            _frame(index + 10),
            capture_started_s=timestamp_s,
            capture_ended_s=timestamp_s + 0.01,
            input_snapshot=_snapshot(timestamp_s + 0.01),
        )

    selection = timeline.finalize_before_next_event(
        next_event_timestamp_s=20.0,
        wait_for_watermark=False,
    )
    assert selection is not None and selection.primary_frame is not None
    assert int(selection.primary_frame.rgb_frame[0, 0, 0]) == 3
    primary = selection.primary_frame
    selection.release()
    with pytest.raises(RuntimeError, match="lease was released"):
        _ = primary.rgb_frame
    timeline.close()


def test_continuous_byte_budget_never_forces_release_of_active_lease():
    timeline = ContinuousFrameTimeline(
        ContinuousCaptureConfig(
            frames_per_second=2,
            callback_lateness_ms=0,
            ring_seconds=1.0,
            max_buffer_bytes=100,
        )
    )
    timeline.publish_frame(
        _frame(1),
        capture_started_s=0.0,
        capture_ended_s=0.01,
        input_snapshot=_snapshot(0.01),
    )
    lease = timeline.acquire_earliest_frame(
        started_at_s=0.0,
        ended_at_s=0.02,
        timeout_s=0.0,
    )
    assert lease is not None
    assert timeline.live_frame_bytes == 72

    with pytest.raises(ContinuousCaptureBufferError, match="active leases"):
        timeline.publish_frame(
            _frame(2),
            capture_started_s=1.0,
            capture_ended_s=1.01,
            input_snapshot=_snapshot(1.01),
        )
    assert int(lease.rgb_frame[0, 0, 0]) == 1
    assert timeline.live_frame_bytes == 72
    lease.release()
    assert timeline.live_frame_bytes == 0
    timeline.close()


def test_single_resized_frame_larger_than_byte_budget_is_rejected():
    timeline = ContinuousFrameTimeline(
        ContinuousCaptureConfig(
            frames_per_second=2,
            callback_lateness_ms=0,
            ring_seconds=1.0,
            max_buffer_bytes=50,
        )
    )
    with pytest.raises(ContinuousCaptureBufferError, match="exceeds"):
        timeline.publish_frame(
            _frame(9),
            capture_started_s=0.0,
            capture_ended_s=0.01,
            input_snapshot=_snapshot(0.01),
        )
    assert timeline.ring_size == 0
    assert timeline.live_frame_bytes == 0
    timeline.close()


def test_current_state_snapshot_does_not_consume_edges_or_replay_wheel():
    class CursorBackend:
        @staticmethod
        def cursor_pos():
            return 123, 456

    poller = WindowsRawInputStatePoller.__new__(WindowsRawInputStatePoller)
    poller.cursor_backend = CursorBackend()
    poller.keys_down = {"KEY_A"}
    poller.mouse_buttons_down = {"MOUSE_LEFT"}
    poller.pending_state_events = []
    poller._lock = threading.Lock()
    poller._error = None

    snapshot = poller.current_state_snapshot(timestamp_s=12.5)
    assert snapshot.timestamp_s == 12.5
    assert (snapshot.cursor_x, snapshot.cursor_y) == (123, 456)
    assert snapshot.keys_down == ("KEY_A",)
    assert snapshot.mouse_buttons_down == ("MOUSE_LEFT",)
    assert snapshot.wheel_delta_x == snapshot.wheel_delta_y == 0
    assert poller.pending_state_events == []
