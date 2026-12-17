"""CPU-only recorder tests: no desktop, real input, DXGI session or worker thread."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

import guipilot
from guipilot.capture import (
    ContinuousCaptureConfig,
    ContinuousFrameSampler,
    ContinuousFrameTimeline,
    GuiInputSnapshot,
    ScreenCaptureRegion,
)
from guipilot.capture import recording_source
from guipilot.capture.recording_source import RecordingSource


REGION = ScreenCaptureRegion(-100, -8, 4, 2)
SHAPE = (2, 4, 3)


def _image(value, stamp):
    return np.full(SHAPE, value, dtype=np.uint8).tobytes(), stamp


def _source(*responses):
    native = SimpleNamespace(open=Mock(side_effect=lambda *_: object()),
                             read=Mock(side_effect=responses))
    fallback = SimpleNamespace(frame=Mock(return_value=np.full(SHAPE, 99, dtype=np.uint8)))
    return RecordingSource(REGION, native, fallback), native, fallback


@pytest.mark.parametrize("region", [REGION, None])
def test_factory_preserves_negative_desktop_origins_and_fallback_bounds(monkeypatch, region):
    native = SimpleNamespace(open=Mock(side_effect=OSError("unsupported output")))
    fallback = Mock()
    monkeypatch.setattr(recording_source, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(guipilot, "_desktop_dxgi", native, raising=False)
    monkeypatch.setattr(recording_source, "_desktop_region", lambda: REGION)
    monkeypatch.setattr(recording_source, "PillowScreenSource", fallback)
    source = recording_source.create_recording_source(region=region)
    native.open.assert_not_called()  # Device creation belongs to the sampling thread.
    assert source.frame() is fallback.return_value.frame.return_value
    fallback.assert_called_once_with(region=region)
    native.open.assert_called_once_with(-100, -8, -96, -6)
    assert source.backend == "pillow" and "unsupported output" in source.fallback_reason


def test_static_poll_preserves_previous_buffer_and_present_time():
    source, native, fallback = _source(_image(1, 1.5), None, _image(2, 2.5), _image(3, 0))
    first = source.frame()
    assert first.shape == SHAPE and first.dtype == np.uint8
    assert not first.flags.writeable
    assert source.frame() is first
    assert source.unchanged and source.present_time_s == 1.5
    second = source.frame()
    assert not source.unchanged and source.present_time_s == 2.5
    assert not np.shares_memory(first, second)
    assert np.all(first == 1) and np.all(second == 2)
    source.frame()
    assert source.present_time_s is None  # No presentation stamp on a pointer-only update.
    assert [c.args[1] for c in native.read.call_args_list] == [80, 2, 2, 2]
    source.close()
    source.close()
    assert source.present_time_s is None and not source.unchanged
    assert np.all(first == 1)
    fallback.frame.assert_not_called()


def test_reopening_without_a_first_image_never_borrows_a_pre_pause_frame():
    source, native, fallback = _source(_image(1, 1.5), None)
    first = source.frame()
    source.close()
    assert source.frame() is fallback.frame.return_value
    assert source.present_time_s is None and not source.unchanged
    assert source.fallback_reason and np.all(first == 1)
    assert native.open.call_args_list == [call(*REGION.bbox)] * 2
    before, after = native.read.call_args_list
    assert before.args[0] is not after.args[0] and after.args[1] > 0


def test_initial_timeout_without_pillow_propagates_error_instead_of_fabricating_a_frame():
    source, _, fallback = _source(None)
    fallback.frame.side_effect = OSError("fallback failed")
    with pytest.raises(OSError, match="fallback failed"):
        source.frame()
    assert source.backend == "pillow" and source.present_time_s is None


def test_device_loss_discards_cached_pixels_and_disables_retries():
    source, native, fallback = _source(_image(1, 1.5), None, OSError("access lost"))
    first = source.frame()
    assert source.frame() is first and source.unchanged
    for _ in range(2):
        assert source.frame() is fallback.frame.return_value
        assert source.present_time_s is None and not source.unchanged
    assert source.backend == "dxgi+pillow" and "access lost" in source.fallback_reason
    assert native.read.call_count == 3 and fallback.frame.call_count == 2


def _simulate(responses, *, pause_at=None):
    """Exercise the sampling loop synchronously: 24 ms for pixels, 1 ms for input."""
    config = ContinuousCaptureConfig(frames_per_second=120)
    timeline = ContinuousFrameTimeline(config)
    source, native, _ = _source(*responses)
    clock = 1.
    sample = 0
    frame = source.frame
    publish = timeline.publish_frame

    def grab():
        nonlocal clock, sample
        sample += 1
        if sample > len(responses):
            raise AssertionError("Script exhausted")
        clock += .024
        return frame()

    def read_input(*, timestamp_s):
        nonlocal clock
        clock += .001
        if sample == pause_at:
            # Pause and resume while an image is in flight but not yet published.
            sampler.set_paused(True)
            clock += 10.
            sampler.set_paused(False)
        return GuiInputSnapshot(timestamp_s, sample, 0)

    def publish_and_stop(*args, **kwargs):
        result = publish(*args, **kwargs)
        if sample == len(responses):
            sampler.close()  # The worker loop runs inline; no thread to join.
        return result

    source.frame = grab
    timeline.publish_frame = publish_and_stop
    sampler = ContinuousFrameSampler(source=source, state_sampler=read_input, timeline=timeline,
                                     config=config, time_fn=lambda: clock)
    sampler._run()
    assert timeline.wait_for_capture_watermark(clock - .002, timeout_s=0)
    assert source.present_time_s is None and not source.unchanged
    return timeline, sampler.capture_metrics(), native


def test_real_sample_rate_and_presentation_rate_are_distinct_and_causal():
    timeline, metrics, _ = _simulate([_image(1, 1.01), None, _image(2, 1.06), _image(3, 0)])
    assert metrics["sample_count"] == 4 and metrics["unchanged_count"] == 1
    assert metrics["sample_fps"] == pytest.approx(40.)
    # Three sampling intervals, only one new desktop presentation after warmup.
    assert metrics["present_fps"] == pytest.approx(1 / .075)
    # Frame 3 presented at 1.060, returned at 1.074 and sampled input at 1.075.
    # Neither presenting nor returning before this event makes the sample valid.
    timeline.open_event(event_index=0, event_timestamp_s=1.0745)
    selection = timeline.finalize_before_next_event(next_event_timestamp_s=1.09, wait_for_watermark=False)
    try:
        lease = selection.primary_frame
        assert lease.input_snapshot.cursor_x == 2 and lease.desktop_unchanged
        assert lease.desktop_present_s == 1.01
        assert lease.capture_timestamp_s == pytest.approx(1.049)
        assert lease.input_sample_timestamp_s == pytest.approx(1.050)
        assert np.all(lease.rgb_frame == 1)
    finally:
        selection.release()
        timeline.close()


def test_pause_drops_in_flight_image_and_excludes_suspended_time_from_fps():
    timeline, metrics, native = _simulate(
        [_image(1, 1.01), _image(2, 1.03), _image(3, 11.06), None], pause_at=2)
    assert native.open.call_count == 2
    assert metrics["sample_count"] == 3 and metrics["unchanged_count"] == 1
    assert metrics["sample_fps"] == pytest.approx(40.) and metrics["present_fps"] == 0
    assert timeline.ring_size == 2
    with timeline.acquire_earliest_frame(started_at_s=0., ended_at_s=12., timeout_s=0) as lease:
        assert lease.input_snapshot.cursor_x == 3 and np.all(lease.rgb_frame == 3)
        assert lease.capture_started_s > 11.
    timeline.close()
    assert timeline.live_frame_bytes == 0


def test_mixed_capture_does_not_report_a_fictitious_presentation_rate():
    timeline, metrics, _ = _simulate([_image(1, 1.01), OSError("display changed")])
    assert metrics["capture_backend"] == "dxgi+pillow"
    assert metrics["capture_fallback_reason"] == "display changed"
    assert metrics["sample_fps"] == pytest.approx(40.)
    assert metrics["present_fps"] is None
    timeline.close()
