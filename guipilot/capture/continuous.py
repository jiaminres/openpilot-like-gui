"""Continuous desktop-frame capture and causal event/frame selection.

The recorder keeps raw input events and visual observations on independent
timelines.  This module owns only in-memory frame lifetime and timestamp based
selection; persistence is acknowledged by releasing the returned leases.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np

from guipilot.capture.input_state import GuiInputSnapshot
from guipilot.config_defaults import DEFAULT_CONTINUOUS_CAPTURE_FPS


@dataclass(frozen=True, slots=True)
class ContinuousCaptureConfig:
    """Bounded continuous-capture and event-selection policy."""

    frames_per_second: float = DEFAULT_CONTINUOUS_CAPTURE_FPS
    callback_lateness_ms: int = 100
    ring_seconds: float = 2.0
    max_buffer_bytes: int = 512 * 1024 * 1024

    def validate(self) -> None:
        if (
            isinstance(self.frames_per_second, bool)
            or not isinstance(self.frames_per_second, Real)
            or not math.isfinite(float(self.frames_per_second))
            or self.frames_per_second <= 0
        ):
            raise ValueError("continuous capture frames_per_second must be positive")

        if isinstance(self.callback_lateness_ms, bool) or not isinstance(self.callback_lateness_ms, Integral):
            raise ValueError("continuous capture callback_lateness_ms must be an integer")
        if self.callback_lateness_ms < 0:
            raise ValueError("continuous capture callback_lateness_ms must be non-negative")

        if (
            isinstance(self.ring_seconds, bool)
            or not isinstance(self.ring_seconds, Real)
            or not math.isfinite(float(self.ring_seconds))
            or self.ring_seconds <= 0
        ):
            raise ValueError("continuous capture ring_seconds must be positive")

        minimum_ring_seconds = (
            int(self.callback_lateness_ms)
            + math.ceil(2_000.0 / float(self.frames_per_second))
        ) / 1_000.0
        if float(self.ring_seconds) < minimum_ring_seconds:
            raise ValueError(
                "continuous capture ring_seconds must cover callback lateness and two frame periods"
            )
        if (
            isinstance(self.max_buffer_bytes, bool)
            or not isinstance(self.max_buffer_bytes, Integral)
            or self.max_buffer_bytes <= 0
        ):
            raise ValueError("continuous capture max_buffer_bytes must be positive")

    @property
    def ring_capacity(self) -> int:
        self.validate()
        return max(4, int(math.ceil(self.frames_per_second * self.ring_seconds)) + 2)


class _FrameRecord:
    __slots__ = (
        "frame_id",
        "capture_started_s",
        "capture_ended_s",
        "desktop_present_s",
        "desktop_unchanged",
        "input_sample_timestamp_s",
        "input_snapshot",
        "rgb_frame",
        "ref_count",
        "released",
        "lock",
        "byte_size",
        "on_final_release",
    )

    def __init__(
        self,
        *,
        frame_id: int,
        capture_started_s: float,
        capture_ended_s: float,
        desktop_present_s: float | None,
        desktop_unchanged: bool,
        input_sample_timestamp_s: float,
        input_snapshot: GuiInputSnapshot,
        rgb_frame: np.ndarray,
        on_final_release: Callable[[int], None],
    ) -> None:
        self.frame_id = int(frame_id)
        self.capture_started_s = float(capture_started_s)
        self.capture_ended_s = float(capture_ended_s)
        self.desktop_present_s = desktop_present_s
        self.desktop_unchanged = desktop_unchanged
        self.input_sample_timestamp_s = float(input_sample_timestamp_s)
        self.input_snapshot = input_snapshot
        self.rgb_frame: np.ndarray | None = rgb_frame
        self.ref_count = 1  # The ring owns the initial reference.
        self.released = False
        self.lock = threading.Lock()
        self.byte_size = int(rgb_frame.nbytes)
        self.on_final_release = on_final_release

    def retain(self) -> None:
        with self.lock:
            if self.released or self.rgb_frame is None:
                raise RuntimeError(f"continuous frame {self.frame_id} was released")
            self.ref_count += 1

    def release(self) -> None:
        released_bytes = 0
        with self.lock:
            if self.ref_count <= 0:
                raise RuntimeError(
                    f"continuous frame {self.frame_id} reference count underflow"
                )
            self.ref_count -= 1
            if self.ref_count == 0:
                self.rgb_frame = None
                self.released = True
                released_bytes = self.byte_size
        if released_bytes:
            self.on_final_release(released_bytes)


class ContinuousCaptureBufferError(RuntimeError):
    """A new frame cannot fit without invalidating an active lease."""


class CapturedFrameLease:
    """A single explicit reference to a captured RGB frame."""

    __slots__ = ("_record", "_released")

    def __init__(self, record: _FrameRecord) -> None:
        record.retain()
        self._record = record
        self._released = False

    @property
    def frame_id(self) -> int:
        return self._record.frame_id

    @property
    def capture_started_s(self) -> float:
        return self._record.capture_started_s

    @property
    def capture_ended_s(self) -> float:
        return self._record.capture_ended_s

    @property
    def desktop_present_s(self) -> float | None:
        return self._record.desktop_present_s

    @property
    def desktop_unchanged(self) -> bool:
        return self._record.desktop_unchanged

    @property
    def capture_timestamp_s(self) -> float:
        # Capture end is the conservative point at which every pixel exists.
        return self._record.capture_ended_s

    @property
    def input_sample_timestamp_s(self) -> float:
        return self._record.input_sample_timestamp_s

    @property
    def input_snapshot(self) -> GuiInputSnapshot:
        return self._record.input_snapshot

    @property
    def rgb_frame(self) -> np.ndarray:
        frame = self._record.rgb_frame
        if self._released or frame is None:
            raise RuntimeError(f"continuous frame {self.frame_id} lease was released")
        return frame

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._record.release()

    def __enter__(self) -> "CapturedFrameLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class EventFrameSelection:
    """The latest real observation strictly before one raw input event."""

    event_index: int | None
    event_timestamp_s: float
    next_event_timestamp_s: float
    primary_frame: CapturedFrameLease | None
    capture_watermark_reached: bool

    def leases_in_timestamp_order(self) -> tuple[tuple[str, CapturedFrameLease], ...]:
        values: list[tuple[str, CapturedFrameLease]] = []
        if self.primary_frame is not None:
            values.append(("event_primary", self.primary_frame))
        values.sort(key=lambda value: value[1].capture_timestamp_s)
        return tuple(values)

    def release(self) -> None:
        released_ids: set[int] = set()
        for _role, lease in self.leases_in_timestamp_order():
            if lease.frame_id in released_ids:
                continue
            released_ids.add(lease.frame_id)
            lease.release()


@dataclass(slots=True)
class _OpenEventInterval:
    event_index: int
    event_timestamp_s: float
    frame_cutoff_s: float
    primary_frame: CapturedFrameLease | None = None


class ContinuousFrameTimeline:
    """A bounded frame ring plus event-interval selection state."""

    def __init__(self, config: ContinuousCaptureConfig) -> None:
        config.validate()
        self.config = config
        self._records: OrderedDict[int, _FrameRecord] = OrderedDict()
        self._condition = threading.Condition()
        self._next_frame_id = 0
        self._capture_watermark_s = float("-inf")
        self._capture_floor_s = float("-inf")
        self._open_interval: _OpenEventInterval | None = None
        self._closed = False
        self._error: BaseException | None = None
        self._live_frame_bytes = 0
        self._peak_live_frame_bytes = 0
        self._rejected_frame_count = 0

    @property
    def capture_watermark_s(self) -> float:
        with self._condition:
            return self._capture_watermark_s

    @property
    def ring_size(self) -> int:
        with self._condition:
            return len(self._records)

    @property
    def live_frame_bytes(self) -> int:
        with self._condition:
            return int(self._live_frame_bytes)

    @property
    def peak_live_frame_bytes(self) -> int:
        with self._condition:
            return int(self._peak_live_frame_bytes)

    @property
    def rejected_frame_count(self) -> int:
        with self._condition:
            return int(self._rejected_frame_count)

    @property
    def open_event_timestamp_s(self) -> float | None:
        with self._condition:
            return (
                None
                if self._open_interval is None
                else float(self._open_interval.event_timestamp_s)
            )

    def publish_frame(
        self,
        rgb_frame: np.ndarray,
        *,
        capture_started_s: float,
        capture_ended_s: float,
        desktop_present_s: float | None = None,
        desktop_unchanged: bool = False,
        input_snapshot: GuiInputSnapshot,
        input_sample_timestamp_s: float | None = None,
    ) -> int | None:
        """Publish a sample, or return None for a late frame from a closed wheel."""
        frame = np.asarray(rgb_frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("continuous capture frame must be uint8 H x W x 3 RGB")
        started = float(capture_started_s)
        ended = float(capture_ended_s)
        if not math.isfinite(started) or not math.isfinite(ended) or ended < started:
            raise ValueError("continuous capture timestamps must be finite and ordered")

        sampled = ended if input_sample_timestamp_s is None else float(input_sample_timestamp_s)
        if not math.isfinite(sampled):
            raise ValueError("continuous input sample timestamp must be finite")

        with self._condition:
            self._raise_if_unavailable_locked()
            # A grab already in flight at Esc can publish after the ring was
            # filtered. Reject it before evicting good frames or advancing the
            # watermark, even if its readback completed after the wheel closed.
            if started < self._capture_floor_s or sampled < self._capture_floor_s:
                return None
            required_bytes = int(frame.nbytes)
            if required_bytes > int(self.config.max_buffer_bytes):
                self._rejected_frame_count += 1
                raise ContinuousCaptureBufferError(
                    "captured frame exceeds continuous capture byte budget: "
                    f"frame={required_bytes} budget={self.config.max_buffer_bytes}"
                )
            self._make_room_for_bytes_locked(required_bytes)
            if self._live_frame_bytes + required_bytes > int(
                self.config.max_buffer_bytes
            ):
                self._rejected_frame_count += 1
                raise ContinuousCaptureBufferError(
                    "continuous capture byte budget is held by active leases: "
                    f"live={self._live_frame_bytes} frame={required_bytes} "
                    f"budget={self.config.max_buffer_bytes}"
                )
            frame_id = self._next_frame_id
            self._next_frame_id += 1
            record = _FrameRecord(
                frame_id=frame_id,
                capture_started_s=started,
                capture_ended_s=ended,
                desktop_present_s=desktop_present_s,
                desktop_unchanged=desktop_unchanged,
                input_sample_timestamp_s=sampled,
                input_snapshot=input_snapshot,
                rgb_frame=frame,
                on_final_release=self._on_record_final_release,
            )
            self._records[frame_id] = record
            self._live_frame_bytes += required_bytes
            self._peak_live_frame_bytes = max(
                self._peak_live_frame_bytes,
                self._live_frame_bytes,
            )
            self._capture_watermark_s = max(self._capture_watermark_s, ended)

            interval = self._open_interval
            if interval is not None:
                # A delayed capture callback may publish an older frame after
                # the input callback. Never use a frame crossing the event.
                if max(ended, sampled) < interval.frame_cutoff_s and (
                    interval.primary_frame is None
                    or ended > interval.primary_frame.capture_ended_s
                ):
                    if interval.primary_frame is not None:
                        interval.primary_frame.release()
                    interval.primary_frame = CapturedFrameLease(record)

            self._evict_ring_locked()
            self._condition.notify_all()
            return frame_id

    def open_event(
        self,
        *,
        event_index: int,
        event_timestamp_s: float,
        require_primary: bool = False,
        frame_cutoff_s: float | None = None,
    ) -> bool:
        """Atomically pin a pre-event image, optionally rejecting an unanchored first edge."""
        timestamp = float(event_timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("event timestamp must be finite")
        cutoff = timestamp if frame_cutoff_s is None else float(frame_cutoff_s)
        if not math.isfinite(cutoff) or cutoff > timestamp:
            raise ValueError("frame cutoff must be finite and no later than the event")
        with self._condition:
            self._raise_if_unavailable_locked()
            if self._open_interval is not None:
                raise RuntimeError("previous event interval must be finalized first")
            primary = self._find_latest_before_locked(cutoff)
            if primary is None and require_primary:
                return False
            self._open_interval = _OpenEventInterval(
                event_index=int(event_index),
                event_timestamp_s=timestamp,
                frame_cutoff_s=cutoff,
            )
            # Choose the latest eligible observation regardless of its age.
            # Falling back to a post-event picture would leak the answer.
            if primary is not None:
                self._open_interval.primary_frame = CapturedFrameLease(primary)
            return True

    def finalize_before_next_event(
        self,
        *,
        next_event_timestamp_s: float,
        wait_for_watermark: bool = True,
    ) -> EventFrameSelection | None:
        next_timestamp = float(next_event_timestamp_s)
        if not math.isfinite(next_timestamp):
            raise ValueError("next event timestamp must be finite")

        capture_watermark_reached = True
        if wait_for_watermark:
            capture_watermark_reached = self.wait_for_capture_watermark(
                next_timestamp,
                timeout_s=self.config.callback_lateness_ms / 1_000.0,
            )

        with self._condition:
            self._raise_if_unavailable_locked(allow_closed=True)
            interval = self._open_interval
            if interval is None:
                return None
            if next_timestamp < interval.event_timestamp_s:
                raise ValueError("next event timestamp cannot precede current event")

            primary = interval.primary_frame
            selection = EventFrameSelection(
                event_index=interval.event_index,
                event_timestamp_s=interval.event_timestamp_s,
                next_event_timestamp_s=next_timestamp,
                primary_frame=primary,
                capture_watermark_reached=capture_watermark_reached,
            )
            self._open_interval = None
            return selection

    def wait_for_capture_watermark(self, timestamp_s: float, *, timeout_s: float) -> bool:
        target = float(timestamp_s)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while self._capture_watermark_s < target:
                self._raise_if_unavailable_locked(allow_closed=True)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def acquire_latest_before(self, event_timestamp_s: float) -> CapturedFrameLease | None:
        """Pin the latest strictly eligible picture; the caller must release it."""
        timestamp = float(event_timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("event timestamp must be finite")
        with self._condition:
            self._raise_if_unavailable_locked()
            record = self._find_latest_before_locked(timestamp)
            return CapturedFrameLease(record) if record is not None else None

    def acquire_observation(self, sample_s: float, *, since_s: float) -> CapturedFrameLease | None:
        """Newest complete pixels on this clock segment; not an input-state sample."""
        if not math.isfinite(sample_s) or not math.isfinite(since_s) or since_s > sample_s:
            raise ValueError("observation interval must be finite and ordered")
        with self._condition:
            self._raise_if_unavailable_locked()
            record = max(
                (r for r in self._records.values()
                 if r.capture_started_s >= since_s and r.capture_ended_s <= sample_s),
                key=lambda r: r.capture_ended_s, default=None,
            )
            return CapturedFrameLease(record) if record is not None else None

    def acquire_earliest_frame(
        self,
        *,
        started_at_s: float,
        ended_at_s: float,
        timeout_s: float,
    ) -> CapturedFrameLease | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while True:
                self._raise_if_unavailable_locked(allow_closed=True)
                record = self._find_earliest_locked(
                    started_at=float(started_at_s),
                    ended_at=float(ended_at_s),
                )
                if record is not None:
                    return CapturedFrameLease(record)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)

    def set_error(self, error: BaseException) -> None:
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            if self._open_interval is not None:
                if self._open_interval.primary_frame is not None:
                    self._open_interval.primary_frame.release()
                self._open_interval = None
            while self._records:
                _frame_id, record = self._records.popitem(last=False)
                record.release()
            self._condition.notify_all()

    def discard_before_resume(self) -> None:
        """The previous segment may still have outstanding disk leases."""
        with self._condition:
            self._capture_watermark_s = float("-inf")
            while self._records:
                _, record = self._records.popitem(last=False)
                record.release()
            self._condition.notify_all()

    def ignore_capture_interval(self, started_at_s: float, ended_at_s: float) -> None:
        """Keep only post-wheel candidates, without cutting the training segment.

        The recorder has already finalized the pre-wheel event. Closing the
        wheel can be reported late, so the ring may already contain valid
        post-wheel samples. Publishing and filtering share the same lock.
        """
        start, end = float(started_at_s), float(ended_at_s)
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("ignored capture interval must be finite and ordered")
        with self._condition:
            self._raise_if_unavailable_locked()
            if start == end or end <= self._capture_floor_s:
                return
            if self._open_interval is not None:
                raise RuntimeError("finalize the open event before closing the wheel")
            self._capture_floor_s = end
            self._capture_watermark_s = float("-inf")
            # Rotate once in publication order using constant auxiliary space.
            # Drop only the ring's reference, not outstanding writer leases.
            for _ in range(len(self._records)):
                frame_id, record = self._records.popitem(last=False)
                if record.capture_started_s < end or record.input_sample_timestamp_s < end:
                    record.release()
                else:
                    self._records[frame_id] = record
                    self._capture_watermark_s = max(self._capture_watermark_s, record.capture_ended_s)
            self._condition.notify_all()

    def _find_earliest_locked(
        self, *, started_at: float, ended_at: float
    ) -> _FrameRecord | None:
        for record in self._records.values():
            if (
                record.capture_started_s >= started_at
                and max(
                    record.capture_ended_s,
                    record.input_sample_timestamp_s,
                ) <= ended_at
            ):
                return record
        return None

    def _find_latest_before_locked(self, event_timestamp_s: float) -> _FrameRecord | None:
        candidates = (record for record in self._records.values()
                      if max(record.capture_ended_s, record.input_sample_timestamp_s) < event_timestamp_s)
        return max(candidates, key=lambda record: record.capture_ended_s, default=None)

    def _find_latest_locked(
        self, *, started_at: float, ended_at: float
    ) -> _FrameRecord | None:
        for record in reversed(tuple(self._records.values())):
            if (
                record.capture_started_s >= started_at
                and max(
                    record.capture_ended_s,
                    record.input_sample_timestamp_s,
                ) <= ended_at
            ):
                return record
        return None

    def _evict_ring_locked(self) -> None:
        while len(self._records) > self.config.ring_capacity:
            _frame_id, record = self._records.popitem(last=False)
            record.release()

    def _make_room_for_bytes_locked(self, required_bytes: int) -> None:
        while (
            self._records
            and self._live_frame_bytes + int(required_bytes)
            > int(self.config.max_buffer_bytes)
        ):
            _frame_id, record = self._records.popitem(last=False)
            record.release()

    def _on_record_final_release(self, released_bytes: int) -> None:
        with self._condition:
            self._live_frame_bytes -= int(released_bytes)
            if self._live_frame_bytes < 0:
                raise RuntimeError("continuous capture byte accounting underflow")
            self._condition.notify_all()

    def _raise_if_unavailable_locked(self, *, allow_closed: bool = False) -> None:
        if self._error is not None:
            raise RuntimeError("continuous capture worker failed") from self._error
        if self._closed and not allow_closed:
            raise RuntimeError("continuous frame timeline is closed")


class ContinuousFrameSampler:
    """Capture RGB frames on one dedicated bounded-rate thread."""

    def __init__(
        self,
        *,
        source: Any,
        state_sampler: Callable[..., GuiInputSnapshot],
        timeline: ContinuousFrameTimeline,
        config: ContinuousCaptureConfig,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        config.validate()
        self.source = source
        self.state_sampler = state_sampler
        self.timeline = timeline
        self.config = config
        self.time_fn = time_fn or time.perf_counter
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._publish_lock = threading.Lock()
        self._generation = 0
        self._previous_sample = None
        self._elapsed = 0.0
        self._intervals = self._updates = self._samples = self._reused = 0
        self._thread = threading.Thread(
            target=self._run,
            name="continuous-screen-capture",
            daemon=True,
        )
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._thread.start()
        self._started = True

    def set_paused(self, paused: bool) -> None:
        with self._publish_lock:
            if paused:
                self._pause_event.set()
                self._generation += 1
                self._previous_sample = None
                self.timeline.discard_before_resume()
            else:
                self._pause_event.clear()

    def capture_metrics(self) -> dict:
        """Called after join. Exclude startup and intervals spanning a pause."""
        backend = getattr(self.source, "backend", None)
        return {
            "capture_backend": backend,
            "capture_fallback_reason": getattr(self.source, "fallback_reason", ""),
            "sample_count": self._samples,
            "unchanged_count": self._reused,
            "sample_fps": self._intervals / self._elapsed if self._elapsed else None,
            "present_fps": self._updates / self._elapsed if self._elapsed and backend == "dxgi" else None,
        }

    def _observe_sample(self, end: float, unchanged: bool, present: float | None):
        self._samples += 1
        self._reused += int(unchanged)
        if self._previous_sample is not None:
            self._elapsed += end - self._previous_sample
            self._intervals += 1
            self._updates += int(not unchanged and present is not None)
        self._previous_sample = end

    def close(self) -> None:
        self._stop_event.set()
        if self._started:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise RuntimeError("continuous capture thread did not stop")

    def _run(self) -> None:
        period_s = 1.0 / float(self.config.frames_per_second)
        next_deadline = self.time_fn()
        generation = 0
        close_source = getattr(self.source, "close", None)
        try:
            while not self._stop_event.is_set():
                if generation != self._generation:
                    generation = self._generation
                    if close_source:
                        close_source()
                    next_deadline = self.time_fn()
                if self._pause_event.is_set():
                    self._stop_event.wait(timeout=min(period_s, 0.005))
                    next_deadline = self.time_fn()
                    continue

                capture_started_s = self.time_fn()
                frame = self.source.frame()
                capture_ended_s = self.time_fn()
                snapshot = self.state_sampler(timestamp_s=capture_ended_s)
                input_sample_timestamp_s = self.time_fn()
                with self._publish_lock:
                    if generation != self._generation or self._stop_event.is_set():
                        continue
                    unchanged = getattr(self.source, "unchanged", False)
                    present = getattr(self.source, "present_time_s", None)
                    self.timeline.publish_frame(
                        frame,
                        capture_started_s=capture_started_s,
                        capture_ended_s=capture_ended_s,
                        input_snapshot=snapshot,
                        input_sample_timestamp_s=input_sample_timestamp_s,
                        desktop_present_s=present,
                        desktop_unchanged=unchanged,
                    )
                    self._observe_sample(capture_ended_s, unchanged, present)

                next_deadline = max(next_deadline + period_s, capture_ended_s)
                remaining = next_deadline - self.time_fn()
                if remaining > .05:
                    self._stop_event.wait(remaining - .025)
                remaining = next_deadline - self.time_fn()
                if remaining > 0 and not self._stop_event.is_set():
                    # Use Python's high-resolution timer for sub-frame waits on Windows.
                    time.sleep(min(remaining, .05))
        except BaseException as exc:
            self.timeline.set_error(exc)
        finally:
            if close_source:
                close_source()


__all__ = [
    "CapturedFrameLease",
    "ContinuousCaptureBufferError",
    "ContinuousCaptureConfig",
    "ContinuousFrameSampler",
    "ContinuousFrameTimeline",
    "EventFrameSelection",
]
