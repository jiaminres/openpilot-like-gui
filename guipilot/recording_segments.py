"""Non-overlapping spans of two independent logs: observations and input edges."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def recording_observation_timestamp_us(step: Mapping[str, Any]) -> int:
    observation = step.get("input_observation")
    if isinstance(observation, Mapping):
        # A later state-sampling timestamp cannot turn an earlier picture
        # into an observed post-action result.
        ended = observation.get("capture_ended_us")
        if isinstance(ended, int) and not isinstance(ended, bool) and ended >= 0:
            return ended
        ended_ms = observation.get("capture_ended_ms")
        if isinstance(ended_ms, int) and not isinstance(ended_ms, bool) and ended_ms >= 0:
            return ended_ms * 1000
        value = observation.get("observation_timestamp_us")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return int(step["timestamp_ms"]) * 1_000


def recording_observation_available_timestamp_us(step: Mapping[str, Any]) -> int:
    """Both the picture and its associated input sample must already exist."""
    available = recording_observation_timestamp_us(step)
    observation = step.get("input_observation")
    if isinstance(observation, Mapping):
        observed = observation.get("observation_timestamp_us")
        if isinstance(observed, int) and not isinstance(observed, bool) and observed >= 0:
            available = max(available, observed)
        sampled = observation.get("input_sample_timestamp_us")
        if isinstance(sampled, int) and not isinstance(sampled, bool) and sampled >= 0:
            available = max(available, sampled)
        else:
            sampled_ms = observation.get("input_sample_timestamp_ms")
            if isinstance(sampled_ms, int) and not isinstance(sampled_ms, bool) and sampled_ms >= 0:
                available = max(available, sampled_ms * 1000)
    return available


def recording_input_event_timestamp_us(event: Mapping[str, Any]) -> int:
    value = event.get("timestamp_us")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return int(value)
    return int(event["timestamp_ms"]) * 1_000


@dataclass(frozen=True, slots=True)
class RecordingSpan:
    start_step: int
    end_step: int
    start_event: int
    end_event: int
    # Session-relative stop time; not the completion time of a later result image.
    end_us: int | None
    history_break: bool


def action_stop_exclusive_us(end_us: int, last_event_us: int | None) -> int:
    """Convert an actual, sealed stop to a half-open action interval.

    The writer has already assigned events by [start_event, end_event).
    A last event can share the pause/stop timestamp. Include that one clock
    tick, not a millisecond of the next recording. Never apply this rule to
    a frame-derived fallback, a task boundary or a prediction window cut.
    """
    return end_us + 1 if last_event_us == end_us else end_us


def _role(step: Mapping) -> str:
    observation = step.get("input_observation") or {}
    return observation.get("frame_role") or observation.get("strategy") or ""


def is_terminal(step: Mapping) -> bool:
    return _role(step) == "terminal_snapshot"


def recording_spans(session: Mapping, steps: Sequence[Mapping],
                    event_times: Sequence[int]) -> tuple[RecordingSpan, ...]:
    """Use the recorded ranges. Never continue history through an unsealed gap.

    Step offsets address the log, not the user-visible index of an annotation.
    A change in FPS is neither necessary nor sufficient to mark another run.
    """
    recorder = session["session"]["recorder"]
    spans: list[RecordingSpan] = []

    first = lo = 0
    for item in recorder.get("recording_segments", ()):
        span = RecordingSpan(**item)
        if not (first <= span.start_step <= span.end_step <= len(steps)
                and lo <= span.start_event <= span.end_event <= len(event_times)):
            raise ValueError("recording_segments do not match the committed logs")
        if span.end_event > span.start_event and event_times[span.end_event - 1] > span.end_us:
            raise ValueError("recording segment stops before its last event")
        if (first, lo) != (span.start_step, span.start_event):
            spans.append(RecordingSpan(first, span.start_step, lo, span.start_event, None, True))
        spans.append(span)
        first, lo = span.end_step, span.end_event
    if first < len(steps) or lo < len(event_times):
        spans.append(RecordingSpan(first, len(steps), lo, len(event_times), None, True))
    return tuple(spans)
