"""Non-overlapping spans of two independent logs: observations and input edges."""
from __future__ import annotations

from bisect import bisect_left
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
    end_us: int | None = None


def _role(step: Mapping) -> str:
    observation = step.get("input_observation") or {}
    return observation.get("frame_role") or observation.get("strategy") or ""


def is_terminal(step: Mapping) -> bool:
    return _role(step) == "terminal_snapshot"


def recording_spans(session: Mapping, steps: Sequence[Mapping],
                    event_times: Sequence[int]) -> tuple[RecordingSpan, ...]:
    """Prefer sealed ranges; only infer boundaries inside legacy/unsealed gaps.

    Step offsets address the log, not the user-visible index of an annotation.
    A change in FPS is neither necessary nor sufficient to mark another run.
    """
    recorder = session["session"]["recorder"]
    spans: list[RecordingSpan] = []
    resumes = {item["resume_step"] for item in session.get("pause_segments", ())
               if isinstance(item.get("resume_step"), int)}

    def unsealed(first: int, last: int, lo: int, hi: int) -> None:
        if first == last:
            if lo < hi:
                spans.append(RecordingSpan(first, last, lo, hi))
            return
        for index in range(first + 1, last):
            previous_terminal = is_terminal(steps[index - 1])
            if not (previous_terminal or index in resumes or
                    _role(steps[index]) in ("initial", "initial_snapshot", "resume_snapshot")):
                continue
            # With no exact log offsets, events in a gap must not be paired
            # with the preceding run's terminal image. A late first image
            # can thus leave a genuine early event without any usable source.
            split = recording_observation_timestamp_us(steps[index - 1 if previous_terminal else index])
            cut = bisect_left(event_times, split, lo, hi)
            spans.append(RecordingSpan(first, index, lo, cut))
            first, lo = index, cut
        spans.append(RecordingSpan(first, last, lo, hi))

    first = lo = 0
    for item in recorder.get("recording_segments", ()):
        span = RecordingSpan(**item)
        if not (first <= span.start_step <= span.end_step <= len(steps)
                and lo <= span.start_event <= span.end_event <= len(event_times)):
            raise ValueError("recording_segments do not match the committed logs")
        if span.end_event > span.start_event and event_times[span.end_event - 1] > span.end_us:
            raise ValueError("recording segment stops before its last event")
        unsealed(first, span.start_step, lo, span.start_event)
        spans.append(span)
        first, lo = span.end_step, span.end_event
    unsealed(first, len(steps), lo, len(event_times))
    return tuple(spans)
