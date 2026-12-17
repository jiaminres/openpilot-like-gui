"""Explicit event fixtures: writing a picture must never invent input events."""
from __future__ import annotations

from guipilot.capture import RecordingSessionWriter
from guipilot.data.session_training import supervision_keyframe_for_transition


class EventfulTestSessionWriter(RecordingSessionWriter):
    """Synthetic fixtures explicitly pair each state change with an event.

    Production RecordingSessionWriter remains observation/event independent.
    Tests using this helper declare an event one microsecond before its result
    observation, so causal decision spans have a genuine later result picture;
    real capture and migration tests use the unwrapped writer instead.
    """

    def write_step(self, *args, **kwargs):
        previous = getattr(self, "_test_previous_state", None)
        step = super().write_step(*args, **kwargs)
        current = step.input_state
        if previous is not None and current != previous:
            _keyframe, reason = supervision_keyframe_for_transition(
                current_input_state=previous,
                target_input_state=current,
                semantic_keyframe_reason="",
            )
            timestamp_us = max(0, int(step.timestamp_ms) * 1000 - 1)
            self.write_input_event(
                timestamp_ms=timestamp_us // 1000,
                timestamp_us=timestamp_us,
                event_type=reason if reason != "buffer" else "pointer_move",
                input_state=current,
            )
        self._test_previous_state = current
        return step
