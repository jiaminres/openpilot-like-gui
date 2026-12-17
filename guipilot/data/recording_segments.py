"""Compatibility imports; recording clocks and spans live outside the Torch data package."""

from guipilot.recording_segments import RecordingSpan, is_terminal, recording_spans

__all__ = ["RecordingSpan", "is_terminal", "recording_spans"]
