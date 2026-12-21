"""Exact action-token playback, with no desktop input and no Torch dependency."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from guipilot.window_actions import WINDOW_END_ID, cursor_bins, decode_window_actions, WindowState


@dataclass(frozen=True, slots=True)
class Moment:
    ms: int
    duration: int
    known: bool
    state: WindowState
    cursor: tuple[int, int] | None
    wheel: tuple[int, int]
    description: str


def _describe(event):
    kind, value = event.kind, event.value
    if kind == "absolute":
        return f"移至 ({value[0]}, {value[1]})"
    if kind == "relative":
        return f"相移 ({value[0]:+d}, {value[1]:+d})"
    if kind == "wheel":
        return f"滚轮 ({value[0]:+d}, {value[1]:+d})"
    if kind.startswith("button"):
        value = {"left": "鼠标左键", "right": "鼠标右键", "middle": "鼠标中键",
                 "x1": "侧键 1", "x2": "侧键 2"}[value]
    return ("按下 " if kind.endswith("down") else "松开 ") + value


class WindowReplay:
    """Decode what the model actually sees. Do not synthesize cursor tween points."""

    def __init__(self, row):
        self.start = WindowState.from_input(row.source_state)
        self.cursor = cursor_bins(row.source_state)
        self.moments = []
        self.times = []
        self.duration = self.lead = 0
        if not row.keep_in_context:
            return
        cursor, state = self.cursor, self.start
        for known, ids in ((True, row.prefix_ids + (WINDOW_END_ID,) if row.prefix_ids else ()),
                           (False, row.target_ids)):
            if not known and state != WindowState.from_input(row.initial_state):
                raise ValueError("已知动作末态与训练起点不一致")
            if not ids:
                continue
            for group in decode_window_actions(ids, initial_state=state):
                wheel = (0, 0)
                for event in group.events:
                    if event.kind == "absolute":
                        cursor = event.value
                    elif event.kind == "relative" and cursor is not None:
                        cursor = tuple(a + b for a, b in zip(cursor, event.value, strict=True))
                    elif event.kind == "wheel":
                        wheel = event.value
                state = group.state
                action = "、".join(map(_describe, group.events)) or "保持"
                self.times.append(self.duration)
                self.moments.append(Moment(self.duration, group.duration_ms, known,
                                           state, cursor, wheel, action))
                self.duration += group.duration_ms
            if known:
                self.lead = self.duration

    def at(self, ms):
        """Inclusive boundary: a tick at the prediction start already shows its first action."""
        if not self.times:
            return None
        return self.moments[max(0, bisect_right(self.times, ms)-1)]

    def adjacent(self, ms, direction):
        i = bisect_right(self.times, ms) - 1
        if direction < 0 and i >= 0 and self.times[i] < ms:
            return self.times[i]
        target = i + direction
        if target < 0:
            return 0
        return self.times[target] if target < len(self.times) else self.duration
