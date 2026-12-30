"""Exact action-token playback, with no desktop input and no Torch dependency."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from guipilot.window_actions import cursor_bins, decode_window_actions, WindowState


@dataclass(frozen=True, slots=True)
class Moment:
    ms: int
    duration: int
    state: WindowState
    cursor: tuple[int, int] | None
    wheel: tuple[int, int]
    description: str


def _describe(event):
    kind, value = event.kind, event.value
    if kind == "absolute":
        return f"移至 [{value[0]},{value[1]}]"
    if kind == "wheel":
        return f"滚轮 ({value[0]:+d}, {value[1]:+d})"
    if kind.startswith("button"):
        value = {"left": "鼠标左键", "right": "鼠标右键", "middle": "鼠标中键",
                 "x1": "侧键 1", "x2": "侧键 2"}[value]
    return ("按下 " if kind.endswith("down") else "松开 ") + value


class WindowReplay:
    """Play only the prediction, with t=0 at the first new action."""

    def __init__(self, row):
        # 已排队动作只影响预测开始时的按住状态和光标，不占回放时长。
        self.start = WindowState.from_input(row.initial_state)
        self.cursor = cursor_bins(row.initial_state)
        self.moments = []
        self.times = []
        self._edge_times = []
        self._edge_positions = []
        self.duration = 0
        if not row.keep_in_context:
            return
        cursor = self.cursor
        changes = iter(row.target_changes)
        for group in decode_window_actions(row.target_ids, initial_state=self.start):
            wheel = (0, 0)
            for event in group.events:
                # 录制与短码的间隔可能不同；按相同的动作次序将原始边缘映到
                # 解码后的播放位置，跳过编码器为长时间间隔插入的纯保持。
                self._edge_times.append(next(changes).offset_ms)
                self._edge_positions.append(group.offset_ms)
                if event.kind == "absolute":
                    cursor = event.value
                elif event.kind == "wheel":
                    wheel = event.value
            action = "、".join(map(_describe, group.events)) or "保持"
            self.times.append(self.duration)
            self.moments.append(Moment(self.duration, group.duration_ms, group.state, cursor, wheel, action))
            self.duration += group.duration_ms

    def position_at_edge(self, offset_ms):
        """Position of the selected raw input in the decoded target."""
        i = bisect_right(self._edge_times, offset_ms) - 1
        return self._edge_positions[i] if i >= 0 else 0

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
