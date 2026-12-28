"""Gallery coordinates are capture times, not the actions predicted from them."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from guipilot.recording_segments import recording_observation_timestamp_us
from guipilot.task_hierarchy import TaskRole

SILENT_INK = "#6735B9"
SILENT_BG = "#F1E9FF"


def silent_bands(ranges, origin, limit, left, right):
    """Project half-open step ranges, keeping single silent frames visible."""
    scale = (right - left) / max(1, limit - origin - 1)
    for start, end in ranges:
        if start >= limit or end <= origin:
            continue
        x1 = left + round((max(start, origin) - origin) * scale)
        x2 = left + round((min(end, limit) - 1 - origin) * scale)
        yield x1 - 3, x2 + 3


@dataclass(frozen=True, slots=True)
class TaskBoundary:
    step: int
    number: int
    role: TaskRole

    @property
    def has_intent(self) -> bool:
        return bool(self.role.public_intent)

    @property
    def label(self) -> str:
        if self.has_intent:
            return "子任务意图"
        if self.role.is_child and self.role.text:
            return "仅推导"
        return "用户指令" if self.role.instruction and not self.role.is_child else "任务边界"


def task_boundary_columns(tasks, roles, left, right, origin, limit):
    """One stroke per pixel, retaining every task in chronological order for navigation."""
    columns = {}
    for number, task in enumerate(tasks, 1):
        step = task["start_step"]
        if not origin < step < limit:
            continue  # 页首属于历史起点，不能在此叠加上一页的边界。
        x = left + round((right - left) * (step - origin) / (limit - origin))
        columns.setdefault(x, []).append(TaskBoundary(step, number, roles[task["task_id"]]))
    return columns


def boundary_at(columns, x, y, selected_step):
    """Choose the nearest stroke. Repeated clicks on a shared pixel cycle its tasks."""
    if not columns or not 3 <= y <= 24:
        return None
    for offset in (0, -1, 1, -2, 2):
        group = columns.get(x + offset)
        if not group:
            continue
        if len(group) == 1:
            return group[0], 1
        current = next((i for i, b in enumerate(group) if b.step == selected_step), -1)
        return group[(current + 1) % len(group)], len(group)
    return None


@dataclass(frozen=True, slots=True)
class GalleryCard:
    time_us: int
    path: str
    raw_step: int | None
    groups: tuple[int, ...]
    origin: str = ""


class ReviewTimeline:
    """Merge actual training pictures into the original gallery in time order.

    Identical files at different times are separate exposures. A single
    exposure shared by several groups is shown once, with all group links.
    This index stays valid across label-only edits.
    """

    def __init__(self, state, rows):
        from .review_steps import review_frame_indices

        raw = {}
        for step in review_frame_indices(state):
            item = state.steps[step]
            key = (recording_observation_timestamp_us(item), item["frame"]["path"])
            raw.setdefault(key, []).append(step)
        groups = {}
        page = getattr(state, "history_page", None)
        for i in page.row_range(rows) if page else range(len(rows)):
            row = rows[i]
            if row.image_timestamp_us is not None and row.image_path:
                groups.setdefault((row.image_timestamp_us, row.image_path), []).append(i)
        self.cards = []
        self.by_step = {}
        self.by_group = {}
        for key in sorted(raw.keys() | groups.keys()):
            indices = tuple(groups.get(key, ()))
            for step in raw.get(key, (None,)):
                pos = len(self.cards)
                if step is not None:
                    self.by_step[step] = pos
                for group in indices:
                    self.by_group[group] = pos
                origin = ""
                if step is not None:
                    observation = state.steps[step].get("input_observation") or {}
                    strategy = observation.get("strategy")
                    origin = {"initial_snapshot": "开录", "terminal_snapshot": "收尾",
                              "resume_snapshot": "恢复", "task_boundary": "切任务"}.get(strategy, "")
                self.cards.append(GalleryCard(*key, step, indices, origin))
                indices = ()
        self.times = tuple(card.time_us for card in self.cards)
        # Different files may share one timestamp. Range writes affect every
        # group at that instant, not only the representative on the thumbnail.
        self.group_times = tuple(sorted((time, i) for (time, _), indices in groups.items() for i in indices))

    def groups_in_spans(self, spans):
        for start, end in spans:
            left = bisect_left(self.group_times, (start,))
            right = bisect_left(self.group_times, (end,), lo=left)
            for pos in range(left, right):
                yield self.group_times[pos][1]

    def selected_spans(self, selection) -> list[tuple[int, int]]:
        """A selected picture covers the time up to the next distinct capture."""
        spans = []
        for i in sorted(selection):
            if not 0 <= i < len(self.times):
                raise ValueError("画廊已变化，请重新选择时间范围")
            start = self.times[i]
            j = bisect_right(self.times, start, lo=i + 1)
            end = self.times[j] if j < len(self.times) else start + 1
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        return spans
