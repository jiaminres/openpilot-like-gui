"""Display photographs in capture order; edit the associated input events."""
from __future__ import annotations

from bisect import bisect_left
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
    raw_step: int
    # 只标记在此图起始的组；组内原图仍按自己的输入事件归属。
    groups: tuple[int, ...]
    origin: str = ""


class ReviewTimeline:
    """Index fixed operation starts on the raw gallery, independent of training lookback."""

    def __init__(self, state, rows):
        from .review_steps import review_frame_indices, review_input_time

        # annotation_step 是新操作前的固定图。不能按训练时回看的 source_step、
        # 图片文件名或毫秒时间去重：不同输入可有相同的图片或时间戳。
        starts = {}
        page = getattr(state, "history_page", None)
        for i in page.row_range(rows) if page else range(len(rows)):
            starts.setdefault(rows[i].annotation_step, []).append(i)
        self.cards = []
        self.by_step = {}
        self.by_group = {}
        for pos, step in enumerate(review_frame_indices(state)):
            item = state.steps[step]
            self.by_step[step] = pos
            indices = tuple(starts.get(step, ()))
            for group in indices:
                self.by_group[group] = pos
            strategy = (item.get("input_observation") or {}).get("strategy")
            origin = {"initial_snapshot": "开录", "terminal_snapshot": "收尾",
                      "resume_snapshot": "恢复", "task_boundary": "切任务"}.get(strategy, "")
            self.cards.append(GalleryCard(recording_observation_timestamp_us(item),
                                          item["frame"]["path"], step, indices, origin))
        self.times = tuple(card.time_us for card in self.cards)
        self.group_times = tuple(sorted((r.target_start_us, i) for i, r in enumerate(rows)
                                        if i in self.by_group))
        self._group_end = {i: rows[i].target_end_us for _, i in self.group_times}
        self._spans = []
        for card in self.cards:
            if card.groups:
                # 选起点覆盖整组，选后续原图仍只改原事件；显示归属不扩大写入范围。
                spans = [(rows[i].target_start_us, rows[i].target_end_us) for i in card.groups]
            else:
                at = review_input_time(state, card.raw_step)
                spans = [(at, at+1)] if at is not None else []
            self._spans.append(tuple(spans))

    def action_time(self, index):
        return self._spans[index][0][0] if 0 <= index < len(self._spans) and self._spans[index] else None

    def groups_in_spans(self, spans):
        seen = set()
        for start, end in spans:
            left = max(0, bisect_left(self.group_times, (start,))-1)
            right = bisect_left(self.group_times, (end,), lo=left)
            for pos in range(left, right):
                index = self.group_times[pos][1]
                if index not in seen and self._group_end[index] > start:
                    seen.add(index)
                    yield index

    def selected_spans(self, selection) -> list[tuple[int, int]]:
        """One or more disjoint original-event intervals, even for shared photos."""
        intervals = []
        for i in sorted(selection):
            if not 0 <= i < len(self.times):
                raise ValueError("画廊已变化，请重新选择时间范围")
            intervals.extend(self._spans[i])
        spans = []
        for start, end in sorted(intervals):
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
        return spans
