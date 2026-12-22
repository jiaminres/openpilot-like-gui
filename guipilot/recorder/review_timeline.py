"""Gallery coordinates are capture times, not the actions predicted from them."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from guipilot.recording_segments import recording_observation_timestamp_us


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
