"""A review page begins at an explicit recorder reset, not at a training compact."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from guipilot.recording_segments import recording_input_event_timestamp_us, recording_spans


@dataclass(frozen=True, slots=True)
class HistoryPage:
    number: int
    first_span: int
    end_span: int
    start_step: int
    end_step: int
    start_event: int
    end_event: int
    start_us: int
    end_us: int
    sealed: bool

    @property
    def frames(self):
        return self.end_step - self.start_step

    @property
    def events(self):
        return self.end_event - self.start_event

    @property
    def parts(self):
        return self.end_span - self.first_span

    def row_range(self, rows):
        key = lambda row: row.recording_segment_index
        return range(bisect_left(rows, self.first_span, key=key), bisect_left(rows, self.end_span, key=key))

    def task_indices(self, tasks):
        return tuple(i for i, task in enumerate(tasks)
                     if task["start_step"] < self.end_step and
                     (task["end_step"] is None or task["end_step"] > self.start_step))


def history_pages(session, steps, events):
    """Keep linked physical spans together even across tasks and silent intervals."""
    times = tuple(map(recording_input_event_timestamp_us, events))
    spans = recording_spans(session, steps, times)
    starts = [i for i, span in enumerate(spans) if not i or span.history_break]
    result = []
    for number, (a, b) in enumerate(zip(starts, starts[1:] + [len(spans)]), 1):
        first, last = spans[a], spans[b-1]
        start_us = result[-1].end_us if result else 0
        end_us = last.end_us
        if end_us is None:
            end_us = max(start_us, times[last.end_event-1] if last.end_event else 0,
                         steps[last.end_step-1]["timestamp_ms"] * 1000 if last.end_step else 0)
        result.append(HistoryPage(number, a, b, first.start_step, last.end_step,
                                  first.start_event, last.end_event, start_us, end_us,
                                  all(span.end_us is not None for span in spans[a:b])))
    return tuple(result)


def step_bounds(state):
    page = getattr(state, "history_page", None)
    return (page.start_step, page.end_step) if page else (0, len(state.steps))


def clock_label(us):
    seconds = max(0, us // 1_000_000)
    hours, seconds = divmod(seconds, 3600)
    return f"{hours:02}:{seconds//60:02}:{seconds%60:02}" if hours else f"{seconds//60:02}:{seconds%60:02}"


def removal_blocker(session, pages, page):
    """Reject ambiguous and partially written inputs before touching the filesystem."""
    if not page or page not in pages:
        return "请先选择具体的历史段"
    if not all(p.sealed for p in pages):
        return "录制尚未完整封口，不能删除历史段"
    tasks = session["task_segments"]
    if any(t["status"] == "active" for t in tasks):
        return "仍有录制中的任务，请正常停止录制后重新载入"
    if not page.frames:
        return "此段没有可复核的画面，不能从这里删除"
    if len(pages) < 2:
        return "仅剩一个历史段，不能在标注页删除整个会话"
    if not any(p.frames for p in pages if p != page):
        return "删除后将没有可用画面，操作已取消"
    return ""
