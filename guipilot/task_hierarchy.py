"""Task roles are annotations over the recorder's flat, ordered segments."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from guipilot.subtask_text import split_subtask


@dataclass(frozen=True, slots=True)
class TaskRole:
    task_id: str
    text: str
    parent_id: str | None
    instruction: str
    # 在校验任务树时只拆一次，避免时间轴每次重绘都解析所有推导与短码。
    public_intent: str = ""
    supervise_think_open: bool = True

    @property
    def is_parent(self) -> bool:
        return self.task_id == self.parent_id

    @property
    def is_child(self) -> bool:
        return self.parent_id is not None and not self.is_parent

    def take_intention(self, emitted: set[str], *, supervised: bool) -> str | None:
        if not self.is_child or not self.text or not supervised or self.task_id in emitted:
            return None
        emitted.add(self.task_id)
        return self.text


def task_history_starts(session: Mapping[str, Any]) -> tuple[int, ...]:
    """Frame offsets of independent histories, not task changes or compact points."""
    spans = session.get("session", {}).get("recorder", {}).get("recording_segments", ())
    starts = {0}
    previous = 0
    for span in spans:
        if span["start_step"] > previous:  # An unsealed gap is its own recording.
            starts.add(previous)
        if span["history_break"]:
            starts.add(span["start_step"])
        previous = span["end_step"]
    tasks = session["task_segments"]
    if spans and tasks and (tasks[-1].get("end_step") or tasks[-1]["start_step"]) > previous:
        starts.add(previous)
    return tuple(sorted(starts))


def task_parent_indices(segments: Sequence[Mapping[str, Any]], *,
                        history_starts: Sequence[int] = ()) -> tuple[int | None, ...]:
    """An explicit stop includes its task. A reset ends the plan before the next task."""
    parent = None
    parents = []
    history = 0
    for index, segment in enumerate(segments):
        current = bisect_right(history_starts, segment.get("start_step", 0))
        if current != history:
            parent = None
            history = current
        start = segment.get("is_parent", False)
        stop = segment.get("ends_parent", False)
        if type(start) is not bool or type(stop) is not bool:
            raise ValueError(f"第 {index+1} 段的长任务起止标记必须为布尔值")
        if start:
            parent = index
        parents.append(parent)
        if stop:
            parent = None
    return tuple(parents)


def task_roles(segments: Sequence[Mapping[str, Any]], *,
               history_starts: Sequence[int] = ()) -> dict[str, TaskRole]:
    """Starts normally run to the next start. An explicit end is inclusive."""
    roles = {}
    for i, parent_index in enumerate(task_parent_indices(segments, history_starts=history_starts)):
        segment = segments[i]
        task_id = segment["task_id"]
        text = segment.get("user_instruction", "").strip()
        if i == parent_index and not text:
            raise ValueError(f"第 {i+1} 段请先填写长任务指令")
        try:
            note, public = split_subtask(text)
            if note and (parent_index is None or parent_index == i):
                raise ValueError("只有子任务意图能加推导标签，用户指令不能带推导")
        except ValueError as exc:
            raise ValueError(f"第 {i+1} 段：{exc}") from exc
        supervise = segment.get("supervise_think_open", True)
        if type(supervise) is not bool or (not supervise and not note):
            raise ValueError(f"第 {i+1} 段：只有带推导的子任务才可设置抑制思考")
        parent = segments[parent_index] if parent_index is not None else None
        roles[task_id] = TaskRole(task_id, text, parent["task_id"] if parent else None,
                                  parent["user_instruction"].strip() if parent else text,
                                  public_intent=public if parent is not None and parent_index != i else "",
                                  supervise_think_open=supervise)
    return roles


def session_task_roles(session: Mapping[str, Any]) -> dict[str, TaskRole]:
    return task_roles(session["task_segments"], history_starts=task_history_starts(session))
