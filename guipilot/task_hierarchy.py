"""Task roles are annotations over the recorder's flat, ordered segments."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TaskRole:
    task_id: str
    text: str
    parent_id: str | None
    instruction: str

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


def task_parent_indices(segments: Sequence[Mapping[str, Any]]) -> tuple[int | None, ...]:
    """End a finite plan on its last member without editing the next recording."""
    parent = None
    parents = []
    for index, segment in enumerate(segments):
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


def task_roles(segments: Sequence[Mapping[str, Any]]) -> dict[str, TaskRole]:
    """Starts normally run to the next start. An explicit end is inclusive."""
    roles = {}
    for i, parent_index in enumerate(task_parent_indices(segments)):
        segment = segments[i]
        task_id = segment["task_id"]
        text = segment.get("user_instruction", "").strip()
        if i == parent_index and not text:
            raise ValueError(f"第 {i+1} 段请先填写长任务指令")
        if parent_index is not None and any(tag in text for tag in ("<|", "<intention>", "</intention>")):
            raise ValueError(f"第 {i+1} 段请只填写任务正文，不要包含消息或意图标签")
        parent = segments[parent_index] if parent_index is not None else None
        roles[task_id] = TaskRole(task_id, text, parent["task_id"] if parent else None,
                                  parent["user_instruction"].strip() if parent else text)
    return roles
