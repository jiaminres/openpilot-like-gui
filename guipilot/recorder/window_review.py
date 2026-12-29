"""Window review snapshots. A screenshot index must never identify an edit."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from pathlib import Path

from guipilot.capture import (
    load_recording_session, next_session_metadata_updated_at,
    recording_output_lock, validate_session_payload,
)
from guipilot.window_actions import decode_window_actions
from guipilot.task_hierarchy import TaskRole, session_task_roles, task_history_starts
from guipilot.supervision_ranges import CaptureSupervision
from guipilot.window_samples import WindowSample, build_window_samples, project_window_annotations
from .review_metadata import _renumber_task_ranges, write_recording_session_metadata_under_lock
from .review_steps import review_source_is_locked


def _versions(root, session):
    paths = ["session.json", session["steps_path"], session["events_path"]]
    result = {}
    for relative in paths:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("素材路径超出会话目录")
        info = path.stat()
        result[relative] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return result


@dataclass(frozen=True, slots=True)
class WindowReview:
    root: Path
    window_ms: int
    session: dict
    rows: tuple[WindowSample, ...]  # Event-clock groups before intent projection.
    versions: dict
    read_only: bool
    history_starts: tuple[int, ...] = field(init=False)
    history_links: tuple[int, ...] = field(init=False)
    _effective: tuple[WindowSample, ...] = field(init=False, repr=False)
    task_numbers: dict[str, int] = field(init=False, repr=False)
    first_supervised: dict[str, int] = field(init=False, repr=False)
    roles: dict[str, TaskRole] = field(init=False, repr=False)
    starts: tuple[int, ...] = field(init=False, repr=False)
    samples: tuple[int | None, ...] = field(init=False, repr=False)
    _annotation_steps: tuple[int, ...] = field(init=False, repr=False)
    _intent_sources: tuple[str | None, ...] = field(init=False, repr=False)
    silent_indices: tuple[int, ...] = field(init=False, repr=False)
    capture_modes: CaptureSupervision = field(init=False, repr=False, compare=False)
    positions: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "roles", session_task_roles(self.session))
        object.__setattr__(self, "_effective", project_window_annotations(self.rows, self.session))
        object.__setattr__(self, "starts", tuple(r.target_start_us for r in self.rows))
        object.__setattr__(self, "positions", {r.window_id: i for i, r in enumerate(self.rows)})
        samples, sources = [], []
        first_supervised = {}
        number = 0
        parent = active = None
        for index, row in enumerate(self._effective):
            if row.loss_enabled:
                first_supervised.setdefault(row.task_id, index)
            number += int(row.loss_enabled)
            samples.append(number if row.loss_enabled else None)
            # 和训练历史一样，公开意图从实际发出它的首个监督组生效。
            # 仅推导、静默和空白段不替换目标；绝不将沿用的文字写回子任务。
            if row.history_break or not row.keep_in_context or row.parent_task_id != parent:
                active = None
            parent = row.parent_task_id
            if row.subtask_intent and self.roles[row.task_id].public_intent:
                active = row.task_id
            sources.append(active)
        object.__setattr__(self, "samples", tuple(samples))
        object.__setattr__(self, "first_supervised", first_supervised)
        object.__setattr__(self, "_intent_sources", tuple(sources))
        object.__setattr__(self, "_annotation_steps", tuple(row.annotation_step for row in self.rows))
        object.__setattr__(self, "silent_indices", tuple(i for i, row in enumerate(self._effective)
                                                         if row.context_only))
        object.__setattr__(self, "capture_modes", CaptureSupervision(self.session))
        object.__setattr__(self, "task_numbers", {
            t["task_id"]: i for i, t in enumerate(self.session["task_segments"], 1)})
        object.__setattr__(self, "history_starts", tuple(i for i, row in enumerate(self.rows)
                                                       if row.history_break and row.keep_in_context))
        object.__setattr__(self, "history_links", tuple(i for i, row in enumerate(self.rows)
                                                      if row.continued_history))

    def row(self, index):
        return self._effective[index]

    def intent_source(self, task_id, *, group=None, step=None):
        """决策图用确切组号；原图只向前查，含无独立操作组的截图。"""
        role = self.roles.get(task_id)
        if not role or not role.is_child:
            return None
        if group is None:
            if step is None:
                return None
            group = bisect_right(self._annotation_steps, step) - 1
        if group < 0 or self._effective[group].parent_task_id != role.parent_id:
            return None
        source = self._intent_sources[group]
        return self.roles.get(source)

    @property
    def effective(self):
        return self._effective

    def at_action(self, timestamp_us):
        """A decision belongs to one target, never to a later group's known prefill."""
        i = bisect_right(self.starts, timestamp_us) - 1
        if i >= 0 and timestamp_us < self.rows[i].target_end_us:
            return i
        return None

    def for_source(self, state, step):
        decision = state.decision_by_source.get(step)
        if decision is None:
            return None
        return self.at_action(decision.decision_start_us)

    def source_for_group(self, state, index):
        """Prefer an exact decision anchor. Raw frames are not one-to-one with groups."""
        row = self.rows[index]
        decision = state.decision_by_source.get(row.annotation_step)
        if decision is not None and self.at_action(decision.decision_start_us) == index:
            return row.annotation_step
        from .review_steps import review_nearest_step
        for decision in state.decision_by_source.values():
            if row.target_start_us <= decision.decision_start_us < row.target_end_us:
                return decision.source_step
        return review_nearest_step(state, row.annotation_step)


def load_window_review(root: Path, window_ms: int, *, state=None, progress=None) -> WindowReview:
    """Never create a lock or restore old edits during a read-only load."""
    root = root.resolve()
    session = state.session if state is not None else load_recording_session(root)
    before = _versions(root, session)
    if state is not None and (state.session_dir != root or (state.source_versions is not None and
            {name: list(version) for name, version in before.items()} != state.source_versions)):
        raise RuntimeError("素材或标注已变化，请重新载入后再分组")
    rows = build_window_samples(session, root, window_ms=window_ms, epoch=0, apply_annotations=False,
                                steps=state.steps if state is not None else None,
                                events=state.input_events if state is not None else None, progress=progress)
    if _versions(root, session) != before or load_recording_session(root) != session:
        raise RuntimeError("素材在载入期间发生变化，请重新载入")
    return WindowReview(root, window_ms, session, rows, before,
                        bool(state and state.read_only) or review_source_is_locked(root))


def save_supervision_ranges(review: WindowReview, spans, mode: str, *, state=None) -> WindowReview:
    """Change the event clock, never the sampled observation clock."""
    if review.read_only:
        raise RuntimeError("当前会话只读，请在录制或训练结束后重新载入")
    spans = tuple(spans)
    if not spans:
        raise ValueError("请先在画廊选择时间范围")
    current = CaptureSupervision(review.session)
    updated = current.paint(spans, mode)
    if updated == current.ranges:
        if _versions(review.root, review.session) != review.versions:
            raise RuntimeError("素材或标注已变化，请重新载入后再保存")
        return review
    session = _changed_session(review, supervision_ranges_us=updated)
    # A selection may start in the middle of an existing group. Recompute
    # boundaries so an excluded edge can never be learnt via its neighbour.
    rows = build_window_samples(session, review.root, window_ms=review.window_ms, epoch=0,
                                apply_annotations=False, steps=state.steps if state is not None else None,
                                events=state.input_events if state is not None else None)
    return _save_metadata(review, rows, supervision_ranges_us=updated)


def save_task_plan(review: WindowReview, edits: dict[str, tuple[str, bool] | tuple[str, bool, bool]]) -> WindowReview:
    """Edit text and long-task starts atomically. A plan never moves an event or a boundary."""
    tasks = []
    for old in review.session["task_segments"]:
        if old["task_id"] not in edits:
            tasks.append(old)
            continue
        edit = edits[old["task_id"]]
        text, start = edit[:2]
        supervise = edit[2] if len(edit) == 3 else old.get("supervise_think_open", True)
        if len(edit) not in (2, 3) or type(supervise) is not bool:
            raise ValueError("推导监督标记无效")
        if not isinstance(text, str) or type(start) is not bool:
            raise ValueError("任务文字或长任务起点标记无效")
        task = {**old, "user_instruction": text.strip()}
        if not supervise and not start and text.strip().startswith("<think>"):
            task["supervise_think_open"] = False
        else:
            task.pop("supervise_think_open", None)
        if start:
            task["is_parent"] = True
        else:
            task.pop("is_parent", None)
        tasks.append(task)
    roles = session_task_roles({**review.session, "task_segments": tasks})
    if edits.keys() - roles.keys():
        raise ValueError("任务段已变化，请重新载入")
    if any(r.is_child != review.roles[k].is_child for k, r in roles.items()):
        # 新用户轮次从零队列开始，不能保留旧子段的截图或预测范围。
        rows = build_window_samples({**review.session, "task_segments": tasks}, review.root,
                                    window_ms=review.window_ms, epoch=0, apply_annotations=False)
    else:
        rows = tuple(replace(row, task_text=roles[row.task_id].text) if row.task_id in edits else row
                     for row in review.rows)
    return _save_metadata(review, rows, task_segments=tasks)


def save_task_boundaries(review, ranges, step_count):
    """The loaded steps are version-checked under lock, so never rescan the log for its length."""
    from guipilot.capture.session_recording import validate_task_coverage

    if any(t.get("status") == "active" for t in review.session["task_segments"]):
        raise ValueError("录制中仍有未结束任务，不能修改边界")
    tasks = _renumber_task_ranges(ranges)
    if any(t["start_step"] >= t["end_step"] for t in tasks):
        raise ValueError("任务段不能为空")
    validate_task_coverage(tasks, step_count)
    required = {offset for offset in task_history_starts(review.session) if offset < step_count}
    if required.difference(t["start_step"] for t in tasks):
        raise ValueError("历史重置处必须保留独立的任务边界")
    _commit_metadata(review, _changed_session(review, task_segments=tasks))


def _changed_session(review, **changes):
    if review.read_only:
        raise RuntimeError("当前会话只读，请在录制或训练结束后重新载入")
    metadata = dict(review.session["session"])
    metadata["updated_at"] = next_session_metadata_updated_at(metadata["updated_at"])
    session = {**review.session, "session": metadata, **changes}
    validate_session_payload(session)
    return session


def _commit_metadata(review, session):
    with recording_output_lock(review.root, kind="guipilot-window-review"):
        if (_versions(review.root, review.session) != review.versions
                or load_recording_session(review.root) != review.session):
            raise RuntimeError("素材或标注已变化，请重新载入后再保存")
        write_recording_session_metadata_under_lock(review.root, session)
        return _versions(review.root, session)


def _save_metadata(review, rows, **changes):
    session = _changed_session(review, **changes)
    # Validate the projection before committing without rebuilding it twice.
    updated = replace(review, session=session, rows=rows, versions={})
    updated.versions.update(_commit_metadata(review, session))
    return updated


def window_clock(us: int) -> str:
    if us < 0:
        return "尚未录制"
    minutes, remainder = divmod(us // 1000, 60000)
    seconds, ms = divmod(remainder, 1000)
    return f"{minutes:02}:{seconds:02}.{ms:03}"


def describe_actions(row: WindowSample) -> str:
    """Display the actual quantized training target rather than unquantized source times."""
    if not row.target_ids:
        return row.skip_reason or "没有可解码的目标"
    groups = decode_window_actions(row.target_ids, initial_state=row.initial_state)
    names = {"key_down": "按下", "key_up": "松开", "button_down": "按下", "button_up": "松开",
             "absolute": "移至", "wheel": "滚轮"}
    buttons = {"left": "鼠标左键", "right": "鼠标右键", "middle": "鼠标中键",
               "x1": "鼠标侧键 1", "x2": "鼠标侧键 2"}
    descriptions = []
    for group in groups:
        actions = []
        for event in group.events:
            value = buttons.get(event.value, event.value)
            if event.kind == "absolute":
                value = f"[{value[0]},{value[1]}]"
            actions.append(f"{names[event.kind]} {value}")
        label = "、".join(actions) if actions else "保持"
        descriptions.append(f"+{group.offset_ms} ms    {label} · {group.duration_ms} ms")
    elapsed = sum(group.duration_ms for group in groups)
    if elapsed != row.duration_ms:
        descriptions.append(f"编码 {elapsed:,} ms · 与录制相差 {elapsed-row.duration_ms:+,} ms")
    return "\n".join(descriptions)
