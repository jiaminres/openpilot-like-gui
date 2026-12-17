"""Window review snapshots. A screenshot index must never identify an edit."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from guipilot.capture import (
    load_recording_session, next_session_metadata_updated_at,
    recording_output_lock, validate_session_payload,
)
from guipilot.window_actions import decode_window_actions
from guipilot.window_samples import WindowSample, apply_window_annotation, build_window_samples
from .review_metadata import write_recording_session_metadata_under_lock
from .review_steps import review_source_is_locked


def _versions(root, session):
    paths = ["session.json", session["steps_path"], session["events_path"]]
    result = {}
    for relative in paths:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("素材路径超出会话目录")
        try:
            info = path.stat()
        except FileNotFoundError:
            if relative != session["events_path"]:
                raise
            result[relative] = None  # Migrated, snapshot-only session.
        else:
            result[relative] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return result


@dataclass(frozen=True, slots=True)
class WindowReview:
    root: Path
    window_ms: int
    session: dict
    rows: tuple[WindowSample, ...]  # Base rows before window-specific edits.
    versions: dict
    read_only: bool

    def annotation(self, index):
        return self.session.get("window_annotations", {}).get(self.rows[index].window_id, {})

    def row(self, index):
        # An edit to the preceding group can also break this group's history.
        # Only its task and exclusion matter, not its own predecessor chain.
        previous = (apply_window_annotation(self.rows[index - 1], self.annotation(index - 1))
                    if index > 0 else None)
        return apply_window_annotation(self.rows[index], self.annotation(index), previous=previous)


def load_window_review(root: Path, window_ms: int) -> WindowReview:
    """Never create a lock or restore old edits during a read-only load."""
    root = root.resolve()
    session = load_recording_session(root)
    before = _versions(root, session)
    rows = build_window_samples({**session, "window_annotations": {}}, root, window_ms=window_ms)
    if _versions(root, session) != before or load_recording_session(root) != session:
        raise RuntimeError("素材在载入期间发生变化，请重新载入")
    return WindowReview(root, window_ms, session, rows, before, review_source_is_locked(root))


def save_window_annotation(review: WindowReview, index: int, annotation: dict) -> WindowReview:
    """Replace one annotation. Empty dict restores inherited labels, not missing source data."""
    if review.read_only:
        raise RuntimeError("当前会话只读，请在录制或训练结束后重新载入")
    if not 0 <= index < len(review.rows):
        raise ValueError("请先选择一个操作组")
    if not isinstance(annotation, dict):
        raise ValueError("操作组标注必须为对象")
    edits = dict(review.session.get("window_annotations", {}))
    key = review.rows[index].window_id
    if annotation:
        edits[key] = dict(annotation)
    else:
        edits.pop(key, None)
    metadata = dict(review.session["session"])
    metadata["updated_at"] = next_session_metadata_updated_at(metadata["updated_at"])
    session = {**review.session, "session": metadata, "window_annotations": edits}
    validate_session_payload(session)
    with recording_output_lock(review.root, kind="guipilot-window-review"):
        if (_versions(review.root, review.session) != review.versions
                or load_recording_session(review.root) != review.session):
            raise RuntimeError("素材或标注已变化，请重新载入后再保存")
        write_recording_session_metadata_under_lock(review.root, session)
        versions = _versions(review.root, session)
    return replace(review, session=session, versions=versions)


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
             "absolute": "移至", "relative": "相移", "wheel": "滚轮"}
    buttons = {"left": "鼠标左键", "right": "鼠标右键", "middle": "鼠标中键",
               "x1": "鼠标侧键 1", "x2": "鼠标侧键 2"}
    descriptions = []
    for group in groups:
        actions = []
        for event in group.events:
            value = buttons.get(event.value, event.value)
            actions.append(f"{names[event.kind]} {value}")
        label = "、".join(actions) if actions else "保持"
        descriptions.append(f"+{group.offset_ms} ms    {label} · {group.duration_ms} ms")
    elapsed = sum(group.duration_ms for group in groups)
    if elapsed != row.duration_ms:
        descriptions.append(f"编码 {elapsed:,} ms · 与录制相差 {elapsed-row.duration_ms:+,} ms")
    return "\n".join(descriptions)
