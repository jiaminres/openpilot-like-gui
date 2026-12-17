"""Read-only observation windows for both annotation and supervised learning.

All hard boundaries and half-open event partitions use recording-clock
microseconds. Only the action codec gets integer offsets in milliseconds.
This module must stay usable in the desktop process without importing Torch.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from guipilot.capture import iter_recording_input_events, iter_recording_steps
from guipilot.recording_segments import (
    is_terminal,
    recording_input_event_timestamp_us,
    recording_observation_available_timestamp_us,
    recording_observation_timestamp_us,
    recording_spans,
)
from guipilot.window_actions import (
    WindowEvent, WindowState, cursor_bins, encode_window_actions, events_from_state_change,
)
from guipilot.window_policy import (
    DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_LEAD_MS, validate_prediction_window,
)

Row = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class WindowSample:
    # One screenshot can serve multiple observations. Only window_id addresses
    # a window annotation; source_step points back into the original step log.
    window_id: str
    source_step: int
    annotation_step: int
    recording_segment_index: int
    window_ms: int
    lead_ms: int
    image_path: str
    image_width: int
    image_height: int
    observation_us: int
    image_timestamp_us: int | None
    image_age_us: int | None
    target_start_us: int
    target_end_us: int
    action_space: str
    source_state: Row
    initial_state: Row
    final_state: Row
    queued_events: tuple[Row, ...]
    target_events: tuple[Row, ...]
    queued_changes: tuple[WindowEvent, ...]
    target_changes: tuple[WindowEvent, ...]
    queued_text: str
    initial_state_text: str
    target_text: str
    target_ids: tuple[int, ...]
    coordinate_mask: tuple[bool, ...]
    task_id: str
    task_text: str
    intention_text: str | None
    history_break: bool
    loss_enabled: bool
    skip_reason: str
    prefix_ids: tuple[int, ...] = ()
    prefix_text: str = ""

    @property
    def duration_ms(self) -> int:
        # Round the open right edge up so even the final microsecond is in range.
        return (self.target_end_us - self.target_start_us + 999) // 1000

    @property
    def actual_lead_us(self) -> int:
        return self.target_start_us - self.observation_us

    @property
    def actual_lead_ms(self) -> int | float:
        ms, remainder = divmod(self.actual_lead_us, 1000)
        return self.actual_lead_us / 1000 if remainder else ms

    @property
    def warmup(self) -> bool:
        return self.actual_lead_us < self.lead_ms * 1000


def _persistent(state: Row) -> dict:
    """Wheel impulses are not button state and never carry across a cut."""
    return {**state, "wheel_delta": {**state.get("wheel_delta", {}), "dx": 0, "dy": 0}}


def render_initial_state(state: Row) -> str:
    held = WindowState.from_input(state)
    cursor = cursor_bins(state)
    position = f"({cursor[0]},{cursor[1]})" if cursor is not None else "未知"
    return (f"键盘={'+'.join(held.keys_down) or '无'}；鼠标按键={'+'.join(held.mouse_buttons_down) or '无'}；"
            f"指针={position}")


_ACTION_NAMES = {"key_down": "按下", "key_up": "松开", "button_down": "按下鼠标",
                 "button_up": "松开鼠标", "absolute": "移至", "relative": "相移", "wheel": "滚轮"}


def render_queued_events(changes: Sequence[WindowEvent], *, offsets_us: Sequence[int] | None = None) -> str:
    """Describe already scheduled commands, without target quantization or labels."""
    if offsets_us is None:
        offsets_us = tuple(change.offset_ms * 1000 for change in changes)
    parts = []
    for change, offset in zip(changes, offsets_us, strict=True):
        ms, remainder = divmod(offset, 1000)
        when = f"{ms}.{remainder:03d}".rstrip("0") if remainder else str(ms)
        value = change.value
        if isinstance(value, tuple):
            value = f"({value[0]},{value[1]})"
        parts.append(f"+{when}ms {_ACTION_NAMES[change.kind]}{value}")
    return "；".join(parts) or "无"


def _changes(events: Sequence[Row], before: Row, start_us: int, action_space: str):
    changes, offsets = [], []
    for event in events:
        offset = recording_input_event_timestamp_us(event) - start_us
        state = event["input_state"]
        delta = events_from_state_change(before, state, offset_ms=offset // 1000, action_space=action_space)
        changes.extend(delta)
        offsets.extend([offset] * len(delta))
        before = state
    return tuple(changes), tuple(offsets)


def executed_between_observations(previous: WindowSample, current: WindowSample) -> tuple[int, ...]:
    """Archive [previous observation, current observation) once, without EOS.

    At the next observation the old queue has run. Promote those events and
    only the executed part of the old target; never slice quantized tokens
    (a cut may fall within a hold or between two sub-ms input edges).
    """
    start, stop = previous.observation_us, current.observation_us
    if (current.history_break or not previous.loss_enabled or not current.loss_enabled
            or previous.recording_segment_index != current.recording_segment_index
            or previous.target_end_us != current.target_start_us
            or not start < stop <= previous.target_end_us):
        raise ValueError("cannot archive actions across an invalid observation boundary")
    events = tuple(e for e in (*previous.queued_events, *previous.target_events)
                   if start <= recording_input_event_timestamp_us(e) < stop)
    changes, _ = _changes(events, previous.source_state, start, previous.action_space)
    encoded = encode_window_actions(changes, window_ms=(stop-start+999)//1000,
                                    initial_state=previous.source_state, exact_end=True)
    return encoded.token_ids[:-1]


@dataclass(frozen=True, slots=True)
class _Policy:
    task_id: str
    task_text: str
    excluded: bool
    focus: Row
    intent: str | None


def _policy(session: Row, step: Row) -> _Policy:
    key = int(step["step_index"])

    def contains(segment):
        end = segment.get("end_step")
        return segment["start_step"] <= key and (end is None or key < end)

    task = next((seg for seg in session.get("task_segments", ()) if contains(seg)), {})
    override = session.get("frame_training_overrides", {}).get(str(key))
    if override is None:
        override = next((seg for seg in reversed(session.get("training_segments", ())) if contains(seg)), {})
    mode = override.get("mode", "include")
    if mode not in ("include", "exclude"):
        raise ValueError(f"帧 {key} 训练标注无效")
    intent = session.get("frame_intent_overrides", {}).get(str(key))
    return _Policy(str(task.get("task_id", "")), str(task.get("user_instruction", "")).strip(),
                   mode == "exclude", step["input_state"].get("focus", {}),
                   None if intent is None else "" if intent.get("mode") == "empty" else intent["text"].strip())


def _reason(policies, before, events):
    first = policies[0]
    if any((p.task_id, p.task_text) != (first.task_id, first.task_text) for p in policies[1:]):
        return "窗口跨越任务边界"
    if any(p.excluded for p in policies):
        return "涉及原标注排除区间"
    focus = before.get("focus", {})
    if (not focus.get("focused", True) or any(p.focus != focus for p in policies)
            or any(e["input_state"].get("focus", {}) != focus for e in events)):
        return "窗口失焦或前台窗口变化"
    return ""


def apply_window_annotation(row: WindowSample, annotation: Row, *,
                            previous: WindowSample | None = None) -> WindowSample:
    """Apply a saved edit to an *unmodified* row, never bypassing a hard exclusion.

    Annotation previews need just the one row. Training also supplies the
    previous edited row so a changed instruction starts a new history.
    """
    mode = annotation.get("mode", "include")
    if mode not in ("include", "exclude"):
        raise ValueError(f"{row.window_id} 训练标注无效")
    task = row.task_text if annotation.get("task") is None else annotation["task"].strip()
    intent = annotation.get("intent", row.intention_text)
    reason = row.skip_reason or ("窗口已标记排除" if mode == "exclude" else "")
    boundary = row.history_break or bool(reason) or (previous is not None and (
        not previous.loss_enabled or previous.task_text != task))
    if not annotation and boundary == row.history_break:
        return row
    return replace(row, task_text=task, intention_text=intent, history_break=boundary,
                   loss_enabled=not reason, skip_reason=reason)


def _migrated_steps(steps):
    return bool(steps) and all((row.get("input_observation") or {}).get("strategy") == "migrated_snapshot"
                               for row in steps)


def _derived_events(steps):
    # Legacy snapshots have only poll times, not physical edge times. The
    # first state initializes this recording only; it is never a fake press.
    return tuple(dict(timestamp_us=recording_observation_available_timestamp_us(row),
                      timestamp_ms=row["timestamp_ms"], event_index=row["step_index"],
                      event_type="legacy_polled_state", input_state=row["input_state"])
                 for row in steps[1:])


def _edge_rows(steps, events, event_times, policies, times, stop, width, lead):
    """Find edge-anchored groups, never extending a label across a hard cut.

    Motion and keyboard auto-repeat are retained in the event log, but neither
    starts a group. W is measured from the *first* edge, not the most recent.
    """
    cuts = {stop}
    for index, (a, b) in enumerate(zip(policies, policies[1:]), 1):
        if (a.task_id, a.task_text, a.excluded, a.focus) != (b.task_id, b.task_text, b.excluded, b.focus):
            cuts.add(times[index])
    previous = steps[0]["input_state"]
    candidates = []
    for i, (event, timestamp) in enumerate(zip(events, event_times, strict=True)):
        if timestamp >= stop:
            break
        state = event["input_state"]
        if previous.get("focus", {}) != state.get("focus", {}):
            cuts.add(timestamp)
        wheel = state.get("wheel_delta", {})
        if (WindowState.from_input(previous) != WindowState.from_input(state)
                or wheel.get("dx", 0) or wheel.get("dy", 0)):
            candidates.append((timestamp, i))
        previous = state
    cuts = sorted(cut for cut in cuts if cut <= stop)
    anchor = None
    for s, event_index in candidates:
        cut_index = bisect_right(cuts, s)
        left = cuts[cut_index - 1] if cut_index else None
        right = cuts[cut_index]
        # A missing initial picture, or a lead strip that would cross a cut,
        # must not consume the first usable edge of the new segment.
        eligible = s > times[0] and (left is None or s - lead >= left)
        if anchor is not None:
            old_start, old_index, old_left, old_right, old_eligible = anchor
            if s < old_right and s < old_start + width and (old_eligible or not eligible):
                continue
            yield old_start, min(s, old_right), old_index, old_left
        anchor = s, event_index, left, right, eligible
    if anchor is not None:
        s, event_index, left, right, _ = anchor
        yield s, right, event_index, left


def _windows(session, steps, events, segment_index, stop_us, window_ms, lead_ms):
    if not steps:
        return
    action_space = session.get("training", {}).get("action_space", "absolute_pointer")
    if action_space not in ("absolute_pointer", "relative_mouse"):
        raise ValueError("不支持的鼠标动作空间")
    times = tuple(recording_observation_available_timestamp_us(step) for step in steps)
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("录制观察可用时刻倒序")
    if stop_us is None:
        # Unsealed old footage: no subsequent run or input can extend it.
        stop_us = recording_observation_timestamp_us(steps[-1])
    if not events and _migrated_steps(steps):
        events = _derived_events(steps)
    event_times = tuple(map(recording_input_event_timestamp_us, events))
    policies = tuple(_policy(session, step) for step in steps)
    annotations = session.get("window_annotations", {})
    width, lead = window_ms * 1000, lead_ms * 1000
    predictions = tuple(event["prediction_observation"] for event in events if event.get("prediction_observation"))
    sample_times = tuple(item["sample_us"] for item in predictions)
    if any(a > b for a, b in zip(sample_times, sample_times[1:])):
        raise ValueError("预测截图时间倒序")
    previous = None
    for start, end, index, cut in _edge_rows(steps, events, event_times, policies, times, stop_us, width, lead):
        event_id = events[index]["event_index"]
        key = f"edge-w{window_ms}-l{lead_ms}-s{segment_index}-e{event_id}-t{start}"
        annotation = annotations.get(key, {})
        # The first group may have a shorter lead, but only if the initial
        # observation (including its input snapshot) really preceded the edge.
        t = max(start - lead, min(start, times[0]))
        i = bisect_right(times, min(start - 1, t)) - 1
        pre_edge = bisect_left(times, start) - 1
        annotator = max(0, pre_edge)
        policy = policies[annotator]
        picture, captured = None, None
        if i >= 0 and not is_terminal(steps[i]):
            picture = steps[i]["frame"]
            captured = recording_observation_timestamp_us(steps[i])
            j = bisect_right(sample_times, t) - 1
            if j >= 0:
                prediction = predictions[j]
                if prediction["capture_ended_us"] > prediction["sample_us"]:
                    raise ValueError(f"{key} 预测截图来自未来")
                if prediction["capture_ended_us"] >= captured:
                    picture, captured = prediction["frame"], prediction["capture_ended_us"]
            if captured > t:
                raise ValueError(f"{key} 画面来自未来")
        lo = bisect_left(event_times, max(t, cut) if cut is not None else t)
        mid = bisect_left(event_times, start, lo)
        hi = bisect_left(event_times, end, mid)
        queued, target = events[lo:mid], events[mid:hi]

        # Never initialize an early, unobserved edge from the state sampled
        # *after* it. A disabled audit row may have no known starting state.
        initial_snapshot = steps[0]["input_state"] if i >= 0 else {}
        before, initial, final = (
            _persistent(events[pos-1]["input_state"] if pos else initial_snapshot) for pos in (lo, mid, hi))
        if picture is None:
            reason = "缺少早于操作的真实画面，无法预热"
        elif cut is not None and (t < cut or captured < cut):
            reason = "提前量或截图跨任务、焦点或排除边界"
        else:
            reason = _reason(policies[i:bisect_left(times, end)], before, events[lo:hi])
        pending, offsets = _changes(queued, before, t, action_space)
        changes, _ = _changes(target, initial, start, action_space) if i >= 0 else ((), ())
        duration_ms = (end - start + 999) // 1000
        prefix = None
        try:
            if i >= 0 and start > t:
                prefix = encode_window_actions(pending, window_ms=(start - t + 999)//1000,
                                               initial_state=before, exact_offsets=True)
                if prefix.groups[-1].state != WindowState.from_input(initial):
                    raise ValueError("已知动作前缀不能还原预测起始状态")
            encoded = (encode_window_actions(changes, window_ms=duration_ms, initial_state=initial)
                       if i >= 0 else None)
        except ValueError as error:
            # Never drop a trajectory point to make a dense window trainable.
            reason = reason or f"动作无法完整编码：{error}"
            encoded = None
        boundary = (previous is None or bool(reason) or previous.target_end_us != start
                    or policy.task_id != previous.task_id or cut is not None and previous.target_start_us < cut)
        row = WindowSample(
            window_id=key, source_step=steps[max(0, i)]["step_index"], annotation_step=steps[annotator]["step_index"],
            recording_segment_index=segment_index, window_ms=window_ms, lead_ms=lead_ms,
            image_path=picture["path"] if picture else "", image_width=picture["width"] if picture else 0,
            image_height=picture["height"] if picture else 0, observation_us=t, image_timestamp_us=captured,
            image_age_us=t-captured if captured is not None else None, target_start_us=start, target_end_us=end,
            action_space=action_space, source_state=before, initial_state=initial, final_state=final,
            queued_events=queued, target_events=target, queued_changes=pending, target_changes=changes,
            queued_text=render_queued_events(pending, offsets_us=offsets), initial_state_text=render_initial_state(initial),
            prefix_ids=prefix.token_ids[:-1] if prefix else (), prefix_text=prefix.text if prefix else "",
            target_text=encoded.text if encoded else "", target_ids=encoded.token_ids if encoded else (),
            coordinate_mask=encoded.coordinate_mask if encoded else (), task_id=policy.task_id, task_text=policy.task_text,
            intention_text=policy.intent, history_break=boundary, loss_enabled=not reason, skip_reason=reason)
        previous = apply_window_annotation(row, annotation, previous=previous)
        yield previous


def build_window_samples(session: Row, root: str | Path, *, window_ms: int = DEFAULT_PREDICTION_WINDOW_MS,
                         lead_ms: int = PREDICTION_LEAD_MS, steps: Sequence[Row] | None = None,
                         events: Sequence[Row] | None = None) -> tuple[WindowSample, ...]:
    """Project edge-driven groups, including explicitly disabled review rows.

    A real input edge at s starts a group. The queued strip is [t,s).
    Keep every change from s until the first eligible edge at or beyond
    s+W (or a hard boundary), with no fabricated observation or padded tail.
    """
    validate_prediction_window(window_ms)
    if type(lead_ms) is not int or lead_ms < 0:
        raise ValueError("预测提前量必须是非负整数毫秒")
    root = Path(root)
    steps = tuple(iter_recording_steps(root, recording_session=session) if steps is None else steps)
    if events is None:
        if _migrated_steps(steps) and not (root / session["events_path"]).exists():
            events = ()
        else:
            events = tuple(iter_recording_input_events(root, recording_session=session))
    events = tuple(events)
    event_times = tuple(map(recording_input_event_timestamp_us, events))
    if any(a > b for a, b in zip(event_times, event_times[1:])):
        raise ValueError("录制输入事件时间倒序")
    rows = []
    for index, span in enumerate(recording_spans(session, steps, event_times)):
        rows.extend(_windows(session, steps[span.start_step:span.end_step],
                             events[span.start_event:span.end_event], index, span.end_us,
                             window_ms, lead_ms))
    return tuple(rows)
