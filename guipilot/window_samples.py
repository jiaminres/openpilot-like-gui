"""Read-only observation windows for both annotation and supervised learning.

All hard boundaries and half-open event partitions use recording-clock
microseconds. Only the action codec gets integer offsets in milliseconds.
This module must stay usable in the desktop process without importing Torch.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Any

from guipilot.capture import iter_recording_input_events, iter_recording_steps
from guipilot.capture.session_recording import validate_task_coverage
from guipilot.supervision_ranges import CaptureSupervision
from guipilot.task_hierarchy import session_task_roles
from guipilot.recording_segments import (
    action_stop_exclusive_us,
    is_terminal,
    recording_input_event_timestamp_us,
    recording_observation_available_timestamp_us,
    recording_observation_timestamp_us,
    recording_spans,
)
from guipilot.window_actions import (
    WindowEvent, WindowState, cursor_bins, encode_window_actions, events_from_state_change,
)
from guipilot.subtask_text import subtask_prefix
from guipilot.window_policy import (
    DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_LEAD_MS, LOOKBACK_SEED, draw_lookback_ms, validate_prediction_window,
)

Row = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class WindowSample:
    # window_id identifies a particular grouping, not a durable annotation.
    # Multiple observations may use the same photograph.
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
    history_break: bool
    loss_enabled: bool
    skip_reason: str
    prefix_ids: tuple[int, ...] = ()
    prefix_text: str = ""
    context_only: bool = False
    continued_history: bool = False
    # The projection and the trainer must agree on exactly which history
    # entries can be encoded. Computed once, never from a future run's events.
    executed_history_ids: tuple[int, ...] = ()
    # task_id always identifies the physical segment (grouping/editing).
    # A long instruction can cover many such segments without new user turns.
    parent_task_id: str | None = None
    subtask_intent: str | None = None
    supervise_think_open: bool = True
    history_reason: str = ""
    merged_pointer_points: int = 0
    cold_start: bool = False

    @property
    def response_text(self) -> str:
        return subtask_prefix(self.subtask_intent) + self.target_text

    @property
    def keep_in_context(self) -> bool:
        """Silent demonstrations carry history; rejected or broken observations never do."""
        return self.loss_enabled or self.context_only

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
        return 0 < self.actual_lead_us < self.lead_ms * 1000


def _persistent(state: Row) -> dict:
    """Wheel impulses are not button state and never carry across a cut."""
    return {**state, "wheel_delta": {**state.get("wheel_delta", {}), "dx": 0, "dy": 0}}


def render_initial_state(state: Row) -> str:
    held = WindowState.from_input(state)
    cursor = cursor_bins(state)
    position = f"[{cursor[0]},{cursor[1]}]" if cursor is not None else "未知"
    return (f"键盘={'+'.join(held.keys_down) or '无'}；鼠标按键={'+'.join(held.mouse_buttons_down) or '无'}；"
            f"指针={position}")


_ACTION_NAMES = {"key_down": "按下", "key_up": "松开", "button_down": "按下鼠标",
                 "button_up": "松开鼠标", "absolute": "移至", "wheel": "滚轮"}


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
            value = f"[{value[0]},{value[1]}]" if change.kind == "absolute" else f"({value[0]},{value[1]})"
        parts.append(f"+{when}ms {_ACTION_NAMES[change.kind]}{value}")
    return "；".join(parts) or "无"


def _changes(events: Sequence[Row], before: Row, start_us: int, action_space: str):
    # Both the prefill and supervised response are expressed in whole ms.
    # Keep the exact raw event stream intact. Only the *encoding* groups
    # pointer samples, independently in each half-open observation interval.
    changes, offsets, merged = [], [], 0

    def tick(event):
        return (recording_input_event_timestamp_us(event) - start_us) // 1000

    for ms, bucket in groupby(events, key=tick):
        origin = before
        edges, edge_offsets = [], []
        wheels, wheel_offsets = [], []
        moves = 0
        pointer_offset = 0
        for event in bucket:
            state = event["input_state"]
            offset = recording_input_event_timestamp_us(event) - start_us
            moved = False
            # Input snapshots contain persistent button/key state. Do not
            # discard a tap or scroll impulse when simplifying pointer motion.
            for change in events_from_state_change(before, state, offset_ms=ms, action_space=action_space):
                if change.kind == "absolute":
                    # Keyboard snapshots include a measured cursor, but an
                    # unheld mouse may have drifted since the preceding edge.
                    if (event.get("event_type") in ("key_press", "key_release", "key_down", "key_up")
                            and not state.get("mouse_buttons_down") and not before.get("mouse_buttons_down")):
                        continue
                    moved = True
                    pointer_offset = offset
                elif change.kind == "wheel":
                    wheels.append(change)
                    wheel_offsets.append(offset)
                else:
                    edges.append(change)
                    edge_offsets.append(offset)
            moves += int(moved)
            before = state
        # One absolute endpoint for this tick.
        # A pointer pair precedes any simultaneous keyboard/button edges.
        emitted = False
        if moves:
            for move in events_from_state_change(origin, before, offset_ms=ms, action_space=action_space):
                if move.kind == "absolute":
                    changes.append(move)
                    offsets.append(pointer_offset)
                    emitted = True
            merged += moves - int(emitted)
        # A cold-start photo can already show the cursor at the click.
        # The click still has a target even if that coordinate did not change.
        if not emitted and (wheels or any(e.kind == "button_down" for e in edges)):
            location = cursor_bins(before)
            if location is not None:
                changes.append(WindowEvent(ms, "absolute", location))
                offsets.append(wheel_offsets[0] if wheels else edge_offsets[0])
        # One physical tick is serialized as position, wheel, then edges.
        # Keep edge order and individual impulses; never cancel an up/down pair.
        changes.extend(wheels)
        offsets.extend(wheel_offsets)
        changes.extend(edges)
        offsets.extend(edge_offsets)
    return tuple(changes), tuple(offsets), merged


def executed_between_observations(previous: WindowSample, current: WindowSample) -> tuple[int, ...]:
    """Archive [previous observation, current observation) once, without EOS.

    At the next observation the old queue has run. Promote those events and
    only the executed part of the old target; never slice quantized tokens
    (a cut may fall within a hold or between two sub-ms input edges).
    """
    linked = current.continued_history
    start = previous.observation_us
    stop = previous.target_end_us if linked else current.observation_us
    if (current.history_break or not previous.keep_in_context or not current.keep_in_context
            or linked != (previous.recording_segment_index != current.recording_segment_index)
            or (linked and stop > current.observation_us)
            or (not linked and previous.target_end_us != current.target_start_us)
            or not start <= stop <= previous.target_end_us):
        raise ValueError("cannot archive actions across an invalid observation boundary")
    if start == stop:
        # Two warm-up groups can share the same observation. The known
        # queue, not a fictitious elapsed action, contains the earlier input.
        return ()
    events = tuple(e for e in (*previous.queued_events, *previous.target_events)
                   if start <= recording_input_event_timestamp_us(e) < stop)
    changes, _, _ = _changes(events, previous.source_state, start, previous.action_space)
    encoded = encode_window_actions(changes, window_ms=(stop-start+999)//1000,
                                    initial_state=previous.source_state, exact_end=True)
    return encoded.token_ids[:-1]


@dataclass(frozen=True, slots=True)
class _Policy:
    task_id: str
    task_text: str
    user_id: str
    supervision: str | None
    focus: Row


def _policy(session: Row, step: Row, role) -> _Policy:
    key = int(step["step_index"])

    def contains(segment):
        end = segment.get("end_step")
        return segment["start_step"] <= key and (end is None or key < end)

    override = session.get("frame_training_overrides", {}).get(str(key))
    if override is None:
        override = next((seg for seg in reversed(session.get("training_segments", ())) if contains(seg)), {})
    mode = override.get("mode")
    if mode not in (None, "include", "exclude"):
        raise ValueError(f"帧 {key} 训练标注无效")
    return _Policy(role.task_id, role.text, role.parent_id or role.task_id,
                   mode, step["input_state"].get("focus", {}))


def _reason(policies, before, events):
    focus = before.get("focus", {})
    if (not focus.get("focused", True) or any(p.focus != focus for p in policies)
            or any(e["input_state"].get("focus", {}) != focus for e in events)):
        return "窗口失焦或前台窗口变化"
    return ""


def project_window_annotations(rows: Sequence[WindowSample], session: Row) -> tuple[WindowSample, ...]:
    """Resolve editable labels *after* hard grouping, shared by review and training."""
    roles = session_task_roles(session)
    annotations = session.get("window_annotations", {})  # Pre-existing group annotations only.
    supervision = CaptureSupervision(session)
    emitted = set()
    projected = []
    for row in rows:
        role = roles[row.task_id]
        # The event anchor is independent of the epoch's sampled image.
        mode = supervision.at(row.target_start_us)
        if mode is None and row.window_id in annotations:
            # Preserve previous explicit exclusions, never per-window task
            # or intent text. New edits only use the input-event clock.
            mode = annotations[row.window_id].get("mode")
        if mode is not None and row.keep_in_context and row.loss_enabled != (mode == "include"):
            row = replace(row, loss_enabled=mode == "include", context_only=mode == "exclude")
        if role.parent_id is not None:
            # A silent or invalid first group must not conceal a later supervised
            # start, nor may a wholly silent task leak into the following task.
            intent = role.take_intention(emitted, supervised=row.loss_enabled)
            row = replace(row, parent_task_id=role.parent_id, task_text=role.instruction,
                          subtask_intent=intent, supervise_think_open=role.supervise_think_open if intent else True)
        projected.append(row)
    return tuple(projected)


def _real_edge(event, previous):
    """A repeated state is not an observation anchor, even if a packet was recorded."""
    state = event["input_state"]
    wheel = state.get("wheel_delta", {})
    if (WindowState.from_input(previous) != WindowState.from_input(state)
            or wheel.get("dx", 0) or wheel.get("dy", 0)):
        return True
    return (event.get("event_type") == "mouse_drag"
            or state.get("cursor") != previous.get("cursor")
            and (bool(state.get("mouse_buttons_down")) or event.get("event_type") not in
                 ("key_press", "key_release", "key_down", "key_up")))


def _edge_rows(steps, events, event_times, policies, times, stop, width, supervision):
    """Split prediction targets on task/mode; only a focus loss cuts history.

    Old explicit mouse moves remain in the source; new recordings only capture drags.
    A change in task or supervision splits targets without splitting history.
    """
    cuts = {stop}
    for index, (a, b) in enumerate(zip(policies, policies[1:]), 1):
        if a.focus != b.focus:
            cuts.add(times[index])
    previous = steps[0]["input_state"]
    candidates = []
    for i, (event, timestamp) in enumerate(zip(events, event_times, strict=True)):
        if timestamp >= stop:
            break
        state = event["input_state"]
        if previous.get("focus", {}) != state.get("focus", {}):
            cuts.add(timestamp)
        # A queued action may precede the picture for its next task. Classify
        # by the last real frame *before this event*, not by the look-back.
        p = policies[max(0, bisect_left(times, timestamp)-1)]
        mode = supervision.at(timestamp) or p.supervision
        silent = event.get("context_only", False) if mode is None else mode == "exclude"
        group = (p.task_id, p.user_id, silent)
        if _real_edge(event, previous) or event.get("event_type") == "mouse_move":
            candidates.append((timestamp, i, group))
        previous = state
    cuts = sorted(cut for cut in cuts if cut <= stop)
    anchor = None
    # 切子段只切预测目标；只有新用户轮次、开录或恢复时才没有已排队的前缀。
    cold_start = True
    for s, event_index, group in candidates:
        cut_index = bisect_right(cuts, s)
        left = cuts[cut_index - 1] if cut_index else None
        right = cuts[cut_index]
        # A missing initial picture, or a lead strip that would cross a cut,
        # must not consume the first usable edge of the new segment.
        eligible = s > times[0] and (left is None or times[bisect_left(times, s)-1] >= left)
        if anchor is not None:
            old_start, old_index, old_left, old_right, old_eligible, old_group = anchor
            # A supervision change splits targets but does not start a task.
            if s == old_start:
                if group[-1] and not old_group[-1]:
                    anchor = (*anchor[:-1], group)
                continue
            horizon = width + PREDICTION_LEAD_MS * 1000 if cold_start else width
            if group == old_group and s < old_right and s < old_start + horizon and (old_eligible or not eligible):
                continue
            yield old_start, min(s, old_right), old_index, old_left, old_group[-1], cold_start
            cold_start = group[1] != old_group[1] or (cold_start and not old_eligible)
        anchor = s, event_index, left, right, eligible, group
    if anchor is not None:
        s, event_index, left, right, _, group = anchor
        yield s, right, event_index, left, group[-1], cold_start


def _windows(session, steps, events, segment_index, stop_us, window_ms, lead_ms, role_for_step,
             *, epoch, seed):
    if not steps:
        return
    action_space = session.get("training", {}).get("action_space", "absolute_pointer")
    if action_space != "absolute_pointer":
        raise ValueError("不支持的鼠标动作空间")
    times = tuple(recording_observation_available_timestamp_us(step) for step in steps)
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("录制观察可用时刻倒序")
    event_times = tuple(map(recording_input_event_timestamp_us, events))
    if stop_us is None:
        # Unsealed old footage: no subsequent run or input can extend it.
        stop_us = recording_observation_timestamp_us(steps[-1])
    elif event_times:
        # This slice contains only events committed to this physical span.
        # The same exclusive end drives candidate selection, labels and replay.
        stop_us = action_stop_exclusive_us(stop_us, event_times[-1])
    policies = tuple(_policy(session, step, role_for_step(step["step_index"])) for step in steps)
    # Split targets *before* choosing pictures. W is a label boundary, not
    # a maximum duration of the final hold, nor a function of the draw.
    previous = None
    floor_us = times[0]
    session_id = str(session.get("session", {}).get("session_id", ""))
    groups = _edge_rows(steps, events, event_times, policies, times, stop_us, window_ms * 1000,
                        CaptureSupervision(session))
    for start, end, index, cut, silent, cold_start in groups:
        event_id = events[index]["event_index"]
        key = f"edge-w{window_ms}-l{PREDICTION_LEAD_MS}-s{segment_index}-e{event_id}-t{start}"
        # 以首个新增操作决定所属段，不能用提前 320 ms 的图反推任务。
        # 前缀允许跨子段，归档只到 t，不重复记录上一组末尾的排队动作。
        pre_edge = bisect_left(times, start) - 1
        annotator = max(0, pre_edge)
        policy = policies[annotator]
        # Local coordinates survive the removal of a different recording page.
        anchor = f"{window_ms}:{policy.task_id}:{index}:{start-event_times[0]}"
        maximum = (0 if cold_start else lead_ms if epoch is None
                   else min(lead_ms, draw_lookback_ms(session_id, anchor, epoch, seed)))
        if cold_start:
            floor_us = start
        elif previous is not None:
            floor_us = max(floor_us, previous.observation_us)
        if cut is not None:
            floor_us = max(floor_us, cut)

        # Anchor the label on s before doing any random sampling. A draw
        # must never change the target's initial state or whether it trains.
        mid = bisect_left(event_times, start)
        hi = bisect_left(event_times, end, mid)
        target = events[mid:hi]
        initial_snapshot = steps[0]["input_state"] if pre_edge >= 0 else {}
        initial, final = (_persistent(events[pos-1]["input_state"] if pos else initial_snapshot)
                          for pos in (mid, hi))
        # Snap the requested upper bound to the *first real edge* in [s-L,s).
        # Its own pre-event photo may be a few ms earlier. Never invent a
        # leading Hold for a sparse interval, nor use an image from the future.
        t, i, lo, before = start, pre_edge, mid, initial
        queued, pending, offsets, merged_known, prefix = (), (), (), 0, None
        if maximum and pre_edge >= 0:
            lower = bisect_left(event_times, max(floor_us, start-maximum*1000), hi=index)
            for candidate in range(lower, index):
                edge = event_times[candidate]
                if edge >= start or events[candidate].get("event_type") == "mouse_move":
                    continue
                prior = events[candidate-1]["input_state"] if candidate else steps[0]["input_state"]
                if not _real_edge(events[candidate], prior):
                    continue
                picture_index = bisect_left(times, edge) - 1
                if picture_index < 0 or is_terminal(steps[picture_index]):
                    continue
                if cut is not None and recording_observation_timestamp_us(steps[picture_index]) < cut:
                    continue
                left = bisect_left(event_times, edge, hi=candidate)
                source = _persistent(events[left-1]["input_state"] if left else initial_snapshot)
                known = events[left:mid]
                changes, raw_offsets, merged = _changes(known, source, edge, action_space)
                if not changes or changes[0].offset_ms:
                    continue  # e.g. a drag wholly inside one coordinate bin
                try:
                    prefill = encode_window_actions(changes, window_ms=(start-edge+999)//1000,
                                                    initial_state=source, exact_offsets=True)
                except ValueError:
                    # Two keyboard edges in the same millisecond cannot be
                    # timed exactly as a prefill. Keep them in history instead;
                    # never drop either edge or invalidate a good new label.
                    break
                if prefill.groups[-1].state != WindowState.from_input(initial):
                    raise ValueError("已知动作前缀不能还原预测起始状态")
                t, i, lo, before = edge, picture_index, left, source
                queued, pending, offsets, merged_known, prefix = known, changes, raw_offsets, merged, prefill
                break
        picture, captured = None, None
        if i >= 0 and not is_terminal(steps[i]):
            picture = steps[i]["frame"]
            captured = recording_observation_timestamp_us(steps[i])
            if captured >= t:
                raise ValueError(f"{key} 预测截图不早于操作")
        if picture is None:
            reason = "缺少早于操作的真实画面，无法预热"
        elif cut is not None and (t < cut or captured < cut):
            reason = "提前量或截图跨越焦点边界"
        else:
            reason = _reason(policies[i:bisect_left(times, end)], before, events[lo:hi])
        changes, _, merged_new = _changes(target, initial, start, action_space) if i >= 0 else ((), (), 0)
        duration_ms = (end - start + 999) // 1000
        try:
            encoded = (encode_window_actions(changes, window_ms=duration_ms, initial_state=initial)
                       if i >= 0 else None)
        except ValueError as error:
            # Never drop a trajectory point to make a dense window trainable.
            reason = reason or f"动作无法完整编码：{error}"
            encoded = None
        boundary = (previous is None or bool(reason) or bool(previous.skip_reason) or previous.target_end_us != start
                    or cut is not None and previous.target_start_us < cut)
        history_reason = ""
        if boundary and not reason and previous is not None:
            if previous.skip_reason:
                history_reason = "前组不可用：" + previous.skip_reason
            elif cut is not None and previous.target_start_us < cut:
                history_reason = "前台焦点变化"
            else:
                history_reason = "动作时间不连续"
        # Only *targets* decide supervision. Silence in the known prefix
        # must not suppress the first normal decision after resuming.
        context_only = not reason and silent
        row = WindowSample(
            window_id=key, source_step=steps[max(0, i)]["step_index"], annotation_step=steps[annotator]["step_index"],
            recording_segment_index=segment_index, window_ms=window_ms, lead_ms=maximum, cold_start=cold_start,
            image_path=picture["path"] if picture else "", image_width=picture["width"] if picture else 0,
            image_height=picture["height"] if picture else 0, observation_us=t, image_timestamp_us=captured,
            image_age_us=t-captured if captured is not None else None, target_start_us=start, target_end_us=end,
            action_space=action_space, source_state=before, initial_state=initial, final_state=final,
            queued_events=queued, target_events=target, queued_changes=pending, target_changes=changes,
            queued_text=render_queued_events(pending, offsets_us=offsets), initial_state_text=render_initial_state(initial),
            prefix_ids=prefix.token_ids[:-1] if prefix else (), prefix_text=prefix.text if prefix else "",
            target_text=encoded.text if encoded else "", target_ids=encoded.token_ids if encoded else (),
            coordinate_mask=encoded.coordinate_mask if encoded else (), task_id=policy.task_id, task_text=policy.task_text,
            history_break=boundary, loss_enabled=not reason and not context_only,
            context_only=context_only, skip_reason=reason, history_reason=history_reason,
            merged_pointer_points=merged_known + merged_new)
        previous = row
        yield row


def build_window_samples(session: Row, root: str | Path, *, window_ms: int = DEFAULT_PREDICTION_WINDOW_MS,
                         lead_ms: int = PREDICTION_LEAD_MS, steps: Sequence[Row] | None = None,
                         events: Sequence[Row] | None = None,
                         apply_annotations: bool = True, progress=None, epoch: int | None = None,
                         seed: int = LOOKBACK_SEED) -> tuple[WindowSample, ...]:
    """Project edge-driven groups, including explicitly disabled review rows.

    Capture spans and user turns start with an empty queue and merge W+320 ms of new
    actions from the first edge. Later groups prefill [t,s) and merge W.
    epoch=None uses the maximum eligible look-back (e.g. for inspection);
    the production training plan and the review page use zero-based epochs.
    Never fabricate observations or pad the final hold.
    """
    validate_prediction_window(window_ms)
    if epoch is not None and (type(epoch) is not int or epoch < 0 or type(seed) is not int):
        raise ValueError("回看轮次或随机种子无效")
    if type(lead_ms) is not int or not 0 <= lead_ms <= PREDICTION_LEAD_MS:
        raise ValueError("预测提前量必须是非负整数毫秒")
    root = Path(root)
    steps = tuple(iter_recording_steps(root, recording_session=session) if steps is None else steps)
    validate_task_coverage(session["task_segments"], len(steps))
    roles = session_task_roles(session)
    tasks = session["task_segments"]
    starts = tuple(task["start_step"] for task in tasks)

    def role_for_step(index):
        task = tasks[bisect_right(starts, index) - 1]
        return roles[task["task_id"]]

    if events is None:
        events = tuple(iter_recording_input_events(root, recording_session=session))
    events = tuple(events)
    event_times = tuple(map(recording_input_event_timestamp_us, events))
    if any(a > b for a, b in zip(event_times, event_times[1:])):
        raise ValueError("录制输入事件时间倒序")
    rows = []
    # 已封口的接续段没有生成操作组时，原样传递历史或待生效的重置。
    # 不回扫空段的输入推断断点；下一段的按住状态由它自己的首图提供。
    break_reason = "会话开始"
    for index, span in enumerate(recording_spans(session, steps, event_times)):
        # Recording spans remain physical fences for images, input, timing
        # and labels. The explicit link applies only to completed history.
        if span.end_us is None:
            break_reason = "本段缺少录制结束记录"
        elif span.history_break:
            break_reason = "录制段指定重置" if rows else "会话开始"
        first = True
        for row in _windows(session, steps[span.start_step:span.end_step],
                            events[span.start_event:span.end_event], index, span.end_us,
                            window_ms, lead_ms, role_for_step, epoch=epoch, seed=seed):
            if first and row.keep_in_context:
                if break_reason is None:
                    row = replace(row, history_break=False, continued_history=True)
                else:
                    row = replace(row, history_reason=break_reason)
            if not row.history_break:
                try:
                    executed = executed_between_observations(rows[-1], row)
                except ValueError as exc:
                    # Do not discard a valid target or fabricate a sub-ms
                    # trajectory if its preceding history is unrepresentable.
                    row = replace(row, history_break=True, continued_history=False,
                                  history_reason=f"前组历史无法接续：{exc}")
                else:
                    rows[-1] = replace(rows[-1], executed_history_ids=executed)
            rows.append(row)
            if progress and len(rows) % 32 == 0:
                progress(row.target_events[-1]["event_index"]+1 if row.target_events else span.start_event,
                         len(events), len(rows))
            first = False
            break_reason = None if row.keep_in_context else "前组不可用：" + row.skip_reason
        if span.end_us is None:
            break_reason = "前段缺少录制结束记录"
    return project_window_annotations(rows, session) if apply_annotations else tuple(rows)
