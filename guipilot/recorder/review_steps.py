"""审核时间轴读取、逐帧输入编辑和关键帧索引。"""

from __future__ import annotations

import copy
import contextlib
import json
import os
import threading
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from guipilot.capture import (
    PENDING_STEP_EDITS_RECOVERY_NAME,
    RecordingDirectoryLockedError,
    iter_recording_steps,
    iter_recording_input_events,
    load_recording_session,
    recording_output_lock,
    validate_recording_step_payload,
)
from guipilot.recording_segments import recording_input_event_timestamp_us, recording_spans
from guipilot.capture.session_recording import validate_task_coverage

from .constants import MOUSE_BUTTON_ORDER
from .recording_quality import AlignmentReview
from .history_pages import HistoryPage, step_bounds


@dataclass(frozen=True, slots=True)
class DesktopReviewState:
    # session_dir 是当前审核状态对应的录制根目录。
    session_dir: Path

    # session 是载入时已经通过 schema 校验的 session.json 快照。
    session: dict[str, Any]

    # steps 是与 steps_file_version 同一目录锁事务内读取的完整时间轴快照。
    steps: tuple[dict[str, Any], ...]

    # Input/observed-state events are independent from observation frames.
    input_events: tuple[dict[str, Any], ...]

    # stats 是基于 steps 一次聚合的轻量时间轴摘要。
    stats: dict[str, Any]

    # steps_file_version 绑定载入时 steps.jsonl 的 size/mtime，保存旧编辑时用于拒绝覆盖新版本。
    steps_file_version: tuple[int, int]
    history_markers: tuple[tuple[int, bool], ...] = ()
    decision_projection: Any | None = None
    read_only: bool = False
    source_versions: dict[str, list[int]] | None = None
    alignment: AlignmentReview | None = None
    window_review: Any | None = None
    history_page: HistoryPage | None = None
    navigation_steps: tuple[int, ...] = field(init=False, default=())
    decision_by_source: dict[int, Any] = field(init=False, default_factory=dict, repr=False, compare=False)
    screenshot_by_source: dict[int, Any] = field(init=False, default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if self.decision_projection is not None:
            screens = self.decision_projection.screenshots
            indices = tuple(screen.source_step for screen in screens)
            if tuple(sorted(set(indices))) != indices or any(not 0 <= index < len(self.steps) for index in indices):
                raise ValueError("Decision review picture indices do not match the original timeline")
            if self.history_page:
                start, end = step_bounds(self)
                indices = indices[bisect_left(indices, start):bisect_left(indices, end)]
            object.__setattr__(self, "navigation_steps", indices)
            object.__setattr__(self, "decision_by_source", {item.source_step: item for item in self.decision_projection.decisions})
            object.__setattr__(self, "screenshot_by_source", {item.source_step: item for item in screens})


def review_source_is_locked(session_dir: str | Path) -> bool:
    """Probe the existing OS lock read-only; never touch/create its payload."""
    path = Path(session_dir) / "recording.lock"
    try:
        with path.open("rb", buffering=0) as handle:
            if os.fstat(handle.fileno()).st_size == 0:
                return False
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBRLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                return True
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def review_frame_indices(state: DesktopReviewState) -> tuple[int, ...]:
    return state.navigation_steps if state.decision_projection is not None else tuple(range(*step_bounds(state)))


def review_nearest_step(state: DesktopReviewState, index: int) -> int:
    indices = review_frame_indices(state)
    if not indices:
        return step_bounds(state)[0]
    position = bisect_left(indices, int(index))
    if position == 0:
        return indices[0]
    if position == len(indices):
        return indices[-1]
    before, after = indices[position - 1], indices[position]
    return before if index - before <= after - index else after


def review_adjacent_step(state: DesktopReviewState, index: int, direction: int) -> int | None:
    indices = review_frame_indices(state)
    position = bisect_left(indices, index)
    if direction > 0 and position < len(indices) and indices[position] == index:
        position += 1
    elif direction < 0:
        position -= 1
    return indices[position] if 0 <= position < len(indices) else None


def review_annotation_step(state: DesktopReviewState, index: int) -> int:
    decision = state.decision_by_source.get(index)
    return int(decision.annotation_step) if decision is not None else index


def review_step_is_read_only(state: DesktopReviewState, index: int) -> bool:
    screen = state.screenshot_by_source.get(index)
    return state.read_only or (screen is not None and screen.role in ("final_result", "observation"))


def review_action_preview(state: DesktopReviewState, index: int) -> tuple[str, ...]:
    decision = state.decision_by_source.get(index)
    if decision is not None:
        return tuple(decision.human_action_text.splitlines())
    screen = state.screenshot_by_source.get(index)
    if screen is not None and screen.role == "final_result":
        return ("结果画面：本图没有待执行动作",)
    if screen is not None and screen.role == "observation":
        return ("观察画面：本图没有待执行动作",)
    if screen is not None:
        return ("任务／意图边界：非动作画面",)
    return ()


def review_visual_state(state: DesktopReviewState, index: int) -> dict[str, Any]:
    if state.decision_projection is None:
        return target_input_state_for_step(state.steps, index)
    result = copy.deepcopy(state.steps[index]["input_state"])
    decision = state.decision_by_source.get(index)
    if decision is not None and decision.action_segments:
        first = decision.action_segments[0]
        names = {"上方向键": "UP", "下方向键": "DOWN", "左方向键": "LEFT", "右方向键": "RIGHT"}
        result["keys_down"] = ["KEY_" + names.get(name, name.upper()) for name in first.target_keys]
        result["mouse_buttons_down"] = ["MOUSE_" + name.upper() for name in first.mouse_buttons]
    return result


class ReviewSessionLoadCancelled(RuntimeError):
    """审核目录被更新请求替代；后台读取应尽快退出且不向界面报告错误。"""


def load_desktop_review_state(
    session_dir: str | Path,
    *,
    cancel_event: threading.Event | None = None,
    allow_locked_read: bool = False,
    progress=None,
) -> DesktopReviewState:
    """读取一致快照；只读浏览使用版本校验，与训练并行而不抢目录锁。"""

    # ------------------------------- 校验会话目录 -------------------------------

    # 审核快照必须在同一把目录锁内读取数据和文件版本，否则版本可能对应读取结束后追加的新时间轴。
    root = Path(session_dir)

    # 不存在或不是目录时直接拒绝。
    if not root.is_dir():
        raise FileNotFoundError(f"录制会话目录不存在：{root}")

    # ------------------------------- 锁定并读取会话快照 -------------------------------

    from guipilot.decision_review import decision_review_source_versions
    before = decision_review_source_versions(root) if allow_locked_read else None
    try:
        with (contextlib.nullcontext() if allow_locked_read else
              recording_output_lock(root, kind="guipilot-session-review-loader")):
            # 离线编辑走锁事务；只读浏览在前后版本相同后才发布快照。
            session = load_recording_session(root)

            # 逐行检查 cancellation，快速切换大 session 时旧 worker 不会继续占用磁盘和大量内存。
            loaded_steps: list[dict[str, Any]] = []
            spans = session["session"]["recorder"].get("recording_segments", ())
            step_count = spans[-1]["end_step"] if spans else 0
            event_count = spans[-1]["end_event"] if spans else 0
            if progress:
                progress(1, "正在读取截图索引")

            # iter_recording_steps 同时执行每行 schema 校验。
            for step in iter_recording_steps(root, recording_session=session):
                # 新目录请求到达后尽快中断旧扫描。
                if cancel_event is not None and cancel_event.is_set():
                    raise ReviewSessionLoadCancelled(f"审核会话载入已取消：{root}")

                # 当前合法 step 追加到会话内存快照。
                loaded_steps.append(step)
                if progress and len(loaded_steps) % 256 == 0:
                    count = len(loaded_steps)
                    fraction = min(count/step_count, .99) if step_count else 0
                    progress(1 + 14*fraction, f"已核对 {count:,} 张原图")

            # 最后一行读取后再检查一次，避免取消请求恰好落在生成器结束与版本 stat 之间。
            if cancel_event is not None and cancel_event.is_set():
                raise ReviewSessionLoadCancelled(f"审核会话载入已取消：{root}")

            # 冻结步骤列表，审核页不会原地增删时间轴。
            steps = tuple(loaded_steps)

            loaded_events: list[dict[str, Any]] = []
            if progress:
                progress(15, f"{len(steps):,} 张原图 · 正在读取键鼠事件")
            for event in iter_recording_input_events(root, recording_session=session):
                if cancel_event is not None and cancel_event.is_set():
                    raise ReviewSessionLoadCancelled(f"审核会话载入已取消：{root}")
                loaded_events.append(event)
                if progress and len(loaded_events) % 512 == 0:
                    count = len(loaded_events)
                    fraction = min(count/event_count, .99) if event_count else 0
                    progress(15 + 20*fraction, f"已读取 {count:,} 条输入")
            input_events = tuple(loaded_events)

            # 文件版本与上面读取结果处于同一目录锁事务。
            steps_file_version = recording_steps_file_version(root)
    except RecordingDirectoryLockedError as exc:
        # 活动录制目录不能同时进入审核编辑。
        raise RuntimeError(f"录制目录正由录制或训练任务使用，请先停止占用任务再载入：{root}") from exc
    if allow_locked_read and decision_review_source_versions(root) != before:
        raise RuntimeError("素材在只读载入期间发生变化，请重新载入")

    # ------------------------------- 构造审核状态 -------------------------------

    validate_task_coverage(session["task_segments"], len(steps))
    spans = recording_spans(session, steps, tuple(map(recording_input_event_timestamp_us, input_events)))
    # Physical starts are visible even if the run has no supervised decisions.
    markers = tuple((s.start_step, s.history_break) for s in spans if s.end_step > s.start_step)
    return DesktopReviewState(
        # session_dir 是当前状态绑定的会话根目录。
        session_dir=root,
        # session 保存 session.json 中的会话级元数据。
        session=session,
        # steps 是完成协议校验后的不可变时间轴。
        steps=steps,
        input_events=input_events,
        # stats 保存帧数、时长和间隔等审核摘要。
        stats={**_stats(steps), "raw_event_count": len(input_events)},
        # steps_file_version 用于拒绝异步编辑覆盖已变化文件。
        steps_file_version=steps_file_version,
        history_markers=markers,
        read_only=review_source_is_locked(root) if allow_locked_read else False,
        source_versions=before,
    )


def derived_events_for_step(
    steps: Sequence[Mapping[str, Any]],
    index: int,
    *,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, ...]:
    """按审核页默认相对鼠标动作空间生成当前步骤摘要。"""

    # ------------------------------- 委托动作预览 -------------------------------

    # 审核页的“派生事件”默认采用相对鼠标语义，便于直接查看 current->target 位移。
    return action_preview_for_step(
        steps,
        index,
        action_space="relative_mouse",
        input_events=input_events,
    )


def action_preview_for_step(
    steps: Sequence[Mapping[str, Any]],
    index: int,
    *,
    action_space: str,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, ...]:
    """把 current 到下一 snapshot 的训练动作转换为人工可读事件。"""

    # ------------------------------- 校验 Transition 边界 -------------------------------

    # 最后一帧没有下一状态，无法形成 current->target action。
    if index < 0 or index + 1 >= len(steps):
        return ()

    return raw_event_action_preview_for_step(
        steps, input_events, index, action_space=action_space,
    )


def raw_event_action_preview_for_step(
    steps: Sequence[Mapping[str, Any]],
    input_events: Sequence[Mapping[str, Any]],
    index: int,
    *,
    action_space: str,
) -> tuple[str, ...]:
    """Render every recorded edge in one observation interval."""

    interval_events = input_events_for_step_interval(steps, input_events, index)
    if not interval_events:
        return ("记录事件：0 个（无输入观察）",)

    source_timestamp_us = observation_timestamp_us(steps[index])
    anchored_event_indices = event_primary_frame_indices(steps)
    previous_state = steps[index]["input_state"]
    output: list[str] = [f"记录事件：{len(interval_events)} 个"]
    for event in interval_events:
        event_state = event["input_state"]
        delta_ms = max(
            0.0,
            (input_event_timestamp_us(event) - source_timestamp_us) / 1_000.0,
        )
        event_lines: list[str] = []
        _append_human_input_diff(
            previous_state.get("keys_down", ()),
            event_state.get("keys_down", ()),
            "key",
            event_lines,
        )
        _append_human_input_diff(
            previous_state.get("mouse_buttons_down", ()),
            event_state.get("mouse_buttons_down", ()),
            "mouse",
            event_lines,
        )

        previous_cursor = previous_state["cursor"]
        event_cursor = event_state["cursor"]
        cursor_changed = (
            int(previous_cursor["x"]) != int(event_cursor["x"])
            or int(previous_cursor["y"]) != int(event_cursor["y"])
        )
        if cursor_changed or event_state.get("mouse_buttons_down", ()):
            if action_space == "absolute_pointer":
                event_lines.append(
                    f"绝对鼠标 x={int(event_cursor['x'])} y={int(event_cursor['y'])}"
                )
            elif action_space == "relative_mouse":
                event_lines.append(
                    "相对鼠标 "
                    f"dx={int(event_cursor['x']) - int(previous_cursor['x'])} "
                    f"dy={int(event_cursor['y']) - int(previous_cursor['y'])}"
                )
            else:
                raise ValueError(f"unsupported action space: {action_space}")

        wheel = event_state.get("wheel_delta", {"dx": 0, "dy": 0})
        if int(wheel.get("dx", 0)) or int(wheel.get("dy", 0)):
            event_lines.append(
                f"滚轮 x={int(wheel.get('dx', 0))} y={int(wheel.get('dy', 0))}"
            )
        if not event_lines:
            event_lines.append(str(event.get("event_type", "input_event")))

        event_index = int(event["event_index"])
        missing_suffix = (
            "（无独立画面）"
            if event_index not in anchored_event_indices
            else ""
        )
        for line in event_lines:
            output.append(
                f"+{delta_ms:.1f} ms · #{event_index} · {line}{missing_suffix}"
            )
        previous_state = event_state
    return tuple(output)


def observation_timestamp_us(step: Mapping[str, Any]) -> int:
    observation = step.get("input_observation")
    if isinstance(observation, Mapping):
        value = observation.get("observation_timestamp_us")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return int(step["timestamp_ms"]) * 1_000


def input_event_timestamp_us(event: Mapping[str, Any]) -> int:
    value = event.get("timestamp_us")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return int(value)
    return int(event["timestamp_ms"]) * 1_000


def input_events_for_step_interval(
    steps: Sequence[Mapping[str, Any]],
    input_events: Sequence[Mapping[str, Any]],
    index: int,
) -> tuple[Mapping[str, Any], ...]:
    if index < 0 or index + 1 >= len(steps):
        return ()
    start_us = observation_timestamp_us(steps[index])
    end_us = observation_timestamp_us(steps[index + 1])
    return tuple(
        event
        for event in input_events
        if start_us < input_event_timestamp_us(event) <= end_us
    )


def iter_observation_event_intervals(
    steps: Sequence[Mapping[str, Any]],
    input_events: Sequence[Mapping[str, Any]],
):
    """Partition sorted events once; full-session review must not scan N×E."""
    event_times = tuple(input_event_timestamp_us(event) for event in input_events)
    position = 0
    for step_position, (current, target) in enumerate(zip(steps, steps[1:])):
        start_us = observation_timestamp_us(current)
        end_us = observation_timestamp_us(target)
        while position < len(event_times) and event_times[position] <= start_us:
            position += 1
        end_position = position
        while end_position < len(event_times) and event_times[end_position] <= end_us:
            end_position += 1
        yield step_position, input_events[position:end_position]
        position = end_position


def event_primary_frame_indices(
    steps: Sequence[Mapping[str, Any]],
) -> frozenset[int]:
    indices: set[int] = set()
    for step in steps:
        observation = step.get("input_observation")
        if not isinstance(observation, Mapping):
            continue
        if observation.get("frame_role") != "event_primary":
            continue
        event_index = observation.get("event_index")
        if isinstance(event_index, int) and not isinstance(event_index, bool):
            indices.add(int(event_index))
    return frozenset(indices)


def target_input_state_for_step(
    steps: Sequence[Mapping[str, Any]], index: int
) -> Mapping[str, Any]:
    """返回当前步骤动作所指向的下一 snapshot 输入状态。"""

    # ------------------------------- 校验当前步骤 -------------------------------

    # index 必须指向已载入时间轴中的真实 observation。
    if index < 0 or index >= len(steps):
        raise IndexError("step index out of range")

    # ------------------------------- 读取目标状态 -------------------------------

    # 普通帧的检查器展示下一 snapshot，因为它正是当前帧监督 action 的目标保持态。
    if index + 1 < len(steps):
        return steps[index + 1]["input_state"]

    # ------------------------------- 处理最终帧 -------------------------------

    # 最后一帧没有可监督 transition；只读检查器仍展示它自身的真实最终状态。
    return steps[index]["input_state"]


def target_step_index_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> int:
    """返回当前步骤动作目标实际存储的下一 snapshot 下标。"""

    # ------------------------------- 校验当前步骤 -------------------------------

    # 编辑入口必须先确认 current observation 存在。
    if index < 0 or index >= len(steps):
        raise IndexError("step index out of range")

    # ------------------------------- 拒绝最终帧编辑 -------------------------------

    if index + 1 >= len(steps):
        # 最后一帧没有 current->target transition，不能把自身 input_state 冒充目标状态进行编辑。
        raise IndexError("last step has no target input state")

    # ------------------------------- 返回目标下标 -------------------------------

    # current step 的 action 目标固定存储在下一条 snapshot。
    return index + 1


def set_target_cursor_for_step(
    steps: Sequence[dict[str, Any]],
    index: int,
    *,
    cursor_x: int,
    cursor_y: int,
) -> int:
    """修改当前动作目标 snapshot 的绝对鼠标坐标，并返回实际变更下标。"""

    # ------------------------------- 定位目标 Snapshot -------------------------------

    # target_index 指向真正被修改的下一帧，当前 observation 原始状态保持不变。
    target_index = target_step_index_for_step(steps, index)

    # ------------------------------- 复制 Cursor 子对象 -------------------------------

    # Step 已在加载时完成协议校验；编辑器直接读取必需的 input_state/cursor。
    input_state = steps[target_index]["input_state"]
    cursor = dict(input_state["cursor"])

    # ------------------------------- 解析参考坐标空间 -------------------------------

    # reference_width/reference_height 是当前 Cursor 协议中的必需正整数。
    reference_width = int(cursor["reference_width"])
    reference_height = int(cursor["reference_height"])

    # ------------------------------- 写入裁剪后的坐标 -------------------------------

    # 人工拖动发生在当前帧图像内部，因此编辑值裁剪到合法绝对坐标范围。
    cursor["x"] = max(0, min(int(round(cursor_x)), reference_width))
    cursor["y"] = max(0, min(int(round(cursor_y)), reference_height))

    # 把新 cursor 对象写回目标 input_state。
    input_state["cursor"] = cursor

    # ------------------------------- 返回变更下标 -------------------------------

    # 返回变更下标，异步 JSONL patch 只需复制这一条 step。
    return target_index


def toggle_target_input_down(
    steps: Sequence[dict[str, Any]],
    index: int,
    *,
    field: str,
    value: str,
) -> tuple[int, bool]:
    """切换当前动作目标 snapshot 的一个键盘键或鼠标按钮保持态。"""

    # ------------------------------- 校验编辑字段 -------------------------------

    # 只允许编辑训练协议中的两个保持态集合。
    if field not in {"keys_down", "mouse_buttons_down"}:
        raise ValueError(f"unsupported input down field: {field}")

    # ------------------------------- 校验输入名称 -------------------------------

    # 空名称无法映射到键盘或鼠标 token。
    if not value:
        raise ValueError("input down value must not be empty")

    # ------------------------------- 定位目标 Snapshot -------------------------------

    # 与坐标编辑相同，保持态变更写入下一 snapshot，而不是当前 observation。
    target_index = target_step_index_for_step(steps, index)
    input_state = steps[target_index]["input_state"]

    # ------------------------------- 切换集合成员 -------------------------------

    # set 去重并完成 toggle；enabled 表示操作后的最终状态。
    current = {str(item) for item in input_state[field]}

    # 已存在值表示本次操作释放该输入。
    if value in current:
        current.remove(value)
        enabled = False

    # 不存在值表示本次操作按下该输入。
    else:
        current.add(value)
        enabled = True

    # ------------------------------- 稳定排序并写回 -------------------------------

    # 鼠标按钮按固定协议顺序写回，键盘使用稳定字典序，减少 JSONL 无意义 diff。
    if field == "mouse_buttons_down":
        input_state[field] = sorted(
            current, key=lambda item: MOUSE_BUTTON_ORDER.get(item, 999)
        )
    else:
        input_state[field] = sorted(current)

    # ------------------------------- 返回编辑结果 -------------------------------

    # 调用方使用 target_index 提交单行 patch，并用 enabled 更新状态提示。
    return target_index, enabled


def patch_recording_steps(
    session_dir: str | Path,
    replacements: Mapping[int, Mapping[str, Any]],
    *,
    expected_file_version: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """流式替换少量 step，不在内存中复制完整录制时间轴。"""

    # ------------------------------- 处理空修改批次 -------------------------------

    # 空 replacement 不需要触发一次完整 JSONL 文件事务。
    if not replacements:
        return None

    # ------------------------------- 冻结后台写入快照 -------------------------------

    # normalized_replacements 冻结整数下标和 dict 快照，后台写入不再读取 UI 可变状态。
    normalized_replacements = {
        int(step_index): copy.deepcopy(dict(payload))
        for step_index, payload in replacements.items()
    }

    # ------------------------------- 校验替换下标 -------------------------------

    # step 下标不能为负，且 replacement 自身的 step_index 必须与目标行一致。
    for step_index, payload in normalized_replacements.items():
        # 负下标不能对应录制时间轴中的真实步骤。
        if step_index < 0:
            raise ValueError("replacement step index cannot be negative")

        # 映射 key 与 payload 内协议字段必须指向同一行。
        if int(payload.get("step_index", -1)) != step_index:
            raise ValueError(
                f"replacement step_index mismatch: key={step_index} payload={payload.get('step_index')}"
            )

    # ------------------------------- 独占并提交完整 JSONL 事务 -------------------------------

    # 系统文件锁一直持有到原子 replace 完成，录制进程不能在长文件复制期间插入新 step。
    root = Path(session_dir)

    # 获取目录锁失败时转换为面向审核界面的明确错误。
    try:
        with recording_output_lock(root, kind="guipilot-session-step-editor"):
            # expected_file_version 来自审核快照；比较必须位于目录锁内，避免检查与 replace 之间出现竞态。
            if expected_file_version is not None:
                # current_file_version 是持锁后重新读取的正式 JSONL 版本。
                current_file_version = recording_steps_file_version(root)

                # expected version 规范化为普通整数，避免 numpy 等整数子类影响比较和序列化。
                normalized_expected_version = (
                    int(expected_file_version[0]),
                    int(expected_file_version[1]),
                )

                # 版本变化表示审核窗口中的 step 快照已经过期。
                if current_file_version != normalized_expected_version:
                    raise RuntimeError(
                        f"录制时间轴已被其它窗口修改，请重新载入后再保存：{root}"
                    )

            # 返回 replace 后的新文件版本，异步队列后续批次必须从该版本继续提交。
            return patch_recording_steps_under_lock(root, normalized_replacements)
    except RecordingDirectoryLockedError as exc:
        raise RuntimeError(f"录制目录正在写入，停止录制后再修改：{root}") from exc


def patch_recording_steps_under_lock(
    root: Path,
    normalized_replacements: Mapping[int, Mapping[str, Any]],
) -> tuple[int, int]:
    """调用方持有 recording_output_lock 时流式替换 steps.jsonl。"""

    # ------------------------------- 流式重写 JSONL 事务 -------------------------------

    # steps_path 是当前会话正式时间轴。
    steps_path = root / "steps.jsonl"

    # temp_path 与正式文件同目录，确保最终 replace 保持原子性。
    temp_path = root / ".steps.jsonl.patch.tmp"

    # replaced_indices 用于在遍历结束后确认每个请求下标都真实存在。
    replaced_indices: set[int] = set()

    # expected_step_index/previous_timestamp_ms 在重写过程中校验最终输出时间轴，而不只检查 replacement 的下标。
    expected_step_index = 0

    # previous_timestamp_ms 在逐行 schema 校验间传递，保证时间戳单调且 dt 一致。
    previous_timestamp_ms: int | None = None
    load_recording_session(root)

    # 任一解析、校验或替换异常都会进入 finally 删除未发布的临时文件。
    try:
        # source/target 同时逐行处理，内存只保留当前行和少量 replacement。
        with (
            steps_path.open("r", encoding="utf-8") as source,
            temp_path.open("w", encoding="utf-8", newline="\n") as target,
        ):
            # line_number 仅用于生成可定位的损坏数据错误。
            for line_number, raw_line in enumerate(source, start=1):
                # 录制器不生成空行；保留人工加入的空行，避免无关格式变动。
                if not raw_line.strip():
                    target.write(raw_line)
                    continue

                # 解析原行以取得真实 step_index，不能假设物理行号等于 step 下标。
                try:
                    original_payload = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{steps_path}:{line_number}: corrupt JSONL step"
                    ) from exc

                if not isinstance(original_payload, Mapping):
                    raise ValueError(
                        f"{steps_path}:{line_number}: step must be a JSON object"
                    )

                # ------------------------------- 选择当前行输出 Payload -------------------------------

                # 原始 step_index 只用于查找 replacement；完整类型和连续性由统一 schema 校验器负责。
                raw_step_index = original_payload.get("step_index")

                # bool 是 int 子类但不是合法步骤下标，因此需要显式排除。
                step_index = (
                    int(raw_step_index)
                    if isinstance(raw_step_index, int)
                    and not isinstance(raw_step_index, bool)
                    else -1
                )

                # replacement 为 None 表示当前行保持原样。
                replacement = normalized_replacements.get(step_index)

                # output_payload 是当前行最终会进入正式文件的内容，替换行和原始行必须遵守完全相同的协议。
                output_payload = (
                    original_payload if replacement is None else replacement
                )

                # ------------------------------- 校验最终时间轴协议 -------------------------------

                # 校验当前输出行的 schema、连续下标、时间戳和帧文件引用。
                previous_timestamp_ms, _dt_ms = validate_recording_step_payload(
                    # output_payload 是原始行或本次待写替换行。
                    output_payload,
                    # output_dir 用于验证帧文件相对引用确实存在。
                    output_dir=root,
                    # expected_step_index 保证 JSONL 下标连续且无重复。
                    expected_step_index=expected_step_index,
                    # previous_timestamp_ms 保证会话时间戳单调递增。
                    previous_timestamp_ms=previous_timestamp_ms,
                    # source 进入异常文本，精确定位到文件和行号。
                    source=f"{steps_path}:{line_number}",
                )

                # 下一条非空 JSONL 记录必须使用后继 step_index。
                expected_step_index += 1

                # ------------------------------- 写入原始行或替换行 -------------------------------

                if replacement is None:
                    # 未修改行原样复制，避免重新序列化整个文件。
                    target.write(
                        raw_line if raw_line.endswith("\n") else raw_line + "\n"
                    )
                    continue

                # 修改行使用稳定 key 顺序重新编码，并记录已经命中的 replacement。
                target.write(
                    json.dumps(replacement, ensure_ascii=False, sort_keys=True) + "\n"
                )
                replaced_indices.add(step_index)

        # ------------------------------- 校验替换覆盖范围 -------------------------------

        # replacement 指向不存在 step 时拒绝 replace，原 steps.jsonl 保持不变。
        missing_indices = sorted(set(normalized_replacements) - replaced_indices)

        # 缺失下标通常表示审核快照与磁盘时间轴不属于同一版本。
        if missing_indices:
            raise IndexError(f"replacement steps do not exist: {missing_indices}")

        # ------------------------------- 发布新时间轴 -------------------------------

        # 同目录原子 replace，读取方不会观察到半写 JSONL。
        temp_path.replace(steps_path)

        # stat 仍在目录锁内执行，返回版本精确对应本次刚提交的正式文件。
        return recording_steps_file_version(root)
    finally:
        # 解析、写入或 replace 失败时清理临时文件。
        temp_path.unlink(missing_ok=True)


def prepend_failed_step_replacements(
    pending: OrderedDict[Path, dict[int, dict[str, Any]]],
    session_dir: Path,
    failed_replacements: Mapping[int, Mapping[str, Any]],
) -> OrderedDict[Path, dict[int, dict[str, Any]]]:
    """把失败批次放回队首，同时保留写盘期间到达的较新逐帧修改。"""

    # ------------------------------- 取得失败期间的新修改 -------------------------------

    # 先弹出同 session 的新修改，避免 OrderedDict.update 整体覆盖失败批次。
    newer_replacements = pending.pop(session_dir, {})

    # ------------------------------- 合并失败与较新修改 -------------------------------

    # failed 提供基础快照；相同步骤若又被编辑，以用户更晚产生的内容为准。
    merged_replacements = {
        int(step_index): dict(payload)
        for step_index, payload in failed_replacements.items()
    }

    # 较新修改覆盖同一步骤的失败快照。
    merged_replacements.update(newer_replacements)

    # ------------------------------- 重建队首重试队列 -------------------------------

    # 失败 session 回到队首，修复后重试时优先完成最早尚未持久化的会话。
    retry_queue: OrderedDict[Path, dict[int, dict[str, Any]]] = OrderedDict()

    # 当前失败会话固定放在第一项。
    retry_queue[session_dir] = merged_replacements

    # 其余会话保持原先等待顺序。
    retry_queue.update(pending)

    # 返回新的 OrderedDict，不原地重排调用方迭代中的对象。
    return retry_queue


def recording_steps_file_version(session_dir: str | Path) -> tuple[int, int]:
    """返回 steps.jsonl 的大小和纳秒修改时间，用于约束恢复文件应用对象。"""

    # ------------------------------- 读取文件状态 -------------------------------

    # size 捕获追加和截断，mtime_ns 捕获同尺寸原子替换。
    stat = (Path(session_dir) / "steps.jsonl").stat()

    # ------------------------------- 返回稳定版本元组 -------------------------------

    # 两个字段显式转换为普通整数，便于 JSON 持久化和跨线程比较。
    return int(stat.st_size), int(stat.st_mtime_ns)


def save_pending_step_edits_recovery(
    session_dir: str | Path,
    replacements: Mapping[int, Mapping[str, Any]],
    *,
    expected_file_version: tuple[int, int] | None = None,
) -> Path:
    """原子保存关闭阶段未能写入 steps.jsonl 的逐帧修改。"""

    # ------------------------------- 准备恢复文件路径 -------------------------------

    # recovery 与 session 放在同一目录，用户移动完整录制目录时不会丢失待恢复标注。
    root = Path(session_dir)

    # recovery_path 是正式恢复 sidecar。
    recovery_path = root / PENDING_STEP_EDITS_RECOVERY_NAME

    # temp_path 与正式文件同目录，后续 replace 保持原子性。
    temp_path = recovery_path.with_suffix(recovery_path.suffix + ".tmp")

    # ------------------------------- 冻结目标 JSONL 版本 -------------------------------

    # 正常关闭失败路径必须沿用编辑快照版本；默认读取当前版本只供无并发上下文的独立调用。
    size, mtime_ns = (
        recording_steps_file_version(root)
        if expected_file_version is None
        else (int(expected_file_version[0]), int(expected_file_version[1]))
    )

    # ------------------------------- 构造恢复 Payload -------------------------------

    # replacements 使用字符串 key 写 JSON；每个 payload 仍保留自己的 step_index 供恢复时交叉校验。
    payload = {
        # schema 标识文件用途。
        "schema": "guipilot.pending_step_edits",
        # version 控制未来格式演进。
        "version": 1,
        # steps_file_size 绑定恢复文件来源时间轴。
        "steps_file_size": size,
        # steps_file_mtime_ns 补充同尺寸原子替换检测。
        "steps_file_mtime_ns": mtime_ns,
        # replacements 保存尚未提交的逐行完整 step 快照。
        "replacements": {
            str(int(step_index)): dict(step_payload)
            for step_index, step_payload in replacements.items()
        },
    }

    # ------------------------------- 原子写入恢复文件 -------------------------------

    try:
        # 同目录临时文件完整落盘后再 replace，关闭中断也不会留下半份恢复数据。
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # 完整临时文件原子替换正式 sidecar。
        temp_path.replace(recovery_path)
    finally:
        # 写入或 replace 失败时删除临时文件。
        temp_path.unlink(missing_ok=True)

    # 返回正式恢复文件路径供关闭提示展示。
    return recovery_path


def restore_pending_step_edits(session_dir: str | Path) -> bool:
    """存在恢复 sidecar 时，在载入会话前验证文件版本并应用修改。"""

    # ------------------------------- 定位恢复 Sidecar -------------------------------

    # root 是当前会话目录。
    root = Path(session_dir)

    # recovery_path 使用录制协议固定文件名。
    recovery_path = root / PENDING_STEP_EDITS_RECOVERY_NAME

    # 不存在恢复文件表示没有待处理编辑。
    if not recovery_path.exists():
        return False

    # ------------------------------- 校验恢复文件外层协议 -------------------------------

    # 恢复文件必须是当前版本 object，未知版本不能猜测解释后覆盖录制数据。
    payload = json.loads(recovery_path.read_text(encoding="utf-8"))

    # 顶层必须是 JSON object。
    if not isinstance(payload, Mapping):
        raise ValueError(f"录制标注恢复文件不是 JSON 对象：{recovery_path}")

    # schema/version 必须精确匹配当前实现。
    if (
        payload.get("schema") != "guipilot.pending_step_edits"
        or int(payload.get("version", -1)) != 1
    ):
        raise ValueError(f"不支持的录制标注恢复文件：{recovery_path}")

    # ------------------------------- 读取目标文件版本 -------------------------------

    # 原 JSONL 在关闭后被其它进程修改时拒绝自动覆盖，保留 sidecar 供人工处理。
    expected_version = (
        int(payload.get("steps_file_size", -1)),
        int(payload.get("steps_file_mtime_ns", -1)),
    )

    # ------------------------------- 校验并冻结替换表 -------------------------------

    # replacements 必须是非空 JSON object。
    raw_replacements = payload.get("replacements")

    if not isinstance(raw_replacements, Mapping) or not raw_replacements:
        raise ValueError(f"录制标注恢复文件没有有效 replacements：{recovery_path}")

    # replacements 在获取锁前完成结构冻结；正式 step schema 仍由流式重写函数逐行校验。
    replacements = {
        int(step_index): dict(step_payload)
        for step_index, step_payload in raw_replacements.items()
        if isinstance(step_payload, Mapping)
    }

    # 任一非 object step payload 都使恢复文件无效。
    if len(replacements) != len(raw_replacements):
        raise ValueError(f"录制标注恢复文件包含非法 step payload：{recovery_path}")

    # ------------------------------- 在同一锁事务内校验版本并恢复 -------------------------------

    try:
        with recording_output_lock(root, kind="guipilot-session-step-recovery"):
            # 版本比较与 replace 之间不能释放锁，否则另一个编辑器可能插入一次提交。
            if recording_steps_file_version(root) != expected_version:
                raise RuntimeError(
                    "录制时间轴已在恢复文件生成后发生变化，不能自动应用旧标注："
                    f"{recovery_path}"
                )

            # 文件版本匹配时流式应用全部逐行替换。
            patch_recording_steps_under_lock(root, replacements)
    except RecordingDirectoryLockedError as exc:
        # 活动录制或其它编辑器持锁时不尝试恢复。
        raise RuntimeError(f"录制目录正在写入，停止录制后再恢复：{root}") from exc

    # ------------------------------- 删除已应用 Sidecar -------------------------------

    # JSONL 成功提交后才能删除 sidecar；失败时文件保留供下一次重试。
    recovery_path.unlink()

    # True 表示本次实际应用过恢复编辑。
    return True


def step_has_press_edge_target(
    steps: Sequence[Mapping[str, Any]],
    index: int,
    *,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """判断当前步骤到下一 snapshot 是否新增键盘键或鼠标按钮。"""

    # ------------------------------- 校验 Transition 边界 -------------------------------

    # 最后一帧或越界位置没有 target snapshot，不可能形成新的按下边缘。
    if index < 0 or index + 1 >= len(steps):
        return False

    current_state = steps[index]["input_state"]
    current_keys = set(current_state.get("keys_down", ()))
    current_buttons = set(current_state.get("mouse_buttons_down", ()))
    for event in input_events_for_step_interval(steps, input_events, index):
        event_state = event["input_state"]
        event_keys = set(event_state.get("keys_down", ()))
        event_buttons = set(event_state.get("mouse_buttons_down", ()))
        if (event_keys - current_keys) or (event_buttons - current_buttons):
            return True
        current_keys = event_keys
        current_buttons = event_buttons
    return False


def step_is_input_down_navigation_target(
    steps: Sequence[Mapping[str, Any]],
    index: int,
    *,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """判断一个步骤是否应出现在“上一/下一输入按下”导航索引中。"""

    # ------------------------------- 校验步骤下标 -------------------------------

    # 越界位置既不是 observation，也不能形成 press transition。
    if index < 0 or index >= len(steps):
        return False

    # ------------------------------- 处理首帧初始保持态 -------------------------------

    if index == 0:
        # Raw Input 注册前已经按住的输入会被播种到首帧；即使下一帧没有新 press，它仍是有效导航目标。
        initial_state = steps[0]["input_state"]

        # 首帧任一键盘或鼠标按钮保持态都应被导航选中。
        if initial_state.get("keys_down", ()) or initial_state.get(
            "mouse_buttons_down", ()
        ):
            return True

    # ------------------------------- 检查后续按下边缘 -------------------------------

    # 普通帧只有在它的下一 snapshot 新增键盘键或鼠标按钮时才是“按下帧”。
    return step_has_press_edge_target(
        steps,
        index,
        input_events=input_events,
    )


def input_down_step_indices(
    steps: Sequence[Mapping[str, Any]],
    *,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> tuple[int, ...]:
    """构造按时间排序的全部输入按下导航步骤下标。"""

    # ------------------------------- 扫描导航目标 -------------------------------

    selected: set[int] = set()
    if steps and (steps[0]["input_state"].get("keys_down")
                  or steps[0]["input_state"].get("mouse_buttons_down")):
        selected.add(0)
    for step_index, events in iter_observation_event_intervals(steps, input_events):
        current_state = steps[step_index]["input_state"]
        keys = set(current_state.get("keys_down", ()))
        buttons = set(current_state.get("mouse_buttons_down", ()))
        for event in events:
            state = event["input_state"]
            next_keys = set(state.get("keys_down", ()))
            next_buttons = set(state.get("mouse_buttons_down", ()))
            if (next_keys - keys) or (next_buttons - buttons):
                selected.add(step_index)
                break
            keys, buttons = next_keys, next_buttons
    return tuple(sorted(selected))


def gallery_cache_is_stale(source_path: Path, cache_path: Path) -> bool:
    """判断磁盘缩略图是否缺失或早于原始帧。"""

    # ------------------------------- 检查缓存存在性 -------------------------------

    # 缓存尚不存在时必须生成。
    if not cache_path.exists():
        return True

    # ------------------------------- 比较修改时间 -------------------------------

    try:
        # 源帧修改时间更新后，旧缩略图不能继续用于人工审核。
        return cache_path.stat().st_mtime < source_path.stat().st_mtime
    except OSError:
        # stat 失败交给缓存 worker 的单帧错误路径处理，本函数按需要重建返回。
        return True


def clear_image_reference_collections(
    *,
    player_preload_queue: list[int],
    player_photo_cache: OrderedDict[Any, Any],
    gallery_photos: list[Any],
    gallery_photo_cache: OrderedDict[Any, Any],
) -> None:
    """清空播放器和画廊持有的图片引用，主动降低 Tcl/Pillow 内存。"""

    # ------------------------------- 清空播放器引用 -------------------------------

    # 邻帧索引清空后，调用方不会继续为本轮预载创建高分辨率 PhotoImage。
    player_preload_queue.clear()

    # 播放器 LRU 持有已经解码的 Tcl 图片；全部释放可快速降低长帧序列的常驻内存。
    player_photo_cache.clear()

    # ------------------------------- 清空画廊引用 -------------------------------

    # gallery_photos 是当前画布可见图片强引用，gallery_photo_cache 是跨滚动复用的 LRU。
    gallery_photos.clear()
    gallery_photo_cache.clear()


def gallery_keyframe_index_for_step(
    keyframes: Sequence[int], step_index: int
) -> int | None:
    """返回离指定步骤最近的画廊关键帧位置。"""

    # ------------------------------- 处理空关键帧序列 -------------------------------

    # 空画廊没有可同步的卡片。
    if not keyframes:
        return None

    # ------------------------------- 二分定位相邻关键帧 -------------------------------

    # bisect_left 在已排序关键帧中定位目标右侧第一个候选。
    target = int(step_index)
    position = bisect_left(keyframes, target)

    # ------------------------------- 处理两端边界 -------------------------------

    # 目标落在两端之外时固定选择首/尾卡片。
    if position <= 0:
        return 0

    if position >= len(keyframes):
        return len(keyframes) - 1

    # ------------------------------- 比较左右候选距离 -------------------------------

    # previous_index 是左侧关键帧在 keyframes 中的位置。
    previous_index = position - 1

    # previous_step 是左侧关键帧的真实步骤下标。
    previous_step = int(keyframes[previous_index])

    # next_step 是右侧关键帧的真实步骤下标。
    next_step = int(keyframes[position])

    # 中间位置选时间轴下标距离更近者；相等时稳定偏向较早关键帧。
    if abs(target - previous_step) <= abs(next_step - target):
        return previous_index
    return position


def gallery_keyframe_indices(
    steps: Sequence[Mapping[str, Any]],
    session: Mapping[str, Any],
    *,
    interval_ms: int,
    input_events: Sequence[Mapping[str, Any]] = (),
) -> list[int]:
    """选择画廊需要展示的周期帧和真实语义/输入关键帧。"""

    # ------------------------------- 校验抽样参数 -------------------------------

    # interval_ms 控制普通缓冲帧的周期抽样，必须至少覆盖 1 毫秒。
    if interval_ms <= 0:
        raise ValueError("gallery keyframe interval_ms must be positive")

    # ------------------------------- 处理空时间轴 -------------------------------

    # 空时间轴没有可展示帧。
    if not steps:
        return []

    # ------------------------------- 初始化强制保留帧 -------------------------------

    # selected 使用集合合并周期帧、任务边界、意图帧和输入边缘，避免同一帧重复出现。
    selected: set[int] = {0, len(steps) - 1}

    # ------------------------------- 周期抽样普通帧 -------------------------------

    # 第一帧已经强制保留；后续阈值从第一帧时间戳向后推进。
    next_periodic_timestamp = int(steps[0]["timestamp_ms"]) + int(interval_ms)

    # 从第二帧开始扫描，首帧已经存在于 selected。
    for step_position, step in enumerate(steps[1:], start=1):
        # timestamp_ms 是录制时间轴上的单调毫秒坐标。
        timestamp_ms = int(step["timestamp_ms"])

        # 达到周期阈值时保留当前帧，并从当前实际时间重新计算下一阈值。
        if timestamp_ms >= next_periodic_timestamp:
            selected.add(step_position)
            next_periodic_timestamp = timestamp_ms + int(interval_ms)

    # ------------------------------- 强制保留任务边界 -------------------------------

    # task_segments 使用左闭右开步骤区间描述每项用户任务。
    task_segments = session.get("task_segments", ())

    # 字符串同样属于 Sequence，但不能按任务列表解释。
    if isinstance(task_segments, Sequence) and not isinstance(
        task_segments, (str, bytes)
    ):
        # 每个合法任务段最多贡献首尾两个关键帧。
        for segment in task_segments:
            # 已验证 session 中 task segment 必须是 object；这里保持纯函数对测试输入的容错。
            if not isinstance(segment, Mapping):
                continue

            # start_step 对应新任务 user message 生效的第一帧。
            start_step = segment.get("start_step")
            if (
                isinstance(start_step, int)
                and not isinstance(start_step, bool)
                and 0 <= start_step < len(steps)
            ):
                selected.add(int(start_step))

            # end_step 使用左闭右开语义，因此任务最后一帧是 end_step - 1。
            end_step = segment.get("end_step")
            if (
                isinstance(end_step, int)
                and not isinstance(end_step, bool)
                and 0 < end_step <= len(steps)
            ):
                selected.add(int(end_step) - 1)

    # ------------------------------- 强制保留人工意图帧 -------------------------------

    # frame_intent_overrides 以步骤下标字符串为 key 保存单帧人工意图。
    intent_overrides = session.get("frame_intent_overrides", {})

    # 非 Mapping 旧数据没有可解释的逐帧意图。
    if isinstance(intent_overrides, Mapping):
        # 逐项筛选真正携带非空文本的意图帧。
        for raw_step_index, override in intent_overrides.items():
            # 只有非空 text intention 才是语义关键帧；显式空意图不提升画廊优先级。
            if not isinstance(override, Mapping):
                continue
            if (
                override.get("mode") != "text"
                or not str(override.get("text", "")).strip()
            ):
                continue

            try:
                # JSON object key 读出后是字符串，转为真实步骤下标。
                step_index = int(raw_step_index)
            except (TypeError, ValueError):
                continue

            # 越界标注不能加入画廊索引。
            if 0 <= step_index < len(steps):
                selected.add(step_index)

    # ------------------------------- 强制保留输入动作边缘 -------------------------------

    for step_position, events in iter_observation_event_intervals(steps, input_events):
        if events:
            selected.add(step_position)

    # ------------------------------- 返回稳定关键帧序列 -------------------------------

    # 排序后返回真实 step 位置；录制 schema 保证 step_index 与位置连续一致。
    return sorted(selected)


def _stats(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # ------------------------------- 常量额外内存聚合时间轴统计 -------------------------------
    # 不再构造与 step_count 等长的 dt list；桌面审核状态已经常驻一份 steps。
    dt_count = 0
    dt_sum_ms = 0
    dt_min_ms: int | None = None
    dt_max_ms: int | None = None

    # 首帧 dt_ms=0 只是 session 时间轴原点；统计从第二帧对应的首个 transition 开始。
    for step in steps[1:]:
        dt_ms = step_dt_from_previous_observation_ms(step)
        dt_count += 1
        dt_sum_ms += dt_ms
        dt_min_ms = dt_ms if dt_min_ms is None else min(dt_min_ms, dt_ms)
        dt_max_ms = dt_ms if dt_max_ms is None else max(dt_max_ms, dt_ms)

    # 返回画廊头部需要的最小统计对象，不附带任何逐帧明细。
    return {
        # step_count 包含时间轴原点帧。
        "step_count": len(steps),
        # 没有 transition 时三个 dt 统计保持 None，避免把“无数据”显示成 0ms。
        "dt_min_ms": dt_min_ms,
        "dt_max_ms": dt_max_ms,
        "dt_avg_ms": None if dt_count == 0 else round(dt_sum_ms / dt_count, 3),
    }


def step_dt_from_previous_observation_ms(step: Mapping[str, Any]) -> int:
    return int(step["dt_from_previous_observation_ms"])


def _append_human_input_diff(
    previous: Sequence[str], current: Sequence[str], kind: str, output: list[str]
) -> None:
    """把保持态集合差分追加为按下、松开和保持的中文事件。"""

    # ------------------------------- 建立集合视图 -------------------------------

    # before/after 用集合执行状态差分；遍历仍沿用原序列，使界面事件顺序稳定。
    before = set(previous)
    after = set(current)

    # ------------------------------- 追加按下边缘 -------------------------------

    # current 中新增的元素是本 transition 的按下边缘。
    for item in current:
        # 只追加 previous 中不存在的输入。
        if item not in before:
            output.append(_human_input_event(kind, item, "按下"))

    # ------------------------------- 追加释放边缘 -------------------------------

    # previous 中消失的元素是本 transition 的释放边缘。
    for item in previous:
        # 只追加 current 中已经不存在的输入。
        if item not in after:
            output.append(_human_input_event(kind, item, "松开"))

    # ------------------------------- 追加保持状态 -------------------------------

    # 两端都存在的元素仍处于保持态，审核面板需要显式展示。
    for item in current:
        # current 中仍存在于 before 的输入属于保持态。
        if item in before:
            output.append(_human_input_event(kind, item, "保持"))


def _human_input_event(kind: str, item: str, action: str) -> str:
    # mouse 使用“鼠标左键按下”格式，其它调用固定按键盘格式显示。
    if kind == "mouse":
        return f"鼠标{_human_mouse_button(item)}{action}"
    return f"键盘 {_human_key_name(item)} {action}"


def _human_key_name(item: str) -> str:
    """把持久化键盘标识转换为审核界面的短名称。"""

    # ------------------------------- 去除协议前缀 -------------------------------

    # 持久化协议使用 KEY_*；人工界面省略统一前缀。
    if item.startswith("KEY_"):
        item = item[4:]

    # ------------------------------- 映射常用按键 -------------------------------

    # 常用控制键使用中文或通行缩写，字母、数字和功能键保留原名称。
    names = {
        "SPACE": "空格",
        "ENTER": "回车",
        "RETURN": "回车",
        "BACKSPACE": "退格",
        "TAB": "Tab",
        "ESC": "Esc",
        "ESCAPE": "Esc",
        "SHIFT": "Shift",
        "CTRL": "Ctrl",
        "CONTROL": "Ctrl",
        "ALT": "Alt",
        "UP": "上方向",
        "DOWN": "下方向",
        "LEFT": "左方向",
        "RIGHT": "右方向",
    }

    # ------------------------------- 返回显示名称 -------------------------------

    # 未列出的 canonical key 已经是可读文本，直接返回。
    return names.get(item, item)


def _human_mouse_button(item: str) -> str:
    """把持久化鼠标按钮标识转换为审核界面的短名称。"""

    # ------------------------------- 映射标准鼠标按钮 -------------------------------

    # 五个录制协议按钮映射到审核界面的简短中文名称。
    names = {
        "MOUSE_LEFT": "左键",
        "MOUSE_RIGHT": "右键",
        "MOUSE_MIDDLE": "中键",
        "MOUSE_X1": "侧键1",
        "MOUSE_X2": "侧键2",
    }

    # ------------------------------- 返回显示名称 -------------------------------

    # 未来新增按钮至少去掉 MOUSE_ 前缀，避免界面展示内部协议全名。
    return names.get(item, item.removeprefix("MOUSE_"))


def format_ms(value: int) -> str:
    """把非负毫秒值格式化为 MM:SS 或 HH:MM:SS。"""

    # ------------------------------- 规范化输入 -------------------------------

    # 负时间对审核界面没有物理意义，显示时裁到 0。
    value = max(0, int(value))

    # ------------------------------- 拆分时间单位 -------------------------------

    # 先取整秒；毫秒尾数不进入紧凑时间轴标签。
    seconds = value // 1000

    # minutes 包含完整分钟总数。
    minutes = seconds // 60

    # hours 包含完整小时总数。
    hours = minutes // 60

    # ------------------------------- 选择显示格式 -------------------------------

    # 超过一小时使用 HH:MM:SS，否则使用更紧凑的 MM:SS。
    if hours:
        return f"{hours:02d}:{minutes % 60:02d}:{seconds % 60:02d}"

    # 不满一小时省略小时字段。
    return f"{minutes:02d}:{seconds % 60:02d}"
