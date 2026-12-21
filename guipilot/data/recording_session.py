from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# GUI action token ID 和数值范围统一由词表协议模块提供。
from guipilot.models.gui_tokens import (
    ABSOLUTE_POINTER_MODE,
    ABS_X_START,
    ABS_Y_START,
    DT_BUCKETS_MS,
    DX_START,
    DY_START,
    GUI_ACTION_STEP_BEGIN,
    GUI_ACTION_STEP_END,
    KEY_START,
    MOUSE_BUTTON_TOKEN_ID_BY_NAME,
    RELATIVE_MOUSE_MODE,
    WHEEL_MODE,
    WHEEL_X_START,
    WHEEL_Y_START,
)

# capture 模块负责读取录制 session 和逐 step 帧/输入状态。
from guipilot.capture import (
    iter_recording_steps,
    load_recording_session,
)

# Qwen native 视觉预处理参数用于计算当前图像 token 数。
from guipilot.capture.preprocess import QWEN_NATIVE_IMAGE_TOKEN_ID, qwen_smart_resize

# GuiActionSupervisedSample 是导出 JSONL 后训练端使用的样本结构。
from guipilot.data.gui_action import GuiActionSupervisedSample

# dt token helper 将毫秒间隔映射到最近的 GUI dt bucket。
from guipilot.inference.prompt import gui_dt_token_id_for_ms
from guipilot.recording_segments import (
    recording_input_event_timestamp_us as recording_input_event_timestamp_us,
    recording_observation_available_timestamp_us as recording_observation_available_timestamp_us,
    recording_observation_timestamp_us as recording_observation_timestamp_us,
)


@dataclass(frozen=True, slots=True)
class RecordingSessionActionRecord:
    # step_index 是当前帧 step，模型输入上下文基于它构造。
    step_index: int

    # 段末可以只有停止时间；不存在真实结果图时不借用下一段的首帧。
    target_step_index: int | None

    # task_token_ids 是用户任务 token，训练中固定保留在 prompt 起点。
    task_token_ids: tuple[int, ...]

    # target_action_ids 是监督输出的 GUI action token 序列。
    target_action_ids: tuple[int, ...]

    # action_history_ids 是之前已发生 action 的 token 历史。
    action_history_ids: tuple[int, ...]

    # metadata 保存 session、帧路径、训练有效性和人工标注信息。
    metadata: dict[str, Any]

    # current_image_ids 是当前 Qwen native 图像占位 token 序列。
    current_image_ids: tuple[int, ...] = ()

    # native_current_image 保存当前帧图像路径和 Qwen 视觉 token 元信息。
    native_current_image: dict[str, Any] | None = None

    def to_jsonl_payload(self) -> dict[str, Any]:
        # JSONL 基本字段：任务、历史 action、目标 action 和 metadata。
        payload: dict[str, Any] = {
            "task_ids": list(self.task_token_ids),
            "action_history_ids": list(self.action_history_ids),
            "target_action_ids": list(self.target_action_ids),
            "metadata": self.metadata,
        }

        # 只有包含 Qwen native 当前图像时，才写 current_image_ids 和 native_current_image。
        if self.native_current_image is not None:
            payload["current_image_ids"] = list(self.current_image_ids)
            payload["include_current_image_block"] = True
            payload["native_current_image"] = self.native_current_image
        return payload

    def to_gui_action_sample(self) -> GuiActionSupervisedSample:
        # 样本构造需要把 native_current_image 拆成路径和 image token id。
        native_path = "" if self.native_current_image is None else str(self.native_current_image["path"])
        native_token_id = None if self.native_current_image is None else int(
            self.native_current_image["image_token_id"])

        # 复用 GuiActionSupervisedSample 做 prompt 构造和 target action 校验。
        return GuiActionSupervisedSample.from_sequences(
            task_token_ids=self.task_token_ids,
            action_history_token_ids=self.action_history_ids,
            current_image_token_ids=self.current_image_ids,
            include_current_image_block=self.native_current_image is not None,
            native_current_image_path=native_path,
            native_image_token_id=native_token_id,
            target_action_ids=self.target_action_ids,
        )


def iter_recording_session_action_records(
        session_dir: str | Path,
        *,
        task_token_ids: Sequence[int] = (101,),
        include_action_history: bool = True,
        include_native_current_image: bool = True,
        max_history_token_count: int = 2048,
) -> Iterable[RecordingSessionActionRecord]:
    """Export the same causal decision spans as production session training."""
    # Runtime-only import avoids a package initialization cycle.
    from guipilot.data.session_training import load_turns
    from guipilot.sample_contract import current_sample_contract

    root = Path(session_dir)
    session = load_recording_session(root)
    steps = {int(step["step_index"]): step for step in iter_recording_steps(root)}
    task_ids = validate_task_token_ids(task_token_ids)
    turns, _ = load_turns((root,))
    history: list[tuple[int, ...]] = []
    active_segment = None
    for turn in turns:
        if active_segment != turn.history_key:
            history.clear()
            active_segment = turn.history_key
        prior_history = tuple(value for chunk in history for value in chunk) if include_action_history else ()
        if include_action_history:
            history.append(tuple(turn.action_token_ids))
            if max_history_token_count > 0:
                total, first = 0, len(history)
                for index in range(len(history)-1, -1, -1):
                    if total + len(history[index]) > max_history_token_count:
                        break
                    first, total = index, total + len(history[index])
                history = history[first:]
        # A downstream JSONL consumer may ignore exclusion metadata. Never
        # export a silent turn as a target, even though its actions are history.
        if turn.training_mode.source == "context_only":
            continue
        source = steps[turn.source_step]
        intent_override = frame_intent_override_for_step(
            session, turn.annotation_step if turn.annotation_step is not None else turn.source_step)
        native = native_current_image_metadata(source["frame"]) if include_native_current_image else None
        validity = training_validity_for_step(session, turn.annotation_step
                                             if turn.annotation_step is not None else turn.source_step)
        intent = resolved_assistant_intent(frame_intent_override=intent_override)
        if turn.assistant_intent_text and (not intent or intent["text"] != turn.assistant_intent_text):
            intent = dict(mode="text", source="subtask", text=turn.assistant_intent_text)
        yield RecordingSessionActionRecord(
            step_index=turn.source_step, target_step_index=turn.target_step,
            task_token_ids=task_ids, target_action_ids=turn.action_token_ids,
            action_history_ids=prior_history,
            current_image_ids=((QWEN_NATIVE_IMAGE_TOKEN_ID,) * int(native["image_token_count"])
                               if native is not None else ()),
            native_current_image=native,
            metadata=dict(
                sample_contract=current_sample_contract(), recording_schema=session["schema"],
                recording_session_id=turn.session_id, recording_segment_index=turn.recording_segment_index,
                step_index=turn.source_step, target_step_index=turn.target_step,
                frame_path=turn.current_frame_path, target_frame_path=turn.result_frame_path,
                task_segment=segment_for_step(session["task_segments"], turn.annotation_step
                                             if turn.annotation_step is not None else turn.source_step),
                user_task_id=turn.task_id, user_instruction=turn.task_text, assistant_intent=intent,
                frame_intent_override=intent_override, training_validity=validity,
                exclude_from_loss=not turn.loss_enabled, keep_in_context=True,
                training_action_space=turn.action_space, input_state=turn.current_input_state,
                target_input_state=turn.target_input_state, raw_input_event_count=turn.raw_input_event_count,
                raw_input_event_indices=list(turn.raw_input_event_indices), explicit_no_input=turn.explicit_no_input,
                dt_quantization_errors_ms=list(turn.dt_quantization_errors_ms),
                source_event_gap_us=turn.source_event_gap_us,
                source_observation_us=turn.source_observation_us, result_observation_us=turn.result_observation_us,
                decision_start_us=turn.decision_start_us, decision_end_us=turn.decision_end_us,
                post_event_observation_delay_ms=(None if turn.result_observation_us is None
                                                 else turn.post_event_observation_delay_ms)))


def export_recording_session_gui_action_jsonl(
        session_dir: str | Path,
        output_path: str | Path,
        *,
        task_token_ids: Sequence[int] = (101,),
        include_action_history: bool = True,
        include_native_current_image: bool = True,
        max_history_token_count: int = 2048,
) -> int:
    # output 是目标 JSONL 路径。
    output = Path(output_path)

    # 确保输出目录存在。
    output.parent.mkdir(parents=True, exist_ok=True)

    # count 统计写出的样本数量。
    count = 0

    # 覆盖写出 JSONL，每条记录一行。
    with output.open("w", encoding="utf-8") as handle:
        for record in iter_recording_session_action_records(
                session_dir,
                task_token_ids=task_token_ids,
                include_action_history=include_action_history,
                include_native_current_image=include_native_current_image,
                max_history_token_count=max_history_token_count,
        ):
            handle.write(json.dumps(record.to_jsonl_payload(), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1

    if count <= 0:
        raise ValueError("recording session contains no closed decisions to export")
    return count


def quantized_action_dt_ms(dt_ms: int) -> int:
    """Return the duration represented by the existing nearest DT buckets."""

    if isinstance(dt_ms, bool) or not isinstance(dt_ms, int) or dt_ms <= 0:
        raise ValueError("dt_ms must be a positive integer")
    maximum = int(DT_BUCKETS_MS[-1])
    remaining = int(dt_ms)
    total = 0
    while remaining > maximum:
        total += maximum
        remaining -= maximum
    total += min(DT_BUCKETS_MS, key=lambda value: abs(int(value) - remaining))
    return int(total)


def input_event_sequence_action_token_ids(
        events: Sequence[Mapping[str, Any]],
        *,
        current_input_state: Mapping[str, Any],
        source_timestamp_ms: int,
        end_timestamp_us: int,
        source_timestamp_us: int | None = None,
        action_space: str,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Apply each state/motion once, then hold it until the next real event.

    Identical observed persistent states are not extra commands. Their true
    time is included in the preceding command before DT quantization. Motion
    and wheel impulses are never repeated or summed away.
    """
    if not events:
        raise ValueError("events cannot be empty")
    source_us = int(source_timestamp_ms) * 1000 if source_timestamp_us is None else int(source_timestamp_us)
    if end_timestamp_us <= source_us:
        raise ValueError("decision result must follow its source")
    commands: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    previous = current_input_state
    previous_index = -1
    previous_us = source_us
    for event in events:
        index = int(event["event_index"])
        timestamp = recording_input_event_timestamp_us(event)
        state = event.get("input_state")
        if not isinstance(state, Mapping) or index <= previous_index or timestamp < previous_us:
            raise ValueError("decision input events must be ordered states after the source")
        if timestamp >= end_timestamp_us:
            raise ValueError("decision event must precede its result boundary")
        a, b = previous.get("cursor", {}), state.get("cursor", {})
        wheel = state.get("wheel_delta", {})
        changed = (
            set(previous.get("keys_down", ())) != set(state.get("keys_down", ()))
            or set(previous.get("mouse_buttons_down", ())) != set(state.get("mouse_buttons_down", ()))
            or a != b or previous.get("focus") != state.get("focus")
            or int(wheel.get("dx", 0)) != 0 or int(wheel.get("dy", 0)) != 0
        )
        if changed:
            commands.append((timestamp, state, previous))
        previous, previous_index, previous_us = state, index, timestamp
    if not commands:
        commands.append((source_us, _persistent_input_state(current_input_state), current_input_state))
    token_ids: list[int] = []
    errors: list[int] = []
    from guipilot.models.gui_tokens import DT_MS_BY_ID
    for position, (timestamp, state, before) in enumerate(commands):
        until = commands[position + 1][0] if position + 1 < len(commands) else end_timestamp_us
        raw_ms = max(1, int(round((until - timestamp) / 1000.0)))
        chunk = input_state_target_action_token_ids(
            state, current_input_state=before, dt_ms=raw_ms, action_space=action_space)
        token_ids.extend(chunk)
        errors.append(sum(DT_MS_BY_ID.get(value, 0) for value in chunk) - raw_ms)
    return tuple(token_ids), tuple(errors)


def _persistent_input_state(state: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(state)
    result["wheel_delta"] = {"dx": 0, "dy": 0}
    return result


def input_state_target_action_token_ids(
        input_state: Mapping[str, Any],
        *,
        dt_ms: int,
        current_input_state: Mapping[str, Any] | None = None,
        action_space: str = "absolute_pointer",
) -> tuple[int, ...]:
    # input_state 是目标帧的键鼠状态；当前函数把“目标状态”编码成一段可监督 action token。

    # dt_ms 必须是正整数；事件驱动录制会产生任意长度的真实输入间隔。
    if isinstance(dt_ms, bool) or not isinstance(dt_ms, int):
        raise TypeError("dt_ms must be an integer millisecond value")
    if dt_ms <= 0:
        raise ValueError("dt_ms must be positive")

    # action_space 决定导出绝对坐标还是相对位移；这里会把非法值拦截在编码前。
    action_space = validate_action_space(action_space)

    # ------------------------------- 拆分超长保持区间 -------------------------------

    # Post-action holds apply the new state/impulses once, then keep only its
    # persistent state in additional chunks. Never delay the transition until
    # the last chunk or replay a relative move/wheel while holding.
    max_dt_ms = int(DT_BUCKETS_MS[-1])
    if dt_ms > max_dt_ms:
        first = input_state_target_action_token_ids(
            input_state, current_input_state=current_input_state,
            dt_ms=max_dt_ms, action_space=action_space)
        persistent = _persistent_input_state(input_state)
        remaining = int(dt_ms) - max_dt_ms
        split_token_ids = list(first)
        while remaining > 0:
            part = min(max_dt_ms, remaining)
            split_token_ids.extend(input_state_target_action_token_ids(
                persistent, current_input_state=persistent, dt_ms=part, action_space=action_space))
            remaining -= part
        return tuple(split_token_ids)

    # ------------------------------- 编码单个物理 Action Step -------------------------------

    # keys_down 是目标帧结束时仍保持按下的键集合，后续会直接映射为 key token。
    keys_down = (
        tuple(str(key) for key in input_state.get("keys_down", ())))

    # mouse_buttons_down 是目标帧结束时仍保持按下的鼠标按钮集合。
    mouse_buttons_down = (
        tuple(str(button) for button in input_state.get("mouse_buttons_down", ())))

    # wheel_delta 保存 current->target 区间累计的水平/垂直滚轮格数。
    wheel_delta = input_state.get("wheel_delta", {"dx": 0, "dy": 0})

    if not isinstance(wheel_delta, Mapping):
        raise ValueError("input_state.wheel_delta must be an object")

    wheel_dx = int(wheel_delta.get("dx", 0))

    wheel_dy = int(wheel_delta.get("dy", 0))

    # cursor 描述目标帧鼠标位置；只有需要输出鼠标运动 token 时才强制要求它存在。
    cursor = input_state.get("cursor")

    # current_cursor 是当前帧鼠标位置，用于判断坐标是否变化，以及 relative_mouse 差分计算。
    current_cursor = current_input_state.get("cursor") if current_input_state is not None else None

    # cursor_changed 表示目标帧坐标相对当前帧发生变化；缺少任一 cursor 时视为没有可判定变化。
    cursor_changed = (
        isinstance(cursor, Mapping)
        and isinstance(current_cursor, Mapping)
        and (
            int(cursor["x"]) != int(current_cursor["x"])
            or int(cursor["y"]) != int(current_cursor["y"])
        )
    )

    # mouse_button_active 表示目标帧存在任意鼠标按钮保持按下，拖拽/按住场景需要保留鼠标语义。
    mouse_button_active = bool(mouse_buttons_down)

    # emit_pointer_motion 是是否输出 mode+坐标/位移 token 的唯一判断。
    emit_pointer_motion = cursor_changed or mouse_button_active

    # action 序列先构造主 step；存在滚轮与指针复合动作时，后面会追加独立 wheel step。
    token_ids: list[int] = [
        # step_begin 标记一个可立即执行的 GUI 操作开始。
        GUI_ACTION_STEP_BEGIN,

    # Apply this target state first; DT is its following hold, not a pre-wait.
        gui_dt_token_id_for_ms(int(dt_ms)),
    ]

    # 只有坐标变化或鼠标按钮按住时才输出鼠标位置/位移 token。
    if emit_pointer_motion:
        if not isinstance(cursor, Mapping):
            # 没有目标 cursor 就无法生成指针坐标 token，直接失败。
            raise ValueError("input_state.cursor must be an object")

        # reference_width/height 是录制时归一化鼠标坐标所用的参考尺寸，默认 1500x1500。
        reference_width = int(cursor.get("reference_width", 1500))
        reference_height = int(cursor.get("reference_height", 1500))

        # absolute_pointer 使用目标帧绝对坐标，适合训练“鼠标应移动到屏幕哪里”。
        if action_space == "absolute_pointer":
            # mode token 告诉解码器后面跟随的是 abs_x/abs_y 坐标桶。
            token_ids.append(ABSOLUTE_POINTER_MODE)

            # x/y 先按录制参考尺寸归一化，再落到 1024 个离散桶。
            abs_x_bin = normalized_axis_to_1024_bin(int(cursor["x"]), reference_width)
            abs_y_bin = normalized_axis_to_1024_bin(int(cursor["y"]), reference_height)

            # abs_x/abs_y token 使用各自连续 offset 段，bucket 越大表示坐标越靠右/靠下。
            token_ids.append(ABS_X_START + abs_x_bin)
            token_ids.append(ABS_Y_START + abs_y_bin)
        else:
            # relative_mouse 使用当前位置到目标位置的差分，适合训练相对鼠标移动。
            token_ids.append(RELATIVE_MOUSE_MODE)

            # relative_mouse 需要当前帧 cursor 作为差分基准。
            if current_input_state is None:
                raise ValueError("current_input_state is required for relative_mouse action space")

            if not isinstance(current_cursor, Mapping):
                # 相对位移没有当前 cursor 就无法计算。
                raise ValueError("current_input_state.cursor must be an object")

            # current_reference_width/height 是当前帧坐标参考尺寸；缺失时沿用目标帧 reference。
            current_reference_width = int(current_cursor.get("reference_width", reference_width))
            current_reference_height = int(current_cursor.get("reference_height", reference_height))

            # 目标和当前坐标先各自映射到 0..1023 绝对网格，再相减得到同尺度相对位移。
            target_x_bin = normalized_axis_to_1024_bin(int(cursor["x"]), reference_width)
            target_y_bin = normalized_axis_to_1024_bin(int(cursor["y"]), reference_height)
            current_x_bin = normalized_axis_to_1024_bin(int(current_cursor["x"]), current_reference_width)
            current_y_bin = normalized_axis_to_1024_bin(int(current_cursor["y"]), current_reference_height)

            # 目标位置 - 当前位置 = 1024 网格上的相对位移。
            dx = target_x_bin - current_x_bin
            dy = target_y_bin - current_y_bin

            # dx/dy 被写入 1024 个离散桶，中间附近表示小位移，两端表示大负/正位移。
            token_ids.append(DX_START + relative_delta_to_1024_bin(dx))
            token_ids.append(DY_START + relative_delta_to_1024_bin(dy))

    # 键盘保持态直接追加 token；没有按键时不输出任何 key token。
    token_ids.extend(key_block_tokens(keys_down))

    # 鼠标按钮保持态直接追加 token；没有按钮时不输出任何 button token。
    token_ids.extend(mouse_button_block_tokens(mouse_buttons_down))

    # step_end 结束主 step。
    token_ids.append(GUI_ACTION_STEP_END)

    # wheel_chunks 把超出 [-32, 32] 的累计滚轮量拆成多个可无损执行的 step。
    wheel_chunks = split_wheel_delta(wheel_dx, wheel_dy)

    if wheel_chunks:
        # 没有指针语义时，wheel step 自身即可携带键鼠保持态，直接替换主 step 避免重复动作。
        main_step_has_no_pointer = not emit_pointer_motion
        if main_step_has_no_pointer:
            token_ids.clear()
        else:
            # Separate physical effects use the minimum representable gap;
            # the final wheel chunk carries the remaining post-action hold.
            token_ids[1] = gui_dt_token_id_for_ms(8)

        for chunk_index, (chunk_x, chunk_y) in enumerate(wheel_chunks):
            # 第一个纯 wheel step 保留真实 dt；复合动作或后续拆分 step 使用最小 8ms 间隔。
            prior_steps = chunk_index + int(not main_step_has_no_pointer)
            wheel_dt_ms = (max(1, int(dt_ms) - prior_steps * 8)
                           if chunk_index == len(wheel_chunks) - 1 else 8)

            token_ids.extend(
                (
                    GUI_ACTION_STEP_BEGIN,
                    gui_dt_token_id_for_ms(wheel_dt_ms),
                    WHEEL_MODE,
                    WHEEL_X_START + chunk_x + 32,
                    WHEEL_Y_START + chunk_y + 32,
                )
            )
            # 每个物理 step 都重申完整键鼠保持态，避免执行第二个 step 时意外释放按键或鼠标按钮。
            token_ids.extend(key_block_tokens(keys_down))
            token_ids.extend(mouse_button_block_tokens(mouse_buttons_down))
            token_ids.append(GUI_ACTION_STEP_END)

    # 返回不可变 tuple，避免调用方后续误改训练样本 token。
    return tuple(token_ids)


# 当前导出器支持的动作空间。
ACTION_SPACES = ("absolute_pointer", "relative_mouse")


def split_wheel_delta(dx: int, dy: int) -> tuple[tuple[int, int], ...]:
    """把任意累计滚轮量拆成协议可表达的 [-32, 32] 增量。"""

    # remaining_x/y 是尚未编码的 detent 数；每轮同时消费两个轴最多 32。
    remaining_x = int(dx)
    remaining_y = int(dy)
    chunks: list[tuple[int, int]] = []
    while remaining_x or remaining_y:
        chunk_x = max(-32, min(32, remaining_x))
        chunk_y = max(-32, min(32, remaining_y))
        chunks.append((chunk_x, chunk_y))
        remaining_x -= chunk_x
        remaining_y -= chunk_y
    return tuple(chunks)


def key_block_tokens(keys_down: Sequence[str]) -> tuple[int, ...]:
    # 没有按键时不输出 token；有按键时直接输出排序去重后的 key token。
    return tuple(KEY_START + canonical_key_index(key) for key in sorted(set(keys_down)))


def mouse_button_block_tokens(buttons_down: Sequence[str]) -> tuple[int, ...]:
    # 没有鼠标按钮时不输出 token；有按钮时按固定顺序直接输出 button token。
    return tuple(mouse_button_token(button) for button in ordered_mouse_buttons(buttons_down))


def ordered_mouse_buttons(buttons_down: Sequence[str]) -> tuple[str, ...]:
    # order 固定鼠标按钮输出顺序，避免 set 顺序导致训练数据不稳定。
    order = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")
    button_set = set(buttons_down)
    return tuple(button for button in order if button in button_set)


def mouse_button_token(button: str) -> int:
    # 录制格式使用 MOUSE_LEFT，词表协议使用 left；这里仅做名称规范化，不再重复计算 token ID。
    button_name = button.removeprefix("MOUSE_").lower()

    # 不支持的按钮直接失败，避免生成错误 token。
    if button_name not in MOUSE_BUTTON_TOKEN_ID_BY_NAME:
        raise ValueError(f"unsupported mouse button: {button}")
    return MOUSE_BUTTON_TOKEN_ID_BY_NAME[button_name]


def canonical_key_index(key: str) -> int:
    # KEY_A..KEY_Z 映射到 0..25。
    if len(key) == 5 and key.startswith("KEY_") and "A" <= key[-1] <= "Z":
        return ord(key[-1]) - ord("A")

    # KEY_0..KEY_9 映射到 26..35。
    if len(key) == 5 and key.startswith("KEY_") and "0" <= key[-1] <= "9":
        return 26 + int(key[-1])

    # KEY_F1..KEY_F12 映射到 36..47。
    if key.startswith("KEY_F"):
        index = int(key.removeprefix("KEY_F"))
        if 1 <= index <= 12:
            return 35 + index

    # 常用具名键映射到固定编号。
    named = {
        "KEY_CTRL": 48,
        "KEY_ALT": 49,
        "KEY_SHIFT": 50,
        "KEY_ENTER": 51,
        "KEY_ESC": 52,
        "KEY_TAB": 53,
        "KEY_SPACE": 54,
        "KEY_BACKSPACE": 55,
        "KEY_UP": 56,
        "KEY_DOWN": 57,
        "KEY_LEFT": 58,
        "KEY_RIGHT": 59,
        "KEY_DELETE": 60,
        "KEY_INSERT": 61,
        "KEY_HOME": 62,
        "KEY_END": 63,
        "KEY_PAGE_UP": 64,
        "KEY_PAGE_DOWN": 65,
        "KEY_CAPSLOCK": 66,
    }

    # 命中具名键直接返回编号。
    if key in named:
        return named[key]

    # 数字小键盘映射到 67..76。
    if key.startswith("KEY_NUMPAD_"):
        digit = int(key.removeprefix("KEY_NUMPAD_"))
        if 0 <= digit <= 9:
            return 67 + digit

    # 未知键名不能静默导出。
    raise ValueError(f"unsupported key name: {key}")


def normalized_axis_to_1024_bin(value: int, reference: int) -> int:
    # reference 是坐标参考宽/高，必须为正。
    if reference <= 0:
        raise ValueError("cursor reference size must be positive")

    # 先裁剪到 [0, reference]。
    clamped = max(0, min(int(reference), int(value)))

    # 再映射到 0..1023 桶。
    return max(0, min(1023, int(round(clamped * 1023 / reference))))


def relative_delta_to_1024_bin(value: int) -> int:
    # 相对位移中心桶 512 表示 0，最终裁剪到 0..1023。
    return max(0, min(1023, int(value) + 512))


def resolve_action_space(session: Mapping[str, Any]) -> str:
    # 从 session.training.action_space 读取。
    training = session.get("training", {})
    if not isinstance(training, Mapping):
        return "absolute_pointer"
    return validate_action_space(str(training.get("action_space", "absolute_pointer")))


def validate_action_space(value: str) -> str:
    # 只允许当前导出器实现的动作空间。
    if value not in ACTION_SPACES:
        raise ValueError(f"action_space must be one of {ACTION_SPACES}, got {value!r}")
    return value


def segment_for_step(segments: Sequence[Mapping[str, Any]], step_index: int) -> dict[str, Any] | None:
    # 遍历 segment，找到覆盖当前 step 的区间。
    for segment in segments:
        start = int(segment.get("start_step", 0))
        end = segment.get("end_step", None)

        # 没有 end_step 的未闭合 segment 当前不参与训练导出。
        if end is None:
            continue
        if start <= step_index < int(end):
            return dict(segment)

    # 没有覆盖 segment。
    return None


def frame_intent_override_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any] | None:
    # frame_intent_overrides 以 step_index 字符串为 key。
    overrides = session.get("frame_intent_overrides", {})
    if not isinstance(overrides, Mapping):
        return None

    # 取当前 step 的单帧意图覆盖。
    override = overrides.get(str(int(step_index)))
    if not isinstance(override, Mapping):
        return None

    # mode=empty 表示显式清空该帧意图；缺省按 empty 处理，连续动作默认不要求输出意图。
    mode = str(override.get("mode", "empty"))
    if mode == "empty":
        return {"mode": "empty", "source": "frame_override", "text": ""}

    # text 模式下去掉首尾空白；空文本也等价于 empty。
    text = str(override.get("text", "")).strip()
    if not text:
        return {"mode": "empty", "source": "frame_override", "text": ""}

    # 返回规范化后的单帧意图覆盖。
    return {"mode": "text", "source": "frame_override", "text": text}


def resolved_assistant_intent(
        *,
        frame_intent_override: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    # 单帧覆盖是唯一 assistant 意图来源。
    if frame_intent_override is not None:
        if str(frame_intent_override.get("mode", "empty")) == "empty":
            return None
        return {
            "mode": "text",
            "source": "frame_override",
            "text": str(frame_intent_override.get("text", "")),
        }

    # 没有单帧覆盖时不输出 assistant_intent。
    return None


def training_validity_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any]:
    # index 是当前帧 step。
    index = int(step_index)

    # frame_training_overrides 拥有最高优先级。
    overrides = session.get("frame_training_overrides", {})
    override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
    if isinstance(override, Mapping):
        # mode=exclude 表示不参与 loss，但仍保留在上下文。
        mode = validate_training_mode(str(override.get("mode", "include")))
        return {
            "mode": mode,
            "source": "frame_override",
            "exclude_from_loss": mode == "exclude",
            "keep_in_context": True,
            "reason": str(override.get("reason", "")),
            "notes": str(override.get("notes", "")),
        }

    # training_segments 按后写覆盖前写的语义倒序查找。
    for segment in reversed(tuple(session.get("training_segments", ()))):
        if not isinstance(segment, Mapping):
            continue
        start = int(segment.get("start_step", 0))
        end = int(segment.get("end_step", 0))
        if start <= index < end:
            # segment 命中后返回对应训练有效性。
            mode = validate_training_mode(str(segment.get("mode", "include")))
            return {
                "mode": mode,
                "source": "segment",
                "exclude_from_loss": mode == "exclude",
                "keep_in_context": True,
                "reason": str(segment.get("reason", "")),
                "notes": str(segment.get("notes", "")),
            }

    # 默认参与 loss，并保留在上下文。
    return {
        "mode": "include",
        "source": "default",
        "exclude_from_loss": False,
        "keep_in_context": True,
        "reason": "",
        "notes": "",
    }


def validate_training_mode(value: str) -> str:
    # 非 include/exclude 的值按 include 处理，避免旧数据写坏训练。
    if value not in {"include", "exclude"}:
        return "include"
    return value


def validate_task_token_ids(task_token_ids: Sequence[int]) -> tuple[int, ...]:
    # 任务 token 不能为空。
    if not task_token_ids:
        raise ValueError("task_token_ids cannot be empty")

    # 输出规范化后的 int tuple。
    output = []
    for token_id in task_token_ids:
        # bool 不能作为 token id；token id 必须非负。
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("task_token_ids must be non-negative integers")
        output.append(int(token_id))
    return tuple(output)


def native_current_image_metadata(frame: Mapping[str, Any]) -> dict[str, Any]:
    # 读取当前帧原始宽高。
    width = positive_int(frame.get("width"), "frame.width")
    height = positive_int(frame.get("height"), "frame.height")

    # 计算 Qwen native 视觉塔 patch grid 高宽。
    grid_h, grid_w = qwen_grid_hw(height=height, width=width)

    # Qwen 视觉 merger 以 2x2 patch 合并成一个语言 token。
    image_token_count = int(grid_h * grid_w // 4)

    # 返回写入 JSONL 的 native_current_image 元信息。
    return {
        "path": str(frame["path"]),
        "image_token_id": QWEN_NATIVE_IMAGE_TOKEN_ID,
        "image_token_count": image_token_count,
        "image_grid_thw": [1, grid_h, grid_w],
        "source_format": str(frame.get("format", "png")),
    }


def qwen_grid_hw(*, height: int, width: int, patch_size: int = 16, merge_size: int = 2) -> tuple[int, int]:
    # qwen_smart_resize 会把图像尺寸调整到 patch_size*merge_size 的倍数。
    resized_height, resized_width = qwen_smart_resize(
        height,
        width,
        factor=patch_size * merge_size,
    )

    # 返回 patch grid 高宽。
    return resized_height // patch_size, resized_width // patch_size


def positive_int(value: Any, name: str) -> int:
    # bool 是 int 子类，但不能作为尺寸。
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
