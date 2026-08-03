"""审核任务、意图和训练有效性元数据事务。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from guipilot.capture import (
    RecordingDirectoryLockedError,
    iter_recording_steps,
    load_recording_session,
    next_session_metadata_updated_at,
    recording_output_lock,
    validate_session_payload,
)

from .constants import (
    TASK_COLORS,
    TRAINING_MODE_EXCLUDE,
    TRAINING_MODE_INCLUDE,
    TRAINING_MODES,
)


def normalize_task_ranges(
    session: Mapping[str, Any], step_count: int
) -> list[dict[str, Any]]:
    # 空时间轴没有可编辑任务区间。
    if step_count <= 0:
        return []

    # ------------------------------- 排序原始任务段 -------------------------------
    # 复制后排序，避免修改 load_recording_session 返回的原始 metadata 对象。
    raw_segments = sorted(
        [dict(segment) for segment in session.get("task_segments", [])],
        key=lambda item: (
            int(item.get("start_step", 0)),
            int(item.get("end_step") or step_count),
        ),
    )

    # output 会完整覆盖 [0, step_count)，空白位置由无文本任务段填充。
    output: list[dict[str, Any]] = []

    # cursor 指向尚未被规范任务段覆盖的第一个 step。
    cursor = 0

    # ------------------------------- 修补空洞与重叠 -------------------------------
    for segment in raw_segments:
        # start/end 被裁剪到当前时间轴；active 任务的 None 末尾在派生视图中展开到尾帧。
        start = max(0, min(step_count, int(segment.get("start_step", 0))))
        end = segment.get("end_step", step_count)
        end = max(start, min(step_count, int(step_count if end is None else end)))

        # 原任务前存在未标注区间时，插入可直接在 GUI 中编辑的空任务段。
        if start > cursor:
            output.append(_empty_task_segment(cursor, start, len(output)))
            cursor = start

        # 完全落在已覆盖区域内的重复/重叠段不再产生零长度范围。
        if end <= cursor:
            continue

        # 与前段重叠时从 cursor 截起，保证派生区间连续且互不重叠。
        segment["start_step"] = cursor
        segment["end_step"] = end

        # active 只在派生视图中把 None 末尾展开到 step_count，状态本身必须保留供异常续录识别。
        segment["status"] = str(segment.get("status", "achieved"))

        # 缺失颜色按当前可见顺序选择稳定调色板颜色。
        segment["color"] = str(
            segment.get("color") or TASK_COLORS[len(output) % len(TASK_COLORS)]
        )

        # 文本字段始终向 Tk 表单暴露字符串。
        segment["user_instruction"] = str(segment.get("user_instruction", ""))
        segment["notes"] = str(segment.get("notes", ""))

        # 发布当前连续任务段并推进覆盖游标。
        output.append(segment)
        cursor = end

    # 最后一个持久化任务之后仍有帧时，用空任务段覆盖时间轴尾部。
    if cursor < step_count:
        output.append(_empty_task_segment(cursor, step_count, len(output)))

    # task_id 与最终顺序重新对齐，并修复相邻重复颜色。
    return _renumber_task_ranges(output)


def write_task_ranges(
    session_dir: Path, ranges: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    # ------------------------------- 合并并提交任务区间 -------------------------------
    # 每次从磁盘读取最新 session，避免任务编辑覆盖同时写入的其它 metadata 字段。
    session = load_recording_session(session_dir)

    # 调用方范围先复制、编号和类型规范化，再进入统一 schema 校验写入路径。
    task_segments = _renumber_task_ranges([dict(item) for item in ranges])

    # 内容完全相同时直接返回，避免仅为 updated_at 重写 session.json。
    if session.get("task_segments") == task_segments:
        return task_segments

    session["task_segments"] = task_segments

    # write_recording_session_metadata 使用目录锁、updated_at 乐观版本和原子 replace。
    write_recording_session_metadata(session_dir, session)

    # 返回实际持久化的规范任务段，供界面原地刷新缓存。
    return task_segments


def choose_task_color(*, avoid: Iterable[str] = (), preferred_index: int = 0) -> str:
    """从任务调色板中选择一种尽量不与相邻任务重复的颜色。"""

    # ------------------------------- 规范避让颜色集合 -------------------------------

    # avoided 统一成大写，颜色比较不受十六进制字母大小写影响。
    avoided = {str(color).upper() for color in avoid if str(color).strip()}

    # ------------------------------- 旋转候选调色板 -------------------------------

    # 从 preferred_index 旋转调色板，使连续新增任务不会总从第一种颜色开始。
    colors = list(TASK_COLORS)

    if colors:
        # start 是 preferred_index 在有限调色板中的循环起点。
        start = int(preferred_index) % len(colors)

        # 旋转只改变本次查找顺序，不修改全局 TASK_COLORS。
        colors = colors[start:] + colors[:start]

    # ------------------------------- 选择可用颜色 -------------------------------

    # 返回第一种未被相邻任务占用的颜色。
    for color in colors:
        if color.upper() not in avoided:
            return color

    # ------------------------------- 调色板耗尽回退 -------------------------------

    # 调色板全部被避让集合覆盖时回退到偏好位置，函数始终返回合法颜色。
    return TASK_COLORS[int(preferred_index) % len(TASK_COLORS)]


def intent_text_presets_from_session(session: Mapping[str, Any]) -> list[str]:
    """读取会话中的意图文本预设，并按持久化顺序清理空值和重复项。"""

    # ------------------------------- 读取 Annotation 配置 -------------------------------

    # annotation 不是对象时视为没有预设，不能对损坏字段调用 .get。
    annotation = session.get("annotation", {})

    if not isinstance(annotation, Mapping):
        return []

    # ------------------------------- 校验预设容器 -------------------------------

    # 预设必须是 JSON array；字符串虽然是 Sequence，但不能被拆成单字列表。
    raw_items = annotation.get("intent_text_presets", [])

    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []

    # ------------------------------- 清理并稳定去重 -------------------------------

    # output 保留持久化顺序，seen 用于常量时间去重。
    output: list[str] = []

    # seen 只负责去重，不参与最终显示顺序。
    seen: set[str] = set()

    # 清理空白项和重复项，避免下拉菜单出现不可选的空标签。
    for item in raw_items:
        # 所有旧格式值统一转换成去除首尾空白的文本。
        text = str(item).strip()

        if not text or text in seen:
            continue

        # 先登记去重集合，再按原始顺序发布到结果。
        seen.add(text)
        output.append(text)

    # ------------------------------- 返回独立列表 -------------------------------

    # 返回新的 list，调用方可安全排序或插入而不修改 session。
    return output


def upsert_intent_text_preset(
    session_dir: Path, text: str, *, limit: int = 100
) -> list[str]:
    # clean 是预设的规范文本；空文本不写 metadata，只返回当前列表。
    clean = str(text).strip()
    if not clean:
        return intent_text_presets_from_session(load_recording_session(session_dir))

    # ------------------------------- 置顶并限制预设数量 -------------------------------
    # 从磁盘最新 session 开始合并，避免覆盖其它窗口刚写入的 annotation 字段。
    session = load_recording_session(session_dir)

    # 先移除旧位置，再插入列表头，重复选择会把常用预设提升到最前。
    current_items = intent_text_presets_from_session(session)
    items = [item for item in current_items if item != clean]
    items.insert(0, clean)

    # 至少保留本次写入项；内部调用的非正 limit 不会产生“写入后立即丢失”的结果。
    items = items[: max(1, int(limit))]

    # 预设已经位于正确位置且数量未变化时不重写 metadata。
    if items == current_items:
        return items

    # 复制 annotation 后只替换预设字段，其它未来扩展标注保持不变。
    annotation = (
        dict(session.get("annotation", {}))
        if isinstance(session.get("annotation", {}), Mapping)
        else {}
    )
    annotation["intent_text_presets"] = items
    session["annotation"] = annotation

    # 统一走带目录锁和乐观版本校验的 metadata 提交函数。
    write_recording_session_metadata(session_dir, session)
    return items


def remove_intent_text_preset(session_dir: Path, text: str) -> list[str]:
    """删除一个意图文本预设，并返回删除后的规范列表。"""

    # ------------------------------- 读取并过滤预设 -------------------------------

    # clean 用于和已规范化预设精确比较。
    clean = str(text).strip()

    # 读取最新 session，移除操作不会覆盖其它 metadata 字段。
    session = load_recording_session(session_dir)

    # current_items 已完成空值清理和稳定去重。
    current_items = intent_text_presets_from_session(session)

    # items 保持剩余预设的原有显示顺序。
    items = [item for item in current_items if item != clean]

    # ------------------------------- 处理幂等删除 -------------------------------

    # 目标预设本来就不存在时保持文件版本不变。
    if items == current_items:
        return items

    # ------------------------------- 合并 Annotation 并提交 -------------------------------

    # 只更新 annotation.intent_text_presets，保留 annotation 中的其它配置。
    annotation = (
        dict(session.get("annotation", {}))
        if isinstance(session.get("annotation", {}), Mapping)
        else {}
    )
    annotation["intent_text_presets"] = items
    session["annotation"] = annotation

    # 原子提交后返回界面应展示的新列表。
    write_recording_session_metadata(session_dir, session)
    return items


def set_frame_intent_override(
    session_dir: Path, step_index: int, override: Mapping[str, Any]
) -> None:
    # ------------------------------- 写入单帧意图覆盖 -------------------------------
    # 读取最新 metadata，并复制覆盖表避免原地修改共享嵌套对象。
    session = load_recording_session(session_dir)
    overrides = dict(session.get("frame_intent_overrides", {}))

    # JSON object key 固定使用十进制 step 字符串；payload 复制后由 session schema 统一校验。
    key = str(int(step_index))
    normalized_override = dict(override)
    if overrides.get(key) == normalized_override:
        # 重复保存相同覆盖不推进 metadata 版本。
        return
    overrides[key] = normalized_override
    session["frame_intent_overrides"] = overrides

    # 保存使用目录锁和 updated_at 冲突检测。
    write_recording_session_metadata(session_dir, session)


def clear_frame_intent_override(session_dir: Path, step_index: int) -> None:
    """删除指定 step 的单帧意图覆盖。"""

    # ------------------------------- 读取最新覆盖表 -------------------------------

    # 读取最新覆盖表并复制，避免旧界面对象覆盖其它单帧标注。
    session = load_recording_session(session_dir)

    # overrides 是本次事务独占修改的浅拷贝。
    overrides = dict(session.get("frame_intent_overrides", {}))

    # ------------------------------- 幂等删除目标 Step -------------------------------

    # 不存在的 step 覆盖按幂等删除处理，并保持文件版本不变。
    key = str(int(step_index))

    if key not in overrides:
        return

    # 删除后重新挂回 session，避免原地修改读取缓存中的嵌套对象。
    overrides.pop(key)
    session["frame_intent_overrides"] = overrides

    # ------------------------------- 原子提交元数据 -------------------------------

    # 存在实际删除时才进入统一 metadata 写入路径。
    write_recording_session_metadata(session_dir, session)


def normalize_training_mode(mode: Any) -> str:
    """校验并规范训练有效性模式协议值。"""

    # ------------------------------- 规范输入文本 -------------------------------

    # 训练有效性模式统一使用小写协议值。
    value = str(mode).strip().lower()

    # ------------------------------- 校验协议值 -------------------------------

    # 未定义模式不能静默进入 session.json，否则训练端可能采用错误默认值。
    if value not in TRAINING_MODES:
        raise ValueError(f"unsupported training mode: {mode}")

    # ------------------------------- 返回规范值 -------------------------------

    # 返回值一定属于 TRAINING_MODES。
    return value


def resolved_training_validity(
    session: Mapping[str, Any], step_index: int
) -> dict[str, Any]:
    # index 是待查询的真实 step 下标。
    index = int(step_index)

    # ------------------------------- 查询单帧最高优先级覆盖 -------------------------------
    # frame override 的优先级高于所有区间，key 使用 JSON 十进制字符串。
    overrides = session.get("frame_training_overrides", {})
    override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
    if isinstance(override, Mapping):
        # 损坏旧数据回退 include，避免审核界面把未知值误显示成已排除。
        try:
            mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))
        except ValueError:
            mode = TRAINING_MODE_INCLUDE

        # 单帧排除只关闭 loss；该帧仍留在历史上下文中维持动作时序。
        return {
            "mode": mode,
            "source": "frame_override",
            "label": "单帧覆盖",
            "exclude_from_loss": mode == TRAINING_MODE_EXCLUDE,
            "keep_in_context": True,
            "reason": str(override.get("reason", "")),
            "notes": str(override.get("notes", "")),
        }

    # ------------------------------- 查询后写优先区间 -------------------------------
    # training_segments 是 session.json 中的 list；直接逆序遍历，避免每次查询额外复制 tuple。
    segments = session.get("training_segments", ())
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        segments = ()

    # 较晚追加的区间优先级更高，因此从尾部查到首个命中范围后立即返回。
    for segment in reversed(segments):
        # 非对象旧数据不能参与范围判断。
        if not isinstance(segment, Mapping):
            continue

        # 非整数边界视为损坏区间并跳过，审核界面仍可打开其余有效内容。
        try:
            start = int(segment.get("start_step", 0))
            end = int(segment.get("end_step", 0))
        except (TypeError, ValueError):
            continue

        # 区间采用左闭右开语义。
        if start <= index < end:
            try:
                mode = normalize_training_mode(
                    segment.get("mode", TRAINING_MODE_INCLUDE)
                )
            except ValueError:
                mode = TRAINING_MODE_INCLUDE

            # 区间排除同样只影响 loss，不删除 observation/action 历史。
            return {
                "mode": mode,
                "source": "segment",
                "label": "区间覆盖",
                "exclude_from_loss": mode == TRAINING_MODE_EXCLUDE,
                "keep_in_context": True,
                "reason": str(segment.get("reason", "")),
                "notes": str(segment.get("notes", "")),
            }

    # 没有任何覆盖时生产默认参与 loss 并保留上下文。
    return {
        "mode": TRAINING_MODE_INCLUDE,
        "source": "default",
        "label": "默认",
        "exclude_from_loss": False,
        "keep_in_context": True,
        "reason": "",
        "notes": "",
    }


def training_exclusion_ranges(
    session: Mapping[str, Any], step_count: int
) -> list[tuple[int, int]]:
    """把区间与单帧覆盖解析为已归并的训练排除范围。"""

    # ------------------------------- 按状态边界求排除区间 -------------------------------

    # 有效性只会在 segment 起止或单帧 override 的 index/index+1 处变化，无需逐 step 扫描长录制。
    count = max(0, int(step_count))

    # 空时间轴没有排除区间。
    if count == 0:
        return []

    # 首尾始终是有效性分段边界。
    boundaries = {0, count}

    # ------------------------------- 收集区间边界 -------------------------------

    # 收集所有合法 training segment 边界。
    segments = session.get("training_segments", ())

    # 只有 JSON array 语义的序列才可遍历；字符串不能被拆成 segment。
    if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)):
        for segment in segments:
            # 损坏旧元素不参与边界计算。
            if not isinstance(segment, Mapping):
                continue

            try:
                # 起点裁剪到完整时间轴。
                start = max(0, min(count, int(segment.get("start_step", 0))))

                # 终点不早于起点且不越过时间轴末端。
                end = max(start, min(count, int(segment.get("end_step", count))))
            except (TypeError, ValueError):
                # 非整数旧边界跳过。
                continue

            # set 自动去重重叠区间的相同边界。
            boundaries.update((start, end))

    # ------------------------------- 收集单帧覆盖边界 -------------------------------

    # 单帧 override 只影响一个 step，因此加入 index 和 index+1。
    overrides = session.get("frame_training_overrides", {})

    # 覆盖表必须是 JSON object。
    if isinstance(overrides, Mapping):
        for raw_index in overrides:
            try:
                # JSON key 转回真实 Step 下标。
                index = int(raw_index)
            except (TypeError, ValueError):
                # 非整数旧 key 不影响其它覆盖。
                continue

            # 只加入完整时间轴内的单帧范围。
            if 0 <= index < count:
                boundaries.update((index, index + 1))

    # ------------------------------- 查询恒定有效性区间 -------------------------------

    # 每个相邻边界区间内有效性恒定，只需查询区间首 step。
    output: list[tuple[int, int]] = []

    # 排序后相邻元素形成完整且互不重叠的候选范围。
    ordered = sorted(boundaries)

    # strict=False 是长度差一的刻意相邻配对。
    for start, end in zip(ordered, ordered[1:], strict=False):
        # 空范围或当前范围参与训练时不加入排除结果。
        if (
            end <= start
            or not resolved_training_validity(session, start)["exclude_from_loss"]
        ):
            continue

        # 相邻排除区间直接合并，返回最简左闭右开范围。
        if output and output[-1][1] == start:
            # 扩展上一段右边界，减少画廊和进度条绘制段数。
            output[-1] = (output[-1][0], end)
        else:
            # 新建独立排除段。
            output.append((start, end))

    # ------------------------------- 返回归并范围 -------------------------------

    # 结果按起点升序、互不相交且不相邻。
    return output


def upsert_training_segment(
    session_dir: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """向会话追加一个具有最高优先级的训练有效性区间。"""

    # ------------------------------- 读取最新会话与长度 -------------------------------

    # 文件级入口先读取最新 metadata，避免基于调用方旧副本覆盖其它字段。
    session = load_recording_session(session_dir)

    # 这里只需要计数，sum(generator) 不把完整 JSONL 再复制进内存。
    step_count = sum(1 for _step in iter_recording_steps(session_dir))

    # ------------------------------- 应用并提交区间 -------------------------------

    # 纯内存函数负责统一校验和追加语义。
    segment = apply_training_segment(session, payload, step_count=step_count)

    # 一次原子写提交完整变更。
    write_recording_session_metadata(session_dir, session)
    return segment


def apply_training_segment(
    session: dict[str, Any],
    payload: Mapping[str, Any],
    *,
    step_count: int,
) -> dict[str, Any]:
    """把一个训练有效性区间追加到内存 session；较晚区间保持更高优先级。"""

    # ------------------------------- 校验左闭右开区间 -------------------------------
    start_step = int(payload["start_step"])
    end_step = int(payload["end_step"])
    if start_step < 0 or end_step <= start_step or end_step > step_count:
        raise ValueError("training range must satisfy 0 <= start < end <= step_count")

    # mode 只允许 include/exclude，不能把拼写错误静默写进训练协议。
    mode = normalize_training_mode(payload.get("mode", TRAINING_MODE_INCLUDE))

    # ------------------------------- 追加最高优先级区间 -------------------------------
    raw_existing = session.get("training_segments", [])
    if not isinstance(raw_existing, Sequence) or isinstance(raw_existing, (str, bytes)):
        raise ValueError("training_segments must be a list")
    existing = [dict(item) for item in raw_existing if isinstance(item, Mapping)]

    # resolved_training_validity 逆序查询，因此新追加区间天然覆盖较早重叠区间。
    existing.append(
        {
            "training_segment_id": "",
            "start_step": start_step,
            "end_step": end_step,
            "mode": mode,
            "reason": str(payload.get("reason", "")),
            "notes": str(payload.get("notes", "")),
        }
    )

    # 重新编号只整理持久化 ID，不改变区间顺序和“最后写入优先”语义。
    session["training_segments"] = _renumber_training_ranges(existing)
    return session["training_segments"][-1]


def remove_training_ranges(
    session_dir: Path, ranges: Sequence[tuple[int, int]]
) -> None:
    """从会话中删除一个或多个训练有效性区间片段。"""

    # ------------------------------- 跳过空删除请求 -------------------------------

    # 没有删除区间时避免无意义读取和重写 session.json。
    if not ranges:
        return

    # ------------------------------- 裁剪并提交最新会话 -------------------------------

    # 文件级入口读取最新 session，再调用纯内存区间裁剪。
    session = load_recording_session(session_dir)

    # 纯内存函数同时裁剪区间和落入范围内的单帧覆盖。
    remove_training_ranges_from_session(session, ranges)

    # 整个修改作为一次 metadata 事务提交。
    write_recording_session_metadata(session_dir, session)


def remove_training_ranges_from_session(
    session: dict[str, Any],
    ranges: Sequence[tuple[int, int]],
) -> None:
    """从内存 session 中裁掉训练区间和对应单帧覆盖。"""

    # 空范围不改变 session。
    if not ranges:
        return

    # ------------------------------- 规范化删除范围 -------------------------------

    # normalized_ranges 保存整数左闭右开区间。
    normalized_ranges: list[tuple[int, int]] = []

    # 逐个校验调用方范围。
    for raw_start, raw_end in ranges:
        # 统一转换成整数 Step 下标。
        start = int(raw_start)
        end = int(raw_end)

        # 删除范围必须非空且不越过负下标。
        if start < 0 or end <= start:
            raise ValueError("removed training range must satisfy 0 <= start < end")

        # 保存合法区间。
        normalized_ranges.append((start, end))

    # 排序并合并相交/相邻范围，后续切割每个 segment 时不重复处理相同区域。
    normalized_ranges.sort()

    # merged_ranges 是最简删除范围。
    merged_ranges: list[tuple[int, int]] = []

    for start, end in normalized_ranges:
        # 与上一删除范围相交或相邻时合并。
        if merged_ranges and start <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
        else:
            # 不连续范围独立追加。
            merged_ranges.append((start, end))

    # ------------------------------- 切割 training segments -------------------------------

    # output 收集删除后仍保留的区间碎片。
    output = []

    # 每个原 segment 独立减去全部删除范围。
    for segment in session.get("training_segments", []):
        # remaining 初始包含完整原区间。
        remaining = [(int(segment["start_step"]), int(segment["end_step"]))]

        # 逐个删除已归并范围。
        for remove_start, remove_end in merged_ranges:
            # next_remaining 收集本轮删除后的碎片。
            next_remaining: list[tuple[int, int]] = []

            for start, end in remaining:
                # 完全不相交时原样保留。
                if end <= remove_start or start >= remove_end:
                    next_remaining.append((start, end))
                    continue

                # 删除范围右侧之前仍有左片段。
                if start < remove_start:
                    next_remaining.append((start, remove_start))

                # 删除范围左侧之后仍有右片段。
                if remove_end < end:
                    next_remaining.append((remove_end, end))

            # 下一删除范围继续作用于本轮剩余碎片。
            remaining = next_remaining

        # 全部删除范围处理完后发布剩余碎片。
        for start, end in remaining:
            # 防御性跳过空碎片。
            if end <= start:
                continue

            # 保留原 segment 模式/原因，只替换边界。
            output.append({**segment, "start_step": start, "end_step": end})

    # ------------------------------- 清理单帧覆盖 -------------------------------

    # 非对象旧覆盖字段按空表修复。
    raw_overrides = session.get("frame_training_overrides", {})
    overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

    # list 固化 key，允许循环内删除原字典元素。
    for key in list(overrides):
        try:
            # 覆盖 key 转换为真实 Step 下标。
            index = int(key)
        except (TypeError, ValueError):
            # 损坏旧 key 保留，统一 schema 校验会在提交时处理。
            continue

        # 落入任一删除范围的单帧覆盖同时移除。
        if any(start <= index < end for start, end in merged_ranges):
            overrides.pop(key, None)

    # 重新编号并把两个字段作为同一个内存事务发布。
    session["training_segments"] = _renumber_training_ranges(output)
    session["frame_training_overrides"] = overrides


def set_frame_training_override(
    session_dir: Path, step_index: int, override: Mapping[str, Any]
) -> None:
    # ------------------------------- 规范并写入单帧训练覆盖 -------------------------------
    # mode 先执行协议校验，非法值不能进入内存 session。
    mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))

    # 读取最新 metadata，并复制覆盖表以保持嵌套对象更新边界清晰。
    session = load_recording_session(session_dir)
    overrides = dict(session.get("frame_training_overrides", {}))

    # normalized_override 只保留训练协议字段，避免 GUI 临时字段泄漏到 session.json。
    normalized_override = {
        "mode": mode,
        "reason": str(override.get("reason", "")),
        "notes": str(override.get("notes", "")),
    }

    # 相同覆盖不重写文件，也不无意义推进 updated_at。
    key = str(int(step_index))
    if overrides.get(key) == normalized_override:
        return

    # 单帧 key 固定使用十进制 step 字符串。
    overrides[key] = normalized_override
    session["frame_training_overrides"] = overrides

    # 原子提交完整 metadata。
    write_recording_session_metadata(session_dir, session)


def clear_frame_training_override(session_dir: Path, step_index: int) -> None:
    """删除指定 step 的单帧训练有效性覆盖。"""

    # ------------------------------- 读取最新覆盖表 -------------------------------

    # 读取最新单帧覆盖表。
    session = load_recording_session(session_dir)

    # 复制后修改，避免直接变更 load_recording_session 返回的嵌套对象。
    overrides = dict(session.get("frame_training_overrides", {}))

    # ------------------------------- 幂等删除目标 Step -------------------------------

    # 不存在的覆盖按幂等删除处理，保持文件版本不变。
    key = str(int(step_index))

    if key not in overrides:
        return

    # 删除实际存在的 step 覆盖。
    overrides.pop(key)
    session["frame_training_overrides"] = overrides

    # ------------------------------- 原子提交元数据 -------------------------------

    # 原子提交修改后的 metadata。
    write_recording_session_metadata(session_dir, session)


def training_action_space_from_session(session: Mapping[str, Any]) -> str:
    """读取会话训练动作坐标空间，并对损坏旧值使用生产默认值。"""

    # ------------------------------- 读取 Training 配置 -------------------------------

    # training 不是对象时使用当前稳定生产默认值。
    training = session.get("training", {})

    if not isinstance(training, Mapping):
        return "absolute_pointer"

    # ------------------------------- 约束动作空间协议 -------------------------------

    # 只接受训练编码器已实现的两种坐标空间；损坏旧值回退绝对坐标。
    value = str(training.get("action_space", "absolute_pointer"))

    return (
        value if value in ("absolute_pointer", "relative_mouse") else "absolute_pointer"
    )


def write_training_action_space(session_dir: Path, action_space: str) -> None:
    """更新会话训练动作坐标空间。"""

    # ------------------------------- 校验动作空间 -------------------------------

    # action_space 必须与训练 action 编码器支持集合一致。
    if action_space not in ("absolute_pointer", "relative_mouse"):
        raise ValueError(f"unsupported action space: {action_space}")

    # ------------------------------- 合并最新 Training 配置 -------------------------------

    # 从磁盘读取最新 session，避免覆盖其它标注字段。
    session = load_recording_session(session_dir)

    # training 不是对象时从空配置开始修复。
    training = (
        dict(session.get("training", {}))
        if isinstance(session.get("training", {}), Mapping)
        else {}
    )

    # 当前值已经一致时不重写 session.json。
    if training.get("action_space", "absolute_pointer") == action_space:
        return

    # ------------------------------- 原子提交配置 -------------------------------

    # 只替换 action_space，保留 training 对象中的其它配置。
    training["action_space"] = action_space
    session["training"] = training

    # 使用目录锁、版本校验和原子 replace 提交。
    write_recording_session_metadata(session_dir, session)


def _empty_task_segment(
    start_step: int,
    end_step: int,
    index: int,
) -> dict[str, Any]:
    """构造一个覆盖未标注时间轴区域的空任务段。"""

    # ------------------------------- 构造标准任务字段 -------------------------------

    # 空段覆盖没有人工任务文本的时间轴区域，仍使用正式 task segment 字段结构。
    return {
        # task_id 在 _renumber_task_ranges 中按最终顺序生成。
        "task_id": "",
        # 任务范围采用左闭右开 step 下标。
        "start_step": int(start_step),
        "end_step": int(end_step),
        # 空文本表示该区间尚未标注任务说明。
        "user_instruction": "",
        # 派生空段不是录制中的开放任务，默认使用已封口状态。
        "status": "achieved",
        # index 让连续空段也能从稳定调色板取得不同颜色。
        "color": TASK_COLORS[index % len(TASK_COLORS)],
        # 空段默认没有人工备注。
        "notes": "",
    }


def _renumber_task_ranges(
    ranges: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """按当前时间轴顺序规范任务字段并重新生成连续 ID。"""

    # ------------------------------- 初始化规范结果 -------------------------------

    # output 保存最终持久化顺序；相邻颜色修复需要读取上一条结果。
    output: list[dict[str, Any]] = []

    # ------------------------------- 逐段规范字段 -------------------------------

    # task ID 从 1 开始连续编号，删除/合并边界后不保留失效旧编号。
    for index, item in enumerate(ranges, start=1):
        # 复制输入，调用方的编辑列表不会被规范化过程原地修改。
        segment = dict(item)
        segment["task_id"] = f"task_{index:06d}"

        # UI 派生区间都必须有明确整数边界；active 段在进入编辑前已由界面禁止提交。
        segment["start_step"] = int(segment["start_step"])
        segment["end_step"] = int(segment["end_step"])

        # 状态缺省时按已完成区间处理。
        segment["status"] = str(segment.get("status", "achieved"))

        # 缺失颜色按当前编号选择，保证重载后视觉稳定。
        color = str(segment.get("color") or TASK_COLORS[(index - 1) % len(TASK_COLORS)])

        # 相邻任务使用同色会让进度条边界不可辨；只在发生冲突时换色。
        if output and color.upper() == str(output[-1].get("color", "")).upper():
            color = choose_task_color(avoid={color}, preferred_index=index - 1)
        segment["color"] = color

        # 文本字段统一成字符串，随后由 session schema 做最终结构校验。
        segment["user_instruction"] = str(segment.get("user_instruction", ""))
        segment["notes"] = str(segment.get("notes", ""))

        # 当前规范段加入结果，成为下一段颜色比较基准。
        output.append(segment)

    # ------------------------------- 返回规范任务段 -------------------------------

    return output


def _renumber_training_ranges(
    ranges: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """保持后写优先顺序并重新生成训练区间 ID。"""

    # ------------------------------- 初始化规范结果 -------------------------------

    # output 保留输入顺序；训练有效性采用“后写区间优先”，不能在此排序。
    output: list[dict[str, Any]] = []

    # ------------------------------- 逐段规范字段 -------------------------------

    # 每个输入先复制为 dict，再按当前顺序生成稳定显示 ID。
    for index, item in enumerate((dict(value) for value in ranges), start=1):
        # 损坏旧模式回退 include，避免审核端保存时继续传播未知值。
        try:
            item["mode"] = normalize_training_mode(
                item.get("mode", TRAINING_MODE_INCLUDE)
            )
        except ValueError:
            item["mode"] = TRAINING_MODE_INCLUDE

        # ID 仅用于标注界面定位，不改变后写优先语义。
        item["training_segment_id"] = f"trainseg_{index:06d}"

        # 范围统一为左闭右开的整数 step 下标。
        item["start_step"] = int(item["start_step"])
        item["end_step"] = int(item["end_step"])

        # reason/notes 始终保持可序列化文本字段。
        item["reason"] = str(item.get("reason", ""))
        item["notes"] = str(item.get("notes", ""))

        # 保留输入顺序加入结果，供逆序查询实现“后写优先”。
        output.append(item)

    # ------------------------------- 返回规范训练区间 -------------------------------

    return output


def _join_notes(left: str, right: str) -> str:
    # 合并任务边界时去掉两侧空白，并跳过空备注。
    parts = [part.strip() for part in (left, right) if str(part).strip()]

    # 每段备注独占一行，避免直接拼接后失去原边界。
    return "\n".join(parts)


def write_recording_session_metadata(
    session_dir: Path, session: Mapping[str, Any]
) -> None:
    """在目录独占锁内校验并原子替换 session.json。"""

    # ------------------------------- 构造并校验待提交元数据 -------------------------------

    # 深拷贝隔离调用方正在展示的对象；写盘失败时界面不会提前获得未提交的 updated_at。
    serialized_session = copy.deepcopy(dict(session))

    # session_metadata 是顶层 session 版本对象。
    session_metadata = serialized_session.get("session")

    # 缺失版本对象无法执行乐观并发提交。
    if not isinstance(session_metadata, dict):
        raise ValueError("recording session metadata must be an object")

    # expected_updated_at 是调用方读取 session.json 时观察到的版本，持锁后用于阻止旧窗口覆盖新标注。
    expected_updated_at = session_metadata.get("updated_at")

    # 客户端标注修改与录制器自身写入使用同一 updated_at 语义；版本必须严格晚于调用方观察值。
    session_metadata["updated_at"] = next_session_metadata_updated_at(
        expected_updated_at
    )

    # schema 校验必须先于临时文件创建，非法任务段或覆盖表不能替换正式 session.json。
    validate_session_payload(serialized_session)

    # ------------------------------- 独占并提交元数据事务 -------------------------------
    # 锁持续到 replace 完成，录制进程不能在客户端准备好的旧 metadata 上继续写 task/pause 状态。
    root = Path(session_dir)

    try:
        # 客户端编辑器与录制进程共享同一目录排他锁。
        with recording_output_lock(root, kind="guipilot-session-metadata-editor"):
            # 锁取得后重读当前版本；另一个编辑器若已先提交，当前旧快照必须报冲突而不是覆盖它。
            persisted_session = load_recording_session(root)
            persisted_metadata = persisted_session.get("session")
            persisted_updated_at = (
                persisted_metadata.get("updated_at")
                if isinstance(persisted_metadata, Mapping)
                else None
            )

            # 磁盘版本变化表示其它窗口已先提交。
            if persisted_updated_at != expected_updated_at:
                raise RuntimeError(
                    f"录制元数据已被其它窗口修改，请重新载入后再保存：{root}"
                )

            # 调用方持锁时执行同目录临时文件原子替换。
            write_recording_session_metadata_under_lock(root, serialized_session)
    except RecordingDirectoryLockedError as exc:
        # 统一转换成面向 GUI 的明确错误。
        raise RuntimeError(f"录制目录正在写入，停止录制后再修改：{root}") from exc

    # 正式文件替换成功后再同步调用方内存对象的更新时间。
    if isinstance(session, dict):
        # 只有可变调用方对象需要同步新版本。
        caller_metadata = session.get("session")

        if isinstance(caller_metadata, dict):
            # 正式文件替换成功后发布 updated_at。
            caller_metadata["updated_at"] = session_metadata["updated_at"]


def write_recording_session_metadata_under_lock(
    root: Path,
    serialized_session: Mapping[str, Any],
) -> None:
    """调用方持有 recording_output_lock 时写入已校验的 session metadata。"""

    # ------------------------------- 准备同目录临时文件 -------------------------------

    # session_path/temp_path 位于同一目录，Path.replace 才能保持文件系统内原子性。
    session_path = root / "session.json"
    temp_path = session_path.with_suffix(".json.tmp")

    # ------------------------------- 写入并原子替换 -------------------------------

    try:
        # 先完整写同目录临时文件，再原子替换正式 session.json。
        temp_path.write_text(
            json.dumps(serialized_session, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temp_path.replace(session_path)

    # ------------------------------- 清理临时文件 -------------------------------

    finally:
        # 序列化、写盘或 replace 失败时不遗留阻碍后续保存的临时文件。
        temp_path.unlink(missing_ok=True)
