"""实时任务标注覆盖层使用的增量会话视图与本地偏好。"""

from __future__ import annotations

import bisect
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, cast

from guipilot.capture import load_recording_session
from guipilot.capture.session_recording import TASK_PRESET_COUNT, normalize_task_presets

from .constants import DEFAULT_RECORDER_ANNOTATION_HOTKEY
from .recording_config import normalize_recorder_annotation_hotkey


# RECORDER_SETTINGS_NAME 是用户级录制器偏好文件名，不写入具体录制会话。
RECORDER_SETTINGS_NAME = "recorder_settings.json"


@dataclass(frozen=True, slots=True)
class LiveTaskSegment:
    """实时覆盖层绘制一条任务段所需的稳定字段。"""

    # task_id 是重命名和拖动边界命令使用的持久化标识。
    task_id: str

    # start_step/end_step 使用左闭右开 Step 区间；活动段的 end_step 为 None。
    start_step: int
    end_step: int | None

    # user_instruction 允许为空；空文本表示已经分段但意图留待后补。
    user_instruction: str

    # status 区分当前 active 段和已经结束的历史段。
    status: str

    # color 是历史卡片和时间轴块共用的六位颜色文本。
    color: str


@dataclass(frozen=True, slots=True)
class LiveRecordingSnapshot:
    """一次 UI 刷新可直接使用的不可变录制时间轴快照。"""

    # step_timestamps_ms 按 Step 下标保存严格递增的会话时间。
    step_timestamps_ms: tuple[int, ...]

    # frame_paths 与 Step 下标一一对应，路径已经解析为会话目录下的绝对路径。
    frame_paths: tuple[Path, ...]

    # task_segments 保留 session.json 中的真实区间，不自动填充未标注空洞。
    task_segments: tuple[LiveTaskSegment, ...]

    # 保留客户端字段名；值为录制页任务槽，不是标注页的逐帧意图列表。
    intent_text_presets: tuple[str, ...]

    # session_updated_at 用于诊断界面是否已经观察到最近一次元数据提交。
    session_updated_at: str

    @property
    def step_count(self) -> int:
        """返回当前已经提交到 steps.jsonl 的 Step 数。"""

        # 每个 timestamp 和 frame path 都对应一条完整 JSONL 记录。
        return len(self.step_timestamps_ms)

    @property
    def last_timestamp_ms(self) -> int:
        """返回最后已提交 Step 时间；空时间轴返回 0。"""

        # 新录制进程创建 session.json 后、首帧提交前可能短暂为空。
        return 0 if not self.step_timestamps_ms else self.step_timestamps_ms[-1]


@dataclass(frozen=True, slots=True)
class LiveAnnotationPreferences:
    """跨会话保留的实时标注客户端偏好。"""

    # hotkey 是呼出标注圆盘的全局 F1-F12 功能键。
    hotkey: str = DEFAULT_RECORDER_ANNOTATION_HOTKEY


class LiveRecordingSessionReader:
    """增量读取录制中的 JSONL，并仅在版本变化时重载 session.json。"""

    def __init__(
        self,
        session_dir: str | Path,
        *,
        wait_for_session_replacement: bool = False,
    ) -> None:
        # ------------------------------- 固定会话文件位置 -------------------------------

        # session_dir 是录制子进程与覆盖层共同观察的会话根目录。
        self.session_dir = Path(session_dir)

        # session_path 通过原子 replace 更新；steps_path 只在尾部追加完整 JSON 行。
        self.session_path = self.session_dir / "session.json"
        self.steps_path = self.session_dir / "steps.jsonl"

        # ------------------------------- 初始化增量读取游标 -------------------------------

        # _session_version 绑定 session.json 的 mtime/ctime/size，内容不变时不重复 JSON 解析。
        self._session_version: tuple[int, int, int] | None = None

        # _session_payload 保存最近一次通过正式 schema loader 的元数据。
        self._session_payload: dict[str, object] | None = None

        # _session_id 绑定当前时间轴身份；覆盖重建后即使文件大小相同也必须清空旧增量游标。
        self._session_id: str | None = None

        # 覆盖模式的浮层可能早于子进程启动，此时必须跳过目录里仍存在的旧 session.json。
        self._waiting_for_session_replacement = bool(
            wait_for_session_replacement and self.session_path.is_file()
        )

        # _replaced_session_id 保存启动时旧会话身份；读取失败时退回文件版本判断。
        self._replaced_session_id: str | None = None

        # _replaced_session_version 用于损坏旧元数据无法读取 session_id 时识别文件是否已经重建。
        self._replaced_session_version: tuple[int, int, int] | None = None

        # 删除旧文件是覆盖事务的明确边界；观察到缺失后，下一份完整 session 可直接作为新会话。
        self._replacement_path_was_missing = False

        if self._waiting_for_session_replacement:
            # 启动快照只用于阻止旧会话进入 UI，不会成为后续增量读取状态。
            initial_stat = self.session_path.stat()
            self._replaced_session_version = (
                int(initial_stat.st_mtime_ns),
                int(initial_stat.st_ctime_ns),
                int(initial_stat.st_size),
            )

            try:
                # 正式 loader 保证只有完整协议中的 session_id 才参与身份判断。
                initial_payload = load_recording_session(self.session_dir)
                initial_session = require_mapping(
                    initial_payload.get("session"),
                    field_name="session",
                )
                initial_session_id = initial_session.get("session_id")

                if isinstance(initial_session_id, str) and initial_session_id.strip():
                    self._replaced_session_id = initial_session_id.strip()
            except (OSError, ValueError, json.JSONDecodeError):
                # 覆盖本来就会删除旧会话；旧文件损坏不能阻止新录制启动。
                pass

        # _steps_offset 只推进到最后一个完整换行，半行会留给下一轮重新读取。
        self._steps_offset = 0

        # 两个列表按 Step 下标增长，录制时长增加不会触发旧行重解析。
        self._step_timestamps_ms: list[int] = []
        self._frame_paths: list[Path] = []

    def refresh(self) -> LiveRecordingSnapshot | None:
        """读取本轮新增数据；session.json 尚未创建时返回 None。"""

        # ------------------------------- 刷新 Session 元数据 -------------------------------

        # 控制窗可能先于录制子进程创建，短暂缺失 session.json 属于正常启动状态。
        if not self.session_path.is_file():
            # 覆盖子进程删除旧元数据后，记住这次明确的事务边界。
            if self._waiting_for_session_replacement:
                self._replacement_path_was_missing = True
            return None

        # stat 版本识别 Writer 的原子 replace；ctime 进一步区分同刻同尺寸的文件重建。
        session_stat = self.session_path.stat()
        session_version = (
            int(session_stat.st_mtime_ns),
            int(session_stat.st_ctime_ns),
            int(session_stat.st_size),
        )

        # 旧元数据损坏时无法取得 session_id；文件仍是启动快照则继续等待覆盖子进程。
        if (
            self._waiting_for_session_replacement
            and self._replaced_session_id is None
            and not self._replacement_path_was_missing
            and session_version == self._replaced_session_version
        ):
            return None

        # 等待覆盖期间每次都读取身份，避免新旧文件恰好具有相同 mtime/size 时继续使用旧缓存。
        if (
            self._waiting_for_session_replacement
            or session_version != self._session_version
        ):
            loaded_session = load_recording_session(self.session_dir)
            self._session_payload = cast(dict[str, object], loaded_session)
            self._session_version = session_version

        # loader 成功后 payload 必然存在；该防御只覆盖未来重构破坏初始化顺序的情况。
        if self._session_payload is None:
            raise RuntimeError("live recording session metadata was not loaded")

        # ------------------------------- 识别会话覆盖边界 -------------------------------

        # session_id 是同一目录内区分续录与覆盖重建的稳定身份。
        session_metadata = require_mapping(
            self._session_payload.get("session"),
            field_name="session",
        )
        session_id_value = session_metadata.get("session_id")

        if not isinstance(session_id_value, str) or not session_id_value.strip():
            raise ValueError("live recording session_id must be a non-empty string")

        # 去除首尾空白后用于后续刷新比较。
        session_id = session_id_value.strip()

        if self._waiting_for_session_replacement:
            # 有合法旧 session_id 时必须等身份变化；否则至少要求原子文件版本发生变化。
            still_old_session = (
                session_id == self._replaced_session_id
                if self._replaced_session_id is not None
                else (
                    not self._replacement_path_was_missing
                    and session_version == self._replaced_session_version
                )
            )

            if still_old_session:
                return None

            # 新会话已经发布，后续刷新恢复普通增量读取并从第 0 行开始。
            self._waiting_for_session_replacement = False
            self._replaced_session_id = None
            self._replaced_session_version = None
            self._replacement_path_was_missing = False
            self._reset_step_cursor()

        # session_id 改变表示同一目录被覆盖重建；旧 Step 缓存绝不能拼接到新文件。
        if self._session_id is not None and session_id != self._session_id:
            self._reset_step_cursor()

        # 发布本轮已确认的会话身份。
        self._session_id = session_id

        # ------------------------------- 增量读取完整 Step 行 -------------------------------

        self._read_appended_steps()

        # ------------------------------- 构造不可变 UI 快照 -------------------------------

        task_segments = parse_live_task_segments(self._session_payload)
        intent_presets = parse_live_intent_presets(self._session_payload)
        # 返回 tuple 副本，下一次 refresh 追加列表时不会改变正在绘制的当前快照。
        return LiveRecordingSnapshot(
            step_timestamps_ms=tuple(self._step_timestamps_ms),
            frame_paths=tuple(self._frame_paths),
            task_segments=task_segments,
            intent_text_presets=intent_presets,
            session_updated_at=str(session_metadata.get("updated_at", "")),
        )

    def _read_appended_steps(self) -> None:
        """从上次完整换行之后解析新增 Step，不读取正在追加的半行。"""

        # ------------------------------- 处理尚无 Step 的启动状态 -------------------------------

        # 首帧提交前 steps.jsonl 可以不存在。
        if not self.steps_path.is_file():
            return

        # 文件缩短表示覆盖录制或目录被替换，旧增量游标必须整体重置。
        current_size = int(self.steps_path.stat().st_size)
        if current_size < self._steps_offset:
            self._reset_step_cursor()

        # 没有新增字节时直接返回。
        if current_size == self._steps_offset:
            return

        # ------------------------------- 读取新增完整字节区间 -------------------------------

        with self.steps_path.open("rb") as handle:
            # seek 使用字节偏移，UTF-8 中文字段不会造成文本模式 tell/seek 歧义。
            handle.seek(self._steps_offset)
            appended = handle.read()

        # Writer 每次以换行作为提交边界；最后没有换行的字节暂不解析。
        complete_length = appended.rfind(b"\n") + 1
        if complete_length <= 0:
            return

        # 只推进已确认完整的字节范围。
        complete_payload = appended[:complete_length]
        self._steps_offset += complete_length

        # ------------------------------- 解析并校验追加顺序 -------------------------------

        for raw_line in complete_payload.splitlines():
            # 空行不属于规范 writer 输出；忽略它可避免人工尾部换行破坏实时控制窗。
            if not raw_line.strip():
                continue

            decoded = json.loads(raw_line.decode("utf-8"))
            step = require_mapping(decoded, field_name="step")
            step_index = require_int(step.get("step_index"), field_name="step_index")
            timestamp_ms = require_int(
                step.get("timestamp_ms"),
                field_name="timestamp_ms",
            )

            # 增量列表必须与 JSONL 下标严格连续；错位时继续绘制会让任务边界命中错误帧。
            if step_index != len(self._step_timestamps_ms):
                raise ValueError(
                    "live recording step index is out of order: "
                    f"expected={len(self._step_timestamps_ms)} actual={step_index}"
                )

            # frame.path 是相对会话根目录的原始 PNG 路径。
            frame = require_mapping(step.get("frame"), field_name="frame")
            frame_path = frame.get("path")
            if not isinstance(frame_path, str) or not frame_path.strip():
                raise ValueError("live recording frame.path must be a non-empty string")

            self._step_timestamps_ms.append(timestamp_ms)
            self._frame_paths.append(self.session_dir / Path(frame_path))

    def _reset_step_cursor(self) -> None:
        """清空仅属于上一份 steps.jsonl 的增量读取状态。"""

        # ------------------------------- 重置字节游标 -------------------------------

        # 新时间轴必须从第 0 字节重新读取，不能沿用旧文件尾部偏移。
        self._steps_offset = 0

        # ------------------------------- 清空派生列表 -------------------------------

        # 时间戳和帧路径都按 Step 下标排列，覆盖后必须与新 JSONL 一起归零。
        self._step_timestamps_ms.clear()
        self._frame_paths.clear()


def parse_live_task_segments(
    session: Mapping[str, object],
) -> tuple[LiveTaskSegment, ...]:
    """把已校验 session task_segments 转成覆盖层专用不可变对象。"""

    # ------------------------------- 读取任务列表 -------------------------------

    raw_segments = session.get("task_segments")
    if not isinstance(raw_segments, list):
        raise ValueError("live recording task_segments must be a list")

    # ------------------------------- 复制绘制字段 -------------------------------

    segments: list[LiveTaskSegment] = []
    for raw_segment in raw_segments:
        segment = require_mapping(raw_segment, field_name="task segment")
        end_step = segment.get("end_step")
        if end_step is not None:
            end_step = require_int(end_step, field_name="task end_step")

        segments.append(
            LiveTaskSegment(
                task_id=require_text(segment.get("task_id"), "task_id"),
                start_step=require_int(
                    segment.get("start_step"),
                    field_name="task start_step",
                ),
                end_step=end_step,
                user_instruction=require_text(
                    segment.get("user_instruction"),
                    "task user_instruction",
                    allow_empty=True,
                ),
                status=require_text(segment.get("status"), "task status"),
                color=require_text(
                    segment.get("color", ""),
                    "task color",
                    allow_empty=True,
                ),
            )
        )

    # session loader 已保证排序；tuple 防止渲染代码意外改变协议数据。
    return tuple(segments)


def parse_live_intent_presets(
    session: Mapping[str, object],
) -> tuple[str, ...]:
    """按固定槽位读取快捷任务；仅旧素材缺少独立槽时回读前四个意图。"""

    # ------------------------------- 读取显式预设 -------------------------------

    annotation = session.get("annotation", {})
    annotation_mapping = annotation if isinstance(annotation, Mapping) else {}
    if "task_presets" in annotation_mapping:
        return normalize_task_presets(annotation_mapping["task_presets"])

    # 旧会话的兼容读取不回写原数据，且不将旧任务历史当成预设。
    raw_presets = annotation_mapping.get("intent_text_presets", [])

    # output/seen 保留用户顺序并稳定去重。
    output: list[str] = []
    seen: set[str] = set()

    if isinstance(raw_presets, list):
        for raw_value in raw_presets:
            if not isinstance(raw_value, str):
                continue
            value = raw_value.strip()
            if value and value not in seen:
                seen.add(value)
                output.append(value)

    # 圆盘和左侧快捷栏固定显示四个槽；历史任务不会悄悄改写用户维护的快捷列表。
    return tuple(output[:TASK_PRESET_COUNT])


def task_boundary_timestamp_ms(
    timestamps_ms: tuple[int, ...],
    boundary_step: int,
    *,
    live_end_ms: int,
) -> int:
    """把左闭右开 Step 边界映射到录制时间轴毫秒坐标。"""

    # ------------------------------- 处理时间轴端点 -------------------------------

    # Step 0 是录制时间轴起点；首帧 timestamp 通常同样为 0。
    if boundary_step <= 0:
        return 0 if not timestamps_ms else int(timestamps_ms[0])

    # 中间边界使用右侧 Step 的时间戳，和 [start_step, end_step) 语义一致。
    if boundary_step < len(timestamps_ms):
        return int(timestamps_ms[boundary_step])

    # step_count 边界代表当前录制尾部；无输入期间由 UI 的 live clock 继续向前。
    return max(
        int(live_end_ms),
        0 if not timestamps_ms else int(timestamps_ms[-1]),
    )


def nearest_task_boundary_step(
    timestamps_ms: tuple[int, ...],
    target_timestamp_ms: int,
    *,
    live_end_ms: int,
) -> int:
    """把拖动后的时间位置吸附到最近已提交 Step 边界。"""

    # ------------------------------- 处理空时间轴 -------------------------------

    if not timestamps_ms:
        return 0

    # ------------------------------- 查找相邻候选 -------------------------------

    target = max(0, int(target_timestamp_ms))
    insertion = bisect.bisect_left(timestamps_ms, target)

    # 超过最后 Step 时间后，当前 step_count 边界也是合法候选。
    candidates = {max(0, insertion - 1), min(len(timestamps_ms) - 1, insertion)}
    candidates.add(len(timestamps_ms))

    # 使用统一边界映射计算距离；相同距离优先较早边界，拖动结果保持稳定。
    return min(
        candidates,
        key=lambda step: (
            abs(
                task_boundary_timestamp_ms(
                    timestamps_ms,
                    step,
                    live_end_ms=live_end_ms,
                )
                - target
            ),
            step,
        ),
    )


def format_live_duration(timestamp_ms: int) -> str:
    """把录制毫秒坐标格式化为紧凑的 MM:SS 或 HH:MM:SS。"""

    # ------------------------------- 拆分非负时长 -------------------------------

    total_seconds = max(0, int(timestamp_ms)) // 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    # 一小时以内保持更紧凑的 MM:SS；长录制显式显示小时。
    if hours <= 0:
        return f"{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_live_precise_duration(timestamp_ms: int) -> str:
    """把录制毫秒坐标格式化为带三位毫秒的紧凑时间。"""

    # 基础时长沿用统一 MM:SS/HH:MM:SS 规则，末尾只追加毫秒余数。
    value = max(0, int(timestamp_ms))
    return f"{format_live_duration(value)}.{value % 1000:03d}"


def recorder_settings_path() -> Path:
    """返回当前用户的录制器偏好文件路径。"""

    # ------------------------------- 读取用户配置根目录 -------------------------------

    # APPDATA 在 Windows 上通常指向当前用户的 Roaming 配置目录，例如 AppData\Roaming。
    app_data = os.environ.get("APPDATA")

    # Windows 正常环境把 GuiPilot 配置放进 APPDATA，用户切换后会自然隔离各自偏好。
    if app_data:
        settings_root = Path(app_data) / "GuiPilot"

    # 非 Windows 或 APPDATA 缺失时，回退到用户主目录下的隐藏配置目录。
    else:
        settings_root = Path.home() / ".guipilot"

    # ------------------------------- 组成最终文件路径 -------------------------------

    # RECORDER_SETTINGS_NAME 当前为 recorder_settings.json；这里只返回路径，不创建目录或文件。
    return settings_root / RECORDER_SETTINGS_NAME


def load_live_annotation_preferences(
    path: str | Path | None = None,
) -> LiveAnnotationPreferences:
    """读取用户级实时标注偏好；缺失或损坏时回退安全默认值。"""

    # ------------------------------- 读取可选配置文件 -------------------------------

    resolved = recorder_settings_path() if path is None else Path(path)
    if not resolved.is_file():
        return LiveAnnotationPreferences()

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        mapping = require_mapping(payload, field_name="recorder settings")
        hotkey = normalize_recorder_annotation_hotkey(
            mapping.get("annotation_hotkey", DEFAULT_RECORDER_ANNOTATION_HOTKEY)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        # 偏好文件不是录制数据；损坏时不应阻止用户启动工作台。
        return LiveAnnotationPreferences()

    return LiveAnnotationPreferences(hotkey=hotkey)


def save_live_annotation_preferences(
    preferences: LiveAnnotationPreferences,
    path: str | Path | None = None,
) -> None:
    """通过同目录原子替换保存用户级实时标注偏好。"""

    # ------------------------------- 校验并构造输出 -------------------------------

    hotkey = normalize_recorder_annotation_hotkey(preferences.hotkey)
    resolved = recorder_settings_path() if path is None else Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    # 临时文件使用唯一后缀，同一用户偶发启动两个工作台时不会互相覆盖未完成写入。
    temporary = resolved.with_name(f"{resolved.name}.{uuid.uuid4().hex}.tmp")

    try:
        # 当前偏好协议只保存真正跨会话的快捷键设置。
        temporary.write_text(
            json.dumps(
                {"annotation_hotkey": hotkey},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # replace 在同一目录内发布完整 JSON，客户端不会读到半个文件。
        temporary.replace(resolved)
    finally:
        # 写入或 replace 失败时清理未发布的临时文件。
        temporary.unlink(missing_ok=True)


def require_mapping(value: object, *, field_name: str) -> Mapping[str, object]:
    """返回字符串键 Mapping，类型不符时给出带字段名的错误。"""

    if not isinstance(value, Mapping):
        raise ValueError(f"live recording {field_name} must be an object")
    return cast(Mapping[str, object], value)


def require_int(value: object, *, field_name: str) -> int:
    """读取不接受 bool 的 JSON integer。"""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"live recording {field_name} must be an integer")
    return value


def require_text(
    value: object,
    field_name: str,
    *,
    allow_empty: bool = False,
) -> str:
    """读取 JSON string，并按字段语义决定是否允许空文本。"""

    if not isinstance(value, str):
        raise ValueError(f"live recording {field_name} must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"live recording {field_name} cannot be empty")
    return value
