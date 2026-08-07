from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from guipilot.capture.input_state import GuiInputSnapshot

# RECORDING_SESSION_SCHEMA/VERSION 固定录制 session.json 的格式标识。
RECORDING_SESSION_SCHEMA = "guipilot.recording_session"
RECORDING_SESSION_VERSION = 1

# fixed_interval 只用于读取旧录制；新生产录制使用输入边缘驱动，不再按固定周期生成帧。
RECORDING_CAPTURE_MODE_FIXED_INTERVAL = "fixed_interval"
RECORDING_CAPTURE_MODE_INPUT_EVENTS = "input_events"
RECORDING_CAPTURE_MODES = frozenset(
    {
        RECORDING_CAPTURE_MODE_FIXED_INTERVAL,
        RECORDING_CAPTURE_MODE_INPUT_EVENTS,
    }
)

# 默认文件/目录名，训练和客户端都按这些名字读取录制产物。
DEFAULT_STEPS_NAME = "steps.jsonl"
DEFAULT_SESSION_NAME = "session.json"
DEFAULT_FRAME_DIR = "frames"
DEFAULT_THUMBNAIL_DIR = "thumbnails"

# 客户端关闭时保存未提交逐帧编辑的恢复文件；它属于对应 steps.jsonl，覆盖会话时必须一起删除。
PENDING_STEP_EDITS_RECOVERY_NAME = ".guipilot-pending-step-edits.json"

# 任务段只允许这些状态；active 表示尚未结束。
TASK_STATUSES = frozenset({"active", "achieved", "failed", "aborted", "invalid"})

# 意图文本来源用于区分人工、自动、模型或导入标注。
INTENT_SOURCES = frozenset({"human", "auto", "model", "imported"})

# 录制鼠标坐标统一写入 1500x1500 参考坐标系，避免和原始窗口大小强绑定。
RECORDING_CURSOR_COORDINATE = "recording_viewport_normalized"
DEFAULT_COORDINATE_REFERENCE_WIDTH = 1500
DEFAULT_COORDINATE_REFERENCE_HEIGHT = 1500

# 滚轮增量归属于“上一帧到当前帧”区间；训练读取 target snapshot 时据此生成当前 transition。
WHEEL_DELTA_INTERVAL = "previous_step_to_current_step"

# v1 早期录制器实际也把事件写在 target snapshot，却把 interval 文本误标成了相反方向。
LEGACY_WHEEL_DELTA_INTERVAL = "current_step_to_next_step"


@dataclass(frozen=True, slots=True)
class RecordingFrameRef:
    # path 是相对 session 根目录的帧文件路径。
    path: str

    # width/height 是原始落盘帧尺寸。
    width: int
    height: int

    # format 当前固定为 png。
    format: str = "png"


@dataclass(frozen=True, slots=True)
class RecordingStep:
    # step_index 是 session 内连续递增的帧序号。
    step_index: int

    # timestamp_ms 是去除暂停时长后的录制时间戳。
    timestamp_ms: int

    # dt_ms 是本帧相对上一帧的时间间隔。
    dt_ms: int

    # frame 指向该 step 的 PNG 帧。
    frame: RecordingFrameRef

    # input_state 保存键鼠状态、鼠标坐标、滚轮和焦点信息。
    input_state: dict[str, Any]

    # assistant_intent 是人工/模型标注的意图文本，可为空。
    assistant_intent: dict[str, Any] | None = None

    # input_observation 记录输入观察策略和延迟等元数据，可为空。
    input_observation: dict[str, Any] | None = None


class RecordingStepCommitError(RuntimeError):
    """steps.jsonl 提交失败；rollback_succeeded 表示本次半写行已确认回滚。"""

    def __init__(self, message: str, *, rollback_succeeded: bool) -> None:
        # message 保留原始 I/O 错误文本，便于调用方直接展示失败原因。
        super().__init__(message)

        # rollback_succeeded=True 时 JSONL 已恢复到事务起点，帧文件可以安全删除并原位重试。
        self.rollback_succeeded = bool(rollback_succeeded)


@dataclass(frozen=True, slots=True)
class RecordingTimelineSummary:
    """Writer 在首次扫描和逐帧提交时维护的常量内存时间轴摘要。"""

    # step_count 是当前 session 已完整提交的 step 数。
    step_count: int

    # first_step/last_step 保存首尾 JSON payload；空 session 时均为 None。
    first_step: dict[str, Any] | None
    last_step: dict[str, Any] | None

    # dt_count/dt_sum_ms 只统计相邻 step 之间的真实 transition，不包含首帧固定的 dt_ms=0。
    dt_count: int
    dt_sum_ms: int

    # dt_min_ms/dt_max_ms 在不足两个 step、尚无真实 transition 时为 None。
    dt_min_ms: int | None
    dt_max_ms: int | None


class RecordingSessionWriter:
    def __init__(
            self,
            output_dir: str | Path,
            *,
            session_id: str | None = None,
            title: str = "",
            description: str = "",
            system_prompt: str | None = None,
            interval_ms: int | None = 50,
            capture_mode: str | None = None,
            source: str = "screen",
            capture_width: int | None = None,
            capture_height: int | None = None,
            capture_region: Mapping[str, int] | None = None,
            recording_viewport: Mapping[str, Any] | None = None,
            coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
            coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
            app: Mapping[str, Any] | None = None,
            keymap: Mapping[str, Any] | None = None,
            thumbnail_enabled: bool = False,
            thumbnail_max_side: int = 256,
            png_compression_level: int = 3,
            overwrite: bool = False,
            time_fn: Callable[[], float] | None = None,
            wall_time_fn: Callable[[], datetime] | None = None,
    ) -> None:
        # ------------------------------- 校验基础录制配置 -------------------------------
        # 未显式指定模式的旧调用仍按 fixed_interval 解释，保持现有 writer API 和旧测试兼容。
        resolved_capture_mode = (
            RECORDING_CAPTURE_MODE_FIXED_INTERVAL
            if capture_mode is None
            else capture_mode
        )
        if not isinstance(resolved_capture_mode, str) or resolved_capture_mode not in RECORDING_CAPTURE_MODES:
            raise ValueError(
                "capture_mode must be fixed_interval or input_events"
            )

        # 固定周期模式必须保存正整数 interval；事件模式则禁止携带容易误导消费者的周期值。
        if resolved_capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL:
            if (
                    isinstance(interval_ms, bool)
                    or not isinstance(interval_ms, Integral)
                    or interval_ms <= 0
            ):
                raise ValueError("interval_ms must be a positive integer")
        elif interval_ms is not None:
            raise ValueError("interval_ms must be None when capture_mode is input_events")

        # 缩略图最大边长同样必须是真实正整数。
        if (
                isinstance(thumbnail_max_side, bool)
                or not isinstance(thumbnail_max_side, Integral)
                or thumbnail_max_side <= 0
        ):
            raise ValueError("thumbnail_max_side must be a positive integer")

        # PNG 压缩等级是 Pillow 支持的整数闭区间 [0, 9]。
        if (
                isinstance(png_compression_level, bool)
                or not isinstance(png_compression_level, Integral)
                or not 0 <= png_compression_level <= 9
        ):
            raise ValueError("png_compression_level must be an integer in [0, 9]")

        # 两个开关必须是真实布尔值；字符串 "false" 不能通过 bool(...) 变成 True。
        if not isinstance(thumbnail_enabled, bool):
            raise ValueError("thumbnail_enabled must be a boolean")
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")

        # 可选 session_id 若显式提供，必须是非空字符串；空值不能悄悄触发自动 ID。
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise ValueError("session_id must be a non-empty string when provided")

        # session 文本字段保持原始 JSON string 类型，禁止不可逆字符串化复杂对象。
        for field_name, field_value in (
                ("title", title),
                ("description", description),
                ("source", source),
        ):
            if not isinstance(field_value, str):
                raise ValueError(f"{field_name} must be a string")
        if not source.strip():
            raise ValueError("source cannot be empty")

        # system_prompt=None 只保留给不进入训练的底层 Writer 调用；生产录制必须传入非空文本。
        if system_prompt is not None and (
                not isinstance(system_prompt, str)
                or not system_prompt.strip()
        ):
            raise ValueError("system_prompt must be a non-empty string when provided")

        # requested_system_prompt 去除首尾空白后作为会话唯一值写入或覆盖。
        requested_system_prompt = (
            None
            if system_prompt is None
            else system_prompt.strip()
        )

        # app/keymap 是写入 session.json 的对象字段，falsey list 也不能被当成空对象接受。
        if app is not None and not isinstance(app, Mapping):
            raise ValueError("app must be an object when provided")
        if keymap is not None and not isinstance(keymap, Mapping):
            raise ValueError("keymap must be an object when provided")

        # 时钟注入只允许 callable，避免初始化完成后首次计时时才以模糊 TypeError 失败。
        if time_fn is not None and not callable(time_fn):
            raise ValueError("time_fn must be callable when provided")
        if wall_time_fn is not None and not callable(wall_time_fn):
            raise ValueError("wall_time_fn must be callable when provided")

        # capture_width/height 必须成对出现并保持正整数；capture_region 存在时也不能把非法值写入元数据。
        if (capture_width is None) != (capture_height is None):
            raise ValueError("capture_width and capture_height must both be provided or both be None")
        if capture_width is not None and (
                isinstance(capture_width, bool)
                or not isinstance(capture_width, Integral)
                or capture_width <= 0
                or isinstance(capture_height, bool)
                or not isinstance(capture_height, Integral)
                or capture_height <= 0
        ):
            raise ValueError("capture_width and capture_height must be positive integers")

        # 解析 session 根目录和固定文件路径。
        self.output_dir = Path(output_dir)
        self.session_path = self.output_dir / DEFAULT_SESSION_NAME
        self.steps_path = self.output_dir / DEFAULT_STEPS_NAME
        self.frames_dir = self.output_dir / DEFAULT_FRAME_DIR
        self.thumbnails_dir = self.output_dir / DEFAULT_THUMBNAIL_DIR
        self.capture_mode = resolved_capture_mode
        self.interval_ms = (
            int(interval_ms)
            if resolved_capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL
            else None
        )

        # capture_region 是实际屏幕捕获区域。
        requested_capture_region = normalize_capture_region(capture_region)

        # recording_viewport 是用于归一化鼠标坐标的逻辑视口。
        requested_recording_viewport = normalize_recording_viewport(
            recording_viewport if recording_viewport is not None else requested_capture_region,
            fallback_width=capture_width,
            fallback_height=capture_height,
        )

        # coordinate_space 记录鼠标坐标参考系，默认 1500x1500。
        requested_coordinate_space = normalize_coordinate_space(
            {
                "reference_width": coordinate_reference_width,
                "reference_height": coordinate_reference_height,
            }
        )
        self.capture_region = requested_capture_region
        self.recording_viewport = requested_recording_viewport
        self.coordinate_space = requested_coordinate_space
        self.app = dict(app or {})

        # 缩略图和 PNG 压缩配置。
        self.thumbnail_enabled = thumbnail_enabled
        self.thumbnail_max_side = int(thumbnail_max_side)
        self.png_compression_level = int(png_compression_level)

        # time_fn 用于相对时间戳，wall_time_fn 用于 session 元数据时间。
        self._time_fn = time_fn or time.perf_counter
        self._wall_time_fn = wall_time_fn or now_local

        # 生命周期与暂停状态。
        self._closed = False
        self._pause_started_wall_time: datetime | None = None
        self._pause_started_perf: float | None = None
        self._paused_effective_ms = 0

        # 确保 session、frames、thumbnails 目录存在。
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)

        # overwrite=True 时先删除旧 session 元数据、steps、帧和缩略图缓存。
        if overwrite:
            self.clear_existing_artifacts()

        # 没有 session.json 却存在旧 JSONL/帧时，不能把孤立产物静默解释成一个新 session。
        if not self.session_path.exists() and (
                self.steps_path.exists()
                or next(self.frames_dir.glob("frame_*.png"), None) is not None
                or next(self.thumbnails_dir.glob("frame_*.png"), None) is not None
        ):
            raise FileExistsError(
                "recording output contains artifacts without session.json; "
                "restore session.json or use overwrite=True"
            )

        # 如果已有 session.json，则以 append/resume 模式打开。
        existing_session = load_json_file(self.session_path) if self.session_path.exists() else None

        # 旧 fixed_interval 会话首次由新录制器续录时，在完成时间轴扫描后迁移元数据。
        migrate_fixed_interval_to_input_events = False
        legacy_fixed_interval_ms: int | None = None

        if existing_session is None:
            # 新 session 使用规范本地时区时间作为 created_at/updated_at。
            created_at = next_session_metadata_updated_at(None, now=self._wall_time_fn())

            # _session_payload 是 session.json 的完整内存副本。
            self._session_payload = {
                "schema": RECORDING_SESSION_SCHEMA,
                "version": RECORDING_SESSION_VERSION,
                "session": {
                    "session_id": session_id or default_session_id(created_at),
                    "created_at": created_at,
                    "updated_at": created_at,
                    "title": title,
                    "description": description,
                    # 生产录制显式提供 system_prompt；底层旧调用可暂时生成不参与训练的兼容会话。
                    **(
                        {"system_prompt": requested_system_prompt}
                        if requested_system_prompt is not None
                        else {}
                    ),
                    "recorder": {
                        # capture_mode 明确说明帧由固定周期还是输入边缘产生。
                        "capture_mode": self.capture_mode,
                        # 只有旧 fixed_interval 模式存在默认周期；事件模式的 dt 完全来自相邻事件时间戳。
                        **(
                            {"interval_ms": self.interval_ms}
                            if self.interval_ms is not None
                            else {}
                        ),
                        "frame_storage": {
                            "format": "png",
                            "mode": "lossless",
                            "extension": ".png",
                            "compression_level": self.png_compression_level,
                        },
                        "thumbnail_enabled": self.thumbnail_enabled,
                        "thumbnail_max_side": self.thumbnail_max_side,
                    },
                    "capture": {
                        "source": source,
                        "width": capture_width,
                        "height": capture_height,
                        "region": self.capture_region,
                        "recording_viewport": self.recording_viewport,
                        "coordinate_space": self.coordinate_space,
                    },
                    "app": dict(self.app),
                    "keymap": dict(keymap or default_recording_keymap()),
                },
                "task_segments": [],
                "training_segments": [],
                "frame_training_overrides": {},
                "pause_segments": [],
                "steps_path": DEFAULT_STEPS_NAME,
            }
        else:
            # 旧 session 必须符合当前 schema/version。
            validate_session_payload(existing_session)
            self._session_payload = existing_session

            # ------------------------------- 校验续录配置 -------------------------------
            # append 模式不能让新截图区域与旧坐标参考系混用，否则鼠标坐标会被静默写错。
            capture_payload = self._session_payload["session"].get("capture", {})
            existing_capture_region = normalize_capture_region(capture_payload.get("region"))
            existing_recording_viewport = normalize_recording_viewport(
                capture_payload.get("recording_viewport") or existing_capture_region,
                fallback_width=capture_payload.get("width"),
                fallback_height=capture_payload.get("height"),
            )
            existing_coordinate_space = normalize_coordinate_space(capture_payload.get("coordinate_space"))

            # 允许用户在原有周期录制后继续采用事件模式；迁移边界会精确写入现有 step_count。
            existing_recorder_payload = self._session_payload["session"]["recorder"]
            existing_capture_mode = str(
                existing_recorder_payload.get(
                    "capture_mode",
                    RECORDING_CAPTURE_MODE_FIXED_INTERVAL,
                )
            )
            migrate_fixed_interval_to_input_events = (
                existing_capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL
                and self.capture_mode == RECORDING_CAPTURE_MODE_INPUT_EVENTS
            )
            if migrate_fixed_interval_to_input_events:
                legacy_fixed_interval_ms = int(existing_recorder_payload["interval_ms"])

            # 所有影响时间轴或坐标解释的字段必须与原 session 完全一致。
            validate_append_recording_configuration(
                self._session_payload,
                capture_mode=self.capture_mode,
                interval_ms=self.interval_ms,
                capture_region=requested_capture_region,
                recording_viewport=requested_recording_viewport,
                coordinate_space=requested_coordinate_space,
                existing_capture_region=existing_capture_region,
                existing_recording_viewport=existing_recording_viewport,
                existing_coordinate_space=existing_coordinate_space,
            )

            # 校验通过后继续沿用 session.json 中已经持久化的规范对象。
            self.capture_region = existing_capture_region
            self.recording_viewport = existing_recording_viewport
            self.coordinate_space = existing_coordinate_space

            # ------------------------------- 恢复既有帧输出配置 -------------------------------
            # 同一 session 的帧编码和缩略图协议必须稳定；续录构造参数不能让后半段静默采用另一套配置。
            existing_recorder = self._session_payload["session"]["recorder"]
            existing_frame_storage = existing_recorder["frame_storage"]

            # compression_level 只影响 PNG 编码耗时和文件大小，但 session.json 必须准确描述全部帧。
            self.png_compression_level = int(existing_frame_storage["compression_level"])

            # thumbnail_enabled 决定每个已提交 step 是否应有一张同名缩略图，续录必须沿用原值。
            self.thumbnail_enabled = bool(existing_recorder["thumbnail_enabled"])

            # thumbnail_max_side 与既有画廊资源尺寸保持一致，避免同目录出现两种缩略图规格。
            self.thumbnail_max_side = int(existing_recorder["thumbnail_max_side"])

        # ------------------------------- 提交会话级 System Prompt -------------------------------

        # 续录时当前 GUI 值直接覆盖旧值；历史和新增 Step 训练时都读取同一个会话字段。
        if requested_system_prompt is not None:
            self._session_payload["session"]["system_prompt"] = requested_system_prompt

        # 时间轴摘要字段由 scan_steps 初始化，后续每次成功提交 step 时 O(1) 更新。
        self._first_step_payload: dict[str, Any] | None = None
        self._last_step_payload: dict[str, Any] | None = None
        self._dt_count = 0
        self._dt_sum_ms = 0
        self._dt_min_ms: int | None = None
        self._dt_max_ms: int | None = None

        # 扫描已有 steps，确认 JSONL 尾部和帧文件一致，并取得有效 step_count。
        self._valid_step_count, self._last_timestamp_ms = self.scan_steps()

        # ------------------------------- 迁移旧固定周期录制元数据 -------------------------------
        if migrate_fixed_interval_to_input_events:
            recorder_payload = self._session_payload["session"]["recorder"]

            # capture_mode 描述后续生产录制策略；旧周期及切换位置保留为独立审计字段。
            recorder_payload["capture_mode"] = RECORDING_CAPTURE_MODE_INPUT_EVENTS
            recorder_payload["legacy_fixed_interval_ms"] = legacy_fixed_interval_ms
            recorder_payload["input_event_mode_start_step"] = self._valid_step_count
            recorder_payload.pop("interval_ms", None)

        # 崩溃可能留下尚未提交到 JSONL 的尾部 PNG 或临时文件；续录前统一清理。
        self.cleanup_uncommitted_frame_artifacts(self._valid_step_count)

        # 通过 last_timestamp_ms 反推 start_perf，使 append 后新 timestamp 连续。
        now_perf = self._time_fn()
        self._start_perf = now_perf - (self._last_timestamp_ms / 1000.0 if self._last_timestamp_ms is not None else 0.0)

        # ------------------------------- 打开提交日志并刷新 session -------------------------------
        # steps.jsonl 以 append 模式打开，write_step 每次写一行。
        self._steps_handle = self.steps_path.open("a", encoding="utf-8")

        try:
            # 初始化或刷新 session.json；失败时不能遗留打开的 JSONL 句柄。
            self.write_session()
        except BaseException:
            self._steps_handle.close()
            raise

    def __enter__(self) -> "RecordingSessionWriter":
        # 支持 with RecordingSessionWriter(...) as writer。
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # 正常退出时，关闭错误应直接报告给调用方。
        if exc is None:
            self.close()
            return

        # 主体已经失败时仍尝试释放资源，但关闭错误不能覆盖真正导致录制中止的原始异常。
        try:
            self.close()
        except BaseException as close_error:
            # Python 3.11+ 用异常注释保留次生关闭错误，调试时仍可看到完整现场。
            if hasattr(exc, "add_note"):
                exc.add_note(f"recording session close also failed: {close_error!r}")

    @property
    def step_count(self) -> int:
        # step_count 返回当前有效 JSONL step 数。
        return self._valid_step_count

    @property
    def last_timestamp_ms(self) -> int | None:
        # last_timestamp_ms 返回最后一条有效 step 的时间戳。
        return self._last_timestamp_ms

    @property
    def session_payload(self) -> dict[str, Any]:
        # 通过 JSON round-trip 返回深拷贝，避免调用方修改内部状态。
        return json.loads(json.dumps(self._session_payload, ensure_ascii=False))

    @property
    def timeline_summary(self) -> RecordingTimelineSummary:
        # 首尾 payload 通过 JSON round-trip 复制，调用方不能修改 writer 内部累计状态。
        first_step = (
            None
            if self._first_step_payload is None
            else json.loads(json.dumps(self._first_step_payload, ensure_ascii=False))
        )
        last_step = (
            None
            if self._last_step_payload is None
            else json.loads(json.dumps(self._last_step_payload, ensure_ascii=False))
        )

        # 返回不可变摘要；读取不会再次扫描 steps.jsonl。
        return RecordingTimelineSummary(
            step_count=self._valid_step_count,
            first_step=first_step,
            last_step=last_step,
            dt_count=self._dt_count,
            dt_sum_ms=self._dt_sum_ms,
            dt_min_ms=self._dt_min_ms,
            dt_max_ms=self._dt_max_ms,
        )

    def write_step(
            self,
            rgb_frame: np.ndarray,
            *,
            input_snapshot: GuiInputSnapshot | None = None,
            input_state: Mapping[str, Any] | None = None,
            assistant_intent: Mapping[str, Any] | None = None,
            input_observation: Mapping[str, Any] | None = None,
            timestamp_ms: int | None = None,
    ) -> RecordingStep:
        # 写 step 前必须确认 writer 仍处于打开状态。
        self.ensure_open()

        # 暂停期间不允许写入帧，避免时间轴包含人工停顿。
        if self._pause_started_wall_time is not None:
            raise RuntimeError("cannot write steps while recording is paused")

        # input_snapshot 和 input_state 二选一；snapshot 会被转换成规范 input_state。
        if (input_snapshot is None) == (input_state is None):
            raise ValueError("provide exactly one of input_snapshot or input_state")

        # 校验帧为 uint8 RGB，并取得当前 step_index。
        frame = validate_rgb_frame(rgb_frame)
        step_index = self._valid_step_count

        # timestamp_ms 可显式传入；否则根据 time_fn 和暂停时长计算。
        resolved_timestamp_ms = self.resolve_timestamp_ms(timestamp_ms)

        # 后续时间戳必须严格晚于已提交尾部；零间隔 transition 无法表达真实录制时序。
        if self._last_timestamp_ms is not None and resolved_timestamp_ms <= self._last_timestamp_ms:
            raise ValueError(
                "timestamp_ms must increase strictly: "
                f"timestamp={resolved_timestamp_ms} previous={self._last_timestamp_ms}"
            )

        # 第一帧 dt 为 0，后续帧取与上一帧时间戳差。
        dt_ms = 0 if self._last_timestamp_ms is None else resolved_timestamp_ms - self._last_timestamp_ms

        # ------------------------------- 规范化待提交 step -------------------------------
        # 所有可能失败的纯内存校验都必须先于 PNG 写盘，避免非法标注留下孤立帧文件。
        frame_height, frame_width, _channel_count = frame.shape

        # input_state 显式传入时直接规范化；snapshot 传入时根据录制视口生成坐标。
        if input_state is not None:
            state = normalize_recording_input_state(input_state)
        else:
            # 前面的二选一校验已经保证 snapshot 路径中 input_snapshot 不为 None。
            assert input_snapshot is not None
            state = input_state_from_snapshot(
                input_snapshot,
                frame_width=int(frame_width),
                frame_height=int(frame_height),
                capture_region=self.capture_region,
                recording_viewport=self.recording_viewport,
                coordinate_reference_width=self.coordinate_space["reference_width"],
                coordinate_reference_height=self.coordinate_space["reference_height"],
                app=self.app,
                wheel_delta={
                    "dx": int(getattr(input_snapshot, "wheel_delta_x", 0)),
                    "dy": int(getattr(input_snapshot, "wheel_delta_y", 0)),
                },
            )

        # assistant_intent/input_observation 同样在任何文件创建前完成结构校验和复制。
        normalized_assistant_intent = (
            None if assistant_intent is None else normalize_assistant_intent(assistant_intent)
        )
        normalized_input_observation = (
            None if input_observation is None else normalize_input_observation(input_observation)
        )

        # ------------------------------- 写入帧文件 -------------------------------
        # 元数据全部合法后才原子写 PNG；随后 JSONL 提交失败时由下方事务回滚文件。
        frame_ref, frame_path, thumbnail_path = self.write_frame(frame, step_index)

        # RecordingStep 是 steps.jsonl 的单行结构。
        step = RecordingStep(
            step_index=step_index,
            timestamp_ms=resolved_timestamp_ms,
            dt_ms=dt_ms,
            frame=frame_ref,
            input_state=state,
            assistant_intent=normalized_assistant_intent,
            input_observation=normalized_input_observation,
        )

        # ------------------------------- 提交 step 事务 -------------------------------
        try:
            # JSONL 成功 flush 后，这个 frame/step 才算完整提交。
            self.append_step(step)
        except RecordingStepCommitError as exc:
            # JSONL 已确认回滚时同步删除尚未提交的图片，使同一 writer 可以立刻重试当前 step_index。
            if exc.rollback_succeeded:
                for uncommitted_path in (thumbnail_path, frame_path):
                    if uncommitted_path is None:
                        continue
                    try:
                        uncommitted_path.unlink(missing_ok=True)
                    except OSError:
                        # 图片清理失败不能覆盖首要提交错误；下次启动会按 JSONL 尾部清理孤立文件。
                        pass

            # 回滚失败时保留帧文件，因为 JSONL 是否已经提交无法再由当前进程可靠判断。
            raise

        # 只有事务完整提交后才推进内存进度。
        self._valid_step_count += 1
        self._last_timestamp_ms = resolved_timestamp_ms

        # 时间轴摘要只保存首尾 payload 和 transition dt 标量，内存不会随录制时长增长。
        step_payload = step_to_dict(step)
        if self._first_step_payload is None:
            self._first_step_payload = step_payload
        self._last_step_payload = step_payload

        # 首帧的 dt_ms=0 只是时间轴原点，不是采样间隔；只有后续 step 才进入间隔统计。
        if step_index > 0:
            self._dt_count += 1
            self._dt_sum_ms += dt_ms
            self._dt_min_ms = dt_ms if self._dt_min_ms is None else min(self._dt_min_ms, dt_ms)
            self._dt_max_ms = dt_ms if self._dt_max_ms is None else max(self._dt_max_ms, dt_ms)

        # 调用方只需要已经提交到 JSONL 的结构化 Step；图片路径可由 output_dir 与 step.frame.path 直接定位。
        return step

    def start_task(self, user_instruction: str, *, color: str = "", notes: str = "") -> dict[str, Any]:
        # task segment 用于记录用户任务范围。
        self.ensure_open()

        # 任务文本必须是非空字符串；颜色和备注也保持 JSON string 类型。
        if not isinstance(user_instruction, str) or not user_instruction.strip():
            raise ValueError("user_instruction must be a non-empty string")
        if not isinstance(color, str) or not isinstance(notes, str):
            raise ValueError("task color and notes must be strings")

        # 同一时间只允许一个 active task。
        if active_task(self._session_payload["task_segments"]) is not None:
            raise ValueError("cannot start a new task while another task is active")

        # task_id 按当前记录数量生成稳定递增编号。
        task_id = next_id("task", self._session_payload["task_segments"], "task_id")
        segment = {
            "task_id": task_id,
            "start_step": self._valid_step_count,
            "end_step": None,
            "user_instruction": user_instruction.strip(),
            "status": "active",
            "color": color,
            "notes": notes,
        }

        # task 起点是当前 step_count，end_step 在 finish_task 时补齐。
        self._session_payload["task_segments"].append(segment)
        try:
            # 只有 session.json 原子替换成功后，新增 task 才算提交。
            self.write_session()
        except BaseException:
            # 持久化失败时回滚内存列表，调用方可以修复 I/O 后安全重试。
            self._session_payload["task_segments"].pop()
            raise
        return dict(segment)

    def finish_task(self, *, status: str = "achieved", notes: str | None = None) -> dict[str, Any]:
        # 结束 active task，并记录状态。
        self.ensure_open()

        # status 必须是受支持的完成状态；先检查字符串避免 list 等值触发集合 TypeError。
        if not isinstance(status, str) or status not in TASK_STATUSES - {"active"}:
            raise ValueError(f"task finish status must be one of {sorted(TASK_STATUSES - {'active'})}")

        # notes 显式提供时必须保持字符串类型。
        if notes is not None and not isinstance(notes, str):
            raise ValueError("task finish notes must be a string when provided")

        # 必须存在 active task 才能 finish。
        segment = active_task(self._session_payload["task_segments"])
        if segment is None:
            raise ValueError("no active task to finish")

        # previous_segment 保存原值，session.json 写失败时必须恢复 active task。
        previous_segment = dict(segment)

        # end_step 是当前 step_count，表示左闭右开区间结束位置。
        segment["end_step"] = self._valid_step_count
        segment["status"] = status
        if notes is not None:
            segment["notes"] = notes
        try:
            # 完整 task 结束状态通过 session.json 原子替换提交。
            self.write_session()
        except BaseException:
            # 恢复同一个 dict 对象，active_task 等现有引用仍保持有效。
            segment.clear()
            segment.update(previous_segment)
            raise
        return dict(segment)

    def pause(
            self,
            *,
            started_wall_time: datetime | None = None,
            started_perf: float | None = None,
    ) -> None:
        # pause 只记录暂停起点；重复 pause 是幂等操作。
        self.ensure_open()
        if self._pause_started_wall_time is not None:
            return

        # 显式起点必须成对传入；录制主循环用它覆盖异步写入 flush 所消耗的暂停前置时间。
        if (started_wall_time is None) != (started_perf is None):
            raise ValueError("started_wall_time and started_perf must be provided together")

        # started_wall_time 写入可读 pause metadata；默认使用 writer 自己的可注入时钟。
        resolved_wall_time = self._wall_time_fn() if started_wall_time is None else started_wall_time
        if not isinstance(resolved_wall_time, datetime):
            raise TypeError("started_wall_time must be a datetime")

        # started_perf 用单调时钟计算 duration，避免系统时间校准导致暂停时长跳变。
        resolved_perf = self._time_fn() if started_perf is None else float(started_perf)
        self._pause_started_wall_time = resolved_wall_time
        self._pause_started_perf = resolved_perf

    def resume(self) -> dict[str, Any] | None:
        # resume 结束一次暂停并把暂停时长从后续 timestamp 中扣除。
        self.ensure_open()
        if self._pause_started_wall_time is None or self._pause_started_perf is None:
            return None

        # 保存暂停起点和累计值，持久化失败时可以完整回滚并再次 resume。
        pause_started_wall_time = self._pause_started_wall_time
        pause_started_perf = self._pause_started_perf
        previous_paused_effective_ms = self._paused_effective_ms

        # 同时记录 wall time 和 perf_counter duration。
        ended_wall = self._wall_time_fn()
        duration_ms = max(0, int(round((self._time_fn() - pause_started_perf) * 1000.0)))
        self._paused_effective_ms += duration_ms

        # pause segment 用于 GUI 展示和后续审计。
        pause_id = next_id("pause", self._session_payload["pause_segments"], "pause_id")
        segment = {
            "pause_id": pause_id,
            "started_at_wall_time": pause_started_wall_time.isoformat(),
            "ended_at_wall_time": ended_wall.isoformat(),
            "duration_ms": duration_ms,
            "resume_step": self._valid_step_count,
        }
        self._session_payload["pause_segments"].append(segment)

        # 清空暂停状态并刷新 session.json。
        self._pause_started_wall_time = None
        self._pause_started_perf = None
        try:
            # pause segment、累计暂停时长和清空后的状态作为一个元数据事务提交。
            self.write_session()
        except BaseException:
            # 恢复暂停状态并移除未持久化 segment，使后续 close/resume 不会漏记该段。
            self._session_payload["pause_segments"].pop()
            self._pause_started_wall_time = pause_started_wall_time
            self._pause_started_perf = pause_started_perf
            self._paused_effective_ms = previous_paused_effective_ms
            raise
        return dict(segment)

    def close(self) -> None:
        # close 是幂等操作。
        if self._closed:
            return

        # primary_error 保存关闭流程中最先发生的异常，后续资源回收错误不能覆盖根因。
        primary_error: BaseException | None = None
        primary_traceback = None

        # ------------------------------- 完成暂停段 -------------------------------
        try:
            # 如果关闭时仍处于暂停状态，自动 resume 并持久化暂停段。
            if self._pause_started_wall_time is not None:
                self.resume()
        except BaseException as exc:
            primary_error = exc
            primary_traceback = exc.__traceback__

        # ------------------------------- 关闭 JSONL 文件句柄 -------------------------------
        try:
            # steps 先 flush，保证已写入的最后一条完整 step 对其它读取方可见。
            self._steps_handle.flush()
        except BaseException as exc:
            if primary_error is None:
                primary_error = exc
                primary_traceback = exc.__traceback__

        try:
            # 无论 resume/flush 是否失败，都必须释放 JSONL 句柄。
            self._steps_handle.close()
        except BaseException as exc:
            if primary_error is None:
                primary_error = exc
                primary_traceback = exc.__traceback__
        finally:
            # close 尝试完成后立即标记关闭，使重复 close 保持幂等。
            self._closed = True

        # ------------------------------- 刷新 session 元数据 -------------------------------
        if primary_error is None:
            try:
                # 文件句柄已关闭后刷新 session.json；失败仍保持 close 幂等。
                self.write_session()
            except BaseException as exc:
                primary_error = exc
                primary_traceback = exc.__traceback__

        # 回收动作全部尝试完成后，再按原始 traceback 抛出首个异常。
        if primary_error is not None:
            raise primary_error.with_traceback(primary_traceback)

    def write_frame(self, frame: np.ndarray, step_index: int) -> tuple[RecordingFrameRef, Path, Path | None]:
        # frame_path 使用 step_index 零填充命名，保证文件排序和 step 顺序一致。
        height, width, _ = frame.shape
        frame_path = self.frames_dir / f"frame_{step_index:06d}.png"
        if frame_path.exists():
            raise FileExistsError(f"recording frame already exists: {frame_path}")

        # 先写同目录临时文件再原子 replace，进程中断不会留下半张最终 PNG。
        save_png_atomically(frame_path, frame, compress_level=self.png_compression_level)

        # 可选保存缩略图，用于 GUI 画廊快速浏览。
        thumbnail_path = None
        if self.thumbnail_enabled:
            thumbnail_path = self.thumbnails_dir / frame_path.name
            try:
                # 缩略图同样原子落盘，避免 GUI 读取半写缓存。
                save_thumbnail_png_atomically(
                    thumbnail_path,
                    frame,
                    max_side=self.thumbnail_max_side,
                    compress_level=self.png_compression_level,
                )
            except BaseException:
                # 缩略图失败时原始帧尚未提交到 JSONL，立即回滚该帧。
                frame_path.unlink(missing_ok=True)
                raise

        # RecordingFrameRef 内保存相对路径，便于 session 目录整体移动。
        return (
            RecordingFrameRef(
                path=relative_posix(frame_path, self.output_dir),
                width=int(width),
                height=int(height),
                format="png",
            ),
            frame_path,
            thumbnail_path,
        )

    def append_step(self, step: RecordingStep) -> None:
        # line_start 是当前事务起点，写入或 flush 失败时可截断回该位置。
        line_start = self._steps_handle.tell()

        try:
            # steps.jsonl 每个 step 一行，sort_keys 使 diff 更稳定。
            self._steps_handle.write(json.dumps(step_to_dict(step), sort_keys=True, ensure_ascii=False) + "\n")

            # 每步 flush，减少异常退出时的标注损失。
            self._steps_handle.flush()
        except Exception as exc:
            # rollback_succeeded 只在 seek/truncate/flush 全部成功后置真，不能凭一次 truncate 调用推断结果。
            rollback_succeeded = False

            # 尽力回滚半写行；回滚结果会决定 write_step 是否可以删除未提交帧并允许原位重试。
            try:
                self._steps_handle.seek(line_start)
                self._steps_handle.truncate()
                self._steps_handle.flush()
                rollback_succeeded = True
            except Exception:
                pass

            # 统一携带回滚状态，同时用异常链保留原始 I/O 异常类型和堆栈。
            raise RecordingStepCommitError(
                f"failed to commit recording step {step.step_index}: {exc}",
                rollback_succeeded=rollback_succeeded,
            ) from exc

    def write_session(self) -> None:
        # 每次持久化前校验完整 schema，内部状态损坏不能被原子替换成新的正式 session.json。
        validate_session_payload(self._session_payload)

        # updated_at 每次写 session.json 前刷新；失败时恢复旧值，保持内存与磁盘事务一致。
        previous_updated_at = self._session_payload["session"].get("updated_at")
        self._session_payload["session"]["updated_at"] = next_session_metadata_updated_at(
            previous_updated_at,
            now=self._wall_time_fn(),
        )

        # 先写临时文件再 replace，避免半写 session.json。
        temp_path = self.session_path.with_suffix(".json.tmp")
        try:
            # 临时文件完整写入后再原子替换正式 session.json。
            temp_path.write_text(
                json.dumps(self._session_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temp_path.replace(self.session_path)
        except BaseException:
            # session.json 未提交时，内存中的更新时间也不能假装已经持久化。
            self._session_payload["session"]["updated_at"] = previous_updated_at
            raise
        finally:
            # write/replace 任一步失败都清理临时文件，避免下次启动误判为有效元数据。
            temp_path.unlink(missing_ok=True)

    def scan_steps(self) -> tuple[int, int | None]:
        # 没有 steps.jsonl 时是新 session。
        if not self.steps_path.exists():
            return 0, None

        # ------------------------------- 初始化扫描聚合状态 -------------------------------
        # count 是有效连续 step 数，last_timestamp_ms 用于 append 续写。
        count = 0
        last_timestamp_ms = None

        # 首尾 payload 和 transition dt 标量会直接成为 writer 的常量内存时间轴摘要。
        first_step_payload: dict[str, Any] | None = None
        last_step_payload: dict[str, Any] | None = None
        dt_count = 0
        dt_sum_ms = 0
        dt_min_ms: int | None = None
        dt_max_ms: int | None = None

        # r+b 让扫描位置始终使用真实字节偏移；崩溃若截断在 UTF-8 多字节字符中间也能准确回滚。
        with self.steps_path.open("r+b") as handle:
            line_number = 0

            # valid_tail_needs_newline 标记“内容完整但文件末尾缺少换行”的可续录尾行。
            valid_tail_needs_newline = False

            while True:
                # line_start 用于发现尾部半写 JSON 时回退并 truncate。
                line_start = handle.tell()
                raw_line = handle.readline()
                if raw_line == b"":
                    break
                line_number += 1
                stripped_line = raw_line.strip()
                if not stripped_line:
                    continue
                try:
                    # 先严格解码 UTF-8，再解析 JSON；两类错误都可能由进程中断造成的半写尾行触发。
                    payload = json.loads(stripped_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    # 只有“没有换行符且后面再无有效字节的文件尾部”才允许按崩溃残留截断。
                    rest = handle.read()
                    if not raw_line.endswith(b"\n") and not rest.strip():
                        handle.seek(line_start)
                        handle.truncate()
                        break
                    raise ValueError(f"{self.steps_path}:{line_number}: corrupt JSONL step") from exc

                # 每行必须是 JSON object，后续字段读取不能接受 list/string 等其它 JSON 类型。
                if not isinstance(payload, dict):
                    raise ValueError(f"{self.steps_path}:{line_number}: step must be a JSON object")

                # 复用普通读取路径同一套结构、时间轴和帧文件校验，避免两种入口接受不同数据。
                timestamp_ms, dt_ms = validate_recording_step_payload(
                    payload,
                    output_dir=self.output_dir,
                    expected_step_index=count,
                    previous_timestamp_ms=last_timestamp_ms,
                    source=f"{self.steps_path}:{line_number}",
                )

                # ------------------------------- 提交当前行到扫描摘要 -------------------------------
                # 当前行完整校验通过后再推进扫描状态。
                if first_step_payload is None:
                    first_step_payload = payload
                last_step_payload = payload

                # count>0 表示当前行之前已有一帧；首帧固定 dt_ms=0 不属于真实 transition。
                if count > 0:
                    dt_count += 1
                    dt_sum_ms += dt_ms
                    dt_min_ms = dt_ms if dt_min_ms is None else min(dt_min_ms, dt_ms)
                    dt_max_ms = dt_ms if dt_max_ms is None else max(dt_max_ms, dt_ms)
                last_timestamp_ms = timestamp_ms
                count += 1

                # 合法 JSON 尾行也必须补齐换行，否则 append 的下一条 JSON 会直接粘在其后。
                valid_tail_needs_newline = not raw_line.endswith(b"\n")

            if valid_tail_needs_newline:
                # 读写模式切换前显式 seek 到 EOF，再提交单个换行作为格式修复。
                handle.seek(0, 2)
                handle.write(b"\n")
                handle.flush()

        # 只有完整扫描成功后才发布摘要，异常路径不会留下半更新的 writer 状态。
        self._first_step_payload = first_step_payload
        self._last_step_payload = last_step_payload
        self._dt_count = dt_count
        self._dt_sum_ms = dt_sum_ms
        self._dt_min_ms = dt_min_ms
        self._dt_max_ms = dt_max_ms
        return count, last_timestamp_ms

    def cleanup_uncommitted_frame_artifacts(self, valid_step_count: int) -> None:
        # ------------------------------- 清理崩溃遗留文件 -------------------------------
        # JSONL 是提交日志；编号不小于 valid_step_count 的帧没有对应已提交 step，必须删除后才能续录。
        for directory in (self.frames_dir, self.thumbnails_dir):
            # 只处理本项目固定命名的最终 PNG，不触碰用户放入目录的其它图片。
            for path in directory.glob("frame_*.png"):
                stem_index = path.stem.removeprefix("frame_")
                if stem_index.isdigit() and int(stem_index) >= int(valid_step_count):
                    path.unlink(missing_ok=True)

            # 原子保存中断时可能留下 *.tmp；临时文件永远不是有效录制产物。
            for path in directory.glob("frame_*.png.tmp"):
                path.unlink(missing_ok=True)

    def resolve_timestamp_ms(self, timestamp_ms: int | None) -> int:
        # 显式 timestamp 用于测试或外部同步写入。
        if timestamp_ms is not None:
            # 只接受整数协议值；float 即使数值为 1.0 也不能静默截断。
            if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, Integral) or timestamp_ms < 0:
                raise ValueError("timestamp_ms must be a non-negative integer")
            return int(timestamp_ms)

        # 默认 timestamp 来自当前 perf_counter 减 start_perf，并扣除暂停时长。
        elapsed_ms = int(round((self._time_fn() - self._start_perf) * 1000.0))
        return max(0, elapsed_ms - self._paused_effective_ms)

    def clear_existing_artifacts(self) -> None:
        # ------------------------------- 删除会话主文件和事务残留 -------------------------------
        # 恢复 sidecar 绑定旧 steps.jsonl；覆盖后保留它会把旧 step 修改错误应用到新时间轴。
        metadata_artifacts = (
            self.session_path,
            self.steps_path,
            self.session_path.with_suffix(".json.tmp"),
            self.output_dir / ".steps.jsonl.patch.tmp",
            self.output_dir / PENDING_STEP_EDITS_RECOVERY_NAME,
            self.output_dir / f"{PENDING_STEP_EDITS_RECOVERY_NAME}.tmp",
        )

        # 只删除本项目固定命名的普通文件，不触碰输出目录中的其它用户内容。
        for path in metadata_artifacts:
            if path.exists() and path.is_file():
                path.unlink()

        # 删除旧帧和缩略图。
        for directory, pattern in ((self.frames_dir, "frame_*.png"), (self.thumbnails_dir, "frame_*.png")):
            if not directory.exists():
                continue
            for path in directory.glob(pattern):
                if path.is_file():
                    path.unlink()

        # 删除 GUI 画廊缩略图缓存目录；gallery 是当前统一目录，gallery_* 兼容清理旧版本缓存。
        if self.thumbnails_dir.exists():
            gallery_paths = (self.thumbnails_dir / "gallery", *self.thumbnails_dir.glob("gallery_*"))
            for path in gallery_paths:
                if path.is_dir():
                    shutil.rmtree(path)

    def ensure_open(self) -> None:
        # 防止 close 后继续写入。
        if self._closed:
            raise ValueError("recording session writer is closed")


def load_recording_session(output_dir: str | Path) -> dict[str, Any]:
    # 加载 session.json 并校验 schema/version。
    payload = load_json_file(Path(output_dir) / DEFAULT_SESSION_NAME)
    validate_session_payload(payload)
    return payload


def iter_recording_steps(
        output_dir: str | Path,
        *,
        recording_session: Mapping[str, Any] | None = None,
) -> Iterable[dict[str, Any]]:
    # 根据 session.json 中的 steps_path 逐行读取 steps.jsonl。
    root = Path(output_dir)

    # 调用方已经在同一目录锁内读取 session.json 时可复用该快照，避免重复打开和解析元数据文件。
    session = load_recording_session(root) if recording_session is None else recording_session

    # 外部传入的 session 快照也必须经过同一 schema 校验，不能绕过生产读取约束。
    if recording_session is not None:
        validate_session_payload(session)

    steps_path = root / session["steps_path"]

    # expected_step_index/previous_timestamp_ms 让普通读取和 writer 续录扫描使用同一时间轴约束。
    expected_step_index = 0
    previous_timestamp_ms: int | None = None

    with steps_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            # 空行跳过，兼容人工编辑时留下的空白。
            line = raw_line.strip()

            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                # 非法 JSON 行直接报告具体行号。
                raise ValueError(f"{steps_path}:{line_number}: corrupt JSONL step") from exc

            # 每行必须是 JSON object，不能把 list/string 传给后续 GUI 和训练代码。
            if not isinstance(payload, dict):
                raise ValueError(f"{steps_path}:{line_number}: step must be a JSON object")

            # 读取时同步校验连续下标、时间戳、dt 和规范帧路径。
            previous_timestamp_ms, _dt_ms = validate_recording_step_payload(
                payload,
                output_dir=root,
                expected_step_index=expected_step_index,
                previous_timestamp_ms=previous_timestamp_ms,
                source=f"{steps_path}:{line_number}",
            )

            # 对外只暴露 canonical input_state；早期 v1 的错误 wheel interval 标签在内存中同步修正。
            payload["input_state"] = normalize_recording_input_state(payload["input_state"])
            expected_step_index += 1
            yield payload


def validate_recording_step_payload(
        payload: Mapping[str, Any],
        *,
        output_dir: Path,
        expected_step_index: int,
        previous_timestamp_ms: int | None,
        source: str,
) -> tuple[int, int]:
    """校验单条录制 step，并返回规范 timestamp_ms/dt_ms。"""

    # step_index 必须是从 0 连续递增的 JSON 整数；bool 不能冒充 0/1。
    step_index = payload.get("step_index")
    if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index != expected_step_index:
        raise ValueError(f"{source}: non-continuous step_index")

    # timestamp 必须是非负 JSON 整数；首帧之后必须严格递增，禁止零时长 transition。
    timestamp_value = payload.get("timestamp_ms")
    if isinstance(timestamp_value, bool) or not isinstance(timestamp_value, int):
        raise ValueError(f"{source}: timestamp_ms must be an integer")
    timestamp_ms = int(timestamp_value)
    if timestamp_ms < 0 or (
            previous_timestamp_ms is not None and timestamp_ms <= previous_timestamp_ms
    ):
        raise ValueError(f"{source}: timestamp_ms must increase strictly")

    # frame 必须是对象，且相对路径严格绑定当前 step_index 的规范 PNG 文件名。
    frame_payload = payload.get("frame")
    if not isinstance(frame_payload, Mapping):
        raise ValueError(f"{source}: frame must be an object")
    expected_frame_relative_path = f"{DEFAULT_FRAME_DIR}/frame_{expected_step_index:06d}.png"
    if frame_payload.get("path") != expected_frame_relative_path:
        raise ValueError(f"{source}: frame path must be {expected_frame_relative_path}")

    # width/height 必须是正整数；bool 虽是 int 子类，但不能作为图像尺寸。
    frame_width = frame_payload.get("width")
    frame_height = frame_payload.get("height")
    if (
            isinstance(frame_width, bool)
            or not isinstance(frame_width, int)
            or frame_width <= 0
            or isinstance(frame_height, bool)
            or not isinstance(frame_height, int)
            or frame_height <= 0
    ):
        raise ValueError(f"{source}: frame width/height must be positive integers")

    # 当前录制协议只落盘 PNG；其它格式会使路径后缀、解码器和缩略图缓存语义分叉。
    if frame_payload.get("format") != "png":
        raise ValueError(f"{source}: frame format must be png")

    # 每条 step 指向的帧必须是普通文件，目录或其它对象不能冒充 PNG。
    frame_path = output_dir / expected_frame_relative_path
    if not frame_path.is_file():
        raise FileNotFoundError(f"{source}: missing frame {frame_path}")

    # input_state 是训练 action 的直接数据源，读取时必须执行与写入路径相同的结构校验。
    input_state = payload.get("input_state")
    if not isinstance(input_state, Mapping):
        raise ValueError(f"{source}: input_state must be an object")
    try:
        normalize_recording_input_state(input_state)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid input_state: {exc}") from exc

    # assistant_intent 可缺省或为 null；存在时必须符合非空文本、来源和置信度约束。
    assistant_intent = payload.get("assistant_intent")
    if assistant_intent is not None:
        if not isinstance(assistant_intent, Mapping):
            raise ValueError(f"{source}: assistant_intent must be an object or null")
        try:
            normalize_assistant_intent(assistant_intent)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: invalid assistant_intent: {exc}") from exc

    # input_observation 同样允许缺省/null；存在时校验观察策略及各时间字段。
    input_observation = payload.get("input_observation")
    if input_observation is not None:
        if not isinstance(input_observation, Mapping):
            raise ValueError(f"{source}: input_observation must be an object or null")
        try:
            normalize_input_observation(input_observation)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: invalid input_observation: {exc}") from exc

    # dt_ms 必须是整数，并精确等于相邻 timestamp 的差；首帧固定为 0。
    dt_value = payload.get("dt_ms")
    if isinstance(dt_value, bool) or not isinstance(dt_value, int):
        raise ValueError(f"{source}: dt_ms must be an integer")
    dt_ms = int(dt_value)
    expected_dt_ms = 0 if previous_timestamp_ms is None else timestamp_ms - previous_timestamp_ms
    if dt_ms != expected_dt_ms:
        raise ValueError(f"{source}: dt_ms does not match timestamp_ms")

    # 返回后续扫描累计需要的两个整数值。
    return timestamp_ms, dt_ms


def input_state_from_snapshot(
        snapshot: GuiInputSnapshot,
        *,
        frame_width: int,
        frame_height: int,
        capture_region: Mapping[str, int] | None = None,
        recording_viewport: Mapping[str, Any] | None = None,
        coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
        coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
        app: Mapping[str, Any] | None = None,
        wheel_delta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # app 必须是可复制的对象；falsey list 不能被 app or {} 静默吞掉。
    if app is not None and not isinstance(app, Mapping):
        raise ValueError("app must be an object when provided")

    # region 是用于坐标归一化的 recording_viewport；没有显式 viewport 时使用 capture_region。
    region = normalize_recording_viewport(
        recording_viewport if recording_viewport is not None else capture_region,
        fallback_width=frame_width,
        fallback_height=frame_height,
    )

    # coordinate_space 固定鼠标坐标参考宽高。
    coordinate_space = normalize_coordinate_space(
        {
            "reference_width": coordinate_reference_width,
            "reference_height": coordinate_reference_height,
        }
    )

    # 根据 snapshot 的屏幕坐标转换到 recording_viewport_normalized 坐标。
    cursor = cursor_from_snapshot(
        snapshot,
        frame_width=frame_width,
        frame_height=frame_height,
        recording_viewport=region,
        reference_width=coordinate_space["reference_width"],
        reference_height=coordinate_space["reference_height"],
    )

    # app_info 可携带窗口标题、进程名、焦点状态等。
    app_info = {} if app is None else dict(app)

    # wheel_delta=None 才回退 snapshot 累计值；显式传入的空 list 等非法值必须交给规范化器拒绝。
    resolved_wheel_delta = (
        {
            "dx": int(getattr(snapshot, "wheel_delta_x", 0)),
            "dy": int(getattr(snapshot, "wheel_delta_y", 0)),
        }
        if wheel_delta is None
        else wheel_delta
    )

    # state 是 steps.jsonl 中 input_state 的规范结构。
    state = {
        "keys_down": [canonical_key_name(key) for key in sorted(set(snapshot.keys_down))],
        "mouse_buttons_down": [canonical_mouse_button(button) for button in sorted(set(snapshot.mouse_buttons_down))],
        "cursor": cursor,
        "wheel_delta": normalize_wheel_delta(resolved_wheel_delta),
        "focus": {
            "focused": app_info.get("focused", True),
            "window_title": app_info.get("window_title", ""),
            "process_name": app_info.get("process_name", ""),
        },
    }

    # 最后再走 normalize_recording_input_state，确保结构与外部 input_state 路径一致。
    return normalize_recording_input_state(state)


def normalize_recording_input_state(input_state: Mapping[str, Any]) -> dict[str, Any]:
    # input_state 必须是 JSON object，不能让 list/None 的 .get AttributeError 泄漏到调用方。
    if not isinstance(input_state, Mapping):
        raise ValueError("input_state must be an object")

    # ------------------------------- 规范化键盘和鼠标按钮数组 -------------------------------
    # JSON 中 keys_down/mouse_buttons_down 必须是数组；字符串不能被逐字符误解释为多个键名。
    raw_keys = input_state.get("keys_down", ())
    raw_buttons = input_state.get("mouse_buttons_down", ())
    if isinstance(raw_keys, (str, bytes)) or not isinstance(raw_keys, Sequence):
        raise ValueError("input_state.keys_down must be an array")
    if isinstance(raw_buttons, (str, bytes)) or not isinstance(raw_buttons, Sequence):
        raise ValueError("input_state.mouse_buttons_down must be an array")

    # 键名和按钮名统一转换为 canonical 名称，返回时再排序去重。
    keys = [canonical_key_name(key) for key in raw_keys]
    buttons = [canonical_mouse_button(button) for button in raw_buttons]

    # cursor 必须是 absolute_pointer 对象。
    cursor = input_state.get("cursor", None)
    if not isinstance(cursor, Mapping):
        raise ValueError("input_state.cursor must be an object")
    if cursor.get("mode") != "absolute_pointer":
        raise ValueError("input_state.cursor.mode must be absolute_pointer")
    if cursor.get("coordinate") != RECORDING_CURSOR_COORDINATE:
        raise ValueError(f"input_state.cursor.coordinate must be {RECORDING_CURSOR_COORDINATE}")

    # reference_width/height 允许随 session 改，但必须符合 coordinate_space 规则。
    reference_width = cursor.get("reference_width", DEFAULT_COORDINATE_REFERENCE_WIDTH)
    reference_height = cursor.get("reference_height", DEFAULT_COORDINATE_REFERENCE_HEIGHT)
    coordinate_space = normalize_coordinate_space(
        {
            "reference_width": reference_width,
            "reference_height": reference_height,
        }
    )

    # x/y 必须是整数，bool 显式拒绝。
    x = cursor.get("x", None)
    y = cursor.get("y", None)
    if isinstance(x, bool) or not isinstance(x, int) or isinstance(y, bool) or not isinstance(y, int):
        raise ValueError("input_state.cursor.x/y must be integers")

    # x/y 保留录制视口外的有符号位置；鼠标可合法移出选区，训练动作离散化阶段才裁到可执行范围。

    # ------------------------------- 规范化焦点窗口信息 -------------------------------
    # focus 缺省时使用空对象。
    focus = input_state.get("focus", {})
    if focus is None:
        focus = {}
    if not isinstance(focus, Mapping):
        raise ValueError("input_state.focus must be an object")

    # focused 必须是真正 JSON boolean；字符串 "false" 不能经 bool(...) 错误变成 True。
    focused = focus.get("focused", True)
    if not isinstance(focused, bool):
        raise ValueError("input_state.focus.focused must be a boolean")

    # 窗口标题和进程名是审计文本，禁止把数组/object 等损坏字段静默字符串化。
    window_title = focus.get("window_title", "")
    process_name = focus.get("process_name", "")
    if not isinstance(window_title, str) or not isinstance(process_name, str):
        raise ValueError("input_state.focus window_title/process_name must be strings")

    # 返回排序、去重、字段完整的 canonical input_state。
    return {
        "keys_down": sorted(set(keys)),
        "mouse_buttons_down": sorted(set(buttons), key=mouse_button_sort_key),
        "cursor": {
            "mode": "absolute_pointer",
            "x": int(x),
            "y": int(y),
            "coordinate": RECORDING_CURSOR_COORDINATE,
            "reference_width": coordinate_space["reference_width"],
            "reference_height": coordinate_space["reference_height"],
        },
        "wheel_delta": normalize_wheel_delta(input_state.get("wheel_delta", {"dx": 0, "dy": 0})),
        "focus": {
            "focused": focused,
            "window_title": window_title,
            "process_name": process_name,
        },
    }


def normalize_wheel_delta(value: Any) -> dict[str, Any]:
    # 非对象值无法表达 dx/dy/unit/interval，先给出稳定的 schema 错误而不是 AttributeError。
    if not isinstance(value, Mapping):
        raise ValueError("wheel_delta must be an object")

    # dx/dy 是水平/垂直滚轮格数，必须是整数。
    dx = value.get("dx", 0)
    dy = value.get("dy", 0)
    if isinstance(dx, bool) or not isinstance(dx, int) or isinstance(dy, bool) or not isinstance(dy, int):
        raise ValueError("wheel_delta dx/dy must be integers")

    # unit 当前固定为 detent，表示滚轮一格；数组/object 不能经 str(...) 伪装成协议文本。
    unit = value.get("unit", "detent")
    if not isinstance(unit, str):
        raise ValueError("wheel_delta.unit must be a string")

    # interval 固定表示上一个 step 到当前 step 之间的滚轮累计，与 snapshot 的落盘位置一致。
    interval = value.get("interval", WHEEL_DELTA_INTERVAL)
    if not isinstance(interval, str):
        raise ValueError("wheel_delta.interval must be a string")
    if unit != "detent":
        raise ValueError("wheel_delta.unit must be detent")

    # 早期 v1 仅标签写反，事件归属实现始终是 previous->current；读取时安全升级为正式文本。
    if interval == LEGACY_WHEEL_DELTA_INTERVAL:
        interval = WHEEL_DELTA_INTERVAL
    elif interval != WHEEL_DELTA_INTERVAL:
        raise ValueError("wheel_delta.interval must be previous_step_to_current_step")
    return {"dx": int(dx), "dy": int(dy), "unit": unit, "interval": interval}


def normalize_assistant_intent(value: Mapping[str, Any]) -> dict[str, Any]:
    # assistant_intent 必须是 JSON object，先给出稳定的 schema 错误。
    if not isinstance(value, Mapping):
        raise ValueError("assistant intent must be an object")

    # 意图文本不能为空，训练时会作为 assistant intention 内容。
    text = value.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("assistant intent text cannot be empty")

    # source 限定在已知来源集合内，必须是真实 JSON 字符串。
    source = value.get("source", "human")
    if not isinstance(source, str):
        raise ValueError("assistant intent source must be a string")
    if source not in INTENT_SOURCES:
        raise ValueError(f"assistant intent source must be one of {sorted(INTENT_SOURCES)}")

    # confidence 是 [0, 1] 数值置信度；bool 和数字字符串不能静默转换。
    raw_confidence = value.get("confidence", 1.0)
    if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
        raise ValueError("assistant intent confidence must be a number")
    confidence = float(raw_confidence)
    if not (0.0 <= confidence <= 1.0):
        raise ValueError("assistant intent confidence must be in [0, 1]")

    # notes 是可选审计文本，复杂 JSON 结构不能被不可逆地字符串化。
    notes = value.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError("assistant intent notes must be a string")

    # 返回裁剪空白后的规范结构。
    return {
        "text": text.strip(),
        "source": source,
        "confidence": confidence,
        "notes": notes,
    }


def normalize_input_observation(value: Mapping[str, Any]) -> dict[str, Any]:
    # input_observation 必须是 JSON object，不能依赖 AttributeError 表达协议错误。
    if not isinstance(value, Mapping):
        raise ValueError("input_observation must be an object")

    # strategy 描述输入观察如何得到，例如首次变化、超时或恢复快照。
    strategy = value.get("strategy", "")
    if not isinstance(strategy, str):
        raise ValueError("input_observation.strategy must be a string")
    if strategy not in {
        "initial_snapshot",
        "input_event",
        "first_change_after_frame",
        "timeout_after_frame",
        "instant_snapshot",
        "resume_snapshot",
    }:
        raise ValueError("input_observation.strategy is unsupported")

    # timestamp_ms/latency_ms/source_step/poll_interval_ms 都是可选非负整数。
    timestamp_ms = value.get("timestamp_ms", None)
    if timestamp_ms is not None and (
            isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0):
        raise ValueError("input_observation.timestamp_ms must be a non-negative integer")
    latency_ms = value.get("latency_ms", None)
    if latency_ms is not None and (isinstance(latency_ms, bool) or not isinstance(latency_ms, int) or latency_ms < 0):
        raise ValueError("input_observation.latency_ms must be a non-negative integer")
    source_step = value.get("source_step", None)
    if source_step is not None and (
            isinstance(source_step, bool) or not isinstance(source_step, int) or source_step < 0):
        raise ValueError("input_observation.source_step must be a non-negative integer")
    poll_interval_ms = value.get("poll_interval_ms", None)
    if poll_interval_ms is not None and (
            isinstance(poll_interval_ms, bool) or not isinstance(poll_interval_ms, int) or poll_interval_ms <= 0
    ):
        raise ValueError("input_observation.poll_interval_ms must be a positive integer")

    # changed 必须是真实 JSON boolean；字符串 "false" 不能被 bool(...) 解释成 True。
    changed = value.get("changed", False)
    if not isinstance(changed, bool):
        raise ValueError("input_observation.changed must be a boolean")

    # event_type 记录触发截图的输入边缘类型；旧录制和非事件快照可以省略。
    event_type = value.get("event_type", None)
    if event_type is not None and (
            not isinstance(event_type, str)
            or not event_type.strip()
    ):
        raise ValueError("input_observation.event_type must be a non-empty string")

    # output 先写必需字段，再按存在性追加可选字段。
    output: dict[str, Any] = {
        "strategy": strategy,
        "changed": changed,
    }
    if timestamp_ms is not None:
        output["timestamp_ms"] = int(timestamp_ms)
    if latency_ms is not None:
        output["latency_ms"] = int(latency_ms)
    if source_step is not None:
        output["source_step"] = int(source_step)
    if poll_interval_ms is not None:
        output["poll_interval_ms"] = int(poll_interval_ms)
    if event_type is not None:
        output["event_type"] = event_type
    return output


def default_recording_keymap() -> dict[str, Any]:
    # default keymap 记录 canonical key 与 Windows VK/display 的对应关系。
    return {
        "platform": "windows",
        "keys": {
            canonical: {"vk": vk, "display": display}
            for canonical, vk, display in canonical_windows_key_entries()
        },
        "mouse_buttons": {
            "MOUSE_LEFT": {"button": "left", "display": "Left Button"},
            "MOUSE_RIGHT": {"button": "right", "display": "Right Button"},
            "MOUSE_MIDDLE": {"button": "middle", "display": "Middle Button"},
            "MOUSE_X1": {"button": "x1", "display": "X1 Button"},
            "MOUSE_X2": {"button": "x2", "display": "X2 Button"},
        },
    }


def canonical_windows_key_entries() -> tuple[tuple[str, int, str], ...]:
    # entries 每项是 (canonical_key, windows_vk, display_name)。
    entries: list[tuple[str, int, str]] = []

    # 字母键 KEY_A..KEY_Z。
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        entries.append((f"KEY_{letter}", ord(letter), letter))

    # 数字键 KEY_0..KEY_9。
    for digit in "0123456789":
        entries.append((f"KEY_{digit}", ord(digit), digit))

    # F1..F12，VK 从 0x70 开始。
    for index in range(1, 13):
        entries.append((f"KEY_F{index}", 0x6F + index, f"F{index}"))

    # 常用控制键和导航键。
    entries.extend(
        [
            ("KEY_CTRL", 0x11, "Ctrl"),
            ("KEY_ALT", 0x12, "Alt"),
            ("KEY_SHIFT", 0x10, "Shift"),
            ("KEY_ENTER", 0x0D, "Enter"),
            ("KEY_ESC", 0x1B, "Esc"),
            ("KEY_TAB", 0x09, "Tab"),
            ("KEY_SPACE", 0x20, "Space"),
            ("KEY_BACKSPACE", 0x08, "Backspace"),
            ("KEY_UP", 0x26, "Up"),
            ("KEY_DOWN", 0x28, "Down"),
            ("KEY_LEFT", 0x25, "Left"),
            ("KEY_RIGHT", 0x27, "Right"),
            ("KEY_DELETE", 0x2E, "Delete"),
            ("KEY_INSERT", 0x2D, "Insert"),
            ("KEY_HOME", 0x24, "Home"),
            ("KEY_END", 0x23, "End"),
            ("KEY_PAGE_UP", 0x21, "Page Up"),
            ("KEY_PAGE_DOWN", 0x22, "Page Down"),
            ("KEY_CAPSLOCK", 0x14, "Caps Lock"),
        ]
    )

    # 小键盘数字 KEY_NUMPAD_0..9。
    for digit in "0123456789":
        entries.append((f"KEY_NUMPAD_{digit}", 0x60 + int(digit), f"Numpad {digit}"))
    return tuple(entries)


# 录制协议允许的固定键名集合；canonical_key_name 用它拒绝拼写错误或未映射的 KEY_* 名称。
_CANONICAL_WINDOWS_KEY_NAMES = frozenset(
    canonical_key
    for canonical_key, _windows_vk, _display_name in canonical_windows_key_entries()
)


def canonical_key_name(value: Any) -> str:
    # canonical key 必须是非空字符串。
    if not isinstance(value, str) or not value:
        raise ValueError("key names must be non-empty strings")

    # 已经是 KEY_* 时仍需确认它出现在录制/执行共享键表中。
    if value.startswith("KEY_"):
        if value not in _CANONICAL_WINDOWS_KEY_NAMES:
            raise ValueError(f"unsupported key name: {value}")
        return value

    # 兼容旧版 gui_key_###，转换为 canonical KEY_*。
    if value.startswith("gui_key_"):
        return legacy_gui_key_to_canonical(value)
    raise ValueError(f"unsupported key name: {value}")


def legacy_gui_key_to_canonical(value: str) -> str:
    try:
        # gui_key_### 后缀必须是整数。
        index = int(value.removeprefix("gui_key_"))
    except ValueError as exc:
        raise ValueError(f"unsupported GUI key name: {value}") from exc

    # 0..25 -> A..Z。
    if 0 <= index <= 25:
        return f"KEY_{chr(ord('A') + index)}"

    # 26..35 -> 0..9。
    if 26 <= index <= 35:
        return f"KEY_{index - 26}"

    # 36..47 -> F1..F12。
    if 36 <= index <= 47:
        return f"KEY_F{index - 35}"

    # 常用命名键。
    named = {
        48: "KEY_CTRL",
        49: "KEY_ALT",
        50: "KEY_SHIFT",
        51: "KEY_ENTER",
        52: "KEY_ESC",
        53: "KEY_TAB",
        54: "KEY_SPACE",
        55: "KEY_BACKSPACE",
        56: "KEY_UP",
        57: "KEY_DOWN",
        58: "KEY_LEFT",
        59: "KEY_RIGHT",
        60: "KEY_DELETE",
        61: "KEY_INSERT",
        62: "KEY_HOME",
        63: "KEY_END",
        64: "KEY_PAGE_UP",
        65: "KEY_PAGE_DOWN",
        66: "KEY_CAPSLOCK",
    }
    if index in named:
        return named[index]

    # 67..76 -> 小键盘数字。
    if 67 <= index <= 76:
        return f"KEY_NUMPAD_{index - 67}"
    raise ValueError(f"GUI key id out of canonical recording range: {index}")


def canonical_mouse_button(value: Any) -> str:
    # 鼠标按钮名必须是非空字符串。
    if not isinstance(value, str) or not value:
        raise ValueError("mouse button names must be non-empty strings")

    # 已经是 MOUSE_* 时检查是否在支持列表内。
    if value.startswith("MOUSE_"):
        if value not in _MOUSE_ORDER:
            raise ValueError(f"unsupported mouse button: {value}")
        return value

    # 兼容短名称 left/right/middle/x1/x2。
    mapping = {
        "left": "MOUSE_LEFT",
        "right": "MOUSE_RIGHT",
        "middle": "MOUSE_MIDDLE",
        "x1": "MOUSE_X1",
        "x2": "MOUSE_X2",
    }
    if value not in mapping:
        raise ValueError(f"unsupported mouse button: {value}")
    return mapping[value]


# _MOUSE_ORDER 决定 canonical mouse button 的排序。
_MOUSE_ORDER = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")


def mouse_button_sort_key(value: str) -> int:
    # 鼠标按钮排序固定为左、右、中、X1、X2。
    return _MOUSE_ORDER.index(value)


def cursor_from_snapshot(
        snapshot: GuiInputSnapshot,
        *,
        frame_width: int,
        frame_height: int,
        recording_viewport: Mapping[str, Any] | None,
        reference_width: int,
        reference_height: int,
) -> dict[str, Any]:
    # 没有 recording_viewport 时，默认整张 frame 为坐标区域。
    if recording_viewport is None:
        left = 0
        top = 0
        region_width = frame_width
        region_height = frame_height
    else:
        left = int(recording_viewport["left"])
        top = int(recording_viewport["top"])
        region_width = int(recording_viewport["width"])
        region_height = int(recording_viewport["height"])

    # 把屏幕绝对坐标转换为 recording_viewport 局部坐标；区域外位置有意保留为负数或超范围值。
    local_x = int(snapshot.cursor_x) - left
    local_y = int(snapshot.cursor_y) - top

    # 再映射到 reference_width/reference_height 的整数坐标。
    x = int(round(local_x * reference_width / region_width))
    y = int(round(local_y * reference_height / region_height))

    # 返回 absolute_pointer 坐标对象。
    return {
        "mode": "absolute_pointer",
        "x": x,
        "y": y,
        "coordinate": RECORDING_CURSOR_COORDINATE,
        "reference_width": int(reference_width),
        "reference_height": int(reference_height),
    }


def validate_rgb_frame(frame: np.ndarray) -> np.ndarray:
    # 录制帧必须是 uint8 RGB。
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("recording frame must have shape H x W x 3")
    if array.dtype != np.uint8:
        raise ValueError("recording frame dtype must be uint8")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("recording frame height and width must be positive")
    return array


def save_png_atomically(path: Path, frame: np.ndarray, *, compress_level: int) -> None:
    # 临时文件与最终文件位于同一目录，Path.replace 才能使用同一文件系统内的原子重命名。
    temp_path = path.with_name(f"{path.name}.tmp")

    try:
        # 临时文件仍显式指定 PNG format，因此 .tmp 后缀不会影响 Pillow 编码器选择。
        save_png(temp_path, frame, compress_level=compress_level)

        # replace 只有在 PNG 完整关闭后执行，读取方只会看到旧完整文件或新完整文件。
        temp_path.replace(path)
    finally:
        # 编码或 replace 失败时清除半写临时文件，最终路径保持不存在。
        temp_path.unlink(missing_ok=True)


def save_png(path: Path, frame: np.ndarray, *, compress_level: int) -> None:
    # 延迟导入 Pillow，仅在保存 PNG 时需要。
    from PIL import Image

    # mode="RGB" 明确告诉 Pillow 输入是三通道 RGB。
    image = Image.fromarray(frame, mode="RGB")

    try:
        # 显式指定 format，允许原子写入路径使用 .tmp 后缀。
        image.save(path, format="PNG", compress_level=compress_level)
    finally:
        # 长时间录制不能依赖 Python GC 回收 Pillow 图像对象。
        image.close()


def save_thumbnail_png_atomically(
        path: Path,
        frame: np.ndarray,
        *,
        max_side: int,
        compress_level: int,
) -> None:
    # 缩略图与原始帧使用同一套临时文件 + 原子 replace 事务。
    temp_path = path.with_name(f"{path.name}.tmp")

    try:
        # 完整生成缩略图临时文件后再对 GUI 可见。
        save_thumbnail_png(
            temp_path,
            frame,
            max_side=max_side,
            compress_level=compress_level,
        )
        temp_path.replace(path)
    finally:
        # 中断后不保留不可解码的缩略图缓存。
        temp_path.unlink(missing_ok=True)


def save_thumbnail_png(path: Path, frame: np.ndarray, *, max_side: int, compress_level: int) -> None:
    # 延迟导入 Pillow，仅在保存缩略图时需要。
    from PIL import Image

    # thumbnail 会保持宽高比，并把最长边限制到 max_side。
    image = Image.fromarray(frame, mode="RGB")

    try:
        # thumbnail 原地缩放并保持宽高比。
        image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        image.save(path, format="PNG", compress_level=compress_level)
    finally:
        # 每帧都显式释放 Pillow 像素存储，避免缩略图录制路径累计内存。
        image.close()


def normalize_capture_region(value: Mapping[str, int] | None) -> dict[str, int] | None:
    # None 表示不记录捕获区域。
    if value is None:
        return None

    # capture region 必须是 JSON object，不能让 list/string 的索引错误泄漏到调用方。
    if not isinstance(value, Mapping):
        raise ValueError("capture region must be an object")

    # capture region 必须包含四个真实整数；float/string/bool 都不能静默截断。
    required = ("left", "top", "width", "height")
    region: dict[str, int] = {}
    for key in required:
        raw_value = value.get(key)
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise ValueError(f"capture region {key} must be an integer")
        region[key] = int(raw_value)
    if region["width"] <= 0 or region["height"] <= 0:
        raise ValueError("capture region width and height must be positive")
    return region


def normalize_recording_viewport(
        value: Mapping[str, Any] | None,
        *,
        fallback_width: int | None = None,
        fallback_height: int | None = None,
) -> dict[str, Any] | None:
    # 没有 viewport 且没有 fallback 尺寸时，返回 None。
    if value is None:
        if fallback_width is None or fallback_height is None:
            return None
        # 有 fallback 尺寸时，以整张帧作为 viewport。
        value = {"left": 0, "top": 0, "width": fallback_width, "height": fallback_height}

    # viewport 复用 capture region 的基本校验。
    region = normalize_capture_region(value)
    if region is None:
        return None

    # 坐标原点当前只支持左上角，字段必须为字符串。
    origin = value.get("origin", "top_left")
    if not isinstance(origin, str):
        raise ValueError("recording viewport origin must be a string")
    if origin != "top_left":
        raise ValueError("recording viewport origin must be top_left")

    # resizable 必须是真实布尔值，字符串 "false" 不能变成 True。
    resizable = value.get("resizable", True)
    if not isinstance(resizable, bool):
        raise ValueError("recording viewport resizable must be a boolean")
    return {
        **region,
        "resizable": resizable,
        "origin": origin,
    }


def normalize_coordinate_space(value: Mapping[str, Any] | None) -> dict[str, Any]:
    # coordinate_space 缺省时使用默认 1500x1500。
    if value is None:
        value = {}
    elif not isinstance(value, Mapping):
        # 非 object 无法表达具名坐标字段，统一抛出稳定 schema 错误。
        raise ValueError("coordinate_space must be an object")

    # reference_width/height 必须是正整数。
    reference_width = value.get("reference_width", DEFAULT_COORDINATE_REFERENCE_WIDTH)
    reference_height = value.get("reference_height", DEFAULT_COORDINATE_REFERENCE_HEIGHT)
    if (
            isinstance(reference_width, bool)
            or not isinstance(reference_width, int)
            or reference_width <= 0
            or isinstance(reference_height, bool)
            or not isinstance(reference_height, int)
            or reference_height <= 0
    ):
        raise ValueError("coordinate reference width/height must be positive integers")

    # 坐标系名称必须是当前训练约定的 recording_viewport_normalized，且字段本身必须为字符串。
    name = value.get("name", RECORDING_CURSOR_COORDINATE)
    if not isinstance(name, str):
        raise ValueError("coordinate_space.name must be a string")
    if name != RECORDING_CURSOR_COORDINATE:
        raise ValueError(f"coordinate_space.name must be {RECORDING_CURSOR_COORDINATE}")

    # 原点固定为 top_left。
    origin = value.get("origin", "top_left")
    if not isinstance(origin, str):
        raise ValueError("coordinate_space.origin must be a string")
    if origin != "top_left":
        raise ValueError("coordinate_space.origin must be top_left")

    # unit 固定为 normalized_integer。
    unit = value.get("unit", "normalized_integer")
    if not isinstance(unit, str):
        raise ValueError("coordinate_space.unit must be a string")
    if unit != "normalized_integer":
        raise ValueError("coordinate_space.unit must be normalized_integer")
    return {
        "name": RECORDING_CURSOR_COORDINATE,
        "reference_width": int(reference_width),
        "reference_height": int(reference_height),
        "origin": origin,
        "unit": unit,
    }


def validate_append_recording_configuration(
        session_payload: Mapping[str, Any],
        *,
        capture_mode: str,
        interval_ms: int | None,
        capture_region: Mapping[str, Any] | None,
        recording_viewport: Mapping[str, Any] | None,
        coordinate_space: Mapping[str, Any],
        existing_capture_region: Mapping[str, Any] | None,
        existing_recording_viewport: Mapping[str, Any] | None,
        existing_coordinate_space: Mapping[str, Any],
) -> None:
    """拒绝会改变已有时间轴或鼠标坐标解释方式的续录配置。"""

    # 缺少 capture_mode 的 v1 旧会话按 fixed_interval 解释。
    recorder_payload = session_payload["session"].get("recorder", {})
    existing_capture_mode = str(
        recorder_payload.get(
            "capture_mode",
            RECORDING_CAPTURE_MODE_FIXED_INTERVAL,
        )
    )

    migrating_to_input_events = (
        existing_capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL
        and capture_mode == RECORDING_CAPTURE_MODE_INPUT_EVENTS
    )
    if existing_capture_mode != capture_mode and not migrating_to_input_events:
        # 只允许 fixed_interval -> input_events 的单向升级，不能把事件会话重新降级成周期采样。
        raise ValueError(
            "recording capture mode does not match existing session: "
            f"requested={capture_mode} existing={existing_capture_mode}"
        )

    if (
            capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL
            and not migrating_to_input_events
    ):
        # 固定周期会话继续要求采样间隔完全一致。
        existing_interval_ms = int(recorder_payload["interval_ms"])
        if existing_interval_ms != int(interval_ms):
            raise ValueError(
                "recording interval does not match existing session: "
                f"requested={interval_ms} existing={existing_interval_ms}"
            )

    if capture_region != existing_capture_region:
        # 实际截图区域变化时，frame 像素和旧 session.capture.region 不再一致。
        raise ValueError("capture region does not match existing session; start a new session or use --overwrite")

    if recording_viewport != existing_recording_viewport:
        # recording_viewport 直接参与屏幕坐标到 1500x1500 坐标的归一化，禁止静默变化。
        raise ValueError("recording viewport does not match existing session; start a new session or use --overwrite")

    if coordinate_space != existing_coordinate_space:
        # 参考宽高变化会让相同 x/y 数值表示不同物理位置。
        raise ValueError("coordinate reference does not match existing session; start a new session or use --overwrite")


def step_to_dict(step: RecordingStep) -> dict[str, Any]:
    # dataclass 转成 JSON 可序列化 dict。
    return {
        "step_index": step.step_index,
        "timestamp_ms": step.timestamp_ms,
        "dt_ms": step.dt_ms,
        "frame": {
            "path": step.frame.path,
            "width": step.frame.width,
            "height": step.frame.height,
            "format": step.frame.format,
        },
        "input_state": step.input_state,
        "assistant_intent": step.assistant_intent,
        "input_observation": step.input_observation,
    }


def load_json_file(path: Path) -> dict[str, Any]:
    # 加载 JSON 文件并要求顶层为 object。
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def validate_session_payload(payload: Mapping[str, Any]) -> None:
    # schema 必须匹配当前录制格式。
    if payload.get("schema") != RECORDING_SESSION_SCHEMA:
        raise ValueError("recording session schema mismatch")

    # version 必须匹配当前版本。
    if payload.get("version") != RECORDING_SESSION_VERSION:
        raise ValueError("recording session version mismatch")

    # steps_path 当前固定为 steps.jsonl。
    if payload.get("steps_path") != DEFAULT_STEPS_NAME:
        raise ValueError("recording session steps_path must be steps.jsonl")

    # ------------------------------- Session 主体 -------------------------------
    # session 保存录制来源、时间、捕获坐标和键位协议；缺失时所有续录配置都无法解释。
    session_payload = payload.get("session")
    if not isinstance(session_payload, Mapping):
        raise ValueError("recording session metadata must be an object")

    # session_id 是跨导出、训练指标和恢复流程使用的稳定标识，不能为空。
    session_id = session_payload.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("recording session_id must be a non-empty string")

    # created_at/updated_at 同时用于人工审计和客户端乐观并发控制，必须是可解析的非空 ISO 时间文本。
    for field_name in ("created_at", "updated_at"):
        timestamp_text = session_payload.get(field_name)
        if not isinstance(timestamp_text, str) or not timestamp_text.strip():
            raise ValueError(f"recording session.{field_name} must be a non-empty ISO datetime string")
        try:
            datetime.fromisoformat(timestamp_text)
        except ValueError as exc:
            raise ValueError(f"recording session.{field_name} must be an ISO datetime string") from exc

    # title/description 是可为空的审计文本，但复杂 JSON 值不能在 UI 中被隐式字符串化。
    for field_name in ("title", "description"):
        if not isinstance(session_payload.get(field_name, ""), str):
            raise ValueError(f"recording session.{field_name} must be a string")

    # system_prompt 是新版生产会话的唯一系统级模型定位；旧非训练会话允许暂时缺失。
    system_prompt = session_payload.get("system_prompt")
    if system_prompt is not None and (
            not isinstance(system_prompt, str)
            or not system_prompt.strip()
    ):
        raise ValueError(
            "recording session.system_prompt must be a non-empty string when provided"
        )

    # recorder/capture/keymap 是生产录制固定生成的对象；类型错误不能推迟到续录时才暴露。
    for field_name in ("recorder", "capture", "keymap"):
        if not isinstance(session_payload.get(field_name), Mapping):
            raise ValueError(f"recording session.{field_name} must be an object")

    # app 缺省时允许空 object；存在时必须保持具名字段结构。
    if not isinstance(session_payload.get("app", {}), Mapping):
        raise ValueError("recording session.app must be an object")

    # ------------------------------- Recorder 与捕获配置 -------------------------------
    recorder_payload = session_payload["recorder"]

    # 旧 v1 会话没有 capture_mode，默认按 fixed_interval 解释。
    capture_mode = recorder_payload.get(
        "capture_mode",
        RECORDING_CAPTURE_MODE_FIXED_INTERVAL,
    )
    if not isinstance(capture_mode, str) or capture_mode not in RECORDING_CAPTURE_MODES:
        raise ValueError(
            "recording session.recorder.capture_mode must be fixed_interval or input_events"
        )

    # fixed_interval 必须有正周期；input_events 的时间只由 step.timestamp_ms 表达，不允许伪造默认周期。
    interval_ms = recorder_payload.get("interval_ms")
    if capture_mode == RECORDING_CAPTURE_MODE_FIXED_INTERVAL:
        if (
                isinstance(interval_ms, bool)
                or not isinstance(interval_ms, int)
                or interval_ms <= 0
        ):
            raise ValueError(
                "recording session.recorder.interval_ms must be a positive integer"
            )
    elif interval_ms is not None:
        raise ValueError(
            "recording session.recorder.interval_ms must be absent for input_events"
        )

    # frame_storage 固定描述无损 PNG；格式漂移会使帧路径和解码器无法保持同一协议。
    frame_storage = recorder_payload.get("frame_storage")
    if not isinstance(frame_storage, Mapping):
        raise ValueError("recording session.recorder.frame_storage must be an object")
    if (
            frame_storage.get("format") != "png"
            or frame_storage.get("mode") != "lossless"
            or frame_storage.get("extension") != ".png"
    ):
        raise ValueError("recording frame_storage must describe lossless .png files")
    compression_level = frame_storage.get("compression_level")
    if (
            isinstance(compression_level, bool)
            or not isinstance(compression_level, int)
            or not 0 <= compression_level <= 9
    ):
        raise ValueError("recording PNG compression_level must be an integer in [0, 9]")

    # 缩略图开关和尺寸必须保留真实 JSON 类型，字符串布尔值不能改变录制行为。
    thumbnail_enabled = recorder_payload.get("thumbnail_enabled")
    thumbnail_max_side = recorder_payload.get("thumbnail_max_side")
    if not isinstance(thumbnail_enabled, bool):
        raise ValueError("recording thumbnail_enabled must be a boolean")
    if (
            isinstance(thumbnail_max_side, bool)
            or not isinstance(thumbnail_max_side, int)
            or thumbnail_max_side <= 0
    ):
        raise ValueError("recording thumbnail_max_side must be a positive integer")

    capture_payload = session_payload["capture"]
    capture_source = capture_payload.get("source")
    if not isinstance(capture_source, str) or not capture_source.strip():
        raise ValueError("recording session.capture.source must be a non-empty string")

    # width/height 对全屏旧会话可同时为 null；存在时必须成对给出正整数。
    capture_width = capture_payload.get("width")
    capture_height = capture_payload.get("height")
    if (capture_width is None) != (capture_height is None):
        raise ValueError("recording capture width/height must both be null or integers")
    if capture_width is not None and (
            isinstance(capture_width, bool)
            or not isinstance(capture_width, int)
            or capture_width <= 0
            or isinstance(capture_height, bool)
            or not isinstance(capture_height, int)
            or capture_height <= 0
    ):
        raise ValueError("recording capture width/height must be positive integers")

    # 复用规范化器检查多屏负坐标、正尺寸、viewport 布尔字段和坐标参考系。
    normalize_capture_region(capture_payload.get("region"))
    normalize_recording_viewport(
        capture_payload.get("recording_viewport"),
        fallback_width=capture_width,
        fallback_height=capture_height,
    )
    normalize_coordinate_space(capture_payload.get("coordinate_space"))

    # ------------------------------- 区间与暂停列表 -------------------------------
    # task/pause 是录制时间轴的正式组成部分，缺失时不能推断真实任务或暂停生命周期。
    for field_name in ("task_segments", "pause_segments"):
        field_value = payload.get(field_name)
        if not isinstance(field_value, list):
            raise ValueError(f"recording {field_name} must be a list")
        if any(not isinstance(item, Mapping) for item in field_value):
            raise ValueError(f"recording {field_name} entries must be objects")

    # v1 早期会话尚未写入 training_segments；该可选标注缺失时语义等同于没有训练区间覆盖。
    training_segments = payload.get("training_segments", [])
    if not isinstance(training_segments, list):
        raise ValueError("recording training_segments must be a list")
    if any(not isinstance(item, Mapping) for item in training_segments):
        raise ValueError("recording training_segments entries must be objects")

    # task segment 决定训练中的 user 任务边界，校验索引、状态和 active 生命周期。
    active_task_count = 0
    task_ids: set[str] = set()
    previous_task_end = 0
    active_task_seen = False
    for segment in payload["task_segments"]:
        # task_id 是标注编辑和导出使用的稳定键，不能为空或重复。
        task_id = segment.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in task_ids:
            raise ValueError("recording task_id must be a unique non-empty string")
        task_ids.add(task_id)

        start_step = segment.get("start_step")
        end_step = segment.get("end_step")
        status = segment.get("status")

        if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0:
            raise ValueError("recording task start_step must be a non-negative integer")
        if end_step is not None and (
                isinstance(end_step, bool)
                or not isinstance(end_step, int)
                or end_step < start_step
        ):
            raise ValueError("recording task end_step must be null or an integer not before start_step")
        if status not in TASK_STATUSES:
            raise ValueError(f"recording task status must be one of {sorted(TASK_STATUSES)}")

        # 存储顺序就是时间顺序；重叠或 active 后继续追加段会让同一 step 的任务归属不唯一。
        if active_task_seen or start_step < previous_task_end:
            raise ValueError("recording task segments must be ordered and non-overlapping")

        # 任务文本字段允许为空，但必须保持 JSON 字符串类型。
        for field_name in ("user_instruction", "color", "notes"):
            if not isinstance(segment.get(field_name, ""), str):
                raise ValueError(f"recording task {field_name} must be a string")

        if status == "active":
            # active task 必须保持开放区间，续录进程会从当前 step_count 继续写入该任务。
            active_task_count += 1
            if end_step is not None:
                raise ValueError("recording active task end_step must be null")
            active_task_seen = True
        elif end_step is None:
            # 非 active 状态代表任务已经封口，必须有明确左闭右开结束位置。
            raise ValueError("recording completed task end_step must be an integer")
        else:
            # 下一个 segment 不能从当前已完成任务内部开始。
            previous_task_end = int(end_step)

    if active_task_count > 1:
        raise ValueError("recording session cannot contain more than one active task")

    # ------------------------------- 训练区间和暂停区间 -------------------------------
    training_segment_ids: set[str] = set()
    for segment in training_segments:
        # v1 早期会话没有 training_segment_id；它只服务标注 UI，不参与训练优先级或区间语义。
        segment_id = segment.get("training_segment_id")
        if segment_id is not None:
            # 新版客户端写入 ID 时仍要求非空且唯一，防止后续编辑命中错误区间。
            if not isinstance(segment_id, str) or not segment_id.strip() or segment_id in training_segment_ids:
                raise ValueError("recording training_segment_id must be a unique non-empty string when provided")
            training_segment_ids.add(segment_id)

        start_step = segment.get("start_step")
        end_step = segment.get("end_step")
        if (
                isinstance(start_step, bool)
                or not isinstance(start_step, int)
                or start_step < 0
                or isinstance(end_step, bool)
                or not isinstance(end_step, int)
                or end_step <= start_step
        ):
            raise ValueError("recording training range must satisfy 0 <= start_step < end_step")
        if segment.get("mode") not in {"include", "exclude"}:
            raise ValueError("recording training mode must be include or exclude")
        for field_name in ("reason", "notes"):
            if not isinstance(segment.get(field_name, ""), str):
                raise ValueError(f"recording training {field_name} must be a string")

    pause_ids: set[str] = set()
    for segment in payload["pause_segments"]:
        pause_id = segment.get("pause_id")
        if not isinstance(pause_id, str) or not pause_id.strip() or pause_id in pause_ids:
            raise ValueError("recording pause_id must be a unique non-empty string")
        pause_ids.add(pause_id)

        # duration/resume_step 都是非负整数，bool 不能冒充 0/1。
        for field_name in ("duration_ms", "resume_step"):
            field_value = segment.get(field_name)
            if isinstance(field_value, bool) or not isinstance(field_value, int) or field_value < 0:
                raise ValueError(f"recording pause {field_name} must be a non-negative integer")

        # wall-time 边界必须是可解析 ISO datetime，便于审计暂停发生的真实时刻。
        for field_name in ("started_at_wall_time", "ended_at_wall_time"):
            field_value = segment.get(field_name)
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(f"recording pause {field_name} must be an ISO datetime string")
            try:
                datetime.fromisoformat(field_value)
            except ValueError as exc:
                raise ValueError(f"recording pause {field_name} must be an ISO datetime string") from exc

    # ------------------------------- 单帧覆盖表 -------------------------------
    # 覆盖表以 step_index 字符串为 key；允许字段缺省以兼容尚未标注的早期 session。
    for field_name in ("frame_training_overrides", "frame_intent_overrides"):
        field_value = payload.get(field_name, {})
        if not isinstance(field_value, Mapping):
            raise ValueError(f"recording {field_name} must be an object")
        for raw_step_index, override in field_value.items():
            try:
                step_index = int(raw_step_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"recording {field_name} keys must be non-negative step indices") from exc
            if step_index < 0 or str(step_index) != str(raw_step_index):
                raise ValueError(f"recording {field_name} keys must be canonical non-negative step indices")
            if not isinstance(override, Mapping):
                raise ValueError(f"recording {field_name} values must be objects")

            if field_name == "frame_training_overrides":
                # 单帧训练覆盖与区间使用同一 include/exclude 语义。
                if override.get("mode") not in {"include", "exclude"}:
                    raise ValueError("recording frame training mode must be include or exclude")
                for text_field in ("reason", "notes"):
                    if not isinstance(override.get(text_field, ""), str):
                        raise ValueError(f"recording frame training {text_field} must be a string")
                continue

            # 意图覆盖只允许显式空标签或非空文本，两者在训练 target 中具有不同语义。
            intent_mode = override.get("mode", "empty")
            if intent_mode not in {"empty", "text"}:
                raise ValueError("recording frame intent mode must be empty or text")
            intent_text = override.get("text", "")
            if not isinstance(intent_text, str):
                raise ValueError("recording frame intent text must be a string")
            if intent_mode == "text" and not intent_text.strip():
                raise ValueError("recording text intent override must contain non-empty text")

    # ------------------------------- 可选客户端标注与训练配置 -------------------------------
    annotation = payload.get("annotation", {})
    if not isinstance(annotation, Mapping):
        raise ValueError("recording annotation must be an object")
    intent_presets = annotation.get("intent_text_presets", [])
    if (
            isinstance(intent_presets, (str, bytes))
            or not isinstance(intent_presets, Sequence)
            or any(not isinstance(item, str) or not item.strip() for item in intent_presets)
    ):
        raise ValueError("recording intent_text_presets must be an array of non-empty strings")

    training = payload.get("training", {})
    if not isinstance(training, Mapping):
        raise ValueError("recording training must be an object")
    action_space = training.get("action_space", "absolute_pointer")
    if action_space not in {"absolute_pointer", "relative_mouse"}:
        raise ValueError("recording training.action_space must be absolute_pointer or relative_mouse")


def active_task(segments: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    # 从后向前找最近一个 active task。
    for segment in reversed(segments):
        if segment.get("status") == "active":
            return segment
    return None


def next_id(prefix: str, records: Sequence[Mapping[str, Any]], field_name: str) -> str:
    # existing_ids 保存已经持久化的真实 ID，记录被删除或重排后也不能生成重复值。
    existing_ids = {
        str(record[field_name])
        for record in records
        if field_name in record
    }

    # max_suffix 从符合 <prefix>_<digits> 约定的 ID 中取最大数字后缀。
    id_prefix = f"{prefix}_"
    max_suffix = 0
    for identifier in existing_ids:
        suffix = identifier.removeprefix(id_prefix)
        if identifier.startswith(id_prefix) and suffix.isdigit():
            max_suffix = max(max_suffix, int(suffix))

    # 从最大历史后缀继续递增，并防御异常数据中已经占用候选 ID 的情况。
    candidate_suffix = max_suffix + 1
    candidate = f"{prefix}_{candidate_suffix:06d}"
    while candidate in existing_ids:
        candidate_suffix += 1
        candidate = f"{prefix}_{candidate_suffix:06d}"
    return candidate


def relative_posix(path: Path, root: Path) -> str:
    # JSON 中统一使用 POSIX 风格相对路径。
    return path.relative_to(root).as_posix()


def now_local() -> datetime:
    # 返回带本地时区信息的 datetime。
    return datetime.now().astimezone()


def next_session_metadata_updated_at(
        previous_value: object,
        *,
        now: datetime | None = None,
) -> str:
    """生成严格晚于前一版本的 ISO 时间，统一录制器与标注编辑器的并发版本。"""

    # current 默认使用本机时区 aware datetime；测试和 writer 可注入同一受控 wall clock。
    current = now_local() if now is None else now
    if not isinstance(current, datetime):
        raise ValueError("recording metadata clock must return datetime")

    # naive datetime 按本机时区解释，正式 session.json 始终持久化可比较的 aware ISO 值。
    if current.tzinfo is None:
        current = current.astimezone()

    # previous_value 缺失或损坏时仍返回当前合法 ISO；完整 schema 会在写入前再次校验。
    previous: datetime | None = None
    if isinstance(previous_value, str):
        try:
            previous = datetime.fromisoformat(previous_value)
        except ValueError:
            previous = None

    if previous is not None:
        # 老会话可能使用 naive ISO；按 current 时区补齐后再比较，避免 aware/naive TypeError。
        if previous.tzinfo is None:
            previous = previous.replace(tzinfo=current.tzinfo)

        # 系统时钟回拨或同一微秒连续写入时至少推进 1 微秒，保证 stale editor 必定被识别。
        if current <= previous:
            current = previous + timedelta(microseconds=1)

    # ISO 文本既供人工审计，也直接作为 optimistic concurrency token。
    return current.isoformat()


def default_session_id(created_at: str) -> str:
    # session_id 从 ISO 时间字符串生成文件系统友好的紧凑字符串。
    compact = created_at.replace("-", "").replace(":", "").replace("+", "_").replace(".", "_")
    return compact
