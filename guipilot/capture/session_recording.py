from __future__ import annotations

import io
import json
import re
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from guipilot.capture.continuous import ContinuousCaptureConfig
from guipilot.capture.input_state import GuiInputSnapshot
from guipilot.capture.history_transaction import JOURNAL
from guipilot.config_defaults import DEFAULT_CONTINUOUS_CAPTURE_FPS
from guipilot.task_hierarchy import session_task_roles
from guipilot.window_policy import PREDICTION_LEAD_MS, validate_mouse_move_interval, validate_prediction_window

# 单一录制结构：独立观察帧与事件流，不再按历史版本分支。
RECORDING_SESSION_SCHEMA = "guipilot.recording_session"

RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES = "continuous_frames_with_input_events"

# 默认文件/目录名，训练和客户端都按这些名字读取录制产物。
DEFAULT_STEPS_NAME = "steps.jsonl"
DEFAULT_EVENTS_NAME = "events.jsonl"
DEFAULT_SESSION_NAME = "session.json"
DEFAULT_FRAME_DIR = "frames"
DEFAULT_THUMBNAIL_DIR = "thumbnails"

# 客户端关闭时保存未提交逐帧编辑的恢复文件；它属于对应 steps.jsonl，覆盖会话时必须一起删除。
PENDING_STEP_EDITS_RECOVERY_NAME = ".guipilot-pending-step-edits.json"

# 任务段只允许这些状态；active 表示尚未结束。
TASK_STATUSES = frozenset({"active", "achieved", "failed", "aborted", "invalid"})
TASK_PRESET_COUNT = 4

# 意图文本来源用于区分人工、自动、模型或导入标注。
INTENT_SOURCES = frozenset({"human", "auto", "model", "imported"})

# 录制鼠标坐标统一写入捕获区域的 1500x1500 参考坐标系，避免和原始窗口大小强绑定。
RECORDING_CURSOR_COORDINATE = "capture_region_normalized"
DEFAULT_COORDINATE_REFERENCE_WIDTH = 1500
DEFAULT_COORDINATE_REFERENCE_HEIGHT = 1500

# 滚轮增量归属于“上一帧到当前帧”区间；训练读取 target snapshot 时据此生成当前 transition。
WHEEL_DELTA_INTERVAL = "previous_step_to_current_step"


def _pixel_key(frame: np.ndarray) -> tuple:
    """Exact RGB identity for this recording segment, without retaining pixels."""
    return (*frame.shape, sha256(np.ascontiguousarray(frame)).digest())


@dataclass(frozen=True, slots=True)
class PreparedRecordingPNG:
    """Immutable PNG bytes and deduplication key, never a published file."""
    pixels: np.ndarray
    key: tuple
    data: bytes


def prepare_recording_png(frame: np.ndarray, compress_level: int) -> PreparedRecordingPNG:
    # Workers read leased RGB only. Names, de-duplication, writes and rollback
    # stay with the single FIFO commit thread.
    from PIL import Image

    frame = validate_rgb_frame(frame)
    with Image.fromarray(frame) as image, io.BytesIO() as stream:
        image.save(stream, format="PNG", compress_level=compress_level)
        return PreparedRecordingPNG(frame, _pixel_key(frame), stream.getvalue())


def normalize_task_presets(values: Sequence[str]) -> tuple[str, ...]:
    """Normalize fixed wheel slots without shifting later shortcuts."""
    if (isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            or len(values) > TASK_PRESET_COUNT or any(not isinstance(item, str) for item in values)):
        raise ValueError(f"task_presets must contain up to {TASK_PRESET_COUNT} strings")
    slots = [""] * TASK_PRESET_COUNT
    for index, value in enumerate(values):
        text = value.strip()
        if text and text not in slots:
            slots[index] = text
    return tuple(slots)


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


@dataclass(frozen=True, slots=True)
class RecordingInputEvent:
    """One ordered raw-input edge independent from visual observations."""

    event_index: int
    timestamp_ms: int
    timestamp_us: int
    event_type: str
    input_state: dict[str, Any]
    timestamp_source: str | None = None
    prediction_observation: dict[str, Any] | None = None
    # 录制者的学习/探索操作。只用作后续历史，不是模型的监督目标。
    context_only: bool = False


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
    """管理一个录制会话的元数据、帧文件和追加式 Step 时间轴。"""

    def __init__(
            self,
            output_dir: str | Path,
            *,
            session_id: str | None = None,
            title: str = "",
            description: str = "",
            system_prompt: str,
            initial_task: str | None = None,
            continue_history: bool = False,
            source: str = "screen",
            capture_width: int | None = None,
            capture_height: int | None = None,
            capture_region: Mapping[str, int] | None = None,
            coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
            coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
            app: Mapping[str, Any] | None = None,
            keymap: Mapping[str, Any] | None = None,
            thumbnail_enabled: bool = False,
            thumbnail_max_side: int = 256,
            png_compression_level: int = 3,
            overwrite: bool = False,
            continuous_capture: Mapping[str, Any] | None = None,
            time_fn: Callable[[], float] | None = None,
            wall_time_fn: Callable[[], datetime] | None = None,
    ) -> None:
        # None lets a headless caller resume an interrupted task; "" explicitly starts a blank one.
        if initial_task is not None and not isinstance(initial_task, str):
            raise ValueError("initial_task must be a string or None")
        self._initial_task = initial_task.strip() if initial_task is not None else None
        if type(continue_history) is not bool:
            raise ValueError("continue_history must be a boolean")
        self._first_step_pending = True

        # ------------------------------- 校验图像输出参数 -------------------------------

        # thumbnail_max_side 控制可选逐帧缩略图的最长边，必须是真实正整数。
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

        # ------------------------------- 校验录制模式开关 -------------------------------

        # thumbnail_enabled 决定写原始帧时是否同步生成一份逐帧缩略图。
        if not isinstance(thumbnail_enabled, bool):
            raise ValueError("thumbnail_enabled must be a boolean")

        # overwrite 决定是否在初始化期间清空已有会话产物，必须保持真实 JSON boolean 语义。
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")

        requested_continuous_capture = normalize_continuous_capture_config(continuous_capture)

        # ------------------------------- 校验会话身份与文本 -------------------------------

        # 可选 session_id 若显式提供，必须是非空字符串；空值不能悄悄触发自动 ID。
        if session_id is not None and (
                not isinstance(session_id, str)
                or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string when provided")

        # session 文本字段保持原始 JSON string 类型，禁止不可逆字符串化复杂对象。
        for field_name, field_value in (
                ("title", title),
                ("description", description),
                ("source", source),
        ):
            if not isinstance(field_value, str):
                raise ValueError(f"{field_name} must be a string")

        # source 会进入 session.capture.source，空字符串无法说明帧的真实来源。
        if not source.strip():
            raise ValueError("source cannot be empty")

        # system_prompt 是当前会话唯一的系统级模型定位，当前协议不允许缺失或为空。
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string")

        # requested_system_prompt 去除首尾空白后作为会话唯一值写入或覆盖。
        requested_system_prompt = system_prompt.strip()

        # ------------------------------- 校验结构化元数据 -------------------------------

        # app/keymap 是写入 session.json 的对象字段，falsey list 也不能被当成空对象接受。
        if app is not None and not isinstance(app, Mapping):
            raise ValueError("app must be an object when provided")
        if keymap is not None and not isinstance(keymap, Mapping):
            raise ValueError("keymap must be an object when provided")

        # ------------------------------- 校验可注入时钟 -------------------------------

        # 时钟注入只允许 callable，避免初始化完成后首次计时时才以模糊 TypeError 失败。
        if time_fn is not None and not callable(time_fn):
            raise ValueError("time_fn must be callable when provided")
        if wall_time_fn is not None and not callable(wall_time_fn):
            raise ValueError("wall_time_fn must be callable when provided")

        # ------------------------------- 校验捕获几何尺寸 -------------------------------

        # capture_width/height 必须成对出现并保持正整数；capture_region 存在时也不能把非法值写入元数据。
        if (capture_width is None) != (capture_height is None):
            raise ValueError(
                "capture_width and capture_height must both be provided or both be None"
            )

        # 宽高描述本轮录制帧的像素尺寸；续录后的历史帧仍由各自 Step 保存实际宽高。
        if capture_width is not None and (
                isinstance(capture_width, bool)
                or not isinstance(capture_width, Integral)
                or capture_width <= 0
                or isinstance(capture_height, bool)
                or not isinstance(capture_height, Integral)
                or capture_height <= 0
        ):
            raise ValueError("capture_width and capture_height must be positive integers")

        # ------------------------------- 固定会话文件布局 -------------------------------

        # output_dir 是 session.json、steps.jsonl、frames/ 和 thumbnails/ 的共同根目录。
        self.output_dir = Path(output_dir)
        if (self.output_dir / JOURNAL).exists():
            raise RuntimeError("历史段操作尚未完成，请先从标注页载入会话进行恢复")

        # 四个路径在 Writer 生命周期内保持不变，续录和覆盖都操作同一组位置。
        self.session_path = self.output_dir / DEFAULT_SESSION_NAME
        self.steps_path = self.output_dir / DEFAULT_STEPS_NAME
        self.events_path = self.output_dir / DEFAULT_EVENTS_NAME
        self.predictions_dir = self.output_dir / "predictions"
        if self.predictions_dir.is_symlink() or self.predictions_dir.is_junction():
            raise ValueError("prediction images must stay inside the recording directory")
        self.frames_dir = self.output_dir / DEFAULT_FRAME_DIR
        self.thumbnails_dir = self.output_dir / DEFAULT_THUMBNAIL_DIR

        # ------------------------------- 规范化捕获与坐标协议 -------------------------------

        # capture_region 同时定义实际屏幕捕获区域和鼠标坐标归一化区域。
        requested_capture_region = normalize_capture_region(capture_region)

        # coordinate_space 记录鼠标坐标参考系，默认 1500x1500。
        requested_coordinate_space = normalize_coordinate_space(
            {
                "reference_width": coordinate_reference_width,
                "reference_height": coordinate_reference_height,
            }
        )

        # capture_region 是后续每个 input snapshot 转换鼠标坐标时使用的唯一物理矩形。
        self.capture_region = requested_capture_region
        # A real input edge may be queued before the first step is committed.
        self._input_frame_size: tuple[int, int] | None = None

        # coordinate_space 固定归一化坐标的名称、参考宽高、原点和单位。
        self.coordinate_space = requested_coordinate_space

        # app 保存窗口、进程和焦点等可选上下文；构造副本避免调用方后续原位修改。
        self.app = dict(app or {})

        # 所有录制都保存独立事件时间线。
        self.continuous_capture = requested_continuous_capture

        # ------------------------------- 保存帧输出策略 -------------------------------

        # 三个字段共同决定 write_frame 是否额外缩放，以及 PNG 编码采用的压缩级别。
        self.thumbnail_enabled = thumbnail_enabled
        self.thumbnail_max_side = int(thumbnail_max_side)
        self.png_compression_level = int(png_compression_level)

        # ------------------------------- 初始化时钟与生命周期 -------------------------------

        # time_fn 提供不受系统时钟调整影响的单调时间，用于 Step 相对时间戳。
        self._time_fn = time_fn or time.perf_counter

        # wall_time_fn 提供带时区的真实时间，用于 created_at、updated_at 和暂停记录。
        self._wall_time_fn = wall_time_fn or now_local

        # _closed 保证 close 幂等；暂停字段只在 pause/resume 区间内持有起点。
        self._closed = False
        self._pause_started_wall_time: datetime | None = None
        self._pause_started_perf: float | None = None
        self._paused_effective_ms = 0

        # ------------------------------- 创建目录并处理覆盖模式 -------------------------------

        # 确保 session、frames、thumbnails 目录存在。
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)

        # overwrite=True 时先删除旧 session 元数据、steps、帧和缩略图缓存。
        if overwrite:
            self.clear_existing_artifacts()

        # ------------------------------- 校验目录事务完整性 -------------------------------

        # 没有 session.json 却存在旧 JSONL/帧时，不能把孤立产物静默解释成一个新 session。
        if not self.session_path.exists() and (
                self.steps_path.exists()
                or self.events_path.exists()
                or next(self.predictions_dir.glob("event_*.png"), None) is not None
                or next(self.frames_dir.glob("frame_*.png"), None) is not None
                or next(self.thumbnails_dir.glob("frame_*.png"), None) is not None
        ):
            raise FileExistsError(
                "recording output contains artifacts without session.json; "
                "restore session.json or use overwrite=True"
            )

        # ------------------------------- 读取已有会话元数据 -------------------------------

        # session.json 存在表示续录；不存在表示需要构造一份全新的会话协议。
        existing_session = (
            load_json_file(self.session_path)
            if self.session_path.exists()
            else None
        )

        if existing_session is None:
            # ------------------------------- 构造新会话身份与时间 -------------------------------

            # 新 session 使用规范本地时区时间作为 created_at/updated_at。
            created_at = next_session_metadata_updated_at(None, now=self._wall_time_fn())

            # ------------------------------- 构造新 session.json 内存对象 -------------------------------

            # _session_payload 是 session.json 的完整内存副本。
            self._session_payload = {
                "schema": RECORDING_SESSION_SCHEMA,
                "session": {
                    "session_id": session_id or default_session_id(created_at),
                    "created_at": created_at,
                    "updated_at": created_at,
                    "title": title,
                    "description": description,
                    # system_prompt 由录制页显式提供，并作为整个会话唯一的系统级提示词。
                    "system_prompt": requested_system_prompt,
                    # recorder 固定帧触发策略、原图编码协议和可选缩略图协议。
                    "recorder": {
                        "capture_mode": RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES,
                        # frame_storage 描述 frames/ 下所有原始帧共享的无损编码格式。
                        "frame_storage": {
                            "format": "png",
                            "mode": "lossless",
                            "extension": ".png",
                            "compression_level": self.png_compression_level,
                        },
                        "thumbnail_enabled": self.thumbnail_enabled,
                        "thumbnail_max_side": self.thumbnail_max_side,
                        "continuous_capture": requested_continuous_capture,
                    },
                    # capture 保存原始帧尺寸、唯一物理捕获矩形和鼠标归一化参考系。
                    "capture": {
                        "source": source,
                        "width": capture_width,
                        "height": capture_height,
                        "region": self.capture_region,
                        "coordinate_space": self.coordinate_space,
                    },
                    # app 是可选运行环境快照；keymap 固定录制键码到规范动作键名的映射。
                    "app": dict(self.app),
                    "keymap": dict(keymap or default_recording_keymap()),
                },
                # 第一帧提交时同时发布初始任务。未命名段也有独立 ID。
                "task_segments": [],
                # 即使槽位为空也要显式保存，避免标注页的逐帧意图变成快捷任务。
                "annotation": {"task_presets": [""] * TASK_PRESET_COUNT},
                # training_segments 保存训练包含/排除区间，默认没有人工覆盖。
                "training_segments": [],
                # frame_training_overrides 保存逐帧训练有效性覆盖，键为 Step 下标文本。
                "frame_training_overrides": {},
                # pause_segments 只记录显式暂停区间，不把暂停时长计入 Step 时间轴。
                "pause_segments": [],
                # steps_path 使用相对路径，允许整个会话目录移动后继续读取。
                "steps_path": DEFAULT_STEPS_NAME,
                "events_path": DEFAULT_EVENTS_NAME,
            }
        else:
            # ------------------------------- 载入并校验已有会话 -------------------------------

            # 已有 session 必须完整符合当前结构。
            validate_session_payload(existing_session)

            # load_json_file 已返回独立 dict；续录期间只修改当前会话的可变元数据。
            self._session_payload = existing_session

            existing_continuous_capture = normalize_continuous_capture_config(
                self._session_payload["session"]["recorder"].get("continuous_capture"),
                required=True,
            )
            # 实际时间戳决定样本对齐，采样率、缓冲等参数无需跨录制保持不变。
            if requested_continuous_capture["observation_timing"] != existing_continuous_capture["observation_timing"]:
                raise ValueError(
                    "continuous capture config does not match existing session: "
                    "observation_timing differs; use a new directory or explicitly overwrite"
                )

            # ------------------------------- 读取已有坐标协议 -------------------------------

            # capture_payload 保存最近一次录制区域，以及整个会话共用的归一化参考系。
            capture_payload = self._session_payload["session"].get("capture", {})
            existing_coordinate_space = normalize_coordinate_space(
                capture_payload.get("coordinate_space")
            )

            # ------------------------------- 校验续录不变量 -------------------------------

            # 所有 Step 已经写入归一化坐标；只有参考宽高变化会改变历史动作的解释方式。
            if requested_coordinate_space != existing_coordinate_space:
                raise ValueError(
                    "coordinate reference does not match existing session; "
                    "start a new session or use --overwrite"
                )

            # 坐标参考系仍沿用会话首次创建时固定的 1500 × 1500 协议。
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

        # ------------------------------- 初始化时间轴摘要状态 -------------------------------

        # 首尾 Step payload 只各保留一份，供结束摘要和续录检查使用。
        self._first_step_payload: dict[str, Any] | None = None
        self._last_step_payload: dict[str, Any] | None = None

        # dt 聚合字段由 scan_steps 初始化，后续每次成功提交 Step 时以 O(1) 更新。
        self._dt_count = 0
        self._dt_sum_ms = 0
        self._dt_min_ms: int | None = None
        self._dt_max_ms: int | None = None

        # ------------------------------- 扫描并恢复已有时间轴 -------------------------------

        # 扫描已有 steps，确认 JSONL 尾部和帧文件一致，并取得有效 step_count。
        self._valid_step_count, self._last_timestamp_ms = self.scan_steps()
        (
            self._valid_event_count,
            self._last_event_timestamp_ms,
            self._last_event_timestamp_us,
        ) = self.scan_input_events()

        # Offsets are physical row positions, not timestamps. A writer opened
        # after a crash must never claim earlier unsealed rows as its own.
        self._segment_start_step = self._valid_step_count
        self._segment_start_event = self._valid_event_count
        self._prediction_images: dict[tuple, dict[str, Any]] = {}
        self.prediction_observation_count = 0
        self.prediction_new_image_count = 0
        closed = self._session_payload["session"]["recorder"].get("recording_segments", ())
        # Never infer continuity for unsealed/crashed material. In-session
        # pauses seal the input timeline but keep completed history.
        self._continue_history = bool(
            continue_history and closed and self._valid_step_count
            and closed[-1]["end_step"] == self._valid_step_count
            and closed[-1]["end_event"] == self._valid_event_count
        )
        if closed and (closed[-1]["end_step"] > self._valid_step_count
                       or closed[-1]["end_event"] > self._valid_event_count):
            raise ValueError("recording_segments exceed the committed timeline")
        tasks = self._session_payload["task_segments"]
        validate_task_coverage(tasks, self._valid_step_count)

        # 续录配置与首条成功写入的帧/事件一起发布。仅打开目录、修改标注或采集启动
        # 失败都不能改变上一次实际使用的参数及会话级提示词。
        self._pending_append: dict[str, Any] | None = None
        if existing_session is not None:
            capture = dict(capture_payload, width=capture_width, height=capture_height,
                           region=requested_capture_region)
            recorder = dict(existing_recorder, continuous_capture=requested_continuous_capture)
            previous = _capture_profile(capture_payload, existing_continuous_capture)
            current = _capture_profile(capture, requested_continuous_capture)
            segments = existing_recorder.get("capture_segments")
            if segments and (
                segments[-1]["start_step"] > self._valid_step_count
                or segments[-1]["start_event"] > self._valid_event_count
                or (segments[-1]["start_step"], segments[-1]["start_event"])
                == (self._valid_step_count, self._valid_event_count)
            ):
                raise ValueError("capture_segments exceed the committed timeline")
            if previous != current and (self._valid_step_count or self._valid_event_count):
                # 相同参数的相邻录制共用一条记录。首次改配置时才为历史数据补起点。
                recorder["capture_segments"] = [
                    *(segments or [dict(previous, start_step=0, start_event=0)]),
                    dict(current, start_step=self._valid_step_count, start_event=self._valid_event_count),
                ]
            self._pending_append = dict(
                capture=capture, recorder=recorder, system_prompt=requested_system_prompt,
            )

        # ------------------------------- 清理未提交帧产物 -------------------------------

        # 崩溃可能留下尚未提交到 JSONL 的尾部 PNG 或临时文件；续录前统一清理。
        self.cleanup_uncommitted_frame_artifacts(self._valid_step_count)
        self._cleanup_predictions(first_uncommitted=self._valid_event_count)

        # ------------------------------- 恢复单调时间原点 -------------------------------

        # 通过 last_timestamp_ms 反推 start_perf，使 append 后新 timestamp 连续。
        now_perf = self._time_fn()
        elapsed_session_seconds = (
            self._last_timestamp_ms / 1000.0
            if self._last_timestamp_ms is not None
            else 0.0
        )
        self._start_perf = now_perf - elapsed_session_seconds

        # ------------------------------- 打开提交日志并刷新 session -------------------------------

        # steps.jsonl 以 append 模式打开，write_step 每次写一行。
        self._steps_handle = self.steps_path.open("a", encoding="utf-8")
        self._events_handle = self.events_path.open("a", encoding="utf-8")

        try:
            if existing_session is None:
                self.write_session()
        except BaseException:
            # session.json 提交失败时关闭刚打开的 JSONL，避免半初始化 Writer 泄漏句柄。
            self._steps_handle.close()
            if self._events_handle is not None:
                self._events_handle.close()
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
    def event_count(self) -> int:
        return self._valid_event_count

    @property
    def last_event_timestamp_ms(self) -> int | None:
        return self._last_event_timestamp_ms

    @property
    def current_segment_last_event_us(self) -> int | None:
        """After flush, only count events written in the open recording span."""
        return self._last_event_timestamp_us if self.event_count > self._segment_start_event else None

    @property
    def last_recording_end_us(self) -> int | None:
        segments = self._session_payload["session"]["recorder"].get("recording_segments", ())
        return segments[-1]["end_us"] if segments else None

    def finish_recording_segment(self, *, end_us: int, link_next: bool = False) -> None:
        """Seal only flushed rows. The stop clock is independent of the optional final image."""
        self.ensure_open()
        if type(end_us) is not int or end_us < 0:
            raise ValueError("recording segment end_us must be a non-negative integer")
        if (self._segment_start_step, self._segment_start_event) == (self.step_count, self.event_count):
            return
        # Keep the physical clock unchanged. A committed event on this exact
        # tick belongs to this span; the reader supplies its exclusive bound.
        last_event_us = self.current_segment_last_event_us
        if last_event_us is not None and end_us < last_event_us:
            raise ValueError("recording segment ends before its last input event")
        recorder = self._session_payload["session"]["recorder"]
        segments = recorder.setdefault("recording_segments", [])
        segments.append({
            "start_step": self._segment_start_step,
            "start_event": self._segment_start_event,
            "end_step": self.step_count,
            "end_event": self.event_count,
            "end_us": end_us,
            "history_break": not self._continue_history,
        })
        try:
            self.write_session()
        except BaseException:
            segments.pop()
            if not segments:
                del recorder["recording_segments"]
            raise
        self._segment_start_step, self._segment_start_event = self.step_count, self.event_count
        self._continue_history = link_next
        self._prediction_images.clear()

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
            prepared_png: PreparedRecordingPNG | None = None,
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
        frame_ref, frame_path, thumbnail_path = self.write_frame(frame, step_index, prepared_png=prepared_png)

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
        if "prediction_window_ms" in self.continuous_capture:
            self._prediction_images.setdefault(prepared_png.key if prepared_png else _pixel_key(frame), dict(
                path=frame_ref.path, width=frame_ref.width, height=frame_ref.height))

        # 时间轴摘要只保存首尾 payload 和 transition dt 标量，内存不会随录制时长增长。
        step_payload = step_to_dict(
            step,
        )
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

    def bind_input_frame_size(self, width: int, height: int) -> None:
        """Use the ready capture's geometry for full-screen events, even before step 0."""
        if width <= 0 or height <= 0:
            raise ValueError("input frame dimensions must be positive")
        self._input_frame_size = (width, height)

    def write_input_event(
            self,
            *,
            timestamp_ms: int,
            timestamp_us: int | None = None,
            event_type: str,
            input_snapshot: GuiInputSnapshot | None = None,
            input_state: Mapping[str, Any] | None = None,
            prediction_frame: np.ndarray | None = None,
            prediction_capture_us: int | None = None,
            prepared_png: PreparedRecordingPNG | None = None,
            context_only: bool = False,
    ) -> RecordingInputEvent:
        """Append one input edge independently from captured frames."""

        self.ensure_open()
        if type(context_only) is not bool:
            raise ValueError("context_only must be a boolean")
        # Like write_step(), reject paused writes before allocating a prediction
        # PNG or reopening the just-sealed recording span with a stray event.
        if self._pause_started_wall_time is not None:
            raise RuntimeError("cannot write input events while recording is paused")
        if (input_snapshot is None) == (input_state is None):
            raise ValueError("provide exactly one of input_snapshot or input_state")
        if (
                isinstance(timestamp_ms, bool)
                or not isinstance(timestamp_ms, Integral)
                or timestamp_ms < 0
        ):
            raise ValueError("event timestamp_ms must be a non-negative integer")
        resolved_timestamp_ms = int(timestamp_ms)
        if timestamp_us is not None and (
                isinstance(timestamp_us, bool)
                or not isinstance(timestamp_us, Integral)
        ):
            raise ValueError("event timestamp_us must be an integer")
        resolved_timestamp_us = (
            resolved_timestamp_ms * 1_000
            if timestamp_us is None
            else int(timestamp_us)
        )
        if (
                resolved_timestamp_us < 0
                or (
                    self._last_event_timestamp_us is not None
                    and resolved_timestamp_us < self._last_event_timestamp_us
                )
        ):
            raise ValueError("event timestamp_us must be a non-decreasing integer")
        if resolved_timestamp_us // 1_000 != resolved_timestamp_ms:
            raise ValueError("event timestamp_ms must equal timestamp_us // 1000")
        if (
                self._last_event_timestamp_ms is not None
                and resolved_timestamp_ms < self._last_event_timestamp_ms
        ):
            raise ValueError("event timestamp_ms cannot move backwards")
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")

        if input_state is not None:
            state = normalize_recording_input_state(input_state)
        else:
            assert input_snapshot is not None
            capture_payload = (self._pending_append or self._session_payload["session"])["capture"]
            last_frame = (
                self._last_step_payload.get("frame")
                if self._pending_append is None and isinstance(self._last_step_payload, Mapping)
                else None
            )
            frame_width = int(
                (last_frame.get("width") if isinstance(last_frame, Mapping) else None)
                or capture_payload.get("width")
                or 1
            )
            frame_height = int(
                (last_frame.get("height") if isinstance(last_frame, Mapping) else None)
                or capture_payload.get("height")
                or 1
            )
            if self._input_frame_size is not None:
                frame_width, frame_height = self._input_frame_size
            state = input_state_from_snapshot(
                input_snapshot,
                frame_width=frame_width,
                frame_height=frame_height,
                capture_region=self.capture_region,
                coordinate_reference_width=self.coordinate_space["reference_width"],
                coordinate_reference_height=self.coordinate_space["reference_height"],
                app=self.app,
            )

        prediction = new_path = None
        if prediction_frame is not None:
            # An optional, event-triggered look-back is earlier than the
            # near-edge review frame. Linking it to a Step would reorder Steps.
            target_us = resolved_timestamp_us - PREDICTION_LEAD_MS * 1000
            if type(prediction_capture_us) is not int or not 0 <= prediction_capture_us <= target_us:
                raise ValueError("prediction image must be available by the prediction cutoff")
            pixels = validate_rgb_frame(prediction_frame)
            if prepared_png is not None and prepared_png.pixels is not pixels:
                raise ValueError("prepared prediction does not belong to this frame")
            key = prepared_png.key if prepared_png else _pixel_key(pixels)
            ref = self._prediction_images.get(key)
            if ref is None:
                self.predictions_dir.mkdir(exist_ok=True)
                new_path = self.predictions_dir / f"event_{self._valid_event_count:08d}.png"
                if new_path.exists():
                    raise FileExistsError(f"prediction image already exists: {new_path}")
                save_png_atomically(new_path, pixels, compress_level=2, prepared_png=prepared_png)
                ref = dict(path=relative_posix(new_path, self.output_dir),
                           width=int(pixels.shape[1]), height=int(pixels.shape[0]))
            prediction = dict(sample_us=target_us, capture_ended_us=prediction_capture_us,
                              observation_timestamp_us=prediction_capture_us, frame=dict(ref))
        elif prediction_capture_us is not None or prepared_png is not None:
            raise ValueError("prediction capture time requires an image")
        event = RecordingInputEvent(
            event_index=self._valid_event_count,
            timestamp_ms=resolved_timestamp_ms,
            timestamp_us=resolved_timestamp_us,
            event_type=event_type.strip(),
            input_state=state,
            timestamp_source=input_snapshot.timestamp_source if input_snapshot is not None else None,
            prediction_observation=prediction,
            context_only=context_only,
        )
        assert self._events_handle is not None
        try:
            append_jsonl_payload_transactionally(
                self._events_handle,
                input_event_to_dict(event),
                description=f"recording input event {event.event_index}",
                after_flush=self._commit_append_metadata,
            )
        except RecordingStepCommitError as exc:
            if exc.rollback_succeeded and new_path is not None:
                new_path.unlink(missing_ok=True)
            raise
        if prediction is not None:
            self.prediction_observation_count += 1
            if new_path is not None:
                self._prediction_images[key] = ref
                self.prediction_new_image_count += 1
        self._valid_event_count += 1
        self._last_event_timestamp_ms = resolved_timestamp_ms
        self._last_event_timestamp_us = resolved_timestamp_us
        return event

    def start_task(self, user_instruction: str, *, color: str = "", notes: str = "") -> dict[str, Any]:
        # task segment 用于记录用户任务范围。
        self.ensure_open()

        # 空任务文本表示已经建立边界、但意图留待后续补充；字段本身仍必须是字符串。
        if not isinstance(user_instruction, str):
            raise ValueError("user_instruction must be a string")
        if not isinstance(color, str) or not isinstance(notes, str):
            raise ValueError("task color and notes must be strings")

        # 同一时间只允许一个 active task。
        if active_task(self._session_payload["task_segments"]) is not None:
            raise ValueError("cannot start a new task while another task is active")

        # task_id 按当前记录数量生成稳定递增编号。
        task_id = next_id("task", self._session_payload["task_segments"], "task_id")
        segment = _task_segment(task_id, self._valid_step_count,
                                instruction=user_instruction.strip(), color=color, notes=notes)

        # task 起点是当前 step_count，end_step 在 finish_task 时补齐。
        self._session_payload["task_segments"].append(segment)
        try:
            # 只有 session.json 原子替换成功后，新增 task 才算提交。
            self.write_session()
        except BaseException:
            # 持久化失败时回滚内存列表，调用方可以修复 I/O 后安全重试。
            self._session_payload["task_segments"].pop()
            raise
        self._initial_task = None
        return dict(segment)

    def switch_task(
            self,
            user_instruction: str,
            *,
            color: str = "",
            notes: str = "",
    ) -> dict[str, Any]:
        """在当前已提交 Step 边界结束旧任务，并立即开始新的命名或未命名任务段。"""

        # ------------------------------- 校验切段参数 -------------------------------

        self.ensure_open()
        if not isinstance(user_instruction, str):
            raise ValueError("user_instruction must be a string")
        if not isinstance(color, str) or not isinstance(notes, str):
            raise ValueError("task color and notes must be strings")

        # ------------------------------- 构造原子切段结果 -------------------------------

        segments = self._session_payload["task_segments"]
        previous_segments = json.loads(json.dumps(segments, ensure_ascii=False))
        boundary_step = self._valid_step_count
        current = active_task(segments)

        # 同一 Step 边界连续选择时直接替换尚未覆盖任何帧的活动段，避免产生零长度历史项。
        if current is not None and int(current["start_step"]) == boundary_step:
            current["user_instruction"] = user_instruction.strip()
            current["color"] = color
            current["notes"] = notes
            new_segment = current
        else:
            # 已有活动段在当前提交边界封口；没有活动段时直接开始新段。
            if current is not None:
                current["end_step"] = boundary_step
                current["status"] = "achieved"

            new_segment = _task_segment(next_id("task", segments, "task_id"), boundary_step,
                                        instruction=user_instruction.strip(), color=color, notes=notes)
            segments.append(new_segment)

        # ------------------------------- 提交或回滚 Session -------------------------------

        try:
            self.write_session()
        except BaseException:
            segments[:] = previous_segments
            raise

        self._initial_task = None
        return dict(new_segment)

    def finish_active_task(self, *, status: str = "achieved") -> dict[str, Any] | None:
        """结束当前活动任务；不存在活动段时保持幂等并返回 None。"""

        # ------------------------------- 校验结束状态 -------------------------------

        self.ensure_open()
        if not isinstance(status, str) or status not in TASK_STATUSES - {"active"}:
            raise ValueError(
                f"task finish status must be one of {sorted(TASK_STATUSES - {'active'})}"
            )

        # ------------------------------- 更新活动任务 -------------------------------

        segments = self._session_payload["task_segments"]
        current = active_task(segments)
        if current is None:
            return None

        previous_segments = json.loads(json.dumps(segments, ensure_ascii=False))
        boundary_step = self._valid_step_count

        # 没有覆盖任何 Step 的活动段没有训练语义，结束时直接移除。
        if int(current["start_step"]) == boundary_step:
            segments.remove(current)
            completed = None
        else:
            current["end_step"] = boundary_step
            current["status"] = status
            completed = current

        # ------------------------------- 提交或回滚 Session -------------------------------

        try:
            self.write_session()
        except BaseException:
            segments[:] = previous_segments
            raise

        return None if completed is None else dict(completed)

    def rename_task(self, task_id: str, user_instruction: str) -> dict[str, Any]:
        """修改已有任务段的意图文本，不改变其时间边界。"""

        # ------------------------------- 定位任务段 -------------------------------

        self.ensure_open()
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(user_instruction, str):
            raise ValueError("user_instruction must be a string")

        segments = self._session_payload["task_segments"]
        task = next(
            (segment for segment in segments if segment.get("task_id") == task_id),
            None,
        )
        if task is None:
            raise ValueError(f"unknown task_id: {task_id}")

        # ------------------------------- 提交文本修改 -------------------------------

        previous_instruction = task["user_instruction"]
        task["user_instruction"] = user_instruction.strip()
        try:
            self.write_session()
        except BaseException:
            task["user_instruction"] = previous_instruction
            raise

        return dict(task)

    def move_task_boundary(
            self,
            boundary_step: int,
            *,
            left_task_id: str | None = None,
            right_task_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """只允许移动两段的共享边界，不能通过单边拖动留下无归属的帧。"""

        # ------------------------------- 校验边界请求 -------------------------------

        self.ensure_open()
        if isinstance(boundary_step, bool) or not isinstance(boundary_step, int):
            raise ValueError("boundary_step must be an integer")
        if not 0 <= boundary_step <= self._valid_step_count:
            raise ValueError("boundary_step must be within the committed timeline")
        if left_task_id is None or right_task_id is None:
            raise ValueError("只能调整相邻任务段之间的共同边界")

        segments = self._session_payload["task_segments"]
        index_by_id = {
            str(segment["task_id"]): index
            for index, segment in enumerate(segments)
        }

        left_index = index_by_id.get(left_task_id)
        right_index = index_by_id.get(right_task_id)
        if left_index is None:
            raise ValueError(f"unknown left task_id: {left_task_id}")
        if right_index is None:
            raise ValueError(f"unknown right task_id: {right_task_id}")
        left, right = segments[left_index], segments[right_index]
        if right_index != left_index + 1 or left["end_step"] != right["start_step"]:
            raise ValueError("shared task boundary requires adjacent tasks")
        right_end = self.step_count if right["end_step"] is None else right["end_step"]
        if not left["start_step"] < boundary_step < right_end:
            raise ValueError("调整边界后两个任务段都应至少保留一帧")
        previous_segments = json.loads(json.dumps(segments, ensure_ascii=False))
        left["end_step"] = right["start_step"] = boundary_step

        # ------------------------------- 提交或回滚 Session -------------------------------

        try:
            self.write_session()
        except BaseException:
            segments[:] = previous_segments
            raise

        return dict(left), dict(right)

    def set_task_presets(self, values: Sequence[str]) -> tuple[str, ...]:
        """Update only the four task shortcuts; never replace per-frame intent history."""
        self.ensure_open()
        slots = normalize_task_presets(values)
        self._write_annotation_presets("task_presets", slots)
        return slots

    def set_intent_text_presets(self, values: Sequence[str]) -> tuple[str, ...]:
        """替换当前会话的常用意图文本，并稳定去重。"""

        # ------------------------------- 规范常用意图 -------------------------------

        self.ensure_open()
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError("intent text presets must be a sequence of strings")

        presets: list[str] = []
        seen: set[str] = set()
        for value in values:
            if not isinstance(value, str):
                raise ValueError("intent text presets must contain only strings")
            clean = value.strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            presets.append(clean)

        self._write_annotation_presets("intent_text_presets", presets)
        return tuple(presets)

    def _write_annotation_presets(self, field: str, values: Sequence[str]) -> None:
        previous = self._session_payload.get("annotation")
        self._session_payload["annotation"] = {**(previous or {}), field: list(values)}
        try:
            self.write_session()
        except BaseException:
            if previous is None:
                self._session_payload.pop("annotation", None)
            else:
                self._session_payload["annotation"] = previous
            raise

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
        for handle in (self._steps_handle, self._events_handle):
            if handle is None:
                continue
            try:
                handle.flush()
            except BaseException as exc:
                if primary_error is None:
                    primary_error = exc
                    primary_traceback = exc.__traceback__

        for handle in (self._steps_handle, self._events_handle):
            if handle is None:
                continue
            try:
                # Each log owns a separate handle; one close failure cannot
                # prevent the other timeline from releasing its descriptor.
                handle.close()
            except BaseException as exc:
                if primary_error is None:
                    primary_error = exc
                    primary_traceback = exc.__traceback__
        # close 尝试完成后立即标记关闭，使重复 close 保持幂等。
        self._closed = True

        # ------------------------------- 刷新 session 元数据 -------------------------------
        if primary_error is None and self._pending_append is None:
            try:
                # 文件句柄已关闭后刷新 session.json；失败仍保持 close 幂等。
                self.write_session()
            except BaseException as exc:
                primary_error = exc
                primary_traceback = exc.__traceback__

        # 回收动作全部尝试完成后，再按原始 traceback 抛出首个异常。
        if primary_error is not None:
            raise primary_error.with_traceback(primary_traceback)

    def write_frame(self, frame: np.ndarray, step_index: int, *,
                    prepared_png: PreparedRecordingPNG | None = None) -> tuple[RecordingFrameRef, Path, Path | None]:
        # frame_path 使用 step_index 零填充命名，保证文件排序和 step 顺序一致。
        height, width, _ = frame.shape
        frame_path = self.frames_dir / f"frame_{step_index:06d}.png"
        if frame_path.exists():
            raise FileExistsError(f"recording frame already exists: {frame_path}")

        # 先写同目录临时文件再原子 replace，进程中断不会留下半张最终 PNG。
        save_png_atomically(frame_path, frame, compress_level=self.png_compression_level,
                            prepared_png=prepared_png)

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

    def _commit_append_metadata(self) -> None:
        if self._pending_append is None:
            return
        previous = self._session_payload["session"]
        self._session_payload["session"] = {**previous, **self._pending_append}
        try:
            self.write_session()
        except Exception:
            self._session_payload["session"] = previous
            raise
        self._pending_append = None

    def _commit_step_metadata(self) -> None:
        """Publish first-frame ownership in the same rollback scope as the frame and capture settings."""
        previous = self._session_payload["task_segments"]
        if not self._first_step_pending and previous and previous[-1]["status"] == "active":
            return
        start = self._valid_step_count
        segments = [dict(item) for item in previous]
        current = active_task(segments)
        if current is not None and self._initial_task is not None:
            if current["start_step"] == start:
                current["user_instruction"] = self._initial_task
            else:
                # A crashed run is not evidence of successfully completing the old task.
                current.update(end_step=start, status="aborted")
                current = None
        if current is None:
            segments.append(_task_segment(next_id("task", segments, "task_id"), start,
                                          instruction=self._initial_task or ""))
        self._session_payload["task_segments"] = segments
        try:
            if self._pending_append is not None:
                self._commit_append_metadata()
            elif segments != previous:
                self.write_session()
        except BaseException:
            self._session_payload["task_segments"] = previous
            raise
        self._first_step_pending = False
        self._initial_task = None

    def append_step(self, step: RecordingStep) -> None:
        append_jsonl_payload_transactionally(
            self._steps_handle,
            step_to_dict(step),
            description=f"recording step {step.step_index}",
            after_flush=self._commit_step_metadata,
        )

    def scan_input_events(self) -> tuple[int, int | None, int | None]:
        if not self.events_path.exists():
            return 0, None, None

        count = 0
        last_timestamp_ms: int | None = None
        last_timestamp_us: int | None = None
        with self.events_path.open("r+b") as handle:
            line_number = 0
            valid_tail_needs_newline = False
            while True:
                line_start = handle.tell()
                raw_line = handle.readline()
                if raw_line == b"":
                    break
                line_number += 1
                stripped = raw_line.strip()
                if not stripped:
                    raise ValueError(
                        f"{self.events_path}:{line_number}: blank JSONL input event"
                    )
                try:
                    payload = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    rest = handle.read()
                    if not raw_line.endswith(b"\n") and not rest.strip():
                        handle.seek(line_start)
                        handle.truncate()
                        break
                    raise ValueError(
                        f"{self.events_path}:{line_number}: corrupt JSONL input event"
                    ) from exc
                last_timestamp_ms, last_timestamp_us = validate_recording_input_event_payload(
                    payload,
                    root=self.output_dir,
                    expected_event_index=count,
                    previous_timestamp_ms=last_timestamp_ms,
                    previous_timestamp_us=last_timestamp_us,
                    source=f"{self.events_path}:{line_number}",
                )
                count += 1
                valid_tail_needs_newline = not raw_line.endswith(b"\n")
            if valid_tail_needs_newline:
                handle.seek(0, 2)
                handle.write(b"\n")
                handle.flush()
        return count, last_timestamp_ms, last_timestamp_us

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

    def _cleanup_predictions(self, *, first_uncommitted: int) -> None:
        for path in self.predictions_dir.glob("event_*.png*"):
            match = re.fullmatch(r"event_([0-9]{8,})\.png(?:\.tmp)?", path.name)
            if match and path.is_file() and int(match[1]) >= first_uncommitted:
                path.unlink(missing_ok=True)

    def clear_existing_artifacts(self) -> None:
        self._cleanup_predictions(first_uncommitted=0)
        # ------------------------------- 删除会话主文件和事务残留 -------------------------------
        # 恢复 sidecar 绑定旧 steps.jsonl；覆盖后保留它会把旧 step 修改错误应用到新时间轴。
        metadata_artifacts = (
            self.session_path,
            self.steps_path,
            self.events_path,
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

        # 删除当前审核页统一使用的画廊缩略图缓存目录。
        gallery_path = self.thumbnails_dir / "gallery"
        if gallery_path.is_dir():
            shutil.rmtree(gallery_path)

    def ensure_open(self) -> None:
        # 防止 close 后继续写入。
        if self._closed:
            raise ValueError("recording session writer is closed")


def load_recording_session(output_dir: str | Path) -> dict[str, Any]:
    if (Path(output_dir) / JOURNAL).exists():
        raise RuntimeError("历史段操作尚未完成，请先从标注页载入会话进行恢复")
    # 加载 session.json 并校验结构。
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
            # 当前 JSONL 协议每一行都必须对应一个完整 Step。
            line = raw_line.strip()

            if not line:
                raise ValueError(f"{steps_path}:{line_number}: blank JSONL step")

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

            # 对外只暴露经过当前协议规范化的 canonical input_state。
            payload["input_state"] = normalize_recording_input_state(payload["input_state"])
            expected_step_index += 1
            yield payload


def iter_recording_input_events(
        output_dir: str | Path,
        *,
        recording_session: Mapping[str, Any] | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield the ordered input-event stream independently from observations."""

    root = Path(output_dir)
    session = load_recording_session(root) if recording_session is None else recording_session
    validate_session_payload(session)
    events_path = root / str(session["events_path"])
    resolved_root = root.resolve()
    expected_event_index = 0
    previous_timestamp_ms: int | None = None
    previous_timestamp_us: int | None = None
    with events_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                raise ValueError(f"{events_path}:{line_number}: blank JSONL input event")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{events_path}:{line_number}: corrupt JSONL input event"
                ) from exc
            previous_timestamp_ms, previous_timestamp_us = validate_recording_input_event_payload(
                payload,
                root=root,
                resolved_root=resolved_root,
                expected_event_index=expected_event_index,
                previous_timestamp_ms=previous_timestamp_ms,
                previous_timestamp_us=previous_timestamp_us,
                source=f"{events_path}:{line_number}",
            )
            payload["input_state"] = normalize_recording_input_state(
                payload["input_state"]
            )
            expected_event_index += 1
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

    if "dt_ms" in payload:
        raise ValueError(f"{source}: step cannot contain ambiguous dt_ms")
    dt_field_name = "dt_from_previous_observation_ms"
    dt_value = payload.get(dt_field_name)
    if isinstance(dt_value, bool) or not isinstance(dt_value, int):
        raise ValueError(f"{source}: {dt_field_name} must be an integer")
    dt_ms = int(dt_value)
    expected_dt_ms = 0 if previous_timestamp_ms is None else timestamp_ms - previous_timestamp_ms
    if dt_ms != expected_dt_ms:
        raise ValueError(
            f"{source}: {dt_field_name} does not match timestamp_ms"
        )

    # 返回后续扫描累计需要的两个整数值。
    return timestamp_ms, dt_ms


def input_state_from_snapshot(
        snapshot: GuiInputSnapshot,
        *,
        frame_width: int,
        frame_height: int,
        capture_region: Mapping[str, int] | None = None,
        coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
        coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
        app: Mapping[str, Any] | None = None,
        wheel_delta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # app 必须是可复制的对象；falsey list 不能被 app or {} 静默吞掉。
    if app is not None and not isinstance(app, Mapping):
        raise ValueError("app must be an object when provided")

    # capture_region 同时是截图来源和坐标归一化区域；None 时按整张 frame 的局部坐标处理。
    region = normalize_capture_region(capture_region)

    # coordinate_space 固定鼠标坐标参考宽高。
    coordinate_space = normalize_coordinate_space(
        {
            "reference_width": coordinate_reference_width,
            "reference_height": coordinate_reference_height,
        }
    )

    # 根据 snapshot 的屏幕坐标和捕获区域转换到稳定的 1500x1500 参考坐标。
    cursor = cursor_from_snapshot(
        snapshot,
        frame_width=frame_width,
        frame_height=frame_height,
        capture_region=region,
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

    # 当前协议只接受与 Snapshot 落盘方向一致的 previous->current 文本。
    if interval != WHEEL_DELTA_INTERVAL:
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

    # strategy 描述当前帧来自会话起点、真实输入边缘、任务边界或暂停恢复边界。
    strategy = value.get("strategy", "")
    if not isinstance(strategy, str):
        raise ValueError("input_observation.strategy must be a string")
    if strategy not in {
        "initial_snapshot",
        "input_event",
        "task_boundary",
        "resume_snapshot",
        "terminal_snapshot",
        "event_primary",
        "late_interval_observation",
    }:
        raise ValueError(
            f"input_observation.strategy is unsupported: {strategy!r}"
        )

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

    # event_type 记录触发截图的输入边缘类型；起始和恢复快照可以省略。
    event_type = value.get("event_type", None)
    if event_type is not None and (
            not isinstance(event_type, str)
            or not event_type.strip()
    ):
        raise ValueError("input_observation.event_type must be a non-empty string")

    frame_role = value.get("frame_role", None)
    if frame_role is not None and frame_role not in {
        "initial",
        "event_primary",
        "late_interval_observation",
        "task_boundary",
        "resume_snapshot",
        "terminal_snapshot",
    }:
        raise ValueError("input_observation.frame_role is unsupported")

    optional_non_negative_ints: dict[str, int] = {}
    for field_name in (
        "frame_id",
        "event_index",
        "next_event_index",
        "event_timestamp_ms",
        "capture_started_ms",
        "capture_ended_ms",
        "input_sample_timestamp_ms",
        "alignment_delay_ms",
        "raw_event_start_index",
        "raw_event_end_index",
        "observation_timestamp_us",
        "event_timestamp_us",
        "capture_started_us",
        "capture_ended_us",
        "desktop_present_age_us",
        "input_sample_timestamp_us",
        "pre_event_frame_age_us",
    ):
        field_value = value.get(field_name, None)
        if field_value is None:
            continue
        if (
                isinstance(field_value, bool)
                or not isinstance(field_value, int)
                or field_value < 0
        ):
            raise ValueError(
                f"input_observation.{field_name} must be a non-negative integer"
            )
        optional_non_negative_ints[field_name] = int(field_value)

    explicit_no_input = value.get("explicit_no_input", False)
    if not isinstance(explicit_no_input, bool):
        raise ValueError("input_observation.explicit_no_input must be a boolean")
    capture_watermark_reached = value.get("capture_watermark_reached", None)
    if capture_watermark_reached is not None and not isinstance(
        capture_watermark_reached, bool
    ):
        raise ValueError(
            "input_observation.capture_watermark_reached must be a boolean"
        )
    if "pre_event_frame_age_us" in optional_non_negative_ints:
        event_us = optional_non_negative_ints.get("event_timestamp_us")
        picture_us = optional_non_negative_ints.get("capture_ended_us")
        sample_us = optional_non_negative_ints.get("input_sample_timestamp_us")
        if (event_us is None or picture_us is None or picture_us >= event_us
                or (sample_us is not None and sample_us >= event_us)
                or optional_non_negative_ints["pre_event_frame_age_us"] != event_us - picture_us):
            raise ValueError("pre-event observation must contain a real earlier picture/state and its true age")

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
    if frame_role is not None:
        output["frame_role"] = frame_role
    output.update(optional_non_negative_ints)
    if "desktop_unchanged" in value:
        if not isinstance(value["desktop_unchanged"], bool):
            raise ValueError("input_observation.desktop_unchanged must be a boolean")
        output["desktop_unchanged"] = value["desktop_unchanged"]
    if explicit_no_input:
        output["explicit_no_input"] = True
    if capture_watermark_reached is not None:
        output["capture_watermark_reached"] = capture_watermark_reached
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

    # 当前录制协议只接受 Raw Input 直接产生的 KEY_* 名称。
    if value not in _CANONICAL_WINDOWS_KEY_NAMES:
        raise ValueError(f"unsupported key name: {value}")
    return value


def canonical_mouse_button(value: Any) -> str:
    # 鼠标按钮名必须是非空字符串。
    if not isinstance(value, str) or not value:
        raise ValueError("mouse button names must be non-empty strings")

    # 当前录制协议只接受 Raw Input 直接产生的 MOUSE_* 名称。
    if value not in _MOUSE_ORDER:
        raise ValueError(f"unsupported mouse button: {value}")
    return value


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
        capture_region: Mapping[str, int] | None,
        reference_width: int,
        reference_height: int,
) -> dict[str, Any]:
    # 没有物理捕获矩形时，默认整张 frame 使用从 (0, 0) 开始的局部坐标。
    if capture_region is None:
        left = 0
        top = 0
        region_width = frame_width
        region_height = frame_height
    else:
        left = int(capture_region["left"])
        top = int(capture_region["top"])
        region_width = int(capture_region["width"])
        region_height = int(capture_region["height"])

    # 把屏幕绝对坐标转换为捕获区域局部坐标；区域外位置有意保留为负数或超范围值。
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


def save_png_atomically(path: Path, frame: np.ndarray, *, compress_level: int,
                        prepared_png: PreparedRecordingPNG | None = None) -> None:
    # 临时文件与最终文件位于同一目录，Path.replace 才能使用同一文件系统内的原子重命名。
    temp_path = path.with_name(f"{path.name}.tmp")

    try:
        # 临时文件仍显式指定 PNG format，因此 .tmp 后缀不会影响 Pillow 编码器选择。
        if prepared_png is None:
            save_png(temp_path, frame, compress_level=compress_level)
        else:
            if prepared_png.pixels is not frame:
                raise ValueError("prepared PNG does not belong to this frame")
            temp_path.write_bytes(prepared_png.data)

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

    # 坐标系名称必须是当前训练约定的 capture_region_normalized，且字段本身必须为字符串。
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


def step_to_dict(
        step: RecordingStep,
) -> dict[str, Any]:
    # dataclass 转成 JSON 可序列化 dict。
    return {
        "step_index": step.step_index,
        "timestamp_ms": step.timestamp_ms,
        "dt_from_previous_observation_ms": step.dt_ms,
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


def input_event_to_dict(event: RecordingInputEvent) -> dict[str, Any]:
    return {
        **({"context_only": True} if event.context_only else {}),
        **({"prediction_observation": event.prediction_observation}
           if event.prediction_observation is not None else {}),
        **({"timestamp_source": event.timestamp_source} if event.timestamp_source is not None else {}),
        "event_index": event.event_index,
        "timestamp_ms": event.timestamp_ms,
        "timestamp_us": event.timestamp_us,
        "event_type": event.event_type,
        "input_state": event.input_state,
    }


def normalize_continuous_capture_config(
        value: Mapping[str, Any] | None,
        *,
        required: bool = False,
) -> dict[str, Any]:
    if value is None:
        if required:
            raise ValueError("continuous_capture config is required")
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("continuous_capture config must be an object")
    allowed = {
        "frames_per_second",
        "prediction_window_ms",
        "mouse_move_interval_ms",
        "main_frame_window_ms",
        "long_interval_threshold_ms",
        "late_observation_margin_ms",
        "callback_lateness_ms",
        "ring_seconds",
        "max_buffer_bytes",
        "calibration_status",
        "observation_timing",
    }
    unexpected = set(value).difference(allowed)
    if unexpected:
        raise ValueError(
            f"continuous_capture config contains unsupported fields: {sorted(unexpected)}"
        )
    config = ContinuousCaptureConfig(
        frames_per_second=value.get("frames_per_second", DEFAULT_CONTINUOUS_CAPTURE_FPS),
        callback_lateness_ms=value.get("callback_lateness_ms", 100),
        ring_seconds=value.get("ring_seconds", 2.0),
        max_buffer_bytes=value.get("max_buffer_bytes", 512 * 1024 * 1024),
    )
    config.validate()
    calibration_status = value.get("calibration_status", "requires_hardware_validation")
    if not isinstance(calibration_status, str) or not calibration_status.strip():
        raise ValueError("continuous_capture calibration_status must be non-empty")
    # Old raw recordings remain readable as provenance, never as an active
    # late-frame capture policy. New writers emit only the current fields.
    for old_field in ("long_interval_threshold_ms", "late_observation_margin_ms"):
        old_value = value.get(old_field)
        if old_value is not None and (type(old_value) is not int or old_value < 0):
            raise ValueError(f"continuous_capture {old_field} provenance must be a non-negative integer")
    observation_timing = value.get("observation_timing", "unspecified")
    if observation_timing not in ("pre_event", "post_event", "unspecified"):
        raise ValueError("continuous_capture observation_timing is unsupported")
    return {
        "frames_per_second": float(config.frames_per_second),
        # Absent on recordings made before movement sampling; never relabel their original events.
        **({"mouse_move_interval_ms": validate_mouse_move_interval(value["mouse_move_interval_ms"])}
           if "mouse_move_interval_ms" in value else {}),
        **({"prediction_window_ms": validate_prediction_window(value["prediction_window_ms"])}
           if "prediction_window_ms" in value else {}),
        "observation_timing": observation_timing,
        "callback_lateness_ms": int(config.callback_lateness_ms),
        "ring_seconds": float(config.ring_seconds),
        "max_buffer_bytes": int(config.max_buffer_bytes),
        "calibration_status": calibration_status.strip(),
    }


def _capture_profile(capture: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "width": capture.get("width"),
        "height": capture.get("height"),
        "region": capture.get("region"),
        "continuous_capture": settings,
    }


def _validate_capture_segments(recorder: Mapping[str, Any], capture: Mapping[str, Any]) -> None:
    if "capture_segments" not in recorder:
        return
    segments = recorder["capture_segments"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("capture_segments must be a non-empty list")
    settings = normalize_continuous_capture_config(recorder["continuous_capture"], required=True)
    previous = None
    for segment in segments:
        if not isinstance(segment, Mapping) or set(segment) != {
            "start_step", "start_event", "width", "height", "region", "continuous_capture",
        }:
            raise ValueError("invalid capture_segments fields")
        index = (segment["start_step"], segment["start_event"])
        if any(type(i) is not int or i < 0 for i in index):
            raise ValueError("invalid capture_segments index")
        if previous is None:
            if index != (0, 0):
                raise ValueError("capture_segments must start at the beginning")
        elif index == previous or index[0] < previous[0] or index[1] < previous[1]:
            raise ValueError("capture_segments cannot overlap or move backwards")
        previous = index
        dimensions = (segment["width"], segment["height"])
        if dimensions != (None, None) and any(type(i) is not int or i <= 0 for i in dimensions):
            raise ValueError("invalid capture_segments dimensions")
        normalize_capture_region(segment["region"])
        recorded = normalize_continuous_capture_config(segment["continuous_capture"], required=True)
        if recorded["observation_timing"] != settings["observation_timing"]:
            raise ValueError("capture_segments must share observation_timing")
    if _capture_profile(segments[-1], recorded) != _capture_profile(capture, settings):
        raise ValueError("capture_segments tail must match the current capture configuration")


def _validate_recording_segments(recorder: Mapping[str, Any]) -> None:
    """Only interrupted runs may leave unsealed gaps. Never guess a saved history choice."""
    if "recording_segments" not in recorder:
        return
    segments = recorder["recording_segments"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("recording_segments must be a non-empty list")
    fields = {"start_step", "start_event", "end_step", "end_event", "end_us"}
    previous_step = previous_event = previous_us = 0
    for index, item in enumerate(segments):
        if (not isinstance(item, Mapping) or set(item) != fields | {"history_break"}
                or any(type(item[k]) is not int or item[k] < 0 for k in fields)
                or type(item["history_break"]) is not bool):
            raise ValueError("invalid recording_segments fields: 每段必须有布尔值 history_break")
        if not item["history_break"] and (not index or item["start_step"] != previous_step
                                          or item["start_event"] != previous_event):
            raise ValueError("recording_segments cannot continue history across an unsealed gap")
        if (not previous_step <= item["start_step"] <= item["end_step"]
                or not previous_event <= item["start_event"] <= item["end_event"]
                or item["end_us"] < previous_us
                or (item["start_step"], item["start_event"]) == (item["end_step"], item["end_event"])):
            raise ValueError("recording_segments cannot be empty, overlap or move backwards")
        previous_step, previous_event, previous_us = item["end_step"], item["end_event"], item["end_us"]


def validate_recording_input_event_payload(
        payload: Any,
        *,
        expected_event_index: int,
        previous_timestamp_ms: int | None,
        previous_timestamp_us: int | None,
        source: str,
        root: Path | None = None,
        resolved_root: Path | None = None,
) -> tuple[int, int]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source}: input event must be an object")
    if "context_only" in payload and type(payload["context_only"]) is not bool:
        raise ValueError(f"{source}: input event context_only must be a boolean")
    event_index = payload.get("event_index")
    if (
            isinstance(event_index, bool)
            or not isinstance(event_index, int)
            or event_index != expected_event_index
    ):
        raise ValueError(f"{source}: non-continuous event_index")
    timestamp_ms = payload.get("timestamp_ms")
    if (
            isinstance(timestamp_ms, bool)
            or not isinstance(timestamp_ms, int)
            or timestamp_ms < 0
            or (
                previous_timestamp_ms is not None
                and timestamp_ms < previous_timestamp_ms
            )
    ):
        raise ValueError(f"{source}: event timestamp_ms must be non-decreasing")
    event_type = payload.get("event_type")
    if not isinstance(event_type, str) or not event_type.strip():
        raise ValueError(f"{source}: event_type must be a non-empty string")
    timestamp_us = payload.get("timestamp_us", int(timestamp_ms) * 1_000)
    if (
            isinstance(timestamp_us, bool)
            or not isinstance(timestamp_us, int)
            or timestamp_us < 0
            or timestamp_us // 1_000 != int(timestamp_ms)
            or (
                previous_timestamp_us is not None
                and timestamp_us < previous_timestamp_us
            )
    ):
        raise ValueError(f"{source}: event timestamp_us must be non-decreasing")
    if "prediction_observation" in payload:
        obs = payload["prediction_observation"]
        if not isinstance(obs, Mapping) or not isinstance(obs.get("frame"), Mapping):
            raise ValueError(f"{source}: invalid prediction observation")
        sample, captured, observed = (obs.get(k) for k in (
            "sample_us", "capture_ended_us", "observation_timestamp_us"))
        if (any(type(t) is not int for t in (sample, captured, observed))
                or not 0 <= observed <= captured <= sample
                or sample != timestamp_us - PREDICTION_LEAD_MS * 1000):
            raise ValueError(f"{source}: noncausal prediction image")
        frame = obs["frame"]
        name = frame.get("path")
        if (any(type(frame.get(k)) is not int or frame[k] <= 0 for k in ("width", "height"))
                or not isinstance(name, str)
                or not re.fullmatch(r"(?:frames/frame_[0-9]{6,}|predictions/event_[0-9]{8,})\.png", name)):
            raise ValueError(f"{source}: invalid prediction image reference")
        if root is not None:
            image = root / name
            if not image.resolve().is_relative_to(resolved_root or root.resolve()) or not image.is_file():
                raise ValueError(f"{source}: missing or external prediction image")
    input_state = payload.get("input_state")
    if not isinstance(input_state, Mapping):
        raise ValueError(f"{source}: input_state must be an object")
    try:
        normalize_recording_input_state(input_state)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid input_state: {exc}") from exc
    return int(timestamp_ms), int(timestamp_us)


def append_jsonl_payload_transactionally(
        handle,
        payload: Mapping[str, Any],
        *,
        description: str,
        after_flush: Callable[[], None] | None = None,
) -> None:
    line_start = handle.tell()
    try:
        handle.write(json.dumps(dict(payload), sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        if after_flush is not None:
            after_flush()
    except Exception as exc:
        rollback_succeeded = False
        try:
            handle.seek(line_start)
            handle.truncate()
            handle.flush()
            rollback_succeeded = True
        except Exception:
            pass
        raise RecordingStepCommitError(
            f"failed to commit {description}: {exc}",
            rollback_succeeded=rollback_succeeded,
        ) from exc


def load_json_file(path: Path) -> dict[str, Any]:
    # 加载 JSON 文件并要求顶层为 object。
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def validate_session_payload(payload: Mapping[str, Any]) -> None:
    # 单一结构；不在生产加载器中维护旧版分支。
    top_level_fields = {
        "schema",
        "session",
        "window_annotations",
        "supervision_ranges_us",
        "task_segments",
        "training_segments",
        "frame_training_overrides",
        "frame_intent_overrides",
        "pause_segments",
        "annotation",
        "training",
        "steps_path",
        "events_path",
    }
    unexpected_session_fields = set(payload).difference(top_level_fields)
    if unexpected_session_fields:
        raise ValueError(
            "recording session contains unsupported fields: "
            f"{sorted(unexpected_session_fields)}"
        )
    from guipilot.supervision_ranges import validate_ranges
    validate_ranges(payload.get("supervision_ranges_us", []))
    annotations = payload.get("window_annotations", {})
    if not isinstance(annotations, Mapping):
        raise ValueError("window_annotations must be an object")
    for window_id, values in annotations.items():
        if (not isinstance(window_id, str) or not window_id.strip() or not isinstance(values, Mapping)
                or set(values).difference({"mode", "task", "intent"})
                or ("mode" in values and values["mode"] not in ("include", "exclude"))
                or any(values.get(key) is not None and not isinstance(values[key], str)
                       for key in ("task", "intent"))):
            raise ValueError("invalid window_annotations entry")

    # schema 必须匹配当前录制格式。
    if payload.get("schema") != RECORDING_SESSION_SCHEMA:
        raise ValueError("recording session schema mismatch")

    # steps_path 当前固定为 steps.jsonl。
    if payload.get("steps_path") != DEFAULT_STEPS_NAME:
        raise ValueError("recording session steps_path must be steps.jsonl")
    if payload.get("events_path") != DEFAULT_EVENTS_NAME:
        raise ValueError("recording session events_path must be events.jsonl")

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

    # title/description 是可为空的必需审计文本，但复杂 JSON 值不能在 UI 中被隐式字符串化。
    for field_name in ("title", "description"):
        if not isinstance(session_payload.get(field_name), str):
            raise ValueError(f"recording session.{field_name} must be a string")

    # system_prompt 是当前会话唯一的系统级模型定位，必须由录制页显式提供。
    system_prompt = session_payload.get("system_prompt")
    if (
            not isinstance(system_prompt, str)
            or not system_prompt.strip()
    ):
        raise ValueError(
            "recording session.system_prompt must be a non-empty string"
        )

    # recorder/capture/keymap 是生产录制固定生成的对象；类型错误不能推迟到续录时才暴露。
    for field_name in ("recorder", "capture", "keymap"):
        if not isinstance(session_payload.get(field_name), Mapping):
            raise ValueError(f"recording session.{field_name} must be an object")

    # app 是当前协议的必需对象；没有环境信息时由录制器写入空 object。
    if not isinstance(session_payload.get("app"), Mapping):
        raise ValueError("recording session.app must be an object")

    # ------------------------------- Recorder 与捕获配置 -------------------------------
    recorder_payload = session_payload["recorder"]

    capture_mode = recorder_payload.get("capture_mode")
    expected_capture_mode = RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES
    if capture_mode != expected_capture_mode:
        raise ValueError(
            f"recording session.recorder.capture_mode must be {expected_capture_mode}"
        )

    # recorder 字段集合固定，未知字段不能被静默忽略。
    recorder_fields = {
        "capture_mode",
        "frame_storage",
        "thumbnail_enabled",
        "thumbnail_max_side",
        "continuous_capture",
        "capture_segments",
        "recording_segments",
    }
    unexpected_recorder_fields = set(recorder_payload).difference(recorder_fields)
    if unexpected_recorder_fields:
        raise ValueError(
            "recording session.recorder contains unsupported fields: "
            f"{sorted(unexpected_recorder_fields)}"
        )
    normalize_continuous_capture_config(recorder_payload.get("continuous_capture"), required=True)
    _validate_recording_segments(recorder_payload)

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

    # width/height 对整桌面捕获可同时为 null；存在时必须成对给出正整数。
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

    # region 保存最近一轮截图和坐标归一化使用的物理矩形。
    capture_fields = {"source", "width", "height", "region", "coordinate_space"}
    unexpected_capture_fields = set(capture_payload).difference(capture_fields)
    if unexpected_capture_fields:
        raise ValueError(
            "recording session.capture contains unsupported fields: "
            f"{sorted(unexpected_capture_fields)}"
        )
    normalize_capture_region(capture_payload.get("region"))
    _validate_capture_segments(recorder_payload, capture_payload)

    # coordinate_space 是当前协议的必需对象，不能依赖规范化器补齐缺失字段。
    coordinate_space = capture_payload.get("coordinate_space")
    if not isinstance(coordinate_space, Mapping):
        raise ValueError("recording session.capture.coordinate_space must be an object")
    normalize_coordinate_space(coordinate_space)

    # ------------------------------- 区间与暂停列表 -------------------------------
    # task/pause 是录制时间轴的正式组成部分，缺失时不能推断真实任务或暂停生命周期。
    for field_name in ("task_segments", "pause_segments"):
        field_value = payload.get(field_name)
        if not isinstance(field_value, list):
            raise ValueError(f"recording {field_name} must be a list")
        if any(not isinstance(item, Mapping) for item in field_value):
            raise ValueError(f"recording {field_name} entries must be objects")

    # training_segments 是当前协议的必需列表；没有人工覆盖时必须显式写入空数组。
    training_segments = payload.get("training_segments")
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
        if active_task_seen or start_step != previous_task_end:
            raise ValueError("recording task segments must be continuous, ordered and non-overlapping")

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
    session_task_roles(payload)

    # ------------------------------- 训练区间和暂停区间 -------------------------------
    training_segment_ids: set[str] = set()
    for segment in training_segments:
        # training_segment_id 是标注编辑使用的稳定键，当前协议要求非空且唯一。
        segment_id = segment.get("training_segment_id")
        if (
                not isinstance(segment_id, str)
                or not segment_id.strip()
                or segment_id in training_segment_ids
        ):
            raise ValueError(
                "recording training_segment_id must be a unique non-empty string"
            )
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
    # frame_training_overrides 是必需对象；frame_intent_overrides 在首次意图覆盖前可以缺省。
    for field_name in ("frame_training_overrides", "frame_intent_overrides"):
        field_value = (
            payload.get(field_name)
            if field_name == "frame_training_overrides"
            else payload.get(field_name, {})
        )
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
    if "task_presets" in annotation:
        normalize_task_presets(annotation["task_presets"])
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


def _task_segment(task_id: str, start: int, *,
                  instruction: str = "", color: str = "", notes: str = "") -> dict[str, Any]:
    return dict(task_id=task_id, start_step=start, end_step=None, user_instruction=instruction,
                status="active", color=color, notes=notes)


def validate_task_coverage(segments: Sequence[Mapping[str, Any]], step_count: int) -> None:
    """Check the original frame ranges. An unnamed task is valid, a gap is not."""
    cursor = 0
    for segment in segments:
        end = segment["end_step"] if segment["end_step"] is not None else step_count
        if segment["start_step"] != cursor or not cursor <= end <= step_count:
            raise ValueError("任务段必须从首帧连续覆盖，不得重叠、缺失或越界")
        cursor = end
    if cursor != step_count:
        raise ValueError("任务段必须覆盖至录制的最后一帧")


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
