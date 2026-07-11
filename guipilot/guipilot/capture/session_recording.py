from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from guipilot.capture.input_state import GuiInputSnapshot

# RECORDING_SESSION_SCHEMA/VERSION 固定录制 session.json 的格式标识。
RECORDING_SESSION_SCHEMA = "guipilot.recording_session"
RECORDING_SESSION_VERSION = 1

# 默认文件/目录名，训练和客户端都按这些名字读取录制产物。
DEFAULT_STEPS_NAME = "steps.jsonl"
DEFAULT_SESSION_NAME = "session.json"
DEFAULT_FRAME_DIR = "frames"
DEFAULT_THUMBNAIL_DIR = "thumbnails"

# 任务段只允许这些状态；active 表示尚未结束。
TASK_STATUSES = frozenset({"active", "achieved", "failed", "aborted", "invalid"})

# 意图文本来源用于区分人工、自动、模型或导入标注。
INTENT_SOURCES = frozenset({"human", "auto", "model", "imported"})

# 录制鼠标坐标统一写入 1500x1500 参考坐标系，避免和原始窗口大小强绑定。
RECORDING_CURSOR_COORDINATE = "recording_viewport_normalized"
DEFAULT_COORDINATE_REFERENCE_WIDTH = 1500
DEFAULT_COORDINATE_REFERENCE_HEIGHT = 1500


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
class RecordingWriteResult:
    # step 是刚写入 steps.jsonl 的结构化记录。
    step: RecordingStep

    # frame_path 是实际落盘 PNG 路径。
    frame_path: Path

    # thumbnail_path 是缩略图路径；未启用缩略图时为 None。
    thumbnail_path: Path | None


class RecordingSessionWriter:
    def __init__(
            self,
            output_dir: str | Path,
            *,
            session_id: str | None = None,
            title: str = "",
            description: str = "",
            interval_ms: int = 50,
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
        # interval_ms 是期望采样间隔，必须为正。
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")

        # 缩略图最大边长必须为正。
        if thumbnail_max_side <= 0:
            raise ValueError("thumbnail_max_side must be positive")

        # PNG 压缩等级是 Pillow 支持的 [0, 9]。
        if not (0 <= png_compression_level <= 9):
            raise ValueError("png_compression_level must be in [0, 9]")

        # 解析 session 根目录和固定文件路径。
        self.output_dir = Path(output_dir)
        self.session_path = self.output_dir / DEFAULT_SESSION_NAME
        self.steps_path = self.output_dir / DEFAULT_STEPS_NAME
        self.frames_dir = self.output_dir / DEFAULT_FRAME_DIR
        self.thumbnails_dir = self.output_dir / DEFAULT_THUMBNAIL_DIR
        self.interval_ms = int(interval_ms)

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
        self.thumbnail_enabled = bool(thumbnail_enabled)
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

        # 如果已有 session.json，则以 append/resume 模式打开。
        existing_session = load_json_file(self.session_path) if self.session_path.exists() else None
        if existing_session is None:
            # 新 session 使用当前 wall time 作为 created_at/updated_at。
            created_at = self._wall_time_fn().isoformat()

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
                    "recorder": {
                        "interval_ms": self.interval_ms,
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

            # append 模式下以旧 session 的 capture 配置为准。
            capture_payload = self._session_payload["session"].get("capture", {})
            self.capture_region = normalize_capture_region(capture_payload.get("region"))
            self.recording_viewport = normalize_recording_viewport(
                capture_payload.get("recording_viewport") or self.capture_region,
                fallback_width=capture_payload.get("width"),
                fallback_height=capture_payload.get("height"),
            )
            self.coordinate_space = normalize_coordinate_space(capture_payload.get("coordinate_space"))

        # 扫描已有 steps，确认 JSONL 尾部和帧文件一致，并取得有效 step_count。
        self._valid_step_count, self._last_timestamp_ms = self.scan_steps()

        # 通过 last_timestamp_ms 反推 start_perf，使 append 后新 timestamp 连续。
        now_perf = self._time_fn()
        self._start_perf = now_perf - (self._last_timestamp_ms / 1000.0 if self._last_timestamp_ms is not None else 0.0)

        # steps.jsonl 以 append 模式打开，write_step 每次写一行。
        self._steps_handle = self.steps_path.open("a", encoding="utf-8")

        # 初始化或刷新 session.json。
        self.write_session()

    def __enter__(self) -> "RecordingSessionWriter":
        # 支持 with RecordingSessionWriter(...) as writer。
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # 退出上下文时关闭文件句柄并刷新 session.json。
        self.close()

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

    def write_step(
            self,
            rgb_frame: np.ndarray,
            *,
            input_snapshot: GuiInputSnapshot | None = None,
            input_state: Mapping[str, Any] | None = None,
            assistant_intent: Mapping[str, Any] | None = None,
            input_observation: Mapping[str, Any] | None = None,
            timestamp_ms: int | None = None,
    ) -> RecordingWriteResult:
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

        # 第一帧 dt 为 0，后续帧取与上一帧时间戳差。
        dt_ms = 0 if self._last_timestamp_ms is None else max(0, resolved_timestamp_ms - self._last_timestamp_ms)

        # 先写 PNG 帧，再写 JSONL step。
        frame_ref, frame_path, thumbnail_path = self.write_frame(frame, step_index)

        # input_state 显式传入时直接规范化；snapshot 传入时根据录制视口生成坐标。
        state = (
            normalize_recording_input_state(input_state)
            if input_state is not None
            else input_state_from_snapshot(
                input_snapshot,
                frame_width=frame_ref.width,
                frame_height=frame_ref.height,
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
        )

        # RecordingStep 是 steps.jsonl 的单行结构。
        step = RecordingStep(
            step_index=step_index,
            timestamp_ms=resolved_timestamp_ms,
            dt_ms=dt_ms,
            frame=frame_ref,
            input_state=state,
            assistant_intent=None if assistant_intent is None else normalize_assistant_intent(assistant_intent),
            input_observation=None if input_observation is None else normalize_input_observation(input_observation),
        )

        # 追加 JSONL 并更新 writer 内部进度。
        self.append_step(step)
        self._valid_step_count += 1
        self._last_timestamp_ms = resolved_timestamp_ms
        return RecordingWriteResult(step=step, frame_path=frame_path, thumbnail_path=thumbnail_path)

    def start_task(self, user_instruction: str, *, color: str = "", notes: str = "") -> dict[str, Any]:
        # task segment 用于记录用户任务范围。
        self.ensure_open()
        if not user_instruction:
            raise ValueError("user_instruction cannot be empty")

        # 同一时间只允许一个 active task。
        if active_task(self._session_payload["task_segments"]) is not None:
            raise ValueError("cannot start a new task while another task is active")

        # task_id 按当前记录数量生成稳定递增编号。
        task_id = next_id("task", self._session_payload["task_segments"], "task_id")
        segment = {
            "task_id": task_id,
            "start_step": self._valid_step_count,
            "end_step": None,
            "user_instruction": str(user_instruction),
            "status": "active",
            "color": str(color),
            "notes": str(notes),
        }

        # task 起点是当前 step_count，end_step 在 finish_task 时补齐。
        self._session_payload["task_segments"].append(segment)
        self.write_session()
        return dict(segment)

    def finish_task(self, *, status: str = "achieved", notes: str | None = None) -> dict[str, Any]:
        # 结束 active task，并记录状态。
        self.ensure_open()
        if status not in TASK_STATUSES - {"active"}:
            raise ValueError(f"task finish status must be one of {sorted(TASK_STATUSES - {'active'})}")

        # 必须存在 active task 才能 finish。
        segment = active_task(self._session_payload["task_segments"])
        if segment is None:
            raise ValueError("no active task to finish")

        # end_step 是当前 step_count，表示左闭右开区间结束位置。
        segment["end_step"] = self._valid_step_count
        segment["status"] = status
        if notes is not None:
            segment["notes"] = str(notes)
        self.write_session()
        return dict(segment)

    def pause(self) -> None:
        # pause 只记录暂停起点；重复 pause 是幂等操作。
        self.ensure_open()
        if self._pause_started_wall_time is not None:
            return
        self._pause_started_wall_time = self._wall_time_fn()
        self._pause_started_perf = self._time_fn()

    def resume(self) -> dict[str, Any] | None:
        # resume 结束一次暂停并把暂停时长从后续 timestamp 中扣除。
        self.ensure_open()
        if self._pause_started_wall_time is None or self._pause_started_perf is None:
            return None

        # 同时记录 wall time 和 perf_counter duration。
        ended_wall = self._wall_time_fn()
        duration_ms = max(0, int(round((self._time_fn() - self._pause_started_perf) * 1000.0)))
        self._paused_effective_ms += duration_ms

        # pause segment 用于 GUI 展示和后续审计。
        pause_id = next_id("pause", self._session_payload["pause_segments"], "pause_id")
        segment = {
            "pause_id": pause_id,
            "started_at_wall_time": self._pause_started_wall_time.isoformat(),
            "ended_at_wall_time": ended_wall.isoformat(),
            "duration_ms": duration_ms,
            "resume_step": self._valid_step_count,
        }
        self._session_payload["pause_segments"].append(segment)

        # 清空暂停状态并刷新 session.json。
        self._pause_started_wall_time = None
        self._pause_started_perf = None
        self.write_session()
        return dict(segment)

    def close(self) -> None:
        # close 是幂等操作。
        if self._closed:
            return

        # 如果关闭时仍处于暂停状态，自动 resume 记录暂停段。
        if self._pause_started_wall_time is not None:
            self.resume()

        # steps 先 flush/close，再刷新 session.json。
        self._steps_handle.flush()
        self._steps_handle.close()
        self.write_session()
        self._closed = True

    def write_frame(self, frame: np.ndarray, step_index: int) -> tuple[RecordingFrameRef, Path, Path | None]:
        # frame_path 使用 step_index 零填充命名，保证文件排序和 step 顺序一致。
        height, width, _ = frame.shape
        frame_path = self.frames_dir / f"frame_{step_index:06d}.png"
        if frame_path.exists():
            raise FileExistsError(f"recording frame already exists: {frame_path}")

        # 保存原始 PNG 帧。
        save_png(frame_path, frame, compress_level=self.png_compression_level)

        # 可选保存缩略图，用于 GUI 画廊快速浏览。
        thumbnail_path = None
        if self.thumbnail_enabled:
            thumbnail_path = self.thumbnails_dir / frame_path.name
            save_thumbnail_png(
                thumbnail_path,
                frame,
                max_side=self.thumbnail_max_side,
                compress_level=self.png_compression_level,
            )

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
        # steps.jsonl 每个 step 一行，sort_keys 使 diff 更稳定。
        self._steps_handle.write(json.dumps(step_to_dict(step), sort_keys=True, ensure_ascii=False) + "\n")

        # 每步 flush，减少异常退出时的标注损失。
        self._steps_handle.flush()

    def write_session(self) -> None:
        # updated_at 每次写 session.json 前刷新。
        self._session_payload["session"]["updated_at"] = self._wall_time_fn().isoformat()

        # 先写临时文件再 replace，避免半写 session.json。
        temp_path = self.session_path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(self._session_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(self.session_path)

    def scan_steps(self) -> tuple[int, int | None]:
        # 没有 steps.jsonl 时是新 session。
        if not self.steps_path.exists():
            return 0, None

        # count 是有效连续 step 数，last_timestamp_ms 用于 append 续写。
        count = 0
        last_timestamp_ms = None

        # r+ 允许遇到最后一行半写 JSON 时截断尾部。
        with self.steps_path.open("r+", encoding="utf-8") as handle:
            line_number = 0
            while True:
                # line_start 用于发现尾部半写 JSON 时回退并 truncate。
                line_start = handle.tell()
                raw_line = handle.readline()
                if raw_line == "":
                    break
                line_number += 1
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    # 只有文件尾部剩余内容为空白时，才认为是可恢复的半写尾行。
                    rest = handle.read()
                    if not rest.strip():
                        handle.seek(line_start)
                        handle.truncate()
                        break
                    raise ValueError(f"{self.steps_path}:{line_number}: corrupt JSONL step") from exc

                # step_index 必须从 0 连续递增。
                if payload.get("step_index") != count:
                    raise ValueError(f"{self.steps_path}:{line_number}: non-continuous step_index")

                # 每条 step 指向的帧文件必须存在。
                frame_path = self.output_dir / payload["frame"]["path"]
                if not frame_path.exists():
                    raise FileNotFoundError(f"{self.steps_path}:{line_number}: missing frame {frame_path}")
                last_timestamp_ms = int(payload["timestamp_ms"])
                count += 1
        return count, last_timestamp_ms

    def resolve_timestamp_ms(self, timestamp_ms: int | None) -> int:
        # 显式 timestamp 用于测试或外部同步写入。
        if timestamp_ms is not None:
            if isinstance(timestamp_ms, bool) or int(timestamp_ms) < 0:
                raise ValueError("timestamp_ms must be a non-negative integer")
            return int(timestamp_ms)

        # 默认 timestamp 来自当前 perf_counter 减 start_perf，并扣除暂停时长。
        elapsed_ms = int(round((self._time_fn() - self._start_perf) * 1000.0))
        return max(0, elapsed_ms - self._paused_effective_ms)

    def clear_existing_artifacts(self) -> None:
        # 删除 session.json 和 steps.jsonl。
        for path in (self.session_path, self.steps_path):
            if path.exists() and path.is_file():
                path.unlink()

        # 删除旧帧和缩略图。
        for directory, pattern in ((self.frames_dir, "frame_*.png"), (self.thumbnails_dir, "frame_*.png")):
            if not directory.exists():
                continue
            for path in directory.glob(pattern):
                if path.is_file():
                    path.unlink()

        # 删除 GUI 画廊缩略图缓存目录。
        if self.thumbnails_dir.exists():
            for path in self.thumbnails_dir.glob("gallery_*"):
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


def iter_recording_steps(output_dir: str | Path) -> Iterable[dict[str, Any]]:
    # 根据 session.json 中的 steps_path 逐行读取 steps.jsonl。
    root = Path(output_dir)

    session = load_recording_session(root)

    steps_path = root / session["steps_path"]

    with steps_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            # 空行跳过，兼容人工编辑时留下的空白。
            line = raw_line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)

            except json.JSONDecodeError as exc:
                # 非法 JSON 行直接报告具体行号。
                raise ValueError(f"{steps_path}:{line_number}: corrupt JSONL step") from exc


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
    app_info = dict(app or {})

    # state 是 steps.jsonl 中 input_state 的规范结构。
    state = {
        "keys_down": [canonical_key_name(key) for key in sorted(set(snapshot.keys_down))],
        "mouse_buttons_down": [canonical_mouse_button(button) for button in sorted(set(snapshot.mouse_buttons_down))],
        "cursor": cursor,
        "wheel_delta": normalize_wheel_delta(
            wheel_delta
            or {
                "dx": int(getattr(snapshot, "wheel_delta_x", 0)),
                "dy": int(getattr(snapshot, "wheel_delta_y", 0)),
            }
        ),
        "focus": {
            "focused": bool(app_info.get("focused", True)),
            "window_title": str(app_info.get("window_title", "")),
            "process_name": str(app_info.get("process_name", "")),
        },
    }

    # 最后再走 normalize_recording_input_state，确保结构与外部 input_state 路径一致。
    return normalize_recording_input_state(state)


def normalize_recording_input_state(input_state: Mapping[str, Any]) -> dict[str, Any]:
    # keys/buttons 统一转换为 canonical 名称并排序去重。
    keys = [canonical_key_name(key) for key in input_state.get("keys_down", ())]
    buttons = [canonical_mouse_button(button) for button in input_state.get("mouse_buttons_down", ())]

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

    # focus 缺省时使用空对象。
    focus = input_state.get("focus", {})
    if focus is None:
        focus = {}
    if not isinstance(focus, Mapping):
        raise ValueError("input_state.focus must be an object")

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
            "focused": bool(focus.get("focused", True)),
            "window_title": str(focus.get("window_title", "")),
            "process_name": str(focus.get("process_name", "")),
        },
    }


def normalize_wheel_delta(value: Mapping[str, Any]) -> dict[str, Any]:
    # dx/dy 是水平/垂直滚轮格数，必须是整数。
    dx = value.get("dx", 0)
    dy = value.get("dy", 0)
    if isinstance(dx, bool) or not isinstance(dx, int) or isinstance(dy, bool) or not isinstance(dy, int):
        raise ValueError("wheel_delta dx/dy must be integers")

    # unit 当前固定为 detent，表示滚轮一格。
    unit = str(value.get("unit", "detent"))

    # interval 固定表示上一个 step 到当前 step 之间的滚轮累计，与 snapshot 的落盘位置一致。
    interval = str(value.get("interval", "previous_step_to_current_step"))
    if unit != "detent":
        raise ValueError("wheel_delta.unit must be detent")
    if interval != "previous_step_to_current_step":
        raise ValueError("wheel_delta.interval must be previous_step_to_current_step")
    return {"dx": int(dx), "dy": int(dy), "unit": unit, "interval": interval}


def normalize_assistant_intent(value: Mapping[str, Any]) -> dict[str, Any]:
    # 意图文本不能为空，训练时会作为 assistant intention 内容。
    text = value.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("assistant intent text cannot be empty")

    # source 限定在已知来源集合内。
    source = str(value.get("source", "human"))
    if source not in INTENT_SOURCES:
        raise ValueError(f"assistant intent source must be one of {sorted(INTENT_SOURCES)}")

    # confidence 是 [0, 1] 置信度。
    confidence = float(value.get("confidence", 1.0))
    if not (0.0 <= confidence <= 1.0):
        raise ValueError("assistant intent confidence must be in [0, 1]")

    # 返回裁剪空白后的规范结构。
    return {
        "text": text.strip(),
        "source": source,
        "confidence": confidence,
        "notes": str(value.get("notes", "")),
    }


def normalize_input_observation(value: Mapping[str, Any]) -> dict[str, Any]:
    # strategy 描述输入观察如何得到，例如首次变化、超时或恢复快照。
    strategy = str(value.get("strategy", ""))
    if strategy not in {
        "initial_snapshot",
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

    # output 先写必需字段，再按存在性追加可选字段。
    output: dict[str, Any] = {
        "strategy": strategy,
        "changed": bool(value.get("changed", False)),
    }
    if timestamp_ms is not None:
        output["timestamp_ms"] = int(timestamp_ms)
    if latency_ms is not None:
        output["latency_ms"] = int(latency_ms)
    if source_step is not None:
        output["source_step"] = int(source_step)
    if poll_interval_ms is not None:
        output["poll_interval_ms"] = int(poll_interval_ms)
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


def canonical_key_name(value: Any) -> str:
    # canonical key 必须是非空字符串。
    if not isinstance(value, str) or not value:
        raise ValueError("key names must be non-empty strings")

    # 已经是 KEY_* 的名称直接接受。
    if value.startswith("KEY_"):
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

    # 把屏幕绝对坐标转换为 recording_viewport 局部坐标。
    local_x = snapshot.cursor_x - left
    local_y = snapshot.cursor_y - top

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
    return array


def save_png(path: Path, frame: np.ndarray, *, compress_level: int) -> None:
    # 延迟导入 Pillow，仅在保存 PNG 时需要。
    from PIL import Image

    # mode="RGB" 明确告诉 Pillow 输入是三通道 RGB。
    image = Image.fromarray(frame, mode="RGB")
    image.save(path, format="PNG", compress_level=compress_level)


def save_thumbnail_png(path: Path, frame: np.ndarray, *, max_side: int, compress_level: int) -> None:
    # 延迟导入 Pillow，仅在保存缩略图时需要。
    from PIL import Image

    # thumbnail 会保持宽高比，并把最长边限制到 max_side。
    image = Image.fromarray(frame, mode="RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    image.save(path, format="PNG", compress_level=compress_level)


def normalize_capture_region(value: Mapping[str, int] | None) -> dict[str, int] | None:
    # None 表示不记录捕获区域。
    if value is None:
        return None

    # capture region 必须包含 left/top/width/height。
    required = ("left", "top", "width", "height")
    region = {key: int(value[key]) for key in required}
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

    # 坐标原点当前只支持左上角。
    origin = str(value.get("origin", "top_left"))
    if origin != "top_left":
        raise ValueError("recording viewport origin must be top_left")
    return {
        **region,
        "resizable": bool(value.get("resizable", True)),
        "origin": origin,
    }


def normalize_coordinate_space(value: Mapping[str, Any] | None) -> dict[str, Any]:
    # coordinate_space 缺省时使用默认 1500x1500。
    if value is None:
        value = {}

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

    # 坐标系名称必须是当前训练约定的 recording_viewport_normalized。
    name = str(value.get("name", RECORDING_CURSOR_COORDINATE))
    if name != RECORDING_CURSOR_COORDINATE:
        raise ValueError(f"coordinate_space.name must be {RECORDING_CURSOR_COORDINATE}")

    # 原点固定为 top_left。
    origin = str(value.get("origin", "top_left"))
    if origin != "top_left":
        raise ValueError("coordinate_space.origin must be top_left")

    # unit 固定为 normalized_integer。
    unit = str(value.get("unit", "normalized_integer"))
    if unit != "normalized_integer":
        raise ValueError("coordinate_space.unit must be normalized_integer")
    return {
        "name": RECORDING_CURSOR_COORDINATE,
        "reference_width": int(reference_width),
        "reference_height": int(reference_height),
        "origin": origin,
        "unit": unit,
    }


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


def active_task(segments: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    # 从后向前找最近一个 active task。
    for segment in reversed(segments):
        if segment.get("status") == "active":
            return segment
    return None


def next_id(prefix: str, records: Sequence[Mapping[str, Any]], field_name: str) -> str:
    # 当前 id 只按记录数量生成；field_name 保留给未来兼容更复杂扫描。
    return f"{prefix}_{len(records) + 1:06d}"


def relative_posix(path: Path, root: Path) -> str:
    # JSON 中统一使用 POSIX 风格相对路径。
    return path.relative_to(root).as_posix()


def now_local() -> datetime:
    # 返回带本地时区信息的 datetime。
    return datetime.now().astimezone()


def default_session_id(created_at: str) -> str:
    # session_id 从 ISO 时间字符串生成文件系统友好的紧凑字符串。
    compact = created_at.replace("-", "").replace(":", "").replace("+", "_").replace(".", "_")
    return compact
