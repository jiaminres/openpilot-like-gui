"""事件驱动桌面录制进程、异步帧写入和控制命令协议。"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
from numbers import Integral
from pathlib import Path
from time import monotonic
from typing import Callable, Iterator

import numpy as np

from guipilot.capture import (
    CapturedFrameLease,
    ContinuousCaptureConfig,
    ContinuousFrameSampler,
    ContinuousFrameTimeline,
    GuiInputSnapshot,
    RecordingSessionWriter,
    RecordingTimelineSummary,
    ScreenCaptureRegion,
    WindowsRawInputStatePoller,
    configure_windows_dpi_awareness,
    load_recording_session,
    recording_output_lock,
)
from guipilot.capture.recording_source import RecordingSource, create_recording_source
from guipilot.capture.session_recording import prepare_recording_png
from guipilot.window_policy import (
    DEFAULT_MOUSE_MOVE_INTERVAL_MS, DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_LEAD_MS, PREDICTION_WINDOWS_MS,
    validate_mouse_move_interval, validate_prediction_window,
)

from .constants import (
    DEFAULT_RECORDER_ANNOTATION_HOTKEY,
    NEW_TASK_HOTKEY,
    RECORDER_TASK_CONTROL_COMMANDS,
    RECORDER_WHEEL_COMMANDS,
    RECORDING_CONTROL_POLL_INTERVAL_MS,
    RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS,
)
from .recording_config import (
    DEFAULT_CAPTURE_CALLBACK_LATENESS_MS,
    DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    DEFAULT_CAPTURE_RING_SECONDS,
    DEFAULT_CONTINUOUS_CAPTURE_FPS,
    RecordingPrefill,
    normalize_recorder_annotation_hotkey,
    saved_capture_options,
)
from .recording_focus import RecordingFocus


# Wait for the capture ring to be ready, never persist a startup/stop picture.
_INITIAL_FRAME_WAIT_SECONDS = 2.0


class _MouseMotionSampler:
    """Only thin movement between real edges. Keep at most one unsaved endpoint."""

    def __init__(self, interval_ms: int):
        self.interval_us = interval_ms * 1000
        self.last_us: int | None = None
        self.pending: GuiInputSnapshot | None = None
        self.coalesced = 0

    def flush(self, baseline, emit):
        # A short stroke may end before the second sample. The original event,
        # never the idle/control time, owns its position and pre-event picture.
        tail, self.pending = self.pending, None
        self.last_us = None
        if tail is not None:
            if _snapshots_differ(baseline, tail):
                emit(tail)
            else:
                self.coalesced += 1

    def feed(self, snapshot, baseline, emit):
        if not self.interval_us:
            emit(snapshot)
            return
        if self.pending is not None and self.idle(snapshot.timestamp_s):
            self.flush(baseline, emit)
        movement = (snapshot.capture_reason in ("mouse_move", "mouse_drag", None)
                    and not _snapshot_has_non_cursor_input_change(baseline, snapshot))
        if self.pending is not None:
            # A button/key/wheel snapshot already owns its exact cursor. Never
            # postpone it or insert a stale, almost simultaneous point first.
            self.coalesced += 1
            self.pending = None
        if not movement:
            if snapshot.mouse_buttons_down != baseline.mouse_buttons_down:
                self.last_us = None
            emit(snapshot)
            return
        timestamp_us = round(snapshot.timestamp_s * 1_000_000)
        if self.last_us is None or timestamp_us - self.last_us >= self.interval_us:
            self.last_us = timestamp_us
            emit(snapshot)
        else:
            self.pending = snapshot

    def idle(self, now_s):
        return self.pending is not None and round((now_s-self.pending.timestamp_s)*1_000_000) >= self.interval_us


@contextmanager
def _capture_log(directory: Path):
    """Keep boundary diagnostics readable while the GUI captures the child's stdout."""
    path = Path(directory) / "recording.log"
    stream = None
    try:
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
            raise OSError("路径不是独立的常规文件")
        stream = path.open("a", encoding="utf-8", buffering=1)
    except OSError as exc:
        print(f"录制日志不可写：{exc}", file=sys.stderr, flush=True)

    def log(message):
        nonlocal stream
        line = f"{datetime.now().astimezone().isoformat(timespec='milliseconds')}  {message}"
        if stream is not None:
            try:
                print(line, file=stream, flush=True)
                return
            except OSError:
                # A diagnostic failure must not interrupt recording or corrupt --json.
                try:
                    stream.close()
                except OSError:
                    pass
                stream = None
        print(line, file=sys.stderr, flush=True)

    try:
        yield log
    finally:
        if stream is not None:
            stream.close()


class RecorderControlCommand(str):
    """保留字符串比较语义，同时携带结构化控制命令参数。"""

    # data 保存 JSON 命令中除 command/generation 之外的业务字段。
    data: dict[str, object]
    boundary_timestamp_s: float | None

    def __new__(
        cls,
        command: str,
        data: dict[str, object] | None = None,
    ) -> RecorderControlCommand:
        # str.__new__ 构造不可变命令文本，既有 pause/finish 比较无需改写。
        instance = super().__new__(cls, command)

        # 复制参数，调用方不能在命令发布后原位改变消费结果。
        instance.data = {} if data is None else dict(data)
        instance.boundary_timestamp_s = None

        # 返回兼容 str 的结构化命令对象。
        return instance


def build_arg_parser() -> argparse.ArgumentParser:
    """构造生产录制进程的命令行参数解析器。"""

    # ------------------------------- 输出与事件采样 -------------------------------

    # parser 是 guipilot-record CLI 的唯一参数入口。
    parser = argparse.ArgumentParser(description="录制生产级 GUI 操作轨迹")

    # output-dir 是 session.json、steps.jsonl 和 frames/ 的唯一根目录。
    parser.add_argument("--output-dir", type=Path, required=True)

    # input-poll-ms 是底层诊断入口；统一桌面客户端始终使用内部固定周期。
    parser.add_argument(
        "--input-poll-ms",
        type=int,
        default=RECORDING_CONTROL_POLL_INTERVAL_MS,
    )

    # control-file 是有序 pause/resume/finish 命令队列的稳定基名。
    parser.add_argument("--control-file", type=Path, default=None)

    # control-generation 隔离不同录制进程的控制队列，由统一桌面客户端自动生成。
    parser.add_argument("--control-generation", default=None)
    parser.add_argument("--target-hwnd", type=int, help="只录制这个前台窗口，需同时指定 --target-pid")
    parser.add_argument("--target-pid", type=int, help="与目标窗口匹配的进程 ID")

    # ------------------------------- 屏幕捕获与坐标协议 -------------------------------

    # 四个 viewport 参数必须成组出现，left/top 允许多显示器负坐标。
    parser.add_argument("--viewport-left", type=int, dest="left")

    # viewport-top 是捕获区域在虚拟桌面物理坐标中的上边界。
    parser.add_argument("--viewport-top", type=int, dest="top")

    # viewport-width 是捕获区域物理像素宽度。
    parser.add_argument("--viewport-width", type=int, dest="capture_width")

    # viewport-height 是捕获区域物理像素高度。
    parser.add_argument("--viewport-height", type=int, dest="capture_height")

    # reference 尺寸定义持久化鼠标坐标的归一化整数空间，当前生产默认 1500x1500。
    parser.add_argument("--coordinate-reference-width", type=int, default=1500)

    # reference-height 与宽度共同定义鼠标动作 token 的设备无关坐标空间。
    parser.add_argument("--coordinate-reference-height", type=int, default=1500)

    # PNG 0 级压缩优先实时吞吐，仍保持无损像素格式。
    parser.add_argument("--png-compression-level", type=int, default=0)

    parser.add_argument(
        "--prediction-window-ms",
        action=RecordingPrefill,
        type=int,
        choices=PREDICTION_WINDOWS_MS,
        default=DEFAULT_PREDICTION_WINDOW_MS,
    )
    parser.add_argument(
        "--mouse-move-interval-ms",
        action=RecordingPrefill, type=int, default=DEFAULT_MOUSE_MOVE_INTERVAL_MS,
        help="鼠标移动和拖动采样间隔（毫秒，默认 100，0 不限）；按键、点击和滚轮始终即时记录",
    )
    parser.add_argument(
        "--continuous-capture-fps",
        action=RecordingPrefill,
        type=float,
        default=DEFAULT_CONTINUOUS_CAPTURE_FPS,
    )
    parser.add_argument(
        "--capture-callback-lateness-ms",
        action=RecordingPrefill,
        type=int,
        default=DEFAULT_CAPTURE_CALLBACK_LATENESS_MS,
    )
    parser.add_argument(
        "--capture-ring-seconds",
        action=RecordingPrefill,
        type=float,
        default=DEFAULT_CAPTURE_RING_SECONDS,
    )
    parser.add_argument(
        "--capture-max-buffer-mib",
        action=RecordingPrefill,
        type=int,
        default=DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    )

    # ------------------------------- Session 元数据与输出格式 -------------------------------

    # title 是本次录制会话的人工可读标题。
    parser.add_argument("--title", default="")

    # description 保存可选的会话级补充说明。
    parser.add_argument("--description", default="")

    # system-prompt 是整个会话唯一的系统级模型定位，不允许生产录制器使用默认值。
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--continue-history", action="store_true",
                        help="追加时沿用上次已保存的操作历史，不延长上次动作或复用旧截图作为本次输入")
    parser.add_argument(
        "--initial-task", default=None,
        help="本次录制的首段任务；空字符串表示未命名段。省略时延续未关闭的任务，否则新建未命名段。",
    )

    # annotation-hotkey 是客户端呼出实时任务圆盘的全局功能键。
    parser.add_argument(
        "--annotation-hotkey",
        default=DEFAULT_RECORDER_ANNOTATION_HOTKEY,
    )

    # controller-process-id 是桌面工作台进程；其浮层获得焦点时 Raw Input 不进入训练时间轴。
    parser.add_argument("--controller-process-id", type=int, default=None)

    # 覆盖重录使用新配置；续录可按需调整采集参数和区域。
    parser.add_argument("--overwrite", action="store_true")

    # json 适合脚本消费完整结果；默认输出少量人工可读摘要和稳定完成标记。
    parser.add_argument("--json", action="store_true", dest="json_output")

    # 返回完整解析器供入口和测试共用。
    return parser


def _restore_cli_capture_options(args: argparse.Namespace) -> None:
    """Restore only omitted CLI arguments. A partial viewport is still an error."""
    if args.overwrite or not (args.output_dir / "session.json").is_file():
        return
    session = load_recording_session(args.output_dir)["session"]
    explicit = getattr(args, "recording_prefills", ())
    for key, value in saved_capture_options(session).items():
        if key not in explicit:
            setattr(args, key, value)
    region = session["capture"].get("region")
    if region and all(v is None for v in (args.left, args.top, args.capture_width, args.capture_height)):
        args.left, args.top = region["left"], region["top"]
        args.capture_width, args.capture_height = region["width"], region["height"]


def main(argv: list[str] | None = None) -> int:
    # ------------------------------- 解析并执行唯一生产录制路径 -------------------------------

    # args 保存 CLI 解析后的录制配置。
    args = build_arg_parser().parse_args(argv)
    args.auto_bind_target = True
    _restore_cli_capture_options(args)

    # payload 是录制成功且所有资源关闭后生成的会话摘要。
    payload = run_recording_session(args)

    # JSON 模式一次输出完整结果对象。
    if args.json_output:
        # ensure_ascii=False 保留中文任务和状态文本，便于直接检查导出结果。
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif payload.get("recording_not_started"):
        print("目标窗口未开始录制，未写入素材")
    else:
        # 默认模式保持一行一个字段，便于终端查看和父进程按行解析。
        print("GUI 录制完成")

        # session_json 是会话元数据文件路径。
        print(f"session_json={payload['session_json']}")

        # steps_jsonl 是完整录制时间轴路径。
        print(f"steps_jsonl={payload['steps_jsonl']}")

        if "events_jsonl" in payload:
            print(f"events_jsonl={payload['events_jsonl']}")
            print(f"event_count={payload['event_count']}")

        # step_count 是跨续录后的总步骤数。
        print(f"step_count={payload['step_count']}")

        # frame_count 是已经原子提交的原始 PNG 数。
        print(f"frame_count={payload['frame_count']}")

        # thumbnail_count 仅在录制进程启用即时缩略图时非零。
        print(f"thumbnail_count={payload['thumbnail_count']}")

        # dt_max_ms 便于终端快速发现异常长的输入间隔。
        print(f"dt_max_ms={payload['recording_metrics']['dt_max_ms']}")

        # 稳定完成标记供 GUI 父进程和自动化脚本解析。
        print("record_session=ok")

    # 录制和全部 writer 关闭成功后返回进程成功码。
    return 0


def run_recording_session(
    args: argparse.Namespace,
) -> dict[str, object]:
    """执行一次事件驱动录制，并在全部帧落盘后返回会话摘要。"""

    # ------------------------------- 校验配置并构造采集源 -------------------------------

    # 所有参数在创建目录、线程和 Windows 句柄之前完成校验。
    _validate_args(args)

    # 截图进程必须与 GUI 选框共享物理像素坐标；无法确认时拒绝录制，避免持久化错位坐标。
    if not configure_windows_dpi_awareness():
        raise RuntimeError("无法启用 Windows DPI 感知，录制区域与鼠标坐标可能错位")

    # requested_system_prompt 是本次录制提交的会话级提示词；续录时会覆盖旧值。
    requested_system_prompt = args.system_prompt.strip()

    # region 是 Pillow 使用的物理像素捕获矩形；None 表示捕获整个虚拟桌面。
    region = _region_from_args(args)

    # capture_region 是写入 session.json 的 JSON 可序列化版本。
    capture_region = (
        None
        if region is None
        else {
            "left": region.left,
            "top": region.top,
            "width": region.width,
            "height": region.height,
        }
    )

    # The workbench already asks before starting its child. A standalone
    # invocation has no interactive confirmation; keep JSON stdout clean.
    if getattr(args, "controller_process_id", None) is None:
        from .capture_access import check_capture_access
        report = check_capture_access(capture_region)
        if report is not None and report.warning():
            print("录制权限提示：" + report.warning(), file=sys.stderr, flush=True)
        if (getattr(args, "auto_bind_target", False) and not args.target_hwnd
                and report is not None and report.hwnd and report.pid):
            args.target_hwnd, args.target_pid = report.hwnd, report.pid

    if getattr(args, "target_hwnd", None) is not None:
        with RecordingFocus(args) as focus:
            clear_control_file(args.control_file, preserve_generation=getattr(args, "control_generation", None))
            ready, presets = _wait_for_target(args, focus)
            if not ready:
                return dict(ok=True, recording_not_started=True, output_dir=str(args.output_dir),
                            control_generation=getattr(args,"control_generation",None),
                            event_count=0, step_count=0, frame_count=0,
                            recording_metrics=dict(target_closed=focus.closed,focus_pauses=0))
            args = argparse.Namespace(**vars(args), recording_focus=focus, initial_preset_command=presets)
            return _record_ready(args, region, capture_region, requested_system_prompt)
    return _record_ready(args, region, capture_region, requested_system_prompt)


def _wait_for_target(args, focus) -> tuple[bool, RecorderControlCommand | None]:
    """Stage the latest four slots in memory. Do not open a session until the game is ready."""
    presets = None
    while True:
        control = _consume_control_file_command(args.control_file,
            allowed={"pause", "resume", "finish", "set_intent_presets"},
            control_generation=getattr(args, "control_generation", None))
        if control == "finish":
            return False, None
        if control == "set_intent_presets":
            presets = control
        if control in ("pause", "resume"):
            focus.manual = control == "pause"
        if focus.ready(starting=True):
            return True, presets
        if focus.closed:
            return False, None
        time.sleep(min(.02, args.input_poll_ms / 1000.))


def _record_ready(args, region, capture_region, requested_system_prompt):
    source = create_recording_source(region=region)

    # metrics 只保留常量内存聚合值和少量控制事件。
    metrics = RecordingLoopMetrics()

    return _run_continuous_recording_session(
        args, source=source, region=region, capture_region=capture_region,
        requested_system_prompt=requested_system_prompt, metrics=metrics,
    )


def _continuous_capture_config_from_args(
    args: argparse.Namespace,
) -> ContinuousCaptureConfig:
    config = ContinuousCaptureConfig(
        frames_per_second=getattr(
            args, "continuous_capture_fps", DEFAULT_CONTINUOUS_CAPTURE_FPS
        ),
        callback_lateness_ms=getattr(
            args,
            "capture_callback_lateness_ms",
            DEFAULT_CAPTURE_CALLBACK_LATENESS_MS,
        ),
        ring_seconds=getattr(
            args, "capture_ring_seconds", DEFAULT_CAPTURE_RING_SECONDS
        ),
        max_buffer_bytes=int(
            getattr(
                args,
                "capture_max_buffer_mib",
                DEFAULT_CAPTURE_MAX_BUFFER_MIB,
            )
        ) * 1024 * 1024,
    )
    config.validate()
    return config


def _run_continuous_recording_session(
    args: argparse.Namespace,
    *,
    source: RecordingSource,
    region: ScreenCaptureRegion | None,
    capture_region: dict[str, int] | None,
    requested_system_prompt: str,
    metrics: "RecordingLoopMetrics",
) -> dict[str, object]:
    """Record raw events and selected continuous visual observations."""

    config = _continuous_capture_config_from_args(args)
    focus = getattr(args, "recording_focus", None)
    writer_capture_width = None if region is None else region.width
    writer_capture_height = None if region is None else region.height

    with ExitStack() as resources:
        resources.enter_context(recording_output_lock(args.output_dir))
        poller = _default_input_poller(
            controller_process_id=getattr(args, "controller_process_id", None),
            **({"target_hwnd": args.target_hwnd} if focus else {}),
        )
        resources.enter_context(input_poller_lifetime(poller))
        clear_control_file(
            args.control_file,
            preserve_generation=getattr(args, "control_generation", None),
        )
        writer = resources.enter_context(
            RecordingSessionWriter(
                args.output_dir,
                title=args.title,
                description=args.description,
                system_prompt=requested_system_prompt,
                initial_task=getattr(args, "initial_task", None),
                continue_history=getattr(args, "continue_history", False),
                source="screen",
                capture_width=writer_capture_width,
                capture_height=writer_capture_height,
                capture_region=capture_region,
                coordinate_reference_width=args.coordinate_reference_width,
                coordinate_reference_height=args.coordinate_reference_height,
                thumbnail_enabled=False,
                png_compression_level=int(getattr(args, "png_compression_level", 0)),
                overwrite=args.overwrite,
                continuous_capture={
                    "frames_per_second": config.frames_per_second,
                    "prediction_window_ms": args.prediction_window_ms,
                    "mouse_move_interval_ms": args.mouse_move_interval_ms,
                    "observation_timing": "pre_event",
                    "callback_lateness_ms": config.callback_lateness_ms,
                    "ring_seconds": config.ring_seconds,
                    "max_buffer_bytes": config.max_buffer_bytes,
                    "calibration_status": "requires_hardware_validation",
                },
            )
        )

        log = resources.enter_context(_capture_log(args.output_dir))
        log(f"鼠标移动间隔={args.mouse_move_interval_ms} ms（0 不限）· 按键、鼠标按钮和滚轮即时记录")
        initial_snapshot = snapshot_after_discarding_pending_events(
            poller,
            ignored_key=args.annotation_hotkey,
        )
        timeline_origin_s = float(initial_snapshot.timestamp_s)
        input_source_accept_after_s = timeline_origin_s
        frame_ready_us: int | None = None
        warmup_drops = 0
        warmup_count = 0
        unanchored_drops = 0
        late_source_boundary_events_discarded = 0
        persisted_timeline_end_ms = max(
            -1 if writer.last_timestamp_ms is None else writer.last_timestamp_ms,
            -1
            if writer.last_event_timestamp_ms is None
            else writer.last_event_timestamp_ms,
            # A stop can be later than the last persisted picture and event
            # (e.g. when the final grab timed out). Never rewind on append.
            -1 if writer.last_recording_end_us is None else writer.last_recording_end_us // 1_000,
        )
        segment_offset_us = (persisted_timeline_end_ms + 1) * 1_000
        last_enqueued_timestamp_ms = writer.last_timestamp_ms
        last_enqueued_frame_id = -1
        enqueued_step_count = writer.step_count
        next_event_index = writer.event_count
        # A resumed session appends to the existing files. The desktop needs
        # this invocation's bounds, not just the grand totals.
        run_start_step, run_start_event = enqueued_step_count, next_event_index
        start_kind = "续录" if run_start_step or run_start_event else "开录"
        log(f"{start_kind} · 首帧索引={run_start_step} 起始事件={run_start_event} · 等待本段画面和输入状态")
        initial_task_count = len(writer.session_payload["task_segments"])
        pending_presets = getattr(args, "initial_preset_command", None)
        baseline_snapshot = initial_snapshot
        capture_is_paused = False
        context_only = False  # Run-local. A fresh append must not inherit an earlier silent tail.
        wheel_frozen_us = 0
        lead_us = PREDICTION_LEAD_MS * 1000
        first_edge_us: int | None = None
        last_prediction_frame_id = -1
        prediction_candidates = 0
        motion = _MouseMotionSampler(args.mouse_move_interval_ms)

        timeline = ContinuousFrameTimeline(config)
        state_sampler = getattr(poller, "current_state_snapshot", None)
        if state_sampler is None:
            raise RuntimeError(
                "continuous capture input poller must provide current_state_snapshot"
            )
        sampler = ContinuousFrameSampler(
            source=source,
            state_sampler=state_sampler,
            timeline=timeline,
            config=config,
        )
        capacity, timeout = _writer_limits(config, writer_capture_width, writer_capture_height)
        async_writer = AsyncRecordingStepWriter(writer, max_queue_size=capacity,
                                                recovery_timeout=timeout, log=log)
        log(f"异步写入 · 队列容量={capacity} · 编码线程={async_writer.worker_count}"
            f" · 入队超时={timeout * 1000:.0f} ms")
        try:
            async_writer.start()
            sampler.start()
        except BaseException as exc:
            _close_capture_resources(sampler, timeline, async_writer, primary_error=exc)
            raise

        def session_timestamp_ms(timestamp_s: float) -> int:
            return int(round(session_timestamp_us(timestamp_s) / 1_000))

        def session_timestamp_us(timestamp_s: float) -> int:
            elapsed_us = int(
                round((float(timestamp_s) - timeline_origin_s) * 1_000_000.0)
            )
            return segment_offset_us + max(0, elapsed_us)

        def frame_cutoff(timestamp_s: float) -> float:
            # A float infinitesimally before the edge can still round to the
            # same stored microsecond. Pin the previous eligible image instead.
            tick = session_timestamp_us(timestamp_s) - segment_offset_us
            return min(timestamp_s, timeline_origin_s + (tick - .5) / 1_000_000)

        def enqueue_frame(
            lease: CapturedFrameLease,
            *,
            role: str,
            event_index: int | None = None,
            event_timestamp_s: float | None = None,
            following_event_index: int | None = None,
            explicit_no_input: bool = False,
            capture_watermark_reached: bool | None = None,
        ) -> None:
            nonlocal last_enqueued_timestamp_ms, enqueued_step_count, last_enqueued_frame_id
            # Multiple drag points between two screen refreshes share one picture.
            if lease.frame_id <= last_enqueued_frame_id:
                lease.release()
                return
            candidate_timestamp_ms = session_timestamp_ms(lease.capture_timestamp_s)
            timestamp_ms = next_recording_timestamp_ms(
                candidate_timestamp_ms,
                previous_timestamp_ms=last_enqueued_timestamp_ms,
            )
            observation: dict[str, object] = {
                "strategy": role,
                "frame_role": role,
                "frame_id": lease.frame_id,
                "timestamp_ms": timestamp_ms,
                "observation_timestamp_us": session_timestamp_us(
                    lease.capture_timestamp_s
                ),
                "capture_started_ms": session_timestamp_ms(
                    lease.capture_started_s
                ),
                "capture_started_us": session_timestamp_us(
                    lease.capture_started_s
                ),
                "capture_ended_ms": candidate_timestamp_ms,
                "capture_ended_us": session_timestamp_us(
                    lease.capture_ended_s
                ),
                "input_sample_timestamp_ms": session_timestamp_ms(
                    lease.input_sample_timestamp_s
                ),
                "input_sample_timestamp_us": session_timestamp_us(
                    lease.input_sample_timestamp_s
                ),
                "changed": role == "event_primary",
                "explicit_no_input": bool(explicit_no_input),
            }
            # LastPresentTime may predate the recording (static desktop). Keep
            # its measured age without clamping it to the start of the session.
            present = lease.desktop_present_s
            if present is not None and 0 < present <= lease.capture_ended_s:
                observation["desktop_present_age_us"] = int(
                    round((lease.capture_ended_s - present) * 1_000_000))
            if lease.desktop_unchanged:
                observation["desktop_unchanged"] = True
            if event_index is not None:
                observation["event_index"] = int(event_index)
                observation["raw_event_start_index"] = int(event_index)
                observation["raw_event_end_index"] = (
                    int(following_event_index) if following_event_index is not None else next_event_index)
            if capture_watermark_reached is not None:
                observation["capture_watermark_reached"] = bool(
                    capture_watermark_reached
                )
            if following_event_index is not None:
                observation["next_event_index"] = int(following_event_index)
            if event_timestamp_s is not None:
                event_timestamp_us = session_timestamp_us(event_timestamp_s)
                if max(observation["capture_ended_us"], observation["input_sample_timestamp_us"]) >= event_timestamp_us:
                    # Strict ordering must survive conversion to integer microseconds.
                    # Keep the raw event, never invent a timestamp for this picture.
                    lease.release()
                    return
                event_timestamp_ms = event_timestamp_us // 1_000
                observation["event_timestamp_ms"] = event_timestamp_ms
                observation["event_timestamp_us"] = event_timestamp_us
                observation["alignment_delay_ms"] = max(
                    0, timestamp_ms - event_timestamp_ms
                )
                observation["pre_event_frame_age_us"] = event_timestamp_us - observation["capture_ended_us"]

            frame_start_perf = time.perf_counter()
            writer_queue_started_perf = time.perf_counter()
            snapshot = snapshot_without_ignored_key(
                lease.input_snapshot,
                getattr(args, "annotation_hotkey", None),
            )
            try:
                async_writer.write_step(
                    frame=lease.rgb_frame,
                    input_snapshot=snapshot,
                    timestamp_ms=timestamp_ms,
                    input_observation=observation,
                    frame_lease=lease,
                )
            except BaseException:
                lease.release()
                raise
            queued_perf = time.perf_counter()
            metrics.observe(
                frame_capture_ms=max(
                    0,
                    int(
                        round(
                            (lease.capture_ended_s - lease.capture_started_s)
                            * 1_000.0
                        )
                    ),
                ),
                writer_queue_delay_ms=int(
                    round((queued_perf - writer_queue_started_perf) * 1_000.0)
                ),
            )
            _ = frame_start_perf  # Kept for parity with legacy timing diagnostics.
            last_enqueued_timestamp_ms = timestamp_ms
            last_enqueued_frame_id = lease.frame_id
            enqueued_step_count += 1

        def enqueue_selection(
            selection,
            *,
            following_event_index: int | None,
        ) -> None:
            if selection is None:
                return
            if selection.event_index is not None:
                metrics.observe_frame_selection(
                    primary_missing=selection.primary_frame is None,
                    watermark_reached=selection.capture_watermark_reached,
                )
                if selection.primary_frame is None and metrics.missing_primary_event_count <= 5:
                    log(f"事件={selection.event_index} · 缓存内没有早于操作的完整画面"
                        f" · 操作时间={session_timestamp_us(selection.event_timestamp_s)} us"
                        f" · 缓存帧数={timeline.ring_size} · 等待下一帧超时={not selection.capture_watermark_reached}")
            transferred_ids: set[int] = set()
            try:
                for role, lease in selection.leases_in_timestamp_order():
                    enqueue_frame(
                        lease,
                        role=role,
                        event_index=selection.event_index,
                        event_timestamp_s=(selection.event_timestamp_s if selection.event_index is not None else None),
                        following_event_index=following_event_index,
                        explicit_no_input=False,
                        capture_watermark_reached=(
                            selection.capture_watermark_reached
                        ),
                    )
                    transferred_ids.add(lease.frame_id)
            except BaseException:
                for _role, lease in selection.leases_in_timestamp_order():
                    if lease.frame_id not in transferred_ids:
                        lease.release()
                raise

        def finalize_open_interval(
            boundary_timestamp_s: float,
            *,
            following_event_index: int | None,
        ) -> None:
            if timeline.open_event_timestamp_s is None:
                return
            selection = timeline.finalize_before_next_event(
                next_event_timestamp_s=boundary_timestamp_s,
            )
            enqueue_selection(
                selection,
                following_event_index=following_event_index,
            )

        def close_capture_span(end_us: int, *, link_next: bool) -> None:
            async_writer.flush()
            coincident = writer.current_segment_last_event_us == end_us
            writer.finish_recording_segment(end_us=end_us, link_next=link_next)
            if coincident:
                log(f"段末输入已保留 · 最后事件={writer.event_count - 1} · 与暂停或结束同刻={end_us} us")

        def arm_input(kind: str) -> None:
            """Observe a fresh ring entry, never create a standalone startup picture."""
            nonlocal pending_presets, baseline_snapshot, input_source_accept_after_s
            nonlocal frame_ready_us, warmup_count, warmup_drops
            frame_ready_us = None
            timeout = _INITIAL_FRAME_WAIT_SECONDS
            lease = timeline.acquire_earliest_frame(
                started_at_s=timeline_origin_s, ended_at_s=float("inf"), timeout_s=timeout)
            if focus is not None and focus.loss() is not None:
                if lease is not None:
                    lease.release()
                log(f"{kind} · 等待期间目标离开前台，输入未启用")
                return
            if lease is None:
                log(f"{kind}失败 · 等待 {timeout:g} 秒仍没有本段完整画面，输入未启用")
                raise RuntimeError(f"continuous capture did not start within {timeout:g} seconds")
            with lease:
                if capture_region is None:
                    height, width = lease.rgb_frame.shape[:2]
                    writer.bind_input_frame_size(width, height)
                ready_s = max(lease.capture_ended_s, lease.input_sample_timestamp_s)
                frame_ready_us = session_timestamp_us(ready_s)
                ready_snapshot = snapshot_without_ignored_key(
                    lease.input_snapshot, getattr(args, "annotation_hotkey", None))
            # Raw Input was already tracking holds while the capture backend initialized.
            # Seal only the unavailable interval, preserving any *later* queued event.
            input_source_accept_after_s = max(input_source_accept_after_s, ready_s)
            discarded = len(poller.drain_pending_events_through(input_source_accept_after_s))
            # A wheel is not a new segment. Keep its ordered release ledger
            # unless the gate actually skipped input while waiting for pixels.
            if first_edge_us is None or discarded:
                baseline_snapshot = ready_snapshot
            warmup_count += 1
            warmup_drops += discarded
            log(f"{kind}就绪 · 画面及状态采样耗时 {(ready_s-timeline_origin_s)*1000:.3f} ms"
                f" · 就绪时间={frame_ready_us} us · 未记录首图前及同刻输入 {discarded} 条")
            if focus is not None:
                if pending_presets is not None:
                    apply_live_task_control_command(pending_presets, writer=writer, async_writer=async_writer, args=args)
                    pending_presets = None
                focus.publish("recording")

        try:
            arm_input(start_kind)
        except BaseException as exc:
            _close_capture_resources(sampler, timeline, async_writer, primary_error=exc)
            raise

        def queue_input(snapshot: GuiInputSnapshot, event_us: int) -> None:
            """Only real edges can anchor a group. The capture ring is never polled on a timer."""
            nonlocal first_edge_us, prediction_candidates, last_prediction_frame_id
            lease = None
            # A cold start has no queued action prefix. For all subsequent
            # edges preserve the closest causal look-back for any merge width.
            if first_edge_us is None:
                first_edge_us = event_us
            else:
                target_us = event_us - lead_us
                if target_us >= max(first_edge_us, segment_offset_us):
                    prediction_candidates += 1
                    target_s = timeline_origin_s + (target_us - segment_offset_us) / 1e6
                    lease = timeline.acquire_observation(target_s, since_s=timeline_origin_s)
                    if lease is not None:
                        if lease.frame_id == last_prediction_frame_id:
                            lease.release()
                            lease = None
                        else:
                            last_prediction_frame_id = lease.frame_id
            try:
                async_writer.write_input_event(
                    timestamp_ms=event_us // 1000, timestamp_us=event_us,
                    event_type=snapshot.capture_reason or "input_event", input_snapshot=snapshot,
                    context_only=context_only,
                    prediction_lease=lease,
                    prediction_capture_us=session_timestamp_us(lease.capture_ended_s) if lease else None,
                )
            except BaseException:
                if lease is not None:
                    lease.release()
                raise

        def publish_input(snapshot: GuiInputSnapshot) -> None:
            nonlocal late_source_boundary_events_discarded, warmup_drops
            if not _snapshot_requires_capture(baseline_snapshot, snapshot):
                return
            event_timestamp_s = float(snapshot.timestamp_s)
            event_timestamp_us = session_timestamp_us(event_timestamp_s)
            if frame_ready_us is None or event_timestamp_us <= frame_ready_us:
                warmup_drops += 1
                return
            # A delayed mapped message must not be clamped into time zero or
            # attached to a task/resume epoch that began after its source time.
            # The production poller normally catches this before enqueuing;
            # keep a recorder-side guard for alternate/fake poller consumers.
            if event_timestamp_s <= input_source_accept_after_s:
                late_source_boundary_events_discarded += 1
                return
            motion.feed(snapshot, baseline_snapshot, commit_input)

        def commit_input(snapshot: GuiInputSnapshot) -> None:
            nonlocal next_event_index, baseline_snapshot, unanchored_drops
            event_timestamp_s = float(snapshot.timestamp_s)
            event_timestamp_us = session_timestamp_us(event_timestamp_s)
            finalize_open_interval(event_timestamp_s, following_event_index=next_event_index)
            if not timeline.open_event(event_index=next_event_index, event_timestamp_s=event_timestamp_s,
                                       require_primary=first_edge_us is None,
                                       frame_cutoff_s=frame_cutoff(event_timestamp_s)):
                unanchored_drops += 1
                if unanchored_drops <= 5:
                    log(f"忽略首操作 · 早于 {event_timestamp_us} us 的画面已不在缓存"
                        f" · 缓存帧数={timeline.ring_size}")
                baseline_snapshot = snapshot
                return
            queue_input(snapshot, event_timestamp_us)
            next_event_index += 1
            baseline_snapshot = snapshot

        def drain_control_boundary(cutoff_s: float) -> GuiInputSnapshot:
            nonlocal input_source_accept_after_s
            drain = getattr(poller, "drain_pending_events_through", None)
            if drain is None:
                raise RuntimeError("input poller must support atomic boundary FIFO draining")
            for pending in drain(cutoff_s):
                publish_input(snapshot_without_ignored_key(pending, getattr(args, "annotation_hotkey", None)))
            # The tail belongs to the old task/supervision/clock, never the next one.
            motion.flush(baseline_snapshot, commit_input)
            input_source_accept_after_s = max(input_source_accept_after_s, float(cutoff_s))
            return baseline_snapshot

        def flush_idle_motion() -> GuiInputSnapshot:
            if motion.pending is not None and motion.idle(time.perf_counter()):
                motion.flush(baseline_snapshot, commit_input)
            return baseline_snapshot

        def set_context_only(enabled: bool) -> None:
            nonlocal context_only
            if type(enabled) is not bool:
                raise ValueError("set_context_only requires a boolean enabled")
            context_only = enabled

        def task_control_handler(command: RecorderControlCommand) -> bool:
            nonlocal pending_presets
            if command == "set_intent_presets":
                pending_presets = None
            if command == "set_context_only":
                set_context_only(command.data.get("enabled"))
                return False
            boundary_timestamp_s = getattr(command, "boundary_timestamp_s", None)
            if boundary_timestamp_s is None:
                boundary_timestamp_s = time.perf_counter()
            if command == "task_switch" and not capture_is_paused:
                finalize_open_interval(
                    boundary_timestamp_s,
                    following_event_index=None,
                )
                async_writer.flush()
            apply_live_task_control_command(
                command,
                writer=writer,
                async_writer=async_writer,
                args=args,
            )
            # The next edge owns the new task; no control-only screenshots.
            return False

        def run_wheel(opened: RecorderControlCommand) -> RecorderControlCommand | None:
            """Freeze logical time without sealing the current training segment."""
            nonlocal timeline_origin_s, segment_offset_us, input_source_accept_after_s
            nonlocal baseline_snapshot, next_event_index, wheel_frozen_us
            begin = max(_wheel_time(opened), input_source_accept_after_s, baseline_snapshot.timestamp_s)
            drain_control_boundary(begin)
            # Commit any older decision before changing task metadata or the time mapping.
            finalize_open_interval(begin, following_event_index=next_event_index)
            async_writer.flush()
            frozen_us = session_timestamp_us(begin)
            # If a held game key is released over the wheel only an image
            # taken BEFORE opening is eligible. Keep one lease, not the ring.
            held = baseline_snapshot.keys_down or baseline_snapshot.mouse_buttons_down
            before = timeline.acquire_latest_before(frame_cutoff(begin)) if held else None
            after_wheel = context_only
            releases = []
            last_drain = begin

            def drain_wheel(cutoff):
                # The overlay normally suppresses its own input. If the user
                # switches windows while editing, don't let motion fill the
                # FIFO. Retain at most one release per previously held control.
                nonlocal last_drain
                for event in poller.drain_pending_events_through(cutoff):
                    prior = releases[-1] if releases else baseline_snapshot
                    release = _wheel_release(prior, event, begin)
                    if release is not None:
                        releases.append(release)
                last_drain = cutoff

            try:
                while True:
                    check_started = time.perf_counter()
                    if focus is not None and focus.poll()[0] == "closed":
                        command = RecorderControlCommand("finish")
                        command.boundary_timestamp_s = end = check_started
                        break
                    command = _consume_control_file_command(
                        getattr(args, "control_file", None),
                        allowed={"finish", "pause", "wheel_close", *RECORDER_TASK_CONTROL_COMMANDS},
                        control_generation=getattr(args, "control_generation", None),
                    )
                    if command is None:
                        # Keep a margin for wheel_close being published. If
                        # queued, use its exact sender time instead of now.
                        if check_started - last_drain >= .2:
                            drain_wheel(check_started - .1)
                        time.sleep(args.input_poll_ms / 1_000.0)
                        continue
                    if not isinstance(command, RecorderControlCommand):
                        command = RecorderControlCommand(str(command))
                    if command == "set_context_only":
                        # The last choice wins. A release of a previously held key
                        # at the frozen instant still belongs to the pre-wheel mode.
                        after_wheel = command.data.get("enabled")
                        continue
                    if command in RECORDER_TASK_CONTROL_COMMANDS:
                        apply_live_task_control_command(
                            command, writer=writer, async_writer=async_writer, args=args)
                        continue
                    if command not in ("wheel_close", "pause", "finish"):
                        continue
                    command.boundary_timestamp_s = time.perf_counter()
                    end = max(begin, _wheel_time(command))
                    break

                if focus is not None:
                    focus.acknowledge()
                    if command == "wheel_close":
                        # The controller withdraws the wheel before returning
                        # focus. Keep that transition inside the frozen clock.
                        deadline = time.perf_counter() + .15
                        while focus.poll()[0] != "active":
                            end = time.perf_counter()
                            if focus.closed or end >= deadline:
                                break
                            time.sleep(.005)
                drain_wheel(end)
                if releases and before is None and first_edge_us is None:
                    log(f"圆盘打开前无可用画面 · 首次松开仅更新保持状态，共 {len(releases)} 条")
                    baseline_snapshot = releases[-1]
                    releases.clear()
                for release in releases:
                    if before is not None:
                        lease, before = before, None
                        enqueue_frame(lease, role="event_primary", event_index=next_event_index,
                                      event_timestamp_s=begin, following_event_index=next_event_index + len(releases))
                    queue_input(release, frozen_us)
                    next_event_index += 1
                    baseline_snapshot = release
            finally:
                if before is not None:
                    before.release()

            # The input queue and capture ring use physical time. Rebase only
            # serialization; preserve post-close edges already in the FIFO.
            timeline.ignore_capture_interval(begin, end)
            input_source_accept_after_s = end
            timeline_origin_s = end
            segment_offset_us = frozen_us
            baseline_snapshot = replace(baseline_snapshot, timestamp_s=end)
            wheel_frozen_us += round((end - begin) * 1_000_000)
            set_context_only(after_wheel)
            if command == "wheel_close":
                if "task" in command.data:
                    # Commit only the final choice, after any old in-game releases.
                    # The empty string is a real unnamed task; absence means cancel.
                    apply_live_task_control_command(
                        RecorderControlCommand("task_switch", {
                            "user_instruction": command.data["task"],
                            "color": command.data.get("color", ""),
                        }), writer=writer, async_writer=async_writer, args=args)
                arm_input("圆盘关闭")
                return None
            return command

        recording_finished_normally = False
        loop_error: BaseException | None = None
        try:
            while True:
                next_snapshot, _next_observation, control_action = (
                    _sample_next_input_state(
                        poller,
                        baseline=baseline_snapshot,
                        args=args,
                        frame_step=max(0, enqueued_step_count - 1),
                        frame_timestamp_ms=(
                            0
                            if last_enqueued_timestamp_ms is None
                            else last_enqueued_timestamp_ms
                        ),
                        task_control_handler=task_control_handler,
                        control_boundary_handler=drain_control_boundary,
                        idle_handler=flush_idle_motion,
                    )
                )

                from_wheel = control_action == "wheel_open"
                if from_wheel:
                    control_action = run_wheel(control_action)
                    if control_action is None:
                        continue

                if control_action == "finish":
                    finish_timestamp_s = getattr(control_action, "boundary_timestamp_s", None)
                    if finish_timestamp_s is None:
                        finish_timestamp_s = time.perf_counter()
                    open_event_timestamp_s = timeline.open_event_timestamp_s
                    if open_event_timestamp_s is not None:
                        finish_timestamp_s = max(finish_timestamp_s, open_event_timestamp_s)
                    finalize_open_interval(
                        finish_timestamp_s,
                        following_event_index=None,
                    )
                    # Seal the last real action using the stop clock, not a later image.
                    close_capture_span(session_timestamp_us(finish_timestamp_s), link_next=False)
                    recording_finished_normally = True
                    metrics.observe_control_event(
                        "finish",
                        step_index=max(-1, enqueued_step_count - 1),
                        timestamp_ms=(
                            0
                            if last_enqueued_timestamp_ms is None
                            else last_enqueued_timestamp_ms
                        ),
                    )
                    break

                if control_action == "pause":
                    reason = getattr(control_action, "data", {}).get("focus_reason") or "manual"
                    label = {"manual": "手动暂停", "background": "目标离开前台",
                             "minimized": "目标窗口最小化", "unknown": "目标窗口状态未知"}.get(reason, reason)
                    pause_started_wall_time = datetime.now().astimezone()
                    pause_started_perf = getattr(control_action, "boundary_timestamp_s", None)
                    if pause_started_perf is None:
                        pause_started_perf = time.perf_counter()
                    finalize_open_interval(
                        pause_started_perf,
                        following_event_index=None,
                    )
                    sampler.set_paused(True)
                    log(f"暂停 · {label} ({reason}) · 清空画面缓存 · 下一事件={next_event_index}")
                    capture_is_paused = True
                    pause_us = session_timestamp_us(pause_started_perf)
                    close_capture_span(pause_us, link_next=True)
                    first_edge_us = None
                    last_prediction_frame_id = -1
                    if focus is not None:
                        if getattr(control_action, "data", {}).get("focus_reason"):
                            focus.pauses += 1
                        else:
                            focus.manual = True
                        focus.acknowledge()
                        pending_task = getattr(control_action, "pending_task", None)
                        if pending_task is not None:
                            task_control_handler(pending_task)
                    resume_snapshot, finish_requested, _pause_duration_ms = (
                        _pause_until_resume_or_finish(
                            writer,
                            poller,
                            args=args,
                            task_control_handler=task_control_handler,
                            pause_started_wall_time=pause_started_wall_time,
                            pause_started_perf=pause_started_perf,
                        )
                    )
                    capture_is_paused = False
                    if finish_requested:
                        recording_finished_normally = True
                        break
                    # Use the actual input reset instant instead of subtracting
                    # a rounded wall-clock pause interval from every timestamp.
                    timeline_origin_s = float(resume_snapshot.timestamp_s)
                    segment_offset_us = pause_us
                    sampler.set_paused(False)
                    baseline_snapshot = resume_snapshot
                    arm_input("暂停恢复")
                    continue

                publish_input(next_snapshot)
        except BaseException as exc:
            loop_error = exc
            log(f"录制中断 · 下一事件={next_event_index} · {exc!r} · {async_writer.diagnostics()}")
            raise
        finally:
            try:
                _close_capture_resources(sampler, timeline, async_writer, primary_error=loop_error)
            finally:
                log(f"写入收尾 · {async_writer.diagnostics()}")

        # If the target vanished before our first frame, the active task (if any)
        # still belongs to the previous invocation. Never close it on a no-op append.
        if recording_finished_normally and (writer.step_count > run_start_step
                or len(writer.session_payload["task_segments"]) > initial_task_count):
            writer.finish_active_task()
        summary = writer.timeline_summary
        session = writer.session_payload
        log(f"结束 · 新增 {next_event_index-run_start_event} 条操作 · 就绪 {warmup_count} 次"
            f" · 首图前及同刻忽略 {warmup_drops} 条 · 无图首操作 {unanchored_drops} 条"
            f" · 合并鼠标轨迹点 {motion.coalesced} 条"
            f" · 迟到边界输入 {late_source_boundary_events_discarded} 条")

    recording_metrics = _recording_metrics_payload(summary, metrics)
    if hasattr(sampler, "capture_metrics"):
        recording_metrics.update(sampler.capture_metrics())
    recording_metrics.update(
        {
            "run_start_step": run_start_step,
            "target_closed": bool(focus and focus.closed),
            "focus_pauses": focus.pauses if focus else 0,
            "wheel_frozen_us": wheel_frozen_us,
            "prediction_window_ms": args.prediction_window_ms,
            "mouse_move_interval_ms": args.mouse_move_interval_ms,
            "mouse_motion_coalesced": motion.coalesced,
            "prediction_candidates": prediction_candidates,
            "prediction_observations": writer.prediction_observation_count,
            "prediction_new_images": writer.prediction_new_image_count,
            "writer_queue_capacity": async_writer.queue.maxsize,
            "writer_queue_peak": async_writer.peak_depth,
            "writer_queue_delay_max_ms": max(metrics.writer_queue_delay_max_ms, round(async_writer.max_wait_ms)),
            "writer_commit_max_ms": round(async_writer.max_commit_ms, 2),
            "run_start_event": run_start_event,
            "continuous_capture_peak_live_bytes": timeline.peak_live_frame_bytes,
            "continuous_capture_rejected_frames": timeline.rejected_frame_count,
            "continuous_capture_byte_budget": config.max_buffer_bytes,
            "capture_policy": "raw_input_edges",
            "capture_warmup_count": warmup_count,
            "capture_warmup_events_discarded": warmup_drops,
            "capture_unanchored_events_discarded": unanchored_drops,
            "recorder_late_source_boundary_events_discarded": late_source_boundary_events_discarded,
        }
    )
    boundary_diagnostics = getattr(poller, "boundary_diagnostics", None)
    if callable(boundary_diagnostics):
        recording_metrics.update(boundary_diagnostics())
    return {
        "ok": True,
        "session_id": session["session"]["session_id"],
        "control_generation": getattr(args, "control_generation", None),
        "output_dir": str(args.output_dir),
        "session_json": str(args.output_dir / "session.json"),
        "steps_jsonl": str(args.output_dir / session["steps_path"]),
        "events_jsonl": str(args.output_dir / session["events_path"]),
        "source": "screen",
        "input": "windows",
        "step_count": summary.step_count,
        "event_count": next_event_index,
        "frame_count": summary.step_count,
        "thumbnail_count": 0,
        "task_segments": session["task_segments"],
        "first_step": summary.first_step,
        "last_step": summary.last_step,
        "recording_metrics": recording_metrics,
    }


def _close_capture_resources(sampler, timeline, async_writer, *, primary_error=None):
    """Release every capture resource without masking the triggering failure."""
    errors = []
    for label, resource in (("capture sampler", sampler), ("frame timeline", timeline),
                            ("async recording writer", async_writer)):
        try:
            resource.close()
        except BaseException as exc:
            errors.append((label, exc))
    if not errors:
        return
    target = primary_error if primary_error is not None else errors[0][1]
    for label, error in errors:
        if error is not target:
            target.add_note(f"{label} close also failed: {error!r}")
    if primary_error is None:
        raise target


class RecordingLoopMetrics:
    """汇总录制性能；统计内存不随帧数增长，仅额外保留暂停和结束事件。"""

    def __init__(self) -> None:
        # ------------------------------- 初始化性能聚合值 -------------------------------

        # observation_count 区分“最大值为 0”与“尚未采样”。
        self.observation_count = 0

        # 结束摘要只使用最大耗时；无需为长时间录制保存每一帧的耗时列表。
        self.frame_capture_max_ms = 0

        # writer_queue_delay_max_ms 记录生产线程入队等待的最坏耗时。
        self.writer_queue_delay_max_ms = 0

        # ------------------------------- 初始化控制事件列表 -------------------------------

        # 控制事件数量通常很小，保留完整列表便于复盘 pause/finish 边界。
        self.control_events: list[dict[str, int | str]] = []
        self.missing_primary_event_count = 0
        self.capture_watermark_timeout_count = 0

    def observe(self, *, frame_capture_ms: int, writer_queue_delay_ms: int) -> None:
        """合并一帧截图和异步写入队列等待耗时。"""

        # ------------------------------- 更新观察计数 -------------------------------

        # 每帧只更新三个标量，内存占用不随录制时长增长。
        self.observation_count += 1

        # ------------------------------- 更新最大耗时 -------------------------------

        # frame_capture_max_ms 保留当前所有帧中的最大截图耗时。
        self.frame_capture_max_ms = max(
            self.frame_capture_max_ms, int(frame_capture_ms)
        )

        # writer_queue_delay_max_ms 保留当前所有帧中的最大入队等待耗时。
        self.writer_queue_delay_max_ms = max(
            self.writer_queue_delay_max_ms,
            int(writer_queue_delay_ms),
        )

    def observe_control_event(
        self, event_type: str, *, step_index: int, timestamp_ms: int
    ) -> None:
        """记录一次暂停、结束或暂停中结束的时间轴边界。"""

        # ------------------------------- 追加控制边界 -------------------------------

        # 控制事件按发生顺序追加，数量只与人工 pause/finish 次数相关。
        self.control_events.append(
            {
                # type 区分 pause、finish 和 pause 内 finish。
                "type": str(event_type),
                # step_index 指向控制动作生效前最后一个已入队 step。
                "step_index": int(step_index),
                # timestamp_ms 使用与录制 step 相同的 session 全局时间轴。
                "timestamp_ms": int(timestamp_ms),
            }
        )

    def observe_frame_selection(
        self, *, primary_missing: bool, watermark_reached: bool
    ) -> None:
        if primary_missing:
            self.missing_primary_event_count += 1
        if not watermark_reached:
            self.capture_watermark_timeout_count += 1


def _writer_limits(config: ContinuousCaptureConfig, width: int | None, height: int | None):
    """Limit queued leases so the capture ring still has room for lookback."""
    frame_bytes = width * height * 3 if width and height else 3840 * 2160 * 3
    frames = min(config.ring_capacity, config.max_buffer_bytes // frame_bytes)
    capacity = max(1, min(64, frames // 3))
    # 留足预测提前量、消息延迟和采样余量；小缓冲不能直接等满半秒。
    headroom = ((frames - capacity - 3) / config.frames_per_second
                - (PREDICTION_LEAD_MS + config.callback_lateness_ms) / 1000)
    # Never shorten the previous allowance, even when desktop size is unknown.
    return capacity, max(.1, min(headroom, RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS))


class AsyncRecordingStepWriter:
    """有界并行编码，单线程按入队次序提交文件和元数据。"""

    # _STOP 是只在本进程内使用的唯一队列结束哨兵。
    _STOP = object()

    def __init__(
        self,
        writer: RecordingSessionWriter,
        *,
        max_queue_size: int = 32,
        recovery_timeout: float = RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS,
        log: Callable[[str], None] | None = None,
    ) -> None:
        # ------------------------------- 校验队列配置 -------------------------------

        # 有界队列容量必须是真实正整数；bool/float 不能被 queue.Queue 隐式解释。
        if isinstance(max_queue_size, bool) or not isinstance(max_queue_size, Integral):
            raise ValueError("max_queue_size must be an integer")

        # 有界队列必须至少容纳一个待写 step。
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")

        # ------------------------------- 保存 Writer 与队列 -------------------------------

        # writer 只在后台线程调用，避免主录制循环被 PNG 编码和磁盘 flush 阻塞。
        if (isinstance(recovery_timeout, bool) or not isinstance(recovery_timeout, (int, float))
                or not math.isfinite(recovery_timeout) or recovery_timeout <= 0):
            raise ValueError("recovery_timeout must be positive and finite")
        self.writer = writer
        self.worker_count = min(6, max_queue_size, max(1, (os.cpu_count() or 2) // 2))
        self.encoder = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix="recording-png")
        self.recovery_timeout = recovery_timeout
        self.log = log
        self.max_wait_ms = self.max_commit_ms = 0.
        self.peak_depth = self.congestion_count = 0
        self._active: tuple[str, float] | None = None
        # 仅生产线程维护近期已入队的主图编号，不持有像素或 PNG。
        # 连续鼠标移动时，提前 320 ms 的图往往已作为主图排在 FIFO 前面。
        self._primary_ids: deque[int] = deque(maxlen=256)

        # queue 对录制速度施加背压，磁盘持续落后时不会无限堆积 RGB 帧。
        self.queue: queue.Queue[dict[str, object] | object] = queue.Queue(
            maxsize=max_queue_size
        )

        # ------------------------------- 创建唯一消费线程 -------------------------------

        # thread 是唯一消费线程，保证 RecordingSessionWriter 不发生并发写。
        self.thread = threading.Thread(
            target=self._run, name="recording-step-writer", daemon=True
        )

        # ------------------------------- 初始化异常与生命周期状态 -------------------------------

        # error 保存第一条后台异常，生产线程会尽快重新抛出。
        self.error: BaseException | None = None

        # error_lock 保证主线程读取和后台线程写入 error 时状态完整。
        self.error_lock = threading.Lock()

        # started/closed 明确约束 write、flush 和 close 的调用顺序。
        self.started = False

        # closed 一旦置 True 就不允许重新启动或继续写入。
        self.closed = False

    def start(self) -> None:
        """启动唯一后台消费线程；重复调用保持幂等。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # close 后启动会产生永远等不到 STOP 的消费者线程，必须明确拒绝。
        if self.closed:
            raise RuntimeError("async recording writer is closed")

        # 重复 start 不创建第二个消费者线程。
        if self.started:
            return

        # ------------------------------- 启动消费线程 -------------------------------

        # 只有 Thread.start 成功后才发布 started；启动失败时 close 不能向无消费者队列投递 STOP。
        self.thread.start()

        # 启动成功后开放 write_step/flush。
        self.started = True

    def write_step(
        self,
        *,
        frame: np.ndarray,
        input_snapshot: GuiInputSnapshot,
        timestamp_ms: int,
        input_observation: dict[str, object],
        frame_lease: CapturedFrameLease | None = None,
    ) -> None:
        """把一帧及其输入快照原子加入有界后台写入队列。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # 未启动时没有消费者，直接 put 可能在队列填满后永久阻塞。
        if not self.started:
            raise RuntimeError("async recording writer is not started")

        # close 后禁止再接收帧。
        if self.closed:
            raise RuntimeError("async recording writer is closed")

        # 入队前先传播后台已有写入异常。
        self._raise_if_failed()

        # ------------------------------- 构造并提交写入 Payload -------------------------------

        # 生产实时路径只允许短暂等待空槽；持续落后会延迟未来截图并破坏输入时序。
        self._put_with_failure_checks(
            {
                "kind": "step",
                # frame 是由截图源返回、由队列独占到写盘完成的 RGB 数组。
                "frame": frame,
                # input_snapshot 与该帧在主循环中已经完成配对。
                "input_snapshot": input_snapshot,
                # timestamp_ms 是严格递增的 session 全局时间。
                "timestamp_ms": int(timestamp_ms),
                # observation 使用副本，调用方后续修改不会影响后台写入。
                "input_observation": dict(input_observation),
                "frame_lease": frame_lease,
            },
            # 实时帧只等待一个有限恢复窗口，持续拥塞会停止录制以保护输入/图像对齐。
            wait_when_full=False,
        )

        # 入队后由写入线程独占帧引用。下一次入队或 flush/close 再转发后台异常。

    def write_input_event(
        self,
        *,
        timestamp_ms: int,
        timestamp_us: int | None = None,
        event_type: str,
        input_snapshot: GuiInputSnapshot,
        prediction_lease: CapturedFrameLease | None = None,
        prediction_capture_us: int | None = None,
        context_only: bool = False,
    ) -> None:
        """Queue one input edge even when no captured frame exists."""

        if not self.started:
            raise RuntimeError("async recording writer is not started")
        if self.closed:
            raise RuntimeError("async recording writer is closed")
        self._raise_if_failed()
        self._put_with_failure_checks(
            {
                "kind": "event",
                "timestamp_ms": int(timestamp_ms),
                "timestamp_us": (
                    int(timestamp_ms) * 1_000
                    if timestamp_us is None
                    else int(timestamp_us)
                ),
                "event_type": str(event_type),
                "context_only": context_only,
                "input_snapshot": input_snapshot,
                "frame_lease": prediction_lease,
                "prediction_capture_us": prediction_capture_us,
            },
            wait_when_full=False,
        )

    def flush(self) -> None:
        """等待当前队列内全部帧完成提交，并传播后台写入错误。"""

        # ------------------------------- 校验生命周期 -------------------------------

        # flush 只允许在已启动且尚未关闭时使用。
        if not self.started:
            raise RuntimeError("async recording writer is not started")

        # ------------------------------- 等待队列屏障 -------------------------------

        # Queue.join 等待当前已入队 payload 全部执行 task_done。
        self.queue.join()

        # ------------------------------- 传播后台错误 -------------------------------

        # 队列排空不代表写入成功，必须检查消费者保存的第一条错误。
        self._raise_if_failed()

    def close(self) -> None:
        """封闭生产入口，排空 FIFO，停止线程并传播后台根因。"""

        # ------------------------------- 处理重复关闭 -------------------------------

        # 重复 close 只重抛既有后台错误，不再次投递 STOP。
        if self.closed:
            self._raise_if_failed()
            return

        # ------------------------------- 封闭生产入口 -------------------------------

        # 先封闭生产入口，后续 write_step 会立即失败。
        self.closed = True

        # ------------------------------- 停止已经启动的消费线程 -------------------------------

        try:
            if self.started:
                # STOP 必须排在最后；先排空已提交的任务，再关闭编码池。
                self._put_with_failure_checks(self._STOP, check_failure=False)
                self.queue.join()
                self.thread.join()
        finally:
            self.encoder.shutdown(wait=True, cancel_futures=True)

        # ------------------------------- 传播后台根因 -------------------------------

        # 最后把后台根因带到调用线程。
        self._raise_if_failed()

    def _run(self) -> None:
        """在唯一后台线程按 FIFO 顺序提交录制步骤。"""

        # ------------------------------- 串行消费录制 step -------------------------------

        # 消费线程持续运行到读取唯一 STOP 哨兵。
        while True:
            # queue.get 阻塞等待下一帧或停止信号。
            item = self.queue.get()
            started = monotonic()
            prepared = None
            work = item.pop("png_work", None) if isinstance(item, dict) else None

            try:
                # STOP 位于 FIFO 尾部，看到它时前面的所有 payload 都已处理。
                if item is self._STOP:
                    return

                # 第一条写错误后不再尝试写后续帧，只负责排空队列并让主线程结束。
                if self._get_error() is not None:
                    continue

                # payload 是当前待提交的 step 字典。
                payload = item

                # 队列只允许 step 字典和 STOP，出现其它对象说明内部协议损坏。
                if not isinstance(payload, dict):
                    raise TypeError("invalid async recording payload")

                kind = payload.get("kind", "step")
                self._active = (str(kind), started)
                if work is not None:
                    prepared = work.result()
                if kind == "event":
                    prediction = payload.get("frame_lease")
                    self.writer.write_input_event(
                        timestamp_ms=int(payload["timestamp_ms"]),
                        timestamp_us=int(payload["timestamp_us"]),
                        event_type=str(payload["event_type"]),
                        context_only=payload["context_only"],
                        input_snapshot=payload["input_snapshot"],
                        **({"prediction_frame": prediction.rgb_frame,
                            "prediction_capture_us": payload["prediction_capture_us"],
                            "prepared_png": prepared}
                           if prediction is not None else {}),
                    )
                elif kind == "step":
                    # RecordingSessionWriter 串行写 PNG、JSONL 并更新内存时间轴摘要。
                    self.writer.write_step(
                        # frame 是后台队列持有的当前原始截图。
                        payload["frame"],
                        # input_snapshot 是与截图同一逻辑时刻的键鼠保持状态。
                        input_snapshot=payload["input_snapshot"],
                        # timestamp_ms 已在主线程保证严格递增。
                        timestamp_ms=int(payload["timestamp_ms"]),
                        # input_observation 保存触发截图的输入边缘及采样延迟。
                        input_observation=payload["input_observation"],
                        **({"prepared_png": prepared} if prepared is not None else {}),
                    )
                else:
                    raise TypeError(f"invalid async recording payload kind: {kind}")
            except BaseException as exc:
                # 只保留第一条异常，它最接近根因；后续 close/flush 统一从主线程抛出。
                with self.error_lock:
                    # 已有根因时不覆盖。
                    if self.error is None:
                        self.error = exc
            finally:
                # On a failed write, other workers may still be reading their
                # leases. Never acknowledge a frame that is still being encoded.
                if work is not None and not work.cancel():
                    with contextlib.suppress(BaseException):
                        work.result()
                work = prepared = None
                self.max_commit_ms = max(self.max_commit_ms, (monotonic() - started) * 1000)
                self._active = None
                if isinstance(item, dict):
                    lease = item.get("frame_lease")
                    if isinstance(lease, CapturedFrameLease):
                        # Release only after the writer has either durably flushed
                        # the step or recorded a fatal error that stops recording.
                        lease.release()
                # 每个 get 都必须配对 task_done，Queue.join 才能形成可靠提交屏障。
                self.queue.task_done()
                item = payload = None

    def _raise_if_failed(self) -> None:
        """把后台线程保存的第一条异常包装后抛到调用线程。"""

        # ------------------------------- 读取稳定异常引用 -------------------------------

        # 在锁内取得稳定异常引用，离开锁后再 raise。
        error = self._get_error()

        # ------------------------------- 抛出后台根因 -------------------------------

        # 无错误时直接返回。
        if error is not None:
            raise RuntimeError("background recording writer failed") from error

    def _get_error(self) -> BaseException | None:
        """在线程锁保护下读取后台写入错误。"""

        # ------------------------------- 读取共享错误 -------------------------------

        # error_lock 同步后台消费者和前台录制循环。
        with self.error_lock:
            return self.error

    def diagnostics(self) -> str:
        current = self._active
        active = (f"{current[0]} {(monotonic()-current[1])*1000:.1f} ms"
                  if current else "空闲")
        return (f"队列={self.queue.qsize()}/{self.queue.maxsize} · 峰值={self.peak_depth}"
                f" · 拥塞={self.congestion_count} · 最长入队等待={self.max_wait_ms:.1f} ms"
                f" · 最长单项提交(含等待编码)={self.max_commit_ms:.1f} ms · 当前={active}")

    def _put_with_failure_checks(
        self,
        item: dict[str, object] | object,
        *,
        check_failure: bool = True,
        wait_when_full: bool = True,
    ) -> None:
        # A single producer can be at most one item ahead of this bounded FIFO.
        work = None
        lease = item.get("frame_lease") if isinstance(item, dict) else None
        primary = isinstance(lease, CapturedFrameLease) and item["kind"] == "step"
        if isinstance(lease, CapturedFrameLease) and (primary or lease.frame_id not in self._primary_ids):
            compression = self.writer.png_compression_level if primary else 2
            work = self.encoder.submit(prepare_recording_png, lease.rgb_frame, compression)
            item["png_work"] = work
        started = monotonic()
        deadline = started + self.recovery_timeout
        try:
            while True:
                if check_failure:
                    self._raise_if_failed()
                if self.started and not self.thread.is_alive():
                    self._raise_if_failed()
                    raise RuntimeError("async recording writer thread exited unexpectedly")
                try:
                    remaining = max(0., deadline - monotonic())
                    self.queue.put(item, timeout=.05 if wait_when_full else min(.05, remaining))
                    break
                except queue.Full:
                    if wait_when_full or monotonic() < deadline:
                        continue
                    self._raise_if_failed()
                    self.max_wait_ms = max(self.max_wait_ms, (monotonic()-started)*1000)
                    self.congestion_count += 1
                    raise RuntimeError(
                        "recording writer queue is full; stopped to prevent input/frame misalignment"
                        f" · {self.diagnostics()}"
                    ) from None
        except BaseException:
            # A failed enqueue leaves the lease with the caller.
            if work is not None and not work.cancel():
                with contextlib.suppress(BaseException):
                    work.result()
            raise
        # 命中编号只跳过预编码。提交时仍按实际像素去重；未命中则正常编码，
        # 不会因编号重用、任务切换或编解码失败引用另一张图。
        if primary:
            self._primary_ids.append(lease.frame_id)
        if not wait_when_full:
            elapsed = (monotonic()-started)*1000
            self.max_wait_ms = max(self.max_wait_ms, elapsed)
            self.peak_depth = max(self.peak_depth, self.queue.qsize())
            if elapsed >= 50:
                self.congestion_count += 1
                if self.log and (self.congestion_count <= 3 or self.congestion_count % 100 == 0):
                    # 入队成功后 lease 已归写线程。日志失败不得让调用方误判
                    # 为入队失败并在后台使用像素时提前释放 lease。
                    try:
                        self.log(f"写入恢复 · 等待 {elapsed:.1f} ms · {self.diagnostics()}")
                    except Exception:
                        self.log = None


@contextmanager
def input_poller_lifetime(
    poller: WindowsRawInputStatePoller,
) -> Iterator[None]:
    """在保留录制主异常的前提下关闭生产 Raw Input Poller。"""

    # ------------------------------- 运行录制主体 -------------------------------

    try:
        # 录制主体直接使用外层 poller 引用，这个 context 只管理退出动作。
        yield
    except BaseException as body_error:
        # ------------------------------- 异常路径释放自有 Poller -------------------------------

        # 主体已经失败时仍要关闭 Poller，但 close 错误不能覆盖真实录制根因。
        try:
            poller.close()
        except BaseException as close_error:
            # Python 3.11+ 把次生关闭错误附加到原异常说明。
            if hasattr(body_error, "add_note"):
                body_error.add_note(f"input poller close also failed: {close_error!r}")

        # 原始录制异常保持类型和 traceback 不变。
        raise
    else:
        # ------------------------------- 正常路径释放自有 Poller -------------------------------

        # 正常路径中 close 失败就是资源回收主错误，应直接报告给调用方。
        poller.close()


def _region_from_args(args: argparse.Namespace) -> ScreenCaptureRegion | None:
    """把四个可选 viewport 参数转换为截图后端区域对象。"""

    # ------------------------------- 处理全屏路径 -------------------------------

    # left=None 表示全屏录制；四个区域字段的成组约束由 _validate_args 保证。
    if args.left is None:
        return None

    # ------------------------------- 构造区域对象 -------------------------------

    # ScreenCaptureRegion 再次校验高宽并提供 Pillow 所需 bbox。
    return ScreenCaptureRegion(
        args.left, args.top, args.capture_width, args.capture_height
    )


def _validate_args(args: argparse.Namespace) -> None:
    """在创建目录、线程或系统句柄前完整校验录制配置。"""

    target = (getattr(args, "target_hwnd", None), getattr(args, "target_pid", None))
    if any(v is not None for v in target) and not all(type(v) is int and v > 0 for v in target):
        raise ValueError("target-hwnd and target-pid must both be positive integers")
    # ------------------------------- 控制轮询时序 -------------------------------

    # 非正输入轮询周期会让控制命令检查形成忙循环。
    if isinstance(args.input_poll_ms, bool) or not isinstance(
        args.input_poll_ms, Integral
    ):
        raise ValueError("input-poll-ms must be an integer")

    # 轮询周期必须大于 0ms。
    if args.input_poll_ms <= 0:
        raise ValueError("input-poll-ms must be positive")
    args.prediction_window_ms = validate_prediction_window(
        getattr(args, "prediction_window_ms", DEFAULT_PREDICTION_WINDOW_MS)
    )
    args.mouse_move_interval_ms = validate_mouse_move_interval(
        getattr(args, "mouse_move_interval_ms", DEFAULT_MOUSE_MOVE_INTERVAL_MS)
    )

    # annotation_hotkey 必须在创建 Raw Input 线程前规范化，后续过滤和热键注册使用同一名称。
    args.annotation_hotkey = normalize_recorder_annotation_hotkey(
        getattr(args, "annotation_hotkey", DEFAULT_RECORDER_ANNOTATION_HOTKEY)
    )

    capture_max_buffer_mib = getattr(
        args,
        "capture_max_buffer_mib",
        DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    )
    if (
        isinstance(capture_max_buffer_mib, bool)
        or not isinstance(capture_max_buffer_mib, Integral)
        or capture_max_buffer_mib <= 0
    ):
        raise ValueError("capture-max-buffer-mib must be a positive integer")
    _continuous_capture_config_from_args(args)

    # controller_process_id 只在统一桌面客户端启动子进程时存在。
    controller_process_id = getattr(args, "controller_process_id", None)
    if controller_process_id is not None and (
        isinstance(controller_process_id, bool)
        or not isinstance(controller_process_id, Integral)
        or controller_process_id <= 0
    ):
        raise ValueError("controller-process-id must be a positive integer")

    # ------------------------------- 坐标与图像编码 -------------------------------
    # 归一化坐标参考空间必须能表示至少一个有效坐标范围。
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in (args.coordinate_reference_width, args.coordinate_reference_height)
    ):
        raise ValueError("coordinate reference width/height must be integers")
    if args.coordinate_reference_width <= 0 or args.coordinate_reference_height <= 0:
        raise ValueError("coordinate reference width/height must be positive")

    # getattr 兼容只构造最小 Namespace 的单元测试。
    png_compression_level = getattr(args, "png_compression_level", 0)

    # bool/float/字符串不能被压缩配置静默转换为整数。
    if isinstance(png_compression_level, bool) or not isinstance(
        png_compression_level, Integral
    ):
        raise ValueError("png-compression-level must be an integer")

    # Pillow PNG compress_level 的合法闭区间是 [0, 9]。
    if png_compression_level < 0 or png_compression_level > 9:
        raise ValueError("png-compression-level must be in [0, 9]")

    # ------------------------------- 捕获区域完整性 -------------------------------
    # viewport 四字段必须全空或全有，不能用部分旧值拼出不确定矩形。
    region_values = [args.left, args.top, args.capture_width, args.capture_height]
    if any(value is not None for value in region_values) and any(
        value is None for value in region_values
    ):
        raise ValueError(
            "viewport-left, viewport-top, viewport-width, and viewport-height must be provided together"
        )

    # 完整 viewport 的四个字段必须是真实整数，不能截断浮点坐标或接受 bool。
    if all(value is not None for value in region_values) and any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in region_values
    ):
        raise ValueError("viewport coordinates and dimensions must be integers")

    # 多显示器 left/top 允许为负，只有高宽必须为正。
    if args.capture_width is not None and (
        args.capture_width <= 0 or args.capture_height <= 0
    ):
        raise ValueError("viewport width/height must be positive")

    # ------------------------------- 控制命令协议 -------------------------------
    # generation 只有配合 control file 才有意义，单独传入通常表示 CLI 参数拼装错误。
    control_file = getattr(args, "control_file", None)
    control_generation = getattr(args, "control_generation", None)
    if control_generation is not None and control_file is None:
        raise ValueError("control-generation requires control-file")

    if control_generation is not None:
        # generation 会进入控制命令文件名，只允许稳定的 ASCII 字母、数字、连字符和下划线。
        if not isinstance(control_generation, str):
            raise ValueError("control-generation must be a string")
        generation = control_generation.strip()
        if not generation or any(
            not (character.isascii() and (character.isalnum() or character in "-_"))
            for character in generation
        ):
            raise ValueError(
                "control-generation may contain only ASCII letters, digits, '-' and '_'"
            )

        # 首尾空白虽然会被校验时忽略，但不能继续进入文件名形成肉眼难辨的不同 generation。
        if generation != control_generation:
            raise ValueError("control-generation cannot contain surrounding whitespace")

    # ------------------------------- Session 文本与覆盖开关 -------------------------------
    # 这些字段直接写入 session.json，必须保持稳定 JSON 类型。
    if (
        not isinstance(args.title, str)
        or not isinstance(args.description, str)
        or not isinstance(args.system_prompt, str)
    ):
        raise ValueError("title, description, and system-prompt must be strings")

    # 生产录制不能隐式注入默认 system prompt；空白文本在创建任何产物前直接拒绝。
    if not args.system_prompt.strip():
        raise ValueError("system-prompt cannot be empty")

    # overwrite 必须是明确布尔配置，数字 0/1 不能被当成 API 布尔值。
    if not isinstance(args.overwrite, bool):
        raise ValueError("overwrite must be a boolean")


def apply_live_task_control_command(
    command: RecorderControlCommand,
    *,
    writer: RecordingSessionWriter,
    async_writer: AsyncRecordingStepWriter,
    args: argparse.Namespace,
) -> bool:
    """在已提交 Step 边界应用任务命令。返回值只表示任务切换，不触发采图。"""

    # ------------------------------- 读取结构化命令参数 -------------------------------

    # data 是命令文件中除 command/generation 外的 JSON 字段副本。
    data = command.data

    # set_annotation_hotkey 只改变本进程后续 Raw Input 过滤键，不修改任务时间轴。
    if command == "set_annotation_hotkey":
        args.annotation_hotkey = normalize_recorder_annotation_hotkey(
            data.get("hotkey")
        )
        return False

    # ------------------------------- 校验任务切换参数 -------------------------------

    if command == "task_switch":
        # 空字符串表示新建未命名段，用户可在标注页补写任务指令。
        user_instruction = data.get("user_instruction", "")
        color = data.get("color", "")
        notes = data.get("notes", "")
        if not all(
            isinstance(value, str) for value in (user_instruction, color, notes)
        ):
            raise ValueError("task_switch text, color, and notes must be strings")

        # flush 让 Writer 的 step_count 精确等于本次切段边界。
        async_writer.flush()
        writer.switch_task(
            user_instruction,
            color=color,
            notes=notes,
        )
        return True

    # ------------------------------- 校验任务重命名参数 -------------------------------

    if command == "task_rename":
        # task_id 定位稳定区间；空 user_instruction 表示继续保留待补意图状态。
        task_id = data.get("task_id")
        user_instruction = data.get("user_instruction")
        if not isinstance(task_id, str) or not isinstance(user_instruction, str):
            raise ValueError("task_rename task_id and user_instruction must be strings")

        # 重命名不创建帧，但仍先等待已入队 Step，保证 session.updated_at 对应完整时间轴。
        async_writer.flush()
        writer.rename_task(task_id, user_instruction)
        return False

    # ------------------------------- 校验任务边界参数 -------------------------------

    if command == "task_move_boundary":
        # boundary_step 是用户拖动后吸附到的已提交 Step 下标。
        boundary_step = data.get("boundary_step")
        left_task_id = data.get("left_task_id")
        right_task_id = data.get("right_task_id")
        if isinstance(boundary_step, bool) or not isinstance(boundary_step, int):
            raise ValueError("task_move_boundary boundary_step must be an integer")
        if left_task_id is not None and not isinstance(left_task_id, str):
            raise ValueError("left_task_id must be a string or null")
        if right_task_id is not None and not isinstance(right_task_id, str):
            raise ValueError("right_task_id must be a string or null")

        # flush 防止用户拖到 UI 已预览、但 Writer 尚未提交的队列尾部。
        async_writer.flush()
        writer.move_task_boundary(
            boundary_step,
            left_task_id=left_task_id,
            right_task_id=right_task_id,
        )
        return False

    # ------------------------------- 校验常用意图参数 -------------------------------

    if command == "set_intent_presets":
        # values 必须是 JSON string array，不能把单个字符串拆成字符预设。
        values = data.get("values")
        if not isinstance(values, list) or any(
            not isinstance(value, str) for value in values
        ):
            raise ValueError("set_intent_presets values must be a string array")

        # 常用意图属于会话 annotation 元数据，不改变当前任务边界。
        async_writer.flush()
        writer.set_task_presets(values)
        return False

    # 调用方只应把 RECORDER_TASK_CONTROL_COMMANDS 交给此处理器。
    raise ValueError(f"unsupported live task control command: {command}")


def _wheel_time(command: RecorderControlCommand) -> float:
    """The GUI and the recorder share the same Windows performance counter."""
    received = command.boundary_timestamp_s
    if received is None:
        received = time.perf_counter()
    ns = command.data.get("boundary_perf_ns")
    if command in RECORDER_WHEEL_COMMANDS and type(ns) is int and 0 <= ns <= round(received * 1_000_000_000):
        return min(received, ns / 1_000_000_000)
    return received


def _wheel_release(baseline: GuiInputSnapshot, event: GuiInputSnapshot,
                   frozen_at: float) -> GuiInputSnapshot | None:
    """Keep genuine releases of previously held game inputs, never wheel controls."""
    keys, buttons = baseline.keys_down, baseline.mouse_buttons_down
    if event.capture_reason == "key_release":
        keys = tuple(key for key in keys if key in event.keys_down)
    elif event.capture_reason == "mouse_release":
        buttons = tuple(button for button in buttons if button in event.mouse_buttons_down)
    if keys == baseline.keys_down and buttons == baseline.mouse_buttons_down:
        return None
    return replace(event, timestamp_s=frozen_at, keys_down=keys, mouse_buttons_down=buttons,
                   cursor_x=baseline.cursor_x, cursor_y=baseline.cursor_y,
                   wheel_delta_x=0, wheel_delta_y=0)


def _sample_next_input_state(
    poller: WindowsRawInputStatePoller,
    *,
    baseline: GuiInputSnapshot,
    args: argparse.Namespace,
    frame_step: int,
    frame_timestamp_ms: int,
    task_control_handler: Callable[[RecorderControlCommand], bool] | None = None,
    control_boundary_handler: Callable[[float], GuiInputSnapshot] | None = None,
    idle_handler: Callable[[], GuiInputSnapshot] | None = None,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
    """等待下一有效键鼠事件，同时响应生命周期和实时任务命令。"""
    focus = getattr(args, "recording_focus", None)

    # ------------------------------- 等待输入事件或控制命令 -------------------------------
    while True:
        # 控制命令优先于下一输入边缘，pause/finish 与已经捕获的当前帧对齐。
        file_control = _consume_control_file_command(
            getattr(args, "control_file", None),
            allowed={"finish", "pause", "wheel_open", *RECORDER_TASK_CONTROL_COMMANDS},
            control_generation=getattr(args, "control_generation", None),
        )

        # The wheel opens its own frozen interval before taking focus.
        # Otherwise seal at the first foreground loss, not the time when
        # the recorder happens to wake up and consume the next input.
        if focus is not None and file_control != "wheel_open":
            loss = focus.loss()
            if loss is not None:
                reason, cutoff = loss
                cutoff = max(cutoff, baseline.timestamp_s)
                if file_control == "pause":
                    focus.manual = True
                begin = getattr(poller, "begin_target_pause", None)
                if begin is not None:
                    begin(cutoff)
                if control_boundary_handler is not None:
                    baseline = control_boundary_handler(cutoff)
                action = "finish" if focus.closed or file_control == "finish" else "pause"
                command = RecorderControlCommand(action, {"focus_reason": reason})
                if file_control in RECORDER_TASK_CONTROL_COMMANDS:
                    command.pending_task = file_control
                command.boundary_timestamp_s = cutoff
                return baseline, {"strategy": "focus_boundary"}, command

        # pause/finish 与已经提交的 baseline 配对，不生成额外输入帧。
        if file_control is not None:
            if not isinstance(file_control, RecorderControlCommand):
                file_control = RecorderControlCommand(str(file_control))
            file_control.boundary_timestamp_s = time.perf_counter()
            if focus is not None and file_control == "pause":
                focus.manual = True
                begin = getattr(poller, "begin_target_pause", None)
                if begin is not None:
                    begin(file_control.boundary_timestamp_s)
            if (control_boundary_handler is not None
                    and file_control in {"pause", "finish", "task_switch", "set_context_only"}):
                baseline = control_boundary_handler(file_control.boundary_timestamp_s)
            if file_control in RECORDER_TASK_CONTROL_COMMANDS:
                if task_control_handler is None:
                    raise RuntimeError(
                        "live task control command has no configured handler"
                    )

                # Task edits do not generate input or consume the next game event.
                task_control_handler(file_control)
                continue

            # 生命周期控制动作由主循环状态机处理。
            return (
                baseline,
                {
                    "strategy": f"control_{file_control}_after_frame",
                    "source_step": frame_step,
                    "timestamp_ms": frame_timestamp_ms,
                    "latency_ms": 0,
                    "changed": False,
                    "poll_interval_ms": int(args.input_poll_ms),
                },
                file_control,
            )

        event_ready = poller.wait_for_event(args.input_poll_ms / 1000.0)

        # 空闲时只收尾真实移动，不凭定时器创建事件或截图。
        if not event_ready:
            if idle_handler is not None:
                baseline = idle_handler()
            continue
        if focus is not None and focus.loss() is not None:
            # Leave the FIFO intact so the boundary drain still sees any
            # in-game edges that were queued before the loss.
            continue

        # snapshot 一次最多消费一个 Raw Input FIFO 事件，快速 down/up 会生成两个连续帧。
        snapshot = snapshot_without_ignored_key(
            poller.snapshot(),
            getattr(args, "annotation_hotkey", None),
        )
        if focus is not None:
            loss = focus.loss()
            if loss is not None and snapshot.timestamp_s >= loss[1]:
                continue

        # Raw Input 位移和键鼠按钮、滚轮一样触发事前选图。
        if _snapshot_requires_capture(baseline, snapshot):
            latency_ms = _snapshot_interval_ms(baseline, snapshot)
            return (
                snapshot,
                {
                    "strategy": "input_event",
                    "source_step": frame_step,
                    "timestamp_ms": frame_timestamp_ms + latency_ms,
                    "latency_ms": latency_ms,
                    "changed": True,
                    "poll_interval_ms": int(args.input_poll_ms),
                    **(
                        {"event_type": snapshot.capture_reason}
                        if snapshot.capture_reason is not None
                        else {}
                    ),
                },
                None,
            )


def _pause_until_resume_or_finish(
    writer: RecordingSessionWriter,
    poller: WindowsRawInputStatePoller,
    *,
    args: argparse.Namespace,
    task_control_handler: Callable[[RecorderControlCommand], bool] | None = None,
    pause_started_wall_time: datetime | None = None,
    pause_started_perf: float | None = None,
) -> tuple[GuiInputSnapshot, bool, int]:
    """暂停写入并等待 resume/finish，返回恢复保持态和暂停时长。"""

    focus = getattr(args, "recording_focus", None)
    # ------------------------------- 建立暂停事务 -------------------------------

    # writer.pause 接受命令到达时冻结的 wall/perf 起点；直接测试调用则使用 writer 当前时钟。
    writer.pause(
        started_wall_time=pause_started_wall_time,
        started_perf=pause_started_perf,
    )
    try:
        # 控制边界之前的FIFO已在运行循环提交；这里只丢弃暂停之后到达的输入。
        last_snapshot = snapshot_after_discarding_pending_events(
            poller,
            ignored_key=getattr(args, "annotation_hotkey", None),
        )

        # ------------------------------- 暂停状态循环 -------------------------------
        while True:
            # 使用与普通录制相同的短轮询周期，控制窗响应不会被截图 interval 限制。
            time.sleep(args.input_poll_ms / 1000.0)

            # 暂停期间不记录任何输入边缘；每轮批量清空队列，避免长暂停把有界 Raw Input 队列堆满。
            last_snapshot = snapshot_after_discarding_pending_events(
                poller,
                ignored_key=getattr(args, "annotation_hotkey", None),
            )

            # 暂停态继续处理任务标注；生命周期只接受 resume/finish。
            file_control = _consume_control_file_command(
                getattr(args, "control_file", None),
                allowed={"resume", "finish", *RECORDER_TASK_CONTROL_COMMANDS}
                        | ({"pause"} if focus else set()),
                control_generation=getattr(args, "control_generation", None),
            )

            # 任务命令只修改当前已提交 Step 边界，暂停期间不额外捕获图像。
            if file_control in RECORDER_TASK_CONTROL_COMMANDS:
                if task_control_handler is None:
                    raise RuntimeError(
                        "paused live task control command has no configured handler"
                    )

                task_control_handler(file_control)

                # 编辑浮层产生的键鼠边沿不属于目标应用，提交命令后再次建立干净保持态。
                last_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
                )
                continue

            if focus is not None:
                if file_control in ("pause", "resume"):
                    focus.manual = file_control == "pause"
                ready = focus.ready()
                if file_control == "finish" or focus.closed:
                    file_control = "finish"
                elif ready:
                    file_control = "resume"
                else:
                    continue
            # finish 在暂停区间封口并返回最后真实保持态。
            if file_control == "finish":
                # 丢弃暂停期间尚未消费的尾部边缘，同时保留用户此刻真实按住态供返回值审计。
                last_snapshot = snapshot_after_discarding_pending_events(
                    poller,
                    ignored_key=getattr(args, "annotation_hotkey", None),
                )
                pause = writer.resume()
                return (
                    last_snapshot,
                    True,
                    int(0 if pause is None else pause["duration_ms"]),
                )

            # resume 结束暂停区间，并把清空边缘后的保持态交给下一张边界帧。
            if file_control == "resume":
                # 恢复后的第一帧必须从新边界开始，暂停期间动作不能泄漏进后续 transition。
                reset = getattr(poller, "end_target_pause", None) if focus else None
                ignored_key = getattr(args, "annotation_hotkey", None)
                last_snapshot = (snapshot_without_ignored_key(reset(), ignored_key)
                                 if reset else snapshot_after_discarding_pending_events(
                                     poller, ignored_key=ignored_key))
                pause = writer.resume()
                return (
                    last_snapshot,
                    False,
                    int(0 if pause is None else pause["duration_ms"]),
                )
    except BaseException:
        # 恢复失败不能覆盖 poll/sleep/control 的原始异常，否则现场只剩次生持久化错误。
        try:
            writer.resume()
        except BaseException:
            pass
        raise


def snapshot_after_discarding_pending_events(
    poller: WindowsRawInputStatePoller,
    *,
    ignored_key: str | None = None,
) -> GuiInputSnapshot:
    """清空待处理输入边沿，并返回当前真实键鼠保持态。"""

    # ------------------------------- 清空生产事件队列 -------------------------------

    # 生产 poller 原子丢弃所有旧边缘，并返回此刻真实保持态。
    snapshot = poller.discard_pending_events()

    # 标注热键属于录制控制协议，不应作为目标应用动作进入训练数据。
    return snapshot_without_ignored_key(snapshot, ignored_key)


def snapshot_without_ignored_key(
    snapshot: GuiInputSnapshot,
    ignored_key: str | None,
) -> GuiInputSnapshot:
    """从画面和事件的键盘状态中移除圆盘与快捷分段键。"""

    # ------------------------------- 解析 Canonical 键名 -------------------------------

    # None 表示调用方没有启用实时标注快捷键，原快照可直接复用。
    if ignored_key is None:
        return snapshot

    # F8 等界面名称在录制协议中对应 KEY_F8 canonical key。
    canonical_key = f"KEY_{normalize_recorder_annotation_hotkey(ignored_key)}"

    # 快照不含控制键时保持对象身份，避免普通输入路径额外分配 dataclass。
    if canonical_key not in snapshot.keys_down and f"KEY_{NEW_TASK_HOTKEY}" not in snapshot.keys_down:
        return snapshot

    # ------------------------------- 构造过滤后快照 -------------------------------

    # 只替换 keys_down；时间、鼠标、滚轮和真实事件来源保持原样。
    return GuiInputSnapshot(
        # timestamp_s 继续使用 Raw Input 边缘发生时的单调时间。
        timestamp_s=snapshot.timestamp_s,
        # cursor_x/cursor_y 保持事件发生时的物理桌面坐标。
        cursor_x=snapshot.cursor_x,
        cursor_y=snapshot.cursor_y,
        # keys_down 移除仅用于客户端控制的功能键。
        keys_down=tuple(key for key in snapshot.keys_down if key not in (canonical_key, f"KEY_{NEW_TASK_HOTKEY}")),
        # 鼠标按钮保持态不受键盘过滤影响。
        mouse_buttons_down=snapshot.mouse_buttons_down,
        # 滚轮增量仍归属同一个 Raw Input 事件。
        wheel_delta_x=snapshot.wheel_delta_x,
        wheel_delta_y=snapshot.wheel_delta_y,
        # capture_reason 保留原值；过滤后无实际变化时上层会跳过截图。
        capture_reason=snapshot.capture_reason,
        timestamp_source=snapshot.timestamp_source,
    )


def _snapshots_differ(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
    return (first.cursor_x != second.cursor_x or first.cursor_y != second.cursor_y
            or _snapshot_has_non_cursor_input_change(first, second))


def _snapshot_has_non_cursor_input_change(
    first: GuiInputSnapshot, second: GuiInputSnapshot
) -> bool:
    """判断键盘、鼠标按钮或滚轮是否变化，故意忽略普通光标移动。"""

    # ------------------------------- 比较非光标输入 -------------------------------

    # 位移由调用者单独处理；这里仅判断键鼠保持状态和滚轮。
    return (
        # 键盘保持态集合变化。
        set(first.keys_down) != set(second.keys_down)
        # 鼠标按钮保持态集合变化。
        or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
        # baseline 中已经消费过的 wheel_delta 不参与比较；只有新 snapshot 的非零增量是新输入。
        or int(getattr(second, "wheel_delta_x", 0)) != 0
        # 垂直滚轮新区间量。
        or int(getattr(second, "wheel_delta_y", 0)) != 0
    )


def _snapshot_requires_capture(
    first: GuiInputSnapshot,
    second: GuiInputSnapshot,
) -> bool:
    """Raw motion can arrive faster than desktop cursor coordinates change."""
    return _snapshots_differ(first, second) or second.capture_reason in ("mouse_move", "mouse_drag")


def _snapshot_interval_ms(
    first: GuiInputSnapshot,
    second: GuiInputSnapshot,
) -> int:
    """返回两个单调输入事件之间的非负毫秒间隔。"""

    # ------------------------------- 转换单调时间差 -------------------------------

    # 浮点秒差四舍五入为毫秒，并收紧到非负值。
    return max(
        0,
        int(round((float(second.timestamp_s) - float(first.timestamp_s)) * 1000.0)),
    )


def _default_input_poller(
    *,
    controller_process_id: int | None = None,
    target_hwnd: int | None = None,
) -> WindowsRawInputStatePoller:
    """构造生产路径唯一允许的 Windows Raw Input 后端。"""

    # ------------------------------- 唯一生产输入后端 -------------------------------

    if sys.platform == "win32":
        # 生产录制固定使用 Raw Input；静默退回轮询会丢失滚轮和短促按键边缘。
        return WindowsRawInputStatePoller(
            **({"target_hwnd": target_hwnd} if target_hwnd is not None else {}),
            excluded_foreground_process_ids=(
                () if controller_process_id is None else (int(controller_process_id),)
            )
        )

    # 屏幕录制生产入口固定依赖 Windows Raw Input。
    raise OSError("production GUI input recording requires Windows Raw Input")


def next_recording_timestamp_ms(
    candidate_timestamp_ms: int, *, previous_timestamp_ms: int | None
) -> int:
    """把单调时钟候选值转换为 steps.jsonl 使用的严格递增毫秒时间戳。"""

    # ------------------------------- 规范化候选值 -------------------------------

    # 候选值来自非负 session offset 和 perf_counter 差值，防御性拒绝调用方传入负数。
    candidate = int(candidate_timestamp_ms)

    # 负时间无法进入 session 全局时间轴。
    if candidate < 0:
        raise ValueError("candidate_timestamp_ms cannot be negative")

    # ------------------------------- 处理首帧 -------------------------------

    # 首帧没有前驱，直接保留候选值。
    if previous_timestamp_ms is None:
        return candidate

    # ------------------------------- 保证严格递增 -------------------------------

    # perf_counter 转毫秒时可能发生相同 round 结果；最小推进 1ms，避免产生零时长 transition。
    return max(candidate, int(previous_timestamp_ms) + 1)


def _recording_metrics_payload(
    summary: RecordingTimelineSummary,
    metrics: RecordingLoopMetrics,
) -> dict[str, object]:
    """把 Writer 时间轴摘要和主循环性能聚合值合并为 JSON 字段。"""

    # ------------------------------- 构造录制指标 Payload -------------------------------

    # dt 和逐帧性能都来自常量内存聚合值。
    return {
        # dt_min_ms 是相邻已提交步骤中的最小时间间隔。
        "dt_min_ms": summary.dt_min_ms,
        # dt_max_ms 是相邻已提交步骤中的最大时间间隔。
        "dt_max_ms": summary.dt_max_ms,
        # 没有相邻步骤时平均间隔没有定义。
        "dt_avg_ms": None
        if summary.dt_count == 0
        else round(summary.dt_sum_ms / summary.dt_count, 3),
        # 没有采样帧时截图最大耗时没有定义。
        "frame_capture_max_ms": None
        if metrics.observation_count == 0
        else metrics.frame_capture_max_ms,
        # 入队最大延迟同样只在至少观察一帧后有定义。
        "writer_queue_delay_max_ms": (
            None
            if metrics.observation_count == 0
            else metrics.writer_queue_delay_max_ms
        ),
        # 控制事件按实际生效顺序保留。
        "control_events": metrics.control_events,
        "missing_primary_event_count": metrics.missing_primary_event_count,
        "capture_watermark_timeout_count": (
            metrics.capture_watermark_timeout_count
        ),
    }


def clear_control_file(
    path: Path | None,
    *,
    preserve_generation: str | None = None,
) -> None:
    """清理旧控制命令产物，并可保留当前 generation 已排队命令。"""

    # ------------------------------- 处理未启用控制协议 -------------------------------

    # path=None 表示本次没有使用控制文件协议，
    # 因此没有任何控制命令文件需要清理。
    if path is None:
        return

    # ------------------------------- 构造当前代次标记 -------------------------------

    # generation 用来区分不同录制会话。
    #
    # 例如当前 generation="abc123"，
    # 某些控制命令文件名可能包含：
    #
    #   .abc123.
    #
    # 当前录制进程正式初始化前，GUI 控制窗可能已经写入本轮命令，
    # 所以这些文件不能被误认为上一轮残留而删除。
    generation_marker = (
        None if preserve_generation is None else f".{str(preserve_generation)}."
    )

    # ------------------------------- 枚举所有控制命令产物 -------------------------------

    # _control_command_artifact_paths(path)
    # 返回与该控制文件相关的所有可能产物，例如：
    #
    # - 旧版单文件控制命令
    # - 当前队列中的命令文件
    # - 写入过程中的临时文件
    # - 消费命令时产生的中间文件
    #
    # 这些文件如果来自上一轮录制，就可能导致新进程误执行旧命令。
    for candidate in _control_command_artifact_paths(path):
        # ------------------------------- 保留当前 generation -------------------------------

        # 如果文件名中包含当前 generation 标记，
        # 说明它属于本轮录制，不能删除。
        if generation_marker is not None and generation_marker in candidate.name:
            continue

        # ------------------------------- 删除旧控制文件 -------------------------------

        try:
            # unlink() 删除文件。
            #
            # missing_ok=True：
            # 如果文件已经被其它线程/进程删除，不抛 FileNotFoundError。
            candidate.unlink(missing_ok=True)

        except OSError:
            # 删除失败通常可能因为：
            # - 杀毒软件临时占用
            # - 另一个进程短暂持有文件
            # - Windows 文件系统瞬时锁定
            #
            # 控制命令文件只是通知机制，不是正式录制数据，
            # 所以单个文件删除失败不应该阻止录制启动。
            continue


def _consume_control_file_command(
    path: Path | None,
    *,
    allowed: set[str],
    control_generation: str | None = None,
) -> RecorderControlCommand | None:
    """原子认领并解析队首控制命令，只返回当前状态允许的动作。"""

    # ------------------------------- 处理未启用控制协议 -------------------------------

    # path=None 表示本次录制没有启用客户端控制协议。
    if path is None:
        return None

    # ------------------------------- 选择并原子认领队首命令 -------------------------------

    # 旧版固定 path 仍可供人工紧急控制；生产 GUI 使用按文件名时间戳排序的独立命令队列。
    candidates: list[Path] = []

    # 旧版固定控制文件存在时优先消费。
    if path.is_file():
        candidates.append(path)

    # 新协议按文件名中的有序时间戳消费独立 command 文件。
    candidates.extend(
        sorted(
            path.parent.glob(f"{path.name}.*.command"),
            key=lambda candidate: candidate.name,
        )
    )

    # 多个轮询方理论上只存在一个；仍通过 replace 竞争保证同一命令只被消费一次。
    claim_path: Path | None = None

    # 从队首开始尝试原子认领。
    for candidate in candidates:
        # 每个公开命令对应当前进程和线程唯一的 consuming 路径。
        candidate_claim_path = _control_claim_path(candidate)

        try:
            # 同目录 replace 是认领操作，成功后其它消费者看不到公开文件。
            candidate.replace(candidate_claim_path)
        except FileNotFoundError:
            # 文件已被其它消费者认领时继续尝试下一条。
            continue

        # 保存成功认领的私有路径。
        claim_path = candidate_claim_path

        # 每轮最多消费一条命令。
        break

    # 当前没有可认领命令。
    if claim_path is None:
        # 当前没有待消费命令。
        return None

    # ------------------------------- 读取并删除已认领命令 -------------------------------

    try:
        # 去除首尾空白后解析命令正文。
        raw = claim_path.read_text(encoding="utf-8").strip()
    except OSError:
        # 无法读取已经认领的命令时丢弃该损坏消息，下一条新命令仍保留在公开 path。
        return None
    finally:
        try:
            # replace 后命令已从公开队列移除；Windows 瞬时删除失败只会留下不可重复消费的 .consuming 文件。
            claim_path.unlink(missing_ok=True)
        except OSError:
            # 私有 consuming 残留会在下次录制启动时清理。
            pass

    # ------------------------------- 解析命令正文 -------------------------------

    # 空文件不表示任何动作。
    if not raw:
        return None

    # GUI 写入 JSON object；纯文本兼容仅用于人工紧急控制。
    try:
        # JSON 解析结果可能是 object、array 或标量。
        payload = json.loads(raw)

        # JSON 控制协议必须是 object；数组/标量按损坏命令丢弃，不能让录制循环崩溃。
        command = payload.get("command", "") if isinstance(payload, dict) else ""
    except json.JSONDecodeError:
        # 非 JSON 文本按旧人工命令格式处理。
        payload = None
        command = raw

    # ------------------------------- 校验控制代次 -------------------------------

    # 启用 generation 后只接收本轮桌面客户端写入的 JSON 命令，旧进程和纯文本命令一律丢弃。
    if control_generation is not None:
        # 非 object payload 没有 generation，按 None 处理。
        payload_generation = (
            payload.get("generation") if isinstance(payload, dict) else None
        )

        # 代次不匹配时丢弃已经认领的旧命令。
        if str(payload_generation) != str(control_generation):
            return None

    # ------------------------------- 校验当前状态允许动作 -------------------------------

    # 命令名统一转小写并限制在当前状态允许的集合内。
    command = str(command).strip().lower()

    # 例如运行态只允许 pause/finish，暂停态只允许 resume/finish。
    if command not in allowed:
        return None

    # ------------------------------- 提取结构化业务参数 -------------------------------

    # 纯文本紧急命令没有业务参数；JSON object 则保留除协议保留键之外的字段。
    command_data = (
        {
            str(key): value
            for key, value in payload.items()
            if key not in {"command", "generation"}
        }
        if isinstance(payload, dict)
        else {}
    )

    # 返回兼容 str 比较的结构化命令，既有 pause/resume 调用不需要额外拆包。
    return RecorderControlCommand(command, command_data)


def _control_claim_path(path: Path) -> Path:
    """为公开命令生成当前进程和线程唯一的原子认领路径。"""

    # ------------------------------- 构造私有认领路径 -------------------------------

    # claim 与公开控制文件位于同一目录，Path.replace 才能提供同文件系统原子认领。
    # pid/thread 后缀让两个意外并发消费者竞争同一 source，而不是互相覆盖同一个 claim 文件。
    return path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.consuming"
    )


def _control_command_artifact_paths(path: Path) -> tuple[Path, ...]:
    """枚举一个控制基名可能遗留的旧版、队列、临时和消费中文件。"""

    # ------------------------------- 收集固定控制文件 -------------------------------

    # artifacts 覆盖旧固定文件以及当前队列协议可能产生的全部同名前缀文件。
    artifacts = {path, path.with_suffix(path.suffix + ".consuming")}

    # ------------------------------- 收集队列协议文件 -------------------------------

    # 已发布命令文件。
    artifacts.update(path.parent.glob(f"{path.name}.*.command"))

    # 原子发布前可能遗留的临时文件。
    artifacts.update(path.parent.glob(f"{path.name}.*.command.tmp"))

    # 任意进程或线程可能遗留的私有认领文件。
    artifacts.update(path.parent.glob(f"{path.name}*.consuming"))

    # 返回去重后的不可变路径集合；清理顺序不影响协议正确性。
    return tuple(artifacts)


# 直接执行录制模块时把 main 返回值转换为进程退出状态。
if __name__ == "__main__":
    raise SystemExit(main())
