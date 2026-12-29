"""生产录制进程的强类型启动配置与命令构造。"""

from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Literal, Mapping, cast

from guipilot.config_defaults import DEFAULT_CONTINUOUS_CAPTURE_FPS
from guipilot.pointer import POINTER_SCALE
from guipilot.window_policy import (
    DEFAULT_MOUSE_MOVE_INTERVAL_MS, DEFAULT_PREDICTION_WINDOW_MS,
    validate_mouse_move_interval, validate_prediction_window,
)

from .constants import (
    DEFAULT_RECORDER_ANNOTATION_HOTKEY,
    RECORDER_ANNOTATION_HOTKEYS,
    RECORDING_CONTROL_POLL_INTERVAL_MS,
    RECORD_SESSION_MODULE,
)


# 录制页输出模式使用完整枚举值贯穿 UI 与启动配置，避免把“未携带覆盖 Flag”误当成用户选择。
RecorderOutputMode = Literal["continue", "overwrite"]
RECORDER_OUTPUT_MODE_CONTINUE: RecorderOutputMode = "continue"
RECORDER_OUTPUT_MODE_OVERWRITE: RecorderOutputMode = "overwrite"
RECORDER_OUTPUT_MODES = frozenset(
    {
        RECORDER_OUTPUT_MODE_CONTINUE,
        RECORDER_OUTPUT_MODE_OVERWRITE,
    }
)

# First production defaults are intentionally recorded as requiring hardware
# calibration; CLI and desktop launch paths share these exact values.
DEFAULT_CAPTURE_CALLBACK_LATENESS_MS = 100
DEFAULT_CAPTURE_RING_SECONDS = 2.0
DEFAULT_CAPTURE_MAX_BUFFER_MIB = 512


class RecordingPrefill(argparse.Action):
    """An explicit option (even 120 FPS) takes precedence over the saved value."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.recording_prefills = (*getattr(namespace, "recording_prefills", ()), self.dest)


def saved_capture_options(session: Mapping[str, Any]) -> dict[str, int | float]:
    """Convert the last validated capture profile to the recorder's launch units."""
    capture = session["recorder"]["continuous_capture"]
    mib = 1024 * 1024
    size = capture.get("max_buffer_bytes", DEFAULT_CAPTURE_MAX_BUFFER_MIB * mib)
    return {
        "prediction_window_ms": capture.get("prediction_window_ms", DEFAULT_PREDICTION_WINDOW_MS),
        "mouse_move_interval_ms": capture.get("mouse_move_interval_ms", DEFAULT_MOUSE_MOVE_INTERVAL_MS),
        "continuous_capture_fps": capture.get("frames_per_second", DEFAULT_CONTINUOUS_CAPTURE_FPS),
        "capture_max_buffer_mib": (size + mib - 1) // mib,
        "capture_ring_seconds": capture.get("ring_seconds", DEFAULT_CAPTURE_RING_SECONDS),
        "capture_callback_lateness_ms": capture.get("callback_lateness_ms", DEFAULT_CAPTURE_CALLBACK_LATENESS_MS),
    }


@dataclass(frozen=True, slots=True)
class RecorderLaunchConfig:
    """统一桌面客户端传给生产录制进程的配置。"""

    # output_dir 是 session.json、steps.jsonl 和 frames/ 的输出目录。
    output_dir: Path

    # system_prompt 是整个会话唯一的系统级模型定位；续录时使用当前值覆盖旧值。
    system_prompt: str

    # annotation_hotkey 是录制期间呼出实时任务标注圆盘的全局功能键。
    annotation_hotkey: str = DEFAULT_RECORDER_ANNOTATION_HOTKEY

    # controller_process_id 是需要从训练输入中排除的桌面工作台进程 PID。
    controller_process_id: int | None = None

    # png_compression_level 默认 0，优先保证实时落盘吞吐。
    png_compression_level: int = 0

    # control_file 是统一客户端向录制进程发送 pause/resume/finish 的原子 JSON 文件。
    control_file: Path | None = None

    # control_generation 隔离不同录制进程的命令队列，防止启动清理误删本轮刚写入的命令。
    control_generation: str = field(default_factory=lambda: uuid.uuid4().hex)

    # output_mode 明确区分续录与覆盖；生产启动路径不再用缺省布尔值猜测用户选择。
    output_mode: RecorderOutputMode = RECORDER_OUTPUT_MODE_CONTINUE

    continuous_capture_fps: float = DEFAULT_CONTINUOUS_CAPTURE_FPS
    capture_callback_lateness_ms: int = DEFAULT_CAPTURE_CALLBACK_LATENESS_MS
    capture_ring_seconds: float = DEFAULT_CAPTURE_RING_SECONDS
    capture_max_buffer_mib: int = DEFAULT_CAPTURE_MAX_BUFFER_MIB
    prediction_window_ms: int = DEFAULT_PREDICTION_WINDOW_MS
    mouse_move_interval_ms: int = DEFAULT_MOUSE_MOVE_INTERVAL_MS


def build_record_session_argv(
    config: RecorderLaunchConfig,
    capture_region: Mapping[str, int],
    *,
    python_executable: str = sys.executable,
    initial_task: str | None = None,
    continue_history: bool = False,
) -> list[str]:
    """构造统一客户端启动生产录制模块的命令。"""

    # ------------------------------- 校验启动输入 -------------------------------

    # 输出目录和录制协议参数在构造命令前统一校验。
    validate_recorder_launch_config(config)

    # capture_region 必须完整且高宽为正，避免启动后才在子进程失败。
    validate_capture_region(capture_region)

    # ------------------------------- 固定生产录制参数 -------------------------------

    # argv 使用当前 Python 解释器执行生产录制模块，避免依赖工作目录中的脚本文件。
    argv = [
        # Python 可执行文件。
        python_executable,
        # -m 让解释器按安装包模块启动。
        "-m",
        # 生产录制模块路径。
        RECORD_SESSION_MODULE,
        # 输出目录参数名。
        "--output-dir",
        # 输出目录参数值。
        str(config.output_dir),
        # system prompt 参数名。
        "--system-prompt",
        # 同一会话只保存这一份系统级提示词。
        config.system_prompt.strip(),
        # annotation-hotkey 参数名。
        "--annotation-hotkey",
        # 子进程用该键过滤标注操作产生的 Raw Input 边缘。
        config.annotation_hotkey,
        # 控制命令等待周期属于录制进程内部协议，不由 GUI 表单配置。
        "--input-poll-ms",
        # 固定短周期保证暂停和结束命令在无键鼠事件时仍能及时唤醒。
        str(RECORDING_CONTROL_POLL_INTERVAL_MS),
        # PNG 压缩级别参数名。
        "--png-compression-level",
        # PNG 压缩级别参数值。
        str(config.png_compression_level),
        "--continuous-capture-fps",
        str(config.continuous_capture_fps),
        "--prediction-window-ms",
        str(config.prediction_window_ms),
        "--mouse-move-interval-ms",
        str(config.mouse_move_interval_ms),
        "--capture-callback-lateness-ms",
        str(config.capture_callback_lateness_ms),
        "--capture-ring-seconds",
        str(config.capture_ring_seconds),
        "--capture-max-buffer-mib",
        str(config.capture_max_buffer_mib),
        # 捕获区域左坐标参数名。
        "--viewport-left",
        # 捕获区域左坐标参数值。
        str(capture_region["left"]),
        # 捕获区域上坐标参数名。
        "--viewport-top",
        # 捕获区域上坐标参数值。
        str(capture_region["top"]),
        # 捕获区域宽度参数名。
        "--viewport-width",
        # 捕获区域宽度参数值。
        str(capture_region["width"]),
        # 捕获区域高度参数名。
        "--viewport-height",
        # 捕获区域高度参数值。
        str(capture_region["height"]),
        # 训练坐标参考宽度参数名。
        "--coordinate-reference-width",
        # 录制鼠标坐标统一映射到 1000 宽参考系。
        str(POINTER_SCALE),
        # 训练坐标参考高度参数名。
        "--coordinate-reference-height",
        # 录制鼠标坐标统一映射到 1000 高参考系。
        str(POINTER_SCALE),
    ]

    # ------------------------------- 可选录制参数 -------------------------------

    # 空串也是明确选择。用等号传参，避免以短横线开头的任务被当成选项。
    if initial_task is not None:
        argv.append("--initial-task=" + initial_task.strip())
    if continue_history and config.output_mode == RECORDER_OUTPUT_MODE_CONTINUE:
        argv.append("--continue-history")

    # GUI 启动时传入父进程 PID；独立 CLI 录制保持 None，不执行前台进程过滤。
    if config.controller_process_id is not None:
        argv.extend(
            ["--controller-process-id", str(config.controller_process_id)]
        )

    # control_file=None 表示调用方不需要外部暂停、继续和结束控制。
    if config.control_file is not None:
        # 控制文件基名用于定位本轮原子命令队列。
        argv.extend(["--control-file", str(config.control_file)])

        # generation 隔离不同录制进程产生的命令。
        argv.extend(["--control-generation", config.control_generation])

    # 只有精确选择 overwrite 才向生产录制器发布破坏性覆盖 Flag。
    if config.output_mode == RECORDER_OUTPUT_MODE_OVERWRITE:
        argv.append("--overwrite")

    # 返回可直接传给 subprocess.Popen 的参数序列。
    return argv


def validate_capture_region(capture_region: Mapping[str, int]) -> None:
    """校验捕获区域使用完整的物理像素矩形。"""

    # ------------------------------- 校验映射结构 -------------------------------

    # 调用方必须传入 JSON object 风格的映射，不能用 list/tuple 猜测字段位置。
    if not isinstance(capture_region, Mapping):
        raise ValueError("capture region must be an object")

    # ------------------------------- 校验必需字段 -------------------------------

    # 生产命令要求 left/top/width/height 四个字段同时存在。
    for key in ("left", "top", "width", "height"):
        # 缺少任一字段都无法重建唯一矩形。
        if key not in capture_region:
            raise ValueError(f"capture region missing {key}")

    # ------------------------------- 校验字段类型与范围 -------------------------------

    # 坐标和尺寸必须是真实整数；bool、float 和数字字符串不能静默进入子进程命令。
    if any(
        isinstance(capture_region[key], bool)
        or not isinstance(capture_region[key], Integral)
        for key in ("left", "top", "width", "height")
    ):
        raise ValueError("capture region coordinates and dimensions must be integers")

    # left/top 可以为负以支持多显示器，只有宽高必须为正。
    if capture_region["width"] <= 0 or capture_region["height"] <= 0:
        raise ValueError("capture region width/height must be positive")


def validate_recorder_launch_config(config: RecorderLaunchConfig) -> None:
    """校验桌面客户端可在启动子进程前确定的录制配置。"""

    # ------------------------------- 校验输出目录 -------------------------------

    # Path('.') 可能来自空输入，必须在 Path 转换前由构造函数阻止；这里继续拒绝空字符串表示。
    if not str(config.output_dir).strip():
        raise ValueError("output directory cannot be empty")
    validate_prediction_window(config.prediction_window_ms)
    validate_mouse_move_interval(config.mouse_move_interval_ms)

    # ------------------------------- 校验图像压缩级别 -------------------------------

    # Pillow PNG 压缩等级只接受闭区间 [0, 9]。
    if isinstance(config.png_compression_level, bool) or not isinstance(
        config.png_compression_level, Integral
    ):
        raise ValueError("png-compression-level must be an integer")

    # 超出 Pillow 支持范围时立即报告配置错误。
    if not 0 <= config.png_compression_level <= 9:
        raise ValueError("png-compression-level must be in [0, 9]")

    if (
        isinstance(config.capture_max_buffer_mib, bool)
        or not isinstance(config.capture_max_buffer_mib, Integral)
        or config.capture_max_buffer_mib <= 0
    ):
        raise ValueError("capture_max_buffer_mib must be a positive integer")
    from guipilot.capture.continuous import ContinuousCaptureConfig

    ContinuousCaptureConfig(
        frames_per_second=config.continuous_capture_fps,
        callback_lateness_ms=config.capture_callback_lateness_ms,
        ring_seconds=config.capture_ring_seconds,
        max_buffer_bytes=int(config.capture_max_buffer_mib) * 1024 * 1024,
    ).validate()

    # ------------------------------- 校验系统提示词与覆盖开关 -------------------------------

    # system_prompt 会写入会话级元数据，必须由录制页显式提供非空字符串。
    if not isinstance(config.system_prompt, str) or not config.system_prompt.strip():
        raise ValueError("system prompt cannot be empty")

    # annotation_hotkey 只允许稳定的 F1-F12，避免 Win32 注册与 Raw Input 名称产生歧义。
    normalize_recorder_annotation_hotkey(config.annotation_hotkey)

    # controller_process_id 若存在必须是当前系统中的正整数 PID。
    if config.controller_process_id is not None and (
        isinstance(config.controller_process_id, bool)
        or not isinstance(config.controller_process_id, Integral)
        or config.controller_process_id <= 0
    ):
        raise ValueError("controller process id must be a positive integer")

    # output_mode 必须是两个生产模式之一，不能用 bool 或任意字符串猜测写入策略。
    normalize_recorder_output_mode(config.output_mode)

    # ------------------------------- 校验控制代次 -------------------------------

    # 只有实际启用控制文件时 generation 才进入命令文件名，此时必须满足安全文件名协议。
    if config.control_file is not None:
        # generation 必须先是字符串，再做字符级约束。
        if not isinstance(config.control_generation, str):
            raise ValueError("control generation must be a string")

        # strip 结果用于同时检测空白和首尾空格。
        generation = config.control_generation.strip()

        # 文件名只接受稳定的 ASCII 字母、数字、连字符和下划线。
        if (
            generation != config.control_generation
            or not generation
            or any(
                not (character.isascii() and (character.isalnum() or character in "-_"))
                for character in generation
            )
        ):
            raise ValueError(
                "control generation may contain only ASCII letters, digits, '-' and '_'"
            )


def build_launch_config_from_values(values: Mapping[str, Any]) -> RecorderLaunchConfig:
    """把录制页字符串状态转换为生产录制进程的强类型配置。"""

    removed = {"long_interval_threshold_ms", "late_observation_margin_ms"}.intersection(values)
    if removed:
        raise ValueError("旧的长间隔补帧参数已删除：" + ", ".join(sorted(removed)))
    if "event_main_frame_window_ms" in values:
        raise ValueError("截图目标窗口已删除，录制器会选择最近的有效操作前画面")

    # ------------------------------- 解析输出目录 -------------------------------

    # 空字符串经 Path 转换会变成当前目录，必须在转换前明确拒绝。
    raw_output_dir = str(values.get("output_dir", "")).strip()

    # 空目录不能进入 Path 构造。
    if not raw_output_dir:
        raise ValueError("output directory cannot be empty")

    # ------------------------------- 解析系统提示词 -------------------------------

    # Tk 正常只会提供 str；其他调用方不能把 None 或复杂对象隐式字符串化后写入会话。
    raw_system_prompt = values.get("system_prompt", "")

    if not isinstance(raw_system_prompt, str):
        raise ValueError("system prompt must be a string")

    # 只去除首尾空白，保留系统提示词内部的段落和换行。
    normalized_system_prompt = raw_system_prompt.strip()

    if not normalized_system_prompt:
        raise ValueError("system prompt cannot be empty")

    # ------------------------------- 解析标注快捷键 -------------------------------

    # 缺省值与录制控制层首次启动值一致；显式输入必须是 F1-F12。
    annotation_hotkey = normalize_recorder_annotation_hotkey(
        values.get("annotation_hotkey", DEFAULT_RECORDER_ANNOTATION_HOTKEY)
    )

    # ------------------------------- 解析控制 UI 进程 -------------------------------

    # GUI 生产路径传入自身 PID；脚本独立启动时保持 None。
    controller_process_id = values.get("controller_process_id")
    if controller_process_id is not None and (
        isinstance(controller_process_id, bool)
        or not isinstance(controller_process_id, Integral)
        or controller_process_id <= 0
    ):
        raise ValueError("controller process id must be a positive integer")

    # ------------------------------- 解析输出模式 -------------------------------

    # output_mode 直接保留录制页互斥选择，不再先压缩成 bool 再由 Flag 缺省值反推。
    output_mode = normalize_recorder_output_mode(
        values.get("output_mode", RECORDER_OUTPUT_MODE_CONTINUE)
    )

    def parse_float_field(name: str, default: float) -> float:
        raw_value = values.get(name, default)
        if isinstance(raw_value, bool):
            raise ValueError(f"{name} must be a positive number")
        try:
            parsed = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a positive number") from exc
        if parsed <= 0:
            raise ValueError(f"{name} must be a positive number")
        return parsed

    def parse_int_field(name: str, default: int, *, allow_zero: bool = False) -> int:
        raw_value = values.get(name, default)
        if isinstance(raw_value, bool):
            raise ValueError(f"{name} must be an integer")
        if isinstance(raw_value, str):
            stripped = raw_value.strip()
            if not stripped or not stripped.lstrip("-").isdigit():
                raise ValueError(f"{name} must be an integer")
            parsed = int(stripped)
        elif isinstance(raw_value, Integral):
            parsed = int(raw_value)
        else:
            raise ValueError(f"{name} must be an integer")
        minimum = 0 if allow_zero else 1
        if parsed < minimum:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} must be {qualifier}")
        return parsed

    prediction_window_ms = parse_int_field("prediction_window_ms", DEFAULT_PREDICTION_WINDOW_MS)
    try:
        mouse_move_interval_ms = parse_int_field(
            "mouse_move_interval_ms", DEFAULT_MOUSE_MOVE_INTERVAL_MS, allow_zero=True
        )
    except ValueError as exc:
        raise ValueError("鼠标移动间隔必须是非负整数（毫秒），0 表示不限制") from exc
    continuous_capture_fps = parse_float_field(
        "continuous_capture_fps", DEFAULT_CONTINUOUS_CAPTURE_FPS
    )
    capture_max_buffer_mib = parse_int_field(
        "capture_max_buffer_mib", DEFAULT_CAPTURE_MAX_BUFFER_MIB
    )

    # ------------------------------- 构造强类型配置 -------------------------------

    # config 是 UI 字符串到强类型生产配置的唯一转换点。
    config = RecorderLaunchConfig(
        # 输出目录已经去除首尾空白。
        output_dir=Path(raw_output_dir),
        # 系统提示词是会话级唯一值；续录时该值覆盖目录中的旧值。
        system_prompt=normalized_system_prompt,
        # 标注快捷键已经规范成大写 F 键名称。
        annotation_hotkey=annotation_hotkey,
        # 控制 UI 前台时，其键鼠操作不能写入目标应用训练轨迹。
        controller_process_id=(
            None
            if controller_process_id is None
            else int(controller_process_id)
        ),
        # 没有控制文件时保持 None，否则转换为 Path。
        control_file=None
        if not values.get("control_file")
        else Path(str(values["control_file"])),
        # 使用前面验证过的唯一输出模式。
        output_mode=output_mode,
        continuous_capture_fps=continuous_capture_fps,
        prediction_window_ms=prediction_window_ms,
        mouse_move_interval_ms=mouse_move_interval_ms,
        capture_callback_lateness_ms=values.get(
            "capture_callback_lateness_ms", DEFAULT_CAPTURE_CALLBACK_LATENESS_MS
        ),
        capture_ring_seconds=values.get(
            "capture_ring_seconds", DEFAULT_CAPTURE_RING_SECONDS
        ),
        capture_max_buffer_mib=capture_max_buffer_mib,
    )

    # ------------------------------- 提交配置 -------------------------------

    # 在 Tk 主线程同步报告错误，不能等隐藏窗口后再由 record_session 子进程失败。
    validate_recorder_launch_config(config)

    # 返回已经通过字段与跨字段校验的生产配置。
    return config


def normalize_recorder_output_mode(value: object) -> RecorderOutputMode:
    """校验并返回录制页唯一的目录写入模式。"""

    # ------------------------------- 校验原始类型 -------------------------------

    # 只接受字符串枚举；bool、None 和其它对象不能静默退化成 continue。
    if not isinstance(value, str):
        raise ValueError("output mode must be continue or overwrite")

    # ------------------------------- 校验精确枚举 -------------------------------

    # UI 内部状态不做大小写或空白容错，任何异常值都表示状态源已经损坏。
    if value not in RECORDER_OUTPUT_MODES:
        raise ValueError("output mode must be continue or overwrite")

    # Literal cast 由上面的集合成员检查保证。
    return cast(RecorderOutputMode, value)


def normalize_recorder_annotation_hotkey(value: object) -> str:
    """把实时标注快捷键规范为受支持的大写功能键名称。"""

    # ------------------------------- 校验文本类型 -------------------------------

    # Tk StringVar 和 CLI 都应提供字符串；复杂对象不能通过 str(...) 猜测快捷键。
    if not isinstance(value, str):
        raise ValueError("annotation hotkey must be a string")

    # ------------------------------- 规范并限制功能键 -------------------------------

    # 功能键名称不区分用户输入大小写，但持久化和 Win32 注册统一使用大写。
    hotkey = value.strip().upper()

    # 当前实现只注册不带修饰键的 F1-F12，避免覆盖普通文本输入。
    if hotkey not in RECORDER_ANNOTATION_HOTKEYS:
        raise ValueError(
            "annotation hotkey must be one of "
            f"{', '.join(RECORDER_ANNOTATION_HOTKEYS)}"
        )

    # 返回可直接映射到 Win32 VK_F1-VK_F12 的稳定名称。
    return hotkey
