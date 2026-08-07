"""生产录制进程的强类型启动配置与命令构造。"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping

from .constants import RECORDING_CONTROL_POLL_INTERVAL_MS, RECORD_SESSION_MODULE


@dataclass(frozen=True, slots=True)
class RecorderLaunchConfig:
    """统一桌面客户端传给生产录制进程的配置。"""

    # output_dir 是 session.json、steps.jsonl 和 frames/ 的输出目录。
    output_dir: Path

    # system_prompt 是整个会话唯一的系统级模型定位；续录时使用当前值覆盖旧值。
    system_prompt: str

    # png_compression_level 默认 0，优先保证实时落盘吞吐。
    png_compression_level: int = 0

    # control_file 是统一客户端向录制进程发送 pause/resume/finish 的原子 JSON 文件。
    control_file: Path | None = None

    # control_generation 隔离不同录制进程的命令队列，防止启动清理误删本轮刚写入的命令。
    control_generation: str = field(default_factory=lambda: uuid.uuid4().hex)

    # overwrite=False 续录已有且配置一致的 session。
    overwrite: bool = False


def build_record_session_argv(
    config: RecorderLaunchConfig,
    viewport: Mapping[str, int],
    *,
    python_executable: str = sys.executable,
) -> list[str]:
    """构造统一客户端启动生产录制模块的命令。"""

    # ------------------------------- 校验启动输入 -------------------------------

    # 输出目录和录制协议参数在构造命令前统一校验。
    validate_recorder_launch_config(config)

    # viewport 必须完整且高宽为正，避免启动后才在子进程失败。
    validate_recording_viewport(viewport)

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
        # 控制命令等待周期属于录制进程内部协议，不由 GUI 表单配置。
        "--input-poll-ms",
        # 固定短周期保证暂停和结束命令在无键鼠事件时仍能及时唤醒。
        str(RECORDING_CONTROL_POLL_INTERVAL_MS),
        # PNG 压缩级别参数名。
        "--png-compression-level",
        # PNG 压缩级别参数值。
        str(config.png_compression_level),
        # 捕获区域左坐标参数名。
        "--viewport-left",
        # 捕获区域左坐标参数值。
        str(viewport["left"]),
        # 捕获区域上坐标参数名。
        "--viewport-top",
        # 捕获区域上坐标参数值。
        str(viewport["top"]),
        # 捕获区域宽度参数名。
        "--viewport-width",
        # 捕获区域宽度参数值。
        str(viewport["width"]),
        # 捕获区域高度参数名。
        "--viewport-height",
        # 捕获区域高度参数值。
        str(viewport["height"]),
        # 训练坐标参考宽度参数名。
        "--coordinate-reference-width",
        # 录制鼠标坐标统一映射到 1500 宽参考系。
        "1500",
        # 训练坐标参考高度参数名。
        "--coordinate-reference-height",
        # 录制鼠标坐标统一映射到 1500 高参考系。
        "1500",
    ]

    # ------------------------------- 可选录制参数 -------------------------------

    # control_file=None 表示调用方不需要外部暂停、继续和结束控制。
    if config.control_file is not None:
        # 控制文件基名用于定位本轮原子命令队列。
        argv.extend(["--control-file", str(config.control_file)])

        # generation 隔离不同录制进程产生的命令。
        argv.extend(["--control-generation", config.control_generation])

    # overwrite=True 才显式要求生产录制器清空原会话。
    if config.overwrite:
        argv.append("--overwrite")

    # 返回可直接传给 subprocess.Popen 的参数序列。
    return argv


def validate_recording_viewport(viewport: Mapping[str, int]) -> None:
    """校验捕获区域使用完整的物理像素矩形。"""

    # ------------------------------- 校验映射结构 -------------------------------

    # 调用方必须传入 JSON object 风格的映射，不能用 list/tuple 猜测字段位置。
    if not isinstance(viewport, Mapping):
        raise ValueError("viewport must be an object")

    # ------------------------------- 校验必需字段 -------------------------------

    # 生产命令要求 left/top/width/height 四个字段同时存在。
    for key in ("left", "top", "width", "height"):
        # 缺少任一字段都无法重建唯一矩形。
        if key not in viewport:
            raise ValueError(f"viewport missing {key}")

    # ------------------------------- 校验字段类型与范围 -------------------------------

    # 坐标和尺寸必须是真实整数；bool、float 和数字字符串不能静默进入子进程命令。
    if any(
        isinstance(viewport[key], bool) or not isinstance(viewport[key], Integral)
        for key in ("left", "top", "width", "height")
    ):
        raise ValueError("viewport coordinates and dimensions must be integers")

    # left/top 可以为负以支持多显示器，只有宽高必须为正。
    if viewport["width"] <= 0 or viewport["height"] <= 0:
        raise ValueError("viewport width/height must be positive")


def validate_recorder_launch_config(config: RecorderLaunchConfig) -> None:
    """校验桌面客户端可在启动子进程前确定的录制配置。"""

    # ------------------------------- 校验输出目录 -------------------------------

    # Path('.') 可能来自空输入，必须在 Path 转换前由构造函数阻止；这里继续拒绝空字符串表示。
    if not str(config.output_dir).strip():
        raise ValueError("output directory cannot be empty")

    # ------------------------------- 校验图像压缩级别 -------------------------------

    # Pillow PNG 压缩等级只接受闭区间 [0, 9]。
    if isinstance(config.png_compression_level, bool) or not isinstance(
        config.png_compression_level, Integral
    ):
        raise ValueError("png-compression-level must be an integer")

    # 超出 Pillow 支持范围时立即报告配置错误。
    if not 0 <= config.png_compression_level <= 9:
        raise ValueError("png-compression-level must be in [0, 9]")

    # ------------------------------- 校验系统提示词与覆盖开关 -------------------------------

    # system_prompt 会写入会话级元数据，必须由录制页显式提供非空字符串。
    if not isinstance(config.system_prompt, str) or not config.system_prompt.strip():
        raise ValueError("system prompt cannot be empty")

    # overwrite 必须是真正的布尔值，不能接受整数或字符串真值。
    if not isinstance(config.overwrite, bool):
        raise ValueError("overwrite must be a boolean")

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

    # ------------------------------- 解析覆盖模式 -------------------------------

    # overwrite 来自 Tk BooleanVar，必须是真正的 bool；字符串 "false" 不能按 Python 真值误判为覆盖模式。
    overwrite = values.get("overwrite", False)

    # 只接受录制页明确产生的布尔值。
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    # ------------------------------- 构造强类型配置 -------------------------------

    # config 是 UI 字符串到强类型生产配置的唯一转换点。
    config = RecorderLaunchConfig(
        # 输出目录已经去除首尾空白。
        output_dir=Path(raw_output_dir),
        # 系统提示词是会话级唯一值；续录时该值覆盖目录中的旧值。
        system_prompt=normalized_system_prompt,
        # 没有控制文件时保持 None，否则转换为 Path。
        control_file=None
        if not values.get("control_file")
        else Path(str(values["control_file"])),
        # 使用前面验证过的真实布尔值。
        overwrite=overwrite,
    )

    # ------------------------------- 提交配置 -------------------------------

    # 在 Tk 主线程同步报告错误，不能等隐藏窗口后再由 record_session 子进程失败。
    validate_recorder_launch_config(config)

    # 返回已经通过字段与跨字段校验的生产配置。
    return config
