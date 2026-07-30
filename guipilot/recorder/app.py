from __future__ import annotations

import argparse
import copy
import ctypes
import ctypes.wintypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from bisect import bisect_left, bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from guipilot.capture import (
    PENDING_STEP_EDITS_RECOVERY_NAME,
    RecordingDirectoryLockedError,
    configure_windows_dpi_awareness,
    iter_recording_steps,
    load_recording_session,
    next_session_metadata_updated_at,
    recording_output_lock,
    validate_recording_step_payload,
    validate_session_payload,
)

# 两个子进程都通过已安装的包模块启动，不依赖源码仓库中的 scripts 路径。
RECORD_SESSION_MODULE = "guipilot.recorder.record_session"
TRAINING_MODULE = "guipilot.training.entrypoint"

TASK_COLORS = (
    "#2F80ED",
    "#27AE60",
    "#9B51E0",
    "#F2994A",
    "#EB5757",
    "#00A3A3",
    "#6C63FF",
    "#8A6A4F",
)

MOUSE_BUTTON_ORDER = {
    "MOUSE_LEFT": 0,
    "MOUSE_RIGHT": 1,
    "MOUSE_MIDDLE": 2,
    "MOUSE_X1": 3,
    "MOUSE_X2": 4,
}

TRAINING_MODE_INCLUDE = "include"
TRAINING_MODE_EXCLUDE = "exclude"
TRAINING_MODES = {TRAINING_MODE_INCLUDE, TRAINING_MODE_EXCLUDE}
DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB = 60.0

# 关闭客户端时给录制进程排空有界帧队列、原子提交 JSONL 和封口任务段的最长时间。
RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 15.0

# 关闭窗口等待后台 JSONL 标注事务的上限；磁盘异常时不能永久冻结 Tk 主线程。
STEP_WRITE_CLOSE_TIMEOUT_SECONDS = 10.0

# 强制结束子进程树后等待句柄确认退出，防止关闭客户端后遗留录制/GPU 训练进程。
PROCESS_TERMINATION_TIMEOUT_SECONDS = 5.0


def inspect_session_training_sequence(session_dirs: Sequence[Path]):
    # 训练数据摘要只在用户打开训练页后使用；延迟导入避免录制客户端启动时加载完整 data/模型栈。
    from guipilot.data import inspect_session_training_sequence as inspect_sequence

    return inspect_sequence(session_dirs)


def summarize_training_metrics_bottlenecks(
        records: Sequence[Mapping[str, Any]],
        *,
        top_n: int,
):
    # 指标聚合只在已有 profile 记录时使用；普通录制和标注路径不加载 training 包。
    from guipilot.training.metrics import summarize_training_metrics_bottlenecks as summarize

    return summarize(records, top_n=top_n)


def training_status_from_output_lines(lines: Sequence[str]) -> str | None:
    # 机器标签保持英文稳定协议，返回值只用于中文客户端状态栏。
    # already_complete 可能出现在正常 noop 结束前，优先级高于通用训练完成标签。
    if any("qwen_production_already_complete=True" in line for line in lines):
        return "目标训练轮数已经完成"

    # 从最新日志向前查找，确保状态栏显示最近一次保存/导出阶段而不是旧步骤。
    for line in reversed(tuple(lines)):
        if "qwen_production_session_train=ok" in line:
            return "生产会话训练已完成"
        if "qwen_production_fixed_step_artifact=finished" in line:
            if "verified:True" in line:
                return "完整训练检查点已保存并通过校验"
            if "verified:False" in line:
                return "完整训练检查点已保存，但校验未通过"
            return "完整训练检查点已保存"
        if "qwen_production_fixed_step_artifact=started" in line:
            return "正在保存完整训练检查点"
        if "qwen_production_artifact_export=finished" in line:
            if "verified:True" in line:
                return "生产训练产物已导出并通过校验"
            if "verified:False" in line:
                return "生产训练产物已导出，但校验未通过"
            return "生产训练产物已导出"
        if "qwen_production_artifact_export=started" in line:
            return "正在导出生产训练产物"
    return None


def training_memory_rows_from_metrics(
        metrics: dict[str, Any],
) -> list[tuple[str, float, str]]:
    # 指标使用字节存储 CUDA 进程峰值；UI 图表统一转换为 GiB。
    process_peak = int(metrics.get("cuda_process_peak_used_bytes", 0) or 0) / 1024 ** 3

    # 尚未产生 CUDA 指标时不创建 0 高度图表行。
    if process_peak <= 0:
        return []

    # tuple 依次是显示名、GiB 数值和图表颜色。
    return [("训练进程显存峰值", process_peak, "#7F1D1D")]


def training_step_time_lines_from_metrics(
        metrics: Mapping[str, Any],
        *,
        max_profile_stages: int = 3,
        profile_sample_available: bool = False,
) -> tuple[str, ...]:
    # lines 按状态框最终显示顺序累积单步总耗时和 profile 慢阶段。
    lines: list[str] = []

    # 两个字段允许旧 metrics 缺省；格式化失败时保留原始文本供排查。
    step_seconds = _format_seconds_field(metrics.get("step_seconds"))
    train_step_seconds = _format_seconds_field(metrics.get("train_step_seconds"))
    if step_seconds or train_step_seconds:
        lines.append(f"单步耗时：总计={step_seconds or '-'} 训练={train_step_seconds or '-'}")
    # profile.stage_seconds 是 debug profile 才会写入的阶段耗时映射。
    profile = metrics.get("profile", {})
    stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
    if isinstance(stage_seconds, Mapping) and stage_seconds:
        # 按耗时降序排列，状态框只展示最慢的少量阶段，避免长日志挤满界面。
        ranked = sorted(
            ((str(name), float(value)) for name, value in stage_seconds.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        top = ", ".join(f"{name}={value:.2f}s" for name, value in ranked[:max_profile_stages])
        if top:
            lines.append(f"最慢阶段：{top}")
        # layer_ranked 单独筛出逐层阶段，便于区分整体数据/cache 开销和主干层瓶颈。
        layer_ranked = [(name, value) for name, value in ranked if name.startswith("train_step.layers.")]
        if layer_ranked:
            layer_top = ", ".join(
                f"{name.removeprefix('train_step.')}={value:.2f}s" for name, value in layer_ranked[:max_profile_stages])
            lines.append(f"最慢层阶段：{layer_top}")
    elif step_seconds and not profile_sample_available:
        lines.append("阶段计时未开启：启用调试计时可查看瓶颈")
    return tuple(lines)


def training_profile_summary_lines_from_records(
        records: Sequence[Mapping[str, Any]],
        *,
        max_profile_stages: int = 3,
) -> tuple[str, ...]:
    # 没有任何指标记录时不展示空摘要。
    if not records:
        return ()

    # 聚合函数来自训练模块并在模块顶层延迟导入，录制页面启动不加载完整训练栈。
    summary = summarize_training_metrics_bottlenecks(tuple(dict(record) for record in records),
                                                     top_n=max_profile_stages)
    profile_count = int(summary.get("profile_record_count", 0) or 0)
    lines = [
        f"计时摘要：记录={int(summary.get('record_count', 0) or 0)} 已分析={profile_count}",
    ]
    if profile_count <= 0:
        return tuple(lines)
    for item in tuple(summary.get("stage_group_top", ()))[:max_profile_stages]:
        lines.append(
            "阶段组："
            f"{item['name']} total={float(item['total_seconds']):.2f}s "
            f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
        )
    for item in tuple(summary.get("stage_top", ()))[:max_profile_stages]:
        lines.append(
            "阶段瓶颈："
            f"{item['name']} total={float(item['total_seconds']):.2f}s "
            f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
        )
    return tuple(lines)


def training_profile_config_line(*, debug_profile: bool, profile_steps: Any) -> str:
    # profile_steps 来自 Tk 输入变量，非法文本仍原样展示而不是让状态框重绘失败。
    steps = _format_int_field(profile_steps)
    if not steps:
        steps = "3"
    return f"调试计时配置：启用={bool(debug_profile)} 步数={steps}"


def _metrics_payload_has_profile_stage_seconds(payload: Mapping[str, Any]) -> bool:
    # metrics/profile 两级都必须是对象，损坏 JSONL 记录不能触发属性异常。
    metrics = payload.get("metrics", {})
    profile = metrics.get("profile", {}) if isinstance(metrics, Mapping) else {}
    stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
    return isinstance(stage_seconds, Mapping) and bool(stage_seconds)


def _format_int_field(value: Any) -> str:
    # None/空输入在界面中保持空白。
    if value is None or value == "":
        return ""
    try:
        # 正常数字统一使用无小数整数文本。
        return str(int(value))
    except (TypeError, ValueError):
        # 非法配置仍显示原值，真正启动训练时由 CLI 校验给出明确错误。
        return str(value)


def _format_seconds_field(value: Any) -> str:
    # 缺失耗时不显示占位单位。
    if value is None or value == "":
        return ""
    try:
        # 状态框保留两位小数，避免逐步日志造成文本宽度剧烈波动。
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        # 旧版或损坏字段保留原文，界面重绘不能因此中断。
        return str(value)


def default_training_output_dir() -> Path:
    # 用户机器存在 D 盘时把大型训练产物放到独立数据盘。
    d_root = Path("D:/")
    if d_root.exists():
        return d_root / "openpilot-like-gui-train" / "production-session"

    # 其它环境回退项目内 outputs，保证路径始终可由训练入口创建。
    return Path("outputs") / "train" / "production-session"


def _compact_training_artifact_line(line: str) -> str:
    # 机器日志以 key:value 逗号字段输出；客户端只保留人工需要的保存进度。
    payload = line.split("=", 1)[1] if "=" in line else line
    fields: dict[str, str] = {}

    # 忽略没有冒号的装饰字段，避免错误拆分 Windows 路径或普通说明文本。
    for part in payload.split(","):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        fields[key.strip()] = value.strip()
    step = fields.get("step", "-")
    epoch = fields.get("epoch", "-")
    epoch_step = fields.get("epoch_step", "-")
    verified = fields.get("verified", "-")
    return f"步数={step} 轮次={epoch} 轮内步数={epoch_step} 校验={verified}"


def build_production_training_command(
        *,
        session_dirs: Sequence[Path],
        model_path: str,
        output_dir: Path,
        target_epochs: str,
        max_context_tokens: str,
        max_resident_parameter_gb: str,
        pinned_frozen_parameter_gb: str,
        continuous_cache_block_size_tokens: str,
        micro_batch_size: str,
        supervision_policy: str,
        full_save_interval_steps: str,
        learning_rate: str,
        lora_rank: str = "2816",
        gradient_accumulation_steps: str = "1",
        checkpoint_recompute_layers: str = "4",
        debug_profile: bool = False,
        profile_steps: str = "3",
) -> tuple[list[str], Path]:
    # ------------------------------- 校验数据源并确定指标路径 -------------------------------
    # 生产训练至少需要一个 session；其余字符串参数由统一训练 CLI 做强类型和跨字段校验。
    if not session_dirs:
        raise ValueError("至少选择一个 session 目录")

    # metrics_path 固定落在训练输出目录，GUI 和训练进程因此读取同一个 JSONL。
    metrics_path = output_dir / "qwen-production-session-metrics.jsonl"

    # ------------------------------- 构造固定生产训练命令 -------------------------------
    # argv 不经过 shell 拼接，Windows 路径中的空格不会被二次解析。
    argv = [
        sys.executable,
        "-m",
        TRAINING_MODULE,
        "--model-path",
        str(model_path),
        "--output-dir",
        str(output_dir),
        "--target-epochs",
        str(target_epochs),
        "--max-context-tokens",
        str(max_context_tokens),
        "--max-resident-parameter-gb",
        str(max_resident_parameter_gb),
        "--pinned-frozen-parameter-gb",
        str(pinned_frozen_parameter_gb),
        "--continuous-cache-block-size-tokens",
        str(continuous_cache_block_size_tokens),
        "--micro-batch-size",
        str(micro_batch_size),
        "--gradient-accumulation-steps",
        str(gradient_accumulation_steps),
        "--checkpoint-recompute-layers",
        str(checkpoint_recompute_layers),
        "--lora-rank",
        str(lora_rank),
        "--supervision-policy",
        str(supervision_policy),
        "--full-save-interval-steps",
        str(full_save_interval_steps),
        "--learning-rate",
        str(learning_rate),
        "--device",
        "cuda",
        "--metrics-jsonl",
        str(metrics_path),
    ]

    # max-steps=0 表示由 target_epochs 决定长期训练长度。
    argv.extend(["--max-steps", "0"])
    if debug_profile:
        # 调试计时只在用户显式开启时传入，默认训练日志保持简洁。
        argv.extend(["--debug-profile", "--profile-steps", str(profile_steps)])
    for session_dir in session_dirs:
        # 每个目录使用独立 --session-dir，保持用户在界面中的顺序。
        argv.extend(["--session-dir", str(session_dir)])

    # 同时返回指标文件位置，调用方无需再次按约定拼路径。
    return argv, metrics_path


def terminate_process_tree(process: subprocess.Popen) -> None:
    # 已退出进程不再发送终止信号，避免 PID 已被系统复用时误伤其它进程。
    if process.poll() is not None:
        return

    # ------------------------------- 请求终止完整进程树 -------------------------------
    if sys.platform == "win32":
        # taskkill /T 递归结束子进程，/F 避免训练进程忽略普通关闭请求。
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        # 非 Windows 使用 Popen 的普通终止信号；超时后再升级为 kill。
        process.terminate()

    # ------------------------------- 确认进程句柄已经退出 -------------------------------
    try:
        process.wait(timeout=PROCESS_TERMINATION_TIMEOUT_SECONDS)
        return
    except subprocess.TimeoutExpired:
        # taskkill/terminate 未生效时至少强制结束直接子进程，不能让客户端静默留下后台任务。
        process.kill()

    # kill 后再次等待并回收系统进程句柄；第二次超时会明确向调用方报告。
    process.wait(timeout=PROCESS_TERMINATION_TIMEOUT_SECONDS)


def softened_hex_color(color: str, white_ratio: float = 0.82) -> str:
    # 画廊背景只接受六位 RGB；非法任务颜色使用稳定的中性浅蓝色。
    raw = color.strip().lstrip("#")
    if len(raw) != 6:
        return "#EAF1F9"

    try:
        # 每两个十六进制字符还原一个 RGB 通道。
        channels = [int(raw[index: index + 2], 16) for index in (0, 2, 4)]
    except ValueError:
        return "#EAF1F9"

    # ratio 收紧到闭区间，外部主题值不能生成负通道或超过 FF 的非法颜色字符串。
    ratio = max(0.0, min(1.0, float(white_ratio)))

    # 每个原色通道按 ratio 向白色混合，得到低饱和度任务卡片底色。
    mixed = [round(value * (1.0 - ratio) + 255 * ratio) for value in channels]
    return "#" + "".join(f"{value:02X}" for value in mixed)


@dataclass(frozen=True, slots=True)
class DesktopReviewState:
    # session_dir 是当前审核状态对应的录制根目录。
    session_dir: Path

    # session 是载入时已经通过 schema 校验的 session.json 快照。
    session: dict[str, Any]

    # steps 是与 steps_file_version 同一目录锁事务内读取的完整时间轴快照。
    steps: tuple[dict[str, Any], ...]

    # stats 是基于 steps 一次聚合的轻量时间轴摘要。
    stats: dict[str, Any]

    # steps_file_version 绑定载入时 steps.jsonl 的 size/mtime，保存旧编辑时用于拒绝覆盖新版本。
    steps_file_version: tuple[int, int]


class ReviewSessionLoadCancelled(RuntimeError):
    """审核目录被更新请求替代；后台读取应尽快退出且不向界面报告错误。"""


@dataclass(frozen=True, slots=True)
class RecorderLaunchConfig:
    """统一桌面客户端传给生产录制进程的配置。"""

    # output_dir 是 session.json、steps.jsonl 和 frames/ 的输出目录。
    output_dir: Path

    # max_steps 只用于有限步调试；None 表示持续录制直到收到 finish。
    max_steps: int | None = None

    # input_poll_ms 控制无输入时检查录制控制命令的周期；输入边缘由 Raw Input 主动唤醒。
    input_poll_ms: int = 5

    # png_compression_level 默认 0，优先保证实时落盘吞吐。
    png_compression_level: int = 0

    # control_file 是统一客户端向录制进程发送 pause/resume/finish 的原子 JSON 文件。
    control_file: Path | None = None

    # control_generation 隔离不同录制进程的命令队列，防止启动清理误删本轮刚写入的命令。
    control_generation: str = field(default_factory=lambda: uuid.uuid4().hex)

    # task 是本次录制对应的用户任务文本。
    task: str = ""

    # overwrite=False 续录已有且配置一致的 session。
    overwrite: bool = False


def build_record_session_argv(
        config: RecorderLaunchConfig,
        viewport: Mapping[str, int],
        *,
        python_executable: str = sys.executable,
) -> list[str]:
    """构造统一客户端启动生产录制模块的命令。"""

    # 输出目录、控制响应和调试步数在构造命令前统一校验。
    validate_recorder_launch_config(config)

    # viewport 必须完整且高宽为正，避免启动后才在子进程失败。
    validate_recording_viewport(viewport)

    # ------------------------------- 固定生产录制参数 -------------------------------
    argv = [
        python_executable,
        "-m",
        RECORD_SESSION_MODULE,
        "--output-dir",
        str(config.output_dir),
        "--input-poll-ms",
        str(config.input_poll_ms),
        "--png-compression-level",
        str(config.png_compression_level),
        "--viewport-left",
        str(viewport["left"]),
        "--viewport-top",
        str(viewport["top"]),
        "--viewport-width",
        str(viewport["width"]),
        "--viewport-height",
        str(viewport["height"]),
        "--coordinate-reference-width",
        "1500",
        "--coordinate-reference-height",
        "1500",
    ]

    # ------------------------------- 可选录制参数 -------------------------------
    if config.max_steps is not None:
        argv.extend(["--max-steps", str(config.max_steps)])
    if config.control_file is not None:
        argv.extend(["--control-file", str(config.control_file)])
        argv.extend(["--control-generation", config.control_generation])
    normalized_task = config.task.strip()
    if normalized_task:
        argv.extend(["--task", normalized_task])
    if config.overwrite:
        argv.append("--overwrite")

    return argv


def validate_recording_viewport(viewport: Mapping[str, int]) -> None:
    # 调用方必须传入 JSON object 风格的映射，不能用 list/tuple 猜测字段位置。
    if not isinstance(viewport, Mapping):
        raise ValueError("viewport must be an object")

    # 生产命令要求 left/top/width/height 四个字段同时存在。
    for key in ("left", "top", "width", "height"):
        if key not in viewport:
            raise ValueError(f"viewport missing {key}")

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

    # Path('.') 可能来自空输入，必须在 Path 转换前由构造函数阻止；这里继续拒绝空字符串表示。
    if not str(config.output_dir).strip():
        raise ValueError("output directory cannot be empty")

    # max_steps=None 表示持续录制；显式值必须至少产生一帧。
    if config.max_steps is not None:
        if isinstance(config.max_steps, bool) or not isinstance(config.max_steps, Integral):
            raise ValueError("max steps must be an integer")
        if config.max_steps <= 0:
            raise ValueError("max steps must be positive")

    # 控制轮询周期必须为正；输入事件本身不依赖该周期。
    if isinstance(config.input_poll_ms, bool) or not isinstance(config.input_poll_ms, Integral):
        raise ValueError("input-poll-ms must be an integer")
    if config.input_poll_ms <= 0:
        raise ValueError("input-poll-ms must be positive")

    # Pillow PNG 压缩等级只接受闭区间 [0, 9]。
    if isinstance(config.png_compression_level, bool) or not isinstance(config.png_compression_level, Integral):
        raise ValueError("png-compression-level must be an integer")
    if not 0 <= config.png_compression_level <= 9:
        raise ValueError("png-compression-level must be in [0, 9]")

    # task 和 overwrite 会原样映射为 CLI 参数，禁止隐式字符串/真值转换。
    if not isinstance(config.task, str):
        raise ValueError("task must be a string")
    if not isinstance(config.overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    # 只有实际启用控制文件时 generation 才进入命令文件名，此时必须满足安全文件名协议。
    if config.control_file is not None:
        if not isinstance(config.control_generation, str):
            raise ValueError("control generation must be a string")
        generation = config.control_generation.strip()
        if generation != config.control_generation or not generation or any(
                not (character.isascii() and (character.isalnum() or character in "-_"))
                for character in generation
        ):
            raise ValueError("control generation may contain only ASCII letters, digits, '-' and '_'")


def build_arg_parser() -> argparse.ArgumentParser:
    # parser 是统一桌面客户端的唯一 CLI 参数定义；录制和训练子进程参数由后续强类型配置分别构造。
    parser = argparse.ArgumentParser(description="Open the unified GUI recorder desktop app")

    # session/output/start-tab 控制首次展示页面及默认目录，不在解析阶段读取任何大文件。
    parser.add_argument("--session-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "dnf-session")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--input-poll-ms", type=int, default=5)
    parser.add_argument("--task", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--start-tab", choices=("record", "review", "training"), default=None)
    # training-* 只负责预填训练页表单；真正合法性仍由生产训练 CLI 统一校验。
    parser.add_argument("--training-output-dir", type=Path, default=None)
    parser.add_argument("--training-target-epochs", type=int, default=None)
    parser.add_argument("--training-metrics-path", type=Path, default=None)
    parser.add_argument("--training-session-dirs", type=str, default=None)
    parser.add_argument("--training-max-resident-parameter-gb", type=float, default=4.0)
    parser.add_argument(
        "--training-pinned-frozen-parameter-gb",
        type=float,
        default=DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB,
    )
    parser.add_argument("--training-full-save-interval-steps", type=int, default=None)
    parser.add_argument("--training-micro-batch-size", type=int, default=None)
    parser.add_argument("--training-gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--training-checkpoint-recompute-layers", type=int, default=None)
    parser.add_argument("--training-lora-rank", type=int, default=None)
    parser.add_argument("--training-supervision-policy", choices=("all", "keyframes"), default="keyframes")
    parser.add_argument("--training-debug-profile", action="store_true")
    parser.add_argument("--training-profile-steps", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    # 先解析 CLI，再由 run_desktop_app 完成 DPI 配置、Tk 构造和事件循环。
    args = build_arg_parser().parse_args(argv)
    run_desktop_app(args)

    # Tk 主循环正常结束表示客户端资源已经由 on_close 回收。
    return 0


def windows_process_is_admin() -> bool:
    # 非 Windows 没有 UAC 完整性级别限制，调用方无需显示权限提醒。
    if sys.platform != "win32":
        return True
    try:
        # IsUserAnAdmin 只用于录制前提示；Raw Input 初始化本身仍会报告真实 API 错误。
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        # 无法确认权限时按非管理员处理，宁可提示用户也不能误报受保护程序输入可见。
        return False


def windows_exclude_window_from_capture(window: Any) -> bool:
    """尽力把录制控制窗标记为不参与 Windows 屏幕捕获。"""

    # WDA_EXCLUDEFROMCAPTURE 只在 Windows 10 2004 及以上系统有效。
    if sys.platform != "win32":
        return False

    try:
        # Tk 必须先创建原生 HWND，SetWindowDisplayAffinity 才能作用于顶层窗口。
        window.update_idletasks()
        user32 = ctypes.windll.user32

        # HWND 在 64 位 Python 中是指针宽度；缺少 restype 时 ctypes 默认 c_int 会截断顶层窗口句柄。
        user32.GetAncestor.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.UINT)
        user32.GetAncestor.restype = ctypes.wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.DWORD)
        user32.SetWindowDisplayAffinity.restype = ctypes.wintypes.BOOL

        # winfo_id 在部分 Tk 版本返回子窗口句柄，GetAncestor(GA_ROOT=2) 统一提升到顶层 HWND。
        hwnd = int(window.winfo_id())
        root_hwnd = int(user32.GetAncestor(hwnd, 2)) or hwnd

        # 0x11 是 WDA_EXCLUDEFROMCAPTURE；失败时由调用方把控制窗尽量放到捕获区域外。
        return bool(user32.SetWindowDisplayAffinity(root_hwnd, 0x11))
    except Exception:
        return False


def virtual_screen_bounds(root: Any) -> tuple[int, int, int, int]:
    """返回多显示器虚拟桌面的左、上、右、下坐标。"""

    # Windows GetSystemMetrics 能正确表达位于主屏左侧/上方显示器产生的负坐标。
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            left = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
            top = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
            width = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
            height = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
            if width > 0 and height > 0:
                return left, top, left + width, top + height
        except Exception:
            # 系统 API 不可用时继续使用 Tk 提供的虚拟根窗口范围。
            pass

    # 非 Windows 或 Win32 查询失败时回退 Tk；坐标仍保持左闭右开。
    left = int(root.winfo_vrootx())
    top = int(root.winfo_vrooty())
    return left, top, left + int(root.winfo_vrootwidth()), top + int(root.winfo_vrootheight())


def clamp_desktop_rectangle(
        rectangle: tuple[int, int, int, int],
        desktop_bounds: tuple[int, int, int, int],
        *,
        minimum_width: int = 120,
        minimum_height: int = 80,
) -> tuple[int, int, int, int]:
    """把桌面选区完整限制在虚拟桌面内，同时保留最低可用尺寸。"""

    desktop_left, desktop_top, desktop_right, desktop_bottom = (
        int(value) for value in desktop_bounds
    )
    if desktop_right <= desktop_left or desktop_bottom <= desktop_top:
        raise ValueError("desktop bounds must have a positive width and height")

    # 最低尺寸不能超过虚拟桌面本身；小型测试桌面仍可得到完整有效矩形。
    resolved_minimum_width = min(
        max(1, int(minimum_width)),
        desktop_right - desktop_left,
    )
    resolved_minimum_height = min(
        max(1, int(minimum_height)),
        desktop_bottom - desktop_top,
    )

    left, top, right, bottom = (int(value) for value in rectangle)
    left, right = sorted((left, right))
    top, bottom = sorted((top, bottom))

    # 先限制宽高，再平移到桌面范围；这样靠近负坐标显示器边缘时不会改变选区尺寸。
    width = min(
        max(resolved_minimum_width, right - left),
        desktop_right - desktop_left,
    )
    height = min(
        max(resolved_minimum_height, bottom - top),
        desktop_bottom - desktop_top,
    )
    left = max(desktop_left, min(left, desktop_right - width))
    top = max(desktop_top, min(top, desktop_bottom - height))
    return left, top, left + width, top + height


def snap_desktop_rectangle_edges(
        rectangle: tuple[int, int, int, int],
        moving_edges: str,
        snap_rectangles: Sequence[tuple[int, int, int, int]],
        *,
        threshold: int = 12,
        minimum_width: int = 120,
        minimum_height: int = 80,
) -> tuple[tuple[int, int, int, int], tuple[int, ...], tuple[int, ...]]:
    """把正在缩放的选区边缘吸附到相邻窗口或显示器边缘。"""

    left, top, right, bottom = (int(value) for value in rectangle)
    threshold = max(0, int(threshold))

    # 只使用在垂直方向接触当前选区的目标 X 边缘，避免吸附到桌面另一端的无关窗口。
    x_candidates: set[int] = set()
    y_candidates: set[int] = set()
    for target_left, target_top, target_right, target_bottom in snap_rectangles:
        target_left = int(target_left)
        target_top = int(target_top)
        target_right = int(target_right)
        target_bottom = int(target_bottom)
        if bottom + threshold >= target_top and top - threshold <= target_bottom:
            x_candidates.update((target_left, target_right))
        if right + threshold >= target_left and left - threshold <= target_right:
            y_candidates.update((target_top, target_bottom))

    guide_x: list[int] = []
    guide_y: list[int] = []

    def nearest(value: int, candidates: Iterable[int]) -> int | None:
        # 距离相同时使用较小坐标，保证同一桌面布局下吸附结果稳定。
        ranked = sorted(
            (
                (abs(int(candidate) - value), int(candidate))
                for candidate in candidates
                if abs(int(candidate) - value) <= threshold
            )
        )
        return None if not ranked else ranked[0][1]

    if "w" in moving_edges:
        snapped = nearest(left, x_candidates)
        if snapped is not None and snapped <= right - minimum_width:
            left = snapped
            guide_x.append(snapped)
    if "e" in moving_edges:
        snapped = nearest(right, x_candidates)
        if snapped is not None and snapped >= left + minimum_width:
            right = snapped
            guide_x.append(snapped)
    if "n" in moving_edges:
        snapped = nearest(top, y_candidates)
        if snapped is not None and snapped <= bottom - minimum_height:
            top = snapped
            guide_y.append(snapped)
    if "s" in moving_edges:
        snapped = nearest(bottom, y_candidates)
        if snapped is not None and snapped >= top + minimum_height:
            bottom = snapped
            guide_y.append(snapped)

    return (
        (left, top, right, bottom),
        tuple(dict.fromkeys(guide_x)),
        tuple(dict.fromkeys(guide_y)),
    )


def snap_moved_desktop_rectangle(
        rectangle: tuple[int, int, int, int],
        snap_rectangles: Sequence[tuple[int, int, int, int]],
        desktop_bounds: tuple[int, int, int, int],
        *,
        threshold: int = 12,
) -> tuple[tuple[int, int, int, int], tuple[int, ...], tuple[int, ...]]:
    """整体移动选区时保持尺寸，并把最接近的横纵边吸附到目标边缘。"""

    # rectangle 使用虚拟桌面物理像素的左闭右开坐标，整体移动不能改变其宽高。
    left, top, right, bottom = (int(value) for value in rectangle)

    # threshold 小于 0 时按 0 处理，表示只允许与目标边缘完全重合。
    threshold = max(0, int(threshold))

    # x_options/y_options 保存“需要平移的距离”和“对应吸附辅助线坐标”。
    x_options: list[tuple[int, int]] = []
    y_options: list[tuple[int, int]] = []

    # 逐个检查窗口、显示器和虚拟桌面矩形的四条边。
    for target_left, target_top, target_right, target_bottom in snap_rectangles:
        # 外部序列可能提供 int 子类，统一成普通整数参与距离计算。
        target_left = int(target_left)
        target_top = int(target_top)
        target_right = int(target_right)
        target_bottom = int(target_bottom)

        # 只有垂直范围相交或相距不超过阈值时，目标左右边才可能形成有效横向吸附。
        if bottom + threshold >= target_top and top - threshold <= target_bottom:
            # 选区左右边都可以对齐目标左右边，共产生四种横向组合。
            for source_edge in (left, right):
                for target_edge in (target_left, target_right):
                    # delta 是保持宽度不变时整个选区需要水平移动的距离。
                    delta = target_edge - source_edge
                    if abs(delta) <= threshold:
                        x_options.append((delta, target_edge))

        # 只有水平范围相交或相距不超过阈值时，目标上下边才可能形成有效纵向吸附。
        if right + threshold >= target_left and left - threshold <= target_right:
            # 选区上下边都可以对齐目标上下边，共产生四种纵向组合。
            for source_edge in (top, bottom):
                for target_edge in (target_top, target_bottom):
                    # delta 是保持高度不变时整个选区需要垂直移动的距离。
                    delta = target_edge - source_edge
                    if abs(delta) <= threshold:
                        y_options.append((delta, target_edge))

    # 空 tuple 表示该方向没有发生吸附，绘制层不会显示对应辅助线。
    guide_x: tuple[int, ...] = ()
    guide_y: tuple[int, ...] = ()

    # 横向候选按绝对移动距离优先，距离相同时使用较小目标坐标保证结果稳定。
    if x_options:
        delta_x, target_x = min(x_options, key=lambda item: (abs(item[0]), item[1]))

        # 左右边同时增加同一个 delta_x，选区宽度保持不变。
        left += delta_x
        right += delta_x
        guide_x = (target_x,)

    # 纵向吸附与横向独立选择，因此一次拖动可以同时靠拢目标窗口的一个角。
    if y_options:
        delta_y, target_y = min(y_options, key=lambda item: (abs(item[0]), item[1]))

        # 上下边同时增加同一个 delta_y，选区高度保持不变。
        top += delta_y
        bottom += delta_y
        guide_y = (target_y,)

    # 吸附后再次限制到虚拟桌面，防止位于副屏边缘的目标使选区越出可截图范围。
    snapped = clamp_desktop_rectangle(
        (left, top, right, bottom),
        desktop_bounds,
        minimum_width=right - left,
        minimum_height=bottom - top,
    )

    # 同时返回最终矩形和横纵辅助线，透明取框层可在当前拖动期间直接绘制。
    return snapped, guide_x, guide_y


def desktop_monitor_rectangles(root: Any) -> tuple[tuple[int, int, int, int], ...]:
    """返回所有显示器的物理像素矩形，查询失败时回退整个虚拟桌面。"""

    # fallback 使用 Tk/Win32 已解析的整个虚拟桌面，保证枚举失败后仍有一个可绘制区域。
    fallback = (virtual_screen_bounds(root),)

    # EnumDisplayMonitors 只存在于 Windows；其它平台直接使用虚拟桌面矩形。
    if sys.platform != "win32":
        return fallback

    try:
        # user32 暴露显示器枚举和窗口坐标相关的 Win32 API。
        user32 = ctypes.windll.user32

        # MONITORENUMPROC 回调依次接收显示器句柄、设备上下文、RECT 指针和调用方参数。
        callback_type = ctypes.WINFUNCTYPE(
            ctypes.wintypes.BOOL,
            ctypes.wintypes.HMONITOR,
            ctypes.wintypes.HDC,
            ctypes.POINTER(ctypes.wintypes.RECT),
            ctypes.wintypes.LPARAM,
        )

        # rectangles 按 Windows 枚举顺序收集每台显示器的物理像素边界。
        rectangles: list[tuple[int, int, int, int]] = []

        def collect_monitor(
                _monitor,
                _device_context,
                rectangle_pointer,
                _payload,
        ) -> bool:
            # 本函数只需要显示器边界；句柄、裁剪设备上下文和调用方 payload 均无需读取。

            # rectangle_pointer 指向本次枚举显示器的 Win32 RECT，坐标语义为左闭右开。
            rectangle = rectangle_pointer.contents

            # ctypes 标量显式转成 Python int，避免将带生命周期的 C 字段对象带出回调。
            rectangles.append(
                (
                    int(rectangle.left),
                    int(rectangle.top),
                    int(rectangle.right),
                    int(rectangle.bottom),
                )
            )

            # 返回 True 通知 EnumDisplayMonitors 继续枚举下一台显示器。
            return True

        # callback 保留 Python 回调包装对象的强引用，确保原生枚举期间不会被垃圾回收。
        callback = callback_type(collect_monitor)

        # argtypes 明确 Win32 参数宽度和指针类型，避免 64 位进程按默认 c_int 传递句柄。
        user32.EnumDisplayMonitors.argtypes = (
            ctypes.wintypes.HDC,
            ctypes.POINTER(ctypes.wintypes.RECT),
            callback_type,
            ctypes.wintypes.LPARAM,
        )

        # EnumDisplayMonitors 返回 Win32 BOOL，非零表示枚举调用成功。
        user32.EnumDisplayMonitors.restype = ctypes.wintypes.BOOL

        # 两个 None 表示不限制设备上下文和裁剪区域，最后的 0 是未使用的调用方 payload。
        if user32.EnumDisplayMonitors(None, None, callback, 0) and rectangles:
            # dict.fromkeys 保留首次出现顺序并去除驱动可能返回的重复矩形。
            return tuple(dict.fromkeys(rectangles))
    except (AttributeError, OSError, TypeError, ValueError):
        # API 缺失、签名不兼容或坐标转换失败都降级到完整虚拟桌面。
        pass

    # 调用失败或没有枚举到显示器时，始终返回至少一个有效桌面矩形。
    return fallback


def visible_window_snap_rectangles(
        desktop_bounds: tuple[int, int, int, int],
        *,
        excluded_process_id: int | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """枚举可见顶层窗口的真实边框，供桌面取框吸附和整窗选择。"""

    if sys.platform != "win32":
        return ()

    desktop_left, desktop_top, desktop_right, desktop_bottom = desktop_bounds
    ignored_classes = {
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
    }
    rectangles: list[tuple[int, int, int, int]] = []

    try:
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        callback_type = ctypes.WINFUNCTYPE(
            ctypes.wintypes.BOOL,
            ctypes.wintypes.HWND,
            ctypes.wintypes.LPARAM,
        )

        user32.IsWindowVisible.argtypes = (ctypes.wintypes.HWND,)
        user32.IsWindowVisible.restype = ctypes.wintypes.BOOL
        user32.IsIconic.argtypes = (ctypes.wintypes.HWND,)
        user32.IsIconic.restype = ctypes.wintypes.BOOL
        user32.GetWindowRect.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.RECT),
        )
        user32.GetWindowRect.restype = ctypes.wintypes.BOOL
        user32.GetWindowThreadProcessId.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.DWORD),
        )
        user32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD
        user32.GetClassNameW.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.wintypes.LPWSTR,
            ctypes.c_int,
        )
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindowTextLengthW.argtypes = (ctypes.wintypes.HWND,)
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        dwmapi.DwmGetWindowAttribute.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.wintypes.DWORD,
        )
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

        def collect_window(window_handle, _payload) -> bool:
            if not user32.IsWindowVisible(window_handle) or user32.IsIconic(window_handle):
                return True

            # 无标题顶层通常是输入法、浏览器浮层或系统辅助窗口，不应抢占整窗选择和吸附。
            if user32.GetWindowTextLengthW(window_handle) <= 0:
                return True

            process_id = ctypes.wintypes.DWORD()
            user32.GetWindowThreadProcessId(window_handle, ctypes.byref(process_id))
            if excluded_process_id is not None and int(process_id.value) == int(excluded_process_id):
                return True

            class_name_buffer = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(window_handle, class_name_buffer, len(class_name_buffer))
            if class_name_buffer.value in ignored_classes:
                return True

            # DWM 扩展边框与用户实际看到的窗口边缘一致；不支持时回退 Win32 WindowRect。
            rectangle = ctypes.wintypes.RECT()
            extended_frame_result = dwmapi.DwmGetWindowAttribute(
                window_handle,
                9,
                ctypes.byref(rectangle),
                ctypes.sizeof(rectangle),
            )
            if extended_frame_result != 0 and not user32.GetWindowRect(
                    window_handle,
                    ctypes.byref(rectangle),
            ):
                return True

            # 被 DWM cloak 的商店应用占位窗口不可见，不能成为吸附目标。
            cloaked = ctypes.wintypes.DWORD()
            if (
                    dwmapi.DwmGetWindowAttribute(
                        window_handle,
                        14,
                        ctypes.byref(cloaked),
                        ctypes.sizeof(cloaked),
                    )
                    == 0
                    and cloaked.value
            ):
                return True

            left = max(desktop_left, int(rectangle.left))
            top = max(desktop_top, int(rectangle.top))
            right = min(desktop_right, int(rectangle.right))
            bottom = min(desktop_bottom, int(rectangle.bottom))
            if right - left >= 120 and bottom - top >= 80:
                rectangles.append((left, top, right, bottom))
            return True

        callback = callback_type(collect_window)
        user32.EnumWindows.argtypes = (callback_type, ctypes.wintypes.LPARAM)
        user32.EnumWindows.restype = ctypes.wintypes.BOOL
        user32.EnumWindows(callback, 0)
    except (AttributeError, OSError, TypeError, ValueError):
        return ()

    # 小窗口优先，单击重叠窗口时会选择最贴近用户看到内容的前景区域。
    return tuple(
        sorted(
            set(rectangles),
            key=lambda rectangle: (
                (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1]),
                rectangle,
            ),
        )
    )


def load_desktop_review_state(
        session_dir: str | Path,
        *,
        cancel_event: threading.Event | None = None,
) -> DesktopReviewState:
    # 审核快照必须在同一把目录锁内读取数据和文件版本，否则版本可能对应读取结束后追加的新时间轴。
    root = Path(session_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"录制会话目录不存在：{root}")

    try:
        with recording_output_lock(root, kind="guipilot-session-review-loader"):
            # session/steps/version 在锁内形成一个一致快照；活动录制期间审核入口会明确拒绝载入。
            session = load_recording_session(root)

            # 逐行检查 cancellation，快速切换大 session 时旧 worker 不会继续占用磁盘和大量内存。
            loaded_steps: list[dict[str, Any]] = []
            for step in iter_recording_steps(root, recording_session=session):
                if cancel_event is not None and cancel_event.is_set():
                    raise ReviewSessionLoadCancelled(f"审核会话载入已取消：{root}")
                loaded_steps.append(step)

            # 最后一行读取后再检查一次，避免取消请求恰好落在生成器结束与版本 stat 之间。
            if cancel_event is not None and cancel_event.is_set():
                raise ReviewSessionLoadCancelled(f"审核会话载入已取消：{root}")

            steps = tuple(loaded_steps)
            steps_file_version = recording_steps_file_version(root)
    except RecordingDirectoryLockedError as exc:
        raise RuntimeError(f"录制目录正在写入，停止录制后再载入：{root}") from exc

    # stats 只扫描已经冻结的内存 steps，不再访问可能变化的磁盘文件。
    return DesktopReviewState(
        session_dir=root,
        session=session,
        steps=steps,
        stats=_stats(steps),
        steps_file_version=steps_file_version,
    )


def derived_events_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> tuple[str, ...]:
    # 审核页的“派生事件”默认采用相对鼠标语义，便于直接查看 current->target 位移。
    return action_preview_for_step(steps, index, action_space="relative_mouse")


def action_preview_for_step(steps: Sequence[Mapping[str, Any]], index: int, *, action_space: str) -> tuple[str, ...]:
    # 最后一帧没有下一状态，无法形成 current->target action。
    if index < 0 or index + 1 >= len(steps):
        return ()

    # current 是当前 observation 的输入状态，next_state 是训练 action 要达到的目标状态。
    current = steps[index]["input_state"]
    next_state = steps[index + 1]["input_state"]

    # events 按键盘、鼠标按钮、指针、滚轮的执行顺序生成人工可读摘要。
    events: list[str] = []

    # 保持态差分会输出按下、释放或保持，规则与训练动作编码读取的目标状态一致。
    _append_human_input_diff(current.get("keys_down", ()), next_state.get("keys_down", ()), "key", events)
    _append_human_input_diff(current.get("mouse_buttons_down", ()), next_state.get("mouse_buttons_down", ()), "mouse",
                             events)

    # 两端 cursor 用于判断本 transition 是否需要输出坐标，以及相对空间中的 dx/dy。
    current_cursor = current["cursor"]
    next_cursor = next_state["cursor"]

    # action token 只在坐标变化或目标帧存在鼠标按住状态时携带指针语义。
    cursor_changed = (
            int(next_cursor["x"]) != int(current_cursor["x"])
            or int(next_cursor["y"]) != int(current_cursor["y"])
    )
    emit_pointer_motion = cursor_changed or bool(next_state.get("mouse_buttons_down", ()))

    if action_space == "absolute_pointer":
        if emit_pointer_motion:
            # 审核预览显示录制原始 signed 坐标；训练 token 编码阶段才按参考空间裁剪。
            raw_x = int(next_cursor["x"])
            raw_y = int(next_cursor["y"])
            events.append(f"绝对鼠标 x={raw_x} y={raw_y}")
    elif action_space == "relative_mouse":
        # 相对位移直接用目标减当前，录制分辨率缩放由训练编码器统一处理。
        dx = int(next_cursor["x"]) - int(current_cursor["x"])
        dy = int(next_cursor["y"]) - int(current_cursor["y"])
        if emit_pointer_motion:
            events.append(f"相对鼠标 dx={dx} dy={dy}")
    else:
        # 未定义空间不能以某种默认值伪装，否则人工审核内容会与训练 token 不一致。
        raise ValueError(f"unsupported action space: {action_space}")

    # wheel_delta 保存在目标 snapshot，表示 current->next_state 区间内累计的滚轮量。
    wheel = next_state.get("wheel_delta", {"dx": 0, "dy": 0})
    if int(wheel.get("dx", 0)) or int(wheel.get("dy", 0)):
        events.append(f"滚轮 x={wheel.get('dx', 0)} y={wheel.get('dy', 0)}")
    return tuple(events)


def target_input_state_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> Mapping[str, Any]:
    # index 必须指向已载入时间轴中的真实 observation。
    if index < 0 or index >= len(steps):
        raise IndexError("step index out of range")

    # 普通帧的检查器展示下一 snapshot，因为它正是当前帧监督 action 的目标保持态。
    if index + 1 < len(steps):
        return steps[index + 1]["input_state"]

    # 最后一帧没有可监督 transition；只读检查器仍展示它自身的真实最终状态。
    return steps[index]["input_state"]


def target_step_index_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> int:
    # 编辑入口必须先确认 current observation 存在。
    if index < 0 or index >= len(steps):
        raise IndexError("step index out of range")
    if index + 1 >= len(steps):
        # 最后一帧没有 current->target transition，不能把自身 input_state 冒充目标状态进行编辑。
        raise IndexError("last step has no target input state")
    # current step 的 action 目标固定存储在下一条 snapshot。
    return index + 1


def set_target_cursor_for_step(
        steps: Sequence[dict[str, Any]],
        index: int,
        *,
        cursor_x: int,
        cursor_y: int,
) -> int:
    # target_index 指向真正被修改的下一帧，当前 observation 原始状态保持不变。
    target_index = target_step_index_for_step(steps, index)

    # input_state/cursor 使用拷贝更新，避免 cursor 子对象被多个临时引用共享时原地串改。
    input_state = steps[target_index].setdefault("input_state", {})
    cursor = dict(input_state.get("cursor") or {})

    # 参考空间缺失或损坏时使用项目默认 1500，并保证裁剪上界至少为 1。
    reference_width = int(cursor.get("reference_width", 1500))
    reference_height = int(cursor.get("reference_height", 1500))
    reference_width = max(1, reference_width)
    reference_height = max(1, reference_height)

    # 人工拖动发生在当前帧图像内部，因此编辑值裁剪到合法绝对坐标范围。
    cursor["x"] = max(0, min(int(round(cursor_x)), reference_width))
    cursor["y"] = max(0, min(int(round(cursor_y)), reference_height))

    # 老数据缺少描述字段时补齐当前生产协议，已有明确字段则原样保留。
    cursor.setdefault("reference_width", reference_width)
    cursor.setdefault("reference_height", reference_height)
    cursor.setdefault("coordinate", "recording_viewport_normalized")
    cursor.setdefault("mode", "absolute_pointer")
    input_state["cursor"] = cursor

    # 返回变更下标，异步 JSONL patch 只需复制这一条 step。
    return target_index


def toggle_target_input_down(
        steps: Sequence[dict[str, Any]],
        index: int,
        *,
        field: str,
        value: str,
) -> tuple[int, bool]:
    # 只允许编辑训练协议中的两个保持态集合。
    if field not in {"keys_down", "mouse_buttons_down"}:
        raise ValueError(f"unsupported input down field: {field}")

    # 空名称无法映射到键盘或鼠标 token。
    if not value:
        raise ValueError("input down value must not be empty")

    # 与坐标编辑相同，保持态变更写入下一 snapshot，而不是当前 observation。
    target_index = target_step_index_for_step(steps, index)
    input_state = steps[target_index].setdefault("input_state", {})

    # set 去重并完成 toggle；enabled 表示操作后的最终状态。
    current = {str(item) for item in input_state.get(field, ())}
    if value in current:
        current.remove(value)
        enabled = False
    else:
        current.add(value)
        enabled = True

    # 鼠标按钮按固定协议顺序写回，键盘使用稳定字典序，减少 JSONL 无意义 diff。
    if field == "mouse_buttons_down":
        input_state[field] = sorted(current, key=lambda item: MOUSE_BUTTON_ORDER.get(item, 999))
    else:
        input_state[field] = sorted(current)
    # 调用方使用 target_index 提交单行 patch，并用 enabled 更新状态提示。
    return target_index, enabled


def patch_recording_steps(
        session_dir: str | Path,
        replacements: Mapping[int, Mapping[str, Any]],
        *,
        expected_file_version: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """流式替换少量 step，不在内存中复制完整录制时间轴。"""

    # 空 replacement 不需要触发一次完整 JSONL 文件事务。
    if not replacements:
        return None

    # normalized_replacements 冻结整数下标和 dict 快照，后台写入不再读取 UI 可变状态。
    normalized_replacements = {
        int(step_index): copy.deepcopy(dict(payload))
        for step_index, payload in replacements.items()
    }

    # step 下标不能为负，且 replacement 自身的 step_index 必须与目标行一致。
    for step_index, payload in normalized_replacements.items():
        if step_index < 0:
            raise ValueError("replacement step index cannot be negative")
        if int(payload.get("step_index", -1)) != step_index:
            raise ValueError(f"replacement step_index mismatch: key={step_index} payload={payload.get('step_index')}")

    # ------------------------------- 独占并提交完整 JSONL 事务 -------------------------------
    # 系统文件锁一直持有到原子 replace 完成，录制进程不能在长文件复制期间插入新 step。
    root = Path(session_dir)
    try:
        with recording_output_lock(root, kind="guipilot-session-step-editor"):
            # expected_file_version 来自审核快照；比较必须位于目录锁内，避免检查与 replace 之间出现竞态。
            if expected_file_version is not None:
                current_file_version = recording_steps_file_version(root)
                normalized_expected_version = (
                    int(expected_file_version[0]),
                    int(expected_file_version[1]),
                )
                if current_file_version != normalized_expected_version:
                    raise RuntimeError(
                        "录制时间轴已被其它窗口修改，请重新载入后再保存："
                        f"{root}"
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
    steps_path = root / "steps.jsonl"
    temp_path = root / ".steps.jsonl.patch.tmp"
    replaced_indices: set[int] = set()

    # expected_step_index/previous_timestamp_ms 在重写过程中校验最终输出时间轴，而不只检查 replacement 的下标。
    expected_step_index = 0
    previous_timestamp_ms: int | None = None

    try:
        # source/target 同时逐行处理，内存只保留当前行和少量 replacement。
        with (
            steps_path.open("r", encoding="utf-8") as source,
            temp_path.open("w", encoding="utf-8", newline="\n") as target,
        ):
            for line_number, raw_line in enumerate(source, start=1):
                # 录制器不生成空行；保留人工加入的空行，避免无关格式变动。
                if not raw_line.strip():
                    target.write(raw_line)
                    continue

                # 解析原行以取得真实 step_index，不能假设物理行号等于 step 下标。
                try:
                    original_payload = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{steps_path}:{line_number}: corrupt JSONL step") from exc

                if not isinstance(original_payload, Mapping):
                    raise ValueError(f"{steps_path}:{line_number}: step must be a JSON object")

                # 原始 step_index 只用于查找 replacement；完整类型和连续性由统一 schema 校验器负责。
                raw_step_index = original_payload.get("step_index")
                step_index = (
                    int(raw_step_index)
                    if isinstance(raw_step_index, int) and not isinstance(raw_step_index, bool)
                    else -1
                )
                replacement = normalized_replacements.get(step_index)

                # output_payload 是当前行最终会进入正式文件的内容，替换行和原始行必须遵守完全相同的协议。
                output_payload = original_payload if replacement is None else replacement
                previous_timestamp_ms, _dt_ms = validate_recording_step_payload(
                    output_payload,
                    output_dir=root,
                    expected_step_index=expected_step_index,
                    previous_timestamp_ms=previous_timestamp_ms,
                    source=f"{steps_path}:{line_number}",
                )
                expected_step_index += 1

                if replacement is None:
                    # 未修改行原样复制，避免重新序列化整个文件。
                    target.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                    continue

                # 修改行使用稳定 key 顺序重新编码，并记录已经命中的 replacement。
                target.write(json.dumps(replacement, ensure_ascii=False, sort_keys=True) + "\n")
                replaced_indices.add(step_index)

        # replacement 指向不存在 step 时拒绝 replace，原 steps.jsonl 保持不变。
        missing_indices = sorted(set(normalized_replacements) - replaced_indices)
        if missing_indices:
            raise IndexError(f"replacement steps do not exist: {missing_indices}")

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

    # 先弹出同 session 的新修改，避免 OrderedDict.update 整体覆盖失败批次。
    newer_replacements = pending.pop(session_dir, {})

    # failed 提供基础快照；相同步骤若又被编辑，以用户更晚产生的内容为准。
    merged_replacements = {
        int(step_index): dict(payload)
        for step_index, payload in failed_replacements.items()
    }
    merged_replacements.update(newer_replacements)

    # 失败 session 回到队首，修复后重试时优先完成最早尚未持久化的会话。
    retry_queue: OrderedDict[Path, dict[int, dict[str, Any]]] = OrderedDict()
    retry_queue[session_dir] = merged_replacements
    retry_queue.update(pending)
    return retry_queue


def recording_steps_file_version(session_dir: str | Path) -> tuple[int, int]:
    """返回 steps.jsonl 的大小和纳秒修改时间，用于约束恢复文件应用对象。"""

    # size 捕获追加和截断，mtime_ns 捕获同尺寸原子替换。
    stat = (Path(session_dir) / "steps.jsonl").stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def save_pending_step_edits_recovery(
        session_dir: str | Path,
        replacements: Mapping[int, Mapping[str, Any]],
        *,
        expected_file_version: tuple[int, int] | None = None,
) -> Path:
    """原子保存关闭阶段未能写入 steps.jsonl 的逐帧修改。"""

    # recovery 与 session 放在同一目录，用户移动完整录制目录时不会丢失待恢复标注。
    root = Path(session_dir)
    recovery_path = root / PENDING_STEP_EDITS_RECOVERY_NAME
    temp_path = recovery_path.with_suffix(recovery_path.suffix + ".tmp")
    # 正常关闭失败路径必须沿用编辑快照版本；默认读取当前版本只供无并发上下文的独立调用。
    size, mtime_ns = (
        recording_steps_file_version(root)
        if expected_file_version is None
        else (int(expected_file_version[0]), int(expected_file_version[1]))
    )

    # replacements 使用字符串 key 写 JSON；每个 payload 仍保留自己的 step_index 供恢复时交叉校验。
    payload = {
        "schema": "guipilot.pending_step_edits",
        "version": 1,
        "steps_file_size": size,
        "steps_file_mtime_ns": mtime_ns,
        "replacements": {
            str(int(step_index)): dict(step_payload)
            for step_index, step_payload in replacements.items()
        },
    }

    try:
        # 同目录临时文件完整落盘后再 replace，关闭中断也不会留下半份恢复数据。
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(recovery_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return recovery_path


def restore_pending_step_edits(session_dir: str | Path) -> bool:
    """存在恢复 sidecar 时，在载入会话前验证文件版本并应用修改。"""

    root = Path(session_dir)
    recovery_path = root / PENDING_STEP_EDITS_RECOVERY_NAME
    if not recovery_path.exists():
        return False

    # 恢复文件必须是当前版本 object，未知版本不能猜测解释后覆盖录制数据。
    payload = json.loads(recovery_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"录制标注恢复文件不是 JSON 对象：{recovery_path}")
    if payload.get("schema") != "guipilot.pending_step_edits" or int(payload.get("version", -1)) != 1:
        raise ValueError(f"不支持的录制标注恢复文件：{recovery_path}")

    # 原 JSONL 在关闭后被其它进程修改时拒绝自动覆盖，保留 sidecar 供人工处理。
    expected_version = (
        int(payload.get("steps_file_size", -1)),
        int(payload.get("steps_file_mtime_ns", -1)),
    )

    raw_replacements = payload.get("replacements")
    if not isinstance(raw_replacements, Mapping) or not raw_replacements:
        raise ValueError(f"录制标注恢复文件没有有效 replacements：{recovery_path}")

    # replacements 在获取锁前完成结构冻结；正式 step schema 仍由流式重写函数逐行校验。
    replacements = {
        int(step_index): dict(step_payload)
        for step_index, step_payload in raw_replacements.items()
        if isinstance(step_payload, Mapping)
    }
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

            patch_recording_steps_under_lock(root, replacements)
    except RecordingDirectoryLockedError as exc:
        raise RuntimeError(f"录制目录正在写入，停止录制后再恢复：{root}") from exc

    # JSONL 成功提交后才能删除 sidecar；失败时文件保留供下一次重试。
    recovery_path.unlink()
    return True


def step_has_press_edge_target(steps: Sequence[Mapping[str, Any]], index: int) -> bool:
    # 最后一帧或越界位置没有 target snapshot，不可能形成新的按下边缘。
    if index < 0 or index + 1 >= len(steps):
        return False

    # current/target 分别是 transition 两端保持态。
    current_state = steps[index]["input_state"]
    target_state = steps[index + 1]["input_state"]

    # set 差分只检测新增按下；保持和释放不会被“下一输入按下”导航选中。
    current_keys = set(current_state.get("keys_down", ()))
    target_keys = set(target_state.get("keys_down", ()))
    current_buttons = set(current_state.get("mouse_buttons_down", ()))
    target_buttons = set(target_state.get("mouse_buttons_down", ()))
    return bool((target_keys - current_keys) or (target_buttons - current_buttons))


def step_is_input_down_navigation_target(steps: Sequence[Mapping[str, Any]], index: int) -> bool:
    # 越界位置既不是 observation，也不能形成 press transition。
    if index < 0 or index >= len(steps):
        return False

    if index == 0:
        # Raw Input 注册前已经按住的输入会被播种到首帧；即使下一帧没有新 press，它仍是有效导航目标。
        initial_state = steps[0]["input_state"]
        if initial_state.get("keys_down", ()) or initial_state.get("mouse_buttons_down", ()):
            return True

    # 普通帧只有在它的下一 snapshot 新增键盘键或鼠标按钮时才是“按下帧”。
    return step_has_press_edge_target(steps, index)


def input_down_step_indices(steps: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    # 一次线性扫描同时收集首帧初始按住态和后续 press edge；结果天然按时间顺序排列。
    return tuple(
        step_index
        for step_index in range(len(steps))
        if step_is_input_down_navigation_target(steps, step_index)
    )


def gallery_cache_is_stale(source_path: Path, cache_path: Path) -> bool:
    # 缓存尚不存在时必须生成。
    if not cache_path.exists():
        return True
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
    # 邻帧索引清空后，调用方不会继续为本轮预载创建高分辨率 PhotoImage。
    player_preload_queue.clear()

    # 播放器 LRU 持有已经解码的 Tcl 图片；全部释放可快速降低长帧序列的常驻内存。
    player_photo_cache.clear()

    # gallery_photos 是当前画布可见图片强引用，gallery_photo_cache 是跨滚动复用的 LRU。
    gallery_photos.clear()
    gallery_photo_cache.clear()


def gallery_keyframe_index_for_step(keyframes: Sequence[int], step_index: int) -> int | None:
    # 空画廊没有可同步的卡片。
    if not keyframes:
        return None

    # bisect_left 在已排序关键帧中定位目标右侧第一个候选。
    target = int(step_index)
    position = bisect_left(keyframes, target)

    # 目标落在两端之外时固定选择首/尾卡片。
    if position <= 0:
        return 0
    if position >= len(keyframes):
        return len(keyframes) - 1
    previous_index = position - 1
    previous_step = int(keyframes[previous_index])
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
) -> list[int]:
    """选择画廊需要展示的周期帧和真实语义/输入关键帧。"""

    # interval_ms 控制普通缓冲帧的周期抽样，必须至少覆盖 1 毫秒。
    if interval_ms <= 0:
        raise ValueError("gallery keyframe interval_ms must be positive")

    # 空时间轴没有可展示帧。
    if not steps:
        return []

    # selected 使用集合合并周期帧、任务边界、意图帧和输入边缘，避免同一帧重复出现。
    selected: set[int] = {0, len(steps) - 1}

    # ------------------------------- 周期抽样普通帧 -------------------------------
    # 第一帧已经强制保留；后续阈值从第一帧时间戳向后推进。
    next_periodic_timestamp = int(steps[0]["timestamp_ms"]) + int(interval_ms)

    for step_position, step in enumerate(steps[1:], start=1):
        # timestamp_ms 是录制时间轴上的单调毫秒坐标。
        timestamp_ms = int(step["timestamp_ms"])

        # 达到周期阈值时保留当前帧，并从当前实际时间重新计算下一阈值。
        if timestamp_ms >= next_periodic_timestamp:
            selected.add(step_position)
            next_periodic_timestamp = timestamp_ms + int(interval_ms)

    # ------------------------------- 强制保留任务边界 -------------------------------
    task_segments = session.get("task_segments", ())
    if isinstance(task_segments, Sequence) and not isinstance(task_segments, (str, bytes)):
        for segment in task_segments:
            # 已验证 session 中 task segment 必须是 object；这里保持纯函数对测试输入的容错。
            if not isinstance(segment, Mapping):
                continue

            # start_step 对应新任务 user message 生效的第一帧。
            start_step = segment.get("start_step")
            if isinstance(start_step, int) and not isinstance(start_step, bool) and 0 <= start_step < len(steps):
                selected.add(int(start_step))

            # end_step 使用左闭右开语义，因此任务最后一帧是 end_step - 1。
            end_step = segment.get("end_step")
            if isinstance(end_step, int) and not isinstance(end_step, bool) and 0 < end_step <= len(steps):
                selected.add(int(end_step) - 1)

    # ------------------------------- 强制保留人工意图帧 -------------------------------
    intent_overrides = session.get("frame_intent_overrides", {})
    if isinstance(intent_overrides, Mapping):
        for raw_step_index, override in intent_overrides.items():
            # 只有非空 text intention 才是语义关键帧；显式空意图不提升画廊优先级。
            if not isinstance(override, Mapping):
                continue
            if override.get("mode") != "text" or not str(override.get("text", "")).strip():
                continue

            try:
                step_index = int(raw_step_index)
            except (TypeError, ValueError):
                continue
            if 0 <= step_index < len(steps):
                selected.add(step_index)

    # ------------------------------- 强制保留输入动作边缘 -------------------------------
    for step_position, (current, target) in enumerate(zip(steps, steps[1:])):
        # current -> target 是训练中的一个 action transition；关键帧应落在发出动作前的 current observation。
        current_state = current["input_state"]
        target_state = target["input_state"]
        current_keys = set(current_state.get("keys_down", ()))
        target_keys = set(target_state.get("keys_down", ()))
        current_buttons = set(current_state.get("mouse_buttons_down", ()))
        target_buttons = set(target_state.get("mouse_buttons_down", ()))

        # 任意键盘/鼠标按钮按下或释放都属于执行边缘。
        state_edge = current_keys != target_keys or current_buttons != target_buttons

        # target snapshot 保存 current -> target 区间累计的滚轮格数。
        wheel_delta = target_state.get("wheel_delta", {})
        wheel_edge = isinstance(wheel_delta, Mapping) and (
                int(wheel_delta.get("dx", 0)) != 0 or int(wheel_delta.get("dy", 0)) != 0
        )

        # 两端都保持鼠标按钮且坐标发生变化时，当前 transition 是拖拽轨迹关键帧。
        current_cursor = current_state.get("cursor", {})
        target_cursor = target_state.get("cursor", {})
        held_buttons = current_buttons & target_buttons
        drag_edge = bool(held_buttons) and isinstance(current_cursor, Mapping) and isinstance(target_cursor,
                                                                                              Mapping) and (
                            int(current_cursor.get("x", 0)) != int(target_cursor.get("x", 0))
                            or int(current_cursor.get("y", 0)) != int(target_cursor.get("y", 0))
                    )

        if state_edge or wheel_edge or drag_edge:
            selected.add(step_position)

    # 排序后返回真实 step 位置；录制 schema 保证 step_index 与位置连续一致。
    return sorted(selected)


def build_launch_config_from_values(values: Mapping[str, Any]) -> RecorderLaunchConfig:
    # max_steps 为空表示持续录制，直到控制窗发送 finish。
    raw_steps = values.get("max_steps", "")

    # 空字符串经 Path 转换会变成当前目录，必须在转换前明确拒绝。
    raw_output_dir = str(values.get("output_dir", "")).strip()
    if not raw_output_dir:
        raise ValueError("output directory cannot be empty")

    # overwrite 来自 Tk BooleanVar，必须是真正的 bool；字符串 "false" 不能按 Python 真值误判为覆盖模式。
    overwrite = values.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    # config 是 UI 字符串到强类型生产配置的唯一转换点。
    config = RecorderLaunchConfig(
        output_dir=Path(raw_output_dir),
        max_steps=None if raw_steps in (None, "") else int(raw_steps),
        input_poll_ms=int(values["input_poll_ms"]),
        control_file=None if not values.get("control_file") else Path(str(values["control_file"])),
        task=str(values.get("task", "")).strip(),
        overwrite=overwrite,
    )

    # 在 Tk 主线程同步报告错误，不能等隐藏窗口后再由 record_session 子进程失败。
    validate_recorder_launch_config(config)
    return config


def run_desktop_app(args: argparse.Namespace) -> None:
    # ------------------------------- 桌面应用构造顺序 -------------------------------
    # 本函数先声明仅供桌面端使用的绘图工具、控件和窗口类，最后才创建 Tk 根窗口并进入事件循环。
    # 这种局部定义让命令行工具和测试导入本模块时不会提前加载 Tk/Pillow，也不会产生任何窗口副作用。

    # 必须在创建首个 Tk 窗口前设置 DPI awareness，否则选框可能使用逻辑像素而截图使用物理像素。
    if not configure_windows_dpi_awareness():
        raise RuntimeError("无法启用 Windows DPI 感知，录制选框与屏幕坐标可能错位")

    # ------------------------------- 加载桌面 GUI 依赖 -------------------------------
    # Tk 提供窗口、布局和事件循环；Pillow 负责审核页截图解码以及 Tk PhotoImage 转换。
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    from PIL import Image, ImageTk

    # ------------------------------- 基础绘图与布局工具 -------------------------------
    # 这些轻量工具统一 Canvas 可绘制尺寸、父容器底色、圆角图形和按需显示的滚动条。
    # 后续自定义控件只组合这些基础能力，不各自重复处理 Tk 边框与背景差异。

    def widget_background(widget, fallback: str = "#FFFFFF") -> str:
        # 自定义 Canvas 控件需要继承父容器底色，圆角之外才不会露出不一致的矩形背景。
        try:
            # cget 兼容 Tk/ttk 大多数容器；返回空值时继续使用明确的后备色。
            value = widget.cget("background")
            if value:
                return str(value)
        except Exception:
            # 某些 ttk 控件不暴露 background 配置项，此处只做视觉降级。
            pass
        return fallback

    def canvas_drawable_size(canvas) -> tuple[int, int]:
        # winfo_width/height 包含 Canvas 的焦点描边和边框；绘图坐标只覆盖其内部内容区。
        chrome = int(float(canvas.cget("highlightthickness"))) + int(float(canvas.cget("borderwidth")))
        return (
            max(2, int(canvas.winfo_width()) - chrome * 2),
            max(2, int(canvas.winfo_height()) - chrome * 2),
        )

    class AutoHideScrollbar(tk.Scrollbar):
        """仅在对应视图没有完整显示内容时占用布局宽度。"""

        def __init__(self, parent, **kwargs):
            super().__init__(parent, **kwargs)

            # _pack_options 保存调用方的原始布局参数，内容再次溢出时按相同位置恢复。
            self._pack_options: dict[str, Any] | None = None

        def pack(self, cnf=None, **kwargs):
            # Tk 支持 pack(dict, **kwargs)；统一成一个副本，避免后续显隐修改调用方对象。
            options: dict[str, Any] = {}
            if cnf:
                options.update(dict(cnf))
            options.update(kwargs)
            self._pack_options = options
            return super().pack(**options)

        def set(self, first, last) -> None:
            # yview=(0, 1) 表示全部内容已显示，此时隐藏无意义的滚动槽并归还横向空间。
            fully_visible = float(first) <= 0.0 and float(last) >= 1.0
            if self._pack_options is not None:
                if fully_visible and self.winfo_manager():
                    super().pack_forget()
                elif not fully_visible and not self.winfo_manager():
                    super().pack(**self._pack_options)

            # 仍由原生 Scrollbar 更新滑块范围。
            super().set(first, last)

    def draw_round_rect(
            canvas,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            radius: int,
            *,
            fill: str,
            outline: str = "",
            tags: str | tuple[str, ...] = "",
    ) -> None:
        # radius 同时受宽高一半约束，避免窄控件产生反向矩形或越界圆弧。
        radius = max(1, min(radius, max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)))

        # 两个相交矩形填充圆角矩形中部。
        canvas.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill=fill, outline="", tags=tags)
        canvas.create_rectangle(x1, y1 + radius, x2, y2 - radius, fill=fill, outline="", tags=tags)

        # 四个 90 度实心圆弧补齐四角。
        canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, fill=fill, outline="",
                          tags=tags)
        canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, fill=fill, outline="",
                          tags=tags)
        canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, fill=fill, outline="",
                          tags=tags)
        canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, fill=fill, outline="",
                          tags=tags)
        if outline:
            # outline 非空时分别绘制四条边和四段圆弧，Canvas 原生矩形边框无法匹配自定义圆角。
            canvas.create_line(x1 + radius, y1, x2 - radius, y1, fill=outline, tags=tags)
            canvas.create_line(x2, y1 + radius, x2, y2 - radius, fill=outline, tags=tags)
            canvas.create_line(x1 + radius, y2, x2 - radius, y2, fill=outline, tags=tags)
            canvas.create_line(x1, y1 + radius, x1, y2 - radius, fill=outline, tags=tags)
            canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, outline=outline,
                              style=tk.ARC, tags=tags)
            canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, outline=outline,
                              style=tk.ARC, tags=tags)
            canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, outline=outline,
                              style=tk.ARC, tags=tags)
            canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, outline=outline,
                              style=tk.ARC, tags=tags)

    # ------------------------------- 统一表单控件 -------------------------------
    # Button、Entry 和 Dropdown 使用同一套圆角、焦点及悬停规范；内部仍保留原生文本输入和菜单行为。
    # 页面构造代码只负责传入状态与回调，不再关心每个控件的 Canvas 绘制细节。

    class RoundedButton(tk.Canvas):
        def __init__(self, parent, text: str, command, *, primary: bool):
            # 保存按钮命令和可变显示文本；Canvas 重绘时不会依赖 Tk Button 的内部状态。
            self._command = command
            self._text = text

            # normal/active/pressed 分别对应静止、悬停和按下背景色。
            self._normal_fill = "#2176D2" if primary else "#FFFFFF"
            self._active_fill = "#1D67B8" if primary else "#F2F6FB"
            self._pressed_fill = "#185AA4" if primary else "#E8EEF7"

            # active_text_fill 允许调用方像标准 Tk Button 一样单独设置悬停文字色。
            self._text_fill = "#FFFFFF" if primary else "#0F172A"
            self._active_text_fill = self._text_fill
            self._outline = "#2176D2" if primary else "#CBD5E1"

            # state/hovered/pressed 是绘制和事件处理共享的轻量交互状态。
            self._state = tk.NORMAL
            self._hovered = False
            self._pressed = False

            # Canvas 背景跟随父容器，按钮圆角之外不会出现异色矩形。
            bg = widget_background(parent)
            width = max(72, min(240, len(text) * 14 + 34))
            super().__init__(
                parent,
                width=width,
                height=32,
                background=bg,
                # Canvas 自定义按钮仍参与标准 Tab 焦点链，并使用系统焦点框提供可见反馈。
                takefocus=1,
                highlightthickness=2,
                highlightbackground=bg,
                highlightcolor="#0B5CAD",
                bd=0,
                cursor="hand2",
            )
            self.bind("<Configure>", lambda _event: self._redraw())
            self.bind("<Enter>", self._on_enter)
            self.bind("<Leave>", self._on_leave)
            self.bind("<ButtonPress-1>", self._on_press)
            self.bind("<ButtonRelease-1>", self._on_release)
            self.bind("<KeyPress-space>", self._on_space_press)
            self.bind("<KeyRelease-space>", self._on_space_release)
            self.bind("<Return>", self._on_return)
            self.bind("<FocusOut>", self._on_focus_out)
            self._redraw()

        def configure(self, cnf=None, **kwargs):
            # 兼容标准 Tk configure 查询和字典调用形式，现有页面无需区分自定义控件。
            if cnf is not None:
                if isinstance(cnf, str):
                    return super().configure(cnf)
                kwargs.update(cnf)

            # custom 列出由 Canvas 自己维护、不能直接传给底层 Canvas 的 Button 风格参数。
            custom = {
                "text",
                "background",
                "activebackground",
                "foreground",
                "activeforeground",
                "highlightbackground",
                "highlightcolor",
                "state",
            }
            for key in list(kwargs):
                value = kwargs[key]
                if key not in custom:
                    continue
                kwargs.pop(key)
                if key == "text":
                    self._text = str(value)
                elif key == "background":
                    self._normal_fill = str(value)
                elif key == "activebackground":
                    self._active_fill = str(value)
                elif key == "foreground":
                    self._text_fill = str(value)
                elif key == "activeforeground":
                    self._active_text_fill = str(value)
                elif key in {"highlightbackground", "highlightcolor"}:
                    self._outline = str(value)
                elif key == "state":
                    self._state = str(value)
                    # 禁用按钮不应继续停留在键盘焦点链，也不能保留按下视觉状态。
                    self._pressed = False
                    super().configure(
                        takefocus=0 if self._state == tk.DISABLED else 1,
                        cursor="arrow" if self._state == tk.DISABLED else "hand2",
                    )
            if kwargs:
                super().configure(**kwargs)
            self._redraw()

        config = configure

        def cget(self, key):
            # text/state 由 RoundedButton 自己维护，其它配置继续委托给底层 Canvas。
            if key == "text":
                return self._text
            if key == "state":
                return self._state
            return super().cget(key)

        def _current_fill(self) -> str:
            # 状态优先级为 disabled > pressed > hovered > normal，与标准桌面按钮一致。
            if self._state == tk.DISABLED:
                return "#E5EAF1"
            if self._pressed:
                return self._pressed_fill
            if self._hovered:
                return self._active_fill
            return self._normal_fill

        def _redraw(self) -> None:
            # 每次状态或尺寸改变都完整重绘少量矢量项，避免维护易错的 Canvas item 分支。
            self.delete("all")
            width, height = canvas_drawable_size(self)

            # 禁用态优先使用固定灰色；可用按钮悬停/按下时使用 activeforeground。
            if self._state == tk.DISABLED:
                text_fill = "#94A3B8"
            elif self._hovered or self._pressed:
                text_fill = self._active_text_fill
            else:
                text_fill = self._text_fill
            outline = "#CBD5E1" if self._state == tk.DISABLED else self._outline
            draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill=self._current_fill(), outline=outline,
                            tags="button")
            self.create_text(
                width // 2,
                height // 2,
                text=self._text,
                fill=text_fill,
                font=("Microsoft YaHei UI", 10),
                width=max(20, width - 14),
            )

        def _on_enter(self, _event) -> None:
            # 指针进入时切换 hover 配色，不改变按钮按下状态。
            self._hovered = True
            self._redraw()

        def _on_leave(self, _event) -> None:
            # 指针离开同时取消 pressed，防止在按钮外释放仍触发命令。
            self._hovered = False
            self._pressed = False
            self._redraw()

        def _on_press(self, _event) -> None:
            # 禁用按钮不取得焦点，也不进入 pressed 视觉状态。
            if self._state == tk.DISABLED:
                return
            # 鼠标点击同时取得键盘焦点，后续可直接使用空格或回车重复执行。
            self.focus_set()
            self._pressed = True
            self._redraw()

        def _on_release(self, event) -> None:
            # disabled 按钮完全忽略释放事件。
            if self._state == tk.DISABLED:
                return

            # 只有在本控件内按下并仍在边界内释放，才执行一次 command。
            was_pressed = self._pressed
            self._pressed = False
            self._redraw()
            if was_pressed and 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
                self._command()

        def _on_space_press(self, _event) -> str:
            # 空格按下先显示 pressed 状态，命令只在释放时触发一次。
            if self._state != tk.DISABLED:
                self._pressed = True
                self._redraw()
            return "break"

        def _on_space_release(self, _event) -> str:
            # 焦点仍在按钮且确实经历过按下时，空格释放等价于鼠标完整点击。
            should_invoke = self._state != tk.DISABLED and self._pressed
            self._pressed = False
            self._redraw()
            if should_invoke:
                self._command()
            return "break"

        def _on_return(self, _event) -> str:
            # 回车遵循桌面按钮惯例直接执行当前命令。
            if self._state != tk.DISABLED:
                self._command()
            return "break"

        def _on_focus_out(self, _event) -> None:
            # 使用键盘按住空格后切走焦点时取消 pressed，不能在下次聚焦时误触发。
            if self._pressed:
                self._pressed = False
                self._redraw()

    class RoundedEntry(tk.Canvas):
        def __init__(self, parent, var):
            # Canvas 负责圆角边框，内部原生 Entry 负责文本编辑、选择和输入法行为。
            bg = widget_background(parent)
            super().__init__(parent, height=34, background=bg, highlightthickness=0, bd=0)

            # outline 根据内部 Entry 焦点状态切换。
            self._outline = "#CBD5E1"
            self.configure(height=32)

            # textvariable 直接连接外部 Tk Variable，页面读取时不需要额外同步。
            self.entry = tk.Entry(
                self,
                textvariable=var,
                relief=tk.FLAT,
                borderwidth=0,
                highlightthickness=0,
                background="#FFFFFF",
                foreground="#0F172A",
                insertbackground="#0F172A",
                font=("Microsoft YaHei UI", 10),
            )

            # _window 是 Canvas 内嵌窗口 item，resize 时只调整它而不重建 Entry。
            self._window = self.create_window(11, 6, anchor=tk.NW, window=self.entry)

            # 点击圆角空白区域也把焦点交给真正的 Entry。
            self.bind("<Configure>", self._redraw)
            self.bind("<Button-1>", lambda _event: self.entry.focus_set())
            self.entry.bind("<FocusIn>", lambda _event: self._set_focus(True))
            self.entry.bind("<FocusOut>", lambda _event: self._set_focus(False))
            self._redraw()

        def _set_focus(self, focused: bool) -> None:
            # 聚焦时使用浅蓝描边，离焦恢复中性边框。
            self._outline = "#7BA7D9" if focused else "#CBD5E1"
            self._redraw()

        def _redraw(self, _event=None) -> None:
            # 只删除背景 item，不能删除仍承载 Entry 的 Canvas window item。
            super().delete("entry_bg")
            width = max(2, self.winfo_width())
            height = max(2, self.winfo_height())

            # 新背景降到内嵌 Entry 下方，再按最终尺寸更新可编辑区域。
            draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill="#FFFFFF", outline=self._outline,
                            tags="entry_bg")
            self.tag_lower("entry_bg")
            self.itemconfigure(self._window, width=max(1, width - 22), height=max(1, height - 12))

        def get(self):
            # 暴露与标准 Entry 相同的读取接口，调用方无需知道内部组合结构。
            return self.entry.get()

        def delete(self, *args):
            # 删除范围参数原样转发给内部 Entry。
            return self.entry.delete(*args)

        def insert(self, *args):
            # 插入位置和文本参数原样转发给内部 Entry。
            return self.entry.insert(*args)

    class RoundedDropdown(tk.Canvas):
        def __init__(self, parent, var, *, choices: Sequence[str], command=None):
            # var 是当前选项的唯一状态源；choices 在构造时冻结，菜单生命周期内不动态变化。
            self._var = var
            self._choices = tuple(str(choice) for choice in choices)
            self._command = command
            self._hovered = False

            # Menu 作为父容器子资源创建，主窗口销毁时由 Tk 一并回收。
            self._menu = tk.Menu(parent, tearoff=0, borderwidth=0, activeborderwidth=0)
            for choice in self._choices:
                # 默认参数冻结当前 choice，避免 lambda 晚绑定后所有菜单项都选择最后一项。
                self._menu.add_command(label=choice, command=lambda value=choice: self._select(value))
            bg = widget_background(parent)
            super().__init__(
                parent,
                width=74,
                height=32,
                background=bg,
                # 自定义下拉框保留原外观，同时加入标准键盘焦点链。
                takefocus=1,
                highlightthickness=2,
                highlightbackground=bg,
                highlightcolor="#0B5CAD",
                bd=0,
                cursor="hand2",
            )
            self.bind("<Configure>", lambda _event: self._redraw())
            self.bind("<Enter>", self._on_enter)
            self.bind("<Leave>", self._on_leave)
            self.bind("<Button-1>", self._show_menu)
            self.bind("<Return>", self._show_menu)
            self.bind("<space>", self._show_menu)
            self.bind("<Down>", self._show_menu)
            try:
                # 外部直接修改 StringVar 时同步重绘当前文本。
                self._var.trace_add("write", lambda *_args: self._redraw())
            except Exception:
                # 极旧 Tk 不支持 trace_add 时，菜单选择路径仍会主动重绘。
                pass
            self._redraw()

        def _select(self, value: str) -> None:
            # 先提交变量和视觉状态，再通知页面执行依赖该新值的逻辑。
            self._var.set(value)
            self._redraw()
            if self._command is not None:
                self._command()

        def _show_menu(self, _event=None) -> str:
            # 鼠标或键盘打开菜单时先保留焦点，菜单关闭后 Tab 顺序仍从当前控件继续。
            self.focus_set()
            self._menu.post(self.winfo_rootx(), self.winfo_rooty() + self.winfo_height() + 2)
            self._menu.focus_set()
            return "break"

        def _on_enter(self, _event=None) -> None:
            # hover 只改变边框和底色，不自动打开菜单。
            self._hovered = True
            self._redraw()

        def _on_leave(self, _event=None) -> None:
            # 指针离开恢复静止外观。
            self._hovered = False
            self._redraw()

        def _redraw(self) -> None:
            # 下拉框只有背景、当前文本和箭头三个视觉组成，状态变化时完整重绘成本固定。
            self.delete("all")
            width, height = canvas_drawable_size(self)
            outline = "#9DB5D3" if self._hovered else "#CBD5E1"
            fill = "#F7FAFE" if self._hovered else "#FFFFFF"
            draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill=fill, outline=outline, tags="dropdown")
            self.create_text(
                13,
                height // 2,
                anchor=tk.W,
                text=str(self._var.get()),
                fill="#0F172A",
                font=("Microsoft YaHei UI", 10),
            )
            cx = width - 15
            cy = height // 2 + 1

            # 小三角使用熟悉的下拉符号，不额外占用文字空间。
            self.create_polygon(cx - 4, cy - 2, cx + 4, cy - 2, cx, cy + 3, fill="#5B6B82", outline="")

    # ------------------------------- 透明桌面取框窗口 -------------------------------
    # 该顶层窗口直接工作在虚拟桌面物理坐标中，负责新建、移动、缩放和边缘吸附录制区域。
    # 完成后只向主应用回传最终矩形；取消时不修改已经保存的录制坐标。

    class DesktopRegionSelector:
        """覆盖虚拟桌面的透明取框层，直接编辑物理像素捕获区域。"""

        minimum_width = 120
        minimum_height = 80
        snap_threshold = 12

        def __init__(
                self,
                app,
                *,
                desktop_bounds: tuple[int, int, int, int],
                initial_rectangle: tuple[int, int, int, int],
                monitor_rectangles: Sequence[tuple[int, int, int, int]],
                window_rectangles: Sequence[tuple[int, int, int, int]],
                on_complete: Callable[[tuple[int, int, int, int] | None], None],
        ) -> None:
            # ------------------------------- 固定桌面坐标与吸附目标 -------------------------------
            self.app = app
            self.tk = app.tk
            self.desktop_bounds = tuple(int(value) for value in desktop_bounds)
            self.monitor_rectangles = tuple(
                tuple(int(value) for value in rectangle)
                for rectangle in monitor_rectangles
            )
            self.window_rectangles = tuple(
                tuple(int(value) for value in rectangle)
                for rectangle in window_rectangles
            )
            self.snap_rectangles = tuple(
                dict.fromkeys(
                    (
                        self.desktop_bounds,
                        *self.monitor_rectangles,
                        *self.window_rectangles,
                    )
                )
            )
            self.rectangle = clamp_desktop_rectangle(
                initial_rectangle,
                self.desktop_bounds,
                minimum_width=self.minimum_width,
                minimum_height=self.minimum_height,
            )
            self.on_complete = on_complete

            # drag_mode 是 move/new 或八向 resize 名称；drag_start_* 固定本次按下快照。
            self.drag_mode: str | None = None
            self.drag_origin: tuple[int, int] | None = None
            self.drag_start_rectangle: tuple[int, int, int, int] | None = None
            self.guide_x: tuple[int, ...] = ()
            self.guide_y: tuple[int, ...] = ()
            self.closed = False

            # ------------------------------- 创建透明虚拟桌面顶层 -------------------------------
            left, top, right, bottom = self.desktop_bounds
            width = right - left
            height = bottom - top
            self.transparent_color = "#010203"

            # 颜色键透明像素会把鼠标事件穿透到底层应用；1% 不透明输入层位于视觉层之下，专门接收这些事件。
            self.input_window = self.tk.Toplevel(app.root)
            self.input_window.withdraw()
            self.input_window.overrideredirect(True)
            self.input_window.configure(background="#000000")
            self.input_window.geometry(f"{width}x{height}{left:+d}{top:+d}")
            self.input_window.attributes("-topmost", True)
            self.input_window.wm_attributes("-alpha", 0.01)
            self.input_canvas = self.tk.Canvas(
                self.input_window,
                background="#000000",
                highlightthickness=0,
                borderwidth=0,
                cursor="crosshair",
            )
            self.input_canvas.pack(fill=self.tk.BOTH, expand=True)

            self.window = self.tk.Toplevel(app.root)
            self.window.withdraw()
            self.window.overrideredirect(True)
            self.window.configure(background=self.transparent_color)
            self.window.geometry(f"{width}x{height}{left:+d}{top:+d}")
            self.window.attributes("-topmost", True)

            if sys.platform == "win32":
                # 颜色键只移除 Canvas 背景像素；遮罩、边框、控制条仍保持可见。
                self.window.wm_attributes("-transparentcolor", self.transparent_color)
            else:
                # 非 Windows Tk 没有统一颜色键协议，保留可透视桌面的低透明度降级。
                self.window.wm_attributes("-alpha", 0.28)

            self.canvas = self.tk.Canvas(
                self.window,
                background=self.transparent_color,
                highlightthickness=0,
                borderwidth=0,
                cursor="crosshair",
            )
            self.canvas.pack(fill=self.tk.BOTH, expand=True)

            # ------------------------------- 构造浮动确认条 -------------------------------
            self.coordinate_text = self.tk.StringVar()
            self.control_bar = self.tk.Frame(
                self.window,
                background="#FFFFFF",
                highlightthickness=1,
                highlightbackground="#CBD5E1",
                padx=10,
                pady=8,
            )
            self.tk.Label(
                self.control_bar,
                textvariable=self.coordinate_text,
                background="#FFFFFF",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 10),
            ).pack(side=self.tk.LEFT, padx=(2, 18))
            app._record_button(
                self.control_bar,
                "取消",
                self.cancel,
                primary=False,
            ).pack(side=self.tk.LEFT, ipadx=12, ipady=2, padx=(0, 8))
            app._record_button(
                self.control_bar,
                "使用此区域",
                self.confirm,
                primary=True,
            ).pack(side=self.tk.LEFT, ipadx=18, ipady=2)

            # ------------------------------- 绑定取框交互 -------------------------------
            for event_canvas in (self.input_canvas, self.canvas):
                event_canvas.bind("<ButtonPress-1>", self._on_press)
                event_canvas.bind("<B1-Motion>", self._on_drag)
                event_canvas.bind("<ButtonRelease-1>", self._on_release)
                event_canvas.bind("<Motion>", self._on_motion)
            self.canvas.bind("<Configure>", lambda _event: self._render())
            for event_window in (self.input_window, self.window):
                event_window.bind("<Escape>", lambda _event: self.cancel())
                event_window.bind("<Return>", lambda _event: self.confirm())
            self.window.protocol("WM_DELETE_WINDOW", self.cancel)

            self.input_window.deiconify()
            self.input_window.update_idletasks()
            self.window.deiconify()
            self.window.update_idletasks()
            self._render()
            self.window.lift()
            self.window.focus_force()

        def _desktop_point(self, event) -> tuple[int, int]:
            # Canvas 坐标原点对应虚拟桌面左上角，支持位于主屏左侧/上方的负物理坐标。
            desktop_left, desktop_top, desktop_right, desktop_bottom = self.desktop_bounds
            x = max(desktop_left, min(desktop_left + int(event.x), desktop_right))
            y = max(desktop_top, min(desktop_top + int(event.y), desktop_bottom))
            return x, y

        def _local_rectangle(
                self,
                rectangle: tuple[int, int, int, int] | None = None,
        ) -> tuple[int, int, int, int]:
            # 绘图时把物理桌面坐标平移为透明 Canvas 的局部坐标。
            desktop_left, desktop_top, _desktop_right, _desktop_bottom = self.desktop_bounds
            left, top, right, bottom = self.rectangle if rectangle is None else rectangle
            return (
                left - desktop_left,
                top - desktop_top,
                right - desktop_left,
                bottom - desktop_top,
            )

        def _handle_centers(self) -> tuple[tuple[str, int, int], ...]:
            # 八个命中点覆盖四角和四条边中点，行为与常见图像编辑器选区一致。
            left, top, right, bottom = self.rectangle
            middle_x = (left + right) // 2
            middle_y = (top + bottom) // 2
            return (
                ("nw", left, top),
                ("n", middle_x, top),
                ("ne", right, top),
                ("e", right, middle_y),
                ("se", right, bottom),
                ("s", middle_x, bottom),
                ("sw", left, bottom),
                ("w", left, middle_y),
            )

        def _hit_test(self, x: int, y: int) -> str:
            # 先检测精确 handle，再检测选区内部；边角 resize 不会被整体移动抢占。
            for name, handle_x, handle_y in self._handle_centers():
                if abs(x - handle_x) <= 10 and abs(y - handle_y) <= 10:
                    return name
            left, top, right, bottom = self.rectangle
            if left < x < right and top < y < bottom:
                return "move"
            return "new"

        def _set_cursor(self, mode: str) -> None:
            # Tk 的标准 resize cursor 与当前命中边方向保持一致。
            cursor_by_mode = {
                "nw": "size_nw_se",
                "se": "size_nw_se",
                "ne": "size_ne_sw",
                "sw": "size_ne_sw",
                "n": "sb_v_double_arrow",
                "s": "sb_v_double_arrow",
                "e": "sb_h_double_arrow",
                "w": "sb_h_double_arrow",
                "move": "fleur",
                "new": "crosshair",
            }
            try:
                cursor = cursor_by_mode.get(mode, "crosshair")
                self.canvas.configure(cursor=cursor)
                self.input_canvas.configure(cursor=cursor)
            except self.tk.TclError:
                # 少数 Tk 发行版缺少方向 cursor 名称，crosshair 仍能完整操作。
                self.canvas.configure(cursor="crosshair")
                self.input_canvas.configure(cursor="crosshair")

        def _on_motion(self, event) -> None:
            # 拖拽期间 cursor 由已固定的 drag_mode 决定，不能在穿过边界时闪烁切换。
            if self.drag_mode is not None:
                return
            self._set_cursor(self._hit_test(*self._desktop_point(event)))

        def _on_press(self, event) -> None:
            # 本次拖拽固定按下点、起始矩形和命中模式，后续 Motion 只计算相对变化。
            self.window.lift()
            self.window.focus_force()
            point = self._desktop_point(event)
            self.drag_mode = self._hit_test(*point)
            self.drag_origin = point
            self.drag_start_rectangle = self.rectangle
            self.guide_x = ()
            self.guide_y = ()
            self._set_cursor(self.drag_mode)

        def _on_drag(self, event) -> None:
            if (
                    self.drag_mode is None
                    or self.drag_origin is None
                    or self.drag_start_rectangle is None
            ):
                return

            point_x, point_y = self._desktop_point(event)
            origin_x, origin_y = self.drag_origin
            start_left, start_top, start_right, start_bottom = self.drag_start_rectangle
            mode = self.drag_mode

            # ------------------------------- 整体移动并吸附 -------------------------------
            if mode == "move":
                moved = clamp_desktop_rectangle(
                    (
                        start_left + point_x - origin_x,
                        start_top + point_y - origin_y,
                        start_right + point_x - origin_x,
                        start_bottom + point_y - origin_y,
                    ),
                    self.desktop_bounds,
                    minimum_width=start_right - start_left,
                    minimum_height=start_bottom - start_top,
                )
                self.rectangle, self.guide_x, self.guide_y = snap_moved_desktop_rectangle(
                    moved,
                    self.snap_rectangles,
                    self.desktop_bounds,
                    threshold=self.snap_threshold,
                )
                self._render()
                return

            # ------------------------------- 新建或缩放选区 -------------------------------
            if mode == "new":
                horizontal_edge = "e" if point_x >= origin_x else "w"
                vertical_edge = "s" if point_y >= origin_y else "n"
                mode = horizontal_edge + vertical_edge
                if "w" in mode:
                    left = min(point_x, origin_x - self.minimum_width)
                    right = origin_x
                else:
                    left = origin_x
                    right = max(point_x, origin_x + self.minimum_width)
                if "n" in mode:
                    top = min(point_y, origin_y - self.minimum_height)
                    bottom = origin_y
                else:
                    top = origin_y
                    bottom = max(point_y, origin_y + self.minimum_height)
            else:
                left, top, right, bottom = (
                    start_left,
                    start_top,
                    start_right,
                    start_bottom,
                )
                if "w" in mode:
                    left = min(point_x, right - self.minimum_width)
                if "e" in mode:
                    right = max(point_x, left + self.minimum_width)
                if "n" in mode:
                    top = min(point_y, bottom - self.minimum_height)
                if "s" in mode:
                    bottom = max(point_y, top + self.minimum_height)

            resized = clamp_desktop_rectangle(
                (left, top, right, bottom),
                self.desktop_bounds,
                minimum_width=self.minimum_width,
                minimum_height=self.minimum_height,
            )
            self.rectangle, self.guide_x, self.guide_y = snap_desktop_rectangle_edges(
                resized,
                mode,
                self.snap_rectangles,
                threshold=self.snap_threshold,
                minimum_width=self.minimum_width,
                minimum_height=self.minimum_height,
            )
            self._render()

        def _on_release(self, event) -> None:
            if self.drag_mode is None or self.drag_origin is None:
                return

            release_point = self._desktop_point(event)
            moved_distance = max(
                abs(release_point[0] - self.drag_origin[0]),
                abs(release_point[1] - self.drag_origin[1]),
            )

            # 空白处单击会选择该点下最小的可见顶层窗口，省去逐边校准。
            if self.drag_mode == "new" and moved_distance <= 4:
                containing_windows = [
                    rectangle
                    for rectangle in self.window_rectangles
                    if (
                        rectangle[0] <= release_point[0] < rectangle[2]
                        and rectangle[1] <= release_point[1] < rectangle[3]
                    )
                ]
                if containing_windows:
                    self.rectangle = containing_windows[0]

            self.drag_mode = None
            self.drag_origin = None
            self.drag_start_rectangle = None
            self.guide_x = ()
            self.guide_y = ()
            self._set_cursor(self._hit_test(*release_point))
            self._render()

        def _place_control_bar(self) -> None:
            # 控制条优先放在选区外侧；空间不足时才进入选区顶部，避免遮挡待对齐边缘。
            self.control_bar.update_idletasks()
            bar_width = self.control_bar.winfo_reqwidth()
            bar_height = self.control_bar.winfo_reqheight()
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            left, top, right, bottom = self._local_rectangle()
            x = max(12, min(left, canvas_width - bar_width - 12))
            if top >= bar_height + 18:
                y = top - bar_height - 10
            elif canvas_height - bottom >= bar_height + 18:
                y = bottom + 10
            else:
                y = max(12, min(top + 12, canvas_height - bar_height - 12))
            self.control_bar.place(x=x, y=y)
            self.control_bar.lift()

        def _render(self) -> None:
            # ------------------------------- 绘制透明选区与外围遮罩 -------------------------------
            self.canvas.delete("selector")
            canvas_width = max(1, self.canvas.winfo_width())
            canvas_height = max(1, self.canvas.winfo_height())
            left, top, right, bottom = self._local_rectangle()

            # 选区内部保持颜色键透明；四个外围矩形使用稀疏遮罩区分非录制区域。
            mask_options = {
                "fill": "#0F172A",
                "outline": "",
                "stipple": "gray25",
                "tags": "selector",
            }
            self.canvas.create_rectangle(0, 0, canvas_width, top, **mask_options)
            self.canvas.create_rectangle(0, bottom, canvas_width, canvas_height, **mask_options)
            self.canvas.create_rectangle(0, top, left, bottom, **mask_options)
            self.canvas.create_rectangle(right, top, canvas_width, bottom, **mask_options)

            # 白色外描边保证深色窗口可见，蓝色内描边提供稳定的实际捕获边界。
            self.canvas.create_rectangle(
                left,
                top,
                right,
                bottom,
                outline="#FFFFFF",
                width=4,
                tags="selector",
            )
            self.canvas.create_rectangle(
                left,
                top,
                right,
                bottom,
                outline="#2176D2",
                width=2,
                tags="selector",
            )

            # 吸附发生时显示贯穿桌面的辅助线，释放鼠标后立即清除。
            desktop_left, desktop_top, _desktop_right, _desktop_bottom = self.desktop_bounds
            for coordinate in self.guide_x:
                local_x = coordinate - desktop_left
                self.canvas.create_line(
                    local_x,
                    0,
                    local_x,
                    canvas_height,
                    fill="#F59E0B",
                    dash=(5, 4),
                    width=1,
                    tags="selector",
                )
            for coordinate in self.guide_y:
                local_y = coordinate - desktop_top
                self.canvas.create_line(
                    0,
                    local_y,
                    canvas_width,
                    local_y,
                    fill="#F59E0B",
                    dash=(5, 4),
                    width=1,
                    tags="selector",
                )

            # 八个固定尺寸 handle 不随选区大小缩放，命中位置与绘制位置一一对应。
            for _name, handle_x, handle_y in self._handle_centers():
                local_x = handle_x - desktop_left
                local_y = handle_y - desktop_top
                self.canvas.create_rectangle(
                    local_x - 5,
                    local_y - 5,
                    local_x + 5,
                    local_y + 5,
                    fill="#FFFFFF",
                    outline="#0F172A",
                    width=1,
                    tags="selector",
                )

            width = self.rectangle[2] - self.rectangle[0]
            height = self.rectangle[3] - self.rectangle[1]
            self.coordinate_text.set(
                f"左 {self.rectangle[0]}  上 {self.rectangle[1]}  {width} × {height}"
            )
            self._place_control_bar()

        def confirm(self) -> None:
            # 确认发布最终物理像素矩形，再由主界面恢复预览。
            self._finish(self.rectangle)

        def cancel(self) -> None:
            # 取消不修改主界面已经保存的桌面选区。
            self._finish(None)

        def _finish(
                self,
                result: tuple[int, int, int, int] | None,
        ) -> None:
            # 按钮、快捷键和窗口协议可能同时触发，closed 保证只回调一次。
            if self.closed:
                return
            self.closed = True
            try:
                self.window.grab_release()
            except self.tk.TclError:
                pass
            self.window.destroy()
            self.input_window.destroy()
            self.on_complete(result)

    # ------------------------------- 帧意图编辑对话框 -------------------------------
    # 模态窗口集中编辑当前帧意图和会话级常用文本，关闭后只返回确认文本或取消状态。
    # 具体 session 元数据写入仍通过主应用入口完成，避免对话框维护第二份审核状态。

    class IntentTextDialog:
        def __init__(self, app, *, title: str, initial_text: str):
            # app 提供统一主题、当前 review state 和元数据写入入口。
            self.app = app
            self.tk = app.tk

            # result=None 区分取消；空字符串是用户显式设置的空意图。
            self.result: str | None = None

            # transient + grab_set 建立模态编辑，防止主窗口同时修改同一帧标注。
            self.window = self.tk.Toplevel(app.root)
            self.window.title(title)
            self.window.configure(background="#F4F7FB")
            self.window.transient(app.root)
            self.window.grab_set()
            self.window.resizable(True, True)
            self.window.geometry("620x430")

            # root 统一承载编辑框、preset 列表和底部命令区。
            root = self.tk.Frame(self.window, background="#F4F7FB", padx=18, pady=16)
            root.pack(fill=self.tk.BOTH, expand=True)

            self.tk.Label(
                root,
                text="当前帧意图",
                background="#F4F7FB",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 11, "bold"),
            ).pack(anchor=self.tk.W)

            self.text = self.tk.Text(
                root,
                height=5,
                wrap=self.tk.WORD,
                relief=self.tk.FLAT,
                borderwidth=0,
                highlightthickness=1,
                highlightbackground="#CBD5E1",
                highlightcolor="#7BA7D9",
                background="#FFFFFF",
                foreground="#0F172A",
                insertbackground="#0F172A",
                font=("Microsoft YaHei UI", 10),
            )
            self.text.pack(fill=self.tk.X, pady=(8, 14))

            # initial_text 可能为空，仍保留可编辑 intention 槽位。
            self.text.insert("1.0", initial_text)

            # middle 左侧展示可复用文本，右侧放置保留/删除命令。
            middle = self.tk.Frame(root, background="#F4F7FB")
            middle.pack(fill=self.tk.BOTH, expand=True)
            left = self.tk.Frame(middle, background="#F4F7FB")
            left.pack(side=self.tk.LEFT, fill=self.tk.BOTH, expand=True)
            right = self.tk.Frame(middle, background="#F4F7FB")
            right.pack(side=self.tk.LEFT, fill=self.tk.Y, padx=(12, 0))

            self.tk.Label(
                left,
                text="保留的意图文本",
                background="#F4F7FB",
                foreground="#334155",
                font=("Microsoft YaHei UI", 10),
            ).pack(anchor=self.tk.W)
            list_frame = self.tk.Frame(left, background="#FFFFFF", highlightthickness=1, highlightbackground="#CBD5E1")
            list_frame.pack(fill=self.tk.BOTH, expand=True, pady=(6, 0))
            self.listbox = self.tk.Listbox(
                list_frame,
                relief=self.tk.FLAT,
                borderwidth=0,
                activestyle="none",
                background="#FFFFFF",
                foreground="#0F172A",
                selectbackground="#DCEBFF",
                selectforeground="#0F172A",
                font=("Microsoft YaHei UI", 10),
                height=7,
            )
            scrollbar = AutoHideScrollbar(list_frame, orient=self.tk.VERTICAL, command=self.listbox.yview)
            self.listbox.configure(yscrollcommand=scrollbar.set)
            self.listbox.pack(side=self.tk.LEFT, fill=self.tk.BOTH, expand=True, padx=8, pady=8)
            scrollbar.pack(side=self.tk.RIGHT, fill=self.tk.Y, before=self.listbox)
            self.listbox.bind("<<ListboxSelect>>", self._apply_selected)
            self.listbox.bind("<Double-Button-1>", self._apply_selected)

            app._record_button(right, "保留", self._keep_current_text, primary=True).pack(fill=self.tk.X, ipadx=18,
                                                                                          ipady=4, pady=(26, 8))
            app._record_button(right, "删除选项", self._delete_selected, primary=False).pack(fill=self.tk.X, ipadx=18,
                                                                                             ipady=4)

            bottom = self.tk.Frame(root, background="#F4F7FB")
            bottom.pack(fill=self.tk.X, pady=(16, 0))
            app._record_button(bottom, "确定", self._ok, primary=True).pack(side=self.tk.RIGHT, ipadx=28, ipady=4)
            app._record_button(bottom, "取消", self._cancel, primary=False).pack(side=self.tk.RIGHT, padx=(0, 10),
                                                                                 ipadx=22, ipady=4)

            self.window.protocol("WM_DELETE_WINDOW", self._cancel)
            self.window.bind("<Control-Return>", lambda _event: self._ok())
            self.window.bind("<Escape>", lambda _event: self._cancel())

            # 列表先从当前 session metadata 构造，再把焦点放到文本编辑器。
            self._refresh_list()
            self.text.focus_set()

            self.window.update_idletasks()

            # 使用实际请求尺寸相对主窗口居中，避免固定 geometry 在不同 DPI 下偏移。
            width = self.window.winfo_width()
            height = self.window.winfo_height()
            x = app.root.winfo_rootx() + max(0, (app.root.winfo_width() - width) // 2)
            y = app.root.winfo_rooty() + max(0, (app.root.winfo_height() - height) // 2)
            self.window.geometry(f"{width}x{height}+{x}+{y}")

        def show(self) -> str | None:
            # wait_window 只运行 Tk 嵌套事件循环，不阻塞界面重绘；窗口关闭后返回用户结果。
            self.app.root.wait_window(self.window)
            return self.result

        def _current_text(self) -> str:
            # Tk Text 自动附带末尾换行，strip 后才是规范意图文本。
            return self.text.get("1.0", self.tk.END).strip()

        def _set_text(self, value: str) -> None:
            # preset 选择替换全部内容，并把键盘焦点送回编辑器便于继续修改。
            self.text.delete("1.0", self.tk.END)
            self.text.insert("1.0", value)
            self.text.focus_set()

        def _refresh_list(self) -> None:
            # 每次刷新先清空旧项，避免新增/删除后列表重复。
            self.listbox.delete(0, self.tk.END)
            if self.app.review_state is None:
                return
            for item in intent_text_presets_from_session(self.app.review_state.session):
                # preset 已在 helper 中完成去空和去重，这里保持元数据顺序展示。
                self.listbox.insert(self.tk.END, item)

        def _apply_selected(self, _event=None) -> None:
            # 没有有效选择时不改写用户正在编辑的文本。
            selection = self.listbox.curselection()
            if not selection:
                return
            self._set_text(str(self.listbox.get(selection[0])))

        def _keep_current_text(self) -> None:
            # 空文本不进入 preset；空意图通过对话框“确定”表达，不作为可复用文案。
            text = self._current_text()
            if not text or self.app.review_state is None:
                return

            # preset 只修改 session.json；直接更新本地 metadata，不能为此重读全部 steps.jsonl。
            try:
                upsert_intent_text_preset(self.app.review_state.session_dir, text)
            except Exception as exc:
                self.app.messagebox.showerror("保留失败", str(exc), parent=self.window)
                return

            # helper 基于磁盘最新版本提交；成功后重读小型 session.json，同步 updated_at 和其它并发元数据。
            self.app._reload_review_session_metadata()
            self._refresh_list()

        def _delete_selected(self) -> None:
            # 删除只作用于明确选中的 preset，不推断当前编辑框文本。
            selection = self.listbox.curselection()
            if not selection or self.app.review_state is None:
                return
            text = str(self.listbox.get(selection[0]))

            # 删除 preset 后只同步 annotation 字段，保留已经加载的长时间轴和图片索引。
            try:
                remove_intent_text_preset(self.app.review_state.session_dir, text)
            except Exception as exc:
                self.app.messagebox.showerror("删除失败", str(exc), parent=self.window)
                return

            # 与新增路径保持一致，不能只更新 annotation 而留下旧 metadata 版本号。
            self.app._reload_review_session_metadata()
            self._refresh_list()

        def _ok(self) -> None:
            # 确认时保留空字符串语义，然后销毁模态窗口解除 grab。
            self.result = self._current_text()
            self.window.destroy()

        def _cancel(self) -> None:
            # 取消保持 result=None，调用方据此不写入任何帧覆盖。
            self.result = None
            self.window.destroy()

    # ------------------------------- 主应用控制器 -------------------------------
    # 主控制器构造录制、标注和训练三个页面，并统一持有 Tk 状态、后台线程与子进程生命周期。
    # 各控件回调最终都进入该对象的方法，由 Tk 主线程串行修改界面状态。

    class GuiRecorderDesktopApp:
        def __init__(self, root: tk.Tk):
            # ------------------------------- 窗口与进程生命周期 -------------------------------
            # root 是整个桌面应用唯一的 Tk 根窗口。
            self.root = root

            # title 设置系统标题栏和任务栏显示的应用名称。
            self.root.title("数智员工录制与训练工作台")

            # geometry 格式为“宽度x高度+左边距+上边距”，这里初始为 1420x880，并放在桌面坐标 (40, 40)。
            self.root.geometry("1420x880+40+40")

            # minsize 限制用户缩放时允许的最小窗口尺寸，避免三页布局和操作按钮互相挤压。
            self.root.minsize(1180, 760)

            # configure 设置根窗口底色，显示在页面容器之间以及尚未被子控件覆盖的区域。
            self.root.configure(background="#F4F7FB")

            # _closing 在 WM_DELETE_WINDOW 开始后阻止后台线程继续向 Tk 投递回调。
            self._closing = False

            # ui_callback_queue 是后台线程到 Tk 主线程的唯一回调通道。
            self.ui_callback_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
            self.ui_callback_after_id = None

            # recording_process/training_process 只在 Tk 主线程创建和清空，避免双击启动竞态。
            self.recording_process: subprocess.Popen | None = None
            self.training_process: subprocess.Popen | None = None

            # worker 引用用于关闭时短暂 join，避免 daemon 线程继续访问已销毁窗口。
            self.recording_worker_thread: threading.Thread | None = None
            self.training_worker_thread: threading.Thread | None = None

            # training_stop_thread 在后台终止训练进程树，停止按钮不会阻塞 Tk 主线程。
            self.training_stop_thread: threading.Thread | None = None

            # training_stop_process 绑定终止线程对应的 Popen，旧回调不能清空新一轮停止任务。
            self.training_stop_process: subprocess.Popen | None = None

            # training_termination_lock 串行化停止按钮和窗口关闭发出的终止请求。
            self.training_termination_lock = threading.Lock()

            # recording_process_poll_after_id 只在录制 waiter 失效后启用，由 Tk 主线程兜底观察子进程退出。
            self.recording_process_poll_after_id = None

            # active_recording_output_dir 绑定当前录制进程的输出目录，兜底轮询完成时不读取可能已被编辑的输入框。
            self.active_recording_output_dir: Path | None = None

            # active_control_file 保存当前录制控制文件，关闭主窗口时先发 finish 再强制终止。
            self.active_control_file: Path | None = None

            # active_control_generation 必须与子进程启动参数一致，旧进程命令不能进入新录制。
            self.active_control_generation: str | None = None

            self.control_window = None

            # control_*_button 只在轻量录制控制窗存在时赋值，用于阻止与当前状态矛盾的重复命令。
            self.control_pause_button = None
            self.control_resume_button = None
            self.control_finish_button = None
            self.control_status_label = None

            # ------------------------------- 标注与播放器状态 -------------------------------
            self.review_state: DesktopReviewState | None = None

            # review_load_generation 标识最近一次异步载入请求；较早 worker 完成后不能覆盖新会话。
            self.review_load_generation = 0

            # review_load_pending_dir 用于抑制同一目录的重复全量 JSONL 解析。
            self.review_load_pending_dir: Path | None = None

            # review_load_threads 保留尚未退出的历代载入线程，关闭窗口时会统一短暂回收。
            self.review_load_threads: list[threading.Thread] = []

            # review_load_cancel_event 让新目录请求尽快中止旧 JSONL 扫描，避免多份完整 steps 同时驻留。
            self.review_load_cancel_event: threading.Event | None = None

            # review_load_restart_after_id 合并快速目录切换；旧解析退出后只启动最后一次请求。
            self.review_load_restart_after_id = None

            # pending_preserve_step 保存待启动请求是否需要在同一会话刷新后保留当前帧位置。
            self.review_load_pending_preserve_step = False

            # initial_review_load_pending 只在 CLI 显式给出 session-dir 时为真，首次进入标注页再执行磁盘读取。
            self.initial_review_load_pending = args.session_dir is not None

            # review_render_pending 表示审核数据已在隐藏页完成载入，画廊和 PhotoImage 延迟到标注页可见后构造。
            self.review_render_pending = False

            # review_visuals_suspended 表示离开标注页时已暂停纯展示任务；返回页面后需要恢复画廊缓存构建。
            self.review_visuals_suspended = False

            # review_recovered_pending_edits 保留后台恢复结果，隐藏页稍后显示时仍能明确提示用户。
            self.review_recovered_pending_edits = False

            # review_task_ranges/review_training_exclusion_ranges 只随 session metadata 变化，画廊滚动时直接复用。
            self.review_task_ranges: tuple[dict[str, Any], ...] = ()
            self.review_training_exclusion_ranges: tuple[tuple[int, int], ...] = ()

            # review_input_down_steps 是初始按住态和新增按下 transition 的有序 current step 索引，导航使用二分查找。
            self.review_input_down_steps: tuple[int, ...] = ()

            self.selected_step = 0
            self.keyframe_interval_s = tk.StringVar(value="10")
            self.gallery_keyframes: list[int] = []
            self.gallery_selection: set[int] = set()
            self.gallery_drag_start: int | None = None
            self.gallery_drag_mode: str | None = None
            self.player_photo = None
            self.player_photo_cache: OrderedDict[tuple[str, int, int], tuple[Any, tuple[int, int]]] = OrderedDict()
            # 24 张播放器缓存足以覆盖顺序回放邻帧，同时把高分辨率 PhotoImage 常驻内存控制在合理范围。
            self.player_photo_cache_limit = 24

            # player_resize_after_id 对连续 Configure 事件去抖，拖动窗口时不会逐像素重复解码 PNG。
            self.player_resize_after_id = None
            self.player_preload_after_id = None
            self.player_preload_queue: list[int] = []
            self.player_render_size: tuple[int, int] | None = None
            self.player_image_bounds: tuple[int, int, int, int] | None = None
            self.player_cursor_marker: tuple[float, float, int] | None = None
            self.cursor_dragging = False
            self.cursor_drag_moved = False
            self.cursor_drag_target_index: int | None = None
            self.gallery_photos: list[Any] = []
            self.gallery_photo_cache: OrderedDict[tuple[int, int, int], Any] = OrderedDict()
            self.gallery_photo_cache_limit = 256
            self.gallery_cache_paths: dict[int, Path] = {}
            self.gallery_cache_lock = threading.Lock()
            self.gallery_cache_generation = 0
            self.gallery_cache_done = 0
            self.gallery_cache_total = 0
            self.gallery_cache_building = False
            self.gallery_cache_message = ""

            # gallery_cache_cancel_event 让旧 session/间隔的缓存线程停止发布结果。
            self.gallery_cache_cancel_event: threading.Event | None = None
            self.gallery_cache_thread: threading.Thread | None = None

            # gallery_cache_threads 保留所有尚未退出的历代 worker，快速重复重建时关闭流程也能逐一回收。
            self.gallery_cache_threads: list[threading.Thread] = []
            self.gallery_cache_poll_after_id = None

            # gallery_cache_restart_after_id 在旧解码线程退出后启动最新请求；重复重建只保留一个 Tk 定时器。
            self.gallery_cache_restart_after_id = None

            # ------------------------------- 异步 step 编辑持久化 -------------------------------
            self.steps_write_lock = threading.Lock()
            self.steps_write_running = False

            # pending_step_replacements 按 session 聚合被编辑 step 的深拷贝，不复制完整时间轴。
            self.pending_step_replacements: OrderedDict[Path, dict[int, dict[str, Any]]] = OrderedDict()

            # pending_step_status 保存每个 session 最近一次编辑提示，连续拖动只展示最终状态。
            self.pending_step_status: dict[Path, str] = {}

            # pending_step_expected_versions 把每个待写批次绑定到其来源 steps.jsonl 版本，拒绝旧窗口覆盖新时间轴。
            self.pending_step_expected_versions: dict[Path, tuple[int, int]] = {}

            # review_steps_file_versions 保存各已载入会话最近一次成功提交版本，连续异步编辑据此串行推进。
            self.review_steps_file_versions: dict[Path, tuple[int, int]] = {}

            # steps_write_thread 指向当前唯一的后台写盘线程，窗口关闭时需要等待其释放文件。
            self.steps_write_thread: threading.Thread | None = None

            # ------------------------------- 标注渲染与播放控制 -------------------------------
            # 以下字段只服务画廊重绘、时间轴手柄和帧播放，不由 steps 写盘线程读取或修改。
            self.gallery_render_after_id = None
            self.gallery_render_sync_to_selected = False
            self.progress_handle_photo = None
            self.gallery_handle_photo = None
            self.progress_boundary_hitboxes: list[tuple[int, int, int, int, int]] = []
            self.playing = False

            # playback_after_id 保证任意时刻最多只有一个播放定时器。
            self.playback_after_id = None
            self.fast_forward_active = False
            self.speed_overlay_text = ""
            self.speed_overlay_until = 0.0
            self.speed_overlay_after_id = None

            # current_page 标记当前可见工作页，用于暂停隐藏页面的图片解码和定时刷新。
            self.current_page = "record"

            # ------------------------------- 录制区域选择状态 -------------------------------
            # desktop_viewport_rect 使用虚拟桌面物理像素坐标，不再依赖主窗口或预览 Canvas 的位置。
            self.desktop_viewport_rect: tuple[int, int, int, int] | None = None

            # desktop_selector 存在期间主窗口隐藏，透明顶层独占桌面取框交互。
            self.desktop_selector: DesktopRegionSelector | None = None

            # owner_state 保存取框前 normal/zoomed 状态，关闭透明层后按原样恢复主窗口。
            self.desktop_selector_owner_state = "normal"

            # 显示器物理矩形用于主界面桌面预览，打开取框层时还会重新枚举一次。
            self.desktop_monitor_rectangles = desktop_monitor_rectangles(self.root)

            # ------------------------------- 录制页面 Tk 状态 -------------------------------
            # StringVar/BooleanVar 是输入控件与业务配置之间的唯一状态源，控件修改会立即反映到这些变量。

            # output_dir 是新录制或续录写入 session.json、steps.jsonl 和 frames/ 的目录。
            self.output_dir = tk.StringVar(value=str(args.output_dir))

            # session_dir 是标注页当前打开的会话目录，未指定时与录制输出目录一致。
            self.session_dir = tk.StringVar(value=str(args.session_dir or args.output_dir))

            # max_steps 为空表示持续录制，非空时限制本次录制进程最多写入的帧数。
            self.max_steps = tk.StringVar(value="" if args.max_steps is None else str(args.max_steps))

            # input_poll_ms 只控制无输入时检查暂停/结束命令的频率，不再控制截图周期。
            self.input_poll_ms = tk.StringVar(value=str(args.input_poll_ms))

            # task 是本次录制对应的用户任务文本，会写入 session 的任务区间。
            self.task = tk.StringVar(value=args.task)

            # output_mode 在续录现有目录和覆盖后从第 0 帧开始之间切换。
            self.output_mode = tk.StringVar(value="overwrite" if args.overwrite else "continue")

            # status 是三个工作页共用的底部状态栏文本。
            self.status = tk.StringVar(value="就绪")

            # ------------------------------- 标注页面 Tk 状态 -------------------------------

            # current_task_text 是标注页当前选中任务区间的任务文本。
            self.current_task_text = tk.StringVar(value="")

            # gallery_intent_text 是画廊批量设置所使用的助手意图文本。
            self.gallery_intent_text = tk.StringVar(value="")

            # frame_intent_text 是当前单帧意图编辑框的文本。
            self.frame_intent_text = tk.StringVar(value="")

            # ------------------------------- 训练页面 Tk 状态 -------------------------------

            # training_action_space 决定训练动作使用绝对指针坐标还是相对鼠标位移。
            self.training_action_space = tk.StringVar(value="absolute_pointer")

            # training_session_dirs 保存一个或多个待构建训练样本的录制会话目录。
            self.training_session_dirs = tk.StringVar(
                value=str(args.training_session_dirs or args.session_dir or args.output_dir))

            # training_model_path 是生产训练加载的本地 Qwen 模型目录。
            self.training_model_path = tk.StringVar(
                value=str(Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.6-35B-A3B"))

            # 未显式指定训练输出目录时，为本次启动生成新的默认目录。
            training_output_dir = args.training_output_dir or default_training_output_dir()

            # training_output_dir 保存指标与可恢复检查点的输出位置。
            self.training_output_dir = tk.StringVar(value=str(training_output_dir))

            # training_target_epochs 是训练计划最终要完成的总轮数。
            self.training_target_epochs = tk.StringVar(
                value=str(args.training_target_epochs if args.training_target_epochs is not None else 5))

            # training_max_context_tokens 限制单条训练样本的完整上下文长度。
            self.training_max_context_tokens = tk.StringVar(value="32768")

            # training_max_resident_parameter_gb 限制冻结主干同时常驻 GPU 的参数容量。
            self.training_max_resident_parameter_gb = tk.StringVar(value=str(args.training_max_resident_parameter_gb))

            # training_pinned_frozen_parameter_gb 限制冻结参数可使用的 CPU 锁页内存。
            self.training_pinned_frozen_parameter_gb = tk.StringVar(
                value=str(args.training_pinned_frozen_parameter_gb)
            )

            # training_full_save_interval_steps 控制完整可恢复检查点的保存步数间隔。
            self.training_full_save_interval_steps = tk.StringVar(
                value=str(
                    args.training_full_save_interval_steps if args.training_full_save_interval_steps is not None else 100)
            )

            # training_learning_rate 是 CPU AdamW 更新 LoRA 和常驻参数时使用的学习率。
            self.training_learning_rate = tk.StringVar(value="0.00001")

            # training_continuous_cache_block_size 是 Full Attention KV Pool 的 Token 块大小。
            self.training_continuous_cache_block_size = tk.StringVar(value="128")

            # training_micro_batch_size 是每个真实训练 Batch 的最大样本行数。
            self.training_micro_batch_size = tk.StringVar(
                value=str(args.training_micro_batch_size if args.training_micro_batch_size is not None else 4))

            # training_gradient_accumulation_steps 是每次参数更新累计的 Batch 步数。
            self.training_gradient_accumulation_steps = tk.StringVar(
                value=str(
                    args.training_gradient_accumulation_steps if args.training_gradient_accumulation_steps is not None else 1)
            )

            # training_checkpoint_recompute_layers 控制每个激活重算区间覆盖的 Decoder Layer 数。
            self.training_checkpoint_recompute_layers = tk.StringVar(
                value=str(
                    args.training_checkpoint_recompute_layers if args.training_checkpoint_recompute_layers is not None else 4)
            )

            # training_lora_rank 是 Qwen QKV LoRA Adapter 的秩。
            self.training_lora_rank = tk.StringVar(
                value=str(args.training_lora_rank if args.training_lora_rank is not None else 2816))

            # training_supervision_policy 决定全部样本或仅关键帧样本参与监督。
            self.training_supervision_policy = tk.StringVar(value=str(args.training_supervision_policy))

            # training_debug_profile 控制训练步骤耗时与显存采样是否启用。
            self.training_debug_profile = tk.BooleanVar(value=bool(args.training_debug_profile))

            # training_profile_steps 限制详细 Profile 覆盖训练开始后的前 N 步。
            self.training_profile_steps = tk.StringVar(
                value=str(args.training_profile_steps if args.training_profile_steps is not None else 3))

            # training_metrics_path 允许显式指定训练指标 JSONL，空值时由输出目录推导。
            self.training_metrics_path = tk.StringVar(
                value="" if args.training_metrics_path is None else str(args.training_metrics_path))

            # training_progress_text 是训练页进度条旁展示的完成比例文本。
            self.training_progress_text = tk.StringVar(value="未开始")

            # training_status_text 是训练页当前阶段或异常摘要。
            self.training_status_text = tk.StringVar(value="等待训练")

            # training_latest_full_save_text 保存最近一次完整检查点日志的紧凑摘要。
            self.training_latest_full_save_text = "-"

            # ------------------------------- 训练数据摘要异步缓存 -------------------------------
            # cache_key 同时绑定目录、监督策略和 session/steps 文件版本，录制内容变化后不会继续展示旧摘要。
            self.training_summary_cache_key: tuple[object, ...] = ()

            # training_summary_cache 保存最近一次成功构建的训练数据规模与时间轴摘要。
            self.training_summary_cache = None

            # pending_key 标识正在计算的版本；Tk 重绘期间不会为同一版本重复启动线程。
            self.training_summary_pending_key: tuple[object, ...] | None = None

            # generation 让较早启动但较晚完成的 worker 无法覆盖新目录的摘要。
            self.training_summary_generation = 0

            # threads 保留仍在读取 session 的历代 worker，关闭窗口时可以统一回收。
            self.training_summary_threads: list[threading.Thread] = []

            # error 只保存最近一次摘要失败原因，界面仍可使用会话数量绘制降级时间轴。
            self.training_summary_error = ""

            # requested_key 始终记录界面最近一次所需摘要；已有 worker 时只更新请求，不并发启动全量扫描。
            self.training_summary_requested_key: tuple[object, ...] = ()

            # ------------------------------- 训练指标文件缓存 -------------------------------

            # metrics_cache_key 绑定指标文件大小、mtime 和尾行数量，文件变化时才重新解析。
            self.training_metrics_cache_key: tuple[object, ...] | None = None

            # training_metrics_cache 保存一次解析后供三个训练图表共同读取的记录。
            self.training_metrics_cache: tuple[dict[str, Any], ...] = ()

            # training_metrics_poll_after_id 是训练指标定时轮询的 Tk after 句柄。
            self.training_metrics_poll_after_id = None

            # training_page_render_after_id 合并同一事件循环内重复发起的训练页重绘。
            self.training_page_render_after_id = None

            # training_stop_requested 防止用户连续点击停止而重复发送终止请求。
            self.training_stop_requested = False

            # training_output_lock 保护训练 stdout worker 与 Tk 主线程之间的合并缓冲区。
            self.training_output_lock = threading.Lock()

            # pending_training_output_lines 只保留最近一批待显示日志，避免无限堆积 Tk 回调。
            self.pending_training_output_lines: tuple[str, ...] = ()

            # training_output_callback_pending 保证任意时刻最多排队一个日志刷新回调。
            self.training_output_callback_pending = False

            # mouse_warning_text 保存当前回放帧的鼠标越界说明，空字符串表示坐标合法。
            self.mouse_warning_text = ""

            # mouse_tooltip 引用当前越界提示顶层窗口，None 表示未显示。
            self.mouse_tooltip = None

            # keyboard_render_signature 缓存键集合和 Canvas 宽度，回放中状态不变时不重复创建整套键帽 item。
            self.keyboard_render_signature: tuple[tuple[str, ...], int] | None = None

            # 所有状态字段就绪后一次性构建三个工作页及其控件。
            self._build_ui(ttk, tk, filedialog, messagebox, simpledialog, Image, ImageTk)

            # 启动 Tk 主线程回调泵；后台线程不再直接调用 root.after。
            self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

            # start_tab 是命令行显式指定的首次工作页。
            start_tab = args.start_tab

            # 未指定 start_tab 时，传入会话目录则进入标注页，否则进入录制页。
            initial_page = start_tab or ("review" if args.session_dir is not None else "record")

            # 页面先完成 pack 后再触发首次渲染；训练/录制起始页不会为隐藏标注页读取完整时间轴。
            self.root.after(0, lambda page=initial_page: self.switch_page(page))

        def _build_ui(self, ttk, tk, filedialog, messagebox, simpledialog, Image, ImageTk) -> None:
            # ------------------------------- 保存延迟导入依赖 -------------------------------
            # Tk/Pillow 只在真正启动桌面客户端时导入，这里保存引用供各页面方法复用。
            self.ttk = ttk
            self.tk = tk
            self.filedialog = filedialog
            self.messagebox = messagebox
            self.simpledialog = simpledialog
            self.Image = Image
            self.ImageTk = ImageTk

            # 先配置统一主题，再创建任何 ttk 控件。
            self._setup_style()

            # ------------------------------- 顶部导航与页面容器 -------------------------------
            # nav_items 保存标签和选中下划线，switch_page 只更新这两个轻量控件。
            self.nav_items: dict[str, tuple[Any, Any]] = {}

            # page_frames 保存三个完整工作页，任一时刻只有一个页面处于 pack 状态。
            self.page_frames: dict[str, Any] = {}

            # header 固定高度，窗口缩放不会使导航垂直跳动。
            header = tk.Frame(self.root, background="#FFFFFF", height=58, highlightbackground="#D6DEE9",
                              highlightthickness=1)
            header.pack(fill=tk.X)
            header.pack_propagate(False)
            tk.Label(
                header,
                text="数智员工录制与训练工作台",
                background="#FFFFFF",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 12),
            ).pack(side=tk.LEFT, padx=(22, 42))
            nav = tk.Frame(header, background="#FFFFFF")
            nav.pack(side=tk.LEFT, fill=tk.Y)
            # 只展示已经具备完整工作流的页面；回放控制已集成在标注页。
            for key, label in (("record", "录制"), ("review", "标注"), ("training", "训练")):
                self._make_nav_item(nav, key, label)

            self.content_root = tk.Frame(self.root, background="#F4F7FB")
            self.content_root.pack(fill=tk.BOTH, expand=True)
            self.record_tab = tk.Frame(self.content_root, background="#F4F7FB")
            self.review_tab = tk.Frame(self.content_root, background="#F4F7FB")
            self.training_tab = tk.Frame(self.content_root, background="#F4F7FB")
            self.page_frames = {
                "record": self.record_tab,
                "review": self.review_tab,
                "training": self.training_tab,
            }

            # ------------------------------- 一次构造完整工作区 -------------------------------
            self._build_record_tab()
            self._build_review_tab()
            self._build_training_tab()

            # __init__ 会根据 CLI start_tab 再切换；这里先建立稳定初始页。
            self.switch_page("record")

            # status 是录制、保存和后台任务共用的底部状态栏。
            ttk.Label(self.root, textvariable=self.status, anchor=tk.W, padding=(10, 5), style="Status.TLabel").pack(
                fill=tk.X)

            # 全局方向键仅在标注页且焦点不位于输入控件时生效。
            self.root.bind_all("<Left>", self.on_review_previous_frame_key, add="+")
            self.root.bind_all("<Right>", self.on_review_next_frame_key, add="+")
            self.root.bind_all("<Control-Left>", self.on_review_previous_input_down_key, add="+")
            self.root.bind_all("<Control-Right>", self.on_review_next_input_down_key, add="+")

            # 关闭窗口必须经过统一资源回收入口。
            self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        def _post_ui_callback(self, callback: Callable[[], None]) -> None:
            # 后台线程只向线程安全队列写入 callable；Tk widget 永远由主线程操作。
            # 关闭期间暂停 drain 但保留少量完成回调，若关闭因保存超时被取消，进程/缓存状态仍能正常收敛。
            self.ui_callback_queue.put(callback)

        def _drain_ui_callbacks(self) -> None:
            # 当前 after 已经触发，先清空 ID，便于 on_close 判断是否需要取消。
            self.ui_callback_after_id = None

            if self._closing:
                return

            # 单轮最多执行 256 个回调，避免大量训练日志长期占住 Tk 事件循环。
            for _index in range(256):
                try:
                    callback = self.ui_callback_queue.get_nowait()
                except queue.Empty:
                    break

                try:
                    callback()
                except Exception as exc:
                    # UI 回调异常显示在底部状态栏，但不终止后续回调泵。
                    self.status.set(f"界面后台任务失败：{exc}")

            # 以短周期继续轮询，兼顾线程安全和界面响应速度。
            if not self._closing:
                self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

        def _setup_style(self) -> None:
            # clam 允许稳定配置颜色和边框，不受 Windows 当前主题影响。
            style = self.ttk.Style()
            style.theme_use("clam")

            # ------------------------------- 基础容器与文字 -------------------------------
            style.configure(".", font=("Microsoft YaHei UI", 9))
            style.configure("TNotebook", background="#FFFFFF", borderwidth=0)
            style.configure("TNotebook.Tab", background="#FFFFFF", foreground="#64748B", padding=(22, 10),
                            borderwidth=0)
            style.map("TNotebook.Tab", background=[("selected", "#FFFFFF")], foreground=[("selected", "#111827")])
            style.configure("App.TFrame", background="#F4F7FB")
            style.configure("Rail.TFrame", background="#FFFFFF")
            style.configure("Panel.TFrame", background="#FFFFFF")
            style.configure("Status.TLabel", background="#F8FAFC", foreground="#4B5563")
            style.configure("Muted.TLabel", background="#FFFFFF", foreground="#64748B")
            style.configure("RailMuted.TLabel", background="#FFFFFF", foreground="#64748B")
            style.configure("PanelTitle.TLabel", background="#FFFFFF", foreground="#111827",
                            font=("Microsoft YaHei UI", 11, "bold"))

            # ------------------------------- 命令按钮 -------------------------------
            style.configure("Primary.TButton", background="#2176D2", foreground="#FFFFFF", bordercolor="#2176D2",
                            focusthickness=0, padding=(12, 9))
            style.map("Primary.TButton", background=[("active", "#1D67B8"), ("pressed", "#185AA4")],
                      foreground=[("disabled", "#CBD5E1")])
            style.configure("Compact.TButton", background="#FFFFFF", foreground="#111827", bordercolor="#CBD5E1",
                            focusthickness=0, padding=(9, 6))
            style.map("Compact.TButton", background=[("active", "#F2F6FB"), ("pressed", "#E8EEF7")])

            # ------------------------------- 输入与选择控件 -------------------------------
            style.configure("TEntry", fieldbackground="#FFFFFF", bordercolor="#CBD5E1", lightcolor="#CBD5E1",
                            darkcolor="#CBD5E1", padding=(6, 4))
            style.configure("TLabelframe", background="#FFFFFF", bordercolor="#D6DEE9")
            style.configure("TLabelframe.Label", background="#FFFFFF", foreground="#64748B")
            style.configure("TRadiobutton", background="#FFFFFF", foreground="#111827")

        def _make_nav_item(self, parent, key: str, label: str) -> None:
            # wrapper 固定宽度，中文标签不会因选中颜色变化挤压邻项。
            wrapper = self.tk.Frame(parent, background="#FFFFFF", width=70)
            wrapper.pack(side=self.tk.LEFT, fill=self.tk.Y, padx=(0, 2))
            wrapper.pack_propagate(False)
            text = self.tk.Label(
                wrapper,
                text=label,
                background="#FFFFFF",
                foreground="#64748B",
                font=("Microsoft YaHei UI", 10),
                cursor="hand2",
                takefocus=True,
                highlightthickness=1,
                highlightbackground="#FFFFFF",
                highlightcolor="#0B5CAD",
            )
            text.pack(fill=self.tk.BOTH, expand=True)

            # underline 是当前页的唯一高亮标记。
            underline = self.tk.Frame(wrapper, background="#FFFFFF", height=3)
            underline.pack(fill=self.tk.X, padx=13, pady=(0, 10))

            def activate(_event=None, *, page=key) -> str:
                # 鼠标、回车和空格统一切换到绑定页面，并停止事件继续传播到全局标注快捷键。
                self.switch_page(page)
                return "break"

            text.bind("<Button-1>", activate)
            text.bind("<Return>", activate)
            text.bind("<space>", activate)
            wrapper.bind("<Button-1>", activate)

            # 保存控件引用供页面切换时更新样式。
            self.nav_items[key] = (text, underline)

        def switch_page(self, key: str) -> None:
            # 未注册页面是内部调用错误，不能静默显示空工作区。
            if key not in self.page_frames:
                raise ValueError(f"unknown desktop page: {key}")

            # 离开标注页时暂停所有纯展示解码；隐藏页不能继续与录制或训练争用 CPU、磁盘和图片内存。
            previous_page = self.current_page
            if previous_page == "review" and key != "review":
                self.suspend_review_visual_work()

            # current_page 同时控制标注快捷键和画廊滚动重绘。
            self.current_page = key

            # 所有页面先隐藏，再显示目标页，避免重复 pack 累积布局状态。
            for page in self.page_frames.values():
                page.pack_forget()
            self.page_frames[key].pack(fill=self.tk.BOTH, expand=True)

            # 导航文字和下划线与当前页面同步。
            for item_key, (label, underline) in self.nav_items.items():
                active = item_key == key
                label.configure(foreground="#111827" if active else "#64748B")
                underline.configure(background="#2176D2" if active else "#FFFFFF")

            # 训练摘要可能加载模型数据模块，只在训练页真正可见后执行一次空闲回调。
            if key == "training":
                if self.training_page_render_after_id is not None:
                    try:
                        self.root.after_cancel(self.training_page_render_after_id)
                    except Exception:
                        pass
                self.training_page_render_after_id = self.root.after_idle(self._render_training_page)

            # 标注页重新显示时提交后台画廊的最新状态；隐藏期间不做无效 Canvas 重绘。
            elif key == "review":
                if self.review_state is None:
                    # CLI 显式 session-dir 仅在用户真正进入标注页时自动载入一次。
                    if self.initial_review_load_pending and self.review_load_pending_dir is None:
                        self.initial_review_load_pending = False
                        self.load_session()
                elif self.review_render_pending:
                    # 隐藏页载入结果首次可见时才创建画廊缓存、PhotoImage 和全部检查器 Canvas 对象。
                    self.review_render_pending = False
                    self.review_visuals_suspended = False
                    self.rebuild_gallery()
                    self.render_selected_step(redraw_gallery=False)
                    recovery_text = " | 已恢复上次未提交标注" if self.review_recovered_pending_edits else ""
                    self.status.set(
                        f"录制已载入 | 目录：{self.review_state.session_dir} | "
                        f"帧数：{self.review_state.stats['step_count']}{recovery_text}"
                    )
                elif self.review_visuals_suspended:
                    # 离页时只释放展示资源；原审核数据和磁盘缩略图仍有效，恢复构建会快速跳过新鲜缓存。
                    self.review_visuals_suspended = False
                    self._start_gallery_cache_build()
                    self.render_selected_step()
                else:
                    self.render_selected_step()
                    with self.gallery_cache_lock:
                        gallery_message = str(self.gallery_cache_message)
                    if gallery_message:
                        self.status.set(gallery_message)

        def suspend_review_visual_work(self) -> None:
            # ------------------------------- 停止标注页定时任务 -------------------------------
            # 播放链先停止，隐藏页面不能继续推进 selected_step 或创建播放器图片。
            self.playing = False
            self._cancel_playback_tick()

            for attr_name in (
                    "player_resize_after_id",
                    "player_preload_after_id",
                    "gallery_render_after_id",
                    "gallery_cache_poll_after_id",
                    "gallery_cache_restart_after_id",
                    "speed_overlay_after_id",
            ):
                after_id = getattr(self, attr_name, None)
                if after_id is None:
                    continue
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    # 回调可能已经进入 Tk 事件队列；清空本地 ID 后，各入口仍会根据 current_page/_closing 拒绝重启。
                    pass
                setattr(self, attr_name, None)

            # ------------------------------- 取消后台缩略图构建 -------------------------------
            # worker 在当前图片解码结束后观察 cancellation；磁盘上已经完成的原子缓存继续保留。
            if self.gallery_cache_cancel_event is not None:
                self.gallery_cache_cancel_event.set()

            with self.gallery_cache_lock:
                # 旧 worker 的 finally 看到 cancel 后不会再发布进度，这里同步收敛隐藏页状态。
                self.gallery_cache_building = False
                self.gallery_cache_message = "画廊缓存已暂停"

            # ------------------------------- 释放展示图片引用 -------------------------------
            clear_image_reference_collections(
                player_preload_queue=self.player_preload_queue,
                player_photo_cache=self.player_photo_cache,
                gallery_photos=self.gallery_photos,
                gallery_photo_cache=self.gallery_photo_cache,
            )
            self.player_photo = None
            self.speed_overlay_text = ""

            # mouse_tooltip 是独立 Toplevel，页面 pack_forget 不保证触发 Label/Canvas 的 Leave 事件。
            self.hide_mouse_warning_tooltip()

            # Canvas item 在返回标注页时会完整重绘；隐藏期间直接删除可解除 Tcl 对图片名称的引用。
            self.player_canvas.delete("all")
            self.gallery_canvas.delete("all")
            self.review_visuals_suspended = self.review_state is not None

        def _render_training_page(self) -> None:
            # 当前空闲回调已经触发，先清空 ID 供关闭流程和后续页面切换判断。
            self.training_page_render_after_id = None

            # 快速切回其它页面或关闭窗口时，不启动隐藏页的数据摘要任务。
            if self._closing or self.current_page != "training":
                return

            # 三个训练视图共享同一轮指标缓存，依次重绘不会重复读取 JSONL。
            self.render_training_loss_canvas()
            self.render_training_timeline_canvas()
            self.render_training_memory_canvas()

        def _review_frame_navigation_allowed(self) -> bool:
            # 快捷键只服务已经载入时间轴的标注页。
            if self.current_page != "review" or self.review_state is None or not self.review_state.steps:
                return False

            # 没有焦点控件时可以正常导航。
            focus = self.root.focus_get()
            if focus is None:
                return True

            # 某些控件销毁期间查询 class 会失败，此时不阻断全局导航。
            try:
                widget_class = str(focus.winfo_class())
            except Exception:
                return True

            # 文本输入、下拉列表等控件保留自身方向键语义。
            return widget_class not in {"Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "Listbox"}

        def on_review_previous_frame_key(self, event=None):
            # Ctrl+Left 由“上一输入边缘”处理器负责，普通处理器不能重复执行。
            if event is not None and int(getattr(event, "state", 0)) & 0x0004:
                return None

            # 当前焦点不允许导航时把事件继续交给原控件。
            if not self._review_frame_navigation_allowed():
                return None

            # 导航成功后返回 break，停止 Tk 继续传播同一按键。
            self.previous_frame()
            return "break"

        def on_review_next_frame_key(self, event=None):
            # Ctrl+Right 由“下一输入边缘”处理器负责。
            if event is not None and int(getattr(event, "state", 0)) & 0x0004:
                return None
            if not self._review_frame_navigation_allowed():
                return None
            self.next_frame()
            return "break"

        def on_review_previous_input_down_key(self, event=None):
            # Ctrl+Left 跳到上一处初始按住态或 press edge。
            if not self._review_frame_navigation_allowed():
                return None
            self.previous_input_down_frame()
            return "break"

        def on_review_next_input_down_key(self, event=None):
            # Ctrl+Right 跳到下一处初始按住态或 press edge。
            if not self._review_frame_navigation_allowed():
                return None
            self.next_input_down_frame()
            return "break"

        def _build_record_tab(self) -> None:
            # ------------------------------- 页面双栏骨架 -------------------------------
            tk = self.tk
            root = tk.Frame(self.record_tab, background="#F4F7FB")
            root.pack(fill=tk.BOTH, expand=True)

            # 左栏固定宽度承载录制配置，右栏把剩余空间全部交给捕获区域编辑器。
            rail_shell, rail = self._rounded_container(root, width=328, fill="#FFFFFF", bg="#F4F7FB", radius=14,
                                                       border="#D3DCE8", pad=8)
            rail_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(22, 25), pady=(26, 24))
            rail.pack_propagate(False)

            # rail_inner 把配置内容和固定主命令分开，二者直接使用左栏可用高度。
            rail_inner = tk.Frame(rail, background="#FFFFFF")
            rail_inner.pack(fill=tk.BOTH, expand=True, padx=23, pady=(20, 18))

            # 主命令固定在左栏底部，窗口缩放不会改变它与配置字段的相对位置。
            self.start_button = self._record_button(rail_inner, "开始录制", self.start_recording, primary=True)
            self.start_button.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0), ipady=5)

            # 录制字段数量固定且能在窗口最小高度内完整展示，直接使用普通 Frame。
            # 不创建 Canvas/Scrollbar，也不拦截鼠标滚轮，放大窗口时不会出现空滚动轨或宽度错位。
            rail_content = tk.Frame(rail_inner, background="#FFFFFF")
            rail_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

            tk.Label(
                rail_content,
                text="录制配置",
                background="#FFFFFF",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 13),
            ).pack(anchor=tk.W, pady=(0, 10))

            # ------------------------------- 输出目录与覆盖策略 -------------------------------
            self._record_label(rail_content, "输出目录")
            self._record_entry(rail_content, self.output_dir).pack(fill=tk.X)
            self._record_button(rail_content, "选择", self.choose_output_dir, primary=False).pack(anchor=tk.W,
                                                                                                  pady=(8, 16),
                                                                                                  ipadx=22)

            self._record_label(rail_content, "输出模式")
            self.continue_mode_button = self._record_button(
                rail_content,
                "续录当前目录",
                lambda: self._set_output_mode("continue"),
                primary=True,
            )
            self.continue_mode_button.pack(fill=tk.X, pady=(0, 8))
            self.overwrite_mode_button = self._record_button(
                rail_content,
                "覆盖并从 0 开始",
                lambda: self._set_output_mode("overwrite"),
                primary=False,
            )
            self.overwrite_mode_button.pack(fill=tk.X, pady=(0, 16))
            self._render_output_mode()

            # ------------------------------- 任务与事件响应 -------------------------------
            self._record_label(rail_content, "任务")
            self._record_entry(rail_content, self.task).pack(fill=tk.X)

            # 截图由键鼠按下/释放、滚轮和拖拽事件触发；这里只配置无输入时的控制命令响应周期。
            self._record_label(rail_content, "控制响应(ms)")
            self._record_entry(rail_content, self.input_poll_ms).pack(fill=tk.X)

            advanced = tk.Frame(rail_content, background="#FFFFFF")
            advanced.pack(fill=tk.X, pady=(0, 6))
            self._record_label(advanced, "最大步数")
            self._record_entry(advanced, self.max_steps).pack(fill=tk.X)

            canvas_shell, canvas_panel = self._rounded_container(
                root,
                fill="#E8EEF6",
                bg="#F4F7FB",
                radius=8,
                border="#D6DEE9",
                pad=8,
            )
            canvas_shell.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 22), pady=(26, 24))

            # ------------------------------- 桌面捕获区域预览 -------------------------------
            viewport_header = tk.Frame(
                canvas_panel,
                background="#E8EEF6",
                height=52,
            )
            viewport_header.pack(fill=tk.X, padx=14, pady=(10, 2))
            viewport_header.pack_propagate(False)
            tk.Label(
                viewport_header,
                text="录制区域",
                background="#E8EEF6",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 11),
            ).pack(side=tk.LEFT, padx=(2, 0))
            self.desktop_select_button = self._record_button(
                viewport_header,
                "桌面取框",
                self.open_desktop_region_selector,
                primary=True,
            )
            self.desktop_select_button.pack(side=tk.RIGHT, ipadx=18, ipady=3)

            # Canvas 只显示虚拟桌面与最终捕获区域的缩放预览；真实编辑在透明桌面层完成。
            self.record_canvas = tk.Canvas(
                canvas_panel,
                background="#E8EEF6",
                highlightthickness=0,
                bd=0,
                cursor="hand2",
            )
            self.record_canvas.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

            # 窗口缩放只重绘预览；点击预览与“桌面取框”按钮进入同一透明选区层。
            self.record_canvas.bind("<Configure>", self._on_record_canvas_configure)
            self.record_canvas.bind(
                "<Button-1>",
                lambda _event: self.open_desktop_region_selector(),
            )

        def _build_review_tab(self) -> None:
            # ------------------------------- 标注页三段布局 -------------------------------
            ttk = self.ttk
            tk = self.tk
            root = ttk.Frame(self.review_tab, style="App.TFrame", padding=22)
            root.pack(fill=tk.BOTH, expand=True)

            # 左侧滚动栏保存 session、任务、训练有效性和意图批量操作。
            left_shell, left = self._rounded_container(root, width=368, fill="#FFFFFF", bg="#F4F7FB", radius=14,
                                                       border="#D3DCE8", pad=8)
            left_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 28))
            left.pack_propagate(False)
            left_scroll = tk.Canvas(left, background="#FFFFFF", highlightthickness=0, bd=0)

            # 标注工具数量超过一屏时保持显式滚动入口，不能只依赖用户猜测鼠标滚轮可用。
            left_scrollbar = AutoHideScrollbar(
                left,
                orient=tk.VERTICAL,
                command=left_scroll.yview,
                width=10,
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
            )
            left_scroll.configure(yscrollcommand=left_scrollbar.set)
            left_scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(23, 6), pady=14)
            left_scrollbar.pack(
                side=tk.RIGHT,
                fill=tk.Y,
                padx=(0, 8),
                pady=14,
                before=left_scroll,
            )
            left_inner = tk.Frame(left_scroll, background="#FFFFFF")
            left_window = left_scroll.create_window(0, 0, anchor=tk.NW, window=left_inner)

            def update_left_scrollregion(_event=None) -> None:
                # 内部内容高度变化后更新纵向滚动范围。
                try:
                    left_scroll.configure(scrollregion=left_scroll.bbox("all"))
                    left_scrollbar.set(*left_scroll.yview())
                except tk.TclError:
                    # 窗口销毁期间可能仍有一个已排队的 Configure 回调。
                    return

            def resize_left_inner(event) -> None:
                # 内部 frame 宽度始终跟随 Canvas，可避免出现水平滚动条。
                left_scroll.itemconfigure(left_window, width=max(1, event.width))
                update_left_scrollregion()

            def on_left_mousewheel(event) -> str:
                # Windows wheel delta 按 120 一格转换成 Tk unit。
                left_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return "break"

            left_inner.bind("<Configure>", update_left_scrollregion)
            left_scroll.bind("<Configure>", resize_left_inner)
            left_scroll.bind("<MouseWheel>", on_left_mousewheel)
            left_inner.bind("<MouseWheel>", on_left_mousewheel)
            tk.Label(left_inner, text="标注配置", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 10))
            self._record_label(left_inner, "录制目录")
            self._record_entry(left_inner, self.session_dir).pack(fill=tk.X)
            btn_row = tk.Frame(left_inner, background="#FFFFFF")
            btn_row.pack(fill=tk.X, pady=(4, 8))
            self._record_button(btn_row, "打开录制", self.choose_session_dir, primary=False).pack(side=tk.LEFT,
                                                                                                  fill=tk.X,
                                                                                                  padx=(0, 8), ipadx=12)
            self._record_button(btn_row, "载入", self.load_session, primary=False).pack(side=tk.LEFT, fill=tk.X,
                                                                                        expand=True)

            self._record_label(left_inner, "关键帧间隔")
            interval_row = tk.Frame(left_inner, background="#FFFFFF")
            interval_row.pack(fill=tk.X, pady=(2, 8))
            self._record_entry(interval_row, self.keyframe_interval_s).pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._record_button(interval_row, "重建画廊", self.rebuild_gallery, primary=False).pack(side=tk.LEFT,
                                                                                                    padx=(14, 0),
                                                                                                    ipadx=14)

            self._record_label(left_inner, "训练坐标空间")
            action_space_row = tk.Frame(left_inner, background="#FFFFFF")
            action_space_row.pack(fill=tk.X, pady=(2, 8))
            self.absolute_action_space_button = self._record_button(
                action_space_row,
                "绝对坐标",
                lambda: self.set_training_action_space("absolute_pointer"),
                primary=True,
            )
            self.absolute_action_space_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
            self.relative_action_space_button = self._record_button(
                action_space_row,
                "相对坐标",
                lambda: self.set_training_action_space("relative_mouse"),
                primary=False,
            )
            self.relative_action_space_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.render_training_action_space_buttons()

            task_box = tk.Frame(left_inner, background="#FFFFFF")
            task_box.pack(fill=tk.X, pady=(8, 6))
            tk.Label(task_box, text="任务切分", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 10))
            self._record_button(task_box, "从当前帧新建任务", self.insert_task_boundary, primary=True).pack(fill=tk.X,
                                                                                                            ipady=4)
            self._record_button(task_box, "删除当前边界", self.delete_task_boundary, primary=False).pack(fill=tk.X,
                                                                                                         pady=(6, 0),
                                                                                                         ipady=3)
            self._record_label(task_box, "当前任务")
            self._record_entry(task_box, self.current_task_text).pack(fill=tk.X)
            self._record_button(task_box, "保存当前任务", self.save_current_task_text, primary=False).pack(fill=tk.X,
                                                                                                           pady=(6, 0),
                                                                                                           ipady=3)

            training_box = tk.Frame(left_inner, background="#FFFFFF")
            training_box.pack(fill=tk.X, pady=(8, 6))
            tk.Label(training_box, text="训练有效性", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 4))
            self._record_button(training_box, "选中范围设为废弃", self.apply_gallery_training_exclude,
                                primary=False).pack(fill=tk.X, pady=(8, 0), ipady=3)
            self._record_button(training_box, "选中范围设为使用", self.apply_gallery_training_include,
                                primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)
            self._record_button(training_box, "清除范围覆盖", self.clear_gallery_training_validity, primary=False).pack(
                fill=tk.X, pady=(6, 0), ipady=3)

            intent_box = tk.Frame(left_inner, background="#FFFFFF")
            intent_box.pack(fill=tk.X)
            tk.Label(intent_box, text="画廊意图", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 4))
            self._record_entry(intent_box, self.gallery_intent_text).pack(fill=tk.X, pady=(6, 8))
            self._record_button(intent_box, "应用到选中缩略图", self.apply_gallery_intent, primary=True).pack(fill=tk.X,
                                                                                                              ipady=3)
            self._record_button(intent_box, "清除选中意图", self.clear_gallery_intent, primary=False).pack(fill=tk.X,
                                                                                                           pady=(6, 0),
                                                                                                           ipady=3)
            self.root.after(0, lambda: self._bind_mousewheel_tree(left_inner, on_left_mousewheel))

            workspace = ttk.Frame(root, style="App.TFrame")
            workspace.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

            # top_work 允许用户调整播放器和右侧检查器的宽度比例。
            top_work = tk.PanedWindow(
                workspace,
                orient=tk.HORIZONTAL,
                background="#F4F7FB",
                bd=0,
                sashwidth=2,
                sashrelief=tk.FLAT,
                opaqueresize=True,
            )
            top_work.pack(fill=tk.BOTH, expand=True)
            self.review_paned = top_work

            # ------------------------------- 中央播放器与回放控制 -------------------------------
            center = ttk.Frame(top_work, style="App.TFrame")
            player_shell, player_panel = self._rounded_container(center, fill="#FFFFFF", bg="#F4F7FB", radius=12,
                                                                 border="#D3DCE8", pad=10)
            player_shell.pack(fill=tk.BOTH, expand=True)
            self.player_canvas = tk.Canvas(player_panel, background="#FFFFFF", highlightthickness=0, height=340)
            self.player_canvas.pack(fill=tk.BOTH, expand=True)
            self.player_canvas.bind("<Configure>", self._schedule_player_resize_render)
            self.player_canvas.bind("<ButtonPress-1>", self.on_player_mouse_down)
            self.player_canvas.bind("<B1-Motion>", self.on_player_mouse_drag)
            self.player_canvas.bind("<ButtonRelease-1>", self.on_player_mouse_up)

            controls = ttk.Frame(player_panel, style="Panel.TFrame")
            controls.pack(fill=tk.X, pady=(10, 0))

            control_left = ttk.Frame(controls, style="Panel.TFrame")
            control_left.pack(side=tk.LEFT)
            control_right = ttk.Frame(controls, style="Panel.TFrame")
            control_right.pack(side=tk.RIGHT)

            self.play_pause_button = self._icon_button(control_left, "play_pause", self.toggle_play)
            self.play_pause_button.pack(side=tk.LEFT, padx=(0, 6))
            self.fast_forward_button = self._icon_button(control_left, "fast_forward", self.fast_forward_playback)
            self.fast_forward_button.pack(side=tk.LEFT, padx=(0, 8))
            self.time_label = ttk.Label(control_right, text="00:00 / 00:00", style="Muted.TLabel")
            self.time_label.pack(side=tk.LEFT, padx=(0, 18))
            controls = control_right
            ttk.Label(controls, text="速度", style="Muted.TLabel").pack(side=tk.LEFT, padx=(10, 4))
            self.speed = tk.StringVar(value="1.0x")
            self.speed_dropdown = RoundedDropdown(
                control_right,
                self.speed,
                choices=("0.5x", "1.0x", "2.0x", "4.0x"),
                command=self.on_speed_selected,
            )
            self.speed_dropdown.pack(side=tk.LEFT)

            self.progress_canvas = tk.Canvas(player_panel, height=28, background="#FFFFFF", highlightthickness=0)
            self.progress_canvas.pack(fill=tk.X, pady=(8, 2))
            self.progress_canvas.bind("<Configure>", lambda _event: self.render_progress())
            self.progress_canvas.bind("<Button-1>", self.on_progress_click)
            self.progress_canvas.bind("<B1-Motion>", self.on_progress_click)

            right_wrapper = tk.Frame(top_work, background="#F4F7FB", width=520)

            # resize_grip 提供比 2px sash 更大的可见拖动命中区。
            resize_grip = tk.Canvas(right_wrapper, width=12, background="#F4F7FB", highlightthickness=0, bd=0,
                                    cursor="sb_h_double_arrow")
            resize_grip.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

            def draw_inspector_resize_grip(event) -> None:
                # 每次高度变化后把握柄重新居中。
                resize_grip.delete("all")
                cy = max(44, event.height // 2)
                self._draw_round_rect(resize_grip, 4, cy - 32, 8, cy + 32, 3, fill="#D8E2EF", outline="#D8E2EF",
                                      tags="grip")
                for offset in (-14, 0, 14):
                    resize_grip.create_oval(4, cy + offset - 2, 8, cy + offset + 2, fill="#8EA0B8", outline="",
                                            tags="grip")

            def drag_inspector_resize_grip(event) -> None:
                # 把屏幕坐标转换成 PanedWindow 局部 x，并夹紧两侧最小宽度。
                total_width = max(1, top_work.winfo_width())
                sash_x = event.x_root - top_work.winfo_rootx()
                sash_x = max(360, min(sash_x, total_width - 300))
                top_work.sash_place(0, sash_x, 0)

            resize_grip.bind("<Configure>", draw_inspector_resize_grip)
            resize_grip.bind("<ButtonPress-1>", drag_inspector_resize_grip)
            resize_grip.bind("<B1-Motion>", drag_inspector_resize_grip)

            right_shell, right = self._rounded_container(right_wrapper, width=500, fill="#FFFFFF", bg="#F4F7FB",
                                                         radius=12, border="#D3DCE8", pad=12)
            right_shell.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            right.pack_propagate(False)
            right_scroll = tk.Canvas(right, background="#FFFFFF", highlightthickness=0, bd=0)

            # 右侧检查器在窄高窗口中仍包含键盘、鼠标、训练和意图四组控件，提供固定纵向滚动条。
            right_scrollbar = AutoHideScrollbar(
                right,
                orient=tk.VERTICAL,
                command=right_scroll.yview,
                width=10,
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
            )
            right_scroll.configure(yscrollcommand=right_scrollbar.set)
            right_scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
            right_scrollbar.pack(
                side=tk.RIGHT,
                fill=tk.Y,
                before=right_scroll,
            )
            right_inner = tk.Frame(right_scroll, background="#FFFFFF")
            right_window = right_scroll.create_window(0, 0, anchor=tk.NW, window=right_inner)

            def update_right_scrollregion(_event=None) -> None:
                # 键盘图和标注控件高度变化后同步滚动范围。
                try:
                    right_scroll.configure(scrollregion=right_scroll.bbox("all"))
                    right_scrollbar.set(*right_scroll.yview())
                except tk.TclError:
                    # 窗口销毁期间可能仍有一个已排队的 Configure 回调。
                    return

            def resize_right_inner(event) -> None:
                # 检查器内容宽度随右栏变化，不引入横向滚动。
                right_scroll.itemconfigure(right_window, width=max(1, event.width))
                update_right_scrollregion()

            def on_right_mousewheel(event) -> str:
                # 鼠标位于检查器任意子控件时统一滚动右栏。
                right_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return "break"

            right_inner.bind("<Configure>", update_right_scrollregion)
            right_scroll.bind("<Configure>", resize_right_inner)
            right_scroll.bind("<MouseWheel>", on_right_mousewheel)
            right_inner.bind("<MouseWheel>", on_right_mousewheel)
            right = right_inner
            ttk.Label(right, text="当前帧检查", style="PanelTitle.TLabel").pack(anchor=tk.W)
            self.keyboard_canvas = tk.Canvas(right, height=116, background="#FFFFFF", highlightthickness=0)
            self.keyboard_canvas.pack(fill=tk.X, pady=(8, 4))
            self.keyboard_canvas.bind("<Configure>", lambda _event: self.render_inspector())
            self.mouse_canvas = tk.Canvas(right, height=68, background="#FFFFFF", highlightthickness=0)
            self.mouse_canvas.pack(fill=tk.X, pady=(0, 4))
            self.mouse_canvas.bind("<Configure>", lambda _event: self.render_inspector())
            self.keyboard_canvas.configure(cursor="hand2")
            self.mouse_canvas.configure(cursor="hand2")
            self.mouse_label = tk.Label(
                right,
                text="鼠标：-",
                background="#FFFFFF",
                foreground="#64748B",
                anchor=tk.W,
                font=("Microsoft YaHei UI", 9),
            )
            self.mouse_label.pack(fill=tk.X)
            self.mouse_label.bind("<Enter>", self.show_mouse_warning_tooltip)
            self.mouse_label.bind("<Leave>", self.hide_mouse_warning_tooltip)
            self.mouse_canvas.bind("<Enter>", self.show_mouse_warning_tooltip)
            self.mouse_canvas.bind("<Leave>", self.hide_mouse_warning_tooltip)

            tk.Label(right, text="操作", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(8, 5))
            action_shell, action_box = self._rounded_container(right, height=74, fill="#FFFFFF", bg="#FFFFFF",
                                                               radius=10, border="#D3DCE8", pad=10)
            action_shell.pack(fill=tk.X)
            self.action_text = tk.Text(action_box, height=3, wrap=tk.WORD, borderwidth=0, background="#F8FAFC")
            self.action_text.pack(fill=tk.X)
            # 操作预览由录制状态派生，禁止用户在未持久化的 Text 控件内直接修改。
            self.action_text.configure(state=tk.DISABLED)

            tk.Label(right, text="当前帧训练", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 5))
            training_shell, training_frame = self._rounded_container(
                right,
                height=116,
                fill="#FFF7F5",
                bg="#FFFFFF",
                radius=10,
                border="#F7C7BE",
                pad=10,
            )
            training_shell.pack(fill=tk.X)
            self.effective_training_label = tk.Label(
                training_frame,
                text="默认：参与训练",
                background="#FCE6E2",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 9),
                anchor=tk.CENTER,
                pady=6,
            )
            self.effective_training_label.pack(fill=tk.X, pady=(4, 7))
            training_commands = tk.Frame(training_frame, background="#FFF7F5")
            training_commands.pack(fill=tk.X)
            self._record_button(
                training_commands,
                "强制使用",
                lambda: self.set_current_frame_training_override(TRAINING_MODE_INCLUDE),
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
            self._record_button(
                training_commands,
                "强制废弃",
                lambda: self.set_current_frame_training_override(TRAINING_MODE_EXCLUDE),
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
            self._record_button(
                training_commands,
                "恢复继承",
                self.clear_current_frame_training_override,
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

            tk.Label(right, text="意图", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 5))
            intent_shell, intent_frame = self._rounded_container(
                right,
                height=116,
                fill="#FFFFFF",
                bg="#FFFFFF",
                radius=10,
                border="#D3DCE8",
                pad=10,
            )
            intent_shell.pack(fill=tk.X)
            self.effective_intent_label = tk.Label(
                intent_frame,
                text="未标注：-",
                background="#E7F6EC",
                foreground="#0F172A",
                font=("Microsoft YaHei UI", 9),
                anchor=tk.CENTER,
                pady=6,
            )
            self.effective_intent_label.pack(fill=tk.X, pady=(4, 7))
            intent_commands = tk.Frame(intent_frame, background="#FFFFFF")
            intent_commands.pack(fill=tk.X)
            self._record_button(
                intent_commands,
                "文字覆盖",
                self.save_frame_intent_override,
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
            self._record_button(
                intent_commands,
                "显式置空",
                self.set_frame_intent_empty,
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
            self._record_button(
                intent_commands,
                "恢复继承",
                self.clear_frame_intent_override,
                primary=False,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

            self.root.after(0, lambda: self._bind_mousewheel_tree(right_inner, on_right_mousewheel))

            # 播放器吸收窗口新增宽度；检查器保持请求宽度，最大化时不会被无意义拉伸。
            top_work.add(center, minsize=360, stretch="always")
            top_work.add(right_wrapper, minsize=300, stretch="never")

            # ------------------------------- 底部虚拟化关键帧画廊 -------------------------------
            gallery_shell, gallery_panel = self._rounded_container(workspace, height=178, fill="#FFFFFF", bg="#F4F7FB",
                                                                   radius=12, border="#D3DCE8", pad=10)
            gallery_shell.pack(fill=tk.X, pady=(22, 0))
            self.gallery_canvas = tk.Canvas(gallery_panel, height=152, background="#FFFFFF", highlightthickness=0)
            self.gallery_canvas.configure(xscrollcommand=self.on_gallery_xscroll)
            self.gallery_canvas.pack(fill=tk.X)
            self.gallery_canvas.bind("<Configure>", lambda _event: self.render_gallery())
            self.gallery_scroll_first = 0.0
            self.gallery_scroll_last = 1.0
            self.gallery_canvas.bind("<ButtonPress-1>", self.on_gallery_press)
            self.gallery_canvas.bind("<B1-Motion>", self.on_gallery_drag)
            self.gallery_canvas.bind("<ButtonRelease-1>", self.on_gallery_release)

        def _build_training_tab(self) -> None:
            # ------------------------------- 构造训练配置、可视化和状态工作区 -------------------------------
            tk = self.tk
            root = tk.Frame(self.training_tab, background="#F4F7FB")
            root.pack(fill=tk.BOTH, expand=True)

            rail_shell, rail = self._rounded_container(root, width=330, fill="#FFFFFF", bg="#F4F7FB", radius=14,
                                                       border="#D3DCE8", pad=8)
            rail_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(22, 25), pady=(26, 24))
            rail.pack_propagate(False)

            # 底部主操作固定可见，配置字段放进独立滚动区，低分辨率窗口不会截断按钮。
            rail_footer = tk.Frame(rail, background="#FFFFFF")
            rail_footer.pack(side=tk.BOTTOM, fill=tk.X, padx=23)

            rail_scroll = tk.Canvas(rail, background="#FFFFFF", highlightthickness=0, bd=0)

            # 高级训练参数超过最小窗口高度时显示稳定滚动入口，底部训练按钮继续固定可见。
            training_scrollbar = AutoHideScrollbar(
                rail,
                orient=tk.VERTICAL,
                command=rail_scroll.yview,
                width=10,
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
            )
            rail_scroll.configure(yscrollcommand=training_scrollbar.set)
            rail_scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(23, 6), pady=(22, 0))
            training_scrollbar.pack(
                side=tk.RIGHT,
                fill=tk.Y,
                padx=(0, 12),
                pady=(22, 0),
                before=rail_scroll,
            )

            rail_inner = tk.Frame(rail, background="#FFFFFF")
            rail_window = rail_scroll.create_window(0, 0, anchor=tk.NW, window=rail_inner)

            def update_training_scrollregion(_event=None) -> None:
                # 内容尺寸变化后刷新滚动范围。
                try:
                    rail_scroll.configure(scrollregion=rail_scroll.bbox("all"))
                    training_scrollbar.set(*rail_scroll.yview())
                except tk.TclError:
                    # 隐藏训练页可能在主窗口销毁时收到最后一个 Configure。
                    return

            def resize_training_inner(event) -> None:
                # 配置内容宽度跟随左栏，避免横向滚动和输入框截断。
                rail_scroll.itemconfigure(rail_window, width=max(1, event.width))
                update_training_scrollregion()

            def on_training_mousewheel(event) -> str:
                # Windows 鼠标滚轮每格通常是 120，换算为 Tk units。
                rail_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
                return "break"

            rail_inner.bind("<Configure>", update_training_scrollregion)
            rail_scroll.bind("<Configure>", resize_training_inner)
            rail_scroll.bind("<MouseWheel>", on_training_mousewheel)
            rail_inner.bind("<MouseWheel>", on_training_mousewheel)

            tk.Label(rail_inner, text="训练配置", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 10))

            self._record_label(rail_inner, "录制会话目录")
            self._record_entry(rail_inner, self.training_session_dirs).pack(fill=tk.X)
            session_buttons = tk.Frame(rail_inner, background="#FFFFFF")
            session_buttons.pack(fill=tk.X, pady=(12, 18))
            self._record_button(session_buttons, "添加", self.add_training_session_dir, primary=False).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=3)
            self._record_button(session_buttons, "清空", self.clear_training_session_dirs, primary=False).pack(
                side=tk.LEFT, fill=tk.X, expand=True, ipady=3)

            self._record_label(rail_inner, "基础模型目录")
            self._record_entry(rail_inner, self.training_model_path).pack(fill=tk.X)
            self._record_label(rail_inner, "输出 / 恢复目录")
            self._record_entry(rail_inner, self.training_output_dir).pack(fill=tk.X)

            small = tk.Frame(rail_inner, background="#FFFFFF")
            small.pack(fill=tk.X, pady=(4, 8))
            self._record_small_entry(small, "目标轮数", self.training_target_epochs, 0)
            self._record_small_entry(small, "上下文 Token", self.training_max_context_tokens, 1)

            batch = tk.Frame(rail_inner, background="#FFFFFF")
            batch.pack(fill=tk.X, pady=(0, 8))
            self._record_small_entry(batch, "微批大小", self.training_micro_batch_size, 0)
            self._record_small_entry(batch, "梯度累积", self.training_gradient_accumulation_steps, 1)
            save_row = tk.Frame(rail_inner, background="#FFFFFF")
            save_row.pack(fill=tk.X, pady=(0, 8))
            self._record_small_entry(save_row, "完整保存步数", self.training_full_save_interval_steps, 0)
            self._record_small_entry(save_row, "重算层数", self.training_checkpoint_recompute_layers, 1)
            self._record_label(rail_inner, "LoRA 秩")
            self._record_entry(rail_inner, self.training_lora_rank).pack(fill=tk.X, pady=(0, 8))

            self._record_label(rail_inner, "监督策略")
            supervision_menu = RoundedDropdown(
                rail_inner,
                self.training_supervision_policy,
                choices=("keyframes", "all"),
            )
            supervision_menu.pack(fill=tk.X, pady=(0, 8))

            advanced = tk.Frame(rail_inner, background="#FFFFFF")
            advanced.pack(fill=tk.X, pady=(0, 10))
            self._record_label(advanced, "高级显存参数")
            self._record_label(advanced, "学习率")
            self._record_entry(advanced, self.training_learning_rate).pack(fill=tk.X, pady=(0, 6))
            self._record_label(advanced, "显存常驻参数上限（GB）")
            self._record_entry(advanced, self.training_max_resident_parameter_gb).pack(fill=tk.X, pady=(0, 6))
            self._record_label(advanced, "冻结参数锁页内存（GB）")
            self._record_entry(advanced, self.training_pinned_frozen_parameter_gb).pack(fill=tk.X, pady=(0, 6))
            self._record_label(advanced, "KV 缓存块 Token 数")
            self._record_entry(advanced, self.training_continuous_cache_block_size).pack(fill=tk.X, pady=(0, 6))
            tk.Checkbutton(
                advanced,
                text="输出调试计时",
                variable=self.training_debug_profile,
                background="#FFFFFF",
                activebackground="#FFFFFF",
                foreground="#0F172A",
                selectcolor="#FFFFFF",
                anchor=tk.W,
            ).pack(fill=tk.X)
            self._record_label(advanced, "计时采样步数")
            self._record_entry(advanced, self.training_profile_steps).pack(fill=tk.X, pady=(0, 6))

            # 最后一个高级参数滚到视口底部时仍与固定训练按钮保持清晰间距。
            tk.Frame(rail_inner, background="#FFFFFF", height=14).pack(fill=tk.X)

            self.training_start_button = self._record_button(
                rail_footer,
                "开始训练",
                self.start_training,
                primary=True,
            )
            self.training_start_button.pack(fill=tk.X, ipady=5, pady=(8, 20))

            # Canvas 内嵌窗口在 Windows Tk 下可能越过视口边缘绘制；footer 覆盖其底部并保持主操作在最上层。
            rail_footer.lift()

            # 子控件创建完成后递归绑定滚轮，鼠标位于输入框/标签上也可滚动配置区。
            self.root.after(0, lambda: self._bind_mousewheel_tree(rail_inner, on_training_mousewheel))

            center = tk.Frame(root, background="#F4F7FB")
            center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 22), pady=(26, 24))
            loss_shell, loss_panel = self._rounded_container(center, fill="#FFFFFF", bg="#F4F7FB", radius=14,
                                                             border="#D3DCE8", pad=8)
            loss_shell.pack(fill=tk.BOTH, expand=True, pady=(0, 18))
            tk.Label(loss_panel, text="损失曲线与明细", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, padx=18, pady=(16, 4))
            self.training_loss_canvas = tk.Canvas(loss_panel, background="#FFFFFF", highlightthickness=0, height=150)

            # 图表吸收表格之外的剩余高度；最小窗口下仍为六行损失明细保留稳定空间。
            self.training_loss_canvas.pack(fill=tk.BOTH, expand=True, padx=22, pady=(0, 8))

            # 自绘标签表格使用当前页面同一配色，避免 Windows 原生 Treeview 表头破坏视觉一致性。
            self.training_loss_table = tk.Frame(loss_panel, background="#FFFFFF")
            self.training_loss_table.pack(fill=tk.X, padx=22, pady=(0, 18))

            # 前四列各占一份宽度，会话列占两份；窄中央栏下所有表头仍能完整显示。
            for column in range(5):
                self.training_loss_table.grid_columnconfigure(column, weight=2 if column == 4 else 1, uniform="loss")

            for column, heading in enumerate(("步数", "轮次", "位置", "损失", "会话")):
                # 表头固定一行浅色背景，并与下方数据列使用同一 grid 坐标。
                tk.Label(
                    self.training_loss_table,
                    text=heading,
                    background="#F3F6FA",
                    foreground="#475569",
                    font=("Microsoft YaHei UI", 8, "bold"),
                    anchor=tk.W,
                    padx=5,
                    pady=3,
                ).grid(row=0, column=column, sticky=tk.EW)

            # 六行 StringVar 在页面生命周期内固定复用，指标轮询只更新文本，不创建/销毁 Tcl 控件。
            loss_row_vars: list[tuple[Any, ...]] = []
            for row_index in range(6):
                row_vars = tuple(tk.StringVar(value="") for _column in range(5))
                loss_row_vars.append(row_vars)
                row_background = "#FFFFFF" if row_index % 2 == 0 else "#F8FAFC"
                for column, value_var in enumerate(row_vars):
                    tk.Label(
                        self.training_loss_table,
                        textvariable=value_var,
                        background=row_background,
                        foreground="#0F172A",
                        font=("Microsoft YaHei UI", 8),
                        anchor=tk.W,
                        padx=5,
                        pady=2,
                    ).grid(row=row_index + 1, column=column, sticky=tk.EW)
            self.training_loss_row_vars = tuple(loss_row_vars)
            self.training_loss_canvas.bind("<Configure>", self.render_training_loss_canvas)

            timeline_shell, timeline_panel = self._rounded_container(center, height=245, fill="#FFFFFF", bg="#F4F7FB",
                                                                     radius=14, border="#D3DCE8", pad=8)
            timeline_shell.pack(fill=tk.X)
            timeline_shell.pack_propagate(False)
            tk.Label(timeline_panel, text="训练轮次与会话时间线", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, padx=18, pady=(16, 4))
            self.training_timeline_canvas = tk.Canvas(timeline_panel, background="#FFFFFF", highlightthickness=0,
                                                      height=150)
            self.training_timeline_canvas.pack(fill=tk.X, expand=True, padx=22, pady=(0, 12))
            self.training_timeline_canvas.bind("<Configure>", self.render_training_timeline_canvas)

            right_shell, right = self._rounded_container(root, width=430, fill="#FFFFFF", bg="#F4F7FB", radius=14,
                                                         border="#D3DCE8", pad=8)
            right_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 22), pady=(26, 24))
            right.pack_propagate(False)
            right_inner = tk.Frame(right, background="#FFFFFF")
            right_inner.pack(fill=tk.BOTH, expand=True, padx=20, pady=22)
            tk.Label(right_inner, text="状态与产物", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 12))
            self.training_status_box = tk.Text(right_inner, height=10, background="#F8FAFC", foreground="#0F172A",
                                               relief=tk.FLAT, font=("Consolas", 9))
            self.training_status_box.pack(fill=tk.X, pady=(0, 14))
            self.training_status_box.insert(
                "1.0",
                "训练参数策略：-\n训练步：-\n当前会话：-\n轮内位置：-\nKV 缓存：-\n"
                "缓存 Token：-\nKV 块：-\n最近检查点：-\n",
            )
            self.training_status_box.configure(state=tk.DISABLED)
            tk.Label(right_inner, text="最近输出", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 8))
            self.training_output_box = tk.Text(right_inner, height=6, background="#F8FAFC", foreground="#0F172A",
                                               relief=tk.FLAT, font=("Consolas", 8))
            self.training_output_box.pack(fill=tk.X, pady=(0, 14))
            self.training_output_box.insert("1.0", "等待输出")
            self.training_output_box.configure(state=tk.DISABLED)
            tk.Label(right_inner, text="显存 / 内存", background="#FFFFFF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 10, "bold")).pack(anchor=tk.W, pady=(2, 8))
            self.training_memory_canvas = tk.Canvas(right_inner, background="#FFFFFF", highlightthickness=0, height=104)
            self.training_memory_canvas.pack(fill=tk.X, pady=(0, 16))
            self.training_memory_canvas.bind("<Configure>", self.render_training_memory_canvas)
            control = tk.Frame(right_inner, background="#FFFFFF")
            control.pack(fill=tk.X, pady=(0, 18))
            self._record_button(control, "继续训练", self.resume_training, primary=False).pack(side=tk.LEFT, fill=tk.X,
                                                                                               expand=True,
                                                                                               padx=(0, 10), ipady=4)
            self._record_button(control, "停止训练", self.stop_training, primary=False).pack(side=tk.LEFT, fill=tk.X,
                                                                                             expand=True, ipady=4)
            tk.Label(right_inner, textvariable=self.training_progress_text, background="#EAF8EF", foreground="#0F172A",
                     font=("Microsoft YaHei UI", 9), anchor=tk.W, justify=tk.LEFT, wraplength=360, padx=12,
                     pady=10).pack(fill=tk.X)
            tk.Label(right_inner, textvariable=self.training_status_text, background="#FFFFFF", foreground="#64748B",
                     font=("Microsoft YaHei UI", 9), anchor=tk.W, wraplength=360, justify=tk.LEFT).pack(fill=tk.X,
                                                                                                        pady=(12, 0))

        def _labeled_entry(self, parent, label: str, var) -> None:
            # 训练页旧式表单项由标题和横向自适应 Entry 组成。
            self.ttk.Label(parent, text=label, style="Muted.TLabel").pack(anchor=self.tk.W, pady=(8, 2))
            self.ttk.Entry(parent, textvariable=var).pack(fill=self.tk.X)

        def _small_labeled_entry(self, parent, label: str, var, column: int) -> None:
            # 两列紧凑参数项各自占据等权 grid 列。
            box = self.ttk.Frame(parent, style="Rail.TFrame")
            box.grid(row=0, column=column, sticky=self.tk.EW, padx=(0 if column == 0 else 6, 0))
            parent.grid_columnconfigure(column, weight=1)
            self.ttk.Label(box, text=label, style="Muted.TLabel").pack(anchor=self.tk.W)
            self.ttk.Entry(box, textvariable=var, width=10).pack(fill=self.tk.X)

        def _record_label(self, parent, text: str) -> None:
            # 录制页标签统一使用中性次级文字，避免各字段自行声明不一致样式。
            self.tk.Label(
                parent,
                text=text,
                background="#FFFFFF",
                foreground="#64748B",
                font=("Microsoft YaHei UI", 9),
            ).pack(anchor=self.tk.W, pady=(7, 3))

        def _record_entry(self, parent, var):
            # 录制页文本框统一使用支持圆角和原生输入法的组合控件。
            return RoundedEntry(parent, var)

        def _record_small_entry(
                self,
                parent,
                label: str,
                var,
                column: int,
                *,
                vertical_padding: tuple[int, int] = (14, 10),
        ) -> None:
            # 紧凑录制参数项由独立两列 grid 承载，窗口变宽时平均分配额外空间。
            box = self.tk.Frame(parent, background="#FFFFFF")
            box.grid(
                row=0,
                column=column,
                sticky=self.tk.EW,
                padx=(0 if column == 0 else 24, 0),
                pady=vertical_padding,
            )
            parent.grid_columnconfigure(column, weight=1)
            self.tk.Label(
                box,
                text=label,
                background="#FFFFFF",
                foreground="#64748B",
                font=("Microsoft YaHei UI", 9),
            ).pack(anchor=self.tk.W, pady=(0, 6))
            self._record_entry(box, var).pack(fill=self.tk.X)

        def _record_button(self, parent, text: str, command, *, primary: bool):
            # 页面命令统一创建 RoundedButton，键盘和鼠标行为由控件内部保证一致。
            return RoundedButton(parent, text, command, primary=primary)

        def _bind_mousewheel_tree(self, widget, callback) -> None:
            # Tk 的滚轮事件只发送给指针下控件；递归绑定整个容器树才能让表单任意位置都可滚动。
            try:
                widget.bind("<MouseWheel>", callback, add="+")
            except Exception:
                # 已销毁或不支持 bind 的子控件不影响其它控件注册。
                return
            for child in widget.winfo_children():
                # 子树在页面构造完成后固定，此递归只执行一次。
                self._bind_mousewheel_tree(child, callback)

        def _icon_button(self, parent, kind: str, command):
            # 播放器工具按钮使用图标 Canvas，稳定占用 38x32 像素且不随文本变化。
            canvas = self.tk.Canvas(
                parent,
                width=38,
                height=32,
                background="#FFFFFF",
                # 播放/快进图标是实际命令按钮，必须支持 Tab、回车和空格操作。
                takefocus=1,
                highlightthickness=2,
                highlightbackground="#FFFFFF",
                highlightcolor="#0B5CAD",
                bd=0,
                cursor="hand2",
            )
            canvas._gui_icon_kind = kind
            canvas._gui_icon_hover = False

            def redraw(_event=None) -> None:
                # Configure 只根据最终 Canvas 尺寸重新生成图标。
                self._draw_icon_button(canvas)

            def enter(_event=None) -> None:
                # 指针进入后显示轻量 hover 底色。
                canvas._gui_icon_hover = True
                self._draw_icon_button(canvas)

            def leave(_event=None) -> None:
                # 指针离开恢复普通图标状态。
                canvas._gui_icon_hover = False
                self._draw_icon_button(canvas)

            def invoke(_event=None) -> str:
                # 鼠标和键盘共用一个执行入口；点击后保留焦点，便于连续控制播放器。
                canvas.focus_set()
                command()
                return "break"

            canvas.bind("<Configure>", redraw)
            canvas.bind("<Enter>", enter)
            canvas.bind("<Leave>", leave)
            canvas.bind("<Button-1>", invoke)
            canvas.bind("<Return>", invoke)
            canvas.bind("<space>", invoke)
            self.root.after(0, redraw)
            return canvas

        def _draw_icon_button(self, canvas) -> None:
            # ------------------------------- 准备离屏高分辨率图标 -------------------------------
            canvas.delete("all")
            drawable_width, drawable_height = canvas_drawable_size(canvas)
            width = max(38, drawable_width)
            height = max(32, drawable_height)
            hover = bool(getattr(canvas, "_gui_icon_hover", False))
            kind = str(getattr(canvas, "_gui_icon_kind", ""))
            scale = 4
            image = self.Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 0))
            try:
                draw = self.ImageDraw.Draw(image) if hasattr(self, "ImageDraw") else None
                if draw is None:
                    from PIL import ImageDraw

                    self.ImageDraw = ImageDraw
                    draw = self.ImageDraw.Draw(image)

                # active 只用于快进按钮；普通 hover 使用更弱的中性背景。
                active = kind == "fast_forward" and self.fast_forward_active
                if hover or active:
                    bg = "#EAF3FF" if active else "#F2F7FD"
                    draw.rounded_rectangle(
                        (2 * scale, 2 * scale, (width - 2) * scale, (height - 2) * scale),
                        radius=8 * scale,
                        fill=bg,
                    )

                # ------------------------------- 绘制播放或快进符号 -------------------------------
                icon = "#2F80ED" if active else "#5B6B82"
                cx = width * scale // 2
                cy = height * scale // 2
                if kind == "play_pause" and self.playing:
                    bar_w = 4 * scale
                    bar_h = 15 * scale
                    gap = 4 * scale
                    radius = 1 * scale
                    draw.rounded_rectangle((cx - gap - bar_w, cy - bar_h // 2, cx - gap, cy + bar_h // 2),
                                           radius=radius, fill=icon)
                    draw.rounded_rectangle((cx + gap, cy - bar_h // 2, cx + gap + bar_w, cy + bar_h // 2),
                                           radius=radius, fill=icon)
                elif kind == "play_pause":
                    draw.polygon(
                        [
                            (cx - 5 * scale, cy - 9 * scale),
                            (cx - 5 * scale, cy + 9 * scale),
                            (cx + 10 * scale, cy),
                        ],
                        fill=icon,
                    )
                elif kind == "fast_forward":
                    draw.polygon(
                        [
                            (cx - 12 * scale, cy - 8 * scale),
                            (cx - 12 * scale, cy + 8 * scale),
                            (cx - 1 * scale, cy),
                        ],
                        fill=icon,
                    )
                    draw.polygon(
                        [
                            (cx - 1 * scale, cy - 8 * scale),
                            (cx - 1 * scale, cy + 8 * scale),
                            (cx + 10 * scale, cy),
                        ],
                        fill=icon,
                    )

                # PhotoImage 会复制缩放后的像素；创建完成后 Pillow 两级位图都可以立即释放。
                resized_image = image.resize((width, height), self.Image.Resampling.LANCZOS)
                try:
                    photo = self.ImageTk.PhotoImage(resized_image)
                finally:
                    resized_image.close()
            finally:
                image.close()

            # Canvas 属性持有唯一 PhotoImage 强引用，下一次 redraw 会自然释放旧 Tk 图像。
            canvas._gui_icon_photo = photo
            canvas.create_image(0, 0, anchor=self.tk.NW, image=photo)

        def _render_playback_controls(self) -> None:
            # 控件尚未构造时安全跳过；构造后只重绘两个固定图标。
            if hasattr(self, "play_pause_button"):
                self._draw_icon_button(self.play_pause_button)
            if hasattr(self, "fast_forward_button"):
                self._draw_icon_button(self.fast_forward_button)

        def _rounded_container(
                self,
                parent,
                *,
                width: int | None = None,
                height: int | None = None,
                fill: str = "#FFFFFF",
                bg: str = "#F4F7FB",
                radius: int = 8,
                border: str = "#D3DCE8",
                pad: int = 8,
        ):
            # 面板和卡片统一最多 8px 圆角，保持工作台界面紧凑、克制。
            radius = max(1, min(int(radius), 8))

            canvas = self.tk.Canvas(
                parent,
                width=width if width is not None else 1,
                height=height if height is not None else 1,
                background=bg,
                highlightthickness=0,
                bd=0,
            )
            inner = self.tk.Frame(canvas, background=fill)
            window = canvas.create_window(pad, pad, anchor=self.tk.NW, window=inner)

            def redraw(event) -> None:
                # 每次容器尺寸改变都重绘背景，并让内部 Frame 精确填满 padding 以内区域。
                canvas.delete("rounded_bg")
                self._draw_round_rect(
                    canvas,
                    1,
                    1,
                    max(2, event.width - 1),
                    max(2, event.height - 1),
                    radius,
                    fill=fill,
                    outline=border,
                    tags="rounded_bg",
                )
                canvas.tag_lower("rounded_bg")
                canvas.itemconfigure(window, width=max(1, event.width - pad * 2), height=max(1, event.height - pad * 2))

            canvas.bind("<Configure>", redraw)
            return canvas, inner

        def _draw_round_rect(
                self,
                canvas,
                x1: int,
                y1: int,
                x2: int,
                y2: int,
                radius: int,
                *,
                fill: str,
                outline: str,
                tags: str | tuple[str, ...],
        ) -> None:
            # 应用内所有圆角形状复用同一绘制实现，避免按钮、面板和画廊卡片边界算法分叉。
            draw_round_rect(
                canvas,
                x1,
                y1,
                x2,
                y2,
                radius,
                fill=fill,
                outline=outline,
                tags=tags,
            )

        def _draw_progress_handle(self, canvas, x: int, y: int, attr_name: str) -> None:
            # ------------------------------- 绘制抗锯齿时间轴手柄 -------------------------------
            size = 17
            photo = getattr(self, attr_name, None)

            # 手柄尺寸和颜色固定；每个 Canvas 只创建一次 Tk 图像，播放逐帧重绘直接复用。
            if photo is None:
                scale = 4
                image = self.Image.new("RGBA", (size * scale, size * scale), (255, 255, 255, 0))
                try:
                    draw = self.ImageDraw.Draw(image) if hasattr(self, "ImageDraw") else None
                    if draw is None:
                        from PIL import ImageDraw

                        self.ImageDraw = ImageDraw
                        draw = self.ImageDraw.Draw(image)

                    # 先按 4 倍尺寸绘制，再缩小获得比 Tk 原生椭圆更稳定的边缘。
                    inset = 3 * scale
                    draw.ellipse(
                        (inset, inset, size * scale - inset - 1, size * scale - inset - 1),
                        fill="#FFFFFF",
                        outline="#2F80ED",
                        width=2 * scale,
                    )
                    resized_image = image.resize((size, size), self.Image.Resampling.LANCZOS)
                    try:
                        photo = self.ImageTk.PhotoImage(resized_image)
                    finally:
                        resized_image.close()
                finally:
                    image.close()

                # attr_name 保存该 Canvas 的稳定 Tk 图片引用，后续重绘不再分配 Pillow/Tcl 对象。
                setattr(self, attr_name, photo)

            # create_image 只创建轻量 Canvas item，photo 像素 storage 始终复用。
            canvas.create_image(x, y, image=photo)

        def _set_output_mode(self, value: str) -> None:
            # 先更新唯一 StringVar，再统一刷新两个互斥模式按钮。
            self.output_mode.set(value)
            self._render_output_mode()

        def _render_output_mode(self) -> None:
            # 页面构造早期按钮尚不存在时不执行视觉更新。
            if not hasattr(self, "continue_mode_button"):
                return
            for value, button in (("continue", self.continue_mode_button), ("overwrite", self.overwrite_mode_button)):
                # active 模式使用实心蓝底，另一模式保持白底描边。
                active = self.output_mode.get() == value
                button.configure(
                    background="#2176D2" if active else "#FFFFFF",
                    activebackground="#1D67B8" if active else "#F2F6FB",
                    foreground="#FFFFFF" if active else "#0F172A",
                    activeforeground="#FFFFFF" if active else "#0F172A",
                    highlightbackground="#2176D2" if active else "#CBD5E1",
                    highlightcolor="#2176D2" if active else "#CBD5E1",
                )

        def render_training_action_space_buttons(self) -> None:
            # 标注页尚未完成构造时没有 action-space 按钮。
            if not hasattr(self, "absolute_action_space_button"):
                return
            for value, button in (
                    ("absolute_pointer", self.absolute_action_space_button),
                    ("relative_mouse", self.relative_action_space_button),
            ):
                # 当前 session action space 使用实心按钮表示，其余选项保持中性。
                active = self.training_action_space.get() == value
                button.configure(
                    background="#2176D2" if active else "#FFFFFF",
                    activebackground="#1D67B8" if active else "#F2F6FB",
                    foreground="#FFFFFF" if active else "#0F172A",
                    activeforeground="#FFFFFF" if active else "#0F172A",
                    highlightbackground="#2176D2" if active else "#CBD5E1",
                    highlightcolor="#2176D2" if active else "#CBD5E1",
                )

        def set_training_action_space(self, value: str) -> None:
            # 生产协议只支持绝对指针和相对鼠标两种空间，非法值不能写入 session metadata。
            if value not in ("absolute_pointer", "relative_mouse"):
                raise ValueError(f"unsupported action space: {value}")
            self.training_action_space.set(value)
            self.render_training_action_space_buttons()
            if self.review_state is None:
                return

            # action space 只涉及 session metadata，写盘后仅刷新 session.json，不重扫帧和 JSONL。
            try:
                write_training_action_space(self.review_state.session_dir, value)
                self._reload_review_session_metadata()
            except Exception as exc:
                # 写入失败时恢复界面选择为磁盘中的现有值。
                self.training_action_space.set(training_action_space_from_session(self.review_state.session))
                self.render_training_action_space_buttons()
                self.messagebox.showerror("坐标空间保存失败", str(exc))
                return

            self.training_action_space.set(training_action_space_from_session(self.review_state.session))
            self.render_training_action_space_buttons()
            self.render_selected_step()
            self.status.set("训练坐标空间已保存")

        def choose_output_dir(self) -> None:
            # 目录选择器从当前输出目录的父目录打开，取消时保持原值。
            selected = self.filedialog.askdirectory(initialdir=str(Path(self.output_dir.get()).parent))
            if selected:
                self.output_dir.set(selected)

        def choose_session_dir(self) -> None:
            # 标注会话选择器只更新输入框；用户点击载入后才异步读取时间轴。
            selected = self.filedialog.askdirectory(initialdir=str(Path(self.session_dir.get()).parent))
            if selected:
                self.session_dir.set(selected)

        def add_training_session_dir(self) -> None:
            # 训练数据目录按界面顺序追加，并用分号保存到单个 StringVar。
            initial = self._training_session_dir_list()
            initialdir = str(initial[-1].parent if initial else Path(self.training_session_dirs.get() or ".").parent)
            selected = self.filedialog.askdirectory(initialdir=initialdir)
            if not selected:
                return
            values = [str(path) for path in initial]
            if selected not in values:
                values.append(selected)
            self.training_session_dirs.set(";".join(values))
            self.render_training_timeline_canvas()

        def clear_training_session_dirs(self) -> None:
            # 清空目录后立即重绘降级时间轴，不能继续展示旧 session 摘要。
            self.training_session_dirs.set("")
            self.render_training_timeline_canvas()

        def start_training(self) -> None:
            # 命令构造和配置错误在创建子进程前同步反馈。
            try:
                argv = self._training_command()
            except Exception as exc:
                self.messagebox.showerror("训练配置错误", str(exc))
                return
            self._run_training_subprocess(argv, "训练已启动")

        def resume_training(self) -> None:
            # 恢复与开始使用同一生产命令；训练 CLI 根据模型目录中状态自动选择从零或 resume。
            self.start_training()

        def stop_training(self) -> None:
            # 没有活动进程时只更新状态，不创建空终止线程。
            if self.training_process is None:
                self.training_status_text.set("没有正在运行的训练进程")
                return

            # 已有终止任务时忽略重复点击，避免并发 taskkill/wait 同一个 Popen。
            if self.training_stop_thread is not None and self.training_stop_thread.is_alive():
                self.training_status_text.set("正在停止训练进程")
                return

            # process 固定本次请求对象；后续即使启动了新训练，旧线程也不能终止新进程。
            process = self.training_process
            self.training_stop_requested = True
            self.training_status_text.set("正在停止训练进程；当前未完成轮次的训练效果可能丢失")
            self.status.set("正在停止训练")

            def worker() -> None:
                # 终止和 wait 都可能阻塞，只能在后台执行；同一把锁与 on_close 串行化。
                error_message = ""
                try:
                    with self.training_termination_lock:
                        terminate_process_tree(process)
                except Exception as exc:
                    error_message = str(exc)

                # 最终状态只能由 Tk 主线程提交。
                self._post_ui_callback(
                    lambda child=process, message=error_message: self._finish_training_stop(child, message)
                )

            # 每次停止请求只保留一个明确线程引用，窗口关闭时可等待其释放系统进程句柄。
            self.training_stop_process = process
            self.training_stop_thread = threading.Thread(
                target=worker,
                name="training-process-terminator",
                daemon=True,
            )

            try:
                self.training_stop_thread.start()
            except Exception as exc:
                # 启动失败时没有后台消费者，清空引用并保留活动进程供用户重试或关闭窗口处理。
                self.training_stop_thread = None
                self.training_stop_process = None
                self.training_status_text.set(f"停止线程启动失败：{exc}")
                self.status.set("训练停止失败")
                return

        def _finish_training_stop(self, process: subprocess.Popen, error_message: str) -> None:
            # 只释放与当前回调绑定的终止任务；旧回调不能清空后来进程的停止线程。
            if self.training_stop_process is process:
                self.training_stop_thread = None
                self.training_stop_process = None

            # 旧训练的停止结果不能覆盖后来启动的新进程状态。
            if self.training_process is not process:
                return

            if process.poll() is None:
                # 终止失败且进程仍存活时保留句柄和停止能力，不能向用户误报已停止。
                detail = error_message or "终止请求返回后进程仍在运行"
                self.training_status_text.set(f"停止训练失败：{detail}")
                self.status.set("训练停止失败；进程仍在运行")
                self.messagebox.showerror(
                    "停止训练失败",
                    "训练进程仍在运行，客户端已保留进程句柄。请重试停止或关闭客户端。\n\n"
                    f"{detail}",
                )
                return

            # stdout reader 会负责消费尾部日志并调用统一完成入口；这里只展示收尾状态。
            self.training_status_text.set("训练进程已终止，正在收尾日志")
            self.status.set("训练进程已终止")

        def _training_session_dir_list(self) -> list[Path]:
            # 同时接受分号和换行分隔，空项不会进入生产命令。
            raw = self.training_session_dirs.get().replace("\n", ";")
            return [Path(item.strip()) for item in raw.split(";") if item.strip()]

        def _training_command(self) -> list[str]:
            # ------------------------------- 收集训练页表单 -------------------------------
            session_dirs = self._training_session_dir_list()
            if not session_dirs:
                raise ValueError("至少选择一个 session 目录")

            # output_dir 和全部参数保持字符串原值，最终合法性由训练 CLI 统一校验。
            output_dir = Path(self.training_output_dir.get())

            # 这里只组装唯一生产入口，不暴露旧 backend/mode 分支。
            argv, metrics_path = build_production_training_command(
                session_dirs=session_dirs,
                model_path=self.training_model_path.get(),
                output_dir=output_dir,
                target_epochs=self.training_target_epochs.get(),
                max_context_tokens=self.training_max_context_tokens.get(),
                max_resident_parameter_gb=self.training_max_resident_parameter_gb.get(),
                pinned_frozen_parameter_gb=self.training_pinned_frozen_parameter_gb.get(),
                continuous_cache_block_size_tokens=self.training_continuous_cache_block_size.get(),
                micro_batch_size=self.training_micro_batch_size.get(),
                gradient_accumulation_steps=self.training_gradient_accumulation_steps.get(),
                checkpoint_recompute_layers=self.training_checkpoint_recompute_layers.get(),
                lora_rank=self.training_lora_rank.get(),
                supervision_policy=self.training_supervision_policy.get(),
                full_save_interval_steps=self.training_full_save_interval_steps.get(),
                learning_rate=self.training_learning_rate.get(),
                debug_profile=bool(self.training_debug_profile.get()),
                profile_steps=self.training_profile_steps.get(),
            )

            # 训练页图表随后从同一个 metrics_path 读取增量指标。
            self.training_metrics_path.set(str(metrics_path))
            return argv

        def _run_training_subprocess(self, argv: Sequence[str], status: str) -> None:
            # training_process 在 Popen 返回后立即写入；主线程因此可以可靠阻止重复启动。
            if self.training_process is not None:
                self.training_status_text.set("训练进程已经在运行")
                return

            # 上一进程的终止线程完全退出前不启动新训练，避免旧 taskkill 与新进程生命周期交叠。
            if self.training_stop_thread is not None and self.training_stop_thread.is_alive():
                self.training_status_text.set("上一训练进程仍在完成停止，请稍后再启动")
                return

            # ------------------------------- 在主线程创建子进程 -------------------------------
            log_path = Path(self.training_output_dir.get()) / "training-subprocess.log"
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"

            try:
                # 日志目录创建失败也属于启动失败，不能在尚未设置状态时从 Tk callback 向外泄漏异常。
                log_path.parent.mkdir(parents=True, exist_ok=True)

                # Popen 本身不等待训练；放在主线程可消除“窗口关闭后 worker 才启动进程”的竞态。
                process = subprocess.Popen(
                    list(argv),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
            except Exception as exc:
                self.training_status_text.set(f"训练进程启动失败：{exc}")
                self.status.set("训练启动失败")
                return

            # 进程句柄先发布，再启动日志消费线程；Stop 和 on_close 此时已经可以终止它。
            self.training_process = process

            # 新进程尚未产生 stdout；清空上一轮快照，reader 若立即失效，兜底轮询也不会展示旧运行日志。
            with self.training_output_lock:
                self.pending_training_output_lines = ()

            self.training_start_button.configure(state=self.tk.DISABLED)
            self.training_status_text.set(f"{status}；日志：{log_path}")
            self.status.set(status)
            self.training_stop_requested = False
            self._start_training_metrics_poll()

            def worker() -> None:
                # output 只保留最后 12 行供状态面板显示，完整输出持续写入 log_path。
                output: deque[str] = deque(maxlen=12)

                try:
                    # 行缓冲兼顾实时可见性和吞吐，不为每一条训练进度额外执行一次 flush 系统调用。
                    with log_path.open("a", encoding="utf-8", errors="replace", buffering=1) as log_file:
                        log_file.write("\n" + "=" * 80 + "\n")
                        log_file.write(f"command={' '.join(str(item) for item in argv)}\n")
                        log_file.flush()

                        # stdout 已在 Popen 中合并 stderr；逐行转存并投递最近输出快照。
                        assert process.stdout is not None
                        with process.stdout:
                            for line in process.stdout:
                                log_file.write(line)
                                output.append(line.rstrip())

                                # 高频日志只保留最后 12 行快照，最多挂一个待执行 UI 回调。
                                self._queue_training_status_output(tuple(output))

                        return_code = process.wait()
                        log_file.write(f"return_code={return_code}\n")
                        log_file.flush()
                except Exception as exc:
                    # 日志读取失败时终止仍在运行的训练进程，避免失去可观察性后继续占用 GPU。
                    termination_error = ""
                    try:
                        terminate_process_tree(process)
                    except Exception as termination_exc:
                        # 终止错误随 reader 原始异常一起交回主线程，不能静默丢失仍在运行的 GPU 进程。
                        termination_error = str(termination_exc)

                    # message 同时描述日志故障和自动终止结果，主线程仍会以 process.poll() 作最终存活判断。
                    failure_message = str(exc)
                    if termination_error:
                        failure_message += f"；自动终止失败：{termination_error}"

                    # 把异常文本绑定进回调默认参数，避免 except 结束后 exc 被 Python 清除。
                    self._post_ui_callback(
                        lambda message=failure_message, child=process: self._training_subprocess_failed(child, message)
                    )
                    return

                # 正常退出也通过主线程回调统一清空句柄和恢复按钮。
                self._post_ui_callback(
                    lambda code=return_code, lines=tuple(output), child=process: self._training_subprocess_finished(
                        code,
                        lines,
                        process=child,
                    )
                )

            # 保存 worker 引用，应用关闭时可以短暂等待日志句柄退出。
            self.training_worker_thread = threading.Thread(
                target=worker,
                name="training-subprocess-output-reader",
                daemon=True,
            )

            try:
                self.training_worker_thread.start()
            except Exception as exc:
                # 没有 stdout reader 时 PIPE 最终会写满并卡死训练；必须立刻终止已经启动的子进程。
                termination_error = ""
                try:
                    terminate_process_tree(process)
                except Exception as termination_exc:
                    # 保留终止错误，后续若进程仍存活就必须继续持有 process 句柄。
                    termination_error = str(termination_exc)

                try:
                    if process.stdout is not None:
                        process.stdout.close()
                except Exception:
                    pass

                self.training_worker_thread = None

                # 与后台 reader 失败使用同一状态收敛逻辑；只有 poll() 确认退出后才释放进程句柄。
                failure_message = f"训练日志线程启动失败：{exc}"
                if termination_error:
                    failure_message += f"；自动终止失败：{termination_error}"
                self._training_subprocess_failed(process, failure_message)

        def _training_subprocess_failed(self, process: subprocess.Popen, message: str) -> None:
            # 旧 worker 的失败回调不能修改已经重启的新训练状态。
            if self.training_process is not process:
                return

            # reader 已经失效，先释放线程引用；后续退出观察由训练指标轮询兜底完成。
            self.training_worker_thread = None

            # terminate_process_tree 可能失败或返回后进程仍存活；此时必须保留句柄和停止按钮能力。
            if process.poll() is None:
                self.training_start_button.configure(state=self.tk.DISABLED)
                self.training_status_text.set(
                    f"训练日志监控失败，但训练进程仍在运行；请点击停止训练。详情：{message}"
                )
                self.status.set("训练日志监控失败；后台训练进程仍在运行")
                self._start_training_metrics_poll()
                self.messagebox.showerror(
                    "训练日志监控失败",
                    "训练日志读取已经停止，但训练进程仍在运行。客户端已保留进程句柄，请点击“停止训练”结束它。\n\n"
                    f"{message}",
                )
                return

            # poll() 已确认进程退出，才释放唯一运行句柄并恢复启动按钮。
            self.training_process = None
            self.training_start_button.configure(state=self.tk.NORMAL)
            self._stop_training_metrics_poll()
            self.training_status_text.set(f"训练命令失败：{message}")
            self.status.set("训练进程异常退出")

        def _start_training_metrics_poll(self) -> None:
            # 重启前先取消旧 after，保证只有一条指标轮询链。
            self._stop_training_metrics_poll()
            self.training_metrics_poll_after_id = self.root.after(750, self._poll_training_metrics)

        def _stop_training_metrics_poll(self) -> None:
            # 没有活动 after 时保持幂等。
            if self.training_metrics_poll_after_id is None:
                return
            try:
                self.root.after_cancel(self.training_metrics_poll_after_id)
            except Exception:
                # 回调已触发或根窗口关闭时 ID 可能失效。
                pass
            self.training_metrics_poll_after_id = None

        def _poll_training_metrics(self) -> None:
            # 当前 after 已触发，先清空 ID，后续根据进程状态决定是否继续登记。
            self.training_metrics_poll_after_id = None

            # reader 失效后由主线程轮询 process；一旦退出，复用正常完成路径释放句柄和恢复按钮。
            process = self.training_process
            if process is not None and self.training_worker_thread is None:
                return_code = process.poll()
                if return_code is not None:
                    with self.training_output_lock:
                        lines = self.pending_training_output_lines
                    self._training_subprocess_finished(int(return_code), lines, process=process)
                    return

            # 训练可以在用户查看录制/标注页时继续运行，但隐藏 Canvas 不需要持续解析和重绘指标。
            if not self._closing and self.current_page == "training":
                self.render_training_loss_canvas()
                self.render_training_timeline_canvas()
                self.render_training_memory_canvas()

            # 只要训练进程仍存在就继续轻量轮询；切回训练页后下一轮会立即恢复可视化更新。
            if self.training_process is not None:
                self.training_metrics_poll_after_id = self.root.after(1000, self._poll_training_metrics)

        def _queue_training_status_output(self, lines: Sequence[str]) -> None:
            # 后台 stdout reader 在锁内覆盖最近快照，不按日志行增长回调队列。
            with self.training_output_lock:
                self.pending_training_output_lines = tuple(lines)
                if self.training_output_callback_pending:
                    return
                self.training_output_callback_pending = True

            self._post_ui_callback(self._apply_pending_training_status_output)

        def _apply_pending_training_status_output(self) -> None:
            # 主线程取得最新快照并释放 pending 标记；下一批日志可重新登记一次回调。
            with self.training_output_lock:
                lines = self.pending_training_output_lines
                self.training_output_callback_pending = False

            self._update_training_status_output(lines)

        def _update_training_status_output(self, lines: Sequence[str]) -> None:
            # 最近日志先解析为简短阶段状态，再写入只读输出框。
            phase_status = self._training_status_from_output_lines(lines)
            if phase_status:
                self.training_status_text.set(phase_status)
                self.status.set(phase_status)
            for line in lines:
                # 机器标签现在位于中文日志行尾的 [] 中，不能再依赖 startswith。
                if "qwen_production_fixed_step_artifact=finished" in line:
                    self.training_latest_full_save_text = _compact_training_artifact_line(line)
            output_box = getattr(self, "training_output_box", None)
            if output_box is not None:
                output_box.configure(state=self.tk.NORMAL)
                output_box.delete("1.0", self.tk.END)
                output_box.insert("1.0", "\n".join(lines) if lines else "等待输出")
                output_box.configure(state=self.tk.DISABLED)
            # 日志和状态可以在后台更新，只有训练页可见时才触发三个 Canvas 的高成本绘制。
            if not self._closing and self.current_page == "training":
                self.render_training_loss_canvas()
                self.render_training_timeline_canvas()
                self.render_training_memory_canvas()

        def _training_status_from_output_lines(self, lines: Sequence[str]) -> str | None:
            # 纯函数集中维护训练日志到中文状态的映射，界面方法只负责提交 Tk 变量。
            return training_status_from_output_lines(lines)

        def _training_subprocess_finished(
                self,
                return_code: int,
                lines: Sequence[str],
                *,
                process: subprocess.Popen | None = None,
        ) -> None:
            # 旧 worker 回调不能恢复按钮或覆盖未来可能已经启动的新训练进程状态。
            if process is not None and self.training_process is not process:
                return

            # 当前进程已经退出，释放句柄和已完成 reader 线程引用。
            self.training_process = None
            self.training_worker_thread = None

            self.training_start_button.configure(state=self.tk.NORMAL)
            self._stop_training_metrics_poll()
            self._update_training_status_output(lines)
            if return_code == 0:
                self.training_status_text.set("训练命令完成")
                self.status.set("训练命令已完成")
            elif self.training_stop_requested:
                self.training_status_text.set("训练已停止；当前未完成 epoch 效果允许丢失")
                self.status.set("训练已停止")
            else:
                self.training_status_text.set(f"训练命令退出，返回码：{return_code}")
                self.status.set(f"训练异常退出：{return_code}")

        def render_training_loss_canvas(self, _event=None) -> None:
            # 训练页尚未构造完成时 Configure 回调可能提前到达，安全跳过。
            canvas = getattr(self, "training_loss_canvas", None)
            if canvas is None:
                return

            # 使用 Canvas 实际尺寸；强制虚构最小宽高会把坐标画到控件可视区域之外。
            width = int(canvas.winfo_width())
            height = int(canvas.winfo_height())
            canvas.delete("all")

            # 指标表与图表共享同一批解析结果，先更新固定表格；控件尚未完成布局时只跳过折线绘制。
            losses = self._read_training_losses()
            self._update_training_loss_table(losses[-6:])
            if width < 120 or height < 80:
                return

            # 窄画布收紧左边距，仍为坐标说明保留稳定可读空间。
            left = 42 if width >= 240 else 30
            top, right, bottom = 14, width - 10, height - 24
            for index in range(5):
                y = top + index * (bottom - top) / 4
                canvas.create_line(left, y, right, y, fill="#D9E2EF")
            for index in range(7):
                x = left + index * (right - left) / 6
                canvas.create_line(x, top, x, bottom, fill="#EDF2F8")
            if not losses:
                canvas.create_text((left + right) / 2, (top + bottom) / 2, text="等待损失指标", fill="#64748B",
                                   font=("Microsoft YaHei UI", 10))
                return
            values = [loss for _step, loss, _metrics in losses[-40:]]
            min_loss = min(values)
            max_loss = max(values)
            if min_loss == max_loss:
                min_loss -= 0.5
                max_loss += 0.5
            points = []
            for index, value in enumerate(values):
                x = left + (right - left) * index / max(1, len(values) - 1)
                y = bottom - (value - min_loss) * (bottom - top) / (max_loss - min_loss)
                points.append((x, y))
            for a, b in zip(points, points[1:]):
                canvas.create_line(a[0], a[1], b[0], b[1], fill="#2378D4", width=3)
            for point in points[:: max(1, len(points) // 6)]:
                canvas.create_oval(point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3, fill="#FFFFFF",
                                   outline="#2378D4", width=2)
            canvas.create_text(left, bottom + 15, text=f"步数 {losses[-len(values)][0]}", fill="#64748B",
                               anchor=self.tk.W, font=("Microsoft YaHei UI", 8))
            canvas.create_text(right, bottom + 15, text=f"最新 {losses[-1][0]}", fill="#64748B", anchor=self.tk.E,
                               font=("Microsoft YaHei UI", 8))

        def render_training_timeline_canvas(self, _event=None) -> None:
            # 时间轴同时展示 session 分段和最新训练位置，数据来自有界缓存。
            canvas = getattr(self, "training_timeline_canvas", None)
            if canvas is None:
                return

            # 状态文字不依赖 Canvas 尺寸，先同步最新训练状态。
            latest = self._latest_training_metric()
            self._update_training_status_box(latest)

            # Tk 在首次布局前可能返回 1px；等待 Configure 事件后再按真实宽度绘制。
            width = int(canvas.winfo_width())
            canvas.delete("all")
            if width < 120:
                return

            left, right = 24, width - 24
            y = 40
            session_dirs = self._training_session_dir_list()
            colors = ["#2378D4", "#2F9461", "#8055B2", "#D57A2A", "#0B8A8F"]
            summary = self._training_sequence_summary()
            boundaries = tuple(getattr(summary, "session_boundaries", ()) or ())
            total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
            if boundaries and total_duration_ms > 0:
                for index, boundary in enumerate(boundaries):
                    start_frac = max(0.0, min(1.0, int(boundary.start_ms) / total_duration_ms))
                    end_frac = max(start_frac, min(1.0, int(boundary.end_ms) / total_duration_ms))
                    x = left + (right - left) * start_frac
                    next_x = left + (right - left) * end_frac
                    if next_x <= x:
                        next_x = min(right, x + 1)
                    color = colors[index % len(colors)]
                    canvas.create_line(x, y, next_x, y, fill=color, width=10, capstyle=self.tk.ROUND)
                    if index > 0:
                        canvas.create_line(x, y - 20, x, y + 28, fill="#111827", width=2)
                    label = f"会话 {index + 1}"
                    canvas.create_text(x + 6, y + 25, text=label, fill="#64748B", anchor=self.tk.W,
                                       font=("Microsoft YaHei UI", 8))
            else:
                count = max(1, len(session_dirs))
                x = left
                for index in range(count):
                    next_x = left + (right - left) * (index + 1) / count
                    color = colors[index % len(colors)]
                    canvas.create_line(x, y, next_x, y, fill=color, width=10, capstyle=self.tk.ROUND)
                    if index > 0:
                        canvas.create_line(x, y - 20, x, y + 28, fill="#111827", width=2)
                    label = f"会话 {index + 1}"
                    canvas.create_text(x + 6, y + 25, text=label, fill="#64748B", anchor=self.tk.W,
                                       font=("Microsoft YaHei UI", 8))
                    x = next_x
            handle_x = left + (right - left) * self._training_timeline_fraction(latest, summary)
            canvas.create_oval(handle_x - 8, y - 12, handle_x + 8, y + 12, fill="#FFFFFF", outline="#2378D4", width=3)
            canvas.create_text(handle_x, y + 52, text="当前", fill="#2378D4", font=("Microsoft YaHei UI", 8))
            progress = self._training_progress_summary(latest, summary)
            self.training_progress_text.set(progress)
            canvas.create_text(left, y + 76, text=progress, fill="#0F172A", anchor=self.tk.W,
                               font=("Microsoft YaHei UI", 10))

        def _training_sequence_summary(self):
            # ------------------------------- 解析摘要缓存键 -------------------------------
            session_dirs = self._training_session_dir_list()

            # 文件版本进入 key，外部录制进程追加 steps 后会自动触发一次新摘要。
            key = training_sequence_summary_cache_key(
                session_dirs,
                supervision_policy=self.training_supervision_policy.get(),
            )

            # 当前版本已经完成时直接返回，不再扫描完整录制数据。
            self.training_summary_requested_key = key
            if key == self.training_summary_cache_key:
                return self.training_summary_cache

            # 任意摘要正在后台计算时都不再并发启动第二条全量扫描；完成回调会接续最新 requested_key。
            if self.training_summary_pending_key is not None:
                return None

            # 清除已经退出的 worker 引用，避免反复切换目录时列表无限增长。
            self.training_summary_threads = [
                thread for thread in self.training_summary_threads if thread.is_alive()
            ]

            if not session_dirs:
                # 空目录列表是一个已完成的合法缓存状态。
                self.training_summary_cache_key = key
                self.training_summary_cache = None
                self.training_summary_pending_key = None
                return None

            # ------------------------------- 后台构造数据摘要 -------------------------------
            self.training_summary_generation += 1
            generation = self.training_summary_generation
            self.training_summary_pending_key = key
            immutable_session_dirs = tuple(session_dirs)

            def worker() -> None:
                # worker 只读取磁盘和构造纯 Python 摘要，不接触任何 Tk 对象。
                summary = None
                error_message = ""
                try:
                    summary = inspect_session_training_sequence(immutable_session_dirs)
                except Exception as exc:
                    # 错误文本交回主线程；后台线程不能直接弹窗或修改状态栏。
                    error_message = str(exc)

                # 主线程按 generation 提交结果，过期 worker 的结果会被丢弃。
                self._post_ui_callback(
                    lambda: self._finish_training_sequence_summary(
                        generation=generation,
                        cache_key=key,
                        summary=summary,
                        error_message=error_message,
                    )
                )

            summary_thread = threading.Thread(
                target=worker,
                name=f"training-sequence-summary-{generation}",
                daemon=True,
            )
            self.training_summary_threads.append(summary_thread)

            try:
                summary_thread.start()
            except Exception as exc:
                # thread.start 失败也必须清除 pending，否则后续重绘永远不会重试。
                self.training_summary_threads.remove(summary_thread)
                self.training_summary_pending_key = None
                self.training_summary_cache_key = key
                self.training_summary_cache = None
                self.training_summary_error = str(exc)

            return None

        def _finish_training_sequence_summary(
                self,
                *,
                generation: int,
                cache_key: tuple[object, ...],
                summary: Any,
                error_message: str,
        ) -> None:
            # 目录或文件版本已经变化时，旧 worker 结果不能覆盖当前页面。
            if generation != self.training_summary_generation:
                return

            # 当前 worker 已经结束，先释放 pending 槽位，使最新请求可以接续启动。
            self.training_summary_pending_key = None

            # 计算期间目录或监督策略发生变化时丢弃旧结果；可见训练页立即为最新 key 启动下一轮。
            if cache_key != self.training_summary_requested_key:
                if not self._closing and self.current_page == "training":
                    self.render_training_timeline_canvas()
                return

            # 本轮结果仍对应最新请求时才提交为稳定缓存。
            self.training_summary_cache_key = cache_key
            self.training_summary_cache = summary
            self.training_summary_error = error_message

            # 摘要完成后仅在训练页可见时重绘时间轴；切回该页会使用已经提交的缓存。
            if not self._closing and self.current_page == "training":
                self.render_training_timeline_canvas()

        def render_training_memory_canvas(self, _event=None) -> None:
            # 内存视图只使用最近一条训练 metric，不扫描完整历史。
            canvas = getattr(self, "training_memory_canvas", None)
            if canvas is None:
                return

            # 使用真实可见宽度，避免窄窗口中条形图延伸到 Canvas 裁剪区之外。
            width = int(canvas.winfo_width())
            height = int(canvas.winfo_height())
            canvas.delete("all")
            if width < 80 or height < 40:
                return

            rows = self._training_memory_rows()
            if not rows:
                canvas.create_text(width / 2, min(height / 2, 58), text="等待训练指标", fill="#64748B",
                                   font=("Microsoft YaHei UI", 9))
                return
            max_value = max(1.0, max(value for _label, value, _color in rows))
            y = 10
            for label, value, color in rows[:5]:
                frac = min(1.0, value / max_value)
                canvas.create_text(4, y, text=f"{label}: {value:.2f} GiB", fill="#64748B", anchor=self.tk.W,
                                   font=("Microsoft YaHei UI", 8))
                canvas.create_rectangle(4, y + 14, width - 4, y + 23, fill="#EDF2F7", outline="#EDF2F7")
                canvas.create_rectangle(4, y + 14, 4 + (width - 8) * frac, y + 23, fill=color, outline=color)
                y += 23

        def _training_memory_rows(self) -> list[tuple[str, float, str]]:
            # 最近 metric 的 metrics 字段被规范为“标签、GiB、颜色”三元组供 Canvas 直接绘制。
            latest = self._latest_training_metric()
            metrics = latest[2] if latest is not None else {}
            return training_memory_rows_from_metrics(metrics)

        def _update_training_status_box(self, latest: tuple[int, float, dict[str, Any]] | None) -> None:
            # 状态框尚未构造时跳过异步刷新。
            box = getattr(self, "training_status_box", None)
            if box is None:
                return
            if latest is None:
                lines = [
                    "训练参数策略：-",
                    "训练步：-",
                    "当前会话：-",
                    "轮内位置：-",
                    "KV 缓存：-",
                    "缓存 Token：-",
                    "KV 块：-",
                    "最近检查点：-",
                    f"最近完整保存：{getattr(self, 'training_latest_full_save_text', '-')}",
                    training_profile_config_line(
                        debug_profile=bool(self.training_debug_profile.get()),
                        profile_steps=self.training_profile_steps.get(),
                    ),
                ]
            else:
                step, _loss, metrics = latest
                metric_payloads = self._read_training_metric_payloads()
                profile_sample_available = any(
                    _metrics_payload_has_profile_stage_seconds(payload) for payload in metric_payloads)
                epoch_position = metrics.get("epoch_position", "-")
                epoch_steps = metrics.get("epoch_steps", "-")
                checkpoint = metrics.get("checkpoint_path") or "-"
                cache_enabled = metrics.get("continuous_cache_enabled", "-")
                cache_replayed = metrics.get("continuous_cache_prefix_replayed", "-")
                cache_base = metrics.get("cache_base_seq_len", "-")
                cache_suffix = metrics.get("cache_train_suffix_tokens", "-")
                full_seq = metrics.get("full_batch_nonpad_tokens", metrics.get("full_batch_seq_len", "-"))
                cache_blocks = metrics.get("cache_working_kv_blocks", "-")
                cache_block_tokens = metrics.get("continuous_cache_block_size_tokens", "-")
                batch_size = metrics.get("batch_size", "-")
                lines = [
                    f"训练参数策略：{metrics.get('trainable_parameter_policy', 'lora_qkv_plus_resident_non_backbone')}",
                    f"训练步：{metrics.get('cpu_optimizer_step', step)}",
                    f"批大小：{batch_size}",
                    f"当前会话：{metrics.get('session_id', '-')}",
                    f"轮内位置：{epoch_position} / {epoch_steps}",
                    *training_step_time_lines_from_metrics(metrics, profile_sample_available=profile_sample_available),
                    *training_profile_summary_lines_from_records(metric_payloads),
                    f"KV 缓存：启用={cache_enabled} 重放={cache_replayed}",
                    f"缓存 Token：基础={cache_base} 后缀={cache_suffix} 完整={full_seq}",
                    f"KV 块：工作块={cache_blocks} 每块 Token={cache_block_tokens}",
                    f"最近检查点：{checkpoint}",
                    f"最近完整保存：{getattr(self, 'training_latest_full_save_text', '-')}",
                    training_profile_config_line(
                        debug_profile=bool(self.training_debug_profile.get()),
                        profile_steps=self.training_profile_steps.get(),
                    ),
                ]
            box.configure(state=self.tk.NORMAL)
            box.delete("1.0", self.tk.END)
            box.insert("1.0", "\n".join(lines))
            box.configure(state=self.tk.DISABLED)

        def _read_training_metric_payloads(self, *, max_lines: int = 240) -> tuple[dict[str, Any], ...]:
            # ------------------------------- 定位并版本化指标文件 -------------------------------
            path = Path(self.training_metrics_path.get()) if self.training_metrics_path.get() else Path(
                self.training_output_dir.get()) / "qwen-production-session-metrics.jsonl"

            try:
                stat = path.stat()
            except OSError:
                # 文件尚未创建或刚被训练进程替换时清空旧缓存，避免显示上一轮指标。
                self.training_metrics_cache_key = None
                self.training_metrics_cache = ()
                return ()

            # size/mtime_ns 变化表示训练进程追加了新指标；max_lines 也是结果语义的一部分。
            cache_key = (
                str(path.resolve(strict=False)),
                int(stat.st_size),
                int(stat.st_mtime_ns),
                int(max_lines),
            )

            # loss、timeline、memory 和状态框在同一轮重绘中共享解析结果。
            if cache_key == self.training_metrics_cache_key:
                return self.training_metrics_cache

            # ------------------------------- 解析 JSONL 尾部 -------------------------------
            records: list[dict[str, Any]] = []
            try:
                for line in _read_text_tail_lines(path, max_lines=max_lines):
                    if not line:
                        continue

                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        # 训练进程可能正在追加最后一行；跳过半行，下一轮文件版本变化后再读取。
                        continue

                    if isinstance(payload, dict):
                        records.append(payload)

            except OSError:
                # 文件在 stat 后被轮换属于正常并发窗口，本轮不发布不完整缓存。
                return ()

            # 只有完整读取结束后才发布缓存。
            self.training_metrics_cache_key = cache_key
            self.training_metrics_cache = tuple(records)
            return self.training_metrics_cache

        def _read_training_losses(self, *, include_skipped: bool = False) -> tuple[
            tuple[int, float, dict[str, Any]], ...]:
            # 只从有界 metrics 尾部提取合法 loss，默认排除明确标记为 skipped 的记录。
            records: list[tuple[int, float, dict[str, Any]]] = []

            # 单条损坏或缺少 loss 的记录不能让整张曲线瞬间清空。
            for payload in self._read_training_metric_payloads(max_lines=240):
                metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics", {}), dict) else {}
                if bool(metrics.get("loss_skipped")) and not include_skipped:
                    continue

                try:
                    step = int(payload.get("step", len(records) + 1))
                    loss = float(payload["loss"])
                except (KeyError, TypeError, ValueError):
                    continue

                records.append((step, loss, metrics))

            return tuple(records)

        def _latest_training_metric(self) -> tuple[int, float, dict[str, Any]] | None:
            # 最新状态允许使用 skipped step，因为内存和 KV 指标仍然有效。
            losses = self._read_training_losses(include_skipped=True)
            return losses[-1] if losses else None

        def _training_timeline_fraction(self, latest: tuple[int, float, dict[str, Any]] | None, summary) -> float:
            # 优先按真实 session 时间位置定位，缺失时依次回退轮内步数和总目标步数。
            if latest is None:
                return 0.0
            step, _loss, metrics = latest
            sequence_position_ms = metrics.get("sequence_position_ms")
            total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
            if sequence_position_ms is not None and total_duration_ms > 0:
                return max(0.0, min(1.0, int(sequence_position_ms) / total_duration_ms))
            epoch_position = metrics.get("epoch_position")
            epoch_steps = metrics.get("epoch_steps")
            if epoch_position is not None and epoch_steps:
                return max(0.0, min(1.0, int(epoch_position) / max(1, int(epoch_steps))))
            target_steps = metrics.get("target_steps")
            if target_steps:
                return max(0.0, min(1.0, int(step) / max(1, int(target_steps))))
            return 0.0

        def _training_progress_summary(self, latest: tuple[int, float, dict[str, Any]] | None, summary) -> str:
            # 构造时间轴下方的人工可读进度摘要，不修改训练状态。
            target_epochs = self._training_target_epochs_int()
            if latest is None:
                planned_turns = self._training_planned_steps_per_epoch(summary)
                if planned_turns:
                    return f"计划轮数：{target_epochs}   总步数：{planned_turns * target_epochs}"
                return "尚未开始"
            step, loss, metrics = latest
            target_steps = int(metrics.get("target_steps") or max(1, step))
            epoch_steps = int(
                metrics.get("epoch_steps") or max(1, self._training_planned_steps_per_epoch(summary) or 1))
            completed_epochs = int(step) // max(1, epoch_steps)
            sequence_position_ms = int(metrics.get("sequence_position_ms", 0))
            total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
            position_text = format_ms(sequence_position_ms)
            if total_duration_ms > 0:
                position_text = f"{position_text} / {format_ms(total_duration_ms)}"
            loss_text = "已跳过" if bool(metrics.get("loss_skipped")) else f"{loss:.4f}"
            return (
                f"轮次：{completed_epochs} / {target_epochs}   当前：{position_text}\n"
                f"步数：{step} / {target_steps}   损失：{loss_text}"
            )

        def _training_planned_steps_per_epoch(self, summary) -> int:
            # 摘要载入前返回 0；关键帧策略优先使用实际可监督关键 transition 数。
            if summary is None:
                return 0
            if self.training_supervision_policy.get() == "keyframes":
                keyframes = int(getattr(summary, "keyframe_included_turn_count", 0) or 0)
                if keyframes:
                    return keyframes
            return int(getattr(summary, "turn_count", 0) or 0)

        def _training_target_epochs_int(self) -> int:
            # 输入框编辑中的非法中间态暂时回退 1，启动时仍由训练 CLI 严格拒绝。
            try:
                return max(1, int(self.training_target_epochs.get()))
            except Exception:
                return 1

        def _update_training_loss_table(self, rows: Sequence[tuple[int, float, dict[str, Any]]]) -> None:
            # 表格控件尚未构造时不处理异步指标刷新。
            row_vars = getattr(self, "training_loss_row_vars", None)
            if row_vars is None:
                return

            # 固定容量表只展示最后六条指标；更早记录仍保存在 metrics JSONL 中。
            visible_rows = tuple(rows)[-len(row_vars):]
            for row_index, variables in enumerate(row_vars):
                if row_index >= len(visible_rows):
                    # 本轮没有对应数据时清空旧文本，不能把上一次训练结果误留在空行中。
                    for value_var in variables:
                        value_var.set("")
                    continue

                step, loss, metrics = visible_rows[row_index]

                # epoch/position/session 都来自 metrics，可缺省为人工可读的短横线。
                epoch = metrics.get("epoch", "-")
                position = metrics.get("sequence_position", metrics.get("sequence_position_ms", "-"))
                if isinstance(position, int):
                    position = format_ms(position)
                session = metrics.get("session_id", metrics.get("session_index", metrics.get("session", "-")))

                # values 与五个固定列严格对齐，长 session 文本只在自身列内视觉裁切。
                values = (str(step), str(epoch), str(position), f"{loss:.4f}", str(session))
                for value_var, value in zip(variables, values, strict=True):
                    value_var.set(value)

        def start_recording(self) -> None:
            # recording_process 在主线程 Popen 后立即存在，因此连续点击不会启动两个录制器。
            if self.recording_process is not None:
                self.status.set("录制进程已经在运行")
                return

            # ------------------------------- 校验录制配置 -------------------------------
            self.root.update_idletasks()
            try:
                values = self._record_values()
                output_dir = Path(values["output_dir"])
                values["control_file"] = str(output_dir / "recorder_control.json")
                config = build_launch_config_from_values(values)
                viewport = self._selected_viewport_geometry()
                argv = build_record_session_argv(config, viewport)
            except Exception as exc:
                self.messagebox.showerror("配置错误", str(exc))
                return
            if sys.platform == "win32" and not windows_process_is_admin():
                keep_going = self.messagebox.askyesno(
                    "权限提示",
                    "当前客户端不是管理员权限。DNF 等受保护游戏可能无法采集键盘和鼠标按下事件。\n\n"
                    "建议关闭客户端后，以管理员身份重新启动再录制。\n\n仍然继续录制吗？",
                )
                if not keep_going:
                    self.status.set("已取消录制：受保护程序需要管理员权限")
                    return

            # ------------------------------- 隐藏录制器并准备控制窗 -------------------------------
            # 截图子进程启动前必须先移走主窗口，否则快机器上的第一帧可能录入录制器自身界面。
            try:
                self.show_control_window(
                    config.control_file,
                    control_generation=config.control_generation,
                    viewport=viewport,
                )

                # withdraw 后刷新 Tk 几何状态，确保捕获区域已经露出其下方的目标应用。
                self.root.withdraw()
                self.root.update_idletasks()
            except Exception as exc:
                # 录制尚未启动，直接恢复主界面并销毁可能只创建了一半的控制窗。
                self.close_control_window()
                self.root.deiconify()
                self.status.set(f"录制控制窗创建失败：{exc}")
                self.messagebox.showerror("录制启动失败", str(exc))
                return

            # ------------------------------- 在主线程创建录制进程 -------------------------------
            try:
                # Popen 放在窗口隐藏之后，保证子进程能够捕获的第一帧已经是目标应用。
                process = subprocess.Popen(argv)
            except Exception as exc:
                # 子进程未创建成功时关闭控制窗并恢复主窗口，不留下不可操作的录制状态。
                self.close_control_window()
                self.root.deiconify()
                self.start_button.configure(state=self.tk.NORMAL)
                self.status.set(f"录制进程启动失败：{exc}")
                self.messagebox.showerror("录制启动失败", str(exc))
                return

            # Popen 成功后再发布 active 引用；后续按钮和 waiter 只操作这个确定存在的进程。
            self.recording_process = process
            self.active_recording_output_dir = config.output_dir
            self.active_control_file = config.control_file
            self.active_control_generation = config.control_generation
            self.status.set(
                f"正在录制 | 区域：({viewport['left']}, {viewport['top']}) "
                f"{viewport['width']} x {viewport['height']}"
            )
            self.start_button.configure(state=self.tk.DISABLED)

            def worker() -> None:
                # 后台线程只等待进程退出，不创建进程也不直接访问 Tk widget。
                try:
                    return_code = process.wait()
                except Exception as exc:
                    # wait 异常也必须回到 Tk 主线程收敛按钮和控制窗状态。
                    self._post_ui_callback(
                        lambda child=process, message=str(exc): self.recording_wait_failed(child, message)
                    )
                    return

                self._post_ui_callback(
                    lambda child=process, code=return_code: self.recording_finished(
                        config.output_dir,
                        code,
                        process=child,
                    )
                )

            # 保存 waiter 引用，窗口关闭时可等待其观察到子进程退出。
            self.recording_worker_thread = threading.Thread(
                target=worker,
                name="recording-subprocess-waiter",
                daemon=True,
            )

            try:
                self.recording_worker_thread.start()
            except Exception as exc:
                # 无 waiter 时不能假设 terminate 一定成功，统一交给监控失败路径按 poll() 收敛状态。
                self.recording_worker_thread = None
                self.recording_wait_failed(process, f"录制监控线程启动失败：{exc}")

        def recording_wait_failed(self, process: subprocess.Popen, message: str) -> None:
            """在 Tk 主线程处理录制 waiter 自身失败。"""

            # 旧 waiter 失败不能干扰后续已经启动的新录制。
            if self.recording_process is not process:
                return

            # 失去 waiter 后先尝试终止子进程；错误必须保留，最终仍以 poll() 判断是否存活。
            termination_error = ""
            try:
                terminate_process_tree(process)
            except Exception as exc:
                termination_error = str(exc)

            if termination_error:
                message += f"；自动终止失败：{termination_error}"

            # waiter 引用已经无效；若进程继续存活，则改由 Tk after 低频轮询退出状态。
            self.recording_worker_thread = None

            if process.poll() is None:
                # 保留进程、控制文件和控制窗，使用户仍可发送“结束录制”并由 on_close 强制回收。
                self.start_button.configure(state=self.tk.DISABLED)
                self.status.set("录制监控失败；录制进程仍在运行，请在控制窗结束录制")
                if self.control_status_label is not None:
                    self.control_status_label.configure(text="监控异常；请结束录制")
                self._start_recording_process_poll()
                self.messagebox.showerror(
                    "录制监控失败",
                    "录制进程仍在运行，客户端已保留进程句柄。请在录制控制窗点击“结束录制”。\n\n"
                    f"{message}",
                )
                return

            # poll() 已确认录制进程退出，才能清空句柄并恢复主窗口。
            self._stop_recording_process_poll()
            self.recording_process = None
            self.active_recording_output_dir = None
            self.active_control_file = None
            self.active_control_generation = None
            self.root.deiconify()
            self.close_control_window()
            self.start_button.configure(state=self.tk.NORMAL)
            self.status.set(f"录制进程监控失败：{message}")
            self.messagebox.showerror("录制监控失败", message)

        def _start_recording_process_poll(self) -> None:
            """启动仅用于 waiter 失效场景的 Tk 主线程进程轮询。"""

            # 同一时间只允许一个 after 任务观察录制进程，避免重复完成回调。
            self._stop_recording_process_poll()
            self.recording_process_poll_after_id = self.root.after(250, self._poll_recording_process)

        def _stop_recording_process_poll(self) -> None:
            """取消 waiter 失效后的录制进程兜底轮询。"""

            if self.recording_process_poll_after_id is None:
                return
            try:
                self.root.after_cancel(self.recording_process_poll_after_id)
            except Exception:
                # Tk 销毁或回调已经开始执行时 after_cancel 可能失败，清空本地句柄即可。
                pass
            self.recording_process_poll_after_id = None

        def _poll_recording_process(self) -> None:
            """在 waiter 失效后观察录制子进程，并在退出时恢复完整界面状态。"""

            self.recording_process_poll_after_id = None
            process = self.recording_process
            if process is None:
                return

            return_code = process.poll()
            if return_code is None:
                # 进程仍存活时保持控制窗可用，并在 250ms 后继续检查。
                self.recording_process_poll_after_id = self.root.after(250, self._poll_recording_process)
                return

            # 输出目录在 Popen 成功时已经冻结，不从用户之后可能修改的输入框重新推导。
            output_dir = self.active_recording_output_dir
            if output_dir is None:
                # 理论上不会发生；缺失目录时仍先安全释放进程，再给出明确错误。
                self.recording_process = None
                self.active_control_file = None
                self.active_control_generation = None
                self.root.deiconify()
                self.close_control_window()
                self.start_button.configure(state=self.tk.NORMAL)
                self.status.set("录制进程已退出，但活动输出目录丢失")
                self.messagebox.showerror("录制状态错误", "录制进程已退出，但客户端无法确定对应的输出目录。")
                return

            self.recording_finished(output_dir, int(return_code), process=process)

        def recording_finished(
                self,
                output_dir: Path,
                return_code: int,
                *,
                process: subprocess.Popen | None = None,
        ) -> None:
            # 旧 waiter 回调不能关闭新录制的控制窗或覆盖其状态。
            if process is not None and self.recording_process is not process:
                return

            # 当前录制已经退出，释放进程和 waiter 引用。
            self._stop_recording_process_poll()
            self.recording_process = None
            self.recording_worker_thread = None

            self.active_recording_output_dir = None
            self.active_control_file = None
            self.active_control_generation = None
            self.root.deiconify()
            self.close_control_window()
            self.start_button.configure(state=self.tk.NORMAL)
            if return_code == 0:
                self.status.set("录制已保存")
                self.session_dir.set(str(output_dir))
                self.load_session()
            else:
                self.status.set(f"录制异常退出：{return_code}")
                self.messagebox.showerror(
                    "录制失败",
                    f"录制进程返回码：{return_code}\n\n"
                    "如会话目录已经产生数据，已提交帧仍保持完整。排除错误后可使用相同目录和任务继续录制。",
                )

        def _record_values(self) -> dict[str, Any]:
            # 只采集录制页生产参数；控件字符串到强类型配置的转换集中在 build_launch_config_from_values。
            return {
                "output_dir": self.output_dir.get(),
                "max_steps": self.max_steps.get(),
                "input_poll_ms": self.input_poll_ms.get(),
                "task": self.task.get(),
                "overwrite": self.output_mode.get() == "overwrite",
            }

        def show_control_window(
                self,
                control_file: Path | None,
                *,
                control_generation: str,
                viewport: Mapping[str, int],
        ) -> None:
            # 没有控制文件时录制进程只能自行按 max_steps 结束，不创建无效控制窗。
            if control_file is None:
                return

            # ------------------------------- 创建轻量录制控制窗 -------------------------------
            window = self.tk.Toplevel(self.root)
            window.title("录制控制")

            # 优先放在捕获区域左/右侧；无法完全避开时仍依赖 Windows capture affinity 排除。
            control_width = 330
            control_height = 116
            control_x, control_y = self._control_window_position(
                viewport,
                width=control_width,
                height=control_height,
            )
            window.geometry(f"{control_width}x{control_height}{control_x:+d}{control_y:+d}")
            window.attributes("-topmost", True)
            window.protocol(
                "WM_DELETE_WINDOW",
                lambda: self._send_recorder_control_command(control_file, control_generation, "finish"),
            )
            self.control_status_label = self.ttk.Label(window, text="录制进行中", padding=(10, 8))
            self.control_status_label.pack(anchor=self.tk.W)
            row = self.ttk.Frame(window, padding=(8, 4))
            row.pack(fill=self.tk.X)
            self.control_pause_button = self.ttk.Button(
                row,
                text="暂停",
                command=lambda: self._send_recorder_control_command(control_file, control_generation, "pause"),
                style="Compact.TButton",
            )
            self.control_pause_button.pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
            self.control_resume_button = self.ttk.Button(
                row,
                text="继续",
                command=lambda: self._send_recorder_control_command(control_file, control_generation, "resume"),
                style="Compact.TButton",
                state=self.tk.DISABLED,
            )
            self.control_resume_button.pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
            self.control_finish_button = self.ttk.Button(
                row,
                text="保存并关闭",
                command=lambda: self._send_recorder_control_command(control_file, control_generation, "finish"),
                style="Compact.TButton",
            )
            self.control_finish_button.pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
            self.control_window = window

            # WDA_EXCLUDEFROMCAPTURE 可避免控制窗污染全屏或超宽捕获区域。
            if not windows_exclude_window_from_capture(window):
                self.status.set("录制中：系统未确认排除控制窗，请确保控制窗位于捕获区域外")

        def _control_window_position(
                self,
                viewport: Mapping[str, int],
                *,
                width: int,
                height: int,
        ) -> tuple[int, int]:
            # Windows 优先使用系统虚拟屏幕坐标；Tk vroot 在部分多显示器缩放配置下只返回主屏。
            screen_left, screen_top, screen_right, screen_bottom = virtual_screen_bounds(self.root)

            # viewport 使用左闭右开屏幕坐标。
            capture_left = int(viewport["left"])
            capture_top = int(viewport["top"])
            capture_right = capture_left + int(viewport["width"])
            capture_bottom = capture_top + int(viewport["height"])
            gap = 12

            # 候选顺序优先靠近捕获区域，随后尝试虚拟桌面四角。
            candidates = (
                (capture_left - width - gap, capture_top),
                (capture_right + gap, capture_top),
                (capture_left, capture_top - height - gap),
                (capture_left, capture_bottom + gap),
                (screen_left + gap, screen_top + gap),
                (screen_right - width - gap, screen_top + gap),
            )

            for x, y in candidates:
                # 控制窗必须完整落在虚拟桌面内。
                if x < screen_left or y < screen_top or x + width > screen_right or y + height > screen_bottom:
                    continue

                # 只有与捕获区域不相交的候选才无需依赖系统排除属性。
                overlaps = not (
                        x + width <= capture_left
                        or x >= capture_right
                        or y + height <= capture_top
                        or y >= capture_bottom
                )
                if not overlaps:
                    return int(x), int(y)

            # 捕获覆盖整个虚拟桌面时没有区域外位置，回退左上角并依赖 WDA_EXCLUDEFROMCAPTURE。
            return screen_left + gap, screen_top + gap

        def _send_recorder_control_command(
                self,
                control_file: Path,
                control_generation: str,
                command: str,
        ) -> None:
            # 每次点击生成独立原子命令文件，快速 pause/resume/finish 不会互相覆盖。
            try:
                write_recorder_control_command(
                    control_file,
                    command,
                    control_generation=control_generation,
                )
            except Exception as exc:
                # 磁盘或权限错误时保持当前按钮状态，允许用户修复后重试，不能假装命令已经送达。
                self.status.set(f"录制控制命令发送失败：{exc}")
                if self.control_status_label is not None:
                    self.control_status_label.configure(text="控制命令发送失败，请重试")
                return

            # ------------------------------- 同步控制窗状态 -------------------------------
            if command == "pause":
                self.control_status_label.configure(text="录制已暂停")
                self.control_pause_button.configure(state=self.tk.DISABLED)
                self.control_resume_button.configure(state=self.tk.NORMAL)
            elif command == "resume":
                self.control_status_label.configure(text="录制进行中")
                self.control_pause_button.configure(state=self.tk.NORMAL)
                self.control_resume_button.configure(state=self.tk.DISABLED)
            else:
                # finish 入队后禁止再追加控制动作，等待录制进程 flush 并关闭。
                self.control_status_label.configure(text="正在保存录制…")
                self.control_pause_button.configure(state=self.tk.DISABLED)
                self.control_resume_button.configure(state=self.tk.DISABLED)
                self.control_finish_button.configure(state=self.tk.DISABLED)

        def close_control_window(self) -> None:
            # 控制窗不存在时保持幂等，录制启动失败和正常退出可共用此入口。
            if self.control_window is None:
                return
            try:
                # destroy 同时回收控制窗内部按钮和 Label 的 Tcl 资源。
                self.control_window.destroy()
            except Exception:
                # 根窗口正在销毁时 Toplevel 可能已由 Tk 先行释放。
                pass

            # 清空全部 widget 引用，后续命令发送不会误操作已经销毁的控件。
            self.control_window = None
            self.control_pause_button = None
            self.control_resume_button = None
            self.control_finish_button = None
            self.control_status_label = None

        def _on_record_canvas_configure(self, _event=None) -> None:
            # Tk 初始化阶段可能先产生 1x1 Configure；达到可见尺寸后才生成默认桌面区域。
            if (
                    self.desktop_viewport_rect is None
                    and self.record_canvas.winfo_width() >= 160
                    and self.record_canvas.winfo_height() >= 120
            ):
                self.desktop_viewport_rect = self._default_desktop_viewport_rectangle()
            self.render_record_viewport()

        def _default_desktop_viewport_rectangle(self) -> tuple[int, int, int, int]:
            # 默认区域沿用主界面中央预览在桌面上的位置；打开透明层后其下方目标窗口会原位露出。
            self.root.update_idletasks()
            width = max(120, int(self.record_canvas.winfo_width()) - 88)
            height = max(80, int(self.record_canvas.winfo_height()) - 88)
            left = int(self.record_canvas.winfo_rootx()) + 44
            top = int(self.record_canvas.winfo_rooty()) + 44
            return clamp_desktop_rectangle(
                (left, top, left + width, top + height),
                virtual_screen_bounds(self.root),
            )

        def render_record_viewport(self) -> None:
            # ------------------------------- 准备虚拟桌面缩放坐标 -------------------------------
            canvas = self.record_canvas
            canvas.delete("all")
            width = max(1, canvas.winfo_width())
            height = max(1, canvas.winfo_height())
            canvas.create_rectangle(
                0,
                0,
                width,
                height,
                fill="#E8EEF6",
                outline="",
            )
            if self.desktop_viewport_rect is None or width < 120 or height < 90:
                return

            desktop_left, desktop_top, desktop_right, desktop_bottom = virtual_screen_bounds(
                self.root
            )
            desktop_width = desktop_right - desktop_left
            desktop_height = desktop_bottom - desktop_top
            padding = 34
            available_width = max(1, width - padding * 2)
            available_height = max(1, height - padding * 2)
            scale = min(
                available_width / desktop_width,
                available_height / desktop_height,
            )
            preview_width = max(1, int(desktop_width * scale))
            preview_height = max(1, int(desktop_height * scale))
            origin_x = (width - preview_width) // 2
            origin_y = (height - preview_height) // 2

            def preview_rectangle(
                    rectangle: tuple[int, int, int, int],
            ) -> tuple[int, int, int, int]:
                # 桌面物理像素统一映射到同一缩放比例，负坐标显示器不会发生偏移。
                left, top, right, bottom = rectangle
                return (
                    origin_x + int((left - desktop_left) * scale),
                    origin_y + int((top - desktop_top) * scale),
                    origin_x + int((right - desktop_left) * scale),
                    origin_y + int((bottom - desktop_top) * scale),
                )

            # ------------------------------- 绘制显示器与最终选区 -------------------------------
            self._draw_round_rect(
                canvas,
                origin_x,
                origin_y,
                origin_x + preview_width,
                origin_y + preview_height,
                8,
                fill="#DCE5F0",
                outline="#AEBED1",
                tags="desktop_preview",
            )
            for monitor_index, monitor_rectangle in enumerate(
                    self.desktop_monitor_rectangles,
            ):
                monitor_left, monitor_top, monitor_right, monitor_bottom = (
                    preview_rectangle(monitor_rectangle)
                )
                canvas.create_rectangle(
                    monitor_left,
                    monitor_top,
                    monitor_right,
                    monitor_bottom,
                    fill="#F8FAFC",
                    outline="#B8C6D8",
                    width=1,
                    tags="desktop_preview",
                )
                canvas.create_text(
                    monitor_left + 10,
                    monitor_top + 9,
                    anchor=self.tk.NW,
                    text=str(monitor_index + 1),
                    fill="#94A3B8",
                    font=("Microsoft YaHei UI", 8),
                    tags="desktop_preview",
                )

            selection_left, selection_top, selection_right, selection_bottom = (
                preview_rectangle(self.desktop_viewport_rect)
            )
            canvas.create_rectangle(
                selection_left,
                selection_top,
                selection_right,
                selection_bottom,
                fill="#EAF3FF",
                outline="#FFFFFF",
                width=4,
                tags="desktop_preview",
            )
            canvas.create_rectangle(
                selection_left,
                selection_top,
                selection_right,
                selection_bottom,
                outline="#2176D2",
                width=2,
                tags="desktop_preview",
            )

            # ------------------------------- 绘制物理坐标摘要 -------------------------------
            selected_left, selected_top, selected_right, selected_bottom = (
                self.desktop_viewport_rect
            )
            selected_width = selected_right - selected_left
            selected_height = selected_bottom - selected_top
            info = (
                f"{selected_width} × {selected_height}  "
                f"左 {selected_left}  上 {selected_top}"
            )
            pill_width = min(390, max(220, len(info) * 9 + 28))
            pill_height = 34
            pill_x = max(
                origin_x + 10,
                min(
                    selection_left + 10,
                    origin_x + preview_width - pill_width - 10,
                ),
            )
            pill_y = max(
                origin_y + 10,
                min(
                    selection_top + 18,
                    origin_y + preview_height - pill_height - 10,
                ),
            )
            self._draw_round_rect(
                canvas,
                pill_x,
                pill_y,
                pill_x + pill_width,
                pill_y + pill_height,
                6,
                fill="#FFFFFF",
                outline="#CBD5E1",
                tags="viewport_info",
            )
            canvas.create_text(
                pill_x + 14,
                pill_y + pill_height // 2,
                anchor=self.tk.W,
                text=info,
                fill="#111827",
                font=("Microsoft YaHei UI", 9),
            )

        def open_desktop_region_selector(self) -> None:
            # 录制运行中不能更改捕获坐标；新坐标只允许在下一次启动前提交。
            if self.recording_process is not None:
                self.status.set("录制进行中，停止后才能重新选择区域")
                return
            if self.desktop_selector is not None:
                return

            # 在隐藏主窗口前固化默认区域和原窗口状态，透明层关闭后按原样恢复。
            self.root.update_idletasks()
            if self.desktop_viewport_rect is None:
                self.desktop_viewport_rect = self._default_desktop_viewport_rectangle()
            desktop_bounds = virtual_screen_bounds(self.root)

            # 每次打开都重新读取显示器布局，兼容运行期间插拔副屏或调整排列。
            self.desktop_monitor_rectangles = desktop_monitor_rectangles(self.root)
            initial_rectangle = clamp_desktop_rectangle(
                self.desktop_viewport_rect,
                desktop_bounds,
            )
            self.desktop_selector_owner_state = str(self.root.state())

            try:
                # 主窗口先隐藏，窗口枚举不会把录制器自身当成吸附目标，底层目标应用也会完整露出。
                self.root.withdraw()
                self.root.update_idletasks()
                window_rectangles = visible_window_snap_rectangles(
                    desktop_bounds,
                    excluded_process_id=os.getpid(),
                )
                self.desktop_selector = DesktopRegionSelector(
                    self,
                    desktop_bounds=desktop_bounds,
                    initial_rectangle=initial_rectangle,
                    monitor_rectangles=self.desktop_monitor_rectangles,
                    window_rectangles=window_rectangles,
                    on_complete=self._desktop_region_selector_finished,
                )
            except Exception as exc:
                self.desktop_selector = None
                self._restore_after_desktop_region_selector()
                self.status.set(f"桌面取框启动失败：{exc}")
                self.messagebox.showerror("桌面取框失败", str(exc))

        def _desktop_region_selector_finished(
                self,
                rectangle: tuple[int, int, int, int] | None,
        ) -> None:
            # selector 已先销毁透明顶层；清空引用后恢复主窗口，避免重入时误判仍在取框。
            self.desktop_selector = None
            if rectangle is not None:
                self.desktop_viewport_rect = clamp_desktop_rectangle(
                    rectangle,
                    virtual_screen_bounds(self.root),
                )
            self._restore_after_desktop_region_selector()
            self.render_record_viewport()
            if rectangle is not None:
                left, top, right, bottom = self.desktop_viewport_rect
                self.status.set(
                    f"录制区域已更新 | 左：{left} | 上：{top} | "
                    f"尺寸：{right - left} × {bottom - top}"
                )

        def _restore_after_desktop_region_selector(self) -> None:
            # withdraw/deiconify 保留 normal geometry；最大化状态需要在恢复后显式重新应用。
            self.root.deiconify()
            if self.desktop_selector_owner_state == "zoomed":
                try:
                    self.root.state("zoomed")
                except self.tk.TclError:
                    pass
            self.root.lift()
            self.root.focus_force()

        def _selected_viewport_geometry(self) -> dict[str, int]:
            # 录制启动只读取已提交的桌面物理像素矩形，不受主窗口移动、缩放或最大化影响。
            if self.desktop_viewport_rect is None:
                self.desktop_viewport_rect = self._default_desktop_viewport_rectangle()
            left, top, right, bottom = self.desktop_viewport_rect
            viewport = {
                "left": int(left),
                "top": int(top),
                "width": int(right - left),
                "height": int(bottom - top),
            }
            if viewport["width"] <= 0 or viewport["height"] <= 0:
                raise ValueError("viewport width/height must be positive")
            return viewport

        def load_session(self, *, preserve_step: bool = False) -> None:
            # 尚有 steps.jsonl 事务时禁止回读旧文件，否则界面会用旧内容覆盖刚完成的内存编辑。
            with self.steps_write_lock:
                step_write_pending = self.steps_write_running or bool(self.pending_step_replacements)
            if step_write_pending:
                self.status.set("录制标注仍在保存，请稍后再载入会话")
                return

            # requested_dir 在启动 worker 前固定，用户随后修改输入框不会改变当前任务的数据源。
            requested_dir = Path(self.session_dir.get()).resolve(strict=False)

            # 同一目录已经在解析时不再启动第二个磁盘扫描线程。
            if requested_dir == self.review_load_pending_dir:
                self.status.set(f"会话正在载入 | 目录：{requested_dir}")
                return

            # 清除已经退出的 worker 引用，避免频繁切换目录时列表无限增长。
            self.review_load_threads = [thread for thread in self.review_load_threads if thread.is_alive()]

            # 新请求先取消旧扫描；Pillow/文件系统当前调用返回后，旧 worker 会观察该事件并退出。
            if self.review_load_cancel_event is not None:
                self.review_load_cancel_event.set()

            # 重复切换目录只保留一个待启动定时器。
            if self.review_load_restart_after_id is not None:
                try:
                    self.root.after_cancel(self.review_load_restart_after_id)
                except Exception:
                    pass
                self.review_load_restart_after_id = None

            # ------------------------------- 合并快速目录切换 -------------------------------
            if self.review_load_threads:
                # 立即使旧 worker 已排队的完成回调失效，不能让旧目录覆盖最新请求。
                self.review_load_generation += 1
                self.review_load_pending_dir = requested_dir
                self.review_load_pending_preserve_step = bool(preserve_step)
                self.status.set(f"正在切换会话 | 目录：{requested_dir}")
                self.review_load_restart_after_id = self.root.after(
                    60,
                    self._restart_session_load_after_previous,
                )
                return

            # ------------------------------- 启动唯一载入任务 -------------------------------
            cancel_event = threading.Event()
            self.review_load_cancel_event = cancel_event

            # preserve_step 只在原会话刷新时保留当前位置；普通载入从第 0 帧开始。
            previous_step = int(self.selected_step)

            # generation 每次请求递增，旧目录较晚完成时结果会被主线程丢弃。
            self.review_load_generation += 1
            generation = self.review_load_generation
            self.review_load_pending_dir = requested_dir
            self.review_load_pending_preserve_step = bool(preserve_step)
            self.status.set(f"正在载入会话 | 目录：{requested_dir}")

            def worker() -> None:
                # worker 只做恢复文件和时间轴磁盘读取，不访问 Tk widget 或变量。
                recovered_pending_edits = False
                state: DesktopReviewState | None = None
                error_message = ""

                try:
                    # 线程真正获得运行时间前可能已经发生目录切换或关闭；先检查取消状态。
                    if cancel_event.is_set():
                        return

                    # 上次关闭留下的 sidecar 必须先恢复到 JSONL，随后只读取已提交的统一时间轴。
                    recovered_pending_edits = restore_pending_step_edits(requested_dir)
                    if cancel_event.is_set():
                        return
                    state = load_desktop_review_state(requested_dir, cancel_event=cancel_event)
                except ReviewSessionLoadCancelled:
                    # 被新请求替代属于正常控制流，不向主线程排队错误弹窗。
                    return
                except Exception as exc:
                    # 异常文本交由主线程显示，后台线程不能调用 Tk messagebox。
                    error_message = str(exc)

                # 载入完成后若已被替代，同样不发布整份过期 state 到回调队列。
                if cancel_event.is_set():
                    return

                # 所有 Tk 状态变更都经线程安全回调队列回到主线程。
                self._post_ui_callback(
                    lambda: self._finish_session_load(
                        generation=generation,
                        requested_dir=requested_dir,
                        state=state,
                        recovered_pending_edits=recovered_pending_edits,
                        preserve_step=preserve_step,
                        previous_step=previous_step,
                        error_message=error_message,
                    )
                )

            # daemon 避免无法取消的网络盘/系统 I/O 在进程退出时永久阻塞 Python。
            load_thread = threading.Thread(
                target=worker,
                name=f"review-session-loader-{generation}",
                daemon=True,
            )
            self.review_load_threads.append(load_thread)

            try:
                load_thread.start()
            except Exception as exc:
                # 启动失败必须回滚 pending 状态，允许用户修复后立即重试。
                self.review_load_threads.remove(load_thread)
                if generation == self.review_load_generation:
                    self.review_load_pending_dir = None
                    self.review_load_cancel_event = None
                self.status.set("会话载入线程启动失败")
                self.messagebox.showerror("载入失败", str(exc))

        def _restart_session_load_after_previous(self) -> None:
            # 当前 after 已触发，先清空 ID；旧线程未退出时只登记唯一下一轮。
            self.review_load_restart_after_id = None

            # 删除已结束线程引用，使其 worker 闭包和临时解析对象可以回收。
            self.review_load_threads = [thread for thread in self.review_load_threads if thread.is_alive()]

            # 窗口正在完成关闭时不再启动新的磁盘扫描；取消关闭路径会显式重新登记本回调。
            if self._closing:
                return

            if self.review_load_threads:
                self.review_load_restart_after_id = self.root.after(
                    60,
                    self._restart_session_load_after_previous,
                )
                return

            # pending_dir/preserve_step 始终代表快速切换期间最后一次用户请求。
            requested_dir = self.review_load_pending_dir
            preserve_step = bool(self.review_load_pending_preserve_step)
            if requested_dir is None:
                return

            # 用户只修改输入框但未再次点击载入时，不应隐式扫描一个从未确认的新目录。
            current_requested_dir = Path(self.session_dir.get()).resolve(strict=False)
            if current_requested_dir != requested_dir:
                self.review_load_pending_dir = None
                self.review_load_pending_preserve_step = False
                self.review_load_cancel_event = None
                self.status.set("会话目录已变更，已取消过期载入请求")
                return

            # 清除去重标记后复用正常载入入口；入口会重新执行待写事务校验并创建唯一 worker。
            self.review_load_pending_dir = None
            self.review_load_cancel_event = None
            self.load_session(preserve_step=preserve_step)

        def _resume_session_load_after_cancelled_close(self) -> None:
            # 没有正在解析或等待重启的目录时无需恢复任何任务。
            if self.review_load_pending_dir is None:
                return

            if self.review_load_restart_after_id is not None:
                try:
                    self.root.after_cancel(self.review_load_restart_after_id)
                except Exception:
                    pass

            # 旧 worker 已收到 close cancellation；统一由重启回调等待其退出并恢复最后一次请求。
            self.review_load_restart_after_id = self.root.after(
                60,
                self._restart_session_load_after_previous,
            )

        def _finish_session_load(
                self,
                *,
                generation: int,
                requested_dir: Path,
                state: DesktopReviewState | None,
                recovered_pending_edits: bool,
                preserve_step: bool,
                previous_step: int,
                error_message: str,
        ) -> None:
            # 旧 generation 的结果不能覆盖用户后来选择的新目录。
            if generation != self.review_load_generation:
                return

            # 当前请求已经完成，无论成功失败都解除目录去重标记。
            self.review_load_pending_dir = None
            self.review_load_pending_preserve_step = False
            self.review_load_cancel_event = None

            # 窗口关闭流程开始后不再创建 PhotoImage、弹窗或重建画廊。
            if self._closing:
                return

            # 用户只修改了目录输入框但尚未再次点击载入时，也不能展示旧请求结果。
            current_requested_dir = Path(self.session_dir.get()).resolve(strict=False)
            if current_requested_dir != requested_dir:
                self.status.set("会话目录已变更，已忽略过期载入结果")
                return

            if error_message:
                # 载入失败保留当前已打开会话，避免空白状态覆盖仍可工作的审核界面。
                self.status.set("会话载入失败")
                self.messagebox.showerror("载入失败", error_message)
                return

            if state is None:
                # 防御 worker 未返回结果且未记录异常的不可达状态。
                self.status.set("会话载入失败")
                self.messagebox.showerror("载入失败", "会话载入任务没有返回审核状态")
                return

            # ------------------------------- 提交新审核状态 -------------------------------
            self.review_state = state
            self.review_recovered_pending_edits = bool(recovered_pending_edits)

            # 时间轴只在载入时完整扫描一次；后续上一/下一按下帧导航不再逐帧比较保持态。
            self.review_input_down_steps = input_down_step_indices(state.steps)

            # 新载入快照的版本成为该 session 后续逐帧编辑的乐观并发基线。
            with self.steps_write_lock:
                self.review_steps_file_versions[state.session_dir] = state.steps_file_version

            self.refresh_review_range_cache()
            if preserve_step and state.steps:
                self.selected_step = max(0, min(previous_step, len(state.steps) - 1))
            else:
                self.selected_step = 0
            self.gallery_selection.clear()
            self.player_photo_cache.clear()
            self.player_render_size = None
            if self.player_preload_after_id is not None:
                try:
                    self.root.after_cancel(self.player_preload_after_id)
                except Exception:
                    pass
                self.player_preload_after_id = None
            self.training_action_space.set(training_action_space_from_session(state.session))
            self.render_training_action_space_buttons()

            # ------------------------------- 只渲染当前可见标注页 -------------------------------
            if self.current_page == "review":
                self.review_render_pending = False
                self.review_visuals_suspended = False
                self.rebuild_gallery()
                self.render_selected_step(redraw_gallery=False)
                recovery_text = " | 已恢复上次未提交标注" if recovered_pending_edits else ""
                self.status.set(
                    f"录制已载入 | 目录：{state.session_dir} | 帧数：{state.stats['step_count']}"
                    f"{recovery_text}"
                )
            else:
                # 载入期间切到其它页面时只保留纯 Python 状态，进入标注页后再构建可视资源。
                self.review_render_pending = True

                # 后台读取已经完成，不能让全局状态栏长期停留在“正在载入”；图片资源仍延迟到进入标注页后创建。
                recovery_text = " | 已恢复上次未提交标注" if recovered_pending_edits else ""
                self.status.set(
                    f"录制已载入 | 帧数：{state.stats['step_count']} | 切换到标注页查看{recovery_text}"
                )

        def rebuild_gallery(self, *, preserve_selection: bool = False) -> None:
            # 没有审核状态时不存在可抽取关键帧或生成缩略图的时间轴。
            if self.review_state is None:
                return

            # 语义元数据更新时按真实 step 保存选择，关键帧列表重排后仍可恢复相同帧。
            selected_steps = (
                set(self._gallery_selected_steps())
                if preserve_selection
                else set()
            )

            try:
                interval_s = max(1.0, float(self.keyframe_interval_s.get()))
            except ValueError:
                interval_s = 10.0
                self.keyframe_interval_s.set("10")
            interval_ms = int(interval_s * 1000)
            # 画廊同时保留周期帧、任务边界、人工意图和键鼠动作边缘。
            self.gallery_keyframes = gallery_keyframe_indices(
                self.review_state.steps,
                self.review_state.session,
                interval_ms=interval_ms,
            )

            # 默认手工重建/切换 session 清空选择；语义刷新则把仍存在的 step 映射回新列表下标。
            self.gallery_selection = {
                keyframe_index
                for keyframe_index, step_index in enumerate(self.gallery_keyframes)
                if step_index in selected_steps
            }
            self.gallery_photo_cache.clear()

            # cache_paths 与 worker 写入共享同一把锁，切换 session 时不能无锁替换 dict。
            with self.gallery_cache_lock:
                self.gallery_cache_paths = {}

            if self.gallery_render_after_id is not None:
                try:
                    self.root.after_cancel(self.gallery_render_after_id)
                except Exception:
                    pass
                self.gallery_render_after_id = None
            self._start_gallery_cache_build()
            self.render_gallery()

        def _start_gallery_cache_build(self) -> None:
            # 没有已载入 session 时不存在可生成缩略图的数据源。
            if self.review_state is None:
                return

            # 重复重建只保留最新一次待启动请求，不能积累多个 Tk 定时器。
            if self.gallery_cache_restart_after_id is not None:
                try:
                    self.root.after_cancel(self.gallery_cache_restart_after_id)
                except Exception:
                    pass
                self.gallery_cache_restart_after_id = None

            # 取消上一个 session/间隔的缓存线程；旧 worker 后续不能再发布路径。
            if self.gallery_cache_cancel_event is not None:
                self.gallery_cache_cancel_event.set()

            # 清除已经结束的旧 worker 引用；仍存活的线程继续保留到其观察 cancellation 后退出。
            self.gallery_cache_threads = [
                thread for thread in self.gallery_cache_threads if thread.is_alive()
            ]

            if self.gallery_cache_poll_after_id is not None:
                try:
                    self.root.after_cancel(self.gallery_cache_poll_after_id)
                except Exception:
                    pass
                self.gallery_cache_poll_after_id = None

            # ------------------------------- 合并快速重复重建 -------------------------------
            # Pillow 当前解码不能安全中断；旧线程仍存活时由单个 Tk 定时器轮询退出，不再创建等待线程链。
            if self.gallery_cache_threads:
                with self.gallery_cache_lock:
                    # 递增 generation 立即使旧 worker 的发布失效，即使其刚好越过 cancellation 检查也不会写入新状态。
                    self.gallery_cache_generation += 1
                    self.gallery_cache_building = False
                    self.gallery_cache_message = "正在切换画廊缓存"

                self.gallery_cache_restart_after_id = self.root.after(
                    60,
                    self._restart_gallery_cache_after_previous,
                )
                return

            # ------------------------------- 固化本轮缓存输入 -------------------------------
            # 本轮独立 cancellation token 会被 worker 在解码前和发布前同时检查。
            cancel_event = threading.Event()
            self.gallery_cache_cancel_event = cancel_event
            keyframes = list(self.gallery_keyframes)
            session_dir = self.review_state.session_dir
            steps = self.review_state.steps
            # 缩略图内容只由源帧决定，与抽帧间隔无关；所有间隔复用同一缓存，避免磁盘目录持续膨胀。
            cache_dir = session_dir / "thumbnails" / "gallery"
            with self.gallery_cache_lock:
                # generation 更新和 worker 的发布校验使用同一把锁，旧代次不能在新任务启动后覆盖缓存。
                self.gallery_cache_generation += 1
                generation = self.gallery_cache_generation
                self.gallery_cache_done = 0
                self.gallery_cache_total = len(keyframes)
                self.gallery_cache_building = bool(keyframes)
                self.gallery_cache_message = "正在构建画廊" if keyframes else ""
            if not keyframes:
                return

            def worker() -> None:
                # ------------------------------- 后台生成画廊缩略图 -------------------------------
                skipped_count = 0
                fatal_error = ""

                def record_skipped_frame(step_index: int, offset: int) -> bool:
                    # 源帧缺失或损坏只影响当前卡片；返回 False 表示本代次已取消，应立即结束整个 worker。
                    nonlocal skipped_count
                    skipped_count += 1
                    with self.gallery_cache_lock:
                        if cancel_event.is_set() or generation != self.gallery_cache_generation:
                            return False
                        self.gallery_cache_done = offset
                        self.gallery_cache_message = f"画廊缓存已跳过损坏帧 {step_index}"
                    return True

                try:
                    # worker 启动后先校验代次；窗口关闭或页面切换可能发生在线程真正获得运行时间之前。
                    if cancel_event.is_set() or generation != self.gallery_cache_generation:
                        return

                    # 目录创建也在保护范围内；权限或磁盘错误不能让 building 状态永久悬挂。
                    cache_dir.mkdir(parents=True, exist_ok=True)

                    for offset, step_index in enumerate(keyframes, start=1):
                        # 切换 session、重建间隔或关闭应用后立即停止旧任务。
                        if cancel_event.is_set() or generation != self.gallery_cache_generation:
                            return

                        step = steps[step_index]
                        source_path = session_dir / step["frame"]["path"]
                        cache_path = cache_dir / f"frame_{int(step_index):06d}.png"

                        try:
                            cache_is_stale = gallery_cache_is_stale(source_path, cache_path)
                        except OSError:
                            # 源文件缺失或不可读属于单帧数据问题；不让一个坏帧阻断其它可审核帧。
                            if not record_skipped_frame(step_index, offset):
                                return
                            continue

                        if cache_is_stale:
                            image = None
                            try:
                                # 源图只在解码阶段打开；convert 后立即关闭文件句柄，避免长 session 累积句柄。
                                with self.Image.open(source_path) as source_image:
                                    image = source_image.convert("RGB")
                                image.thumbnail((220, 138), self.Image.Resampling.BILINEAR)
                            except (OSError, ValueError):
                                # Pillow 无法识别/解码当前源图时只跳过该帧；MemoryError 等系统错误仍向外终止批次。
                                if image is not None:
                                    image.close()
                                if not record_skipped_frame(step_index, offset):
                                    return
                                continue

                            try:
                                # 每个代次/线程使用独占临时文件，取消中的旧 worker 不会与新 worker 争用同一路径。
                                temp_cache_path = cache_path.with_name(
                                    f".{cache_path.name}.{generation}.{threading.get_ident()}.tmp"
                                )
                                try:
                                    # 保存或 replace 失败通常表示磁盘/权限故障，必须终止本批，不能对剩余帧重复刷盘。
                                    image.save(temp_cache_path, format="PNG", compress_level=1)

                                    # 代次校验与原子 replace 必须位于同一临界区，彻底关闭检查后被新任务抢占的窗口。
                                    with self.gallery_cache_lock:
                                        if cancel_event.is_set() or generation != self.gallery_cache_generation:
                                            return
                                        temp_cache_path.replace(cache_path)
                                finally:
                                    temp_cache_path.unlink(missing_ok=True)
                            finally:
                                image.close()

                        # 解码期间可能发生 session 切换；发布前必须重新校验 generation/cancel。
                        if cancel_event.is_set() or generation != self.gallery_cache_generation:
                            return

                        with self.gallery_cache_lock:
                            # 锁内再做一次校验，防止检查后到写 dict 之间发生重建。
                            if cancel_event.is_set() or generation != self.gallery_cache_generation:
                                return
                            self.gallery_cache_paths[int(step_index)] = cache_path
                            self.gallery_cache_done = offset
                            self.gallery_cache_message = f"正在构建画廊 {offset} / {len(keyframes)}"

                except Exception as exc:
                    # 目录创建、索引结构等批次级错误统一在 finally 中结束状态。
                    fatal_error = str(exc)
                finally:
                    # ------------------------------- 收敛后台状态 -------------------------------
                    if cancel_event.is_set() or generation != self.gallery_cache_generation:
                        return

                    with self.gallery_cache_lock:
                        self.gallery_cache_building = False
                        if fatal_error:
                            self.gallery_cache_message = f"画廊缓存失败：{fatal_error}"
                        else:
                            self.gallery_cache_done = len(keyframes)
                            suffix = "" if skipped_count == 0 else f"，跳过 {skipped_count} 帧"
                            self.gallery_cache_message = f"画廊缓存完成 {len(keyframes)} / {len(keyframes)}{suffix}"

            self.gallery_cache_thread = threading.Thread(
                target=worker,
                name="gallery-cache-builder",
                daemon=True,
            )
            # 先登记再启动，thread.start 抛错时关闭流程仍能看到这个对象且不会误判为存活。
            self.gallery_cache_threads.append(self.gallery_cache_thread)

            try:
                self.gallery_cache_thread.start()
            except Exception as exc:
                # 启动失败时立即回滚 worker 引用和 building 状态，poller 不会无限等待。
                self.gallery_cache_threads.remove(self.gallery_cache_thread)
                with self.gallery_cache_lock:
                    self.gallery_cache_building = False
                    self.gallery_cache_message = f"画廊缓存线程启动失败：{exc}"
                self.status.set(self.gallery_cache_message)
                self.gallery_cache_thread = None
                return

            self.gallery_cache_poll_after_id = self.root.after(
                80,
                lambda token=generation: self._poll_gallery_cache_build(token),
            )

        def _restart_gallery_cache_after_previous(self) -> None:
            # 当前 after 已触发，先清空 ID，后续若旧线程未退出会登记唯一下一轮。
            self.gallery_cache_restart_after_id = None

            # 只保留仍存活 worker；退出线程及其闭包中持有的旧 steps/session 引用可以立即回收。
            self.gallery_cache_threads = [
                thread for thread in self.gallery_cache_threads if thread.is_alive()
            ]

            # 关闭中、离开标注页或 session 已被清空时不再恢复不可见的缩略图任务。
            if self._closing or self.current_page != "review" or self.review_state is None:
                return

            if self.gallery_cache_threads:
                # 当前图片解码尚未返回；继续复用同一个主线程轮询链，后台线程数量始终保持为一。
                self.gallery_cache_restart_after_id = self.root.after(
                    60,
                    self._restart_gallery_cache_after_previous,
                )
                return

            # 旧 worker 已完全退出，此时从应用当前状态读取最新 session/keyframes 并启动唯一新任务。
            self._start_gallery_cache_build()

        def _poll_gallery_cache_build(self, generation: int) -> None:
            # 当前 after 已触发，先清空 ID；下一轮若仍 building 会重新登记。
            self.gallery_cache_poll_after_id = None

            if generation != self.gallery_cache_generation:
                return
            with self.gallery_cache_lock:
                building = self.gallery_cache_building
                message = self.gallery_cache_message
            # 后台线程可继续构建缓存，但隐藏标注页不更新全局状态，也不创建不可见 Canvas 对象。
            if not self._closing and self.current_page == "review":
                if message:
                    self.status.set(message)
                self.render_gallery()

            if building:
                self.gallery_cache_poll_after_id = self.root.after(
                    160,
                    lambda token=generation: self._poll_gallery_cache_build(token),
                )

        def render_selected_step(self, *, redraw_gallery: bool = True) -> None:
            # 当前帧切换会同步刷新播放器、时间轴、检查器、任务字段和时间标签。
            self.render_player()
            self.render_progress()
            self.render_inspector()
            if redraw_gallery:
                self.render_gallery()
            self.update_current_task_field()
            self.update_time_label()

        def _schedule_player_resize_render(self, _event=None) -> None:
            # 连续 resize 只保留最后一次 70ms 去抖回调，避免为中间尺寸创建无用 PhotoImage。
            if self.player_resize_after_id is not None:
                try:
                    self.root.after_cancel(self.player_resize_after_id)
                except Exception:
                    pass

            self.player_resize_after_id = self.root.after(70, self._render_player_after_resize)

        def _render_player_after_resize(self) -> None:
            # 当前 resize 回调已经触发，先清空 ID，再按最终稳定尺寸重绘。
            self.player_resize_after_id = None
            self.render_player()

        def render_player(self) -> None:
            # ------------------------------- 绘制当前录制帧 -------------------------------
            canvas = self.player_canvas
            canvas.delete("all")
            self.player_image_bounds = None
            self.player_cursor_marker = None
            width = canvas.winfo_width()
            height = canvas.winfo_height()
            self._draw_player_background(canvas, width, height)
            if self.review_state is None or not self.review_state.steps:
                canvas.create_text(
                    width // 2,
                    height // 2,
                    text="载入录制后显示当前帧",
                    fill="#94A3B8",
                    font=("Microsoft YaHei UI", 10),
                )
                return
            max_w = max(100, width - 30)
            max_h = max(100, height - 30)
            try:
                photo, image_size = self._player_photo_for_step(self.selected_step, max_w=max_w, max_h=max_h)
            except MemoryError:
                # 清理播放器和画廊的 Tcl/Pillow 图像引用，避免 MemoryError 逃出 Tk 回调后继续预载图片。
                self.handle_image_memory_pressure(source="播放器")
                canvas.delete("all")
                self._draw_player_background(canvas, width, height)
                canvas.create_text(
                    width // 2,
                    height // 2,
                    text="可用内存不足，已释放图片缓存\n请关闭其它占用内存的程序后重试",
                    fill="#B42318",
                    justify=self.tk.CENTER,
                    width=max(120, width - 80),
                    font=("Microsoft YaHei UI", 10),
                )
                return
            except Exception as exc:
                # 单帧文件损坏时保留审核页和导航能力，用户仍可跳到其它帧或修复源文件。
                canvas.create_text(
                    width // 2,
                    height // 2,
                    text=f"当前帧无法读取\n{exc}",
                    fill="#B42318",
                    justify=self.tk.CENTER,
                    width=max(120, width - 80),
                    font=("Microsoft YaHei UI", 10),
                )
                self.status.set(f"当前帧无法读取：{self.selected_step}")
                return
            self.player_photo = photo
            self.player_render_size = (max_w, max_h)
            cx = width // 2
            cy = height // 2
            canvas.create_image(cx, cy, image=self.player_photo)
            image_w, image_h = image_size
            image_bounds = (
                cx - image_w // 2,
                cy - image_h // 2,
                cx - image_w // 2 + image_w,
                cy - image_h // 2 + image_h,
            )
            self.player_image_bounds = image_bounds
            marker_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
            self.player_cursor_marker = self._draw_player_cursor_marker(canvas, marker_state, image_bounds)
            self._draw_speed_overlay(canvas, cx, cy)
            if not self.playing:
                self._draw_player_nav_controls(canvas, width, cy)
            self._schedule_player_preload()

        def _player_photo_for_step(self, step_index: int, *, max_w: int, max_h: int):
            # 播放器图片只允许从当前已载入 session 的规范帧路径读取。
            if self.review_state is None or not self.review_state.steps:
                raise ValueError("recording session is not loaded")
            bounded_index = max(0, min(int(step_index), len(self.review_state.steps) - 1))
            step = self.review_state.steps[bounded_index]
            path = self.review_state.session_dir / step["frame"]["path"]
            key = (str(path), int(max_w), int(max_h))
            cached = self.player_photo_cache.get(key)
            if cached is not None:
                self.player_photo_cache.move_to_end(key)
                return cached

            # 源 PNG 和 convert 后 RGB 对象都显式关闭；PhotoImage 已复制显示所需像素。
            with self.Image.open(path) as source_image:
                image = source_image.convert("RGB")

            try:
                image.thumbnail((max_w, max_h), self.Image.Resampling.BILINEAR)
                photo = self.ImageTk.PhotoImage(image)
                cached = (photo, tuple(image.size))
            finally:
                image.close()

            # player cache 使用 LRU，连续回放不会无限保留 Tk PhotoImage。
            self.player_photo_cache[key] = cached
            self.player_photo_cache.move_to_end(key)
            while len(self.player_photo_cache) > self.player_photo_cache_limit:
                self.player_photo_cache.popitem(last=False)
            return cached

        def _schedule_player_preload(self) -> None:
            # 连续选帧时先取消上一轮 idle 预载，队列始终围绕最新 selected_step。
            if self.player_preload_after_id is not None:
                try:
                    self.root.after_cancel(self.player_preload_after_id)
                except Exception:
                    pass

            # 只登记当前选中帧附近且仍在范围内的索引。
            if self.review_state is None or not self.review_state.steps:
                self.player_preload_queue = []
                self.player_preload_after_id = None
                return

            step_count = len(self.review_state.steps)
            self.player_preload_queue = [
                self.selected_step + offset
                for offset in (1, -1, 2, -2)
                if 0 <= self.selected_step + offset < step_count
            ]
            self.player_preload_after_id = self.root.after_idle(self._preload_neighbor_player_frames)

        def _preload_neighbor_player_frames(self) -> None:
            # 当前 idle 回调已经触发，先清空 ID；剩余队列会在末尾重新登记。
            self.player_preload_after_id = None
            if (
                    self.review_state is None
                    or not self.review_state.steps
                    or self.player_render_size is None
                    or not self.player_preload_queue
            ):
                return

            # 每个 idle 周期最多解码一帧，避免一次连续解码四张 PNG 阻塞交互。
            max_w, max_h = self.player_render_size
            index = self.player_preload_queue.pop(0)

            try:
                self._player_photo_for_step(index, max_w=max_w, max_h=max_h)
            except MemoryError:
                # 邻帧预载属于可选优化；内存不足时释放全部显示缓存并终止本轮预载队列。
                self.handle_image_memory_pressure(source="邻帧预载")
                return
            except Exception:
                # 单个邻帧损坏不影响当前帧审核，继续预载队列中的其它候选帧。
                pass

            # 剩余邻帧继续分散到后续 idle 周期。
            if self.player_preload_queue and not self._closing:
                self.player_preload_after_id = self.root.after_idle(self._preload_neighbor_player_frames)

        def handle_image_memory_pressure(self, *, source: str) -> None:
            # ------------------------------- 停止后续图片分配 -------------------------------
            # 已登记的 idle 预载必须取消，否则当前回调返回后仍会继续创建高分辨率 PhotoImage。
            if self.player_preload_after_id is not None:
                try:
                    self.root.after_cancel(self.player_preload_after_id)
                except Exception:
                    # Tk 窗口关闭期间 after id 可能已经失效；缓存释放仍需继续完成。
                    pass
                self.player_preload_after_id = None

            # ------------------------------- 释放 Tcl 图片强引用 -------------------------------
            # 集中清空预载队列、当前画廊引用和两组 LRU，避免各异常分支遗漏其中一类对象。
            clear_image_reference_collections(
                player_preload_queue=self.player_preload_queue,
                player_photo_cache=self.player_photo_cache,
                gallery_photos=self.gallery_photos,
                gallery_photo_cache=self.gallery_photo_cache,
            )

            # player_photo 是当前画布图片的独立 Python 强引用，不包含在播放器 LRU 容器内。
            self.player_photo = None

            # 状态栏明确说明已执行降载；用户可在释放系统内存后重新选择帧触发解码。
            self.status.set(f"{source}可用内存不足，已释放图片缓存")

        def _draw_player_cursor_marker(
                self,
                canvas,
                state: Mapping[str, Any],
                image_bounds: tuple[int, int, int, int],
        ) -> tuple[float, float, int] | None:
            # cursor 使用录制参考坐标系；非法或窗口外坐标由检查器警告，不在图片上绘制错误标记。
            cursor = state.get("cursor", {})
            try:
                cursor_x = float(cursor.get("x", 0))
                cursor_y = float(cursor.get("y", 0))
                reference_width = float(cursor.get("reference_width", 1500))
                reference_height = float(cursor.get("reference_height", 1500))
            except (TypeError, ValueError):
                return None
            if reference_width <= 0 or reference_height <= 0:
                return None
            if cursor_x < 0 or cursor_y < 0 or cursor_x > reference_width or cursor_y > reference_height:
                return None

            left, top, right, bottom = image_bounds
            marker_x = left + (right - left) * cursor_x / reference_width
            marker_y = top + (bottom - top) * cursor_y / reference_height
            radius = max(7, min(14, int(min(right - left, bottom - top) * 0.018)))

            # Canvas 原生椭圆不创建临时 RGBA/PhotoImage；逐帧回放时不会反复分配 Tcl 图像对象。
            canvas.create_oval(
                marker_x - radius,
                marker_y - radius,
                marker_x + radius,
                marker_y + radius,
                fill="#64748B",
                outline="#F8FAFC",
                width=max(2, radius // 4),
                tags="cursor_marker",
            )
            return marker_x, marker_y, radius

        def _draw_player_background(self, canvas, width: int, height: int) -> None:
            # ------------------------------- 绘制轻量 Canvas 背景 -------------------------------
            width = max(2, int(width))
            height = max(2, int(height))

            # 直接使用现有圆角 Canvas primitive，避免每次 resize 创建 4x RGBA 大图和 PhotoImage 缓存。
            self._draw_round_rect(
                canvas,
                1,
                1,
                width - 1,
                height - 1,
                8,
                fill="#111827",
                outline="#111827",
                tags="player_bg",
            )

        def _draw_speed_overlay(self, canvas, cx: int, cy: int) -> None:
            # overlay 为空或显示期限已过时不创建新的 Canvas 文本项。
            if not self.speed_overlay_text:
                return
            if time.perf_counter() > self.speed_overlay_until:
                self.speed_overlay_text = ""
                return
            canvas.create_text(
                cx,
                cy,
                text=self.speed_overlay_text,
                fill="#94A3B8",
                font=("Microsoft YaHei UI", 20, "bold"),
            )

        def _show_speed_overlay(self) -> None:
            # 当前合成倍率短暂显示在播放器中央，重复切换只保留最新计时器。
            self.speed_overlay_text = self._format_speed_label(self._speed_factor())
            self.speed_overlay_until = time.perf_counter() + 0.75
            self.render_player()

            # 重复切换速度时取消旧 overlay 回调，避免多次无意义重绘。
            if self.speed_overlay_after_id is not None:
                try:
                    self.root.after_cancel(self.speed_overlay_after_id)
                except Exception:
                    pass

            self.speed_overlay_after_id = self.root.after(760, self._finish_speed_overlay)

        def _finish_speed_overlay(self) -> None:
            # overlay 定时结束后清空 ID 并按当前播放状态重绘。
            self.speed_overlay_after_id = None
            self.render_player()

        def _draw_player_nav_controls(self, canvas, width: int, cy: int) -> None:
            # 暂停状态在画布左右显示上一按下帧、上一帧、下一帧和下一按下帧四个熟悉符号。
            fill = "#A8B3C4"
            active_fill = "#D8E2EF"
            canvas.create_text(30, cy, text="<<", fill=fill, font=("Segoe UI", 17), tags="jump_prev_press")
            canvas.create_text(66, cy, text="<", fill=active_fill, font=("Segoe UI", 22), tags="prev_frame")
            canvas.create_text(width - 66, cy, text=">", fill=active_fill, font=("Segoe UI", 22), tags="next_frame")
            canvas.create_text(width - 30, cy, text=">>", fill=fill, font=("Segoe UI", 17), tags="jump_next_press")

        def on_player_mouse_down(self, event) -> None:
            # 每次按下先重置旧拖拽状态，再判断 cursor marker 或左右导航命中。
            self.cursor_dragging = False
            self.cursor_drag_moved = False
            self.cursor_drag_target_index = None
            if self._event_hits_cursor_marker(event):
                # 最后一帧只有当前状态，没有可编辑的下一帧 action target。
                target_index = self._cursor_drag_target_index()
                if target_index is None:
                    self.status.set("最后一帧没有后继动作，不能修改目标鼠标位置")
                    return

                self.pause_playback()
                self.cursor_dragging = True
                self.cursor_drag_target_index = target_index
                # 按下只进入拖动状态，不立即改写坐标；单击 marker 不应产生无意义 JSONL 事务。
                return
            self._handle_player_nav_click(event.x)

        def on_player_mouse_drag(self, event) -> None:
            # 只有从有效 cursor marker 开始的拖拽才更新内存预览。
            if not self.cursor_dragging:
                return
            self.cursor_drag_moved = True
            self._update_cursor_drag_preview(event.x, event.y)

        def on_player_mouse_up(self, event) -> None:
            # 未进入拖拽时释放事件不做任何持久化。
            if not self.cursor_dragging:
                return
            # 只有收到真实 B1-Motion 后才提交最终坐标，普通单击保持录制数据不变。
            if self.cursor_drag_moved:
                self._update_cursor_drag_preview(event.x, event.y)
                self._persist_cursor_drag()
            self.cursor_dragging = False
            self.cursor_drag_moved = False
            self.cursor_drag_target_index = None

        def _handle_player_nav_click(self, x: int) -> None:
            # 画布左右各两级命中区分别对应普通逐帧和按下边缘跳转。
            width = self.player_canvas.winfo_width()
            if x < 48:
                self.previous_input_down_frame()
            elif x < 90:
                self.previous_frame()
            elif x > width - 48:
                self.next_input_down_frame()
            elif x > width - 90:
                self.next_frame()

        def _event_hits_cursor_marker(self, event) -> bool:
            # marker 未绘制或没有有效时间轴时不能启动目标坐标拖拽。
            if self.review_state is None or not self.review_state.steps or self.player_cursor_marker is None:
                return False
            marker_x, marker_y, radius = self.player_cursor_marker
            hit_radius = max(radius + 10, 18)
            return (float(event.x) - marker_x) ** 2 + (float(event.y) - marker_y) ** 2 <= hit_radius ** 2

        def _cursor_drag_target_index(self) -> int | None:
            # 当前 observation 的可编辑动作目标位于下一 step；最后一帧没有后继目标。
            if self.review_state is None or not self.review_state.steps:
                return None
            if self.selected_step + 1 >= len(self.review_state.steps):
                return None
            return target_step_index_for_step(self.review_state.steps, self.selected_step)

        def _cursor_from_player_canvas_point(self, x: int, y: int) -> tuple[int, int] | None:
            # Canvas 点按实际图片边界映射回目标 input_state 的参考坐标系。
            if self.review_state is None or not self.review_state.steps or self.player_image_bounds is None:
                return None
            target_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
            cursor = target_state.get("cursor", {})
            try:
                reference_width = max(1, int(cursor.get("reference_width", 1500)))
                reference_height = max(1, int(cursor.get("reference_height", 1500)))
            except (TypeError, ValueError):
                reference_width = 1500
                reference_height = 1500
            left, top, right, bottom = self.player_image_bounds
            image_width = max(1, right - left)
            image_height = max(1, bottom - top)
            normalized_x = (float(x) - left) * reference_width / image_width
            normalized_y = (float(y) - top) * reference_height / image_height
            cursor_x = max(0, min(int(round(normalized_x)), reference_width))
            cursor_y = max(0, min(int(round(normalized_y)), reference_height))
            return cursor_x, cursor_y

        def _update_cursor_drag_preview(self, x: int, y: int) -> None:
            # 拖动期间只修改内存中的下一状态并重绘，不执行高频 JSONL 写入。
            if self.review_state is None or not self.review_state.steps:
                return
            if self.cursor_drag_target_index is None:
                return
            cursor = self._cursor_from_player_canvas_point(x, y)
            if cursor is None:
                return
            target_index = set_target_cursor_for_step(
                self.review_state.steps,
                self.selected_step,
                cursor_x=cursor[0],
                cursor_y=cursor[1],
            )
            self.cursor_drag_target_index = target_index
            self.render_player()
            self.render_inspector()

        def _persist_cursor_drag(self) -> None:
            # 鼠标释放后只提交一个被修改的 target step，后台线程流式 patch 长 JSONL。
            if self.review_state is None or not self.review_state.steps:
                return
            target_index = self.cursor_drag_target_index
            if target_index is None:
                # 最后一帧没有后继 input_state，不能生成可持久化的鼠标目标。
                return
            self._write_recording_steps_async(
                changed_step_indices=(target_index,),
                status_message=f"鼠标目标已保存：帧 {self.selected_step} → 输入状态 {target_index}",
            )

        def toggle_target_key_down(self, key: str) -> str:
            # 键帽点击切换下一状态中的规范键名，并阻止事件继续传播。
            self._toggle_target_input_down(field="keys_down", value=key, label=key)
            return "break"

        def toggle_target_mouse_button_down(self, button: str) -> str:
            # 鼠标示意图与键盘共用同一目标保持态更新入口。
            self._toggle_target_input_down(field="mouse_buttons_down", value=button, label=button)
            return "break"

        def _toggle_target_input_down(self, *, field: str, value: str, label: str) -> None:
            # 没有时间轴或空键名时不产生修改。
            if self.review_state is None or not self.review_state.steps:
                return
            if not value:
                return
            if self.selected_step + 1 >= len(self.review_state.steps):
                self.status.set("最后一帧没有后继动作，不能修改目标键鼠状态")
                return
            if self.playing:
                self.pause_playback()
            target_index, enabled = toggle_target_input_down(
                self.review_state.steps,
                self.selected_step,
                field=field,
                value=value,
            )

            # ------------------------------- 增量更新按下边缘索引 -------------------------------
            # target input_state 变化只会影响 selected->target 和 target->next 两个相邻 transition。
            updated_input_down_steps = list(self.review_input_down_steps)
            for candidate_index in (target_index - 1, target_index):
                if candidate_index < 0 or candidate_index + 1 >= len(self.review_state.steps):
                    continue

                # position 是候选下标在当前有序索引中的插入点。
                position = bisect_left(updated_input_down_steps, candidate_index)
                indexed = (
                        position < len(updated_input_down_steps)
                        and updated_input_down_steps[position] == candidate_index
                )
                is_press_edge = step_is_input_down_navigation_target(self.review_state.steps, candidate_index)

                # 新产生的按下边缘插入一次；已经消失的边缘从索引中删除。
                if is_press_edge and not indexed:
                    updated_input_down_steps.insert(position, candidate_index)
                elif not is_press_edge and indexed:
                    updated_input_down_steps.pop(position)

            # 冻结回 tuple，导航期间不会观察到半更新列表。
            self.review_input_down_steps = tuple(updated_input_down_steps)

            state_text = "按下" if enabled else "松开"
            self._write_recording_steps_async(
                changed_step_indices=(target_index,),
                status_message=(
                    f"目标输入已保存：帧 {self.selected_step} -> input_state {target_index}，"
                    f"{label} {state_text}"
                ),
            )
            self.render_inspector()

        def _write_recording_steps_async(
                self,
                *,
                changed_step_indices: Sequence[int],
                status_message: str,
        ) -> None:
            # 没有审核状态时不存在可绑定的 session 目录和版本基线。
            if self.review_state is None:
                return

            # 在 Tk 主线程立即复制少量修改行，后台线程绝不读取仍在变化的 review_state。
            replacements = {
                int(step_index): copy.deepcopy(self.review_state.steps[int(step_index)])
                for step_index in changed_step_indices
            }

            if not replacements:
                self.status.set(status_message)
                return

            session_dir = self.review_state.session_dir

            with self.steps_write_lock:
                # 同一 session 的重复编辑按 step_index 覆盖，worker 下一轮一次性流式提交。
                pending_for_session = self.pending_step_replacements.setdefault(session_dir, {})
                pending_for_session.update(replacements)
                self.pending_step_status[session_dir] = status_message

                # 第一批编辑固定载入时版本；写线程运行期间到达的新编辑暂时继承它，前一批成功后会推进到新版本。
                self.pending_step_expected_versions.setdefault(
                    session_dir,
                    self.review_steps_file_versions.get(session_dir, self.review_state.steps_file_version),
                )

                if self.steps_write_running:
                    self.status.set(f"{status_message}（正在保存）")
                    return

                self.steps_write_running = True

            self.status.set(f"{status_message}（正在保存）")
            self.steps_write_thread = threading.Thread(
                target=self._recording_steps_write_worker,
                name="recording-steps-writer",
                daemon=True,
            )

            try:
                # 只有线程成功启动后，steps_write_running=True 才对应真实消费者。
                self.steps_write_thread.start()
            except Exception as exc:
                # pending replacement 已经留在队列中；清除运行标记后，下一次编辑或关闭流程可以重试。
                with self.steps_write_lock:
                    self.steps_write_running = False
                self.steps_write_thread = None
                self.status.set(f"录制标注写线程启动失败：{exc}")

        def _recording_steps_write_worker(self) -> None:
            # ------------------------------- 串行提交少量 step replacement -------------------------------
            while True:
                with self.steps_write_lock:
                    if not self.pending_step_replacements:
                        # 所有 session 的待写修改都已提交，释放单 worker 标记。
                        self.steps_write_running = False
                        return

                    # OrderedDict 保持用户编辑发生顺序；弹出后新编辑会进入下一轮，不与当前快照竞态。
                    session_dir, replacements = self.pending_step_replacements.popitem(last=False)
                    status_message = self.pending_step_status.pop(session_dir, "录制标注已保存")

                    # 正常路径从 pending 表取得版本；两个后备来源只在旧状态恢复或防御性缺失时按需查询。
                    expected_file_version = self.pending_step_expected_versions.pop(session_dir, None)
                    if expected_file_version is None:
                        expected_file_version = self.review_steps_file_versions.get(session_dir)
                    if expected_file_version is None:
                        expected_file_version = recording_steps_file_version(session_dir)

                try:
                    # patch_recording_steps 流式复制原 JSONL，只重新编码 replacements 指定的少量行。
                    committed_file_version = patch_recording_steps(
                        session_dir,
                        replacements,
                        expected_file_version=expected_file_version,
                    )
                    if committed_file_version is None:
                        raise RuntimeError("录制标注写入没有返回提交后的文件版本")
                except Exception as exc:
                    def fail(message=str(exc)) -> None:
                        # 写盘错误由主线程显示；replacement 已重新放回待写队列，不会静默丢失。
                        self.status.set(f"保存录制标注失败：{message}")

                    self._post_ui_callback(fail)

                    # 失败后把当前 replacement 放回队首并停止，避免静默丢失但也不无限自动重试刷盘。
                    with self.steps_write_lock:
                        # 写盘期间到达的同 session 修改必须逐帧合并；较新修改覆盖同一 step 的旧快照。
                        self.pending_step_replacements = prepend_failed_step_replacements(
                            self.pending_step_replacements,
                            session_dir,
                            replacements,
                        )

                        # 如果期间已有新状态文案则保留它；否则恢复失败批次原提示。
                        self.pending_step_status.setdefault(session_dir, status_message)

                        # 失败批次继续绑定原始版本；外部时间轴已经变化时必须等用户重新载入，不能自动改绑。
                        self.pending_step_expected_versions.setdefault(session_dir, expected_file_version)
                        self.steps_write_running = False
                    return

                # ------------------------------- 推进连续编辑版本 -------------------------------
                with self.steps_write_lock:
                    # 当前成功提交成为此 session 的最新已知版本。
                    self.review_steps_file_versions[session_dir] = committed_file_version

                    # 写盘期间到达的同 session 编辑以刚提交版本为下一笔事务起点。
                    if session_dir in self.pending_step_replacements:
                        self.pending_step_expected_versions[session_dir] = committed_file_version

                def done(message=status_message) -> None:
                    # 每批成功状态经 UI 队列提交，后台 writer 不直接访问 Tk Variable。
                    self.status.set(message)

                self._post_ui_callback(done)

        def render_progress(self) -> None:
            # 顶部进度条每次选帧只重建少量任务线段、排除纹理和一个当前位置手柄。
            canvas = self.progress_canvas
            canvas.delete("all")
            self.progress_boundary_hitboxes = []
            width = canvas.winfo_width()
            if width <= 1:
                return
            left = 10
            right = max(left + 1, width - 10)
            y = 14
            self._draw_task_progress_track(canvas, left, right, y, draw_boundaries=True)
            if self.review_state is None or not self.review_state.steps:
                return
            count = len(self.review_state.steps)
            handle_x = left + int((right - left) * self.selected_step / max(1, count - 1))
            self._draw_progress_handle(canvas, handle_x, y, "progress_handle_photo")

        def on_progress_click(self, event) -> None:
            # 没有时间轴时进度条点击不产生导航。
            if self.review_state is None or not self.review_state.steps:
                return
            for x1, y1, x2, y2, step_index in self.progress_boundary_hitboxes:
                if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                    self.pause_playback()
                    self.select_step(step_index, redraw_gallery=False, clear_gallery_selection=True,
                                     sync_gallery_view=True)
                    self.status.set(f"已选择任务边界：帧 {step_index}")
                    return
            width = max(1, self.progress_canvas.winfo_width())
            count = len(self.review_state.steps)
            left = 10
            right = max(left + 1, width - 10)
            x = max(left, min(event.x, right))
            self.select_step(
                int(round((x - left) * (count - 1) / (right - left))),
                redraw_gallery=False,
                clear_gallery_selection=True,
                sync_gallery_view=True,
            )

        def render_gallery(self) -> None:
            # 已登记的延迟重绘被本次同步绘制吸收，避免同一状态连续绘制两遍。
            sync_to_selected = False
            if self.gallery_render_after_id is not None:
                sync_to_selected = self.gallery_render_sync_to_selected
                self.gallery_render_sync_to_selected = False
                try:
                    self.root.after_cancel(self.gallery_render_after_id)
                except Exception:
                    pass
                self.gallery_render_after_id = None
            canvas = self.gallery_canvas
            canvas.delete("all")
            self.gallery_photos = []
            width = max(1, canvas.winfo_width())
            canvas.create_text(14, 10, anchor=self.tk.NW, text="关键帧画廊", fill="#0F172A",
                               font=("Microsoft YaHei UI", 10))
            track_y = 42
            if self.review_state is None or not self.gallery_keyframes:
                viewport_left = int(canvas.canvasx(0))
                track_left = viewport_left + 14
                track_right = max(track_left + 1, viewport_left + width - 14)
                self._draw_task_progress_track(canvas, track_left, track_right, track_y)
                empty_text = (
                    "载入录制后显示关键帧"
                    if self.review_state is None
                    else "当前录制没有可显示的关键帧"
                )
                canvas.create_text(
                    viewport_left + width // 2,
                    98,
                    text=empty_text,
                    fill="#94A3B8",
                    font=("Microsoft YaHei UI", 9),
                )
                canvas.configure(scrollregion=(0, 0, 0, 0))
                self.gallery_scroll_first = 0.0
                self.gallery_scroll_last = 1.0
                return
            with self.gallery_cache_lock:
                # 这里只读取进度标量；完整 cache path 表可能随长 session 很大，不能每次重绘都复制。
                cache_done = int(self.gallery_cache_done)
                cache_total = int(self.gallery_cache_total)
                cache_building = bool(self.gallery_cache_building)
                cache_message = str(self.gallery_cache_message)
            y = 60
            item_w = 118
            item_h = 74
            item_gap = 12
            item_stride = item_w + item_gap
            count = len(self.review_state.steps)
            content_width = max(width, 20 + len(self.gallery_keyframes) * item_stride)
            canvas.configure(scrollregion=(0, 0, content_width, 152))
            if sync_to_selected:
                self._sync_gallery_view_to_selected_step()
            viewport_left = int(canvas.canvasx(0))
            viewport_right = viewport_left + width
            track_left = viewport_left + 14
            track_right = max(track_left + 1, viewport_left + width - 14)
            self._draw_task_progress_track(canvas, track_left, track_right, track_y)
            if count > 1:
                handle_x = track_left + int((track_right - track_left) * self.selected_step / (count - 1))
                self._draw_progress_handle(canvas, handle_x, track_y, "gallery_handle_photo")
            if cache_total:
                progress_x = track_left + int(
                    (track_right - track_left) * min(cache_done, cache_total) / max(1, cache_total))
                canvas.create_line(track_left, track_y + 12, track_right, track_y + 12, fill="#E2E8F0", width=3,
                                   capstyle=self.tk.ROUND)
                canvas.create_line(track_left, track_y + 12, progress_x, track_y + 12, fill="#27AE60", width=3,
                                   capstyle=self.tk.ROUND)
                if cache_building or cache_done < cache_total:
                    canvas.create_text(
                        track_right,
                        10,
                        anchor=self.tk.NE,
                        text=cache_message or f"正在构建画廊 {cache_done} / {cache_total}",
                        fill="#64748B",
                        font=("Microsoft YaHei UI", 9),
                    )
            # ------------------------------- 虚拟化可见关键帧卡片 -------------------------------
            # Canvas scrollregion 保留完整时间轴宽度，但只为视口及左右一个缓冲卡片创建对象和 PhotoImage。
            first_visible_index = max(0, (viewport_left - 10) // item_stride - 1)
            last_visible_index = min(
                len(self.gallery_keyframes),
                max(first_visible_index + 1, (viewport_right - 10) // item_stride + 2),
            )

            # 只复制当前视口及缓冲区会访问的少量路径，render 成本与可见卡片数而不是总帧数相关。
            visible_step_indices = self.gallery_keyframes[first_visible_index:last_visible_index]
            with self.gallery_cache_lock:
                cache_paths = {
                    int(step_index): self.gallery_cache_paths[int(step_index)]
                    for step_index in visible_step_indices
                    if int(step_index) in self.gallery_cache_paths
                }

            for index in range(first_visible_index, last_visible_index):
                # x 由全局关键帧下标计算，虚拟化不会改变点击命中和滚动坐标。
                x = 10 + index * item_stride
                step_index = self.gallery_keyframes[index]
                step = self.review_state.steps[step_index]
                task = self._task_for_step(step_index)
                color = task.get("color") or "#CBD5E1"
                card_fill = softened_hex_color(str(color), 0.82)
                selected = index in self.gallery_selection
                selected_outline = "#2176D2"
                self._draw_round_rect(
                    canvas,
                    x - 4,
                    y - 4,
                    x + item_w,
                    y + item_h,
                    8,
                    fill=card_fill,
                    outline=selected_outline if selected else card_fill,
                    tags=f"gallery_{index}",
                )
                if selected:
                    self._draw_round_rect(canvas, x - 1, y - 1, x + item_w - 3, y + item_h - 3, 8, fill=card_fill,
                                          outline=selected_outline, tags=f"gallery_{index}")
                try:
                    photo = self._gallery_photo_for_step(
                        step_index,
                        item_w=item_w,
                        item_h=item_h,
                        cache_paths=cache_paths,
                    )
                except MemoryError:
                    # 一个可见卡片分配失败后立即终止本轮绘制，避免对其余卡片重复触发内存分配。
                    self.handle_image_memory_pressure(source="关键帧画廊")
                    canvas.delete("all")
                    canvas.create_text(
                        width // 2,
                        68,
                        text="可用内存不足，已释放图片缓存",
                        fill="#B42318",
                        font=("Microsoft YaHei UI", 10),
                    )
                    canvas.configure(scrollregion=(0, 0, 0, 0))
                    return
                if photo is None:
                    self._draw_round_rect(canvas, x + 18, y + 16, x + item_w - 22, y + item_h - 16, 4,
                                          fill=softened_hex_color(str(color), 0.55), outline="",
                                          tags=f"gallery_{index}")
                else:
                    self.gallery_photos.append(photo)
                    canvas.create_image(x + item_w // 2 - 2, y + item_h // 2, image=photo, tags=(f"gallery_{index}",))
                if self.review_step_is_excluded(step_index):
                    self._draw_training_exclusion_card_overlay(canvas, x - 4, y - 4, x + item_w, y + item_h,
                                                               tags=f"gallery_{index}")
                    if selected:
                        self._draw_round_rect(canvas, x - 1, y - 1, x + item_w - 3, y + item_h - 3, 8, fill="",
                                              outline=selected_outline, tags=f"gallery_{index}")
                ts = int(step["timestamp_ms"])
                canvas.create_text(x + 4, y + item_h + 14, anchor=self.tk.W, text=f"{format_ms(ts)}", fill="#334155",
                                   font=("Microsoft YaHei UI", 8), tags=(f"gallery_{index}",))

            # scrollregion 始终表示全部关键帧，不受当前可见卡片数量影响。
            canvas.configure(scrollregion=(0, 0, content_width, 152))

        def _draw_training_exclusion_card_overlay(self, canvas, x1: int, y1: int, x2: int, y2: int, *,
                                                  tags: str) -> None:
            # 排除卡片使用灰底和斜线纹理，不能只依赖颜色表达训练状态。
            self._draw_round_rect(canvas, x1, y1, x2, y2, 8, fill="#D8DEE8", outline="#D8DEE8", tags=tags)
            step = 9
            diag = 12
            sx = x1 - diag
            while sx <= x2:
                ax = max(x1, sx)
                bx = min(x2, sx + diag)
                if bx > ax:
                    canvas.create_line(ax, y2, bx, y1, fill="#111827", width=1, tags=tags)
                sx += step

        def _gallery_photo_for_step(self, step_index: int, *, item_w: int, item_h: int,
                                    cache_paths: Mapping[int, Path]):
            # LRU key 同时绑定 step 和渲染尺寸，窗口布局变化后不会复用错误大小的 PhotoImage。
            key = (int(step_index), int(item_w), int(item_h))
            cached = self.gallery_photo_cache.get(key)
            if cached is not None:
                self.gallery_photo_cache.move_to_end(key)
                return cached
            path = cache_paths.get(int(step_index))
            if path is None or not path.exists():
                return None
            try:
                # PhotoImage 创建完成后即可关闭 Pillow 对象。
                with self.Image.open(path) as source_image:
                    image = source_image.convert("RGB")

                try:
                    image.thumbnail((item_w - 20, item_h - 12), self.Image.Resampling.BILINEAR)
                    photo = self.ImageTk.PhotoImage(image)
                finally:
                    image.close()
            except MemoryError:
                # 内存不足必须由 Tk 主线程统一报告，不能显示成普通缺图占位后继续分配。
                raise
            except Exception:
                # 单张缓存损坏只让当前卡片显示占位，其他画廊卡片仍可正常审核。
                return None

            # 有界 LRU 防止长 session 的画廊滚动把所有缩略图永久留在 Tcl 内存。
            self.gallery_photo_cache[key] = photo
            self.gallery_photo_cache.move_to_end(key)
            while len(self.gallery_photo_cache) > self.gallery_photo_cache_limit:
                self.gallery_photo_cache.popitem(last=False)
            return photo

        def on_gallery_xscroll(self, first: str, last: str) -> None:
            # xscrollcommand 在视口移动后提供新的比例范围。
            next_first = float(first)
            next_last = float(last)
            changed = (
                    abs(next_first - self.gallery_scroll_first) > 1e-6
                    or abs(next_last - self.gallery_scroll_last) > 1e-6
            )
            self.gallery_scroll_first = next_first
            self.gallery_scroll_last = next_last

            # 虚拟化画廊需要在滚动后重建新的可见卡片；16ms 合并连续滚轮/拖动事件。
            if changed and self.current_page == "review" and not self._closing:
                self._schedule_gallery_render(delay_ms=16)

        def on_gallery_press(self, event) -> None:
            # 进度轨和卡片选择使用互斥 drag_mode，拖动过程中不会混淆两种语义。
            if self._gallery_progress_hit(event.x, event.y):
                self.gallery_drag_mode = "progress"
                self.gallery_drag_start = None
                self._seek_gallery_progress(event.x)
                return
            index = self._gallery_index_at(event.x, event.y)
            if index is None:
                if self._gallery_clear_selection_hit(event.y):
                    self.gallery_selection.clear()
                    self.render_gallery()
                return
            self.gallery_drag_mode = "selection"
            self.gallery_drag_start = index
            self._toggle_gallery_selection(index)
            self.select_step(self.gallery_keyframes[index], redraw_gallery=False)
            self.render_gallery()

        def on_gallery_drag(self, event) -> None:
            # 进度拖动持续 seek；卡片拖动持续扩展一个连续选择区间。
            if self.gallery_drag_mode == "progress":
                self._seek_gallery_progress(event.x)
                return
            if self.gallery_drag_start is None:
                return
            index = self._gallery_index_at(event.x, event.y)
            if index is None:
                return
            self.gallery_selection = set(
                range(min(self.gallery_drag_start, index), max(self.gallery_drag_start, index) + 1))
            self.render_gallery()

        def on_gallery_release(self, _event) -> None:
            # 释放后清空拖动起点和模式，下一次按下重新判定交互类型。
            self.gallery_drag_start = None
            self.gallery_drag_mode = None

        def _toggle_gallery_selection(self, index: int) -> None:
            # 单击卡片对其选择状态做集合异或，不影响其它已选卡片。
            if index in self.gallery_selection:
                self.gallery_selection.remove(index)
            else:
                self.gallery_selection.add(index)

        def _gallery_clear_selection_hit(self, y: int) -> bool:
            # 卡片文字下方空白区作为明确的“清空选择”命中带。
            return int(y) >= 136

        def _gallery_progress_hit(self, _x: int, y: int) -> bool:
            # 进度轨占据固定垂直带；x 会在 seek 时再夹到可用宽度。
            if self.review_state is None or not self.review_state.steps:
                return False
            return 28 <= int(y) <= 56

        def _seek_gallery_progress(self, x: int) -> None:
            # 画廊进度轨固定在可见视口内，使用事件局部 x 映射完整时间轴。
            if self.review_state is None or not self.review_state.steps:
                return
            width = max(1, self.gallery_canvas.winfo_width())
            left = 14
            right = max(left + 1, width - 14)
            bounded_x = max(left, min(int(x), right))
            count = len(self.review_state.steps)
            step_index = int(round((bounded_x - left) * (count - 1) / (right - left)))
            self.select_step(step_index, redraw_gallery=True, clear_gallery_selection=True, sync_gallery_view=True)

        def _gallery_index_at(self, x: int, y: int) -> int | None:
            # 横坐标先转换到可滚动画布坐标，再按固定卡片 stride 做 O(1) 命中测试。
            canvas_x = int(self.gallery_canvas.canvasx(x))
            item_w = 118
            gap = 12
            start = 6
            if y < 56 or y > 136 or canvas_x < start:
                return None
            index = (canvas_x - start) // (item_w + gap)
            local = (canvas_x - start) % (item_w + gap)
            if 0 <= index < len(self.gallery_keyframes) and local <= item_w + 4:
                return int(index)
            return None

        def render_inspector(self) -> None:
            # 未载入时间轴时清空全部检查器控件，并使下次有效状态强制重绘键盘。
            if self.review_state is None or not self.review_state.steps:
                self.keyboard_canvas.delete("all")
                self.keyboard_render_signature = None
                if hasattr(self, "mouse_canvas"):
                    self.mouse_canvas.delete("all")
                self.action_text.configure(state=self.tk.NORMAL)
                self.action_text.delete("1.0", self.tk.END)
                self.action_text.configure(state=self.tk.DISABLED)
                return
            visual_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
            keys_down = set(visual_state.get("keys_down", ()))
            self.render_keyboard(keys_down)
            mouse_buttons_down = set(visual_state.get("mouse_buttons_down", ()))
            self.render_mouse(mouse_buttons_down)
            cursor = visual_state["cursor"]
            cursor_x = int(cursor["x"])
            cursor_y = int(cursor["y"])
            reference_width = int(cursor.get("reference_width", 1500))
            reference_height = int(cursor.get("reference_height", 1500))
            outside = cursor_x < 0 or cursor_y < 0 or cursor_x > reference_width or cursor_y > reference_height
            self.mouse_warning_text = (
                f"鼠标在录制窗口外：当前为 {cursor_x},{cursor_y} / {reference_width}x{reference_height}。"
                "原始数据会保留 signed 坐标；训练绝对坐标目标会 clamp 到合法范围。"
                if outside
                else ""
            )
            if not outside:
                self.hide_mouse_warning_tooltip()
            self.mouse_label.configure(
                text=f"鼠标位置：{cursor_x}, {cursor_y} / {reference_width} × {reference_height}",
                foreground="#DC2626" if outside else "#64748B",
            )
            events = action_preview_for_step(
                self.review_state.steps,
                self.selected_step,
                action_space=self.training_action_space.get(),
            )
            # Text 平时保持只读，只在重绘期间短暂解锁并一次替换完整预览。
            self.action_text.configure(state=self.tk.NORMAL)
            self.action_text.delete("1.0", self.tk.END)
            if events:
                action_preview = "\n".join(events)
            elif self.selected_step >= len(self.review_state.steps) - 1:
                action_preview = "最后一帧无后续操作"
            else:
                action_preview = "本步仅等待，无键鼠状态变化"
            self.action_text.insert("1.0", action_preview)
            self.action_text.configure(state=self.tk.DISABLED)
            training = resolved_training_validity(self.review_state.session, self.selected_step)
            training_status = "废弃训练" if training["mode"] == TRAINING_MODE_EXCLUDE else "参与训练"
            self.effective_training_label.configure(text=f"{training['label']}：{training_status}")
            text, source = self.effective_intent_for_step(self.selected_step)
            self.effective_intent_label.configure(text=f"{source}：{text or '-'}")

        def _inspector_visual_scale(self, width: int) -> float:
            # 只缩放键鼠几何尺寸，文字字号保持固定；窄检查器也能完整容纳最右侧按键。
            return max(0.82, min(1.35, width / 300.0))

        def render_mouse(self, buttons_down: set[str]) -> None:
            # 鼠标示意图只有五个固定按钮区域，按当前检查器宽度同比缩放几何。
            canvas = self.mouse_canvas
            canvas.delete("all")
            width = max(1, canvas.winfo_width())
            scale = self._inspector_visual_scale(width)
            target_height = int(68 * scale)
            if int(canvas.cget("height")) != target_height:
                canvas.configure(height=target_height)

            body_w = int(116 * scale)
            body_h = int(48 * scale)
            x = max(int(6 * scale), width // 2 - body_w // 2)
            y = int(6 * scale)
            gap = max(2, int(4 * scale))
            radius = max(6, int(7 * scale))
            font_size = 7
            top_h = int(24 * scale)
            lower_y = y + top_h + gap

            def active(button: str) -> bool:
                # 当前按钮是否属于目标 input_state 的保持集合。
                return button in buttons_down

            def part(coords, button: str, label: str, part_radius: int | None = None) -> None:
                # 每个鼠标区域同时绘制状态色、文字和可点击 tag。
                is_active = active(button)
                fill = "#EF4B5A" if is_active else "#F8FAFC"
                outline = "#EF4B5A" if is_active else "#C8D2E2"
                text_fill = "#FFFFFF" if is_active else "#334155"
                x1, y1, x2, y2 = coords
                tag = f"target_mouse_{button}"
                self._draw_round_rect(
                    canvas,
                    x1,
                    y1,
                    x2,
                    y2,
                    part_radius or radius,
                    fill=fill,
                    outline=outline,
                    tags=("mouse", tag),
                )
                canvas.create_text(
                    (x1 + x2) // 2,
                    (y1 + y2) // 2,
                    text=label,
                    fill=text_fill,
                    font=("Segoe UI", font_size),
                    tags=("mouse", tag),
                )
                canvas.tag_bind(tag, "<Button-1>",
                                lambda _event, name=button: self.toggle_target_mouse_button_down(name))

            part((x, y, x + int(44 * scale), y + top_h), "MOUSE_LEFT", "L")
            part((x + int(72 * scale), y, x + body_w, y + top_h), "MOUSE_RIGHT", "R")
            part((x + int(47 * scale), y, x + int(69 * scale), y + top_h), "MOUSE_MIDDLE", "滚轮",
                 max(5, int(6 * scale)))
            part((x, lower_y, x + int(54 * scale), y + body_h), "MOUSE_X1", "侧1")
            part((x + int(62 * scale), lower_y, x + body_w, y + body_h), "MOUSE_X2", "侧2")

        def show_mouse_warning_tooltip(self, _event) -> None:
            # 仅在存在越界说明且当前没有 tooltip 时创建一个无边框提示窗。
            if not self.mouse_warning_text or self.mouse_tooltip is not None:
                return
            tooltip = self.tk.Toplevel(self.root)
            tooltip.wm_overrideredirect(True)
            tooltip.configure(background="#991B1B")
            x = self.mouse_label.winfo_rootx()
            y = self.mouse_label.winfo_rooty() + self.mouse_label.winfo_height() + 6
            tooltip.geometry(f"+{x}+{y}")
            self.tk.Label(
                tooltip,
                text=self.mouse_warning_text,
                background="#991B1B",
                foreground="#FFFFFF",
                justify=self.tk.LEFT,
                wraplength=360,
                padx=10,
                pady=7,
                font=("Microsoft YaHei UI", 9),
            ).pack()
            self.mouse_tooltip = tooltip

        def hide_mouse_warning_tooltip(self, _event=None) -> None:
            # tooltip 不存在时保持幂等。
            if self.mouse_tooltip is None:
                return
            try:
                self.mouse_tooltip.destroy()
            except Exception:
                # 根窗口或 tooltip 已被 Tk 先行销毁时只需清除 Python 引用。
                pass
            self.mouse_tooltip = None

        def render_keyboard(self, keys_down: set[str]) -> None:
            # 键盘示意图按当前目标保持态和可见宽度绘制，稳定状态可直接复用旧 Canvas item。
            canvas = self.keyboard_canvas

            # 按控件真实宽度缩放键帽几何；虚构 280px 宽度会在最小窗口中裁掉右侧按键。
            canvas_width = max(1, canvas.winfo_width())

            # 回放多数帧的键盘保持态不变；宽度和有序按键集合都相同时直接复用现有 Canvas item。
            render_signature = (tuple(sorted(str(key) for key in keys_down)), canvas_width)
            if render_signature == self.keyboard_render_signature:
                return

            # 只有真实视觉输入变化时才清空并重建键帽；签名在全部绘制成功后才提交。
            canvas.delete("all")

            scale = self._inspector_visual_scale(canvas_width)
            key_w = max(13, int(16 * scale))
            key_h = max(12, int(13 * scale))
            gap = max(2, int(3 * scale))
            radius = max(4, int(4 * scale))
            font_size = 6
            x0 = max(4, int(4 * scale))
            y = max(4, int(4 * scale))
            target_height = int(116 * scale)
            if int(canvas.cget("height")) != target_height:
                canvas.configure(height=target_height)

            def key_width(width_units: float) -> int:
                # 逻辑键宽包含跨越多个单位时内部应占据的 gap。
                return int(key_w * width_units + gap * max(0, width_units - 1))

            def draw_key_px(label: str, key: str, x: int, y_pos: int, width: int) -> None:
                # 使用最终像素宽度绘制单个键帽，并为可编辑规范键绑定点击事件。
                active = key in keys_down
                fill = "#EF4B5A" if active else "#F8FAFC"
                outline = "#EF4B5A" if active else "#C8D2E2"
                text_fill = "#FFFFFF" if active else "#1F2937"
                tags = ("key", f"target_key_{key}") if key else ("key",)
                self._draw_round_rect(canvas, x, y_pos, x + width, y_pos + key_h, radius, fill=fill, outline=outline,
                                      tags=tags)
                canvas.create_text(x + width // 2, y_pos + key_h // 2, text=label, fill=text_fill,
                                   font=("Segoe UI", font_size), tags=tags)
                if key:
                    canvas.tag_bind(f"target_key_{key}", "<Button-1>",
                                    lambda _event, name=key: self.toggle_target_key_down(name))

            def draw_key(label: str, key: str, x: int, y_pos: int, width_units: float = 1.0) -> int:
                # 逻辑宽度转换为像素后绘制，并返回下一键的 x 起点。
                width = key_width(width_units)
                draw_key_px(label, key, x, y_pos, width)
                return x + width + gap

            x = x0
            x = draw_key("Esc", "KEY_ESC", x, y, 1.25) + gap
            for i in range(1, 13):
                x = draw_key(f"F{i}", f"KEY_F{i}", x, y)
            y += key_h + gap + int(2 * scale)

            x = x0
            for label, key in [("`", ""), *[(str(i), f"KEY_{i}") for i in range(1, 10)], ("0", "KEY_0"), ("-", ""),
                               ("=", ""), ("Backspace", "KEY_BACKSPACE")]:
                x = draw_key(label, key, x, y, 2.45 if label == "Backspace" else 1.0)
            y += key_h + gap

            x = x0
            x = draw_key("Tab", "KEY_TAB", x, y, 1.5)
            for letter in "QWERTYUIOP":
                x = draw_key(letter, f"KEY_{letter}", x, y)
            x = draw_key("[", "", x, y)
            x = draw_key("]", "", x, y)
            draw_key("\\", "", x, y, 1.35)
            y += key_h + gap

            x = x0
            x = draw_key("Caps", "KEY_CAPSLOCK", x, y, 1.75)
            for letter in "ASDFGHJKL":
                x = draw_key(letter, f"KEY_{letter}", x, y)
            x = draw_key(";", "", x, y)
            x = draw_key("'", "", x, y)
            draw_key("Enter", "KEY_ENTER", x, y, 1.9)
            y += key_h + gap

            x = x0
            x = draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
            for letter in "ZXCVBNM":
                x = draw_key(letter, f"KEY_{letter}", x, y)
            x = draw_key(",", "", x, y)
            x = draw_key(".", "", x, y)
            x = draw_key("/", "", x, y)
            draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
            y += key_h + gap

            x = x0
            x = draw_key("Ctrl", "KEY_CTRL", x, y, 1.35)
            x = draw_key("Alt", "KEY_ALT", x, y, 1.35)
            arrow_block_w = key_w * 3 + gap * 2
            arrow_x = max(x + key_width(3.0) + gap, canvas_width - arrow_block_w - int(5 * scale))
            space_width = max(key_width(3.8), arrow_x - x - gap)
            draw_key_px("Space", "KEY_SPACE", x, y, space_width)
            draw_key("↑", "KEY_UP", arrow_x + key_w + gap, y - key_h - gap)
            draw_key("←", "KEY_LEFT", arrow_x, y)
            draw_key("↓", "KEY_DOWN", arrow_x + key_w + gap, y)
            draw_key("→", "KEY_RIGHT", arrow_x + (key_w + gap) * 2, y)

            # 完整绘制结束后发布签名，异常中断时下一轮仍会重试。
            self.keyboard_render_signature = render_signature

        def update_time_label(self) -> None:
            # 没有时间轴时显示稳定零值，不保留上一 session 的时间。
            if self.review_state is None or not self.review_state.steps:
                self.time_label.configure(text="00:00 / 00:00")
                return
            current = int(self.review_state.steps[self.selected_step]["timestamp_ms"])
            total = int(self.review_state.steps[-1]["timestamp_ms"])
            self.time_label.configure(text=f"{format_ms(current)} / {format_ms(total)}")

        def select_step(
                self,
                index: int,
                *,
                redraw_gallery: bool = True,
                clear_gallery_selection: bool | None = None,
                sync_gallery_view: bool = False,
        ) -> None:
            # 没有有效时间轴时不能更新 selected_step 或触发图片解码。
            if self.review_state is None or not self.review_state.steps:
                return
            if clear_gallery_selection is None:
                clear_gallery_selection = redraw_gallery
            previous_step = self.selected_step
            self.selected_step = max(0, min(int(index), len(self.review_state.steps) - 1))
            if clear_gallery_selection:
                self.gallery_selection.clear()
            if redraw_gallery and sync_gallery_view:
                self._sync_gallery_view_to_selected_step()
            self.render_selected_step(redraw_gallery=redraw_gallery)
            if not redraw_gallery and (previous_step != self.selected_step or sync_gallery_view):
                self._schedule_gallery_render(sync_to_selected=sync_gallery_view)

        def _schedule_gallery_render(self, delay_ms: int = 140, *, sync_to_selected: bool = False) -> None:
            # 连续滚动/选帧只保留一个延迟重绘，并记住是否需要把视口同步到当前帧。
            if sync_to_selected:
                self.gallery_render_sync_to_selected = True
            if self.gallery_render_after_id is not None:
                try:
                    self.root.after_cancel(self.gallery_render_after_id)
                except Exception:
                    pass
            self.gallery_render_after_id = self.root.after(delay_ms, self._run_scheduled_gallery_render)

        def _run_scheduled_gallery_render(self) -> None:
            # 当前 after 已触发，冻结同步标记后执行一次最终状态绘制。
            self.gallery_render_after_id = None
            sync_to_selected = self.gallery_render_sync_to_selected
            self.gallery_render_sync_to_selected = False
            self.render_gallery()
            if sync_to_selected:
                self._sync_gallery_view_to_selected_step()

        def _sync_gallery_view_to_selected_step(self) -> None:
            # 只有当前帧本身属于画廊关键帧时才需要移动横向视口。
            if self.review_state is None or not self.gallery_keyframes:
                return
            keyframe_index = gallery_keyframe_index_for_step(self.gallery_keyframes, self.selected_step)
            if keyframe_index is None:
                return
            canvas = self.gallery_canvas
            viewport_width = max(1, int(canvas.winfo_width()))
            item_w = 118
            gap = 12
            item_x = 10 + keyframe_index * (item_w + gap)
            item_center = item_x + item_w // 2
            content_width = max(viewport_width, 20 + len(self.gallery_keyframes) * (item_w + gap))
            max_left = max(1, content_width - viewport_width)
            target_left = max(0, min(item_center - viewport_width // 2, max_left))
            canvas.xview_moveto(target_left / max_left)

        def previous_frame(self) -> None:
            # 普通上一帧导航不立即重绘整套画廊。
            self.select_step(self.selected_step - 1, redraw_gallery=False, clear_gallery_selection=True)

        def next_frame(self) -> None:
            # 普通下一帧导航与上一帧保持相同轻量路径。
            self.select_step(self.selected_step + 1, redraw_gallery=False, clear_gallery_selection=True)

        def previous_input_down_frame(self) -> None:
            # 使用预计算按下边缘索引向前跳转，找不到时只更新状态栏。
            target = self._find_input_down_frame(direction=-1)
            if target is None:
                self.status.set("前方没有新的键盘或鼠标按下帧")
                return
            self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

        def next_input_down_frame(self) -> None:
            # 使用预计算按下边缘索引向后跳转。
            target = self._find_input_down_frame(direction=1)
            if target is None:
                self.status.set("后方没有新的键盘或鼠标按下帧")
                return
            self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

        def _find_input_down_frame(self, *, direction: int) -> int | None:
            # 空 session 没有可二分查询的边缘位置。
            if self.review_state is None or not self.review_state.steps:
                return None

            # 正向导航选择严格晚于当前帧的首个按下边缘。
            if direction > 0:
                position = bisect_right(self.review_input_down_steps, self.selected_step)
                if position >= len(self.review_input_down_steps):
                    return None
                return int(self.review_input_down_steps[position])

            # 反向导航选择严格早于当前帧的最后一个按下边缘。
            position = bisect_left(self.review_input_down_steps, self.selected_step) - 1
            if position < 0:
                return None
            return int(self.review_input_down_steps[position])

        def start_playback(self) -> None:
            # 已处于播放状态时不创建第二条 after 链。
            if self.playing:
                return
            self.playing = True
            self._render_playback_controls()
            self.render_player()
            self._schedule_playback_tick()

        def pause_playback(self) -> None:
            # 暂停同时取消待触发 tick，并恢复画布两侧导航控件。
            self.playing = False
            self._cancel_playback_tick()
            self._render_playback_controls()
            self.render_player()

        def fast_forward_playback(self) -> None:
            # 快进是在当前下拉倍率上再乘 2，不改写用户选择的基础倍率。
            self.fast_forward_active = not self.fast_forward_active
            self._render_playback_controls()
            if self.fast_forward_active:
                self._show_speed_overlay()
            else:
                self.speed_overlay_text = ""
                self.render_player()

        def on_speed_selected(self) -> None:
            # 用户显式选择基础倍率时退出临时快进状态。
            self.fast_forward_active = False
            self._render_playback_controls()

        def toggle_play(self) -> None:
            # 播放按钮在同一入口切换状态、图标和唯一 tick 链。
            self.playing = not self.playing
            self._render_playback_controls()
            self.render_player()
            if self.playing:
                self._schedule_playback_tick()
            else:
                self._cancel_playback_tick()

        def _cancel_playback_tick(self) -> None:
            # 取消已登记 after，避免 pause 后立即 play 形成两条并行播放链。
            if self.playback_after_id is None:
                return

            try:
                self.root.after_cancel(self.playback_after_id)
            except Exception:
                pass

            self.playback_after_id = None

        def _schedule_playback_tick(self) -> None:
            # 任意时刻只保留一个播放回调。
            self._cancel_playback_tick()

            if not self.playing or self.review_state is None or not self.review_state.steps:
                return

            if self.selected_step >= len(self.review_state.steps) - 1:
                self.playing = False
                self._render_playback_controls()
                self.render_player()
                return

            # 下一条 step.dt_ms 描述 current -> next 的真实录制间隔。
            next_step = self.review_state.steps[self.selected_step + 1]
            delay_ms = max(20, int(int(next_step.get("dt_ms", 130)) / self._speed_factor()))
            self.playback_after_id = self.root.after(delay_ms, self._play_tick)

        def _play_tick(self) -> None:
            # 当前 after 已触发，清空 ID 后再决定是否登记下一次。
            self.playback_after_id = None

            if not self.playing or self.review_state is None:
                return
            if self.selected_step >= len(self.review_state.steps) - 1:
                self.playing = False
                self._render_playback_controls()
                self.render_player()
                return

            # 只推进一帧；下一次延迟由推进后新的 current -> next transition 计算。
            self.select_step(self.selected_step + 1, redraw_gallery=False, clear_gallery_selection=True)
            self._schedule_playback_tick()

        def _speed_factor(self) -> float:
            # 下拉文本去掉 x 后解析为基础倍率，非法值回退实时 1x。
            value = self.speed.get().removesuffix("x")
            try:
                base = max(0.1, float(value))
            except ValueError:
                base = 1.0
            return base * (2.0 if self.fast_forward_active else 1.0)

        def _format_speed_label(self, value: float) -> str:
            # 整数倍率不显示无意义小数，非整数保留一位。
            if abs(value - round(value)) < 1e-6:
                return f"{int(round(value))}x"
            return f"{value:.1f}x"

        def _draw_task_progress_track(
                self,
                canvas,
                left: int,
                right: int,
                y: int,
                *,
                width: int = 8,
                draw_boundaries: bool = False,
        ) -> None:
            # 先画完整中性底轨，再叠加任务颜色、训练排除纹理和可选边界控制。
            canvas.create_line(left, y, right, y, fill="#D5DCE8", width=width, capstyle=self.tk.ROUND)
            if self.review_state is None or not self.review_state.steps:
                return
            step_count = len(self.review_state.steps)
            if step_count <= 0:
                return
            track_width = max(1, right - left)
            task_ranges = self._task_ranges()
            for task in task_ranges:
                start = max(0, min(step_count, int(task["start_step"])))
                end = max(start, min(step_count, int(task["end_step"])))
                if end <= start:
                    continue
                x1 = left + int(round(track_width * start / step_count))
                x2 = left + int(round(track_width * end / step_count))
                if end == step_count:
                    x2 = right
                if x2 <= x1:
                    x2 = min(right, x1 + 1)
                color = str(task.get("color") or "#CBD5E1")
                canvas.create_line(x1, y, x2, y, fill=color, width=width, capstyle=self.tk.ROUND)
            self._draw_training_exclusion_progress_overlay(canvas, left, right, y, width=width + 2)
            if draw_boundaries:
                self._draw_task_boundary_controls(canvas, task_ranges, left, right, y, step_count=step_count)

        def _draw_training_exclusion_progress_overlay(self, canvas, left: int, right: int, y: int, *,
                                                      width: int) -> None:
            # 没有时间轴时不存在可映射到进度条的排除区间。
            if self.review_state is None or not self.review_state.steps:
                return
            step_count = len(self.review_state.steps)
            track_width = max(1, right - left)
            half = max(4, width // 2)
            # 排除区间在 session metadata 变化时预计算，滚动和播放重绘不再重复解析全部 segment。
            for start, end in self.review_training_exclusion_ranges:
                x1 = left + int(round(track_width * start / step_count))
                x2 = right if end >= step_count else left + int(round(track_width * end / step_count))
                if x2 <= x1:
                    x2 = min(right, x1 + 1)
                canvas.create_line(x1, y, x2, y, fill="#D8DEE8", width=width, capstyle=self.tk.BUTT)
                stripe_step = 9
                stripe_len = 7
                sx = x1 - stripe_len
                while sx <= x2:
                    ax = max(x1, sx)
                    bx = min(x2, sx + stripe_len)
                    if bx > ax:
                        canvas.create_line(ax, y + half, bx, y - half, fill="#111827", width=1)
                    sx += stripe_step

        def _draw_task_boundary_controls(
                self,
                canvas,
                task_ranges: Sequence[Mapping[str, Any]],
                left: int,
                right: int,
                y: int,
                *,
                step_count: int,
        ) -> None:
            # 少于两个 step 时没有合法的内部任务边界。
            if step_count <= 1:
                return
            track_width = max(1, right - left)
            for task in task_ranges[1:]:
                step_index = max(1, min(step_count - 1, int(task["start_step"])))
                x = left + int(round(track_width * step_index / step_count))
                canvas.create_line(x, y - 15, x, y + 15, fill="#334155", width=2)
                canvas.create_line(x - 5, y - 15, x + 5, y - 15, fill="#334155", width=2)
                self.progress_boundary_hitboxes.append((x - 8, y - 20, x + 8, y + 20, step_index))

        def _task_ranges(self) -> list[dict[str, Any]]:
            # 没有 session 时返回独立空列表，调用方可直接编辑。
            if self.review_state is None:
                return []

            # 编辑边界的调用方会修改返回对象，因此只复制任务数量级的小 dict，不暴露缓存本身。
            return [dict(task) for task in self.review_task_ranges]

        def _task_for_step(self, step_index: int) -> dict[str, Any]:
            # 高频画廊卡片查询直接遍历预计算 tuple，避免每张卡片重新排序和补齐任务范围。
            for task in self.review_task_ranges:
                if int(task["start_step"]) <= step_index < int(task["end_step"]):
                    return task
            return {"color": "#CBD5E1", "user_instruction": ""}

        def refresh_review_range_cache(self) -> None:
            """在审核 session 元数据变化后重建任务和训练排除派生区间。"""

            if self.review_state is None:
                # 卸载 session 时清空旧缓存，避免下一次载入前误用上一目录颜色或排除范围。
                self.review_task_ranges = ()
                self.review_training_exclusion_ranges = ()
                return

            # step_count 已经来自内存中的严格时间轴，不需要为了派生范围再次扫描 steps.jsonl。
            step_count = len(self.review_state.steps)

            # 任务区间会补齐空白范围并统一颜色/ID，供进度条、画廊和任务文本编辑共享。
            self.review_task_ranges = tuple(
                normalize_task_ranges(self.review_state.session, step_count)
            )

            # 训练排除区间按所有 segment/单帧覆盖边界一次归并，后续绘制复杂度只与排除段数相关。
            self.review_training_exclusion_ranges = tuple(
                training_exclusion_ranges(self.review_state.session, step_count)
            )

        def review_step_is_excluded(self, step_index: int) -> bool:
            """使用已归并区间以 O(log N) 判断单帧是否排除训练。"""

            # query=(step+1,) 会落在最后一个 start<=step 的区间之后，前一个元素就是唯一候选区间。
            index = int(step_index)
            candidate_position = bisect_left(
                self.review_training_exclusion_ranges,
                (index + 1,),
            ) - 1
            if candidate_position < 0:
                return False

            # 归并区间互不相交，只需检查候选的右开边界。
            start, end = self.review_training_exclusion_ranges[candidate_position]
            return int(start) <= index < int(end)

        def _commit_task_ranges(self, ranges: Sequence[Mapping[str, Any]], *, status: str) -> None:
            # 所有任务边界和文本编辑最终都经过这个原子 metadata 提交入口。
            if self.review_state is None:
                return

            # 保存前记录左右边界；仅修改任务文字时无需重启整套画廊缓存构建。
            previous_boundaries = tuple(
                (int(task["start_step"]), int(task["end_step"]))
                for task in self.review_task_ranges
            )

            # 崩溃恢复留下的 active task 仍属于可续录状态，标注页不能把它写成带固定 end_step 的矛盾区间。
            if any(
                    isinstance(segment, Mapping) and str(segment.get("status", "")) == "active"
                    for segment in self.review_state.session.get("task_segments", ())
            ):
                self.messagebox.showerror(
                    "任务尚未封口",
                    "当前录制包含未结束任务。请先使用相同任务继续录制并正常保存，再修改任务边界。",
                )
                return

            try:
                # write_task_ranges 基于磁盘最新 session 合并 task 字段并原子提交。
                write_task_ranges(self.review_state.session_dir, ranges)

                # 保存成功后只重读 session.json，同步 updated_at；长时间轴和图片缓存继续复用。
                self._reload_review_session_metadata()
            except Exception as exc:
                self.messagebox.showerror("任务区间保存失败", str(exc))
                return

            # task start/end 会改变强制关键帧集合；纯文本修改只需重绘现有卡片。
            current_boundaries = tuple(
                (int(task["start_step"]), int(task["end_step"]))
                for task in self.review_task_ranges
            )
            if current_boundaries != previous_boundaries:
                self.rebuild_gallery(preserve_selection=True)
            else:
                self.render_gallery()

            self.render_progress()
            self.update_current_task_field()
            self.status.set(status)

        def insert_task_boundary(self) -> None:
            # 当前帧必须位于某个任务内部且不能是时间轴首尾。
            if self.review_state is None or not self.review_state.steps:
                return
            boundary = self.selected_step
            if boundary <= 0 or boundary >= len(self.review_state.steps):
                self.status.set("边界必须位于首尾之间")
                return
            ranges = self._task_ranges()
            output: list[dict[str, Any]] = []
            changed = False
            for task_index, task in enumerate(ranges):
                start = int(task["start_step"])
                end = int(task["end_step"])
                if start < boundary < end:
                    left = {**task, "end_step": boundary}
                    avoid_colors = {str(task.get("color") or "")}
                    if task_index + 1 < len(ranges):
                        avoid_colors.add(str(ranges[task_index + 1].get("color") or ""))
                    right = {
                        **task,
                        "task_id": "",
                        "start_step": boundary,
                        "user_instruction": "",
                        "notes": "",
                        "color": choose_task_color(avoid=avoid_colors, preferred_index=len(output) + 1),
                    }
                    output.extend([left, right])
                    changed = True
                else:
                    output.append(task)
            if not changed:
                self.status.set("当前帧已经是任务边界")
                return
            self._commit_task_ranges(output, status=f"任务边界已插入：帧 {boundary}")

        def delete_task_boundary(self) -> None:
            # 删除边界会合并其左右两个任务段，并处理文本冲突。
            if self.review_state is None:
                return
            boundary = self.selected_step
            ranges = self._task_ranges()
            index = next((i for i, task in enumerate(ranges) if i > 0 and int(task["start_step"]) == boundary), None)
            if index is None:
                self.status.set("当前帧不是任务边界")
                return
            left = ranges[index - 1]
            right = ranges[index]
            merged_text = self._merge_task_text(left.get("user_instruction", ""), right.get("user_instruction", ""))
            if merged_text is None:
                return
            merged = {
                **left,
                "end_step": right["end_step"],
                "user_instruction": merged_text,
                "notes": _join_notes(left.get("notes", ""), right.get("notes", "")),
            }
            output = ranges[: index - 1] + [merged] + ranges[index + 1:]
            self._commit_task_ranges(output, status=f"任务边界已删除：帧 {boundary}")

        def _merge_task_text(self, left: str, right: str) -> str | None:
            # 相同或单侧空文本可直接合并，不弹出冲突对话框。
            left = str(left).strip()
            right = str(right).strip()
            if not left or left == right:
                return right or left
            if not right:
                return left
            answer = self.messagebox.askyesnocancel("任务说明冲突",
                                                    "两个任务都有不同说明。\n是=保留左侧，否=保留右侧，取消=手动输入")
            if answer is True:
                return left
            if answer is False:
                return right
            custom = self.simpledialog.askstring("合并任务说明", "请输入合并后的任务说明",
                                                 initialvalue=f"{left}；{right}")
            return None if custom is None else custom.strip()

        def update_current_task_field(self) -> None:
            # 选帧后把所属任务文本同步到编辑框。
            task = self._task_for_step(self.selected_step)
            self.current_task_text.set(str(task.get("user_instruction", "")))

        def save_current_task_text(self) -> None:
            # 只更新覆盖当前 selected_step 的任务段，其它边界保持不变。
            if self.review_state is None:
                return
            ranges = self._task_ranges()
            for task in ranges:
                if int(task["start_step"]) <= self.selected_step < int(task["end_step"]):
                    task["user_instruction"] = self.current_task_text.get().strip()
                    break
            self._commit_task_ranges(ranges, status="当前任务说明已保存")

        def apply_gallery_intent(self) -> None:
            # 批量意图只作用于画廊中明确选择的关键帧。
            if self.review_state is None:
                return

            text = self.gallery_intent_text.get().strip()
            if not text:
                self.messagebox.showerror("标注失败", "意图不能为空")
                return

            selected_steps = self._gallery_selected_steps()
            if not selected_steps:
                self.status.set("尚未选择画廊帧")
                return

            # ------------------------------- 批量提交意图标注 -------------------------------
            # 一次性更新内存 mapping 并原子写一份 session.json，避免每帧重复读取和写盘。
            raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            for step_index in selected_steps:
                overrides[str(int(step_index))] = {"mode": "text", "text": text}
            self.review_state.session["frame_intent_overrides"] = overrides
            if self._write_review_session_and_refresh(redraw_gallery=True, rebuild_keyframes=True):
                self.status.set(f"已为 {len(selected_steps)} 个画廊帧设置意图")

        def clear_gallery_intent(self) -> None:
            # 清除批量意图时保留其它未选帧覆盖。
            if self.review_state is None:
                return

            selected_steps = self._gallery_selected_steps()
            if not selected_steps:
                self.status.set("尚未选择画廊帧")
                return

            # 删除同样合并成一个 metadata 事务，长录制不会因选择帧数线性增加文件 I/O。
            raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            for step_index in selected_steps:
                overrides.pop(str(int(step_index)), None)
            self.review_state.session["frame_intent_overrides"] = overrides
            if self._write_review_session_and_refresh(redraw_gallery=True, rebuild_keyframes=True):
                self.status.set(f"已清除 {len(selected_steps)} 个画廊帧的意图覆盖")

        def apply_gallery_training_exclude(self) -> None:
            # 画廊排除按钮映射到统一训练模式提交入口。
            self._apply_gallery_training_mode(TRAINING_MODE_EXCLUDE)

        def apply_gallery_training_include(self) -> None:
            # 画廊纳入按钮与排除按钮共享范围规范化逻辑。
            self._apply_gallery_training_mode(TRAINING_MODE_INCLUDE)

        def _apply_gallery_training_mode(self, mode: str) -> None:
            # 没有审核状态或选择区间时不修改 session metadata。
            if self.review_state is None:
                return
            ranges = self._gallery_selected_ranges()
            if not ranges:
                self.status.set("尚未选择画廊帧")
                return

            normalized = normalize_training_mode(mode)

            # ------------------------------- 批量提交训练有效区间 -------------------------------
            # step_count 已在 review_state 中确定；不能为每个选择范围重新扫描 steps.jsonl。
            step_count = len(self.review_state.steps)
            for start_step, end_step in ranges:
                apply_training_segment(
                    self.review_state.session,
                    {
                        "start_step": start_step,
                        "end_step": end_step,
                        "mode": normalized,
                        "reason": "manual_gallery_range",
                    },
                    step_count=step_count,
                )

            if self._write_review_session_and_refresh(redraw_gallery=True):
                mode_label = "参与训练" if normalized == TRAINING_MODE_INCLUDE else "排除训练"
                self.status.set(f"已将 {len(ranges)} 个画廊区间设置为{mode_label}")

        def clear_gallery_training_validity(self) -> None:
            # 清除选择区间内的人工训练覆盖，恢复任务/session 默认口径。
            if self.review_state is None:
                return
            ranges = self._gallery_selected_ranges()
            if not ranges:
                self.status.set("尚未选择画廊帧")
                return

            # 清除区间在内存中一次完成，再写一份 session.json。
            remove_training_ranges_from_session(self.review_state.session, ranges)
            if self._write_review_session_and_refresh(redraw_gallery=True):
                self.status.set(f"已清除 {len(ranges)} 个画廊区间的训练覆盖")

        def _gallery_selected_ranges(self) -> list[tuple[int, int]]:
            # 把连续画廊卡片选择合并为最少数量的真实 step 左闭右开区间。
            if self.review_state is None or not self.gallery_selection:
                return []
            selected = sorted(self.gallery_selection)
            ranges: list[tuple[int, int]] = []
            start = selected[0]
            previous = selected[0]
            for index in selected[1:]:
                if index == previous + 1:
                    previous = index
                    continue
                ranges.append(self._gallery_index_range_to_step_range(start, previous))
                start = previous = index
            ranges.append(self._gallery_index_range_to_step_range(start, previous))
            return ranges

        def _gallery_selected_steps(self) -> list[int]:
            # 意图标注使用离散关键帧 step，不扩展到相邻关键帧之间的区间。
            if self.review_state is None or not self.gallery_selection:
                return []
            return [int(self.gallery_keyframes[index]) for index in sorted(self.gallery_selection)]

        def _gallery_index_range_to_step_range(self, start_index: int, end_index: int) -> tuple[int, int]:
            # 一个画廊卡片代表从自身关键帧到下一关键帧之前的真实时间轴范围。
            start_step = self.gallery_keyframes[start_index]
            if end_index + 1 < len(self.gallery_keyframes):
                end_step = self.gallery_keyframes[end_index + 1]
            elif self.review_state is not None:
                end_step = len(self.review_state.steps)
            else:
                end_step = start_step + 1
            return start_step, max(start_step + 1, end_step)

        def effective_intent_for_step(self, step_index: int) -> tuple[str, str]:
            # 返回有效意图文本及其来源标签，显式置空与未标注保持可区分。
            if self.review_state is None:
                return "", "未载入"
            overrides = self.review_state.session.get("frame_intent_overrides", {})
            override = overrides.get(str(step_index)) if isinstance(overrides, Mapping) else None
            if isinstance(override, Mapping):
                if override.get("mode") == "empty":
                    return "", "显式置空"
                if override.get("mode") == "text":
                    return str(override.get("text", "")), "单帧覆盖"
            return "", "未标注"

        def save_frame_intent_override(self) -> None:
            # 单帧文字覆盖通过模态对话框编辑；取消不会产生 metadata 写入。
            if self.review_state is None:
                return
            current_text, _source = self.effective_intent_for_step(self.selected_step)
            text = IntentTextDialog(self, title="文字覆盖", initial_text=current_text).show()
            if text is None:
                return
            text = text.strip()
            if not text:
                self.messagebox.showerror("保存失败", "文字覆盖不能为空；如需空意图请使用显式置空")
                return
            if self._set_frame_intent_override_fast({"mode": "text", "text": text}):
                self.status.set(f"当前帧意图已保存：{self.selected_step}")

        def set_frame_intent_empty(self) -> None:
            # 显式空意图写入 mode=empty，与完全没有 override 的 None 语义不同。
            if self.review_state is None:
                return
            if self._set_frame_intent_override_fast({"mode": "empty"}):
                self.status.set(f"当前帧意图已显式置空：{self.selected_step}")

        def clear_frame_intent_override(self) -> None:
            # 移除单帧覆盖后恢复未标注状态。
            if self.review_state is None:
                return
            if self._clear_frame_intent_override_fast():
                self.status.set(f"当前帧意图覆盖已移除：{self.selected_step}")

        def set_current_frame_training_override(self, mode: str) -> None:
            # 单帧训练覆盖优先于范围 segment，模式在写入前统一规范化。
            if self.review_state is None:
                return
            normalized = normalize_training_mode(mode)
            saved = self._set_frame_training_override_fast(
                {"mode": normalized, "reason": "manual_frame_override", "notes": ""}
            )
            if saved:
                mode_label = "参与训练" if normalized == TRAINING_MODE_INCLUDE else "排除训练"
                self.status.set(f"当前帧训练状态已保存：帧 {self.selected_step}，{mode_label}")

        def clear_current_frame_training_override(self) -> None:
            # 删除当前帧覆盖后重新使用范围 segment 或默认 include。
            if self.review_state is None:
                return
            if self._clear_frame_training_override_fast():
                self.status.set(f"当前帧训练覆盖已移除：{self.selected_step}")

        def _set_frame_intent_override_fast(self, override: Mapping[str, Any]) -> bool:
            # 在内存副本上替换当前 step 后一次原子提交，并重建语义关键帧画廊。
            if self.review_state is None:
                return False
            raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            overrides[str(int(self.selected_step))] = dict(override)
            self.review_state.session["frame_intent_overrides"] = overrides
            return self._write_review_session_and_refresh(redraw_gallery=False, rebuild_keyframes=True)

        def _clear_frame_intent_override_fast(self) -> bool:
            # 只删除当前 step 的意图键，其它帧覆盖保持原样。
            if self.review_state is None:
                return False
            raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            overrides.pop(str(int(self.selected_step)), None)
            self.review_state.session["frame_intent_overrides"] = overrides
            return self._write_review_session_and_refresh(redraw_gallery=False, rebuild_keyframes=True)

        def _set_frame_training_override_fast(self, override: Mapping[str, Any]) -> bool:
            # 写入固定 mode/reason/notes 结构，避免任意 Mapping 字段进入 session schema。
            if self.review_state is None:
                return False
            mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))
            raw_overrides = self.review_state.session.get("frame_training_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            overrides[str(int(self.selected_step))] = {
                "mode": mode,
                "reason": str(override.get("reason", "")),
                "notes": str(override.get("notes", "")),
            }
            self.review_state.session["frame_training_overrides"] = overrides
            return self._write_review_session_and_refresh(redraw_gallery=True)

        def _clear_frame_training_override_fast(self) -> bool:
            # 删除当前单帧训练覆盖后重绘排除纹理和检查器状态。
            if self.review_state is None:
                return False
            raw_overrides = self.review_state.session.get("frame_training_overrides", {})
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            overrides.pop(str(int(self.selected_step)), None)
            self.review_state.session["frame_training_overrides"] = overrides
            return self._write_review_session_and_refresh(redraw_gallery=True)

        def _reload_review_session_metadata(self) -> None:
            # 只重读小型 session.json，并原地更新 dict；steps/stats/图片缓存继续复用。
            if self.review_state is None:
                return
            persisted_session = load_recording_session(self.review_state.session_dir)
            self.review_state.session.clear()
            self.review_state.session.update(persisted_session)

            # task/training 派生区间与新 metadata 同步更新，后续画廊重绘不再重复全量解析。
            self.refresh_review_range_cache()

        def _write_review_session_and_refresh(
                self,
                *,
                redraw_gallery: bool,
                rebuild_keyframes: bool = False,
        ) -> bool:
            # 没有载入 session 时不存在可提交的 metadata 对象。
            if self.review_state is None:
                return False
            try:
                write_recording_session_metadata(self.review_state.session_dir, self.review_state.session)
            except Exception as exc:
                # 当前内存对象已先行修改；写盘失败时从已提交文件回滚，不能继续展示未保存状态。
                try:
                    self._reload_review_session_metadata()
                except Exception:
                    pass
                self.messagebox.showerror("保存失败", str(exc))
                return False

            # write_recording_session_metadata 已更新调用方 updated_at；成功后刷新依赖 metadata 的两个区间缓存。
            self.refresh_review_range_cache()

            if rebuild_keyframes:
                # task/intention 语义可能新增或移除强制关键帧；保留仍然存在的画廊选择。
                self.rebuild_gallery(preserve_selection=True)

                # rebuild_gallery 已经绘制画廊，当前帧刷新时避免重复创建同一批 Canvas 对象。
                self.render_selected_step(redraw_gallery=False)
            else:
                # 训练有效性等不改变关键帧集合，只需按调用方要求重绘现有列表。
                self.render_selected_step(redraw_gallery=redraw_gallery)
            return True

        def on_close(self) -> None:
            # close 幂等；第一次进入后暂停主线程回调泵，后台线程只可把完成状态留在安全队列中。
            if self._closing:
                return
            self._closing = True

            # ------------------------------- 取消 Tk 定时任务 -------------------------------
            self.playing = False
            self._cancel_playback_tick()

            for attr_name in (
                    "ui_callback_after_id",
                    "recording_process_poll_after_id",
                    "player_resize_after_id",
                    "player_preload_after_id",
                    "gallery_render_after_id",
                    "gallery_cache_poll_after_id",
                    "gallery_cache_restart_after_id",
                    "speed_overlay_after_id",
                    "training_page_render_after_id",
                    "review_load_restart_after_id",
            ):
                after_id = getattr(self, attr_name, None)
                if after_id is None:
                    continue
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass
                setattr(self, attr_name, None)

            self._stop_training_metrics_poll()

            # 通知画廊 worker 停止解码并禁止发布旧 session 缓存。
            if self.gallery_cache_cancel_event is not None:
                self.gallery_cache_cancel_event.set()

            # 中止可能仍在逐行解析旧审核目录的 worker；线程会在当前 JSONL 行结束后退出。
            if self.review_load_cancel_event is not None:
                self.review_load_cancel_event.set()

            # ------------------------------- 保存尚未提交的交互编辑 -------------------------------
            # 当前流式事务必须完整结束；原文件虽由原子 replace 保护，但提前退出会丢失用户最后一次编辑。
            if self.steps_write_thread is not None and self.steps_write_thread.is_alive():
                self.status.set("正在保存最后的录制标注…")
                self.root.update_idletasks()

                # 后台事务通常只流式重写一个 JSONL；设置上限可避免磁盘或网络目录失效时永久阻塞界面关闭。
                self.steps_write_thread.join(timeout=STEP_WRITE_CLOSE_TIMEOUT_SECONDS)

                if self.steps_write_thread.is_alive():
                    # 正在执行的原子替换不能由 Python 安全中断；保留窗口和 worker，完成后用户可以再次关闭。
                    self._closing = False
                    self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

                    # 关闭已取消时恢复被暂停的轻量后台工作；播放器仍保持暂停，避免状态继续跳动。
                    if self.training_process is not None:
                        self._start_training_metrics_poll()
                    self._resume_session_load_after_cancelled_close()
                    if self.review_state is not None and self.current_page == "review":
                        self._start_gallery_cache_build()

                    self.status.set("关闭已取消：仍在保存录制标注")
                    self.messagebox.showwarning(
                        "录制标注仍在保存",
                        "磁盘写入尚未在 10 秒内结束。窗口将继续保留，写入完成后请再次关闭。",
                    )
                    return

            with self.steps_write_lock:
                pending_step_replacements_list = []
                for session_dir, replacements in self.pending_step_replacements.items():
                    # 每个恢复批次沿用原编辑版本；仅防御性缺失时才读取磁盘当前版本。
                    expected_file_version = self.pending_step_expected_versions.get(session_dir)
                    if expected_file_version is None:
                        expected_file_version = self.review_steps_file_versions.get(session_dir)
                    if expected_file_version is None:
                        expected_file_version = recording_steps_file_version(session_dir)
                    pending_step_replacements_list.append(
                        (session_dir, replacements, expected_file_version)
                    )

                # 冻结待处理列表后再清空共享队列，关闭路径后续不再持有 steps_write_lock。
                pending_step_replacements = tuple(pending_step_replacements_list)
                self.pending_step_replacements.clear()
                self.pending_step_status.clear()
                self.pending_step_expected_versions.clear()

            # recovery_failures 只记录“JSONL 和 sidecar 都写失败”的会话；这种情况禁止继续销毁窗口。
            recovery_failures: list[tuple[Path, dict[int, dict[str, Any]], tuple[int, int], str]] = []
            for session_dir, replacements, expected_file_version in pending_step_replacements:
                try:
                    patch_recording_steps(
                        session_dir,
                        replacements,
                        expected_file_version=expected_file_version,
                    )
                except Exception as patch_error:
                    try:
                        # 原时间轴保持完整时，把未提交编辑原子保存为下次载入可恢复的 sidecar。
                        save_pending_step_edits_recovery(
                            session_dir,
                            replacements,
                            expected_file_version=expected_file_version,
                        )
                    except Exception as recovery_error:
                        recovery_failures.append(
                            (
                                session_dir,
                                dict(replacements),
                                expected_file_version,
                                f"JSONL 写入失败：{patch_error}；恢复文件写入失败：{recovery_error}",
                            )
                        )

            if recovery_failures:
                # ------------------------------- 取消关闭并恢复待写状态 -------------------------------
                with self.steps_write_lock:
                    for session_dir, replacements, expected_file_version, _message in recovery_failures:
                        pending_for_session = self.pending_step_replacements.setdefault(session_dir, {})
                        pending_for_session.update(replacements)
                        self.pending_step_status[session_dir] = "录制标注尚未保存"
                        self.pending_step_expected_versions[session_dir] = expected_file_version

                # 重新开放后台回调泵；播放保持暂停，避免错误对话框关闭后状态继续跳动。
                self._closing = False
                self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

                # 训练仍在运行时恢复指标轮询；画廊缓存可从当前 session 重新开始构建。
                if self.training_process is not None:
                    self._start_training_metrics_poll()
                self._resume_session_load_after_cancelled_close()
                if self.review_state is not None and self.current_page == "review":
                    self._start_gallery_cache_build()

                details = "\n".join(
                    f"{session_dir}：{message}"
                    for session_dir, _replacements, _expected_file_version, message in recovery_failures
                )
                self.status.set("关闭已取消：录制标注无法安全保存")
                self.messagebox.showerror(
                    "无法安全关闭",
                    "录制标注既无法写入时间轴，也无法创建恢复文件。窗口已保留，请检查磁盘空间和目录权限。\n\n"
                    f"{details}",
                )
                return

            # ------------------------------- 优雅停止录制进程 -------------------------------
            process_shutdown_failures: list[str] = []

            if self.recording_process is not None:
                # 先让 record_session flush 异步 PNG/JSONL 队列并正常结束 active task。
                try:
                    if self.active_control_file is not None:
                        write_recorder_control_command(
                            self.active_control_file,
                            "finish",
                            control_generation=self.active_control_generation,
                        )

                    self.recording_process.wait(timeout=RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    # 15 秒内仍未结束通常意味着 I/O 或子进程卡死，此时才强制终止完整进程树。
                    try:
                        terminate_process_tree(self.recording_process)
                    except Exception as exc:
                        process_shutdown_failures.append(f"录制进程无法终止：{exc}")
                except Exception as graceful_error:
                    try:
                        terminate_process_tree(self.recording_process)
                    except Exception as terminate_error:
                        process_shutdown_failures.append(
                            f"录制进程结束失败：{graceful_error}；强制终止失败：{terminate_error}"
                        )

                # terminate_process_tree 即使没有抛错也必须以 poll 结果为最终依据。
                if self.recording_process.poll() is None and not any(
                        message.startswith("录制进程") for message in process_shutdown_failures
                ):
                    process_shutdown_failures.append("录制进程在终止请求后仍然运行")

            # 训练没有轻量控制协议，关闭客户端时直接终止训练进程树。
            if self.training_process is not None:
                try:
                    # 若停止按钮线程仍在运行，此处会等待同一把锁；锁释放后 terminate_process_tree 会先检查 poll。
                    with self.training_termination_lock:
                        terminate_process_tree(self.training_process)
                except Exception as exc:
                    process_shutdown_failures.append(f"训练进程无法终止：{exc}")

                # GPU 训练进程仍存活时绝不能销毁客户端并把资源泄漏到后台。
                if self.training_process.poll() is None and not any(
                        message.startswith("训练进程") for message in process_shutdown_failures
                ):
                    process_shutdown_failures.append("训练进程在终止请求后仍然运行")

            if process_shutdown_failures:
                # ------------------------------- 子进程仍存活时取消关闭 -------------------------------
                self._closing = False
                self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

                # 恢复仍有意义的轮询任务；播放器保持暂停，避免错误对话框关闭后自动推进。
                if (
                        self.recording_process is not None
                        and self.recording_process.poll() is None
                        and self.recording_worker_thread is None
                ):
                    self._start_recording_process_poll()
                if self.training_process is not None and self.training_process.poll() is None:
                    self._start_training_metrics_poll()
                self._resume_session_load_after_cancelled_close()
                if self.review_state is not None and self.current_page == "review":
                    self._start_gallery_cache_build()

                details = "\n".join(process_shutdown_failures)
                self.status.set("关闭已取消：后台进程仍在运行")
                self.messagebox.showerror(
                    "无法安全关闭",
                    "仍有录制或训练进程未能结束。窗口已保留，避免进程在后台继续占用输入设备、磁盘或 GPU。\n\n"
                    f"{details}",
                )
                return

            # 子进程结束后 waiter/output reader 应很快退出；短暂 join 避免其持有文件句柄。
            # gallery_cache_threads 包含快速重建后仍在退出途中的历代 worker，不能只 join 最新引用。
            background_threads = (
                self.recording_worker_thread,
                self.training_worker_thread,
                self.training_stop_thread,
                self.steps_write_thread,
                *self.review_load_threads,
                *self.gallery_cache_threads,
                *self.training_summary_threads,
            )
            seen_thread_ids: set[int] = set()
            for thread in background_threads:
                if thread is None or id(thread) in seen_thread_ids:
                    continue
                seen_thread_ids.add(id(thread))
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.5)

            self.close_control_window()
            self.root.destroy()

    # ------------------------------- 创建窗口并进入事件循环 -------------------------------
    # 上述代码至此只完成类型和回调声明；创建控制器后，mainloop 才开始分发鼠标、键盘和定时事件。
    root = tk.Tk()
    GuiRecorderDesktopApp(root)
    root.mainloop()


def _stats(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # ------------------------------- 常量额外内存聚合时间轴统计 -------------------------------
    # 不再构造与 step_count 等长的 dt list；桌面审核状态已经常驻一份 steps。
    dt_count = 0
    dt_sum_ms = 0
    dt_min_ms: int | None = None
    dt_max_ms: int | None = None

    # 首帧 dt_ms=0 只是 session 时间轴原点；统计从第二帧对应的首个 transition 开始。
    for step in steps[1:]:
        dt_ms = int(step["dt_ms"])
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


def _append_human_input_diff(previous: Sequence[str], current: Sequence[str], kind: str, output: list[str]) -> None:
    # before/after 用集合执行状态差分；遍历仍沿用原序列，使界面事件顺序稳定。
    before = set(previous)
    after = set(current)

    # current 中新增的元素是本 transition 的按下边缘。
    for item in current:
        if item not in before:
            output.append(_human_input_event(kind, item, "按下"))

    # previous 中消失的元素是本 transition 的释放边缘。
    for item in previous:
        if item not in after:
            output.append(_human_input_event(kind, item, "松开"))

    # 两端都存在的元素仍处于保持态，审核面板需要显式展示。
    for item in current:
        if item in before:
            output.append(_human_input_event(kind, item, "保持"))


def _human_input_event(kind: str, item: str, action: str) -> str:
    # mouse 使用“鼠标左键按下”格式，其它调用固定按键盘格式显示。
    if kind == "mouse":
        return f"鼠标{_human_mouse_button(item)}{action}"
    return f"键盘 {_human_key_name(item)} {action}"


def _human_key_name(item: str) -> str:
    # 持久化协议使用 KEY_*；人工界面省略统一前缀。
    if item.startswith("KEY_"):
        item = item[4:]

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

    # 未列出的 canonical key 已经是可读文本，直接返回。
    return names.get(item, item)


def _human_mouse_button(item: str) -> str:
    # 五个录制协议按钮映射到审核界面的简短中文名称。
    names = {
        "MOUSE_LEFT": "左键",
        "MOUSE_RIGHT": "右键",
        "MOUSE_MIDDLE": "中键",
        "MOUSE_X1": "侧键1",
        "MOUSE_X2": "侧键2",
    }

    # 未来新增按钮至少去掉 MOUSE_ 前缀，避免界面展示内部协议全名。
    return names.get(item, item.removeprefix("MOUSE_"))


def normalize_task_ranges(session: Mapping[str, Any], step_count: int) -> list[dict[str, Any]]:
    # 空时间轴没有可编辑任务区间。
    if step_count <= 0:
        return []

    # ------------------------------- 排序原始任务段 -------------------------------
    # 复制后排序，避免修改 load_recording_session 返回的原始 metadata 对象。
    raw_segments = sorted(
        [dict(segment) for segment in session.get("task_segments", [])],
        key=lambda item: (int(item.get("start_step", 0)), int(item.get("end_step") or step_count)),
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
        segment["color"] = str(segment.get("color") or TASK_COLORS[len(output) % len(TASK_COLORS)])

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


def write_task_ranges(session_dir: Path, ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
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
    # avoided 统一成大写，颜色比较不受十六进制字母大小写影响。
    avoided = {str(color).upper() for color in avoid if str(color).strip()}

    # 从 preferred_index 旋转调色板，使连续新增任务不会总从第一种颜色开始。
    colors = list(TASK_COLORS)
    if colors:
        start = int(preferred_index) % len(colors)
        colors = colors[start:] + colors[:start]

    # 返回第一种未被相邻任务占用的颜色。
    for color in colors:
        if color.upper() not in avoided:
            return color

    # 调色板全部被避让集合覆盖时回退到偏好位置，函数始终返回合法颜色。
    return TASK_COLORS[int(preferred_index) % len(TASK_COLORS)]


def intent_text_presets_from_session(session: Mapping[str, Any]) -> list[str]:
    # annotation 不是对象时视为没有预设，不能对损坏字段调用 .get。
    annotation = session.get("annotation", {})
    if not isinstance(annotation, Mapping):
        return []

    # 预设必须是 JSON array；字符串虽然是 Sequence，但不能被拆成单字列表。
    raw_items = annotation.get("intent_text_presets", [])
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []

    # output 保留持久化顺序，seen 用于常量时间去重。
    output: list[str] = []
    seen: set[str] = set()

    # 清理空白项和重复项，避免下拉菜单出现不可选的空标签。
    for item in raw_items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)

    # 返回新的 list，调用方可安全排序或插入而不修改 session。
    return output


def upsert_intent_text_preset(session_dir: Path, text: str, *, limit: int = 100) -> list[str]:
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
    annotation = dict(session.get("annotation", {})) if isinstance(session.get("annotation", {}), Mapping) else {}
    annotation["intent_text_presets"] = items
    session["annotation"] = annotation

    # 统一走带目录锁和乐观版本校验的 metadata 提交函数。
    write_recording_session_metadata(session_dir, session)
    return items


def remove_intent_text_preset(session_dir: Path, text: str) -> list[str]:
    # clean 用于和已规范化预设精确比较。
    clean = str(text).strip()

    # 读取最新 session，移除操作不会覆盖其它 metadata 字段。
    session = load_recording_session(session_dir)
    current_items = intent_text_presets_from_session(session)
    items = [item for item in current_items if item != clean]

    # 目标预设本来就不存在时保持文件版本不变。
    if items == current_items:
        return items

    # 只更新 annotation.intent_text_presets，保留 annotation 中的其它配置。
    annotation = dict(session.get("annotation", {})) if isinstance(session.get("annotation", {}), Mapping) else {}
    annotation["intent_text_presets"] = items
    session["annotation"] = annotation

    # 原子提交后返回界面应展示的新列表。
    write_recording_session_metadata(session_dir, session)
    return items


def set_frame_intent_override(session_dir: Path, step_index: int, override: Mapping[str, Any]) -> None:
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
    # 读取最新覆盖表并复制，避免旧界面对象覆盖其它单帧标注。
    session = load_recording_session(session_dir)
    overrides = dict(session.get("frame_intent_overrides", {}))

    # 不存在的 step 覆盖按幂等删除处理，并保持文件版本不变。
    key = str(int(step_index))
    if key not in overrides:
        return
    overrides.pop(key)
    session["frame_intent_overrides"] = overrides

    # 存在实际删除时才进入统一 metadata 写入路径。
    write_recording_session_metadata(session_dir, session)


def normalize_training_mode(mode: Any) -> str:
    # 训练有效性模式统一使用小写协议值。
    value = str(mode).strip().lower()

    # 未定义模式不能静默进入 session.json，否则训练端可能采用错误默认值。
    if value not in TRAINING_MODES:
        raise ValueError(f"unsupported training mode: {mode}")
    return value


def resolved_training_validity(session: Mapping[str, Any], step_index: int) -> dict[str, Any]:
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
                mode = normalize_training_mode(segment.get("mode", TRAINING_MODE_INCLUDE))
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


def training_exclusion_ranges(session: Mapping[str, Any], step_count: int) -> list[tuple[int, int]]:
    # ------------------------------- 按状态边界求排除区间 -------------------------------
    # 有效性只会在 segment 起止或单帧 override 的 index/index+1 处变化，无需逐 step 扫描长录制。
    count = max(0, int(step_count))
    if count == 0:
        return []

    boundaries = {0, count}

    # 收集所有合法 training segment 边界。
    segments = session.get("training_segments", ())
    if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)):
        for segment in segments:
            if not isinstance(segment, Mapping):
                continue
            try:
                start = max(0, min(count, int(segment.get("start_step", 0))))
                end = max(start, min(count, int(segment.get("end_step", count))))
            except (TypeError, ValueError):
                continue
            boundaries.update((start, end))

    # 单帧 override 只影响一个 step，因此加入 index 和 index+1。
    overrides = session.get("frame_training_overrides", {})
    if isinstance(overrides, Mapping):
        for raw_index in overrides:
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            if 0 <= index < count:
                boundaries.update((index, index + 1))

    # 每个相邻边界区间内有效性恒定，只需查询区间首 step。
    output: list[tuple[int, int]] = []
    ordered = sorted(boundaries)
    for start, end in zip(ordered, ordered[1:]):
        if end <= start or not resolved_training_validity(session, start)["exclude_from_loss"]:
            continue

        # 相邻排除区间直接合并，返回最简左闭右开范围。
        if output and output[-1][1] == start:
            output[-1] = (output[-1][0], end)
        else:
            output.append((start, end))

    return output


def upsert_training_segment(session_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    # 文件级入口先读取最新 metadata，避免基于调用方旧副本覆盖其它字段。
    session = load_recording_session(session_dir)

    # 这里只需要计数，sum(generator) 不把完整 JSONL 再复制进内存。
    step_count = sum(1 for _step in iter_recording_steps(session_dir))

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


def remove_training_ranges(session_dir: Path, ranges: Sequence[tuple[int, int]]) -> None:
    # 没有删除区间时避免无意义读取和重写 session.json。
    if not ranges:
        return

    # 文件级入口读取最新 session，再调用纯内存区间裁剪。
    session = load_recording_session(session_dir)
    remove_training_ranges_from_session(session, ranges)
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
    normalized_ranges: list[tuple[int, int]] = []
    for raw_start, raw_end in ranges:
        start = int(raw_start)
        end = int(raw_end)
        if start < 0 or end <= start:
            raise ValueError("removed training range must satisfy 0 <= start < end")
        normalized_ranges.append((start, end))

    # 排序并合并相交/相邻范围，后续切割每个 segment 时不重复处理相同区域。
    normalized_ranges.sort()
    merged_ranges: list[tuple[int, int]] = []
    for start, end in normalized_ranges:
        if merged_ranges and start <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
        else:
            merged_ranges.append((start, end))

    # ------------------------------- 切割 training segments -------------------------------
    output = []
    for segment in session.get("training_segments", []):
        remaining = [(int(segment["start_step"]), int(segment["end_step"]))]
        for remove_start, remove_end in merged_ranges:
            next_remaining: list[tuple[int, int]] = []
            for start, end in remaining:
                if end <= remove_start or start >= remove_end:
                    next_remaining.append((start, end))
                    continue
                if start < remove_start:
                    next_remaining.append((start, remove_start))
                if remove_end < end:
                    next_remaining.append((remove_end, end))
            remaining = next_remaining
        for start, end in remaining:
            if end <= start:
                continue
            output.append({**segment, "start_step": start, "end_step": end})

    # ------------------------------- 清理单帧覆盖 -------------------------------
    raw_overrides = session.get("frame_training_overrides", {})
    overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
    for key in list(overrides):
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        if any(start <= index < end for start, end in merged_ranges):
            overrides.pop(key, None)

    # 重新编号并把两个字段作为同一个内存事务发布。
    session["training_segments"] = _renumber_training_ranges(output)
    session["frame_training_overrides"] = overrides


def set_frame_training_override(session_dir: Path, step_index: int, override: Mapping[str, Any]) -> None:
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
    # 读取最新单帧覆盖表。
    session = load_recording_session(session_dir)
    overrides = dict(session.get("frame_training_overrides", {}))

    # 不存在的覆盖按幂等删除处理，保持文件版本不变。
    key = str(int(step_index))
    if key not in overrides:
        return

    # 删除实际存在的 step 覆盖。
    overrides.pop(key)
    session["frame_training_overrides"] = overrides

    # 原子提交修改后的 metadata。
    write_recording_session_metadata(session_dir, session)


def training_action_space_from_session(session: Mapping[str, Any]) -> str:
    # training 不是对象时使用当前稳定生产默认值。
    training = session.get("training", {})
    if not isinstance(training, Mapping):
        return "absolute_pointer"

    # 只接受训练编码器已实现的两种坐标空间；损坏旧值回退绝对坐标。
    value = str(training.get("action_space", "absolute_pointer"))
    return value if value in ("absolute_pointer", "relative_mouse") else "absolute_pointer"


def write_training_action_space(session_dir: Path, action_space: str) -> None:
    # action_space 必须与训练 action 编码器支持集合一致。
    if action_space not in ("absolute_pointer", "relative_mouse"):
        raise ValueError(f"unsupported action space: {action_space}")

    # 从磁盘读取最新 session，避免覆盖其它标注字段。
    session = load_recording_session(session_dir)
    training = dict(session.get("training", {})) if isinstance(session.get("training", {}), Mapping) else {}

    # 当前值已经一致时不重写 session.json。
    if training.get("action_space", "absolute_pointer") == action_space:
        return

    # 只替换 action_space，保留 training 对象中的其它配置。
    training["action_space"] = action_space
    session["training"] = training

    # 使用目录锁、版本校验和原子 replace 提交。
    write_recording_session_metadata(session_dir, session)


def _empty_task_segment(start_step: int, end_step: int, index: int) -> dict[str, Any]:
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
        "notes": "",
    }


def _renumber_task_ranges(ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    # output 保存最终持久化顺序；相邻颜色修复需要读取上一条结果。
    output = []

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
    return output


def _renumber_training_ranges(ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    # output 保留输入顺序；训练有效性采用“后写区间优先”，不能在此排序。
    output = []

    # 每个输入先复制为 dict，再按当前顺序生成稳定显示 ID。
    for index, item in enumerate((dict(value) for value in ranges), start=1):
        # 损坏旧模式回退 include，避免审核端保存时继续传播未知值。
        try:
            item["mode"] = normalize_training_mode(item.get("mode", TRAINING_MODE_INCLUDE))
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
        output.append(item)
    return output


def _join_notes(left: str, right: str) -> str:
    # 合并任务边界时去掉两侧空白，并跳过空备注。
    parts = [part.strip() for part in (left, right) if str(part).strip()]

    # 每段备注独占一行，避免直接拼接后失去原边界。
    return "\n".join(parts)


def write_recording_session_metadata(session_dir: Path, session: Mapping[str, Any]) -> None:
    """在目录独占锁内校验并原子替换 session.json。"""

    # ------------------------------- 构造并校验待提交元数据 -------------------------------
    # 深拷贝隔离调用方正在展示的对象；写盘失败时界面不会提前获得未提交的 updated_at。
    serialized_session = copy.deepcopy(dict(session))
    session_metadata = serialized_session.get("session")
    if not isinstance(session_metadata, dict):
        raise ValueError("recording session metadata must be an object")

    # expected_updated_at 是调用方读取 session.json 时观察到的版本，持锁后用于阻止旧窗口覆盖新标注。
    expected_updated_at = session_metadata.get("updated_at")

    # 客户端标注修改与录制器自身写入使用同一 updated_at 语义；版本必须严格晚于调用方观察值。
    session_metadata["updated_at"] = next_session_metadata_updated_at(expected_updated_at)

    # schema 校验必须先于临时文件创建，非法任务段或覆盖表不能替换正式 session.json。
    validate_session_payload(serialized_session)

    # ------------------------------- 独占并提交元数据事务 -------------------------------
    # 锁持续到 replace 完成，录制进程不能在客户端准备好的旧 metadata 上继续写 task/pause 状态。
    root = Path(session_dir)
    try:
        with recording_output_lock(root, kind="guipilot-session-metadata-editor"):
            # 锁取得后重读当前版本；另一个编辑器若已先提交，当前旧快照必须报冲突而不是覆盖它。
            persisted_session = load_recording_session(root)
            persisted_metadata = persisted_session.get("session")
            persisted_updated_at = (
                persisted_metadata.get("updated_at")
                if isinstance(persisted_metadata, Mapping)
                else None
            )
            if persisted_updated_at != expected_updated_at:
                raise RuntimeError(
                    "录制元数据已被其它窗口修改，请重新载入后再保存："
                    f"{root}"
                )

            write_recording_session_metadata_under_lock(root, serialized_session)
    except RecordingDirectoryLockedError as exc:
        raise RuntimeError(f"录制目录正在写入，停止录制后再修改：{root}") from exc

    # 正式文件替换成功后再同步调用方内存对象的更新时间。
    if isinstance(session, dict):
        caller_metadata = session.get("session")
        if isinstance(caller_metadata, dict):
            caller_metadata["updated_at"] = session_metadata["updated_at"]


def write_recording_session_metadata_under_lock(
        root: Path,
        serialized_session: Mapping[str, Any],
) -> None:
    """调用方持有 recording_output_lock 时写入已校验的 session metadata。"""

    # session_path/temp_path 位于同一目录，Path.replace 才能保持文件系统内原子性。
    session_path = root / "session.json"
    temp_path = session_path.with_suffix(".json.tmp")
    try:
        # 先完整写同目录临时文件，再原子替换正式 session.json。
        temp_path.write_text(
            json.dumps(serialized_session, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(session_path)
    finally:
        # 序列化、写盘或 replace 失败时不遗留阻碍后续保存的临时文件。
        temp_path.unlink(missing_ok=True)


def format_ms(value: int) -> str:
    # 负时间对审核界面没有物理意义，显示时裁到 0。
    value = max(0, int(value))

    # 先取整秒；毫秒尾数不进入紧凑时间轴标签。
    seconds = value // 1000
    minutes = seconds // 60
    hours = minutes // 60

    # 超过一小时使用 HH:MM:SS，否则使用更紧凑的 MM:SS。
    if hours:
        return f"{hours:02d}:{minutes % 60:02d}:{seconds % 60:02d}"
    return f"{minutes:02d}:{seconds % 60:02d}"


def training_sequence_summary_cache_key(
        session_dirs: Sequence[Path],
        *,
        supervision_policy: str,
) -> tuple[object, ...]:
    """构造训练数据摘要缓存键；不读取 JSONL 内容。"""

    # key 先绑定摘要构造配置，避免同一目录在不同监督口径下错误复用。
    key_parts: list[object] = [str(supervision_policy)]

    # 每个 session 的元数据和时间轴版本共同决定摘要是否仍然有效。
    for session_dir in session_dirs:
        resolved_dir = Path(session_dir).resolve(strict=False)
        key_parts.append(str(resolved_dir))

        for file_name in ("session.json", "steps.jsonl"):
            source_path = resolved_dir / file_name
            try:
                stat = source_path.stat()
            except OSError:
                # 缺失文件使用显式哨兵，后续文件创建后 key 会自然变化。
                key_parts.extend((file_name, -1, -1))
                continue

            # size 捕获追加，mtime_ns 捕获同尺寸覆盖；无需扫描大文件内容。
            key_parts.extend((file_name, int(stat.st_size), int(stat.st_mtime_ns)))

    return tuple(key_parts)


def _read_text_tail_lines(path: str | Path, *, max_lines: int) -> tuple[str, ...]:
    # 非正上限明确表示不读取文件。
    if max_lines <= 0:
        return ()

    # resolved 是训练 metrics/log 文件；二进制反向读取避免长日志全量载入内存。
    resolved = Path(path)

    # 8KiB block 在系统调用次数和短日志额外读取量之间折中。
    block_size = 8192

    # chunks 按从文件尾向前的顺序收集，解码前再反转。
    chunks: list[bytes] = []

    # line_count 只用于判断已经覆盖足够多的物理换行。
    line_count = 0

    # ------------------------------- 从文件尾分块回读 -------------------------------
    with resolved.open("rb") as handle:
        # position 从 EOF 向文件头单调移动。
        handle.seek(0, os.SEEK_END)
        position = handle.tell()

        # 多读一个换行边界，保证最后一行没有换行符时仍能完整取得 max_lines 行。
        while position > 0 and line_count <= max_lines:
            read_size = min(block_size, position)
            position -= read_size
            handle.seek(position)
            chunk = handle.read(read_size)
            chunks.append(chunk)
            line_count += chunk.count(b"\n")

    # 空文件没有可返回日志行。
    if not chunks:
        return ()

    # ------------------------------- 恢复顺序并规范文本 -------------------------------
    # errors=replace 保证单个损坏 UTF-8 字节不会让训练状态面板停止刷新。
    text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")

    # 只返回尾部非空行，避免界面被连续空白日志占满。
    return tuple(line for line in text.splitlines()[-max_lines:] if line.strip())


def write_recorder_control_command(
        path: str | Path,
        command: str,
        *,
        control_generation: str | None = None,
) -> None:
    # resolved 只是命令队列的稳定基名；每条真实命令使用独立后缀文件。
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    # command 必须是录制状态机支持的生产控制动作。
    value = str(command).strip().lower()
    if value not in {"pause", "resume", "finish"}:
        raise ValueError("recorder control command must be pause, resume, or finish")

    # generation 同时进入文件名和 payload；子进程启动清理可以保留本轮提前到达的命令。
    generation = "legacy" if control_generation is None else str(control_generation).strip()
    if not generation or any(
            character not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_" for character in
            generation):
        raise ValueError("control generation contains unsupported characters")

    # 单调时钟负责进程内顺序，UUID 消除同一纳秒或多线程同时写入的文件名冲突。
    queue_path = resolved.with_name(
        f"{resolved.name}.{generation}.{time.perf_counter_ns():020d}.{uuid.uuid4().hex}.command"
    )
    temp_path = queue_path.with_suffix(queue_path.suffix + ".tmp")

    try:
        # 临时文件完整写入后再原子发布，录制进程不会读取半条 JSON 命令。
        payload = {"command": value}
        if control_generation is not None:
            payload["generation"] = generation
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(queue_path)
    finally:
        # 任一步失败都清理未发布的临时命令。
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    # 脚本入口把 argparse/main 返回码交给操作系统。
    raise SystemExit(main())
