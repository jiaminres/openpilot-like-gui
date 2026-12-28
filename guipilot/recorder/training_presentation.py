"""Small, tensor-free presentation helpers; never change training or its logs."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class TrainingProgressView:
    fraction: float
    primary: str
    secondary: str
    percentage: str


def recent_log_progress(view: TrainingProgressView) -> TrainingProgressView:
    """An idle page's log tail is an observation, never checkpoint evidence."""
    return TrainingProgressView(view.fraction, "最近日志 · " + view.primary,
        "非恢复进度；实际续训以已保存检查点为准", view.percentage)


def _count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(number) if math.isfinite(number) and number >= 0 and number.is_integer() else None


def training_progress_view(latest, *, target_epochs: int, planned_samples: int = 0) -> TrainingProgressView:
    """Overall dataset progress, not inherited model steps or one epoch's position."""
    target = _count(target_epochs) or 1
    if latest is None:
        plan = f"每轮 {planned_samples:,} 个样本 · 共 {target} 轮" if planned_samples > 0 else "选择素材并设置参数后开始"
        return TrainingProgressView(0., "等待开始", plan, "0%")
    step, _loss, metrics = latest
    if not isinstance(metrics, Mapping):
        metrics = {}
    cursor, per_epoch = _count(metrics.get("sample_cursor")), _count(metrics.get("epoch_sample_count"))
    if cursor is not None and per_epoch:
        total = per_epoch * target
        fraction = min(1., cursor / total)
        completed = min(target, cursor // per_epoch)
        return TrainingProgressView(fraction, f"已处理 {cursor:,} / {total:,} 个样本",
            f"已完成 {completed} / {target} 轮", f"{fraction:.1%}")
    if metrics.get("progress_format") == "sample_cursor":
        return TrainingProgressView(0., "等待完整样本进度", f"目标 {target} 轮", "—")
    total_steps, current = _count(metrics.get("target_steps")), _count(step)
    origin = _count(metrics.get("dataset_start_global_step")) or 0
    if total_steps is not None and current is not None and total_steps > origin:
        fraction = min(1., max(0., (current-origin)/(total_steps-origin)))
        return TrainingProgressView(fraction, f"已记录 {current:,} 个训练步", "旧记录未提供样本进度", f"{fraction:.1%}")
    return TrainingProgressView(0., "等待完整进度记录", f"目标 {target} 轮", "—")


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_MACHINE_TAG = re.compile(r"\s*\[(?:qwen_production|qwen_training|guipilot_)[^\]]*\]")
_TEST_SUMMARY = re.compile(r"^(?:=+\s*)?\d+\s+(?:passed|failed|skipped)\b", re.IGNORECASE)
_HISTORY_SUMMARY = re.compile(r"^(?:\d\d:\d\d:\d\d \| 信息 \| )?历史摘要正文 \| 样本 \d+ \| ")


def is_history_summary_line(line: str) -> bool:
    """Model-generated text is display data, not a training status message."""
    return _HISTORY_SUMMARY.match(line) is not None


def training_display_log_lines(lines: Sequence[str]) -> tuple[str, ...]:
    """Hide machine/test decorations only in the UI; raw subprocess logs remain intact."""
    result = []
    for raw in lines:
        line = _ANSI.sub("", str(raw)).strip()
        if not line or _TEST_SUMMARY.match(line):
            continue
        if line.startswith("return_code="):
            code = line.partition("=")[2].strip()
            line = "训练进程已结束" if code == "0" else f"训练进程已退出（代码 {code}）"
        elif not is_history_summary_line(line):
            line = _MACHINE_TAG.sub("", line).rstrip()
        if line:
            result.append(line)
    return tuple(result)
