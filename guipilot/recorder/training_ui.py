"""训练页面使用的命令构造、日志解析和轻量指标聚合。"""

from __future__ import annotations

import os
import math
import json
import sys
import unicodedata
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation
from guipilot.config_defaults import (
    TRAINING_DEFAULTS, default_training_output_dir as shared_training_output_dir,
    resolved_form_value,
    resolve_gui_path,
    training_runtime_environment,
)
from guipilot.sample_contract import current_sample_contract
from guipilot.training.token_loss_policy import LEGACY_TOP1_LOSS_FORMULA, THINK_LOSS_FORMULA
from guipilot.supervision_scope import (
    EXCLUDE_START_TOKENS, INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY,
    normalize_supervision_scope, resolve_supervision_scope, saved_supervision_scope,
)
from guipilot.model_training_mode import (
    TRAINING_MODE_LABELS as TRAINING_MODE_LABELS, TRAINING_MODE_DESCRIPTIONS,
    normalize_training_mode, resolve_saved_training_mode,
)

from .constants import TRAINING_MODULE

if TYPE_CHECKING:
    from guipilot.data.session_training import SessionTrainingSummary


LOSS_WEIGHTING_LABELS = {"普通交叉熵": "uniform", "全局逆词频加权": "inverse_frequency"}
SUPERVISION_LABELS = {
    INCLUDE_START_TOKENS: "包含起始标签",
    EXCLUDE_START_TOKENS: "不含起始标签",
    MOUSE_COORDINATES_ONLY: "仅训练坐标",
}
NATIVE_SUPERVISION_LABELS = {INCLUDE_START_TOKENS: "全样本", MOUSE_COORDINATES_ONLY: "仅训练坐标"}
LOSS_TREND_HALF_LIFE_TOKENS = 2048


def training_mode_prefill(model_path: str | Path, *, requested: str, explicit: bool) -> str:
    normalize_training_mode(requested)
    if explicit:
        return requested
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return TRAINING_DEFAULTS.training_mode
    if not isinstance(payload, dict):
        raise ValueError("模型配置必须是对象")
    return resolve_saved_training_mode(payload)


def training_mode_status(model_path: str | Path, *, requested: str, start_new_data_phase: bool) -> str:
    mode = normalize_training_mode(requested)
    return TRAINING_MODE_DESCRIPTIONS[mode] + " 是否继承优化器由独立开关决定；继续训练保持样本进度。"


def training_output_head_kind(model_path: str | Path) -> str:
    """Small JSON-only mirror of the model's saved output-head declaration.

    A raw/empty config uses the fresh partition. Older self-describing config
    keeps LoRA; a dataset-stage checkbox never changes a model's architecture.
    """
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if (source / "guipilot_production_manifest.json").is_file():
            raise ValueError("训练产物缺少输出头配置；请先校验源模型")
        return "partitioned"  # An incomplete fresh path is validated before launch.
    if not isinstance(payload, dict):
        raise ValueError("模型配置必须是对象")
    saved = payload.get("guipilot_training", {})
    if not isinstance(saved, dict):
        raise ValueError("guipilot_training必须是对象")
    gui, output = saved.get("gui_config", {}), saved.get("output_head", {})
    if not isinstance(gui, dict) or not isinstance(output, dict):
        raise ValueError("输出头配置必须是对象")
    kind = output.get("kind", gui.get("output_head_kind", "lora" if saved else "partitioned"))
    if kind not in ("partitioned", "lora"):
        raise ValueError("未知输出头策略")
    if "output_head_kind" in gui and gui["output_head_kind"] != kind:
        raise ValueError("保存的输出头策略声明冲突")
    return kind


def training_output_head_status(kind: str) -> str:
    if kind == "partitioned":
        return "输出词表：旧词行冻结，新增词行全参训练；不使用输出头LoRA，下面的旧秩参数不生效。"
    if kind == "lora":
        return "输出词表：保留旧产物的LoRA策略；下面的秩用于原结构恢复，不会自动替换为新增行全参。"
    raise ValueError("未知输出头策略")


def training_input_initialization_kind(model_path: str | Path) -> str:
    """Read saved initialization metadata without importing the model stack."""
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if (source / "guipilot_production_manifest.json").is_file():
            raise ValueError("训练产物缺少输入词表配置")
        return "semantic_mean_norm_noise_v1"
    if not isinstance(payload, dict):
        raise ValueError("模型配置必须是对象")
    saved = payload.get("guipilot_training", {})
    if not isinstance(saved, dict):
        raise ValueError("guipilot_training必须是对象")
    partition, gui = saved.get("input_embedding", {}), saved.get("gui_config", {})
    if not isinstance(partition, dict) or not isinstance(gui, dict):
        raise ValueError("输入词表配置必须是对象")
    descriptor = partition.get("initialization")
    if descriptor is not None and not isinstance(descriptor, dict):
        raise ValueError("输入初始化描述必须是对象")
    default = "qwen_normal" if saved else "semantic_mean_norm_noise_v1"
    kind = (descriptor.get("kind") if descriptor is not None else
            partition.get("initialization_kind", gui.get("input_embedding_initialization_kind", default)))
    if kind not in ("qwen_normal", "semantic_mean_norm_noise_v1"):
        raise ValueError("未知输入词表初始化策略")
    if any(value is not None and value != kind for value in (
            partition.get("initialization_kind"), gui.get("input_embedding_initialization_kind"))):
        raise ValueError("保存的输入初始化策略声明冲突")
    return kind


def training_input_initialization_status(kind: str) -> str:
    if kind == "semantic_mean_norm_noise_v1":
        return "输入词表：77键＋5鼠标按钮采用语义均值／范数校准＋1%噪声；其余新增行按原生正态初始化。仅fresh生效，恢复不重置。"
    if kind == "qwen_normal":
        return "输入词表：旧原生正态初始化策略；恢复已有数值，不重新生成语义行。"
    raise ValueError("未知输入词表初始化策略")


def training_output_head_metric_label(metrics: Mapping[str, Any]) -> str:
    kind = metrics.get("output_head_kind")
    if kind == "partitioned":
        return "旧输出词行冻结＋新增输出词行全参（无输出头LoRA）"
    if kind == "lora":
        return "旧LoRA输出头（按保存结构恢复）"
    return "旧日志未记录" if kind is None else f"未知策略：{kind}"


def training_loss_weighting_label_for_value(value: str) -> str:
    for label, policy in LOSS_WEIGHTING_LABELS.items():
        if value == policy:
            return label
    raise ValueError("损失模式必须是普通交叉熵或全局逆词频加权")


def training_loss_weighting_prefill(model_path: str | Path, *, requested: str, explicit: bool) -> str:
    """Untouched forms inherit the saved objective; explicit user choices win."""
    training_loss_weighting_label_for_value(requested)
    if type(explicit) is not bool:
        raise ValueError("损失模式的显式选择标记必须为布尔值")
    if explicit:
        return requested
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "guipilot_production_manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return TRAINING_DEFAULTS.loss_weighting
    if not isinstance(payload, dict) or not isinstance(payload.get("training_state", {}), dict):
        raise ValueError("模型检查点的损失模式配置无效")
    saved = payload.get("training_state", {}).get("loss_weighting", "uniform")
    training_loss_weighting_label_for_value(saved)
    return saved


def inspect_session_training_sequence(
    session_dirs: Sequence[Path],
    *, prediction_window_ms: int | None = None,
) -> SessionTrainingSummary:
    """延迟调用训练数据检查器，避免录制器启动时加载训练数据模块。"""

    # ------------------------------- 延迟加载数据检查器 -------------------------------

    # 训练数据摘要只在用户打开训练页后使用；模块顶层不加载完整 data/模型栈。
    from guipilot.data import inspect_session_training_sequence as inspect_sequence

    # ------------------------------- 检查训练序列 -------------------------------

    # session_dirs 保持 GUI 中的选择顺序，返回完整的会话边界和样本规模摘要。
    return inspect_sequence(session_dirs, prediction_window_ms=prediction_window_ms)


def summarize_training_metrics_bottlenecks(
    records: Sequence[Mapping[str, Any]],
    *,
    top_n: int,
) -> dict[str, Any]:
    """延迟调用训练指标聚合器并返回耗时瓶颈摘要。"""

    # ------------------------------- 延迟加载指标聚合器 -------------------------------

    # 指标聚合只在已有 profile 记录时使用；普通录制和标注路径不加载 training 包。
    from guipilot.training.metrics import (
        summarize_training_metrics_bottlenecks as summarize,
    )

    # ------------------------------- 规范聚合输入 -------------------------------

    # 训练聚合器接收普通 dict；复制 Mapping 可隔离 GUI 缓存中的只读代理对象。
    normalized_records = tuple(dict(record) for record in records)

    # top_n 控制状态面板最多保留的瓶颈阶段数量。
    return summarize(normalized_records, top_n=top_n)


def training_status_from_output_lines(lines: Sequence[str]) -> str | None:
    """从训练进程最近日志中解析最值得展示的中文状态。"""

    # ------------------------------- 识别已完成目标 -------------------------------

    # 机器标签保持英文稳定协议，返回值只用于中文客户端状态栏。
    # already_complete 可能出现在正常 noop 结束前，优先级高于通用训练完成标签。
    if any("qwen_production_already_complete=True" in line for line in lines):
        return "目标训练轮数已经完成"

    # ------------------------------- 反向匹配最近状态 -------------------------------

    # 从最新日志向前查找，确保状态栏显示最近一次保存/导出阶段而不是旧步骤。
    for line in reversed(tuple(lines)):
        # 训练成功标签优先结束状态搜索。
        if "qwen_production_session_train=ok" in line:
            return "生产会话训练已完成"

        # fixed-step 完成标签同时携带检查点校验结果。
        if "qwen_production_fixed_step_artifact=finished" in line:
            # verified=True 表示写盘和完整性检查都已完成。
            if "verified:True" in line:
                return "完整训练检查点已保存并通过校验"

            # verified=False 需要明确提示产物不可直接视为有效恢复点。
            if "verified:False" in line:
                return "完整训练检查点已保存，但校验未通过"

            # 旧日志没有 verified 字段时只报告已保存。
            return "完整训练检查点已保存"

        # started 标签表示训练当前停留在检查点写盘阶段。
        if "qwen_production_fixed_step_artifact=started" in line:
            return "正在保存完整训练检查点"

        # 最终产物导出完成标签同样可能带有校验结果。
        if "qwen_production_artifact_export=finished" in line:
            # verified=True 表示导出目录已经通过校验。
            if "verified:True" in line:
                return "生产训练产物已导出并通过校验"

            # verified=False 表示导出完成但产物完整性不足。
            if "verified:False" in line:
                return "生产训练产物已导出，但校验未通过"

            # 兼容没有 verified 字段的历史日志。
            return "生产训练产物已导出"

        # started 标签用于展示最终产物仍在写盘。
        if "qwen_production_artifact_export=started" in line:
            return "正在导出生产训练产物"

    # ------------------------------- 无可识别状态 -------------------------------

    # 没有稳定机器标签时返回 None，由调用方保留现有状态文本。
    return None


def training_memory_rows_from_metrics(
    metrics: dict[str, Any],
) -> list[tuple[str, float, str]]:
    """把 CUDA 字节指标转换为显存图表使用的行数据。"""

    # ------------------------------- 按各字段的真实统计范围显示 -------------------------------

    # allocator峰值自本次训练启动reset后累计；进程采样只覆盖该步训练段。
    rows = []
    for name, field, color in (
        ("PyTorch 步末占用", "cuda_allocated_bytes", "#2378D4"),
        ("PyTorch 训练累计峰值", "cuda_peak_allocated_bytes", "#8055B2"),
        ("该步训练段进程采样峰值", "cuda_process_peak_used_bytes", "#7F1D1D"),
    ):
        try:
            value = float(metrics.get(field, 0) or 0) / 1024**3
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value) and value > 0:
            rows.append((name, value, color))
    return rows

    # ------------------------------- 过滤空指标 -------------------------------

    # 尚未产生 CUDA 指标时不创建 0 高度图表行。


def training_step_time_lines_from_metrics(
    metrics: Mapping[str, Any],
    *,
    max_profile_stages: int = 3,
    profile_sample_available: bool = False,
) -> tuple[str, ...]:
    """把单步耗时和最慢 Profile 阶段格式化为状态面板文本。"""

    # ------------------------------- 初始化输出 -------------------------------

    # 流程计时不含完整保存回调/指标写入；Profile阶段是包含子阶段的计时。
    lines: list[str] = []

    # ------------------------------- 本步流程计时 -------------------------------

    # 两个字段允许旧 metrics 缺省；格式化失败时保留原始文本供排查。
    step_seconds = _format_seconds_field(metrics.get("step_seconds"))
    train_step_seconds = _format_seconds_field(metrics.get("train_step_seconds"))

    # 任一耗时存在时才添加单步摘要行。
    if step_seconds or train_step_seconds:
        lines.append(
            f"本步流程(不含保存/指标写入)：{step_seconds or '-'} 训练段={train_step_seconds or '-'}"
        )

    # ------------------------------- Profile 阶段耗时 -------------------------------

    # profile.stage_seconds 是 debug profile 才会写入的阶段耗时映射。
    profile = metrics.get("profile", {})

    # 非 Mapping 的损坏 profile 按空对象处理。
    stage_seconds = (
        profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
    )

    # 存在阶段数据时按耗时降序提取全局与逐层瓶颈。
    if isinstance(stage_seconds, Mapping) and stage_seconds:
        # 按耗时降序排列，状态框只展示最慢的少量阶段，避免长日志挤满界面。
        valid_stages = []
        for name, value in stage_seconds.items():
            try:
                seconds = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(seconds) and seconds >= 0:
                valid_stages.append((str(name), seconds))
        ranked = sorted(
            valid_stages,
            key=lambda item: item[1],
            reverse=True,
        )

        # top 是全部阶段中最慢的前 max_profile_stages 项。
        top = ", ".join(
            f"{name}={value:.2f}s" for name, value in ranked[:max_profile_stages]
        )

        # 非空摘要追加到状态面板。
        if top:
            lines.append(f"阶段包含耗时(含嵌套，不可相加)：{top}")

        # layer_ranked 单独筛出逐层阶段，便于区分整体数据/cache 开销和主干层瓶颈。
        layer_ranked = [
            (name, value)
            for name, value in ranked
            if name.startswith("train_step.layers.")
        ]

        # 至少存在一个逐层阶段时才构造层瓶颈行。
        if layer_ranked:
            # 展示名称移除共同的 train_step 前缀，减少状态面板宽度。
            layer_top = ", ".join(
                f"{name.removeprefix('train_step.')}={value:.2f}s"
                for name, value in layer_ranked[:max_profile_stages]
            )

            # layer_top 保持排序后的前 N 项。
            lines.append(f"层阶段包含耗时：{layer_top}")

    # 有总耗时但从未产生 Profile 样本时，提示用户如何取得阶段明细。
    elif step_seconds and not profile_sample_available:
        lines.append("阶段计时未开启：启用调试计时可查看瓶颈")

    # ------------------------------- 返回只读文本序列 -------------------------------

    # tuple 防止绘制期间调用方修改行顺序。
    return tuple(lines)


def training_profile_summary_lines_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    max_profile_stages: int = 3,
) -> tuple[str, ...]:
    """聚合多条训练记录并生成 Profile 总览文本。"""

    # ------------------------------- 处理空记录 -------------------------------

    # 没有任何指标记录时不展示空摘要。
    if not records:
        return ()

    # ------------------------------- 聚合 Profile 记录 -------------------------------

    # 聚合函数来自训练模块并在模块顶层延迟导入，录制页面启动不加载完整训练栈。
    summary = summarize_training_metrics_bottlenecks(
        records,
        top_n=max_profile_stages,
    )

    # profile_count 是实际包含阶段耗时的记录数。
    profile_count = int(summary.get("profile_record_count", 0) or 0)

    # 第一行始终报告总记录数和可分析记录数。
    lines = [
        f"计时摘要(阶段含嵌套，不可相加)：记录={int(summary.get('record_count', 0) or 0)} 已分析={profile_count}",
    ]

    # 没有 Profile 记录时只返回计数，不生成空的阶段列表。
    if profile_count <= 0:
        return tuple(lines)

    # ------------------------------- 输出阶段组瓶颈 -------------------------------

    # stage_group_top 聚合同类阶段，例如数据、Cache 和主干计算。
    for item in tuple(summary.get("stage_group_top", ()))[:max_profile_stages]:
        # 每行同时展示累计、平均和单次最大耗时。
        lines.append(
            "阶段组包含耗时："
            f"{item['name']} total={float(item['total_seconds']):.2f}s "
            f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
        )

    # ------------------------------- 输出具体阶段瓶颈 -------------------------------

    # stage_top 保留具体 Profile Stage 名称，便于直接定位代码阶段。
    for item in tuple(summary.get("stage_top", ()))[:max_profile_stages]:
        # 具体阶段使用与阶段组相同的统计口径。
        lines.append(
            "阶段包含耗时："
            f"{item['name']} total={float(item['total_seconds']):.2f}s "
            f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
        )

    # ------------------------------- 返回摘要 -------------------------------

    # tuple 作为状态面板的稳定只读行序列。
    return tuple(lines)


def training_profile_config_line(*, debug_profile: bool, profile_steps: Any) -> str:
    """把调试计时表单值格式化为一行稳定状态文本。"""

    # ------------------------------- 规范 Profile 步数 -------------------------------

    # profile_steps 来自 Tk 输入变量，非法文本仍原样展示而不是让状态框重绘失败。
    steps = _format_int_field(profile_steps)

    # 空输入使用生产训练入口的默认 Profile 步数。
    if not steps:
        steps = "3"

    # ------------------------------- 返回配置摘要 -------------------------------

    # bool() 把 Tk BooleanVar 读取值规范为明确的 True/False 文本。
    return f"调试计时配置：启用={bool(debug_profile)} 步数={steps}"


FROZEN_COMPUTE_LABELS = {
    "mxfp8": "MXFP8",
}


def compute_status(metrics, *, live, launch_id=None):
    if live and launch_id and metrics.get("compute_launch_id") != launch_id:
        return "准备中 · 等待本次训练指标"
    mode = metrics.get("frozen_compute")
    if mode != "mxfp8":
        return ""
    return ("" if live else "上次 · ") + "MXFP8"


def training_parameter_policy_label(policy: Any, training_mode: str | None = None) -> str:
    if policy == "native_text_visual_lora":
        return "主干与视觉 LoRA＋历史编码器/桥接器"
    if training_mode == "action_only":
        return "动作模型：主干LoRA＋原生视觉＋新增词行（无历史图像）"
    if training_mode == "history_only":
        return "仅历史编码器＋桥接器（动作模型冻结）"
    if training_mode == "joint":
        return "主干LoRA＋原生视觉＋新增词行＋历史编码器/桥接器"
    labels = {
        "role_lora_plus_full_vision_partitioned_input": "LoRA＋视觉全参＋新词嵌入",
        "lora_qkv_plus_resident_non_backbone": "QKV LoRA＋常驻模块",
    }
    return labels.get(str(policy), str(policy)) if policy is not None else "-"


def training_accumulation_status_line(metrics: Mapping[str, Any]) -> str:
    position = _format_int_field(metrics.get("gradient_accumulation_position")) or "-"
    scale = _format_int_field(metrics.get("gradient_accumulation_scale",
                                         metrics.get("gradient_accumulation_steps"))) or "-"
    applied = metrics.get("resident_optimizer_step_applied")
    update = "是" if applied is True else "否" if applied is False else "-"
    return f"累积：{position}/{scale}；本步参数更新：{update}"


def _metric_integer(value: Any, *, positive: bool = False) -> int | None:
    """Telemetry is not a draft form: reject booleans, fractions and NaNs."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer() or number < (1 if positive else 0):
        return None
    return int(number)


def training_display_step(step: Any, metrics: Mapping[str, Any]) -> Any:
    """The stage-local display coordinate is independent of the JSONL ordering key."""
    value = metrics.get("phase_step")
    label = metrics.get("checkpoint_dataset_label")
    return value if isinstance(label, str) and label and type(value) is int and value >= 0 else step


def training_execution_progress_lines(metrics: Mapping[str, Any], *, step: Any) -> tuple[str, ...]:
    """The three counters have independent meanings; never derive one from B."""
    def count(key):
        value = _metric_integer(metrics.get(key))
        return str(value) if value is not None else "-"

    batch = metrics.get("configured_micro_batch_size", metrics.get("batch_size"))
    batch = _metric_integer(batch, positive=True)
    accumulation = _metric_integer(metrics.get("gradient_accumulation_steps"), positive=True)
    display_step = training_display_step(step, metrics)
    label = "阶段内微步" if metrics.get("checkpoint_dataset_label") else "累计微步"
    return (
        f"{label}：{display_step}；Adam更新：{count('optimizer_step')}",
        f"本次 B={batch if batch is not None else '-'} / G={accumulation if accumulation is not None else '-'}；实际批量={count('batch_size')}",
        f"已消费样本：{count('sample_cursor')}（每轮{count('epoch_sample_count')}）",
    )


def _loss_formula(metrics: Mapping[str, Any]):
    settings = metrics.get("phase_config")
    formula = metrics.get("loss_formula")
    if formula is None and isinstance(settings, Mapping):
        formula = settings.get("loss_formula")
    return formula


def uses_top1_loss(metrics: Mapping[str, Any]) -> bool:
    return _loss_formula(metrics) == LEGACY_TOP1_LOSS_FORMULA


def uses_think_loss(metrics: Mapping[str, Any]) -> bool:
    return _loss_formula(metrics) == THINK_LOSS_FORMULA


def training_window_loss_status_line(metrics: Mapping[str, Any]) -> str:
    if uses_top1_loss(metrics) or uses_think_loss(metrics):
        tokens = _metric_integer(metrics.get("window_supervised_token_count"))
        objective = _finite_metric(metrics.get("window_loss"))
        raw = _finite_metric(metrics.get("window_unweighted_loss"))
        if not tokens or objective is None:
            return "窗口损失：-（无有效监督词元）"
        text = f"窗口损失：{objective:.4f}（{tokens}有效词元）"
        return text if raw is None else text + f"；普通CE：{raw:.4f}"
    if metrics.get("loss_weighting") == "inverse_frequency":
        mass = _finite_metric(metrics.get("window_weight_mass"))
        total = _finite_metric(metrics.get("window_weighted_loss_sum"))
        if mass == 0:
            return "窗口加权目标：-（无有效监督权重）"
        if mass is None or mass < 0 or total is None:
            return "窗口加权目标：-（缺少权重质量记录）"
        text = f"窗口加权目标：{total/mass:.4f}（权重质量{mass:.6g}）"
        unweighted = _finite_metric(metrics.get("window_unweighted_loss"))
        if unweighted is not None:
            text += f"；未加权CE：{unweighted:.4f}"
        return text
    tokens = _metric_integer(metrics.get("window_supervised_token_count"))
    if tokens == 0:
        return "窗口损失：-（无有效监督词元）"
    try:
        total = float(metrics["window_loss_token_sum"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return "窗口损失：-（缺少词元加权记录）"
    if tokens is None or not math.isfinite(total):
        return "窗口损失：-（缺少词元加权记录）"
    return f"窗口损失：{total/tokens:.4f}（{tokens}有效词元）"


def training_loss_policy(metrics: Mapping[str, Any]) -> bool | None:
    value = metrics.get("train_start_tokens")
    return value if type(value) is bool else None


def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def training_loss_definition(metrics: Mapping[str, Any]) -> tuple[object, ...]:
    """Keep unknown historical objectives unchanged; split explicit new ones."""
    weighting = metrics.get("loss_weighting")
    if weighting not in LOSS_WEIGHTING_LABELS.values():
        weighting = None
    settings = metrics.get("phase_config")
    settings = settings if isinstance(settings, Mapping) else {}
    checksum = metrics.get("loss_objective_checksum", settings.get("loss_objective_checksum"))
    checksum = checksum if isinstance(checksum, str) and checksum else None
    mask = metrics.get("loss_mask_policy", settings.get("loss_mask_policy"))
    mask = (json.dumps(dict(mask), sort_keys=True, separators=(",", ":")) if isinstance(mask, Mapping)
            else mask if isinstance(mask, str) else None)
    phase = metrics.get("phase_id") if weighting is not None or checksum is not None or mask is not None else None
    mode = metrics.get("training_mode", settings.get("training_mode"))
    scope = metrics.get("supervision_scope", settings.get("supervision_scope"))
    # Legacy records need no synthetic phase break when the old bool alone
    # already describes the same include/exclude policy.
    return (training_loss_policy(metrics), weighting, checksum, mask, phase, mode,
            scope == MOUSE_COORDINATES_ONLY, uses_top1_loss(metrics), uses_think_loss(metrics))


def training_objective_status_lines(metrics: Mapping[str, Any], *, loss: Any) -> tuple[str, ...]:
    weighting = metrics.get("loss_weighting")
    if weighting not in LOSS_WEIGHTING_LABELS.values():
        return ()
    value, raw = _finite_metric(loss), _finite_metric(metrics.get("unweighted_loss"))
    label = "加权目标" if weighting == "inverse_frequency" else "普通CE目标"
    objective = "-" if value is None else f"{value:.4f}"
    raw_text = "-" if raw is None else f"{raw:.4f}"
    if uses_think_loss(metrics):
        return (f"训练损失（CE＋思考）：{objective}；普通CE：{raw_text}",
                "首词：鼓励 ×4 · 抑制双路径＋负项 ×1 · 正文、动作和结束符 ×1")
    if uses_top1_loss(metrics):
        penalty = _finite_metric(metrics.get("wrong_top1_penalty"))
        term = "-" if penalty is None else f"{penalty:.4f}"
        return (f"训练损失：{objective}；普通CE：{raw_text}；错误 Top-1 惩罚：{term}",)
    mass = _finite_metric(metrics.get("supervised_weight_mass"))
    window = _finite_metric(metrics.get("gradient_accumulation_weight_mass"))
    return (
        "损失口径：" + training_loss_weighting_label_for_value(weighting),
        f"{label}：{objective}；未加权CE（同mask）：{raw_text}",
        f"监督权重质量：本批{'-' if mass is None else format(mass, '.6g')} / 整窗预览{'-' if window is None else format(window, '.6g')}",
    )


def training_decision_sample_count(summary: Any) -> int:
    """Use effective derived decisions, never raw observation counts."""
    value = getattr(summary, "decision_sample_count", getattr(summary, "included_turn_count", 0))
    return _metric_integer(value) or 0


class TokenLossEma:
    """Display-only UNWEIGHTED CE EMA in valid supervised-token time.

    Logs contain batch sums, not individual token losses. Each batch is
    approximated by constant unweighted CE over its token interval. Decaying
    numerator AND denominator removes startup bias and makes splitting a
    constant-loss batch invariant. Inverse-frequency TRAINING weights never
    enter this display. Nothing changes the model, raw metrics or gradients.
    """

    def __init__(self, *, half_life_tokens: int = LOSS_TREND_HALF_LIFE_TOKENS):
        if type(half_life_tokens) is not int or half_life_tokens <= 0:
            raise ValueError("EMA half life must be a positive integer number of supervised tokens")
        self.half_life_tokens = half_life_tokens
        self.reset()

    def reset(self) -> None:
        self._total = self._mass = 0.
        self._tokens = 0
        self._run_id = None
        self._policy = None
        self._has_policy = False

    def update(self, step: int, loss: float, metrics: Mapping[str, Any]) -> tuple[int, float, int] | None:
        current_run = metrics.get("training_run_id")
        policy = training_loss_definition(metrics)
        if ((current_run is not None and self._run_id is not None and current_run != self._run_id)
                or (self._has_policy and policy != self._policy)):
            self.reset()
        self._policy, self._has_policy = policy, True
        if current_run is not None:
            self._run_id = current_run
        count = _metric_integer(metrics.get("supervised_token_count"), positive=True)
        if count is None or metrics.get("loss_skipped"):
            return None
        mass = float(count)
        if "loss_token_sum" in metrics:
            value = _finite_metric(metrics["loss_token_sum"])
        elif "unweighted_loss" in metrics:
            value = _finite_metric(metrics["unweighted_loss"])
            if value is not None:
                value *= count
        elif metrics.get("loss_weighting") in (None, "uniform") and not (uses_top1_loss(metrics) or uses_think_loss(metrics)):
            value = _finite_metric(loss)
            if value is not None:
                value *= count
        else:
            # A weighted objective is NOT an unweighted CE measurement.
            # Leave a gap rather than silently relabel it as equal-token loss.
            return None
        if value is None or not math.isfinite(value):
            return None
        exponent = -math.log(2.) * count / self.half_life_tokens
        alpha = -math.expm1(exponent)
        decay = math.exp(exponent)
        factor = alpha / count
        total = decay*self._total + factor*value
        mass_total = decay*self._mass + factor*mass
        if not math.isfinite(total) or not math.isfinite(mass_total) or mass_total <= 0:
            return None
        mean = total/mass_total
        if not math.isfinite(mean):
            return None
        self._total, self._mass = total, mass_total
        self._tokens += count
        return step, mean, self._tokens


def training_token_weighted_loss_trend(
    records: Sequence[tuple[int, float, Mapping[str, Any]]], *,
    half_life_tokens: int = LOSS_TREND_HALF_LIFE_TOKENS,
) -> tuple[tuple[int, float, int], ...]:
    """Return causal EMA points; third field counts valid tokens in this phase."""
    ema = TokenLossEma(half_life_tokens=half_life_tokens)
    result = []
    for step, loss, metrics in records:
        point = ema.update(step, loss, metrics)
        if point is not None:
            result.append(point)
    return tuple(result)


def training_phase_markers(
    records: Sequence[tuple[int, float, Mapping[str, Any]]],
) -> tuple[tuple[int, str], ...]:
    """Mark B/G and explicit loss-policy changes on the same global axis."""
    markers, previous = [], None
    for step, _loss, metrics in records:
        # Actual short-tail B is not a configuration change. Only the explicit
        # configured field can establish the phase width reliably.
        batch = _metric_integer(metrics.get("configured_micro_batch_size"), positive=True)
        accumulation = _metric_integer(metrics.get("gradient_accumulation_steps"), positive=True)
        if batch is None or accumulation is None:
            continue
        policy = training_loss_policy(metrics)
        current = (batch, accumulation, training_loss_definition(metrics))
        if current != previous:
            phase_start = _metric_integer(metrics.get("phase_start_global_step"))
            # An explicit start is the count before the first phase microstep.
            # A missing/invalid historical marker is represented by this row,
            # never by dividing the old step by a newly selected batch size.
            marker_step = phase_start+1 if phase_start is not None and phase_start < step else step
            label = f"B{batch}/G{accumulation}"
            if metrics.get("supervision_scope") == MOUSE_COORDINATES_ONLY:
                label += " · 仅坐标"
            elif policy is not None:
                label += " · 起始开" if policy else " · 起始关"
            if uses_top1_loss(metrics):
                label += " · CE+惩罚"
            elif uses_think_loss(metrics):
                label += " · CE+思考"
            elif metrics.get("loss_weighting") in LOSS_WEIGHTING_LABELS.values():
                label += " · 逆频率" if metrics["loss_weighting"] == "inverse_frequency" else " · CE"
            markers.append((marker_step, label))
        previous = current
    return tuple(markers)


def training_cache_status_lines(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    """Keep host cache records separate from device memory-chart rows."""
    if metrics.get("cache_backend") == "cpu_authoritative_layer_streaming":
        def mib(field):
            try:
                value = float(metrics[field])
            except (KeyError, TypeError, ValueError):
                return "-"
            return f"{value / 1024**2:.1f}" if math.isfinite(value) and value >= 0 else "-"
        layers = _format_int_field(metrics.get(
            "cache_gpu_resident_layer_capacity", metrics.get("max_resident_layers"))) or "-"

        def tokens(value):
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                return "-"
            return str(int(value)) if math.isfinite(value) and value >= 0 and value.is_integer() else "-"

        # Local seq_len omits a reusable prefix. Never present it as the full
        # context when older streaming metrics lack the new logical length.
        complete = tokens(metrics.get("logical_input_tokens_max"))
        suffix = tokens(metrics.get("cache_train_suffix_tokens", metrics.get("seq_len")))
        return (
            f"缓存后端：CPU主存/按层载入 R={layers}",
            f"完整序列/本步后缀：{complete} / {suffix} 词元",
            f"GPU层缓存：数值{mib('cache_gpu_value_arena_bytes')} / 梯度{mib('cache_gpu_gradient_arena_bytes')} MiB",
            f"CPU缓存：数值{mib('cache_cpu_value_bytes')} / 反馈{mib('cache_cpu_gradient_bytes')} MiB",
        )
    # Existing recorded runs retain their actual historical block diagnostics.
    full = metrics.get("full_batch_nonpad_tokens", metrics.get("full_batch_seq_len", "-"))
    return (
        f"KV 缓存：启用={metrics.get('continuous_cache_enabled', '-')} 重放={metrics.get('continuous_cache_prefix_replayed', '-')}",
        f"缓存 Token：基础={metrics.get('cache_base_seq_len', '-')} 后缀={metrics.get('cache_train_suffix_tokens', '-')} 完整={full}",
        f"历史KV块：工作块={metrics.get('cache_working_kv_blocks', '-')} 每块 Token={metrics.get('continuous_cache_block_size_tokens', '-')}",
    )


def training_history_prefix_status_lines(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    """Do not relabel the historical full-input metric as history-only."""
    if metrics.get("context_budget_kind") != "history_prefix":
        return ()

    def tokens(key, *, positive=False):
        value = _metric_integer(metrics.get(key), positive=positive)
        return str(value) if value is not None else "-"

    return (
        f"历史前缀/上限：{tokens('history_prefix_tokens_max')} / {tokens('max_history_prefix_tokens', positive=True)} 词元",
        "历史预算逐样本校验；当前画面/本次预测另计，总输入仍受模型位置上限限制",
        f"完整输入/模型位置限：{tokens('logical_input_tokens_max')} / {tokens('model_max_position_embeddings', positive=True)} 词元",
    )


def training_streaming_status_summary_lines(
    metrics: Mapping[str, Any], *, step: Any, latest_full_save: Any = "-", warning: Any = "",
) -> tuple[str, ...]:
    """Ten short rows keep live essentials above scrollable diagnostic details."""

    def compact(value, columns=40):
        text = " ".join(str(value or "-").split())
        widths = [2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text]
        if sum(widths) <= columns:
            return text
        kept, used = [], 0
        for char, width in zip(text, widths, strict=True):
            if used+width > columns-2:
                break
            kept.append(char)
            used += width
        return "".join(kept)+"…"

    def basename(value, columns):
        name = str(value or "-").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        return compact(name, columns)

    cache = training_cache_status_lines(dict(metrics, cache_backend="cpu_authoritative_layer_streaming"))
    accumulation = training_accumulation_status_line(metrics).replace(
        "累积：", "累积").replace("；本步参数更新：", "；更新：")
    save_text = str(latest_full_save or "-")
    save_fields = dict(part.split("=", 1) for part in save_text.split() if "=" in part)
    if "步数" in save_fields:
        save_text = f"第{save_fields['步数']}步 校验={save_fields.get('校验', '-')}"
    else:
        save_text = basename(save_text, 24)
    total = _format_seconds_field(metrics.get("step_seconds")) or "-"
    train = _format_seconds_field(metrics.get("train_step_seconds")) or "-"
    rows = (
        f"微步：{step}；{accumulation}",
        cache[0].removeprefix("缓存后端：")+f"；批量={metrics.get('batch_size', '-')}",
        cache[1],
        cache[2].replace("GPU层缓存：数值", "GPU数值/梯度：").replace(" / 梯度", " / "),
        cache[3].replace("CPU缓存：数值", "CPU数值/反馈：").replace(" / 反馈", " / "),
        f"本步流程(不含保存)：{total} 训练={train}",
        f"会话：{basename(metrics.get('session_id'), 12)}；轮内{metrics.get('epoch_position', '-')}/{metrics.get('epoch_steps', '-')}",
        f"最近检查点：{basename(metrics.get('checkpoint_path'), 24)}",
        f"最近完整保存：{save_text}",
        f"告警：{warning}" if warning else "↓ 滚动查看策略、计时和完整状态",
    )
    if metrics.get("progress_format") == "sample_cursor":
        progress = training_execution_progress_lines(metrics, step=step)
        configured = _metric_integer(metrics.get("configured_micro_batch_size"), positive=True)
        accumulation_steps = _metric_integer(metrics.get("gradient_accumulation_steps"), positive=True)
        layers = metrics.get("cache_gpu_resident_layer_capacity", metrics.get("max_resident_layers", "-"))
        position = metrics.get("gradient_accumulation_position", "-")
        scale = metrics.get("gradient_accumulation_scale", "-")
        prefix = training_history_prefix_status_lines(metrics)
        rows = (
            progress[0],
            f"B={configured or '-'} / G={accumulation_steps or '-'} / R={layers}；本窗{position}/{scale}",
            progress[2], prefix[0] if prefix else cache[1],
            rows[3], rows[4], rows[5],
            training_window_loss_status_line(metrics),
            f"最近完整保存：{save_text}",
            f"告警：{warning}" if warning else "↓ 滚动查看阶段、缓存和完整状态",
        )
    return tuple(compact(row) for row in rows)


def training_streaming_memory_detail_lines(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    """Explain sampled storage scopes without adding rows to the live summary."""

    def memory(value, *, unit=1024**3, decimals=3):
        if isinstance(value, bool):
            return "-"
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return "-"
        return f"{value/unit:.{decimals}f}" if math.isfinite(value) and value >= 0 else "-"

    storage = metrics.get("checkpoint_activation_storage")
    if storage == "cpu":
        checkpoint = "检查点段输入：CPU普通可分页（仅段输入；重算张量仍用GPU）"
    elif storage == "gpu":
        checkpoint = "检查点段输入：GPU（仅段输入位置，不代表全部激活）"
    else:
        checkpoint = "检查点段输入：-（未记录位置，不推断全部激活存储）"
    allocator = metrics.get("cuda_device_allocator")
    stats = allocator.get("stats") if isinstance(allocator, Mapping) and allocator.get("status") == "ok" else None
    stats = stats if isinstance(stats, Mapping) else {}
    allocated = memory(metrics.get("cuda_allocated_bytes"))
    active = memory(stats.get("active_bytes.all.current"))
    reserved = memory(metrics.get("cuda_reserved_bytes"))
    before = memory(metrics.get("cuda_reserved_before_window_release"))
    after = memory(metrics.get("cuda_reserved_after_window_release"))
    trim = "-" if before == after == "-" else f"{before} → {after} GiB"

    def bank(value_field, gradient_field):
        value = memory(metrics.get(value_field), unit=1024**2, decimals=1)
        gradient = memory(metrics.get(gradient_field), unit=1024**2, decimals=1)
        return f"{value} / {gradient} MiB"

    return (
        checkpoint,
        f"GPU allocated / active / reserved：{allocated} / {active} / {reserved} GiB（PyTorch）",
        f"窗末idle trim预留：{trim}（仅闲置块；固定arena保留）",
        "CPU底稿步末数值/反馈："+bank("cache_cpu_value_bytes", "cache_cpu_gradient_bytes")+"（张量容量，非RSS）",
        "CPU底稿逆传入口数值/反馈："+bank("cache_cpu_value_bytes_at_vjp", "cache_cpu_gradient_bytes_at_vjp")+"（入口快照，非峰值）",
    )


def _metrics_payload_has_profile_stage_seconds(payload: Mapping[str, Any]) -> bool:
    """判断一条指标记录是否包含可展示的阶段耗时。"""

    # ------------------------------- 逐级读取指标对象 -------------------------------

    # metrics/profile 两级都必须是对象，损坏 JSONL 记录不能触发属性异常。
    metrics = payload.get("metrics", {})

    # metrics 类型非法时直接使用空 profile。
    profile = metrics.get("profile", {}) if isinstance(metrics, Mapping) else {}

    # profile 类型非法时直接使用空阶段映射。
    stage_seconds = (
        profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
    )

    # ------------------------------- 返回可用性 -------------------------------

    # 只有非空 Mapping 才能作为 Profile 阶段数据使用。
    return isinstance(stage_seconds, Mapping) and bool(stage_seconds)


def _format_int_field(value: Any) -> str:
    """把可选表单值规范为整数文本，非法值保留原文。"""

    # ------------------------------- 处理空输入 -------------------------------

    # None/空输入在界面中保持空白。
    if value is None or value == "":
        return ""

    # ------------------------------- 格式化整数 -------------------------------

    try:
        # 正常数字统一使用无小数整数文本。
        return str(int(value))
    except (TypeError, ValueError):
        # 非法配置仍显示原值，真正启动训练时由 CLI 校验给出明确错误。
        return str(value)


def _format_seconds_field(value: Any) -> str:
    """把可选耗时值格式化为固定两位小数的秒数文本。"""

    # ------------------------------- 处理空输入 -------------------------------

    # 缺失耗时不显示占位单位。
    if value is None or value == "":
        return ""

    # ------------------------------- 格式化秒数 -------------------------------

    try:
        # 状态框保留两位小数，避免逐步日志造成文本宽度剧烈波动。
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        # 旧版或损坏字段保留原文，界面重绘不能因此中断。
        return str(value)


def default_training_output_dir() -> Path:
    """返回适合当前 Windows 工作站的默认训练输出目录。"""

    # The exact same path policy is used by the CLI and desktop.
    return shared_training_output_dir()


def _compact_training_artifact_line(line: str) -> str:
    """从检查点机器标签中提取状态栏需要的少量字段。"""

    # ------------------------------- 拆分机器标签 -------------------------------

    # 机器日志以 key:value 逗号字段输出；客户端只保留人工需要的保存进度。
    payload = line.split("=", 1)[1] if "=" in line else line

    # fields 保存解析出的机器字段，后出现的同名字段覆盖旧值。
    fields: dict[str, str] = {}

    # ------------------------------- 解析逗号字段 -------------------------------

    # 忽略没有冒号的装饰字段，避免错误拆分 Windows 路径或普通说明文本。
    for part in payload.split(","):
        # 没有 key:value 结构的片段不参与状态摘要。
        if ":" not in part:
            continue

        # 只在首个冒号处分割，保留值内可能存在的冒号。
        key, value = part.split(":", 1)

        # 去除日志排版空格后写入字段表。
        fields[key.strip()] = value.strip()

    # ------------------------------- 读取展示字段 -------------------------------

    # 缺失字段使用短横线，兼容旧版本机器标签。
    step = fields.get("step", "-")

    # epoch 是已经完成的轮次位置。
    epoch = fields.get("epoch", "-")

    # epoch_step 是当前轮内真实 Batch Step。
    epoch_step = fields.get("epoch_step", "-")

    # verified 是产物校验结果。
    verified = fields.get("verified", "-")

    # ------------------------------- 返回紧凑摘要 -------------------------------

    # 状态栏只展示人工排查恢复位置所需的四个字段。
    return f"步数={step} 轮次={epoch} 轮内步数={epoch_step} 校验={verified}"


def training_start_new_data_phase_for_action(
    requested: bool, *, is_continue: bool = False,
) -> bool:
    """Only an explicit Start action can consume the one-shot phase choice."""
    if not isinstance(requested, bool) or not isinstance(is_continue, bool):
        raise ValueError("衔接新阶段必须使用明确的布尔开关")
    return requested and not is_continue


def training_start_tokens_prefill(
    model_path: str | Path, *, requested: bool, explicit: bool,
) -> bool:
    """Read one small display-only field; the launch preflight verifies the artifact.

    A deliberate checkbox/app-argument choice wins over checkpoint defaults.
    This helper never imports the training CLI/model stack or loads tensor data.
    """
    if type(requested) is not bool or type(explicit) is not bool:
        raise ValueError("训练起始标签必须使用明确的布尔开关")
    if explicit:
        return requested
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "guipilot_production_manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return TRAINING_DEFAULTS.train_start_tokens
    if not isinstance(payload, dict) or not isinstance(payload.get("training_state", {}), dict):
        raise ValueError("模型检查点的训练起始标签配置无效")
    saved = payload.get("training_state", {}).get("train_start_tokens", TRAINING_DEFAULTS.train_start_tokens)
    if type(saved) is not bool:
        raise ValueError("模型检查点的训练起始标签必须为布尔值")
    return saved


def training_supervision_prefill(model_path: str | Path) -> str:
    source = resolve_gui_path(resolved_form_value(str(model_path), "model_path"))
    try:
        payload = json.loads((source / "guipilot_production_manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return resolve_supervision_scope(train_start_tokens=TRAINING_DEFAULTS.train_start_tokens)
    if not isinstance(payload, dict) or not isinstance(payload.get("training_state", {}), dict):
        raise ValueError("模型检查点的监督范围无效")
    return saved_supervision_scope(payload.get("training_state", {}))


def training_subprocess_log_path(
    output_dir: str | Path, *, start_new_data_phase: bool = False,
) -> Path:
    """Keep a new phase's launch log outside its strictly empty output."""
    output = resolve_gui_path(output_dir)
    if training_start_new_data_phase_for_action(start_new_data_phase):
        # A fresh per-launch name plus exclusive creation in the reader never
        # appends to or overwrites a previous attempt or an unknown user file.
        return output.parent / f"{output.name}.training-subprocess-{uuid.uuid4().hex}.log"
    return output / "training-subprocess.log"


def build_training_launch_preflight_command(argv: Sequence[str]) -> list[str]:
    """Validate in a short child, never by importing the CLI into Tk."""
    if len(argv) < 3 or tuple(argv[1:3]) != ("-m", TRAINING_MODULE):
        raise ValueError("训练启动命令不是受支持的生产入口")
    return [str(argv[0]), "-m", "guipilot.training.launch_preflight", *map(str, argv[3:])]


def training_launch_preflight_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """GPU hiding applies only to the preflight child, not the real worker."""
    env = training_runtime_environment(environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def build_production_training_command(
    *,
    prediction_window_ms: int | None = None,
    session_dirs: Sequence[Path],
    model_path: str,
    output_dir: Path,
    target_epochs: str,
    max_context_tokens: str | None = None,
    max_resident_layers: str,
    pinned_frozen_parameter_gb: str,
    micro_batch_size: str,
    full_save_interval_steps: str | None = None,
    full_save_interval_windows: str | None = None,
    learning_rate: str,
    lora_rank: str = str(TRAINING_DEFAULTS.lora_rank),
    gradient_accumulation_steps: str = str(TRAINING_DEFAULTS.gradient_accumulation_steps),
    debug_profile: bool = False,
    profile_steps: str = str(TRAINING_DEFAULTS.profile_steps),
    max_steps: str = str(TRAINING_DEFAULTS.max_steps),
    shared_mlp_lora_rank: str = str(TRAINING_DEFAULTS.shared_mlp_lora_rank),
    expert_lora_rank: str = str(TRAINING_DEFAULTS.expert_lora_rank),
    dense_mlp_lora_rank: str = str(TRAINING_DEFAULTS.dense_mlp_lora_rank),
    head_lora_rank: str = str(TRAINING_DEFAULTS.head_lora_rank),
    native_vision_checkpointing: bool = TRAINING_DEFAULTS.native_vision_checkpointing,
    frozen_compute: str = "mxfp8",
    max_history_prefix_tokens: str | None = None,
    start_new_data_phase: bool = False,
    train_start_tokens: bool = TRAINING_DEFAULTS.train_start_tokens,
    supervision_scope: str | None = None,
    loss_weighting: str = TRAINING_DEFAULTS.loss_weighting,
    training_mode: str = TRAINING_DEFAULTS.training_mode,
    training_operation: str = "start",
    inherit_optimizer: bool = TRAINING_DEFAULTS.inherit_optimizer,
    action_representation: str = GUI_TOKENS_V1,
    restart_source_checkpoint: str | Path | None = None,
    restart_source_sha256: str | None = None,
) -> tuple[list[str], Path]:
    """构造 GUI 启动生产训练进程所需的参数列表和指标文件路径。"""

    # ------------------------------- 校验数据源并确定指标路径 -------------------------------

    # 生产训练至少需要一个 session；其余字符串参数由统一训练 CLI 做强类型和跨字段校验。
    if not session_dirs:
        raise ValueError("至少选择一个 session 目录")
    representation = normalize_action_representation(action_representation)
    if representation == NATIVE_TEXT_V1 and (
            loss_weighting != "uniform" or training_mode != "joint"
            or resolve_supervision_scope(supervision_scope, train_start_tokens=train_start_tokens)
            not in NATIVE_SUPERVISION_LABELS):
        raise ValueError("原生分词只支持联合训练，不使用逆词频加权；监督范围请选择全样本或仅训练坐标")
    if full_save_interval_steps is not None and full_save_interval_windows is not None:
        raise ValueError("窗口保存间隔不能与旧微步保存间隔同时指定")
    if type(train_start_tokens) is not bool:
        raise ValueError("训练起始标签必须使用明确的布尔开关")
    training_loss_weighting_label_for_value(loss_weighting)
    normalize_training_mode(training_mode)
    if training_operation not in ("start", "continue") or type(inherit_optimizer) is not bool:
        raise ValueError("请明确选择开始/继续和是否继承优化器")
    legacy = "" if max_context_tokens is None else str(max_context_tokens).strip()
    current = "" if max_history_prefix_tokens is None else str(max_history_prefix_tokens).strip()
    if legacy and current and int(legacy) != int(current):
        raise ValueError("conflicting history-prefix and legacy context limits")
    prefix_limit = resolved_form_value(current or legacy, "max_history_prefix_tokens")
    output_dir = resolve_gui_path(output_dir)
    source_model = resolve_gui_path(resolved_form_value(model_path, "model_path"))
    session_dirs = tuple(resolve_gui_path(path) for path in session_dirs)
    if (restart_source_checkpoint is None) != (restart_source_sha256 is None):
        raise ValueError("同目录开启新数据阶段需要明确的检查点和校验值")
    confirmed_source = None
    if restart_source_checkpoint is not None:
        confirmed_source = resolve_gui_path(restart_source_checkpoint)
        if training_operation != "continue" or confirmed_source != source_model or confirmed_source.parent != output_dir:
            raise ValueError("同目录开启新数据阶段只允许使用当前输出目录内已确认的检查点")
        if (not isinstance(restart_source_sha256, str) or len(restart_source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in restart_source_sha256)):
            raise ValueError("同目录开启新数据阶段需要有效的检查点校验值")
    start_new_data_phase = training_start_new_data_phase_for_action(start_new_data_phase)
    if start_new_data_phase:
        raise ValueError("新阶段选项已移除；请选择开始/继续及独立优化器继承开关")

    # metrics_path 固定落在训练输出目录，GUI 和训练进程因此读取同一个 JSONL。
    metrics_path = output_dir / "qwen-production-session-metrics.jsonl"

    # ------------------------------- Python 模块入口 -------------------------------

    # argv 直接交给 subprocess，不经过 shell 拼接，Windows 路径中的空格不会被二次解析。
    argv = [
        # sys.executable 保证训练进程使用当前 GUI 所在的同一 Python 环境。
        sys.executable,
        # -m 通过已安装的 guipilot 包启动生产训练入口。
        "-m",
        TRAINING_MODULE,
    ]

    # ------------------------------- 模型与输出路径 -------------------------------

    # 模型目录和产物目录由训练页面表单提供。
    argv.extend(
        [
            # model_path 指向本地 Qwen 模型目录。
            "--model-path",
            str(source_model),
            # output_dir 保存检查点、配置和最终恢复产物。
            "--output-dir",
            str(output_dir),
        ]
    )


    # ------------------------------- 训练长度与上下文 -------------------------------

    # The prefix cap is independent of current-image/target token counts.
    argv.extend(
        [
            # target_epochs 是目标总轮次，不是本进程新增轮次。
            "--target-epochs",
            resolved_form_value(target_epochs, "target_epochs"),
            # Every row's complete logical history must fit this budget.
            "--max-history-prefix-tokens",
            prefix_limit,
        ]
    )

    # ------------------------------- 参数常驻与 Cache 容量 -------------------------------

    # 以下容量参数控制冻结主干流式传输和连续上下文 Cache。
    argv.extend(
        [
            # 同一 R 控制最大常驻层数与重算段宽；实际字节数由模型层决定。
            "--max-resident-layers",
            resolved_form_value(max_resident_layers, "max_resident_layers"),
            # pinned_frozen_parameter_gb 限制冻结参数使用的锁页主机内存。
            "--pinned-frozen-parameter-gb",
            resolved_form_value(pinned_frozen_parameter_gb, "pinned_frozen_parameter_gb"),
        ]
    )

    # ------------------------------- Batch 与重计算调度 -------------------------------

    # Batch、梯度累积和重计算参数共同决定单次更新的有效批量与显存压力。
    argv.extend(
        [
            # micro_batch_size 是每个真实训练 Step 的样本行数上限。
            "--micro-batch-size",
            resolved_form_value(micro_batch_size, "micro_batch_size"),
            # gradient_accumulation_steps 是每次参数更新前累积的真实 Step 数。
            "--gradient-accumulation-steps",
            resolved_form_value(gradient_accumulation_steps, "gradient_accumulation_steps"),
        ]
    )

    # ------------------------------- LoRA 与优化器 -------------------------------

    # 采样策略固定为关键决策帧，不再由界面传递旧的 all/keyframes 分支。
    argv.extend(
        [
            # lora_rank 决定 Qwen Adapter 的低秩维度。
            "--lora-rank",
            resolved_form_value(lora_rank, "lora_rank"),
            # learning_rate 是生产 CPU AdamW 使用的基础学习率。
            "--learning-rate",
            resolved_form_value(learning_rate, "learning_rate"),
        ]
    )

    # ------------------------------- 检查点与指标输出 -------------------------------

    # The interactive form always uses effective windows. Keep the legacy
    # argument available to callers that explicitly build an old command.
    save_flag, save_value = (("full_save_interval_steps", full_save_interval_steps)
                             if full_save_interval_steps is not None else
                             ("full_save_interval_windows", full_save_interval_windows))
    argv.extend(
        [
            "--" + save_flag.replace("_", "-"),
            resolved_form_value(save_value, save_flag),
            # 当前 GUI 生产入口固定使用 CUDA 设备。
            "--device",
            "cuda",
            # metrics_path 供训练进程逐 Step 追加，GUI 只读尾部更新图表。
            "--metrics-jsonl",
            str(metrics_path),
        ]
    )

    # ------------------------------- 训练步数策略 -------------------------------

    # max-steps=0 表示不额外截断，由 target_epochs 和恢复位置决定剩余训练长度。
    argv.extend(
        [
            "--max-steps",
            resolved_form_value(max_steps, "max_steps"),
        ]
    )

    for flag, value, field_name in (
        ("--shared-mlp-lora-rank", shared_mlp_lora_rank, "shared_mlp_lora_rank"),
        ("--expert-lora-rank", expert_lora_rank, "expert_lora_rank"),
        ("--dense-mlp-lora-rank", dense_mlp_lora_rank, "dense_mlp_lora_rank"),
        ("--head-lora-rank", head_lora_rank, "head_lora_rank"),
    ):
        argv.extend((flag, resolved_form_value(value, field_name)))
    argv.append("--native-vision-checkpointing" if native_vision_checkpointing
                else "--no-native-vision-checkpointing")
    if frozen_compute not in FROZEN_COMPUTE_LABELS:
        raise ValueError("未知的冻结矩阵计算模式")
    argv.extend(("--frozen-compute", frozen_compute))
    if supervision_scope is None:
        argv.append("--train-start-tokens" if train_start_tokens else "--no-train-start-tokens")
    else:
        argv.extend(("--supervision-scope", normalize_supervision_scope(supervision_scope)))
    argv.extend(("--loss-weighting", loss_weighting))
    argv.extend(("--training-mode", training_mode))
    argv.extend(("--action-representation", representation))
    if prediction_window_ms is not None:
        from guipilot.window_policy import validate_prediction_window
        if representation != NATIVE_TEXT_V1:
            raise ValueError("预测窗口只适用于原生词表")
        argv.extend(("--prediction-window-ms", str(validate_prediction_window(prediction_window_ms))))
    argv.extend(("--training-operation", training_operation))
    argv.append("--inherit-optimizer" if inherit_optimizer else "--no-inherit-optimizer")
    if confirmed_source is not None:
        assert restart_source_sha256 is not None
        argv.extend(("--restart-data-phase", "--restart-source-checkpoint", str(confirmed_source),
                     "--restart-source-sha256", restart_source_sha256))

    # ------------------------------- 可选调试计时 -------------------------------

    # 调试计时只在用户显式开启时传入，默认训练日志保持简洁。
    if debug_profile:
        argv.extend(
            [
                # --debug-profile 开启训练阶段计时与 CUDA 进程显存采样。
                "--debug-profile",
                # profile_steps 限制高开销阶段明细覆盖的起始 Step 数。
                "--profile-steps",
                resolved_form_value(profile_steps, "profile_steps"),
            ]
        )

    # ------------------------------- 追加训练会话 -------------------------------

    # 每个目录使用独立 --session-dir，保持用户在界面中的选择顺序。
    for session_dir in session_dirs:
        argv.extend(
            [
                # 重复参数由 argparse 按出现顺序收集为多会话训练数据源。
                "--session-dir",
                str(session_dir),
            ]
        )

    # ------------------------------- 返回启动信息 -------------------------------

    # 同时返回指标文件位置，调用方无需再次按约定拼路径。
    return argv, metrics_path


def training_sequence_summary_cache_key(
    session_dirs: Sequence[Path],
    *, prediction_window_ms: int | None = None,
) -> tuple[object, ...]:
    """构造训练数据摘要缓存键；不读取 JSONL 内容。"""

    # ------------------------------- 固定摘要配置 -------------------------------

    # The fixed sampler contract still belongs to the cache identity; metadata
    # for an old all/keyframes plan must not be reused for decision spans.
    key_parts: list[object] = [tuple(sorted(current_sample_contract(
        prediction_window_ms=prediction_window_ms).items()))]

    # ------------------------------- 采集会话文件版本 -------------------------------

    # 每个 session 的元数据和时间轴版本共同决定摘要是否仍然有效。
    for session_dir in session_dirs:
        # resolve(strict=False) 规范相对路径，同时允许目录尚未创建。
        resolved_dir = Path(session_dir).resolve(strict=False)

        # 目录路径本身也是缓存身份的一部分。
        key_parts.append(str(resolved_dir))

        # session.json 决定会话元数据，steps.jsonl 决定训练时间轴。
        for file_name in ("session.json", "steps.jsonl", "events.jsonl"):
            # source_path 是当前需要纳入版本判断的实际文件。
            source_path = resolved_dir / file_name

            # stat 只读取文件元数据，不扫描大型 JSONL 内容。
            try:
                stat = source_path.stat()
            except OSError:
                # 缺失文件使用显式哨兵，后续文件创建后 key 会自然变化。
                key_parts.extend((file_name, -1, -1))
                continue

            # size 捕获追加，mtime_ns 捕获同尺寸覆盖；无需扫描大文件内容。
            key_parts.extend((file_name, int(stat.st_size), int(stat.st_mtime_ns)))

    # ------------------------------- 返回稳定缓存键 -------------------------------

    # tuple 可直接保存并与下一次请求做值比较。
    return tuple(key_parts)


def _read_text_tail_lines(path: str | Path, *, max_lines: int) -> tuple[str, ...]:
    """从 UTF-8 文本尾部读取最多 max_lines 条非空日志。"""

    # ------------------------------- 校验读取上限 -------------------------------

    # 非正上限明确表示不读取文件。
    if max_lines <= 0:
        return ()

    # ------------------------------- 初始化反向读取 -------------------------------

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

        # tell() 返回当前文件总字节数。
        position = handle.tell()

        # 多读一个换行边界，保证最后一行没有换行符时仍能完整取得 max_lines 行。
        while position > 0 and line_count <= max_lines:
            # 文件头不足一个 block 时只读取剩余字节。
            read_size = min(block_size, position)

            # position 指向本轮读取块的起点。
            position -= read_size

            # seek 后读取固定大小的原始字节。
            handle.seek(position)
            chunk = handle.read(read_size)

            # chunks 当前按“文件尾到文件头”的逆序保存。
            chunks.append(chunk)

            # 物理换行数量达到上限后无需继续向前读取。
            line_count += chunk.count(b"\n")

    # ------------------------------- 处理空文件 -------------------------------

    # 空文件没有可返回日志行。
    if not chunks:
        return ()

    # ------------------------------- 恢复顺序并规范文本 -------------------------------

    # errors=replace 保证单个损坏 UTF-8 字节不会让训练状态面板停止刷新。
    text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")

    # ------------------------------- 返回尾部非空行 -------------------------------

    # 只返回尾部非空行，避免界面被连续空白日志占满。
    return tuple(line for line in text.splitlines()[-max_lines:] if line.strip())
