"""训练页面使用的命令构造、日志解析和轻量指标聚合。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .constants import TRAINING_MODULE

if TYPE_CHECKING:
    from guipilot.data.session_training import SessionTrainingSummary


def inspect_session_training_sequence(
    session_dirs: Sequence[Path],
) -> SessionTrainingSummary:
    """延迟调用训练数据检查器，避免录制器启动时加载训练数据模块。"""

    # ------------------------------- 延迟加载数据检查器 -------------------------------

    # 训练数据摘要只在用户打开训练页后使用；模块顶层不加载完整 data/模型栈。
    from guipilot.data import inspect_session_training_sequence as inspect_sequence

    # ------------------------------- 检查训练序列 -------------------------------

    # session_dirs 保持 GUI 中的选择顺序，返回完整的会话边界和样本规模摘要。
    return inspect_sequence(session_dirs)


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

    # ------------------------------- 读取进程显存峰值 -------------------------------

    # 指标使用字节存储 CUDA 进程峰值；UI 图表统一转换为 GiB。
    process_peak = int(metrics.get("cuda_process_peak_used_bytes", 0) or 0) / 1024**3

    # ------------------------------- 过滤空指标 -------------------------------

    # 尚未产生 CUDA 指标时不创建 0 高度图表行。
    if process_peak <= 0:
        return []

    # ------------------------------- 构造图表行 -------------------------------

    # tuple 依次是显示名、GiB 数值和图表颜色。
    return [("训练进程显存峰值", process_peak, "#7F1D1D")]


def training_step_time_lines_from_metrics(
    metrics: Mapping[str, Any],
    *,
    max_profile_stages: int = 3,
    profile_sample_available: bool = False,
) -> tuple[str, ...]:
    """把单步耗时和最慢 Profile 阶段格式化为状态面板文本。"""

    # ------------------------------- 初始化输出 -------------------------------

    # lines 按状态框最终显示顺序累积单步总耗时和 profile 慢阶段。
    lines: list[str] = []

    # ------------------------------- 单步总耗时 -------------------------------

    # 两个字段允许旧 metrics 缺省；格式化失败时保留原始文本供排查。
    step_seconds = _format_seconds_field(metrics.get("step_seconds"))
    train_step_seconds = _format_seconds_field(metrics.get("train_step_seconds"))

    # 任一耗时存在时才添加单步摘要行。
    if step_seconds or train_step_seconds:
        lines.append(
            f"单步耗时：总计={step_seconds or '-'} 训练={train_step_seconds or '-'}"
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
        ranked = sorted(
            ((str(name), float(value)) for name, value in stage_seconds.items()),
            key=lambda item: item[1],
            reverse=True,
        )

        # top 是全部阶段中最慢的前 max_profile_stages 项。
        top = ", ".join(
            f"{name}={value:.2f}s" for name, value in ranked[:max_profile_stages]
        )

        # 非空摘要追加到状态面板。
        if top:
            lines.append(f"最慢阶段：{top}")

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
            lines.append(f"最慢层阶段：{layer_top}")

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
        f"计时摘要：记录={int(summary.get('record_count', 0) or 0)} 已分析={profile_count}",
    ]

    # 没有 Profile 记录时只返回计数，不生成空的阶段列表。
    if profile_count <= 0:
        return tuple(lines)

    # ------------------------------- 输出阶段组瓶颈 -------------------------------

    # stage_group_top 聚合同类阶段，例如数据、Cache 和主干计算。
    for item in tuple(summary.get("stage_group_top", ()))[:max_profile_stages]:
        # 每行同时展示累计、平均和单次最大耗时。
        lines.append(
            "阶段组："
            f"{item['name']} total={float(item['total_seconds']):.2f}s "
            f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
        )

    # ------------------------------- 输出具体阶段瓶颈 -------------------------------

    # stage_top 保留具体 Profile Stage 名称，便于直接定位代码阶段。
    for item in tuple(summary.get("stage_top", ()))[:max_profile_stages]:
        # 具体阶段使用与阶段组相同的统计口径。
        lines.append(
            "阶段瓶颈："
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

    # ------------------------------- 优先独立数据盘 -------------------------------

    # 用户机器存在 D 盘时把大型训练产物放到独立数据盘。
    d_root = Path("D:/")

    # D 盘可用时使用固定产品目录，避免占满系统盘。
    if d_root.exists():
        return d_root / "openpilot-like-gui-train" / "production-session"

    # ------------------------------- 回退项目输出目录 -------------------------------

    # 其它环境回退项目内 outputs，保证路径始终可由训练入口创建。
    return Path("outputs") / "train" / "production-session"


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
    """构造 GUI 启动生产训练进程所需的参数列表和指标文件路径。"""

    # ------------------------------- 校验数据源并确定指标路径 -------------------------------

    # 生产训练至少需要一个 session；其余字符串参数由统一训练 CLI 做强类型和跨字段校验。
    if not session_dirs:
        raise ValueError("至少选择一个 session 目录")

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
            str(model_path),
            # output_dir 保存检查点、配置和最终恢复产物。
            "--output-dir",
            str(output_dir),
        ]
    )

    # ------------------------------- 训练长度与上下文 -------------------------------

    # target_epochs 和 max_context_tokens 共同限定训练计划与单样本长度。
    argv.extend(
        [
            # target_epochs 是目标总轮次，不是本进程新增轮次。
            "--target-epochs",
            str(target_epochs),
            # max_context_tokens 是完整历史、当前上下文和 Target 的最大 Token 数。
            "--max-context-tokens",
            str(max_context_tokens),
        ]
    )

    # ------------------------------- 参数常驻与 Cache 容量 -------------------------------

    # 以下容量参数控制冻结主干流式传输和连续上下文 Cache。
    argv.extend(
        [
            # max_resident_parameter_gb 限制 GPU 同时常驻的冻结主干参数。
            "--max-resident-parameter-gb",
            str(max_resident_parameter_gb),
            # pinned_frozen_parameter_gb 限制冻结参数使用的锁页主机内存。
            "--pinned-frozen-parameter-gb",
            str(pinned_frozen_parameter_gb),
            # continuous_cache_block_size_tokens 固定 KV Block 的 Token 粒度。
            "--continuous-cache-block-size-tokens",
            str(continuous_cache_block_size_tokens),
        ]
    )

    # ------------------------------- Batch 与重计算调度 -------------------------------

    # Batch、梯度累积和重计算参数共同决定单次更新的有效批量与显存压力。
    argv.extend(
        [
            # micro_batch_size 是每个真实训练 Step 的样本行数上限。
            "--micro-batch-size",
            str(micro_batch_size),
            # gradient_accumulation_steps 是每次参数更新前累积的真实 Step 数。
            "--gradient-accumulation-steps",
            str(gradient_accumulation_steps),
            # checkpoint_recompute_layers 控制一次重计算覆盖的 Decoder Layer 数。
            "--checkpoint-recompute-layers",
            str(checkpoint_recompute_layers),
        ]
    )

    # ------------------------------- LoRA 与监督策略 -------------------------------

    # LoRA、监督样本口径和优化器学习率由训练页面显式传入。
    argv.extend(
        [
            # lora_rank 决定 Qwen Adapter 的低秩维度。
            "--lora-rank",
            str(lora_rank),
            # supervision_policy 决定哪些已录制 Turn 参与 Loss。
            "--supervision-policy",
            str(supervision_policy),
            # learning_rate 是生产 CPU AdamW 使用的基础学习率。
            "--learning-rate",
            str(learning_rate),
        ]
    )

    # ------------------------------- 检查点与指标输出 -------------------------------

    # 保存间隔、设备和指标文件构成 GUI 监控与恢复协议。
    argv.extend(
        [
            # full_save_interval_steps 为 0 时只在训练正常终点保存最终恢复状态。
            "--full-save-interval-steps",
            str(full_save_interval_steps),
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
            "0",
        ]
    )

    # ------------------------------- 可选调试计时 -------------------------------

    # 调试计时只在用户显式开启时传入，默认训练日志保持简洁。
    if debug_profile:
        argv.extend(
            [
                # --debug-profile 开启训练阶段计时与 CUDA 进程显存采样。
                "--debug-profile",
                # profile_steps 限制高开销阶段明细覆盖的起始 Step 数。
                "--profile-steps",
                str(profile_steps),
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
    *,
    supervision_policy: str,
) -> tuple[object, ...]:
    """构造训练数据摘要缓存键；不读取 JSONL 内容。"""

    # ------------------------------- 固定摘要配置 -------------------------------

    # key 先绑定摘要构造配置，避免同一目录在不同监督口径下错误复用。
    key_parts: list[object] = [str(supervision_policy)]

    # ------------------------------- 采集会话文件版本 -------------------------------

    # 每个 session 的元数据和时间轴版本共同决定摘要是否仍然有效。
    for session_dir in session_dirs:
        # resolve(strict=False) 规范相对路径，同时允许目录尚未创建。
        resolved_dir = Path(session_dir).resolve(strict=False)

        # 目录路径本身也是缓存身份的一部分。
        key_parts.append(str(resolved_dir))

        # session.json 决定会话元数据，steps.jsonl 决定训练时间轴。
        for file_name in ("session.json", "steps.jsonl"):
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
