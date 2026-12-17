from __future__ import annotations

import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRAINING_METRICS_JSONL_SCHEMA = "guipilot.training_metrics"
TRAINING_METRICS_JSONL_VERSION = 1
PROFILE_LAYER_STAGE_RE = re.compile(r"layer_\d+")


@dataclass(frozen=True, slots=True)
class TrainingMetricsRecord:
    # run 标识当前训练任务，GUI 和 CLI 用它区分不同输出目录里的记录。
    run: str
    # step 是训练进程写出的正整数步号，作为 JSONL 时间序列的主索引。
    step: int
    # loss 保存当前 step 的标量损失，GUI loss 曲线直接读取该字段。
    loss: float
    # metrics 保存扩展指标，例如 step_seconds、profile stage 和显存峰值。
    metrics: dict[str, Any]

    def __post_init__(self) -> None:
        # The loop constructs the record before checkpoint callbacks. Rejecting
        # here prevents a non-finite step from being published as a good save.
        if not math.isfinite(float(self.loss)):
            raise ValueError("训练损失不是有限数值，停止提交该训练步")

    def to_json_dict(self) -> dict[str, Any]:
        # step 必须从 1 开始，避免 GUI 和 resume 逻辑把 0 当成未训练状态。
        if self.step <= 0:
            # 非正步号会破坏训练进度排序，因此在写入前立即失败。
            raise ValueError("step must be positive")
        if not math.isfinite(float(self.loss)):
            raise ValueError("训练损失不是有限数值，停止写入误导性指标")
        # 构造稳定 schema 的 JSON 对象，确保历史指标文件可以被版本化读取。
        return {
            "schema": TRAINING_METRICS_JSONL_SCHEMA,
            "version": TRAINING_METRICS_JSONL_VERSION,
            "time_unix": time.time(),
            "run": self.run,
            "step": self.step,
            "loss": float(self.loss),
            "metrics": _jsonable(self.metrics),
        }


class TrainingMetricsJsonlWriter:
    def __init__(self, path: str | Path, *, append: bool = True) -> None:
        # path 统一转成 Path，后续创建目录和打开文件时不再分支处理字符串。
        self.path = Path(path)

        # append 控制恢复训练时是否追加历史指标，保持 GUI 曲线连续。
        self.append = append

        # _handle 延迟到上下文管理器打开，避免构造对象时就占用文件句柄。
        self._handle = None

    def __enter__(self) -> TrainingMetricsJsonlWriter:
        # 写入前创建父目录，保证训练输出目录首次使用时不依赖外部预创建。
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # resume 默认追加，新训练或测试可以显式覆盖。
        mode = "a" if self.append else "w"

        # 指标文件固定使用 UTF-8，避免中文 run 名或错误信息跨平台乱码。
        self._handle = self.path.open(mode, encoding="utf-8")

        # 返回 writer 自身，调用方可以在 with 块里直接写 TrainingMetricsRecord。
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        del exc_type, tb

        # 正常退出时关闭失败必须直接暴露，避免误报 metrics 已经完整落盘。
        if exc is None:
            self.close()
            return False

        try:
            # 训练已经失败时仍尽力关闭句柄。
            self.close()
        except BaseException as cleanup_error:
            # 文件清理错误作为附注保留，不能覆盖真正的训练/检查点异常。
            exc.add_note(f"training metrics writer cleanup also failed: {cleanup_error}")
        return False

    def write(self, record: TrainingMetricsRecord) -> None:
        # 写入前确认上下文已经打开，避免静默丢失训练指标。
        if self._handle is None:
            # 未打开文件时写入是调用顺序错误，直接暴露给训练入口。
            raise RuntimeError("TrainingMetricsJsonlWriter is not open")
        # record 先转换成可 JSON 化对象，再按一行一条写入，便于 tail 和 GUI 增量读取。
        self._handle.write(json.dumps(record.to_json_dict(), sort_keys=True) + "\n")
        # 每个 step 后立即 flush，使 GUI 能实时看到最新 loss 和耗时。
        self._handle.flush()

    def close(self) -> None:
        # 只有句柄存在时才关闭，保证重复 close 是安全的。
        if self._handle is not None:
            # 关闭文件句柄，把最后一次 flush 后的状态交还给操作系统。
            self._handle.close()
            # 清空句柄引用，防止后续 write 误以为文件仍然打开。
            self._handle = None


def load_training_metrics_jsonl(path: str | Path) -> tuple[dict[str, Any], ...]:
    # records 按文件顺序保存指标，后续 summary 依赖这个顺序计算 wall interval。
    records: list[dict[str, Any]] = []
    # 以 UTF-8 读取 JSONL，匹配 writer 的输出编码。
    with Path(path).open("r", encoding="utf-8") as handle:
        # enumerate 从 1 开始，错误信息能直接对应文本编辑器行号。
        for line_number, raw_line in enumerate(handle, start=1):
            # strip 去掉换行和首尾空白，允许文件末尾或手工编辑产生空行。
            line = raw_line.strip()
            # 空行不携带训练指标，跳过以提高容错性。
            if not line:
                # 跳过后继续读取下一条 JSONL 记录。
                continue
            # 每一行必须是独立 JSON 对象，方便训练进程流式追加。
            try:
                # 解析当前行，错误会被包装成带文件名和行号的异常。
                payload = json.loads(line)
            # JSON 解析失败说明指标文件被截断或被外部写坏。
            except json.JSONDecodeError as exc:
                # 把原异常挂在 cause 上，同时给调用方明确定位。
                raise ValueError(f"{path}:{line_number}: invalid metrics JSONL") from exc
            # 验证 schema 和关键字段，避免后续 summary 被坏记录污染。
            _validate_metrics_payload(payload, path=Path(path), line_number=line_number)
            # 验证通过后保留原始 payload，方便 GUI 读取扩展字段。
            records.append(payload)
    # 返回不可变 tuple，避免调用方在汇总前意外改变记录顺序。
    return tuple(records)


def summarize_training_metrics_bottlenecks(
        records: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        *,
        top_n: int = 10,
) -> dict[str, Any]:
    """汇总训练 JSONL 中的 loss、step 耗时和 profile stage 瓶颈。"""
    # top_n 必须为正，保证排序截断后仍能返回有意义的 top 列表。
    if top_n <= 0:
        # 非正 top_n 会让瓶颈列表语义不明确，因此直接拒绝。
        raise ValueError("top_n must be positive")
    # 复制成 tuple 固定读取顺序，避免调用方传入 list 后在汇总期间被修改。
    ordered = tuple(records)
    # 没有记录时返回空摘要，GUI 可以据此显示“尚无训练指标”。
    if not ordered:
        # 空摘要保留完整字段，避免调用方为缺失字段写额外分支。
        return {
            "record_count": 0,
            "step_count": 0,
            "stage_top": (),
            "stage_group_top": (),
            "notes": ("no_metrics_records",),
        }

    # steps 是 JSONL 中的训练步号序列，用于显示首尾 step 和训练跨度。
    steps = [_optional_int(record.get("step")) for record in ordered]
    # losses 是 loss 曲线的原始标量序列，用于计算首尾变化。
    losses = [_optional_float(record.get("loss")) for record in ordered]
    # metrics_values 只保留 dict 形态的扩展指标，坏类型会退化为空对象。
    metrics_values = [record.get("metrics", {}) if isinstance(record.get("metrics"), dict) else {} for record in
                      ordered]
    # step_seconds 是训练循环报告的完整 step 耗时，通常用于 GUI 主耗时显示。
    step_seconds = [_optional_float(metrics.get("step_seconds")) for metrics in metrics_values]
    # train_step_seconds 是核心前反向与更新耗时，用来与外层 step 开销区分。
    train_step_seconds = [_optional_float(metrics.get("train_step_seconds")) for metrics in metrics_values]
    # time_values 来自 JSONL 写入时刻，用来估算 GUI 可见的记录间隔。
    time_values = [_optional_float(record.get("time_unix")) for record in ordered]
    # wall_intervals 计算相邻 JSONL 写入时间差，反映端到端可观察节奏。
    wall_intervals = [
        later - earlier
        for earlier, later in zip(time_values, time_values[1:], strict=False)
        if earlier is not None and later is not None and later >= earlier
    ]
    # paired_overheads 估算记录间隔减去上报 step 耗时后的外部开销。
    paired_overheads = [
        interval - float(step)
        for interval, step in zip(wall_intervals, step_seconds[1:], strict=False)
        if step is not None
    ]

    # stage_values 按原始 profile stage 名称聚合耗时样本。
    stage_values: dict[str, list[float]] = {}
    # stage_group_values 把 layer_N 归并成 layer.*，用于跨 layer 聚合瓶颈。
    stage_group_values: dict[str, list[float]] = {}
    # profile_record_count 记录有 stage_seconds 的样本数，判断 profile 是否真正开启。
    profile_record_count = 0
    # 遍历每条 metrics，抽取 debug/profile 模式下记录的 stage 耗时。
    for metrics in metrics_values:
        # profile 字段保存训练代码主动上报的分阶段耗时信息。
        profile = metrics.get("profile", {})
        # stage_seconds 是 profile 中最核心的耗时字典，键为 stage 名称。
        stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, dict) else {}
        # 没有 stage 字典时说明该记录不是可用于瓶颈归因的 profile 样本。
        if not isinstance(stage_seconds, dict) or not stage_seconds:
            # 当前记录跳过，但仍参与 loss 和 step_seconds 汇总。
            continue
        # 统计一个有效 profile 样本，供摘要提示 profile 覆盖率。
        profile_record_count += 1
        # 对当前记录的每个 stage 耗时做数值化和聚合。
        for name, value in stage_seconds.items():
            # stage value 可能来自 JSON 数字或字符串，统一转成 float。
            numeric = _optional_float(value)
            # 非数值 stage 不参与排序，避免坏字段污染瓶颈结果。
            if numeric is None:
                # 跳过当前 stage 后继续处理同一条记录里的其他 stage。
                continue
            # 按完整 stage 名保存耗时样本，便于定位具体函数或 layer。
            stage_values.setdefault(str(name), []).append(numeric)
            # 把 layer_数字 替换为 layer.*，用于判断同类 layer 操作总体耗时。
            group_name = profile_stage_group_name(str(name))
            # 按归并后的 stage 名保存耗时样本，弱化单个 layer 下标的噪声。
            stage_group_values.setdefault(group_name, []).append(numeric)

    # stage_top 返回原始 stage 名维度的耗时排行榜。
    stage_top = _rank_stage_values(stage_values, top_n=top_n)
    # stage_group_top 返回跨 layer 归并后的耗时排行榜。
    stage_group_top = _rank_stage_values(stage_group_values, top_n=top_n)

    # notes 保存摘要过程发现的可读提示，例如没有 profile 或 wall clock 异常。
    notes: list[str] = []
    # 没有任何 profile stage 时，提醒用户当前摘要只能依赖粗粒度 step 时间。
    if profile_record_count == 0:
        # 这个 note 会被 CLI 渲染，帮助区分“无瓶颈”和“没有开启 profile”。
        notes.append("no_profile_stage_seconds")
    # 如果记录间隔明显大于上报 step 时间，说明 GUI/IO/外部等待可能存在额外开销。
    if wall_intervals and _mean(_compact_float_values(paired_overheads)) > 5.0:
        # 该提示用于解释用户掐表耗时和训练进程自报耗时不一致的情况。
        notes.append("wall_record_interval_exceeds_reported_step_seconds")

    # compact_steps 去掉坏值后用于输出首尾 step。
    compact_steps = [step for step in steps if step is not None]
    # compact_losses 去掉坏值后用于输出 loss 首尾和 delta。
    compact_losses = [loss for loss in losses if loss is not None]
    # 返回结构化摘要，CLI 文本渲染和 GUI 都可以复用。
    return {
        "record_count": len(ordered),
        "step_count": len(compact_steps),
        "first_step": compact_steps[0] if compact_steps else None,
        "last_step": compact_steps[-1] if compact_steps else None,
        "loss_first": compact_losses[0] if compact_losses else None,
        "loss_last": compact_losses[-1] if compact_losses else None,
        "loss_delta": (compact_losses[-1] - compact_losses[0]) if len(compact_losses) >= 2 else None,
        "step_seconds": _numeric_summary(step_seconds),
        "train_step_seconds": _numeric_summary(train_step_seconds),
        "wall_record_interval_seconds": _numeric_summary(wall_intervals),
        "wall_minus_reported_step_seconds": _numeric_summary(paired_overheads),
        "profile_record_count": profile_record_count,
        "stage_top": stage_top,
        "stage_group_top": stage_group_top,
        "notes": tuple(notes),
    }


def format_training_metrics_bottleneck_summary(summary: dict[str, Any]) -> str:
    # lines 累积最终多行文本，保持 CLI 输出顺序稳定。
    lines = [
        # 第一行展示记录数和 step 覆盖范围，便于快速判断样本跨度。
        f"records={summary.get('record_count', 0)} steps={summary.get('first_step')}..{summary.get('last_step')}",
        # 第二行展示 loss 首尾和变化量，用于判断短跑训练是否下降。
        (
            "loss="
            f"{_format_float(summary.get('loss_first'))}->{_format_float(summary.get('loss_last'))} "
            f"delta={_format_float(summary.get('loss_delta'))}"
        ),
        f"step_seconds={_format_numeric_summary(summary.get('step_seconds'))}",
        f"train_step_seconds={_format_numeric_summary(summary.get('train_step_seconds'))}",
        f"wall_record_interval_seconds={_format_numeric_summary(summary.get('wall_record_interval_seconds'))}",
        f"wall_minus_reported_step_seconds={_format_numeric_summary(summary.get('wall_minus_reported_step_seconds'))}",
        f"profile_records={summary.get('profile_record_count', 0)}",
    ]
    # 原始 stage 排行保留具体 layer 名，适合精确定位某一层异常。
    stage_top = summary.get("stage_top", ())
    # 归并 stage 排行隐藏 layer 下标，适合判断同类操作整体瓶颈。
    stage_group_top = summary.get("stage_group_top", ())
    # 优先渲染归并后的瓶颈，用户能先看到更稳定的整体方向。
    if stage_group_top:
        # 添加分组标题，区分后续列表来自 group 聚合。
        lines.append("stage_group_top:")
        # 每行保留总耗时、平均耗时、最大耗时和样本数。
        lines.extend(
            (
                "  "
                f"{item['name']}: total={item['total_seconds']:.3f}s "
                f"mean={item['mean_seconds']:.3f}s max={item['max_seconds']:.3f}s count={item['count']}"
            )
            for item in stage_group_top
        )
    # 再渲染原始 stage 排行，用于进一步定位具体 layer 或具体函数阶段。
    if stage_top:
        # 添加原始 stage 标题，避免和 group 结果混淆。
        lines.append("stage_top:")
        # 保留原始 stage 名，便于直接映射到 profile 代码路径。
        lines.extend(
            (
                "  "
                f"{item['name']}: total={item['total_seconds']:.3f}s "
                f"mean={item['mean_seconds']:.3f}s max={item['max_seconds']:.3f}s count={item['count']}"
            )
            for item in stage_top
        )
    # notes 保存摘要时发现的异常或信息不足提示。
    notes = summary.get("notes", ())
    # 只有存在提示时才渲染 notes 行，保持正常输出简洁。
    if notes:
        # 用逗号拼接，方便日志 grep 和用户快速扫描。
        lines.append(f"notes={','.join(str(note) for note in notes)}")
    # 多行字符串用于命令行直接打印。
    return "\n".join(lines)


def profile_stage_group_name(stage_name: str) -> str:
    """把 profile stage 里的具体 layer 下标归并为稳定分组名。"""
    # 用 layer.* 替换 layer_数字，保留后续操作名以便仍能区分 materialize/compute/backward。
    return PROFILE_LAYER_STAGE_RE.sub("layer.*", str(stage_name))


def _rank_stage_values(stage_values: dict[str, list[float]], *, top_n: int) -> tuple[dict[str, Any], ...]:
    # 将每个 stage 的样本列表转换成可排序的统计对象。
    return tuple(
        {
            "name": name,
            "count": len(values),
            "total_seconds": sum(values),
            "mean_seconds": _mean(values),
            "max_seconds": max(values),
        }
        # 先按总耗时排序，再按平均耗时排序，让长期累计瓶颈排在前面。
        for name, values in sorted(
            stage_values.items(),
            key=lambda item: (sum(item[1]), _mean(item[1])),
            reverse=True,
            # 只保留 top_n 个 stage，避免 CLI 输出被大量细粒度 stage 淹没。
        )[:top_n]
    )


def _validate_metrics_payload(payload: Any, *, path: Path, line_number: int) -> None:
    # 每条 JSONL 记录必须是对象，才能承载 schema/version/metrics 等字段。
    if not isinstance(payload, dict):
        # 非对象记录无法被 GUI 或 summary 安全解释。
        raise ValueError(f"{path}:{line_number}: metrics record must be an object")
    # schema 必须匹配当前训练指标协议，避免误读其他 JSONL 文件。
    if payload.get("schema") != TRAINING_METRICS_JSONL_SCHEMA:
        # 不支持的 schema 直接拒绝，防止跨格式字段碰巧同名。
        raise ValueError(f"{path}:{line_number}: unsupported metrics schema")
    # version 必须匹配当前解析器，后续升级时可以显式分支处理。
    if int(payload.get("version", -1)) != TRAINING_METRICS_JSONL_VERSION:
        # 版本不一致说明字段语义可能变化，不能继续按当前规则汇总。
        raise ValueError(f"{path}:{line_number}: unsupported metrics version")
    # step 必须为正整数，保证时间序列索引和 GUI 进度条合法。
    if int(payload.get("step", 0)) <= 0:
        # 非正 step 会破坏训练进度展示和 resume 关联。
        raise ValueError(f"{path}:{line_number}: metrics step must be positive")
    # loss 是训练效果最核心的可视化字段，必须存在。
    if "loss" not in payload:
        # 缺 loss 的记录不能用于 loss 曲线，直接视为坏记录。
        raise ValueError(f"{path}:{line_number}: metrics record missing loss")
    # metrics 必须是对象，才能承载 step_seconds/profile 等扩展字段。
    if not isinstance(payload.get("metrics"), dict):
        # 非对象 metrics 会让后续字段读取产生类型歧义。
        raise ValueError(f"{path}:{line_number}: metrics field must be an object")


def _optional_float(value: Any) -> float | None:
    # None 和空字符串表示缺失值，汇总时应跳过而不是按 0 处理。
    if value is None or value == "":
        # 返回 None 让调用方可以区分缺失和真实 0.0。
        return None
    # 尝试把 JSON 数字或数字字符串转换成 float。
    try:
        # 统一转成 float，便于 summary 做均值、最大值和排序。
        return float(value)
    # 无法转换的值说明该字段不是有效数值。
    except (TypeError, ValueError):
        # 坏值不应中断整个摘要，只在该字段维度被忽略。
        return None


def _optional_int(value: Any) -> int | None:
    # None 和空字符串表示缺失整数，通常来自坏记录或旧版本字段。
    if value is None or value == "":
        # 返回 None 让调用方在 compact 阶段过滤。
        return None
    # 尝试把 JSON 数字或数字字符串转换成 int。
    try:
        # 统一转成 int，便于 step 首尾和计数逻辑使用。
        return int(value)
    # 无法转换的值说明该字段不能用于整数语义。
    except (TypeError, ValueError):
        # 坏整数值不终止摘要，只从该维度剔除。
        return None


def _compact_float_values(values: list[float | None] | tuple[float | None, ...]) -> list[float]:
    # 去掉 None 后返回纯 float 列表，供均值和统计函数安全计算。
    return [float(value) for value in values if value is not None]


def _numeric_summary(values: list[float | None] | tuple[float | None, ...]) -> dict[str, Any]:
    # compact 是去掉缺失值后的有效数值序列。
    compact = _compact_float_values(values)
    # 没有有效样本时只返回 count=0，调用方据此避免格式化不存在的统计量。
    if not compact:
        # 空统计保持结构稳定，不返回 mean/median 等无意义字段。
        return {"count": 0}
    # 返回常用描述统计，供 CLI 和 GUI 展示训练耗时分布。
    return {
        "count": len(compact),
        "mean": _mean(compact),
        "median": float(statistics.median(compact)),
        "min": min(compact),
        "max": max(compact),
    }


def _mean(values: list[float] | tuple[float, ...]) -> float:
    # 空列表没有均值，内部排序辅助函数把它视为 0 避免除零。
    if not values:
        # 返回 0.0 仅用于空集合保护，不代表真实耗时。
        return 0.0
    # 使用简单算术平均，stage 样本数量通常较小且无需加权。
    return float(sum(values) / len(values))


def _format_float(value: Any) -> str:
    # 先走宽松数值转换，统一处理 None、字符串和 JSON 数字。
    numeric = _optional_float(value)
    # 缺失值在 CLI 中显示为短横线，避免误读为 0。
    if numeric is None:
        # "-" 表示没有可用 loss 或 delta。
        return "-"
    # 使用 6 位有效数字，兼顾 loss 小数和大耗时数值的可读性。
    return f"{numeric:.6g}"


def _format_numeric_summary(value: Any) -> str:
    # 只有 dict 且 count>0 的摘要才包含可格式化统计字段。
    if not isinstance(value, dict) or int(value.get("count", 0) or 0) <= 0:
        # count=0 是稳定占位，避免 CLI 输出缺字段。
        return "count=0"
    # 将统计对象格式化成一行，便于日志中横向比较不同耗时字段。
    return (
        f"count={int(value['count'])} "
        f"mean={float(value['mean']):.3f}s "
        f"median={float(value['median']):.3f}s "
        f"min={float(value['min']):.3f}s "
        f"max={float(value['max']):.3f}s"
    )


def _jsonable(value: Any) -> Any:
    # dict 需要递归转换键和值，保证 json.dumps 能稳定写入。
    if isinstance(value, dict):
        # JSON 对象键必须是字符串，因此这里把所有 key 标准化为 str。
        return {str(key): _jsonable(item) for key, item in value.items()}
    # tuple 在 JSON 中没有原生类型，转换为 list 保留元素顺序。
    if isinstance(value, tuple):
        # 递归处理 tuple 元素，支持嵌套 Path 或 dict。
        return [_jsonable(item) for item in value]
    # list 保持列表结构，但其中元素仍需递归转成 JSON 兼容类型。
    if isinstance(value, list):
        # 递归处理列表元素，避免内部对象导致 json.dumps 失败。
        return [_jsonable(item) for item in value]
    # Path 不能直接 JSON 序列化，训练指标里应写成可读路径字符串。
    if isinstance(value, Path):
        # str(Path) 保留本机路径形式，便于用户在日志中定位文件。
        return str(value)
    # 其他基础类型直接返回，由 json.dumps 处理。
    return value
