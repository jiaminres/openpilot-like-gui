from __future__ import annotations

from dataclasses import dataclass

from guipilot.config_defaults import TRAINING_DEFAULTS

# Qwen3.6-35B-A3B 文本主干默认 40 层；每 4 层中第 4 层是 full attention，其余是 linear attention。
DEFAULT_QWEN36_LAYER_TYPES: tuple[str, ...] = tuple(
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)


@dataclass(frozen=True, slots=True)
class LayerWindow:
    """一段连续 Qwen layer 范围，用于冻结主干参数的执行与 checkpoint 分段。"""

    # index 是该 chunk 在 schedule.windows() 中的顺序编号。
    index: int

    # start 是闭区间起点 layer index。
    start: int

    # end_exclusive 是开区间终点 layer index，实际最后一层是 end_exclusive - 1。
    end_exclusive: int

    # layer_types 与当前 chunk 内 layer 一一对应，用于区分 linear/full attention。
    layer_types: tuple[str, ...]

    @property
    def layer_indices(self) -> tuple[int, ...]:
        # 返回当前 chunk 覆盖的全部 layer index，形如 (0, 1, 2)。
        return tuple(range(self.start, self.end_exclusive))

    @property
    def size(self) -> int:
        # chunk 内 layer 数量。
        return self.end_exclusive - self.start


@dataclass(frozen=True, slots=True, init=False)
class TrainingScheduleConfig:
    """冻结 Qwen 主干参数的运行期 resident 调度配置。

    旧的 train-layer-window 策略已经删除。当前训练策略中，Qwen 主干权重冻结；
    可训练状态由常驻显存的 LoRA adapter 和非主干模块承载。本配置只控制冻结主干参数
    如何按完整层驻留，以及反向阶段如何重算。生产入口只配置 R。
    """

    # num_layers 是冻结 Qwen 文本主干总层数。
    num_layers: int = 40

    # 通用桶 API 的内部兼容字段；生产解析时固定等于 R，不是第二个用户配置。
    resident_bucket_slots: int = TRAINING_DEFAULTS.max_resident_layers

    # 生产调度只配置最大常驻层数 R；激活重算段宽始终等于同一个 R。
    max_resident_layers: int = TRAINING_DEFAULTS.max_resident_layers

    # gradient_accumulation_steps 是梯度累积步数；LoRA resident 训练仍保留该通用训练参数。
    gradient_accumulation_steps: int = 1

    # layer_types 描述每层 attention 类型，长度必须等于 num_layers。
    layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES

    def __init__(
        self,
        num_layers: int = 40,
        resident_bucket_slots: int | None = None,
        checkpoint_recompute_layers: int | None = None,
        gradient_accumulation_steps: int = 1,
        layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES,
        *,
        max_resident_layers: int | None = None,
    ) -> None:
        # Legacy internal callers may still name the checkpoint width. It is
        # an input alias for R, not a second stored or user-visible setting.
        # Explicit legacy replacement wins over dataclasses.replace's copied R.
        resolved_r = (
            checkpoint_recompute_layers
            if checkpoint_recompute_layers is not None
            else TRAINING_DEFAULTS.max_resident_layers
            if max_resident_layers is None
            else max_resident_layers
        )
        for name, value in (
            ("num_layers", num_layers),
            ("resident_bucket_slots", resolved_r if resident_bucket_slots is None else resident_bucket_slots),
            ("max_resident_layers", resolved_r),
            ("gradient_accumulation_steps", gradient_accumulation_steps),
            ("layer_types", layer_types),
        ):
            object.__setattr__(self, name, value)

    @property
    def checkpoint_recompute_layers(self) -> int:
        """Read-only compatibility name: the segment width is always R."""
        return self.max_resident_layers

    def validate(self) -> None:
        # 主干至少需要 1 层，否则 schedule 无法构造任何 chunk。
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        # 每一层都必须有对应的 attention 类型。
        if len(self.layer_types) != self.num_layers:
            raise ValueError(f"layer_types length {len(self.layer_types)} != num_layers {self.num_layers}")

        if (isinstance(self.max_resident_layers, bool)
                or not isinstance(self.max_resident_layers, int)
                or self.max_resident_layers < 1):
            raise ValueError("max_resident_layers (checkpoint_recompute_layers) must be a positive integer")

        # Explicit legacy slots remain only for generic internal callers.
        if self.resident_bucket_slots < 1:
            raise ValueError("resident_bucket_slots must be positive")

        # 梯度累积步数必须为正整数。
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")

    def windows(self) -> tuple[LayerWindow, ...]:
        """返回冻结主干的 resident chunks。

        该方法名保留给 resident manager API 使用；它现在不再表示“训练窗口”，
        只表示冻结主干参数的单层执行切块。
        """

        # 先校验，避免 resident manager 收到不完整的 layer 分段。
        self.validate()

        # 实际构造逻辑集中在 build_layer_windows，便于测试单独覆盖。
        return build_layer_windows(self)


def build_layer_windows(config: TrainingScheduleConfig = TrainingScheduleConfig()) -> tuple[LayerWindow, ...]:
    """按固定单层计算 chunk 构造冻结主干 resident chunks。"""

    # 构造前校验配置，保证 layer_types 长度和 chunk 参数合法。
    config.validate()

    # windows 按 layer 顺序追加，bucket runtime 依赖这个顺序加载和释放参数。
    windows: list[LayerWindow] = []

    # 旧窗口管理兼容接口仍按单层生成元数据；生产 Bucket Runtime 不读取该列表控制参数驻留。
    for layer_index in range(config.num_layers):
        windows.append(
            LayerWindow(
                index=len(windows),
                start=layer_index,
                end_exclusive=layer_index + 1,
                layer_types=(config.layer_types[layer_index],),
            )
        )

    # 返回不可变 tuple，避免运行中 schedule 被外部修改。
    return tuple(windows)


def estimate_resident_parameter_bucket_slots(config: TrainingScheduleConfig) -> int:
    """估算运行期需要保留的 GPU 参数 bucket slot 数。"""

    # resident_bucket_slots 是整个 GPU 参数 ring 的显式总 slot 上限；runtime 按空闲量动态滚动预取。
    config.validate()
    return config.resident_bucket_slots
