from __future__ import annotations

from dataclasses import dataclass

# Qwen3.6-35B-A3B 文本主干默认 40 层；每 4 层中第 4 层是 full attention，其余是 linear attention。
DEFAULT_QWEN36_LAYER_TYPES: tuple[str, ...] = tuple(
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)


@dataclass(frozen=True, slots=True)
class LayerWindow:
    """一段连续 Qwen layer 范围，只用于冻结主干参数的 resident/prefetch chunk。"""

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


@dataclass(frozen=True, slots=True)
class TrainingScheduleConfig:
    """冻结 Qwen 主干参数的运行期 resident 调度配置。

    旧的 train-layer-window 策略已经删除。当前训练策略中，Qwen 主干权重冻结；
    可训练状态由常驻显存的 LoRA adapter 和非主干模块承载。本配置只控制冻结主干参数
    如何 materialize、prefetch，以及反向阶段如何重算。
    """

    # num_layers 是冻结 Qwen 文本主干总层数。
    num_layers: int = 40

    # gpu_resident_chunk_layers 是一个 resident chunk 覆盖的 layer 数；当前参数 bucket 按它切分。
    gpu_resident_chunk_layers: int = 1

    # checkpoint_recompute_layers 是激活 checkpoint 重算粒度，影响反向显存峰值和计算时间。
    checkpoint_recompute_layers: int = 4

    # h2d_prefetch_distance_layers 表示除当前 bucket 外，额外提前预取多少个后续 bucket。
    h2d_prefetch_distance_layers: int = 1

    # gradient_accumulation_steps 是梯度累积步数；LoRA resident 训练仍保留该通用训练参数。
    gradient_accumulation_steps: int = 1

    # layer_types 描述每层 attention 类型，长度必须等于 num_layers。
    layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES

    def validate(self) -> None:
        # 主干至少需要 1 层，否则 schedule 无法构造任何 chunk。
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")

        # 每一层都必须有对应的 attention 类型。
        if len(self.layer_types) != self.num_layers:
            raise ValueError(f"layer_types length {len(self.layer_types)} != num_layers {self.num_layers}")

        # resident chunk 至少包含 1 层。
        if self.gpu_resident_chunk_layers < 1:
            raise ValueError("gpu_resident_chunk_layers must be positive")

        # chunk 大小不能超过主干层数，否则窗口语义不成立。
        if self.gpu_resident_chunk_layers > self.num_layers:
            raise ValueError("gpu_resident_chunk_layers cannot exceed num_layers")

        # checkpoint 重算粒度至少为 1 层。
        if self.checkpoint_recompute_layers < 1:
            raise ValueError("checkpoint_recompute_layers must be positive")

        # H2D 预取距离允许为 0，表示只保留当前 bucket，不提前预取。
        if self.h2d_prefetch_distance_layers < 0:
            raise ValueError("h2d_prefetch_distance_layers cannot be negative")

        # 梯度累积步数必须为正整数。
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")

    def windows(self) -> tuple[LayerWindow, ...]:
        """返回冻结主干的 resident chunks。

        该方法名保留给 resident manager API 使用；它现在不再表示“训练窗口”，
        只表示冻结主干参数的驻留/预取切块。
        """

        # 先校验，避免 resident manager 收到不完整的 layer 分段。
        self.validate()

        # 实际构造逻辑集中在 build_layer_windows，便于测试单独覆盖。
        return build_layer_windows(self)


def build_layer_windows(config: TrainingScheduleConfig = TrainingScheduleConfig()) -> tuple[LayerWindow, ...]:
    """根据 gpu_resident_chunk_layers 构造冻结主干 resident chunks。"""

    # 构造前校验配置，保证 layer_types 长度和 chunk 参数合法。
    config.validate()

    # windows 按 layer 顺序追加，resident manager 依赖这个顺序做预取和释放。
    windows: list[LayerWindow] = []

    # 每次推进 gpu_resident_chunk_layers 层，最后一个 chunk 允许小于该大小。
    for start in range(0, config.num_layers, config.gpu_resident_chunk_layers):
        end = min(start + config.gpu_resident_chunk_layers, config.num_layers)
        windows.append(
            LayerWindow(
                index=len(windows),
                start=start,
                end_exclusive=end,
                layer_types=config.layer_types[start:end],
            )
        )

    # 返回不可变 tuple，避免运行中 schedule 被外部修改。
    return tuple(windows)


def estimate_resident_parameter_bucket_slots(config: TrainingScheduleConfig) -> int:
    """估算运行期需要保留的 GPU 参数 bucket slot 数。"""

    # 当前 bucket 占 1 个 slot，预取距离额外占 h2d_prefetch_distance_layers 个 slot。
    config.validate()
    return 1 + config.h2d_prefetch_distance_layers


def estimate_resident_parameter_slot_layers(config: TrainingScheduleConfig) -> int:
    """resident bucket slot 数的兼容函数名。"""

    # 旧调用方使用 slot_layers 命名；这里直接转发到新的 bucket slot 语义。
    return estimate_resident_parameter_bucket_slots(config)


def estimate_h2d_staging_bucket_slots(config: TrainingScheduleConfig) -> int:
    """估算运行期需要保留的 pinned H2D staging bucket slot 数。"""

    # H2D staging 与 GPU resident 使用同样的当前 + 预取 slot 数，保证流水线不缺 staging 槽位。
    return estimate_resident_parameter_bucket_slots(config)


def estimate_h2d_staging_slot_layers(config: TrainingScheduleConfig) -> int:
    """H2D staging bucket slot 数的兼容函数名。"""

    # 旧调用方使用 slot_layers 命名；这里直接转发到新的 bucket slot 语义。
    return estimate_h2d_staging_bucket_slots(config)
