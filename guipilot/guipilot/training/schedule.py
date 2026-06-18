from __future__ import annotations

from dataclasses import dataclass

DEFAULT_QWEN36_LAYER_TYPES: tuple[str, ...] = tuple(
    # Qwen3.6 的第 3、7、11... 层走 full attention，其余层走 linear attention。
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)


@dataclass(frozen=True, slots=True)
class LayerWindow:
    # index 是窗口在完整轮转计划里的序号，用于 resume 和日志定位。
    index: int
    # start 是当前窗口包含的第一个 Qwen layer 下标。
    start: int
    # end_exclusive 是当前窗口右开边界，便于直接切片 layer_types[start:end]。
    end_exclusive: int
    # steps 表示当前窗口连续训练多少 step 后切到下一个窗口。
    steps: int
    # layer_types 保存窗口内每层的 attention 类型，供前向选择算子路径。
    layer_types: tuple[str, ...]

    @property
    def layer_indices(self) -> tuple[int, ...]:
        # 返回右开区间内所有 layer 下标，供训练循环逐层 materialize 和回写梯度。
        return tuple(range(self.start, self.end_exclusive))

    @property
    def size(self) -> int:
        # 窗口大小由右开边界相减得到，保证与 layer_indices 的长度一致。
        return self.end_exclusive - self.start


@dataclass(frozen=True, slots=True)
class TrainingScheduleConfig:
    # num_layers 是主干 Qwen layer 总数，当前 Qwen3.6 生产配置为 40 层。
    num_layers: int = 40
    # train_layer_window_size 表示同一 step 内参与梯度更新的连续 layer 数。
    train_layer_window_size: int = 1
    # train_layer_window_steps 表示一个训练窗口保持多少 step 后轮转到下一窗口。
    train_layer_window_steps: int = 100
    # gradient_bucket_layers 表示 CPU/GPU 梯度桶一次容纳多少层的梯度 D2H。
    gradient_bucket_layers: int = 4
    # gpu_resident_chunk_layers 表示 GPU 参数 ring 一次驻留或预取多少层。
    gpu_resident_chunk_layers: int = 1
    # checkpoint_recompute_layers 表示 checkpoint 重算时按多少层作为一个重算块。
    checkpoint_recompute_layers: int = 4
    # h2d_prefetch_distance_layers 表示训练循环最多提前多少层发起 H2D 预取请求。
    h2d_prefetch_distance_layers: int = 1
    # backbone_prefetch_layers 是旧参数别名，保留用于兼容早期命令行和测试。
    backbone_prefetch_layers: int | None = None
    # gradient_accumulation_steps 预留给多步累积，当前生产路径默认每 step 更新一次。
    gradient_accumulation_steps: int = 1
    # layer_types 决定每层使用 full attention 还是 linear attention 训练路径。
    layer_types: tuple[str, ...] = DEFAULT_QWEN36_LAYER_TYPES

    def __post_init__(self) -> None:
        # 新配置未显式传旧别名时，把旧字段同步为当前 GPU 驻留块大小，方便旧代码读取。
        if self.backbone_prefetch_layers is None:
            # frozen dataclass 只能通过 object.__setattr__ 写入派生兼容字段。
            object.__setattr__(self, "backbone_prefetch_layers", self.gpu_resident_chunk_layers)
            # 兼容字段写完后直接返回，避免把默认旧别名误判为用户输入。
            return
        # 如果用户同时传旧别名和新字段，训练配置语义会冲突，必须拒绝启动。
        if self.gpu_resident_chunk_layers != 1 or self.checkpoint_recompute_layers != 4:
            # 旧别名只能单独使用，不能和新 ring / recompute 字段混用。
            raise ValueError(
                "backbone_prefetch_layers is a deprecated alias; do not combine it with "
                "gpu_resident_chunk_layers or checkpoint_recompute_layers"
            )
        # 旧别名被单独传入时，把它升级为新的 GPU 驻留块大小。
        object.__setattr__(self, "gpu_resident_chunk_layers", self.backbone_prefetch_layers)
        # 旧别名历史上同时控制 checkpoint 粒度，因此这里保持向后兼容。
        object.__setattr__(self, "checkpoint_recompute_layers", self.backbone_prefetch_layers)

    def validate(self) -> None:
        # 主干层数必须为正，否则无法生成任何 layer window。
        if self.num_layers <= 0:
            # layer 调度没有合法层数时直接阻止训练入口继续运行。
            raise ValueError("num_layers must be positive")
        # layer_types 必须逐层对齐主干层数，保证每层都能选择正确 attention 路径。
        if len(self.layer_types) != self.num_layers:
            # 类型表长度不一致会导致窗口切片和实际 layer 下标错位。
            raise ValueError(f"layer_types length {len(self.layer_types)} != num_layers {self.num_layers}")
        # 窗口大小必须至少覆盖一层，避免训练 step 没有任何可更新参数。
        if self.train_layer_window_size <= 0:
            # 零窗口会让轮转逻辑无法推进。
            raise ValueError("train_layer_window_size must be positive")
        # 单个窗口不能超过模型总层数，否则最后一个窗口边界没有实际意义。
        if self.train_layer_window_size > self.num_layers:
            # 超大窗口会破坏 build_layer_windows 的层覆盖假设。
            raise ValueError("train_layer_window_size cannot exceed num_layers")
        # 每个窗口至少训练一个 step，保证窗口切换和 resume 进度可定义。
        if self.train_layer_window_steps <= 0:
            # 非正 step 数会让训练窗口立即循环或无法记录进度。
            raise ValueError("train_layer_window_steps must be positive")
        # 梯度桶以 4 层为最小调度单元，匹配当前 D2H bucket ring 设计。
        if self.gradient_bucket_layers < 4 or self.gradient_bucket_layers % 4 != 0:
            # 非 4 的倍数会破坏梯度桶容量与 layer 分组的稳定关系。
            raise ValueError("gradient_bucket_layers must be a multiple of 4 and >= 4")
        # GPU 驻留块必须至少容纳一层参数，H2D ring 才有可写 slot。
        if self.gpu_resident_chunk_layers < 1:
            # 零驻留块会让参数 materialize 没有目标显存位置。
            raise ValueError("gpu_resident_chunk_layers must be positive")
        # checkpoint 重算粒度必须为正，避免 suffix recompute 分块无法推进。
        if self.checkpoint_recompute_layers < 1:
            # 非正重算粒度会让 checkpoint 分组生成非法区间。
            raise ValueError("checkpoint_recompute_layers must be positive")
        # H2D 预取距离必须为正，保证预取调度能向未来 layer 推进。
        if self.h2d_prefetch_distance_layers < 1:
            # 零预取距离会退化为无效调度参数。
            raise ValueError("h2d_prefetch_distance_layers must be positive")
        # 梯度累积步数必须为正，保证 loss 缩放和 optimizer step 有明确周期。
        if self.gradient_accumulation_steps <= 0:
            # 非正累积步数无法定义何时提交梯度。
            raise ValueError("gradient_accumulation_steps must be positive")

    def windows(self) -> tuple[LayerWindow, ...]:
        # 统一走 build_layer_windows，避免调用方重复实现窗口切分规则。
        return build_layer_windows(self)


def build_layer_windows(config: TrainingScheduleConfig = TrainingScheduleConfig()) -> tuple[LayerWindow, ...]:
    # 先校验配置，保证后续 while 循环可以按合法右开区间推进。
    config.validate()

    # windows 累积完整轮转计划，每个元素覆盖一段连续 Qwen layer。
    windows: list[LayerWindow] = []

    # start 指向下一个尚未纳入窗口的 layer 下标。
    start = 0

    # window_index 为窗口提供稳定序号，供日志、GUI 和 resume 使用。
    window_index = 0

    # 持续切分直到所有主干 layer 都被窗口覆盖一次。
    while start < config.num_layers:
        # end 是当前窗口右开边界，最后一个窗口允许小于窗口大小。
        end = min(start + config.train_layer_window_size, config.num_layers)

        # 把当前连续 layer 区间封装成 LayerWindow，保留窗口内 attention 类型切片。
        windows.append(
            LayerWindow(
                index=window_index,
                start=start,
                end_exclusive=end,
                steps=config.train_layer_window_steps,
                layer_types=config.layer_types[start:end],
            )
        )

        # 下一个窗口从当前右开边界继续，保证窗口之间不重叠且不遗漏。
        start = end

        # 窗口序号随切分推进递增，用于后续定位当前训练窗口。
        window_index += 1

    # 返回不可变 tuple，避免运行期训练循环意外修改调度计划。
    return tuple(windows)


def estimate_resident_parameter_slot_layers(config: TrainingScheduleConfig) -> int:
    """返回 GPU layer 参数 ring 需要同时容纳的层数。"""
    # 复用配置校验，保证估算值不会来自非法驻留块大小。
    config.validate()
    # 当前规范要求参数 slot 数固定等于 gpu_resident_chunk_layers。
    return config.gpu_resident_chunk_layers


def estimate_h2d_staging_slot_layers(config: TrainingScheduleConfig) -> int:
    """返回 pinned H2D staging ring 需要同时容纳的层数。"""
    # 复用配置校验，保证 staging 容量估算与训练调度共享同一约束。
    config.validate()
    # staging ring 与 GPU 驻留块保持同样层数，避免预取容量口径分裂。
    return config.gpu_resident_chunk_layers
