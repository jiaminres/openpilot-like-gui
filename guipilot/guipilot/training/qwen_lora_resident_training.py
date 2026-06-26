from __future__ import annotations

import ctypes
import gc
import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from queue import Queue
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Protocol, Sequence

import psutil
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from guipilot.data import (
    GuiTextPairBatch,
    SequencePackingConfig,
    build_continuous_prefix_replay_batch,
    build_continuous_suffix_batch,
    continuous_safe_commit_suffix_lengths,
)
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models.qwen3_5_moe_runtime import (
    qwen_decoder_layer_forward,
    qwen_final_norm,
    qwen_layer_type,
    qwen_layer_types,
    qwen_rotary_position_embeddings,
    qwen_update_linear_attention_mask,
    require_qwen3_5_moe_runtime,
)
from guipilot.models.qwen_gui_vla import (
    DEFAULT_QWEN36_LOCAL_PATH,
    GuiVLAModel,
    prepare_gui_vla_inputs_embeds,
    split_qwen_text_and_rope_position_ids,
)
from guipilot.models.qwen_lora import (
    DEFAULT_QWEN36_QKV_LORA_RANK,
    LoRALinear,
    QwenQkvLoRAAttachSummary,
    attach_qwen_text_qkv_lora,
    iter_lora_module_names,
)
from guipilot.quant import W4A16QATConfig, fake_quantize_routed_expert_parameters_inplace_
from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore, CpuAdamWUpdateSummary
from guipilot.training.async_pipeline import LayerParameterTransferPool
from guipilot.training.continuous_batch import (
    FullAttentionKVBlockPool,
    FullAttentionKVCacheSpec,
    QwenLinearAttentionCacheSpec,
    QwenLinearAttentionCacheStore,
    QwenCommittedCacheState,
    QwenContinuousCacheAdapterBuildResult,
    build_qwen_continuous_cache_adapter_from_committed_state,
    build_qwen_continuous_cache_adapter,
    commit_qwen_cache_adapter_sample_working_state,
    commit_qwen_cache_adapter_working_state,
)
from guipilot.training.layers import (
    TrainabilitySummary,
    is_lora_parameter_name,
    parameter_layer_index,
    set_trainability_for_lora_resident_training,
)
from guipilot.training.losses import qwen_causal_lm_loss
from guipilot.training.metrics import TrainingMetricsJsonlWriter, TrainingMetricsRecord
from guipilot.training.non_backbone import (
    NonBackboneLoadStats,
    NonBackboneResidentStore,
    load_qwen_non_backbone_resident,
)
from guipilot.training.operators import require_training_operator_stack
from guipilot.training.parameter_store import CpuMasterParameterStore, DEFAULT_PARAMETER_BUCKET_MAX_BYTES
from guipilot.training.resident_window import (
    MultiLayerWindowResidentManager,
    ResidentWindowStats,
    build_qwen_safetensors_multi_resident_manager,
)
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors
from guipilot.training.schedule import (
    LayerWindow,
    RESIDENT_COMPUTE_CHUNK_LAYERS,
    TrainingScheduleConfig,
    estimate_prefetch_parameter_bucket_slots,
    estimate_resident_parameter_bucket_slots,
)
from guipilot.training.triton_runtime import ensure_triton_allocator_for_cuda

LOG = logging.getLogger("guipilot.training")
# _NVML_LOCK 保护 pynvml 初始化和查询，避免多线程同时初始化 NVML。
_NVML_LOCK = threading.Lock()
# _NVML_MODULE 缓存 pynvml 模块对象。
_NVML_MODULE: Any | None = None
# _WINDOWS_GPU_PROCESS_COUNTER_LOCK 保护 Windows PDH counter 单例。
_WINDOWS_GPU_PROCESS_COUNTER_LOCK = threading.Lock()
# _WINDOWS_GPU_PROCESS_COUNTER 缓存当前进程显存占用 counter。
_WINDOWS_GPU_PROCESS_COUNTER: "_WindowsGpuProcessMemoryCounter | None" = None
# 默认最多将 60GiB 冻结主干 CPU 参数转为 pinned host 参数。
DEFAULT_PINNED_FROZEN_PARAMETER_BYTES = 60 * 1024 ** 3


class BatchCycler(Protocol):
    # batch_for_step 根据训练 step 返回一个 GuiTextPairBatch。
    def batch_for_step(self, step: int) -> GuiTextPairBatch:
        # Protocol 方法只描述接口，不提供实现。
        ...


class _ParameterBucketRuntime(Protocol):
    # ensure_module 确保该模块直接持有的参数 bucket 已经 H2D ready。
    def ensure_module(self, module: torch.nn.Module) -> None:
        ...

    def saved_tensors_context(self):
        ...


def _ensure_runtime_module(runtime: _ParameterBucketRuntime | None, module: torch.nn.Module) -> None:
    # lazy bucket 模式下，手写 forward 可能直接读取 module 参数，必须显式等待。
    if runtime is not None:
        runtime.ensure_module(module)


@dataclass(frozen=True, slots=True)
class QwenLoraResidentTrainingLoopResult:
    # model_path 是 Qwen 模型目录。
    model_path: Path
    # device 是训练 loop 使用的设备。
    device: str
    # dtype 是模型权重/激活 dtype。
    dtype: str
    # start_step 是该 loop 起始 step。
    start_step: int
    # end_step 是该 loop 结束后的 step。
    end_step: int
    # seq_len 是输入序列长度 T。
    seq_len: int
    # batch_size 是 batch 行数 B。
    batch_size: int
    # steps 是本 loop 实际训练 step 数。
    steps: int
    # losses 是每个 step 的 loss 序列。
    losses: tuple[float, ...]
    # checkpoint_paths 是 loop 内保存的 checkpoint 路径。
    checkpoint_paths: tuple[Path, ...]
    # metrics_path 是训练 metrics JSONL 路径。
    metrics_path: Path | None
    # non_backbone 是常驻非主干加载统计。
    non_backbone: NonBackboneLoadStats
    # backbone_resident 是冻结主干 CPU master/resident 统计。
    backbone_resident: ResidentWindowStats
    # prefix_window_count 是前缀只读窗口数量。
    resident_chunk_count: int
    # suffix_window_count 是后缀只读窗口数量。
    # resident_update_params 是 resident 非主干更新参数元素数。
    resident_update_params: int
    # resident_optimizer_state_tensors 是 resident optimizer 状态张量数。
    resident_optimizer_state_tensors: int
    # resident_optimizer_state_numel 是 resident optimizer 状态总元素数。
    resident_optimizer_state_numel: int
    # qat_materialized_tensors 是 QAT materialize 张量数。
    qat_materialized_tensors: int
    # qat_materialized_params 是 QAT materialize 参数元素数。
    qat_materialized_params: int
    # cuda_peak_allocated_bytes 是 PyTorch allocator 峰值分配。
    cuda_peak_allocated_bytes: int
    # cuda_allocated_after_close_bytes 是清理后的 PyTorch allocator 分配。
    cuda_allocated_after_close_bytes: int
    # final_reusable_prefix_state 是 loop 结束后可复用的 committed prefix cache。
    final_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None

    @property
    def cuda_peak_allocated_gb(self) -> float:
        # 将 PyTorch 峰值分配换算成 GB。
        return self.cuda_peak_allocated_bytes / 1_000_000_000

    @property
    def cuda_allocated_after_close_gb(self) -> float:
        # 将清理后分配量换算成 GB。
        return self.cuda_allocated_after_close_bytes / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenLoraResidentScheduleResult:
    # model_path 是 Qwen 模型目录。
    model_path: Path
    # device 是 LoRA resident schedule 使用的设备。
    device: str
    # dtype 是模型权重/激活 dtype。
    dtype: str
    # total_steps 是整体训练 step 数。
    total_steps: int
    # step_results 是按 epoch/save 边界切分出的训练片段结果。
    step_results: tuple[QwenLoraResidentTrainingLoopResult, ...]
    # metrics_path 是全局 metrics JSONL 路径。
    metrics_path: Path

    @property
    def checkpoint_paths(self) -> tuple[Path, ...]:
        # 汇总所有窗口片段保存的 checkpoint。
        return tuple(path for result in self.step_results for path in result.checkpoint_paths)

    @property
    def losses_by_step_segment(self) -> tuple[tuple[float, ...], ...]:
        # 按窗口片段返回 loss 序列。
        return tuple(result.losses for result in self.step_results)

    @property
    def cuda_peak_allocated_gb(self) -> float:
        # 没有窗口结果时峰值为 0。
        if not self.step_results:
            # 空 schedule 没有训练显存占用。
            return 0.0
        # 返回所有窗口片段中的最大 PyTorch allocator 峰值。
        return max(result.cuda_peak_allocated_gb for result in self.step_results)


@dataclass(slots=True)
class _QwenLoraResidentTrainingRuntime:
    # model_path 是本次生产训练使用的 Qwen 模型目录。
    model_path: Path
    # resolved_device 是训练真实运行设备。
    resolved_device: torch.device
    # dtype 是设备侧模型参数和激活 dtype。
    dtype: torch.dtype
    # schedule 是整个训练任务共享的 resident bucket/checkpoint 配置。
    schedule: TrainingScheduleConfig
    # model 是已经挂载 LoRA 且加载 resident 非主干参数的 GUI VLA 模型。
    model: GuiVLAModel
    # lora_summary 记录 LoRA rank、模块路径和参数量。
    lora_summary: QwenQkvLoRAAttachSummary
    # trainability 记录冻结主干、训练 LoRA 和非主干参数后的参数分布。
    trainability: TrainabilitySummary
    # non_backbone 保存非主干 resident CPU master store 和加载统计。
    non_backbone: NonBackboneResidentStore
    # resident_non_backbone_modules 是需要训练并常驻设备的模块集合。
    resident_non_backbone_modules: torch.nn.ModuleDict
    # resident_non_backbone_optimizer 是 resident 参数对应的 CPU AdamW 优化器。
    resident_non_backbone_optimizer: "CpuResidentNonBackboneOptimizer"
    # backbone_store 是冻结 Qwen 主干的 CPU bucket store。
    backbone_store: CpuMasterParameterStore
    # backbone_resident_stats 是冻结主干 store 的加载统计。
    backbone_resident_stats: ResidentWindowStats
    # qat_hook 是 routed expert materialize 后处理钩子；未启用 QAT 时为 None。
    qat_hook: "_RoutedExpertQATMaterializeHook | None"
    # manager 负责冻结主干参数 bucket 的 H2D、prefetch 和 evict。
    manager: MultiLayerWindowResidentManager
    # all_layer_types 缓存每层 attention 类型，避免每个 segment 重复读取。
    all_layer_types: tuple[str, ...]
    # cpu_optimizer 是旧主干训练路径遗留字段；LoRA resident 生产路径保持 None。
    cpu_optimizer: CpuAdamWStateStore | None = None
    # _closed 防止 schedule 和异常路径重复释放资源。
    _closed: bool = False

    def store_resident_training_state(self, state: dict[str, Any] | None) -> None:
        # 没有状态字典时无需导出 resident 权重和 optimizer。
        if state is None:
            return
        # 把当前 resident 参数和 CPU optimizer 状态写入调用方字典，供 checkpoint 保存。
        _store_resident_training_state(
            self.resident_non_backbone_modules,
            self.resident_non_backbone_optimizer,
            state,
        )

    def close(self) -> None:
        # close 需要幂等，schedule 正常结束和异常 finally 都可能调用。
        if self._closed:
            return
        # manager 先释放冻结主干 active/prefetched 参数 bucket。
        self.manager.close()
        # 旧主干 optimizer 当前为 None；保留关闭逻辑避免未来恢复时泄漏 worker/buffer。
        if self.cpu_optimizer is not None:
            self.cpu_optimizer.close()
        # 驱逐 resident 训练参数，释放 embedding/norm/lm_head/LoRA/视觉模块等显存。
        self.non_backbone.store.evict_from_model(self.model, self.non_backbone.names)
        # CUDA 路径清理 allocator 并同步。
        if self.resolved_device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.resolved_device)
        # 标记已关闭。
        self._closed = True


def _build_qwen_lora_resident_training_runtime(
        *,
        model_path: str | Path,
        schedule: TrainingScheduleConfig,
        device: torch.device | str,
        dtype: torch.dtype,
        learning_rate: float,
        qat_routed_experts: bool,
        max_resident_parameter_bytes: int | None,
        resident_training_state: dict[str, Any] | None,
        lora_rank: int,
        pinned_frozen_parameter_bytes: int = DEFAULT_PINNED_FROZEN_PARAMETER_BYTES,
) -> _QwenLoraResidentTrainingRuntime:
    # schedule 必须先校验，后续 manager 和 checkpoint segment 都依赖它。
    schedule.validate()

    # model_path 标准化为 Path。
    model_path = Path(model_path)

    # resolved_device 标准化设备。
    resolved_device = _resolve_device(device)

    # ---------------------- 核验算子 ----------------------------------------

    # CUDA 路径检查训练算子并重置显存统计；这是整个 schedule 生命周期的一次性操作。
    if resolved_device.type == "cuda":
        require_training_operator_stack()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(resolved_device)

    # --------------------- 构造meta模型 -------------------------------------

    # 构造统一 meta 模型；Qwen、openpilot_like 视觉模块和 bridge 后续由加载/驻留流程整体 materialize。
    model = GuiVLAModel.from_config_on_meta(model_path=model_path)

    # 给 Qwen 文本主干的非 MoE qkv 投影挂载 resident LoRA adapter。
    lora_summary = attach_qwen_text_qkv_lora(model, rank=lora_rank)

    # 生产策略冻结 Qwen base 主干，只训练 LoRA 和非主干常驻参数。
    trainability = set_trainability_for_lora_resident_training(model)

    # -------------------- 初始化训练参数到CPU和GPU ---------------------------

    # 加载非主干常驻参数到训练设备。
    non_backbone = load_qwen_non_backbone_resident(
        model,
        model_path=model_path,
        device=resolved_device,
        dtype=dtype,
    )

    # ------------------- 构建训练参数优化器(包括H2D stage 和 梯度stage) ----------------------------------

    # 非主干模块默认训练，并复用加载阶段创建的 CPU master store。
    resident_non_backbone_modules, resident_non_backbone_optimizer = _prepare_resident_non_backbone_training(
        model,
        device=resolved_device,
        dtype=dtype,
        learning_rate=learning_rate,
        parameter_store=non_backbone.store,
    )

    # resume 时只在 schedule 初始化阶段恢复一次 resident 参数和 optimizer。
    if resident_training_state is not None:
        _load_resident_training_state(
            resident_non_backbone_modules,
            resident_non_backbone_optimizer,
            resident_training_state,
        )

    # ------------------- 加载冻结参数到CPU -----------------------------------
    # backbone_store 在 runtime 内部加载，外层只传 resume/base 来源，不提前创建主干 store。
    backbone_store, backbone_resident_stats = _load_frozen_backbone_store_from_source(
        model_path=model_path,
        dtype=dtype,
    )

    # ------------------- 设置schedule中最大常驻slot ----------------------------

    # 根据真实 CPU bucket 布局和用户显存预算推导 resident bucket slot 与 checkpoint 重算粒度。
    schedule = _derive_schedule_from_resident_parameter_budget(
        schedule,
        backbone_store,
        max_resident_parameter_bytes=max_resident_parameter_bytes,
    )

    # 派生后再次校验，保证 manager 看到的是最终生产 schedule。
    schedule.validate()

    # 输出最终派生的 resident 配置，供 GUI/日志确认实际训练运行参数。
    LOG.info(
        "qwen_production_derived_schedule="
        "max_resident_parameter_bytes:%s,"
        "resident_bucket_slots:%s,"
        "current_bucket_slots:1,"
        "prefetch_bucket_slots:%s,"
        "checkpoint_recompute_layers:%s",
        0 if max_resident_parameter_bytes is None else max_resident_parameter_bytes,
        estimate_resident_parameter_bucket_slots(schedule),
        estimate_prefetch_parameter_bucket_slots(schedule),
        schedule.checkpoint_recompute_layers,
    )

    # ------------------------- pinned 主干冻结参数 -----------------------------

    # CUDA 训练在 runtime 内部对冻结主干 CPU bucket store 做 pinned host 参数规划。
    if resolved_device.type == "cuda":
        pinned_host_param_budget = _resolve_pinned_host_parameter_budget(
            backbone_store,
            schedule,
            resident_optimizer=resident_non_backbone_optimizer,
            pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
        )

        _apply_pinned_host_parameter_plan(
            backbone_store,
            schedule,
            pinned_host_param_budget
        )

    # qat_hook 用于 routed expert QAT materialize 后处理。
    qat_hook = _build_routed_expert_qat_post_materialize_hook() if qat_routed_experts else None

    # parameter_transfer_pool 是共享 H2D 参数 staging/prefetch slot，整个 schedule 生命周期复用。
    parameter_transfer_pool = _build_shared_parameter_transfer_pool(
        model,
        backbone_store,
        schedule=schedule,
        device=resolved_device,
    )

    # manager 负责按运行 chunk materialize/evict Qwen 层参数。
    manager = build_qwen_safetensors_multi_resident_manager(
        model,
        model_path=model_path,
        schedule=schedule,
        device=resolved_device,
        dtype=dtype,
        override_store=backbone_store,
        post_materialize=qat_hook,
        parameter_transfer_pool=parameter_transfer_pool,
    )

    # all_layer_types 是所有 Qwen 层类型，训练 segment 反复使用。
    all_layer_types = qwen_layer_types(model.qwen.model.language_model)

    # 返回可跨 segment 复用的训练 runtime。
    return _QwenLoraResidentTrainingRuntime(
        model_path=model_path,
        resolved_device=resolved_device,
        dtype=dtype,
        schedule=schedule,
        model=model,
        lora_summary=lora_summary,
        trainability=trainability,
        non_backbone=non_backbone,
        resident_non_backbone_modules=resident_non_backbone_modules,
        resident_non_backbone_optimizer=resident_non_backbone_optimizer,
        backbone_store=backbone_store,
        backbone_resident_stats=backbone_resident_stats,
        qat_hook=qat_hook,
        manager=manager,
        all_layer_types=all_layer_types,
    )


def run_qwen_lora_resident_training_loop(
        *,
        model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
        checkpoint_recompute_layers: int | None = None,
        resident_bucket_slots: int | None = None,
        gradient_accumulation_steps: int = 1,
        steps: int = 2,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        learning_rate: float = 1e-4,
        text_pair_cycler: BatchCycler | None = None,
        qat_routed_experts: bool = False,
        metrics_jsonl_path: str | Path | None = None,
        metrics_run_name: str = "qwen_lora_resident_training_loop",
        metrics_append: bool = False,
        metrics_step_offset: int = 0,
        metrics_epoch_steps: int | None = None,
        metrics_target_steps: int | None = None,
        max_resident_parameter_bytes: int | None = None,
        pinned_frozen_parameter_bytes: int = DEFAULT_PINNED_FROZEN_PARAMETER_BYTES,
        resident_training_state: dict[str, Any] | None = None,
        use_continuous_cache_adapter: bool = False,
        continuous_cache_block_size_tokens: int = 128,
        initial_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
        lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
        runtime: _QwenLoraResidentTrainingRuntime | None = None,
) -> QwenLoraResidentTrainingLoopResult:
    # ------------------ 参数校验与入口配置 ------------------
    # steps 是 loop 总目标 step 数，必须为正。
    if steps <= 0:
        # 0 step 不会产生训练结果。
        raise ValueError("steps must be positive")
    # continuous_cache_block_size_tokens 是 KV block 粒度，必须为正。
    if continuous_cache_block_size_tokens <= 0:
        # 0 token block 无法分配 KV cache。
        raise ValueError("continuous_cache_block_size_tokens must be positive")
    # 生产训练必须由真实训练数据 cycler 提供 batch。
    if text_pair_cycler is None:
        # 不允许退回 synthetic batch。
        raise ValueError("run_qwen_lora_resident_training_loop requires a text_pair_cycler")
    # metrics_step_offset 不能为负。
    if metrics_step_offset < 0:
        # metrics step 需要单调非负。
        raise ValueError("metrics_step_offset cannot be negative")
    # metrics_epoch_steps 若提供必须为正。
    if metrics_epoch_steps is not None and metrics_epoch_steps <= 0:
        # epoch 进度条不能使用非正步数。
        raise ValueError("metrics_epoch_steps must be positive when provided")
    # metrics_target_steps 若提供必须为正。
    if metrics_target_steps is not None and metrics_target_steps <= 0:
        # 目标步数不能为 0 或负数。
        raise ValueError("metrics_target_steps must be positive when provided")
    # lora_rank 控制 Qwen 文本 qkv adapter 宽度，生产训练必须为正。
    if lora_rank <= 0:
        # rank<=0 会使 LoRA 训练路径静默失效。
        raise ValueError("lora_rank must be positive")

    # ------------------ Resident 与设备运行参数解析 ------------------
    # 解析内部 resident bucket 与 checkpoint 参数。
    resident_bucket_slots, checkpoint_recompute_layers = _resolve_resident_and_recompute_layers(
        resident_bucket_slots=resident_bucket_slots,
        checkpoint_recompute_layers=checkpoint_recompute_layers,
    )

    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")

    # ------------------ 训练窗口与数据能力识别 ------------------
    # schedule 描述冻结主干 GPU resident bucket 上限、checkpoint 重算和梯度累积配置。
    schedule = TrainingScheduleConfig(
        resident_bucket_slots=resident_bucket_slots,
        checkpoint_recompute_layers=checkpoint_recompute_layers,
        gradient_accumulation_steps=int(gradient_accumulation_steps),
    )

    # owns_runtime 表示本函数是否负责创建和释放训练 runtime。
    owns_runtime = runtime is None

    # 没有外部 runtime 时，独立调用路径仍可自建一次性 runtime。
    if runtime is None:
        runtime = _build_qwen_lora_resident_training_runtime(
            model_path=model_path,
            schedule=schedule,
            device=device,
            dtype=dtype,
            learning_rate=learning_rate,
            qat_routed_experts=qat_routed_experts,
            max_resident_parameter_bytes=max_resident_parameter_bytes,
            pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
            resident_training_state=resident_training_state,
            lora_rank=lora_rank,
        )

    # 后续训练 loop 全部使用 runtime 中的一次性初始化对象。
    model_path = runtime.model_path
    resolved_device = runtime.resolved_device
    dtype = runtime.dtype
    schedule = runtime.schedule
    model = runtime.model
    lora_summary = runtime.lora_summary
    trainability = runtime.trainability
    non_backbone = runtime.non_backbone
    resident_non_backbone_modules = runtime.resident_non_backbone_modules
    resident_non_backbone_optimizer = runtime.resident_non_backbone_optimizer
    backbone_resident_stats = runtime.backbone_resident_stats
    qat_hook = runtime.qat_hook
    manager = runtime.manager
    cpu_optimizer = runtime.cpu_optimizer
    all_layer_types = runtime.all_layer_types
    # checkpoint_recompute_layers 必须跟随 runtime.schedule，外部 runtime 可能使用不同于默认参数的重算配置。
    checkpoint_recompute_layers = schedule.checkpoint_recompute_layers

    # ------------------ Loop 生命周期资源 ------------------
    # batch_prefetcher 延迟初始化，finally 中需要判空关闭。
    batch_prefetcher: _SessionTrainingBatchPrefetcher | None = None

    # try/finally 确保 batch prefetcher 能在 segment 结束或异常时关闭。
    try:
        # ------------------ Optimizer、resume 与统计容器初始化 ------------------
        # text_model 是 Qwen language_model 主干。
        text_model = model.qwen.model.language_model

        # start_step 是本 loop 实际开始的全局 step。
        start_step = 0

        # losses 收集本次训练片段内新增 loss。
        losses: list[float] = []

        # 目标 steps 必须大于已恢复 step。
        if start_step >= steps:
            # 否则没有剩余训练步可跑。
            raise ValueError(f"steps must be greater than resumed global_step={start_step}")

        # seq_lens 收集每步真实序列长度 T。
        seq_lens: list[int] = []

        # batch_sizes 收集每步真实 batch 行数 B。
        batch_sizes: list[int] = []

        # 主干冻结后没有主干 CPU optimizer 更新或梯度桶统计。
        # checkpoint_paths 收集本 loop 保存的 checkpoint。
        checkpoint_paths: list[Path] = []

        # reusable_prefix_state 是跨 step 复用的 committed prefix KV/cache 状态。
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None = initial_reusable_prefix_state

        # batch_prefetcher 负责在 CPU 侧异步准备下一批 session batch。
        batch_prefetcher = _SessionTrainingBatchPrefetcher()

        # metrics_writer 写 JSONL。
        metrics_writer = TrainingMetricsJsonlWriter(metrics_jsonl_path,
                                                    append=metrics_append) if metrics_jsonl_path is not None else None
        # writer 为 None 时使用空上下文，统一 with 结构。
        with (metrics_writer if metrics_writer is not None else _NullContext()) as writer:
            # ------------------ 主 step 循环 ------------------
            # 逐 step 训练。
            for step_index in range(start_step, steps):
                # step_iteration_started 用于统计整个 loop iteration 耗时。
                step_iteration_started = perf_counter()

                # step_profile 根据环境变量决定是否记录详细阶段耗时/显存。
                step_profile = _TrainStepProfiler(
                    enabled=_train_profile_enabled_for_loop_step(step_index),
                    device=resolved_device,
                )
                # ------------------ 获取当前训练 batch ------------------

                # batch_for_step 阶段包含 prefetch 消费和必要时同步构造 batch。
                with step_profile.stage("batch_for_step"):
                    # resident non-backbone 训练会持有视觉/梯度状态；这里直接同步构造当前 batch。
                    batch = _cycler_batch_for_training_step(
                        text_pair_cycler,
                        step_index,
                        reusable_prefix_state=reusable_prefix_state if use_continuous_cache_adapter else None,
                    )

                # cycler 必须返回真实 batch。
                if batch is None:
                    # 生产路径没有 synthetic batch fallback。
                    raise RuntimeError("training batch cycler returned no batch")

                # batch_metrics 来自 cycler 最近一次 batch 的 session/epoch 信息。
                batch_metrics = _cycler_metrics_for_last_batch(text_pair_cycler)

                # train_batch 默认就是完整 batch；continuous cache 开启后会替换为 suffix batch。
                train_batch = batch

                # cache_params 是传给 Qwen forward 的 past_key_values/cache adapter。
                cache_params = None

                # prepared_cache_batch_for_release 用于 step 后释放 working KV blocks。
                prepared_cache_batch_for_release: _QwenPreparedContinuousCacheBatch | None = None

                # ------------------ Continuous cache / KV prefix 准备 ------------------
                # continuous_cache_metrics 是写入 metrics JSONL 的 cache 统计字段。
                continuous_cache_metrics: dict[str, Any] = {
                    "continuous_cache_adapter": bool(use_continuous_cache_adapter),
                    "continuous_cache_block_size_tokens": continuous_cache_block_size_tokens if use_continuous_cache_adapter else None,
                    "full_batch_seq_len": None if batch is None else int(batch.input_ids.shape[1]),
                    "full_batch_nonpad_tokens": None if batch is None else int(batch.attention_mask.sum().item()),
                    "continuous_cache_prefix_replayed": False,
                    "continuous_cache_prefix_reused": False,
                    "cache_replay_prefix_tokens": 0,
                    "cache_delta_tokens": 0,
                    "cache_train_suffix_tokens": 0,
                    "cache_base_seq_len": 0,
                    "cache_working_kv_blocks": 0,
                    "cache_safe_commit_sample_index": None,
                    "cache_safe_commit_total_tokens": 0,
                    "cache_safe_commit_suffix_tokens": 0,
                    "cache_safe_commit_history_slots": 0,
                    "cache_safe_commit_suffix_history_slots": 0,
                    "loaded_history_start_slots": 0 if batch is None or not getattr(batch,
                                                                                    "loaded_history_start_lengths",
                                                                                    ()) else max(
                        int(value) for value in batch.loaded_history_start_lengths),
                    "loaded_history_slots": 0 if batch is None or batch.history_clips is None else int(
                        batch.history_clips.shape[1]),
                    "cache_safe_commit_applied": False,
                    "cache_committed_base_seq_len": 0,
                    "cache_kept_working_kv_blocks": 0,
                    "cache_skipped_reason": None,
                }
                # 开启 continuous cache 时，将共享 prefix 转成 cache，只训练 suffix。
                if use_continuous_cache_adapter:
                    # 有非零 prefix 时，准备/复用 committed prefix cache。
                    if batch is not None and batch.continuous_prefix_lengths and int(
                            batch.continuous_prefix_lengths[0]) > 0:

                        # continuous_cache_prepare 阶段可能 replay prefix 或复用 reusable_prefix_state。
                        with step_profile.stage("continuous_cache_prepare"):

                            # prepared_cache_batch 包含 suffix batch、cache adapter 和 safe commit 边界。
                            prepared_cache_batch = _prepare_qwen_session_continuous_cache_training_batch(
                                model=model,
                                manager=manager,
                                schedule=schedule,
                                batch=batch,
                                cache_block_size_tokens=continuous_cache_block_size_tokens,
                                cache_reserved_context_tokens=getattr(text_pair_cycler, "max_context_tokens", None),
                                state_id=f"step-{step_index}-prefix",
                                device=resolved_device,
                                dtype=dtype,
                                reusable_prefix_state=reusable_prefix_state,
                                profiler=step_profile,
                            )

                        # 保存引用，step 结束后需要释放 working KV blocks。
                        prepared_cache_batch_for_release = prepared_cache_batch

                        # train_batch 替换为 suffix-only batch，形状 [B, T_suffix]。
                        train_batch = prepared_cache_batch.suffix_batch

                        # cache_params 是 suffix forward 使用的 cache adapter。
                        cache_params = prepared_cache_batch.suffix_cache_build.adapter

                        # safe_commit 描述本 step 后可提交到 reusable prefix 的边界。
                        safe_commit = getattr(prepared_cache_batch, "safe_commit_boundary", None)

                        # prefix 没复用时，需要用 replay 得到的 committed state 生成新的 reusable state。
                        if not prepared_cache_batch.prefix_reused:
                            # reusable_prefix_state 记录当前 batch prefix 的 committed cache。
                            reusable_prefix_state = _make_reusable_prefix_state(
                                batch,
                                prepared_cache_batch.committed_prefix_state,
                            )

                        # 更新 continuous cache metrics。
                        continuous_cache_metrics.update(
                            {
                                "continuous_cache_prefix_replayed": not prepared_cache_batch.prefix_reused,
                                "continuous_cache_prefix_reused": prepared_cache_batch.prefix_reused,
                                "cache_replay_prefix_tokens": prepared_cache_batch.prefix_token_count,
                                "cache_delta_tokens": prepared_cache_batch.delta_token_count,
                                "cache_train_suffix_tokens": int(train_batch.input_ids.shape[1]),
                                "cache_base_seq_len": prepared_cache_batch.suffix_cache_build.adapter.get_seq_length(0),
                                "cache_working_kv_blocks": _qwen_working_block_count(
                                    prepared_cache_batch.suffix_cache_build.full_kv_working_block_table),
                                "cache_safe_commit_sample_index": None if safe_commit is None else safe_commit.sample_index,
                                "cache_safe_commit_total_tokens": 0 if safe_commit is None else safe_commit.total_token_count,
                                "cache_safe_commit_suffix_tokens": 0 if safe_commit is None else safe_commit.suffix_token_count,
                                "cache_safe_commit_history_slots": 0 if safe_commit is None else safe_commit.history_count,
                                "cache_safe_commit_suffix_history_slots": 0 if safe_commit is None else safe_commit.suffix_history_count,
                            }
                        )

                    # 有 prefix metadata 但 prefix 长度为 0 时，不需要构建 prefix cache。
                    elif batch is not None and batch.continuous_prefix_lengths:
                        # 记录 zero_prefix 原因，仍直接训练完整 batch。
                        continuous_cache_metrics.update(
                            {
                                "cache_train_suffix_tokens": int(batch.input_ids.shape[1]),
                                "cache_skipped_reason": "zero_prefix",
                            }
                        )
                    else:
                        # 没有 continuous metadata 时，为普通 batch 分配空 base cache。
                        effective_batch_size = int(batch.input_ids.shape[0])

                        # effective_seq_len 是普通 batch 的训练 token 长度。
                        effective_seq_len = int(batch.input_ids.shape[1])

                        # 当前普通 continuous cache 路径只支持 batch size 1。
                        if effective_batch_size != 1:
                            # 避免不同样本互相看到时语义错误。
                            raise RuntimeError(
                                "Qwen continuous cache train-step currently supports batch size 1 without continuous metadata")

                        # 分配空 committed cache 和 suffix working cache。
                        with step_profile.stage("continuous_cache_allocate_empty"):
                            # cache_build 包含 adapter 和 full attention working block table。
                            cache_build = build_qwen_continuous_cache_adapter(
                                text_config=text_model.config,
                                suffix_token_count=effective_seq_len,
                                kv_block_size_tokens=continuous_cache_block_size_tokens,
                                batch_size=effective_batch_size,
                                device=resolved_device,
                                layer_types=all_layer_types,
                                base_full_kv_token_count=0,
                                full_kv_dtype=dtype,
                                linear_conv_dtype=dtype,
                                linear_recurrent_dtype=torch.float32,
                            )

                        # cache_params 传入训练 step。
                        cache_params = cache_build.adapter

                        # 记录普通 batch 的 cache 使用情况。
                        continuous_cache_metrics.update(
                            {
                                "cache_train_suffix_tokens": effective_seq_len,
                                "cache_working_kv_blocks": _qwen_working_block_count(
                                    cache_build.full_kv_working_block_table),
                            }
                        )
                # ------------------ 下一批数据预取策略 ------------------
                # resident non-backbone 必训时，避免异步 batch 持有过多图像/显存相关状态。
                batch_prefetcher.close()

                # ------------------ 单步训练执行 ------------------
                # train_step_started 用于统计纯训练 step 耗时。
                train_step_started = perf_counter()
                # step_process_memory 记录当前进程实际显存采样结果。
                step_process_memory: _CudaProcessMemorySampleResult | None = None
                # CUDA 路径启动当前进程显存采样器。
                step_process_sampler = (
                    _CudaProcessMemorySampler(resolved_device,
                                              interval_seconds=_cuda_process_memory_sample_interval_seconds()).start()
                    if resolved_device.type == "cuda"
                    else None
                )
                # keep_working_blocks 是 safe commit 后暂时保留的 KV block。
                keep_working_blocks: tuple[int, ...] = ()
                # gradient_accumulation_steps 控制多少个 micro-batch 后才执行一次 CPU AdamW 更新。
                gradient_accumulation_steps = int(max(1, schedule.gradient_accumulation_steps))
                # accumulation_relative_step 是当前 loop 内相对步号，用于跨 resume 后从新累积窗口开始。
                accumulation_relative_step = step_index - start_step
                # accumulation_cycle_start 是当前累积窗口的全局 step 起点。
                accumulation_cycle_start = step_index - (accumulation_relative_step % gradient_accumulation_steps)
                # accumulation_cycle_end 是当前累积窗口的开区间终点，最后一个窗口允许不足 N 步。
                accumulation_cycle_end = min(steps, accumulation_cycle_start + gradient_accumulation_steps)
                # accumulation_scale 是本窗口真实 micro-batch 数，loss.backward 前按它缩放。
                accumulation_scale = max(1, accumulation_cycle_end - accumulation_cycle_start)
                # reset_resident_gradients 只在累积窗口第一步清空梯度。
                reset_resident_gradients = step_index == accumulation_cycle_start
                # apply_resident_optimizer 只在累积窗口最后一步执行 D2H、CPU AdamW 和 H2D reload。
                apply_resident_optimizer = step_index + 1 >= accumulation_cycle_end
                # 训练 step 和释放 cache block 必须成对执行。
                try:
                    # 执行一次 Qwen 训练 step，返回 loss、梯度桶、profile 等内部结果。
                    step = _qwen_train_step_once(
                        model=model,
                        manager=manager,
                        cpu_optimizer=cpu_optimizer,
                        schedule=schedule,
                        checkpoint_recompute_layers=checkpoint_recompute_layers,
                        device=resolved_device,
                        batch=train_batch,
                        resident_non_backbone_optimizer=resident_non_backbone_optimizer,
                        cache_params=cache_params,
                        profile_enabled=step_profile.enabled,
                        reset_resident_gradients=reset_resident_gradients,
                        apply_resident_optimizer=apply_resident_optimizer,
                        gradient_accumulation_scale=accumulation_scale,
                    )
                    # 有 prepared continuous cache 时，训练后尝试提交 safe boundary。
                    if prepared_cache_batch_for_release is not None:
                        # safe_commit_result 包含新 committed state 和需要保留的 working blocks。
                        safe_commit_result = _commit_qwen_safe_boundary_working_state(
                            prepared_cache_batch_for_release,
                            state_id=f"step-{step_index}-safe-commit",
                        )
                        # None 表示本 step 没有可提交边界。
                        if safe_commit_result is not None:
                            # committed_safe_state 是 safe boundary 对应的新 base_state。
                            committed_safe_state, keep_working_blocks = safe_commit_result
                            # safe_commit_boundary 是边界元数据。
                            safe_commit_boundary = prepared_cache_batch_for_release.safe_commit_boundary
                            # 有结果却没有边界是内部错误。
                            if safe_commit_boundary is None:
                                # 这会破坏 reusable prefix cache 语义。
                                raise RuntimeError("safe commit result missing boundary metadata")
                            # 以 safe boundary 构造新的 reusable prefix state。
                            reusable_prefix_state = _make_reusable_prefix_state_at_boundary(
                                batch,
                                committed_safe_state,
                                history_count=int(safe_commit_boundary.history_count),
                                sample_index=int(safe_commit_boundary.sample_index),
                            )
                            # 更新 metrics 中的 safe commit 信息。
                            continuous_cache_metrics.update(
                                {
                                    "cache_safe_commit_applied": True,
                                    "cache_committed_base_seq_len": int(committed_safe_state.context_token_count),
                                    "cache_kept_working_kv_blocks": len(keep_working_blocks),
                                }
                            )
                finally:
                    # ------------------ 单步临时资源清理 ------------------
                    # sampler_errors 收集显存采样线程异常。
                    sampler_errors: list[BaseException] = []
                    # 停止当前进程显存采样器。
                    if step_process_sampler is not None:
                        # stop 会返回 peak/end/sample_count。
                        try:
                            # 保存采样结果。
                            step_process_memory = step_process_sampler.stop()
                        except BaseException as exc:
                            # 采样异常延后到清理后再抛。
                            sampler_errors.append(exc)
                    # continuous cache working blocks 需要在 step 后释放。
                    if prepared_cache_batch_for_release is not None:
                        # keep_blocks 会保留 safe commit 后仍被 reusable state 引用的 blocks。
                        _release_qwen_suffix_working_blocks(
                            prepared_cache_batch_for_release.suffix_cache_build,
                            keep_blocks=keep_working_blocks,
                        )
                    # 清理 step 中产生的临时 CUDA/Python 状态。
                    _qwen_train_step_cleanup(resolved_device)
                    # 如果采样器异常，清理后抛出。
                    if sampler_errors:
                        # 保留原异常作为 cause。
                        raise RuntimeError("CUDA memory sampler failed") from sampler_errors[0]

                # ------------------ 训练结果与 profile 汇总 ------------------
                # train_step_seconds 是纯训练 step 耗时。
                train_step_seconds = perf_counter() - train_step_started
                # step_seconds 是本 iteration 总耗时。
                step_seconds = perf_counter() - step_iteration_started
                # train_step_profile 是 _qwen_train_step_once 内部 profile。
                train_step_profile = step.profile if isinstance(step.profile, dict) else {}
                # train_step_stage_seconds 是训练 step 内部各阶段耗时。
                train_step_stage_seconds = train_step_profile.get("stage_seconds", {}) if train_step_profile else {}
                # 有 profile 时合并 loop 外层和 train_step 内层 profile。
                if step_profile.enabled or train_step_stage_seconds:
                    # loop_profile 是 batch/cache prepare 等外层 profile。
                    loop_profile = step_profile.to_metrics()
                    # combined_stage_seconds 以外层阶段为基础。
                    combined_stage_seconds = dict(loop_profile.get("stage_seconds", {}))
                    # 合并 train_step 内层阶段，并加 train_step. 前缀。
                    combined_stage_seconds.update(
                        {
                            f"train_step.{name}": value
                            for name, value in train_step_stage_seconds.items()
                        }
                    )
                    # combined_stage_allocated 合并各阶段结束时 allocator 分配量。
                    combined_stage_allocated = dict(loop_profile.get("stage_cuda_allocated_bytes", {}))
                    # 合并 train_step 内层 allocator 分配量。
                    combined_stage_allocated.update(
                        {
                            f"train_step.{name}": value
                            for name, value in train_step_profile.get("stage_cuda_allocated_bytes", {}).items()
                        }
                    )
                    # combined_stage_peak 合并各阶段 PyTorch allocator 峰值。
                    combined_stage_peak = dict(loop_profile.get("stage_cuda_peak_allocated_bytes", {}))
                    # 合并 train_step 内层峰值。
                    combined_stage_peak.update(
                        {
                            f"train_step.{name}": value
                            for name, value in train_step_profile.get("stage_cuda_peak_allocated_bytes", {}).items()
                        }
                    )
                    # profile_metrics 是写入 metrics 的 profile 对象。
                    profile_metrics = {
                        "enabled": True,
                        "stage_seconds": combined_stage_seconds,
                        "stage_cuda_allocated_bytes": combined_stage_allocated,
                        "stage_cuda_peak_allocated_bytes": combined_stage_peak,
                        "profiled_stage_seconds_total": sum(combined_stage_seconds.values()),
                    }
                else:
                    # 未启用 profile 时不写 profile 字段。
                    profile_metrics = {}
                # 记录本 step loss。
                losses.append(step.loss)
                # 记录本 step 真实序列长度。
                seq_lens.append(step.seq_len)
                # 记录本 step 真实 batch 行数。
                batch_sizes.append(step.batch_size)
                # completed_step 是 1-based 训练进度。
                completed_step = step_index + 1
                # checkpoint_path 仅在本 step 保存 checkpoint 时非空。
                checkpoint_path: Path | None = None

                # ------------------ Metrics JSONL 写出 ------------------
                # 有 metrics writer 时写一条 JSONL。
                if writer is not None:
                    # metric_step 加上外部 offset，便于跨窗口/epoch 汇总。
                    metric_step = metrics_step_offset + completed_step
                    # metric_payload 是 GUI/日志消费的指标字典。
                    metric_payload: dict[str, Any] = {
                        "batch_source": "training_cycler",
                        "trainable_parameter_policy": "lora_qkv_plus_resident_non_backbone",
                        "frozen_backbone_layers": schedule.num_layers,
                        "resident_chunk_layers": RESIDENT_COMPUTE_CHUNK_LAYERS,
                        "resident_bucket_slots": schedule.resident_bucket_slots,
                        "prefetch_bucket_slots": estimate_prefetch_parameter_bucket_slots(schedule),
                        "resident_chunk_count": len(schedule.windows()),
                        "seq_len": step.seq_len,
                        "batch_size": step.batch_size,
                        "step_seconds": step_seconds,
                        "train_step_seconds": train_step_seconds,
                        "resident_update_params": step.resident_update_params,
                        "resident_optimizer_step_applied": step.resident_optimizer_step_applied,
                        "gradient_accumulation_steps": gradient_accumulation_steps,
                        "gradient_accumulation_scale": accumulation_scale,
                        "gradient_accumulation_position": (step_index - accumulation_cycle_start) + 1,
                        "resident_optimizer_state_tensors": step.resident_optimizer_state_tensors,
                        "resident_optimizer_state_numel": step.resident_optimizer_state_numel,
                        "lora_rank": lora_summary.rank,
                        "lora_parameter_count": lora_summary.parameter_count,
                        "trainable_parameter_count": trainability.trainable_params,
                        "trainable_lora_parameter_count": trainability.trainable_lora_params,
                        "qat_routed_experts": qat_routed_experts,
                        "qat_materialized_tensors": 0 if qat_hook is None else qat_hook.quantized_tensors,
                        "qat_materialized_params": 0 if qat_hook is None else qat_hook.quantized_params,
                        "checkpoint_path": checkpoint_path,
                        "cuda_allocated_bytes": _cuda_allocated_bytes(resolved_device),
                        "cuda_peak_allocated_bytes": _cuda_peak_allocated_bytes(resolved_device),
                        "cuda_reserved_bytes": _cuda_reserved_bytes(resolved_device),
                        "cuda_peak_reserved_bytes": _cuda_peak_reserved_bytes(resolved_device),
                        "cuda_global_used_bytes": 0,
                        "cuda_global_free_bytes": 0,
                        "cuda_global_peak_used_bytes": 0,
                        "cuda_global_min_free_bytes": 0,
                        "cuda_global_total_bytes": 0,
                        "cuda_global_sample_count": 0,
                        "cuda_process_used_bytes": 0 if step_process_memory is None else step_process_memory.end_used_bytes,
                        "cuda_process_peak_used_bytes": 0 if step_process_memory is None else step_process_memory.peak_used_bytes,
                        "cuda_process_sample_count": 0 if step_process_memory is None else step_process_memory.sample_count,
                        "loss_skipped": step.loss_skipped,
                    }
                    # 合并 cycler/session 指标。
                    metric_payload.update(batch_metrics)
                    # 合并 continuous cache 指标。
                    metric_payload.update(continuous_cache_metrics)
                    # 有 profile 时写入 profile 子对象。
                    if profile_metrics:
                        # profile 包含阶段耗时和显存采样信息。
                        metric_payload["profile"] = profile_metrics
                    # 有 epoch 步数时写入 epoch 进度。
                    if metrics_epoch_steps is not None:
                        # epoch 从 1 开始，epoch_position 也是 1-based。
                        metric_payload.update(
                            {
                                "epoch": (metric_step - 1) // metrics_epoch_steps + 1,
                                "epoch_position": (metric_step - 1) % metrics_epoch_steps + 1,
                                "epoch_steps": metrics_epoch_steps,
                            }
                        )
                    # 有总目标步数时写入 target_steps。
                    if metrics_target_steps is not None:
                        # GUI 用它渲染总体进度。
                        metric_payload["target_steps"] = metrics_target_steps
                    # 写出本 step metrics JSONL。
                    writer.write(
                        TrainingMetricsRecord(
                            run=metrics_run_name,
                            step=metric_step,
                            loss=step.loss,
                            metrics=metric_payload,
                        )
                    )
                    # CLI 演示需要看到训练持续推进；每 step 输出一条紧凑进度日志。
                    loss_text = "skipped" if step.loss_skipped else f"{float(step.loss):.6f}"
                    # 这里使用进程口径峰值显存，和 GUI/metrics 的训练进程峰值定义一致。
                    peak_gib = (
                        0.0
                        if step_process_memory is None
                        else float(step_process_memory.peak_used_bytes) / 1024 ** 3
                    )
                    LOG.info(
                        "qwen_train_step_progress="
                        "step:%s,"
                        "loss:%s,"
                        "step_seconds:%.3f,"
                        "train_seconds:%.3f,"
                        "optimizer:%s,"
                        "batch:%s,"
                        "seq_len:%s,"
                        "peak_gib:%.3f",
                        metric_step,
                        loss_text,
                        step_seconds,
                        train_step_seconds,
                        bool(step.resident_optimizer_step_applied),
                        step.batch_size,
                        step.seq_len,
                        peak_gib,
                    )

        # ------------------ 正常结束后的资源收尾 ------------------
        # 如果调用方传入 resident_training_state，则把 resident 非主干训练状态写回。
        LOG.info("qwen_resident_state_snapshot=started")
        runtime.store_resident_training_state(resident_training_state)
        LOG.info("qwen_resident_state_snapshot=finished")

        # ------------------ 返回 loop 汇总结果 ------------------
        # 返回训练 loop 汇总结果。
        return QwenLoraResidentTrainingLoopResult(
            model_path=model_path,
            device=str(resolved_device),
            dtype=str(dtype),
            start_step=start_step,
            end_step=steps,
            seq_len=max(seq_lens) if seq_lens else 0,
            batch_size=max(batch_sizes) if batch_sizes else 0,
            steps=steps,
            losses=tuple(losses),
            checkpoint_paths=tuple(checkpoint_paths),
            metrics_path=Path(metrics_jsonl_path) if metrics_jsonl_path is not None else None,
            non_backbone=non_backbone.stats,
            backbone_resident=backbone_resident_stats,
            resident_chunk_count=len(
                _layer_span_chunks(
                    start=0,
                    end_exclusive=schedule.num_layers,
                    chunk_size=RESIDENT_COMPUTE_CHUNK_LAYERS,
                    layer_types=all_layer_types,
                )
            ),
            resident_update_params=int(resident_non_backbone_optimizer.last_update.updated_params),
            resident_optimizer_state_tensors=_optimizer_state_tensor_count(resident_non_backbone_optimizer),
            resident_optimizer_state_numel=_optimizer_state_numel(resident_non_backbone_optimizer),
            qat_materialized_tensors=0 if qat_hook is None else qat_hook.quantized_tensors,
            qat_materialized_params=0 if qat_hook is None else qat_hook.quantized_params,
            cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
            cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
            final_reusable_prefix_state=reusable_prefix_state,
        )
    finally:
        # ------------------ 异常路径兜底清理 ------------------
        # 关闭 batch prefetcher，等待/取消后台任务。
        if batch_prefetcher is not None:
            # 防止后台线程在函数返回后继续持有 batch。
            batch_prefetcher.close()
        # 独立调用路径由本函数创建 runtime，因此也由本函数释放；schedule 路径在外层统一释放。
        if owns_runtime and runtime is not None:
            runtime.close()


def train_qwen_lora_resident_schedule(
        *,
        model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
        schedule: TrainingScheduleConfig,
        total_steps: int,
        text_pair_cycler: BatchCycler,
        metrics_jsonl_path: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        learning_rate: float = 1e-4,
        qat_routed_experts: bool = False,
        max_resident_parameter_bytes: int | None = None,
        pinned_frozen_parameter_bytes: int = DEFAULT_PINNED_FROZEN_PARAMETER_BYTES,
        resident_training_state: dict[str, Any] | None = None,
        epoch_steps: int | None = None,
        initial_completed_epochs: int = 0,
        initial_epoch_step: int = 0,
        metrics_total_target_steps: int | None = None,
        on_epoch_complete: Callable[[int], None] | None = None,
        fixed_step_save_interval_steps: int = 0,
        on_fixed_step_complete: Callable[
                                    [int, int, int, _QwenReusableContinuousPrefixState | None,
                                     CpuMasterParameterStore], None
                                ] | None = None,
        initial_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
        use_continuous_cache_adapter: bool = False,
        continuous_cache_block_size_tokens: int = 128,
        lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
) -> QwenLoraResidentScheduleResult:
    # LoRA resident schedule 必须由真实 cycler 提供数据。
    if text_pair_cycler is None:
        # 不允许回退 synthetic 数据。
        raise ValueError("train_qwen_lora_resident_schedule requires a text_pair_cycler")
    # LoRA resident schedule 必须写 metrics。
    if metrics_jsonl_path is None:
        # GUI 依赖 metrics JSONL 渲染训练状态。
        raise ValueError("train_qwen_lora_resident_schedule requires metrics_jsonl_path")
    # total_steps 必须为正。
    if total_steps <= 0:
        # 0 step 没有训练意义。
        raise ValueError("total_steps must be positive")
    # epoch_steps 若提供必须为正。
    if epoch_steps is not None and epoch_steps <= 0:
        # epoch 长度不能为 0。
        raise ValueError("epoch_steps must be positive when provided")
    # initial_completed_epochs 不能为负。
    if initial_completed_epochs < 0:
        # 已完成 epoch 数不能为负。
        raise ValueError("initial_completed_epochs cannot be negative")
    # initial_epoch_step 不能为负。
    if initial_epoch_step < 0:
        # 当前 epoch 内 step 不能为负。
        raise ValueError("initial_epoch_step cannot be negative")
    # 如果给出 epoch_steps，当前 epoch 位置必须小于 epoch 长度。
    if epoch_steps is not None and initial_epoch_step >= epoch_steps:
        # 等于或超过时应折算为 completed_epochs。
        raise ValueError("initial_epoch_step must be smaller than epoch_steps")
    # metrics_total_target_steps 若提供必须为正。
    if metrics_total_target_steps is not None and metrics_total_target_steps <= 0:
        # 目标总步数不能为 0。
        raise ValueError("metrics_total_target_steps must be positive when provided")
    # fixed_step_save_interval_steps 不能为负。
    if fixed_step_save_interval_steps < 0:
        # 负保存间隔没有语义。
        raise ValueError("fixed_step_save_interval_steps cannot be negative")
    # continuous cache block 大小必须为正。
    if continuous_cache_block_size_tokens <= 0:
        # 0 token block 无法分配 KV cache。
        raise ValueError("continuous_cache_block_size_tokens must be positive")
    # LoRA rank 必须为正，否则 resident adapter 路径没有可训练参数。
    if lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    # 校验 schedule。
    schedule.validate()

    # model_path 标准化为 Path。
    model_path = Path(model_path)

    # metrics_path 标准化为 Path。
    metrics_path = Path(metrics_jsonl_path)

    # remaining 是剩余待训练 step 数。
    remaining = int(total_steps)

    # completed_steps 是本次函数调用内已完成 step 数。
    completed_steps = 0

    # 有 epoch_steps 时，把初始 epoch 进度折算成 metrics 绝对偏移。
    if epoch_steps is not None:
        # 已完成 epoch 贡献 initial_completed_epochs * epoch_steps。
        metrics_absolute_step_offset = initial_completed_epochs * epoch_steps
    else:
        # 没有 epoch 概念时，绝对偏移从 0 开始。
        metrics_absolute_step_offset = 0

    # 加上当前 epoch 内已完成位置。
    metrics_absolute_step_offset += initial_epoch_step

    # metrics_target_steps 是 GUI 总目标步数。
    metrics_target_steps = metrics_total_target_steps or metrics_absolute_step_offset + int(total_steps)

    # segment_index 记录已执行的 loop segment 数。
    segment_index = 0

    # results 收集每个 segment 的训练结果。
    results: list[QwenLoraResidentTrainingLoopResult] = []

    # reusable_prefix_state 在 continuous cache 开启时跨 segment 传递。
    reusable_prefix_state: _QwenReusableContinuousPrefixState | None = (
        initial_reusable_prefix_state if use_continuous_cache_adapter else None
    )

    # current_completed_epochs 是训练开始时已完成 epoch 数。
    current_completed_epochs = int(initial_completed_epochs)

    # current_epoch_step 是当前 epoch 内位置。
    current_epoch_step = int(initial_epoch_step)

    # schedule_runtime 承载模型、参数 store、resident manager 和 optimizer，整个训练任务只初始化一次。
    schedule_runtime = _build_qwen_lora_resident_training_runtime(
        model_path=model_path,
        schedule=schedule,
        device=device,
        dtype=dtype,
        learning_rate=learning_rate,
        qat_routed_experts=qat_routed_experts,
        max_resident_parameter_bytes=max_resident_parameter_bytes,
        pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
        resident_training_state=resident_training_state,
        lora_rank=lora_rank,
    )

    try:
        # 持续切 segment，直到 total_steps 完成。
        while remaining > 0:
            # 默认本 segment 最多受 remaining 限制。
            epoch_step_remaining = remaining

            # 只有存在 epoch 回调时，segment 才需要卡在 epoch 边界；否则 epoch 只用于 metrics 进度。
            if on_epoch_complete is not None and epoch_steps is not None:
                # 计算当前 epoch 剩余 step。
                epoch_step_remaining = epoch_steps - current_epoch_step if current_epoch_step else epoch_steps

            # fixed_step_remaining 默认不限制。
            fixed_step_remaining = remaining

            # 如果启用固定 step 保存回调，segment 不跨越保存边界。
            if fixed_step_save_interval_steps > 0 and on_fixed_step_complete is not None:
                # position_in_save_window 是当前绝对 step 在保存窗口内的位置。
                position_in_save_window = (
                                                  metrics_absolute_step_offset + completed_steps
                                          ) % fixed_step_save_interval_steps

                # fixed_step_remaining 是到下一个固定保存点的剩余 step。
                fixed_step_remaining = (
                    fixed_step_save_interval_steps - position_in_save_window
                    if position_in_save_window
                    else fixed_step_save_interval_steps
                )

            # segment_steps 取剩余总步数、epoch 边界、固定保存边界的最小值。
            segment_steps = min(remaining, epoch_step_remaining, fixed_step_remaining)

            # 执行一个不跨边界的训练 segment。
            segment_result = run_qwen_lora_resident_training_loop(
                model_path=model_path,
                checkpoint_recompute_layers=schedule.checkpoint_recompute_layers,
                resident_bucket_slots=schedule.resident_bucket_slots,
                gradient_accumulation_steps=schedule.gradient_accumulation_steps,
                steps=segment_steps,
                device=device,
                dtype=dtype,
                learning_rate=learning_rate,
                text_pair_cycler=text_pair_cycler,
                qat_routed_experts=qat_routed_experts,
                metrics_jsonl_path=metrics_path,
                metrics_run_name="qwen_lora_resident_schedule",
                metrics_append=segment_index > 0 or metrics_absolute_step_offset > 0,
                metrics_step_offset=metrics_absolute_step_offset + completed_steps,
                metrics_epoch_steps=epoch_steps,
                metrics_target_steps=metrics_target_steps,
                resident_training_state=resident_training_state,
                pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
                use_continuous_cache_adapter=use_continuous_cache_adapter,
                continuous_cache_block_size_tokens=continuous_cache_block_size_tokens,
                initial_reusable_prefix_state=reusable_prefix_state if use_continuous_cache_adapter else None,
                lora_rank=lora_rank,
                runtime=schedule_runtime,
            )

            # continuous cache 开启时，从 segment_result 取最新 reusable prefix state。
            reusable_prefix_state = (
                getattr(segment_result, "final_reusable_prefix_state", None)
                if use_continuous_cache_adapter
                else None
            )

            # 返回结果中不保留大型 prefix state，避免 results 持有 KV/cache 引用。
            if isinstance(segment_result, QwenLoraResidentTrainingLoopResult):
                # replace 只清空 final_reusable_prefix_state 字段。
                results.append(replace(segment_result, final_reusable_prefix_state=None))
            else:
                # 兼容非标准结果对象。
                results.append(segment_result)

            # 扣减剩余总 step。
            remaining -= segment_steps

            # 累加本次调用内完成 step。
            completed_steps += segment_steps

            # absolute_completed_step 是包含 resume 初始偏移的绝对进度。
            absolute_completed_step = metrics_absolute_step_offset + completed_steps

            # reached_epoch_boundary 标记本 segment 是否到达 epoch 边界。
            reached_epoch_boundary = False

            # 更新 epoch 进度。
            if epoch_steps is not None:
                # 当前 epoch 内位置前进 segment_steps。
                current_epoch_step += segment_steps

                # 到达或跨过 epoch 边界时折算 completed_epochs。
                if current_epoch_step >= epoch_steps:
                    # 可能一次 segment 正好完成一个 epoch。
                    current_completed_epochs += current_epoch_step // epoch_steps

                    # 保留下一 epoch 内剩余位置。
                    current_epoch_step = current_epoch_step % epoch_steps

                    # 标记到达 epoch 边界。
                    reached_epoch_boundary = True

            # 到达固定 step 保存点时调用保存回调。
            if (
                    fixed_step_save_interval_steps > 0
                    and on_fixed_step_complete is not None
                    and absolute_completed_step > 0
                    and absolute_completed_step % fixed_step_save_interval_steps == 0
            ):
                # 回调负责保存全量生产 checkpoint。
                on_fixed_step_complete(
                    current_completed_epochs,
                    current_epoch_step,
                    absolute_completed_step,
                    reusable_prefix_state if use_continuous_cache_adapter else None,
                    schedule_runtime.backbone_store,
                )

            # 到达 epoch 边界时调用 epoch 完成回调。
            if reached_epoch_boundary and on_epoch_complete is not None:
                # 回调负责记录 epoch 级状态。
                on_epoch_complete(current_completed_epochs)

            # segment_index 递增，用于 metrics_append 判断。
            segment_index += 1

    finally:
        # 整个 schedule 生命周期结束后统一释放模型参数、manager、transfer pool 和 resident 显存。
        schedule_runtime.close()

    # device_name 优先取最后一个 segment 的实际设备。
    device_name = results[-1].device if results else str(_resolve_device(device))

    # 返回 LoRA resident schedule 汇总结果。
    return QwenLoraResidentScheduleResult(
        model_path=model_path,
        device=device_name,
        dtype=str(dtype),
        total_steps=total_steps,
        step_results=tuple(results),
        metrics_path=metrics_path,
    )


def _qwen_layer_attention_mask(
        text_model: torch.nn.Module,
        *,
        layer_type: str,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        past_key_values: Any | None = None,
) -> torch.Tensor | None:
    # linear attention 使用 Qwen 自带线性 attention mask 更新。
    if layer_type == "linear_attention":
        # 返回形状由 Qwen linear attention 实现决定，通常与 [B, T] 对齐。
        return qwen_update_linear_attention_mask(text_model, attention_mask, past_key_values)
    # full attention 需要 Qwen causal mask helper；来源统一由项目 runtime adapter 管理。
    runtime = require_qwen3_5_moe_runtime()
    # create_causal_mask 返回 full attention 所需 causal mask。
    return runtime.create_causal_mask(
        config=text_model.config,
        inputs_embeds=hidden_states,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=text_position_ids,
    )


def _run_qwen_window_layers(
        text_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        window,
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: Any | None = None,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "layers",
        parameter_runtime: _ParameterBucketRuntime | None = None,
) -> torch.Tensor:
    # CUDA 路径确保 Triton allocator 已安装，避免算子分配走错误路径。
    if hidden_states.device.type == "cuda":
        # hidden_states 形状 [B, T, hidden]，其 device 决定 allocator 设备。
        ensure_triton_allocator_for_cuda(hidden_states.device)
    # 只有打开 layer profile 时才进入更细粒度的 decoder layer profile。
    layer_profiler = profiler if profiler is not None and profiler.enabled and _train_layer_profile_enabled() else None
    # output 是逐层传递的隐藏状态，形状 [B, T, hidden]。
    output = hidden_states
    # 逐层执行窗口。
    for layer_index in window.layer_indices:
        # layer 是当前 Qwen decoder layer。
        layer = text_model.layers[layer_index]
        # layer_type 是 full_attention 或 linear_attention。
        layer_type = qwen_layer_type(text_model, layer_index)
        # stage_prefix 用于 profile 指标命名。
        stage_prefix = f"{profile_scope}.layer_{layer_index}.{layer_type}"
        # 先构造该层 attention mask。
        with _profile_stage(layer_profiler, f"{stage_prefix}.mask"):
            # layer_mask 形状按 attention 类型不同。
            layer_mask = _qwen_layer_attention_mask(
                text_model,
                layer_type=layer_type,
                hidden_states=output,
                attention_mask=attention_mask,
                text_position_ids=text_position_ids,
                past_key_values=cache_params,
            )
        # 执行当前层 forward。
        with _profile_stage(layer_profiler, f"{stage_prefix}.forward"):
            # 开启 layer profiler 时拆分 layer 内部子阶段。
            if layer_profiler is not None:
                # profiled 路径手动展开 norm/attention/mlp。
                output = _run_qwen_decoder_layer_profiled(
                    layer,
                    output,
                    layer_type=layer_type,
                    stage_prefix=stage_prefix,
                    attention_mask=layer_mask,
                    text_position_ids=text_position_ids,
                    position_embeddings=position_embeddings,
                    cache_params=cache_params,
                    profiler=layer_profiler,
                    parameter_runtime=parameter_runtime,
                )
            else:
                # read-only training cache 下，linear attention 需要自定义只读 cache 路径。
                if (
                        layer_type == "linear_attention"
                        and bool(getattr(cache_params, "read_only_training_cache", False))
                ):
                    # 该路径不会把当前 suffix state 写回 cache，只读取已提交状态。
                    output = _run_qwen_linear_attention_decoder_layer_read_only_cache(
                        layer,
                        output,
                        attention_mask=layer_mask,
                        cache_params=cache_params,
                        parameter_runtime=parameter_runtime,
                    )
                else:
                    # 原始 layer forward 中未必会触发顶层模块 hook，先确保直接参数可用。
                    _ensure_runtime_module(parameter_runtime, layer)
                    # 普通 Qwen decoder layer forward，输出形状 [B, T, hidden]。
                    output = qwen_decoder_layer_forward(
                        layer,
                        output,
                        position_embeddings=position_embeddings,
                        attention_mask=layer_mask,
                        text_position_ids=text_position_ids,
                        past_key_values=cache_params,
                    )
    # 返回窗口末层输出，形状 [B, T, hidden]。
    return output


def _run_qwen_decoder_layer_profiled(
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        layer_type: str,
        stage_prefix: str,
        attention_mask: torch.Tensor | None,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: Any | None,
        profiler: _TrainStepProfiler,
        parameter_runtime: _ParameterBucketRuntime | None = None,
) -> torch.Tensor:
    # residual 保存 attention 前残差，形状 [B, T, hidden]。
    residual = hidden_states
    # 输入 layernorm。
    with _profile_stage(profiler, f"{stage_prefix}.input_norm"):
        _ensure_runtime_module(parameter_runtime, layer.input_layernorm)
        # output 形状保持 [B, T, hidden]。
        output = layer.input_layernorm(hidden_states)

    # linear attention 层使用 gated delta net。
    if layer_type == "linear_attention":
        # token_mixer profile 覆盖 linear attention 主体。
        with _profile_stage(profiler, f"{stage_prefix}.token_mixer"):
            _ensure_runtime_module(parameter_runtime, layer.linear_attn)
            # read-only cache 时走自定义路径，避免写回 cache。
            if bool(getattr(cache_params, "read_only_training_cache", False)):
                # output 形状 [B, T, hidden]。
                output = _run_qwen_gated_delta_net_read_only_cache(
                    layer.linear_attn,
                    output,
                    cache_params=cache_params,
                    attention_mask=attention_mask,
                    profiler=profiler,
                    stage_prefix=stage_prefix,
                    parameter_runtime=parameter_runtime,
                )
            else:
                # 原生 linear attention forward。
                output = layer.linear_attn(
                    hidden_states=output,
                    cache_params=cache_params,
                    attention_mask=attention_mask,
                )
    # full attention 层使用 self_attn。
    elif layer_type == "full_attention":
        # token_mixer profile 覆盖 full attention。
        with _profile_stage(profiler, f"{stage_prefix}.token_mixer"):
            _ensure_runtime_module(parameter_runtime, layer.self_attn)
            # self_attn 返回 (hidden_states, attn_weights/cache)。
            output, _ = layer.self_attn(
                hidden_states=output,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=cache_params,
                position_embeddings=position_embeddings,
            )
    else:
        raise RuntimeError(f"Unsupported Qwen layer_type in profiled forward: {layer_type}")

    # attention/linear mixer 后加残差。
    with _profile_stage(profiler, f"{stage_prefix}.residual_after_mixer"):
        # output 形状 [B, T, hidden]。
        output = residual + output

    # residual 更新为 MLP 前残差。
    residual = output
    # post attention layernorm。
    with _profile_stage(profiler, f"{stage_prefix}.post_norm"):
        _ensure_runtime_module(parameter_runtime, layer.post_attention_layernorm)
        # output 形状保持 [B, T, hidden]。
        output = layer.post_attention_layernorm(output)
    # MLP 前向。
    with _profile_stage(profiler, f"{stage_prefix}.mlp"):
        _ensure_runtime_module(parameter_runtime, layer.mlp)
        # output 可能是 tensor 或 (tensor, aux)。
        output = layer.mlp(output)
    # 兼容返回 tuple 的 MLP 实现。
    if isinstance(output, tuple):
        # 只取隐藏状态张量。
        output, _ = output
    # MLP 后加残差。
    with _profile_stage(profiler, f"{stage_prefix}.residual_after_mlp"):
        # 最终输出形状 [B, T, hidden]。
        output = residual + output
    # 返回 profiled decoder layer 输出。
    return output


def _run_qwen_linear_attention_decoder_layer_read_only_cache(
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        cache_params: Any,
        parameter_runtime: _ParameterBucketRuntime | None = None,
) -> torch.Tensor:
    # residual 保存 layer 输入，形状 [B, T, hidden]。
    residual = hidden_states
    # 输入 layernorm。
    _ensure_runtime_module(parameter_runtime, layer.input_layernorm)
    output = layer.input_layernorm(hidden_states)
    # read-only linear attention 主体，输出形状 [B, T, hidden]。
    _ensure_runtime_module(parameter_runtime, layer.linear_attn)
    output = _run_qwen_gated_delta_net_read_only_cache(
        layer.linear_attn,
        output,
        cache_params=cache_params,
        attention_mask=attention_mask,
        parameter_runtime=parameter_runtime,
    )
    # linear attention 后残差。
    output = residual + output
    # residual 更新为 MLP 前残差。
    residual = output
    # post attention layernorm。
    _ensure_runtime_module(parameter_runtime, layer.post_attention_layernorm)
    output = layer.post_attention_layernorm(output)
    # MLP 前向。
    _ensure_runtime_module(parameter_runtime, layer.mlp)
    output = layer.mlp(output)
    # 兼容 tuple 返回。
    if isinstance(output, tuple):
        # 只取 hidden states。
        output, _ = output
    # 返回 MLP 残差输出，形状 [B, T, hidden]。
    return residual + output


def _run_qwen_gated_delta_net_read_only_cache(
        linear_attn: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        cache_params: Any,
        attention_mask: torch.Tensor | None,
        profiler: _TrainStepProfiler | None = None,
        stage_prefix: str | None = None,
        parameter_runtime: _ParameterBucketRuntime | None = None,
) -> torch.Tensor:
    # 需要 Qwen linear attention padding mask helper；来源统一由项目 runtime adapter 管理。
    runtime = require_qwen3_5_moe_runtime()

    # linear_attn 自身可能直接持有 A_log/dt_bias 等参数，先确保可用。
    _ensure_runtime_module(parameter_runtime, linear_attn)
    # 对 padding token 的 hidden_states 做 mask，形状仍为 [B, T, hidden]。
    hidden_states = runtime.apply_mask_to_padding_states(hidden_states, attention_mask)
    # 拆出 batch_size B 和 seq_len T。
    batch_size, seq_len, _ = hidden_states.shape
    # layer_idx 是当前 linear attention 层号。
    layer_idx = int(linear_attn.layer_idx)
    # use_precomputed_states 表示 cache 中已有该层历史 conv/recurrent state。
    use_precomputed_states = cache_params is not None and cache_params.has_previous_state(layer_idx)
    # conv_state 是历史 causal conv 状态，后续形状按 Qwen 实现为 [B, channels, K-1]。
    conv_state = None
    # recurrent_state 是历史 gated delta recurrent state，形状 [B, heads, key_dim, value_dim]。
    recurrent_state = None
    # 有预计算状态时从 cache 读取。
    if use_precomputed_states:
        # 读取该层 conv state。
        conv_state = cache_params.layers[layer_idx].conv_states
        # 读取该层 recurrent state。
        recurrent_state = cache_params.layers[layer_idx].recurrent_states

    # scope 是 profile 指标前缀。
    scope = stage_prefix or f"layer_{layer_idx}.linear_attention"
    # projection 阶段生成 q/k/v/z/b/a。
    with _profile_stage(profiler, f"{scope}.read_only.project"):
        _ensure_runtime_module(parameter_runtime, linear_attn.in_proj_qkv)
        # projected_qkv 从 [B,T,H] 投影后转为 [B, qkv_channels, T]，供 causal conv。
        projected_qkv = linear_attn.in_proj_qkv(hidden_states).transpose(1, 2)
        # mixed_qkv 初始为投影结果，后续经过 causal conv。
        mixed_qkv = projected_qkv
        _ensure_runtime_module(parameter_runtime, linear_attn.in_proj_z)
        # z 是 output gate，形状 [B, T, v_heads, head_v_dim]。
        z = linear_attn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, linear_attn.head_v_dim)
        _ensure_runtime_module(parameter_runtime, linear_attn.in_proj_b)
        # b 是 beta 门控，形状 [B, T, num_k_heads] 或兼容 Qwen 头布局。
        b = linear_attn.in_proj_b(hidden_states)
        _ensure_runtime_module(parameter_runtime, linear_attn.in_proj_a)
        # a 是 delta 时间门控输入，形状 [B, T, num_k_heads]。
        a = linear_attn.in_proj_a(hidden_states)

    # causal conv 阶段把历史 conv_state 与当前 qkv 混合。
    with _profile_stage(profiler, f"{scope}.read_only.conv"):
        _ensure_runtime_module(parameter_runtime, linear_attn.conv1d)
        # 预计算状态且当前只有 1 token 时走增量 update。
        if use_precomputed_states and seq_len == 1:
            # mixed_qkv 输出形状 [B, qkv_channels, 1]。
            mixed_qkv = linear_attn.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                linear_attn.conv1d.weight.squeeze(1),
                linear_attn.conv1d.bias,
                linear_attn.activation,
            )
        else:
            # 多 token 时需要把历史 conv_state 拼到当前 qkv 前面。
            if use_precomputed_states:
                # 拼接后形状 [B, qkv_channels, K-1+T]。
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            # 生产训练必须有 causal_conv1d fused kernel。
            if linear_attn.causal_conv1d_fn is None:
                # 不允许退回慢速路径。
                raise RuntimeError("Qwen linear attention requires causal_conv1d_fn in production training")
            # fused causal conv 计算，输出仍是 [B, qkv_channels, K-1+T] 或 [B, qkv_channels, T]。
            mixed_qkv = linear_attn.causal_conv1d_fn(
                x=mixed_qkv,
                weight=linear_attn.conv1d.weight.squeeze(1),
                bias=linear_attn.conv1d.bias,
                activation=linear_attn.activation,
                seq_idx=None,
            )
            # 如果拼了历史 conv_state，只保留当前 T 个 token。
            if use_precomputed_states:
                # mixed_qkv 恢复为 [B, qkv_channels, T]。
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

    # 将 conv 后 mixed_qkv 拆成 query/key/value。
    with _profile_stage(profiler, f"{scope}.read_only.prepare_qkv"):
        # 转回 token-major，形状 [B, T, qkv_channels]。
        mixed_qkv = mixed_qkv.transpose(1, 2)
        # 按 key_dim/key_dim/value_dim 拆分最后一维。
        query, key, value = torch.split(
            mixed_qkv,
            [
                linear_attn.key_dim,
                linear_attn.key_dim,
                linear_attn.value_dim,
            ],
            dim=-1,
        )
        # query 形状 [B, T, k_heads, head_k_dim]。
        query = query.reshape(batch_size, seq_len, -1, linear_attn.head_k_dim)
        # key 形状 [B, T, k_heads, head_k_dim]。
        key = key.reshape(batch_size, seq_len, -1, linear_attn.head_k_dim)
        # value 形状 [B, T, v_heads, head_v_dim]。
        value = value.reshape(batch_size, seq_len, -1, linear_attn.head_v_dim)

        # beta 是 b 的 sigmoid 门控，形状 [B, T, heads]。
        beta = b.sigmoid()
        # g 是 decay 门控，形状 [B, T, heads]，内部用 fp32 保持稳定。
        g = -linear_attn.A_log.float().exp() * F.softplus(a.float() + linear_attn.dt_bias)
        # 如果 value heads 多于 key heads，需要复制 query/key。
        if linear_attn.num_v_heads // linear_attn.num_k_heads > 1:
            # repeat 是 v_heads/key_heads 比例。
            repeat = linear_attn.num_v_heads // linear_attn.num_k_heads
            # query heads 扩展到 v_heads。
            query = query.repeat_interleave(repeat, dim=2)
            # key heads 扩展到 v_heads。
            key = key.repeat_interleave(repeat, dim=2)
        # recurrent_state_for_kernel 是传给 gated delta kernel 的历史状态。
        recurrent_state_for_kernel = (
            recurrent_state.to(dtype=value.dtype).contiguous()
            if use_precomputed_states and recurrent_state is not None
            else None
        )

    # boundary_delta_tokens 表示本次 no_grad replay 中需要捕获的安全边界 token 数。
    boundary_delta_tokens = int(
        getattr(cache_params, "boundary_delta_tokens", 0) or 0) if cache_params is not None else 0
    # 只在 no_grad replay 中捕获 boundary state；训练 suffix 本身不写 cache。
    if boundary_delta_tokens > 0 and not torch.is_grad_enabled() and hasattr(cache_params,
                                                                             "capture_linear_attention_boundary"):
        # boundary_tokens 不能超过当前 seq_len。
        boundary_tokens = min(boundary_delta_tokens, seq_len)
        # 有正数边界 token 才捕获。
        if boundary_tokens > 0:
            # 有历史 conv_state 时，边界 conv 输入需要包含历史窗口。
            if use_precomputed_states:
                # boundary_conv_input 形状 [B, qkv_channels, K-1+boundary_tokens]。
                boundary_conv_input = torch.cat([conv_state, projected_qkv[:, :, :boundary_tokens]], dim=-1)
            else:
                # 无历史时只取当前边界 qkv，形状 [B, qkv_channels, boundary_tokens]。
                boundary_conv_input = projected_qkv[:, :, :boundary_tokens]
            # boundary_conv_state 左侧 padding 到 causal conv kernel 所需长度。
            boundary_conv_state = F.pad(
                boundary_conv_input,
                (linear_attn.conv_kernel_size - boundary_conv_input.shape[-1], 0),
            )
            # 计算边界 recurrent state。
            with _profile_stage(profiler, f"{scope}.read_only.boundary_state"):
                # 输入 q/k/v 形状 [B, boundary_tokens, heads, dim]。
                boundary_recurrent_state = _torch_qwen_boundary_gated_delta_state(
                    query[:, :boundary_tokens],
                    key[:, :boundary_tokens],
                    value[:, :boundary_tokens],
                    g[:, :boundary_tokens],
                    beta[:, :boundary_tokens],
                    initial_state=recurrent_state if use_precomputed_states else None,
                    use_qk_l2norm_in_kernel=True,
                )
            # 将捕获到的 conv/recurrent 边界状态写入 cache adapter。
            cache_params.capture_linear_attention_boundary(
                layer_idx=layer_idx,
                conv_states=boundary_conv_state,
                recurrent_states=boundary_recurrent_state,
            )

    # 运行 gated delta 核心 kernel。
    with _profile_stage(profiler, f"{scope}.read_only.core_kernel"):
        # 增量单 token 场景使用 recurrent kernel。
        if use_precomputed_states and seq_len == 1:
            # core_attn_out 形状 [B, 1, heads, head_v_dim]。
            core_attn_out, _ = linear_attn.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state_for_kernel,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            # 多 token 场景使用 chunk gated delta kernel。
            core_attn_out, _ = linear_attn.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state_for_kernel if use_precomputed_states else None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=None,
            )

    # 输出投影阶段。
    with _profile_stage(profiler, f"{scope}.read_only.out"):
        # core_attn_out 展平成 [B*T*heads, head_v_dim]。
        core_attn_out = core_attn_out.reshape(-1, linear_attn.head_v_dim)
        # z 同样展平成 [B*T*heads, head_v_dim]。
        z = z.reshape(-1, linear_attn.head_v_dim)
        # norm 融合 z gate。
        _ensure_runtime_module(parameter_runtime, linear_attn.norm)
        core_attn_out = linear_attn.norm(core_attn_out, z)
        # 恢复为 [B, T, hidden_like]。
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        # out_proj 输出 [B, T, hidden]。
        _ensure_runtime_module(parameter_runtime, linear_attn.out_proj)
        return linear_attn.out_proj(core_attn_out)


def _torch_qwen_boundary_gated_delta_state(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        use_qk_l2norm_in_kernel: bool,
        chunk_size: int = 64,
) -> torch.Tensor:
    # query/key/value 必须是 [B, T, heads, dim]。
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        # 其他形状无法按 chunk gated delta 计算。
        raise ValueError("query, key, and value must have shape [batch, tokens, heads, dim]")
    # beta/g 必须是 [B, T, heads]。
    if beta.ndim != 3 or g.ndim != 3:
        # 门控维度必须和 token/head 对齐。
        raise ValueError("beta and g must have shape [batch, tokens, heads]")
    # Qwen kernel 内部可对 q/k 做 L2 norm。
    if use_qk_l2norm_in_kernel:
        # query 归一化形状不变。
        query = _qwen_l2norm(query, dim=-1, eps=1e-6)
        # key 归一化形状不变。
        key = _qwen_l2norm(key, dim=-1, eps=1e-6)
    # 后续状态计算只需要 key/value/beta/g。
    del query
    # 转成 [B, heads, T, dim] 并使用 fp32 计算边界状态。
    key, value, beta, g = [
        tensor.detach().transpose(1, 2).contiguous().to(torch.float32)
        for tensor in (key, value, beta, g)
    ]
    # 拆出 B、head 数、token 数和 key 头维度。
    batch_size, head_count, token_count, key_head_dim = key.shape
    # value_head_dim 是 value 每头维度。
    value_head_dim = int(value.shape[-1])
    # pad_size 把 token_count 补齐到 chunk_size 的倍数。
    pad_size = (chunk_size - token_count % chunk_size) % chunk_size
    # key padding 后形状 [B, heads, padded_T, key_dim]。
    key = F.pad(key, (0, 0, 0, pad_size))
    # value padding 后形状 [B, heads, padded_T, value_dim]。
    value = F.pad(value, (0, 0, 0, pad_size))
    # beta padding 后形状 [B, heads, padded_T]。
    beta = F.pad(beta, (0, pad_size))
    # g padding 后形状 [B, heads, padded_T]。
    g = F.pad(g, (0, pad_size))
    # padded_tokens 是 padding 后 token 数。
    padded_tokens = token_count + pad_size
    # v_beta 是 value * beta，形状 [B, heads, padded_T, value_dim]。
    v_beta = value * beta.unsqueeze(-1)
    # k_beta 是 key * beta，形状 [B, heads, padded_T, key_dim]。
    k_beta = key * beta.unsqueeze(-1)
    # key_chunks 形状 [B, heads, chunks, chunk_size, key_dim]。
    key_chunks = key.reshape(batch_size, head_count, -1, chunk_size, key_head_dim)
    # value_chunks 形状 [B, heads, chunks, chunk_size, value_dim]。
    value_chunks = value.reshape(batch_size, head_count, -1, chunk_size, value_head_dim)
    # k_beta_chunks 形状 [B, heads, chunks, chunk_size, key_dim]。
    k_beta_chunks = k_beta.reshape(batch_size, head_count, -1, chunk_size, key_head_dim)
    # v_beta_chunks 形状 [B, heads, chunks, chunk_size, value_dim]。
    v_beta_chunks = v_beta.reshape(batch_size, head_count, -1, chunk_size, value_head_dim)
    # g_chunks 是 chunk 内累计 decay，形状 [B, heads, chunks, chunk_size]。
    g_chunks = g.reshape(batch_size, head_count, -1, chunk_size).cumsum(dim=-1)
    # causal_with_diag 是 chunk 内上三角掩码。
    causal_with_diag = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=key.device),
        diagonal=0,
    )
    # decay_mask 是 chunk 内 decay 权重矩阵，形状 [B, heads, chunks, chunk, chunk]。
    decay_mask = ((g_chunks.unsqueeze(-1) - g_chunks.unsqueeze(-2)).tril().exp().float()).tril()
    # attn 是 chunk 内 delta rule 的三角修正矩阵。
    attn = -((k_beta_chunks @ key_chunks.transpose(-1, -2)) * decay_mask).masked_fill(causal_with_diag, 0)
    # 逐行累积 chunk 内递推项。
    for index in range(1, chunk_size):
        # row 是当前行左侧历史注意力。
        row = attn[..., index, :index].clone()
        # sub 是已经构造好的左上子矩阵。
        sub = attn[..., :index, :index].clone()
        # 更新当前行的递推修正。
        attn[..., index, :index] = row + (row.unsqueeze(-1) * sub).sum(-2)
    # eye 是单位矩阵，用于保留当前 token。
    eye = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    # attn 加单位阵得到最终 chunk 内变换矩阵。
    attn = attn + eye
    # v_new 是 chunk 内更新后的 value。
    v_new = attn @ v_beta_chunks
    # k_cumdecay 是带累计 decay 的 key。
    k_cumdecay = attn @ (k_beta_chunks * g_chunks.exp().unsqueeze(-1))
    # 没有初始状态时从零状态开始。
    if initial_state is None:
        # recurrent_state 形状 [B, heads, key_dim, value_dim]。
        recurrent_state = torch.zeros(
            batch_size,
            head_count,
            key_head_dim,
            value_head_dim,
            dtype=value.dtype,
            device=value.device,
        )
    else:
        # initial_state 转到当前 device/dtype 并 clone，避免原 cache 被改写。
        recurrent_state = initial_state.detach().to(device=value.device, dtype=value.dtype).clone()
    # 按 chunk 递推到边界状态。
    for chunk_index in range(0, padded_tokens // chunk_size):
        # k_i 是当前 chunk 的 key，形状 [B, heads, chunk, key_dim]。
        k_i = key_chunks[:, :, chunk_index]
        # v_i 是当前 chunk 的 value，形状 [B, heads, chunk, value_dim]。
        v_i = value_chunks[:, :, chunk_index]
        # v_prime 是旧 recurrent_state 预测出的 value。
        v_prime = k_cumdecay[:, :, chunk_index] @ recurrent_state
        # v_delta 是真实 value 与预测值的差。
        v_delta = v_i - v_prime
        # 更新 recurrent_state 到当前 chunk 末尾。
        recurrent_state = (
                recurrent_state * g_chunks[:, :, chunk_index, -1, None, None].exp()
                + (k_i * (g_chunks[:, :, chunk_index, -1, None] - g_chunks[:, :, chunk_index]).exp()[
            ..., None]).transpose(-1, -2)
                @ v_delta
        )
    # 返回连续布局的边界 recurrent state。
    return recurrent_state.contiguous()


def _qwen_l2norm(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    # inv_norm 是 rsqrt(sum(x^2)+eps)，保持 keepdim 便于广播。
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True).to(torch.float32) + eps)
    # 归一化后形状与 x 相同。
    return x * inv_norm.to(dtype=x.dtype)


def _run_qwen_no_grad_chunks(
        *,
        manager: MultiLayerWindowResidentManager,
        text_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        chunks: tuple[LayerWindow, ...],
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: Any | None = None,
        restore_cache_after_forward: bool = False,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "no_grad",
) -> torch.Tensor:
    # output 是当前隐藏状态，形状 [B, T, hidden]。
    output = hidden_states
    # 逐个 no_grad chunk 执行前缀/只读层。
    for chunk_index, chunk in enumerate(chunks):
        # lazy_window 为 Megatron-like bucket runtime；None 表示走旧 eager window 路径。
        lazy_window: _ParameterBucketRuntime | None = None
        # materialize 当前 chunk 的参数到 GPU；lazy 路径只建立 bucket runtime，不一次性搬全窗口。
        with _profile_stage(profiler, f"layers.{profile_scope}.nograd.materialize"):
            if bool(getattr(manager, "supports_lazy_parameter_buckets", False)):
                lazy_context = manager.lazy_parameter_window(chunk)
                # active 保存当前 chunk 的 resident 窗口句柄。
                active = lazy_context.__enter__()
                lazy_window = lazy_context
            else:
                # active 保存当前 chunk 的 resident 窗口句柄。
                active = manager.materialize_layer_window(chunk)
        # 预取后续 chunk 参数，与当前 chunk 计算尽量重叠；lazy 路径由 bucket hook 预取窗口内后续 bucket。
        if lazy_window is None:
            with _profile_stage(profiler, f"layers.{profile_scope}.nograd.prefetch"):
                # current_index 告诉 prefetcher 从哪个 chunk 后面开始看。
                _prefetch_future_chunks(manager, chunks, current_index=chunk_index, profiler=profiler,
                                        profile_scope=profile_scope)
        # 有些 cache 在 no_grad replay 后需要恢复，避免 checkpoint 重算二次写 cache。
        with _profile_stage(profiler, f"layers.{profile_scope}.nograd.cache_snapshot"):
            # cache_snapshot 保存当前 chunk 涉及层的 cache 状态。
            cache_snapshot = (
                _snapshot_qwen_cache_layers_for_checkpoint(cache_params, chunk.layer_indices)
                if restore_cache_after_forward
                else None
            )
        # no_grad 前向不会保存激活，适合训练窗口之前的冻结层。
        with torch.no_grad():
            # try/finally 确保需要时恢复 cache。
            try:
                # 执行当前 chunk 的层前向。
                with _profile_stage(profiler, f"layers.{profile_scope}.nograd.compute"):
                    # output 形状保持 [B, T, hidden]。
                    output = _run_qwen_window_layers(
                        text_model,
                        output,
                        window=chunk,
                        attention_mask=attention_mask,
                        text_position_ids=text_position_ids,
                        position_embeddings=position_embeddings,
                        cache_params=cache_params,
                        profiler=profiler,
                        profile_scope=f"layers.{profile_scope}.nograd",
                        parameter_runtime=lazy_window,
                    )
            finally:
                # 如果要求恢复 cache，则把 snapshot 写回。
                if restore_cache_after_forward:
                    # 恢复 cache 避免 no_grad replay 改变外部 cache 状态。
                    with _profile_stage(profiler, f"layers.{profile_scope}.nograd.cache_restore"):
                        # snapshot 可能为 None，helper 内部处理。
                        _restore_qwen_cache_layers_after_checkpoint(cache_params, cache_snapshot)
        # no_grad 输出要 detach，截断前缀计算图。
        output = output.detach()
        # 驱逐当前 chunk 参数。
        with _profile_stage(profiler, f"layers.{profile_scope}.nograd.evict"):
            if lazy_window is not None:
                close = getattr(lazy_window, "close")
                close()
            else:
                # active.window.index 是 resident manager 中的窗口编号。
                manager.evict_window(active.window.index)
    # 返回只读前缀/后缀处理后的隐藏状态。
    return output


def _run_qwen_checkpointed_chunks(
        *,
        manager: MultiLayerWindowResidentManager,
        text_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        segments: tuple[LayerWindow, ...],
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        resident_chunk_layers: int,
        keep_resident_on_grad: bool,
        cache_params: Any | None = None,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "checkpoint",
        use_checkpoint: bool = True,
) -> torch.Tensor:
    # output 是当前隐藏状态，形状 [B, T, hidden]。
    output = hidden_states
    # 逐个 segment 运行，segment 通常由 checkpoint_recompute_layers 决定。
    for segment in segments:
        # 某些 linear attention cache 不是 checkpoint-safe，不能走重算路径。
        cache_forces_no_checkpoint = (
                cache_params is not None
                and "linear_attention" in segment.layer_types
                and not bool(getattr(cache_params, "checkpoint_safe", False))
        )
        # 关闭 checkpoint 或 cache 不安全时直接前向。
        if not use_checkpoint or cache_forces_no_checkpoint:
            # 该路径会保留必要激活或要求 keep_resident_on_grad。
            output = _run_qwen_grad_window_without_checkpoint(
                manager=manager,
                text_model=text_model,
                hidden_states=output,
                window=segment,
                attention_mask=attention_mask,
                text_position_ids=text_position_ids,
                position_embeddings=position_embeddings,
                resident_chunk_layers=resident_chunk_layers,
                keep_resident_on_grad=keep_resident_on_grad,
                cache_params=cache_params,
                profiler=profiler,
                profile_scope=profile_scope,
            )
        else:
            # activation checkpoint 路径：forward 不存中间激活，backward 重算 segment。
            output = checkpoint(
                _CheckpointedQwenWindow(
                    manager,
                    text_model,
                    segment,
                    attention_mask,
                    text_position_ids,
                    position_embeddings,
                    resident_chunk_layers=resident_chunk_layers,
                    keep_resident_on_grad=keep_resident_on_grad,
                    cache_params=cache_params,
                    profiler=profiler,
                    profile_scope=profile_scope,
                ),
                output,
                use_reentrant=True,
            )
    # 返回所有 segment 后的隐藏状态。
    return output


def _run_qwen_grad_window_without_checkpoint(
        *,
        manager: MultiLayerWindowResidentManager,
        text_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        window: LayerWindow,
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        resident_chunk_layers: int,
        keep_resident_on_grad: bool,
        cache_params: Any | None,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "grad_window",
) -> torch.Tensor:
    # output 是当前隐藏状态，形状 [B, T, hidden]。
    output = hidden_states
    # resident_chunks 是 window 内按 resident_chunk_layers 继续切分的小 chunk。
    resident_chunks = _local_layer_span_chunks(
        parent=window,
        chunk_size=resident_chunk_layers,
    )
    # 逐个 resident chunk materialize/compute/evict。
    for chunk_index, chunk in enumerate(resident_chunks):
        # mode 用于 profile 区分 forward/no_grad 与 backward 重算。
        mode = "grad" if torch.is_grad_enabled() else "nograd"
        # lazy_window 为 bucket runtime；keep_resident_on_grad 需要跨 forward/backward 保留，暂走 eager 路径。
        lazy_window: _ParameterBucketRuntime | None = None
        use_lazy_window = bool(getattr(manager, "supports_lazy_parameter_buckets", False)) and not keep_resident_on_grad
        # materialize 当前 resident chunk；lazy 路径只建立 runtime，按模块需求搬 bucket。
        with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.materialize"):
            if use_lazy_window:
                lazy_context = manager.lazy_parameter_window(chunk)
                # active 保存当前 chunk 的窗口资源。
                active = lazy_context.__enter__()
                lazy_window = lazy_context
            else:
                # active 保存当前 chunk 的窗口资源。
                active = manager.materialize_layer_window(chunk)
        # 预取后续 resident chunk；lazy 路径在窗口内按 bucket 预取。
        if lazy_window is None:
            with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.prefetch"):
                # 预取距离由 manager/transfer pool 控制。
                _prefetch_future_chunks(manager, resident_chunks, current_index=chunk_index, profiler=profiler,
                                        profile_scope=profile_scope)
        # CUDA grad 且不保持 resident 时禁止进入 save_on_cpu 慢路径。
        if torch.is_grad_enabled() and not keep_resident_on_grad and output.device.type == "cuda":
            # 生产训练要求通过 checkpoint-safe cache 或保持 resident 避免慢速路径。
            raise RuntimeError(
                "CUDA grad execution reached the save_on_cpu slow path; "
                "use checkpoint-safe cache replay or keep the layer resident instead"
            )
        # lazy bucket 的 grad-enabled forward 使用 saved_tensors_hooks 保存 bucket token。
        saved_tensor_context = (
            lazy_window.saved_tensors_context()
            if lazy_window is not None and torch.is_grad_enabled()
            else nullcontext()
        )
        # try/finally 确保计算异常时也能按策略 evict。
        try:
            # 进入保存张量上下文。
            with saved_tensor_context:
                # 执行当前 chunk 前向。
                with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.compute"):
                    # output 形状保持 [B, T, hidden]。
                    output = _run_qwen_window_layers(
                        text_model,
                        output,
                        window=chunk,
                        attention_mask=attention_mask,
                        text_position_ids=text_position_ids,
                        position_embeddings=position_embeddings,
                        cache_params=cache_params,
                        profiler=profiler,
                        profile_scope=f"layers.{profile_scope}.{mode}",
                        parameter_runtime=lazy_window,
                    )
        finally:
            # 不需要保持 resident 到 backward 时，前向后立即驱逐参数。
            if not keep_resident_on_grad:
                # evict 当前 active window。
                with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.evict"):
                    if lazy_window is not None:
                        close = getattr(lazy_window, "close")
                        close()
                    else:
                        # 驱逐后参数需要通过 checkpoint 重算或梯度捕获保证训练语义。
                        manager.evict_window(active.window.index)
    # 返回当前 window 处理后的隐藏状态。
    return output


def _layer_span_chunks(
        *,
        start: int,
        end_exclusive: int,
        chunk_size: int,
        layer_types: tuple[str, ...],
) -> tuple[LayerWindow, ...]:
    # chunk_size 必须为正。
    if chunk_size <= 0:
        # 0 层 chunk 无法调度。
        raise ValueError("chunk_size must be positive")
    # start/end_exclusive 必须构成合法半开区间。
    if start < 0 or end_exclusive < start:
        # 非法区间无法切层。
        raise ValueError("invalid layer span")
    # chunks 收集切出的 LayerWindow。
    chunks: list[LayerWindow] = []
    # 按 chunk_size 从 start 到 end_exclusive 切分。
    for chunk_start in range(start, end_exclusive, chunk_size):
        # chunk_end 不超过 end_exclusive。
        chunk_end = min(end_exclusive, chunk_start + chunk_size)
        # 添加一个全局 layer index 坐标的窗口。
        chunks.append(
            LayerWindow(
                index=chunk_start,
                start=chunk_start,
                end_exclusive=chunk_end,
                layer_types=layer_types[chunk_start:chunk_end],
            )
        )
    # 返回不可变 chunk 列表。
    return tuple(chunks)


def _local_layer_span_chunks(*, parent: LayerWindow, chunk_size: int) -> tuple[LayerWindow, ...]:
    # chunk_size 必须为正。
    if chunk_size <= 0:
        # 0 层 chunk 无法调度。
        raise ValueError("chunk_size must be positive")
    # chunks 收集 parent 内部切出的子窗口。
    chunks: list[LayerWindow] = []
    # 在 parent 的全局层坐标内切分。
    for chunk_start in range(parent.start, parent.end_exclusive, chunk_size):
        # chunk_end 不超过 parent 末尾。
        chunk_end = min(parent.end_exclusive, chunk_start + chunk_size)
        # local_start 是 parent.layer_types 中的起点。
        local_start = chunk_start - parent.start
        # local_end 是 parent.layer_types 中的终点。
        local_end = chunk_end - parent.start
        # 子窗口 index 仍使用全局层号，方便 resident manager 查找。
        chunks.append(
            LayerWindow(
                index=chunk_start,
                start=chunk_start,
                end_exclusive=chunk_end,
                layer_types=parent.layer_types[local_start:local_end],
            )
        )
    # 返回不可变子窗口列表。
    return tuple(chunks)


def _resolve_resident_and_recompute_layers(
        *,
        resident_bucket_slots: int | None,
        checkpoint_recompute_layers: int | None,
) -> tuple[int, int]:
    # resident 使用内部派生的 GPU bucket slot 上限。
    resident = resident_bucket_slots

    # recompute 使用内部派生的 checkpoint_recompute_layers。
    recompute = checkpoint_recompute_layers

    # resident 默认使用 TrainingScheduleConfig 中的 bucket slot 上限。
    resident = TrainingScheduleConfig().resident_bucket_slots if resident is None else resident

    # checkpoint recompute 默认 4 层。
    recompute = 4 if recompute is None else recompute

    # resident bucket slot 必须为正。
    if resident <= 0:
        # 0 个 slot 无法 materialize 当前计算 bucket。
        raise ValueError("resident_bucket_slots must be positive")

    # recompute 必须为正。
    if recompute <= 0:
        # 0 层 checkpoint segment 无法调度。
        raise ValueError("checkpoint_recompute_layers must be positive")
    # 返回解析后的 resident bucket slot 数和 recompute 层数。
    return resident, recompute


def _load_frozen_backbone_store_from_source(
        *,
        model_path: Path,
        dtype: torch.dtype,
) -> tuple[CpuMasterParameterStore, ResidentWindowStats]:
    # load_started 用于统计 runtime 内部加载主干 CPU bucket store 的耗时。
    load_started = perf_counter()

    # model_path 是唯一权重来源：原生 Qwen 目录表示从 0 训练，项目导出目录表示 resume。
    # build_safetensors_manifest 只读取 index/header 元数据，不会把全部权重一次性载入内存。
    manifest = build_safetensors_manifest(model_path)

    # 冻结主干只包含 base decoder layer 参数；LoRA 虽然在 layer 路径下，但属于 resident 训练参数。
    # entry.layer_index 来自 safetensors 参数名解析，非 None 表示该参数属于 language_model.layers.N。
    backbone_entry_names = tuple(
        # entry.name 保留外部 safetensors 原始参数名，后续 loader 再映射为 GuiVLAModel 内部参数名。
        entry.name
        for entry in manifest.entries.values()
        if entry.layer_index is not None and not is_lora_parameter_name(entry.name)
    )

    if not backbone_entry_names:
        # 没有任何 decoder layer 参数说明 model_path 不是可训练/可恢复的 Qwen 模型目录。
        raise RuntimeError("Cannot load frozen backbone: model manifest has no decoder layer tensors")

    # 将筛出的冻结主干参数加载进连续 CPU bucket store。
    # dtype 通常为 bf16；冻结主干不维护 optimizer master/moment，只负责 H2D 推理/反向重算读取。
    store = load_cpu_master_store_from_safetensors(
        manifest,
        names=backbone_entry_names,
        dtype=dtype,
        model_name_prefix="qwen.",
    )

    # load_seconds 只覆盖 manifest 读取后的真实参数加载和 bucket 打包耗时。
    load_seconds = perf_counter() - load_started

    # store.names 是内部模型参数名，例如 qwen.model.language_model.layers.0...。
    # 再次按 layer_index 过滤用于统计，防止未来 manifest 扩展时把非主干条目混入统计。
    backbone_names = tuple(name for name in store.names if store.spec(name).layer_index is not None)

    if not backbone_names:
        # store 构建成功但没有主干参数，属于名称映射或 manifest 解析错误。
        raise ValueError("backbone parameter store has no Qwen layer tensors")

    # layer_indices 是本次冻结主干覆盖的真实 decoder layer 编号集合，用于 resident stats 和日志展示。
    layer_indices = tuple(sorted({int(store.spec(name).layer_index) for name in backbone_names}))

    # total_params 统计冻结主干参数量；LoRA 和非主干常驻参数不计入这里。
    total_params = sum(int(store.spec(name).numel) for name in backbone_names)

    # ResidentWindowStats 复用 resident window 的统计结构；冻结主干一次性加载 CPU store，所以 window_index 固定为 0。
    return store, ResidentWindowStats(
        # window_index=0 表示这是全冻结主干 store 的加载统计，不是某个滚动训练窗口。
        window_index=0,
        # layer_indices 记录所有冻结 decoder layer，供上层日志确认覆盖范围。
        layer_indices=layer_indices,
        # names 记录 CPU bucket store 中实际参与冻结主干调度的内部参数名。
        names=backbone_names,
        # tensor_count 是冻结主干 tensor 数量。
        tensor_count=len(backbone_names),
        # total_params 是冻结主干参数总量。
        total_params=total_params,
        # load_seconds 是 CPU 侧读取 safetensors 并打包 bucket 的耗时。
        load_seconds=load_seconds,
        # materialize_seconds 为 0：GPU materialize 由 transfer pool 在训练时滚动完成，不在这里发生。
        materialize_seconds=0.0,
    )


def _derive_schedule_from_resident_parameter_budget(
        base_schedule: TrainingScheduleConfig,
        master_store: CpuMasterParameterStore,
        *,
        max_resident_parameter_bytes: int,
) -> TrainingScheduleConfig:
    # parameter_bucket_bytes 只统计冻结主干 bucket；resident 非主干参数走独立常驻训练路径。
    parameter_bucket_bytes = [
        master_store.bucket_storage(bucket.index).numel()
        for bucket in master_store.bucket_layout.buckets
        if bucket.layer_indices
    ]

    # 没有主干 bucket 说明加载来源错误。
    if not parameter_bucket_bytes:
        raise RuntimeError("Cannot derive training schedule: master store has no backbone parameter buckets")

    # 最大bucket的容量
    max_bucket_bytes = max(parameter_bucket_bytes)

    # 最粗layer的大小
    max_current_layer_bytes = _max_backbone_layer_window_bytes(master_store, layer_count=1)

    # 生产路径必须显式指定冻结主干最大常驻参数容量，不再允许 0/None 自动推导。
    if max_resident_parameter_bytes is None or max_resident_parameter_bytes <= 0:
        raise ValueError("max_resident_parameter_bytes must be positive")

    # 至少需要容纳一个当前 layer 的全部 bucket，否则当前层本身无法执行。
    required_single_window_bytes = max(max_bucket_bytes, max_current_layer_bytes)

    # 用户设置的最大常驻容量小于最低需求。
    if max_resident_parameter_bytes < required_single_window_bytes:
        raise RuntimeError(
            "max resident parameter budget is smaller than one resident parameter window: "
            f"budget={max_resident_parameter_bytes} required={required_single_window_bytes}"
        )

    # 用最大 bucket 做保守换算，保证任意 resident slot 组合不超过用户预算。
    resident_slots = max(1, max_resident_parameter_bytes // max_bucket_bytes)

    # checkpoint segment 必须能容纳重算段内所有 bucket。
    max_buckets_per_layer = _max_backbone_layer_bucket_count(master_store)

    # checkpoint_slot_layers 是当前 resident slot 数下最多能重算的层数。
    checkpoint_slot_layers = max(1, resident_slots // max_buckets_per_layer)

    # 最终 checkpoint 层数不超过用户配置，也不超过 slot 能力。
    checkpoint_layers = max(1, min(base_schedule.checkpoint_recompute_layers, checkpoint_slot_layers))

    # 返回新的 schedule，保留 layer_types 和梯度累积配置。
    return TrainingScheduleConfig(
        num_layers=base_schedule.num_layers,
        resident_bucket_slots=int(resident_slots),
        checkpoint_recompute_layers=checkpoint_layers,
        gradient_accumulation_steps=base_schedule.gradient_accumulation_steps,
        layer_types=base_schedule.layer_types,
    )


def _max_backbone_layer_window_bytes(
        master_store: CpuMasterParameterStore,
        *,
        layer_count: int,
) -> int:
    # layer_count 是连续 layer window 宽度，当前生产执行为 1 层。
    # 该函数用于估算“当前正在计算的连续若干层”最少需要同时驻留多少冻结参数。
    if layer_count <= 0:
        # 0 或负数窗口没有可执行含义，预算推导必须直接失败。
        raise ValueError("layer_count must be positive")

    # bytes_by_layer 汇总每层所有参数 bucket view 的字节数。
    # 注意这里按参数 tensor view 统计，而不是按底层 bucket storage 统计；
    # 目的是得到某个 layer 自身真实参数量，避免一个 bucket 跨层时把其它层也算进当前层。
    bytes_by_layer: dict[int, int] = {}
    for name in master_store.names:
        # spec 保存参数的形状、dtype、numel 和从参数名解析出的 decoder layer 编号。
        spec = master_store.spec(name)

        if spec.layer_index is None:
            # 非 layer 参数不属于冻结主干执行窗口，例如 embedding/lm_head/视觉模块。
            continue

        # tensor 是 CPU master store 中该参数的 typed view，可能指向连续 bucket storage 的一段。
        tensor = master_store.tensor(name)

        # layer_index 是该参数所属的 decoder layer 编号。
        layer_index = int(spec.layer_index)

        # tensor.numel() * tensor.element_size() 是该参数在当前 CPU store dtype 下的字节数。
        # 同层多个参数累加，得到该层全部冻结参数体积。
        bytes_by_layer[layer_index] = bytes_by_layer.get(layer_index, 0) + tensor.numel() * tensor.element_size()

    # 没有层参数无法推导 resident 预算。
    if not bytes_by_layer:
        raise RuntimeError("Cannot derive resident parameter window bytes without backbone parameters")

    # 遍历连续 layer window，取最大字节数作为安全上界。
    # max_layer 是出现过的最大 decoder layer 编号；缺失层按 0 字节处理，避免测试小模型或稀疏 store 崩溃。
    max_layer = max(bytes_by_layer)

    # max_window_bytes 记录所有连续窗口中的最大参数体积。
    max_window_bytes = 0
    for start in range(0, max_layer + 1, layer_count):
        # 当前窗口覆盖 [start, start + layer_count) 的连续 layer。
        window_bytes = sum(bytes_by_layer.get(layer_index, 0)
                           for layer_index in range(start, start + layer_count))

        # resident 预算必须覆盖最胖的 layer/window，否则执行到该窗口时会缺少 GPU slot。
        max_window_bytes = max(max_window_bytes, window_bytes)

    # 返回冻结主干当前执行窗口的最坏字节数，供 resident bucket slot 推导使用。
    return max_window_bytes


def _max_backbone_layer_bucket_count(master_store: CpuMasterParameterStore) -> int:
    # buckets_by_layer 统计每层被拆成多少个连续参数 bucket。
    buckets_by_layer: dict[int, int] = {}

    for bucket in master_store.bucket_layout.buckets:
        for layer_index in bucket.layer_indices:
            buckets_by_layer[int(layer_index)] = buckets_by_layer.get(int(layer_index), 0) + 1

    # 没有 bucket 说明 store 不是冻结主干 store。
    if not buckets_by_layer:
        raise RuntimeError("Cannot derive resident checkpoint span without backbone buckets")

    return max(buckets_by_layer.values())


def _resolve_pinned_host_parameter_budget(
        master_store: CpuMasterParameterStore,
        schedule: TrainingScheduleConfig,
        *,
        resident_optimizer: "CpuResidentNonBackboneOptimizer",
        pinned_frozen_parameter_bytes: int,
) -> int:
    # resident 梯度/reload buffer 已由 optimizer 实际分配，直接读取真实 storage 字节数。
    transfer_account = _pinned_transfer_buffer_account(
        master_store,
        schedule,
        resident_optimizer=resident_optimizer,
    )
    transfer_buffers = transfer_account.total_bytes

    # future_transfer_reserve: 冻结参数h2d stage的空间
    # resident optimizer buffer 已经实际分配完成，不能在 available_ram 上重复扣减。
    future_transfer_reserve = transfer_account.future_reserve_bytes

    # loaded_host_param_bytes 是当前冻结主干 CPU bucket store 的总字节数。
    loaded_host_param_bytes = sum(
        master_store.tensor(name).numel() * master_store.tensor(name).element_size()
        for name in master_store.names
    )

    # available_ram 读取当前系统可用内存，用于避免 pinned 分配把主机内存压满。
    available_ram = int(psutil.virtual_memory().available)

    # 用户配置的 pinned 冻结参数预算不能为负；0 表示不 pin 冻结主干参数。
    if pinned_frozen_parameter_bytes < 0:
        raise ValueError("pinned_frozen_parameter_bytes cannot be negative")

    # host_param_budget_target 是冻结主干参数可尝试 pin 的上限。
    host_param_budget_target = min(
        loaded_host_param_bytes,
        int(pinned_frozen_parameter_bytes),
        max(0, available_ram - future_transfer_reserve - _gb_to_bytes(4.0)),
    )

    # effective_budget 是 transfer buffer 与冻结主干 pinned 参数的合计。
    effective_budget = transfer_buffers + host_param_budget_target

    if effective_budget < transfer_buffers:
        raise RuntimeError(
            "Requested pinned memory budget is below required transfer buffers: "
            f"requested={effective_budget} required={transfer_buffers}"
        )

    # host_param_budget 是真正分给冻结主干参数 pinning 的部分。
    host_param_budget = max(0, min(host_param_budget_target, effective_budget - transfer_buffers))

    LOG.info(
        "pinned_memory_budget="
        "frozen_config_gib:%.3f,"
        "frozen_applied_gib:%.3f,"
        "transfer_gib:%.3f,"
        "available_ram_gib:%.3f",
        pinned_frozen_parameter_bytes / 1024 ** 3,
        host_param_budget / 1024 ** 3,
        transfer_buffers / 1024 ** 3,
        available_ram / 1024 ** 3,
    )

    LOG.info(
        "pinned_transfer_buffers_accounted="
        "h2d_stage_gib:%.3f,"
        "resident_gradient_gib:%.3f,"
        "resident_reload_gib:%.3f,"
        "metadata_gib:%.3f",
        transfer_account.h2d_stage_bytes / 1024 ** 3,
        transfer_account.resident_gradient_bytes / 1024 ** 3,
        transfer_account.resident_reload_stage_bytes / 1024 ** 3,
        transfer_account.metadata_bytes / 1024 ** 3,
    )
    return host_param_budget


@dataclass(frozen=True, slots=True)
class _PinnedTransferBufferAccount:
    # h2d_stage_bytes 是冻结主干 transfer pool 的 CPU H2D staging 规划字节数。
    h2d_stage_bytes: int
    # resident_gradient_bytes 是 resident optimizer 已实际分配的 CPU 梯度接收 buffer 字节数。
    resident_gradient_bytes: int
    # resident_reload_stage_bytes 是 resident optimizer 已实际分配的 CPU reload staging buffer 字节数。
    resident_reload_stage_bytes: int
    # metadata_bytes 是给 CUDA/pinned allocator 元数据和小型临时 buffer 的保守预留。
    metadata_bytes: int

    @property
    def total_bytes(self) -> int:
        # total_bytes 是日志中展示的全部 pinned transfer 相关空间。
        return int(
            self.h2d_stage_bytes
            + self.resident_gradient_bytes
            + self.resident_reload_stage_bytes
            + self.metadata_bytes
        )

    @property
    def future_reserve_bytes(self) -> int:
        # resident optimizer buffer 在调用预算函数前已经创建；
        # 后续还需要额外预留的是冻结主干 H2D staging 和 metadata 空间。
        return int(self.h2d_stage_bytes + self.metadata_bytes)


def _pinned_transfer_buffer_account(
        master_store: CpuMasterParameterStore,
        schedule: TrainingScheduleConfig,
        *,
        resident_optimizer: "CpuResidentNonBackboneOptimizer",
) -> _PinnedTransferBufferAccount:
    # bucket_sizes 按冻结主干 bucket 大小从大到小排序，用于估计 staging slot 峰值。
    bucket_sizes = sorted(
        (
            master_store.bucket_storage(bucket.index).numel()
            for bucket in master_store.bucket_layout.buckets
            if bucket.layer_indices
        ),
        reverse=True,
    )

    # 生产路径必须存在冻结主干 bucket；没有 bucket 说明权重来源或 bucket layout 已损坏。
    if not bucket_sizes:
        raise RuntimeError("pinned transfer accounting requires frozen backbone parameter buckets")

    # h2d_stage_slots 与 GPU resident bucket slots 固定 1:1。
    h2d_stage_slots = estimate_resident_parameter_bucket_slots(schedule)

    # h2d_stage_slots(byte)
    h2d_stage_bytes = sum(bucket_sizes[: max(1, min(h2d_stage_slots, len(bucket_sizes)))])

    # resident_gradient_bytes 直接读取 optimizer 已创建的梯度 bucket storage 字节数。
    resident_gradient_bytes = _tensor_storage_bytes(resident_optimizer.gradient_bucket_storages)

    # resident_reload_stage_bytes 直接读取 optimizer 已创建的 reload staging bucket storage 字节数。
    resident_reload_stage_bytes = _tensor_storage_bytes(resident_optimizer.reload_staging_bucket_storages)

    # metadata_bytes 预留给 CUDA/pinned allocator 元数据和小型临时 buffer。
    metadata_bytes = 512 * 1024 ** 2
    return _PinnedTransferBufferAccount(
        h2d_stage_bytes=int(h2d_stage_bytes),
        resident_gradient_bytes=resident_gradient_bytes,
        resident_reload_stage_bytes=resident_reload_stage_bytes,
        metadata_bytes=metadata_bytes,
    )


def _tensor_storage_bytes(storages: dict[int, torch.Tensor]) -> int:
    # storages 的每个 value 是一个连续 bucket buffer；按真实 dtype 元素宽度统计实际分配字节数。
    return int(sum(int(storage.numel()) * int(storage.element_size()) for storage in storages.values()))


def _apply_pinned_host_parameter_plan(
        master_store: CpuMasterParameterStore,
        schedule: TrainingScheduleConfig,
        pinned_host_param_budget_bytes: int,
) -> None:
    # host_param_budget 是冻结主干参数允许 pin 的字节数。
    host_param_budget = int(pinned_host_param_budget_bytes)

    if host_param_budget <= 0:
        LOG.info("pinned_host_params_applied=bytes:0,tensors:0,skipped_bytes:0,skipped_tensors:0")
        return

    # pinned 优先级按 layer 顺序推进，匹配前向/反向执行顺序。
    plan = master_store.plan_pinning_by_budget(
        host_param_budget,
        preferred_layer_indices=tuple(range(int(schedule.num_layers))),
    )

    # pin_by_plan 将预算内 bucket storage 转成 pinned 内存；失败会直接抛错。
    applied = master_store.pin_by_plan(plan)

    LOG.info(
        "pinned_host_params_applied="
        "bytes:%s,"
        "tensors:%s,"
        "skipped_bytes:%s,"
        "skipped_tensors:%s",
        applied.pinned_bytes,
        len(applied.names),
        applied.skipped_bytes,
        len(applied.skipped_names),
    )


def _gb_to_bytes(value: float) -> int:
    # GiB -> bytes。
    return int(value * 1024 ** 3)


def _build_shared_parameter_transfer_pool(
        model: torch.nn.Module,
        parameter_store: CpuMasterParameterStore,
        *,
        schedule: TrainingScheduleConfig,
        device: torch.device,
) -> LayerParameterTransferPool:
    # max_bucket_bytes 表示单个 Megatron 参数 bucket GPU slot/staging buffer 的最大容量。
    max_bucket_bytes = _max_parameter_bucket_bytes(parameter_store)

    # 参数 store 必须包含主干层参数。
    if max_bucket_bytes <= 0:
        # 没有层参数无法分配 transfer pool。
        raise RuntimeError("Cannot build parameter transfer pool: parameter store has no backbone layer tensors")

    # resident_bucket_slots 是冻结主干参数在 GPU 上允许同时常驻的最大 bucket slot 数，单位是 slot。
    resident_bucket_slots = estimate_resident_parameter_bucket_slots(schedule)

    # 构造共享参数传输池，GPU resident slot 与 CPU H2D staging slot 都使用 resident_bucket_slots。
    return LayerParameterTransferPool(
        model,
        bucket_slot_count=resident_bucket_slots,
        max_bucket_bytes=max_bucket_bytes,
        device=device,
    )


def _max_parameter_bucket_bytes(parameter_store: CpuMasterParameterStore) -> int:
    # 生产路径必须使用连续 bucket store，H2D slot 容量以 bucket storage 为单位。
    if not parameter_store.bucket_storages:
        # 没有 bucket storage 说明参数没有完成 Megatron 式连续分桶，不能继续训练。
        raise RuntimeError("parameter transfer pool requires bucketed CPU parameter storage")

    # bucket storage 是 uint8 flat storage，numel 即该 bucket 字节数。
    return max((storage.numel() for storage in parameter_store.bucket_storages), default=0)


class _CheckpointedQwenWindow:
    def __init__(
            self,
            manager: MultiLayerWindowResidentManager,
            text_model: torch.nn.Module,
            window: LayerWindow,
            attention_mask: torch.Tensor,
            text_position_ids: torch.Tensor | None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            *,
            resident_chunk_layers: int,
            keep_resident_on_grad: bool = False,
            cache_params: Any | None = None,
            profiler: _TrainStepProfiler | None = None,
            profile_scope: str = "checkpoint",
    ) -> None:
        # manager 负责 checkpoint forward/backward 重算时 materialize/evict 参数。
        self.manager = manager
        # text_model 是 Qwen language_model。
        self.text_model = text_model
        # window 是该 checkpoint segment 覆盖的层范围。
        self.window = window
        # attention_mask 形状 [B, T] 或 attention 实现要求的 mask。
        self.attention_mask = attention_mask
        # text_position_ids 形状 [B, T]。
        self.text_position_ids = text_position_ids
        # position_embeddings 是 rotary_emb 结果。
        self.position_embeddings = position_embeddings
        # resident_chunk_layers 是重算时每次驻留的层数。
        self.resident_chunk_layers = resident_chunk_layers
        # keep_resident_on_grad 控制 backward 重算后是否保持参数到梯度使用完。
        self.keep_resident_on_grad = keep_resident_on_grad
        # cache_params 是 Qwen cache adapter。
        self.cache_params = cache_params
        # profiler 记录阶段耗时。
        self.profiler = profiler
        # profile_scope 是 profile 名称前缀。
        self.profile_scope = profile_scope

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # output 是 checkpoint segment 输入，形状 [B, T, hidden]。
        output = hidden_states
        # resident_chunks 是 segment 内继续按 resident_chunk_layers 切出的子窗口。
        resident_chunks = _local_layer_span_chunks(
            parent=self.window,
            chunk_size=self.resident_chunk_layers,
        )
        # 逐个 resident chunk 执行重算/前向。
        for chunk_index, chunk in enumerate(resident_chunks):
            # mode 区分 forward no_grad 阶段和 backward grad 重算阶段。
            mode = "grad" if torch.is_grad_enabled() else "nograd"
            # lazy_window 为 bucket runtime；grad 阶段要求保留 resident 时保持旧 eager 语义。
            lazy_window: _ParameterBucketRuntime | None = None
            use_lazy_window = bool(getattr(self.manager, "supports_lazy_parameter_buckets", False)) and not (
                    torch.is_grad_enabled() and self.keep_resident_on_grad
            )
            # materialize 当前 chunk；lazy 路径只建立 runtime。
            with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.materialize"):
                if use_lazy_window:
                    lazy_context = self.manager.lazy_parameter_window(chunk)
                    # active 是当前 resident 窗口句柄。
                    active = lazy_context.__enter__()
                    lazy_window = lazy_context
                else:
                    # active 是当前 resident 窗口句柄。
                    active = self.manager.materialize_layer_window(chunk)
            # 预取后续 chunk；lazy 路径在窗口内按 bucket 预取。
            if lazy_window is None:
                with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.prefetch"):
                    # 预取只 enqueue，不阻塞当前计算。
                    _prefetch_future_chunks(
                        self.manager,
                        resident_chunks,
                        current_index=chunk_index,
                        profiler=self.profiler,
                        profile_scope=self.profile_scope,
                    )
            # checkpoint 重算可能再次写 cache，因此先 snapshot。
            with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.cache_snapshot"):
                # snapshot 只覆盖当前 chunk 涉及层。
                cache_snapshot = _snapshot_qwen_cache_layers_for_checkpoint(self.cache_params, chunk.layer_indices)
            # try/finally 确保 cache restore 和 evict。
            try:
                saved_tensor_context = (
                    lazy_window.saved_tensors_context()
                    if lazy_window is not None and torch.is_grad_enabled()
                    else nullcontext()
                )
                # 执行当前 chunk 前向。
                with saved_tensor_context, _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.compute"):
                    # output 形状保持 [B, T, hidden]。
                    output = _run_qwen_window_layers(
                        self.text_model,
                        output,
                        window=chunk,
                        attention_mask=self.attention_mask,
                        text_position_ids=self.text_position_ids,
                        position_embeddings=self.position_embeddings,
                        cache_params=self.cache_params,
                        profiler=self.profiler,
                        profile_scope=f"layers.{self.profile_scope}.{mode}",
                        parameter_runtime=lazy_window,
                    )
            finally:
                # 恢复 cache 到 checkpoint forward 前状态，避免重算副作用。
                with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.cache_restore"):
                    # cache_snapshot 由 snapshot helper 生成。
                    _restore_qwen_cache_layers_after_checkpoint(self.cache_params, cache_snapshot)
                # 如果当前不是 grad 阶段保持 resident，则驱逐 chunk 参数。
                if not (torch.is_grad_enabled() and self.keep_resident_on_grad):
                    # evict 当前 active window。
                    with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.evict"):
                        if lazy_window is not None:
                            close = getattr(lazy_window, "close")
                            close()
                        else:
                            # 参数会在需要时由 checkpoint 重算重新 materialize。
                            self.manager.evict_window(active.window.index)
        # 返回 checkpoint segment 输出。
        return output


def _snapshot_qwen_cache_layers_for_checkpoint(cache_params: Any | None, layer_indices: Sequence[int]) -> Any | None:
    # 没有 cache 时无需 snapshot。
    if cache_params is None:
        # 返回 None 表示无状态。
        return None
    # checkpointed cache 必须支持 snapshot/restore。
    if not hasattr(cache_params, "snapshot_layers") or not hasattr(cache_params, "restore_layers"):
        # 否则 activation checkpoint 重算会重复写 cache。
        raise RuntimeError("Qwen checkpointed cache requires replay-safe snapshot_layers/restore_layers support")
    # 返回指定 layer 的 cache snapshot。
    return cache_params.snapshot_layers(tuple(layer_indices))


def _restore_qwen_cache_layers_after_checkpoint(cache_params: Any | None, snapshot: Any | None) -> None:
    # 没有 cache 时无需恢复。
    if cache_params is None:
        # 直接返回。
        return
    # 有 cache 时必须提供 snapshot。
    if snapshot is None:
        # 缺少 snapshot 无法保证重算无副作用。
        raise RuntimeError("Qwen checkpointed cache restore requested without a snapshot")
    # 恢复指定层 cache。
    cache_params.restore_layers(snapshot)


class _ReadOnlyQwenTrainingCacheLayer:
    def __init__(self, parent: "_ReadOnlyQwenTrainingCache", layer: Any) -> None:
        # parent 是 read-only cache 总包装器。
        self._parent = parent
        # layer 是原始 cache layer。
        self._layer = layer
        # layer_type 记录 full_attention/linear_attention。
        self.layer_type = getattr(layer, "layer_type", "")
        # model_layer_index 是模型中的全局层号。
        self.model_layer_index = getattr(layer, "model_layer_index", None)
        # has_previous_state 表示该层已有历史状态。
        self.has_previous_state = bool(getattr(layer, "has_previous_state", False))

    @property
    def conv_states(self) -> torch.Tensor:
        # 返回只读 linear attention conv state。
        return self._layer.conv_states

    @property
    def recurrent_states(self) -> torch.Tensor:
        # 返回只读 linear attention recurrent state。
        return self._layer.recurrent_states

    def update_full_attention(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[
        torch.Tensor, torch.Tensor]:
        # full_layer_index 是 full attention cache pool 中的层号。
        full_layer_index = getattr(self._layer, "full_layer_index", None)
        # 该方法只能用于 full attention 层。
        if full_layer_index is None:
            # 防止 linear attention 层误调用。
            raise ValueError("full-attention update called on a non-full-attention layer")
        # base_token_count 是 committed prefix 的 token 数。
        base_token_count = int(getattr(self._layer, "base_full_kv_token_count", 0))
        # base_block_table 是 committed prefix KV block 表。
        base_block_table = tuple(getattr(self._layer, "base_full_kv_block_table", ()))
        # pool 是 full attention KV block pool。
        pool = getattr(self._layer, "full_kv_pool")
        # batch_size 是 suffix batch 行数 B。
        batch_size = int(key_states.shape[0])
        # output_keys 收集每行拼接 base 后的 key。
        output_keys: list[torch.Tensor] = []
        # output_values 收集每行拼接 base 后的 value。
        output_values: list[torch.Tensor] = []
        # base_keys 初始为空。
        base_keys: torch.Tensor | None = None
        # base_values 初始为空。
        base_values: torch.Tensor | None = None
        # 有 committed prefix 时，从 KV pool 读取 base key/value。
        if base_token_count > 0:
            # base_keys/base_values 形状通常 [base_T, heads, head_dim]。
            base_keys, base_values = pool.read_sequence(
                layer_index=full_layer_index,
                block_table=base_block_table,
                token_count=base_token_count,
            )
        # 逐样本构造 full attention 可见 KV。
        for batch_index in range(batch_size):
            # current_keys 是当前 suffix key，形状 [heads, suffix_T, head_dim] 或 Qwen 内部兼容形状。
            current_keys = key_states[batch_index]
            # current_values 是当前 suffix value。
            current_values = value_states[batch_index]
            # 捕获 safe boundary 所需的当前 suffix KV。
            self._parent.capture_full_attention_boundary(
                layer=self._layer,
                batch_index=batch_index,
                key_states=current_keys,
                value_states=current_values,
            )
            # 如果有 base KV，则拼到当前 suffix 前面。
            if base_keys is not None and base_values is not None:
                # base permute 后与 current_keys 的 token 维对齐。
                current_keys = torch.cat((base_keys.permute(1, 0, 2).contiguous(), current_keys), dim=1)
                # value 同步拼接。
                current_values = torch.cat((base_values.permute(1, 0, 2).contiguous(), current_values), dim=1)
            # 收集该样本 key。
            output_keys.append(current_keys)
            # 收集该样本 value。
            output_values.append(current_values)
        # 返回 [B, heads, base_T+suffix_T, head_dim] 风格的 key/value。
        return torch.stack(output_keys, dim=0).contiguous(), torch.stack(output_values, dim=0).contiguous()

    def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
        # read-only cache 不接受当前 forward 写入的新 conv_states。
        del conv_states
        # 返回原始 committed conv state。
        return self._layer.conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
        # read-only cache 不接受当前 forward 写入的新 recurrent_states。
        del recurrent_states
        # 返回原始 committed recurrent state。
        return self._layer.recurrent_states

    def get_seq_length(self) -> int:
        # 委托原始 cache layer 返回已提交序列长度。
        return self._layer.get_seq_length()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # 委托原始 cache layer 计算 mask size。
        return self._layer.get_mask_sizes(query_length)

    def snapshot(self) -> Any:
        # read-only layer snapshot 直接委托原始 layer。
        return self._layer.snapshot()

    def restore(self, snapshot: Any) -> None:
        # read-only wrapper 不需要恢复写入，因为它本身不写原 layer。
        del snapshot


class _ReadOnlyQwenTrainingCache:
    # checkpoint_safe=True 表示该 wrapper 自身支持 snapshot/restore 语义。
    checkpoint_safe = True
    # read_only_training_cache=True 让 layer forward 选择只读 cache 路径。
    read_only_training_cache = True

    def __init__(self, cache: Any) -> None:
        # _cache 是原始 continuous cache adapter。
        self._cache = cache
        # boundary_delta_tokens 表示需要捕获的 safe commit delta token 数。
        self.boundary_delta_tokens = int(getattr(cache, "_training_boundary_delta_tokens", 0) or 0)
        # boundary_sample_index 表示从 batch 中哪一行捕获 safe boundary。
        self.boundary_sample_index = int(getattr(cache, "_training_boundary_sample_index", 0) or 0)
        # layers 为每个原始 cache layer 包一层 read-only adapter。
        self.layers = [_ReadOnlyQwenTrainingCacheLayer(self, layer) for layer in cache.layers]

    def __len__(self) -> int:
        # 返回 cache layer 数。
        return len(self.layers)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs) -> tuple[
        torch.Tensor, torch.Tensor]:
        # full attention update 额外参数在 read-only 路径不使用。
        del args, kwargs
        # 委托对应 layer 拼接 base KV，但不把 suffix 写回 committed cache。
        return self.layers[layer_idx].update_full_attention(key_states, value_states)

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
        # 额外参数不使用。
        del kwargs
        # 返回 committed conv state，不接受本次 forward 写入。
        return self.layers[layer_idx].update_conv_state(conv_states)

    def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
        # 额外参数不使用。
        del kwargs
        # 返回 committed recurrent state，不接受本次 forward 写入。
        return self.layers[layer_idx].update_recurrent_state(recurrent_states)

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        # 不指定层时，检查任意 linear attention 层是否有历史状态。
        if layer_idx is None:
            # 只对 linear attention 层检查 previous_state。
            return any(layer.has_previous_state for layer in self.layers if layer.layer_type == "linear_attention")
        # 指定层时返回该层状态标记。
        return self.layers[layer_idx].has_previous_state

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # full attention 层用 layer 自己的 seq length。
        if self.layers[layer_idx].layer_type == "full_attention":
            # 返回 committed prefix 长度。
            return self.layers[layer_idx].get_seq_length()
        # linear attention 仍委托原始 cache。
        return self._cache.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        # full attention 层用 layer 自己的 mask size。
        if self.layers[layer_idx].layer_type == "full_attention":
            # query_length 是当前 suffix 查询长度。
            return self.layers[layer_idx].get_mask_sizes(query_length)
        # linear attention mask size 委托原始 cache。
        return self._cache.get_mask_sizes(query_length, layer_idx)

    def snapshot_layers(self, layer_indices: Sequence[int]) -> tuple[Any, ...]:
        # 返回每个 layer 的 snapshot。
        return tuple(self.layers[layer_index].snapshot() for layer_index in layer_indices)

    def restore_layers(self, snapshots: Sequence[Any]) -> None:
        # 逐个 snapshot 恢复对应 layer。
        for snapshot in snapshots:
            # snapshot 中提取模型层号；兼容 tuple 格式。
            layer_index = int(
                getattr(snapshot, "model_layer_index", snapshot[0] if isinstance(snapshot, tuple) else -1))
            # 有效层号才恢复。
            if layer_index >= 0:
                # read-only layer restore 通常为空操作。
                self.layers[layer_index].restore(snapshot)

    def capture_full_attention_boundary(
            self,
            *,
            layer: Any,
            batch_index: int,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
    ) -> None:
        # 只有 no_grad boundary replay 才捕获 full attention boundary。
        if self.boundary_delta_tokens <= 0 or torch.is_grad_enabled():
            # 训练 suffix 期间不能写 committed boundary。
            return
        # 只捕获指定样本行。
        if int(batch_index) != self.boundary_sample_index:
            # 其他样本是 batch 冗余训练行。
            return
        # full_layer_index 是 full KV pool 中的层号。
        full_layer_index = getattr(layer, "full_layer_index", None)
        # 非 full attention 层跳过。
        if full_layer_index is None:
            # 没有 full KV 可写。
            return
        # token_count 是本次要写入 boundary 的 token 数。
        token_count = min(self.boundary_delta_tokens, int(key_states.shape[1]))
        # token_count 必须为正。
        if token_count <= 0:
            # 没有 delta token 可提交。
            return
        # block_tables 可能是 batch 级工作 block 表。
        block_tables = getattr(layer, "full_kv_block_tables", None)
        # 没有 batch 表时使用单行 block_table。
        if block_tables is None:
            # block_table 是当前 layer 的工作 KV blocks。
            block_table = tuple(getattr(layer, "full_kv_block_table", ()))
        else:
            # 按 batch_index 取该样本的 working block 表。
            block_table = tuple(block_tables[int(batch_index)])
        # pool 是 full attention KV block pool。
        pool = getattr(layer, "full_kv_pool")
        # sequence_keys 转成 pool 写入格式 [token_count, heads, head_dim]。
        sequence_keys = key_states[:, :token_count, :].permute(1, 0, 2).contiguous()
        # sequence_values 同步转换。
        sequence_values = value_states[:, :token_count, :].permute(1, 0, 2).contiguous()
        # 将 boundary KV 写入 working block 表。
        pool.write_sequence(
            layer_index=int(full_layer_index),
            block_table=block_table,
            key_states=sequence_keys,
            value_states=sequence_values,
        )
        # captured 记录已经捕获 boundary 的 full attention 层。
        captured = getattr(self._cache, "_training_boundary_captured_full_attention_layers", None)
        # 如果原 cache 提供集合，则标记该层已捕获。
        if captured is not None:
            # 后续 commit 会检查哪些层完成捕获。
            captured.add(int(full_layer_index))

    def capture_linear_attention_boundary(
            self,
            *,
            layer_idx: int,
            conv_states: torch.Tensor,
            recurrent_states: torch.Tensor,
    ) -> None:
        # 只有 no_grad boundary replay 才捕获 linear attention boundary。
        if self.boundary_delta_tokens <= 0 or torch.is_grad_enabled():
            # 训练 suffix 期间不能写 committed linear state。
            return
        # 取原始 cache layer。
        layer = self.layers[int(layer_idx)]._layer
        # linear_layer_index 是 linear cache store 中的层号。
        linear_layer_index = getattr(layer, "linear_layer_index", None)
        # 非 linear attention 层跳过。
        if linear_layer_index is None:
            # 没有 linear cache 可写。
            return
        # store 是专门保存 safe boundary linear state 的临时 store。
        store = getattr(self._cache, "_training_boundary_linear_cache_store", None)
        # 首次捕获时按原 cache spec 创建 batch_size=1 的 store。
        if store is None:
            # source_store 是原始 linear cache store。
            source_store = getattr(self._cache, "linear_cache_store")
            # spec 描述 conv/recurrent state 形状和 dtype。
            spec = source_store.spec
            # 创建只保存 boundary 样本的 linear cache store。
            store = QwenLinearAttentionCacheStore(
                QwenLinearAttentionCacheSpec(
                    layer_count=spec.layer_count,
                    batch_size=1,
                    conv_dim=spec.conv_dim,
                    conv_kernel_size=spec.conv_kernel_size,
                    num_value_heads=spec.num_value_heads,
                    key_head_dim=spec.key_head_dim,
                    value_head_dim=spec.value_head_dim,
                    conv_dtype=spec.conv_dtype,
                    recurrent_dtype=spec.recurrent_dtype,
                    device=source_store.device,
                )
            )
            # 缓存在原 cache 上，供后续 commit 使用。
            setattr(self._cache, "_training_boundary_linear_cache_store", store)
        # sample 是需要提交的 batch 行。
        sample = self.boundary_sample_index
        # 写入该层 boundary conv/recurrent state，形状批维为 [1, ...]。
        store.replace_layer_state(
            int(linear_layer_index),
            conv_states=conv_states[sample: sample + 1].detach(),
            recurrent_states=recurrent_states[sample: sample + 1].detach(),
        )


def _read_only_qwen_training_cache(cache_params: Any | None) -> Any | None:
    # 没有 cache 或 cache 已 checkpoint_safe 时直接返回。
    if cache_params is None or bool(getattr(cache_params, "checkpoint_safe", False)):
        # 不需要 read-only wrapper。
        return cache_params
    # 没有 layers 属性说明不是 Qwen cache adapter。
    if not hasattr(cache_params, "layers"):
        # 保持原对象。
        return cache_params
    # 包装成 read-only cache，避免训练 suffix forward 写回 committed state。
    return _ReadOnlyQwenTrainingCache(cache_params)


def _prefetch_future_chunks(
        manager: MultiLayerWindowResidentManager,
        chunks: Sequence[LayerWindow],
        *,
        current_index: int,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "prefetch",
) -> None:
    # manager 未开启 prefetch 时直接返回。
    if not manager.prefetch_enabled:
        # 同步 materialize 路径不做预取。
        return
    # remaining_slots 是除当前计算 bucket 外还能用于 future prefetch 的 bucket slot 数。
    remaining_slots = estimate_prefetch_parameter_bucket_slots(manager.schedule)
    # 从当前 chunk 之后开始看未来 chunk。
    for future in chunks[current_index + 1:]:
        # 未来 chunk 超过可预取 slot 预算时停止。
        if future.size > remaining_slots:
            # 避免预取距离过远占满 GPU slot。
            return
        # 空闲参数 slot 必须能容纳完整 future chunk，否则 block=False 路径会在中途 acquire 时阻塞。
        if manager.free_parameter_transfer_slots < future.size:
            # 等当前计算释放 slot 后下一轮再预取，保持 Megatron 式 bucket 级 overlap 语义。
            return
        # enqueue 未来 chunk 的非阻塞 H2D。
        with _profile_stage(profiler, f"layers.{profile_scope}.prefetch_enqueue"):
            # block=False 表示只提交传输任务。
            manager.prefetch_layer_window(future, block=False)
        # 扣减已预取 bucket slot 数。
        remaining_slots -= future.size
        # 预算耗尽则停止。
        if remaining_slots <= 0:
            # 不再预取更远 chunk。
            return


@dataclass(frozen=True, slots=True)
class _QwenTrainStepInternalResult:
    # loss 是单个训练 step 的标量 loss。
    loss: float
    # resident_update_params 是 resident 视觉模块更新参数数。
    resident_update_params: int
    # resident_optimizer_state_tensors 是 resident optimizer 状态张量数。
    resident_optimizer_state_tensors: int
    # resident_optimizer_state_numel 是 resident optimizer 状态元素数。
    resident_optimizer_state_numel: int
    # seq_len 是本 step 实际序列长度 T。
    seq_len: int
    # batch_size 是本 step 实际 batch 行数 B。
    batch_size: int
    # loss_skipped 表示当前 batch 没有有效监督 token。
    loss_skipped: bool = False
    # resident_optimizer_step_applied 表示本 step 是否执行了 resident 参数更新。
    resident_optimizer_step_applied: bool = False
    # gradient_accumulation_scale 是本 step 所属累积窗口的 micro-batch 数。
    gradient_accumulation_scale: int = 1
    # profile 保存本 step 内部阶段耗时/显存。
    profile: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CudaGlobalMemorySampleResult:
    # start_used_bytes 是采样开始时整卡已用显存。
    start_used_bytes: int
    # start_free_bytes 是采样开始时整卡空闲显存。
    start_free_bytes: int
    # end_used_bytes 是采样结束时整卡已用显存。
    end_used_bytes: int
    # end_free_bytes 是采样结束时整卡空闲显存。
    end_free_bytes: int
    # peak_used_bytes 是采样期间整卡已用显存峰值。
    peak_used_bytes: int
    # min_free_bytes 是采样期间整卡最小空闲显存。
    min_free_bytes: int
    # total_bytes 是整卡总显存。
    total_bytes: int
    # sample_count 是采样点数量。
    sample_count: int


@dataclass(frozen=True, slots=True)
class _CudaProcessMemorySampleResult:
    # start_used_bytes 是当前进程采样开始显存占用。
    start_used_bytes: int
    # end_used_bytes 是当前进程采样结束显存占用。
    end_used_bytes: int
    # peak_used_bytes 是当前进程采样期间峰值显存占用。
    peak_used_bytes: int
    # sample_count 是采样点数量。
    sample_count: int


class _CudaGlobalMemorySampler:
    """采样整张 CUDA 设备显存，包含非 PyTorch 和其他进程占用。"""

    def __init__(self, device: torch.device, *, interval_seconds: float = 0.01) -> None:
        # 该采样器只支持 CUDA 设备。
        if device.type != "cuda":
            # CPU 设备没有 CUDA 显存可采样。
            raise ValueError("CudaGlobalMemorySampler requires a CUDA device")
        # 采样间隔必须为正。
        if interval_seconds <= 0:
            # 非正间隔会导致采样线程忙等或不工作。
            raise ValueError("interval_seconds must be positive")
        # device 是要采样的 CUDA 设备。
        self.device = device
        # interval_seconds 是后台线程采样间隔。
        self.interval_seconds = float(interval_seconds)
        # _stop 是停止后台线程的事件。
        self._stop = threading.Event()
        # _lock 保护采样数据。
        self._lock = threading.Lock()
        # _thread 是后台采样线程。
        self._thread: threading.Thread | None = None
        # _error 保存后台线程异常。
        self._error: BaseException | None = None
        # _started 防止重复 start。
        self._started = False
        # _start_used 记录开始已用显存。
        self._start_used = 0
        # _start_free 记录开始空闲显存。
        self._start_free = 0
        # _end_used 记录最近一次已用显存。
        self._end_used = 0
        # _end_free 记录最近一次空闲显存。
        self._end_free = 0
        # _peak_used 记录采样期间最大已用显存。
        self._peak_used = 0
        # _min_free 记录采样期间最小空闲显存。
        self._min_free = 0
        # _total 记录设备总显存。
        self._total = 0
        # _samples 记录采样点数。
        self._samples = 0

    def start(self) -> "_CudaGlobalMemorySampler":
        # 不允许重复启动同一个采样器。
        if self._started:
            # 重复启动会创建多个线程并污染统计。
            raise RuntimeError("CUDA global memory sampler already started")
        # 先同步读取一次整卡显存快照。
        used, free, total = _cuda_global_memory_snapshot(self.device)
        # 标记已启动。
        self._started = True
        # 初始化开始已用显存。
        self._start_used = used
        # 初始化开始空闲显存。
        self._start_free = free
        # 初始化结束已用显存。
        self._end_used = used
        # 初始化结束空闲显存。
        self._end_free = free
        # 初始化峰值已用显存。
        self._peak_used = used
        # 初始化最小空闲显存。
        self._min_free = free
        # 初始化总显存。
        self._total = total
        # 初始快照算一个采样点。
        self._samples = 1
        # 创建后台采样线程。
        self._thread = threading.Thread(target=self._run, name="gui-cuda-global-memory-sampler", daemon=True)
        # 启动后台线程。
        self._thread.start()
        # 返回 self 便于链式调用。
        return self

    def stop(self) -> _CudaGlobalMemorySampleResult:
        # stop 必须在 start 后调用。
        if not self._started:
            # 未启动没有统计结果。
            raise RuntimeError("CUDA global memory sampler was not started")
        # 通知后台线程停止。
        self._stop.set()
        # 等待后台线程退出。
        if self._thread is not None:
            # join 保证不会再写采样字段。
            self._thread.join()
        # 后台线程异常时抛出。
        if self._error is not None:
            # 保留原异常。
            raise RuntimeError("CUDA global memory sampler failed") from self._error
        # stop 时再读取一次最终快照。
        used, free, total = _cuda_global_memory_snapshot(self.device)
        # 加锁更新最终统计。
        with self._lock:
            # 记录结束已用显存。
            self._end_used = used
            # 记录结束空闲显存。
            self._end_free = free
            # 更新总显存。
            self._total = max(self._total, total)
            # 更新峰值已用显存。
            self._peak_used = max(self._peak_used, used)
            # 更新最小空闲显存。
            self._min_free = min(self._min_free, free)
            # stop 快照计入采样点。
            self._samples += 1
            # 返回不可变采样结果。
            return _CudaGlobalMemorySampleResult(
                start_used_bytes=self._start_used,
                start_free_bytes=self._start_free,
                end_used_bytes=self._end_used,
                end_free_bytes=self._end_free,
                peak_used_bytes=self._peak_used,
                min_free_bytes=self._min_free,
                total_bytes=self._total,
                sample_count=self._samples,
            )

    def _run(self) -> None:
        # 后台线程捕获异常并传给 stop。
        try:
            # 按 interval_seconds 循环采样直到 stop。
            while not self._stop.wait(self.interval_seconds):
                # 获取整卡显存快照。
                used, free, total = _cuda_global_memory_snapshot(self.device)
                # 加锁更新共享统计。
                with self._lock:
                    # 更新最近已用显存。
                    self._end_used = used
                    # 更新最近空闲显存。
                    self._end_free = free
                    # 更新总显存。
                    self._total = max(self._total, total)
                    # 更新峰值已用显存。
                    self._peak_used = max(self._peak_used, used)
                    # 更新最小空闲显存。
                    self._min_free = min(self._min_free, free)
                    # 增加采样计数。
                    self._samples += 1
        except BaseException as exc:
            # 保存后台线程异常。
            self._error = exc


class _CudaProcessMemorySampler:
    """通过 NVML 采样当前进程 CUDA 显存，作为 GUI 生产峰值显存口径。"""

    def __init__(self, device: torch.device, *, interval_seconds: float = 0.01) -> None:
        # 该采样器只支持 CUDA 设备。
        if device.type != "cuda":
            # CPU 设备没有进程 CUDA 显存。
            raise ValueError("CudaProcessMemorySampler requires a CUDA device")
        # 采样间隔必须为正。
        if interval_seconds <= 0:
            # 非正间隔会导致采样异常。
            raise ValueError("interval_seconds must be positive")
        # device 是要采样的 CUDA 设备。
        self.device = device
        # interval_seconds 是后台采样间隔。
        self.interval_seconds = float(interval_seconds)
        # _stop 是停止线程事件。
        self._stop = threading.Event()
        # _lock 保护采样字段。
        self._lock = threading.Lock()
        # _thread 是后台线程。
        self._thread: threading.Thread | None = None
        # _error 保存后台线程异常。
        self._error: BaseException | None = None
        # _started 防止重复启动。
        self._started = False
        # _start_used 是开始时当前进程显存。
        self._start_used = 0
        # _end_used 是最近一次当前进程显存。
        self._end_used = 0
        # _peak_used 是采样期间当前进程峰值显存。
        self._peak_used = 0
        # _samples 是采样点数。
        self._samples = 0

    def start(self) -> "_CudaProcessMemorySampler":
        # 不允许重复启动。
        if self._started:
            # 重复启动会污染峰值统计。
            raise RuntimeError("CUDA process memory sampler already started")
        # 读取当前进程显存占用。
        used = _cuda_process_used_bytes(self.device)
        # 标记已启动。
        self._started = True
        # 初始化开始值。
        self._start_used = used
        # 初始化结束值。
        self._end_used = used
        # 初始化峰值。
        self._peak_used = used
        # 初始快照算一个采样点。
        self._samples = 1
        # 创建后台采样线程。
        self._thread = threading.Thread(target=self._run, name="gui-cuda-process-memory-sampler", daemon=True)
        # 启动线程。
        self._thread.start()
        # 返回 self 便于链式调用。
        return self

    def stop(self) -> _CudaProcessMemorySampleResult:
        # stop 必须在 start 后调用。
        if not self._started:
            # 未启动没有统计结果。
            raise RuntimeError("CUDA process memory sampler was not started")
        # 通知后台线程停止。
        self._stop.set()
        # 等待线程退出。
        if self._thread is not None:
            # join 后不会再写共享字段。
            self._thread.join()
        # 后台异常时抛出。
        if self._error is not None:
            # 保留原异常。
            raise RuntimeError("CUDA process memory sampler failed") from self._error
        # stop 时再读取一次当前进程显存。
        used = _cuda_process_used_bytes(self.device)
        # 加锁更新最终结果。
        with self._lock:
            # 记录结束值。
            self._end_used = used
            # 更新峰值。
            self._peak_used = max(self._peak_used, used)
            # stop 快照计入采样点。
            self._samples += 1
            # 返回采样结果。
            return _CudaProcessMemorySampleResult(
                start_used_bytes=self._start_used,
                end_used_bytes=self._end_used,
                peak_used_bytes=self._peak_used,
                sample_count=self._samples,
            )

    def _run(self) -> None:
        # 后台采样异常会被保存到 _error。
        try:
            # 按 interval_seconds 循环采样。
            while not self._stop.wait(self.interval_seconds):
                # 读取当前进程显存。
                used = _cuda_process_used_bytes(self.device)
                # 加锁更新统计。
                with self._lock:
                    # 记录最近值。
                    self._end_used = used
                    # 更新峰值。
                    self._peak_used = max(self._peak_used, used)
                    # 增加采样计数。
                    self._samples += 1
        except BaseException as exc:
            # 保存后台线程异常。
            self._error = exc


class _TrainStepProfiler:
    def __init__(self, *, enabled: bool, device: torch.device) -> None:
        # enabled 控制是否真正记录 profile。
        self.enabled = enabled
        # device 用于 CUDA 同步和 allocator 读取。
        self.device = device
        # stage_seconds 累计每个阶段耗时。
        self.stage_seconds: dict[str, float] = {}
        # cuda_allocated_after_stage 记录阶段结束时 PyTorch allocator 分配量。
        self.cuda_allocated_after_stage: dict[str, int] = {}
        # cuda_peak_after_stage 记录阶段结束时 PyTorch allocator 峰值。
        self.cuda_peak_after_stage: dict[str, int] = {}

    @contextmanager
    def stage(self, name: str):
        # 未启用 profile 时直接执行代码块。
        if not self.enabled:
            # yield 让调用方代码运行。
            yield
            # 结束空 profile。
            return
        # 开始计时前同步 CUDA，避免异步 kernel 污染阶段归因。
        self._sync_cuda()
        # started 是阶段开始时间。
        started = perf_counter()
        # 运行调用方阶段代码。
        try:
            # 进入代码块。
            yield
        finally:
            # 结束计时前同步 CUDA。
            self._sync_cuda()
            # 累计该阶段耗时。
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + perf_counter() - started
            # CUDA 路径记录 allocator 统计。
            if self.device.type == "cuda":
                # 阶段结束时当前 PyTorch 分配字节数。
                self.cuda_allocated_after_stage[name] = int(torch.cuda.memory_allocated(self.device))
                # 阶段结束时 PyTorch 峰值分配字节数。
                self.cuda_peak_after_stage[name] = int(torch.cuda.max_memory_allocated(self.device))
            # live profile 只在显式开发环境变量下打印，避免生产训练刷屏。
            if _train_profile_live_enabled():
                # elapsed 是该阶段本次耗时，不是同名阶段累计耗时。
                elapsed = perf_counter() - started
                # 通过 DEBUG logger 输出，统一 CLI 日志格式。
                LOG.debug("[train-profile] %s %.3fs", name, elapsed)

    def to_metrics(self) -> dict[str, Any]:
        # 未启用 profile 时返回空 dict。
        if not self.enabled:
            # metrics 不写 profile 字段。
            return {}
        # 返回可 JSON 序列化的 profile 指标。
        return {
            "enabled": True,
            "stage_seconds": dict(self.stage_seconds),
            "stage_cuda_allocated_bytes": dict(self.cuda_allocated_after_stage),
            "stage_cuda_peak_allocated_bytes": dict(self.cuda_peak_after_stage),
            "profiled_stage_seconds_total": sum(self.stage_seconds.values()),
        }

    def _sync_cuda(self) -> None:
        # 只有 CUDA 设备需要同步。
        if self.device.type == "cuda":
            # 同步当前 device 上所有已排队工作。
            torch.cuda.synchronize(self.device)


def _train_profile_enabled() -> bool:
    # 读取环境变量 GUIPILOT_TRAIN_PROFILE。
    return _train_env_flag("GUIPILOT_TRAIN_PROFILE")


def _train_profile_live_enabled() -> bool:
    # GUIPILOT_TRAIN_PROFILE_LIVE 只用于 CLI 开发诊断，默认不影响 GUI/生产日志。
    return _train_env_flag("GUIPILOT_TRAIN_PROFILE_LIVE")


def _train_profile_step_limit() -> int | None:
    # GUIPILOT_TRAIN_PROFILE_STEPS 限制只 profile 前 N 个 step。
    raw = os.environ.get("GUIPILOT_TRAIN_PROFILE_STEPS", "").strip()
    # 空值表示不限制 step 数。
    if not raw:
        # 返回 None 表示无限制。
        return None
    # value 是解析后的 step 限制。
    value = int(raw)
    # step 限制不能为负。
    if value < 0:
        # 负数无意义。
        raise ValueError("GUIPILOT_TRAIN_PROFILE_STEPS cannot be negative")
    # 返回限制值。
    return value


def _train_profile_enabled_for_loop_step(step_index: int) -> bool:
    # 总开关未开启时不 profile。
    if not _train_profile_enabled():
        # 返回 False。
        return False
    # limit 是可选 step 限制。
    limit = _train_profile_step_limit()
    # 没有限制或当前 step 小于限制时启用。
    return limit is None or int(step_index) < limit


def _train_layer_profile_enabled() -> bool:
    # layer profile 是更细粒度开关，只接受 "1"。
    return os.environ.get("GUIPILOT_TRAIN_LAYER_PROFILE") == "1"


def _train_env_flag(name: str) -> bool:
    # raw 是环境变量字符串，转小写。
    raw = os.environ.get(name, "").strip().lower()
    # 空值和常见 false 字符串表示关闭。
    if raw in ("", "0", "false", "no", "off"):
        # 返回 False。
        return False
    # 常见 true 字符串表示开启。
    if raw in ("1", "true", "yes", "on"):
        # 返回 True。
        return True
    # 其他值视为配置错误。
    raise ValueError(f"{name} must be a boolean flag")


def _qwen_train_step_cleanup(device: torch.device) -> None:
    # aggressive 打开时强制执行所有清理动作。
    aggressive = _train_env_flag("GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP")
    # 根据环境变量选择是否每步 GC。
    if aggressive or _train_env_flag("GUIPILOT_TRAIN_FORCE_GC_EACH_STEP"):
        # 回收 Python 对象引用。
        gc.collect()
    # 根据环境变量选择是否每步 empty_cache。
    if device.type == "cuda" and (aggressive or _train_env_flag("GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP")):
        # 释放 PyTorch allocator 可释放缓存。
        torch.cuda.empty_cache()
    # 根据环境变量选择是否每步同步。
    if device.type == "cuda" and (aggressive or _train_env_flag("GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP")):
        # 同步 CUDA 设备，便于调试泄露或耗时。
        torch.cuda.synchronize(device)


def _cuda_process_memory_sample_interval_seconds() -> float:
    # 优先读取当前进程显存采样间隔环境变量。
    env_name = "GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS"
    # raw 是毫秒字符串。
    raw = os.environ.get(env_name, "").strip()
    # 兼容旧全局显存采样变量。
    if not raw:
        # 切换到旧变量名。
        env_name = "GUIPILOT_CUDA_GLOBAL_MEMORY_SAMPLE_MS"
        # 读取旧变量值。
        raw = os.environ.get(env_name, "").strip()
    # 未配置时默认 100ms。
    if not raw:
        # 返回秒。
        return 0.1
    # 解析毫秒值。
    try:
        # value_ms 是浮点毫秒。
        value_ms = float(raw)
    except ValueError as exc:
        # 非数字配置直接报错。
        raise ValueError(f"{env_name} must be numeric") from exc
    # 采样间隔必须为正。
    if value_ms <= 0:
        # 非正值无效。
        raise ValueError(f"{env_name} must be positive")
    # 转换为秒。
    return value_ms / 1000.0


def _cuda_global_memory_sample_interval_seconds() -> float:
    # 全局采样复用当前进程采样间隔配置。
    return _cuda_process_memory_sample_interval_seconds()


def _profile_stage(profiler: _TrainStepProfiler | None, name: str):
    # profiler 为空或未启用时返回空上下文。
    if profiler is None or not profiler.enabled:
        # 不记录任何 profile。
        return nullcontext()
    # 返回实际 profile stage 上下文。
    return profiler.stage(name)


@dataclass(frozen=True, slots=True)
class _QwenDetachedReplayCacheResult:
    # cache_build 是 replay 后得到的 continuous cache adapter 构建结果。
    cache_build: QwenContinuousCacheAdapterBuildResult
    # committed_state 是 replay prefix 后可提交的 cache state。
    committed_state: QwenCommittedCacheState
    # context_token_count 是 committed_state 对应的上下文 token 数。
    context_token_count: int
    # batch_size 是 replay batch 行数。
    batch_size: int


@dataclass(frozen=True, slots=True)
class _QwenContinuousSafeCommitBoundary:
    # sample_index 是 continuous batch 中作为 safe commit 边界的样本行。
    sample_index: int
    # total_token_count 是完整 prefix+suffix 坐标下可提交 token 终点。
    total_token_count: int
    # suffix_token_count 是 suffix 内可提交 token 数。
    suffix_token_count: int
    # history_count 是完整历史坐标下可提交视觉 history slot 终点。
    history_count: int
    # suffix_history_count 是 suffix 内可提交历史视觉 slot 数。
    suffix_history_count: int


@dataclass(frozen=True, slots=True)
class _QwenPreparedContinuousCacheBatch:
    # replay 是本次 prefix replay 结果；复用 prefix 时为 None。
    replay: _QwenDetachedReplayCacheResult | None
    # suffix_batch 是真正参与训练的 suffix batch，形状 [B, T_suffix]。
    suffix_batch: GuiTextPairBatch
    # suffix_cache_build 是 suffix forward 使用的 cache adapter 构建结果。
    suffix_cache_build: QwenContinuousCacheAdapterBuildResult
    # committed_prefix_state 是 suffix 前的 base cache state。
    committed_prefix_state: QwenCommittedCacheState
    # prefix_token_count 是共享 prefix token 数。
    prefix_token_count: int
    # delta_token_count 是本次相对 reusable prefix 新增的 prefix token 数。
    delta_token_count: int
    # prefix_reused 表示是否直接复用了 reusable prefix state。
    prefix_reused: bool
    # safe_commit_boundary 是训练后可提交的最远安全边界。
    safe_commit_boundary: _QwenContinuousSafeCommitBoundary | None = None


@dataclass(frozen=True, slots=True)
class _QwenReusableContinuousPrefixState:
    # committed_state 是可跨 step 复用的 committed cache state。
    committed_state: QwenCommittedCacheState
    # input_ids 是该 state 对应的 prefix token，形状 [1, T_prefix]。
    input_ids: torch.LongTensor
    # history_count 是该 prefix 已包含的历史视觉 slot 数。
    history_count: int
    # frame_indices 是已提交历史视觉帧序号，形状 [1, history_count]。
    frame_indices: torch.LongTensor | None = None
    # dt_buckets 是已提交历史视觉时间间隔桶，形状 [1, history_count]。
    dt_buckets: torch.LongTensor | None = None


# 可复用 prefix state 的序列化格式标识。
QWEN_REUSABLE_PREFIX_STATE_FORMAT = "guipilot.qwen_reusable_continuous_prefix_state"
# 可复用 prefix state 的序列化版本。
QWEN_REUSABLE_PREFIX_STATE_VERSION = 1


def snapshot_qwen_reusable_prefix_state(
        state: _QwenReusableContinuousPrefixState,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    # 先校验 committed cache state 的内部一致性。
    state.committed_state.validate()
    # committed 是可复用 prefix 的 cache state。
    committed = state.committed_state
    # full_kv_pool 保存 full attention KV blocks。
    full_kv_pool = committed.full_kv_pool
    # 校验 committed block table 都属于 pool。
    full_kv_pool.validate_block_table(committed.full_kv_block_table)
    # 可复用 prefix 只支持 batch_size=1 的 linear cache。
    if committed.linear_cache_store.spec.batch_size != 1:
        # 多 batch committed state 无法作为共享 prefix 恢复。
        raise ValueError("reusable prefix linear cache state must have batch_size=1")
    # input_ids token 数必须等于 context_token_count。
    if int(state.input_ids.numel()) != int(committed.context_token_count):
        # 否则恢复后 token/cache 对不上。
        raise ValueError("reusable prefix input_ids length must match committed context length")
    # history_count 不能为负。
    if state.history_count < 0:
        # 负历史 slot 无意义。
        raise ValueError("reusable prefix history_count cannot be negative")

    # block_ids 是要从 full KV pool 中保存的 block 编号。
    block_ids = torch.tensor(tuple(int(block) for block in committed.full_kv_block_table), device=full_kv_pool.device)
    # tensors 保存可恢复 prefix state 的张量数据。
    tensors: dict[str, torch.Tensor] = {
        "input_ids": state.input_ids.detach().cpu().to(dtype=torch.long).contiguous(),
        "full_kv_keys": full_kv_pool.keys.index_select(1, block_ids).detach().cpu().contiguous(),
        "full_kv_values": full_kv_pool.values.index_select(1, block_ids).detach().cpu().contiguous(),
        "linear_conv_states": committed.linear_cache_store.conv_states.detach().cpu().contiguous(),
        "linear_recurrent_states": committed.linear_cache_store.recurrent_states.detach().cpu().contiguous(),
    }
    # frame_indices 可选保存。
    if state.frame_indices is not None:
        # frame_indices 形状 [1, history_count]。
        tensors["frame_indices"] = state.frame_indices.detach().cpu().to(dtype=torch.long).contiguous()
    # dt_buckets 可选保存。
    if state.dt_buckets is not None:
        # dt_buckets 形状 [1, history_count]。
        tensors["dt_buckets"] = state.dt_buckets.detach().cpu().to(dtype=torch.long).contiguous()
    # metadata 保存恢复所需的 shape/spec 信息。
    metadata = {
        "format": QWEN_REUSABLE_PREFIX_STATE_FORMAT,
        "version": QWEN_REUSABLE_PREFIX_STATE_VERSION,
        "state_id": str(committed.state_id),
        "context_token_count": int(committed.context_token_count),
        "history_count": int(state.history_count),
        "full_kv_committed_block_count": len(committed.full_kv_block_table),
        "full_kv_block_size_tokens": int(full_kv_pool.spec.block_size_tokens),
        "full_kv_layer_count": int(full_kv_pool.spec.layer_count),
        "full_kv_heads": int(full_kv_pool.spec.kv_heads),
        "full_kv_head_dim": int(full_kv_pool.spec.head_dim),
        "linear_layer_count": int(committed.linear_cache_store.spec.layer_count),
        "linear_batch_size": int(committed.linear_cache_store.spec.batch_size),
    }
    # 返回 tensors 和 JSON metadata。
    return tensors, metadata


def restore_qwen_reusable_prefix_state(
        tensors: dict[str, torch.Tensor],
        metadata: dict[str, Any],
        *,
        device: torch.device | str,
        additional_full_kv_blocks: int = 0,
) -> _QwenReusableContinuousPrefixState:
    # 检查格式标识。
    if str(metadata.get("format", "")) != QWEN_REUSABLE_PREFIX_STATE_FORMAT:
        # 防止误读其他 checkpoint。
        raise ValueError("unsupported reusable prefix state format")
    # 检查版本。
    if int(metadata.get("version", -1)) != QWEN_REUSABLE_PREFIX_STATE_VERSION:
        # 未知版本不保证兼容。
        raise ValueError("unsupported reusable prefix state version")
    # 额外 full KV blocks 不能为负。
    if additional_full_kv_blocks < 0:
        # 负扩容无意义。
        raise ValueError("additional_full_kv_blocks cannot be negative")
    # required 是恢复必须包含的张量名。
    required = {
        "input_ids",
        "full_kv_keys",
        "full_kv_values",
        "linear_conv_states",
        "linear_recurrent_states",
    }
    # missing 收集缺失张量。
    missing = sorted(name for name in required if name not in tensors)
    # 必须没有缺失。
    if missing:
        # 缺失任意张量都无法恢复 cache。
        raise ValueError(f"reusable prefix state is missing tensors: {missing}")

    # full_kv_keys 是 CPU 上的 full attention key，形状 [layers, blocks, block_T, heads, dim]。
    full_kv_keys = tensors["full_kv_keys"].detach().cpu().contiguous()
    # full_kv_values 是对应 value，形状同 keys。
    full_kv_values = tensors["full_kv_values"].detach().cpu().contiguous()
    # key/value 形状必须一致。
    if full_kv_keys.shape != full_kv_values.shape:
        # 否则不能一起写入 KV pool。
        raise ValueError("full_kv_keys and full_kv_values must have the same shape")
    # full KV 必须是 5 维。
    if full_kv_keys.ndim != 5:
        # 形状语义固定为 [layers, blocks, block_tokens, kv_heads, head_dim]。
        raise ValueError("full KV tensors must have shape [layers, blocks, block_tokens, kv_heads, head_dim]")
    # 拆出 full KV pool spec。
    full_layer_count, committed_block_count, block_size_tokens, kv_heads, head_dim = (
        int(full_kv_keys.shape[0]),
        int(full_kv_keys.shape[1]),
        int(full_kv_keys.shape[2]),
        int(full_kv_keys.shape[3]),
        int(full_kv_keys.shape[4]),
    )
    # 至少要保存一个 block。
    if committed_block_count <= 0:
        # 没有 block 无法表示非空 prefix。
        raise ValueError("reusable prefix state must contain at least one committed KV block")
    # declared_blocks 是 metadata 中声明的 block 数。
    declared_blocks = int(metadata.get("full_kv_committed_block_count", committed_block_count))
    # metadata 和 tensor shape 必须一致。
    if declared_blocks != committed_block_count:
        # 不一致说明 checkpoint 损坏。
        raise ValueError("full_kv_committed_block_count does not match tensor shape")
    # context_token_count 是 prefix token 数。
    context_token_count = int(metadata.get("context_token_count", 0))
    # prefix token 数必须为正。
    if context_token_count <= 0:
        # 0 token prefix 没有可复用 state。
        raise ValueError("reusable prefix context_token_count must be positive")
    # context 不能超过 saved KV block 容量。
    if context_token_count > committed_block_count * block_size_tokens:
        # 否则 KV block 不足以容纳 prefix。
        raise ValueError("reusable prefix context exceeds saved full KV capacity")

    # resolved_device 是恢复目标设备。
    resolved_device = torch.device(device)
    # 创建 full attention KV block pool，并可额外预留 blocks。
    full_kv_pool = FullAttentionKVBlockPool(
        FullAttentionKVCacheSpec(
            layer_count=full_layer_count,
            block_count=committed_block_count + int(additional_full_kv_blocks),
            block_size_tokens=block_size_tokens,
            kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=full_kv_keys.dtype,
            device=resolved_device,
        )
    )
    # 分配保存的 committed blocks。
    committed_blocks = full_kv_pool.allocate(committed_block_count)
    # block_ids 是目标 pool 中的 block 编号。
    block_ids = torch.tensor(committed_blocks, device=full_kv_pool.device)
    # 把保存的 key 写回目标设备 KV pool。
    full_kv_pool.keys.index_copy_(1, block_ids,
                                  full_kv_keys.to(device=full_kv_pool.device, dtype=full_kv_pool.spec.dtype))
    # 把保存的 value 写回目标设备 KV pool。
    full_kv_pool.values.index_copy_(1, block_ids,
                                    full_kv_values.to(device=full_kv_pool.device, dtype=full_kv_pool.spec.dtype))

    # conv_states 是 linear attention conv cache，形状 [layers, 1, conv_dim, kernel]。
    conv_states = tensors["linear_conv_states"].detach().cpu().contiguous()
    # recurrent_states 是 linear attention recurrent cache，形状 [layers, 1, heads, key_dim, value_dim]。
    recurrent_states = tensors["linear_recurrent_states"].detach().cpu().contiguous()
    # conv_states 必须 4 维。
    if conv_states.ndim != 4:
        # 形状语义固定。
        raise ValueError("linear_conv_states must have shape [layers, batch, conv_dim, kernel]")
    # recurrent_states 必须 5 维。
    if recurrent_states.ndim != 5:
        # 形状语义固定。
        raise ValueError("linear_recurrent_states must have shape [layers, batch, value_heads, key_dim, value_dim]")
    # linear cache 两类状态 layer_count 必须一致。
    if int(conv_states.shape[0]) != int(recurrent_states.shape[0]):
        # 不一致无法构造同一个 store。
        raise ValueError("linear cache layer counts do not match")
    # reusable prefix 只支持 batch_size=1。
    if int(conv_states.shape[1]) != 1 or int(recurrent_states.shape[1]) != 1:
        # 多 batch state 不能作为共享 prefix。
        raise ValueError("restored reusable prefix linear cache must have batch_size=1")
    # 创建 linear attention cache store。
    linear_cache_store = QwenLinearAttentionCacheStore(
        QwenLinearAttentionCacheSpec(
            layer_count=int(conv_states.shape[0]),
            batch_size=1,
            conv_dim=int(conv_states.shape[2]),
            conv_kernel_size=int(conv_states.shape[3]),
            num_value_heads=int(recurrent_states.shape[2]),
            key_head_dim=int(recurrent_states.shape[3]),
            value_head_dim=int(recurrent_states.shape[4]),
            conv_dtype=conv_states.dtype,
            recurrent_dtype=recurrent_states.dtype,
            device=resolved_device,
        )
    )
    # 恢复 conv cache 到目标设备。
    linear_cache_store.conv_states.copy_(
        conv_states.to(device=linear_cache_store.device, dtype=linear_cache_store.spec.conv_dtype))
    # 恢复 recurrent cache 到目标设备。
    linear_cache_store.recurrent_states.copy_(
        recurrent_states.to(device=linear_cache_store.device, dtype=linear_cache_store.spec.recurrent_dtype)
    )

    # 创建 committed cache state。
    committed_state = QwenCommittedCacheState(
        state_id=str(metadata.get("state_id") or "restored-reusable-prefix"),
        context_token_count=context_token_count,
        full_kv_pool=full_kv_pool,
        linear_cache_store=linear_cache_store,
        full_kv_block_table=committed_blocks,
    )
    # 校验恢复后的 state。
    committed_state.validate()

    # input_ids 恢复为 CPU long，形状 [1, context_token_count] 或等价展平。
    input_ids = tensors["input_ids"].detach().cpu().to(dtype=torch.long).contiguous()
    # input_ids token 数必须匹配 context_token_count。
    if int(input_ids.numel()) != context_token_count:
        # 否则 token 历史和 KV 历史不一致。
        raise ValueError("restored reusable prefix input_ids length must match context_token_count")
    # history_count 是已包含的历史视觉 slot 数。
    history_count = int(metadata.get("history_count", 0))
    # history_count 不能为负。
    if history_count < 0:
        # 负历史长度无意义。
        raise ValueError("history_count cannot be negative")
    # frame_indices 可选恢复。
    frame_indices = tensors.get("frame_indices")
    # dt_buckets 可选恢复。
    dt_buckets = tensors.get("dt_buckets")
    # 返回可复用 prefix state。
    return _QwenReusableContinuousPrefixState(
        committed_state=committed_state,
        input_ids=input_ids,
        history_count=history_count,
        frame_indices=None if frame_indices is None else frame_indices.detach().cpu().to(dtype=torch.long).contiguous(),
        dt_buckets=None if dt_buckets is None else dt_buckets.detach().cpu().to(dtype=torch.long).contiguous(),
    )


def _select_qwen_continuous_safe_commit_boundary(
        batch: GuiTextPairBatch,
        *,
        base_prefix_token_count: int | None = None,
        base_prefix_history_count: int | None = None,
) -> _QwenContinuousSafeCommitBoundary | None:
    # 没有 safe commit token 元数据时不提交。
    if not batch.continuous_safe_commit_lengths:
        # 返回 None 表示无安全边界。
        return None
    # safe commit 依赖 prefix 长度。
    if not batch.continuous_prefix_lengths:
        # 缺失 prefix 元数据无法解释 commit 坐标。
        raise ValueError("safe commit metadata requires continuous_prefix_lengths")
    # 没有 reusable base 时，用完整 batch 的 prefix/suffix 坐标。
    if base_prefix_token_count is None:
        # suffix_commit_lengths 是每行 suffix 内可提交 token 数。
        suffix_commit_lengths = continuous_safe_commit_suffix_lengths(batch)
    else:
        # 有 reusable base 时，commit_len 减去 base_prefix_token_count。
        suffix_commit_lengths = tuple(
            max(0, int(commit_len) - int(base_prefix_token_count))
            for commit_len in batch.continuous_safe_commit_lengths
        )
    # 没有可提交 suffix 时返回 None。
    if not suffix_commit_lengths:
        # 无边界。
        return None
    # batch_size 是 batch 行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # best_index 选择可提交 suffix token 最多的样本行。
    best_index = max(range(batch_size), key=lambda index: int(suffix_commit_lengths[index]))
    # best_suffix_len 是该行 suffix 内可提交 token 数。
    best_suffix_len = int(suffix_commit_lengths[best_index])
    # 没有正数提交长度时返回 None。
    if best_suffix_len <= 0:
        # 无安全边界。
        return None
    # total_commit_len 是完整坐标系的提交终点。
    total_commit_len = int(batch.continuous_safe_commit_lengths[best_index])
    # base_token_count 是当前 reusable base 长度。
    base_token_count = (
        int(batch.continuous_prefix_lengths[best_index])
        if base_prefix_token_count is None
        else int(base_prefix_token_count)
    )
    # commit 边界不能早于 base prefix。
    if total_commit_len < base_token_count:
        # 这会回退已提交 cache。
        raise ValueError("safe commit boundary cannot be before the reusable base prefix")
    # safe commit 不能包含监督 label token。
    if int((batch.labels[best_index, :total_commit_len] != IGNORE_INDEX).sum().item()) != 0:
        # 被监督的当前预测部分不能直接写入历史 cache。
        raise ValueError("safe commit boundary cannot include supervised label tokens")
    # safe commit 不能包含当前 Qwen 原生视觉 token。
    if batch.mm_token_type_ids is not None:
        # 检查 base 到 commit 边界之间是否有 native image token。
        unsafe_native_tokens = int(
            (batch.mm_token_type_ids[best_index, base_token_count:total_commit_len] == 1).sum().item())
        # 有 native image token 则不安全。
        if unsafe_native_tokens != 0:
            # 当前原生视觉需要训练后转换为 openpilot 历史表示才能提交。
            raise ValueError("safe commit boundary cannot include current native Qwen image tokens")
    # history_count 默认 0。
    history_count = 0
    # suffix_history_count 默认 0。
    suffix_history_count = 0
    # 有 history commit 元数据时计算视觉 history 边界。
    if batch.continuous_safe_commit_history_lengths:
        # history_count 是完整历史坐标系提交终点。
        history_count = int(batch.continuous_safe_commit_history_lengths[best_index])
        # 有 reusable base 时使用传入 base_prefix_history_count。
        if base_prefix_history_count is not None:
            # prefix_history_count 是已提交历史 slot 数。
            prefix_history_count = int(base_prefix_history_count)
        else:
            # 否则从 batch prefix history metadata 读取。
            prefix_history_count = (
                int(batch.continuous_prefix_history_lengths[best_index])
                if batch.continuous_prefix_history_lengths
                else 0
            )
        # suffix_history_count 是 suffix 内新增可提交历史 slot 数。
        suffix_history_count = max(0, history_count - prefix_history_count)
    # 返回 safe commit boundary。
    return _QwenContinuousSafeCommitBoundary(
        sample_index=best_index,
        total_token_count=total_commit_len,
        suffix_token_count=best_suffix_len,
        history_count=history_count,
        suffix_history_count=suffix_history_count,
    )


def _prepare_qwen_session_continuous_cache_training_batch(
        *,
        model: GuiVLAModel,
        manager: MultiLayerWindowResidentManager,
        schedule: TrainingScheduleConfig,
        batch: GuiTextPairBatch,
        cache_block_size_tokens: int,
        cache_reserved_context_tokens: int | None = None,
        state_id: str,
        device: torch.device,
        dtype: torch.dtype,
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
        profiler: _TrainStepProfiler | None = None,
) -> _QwenPreparedContinuousCacheBatch:
    # cache block size 必须为正。
    if cache_block_size_tokens <= 0:
        # 0 token block 无法分配 KV cache。
        raise ValueError("cache_block_size_tokens must be positive")
    # reserved context 若提供必须为正。
    if cache_reserved_context_tokens is not None and cache_reserved_context_tokens <= 0:
        # 非正预留长度无意义。
        raise ValueError("cache_reserved_context_tokens must be positive when provided")
    # batch 必须有 continuous prefix 元数据。
    if not batch.continuous_prefix_lengths:
        # 否则无法构造 prefix cache。
        raise ValueError("batch is missing continuous_prefix_lengths")
    # batch 必须有 continuous suffix 元数据。
    if not batch.continuous_suffix_lengths:
        # 否则无法切训练 suffix。
        raise ValueError("batch is missing continuous_suffix_lengths")
    # batch_size 是完整 batch 行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # prefix_len 是共享 prefix token 数。
    prefix_len = int(batch.continuous_prefix_lengths[0])
    # prefix 必须非空。
    if prefix_len <= 0:
        # 0 prefix 无需 detached replay。
        raise ValueError("continuous session cache preparation requires a nonzero prefix")
    # 每行 suffix 必须非空。
    if any(int(length) <= 0 for length in batch.continuous_suffix_lengths):
        # 空 suffix 无训练内容。
        raise ValueError("continuous session cache preparation requires a nonzero suffix")

    # text_model 是 Qwen language_model。
    text_model = model.qwen.model.language_model
    # all_layer_types 是所有 Qwen 层类型。
    all_layer_types = qwen_layer_types(text_model)
    # reusable_prefix_state 若与当前 batch 前缀不匹配，会被置 None。
    reusable_prefix_state = _usable_reusable_prefix_state(reusable_prefix_state, batch)
    # safe_commit_boundary 是本 batch 可提交的最远安全边界。
    safe_commit_boundary = _select_qwen_continuous_safe_commit_boundary(
        batch,
        base_prefix_token_count=(
            reusable_prefix_state.committed_state.context_token_count
            if reusable_prefix_state is not None
            else None
        ),
        base_prefix_history_count=(
            reusable_prefix_state.history_count
            if reusable_prefix_state is not None
            else None
        ),
    )
    # 如果 reusable prefix 可用，只 replay 新增 delta，不重放全部 prefix。
    if reusable_prefix_state is not None:
        # suffix_batch 从 base_prefix 后开始，包含 delta prefix + 当前训练 suffix。
        suffix_batch = _build_continuous_delta_suffix_batch(
            batch,
            base_prefix_token_count=reusable_prefix_state.committed_state.context_token_count,
            base_prefix_history_count=reusable_prefix_state.history_count,
        )
        # CUDA/SDPA 路径可能需要 padding 到算子对齐长度。
        if device.type == "cuda":
            # padding 只影响输入长度，labels padding 仍为 IGNORE_INDEX。
            suffix_batch = _pad_continuous_suffix_batch_for_sdpa_alignment(suffix_batch)
        # cache_suffix_len 是 suffix forward 的 token 长度。
        cache_suffix_len = int(suffix_batch.input_ids.shape[1])
        # 从已有 committed_state 构造 suffix cache adapter。
        suffix_cache_build = build_qwen_continuous_cache_adapter_from_committed_state(
            committed_state=reusable_prefix_state.committed_state,
            layer_types=all_layer_types,
            suffix_token_count=cache_suffix_len,
            batch_size=batch_size,
        )
        # 配置 safe boundary 捕获元数据。
        _configure_qwen_safe_boundary_capture(
            suffix_cache_build,
            safe_commit_boundary=safe_commit_boundary,
            expected_full_attention_layers=sum(1 for layer_type in all_layer_types if layer_type == "full_attention"),
        )
        # 返回复用 prefix 的 prepared batch。
        return _QwenPreparedContinuousCacheBatch(
            replay=None,
            suffix_batch=suffix_batch,
            suffix_cache_build=suffix_cache_build,
            committed_prefix_state=reusable_prefix_state.committed_state,
            prefix_token_count=prefix_len,
            delta_token_count=prefix_len - reusable_prefix_state.committed_state.context_token_count,
            prefix_reused=True,
            safe_commit_boundary=safe_commit_boundary,
        )

    # 没有 reusable prefix 时，构造 prefix replay batch。
    prefix_replay_batch = build_continuous_prefix_replay_batch(batch)
    # 构造完整 suffix batch。
    suffix_batch = build_continuous_suffix_batch(batch)
    # CUDA 路径对 suffix batch 做 SDPA 对齐 padding。
    if device.type == "cuda":
        # padding token 不参与 loss。
        suffix_batch = _pad_continuous_suffix_batch_for_sdpa_alignment(suffix_batch)
    # cache_suffix_len 是 suffix forward token 长度。
    cache_suffix_len = int(suffix_batch.input_ids.shape[1])
    # suffix_full_kv_blocks 是每个样本 suffix working KV 所需 block 数。
    suffix_full_kv_blocks = (cache_suffix_len + cache_block_size_tokens - 1) // cache_block_size_tokens
    # replay_full_kv_blocks 是 prefix replay committed KV 所需 block 数。
    replay_full_kv_blocks = (
                                    int(prefix_replay_batch.input_ids.shape[1]) + cache_block_size_tokens - 1
                            ) // cache_block_size_tokens
    # reserved_context_blocks 是未来上下文增长预留 block。
    reserved_context_blocks = 0
    # 如果 cycler 提供最大上下文，预留到该长度。
    if cache_reserved_context_tokens is not None:
        # reserved_context_tokens 至少覆盖当前 full batch 长度。
        reserved_context_tokens = max(int(cache_reserved_context_tokens), int(batch.input_ids.shape[1]))
        # 计算除 replay blocks 外还要额外预留多少 blocks。
        reserved_context_blocks = max(
            0,
            (reserved_context_tokens + cache_block_size_tokens - 1) // cache_block_size_tokens - replay_full_kv_blocks,
        )
    # detached replay 将 prefix 前向写入 committed cache，不保留训练图。
    replay = _run_qwen_detached_replay_to_cache(
        model=model,
        manager=manager,
        schedule=schedule,
        batch=prefix_replay_batch,
        cache_block_size_tokens=cache_block_size_tokens,
        state_id=state_id,
        device=device,
        dtype=dtype,
        additional_full_kv_blocks=suffix_full_kv_blocks * batch_size + reserved_context_blocks,
        profiler=profiler,
    )
    # replay 后的 context 长度必须等于 prefix_len。
    if replay.context_token_count != prefix_len:
        # 不一致说明 prefix replay batch 或 cache adapter 构造错误。
        raise RuntimeError(
            "detached replay context length does not match continuous prefix: "
            f"replay={replay.context_token_count} prefix={prefix_len}"
        )
    # 从 replay committed state 构造 suffix cache adapter。
    suffix_cache_build = build_qwen_continuous_cache_adapter_from_committed_state(
        committed_state=replay.committed_state,
        layer_types=all_layer_types,
        suffix_token_count=cache_suffix_len,
        batch_size=batch_size,
    )
    # 配置 safe boundary 捕获。
    _configure_qwen_safe_boundary_capture(
        suffix_cache_build,
        safe_commit_boundary=safe_commit_boundary,
        expected_full_attention_layers=sum(1 for layer_type in all_layer_types if layer_type == "full_attention"),
    )
    # 返回 prepared continuous cache batch。
    return _QwenPreparedContinuousCacheBatch(
        replay=replay,
        suffix_batch=suffix_batch,
        suffix_cache_build=suffix_cache_build,
        committed_prefix_state=replay.committed_state,
        prefix_token_count=prefix_len,
        delta_token_count=prefix_len,
        prefix_reused=False,
        safe_commit_boundary=safe_commit_boundary,
    )


def _usable_reusable_prefix_state(
        state: _QwenReusableContinuousPrefixState | None,
        batch: GuiTextPairBatch,
) -> _QwenReusableContinuousPrefixState | None:
    # 没有 state 或 batch 没有 continuous prefix 时不可复用。
    if state is None or not batch.continuous_prefix_lengths:
        # 返回 None 表示需要重新 replay prefix。
        return None
    # base_len 是 reusable state 已提交 token 数。
    base_len = int(state.committed_state.context_token_count)
    # prefix_len 是当前 batch 共享 prefix 长度。
    prefix_len = int(batch.continuous_prefix_lengths[0])
    # base 必须为正且不能超过当前 prefix。
    if base_len <= 0 or base_len > prefix_len:
        # 不匹配时不能复用。
        return None
    # state.input_ids token 数必须等于 base_len。
    if int(state.input_ids.numel()) != base_len:
        # token 历史与 cache 长度不一致。
        return None
    # batch_size 是当前 batch 行数。
    batch_size = int(batch.input_ids.shape[0])
    # expected 是 state input_ids 转到 batch device/dtype，用于逐行比较。
    expected = state.input_ids.to(device=batch.input_ids.device, dtype=batch.input_ids.dtype)
    # 每行 batch prefix 的前 base_len token 都必须相同。
    for row in range(batch_size):
        # non_pad_len 是该行有效 token 数。
        non_pad_len = int(batch.attention_mask[row].sum().item())
        # base_len 不能超过该行有效长度。
        if base_len > non_pad_len:
            # 当前行不包含完整 reusable prefix。
            return None
        # token 内容必须完全一致。
        if not torch.equal(batch.input_ids[row, :base_len], expected):
            # prefix token 不同则不能复用。
            return None
    # prefix_history_lengths 是每行 prefix 已包含历史视觉 slot 数。
    prefix_history_lengths = _continuous_prefix_history_lengths(batch)
    # state.history_count 必须落在当前 batch prefix history 范围内。
    if state.history_count < 0 or state.history_count > int(prefix_history_lengths[0]):
        # 历史 slot 不匹配。
        return None
    # 每行 prefix history 都必须至少包含 state.history_count。
    for length in prefix_history_lengths:
        # 任一行不足则不能复用。
        if int(length) < state.history_count:
            # 返回 None。
            return None
    # 如果 state 保存了 frame_indices，要与 batch 对齐。
    if state.frame_indices is not None:
        # batch 必须也有 frame_indices。
        if batch.frame_indices is None:
            # 缺失则不能验证。
            return None
        # loaded_history_starts 表示 batch.history_clips 的全局起点。
        loaded_history_starts = _loaded_history_start_lengths(batch)
        # expected_frames 转到 batch device/dtype。
        expected_frames = state.frame_indices.to(device=batch.frame_indices.device, dtype=batch.frame_indices.dtype)
        # 逐行验证 frame history。
        for row in range(batch_size):
            # 如果 batch 是从非 0 历史起点加载，只能验证起点是否不早于 state。
            if int(loaded_history_starts[row]) > 0:
                # 加载起点小于 state.history_count 说明缺少已提交历史片段。
                if int(loaded_history_starts[row]) < state.history_count:
                    # 不可复用。
                    return None
                # 起点在 state 之后时不做逐帧比较。
                continue
            # 从 0 加载时要求前 history_count 帧序号完全一致。
            if not torch.equal(batch.frame_indices[row, : state.history_count], expected_frames):
                # 不一致不可复用。
                return None
    # 如果 state 保存了 dt_buckets，也要与 batch 对齐。
    if state.dt_buckets is not None:
        # batch 必须也有 dt_buckets。
        if batch.dt_buckets is None:
            # 缺失则不能验证。
            return None
        # loaded_history_starts 表示 batch.history_clips 的全局起点。
        loaded_history_starts = _loaded_history_start_lengths(batch)
        # expected_dt 转到 batch device/dtype。
        expected_dt = state.dt_buckets.to(device=batch.dt_buckets.device, dtype=batch.dt_buckets.dtype)
        # 逐行验证 dt history。
        for row in range(batch_size):
            # 非 0 加载起点只检查起点覆盖关系。
            if int(loaded_history_starts[row]) > 0:
                # 加载起点小于 state.history_count 说明缺少已提交历史。
                if int(loaded_history_starts[row]) < state.history_count:
                    # 不可复用。
                    return None
                # 跳过逐 bucket 比较。
                continue
            # 从 0 加载时要求前 history_count bucket 一致。
            if not torch.equal(batch.dt_buckets[row, : state.history_count], expected_dt):
                # 不一致不可复用。
                return None
    # 所有检查通过，返回原 state。
    return state


def _make_reusable_prefix_state(
        batch: GuiTextPairBatch,
        committed_state: QwenCommittedCacheState,
) -> _QwenReusableContinuousPrefixState:
    # prefix_len 是 committed_state 对应 token 数。
    prefix_len = int(committed_state.context_token_count)
    # prefix_len 必须为正。
    if prefix_len <= 0:
        # 空 prefix 不作为 reusable state。
        raise ValueError("committed prefix state requires a positive context length")
    # committed prefix 必须等于 batch continuous prefix。
    if not batch.continuous_prefix_lengths or int(batch.continuous_prefix_lengths[0]) != prefix_len:
        # 不一致说明 replay state 不是当前 batch prefix。
        raise ValueError("committed prefix state must match the batch continuous prefix length")
    # history_count 是 prefix 对应历史视觉 slot 数。
    history_count = int(_continuous_prefix_history_lengths(batch)[0])
    # frame_indices 默认不保存。
    frame_indices = None
    # dt_buckets 默认不保存。
    dt_buckets = None
    # loaded_history_start 是第 0 行历史加载起点。
    loaded_history_start = _loaded_history_start_lengths(batch)[0]
    # 只有从 0 起点加载时才保存完整 prefix frame_indices。
    if batch.frame_indices is not None and history_count > 0 and loaded_history_start == 0:
        # 保存 CPU clone，形状 [history_count]。
        frame_indices = batch.frame_indices[0, :history_count].detach().cpu().clone().contiguous()
    # 只有从 0 起点加载时才保存完整 prefix dt_buckets。
    if batch.dt_buckets is not None and history_count > 0 and loaded_history_start == 0:
        # 保存 CPU clone，形状 [history_count]。
        dt_buckets = batch.dt_buckets[0, :history_count].detach().cpu().clone().contiguous()
    # 构造 reusable prefix state。
    return _QwenReusableContinuousPrefixState(
        committed_state=committed_state,
        input_ids=batch.input_ids[0, :prefix_len].detach().cpu().clone().contiguous(),
        history_count=history_count,
        frame_indices=frame_indices,
        dt_buckets=dt_buckets,
    )


def _make_reusable_prefix_state_at_boundary(
        batch: GuiTextPairBatch,
        committed_state: QwenCommittedCacheState,
        *,
        history_count: int,
        sample_index: int = 0,
) -> _QwenReusableContinuousPrefixState:
    # prefix_len 是 boundary committed state 的 token 数。
    prefix_len = int(committed_state.context_token_count)
    # prefix_len 必须为正。
    if prefix_len <= 0:
        # 空边界不保存。
        raise ValueError("committed prefix state requires a positive context length")
    # row 是用于 safe boundary 的样本行。
    row = int(sample_index)
    # row 必须落在 batch 范围内。
    if row < 0 or row >= int(batch.input_ids.shape[0]):
        # 越界无法切 token/history。
        raise ValueError("committed boundary sample index is outside the batch")
    # non_pad_len 是该行有效 token 数。
    non_pad_len = int(batch.attention_mask[row].sum().item())
    # boundary token 长度不能超过有效 token。
    if prefix_len > non_pad_len:
        # 否则会保存 padding token。
        raise ValueError("committed boundary exceeds batch non-padding length")
    # history_count 不能为负。
    if history_count < 0:
        # 负历史 slot 无意义。
        raise ValueError("history_count cannot be negative")
    # frame_indices 默认不保存。
    frame_indices = None
    # dt_buckets 默认不保存。
    dt_buckets = None
    # loaded_history_start 是该行历史加载起点。
    loaded_history_start = _loaded_history_start_lengths(batch)[row]
    # 从 0 起点加载时保存 frame_indices。
    if batch.frame_indices is not None and history_count > 0 and loaded_history_start == 0:
        # 保存 CPU clone，形状 [history_count]。
        frame_indices = batch.frame_indices[row, :history_count].detach().cpu().clone().contiguous()
    # 从 0 起点加载时保存 dt_buckets。
    if batch.dt_buckets is not None and history_count > 0 and loaded_history_start == 0:
        # 保存 CPU clone，形状 [history_count]。
        dt_buckets = batch.dt_buckets[row, :history_count].detach().cpu().clone().contiguous()
    # 构造 safe boundary reusable state。
    return _QwenReusableContinuousPrefixState(
        committed_state=committed_state,
        input_ids=batch.input_ids[row, :prefix_len].detach().cpu().clone().contiguous(),
        history_count=history_count,
        frame_indices=frame_indices,
        dt_buckets=dt_buckets,
    )


def _configure_qwen_safe_boundary_capture(
        build_result: QwenContinuousCacheAdapterBuildResult,
        *,
        safe_commit_boundary: _QwenContinuousSafeCommitBoundary | None,
        expected_full_attention_layers: int,
) -> None:
    # adapter 是 suffix forward 使用的 cache adapter。
    adapter = build_result.adapter
    # 清理旧的 boundary capture 属性。
    for name in (
            "_training_safe_commit_boundary",
            "_training_boundary_delta_tokens",
            "_training_boundary_sample_index",
            "_training_boundary_expected_full_attention_layers",
            "_training_boundary_captured_full_attention_layers",
            "_training_boundary_linear_cache_store",
    ):
        # 只有存在才删除。
        if hasattr(adapter, name):
            # 避免上一次 step 的边界信息残留。
            delattr(adapter, name)
    # 没有 safe boundary 时不配置捕获。
    if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
        # suffix 没有可提交 token。
        return
    # 保存 safe boundary 元数据。
    setattr(adapter, "_training_safe_commit_boundary", safe_commit_boundary)
    # 保存需要捕获的 delta token 数。
    setattr(adapter, "_training_boundary_delta_tokens", int(safe_commit_boundary.suffix_token_count))
    # 保存需要捕获的样本行。
    setattr(adapter, "_training_boundary_sample_index", int(safe_commit_boundary.sample_index))
    # 记录预期 full attention 层数量。
    setattr(adapter, "_training_boundary_expected_full_attention_layers", int(expected_full_attention_layers))
    # 初始化已捕获 full attention 层集合。
    setattr(adapter, "_training_boundary_captured_full_attention_layers", set())


def _continuous_prefix_history_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # 优先使用显式 prefix history 长度。
    if batch.continuous_prefix_history_lengths:
        # 长度必须每行一个。
        if len(batch.continuous_prefix_history_lengths) != batch_size:
            # 不一致会导致历史坐标错位。
            raise ValueError("continuous_prefix_history_lengths must have one entry per sample")
        # 返回 int tuple。
        return tuple(int(length) for length in batch.continuous_prefix_history_lengths)
    # 没有显式长度但有 history_clips 时，默认所有 history 都属于 prefix。
    if batch.history_clips is not None:
        # 返回每行相同的 history slot 数。
        return tuple(int(batch.history_clips.shape[1]) for _index in range(batch_size))
    # 无 history 时返回全 0。
    return tuple(0 for _index in range(batch_size))


def _loaded_history_start_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # 优先使用显式加载起点。
    if batch.loaded_history_start_lengths:
        # 长度必须每行一个。
        if len(batch.loaded_history_start_lengths) != batch_size:
            # 不一致会导致全局/局部 history 坐标错位。
            raise ValueError("loaded_history_start_lengths must have one entry per sample")
        # 返回 int tuple。
        return tuple(int(length) for length in batch.loaded_history_start_lengths)
    # 默认从全局 history 0 开始加载。
    return tuple(0 for _index in range(batch_size))


def _build_continuous_delta_suffix_batch(
        batch: GuiTextPairBatch,
        *,
        base_prefix_token_count: int,
        base_prefix_history_count: int,
) -> GuiTextPairBatch:
    # base_prefix_token_count 是已在 reusable cache 中的 token 数。
    if base_prefix_token_count < 0:
        # 负 base 长度无效。
        raise ValueError("base_prefix_token_count cannot be negative")
    # base_prefix_history_count 是已在 reusable cache 中的历史视觉 slot 数。
    if base_prefix_history_count < 0:
        # 负 history 长度无效。
        raise ValueError("base_prefix_history_count cannot be negative")
    # 必须有 continuous prefix/suffix 长度。
    if not batch.continuous_prefix_lengths or not batch.continuous_suffix_lengths:
        # 否则无法切 delta+suffix。
        raise ValueError("continuous delta/suffix batch requires continuous length metadata")
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # loaded_history_starts 是每行 history_clips 的全局起点。
    loaded_history_starts = _loaded_history_start_lengths(batch)
    # prefix_history_lengths 是每行 prefix 对应的历史视觉 slot 数。
    prefix_history_lengths = _continuous_prefix_history_lengths(batch)
    # suffix_history_lengths 是每行 suffix 新增历史视觉 slot 数。
    suffix_history_lengths = (
        tuple(int(length) for length in batch.continuous_suffix_history_lengths)
        if batch.continuous_suffix_history_lengths
        else tuple(0 for _index in range(batch_size))
    )
    # suffix_history_lengths 必须每行一个。
    if len(suffix_history_lengths) != batch_size:
        # 长度不一致会导致 history 切片错位。
        raise ValueError("continuous_suffix_history_lengths must have one entry per sample")
    # delta_inputs 收集从 base 后开始的 input_ids，未堆叠前每行 [Ti]。
    delta_inputs: list[torch.Tensor] = []
    # delta_labels 收集对应 labels，每行 [Ti]。
    delta_labels: list[torch.Tensor] = []
    # delta_attention 收集 attention_mask，每行 [Ti]。
    delta_attention: list[torch.Tensor] = []
    # delta_mm 收集 mm_token_type_ids，每行 [Ti]。
    delta_mm: list[torch.Tensor] = []
    # context_lengths 记录 delta batch 内上下文长度。
    context_lengths: list[int] = []
    # target_lengths 记录 delta batch 内 target 长度。
    target_lengths: list[int] = []
    # prefix_lengths 是每行完整 prefix 长度。
    prefix_lengths = tuple(int(length) for length in batch.continuous_prefix_lengths)
    # suffix_lengths 是每行 suffix 长度。
    suffix_lengths = tuple(int(length) for length in batch.continuous_suffix_lengths)
    # base prefix 不能长于任一行 prefix。
    if any(length < base_prefix_token_count for length in prefix_lengths):
        # 否则说明 reusable cache 不匹配当前 batch。
        raise ValueError("base prefix cannot be longer than the batch continuous prefix")
    # max_len 是 delta+suffix batch padding 后长度。
    max_len = max(
        int(batch.attention_mask[row].sum().item()) - base_prefix_token_count
        for row in range(batch_size)
    )
    # delta+suffix 必须非空。
    if max_len <= 0:
        # 没有新增 token 无法训练。
        raise ValueError("delta/suffix training batch cannot be empty")
    # 逐行切出 base_prefix 之后的 token。
    for row in range(batch_size):
        # non_pad_len 是完整 batch 行有效 token 数。
        non_pad_len = int(batch.attention_mask[row].sum().item())
        # prefix_len 是该行 prefix 长度。
        prefix_len = prefix_lengths[row]
        # suffix_len 是该行 suffix 长度。
        suffix_len = suffix_lengths[row]
        # prefix + suffix 必须等于有效 token。
        if prefix_len + suffix_len != non_pad_len:
            # 不一致说明 continuous metadata 损坏。
            raise ValueError(
                "continuous prefix/suffix lengths do not match non-padding length: "
                f"prefix={prefix_len} suffix={suffix_len} non_pad={non_pad_len}"
            )
        # start 从 reusable base 之后开始。
        start = base_prefix_token_count
        # end 到该行有效 token 结束。
        end = non_pad_len
        # pad_count 右侧 padding 到 max_len。
        pad_count = max_len - (end - start)
        # input_ids 切为 [end-start] 并 padding 到 [max_len]。
        delta_inputs.append(
            _right_pad_1d(batch.input_ids[row, start:end], pad_count, int(SequencePackingConfig().pad_token_id)))
        # labels 同步切片，padding 使用 IGNORE_INDEX。
        delta_labels.append(_right_pad_1d(batch.labels[row, start:end], pad_count, IGNORE_INDEX))
        # attention_mask 同步切片，padding 使用 0。
        delta_attention.append(_right_pad_1d(batch.attention_mask[row, start:end], pad_count, 0))
        # 多模态 token 类型同步切片。
        if batch.mm_token_type_ids is not None:
            # mm_token_type_ids padding 使用 0。
            delta_mm.append(_right_pad_1d(batch.mm_token_type_ids[row, start:end], pad_count, 0))
        # context_length 减去已在 reusable base 中的 token。
        context_lengths.append(int(batch.context_lengths[row]) - base_prefix_token_count)
        # target_length 保持原 target 长度。
        target_lengths.append(int(batch.target_lengths[row]))
    # 切出 base history 后的 delta+suffix history。
    history = _slice_delta_suffix_history(
        batch,
        start_history_count=base_prefix_history_count,
        prefix_history_lengths=prefix_history_lengths,
        suffix_history_lengths=suffix_history_lengths,
    )
    # mm_token_type_ids 堆叠为 [B, max_len]。
    mm_token_type_ids = torch.stack(delta_mm, dim=0).contiguous() if delta_mm else None
    # 返回 delta+suffix batch，input_ids/labels/attention_mask 形状 [B, max_len]。
    return GuiTextPairBatch(
        input_ids=torch.stack(delta_inputs, dim=0).contiguous(),
        labels=torch.stack(delta_labels, dim=0).contiguous(),
        attention_mask=torch.stack(delta_attention, dim=0).contiguous(),
        context_lengths=tuple(context_lengths),
        target_lengths=tuple(target_lengths),
        target_chunk_starts=batch.target_chunk_starts,
        history_clips=history[0],
        frame_indices=history[1],
        dt_buckets=history[2],
        pixel_values=batch.pixel_values,
        pixel_values_videos=batch.pixel_values_videos,
        image_grid_thw=batch.image_grid_thw,
        video_grid_thw=batch.video_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        continuous_prefix_lengths=tuple(0 for _index in range(batch_size)),
        continuous_suffix_lengths=tuple(
            int(batch.attention_mask[row].sum().item()) - base_prefix_token_count for row in range(batch_size)),
        current_context_suffix_lengths=tuple(context_lengths),
        continuous_prefix_history_lengths=tuple(0 for _index in range(batch_size)),
        continuous_suffix_history_lengths=tuple(
            max(0, int(prefix_history_lengths[row]) - base_prefix_history_count) + int(suffix_history_lengths[row])
            for row in range(batch_size)
        ),
        continuous_safe_commit_lengths=tuple(
            max(0, int(length) - base_prefix_token_count)
            for length in batch.continuous_safe_commit_lengths
        ) if batch.continuous_safe_commit_lengths else (),
        continuous_safe_commit_history_lengths=tuple(
            max(0, int(length) - base_prefix_history_count)
            for length in batch.continuous_safe_commit_history_lengths
        ) if batch.continuous_safe_commit_history_lengths else (),
    )


def _right_pad_1d(values: torch.Tensor, pad_count: int, pad_value: int) -> torch.Tensor:
    # 不需要 padding 时只保证连续。
    if pad_count <= 0:
        # values 形状 [T]。
        return values.contiguous()
    # 拼接右侧 padding，输出形状 [T + pad_count]。
    return torch.cat(
        (
            values,
            torch.full((pad_count,), int(pad_value), dtype=values.dtype, device=values.device),
        ),
        dim=0,
    ).contiguous()


def _slice_delta_suffix_history(
        batch: GuiTextPairBatch,
        *,
        start_history_count: int,
        prefix_history_lengths: tuple[int, ...],
        suffix_history_lengths: tuple[int, ...],
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
    # lengths 是每行需要切出的 delta+suffix history slot 数。
    lengths = tuple(
        max(0, int(prefix_history_lengths[row]) - start_history_count) + int(suffix_history_lengths[row])
        for row in range(int(batch.input_ids.shape[0]))
    )
    # 没有 history_clips 时，只允许切 0 长度。
    if batch.history_clips is None:
        # 任何正长度都说明 metadata 与张量不一致。
        if any(length > 0 for length in lengths):
            # 缺少实际 history tensor。
            raise ValueError("history length metadata requires history_clips")
        # 返回空 history。
        return None, None, None
    # max_len 是输出 history padding 后 slot 数。
    max_len = max(lengths, default=0)
    # 没有可切历史时返回空。
    if max_len <= 0:
        # 调用方跳过 visual memory。
        return None, None, None
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # clips 输出形状 [B, max_len, *history_shape]。
    clips = torch.zeros(
        (batch_size, max_len, *tuple(batch.history_clips.shape[2:])),
        dtype=batch.history_clips.dtype,
        device=batch.history_clips.device,
    )
    # frame_indices 可选输出。
    frame_indices = None
    # dt_buckets 可选输出。
    dt_buckets = None
    # 如果输入有 frame_indices，则分配 [B, max_len]。
    if batch.frame_indices is not None:
        # padding 默认为 0。
        frame_indices = torch.zeros((batch_size, max_len), dtype=batch.frame_indices.dtype,
                                    device=batch.frame_indices.device)
    # 如果输入有 dt_buckets，则分配 [B, max_len]。
    if batch.dt_buckets is not None:
        # padding 默认为 0。
        dt_buckets = torch.zeros((batch_size, max_len), dtype=batch.dt_buckets.dtype, device=batch.dt_buckets.device)
    # 逐行切片 history。
    for row, length in enumerate(lengths):
        # 空 history 行跳过。
        if length <= 0:
            # 保持 padding。
            continue
        # start 是全局 history 起点。
        start = int(start_history_count)
        # loaded_start 是该行 history_clips 的全局起点。
        loaded_start = int(_loaded_history_start_lengths(batch)[row])
        # start 不能早于 loaded_start。
        if start < loaded_start:
            # 否则当前 batch 没加载足够早的 history。
            raise ValueError(
                "delta/suffix history slice starts before loaded memory slots: "
                f"start={start} loaded_start={loaded_start}"
            )
        # relative_start 是局部 history_clips 起点。
        relative_start = start - loaded_start
        # end 是局部切片终点。
        end = relative_start + int(length)
        # end 不能超过已加载 history slot。
        if end > int(batch.history_clips.shape[1]):
            # 否则请求超出当前加载范围。
            raise ValueError(
                "delta/suffix history slice exceeds available memory slots: "
                f"start={start} loaded_start={loaded_start} length={length} slots={int(batch.history_clips.shape[1])}"
            )
        # 拷贝 history_clips 切片。
        clips[row, :length].copy_(batch.history_clips[row, relative_start:end])
        # 同步拷贝 frame_indices。
        if frame_indices is not None and batch.frame_indices is not None:
            # frame_indices 切片形状 [length]。
            frame_indices[row, :length].copy_(batch.frame_indices[row, relative_start:end])
        # 同步拷贝 dt_buckets。
        if dt_buckets is not None and batch.dt_buckets is not None:
            # dt_buckets 切片形状 [length]。
            dt_buckets[row, :length].copy_(batch.dt_buckets[row, relative_start:end])
    # 返回 history 三元组。
    return clips.contiguous(), frame_indices, dt_buckets


def _qwen_working_block_count(
        block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
) -> int:
    # 空 block table 表示当前 step 没有 full KV working blocks。
    if not block_table:
        # 直接返回 0。
        return 0
    # first 用于判断 block_table 是单样本一维表，还是 batch 多样本二维表。
    first = block_table[0]
    # 多样本路径形状为 [B, blocks_per_sample]，需要统计所有样本的 block 总数。
    if isinstance(first, tuple):
        # 逐行累加，避免 batch=2 时误报成 2。
        return sum(len(table) for table in block_table)  # type: ignore[arg-type]
    # 单样本路径直接返回一维 table 长度。
    return len(block_table)  # type: ignore[arg-type]


def _normalize_qwen_working_block_tables(
        block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    # 空 block table 规范化为单行空表。
    if not block_table:
        # 返回 [()] 形式。
        return ((),)
    # first 用于判断是一维还是二维 block table。
    first = block_table[0]
    # 已经是二维表时逐行 int 化。
    if isinstance(first, tuple):
        # 返回 tuple[tuple[int]]。
        return tuple(tuple(int(block) for block in table) for table in block_table)  # type: ignore[arg-type]
    # 一维表规范化为单行二维表。
    return (tuple(int(block) for block in block_table),)  # type: ignore[arg-type]


def _release_qwen_suffix_working_blocks(
        build_result: QwenContinuousCacheAdapterBuildResult,
        *,
        keep_blocks: Iterable[int] = (),
) -> None:
    # block_table 是 suffix working KV block 表。
    block_table = build_result.full_kv_working_block_table
    # 没有 working blocks 时无需释放。
    if not block_table:
        # 直接返回。
        return
    # keep 是 safe commit 后仍需保留的 block 集合。
    keep = {int(block) for block in keep_blocks}
    # tables 规范化为每个样本一张 block table。
    tables = _normalize_qwen_working_block_tables(block_table)
    # 逐表释放不在 keep 中的 blocks。
    for table in tables:
        # releasable 是该样本可释放 blocks。
        releasable = tuple(block for block in table if block not in keep)
        # 有可释放 block 时归还 pool。
        if releasable:
            # release 后这些 blocks 可被后续 suffix 使用。
            build_result.full_kv_pool.release(releasable)


def _commit_qwen_safe_boundary_working_state(
        prepared: _QwenPreparedContinuousCacheBatch,
        *,
        state_id: str,
) -> tuple[QwenCommittedCacheState, tuple[int, ...]] | None:
    # safe_commit_boundary 是训练前选择的安全提交边界。
    safe_commit_boundary = getattr(prepared, "safe_commit_boundary", None)
    # 没有安全边界或边界为空时不提交。
    if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
        # 返回 None 表示没有 commit。
        return None
    # build_result 是 suffix cache build。
    build_result = prepared.suffix_cache_build
    # adapter 是 suffix forward 使用的 cache adapter。
    adapter = build_result.adapter
    # expected_full_layers 是需要捕获 boundary KV 的 full attention 层数。
    expected_full_layers = int(getattr(adapter, "_training_boundary_expected_full_attention_layers", 0) or 0)
    # captured_full_layers 是实际捕获到的 full attention 层集合。
    captured_full_layers = getattr(adapter, "_training_boundary_captured_full_attention_layers", None)
    # 如果存在 full attention 层，必须全部捕获。
    if expected_full_layers > 0:
        # 集合必须初始化。
        if captured_full_layers is None:
            # 未初始化说明配置错误。
            raise RuntimeError("safe commit boundary capture did not initialize full-attention tracking")
        # 捕获数量必须匹配。
        if len(captured_full_layers) != expected_full_layers:
            # 否则 committed full KV 不完整。
            raise RuntimeError(
                "safe commit boundary did not capture every full-attention layer: "
                f"captured={len(captured_full_layers)} expected={expected_full_layers}"
            )
    # linear attention boundary store 必须存在。
    boundary_linear_cache_store = getattr(adapter, "_training_boundary_linear_cache_store", None)
    # 没有 linear state 不能提交。
    if boundary_linear_cache_store is None:
        # linear attention recurrent state 会缺失。
        raise RuntimeError("safe commit boundary did not capture linear-attention state")
    # block_size 是 full KV block token 容量。
    block_size = int(build_result.full_kv_pool.spec.block_size_tokens)
    # committed_working_block_count 是 safe boundary 覆盖的 working block 数。
    committed_working_block_count = (int(safe_commit_boundary.suffix_token_count) + block_size - 1) // block_size
    # sample_index 是要提交的样本行。
    sample_index = int(safe_commit_boundary.sample_index)
    # 将指定样本 working state 提交为新的 committed state。
    committed_state = commit_qwen_cache_adapter_sample_working_state(
        build_result=build_result,
        state_id=state_id,
        sample_index=sample_index,
        context_token_count=int(safe_commit_boundary.total_token_count),
        boundary_linear_cache_store=boundary_linear_cache_store,
        committed_working_block_count=committed_working_block_count,
    )
    # base_blocks 是提交前已存在的 committed blocks。
    base_blocks = {int(block) for block in build_result.base_full_kv_block_table}
    # keep_blocks 只能来自新 committed state 实际新增引用的 working blocks；packing 可能让数量少于 committed_working_block_count。
    keep_blocks = tuple(block for block in committed_state.full_kv_block_table if int(block) not in base_blocks)
    # 返回新 committed state 和需要保留的 block。
    return committed_state, keep_blocks


def _pad_continuous_suffix_batch_for_sdpa_alignment(
        batch: GuiTextPairBatch,
        *,
        alignment: int = 128,
        pad_token_id: int = SequencePackingConfig().pad_token_id,
) -> GuiTextPairBatch:
    # alignment 是 SDPA/Flash 路径希望对齐的 token 粒度。
    if alignment <= 0:
        # 非正数无法计算尾部补齐长度。
        raise ValueError("alignment must be positive")
    # seq_len 是当前 suffix batch 的序列长度 T。
    seq_len = int(batch.input_ids.shape[1])
    # pad_count 是把 T 补到 alignment 整数倍所需的额外 token 数。
    pad_count = (-seq_len) % alignment
    # 已对齐时直接复用原 batch，避免多余拷贝。
    if pad_count == 0:
        return batch
    # batch_size 是连续 batch 中样本数 B。
    batch_size = int(batch.input_ids.shape[0])
    # input_pad 形状为 [B, pad_count]，填入 tokenizer pad id。
    input_pad = torch.full((batch_size, pad_count), int(pad_token_id), dtype=batch.input_ids.dtype,
                           device=batch.input_ids.device)
    # label_pad 形状为 [B, pad_count]，全部屏蔽 loss。
    label_pad = torch.full((batch_size, pad_count), IGNORE_INDEX, dtype=batch.labels.dtype, device=batch.labels.device)
    # attention_pad 形状为 [B, pad_count]，补齐位置不可见。
    attention_pad = torch.zeros((batch_size, pad_count), dtype=batch.attention_mask.dtype,
                                device=batch.attention_mask.device)
    # mm_token_type_ids 需要跟 token 序列同步补齐。
    mm_token_type_ids = batch.mm_token_type_ids
    # 只有 native Qwen 多模态输入存在时才补类型 id。
    if mm_token_type_ids is not None:
        # mm_pad 形状为 [B, pad_count]，补齐 token 不属于视觉 token。
        mm_pad = torch.zeros((batch_size, pad_count), dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device)
        # 拼接后 mm_token_type_ids 形状从 [B, T] 变为 [B, T + pad_count]。
        mm_token_type_ids = torch.cat((mm_token_type_ids, mm_pad), dim=1).contiguous()
    # padded_suffix_len 是对齐后的 suffix 长度。
    padded_suffix_len = seq_len + pad_count
    # 返回新的 batch，所有序列张量统一补到 [B, padded_suffix_len]。
    return GuiTextPairBatch(
        # input_ids 形状从 [B, T] 变为 [B, padded_suffix_len]。
        input_ids=torch.cat((batch.input_ids, input_pad), dim=1).contiguous(),
        # labels 形状从 [B, T] 变为 [B, padded_suffix_len]，补齐段不训练。
        labels=torch.cat((batch.labels, label_pad), dim=1).contiguous(),
        # attention_mask 形状从 [B, T] 变为 [B, padded_suffix_len]。
        attention_mask=torch.cat((batch.attention_mask, attention_pad), dim=1).contiguous(),
        # 上下文长度沿用原始 batch，补齐不算有效上下文。
        context_lengths=batch.context_lengths,
        # 目标长度沿用原始 batch，补齐不算监督目标。
        target_lengths=batch.target_lengths,
        # target_chunk_starts 保持原语义。
        target_chunk_starts=batch.target_chunk_starts,
        # 历史视觉压缩张量不因 suffix padding 改变。
        history_clips=batch.history_clips,
        # 历史帧索引不因 suffix padding 改变。
        frame_indices=batch.frame_indices,
        # 历史帧时间 bucket 不因 suffix padding 改变。
        dt_buckets=batch.dt_buckets,
        # 当前图像像素输入不因 suffix padding 改变。
        pixel_values=batch.pixel_values,
        # 当前视频像素输入不因 suffix padding 改变。
        pixel_values_videos=batch.pixel_values_videos,
        # Qwen 图像网格元数据不因 suffix padding 改变。
        image_grid_thw=batch.image_grid_thw,
        # Qwen 视频网格元数据不因 suffix padding 改变。
        video_grid_thw=batch.video_grid_thw,
        # 多模态 token 类型 id 已按需要补齐。
        mm_token_type_ids=mm_token_type_ids,
        # committed prefix 长度沿用原始 batch。
        continuous_prefix_lengths=batch.continuous_prefix_lengths,
        # suffix 长度需要更新为补齐后的长度。
        continuous_suffix_lengths=tuple(padded_suffix_len for _index in range(batch_size)),
        # 当前上下文 suffix 长度保持原始有效长度。
        current_context_suffix_lengths=batch.current_context_suffix_lengths,
        # prefix 历史条目计数保持不变。
        continuous_prefix_history_lengths=batch.continuous_prefix_history_lengths,
        # suffix 历史条目计数保持不变。
        continuous_suffix_history_lengths=batch.continuous_suffix_history_lengths,
        # safe commit token 长度保持原始有效边界。
        continuous_safe_commit_lengths=batch.continuous_safe_commit_lengths,
        # safe commit 历史条目长度保持原始有效边界。
        continuous_safe_commit_history_lengths=batch.continuous_safe_commit_history_lengths,
    )


def _run_qwen_detached_replay_to_cache(
        *,
        model: GuiVLAModel,
        manager: MultiLayerWindowResidentManager,
        schedule: TrainingScheduleConfig,
        batch: GuiTextPairBatch,
        cache_block_size_tokens: int,
        state_id: str,
        device: torch.device,
        dtype: torch.dtype,
        additional_full_kv_blocks: int = 0,
        profiler: _TrainStepProfiler | None = None,
) -> _QwenDetachedReplayCacheResult:
    # cache_block_size_tokens 必须能表示 full attention KV block 容量。
    if cache_block_size_tokens <= 0:
        raise ValueError("cache_block_size_tokens must be positive")
    # detached replay 用于单条历史前缀，不承担 micro-batch 训练。
    if int(batch.input_ids.shape[0]) != 1:
        raise RuntimeError("detached replay currently supports batch size 1")
    # text_model 是 Qwen 语言模型主体。
    text_model = model.qwen.model.language_model
    # input_ids 形状为 [1, T]，搬到训练设备。
    input_ids = batch.input_ids.to(device=device)
    # attention_mask 形状为 [1, T]，搬到训练设备。
    attention_mask = batch.attention_mask.to(device=device)
    # batch_size 固定为 1，但保留变量便于下游统一。
    batch_size = int(input_ids.shape[0])
    # seq_len 是需要 replay 到 cache 的 token 数 T。
    seq_len = int(input_ids.shape[1])
    # hidden_states 形状为 [1, T, hidden]，position_ids 是 Qwen/MRoPE 位置。
    hidden_states, position_ids = _prepare_qwen_training_inputs(
        model,
        batch,
        input_ids=input_ids,
        attention_mask=attention_mask,
        device=device,
    )
    # 拆分文本位置和 RoPE 三维位置，供 Qwen decoder layer 使用。
    text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
        position_ids=position_ids,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
    )
    # position_embeddings 是 rotary_emb 返回的 cos/sin 位置嵌入。
    position_embeddings = qwen_rotary_position_embeddings(text_model, hidden_states, rope_position_ids)
    # all_layer_types 标记每层 full attention 或 linear attention 类型。
    all_layer_types = qwen_layer_types(text_model)
    # chunks 描述完整 Qwen 主干按 resident chunk 切分后的前向顺序。
    chunks = _layer_span_chunks(
        start=0,
        end_exclusive=schedule.num_layers,
        chunk_size=RESIDENT_COMPUTE_CHUNK_LAYERS,
        layer_types=all_layer_types,
    )
    # cache_build 为 replay suffix 建立可写 working KV/linear state。
    cache_build = build_qwen_continuous_cache_adapter(
        text_config=text_model.config,
        suffix_token_count=seq_len,
        kv_block_size_tokens=cache_block_size_tokens,
        batch_size=batch_size,
        device=device,
        layer_types=all_layer_types,
        base_full_kv_token_count=0,
        full_kv_dtype=dtype,
        linear_conv_dtype=dtype,
        linear_recurrent_dtype=torch.float32,
        additional_full_kv_blocks=additional_full_kv_blocks,
    )
    # replay 不训练，只把当前 batch 的输出状态写入 continuous cache adapter。
    with torch.no_grad():
        # hidden_states 依次穿过所有 Qwen 层，cache adapter 记录每层 state。
        _run_qwen_no_grad_chunks(
            manager=manager,
            text_model=text_model,
            hidden_states=hidden_states,
            chunks=chunks,
            attention_mask=attention_mask,
            text_position_ids=text_position_ids,
            position_embeddings=position_embeddings,
            cache_params=cache_build.adapter,
            restore_cache_after_forward=False,
            profiler=profiler,
            profile_scope="cache_replay",
        )
    # 将 working state 提交成可复用 prefix state。
    committed_state = commit_qwen_cache_adapter_working_state(
        build_result=cache_build,
        state_id=state_id,
        context_token_count=seq_len,
    )
    # 返回 cache 构建结果和 committed prefix 元数据。
    return _QwenDetachedReplayCacheResult(
        cache_build=cache_build,
        committed_state=committed_state,
        context_token_count=seq_len,
        batch_size=batch_size,
    )


class CpuResidentNonBackboneOptimizer:
    """为常驻训练模块提供 CPU AdamW 更新路径。"""

    def __init__(
            self,
            module: torch.nn.Module,
            *,
            learning_rate: float,
            parameter_store: CpuMasterParameterStore,
    ) -> None:
        # module 是常驻 GPU 的 LoRA/非主干训练模块集合。
        self.module = module

        # module_parameter_names 是 ModuleDict 内部参数名，可能与完整 GuiVLAModel 参数名不同。
        self.module_parameter_names = tuple(
            name for name, parameter in module.named_parameters()
            if parameter.requires_grad
        )

        # 没有可训练参数时，该 optimizer 没有实际意义。
        if not self.module_parameter_names:
            raise ValueError("CpuResidentNonBackboneOptimizer requires trainable parameters")

        # store_name_by_module_name 把 ModuleDict 内部名映射到 CPU master store 使用的完整模型参数名。
        self.store_name_by_module_name = {
            name: _resident_module_parameter_store_name(name)
            for name in self.module_parameter_names
        }

        # module_name_by_store_name 反向映射，后续从 CPU store 名找到当前 GPU resident Parameter。
        self.module_name_by_store_name = {
            store_name: module_name
            for module_name, store_name in self.store_name_by_module_name.items()
        }

        if len(self.module_name_by_store_name) != len(self.store_name_by_module_name):
            raise RuntimeError("Resident parameter name mapping is not one-to-one")

        # names 是 CPU master store 的参数名；CPU AdamW、gradient buffer 和 reload 都按该命名空间运行。
        self.names = tuple(self.store_name_by_module_name[name]
                           for name in self.module_parameter_names)

        # 生产路径要求加载阶段的 store 已经包含 resident 非主干和 LoRA 全部训练参数。
        missing = [name for name in self.names if name not in parameter_store.names]
        if missing:
            raise KeyError(f"Resident CPU master store missing parameters: {missing}")

        # 校验 CPU master store 形状与当前 resident GPU 参数一致。
        self._validate_parameter_store_shapes(parameter_store)

        # subset 共享外部 store 的 bucket view，不复制第二份 CPU master 参数。
        self.parameter_store = parameter_store.subset(self.names)

        # cpu_optimizer 维护每个参数的 AdamW m/v 状态。
        self.cpu_optimizer = CpuAdamWStateStore(
            self.parameter_store,
            self.names,
            CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
        )

        # gradient_buffers 是 CPU 侧 bf16 梯度接收区，按参数名复用，避免 D2H 时把 bf16 梯度扩成 fp32 传输。
        self.gradient_buffers, self.gradient_bucket_storages = (
            self._allocate_gradient_buffers())

        # reload_staging_buffers 是 CPU 侧 bf16 H2D staging；
        # CPU master fp32 先转 bf16，再传回 GPU resident 参数。
        self.reload_staging_buffers, self.reload_staging_bucket_storages = (
            self._allocate_reload_staging_buffers())

        # param_groups 模拟 torch optimizer 接口，供统计参数量和 checkpoint 使用。
        self.param_groups = [{"params": list(self._named_parameters().values())}]

        # last_update 记录最近一次 CPU AdamW 更新摘要。
        self.last_update = CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=0)

    @property
    def state_tensor_count(self) -> int:
        # 返回 CPU AdamW 状态张量数量。
        return self.cpu_optimizer.state_tensor_count

    @property
    def state_numel(self) -> int:
        # 返回 CPU AdamW 状态元素总数。
        return self.cpu_optimizer.state_numel

    def zero_grad(self, set_to_none: bool = True) -> None:
        # 遍历当前 optimizer 管理的全部可训练参数。
        for parameter in self._named_parameters().values():
            # 没有梯度则无需清理。
            if parameter.grad is None:
                continue
            # set_to_none=True 可以释放 grad tensor 引用。
            if set_to_none:
                parameter.grad = None
            else:
                # set_to_none=False 保留 grad tensor 并原地清零。
                parameter.grad.detach_()
                parameter.grad.zero_()

    def step(self, *, profiler: _TrainStepProfiler | None = None) -> CpuAdamWUpdateSummary:
        # params 是当前可训练参数名到 GPU 参数的映射。
        params = self._named_parameters()
        # grad_d2h 阶段把 GPU 梯度拷到 CPU。
        with (profiler.stage("resident_non_backbone_optimizer.grad_d2h") if profiler is not None else nullcontext()):
            # gradients 中每个张量形状与对应参数相同，实际 storage 来自复用的 CPU gradient_buffers。
            gradients = self._copy_gradients_to_cpu_buffers(params)
        # cpu_adam 阶段在 CPU 主参数和 m/v 上执行 AdamW。
        with (profiler.stage("resident_non_backbone_optimizer.cpu_adam") if profiler is not None else nullcontext()):
            self.last_update = self.cpu_optimizer.apply_bucketed_gradients_parallel(
                gradients,
                gradient_bucket_storages=self.gradient_bucket_storages,
            )
        # 有梯度更新时，需要把 CPU 主参数重新装载回常驻模块。
        if gradients:
            # reload_h2d 阶段把更新后的主参数写回 GPU 参数。
            with (profiler.stage(
                    "resident_non_backbone_optimizer.reload_h2d") if profiler is not None else nullcontext()):
                self._load_updated_parameters_to_module(params.keys())
        # 返回本次更新摘要。
        return self.last_update

    def state_dict(self) -> dict[str, object]:
        # cpu_state 包含 CPU AdamW 的完整主参数和优化器状态。
        cpu_state = self.cpu_optimizer.state_dict()
        # exp_avg 是每个参数的一阶矩。
        exp_avg = cpu_state["exp_avg"]
        # exp_avg_sq 是每个参数的二阶矩。
        exp_avg_sq = cpu_state["exp_avg_sq"]
        # state 兼容 torch optimizer 的按参数名展开格式。
        state = {
            name: {
                "exp_avg": exp_avg[name].clone(),
                "exp_avg_sq": exp_avg_sq[name].clone(),
            }
            for name in self.names
        }
        # 返回带类型标识的 checkpoint 状态。
        return {
            "optimizer_type": "cpu_adamw_resident_non_backbone",
            "cpu_adamw": cpu_state,
            "state": state,
            "param_groups": [{"params": list(self.names)}],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        # 新格式直接包含 cpu_adamw 完整状态。
        if "cpu_adamw" in state:
            # cpu_state 必须是字典。
            cpu_state = state["cpu_adamw"]
            if not isinstance(cpu_state, dict):
                raise ValueError("cpu_adamw resident optimizer state must be a dictionary")
            # 恢复 CPU AdamW 主参数和 m/v。
            self.cpu_optimizer.load_state_dict(cpu_state)
            # 把恢复后的主参数加载回 GPU resident module。
            self._load_updated_parameters_to_module(self.names)
            return
        # 旧格式直接包含 exp_avg/exp_avg_sq。
        if "exp_avg" in state and "exp_avg_sq" in state:
            # 兼容旧 checkpoint。
            self.cpu_optimizer.load_state_dict(state)
            # 同步恢复后的主参数到 resident module。
            self._load_updated_parameters_to_module(self.names)
            return
        # 其他格式无法安全恢复。
        raise ValueError("Unsupported resident optimizer state format")

    def _named_parameters(self) -> dict[str, torch.nn.Parameter]:
        # params 是 module 当前全部参数名到参数对象的映射。
        params = dict(self.module.named_parameters())

        # 返回 CPU store 参数名到 GPU resident Parameter 的映射。
        return {
            store_name: params[module_name]
            for store_name, module_name in self.module_name_by_store_name.items()
        }

    def _validate_parameter_store_shapes(self, parameter_store: CpuMasterParameterStore) -> None:
        # 校验外部 CPU master store 的参数形状与当前 resident module 参数一致。
        module_parameters = dict(self.module.named_parameters())
        for module_name, store_name in self.store_name_by_module_name.items():
            module_shape = tuple(module_parameters[module_name].shape)
            store_shape = tuple(parameter_store.tensor(store_name).shape)
            if module_shape != store_shape:
                raise RuntimeError(
                    f"Resident parameter shape mismatch: module={module_name} store={store_name} "
                    f"module_shape={module_shape} store_shape={store_shape}"
                )

    def _allocate_gradient_buffers(self) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # CUDA 生产路径优先使用 pinned CPU 梯度缓冲，配合 foreach non_blocking D2H。
        parameters = self._named_parameters()

        # 任意可训练参数位于 CUDA 时，就要求梯度缓冲可 pinned。
        require_pinned = any(parameter.device.type == "cuda" for parameter in parameters.values())

        # dtype_fn 决定每个参数的梯度接收 dtype；CUDA 路径保持 bf16 字节宽度，CPU 测试路径用 fp32。
        def dtype_fn(name: str) -> torch.dtype:
            parameter = parameters[name]
            return parameter.dtype if parameter.device.type == "cuda" else torch.float32

        # 按参数 bucket 生成连续梯度接收 storage 和参数 view。
        return self._allocate_bucket_aligned_buffers(
            dtype_for_name=dtype_fn,
            require_pinned=require_pinned,
            failure_message="Failed to allocate pinned resident gradient buffer; reduce frozen pinned host parameter budget",
        )

    def _allocate_reload_staging_buffers(self) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # CUDA 生产路径使用 CPU pinned bf16 staging，避免 fp32 master 直接 H2D 传 4 bytes/param。
        parameters = self._named_parameters()

        # 只要常驻参数存在，就为每个参数分配一比一 reload staging；CPU 测试路径也保持同一结构。
        require_pinned = any(parameter.device.type == "cuda" for parameter in parameters.values())

        # dtype_fn 使用目标 resident 参数 dtype，保证 CPU master -> staging -> resident 的 dtype 语义一致。
        def dtype_fn(name: str) -> torch.dtype:
            parameter = parameters[name]
            return parameter.dtype

        # 按参数 bucket 生成连续 H2D reload staging storage 和参数 view。
        return self._allocate_bucket_aligned_buffers(
            dtype_for_name=dtype_fn,
            require_pinned=require_pinned,
            failure_message="Failed to allocate pinned resident H2D staging buffer; reduce frozen pinned host parameter budget",
        )

    def _allocate_bucket_aligned_buffers(
            self,
            *,
            dtype_for_name: Callable[[str], torch.dtype],
            require_pinned: bool,
            failure_message: str,
    ) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # dtype_for_name 让同一套逻辑同时服务两类 buffer。
        # 梯度 D2H buffer 和 H2D reload staging 都必须与 CPU master bucket 一比一覆盖。

        # views 按参数名暴露 buffer view，保持现有 foreach copy 调用方式。
        # 例如 views["qwen.lm_head.weight"] 的形状与对应参数完全一致，但底层可能共享同一个 bucket storage。
        views: dict[str, torch.Tensor] = {}

        # storages 按 bucket index 保存连续底层 storage，CPU AdamW 可用它做整 bucket 更新。
        # 当前生产约束要求每个 buffer storage 都完整覆盖对应 CPU master bucket。
        storages: dict[int, torch.Tensor] = {}

        # names_set 用于过滤当前 optimizer 管理的参数。
        # set 查询是 O(1)，避免每个 bucket 内反复线性查找 self.names。
        names_set = set(self.names)

        # 按参数 store 的 bucket 顺序创建对应 buffer。
        # 该顺序与 CPU master store 的连续 bucket 链一致，便于后续 foreach copy 和 bucket Adam 保持稳定遍历。
        for bucket_index in self.parameter_store.bucket_indices_for_names(self.names):
            # specs 是当前 bucket 中属于本 optimizer 的参数 view 元数据。
            # spec 记录参数名、形状和元素数；这里不复用 CPU master 的 offset，而是为当前 buffer 重新紧凑排布。
            specs = tuple(
                spec for spec in self.parameter_store.bucket_tensor_specs(bucket_index) if spec.name in names_set)

            if not specs:
                # 理论上 bucket_indices_for_names 已经过滤过，这里保留空 bucket 防御是为了兼容未来 bucket layout 变化。
                continue

            # bucket_names 是 CPU master store 对该 bucket 的完整参数顺序。
            bucket_names = tuple(self.parameter_store.bucket_names(bucket_index))

            # 当前 optimizer 的 buffer 必须完整覆盖 CPU master bucket，不能只覆盖子集。
            spec_names = tuple(spec.name for spec in specs)

            if spec_names != bucket_names:
                raise RuntimeError(
                    f"Resident bucket buffer does not cover full CPU master bucket: "
                    f"bucket={bucket_index} specs={spec_names} bucket_names={bucket_names}"
                )

            # dtypes 收集本 bucket 中每个参数的目标 buffer dtype。
            dtype_by_name = {spec.name: dtype_for_name(spec.name) for spec in specs}

            # dtype_for_name 不允许返回 None；None 等价于丢失该参数 buffer，会破坏一比一 bucket 对应关系。
            missing_dtype_names = tuple(spec.name for spec in specs if dtype_by_name[spec.name] is None)
            if missing_dtype_names:
                raise RuntimeError(
                    f"Resident bucket buffer dtype is missing: "
                    f"bucket={bucket_index} names={missing_dtype_names}"
                )

            # dtypes 用来判断能否把当前 bucket 的全部参数放进同一个 typed storage。
            dtypes = {dtype_by_name[spec.name] for spec in specs}

            # 同一 bucket 内 dtype 不一致说明 bucket 规划不满足连续 typed storage 语义。
            if len(dtypes) != 1:
                # 生产路径不允许回退到逐参数 buffer，否则会破坏整 bucket copy/update 的性能假设。
                dtype_report = {
                    spec.name: str(dtype_by_name[spec.name])
                    for spec in specs
                }
                raise RuntimeError(
                    f"Resident bucket contains mixed buffer dtypes: "
                    f"bucket={bucket_index} dtypes={dtype_report}"
                )

            dtype = next(iter(dtypes))
            assert dtype is not None

            # storage_numel 按该 bucket 的参数元素顺序连续累加。
            # 所有参数 dtype 一致，因此可以用元素数而不是字节数计算一维 storage 长度。
            storage_numel = sum(int(spec.numel) for spec in specs)

            try:
                # torch.empty 不初始化内容；后续 D2H copy 或 fp32->bf16 staging copy 会完整覆盖这些位置。
                storage = torch.empty(
                    storage_numel,
                    dtype=dtype,
                    device="cpu",
                    pin_memory=require_pinned
                )

            except RuntimeError as exc:
                # pinned 分配失败通常说明系统可锁页内存不足，按生产约束直接抛出调用方提供的错误信息。
                raise RuntimeError(failure_message) from exc

            if require_pinned and not storage.is_pinned():
                # 某些环境可能接受 pin_memory 参数但实际没有返回 pinned tensor，这种情况不能继续训练。
                raise RuntimeError(f"Resident bucket buffer is not pinned: bucket={bucket_index}")

            # offset 是一维 storage 中的元素偏移，不是 byte offset。
            offset = 0

            for spec in specs:
                # view 与 storage 共享底层内存，形状恢复为参数原始 shape，供 foreach copy 按参数列表使用。
                view = storage[offset: offset + spec.numel].view(spec.shape)

                views[spec.name] = view

                # 推进到下一个参数在当前 compact storage 中的起点。
                offset += int(spec.numel)

            # 校验通过后，storage 与 CPU master bucket 一比一对应，可以登记为整 bucket storage。
            storages[bucket_index] = storage

        # views 用于按参数 copy；storages 用于可整 bucket 处理的快速路径。
        return views, storages

    def _copy_gradients_to_cpu_buffers(
            self,
            params: dict[str, torch.nn.Parameter],
    ) -> dict[str, torch.Tensor]:
        # names_with_grad 保持参数遍历顺序，便于 foreach copy 与目标 buffer 对齐。
        names_with_grad = tuple(name for name, parameter in params.items() if parameter.grad is not None)
        # 没有梯度时返回空字典，CPU Adam 不推进 step。
        if not names_with_grad:
            return {}
        # sources 是设备侧梯度，targets 是复用 CPU bf16 buffer；D2H 传输保持 bf16 字节宽度。
        sources = [params[name].grad.detach() for name in names_with_grad]
        targets = [self.gradient_buffers[name] for name in names_with_grad]
        # foreach_copy_ 一次提交一批 D2H copy，减少 Python 循环和每张量调度开销。
        torch._foreach_copy_(targets, sources, non_blocking=True)
        # 返回给 CPU Adam 的梯度字典引用复用 buffer，不再分配新 CPU tensor。
        return {name: self.gradient_buffers[name] for name in names_with_grad}

    def _load_updated_parameters_to_module(self, names: Iterable[str]) -> None:
        # params 用来读取每个目标参数当前所在设备和 dtype。
        params = self._named_parameters()
        # selected 固定本次需要回灌的参数顺序。
        selected = tuple(names)
        if not selected:
            return
        with torch.no_grad():
            # CUDA 路径使用 reload_staging_bucket_storages 作为真正同 dtype 的 H2D 源。
            if params[selected[0]].device.type == "cuda":
                self._load_updated_parameters_to_cuda_buckets(selected)
                return

            # CPU 测试路径直接复制；生产 CUDA 路径不会走这里。
            sources = [self.parameter_store.tensor(name) for name in selected]
            targets = [params[name] for name in selected]
            torch._foreach_copy_(targets, sources, non_blocking=True)

    def _load_updated_parameters_to_cuda_buckets(self, selected: tuple[str, ...]) -> None:
        # 每个 selected 参数所在 bucket 都整 bucket 回灌，避免逐参数 H2D。
        for bucket_index in self.parameter_store.bucket_indices_for_names(selected):
            # bucket_names 是该 resident optimizer 可见的完整 bucket 参数顺序。
            bucket_names = self.parameter_store.bucket_names(bucket_index)

            # sources 是 CPU fp32 master view，仍然负责保存优化器更新后的主参数。
            sources = [self.parameter_store.tensor(name) for name in bucket_names]

            # staging_views 是 CPU pinned bf16/fp16 view，dtype 与 GPU resident 参数一致。
            staging_views = [self.reload_staging_buffers[name] for name in bucket_names]

            # CPU fp32 master -> CPU bf16/fp16 staging；这里只做 dtype cast，不跨 PCIe。
            torch._foreach_copy_(staging_views, sources)

            # staging_storage 是整 bucket typed storage；view(uint8) 后才能拷到 GPU uint8 bucket。
            staging_storage = self.reload_staging_bucket_storages[bucket_index]
            staging_bytes = staging_storage.view(torch.uint8)

            # target_storage 是 load_to_model 时绑定到模型参数的 GPU uint8 bucket storage。
            target_storage = self.parameter_store.materialized_bucket_storage(bucket_index)
            if target_storage.dtype != torch.uint8:
                raise RuntimeError(f"Resident target bucket storage must be uint8: bucket={bucket_index}")
            if staging_bytes.numel() != target_storage.numel():
                raise RuntimeError(
                    f"Resident reload bucket byte size mismatch: "
                    f"bucket={bucket_index} staging={staging_bytes.numel()} target={target_storage.numel()}"
                )

            # CPU pinned staging bucket -> GPU resident bucket；这是本轮更新后真正的整段 H2D。
            target_storage.copy_(staging_bytes, non_blocking=True)


CpuResidentVisualOptimizer = CpuResidentNonBackboneOptimizer


def _qwen_train_step_once(
        *,
        model: GuiVLAModel,
        manager: MultiLayerWindowResidentManager,
        cpu_optimizer: CpuAdamWStateStore | None,
        schedule: TrainingScheduleConfig,
        checkpoint_recompute_layers: int,
        device: torch.device,
        batch: GuiTextPairBatch,
        resident_non_backbone_optimizer: CpuResidentNonBackboneOptimizer,
        cache_params: Any | None = None,
        profile_enabled: bool | None = None,
        reset_resident_gradients: bool = True,
        apply_resident_optimizer: bool = True,
        gradient_accumulation_scale: int = 1,
) -> _QwenTrainStepInternalResult:
    # anomaly_enabled 用环境变量临时打开 autograd 异常定位。
    anomaly_enabled = os.environ.get("GUIPILOT_TRAIN_ANOMALY") == "1"
    # 打开 anomaly 后 PyTorch 会在 backward 出错时保留更详细的图信息。
    if anomaly_enabled:
        torch.autograd.set_detect_anomaly(True, check_nan=False)
    # resident non-backbone optimizer 是生产训练必需项，不能用 None 表示冻结非主干。
    if resident_non_backbone_optimizer is None:
        raise RuntimeError("resident non-backbone optimizer is required for production Qwen training")
    # 梯度累积窗口第一步才清空上一轮残留梯度；窗口内后续 micro-batch 保留已累积梯度。
    if reset_resident_gradients:
        resident_non_backbone_optimizer.zero_grad(set_to_none=True)
    # accumulation_scale 必须为正，用于把多个 micro-batch 的 loss 平均到一次 optimizer step。
    accumulation_scale = int(gradient_accumulation_scale)
    if accumulation_scale <= 0:
        raise ValueError("gradient_accumulation_scale must be positive")
    # text_model 是 Qwen 语言主干。
    text_model = model.qwen.model.language_model
    # profiler 控制本 step 的阶段耗时采样。
    profiler = _TrainStepProfiler(
        enabled=_train_profile_enabled() if profile_enabled is None else bool(profile_enabled),
        device=device,
    )
    # batch_to_device 阶段只处理训练必需的一维/二维 token 张量。
    with profiler.stage("batch_to_device"):
        # input_ids 形状为 [B, T]。
        input_ids = batch.input_ids.to(device=device)
        # labels 形状为 [B, T]，非监督位置为 IGNORE_INDEX。
        labels = batch.labels.to(device=device)
        # attention_mask 形状为 [B, T]。
        attention_mask = batch.attention_mask.to(device=device)
    # batch_size 从真实输入重新读取，避免调用方参数与 batch 不一致。
    batch_size = int(input_ids.shape[0])
    # seq_len 是本次 suffix/训练序列长度 T。
    seq_len = int(input_ids.shape[1])
    # prepare_inputs_embeds 阶段把 token、当前图像和历史视觉压缩合成 Qwen 输入 embedding。
    with profiler.stage("prepare_inputs_embeds"):
        # hidden_states 形状为 [B, T, hidden]；position_ids 是 Qwen 位置编码输入。
        hidden_states, position_ids = _prepare_qwen_training_inputs(
            model,
            batch,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device=device,
        )
    # position_embeddings 阶段生成每层复用的 RoPE 嵌入。
    with profiler.stage("position_embeddings"):
        # text_position_ids 形状为 [B, T]，rope_position_ids 是 Qwen MRoPE 需要的位置张量。
        text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
            position_ids=position_ids,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
        )
        # position_embeddings 通常是 cos/sin 二元组，长度与 T 对齐。
        position_embeddings = qwen_rotary_position_embeddings(text_model, hidden_states, rope_position_ids)

    # all_layer_types 描述每层 attention 类型，影响 chunk 切分和 cache adapter。
    all_layer_types = qwen_layer_types(text_model)
    # checkpoint_segment_layers 受可用 resident bucket slot 上限约束。
    # grad recompute 阶段由 module backward hook 在反向结束后释放 bucket，因此 segment 可以大于单层。
    checkpoint_segment_layers = min(checkpoint_recompute_layers, estimate_resident_parameter_bucket_slots(schedule))
    # backbone_segments 覆盖完整 Qwen 文本主干；base 参数冻结，LoRA 参数通过 autograd 训练。
    backbone_segments = _layer_span_chunks(
        start=0,
        end_exclusive=schedule.num_layers,
        chunk_size=checkpoint_segment_layers,
        layer_types=all_layer_types,
    )
    # training_cache_params 是只读 committed prefix cache 包装器。
    training_cache_params = _read_only_qwen_training_cache(cache_params)
    # backbone_forward 阶段运行完整冻结主干，并让 LoRA/非主干保留梯度路径。
    with profiler.stage("backbone_forward"):
        # hidden_states 形状保持 [B, T, hidden]，主干 base 不更新但参与反向传播。
        hidden_states = _run_qwen_checkpointed_chunks(
            manager=manager,
            text_model=text_model,
            hidden_states=hidden_states,
            segments=backbone_segments,
            attention_mask=attention_mask,
            text_position_ids=text_position_ids,
            position_embeddings=position_embeddings,
            resident_chunk_layers=RESIDENT_COMPUTE_CHUNK_LAYERS,
            keep_resident_on_grad=False,
            cache_params=training_cache_params,
            profiler=profiler,
            profile_scope="backbone",
        )

    # has_supervised_labels 表示 causal shift 后至少有一个 token 参与 loss。
    has_supervised_labels = bool((labels[:, 1:] != IGNORE_INDEX).any().item()) if labels.shape[1] > 1 else False
    # loss_forward 阶段只在监督 token 上计算 causal LM loss。
    with profiler.stage("loss_forward"):
        # 有监督标签才需要 norm + lm_head。
        if has_supervised_labels:
            # text_model.norm 输入输出都是 [B, T, hidden]。
            hidden_states = qwen_final_norm(text_model, hidden_states)
            # fused CE 只抽取 labels 有效的位置，避免构造完整 [B, T, vocab] logits。
            loss = _masked_causal_lm_loss_from_hidden(
                hidden_states,
                model.qwen.lm_head,
                labels,
                require_fused=device.type == "cuda",
            )
            # loss 必须是有限标量。
            if not bool(torch.isfinite(loss.detach()).item()):
                raise RuntimeError(f"Non-finite Qwen training loss: {float(loss.detach().cpu())}")
        else:
            # 没有监督 token 时返回零 loss，并跳过 backward。
            loss = hidden_states.new_zeros(())
    # 有监督 token 时才执行 backward 和优化器更新。
    if has_supervised_labels:
        # backward 阶段从 loss 回传到训练窗口参数和可训练视觉模块。
        with profiler.stage("backward"):
            # 为了让 N 个 micro-batch 累积后的梯度等价于平均 batch，反向使用缩放后的 loss。
            backward_loss = loss / float(accumulation_scale)
            backward_loss.backward()
        # anomaly 模式只在当前 step 开启，用完恢复。
        if anomaly_enabled:
            torch.autograd.set_detect_anomaly(False)
        # loss_to_cpu 阶段把标量 loss 拷到 CPU 作为 metrics。
        with profiler.stage("loss_to_cpu"):
            loss_value = float(loss.detach().cpu())

    else:
        # 无监督 token 也要关闭 anomaly 状态。
        if anomaly_enabled:
            torch.autograd.set_detect_anomaly(False)
        # loss 值固定为 0。
        with profiler.stage("loss_to_cpu"):
            loss_value = 0.0
    # resident_update_params 统计视觉/非主干模块更新参数数。
    resident_update_params = 0
    # optimizer_step_applied 表示本 step 是否真的执行了 D2H、CPU AdamW 和 H2D reload。
    optimizer_step_applied = False
    # resident non-backbone optimizer 仅在有监督 loss 时更新。
    if has_supervised_labels and apply_resident_optimizer:
        # resident_non_backbone_optimizer 阶段执行梯度 D2H、CPU AdamW 和 H2D reload。
        with profiler.stage("resident_non_backbone_optimizer"):
            resident_non_backbone_optimizer.step(profiler=profiler if profiler.enabled else None)
            # 标记本 step 已经完成一次参数更新。
            optimizer_step_applied = True
            # 统计可训练 resident 参数元素数。
            resident_update_params = sum(
                parameter.numel()
                for group in resident_non_backbone_optimizer.param_groups
                for parameter in group["params"]
                if parameter.requires_grad
            )
            # 更新后清空 resident 模块梯度。
            resident_non_backbone_optimizer.zero_grad(set_to_none=True)
    elif not has_supervised_labels:
        # 没有监督 token 时只清理梯度，不更新参数。
        resident_non_backbone_optimizer.zero_grad(set_to_none=True)
    # cleanup 阶段主动删除大张量并清理 CUDA 缓存。
    with profiler.stage("cleanup"):
        # 删除 loss 引用。
        del loss
        # 删除最后一层 hidden states 引用，释放 [B, T, hidden] 激活。
        del hidden_states
        # 删除 RoPE 嵌入引用。
        del position_embeddings
        # 执行训练 step 后的 CUDA 同步清理。
        _qwen_train_step_cleanup(device)

    # 当前 step 完成后关闭 resident manager，释放层参数窗口。
    with profiler.stage("manager_close"):
        manager.close()
    # profile_metrics 是可写入 metrics.jsonl 的阶段耗时字典。
    profile_metrics = profiler.to_metrics()
    # 返回本 step 的 loss、更新统计、batch 形状和 profile。
    return _QwenTrainStepInternalResult(
        loss=loss_value,
        resident_update_params=resident_update_params,
        resident_optimizer_state_tensors=_optimizer_state_tensor_count(resident_non_backbone_optimizer),
        resident_optimizer_state_numel=_optimizer_state_numel(resident_non_backbone_optimizer),
        seq_len=seq_len,
        batch_size=batch_size,
        loss_skipped=not has_supervised_labels,
        resident_optimizer_step_applied=optimizer_step_applied,
        gradient_accumulation_scale=accumulation_scale,
        profile=profile_metrics,
    )


def _prepare_qwen_training_inputs_embeds(
        model: GuiVLAModel,
        batch: GuiTextPairBatch,
        input_ids: torch.LongTensor,
        device: torch.device,
) -> torch.Tensor:
    # 兼容只需要 inputs_embeds 的旧调用路径。
    return _prepare_qwen_training_inputs(
        model,
        batch,
        input_ids=input_ids,
        attention_mask=batch.attention_mask.to(device=device),
        device=device,
    )[0]


def _prepare_qwen_training_inputs(
        model: GuiVLAModel,
        batch: GuiTextPairBatch,
        *,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        device: torch.device,
) -> tuple[torch.Tensor, torch.LongTensor | None]:
    # 没有历史视觉压缩时，openpilot_like 输入三元组全部为空。
    if batch.history_clips is None:
        history_clips = None
        frame_indices = None
        dt_buckets = None
    else:
        # 历史视觉压缩需要 memory_encoder 和 memory_bridge 已经由加载/驻留流程 materialize。
        if _module_has_meta_parameters(model.memory_encoder) or _module_has_meta_parameters(model.memory_bridge):
            raise RuntimeError(
                "GUI visual modules are still on meta device; load resident non-backbone parameters before visual history forward")
        # history_clips 形状通常为 [B, M, C, H, W] 或已打包的视觉 clip 张量。
        history_clips = batch.history_clips.to(device=device)
        # frame_indices 记录每个历史视觉 token 对应的源帧序号。
        frame_indices = None if batch.frame_indices is None else batch.frame_indices.to(device=device)
        # dt_buckets 记录历史帧之间的时间间隔 bucket。
        dt_buckets = None if batch.dt_buckets is None else batch.dt_buckets.to(device=device)
    # 再次检查 visual memory 路径，避免 meta module 被误用。
    if batch.history_clips is not None and (
            _module_has_meta_parameters(model.memory_encoder) or _module_has_meta_parameters(model.memory_bridge)
    ):
        raise RuntimeError(
            "GUI visual modules are still on meta device; load resident non-backbone parameters before visual history forward")
    # embedding_weight 用来确定 Qwen 输入 embedding 的目标浮点 dtype。
    embedding_weight = model.qwen.get_input_embeddings().weight
    # target_dtype 通常是 bf16/fp16，非浮点权重退回 fp32。
    target_dtype = embedding_weight.dtype if torch.is_floating_point(embedding_weight) else torch.float32
    # 有历史视觉压缩时，确保 openpilot_like 视觉模块在同一 device/dtype。
    if batch.history_clips is not None:
        # memory_encoder 负责历史帧压缩。
        if _module_needs_device_dtype_transfer(model.memory_encoder, device=device, dtype=target_dtype):
            model.memory_encoder.to(device=device, dtype=target_dtype)
        # memory_bridge 负责把历史视觉特征映射到 Qwen hidden 维度。
        if _module_needs_device_dtype_transfer(model.memory_bridge, device=device, dtype=target_dtype):
            model.memory_bridge.to(device=device, dtype=target_dtype)
    # 调用统一输入构造器，输出 hidden_states [B, T, hidden] 和 position_ids。
    return prepare_gui_vla_inputs_embeds(
        model,
        # input_ids 形状为 [B, T]。
        input_ids=input_ids,
        # attention_mask 形状为 [B, T]。
        attention_mask=attention_mask,
        # 历史视觉压缩输入，可能为空。
        history_clips=history_clips,
        # 历史帧序号，可能为空。
        frame_indices=frame_indices,
        # 历史帧间隔 bucket，可能为空。
        dt_buckets=dt_buckets,
        # 当前 Qwen 原生图像像素，形状由 processor 决定。
        pixel_values=None if getattr(batch, "pixel_values", None) is None else batch.pixel_values.to(device=device,
                                                                                                     dtype=target_dtype),
        # 当前 Qwen 原生视频像素，形状由 processor 决定。
        pixel_values_videos=None if getattr(batch, "pixel_values_videos",
                                            None) is None else batch.pixel_values_videos.to(device=device,
                                                                                            dtype=target_dtype),
        # Qwen 图像 grid_thw，形状通常为 [N, 3]。
        image_grid_thw=None if getattr(batch, "image_grid_thw", None) is None else batch.image_grid_thw.to(
            device=device),
        # Qwen 视频 grid_thw，形状通常为 [N, 3]。
        video_grid_thw=None if getattr(batch, "video_grid_thw", None) is None else batch.video_grid_thw.to(
            device=device),
        # 多模态 token 类型 id，形状为 [B, T]。
        mm_token_type_ids=None if getattr(batch, "mm_token_type_ids", None) is None else batch.mm_token_type_ids.to(
            device=device),
    )


def _module_has_meta_parameters(module: torch.nn.Module) -> bool:
    # 只要存在 meta 参数，就说明模块还没有真实分配存储。
    return any(parameter.is_meta for parameter in module.parameters())


def _module_needs_device_dtype_transfer(module: torch.nn.Module, *, device: torch.device, dtype: torch.dtype) -> bool:
    # 同时检查参数和 buffer。
    for tensor in tuple(module.parameters()) + tuple(module.buffers()):
        # meta tensor 必须先 materialize。
        if tensor.is_meta:
            return True
        # 设备不同需要迁移。
        if tensor.device != device:
            return True
        # 浮点 tensor dtype 不一致需要转换。
        if torch.is_floating_point(tensor) and tensor.dtype != dtype:
            return True
    # 所有张量都已处于目标 device/dtype。
    return False


def _cycler_metrics_for_last_batch(cycler: BatchCycler | None) -> dict[str, Any]:
    # 没有 cycler 时没有 batch metrics。
    if cycler is None:
        return {}
    # metrics_for_last_batch 是可选扩展接口。
    provider = getattr(cycler, "metrics_for_last_batch", None)
    # 未提供接口时返回空字典。
    if provider is None:
        return {}
    # 调用 provider 获取最近一次 batch 的统计。
    metrics = provider()
    # 只接受 dict，避免下游 metrics 写入非结构化对象。
    return dict(metrics) if isinstance(metrics, dict) else {}


@dataclass(frozen=True, slots=True)
class _PrefetchedSessionBatch:
    # raw_cursor 是提交预取任务时 cycler 的原始样本游标。
    raw_cursor: int
    # next_cursor 是预取 batch 消费后应推进到的游标。
    next_cursor: int
    # sample_indices 是本 batch 覆盖的原始样本索引。
    sample_indices: tuple[int, ...]
    # loaded_history_start_count 是构造 batch 时跳过的已加载历史条目数。
    loaded_history_start_count: int | None
    # batch 是后台线程构造出的 GuiTextPairBatch。
    batch: GuiTextPairBatch


class _SessionTrainingBatchPrefetcher:
    def __init__(self) -> None:
        # _executor 延迟创建，避免不需要预取时启动线程。
        self._executor: ThreadPoolExecutor | None = None
        # _future 保存当前唯一后台预取任务。
        self._future: Future[_PrefetchedSessionBatch] | None = None

    def submit_next(
            self,
            cycler: BatchCycler | None,
            *,
            loaded_history_start_count: int | None,
    ) -> None:
        # cycler 不满足顺序 session 预取条件时清理 pending 任务。
        if not _can_prefetch_session_batch(cycler):
            self._discard_pending()
            return
        # 通过条件检查后 cycler 一定存在。
        assert cycler is not None
        # raw_cursor 是当前训练数据样本游标。
        raw_cursor = int(getattr(cycler, "_cursor"))
        # samples 是 cycler 管理的 session 样本序列。
        samples = tuple(getattr(cycler, "samples"))
        # 空样本无法预取。
        if not samples:
            self._discard_pending()
            return
        # start 是当前游标在 samples 内的起点。
        start = raw_cursor % len(samples)
        # micro_batch_size 控制一次连续 batch 样本数。
        micro_batch_size = max(1, int(getattr(cycler, "micro_batch_size", 1)))
        # take 不能跨越样本末尾，避免一个预取 batch 穿过 epoch 边界。
        take = min(micro_batch_size, len(samples) - start)
        # sample_indices 是这次预取的样本索引范围。
        sample_indices = tuple(range(start, start + take))
        # 没有可取样本时清理 pending。
        if not sample_indices:
            self._discard_pending()
            return
        # normalized_history_start 记录 committed prefix 已覆盖的历史条目数。
        normalized_history_start = None if loaded_history_start_count is None else int(loaded_history_start_count)
        # 已有未完成任务时不重复提交。
        if self._future is not None and not self._future.done():
            return
        # 首次使用时创建单线程后台预取器。
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gui-batch-prefetch")
        # 提交后台 batch 构造任务。
        self._future = self._executor.submit(
            _build_prefetched_session_training_batch,
            cycler,
            raw_cursor,
            raw_cursor + take,
            sample_indices,
            normalized_history_start,
        )

    def consume_if_ready(
            self,
            cycler: BatchCycler | None,
            *,
            reusable_prefix_state: _QwenReusableContinuousPrefixState | None,
    ) -> GuiTextPairBatch | None:
        # cycler 不再可预取时丢弃结果。
        if not _can_prefetch_session_batch(cycler):
            self._discard_pending()
            return None
        # future 是当前 pending 预取任务。
        future = self._future
        # 没有 pending 任务时返回空。
        if future is None:
            return None
        # 通过条件检查后 cycler 一定存在。
        assert cycler is not None
        # expected_history_start 必须与当前 reusable prefix 覆盖范围一致。
        expected_history_start = (
            int(reusable_prefix_state.history_count)
            if reusable_prefix_state is not None and reusable_prefix_state.history_count > 0
            else None
        )
        # current_cursor 是消费时 cycler 的真实游标。
        current_cursor = int(getattr(cycler, "_cursor"))
        # 后台任务未完成时不阻塞训练主线程。
        if not future.done():
            return None
        # 读取后台结果。
        prefetched = future.result()
        # 当前 future 已消费。
        self._future = None
        # 游标或 prefix 状态变化时丢弃旧预取结果。
        if prefetched.raw_cursor != current_cursor or prefetched.loaded_history_start_count != expected_history_start:
            return None
        # 消费成功后推进 cycler 游标。
        setattr(cycler, "_cursor", int(prefetched.next_cursor))
        # 同步最近样本索引，保持 metrics 语义一致。
        setattr(cycler, "_last_sample_indices", prefetched.sample_indices)
        # 返回预取 batch。
        return prefetched.batch

    def close(self) -> None:
        # 先取消 pending 任务。
        self._discard_pending()
        # 关闭后台线程池。
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _discard_pending(self) -> None:
        # 未完成任务可以取消。
        if self._future is not None and not self._future.done():
            self._future.cancel()
        # 丢弃 future 引用。
        self._future = None


def _can_prefetch_session_batch(cycler: BatchCycler | None) -> bool:
    # 没有 cycler 不可预取。
    if cycler is None:
        return False
    # 只有顺序 cycler 能安全预取下一段。
    if not bool(getattr(cycler, "sequential", False)):
        return False
    # 需要访问这些内部字段来复刻 batch_for_step 语义。
    return all(hasattr(cycler, name) for name in ("samples", "_cursor", "micro_batch_size", "max_context_tokens"))


def _build_prefetched_session_training_batch(
        cycler: BatchCycler,
        raw_cursor: int,
        next_cursor: int,
        sample_indices: tuple[int, ...],
        loaded_history_start_count: int | None,
) -> _PrefetchedSessionBatch:
    # 延迟导入避免训练入口顶层导入 session 数据构造依赖。
    from guipilot.data.session_training import build_session_training_batch

    # samples 是当前 cycler 的完整样本序列。
    samples = tuple(getattr(cycler, "samples"))
    # selected_samples 是本次后台预取的连续样本。
    selected_samples = [samples[index] for index in sample_indices]
    # loaded_history_starts 按样本重复同一个 committed prefix 历史起点。
    loaded_history_starts = (
        None
        if loaded_history_start_count is None
        else tuple(int(loaded_history_start_count) for _index in sample_indices)
    )
    # 构造训练 batch，张量 padding 和 loss mask 在 session_training 内完成。
    batch = build_session_training_batch(
        selected_samples,
        max_context_tokens=int(getattr(cycler, "max_context_tokens")),
        ignore_index=int(getattr(cycler, "ignore_index", IGNORE_INDEX)),
        pad_token_id=int(getattr(cycler, "pad_token_id", SequencePackingConfig().pad_token_id)),
        loaded_history_start_counts=loaded_history_starts,
    )
    # 返回 batch 和消费时校验所需的游标信息。
    return _PrefetchedSessionBatch(
        raw_cursor=int(raw_cursor),
        next_cursor=int(next_cursor),
        sample_indices=tuple(int(index) for index in sample_indices),
        loaded_history_start_count=None if loaded_history_start_count is None else int(loaded_history_start_count),
        batch=batch,
    )


def _cycler_batch_for_training_step(
        cycler: BatchCycler | None,
        step: int,
        *,
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None,
) -> GuiTextPairBatch | None:
    # 没有 cycler 时无法构造生产 batch。
    if cycler is None:
        return None
    # 没有 reusable prefix 时直接按普通 step 构造 batch。
    if reusable_prefix_state is None or reusable_prefix_state.history_count <= 0:
        return cycler.batch_for_step(step)
    # 对生产 session cycler，先尝试用已提交 history 起点构造轻量 batch。
    # 如果 token/history 检查发现旧 reusable prefix 已因上下文截断失效，则用同一批样本重建完整历史 batch。
    if _can_prefetch_session_batch(cycler):
        # 直接访问 session cycler 的 cursor/samples，避免失败后再次调用 batch_for_step 导致 cursor 跳过样本。
        raw_cursor, sample_indices = _session_cycler_next_indices(cycler, step)
        # 先按 reusable history_count 跳过已经在 base_state 中的历史视觉 slot。
        try:
            candidate = _build_prefetched_session_training_batch(
                cycler,
                raw_cursor=raw_cursor,
                next_cursor=raw_cursor + len(sample_indices),
                sample_indices=sample_indices,
                loaded_history_start_count=int(reusable_prefix_state.history_count),
            ).batch
        except ValueError:
            # 旧 state 的 history_count 可能超过当前截断后样本可用 history；这时不能跳过加载。
            candidate = None
        # 如果 state 可复用，candidate 可以直接进入 continuous cache prepare。
        if candidate is not None and _usable_reusable_prefix_state(reusable_prefix_state, candidate) is not None:
            _commit_session_cycler_batch(cycler, raw_cursor, sample_indices)
            return candidate
        # state 不可复用时，必须重新加载完整 history；否则 prefix replay 会缺少早期 memory slots。
        rebuilt = _build_prefetched_session_training_batch(
            cycler,
            raw_cursor=raw_cursor,
            next_cursor=raw_cursor + len(sample_indices),
            sample_indices=sample_indices,
            loaded_history_start_count=None,
        ).batch
        _commit_session_cycler_batch(cycler, raw_cursor, sample_indices)
        return rebuilt
    # 尝试把已加载历史条目数传给 session batch 构造器。
    try:
        return cycler.batch_for_step(
            step,
            loaded_history_start_count=int(reusable_prefix_state.history_count),
        )
    # 兼容不支持 loaded_history_start_count 的 cycler。
    except TypeError:
        return cycler.batch_for_step(step)


def _session_cycler_next_indices(cycler: BatchCycler, step: int) -> tuple[int, tuple[int, ...]]:
    # samples 是完整 session 样本序列。
    samples = tuple(getattr(cycler, "samples"))
    # micro_batch_size 是本次最多取多少样本。
    micro_batch_size = int(getattr(cycler, "micro_batch_size"))
    # sequential 模式使用 cursor；非 sequential 模式使用 step 计算起点。
    if bool(getattr(cycler, "sequential", False)):
        # raw_cursor 用于稍后 commit，batch 构造前不修改 cycler。
        raw_cursor = int(getattr(cycler, "_cursor"))
        # start 是当前 epoch 内起点。
        start = raw_cursor % len(samples)
    else:
        # 非 sequential 模式没有持久 cursor。
        raw_cursor = (int(step) * micro_batch_size) % len(samples)
        # start 与 raw_cursor 一致。
        start = raw_cursor
    # 不在一个 micro batch 内跨 epoch wrap。
    take = min(micro_batch_size, len(samples) - start)
    # 返回当前 batch 样本下标。
    return raw_cursor, tuple(range(start, start + take))


def _commit_session_cycler_batch(
        cycler: BatchCycler,
        raw_cursor: int,
        sample_indices: tuple[int, ...],
) -> None:
    # 保存最近 batch 下标，供 metrics_for_last_batch 使用。
    setattr(cycler, "_last_sample_indices", tuple(int(index) for index in sample_indices))
    # sequential 模式只有在 batch 成功构造后才推进 cursor。
    if bool(getattr(cycler, "sequential", False)):
        # 如果外部已经移动 cursor，说明存在并发消费，直接报错。
        if int(getattr(cycler, "_cursor")) != int(raw_cursor):
            raise RuntimeError("session training cycler cursor changed while building batch")
        # 推进到下一批样本。
        setattr(cycler, "_cursor", int(raw_cursor) + len(sample_indices))


def _resident_qwen_text_modules(model: GuiVLAModel) -> tuple[tuple[str, torch.nn.Module], ...]:
    # Qwen 文本侧非主干模块是生产模型的固定组成部分，缺失时应直接暴露结构错误。
    return (
        ("qwen_input_embeddings", model.qwen.get_input_embeddings()),
        ("qwen_final_norm", model.qwen.model.language_model.norm),
        ("qwen_lm_head", model.qwen.lm_head),
    )


class _ResidentLoRAParameters(torch.nn.Module):
    def __init__(self, module: LoRALinear) -> None:
        # 只注册 LoRA adapter 参数，base weight/bias 继续由主干 resident manager 轮转。
        super().__init__()
        # lora_a 与原 LoRALinear 共享同一个 Parameter 对象。
        self.lora_a = module.lora_a
        # lora_b 与原 LoRALinear 共享同一个 Parameter 对象。
        self.lora_b = module.lora_b


def _build_resident_non_backbone_modules(
        model: GuiVLAModel,
) -> torch.nn.ModuleDict:
    # modules 收集需要常驻设备的非主干模块和 LoRA adapter。
    modules: dict[str, torch.nn.Module] = {}

    # Qwen token embedding/final norm/lm_head 是输出 token 正确收敛所需的非主干参数。
    # 它们不在 decoder layer 轮转主干里，必须作为 resident 训练参数常驻。
    modules.update(dict(_resident_qwen_text_modules(model)))

    # Qwen 文本 LoRA adapter 虽然挂在主干层路径下，但属于 resident 训练参数。
    lora_modules: dict[str, torch.nn.Module] = {}

    # named_modules 允许根据 iter_lora_module_names 返回的完整路径快速取回 LoRALinear 模块对象。
    named_modules = dict(model.named_modules())

    for module_name in iter_lora_module_names(model):
        # ModuleDict key 不能包含点号，使用稳定替换保持 checkpoint 命名可恢复。
        # value 只包装 lora_a/lora_b，base weight/bias 仍由冻结主干参数 bucket 管理。
        lora_modules[module_name.replace(".", "__")] = (
            _ResidentLoRAParameters(named_modules[module_name]))

    if lora_modules:
        # qwen_text_lora 下保存全部 LoRA 参数，不进入主干 safetensors store。
        # 外层 key 固定，内层 key 由原 module path 转换而来，便于保存和恢复 resident checkpoint。
        modules["qwen_text_lora"] = torch.nn.ModuleDict(lora_modules)

    # openpilot_like 历史视觉编码器和 bridge 默认参与生产训练。
    # memory_encoder 把历史帧压缩为 memory 向量，属于 GUI VLA 自有视觉参数。
    modules["memory_encoder"] = model.memory_encoder

    # memory_bridge 把 openpilot_like memory 投影到 Qwen hidden token 空间，也属于必训 resident 参数。
    modules["memory_bridge"] = model.memory_bridge

    # qwen_visual 是原生视觉 tower；真实 Qwen-VL 模型存在时默认参与生产训练。
    modules["qwen_visual"] = model.qwen.model.visual

    # 至少需要一个模块，否则配置无效。
    if not modules:
        raise ValueError("At least one resident non-backbone module must be available")

    # ModuleDict 方便整体 to(device/dtype) 和 state_dict。
    # 后续 resident optimizer 通过参数名映射，把这些参数对齐到已有 CPU master store。
    return torch.nn.ModuleDict(modules)


def _resident_module_parameter_store_name(module_parameter_name: str) -> str:
    # qwen_input_embeddings 是 _build_resident_non_backbone_modules 中给 embedding 取的 resident key。
    if module_parameter_name.startswith("qwen_input_embeddings."):
        return "qwen.model.language_model.embed_tokens." + module_parameter_name.removeprefix(
            "qwen_input_embeddings.")

    # qwen_final_norm 对应完整模型中的 qwen.model.language_model.norm。
    if module_parameter_name.startswith("qwen_final_norm."):
        return "qwen.model.language_model.norm." + module_parameter_name.removeprefix("qwen_final_norm.")

    # qwen_lm_head 对应完整模型中的 qwen.lm_head。
    if module_parameter_name.startswith("qwen_lm_head."):
        return "qwen.lm_head." + module_parameter_name.removeprefix("qwen_lm_head.")

    # qwen_visual 对应完整模型中的 qwen.model.visual。
    if module_parameter_name.startswith("qwen_visual."):
        return "qwen.model.visual." + module_parameter_name.removeprefix("qwen_visual.")

    # qwen_text_lora 的内层 key 把原模块路径中的点替换成双下划线；这里恢复为完整模型参数名。
    if module_parameter_name.startswith("qwen_text_lora."):
        lora_name = module_parameter_name.removeprefix("qwen_text_lora.")
        encoded_module_name, parameter_leaf = lora_name.rsplit(".", 1)
        return f"{encoded_module_name.replace('__', '.')}.{parameter_leaf}"

    # memory_encoder/memory_bridge 等 GUI 自有模块在 ModuleDict 和完整模型中使用同一参数名前缀。
    return module_parameter_name


def _prepare_resident_non_backbone_training(
        model: GuiVLAModel,
        *,
        device: torch.device,
        dtype: torch.dtype,
        learning_rate: float,
        parameter_store: CpuMasterParameterStore,
) -> tuple[torch.nn.ModuleDict, CpuResidentNonBackboneOptimizer]:
    # ---------------- 确认非主干参数已经加载完毕 ------------------

    # qwen_text_modules 保存 Qwen 文本侧非主干模块。
    qwen_text_modules = _resident_qwen_text_modules(model)

    # Qwen 文本非主干已是必训集合，已选择模块不能仍在 meta 上。
    for _, module in qwen_text_modules:
        # meta 参数说明 non_backbone materialize 没有完成。
        if _module_has_meta_parameters(module):
            # 不能为 meta 参数构造 CPU master 或优化器。
            raise RuntimeError("Qwen text non-backbone modules must be materialized before resident training")

    # openpilot_like 视觉模块属于常驻非主干训练集合，必须已经 materialize。
    if (_module_has_meta_parameters(model.memory_encoder)
            or _module_has_meta_parameters(model.memory_bridge)):
        raise RuntimeError("GUI visual modules must be materialized before resident non-backbone training")

    # qwen_visual 是 Qwen 原生视觉 tower，属于必训非主干集合，必须已经 materialize。
    qwen_visual = model.qwen.model.visual

    if _module_has_meta_parameters(qwen_visual):
        raise RuntimeError("Qwen native visual module must be materialized before resident non-backbone training")

    # LoRA adapter 参数必须是已 materialize 的 resident 参数，不能留在 meta。
    for module_name in iter_lora_module_names(model):
        module = dict(model.named_modules())[module_name]

        if module.lora_a.is_meta or module.lora_b.is_meta:
            raise RuntimeError(f"Qwen LoRA module must be materialized before resident training: {module_name}")

    # --------------------- 构造训练module --------------------------

    # 构造需要 resident 训练的模块集合。
    resident_non_backbone_modules = _build_resident_non_backbone_modules(model)

    # 常驻集合统一迁移到训练设备；已由 non_backbone loader materialize 的模块通常是 no-op。
    # LoRA adapter 不经过 non_backbone safetensors loader，因此仍需要在这里随 ModuleDict 迁移。
    resident_non_backbone_modules.to(device=device, dtype=dtype)

    # requires_grad 应由 set_trainability_for_lora_resident_training 和参数构造阶段提前确定。
    # 这里只校验，不再次覆盖，避免隐藏训练参数分组错误。
    for name, parameter in resident_non_backbone_modules.named_parameters():
        if not parameter.requires_grad:
            raise RuntimeError(f"Resident training parameter is frozen unexpectedly: {name}")

    # ------------------- 构建优化器 --------------------------------

    # 使用 CPU AdamW 管理 resident 非主干参数更新。
    optimizer = CpuResidentNonBackboneOptimizer(
        resident_non_backbone_modules,
        learning_rate=learning_rate,
        parameter_store=parameter_store,
    )

    # 初始化后清空梯度。
    optimizer.zero_grad(set_to_none=True)

    # 返回模块集合和对应 CPU optimizer。
    return resident_non_backbone_modules, optimizer


class _RoutedExpertQATMaterializeHook:
    def __init__(self, config: W4A16QATConfig = W4A16QATConfig()) -> None:
        # config 控制 W4A16 fake quant 的量化参数。
        self.config = config

        # quantized_tensors 累计已量化张量数。
        self.quantized_tensors = 0

        # quantized_params 累计已量化参数元素数。
        self.quantized_params = 0

        # calls 统计 hook 被调用次数。
        self.calls = 0

    def __call__(self, model: torch.nn.Module, window: LayerWindow, names: tuple[str, ...]) -> None:
        # window 当前未使用，hook 只依赖 materialized 参数名。
        del window

        # 对 routed expert 参数原地 fake quant。
        summary = fake_quantize_routed_expert_parameters_inplace_(model, names, self.config)

        # 累计调用次数。
        self.calls += 1

        # 累计量化张量数。
        self.quantized_tensors += summary.quantized_tensors

        # 累计量化参数元素数。
        self.quantized_params += summary.quantized_params


def _build_routed_expert_qat_post_materialize_hook(
        config: W4A16QATConfig = W4A16QATConfig(),
) -> _RoutedExpertQATMaterializeHook:
    # 返回可传给 resident manager 的 materialize 后处理 hook。
    return _RoutedExpertQATMaterializeHook(config)


def _resident_parameter_count(module: torch.nn.Module | None) -> int:
    # 没有 resident 模块时参数量为 0。
    if module is None:
        return 0
    # 累计模块内所有参数元素数。
    return sum(parameter.numel() for parameter in module.parameters())


def _load_resident_module_state(
        module: torch.nn.Module,
        state: dict[str, Any],
) -> None:
    # module_state 是 resident 模块权重 state_dict。
    module_state = state.get("module_state")
    # 没有模块权重时保持当前权重。
    if module_state is None:
        return
    # checkpoint 格式必须是 dict。
    if not isinstance(module_state, dict):
        raise ValueError("resident_training_state must contain a module_state dictionary")
    # 加载 resident 模块权重；旧 checkpoint 可能没有新增 LoRA 键，缺失时保留初始化。
    module.load_state_dict(module_state, strict=False)


def _load_resident_training_state(
        module: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        state: dict[str, Any],
) -> None:
    # module_state 保存 resident 模块参数。
    module_state = state.get("module_state")
    # optimizer_state 保存 resident optimizer 状态。
    optimizer_state = state.get("optimizer_state")
    # 两者都不存在时没有可恢复内容。
    if module_state is None and optimizer_state is None:
        return
    # 先恢复模块权重。
    _load_resident_module_state(module, state)
    # optimizer_state 可选。
    if optimizer_state is not None:
        # optimizer_state 必须是字典格式。
        if not isinstance(optimizer_state, dict):
            raise ValueError("resident_training_state optimizer_state must be a dictionary when provided")
        # 恢复 resident optimizer 状态。
        optimizer.load_state_dict(optimizer_state)


def _store_resident_training_state(
        module: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        state: dict[str, Any],
) -> None:
    # 当前生产 resume 只从全量模型权重恢复，不把 CPU AdamW 动量写入固定步 checkpoint。
    del optimizer
    # module_state 统一转 CPU，避免 checkpoint 引用 GPU 张量。
    state["module_state"] = _nested_to_cpu(module.state_dict())
    # 清理旧运行可能遗留的 optimizer_state，避免固定步保存时复制完整 AdamW 动量。
    state.pop("optimizer_state", None)
    # parameter_names 记录 resident 参数名，便于诊断 checkpoint。
    state["parameter_names"] = tuple(name for name, _ in module.named_parameters())
    # parameter_count 记录 resident 参数总量。
    state["parameter_count"] = _resident_parameter_count(module)


def _nested_to_cpu(value: object) -> object:
    # Tensor 需要 detach、搬到 CPU 并 clone，避免 checkpoint 持有训练图。
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu").clone()
    # dict 递归处理每个值。
    if isinstance(value, dict):
        return {key: _nested_to_cpu(item) for key, item in value.items()}
    # list 递归处理每个元素。
    if isinstance(value, list):
        return [_nested_to_cpu(item) for item in value]
    # tuple 递归处理每个元素并保持 tuple 类型。
    if isinstance(value, tuple):
        return tuple(_nested_to_cpu(item) for item in value)
    # 标量或字符串等对象原样返回。
    return value


def _optimizer_state_tensor_count(optimizer: Any | None) -> int:
    # 没有 optimizer 时状态张量数为 0。
    if optimizer is None:
        return 0
    # 自定义 optimizer 可以直接暴露 state_tensor_count。
    state_tensor_count = getattr(optimizer, "state_tensor_count", None)
    # 优先使用直接属性，避免展开大 state_dict。
    if state_tensor_count is not None:
        return int(state_tensor_count)
    # 回退到 torch optimizer state_dict 递归统计。
    return _nested_tensor_count(optimizer.state_dict()["state"])


def _optimizer_state_numel(optimizer: Any | None) -> int:
    # 没有 optimizer 时状态元素数为 0。
    if optimizer is None:
        return 0
    # 自定义 optimizer 可以直接暴露 state_numel。
    state_numel = getattr(optimizer, "state_numel", None)
    # 优先使用直接属性。
    if state_numel is not None:
        return int(state_numel)
    # 回退到 state_dict 递归统计。
    return _nested_numel(optimizer.state_dict()["state"])


def _nested_tensor_count(value: object) -> int:
    # 单个 tensor 计数为 1。
    if isinstance(value, torch.Tensor):
        return 1
    # dict 递归累加 value。
    if isinstance(value, dict):
        return sum(_nested_tensor_count(item) for item in value.values())
    # list/tuple 递归累加元素。
    if isinstance(value, (list, tuple)):
        return sum(_nested_tensor_count(item) for item in value)
    # 非 tensor 容器外对象不计数。
    return 0


def _nested_numel(value: object) -> int:
    # 单个 tensor 返回元素数。
    if isinstance(value, torch.Tensor):
        return value.numel()
    # dict 递归累加 value 元素数。
    if isinstance(value, dict):
        return sum(_nested_numel(item) for item in value.values())
    # list/tuple 递归累加元素数。
    if isinstance(value, (list, tuple)):
        return sum(_nested_numel(item) for item in value)
    # 非 tensor 对象元素数为 0。
    return 0


def _masked_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = -100) -> torch.Tensor:
    # 兼容旧测试和内部调用名；实际 loss 语义统一收敛到项目内 Qwen causal LM helper。
    return qwen_causal_lm_loss(logits, labels, ignore_index=ignore_index)


def _masked_causal_lm_loss_from_hidden(
        hidden_states: torch.Tensor,
        lm_head: torch.nn.Module,
        labels: torch.Tensor,
        *,
        ignore_index: int = -100,
        require_fused: bool = False,
) -> torch.Tensor:
    # hidden_states 必须是 [B, T, hidden]。
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [batch, seq, hidden]")
    # labels 必须是 [B, T]。
    if labels.ndim != 2:
        raise ValueError("labels must have shape [batch, seq]")
    # hidden_states 和 labels 的 B/T 维必须一致。
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError("hidden_states and labels must share batch and sequence dimensions")
    # causal shift 至少需要两个 token。
    if hidden_states.shape[1] <= 1:
        raise ValueError("sequence length must be greater than 1")

    # shifted_hidden 形状为 [B, T-1, hidden]。
    shifted_hidden = hidden_states[:, :-1, :]
    # shifted_labels 形状为 [B, T-1]。
    shifted_labels = labels[:, 1:]
    # supervised_mask 标记真正参与 loss 的位置。
    supervised_mask = shifted_labels != ignore_index
    # 必须至少有一个监督位置。
    if not torch.any(supervised_mask):
        raise ValueError("labels contain no supervised token after causal shift")
    # supervised_hidden 形状为 [N, hidden]，N 是监督 token 数。
    supervised_hidden = shifted_hidden[supervised_mask].contiguous()
    # supervised_labels 形状为 [N]。
    supervised_labels = shifted_labels[supervised_mask].contiguous()
    # hidden 中不能包含 NaN/Inf。
    if not bool(torch.isfinite(supervised_hidden.detach()).all().item()):
        raise RuntimeError("Non-finite supervised hidden states before Qwen fused loss")
    # lm_head.weight 是 fused CE 直接使用的分类矩阵。
    weight = lm_head.weight
    # vocab_size 是输出词表大小。
    vocab_size = int(weight.shape[0])
    # min_label 用于检查标签下界。
    min_label = int(supervised_labels.detach().amin().cpu())
    # max_label 用于检查标签上界。
    max_label = int(supervised_labels.detach().amax().cpu())
    # 标签必须落在词表范围内。
    if min_label < 0 or max_label >= vocab_size:
        raise RuntimeError(
            f"Supervised label outside lm_head vocab: min={min_label} max={max_label} vocab={vocab_size}")
    # 当前 fused 路径要求 lm_head 无 bias。
    bias = lm_head.bias
    # 有 bias 时 logits 语义不匹配。
    if bias is not None:
        raise RuntimeError("Fused linear cross entropy path requires a bias-free lm_head")
    # CUDA 训练强制使用 Liger fused linear CE，避免完整 logits 峰值显存。
    if supervised_hidden.device.type == "cuda":
        return _liger_fused_linear_cross_entropy(
            weight,
            supervised_hidden,
            supervised_labels,
            ignore_index=ignore_index,
        )
    # 调用方要求 fused 时，CPU fallback 不允许静默发生。
    if require_fused:
        raise RuntimeError("Fused linear cross entropy requires CUDA tensors")
    # CPU 测试路径构造 logits，形状为 [N, vocab]。
    logits = lm_head(supervised_hidden)
    # 返回监督 token 平均交叉熵。
    return F.cross_entropy(logits, supervised_labels, ignore_index=ignore_index)


def _liger_fused_linear_cross_entropy(
        weight: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int,
) -> torch.Tensor:
    # Liger import 放在函数内，避免 CPU 单测强依赖 CUDA 扩展。
    try:
        # Liger 内部需要 torch.distributed.tensor 符号存在。
        import torch.distributed.tensor  # noqa: F401
        # Liger fused linear CE 将 matmul、softmax 和 CE 合并。
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    except ImportError as exc:
        # 生产 CUDA 训练不允许 fallback 到慢速完整 logits。
        raise RuntimeError("liger_kernel fused linear cross entropy is required for CUDA training") from exc
    # loss_fn 使用 fp32 accumulator 保持数值稳定。
    loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index, reduction="mean", accum_dtype=torch.float32)
    # 输入 weight [vocab, hidden]、hidden_states [N, hidden]、labels [N]。
    return loss_fn(weight, hidden_states, labels)


class _NullContext:
    def __enter__(self):
        # 作为无操作 context manager 兼容 with 语法。
        return None

    def __exit__(self, exc_type, exc, tb) -> None:
        # 返回 None 表示异常不被吞掉。
        return None


def _resolve_device(device: torch.device | str) -> torch.device:
    # 规范化调用方传入的 device。
    resolved = torch.device(device)
    # CUDA 不可用时立即报错。
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")

    # CUDA 路径确保 Triton allocator 已安装。
    if resolved.type == "cuda":
        ensure_triton_allocator_for_cuda(resolved)

    # 返回可用 device。
    return resolved


def _cuda_peak_allocated_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA allocated 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch allocator 记录的峰值 allocated 字节数。
    return int(torch.cuda.max_memory_allocated(device))


def _cuda_allocated_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA allocated 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch allocator 当前 allocated 字节数。
    return int(torch.cuda.memory_allocated(device))


def _cuda_peak_reserved_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA reserved 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch caching allocator 历史峰值 reserved 字节数。
    return int(torch.cuda.max_memory_reserved(device))


def _cuda_reserved_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA reserved 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch caching allocator 当前 reserved 字节数。
    return int(torch.cuda.memory_reserved(device))


def _cuda_global_free_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有全局显存统计。
    if device.type != "cuda":
        return 0
    # 读取全局显存快照并返回 free 字节数。
    _used_bytes, free_bytes, _total_bytes = _cuda_global_memory_snapshot(device)
    return free_bytes


def _cuda_global_used_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有全局显存统计。
    if device.type != "cuda":
        return 0
    # 读取全局显存快照并返回 used 字节数。
    used_bytes, _free_bytes, _total_bytes = _cuda_global_memory_snapshot(device)
    return used_bytes


def _cuda_process_used_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有进程显存统计。
    if device.type != "cuda":
        return 0
    # 优先使用 NVML 当前进程 usedGpuMemory。
    try:
        return _cuda_process_used_bytes_from_nvml(device)
    except RuntimeError as exc:
        # Windows 某些驱动不暴露 usedGpuMemory，退回 PDH Dedicated Usage。
        if os.name == "nt" and "usedGpuMemory" in str(exc):
            return _windows_gpu_process_dedicated_used_bytes(os.getpid())
        # 其他错误不能吞掉。
        raise


def _cuda_process_used_bytes_from_nvml(device: torch.device) -> int:
    # 确保 pynvml 已初始化。
    pynvml = _ensure_pynvml()
    # handle 对应当前 torch CUDA device。
    handle = _nvml_handle_for_torch_device(pynvml, device)
    # current_pid 是当前训练进程 id。
    current_pid = os.getpid()
    # matched 标记 NVML 是否找到当前进程。
    matched = False
    # used_values 收集 compute/graphics API 返回的当前进程显存。
    used_values: list[int] = []
    # 遍历 NVML 返回的运行进程。
    for info in _nvml_running_processes(pynvml, handle):
        # 只关心当前训练进程。
        if int(getattr(info, "pid", -1)) != current_pid:
            continue
        # 已匹配当前进程。
        matched = True
        # used 是 NVML 报告的该进程显存字节数。
        used = getattr(info, "usedGpuMemory", None)
        # unavailable 是 NVML 对不可用值的哨兵。
        unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
        # 当前进程显存不可用时显式报错，由上层决定 Windows fallback。
        if used is None or (unavailable is not None and used == unavailable) or int(used) < 0:
            raise RuntimeError("NVML did not expose usedGpuMemory for the current training process")
        # 保存有效 used 字节数。
        used_values.append(int(used))
    # NVML 没有当前进程时按 0 处理。
    if not matched:
        return 0
    # 同时查到 compute/graphics 时取最大值，避免双计数。
    return max(used_values)


def _windows_gpu_process_dedicated_used_bytes(pid: int) -> int:
    # 使用全局 PDH counter，避免每次采样重复创建 query。
    global _WINDOWS_GPU_PROCESS_COUNTER
    # PDH counter 不是线程安全对象，创建和访问都加锁。
    with _WINDOWS_GPU_PROCESS_COUNTER_LOCK:
        # 首次使用时创建 Windows GPU Process Memory counter。
        if _WINDOWS_GPU_PROCESS_COUNTER is None:
            _WINDOWS_GPU_PROCESS_COUNTER = _WindowsGpuProcessMemoryCounter()
        # 返回指定 pid 的 Dedicated Usage 字节数。
        return _WINDOWS_GPU_PROCESS_COUNTER.dedicated_used_bytes(pid)


class _PdhCounterValueUnion(ctypes.Union):
    # PDH formatted counter 的 union 值布局。
    _fields_ = [
        ("longValue", ctypes.c_long),
        ("doubleValue", ctypes.c_double),
        ("largeValue", ctypes.c_longlong),
        ("AnsiStringValue", ctypes.c_char_p),
        ("WideStringValue", ctypes.c_wchar_p),
    ]


class _PdhFmtCounterValue(ctypes.Structure):
    # PDH formatted counter 的状态和值。
    _fields_ = [
        ("CStatus", ctypes.c_ulong),
        ("Value", _PdhCounterValueUnion),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    # PDH counter array 的单项结构，包含实例名和值。
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PdhFmtCounterValue),
    ]


class _WindowsGpuProcessMemoryCounter:
    # PDH 成功状态码。
    _ERROR_SUCCESS = 0x00000000
    # 第一次查询 array 时 PDH 会返回需要更多 buffer。
    _PDH_MORE_DATA = 0x800007D2
    # 以 large integer 读取 Dedicated Usage。
    _PDH_FMT_LARGE = 0x00000400

    def __init__(self) -> None:
        # 该 fallback 只在 Windows 可用。
        if os.name != "nt":
            raise RuntimeError("Windows GPU process memory counter is only available on Windows")
        # 加载 Windows PDH 动态库。
        self._pdh = ctypes.WinDLL("pdh.dll")
        # _query 保存 PDH query handle。
        self._query = ctypes.c_void_p()
        # _counter 保存 GPU Process Memory counter handle。
        self._counter = ctypes.c_void_p()
        # 声明 PdhOpenQueryW 参数类型。
        self._pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        # 声明 PdhOpenQueryW 返回值类型。
        self._pdh.PdhOpenQueryW.restype = ctypes.c_ulong
        # 声明 PdhAddEnglishCounterW 参数类型。
        self._pdh.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        # 声明 PdhAddEnglishCounterW 返回值类型。
        self._pdh.PdhAddEnglishCounterW.restype = ctypes.c_ulong
        # 声明 PdhCollectQueryData 参数类型。
        self._pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        # 声明 PdhCollectQueryData 返回值类型。
        self._pdh.PdhCollectQueryData.restype = ctypes.c_ulong
        # 声明 PdhGetFormattedCounterArrayW 参数类型。
        self._pdh.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_void_p,
        ]
        # 声明 PdhGetFormattedCounterArrayW 返回值类型。
        self._pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_ulong
        # 声明 PdhCloseQuery 参数类型。
        self._pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        # 声明 PdhCloseQuery 返回值类型。
        self._pdh.PdhCloseQuery.restype = ctypes.c_ulong
        # 打开 PDH query。
        self._check(self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)), "PdhOpenQueryW")
        # 添加 GPU Process Memory\Dedicated Usage counter。
        try:
            self._check(
                self._pdh.PdhAddEnglishCounterW(
                    self._query,
                    r"\GPU Process Memory(*)\Dedicated Usage",
                    0,
                    ctypes.byref(self._counter),
                ),
                "PdhAddEnglishCounterW",
            )
        except BaseException:
            # 添加 counter 失败时关闭已打开的 query。
            self.close()
            raise

    def dedicated_used_bytes(self, pid: int) -> int:
        # 先采集一次 query 数据。
        status = self._pdh.PdhCollectQueryData(self._query)
        # 采集失败则抛出 PDH 错误。
        if status != self._ERROR_SUCCESS:
            self._check(status, "PdhCollectQueryData")
        # buffer_size 接收所需字节数。
        buffer_size = ctypes.c_ulong(0)
        # item_count 接收 counter item 数量。
        item_count = ctypes.c_ulong(0)
        # 第一次调用只查询所需 buffer 大小。
        status = self._pdh.PdhGetFormattedCounterArrayW(
            self._counter,
            self._PDH_FMT_LARGE,
            ctypes.byref(buffer_size),
            ctypes.byref(item_count),
            None,
        )
        # 正常情况下应返回 PDH_MORE_DATA。
        if status != self._PDH_MORE_DATA:
            self._check(status, "PdhGetFormattedCounterArrayW(size)")
        # 按 PDH 返回的大小分配原始 buffer。
        raw_buffer = ctypes.create_string_buffer(buffer_size.value)
        # 将 buffer 解释为 counter item 数组。
        items = ctypes.cast(raw_buffer, ctypes.POINTER(_PdhFmtCounterValueItemW))
        # 第二次调用读取实际数据。
        self._check(
            self._pdh.PdhGetFormattedCounterArrayW(
                self._counter,
                self._PDH_FMT_LARGE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                ctypes.cast(items, ctypes.c_void_p),
            ),
            "PdhGetFormattedCounterArrayW(data)",
        )
        # PDH GPU process 实例名形如 pid_1234_luid_...。
        prefix = f"pid_{int(pid)}_"
        # total 累计该 pid 所有实例的 dedicated usage。
        total = 0
        # matched 标记是否找到该 pid。
        matched = False
        # 遍历 PDH 返回的 item。
        for index in range(int(item_count.value)):
            # item 是当前 counter 实例。
            item = items[index]
            # name 是实例名。
            name = item.szName or ""
            # 只匹配目标 pid。
            if not name.startswith(prefix):
                continue
            # 已找到目标 pid。
            matched = True
            # 单项状态不成功时跳过。
            if item.FmtValue.CStatus != self._ERROR_SUCCESS:
                continue
            # Dedicated Usage 是 largeValue 字节数。
            total += max(0, int(item.FmtValue.Value.largeValue))
        # 没找到目标 pid 时返回 0。
        if not matched:
            return 0
        # 返回该 pid 的进程显存占用。
        return total

    def close(self) -> None:
        # query handle 存在时关闭。
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            # 清空 handle，避免重复关闭。
            self._query = ctypes.c_void_p()

    def _check(self, status: int, api: str) -> None:
        # PDH 返回非成功状态时抛出十六进制错误码。
        if int(status) != self._ERROR_SUCCESS:
            raise RuntimeError(f"{api} failed with PDH status 0x{int(status) & 0xFFFFFFFF:08X}")


def _ensure_pynvml() -> Any:
    # _NVML_MODULE 是进程级 pynvml 模块缓存。
    global _NVML_MODULE
    # 已初始化时直接返回缓存。
    if _NVML_MODULE is not None:
        return _NVML_MODULE
    # 初始化 pynvml 需要加锁，避免并发 nvmlInit。
    with _NVML_LOCK:
        # 进入锁后再次检查缓存。
        if _NVML_MODULE is not None:
            return _NVML_MODULE
        # 延迟导入 pynvml，非 CUDA/非 profile 路径不强依赖。
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError as exc:
            # 生产显存 profile 需要 nvidia-ml-py。
            raise RuntimeError(
                "Current-process GPU memory metrics require nvidia-ml-py; install requirements-win.txt before training"
            ) from exc
        # 初始化 NVML 运行时。
        pynvml.nvmlInit()
        # 缓存模块对象。
        _NVML_MODULE = pynvml
        # 返回初始化后的模块。
        return pynvml


def _nvml_handle_for_torch_device(pynvml: Any, device: torch.device) -> Any:
    # index 使用显式 device index，否则使用 torch 当前 CUDA device。
    index = int(device.index if device.index is not None else torch.cuda.current_device())
    # 返回 NVML device handle。
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def _nvml_running_processes(pynvml: Any, handle: Any) -> tuple[Any, ...]:
    # processes 收集 compute 和 graphics 两类运行进程。
    processes: list[Any] = []
    # supported 表示至少有一个 NVML API 能成功返回。
    supported = False
    # 不同驱动版本支持的 running-process API 名称不同。
    for function_name in (
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses_v3",
            "nvmlDeviceGetGraphicsRunningProcesses_v2",
            "nvmlDeviceGetGraphicsRunningProcesses",
    ):
        # 获取当前 API 函数。
        function = getattr(pynvml, function_name, None)
        # 该 pynvml 版本没有这个函数时跳过。
        if function is None:
            continue
        # 调用 API 并收集进程列表。
        try:
            processes.extend(tuple(function(handle)))
            supported = True
        # 设备或驱动不支持该 API 时尝试下一个。
        except pynvml.NVMLError_NotSupported:
            continue
        # 权限不足时尝试下一个 API。
        except pynvml.NVMLError_NoPermission:
            continue
    # 没有任何 API 成功时显式报错。
    if not supported:
        raise RuntimeError("NVML does not expose running-process GPU memory on this device")
    # 返回所有可见运行进程。
    return tuple(processes)


def _cuda_global_memory_snapshot(device: torch.device) -> tuple[int, int, int]:
    # 非 CUDA 设备返回三元零。
    if device.type != "cuda":
        return 0, 0, 0
    # mem_get_info 返回当前 device 的 free/total 字节数。
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    # free 是全局空闲显存。
    free = int(free_bytes)
    # total 是全局总显存。
    total = int(total_bytes)
    # used 按 total-free 计算，包含其他进程占用。
    return total - free, free, total
