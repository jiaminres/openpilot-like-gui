from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.async_pipeline import CudaReadyEvent, LayerParameterTransferPool, LayerParameterTransferResult, \
    ReadyEvent
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.safetensors_manifest import (
    LayerWindowLoadPlan,
    SafetensorsModelManifest,
    build_safetensors_manifest,
    load_cpu_master_store_from_safetensors,
)
from guipilot.training.schedule import LayerWindow, TrainingScheduleConfig

LOG = logging.getLogger("guipilot.training")
WindowStoreFactory = Callable[[LayerWindow], tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]]
PostMaterializeHook = Callable[[nn.Module, LayerWindow, tuple[str, ...]], None]


@dataclass(frozen=True, slots=True)
class ResidentWindowStats:
    # window_index 是 schedule 中的窗口编号。
    window_index: int
    # layer_indices 是该窗口覆盖的主干层号。
    layer_indices: tuple[int, ...]
    # names 是该窗口 materialize 的参数名。
    names: tuple[str, ...]
    # tensor_count 是已 materialize 的参数张量数量。
    tensor_count: int
    # total_params 是已 materialize 的参数元素数。
    total_params: int
    # load_seconds 是从 safetensors/override store 加载 CPU master 的耗时。
    load_seconds: float
    # materialize_seconds 是 CPU master -> 模型设备的耗时。
    materialize_seconds: float
    # sync_seconds 是模型设备参数同步回 CPU master 的耗时。
    sync_seconds: float = 0.0
    # evict_seconds 是模型参数替换回 meta 并释放驻留的耗时。
    evict_seconds: float = 0.0


@dataclass(slots=True)
class ActiveResidentWindow:
    # window 是当前驻留的 layer window 元数据。
    window: LayerWindow
    # store 是该窗口的 CPU master 参数存储。
    store: CpuMasterParameterStore
    # plan 是 safetensors 加载计划，override store 场景可为空。
    plan: LayerWindowLoadPlan | None
    # stats 保存当前窗口的加载、驻留、同步和释放统计。
    stats: ResidentWindowStats
    # transfer_pool 是 H2D 参数 slot pool；冻结主干生产路径必须通过 slot pool 绑定参数 view。
    transfer_pool: LayerParameterTransferPool
    # transfer_results 记录本窗口每层 H2D 的 ready event 和 slot 信息。
    transfer_results: tuple[LayerParameterTransferResult, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        # 参数名直接来自 CPU master store。
        return self.store.names


def _cuda_memory_debug_fields(device: torch.device) -> str:
    # 非 CUDA 设备没有 CUDA 显存调试字段。
    if device.type != "cuda":
        # 返回空字符串，便于拼接错误消息。
        return ""
    # mem_get_info 返回当前设备全局空闲/总显存。
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    # allocated 是 PyTorch 当前分配字节。
    allocated = int(torch.cuda.memory_allocated(device))
    # reserved 是 PyTorch caching allocator 当前保留字节。
    reserved = int(torch.cuda.memory_reserved(device))
    # peak_allocated 是 PyTorch 记录的峰值已分配字节。
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    # peak_reserved 是 PyTorch 记录的峰值保留字节。
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    # used 是从驱动口径估算的设备总占用，包含非 PyTorch 占用。
    used = int(total_bytes) - int(free_bytes)
    # 返回拼接好的调试字段。
    return (
        f" cuda_allocated={allocated}"
        f" cuda_reserved={reserved}"
        f" cuda_peak_allocated={peak_allocated}"
        f" cuda_peak_reserved={peak_reserved}"
        f" cuda_global_used={used}"
        f" cuda_global_free={int(free_bytes)}"
        f" cuda_global_total={int(total_bytes)}"
    )


def _bucket_live_trace_enabled() -> bool:
    # 只在显式开发诊断时打印 bucket 调度，避免生产训练刷屏。
    return os.environ.get("GUIPILOT_TRAIN_BUCKET_LIVE") == "1"


def _bucket_live_trace(message: str) -> None:
    # bucket trace 用于定位 H2D/slot/event 阻塞点。
    if _bucket_live_trace_enabled():
        LOG.debug("Bucket 实时调度 | %s", message)


class LayerWindowResidentManager:
    """管理单个主干 layer window 的 materialize/sync/evict 生命周期。"""

    def __init__(
            self,
            model: nn.Module,
            schedule: TrainingScheduleConfig,
            store_factory: WindowStoreFactory,
            *,
            device: torch.device | str = "cuda",
            dtype: torch.dtype = torch.bfloat16,
            non_blocking: bool = True,
            post_materialize: PostMaterializeHook | None = None,
            parameter_transfer_pool: LayerParameterTransferPool | None = None,
    ) -> None:
        # schedule 定义窗口大小、层数和轮转策略。
        schedule.validate()
        # model 是将被 materialize/evict 参数的 Qwen 模型。
        self.model = model
        # 保存训练窗口调度配置。
        self.schedule = schedule
        # store_factory 根据 LayerWindow 构造 CPU master store。
        self.store_factory = store_factory
        # device 是参数 materialize 目标设备。
        self.device = _resolve_device(device)
        # dtype 是 materialize 到模型设备的参数 dtype。
        self.dtype = dtype
        # non_blocking 只保留给 sync_from_model 等通用接口；冻结主干 H2D 必走 transfer pool。
        self.non_blocking = non_blocking
        # post_materialize 可在参数加载后执行 QAT 等处理。
        self.post_materialize = post_materialize
        # parameter_transfer_pool 是可复用的外部 H2D slot pool。
        self.parameter_transfer_pool = parameter_transfer_pool
        # _active 保存当前唯一驻留窗口。
        self._active: ActiveResidentWindow | None = None

    @property
    def active(self) -> ActiveResidentWindow | None:
        # 返回当前驻留窗口；没有驻留时为 None。
        return self._active

    def ensure_layer_resident(self, layer_index: int) -> ActiveResidentWindow:
        # 遍历 schedule window，找到包含 layer_index 的窗口。
        for window in self.schedule.windows():
            # 当前 window 覆盖目标层时进入。
            if layer_index in window.layer_indices:
                # 如果当前 active 已经包含该层，直接复用。
                if self._active is not None and layer_index in self._active.window.layer_indices:
                    # 返回已驻留窗口。
                    return self._active
                # 否则 materialize 目标窗口。
                return self.materialize_window(window.index)
        # 未找到说明 layer_index 越界。
        raise ValueError(f"layer_index must be in [0, {self.schedule.num_layers - 1}]")

    def materialize_window(self, window_index: int, *, evict_existing: bool = True) -> ActiveResidentWindow:
        # windows 是当前 schedule 的全部窗口。
        windows = self.schedule.windows()
        # window_index 必须落在窗口范围内。
        if window_index < 0 or window_index >= len(windows):
            # 指出合法窗口范围。
            raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")
        # 单窗口 manager 同时只能有一个 active。
        if self._active is not None:
            # 同一个窗口重复 materialize 时直接返回。
            if self._active.window.index == window_index:
                # 避免重复加载同一批参数。
                return self._active
            # 不允许自动 evict 时，切换窗口直接报错。
            if not evict_existing:
                # 调用方必须先显式 evict。
                raise RuntimeError(f"Window {self._active.window.index} is already resident")
            # 自动 evict 当前窗口后再加载新窗口。
            self.evict_active()

        # window 是要 materialize 的目标窗口。
        window = windows[window_index]
        # load_started 统计 CPU master 加载耗时。
        load_started = perf_counter()
        # store/plan 来自 safetensors 或 override store。
        store, plan = self.store_factory(window)
        # load_seconds 是 CPU master store 构造耗时。
        load_seconds = perf_counter() - load_started

        # materialize_started 统计参数进设备的耗时。
        materialize_started = perf_counter()
        # transfer_pool 保存本窗口使用的 H2D slot pool。
        transfer_pool: LayerParameterTransferPool | None = None
        # transfer_results 保存本窗口每层 H2D 结果。
        transfer_results: tuple[LayerParameterTransferResult, ...] = ()
        # _load_store_with_transfer_slots 会把冻结主干 bucket 装入 GPU/CPU slot 并绑定模型参数 view。
        transfer_pool, transfer_results = _load_store_with_transfer_slots(
            self.model,
            store,
            window,
            device=self.device,
            transfer_pool=self.parameter_transfer_pool,
        )
        # post_materialize 钩子在参数进入模型设备后执行。
        if self.post_materialize is not None:
            # 钩子可对当前 window 的工作副本做量化/修补。
            self.post_materialize(self.model, window, store.names)
        # materialize_seconds 是 materialize 阶段耗时。
        materialize_seconds = perf_counter() - materialize_started

        # materialized 统计当前模型中实际非 meta 的参数数量。
        materialized = _count_materialized_parameters(self.model, store.names)
        # 所有目标参数都必须成功 materialize。
        if materialized.tensor_count != len(store.names):
            # 数量不一致说明某些参数仍在 meta 或替换失败。
            raise RuntimeError(
                f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

        # stats 记录本次窗口驻留统计。
        stats = ResidentWindowStats(
            window_index=window.index,
            layer_indices=window.layer_indices,
            names=store.names,
            tensor_count=materialized.tensor_count,
            total_params=materialized.total_params,
            load_seconds=load_seconds,
            materialize_seconds=materialize_seconds,
        )
        # ActiveResidentWindow 保存 store、stats 和可选 transfer slot 信息。
        self._active = ActiveResidentWindow(
            window=window,
            store=store,
            plan=plan,
            stats=stats,
            transfer_pool=transfer_pool,
            transfer_results=transfer_results,
        )
        # 返回当前 active。
        return self._active

    def sync_active_to_cpu(self) -> ResidentWindowStats:
        # 必须存在 active 窗口才能同步。
        if self._active is None:
            # 没有 active 时调用是调度错误。
            raise RuntimeError("No active resident window to sync")
        # started 统计 D2H/CPU 同步耗时。
        started = perf_counter()
        # sync_from_model 将模型工作副本参数写回 CPU master store。
        self._active.store.sync_from_model(self.model, self._active.names, non_blocking=self.non_blocking)
        # CUDA 路径同步设备，确保 CPU master 已经完成更新。
        if self.device.type == "cuda":
            # 等待所有 copy 完成。
            torch.cuda.synchronize(self.device)
        # sync_seconds 是同步耗时。
        sync_seconds = perf_counter() - started
        # 更新 active.stats 中的 sync_seconds。
        self._active.stats = _replace_stats(self._active.stats, sync_seconds=sync_seconds)
        # 返回更新后的 stats。
        return self._active.stats

    def evict_active(self) -> ResidentWindowStats | None:
        # 没有 active 时无需 evict。
        if self._active is None:
            # 返回 None 表示没有释放任何窗口。
            return None

        # active 保存待释放窗口。
        active = self._active
        # started 统计 evict 耗时。
        started = perf_counter()
        # evict_from_model 把模型参数替换回 meta，释放真实 storage 引用。
        active.store.evict_from_model(self.model, active.names)
        # 如果参数来自 transfer slot，在当前 CUDA stream 记录 reuse event。
        reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
        # 非 transfer slot 或没有 event 时，同步当前 stream 确认 evict 安全。
        if self.device.type == "cuda" and reuse_ready_event is None:
            # 避免后续释放/复用时仍有 kernel 引用旧参数。
            torch.cuda.current_stream(self.device).synchronize()
        # evict_seconds 是释放耗时。
        evict_seconds = perf_counter() - started

        # evicted_count 统计已经回到 meta 的参数数量。
        evicted_count = _count_meta_parameters(self.model, active.names)
        # 所有目标参数都必须 evict 成 meta。
        if evicted_count != len(active.names):
            # 数量不一致说明仍有参数占用真实 storage。
            raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for window {active.window.index}")

        # 释放 transfer slot；如果有 reuse_ready_event，下一次复用前会等待。
        _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
        # 生成带 evict_seconds 的 stats。
        stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
        # 清空 active 指针。
        self._active = None
        # 删除局部 active 引用，帮助释放 store/slot result。
        del active
        # 返回释放统计。
        return stats

    def close(self) -> None:
        # close 等价于释放当前 active。
        self.evict_active()


class MultiLayerWindowResidentManager:
    """管理多个可同时驻留或预取的主干 layer windows。"""

    def __init__(
            self,
            model: nn.Module,
            schedule: TrainingScheduleConfig,
            store_factory: WindowStoreFactory,
            *,
            device: torch.device | str = "cuda",
            dtype: torch.dtype = torch.bfloat16,
            non_blocking: bool = True,
            post_materialize: PostMaterializeHook | None = None,
            parameter_transfer_pool: LayerParameterTransferPool | None = None,
    ) -> None:
        # schedule 定义所有 layer window。
        schedule.validate()

        # model 是被动态 materialize/evict 的模型。
        self.model = model

        # 保存窗口调度配置。
        self.schedule = schedule

        # store_factory 根据窗口构造 CPU master store。
        self.store_factory = store_factory

        # device 是 materialize 目标设备。
        self.device = _resolve_device(device)

        # dtype 是 materialize 到设备时使用的参数 dtype。
        self.dtype = dtype

        # non_blocking 只保留给 sync/evict 等通用接口；冻结主干 H2D 必走 transfer pool。
        self.non_blocking = non_blocking

        # post_materialize 是参数加载后的钩子。
        self.post_materialize = post_materialize

        # parameter_transfer_pool 是共享 H2D slot pool。
        self.parameter_transfer_pool = parameter_transfer_pool

        # _active 保存已经 ready 且可参与计算的窗口。
        self._active: dict[int, ActiveResidentWindow] = {}

        # _prefetched 保存 H2D 已发起但尚未 materialize 完成的窗口。
        self._prefetched: dict[int, ActiveResidentWindow] = {}

        # _expected_bytes_by_window 记录 active/prefetched 窗口预计驻留字节。
        self._expected_bytes_by_window: dict[int, int] = {}

    @property
    def active_windows(self) -> tuple[int, ...]:
        # 返回当前 active window index，按升序稳定输出。
        return tuple(sorted(self._active))

    @property
    def prefetched_windows(self) -> tuple[int, ...]:
        # 返回当前 prefetched window index，按升序稳定输出。
        return tuple(sorted(self._prefetched))

    @property
    def active(self) -> dict[int, ActiveResidentWindow]:
        # 返回 active dict 的浅拷贝，避免外部直接改内部状态。
        return dict(self._active)

    @property
    def prefetch_enabled(self) -> bool:
        # 只有提供共享 pool 时才能跨窗口预取；没有共享 pool 时 materialize 会创建临时 slot pool。
        return self.parameter_transfer_pool is not None

    @property
    def supports_lazy_parameter_buckets(self) -> bool:
        return self.parameter_transfer_pool is not None

    def lazy_parameter_window(
            self,
            window: LayerWindow,
    ) -> "_LazyParameterBucketWindow":
        if not self.supports_lazy_parameter_buckets:
            raise RuntimeError("Lazy parameter buckets require shared parameter transfer slots")
        return _LazyParameterBucketWindow(self, window)

    @property
    def free_parameter_transfer_slots(self) -> int:
        # 没有共享 pool 时视为 0，表示不能进行跨 bucket lazy prefetch。
        if self.parameter_transfer_pool is None:
            return 0
        # 返回共享 H2D 参数 slot 的空闲数。
        return self.parameter_transfer_pool.free_parameter_slots

    @property
    def expected_materialized_bytes(self) -> int:
        # active + prefetched 窗口的预计驻留字节总和。
        return sum(self._expected_bytes_by_window.values())

    def window_for_layer(self, layer_index: int) -> LayerWindow:
        # 遍历所有窗口查找包含 layer_index 的窗口。
        for window in self.schedule.windows():
            # 当前窗口覆盖目标层。
            if layer_index in window.layer_indices:
                # 返回对应窗口。
                return window
        # 没有命中说明 layer_index 越界。
        raise ValueError(f"layer_index must be in [0, {self.schedule.num_layers - 1}]")

    def ensure_layer_resident(self, layer_index: int) -> ActiveResidentWindow:
        # 找到目标层所在窗口并 materialize。
        return self.materialize_window(self.window_for_layer(layer_index).index)

    def materialize_window(self, window_index: int) -> ActiveResidentWindow:
        # windows 是当前 schedule 的全部窗口。
        windows = self.schedule.windows()
        # window_index 必须落在合法范围。
        if window_index < 0 or window_index >= len(windows):
            # 指出合法窗口范围。
            raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")
        # 转到以 LayerWindow 为参数的实现。
        return self.materialize_layer_window(windows[window_index])

    def materialize_layer_window(self, window: LayerWindow) -> ActiveResidentWindow:
        # window_index 是窗口编号。
        window_index = window.index
        # 已经 active 时直接复用。
        if window_index in self._active:
            # 避免重复 materialize。
            return self._active[window_index]
        # 如果窗口已经被 prefetch，则等待 ready 并转入 active。
        if window_index in self._prefetched:
            # 从 prefetched 表取出窗口。
            active = self._prefetched.pop(window_index)
            # materialize_started 只统计等待 ready 和 post hook 的时间。
            materialize_started = perf_counter()
            # 等待所有 H2D transfer results 完成并释放 staging slot。
            _wait_transfer_results(active)
            # 预取完成后再执行 post_materialize 钩子。
            if self.post_materialize is not None:
                # 钩子作用在模型中的 working copy。
                self.post_materialize(self.model, active.window, active.names)
            # materialize_seconds 是 prefetch 转 active 的耗时。
            materialize_seconds = perf_counter() - materialize_started
            # 检查模型中参数是否已经非 meta。
            materialized = _count_materialized_parameters(self.model, active.names)
            # 所有参数必须已 materialize。
            if materialized.tensor_count != len(active.names):
                # 数量不一致表示预取或绑定失败。
                raise RuntimeError(
                    f"Materialized {materialized.tensor_count}/{len(active.names)} tensors for window {window_index}")
            # 更新 stats 的 materialize_seconds。
            active.stats = _replace_stats(active.stats, materialize_seconds=materialize_seconds)
            # 放入 active 表。
            self._active[window_index] = active
            # 返回 active。
            return active
        # 未 active/prefetched 时，从 store_factory 加载 CPU master。
        load_started = perf_counter()
        # store/plan 来自 safetensors 或 override store。
        store, plan = self.store_factory(window)
        # load_seconds 是 CPU master 加载耗时。
        load_seconds = perf_counter() - load_started
        # expected_bytes 是该窗口预计新增驻留字节。
        expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)

        # materialize_started 统计参数进入设备耗时。
        materialize_started = perf_counter()
        # transfer_pool 是本窗口使用的 H2D pool。
        transfer_pool: LayerParameterTransferPool | None = None
        # transfer_results 记录每层 transfer result。
        transfer_results: tuple[LayerParameterTransferResult, ...] = ()
        # wait_for_ready=True 表示 materialize_window 返回前 H2D 已完成。
        transfer_pool, transfer_results = _load_store_with_transfer_slots(
            self.model,
            store,
            window,
            device=self.device,
            transfer_pool=self.parameter_transfer_pool,
            wait_for_ready=True,
        )
        # 执行 post_materialize 钩子。
        if self.post_materialize is not None:
            # 钩子可以对当前 window working copy 做 QAT 等处理。
            self.post_materialize(self.model, window, store.names)
        # materialize_seconds 是 materialize 耗时。
        materialize_seconds = perf_counter() - materialize_started

        # 统计模型中真正 materialized 的参数。
        materialized = _count_materialized_parameters(self.model, store.names)
        # 所有 store 参数都必须非 meta。
        if materialized.tensor_count != len(store.names):
            # 数量不一致说明 materialize 失败。
            raise RuntimeError(
                f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

        # stats 保存窗口加载和驻留统计。
        stats = ResidentWindowStats(
            window_index=window.index,
            layer_indices=window.layer_indices,
            names=store.names,
            tensor_count=materialized.tensor_count,
            total_params=materialized.total_params,
            load_seconds=load_seconds,
            materialize_seconds=materialize_seconds,
        )
        # active 保存当前窗口的 store、stats 和 transfer 信息。
        active = ActiveResidentWindow(
            window=window,
            store=store,
            plan=plan,
            stats=stats,
            transfer_pool=transfer_pool,
            transfer_results=transfer_results,
        )
        # 登记 active 窗口。
        self._active[window_index] = active
        # 登记预计驻留字节，用于总预算。
        self._expected_bytes_by_window[window_index] = expected_bytes
        # 返回 active。
        return active

    def prefetch_layer_window(self, window: LayerWindow, *, block: bool = False) -> ActiveResidentWindow:
        # window_index 是要预取的窗口编号。
        window_index = window.index
        # 已 active 时直接返回。
        if window_index in self._active:
            # 无需再次预取。
            return self._active[window_index]
        # 已 prefetched 时直接返回。
        if window_index in self._prefetched:
            # 避免重复发起 H2D。
            return self._prefetched[window_index]
        # 预取需要 shared transfer pool。
        if not self.prefetch_enabled:
            # 没有 transfer slot pool 无法异步预取。
            raise RuntimeError("Layer prefetch requires a shared parameter transfer pool")

        # 加载 CPU master store。
        load_started = perf_counter()
        # store/plan 来自 store_factory。
        store, plan = self.store_factory(window)
        # load_seconds 是 CPU master 加载耗时。
        load_seconds = perf_counter() - load_started
        # expected_bytes 是该预取窗口预计驻留字节。
        expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)

        # 发起 H2D transfer，但不等待 ready。
        transfer_pool, transfer_results = _load_store_with_transfer_slots(
            self.model,
            store,
            window,
            device=self.device,
            transfer_pool=self.parameter_transfer_pool,
            wait_for_ready=False,
            block=block,
        )
        # stats 记录预取时已知的基本统计，materialize_seconds 先为 0。
        stats = ResidentWindowStats(
            window_index=window.index,
            layer_indices=window.layer_indices,
            names=store.names,
            tensor_count=len(store.names),
            total_params=sum(store.spec(name).numel for name in store.names),
            load_seconds=load_seconds,
            materialize_seconds=0.0,
        )
        # active 这里代表 prefetched window 状态。
        active = ActiveResidentWindow(
            window=window,
            store=store,
            plan=plan,
            stats=stats,
            transfer_pool=transfer_pool,
            transfer_results=transfer_results,
        )
        # 放入 prefetched 表。
        self._prefetched[window_index] = active
        # 预取窗口也计入预计驻留字节。
        self._expected_bytes_by_window[window_index] = expected_bytes
        # 返回 prefetched active 对象。
        return active

    def sync_window_to_cpu(self, window_index: int) -> ResidentWindowStats:
        # 只能同步 active 窗口。
        active = self._active.get(window_index)
        # active 不存在时报错。
        if active is None:
            # prefetched 或不存在的窗口都不能 sync。
            raise RuntimeError(f"Window {window_index} is not resident")
        # started 统计同步耗时。
        started = perf_counter()
        # 将模型工作副本参数写回 CPU master store。
        active.store.sync_from_model(self.model, active.names, non_blocking=self.non_blocking)
        # CUDA 路径同步，确保 D2H 写回完成。
        if self.device.type == "cuda":
            # 等待当前设备所有相关 copy 完成。
            torch.cuda.synchronize(self.device)
        # sync_seconds 是同步耗时。
        sync_seconds = perf_counter() - started
        # 更新 active.stats。
        active.stats = _replace_stats(active.stats, sync_seconds=sync_seconds)
        # 返回 stats。
        return active.stats

    def evict_window(self, window_index: int) -> ResidentWindowStats | None:
        # active 是待释放的 active 窗口。
        active = self._active.get(window_index)
        # 如果不在 active 但在 prefetched，则释放 prefetched 窗口。
        if active is None and window_index in self._prefetched:
            # prefetched 释放需要先等待 H2D event，避免 slot/staging 复用错误。
            return self._evict_prefetched_window(window_index)
        # active 不存在且没有 prefetched 时无需处理。
        if active is None:
            # 返回 None 表示没有释放任何窗口。
            return None

        # started 统计 evict 耗时。
        started = perf_counter()
        # 将模型参数替换为 meta，释放真实参数 storage 引用。
        active.store.evict_from_model(self.model, active.names)
        # transfer slot 路径记录当前 stream event，防止 slot 过早复用。
        reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
        # 非 transfer slot 或无 event 时同步当前 stream。
        if self.device.type == "cuda" and reuse_ready_event is None:
            # 确保 evict 前所有使用旧参数的 kernel 完成。
            torch.cuda.current_stream(self.device).synchronize()
        # evict_seconds 是释放耗时。
        evict_seconds = perf_counter() - started
        # 统计已回到 meta 的参数数量。
        evicted_count = _count_meta_parameters(self.model, active.names)
        # 所有参数都必须回到 meta。
        if evicted_count != len(active.names):
            # 数量不一致说明仍有真实 storage 没释放。
            raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for window {active.window.index}")

        # 释放该窗口占用的 transfer slots。
        _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
        # 从 active 表删除。
        self._active.pop(window_index, None)
        # 从预计字节表删除。
        self._expected_bytes_by_window.pop(window_index, None)
        # 更新 evict_seconds。
        stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
        # 删除局部引用，帮助释放 store/slot result。
        del active
        # 返回释放统计。
        return stats

    def evict_except(self, keep_window_indices: set[int] | frozenset[int]) -> tuple[ResidentWindowStats, ...]:
        # evicted 收集被释放窗口的 stats。
        evicted: list[ResidentWindowStats] = []
        # 遍历当前 active 窗口快照。
        for window_index in tuple(self.active_windows):
            # keep 集合外的窗口需要释放。
            if window_index not in keep_window_indices:
                # 释放该窗口。
                stats = self.evict_window(window_index)
                # evict_window 可能返回 None。
                if stats is not None:
                    # 保存释放统计。
                    evicted.append(stats)
        # 返回不可变 stats 列表。
        return tuple(evicted)

    def close(self) -> None:
        # close 先释放所有 prefetched 窗口。
        for window_index in tuple(self.prefetched_windows):
            # 释放预取但未 active 的窗口。
            self._evict_prefetched_window(window_index)
        # 再释放所有 active 窗口。
        for window_index in tuple(self.active_windows):
            # 释放 active 窗口。
            self.evict_window(window_index)

    def _evict_prefetched_window(self, window_index: int) -> ResidentWindowStats | None:
        # active 是 prefetched 表中的窗口。
        active = self._prefetched.get(window_index)
        # 不存在时无需处理。
        if active is None:
            # 返回 None 表示没有释放。
            return None
        # started 统计释放 prefetched 的耗时。
        started = perf_counter()
        # 预取窗口可能仍在 H2D，必须先等待 ready。
        _wait_transfer_results(active)
        # H2D 完成后把模型参数替换为 meta。
        active.store.evict_from_model(self.model, active.names)
        # 记录 transfer slot 复用前需要等待的 CUDA event。
        reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
        # 非 transfer slot 场景同步当前 stream。
        if self.device.type == "cuda" and reuse_ready_event is None:
            # 确保 evict 完成。
            torch.cuda.current_stream(self.device).synchronize()
        # evict_seconds 是释放耗时。
        evict_seconds = perf_counter() - started
        # 统计已回 meta 的参数数量。
        evicted_count = _count_meta_parameters(self.model, active.names)
        # 所有参数必须 evict 成 meta。
        if evicted_count != len(active.names):
            # 数量不一致说明 prefetched 参数仍驻留。
            raise RuntimeError(
                f"Evicted {evicted_count}/{len(active.names)} tensors for prefetched window {active.window.index}")
        # 释放 transfer slots。
        _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
        # 从 prefetched 表删除。
        self._prefetched.pop(window_index, None)
        # 从预计字节表删除。
        self._expected_bytes_by_window.pop(window_index, None)
        # 生成 stats。
        stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
        # 删除局部引用。
        del active
        # 返回释放统计。
        return stats


class _LazyParameterBucketWindow:
    def __init__(
            self,
            manager: MultiLayerWindowResidentManager,
            window: LayerWindow,
    ) -> None:
        self.manager = manager
        self.window = window
        self.active: ActiveResidentWindow | None = None
        self._pre_hook_handles: list[object] = []
        self._backward_hook_handles: list[object] = []
        self._results_by_bucket: dict[int, LayerParameterTransferResult] = {}
        self._ready_buckets: set[int] = set()
        self._post_materialized_buckets: set[int] = set()
        self._released_buckets: set[int] = set()
        self._visible_bucket_indices: tuple[int, ...] = ()
        self._bucket_position: dict[int, int] = {}
        self._bucket_indices_by_module_id: dict[int, tuple[int, ...]] = {}
        self._backward_pending_module_ids_by_bucket: dict[int, set[int]] = {}
        self._prefetch_cursor_position = 0
        self._release_by_backward_hooks = False
        self._closed = False

    def __enter__(self) -> ActiveResidentWindow:
        window_index = self.window.index
        if window_index in self.manager._active or window_index in self.manager._prefetched:
            raise RuntimeError(f"Window {window_index} is already active or prefetched")
        load_started = perf_counter()
        store, plan = self.manager.store_factory(self.window)
        load_seconds = perf_counter() - load_started
        expected_bytes = _expected_materialized_bytes(store, plan, self.manager.dtype)
        self.manager._expected_bytes_by_window[window_index] = expected_bytes
        self._visible_bucket_indices = store.visible_bucket_indices()
        self._bucket_position = {bucket_index: position for position, bucket_index in
                                 enumerate(self._visible_bucket_indices)}
        _bucket_live_trace(
            f"进入窗口：{window_index} | Bucket：{self._visible_bucket_indices} | "
            f"空闲槽位：{self.manager.free_parameter_transfer_slots}"
        )
        stats = ResidentWindowStats(
            window_index=window_index,
            layer_indices=self.window.layer_indices,
            names=store.names,
            tensor_count=len(store.names),
            total_params=sum(store.spec(name).numel for name in store.names),
            load_seconds=load_seconds,
            materialize_seconds=0.0,
        )
        self.active = ActiveResidentWindow(
            window=self.window,
            store=store,
            plan=plan,
            stats=stats,
            transfer_pool=self.manager.parameter_transfer_pool,
            transfer_results=(),
        )
        self.manager._active[window_index] = self.active
        self._register_module_pre_hooks()
        self._prefetch_until_full()
        return self.active

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in self._pre_hook_handles:
            remove = getattr(handle, "remove", None)
            if remove is not None:
                remove()
        self._pre_hook_handles.clear()
        active = self.active
        if active is None:
            self._remove_backward_hook_handles()
            return
        if self._release_by_backward_hooks:
            self._release_backward_ready_buckets()
            self._finalize_if_all_buckets_released()
            return
        self._remove_backward_hook_handles()
        started = perf_counter()
        for bucket_index in tuple(self._results_by_bucket):
            self._release_bucket(bucket_index, wait_ready=True, prefetch_after_release=False)
        active.stats = _replace_stats(active.stats, evict_seconds=perf_counter() - started)
        self.manager._active.pop(active.window.index, None)
        self.manager._expected_bytes_by_window.pop(active.window.index, None)
        self.active = None

    def _register_module_pre_hooks(self) -> None:
        active = self._require_active()
        modules = dict(self.manager.model.named_modules())
        buckets_by_module: dict[nn.Module, set[int]] = {}
        for name in active.names:
            module_name = name.rsplit(".", 1)[0] if "." in name else ""
            module = modules.get(module_name)
            if module is None:
                raise KeyError(f"Model has no module for parameter {name}")
            bucket_index = active.store.bucket_layout.specs_by_name[name].bucket_index
            buckets_by_module.setdefault(module, set()).add(bucket_index)
        for module, bucket_indices in buckets_by_module.items():
            ordered = tuple(
                bucket_index for bucket_index in self._visible_bucket_indices if bucket_index in bucket_indices)
            self._bucket_indices_by_module_id[id(module)] = ordered
            module_id = id(module)
            self._pre_hook_handles.append(module.register_forward_pre_hook(self._make_pre_hook(module_id, ordered)))
            self._backward_hook_handles.append(
                module.register_full_backward_hook(self._make_backward_hook(module_id, ordered)))

    def _make_pre_hook(self, module_id: int, bucket_indices: tuple[int, ...]):
        def hook(module: nn.Module, inputs: tuple[object, ...]) -> None:
            del module, inputs
            if torch.is_grad_enabled() and self._release_by_backward_hooks:
                for bucket_index in bucket_indices:
                    self._backward_pending_module_ids_by_bucket.setdefault(bucket_index, set()).add(module_id)
            self.ensure_buckets(bucket_indices)

        return hook

    def _make_backward_hook(self, module_id: int, bucket_indices: tuple[int, ...]):
        def hook(module: nn.Module, grad_input: tuple[object, ...], grad_output: tuple[object, ...]) -> None:
            del module, grad_input, grad_output
            if not self._release_by_backward_hooks:
                return
            for bucket_index in reversed(bucket_indices):
                pending_module_ids = self._backward_pending_module_ids_by_bucket.get(bucket_index)
                if pending_module_ids is None:
                    continue
                pending_module_ids.discard(module_id)
                if pending_module_ids:
                    continue
                self._backward_pending_module_ids_by_bucket.pop(bucket_index, None)
                self._release_bucket(bucket_index, wait_ready=True, prefetch_after_release=False)
            self._finalize_if_all_buckets_released()

        return hook

    def ensure_buckets(self, bucket_indices: Iterable[int]) -> None:
        requested = tuple(int(bucket_index) for bucket_index in bucket_indices)
        if not requested:
            return
        if not torch.is_grad_enabled():
            self._release_buckets_before(min(requested))
        self._prefetch_until_full()
        for bucket_index in requested:
            self._ensure_bucket_ready(bucket_index, register_gradient_hooks=True)
        self._prefetch_until_full()

    def ensure_module(self, module: nn.Module) -> None:
        bucket_indices = self._bucket_indices_by_module_id.get(id(module), ())
        if bucket_indices:
            self.ensure_buckets(bucket_indices)

    @contextmanager
    def saved_tensors_context(self):
        self._release_by_backward_hooks = True
        try:
            yield
        except Exception:
            self._release_by_backward_hooks = False
            raise

    def _ensure_bucket_ready(self, bucket_index: int, *, register_gradient_hooks: bool) -> None:
        if bucket_index in self._ready_buckets:
            return
        result = self._results_by_bucket.get(bucket_index)
        if result is None:
            _bucket_live_trace(f"等待前补发传输 | Bucket：{bucket_index} | 阻塞：是")
            result = self._start_bucket_transfer(bucket_index, block=True)
        pool = self._require_transfer_pool()
        _bucket_live_trace(
            f"等待传输 | Bucket：{bucket_index} | 槽位：{result.slot.slot_id} | 字节数：{result.bytes_used}"
        )
        pool.wait_ready(result)
        self._ready_buckets.add(bucket_index)
        self._run_post_materialize_for_bucket(bucket_index)
        _bucket_live_trace(
            f"传输就绪 | Bucket：{bucket_index} | 槽位：{result.slot.slot_id} | "
            f"空闲槽位：{self.manager.free_parameter_transfer_slots}"
        )
        del register_gradient_hooks

    def _prefetch_until_full(self) -> None:
        while (
                self._prefetch_cursor_position < len(self._visible_bucket_indices)
                and self.manager.free_parameter_transfer_slots > 0
        ):
            bucket_index = self._visible_bucket_indices[self._prefetch_cursor_position]
            self._prefetch_cursor_position += 1
            if bucket_index in self._released_buckets or bucket_index in self._results_by_bucket:
                continue
            _bucket_live_trace(
                f"开始预取 | Bucket：{bucket_index} | "
                f"预取前空闲槽位：{self.manager.free_parameter_transfer_slots}"
            )
            self._start_bucket_transfer(bucket_index, block=False)

    def _start_bucket_transfer(self, bucket_index: int, *, block: bool) -> LayerParameterTransferResult:
        active = self._require_active()
        pool = self._require_transfer_pool()
        result = pool.load_bucket(active.store, bucket_index=bucket_index, block=block)
        _bucket_live_trace(
            f"传输已提交 | Bucket：{bucket_index} | 槽位：{result.slot.slot_id} | "
            f"字节数：{result.bytes_used} | 直接传输张量：{result.direct_tensor_count} | "
            f"暂存传输张量：{result.staged_tensor_count} | "
            f"提交后空闲槽位：{self.manager.free_parameter_transfer_slots}"
        )
        self._released_buckets.discard(bucket_index)
        self._results_by_bucket[bucket_index] = result
        active.transfer_results = tuple(
            self._results_by_bucket[index]
            for index in self._visible_bucket_indices
            if index in self._results_by_bucket
        )
        return result

    def _run_post_materialize_for_bucket(self, bucket_index: int) -> None:
        if bucket_index in self._post_materialized_buckets:
            return
        if self.manager.post_materialize is not None:
            active = self._require_active()
            names = active.store.bucket_names(bucket_index)
            if names:
                self.manager.post_materialize(self.manager.model, active.window, names)
        self._post_materialized_buckets.add(bucket_index)

    def _release_buckets_before(self, bucket_index: int) -> None:
        boundary_position = self._bucket_position.get(bucket_index)
        if boundary_position is None:
            return
        releasable = tuple(
            candidate
            for candidate in self._visible_bucket_indices[:boundary_position]
            if candidate in self._results_by_bucket
        )
        for candidate in releasable:
            self._release_bucket(candidate, wait_ready=True, prefetch_after_release=False)

    def _release_bucket(
            self,
            bucket_index: int,
            *,
            wait_ready: bool,
            prefetch_after_release: bool,
    ) -> None:
        result = self._results_by_bucket.get(bucket_index)
        if result is None:
            return
        active = self._require_active()
        pool = self._require_transfer_pool()
        _bucket_live_trace(
            f"释放槽位 | Bucket：{bucket_index} | 槽位：{result.slot.slot_id} | "
            f"等待就绪：{'是' if wait_ready else '否'}"
        )
        if wait_ready:
            pool.wait_ready(result)
        names = active.store.bucket_names(bucket_index)
        if names:
            active.store.evict_from_model(self.manager.model, names)
        reuse_ready_event = self._record_reuse_ready_event()
        if self.manager.device.type == "cuda" and reuse_ready_event is None:
            torch.cuda.current_stream(self.manager.device).synchronize()
        pool.release_loaded_slot(result.slot.slot_id, reuse_ready_event=reuse_ready_event)
        self._results_by_bucket.pop(bucket_index, None)
        self._ready_buckets.discard(bucket_index)
        self._released_buckets.add(bucket_index)
        active.transfer_results = tuple(
            self._results_by_bucket[index]
            for index in self._visible_bucket_indices
            if index in self._results_by_bucket
        )
        if prefetch_after_release:
            self._prefetch_until_full()

    def _release_backward_ready_buckets(self) -> None:
        releasable = tuple(
            bucket_index
            for bucket_index in self._results_by_bucket
            if not self._backward_pending_module_ids_by_bucket.get(bucket_index)
        )
        for bucket_index in releasable:
            self._release_bucket(bucket_index, wait_ready=True, prefetch_after_release=False)

    def _finalize_if_all_buckets_released(self) -> None:
        active = self.active
        if active is None or self._results_by_bucket:
            return
        self._remove_backward_hook_handles()
        self.manager._active.pop(active.window.index, None)
        self.manager._expected_bytes_by_window.pop(active.window.index, None)
        self.active = None

    def _remove_backward_hook_handles(self) -> None:
        for handle in self._backward_hook_handles:
            remove = getattr(handle, "remove", None)
            if remove is not None:
                remove()
        self._backward_hook_handles.clear()

    def _record_reuse_ready_event(self) -> ReadyEvent | None:
        if self.manager.device.type != "cuda":
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.manager.device))
        return CudaReadyEvent(event)

    def _require_active(self) -> ActiveResidentWindow:
        if self.active is None:
            raise RuntimeError("Lazy parameter bucket window is not active")
        return self.active

    def _require_transfer_pool(self) -> LayerParameterTransferPool:
        pool = self.manager.parameter_transfer_pool
        if pool is None:
            raise RuntimeError("Lazy parameter bucket window requires a transfer pool")
        return pool


def build_qwen_safetensors_resident_manager(
        model: nn.Module,
        *,
        model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
        schedule: TrainingScheduleConfig = TrainingScheduleConfig(),
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        post_materialize: PostMaterializeHook | None = None,
        parameter_transfer_pool: LayerParameterTransferPool | None = None,
) -> LayerWindowResidentManager:
    # manifest 描述 Qwen safetensors 内每个参数的文件和层归属。
    manifest = build_safetensors_manifest(model_path)
    # 构造单窗口 resident manager。
    return LayerWindowResidentManager(
        model,
        schedule,
        _qwen_store_factory(manifest, parameter_dtype=dtype),
        device=device,
        dtype=dtype,
        post_materialize=post_materialize,
        parameter_transfer_pool=parameter_transfer_pool,
    )


def build_qwen_safetensors_multi_resident_manager(
        training_model: nn.Module,
        *,
        model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
        model_manifest: SafetensorsModelManifest | None = None,
        resolved_schedule: TrainingScheduleConfig = TrainingScheduleConfig(),
        target_device: torch.device | str = "cuda",
        parameter_dtype: torch.dtype = torch.bfloat16,
        backbone_store_override: CpuMasterParameterStore | None = None,
        post_materialize_hook: PostMaterializeHook | None = None,
        parameter_transfer_pool: LayerParameterTransferPool | None = None,
) -> MultiLayerWindowResidentManager:
    """构造冻结 Qwen decoder layer 使用的多窗口 resident manager。

    生产 Runtime 会同时传入已解析 ``model_manifest``、完整 ``backbone_store_override``
    和预分配 ``parameter_transfer_pool``，因此 manager 只创建当前窗口的 store view，
    不重复扫描模型目录或读取权重 shard。
    """

    # resolved_model_path 统一用于 manifest 构建和外部 manifest 来源校验。
    resolved_model_path = Path(model_path)

    # 外部复用的 manifest 必须来自当前 model_path，避免 manager 的 load plan 与 CPU store 权重来源错位。
    if (
            model_manifest is not None
            and model_manifest.model_path.resolve(strict=False) != resolved_model_path.resolve(strict=False)
    ):
        raise ValueError(
            "model_manifest does not belong to model_path: "
            f"manifest={model_manifest.model_path} model_path={resolved_model_path}"
        )

    # resolved_manifest 描述 Qwen safetensors 参数布局；Runtime 初始化通常复用 resident 参数加载得到的对象。
    resolved_manifest = (
        model_manifest
        if model_manifest is not None
        else build_safetensors_manifest(resolved_model_path)
    )

    # 构造多窗口 resident manager，并把参数来源、设备精度和 materialize hook 固定到整个生命周期。
    return MultiLayerWindowResidentManager(
        training_model,
        resolved_schedule,
        _qwen_store_factory(
            resolved_manifest,
            parameter_dtype=parameter_dtype,
            backbone_store_override=backbone_store_override,
        ),
        device=target_device,
        dtype=parameter_dtype,
        post_materialize=post_materialize_hook,
        parameter_transfer_pool=parameter_transfer_pool,
    )


def _qwen_store_factory(
        manifest: SafetensorsModelManifest,
        *,
        parameter_dtype: torch.dtype,
        backbone_store_override: CpuMasterParameterStore | None = None,
) -> WindowStoreFactory:
    # factory 延迟到具体 window materialize 时才加载对应层参数。
    def factory(window: LayerWindow) -> tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]:
        # window_load_plan 描述该 window 对应的 tensor 数量、参数量和原始 shard 文件。
        window_load_plan = manifest.load_plan_for_layers(window.layer_indices)

        # backbone_store_override 让生产 Runtime 复用已经加载的完整冻结主干 CPU bucket store。
        if backbone_store_override is not None:
            # override_parameter_names 是完整主干 store 中属于当前 window 的内部模型参数名。
            override_parameter_names = backbone_store_override.names_for_layers(window.layer_indices)

            # 有覆盖参数时，必须完整覆盖该 window。
            if override_parameter_names:
                # partial overlap 会导致同一 window 参数来源混杂。
                if len(override_parameter_names) != window_load_plan.tensor_count:
                    # 直接报错，要求调用方修正 checkpoint/store。
                    raise ValueError(
                        f"Override store partially overlaps resident window {window.layer_indices}: "
                        f"override_tensors={len(override_parameter_names)} "
                        f"plan_tensors={window_load_plan.tensor_count}"
                    )

                # subset 只创建当前 window 可见 view，不复制完整主干 CPU storage。
                return backbone_store_override.subset(override_parameter_names), window_load_plan

        # 没有 override 时从 safetensors 加载该窗口 CPU master。
        window_store = load_cpu_master_store_from_safetensors(
            manifest,
            layer_indices=window.layer_indices,
            dtype=parameter_dtype,
            model_name_prefix="qwen.",
        )

        # 返回新加载的 window store 和对应文件计划，manager 会据此生成加载统计。
        return window_store, window_load_plan

    # 返回闭包给 resident manager。
    return factory


@dataclass(frozen=True, slots=True)
class _MaterializedCount:
    # tensor_count 是非 meta 参数张量数量。
    tensor_count: int
    # total_params 是这些参数的元素数。
    total_params: int


def _count_materialized_parameters(model: nn.Module, names: tuple[str, ...]) -> _MaterializedCount:
    # params 是模型参数名到 Parameter 的映射。
    params = dict(model.named_parameters())
    # tensor_count 累计非 meta 张量数量。
    tensor_count = 0
    # total_params 累计非 meta 参数元素数。
    total_params = 0
    # 逐个目标参数检查。
    for name in names:
        # parameter 是当前模型中的参数对象。
        parameter = params[name]
        # 非 meta 表示已经 materialized 到真实设备。
        if not parameter.is_meta:
            # 累加张量数量。
            tensor_count += 1
            # 累加元素数。
            total_params += parameter.numel()
    # 返回统计结果。
    return _MaterializedCount(tensor_count=tensor_count, total_params=total_params)


def _count_meta_parameters(model: nn.Module, names: tuple[str, ...]) -> int:
    # params 是模型参数名到 Parameter 的映射。
    params = dict(model.named_parameters())
    # 统计目标参数中仍为 meta 的数量。
    return sum(1 for name in names if params[name].is_meta)


def _replace_stats(
        stats: ResidentWindowStats,
        *,
        materialize_seconds: float | None = None,
        sync_seconds: float | None = None,
        evict_seconds: float | None = None,
) -> ResidentWindowStats:
    # 返回一个新的 stats，保持 dataclass frozen 语义。
    return ResidentWindowStats(
        window_index=stats.window_index,
        layer_indices=stats.layer_indices,
        names=stats.names,
        tensor_count=stats.tensor_count,
        total_params=stats.total_params,
        load_seconds=stats.load_seconds,
        materialize_seconds=stats.materialize_seconds if materialize_seconds is None else materialize_seconds,
        sync_seconds=stats.sync_seconds if sync_seconds is None else sync_seconds,
        evict_seconds=stats.evict_seconds if evict_seconds is None else evict_seconds,
    )


def _resolve_device(device: torch.device | str) -> torch.device:
    # resolved 是标准化后的 torch.device。
    resolved = torch.device(device)
    # CUDA 设备要求当前 torch 支持 CUDA。
    if resolved.type == "cuda" and not torch.cuda.is_available():
        # 不 fallback 到 CPU。
        raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
    # 返回标准化设备。
    return resolved


def _expected_materialized_bytes(
        store: CpuMasterParameterStore,
        plan: LayerWindowLoadPlan | None,
        dtype: torch.dtype,
) -> int:
    # 有 safetensors plan 时直接使用 plan.total_params 估算。
    if plan is not None:
        # 字节数 = 参数元素数 * materialize dtype 字节数。
        return plan.total_params * torch.empty((), dtype=dtype).element_size()
    # 没有 plan 时按 store spec 逐参数估算。
    element_size = torch.empty((), dtype=dtype).element_size()
    # 返回所有 store 参数元素数 * dtype 字节。
    return sum(store.spec(name).numel * element_size for name in store.names)


def _load_store_with_transfer_slots(
        model: nn.Module,
        store: CpuMasterParameterStore,
        window: LayerWindow,
        *,
        device: torch.device,
        transfer_pool: LayerParameterTransferPool | None = None,
        wait_for_ready: bool = True,
        block: bool = True,
) -> tuple[LayerParameterTransferPool, tuple[LayerParameterTransferResult, ...]]:
    # bucket_indices follows the current store subset, not the layer window shape.
    bucket_indices = store.visible_bucket_indices()
    # 没有外部 transfer_pool 时，为当前窗口创建临时 pool。
    if transfer_pool is None:
        # max_bucket_bytes 表示单个参数 bucket slot 的最大字节数，至少为 1。
        max_bucket_bytes = max(1, _max_parameter_bucket_bytes(store, bucket_indices))
        # 临时 pool 容量等于 bucket 数，保证当前窗口所有 bucket 可同时装载。
        transfer_pool = LayerParameterTransferPool(
            model,
            bucket_slot_count=max(1, len(bucket_indices)),
            max_bucket_bytes=max_bucket_bytes,
            device=device,
        )
    # results 收集每个 bucket H2D transfer 结果。
    results: list[LayerParameterTransferResult] = []
    # 按 bucket 链顺序加载窗口内参数。
    for bucket_index in bucket_indices:
        # 没有当前 store 可见参数的 bucket 直接跳过。
        if not store.bucket_names(bucket_index):
            continue
        # load_bucket 发起整段 H2D 并把模型参数绑定到 slot view。
        result = transfer_pool.load_bucket(store, bucket_index=bucket_index, block=block)
        # 保存 result，后续等待 ready 或释放 slot。
        results.append(result)
    # materialize 路径需要等待所有 H2D 完成。
    if wait_for_ready:
        # 逐个 result 等待 ready 并释放 staging slot。
        for result in results:
            # wait_ready 等待 result.ready_event。
            transfer_pool.wait_ready(result)
    # 返回 transfer pool 和结果 tuple。
    return transfer_pool, tuple(results)


def _wait_transfer_results(active: ActiveResidentWindow) -> None:
    # 没有 transfer pool 表示普通 materialize 路径，无需等待。
    if active.transfer_pool is None:
        # 直接返回。
        return
    # 等待 active 中所有 transfer result。
    for result in active.transfer_results:
        # wait_ready 会等待 H2D 完成并释放 staging slot。
        active.transfer_pool.wait_ready(result)


def _record_cuda_reuse_event_if_transfer_slot_active(
        active: ActiveResidentWindow,
        device: torch.device,
) -> ReadyEvent | None:
    # 只有 CUDA + transfer slot active 时才需要记录复用 event。
    if active.transfer_pool is None or not active.transfer_results or device.type != "cuda":
        # 普通路径不需要 slot reuse event。
        return None
    # event 记录当前 stream 上此前所有使用该 slot 参数的工作。
    event = torch.cuda.Event()
    # 在当前 stream 记录 event。
    event.record(torch.cuda.current_stream(device))
    # 返回 ready event，下一次复用 slot 前等待它。
    return CudaReadyEvent(event)


def _release_transfer_slots(active: ActiveResidentWindow, *, reuse_ready_event: ReadyEvent | None = None) -> None:
    # 没有 transfer pool 时无需释放 slot。
    if active.transfer_pool is None:
        # 直接返回。
        return
    # 逐个 transfer result 释放对应参数 slot。
    for result in active.transfer_results:
        # reuse_ready_event 不为空时，slot 下一次 acquire 前会等待它。
        active.transfer_pool.release_loaded_slot(result.slot.slot_id, reuse_ready_event=reuse_ready_event)


def _max_visible_parameter_bytes(store: CpuMasterParameterStore) -> int:
    # bytes_by_group 累计每个 layer_index 参数组的字节数，仅作为非 bucket store 的容量兜底。
    bytes_by_group: dict[int, int] = {}
    # 遍历 store 中所有参数。
    for name in store.names:
        # spec 保存参数 layer_index 和元素数。
        spec = store.spec(name)
        # 非主干或无 layer_index 参数不参与容量兜底估算。
        if spec.layer_index is None:
            # 跳过无 layer_index 参数。
            continue
        # tensor 是 CPU master 参数。
        tensor = store.tensor(name)
        # 累加该参数组字节数。
        bytes_by_group[spec.layer_index] = bytes_by_group.get(spec.layer_index,
                                                              0) + tensor.numel() * tensor.element_size()
    # 返回最大参数组字节数；空 store 返回 0。
    return max(bytes_by_group.values(), default=0)


def _max_parameter_bucket_bytes(store: CpuMasterParameterStore, bucket_indices: Iterable[int]) -> int:
    # 按 bucket storage 的真实字节数估算单 slot 容量。
    bucket_bytes = []
    for bucket_index in bucket_indices:
        # 只统计当前 store 可见且有主干参数的 bucket。
        if not store.bucket_names(bucket_index):
            continue
        bucket_bytes.append(store.bucket_storage(bucket_index).numel())
    return max(bucket_bytes, default=_max_visible_parameter_bytes(store))
