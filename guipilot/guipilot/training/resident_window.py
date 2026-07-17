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
    # owns_transfer_pool 表示当前窗口驱逐后是否需要关闭为它临时创建的 pool。
    owns_transfer_pool: bool = False
    # transfer_results 记录本窗口每个 bucket 的 ready event 和 slot 信息。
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
        transfer_pool, transfer_results, owns_transfer_pool = _load_store_with_transfer_slots(
            self.model,
            store,
            device=self.device,
            transfer_pool=self.parameter_transfer_pool,
        )
        try:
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
        except BaseException:
            # hook 或完整性校验失败时回滚模型 view、slot 与当前窗口临时 pool。
            _discard_transfer_materialization(
                self.model,
                store,
                transfer_pool,
                transfer_results,
                owns_transfer_pool=owns_transfer_pool,
            )
            raise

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
            owns_transfer_pool=owns_transfer_pool,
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


class ParameterBucketResidentManager:
    """生产训练唯一的冻结主干 lazy bucket 驻留管理器。"""

    def __init__(
            self,
            model: nn.Module,
            schedule: TrainingScheduleConfig,
            store_factory: WindowStoreFactory,
            *,
            device: torch.device | str = "cuda",
            post_materialize: PostMaterializeHook | None = None,
            parameter_transfer_pool: LayerParameterTransferPool,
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

        # post_materialize 是参数加载后的钩子。
        self.post_materialize = post_materialize

        # parameter_transfer_pool 是必需的共享 H2D bucket slot pool，不允许临时 pool 或 eager fallback。
        self.parameter_transfer_pool = parameter_transfer_pool

        # 模型模块层级在 Runtime 构建后保持稳定；缓存名称索引，避免每个 checkpoint chunk 全量遍历模型。
        self.modules_by_name = dict(model.named_modules())

        # _active_contexts 保存仍持有参数 slot 或 backward hook 的 bucket 窗口。
        self._active_contexts: dict[int, ParameterBucketWindow] = {}

    def parameter_bucket_window(
            self,
            window: LayerWindow,
    ) -> "ParameterBucketWindow":
        # 生产训练只构造 lazy bucket 窗口，不提供整层 materialize 分支。
        return ParameterBucketWindow(self, window)

    @property
    def free_parameter_transfer_slots(self) -> int:
        # 返回共享 H2D 参数 slot 的空闲数。
        return self.parameter_transfer_pool.free_parameter_slots

    def close(self) -> None:
        # Runtime 关闭时强制终止所有仍持有 slot 或 backward hook 的窗口。
        cleanup_errors: list[BaseException] = []
        for context in tuple(self._active_contexts.values()):
            try:
                # 每个窗口独立清理；一个损坏窗口不能阻止后续窗口归还参数 slot。
                context.abort()
            except BaseException as error:
                cleanup_errors.append(error)

        # 所有窗口都尝试过清理后再报告首个异常，保留其原始原因供训练异常日志定位。
        if cleanup_errors:
            raise RuntimeError(
                f"Failed to close {len(cleanup_errors)} resident parameter window(s)"
            ) from cleanup_errors[0]


class ParameterBucketWindow:
    def __init__(
            self,
            manager: ParameterBucketResidentManager,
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
        if window_index in self.manager._active_contexts:
            raise RuntimeError(f"Parameter bucket window {window_index} is already active")
        load_started = perf_counter()
        store, plan = self.manager.store_factory(self.window)
        load_seconds = perf_counter() - load_started
        self._visible_bucket_indices = store.visible_bucket_indices()
        if not self._visible_bucket_indices:
            raise RuntimeError(f"Parameter bucket window {window_index} has no visible buckets")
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
        self.manager._active_contexts[window_index] = self
        try:
            self._register_module_pre_hooks()
            self._prefetch_until_full()
        except BaseException:
            # 窗口初始化异常是主错误；清理失败只记录，不能覆盖真正的注册或预取故障。
            try:
                self.abort()
            except BaseException as cleanup_error:
                LOG.error(
                    "参数窗口初始化失败后的清理再次异常 | 窗口：%d | 错误：%s",
                    window_index,
                    cleanup_error,
                    exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                )
            raise
        return self.active

    def __exit__(self, exc_type, exc, traceback) -> bool:
        del exc_type, traceback

        # 正常退出时让 close 异常直接暴露；训练体已经失败时则保留原始异常和堆栈。
        if exc is None:
            self.close()
            return False

        try:
            self.close()
        except BaseException as cleanup_error:
            # 清理故障作为附注保留，不能用它覆盖真正的 forward/backward 异常。
            exc.add_note(f"resident parameter window cleanup also failed: {cleanup_error}")
            LOG.error(
                "参数窗口退出清理再次异常 | 窗口：%d | 错误：%s",
                self.window.index,
                cleanup_error,
                exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
            )
        return False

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
            self.manager._active_contexts.pop(self.window.index, None)
            return
        if self._release_by_backward_hooks:
            self._release_backward_ready_buckets()
            self._finalize_if_all_buckets_released()
            return
        self._remove_backward_hook_handles()
        started = perf_counter()
        for bucket_index in tuple(self._results_by_bucket):
            self._release_bucket(bucket_index)
        active.stats = _replace_stats(active.stats, evict_seconds=perf_counter() - started)
        self.manager._active_contexts.pop(active.window.index, None)
        self.active = None

    def abort(self) -> None:
        # Runtime 异常或关闭时不再等待 autograd hook，立即解除全部 hook 并归还所有 bucket slot。
        self._closed = True
        self._release_by_backward_hooks = False
        cleanup_errors: list[BaseException] = []
        remaining_pre_hook_handles: list[object] = []
        for handle in tuple(self._pre_hook_handles):
            remove = getattr(handle, "remove", None)
            if remove is not None:
                try:
                    remove()
                except BaseException as error:
                    # 保留失败 handle，后续 Runtime.close 重试时仍能再次解除。
                    remaining_pre_hook_handles.append(handle)
                    cleanup_errors.append(error)
        self._pre_hook_handles[:] = remaining_pre_hook_handles
        try:
            self._remove_backward_hook_handles()
        except BaseException as error:
            cleanup_errors.append(error)
        active = self.active
        if active is not None:
            started = perf_counter()
            for bucket_index in tuple(self._results_by_bucket):
                try:
                    # 单个 bucket 释放失败时继续处理其余 bucket，降低异常路径的显存泄漏范围。
                    self._release_bucket(bucket_index)
                except BaseException as error:
                    cleanup_errors.append(error)
            active.stats = _replace_stats(active.stats, evict_seconds=perf_counter() - started)

        # 仅当 slot 和 hook 全部释放后才注销上下文；失败项继续留在 manager 中供后续 close 重试。
        if not self._results_by_bucket and not self._pre_hook_handles and not self._backward_hook_handles:
            self.active = None
            self.manager._active_contexts.pop(self.window.index, None)

        if cleanup_errors:
            raise RuntimeError(
                f"Failed to fully abort resident parameter window {self.window.index}"
            ) from cleanup_errors[0]

    def _register_module_pre_hooks(self) -> None:
        active = self._require_active()
        buckets_by_module: dict[nn.Module, set[int]] = {}
        for name in active.names:
            module_name = name.rsplit(".", 1)[0] if "." in name else ""
            module = self.manager.modules_by_name.get(module_name)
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
            self._complete_module_backward_use(module_id, bucket_indices)

        return hook

    def defer_modules_until_tensor_backward(
            self,
            modules: Iterable[nn.Module],
            input_tensor: torch.Tensor,
    ) -> None:
        """保留绕过 module.forward 直接读取的参数，直到其输入梯度完成回传。"""

        # 只有 checkpoint 的 grad 重算路径会在 forward 结束后提前回收 bucket。
        if not self._release_by_backward_hooks or not torch.is_grad_enabled():
            return
        # 输入梯度是手写算子反向完成的可靠边界；无梯度输入无法提供该生命周期信号。
        if not input_tensor.requires_grad:
            raise RuntimeError("manual module parameter lifetime requires a grad-enabled input tensor")

        # module_uses 去重并保存每个直接参数 owner 对应的 bucket；子模块仍由标准 full backward hook 管理。
        module_uses: dict[int, tuple[int, ...]] = {}
        for module in modules:
            module_id = id(module)
            bucket_indices = self._bucket_indices_by_module_id.get(module_id, ())
            if bucket_indices:
                module_uses[module_id] = bucket_indices

        if not module_uses:
            return

        # 先登记消费者，确保 forward 返回后 close() 不会提前释放这些参数 slot。
        for module_id, bucket_indices in module_uses.items():
            for bucket_index in bucket_indices:
                self._backward_pending_module_ids_by_bucket.setdefault(bucket_index, set()).add(module_id)

        completed = False

        def release_after_input_backward(gradient: torch.Tensor) -> torch.Tensor:
            # Tensor hook 理论上每次 backward 调用一次；防御重复触发，避免二次释放 slot。
            nonlocal completed
            if completed:
                return gradient
            completed = True
            for module_id, bucket_indices in module_uses.items():
                self._complete_module_backward_use(module_id, bucket_indices, finalize=False)
            self._finalize_if_all_buckets_released()
            return gradient

        # input_tensor 的梯度只会在手写 linear-attention 内部反向全部完成后产生。
        input_tensor.register_hook(release_after_input_backward)

    def _complete_module_backward_use(
            self,
            module_id: int,
            bucket_indices: tuple[int, ...],
            *,
            finalize: bool = True,
    ) -> None:
        # 逆执行顺序释放当前模块已经完成使用的 bucket。
        for bucket_index in reversed(bucket_indices):
            pending_module_ids = self._backward_pending_module_ids_by_bucket.get(bucket_index)
            if pending_module_ids is None:
                continue
            pending_module_ids.discard(module_id)
            if pending_module_ids:
                continue
            self._backward_pending_module_ids_by_bucket.pop(bucket_index, None)
            self._release_bucket(bucket_index)
        if finalize:
            self._finalize_if_all_buckets_released()

    def ensure_buckets(self, bucket_indices: Iterable[int]) -> None:
        requested = tuple(int(bucket_index) for bucket_index in bucket_indices)
        if not requested:
            return
        if not torch.is_grad_enabled():
            self._release_buckets_before(min(requested))
        self._prefetch_until_full()
        for bucket_index in requested:
            self._ensure_bucket_ready(bucket_index)
        self._prefetch_until_full()

    def ensure_module(self, module: nn.Module) -> None:
        bucket_indices = self._bucket_indices_by_module_id.get(id(module), ())
        if bucket_indices:
            self.ensure_buckets(bucket_indices)

    @contextmanager
    def backward_bucket_lifetime(self):
        # checkpoint 重算前向期间登记每个模块依赖的 bucket，随后由 full backward hook 逐个释放。
        self._release_by_backward_hooks = True
        try:
            yield
        except BaseException:
            # 前向异常时不再等待不会发生的 backward；外层 close/abort 将立即回收 slot。
            self._release_by_backward_hooks = False
            raise

    def _ensure_bucket_ready(self, bucket_index: int) -> None:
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
            self._release_bucket(candidate)

    def _release_bucket(self, bucket_index: int) -> None:
        result = self._results_by_bucket.get(bucket_index)
        if result is None:
            return
        active = self._require_active()
        pool = self._require_transfer_pool()
        _bucket_live_trace(
            f"释放槽位 | Bucket：{bucket_index} | 槽位：{result.slot.slot_id} | "
            "等待就绪：是"
        )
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
        # bucket 后续若因非单调模块访问再次加载，post-materialize 处理也必须重新执行。
        self._post_materialized_buckets.discard(bucket_index)
        self._released_buckets.add(bucket_index)
        active.transfer_results = tuple(
            self._results_by_bucket[index]
            for index in self._visible_bucket_indices
            if index in self._results_by_bucket
        )
    def _release_backward_ready_buckets(self) -> None:
        releasable = tuple(
            bucket_index
            for bucket_index in self._results_by_bucket
            if not self._backward_pending_module_ids_by_bucket.get(bucket_index)
        )
        for bucket_index in releasable:
            self._release_bucket(bucket_index)

    def _finalize_if_all_buckets_released(self) -> None:
        active = self.active
        if active is None or self._results_by_bucket:
            return
        self._remove_backward_hook_handles()
        self.manager._active_contexts.pop(active.window.index, None)
        self.active = None

    def _remove_backward_hook_handles(self) -> None:
        cleanup_errors: list[BaseException] = []
        remaining_handles: list[object] = []
        for handle in tuple(self._backward_hook_handles):
            remove = getattr(handle, "remove", None)
            if remove is not None:
                try:
                    remove()
                except BaseException as error:
                    # 保留移除失败的 hook，允许异常清理路径再次尝试。
                    remaining_handles.append(handle)
                    cleanup_errors.append(error)
        self._backward_hook_handles[:] = remaining_handles

        if cleanup_errors:
            raise RuntimeError(
                f"Failed to remove {len(cleanup_errors)} resident backward hook(s)"
            ) from cleanup_errors[0]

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
        # manager 构造时已经强制要求共享 transfer pool。
        return self.manager.parameter_transfer_pool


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


def build_qwen_parameter_bucket_resident_manager(
        training_model: nn.Module,
        *,
        model_path: str | Path,
        model_manifest: SafetensorsModelManifest,
        resolved_schedule: TrainingScheduleConfig,
        target_device: torch.device | str,
        backbone_store: CpuMasterParameterStore,
        parameter_transfer_pool: LayerParameterTransferPool,
        post_materialize_hook: PostMaterializeHook | None = None,
) -> ParameterBucketResidentManager:
    """构造冻结 Qwen 主干参数的生产级 Bucket 生命周期调度器。

    本函数只绑定已经存在的 CPU 主干 Store、Manifest、GPU/CPU Transfer Ring 和训练模型，
    构造期间不读取权重 Shard，也不执行 H2D。真正的参数传输发生在训练代码进入
    ``manager.parameter_bucket_window(chunk)`` 后。

    运行期数据流：

        SafetensorsModelManifest ──校验 Layer Window Tensor 覆盖──┐
                                                                 │
        CPU backbone_store ──当前 Window 的零拷贝 Subset View────┤
                                                                 ▼
                                         ParameterBucketResidentManager
                                                                 │
                                           模块 Forward Pre-hook 按需预取
                                                                 ▼
        CPU Pinned Staging Ring  <── parameter_transfer_pool ──> GPU Parameter Slot Ring
                                                                 │
                                             等待 H2D Ready 并绑定参数 View
                                                                 ▼
                                                  Qwen Forward / Backward
                                                                 │
                                      最后一个消费者完成后 Evict 并回收 Slot
                                                                 ▼
                                              模型参数恢复 Meta Storage

    Manager 负责决定何时预取、等待、绑定和释放 Bucket；Transfer Pool 只负责实际的
    Staging、H2D 和 Slot 生命周期；Backbone Store 始终是冻结参数的 CPU 数据源。
    """

    # ------------------------------- 校验 Manifest 权重来源 -------------------------------

    # resolved_model_path 只用于来源一致性校验；本函数不会重新扫描该目录或打开 safetensors shard。
    resolved_model_path = Path(model_path)

    # manifest 必须来自当前 model_path，避免 load plan 与 CPU store 权重来源错位。
    if model_manifest.model_path.resolve(strict=False) != resolved_model_path.resolve(strict=False):
        raise ValueError(
            "model_manifest does not belong to model_path: "
            f"manifest={model_manifest.model_path} model_path={resolved_model_path}"
        )

    # ------------------------------- 绑定生产调度依赖 -------------------------------

    # store_factory 每次只为当前 LayerWindow 创建 backbone_store 的零拷贝 subset view，
    # 同时利用 model_manifest 核验该窗口应包含的 tensor 数量，不重新读取任何权重数据。
    window_store_factory = _qwen_backbone_store_factory(
        model_manifest,
        backbone_store=backbone_store,
    )

    # 构造 runtime 生命周期内唯一的 lazy bucket manager。
    return ParameterBucketResidentManager(
        # training_model 的冻结主干参数会在 GPU Bucket 到达后绑定为 Slot 内的 typed view。
        training_model,
        # resolved_schedule 定义 LayerWindow、Bucket Slot 数和 checkpoint 重算跨度。
        resolved_schedule,
        # window_store_factory 提供当前窗口可见的 CPU 参数 view 和 Manifest load plan。
        window_store_factory,
        # target_device 是参数 Bucket 实际 materialize 的目标设备。
        device=target_device,
        # post_materialize_hook 在 Bucket H2D 完成后执行可选 routed-expert QAT 处理。
        post_materialize=post_materialize_hook,
        # parameter_transfer_pool 是跨所有窗口复用的 CPU staging ring 与 GPU parameter ring。
        parameter_transfer_pool=parameter_transfer_pool,
    )


def _qwen_store_factory(
        manifest: SafetensorsModelManifest,
        *,
        parameter_dtype: torch.dtype,
) -> WindowStoreFactory:
    # 推理 manager 延迟到具体 window materialize 时加载对应层参数。
    def factory(window: LayerWindow) -> tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]:
        # window_load_plan 描述该 window 对应的 tensor 数量、参数量和原始 shard 文件。
        window_load_plan = manifest.load_plan_for_layers(window.layer_indices)
        # 单窗口推理从 safetensors 加载当前窗口 CPU master。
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


def _qwen_backbone_store_factory(
        manifest: SafetensorsModelManifest,
        *,
        backbone_store: CpuMasterParameterStore,
) -> WindowStoreFactory:

    # 同一窗口会在首次 forward、checkpoint 重算和后续 epoch 中重复进入；缓存零拷贝 subset 和校验结果。
    cached_windows: dict[
        tuple[int, ...],
        tuple[CpuMasterParameterStore, LayerWindowLoadPlan],
    ] = {}

    # 训练 factory 只从 Runtime 已加载的完整冻结主干 bucket store 创建零拷贝 subset。
    def factory(window: LayerWindow) -> tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]:
        # layer_indices 是稳定缓存键；相同层窗口始终对应同一组 CPU master view。
        layer_indices = tuple(int(layer_index) for layer_index in window.layer_indices)
        cached = cached_windows.get(layer_indices)
        if cached is not None:
            return cached

        # window_load_plan 用于核验当前层范围应包含的完整参数数量。
        window_load_plan = manifest.load_plan_for_layers(layer_indices)

        # parameter_names 是完整主干 store 中属于当前窗口的内部模型参数名。
        parameter_names = backbone_store.names_for_layers(layer_indices)

        # 生产路径不允许空窗口或部分覆盖，否则参数来源与模型执行层已经错位。
        if len(parameter_names) != window_load_plan.tensor_count:
            raise ValueError(
                f"Backbone store does not fully cover resident window {window.layer_indices}: "
                f"store_tensors={len(parameter_names)} plan_tensors={window_load_plan.tensor_count}"
            )

        # subset 只创建当前窗口可见 view，不复制完整主干 CPU bucket storage。
        result = backbone_store.subset(parameter_names), window_load_plan
        cached_windows[layer_indices] = result
        return result

    # 返回生产训练专用 factory。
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


def _load_store_with_transfer_slots(
        model: nn.Module,
        store: CpuMasterParameterStore,
        *,
        device: torch.device,
        transfer_pool: LayerParameterTransferPool | None = None,
) -> tuple[LayerParameterTransferPool, tuple[LayerParameterTransferResult, ...], bool]:
    # bucket_indices follows the current store subset, not the layer window shape.
    bucket_indices = store.visible_bucket_indices()
    # owns_transfer_pool 标记当前函数是否为推理窗口创建了临时 pool。
    owns_transfer_pool = transfer_pool is None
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
    try:
        # 按 bucket 链顺序加载窗口内参数。
        for bucket_index in bucket_indices:
            # 没有当前 store 可见参数的 bucket 直接跳过。
            if not store.bucket_names(bucket_index):
                continue
            # load_bucket 发起整段 H2D 并把模型参数绑定到 slot view。
            result = transfer_pool.load_bucket(store, bucket_index=bucket_index)
            # 保存 result，后续等待 ready 或释放 slot。
            results.append(result)
        # 推理 materialize 返回前必须等待全部 bucket H2D 完成。
        for result in results:
            # wait_ready 等待 result.ready_event 并归还 staging slot。
            transfer_pool.wait_ready(result)
    except BaseException:
        # 部分 bucket 已绑定时必须完整回滚，不能把临时 pool 或模型 view 留给下次调用。
        _discard_transfer_materialization(
            model,
            store,
            transfer_pool,
            tuple(results),
            owns_transfer_pool=owns_transfer_pool,
        )
        raise
    # 返回 transfer pool、结果 tuple 及资源所有权。
    return transfer_pool, tuple(results), owns_transfer_pool


def _record_cuda_reuse_event_if_transfer_slot_active(
        active: ActiveResidentWindow,
        device: torch.device,
) -> ReadyEvent | None:
    # 只有 CUDA + transfer slot active 时才需要记录复用 event。
    if not active.transfer_results or device.type != "cuda":
        # 普通路径不需要 slot reuse event。
        return None
    # event 记录当前 stream 上此前所有使用该 slot 参数的工作。
    event = torch.cuda.Event()
    # 在当前 stream 记录 event。
    event.record(torch.cuda.current_stream(device))
    # 返回 ready event，下一次复用 slot 前等待它。
    return CudaReadyEvent(event)


def _release_transfer_slots(active: ActiveResidentWindow, *, reuse_ready_event: ReadyEvent | None = None) -> None:
    # 逐个 transfer result 释放对应参数 slot。
    for result in active.transfer_results:
        # reuse_ready_event 不为空时，slot 下一次 acquire 前会等待它。
        active.transfer_pool.release_loaded_slot(result.slot.slot_id, reuse_ready_event=reuse_ready_event)
    # 临时推理 pool 只属于当前窗口，归还全部 slot 后立即释放设备 ring 和 pinned staging。
    if active.owns_transfer_pool:
        active.transfer_pool.close()


def _discard_transfer_materialization(
        model: nn.Module,
        store: CpuMasterParameterStore,
        transfer_pool: LayerParameterTransferPool,
        transfer_results: tuple[LayerParameterTransferResult, ...],
        *,
        owns_transfer_pool: bool,
) -> None:
    # 已成功绑定的参数 view 全部替换回 meta，解除模型对 transfer slot storage 的引用。
    loaded_names = tuple(name for result in transfer_results for name in result.names)
    if loaded_names:
        store.evict_from_model(model, loaded_names)
    # 等待在途 H2D 并归还每个已取得的参数 slot；wait_ready 同时归还 staging slot。
    for result in transfer_results:
        transfer_pool.wait_ready(result)
        transfer_pool.release_loaded_slot(result.slot.slot_id)
    # 当前窗口临时创建的 pool 由回滚路径负责关闭；共享 pool 继续供其它窗口使用。
    if owns_transfer_pool:
        transfer_pool.close()


def _max_parameter_bucket_bytes(store: CpuMasterParameterStore, bucket_indices: Iterable[int]) -> int:
    # 生产 resident 路径只接受连续 bucket store，不再按 layer 参数量兼容估算。
    bucket_bytes: list[int] = []
    for bucket_index in bucket_indices:
        # 只统计当前 store 可见且有主干参数的 bucket。
        if not store.bucket_names(bucket_index):
            continue
        bucket_bytes.append(store.bucket_storage(bucket_index).numel())
    if not bucket_bytes:
        raise RuntimeError("Cannot size parameter slots without visible parameter buckets")
    return max(bucket_bytes)
