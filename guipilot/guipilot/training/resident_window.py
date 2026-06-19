from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.async_pipeline import CudaReadyEvent, LayerParameterTransferPool, LayerParameterTransferResult, ReadyEvent
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.safetensors_manifest import (
  LayerWindowLoadPlan,
  SafetensorsModelManifest,
  build_safetensors_manifest,
  load_cpu_master_store_from_safetensors,
)
from guipilot.training.schedule import LayerWindow, TrainingScheduleConfig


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
  # transfer_pool 是 H2D 参数 slot pool；非 transfer-slot 路径为 None。
  transfer_pool: LayerParameterTransferPool | None = None
  # transfer_results 记录本窗口每层 H2D 的 ready event 和 slot 信息。
  transfer_results: tuple[LayerParameterTransferResult, ...] = ()

  @property
  def names(self) -> tuple[str, ...]:
    # 参数名直接来自 CPU master store。
    return self.store.names


@dataclass(frozen=True, slots=True)
class _SavedBucketTensor:
  runtime: "_LazyParameterBucketWindow"
  bucket_index: int
  shape: tuple[int, ...]
  stride: tuple[int, ...]
  dtype: torch.dtype
  offset_elements: int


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
    max_materialized_bytes: int | None = None,
    cuda_safety_margin_bytes: int = 1 * 1024**3,
    post_materialize: PostMaterializeHook | None = None,
    use_parameter_transfer_slots: bool = False,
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
    # non_blocking 控制普通 load_to_model/sync_from_model 是否尝试异步 copy。
    self.non_blocking = non_blocking
    # max_materialized_bytes 是单窗口驻留参数上限。
    self.max_materialized_bytes = max_materialized_bytes
    # cuda_safety_margin_bytes 是 materialize 前要求保留的 CUDA 空闲余量。
    self.cuda_safety_margin_bytes = cuda_safety_margin_bytes
    # post_materialize 可在参数加载后执行 QAT 等处理。
    self.post_materialize = post_materialize
    # use_parameter_transfer_slots 控制是否通过 H2D slot pool 加载参数。
    self.use_parameter_transfer_slots = use_parameter_transfer_slots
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
    # expected_bytes 是预计 materialize 到设备的参数字节数。
    expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)
    # materialize 前检查显存/上限是否足够。
    self._assert_materialize_fits(expected_bytes)

    # materialize_started 统计参数进设备的耗时。
    materialize_started = perf_counter()
    # transfer_pool 保存本窗口使用的 H2D slot pool。
    transfer_pool: LayerParameterTransferPool | None = None
    # transfer_results 保存本窗口每层 H2D 结果。
    transfer_results: tuple[LayerParameterTransferResult, ...] = ()
    # transfer slot 路径按层加载到 slot storage。
    if self.use_parameter_transfer_slots:
      # _load_store_with_transfer_slots 会绑定模型参数到 slot view。
      transfer_pool, transfer_results = _load_store_with_transfer_slots(
        self.model,
        store,
        window,
        device=self.device,
        transfer_pool=self.parameter_transfer_pool,
      )
    # 普通路径直接把 store 中所有参数 load_to_model。
    else:
      # store.load_to_model 会把 CPU master 复制到目标 device/dtype。
      store.load_to_model(
        self.model,
        store.names,
        device=self.device,
        dtype=self.dtype,
        non_blocking=self.non_blocking,
      )
    # post_materialize 钩子在参数进入模型设备后执行。
    if self.post_materialize is not None:
      # 钩子可对当前 window 的工作副本做量化/修补。
      self.post_materialize(self.model, window, store.names)
    # 普通 CUDA 路径显式同步，保证统计和状态真实完成。
    if self.device.type == "cuda" and not self.use_parameter_transfer_slots:
      # transfer slot 路径由 ready_event 控制，不在这里全局同步。
      torch.cuda.synchronize(self.device)
    # materialize_seconds 是 materialize 阶段耗时。
    materialize_seconds = perf_counter() - materialize_started

    # materialized 统计当前模型中实际非 meta 的参数数量。
    materialized = _count_materialized_parameters(self.model, store.names)
    # 所有目标参数都必须成功 materialize。
    if materialized.tensor_count != len(store.names):
      # 数量不一致说明某些参数仍在 meta 或替换失败。
      raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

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

  def _assert_materialize_fits(self, expected_bytes: int) -> None:
    # 配置了单窗口驻留上限时先检查逻辑预算。
    if self.max_materialized_bytes is not None and expected_bytes > self.max_materialized_bytes:
      # 超过上限直接拒绝 materialize。
      raise RuntimeError(
        "Resident window exceeds configured materialized limit: "
        f"expected={expected_bytes} limit={self.max_materialized_bytes}"
      )

    # CPU 路径不做 CUDA 显存检查。
    if self.device.type != "cuda":
      # 直接通过。
      return
    # free_bytes 是驱动口径当前空闲显存。
    free_bytes, _ = torch.cuda.mem_get_info(self.device)
    # required_bytes = 预计参数字节 + 安全余量。
    required_bytes = expected_bytes + max(self.cuda_safety_margin_bytes, 0)
    # 空闲不足时先尝试清 PyTorch cache。
    if required_bytes > free_bytes:
      # 释放 caching allocator 中可释放 block。
      torch.cuda.empty_cache()
      # 同步当前 stream，确保释放可见。
      torch.cuda.current_stream(self.device).synchronize()
      # 重新读取空闲显存。
      free_bytes, _ = torch.cuda.mem_get_info(self.device)
    # 清 cache 后仍不足则报错。
    if required_bytes > free_bytes:
      # 错误消息附带 PyTorch 和驱动显存口径。
      raise RuntimeError(
        "Resident window does not fit current CUDA free memory: "
        f"expected={expected_bytes} safety_margin={self.cuda_safety_margin_bytes} free={free_bytes}"
        f"{_cuda_memory_debug_fields(self.device)}"
      )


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
    max_materialized_bytes: int | None = None,
    cuda_safety_margin_bytes: int = 1 * 1024**3,
    post_materialize: PostMaterializeHook | None = None,
    use_parameter_transfer_slots: bool = False,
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
    # non_blocking 控制普通 copy 是否非阻塞。
    self.non_blocking = non_blocking
    # max_materialized_bytes 是多窗口总驻留预算。
    self.max_materialized_bytes = max_materialized_bytes
    # cuda_safety_margin_bytes 是每次新增窗口前要求的显存余量。
    self.cuda_safety_margin_bytes = cuda_safety_margin_bytes
    # post_materialize 是参数加载后的钩子。
    self.post_materialize = post_materialize
    # use_parameter_transfer_slots 控制是否走 H2D slot pool。
    self.use_parameter_transfer_slots = use_parameter_transfer_slots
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
    # 只有启用 transfer slots 且提供共享 pool 时才能真正预取。
    return self.use_parameter_transfer_slots and self.parameter_transfer_pool is not None

  @property
  def supports_lazy_parameter_buckets(self) -> bool:
    return self.use_parameter_transfer_slots and self.parameter_transfer_pool is not None

  def lazy_parameter_window(
    self,
    window: LayerWindow,
    *,
    gradient_capture: object | None = None,
  ) -> "_LazyParameterBucketWindow":
    if not self.supports_lazy_parameter_buckets:
      raise RuntimeError("Lazy parameter buckets require shared parameter transfer slots")
    return _LazyParameterBucketWindow(self, window, gradient_capture=gradient_capture)

  @property
  def free_parameter_transfer_slots(self) -> int:
    # 没有共享 pool 时视为 0。
    if self.parameter_transfer_pool is None:
      # 普通 materialize 路径不暴露 transfer slot 数。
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
        raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(active.names)} tensors for window {window_index}")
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
    # 检查多窗口总预算和当前显存是否足够。
    self._assert_materialize_fits(expected_bytes)

    # materialize_started 统计参数进入设备耗时。
    materialize_started = perf_counter()
    # transfer_pool 是本窗口使用的 H2D pool。
    transfer_pool: LayerParameterTransferPool | None = None
    # transfer_results 记录每层 transfer result。
    transfer_results: tuple[LayerParameterTransferResult, ...] = ()
    # transfer slot 路径按层加载并等待 ready。
    if self.use_parameter_transfer_slots:
      # wait_for_ready=True 表示 materialize_window 返回前 H2D 已完成。
      transfer_pool, transfer_results = _load_store_with_transfer_slots(
        self.model,
        store,
        window,
        device=self.device,
        transfer_pool=self.parameter_transfer_pool,
        wait_for_ready=True,
      )
    # 普通路径一次性 load_to_model。
    else:
      # 将当前窗口所有参数加载到模型设备。
      store.load_to_model(
        self.model,
        store.names,
        device=self.device,
        dtype=self.dtype,
        non_blocking=self.non_blocking,
      )
    # 执行 post_materialize 钩子。
    if self.post_materialize is not None:
      # 钩子可以对当前 window working copy 做 QAT 等处理。
      self.post_materialize(self.model, window, store.names)
    # 普通 CUDA 路径同步确保 materialize 完成。
    if self.device.type == "cuda" and not self.use_parameter_transfer_slots:
      # transfer slot 路径由 result ready event 控制。
      torch.cuda.synchronize(self.device)
    # materialize_seconds 是 materialize 耗时。
    materialize_seconds = perf_counter() - materialize_started

    # 统计模型中真正 materialized 的参数。
    materialized = _count_materialized_parameters(self.model, store.names)
    # 所有 store 参数都必须非 meta。
    if materialized.tensor_count != len(store.names):
      # 数量不一致说明 materialize 失败。
      raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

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
      raise RuntimeError("Layer prefetch requires use_parameter_transfer_slots=True and a shared transfer pool")

    # 加载 CPU master store。
    load_started = perf_counter()
    # store/plan 来自 store_factory。
    store, plan = self.store_factory(window)
    # load_seconds 是 CPU master 加载耗时。
    load_seconds = perf_counter() - load_started
    # expected_bytes 是该预取窗口预计驻留字节。
    expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)
    # 预取也要占用未来驻留预算。
    self._assert_materialize_fits(expected_bytes)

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
      raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for prefetched window {active.window.index}")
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

  def _assert_materialize_fits(self, additional_bytes: int) -> None:
    # expected_total 是已有 active/prefetched 加上本次新增后的预计驻留字节。
    expected_total = self.expected_materialized_bytes + additional_bytes
    # 配置了总驻留上限时先做逻辑检查。
    if self.max_materialized_bytes is not None and expected_total > self.max_materialized_bytes:
      # 超过总上限直接拒绝新增窗口。
      raise RuntimeError(
        "Resident windows exceed configured materialized limit: "
        f"expected_total={expected_total} limit={self.max_materialized_bytes}"
      )
    # CPU 路径不需要 CUDA 显存检查。
    if self.device.type != "cuda":
      # 直接通过。
      return
    # free_bytes 是当前驱动口径空闲显存。
    free_bytes, _ = torch.cuda.mem_get_info(self.device)
    # required_bytes 只针对本次新增窗口和安全余量。
    required_bytes = additional_bytes + max(self.cuda_safety_margin_bytes, 0)
    # 空闲不足时尝试清理 PyTorch cache。
    if required_bytes > free_bytes:
      # 释放 caching allocator 可回收显存。
      torch.cuda.empty_cache()
      # 同步当前 stream，确保释放可见。
      torch.cuda.current_stream(self.device).synchronize()
      # 重新读取空闲显存。
      free_bytes, _ = torch.cuda.mem_get_info(self.device)
    # 清理后仍不足则报错。
    if required_bytes > free_bytes:
      # 错误包含 active/prefetched 窗口和 transfer slot 状态。
      raise RuntimeError(
        "Resident window does not fit current CUDA free memory: "
        f"additional={additional_bytes} safety_margin={self.cuda_safety_margin_bytes} free={free_bytes}"
        f" expected_materialized={self.expected_materialized_bytes}"
        f" active_windows={self.active_windows}"
        f" prefetched_windows={self.prefetched_windows}"
        f" free_parameter_transfer_slots={self.free_parameter_transfer_slots}"
        f"{_cuda_memory_debug_fields(self.device)}"
      )


class _LazyParameterBucketWindow:
  def __init__(
    self,
    manager: MultiLayerWindowResidentManager,
    window: LayerWindow,
    *,
    gradient_capture: object | None,
  ) -> None:
    self.manager = manager
    self.window = window
    self.gradient_capture = gradient_capture
    self.active: ActiveResidentWindow | None = None
    self._handles: list[object] = []
    self._results_by_bucket: dict[int, LayerParameterTransferResult] = {}
    self._ready_buckets: set[int] = set()
    self._post_materialized_buckets: set[int] = set()
    self._released_buckets: set[int] = set()
    self._backward_release_registered_buckets: set[int] = set()
    self._pending_backward_buckets: set[int] = set()
    self._visible_bucket_indices: tuple[int, ...] = ()
    self._bucket_position: dict[int, int] = {}
    self._bucket_indices_by_module_id: dict[int, tuple[int, ...]] = {}
    self._prefetch_cursor_position = 0
    self._defer_close_until_backward = False
    self._saved_tensor_hooks_active = False
    self._grad_saved_tensor_release_enabled = False
    self._closed = False

  def __enter__(self) -> ActiveResidentWindow:
    window_index = self.window.index
    if window_index in self.manager._active or window_index in self.manager._prefetched:
      raise RuntimeError(f"Window {window_index} is already active or prefetched")
    load_started = perf_counter()
    store, plan = self.manager.store_factory(self.window)
    load_seconds = perf_counter() - load_started
    expected_bytes = _expected_materialized_bytes(store, plan, self.manager.dtype)
    self.manager._assert_materialize_fits(expected_bytes)
    self.manager._expected_bytes_by_window[window_index] = expected_bytes
    self._visible_bucket_indices = store.visible_bucket_indices()
    self._bucket_position = {bucket_index: position for position, bucket_index in enumerate(self._visible_bucket_indices)}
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
    for handle in self._handles:
      remove = getattr(handle, "remove", None)
      if remove is not None:
        remove()
    self._handles.clear()
    active = self.active
    if active is None:
      return
    grad_deferred = torch.is_grad_enabled() and self.gradient_capture is not None
    if grad_deferred and not self._grad_saved_tensor_release_enabled:
      self._defer_close_until_backward = True
      self._finish_deferred_close_if_done()
      return
    started = perf_counter()
    for bucket_index in tuple(self._results_by_bucket):
      self._release_bucket(bucket_index, wait_ready=True, prefetch_after_release=False)
    stats = _replace_stats(active.stats, evict_seconds=perf_counter() - started)
    if grad_deferred:
      self._defer_close_until_backward = True
      active.stats = stats
      self._finish_deferred_close_if_done()
    else:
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
      ordered = tuple(bucket_index for bucket_index in self._visible_bucket_indices if bucket_index in bucket_indices)
      self._bucket_indices_by_module_id[id(module)] = ordered
      self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(ordered)))

  def _make_pre_hook(self, bucket_indices: tuple[int, ...]):
    def hook(module: nn.Module, inputs: tuple[object, ...]) -> None:
      del module, inputs
      self.ensure_buckets(bucket_indices)

    return hook

  def ensure_buckets(self, bucket_indices: Iterable[int]) -> None:
    requested = tuple(int(bucket_index) for bucket_index in bucket_indices)
    if not requested:
      return
    if not torch.is_grad_enabled() or self._saved_tensor_hooks_active:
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
    if self.gradient_capture is None:
      yield
      return
    previous = self._saved_tensor_hooks_active
    self._saved_tensor_hooks_active = True
    self._grad_saved_tensor_release_enabled = True
    try:
      with torch.autograd.graph.saved_tensors_hooks(self._pack_saved_tensor, self._unpack_saved_tensor):
        yield
    finally:
      self._saved_tensor_hooks_active = previous

  def _ensure_bucket_ready(self, bucket_index: int, *, register_gradient_hooks: bool) -> None:
    if bucket_index in self._ready_buckets:
      return
    result = self._results_by_bucket.get(bucket_index)
    if result is None:
      result = self._start_bucket_transfer(bucket_index, block=True)
    pool = self._require_transfer_pool()
    pool.wait_ready(result)
    self._ready_buckets.add(bucket_index)
    self._run_post_materialize_for_bucket(bucket_index)
    if register_gradient_hooks:
      self._register_gradient_hooks_for_ready_bucket(bucket_index)

  def _prefetch_until_full(self) -> None:
    while (
      self._prefetch_cursor_position < len(self._visible_bucket_indices)
      and self.manager.free_parameter_transfer_slots > 0
    ):
      bucket_index = self._visible_bucket_indices[self._prefetch_cursor_position]
      self._prefetch_cursor_position += 1
      if bucket_index in self._released_buckets or bucket_index in self._results_by_bucket:
        continue
      self._start_bucket_transfer(bucket_index, block=False)

  def _start_bucket_transfer(self, bucket_index: int, *, block: bool) -> LayerParameterTransferResult:
    active = self._require_active()
    pool = self._require_transfer_pool()
    result = pool.load_bucket(active.store, bucket_index=bucket_index, block=block)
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

  def _register_gradient_hooks_for_ready_bucket(self, bucket_index: int) -> None:
    if self.gradient_capture is None:
      return
    register = getattr(self.gradient_capture, "register_active_window", None)
    if register is not None:
      register(self.manager.model, self._require_active())
    register_callback = getattr(self.gradient_capture, "register_bucket_complete_callback", None)
    if register_callback is not None and bucket_index not in self._backward_release_registered_buckets:
      self._backward_release_registered_buckets.add(bucket_index)
      self._pending_backward_buckets.add(bucket_index)
      register_callback(bucket_index, lambda bucket_index=bucket_index: self._release_bucket_after_backward(bucket_index))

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

  def _release_bucket_after_backward(self, bucket_index: int) -> None:
    self._pending_backward_buckets.discard(int(bucket_index))
    self._release_bucket(bucket_index, wait_ready=False, prefetch_after_release=True)
    self._finish_deferred_close_if_done()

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
    self._finish_deferred_close_if_done()

  def _record_reuse_ready_event(self) -> ReadyEvent | None:
    if self.manager.device.type != "cuda":
      return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(self.manager.device))
    return CudaReadyEvent(event)

  def _finish_deferred_close_if_done(self) -> None:
    if (
      not self._defer_close_until_backward
      or self.active is None
      or self._results_by_bucket
      or self._pending_backward_buckets
    ):
      return
    active = self.active
    self.manager._active.pop(active.window.index, None)
    self.manager._expected_bytes_by_window.pop(active.window.index, None)
    self.active = None

  def _pack_saved_tensor(self, tensor: torch.Tensor):
    bucket_index = self._bucket_index_for_tensor(tensor)
    if bucket_index is None:
      return tensor
    result = self._results_by_bucket[bucket_index]
    pool = self._require_transfer_pool()
    slot_storage = pool.slot_storage(result.slot.slot_id)
    element_size = int(tensor.element_size())
    offset_bytes = int(tensor.data_ptr()) - int(slot_storage.data_ptr())
    if offset_bytes < 0 or offset_bytes % element_size != 0:
      return tensor
    return _SavedBucketTensor(
      runtime=self,
      bucket_index=int(bucket_index),
      shape=tuple(int(dim) for dim in tensor.shape),
      stride=tuple(int(stride) for stride in tensor.stride()),
      dtype=tensor.dtype,
      offset_elements=offset_bytes // element_size,
    )

  def _unpack_saved_tensor(self, packed):
    if not isinstance(packed, _SavedBucketTensor):
      return packed
    return packed.runtime._unpack_bucket_tensor(packed)

  def _unpack_bucket_tensor(self, packed: _SavedBucketTensor) -> torch.Tensor:
    self._ensure_bucket_ready(int(packed.bucket_index), register_gradient_hooks=False)
    result = self._results_by_bucket[int(packed.bucket_index)]
    slot_storage = self._require_transfer_pool().slot_storage(result.slot.slot_id)
    typed_storage = slot_storage.view(packed.dtype)
    return torch.as_strided(
      typed_storage,
      size=packed.shape,
      stride=packed.stride,
      storage_offset=packed.offset_elements,
    )

  def _bucket_index_for_tensor(self, tensor: torch.Tensor) -> int | None:
    if tensor.is_meta:
      return None
    tensor_ptr = int(tensor.data_ptr())
    tensor_bytes = int(tensor.numel()) * int(tensor.element_size())
    for bucket_index, result in self._results_by_bucket.items():
      slot_storage = self._require_transfer_pool().slot_storage(result.slot.slot_id)
      if tensor.device != slot_storage.device:
        continue
      start = int(slot_storage.data_ptr())
      end = start + int(slot_storage.numel())
      if start <= tensor_ptr and tensor_ptr + tensor_bytes <= end:
        return int(bucket_index)
    return None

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
  pin_backbone_layers: int = 0,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
  post_materialize: PostMaterializeHook | None = None,
  use_parameter_transfer_slots: bool = False,
  parameter_transfer_pool: LayerParameterTransferPool | None = None,
) -> LayerWindowResidentManager:
  # manifest 描述 Qwen safetensors 内每个参数的文件和层归属。
  manifest = build_safetensors_manifest(model_path)
  # 构造单窗口 resident manager。
  return LayerWindowResidentManager(
    model,
    schedule,
    _qwen_store_factory(manifest, dtype=dtype, pin_backbone_layers=pin_backbone_layers),
    device=device,
    dtype=dtype,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
    post_materialize=post_materialize,
    use_parameter_transfer_slots=use_parameter_transfer_slots,
    parameter_transfer_pool=parameter_transfer_pool,
  )


def build_qwen_safetensors_multi_resident_manager(
  model: nn.Module,
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  schedule: TrainingScheduleConfig = TrainingScheduleConfig(),
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  pin_backbone_layers: int = 0,
  override_store: CpuMasterParameterStore | None = None,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
  post_materialize: PostMaterializeHook | None = None,
  use_parameter_transfer_slots: bool = False,
  parameter_transfer_pool: LayerParameterTransferPool | None = None,
) -> MultiLayerWindowResidentManager:
  # manifest 描述 Qwen safetensors 参数布局。
  manifest = build_safetensors_manifest(model_path)
  # 构造多窗口 resident manager。
  return MultiLayerWindowResidentManager(
    model,
    schedule,
    _qwen_store_factory(manifest, dtype=dtype, pin_backbone_layers=pin_backbone_layers, override_store=override_store),
    device=device,
    dtype=dtype,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
    post_materialize=post_materialize,
    use_parameter_transfer_slots=use_parameter_transfer_slots,
    parameter_transfer_pool=parameter_transfer_pool,
  )


def _qwen_store_factory(
  manifest: SafetensorsModelManifest,
  *,
  dtype: torch.dtype,
  pin_backbone_layers: int,
  override_store: CpuMasterParameterStore | None = None,
) -> WindowStoreFactory:
  # factory 延迟到具体 window materialize 时才加载对应层参数。
  def factory(window: LayerWindow) -> tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]:
    # plan 描述该 window 需要从哪些 safetensors 文件读取哪些参数。
    plan = manifest.load_plan_for_layers(window.layer_indices)
    # override_store 用于 resume 或测试中优先使用已有 CPU master 参数。
    if override_store is not None:
      # override_names 是 override store 中覆盖当前 window 的参数名。
      override_names = override_store.names_for_layers(window.layer_indices)
      # 有覆盖参数时，必须完整覆盖该 window。
      if override_names:
        # partial overlap 会导致同一 window 参数来源混杂。
        if len(override_names) != plan.tensor_count:
          # 直接报错，要求调用方修正 checkpoint/store。
          raise ValueError(
            f"Override store partially overlaps resident window {window.layer_indices}: "
            f"override_tensors={len(override_names)} plan_tensors={plan.tensor_count}"
          )
        # 返回 override store 的子集和原始 plan。
        return override_store.subset(override_names), plan
    # 没有 override 时从 safetensors 加载该窗口 CPU master。
    store = load_cpu_master_store_from_safetensors(
      manifest,
      layer_indices=window.layer_indices,
      dtype=dtype,
      model_name_prefix="qwen.",
      pin_backbone_layers=pin_backbone_layers,
    )
    # 返回 store 和 load plan。
    return store, plan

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
    # max_layer_bytes 实际表示单个参数 bucket slot 的最大字节数，至少为 1。
    max_layer_bytes = max(1, _max_parameter_bucket_bytes(store, bucket_indices))
    # 临时 pool 容量等于 bucket 数，保证当前窗口所有 bucket 可同时装载。
    transfer_pool = LayerParameterTransferPool(
      model,
      capacity_layers=max(1, len(bucket_indices)),
      max_layer_bytes=max_layer_bytes,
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


def _max_layer_bytes(store: CpuMasterParameterStore) -> int:
  # bytes_by_layer 累计每层参数字节数。
  bytes_by_layer: dict[int, int] = {}
  # 遍历 store 中所有参数。
  for name in store.names:
    # spec 保存参数层号和元素数。
    spec = store.spec(name)
    # 非主干或无层号参数不参与按层 transfer slot 容量估算。
    if spec.layer_index is None:
      # 跳过无 layer_index 参数。
      continue
    # tensor 是 CPU master 参数。
    tensor = store.tensor(name)
    # 累加该层参数字节数。
    bytes_by_layer[spec.layer_index] = bytes_by_layer.get(spec.layer_index, 0) + tensor.numel() * tensor.element_size()
  # 返回单层最大字节数；空 store 返回 0。
  return max(bytes_by_layer.values(), default=0)


def _max_parameter_bucket_bytes(store: CpuMasterParameterStore, bucket_indices: Iterable[int]) -> int:
  # 按 bucket storage 的真实字节数估算单 slot 容量。
  bucket_bytes = []
  for bucket_index in bucket_indices:
    # 只统计当前 store 可见且有主干参数的 bucket。
    if not store.bucket_names(bucket_index):
      continue
    bucket_bytes.append(store.bucket_storage(bucket_index).numel())
  return max(bucket_bytes, default=_max_layer_bytes(store))
