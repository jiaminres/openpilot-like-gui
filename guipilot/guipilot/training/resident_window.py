from __future__ import annotations

from collections.abc import Callable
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
  window_index: int
  layer_indices: tuple[int, ...]
  names: tuple[str, ...]
  tensor_count: int
  total_params: int
  load_seconds: float
  materialize_seconds: float
  sync_seconds: float = 0.0
  evict_seconds: float = 0.0


@dataclass(slots=True)
class ActiveResidentWindow:
  window: LayerWindow
  store: CpuMasterParameterStore
  plan: LayerWindowLoadPlan | None
  stats: ResidentWindowStats
  transfer_pool: LayerParameterTransferPool | None = None
  transfer_results: tuple[LayerParameterTransferResult, ...] = ()

  @property
  def names(self) -> tuple[str, ...]:
    return self.store.names


def _cuda_memory_debug_fields(device: torch.device) -> str:
  if device.type != "cuda":
    return ""
  free_bytes, total_bytes = torch.cuda.mem_get_info(device)
  allocated = int(torch.cuda.memory_allocated(device))
  reserved = int(torch.cuda.memory_reserved(device))
  peak_allocated = int(torch.cuda.max_memory_allocated(device))
  peak_reserved = int(torch.cuda.max_memory_reserved(device))
  used = int(total_bytes) - int(free_bytes)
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
  """Owns the lifecycle of one materialized backbone layer window."""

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
    schedule.validate()
    self.model = model
    self.schedule = schedule
    self.store_factory = store_factory
    self.device = _resolve_device(device)
    self.dtype = dtype
    self.non_blocking = non_blocking
    self.max_materialized_bytes = max_materialized_bytes
    self.cuda_safety_margin_bytes = cuda_safety_margin_bytes
    self.post_materialize = post_materialize
    self.use_parameter_transfer_slots = use_parameter_transfer_slots
    self.parameter_transfer_pool = parameter_transfer_pool
    self._active: ActiveResidentWindow | None = None

  @property
  def active(self) -> ActiveResidentWindow | None:
    return self._active

  def ensure_layer_resident(self, layer_index: int) -> ActiveResidentWindow:
    for window in self.schedule.windows():
      if layer_index in window.layer_indices:
        if self._active is not None and layer_index in self._active.window.layer_indices:
          return self._active
        return self.materialize_window(window.index)
    raise ValueError(f"layer_index must be in [0, {self.schedule.num_layers - 1}]")

  def materialize_window(self, window_index: int, *, evict_existing: bool = True) -> ActiveResidentWindow:
    windows = self.schedule.windows()
    if window_index < 0 or window_index >= len(windows):
      raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")
    if self._active is not None:
      if self._active.window.index == window_index:
        return self._active
      if not evict_existing:
        raise RuntimeError(f"Window {self._active.window.index} is already resident")
      self.evict_active()

    window = windows[window_index]
    load_started = perf_counter()
    store, plan = self.store_factory(window)
    load_seconds = perf_counter() - load_started
    expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)
    self._assert_materialize_fits(expected_bytes)

    materialize_started = perf_counter()
    transfer_pool: LayerParameterTransferPool | None = None
    transfer_results: tuple[LayerParameterTransferResult, ...] = ()
    if self.use_parameter_transfer_slots:
      transfer_pool, transfer_results = _load_store_with_transfer_slots(
        self.model,
        store,
        window,
        device=self.device,
        transfer_pool=self.parameter_transfer_pool,
      )
    else:
      store.load_to_model(
        self.model,
        store.names,
        device=self.device,
        dtype=self.dtype,
        non_blocking=self.non_blocking,
      )
    if self.post_materialize is not None:
      self.post_materialize(self.model, window, store.names)
    if self.device.type == "cuda" and not self.use_parameter_transfer_slots:
      torch.cuda.synchronize(self.device)
    materialize_seconds = perf_counter() - materialize_started

    materialized = _count_materialized_parameters(self.model, store.names)
    if materialized.tensor_count != len(store.names):
      raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

    stats = ResidentWindowStats(
      window_index=window.index,
      layer_indices=window.layer_indices,
      names=store.names,
      tensor_count=materialized.tensor_count,
      total_params=materialized.total_params,
      load_seconds=load_seconds,
      materialize_seconds=materialize_seconds,
    )
    self._active = ActiveResidentWindow(
      window=window,
      store=store,
      plan=plan,
      stats=stats,
      transfer_pool=transfer_pool,
      transfer_results=transfer_results,
    )
    return self._active

  def sync_active_to_cpu(self) -> ResidentWindowStats:
    if self._active is None:
      raise RuntimeError("No active resident window to sync")
    started = perf_counter()
    self._active.store.sync_from_model(self.model, self._active.names, non_blocking=self.non_blocking)
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)
    sync_seconds = perf_counter() - started
    self._active.stats = _replace_stats(self._active.stats, sync_seconds=sync_seconds)
    return self._active.stats

  def evict_active(self) -> ResidentWindowStats | None:
    if self._active is None:
      return None

    active = self._active
    started = perf_counter()
    active.store.evict_from_model(self.model, active.names)
    reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
    if self.device.type == "cuda" and reuse_ready_event is None:
      torch.cuda.current_stream(self.device).synchronize()
    evict_seconds = perf_counter() - started

    evicted_count = _count_meta_parameters(self.model, active.names)
    if evicted_count != len(active.names):
      raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for window {active.window.index}")

    _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
    stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
    self._active = None
    del active
    return stats

  def close(self) -> None:
    self.evict_active()

  def _assert_materialize_fits(self, expected_bytes: int) -> None:
    if self.max_materialized_bytes is not None and expected_bytes > self.max_materialized_bytes:
      raise RuntimeError(
        "Resident window exceeds configured materialized limit: "
        f"expected={expected_bytes} limit={self.max_materialized_bytes}"
      )

    if self.device.type != "cuda":
      return
    free_bytes, _ = torch.cuda.mem_get_info(self.device)
    required_bytes = expected_bytes + max(self.cuda_safety_margin_bytes, 0)
    if required_bytes > free_bytes:
      torch.cuda.empty_cache()
      torch.cuda.current_stream(self.device).synchronize()
      free_bytes, _ = torch.cuda.mem_get_info(self.device)
    if required_bytes > free_bytes:
      raise RuntimeError(
        "Resident window does not fit current CUDA free memory: "
        f"expected={expected_bytes} safety_margin={self.cuda_safety_margin_bytes} free={free_bytes}"
        f"{_cuda_memory_debug_fields(self.device)}"
      )


class MultiLayerWindowResidentManager:
  """Owns multiple concurrently materialized backbone layer windows."""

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
    schedule.validate()
    self.model = model
    self.schedule = schedule
    self.store_factory = store_factory
    self.device = _resolve_device(device)
    self.dtype = dtype
    self.non_blocking = non_blocking
    self.max_materialized_bytes = max_materialized_bytes
    self.cuda_safety_margin_bytes = cuda_safety_margin_bytes
    self.post_materialize = post_materialize
    self.use_parameter_transfer_slots = use_parameter_transfer_slots
    self.parameter_transfer_pool = parameter_transfer_pool
    self._active: dict[int, ActiveResidentWindow] = {}
    self._prefetched: dict[int, ActiveResidentWindow] = {}
    self._expected_bytes_by_window: dict[int, int] = {}

  @property
  def active_windows(self) -> tuple[int, ...]:
    return tuple(sorted(self._active))

  @property
  def prefetched_windows(self) -> tuple[int, ...]:
    return tuple(sorted(self._prefetched))

  @property
  def active(self) -> dict[int, ActiveResidentWindow]:
    return dict(self._active)

  @property
  def prefetch_enabled(self) -> bool:
    return self.use_parameter_transfer_slots and self.parameter_transfer_pool is not None

  @property
  def free_parameter_transfer_slots(self) -> int:
    if self.parameter_transfer_pool is None:
      return 0
    return self.parameter_transfer_pool.free_parameter_slots

  @property
  def expected_materialized_bytes(self) -> int:
    return sum(self._expected_bytes_by_window.values())

  def window_for_layer(self, layer_index: int) -> LayerWindow:
    for window in self.schedule.windows():
      if layer_index in window.layer_indices:
        return window
    raise ValueError(f"layer_index must be in [0, {self.schedule.num_layers - 1}]")

  def ensure_layer_resident(self, layer_index: int) -> ActiveResidentWindow:
    return self.materialize_window(self.window_for_layer(layer_index).index)

  def materialize_window(self, window_index: int) -> ActiveResidentWindow:
    windows = self.schedule.windows()
    if window_index < 0 or window_index >= len(windows):
      raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")
    return self.materialize_layer_window(windows[window_index])

  def materialize_layer_window(self, window: LayerWindow) -> ActiveResidentWindow:
    window_index = window.index
    if window_index in self._active:
      return self._active[window_index]
    if window_index in self._prefetched:
      active = self._prefetched.pop(window_index)
      materialize_started = perf_counter()
      _wait_transfer_results(active)
      if self.post_materialize is not None:
        self.post_materialize(self.model, active.window, active.names)
      materialize_seconds = perf_counter() - materialize_started
      materialized = _count_materialized_parameters(self.model, active.names)
      if materialized.tensor_count != len(active.names):
        raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(active.names)} tensors for window {window_index}")
      active.stats = _replace_stats(active.stats, materialize_seconds=materialize_seconds)
      self._active[window_index] = active
      return active
    load_started = perf_counter()
    store, plan = self.store_factory(window)
    load_seconds = perf_counter() - load_started
    expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)
    self._assert_materialize_fits(expected_bytes)

    materialize_started = perf_counter()
    transfer_pool: LayerParameterTransferPool | None = None
    transfer_results: tuple[LayerParameterTransferResult, ...] = ()
    if self.use_parameter_transfer_slots:
      transfer_pool, transfer_results = _load_store_with_transfer_slots(
        self.model,
        store,
        window,
        device=self.device,
        transfer_pool=self.parameter_transfer_pool,
        wait_for_ready=True,
      )
    else:
      store.load_to_model(
        self.model,
        store.names,
        device=self.device,
        dtype=self.dtype,
        non_blocking=self.non_blocking,
      )
    if self.post_materialize is not None:
      self.post_materialize(self.model, window, store.names)
    if self.device.type == "cuda" and not self.use_parameter_transfer_slots:
      torch.cuda.synchronize(self.device)
    materialize_seconds = perf_counter() - materialize_started

    materialized = _count_materialized_parameters(self.model, store.names)
    if materialized.tensor_count != len(store.names):
      raise RuntimeError(f"Materialized {materialized.tensor_count}/{len(store.names)} tensors for window {window_index}")

    stats = ResidentWindowStats(
      window_index=window.index,
      layer_indices=window.layer_indices,
      names=store.names,
      tensor_count=materialized.tensor_count,
      total_params=materialized.total_params,
      load_seconds=load_seconds,
      materialize_seconds=materialize_seconds,
    )
    active = ActiveResidentWindow(
      window=window,
      store=store,
      plan=plan,
      stats=stats,
      transfer_pool=transfer_pool,
      transfer_results=transfer_results,
    )
    self._active[window_index] = active
    self._expected_bytes_by_window[window_index] = expected_bytes
    return active

  def prefetch_layer_window(self, window: LayerWindow, *, block: bool = False) -> ActiveResidentWindow:
    window_index = window.index
    if window_index in self._active:
      return self._active[window_index]
    if window_index in self._prefetched:
      return self._prefetched[window_index]
    if not self.prefetch_enabled:
      raise RuntimeError("Layer prefetch requires use_parameter_transfer_slots=True and a shared transfer pool")

    load_started = perf_counter()
    store, plan = self.store_factory(window)
    load_seconds = perf_counter() - load_started
    expected_bytes = _expected_materialized_bytes(store, plan, self.dtype)
    self._assert_materialize_fits(expected_bytes)

    transfer_pool, transfer_results = _load_store_with_transfer_slots(
      self.model,
      store,
      window,
      device=self.device,
      transfer_pool=self.parameter_transfer_pool,
      wait_for_ready=False,
      block=block,
    )
    stats = ResidentWindowStats(
      window_index=window.index,
      layer_indices=window.layer_indices,
      names=store.names,
      tensor_count=len(store.names),
      total_params=sum(store.spec(name).numel for name in store.names),
      load_seconds=load_seconds,
      materialize_seconds=0.0,
    )
    active = ActiveResidentWindow(
      window=window,
      store=store,
      plan=plan,
      stats=stats,
      transfer_pool=transfer_pool,
      transfer_results=transfer_results,
    )
    self._prefetched[window_index] = active
    self._expected_bytes_by_window[window_index] = expected_bytes
    return active

  def sync_window_to_cpu(self, window_index: int) -> ResidentWindowStats:
    active = self._active.get(window_index)
    if active is None:
      raise RuntimeError(f"Window {window_index} is not resident")
    started = perf_counter()
    active.store.sync_from_model(self.model, active.names, non_blocking=self.non_blocking)
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)
    sync_seconds = perf_counter() - started
    active.stats = _replace_stats(active.stats, sync_seconds=sync_seconds)
    return active.stats

  def evict_window(self, window_index: int) -> ResidentWindowStats | None:
    active = self._active.get(window_index)
    if active is None and window_index in self._prefetched:
      return self._evict_prefetched_window(window_index)
    if active is None:
      return None

    started = perf_counter()
    active.store.evict_from_model(self.model, active.names)
    reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
    if self.device.type == "cuda" and reuse_ready_event is None:
      torch.cuda.current_stream(self.device).synchronize()
    evict_seconds = perf_counter() - started
    evicted_count = _count_meta_parameters(self.model, active.names)
    if evicted_count != len(active.names):
      raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for window {active.window.index}")

    _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
    self._active.pop(window_index, None)
    self._expected_bytes_by_window.pop(window_index, None)
    stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
    del active
    return stats

  def evict_except(self, keep_window_indices: set[int] | frozenset[int]) -> tuple[ResidentWindowStats, ...]:
    evicted: list[ResidentWindowStats] = []
    for window_index in tuple(self.active_windows):
      if window_index not in keep_window_indices:
        stats = self.evict_window(window_index)
        if stats is not None:
          evicted.append(stats)
    return tuple(evicted)

  def close(self) -> None:
    for window_index in tuple(self.prefetched_windows):
      self._evict_prefetched_window(window_index)
    for window_index in tuple(self.active_windows):
      self.evict_window(window_index)

  def _evict_prefetched_window(self, window_index: int) -> ResidentWindowStats | None:
    active = self._prefetched.get(window_index)
    if active is None:
      return None
    started = perf_counter()
    _wait_transfer_results(active)
    active.store.evict_from_model(self.model, active.names)
    reuse_ready_event = _record_cuda_reuse_event_if_transfer_slot_active(active, self.device)
    if self.device.type == "cuda" and reuse_ready_event is None:
      torch.cuda.current_stream(self.device).synchronize()
    evict_seconds = perf_counter() - started
    evicted_count = _count_meta_parameters(self.model, active.names)
    if evicted_count != len(active.names):
      raise RuntimeError(f"Evicted {evicted_count}/{len(active.names)} tensors for prefetched window {active.window.index}")
    _release_transfer_slots(active, reuse_ready_event=reuse_ready_event)
    self._prefetched.pop(window_index, None)
    self._expected_bytes_by_window.pop(window_index, None)
    stats = _replace_stats(active.stats, evict_seconds=evict_seconds)
    del active
    return stats

  def _assert_materialize_fits(self, additional_bytes: int) -> None:
    expected_total = self.expected_materialized_bytes + additional_bytes
    if self.max_materialized_bytes is not None and expected_total > self.max_materialized_bytes:
      raise RuntimeError(
        "Resident windows exceed configured materialized limit: "
        f"expected_total={expected_total} limit={self.max_materialized_bytes}"
      )
    if self.device.type != "cuda":
      return
    free_bytes, _ = torch.cuda.mem_get_info(self.device)
    required_bytes = additional_bytes + max(self.cuda_safety_margin_bytes, 0)
    if required_bytes > free_bytes:
      torch.cuda.empty_cache()
      torch.cuda.current_stream(self.device).synchronize()
      free_bytes, _ = torch.cuda.mem_get_info(self.device)
    if required_bytes > free_bytes:
      raise RuntimeError(
        "Resident window does not fit current CUDA free memory: "
        f"additional={additional_bytes} safety_margin={self.cuda_safety_margin_bytes} free={free_bytes}"
        f" expected_materialized={self.expected_materialized_bytes}"
        f" active_windows={self.active_windows}"
        f" prefetched_windows={self.prefetched_windows}"
        f" free_parameter_transfer_slots={self.free_parameter_transfer_slots}"
        f"{_cuda_memory_debug_fields(self.device)}"
      )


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
  manifest = build_safetensors_manifest(model_path)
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
  manifest = build_safetensors_manifest(model_path)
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
  def factory(window: LayerWindow) -> tuple[CpuMasterParameterStore, LayerWindowLoadPlan | None]:
    plan = manifest.load_plan_for_layers(window.layer_indices)
    if override_store is not None:
      override_names = override_store.names_for_layers(window.layer_indices)
      if override_names:
        if len(override_names) != plan.tensor_count:
          raise ValueError(
            f"Override store partially overlaps resident window {window.layer_indices}: "
            f"override_tensors={len(override_names)} plan_tensors={plan.tensor_count}"
          )
        return override_store.subset(override_names), plan
    store = load_cpu_master_store_from_safetensors(
      manifest,
      layer_indices=window.layer_indices,
      dtype=dtype,
      model_name_prefix="qwen.",
      pin_backbone_layers=pin_backbone_layers,
    )
    return store, plan

  return factory


@dataclass(frozen=True, slots=True)
class _MaterializedCount:
  tensor_count: int
  total_params: int


def _count_materialized_parameters(model: nn.Module, names: tuple[str, ...]) -> _MaterializedCount:
  params = dict(model.named_parameters())
  tensor_count = 0
  total_params = 0
  for name in names:
    parameter = params[name]
    if not parameter.is_meta:
      tensor_count += 1
      total_params += parameter.numel()
  return _MaterializedCount(tensor_count=tensor_count, total_params=total_params)


def _count_meta_parameters(model: nn.Module, names: tuple[str, ...]) -> int:
  params = dict(model.named_parameters())
  return sum(1 for name in names if params[name].is_meta)


def _replace_stats(
  stats: ResidentWindowStats,
  *,
  materialize_seconds: float | None = None,
  sync_seconds: float | None = None,
  evict_seconds: float | None = None,
) -> ResidentWindowStats:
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
  resolved = torch.device(device)
  if resolved.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
  return resolved


def _expected_materialized_bytes(
  store: CpuMasterParameterStore,
  plan: LayerWindowLoadPlan | None,
  dtype: torch.dtype,
) -> int:
  if plan is not None:
    return plan.total_params * torch.empty((), dtype=dtype).element_size()
  element_size = torch.empty((), dtype=dtype).element_size()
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
  if transfer_pool is None:
    max_layer_bytes = max(1, _max_layer_bytes(store))
    transfer_pool = LayerParameterTransferPool(
      model,
      capacity_layers=max(1, window.size),
      max_layer_bytes=max_layer_bytes,
      device=device,
    )
  results: list[LayerParameterTransferResult] = []
  for layer_index in window.layer_indices:
    names = store.names_for_layers([layer_index])
    if not names:
      continue
    result = transfer_pool.load_layer(store, layer_index=layer_index, names=names, block=block)
    results.append(result)
  if wait_for_ready:
    for result in results:
      transfer_pool.wait_ready(result)
  return transfer_pool, tuple(results)


def _wait_transfer_results(active: ActiveResidentWindow) -> None:
  if active.transfer_pool is None:
    return
  for result in active.transfer_results:
    active.transfer_pool.wait_ready(result)


def _record_cuda_reuse_event_if_transfer_slot_active(
  active: ActiveResidentWindow,
  device: torch.device,
) -> ReadyEvent | None:
  if active.transfer_pool is None or not active.transfer_results or device.type != "cuda":
    return None
  event = torch.cuda.Event()
  event.record(torch.cuda.current_stream(device))
  return CudaReadyEvent(event)


def _release_transfer_slots(active: ActiveResidentWindow, *, reuse_ready_event: ReadyEvent | None = None) -> None:
  if active.transfer_pool is None:
    return
  for result in active.transfer_results:
    active.transfer_pool.release_loaded_slot(result.slot.slot_id, reuse_ready_event=reuse_ready_event)


def _max_layer_bytes(store: CpuMasterParameterStore) -> int:
  bytes_by_layer: dict[int, int] = {}
  for name in store.names:
    spec = store.spec(name)
    if spec.layer_index is None:
      continue
    tensor = store.tensor(name)
    bytes_by_layer[spec.layer_index] = bytes_by_layer.get(spec.layer_index, 0) + tensor.numel() * tensor.element_size()
  return max(bytes_by_layer.values(), default=0)
