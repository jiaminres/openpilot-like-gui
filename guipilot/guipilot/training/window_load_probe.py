from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import torch

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel
from guipilot.training.safetensors_manifest import (
  LayerWindowLoadPlan,
  build_safetensors_manifest,
  load_cpu_master_store_from_safetensors,
)
from guipilot.training.schedule import TrainingScheduleConfig


@dataclass(frozen=True, slots=True)
class ProcessMemorySnapshot:
  rss_bytes: int

  @property
  def rss_gb(self) -> float:
    return self.rss_bytes / 1_000_000_000


@dataclass(frozen=True, slots=True)
class CudaMemorySnapshot:
  allocated_bytes: int
  reserved_bytes: int
  max_allocated_bytes: int
  max_reserved_bytes: int

  @property
  def allocated_gb(self) -> float:
    return self.allocated_bytes / 1_000_000_000

  @property
  def reserved_gb(self) -> float:
    return self.reserved_bytes / 1_000_000_000


@dataclass(frozen=True, slots=True)
class WindowLoadProbeResult:
  model_path: Path
  window_index: int
  plan: LayerWindowLoadPlan
  loaded: bool
  load_seconds: float
  store_tensor_count: int
  store_total_params: int
  store_backbone_params: int
  memory_before: ProcessMemorySnapshot
  memory_after: ProcessMemorySnapshot

  @property
  def rss_delta_bytes(self) -> int:
    return self.memory_after.rss_bytes - self.memory_before.rss_bytes

  @property
  def rss_delta_gb(self) -> float:
    return self.rss_delta_bytes / 1_000_000_000


@dataclass(frozen=True, slots=True)
class WindowMaterializeProbeResult:
  model_path: Path
  window_index: int
  plan: LayerWindowLoadPlan
  device: str
  cpu_load_seconds: float
  materialize_seconds: float
  store_tensor_count: int
  materialized_tensor_count: int
  materialized_params: int
  expected_materialized_bytes: int
  memory_before: ProcessMemorySnapshot
  memory_after: ProcessMemorySnapshot
  cuda_before: CudaMemorySnapshot
  cuda_after: CudaMemorySnapshot

  @property
  def rss_delta_gb(self) -> float:
    return (self.memory_after.rss_bytes - self.memory_before.rss_bytes) / 1_000_000_000

  @property
  def cuda_allocated_delta_gb(self) -> float:
    return (self.cuda_after.allocated_bytes - self.cuda_before.allocated_bytes) / 1_000_000_000

  @property
  def cuda_reserved_delta_gb(self) -> float:
    return (self.cuda_after.reserved_bytes - self.cuda_before.reserved_bytes) / 1_000_000_000

  @property
  def cuda_allocated_matches_plan(self) -> bool:
    if self.expected_materialized_bytes <= 0:
      return False
    delta = self.cuda_after.allocated_bytes - self.cuda_before.allocated_bytes
    tolerance = max(64 * 1024 * 1024, int(self.expected_materialized_bytes * 0.02))
    return abs(delta - self.expected_materialized_bytes) <= tolerance


@dataclass(frozen=True, slots=True)
class WindowLifecycleEvent:
  window_index: int
  layer_indices: tuple[int, ...]
  tensor_count: int
  total_params: int
  expected_materialized_bytes: int
  cpu_load_seconds: float
  materialize_seconds: float
  evict_seconds: float
  store_tensor_count: int
  materialized_tensor_count: int
  materialized_params: int
  evicted_tensor_count: int
  memory_before: ProcessMemorySnapshot
  memory_after_load: ProcessMemorySnapshot
  memory_after_evict: ProcessMemorySnapshot
  cuda_before: CudaMemorySnapshot
  cuda_after_materialize: CudaMemorySnapshot
  cuda_after_evict: CudaMemorySnapshot

  @property
  def cuda_allocated_delta_bytes(self) -> int:
    return self.cuda_after_materialize.allocated_bytes - self.cuda_before.allocated_bytes

  @property
  def cuda_allocated_delta_gb(self) -> float:
    return self.cuda_allocated_delta_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_evict_gb(self) -> float:
    return self.cuda_after_evict.allocated_bytes / 1_000_000_000

  @property
  def rss_load_delta_gb(self) -> float:
    return (self.memory_after_load.rss_bytes - self.memory_before.rss_bytes) / 1_000_000_000

  @property
  def rss_after_evict_delta_gb(self) -> float:
    return (self.memory_after_evict.rss_bytes - self.memory_before.rss_bytes) / 1_000_000_000

  @property
  def cuda_allocated_matches_plan(self) -> bool:
    if self.expected_materialized_bytes <= 0:
      return False
    tolerance = max(64 * 1024 * 1024, int(self.expected_materialized_bytes * 0.02))
    return abs(self.cuda_allocated_delta_bytes - self.expected_materialized_bytes) <= tolerance

  @property
  def evicted_to_meta(self) -> bool:
    return self.evicted_tensor_count == self.store_tensor_count

  @property
  def cuda_allocated_released(self) -> bool:
    tolerance = max(64 * 1024 * 1024, int(self.expected_materialized_bytes * 0.02))
    return self.cuda_after_evict.allocated_bytes <= self.cuda_before.allocated_bytes + tolerance


@dataclass(frozen=True, slots=True)
class WindowLifecycleProbeResult:
  model_path: Path
  device: str
  window_indices: tuple[int, ...]
  events: tuple[WindowLifecycleEvent, ...]

  @property
  def all_allocated_matches_plan(self) -> bool:
    return all(event.cuda_allocated_matches_plan for event in self.events)

  @property
  def all_evicted_to_meta(self) -> bool:
    return all(event.evicted_to_meta for event in self.events)

  @property
  def no_cuda_allocated_leak(self) -> bool:
    return all(event.cuda_allocated_released for event in self.events)

  @property
  def peak_allocated_gb(self) -> float:
    if not self.events:
      return 0.0
    return max(event.cuda_after_materialize.allocated_gb for event in self.events)


def probe_qwen_window_load(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  window_index: int = 0,
  load: bool = False,
  dtype: torch.dtype = torch.bfloat16,
  pin_backbone_layers: int = 0,
) -> WindowLoadProbeResult:
  model_path = Path(model_path)
  schedule = TrainingScheduleConfig()
  windows = schedule.windows()
  if window_index < 0 or window_index >= len(windows):
    raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")

  manifest = build_safetensors_manifest(model_path)
  window = windows[window_index]
  plan = manifest.load_plan_for_layers(window.layer_indices)
  before = _process_memory()
  store_summary_total = 0
  store_summary_backbone = 0
  store_tensor_count = 0
  elapsed = 0.0

  if load:
    started = perf_counter()
    store = load_cpu_master_store_from_safetensors(
      manifest,
      layer_indices=window.layer_indices,
      dtype=dtype,
      model_name_prefix="qwen.",
      pin_backbone_layers=pin_backbone_layers,
    )
    elapsed = perf_counter() - started
    summary = store.summary()
    store_tensor_count = summary.tensor_count
    store_summary_total = summary.total_params
    store_summary_backbone = summary.backbone_params

  after = _process_memory()
  return WindowLoadProbeResult(
    model_path=model_path,
    window_index=window_index,
    plan=plan,
    loaded=load,
    load_seconds=elapsed,
    store_tensor_count=store_tensor_count,
    store_total_params=store_summary_total,
    store_backbone_params=store_summary_backbone,
    memory_before=before,
    memory_after=after,
  )


def probe_qwen_window_lifecycle(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  window_indices: Iterable[int] = (0, 1),
  dtype: torch.dtype = torch.bfloat16,
  device: str = "cuda",
  pin_backbone_layers: int = 0,
) -> WindowLifecycleProbeResult:
  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  schedule = TrainingScheduleConfig()
  windows = schedule.windows()
  selected_indices = tuple(window_indices)
  for window_index in selected_indices:
    if window_index < 0 or window_index >= len(windows):
      raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")

  manifest = build_safetensors_manifest(model_path)
  model = GuiVLAModel.from_config_on_meta(model_path=model_path)
  events: list[WindowLifecycleEvent] = []

  if resolved_device.type == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  for window_index in selected_indices:
    window = windows[window_index]
    plan = manifest.load_plan_for_layers(window.layer_indices)
    memory_before = _process_memory()

    cpu_started = perf_counter()
    store = load_cpu_master_store_from_safetensors(
      manifest,
      layer_indices=window.layer_indices,
      dtype=dtype,
      model_name_prefix="qwen.",
      pin_backbone_layers=pin_backbone_layers,
    )
    store_summary = store.summary()
    cpu_load_seconds = perf_counter() - cpu_started
    memory_after_load = _process_memory()

    if resolved_device.type == "cuda":
      torch.cuda.synchronize(resolved_device)
    cuda_before = _cuda_memory(resolved_device)

    materialize_started = perf_counter()
    store.load_to_model(model, store.names, device=resolved_device, dtype=dtype)
    if resolved_device.type == "cuda":
      torch.cuda.synchronize(resolved_device)
    materialize_seconds = perf_counter() - materialize_started
    cuda_after_materialize = _cuda_memory(resolved_device)

    materialized_tensor_count = 0
    materialized_params = 0
    parameters = dict(model.named_parameters())
    for name in store.names:
      parameter = parameters[name]
      if not parameter.is_meta:
        materialized_tensor_count += 1
        materialized_params += parameter.numel()

    evict_started = perf_counter()
    store.evict_from_model(model, store.names)
    if resolved_device.type == "cuda":
      torch.cuda.synchronize(resolved_device)
    evict_seconds = perf_counter() - evict_started

    evicted_parameters = dict(model.named_parameters())
    evicted_tensor_count = sum(1 for name in store.names if evicted_parameters[name].is_meta)
    del parameters
    del evicted_parameters
    del store
    gc.collect()
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    cuda_after_evict = _cuda_memory(resolved_device)
    memory_after_evict = _process_memory()

    events.append(
      WindowLifecycleEvent(
        window_index=window_index,
        layer_indices=window.layer_indices,
        tensor_count=plan.tensor_count,
        total_params=plan.total_params,
        expected_materialized_bytes=_expected_materialized_bytes(plan, dtype),
        cpu_load_seconds=cpu_load_seconds,
        materialize_seconds=materialize_seconds,
        evict_seconds=evict_seconds,
        store_tensor_count=store_summary.tensor_count,
        materialized_tensor_count=materialized_tensor_count,
        materialized_params=materialized_params,
        evicted_tensor_count=evicted_tensor_count,
        memory_before=memory_before,
        memory_after_load=memory_after_load,
        memory_after_evict=memory_after_evict,
        cuda_before=cuda_before,
        cuda_after_materialize=cuda_after_materialize,
        cuda_after_evict=cuda_after_evict,
      )
    )

  return WindowLifecycleProbeResult(
    model_path=model_path,
    device=str(resolved_device),
    window_indices=selected_indices,
    events=tuple(events),
  )


def probe_qwen_window_materialize(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  window_index: int = 0,
  dtype: torch.dtype = torch.bfloat16,
  device: str = "cuda",
  pin_backbone_layers: int = 0,
) -> WindowMaterializeProbeResult:
  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  schedule = TrainingScheduleConfig()
  windows = schedule.windows()
  if window_index < 0 or window_index >= len(windows):
    raise ValueError(f"window_index must be in [0, {len(windows) - 1}]")

  manifest = build_safetensors_manifest(model_path)
  window = windows[window_index]
  plan = manifest.load_plan_for_layers(window.layer_indices)

  memory_before = _process_memory()
  cpu_started = perf_counter()
  store = load_cpu_master_store_from_safetensors(
    manifest,
    layer_indices=window.layer_indices,
    dtype=dtype,
    model_name_prefix="qwen.",
    pin_backbone_layers=pin_backbone_layers,
  )
  cpu_load_seconds = perf_counter() - cpu_started

  model = GuiVLAModel.from_config_on_meta(model_path=model_path)
  if resolved_device.type == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)
  cuda_before = _cuda_memory(resolved_device)

  materialize_started = perf_counter()
  store.load_to_model(model, store.names, device=resolved_device, dtype=dtype)
  if resolved_device.type == "cuda":
    torch.cuda.synchronize(resolved_device)
  materialize_seconds = perf_counter() - materialize_started

  materialized_tensor_count = 0
  materialized_params = 0
  parameters = dict(model.named_parameters())
  for name in store.names:
    parameter = parameters[name]
    if not parameter.is_meta:
      materialized_tensor_count += 1
      materialized_params += parameter.numel()

  cuda_after = _cuda_memory(resolved_device)
  memory_after = _process_memory()

  return WindowMaterializeProbeResult(
    model_path=model_path,
    window_index=window_index,
    plan=plan,
    device=str(resolved_device),
    cpu_load_seconds=cpu_load_seconds,
    materialize_seconds=materialize_seconds,
    store_tensor_count=store.summary().tensor_count,
    materialized_tensor_count=materialized_tensor_count,
    materialized_params=materialized_params,
    expected_materialized_bytes=_expected_materialized_bytes(plan, dtype),
    memory_before=memory_before,
    memory_after=memory_after,
    cuda_before=cuda_before,
    cuda_after=cuda_after,
  )


def _process_memory() -> ProcessMemorySnapshot:
  try:
    import psutil

    return ProcessMemorySnapshot(rss_bytes=int(psutil.Process().memory_info().rss))
  except Exception:
    return ProcessMemorySnapshot(rss_bytes=0)


def _cuda_memory(device: torch.device) -> CudaMemorySnapshot:
  if device.type != "cuda" or not torch.cuda.is_available():
    return CudaMemorySnapshot(allocated_bytes=0, reserved_bytes=0, max_allocated_bytes=0, max_reserved_bytes=0)
  return CudaMemorySnapshot(
    allocated_bytes=int(torch.cuda.memory_allocated(device)),
    reserved_bytes=int(torch.cuda.memory_reserved(device)),
    max_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
    max_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
  )


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return torch.device(device)


def _expected_materialized_bytes(plan: LayerWindowLoadPlan, dtype: torch.dtype) -> int:
  return plan.total_params * torch.empty((), dtype=dtype).element_size()
