from __future__ import annotations

import ctypes
import gc
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from queue import Queue
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Protocol, Sequence

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from guipilot.data import (
  GuiTextPairBatch,
  GuiTextPairSample,
  SequencePackingConfig,
  build_continuous_prefix_replay_batch,
  build_continuous_suffix_batch,
  build_text_pair_batch,
  continuous_safe_commit_suffix_lengths,
)
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel
from guipilot.quant import W4A16QATConfig, fake_quantize_routed_expert_parameters_inplace_
from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore, CpuAdamWUpdateSummary
from guipilot.training.async_pipeline import AsyncLayerGradientBucketPool, LayerParameterTransferPool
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
from guipilot.training.gradient_bucket import GradientBucketSlot, LayerGradientBucket
from guipilot.training.layers import parameter_layer_index, set_trainability_for_layer_window
from guipilot.training.layerwise_forward import prepare_qwen_layerwise_inputs_embeds, split_qwen_text_and_rope_position_ids
from guipilot.training.metrics import TrainingMetricsJsonlWriter, TrainingMetricsRecord
from guipilot.training.non_backbone import NonBackboneLoadStats, load_qwen_non_backbone_resident
from guipilot.training.operators import require_qwen_model_operator_paths, require_training_operator_stack
from guipilot.training.optimizer import release_optimizer_references
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_window_checkpoint import (
  find_latest_qwen_window_training_checkpoint,
  load_qwen_window_training_checkpoint,
  prune_qwen_window_training_checkpoints,
  save_qwen_window_training_checkpoint,
)
from guipilot.training.resident_window import (
  MultiLayerWindowResidentManager,
  ResidentWindowStats,
  build_qwen_safetensors_multi_resident_manager,
)
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors
from guipilot.training.schedule import (
  LayerWindow,
  TrainingScheduleConfig,
  estimate_h2d_staging_slot_layers,
  estimate_resident_parameter_slot_layers,
)
from guipilot.training.triton_runtime import ensure_triton_allocator_for_cuda


_NVML_LOCK = threading.Lock()
_NVML_MODULE: Any | None = None
_WINDOWS_GPU_PROCESS_COUNTER_LOCK = threading.Lock()
_WINDOWS_GPU_PROCESS_COUNTER: "_WindowsGpuProcessMemoryCounter | None" = None


class BatchCycler(Protocol):
  def batch_for_step(self, step: int) -> GuiTextPairBatch:
    ...


@dataclass(frozen=True, slots=True)
class QwenWindowTrainingResidencyResult:
  model_path: Path
  device: str
  dtype: str
  train_window_index: int
  transient_window_index: int
  active_windows_after_materialize: tuple[int, ...]
  active_windows_after_transient_evict: tuple[int, ...]
  active_windows_after_close: tuple[int, ...]
  non_backbone: NonBackboneLoadStats
  train_window: ResidentWindowStats
  transient_window: ResidentWindowStats
  trainable_parameter_count: int
  trainable_parameter_tensors: int
  optimizer_parameter_groups: int
  estimated_gradient_bytes: int
  estimated_adamw_state_bytes: int
  cuda_peak_allocated_bytes: int
  cuda_allocated_after_close_bytes: int

  @property
  def estimated_gradient_gb(self) -> float:
    return self.estimated_gradient_bytes / 1_000_000_000

  @property
  def estimated_adamw_state_gb(self) -> float:
    return self.estimated_adamw_state_bytes / 1_000_000_000

  @property
  def cuda_peak_allocated_gb(self) -> float:
    return self.cuda_peak_allocated_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_close_gb(self) -> float:
    return self.cuda_allocated_after_close_bytes / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenSingleLayerBackwardSmokeResult:
  model_path: Path
  device: str
  dtype: str
  layer_index: int
  layer_type: str
  seq_len: int
  batch_size: int
  loss: float
  window: ResidentWindowStats
  gradient_slot: GradientBucketSlot
  cpu_update: CpuAdamWUpdateSummary
  cpu_optimizer_state_tensors: int
  cpu_optimizer_state_numel: int
  materialized_parameter_count: int
  gradient_parameter_count: int
  cuda_peak_allocated_bytes: int
  cuda_allocated_after_close_bytes: int

  @property
  def cuda_peak_allocated_gb(self) -> float:
    return self.cuda_peak_allocated_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_close_gb(self) -> float:
    return self.cuda_allocated_after_close_bytes / 1_000_000_000

  @property
  def cpu_optimizer_state_gb(self) -> float:
    return self.cpu_optimizer_state_numel * 4 / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenWindowBackwardSmokeResult:
  model_path: Path
  device: str
  dtype: str
  train_window_index: int
  window_size: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]
  seq_len: int
  batch_size: int
  loss: float
  window: ResidentWindowStats
  gradient_slots: tuple[GradientBucketSlot, ...]
  cpu_update: CpuAdamWUpdateSummary
  cpu_optimizer_state_tensors: int
  cpu_optimizer_state_numel: int
  materialized_parameter_count: int
  gradient_parameter_count: int
  cuda_peak_allocated_bytes: int
  cuda_allocated_after_close_bytes: int

  @property
  def cuda_peak_allocated_gb(self) -> float:
    return self.cuda_peak_allocated_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_close_gb(self) -> float:
    return self.cuda_allocated_after_close_bytes / 1_000_000_000

  @property
  def cpu_optimizer_state_gb(self) -> float:
    return self.cpu_optimizer_state_numel * 4 / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenTrainStepSmokeResult:
  model_path: Path
  device: str
  dtype: str
  train_window_index: int
  window_size: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]
  seq_len: int
  batch_size: int
  loss: float
  non_backbone: NonBackboneLoadStats
  train_window: ResidentWindowStats
  prefix_window_count: int
  suffix_window_count: int
  gradient_slots: tuple[GradientBucketSlot, ...]
  cpu_update: CpuAdamWUpdateSummary
  cpu_optimizer_state_tensors: int
  cpu_optimizer_state_numel: int
  resident_update_params: int
  resident_optimizer_state_tensors: int
  resident_optimizer_state_numel: int
  qat_materialized_tensors: int
  qat_materialized_params: int
  gradient_parameter_count: int
  cuda_peak_allocated_bytes: int
  cuda_allocated_after_close_bytes: int

  @property
  def cuda_peak_allocated_gb(self) -> float:
    return self.cuda_peak_allocated_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_close_gb(self) -> float:
    return self.cuda_allocated_after_close_bytes / 1_000_000_000

  @property
  def cpu_optimizer_state_gb(self) -> float:
    return self.cpu_optimizer_state_numel * 4 / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenTrainLoopSmokeResult:
  model_path: Path
  device: str
  dtype: str
  train_window_index: int
  window_size: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]
  start_step: int
  end_step: int
  seq_len: int
  batch_size: int
  steps: int
  losses: tuple[float, ...]
  checkpoint_paths: tuple[Path, ...]
  metrics_path: Path | None
  non_backbone: NonBackboneLoadStats
  train_window: ResidentWindowStats
  prefix_window_count: int
  suffix_window_count: int
  gradient_slots_per_step: tuple[tuple[GradientBucketSlot, ...], ...]
  cpu_updates: tuple[CpuAdamWUpdateSummary, ...]
  cpu_optimizer_state_tensors: int
  cpu_optimizer_state_numel: int
  resident_update_params: int
  resident_optimizer_state_tensors: int
  resident_optimizer_state_numel: int
  qat_materialized_tensors: int
  qat_materialized_params: int
  gradient_parameter_count: int
  cuda_peak_allocated_bytes: int
  cuda_allocated_after_close_bytes: int
  final_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None

  @property
  def cuda_peak_allocated_gb(self) -> float:
    return self.cuda_peak_allocated_bytes / 1_000_000_000

  @property
  def cuda_allocated_after_close_gb(self) -> float:
    return self.cuda_allocated_after_close_bytes / 1_000_000_000

  @property
  def cpu_optimizer_state_gb(self) -> float:
    return self.cpu_optimizer_state_numel * 4 / 1_000_000_000


@dataclass(frozen=True, slots=True)
class QwenTrainScheduleResult:
  model_path: Path
  device: str
  dtype: str
  start_window_index: int
  window_count: int
  steps_per_window: int
  window_indices: tuple[int, ...]
  skipped_window_indices: tuple[int, ...]
  resumed_checkpoint_paths: tuple[Path, ...]
  window_results: tuple[QwenTrainLoopSmokeResult, ...]
  metrics_path: Path

  @property
  def checkpoint_paths(self) -> tuple[Path, ...]:
    return tuple(path for result in self.window_results for path in result.checkpoint_paths)

  @property
  def losses_by_window(self) -> tuple[tuple[float, ...], ...]:
    return tuple(result.losses for result in self.window_results)

  @property
  def cuda_peak_allocated_gb(self) -> float:
    if not self.window_results:
      return 0.0
    return max(result.cuda_peak_allocated_gb for result in self.window_results)


@dataclass(frozen=True, slots=True)
class QwenRotatingScheduleResult:
  model_path: Path
  device: str
  dtype: str
  total_steps: int
  train_layer_window_steps: int
  window_indices: tuple[int, ...]
  window_results: tuple[QwenTrainLoopSmokeResult, ...]
  metrics_path: Path

  @property
  def checkpoint_paths(self) -> tuple[Path, ...]:
    return tuple(path for result in self.window_results for path in result.checkpoint_paths)

  @property
  def losses_by_window(self) -> tuple[tuple[float, ...], ...]:
    return tuple(result.losses for result in self.window_results)

  @property
  def cuda_peak_allocated_gb(self) -> float:
    if not self.window_results:
      return 0.0
    return max(result.cuda_peak_allocated_gb for result in self.window_results)


@dataclass(frozen=True, slots=True)
class QwenScheduleResumePlanItem:
  window_index: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]
  action: str
  checkpoint_path: Path | None
  checkpoint_step: int
  remaining_steps: int


@dataclass(frozen=True, slots=True)
class QwenScheduleResumePlan:
  start_window_index: int
  window_count: int
  steps_per_window: int
  items: tuple[QwenScheduleResumePlanItem, ...]

  @property
  def window_indices(self) -> tuple[int, ...]:
    return tuple(item.window_index for item in self.items)

  @property
  def skipped_window_indices(self) -> tuple[int, ...]:
    return tuple(item.window_index for item in self.items if item.action == "skip_completed")

  @property
  def resumed_checkpoint_paths(self) -> tuple[Path, ...]:
    return tuple(item.checkpoint_path for item in self.items if item.checkpoint_path is not None and item.action == "resume")


def probe_qwen_window_training_residency(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  train_window_index: int = 0,
  transient_window_index: int | None = None,
  schedule: TrainingScheduleConfig = TrainingScheduleConfig(),
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
) -> QwenWindowTrainingResidencyResult:
  if learning_rate <= 0:
    raise ValueError("learning_rate must be positive")
  schedule.validate()
  windows = schedule.windows()
  if train_window_index < 0 or train_window_index >= len(windows):
    raise ValueError(f"train_window_index must be in [0, {len(windows) - 1}]")
  if transient_window_index is None:
    transient_window_index = min(train_window_index + 1, len(windows) - 1)
  if transient_window_index < 0 or transient_window_index >= len(windows):
    raise ValueError(f"transient_window_index must be in [0, {len(windows) - 1}]")
  if transient_window_index == train_window_index:
    transient_window_index = train_window_index - 1 if train_window_index > 0 else min(train_window_index + 1, len(windows) - 1)
  if transient_window_index == train_window_index:
    raise ValueError("Need at least two windows for training residency probe")

  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  if resolved_device.type == "cuda":
    require_training_operator_stack()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  model = GuiVLAModel.from_config_on_meta(model_path=model_path)
  train_window = windows[train_window_index]
  set_trainability_for_layer_window(model, train_window, train_non_backbone=False)
  non_backbone = load_qwen_non_backbone_resident(
    model,
    model_path=model_path,
    device=resolved_device,
    dtype=dtype,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )
  manager = build_qwen_safetensors_multi_resident_manager(
    model,
    model_path=model_path,
    schedule=schedule,
    device=resolved_device,
    dtype=dtype,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )

  try:
    train_active = manager.materialize_window(train_window_index)
    transient_active = manager.materialize_window(transient_window_index)
    active_after_materialize = manager.active_windows

    trainable = [
      parameter
      for parameter in model.parameters()
      if parameter.requires_grad and not parameter.is_meta
    ]
    if not trainable:
      raise RuntimeError("No materialized trainable parameters for selected Qwen window")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)

    trainable_count = sum(parameter.numel() for parameter in trainable)
    trainable_tensor_count = len(trainable)
    optimizer_parameter_groups = len(optimizer.param_groups)
    element_size = torch.empty((), dtype=dtype).element_size()
    estimated_gradient_bytes = trainable_count * element_size
    # AdamW keeps exp_avg and exp_avg_sq; this project stores master params separately.
    estimated_adamw_state_bytes = trainable_count * 2 * 4

    release_optimizer_references(optimizer)
    del optimizer
    del trainable
    gc.collect()
    manager.sync_window_to_cpu(train_window_index)
    manager.evict_window(transient_window_index)
    active_after_transient_evict = manager.active_windows
    manager.evict_window(train_window_index)
    active_after_close = manager.active_windows
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    return QwenWindowTrainingResidencyResult(
      model_path=model_path,
      device=str(resolved_device),
      dtype=str(dtype),
      train_window_index=train_window_index,
      transient_window_index=transient_window_index,
      active_windows_after_materialize=active_after_materialize,
      active_windows_after_transient_evict=active_after_transient_evict,
      active_windows_after_close=active_after_close,
      non_backbone=non_backbone.stats,
      train_window=train_active.stats,
      transient_window=transient_active.stats,
      trainable_parameter_count=trainable_count,
      trainable_parameter_tensors=trainable_tensor_count,
      optimizer_parameter_groups=optimizer_parameter_groups,
      estimated_gradient_bytes=estimated_gradient_bytes,
      estimated_adamw_state_bytes=estimated_adamw_state_bytes,
      cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
      cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
    )
  finally:
    manager.close()


def probe_qwen_window_backward_smoke(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  train_window_index: int = 1,
  window_size: int = 2,
  seq_len: int = 4,
  batch_size: int = 1,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
) -> QwenWindowBackwardSmokeResult:
  if window_size <= 0:
    raise ValueError("window_size must be positive")
  if seq_len <= 0:
    raise ValueError("seq_len must be positive")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")

  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  if resolved_device.type == "cuda":
    require_training_operator_stack()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  schedule = TrainingScheduleConfig(train_layer_window_size=window_size)
  windows = schedule.windows()
  if train_window_index < 0 or train_window_index >= len(windows):
    raise ValueError(f"train_window_index must be in [0, {len(windows) - 1}]")
  window = windows[train_window_index]
  model = GuiVLAModel.from_config_on_meta(model_path=model_path)
  set_trainability_for_layer_window(model, window, train_non_backbone=False)
  manager = build_qwen_safetensors_multi_resident_manager(
    model,
    model_path=model_path,
    schedule=schedule,
    device=resolved_device,
    dtype=dtype,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )

  try:
    active = manager.materialize_window(window.index)
    text_model = model.qwen.model.language_model
    layer_types = tuple(str(getattr(text_model.layers[layer_index], "layer_type", "unknown")) for layer_index in window.layer_indices)
    cpu_optimizer = CpuAdamWStateStore(
      active.store,
      active.names,
      CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
    )

    hidden_states = torch.randn(
      batch_size,
      seq_len,
      int(text_model.config.hidden_size),
      device=resolved_device,
      dtype=dtype,
    )
    attention_mask = torch.ones((batch_size, seq_len), device=resolved_device, dtype=torch.long)
    text_position_ids = torch.arange(seq_len, device=resolved_device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
    rope_position_ids = text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len)
    position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)

    output = hidden_states
    for layer_index, layer_type in zip(window.layer_indices, layer_types, strict=True):
      layer_mask = _qwen_layer_attention_mask(
        text_model,
        layer_type=layer_type,
        hidden_states=output,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
      )
      output = text_model.layers[layer_index](
        output,
        position_embeddings=position_embeddings,
        attention_mask=layer_mask,
        position_ids=text_position_ids,
        past_key_values=None,
        use_cache=False,
      )

    loss = output.float().pow(2).mean()
    loss.backward()
    loss_value = float(loss.detach().cpu())

    update, gradient_slots = _apply_layer_gradients_with_bucket(
      model=model,
      layer_indices=window.layer_indices,
      layer_types=layer_types,
      cpu_optimizer=cpu_optimizer,
      gradient_bucket_layers=schedule.gradient_bucket_layers,
    )
    del output
    del loss
    del hidden_states
    del position_embeddings
    gc.collect()
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    active.store.load_to_model(model, active.names, device=resolved_device, dtype=dtype)
    manager.evict_window(window.index)
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    return QwenWindowBackwardSmokeResult(
      model_path=model_path,
      device=str(resolved_device),
      dtype=str(dtype),
      train_window_index=train_window_index,
      window_size=window_size,
      layer_indices=window.layer_indices,
      layer_types=layer_types,
      seq_len=seq_len,
      batch_size=batch_size,
      loss=loss_value,
      window=active.stats,
      gradient_slots=tuple(gradient_slots),
      cpu_update=update,
      cpu_optimizer_state_tensors=cpu_optimizer.state_tensor_count,
      cpu_optimizer_state_numel=cpu_optimizer.state_numel,
      materialized_parameter_count=active.stats.total_params,
      gradient_parameter_count=sum(slot.numel for slot in gradient_slots),
      cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
      cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
    )
  finally:
    manager.close()


def probe_qwen_train_step_smoke(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  train_window_index: int = 17,
  window_size: int = 2,
  prefetch_layers: int | None = None,
  gpu_resident_chunk_layers: int | None = None,
  checkpoint_recompute_layers: int | None = None,
  seq_len: int = 4,
  batch_size: int = 1,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
  text_pair_cycler: BatchCycler | None = None,
  qat_routed_experts: bool = False,
) -> QwenTrainStepSmokeResult:
  if window_size <= 0:
    raise ValueError("window_size must be positive")
  if seq_len <= 1:
    raise ValueError("seq_len must be greater than 1")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  gpu_resident_chunk_layers, checkpoint_recompute_layers = _resolve_resident_and_recompute_layers(
    prefetch_layers=prefetch_layers,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    checkpoint_recompute_layers=checkpoint_recompute_layers,
  )

  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  if resolved_device.type == "cuda":
    require_training_operator_stack()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  schedule = TrainingScheduleConfig(
    train_layer_window_size=window_size,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    checkpoint_recompute_layers=checkpoint_recompute_layers,
  )
  train_windows = schedule.windows()
  if train_window_index < 0 or train_window_index >= len(train_windows):
    raise ValueError(f"train_window_index must be in [0, {len(train_windows) - 1}]")
  train_window = train_windows[train_window_index]
  first_batch = _peek_cycler_batch(text_pair_cycler, 0) if text_pair_cycler is not None else None
  uses_visual_memory = _cycler_may_use_visual_memory(text_pair_cycler, first_batch)
  uses_native_qwen_visual = _batch_has_native_qwen_visual_inputs(first_batch) if first_batch is not None else False
  model = GuiVLAModel.from_config_on_meta(
    model_path=model_path,
    materialize_gui_modules=uses_visual_memory,
    gui_modules_dtype=dtype,
  )
  if resolved_device.type == "cuda":
    require_qwen_model_operator_paths(model)
  set_trainability_for_layer_window(model, train_window, train_non_backbone=False)
  visual_modules: torch.nn.ModuleDict | None = None
  visual_optimizer: torch.optim.Optimizer | None = None

  non_backbone = load_qwen_non_backbone_resident(
    model,
    model_path=model_path,
    device=resolved_device,
    dtype=dtype,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )
  if uses_visual_memory or uses_native_qwen_visual:
    visual_modules, visual_optimizer = _prepare_resident_visual_training(
      model,
      device=resolved_device,
      dtype=dtype,
      learning_rate=learning_rate,
      train_openpilot_visual=uses_visual_memory,
      train_qwen_native_visual=uses_native_qwen_visual,
    )
  train_store, train_window_stats = _load_train_window_store(
    model_path=model_path,
    train_window=train_window,
    dtype=dtype,
  )
  resident_schedule = _resident_schedule_for_chunk_layers(schedule, gpu_resident_chunk_layers)
  qat_hook = _build_routed_expert_qat_post_materialize_hook() if qat_routed_experts else None
  manager = build_qwen_safetensors_multi_resident_manager(
    model,
    model_path=model_path,
    schedule=resident_schedule,
    device=resolved_device,
    dtype=dtype,
    override_store=train_store,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
    post_materialize=qat_hook,
  )

  try:
    text_model = model.qwen.model.language_model
    batch = first_batch if first_batch is not None else _build_qwen_text_pair_smoke_batch(
      seq_len=seq_len,
      batch_size=batch_size,
      input_offset=10,
    )
    input_ids = batch.input_ids.to(device=resolved_device)
    labels = batch.labels.to(device=resolved_device)
    attention_mask = batch.attention_mask.to(device=resolved_device)
    batch_size = int(input_ids.shape[0])
    seq_len = int(input_ids.shape[1])
    hidden_states, position_ids = _prepare_qwen_training_inputs(
      model,
      batch,
      input_ids=input_ids,
      attention_mask=attention_mask,
      device=resolved_device,
    )
    text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
      position_ids=position_ids,
      batch_size=batch_size,
      seq_len=seq_len,
      device=resolved_device,
    )
    position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)

    cpu_optimizer = CpuAdamWStateStore(
      train_store,
      train_store.names,
      CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
    )
    all_layer_types = tuple(str(getattr(text_model.layers[index], "layer_type", "unknown")) for index in range(len(text_model.layers)))
    layer_types = tuple(all_layer_types[layer_index] for layer_index in train_window.layer_indices)
    gradient_capture = _EvictedParameterGradientCapture(
      cpu_optimizer=cpu_optimizer,
      layer_indices=train_window.layer_indices,
      layer_types=layer_types,
      capacity_layers=schedule.gradient_bucket_layers,
      device=resolved_device,
    )
    prefix_chunks = _layer_span_chunks(
      start=0,
      end_exclusive=train_window.start,
      chunk_size=gpu_resident_chunk_layers,
      layer_types=all_layer_types,
    )
    checkpoint_segment_layers = min(checkpoint_recompute_layers, gpu_resident_chunk_layers)
    train_segments = _layer_span_chunks(
      start=train_window.start,
      end_exclusive=train_window.end_exclusive,
      chunk_size=checkpoint_segment_layers,
      layer_types=all_layer_types,
    )
    suffix_segments = _layer_span_chunks(
      start=train_window.end_exclusive,
      end_exclusive=schedule.num_layers,
      chunk_size=checkpoint_segment_layers,
      layer_types=all_layer_types,
    )
    prefix_segments = _layer_span_chunks(
      start=0,
      end_exclusive=train_window.start,
      chunk_size=checkpoint_segment_layers,
      layer_types=all_layer_types,
    )
    if visual_optimizer is not None:
      visual_optimizer.zero_grad(set_to_none=True)
      hidden_states = _run_qwen_checkpointed_chunks(
        manager=manager,
        text_model=text_model,
        hidden_states=hidden_states,
        segments=prefix_segments,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
        resident_chunk_layers=gpu_resident_chunk_layers,
        keep_resident_on_grad=False,
      )
    else:
      hidden_states = _run_qwen_no_grad_chunks(
        manager=manager,
        text_model=text_model,
        hidden_states=hidden_states,
        chunks=prefix_chunks,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
      )
      hidden_states = hidden_states.detach().requires_grad_(True)
    hidden_states = _run_qwen_checkpointed_chunks(
      manager=manager,
      text_model=text_model,
      hidden_states=hidden_states,
      segments=train_segments,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
      position_embeddings=position_embeddings,
      resident_chunk_layers=gpu_resident_chunk_layers,
      keep_resident_on_grad=False,
      gradient_capture=gradient_capture,
    )
    hidden_states = _run_qwen_checkpointed_chunks(
      manager=manager,
      text_model=text_model,
      hidden_states=hidden_states,
      segments=suffix_segments,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
      position_embeddings=position_embeddings,
      resident_chunk_layers=gpu_resident_chunk_layers,
      keep_resident_on_grad=False,
    )

    hidden_states = text_model.norm(hidden_states)
    loss = _masked_causal_lm_loss_from_hidden(
      hidden_states,
      model.qwen.lm_head,
      labels,
      require_fused=resolved_device.type == "cuda",
    )
    if not bool(torch.isfinite(loss.detach()).item()):
      raise RuntimeError(f"Non-finite Qwen training loss: {float(loss.detach().cpu())}")
    loss.backward()
    loss_value = float(loss.detach().cpu())

    if gradient_capture.is_async:
      update, gradient_slots = gradient_capture.finish_async()
    elif gradient_capture.has_gradients:
      update, gradient_slots = _apply_captured_layer_gradients(
        capture=gradient_capture,
        layer_indices=train_window.layer_indices,
        layer_types=layer_types,
        cpu_optimizer=cpu_optimizer,
      )
    else:
      update, gradient_slots = _apply_layer_gradients_with_bucket(
        model=model,
        layer_indices=train_window.layer_indices,
        layer_types=layer_types,
        cpu_optimizer=cpu_optimizer,
        gradient_bucket_layers=schedule.gradient_bucket_layers,
      )
    gradient_capture.close()
    resident_update_params = 0
    if visual_optimizer is not None:
      visual_optimizer.step()
      resident_update_params = _resident_parameter_count(visual_modules)
      visual_optimizer.zero_grad(set_to_none=True)
    del loss
    del hidden_states
    del position_embeddings
    gc.collect()
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    manager.close()
    non_backbone.store.evict_from_model(model, non_backbone.names, allow_first_dim_padding=True)
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    return QwenTrainStepSmokeResult(
      model_path=model_path,
      device=str(resolved_device),
      dtype=str(dtype),
      train_window_index=train_window_index,
      window_size=window_size,
      layer_indices=train_window.layer_indices,
      layer_types=layer_types,
      seq_len=seq_len,
      batch_size=batch_size,
      loss=loss_value,
      non_backbone=non_backbone.stats,
      train_window=train_window_stats,
      prefix_window_count=len(prefix_chunks),
      suffix_window_count=len(
        _layer_span_chunks(
          start=train_window.end_exclusive,
          end_exclusive=schedule.num_layers,
          chunk_size=gpu_resident_chunk_layers,
          layer_types=all_layer_types,
        )
      ),
      gradient_slots=tuple(gradient_slots),
      cpu_update=update,
      cpu_optimizer_state_tensors=cpu_optimizer.state_tensor_count,
      cpu_optimizer_state_numel=cpu_optimizer.state_numel,
      resident_update_params=resident_update_params,
      resident_optimizer_state_tensors=_optimizer_state_tensor_count(visual_optimizer),
      resident_optimizer_state_numel=_optimizer_state_numel(visual_optimizer),
      qat_materialized_tensors=0 if qat_hook is None else qat_hook.quantized_tensors,
      qat_materialized_params=0 if qat_hook is None else qat_hook.quantized_params,
      gradient_parameter_count=sum(slot.numel for slot in gradient_slots),
      cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
      cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
    )
  finally:
    manager.close()


def probe_qwen_train_loop_smoke(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  train_window_index: int = 17,
  window_size: int = 2,
  prefetch_layers: int | None = None,
  gpu_resident_chunk_layers: int | None = None,
  checkpoint_recompute_layers: int | None = None,
  seq_len: int = 4,
  batch_size: int = 1,
  steps: int = 2,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
  text_pair_cycler: BatchCycler | None = None,
  qat_routed_experts: bool = False,
  checkpoint_dir: str | Path | None = None,
  checkpoint_interval_steps: int = 0,
  checkpoint_keep_last: int = 0,
  resume_from_checkpoint: str | Path | None = None,
  metrics_jsonl_path: str | Path | None = None,
  metrics_run_name: str = "qwen_train_loop_smoke",
  metrics_append: bool = False,
  metrics_step_offset: int = 0,
  metrics_epoch_steps: int | None = None,
  metrics_target_steps: int | None = None,
  master_parameter_store: CpuMasterParameterStore | None = None,
  resident_training_state: dict[str, Any] | None = None,
  use_parameter_transfer_slots: bool = False,
  use_continuous_cache_adapter: bool = False,
  continuous_cache_block_size_tokens: int = 128,
  include_openpilot_visual_resident: bool = False,
  initial_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
) -> QwenTrainLoopSmokeResult:
  if steps <= 0:
    raise ValueError("steps must be positive")
  if continuous_cache_block_size_tokens <= 0:
    raise ValueError("continuous_cache_block_size_tokens must be positive")
  if window_size <= 0:
    raise ValueError("window_size must be positive")
  if seq_len <= 1:
    raise ValueError("seq_len must be greater than 1")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  if checkpoint_interval_steps < 0:
    raise ValueError("checkpoint_interval_steps cannot be negative")
  if checkpoint_keep_last < 0:
    raise ValueError("checkpoint_keep_last cannot be negative")
  if metrics_step_offset < 0:
    raise ValueError("metrics_step_offset cannot be negative")
  if metrics_epoch_steps is not None and metrics_epoch_steps <= 0:
    raise ValueError("metrics_epoch_steps must be positive when provided")
  if metrics_target_steps is not None and metrics_target_steps <= 0:
    raise ValueError("metrics_target_steps must be positive when provided")
  gpu_resident_chunk_layers, checkpoint_recompute_layers = _resolve_resident_and_recompute_layers(
    prefetch_layers=prefetch_layers,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    checkpoint_recompute_layers=checkpoint_recompute_layers,
  )

  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  if resolved_device.type == "cuda":
    require_training_operator_stack()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  schedule = TrainingScheduleConfig(
    train_layer_window_size=window_size,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    checkpoint_recompute_layers=checkpoint_recompute_layers,
  )
  train_windows = schedule.windows()
  if train_window_index < 0 or train_window_index >= len(train_windows):
    raise ValueError(f"train_window_index must be in [0, {len(train_windows) - 1}]")
  train_window = train_windows[train_window_index]
  first_batch = _peek_cycler_batch(text_pair_cycler, 0) if text_pair_cycler is not None else None
  uses_openpilot_visual_memory = _cycler_may_use_visual_memory(text_pair_cycler, first_batch)
  uses_visual_memory = uses_openpilot_visual_memory or include_openpilot_visual_resident
  uses_native_qwen_visual = _batch_has_native_qwen_visual_inputs(first_batch) if first_batch is not None else False
  train_openpilot_visual = bool(include_openpilot_visual_resident)
  train_qwen_native_visual = bool(include_openpilot_visual_resident and uses_native_qwen_visual)
  model = GuiVLAModel.from_config_on_meta(
    model_path=model_path,
    materialize_gui_modules=uses_visual_memory,
    gui_modules_dtype=dtype,
  )
  if resolved_device.type == "cuda":
    require_qwen_model_operator_paths(model)
  set_trainability_for_layer_window(model, train_window, train_non_backbone=False)
  visual_modules: torch.nn.ModuleDict | None = None
  visual_optimizer: torch.optim.Optimizer | None = None

  non_backbone = load_qwen_non_backbone_resident(
    model,
    model_path=model_path,
    device=resolved_device,
    dtype=dtype,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )
  if train_openpilot_visual or train_qwen_native_visual:
    visual_modules, visual_optimizer = _prepare_resident_visual_training(
      model,
      device=resolved_device,
      dtype=dtype,
      learning_rate=learning_rate,
      train_openpilot_visual=train_openpilot_visual,
      train_qwen_native_visual=train_qwen_native_visual,
    )
    if resident_training_state is not None:
      _load_resident_training_state(visual_modules, visual_optimizer, resident_training_state)
  elif uses_visual_memory or uses_native_qwen_visual:
    visual_modules = _prepare_frozen_resident_visual_modules(
      model,
      device=resolved_device,
      dtype=dtype,
      include_openpilot_visual=uses_visual_memory,
      include_qwen_native_visual=uses_native_qwen_visual,
      resident_training_state=resident_training_state,
    )
  train_store, train_window_stats = _load_train_window_store_from_source(
    model_path=model_path,
    train_window=train_window,
    dtype=dtype,
    master_parameter_store=master_parameter_store,
  )
  resident_schedule = _resident_schedule_for_chunk_layers(schedule, gpu_resident_chunk_layers)
  qat_hook = _build_routed_expert_qat_post_materialize_hook() if qat_routed_experts else None
  transfer_pool_source_store = master_parameter_store if master_parameter_store is not None else train_store
  parameter_transfer_pool = _build_shared_parameter_transfer_pool(
    model,
    transfer_pool_source_store,
    schedule=schedule,
    device=resolved_device,
    enabled=use_parameter_transfer_slots,
  )
  manager = build_qwen_safetensors_multi_resident_manager(
    model,
    model_path=model_path,
    schedule=resident_schedule,
    device=resolved_device,
    dtype=dtype,
    override_store=master_parameter_store if master_parameter_store is not None else train_store,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
    post_materialize=qat_hook,
    use_parameter_transfer_slots=use_parameter_transfer_slots,
    parameter_transfer_pool=parameter_transfer_pool,
  )

  cpu_optimizer: CpuAdamWStateStore | None = None
  batch_prefetcher: _SessionTrainingBatchPrefetcher | None = None
  try:
    text_model = model.qwen.model.language_model
    cpu_optimizer = CpuAdamWStateStore(
      train_store,
      train_store.names,
      CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
    )
    all_layer_types = tuple(str(getattr(text_model.layers[index], "layer_type", "unknown")) for index in range(len(text_model.layers)))
    layer_types = tuple(all_layer_types[layer_index] for layer_index in train_window.layer_indices)

    start_step = 0
    losses: list[float] = []
    if resume_from_checkpoint is not None:
      loaded = load_qwen_window_training_checkpoint(
        resume_from_checkpoint,
        parameter_store=train_store,
        optimizer=cpu_optimizer,
        resident_module=visual_modules,
        resident_optimizer=visual_optimizer,
        expected_train_window_index=train_window.index,
        expected_window_size=train_window.size,
        expected_layer_indices=train_window.layer_indices,
      )
      start_step = loaded.global_step
      losses = list(loaded.losses)
    if start_step >= steps:
      raise ValueError(f"steps must be greater than resumed global_step={start_step}")

    seq_lens: list[int] = []
    batch_sizes: list[int] = []
    updates: list[CpuAdamWUpdateSummary] = []
    gradient_slots_per_step: list[tuple[GradientBucketSlot, ...]] = []
    checkpoint_paths: list[Path] = []
    reusable_prefix_state: _QwenReusableContinuousPrefixState | None = initial_reusable_prefix_state
    batch_prefetcher = _SessionTrainingBatchPrefetcher()
    metrics_writer = TrainingMetricsJsonlWriter(metrics_jsonl_path, append=metrics_append or resume_from_checkpoint is not None) if metrics_jsonl_path is not None else None
    with (metrics_writer if metrics_writer is not None else _NullContext()) as writer:
      for step_index in range(start_step, steps):
        step_iteration_started = perf_counter()
        step_profile = _TrainStepProfiler(
          enabled=_train_profile_enabled_for_loop_step(step_index),
          device=resolved_device,
        )
        with step_profile.stage("batch_for_step"):
          prefetched_batch = (
            batch_prefetcher.consume_if_ready(
              text_pair_cycler,
              reusable_prefix_state=reusable_prefix_state if use_continuous_cache_adapter else None,
            )
            if visual_optimizer is None
            else None
          )
          batch = prefetched_batch if prefetched_batch is not None else _cycler_batch_for_training_step(
            text_pair_cycler,
            step_index,
            reusable_prefix_state=reusable_prefix_state if use_continuous_cache_adapter else None,
          )
        batch_metrics = _cycler_metrics_for_last_batch(text_pair_cycler)
        train_batch = batch
        cache_params = None
        prepared_cache_batch_for_release: _QwenPreparedContinuousCacheBatch | None = None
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
          "loaded_history_start_slots": 0 if batch is None or not getattr(batch, "loaded_history_start_lengths", ()) else max(int(value) for value in batch.loaded_history_start_lengths),
          "loaded_history_slots": 0 if batch is None or batch.history_clips is None else int(batch.history_clips.shape[1]),
          "cache_safe_commit_applied": False,
          "cache_committed_base_seq_len": 0,
          "cache_kept_working_kv_blocks": 0,
          "cache_skipped_reason": None,
        }
        if use_continuous_cache_adapter:
          if batch is not None and batch.continuous_prefix_lengths and int(batch.continuous_prefix_lengths[0]) > 0:
            with step_profile.stage("continuous_cache_prepare"):
              prepared_cache_batch = _prepare_qwen_session_continuous_cache_training_batch(
                model=model,
                manager=manager,
                schedule=schedule,
                batch=batch,
                gpu_resident_chunk_layers=gpu_resident_chunk_layers,
                cache_block_size_tokens=continuous_cache_block_size_tokens,
                cache_reserved_context_tokens=getattr(text_pair_cycler, "max_context_tokens", None),
                state_id=f"step-{step_index}-prefix",
                device=resolved_device,
                dtype=dtype,
                reusable_prefix_state=reusable_prefix_state,
                profiler=step_profile,
              )
            prepared_cache_batch_for_release = prepared_cache_batch
            train_batch = prepared_cache_batch.suffix_batch
            cache_params = prepared_cache_batch.suffix_cache_build.adapter
            safe_commit = getattr(prepared_cache_batch, "safe_commit_boundary", None)
            if not prepared_cache_batch.prefix_reused:
              reusable_prefix_state = _make_reusable_prefix_state(
                batch,
                prepared_cache_batch.committed_prefix_state,
              )
            continuous_cache_metrics.update(
              {
                "continuous_cache_prefix_replayed": not prepared_cache_batch.prefix_reused,
                "continuous_cache_prefix_reused": prepared_cache_batch.prefix_reused,
                "cache_replay_prefix_tokens": prepared_cache_batch.prefix_token_count,
                "cache_delta_tokens": prepared_cache_batch.delta_token_count,
                "cache_train_suffix_tokens": int(train_batch.input_ids.shape[1]),
                "cache_base_seq_len": prepared_cache_batch.suffix_cache_build.adapter.get_seq_length(0),
                "cache_working_kv_blocks": len(prepared_cache_batch.suffix_cache_build.full_kv_working_block_table),
                "cache_safe_commit_sample_index": None if safe_commit is None else safe_commit.sample_index,
                "cache_safe_commit_total_tokens": 0 if safe_commit is None else safe_commit.total_token_count,
                "cache_safe_commit_suffix_tokens": 0 if safe_commit is None else safe_commit.suffix_token_count,
                "cache_safe_commit_history_slots": 0 if safe_commit is None else safe_commit.history_count,
                "cache_safe_commit_suffix_history_slots": 0 if safe_commit is None else safe_commit.suffix_history_count,
              }
            )
          elif batch is not None and batch.continuous_prefix_lengths:
            continuous_cache_metrics.update(
              {
                "cache_train_suffix_tokens": int(batch.input_ids.shape[1]),
                "cache_skipped_reason": "zero_prefix",
              }
            )
          else:
            effective_batch_size = int(batch.input_ids.shape[0]) if batch is not None else batch_size
            effective_seq_len = int(batch.input_ids.shape[1]) if batch is not None else seq_len
            if effective_batch_size != 1:
              raise RuntimeError("Qwen continuous cache train-step smoke currently supports batch size 1")
            with step_profile.stage("continuous_cache_allocate_empty"):
              cache_build = build_qwen_continuous_cache_adapter(
                text_config=getattr(text_model, "config", None),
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
            cache_params = cache_build.adapter
            continuous_cache_metrics.update(
              {
                "cache_train_suffix_tokens": effective_seq_len,
                "cache_working_kv_blocks": len(cache_build.full_kv_working_block_table),
              }
            )
        predicted_next_history_start = int(reusable_prefix_state.history_count) if reusable_prefix_state is not None else 0
        if use_continuous_cache_adapter:
          safe_commit_for_prefetch = (
            getattr(prepared_cache_batch_for_release, "safe_commit_boundary", None)
            if prepared_cache_batch_for_release is not None
            else None
          )
          if safe_commit_for_prefetch is not None:
            predicted_next_history_start = int(safe_commit_for_prefetch.history_count)
        if visual_optimizer is None:
          batch_prefetcher.submit_next(
            text_pair_cycler,
            loaded_history_start_count=predicted_next_history_start if predicted_next_history_start > 0 else None,
          )
        else:
          batch_prefetcher.close()
        train_step_started = perf_counter()
        step_process_memory: _CudaProcessMemorySampleResult | None = None
        step_process_sampler = (
          _CudaProcessMemorySampler(resolved_device, interval_seconds=_cuda_process_memory_sample_interval_seconds()).start()
          if resolved_device.type == "cuda"
          else None
        )
        keep_working_blocks: tuple[int, ...] = ()
        try:
          step = _qwen_train_step_once(
            model=model,
            manager=manager,
            cpu_optimizer=cpu_optimizer,
            schedule=schedule,
            train_window=train_window,
            layer_types=layer_types,
            gpu_resident_chunk_layers=gpu_resident_chunk_layers,
            checkpoint_recompute_layers=checkpoint_recompute_layers,
            seq_len=seq_len,
            batch_size=batch_size,
            device=resolved_device,
            input_offset=10 + step_index,
            batch=train_batch,
            visual_optimizer=visual_optimizer,
            cache_params=cache_params,
            profile_enabled=step_profile.enabled,
          )
          if prepared_cache_batch_for_release is not None:
            safe_commit_result = _commit_qwen_safe_boundary_working_state(
              prepared_cache_batch_for_release,
              state_id=f"step-{step_index}-safe-commit",
            )
            if safe_commit_result is not None:
              committed_safe_state, keep_working_blocks = safe_commit_result
              safe_commit_boundary = prepared_cache_batch_for_release.safe_commit_boundary
              if safe_commit_boundary is None:
                raise RuntimeError("safe commit result missing boundary metadata")
              reusable_prefix_state = _make_reusable_prefix_state_at_boundary(
                batch,
                committed_safe_state,
                history_count=int(safe_commit_boundary.history_count),
                sample_index=int(safe_commit_boundary.sample_index),
              )
              continuous_cache_metrics.update(
                {
                  "cache_safe_commit_applied": True,
                  "cache_committed_base_seq_len": int(committed_safe_state.context_token_count),
                  "cache_kept_working_kv_blocks": len(keep_working_blocks),
                }
              )
        finally:
          sampler_errors: list[BaseException] = []
          if step_process_sampler is not None:
            try:
              step_process_memory = step_process_sampler.stop()
            except BaseException as exc:
              sampler_errors.append(exc)
          if prepared_cache_batch_for_release is not None:
            _release_qwen_suffix_working_blocks(
              prepared_cache_batch_for_release.suffix_cache_build,
              keep_blocks=keep_working_blocks,
            )
          _qwen_train_step_cleanup(resolved_device)
          if sampler_errors:
            raise RuntimeError("CUDA memory sampler failed") from sampler_errors[0]
        train_step_seconds = perf_counter() - train_step_started
        step_seconds = perf_counter() - step_iteration_started
        train_step_profile = step.profile if isinstance(step.profile, dict) else {}
        train_step_stage_seconds = train_step_profile.get("stage_seconds", {}) if train_step_profile else {}
        if step_profile.enabled or train_step_stage_seconds:
          loop_profile = step_profile.to_metrics()
          combined_stage_seconds = dict(loop_profile.get("stage_seconds", {}))
          combined_stage_seconds.update(
            {
              f"train_step.{name}": value
              for name, value in train_step_stage_seconds.items()
            }
          )
          combined_stage_allocated = dict(loop_profile.get("stage_cuda_allocated_bytes", {}))
          combined_stage_allocated.update(
            {
              f"train_step.{name}": value
              for name, value in train_step_profile.get("stage_cuda_allocated_bytes", {}).items()
            }
          )
          combined_stage_peak = dict(loop_profile.get("stage_cuda_peak_allocated_bytes", {}))
          combined_stage_peak.update(
            {
              f"train_step.{name}": value
              for name, value in train_step_profile.get("stage_cuda_peak_allocated_bytes", {}).items()
            }
          )
          profile_metrics = {
            "enabled": True,
            "stage_seconds": combined_stage_seconds,
            "stage_cuda_allocated_bytes": combined_stage_allocated,
            "stage_cuda_peak_allocated_bytes": combined_stage_peak,
            "profiled_stage_seconds_total": sum(combined_stage_seconds.values()),
          }
          captured_gradient_async = train_step_profile.get("captured_gradient_async") if train_step_profile else None
          if isinstance(captured_gradient_async, dict):
            profile_metrics["captured_gradient_async"] = dict(captured_gradient_async)
        else:
          profile_metrics = {}
        losses.append(step.loss)
        seq_lens.append(step.seq_len)
        batch_sizes.append(step.batch_size)
        updates.append(step.update)
        gradient_slots_per_step.append(step.gradient_slots)
        completed_step = step_index + 1
        checkpoint_path: Path | None = None
        if checkpoint_interval_steps and completed_step % checkpoint_interval_steps == 0:
          if checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required when checkpoint_interval_steps is positive")
          checkpoint_path = _qwen_window_training_checkpoint_path(
            checkpoint_dir,
            train_window_index=train_window.index,
            global_step=completed_step,
          )
          save_qwen_window_training_checkpoint(
            checkpoint_path,
            parameter_store=train_store,
            optimizer=cpu_optimizer,
            resident_module_state=visual_modules.state_dict() if visual_modules is not None else None,
            resident_optimizer_state=visual_optimizer.state_dict() if visual_optimizer is not None else None,
            resident_parameter_names=tuple(name for name, _ in visual_modules.named_parameters()) if visual_modules is not None else (),
            resident_parameter_count=_resident_parameter_count(visual_modules),
            model_path=model_path,
            train_window_index=train_window.index,
            window_size=train_window.size,
            layer_indices=train_window.layer_indices,
            layer_types=layer_types,
            global_step=completed_step,
            losses=tuple(losses),
            dtype=str(dtype),
            batch_source="jsonl" if text_pair_cycler is not None else "smoke",
          )
          checkpoint_paths.append(checkpoint_path)
          if checkpoint_keep_last > 0:
            removed_checkpoint_paths = set(
              prune_qwen_window_training_checkpoints(
                checkpoint_dir,
                train_window_index=train_window.index,
                window_size=train_window.size,
                layer_indices=train_window.layer_indices,
                keep_last=checkpoint_keep_last,
              )
            )
            if removed_checkpoint_paths:
              checkpoint_paths = [path for path in checkpoint_paths if path not in removed_checkpoint_paths]
        if writer is not None:
          metric_step = metrics_step_offset + completed_step
          metric_payload: dict[str, Any] = {
            "batch_source": "jsonl" if text_pair_cycler is not None else "smoke",
            "train_window_index": train_window.index,
            "window_size": train_window.size,
            "layer_indices": train_window.layer_indices,
            "layer_types": layer_types,
            "seq_len": step.seq_len,
            "batch_size": step.batch_size,
            "step_seconds": step_seconds,
            "train_step_seconds": train_step_seconds,
            "cpu_optimizer_step": step.update.step,
            "cpu_update_tensors": step.update.updated_tensors,
            "cpu_update_params": step.update.updated_params,
            "resident_update_params": step.resident_update_params,
            "resident_optimizer_state_tensors": step.resident_optimizer_state_tensors,
            "resident_optimizer_state_numel": step.resident_optimizer_state_numel,
            "qat_routed_experts": qat_routed_experts,
            "qat_materialized_tensors": 0 if qat_hook is None else qat_hook.quantized_tensors,
            "qat_materialized_params": 0 if qat_hook is None else qat_hook.quantized_params,
            "gradient_slots": len(step.gradient_slots),
            "gradient_tensors": sum(slot.tensor_count for slot in step.gradient_slots),
            "gradient_params": sum(slot.numel for slot in step.gradient_slots),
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
          metric_payload.update(batch_metrics)
          metric_payload.update(continuous_cache_metrics)
          if profile_metrics:
            metric_payload["profile"] = profile_metrics
          if metrics_epoch_steps is not None:
            metric_payload.update(
              {
                "epoch": (metric_step - 1) // metrics_epoch_steps + 1,
                "epoch_position": (metric_step - 1) % metrics_epoch_steps + 1,
                "epoch_steps": metrics_epoch_steps,
              }
            )
          if metrics_target_steps is not None:
            metric_payload["target_steps"] = metrics_target_steps
          writer.write(
            TrainingMetricsRecord(
              run=metrics_run_name,
              step=metric_step,
              loss=step.loss,
              metrics=metric_payload,
            )
          )

    manager.close()
    if resident_training_state is not None and visual_modules is not None and visual_optimizer is not None:
      _store_resident_training_state(visual_modules, visual_optimizer, resident_training_state)
    non_backbone.store.evict_from_model(model, non_backbone.names, allow_first_dim_padding=True)
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    return QwenTrainLoopSmokeResult(
      model_path=model_path,
      device=str(resolved_device),
      dtype=str(dtype),
      train_window_index=train_window_index,
      window_size=window_size,
      layer_indices=train_window.layer_indices,
      layer_types=layer_types,
      start_step=start_step,
      end_step=steps,
      seq_len=max(seq_lens) if seq_lens else seq_len,
      batch_size=max(batch_sizes) if batch_sizes else batch_size,
      steps=steps,
      losses=tuple(losses),
      checkpoint_paths=tuple(checkpoint_paths),
      metrics_path=Path(metrics_jsonl_path) if metrics_jsonl_path is not None else None,
      non_backbone=non_backbone.stats,
      train_window=train_window_stats,
      prefix_window_count=len(_layer_span_chunks(start=0, end_exclusive=train_window.start, chunk_size=gpu_resident_chunk_layers, layer_types=all_layer_types)),
      suffix_window_count=len(_layer_span_chunks(start=train_window.end_exclusive, end_exclusive=schedule.num_layers, chunk_size=gpu_resident_chunk_layers, layer_types=all_layer_types)),
      gradient_slots_per_step=tuple(gradient_slots_per_step),
      cpu_updates=tuple(updates),
      cpu_optimizer_state_tensors=cpu_optimizer.state_tensor_count,
      cpu_optimizer_state_numel=cpu_optimizer.state_numel,
      resident_update_params=_resident_parameter_count(visual_modules) if updates else 0,
      resident_optimizer_state_tensors=_optimizer_state_tensor_count(visual_optimizer),
      resident_optimizer_state_numel=_optimizer_state_numel(visual_optimizer),
      qat_materialized_tensors=0 if qat_hook is None else qat_hook.quantized_tensors,
      qat_materialized_params=0 if qat_hook is None else qat_hook.quantized_params,
      gradient_parameter_count=sum(slot.numel for slot in gradient_slots_per_step[-1]) if gradient_slots_per_step else 0,
      cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
      cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
      final_reusable_prefix_state=reusable_prefix_state,
    )
  finally:
    if batch_prefetcher is not None:
      batch_prefetcher.close()
    if cpu_optimizer is not None:
      cpu_optimizer.close()
    manager.close()


def train_qwen_window(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  train_window_index: int,
  window_size: int,
  steps: int,
  text_pair_cycler: BatchCycler,
  metrics_jsonl_path: str | Path,
  prefetch_layers: int | None = None,
  gpu_resident_chunk_layers: int | None = None,
  checkpoint_recompute_layers: int | None = None,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
  qat_routed_experts: bool = False,
  checkpoint_dir: str | Path | None = None,
  checkpoint_interval_steps: int = 0,
  checkpoint_keep_last: int = 0,
  resume_from_checkpoint: str | Path | None = None,
  master_parameter_store: CpuMasterParameterStore | None = None,
  resident_training_state: dict[str, Any] | None = None,
  use_parameter_transfer_slots: bool = False,
) -> QwenTrainLoopSmokeResult:
  if text_pair_cycler is None:
    raise ValueError("train_qwen_window requires a text_pair_cycler")
  if metrics_jsonl_path is None:
    raise ValueError("train_qwen_window requires metrics_jsonl_path")
  return probe_qwen_train_loop_smoke(
    model_path=model_path,
    train_window_index=train_window_index,
    window_size=window_size,
    prefetch_layers=prefetch_layers,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    checkpoint_recompute_layers=checkpoint_recompute_layers,
    seq_len=2,
    batch_size=1,
    steps=steps,
    device=device,
    dtype=dtype,
    learning_rate=learning_rate,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
    max_materialized_bytes=max_materialized_bytes,
    text_pair_cycler=text_pair_cycler,
    qat_routed_experts=qat_routed_experts,
    checkpoint_dir=checkpoint_dir,
    checkpoint_interval_steps=checkpoint_interval_steps,
    checkpoint_keep_last=checkpoint_keep_last,
    resume_from_checkpoint=resume_from_checkpoint,
    metrics_jsonl_path=metrics_jsonl_path,
    metrics_run_name="qwen_train_window",
    master_parameter_store=master_parameter_store,
    resident_training_state=resident_training_state,
    use_parameter_transfer_slots=use_parameter_transfer_slots,
  )


def train_qwen_schedule(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  schedule: TrainingScheduleConfig,
  start_window_index: int,
  window_count: int,
  steps_per_window: int,
  text_pair_cycler: BatchCycler,
  metrics_jsonl_path: str | Path,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
  qat_routed_experts: bool = False,
  checkpoint_dir: str | Path | None = None,
  checkpoint_interval_steps: int = 0,
  checkpoint_keep_last: int = 0,
  resume_checkpoint_dir: str | Path | None = None,
  master_parameter_store: CpuMasterParameterStore | None = None,
  resident_training_state: dict[str, Any] | None = None,
  use_parameter_transfer_slots: bool = False,
) -> QwenTrainScheduleResult:
  if text_pair_cycler is None:
    raise ValueError("train_qwen_schedule requires a text_pair_cycler")
  if metrics_jsonl_path is None:
    raise ValueError("train_qwen_schedule requires metrics_jsonl_path")

  model_path = Path(model_path)
  metrics_path = Path(metrics_jsonl_path)
  plan = build_qwen_schedule_resume_plan(
    schedule=schedule,
    start_window_index=start_window_index,
    window_count=window_count,
    steps_per_window=steps_per_window,
    resume_checkpoint_dir=resume_checkpoint_dir,
  )
  results: list[QwenTrainLoopSmokeResult] = []
  skipped_window_indices: list[int] = []
  resumed_checkpoint_paths: list[Path] = []
  for item in plan.items:
    if item.action == "skip_completed":
      skipped_window_indices.append(item.window_index)
      continue
    resume_from_checkpoint = item.checkpoint_path if item.action == "resume" else None
    if resume_from_checkpoint is not None:
      resumed_checkpoint_paths.append(resume_from_checkpoint)
    results.append(
      probe_qwen_train_loop_smoke(
        model_path=model_path,
        train_window_index=item.window_index,
        window_size=schedule.train_layer_window_size,
        gpu_resident_chunk_layers=schedule.gpu_resident_chunk_layers,
        checkpoint_recompute_layers=schedule.checkpoint_recompute_layers,
        seq_len=2,
        batch_size=1,
        steps=steps_per_window,
        device=device,
        dtype=dtype,
        learning_rate=learning_rate,
        cuda_safety_margin_bytes=cuda_safety_margin_bytes,
        max_materialized_bytes=max_materialized_bytes,
        text_pair_cycler=text_pair_cycler,
        qat_routed_experts=qat_routed_experts,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval_steps=checkpoint_interval_steps,
        checkpoint_keep_last=checkpoint_keep_last,
        resume_from_checkpoint=resume_from_checkpoint,
        metrics_jsonl_path=metrics_path,
        metrics_run_name="qwen_train_schedule",
        metrics_append=bool(results) or bool(skipped_window_indices) or resume_checkpoint_dir is not None,
        master_parameter_store=master_parameter_store,
        resident_training_state=resident_training_state,
        use_parameter_transfer_slots=use_parameter_transfer_slots,
      )
    )

  device_name = results[-1].device if results else str(_resolve_device(device))
  return QwenTrainScheduleResult(
    model_path=model_path,
    device=device_name,
    dtype=str(dtype),
    start_window_index=start_window_index,
    window_count=window_count,
    steps_per_window=steps_per_window,
    window_indices=plan.window_indices,
    skipped_window_indices=tuple(skipped_window_indices),
    resumed_checkpoint_paths=tuple(resumed_checkpoint_paths),
    window_results=tuple(results),
    metrics_path=metrics_path,
  )


def train_qwen_rotating_schedule(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  schedule: TrainingScheduleConfig,
  total_steps: int,
  text_pair_cycler: BatchCycler,
  metrics_jsonl_path: str | Path,
  start_window_index: int = 0,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
  qat_routed_experts: bool = False,
  checkpoint_dir: str | Path | None = None,
  checkpoint_interval_steps: int = 0,
  checkpoint_keep_last: int = 0,
  master_parameter_store: CpuMasterParameterStore | None = None,
  resident_training_state: dict[str, Any] | None = None,
  epoch_steps: int | None = None,
  initial_completed_epochs: int = 0,
  initial_epoch_step: int = 0,
  metrics_total_target_steps: int | None = None,
  on_epoch_complete: Callable[[int], None] | None = None,
  fixed_step_save_interval_steps: int = 0,
  on_fixed_step_complete: Callable[[int, int, int, _QwenReusableContinuousPrefixState | None], None] | None = None,
  initial_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
  use_parameter_transfer_slots: bool = False,
  use_continuous_cache_adapter: bool = False,
  continuous_cache_block_size_tokens: int = 128,
  include_openpilot_visual_resident: bool = False,
) -> QwenRotatingScheduleResult:
  if text_pair_cycler is None:
    raise ValueError("train_qwen_rotating_schedule requires a text_pair_cycler")
  if metrics_jsonl_path is None:
    raise ValueError("train_qwen_rotating_schedule requires metrics_jsonl_path")
  if total_steps <= 0:
    raise ValueError("total_steps must be positive")
  if epoch_steps is not None and epoch_steps <= 0:
    raise ValueError("epoch_steps must be positive when provided")
  if initial_completed_epochs < 0:
    raise ValueError("initial_completed_epochs cannot be negative")
  if initial_epoch_step < 0:
    raise ValueError("initial_epoch_step cannot be negative")
  if epoch_steps is not None and initial_epoch_step >= epoch_steps:
    raise ValueError("initial_epoch_step must be smaller than epoch_steps")
  if metrics_total_target_steps is not None and metrics_total_target_steps <= 0:
    raise ValueError("metrics_total_target_steps must be positive when provided")
  if fixed_step_save_interval_steps < 0:
    raise ValueError("fixed_step_save_interval_steps cannot be negative")
  if continuous_cache_block_size_tokens <= 0:
    raise ValueError("continuous_cache_block_size_tokens must be positive")
  schedule.validate()

  model_path = Path(model_path)
  metrics_path = Path(metrics_jsonl_path)
  windows = schedule.windows()
  if start_window_index < 0 or start_window_index >= len(windows):
    raise ValueError(f"start_window_index must be in [0, {len(windows) - 1}]")
  remaining = int(total_steps)
  completed_steps = 0
  if epoch_steps is not None:
    metrics_absolute_step_offset = initial_completed_epochs * epoch_steps
  else:
    metrics_absolute_step_offset = 0
  metrics_absolute_step_offset += initial_epoch_step
  metrics_target_steps = metrics_total_target_steps or metrics_absolute_step_offset + int(total_steps)
  window_index = int(start_window_index)
  window_step_remaining = schedule.train_layer_window_steps
  segment_index = 0
  results: list[QwenTrainLoopSmokeResult] = []
  reusable_prefix_state: _QwenReusableContinuousPrefixState | None = (
    initial_reusable_prefix_state if use_continuous_cache_adapter else None
  )
  current_completed_epochs = int(initial_completed_epochs)
  current_epoch_step = int(initial_epoch_step)
  while remaining > 0:
    window = windows[window_index]
    epoch_step_remaining = remaining
    if epoch_steps is not None:
      epoch_step_remaining = epoch_steps - current_epoch_step if current_epoch_step else epoch_steps
    fixed_step_remaining = remaining
    if fixed_step_save_interval_steps > 0 and on_fixed_step_complete is not None:
      position_in_save_window = (metrics_absolute_step_offset + completed_steps) % fixed_step_save_interval_steps
      fixed_step_remaining = (
        fixed_step_save_interval_steps - position_in_save_window
        if position_in_save_window
        else fixed_step_save_interval_steps
      )
    segment_steps = min(window_step_remaining, remaining, epoch_step_remaining, fixed_step_remaining)
    segment_result = probe_qwen_train_loop_smoke(
      model_path=model_path,
      train_window_index=window.index,
      window_size=schedule.train_layer_window_size,
      gpu_resident_chunk_layers=schedule.gpu_resident_chunk_layers,
      checkpoint_recompute_layers=schedule.checkpoint_recompute_layers,
      seq_len=2,
      batch_size=1,
      steps=segment_steps,
      device=device,
      dtype=dtype,
      learning_rate=learning_rate,
      cuda_safety_margin_bytes=cuda_safety_margin_bytes,
      max_materialized_bytes=max_materialized_bytes,
      text_pair_cycler=text_pair_cycler,
      qat_routed_experts=qat_routed_experts,
      checkpoint_dir=checkpoint_dir,
      checkpoint_interval_steps=checkpoint_interval_steps,
      checkpoint_keep_last=checkpoint_keep_last,
      resume_from_checkpoint=None,
      metrics_jsonl_path=metrics_path,
      metrics_run_name="qwen_train_rotating_schedule",
      metrics_append=segment_index > 0 or metrics_absolute_step_offset > 0,
      metrics_step_offset=metrics_absolute_step_offset + completed_steps,
      metrics_epoch_steps=epoch_steps,
      metrics_target_steps=metrics_target_steps,
      master_parameter_store=master_parameter_store,
      resident_training_state=resident_training_state,
      use_parameter_transfer_slots=use_parameter_transfer_slots,
      use_continuous_cache_adapter=use_continuous_cache_adapter,
      continuous_cache_block_size_tokens=continuous_cache_block_size_tokens,
      include_openpilot_visual_resident=include_openpilot_visual_resident and window.start == 0,
      initial_reusable_prefix_state=reusable_prefix_state if use_continuous_cache_adapter else None,
    )
    reusable_prefix_state = (
      getattr(segment_result, "final_reusable_prefix_state", None)
      if use_continuous_cache_adapter
      else None
    )
    if isinstance(segment_result, QwenTrainLoopSmokeResult):
      results.append(replace(segment_result, final_reusable_prefix_state=None))
    else:
      results.append(segment_result)
    remaining -= segment_steps
    completed_steps += segment_steps
    window_step_remaining -= segment_steps
    absolute_completed_step = metrics_absolute_step_offset + completed_steps
    reached_epoch_boundary = False
    if epoch_steps is not None:
      current_epoch_step += segment_steps
      if current_epoch_step >= epoch_steps:
        current_completed_epochs += current_epoch_step // epoch_steps
        current_epoch_step = current_epoch_step % epoch_steps
        reached_epoch_boundary = True
    if (
      fixed_step_save_interval_steps > 0
      and on_fixed_step_complete is not None
      and absolute_completed_step > 0
      and absolute_completed_step % fixed_step_save_interval_steps == 0
    ):
      on_fixed_step_complete(
        current_completed_epochs,
        current_epoch_step,
        absolute_completed_step,
        reusable_prefix_state if use_continuous_cache_adapter else None,
      )
    if reached_epoch_boundary and on_epoch_complete is not None:
      on_epoch_complete(current_completed_epochs)
    if window_step_remaining == 0:
      window_index = (window_index + 1) % len(windows)
      window_step_remaining = schedule.train_layer_window_steps
    segment_index += 1

  device_name = results[-1].device if results else str(_resolve_device(device))
  return QwenRotatingScheduleResult(
    model_path=model_path,
    device=device_name,
    dtype=str(dtype),
    total_steps=total_steps,
    train_layer_window_steps=schedule.train_layer_window_steps,
    window_indices=tuple(result.train_window_index for result in results),
    window_results=tuple(results),
    metrics_path=metrics_path,
  )


def build_qwen_schedule_resume_plan(
  *,
  schedule: TrainingScheduleConfig,
  start_window_index: int,
  window_count: int,
  steps_per_window: int,
  resume_checkpoint_dir: str | Path | None = None,
) -> QwenScheduleResumePlan:
  schedule.validate()
  if start_window_index < 0:
    raise ValueError("start_window_index cannot be negative")
  if window_count <= 0:
    raise ValueError("window_count must be positive")
  if steps_per_window <= 0:
    raise ValueError("steps_per_window must be positive")

  windows = schedule.windows()
  if start_window_index >= len(windows):
    raise ValueError(f"start_window_index must be in [0, {len(windows) - 1}]")
  selected_windows = windows[start_window_index : start_window_index + window_count]
  if len(selected_windows) != window_count:
    raise ValueError(f"window_count exceeds available windows from start_window_index={start_window_index}")

  items: list[QwenScheduleResumePlanItem] = []
  for window in selected_windows:
    latest_checkpoint = (
      find_latest_qwen_window_training_checkpoint(
        resume_checkpoint_dir,
        train_window_index=window.index,
        window_size=schedule.train_layer_window_size,
        layer_indices=window.layer_indices,
      )
      if resume_checkpoint_dir is not None
      else None
    )
    if latest_checkpoint is None:
      items.append(
        QwenScheduleResumePlanItem(
          window_index=window.index,
          layer_indices=window.layer_indices,
          layer_types=window.layer_types,
          action="train",
          checkpoint_path=None,
          checkpoint_step=0,
          remaining_steps=steps_per_window,
        )
      )
      continue

    if latest_checkpoint.global_step >= steps_per_window:
      items.append(
        QwenScheduleResumePlanItem(
          window_index=window.index,
          layer_indices=window.layer_indices,
          layer_types=window.layer_types,
          action="skip_completed",
          checkpoint_path=latest_checkpoint.checkpoint_path,
          checkpoint_step=latest_checkpoint.global_step,
          remaining_steps=0,
        )
      )
      continue

    items.append(
      QwenScheduleResumePlanItem(
        window_index=window.index,
        layer_indices=window.layer_indices,
        layer_types=window.layer_types,
        action="resume",
        checkpoint_path=latest_checkpoint.checkpoint_path,
        checkpoint_step=latest_checkpoint.global_step,
        remaining_steps=steps_per_window - latest_checkpoint.global_step,
      )
    )

  return QwenScheduleResumePlan(
    start_window_index=start_window_index,
    window_count=window_count,
    steps_per_window=steps_per_window,
    items=tuple(items),
  )


def probe_qwen_single_layer_backward_smoke(
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  layer_index: int = 3,
  seq_len: int = 4,
  batch_size: int = 1,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  learning_rate: float = 1e-4,
  cuda_safety_margin_bytes: int = 5 * 1024**3,
  max_materialized_bytes: int | None = None,
) -> QwenSingleLayerBackwardSmokeResult:
  if layer_index < 0 or layer_index >= 40:
    raise ValueError("layer_index must be in [0, 39]")
  if seq_len <= 0:
    raise ValueError("seq_len must be positive")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")

  model_path = Path(model_path)
  resolved_device = _resolve_device(device)
  if resolved_device.type == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved_device)

  schedule = TrainingScheduleConfig(train_layer_window_size=1)
  window = schedule.windows()[layer_index]
  model = GuiVLAModel.from_config_on_meta(model_path=model_path)
  set_trainability_for_layer_window(model, window, train_non_backbone=False)
  manager = build_qwen_safetensors_multi_resident_manager(
    model,
    model_path=model_path,
    schedule=schedule,
    device=resolved_device,
    dtype=dtype,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )

  try:
    active = manager.materialize_window(window.index)
    text_model = model.qwen.model.language_model
    decoder_layer = text_model.layers[layer_index]
    layer_type = str(getattr(decoder_layer, "layer_type", "unknown"))
    cpu_optimizer = CpuAdamWStateStore(
      active.store,
      active.names,
      CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
    )

    hidden_states = torch.randn(
      batch_size,
      seq_len,
      int(text_model.config.hidden_size),
      device=resolved_device,
      dtype=dtype,
    )
    attention_mask = torch.ones((batch_size, seq_len), device=resolved_device, dtype=torch.long)
    text_position_ids = torch.arange(seq_len, device=resolved_device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
    rope_position_ids = text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len)
    position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)
    layer_mask = _qwen_layer_attention_mask(
      text_model,
      layer_type=layer_type,
      hidden_states=hidden_states,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
    )

    output = decoder_layer(
      hidden_states,
      position_embeddings=position_embeddings,
      attention_mask=layer_mask,
      position_ids=text_position_ids,
      past_key_values=None,
      use_cache=False,
    )
    loss = output.float().pow(2).mean()
    loss.backward()
    loss_value = float(loss.detach().cpu())

    bucket = LayerGradientBucket(capacity_layers=4)
    slot = bucket.acquire_from_model(
      model,
      layer_index=layer_index,
      layer_type=layer_type,
      clear_model_grads=True,
    )
    gradients = bucket.gradients(slot.slot_id)
    update = cpu_optimizer.apply_gradients(gradients)
    bucket.release(slot.slot_id)

    del gradients
    del output
    del loss
    del hidden_states
    del position_embeddings
    gc.collect()
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    active.store.load_to_model(model, active.names, device=resolved_device, dtype=dtype)
    manager.evict_window(window.index)
    if resolved_device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.synchronize(resolved_device)

    return QwenSingleLayerBackwardSmokeResult(
      model_path=model_path,
      device=str(resolved_device),
      dtype=str(dtype),
      layer_index=layer_index,
      layer_type=layer_type,
      seq_len=seq_len,
      batch_size=batch_size,
      loss=loss_value,
      window=active.stats,
      gradient_slot=slot,
      cpu_update=update,
      cpu_optimizer_state_tensors=cpu_optimizer.state_tensor_count,
      cpu_optimizer_state_numel=cpu_optimizer.state_numel,
      materialized_parameter_count=active.stats.total_params,
      gradient_parameter_count=slot.numel,
      cuda_peak_allocated_bytes=_cuda_peak_allocated_bytes(resolved_device),
      cuda_allocated_after_close_bytes=_cuda_allocated_bytes(resolved_device),
    )
  finally:
    manager.close()


def _qwen_layer_attention_mask(
  text_model: torch.nn.Module,
  *,
  layer_type: str,
  hidden_states: torch.Tensor,
  attention_mask: torch.Tensor,
  text_position_ids: torch.Tensor | None,
  past_key_values: Any | None = None,
) -> torch.Tensor | None:
  if layer_type == "linear_attention":
    return text_model._update_linear_attn_mask(attention_mask, past_key_values=past_key_values)
  try:
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen_moe
  except ImportError as exc:
    raise RuntimeError("transformers qwen3_5_moe internals are required for Qwen attention mask") from exc
  return qwen_moe.create_causal_mask(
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
) -> torch.Tensor:
  if hidden_states.device.type == "cuda":
    ensure_triton_allocator_for_cuda(hidden_states.device)
  layer_profiler = profiler if profiler is not None and profiler.enabled and _train_layer_profile_enabled() else None
  output = hidden_states
  for layer_index in window.layer_indices:
    layer = text_model.layers[layer_index]
    layer_type = str(getattr(layer, "layer_type", "unknown"))
    stage_prefix = f"{profile_scope}.layer_{layer_index}.{layer_type}"
    with _profile_stage(layer_profiler, f"{stage_prefix}.mask"):
      layer_mask = _qwen_layer_attention_mask(
        text_model,
        layer_type=layer_type,
        hidden_states=output,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        past_key_values=cache_params,
      )
    with _profile_stage(layer_profiler, f"{stage_prefix}.forward"):
      if layer_profiler is not None:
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
        )
      else:
        if (
          layer_type == "linear_attention"
          and bool(getattr(cache_params, "read_only_training_cache", False))
          and hasattr(layer, "linear_attn")
        ):
          output = _run_qwen_linear_attention_decoder_layer_read_only_cache(
            layer,
            output,
            attention_mask=layer_mask,
            cache_params=cache_params,
          )
        else:
          output = layer(
            output,
            position_embeddings=position_embeddings,
            attention_mask=layer_mask,
            position_ids=text_position_ids,
            past_key_values=cache_params,
            use_cache=cache_params is not None,
          )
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
) -> torch.Tensor:
  if not all(hasattr(layer, name) for name in ("input_layernorm", "post_attention_layernorm", "mlp")):
    return layer(
      hidden_states,
      position_embeddings=position_embeddings,
      attention_mask=attention_mask,
      position_ids=text_position_ids,
      past_key_values=cache_params,
      use_cache=cache_params is not None,
    )

  residual = hidden_states
  with _profile_stage(profiler, f"{stage_prefix}.input_norm"):
    output = layer.input_layernorm(hidden_states)

  if layer_type == "linear_attention" and hasattr(layer, "linear_attn"):
    with _profile_stage(profiler, f"{stage_prefix}.token_mixer"):
      if bool(getattr(cache_params, "read_only_training_cache", False)):
        output = _run_qwen_gated_delta_net_read_only_cache(
          layer.linear_attn,
          output,
          cache_params=cache_params,
          attention_mask=attention_mask,
          profiler=profiler,
          stage_prefix=stage_prefix,
        )
      else:
        output = layer.linear_attn(
          hidden_states=output,
          cache_params=cache_params,
          attention_mask=attention_mask,
        )
  elif layer_type == "full_attention" and hasattr(layer, "self_attn"):
    with _profile_stage(profiler, f"{stage_prefix}.token_mixer"):
      output, _ = layer.self_attn(
        hidden_states=output,
        attention_mask=attention_mask,
        position_ids=text_position_ids,
        past_key_values=cache_params,
        position_embeddings=position_embeddings,
      )
  else:
    with _profile_stage(profiler, f"{stage_prefix}.token_mixer"):
      output = layer(
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=text_position_ids,
        past_key_values=cache_params,
        use_cache=cache_params is not None,
      )
    return output

  with _profile_stage(profiler, f"{stage_prefix}.residual_after_mixer"):
    output = residual + output

  residual = output
  with _profile_stage(profiler, f"{stage_prefix}.post_norm"):
    output = layer.post_attention_layernorm(output)
  with _profile_stage(profiler, f"{stage_prefix}.mlp"):
    output = layer.mlp(output)
  if isinstance(output, tuple):
    output, _ = output
  with _profile_stage(profiler, f"{stage_prefix}.residual_after_mlp"):
    output = residual + output
  return output


def _run_qwen_linear_attention_decoder_layer_read_only_cache(
  layer: torch.nn.Module,
  hidden_states: torch.Tensor,
  *,
  attention_mask: torch.Tensor | None,
  cache_params: Any,
) -> torch.Tensor:
  residual = hidden_states
  output = layer.input_layernorm(hidden_states)
  output = _run_qwen_gated_delta_net_read_only_cache(
    layer.linear_attn,
    output,
    cache_params=cache_params,
    attention_mask=attention_mask,
  )
  output = residual + output
  residual = output
  output = layer.post_attention_layernorm(output)
  output = layer.mlp(output)
  if isinstance(output, tuple):
    output, _ = output
  return residual + output


def _run_qwen_gated_delta_net_read_only_cache(
  linear_attn: torch.nn.Module,
  hidden_states: torch.Tensor,
  *,
  cache_params: Any,
  attention_mask: torch.Tensor | None,
  profiler: _TrainStepProfiler | None = None,
  stage_prefix: str | None = None,
) -> torch.Tensor:
  try:
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_mask_to_padding_states
  except ImportError as exc:
    raise RuntimeError("transformers qwen3_5_moe internals are required for Qwen linear attention") from exc

  hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
  batch_size, seq_len, _ = hidden_states.shape
  layer_idx = int(linear_attn.layer_idx)
  use_precomputed_states = cache_params is not None and cache_params.has_previous_state(layer_idx)
  conv_state = None
  recurrent_state = None
  if use_precomputed_states:
    conv_state = cache_params.layers[layer_idx].conv_states
    recurrent_state = cache_params.layers[layer_idx].recurrent_states

  scope = stage_prefix or f"layer_{layer_idx}.linear_attention"
  with _profile_stage(profiler, f"{scope}.read_only.project"):
    projected_qkv = linear_attn.in_proj_qkv(hidden_states).transpose(1, 2)
    mixed_qkv = projected_qkv
    z = linear_attn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, linear_attn.head_v_dim)
    b = linear_attn.in_proj_b(hidden_states)
    a = linear_attn.in_proj_a(hidden_states)

  with _profile_stage(profiler, f"{scope}.read_only.conv"):
    if use_precomputed_states and seq_len == 1:
      mixed_qkv = linear_attn.causal_conv1d_update(
        mixed_qkv,
        conv_state,
        linear_attn.conv1d.weight.squeeze(1),
        linear_attn.conv1d.bias,
        linear_attn.activation,
      )
    else:
      if use_precomputed_states:
        mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
      if linear_attn.causal_conv1d_fn is None:
        raise RuntimeError("Qwen linear attention requires causal_conv1d_fn in production training")
      mixed_qkv = linear_attn.causal_conv1d_fn(
        x=mixed_qkv,
        weight=linear_attn.conv1d.weight.squeeze(1),
        bias=linear_attn.conv1d.bias,
        activation=linear_attn.activation,
        seq_idx=None,
      )
      if use_precomputed_states:
        mixed_qkv = mixed_qkv[:, :, -seq_len:]

  with _profile_stage(profiler, f"{scope}.read_only.prepare_qkv"):
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
      mixed_qkv,
      [
        linear_attn.key_dim,
        linear_attn.key_dim,
        linear_attn.value_dim,
      ],
      dim=-1,
    )
    query = query.reshape(batch_size, seq_len, -1, linear_attn.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, linear_attn.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, linear_attn.head_v_dim)

    beta = b.sigmoid()
    g = -linear_attn.A_log.float().exp() * F.softplus(a.float() + linear_attn.dt_bias)
    if linear_attn.num_v_heads // linear_attn.num_k_heads > 1:
      repeat = linear_attn.num_v_heads // linear_attn.num_k_heads
      query = query.repeat_interleave(repeat, dim=2)
      key = key.repeat_interleave(repeat, dim=2)
    recurrent_state_for_kernel = (
      recurrent_state.to(dtype=value.dtype).contiguous()
      if use_precomputed_states and recurrent_state is not None
      else None
    )

  boundary_delta_tokens = int(getattr(cache_params, "boundary_delta_tokens", 0) or 0) if cache_params is not None else 0
  if boundary_delta_tokens > 0 and not torch.is_grad_enabled() and hasattr(cache_params, "capture_linear_attention_boundary"):
    boundary_tokens = min(boundary_delta_tokens, seq_len)
    if boundary_tokens > 0:
      if use_precomputed_states:
        boundary_conv_input = torch.cat([conv_state, projected_qkv[:, :, :boundary_tokens]], dim=-1)
      else:
        boundary_conv_input = projected_qkv[:, :, :boundary_tokens]
      boundary_conv_state = F.pad(
        boundary_conv_input,
        (linear_attn.conv_kernel_size - boundary_conv_input.shape[-1], 0),
      )
      with _profile_stage(profiler, f"{scope}.read_only.boundary_state"):
        boundary_recurrent_state = _torch_qwen_boundary_gated_delta_state(
          query[:, :boundary_tokens],
          key[:, :boundary_tokens],
          value[:, :boundary_tokens],
          g[:, :boundary_tokens],
          beta[:, :boundary_tokens],
          initial_state=recurrent_state if use_precomputed_states else None,
          use_qk_l2norm_in_kernel=True,
        )
      cache_params.capture_linear_attention_boundary(
        layer_idx=layer_idx,
        conv_states=boundary_conv_state,
        recurrent_states=boundary_recurrent_state,
      )

  with _profile_stage(profiler, f"{scope}.read_only.core_kernel"):
    if use_precomputed_states and seq_len == 1:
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

  with _profile_stage(profiler, f"{scope}.read_only.out"):
    core_attn_out = core_attn_out.reshape(-1, linear_attn.head_v_dim)
    z = z.reshape(-1, linear_attn.head_v_dim)
    core_attn_out = linear_attn.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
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
  if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
    raise ValueError("query, key, and value must have shape [batch, tokens, heads, dim]")
  if beta.ndim != 3 or g.ndim != 3:
    raise ValueError("beta and g must have shape [batch, tokens, heads]")
  if use_qk_l2norm_in_kernel:
    query = _qwen_l2norm(query, dim=-1, eps=1e-6)
    key = _qwen_l2norm(key, dim=-1, eps=1e-6)
  del query
  key, value, beta, g = [
    tensor.detach().transpose(1, 2).contiguous().to(torch.float32)
    for tensor in (key, value, beta, g)
  ]
  batch_size, head_count, token_count, key_head_dim = key.shape
  value_head_dim = int(value.shape[-1])
  pad_size = (chunk_size - token_count % chunk_size) % chunk_size
  key = F.pad(key, (0, 0, 0, pad_size))
  value = F.pad(value, (0, 0, 0, pad_size))
  beta = F.pad(beta, (0, pad_size))
  g = F.pad(g, (0, pad_size))
  padded_tokens = token_count + pad_size
  v_beta = value * beta.unsqueeze(-1)
  k_beta = key * beta.unsqueeze(-1)
  key_chunks = key.reshape(batch_size, head_count, -1, chunk_size, key_head_dim)
  value_chunks = value.reshape(batch_size, head_count, -1, chunk_size, value_head_dim)
  k_beta_chunks = k_beta.reshape(batch_size, head_count, -1, chunk_size, key_head_dim)
  v_beta_chunks = v_beta.reshape(batch_size, head_count, -1, chunk_size, value_head_dim)
  g_chunks = g.reshape(batch_size, head_count, -1, chunk_size).cumsum(dim=-1)
  causal_with_diag = torch.triu(
    torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=key.device),
    diagonal=0,
  )
  decay_mask = ((g_chunks.unsqueeze(-1) - g_chunks.unsqueeze(-2)).tril().exp().float()).tril()
  attn = -((k_beta_chunks @ key_chunks.transpose(-1, -2)) * decay_mask).masked_fill(causal_with_diag, 0)
  for index in range(1, chunk_size):
    row = attn[..., index, :index].clone()
    sub = attn[..., :index, :index].clone()
    attn[..., index, :index] = row + (row.unsqueeze(-1) * sub).sum(-2)
  eye = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
  attn = attn + eye
  v_new = attn @ v_beta_chunks
  k_cumdecay = attn @ (k_beta_chunks * g_chunks.exp().unsqueeze(-1))
  if initial_state is None:
    recurrent_state = torch.zeros(
      batch_size,
      head_count,
      key_head_dim,
      value_head_dim,
      dtype=value.dtype,
      device=value.device,
    )
  else:
    recurrent_state = initial_state.detach().to(device=value.device, dtype=value.dtype).clone()
  for chunk_index in range(0, padded_tokens // chunk_size):
    k_i = key_chunks[:, :, chunk_index]
    v_i = value_chunks[:, :, chunk_index]
    v_prime = k_cumdecay[:, :, chunk_index] @ recurrent_state
    v_delta = v_i - v_prime
    recurrent_state = (
      recurrent_state * g_chunks[:, :, chunk_index, -1, None, None].exp()
      + (k_i * (g_chunks[:, :, chunk_index, -1, None] - g_chunks[:, :, chunk_index]).exp()[..., None]).transpose(-1, -2)
      @ v_delta
    )
  return recurrent_state.contiguous()


def _qwen_l2norm(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
  inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True).to(torch.float32) + eps)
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
  output = hidden_states
  for chunk_index, chunk in enumerate(chunks):
    with _profile_stage(profiler, f"layers.{profile_scope}.nograd.materialize"):
      active = manager.materialize_layer_window(chunk)
    with _profile_stage(profiler, f"layers.{profile_scope}.nograd.prefetch"):
      _prefetch_future_chunks(manager, chunks, current_index=chunk_index, profiler=profiler, profile_scope=profile_scope)
    with _profile_stage(profiler, f"layers.{profile_scope}.nograd.cache_snapshot"):
      cache_snapshot = (
        _snapshot_qwen_cache_layers_for_checkpoint(cache_params, chunk.layer_indices)
        if restore_cache_after_forward
        else None
      )
    with torch.no_grad():
      try:
        with _profile_stage(profiler, f"layers.{profile_scope}.nograd.compute"):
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
          )
      finally:
        if restore_cache_after_forward:
          with _profile_stage(profiler, f"layers.{profile_scope}.nograd.cache_restore"):
            _restore_qwen_cache_layers_after_checkpoint(cache_params, cache_snapshot)
    output = output.detach()
    with _profile_stage(profiler, f"layers.{profile_scope}.nograd.evict"):
      manager.evict_window(active.window.index)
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
  gradient_capture: _EvictedParameterGradientCapture | None = None,
  profiler: _TrainStepProfiler | None = None,
  profile_scope: str = "checkpoint",
  use_checkpoint: bool = True,
) -> torch.Tensor:
  output = hidden_states
  for segment in segments:
    cache_forces_no_checkpoint = (
      cache_params is not None
      and "linear_attention" in segment.layer_types
      and not bool(getattr(cache_params, "checkpoint_safe", False))
    )
    if not use_checkpoint or cache_forces_no_checkpoint:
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
        gradient_capture=gradient_capture,
        profiler=profiler,
        profile_scope=profile_scope,
      )
    else:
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
          gradient_capture=gradient_capture,
          profiler=profiler,
          profile_scope=profile_scope,
        ),
        output,
        use_reentrant=True,
      )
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
  gradient_capture: _EvictedParameterGradientCapture | None = None,
  profiler: _TrainStepProfiler | None = None,
  profile_scope: str = "grad_window",
) -> torch.Tensor:
  output = hidden_states
  resident_chunks = _local_layer_span_chunks(
    parent=window,
    chunk_size=resident_chunk_layers,
  )
  for chunk_index, chunk in enumerate(resident_chunks):
    mode = "grad" if torch.is_grad_enabled() else "nograd"
    with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.materialize"):
      active = manager.materialize_layer_window(chunk)
    with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.prefetch"):
      _prefetch_future_chunks(manager, resident_chunks, current_index=chunk_index, profiler=profiler, profile_scope=profile_scope)
    if gradient_capture is not None:
      gradient_capture.register_active_window(manager.model, active)
    if torch.is_grad_enabled() and not keep_resident_on_grad and output.device.type == "cuda":
      raise RuntimeError(
        "CUDA grad execution reached the save_on_cpu slow path; "
        "use checkpoint-safe cache replay or keep the layer resident instead"
      )
    saved_tensor_context = nullcontext()
    try:
      with saved_tensor_context:
        with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.compute"):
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
          )
    finally:
      if not keep_resident_on_grad:
        with _profile_stage(profiler, f"layers.{profile_scope}.{mode}.evict"):
          manager.evict_window(active.window.index)
  return output


def _layer_span_chunks(
  *,
  start: int,
  end_exclusive: int,
  chunk_size: int,
  layer_types: tuple[str, ...],
  steps: int = 1,
) -> tuple[LayerWindow, ...]:
  if chunk_size <= 0:
    raise ValueError("chunk_size must be positive")
  if start < 0 or end_exclusive < start:
    raise ValueError("invalid layer span")
  chunks: list[LayerWindow] = []
  for chunk_start in range(start, end_exclusive, chunk_size):
    chunk_end = min(end_exclusive, chunk_start + chunk_size)
    chunks.append(
      LayerWindow(
        index=chunk_start,
        start=chunk_start,
        end_exclusive=chunk_end,
        steps=steps,
        layer_types=layer_types[chunk_start:chunk_end],
      )
    )
  return tuple(chunks)


def _local_layer_span_chunks(*, parent: LayerWindow, chunk_size: int) -> tuple[LayerWindow, ...]:
  if chunk_size <= 0:
    raise ValueError("chunk_size must be positive")
  chunks: list[LayerWindow] = []
  for chunk_start in range(parent.start, parent.end_exclusive, chunk_size):
    chunk_end = min(parent.end_exclusive, chunk_start + chunk_size)
    local_start = chunk_start - parent.start
    local_end = chunk_end - parent.start
    chunks.append(
      LayerWindow(
        index=chunk_start,
        start=chunk_start,
        end_exclusive=chunk_end,
        steps=parent.steps,
        layer_types=parent.layer_types[local_start:local_end],
      )
    )
  return tuple(chunks)


def _resolve_resident_and_recompute_layers(
  *,
  prefetch_layers: int | None,
  gpu_resident_chunk_layers: int | None,
  checkpoint_recompute_layers: int | None,
) -> tuple[int, int]:
  resident = gpu_resident_chunk_layers if gpu_resident_chunk_layers is not None else prefetch_layers
  recompute = checkpoint_recompute_layers if checkpoint_recompute_layers is not None else prefetch_layers
  resident = 4 if resident is None else resident
  recompute = 4 if recompute is None else recompute
  if resident <= 0:
    raise ValueError("gpu_resident_chunk_layers must be positive")
  if recompute <= 0:
    raise ValueError("checkpoint_recompute_layers must be positive")
  return resident, recompute


def _resident_schedule_for_chunk_layers(schedule: TrainingScheduleConfig, chunk_layers: int) -> TrainingScheduleConfig:
  return TrainingScheduleConfig(
    num_layers=schedule.num_layers,
    train_layer_window_size=chunk_layers,
    train_layer_window_steps=schedule.train_layer_window_steps,
    gradient_bucket_layers=schedule.gradient_bucket_layers,
    gpu_resident_chunk_layers=chunk_layers,
    checkpoint_recompute_layers=schedule.checkpoint_recompute_layers,
    h2d_prefetch_distance_layers=schedule.h2d_prefetch_distance_layers,
    gradient_accumulation_steps=schedule.gradient_accumulation_steps,
    layer_types=schedule.layer_types,
  )


def _load_train_window_store(
  *,
  model_path: Path,
  train_window: LayerWindow,
  dtype: torch.dtype,
) -> tuple[CpuMasterParameterStore, ResidentWindowStats]:
  manifest = build_safetensors_manifest(model_path)
  load_started = perf_counter()
  store = load_cpu_master_store_from_safetensors(
    manifest,
    layer_indices=train_window.layer_indices,
    dtype=dtype,
    model_name_prefix="qwen.",
  )
  load_seconds = perf_counter() - load_started
  summary = store.summary()
  return store, ResidentWindowStats(
    window_index=train_window.index,
    layer_indices=train_window.layer_indices,
    names=store.names,
    tensor_count=summary.tensor_count,
    total_params=summary.total_params,
    load_seconds=load_seconds,
    materialize_seconds=0.0,
  )


def _load_train_window_store_from_source(
  *,
  model_path: Path,
  train_window: LayerWindow,
  dtype: torch.dtype,
  master_parameter_store: CpuMasterParameterStore | None,
) -> tuple[CpuMasterParameterStore, ResidentWindowStats]:
  if master_parameter_store is None:
    return _load_train_window_store(
      model_path=model_path,
      train_window=train_window,
      dtype=dtype,
    )
  names = master_parameter_store.names_for_layers(train_window.layer_indices)
  if not names:
    raise ValueError(f"master_parameter_store has no tensors for train window {train_window.layer_indices}")
  store = master_parameter_store.subset(names)
  summary = store.summary()
  return store, ResidentWindowStats(
    window_index=train_window.index,
    layer_indices=train_window.layer_indices,
    names=store.names,
    tensor_count=summary.tensor_count,
    total_params=summary.total_params,
    load_seconds=0.0,
    materialize_seconds=0.0,
  )


def _build_shared_parameter_transfer_pool(
  model: torch.nn.Module,
  parameter_store: CpuMasterParameterStore,
  *,
  schedule: TrainingScheduleConfig,
  device: torch.device,
  enabled: bool,
) -> LayerParameterTransferPool | None:
  if not enabled:
    return None
  max_layer_bytes = _max_layer_parameter_bytes(parameter_store)
  if max_layer_bytes <= 0:
    raise RuntimeError("Cannot build parameter transfer pool: parameter store has no backbone layer tensors")
  return LayerParameterTransferPool(
    model,
    capacity_layers=estimate_resident_parameter_slot_layers(schedule),
    max_layer_bytes=max_layer_bytes,
    device=device,
    staging_capacity_layers=estimate_h2d_staging_slot_layers(schedule),
  )


def _max_layer_parameter_bytes(parameter_store: CpuMasterParameterStore) -> int:
  bytes_by_layer: dict[int, int] = {}
  for name in parameter_store.names:
    spec = parameter_store.spec(name)
    if spec.layer_index is None:
      continue
    tensor = parameter_store.tensor(name)
    bytes_by_layer[spec.layer_index] = bytes_by_layer.get(spec.layer_index, 0) + tensor.numel() * tensor.element_size()
  return max(bytes_by_layer.values(), default=0)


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
    gradient_capture: _EvictedParameterGradientCapture | None = None,
    profiler: _TrainStepProfiler | None = None,
    profile_scope: str = "checkpoint",
  ) -> None:
    self.manager = manager
    self.text_model = text_model
    self.window = window
    self.attention_mask = attention_mask
    self.text_position_ids = text_position_ids
    self.position_embeddings = position_embeddings
    self.resident_chunk_layers = resident_chunk_layers
    self.keep_resident_on_grad = keep_resident_on_grad
    self.cache_params = cache_params
    self.gradient_capture = gradient_capture
    self.profiler = profiler
    self.profile_scope = profile_scope

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    output = hidden_states
    resident_chunks = _local_layer_span_chunks(
      parent=self.window,
      chunk_size=self.resident_chunk_layers,
    )
    for chunk_index, chunk in enumerate(resident_chunks):
      mode = "grad" if torch.is_grad_enabled() else "nograd"
      with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.materialize"):
        active = self.manager.materialize_layer_window(chunk)
      with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.prefetch"):
        _prefetch_future_chunks(
          self.manager,
          resident_chunks,
          current_index=chunk_index,
          profiler=self.profiler,
          profile_scope=self.profile_scope,
        )
      if self.gradient_capture is not None:
        self.gradient_capture.register_active_window(self.manager.model, active)
      with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.cache_snapshot"):
        cache_snapshot = _snapshot_qwen_cache_layers_for_checkpoint(self.cache_params, chunk.layer_indices)
      try:
        with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.compute"):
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
          )
      finally:
        with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.cache_restore"):
          _restore_qwen_cache_layers_after_checkpoint(self.cache_params, cache_snapshot)
        if not (torch.is_grad_enabled() and self.keep_resident_on_grad):
          with _profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.evict"):
            self.manager.evict_window(active.window.index)
    return output


def _snapshot_qwen_cache_layers_for_checkpoint(cache_params: Any | None, layer_indices: Sequence[int]) -> Any | None:
  if cache_params is None:
    return None
  if not hasattr(cache_params, "snapshot_layers") or not hasattr(cache_params, "restore_layers"):
    raise RuntimeError("Qwen checkpointed cache requires replay-safe snapshot_layers/restore_layers support")
  return cache_params.snapshot_layers(tuple(layer_indices))


def _restore_qwen_cache_layers_after_checkpoint(cache_params: Any | None, snapshot: Any | None) -> None:
  if cache_params is None:
    return
  if snapshot is None:
    raise RuntimeError("Qwen checkpointed cache restore requested without a snapshot")
  cache_params.restore_layers(snapshot)


class _ReadOnlyQwenTrainingCacheLayer:
  def __init__(self, parent: "_ReadOnlyQwenTrainingCache", layer: Any) -> None:
    self._parent = parent
    self._layer = layer
    self.layer_type = getattr(layer, "layer_type", "")
    self.model_layer_index = getattr(layer, "model_layer_index", None)
    self.has_previous_state = bool(getattr(layer, "has_previous_state", False))

  @property
  def conv_states(self) -> torch.Tensor:
    return self._layer.conv_states

  @property
  def recurrent_states(self) -> torch.Tensor:
    return self._layer.recurrent_states

  def update_full_attention(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    full_layer_index = getattr(self._layer, "full_layer_index", None)
    if full_layer_index is None:
      raise ValueError("full-attention update called on a non-full-attention layer")
    base_token_count = int(getattr(self._layer, "base_full_kv_token_count", 0))
    base_block_table = tuple(getattr(self._layer, "base_full_kv_block_table", ()))
    pool = getattr(self._layer, "full_kv_pool")
    batch_size = int(key_states.shape[0])
    output_keys: list[torch.Tensor] = []
    output_values: list[torch.Tensor] = []
    base_keys: torch.Tensor | None = None
    base_values: torch.Tensor | None = None
    if base_token_count > 0:
      base_keys, base_values = pool.read_sequence(
        layer_index=full_layer_index,
        block_table=base_block_table,
        token_count=base_token_count,
      )
    for batch_index in range(batch_size):
      current_keys = key_states[batch_index]
      current_values = value_states[batch_index]
      self._parent.capture_full_attention_boundary(
        layer=self._layer,
        batch_index=batch_index,
        key_states=current_keys,
        value_states=current_values,
      )
      if base_keys is not None and base_values is not None:
        current_keys = torch.cat((base_keys.permute(1, 0, 2).contiguous(), current_keys), dim=1)
        current_values = torch.cat((base_values.permute(1, 0, 2).contiguous(), current_values), dim=1)
      output_keys.append(current_keys)
      output_values.append(current_values)
    return torch.stack(output_keys, dim=0).contiguous(), torch.stack(output_values, dim=0).contiguous()

  def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
    del conv_states
    return self._layer.conv_states

  def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
    del recurrent_states
    return self._layer.recurrent_states

  def get_seq_length(self) -> int:
    return self._layer.get_seq_length()

  def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
    return self._layer.get_mask_sizes(query_length)

  def snapshot(self) -> Any:
    return self._layer.snapshot()

  def restore(self, snapshot: Any) -> None:
    del snapshot


class _ReadOnlyQwenTrainingCache:
  checkpoint_safe = True
  read_only_training_cache = True

  def __init__(self, cache: Any) -> None:
    self._cache = cache
    self.boundary_delta_tokens = int(getattr(cache, "_training_boundary_delta_tokens", 0) or 0)
    self.boundary_sample_index = int(getattr(cache, "_training_boundary_sample_index", 0) or 0)
    self.layers = [_ReadOnlyQwenTrainingCacheLayer(self, layer) for layer in cache.layers]

  def __len__(self) -> int:
    return len(self.layers)

  def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    del args, kwargs
    return self.layers[layer_idx].update_full_attention(key_states, value_states)

  def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    del kwargs
    return self.layers[layer_idx].update_conv_state(conv_states)

  def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    del kwargs
    return self.layers[layer_idx].update_recurrent_state(recurrent_states)

  def has_previous_state(self, layer_idx: int | None = None) -> bool:
    if layer_idx is None:
      return any(layer.has_previous_state for layer in self.layers if layer.layer_type == "linear_attention")
    return self.layers[layer_idx].has_previous_state

  def get_seq_length(self, layer_idx: int = 0) -> int:
    if self.layers[layer_idx].layer_type == "full_attention":
      return self.layers[layer_idx].get_seq_length()
    return self._cache.get_seq_length(layer_idx)

  def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
    if self.layers[layer_idx].layer_type == "full_attention":
      return self.layers[layer_idx].get_mask_sizes(query_length)
    return self._cache.get_mask_sizes(query_length, layer_idx)

  def snapshot_layers(self, layer_indices: Sequence[int]) -> tuple[Any, ...]:
    return tuple(self.layers[layer_index].snapshot() for layer_index in layer_indices)

  def restore_layers(self, snapshots: Sequence[Any]) -> None:
    for snapshot in snapshots:
      layer_index = int(getattr(snapshot, "model_layer_index", snapshot[0] if isinstance(snapshot, tuple) else -1))
      if layer_index >= 0:
        self.layers[layer_index].restore(snapshot)

  def capture_full_attention_boundary(
    self,
    *,
    layer: Any,
    batch_index: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
  ) -> None:
    if self.boundary_delta_tokens <= 0 or torch.is_grad_enabled():
      return
    if int(batch_index) != self.boundary_sample_index:
      return
    full_layer_index = getattr(layer, "full_layer_index", None)
    if full_layer_index is None:
      return
    token_count = min(self.boundary_delta_tokens, int(key_states.shape[1]))
    if token_count <= 0:
      return
    block_tables = getattr(layer, "full_kv_block_tables", None)
    if block_tables is None:
      block_table = tuple(getattr(layer, "full_kv_block_table", ()))
    else:
      block_table = tuple(block_tables[int(batch_index)])
    pool = getattr(layer, "full_kv_pool")
    sequence_keys = key_states[:, :token_count, :].permute(1, 0, 2).contiguous()
    sequence_values = value_states[:, :token_count, :].permute(1, 0, 2).contiguous()
    pool.write_sequence(
      layer_index=int(full_layer_index),
      block_table=block_table,
      key_states=sequence_keys,
      value_states=sequence_values,
    )
    captured = getattr(self._cache, "_training_boundary_captured_full_attention_layers", None)
    if captured is not None:
      captured.add(int(full_layer_index))

  def capture_linear_attention_boundary(
    self,
    *,
    layer_idx: int,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
  ) -> None:
    if self.boundary_delta_tokens <= 0 or torch.is_grad_enabled():
      return
    layer = self.layers[int(layer_idx)]._layer
    linear_layer_index = getattr(layer, "linear_layer_index", None)
    if linear_layer_index is None:
      return
    store = getattr(self._cache, "_training_boundary_linear_cache_store", None)
    if store is None:
      source_store = getattr(self._cache, "linear_cache_store")
      spec = source_store.spec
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
      setattr(self._cache, "_training_boundary_linear_cache_store", store)
    sample = self.boundary_sample_index
    store.replace_layer_state(
      int(linear_layer_index),
      conv_states=conv_states[sample : sample + 1].detach(),
      recurrent_states=recurrent_states[sample : sample + 1].detach(),
    )


def _read_only_qwen_training_cache(cache_params: Any | None) -> Any | None:
  if cache_params is None or bool(getattr(cache_params, "checkpoint_safe", False)):
    return cache_params
  if not hasattr(cache_params, "layers"):
    return cache_params
  return _ReadOnlyQwenTrainingCache(cache_params)


def _prefetch_future_chunks(
  manager: MultiLayerWindowResidentManager,
  chunks: Sequence[LayerWindow],
  *,
  current_index: int,
  profiler: _TrainStepProfiler | None = None,
  profile_scope: str = "prefetch",
) -> None:
  if not manager.prefetch_enabled:
    return
  remaining_layers = manager.schedule.h2d_prefetch_distance_layers
  for future in chunks[current_index + 1 :]:
    if future.size > remaining_layers:
      return
    if manager.free_parameter_transfer_slots <= 0:
      return
    with _profile_stage(profiler, f"layers.{profile_scope}.prefetch_enqueue"):
      manager.prefetch_layer_window(future, block=False)
    remaining_layers -= future.size
    if remaining_layers <= 0:
      return


@dataclass(frozen=True, slots=True)
class _QwenTrainStepInternalResult:
  loss: float
  update: CpuAdamWUpdateSummary
  gradient_slots: tuple[GradientBucketSlot, ...]
  resident_update_params: int
  resident_optimizer_state_tensors: int
  resident_optimizer_state_numel: int
  seq_len: int
  batch_size: int
  loss_skipped: bool = False
  profile: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CudaGlobalMemorySampleResult:
  start_used_bytes: int
  start_free_bytes: int
  end_used_bytes: int
  end_free_bytes: int
  peak_used_bytes: int
  min_free_bytes: int
  total_bytes: int
  sample_count: int


@dataclass(frozen=True, slots=True)
class _CudaProcessMemorySampleResult:
  start_used_bytes: int
  end_used_bytes: int
  peak_used_bytes: int
  sample_count: int


class _CudaGlobalMemorySampler:
  """Samples whole-device CUDA memory, including non-PyTorch allocations."""

  def __init__(self, device: torch.device, *, interval_seconds: float = 0.01) -> None:
    if device.type != "cuda":
      raise ValueError("CudaGlobalMemorySampler requires a CUDA device")
    if interval_seconds <= 0:
      raise ValueError("interval_seconds must be positive")
    self.device = device
    self.interval_seconds = float(interval_seconds)
    self._stop = threading.Event()
    self._lock = threading.Lock()
    self._thread: threading.Thread | None = None
    self._error: BaseException | None = None
    self._started = False
    self._start_used = 0
    self._start_free = 0
    self._end_used = 0
    self._end_free = 0
    self._peak_used = 0
    self._min_free = 0
    self._total = 0
    self._samples = 0

  def start(self) -> "_CudaGlobalMemorySampler":
    if self._started:
      raise RuntimeError("CUDA global memory sampler already started")
    used, free, total = _cuda_global_memory_snapshot(self.device)
    self._started = True
    self._start_used = used
    self._start_free = free
    self._end_used = used
    self._end_free = free
    self._peak_used = used
    self._min_free = free
    self._total = total
    self._samples = 1
    self._thread = threading.Thread(target=self._run, name="gui-cuda-global-memory-sampler", daemon=True)
    self._thread.start()
    return self

  def stop(self) -> _CudaGlobalMemorySampleResult:
    if not self._started:
      raise RuntimeError("CUDA global memory sampler was not started")
    self._stop.set()
    if self._thread is not None:
      self._thread.join()
    if self._error is not None:
      raise RuntimeError("CUDA global memory sampler failed") from self._error
    used, free, total = _cuda_global_memory_snapshot(self.device)
    with self._lock:
      self._end_used = used
      self._end_free = free
      self._total = max(self._total, total)
      self._peak_used = max(self._peak_used, used)
      self._min_free = min(self._min_free, free)
      self._samples += 1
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
    try:
      while not self._stop.wait(self.interval_seconds):
        used, free, total = _cuda_global_memory_snapshot(self.device)
        with self._lock:
          self._end_used = used
          self._end_free = free
          self._total = max(self._total, total)
          self._peak_used = max(self._peak_used, used)
          self._min_free = min(self._min_free, free)
          self._samples += 1
    except BaseException as exc:
      self._error = exc


class _CudaProcessMemorySampler:
  """Samples current-process CUDA memory through NVML.

  This is the production UI peak-memory source. It intentionally excludes other
  GPU processes while still including CUDA allocations that PyTorch does not
  account for in memory_allocated/max_memory_allocated.
  """

  def __init__(self, device: torch.device, *, interval_seconds: float = 0.01) -> None:
    if device.type != "cuda":
      raise ValueError("CudaProcessMemorySampler requires a CUDA device")
    if interval_seconds <= 0:
      raise ValueError("interval_seconds must be positive")
    self.device = device
    self.interval_seconds = float(interval_seconds)
    self._stop = threading.Event()
    self._lock = threading.Lock()
    self._thread: threading.Thread | None = None
    self._error: BaseException | None = None
    self._started = False
    self._start_used = 0
    self._end_used = 0
    self._peak_used = 0
    self._samples = 0

  def start(self) -> "_CudaProcessMemorySampler":
    if self._started:
      raise RuntimeError("CUDA process memory sampler already started")
    used = _cuda_process_used_bytes(self.device)
    self._started = True
    self._start_used = used
    self._end_used = used
    self._peak_used = used
    self._samples = 1
    self._thread = threading.Thread(target=self._run, name="gui-cuda-process-memory-sampler", daemon=True)
    self._thread.start()
    return self

  def stop(self) -> _CudaProcessMemorySampleResult:
    if not self._started:
      raise RuntimeError("CUDA process memory sampler was not started")
    self._stop.set()
    if self._thread is not None:
      self._thread.join()
    if self._error is not None:
      raise RuntimeError("CUDA process memory sampler failed") from self._error
    used = _cuda_process_used_bytes(self.device)
    with self._lock:
      self._end_used = used
      self._peak_used = max(self._peak_used, used)
      self._samples += 1
      return _CudaProcessMemorySampleResult(
        start_used_bytes=self._start_used,
        end_used_bytes=self._end_used,
        peak_used_bytes=self._peak_used,
        sample_count=self._samples,
      )

  def _run(self) -> None:
    try:
      while not self._stop.wait(self.interval_seconds):
        used = _cuda_process_used_bytes(self.device)
        with self._lock:
          self._end_used = used
          self._peak_used = max(self._peak_used, used)
          self._samples += 1
    except BaseException as exc:
      self._error = exc


class _TrainStepProfiler:
  def __init__(self, *, enabled: bool, device: torch.device) -> None:
    self.enabled = enabled
    self.device = device
    self.stage_seconds: dict[str, float] = {}
    self.cuda_allocated_after_stage: dict[str, int] = {}
    self.cuda_peak_after_stage: dict[str, int] = {}

  @contextmanager
  def stage(self, name: str):
    if not self.enabled:
      yield
      return
    self._sync_cuda()
    started = perf_counter()
    try:
      yield
    finally:
      self._sync_cuda()
      self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + perf_counter() - started
      if self.device.type == "cuda":
        self.cuda_allocated_after_stage[name] = int(torch.cuda.memory_allocated(self.device))
        self.cuda_peak_after_stage[name] = int(torch.cuda.max_memory_allocated(self.device))

  def to_metrics(self) -> dict[str, Any]:
    if not self.enabled:
      return {}
    return {
      "enabled": True,
      "stage_seconds": dict(self.stage_seconds),
      "stage_cuda_allocated_bytes": dict(self.cuda_allocated_after_stage),
      "stage_cuda_peak_allocated_bytes": dict(self.cuda_peak_after_stage),
      "profiled_stage_seconds_total": sum(self.stage_seconds.values()),
    }

  def _sync_cuda(self) -> None:
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)


def _train_profile_enabled() -> bool:
  return _train_env_flag("GUIPILOT_TRAIN_PROFILE")


def _train_profile_step_limit() -> int | None:
  raw = os.environ.get("GUIPILOT_TRAIN_PROFILE_STEPS", "").strip()
  if not raw:
    return None
  value = int(raw)
  if value < 0:
    raise ValueError("GUIPILOT_TRAIN_PROFILE_STEPS cannot be negative")
  return value


def _train_profile_enabled_for_loop_step(step_index: int) -> bool:
  if not _train_profile_enabled():
    return False
  limit = _train_profile_step_limit()
  return limit is None or int(step_index) < limit


def _train_layer_profile_enabled() -> bool:
  return os.environ.get("GUIPILOT_TRAIN_LAYER_PROFILE") == "1"


def _train_env_flag(name: str) -> bool:
  raw = os.environ.get(name, "").strip().lower()
  if raw in ("", "0", "false", "no", "off"):
    return False
  if raw in ("1", "true", "yes", "on"):
    return True
  raise ValueError(f"{name} must be a boolean flag")


def _qwen_train_step_cleanup(device: torch.device) -> None:
  aggressive = _train_env_flag("GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP")
  if aggressive or _train_env_flag("GUIPILOT_TRAIN_FORCE_GC_EACH_STEP"):
    gc.collect()
  if device.type == "cuda" and (aggressive or _train_env_flag("GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP")):
    torch.cuda.empty_cache()
  if device.type == "cuda" and (aggressive or _train_env_flag("GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP")):
    torch.cuda.synchronize(device)


def _cuda_process_memory_sample_interval_seconds() -> float:
  env_name = "GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS"
  raw = os.environ.get(env_name, "").strip()
  if not raw:
    env_name = "GUIPILOT_CUDA_GLOBAL_MEMORY_SAMPLE_MS"
    raw = os.environ.get(env_name, "").strip()
  if not raw:
    return 0.1
  try:
    value_ms = float(raw)
  except ValueError as exc:
    raise ValueError(f"{env_name} must be numeric") from exc
  if value_ms <= 0:
    raise ValueError(f"{env_name} must be positive")
  return value_ms / 1000.0


def _cuda_global_memory_sample_interval_seconds() -> float:
  return _cuda_process_memory_sample_interval_seconds()


def _profile_stage(profiler: _TrainStepProfiler | None, name: str):
  if profiler is None or not profiler.enabled:
    return nullcontext()
  return profiler.stage(name)


class _EvictedParameterGradientCapture:
  """Captures gradients from parameters that are evicted before step cleanup.

  Train-window parameters can no longer stay resident just because they require
  gradients. Hooks keep the gradient value tied to the original Parameter object
  alive long enough to copy it to CPU, while the module itself may already have
  been replaced with meta parameters and the GPU slot can be reused.
  """

  def __init__(
    self,
    *,
    cpu_optimizer: CpuAdamWStateStore | None = None,
    layer_indices: Sequence[int] = (),
    layer_types: Sequence[str] = (),
    capacity_layers: int = 1,
    device: torch.device | None = None,
  ) -> None:
    if capacity_layers <= 0:
      raise ValueError("capacity_layers must be positive")
    self._gradients: dict[str, torch.Tensor] = {}
    self._layer_types: dict[int, str] = {}
    self._tensor_counts_by_layer: dict[int, int] = {}
    self._numel_by_layer: dict[int, int] = {}
    self._registered_parameter_ids: set[int] = set()
    self._handles: list[Any] = []
    self._cpu_optimizer = cpu_optimizer
    self._optimizer_layer_indices = tuple(int(index) for index in layer_indices)
    self._optimizer_layer_types = tuple(str(layer_type) for layer_type in layer_types)
    self._device = device
    self._async_tensor_counts_by_layer: dict[int, int] = {}
    self._async_numel_by_layer: dict[int, int] = {}
    self._async_layer_types_by_layer: dict[int, str] = {}
    self._async_expected_names_by_layer: dict[int, tuple[str, ...]] = {}
    self._async_active_states_by_layer: dict[int, _CapturedLayerState] = {}
    self._async_closed_layers: set[int] = set()
    self._async_last_layer_index: int | None = None
    self._async_lock = threading.Lock()
    self._empty_layer_slots: Queue[int] | None = Queue(maxsize=capacity_layers) if cpu_optimizer is not None else None
    if self._empty_layer_slots is not None:
      for slot_id in range(capacity_layers):
        self._empty_layer_slots.put(slot_id)
    self._ready_layers: Queue[_CapturedLayerState | None] | None = Queue() if cpu_optimizer is not None else None
    self._consumer_thread: threading.Thread | None = None
    self._consumer_error: BaseException | None = None
    self._async_update_tensors = 0
    self._async_update_params = 0
    self._async_update_step = cpu_optimizer.step if cpu_optimizer is not None else 0
    self._async_bucket_count = 0
    self._async_adam_task_count = 0
    self._async_adam_worker_count_max = 0
    self._async_adam_update_chunk_numel = 0
    self._async_d2h_event_wait_seconds = 0.0
    self._async_cpu_adam_seconds = 0.0
    self._async_closed = False
    self._captured_slot_bytes = 0
    self._captured_slot_storage: tuple[torch.Tensor, ...] = ()
    self._d2h_streams_by_slot: tuple[torch.cuda.Stream | None, ...] = ()
    self._d2h_events_by_slot: tuple[torch.cuda.Event | None, ...] = ()
    if cpu_optimizer is not None:
      if len(self._optimizer_layer_indices) != len(self._optimizer_layer_types):
        raise ValueError("layer_indices and layer_types must have the same length")
      selected_layers = set(self._optimizer_layer_indices)
      names_by_layer: dict[int, list[str]] = {int(index): [] for index in self._optimizer_layer_indices}
      for name in cpu_optimizer.names:
        layer_index = parameter_layer_index(name)
        if layer_index is None or int(layer_index) not in selected_layers:
          continue
        names_by_layer.setdefault(int(layer_index), []).append(str(name))
      self._async_expected_names_by_layer = {
        int(layer_index): tuple(names)
        for layer_index, names in names_by_layer.items()
        if names
      }
      self._captured_slot_bytes = _max_optimizer_layer_gradient_slot_bytes(
        cpu_optimizer,
        self._optimizer_layer_indices,
      )
      self._captured_slot_storage = _allocate_captured_gradient_slot_storage(
        capacity_layers=capacity_layers,
        slot_bytes=self._captured_slot_bytes,
        pin_memory=(device is not None and device.type == "cuda"),
      )
      self._d2h_streams_by_slot = (
        tuple(torch.cuda.Stream(device=device) for _index in range(capacity_layers))
        if device is not None and device.type == "cuda"
        else tuple(None for _index in range(capacity_layers))
      )
      self._d2h_events_by_slot = (
        tuple(torch.cuda.Event() for _index in range(capacity_layers))
        if device is not None and device.type == "cuda"
        else tuple(None for _index in range(capacity_layers))
      )
      self._consumer_thread = threading.Thread(
        target=self._consume_ready_layers,
        name="gui-captured-gradient-adam",
        daemon=True,
      )
      self._consumer_thread.start()

  @property
  def has_gradients(self) -> bool:
    if self._cpu_optimizer is not None:
      return bool(self._async_tensor_counts_by_layer)
    return bool(self._gradients)

  @property
  def is_async(self) -> bool:
    return self._cpu_optimizer is not None

  def register_active_window(self, model: torch.nn.Module, active: Any) -> None:
    if not torch.is_grad_enabled():
      return
    names = tuple(getattr(active, "names", ()))
    if not names:
      return
    params = dict(model.named_parameters())
    layer_types = tuple(getattr(active.window, "layer_types", ()))
    layer_indices = tuple(getattr(active.window, "layer_indices", ()))
    layer_type_by_index = {
      int(layer_index): str(layer_type)
      for layer_index, layer_type in zip(layer_indices, layer_types, strict=False)
    }
    for name in names:
      parameter = params.get(name)
      if parameter is None or parameter.is_meta or not parameter.requires_grad:
        continue
      parameter_id = id(parameter)
      if parameter_id in self._registered_parameter_ids:
        continue
      self._registered_parameter_ids.add(parameter_id)
      layer_index = parameter_layer_index(name)
      if layer_index is not None:
        self._layer_types.setdefault(layer_index, layer_type_by_index.get(layer_index, "unknown"))
      self._handles.append(parameter.register_hook(self._make_gradient_hook(name, layer_index)))
      register_post_hook = getattr(parameter, "register_post_accumulate_grad_hook", None)
      if self._cpu_optimizer is not None and register_post_hook is None:
        raise RuntimeError("Captured-gradient async path requires register_post_accumulate_grad_hook")
      if register_post_hook is not None:
        self._handles.append(register_post_hook(lambda parameter: setattr(parameter, "grad", None)))

  def gradients(self) -> dict[str, torch.Tensor]:
    return dict(self._gradients)

  def gradient_slots(self, *, layer_indices: Sequence[int], layer_types: Sequence[str]) -> tuple[GradientBucketSlot, ...]:
    slots: list[GradientBucketSlot] = []
    for slot_id, (layer_index, layer_type) in enumerate(zip(layer_indices, layer_types, strict=True)):
      captured_type = self._layer_types.get(int(layer_index), str(layer_type))
      slots.append(
        GradientBucketSlot(
          slot_id=slot_id,
          layer_index=int(layer_index),
          layer_type=captured_type,
          tensor_count=int(self._tensor_counts_by_layer.get(int(layer_index), 0)),
          numel=int(self._numel_by_layer.get(int(layer_index), 0)),
        )
      )
    return tuple(slots)

  def close(self) -> None:
    for handle in self._handles:
      handle.remove()
    self._handles.clear()
    self._registered_parameter_ids.clear()

  def finish_async(self) -> tuple[CpuAdamWUpdateSummary, tuple[GradientBucketSlot, ...]]:
    if self._cpu_optimizer is None:
      raise RuntimeError("finish_async requires cpu_optimizer")
    if self._async_closed:
      return CpuAdamWUpdateSummary(
        updated_tensors=self._async_update_tensors,
        updated_params=self._async_update_params,
        step=self._async_update_step,
      ), self._async_gradient_slot_summaries()
    if self._ready_layers is None or self._consumer_thread is None:
      raise RuntimeError("async captured-gradient consumer is not configured")
    with self._async_lock:
      for layer_index in tuple(self._async_active_states_by_layer):
        self._enqueue_active_layer_locked(layer_index)
    self._ready_layers.put(None)
    self._consumer_thread.join()
    self._async_closed = True
    if self._consumer_error is not None:
      raise RuntimeError("Captured-gradient CPU Adam consumer failed") from self._consumer_error
    return CpuAdamWUpdateSummary(
      updated_tensors=self._async_update_tensors,
      updated_params=self._async_update_params,
      step=self._async_update_step,
    ), self._async_gradient_slot_summaries()

  def _async_gradient_slot_summaries(self) -> tuple[GradientBucketSlot, ...]:
    slots: list[GradientBucketSlot] = []
    layer_order = self._optimizer_layer_indices or tuple(sorted(self._async_tensor_counts_by_layer))
    layer_type_defaults = {
      int(index): str(layer_type)
      for index, layer_type in zip(self._optimizer_layer_indices, self._optimizer_layer_types, strict=False)
    }
    for slot_id, layer_index in enumerate(layer_order):
      tensor_count = int(self._async_tensor_counts_by_layer.get(int(layer_index), 0))
      numel = int(self._async_numel_by_layer.get(int(layer_index), 0))
      if tensor_count <= 0 and numel <= 0:
        continue
      slots.append(
        GradientBucketSlot(
          slot_id=slot_id,
          layer_index=int(layer_index),
          layer_type=self._async_layer_types_by_layer.get(int(layer_index), layer_type_defaults.get(int(layer_index), "unknown")),
          tensor_count=tensor_count,
          numel=numel,
        )
      )
    return tuple(slots)

  def async_profile_metrics(self) -> dict[str, Any]:
    if self._cpu_optimizer is None:
      return {}
    return {
      "bucket_count": int(self._async_bucket_count),
      "adam_task_count": int(self._async_adam_task_count),
      "adam_worker_count_max": int(self._async_adam_worker_count_max),
      "adam_update_chunk_numel": int(self._async_adam_update_chunk_numel),
      "d2h_event_wait_seconds": float(self._async_d2h_event_wait_seconds),
      "cpu_adam_seconds": float(self._async_cpu_adam_seconds),
    }

  def _make_gradient_hook(self, name: str, layer_index: int | None):
    def hook(gradient: torch.Tensor) -> torch.Tensor:
      if self._cpu_optimizer is not None:
        return self._async_gradient_hook(name, layer_index, gradient)
      detached = gradient.detach()
      cpu_gradient = torch.empty(tuple(detached.shape), dtype=detached.dtype, device="cpu")
      cpu_gradient.copy_(detached, non_blocking=False)
      if name in self._gradients:
        self._gradients[name].add_(cpu_gradient)
      else:
        self._gradients[name] = cpu_gradient
      if layer_index is not None:
        index = int(layer_index)
        self._tensor_counts_by_layer[index] = self._tensor_counts_by_layer.get(index, 0) + 1
        self._numel_by_layer[index] = self._numel_by_layer.get(index, 0) + int(cpu_gradient.numel())
      gradient.zero_()
      return gradient

    return hook

  def _async_gradient_hook(self, name: str, layer_index: int | None, gradient: torch.Tensor) -> torch.Tensor:
    if layer_index is None:
      raise RuntimeError(f"Captured backbone gradient is missing layer index: {name}")
    ready_state: _CapturedLayerState | None = None
    index = int(layer_index)
    with self._async_lock:
      if self._async_last_layer_index is not None and self._async_last_layer_index != index:
        for active_index in tuple(self._async_active_states_by_layer):
          if active_index != index:
            self._enqueue_active_layer_locked(active_index)
      if index in self._async_closed_layers:
        raise RuntimeError(f"Captured gradient arrived after layer bucket was closed: layer={index} name={name}")
      state = self._async_active_states_by_layer.get(index)
      if state is None:
        while self._empty_layer_slots is not None and self._empty_layer_slots.empty() and self._async_active_states_by_layer:
          oldest_layer = next(iter(self._async_active_states_by_layer))
          self._enqueue_active_layer_locked(oldest_layer)
        state = self._new_state_for_gradient(index)
        self._async_active_states_by_layer[index] = state
      self._async_last_layer_index = index
      if name in state.gradients:
        raise RuntimeError(f"Duplicate captured gradient for {name}")
      detached = gradient.detach()
      required_bytes = int(detached.numel()) * int(detached.element_size())
      dst = _captured_gradient_slot_view(
        self._captured_slot_storage[state.slot_id],
        detached,
        name=name,
        offset_bytes=state.byte_offset,
      )
      state.byte_offset += required_bytes
      if detached.device.type == "cuda":
        if state.d2h_stream is None:
          raise RuntimeError("CUDA captured-gradient path requires a preallocated D2H stream")
        if state.ready_event is None:
          raise RuntimeError("CUDA captured-gradient path requires a preallocated ready event")
        source_stream = torch.cuda.current_stream(detached.device)
        with torch.cuda.stream(state.d2h_stream):
          state.d2h_stream.wait_stream(source_stream)
          dst.copy_(detached, non_blocking=True)
          state.ready_event.record(state.d2h_stream)
        detached.record_stream(state.d2h_stream)
      else:
        dst.copy_(detached)
      state.gradients[name] = dst
      state.tensor_count += 1
      state.numel += int(dst.numel())
      expected_names = self._async_expected_names_by_layer.get(index)
      if expected_names is None:
        raise RuntimeError(f"Captured gradient layer is not managed by this optimizer window: {name}")
      if state.tensor_count > len(expected_names):
        raise RuntimeError(
          "Captured-gradient layer bucket received too many tensors: "
          f"layer={index} count={state.tensor_count} expected={len(expected_names)}"
        )
      if state.tensor_count == len(expected_names):
        missing = set(expected_names) - set(state.gradients)
        if missing:
          raise RuntimeError(f"Captured-gradient layer bucket missing tensors before ready: {sorted(missing)}")
        ready_state = self._pop_active_layer_locked(index)
    if ready_state is not None:
      if self._ready_layers is None:
        raise RuntimeError("captured-gradient ready queue is not configured")
      self._ready_layers.put(ready_state)
    if gradient.device.type != "cuda":
      gradient.zero_()
    return gradient

  def _pop_active_layer_locked(self, layer_index: int) -> "_CapturedLayerState":
    state = self._async_active_states_by_layer.pop(int(layer_index))
    self._async_closed_layers.add(int(layer_index))
    return state

  def _enqueue_active_layer_locked(self, layer_index: int) -> None:
    state = self._pop_active_layer_locked(int(layer_index))
    if state.tensor_count <= 0:
      raise RuntimeError(f"Captured-gradient layer bucket is empty: layer={layer_index}")
    if self._ready_layers is None:
      raise RuntimeError("captured-gradient ready queue is not configured")
    self._ready_layers.put(state)

  def _new_state_for_gradient(self, layer_index: int) -> "_CapturedLayerState":
    if self._empty_layer_slots is None:
      raise RuntimeError("captured-gradient slot queue is not configured")
    slot_id = self._empty_layer_slots.get(block=True)
    d2h_stream = self._d2h_streams_by_slot[slot_id] if self._d2h_streams_by_slot else None
    ready_event = self._d2h_events_by_slot[slot_id] if self._d2h_events_by_slot else None
    return _CapturedLayerState(
      slot_id=slot_id,
      layer_index=layer_index,
      layer_type=self._layer_types.get(layer_index, "unknown"),
      d2h_stream=d2h_stream,
      ready_event=ready_event,
    )

  def _consume_ready_layers(self) -> None:
    if self._ready_layers is None or self._empty_layer_slots is None or self._cpu_optimizer is None:
      return
    advance_step = True
    try:
      while True:
        state = self._ready_layers.get()
        if state is None:
          return
        if state.ready_event is not None:
          wait_started = perf_counter()
          state.ready_event.synchronize()
          self._async_d2h_event_wait_seconds += perf_counter() - wait_started
        adam_started = perf_counter()
        update = self._cpu_optimizer.apply_gradients_parallel(state.gradients, advance_step=advance_step)
        self._async_cpu_adam_seconds += perf_counter() - adam_started
        advance_step = False
        self._async_bucket_count += 1
        self._async_update_tensors += update.updated_tensors
        self._async_update_params += update.updated_params
        self._async_update_step = update.step
        self._async_adam_task_count += int(update.task_count)
        self._async_adam_worker_count_max = max(self._async_adam_worker_count_max, int(update.worker_count))
        if update.update_chunk_numel:
          self._async_adam_update_chunk_numel = int(update.update_chunk_numel)
        self._async_tensor_counts_by_layer[state.layer_index] = self._async_tensor_counts_by_layer.get(state.layer_index, 0) + state.tensor_count
        self._async_numel_by_layer[state.layer_index] = self._async_numel_by_layer.get(state.layer_index, 0) + state.numel
        self._async_layer_types_by_layer[state.layer_index] = state.layer_type
        state.gradients.clear()
        self._empty_layer_slots.put(state.slot_id)
    except BaseException as exc:
      self._consumer_error = exc


@dataclass(slots=True)
class _CapturedLayerState:
  slot_id: int
  layer_index: int
  layer_type: str
  gradients: dict[str, torch.Tensor] = field(default_factory=dict)
  tensor_count: int = 0
  numel: int = 0
  byte_offset: int = 0
  d2h_stream: torch.cuda.Stream | None = None
  ready_event: torch.cuda.Event | None = None


def _max_optimizer_layer_gradient_slot_bytes(
  cpu_optimizer: CpuAdamWStateStore,
  layer_indices: Sequence[int],
) -> int:
  selected = set(int(index) for index in layer_indices)
  bytes_by_layer: dict[int, int] = {}
  for name in cpu_optimizer.names:
    layer_index = parameter_layer_index(name)
    if layer_index is None or int(layer_index) not in selected:
      continue
    tensor = cpu_optimizer.parameter_store.tensor(name)
    bytes_by_layer[int(layer_index)] = bytes_by_layer.get(int(layer_index), 0) + int(tensor.numel()) * int(tensor.element_size())
  max_bytes = max(bytes_by_layer.values(), default=0)
  if max_bytes <= 0:
    raise RuntimeError("Captured-gradient bucket cannot determine max layer bytes")
  return max_bytes


def _allocate_captured_gradient_slot_storage(
  *,
  capacity_layers: int,
  slot_bytes: int,
  pin_memory: bool,
) -> tuple[torch.Tensor, ...]:
  if capacity_layers <= 0:
    raise ValueError("capacity_layers must be positive")
  if slot_bytes <= 0:
    raise ValueError("slot_bytes must be positive")
  if pin_memory and not torch.cuda.is_available():
    raise RuntimeError("Pinned captured-gradient slots require CUDA-enabled torch")
  storage = tuple(
    torch.empty(
      int(slot_bytes),
      dtype=torch.uint8,
      device="cpu",
      pin_memory=pin_memory,
    )
    for _index in range(capacity_layers)
  )
  if pin_memory:
    for slot_id, tensor in enumerate(storage):
      if not tensor.is_pinned():
        raise RuntimeError(f"Captured-gradient slot {slot_id} allocation is not pinned")
  return storage


def _captured_gradient_slot_view(
  storage: torch.Tensor,
  gradient: torch.Tensor,
  *,
  name: str,
  offset_bytes: int = 0,
) -> torch.Tensor:
  required_bytes = int(gradient.numel()) * int(gradient.element_size())
  if offset_bytes < 0:
    raise ValueError("offset_bytes cannot be negative")
  if offset_bytes + required_bytes > int(storage.numel()):
    raise RuntimeError(
      "Captured-gradient bucket slot capacity exceeded: "
      f"name={name} offset={offset_bytes} needed={required_bytes} capacity={int(storage.numel())}"
    )
  return storage[offset_bytes : offset_bytes + required_bytes].view(gradient.dtype).view(tuple(gradient.shape))


@dataclass(frozen=True, slots=True)
class _QwenDetachedReplayCacheResult:
  cache_build: QwenContinuousCacheAdapterBuildResult
  committed_state: QwenCommittedCacheState
  context_token_count: int
  batch_size: int


@dataclass(frozen=True, slots=True)
class _QwenContinuousSafeCommitBoundary:
  sample_index: int
  total_token_count: int
  suffix_token_count: int
  history_count: int
  suffix_history_count: int


@dataclass(frozen=True, slots=True)
class _QwenPreparedContinuousCacheBatch:
  replay: _QwenDetachedReplayCacheResult | None
  suffix_batch: GuiTextPairBatch
  suffix_cache_build: QwenContinuousCacheAdapterBuildResult
  committed_prefix_state: QwenCommittedCacheState
  prefix_token_count: int
  delta_token_count: int
  prefix_reused: bool
  safe_commit_boundary: _QwenContinuousSafeCommitBoundary | None = None


@dataclass(frozen=True, slots=True)
class _QwenReusableContinuousPrefixState:
  committed_state: QwenCommittedCacheState
  input_ids: torch.LongTensor
  history_count: int
  frame_indices: torch.LongTensor | None = None
  dt_buckets: torch.LongTensor | None = None


QWEN_REUSABLE_PREFIX_STATE_FORMAT = "guipilot.qwen_reusable_continuous_prefix_state"
QWEN_REUSABLE_PREFIX_STATE_VERSION = 1


def snapshot_qwen_reusable_prefix_state(
  state: _QwenReusableContinuousPrefixState,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
  state.committed_state.validate()
  committed = state.committed_state
  full_kv_pool = committed.full_kv_pool
  full_kv_pool.validate_block_table(committed.full_kv_block_table)
  if committed.linear_cache_store.spec.batch_size != 1:
    raise ValueError("reusable prefix linear cache state must have batch_size=1")
  if int(state.input_ids.numel()) != int(committed.context_token_count):
    raise ValueError("reusable prefix input_ids length must match committed context length")
  if state.history_count < 0:
    raise ValueError("reusable prefix history_count cannot be negative")

  block_ids = torch.tensor(tuple(int(block) for block in committed.full_kv_block_table), device=full_kv_pool.device)
  tensors: dict[str, torch.Tensor] = {
    "input_ids": state.input_ids.detach().cpu().to(dtype=torch.long).contiguous(),
    "full_kv_keys": full_kv_pool.keys.index_select(1, block_ids).detach().cpu().contiguous(),
    "full_kv_values": full_kv_pool.values.index_select(1, block_ids).detach().cpu().contiguous(),
    "linear_conv_states": committed.linear_cache_store.conv_states.detach().cpu().contiguous(),
    "linear_recurrent_states": committed.linear_cache_store.recurrent_states.detach().cpu().contiguous(),
  }
  if state.frame_indices is not None:
    tensors["frame_indices"] = state.frame_indices.detach().cpu().to(dtype=torch.long).contiguous()
  if state.dt_buckets is not None:
    tensors["dt_buckets"] = state.dt_buckets.detach().cpu().to(dtype=torch.long).contiguous()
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
  return tensors, metadata


def restore_qwen_reusable_prefix_state(
  tensors: dict[str, torch.Tensor],
  metadata: dict[str, Any],
  *,
  device: torch.device | str,
  additional_full_kv_blocks: int = 0,
) -> _QwenReusableContinuousPrefixState:
  if str(metadata.get("format", "")) != QWEN_REUSABLE_PREFIX_STATE_FORMAT:
    raise ValueError("unsupported reusable prefix state format")
  if int(metadata.get("version", -1)) != QWEN_REUSABLE_PREFIX_STATE_VERSION:
    raise ValueError("unsupported reusable prefix state version")
  if additional_full_kv_blocks < 0:
    raise ValueError("additional_full_kv_blocks cannot be negative")
  required = {
    "input_ids",
    "full_kv_keys",
    "full_kv_values",
    "linear_conv_states",
    "linear_recurrent_states",
  }
  missing = sorted(name for name in required if name not in tensors)
  if missing:
    raise ValueError(f"reusable prefix state is missing tensors: {missing}")

  full_kv_keys = tensors["full_kv_keys"].detach().cpu().contiguous()
  full_kv_values = tensors["full_kv_values"].detach().cpu().contiguous()
  if full_kv_keys.shape != full_kv_values.shape:
    raise ValueError("full_kv_keys and full_kv_values must have the same shape")
  if full_kv_keys.ndim != 5:
    raise ValueError("full KV tensors must have shape [layers, blocks, block_tokens, kv_heads, head_dim]")
  full_layer_count, committed_block_count, block_size_tokens, kv_heads, head_dim = (
    int(full_kv_keys.shape[0]),
    int(full_kv_keys.shape[1]),
    int(full_kv_keys.shape[2]),
    int(full_kv_keys.shape[3]),
    int(full_kv_keys.shape[4]),
  )
  if committed_block_count <= 0:
    raise ValueError("reusable prefix state must contain at least one committed KV block")
  declared_blocks = int(metadata.get("full_kv_committed_block_count", committed_block_count))
  if declared_blocks != committed_block_count:
    raise ValueError("full_kv_committed_block_count does not match tensor shape")
  context_token_count = int(metadata.get("context_token_count", 0))
  if context_token_count <= 0:
    raise ValueError("reusable prefix context_token_count must be positive")
  if context_token_count > committed_block_count * block_size_tokens:
    raise ValueError("reusable prefix context exceeds saved full KV capacity")

  resolved_device = torch.device(device)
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
  committed_blocks = full_kv_pool.allocate(committed_block_count)
  block_ids = torch.tensor(committed_blocks, device=full_kv_pool.device)
  full_kv_pool.keys.index_copy_(1, block_ids, full_kv_keys.to(device=full_kv_pool.device, dtype=full_kv_pool.spec.dtype))
  full_kv_pool.values.index_copy_(1, block_ids, full_kv_values.to(device=full_kv_pool.device, dtype=full_kv_pool.spec.dtype))

  conv_states = tensors["linear_conv_states"].detach().cpu().contiguous()
  recurrent_states = tensors["linear_recurrent_states"].detach().cpu().contiguous()
  if conv_states.ndim != 4:
    raise ValueError("linear_conv_states must have shape [layers, batch, conv_dim, kernel]")
  if recurrent_states.ndim != 5:
    raise ValueError("linear_recurrent_states must have shape [layers, batch, value_heads, key_dim, value_dim]")
  if int(conv_states.shape[0]) != int(recurrent_states.shape[0]):
    raise ValueError("linear cache layer counts do not match")
  if int(conv_states.shape[1]) != 1 or int(recurrent_states.shape[1]) != 1:
    raise ValueError("restored reusable prefix linear cache must have batch_size=1")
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
  linear_cache_store.conv_states.copy_(conv_states.to(device=linear_cache_store.device, dtype=linear_cache_store.spec.conv_dtype))
  linear_cache_store.recurrent_states.copy_(
    recurrent_states.to(device=linear_cache_store.device, dtype=linear_cache_store.spec.recurrent_dtype)
  )

  committed_state = QwenCommittedCacheState(
    state_id=str(metadata.get("state_id") or "restored-reusable-prefix"),
    context_token_count=context_token_count,
    full_kv_pool=full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=committed_blocks,
  )
  committed_state.validate()

  input_ids = tensors["input_ids"].detach().cpu().to(dtype=torch.long).contiguous()
  if int(input_ids.numel()) != context_token_count:
    raise ValueError("restored reusable prefix input_ids length must match context_token_count")
  history_count = int(metadata.get("history_count", 0))
  if history_count < 0:
    raise ValueError("history_count cannot be negative")
  frame_indices = tensors.get("frame_indices")
  dt_buckets = tensors.get("dt_buckets")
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
  if not batch.continuous_safe_commit_lengths:
    return None
  if not batch.continuous_prefix_lengths:
    raise ValueError("safe commit metadata requires continuous_prefix_lengths")
  if base_prefix_token_count is None:
    suffix_commit_lengths = continuous_safe_commit_suffix_lengths(batch)
  else:
    suffix_commit_lengths = tuple(
      max(0, int(commit_len) - int(base_prefix_token_count))
      for commit_len in batch.continuous_safe_commit_lengths
    )
  if not suffix_commit_lengths:
    return None
  batch_size = int(batch.input_ids.shape[0])
  best_index = max(range(batch_size), key=lambda index: int(suffix_commit_lengths[index]))
  best_suffix_len = int(suffix_commit_lengths[best_index])
  if best_suffix_len <= 0:
    return None
  total_commit_len = int(batch.continuous_safe_commit_lengths[best_index])
  base_token_count = (
    int(batch.continuous_prefix_lengths[best_index])
    if base_prefix_token_count is None
    else int(base_prefix_token_count)
  )
  if total_commit_len < base_token_count:
    raise ValueError("safe commit boundary cannot be before the reusable base prefix")
  if int((batch.labels[best_index, :total_commit_len] != IGNORE_INDEX).sum().item()) != 0:
    raise ValueError("safe commit boundary cannot include supervised label tokens")
  if batch.mm_token_type_ids is not None:
    unsafe_native_tokens = int((batch.mm_token_type_ids[best_index, base_token_count:total_commit_len] == 1).sum().item())
    if unsafe_native_tokens != 0:
      raise ValueError("safe commit boundary cannot include current native Qwen image tokens")
  history_count = 0
  suffix_history_count = 0
  if batch.continuous_safe_commit_history_lengths:
    history_count = int(batch.continuous_safe_commit_history_lengths[best_index])
    if base_prefix_history_count is not None:
      prefix_history_count = int(base_prefix_history_count)
    else:
      prefix_history_count = (
        int(batch.continuous_prefix_history_lengths[best_index])
        if batch.continuous_prefix_history_lengths
        else 0
      )
    suffix_history_count = max(0, history_count - prefix_history_count)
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
  gpu_resident_chunk_layers: int,
  cache_block_size_tokens: int,
  cache_reserved_context_tokens: int | None = None,
  state_id: str,
  device: torch.device,
  dtype: torch.dtype,
  reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
  profiler: _TrainStepProfiler | None = None,
) -> _QwenPreparedContinuousCacheBatch:
  if cache_block_size_tokens <= 0:
    raise ValueError("cache_block_size_tokens must be positive")
  if cache_reserved_context_tokens is not None and cache_reserved_context_tokens <= 0:
    raise ValueError("cache_reserved_context_tokens must be positive when provided")
  if gpu_resident_chunk_layers <= 0:
    raise ValueError("gpu_resident_chunk_layers must be positive")
  if not batch.continuous_prefix_lengths:
    raise ValueError("batch is missing continuous_prefix_lengths")
  if not batch.continuous_suffix_lengths:
    raise ValueError("batch is missing continuous_suffix_lengths")
  batch_size = int(batch.input_ids.shape[0])
  prefix_len = int(batch.continuous_prefix_lengths[0])
  if prefix_len <= 0:
    raise ValueError("continuous session cache preparation requires a nonzero prefix")
  if any(int(length) <= 0 for length in batch.continuous_suffix_lengths):
    raise ValueError("continuous session cache preparation requires a nonzero suffix")

  text_model = model.qwen.model.language_model
  all_layer_types = tuple(str(getattr(text_model.layers[index], "layer_type", "unknown")) for index in range(len(text_model.layers)))
  reusable_prefix_state = _usable_reusable_prefix_state(reusable_prefix_state, batch)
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
  if reusable_prefix_state is not None:
    suffix_batch = _build_continuous_delta_suffix_batch(
      batch,
      base_prefix_token_count=reusable_prefix_state.committed_state.context_token_count,
      base_prefix_history_count=reusable_prefix_state.history_count,
    )
    if device.type == "cuda":
      suffix_batch = _pad_continuous_suffix_batch_for_sdpa_alignment(suffix_batch)
    cache_suffix_len = int(suffix_batch.input_ids.shape[1])
    suffix_cache_build = build_qwen_continuous_cache_adapter_from_committed_state(
      committed_state=reusable_prefix_state.committed_state,
      layer_types=all_layer_types,
      suffix_token_count=cache_suffix_len,
      batch_size=batch_size,
    )
    _configure_qwen_safe_boundary_capture(
      suffix_cache_build,
      safe_commit_boundary=safe_commit_boundary,
      expected_full_attention_layers=sum(1 for layer_type in all_layer_types if layer_type == "full_attention"),
    )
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

  prefix_replay_batch = build_continuous_prefix_replay_batch(batch)
  suffix_batch = build_continuous_suffix_batch(batch)
  if device.type == "cuda":
    suffix_batch = _pad_continuous_suffix_batch_for_sdpa_alignment(suffix_batch)
  cache_suffix_len = int(suffix_batch.input_ids.shape[1])
  suffix_full_kv_blocks = (cache_suffix_len + cache_block_size_tokens - 1) // cache_block_size_tokens
  replay_full_kv_blocks = (
    int(prefix_replay_batch.input_ids.shape[1]) + cache_block_size_tokens - 1
  ) // cache_block_size_tokens
  reserved_context_blocks = 0
  if cache_reserved_context_tokens is not None:
    reserved_context_tokens = max(int(cache_reserved_context_tokens), int(batch.input_ids.shape[1]))
    reserved_context_blocks = max(
      0,
      (reserved_context_tokens + cache_block_size_tokens - 1) // cache_block_size_tokens - replay_full_kv_blocks,
    )
  replay = _run_qwen_detached_replay_to_cache(
    model=model,
    manager=manager,
    schedule=schedule,
    batch=prefix_replay_batch,
    gpu_resident_chunk_layers=gpu_resident_chunk_layers,
    cache_block_size_tokens=cache_block_size_tokens,
    state_id=state_id,
    device=device,
    dtype=dtype,
    additional_full_kv_blocks=suffix_full_kv_blocks * batch_size + reserved_context_blocks,
    profiler=profiler,
  )
  if replay.context_token_count != prefix_len:
    raise RuntimeError(
      "detached replay context length does not match continuous prefix: "
      f"replay={replay.context_token_count} prefix={prefix_len}"
    )
  suffix_cache_build = build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=replay.committed_state,
    layer_types=all_layer_types,
    suffix_token_count=cache_suffix_len,
    batch_size=batch_size,
  )
  _configure_qwen_safe_boundary_capture(
    suffix_cache_build,
    safe_commit_boundary=safe_commit_boundary,
    expected_full_attention_layers=sum(1 for layer_type in all_layer_types if layer_type == "full_attention"),
  )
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
  if state is None or not batch.continuous_prefix_lengths:
    return None
  base_len = int(state.committed_state.context_token_count)
  prefix_len = int(batch.continuous_prefix_lengths[0])
  if base_len <= 0 or base_len > prefix_len:
    return None
  if int(state.input_ids.numel()) != base_len:
    return None
  batch_size = int(batch.input_ids.shape[0])
  expected = state.input_ids.to(device=batch.input_ids.device, dtype=batch.input_ids.dtype)
  for row in range(batch_size):
    non_pad_len = int(batch.attention_mask[row].sum().item())
    if base_len > non_pad_len:
      return None
    if not torch.equal(batch.input_ids[row, :base_len], expected):
      return None
  prefix_history_lengths = _continuous_prefix_history_lengths(batch)
  if state.history_count < 0 or state.history_count > int(prefix_history_lengths[0]):
    return None
  for length in prefix_history_lengths:
    if int(length) < state.history_count:
      return None
  if state.frame_indices is not None:
    if batch.frame_indices is None:
      return None
    loaded_history_starts = _loaded_history_start_lengths(batch)
    expected_frames = state.frame_indices.to(device=batch.frame_indices.device, dtype=batch.frame_indices.dtype)
    for row in range(batch_size):
      if int(loaded_history_starts[row]) > 0:
        if int(loaded_history_starts[row]) < state.history_count:
          return None
        continue
      if not torch.equal(batch.frame_indices[row, : state.history_count], expected_frames):
        return None
  if state.dt_buckets is not None:
    if batch.dt_buckets is None:
      return None
    loaded_history_starts = _loaded_history_start_lengths(batch)
    expected_dt = state.dt_buckets.to(device=batch.dt_buckets.device, dtype=batch.dt_buckets.dtype)
    for row in range(batch_size):
      if int(loaded_history_starts[row]) > 0:
        if int(loaded_history_starts[row]) < state.history_count:
          return None
        continue
      if not torch.equal(batch.dt_buckets[row, : state.history_count], expected_dt):
        return None
  return state


def _make_reusable_prefix_state(
  batch: GuiTextPairBatch,
  committed_state: QwenCommittedCacheState,
) -> _QwenReusableContinuousPrefixState:
  prefix_len = int(committed_state.context_token_count)
  if prefix_len <= 0:
    raise ValueError("committed prefix state requires a positive context length")
  if not batch.continuous_prefix_lengths or int(batch.continuous_prefix_lengths[0]) != prefix_len:
    raise ValueError("committed prefix state must match the batch continuous prefix length")
  history_count = int(_continuous_prefix_history_lengths(batch)[0])
  frame_indices = None
  dt_buckets = None
  loaded_history_start = _loaded_history_start_lengths(batch)[0]
  if batch.frame_indices is not None and history_count > 0 and loaded_history_start == 0:
    frame_indices = batch.frame_indices[0, :history_count].detach().cpu().clone().contiguous()
  if batch.dt_buckets is not None and history_count > 0 and loaded_history_start == 0:
    dt_buckets = batch.dt_buckets[0, :history_count].detach().cpu().clone().contiguous()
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
  prefix_len = int(committed_state.context_token_count)
  if prefix_len <= 0:
    raise ValueError("committed prefix state requires a positive context length")
  row = int(sample_index)
  if row < 0 or row >= int(batch.input_ids.shape[0]):
    raise ValueError("committed boundary sample index is outside the batch")
  non_pad_len = int(batch.attention_mask[row].sum().item())
  if prefix_len > non_pad_len:
    raise ValueError("committed boundary exceeds batch non-padding length")
  if history_count < 0:
    raise ValueError("history_count cannot be negative")
  frame_indices = None
  dt_buckets = None
  loaded_history_start = _loaded_history_start_lengths(batch)[row]
  if batch.frame_indices is not None and history_count > 0 and loaded_history_start == 0:
    frame_indices = batch.frame_indices[row, :history_count].detach().cpu().clone().contiguous()
  if batch.dt_buckets is not None and history_count > 0 and loaded_history_start == 0:
    dt_buckets = batch.dt_buckets[row, :history_count].detach().cpu().clone().contiguous()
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
  adapter = build_result.adapter
  for name in (
    "_training_safe_commit_boundary",
    "_training_boundary_delta_tokens",
    "_training_boundary_sample_index",
    "_training_boundary_expected_full_attention_layers",
    "_training_boundary_captured_full_attention_layers",
    "_training_boundary_linear_cache_store",
  ):
    if hasattr(adapter, name):
      delattr(adapter, name)
  if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
    return
  setattr(adapter, "_training_safe_commit_boundary", safe_commit_boundary)
  setattr(adapter, "_training_boundary_delta_tokens", int(safe_commit_boundary.suffix_token_count))
  setattr(adapter, "_training_boundary_sample_index", int(safe_commit_boundary.sample_index))
  setattr(adapter, "_training_boundary_expected_full_attention_layers", int(expected_full_attention_layers))
  setattr(adapter, "_training_boundary_captured_full_attention_layers", set())


def _continuous_prefix_history_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
  batch_size = int(batch.input_ids.shape[0])
  if batch.continuous_prefix_history_lengths:
    if len(batch.continuous_prefix_history_lengths) != batch_size:
      raise ValueError("continuous_prefix_history_lengths must have one entry per sample")
    return tuple(int(length) for length in batch.continuous_prefix_history_lengths)
  if batch.history_clips is not None:
    return tuple(int(batch.history_clips.shape[1]) for _index in range(batch_size))
  return tuple(0 for _index in range(batch_size))


def _loaded_history_start_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
  batch_size = int(batch.input_ids.shape[0])
  if batch.loaded_history_start_lengths:
    if len(batch.loaded_history_start_lengths) != batch_size:
      raise ValueError("loaded_history_start_lengths must have one entry per sample")
    return tuple(int(length) for length in batch.loaded_history_start_lengths)
  return tuple(0 for _index in range(batch_size))


def _build_continuous_delta_suffix_batch(
  batch: GuiTextPairBatch,
  *,
  base_prefix_token_count: int,
  base_prefix_history_count: int,
) -> GuiTextPairBatch:
  if base_prefix_token_count < 0:
    raise ValueError("base_prefix_token_count cannot be negative")
  if base_prefix_history_count < 0:
    raise ValueError("base_prefix_history_count cannot be negative")
  if not batch.continuous_prefix_lengths or not batch.continuous_suffix_lengths:
    raise ValueError("continuous delta/suffix batch requires continuous length metadata")
  batch_size = int(batch.input_ids.shape[0])
  loaded_history_starts = _loaded_history_start_lengths(batch)
  prefix_history_lengths = _continuous_prefix_history_lengths(batch)
  suffix_history_lengths = (
    tuple(int(length) for length in batch.continuous_suffix_history_lengths)
    if batch.continuous_suffix_history_lengths
    else tuple(0 for _index in range(batch_size))
  )
  if len(suffix_history_lengths) != batch_size:
    raise ValueError("continuous_suffix_history_lengths must have one entry per sample")
  delta_inputs: list[torch.Tensor] = []
  delta_labels: list[torch.Tensor] = []
  delta_attention: list[torch.Tensor] = []
  delta_mm: list[torch.Tensor] = []
  context_lengths: list[int] = []
  target_lengths: list[int] = []
  prefix_lengths = tuple(int(length) for length in batch.continuous_prefix_lengths)
  suffix_lengths = tuple(int(length) for length in batch.continuous_suffix_lengths)
  if any(length < base_prefix_token_count for length in prefix_lengths):
    raise ValueError("base prefix cannot be longer than the batch continuous prefix")
  max_len = max(
    int(batch.attention_mask[row].sum().item()) - base_prefix_token_count
    for row in range(batch_size)
  )
  if max_len <= 0:
    raise ValueError("delta/suffix training batch cannot be empty")
  for row in range(batch_size):
    non_pad_len = int(batch.attention_mask[row].sum().item())
    prefix_len = prefix_lengths[row]
    suffix_len = suffix_lengths[row]
    if prefix_len + suffix_len != non_pad_len:
      raise ValueError(
        "continuous prefix/suffix lengths do not match non-padding length: "
        f"prefix={prefix_len} suffix={suffix_len} non_pad={non_pad_len}"
      )
    start = base_prefix_token_count
    end = non_pad_len
    pad_count = max_len - (end - start)
    delta_inputs.append(_right_pad_1d(batch.input_ids[row, start:end], pad_count, int(SequencePackingConfig().pad_token_id)))
    delta_labels.append(_right_pad_1d(batch.labels[row, start:end], pad_count, IGNORE_INDEX))
    delta_attention.append(_right_pad_1d(batch.attention_mask[row, start:end], pad_count, 0))
    if batch.mm_token_type_ids is not None:
      delta_mm.append(_right_pad_1d(batch.mm_token_type_ids[row, start:end], pad_count, 0))
    context_lengths.append(int(batch.context_lengths[row]) - base_prefix_token_count)
    target_lengths.append(int(batch.target_lengths[row]))
  history = _slice_delta_suffix_history(
    batch,
    start_history_count=base_prefix_history_count,
    prefix_history_lengths=prefix_history_lengths,
    suffix_history_lengths=suffix_history_lengths,
  )
  mm_token_type_ids = torch.stack(delta_mm, dim=0).contiguous() if delta_mm else None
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
    continuous_suffix_lengths=tuple(int(batch.attention_mask[row].sum().item()) - base_prefix_token_count for row in range(batch_size)),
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
  if pad_count <= 0:
    return values.contiguous()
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
  lengths = tuple(
    max(0, int(prefix_history_lengths[row]) - start_history_count) + int(suffix_history_lengths[row])
    for row in range(int(batch.input_ids.shape[0]))
  )
  if batch.history_clips is None:
    if any(length > 0 for length in lengths):
      raise ValueError("history length metadata requires history_clips")
    return None, None, None
  max_len = max(lengths, default=0)
  if max_len <= 0:
    return None, None, None
  batch_size = int(batch.input_ids.shape[0])
  clips = torch.zeros(
    (batch_size, max_len, *tuple(batch.history_clips.shape[2:])),
    dtype=batch.history_clips.dtype,
    device=batch.history_clips.device,
  )
  frame_indices = None
  dt_buckets = None
  if batch.frame_indices is not None:
    frame_indices = torch.zeros((batch_size, max_len), dtype=batch.frame_indices.dtype, device=batch.frame_indices.device)
  if batch.dt_buckets is not None:
    dt_buckets = torch.zeros((batch_size, max_len), dtype=batch.dt_buckets.dtype, device=batch.dt_buckets.device)
  for row, length in enumerate(lengths):
    if length <= 0:
      continue
    start = int(start_history_count)
    loaded_start = int(_loaded_history_start_lengths(batch)[row])
    if start < loaded_start:
      raise ValueError(
        "delta/suffix history slice starts before loaded memory slots: "
        f"start={start} loaded_start={loaded_start}"
      )
    relative_start = start - loaded_start
    end = relative_start + int(length)
    if end > int(batch.history_clips.shape[1]):
      raise ValueError(
        "delta/suffix history slice exceeds available memory slots: "
        f"start={start} loaded_start={loaded_start} length={length} slots={int(batch.history_clips.shape[1])}"
      )
    clips[row, :length].copy_(batch.history_clips[row, relative_start:end])
    if frame_indices is not None and batch.frame_indices is not None:
      frame_indices[row, :length].copy_(batch.frame_indices[row, relative_start:end])
    if dt_buckets is not None and batch.dt_buckets is not None:
      dt_buckets[row, :length].copy_(batch.dt_buckets[row, relative_start:end])
  return clips.contiguous(), frame_indices, dt_buckets


def _normalize_qwen_working_block_tables(
  block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
  if not block_table:
    return ((),)
  first = block_table[0]
  if isinstance(first, tuple):
    return tuple(tuple(int(block) for block in table) for table in block_table)  # type: ignore[arg-type]
  return (tuple(int(block) for block in block_table),)  # type: ignore[arg-type]


def _release_qwen_suffix_working_blocks(
  build_result: QwenContinuousCacheAdapterBuildResult,
  *,
  keep_blocks: Iterable[int] = (),
) -> None:
  block_table = build_result.full_kv_working_block_table
  if not block_table:
    return
  keep = {int(block) for block in keep_blocks}
  tables = _normalize_qwen_working_block_tables(block_table)
  for table in tables:
    releasable = tuple(block for block in table if block not in keep)
    if releasable:
      build_result.full_kv_pool.release(releasable)


def _commit_qwen_safe_boundary_working_state(
  prepared: _QwenPreparedContinuousCacheBatch,
  *,
  state_id: str,
) -> tuple[QwenCommittedCacheState, tuple[int, ...]] | None:
  safe_commit_boundary = getattr(prepared, "safe_commit_boundary", None)
  if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
    return None
  build_result = prepared.suffix_cache_build
  adapter = build_result.adapter
  expected_full_layers = int(getattr(adapter, "_training_boundary_expected_full_attention_layers", 0) or 0)
  captured_full_layers = getattr(adapter, "_training_boundary_captured_full_attention_layers", None)
  if expected_full_layers > 0:
    if captured_full_layers is None:
      raise RuntimeError("safe commit boundary capture did not initialize full-attention tracking")
    if len(captured_full_layers) != expected_full_layers:
      raise RuntimeError(
        "safe commit boundary did not capture every full-attention layer: "
        f"captured={len(captured_full_layers)} expected={expected_full_layers}"
      )
  boundary_linear_cache_store = getattr(adapter, "_training_boundary_linear_cache_store", None)
  if boundary_linear_cache_store is None:
    raise RuntimeError("safe commit boundary did not capture linear-attention state")
  block_size = int(build_result.full_kv_pool.spec.block_size_tokens)
  committed_working_block_count = (int(safe_commit_boundary.suffix_token_count) + block_size - 1) // block_size
  working_tables = _normalize_qwen_working_block_tables(build_result.full_kv_working_block_table)
  sample_index = int(safe_commit_boundary.sample_index)
  if sample_index >= len(working_tables):
    raise RuntimeError(
      "safe commit boundary sample index exceeds working KV tables: "
      f"sample={sample_index} tables={len(working_tables)}"
    )
  keep_blocks = tuple(working_tables[sample_index][:committed_working_block_count])
  committed_state = commit_qwen_cache_adapter_sample_working_state(
    build_result=build_result,
    state_id=state_id,
    sample_index=sample_index,
    context_token_count=int(safe_commit_boundary.total_token_count),
    boundary_linear_cache_store=boundary_linear_cache_store,
    committed_working_block_count=committed_working_block_count,
  )
  return committed_state, keep_blocks


def _pad_continuous_suffix_batch_for_sdpa_alignment(
  batch: GuiTextPairBatch,
  *,
  alignment: int = 128,
  pad_token_id: int = SequencePackingConfig().pad_token_id,
) -> GuiTextPairBatch:
  if alignment <= 0:
    raise ValueError("alignment must be positive")
  seq_len = int(batch.input_ids.shape[1])
  pad_count = (-seq_len) % alignment
  if pad_count == 0:
    return batch
  batch_size = int(batch.input_ids.shape[0])
  input_pad = torch.full((batch_size, pad_count), int(pad_token_id), dtype=batch.input_ids.dtype, device=batch.input_ids.device)
  label_pad = torch.full((batch_size, pad_count), IGNORE_INDEX, dtype=batch.labels.dtype, device=batch.labels.device)
  attention_pad = torch.zeros((batch_size, pad_count), dtype=batch.attention_mask.dtype, device=batch.attention_mask.device)
  mm_token_type_ids = batch.mm_token_type_ids
  if mm_token_type_ids is not None:
    mm_pad = torch.zeros((batch_size, pad_count), dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device)
    mm_token_type_ids = torch.cat((mm_token_type_ids, mm_pad), dim=1).contiguous()
  padded_suffix_len = seq_len + pad_count
  return GuiTextPairBatch(
    input_ids=torch.cat((batch.input_ids, input_pad), dim=1).contiguous(),
    labels=torch.cat((batch.labels, label_pad), dim=1).contiguous(),
    attention_mask=torch.cat((batch.attention_mask, attention_pad), dim=1).contiguous(),
    context_lengths=batch.context_lengths,
    target_lengths=batch.target_lengths,
    target_chunk_starts=batch.target_chunk_starts,
    history_clips=batch.history_clips,
    frame_indices=batch.frame_indices,
    dt_buckets=batch.dt_buckets,
    pixel_values=batch.pixel_values,
    pixel_values_videos=batch.pixel_values_videos,
    image_grid_thw=batch.image_grid_thw,
    video_grid_thw=batch.video_grid_thw,
    mm_token_type_ids=mm_token_type_ids,
    continuous_prefix_lengths=batch.continuous_prefix_lengths,
    continuous_suffix_lengths=tuple(padded_suffix_len for _index in range(batch_size)),
    current_context_suffix_lengths=batch.current_context_suffix_lengths,
    continuous_prefix_history_lengths=batch.continuous_prefix_history_lengths,
    continuous_suffix_history_lengths=batch.continuous_suffix_history_lengths,
    continuous_safe_commit_lengths=batch.continuous_safe_commit_lengths,
    continuous_safe_commit_history_lengths=batch.continuous_safe_commit_history_lengths,
  )


def _run_qwen_detached_replay_to_cache(
  *,
  model: GuiVLAModel,
  manager: MultiLayerWindowResidentManager,
  schedule: TrainingScheduleConfig,
  batch: GuiTextPairBatch,
  gpu_resident_chunk_layers: int,
  cache_block_size_tokens: int,
  state_id: str,
  device: torch.device,
  dtype: torch.dtype,
  additional_full_kv_blocks: int = 0,
  profiler: _TrainStepProfiler | None = None,
) -> _QwenDetachedReplayCacheResult:
  if cache_block_size_tokens <= 0:
    raise ValueError("cache_block_size_tokens must be positive")
  if gpu_resident_chunk_layers <= 0:
    raise ValueError("gpu_resident_chunk_layers must be positive")
  if int(batch.input_ids.shape[0]) != 1:
    raise RuntimeError("detached replay currently supports batch size 1")
  text_model = model.qwen.model.language_model
  input_ids = batch.input_ids.to(device=device)
  attention_mask = batch.attention_mask.to(device=device)
  batch_size = int(input_ids.shape[0])
  seq_len = int(input_ids.shape[1])
  hidden_states, position_ids = _prepare_qwen_training_inputs(
    model,
    batch,
    input_ids=input_ids,
    attention_mask=attention_mask,
    device=device,
  )
  text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
    position_ids=position_ids,
    batch_size=batch_size,
    seq_len=seq_len,
    device=device,
  )
  position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)
  all_layer_types = tuple(str(getattr(text_model.layers[index], "layer_type", "unknown")) for index in range(len(text_model.layers)))
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=schedule.num_layers,
    chunk_size=gpu_resident_chunk_layers,
    layer_types=all_layer_types,
  )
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
  with torch.no_grad():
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
  committed_state = commit_qwen_cache_adapter_working_state(
    build_result=cache_build,
    state_id=state_id,
    context_token_count=seq_len,
  )
  return _QwenDetachedReplayCacheResult(
    cache_build=cache_build,
    committed_state=committed_state,
    context_token_count=seq_len,
    batch_size=batch_size,
  )


class CpuResidentVisualOptimizer:
  """CPU AdamW wrapper for resident visual/non-backbone modules.

  The module parameters stay resident on the active device for forward/backward.
  Gradients are copied to CPU, AdamW state is updated in CpuAdamWStateStore, and
  the updated CPU master parameters are copied back to the resident module.
  """

  def __init__(
    self,
    module: torch.nn.Module,
    *,
    learning_rate: float,
    master_dtype: torch.dtype,
  ) -> None:
    self.module = module
    self.names = tuple(name for name, parameter in module.named_parameters() if parameter.requires_grad)
    if not self.names:
      raise ValueError("CpuResidentVisualOptimizer requires trainable parameters")
    self.parameter_store = CpuMasterParameterStore.from_model(module, dtype=master_dtype, names=self.names)
    self.cpu_optimizer = CpuAdamWStateStore(
      self.parameter_store,
      self.names,
      CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
    )
    self.param_groups = [{"params": [parameter for _, parameter in module.named_parameters() if parameter.requires_grad]}]
    self.last_update = CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=0)

  @property
  def state_tensor_count(self) -> int:
    return self.cpu_optimizer.state_tensor_count

  @property
  def state_numel(self) -> int:
    return self.cpu_optimizer.state_numel

  def zero_grad(self, set_to_none: bool = True) -> None:
    for parameter in self._named_parameters().values():
      if parameter.grad is None:
        continue
      if set_to_none:
        parameter.grad = None
      else:
        parameter.grad.detach_()
        parameter.grad.zero_()

  def step(self, *, profiler: _TrainStepProfiler | None = None) -> CpuAdamWUpdateSummary:
    params = self._named_parameters()
    with (profiler.stage("resident_visual_optimizer.grad_d2h") if profiler is not None else nullcontext()):
      gradients = {
        name: parameter.grad.detach().to(device="cpu", non_blocking=True)
        for name, parameter in params.items()
        if parameter.grad is not None
      }
    with (profiler.stage("resident_visual_optimizer.cpu_adam") if profiler is not None else nullcontext()):
      self.last_update = self.cpu_optimizer.apply_gradients_parallel(gradients)
    if gradients:
      with (profiler.stage("resident_visual_optimizer.reload_h2d") if profiler is not None else nullcontext()):
        self._load_updated_parameters_to_module(params.keys())
    return self.last_update

  def state_dict(self) -> dict[str, object]:
    cpu_state = self.cpu_optimizer.state_dict()
    exp_avg = cpu_state["exp_avg"]
    exp_avg_sq = cpu_state["exp_avg_sq"]
    state = {
      name: {
        "exp_avg": exp_avg[name].clone(),
        "exp_avg_sq": exp_avg_sq[name].clone(),
      }
      for name in self.names
    }
    return {
      "optimizer_type": "cpu_adamw_resident_visual",
      "cpu_adamw": cpu_state,
      "state": state,
      "param_groups": [{"params": list(self.names)}],
    }

  def load_state_dict(self, state: dict[str, object]) -> None:
    if "cpu_adamw" in state:
      cpu_state = state["cpu_adamw"]
      if not isinstance(cpu_state, dict):
        raise ValueError("cpu_adamw resident optimizer state must be a dictionary")
      self.cpu_optimizer.load_state_dict(cpu_state)
      self._load_updated_parameters_to_module(self.names)
      return
    if "exp_avg" in state and "exp_avg_sq" in state:
      self.cpu_optimizer.load_state_dict(state)
      self._load_updated_parameters_to_module(self.names)
      return
    raise ValueError("Unsupported resident optimizer state format")

  def _named_parameters(self) -> dict[str, torch.nn.Parameter]:
    params = dict(self.module.named_parameters())
    return {name: params[name] for name in self.names}

  def _load_updated_parameters_to_module(self, names: Iterable[str]) -> None:
    params = self._named_parameters()
    for name in names:
      target = params[name]
      self.parameter_store.load_to_model(
        self.module,
        [name],
        device=target.device,
        dtype=target.dtype,
      )


def _apply_layer_gradients_with_bucket(
  *,
  model: torch.nn.Module,
  layer_indices: Sequence[int],
  layer_types: Sequence[str],
  cpu_optimizer: CpuAdamWStateStore,
  gradient_bucket_layers: int,
  profiler: _TrainStepProfiler | None = None,
) -> tuple[CpuAdamWUpdateSummary, tuple[GradientBucketSlot, ...]]:
  bucket = AsyncLayerGradientBucketPool(
    capacity_layers=max(1, gradient_bucket_layers),
    device=_first_parameter_device(model),
    max_slot_bytes=_max_gradient_slot_bytes(model, layer_indices),
  )
  gradient_slots: list[GradientBucketSlot] = []
  pending_slot_ids: list[int] = []
  pending_layers = 0
  update_step = cpu_optimizer.step
  updated_tensors = 0
  updated_params = 0
  advance_step = True

  def flush_pending() -> None:
    nonlocal advance_step, pending_layers, update_step, updated_tensors, updated_params
    if not pending_slot_ids:
      return
    for slot_id in pending_slot_ids:
      with (profiler.stage("gradient_d2h_wait") if profiler is not None else nullcontext()):
        gradients = bucket.gradients(slot_id, wait=True)
      if gradients:
        with (profiler.stage("cpu_adam_update") if profiler is not None else nullcontext()):
          update = cpu_optimizer.apply_gradients_parallel(gradients, advance_step=advance_step)
        advance_step = False
        update_step = update.step
        updated_tensors += update.updated_tensors
        updated_params += update.updated_params
      with (profiler.stage("gradient_bucket_release") if profiler is not None else nullcontext()):
        bucket.release(slot_id)
    pending_slot_ids.clear()
    pending_layers = 0

  for layer_index, layer_type in zip(layer_indices, layer_types, strict=True):
    if pending_layers >= bucket.capacity_layers:
      flush_pending()
    with (profiler.stage("gradient_bucket_acquire_enqueue_d2h") if profiler is not None else nullcontext()):
      slot = bucket.acquire_from_model(
        model,
        layer_index=layer_index,
        layer_type=layer_type,
        clear_model_grads=True,
      )
    gradient_slots.append(
      GradientBucketSlot(
        slot_id=slot.slot_id,
        layer_index=slot.layer_index,
        layer_type=slot.layer_type,
        tensor_count=slot.tensor_count,
        numel=slot.numel,
      )
    )
    pending_slot_ids.append(slot.slot_id)
    pending_layers += 1
    if pending_layers >= bucket.capacity_layers:
      flush_pending()

  flush_pending()
  return CpuAdamWUpdateSummary(
    updated_tensors=updated_tensors,
    updated_params=updated_params,
    step=update_step,
  ), tuple(gradient_slots)


def _apply_captured_layer_gradients(
  *,
  capture: _EvictedParameterGradientCapture,
  layer_indices: Sequence[int],
  layer_types: Sequence[str],
  cpu_optimizer: CpuAdamWStateStore,
  profiler: _TrainStepProfiler | None = None,
) -> tuple[CpuAdamWUpdateSummary, tuple[GradientBucketSlot, ...]]:
  gradients = capture.gradients()
  if not gradients:
    return CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=cpu_optimizer.step), ()
  with (profiler.stage("captured_gradient_cpu_adam_update") if profiler is not None else nullcontext()):
    update = cpu_optimizer.apply_gradients_parallel(gradients, advance_step=True)
  return update, capture.gradient_slots(layer_indices=layer_indices, layer_types=layer_types)


def _first_parameter_device(model: torch.nn.Module) -> torch.device:
  for parameter in model.parameters():
    if not parameter.is_meta:
      return parameter.device
  return torch.device("cpu")


def _max_gradient_slot_bytes(model: torch.nn.Module, layer_indices: Sequence[int]) -> int | None:
  selected = set(layer_indices)
  bytes_by_layer: dict[int, int] = {}
  for name, parameter in model.named_parameters():
    layer_index = parameter_layer_index(name)
    if layer_index not in selected:
      continue
    if parameter.is_meta:
      continue
    tensor_bytes = parameter.numel() * parameter.element_size()
    bytes_by_layer[layer_index] = bytes_by_layer.get(layer_index, 0) + tensor_bytes
  max_bytes = max(bytes_by_layer.values(), default=0)
  return max_bytes if max_bytes > 0 else None


def _qwen_train_step_once(
  *,
  model: GuiVLAModel,
  manager: MultiLayerWindowResidentManager,
  cpu_optimizer: CpuAdamWStateStore,
  schedule: TrainingScheduleConfig,
  train_window,
  layer_types: tuple[str, ...],
  gpu_resident_chunk_layers: int,
  checkpoint_recompute_layers: int,
  seq_len: int,
  batch_size: int,
  device: torch.device,
  input_offset: int,
  batch: GuiTextPairBatch | None = None,
  visual_optimizer: CpuResidentVisualOptimizer | None = None,
  cache_params: Any | None = None,
  profile_enabled: bool | None = None,
) -> _QwenTrainStepInternalResult:
  anomaly_enabled = os.environ.get("GUIPILOT_TRAIN_ANOMALY") == "1"
  if anomaly_enabled:
    torch.autograd.set_detect_anomaly(True, check_nan=False)
  train_visual_modules = visual_optimizer is not None
  if visual_optimizer is not None:
    visual_optimizer.zero_grad(set_to_none=True)
  text_model = model.qwen.model.language_model
  batch = batch or _build_qwen_text_pair_smoke_batch(seq_len=seq_len, batch_size=batch_size, input_offset=input_offset)
  profiler = _TrainStepProfiler(
    enabled=_train_profile_enabled() if profile_enabled is None else bool(profile_enabled),
    device=device,
  )
  with profiler.stage("batch_to_device"):
    input_ids = batch.input_ids.to(device=device)
    labels = batch.labels.to(device=device)
    attention_mask = batch.attention_mask.to(device=device)
  batch_size = int(input_ids.shape[0])
  seq_len = int(input_ids.shape[1])
  with profiler.stage("prepare_inputs_embeds"):
    hidden_states, position_ids = _prepare_qwen_training_inputs(
      model,
      batch,
      input_ids=input_ids,
      attention_mask=attention_mask,
      device=device,
    )
  with profiler.stage("position_embeddings"):
    text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
      position_ids=position_ids,
      batch_size=batch_size,
      seq_len=seq_len,
      device=device,
    )
    position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)

  all_layer_types = tuple(str(getattr(text_model.layers[index], "layer_type", "unknown")) for index in range(len(text_model.layers)))
  gradient_capture = _EvictedParameterGradientCapture(
    cpu_optimizer=cpu_optimizer,
    layer_indices=train_window.layer_indices,
    layer_types=layer_types,
    capacity_layers=schedule.gradient_bucket_layers,
    device=device,
  )
  prefix_chunks = _layer_span_chunks(
    start=0,
    end_exclusive=train_window.start,
    chunk_size=gpu_resident_chunk_layers,
    layer_types=all_layer_types,
  )
  checkpoint_segment_layers = min(checkpoint_recompute_layers, gpu_resident_chunk_layers)
  prefix_segments = _layer_span_chunks(
    start=0,
    end_exclusive=train_window.start,
    chunk_size=checkpoint_segment_layers,
    layer_types=all_layer_types,
  )
  train_segments = _layer_span_chunks(
    start=train_window.start,
    end_exclusive=train_window.end_exclusive,
    chunk_size=checkpoint_segment_layers,
    layer_types=all_layer_types,
  )
  suffix_segments = _layer_span_chunks(
    start=train_window.end_exclusive,
    end_exclusive=schedule.num_layers,
    chunk_size=checkpoint_segment_layers,
    layer_types=all_layer_types,
  )
  training_cache_params = _read_only_qwen_training_cache(cache_params)
  with profiler.stage("prefix_forward"):
    if train_visual_modules:
      hidden_states = _run_qwen_checkpointed_chunks(
        manager=manager,
        text_model=text_model,
        hidden_states=hidden_states,
        segments=prefix_segments,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
        resident_chunk_layers=gpu_resident_chunk_layers,
        keep_resident_on_grad=False,
        cache_params=training_cache_params,
        profiler=profiler,
        profile_scope="prefix",
      )
    else:
      hidden_states = _run_qwen_no_grad_chunks(
        manager=manager,
        text_model=text_model,
        hidden_states=hidden_states,
        chunks=prefix_chunks,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
        cache_params=training_cache_params,
        restore_cache_after_forward=training_cache_params is not None,
        profiler=profiler,
        profile_scope="prefix",
      )
      hidden_states = hidden_states.detach().requires_grad_(True)
  with profiler.stage("train_window_forward"):
    hidden_states = _run_qwen_checkpointed_chunks(
      manager=manager,
      text_model=text_model,
      hidden_states=hidden_states,
      segments=train_segments,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
      position_embeddings=position_embeddings,
      resident_chunk_layers=gpu_resident_chunk_layers,
      keep_resident_on_grad=False,
      cache_params=training_cache_params,
      gradient_capture=gradient_capture,
      profiler=profiler,
      profile_scope="train",
    )
  with profiler.stage("suffix_forward"):
    hidden_states = _run_qwen_checkpointed_chunks(
      manager=manager,
      text_model=text_model,
      hidden_states=hidden_states,
      segments=suffix_segments,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
      position_embeddings=position_embeddings,
      resident_chunk_layers=gpu_resident_chunk_layers,
      keep_resident_on_grad=False,
      cache_params=training_cache_params,
      profiler=profiler,
      profile_scope="suffix",
    )

  has_supervised_labels = bool((labels[:, 1:] != IGNORE_INDEX).any().item()) if labels.shape[1] > 1 else False
  with profiler.stage("loss_forward"):
    if has_supervised_labels:
      hidden_states = text_model.norm(hidden_states)
      loss = _masked_causal_lm_loss_from_hidden(
        hidden_states,
        model.qwen.lm_head,
        labels,
        require_fused=device.type == "cuda",
      )
      if not bool(torch.isfinite(loss.detach()).item()):
        raise RuntimeError(f"Non-finite Qwen training loss: {float(loss.detach().cpu())}")
    else:
      loss = hidden_states.new_zeros(())
  if has_supervised_labels:
    with profiler.stage("backward"):
      loss.backward()
    if anomaly_enabled:
      torch.autograd.set_detect_anomaly(False)
    with profiler.stage("loss_to_cpu"):
      loss_value = float(loss.detach().cpu())

    if gradient_capture.is_async:
      with profiler.stage("captured_gradient_async_finish"):
        update, gradient_slots = gradient_capture.finish_async()
    elif gradient_capture.has_gradients:
      update, gradient_slots = _apply_captured_layer_gradients(
        capture=gradient_capture,
        layer_indices=train_window.layer_indices,
        layer_types=layer_types,
        cpu_optimizer=cpu_optimizer,
        profiler=profiler if profiler.enabled else None,
      )
    else:
      update, gradient_slots = _apply_layer_gradients_with_bucket(
        model=model,
        layer_indices=train_window.layer_indices,
        layer_types=layer_types,
        cpu_optimizer=cpu_optimizer,
        gradient_bucket_layers=schedule.gradient_bucket_layers,
        profiler=profiler if profiler.enabled else None,
      )
  else:
    if anomaly_enabled:
      torch.autograd.set_detect_anomaly(False)
    with profiler.stage("loss_to_cpu"):
      loss_value = 0.0
    if gradient_capture.is_async:
      with profiler.stage("captured_gradient_async_finish"):
        update, gradient_slots = gradient_capture.finish_async()
    else:
      update = CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=cpu_optimizer.step)
      gradient_slots = ()
  captured_gradient_async_profile = gradient_capture.async_profile_metrics()
  gradient_capture.close()
  resident_update_params = 0
  if visual_optimizer is not None and has_supervised_labels:
    with profiler.stage("resident_visual_optimizer"):
      visual_optimizer.step(profiler=profiler if profiler.enabled else None)
      resident_update_params = sum(
        parameter.numel()
        for group in visual_optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad
      )
      visual_optimizer.zero_grad(set_to_none=True)
  elif visual_optimizer is not None:
    visual_optimizer.zero_grad(set_to_none=True)
  with profiler.stage("cleanup"):
    del loss
    del hidden_states
    del position_embeddings
    _qwen_train_step_cleanup(device)

  with profiler.stage("manager_close"):
    manager.close()
  profile_metrics = profiler.to_metrics()
  if profile_metrics and captured_gradient_async_profile:
    profile_metrics["captured_gradient_async"] = captured_gradient_async_profile
    stage_seconds = dict(profile_metrics.get("stage_seconds", {}))
    stage_seconds["captured_gradient_async.d2h_event_wait"] = float(
      captured_gradient_async_profile.get("d2h_event_wait_seconds", 0.0)
    )
    stage_seconds["captured_gradient_async.cpu_adam"] = float(
      captured_gradient_async_profile.get("cpu_adam_seconds", 0.0)
    )
    profile_metrics["stage_seconds"] = stage_seconds
    profile_metrics["profiled_stage_seconds_total"] = sum(stage_seconds.values())
  return _QwenTrainStepInternalResult(
    loss=loss_value,
    update=update,
    gradient_slots=tuple(gradient_slots),
    resident_update_params=resident_update_params,
    resident_optimizer_state_tensors=_optimizer_state_tensor_count(visual_optimizer),
    resident_optimizer_state_numel=_optimizer_state_numel(visual_optimizer),
    seq_len=seq_len,
    batch_size=batch_size,
    loss_skipped=not has_supervised_labels,
    profile=profile_metrics,
  )


def _prepare_qwen_training_inputs_embeds(
  model: GuiVLAModel,
  batch: GuiTextPairBatch,
  input_ids: torch.LongTensor,
  device: torch.device,
) -> torch.Tensor:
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
  if batch.history_clips is None:
    history_clips = None
    frame_indices = None
    dt_buckets = None
  else:
    if _module_has_meta_parameters(model.memory_encoder) or _module_has_meta_parameters(model.memory_bridge):
      raise RuntimeError("GUI visual modules are still on meta device; build GuiVLAModel with materialize_gui_modules=True")
    history_clips = batch.history_clips.to(device=device)
    frame_indices = None if batch.frame_indices is None else batch.frame_indices.to(device=device)
    dt_buckets = None if batch.dt_buckets is None else batch.dt_buckets.to(device=device)
  if batch.history_clips is not None and (
    _module_has_meta_parameters(model.memory_encoder) or _module_has_meta_parameters(model.memory_bridge)
  ):
    raise RuntimeError("GUI visual modules are still on meta device; build GuiVLAModel with materialize_gui_modules=True")
  embedding_weight = model.qwen.get_input_embeddings().weight
  target_dtype = embedding_weight.dtype if torch.is_floating_point(embedding_weight) else torch.float32
  if batch.history_clips is not None:
    if _module_needs_device_dtype_transfer(model.memory_encoder, device=device, dtype=target_dtype):
      model.memory_encoder.to(device=device, dtype=target_dtype)
    if _module_needs_device_dtype_transfer(model.memory_bridge, device=device, dtype=target_dtype):
      model.memory_bridge.to(device=device, dtype=target_dtype)
  return prepare_qwen_layerwise_inputs_embeds(
    model,
    input_ids=input_ids,
    attention_mask=attention_mask,
    history_clips=history_clips,
    frame_indices=frame_indices,
    dt_buckets=dt_buckets,
    pixel_values=None if getattr(batch, "pixel_values", None) is None else batch.pixel_values.to(device=device, dtype=target_dtype),
    pixel_values_videos=None if getattr(batch, "pixel_values_videos", None) is None else batch.pixel_values_videos.to(device=device, dtype=target_dtype),
    image_grid_thw=None if getattr(batch, "image_grid_thw", None) is None else batch.image_grid_thw.to(device=device),
    video_grid_thw=None if getattr(batch, "video_grid_thw", None) is None else batch.video_grid_thw.to(device=device),
    mm_token_type_ids=None if getattr(batch, "mm_token_type_ids", None) is None else batch.mm_token_type_ids.to(device=device),
  )


def _module_has_meta_parameters(module: torch.nn.Module) -> bool:
  return any(parameter.is_meta for parameter in module.parameters())


def _module_needs_device_dtype_transfer(module: torch.nn.Module, *, device: torch.device, dtype: torch.dtype) -> bool:
  for tensor in tuple(module.parameters()) + tuple(module.buffers()):
    if tensor.is_meta:
      return True
    if tensor.device != device:
      return True
    if torch.is_floating_point(tensor) and tensor.dtype != dtype:
      return True
  return False


def _batch_has_native_qwen_visual_inputs(batch: GuiTextPairBatch) -> bool:
  return any(
    value is not None
    for value in (
      getattr(batch, "pixel_values", None),
      getattr(batch, "pixel_values_videos", None),
      getattr(batch, "image_grid_thw", None),
      getattr(batch, "video_grid_thw", None),
      getattr(batch, "mm_token_type_ids", None),
    )
  )


def _batch_uses_visual_memory(batch: GuiTextPairBatch | None) -> bool:
  return batch is not None and getattr(batch, "history_clips", None) is not None


def _cycler_may_use_visual_memory(cycler: BatchCycler | None, first_batch: GuiTextPairBatch | None) -> bool:
  if _batch_uses_visual_memory(first_batch):
    return True
  declared = getattr(cycler, "may_use_visual_memory", None)
  if declared is not None:
    return bool(declared)
  samples = getattr(cycler, "samples", ())
  try:
    return any(bool(getattr(sample, "history_frame_pairs", ())) for sample in samples)
  except TypeError:
    return False


def _cycler_metrics_for_last_batch(cycler: BatchCycler | None) -> dict[str, Any]:
  if cycler is None:
    return {}
  provider = getattr(cycler, "metrics_for_last_batch", None)
  if provider is None:
    return {}
  metrics = provider()
  return dict(metrics) if isinstance(metrics, dict) else {}


@dataclass(frozen=True, slots=True)
class _PrefetchedSessionBatch:
  raw_cursor: int
  next_cursor: int
  sample_indices: tuple[int, ...]
  loaded_history_start_count: int | None
  batch: GuiTextPairBatch


class _SessionTrainingBatchPrefetcher:
  def __init__(self) -> None:
    self._executor: ThreadPoolExecutor | None = None
    self._future: Future[_PrefetchedSessionBatch] | None = None

  def submit_next(
    self,
    cycler: BatchCycler | None,
    *,
    loaded_history_start_count: int | None,
  ) -> None:
    if not _can_prefetch_session_batch(cycler):
      self._discard_pending()
      return
    assert cycler is not None
    raw_cursor = int(getattr(cycler, "_cursor"))
    samples = tuple(getattr(cycler, "samples"))
    if not samples:
      self._discard_pending()
      return
    start = raw_cursor % len(samples)
    micro_batch_size = max(1, int(getattr(cycler, "micro_batch_size", 1)))
    take = min(micro_batch_size, len(samples) - start)
    sample_indices = tuple(range(start, start + take))
    if not sample_indices:
      self._discard_pending()
      return
    normalized_history_start = None if loaded_history_start_count is None else int(loaded_history_start_count)
    if self._future is not None and not self._future.done():
      return
    if self._executor is None:
      self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gui-batch-prefetch")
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
    if not _can_prefetch_session_batch(cycler):
      self._discard_pending()
      return None
    future = self._future
    if future is None:
      return None
    assert cycler is not None
    expected_history_start = (
      int(reusable_prefix_state.history_count)
      if reusable_prefix_state is not None and reusable_prefix_state.history_count > 0
      else None
    )
    current_cursor = int(getattr(cycler, "_cursor"))
    if not future.done():
      return None
    prefetched = future.result()
    self._future = None
    if prefetched.raw_cursor != current_cursor or prefetched.loaded_history_start_count != expected_history_start:
      return None
    setattr(cycler, "_cursor", int(prefetched.next_cursor))
    setattr(cycler, "_last_sample_indices", prefetched.sample_indices)
    return prefetched.batch

  def close(self) -> None:
    self._discard_pending()
    if self._executor is not None:
      self._executor.shutdown(wait=False, cancel_futures=True)
      self._executor = None

  def _discard_pending(self) -> None:
    if self._future is not None and not self._future.done():
      self._future.cancel()
    self._future = None


def _can_prefetch_session_batch(cycler: BatchCycler | None) -> bool:
  if cycler is None:
    return False
  if not bool(getattr(cycler, "sequential", False)):
    return False
  return all(hasattr(cycler, name) for name in ("samples", "_cursor", "micro_batch_size", "max_context_tokens"))


def _build_prefetched_session_training_batch(
  cycler: BatchCycler,
  raw_cursor: int,
  next_cursor: int,
  sample_indices: tuple[int, ...],
  loaded_history_start_count: int | None,
) -> _PrefetchedSessionBatch:
  from guipilot.data.session_training import build_session_training_batch

  samples = tuple(getattr(cycler, "samples"))
  selected_samples = [samples[index] for index in sample_indices]
  loaded_history_starts = (
    None
    if loaded_history_start_count is None
    else tuple(int(loaded_history_start_count) for _index in sample_indices)
  )
  batch = build_session_training_batch(
    selected_samples,
    max_context_tokens=int(getattr(cycler, "max_context_tokens")),
    ignore_index=int(getattr(cycler, "ignore_index", IGNORE_INDEX)),
    pad_token_id=int(getattr(cycler, "pad_token_id", SequencePackingConfig().pad_token_id)),
    loaded_history_start_counts=loaded_history_starts,
  )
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
  if cycler is None:
    return None
  if reusable_prefix_state is None or reusable_prefix_state.history_count <= 0:
    return cycler.batch_for_step(step)
  try:
    return cycler.batch_for_step(
      step,
      loaded_history_start_count=int(reusable_prefix_state.history_count),
    )
  except TypeError:
    return cycler.batch_for_step(step)


def _peek_cycler_batch(cycler: BatchCycler, step: int) -> GuiTextPairBatch:
  saved_cursor = getattr(cycler, "_cursor", None)
  saved_last_sample_indices = getattr(cycler, "_last_sample_indices", None)
  try:
    if saved_cursor is not None and bool(getattr(cycler, "sequential", False)):
      micro_batch_size = int(getattr(cycler, "micro_batch_size", 1))
      setattr(cycler, "_cursor", max(0, int(step)) * max(1, micro_batch_size))
    return cycler.batch_for_step(step)
  finally:
    if saved_cursor is not None:
      setattr(cycler, "_cursor", saved_cursor)
    if saved_last_sample_indices is not None:
      setattr(cycler, "_last_sample_indices", saved_last_sample_indices)


def _peek_cycler_batch_at_sample_index(cycler: BatchCycler, sample_index: int) -> GuiTextPairBatch:
  saved_cursor = getattr(cycler, "_cursor", None)
  saved_last_sample_indices = getattr(cycler, "_last_sample_indices", None)
  micro_batch_size = max(1, int(getattr(cycler, "micro_batch_size", 1)))
  try:
    if saved_cursor is not None and bool(getattr(cycler, "sequential", False)):
      setattr(cycler, "_cursor", max(0, int(sample_index)))
      return cycler.batch_for_step(0)
    return cycler.batch_for_step(max(0, int(sample_index)) // micro_batch_size)
  finally:
    if saved_cursor is not None:
      setattr(cycler, "_cursor", saved_cursor)
    if saved_last_sample_indices is not None:
      setattr(cycler, "_last_sample_indices", saved_last_sample_indices)


def _build_resident_visual_modules(
  model: GuiVLAModel,
  *,
  train_openpilot_visual: bool = True,
  train_qwen_native_visual: bool = False,
) -> torch.nn.ModuleDict:
  modules: dict[str, torch.nn.Module] = {}
  if train_openpilot_visual:
    modules["memory_encoder"] = model.memory_encoder
    modules["memory_bridge"] = model.memory_bridge
  if train_qwen_native_visual:
    qwen_model = getattr(model.qwen, "model", None)
    qwen_visual = getattr(qwen_model, "visual", None)
    if qwen_visual is None:
      raise RuntimeError("Qwen native visual training requires model.qwen.model.visual")
    modules["qwen_visual"] = qwen_visual
  if not modules:
    raise ValueError("At least one resident visual module must be selected")
  return torch.nn.ModuleDict(modules)


def _prepare_resident_visual_training(
  model: GuiVLAModel,
  *,
  device: torch.device,
  dtype: torch.dtype,
  learning_rate: float,
  train_openpilot_visual: bool = True,
  train_qwen_native_visual: bool = False,
) -> tuple[torch.nn.ModuleDict, CpuResidentVisualOptimizer]:
  if train_openpilot_visual and (
    _module_has_meta_parameters(model.memory_encoder) or _module_has_meta_parameters(model.memory_bridge)
  ):
    raise RuntimeError("GUI visual modules must be materialized before resident visual training")
  qwen_visual = getattr(getattr(model.qwen, "model", None), "visual", None)
  if train_qwen_native_visual and (qwen_visual is None or _module_has_meta_parameters(qwen_visual)):
    raise RuntimeError("Qwen native visual module must be materialized before resident visual training")
  visual_modules = _build_resident_visual_modules(
    model,
    train_openpilot_visual=train_openpilot_visual,
    train_qwen_native_visual=train_qwen_native_visual,
  )
  visual_modules.to(device=device, dtype=dtype)
  for parameter in visual_modules.parameters():
    parameter.requires_grad = True
  optimizer = CpuResidentVisualOptimizer(
    visual_modules,
    learning_rate=learning_rate,
    master_dtype=dtype,
  )
  optimizer.zero_grad(set_to_none=True)
  return visual_modules, optimizer


def _prepare_frozen_resident_visual_modules(
  model: GuiVLAModel,
  *,
  device: torch.device,
  dtype: torch.dtype,
  include_openpilot_visual: bool,
  include_qwen_native_visual: bool,
  resident_training_state: dict[str, Any] | None,
) -> torch.nn.ModuleDict:
  visual_modules = _build_resident_visual_modules(
    model,
    train_openpilot_visual=include_openpilot_visual,
    train_qwen_native_visual=include_qwen_native_visual,
  )
  visual_modules.to(device=device, dtype=dtype)
  for parameter in visual_modules.parameters():
    parameter.requires_grad = False
  if resident_training_state is not None:
    _load_resident_module_state(visual_modules, resident_training_state)
  return visual_modules


class _RoutedExpertQATMaterializeHook:
  def __init__(self, config: W4A16QATConfig = W4A16QATConfig()) -> None:
    self.config = config
    self.quantized_tensors = 0
    self.quantized_params = 0
    self.calls = 0

  def __call__(self, model: torch.nn.Module, window: LayerWindow, names: tuple[str, ...]) -> None:
    del window
    summary = fake_quantize_routed_expert_parameters_inplace_(model, names, self.config)
    self.calls += 1
    self.quantized_tensors += summary.quantized_tensors
    self.quantized_params += summary.quantized_params


def _build_routed_expert_qat_post_materialize_hook(
  config: W4A16QATConfig = W4A16QATConfig(),
) -> _RoutedExpertQATMaterializeHook:
  return _RoutedExpertQATMaterializeHook(config)


def _resident_parameter_count(module: torch.nn.Module | None) -> int:
  if module is None:
    return 0
  return sum(parameter.numel() for parameter in module.parameters())


def _load_resident_module_state(
  module: torch.nn.Module,
  state: dict[str, Any],
) -> None:
  module_state = state.get("module_state")
  if module_state is None:
    return
  if not isinstance(module_state, dict):
    raise ValueError("resident_training_state must contain a module_state dictionary")
  module.load_state_dict(module_state)


def _load_resident_training_state(
  module: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  state: dict[str, Any],
) -> None:
  module_state = state.get("module_state")
  optimizer_state = state.get("optimizer_state")
  if module_state is None and optimizer_state is None:
    return
  _load_resident_module_state(module, state)
  if optimizer_state is not None:
    if not isinstance(optimizer_state, dict):
      raise ValueError("resident_training_state optimizer_state must be a dictionary when provided")
    optimizer.load_state_dict(optimizer_state)


def _store_resident_training_state(
  module: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  state: dict[str, Any],
) -> None:
  state["module_state"] = _nested_to_cpu(module.state_dict())
  state["optimizer_state"] = _nested_to_cpu(optimizer.state_dict())
  state["parameter_names"] = tuple(name for name, _ in module.named_parameters())
  state["parameter_count"] = _resident_parameter_count(module)


def _nested_to_cpu(value: object) -> object:
  if isinstance(value, torch.Tensor):
    return value.detach().to(device="cpu").clone()
  if isinstance(value, dict):
    return {key: _nested_to_cpu(item) for key, item in value.items()}
  if isinstance(value, list):
    return [_nested_to_cpu(item) for item in value]
  if isinstance(value, tuple):
    return tuple(_nested_to_cpu(item) for item in value)
  return value


def _optimizer_state_tensor_count(optimizer: Any | None) -> int:
  if optimizer is None:
    return 0
  state_tensor_count = getattr(optimizer, "state_tensor_count", None)
  if state_tensor_count is not None:
    return int(state_tensor_count)
  return _nested_tensor_count(optimizer.state_dict()["state"])


def _optimizer_state_numel(optimizer: Any | None) -> int:
  if optimizer is None:
    return 0
  state_numel = getattr(optimizer, "state_numel", None)
  if state_numel is not None:
    return int(state_numel)
  return _nested_numel(optimizer.state_dict()["state"])


def _nested_tensor_count(value: object) -> int:
  if isinstance(value, torch.Tensor):
    return 1
  if isinstance(value, dict):
    return sum(_nested_tensor_count(item) for item in value.values())
  if isinstance(value, (list, tuple)):
    return sum(_nested_tensor_count(item) for item in value)
  return 0


def _nested_numel(value: object) -> int:
  if isinstance(value, torch.Tensor):
    return value.numel()
  if isinstance(value, dict):
    return sum(_nested_numel(item) for item in value.values())
  if isinstance(value, (list, tuple)):
    return sum(_nested_numel(item) for item in value)
  return 0


def _build_qwen_text_pair_smoke_batch(
  *,
  seq_len: int,
  batch_size: int,
  input_offset: int,
) -> GuiTextPairBatch:
  if seq_len <= 1:
    raise ValueError("seq_len must be greater than 1")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")

  context_len = max(1, seq_len // 2)
  target_len = seq_len - context_len
  samples = [
    GuiTextPairSample.from_sequences(
      context_ids=range(input_offset + sample_index, input_offset + sample_index + context_len),
      target_ids=range(
        input_offset + sample_index + context_len,
        input_offset + sample_index + context_len + target_len,
      ),
    )
    for sample_index in range(batch_size)
  ]
  return build_text_pair_batch(
    samples,
    SequencePackingConfig(
      max_context_tokens=seq_len,
      max_target_loss_tokens=target_len,
      micro_batch_size=batch_size,
    ),
  )


def _masked_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = -100) -> torch.Tensor:
  if logits.ndim != 3:
    raise ValueError("logits must have shape [batch, seq, vocab]")
  if labels.ndim != 2:
    raise ValueError("labels must have shape [batch, seq]")
  if logits.shape[:2] != labels.shape:
    raise ValueError("logits and labels must share batch and sequence dimensions")
  if logits.shape[1] <= 1:
    raise ValueError("sequence length must be greater than 1")

  shifted_logits = logits[:, :-1, :].contiguous()
  shifted_labels = labels[:, 1:].contiguous()
  if not torch.any(shifted_labels != ignore_index):
    raise ValueError("labels contain no supervised token after causal shift")
  return F.cross_entropy(
    shifted_logits.view(-1, shifted_logits.shape[-1]),
    shifted_labels.view(-1),
    ignore_index=ignore_index,
  )


def _masked_causal_lm_loss_from_hidden(
  hidden_states: torch.Tensor,
  lm_head: torch.nn.Module,
  labels: torch.Tensor,
  *,
  ignore_index: int = -100,
  require_fused: bool = False,
) -> torch.Tensor:
  if hidden_states.ndim != 3:
    raise ValueError("hidden_states must have shape [batch, seq, hidden]")
  if labels.ndim != 2:
    raise ValueError("labels must have shape [batch, seq]")
  if hidden_states.shape[:2] != labels.shape:
    raise ValueError("hidden_states and labels must share batch and sequence dimensions")
  if hidden_states.shape[1] <= 1:
    raise ValueError("sequence length must be greater than 1")

  shifted_hidden = hidden_states[:, :-1, :]
  shifted_labels = labels[:, 1:]
  supervised_mask = shifted_labels != ignore_index
  if not torch.any(supervised_mask):
    raise ValueError("labels contain no supervised token after causal shift")
  supervised_hidden = shifted_hidden[supervised_mask].contiguous()
  supervised_labels = shifted_labels[supervised_mask].contiguous()
  if not bool(torch.isfinite(supervised_hidden.detach()).all().item()):
    raise RuntimeError("Non-finite supervised hidden states before Qwen fused loss")
  weight = getattr(lm_head, "weight", None)
  if weight is None:
    raise RuntimeError("lm_head must expose a weight parameter for fused cross entropy")
  vocab_size = int(weight.shape[0])
  min_label = int(supervised_labels.detach().amin().cpu())
  max_label = int(supervised_labels.detach().amax().cpu())
  if min_label < 0 or max_label >= vocab_size:
    raise RuntimeError(f"Supervised label outside lm_head vocab: min={min_label} max={max_label} vocab={vocab_size}")
  bias = getattr(lm_head, "bias", None)
  if bias is not None:
    raise RuntimeError("Fused linear cross entropy path requires a bias-free lm_head")
  if supervised_hidden.device.type == "cuda":
    return _liger_fused_linear_cross_entropy(
      weight,
      supervised_hidden,
      supervised_labels,
      ignore_index=ignore_index,
    )
  if require_fused:
    raise RuntimeError("Fused linear cross entropy requires CUDA tensors")
  logits = lm_head(supervised_hidden)
  return F.cross_entropy(logits, supervised_labels, ignore_index=ignore_index)


def _liger_fused_linear_cross_entropy(
  weight: torch.Tensor,
  hidden_states: torch.Tensor,
  labels: torch.Tensor,
  *,
  ignore_index: int,
) -> torch.Tensor:
  try:
    import torch.distributed.tensor  # noqa: F401
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
  except ImportError as exc:
    raise RuntimeError("liger_kernel fused linear cross entropy is required for CUDA training") from exc
  loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index, reduction="mean", accum_dtype=torch.float32)
  return loss_fn(weight, hidden_states, labels)


def _qwen_window_training_checkpoint_path(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  global_step: int,
) -> Path:
  return Path(checkpoint_dir) / f"qwen-window-{train_window_index:02d}-step-{global_step:08d}.pt"


class _NullContext:
  def __enter__(self):
    return None

  def __exit__(self, exc_type, exc, tb) -> None:
    return None


def _resolve_device(device: torch.device | str) -> torch.device:
  resolved = torch.device(device)
  if resolved.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
  if resolved.type == "cuda":
    ensure_triton_allocator_for_cuda(resolved)
  return resolved


def _cuda_peak_allocated_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  return int(torch.cuda.max_memory_allocated(device))


def _cuda_allocated_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  return int(torch.cuda.memory_allocated(device))


def _cuda_peak_reserved_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  return int(torch.cuda.max_memory_reserved(device))


def _cuda_reserved_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  return int(torch.cuda.memory_reserved(device))


def _cuda_global_free_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  _used_bytes, free_bytes, _total_bytes = _cuda_global_memory_snapshot(device)
  return free_bytes


def _cuda_global_used_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  used_bytes, _free_bytes, _total_bytes = _cuda_global_memory_snapshot(device)
  return used_bytes


def _cuda_process_used_bytes(device: torch.device) -> int:
  if device.type != "cuda":
    return 0
  try:
    return _cuda_process_used_bytes_from_nvml(device)
  except RuntimeError as exc:
    if os.name == "nt" and "usedGpuMemory" in str(exc):
      return _windows_gpu_process_dedicated_used_bytes(os.getpid())
    raise


def _cuda_process_used_bytes_from_nvml(device: torch.device) -> int:
  pynvml = _ensure_pynvml()
  handle = _nvml_handle_for_torch_device(pynvml, device)
  current_pid = os.getpid()
  matched = False
  used_values: list[int] = []
  for info in _nvml_running_processes(pynvml, handle):
    if int(getattr(info, "pid", -1)) != current_pid:
      continue
    matched = True
    used = getattr(info, "usedGpuMemory", None)
    unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
    if used is None or (unavailable is not None and used == unavailable) or int(used) < 0:
      raise RuntimeError("NVML did not expose usedGpuMemory for the current training process")
    used_values.append(int(used))
  if not matched:
    return 0
  return max(used_values)


def _windows_gpu_process_dedicated_used_bytes(pid: int) -> int:
  global _WINDOWS_GPU_PROCESS_COUNTER
  with _WINDOWS_GPU_PROCESS_COUNTER_LOCK:
    if _WINDOWS_GPU_PROCESS_COUNTER is None:
      _WINDOWS_GPU_PROCESS_COUNTER = _WindowsGpuProcessMemoryCounter()
    return _WINDOWS_GPU_PROCESS_COUNTER.dedicated_used_bytes(pid)


class _PdhCounterValueUnion(ctypes.Union):
  _fields_ = [
    ("longValue", ctypes.c_long),
    ("doubleValue", ctypes.c_double),
    ("largeValue", ctypes.c_longlong),
    ("AnsiStringValue", ctypes.c_char_p),
    ("WideStringValue", ctypes.c_wchar_p),
  ]


class _PdhFmtCounterValue(ctypes.Structure):
  _fields_ = [
    ("CStatus", ctypes.c_ulong),
    ("Value", _PdhCounterValueUnion),
  ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
  _fields_ = [
    ("szName", ctypes.c_wchar_p),
    ("FmtValue", _PdhFmtCounterValue),
  ]


class _WindowsGpuProcessMemoryCounter:
  _ERROR_SUCCESS = 0x00000000
  _PDH_MORE_DATA = 0x800007D2
  _PDH_FMT_LARGE = 0x00000400

  def __init__(self) -> None:
    if os.name != "nt":
      raise RuntimeError("Windows GPU process memory counter is only available on Windows")
    self._pdh = ctypes.WinDLL("pdh.dll")
    self._query = ctypes.c_void_p()
    self._counter = ctypes.c_void_p()
    self._pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    self._pdh.PdhOpenQueryW.restype = ctypes.c_ulong
    self._pdh.PdhAddEnglishCounterW.argtypes = [
      ctypes.c_void_p,
      ctypes.c_wchar_p,
      ctypes.c_size_t,
      ctypes.POINTER(ctypes.c_void_p),
    ]
    self._pdh.PdhAddEnglishCounterW.restype = ctypes.c_ulong
    self._pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
    self._pdh.PdhCollectQueryData.restype = ctypes.c_ulong
    self._pdh.PdhGetFormattedCounterArrayW.argtypes = [
      ctypes.c_void_p,
      ctypes.c_ulong,
      ctypes.POINTER(ctypes.c_ulong),
      ctypes.POINTER(ctypes.c_ulong),
      ctypes.c_void_p,
    ]
    self._pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_ulong
    self._pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
    self._pdh.PdhCloseQuery.restype = ctypes.c_ulong
    self._check(self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)), "PdhOpenQueryW")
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
      self.close()
      raise

  def dedicated_used_bytes(self, pid: int) -> int:
    status = self._pdh.PdhCollectQueryData(self._query)
    if status != self._ERROR_SUCCESS:
      self._check(status, "PdhCollectQueryData")
    buffer_size = ctypes.c_ulong(0)
    item_count = ctypes.c_ulong(0)
    status = self._pdh.PdhGetFormattedCounterArrayW(
      self._counter,
      self._PDH_FMT_LARGE,
      ctypes.byref(buffer_size),
      ctypes.byref(item_count),
      None,
    )
    if status != self._PDH_MORE_DATA:
      self._check(status, "PdhGetFormattedCounterArrayW(size)")
    raw_buffer = ctypes.create_string_buffer(buffer_size.value)
    items = ctypes.cast(raw_buffer, ctypes.POINTER(_PdhFmtCounterValueItemW))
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
    prefix = f"pid_{int(pid)}_"
    total = 0
    matched = False
    for index in range(int(item_count.value)):
      item = items[index]
      name = item.szName or ""
      if not name.startswith(prefix):
        continue
      matched = True
      if item.FmtValue.CStatus != self._ERROR_SUCCESS:
        continue
      total += max(0, int(item.FmtValue.Value.largeValue))
    if not matched:
      return 0
    return total

  def close(self) -> None:
    if self._query:
      self._pdh.PdhCloseQuery(self._query)
      self._query = ctypes.c_void_p()

  def _check(self, status: int, api: str) -> None:
    if int(status) != self._ERROR_SUCCESS:
      raise RuntimeError(f"{api} failed with PDH status 0x{int(status) & 0xFFFFFFFF:08X}")


def _ensure_pynvml() -> Any:
  global _NVML_MODULE
  if _NVML_MODULE is not None:
    return _NVML_MODULE
  with _NVML_LOCK:
    if _NVML_MODULE is not None:
      return _NVML_MODULE
    try:
      import pynvml  # type: ignore[import-not-found]
    except ImportError as exc:
      raise RuntimeError(
        "Current-process GPU memory metrics require nvidia-ml-py; install requirements-win.txt before training"
      ) from exc
    pynvml.nvmlInit()
    _NVML_MODULE = pynvml
    return pynvml


def _nvml_handle_for_torch_device(pynvml: Any, device: torch.device) -> Any:
  index = int(device.index if device.index is not None else torch.cuda.current_device())
  return pynvml.nvmlDeviceGetHandleByIndex(index)


def _nvml_running_processes(pynvml: Any, handle: Any) -> tuple[Any, ...]:
  processes: list[Any] = []
  supported = False
  for function_name in (
    "nvmlDeviceGetComputeRunningProcesses_v3",
    "nvmlDeviceGetComputeRunningProcesses_v2",
    "nvmlDeviceGetComputeRunningProcesses",
    "nvmlDeviceGetGraphicsRunningProcesses_v3",
    "nvmlDeviceGetGraphicsRunningProcesses_v2",
    "nvmlDeviceGetGraphicsRunningProcesses",
  ):
    function = getattr(pynvml, function_name, None)
    if function is None:
      continue
    try:
      processes.extend(tuple(function(handle)))
      supported = True
    except pynvml.NVMLError_NotSupported:
      continue
    except pynvml.NVMLError_NoPermission:
      continue
  if not supported:
    raise RuntimeError("NVML does not expose running-process GPU memory on this device")
  return tuple(processes)


def _cuda_global_memory_snapshot(device: torch.device) -> tuple[int, int, int]:
  if device.type != "cuda":
    return 0, 0, 0
  free_bytes, total_bytes = torch.cuda.mem_get_info(device)
  free = int(free_bytes)
  total = int(total_bytes)
  return total - free, free, total
