from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.safetensors_manifest import (
  SafetensorsModelManifest,
  build_safetensors_manifest,
  load_cpu_master_store_from_safetensors,
)


@dataclass(frozen=True, slots=True)
class NonBackboneLoadStats:
  tensor_count: int
  source_params: int
  materialized_params: int
  padded_tensor_count: int
  skipped_tensor_count: int
  expected_materialized_bytes: int
  load_seconds: float
  materialize_seconds: float

  @property
  def expected_materialized_gb(self) -> float:
    return self.expected_materialized_bytes / 1_000_000_000


@dataclass(slots=True)
class NonBackboneResidentStore:
  store: CpuMasterParameterStore
  stats: NonBackboneLoadStats

  @property
  def names(self) -> tuple[str, ...]:
    return self.store.names


def load_qwen_non_backbone_resident(
  model: nn.Module,
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  include_visual: bool = True,
  model_name_prefix: str = "qwen.",
  name_mapping: QwenWeightNameMapping | None = None,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
) -> NonBackboneResidentStore:
  manifest = build_safetensors_manifest(model_path)
  return load_non_backbone_resident_from_manifest(
    model,
    manifest=manifest,
    device=device,
    dtype=dtype,
    include_visual=include_visual,
    model_name_prefix=model_name_prefix,
    name_mapping=name_mapping,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )


def load_non_backbone_resident_from_manifest(
  model: nn.Module,
  *,
  manifest: SafetensorsModelManifest,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  include_visual: bool = True,
  model_name_prefix: str = "qwen.",
  name_mapping: QwenWeightNameMapping | None = None,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
) -> NonBackboneResidentStore:
  model_parameter_names = set(dict(model.named_parameters()))
  mapping = name_mapping if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)
  selected: list[str] = []
  skipped_tensor_count = 0
  for entry in manifest.entries.values():
    if entry.layer_index is not None:
      continue
    if not include_visual and ".visual" in entry.name:
      continue
    if mapping.model_parameter_name(entry.name) not in model_parameter_names:
      skipped_tensor_count += 1
      continue
    selected.append(entry.name)
  resolved_device = _resolve_device(device)

  load_started = perf_counter()
  store = load_cpu_master_store_from_safetensors(
    manifest,
    names=selected,
    dtype=dtype,
    model_name_prefix=model_name_prefix,
    name_mapping=mapping,
  )
  load_seconds = perf_counter() - load_started

  expected_bytes, materialized_params, padded_count = _materialization_plan(model, store, dtype)
  _assert_materialization_budget(
    expected_bytes,
    device=resolved_device,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )

  materialize_started = perf_counter()
  store.load_to_model(
    model,
    store.names,
    device=resolved_device,
    dtype=dtype,
    allow_first_dim_padding=True,
  )
  if resolved_device.type == "cuda":
    torch.cuda.synchronize(resolved_device)
  materialize_seconds = perf_counter() - materialize_started

  stats = NonBackboneLoadStats(
    tensor_count=len(store.names),
    source_params=store.summary().total_params,
    materialized_params=materialized_params,
    padded_tensor_count=padded_count,
    skipped_tensor_count=skipped_tensor_count,
    expected_materialized_bytes=expected_bytes,
    load_seconds=load_seconds,
    materialize_seconds=materialize_seconds,
  )
  return NonBackboneResidentStore(store=store, stats=stats)


def _materialization_plan(model: nn.Module, store: CpuMasterParameterStore, dtype: torch.dtype) -> tuple[int, int, int]:
  params = dict(model.named_parameters())
  element_size = torch.empty((), dtype=dtype).element_size()
  total_params = 0
  padded_count = 0
  for name in store.names:
    if name not in params:
      raise KeyError(f"Model has no parameter named {name}")
    target_shape = tuple(params[name].shape)
    source_shape = tuple(store.tensor(name).shape)
    target_numel = params[name].numel()
    total_params += target_numel
    if source_shape != target_shape:
      if not _can_pad_first_dim(source_shape, target_shape):
        raise ValueError(f"Cannot load {name}: source={source_shape} target={target_shape}")
      padded_count += 1
  return total_params * element_size, total_params, padded_count


def _assert_materialization_budget(
  expected_bytes: int,
  *,
  device: torch.device,
  max_materialized_bytes: int | None,
  cuda_safety_margin_bytes: int,
) -> None:
  if max_materialized_bytes is not None and expected_bytes > max_materialized_bytes:
    raise RuntimeError(
      "Non-backbone parameters exceed configured materialized limit: "
      f"expected={expected_bytes} limit={max_materialized_bytes}"
    )
  if device.type != "cuda":
    return
  free_bytes, _ = torch.cuda.mem_get_info(device)
  required_bytes = expected_bytes + max(cuda_safety_margin_bytes, 0)
  if required_bytes > free_bytes:
    raise RuntimeError(
      "Non-backbone parameters do not fit current CUDA free memory: "
      f"expected={expected_bytes} safety_margin={cuda_safety_margin_bytes} free={free_bytes}"
    )


def _can_pad_first_dim(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
  return (
    len(source_shape) == len(target_shape)
    and len(source_shape) > 0
    and source_shape[0] <= target_shape[0]
    and source_shape[1:] == target_shape[1:]
  )


def _resolve_device(device: torch.device | str) -> torch.device:
  resolved = torch.device(device)
  if resolved.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
  return resolved
