from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open

from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING, QwenWeightNameMapping
from guipilot.quant import is_routed_expert_qat_parameter
from guipilot.training.layers import parameter_layer_index
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec


DTYPE_BYTES: dict[str, int] = {
  "BOOL": 1,
  "U8": 1,
  "I8": 1,
  "I16": 2,
  "U16": 2,
  "I32": 4,
  "U32": 4,
  "I64": 8,
  "U64": 8,
  "F16": 2,
  "BF16": 2,
  "F32": 4,
  "F64": 8,
}

TORCH_DTYPE_BY_SAFE_DTYPE: dict[str, torch.dtype] = {
  "BOOL": torch.bool,
  "U8": torch.uint8,
  "I8": torch.int8,
  "I16": torch.int16,
  "I32": torch.int32,
  "I64": torch.int64,
  "F16": torch.float16,
  "BF16": torch.bfloat16,
  "F32": torch.float32,
  "F64": torch.float64,
}


@dataclass(frozen=True, slots=True)
class SafetensorsTensorEntry:
  name: str
  shard_file: str
  shape: tuple[int, ...]
  dtype: str
  numel: int
  layer_index: int | None
  is_qat_target: bool

  @property
  def is_backbone(self) -> bool:
    return self.layer_index is not None

  @property
  def byte_size(self) -> int:
    return self.numel * DTYPE_BYTES.get(self.dtype, 0)

  def model_parameter_name(self, *, prefix: str = "qwen.") -> str:
    return f"{prefix}{self.name}" if prefix else self.name

  def mapped_model_parameter_name(self, mapping: QwenWeightNameMapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING) -> str:
    return mapping.model_parameter_name(self.name)


@dataclass(frozen=True, slots=True)
class SafetensorsManifestSummary:
  tensor_count: int
  shard_count: int
  total_params: int
  total_bytes: int
  backbone_params: int
  qat_target_params: int
  qat_target_tensors: int


@dataclass(frozen=True, slots=True)
class LayerWindowLoadPlan:
  layer_indices: tuple[int, ...]
  tensor_count: int
  shard_files: tuple[str, ...]
  total_params: int
  total_bytes: int
  qat_target_tensors: int
  qat_target_params: int


class SafetensorsModelManifest:
  def __init__(self, model_path: Path, entries: dict[str, SafetensorsTensorEntry], metadata: dict):
    self.model_path = model_path
    self.entries = entries
    self.metadata = metadata

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(self.entries.keys())

  @property
  def shard_files(self) -> tuple[str, ...]:
    return tuple(sorted({entry.shard_file for entry in self.entries.values()}))

  def entry(self, name: str) -> SafetensorsTensorEntry:
    return self.entries[name]

  def entries_for_layers(self, layer_indices: Iterable[int]) -> tuple[SafetensorsTensorEntry, ...]:
    layers = set(layer_indices)
    return tuple(entry for entry in self.entries.values() if entry.layer_index in layers)

  def entries_for_names(self, names: Iterable[str]) -> tuple[SafetensorsTensorEntry, ...]:
    return tuple(self.entries[name] for name in names)

  def entries_by_shard(self, entries: Iterable[SafetensorsTensorEntry] | None = None) -> dict[str, list[SafetensorsTensorEntry]]:
    grouped: dict[str, list[SafetensorsTensorEntry]] = defaultdict(list)
    for entry in entries if entries is not None else self.entries.values():
      grouped[entry.shard_file].append(entry)
    return dict(grouped)

  def summary(self) -> SafetensorsManifestSummary:
    total_params = sum(entry.numel for entry in self.entries.values())
    total_bytes = sum(entry.byte_size for entry in self.entries.values())
    backbone_params = sum(entry.numel for entry in self.entries.values() if entry.is_backbone)
    qat_entries = [entry for entry in self.entries.values() if entry.is_qat_target]
    return SafetensorsManifestSummary(
      tensor_count=len(self.entries),
      shard_count=len(self.shard_files),
      total_params=total_params,
      total_bytes=total_bytes,
      backbone_params=backbone_params,
      qat_target_params=sum(entry.numel for entry in qat_entries),
      qat_target_tensors=len(qat_entries),
    )

  def load_plan_for_layers(self, layer_indices: Iterable[int]) -> LayerWindowLoadPlan:
    indices = tuple(layer_indices)
    entries = self.entries_for_layers(indices)
    qat_entries = [entry for entry in entries if entry.is_qat_target]
    return LayerWindowLoadPlan(
      layer_indices=indices,
      tensor_count=len(entries),
      shard_files=tuple(sorted({entry.shard_file for entry in entries})),
      total_params=sum(entry.numel for entry in entries),
      total_bytes=sum(entry.byte_size for entry in entries),
      qat_target_tensors=len(qat_entries),
      qat_target_params=sum(entry.numel for entry in qat_entries),
    )


def build_safetensors_manifest(model_path: str | Path, *, read_metadata: bool = True) -> SafetensorsModelManifest:
  model_path = Path(model_path)
  index_path = model_path / "model.safetensors.index.json"
  with index_path.open("r", encoding="utf-8") as f:
    raw_index = json.load(f)

  weight_map: dict[str, str] = raw_index["weight_map"]
  entries: dict[str, SafetensorsTensorEntry] = {}

  names_by_shard: dict[str, list[str]] = defaultdict(list)
  for name, shard in weight_map.items():
    names_by_shard[shard].append(name)

  if read_metadata:
    for shard, names in names_by_shard.items():
      with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
        for name in names:
          tensor_slice = f.get_slice(name)
          shape = tuple(int(dim) for dim in tensor_slice.get_shape())
          dtype = str(tensor_slice.get_dtype())
          entries[name] = _entry_from_parts(name=name, shard=shard, shape=shape, dtype=dtype)
  else:
    for name, shard in weight_map.items():
      entries[name] = _entry_from_parts(name=name, shard=shard, shape=(), dtype="UNKNOWN")

  return SafetensorsModelManifest(model_path=model_path, entries=dict(sorted(entries.items())), metadata=raw_index.get("metadata", {}))


def load_cpu_master_store_from_safetensors(
  manifest: SafetensorsModelManifest,
  *,
  names: Iterable[str] | None = None,
  layer_indices: Iterable[int] | None = None,
  dtype: torch.dtype = torch.bfloat16,
  model_name_prefix: str = "qwen.",
  name_mapping: QwenWeightNameMapping | None = None,
  pin_backbone_layers: int = 0,
) -> CpuMasterParameterStore:
  if names is not None and layer_indices is not None:
    raise ValueError("Specify either names or layer_indices, not both")

  if names is not None:
    selected = manifest.entries_for_names(names)
  elif layer_indices is not None:
    selected = manifest.entries_for_layers(layer_indices)
  else:
    selected = tuple(manifest.entries.values())

  tensors: dict[str, torch.Tensor] = {}
  specs: dict[str, ParameterSpec] = {}
  mapping = name_mapping if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)

  for shard, entries in manifest.entries_by_shard(selected).items():
    with safe_open(str(manifest.model_path / shard), framework="pt", device="cpu") as f:
      for entry in entries:
        model_name = entry.mapped_model_parameter_name(mapping)
        tensor = f.get_tensor(entry.name).to(dtype=dtype).clone()
        pinned = False
        if entry.layer_index is not None and entry.layer_index < pin_backbone_layers:
          try:
            tensor = tensor.pin_memory()
            pinned = tensor.is_pinned()
          except RuntimeError:
            pinned = False
        tensors[model_name] = tensor
        specs[model_name] = ParameterSpec(
          name=model_name,
          shape=entry.shape,
          dtype=dtype,
          numel=entry.numel,
          layer_index=entry.layer_index,
          pinned=pinned,
        )

  return CpuMasterParameterStore(tensors, specs)


def _entry_from_parts(name: str, shard: str, shape: tuple[int, ...], dtype: str) -> SafetensorsTensorEntry:
  numel = 1
  for dim in shape:
    numel *= dim
  if not shape:
    numel = 0
  return SafetensorsTensorEntry(
    name=name,
    shard_file=shard,
    shape=shape,
    dtype=dtype,
    numel=numel,
    layer_index=parameter_layer_index(name),
    is_qat_target=is_routed_expert_qat_parameter(name),
  )
