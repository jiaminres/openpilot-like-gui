from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from guipilot.training.cpu_adamw import CpuAdamWStateStore
from guipilot.training.parameter_store import CpuMasterParameterStore


QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT = "guipilot.qwen_window_training"
QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION = 2


@dataclass(frozen=True, slots=True)
class QwenWindowTrainingCheckpointLoadResult:
  path: Path
  global_step: int
  losses: tuple[float, ...]
  train_window_index: int
  window_size: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QwenWindowTrainingCheckpointMetadata:
  checkpoint_path: Path
  metadata_path: Path
  global_step: int
  train_window_index: int
  window_size: int
  layer_indices: tuple[int, ...]
  layer_types: tuple[str, ...]
  losses: tuple[float, ...]


def save_qwen_window_training_checkpoint(
  path: str | Path,
  *,
  parameter_store: CpuMasterParameterStore,
  optimizer: CpuAdamWStateStore,
  resident_module_state: dict[str, object] | None = None,
  resident_optimizer_state: dict[str, object] | None = None,
  resident_parameter_names: tuple[str, ...] = (),
  resident_parameter_count: int = 0,
  model_path: str | Path,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
  layer_types: tuple[str, ...],
  global_step: int,
  losses: tuple[float, ...],
  dtype: str,
  batch_source: str,
) -> Path:
  if global_step < 0:
    raise ValueError("global_step cannot be negative")
  if window_size <= 0:
    raise ValueError("window_size must be positive")
  if len(layer_indices) != len(layer_types):
    raise ValueError("layer_indices and layer_types must have the same length")
  if (resident_module_state is None) != (resident_optimizer_state is None):
    raise ValueError("resident_module_state and resident_optimizer_state must be provided together")

  resolved = Path(path)
  metadata = {
    "model_path": str(model_path),
    "train_window_index": int(train_window_index),
    "window_size": int(window_size),
    "layer_indices": tuple(int(index) for index in layer_indices),
    "layer_types": tuple(str(layer_type) for layer_type in layer_types),
    "global_step": int(global_step),
    "losses": tuple(float(loss) for loss in losses),
    "dtype": dtype,
    "batch_source": batch_source,
    "parameter_names": tuple(parameter_store.names),
    "optimizer_names": tuple(optimizer.names),
    "parameter_count": sum(parameter_store.tensor(name).numel() for name in parameter_store.names),
    "optimizer_state_tensors": optimizer.state_tensor_count,
    "optimizer_state_numel": optimizer.state_numel,
    "resident_parameter_names": tuple(str(name) for name in resident_parameter_names),
    "resident_parameter_count": int(resident_parameter_count),
    "resident_optimizer_state_tensors": _state_tensor_count(resident_optimizer_state) if resident_optimizer_state is not None else 0,
    "resident_optimizer_state_numel": _state_numel(resident_optimizer_state) if resident_optimizer_state is not None else 0,
  }
  payload = {
    "format": QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT,
    "version": QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION,
    "metadata": metadata,
    "parameter_store": parameter_store.state_dict(),
    "optimizer": optimizer.state_dict(),
  }
  if resident_module_state is not None and resident_optimizer_state is not None:
    payload["resident_module_state"] = _state_to_cpu(resident_module_state)
    payload["resident_optimizer_state"] = _state_to_cpu(resident_optimizer_state)
  _atomic_torch_save(payload, resolved)
  _atomic_json_save(
    {
      "format": QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT,
      "version": QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION,
      "checkpoint_path": str(resolved),
      "metadata": _jsonable(metadata),
    },
    qwen_window_training_checkpoint_metadata_path(resolved),
  )
  return resolved


def qwen_window_training_checkpoint_metadata_path(path: str | Path) -> Path:
  resolved = Path(path)
  return resolved.with_suffix(resolved.suffix + ".metadata.json")


def load_qwen_window_training_checkpoint_metadata(path: str | Path) -> QwenWindowTrainingCheckpointMetadata:
  resolved = Path(path)
  metadata_path = resolved if resolved.name.endswith(".metadata.json") else qwen_window_training_checkpoint_metadata_path(resolved)
  payload = json.loads(metadata_path.read_text(encoding="utf-8"))
  if not isinstance(payload, dict):
    raise ValueError(f"{metadata_path}: checkpoint metadata sidecar must be a JSON object")
  if payload.get("format") != QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT:
    raise ValueError(f"{metadata_path}: unsupported checkpoint metadata format")
  if int(payload.get("version", -1)) not in (1, QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION):
    raise ValueError(f"{metadata_path}: unsupported checkpoint metadata version")
  metadata = payload.get("metadata")
  if not isinstance(metadata, dict):
    raise ValueError(f"{metadata_path}: missing checkpoint metadata")
  raw_checkpoint_path = str(payload.get("checkpoint_path", ""))
  checkpoint_path = _resolve_checkpoint_path_from_sidecar(metadata_path, raw_checkpoint_path)
  return QwenWindowTrainingCheckpointMetadata(
    checkpoint_path=checkpoint_path,
    metadata_path=metadata_path,
    global_step=int(metadata["global_step"]),
    train_window_index=int(metadata["train_window_index"]),
    window_size=int(metadata["window_size"]),
    layer_indices=tuple(int(index) for index in metadata["layer_indices"]),
    layer_types=tuple(str(layer_type) for layer_type in metadata["layer_types"]),
    losses=tuple(float(loss) for loss in metadata["losses"]),
  )


def find_latest_qwen_window_training_checkpoint(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
) -> QwenWindowTrainingCheckpointMetadata | None:
  candidates = list_qwen_window_training_checkpoints(
    checkpoint_dir,
    train_window_index=train_window_index,
    window_size=window_size,
    layer_indices=layer_indices,
  )
  if not candidates:
    return None
  return candidates[-1]


def list_qwen_window_training_checkpoints(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
) -> tuple[QwenWindowTrainingCheckpointMetadata, ...]:
  resolved = Path(checkpoint_dir)
  if not resolved.exists():
    return ()
  candidates: list[QwenWindowTrainingCheckpointMetadata] = []
  pattern = f"qwen-window-{train_window_index:02d}-step-*.pt.metadata.json"
  for metadata_path in resolved.glob(pattern):
    metadata = load_qwen_window_training_checkpoint_metadata(metadata_path)
    if not metadata.checkpoint_path.exists():
      raise FileNotFoundError(f"{metadata_path}: checkpoint file is missing: {metadata.checkpoint_path}")
    if metadata.train_window_index != train_window_index:
      continue
    if metadata.window_size != window_size:
      continue
    if metadata.layer_indices != layer_indices:
      continue
    candidates.append(metadata)
  return tuple(sorted(candidates, key=lambda item: (item.global_step, item.metadata_path.name)))


def prune_qwen_window_training_checkpoints(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
  keep_last: int,
) -> tuple[Path, ...]:
  if keep_last < 0:
    raise ValueError("keep_last cannot be negative")
  if keep_last == 0:
    return ()
  checkpoints = list_qwen_window_training_checkpoints(
    checkpoint_dir,
    train_window_index=train_window_index,
    window_size=window_size,
    layer_indices=layer_indices,
  )
  stale = checkpoints[:-keep_last]
  removed: list[Path] = []
  resolved_dir = Path(checkpoint_dir).resolve()
  for metadata in stale:
    _unlink_checkpoint_artifact(metadata.checkpoint_path, resolved_dir)
    _unlink_checkpoint_artifact(metadata.metadata_path, resolved_dir)
    removed.append(metadata.checkpoint_path)
  return tuple(removed)


def load_qwen_window_training_checkpoint(
  path: str | Path,
  *,
  parameter_store: CpuMasterParameterStore,
  optimizer: CpuAdamWStateStore,
  resident_module: nn.Module | None = None,
  resident_optimizer: Optimizer | None = None,
  expected_train_window_index: int,
  expected_window_size: int,
  expected_layer_indices: tuple[int, ...],
) -> QwenWindowTrainingCheckpointLoadResult:
  resolved = Path(path)
  payload = _torch_load_cpu(resolved)
  _validate_checkpoint_header(payload, resolved)

  metadata = payload["metadata"]
  if not isinstance(metadata, dict):
    raise ValueError(f"{resolved}: checkpoint metadata must be a dictionary")

  train_window_index = int(metadata["train_window_index"])
  window_size = int(metadata["window_size"])
  layer_indices = tuple(int(index) for index in metadata["layer_indices"])
  if train_window_index != expected_train_window_index:
    raise ValueError(f"{resolved}: checkpoint train_window_index={train_window_index} does not match expected={expected_train_window_index}")
  if window_size != expected_window_size:
    raise ValueError(f"{resolved}: checkpoint window_size={window_size} does not match expected={expected_window_size}")
  if layer_indices != expected_layer_indices:
    raise ValueError(f"{resolved}: checkpoint layer_indices={layer_indices} do not match expected={expected_layer_indices}")
  if (resident_module is None) != (resident_optimizer is None):
    raise ValueError("resident_module and resident_optimizer must be provided together")

  parameter_names = tuple(str(name) for name in metadata["parameter_names"])
  optimizer_names = tuple(str(name) for name in metadata["optimizer_names"])
  if parameter_names != parameter_store.names:
    raise ValueError(f"{resolved}: checkpoint parameter names do not match the active window")
  if optimizer_names != optimizer.names:
    raise ValueError(f"{resolved}: checkpoint optimizer names do not match the active window")

  checkpoint_resident_names = tuple(str(name) for name in metadata.get("resident_parameter_names", ()))
  if checkpoint_resident_names and (resident_module is None or resident_optimizer is None):
    raise ValueError(f"{resolved}: checkpoint contains resident module parameters but none are active")
  if resident_module is not None and resident_optimizer is not None:
    if not checkpoint_resident_names:
      raise ValueError(f"{resolved}: checkpoint does not contain resident module parameters")
    active_resident_names = tuple(name for name, _ in resident_module.named_parameters())
    if checkpoint_resident_names != active_resident_names:
      raise ValueError(f"{resolved}: checkpoint resident parameter names do not match the active resident module")

  parameter_state = payload["parameter_store"]
  optimizer_state = payload["optimizer"]
  if not isinstance(parameter_state, dict) or not isinstance(optimizer_state, dict):
    raise ValueError(f"{resolved}: checkpoint tensor state is malformed")
  parameter_store.load_state_dict(parameter_state)
  optimizer.load_state_dict(optimizer_state)

  if resident_module is not None and resident_optimizer is not None:
    resident_module_state = payload.get("resident_module_state")
    resident_optimizer_state = payload.get("resident_optimizer_state")
    if not isinstance(resident_module_state, dict) or not isinstance(resident_optimizer_state, dict):
      raise ValueError(f"{resolved}: checkpoint resident tensor state is malformed")
    resident_module.load_state_dict(resident_module_state)
    resident_optimizer.load_state_dict(resident_optimizer_state)

  return QwenWindowTrainingCheckpointLoadResult(
    path=resolved,
    global_step=int(metadata["global_step"]),
    losses=tuple(float(loss) for loss in metadata["losses"]),
    train_window_index=train_window_index,
    window_size=window_size,
    layer_indices=layer_indices,
    layer_types=tuple(str(layer_type) for layer_type in metadata["layer_types"]),
  )


def _validate_checkpoint_header(payload: Any, path: Path) -> None:
  if not isinstance(payload, dict):
    raise ValueError(f"{path}: checkpoint payload must be a dictionary")
  if payload.get("format") != QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT:
    raise ValueError(f"{path}: unsupported checkpoint format")
  if int(payload.get("version", -1)) not in (1, QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION):
    raise ValueError(f"{path}: unsupported checkpoint version")
  for key in ("metadata", "parameter_store", "optimizer"):
    if key not in payload:
      raise ValueError(f"{path}: missing checkpoint field {key}")


def _atomic_torch_save(payload: dict[str, object], path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  torch.save(payload, tmp_path)
  tmp_path.replace(path)


def _atomic_json_save(payload: dict[str, object], path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  tmp_path.replace(path)


def _resolve_checkpoint_path_from_sidecar(metadata_path: Path, raw_checkpoint_path: str) -> Path:
  if not raw_checkpoint_path:
    return metadata_path.with_name(metadata_path.name.removesuffix(".metadata.json"))

  checkpoint_path = Path(raw_checkpoint_path)
  if checkpoint_path.is_absolute() or checkpoint_path.exists():
    return checkpoint_path

  sibling_path = metadata_path.with_name(checkpoint_path.name)
  if sibling_path.exists():
    return sibling_path
  return checkpoint_path


def _unlink_checkpoint_artifact(path: Path, resolved_checkpoint_dir: Path) -> None:
  resolved_path = path.resolve()
  try:
    resolved_path.relative_to(resolved_checkpoint_dir)
  except ValueError as exc:
    raise ValueError(f"refusing to delete checkpoint artifact outside checkpoint_dir: {path}") from exc
  resolved_path.unlink()


def _jsonable(value: Any) -> Any:
  if isinstance(value, dict):
    return {str(key): _jsonable(item) for key, item in value.items()}
  if isinstance(value, tuple):
    return [_jsonable(item) for item in value]
  if isinstance(value, list):
    return [_jsonable(item) for item in value]
  return value


def _torch_load_cpu(path: Path) -> dict[str, object]:
  try:
    return torch.load(path, map_location="cpu", weights_only=False)
  except TypeError:
    return torch.load(path, map_location="cpu")


def _state_to_cpu(value: object) -> object:
  if isinstance(value, torch.Tensor):
    return value.detach().to(device="cpu").clone()
  if isinstance(value, dict):
    return {key: _state_to_cpu(item) for key, item in value.items()}
  if isinstance(value, list):
    return [_state_to_cpu(item) for item in value]
  if isinstance(value, tuple):
    return tuple(_state_to_cpu(item) for item in value)
  return value


def _state_tensor_count(value: object) -> int:
  if isinstance(value, torch.Tensor):
    return 1
  if isinstance(value, dict):
    return sum(_state_tensor_count(item) for item in value.values())
  if isinstance(value, (list, tuple)):
    return sum(_state_tensor_count(item) for item in value)
  return 0


def _state_numel(value: object) -> int:
  if isinstance(value, torch.Tensor):
    return value.numel()
  if isinstance(value, dict):
    return sum(_state_numel(item) for item in value.values())
  if isinstance(value, (list, tuple)):
    return sum(_state_numel(item) for item in value)
  return 0
