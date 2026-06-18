from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from guipilot.training.layers import parameter_layer_index
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec


PRODUCTION_CHECKPOINT_FORMAT = "guipilot.production_training_artifact"
PRODUCTION_CHECKPOINT_VERSION = 1
FULL_EPOCH_CHECKPOINT = "full_epoch_checkpoint"
FULL_STEP_CHECKPOINT = "full_step_checkpoint"
FULL_PRODUCTION_MODEL = "full_production_model"
FULL_ARTIFACT_TYPES = {FULL_EPOCH_CHECKPOINT, FULL_STEP_CHECKPOINT, FULL_PRODUCTION_MODEL}


@dataclass(frozen=True, slots=True)
class ProductionCheckpointMetadata:
  artifact_dir: Path
  manifest_path: Path
  artifact_type: str
  completed_epochs: int
  global_step: int
  target_epochs: int
  weight_files: tuple[Path, ...]
  full_weight_coverage: bool
  verified: bool
  created_unix: float
  training_state: dict[str, Any]
  tokenizer: dict[str, Any]


def production_checkpoint_dir(
  output_dir: str | Path,
  *,
  completed_epochs: int,
  artifact_type: str = FULL_EPOCH_CHECKPOINT,
  global_step: int | None = None,
) -> Path:
  _validate_artifact_type(artifact_type)
  if completed_epochs < 0:
    raise ValueError("completed_epochs cannot be negative")
  if global_step is not None and global_step < 0:
    raise ValueError("global_step cannot be negative")
  if artifact_type == FULL_STEP_CHECKPOINT:
    if global_step is None:
      raise ValueError("full_step_checkpoint requires global_step")
    return Path(output_dir) / f"step-{global_step:09d}"
  suffix = "production" if artifact_type == FULL_PRODUCTION_MODEL else "epoch"
  return Path(output_dir) / f"{suffix}-{completed_epochs:06d}"


def save_parameter_store_safetensors(path: str | Path, store: CpuMasterParameterStore) -> Path:
  resolved = Path(path)
  if not store.names:
    raise ValueError("cannot save an empty parameter store")
  tensors = {name: store.tensor(name).detach().cpu().contiguous() for name in store.names}
  resolved.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
  save_file(tensors, tmp_path, metadata={"format": "pt"})
  tmp_path.replace(resolved)
  return resolved


def save_tensor_state_safetensors(path: str | Path, state: dict[str, Any]) -> Path:
  resolved = Path(path)
  tensors = _flatten_tensor_state(state)
  if not tensors:
    raise ValueError("cannot save an empty tensor state")
  resolved.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
  save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, tmp_path, metadata={"format": "pt"})
  tmp_path.replace(resolved)
  return resolved


def load_tensor_state_safetensors(path: str | Path, *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
  resolved = Path(path)
  tensors: dict[str, torch.Tensor] = {}
  with safe_open(str(resolved), framework="pt", device="cpu") as handle:
    for name in sorted(handle.keys()):
      tensor = handle.get_tensor(name)
      if dtype is not None:
        tensor = tensor.to(dtype=dtype)
      tensors[name] = tensor.detach().cpu().clone()
  if not tensors:
    raise ValueError(f"{resolved}: tensor state is empty")
  return tensors


def load_parameter_store_safetensors(path: str | Path, *, dtype: torch.dtype | None = None) -> CpuMasterParameterStore:
  resolved = Path(path)
  tensors: dict[str, torch.Tensor] = {}
  specs: dict[str, ParameterSpec] = {}
  with safe_open(str(resolved), framework="pt", device="cpu") as handle:
    for name in sorted(handle.keys()):
      tensor = handle.get_tensor(name)
      if dtype is not None:
        tensor = tensor.to(dtype=dtype)
      tensor = tensor.detach().cpu().clone()
      tensors[name] = tensor
      specs[name] = ParameterSpec(
        name=name,
        shape=tuple(tensor.shape),
        dtype=tensor.dtype,
        numel=tensor.numel(),
        layer_index=parameter_layer_index(name),
        pinned=False,
      )
  if not tensors:
    raise ValueError(f"{resolved}: parameter store is empty")
  return CpuMasterParameterStore(tensors, specs)


def _flatten_tensor_state(state: dict[str, Any], *, prefix: str = "") -> dict[str, torch.Tensor]:
  output: dict[str, torch.Tensor] = {}
  for key, value in state.items():
    name = f"{prefix}.{key}" if prefix else str(key)
    if isinstance(value, torch.Tensor):
      output[name] = value
    elif isinstance(value, dict):
      output.update(_flatten_tensor_state(value, prefix=name))
  return output


def save_production_checkpoint_manifest(
  artifact_dir: str | Path,
  *,
  artifact_type: str,
  completed_epochs: int,
  target_epochs: int,
  global_step: int = 0,
  weight_files: Iterable[str | Path],
  full_weight_coverage: bool,
  training_state: dict[str, Any],
  tokenizer: dict[str, Any],
  base_model_path: str | Path | None = None,
  final_vocab_size: int | None = None,
  embedding_rows: int | None = None,
  lm_head_rows: int | None = None,
) -> Path:
  _validate_artifact_type(artifact_type)
  if completed_epochs < 0:
    raise ValueError("completed_epochs cannot be negative")
  if global_step < 0:
    raise ValueError("global_step cannot be negative")
  if target_epochs <= 0:
    raise ValueError("target_epochs must be positive")
  resolved_dir = Path(artifact_dir)
  resolved_dir.mkdir(parents=True, exist_ok=True)
  relative_weight_files = tuple(_relative_artifact_path(resolved_dir, Path(path)) for path in weight_files)
  payload = {
    "format": PRODUCTION_CHECKPOINT_FORMAT,
    "version": PRODUCTION_CHECKPOINT_VERSION,
    "artifact_type": artifact_type,
    "created_unix": time.time(),
    "completed_epochs": int(completed_epochs),
    "global_step": int(global_step),
    "target_epochs": int(target_epochs),
    "weight_files": [str(path).replace("\\", "/") for path in relative_weight_files],
    "full_weight_coverage": bool(full_weight_coverage),
    "verified": False,
    "base_model_path": None if base_model_path is None else str(base_model_path),
    "final_vocab_size": final_vocab_size,
    "embedding_rows": embedding_rows,
    "lm_head_rows": lm_head_rows,
    "training_state": _jsonable(training_state),
    "tokenizer": _jsonable(tokenizer),
  }
  manifest_path = resolved_dir / "guipilot_production_manifest.json"
  _atomic_json_save(payload, manifest_path)
  verified = verify_production_checkpoint_manifest(manifest_path)
  _atomic_json_save({**payload, "verified": verified}, manifest_path)
  return manifest_path


def load_production_checkpoint_manifest(path: str | Path) -> ProductionCheckpointMetadata:
  resolved = Path(path)
  manifest_path = resolved / "guipilot_production_manifest.json" if resolved.is_dir() else resolved
  payload = _load_manifest_payload(manifest_path)
  artifact_dir = manifest_path.parent
  weight_files = tuple(artifact_dir / Path(str(item)) for item in payload["weight_files"])
  return ProductionCheckpointMetadata(
    artifact_dir=artifact_dir,
    manifest_path=manifest_path,
    artifact_type=str(payload["artifact_type"]),
    completed_epochs=int(payload["completed_epochs"]),
    global_step=int(payload.get("global_step", 0)),
    target_epochs=int(payload["target_epochs"]),
    weight_files=weight_files,
    full_weight_coverage=bool(payload.get("full_weight_coverage", False)),
    verified=bool(payload.get("verified", False)) and _manifest_files_exist(artifact_dir, payload["weight_files"]),
    created_unix=float(payload.get("created_unix", 0.0)),
    training_state=dict(payload.get("training_state", {})),
    tokenizer=dict(payload.get("tokenizer", {})),
  )


def verify_production_checkpoint_manifest(path: str | Path) -> bool:
  metadata = load_production_checkpoint_manifest(path)
  if metadata.artifact_type not in FULL_ARTIFACT_TYPES:
    return False
  if not metadata.full_weight_coverage:
    return False
  if not metadata.weight_files:
    return False
  return all(path.exists() and path.is_file() for path in metadata.weight_files)


def find_latest_verified_production_checkpoint(
  output_dir: str | Path,
  *,
  artifact_types: Iterable[str] = (FULL_EPOCH_CHECKPOINT, FULL_STEP_CHECKPOINT, FULL_PRODUCTION_MODEL),
) -> ProductionCheckpointMetadata | None:
  selected_types = tuple(str(item) for item in artifact_types)
  for artifact_type in selected_types:
    _validate_artifact_type(artifact_type)
  resolved = Path(output_dir)
  if not resolved.exists() or not resolved.is_dir():
    return None
  candidates: list[ProductionCheckpointMetadata] = []
  for manifest_path in resolved.glob("*/guipilot_production_manifest.json"):
    try:
      metadata = load_production_checkpoint_manifest(manifest_path)
    except ValueError:
      continue
    if metadata.artifact_type not in selected_types:
      continue
    if verify_production_checkpoint_manifest(manifest_path):
      candidates.append(metadata)
  if not candidates:
    return None
  return sorted(candidates, key=_production_checkpoint_progress_key)[-1]


def _production_checkpoint_progress_key(metadata: ProductionCheckpointMetadata) -> tuple[int, int, int, float, str]:
  return (
    int(metadata.completed_epochs),
    _metadata_current_epoch_step(metadata),
    int(metadata.global_step),
    float(metadata.created_unix),
    str(metadata.artifact_dir),
  )


def _metadata_current_epoch_step(metadata: ProductionCheckpointMetadata) -> int:
  raw_value = metadata.training_state.get("current_epoch_step", metadata.training_state.get("epoch_position_step", 0))
  try:
    value = int(raw_value)
  except (TypeError, ValueError):
    return 0
  return max(0, value)


def prune_previous_verified_epoch_checkpoints(output_dir: str | Path, *, keep: ProductionCheckpointMetadata) -> tuple[Path, ...]:
  resolved_output = Path(output_dir).resolve()
  keep_dir = keep.artifact_dir.resolve()
  removed: list[Path] = []
  for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
    metadata = load_production_checkpoint_manifest(manifest_path)
    artifact_dir = metadata.artifact_dir.resolve()
    if artifact_dir == keep_dir:
      continue
    if metadata.artifact_type != FULL_EPOCH_CHECKPOINT:
      continue
    if not verify_production_checkpoint_manifest(manifest_path):
      continue
    try:
      artifact_dir.relative_to(resolved_output)
    except ValueError as exc:
      raise ValueError(f"refusing to delete production artifact outside output_dir: {artifact_dir}") from exc
    shutil.rmtree(artifact_dir)
    removed.append(artifact_dir)
  return tuple(removed)


def prune_previous_verified_step_checkpoints(output_dir: str | Path, *, keep: ProductionCheckpointMetadata) -> tuple[Path, ...]:
  resolved_output = Path(output_dir).resolve()
  keep_dir = keep.artifact_dir.resolve()
  removed: list[Path] = []
  for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
    metadata = load_production_checkpoint_manifest(manifest_path)
    artifact_dir = metadata.artifact_dir.resolve()
    if artifact_dir == keep_dir:
      continue
    if metadata.artifact_type != FULL_STEP_CHECKPOINT:
      continue
    if not verify_production_checkpoint_manifest(manifest_path):
      continue
    try:
      artifact_dir.relative_to(resolved_output)
    except ValueError as exc:
      raise ValueError(f"refusing to delete production artifact outside output_dir: {artifact_dir}") from exc
    shutil.rmtree(artifact_dir)
    removed.append(artifact_dir)
  return tuple(removed)


def prune_verified_epoch_checkpoints(output_dir: str | Path) -> tuple[Path, ...]:
  resolved_output = Path(output_dir).resolve()
  removed: list[Path] = []
  for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
    metadata = load_production_checkpoint_manifest(manifest_path)
    artifact_dir = metadata.artifact_dir.resolve()
    if metadata.artifact_type != FULL_EPOCH_CHECKPOINT:
      continue
    if not verify_production_checkpoint_manifest(manifest_path):
      continue
    try:
      artifact_dir.relative_to(resolved_output)
    except ValueError as exc:
      raise ValueError(f"refusing to delete production artifact outside output_dir: {artifact_dir}") from exc
    shutil.rmtree(artifact_dir)
    removed.append(artifact_dir)
  return tuple(removed)


def _validate_artifact_type(value: str) -> None:
  if value not in FULL_ARTIFACT_TYPES:
    raise ValueError(f"unsupported production artifact_type: {value}")


def _load_manifest_payload(manifest_path: Path) -> dict[str, Any]:
  payload = json.loads(manifest_path.read_text(encoding="utf-8"))
  if not isinstance(payload, dict):
    raise ValueError(f"{manifest_path}: manifest must be a JSON object")
  if payload.get("format") != PRODUCTION_CHECKPOINT_FORMAT:
    raise ValueError(f"{manifest_path}: unsupported production manifest format")
  if int(payload.get("version", -1)) != PRODUCTION_CHECKPOINT_VERSION:
    raise ValueError(f"{manifest_path}: unsupported production manifest version")
  artifact_type = str(payload.get("artifact_type", ""))
  _validate_artifact_type(artifact_type)
  if int(payload.get("completed_epochs", -1)) < 0:
    raise ValueError(f"{manifest_path}: completed_epochs cannot be negative")
  if int(payload.get("global_step", 0)) < 0:
    raise ValueError(f"{manifest_path}: global_step cannot be negative")
  if int(payload.get("target_epochs", 0)) <= 0:
    raise ValueError(f"{manifest_path}: target_epochs must be positive")
  weight_files = payload.get("weight_files", ())
  if not isinstance(weight_files, list):
    raise ValueError(f"{manifest_path}: weight_files must be a list")
  return payload


def _manifest_files_exist(artifact_dir: Path, weight_files: Iterable[Any]) -> bool:
  for item in weight_files:
    path = artifact_dir / Path(str(item))
    if not path.exists() or not path.is_file():
      return False
  return True


def _relative_artifact_path(artifact_dir: Path, path: Path) -> Path:
  resolved_artifact_dir = artifact_dir.resolve()
  if path.is_absolute():
    candidates = (path.resolve(),)
  else:
    candidates = (
      path.resolve(),
      (artifact_dir / path).resolve(),
    )
  for candidate in candidates:
    try:
      return candidate.relative_to(resolved_artifact_dir)
    except ValueError:
      continue
  raise ValueError(f"weight file must live inside artifact_dir: {path}")


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  tmp_path.replace(path)


def _jsonable(value: Any) -> Any:
  if isinstance(value, dict):
    return {str(key): _jsonable(item) for key, item in value.items()}
  if isinstance(value, tuple):
    return [_jsonable(item) for item in value]
  if isinstance(value, list):
    return [_jsonable(item) for item in value]
  if isinstance(value, Path):
    return str(value)
  return value
