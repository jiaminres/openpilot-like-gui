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


# Qwen 窗口训练 checkpoint 的格式标识。
QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT = "guipilot.qwen_window_training"
# checkpoint schema 版本；v2 增加 resident module/optimizer 状态。
QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION = 2


@dataclass(frozen=True, slots=True)
class QwenWindowTrainingCheckpointLoadResult:
  # path 是实际加载的 checkpoint 文件。
  path: Path
  # global_step 是 checkpoint 保存时的全局训练 step。
  global_step: int
  # losses 是 checkpoint 保存前累计的 loss 序列。
  losses: tuple[float, ...]
  # train_window_index 是当前窗口编号。
  train_window_index: int
  # window_size 是该 checkpoint 所属训练窗口大小。
  window_size: int
  # layer_indices 是该窗口覆盖的层号。
  layer_indices: tuple[int, ...]
  # layer_types 是对应层的 full_attention/linear_attention 类型。
  layer_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QwenWindowTrainingCheckpointMetadata:
  # checkpoint_path 是二进制 torch checkpoint 路径。
  checkpoint_path: Path
  # metadata_path 是 sidecar JSON 路径。
  metadata_path: Path
  # global_step 是保存时全局训练 step。
  global_step: int
  # train_window_index 是窗口编号。
  train_window_index: int
  # window_size 是窗口大小。
  window_size: int
  # layer_indices 是窗口层号。
  layer_indices: tuple[int, ...]
  # layer_types 是窗口层类型。
  layer_types: tuple[str, ...]
  # losses 是累计 loss 序列。
  losses: tuple[float, ...]


def save_qwen_window_training_checkpoint(
  path: str | Path,
  *,
  parameter_store: CpuMasterParameterStore,
  optimizer: CpuAdamWStateStore | None,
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
  # global_step 必须非负。
  if global_step < 0:
    # 负 step 无法排序或 resume。
    raise ValueError("global_step cannot be negative")
  # window_size 必须为正。
  if window_size <= 0:
    # 空窗口无训练意义。
    raise ValueError("window_size must be positive")
  # layer_indices 和 layer_types 必须一一对应。
  if len(layer_indices) != len(layer_types):
    # 不对应会导致 resume 时无法校验层类型。
    raise ValueError("layer_indices and layer_types must have the same length")
  # resident_module_state 和 resident_optimizer_state 必须同时提供。
  if (resident_module_state is None) != (resident_optimizer_state is None):
    # 单独保存其中一个会让 resume 状态不完整。
    raise ValueError("resident_module_state and resident_optimizer_state must be provided together")

  # resolved 是 checkpoint 文件路径。
  resolved = Path(path)
  # metadata 是 sidecar 和 payload 内的训练进度/窗口描述。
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
    "optimizer_names": () if optimizer is None else tuple(optimizer.names),
    "parameter_count": sum(parameter_store.tensor(name).numel() for name in parameter_store.names),
    "optimizer_state_tensors": 0 if optimizer is None else optimizer.state_tensor_count,
    "optimizer_state_numel": 0 if optimizer is None else optimizer.state_numel,
    "resident_parameter_names": tuple(str(name) for name in resident_parameter_names),
    "resident_parameter_count": int(resident_parameter_count),
    "resident_optimizer_state_tensors": _state_tensor_count(resident_optimizer_state) if resident_optimizer_state is not None else 0,
    "resident_optimizer_state_numel": _state_numel(resident_optimizer_state) if resident_optimizer_state is not None else 0,
  }
  # payload 是 torch.save 的完整 checkpoint 对象。
  payload = {
    "format": QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT,
    "version": QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION,
    "metadata": metadata,
    "parameter_store": parameter_store.state_dict(),
    "optimizer": None if optimizer is None else optimizer.state_dict(),
  }
  # 有 resident 模块状态时，一并保存到 CPU。
  if resident_module_state is not None and resident_optimizer_state is not None:
    # resident_module_state 保存视觉/非主干常驻模块参数。
    payload["resident_module_state"] = _state_to_cpu(resident_module_state)
    # resident_optimizer_state 保存对应 optimizer 状态。
    payload["resident_optimizer_state"] = _state_to_cpu(resident_optimizer_state)
  # 原子保存 torch checkpoint。
  _atomic_torch_save(payload, resolved)
  # 原子保存 sidecar metadata，便于不加载大 checkpoint 时扫描 resume 进度。
  _atomic_json_save(
    {
      "format": QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT,
      "version": QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION,
      "checkpoint_path": str(resolved),
      "metadata": _jsonable(metadata),
    },
    qwen_window_training_checkpoint_metadata_path(resolved),
  )
  # 返回 checkpoint 路径。
  return resolved


def qwen_window_training_checkpoint_metadata_path(path: str | Path) -> Path:
  # resolved 是 checkpoint 路径。
  resolved = Path(path)
  # sidecar 文件名为 checkpoint 后追加 .metadata.json。
  return resolved.with_suffix(resolved.suffix + ".metadata.json")


def load_qwen_window_training_checkpoint_metadata(path: str | Path) -> QwenWindowTrainingCheckpointMetadata:
  # resolved 可以是 checkpoint 路径，也可以是 sidecar 路径。
  resolved = Path(path)
  # metadata_path 标准化为 .metadata.json。
  metadata_path = resolved if resolved.name.endswith(".metadata.json") else qwen_window_training_checkpoint_metadata_path(resolved)
  # payload 是 sidecar JSON。
  payload = json.loads(metadata_path.read_text(encoding="utf-8"))
  # sidecar 顶层必须是对象。
  if not isinstance(payload, dict):
    # 非对象无法解析 metadata。
    raise ValueError(f"{metadata_path}: checkpoint metadata sidecar must be a JSON object")
  # format 必须匹配。
  if payload.get("format") != QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT:
    # 防止误读其他 JSON。
    raise ValueError(f"{metadata_path}: unsupported checkpoint metadata format")
  # 兼容 v1 和当前版本。
  if int(payload.get("version", -1)) not in (1, QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION):
    # 其他版本不支持。
    raise ValueError(f"{metadata_path}: unsupported checkpoint metadata version")
  # metadata 字段必须是 dict。
  metadata = payload.get("metadata")
  # 检查 metadata 类型。
  if not isinstance(metadata, dict):
    # 缺失 metadata 无法判断窗口匹配。
    raise ValueError(f"{metadata_path}: missing checkpoint metadata")
  # raw_checkpoint_path 是 sidecar 内记录的 checkpoint 路径。
  raw_checkpoint_path = str(payload.get("checkpoint_path", ""))
  # checkpoint_path 标准化为实际 checkpoint 文件。
  checkpoint_path = _resolve_checkpoint_path_from_sidecar(metadata_path, raw_checkpoint_path)
  # 返回强类型 metadata。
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
  # candidates 是匹配窗口的 checkpoint metadata，已按 step 排序。
  candidates = list_qwen_window_training_checkpoints(
    checkpoint_dir,
    train_window_index=train_window_index,
    window_size=window_size,
    layer_indices=layer_indices,
  )
  # 没有候选则返回 None。
  if not candidates:
    # 调用方将从头训练该窗口。
    return None
  # 返回最新候选。
  return candidates[-1]


def list_qwen_window_training_checkpoints(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
) -> tuple[QwenWindowTrainingCheckpointMetadata, ...]:
  # resolved 是 checkpoint 目录。
  resolved = Path(checkpoint_dir)
  # 目录不存在时没有候选。
  if not resolved.exists():
    # 返回空 tuple。
    return ()
  # candidates 收集匹配窗口的 sidecar metadata。
  candidates: list[QwenWindowTrainingCheckpointMetadata] = []
  # pattern 只扫描对应 train_window_index 的 sidecar。
  pattern = f"qwen-window-{train_window_index:02d}-step-*.pt.metadata.json"
  # 遍历匹配 sidecar。
  for metadata_path in resolved.glob(pattern):
    # 读取 sidecar。
    metadata = load_qwen_window_training_checkpoint_metadata(metadata_path)
    # sidecar 指向的 checkpoint 文件必须存在。
    if not metadata.checkpoint_path.exists():
      # orphan sidecar 说明 checkpoint 不完整，直接报错。
      raise FileNotFoundError(f"{metadata_path}: checkpoint file is missing: {metadata.checkpoint_path}")
    # train_window_index 必须匹配。
    if metadata.train_window_index != train_window_index:
      # 防御 sidecar 文件名与内容不一致。
      continue
    # window_size 必须匹配。
    if metadata.window_size != window_size:
      # 不同窗口大小不能 resume。
      continue
    # layer_indices 必须匹配。
    if metadata.layer_indices != layer_indices:
      # 不同层集合不能 resume。
      continue
    # 加入候选。
    candidates.append(metadata)
  # 按 global_step 和文件名排序。
  return tuple(sorted(candidates, key=lambda item: (item.global_step, item.metadata_path.name)))


def prune_qwen_window_training_checkpoints(
  checkpoint_dir: str | Path,
  *,
  train_window_index: int,
  window_size: int,
  layer_indices: tuple[int, ...],
  keep_last: int,
) -> tuple[Path, ...]:
  # keep_last 不能为负。
  if keep_last < 0:
    # 负保留数量无意义。
    raise ValueError("keep_last cannot be negative")
  # keep_last=0 表示不清理。
  if keep_last == 0:
    # 保守处理，避免误删全部 checkpoint。
    return ()
  # checkpoints 是匹配窗口的所有 checkpoint。
  checkpoints = list_qwen_window_training_checkpoints(
    checkpoint_dir,
    train_window_index=train_window_index,
    window_size=window_size,
    layer_indices=layer_indices,
  )
  # stale 是需要删除的旧 checkpoint。
  stale = checkpoints[:-keep_last]
  # removed 收集删除的 checkpoint 文件路径。
  removed: list[Path] = []
  # resolved_dir 是允许删除的根目录。
  resolved_dir = Path(checkpoint_dir).resolve()
  # 逐个删除 stale checkpoint 及 sidecar。
  for metadata in stale:
    # 删除 checkpoint 文件。
    _unlink_checkpoint_artifact(metadata.checkpoint_path, resolved_dir)
    # 删除 metadata sidecar。
    _unlink_checkpoint_artifact(metadata.metadata_path, resolved_dir)
    # 记录已删除 checkpoint。
    removed.append(metadata.checkpoint_path)
  # 返回删除列表。
  return tuple(removed)


def load_qwen_window_training_checkpoint(
  path: str | Path,
  *,
  parameter_store: CpuMasterParameterStore,
  optimizer: CpuAdamWStateStore | None,
  resident_module: nn.Module | None = None,
  resident_optimizer: Optimizer | None = None,
  expected_train_window_index: int,
  expected_window_size: int,
  expected_layer_indices: tuple[int, ...],
) -> QwenWindowTrainingCheckpointLoadResult:
  # resolved 是待加载的 torch checkpoint 路径。
  resolved = Path(path)
  # payload 从磁盘加载到 CPU，避免 checkpoint 直接占用 GPU 显存。
  payload = _torch_load_cpu(resolved)
  # 校验顶层格式、版本和必需字段。
  _validate_checkpoint_header(payload, resolved)

  # ------------------------------- 解析并校验窗口元数据 -------------------------------
  # metadata 描述该 checkpoint 保存时的训练窗口、层号、loss 和参数名。
  metadata = payload["metadata"]
  # metadata 必须是字典。
  if not isinstance(metadata, dict):
    # 非字典说明 checkpoint 文件结构损坏。
    raise ValueError(f"{resolved}: checkpoint metadata must be a dictionary")

  # train_window_index 是 checkpoint 保存时的窗口编号。
  train_window_index = int(metadata["train_window_index"])
  # window_size 是 checkpoint 保存时的窗口大小。
  window_size = int(metadata["window_size"])
  # layer_indices 是窗口覆盖的 Qwen 层号。
  layer_indices = tuple(int(index) for index in metadata["layer_indices"])
  # 当前训练窗口编号必须与 checkpoint 一致。
  if train_window_index != expected_train_window_index:
    # 不一致时不能用该文件恢复当前窗口。
    raise ValueError(f"{resolved}: checkpoint train_window_index={train_window_index} does not match expected={expected_train_window_index}")
  # 当前窗口大小必须与 checkpoint 一致。
  if window_size != expected_window_size:
    # 不一致时优化器状态的参数集合可能不同。
    raise ValueError(f"{resolved}: checkpoint window_size={window_size} does not match expected={expected_window_size}")
  # 当前窗口层号必须与 checkpoint 一致。
  if layer_indices != expected_layer_indices:
    # 不一致时参数名和 Adam 状态都不能安全复用。
    raise ValueError(f"{resolved}: checkpoint layer_indices={layer_indices} do not match expected={expected_layer_indices}")
  # resident_module 和 resident_optimizer 必须成对传入。
  if (resident_module is None) != (resident_optimizer is None):
    # 单独恢复其中一个会造成非主干参数和 optimizer 状态不同步。
    raise ValueError("resident_module and resident_optimizer must be provided together")

  # ------------------------------- 校验主干窗口参数和优化器名称 -------------------------------
  # parameter_names 是 checkpoint 内 CPU 主参数 store 的参数名顺序。
  parameter_names = tuple(str(name) for name in metadata["parameter_names"])
  # optimizer_names 是 checkpoint 内 CPU Adam 状态的参数名顺序。
  optimizer_names = tuple(str(name) for name in metadata["optimizer_names"])
  # 参数名必须与当前 active window 完全一致。
  if parameter_names != parameter_store.names:
    # 参数名不一致说明模型结构或窗口选择发生变化。
    raise ValueError(f"{resolved}: checkpoint parameter names do not match the active window")
  # 冻结主干训练没有主干 CPU Adam；checkpoint 也必须不带主干 optimizer 状态。
  if optimizer is None:
    if optimizer_names:
      # 不允许把旧的主干 optimizer checkpoint 混入 LoRA resident 训练。
      raise ValueError(f"{resolved}: checkpoint contains a backbone optimizer but current training freezes backbone")
  # 旧窗口训练路径仍要求 optimizer 名称与当前 active window 完全一致。
  elif optimizer_names != optimizer.names:
    # Adam 状态按名称加载，名称不一致会错误更新参数。
    raise ValueError(f"{resolved}: checkpoint optimizer names do not match the active window")

  # ------------------------------- 校验 resident 非主干状态 -------------------------------
  # checkpoint_resident_names 是 checkpoint 中保存的常驻模块参数名。
  checkpoint_resident_names = tuple(str(name) for name in metadata.get("resident_parameter_names", ()))
  # checkpoint 有 resident 状态时，调用方必须提供当前 resident 模块和 optimizer。
  if checkpoint_resident_names and (resident_module is None or resident_optimizer is None):
    # 否则无法恢复视觉塔、embedding、lm_head 等非窗口状态。
    raise ValueError(f"{resolved}: checkpoint contains resident module parameters but none are active")
  # 如果当前训练启用了 resident 模块，也必须能从 checkpoint 中恢复它。
  if resident_module is not None and resident_optimizer is not None:
    # checkpoint 必须包含 resident 参数列表。
    if not checkpoint_resident_names:
      # 缺失 resident 状态会导致全参训练 resume 不完整。
      raise ValueError(f"{resolved}: checkpoint does not contain resident module parameters")
    # active_resident_names 是当前模块真实参数名顺序。
    active_resident_names = tuple(name for name, _ in resident_module.named_parameters())
    # resident 参数名必须完全一致。
    if checkpoint_resident_names != active_resident_names:
      # 不一致说明常驻模块结构变化，不能安全恢复 optimizer。
      raise ValueError(f"{resolved}: checkpoint resident parameter names do not match the active resident module")

  # ------------------------------- 恢复 CPU 主参数和 Adam 状态 -------------------------------
  # parameter_state 是 CpuMasterParameterStore 的 state_dict。
  parameter_state = payload["parameter_store"]
  # optimizer_state 是旧窗口层 CpuAdamWStateStore 的 state_dict；LoRA 生产策略允许为 None。
  optimizer_state = payload["optimizer"]
  # parameter_state 必须是字典；optimizer_state 允许缺省为 None。
  if not isinstance(parameter_state, dict) or (optimizer_state is not None and not isinstance(optimizer_state, dict)):
    # 非字典说明 checkpoint tensor 状态损坏。
    raise ValueError(f"{resolved}: checkpoint tensor state is malformed")
  # 将 CPU 主参数恢复到当前 parameter_store。
  parameter_store.load_state_dict(parameter_state)
  # 将 CPU Adam m/v 和 step 状态恢复到当前 optimizer store。
  if optimizer_state is not None and optimizer is not None:
    optimizer.load_state_dict(optimizer_state)

  # ------------------------------- 恢复 resident 模块和 optimizer 状态 -------------------------------
  # 当前启用 resident 模块时，从 checkpoint 恢复它们。
  if resident_module is not None and resident_optimizer is not None:
    # resident_module_state 是非主干模块的参数 state_dict。
    resident_module_state = payload.get("resident_module_state")
    # resident_optimizer_state 是非主干 optimizer 的 state_dict。
    resident_optimizer_state = payload.get("resident_optimizer_state")
    # resident 两部分状态必须都是字典。
    if not isinstance(resident_module_state, dict) or not isinstance(resident_optimizer_state, dict):
      # 状态缺失或类型错误都会破坏 resume。
      raise ValueError(f"{resolved}: checkpoint resident tensor state is malformed")
    # 恢复 resident 模块参数；旧 checkpoint 可能没有新增 LoRA 键。
    resident_module.load_state_dict(resident_module_state, strict=False)
    # 恢复 resident optimizer 状态。
    resident_optimizer.load_state_dict(resident_optimizer_state)

  # 返回本次加载结果，调用方用它继续累计 step/loss 和窗口信息。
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
  # 顶层 payload 必须是字典。
  if not isinstance(payload, dict):
    # 其他类型无法按 checkpoint schema 读取。
    raise ValueError(f"{path}: checkpoint payload must be a dictionary")
  # format 必须是 Qwen 窗口训练格式。
  if payload.get("format") != QWEN_WINDOW_TRAINING_CHECKPOINT_FORMAT:
    # 防止误读其他 torch 保存文件。
    raise ValueError(f"{path}: unsupported checkpoint format")
  # 支持旧版 v1 和当前版本。
  if int(payload.get("version", -1)) not in (1, QWEN_WINDOW_TRAINING_CHECKPOINT_VERSION):
    # 未知版本不能保证字段语义兼容。
    raise ValueError(f"{path}: unsupported checkpoint version")
  # 逐项检查必需字段。
  for key in ("metadata", "parameter_store", "optimizer"):
    # 必需字段必须存在。
    if key not in payload:
      # 缺失字段说明 checkpoint 文件不完整。
      raise ValueError(f"{path}: missing checkpoint field {key}")


def _atomic_torch_save(payload: dict[str, object], path: Path) -> None:
  # 确保目标目录存在。
  path.parent.mkdir(parents=True, exist_ok=True)
  # tmp_path 是同目录临时文件，便于 replace 原子切换。
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  # 先写入临时 torch checkpoint。
  torch.save(payload, tmp_path)
  # 写完后替换正式文件，避免中断时留下半成品。
  tmp_path.replace(path)


def _atomic_json_save(payload: dict[str, object], path: Path) -> None:
  # 确保 sidecar 目录存在。
  path.parent.mkdir(parents=True, exist_ok=True)
  # tmp_path 是同目录临时 JSON 文件。
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  # 写入格式化 JSON，末尾保留换行便于人工阅读。
  tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  # 原子替换正式 JSON。
  tmp_path.replace(path)


def _resolve_checkpoint_path_from_sidecar(metadata_path: Path, raw_checkpoint_path: str) -> Path:
  # sidecar 中没有 checkpoint_path 时，根据 sidecar 文件名反推 checkpoint 路径。
  if not raw_checkpoint_path:
    # 去掉末尾 .metadata.json 得到 .pt 文件名。
    return metadata_path.with_name(metadata_path.name.removesuffix(".metadata.json"))

  # checkpoint_path 是 sidecar 记录的原始路径。
  checkpoint_path = Path(raw_checkpoint_path)
  # 绝对路径或当前工作目录可访问路径直接使用。
  if checkpoint_path.is_absolute() or checkpoint_path.exists():
    # 保留原始路径，兼容旧输出目录。
    return checkpoint_path

  # sibling_path 处理 checkpoint 目录被整体移动后的常见情况。
  sibling_path = metadata_path.with_name(checkpoint_path.name)
  # sidecar 同目录存在同名 checkpoint 时优先使用。
  if sibling_path.exists():
    # 这样输出目录迁移后仍能 resume。
    return sibling_path
  # 最后返回原始相对路径，让调用方给出文件不存在错误。
  return checkpoint_path


def _unlink_checkpoint_artifact(path: Path, resolved_checkpoint_dir: Path) -> None:
  # resolved_path 是即将删除的真实路径。
  resolved_path = path.resolve()
  # 删除前确认目标位于 checkpoint_dir 内。
  try:
    # relative_to 成功表示路径没有逃逸到目录外。
    resolved_path.relative_to(resolved_checkpoint_dir)
  except ValueError as exc:
    # 拒绝删除 checkpoint_dir 外的文件。
    raise ValueError(f"refusing to delete checkpoint artifact outside checkpoint_dir: {path}") from exc
  # 删除 checkpoint 或 sidecar 文件。
  resolved_path.unlink()


def _jsonable(value: Any) -> Any:
  # dict 递归转换 key/value。
  if isinstance(value, dict):
    # JSON key 统一转成字符串。
    return {str(key): _jsonable(item) for key, item in value.items()}
  # tuple 转 list，便于 json.dumps。
  if isinstance(value, tuple):
    # 递归处理 tuple 内部对象。
    return [_jsonable(item) for item in value]
  # list 递归处理每个元素。
  if isinstance(value, list):
    # 保持 list 结构。
    return [_jsonable(item) for item in value]
  # 其他 JSON 原生值直接返回。
  return value


def _torch_load_cpu(path: Path) -> dict[str, object]:
  # 新版 torch.load 支持 weights_only 参数。
  try:
    # 显式 map_location=cpu，避免加载时申请 GPU 显存。
    return torch.load(path, map_location="cpu", weights_only=False)
  except TypeError:
    # 兼容旧 PyTorch：没有 weights_only 参数。
    return torch.load(path, map_location="cpu")


def _state_to_cpu(value: object) -> object:
  # Tensor 状态需要转到 CPU 并 clone。
  if isinstance(value, torch.Tensor):
    # 形状保持不变，例如参数 [out, in]、Adam 状态 [numel]，只改变 device。
    return value.detach().to(device="cpu").clone()
  # dict 状态递归处理每个 value。
  if isinstance(value, dict):
    # key 原样保留。
    return {key: _state_to_cpu(item) for key, item in value.items()}
  # list 状态递归处理每项。
  if isinstance(value, list):
    # list 结构原样保留。
    return [_state_to_cpu(item) for item in value]
  # tuple 状态递归处理每项。
  if isinstance(value, tuple):
    # tuple 结构原样保留。
    return tuple(_state_to_cpu(item) for item in value)
  # 非 Tensor 标量或字符串直接返回。
  return value


def _state_tensor_count(value: object) -> int:
  # Tensor 计为 1 个状态张量。
  if isinstance(value, torch.Tensor):
    # 无论形状如何都只统计张量数量。
    return 1
  # dict 递归累加 value 中的张量数量。
  if isinstance(value, dict):
    # key 不参与统计。
    return sum(_state_tensor_count(item) for item in value.values())
  # list/tuple 递归累加每项张量数量。
  if isinstance(value, (list, tuple)):
    # 用于估算 resident optimizer state 张量数量。
    return sum(_state_tensor_count(item) for item in value)
  # 其他对象不包含张量。
  return 0


def _state_numel(value: object) -> int:
  # Tensor 贡献自身元素数量。
  if isinstance(value, torch.Tensor):
    # 例如 [out, in] 参数贡献 out * in。
    return value.numel()
  # dict 递归累加 value 中所有张量元素数。
  if isinstance(value, dict):
    # key 不参与统计。
    return sum(_state_numel(item) for item in value.values())
  # list/tuple 递归累加每项张量元素数。
  if isinstance(value, (list, tuple)):
    # 用于估算 resident optimizer state 总元素数。
    return sum(_state_numel(item) for item in value)
  # 其他对象没有元素数。
  return 0
