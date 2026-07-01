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

from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training.layers import parameter_layer_index
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec

# 生产训练 artifact manifest 的格式标识。
PRODUCTION_CHECKPOINT_FORMAT = "guipilot.production_training_artifact"
# manifest schema 版本。
PRODUCTION_CHECKPOINT_VERSION = 1
# 完整 epoch 结束时保存的全量权重。
FULL_EPOCH_CHECKPOINT = "full_epoch_checkpoint"
# 固定 step 间隔保存的全量权重，用于中途暂停/崩溃 resume。
FULL_STEP_CHECKPOINT = "full_step_checkpoint"
# 最终导出的生产模型。
FULL_PRODUCTION_MODEL = "full_production_model"
# 所有允许的全量 artifact 类型。
FULL_ARTIFACT_TYPES = {FULL_EPOCH_CHECKPOINT, FULL_STEP_CHECKPOINT, FULL_PRODUCTION_MODEL}
# 生产导出默认 safetensors shard 上限；避免把 100GB 级模型一次塞进单个文件和内存字典。
DEFAULT_HF_SHARD_MAX_BYTES = 4 * 1024 ** 3


@dataclass(frozen=True, slots=True)
class ProductionCheckpointMetadata:
    # artifact_dir 是该 checkpoint 目录。
    artifact_dir: Path
    # manifest_path 是 guipilot_production_manifest.json 路径。
    manifest_path: Path
    # artifact_type 区分 epoch、fixed-step 或 final production。
    artifact_type: str
    # completed_epochs 是该 artifact 保存时已完整跑完的 epoch 数。
    completed_epochs: int
    # global_step 是训练全局 step 计数。
    global_step: int
    # target_epochs 是当时 GUI/CLI 配置的目标 epoch 数。
    target_epochs: int
    # weight_files 是 artifact 内的 safetensors 权重文件列表。
    weight_files: tuple[Path, ...]
    # full_weight_coverage 表示权重文件是否覆盖完整生产模型。
    full_weight_coverage: bool
    # verified 表示 manifest 与权重文件存在性已验证。
    verified: bool
    # created_unix 是 artifact 创建时间。
    created_unix: float
    # training_state 保存 resume 所需训练进度，例如 current_epoch_step。
    training_state: dict[str, Any]
    # tokenizer 保存 tokenizer/special token 配置摘要。
    tokenizer: dict[str, Any]


def production_checkpoint_dir(
        output_dir: str | Path,
        *,
        completed_epochs: int,
        artifact_type: str = FULL_EPOCH_CHECKPOINT,
        global_step: int | None = None,
) -> Path:
    # 校验 artifact_type 是允许的全量 artifact 类型。
    _validate_artifact_type(artifact_type)
    # completed_epochs 不能为负。
    if completed_epochs < 0:
        # 负 epoch 没有进度语义。
        raise ValueError("completed_epochs cannot be negative")
    # global_step 存在时不能为负。
    if global_step is not None and global_step < 0:
        # 负 step 没有进度语义。
        raise ValueError("global_step cannot be negative")
    # fixed-step checkpoint 目录名按 global_step 命名。
    if artifact_type == FULL_STEP_CHECKPOINT:
        # fixed-step artifact 必须知道全局 step。
        if global_step is None:
            # 没有 global_step 无法生成稳定目录名。
            raise ValueError("full_step_checkpoint requires global_step")
        # 返回 step-000000010 这类目录。
        return Path(output_dir) / f"step-{global_step:09d}"
    # final production 使用 production 前缀，epoch checkpoint 使用 epoch 前缀。
    suffix = "production" if artifact_type == FULL_PRODUCTION_MODEL else "epoch"
    # 返回 epoch-000001 或 production-000001 目录。
    return Path(output_dir) / f"{suffix}-{completed_epochs:06d}"


def save_parameter_store_safetensors(
        path: str | Path,
        store: CpuMasterParameterStore,
        *,
        name_mapping: QwenWeightNameMapping | None = None,
        export_external_names: bool = False,
) -> Path:
    # resolved 是目标 safetensors 路径。
    resolved = Path(path)
    # 不允许保存空 store。
    if not store.names:
        # 空权重文件不能用于 resume。
        raise ValueError("cannot save an empty parameter store")
    # tensors 是 CPU contiguous 参数副本；默认保持本地参数名，显式导出时映射回外部 Qwen 名。
    tensors: dict[str, torch.Tensor] = {}
    # 逐参数保存，方便检测映射后的重名。
    for name in store.names:
        # output_name 是 safetensors 中实际写出的 tensor 名。
        output_name = (
            name_mapping.external_name_from_model_parameter(name)
            if export_external_names and name_mapping is not None
            else name
        )
        # 映射后的重名会覆盖权重，必须直接拒绝。
        if output_name in tensors:
            raise ValueError(f"duplicate exported parameter name: {output_name}")
        # 保存 CPU contiguous 副本。
        tensors[output_name] = store.tensor(name).detach().cpu().contiguous()
    # 确保父目录存在。
    resolved.parent.mkdir(parents=True, exist_ok=True)
    # tmp_path 用于原子写入。
    tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
    # 保存 safetensors 文件。
    save_file(tensors, tmp_path, metadata={"format": "pt"})
    # 原子替换目标路径。
    tmp_path.replace(resolved)
    # 返回最终路径。
    return resolved


def save_parameter_store_hf_folder(
        model_dir: str | Path,
        store: CpuMasterParameterStore,
        *,
        name_mapping: QwenWeightNameMapping | None = None,
        max_shard_bytes: int = DEFAULT_HF_SHARD_MAX_BYTES,
) -> tuple[Path, ...]:
    # resolved_dir 是 HuggingFace 风格模型目录，权重分片和 index 都写在这里。
    resolved_dir = Path(model_dir)
    # 不允许保存空 store。
    if not store.names:
        raise ValueError("cannot save an empty parameter store")
    # shard 上限必须为正。
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    # 确保目录存在。
    resolved_dir.mkdir(parents=True, exist_ok=True)
    # mapping 为空时保持 store 内部名；生产 Qwen 导出会传 DEFAULT_QWEN_WEIGHT_NAME_MAPPING。
    mapping = name_mapping
    # output_names 保存 store 参数名到 safetensors/HF 权重名的映射。
    output_names: dict[str, str] = {}
    # seen_names 用于拒绝映射后的重名。
    seen_names: set[str] = set()
    # total_size 累计所有权重的原始字节数，写入 index metadata。
    total_size = 0
    # shards 是按 max_shard_bytes 切好的 store 参数名分组。
    shards: list[list[str]] = []
    # current_names 是当前 shard 内参数名。
    current_names: list[str] = []
    # current_bytes 是当前 shard 估计字节数。
    current_bytes = 0
    # 按 store 的 bucket/执行顺序遍历，保持 index 和分片内部顺序稳定。
    for name in store.names:
        # output_name 是最终写入 safetensors 的 key；Qwen 参数剥离 qwen.，GUI 自有参数保持原名。
        output_name = mapping.external_name_from_model_parameter(name) if mapping is not None else name
        # safetensors key 不允许重复。
        if output_name in seen_names:
            raise ValueError(f"duplicate exported parameter name: {output_name}")
        seen_names.add(output_name)
        output_names[name] = output_name
        # tensor_bytes 使用 CPU master 当前 dtype 估算。
        tensor = store.tensor(name)
        tensor_bytes = int(tensor.numel()) * int(tensor.element_size())
        total_size += tensor_bytes
        # 当前 shard 非空且加入该 tensor 会超限时，先关闭当前 shard。
        if current_names and current_bytes + tensor_bytes > max_shard_bytes:
            shards.append(current_names)
            current_names = []
            current_bytes = 0
        # 单个 tensor 超过 max_shard_bytes 时允许单独成 shard。
        current_names.append(name)
        current_bytes += tensor_bytes
    # 写入最后一个 shard。
    if current_names:
        shards.append(current_names)
    # shard_count 用于生成 HuggingFace 常见文件名。
    shard_count = len(shards)
    # weight_map 记录每个 safetensors key 属于哪个 shard 文件。
    weight_map: dict[str, str] = {}
    # written_paths 收集 index 和全部 shard 路径。
    written_paths: list[Path] = []
    # 逐 shard 保存，单次内存峰值受 max_shard_bytes 约束。
    for shard_index, names in enumerate(shards, start=1):
        # 单 shard 也使用分片命名，保证所有导出目录格式一致。
        shard_name = f"model-{shard_index:05d}-of-{shard_count:05d}.safetensors"
        shard_path = resolved_dir / shard_name
        # tensors 是当前 shard 要写入的 CPU contiguous tensor 字典。
        tensors = {
            output_names[name]: store.tensor(name).detach().cpu().contiguous()
            for name in names
        }
        # 更新 weight_map。
        for output_name in tensors:
            weight_map[output_name] = shard_name
        # tmp_path 用于原子写入 shard。
        tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
        save_file(tensors, tmp_path, metadata={"format": "pt"})
        tmp_path.replace(shard_path)
        written_paths.append(shard_path)
    # index_payload 对齐 HuggingFace safetensors index 基本格式。
    index_payload = {
        "metadata": {
            "total_size": total_size,
            "format": "pt",
        },
        "weight_map": dict(sorted(weight_map.items())),
    }
    # 写入 model.safetensors.index.json。
    index_path = resolved_dir / "model.safetensors.index.json"
    _atomic_json_save(index_payload, index_path)
    # 返回 index + shard 路径，供 artifact manifest 验证目录完整性。
    return (index_path, *written_paths)


def save_tensor_state_safetensors(path: str | Path, state: dict[str, Any]) -> Path:
    # resolved 是目标状态文件路径。
    resolved = Path(path)
    # tensors 是从嵌套 state 中拍平出来的 tensor 字典。
    tensors = _flatten_tensor_state(state)
    # 不允许保存空状态。
    if not tensors:
        # 空 cache/optimizer 状态没有 resume 价值。
        raise ValueError("cannot save an empty tensor state")
    # 确保父目录存在。
    resolved.parent.mkdir(parents=True, exist_ok=True)
    # tmp_path 用于原子写入。
    tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
    # 所有 tensor 保存前转 CPU contiguous。
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}, tmp_path,
              metadata={"format": "pt"})
    # 原子替换目标路径。
    tmp_path.replace(resolved)
    # 返回最终路径。
    return resolved


def load_tensor_state_safetensors(path: str | Path, *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    # resolved 是待读取 safetensors 路径。
    resolved = Path(path)
    # tensors 累积读取出的 tensor 状态。
    tensors: dict[str, torch.Tensor] = {}
    # safe_open 以 CPU 方式读取。
    with safe_open(str(resolved), framework="pt", device="cpu") as handle:
        # 按 key 排序保证读取顺序稳定。
        for name in sorted(handle.keys()):
            # tensor 是 CPU tensor。
            tensor = handle.get_tensor(name)
            # dtype 指定时进行转换。
            if dtype is not None:
                # 转换为调用方要求 dtype。
                tensor = tensor.to(dtype=dtype)
            # clone 断开 safetensors mmap/handle 生命周期。
            tensors[name] = tensor.detach().cpu().clone()
    # 状态文件不能为空。
    if not tensors:
        # 空文件或无 tensor 视为损坏。
        raise ValueError(f"{resolved}: tensor state is empty")
    # 返回 tensor 状态。
    return tensors


def load_parameter_store_safetensors(path: str | Path, *, dtype: torch.dtype | None = None) -> CpuMasterParameterStore:
    # resolved 是参数 safetensors 文件路径。
    resolved = Path(path)
    # tensors 保存参数名到 CPU tensor。
    tensors: dict[str, torch.Tensor] = {}
    # specs 保存 CpuMasterParameterStore 需要的参数规格。
    specs: dict[str, ParameterSpec] = {}
    # 以 CPU 方式读取 safetensors。
    with safe_open(str(resolved), framework="pt", device="cpu") as handle:
        # 按 key 排序保持稳定。
        for name in sorted(handle.keys()):
            # tensor 是读取出的参数。
            tensor = handle.get_tensor(name)
            # dtype 指定时转换 dtype。
            if dtype is not None:
                # 转为目标 dtype。
                tensor = tensor.to(dtype=dtype)
            # clone 为普通 CPU tensor。
            tensor = tensor.detach().cpu().clone()
            # 保存 tensor。
            tensors[name] = tensor
            # 构造 ParameterSpec，layer_index 用参数名解析。
            specs[name] = ParameterSpec(
                name=name,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                numel=tensor.numel(),
                layer_index=parameter_layer_index(name),
                pinned=False,
            )
    # 参数文件不能为空。
    if not tensors:
        # 空权重文件无法恢复模型。
        raise ValueError(f"{resolved}: parameter store is empty")
    # 返回 CPU master store。
    return CpuMasterParameterStore(tensors, specs)


def _flatten_tensor_state(state: dict[str, Any], *, prefix: str = "") -> dict[str, torch.Tensor]:
    # output 保存拍平后的 tensor 字典。
    output: dict[str, torch.Tensor] = {}
    # 遍历当前层 state。
    for key, value in state.items():
        # name 是递归路径名。
        name = f"{prefix}.{key}" if prefix else str(key)
        # tensor 直接保存。
        if isinstance(value, torch.Tensor):
            # 保存 tensor 对象，调用方负责 detach/cpu。
            output[name] = value
        # dict 递归拍平。
        elif isinstance(value, dict):
            # 将子 dict 的 tensor 合并到 output。
            output.update(_flatten_tensor_state(value, prefix=name))
    # 返回拍平 tensor 字典。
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
    # 校验 artifact_type。
    _validate_artifact_type(artifact_type)
    # completed_epochs 必须非负。
    if completed_epochs < 0:
        # 负 epoch 无效。
        raise ValueError("completed_epochs cannot be negative")
    # global_step 必须非负。
    if global_step < 0:
        # 负 step 无效。
        raise ValueError("global_step cannot be negative")
    # target_epochs 必须为正。
    if target_epochs <= 0:
        # 目标 epoch 为 0 无训练意义。
        raise ValueError("target_epochs must be positive")
    # resolved_dir 是 artifact 目录。
    resolved_dir = Path(artifact_dir)
    # 确保 artifact 目录存在。
    resolved_dir.mkdir(parents=True, exist_ok=True)
    # relative_weight_files 必须是 artifact 内相对路径，便于迁移目录。
    relative_weight_files = tuple(_relative_artifact_path(resolved_dir, Path(path)) for path in weight_files)
    # payload 是写入 manifest 的 JSON 对象。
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
    # manifest_path 是标准 manifest 文件名。
    manifest_path = resolved_dir / "guipilot_production_manifest.json"
    # 先写入 verified=False 的 manifest。
    _atomic_json_save(payload, manifest_path)
    # 读取刚写入的 manifest，并在忽略旧 verified 字段的前提下检查 artifact 是否完整。
    metadata = load_production_checkpoint_manifest(artifact_dir)
    verified = is_production_checkpoint_metadata_verified(metadata, require_manifest_verified=False)
    # 再写入最终 verified 字段。
    _atomic_json_save({**payload, "verified": verified}, manifest_path)
    # 返回 manifest 路径。
    return manifest_path


def load_production_checkpoint_manifest(path: str | Path) -> ProductionCheckpointMetadata:
    # resolved 必须是 artifact 目录；生产入口不再接受 manifest 文件路径。
    resolved = Path(path)

    # 直接传 manifest 文件会让 model_path/artifact_dir 语义混乱，生产路径统一拒绝。
    if resolved.name == "guipilot_production_manifest.json" or (resolved.exists() and not resolved.is_dir()):
        raise ValueError("production checkpoint manifest path must be an artifact directory")

    # manifest_path 固定为 artifact 目录下的 guipilot_production_manifest.json。
    manifest_path = resolved / "guipilot_production_manifest.json"

    # payload 是校验后的 manifest JSON。
    payload = _load_manifest_payload(manifest_path)

    # artifact_dir 是 manifest 所在目录。
    artifact_dir = manifest_path.parent

    # weight_files 转回 artifact_dir 下的绝对 Path。
    weight_files = tuple(artifact_dir / Path(str(item)) for item in payload["weight_files"])

    # 构造强类型 metadata。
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
    # 加载并基础校验 manifest。
    metadata = load_production_checkpoint_manifest(path)
    # 基于已加载 metadata 判断 artifact 是否是可 resume 的完整生产权重。
    return is_production_checkpoint_metadata_verified(metadata)


def is_production_checkpoint_metadata_verified(
        metadata: ProductionCheckpointMetadata,
        *,
        require_manifest_verified: bool = True,
) -> bool:
    # require_manifest_verified=True 时必须要求 manifest 自身已经标记 verified。
    if require_manifest_verified and not metadata.verified:
        # 未完成最终写入或文件缺失时不可作为 resume artifact。
        return False

    # artifact 类型必须在允许集合内。
    if metadata.artifact_type not in FULL_ARTIFACT_TYPES:
        # 未知类型不可验证通过。
        return False

    # 必须声明 full weight coverage。
    if not metadata.full_weight_coverage:
        # 非全量权重不能作为生产 resume artifact。
        return False

    # 至少要有一个权重文件。
    if not metadata.weight_files:
        # 没有权重文件不可用。
        return False

    # 所有权重文件必须存在且为普通文件。
    return all(path.exists() and path.is_file() for path in metadata.weight_files)


def find_latest_verified_production_checkpoint(
        output_dir: str | Path,
        *,
        artifact_types: Iterable[str] = (FULL_EPOCH_CHECKPOINT, FULL_STEP_CHECKPOINT, FULL_PRODUCTION_MODEL),
) -> ProductionCheckpointMetadata | None:
    # selected_types 是允许参与选择的 artifact 类型。
    selected_types = tuple(str(item) for item in artifact_types)
    # 逐个校验类型。
    for artifact_type in selected_types:
        # 不接受未知类型。
        _validate_artifact_type(artifact_type)
    # resolved 是训练输出目录。
    resolved = Path(output_dir)
    # 输出目录不存在时没有 checkpoint。
    if not resolved.exists() or not resolved.is_dir():
        # 返回 None 表示无可用 artifact。
        return None
    # candidates 收集验证通过的候选 artifact。
    candidates: list[ProductionCheckpointMetadata] = []
    # 查找一级子目录中的生产 manifest。
    for manifest_path in resolved.glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在的生产 artifact 目录；加载/校验入口只接受目录。
        artifact_dir = manifest_path.parent

        # 坏 manifest 不应阻断其他候选。
        try:
            # 尝试加载 metadata。
            metadata = load_production_checkpoint_manifest(artifact_dir)
        # manifest schema 错误时跳过。
        except ValueError:
            # 继续检查其他 manifest。
            continue
        # 类型不在 selected_types 时跳过。
        if metadata.artifact_type not in selected_types:
            # 例如只找 step 时跳过 epoch。
            continue
        # 只有 verified 的 manifest 进入候选。
        if is_production_checkpoint_metadata_verified(metadata):
            # 添加候选。
            candidates.append(metadata)
    # 没有候选时返回 None。
    if not candidates:
        # 调用方可回退 base_model。
        return None
    # 按训练进度排序，返回最后一个。
    return sorted(candidates, key=_production_checkpoint_progress_key)[-1]


def _production_checkpoint_progress_key(metadata: ProductionCheckpointMetadata) -> tuple[int, int, int, float, str]:
    # 排序优先级：completed_epochs -> epoch 内 step -> global_step -> 创建时间 -> 路径。
    return (
        int(metadata.completed_epochs),
        _metadata_current_epoch_step(metadata),
        int(metadata.global_step),
        float(metadata.created_unix),
        str(metadata.artifact_dir),
    )


def _metadata_current_epoch_step(metadata: ProductionCheckpointMetadata) -> int:
    # 兼容 current_epoch_step 和旧名 epoch_position_step。
    raw_value = metadata.training_state.get("current_epoch_step", metadata.training_state.get("epoch_position_step", 0))
    # 尝试转为 int。
    try:
        # value 是 epoch 内 step。
        value = int(raw_value)
    # 坏值视为 0。
    except (TypeError, ValueError):
        # 返回 0 保持排序稳定。
        return 0
    # step 不允许为负。
    return max(0, value)


def prune_previous_verified_epoch_checkpoints(output_dir: str | Path, *, keep: ProductionCheckpointMetadata) -> tuple[
    Path, ...]:
    # resolved_output 是允许删除的根目录。
    resolved_output = Path(output_dir).resolve()
    # keep_dir 是必须保留的 artifact 目录。
    keep_dir = keep.artifact_dir.resolve()
    # removed 收集被删除目录。
    removed: list[Path] = []
    # 遍历输出目录下所有生产 manifest。
    for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在目录，生产 checkpoint API 只接收目录。
        artifact_dir = manifest_path.parent

        # 加载 metadata。
        metadata = load_production_checkpoint_manifest(artifact_dir)

        # resolved_artifact_dir 是候选删除目录。
        resolved_artifact_dir = metadata.artifact_dir.resolve()

        # 保留指定 keep。
        if resolved_artifact_dir == keep_dir:
            # 跳过 keep artifact。
            continue
        # 只清理 epoch checkpoint。
        if metadata.artifact_type != FULL_EPOCH_CHECKPOINT:
            # step/final artifact 不在该函数清理范围。
            continue
        # 只删除 verified checkpoint。
        if not is_production_checkpoint_metadata_verified(metadata):
            # 未验证或损坏 artifact 保留给人工处理。
            continue
        # 安全检查：待删目录必须在 output_dir 内。
        try:
            # relative_to 成功才允许删除。
            resolved_artifact_dir.relative_to(resolved_output)
        # 不在 output_dir 内时拒绝删除。
        except ValueError as exc:
            # 防止路径错误导致误删。
            raise ValueError(
                f"refusing to delete production artifact outside output_dir: {resolved_artifact_dir}") from exc
        # 删除旧 artifact 目录。
        shutil.rmtree(resolved_artifact_dir)
        # 记录已删除路径。
        removed.append(resolved_artifact_dir)
    # 返回删除目录 tuple。
    return tuple(removed)


def prune_previous_verified_step_checkpoints(output_dir: str | Path, *, keep: ProductionCheckpointMetadata) -> tuple[
    Path, ...]:
    # resolved_output 是允许删除的根目录。
    resolved_output = Path(output_dir).resolve()
    # keep_dir 是必须保留的 step artifact。
    keep_dir = keep.artifact_dir.resolve()
    # removed 收集被删除目录。
    removed: list[Path] = []
    # 遍历输出目录下所有生产 manifest。
    for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在目录，生产 checkpoint API 只接收目录。
        artifact_dir = manifest_path.parent

        # 加载 metadata。
        metadata = load_production_checkpoint_manifest(artifact_dir)

        # resolved_artifact_dir 是候选删除目录。
        resolved_artifact_dir = metadata.artifact_dir.resolve()

        # 保留指定 keep。
        if resolved_artifact_dir == keep_dir:
            # 跳过 keep artifact。
            continue
        # 只清理 fixed-step checkpoint。
        if metadata.artifact_type != FULL_STEP_CHECKPOINT:
            # epoch/final artifact 不在该函数清理范围。
            continue
        # 只删除 verified checkpoint。
        if not is_production_checkpoint_metadata_verified(metadata):
            # 未验证 artifact 保留。
            continue
        # 安全检查：待删目录必须在 output_dir 内。
        try:
            # relative_to 成功才允许删除。
            resolved_artifact_dir.relative_to(resolved_output)
        # 不在 output_dir 内时拒绝删除。
        except ValueError as exc:
            # 防止误删。
            raise ValueError(
                f"refusing to delete production artifact outside output_dir: {resolved_artifact_dir}") from exc
        # 删除旧 fixed-step artifact。
        shutil.rmtree(resolved_artifact_dir)
        # 记录路径。
        removed.append(resolved_artifact_dir)
    # 返回删除目录 tuple。
    return tuple(removed)


def prune_verified_epoch_checkpoints(output_dir: str | Path) -> tuple[Path, ...]:
    # resolved_output 是允许删除的根目录。
    resolved_output = Path(output_dir).resolve()
    # removed 收集被删除目录。
    removed: list[Path] = []
    # 遍历输出目录下所有生产 manifest。
    for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在目录，生产 checkpoint API 只接收目录。
        artifact_dir = manifest_path.parent

        # 加载 metadata。
        metadata = load_production_checkpoint_manifest(artifact_dir)

        # resolved_artifact_dir 是候选删除目录。
        resolved_artifact_dir = metadata.artifact_dir.resolve()

        # 只清理 epoch checkpoint。
        if metadata.artifact_type != FULL_EPOCH_CHECKPOINT:
            # 跳过其他 artifact。
            continue
        # 只删除 verified checkpoint。
        if not is_production_checkpoint_metadata_verified(metadata):
            # 保留未验证 artifact 给人工检查。
            continue
        # 安全检查：待删目录必须在 output_dir 内。
        try:
            # relative_to 成功才允许删除。
            resolved_artifact_dir.relative_to(resolved_output)
        # 不在 output_dir 内时拒绝删除。
        except ValueError as exc:
            # 防止误删。
            raise ValueError(
                f"refusing to delete production artifact outside output_dir: {resolved_artifact_dir}") from exc
        # 删除 artifact 目录。
        shutil.rmtree(resolved_artifact_dir)
        # 记录路径。
        removed.append(resolved_artifact_dir)
    # 返回删除目录 tuple。
    return tuple(removed)


def _validate_artifact_type(value: str) -> None:
    # artifact_type 必须在允许集合中。
    if value not in FULL_ARTIFACT_TYPES:
        # 未知类型直接拒绝。
        raise ValueError(f"unsupported production artifact_type: {value}")


def _load_manifest_payload(manifest_path: Path) -> dict[str, Any]:
    # 读取 manifest JSON。
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    # manifest 顶层必须是对象。
    if not isinstance(payload, dict):
        # 非对象无法解析字段。
        raise ValueError(f"{manifest_path}: manifest must be a JSON object")

    # format 必须匹配生产 checkpoint 格式。
    if payload.get("format") != PRODUCTION_CHECKPOINT_FORMAT:
        # 防止误读其他 JSON 文件。
        raise ValueError(f"{manifest_path}: unsupported production manifest format")

    # version 必须匹配当前 schema。
    if int(payload.get("version", -1)) != PRODUCTION_CHECKPOINT_VERSION:
        # 不兼容版本拒绝读取。
        raise ValueError(f"{manifest_path}: unsupported production manifest version")

    # artifact_type 转为字符串并校验。
    artifact_type = str(payload.get("artifact_type", ""))

    # 校验 artifact_type。
    _validate_artifact_type(artifact_type)

    # completed_epochs 必须非负。
    if int(payload.get("completed_epochs", -1)) < 0:
        # manifest 进度字段损坏。
        raise ValueError(f"{manifest_path}: completed_epochs cannot be negative")

    # global_step 必须非负。
    if int(payload.get("global_step", 0)) < 0:
        # manifest 进度字段损坏。
        raise ValueError(f"{manifest_path}: global_step cannot be negative")

    # target_epochs 必须为正。
    if int(payload.get("target_epochs", 0)) <= 0:
        # manifest 目标轮数字段损坏。
        raise ValueError(f"{manifest_path}: target_epochs must be positive")

    # weight_files 必须是 list。
    weight_files = payload.get("weight_files", ())

    # 检查 weight_files 类型。
    if not isinstance(weight_files, list):
        # 非 list 无法稳定解析相对路径。
        raise ValueError(f"{manifest_path}: weight_files must be a list")

    # 返回校验后的 payload。
    return payload


def _manifest_files_exist(artifact_dir: Path, weight_files: Iterable[Any]) -> bool:
    # 逐个检查 manifest 中列出的权重文件。
    for item in weight_files:
        # path 是 artifact_dir 下的相对文件路径。
        path = artifact_dir / Path(str(item))
        # 文件必须存在且是普通文件。
        if not path.exists() or not path.is_file():
            # 任一缺失都表示 manifest 未验证。
            return False
    # 全部文件存在。
    return True


def _relative_artifact_path(artifact_dir: Path, path: Path) -> Path:
    # resolved_artifact_dir 是 artifact 根目录绝对路径。
    resolved_artifact_dir = artifact_dir.resolve()
    # 绝对路径直接作为候选。
    if path.is_absolute():
        # candidates 只包含自身。
        candidates = (path.resolve(),)
    # 相对路径既尝试相对当前工作目录，也尝试相对 artifact_dir。
    else:
        # candidates 覆盖调用方传入的两种常见相对路径口径。
        candidates = (
            path.resolve(),
            (artifact_dir / path).resolve(),
        )
    # 逐个候选尝试转为 artifact_dir 内相对路径。
    for candidate in candidates:
        # candidate 必须在 artifact_dir 内。
        try:
            # relative_to 成功说明路径安全。
            return candidate.relative_to(resolved_artifact_dir)
        # 不在 artifact_dir 内时尝试下一个候选。
        except ValueError:
            # 继续检查其他 candidate。
            continue
    # 所有候选都不在 artifact_dir 内时拒绝。
    raise ValueError(f"weight file must live inside artifact_dir: {path}")


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    # 确保父目录存在。
    path.parent.mkdir(parents=True, exist_ok=True)
    # tmp_path 是同目录临时文件，便于原子替换。
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    # 写入格式化 JSON，ensure_ascii=False 保留中文。
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # 原子替换目标文件。
    tmp_path.replace(path)


def _jsonable(value: Any) -> Any:
    # dict 递归转 JSON 可序列化。
    if isinstance(value, dict):
        # key 统一转字符串。
        return {str(key): _jsonable(item) for key, item in value.items()}
    # tuple 转 list。
    if isinstance(value, tuple):
        # 递归转换元素。
        return [_jsonable(item) for item in value]
    # list 递归转换。
    if isinstance(value, list):
        # 保持 list 类型。
        return [_jsonable(item) for item in value]
    # Path 转字符串。
    if isinstance(value, Path):
        # JSON 不直接支持 Path。
        return str(value)
    # 其他基础类型直接返回。
    return value
