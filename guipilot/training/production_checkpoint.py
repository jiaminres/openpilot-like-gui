from __future__ import annotations

import json
import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING
from collections.abc import Iterable, Mapping

from safetensors import SafetensorError, safe_open
from guipilot.sample_contract import validate_sample_contract
from guipilot.model_training_mode import JOINT, normalize_training_mode, resolve_saved_training_mode

if TYPE_CHECKING:
    # GUI lookup/rebind imports this module for metadata only. Importing even a
    # model submodule executes the eager models package and can initialize CUDA.
    import torch
    from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
    from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.sample_progress import (
    has_sample_progress_fields, is_sample_cursor_state, legacy_progress_signature, sample_progress_from_state,
)
from guipilot.training.context_resume import (
    HISTORY_PREFIX, checkpoint_context_budget_kind, has_context_budget_fields, plan_receipt_proves_source,
    context_source_signature,
)
from guipilot.training.data_phase import (SAME_OUTPUT_PHASE_PROOF,normalize_checkpoint_dataset_label,
    validate_data_phase_receipts,validate_same_output_data_phase_proof)
from guipilot.training.history_position_migration import (
    HistoryPositionMigrationPlan, prepare_history_position_migration,
)

# 生产训练 artifact manifest 的格式标识。
PRODUCTION_CHECKPOINT_FORMAT = "guipilot.production_training_artifact"
# manifest schema 版本；v2 要求保存数据指纹和完整 resume 训练计划标识。
PRODUCTION_CHECKPOINT_VERSION = 2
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
# resident CPU AdamW moment 使用独立 HF 风格 index，避免混入模型权重索引。
RESIDENT_OPTIMIZER_INDEX_FILENAME = "optimizer.safetensors.index.json"
# optimizer shard 文件名前缀。
RESIDENT_OPTIMIZER_SHARD_PREFIX = "optimizer"
# optimizer 状态格式标识。
RESIDENT_OPTIMIZER_STATE_FORMAT = "guipilot.cpu_adamw_resident_non_backbone"
# optimizer 状态 schema 版本。
RESIDENT_OPTIMIZER_STATE_VERSION = 1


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
        checkpoint_dataset_label: str | None = None,
        data_phase_id: str | None = None,
        phase_step: int | None = None,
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
    if any(value is not None for value in (checkpoint_dataset_label,data_phase_id,phase_step)):
        import re
        if (checkpoint_dataset_label is None or data_phase_id is None
                or type(phase_step) is not int or phase_step<0
                or not isinstance(data_phase_id,str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}",data_phase_id) is None):
            raise ValueError("phase checkpoint naming requires a safe dataset label, phase id, and nonnegative phase_step")
        label=normalize_checkpoint_dataset_label(checkpoint_dataset_label)
        prefix="step" if artifact_type==FULL_STEP_CHECKPOINT else "production" if artifact_type==FULL_PRODUCTION_MODEL else "epoch"
        target=Path(output_dir)/f"{prefix}-{label}-{data_phase_id}-{phase_step:09d}"
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            try:
                old=load_production_checkpoint_manifest(target)
            except (OSError,ValueError,TypeError) as error:
                raise RuntimeError("refusing to overwrite an unknown phase checkpoint destination") from error
            state=old.training_state
            if (not is_production_checkpoint_metadata_verified(old) or old.artifact_type!=artifact_type
                    or state.get("same_output_data_phase") is not True or state.get("data_phase_id")!=data_phase_id
                    or state.get("checkpoint_dataset_label")!=label or state.get("phase_step")!=phase_step
                    or global_step is not None and old.global_step!=global_step):
                raise RuntimeError("phase checkpoint destination belongs to another model/history")
        return target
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


def save_parameter_store_hf_folder(
        model_dir: str | Path,
        store: CpuMasterParameterStore,
        *,
        name_mapping: QwenWeightNameMapping | None = None,
        max_shard_bytes: int = DEFAULT_HF_SHARD_MAX_BYTES,
) -> tuple[Path, ...]:
    # 单 store 入口复用多 store 流式导出；不会构造合并 store 或复制全量参数。
    return save_parameter_stores_hf_folder(
        model_dir,
        (store,),
        name_mapping=name_mapping,
        max_shard_bytes=max_shard_bytes,
    )


def save_parameter_stores_hf_folder(
        model_dir: str | Path,
        stores: Iterable[CpuMasterParameterStore],
        *,
        name_mapping: QwenWeightNameMapping | None = None,
        max_shard_bytes: int = DEFAULT_HF_SHARD_MAX_BYTES,
) -> tuple[Path, ...]:
    from safetensors.torch import save_file

    # resolved_dir 是 HuggingFace 风格模型目录，权重分片和 index 都写在这里。
    resolved_dir = Path(model_dir)
    # stores 固定顺序；生产导出通常依次传冻结主干 store 和 resident 训练参数 store。
    stores = tuple(stores)
    if not stores or not any(store.names for store in stores):
        raise ValueError("cannot save empty parameter stores")
    # shard 上限必须为正。
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    # 确保目录存在。
    resolved_dir.mkdir(parents=True, exist_ok=True)
    # mapping 为空时保持 store 内部名；生产 Qwen 导出会传 DEFAULT_QWEN_WEIGHT_NAME_MAPPING。
    mapping = name_mapping
    # sources 只保存 (store, name) 引用，不复制任何参数 storage。
    sources: list[tuple[CpuMasterParameterStore, str]] = []
    # output_names 以 source 序号映射最终 safetensors/HF 权重名。
    output_names: list[str] = []
    # seen_names 用于拒绝映射后的重名。
    seen_names: set[str] = set()
    # total_size 累计所有权重的原始字节数，写入 index metadata。
    total_size = 0
    # shards 是按 max_shard_bytes 切好的 source 序号分组。
    shards: list[list[int]] = []
    # current_indices 是当前 shard 内 source 序号。
    current_indices: list[int] = []
    # current_bytes 是当前 shard 估计字节数。
    current_bytes = 0
    # 按传入 store 及其 bucket/执行顺序遍历，保持参数消费顺序稳定。
    for store in stores:
        for name in store.names:
            # output_name 是最终写入 safetensors 的 key；Qwen 参数剥离 qwen.，GUI 自有参数保持原名。
            output_name = mapping.external_name_from_model_parameter(name) if mapping is not None else name
            if output_name in seen_names:
                raise ValueError(f"duplicate exported parameter name: {output_name}")
            seen_names.add(output_name)
            source_index = len(sources)
            sources.append((store, name))
            output_names.append(output_name)
            # tensor_bytes 使用现有 CPU master view 的真实 dtype 估算。
            tensor = store.tensor(name)
            tensor_bytes = int(tensor.numel()) * int(tensor.element_size())
            total_size += tensor_bytes
            if current_indices and current_bytes + tensor_bytes > max_shard_bytes:
                shards.append(current_indices)
                current_indices = []
                current_bytes = 0
            # 单个 tensor 超过 max_shard_bytes 时允许单独成 shard。
            current_indices.append(source_index)
            current_bytes += tensor_bytes
    # 写入最后一个 shard。
    if current_indices:
        shards.append(current_indices)
    # shard_count 用于生成 HuggingFace 常见文件名。
    shard_count = len(shards)
    # weight_map 记录每个 safetensors key 属于哪个 shard 文件。
    weight_map: dict[str, str] = {}
    # written_paths 收集 index 和全部 shard 路径。
    written_paths: list[Path] = []
    # 逐 shard 保存，单次内存峰值受 max_shard_bytes 约束。
    for shard_index, source_indices in enumerate(shards, start=1):
        # 单 shard 也使用分片命名，保证所有导出目录格式一致。
        shard_name = f"model-{shard_index:05d}-of-{shard_count:05d}.safetensors"
        shard_path = resolved_dir / shard_name
        # tensors 是当前 shard 要写入的 CPU contiguous tensor 字典。
        tensors = {
            output_names[source_index]: sources[source_index][0].tensor(
                sources[source_index][1]).detach().cpu().contiguous()
            for source_index in source_indices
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
        # 保留 CPU store 的执行顺序，resume 分桶后才能让 bucket N 的消费早于 bucket N+1。
        "weight_map": weight_map,
    }
    # 写入 model.safetensors.index.json。
    index_path = resolved_dir / "model.safetensors.index.json"
    _atomic_json_save(index_payload, index_path)
    # 返回 index + shard 路径，供 artifact manifest 验证目录完整性。
    return (index_path, *written_paths)


def save_named_tensor_state_hf_folder(
        model_dir: str | Path,
        named_tensors: Mapping[str, torch.Tensor],
        *,
        index_filename: str,
        shard_prefix: str,
        metadata: Mapping[str, Any],
        max_shard_bytes: int = DEFAULT_HF_SHARD_MAX_BYTES,
) -> tuple[Path, ...]:
    from safetensors.torch import save_file

    # 该入口用于 optimizer moment 等已有 CPU tensor view，按 shard 写盘但不构造全量状态副本。
    if not named_tensors:
        raise ValueError("cannot save an empty named tensor state")
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    resolved_dir = Path(model_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)

    names = tuple(named_tensors)
    shards: list[list[str]] = []
    current_names: list[str] = []
    current_bytes = 0
    total_size = 0
    for name in names:
        tensor = named_tensors[name]
        tensor_bytes = int(tensor.numel()) * int(tensor.element_size())
        total_size += tensor_bytes
        if current_names and current_bytes + tensor_bytes > max_shard_bytes:
            shards.append(current_names)
            current_names = []
            current_bytes = 0
        current_names.append(name)
        current_bytes += tensor_bytes
    if current_names:
        shards.append(current_names)

    shard_count = len(shards)
    weight_map: dict[str, str] = {}
    written_paths: list[Path] = []
    for shard_index, shard_names in enumerate(shards, start=1):
        shard_name = f"{shard_prefix}-{shard_index:05d}-of-{shard_count:05d}.safetensors"
        shard_path = resolved_dir / shard_name
        tensors = {
            name: named_tensors[name].detach().cpu().contiguous()
            for name in shard_names
        }
        for name in shard_names:
            weight_map[name] = shard_name
        tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
        save_file(tensors, tmp_path, metadata={"format": "pt"})
        tmp_path.replace(shard_path)
        written_paths.append(shard_path)

    index_payload = {
        "metadata": {
            **dict(metadata),
            "total_size": total_size,
            "format": "pt",
        },
        "weight_map": weight_map,
    }
    index_path = resolved_dir / index_filename
    _atomic_json_save(index_payload, index_path)
    return (index_path, *written_paths)


def load_named_tensor_state_hf_folder(
        model_dir: str | Path,
        targets: Mapping[str, torch.Tensor],
        *,
        index_filename: str,
        expected_metadata: Mapping[str, Any] | None = None,
        history_position_migration: HistoryPositionMigrationPlan | None = None,
) -> dict[str, Any]:
    import torch

    # ------------------------------- 读取并校验 HF Shard 索引 -------------------------------

    # 目标 tensor 已由 runtime 分配；这里逐 shard 原位 copy，避免恢复时再持有一份完整 optimizer state。

    # index_path 指向 artifact 目录内的 HF 风格 safetensors 索引文件。
    index_path = Path(model_dir) / index_filename

    # payload 保存 metadata 和 tensor name -> shard filename 的 weight_map。
    payload = json.loads(index_path.read_text(encoding="utf-8"))

    # metadata 保存优化器格式、版本和 step；必须在读取大型 shard 前完成兼容性预检。
    metadata = payload.get("metadata", {})

    if not isinstance(metadata, dict):
        # metadata 必须是键值对象，调用方才能按字段读取恢复信息。
        raise ValueError(f"{index_path}: metadata must be an object")

    # expected_metadata 只声明调用方要求严格相等的协议字段，其余 metadata 原样返回。
    if expected_metadata is not None:
        for field_name, expected_value in expected_metadata.items():
            actual_value = metadata.get(field_name)
            if actual_value != expected_value:
                raise ValueError(
                    f"unsupported checkpoint metadata {field_name}: "
                    f"actual={actual_value!r} expected={expected_value!r}"
                )

    # weight_map 是恢复每个命名状态 tensor 时定位 shard 的唯一依据。
    weight_map = payload.get("weight_map")

    if not isinstance(weight_map, dict):
        # 非对象 weight_map 无法建立稳定的 tensor 到 shard 映射。
        raise ValueError(f"{index_path}: weight_map must be an object")

    # expected_names 是 runtime 已预分配并要求恢复的完整状态 tensor 名集合。
    expected_names = set(targets)

    # actual_names 是 checkpoint 索引实际声明的完整 tensor 名集合。
    actual_names = {str(name) for name in weight_map}

    removed_names: set[str] = set()
    if history_position_migration is not None:
        # A caller cannot manufacture an arbitrary ignore list. Recheck the
        # exact source config/index/header proof before any target is mutated.
        validated = prepare_history_position_migration(model_dir, require_optimizer=True)
        if (validated is None or validated != history_position_migration
                or index_filename != RESIDENT_OPTIMIZER_INDEX_FILENAME):
            raise ValueError('optimizer history-position migration evidence does not match this source')
        removed_names = set(validated.removed_optimizer_names)
        if removed_names & expected_names or not removed_names.issubset(actual_names):
            raise ValueError('retired frame-index optimizer states cannot be current targets or partly missing')

    # 两组名字必须严格一一对应，禁止缺状态或把未知状态静默加载进当前 optimizer。
    if expected_names != actual_names - removed_names:
        # missing 记录 runtime 需要但 checkpoint 未提供的 tensor。
        missing = sorted(expected_names - actual_names)

        # unexpected 记录 checkpoint 存在但当前 runtime 不认识的 tensor。
        unexpected = sorted(actual_names - expected_names - removed_names)

        # 名字不一致通常表示 LoRA 结构、参数布局或 checkpoint 版本不兼容。
        raise ValueError(f"optimizer state tensor names mismatch: missing={missing} unexpected={unexpected}")

    # ------------------------------- 按 Shard 分组状态 Tensor -------------------------------

    # names_by_shard 把 weight_map 反转为 shard filename -> tensor name list，确保每个 shard 只打开一次。
    names_by_shard: dict[str, list[str]] = {}

    # artifact_root 是允许 shard 文件存在的目录边界，索引不能借助 .. 指向外部文件。
    artifact_root = index_path.parent.resolve(strict=False)

    # shard_paths 保存已规范化且通过目录边界检查的路径。
    shard_paths: dict[str, Path] = {}

    # 遍历索引内全部状态 tensor，按其所在 safetensors 文件归组。
    for name, shard_name in weight_map.items():
        if name in removed_names:
            # Omit just the proven retired moments; never allocate/read their
            # large payloads or reintroduce them into the new runtime state.
            continue
        # shard_path 允许 artifact 内子目录，但禁止绝对路径和越过 artifact_root 的相对路径。
        shard_path = (artifact_root / str(shard_name)).resolve(strict=False)
        try:
            shard_path.relative_to(artifact_root)
        except ValueError as error:
            raise ValueError(
                f"{index_path}: shard path escapes artifact directory: {shard_name!r}"
            ) from error

        # 同名 shard 的规范化路径只需保存一次。
        shard_paths[str(shard_name)] = shard_path

        # setdefault 首次创建 shard 列表，随后按索引顺序追加同文件内的 tensor 名。
        names_by_shard.setdefault(str(shard_name), []).append(str(name))

    # ------------------------------- 逐 Shard 原位恢复 -------------------------------

    # 恢复只是状态赋值，不应创建 autograd graph。
    with torch.no_grad():
        # 一次只打开一个 shard，限制恢复过程中的映射句柄和临时 tensor 峰值。
        for shard_name, shard_names in names_by_shard.items():
            # safe_open 在 CPU 上按需读取当前 shard；退出 context 后立即释放文件映射和句柄。
            with safe_open(str(shard_paths[shard_name]), framework="pt", device="cpu") as handle:
                # 逐 tensor 写入 runtime 已经拥有的目标 storage。
                for name in shard_names:
                    # target 是 optimizer/runtime 启动时预分配的最终状态 tensor。
                    target = targets[name]

                    # source 是从当前 safetensors shard 读取的 CPU tensor。
                    source = handle.get_tensor(name)

                    # shape 必须完全一致；禁止依靠广播或 reshape 掩盖 checkpoint 布局错误。
                    if tuple(source.shape) != tuple(target.shape):
                        raise ValueError(
                            f"optimizer state shape mismatch for {name}: "
                            f"source={tuple(source.shape)} target={tuple(target.shape)}"
                        )

                    # source 转成目标 dtype 后原位 copy；target storage 不替换，因此其他 runtime 引用保持有效。
                    target.copy_(source.to(dtype=target.dtype, device="cpu"))

    # ------------------------------- 返回索引 Metadata -------------------------------

    # 返回副本，避免调用方修改 json payload 内部对象。
    return dict(metadata)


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

    # manifest v2 必须显式保存 epoch 内位置，resume 不再猜测旧字段。
    _validate_training_state(training_state, context="production checkpoint training_state")
    if is_sample_cursor_state(training_state):
        sample_progress_from_state(training_state, completed_epochs=completed_epochs, global_step=global_step)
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
    """Training/resume reader: progress and frozen input identity must still match."""
    return _checkpoint_metadata(path, for_training=True)


def load_inference_checkpoint(path: str | Path) -> ProductionCheckpointMetadata:
    """Read the model and its weight index without restoring training-only protocol receipts."""
    result = _checkpoint_metadata(path, for_training=False)
    if not is_production_checkpoint_metadata_verified(result):
        raise ValueError("推理检查点不完整或权重分片校验失败")
    return result


def _checkpoint_metadata(path: str | Path, *, for_training: bool) -> ProductionCheckpointMetadata:
    # resolved 必须是 artifact 目录；生产入口不再接受 manifest 文件路径。
    resolved = Path(path)

    # 直接传 manifest 文件会让 model_path/artifact_dir 语义混乱，生产路径统一拒绝。
    if resolved.name == "guipilot_production_manifest.json" or (resolved.exists() and not resolved.is_dir()):
        raise ValueError("production checkpoint manifest path must be an artifact directory")

    # manifest_path 固定为 artifact 目录下的 guipilot_production_manifest.json。
    manifest_path = resolved / "guipilot_production_manifest.json"

    # payload 是校验后的 manifest JSON。
    payload = _load_manifest_payload(manifest_path, for_training=for_training)

    # artifact_dir 是 manifest 所在目录。
    artifact_dir = manifest_path.parent
    if for_training:
        _validate_loss_objective_model_config(artifact_dir, payload["training_state"])
        _validate_action_protocol_model_config(artifact_dir, payload["training_state"])
    _validate_training_mode_model_config(artifact_dir, payload["training_state"])
    _validate_native_vocabulary_model_config(artifact_dir,payload['training_state'],payload)

    # weight_files 只允许解析到 artifact_dir 内，禁止绝对路径和 .. 路径逃逸。
    weight_files = _resolve_manifest_weight_files(artifact_dir, payload["weight_files"])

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
        verified=bool(payload.get("verified", False)) and _verify_weight_file_set(artifact_dir, weight_files),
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

    # 已落盘 manifest 必须同时带 verified 标记并通过加载阶段的 index/header 校验。
    if require_manifest_verified:
        return metadata.verified

    # manifest 首次写入 verified=False 时，直接校验刚写完的 HF index/shard 集合。
    return _verify_weight_file_set(metadata.artifact_dir, metadata.weight_files)


def find_latest_inference_checkpoint(output_dir: str | Path) -> ProductionCheckpointMetadata | None:
    """Inference does not resume a training cursor. Global steps span data phases."""
    candidates = []
    for manifest in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        if manifest.parent.name.startswith("."):
            continue
        try:
            model = load_inference_checkpoint(manifest.parent)
        except (OSError, ValueError, TypeError, KeyError, SafetensorError):
            continue
        candidates.append(model)
    return max(candidates, key=lambda m: (m.global_step, m.created_unix, str(m.artifact_dir)), default=None)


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
        if artifact_dir.name.startswith("."):
            continue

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
    # Local epoch/sample counters restart in a new confirmed data stage. Only
    # authenticated ancestry may dominate an older stage; unrelated runs keep
    # their conservative old ordering and are rejected by output validation.
    frontier=[candidate for candidate in candidates if not any(
        other is not candidate and data_phase_receipt_proves_source(other,candidate)
        for other in candidates)]
    return sorted(frontier, key=_production_checkpoint_progress_key)[-1]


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
    # manifest v2 已强制包含非负 current_epoch_step，可直接用于 checkpoint 进度排序。
    return int(metadata.training_state["current_epoch_step"])


def checkpoint_run_identity(metadata: ProductionCheckpointMetadata) -> tuple | None:
    """A conservative identity for pruning, never inferred from directory names."""
    state = metadata.training_state
    try:
        budget_kind = checkpoint_context_budget_kind(state)
    except (TypeError, ValueError):
        return None
    if has_sample_progress_fields(state) and not is_sample_cursor_state(state):
        return None
    if is_sample_cursor_state(state):
        try:
            sample_progress_from_state(state, completed_epochs=metadata.completed_epochs, global_step=metadata.global_step)
        except (KeyError, TypeError, ValueError):
            return None
        if state.get("gradient_window_complete") is not True:
            return None
        current_contract = "sample_contract" in state
        if current_contract:
            try:
                validate_sample_contract(state["sample_contract"])
            except (TypeError, ValueError):
                return None
            if budget_kind != HISTORY_PREFIX:
                return None
            fields = ("epoch_sample_count",)
        else:
            # Retired fields are only read to prove old source/ownership receipts;
            # they are not a selectable live sampling implementation.
            fields = (("epoch_sample_count", "supervision_policy", "history_turn_sample_ratio")
                      if budget_kind == HISTORY_PREFIX else
                      ("epoch_sample_count", "max_context_tokens", "supervision_policy", "history_turn_sample_ratio"))
        if (not state.get("sample_fingerprint") or not state.get("training_run_id")
                or not isinstance(state.get("lora_recipe"), dict)
                or any(name not in state for name in fields)):
            return None
        data_phase_identity = (() if not state.get("dataset_start_global_step", 0) else (
            "data_phase", state["dataset_start_global_step"], state["data_phase_id"],
            tuple(item["receipt_sha256"] for item in state["data_phase_receipts"]),
        ))
        if budget_kind == HISTORY_PREFIX:
            kind = "decision_spans" if current_contract else "history_prefix"
            contract_identity = ((json.dumps(state["sample_contract"], sort_keys=True),) if current_contract else ())
            return (kind, state["training_run_id"], state["ordered_data_fingerprint"],
                    state["input_plan_fingerprint"], state["sample_fingerprint"], state["max_history_prefix_tokens"],
                    json.dumps(state["lora_recipe"], sort_keys=True), *(state[name] for name in fields),
                    *contract_identity, *data_phase_identity)
        return ("sample_cursor", state["training_run_id"], state["sample_fingerprint"],
                json.dumps(state["lora_recipe"], sort_keys=True), *(state[name] for name in fields), *data_phase_identity)
    fingerprint = state.get("dataset_fingerprint")
    recipe = state.get("lora_recipe")
    if not fingerprint or not isinstance(recipe, dict):
        return None
    fields = ("epoch_steps_at_save", "micro_batch_size", "max_context_tokens",
              "supervision_policy", "history_turn_sample_ratio", "gradient_accumulation_steps")
    if any(name not in state for name in fields):
        return None
    return (state.get("training_run_id"), str(fingerprint),
            json.dumps(recipe, sort_keys=True), *(state[name] for name in fields))


def same_checkpoint_trajectory(left: ProductionCheckpointMetadata, right: ProductionCheckpointMetadata) -> bool:
    """Schedule changes are safe only with content identity or a verified legacy receipt."""
    identity = checkpoint_run_identity(left)
    if identity is not None and identity == checkpoint_run_identity(right):
        return True
    if identity is None or checkpoint_run_identity(right) is None:
        return False
    if data_phase_receipt_proves_source(left,right) or data_phase_receipt_proves_source(right,left):
        return True
    if (left.training_state.get("training_run_id") != right.training_state.get("training_run_id")
            or left.training_state.get("dataset_start_global_step", 0) != right.training_state.get("dataset_start_global_step", 0)):
        return False
    if plan_receipt_proves_source(left, right) or plan_receipt_proves_source(right, left):
        return True
    if (left.training_state.get("sample_contract") != right.training_state.get("sample_contract")):
        # Retired budget/coordinate receipts never authorize a changed action clock.
        return False
    # Dataset-stage ancestry alone never grants pruning permission; the exact
    # same-data run/origin above and an explicit plan receipt are required.
    if is_sample_cursor_state(left.training_state) == is_sample_cursor_state(right.training_state):
        return False
    current, legacy = (left, right) if is_sample_cursor_state(left.training_state) else (right, left)
    try:
        progress = sample_progress_from_state(current.training_state,
            completed_epochs=current.completed_epochs, global_step=current.global_step)
        signature = legacy_progress_signature(legacy.training_state,
            completed_epochs=legacy.completed_epochs, global_step=legacy.global_step)
    except (KeyError, TypeError, ValueError):
        return False
    receipts = current.training_state.get("legacy_resume_receipts", ())
    if not isinstance(receipts, (list, tuple)):
        return False
    return any(isinstance(receipt, dict)
               and receipt.get("legacy_source_signature") == signature
               and receipt.get("training_run_id") == current.training_state.get("training_run_id")
               and receipt.get("sample_fingerprint") == progress.sample_fingerprint
               and receipt.get("epoch_sample_count") == progress.epoch_sample_count
               and type(receipt.get("sample_cursor")) is int
               and 0 <= receipt["sample_cursor"] <= progress.sample_cursor
               and receipt.get("global_step") == legacy.global_step <= current.global_step
               and (receipt["sample_cursor"] == progress.sample_cursor if legacy.global_step == current.global_step
                    else receipt["sample_cursor"] < progress.sample_cursor)
               for receipt in receipts)


def build_same_output_data_phase_proof(source: ProductionCheckpointMetadata, *, output_dir: str | Path) -> dict[str, Any]:
    """Capture only exact verified checkpoints already owned by this history.

    This reads metadata/headers only and never prunes or writes a directory.
    The caller must hold the production output lock before confirming reuse.
    """
    output=Path(output_dir).resolve()
    if (source.artifact_dir.resolve().parent!=output
            or not is_production_checkpoint_metadata_verified(source)
            or checkpoint_run_identity(source) is None):
        raise RuntimeError("same-output restart requires its verified owned source")
    validate_training_output_run(output,resume=source)
    latest=find_latest_verified_production_checkpoint(output)
    if latest is None or latest.artifact_dir.resolve()!=source.artifact_dir.resolve():
        raise RuntimeError("same-output restart source is not the latest verified checkpoint")
    anchors=[]
    for manifest in sorted(output.glob("*/guipilot_production_manifest.json")):
        if manifest.parent.name.startswith("."):
            continue
        old=load_production_checkpoint_manifest(manifest.parent)
        if not is_production_checkpoint_metadata_verified(old) or not same_checkpoint_trajectory(source,old):
            raise RuntimeError("same-output restart contains a foreign or unverified checkpoint")
        if old.global_step>source.global_step:
            raise RuntimeError("same-output restart contains a newer checkpoint")
        anchors.append(dict(artifact_name=old.artifact_dir.name,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            checkpoint_signature=context_source_signature(old),global_step=old.global_step))
    body=dict(kind=SAME_OUTPUT_PHASE_PROOF,output_dir=str(output),source_artifact_name=source.artifact_dir.name,
        owned_checkpoints=anchors)
    proof={**body,"proof_sha256":hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":"),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()}
    return validate_same_output_data_phase_proof(proof,
        source_manifest_sha256=hashlib.sha256(source.manifest_path.read_bytes()).hexdigest(),source_global_step=source.global_step)


def data_phase_receipt_proves_source(descendant: ProductionCheckpointMetadata, source: ProductionCheckpointMetadata, *,
        allow_pruned_source: bool = False) -> bool:
    """Directional same-root ancestry, never a shared sample hash shortcut.

    GUI rebinding may use a previously verified cached source after its whole
    directory was pruned. Deletion/validation callers use the strict default.
    """
    try:
        # Most calls concern ordinary same-stage checkpoints. Reject those
        # before opening any large shard even in a future stage-aware output.
        if source.global_step>descendant.global_step:
            return False
        state=descendant.training_state
        possible=[receipt for receipt in state.get("data_phase_receipts",())
            if isinstance(receipt,dict) and receipt.get("version")==3
            and isinstance(receipt.get("same_output_restart"),dict)
            and any(isinstance(anchor,dict) and anchor.get("artifact_name")==source.artifact_dir.name
                and anchor.get("global_step")==source.global_step
                for anchor in receipt["same_output_restart"].get("owned_checkpoints",()))]
        if not possible:
            return False
        if (not is_production_checkpoint_metadata_verified(descendant) or not source.verified
                or checkpoint_run_identity(descendant) is None or checkpoint_run_identity(source) is None):
            return False
        root=descendant.artifact_dir.resolve().parent
        if source.artifact_dir.resolve().parent!=root:
            return False
        exists=source.artifact_dir.exists()
        if exists and not is_production_checkpoint_metadata_verified(source):
            return False
        if not exists and not allow_pruned_source:
            return False
        receipts=validate_data_phase_receipts(descendant.training_state,global_step=descendant.global_step,
            completed_epochs=descendant.completed_epochs)
        signature=context_source_signature(source)
        for receipt in receipts:
            if receipt["version"]!=3 or descendant.global_step<receipt["source"]["global_step"]:
                continue
            proof=receipt["same_output_restart"]
            if Path(proof["output_dir"]).resolve()!=root:
                continue
            for anchor in proof["owned_checkpoints"]:
                if (anchor["artifact_name"]==source.artifact_dir.name and anchor["global_step"]==source.global_step
                        and anchor["checkpoint_signature"]==signature):
                    if exists:
                        return source.manifest_path.is_file() and hashlib.sha256(
                            source.manifest_path.read_bytes()).hexdigest()==anchor["manifest_sha256"]
                    return bool(allow_pruned_source)
    except (OSError,AttributeError,KeyError,TypeError,ValueError):
        return False
    return False


def validate_training_output_run(
        output_dir: str | Path,
        *,
        resume: ProductionCheckpointMetadata | None,
) -> None:
    """Refuse fresh or older/different runs in an occupied checkpoint directory."""
    output = Path(output_dir).resolve()
    if (output / "guipilot_production_manifest.json").exists() or (output / "session.json").exists():
        raise RuntimeError("训练输出必须是独立目录，不能是模型检查点或录制素材目录")
    if output.is_dir():
        for child in output.iterdir():
            if (child.is_dir() and child.name.startswith(("step-", "epoch-", "production-"))
                    and any(child.iterdir()) and not (child/"guipilot_production_manifest.json").is_file()):
                raise RuntimeError("输出目录包含不完整检查点，请先检查或选择独立输出目录")
    for manifest in output.glob("*/guipilot_production_manifest.json"):
        if manifest.parent.name.startswith("."):
            continue
        if resume is None:
            raise RuntimeError("输出目录已有训练检查点；请使用继续训练或选择新的输出目录，不能从基座覆盖已有运行")
        existing = load_production_checkpoint_manifest(manifest.parent)
        if not is_production_checkpoint_metadata_verified(existing):
            raise RuntimeError("输出目录包含未通过校验的检查点，请先检查或选择独立输出目录")
        if existing.artifact_dir.resolve() == resume.artifact_dir.resolve():
            continue
        if not same_checkpoint_trajectory(resume, existing):
            raise RuntimeError("输出目录包含其它运行/数据或LoRA配方的检查点，请选择独立输出目录")
        older_stage=data_phase_receipt_proves_source(resume,existing)
        if existing.global_step > resume.global_step or (not older_stage and existing.completed_epochs > resume.completed_epochs):
            raise RuntimeError("输出目录已有更高进度检查点，请选择最新检查点继续训练")
        if (not older_stage and is_sample_cursor_state(existing.training_state) and is_sample_cursor_state(resume.training_state)
                and existing.training_state["sample_cursor"] > resume.training_state["sample_cursor"]):
            raise RuntimeError("输出目录已有更高样本进度检查点，请选择最新检查点继续训练")


def prune_previous_verified_epoch_checkpoints(output_dir: str | Path, *, keep: ProductionCheckpointMetadata,
        protected_artifact_dirs: Iterable[str | Path] = ()) -> tuple[
    Path, ...]:
    # resolved_output 是允许删除的根目录。
    resolved_output = Path(output_dir).resolve()
    # keep_dir 是必须保留的 artifact 目录。
    keep_dir = keep.artifact_dir.resolve()
    protected_dirs = {Path(path).resolve() for path in protected_artifact_dirs}
    keep_identity = checkpoint_run_identity(keep)
    if keep_identity is None or not is_production_checkpoint_metadata_verified(keep):
        return ()
    # removed 收集被删除目录。
    removed: list[Path] = []
    # 遍历输出目录下所有生产 manifest。
    for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在目录，生产 checkpoint API 只接收目录。
        artifact_dir = manifest_path.parent
        if artifact_dir.name.startswith("."):
            continue
        if artifact_dir.resolve() in protected_dirs:
            continue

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
        old_progress = (metadata.completed_epochs, _metadata_current_epoch_step(metadata), metadata.global_step)
        keep_progress = (keep.completed_epochs, _metadata_current_epoch_step(keep), keep.global_step)
        older_stage=data_phase_receipt_proves_source(keep,metadata)
        if ((not older_stage and old_progress >= keep_progress) or metadata.global_step > keep.global_step
                or older_stage and metadata.global_step == keep.global_step
                or not same_checkpoint_trajectory(metadata, keep)):
            continue
        if (not older_stage and is_sample_cursor_state(metadata.training_state) and is_sample_cursor_state(keep.training_state)
                and metadata.training_state["sample_cursor"] >= keep.training_state["sample_cursor"]):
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


def prune_previous_verified_step_checkpoints(
        output_dir: str | Path, *, keep: ProductionCheckpointMetadata,
        protected_artifact_dirs: Iterable[str | Path] = (),
) -> tuple[
    Path, ...]:
    # resolved_output 是允许删除的根目录。
    resolved_output = Path(output_dir).resolve()
    # keep_dir 是必须保留的 step artifact。
    keep_dir = keep.artifact_dir.resolve()
    # A live resumed job still reads config/tokenizer/manifest metadata from
    # its input Artifact at every later save. Protect that exact directory
    # until the caller confirms the whole training run completed normally.
    protected_dirs = {Path(path).resolve() for path in protected_artifact_dirs}
    keep_identity = checkpoint_run_identity(keep)
    if keep_identity is None or not is_production_checkpoint_metadata_verified(keep):
        return ()
    # removed 收集被删除目录。
    removed: list[Path] = []
    # 遍历输出目录下所有生产 manifest。
    for manifest_path in Path(output_dir).glob("*/guipilot_production_manifest.json"):
        # artifact_dir 是 manifest 所在目录，生产 checkpoint API 只接收目录。
        artifact_dir = manifest_path.parent
        if artifact_dir.name.startswith("."):
            continue

        if artifact_dir.resolve() in protected_dirs:
            continue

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
        # A higher/equal step or a different/unknown run is never disposable.
        older_stage=data_phase_receipt_proves_source(keep,metadata)
        if (metadata.global_step >= keep.global_step
                or not older_stage and metadata.completed_epochs > keep.completed_epochs
                or not same_checkpoint_trajectory(metadata, keep)):
            continue
        if (not older_stage and is_sample_cursor_state(metadata.training_state) and is_sample_cursor_state(keep.training_state)
                and metadata.training_state["sample_cursor"] >= keep.training_state["sample_cursor"]):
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


def _load_manifest_payload(manifest_path: Path, *, for_training: bool = True) -> dict[str, Any]:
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

    # 只有续训会消费游标、损失配置和动作协议。推理仍检查模型结构和权重。
    if not isinstance(payload.get("training_state"), dict):
        raise ValueError(f"{manifest_path}: training_state must be an object")
    if for_training:
        _validate_training_state(payload["training_state"], context=f"{manifest_path}: training_state")
        if is_sample_cursor_state(payload["training_state"]):
            sample_progress_from_state(payload["training_state"],
                completed_epochs=payload["completed_epochs"], global_step=payload["global_step"])

    # tokenizer metadata 必须保持对象结构，避免加载后 dict(...) 产生歧义。
    if not isinstance(payload.get("tokenizer"), dict):
        raise ValueError(f"{manifest_path}: tokenizer must be an object")

    # 返回校验后的 payload。
    return payload


def checkpoint_action_protocol(state: Mapping[str, Any]):
    """Saved prompt protocol only; absent metadata is reproducible legacy, not current.

    This metadata path must never build the current schema or import models.
    """
    def decode(value):
        if value is None:
            return None
        from guipilot.action_protocol import ActionProtocol
        return ActionProtocol.from_dict(value)

    protocol = decode(state.get("action_protocol"))
    phase = state.get("training_phase")
    settings = phase.get("phase_config") if isinstance(phase, dict) else None
    phase_protocol = decode(settings.get("action_protocol") if isinstance(settings, dict) else None)
    saved_payload = None if protocol is None else protocol.to_dict()
    phase_payload = None if phase_protocol is None else phase_protocol.to_dict()
    if saved_payload != phase_payload:
        raise ValueError("checkpoint action_protocol disagrees with its training phase")
    return protocol


def _validate_action_protocol_model_config(artifact_dir: Path, state: Mapping[str, Any]) -> None:
    protocol = checkpoint_action_protocol(state)
    path = artifact_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    training = config.get("guipilot_training", {})
    if not isinstance(training, dict):
        raise ValueError("model config guipilot_training must be an object")
    saved_contract = state.get("sample_contract")
    model_contract = training.get("sample_contract")
    if any(isinstance(c, Mapping) and "prediction_window_ms" in c for c in (saved_contract, model_contract)):
        if saved_contract != model_contract or protocol is None:
            raise ValueError("model config and checkpoint prediction window or action protocol disagree")
        if state.get("action_representation") != "native_text_v1" or training.get("action_representation") != "native_text_v1":
            raise ValueError("prediction window checkpoints require the native tokenizer")
    raw = training.get("action_protocol")
    if raw is not None:
        from guipilot.action_protocol import ActionProtocol
        raw = ActionProtocol.from_dict(raw).to_dict()
    if raw != (None if protocol is None else protocol.to_dict()):
        raise ValueError("model config and checkpoint action_protocol disagree")
    if protocol is not None:
        from guipilot.action_representation import NATIVE_TEXT_V1,saved_action_representation
        schema = training.get('semantic_action_schema' if saved_action_representation(training)==NATIVE_TEXT_V1 else "token_schema")
        if not isinstance(schema, dict) or not schema:
            raise ValueError("action_protocol requires the model's saved token_schema")
        schema_sha = hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        if schema_sha != protocol.gui_token_schema_sha256:
            raise ValueError("action_protocol GUI schema hash disagrees with model token_schema")


def load_checkpoint_action_protocol(model_dir: str | Path):
    """Header/metadata-only saved descriptor reader, never a current-protocol upgrade."""
    artifact = load_production_checkpoint_manifest(model_dir)
    if not artifact.verified:
        raise ValueError("action protocol requires a verified complete checkpoint")
    return checkpoint_action_protocol(artifact.training_state)


def checkpoint_training_mode(state: Mapping[str, Any]) -> str:
    mode = normalize_training_mode(state.get("training_mode", JOINT))
    phase = state.get("training_phase")
    settings = phase.get("phase_config") if isinstance(phase, dict) else None
    if isinstance(settings, dict) and "training_mode" in settings and settings["training_mode"] != mode:
        raise ValueError("checkpoint training_mode disagrees with its training phase")
    contract = state.get("sample_contract")
    if isinstance(contract, dict) and "training_mode" in contract and contract["training_mode"] != mode:
        raise ValueError("checkpoint training_mode disagrees with its sample contract")
    return mode


def _validate_training_mode_model_config(artifact_dir: Path, state: Mapping[str, Any]) -> None:
    mode = checkpoint_training_mode(state)
    path = artifact_dir / "config.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if "training_mode" not in state:
        # Legacy saved state has joint semantics; absence of an old config is
        # not an implicit request to switch it to the fresh action-only default.
        training = payload.get("guipilot_training", {})
        if isinstance(training, dict) and "training_mode" in training and training["training_mode"] != mode:
            raise ValueError("legacy checkpoint and model training_mode disagree")
        return
    if resolve_saved_training_mode(payload) != mode:
        raise ValueError("model config and checkpoint training_mode disagree")
    training = payload.get("guipilot_training", {})
    options = training.get("training_options", {})
    if not isinstance(options, dict) or options.get("training_mode") != mode:
        raise ValueError("model training options and checkpoint training_mode disagree")


def checkpoint_supervision_scope(state: Mapping[str, Any]) -> str:
    from guipilot.supervision_scope import saved_supervision_scope, MOUSE_COORDINATES_ONLY
    scope=saved_supervision_scope(state)
    phase=state.get("training_phase")
    settings=phase.get("phase_config") if isinstance(phase,dict) else None
    if isinstance(settings,dict) and any(key in settings for key in ("supervision_scope","train_start_tokens")):
        try:
            phase_scope=saved_supervision_scope(settings)
        except ValueError as error:
            raise ValueError("checkpoint supervision policy disagrees with its training phase") from error
        if phase_scope!=scope:
            raise ValueError("checkpoint supervision_scope disagrees with its training phase")
    if "supervision_scope" in state and "action_protocol" in state:
        from guipilot.action_protocol import has_full_mouse_coordinate_protocol
        protocol=checkpoint_action_protocol(state)
        from guipilot.action_representation import NATIVE_TEXT_V1,saved_action_representation
        expected_full=scope==MOUSE_COORDINATES_ONLY and saved_action_representation(state)!=NATIVE_TEXT_V1
        if has_full_mouse_coordinate_protocol(protocol)!=expected_full:
            raise ValueError("checkpoint supervision_scope and saved coordinate prompt disagree")
    return scope


def _validate_native_vocabulary_model_config(root: Path,state: Mapping[str,Any],artifact_payload=None) -> None:
    from guipilot.action_representation import NATIVE_TEXT_V1,saved_action_representation
    config_path=root/'config.json'
    payload=json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
    training=payload.get('guipilot_training',{})
    representation=saved_action_representation(state)
    if saved_action_representation(training)!=representation:
        raise ValueError('Checkpoint and model action representations disagree')
    if representation!=NATIVE_TEXT_V1:
        return
    saved_phase=state.get('training_phase')
    phase=saved_phase.get('phase_config',{}) if isinstance(saved_phase,dict) else {}
    if phase.get('action_representation',NATIVE_TEXT_V1)!=NATIVE_TEXT_V1:
        raise ValueError('Native checkpoint and training phase action representations differ')
    vocab=state.get('native_vocab_size')
    text=payload.get('text_config',payload)
    if (type(vocab) is not int or vocab<=0 or training.get('native_vocab_size')!=vocab
            or text.get('vocab_size')!=vocab or payload.get('vocab_size',vocab)!=vocab
            or training.get('input_embedding',{}).get('kind')!='native_frozen'
            or training.get('input_embedding',{}).get('base_vocab_size')!=vocab
            or training.get('input_embedding',{}).get('initialization')!={'kind':'native_frozen','vocab_size':vocab}
            or training.get('output_head',{}).get('kind')!='native_frozen'
            or training.get('output_head',{}).get('vocab_size')!=vocab
            or training.get('training_options',{}).get('action_representation')!=NATIVE_TEXT_V1):
        raise ValueError('Native checkpoint lost its original frozen vocabulary declaration')
    if artifact_payload is not None and (artifact_payload.get('final_vocab_size')!=vocab
            or artifact_payload.get('embedding_rows')!=vocab or artifact_payload.get('lm_head_rows')!=vocab
            or artifact_payload.get('tokenizer',{}).get('final_vocab_size')!=vocab
            or type(artifact_payload.get('tokenizer',{}).get('tokenizer_vocab_size')) is not int
            or not 0<artifact_payload['tokenizer']['tokenizer_vocab_size']<=vocab):
        raise ValueError('Native checkpoint/tokenizer declares an expanded or inconsistent vocabulary')
    index=json.loads((root/'model.safetensors.index.json').read_text(encoding='utf-8'))
    mapping=index.get('weight_map',{})
    if any(name.endswith(('.embed_tokens.trainable_rows','lm_head.trainable_rows','lm_head.lora_a','lm_head.lora_b')) for name in mapping):
        raise ValueError('Native checkpoint cannot contain added vocabulary rows or output adapters')
    shapes=[]
    for alternatives in (('model.language_model.embed_tokens.weight','qwen.model.language_model.embed_tokens.weight'),
                         ('lm_head.weight','qwen.lm_head.weight')):
        names=[name for name in alternatives if name in mapping]
        if len(names)!=1:
            raise ValueError('Native checkpoint must own exactly one original input and output matrix')
        shard=(root/mapping[names[0]]).resolve()
        if not shard.is_relative_to(root.resolve()):
            raise ValueError('Native vocabulary shard escaped its model directory')
        with safe_open(shard,framework='numpy') as handle:
            shapes.append(tuple(handle.get_slice(names[0]).get_shape()))
    if shapes[0]!=shapes[1] or len(shapes[0])!=2 or shapes[0][0]!=vocab:
        raise ValueError('Native checkpoint vocabulary weight shapes differ from the original config')


def checkpoint_loss_objective(state: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Decode authoritative loss metadata; old artifacts mean uniform, never inverse."""
    kind = state.get("loss_weighting", "uniform")
    if kind not in ("uniform", "inverse_frequency"):
        raise ValueError("checkpoint loss_weighting must be uniform or inverse_frequency")
    scope=checkpoint_supervision_scope(state)
    from guipilot.training.token_loss_policy import loss_mask_policy_for_scope
    if "loss_mask_policy" in state:
        if state["loss_mask_policy"] != loss_mask_policy_for_scope(scope):
            raise ValueError("checkpoint has an unsupported loss_mask_policy")
    objective = state.get("loss_objective")
    if kind == "uniform":
        if objective is not None:
            raise ValueError("uniform loss cannot contain an inverse-frequency loss_objective")
    else:
        from guipilot.training.token_loss_policy import TokenLossPolicy
        if not isinstance(objective, dict):
            raise ValueError("inverse_frequency checkpoint requires its complete loss_objective")
        policy = TokenLossPolicy.from_dict(objective)
        if policy.supervision_scope != scope:
            raise ValueError("loss_objective disagrees with checkpoint supervision_scope")
        objective = policy.to_dict()
        if objective.get("train_start_tokens") != state.get("train_start_tokens", True):
            raise ValueError("loss_objective disagrees with checkpoint start-token mask policy")
        if ("ordered_data_fingerprint" in state
                and objective.get("ordered_data_fingerprint") != state["ordered_data_fingerprint"]):
            raise ValueError("loss_objective disagrees with checkpoint ordered-data identity")
    phase = state.get("training_phase")
    settings = phase.get("phase_config") if isinstance(phase, dict) else None
    if isinstance(settings, dict):
        if "loss_weighting" in settings and settings["loss_weighting"] != kind:
            raise ValueError("checkpoint loss_weighting disagrees with its training phase")
        if "loss_objective_checksum" in settings and settings["loss_objective_checksum"] != (
                None if objective is None else objective["checksum"]):
            raise ValueError("checkpoint loss_objective disagrees with its training phase")
        if (objective is not None and "loss_mask_policy" in settings
                and settings["loss_mask_policy"] != objective.get("mask_policy")):
            raise ValueError("checkpoint loss mask policy disagrees with its training phase")
        if ("loss_mask_policy" in state and "loss_mask_policy" in settings
                and settings["loss_mask_policy"] != state["loss_mask_policy"]):
            raise ValueError("checkpoint loss mask policy disagrees with its training phase")
    if objective is not None and "loss_mask_policy" in state and state["loss_mask_policy"] != objective.get("mask_policy"):
        raise ValueError("loss_objective disagrees with checkpoint mask policy")
    return kind, objective


def _validate_loss_objective_model_config(artifact_dir: Path, state: Mapping[str, Any]) -> None:
    # New saves carry the same table in both model export and training state.
    # Historical uniform checkpoints did not carry this field and remain readable.
    if "loss_objective" not in state:
        return
    kind, objective = checkpoint_loss_objective(state)
    config_path = artifact_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    training = config.get("guipilot_training")
    if (not isinstance(training, dict) or training.get("loss_weighting") != kind
            or "loss_objective" not in training or training["loss_objective"] != objective):
        raise ValueError("model config and checkpoint loss_objective disagree")
    if "loss_mask_policy" in state and training.get("loss_mask_policy") != state["loss_mask_policy"]:
        raise ValueError("model config and checkpoint loss mask policy disagree")
    if "supervision_scope" in state and training.get("supervision_scope") != checkpoint_supervision_scope(state):
        raise ValueError("model config and checkpoint supervision_scope disagree")
    options = training.get("training_options")
    if not isinstance(options, dict) or options.get("loss_weighting") != kind:
        raise ValueError("model training options and checkpoint loss_weighting disagree")
    if "supervision_scope" in state and options.get("supervision_scope") != state["supervision_scope"]:
        raise ValueError("model training options and checkpoint supervision_scope disagree")


def _validate_training_state(training_state: Any, *, context: str) -> None:
    # v2 训练状态必须是 JSON object，且明确记录 epoch 内 step。
    if not isinstance(training_state, dict):
        raise ValueError(f"{context} must be an object")
    checkpoint_loss_objective(training_state)
    if training_state.get("supervision_scope") == "mouse_coordinates_only" and "action_protocol" not in training_state:
        raise ValueError("coordinate supervision checkpoint requires its frozen action protocol")
    checkpoint_action_protocol(training_state)
    checkpoint_training_mode(training_state)
    if "sample_contract" in training_state:
        validate_sample_contract(training_state["sample_contract"])
        phase = training_state.get("training_phase")
        settings = phase.get("phase_config") if isinstance(phase, dict) else None
        if isinstance(settings, dict) and "sample_contract" in settings:
            validate_sample_contract(settings["sample_contract"])
            if settings["sample_contract"] != training_state["sample_contract"]:
                raise ValueError("sample_contract disagrees with the training phase")
        for retired in ("supervision_policy", "history_turn_sample_ratio"):
            if retired in training_state:
                raise ValueError(f"{context} current sample contract cannot retain retired option {retired}")
    if has_context_budget_fields(training_state):
        checkpoint_context_budget_kind(training_state)
        if not is_sample_cursor_state(training_state):
            raise ValueError(f"{context} history budget requires explicit sample-cursor progress")
    if has_sample_progress_fields(training_state):
        sample_progress_from_state(training_state,
            completed_epochs=training_state.get("completed_epochs"), global_step=training_state.get("global_step"))
        if training_state.get("gradient_window_complete") is not True:
            raise ValueError(f"{context} requires a completed gradient window")
        optimizer_step = training_state.get("optimizer_step")
        if type(optimizer_step) is not int or not 0 <= optimizer_step <= training_state["global_step"]:
            raise ValueError(f"{context}.optimizer_step must be a valid independent Adam count")
        if "optimizer_origin_global_step" in training_state or "optimizer_origin_step" in training_state:
            origin, count = training_state.get("optimizer_origin_global_step"), training_state.get("optimizer_origin_step")
            if (type(origin) is not int or type(count) is not int or not 0 <= origin <= training_state["global_step"]
                    or not 0 <= count <= optimizer_step <= count + training_state["global_step"] - origin):
                raise ValueError(f"{context} optimizer origin and independent Adam progress disagree")
    if "current_epoch_step" not in training_state:
        raise ValueError(f"{context} must contain current_epoch_step")

    # current_epoch_step 必须是可精确解释的非负整数。
    try:
        current_epoch_step = int(training_state["current_epoch_step"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}.current_epoch_step must be an integer") from exc
    if current_epoch_step < 0:
        raise ValueError(f"{context}.current_epoch_step cannot be negative")


def _resolve_manifest_weight_files(
        artifact_dir: Path,
        weight_files: Iterable[Any],
) -> tuple[Path, ...]:
    # artifact_root 是路径边界检查使用的绝对目录。
    artifact_root = artifact_dir.resolve()
    resolved_files: list[Path] = []
    seen: set[Path] = set()

    for item in weight_files:
        # manifest 只保存可迁移的相对路径，不接受空值或绝对路径。
        raw_path = Path(str(item))
        if not str(item) or raw_path.is_absolute():
            raise ValueError(f"manifest weight file must be a relative path: {item!r}")

        # resolve 后必须仍位于 artifact 根目录内，阻止 .. 穿越。
        resolved_path = (artifact_root / raw_path).resolve()
        try:
            resolved_path.relative_to(artifact_root)
        except ValueError as exc:
            raise ValueError(f"manifest weight file escapes artifact directory: {item!r}") from exc
        if resolved_path in seen:
            raise ValueError(f"manifest contains duplicate weight file: {item!r}")

        seen.add(resolved_path)
        resolved_files.append(resolved_path)

    return tuple(resolved_files)


def _verify_weight_file_set(artifact_dir: Path, weight_files: Iterable[Path]) -> bool:
    # 生产模型必须由 model.safetensors.index.json 和其引用的 shard 构成；optimizer index 可并列存在。
    files = tuple(Path(path).resolve() for path in weight_files)
    if not files:
        return False

    artifact_root = artifact_dir.resolve()
    listed_files = set(files)
    index_files = tuple(path for path in files if path.name.endswith(".safetensors.index.json"))
    shard_files = {path for path in files if path.suffix == ".safetensors"}
    if artifact_root / "model.safetensors.index.json" not in listed_files:
        return False
    if len(index_files) + len(shard_files) != len(files):
        return False

    # expected_names_by_shard 来自全部 index，用于校验 shard header 没有缺项或额外 tensor。
    expected_names_by_shard: dict[Path, set[str]] = {}
    try:
        for index_path in index_files:
            if not index_path.is_file():
                return False

            index_payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_payload.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False

            for tensor_name, raw_shard_name in weight_map.items():
                if not isinstance(tensor_name, str) or not tensor_name:
                    return False

                # index 内的 shard 路径也必须保持在 artifact 目录，并且显式列入 manifest。
                shard_path = _resolve_manifest_weight_files(artifact_root, (raw_shard_name,))[0]
                if shard_path not in shard_files:
                    return False
                expected_names_by_shard.setdefault(shard_path, set()).add(tensor_name)

        # manifest 不允许列出没有被任何 index 引用的孤立 shard。
        if set(expected_names_by_shard) != shard_files:
            return False

        for shard_path, expected_names in expected_names_by_shard.items():
            if not shard_path.is_file():
                return False

            # Header-only validation needs no Torch tensors. The pt framework
            # imports Torch even for get_slice; np keeps GUI metadata lookups
            # free of Torch/model/CUDA imports. No array/tensor is materialized.
            with safe_open(str(shard_path), framework="np") as handle:
                if set(handle.keys()) != expected_names:
                    return False
                for tensor_name in expected_names:
                    tensor_slice = handle.get_slice(tensor_name)
                    tensor_slice.get_shape()
                    tensor_slice.get_dtype()
    except (OSError, UnicodeError, TypeError, ValueError, SafetensorError):
        return False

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
