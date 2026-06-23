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

# DTYPE_BYTES 把 safetensors dtype 字符串映射为单元素字节数。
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

# TORCH_DTYPE_BY_SAFE_DTYPE 把 safetensors dtype 字符串映射为 torch.dtype。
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
    # name 是 safetensors index 中的原始权重名。
    name: str

    # shard_file 是该 tensor 所在分片文件名。
    shard_file: str

    # shape 是 tensor 形状。
    shape: tuple[int, ...]

    # dtype 是 safetensors dtype 字符串。
    dtype: str

    # numel 是 tensor 元素数。
    numel: int

    # layer_index 是 Qwen decoder layer 下标；非主干参数为 None。
    layer_index: int | None

    # is_qat_target 标记该 tensor 是否是 routed expert QAT 目标。
    is_qat_target: bool

    @property
    def is_backbone(self) -> bool:
        # 有 layer_index 即认为属于 Qwen decoder 主干。
        return self.layer_index is not None

    @property
    def byte_size(self) -> int:
        # byte_size 用 safetensors dtype 估算原始 checkpoint 体积。
        return self.numel * DTYPE_BYTES.get(self.dtype, 0)

    def model_parameter_name(self, *, prefix: str = "qwen.") -> str:
        # 简单 prefix 映射，保留给旧调用方。
        return f"{prefix}{self.name}" if prefix else self.name

    def mapped_model_parameter_name(self, mapping: QwenWeightNameMapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING) -> str:
        # 使用 QwenWeightNameMapping 做完整权重名映射。
        return mapping.model_parameter_name(self.name)


@dataclass(frozen=True, slots=True)
class SafetensorsManifestSummary:
    # tensor_count 是 manifest 中 tensor 总数。
    tensor_count: int

    # shard_count 是 safetensors 分片数量。
    shard_count: int

    # total_params/bytes 是全模型参数和字节估算。
    total_params: int
    total_bytes: int

    # backbone_params 是 Qwen decoder layer 参数元素数。
    backbone_params: int

    # qat_target_* 统计 routed expert QAT 目标。
    qat_target_params: int
    qat_target_tensors: int


@dataclass(frozen=True, slots=True)
class LayerWindowLoadPlan:
    # layer_indices 是本次计划覆盖的 decoder layer 下标。
    layer_indices: tuple[int, ...]

    # tensor_count 是这些 layer 对应的 tensor 数。
    tensor_count: int

    # shard_files 是需要打开的 safetensors 分片集合。
    shard_files: tuple[str, ...]

    # total_params/bytes 是该 layer window 的参数和字节估算。
    total_params: int
    total_bytes: int

    # qat_target_* 是该窗口内 QAT 目标统计。
    qat_target_tensors: int
    qat_target_params: int


class SafetensorsModelManifest:
    def __init__(self, model_path: Path, entries: dict[str, SafetensorsTensorEntry], metadata: dict):
        # model_path 是包含 model.safetensors.index.json 和分片文件的目录。
        self.model_path = model_path

        # entries 按原始 safetensors tensor name 索引。
        self.entries = entries

        # metadata 来自 safetensors index 的 metadata 字段。
        self.metadata = metadata

    @property
    def names(self) -> tuple[str, ...]:
        # names 返回 manifest 中全部 tensor 名。
        return tuple(self.entries.keys())

    @property
    def shard_files(self) -> tuple[str, ...]:
        # shard_files 返回去重并排序后的分片文件列表。
        return tuple(sorted({entry.shard_file for entry in self.entries.values()}))

    def entry(self, name: str) -> SafetensorsTensorEntry:
        # entry 按原始 tensor 名查找 manifest 条目。
        return self.entries[name]

    def entries_for_layers(self, layer_indices: Iterable[int]) -> tuple[SafetensorsTensorEntry, ...]:
        # 按 layer_index 筛选 decoder layer 参数。
        layers = set(layer_indices)
        return tuple(entry for entry in self.entries.values() if entry.layer_index in layers)

    def entries_for_names(self, names: Iterable[str]) -> tuple[SafetensorsTensorEntry, ...]:
        # 按原始 tensor name 顺序提取条目。
        return tuple(self.entries[name] for name in names)

    def entries_by_shard(self, entries: Iterable[SafetensorsTensorEntry] | None = None) -> dict[
        str, list[SafetensorsTensorEntry]]:
        # 将条目按 shard_file 分组，减少重复打开 safetensors 分片。
        grouped: dict[str, list[SafetensorsTensorEntry]] = defaultdict(list)
        for entry in entries if entries is not None else self.entries.values():
            grouped[entry.shard_file].append(entry)
        return dict(grouped)

    def summary(self) -> SafetensorsManifestSummary:
        # 汇总全 manifest 参数量、字节量、主干参数量和 QAT 目标。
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
        # load plan 描述加载一组 Qwen layer 需要的 tensor 和 shard。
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
    # model_path 指向 HuggingFace safetensors 模型目录。
    model_path = Path(model_path)

    # index 文件记录每个 tensor 属于哪个 shard。
    index_path = model_path / "model.safetensors.index.json"
    with index_path.open("r", encoding="utf-8") as f:
        raw_index = json.load(f)

    # weight_map: tensor name -> shard filename。
    weight_map: dict[str, str] = raw_index["weight_map"]
    entries: dict[str, SafetensorsTensorEntry] = {}

    # 先按 shard 分组，后续每个 shard 只打开一次。
    names_by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in weight_map.items():
        names_by_shard[shard].append(name)

    if read_metadata:
        # 读取每个 tensor 的 shape/dtype，但不加载完整 tensor 数据。
        for shard, names in names_by_shard.items():
            with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
                for name in names:
                    tensor_slice = f.get_slice(name)
                    shape = tuple(int(dim) for dim in tensor_slice.get_shape())
                    dtype = str(tensor_slice.get_dtype())
                    entries[name] = _entry_from_parts(name=name, shard=shard, shape=shape, dtype=dtype)
    else:
        # 不读 metadata 时只保留 name/shard，shape/dtype 填占位值。
        for name, shard in weight_map.items():
            entries[name] = _entry_from_parts(name=name, shard=shard, shape=(), dtype="UNKNOWN")

    # entries 按 name 排序，保证 manifest 输出稳定。
    return SafetensorsModelManifest(model_path=model_path, entries=dict(sorted(entries.items())),
                                    metadata=raw_index.get("metadata", {}))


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
    # names 和 layer_indices 是互斥筛选方式。
    if names is not None and layer_indices is not None:
        raise ValueError("Specify either names or layer_indices, not both")

    # 根据传入条件选择要加载的 manifest 条目。
    if names is not None:
        selected = manifest.entries_for_names(names)
    elif layer_indices is not None:
        selected = manifest.entries_for_layers(layer_indices)
    else:
        selected = tuple(manifest.entries.values())

    # specs 先描述最终 CPU bucket store 的参数布局，不保留全量临时 tensor dict。
    specs: dict[str, ParameterSpec] = {}

    # mapping 负责 safetensors 原始名到模型参数名的转换。
    mapping = name_mapping if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)

    # entries_by_model_name 让 bucket loader 可从模型参数名反查原始 safetensors entry。
    entries_by_model_name: dict[str, SafetensorsTensorEntry] = {}
    for entry in selected:
        # model_name 是 CpuMasterParameterStore 内部使用的模型参数名。
        model_name = entry.mapped_model_parameter_name(mapping)
        entries_by_model_name[model_name] = entry
        specs[model_name] = ParameterSpec(
            name=model_name,
            shape=entry.shape,
            dtype=dtype,
            numel=entry.numel,
            layer_index=entry.layer_index,
            pinned=False,
        )

    # pin_backbone_layers 旧参数由后续 bucket 级 pinned plan 统一处理，避免读取阶段制造第二份 pinned 副本。
    del pin_backbone_layers

    def load_tensor(model_name: str) -> torch.Tensor:
        # 每次只读取一个 safetensors tensor，直接写入连续 bucket 后释放临时引用。
        entry = entries_by_model_name[model_name]
        with safe_open(str(manifest.model_path / entry.shard_file), framework="pt", device="cpu") as f:
            return f.get_tensor(entry.name).to(dtype=dtype)

    return CpuMasterParameterStore.from_specs_and_tensor_loader(specs, load_tensor)


def _entry_from_parts(name: str, shard: str, shape: tuple[int, ...], dtype: str) -> SafetensorsTensorEntry:
    # 根据 shape 计算 numel；没有 shape 时表示未读取 metadata。
    numel = 1
    for dim in shape:
        numel *= dim
    if not shape:
        numel = 0

    # 构造单个 manifest entry，同时标记 layer_index 和 QAT 目标。
    return SafetensorsTensorEntry(
        name=name,
        shard_file=shard,
        shape=shape,
        dtype=dtype,
        numel=numel,
        layer_index=parameter_layer_index(name),
        is_qat_target=is_routed_expert_qat_parameter(name),
    )
