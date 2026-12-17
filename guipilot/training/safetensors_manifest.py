from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from collections.abc import Callable, Iterable, Mapping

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

    def mapped_model_parameter_name(
            self,
            mapping: QwenWeightNameMapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING) -> str:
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
        # ------------------------------- 选择并按 Shard 聚合条目 -------------------------------

        # 将条目按 shard_file 分组，减少重复打开 safetensors 分片。
        # entries=None 表示处理完整 manifest；显式传入 iterable 时只对调用方选择的子集分组。

        # grouped 使用 shard 文件名作为 key，并保持输入 iterable 中各 tensor 条目的相对顺序。
        grouped: dict[str, list[SafetensorsTensorEntry]] = defaultdict(list)

        # 对生成器和普通容器采用同一遍历路径，不提前复制完整条目集合。
        for entry in entries if entries is not None else self.entries.values():
            # 同一 shard 内的条目放入同一个列表，后续 loader 可在一次 safe_open 中连续读取。
            grouped[entry.shard_file].append(entry)

        # 返回普通 dict，避免把内部 defaultdict 的隐式建 key 行为暴露给调用方。
        return dict(grouped)

    def summary(self) -> SafetensorsManifestSummary:
        # ------------------------------- 汇总完整 Manifest -------------------------------

        # 汇总全 manifest 参数量、字节量、主干参数量和 QAT 目标。

        # total_params 累加所有 tensor 的元素数量，与 tensor dtype 无关。
        total_params = sum(entry.numel for entry in self.entries.values())

        # total_bytes 按 safetensors 原始 dtype 的单元素字节数估算 checkpoint 数据体积。
        total_bytes = sum(entry.byte_size for entry in self.entries.values())

        # backbone_params 只包含可解析到 decoder layer_index 的主干 tensor 元素数。
        backbone_params = sum(entry.numel for entry in self.entries.values() if entry.is_backbone)

        # qat_entries 只保留 routed expert QAT 目标，供 tensor 数和参数量两项统计复用。
        qat_entries = [entry for entry in self.entries.values() if entry.is_qat_target]

        # 返回不可变摘要；该对象只描述 manifest，不触发任何 shard tensor 数据加载。
        return SafetensorsManifestSummary(
            # tensor_count 是索引中全部唯一 tensor name 的数量。
            tensor_count=len(self.entries),
            # shard_count 是去重后的 safetensors 分片文件数量。
            shard_count=len(self.shard_files),
            # total_params 是完整模型参数元素总数。
            total_params=total_params,
            # total_bytes 是完整模型在源 checkpoint dtype 下的估算字节数。
            total_bytes=total_bytes,
            # backbone_params 是冻结 decoder 主干参数元素数。
            backbone_params=backbone_params,
            # qat_target_params 是全部 QAT 目标 tensor 的元素总数。
            qat_target_params=sum(entry.numel for entry in qat_entries),
            # qat_target_tensors 是 QAT 目标 tensor 数量。
            qat_target_tensors=len(qat_entries),
        )

    def load_plan_for_layers(self, layer_indices: Iterable[int]) -> LayerWindowLoadPlan:
        # ------------------------------- 固化目标 Layer Window -------------------------------

        # load plan 描述加载一组 Qwen layer 需要的 tensor 和 shard。

        # indices 固化一次性 iterable，并保留调用方给出的 layer 顺序用于计划展示和调度检查。
        indices = tuple(layer_indices)

        # entries 按 layer_index 从完整 manifest 中筛选，只包含该窗口实际需要读取的 tensor。
        entries = self.entries_for_layers(indices)

        # qat_entries 是当前 layer window 内 routed expert QAT 后处理需要访问的 tensor 子集。
        qat_entries = [entry for entry in entries if entry.is_qat_target]

        # ------------------------------- 构造 Layer Window 加载计划 -------------------------------

        # 该计划只保存名称路由和规模统计，不打开 shard，也不分配 CPU/GPU 参数 storage。
        return LayerWindowLoadPlan(
            # layer_indices 保留调用方请求的 decoder layer 下标序列。
            layer_indices=indices,
            # tensor_count 是窗口内匹配到的 manifest tensor 数量。
            tensor_count=len(entries),
            # shard_files 去重并排序，确保跨进程和多次构建得到稳定的文件打开顺序。
            shard_files=tuple(sorted({entry.shard_file for entry in entries})),
            # total_params 是窗口内全部 tensor 的元素总数。
            total_params=sum(entry.numel for entry in entries),
            # total_bytes 按源 checkpoint dtype 统计该窗口需要读取的总字节数。
            total_bytes=sum(entry.byte_size for entry in entries),
            # qat_target_tensors 是窗口内 QAT 目标 tensor 数量。
            qat_target_tensors=len(qat_entries),
            # qat_target_params 是窗口内 QAT 目标参数元素总数。
            qat_target_params=sum(entry.numel for entry in qat_entries),
        )


def build_safetensors_manifest(model_path: str | Path, *, read_metadata: bool = True) -> SafetensorsModelManifest:
    # resolved_model_path 把 str | Path 输入统一收窄为静态类型明确的 Path。
    resolved_model_path = Path(model_path)

    # index 文件记录每个 tensor 属于哪个 shard。
    index_path = resolved_model_path / "model.safetensors.index.json"

    # raw_index 是 HuggingFace 分片索引 JSON，核心字段是 weight_map 和可选 metadata。
    with index_path.open("r", encoding="utf-8") as f:
        raw_index = json.load(f)

    # weight_map: tensor name -> shard filename。
    weight_map: dict[str, str] = raw_index["weight_map"]

    # entries 收集最终 manifest 条目，key 使用原始 safetensors tensor name。
    entries: dict[str, SafetensorsTensorEntry] = {}

    # 先按 shard 分组，后续每个 shard 只打开一次。
    names_by_shard: dict[str, list[str]] = defaultdict(list)

    for name, shard in weight_map.items():
        # 同一个 shard 下的 tensor name 聚合到一起，减少 safe_open 次数。
        # file_name --> [tensor列表]
        names_by_shard[shard].append(name)

    if read_metadata:
        # 读取每个 tensor 的 shape/dtype，但不加载完整 tensor 数据。
        for shard, names in names_by_shard.items():
            # safe_open 打开 shard 的 header/索引视图；device=cpu 只影响真正取 tensor 时的目标设备。
            with safe_open(str(resolved_model_path / shard), framework="pt", device="cpu") as f:
                for name in names:
                    # tensor_slice 是 safetensors 的惰性切片句柄，持有文件内 offset/shape/dtype 元信息。
                    # 这里不执行 tensor_slice[:] 或 f.get_tensor(name)，所以不会把完整权重加载进内存。
                    tensor_slice = f.get_slice(name)

                    # get_shape 只读 header 中的形状信息。
                    shape = tuple(int(dim) for dim in tensor_slice.get_shape())

                    # get_dtype 只读 header 中的 dtype 字符串，例如 BF16/F16/F32。
                    dtype = str(tensor_slice.get_dtype())

                    # _entry_from_parts 根据 name 推断 layer_index/QAT 标记，并计算 numel。
                    entries[name] = _entry_from_parts(
                        name=name,
                        shard=shard,
                        shape=shape,
                        dtype=dtype
                    )
    else:
        # 不读 metadata 时只保留 name/shard，shape/dtype 填占位值。
        for name, shard in weight_map.items():
            # 该分支用于只需要文件路由、不需要参数量/字节估算的快速路径。
            entries[name] = _entry_from_parts(
                name=name,
                shard=shard,
                shape=(),
                dtype="UNKNOWN"
            )

    # entries 按模型执行顺序排列，后续连续 bucket 才能沿 forward 顺序滚动 H2D。
    return SafetensorsModelManifest(
        model_path=resolved_model_path,
        entries=_entries_in_execution_order(entries),
        metadata=raw_index.get("metadata", {})
    )


_NATURAL_PART_RE = re.compile(r"(\d+)")

_LAYER_PARAMETER_EXECUTION_PREFIXES: tuple[str, ...] = (
    "input_layernorm.",
    "self_attn.q_proj.",
    "self_attn.q_norm.",
    "self_attn.k_proj.",
    "self_attn.k_norm.",
    "self_attn.v_proj.",
    "self_attn.o_proj.",
    "linear_attn.in_proj_qkv.",
    "linear_attn.in_proj_z.",
    "linear_attn.in_proj_b.",
    "linear_attn.in_proj_a.",
    "linear_attn.conv1d.",
    "linear_attn.dt_bias",
    "linear_attn.A_log",
    "linear_attn.norm.",
    "linear_attn.out_proj.",
    "post_attention_layernorm.",
    # Dense Qwen3.8 uses these directly, without the shared_expert prefix.
    # Falling through to lexical mlp.* order put down before gate/up; the
    # no-grad streaming forward then evicted down before its first use.
    "mlp.gate_proj.",
    "mlp.up_proj.",
    "mlp.down_proj.",
    "mlp.shared_expert.gate_proj.",
    "mlp.shared_expert.up_proj.",
    "mlp.shared_expert.down_proj.",
    "mlp.gate.",
    "mlp.experts.gate_up_proj.",
    "mlp.experts.down_proj.",
    "mlp.shared_expert_gate.",
    "mlp.",
)

_NON_BACKBONE_EXECUTION_PREFIXES: tuple[tuple[str, int], ...] = (
    ("model.visual.", 0),
    ("memory_encoder.", 1),
    ("memory_bridge.", 2),
    ("model.language_model.embed_tokens.", 3),
    ("model.language_model.norm.", 20),
    ("lm_head.", 21),
)


def _entries_in_execution_order(
        entries: dict[str, SafetensorsTensorEntry],
) -> dict[str, SafetensorsTensorEntry]:
    # manifest 的插入顺序会传递到 ParameterSpec，再传递到连续 bucket 分组。
    # 因此这里必须按模型执行顺序排序，而不是按字符串名字排序。
    # entries.items() 的每个 item 是 (参数名, SafetensorsTensorEntry) 二元组。
    # item[1] 是参数元数据对象，执行顺序排序所需的 layer_index 和模块路径都来自它。
    ordered = sorted(
        entries.items(),
        key=lambda item: _entry_execution_order_key(item[1]),
    )
    return dict(ordered)


def _entry_execution_order_key(entry: SafetensorsTensorEntry) -> tuple[object, ...]:
    # entry.name 是 safetensors 外部名，直接交给通用参数排序函数处理。
    return _parameter_execution_order_key(entry.name, entry.layer_index)


def _parameter_execution_order_key(name: str, layer_index: int | None) -> tuple[object, ...]:
    # normalized_name 去掉 qwen./local_qwen. 这类包装前缀，使外部名和模型内部名共享排序规则。
    normalized_name = _normalize_execution_order_name(name)

    # 主干参数先按数字 layer_index 排序，避免字符串排序把 layer.10 放到 layer.2 前面。
    if layer_index is not None:

        suffix = _layer_parameter_suffix(normalized_name, layer_index)

        return (
            # 10 表示主干 decoder layer 参数；非主干视觉/embedding 会排在它前后。
            10,

            # layer_index 使用整数排序，避免字符串排序把 layer.10 放到 layer.2 前。
            int(layer_index),

            # layer 内部按 forward 使用顺序排序，保证 bucket 预取顺序贴近真实计算顺序。
            _layer_parameter_execution_rank(suffix),

            # 同一执行阶段内使用自然排序，处理 experts.10 / experts.2 这类数字片段。
            _natural_key(suffix),

            # 最后用完整参数名兜底，保证完全相同排序条件下输出稳定。
            normalized_name,
        )

    # 非主干参数按 forward 中大致使用顺序排列：视觉塔/embedding 在前，final norm/lm_head 在后。
    for prefix, rank in _NON_BACKBONE_EXECUTION_PREFIXES:
        if normalized_name.startswith(prefix):
            return (rank, _natural_key(normalized_name), normalized_name)

    # 未识别参数放在最后，仍使用自然排序保证输出可复现。
    return (40, _natural_key(normalized_name), normalized_name)


def _normalize_execution_order_name(name: str) -> str:
    # 训练 bucket 内部名常带 qwen. 或自定义模型前缀；排序只关心真实 Qwen/GUI 参数路径。
    name = str(name)
    for marker in (
            "model.visual.",
            "model.language_model.",
            "lm_head.",
            "memory_encoder.",
            "memory_bridge.",
    ):
        index = name.find(marker)
        if index >= 0:
            return name[index:]
    return name


def _layer_parameter_suffix(name: str, layer_index: int) -> str:
    # 取出 layer 内部的局部参数名，例如 self_attn.q_proj.weight。
    marker = f"model.language_model.layers.{layer_index}."

    if marker not in name:
        return name

    return name.split(marker, 1)[1]


def _layer_parameter_execution_rank(layer_suffix: str) -> int:
    # layer 内部按 forward 访问顺序排列，bucket 链就能提前预取后续真正会用到的参数。
    for index, prefix in enumerate(_LAYER_PARAMETER_EXECUTION_PREFIXES):
        # 大多数 Module 参数形如 q_proj.weight；MoE experts 的直接 Parameter 则恰好等于无尾点前缀。
        if layer_suffix.startswith(prefix) or layer_suffix == prefix.removesuffix("."):

            return index

    return len(_LAYER_PARAMETER_EXECUTION_PREFIXES)


def _natural_key(value: str) -> tuple[object, ...]:
    # 自然排序把数字片段转成 int，例如 layer.10 会排在 layer.2 后面。
    parts = _NATURAL_PART_RE.split(value)

    return tuple(int(part) if part.isdigit() else part for part in parts)


def load_cpu_master_store_from_safetensors(
        manifest: SafetensorsModelManifest,
        *,
        names: Iterable[str] | None = None,
        layer_indices: Iterable[int] | None = None,
        dtype: torch.dtype = torch.bfloat16,
        model_name_prefix: str = "qwen.",
        name_mapping: QwenWeightNameMapping | None = None,
        model_name_overrides: Mapping[str, str] | None = None,
        target_shapes_by_model_name: Mapping[str, tuple[int, ...]] | None = None,
        extra_model_specs: Mapping[str, ParameterSpec] | None = None,
        extra_model_loaders: Mapping[str, Callable[[], torch.Tensor]] | None = None,
        bucket_by_layer: bool = False,
        preserve_source_dtype: bool = False,
) -> CpuMasterParameterStore:
    # names 和 layer_indices 是互斥筛选方式。
    if names is not None and layer_indices is not None:
        # 同时传入会让筛选语义不唯一，直接拒绝。
        raise ValueError("Specify either names or layer_indices, not both")

    # ------------------------------- 选择 Manifest 条目 -------------------------------
    # 根据传入条件选择要加载的 manifest 条目。
    if names is not None:
        # names 分支用于精确加载若干 safetensors 原始 tensor 名。
        selected_entries = manifest.entries_for_names(names)

    elif layer_indices is not None:
        # layer_indices 分支用于加载指定 Qwen decoder layer 的全部参数。
        selected_entries = manifest.entries_for_layers(layer_indices)

    else:
        # 不传筛选条件时加载整个 manifest。
        selected_entries = tuple(manifest.entries.values())

    # ------------------------------- 构造连续 Store 布局 -------------------------------
    # specs 先描述最终 CPU bucket store 的参数布局，不保留全量临时 tensor dict。
    specs: dict[str, ParameterSpec] = {}

    # weight_name_mapping 负责 safetensors 原始名到模型参数名的转换。
    weight_name_mapping = name_mapping \
        if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)

    # entries_by_model_name 让 bucket loader 可从模型参数名反查原始 safetensors entry。
    entries_by_model_name: dict[str, SafetensorsTensorEntry] = {}

    # target_shapes_by_model_name 由模型 meta 参数提供，扩词表 padding 必须在 CPU master 创建时完成。
    target_shapes_by_model_name = {} if target_shapes_by_model_name is None else dict(target_shapes_by_model_name)

    # 按 manifest 执行顺序创建 ParameterSpec，保证后续连续 bucket 布局与 forward 顺序一致。
    for entry in selected_entries:
        # model_parameter_name 是 CpuMasterParameterStore 内部使用的完整模型参数名。
        model_parameter_name = entry.mapped_model_parameter_name(weight_name_mapping)

        # 某些 manifest 条目可能已经是项目内部模型名；override 用于覆盖默认 qwen. 前缀映射。
        if model_name_overrides is not None and entry.name in model_name_overrides:
            # override value 已经是最终模型参数名，不再经过 QwenWeightNameMapping。
            model_parameter_name = str(model_name_overrides[entry.name])

        # 保存模型参数名 -> entry 映射，供 load_tensor 回调定位 shard 和原始 tensor 名。
        entries_by_model_name[model_parameter_name] = entry

        # target_shape 是 CPU master bucket 最终采用的形状；默认沿用 safetensors 原始形状。
        target_shape = tuple(target_shapes_by_model_name.get(model_parameter_name, entry.shape))

        # ParameterSpec 只描述目标连续 bucket 中的布局和 dtype，不持有真实权重数据。
        specs[model_parameter_name] = ParameterSpec(
            name=model_parameter_name,
            shape=target_shape,
            dtype=TORCH_DTYPE_BY_SAFE_DTYPE[entry.dtype] if (
                preserve_source_dtype or entry.name.endswith((".weight_packed", ".weight_scale", ".weight_shape"))
            ) else dtype,
            numel=_numel_from_shape(target_shape),
            layer_index=entry.layer_index,
            pinned=False,
        )

    # ------------------------------- 合并本地参数 Loader -------------------------------
    # extra_model_specs 来自官方 safetensors 之外的项目自有参数，例如 memory_encoder/bridge。
    extra_model_specs = {} if extra_model_specs is None else dict(extra_model_specs)

    # extra_model_loaders 与 extra_model_specs 同 key，负责在 bucket 填充阶段生成真实 CPU tensor。
    extra_model_loaders = {} if extra_model_loaders is None else dict(extra_model_loaders)

    # spec_names/loader_names 显式保存两个映射的字符串键集合，避免 IDE 将 Mapping 本身误判为 set 元素。
    spec_names: set[str] = set(extra_model_specs.keys())
    loader_names: set[str] = set(extra_model_loaders.keys())

    # spec 存在但没有 loader 时，bucket 知道布局却没有数据来源，必须报错。
    missing_loaders = sorted(spec_names.difference(loader_names))

    if missing_loaders:
        raise ValueError(f"extra_model_specs missing tensor loaders: {missing_loaders}")

    # loader 存在但没有 spec 时，bucket 无法为该 tensor 分配连续 storage，也必须报错。
    unexpected_loaders = sorted(loader_names.difference(spec_names))

    if unexpected_loaders:
        raise ValueError(f"extra_model_loaders without specs: {unexpected_loaders}")

    # 把额外 GUI 参数并入统一 specs，后续会和官方权重一起排序、分桶。
    for model_name, spec in extra_model_specs.items():
        # 额外参数不能覆盖 safetensors 已加载参数，否则说明权重来源重复。
        if model_name in specs:
            raise ValueError(f"extra_model_specs duplicates safetensors parameter: {model_name}")

        # spec 只进入布局表，真实 tensor 仍由 extra_model_loaders 延迟提供。
        specs[model_name] = spec

    # ------------------------------- 重建统一参数执行顺序 -------------------------------
    # extra_model_specs 是后补进来的 GUI 本地参数；合并后必须重新按执行顺序排列。
    # 该顺序会直接决定连续 bucket 的布局和 H2D 滚动次序，不能沿用两个来源各自的插入顺序。
    specs = _specs_in_execution_order(specs)

    # ------------------------------- 定义逐 Tensor 填充函数 -------------------------------
    def load_tensor(model_parameter_name: str) -> torch.Tensor:
        # 项目自有参数和首次训练 LoRA 使用显式 loader，不访问 safetensors shard。
        if model_parameter_name in extra_model_loaders:
            return extra_model_loaders[model_parameter_name]().to(
                device="cpu",
                dtype=specs[model_parameter_name].dtype,
            )

        # 每次只读取一个 safetensors tensor，直接写入连续 bucket 后释放临时引用。
        entry = entries_by_model_name[model_parameter_name]

        # safe_open 只打开当前 tensor 所在 shard；这里才真正读取权重数据。
        with safe_open(str(manifest.model_path / entry.shard_file), framework="pt", device="cpu") as f:
            # get_tensor 会把完整 tensor 载入 CPU；to(dtype) 对齐到 CPU master store 的保存 dtype。
            source_tensor = f.get_tensor(entry.name).to(dtype=specs[model_parameter_name].dtype)
        if entry.name.endswith(".weight_shape"):
            packed = manifest.entries.get(entry.name.removesuffix(".weight_shape") + ".weight_packed")
            if packed is None or source_tensor.tolist() != [packed.shape[0], packed.shape[1] * 8]:
                raise ValueError(f"Invalid W4 logical matrix shape: {entry.name}")

        # source 形状与 spec 一致时可直接写入 CPU master bucket。
        target_shape = tuple(specs[model_parameter_name].shape)

        if tuple(source_tensor.shape) == target_shape:
            # 同形状权重可直接写入预分配的连续 CPU bucket。
            return source_tensor

        # 扩词表等首维 padding 在这里完成，后续 load_to_model 只允许同形状 bucket copy/cast。
        return _pad_first_dim_tensor_for_master(
            source_tensor,
            target_shape=target_shape,
            model_name=model_parameter_name,
        )

    # ------------------------------- 分配并填充 CPU Bucket Store -------------------------------
    # CpuMasterParameterStore 根据 specs 先分配连续 bucket，再逐个调用 load_tensor 填充。
    return CpuMasterParameterStore.from_specs_and_tensor_loader(
        specs, load_tensor, bucket_by_layer=bucket_by_layer
    )


def _numel_from_shape(shape: tuple[int, ...]) -> int:
    # 空 shape 表示标量参数，numel 按 PyTorch 语义为 1。
    numel = 1
    for dim in shape:
        # 逐维相乘得到参数元素数。
        numel *= int(dim)
    return numel


def _pad_first_dim_tensor_for_master(
        source: torch.Tensor,
        *,
        target_shape: tuple[int, ...],
        model_name: str,
) -> torch.Tensor:
    # 只有首维从 checkpoint 词表扩展到当前模型词表时允许 padding。
    source_shape = tuple(source.shape)
    if not _can_pad_first_dim(source_shape, target_shape):
        raise ValueError(f"Cannot pad {model_name}: source={source_shape} target={target_shape}")

    # padded 是 CPU master 真实写入 bucket 的目标形状张量。
    padded = torch.zeros(target_shape, dtype=source.dtype, device="cpu")

    # 前缀区域保留 checkpoint 原始权重，新增行保持 0 初始化。
    padded[: source_shape[0]].copy_(source)
    return padded


def _can_pad_first_dim(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
    # 只允许维度数相同、首维变长、其余维度完全一致的扩展。
    return (
            len(source_shape) == len(target_shape)
            and len(source_shape) > 0
            and source_shape[0] <= target_shape[0]
            and source_shape[1:] == target_shape[1:]
    )


def _specs_in_execution_order(specs: dict[str, ParameterSpec]) -> dict[str, ParameterSpec]:
    # specs 的插入顺序决定 CPU bucket 分组顺序，所以官方权重和本地补充权重合并后要再排序一次。
    ordered = sorted(
        specs.items(),
        key=lambda item: _parameter_execution_order_key(item[0], item[1].layer_index),
    )
    return dict(ordered)


def _entry_from_parts(
        name: str,
        shard: str,
        shape: tuple[int, ...],
        dtype: str
) -> SafetensorsTensorEntry:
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
