from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index

DEFAULT_PARAMETER_BUCKET_MAX_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    # name 是参数在 model.named_parameters() 中的完整路径。
    name: str
    # shape 保存原始参数形状，例如 [hidden, hidden] 或 [vocab, hidden]。
    shape: tuple[int, ...]
    # dtype 是 CPU master 副本保存时使用的数据类型。
    dtype: torch.dtype
    # numel 是参数元素数量，用于内存预算和统计。
    numel: int
    # layer_index 为主干 layer 下标；None 表示 embedding/visual/lm_head 等非主干参数。
    layer_index: int | None
    # pinned 标记该 CPU master 张量是否已经是 pinned memory。
    pinned: bool

    @property
    def is_backbone(self) -> bool:
        # 主干参数一定有 layer_index，非主干参数的 layer_index 为 None。
        return self.layer_index is not None


@dataclass(frozen=True, slots=True)
class ParameterStoreSummary:
    # total_params 是 store 内所有参数元素数。
    total_params: int
    # backbone_params 是 Qwen 主干 layer 参数元素数。
    backbone_params: int
    # non_backbone_params 是非主干参数元素数。
    non_backbone_params: int
    # pinned_params 是已经放入 pinned memory 的参数元素数。
    pinned_params: int
    # tensor_count 是 store 管理的参数张量数量。
    tensor_count: int


@dataclass(frozen=True, slots=True)
class ParameterPinningPlan:
    # names 是计划尝试保持或转换为 pinned 的参数名。
    names: tuple[str, ...]
    # pinned_bytes 是本计划预计新增或占用的 pinned 参数字节数。
    pinned_bytes: int
    # skipped_names 是因为预算不足而保留 pageable 的参数名。
    skipped_names: tuple[str, ...]
    # skipped_bytes 是 skipped_names 对应的参数字节总量。
    skipped_bytes: int


@dataclass(frozen=True, slots=True)
class ParameterBucketTensorSpec:
    # name 是参数完整名。
    name: str
    # shape 是参数原始形状。
    shape: tuple[int, ...]
    # dtype 是参数在 CPU master 中的 dtype。
    dtype: torch.dtype
    # numel 是参数元素数。
    numel: int
    # layer_index 是主干层号；非主干为 None。
    layer_index: int | None
    # bucket_index 是该参数所在的连续 bucket 编号。
    bucket_index: int
    # offset_bytes 是该参数在 bucket storage 内的字节偏移。
    offset_bytes: int
    # num_bytes 是该参数占用的字节数。
    num_bytes: int


@dataclass(frozen=True, slots=True)
class ParameterBucket:
    # index 是 bucket 在完整参数链中的编号。
    index: int

    # names 是 bucket 内参数名，顺序等于连续 storage 中的布局顺序。
    names: tuple[str, ...]

    # layer_indices 是 bucket 覆盖的主干层号；非主干 bucket 为空。
    layer_indices: tuple[int, ...]

    # tensor_specs 描述每个参数在 bucket storage 中的 view。
    tensor_specs: tuple[ParameterBucketTensorSpec, ...]

    # total_bytes 是 bucket storage 的有效字节数。
    total_bytes: int

    # prev_bucket_index 指向执行链上的前一个 bucket。
    prev_bucket_index: int | None

    # next_bucket_index 指向执行链上的后一个 bucket。
    next_bucket_index: int | None


@dataclass(frozen=True, slots=True)
class ParameterBucketLayout:
    # buckets 是按执行顺序排列的 bucket 链。
    buckets: tuple[ParameterBucket, ...]

    # specs_by_name 用参数名快速定位 bucket offset。
    specs_by_name: dict[str, ParameterBucketTensorSpec]

    @property
    def total_bytes(self) -> int:
        # 总字节数等于所有 bucket 字节数之和。
        return sum(bucket.total_bytes for bucket in self.buckets)

    @property
    def max_bucket_bytes(self) -> int:
        # 空布局返回 0。
        return max((bucket.total_bytes for bucket in self.buckets), default=0)

    def bucket_for_name(self, name: str) -> ParameterBucket:
        # 先按参数名找到 spec，再取对应 bucket。
        spec = self.specs_by_name[name]
        return self.buckets[spec.bucket_index]

    def bucket_indices_for_layers(self, layer_indices: Iterable[int]) -> tuple[int, ...]:
        # layers 是目标主干层集合。
        layers = set(int(layer_index) for layer_index in layer_indices)
        # 按 bucket 链顺序返回覆盖这些层的 bucket。
        return tuple(
            bucket.index
            for bucket in self.buckets
            if any(layer_index in layers for layer_index in bucket.layer_indices)
        )

    def bucket_indices_for_names(self, names: Iterable[str]) -> tuple[int, ...]:
        selected_names = set(names)
        selected_bucket_indices = {
            spec.bucket_index
            for name, spec in self.specs_by_name.items()
            if name in selected_names
        }
        return tuple(
            bucket.index
            for bucket in self.buckets
            if bucket.index in selected_bucket_indices
        )


class CpuMasterParameterStore:
    """保存窗口训练所需的 CPU master 参数镜像。"""

    def __init__(
            self,
            tensors: dict[str, torch.Tensor],
            specs: dict[str, ParameterSpec],
            *,
            bucket_layout: ParameterBucketLayout | None = None,
            bucket_storages: tuple[torch.Tensor, ...] = (),
            pack_buckets: bool = True,
            bucket_max_bytes: int = DEFAULT_PARAMETER_BUCKET_MAX_BYTES,
    ):
        # 默认把 CPU master 参数打包成连续 bucket；subset 会关闭打包以共享父 store 的 view。
        if pack_buckets:
            tensors, specs, bucket_layout, bucket_storages = (
                _pack_parameter_tensors_into_buckets(
                    tensors,
                    specs,
                    bucket_max_bytes=bucket_max_bytes,
                ))
        elif bucket_layout is None:
            # 兼容非打包构造路径，仍生成 bucket 元数据便于调度查询。
            bucket_layout = _build_external_parameter_bucket_layout(
                tensors,
                specs,
                bucket_max_bytes=bucket_max_bytes,
            )
        # _tensors 持有 CPU 参数 view；生产路径中这些 view 指向 _bucket_storages。
        self._tensors = tensors

        # _specs 持有每个参数的形状、层号和 pinned 状态。
        self._specs = specs

        # _bucket_layout 描述参数 bucket 链和每个参数的 offset。
        self._bucket_layout = bucket_layout

        # _bucket_storages 是连续 CPU 参数数组，每个参数都是其中一段 view。
        self._bucket_storages = bucket_storages

        # _materialized_bucket_storages 持有设备侧 bucket storage 的强引用。
        # 模型参数会被替换为这些 storage 的 typed view，保证 GPU 侧同样是 bucket 布局。
        self._materialized_bucket_storages: dict[int, torch.Tensor] = {}

    @classmethod
    def from_model(
            cls,
            model: nn.Module,
            *,
            dtype: torch.dtype = torch.bfloat16,
            names: Iterable[str] | None = None,
            bucket_max_bytes: int = DEFAULT_PARAMETER_BUCKET_MAX_BYTES,
            pack_buckets: bool = True,
    ) -> "CpuMasterParameterStore":
        # tensors 累积从模型参数复制出的 CPU master 张量。
        tensors: dict[str, torch.Tensor] = {}
        # specs 累积每个 CPU master 张量对应的元数据。
        specs: dict[str, ParameterSpec] = {}
        # selected_names 为 None 时加载全部参数；否则只加载指定参数集合。
        selected_names = None if names is None else set(names)

        # 遍历模型当前所有参数，按 names 过滤后复制到 CPU master。
        for name, parameter in model.named_parameters():
            # 指定 names 时，不在集合里的参数不进入本 store。
            if selected_names is not None and name not in selected_names:
                # 跳过未选参数，保持 subset store 只管理调用方要求的张量。
                continue
            # layer_index 用于识别该参数是否属于 Qwen 主干 layer。
            layer_index = parameter_layer_index(name)
            # tensor: parameter.shape -> CPU dtype 副本，clone 确保脱离模型参数存储。
            tensor = parameter.detach().to(device="cpu", dtype=dtype).clone()
            # 保存 CPU master 张量。
            tensors[name] = tensor
            # 保存参数规格，供加载、同步和预算估算使用。
            specs[name] = ParameterSpec(
                name=name,
                shape=tuple(parameter.shape),
                dtype=dtype,
                numel=parameter.numel(),
                layer_index=layer_index,
                pinned=False,
            )

        # 如果调用方指定了 names，必须确认所有名字都在模型中找到。
        if selected_names is not None:
            # missing 是请求但没有复制出的参数名集合。
            missing = selected_names - set(tensors)
            # 有缺失参数时说明调用方的参数名和模型结构不匹配。
            if missing:
                # 直接失败，避免 store 静默缺少后续训练需要的参数。
                raise KeyError(f"Model is missing selected parameters: {sorted(missing)}")
        # 返回持有连续 CPU master bucket 和参数 view 的 store。
        return cls(
            tensors,
            specs,
            pack_buckets=pack_buckets,
            bucket_max_bytes=bucket_max_bytes,
        )

    @classmethod
    def from_specs_and_tensor_loader(
            cls,
            specs: dict[str, ParameterSpec],
            load_tensor: Callable[[str], torch.Tensor],
            *,
            bucket_max_bytes: int = DEFAULT_PARAMETER_BUCKET_MAX_BYTES,
    ) -> "CpuMasterParameterStore":
        # 该入口用于大模型 safetensors 加载：直接写入连续 bucket，避免先保留一份全量临时 tensor dict。
        # layout_tensors 只用 meta tensor 提供 shape/dtype 给分桶算法，不分配真实参数内存。
        layout_tensors = {
            # 每个 meta tensor 与真实参数同形同 dtype，但没有 storage。
            name: torch.empty(spec.shape, dtype=spec.dtype, device="meta")
            for name, spec in specs.items()
        }

        # groups 是按 bucket_max_bytes 规划出的参数名分组，每组会成为一个连续 bucket。
        groups = _parameter_bucket_groups_by_bytes(
            layout_tensors,
            bucket_max_bytes=bucket_max_bytes,
        )

        packed_tensors: dict[str, torch.Tensor] = {}

        # packed_specs 保存最终参数元数据，pinned 字段会按真实 view 状态更新。
        packed_specs: dict[str, ParameterSpec] = {}

        # bucket_storages 保存每个 bucket 的底层 uint8 CPU storage。
        bucket_storages: list[torch.Tensor] = []

        # bucket_specs_by_name 保存每个参数在 bucket 中的偏移、字节数和形状。
        bucket_specs_by_name: dict[str, ParameterBucketTensorSpec] = {}

        # pending_buckets 暂存 bucket 元信息，等总数确定后再补 prev/next 链接。
        pending_buckets: list[tuple[tuple[str, ...], tuple[int, ...], tuple[ParameterBucketTensorSpec, ...], int]] = []

        # 逐个分组分配连续 storage，并把 safetensors loader 返回的张量复制进去。
        for bucket_index, names in enumerate(groups):
            # offset 是当前 bucket 内下一个参数的字节偏移。
            offset = 0

            # tensor_specs 收集当前 bucket 内每个参数 view 的元数据。
            tensor_specs: list[ParameterBucketTensorSpec] = []

            # layer_indices 记录当前 bucket 覆盖的 Qwen layer 集合，非主干参数不会进入该集合。
            layer_indices = tuple(
                sorted(
                    {
                        int(specs[name].layer_index)
                        for name in names
                        if specs[name].layer_index is not None
                    }
                )
            )
            for name in names:
                # spec 是调用方传入的目标参数布局描述。
                spec = specs[name]

                # item_size 是该参数 dtype 的单元素字节数，用于字节对齐和容量计算。
                item_size = torch.empty((), dtype=spec.dtype).element_size()

                # offset 按元素大小对齐，避免从 uint8 storage 还原 typed view 时出现非对齐地址。
                offset = _align_to(offset, item_size)

                # num_bytes 是当前参数在 bucket 中占用的连续字节数。
                num_bytes = int(spec.numel) * item_size

                # tensor_spec 描述该参数在 bucket_index 里的切片位置。
                tensor_spec = ParameterBucketTensorSpec(
                    name=name,
                    shape=tuple(spec.shape),
                    dtype=spec.dtype,
                    numel=int(spec.numel),
                    layer_index=spec.layer_index,
                    bucket_index=bucket_index,
                    offset_bytes=offset,
                    num_bytes=num_bytes,
                )

                # 当前参数加入本 bucket 的 spec 列表。
                tensor_specs.append(tensor_spec)

                # 建立全局 name -> tensor_spec 索引，后续可按参数名反查 bucket 位置。
                bucket_specs_by_name[name] = tensor_spec

                # 推进 offset 到当前参数后方，作为下一个参数起点。
                offset += num_bytes

            # storage 是当前 bucket 的连续 CPU byte buffer，长度等于所有参数对齐后的总字节数。
            storage = _empty_cpu_uint8_storage(offset, pin_memory=False)

            for tensor_spec in tensor_specs:
                # load_tensor 只在这里读取单个真实权重；contiguous 确保后续 copy_ 是连续源。
                source = load_tensor(tensor_spec.name).to(dtype=tensor_spec.dtype).contiguous()

                # loader 返回形状必须与 spec 一致，否则不能写入目标 bucket view。
                if tuple(source.shape) != tuple(tensor_spec.shape):
                    raise RuntimeError(
                        f"Loaded tensor shape mismatch for {tensor_spec.name}: "
                        f"expected={tensor_spec.shape} actual={tuple(source.shape)}"
                    )

                # view 是 storage 中按 tensor_spec 切出的 typed tensor，不额外拥有独立存储。
                view = _parameter_bucket_storage_view(storage, tensor_spec)

                # 把临时 source 数据复制进连续 bucket view。
                view.copy_(source)

                # 保存模型参数名到 bucket view 的映射，训练热路径只使用这些 view。
                packed_tensors[tensor_spec.name] = view

                # pinned 根据 view 实际状态记录；当前路径默认 pageable，后续 pinned plan 再处理。
                packed_specs[tensor_spec.name] = replace(specs[tensor_spec.name], pinned=view.is_pinned())

                # 释放本次临时 tensor 引用，避免积累全量权重副本。
                del source

            # 保存当前 bucket 底层 storage，保证所有 view 的 storage 生命周期跟随 store。
            bucket_storages.append(storage)

            # 暂存 bucket 元数据，等待所有 bucket 数量确定后再构造链表关系。
            pending_buckets.append((tuple(names), layer_indices, tuple(tensor_specs), offset))

        # buckets 是最终 ParameterBucket 链表节点集合。
        buckets: list[ParameterBucket] = []

        # 第二遍构造 bucket，是为了能写入 prev/next bucket index。
        for index, (names, layer_indices, tensor_specs, total_bytes) in enumerate(pending_buckets):
            # 每个 ParameterBucket 记录本 bucket 参数名、层集合、tensor 切片和前后链接。
            buckets.append(
                ParameterBucket(
                    index=index,
                    names=names,
                    layer_indices=layer_indices,
                    tensor_specs=tensor_specs,
                    total_bytes=total_bytes,
                    prev_bucket_index=index - 1 if index > 0 else None,
                    next_bucket_index=index + 1 if index + 1 < len(pending_buckets) else None,
                )
            )

        # 返回 store 时禁用再次 pack_buckets，因为 packed_tensors 已经是 bucket view。
        return cls(
            packed_tensors,
            packed_specs,
            # bucket_layout 记录所有 bucket 节点和参数名到切片元数据的索引。
            bucket_layout=ParameterBucketLayout(
                buckets=tuple(buckets),
                specs_by_name=bucket_specs_by_name
            ),
            # bucket_storages 持有底层连续 storage，防止 view 悬空。
            bucket_storages=tuple(bucket_storages),
            pack_buckets=False,
        )

    @property
    def names(self) -> tuple[str, ...]:
        # names 按 dict 插入顺序返回，保持与模型参数遍历顺序一致。
        return tuple(self._tensors.keys())

    @property
    def bucket_layout(self) -> ParameterBucketLayout:
        # 返回 Megatron 风格参数 bucket 链布局。
        return self._bucket_layout

    @property
    def bucket_count(self) -> int:
        # 返回当前 store 可见的 bucket 数。
        return len(self._bucket_layout.buckets)

    @property
    def bucket_storages(self) -> tuple[torch.Tensor, ...]:
        # 返回连续 CPU bucket storage。
        return self._bucket_storages

    def subset(self, names: Iterable[str]) -> "CpuMasterParameterStore":
        # selected 固定调用方请求的参数名顺序。
        selected = tuple(names)
        # missing 检查请求参数是否都存在于当前 store。
        missing = [name for name in selected if name not in self._tensors]
        # 任何缺失都说明调用方窗口和 store 覆盖范围不一致。
        if missing:
            # 直接失败，避免返回不完整 subset。
            raise KeyError(f"Parameter store missing tensors: {missing}")
        # 构造只共享指定张量 view 和 spec 的子 store；不重新打包，避免断开全局 master buffer。
        subset = CpuMasterParameterStore(
            {name: self._tensors[name] for name in selected},
            {name: self._specs[name] for name in selected},
            bucket_layout=self._bucket_layout,
            bucket_storages=self._bucket_storages,
            pack_buckets=False,
        )
        # subset 必须共享父 store 的设备侧 bucket storage，否则 optimizer 无法整 bucket reload 到 GPU。
        subset._materialized_bucket_storages = self._materialized_bucket_storages
        return subset

    def tensor(self, name: str) -> torch.Tensor:
        # 返回指定参数的 CPU master 张量，调用方可用于 H2D 或 CPU optimizer。
        return self._tensors[name]

    def spec(self, name: str) -> ParameterSpec:
        # 返回指定参数的元数据，供预算、形状校验和调度使用。
        return self._specs[name]

    def names_for_layers(self, layer_indices: Iterable[int]) -> tuple[str, ...]:
        # layers 是调用方要 materialize 或同步的主干 layer 集合。
        layers = set(layer_indices)
        # 只返回 layer_index 落在集合内的参数名，非主干参数不会被选中。
        return tuple(name for name, spec in self._specs.items() if spec.layer_index in layers)

    def bucket_indices_for_layers(self, layer_indices: Iterable[int]) -> tuple[int, ...]:
        # 按 bucket 链顺序返回覆盖目标层的 bucket 下标。
        return self._bucket_layout.bucket_indices_for_layers(layer_indices)

    def bucket_indices_for_names(self, names: Iterable[str]) -> tuple[int, ...]:
        return self._bucket_layout.bucket_indices_for_names(names)

    def visible_bucket_indices(self) -> tuple[int, ...]:
        return self._bucket_layout.bucket_indices_for_names(self._tensors)

    def bucket_names(self, bucket_index: int) -> tuple[str, ...]:
        # 返回指定 bucket 中属于当前 store 的参数名。
        bucket = self._bucket_layout.buckets[bucket_index]
        return tuple(name for name in bucket.names if name in self._tensors)

    def bucket_storage(self, bucket_index: int) -> torch.Tensor:
        # 返回连续 CPU master bucket storage。
        if not self._bucket_storages:
            # 非打包兼容路径没有底层连续数组。
            raise RuntimeError("Parameter store was not constructed with contiguous bucket storages")
        return self._bucket_storages[bucket_index]

    def materialized_bucket_storage(self, bucket_index: int) -> torch.Tensor:
        # 返回设备侧已 materialize 的 bucket storage；optimizer reload 会直接写入这里。
        try:
            return self._materialized_bucket_storages[bucket_index]
        except KeyError as exc:
            raise RuntimeError(f"Bucket {bucket_index} has not been materialized to model storage") from exc

    def bucket_tensor_specs(self, bucket_index: int) -> tuple[ParameterBucketTensorSpec, ...]:
        # 返回指定 bucket 中属于当前 store 的参数 view 元数据。
        bucket = self._bucket_layout.buckets[bucket_index]
        return tuple(spec for spec in bucket.tensor_specs if spec.name in self._tensors)

    def summary(self) -> ParameterStoreSummary:
        # total 统计 store 中所有参数元素数。
        total = sum(spec.numel for spec in self._specs.values())
        # backbone 统计所有主干 layer 参数元素数。
        backbone = sum(spec.numel for spec in self._specs.values() if spec.is_backbone)
        # pinned 统计已经位于 pinned memory 的参数元素数。
        pinned = sum(spec.numel for spec in self._specs.values() if spec.pinned)
        # 返回紧凑摘要，用于日志和资源估算。
        return ParameterStoreSummary(
            total_params=total,
            backbone_params=backbone,
            non_backbone_params=total - backbone,
            pinned_params=pinned,
            tensor_count=len(self._specs),
        )

    def plan_pinning_by_budget(
            self,
            budget_bytes: int,
            *,
            preferred_layer_indices: Iterable[int] | None = None,
    ) -> ParameterPinningPlan:
        # budget_bytes 不能为负，否则预算比较没有物理意义。
        if budget_bytes < 0:
            # 负预算是调用方配置错误，不能解释为 0。
            raise ValueError("budget_bytes cannot be negative")
        # 连续 bucket 布局下，pinning 以 bucket 为单位，避免同一 bucket 被拆散。
        if self._bucket_storages:
            return _plan_bucket_pinning_by_budget(
                self,
                budget_bytes,
                preferred_layer_indices=preferred_layer_indices,
            )
        # selected 记录预算内可以 pin 或已 pinned 的参数名。
        selected: list[str] = []
        # skipped 记录预算不足时被保留为 pageable 的参数名。
        skipped: list[str] = []
        # used 只累计本计划新增选择的 pageable 参数字节。
        used = 0
        # skipped_bytes 累计因为预算不足跳过的参数字节。
        skipped_bytes = 0
        # 按偏好的 layer 顺序遍历参数，优先 pin 当前窗口附近参数。
        for name in _pinning_order(self._specs, preferred_layer_indices=preferred_layer_indices):
            # tensor 是当前参数的 CPU master 张量。
            tensor = self._tensors[name]
            # spec 保存 pinned 状态和层归属。
            spec = self._specs[name]
            # tensor_bytes 是该参数需要的 pinned/pageable CPU 字节数。
            tensor_bytes = tensor.numel() * tensor.element_size()
            # 已经 pinned 的参数直接纳入 selected，不再消耗新增预算。
            if spec.pinned:
                # 保留已 pinned 参数可以让 plan 反映最终 pinned 集合。
                selected.append(name)
                # 继续处理后续参数。
                continue
            # 当前参数放入预算后不超限时，加入 selected。
            if used + tensor_bytes <= budget_bytes:
                # 标记该参数计划 pin。
                selected.append(name)
                # 累计新增 pinned 参数预算。
                used += tensor_bytes
            # 预算不足时，当前参数保留 pageable。
            else:
                # 记录跳过参数，便于日志显示 pinned 覆盖缺口。
                skipped.append(name)
                # 累计跳过字节数。
                skipped_bytes += tensor_bytes
        # 返回 pinning 计划，真正 pin 操作由 pin_by_plan 执行。
        return ParameterPinningPlan(
            names=tuple(selected),
            pinned_bytes=used,
            skipped_names=tuple(skipped),
            skipped_bytes=skipped_bytes,
        )

    def pin_by_plan(self, plan: ParameterPinningPlan) -> ParameterPinningPlan:
        # 连续 bucket store 必须按 bucket pin，保持所有参数 view 仍来自同一个数组。
        if self._bucket_storages:
            return _pin_buckets_by_plan(self, plan)

        # pinned_bytes 只统计本次实际从 pageable 转为 pinned 的新增字节。
        pinned_bytes = 0
        # 按计划逐个参数执行 pin_memory。
        for name in plan.names:
            # 计划中的参数必须存在于当前 store。
            if name not in self._tensors:
                # 缺失参数说明 plan 和 store 不匹配。
                raise KeyError(f"Parameter store missing tensor {name}")
            # 取出当前 CPU master 张量。
            tensor = self._tensors[name]
            # pin_memory 只能作用在 CPU tensor 上。
            if tensor.device.type != "cpu":
                # 非 CPU 张量进入 host 参数 store 是严重状态错误。
                raise RuntimeError(f"Cannot pin non-CPU tensor {name}")
            # 已经 pinned 的张量不重复 pin。
            if not tensor.is_pinned():
                # 将 pageable CPU tensor 转换为 pinned CPU tensor。
                tensor = tensor.pin_memory()
                # 再次检查实际结果，避免 silent failure。
                if not tensor.is_pinned():
                    # 不能得到 pinned tensor 时，生产训练不应继续。
                    raise RuntimeError(f"Failed to pin parameter tensor {name}")
                # 用 pinned tensor 替换 store 内原引用。
                self._tensors[name] = tensor
            # spec 仍标记为未 pinned 时，说明本次是新增 pinned 覆盖。
            if not self._specs[name].pinned:
                # 累计新增 pinned 字节，用于实际执行结果汇报。
                pinned_bytes += tensor.numel() * tensor.element_size()
                # 用 replace 更新 frozen spec 的 pinned 状态。
                self._specs[name] = replace(self._specs[name], pinned=True)
        # 返回实际 pinning 结果，保留原计划的 skipped 信息。
        return ParameterPinningPlan(
            names=plan.names,
            pinned_bytes=pinned_bytes,
            skipped_names=plan.skipped_names,
            skipped_bytes=plan.skipped_bytes,
        )

    def load_to_model(
            self,
            model: nn.Module,
            names: Iterable[str],
            *,
            device: torch.device | str | None = None,
            dtype: torch.dtype | None = None,
            non_blocking: bool = True,
    ) -> None:
        # requested_names 固定调用方请求顺序，避免 Iterable 被多次消费。
        requested_names = tuple(names)

        # load_to_model 生产路径必须拥有连续 CPU bucket storage。
        if not self._bucket_storages:
            raise RuntimeError("load_to_model requires contiguous CPU bucket storages")

        # 连续 bucket store 走整 bucket materialize；设备侧参数也必须是 bucket storage view。
        self._load_bucketed_to_model(
            model,
            requested_names,
            device=device,
            dtype=dtype,
            non_blocking=non_blocking,
        )

    def _load_bucketed_to_model(
            self,
            model: nn.Module,
            names: tuple[str, ...],
            *,
            device: torch.device | str | None,
            dtype: torch.dtype | None,
            non_blocking: bool,
    ) -> None:
        # 空请求无事可做。
        if not names:
            return

        # params 快照把模型参数名映射到 Parameter 对象。
        params = dict(model.named_parameters())

        # 先验证调用方请求的参数属于当前 store 和当前模型。
        for name in names:
            # name 必须在 CPU master store 中存在，否则无法定位 CPU bucket 和 source tensor。
            if name not in self._tensors:
                raise KeyError(f"Parameter store has no tensor named {name}")

            # name 也必须在模型里存在，否则不能把设备侧 bucket view 绑定回模块。
            if name not in params:
                raise KeyError(f"Model has no parameter named {name}")

        # bucket 是最小 materialize 单位；请求任一参数时加载其所在的完整可见 bucket。
        for bucket_index in self.bucket_indices_for_names(names):
            # bucket_names 是当前 store 可见的该 bucket 参数集合；
            bucket_names = self.bucket_names(bucket_index)

            if not bucket_names:
                # 空 bucket 没有需要 materialize 的参数。
                continue

            # 加载当前 bucket 时，会一次性分配设备侧 flat storage 并绑定其中所有参数 view。
            self._load_one_bucket_to_model(
                model,
                params,
                bucket_index=bucket_index,
                bucket_names=bucket_names,
                device=device,
                dtype=dtype,
                non_blocking=non_blocking,
            )

    def _load_one_bucket_to_model(
            self,
            model: nn.Module,
            params: dict[str, nn.Parameter],
            *,
            bucket_index: int,
            bucket_names: tuple[str, ...],
            device: torch.device | str | None,
            dtype: torch.dtype | None,
            non_blocking: bool,
    ) -> None:
        # target_specs 描述设备侧 bucket layout；shape 必须与 CPU master 一致，dtype 可以不同。
        target_specs: list[ParameterBucketTensorSpec] = []

        # target_device 需要整个 bucket 一致；第一项决定，后续项必须匹配。
        target_device: torch.device | None = None

        # offset 是设备侧 bucket 内下一个参数的 byte offset。
        offset = 0

        for name in bucket_names:
            # bucket_names 理论上已来自 store，但仍检查模型是否含有对应参数。
            if name not in params:
                raise KeyError(f"Model has no parameter named {name}")

            # target 是模型侧 Parameter，可能是 meta，也可能已经有真实存储。
            target = params[name]

            # source 是 CPU master 参数 view，通常指向 CPU bucket storage 的一段。
            source = self._tensors[name]

            # source_spec 是 CPU master bucket 中该参数的布局。
            source_spec = self.bucket_layout.specs_by_name[name]

            # meta 参数未指定 device 时无法 materialize 到真实设备。
            resolved_device = torch.device(device) if device is not None else target.device

            if resolved_device.type == "meta":
                raise RuntimeError(f"Materializing meta parameter {name} requires an explicit device")

            # 第一个参数确定整个设备侧 bucket 的目标 device。
            if target_device is None:
                target_device = resolved_device

            elif target_device != resolved_device:
                # 同一个 bucket 不能同时落到 CPU 和 CUDA，否则无法用一块 flat storage 承载。
                raise RuntimeError(
                    f"Bucket {bucket_index} mixes target devices: "
                    f"{target_device} vs {resolved_device} for {name}"
                )

            # 调用方指定 dtype 时整 bucket 统一使用该 dtype；否则 meta 参数沿用 source dtype，真实参数沿用自身 dtype。
            target_dtype = dtype if dtype is not None else (source.dtype if target.is_meta else target.dtype)

            # target_shape 是模型当前希望拥有的形状。
            target_shape = tuple(target.shape)

            if tuple(source.shape) != target_shape:
                # 扩词表 padding 必须在 CPU master 创建阶段完成，materialize 阶段不再临时补形状。
                raise ValueError(f"Shape mismatch for {name}: model={target_shape} store={tuple(source.shape)}")

            # item_size 用于把下一个参数起点按 dtype 字节数对齐。
            item_size = torch.empty((), dtype=target_dtype).element_size()

            # offset 对齐后才可创建对应 dtype 的 typed view。
            offset = _align_to(offset, item_size)

            # target_numel 是目标形状的元素数。
            target_numel = _numel_from_shape(target_shape)

            # target_num_bytes 是该参数在设备侧 bucket 中实际占用的字节数。
            target_num_bytes = target_numel * item_size

            # target_spec 描述设备侧 bucket 内该参数的 dtype/shape/offset。
            target_spec = ParameterBucketTensorSpec(
                name=name,
                shape=target_shape,
                dtype=target_dtype,
                numel=target_numel,
                layer_index=source_spec.layer_index,
                bucket_index=bucket_index,
                offset_bytes=offset,
                num_bytes=target_num_bytes,
            )

            target_specs.append(target_spec)

            # 推进设备侧 bucket 写入位置，供下一个参数使用。
            offset += target_num_bytes

        if target_device is None:
            # bucket_names 为空时才会到这里；上层通常已经跳过空 bucket。
            return

        # GPU侧以 uint8 flat storage 承载整个 bucket；参数只持有其中的 typed view。
        target_storage = torch.empty(offset, dtype=torch.uint8, device=target_device)

        with torch.no_grad():
            # CPU fp32 --> CPU bf16
            # h2d_source_storage 是与设备 bucket byte layout 对齐的 CPU byte storage。
            h2d_source_storage = self._bucket_h2d_source_storage(
                bucket_index,
                target_specs=tuple(target_specs),
                total_bytes=offset,
                pin_memory=target_device.type == "cuda",
            )

            # CPU bf16 --> GPU bf16
            # CPU byte bucket -> 设备 byte bucket；
            self._copy_bucket_bytes_to_device_storage(
                h2d_source_storage,
                target_storage,
                non_blocking=non_blocking,
            )

            # 避免内存泄露
            del h2d_source_storage

            # H2D 已提交后，把模型参数绑定到设备 bucket view。
            for target_spec in target_specs:
                # target 重新取自 params，保持 requires_grad 和 Parameter 身份处理一致。
                target = params[target_spec.name]

                # view 是 target_storage 中的一段 typed view，不独立拥有 storage。
                view = _parameter_bucket_storage_view(target_storage, target_spec)

                if target.is_meta:
                    # meta 参数必须替换整个 Parameter 对象。
                    _replace_parameter(
                        model,
                        target_spec.name,
                        view,
                        requires_grad=target.requires_grad
                    )
                else:
                    # 非 meta 参数保留 Parameter 对象身份，只替换底层 data 到 bucket view。
                    target.data = view

        # 保存设备 bucket storage 强引用；evict 时按 bucket 释放。
        self._materialized_bucket_storages[bucket_index] = target_storage

    def _bucket_h2d_source_storage(
            self,
            bucket_index: int,
            *,
            target_specs: tuple[ParameterBucketTensorSpec, ...],
            total_bytes: int,
            pin_memory: bool,
    ) -> torch.Tensor:
        # source_specs 是 CPU master bucket 中对应参数的原始 byte layout。
        source_specs = tuple(self.bucket_layout.specs_by_name[spec.name] for spec in target_specs)

        # layout 一致时可直接使用 CPU master bucket；冻结主干 bf16 -> GPU bf16 会走这条路径。
        if all(
                source.dtype == target.dtype
                and source.offset_bytes == target.offset_bytes
                and source.num_bytes == target.num_bytes
                for source, target in zip(source_specs, target_specs)
        ):
            return self.bucket_storage(bucket_index)[:total_bytes]

        # layout/dtype 不一致时构造临时 CPU staging bucket；这里只负责 dtype/layout，不负责 padding。
        staging_storage = _empty_cpu_uint8_storage_strict(total_bytes, pin_memory=pin_memory)

        # CPU master fp32 -> CPU staging bf16/fp16；随后再整段 H2D。
        self._fill_bucket_staging_storage(staging_storage, target_specs=target_specs)

        return staging_storage

    def _copy_bucket_bytes_to_device_storage(
            self,
            source_storage: torch.Tensor,  # CPU
            target_storage: torch.Tensor,  # GPU
            *,
            non_blocking: bool,
    ) -> None:
        # 两端都必须是 uint8 flat storage，才能安全执行整段 byte copy。
        if source_storage.dtype != torch.uint8 or target_storage.dtype != torch.uint8:
            raise RuntimeError("Bucket byte copy requires uint8 source and target storages")

        if source_storage.numel() != target_storage.numel():
            # byte 数不一致会造成尾部未写入或越界拷贝，必须直接失败。
            raise RuntimeError(
                f"Bucket byte copy size mismatch: source={source_storage.numel()} target={target_storage.numel()}"
            )

        # CUDA 目标遇到 pageable CPU source 时，先放进 pinned staging，再整段 H2D。
        if (target_storage.device.type == "cuda"
                and source_storage.device.type == "cpu"
                and not source_storage.is_pinned()
        ):
            # staging 是临时 pinned byte bucket，避免 pageable CPU 直接 H2D 破坏异步传输性能。
            staging = _empty_cpu_uint8_storage_strict(source_storage.numel(), pin_memory=True)

            # pageable CPU bucket -> pinned staging。
            staging.copy_(source_storage)

            # pinned staging -> 目标设备 bucket storage。
            target_storage.copy_(staging, non_blocking=non_blocking)
            return

        # CPU 或 pinned CPU -> CUDA 都可以直接整段 copy。
        target_storage.copy_(source_storage, non_blocking=non_blocking)

    def _fill_bucket_staging_storage(
            self,
            staging_storage: torch.Tensor,
            *,
            target_specs: tuple[ParameterBucketTensorSpec, ...],
    ) -> None:
        # staging_storage 是 CPU 上的目标 dtype/layout byte bucket。
        if staging_storage.device.type != "cpu":
            raise RuntimeError("Bucket staging storage must be on CPU")

        for target_spec in target_specs:
            # source 是 CPU master 参数，dtype/shape 可能不同于 target_spec。
            source = self._tensors[target_spec.name]

            # target_view 是 staging bucket 中该参数的目标 dtype/shape view。
            target_view = _parameter_bucket_storage_view(staging_storage, target_spec)

            if tuple(source.shape) != tuple(target_view.shape):
                # staging 只做 dtype/layout 转换；形状不一致说明 CPU master 创建阶段没有完成 padding。
                raise ValueError(
                    f"Shape mismatch for {target_spec.name}: "
                    f"target={tuple(target_view.shape)} source={tuple(source.shape)}"
                )

            # 同形状时 copy_ 同时负责 dtype 转换。
            # fp32 --> bf16
            target_view.copy_(source)

    def sync_from_model(
            self,
            model: nn.Module,
            names: Iterable[str],
            *,
            non_blocking: bool = True,
    ) -> None:
        # params 快照把模型参数名映射到当前 Parameter。
        params = dict(model.named_parameters())
        # 逐个参数把模型端最新值同步回 CPU master。
        for name in names:
            # 模型必须存在该参数，才能从设备端同步。
            if name not in params:
                # 参数名缺失说明窗口或模型结构不一致。
                raise KeyError(f"Model has no parameter named {name}")
            # source 是模型端参数的无梯度视图。
            source = params[name].detach()
            # destination 是 CPU master 中对应张量，可能是 pinned 或 pageable。
            destination = self._tensors[name]
            # copied: source.shape -> destination.shape，迁移到 CPU 并转换成 master dtype。
            copied = source.to(device="cpu", dtype=destination.dtype, non_blocking=non_blocking)
            # destination 原地接收最新参数值，保持 pinned/pageable 存储属性不变。
            destination.copy_(copied)

    def evict_from_model(
            self,
            model: nn.Module,
            names: Iterable[str],
    ) -> None:
        """用 meta 参数替换已 materialize 的模型参数。"""
        # params 快照用于按名称定位模型内 Parameter。
        params = dict(model.named_parameters())
        # 逐个参数执行 evict，释放真实 CPU/GPU 存储。
        for name in names:
            # store 必须知道该参数的原始形状和 dtype。
            if name not in self._specs:
                # store 缺失说明调用方请求了未管理的参数。
                raise KeyError(f"Parameter store has no tensor named {name}")
            # 模型中也必须存在该参数，才能替换为 meta。
            if name not in params:
                # 模型缺失说明结构或参数名已变化。
                raise KeyError(f"Model has no parameter named {name}")

            # target 是当前模型参数，可能已经是 meta 或真实 tensor。
            target = params[name]
            # spec 是 CPU master 中保存的目标参数元数据。
            spec = self._specs[name]
            # target_shape 保存模型当前形状，用于和 store 形状比较。
            target_shape = tuple(target.shape)
            # 形状必须匹配；扩词表 padding 已经在 CPU master 创建阶段完成。
            if target_shape != spec.shape:
                # 形状不兼容时不能替换，否则下一次 load 无法恢复正确参数。
                raise ValueError(f"Shape mismatch for {name}: model={tuple(target.shape)} store={spec.shape}")

            # meta tensor dtype 保持当前模型 dtype；若 target 已是 meta，则回退到 spec dtype。
            dtype = target.dtype if not target.is_meta else spec.dtype
            # meta_tensor: target_shape，无真实存储，只保留形状和 dtype。
            meta_tensor = torch.empty(target_shape, device="meta", dtype=dtype)
            # 用 meta Parameter 替换真实 Parameter，同时保留 requires_grad 状态。
            _replace_parameter(model, name, meta_tensor, requires_grad=target.requires_grad)

        # 如果某个 bucket 的可见参数已经全部 evict，则释放该设备侧 bucket storage 引用。
        self._release_materialized_bucket_storages_if_unused(model)

    def _release_materialized_bucket_storages_if_unused(self, model: nn.Module) -> None:
        # 没有设备侧 bucket storage 时无需处理。
        if not self._materialized_bucket_storages:
            return

        # params 读取 evict 后的最新 Parameter 对象。
        params = dict(model.named_parameters())

        # 逐 bucket 检查当前 store 可见参数是否都已回到 meta。
        for bucket_index in tuple(self._materialized_bucket_storages):
            bucket_names = self.bucket_names(bucket_index)
            if not bucket_names:
                self._materialized_bucket_storages.pop(bucket_index, None)
                continue
            if all(name in params and params[name].is_meta for name in bucket_names):
                self._materialized_bucket_storages.pop(bucket_index, None)

    def state_dict(self) -> dict[str, torch.Tensor]:
        # 返回 CPU master 张量克隆，防止调用方修改内部存储。
        return {name: tensor.clone() for name, tensor in self._tensors.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        # missing 是当前 store 需要但 state 中没有的参数名。
        missing = set(self._tensors) - set(state)
        # unexpected 是 state 中多出来但当前 store 不管理的参数名。
        unexpected = set(state) - set(self._tensors)
        # checkpoint 参数集合必须和当前 store 完全一致。
        if missing or unexpected:
            # 集合不一致时不能部分加载，避免 CPU master 状态错位。
            raise ValueError(
                f"Parameter store state mismatch: missing={sorted(missing)} unexpected={sorted(unexpected)}")
        # 逐个参数把 checkpoint 张量复制到当前 CPU master。
        for name, tensor in state.items():
            # tensor: checkpoint dtype/device -> 当前 master dtype/device，同形状 copy_。
            self._tensors[name].copy_(tensor.to(dtype=self._tensors[name].dtype))


def _pack_parameter_tensors_into_buckets(
        tensors: dict[str, torch.Tensor],
        specs: dict[str, ParameterSpec],
        *,
        bucket_max_bytes: int,
) -> tuple[dict[str, torch.Tensor], dict[str, ParameterSpec], ParameterBucketLayout, tuple[torch.Tensor, ...]]:
    # groups 是按 bucket_max_bytes 和参数插入顺序排列的参数名分组。
    groups = _parameter_bucket_groups_by_bytes(
        tensors,
        bucket_max_bytes=bucket_max_bytes,
    )
    # packed_tensors 保存每个参数在连续 bucket storage 中的 view。
    packed_tensors: dict[str, torch.Tensor] = {}
    # packed_specs 会同步 pinned 状态。
    packed_specs: dict[str, ParameterSpec] = {}
    # bucket_storages 保存每个 bucket 的 uint8 CPU storage。
    bucket_storages: list[torch.Tensor] = []
    # bucket_specs_by_name 保存全局参数到 bucket spec 的映射。
    bucket_specs_by_name: dict[str, ParameterBucketTensorSpec] = {}
    # pending_buckets 先暂存不含 prev/next 的数据，最后统一补链。
    pending_buckets: list[tuple[tuple[str, ...], tuple[int, ...], tuple[ParameterBucketTensorSpec, ...], int]] = []

    # 逐 bucket 打包参数。
    for bucket_index, names in enumerate(groups):
        # offset 是 bucket 内下一个参数可写入的字节位置。
        offset = 0
        # tensor_specs 累积当前 bucket 的参数 view 元数据。
        tensor_specs: list[ParameterBucketTensorSpec] = []
        # layer_indices 记录当前 bucket 覆盖的主干层。
        layer_indices = tuple(
            sorted(
                {
                    int(specs[name].layer_index)
                    for name in names
                    if specs[name].layer_index is not None
                }
            )
        )
        # 先计算每个参数 offset 和 bucket 总大小。
        for name in names:
            # tensor 必须存在且在 CPU。
            tensor = tensors[name]
            if tensor.device.type != "cpu":
                # CPU master bucket 不能接收非 CPU tensor。
                raise RuntimeError(f"Cannot pack non-CPU tensor {name} into CPU master bucket")
            # 打包前要求 contiguous，避免 view 语义和实际 storage 不一致。
            source = tensor.contiguous()
            # 如果 contiguous 产生新张量，用它替换本地来源。
            tensors[name] = source
            # item_size 用于 offset 对齐。
            item_size = source.element_size()
            # offset 按 dtype 字节数对齐，保证 uint8 storage 可以 view 成原 dtype。
            offset = _align_to(offset, item_size)
            # num_bytes 是当前参数字节数。
            num_bytes = source.numel() * item_size
            # 保存参数 view spec。
            tensor_spec = ParameterBucketTensorSpec(
                name=name,
                shape=tuple(source.shape),
                dtype=source.dtype,
                numel=source.numel(),
                layer_index=specs[name].layer_index,
                bucket_index=bucket_index,
                offset_bytes=offset,
                num_bytes=num_bytes,
            )
            tensor_specs.append(tensor_spec)
            bucket_specs_by_name[name] = tensor_spec
            # 前进到下一个参数。
            offset += num_bytes

        # bucket_bytes 是当前 bucket 的连续 storage 长度。
        bucket_bytes = offset
        # 如果该 bucket 所有源参数都已 pinned，则尝试创建 pinned storage。
        should_pin_bucket = bool(names) and all(tensors[name].is_pinned() for name in names)
        # 分配 bucket storage。
        storage = _empty_cpu_uint8_storage(bucket_bytes, pin_memory=should_pin_bucket)
        # 把每个源参数复制到 storage view，并把 _tensors 替换为 view。
        for tensor_spec in tensor_specs:
            # view 是 CPU master 参数真正持有的 storage view。
            view = _parameter_bucket_storage_view(storage, tensor_spec)
            # copy_ 保存原参数值。
            view.copy_(tensors[tensor_spec.name])
            # 保存 view。
            packed_tensors[tensor_spec.name] = view
            # spec 的 pinned 状态以最终 storage view 为准。
            packed_specs[tensor_spec.name] = replace(specs[tensor_spec.name], pinned=view.is_pinned())
        # 保存 bucket storage。
        bucket_storages.append(storage)
        # 暂存 bucket 元数据。
        pending_buckets.append((tuple(names), layer_indices, tuple(tensor_specs), bucket_bytes))

    # 构造带 prev/next 指针的 bucket 链。
    buckets: list[ParameterBucket] = []
    for index, (names, layer_indices, tensor_specs, total_bytes) in enumerate(pending_buckets):
        # 前后 bucket 指针用于链式 H2D/D2H 调度。
        prev_index = index - 1 if index > 0 else None
        next_index = index + 1 if index + 1 < len(pending_buckets) else None
        buckets.append(
            ParameterBucket(
                index=index,
                names=names,
                layer_indices=layer_indices,
                tensor_specs=tensor_specs,
                total_bytes=total_bytes,
                prev_bucket_index=prev_index,
                next_bucket_index=next_index,
            )
        )
    # 返回打包后的 view store。
    return (
        packed_tensors,
        packed_specs,
        ParameterBucketLayout(buckets=tuple(buckets), specs_by_name=bucket_specs_by_name),
        tuple(bucket_storages),
    )


def _build_external_parameter_bucket_layout(
        tensors: dict[str, torch.Tensor],
        specs: dict[str, ParameterSpec],
        *,
        bucket_max_bytes: int,
) -> ParameterBucketLayout:
    # 外部 layout 只建立 offset 元数据，不重新分配 storage。
    groups = _parameter_bucket_groups_by_bytes(
        tensors,
        bucket_max_bytes=bucket_max_bytes,
    )
    buckets: list[ParameterBucket] = []
    specs_by_name: dict[str, ParameterBucketTensorSpec] = {}
    for bucket_index, names in enumerate(groups):
        # offset 是虚拟 bucket 内字节位置。
        offset = 0
        tensor_specs: list[ParameterBucketTensorSpec] = []
        layer_indices = tuple(
            sorted(
                {
                    int(specs[name].layer_index)
                    for name in names
                    if specs[name].layer_index is not None
                }
            )
        )
        for name in names:
            tensor = tensors[name]
            item_size = tensor.element_size()
            offset = _align_to(offset, item_size)
            num_bytes = tensor.numel() * item_size
            tensor_spec = ParameterBucketTensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                numel=tensor.numel(),
                layer_index=specs[name].layer_index,
                bucket_index=bucket_index,
                offset_bytes=offset,
                num_bytes=num_bytes,
            )
            tensor_specs.append(tensor_spec)
            specs_by_name[name] = tensor_spec
            offset += num_bytes
        buckets.append(
            ParameterBucket(
                index=bucket_index,
                names=tuple(names),
                layer_indices=layer_indices,
                tensor_specs=tuple(tensor_specs),
                total_bytes=offset,
                prev_bucket_index=bucket_index - 1 if bucket_index > 0 else None,
                next_bucket_index=bucket_index + 1 if bucket_index + 1 < len(groups) else None,
            )
        )
    return ParameterBucketLayout(buckets=tuple(buckets), specs_by_name=specs_by_name)


def _parameter_bucket_groups_by_bytes(
        tensors: dict[str, torch.Tensor],
        *,
        bucket_max_bytes: int,
) -> tuple[tuple[str, ...], ...]:
    # bucket_max_bytes 是单个 bucket 的目标上限，必须为正数。
    if bucket_max_bytes <= 0:
        raise ValueError("bucket_max_bytes must be positive")

    # groups 收集已经完成的 bucket，每个 bucket 是一组参数名。
    groups: list[tuple[str, ...]] = []
    # current_names 是正在填充的当前 bucket 参数名。
    current_names: list[str] = []
    # current_bytes 是当前 bucket 已占用的对齐后字节数。
    current_bytes = 0
    # 按 tensors 插入顺序扫描，保持参数在 bucket 链中的顺序稳定。
    for name, tensor in tensors.items():
        # item_size 是当前 tensor dtype 的单元素字节数。
        item_size = tensor.element_size()
        # 新 tensor 的起始位置按 item_size 对齐，保证后续可从 uint8 storage 建 typed view。
        aligned_offset = _align_to(current_bytes, item_size)
        # tensor_bytes 是当前 tensor 的真实数据字节数，不包含前面对齐 padding。
        tensor_bytes = tensor.numel() * item_size
        # next_bytes 是把当前 tensor 放进当前 bucket 后的总字节数。
        next_bytes = aligned_offset + tensor_bytes
        # 当前 bucket 非空且加入该 tensor 会超出上限时，先结束当前 bucket。
        if current_names and next_bytes > bucket_max_bytes:
            # 固化当前 bucket。
            groups.append(tuple(current_names))
            # 开启新 bucket。
            current_names = []
            current_bytes = 0
            # 新 bucket 第一个 tensor 从 offset 0 开始。
            aligned_offset = 0
            next_bytes = tensor_bytes
        # 把当前 tensor 放入当前 bucket。
        current_names.append(name)
        # 更新当前 bucket 占用字节数。
        current_bytes = next_bytes
    # 循环结束后，如果最后一个 bucket 非空，需要补充到结果里。
    if current_names:
        groups.append(tuple(current_names))
    # 返回不可变 tuple，避免调用方修改分桶结果。
    return tuple(groups)


def _empty_cpu_uint8_storage(size_bytes: int, *, pin_memory: bool) -> torch.Tensor:
    # 空 bucket 仍返回长度 0 storage。
    if size_bytes < 0:
        # 负容量无意义。
        raise ValueError("size_bytes cannot be negative")
    # 需要 pinned 时先尝试 pinned 分配。
    if pin_memory:
        try:
            # uint8 storage 的 numel 就是字节数。
            storage = torch.empty(size_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            # 只有实际 pinned 才接受。
            if storage.is_pinned():
                return storage
        except RuntimeError:
            # 兼容无 CUDA/pinned allocator 的测试环境，回退到普通 CPU storage。
            pass
    # 普通 pageable CPU storage。
    return torch.empty(size_bytes, dtype=torch.uint8, device="cpu")


def _empty_cpu_uint8_storage_strict(size_bytes: int, *, pin_memory: bool) -> torch.Tensor:
    # 严格分配用于生产 H2D staging；请求 pinned 时不允许回退到 pageable。
    if size_bytes < 0:
        raise ValueError("size_bytes cannot be negative")
    try:
        storage = torch.empty(size_bytes, dtype=torch.uint8, device="cpu", pin_memory=pin_memory)
    except RuntimeError as exc:
        raise RuntimeError("Failed to allocate CPU bucket staging storage") from exc
    if pin_memory and not storage.is_pinned():
        raise RuntimeError("CPU bucket staging storage is not pinned")
    return storage


def _parameter_bucket_storage_view(storage: torch.Tensor, spec: ParameterBucketTensorSpec) -> torch.Tensor:
    # end 是参数 view 的右开字节位置。
    end = spec.offset_bytes + spec.num_bytes

    # 越界说明 layout 和 storage 不匹配。
    if spec.offset_bytes < 0 or end > storage.numel():
        raise RuntimeError(f"Parameter bucket spec exceeds storage: {spec.name}")

    # 将 uint8 storage 解释回参数 dtype/shape。
    return storage[spec.offset_bytes:end].view(spec.dtype).view(spec.shape)


def _numel_from_shape(shape: tuple[int, ...]) -> int:
    # 形状为空 tuple 表示标量，numel 为 1。
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return numel


def _plan_bucket_pinning_by_budget(
        store: CpuMasterParameterStore,
        budget_bytes: int,
        *,
        preferred_layer_indices: Iterable[int] | None,
) -> ParameterPinningPlan:
    # selected 保存预算内的 bucket 参数名。
    selected: list[str] = []
    # skipped 保存预算外的 bucket 参数名。
    skipped: list[str] = []
    # used 累计新增 pinned bucket 字节。
    used = 0
    # skipped_bytes 累计跳过 bucket 字节。
    skipped_bytes = 0
    # seen_buckets 避免同一 bucket 被多个参数重复处理。
    seen_buckets: set[int] = set()
    # 按原有 pinning 优先级遍历参数名。
    for name in _pinning_order(store._specs, preferred_layer_indices=preferred_layer_indices):
        # 当前 store 不含该参数时跳过。
        if name not in store._tensors:
            continue
        # 找到该参数所在 bucket。
        bucket = store.bucket_layout.bucket_for_name(name)
        # 每个 bucket 只处理一次。
        if bucket.index in seen_buckets:
            continue
        seen_buckets.add(bucket.index)
        # bucket_names 只包含当前 store 可见参数。
        bucket_names = tuple(item for item in bucket.names if item in store._tensors)
        # 已 pinned 的 bucket 不消耗新增预算。
        storage = store.bucket_storage(bucket.index)
        bucket_bytes = storage.numel()
        if storage.is_pinned():
            selected.extend(bucket_names)
            continue
        # 预算足够时选择整个 bucket。
        if used + bucket_bytes <= budget_bytes:
            selected.extend(bucket_names)
            used += bucket_bytes
        # 预算不足时跳过整个 bucket。
        else:
            skipped.extend(bucket_names)
            skipped_bytes += bucket_bytes
    # 返回 bucket 级 pinning 计划。
    return ParameterPinningPlan(
        names=tuple(selected),
        pinned_bytes=used,
        skipped_names=tuple(skipped),
        skipped_bytes=skipped_bytes,
    )


def _pin_buckets_by_plan(store: CpuMasterParameterStore, plan: ParameterPinningPlan) -> ParameterPinningPlan:
    # plan names 映射到唯一 bucket。
    bucket_indices = []
    seen: set[int] = set()
    for name in plan.names:
        # 忽略当前 store 不存在的参数。
        if name not in store._tensors:
            continue
        bucket_index = store.bucket_layout.specs_by_name[name].bucket_index
        if bucket_index not in seen:
            seen.add(bucket_index)
            bucket_indices.append(bucket_index)
    # pinned_bytes 统计本次真正新增 pinned storage 字节。
    pinned_bytes = 0
    # applied_names 记录实际被保持在 pinned bucket 的参数。
    applied_names: list[str] = []
    # 逐 bucket 转 pinned。
    for bucket_index in bucket_indices:
        # 当前 bucket storage。
        storage = store._bucket_storages[bucket_index]
        # 未 pinned 时复制到 pinned storage。
        if not storage.is_pinned():
            pinned_storage = storage.pin_memory()
            if not pinned_storage.is_pinned():
                # 生产路径不能静默退回 pageable。
                raise RuntimeError(f"Failed to pin parameter bucket {bucket_index}")
            # 替换 bucket storage。
            storages = list(store._bucket_storages)
            storages[bucket_index] = pinned_storage
            store._bucket_storages = tuple(storages)
            # 重新绑定当前 store 可见的参数 view。
            storage = pinned_storage
            pinned_bytes += storage.numel()
        # 更新该 bucket 内参数 view 和 pinned spec。
        for tensor_spec in store.bucket_layout.buckets[bucket_index].tensor_specs:
            if tensor_spec.name not in store._tensors:
                continue
            store._tensors[tensor_spec.name] = _parameter_bucket_storage_view(storage, tensor_spec)
            if not store._specs[tensor_spec.name].pinned:
                store._specs[tensor_spec.name] = replace(store._specs[tensor_spec.name], pinned=True)
            applied_names.append(tensor_spec.name)
    # 返回实际 pinning 结果。
    return ParameterPinningPlan(
        names=tuple(applied_names),
        pinned_bytes=pinned_bytes,
        skipped_names=plan.skipped_names,
        skipped_bytes=plan.skipped_bytes,
    )


def _align_to(value: int, alignment: int) -> int:
    # alignment <= 1 时无需对齐。
    if alignment <= 1:
        return value
    # 已对齐则返回原值，否则补齐到下一个 alignment 边界。
    remainder = value % alignment
    return value if remainder == 0 else value + alignment - remainder


def _replace_parameter(model: nn.Module, name: str, tensor: torch.Tensor, *, requires_grad: bool) -> None:
    # module 从根模型开始，逐段走到直接持有目标参数的子模块。
    module = model
    # 带点号的参数名需要先拆分模块路径和直接参数名。
    if "." in name:
        # module_path 是父模块路径，parameter_name 是最终参数字段名。
        module_path, parameter_name = name.rsplit(".", 1)

        # 逐级 getattr 走到父模块。
        for part in module_path.split("."):
            # 更新 module 指向下一层子模块。
            module = getattr(module, part)

    # 没有点号时，参数直接挂在根模型上。
    else:
        # 根模块直接持有该参数名。
        parameter_name = name

    # 目标字段必须是该模块的直接 parameter，不能误替换普通属性。
    if parameter_name not in module._parameters:
        # 直接失败，避免 setattr 把非参数字段变成 Parameter。
        raise KeyError(f"{name} is not a direct parameter of {module.__class__.__name__}")

    # 用新的 Parameter 替换旧参数，并保留调用方指定的 requires_grad。
    setattr(module, parameter_name, nn.Parameter(tensor, requires_grad=requires_grad))


def _pinning_order(
        specs: dict[str, ParameterSpec],
        *,
        preferred_layer_indices: Iterable[int] | None = None,
) -> tuple[str, ...]:
    # preferred_rank 把优先 layer 映射到排序名次。
    preferred_rank = (
        {}
        if preferred_layer_indices is None
        else {int(layer_index): rank for rank, layer_index in enumerate(preferred_layer_indices)}
    )
    # 按 group、rank、name 排序，优先当前窗口层，再其他主干层，最后非主干。
    return tuple(
        sorted(
            specs,
            key=lambda name: (
                _pinning_layer_group(specs[name], preferred_rank),
                _pinning_layer_rank(specs[name], preferred_rank),
                name,
            ),
        )
    )


def _pinning_layer_group(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
    # 非主干参数放在最后 pin，避免挤占主干 H2D 热路径预算。
    if spec.layer_index is None:
        # group=2 表示最低优先级。
        return 2
    # 当前窗口或用户偏好的 layer 放在最高优先级。
    if int(spec.layer_index) in preferred_rank:
        # group=0 表示优先 pin。
        return 0
    # 其他主干 layer 居中排序。
    return 1


def _pinning_layer_rank(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
    # 非主干没有 layer 顺序，返回 -1 仅作为组内稳定排序的一部分。
    if spec.layer_index is None:
        # 非主干最终还会由 name 排序稳定输出。
        return -1
    # layer_index 是主干层下标。
    layer_index = int(spec.layer_index)
    # 偏好 layer 使用 preferred_rank，否则按自然 layer 下标排序。
    return preferred_rank.get(layer_index, layer_index)
