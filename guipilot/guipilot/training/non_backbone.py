from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_lora import LoRALinear
from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training.layers import is_lora_parameter_name, parameter_layer_index
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec
from guipilot.training.safetensors_manifest import (
    SafetensorsModelManifest,
    build_safetensors_manifest,
    load_cpu_master_store_from_safetensors,
)


@dataclass(frozen=True, slots=True)
class ResidentParameterLoadStats:
    # tensor_count 是实际加载到 CpuMasterParameterStore 的 tensor 数量。
    tensor_count: int

    # source_params 是 resident CPU master store 中全部参数元素数，包含官方权重和本地 resident 参数。
    source_params: int

    # materialized_params 是按目标模型形状实际 materialize 的参数元素数。
    materialized_params: int

    # padded_tensor_count 统计因扩展词表等原因需要首维 padding 的 tensor 数量。
    padded_tensor_count: int

    # skipped_tensor_count 是 manifest 中无法映射到当前模型参数的非主干 tensor 数量。
    skipped_tensor_count: int

    # expected_materialized_bytes 是按 dtype 估算的设备侧常驻字节数。
    expected_materialized_bytes: int

    # load_seconds 是从 safetensors 读取到 CPU store 的耗时。
    load_seconds: float

    # materialize_seconds 是从 CPU store 加载到模型设备的耗时。
    materialize_seconds: float

    @property
    def expected_materialized_gb(self) -> float:
        # 以十进制 GB 展示预期 materialize 体积。
        return self.expected_materialized_bytes / 1_000_000_000


@dataclass(slots=True)
class ResidentParameterStore:
    """绑定 resident CPU master store、加载统计和本次权重来源 manifest。"""

    # store 保存 LoRA、Qwen 非主干模块和 GUI 自有模块的 CPU master copy。
    store: CpuMasterParameterStore

    # stats 保存本次 resident 参数加载和设备常驻统计。
    stats: ResidentParameterLoadStats

    # source_manifest 是本次参数加载使用的模型权重目录清单，后续冻结主干和 resident manager 直接复用。
    source_manifest: SafetensorsModelManifest

    @property
    def names(self) -> tuple[str, ...]:
        # names 透传 store 中的参数名。
        return self.store.names


def load_qwen_resident_parameters(
        model: nn.Module,
        *,
        model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        include_qwen_visual: bool = True,
        model_name_prefix: str = "qwen.",
        name_mapping: QwenWeightNameMapping | None = None,
        master_dtype: torch.dtype = torch.float32,
) -> ResidentParameterStore:
    """从一个 HF 兼容模型目录加载全部 resident 参数，并保留可复用的权重 manifest。"""

    # source_manifest 只读取一次模型 index/header；调用方会把它继续交给冻结主干和 resident manager。
    source_manifest = build_safetensors_manifest(model_path)

    # 复用 manifest 版本的加载逻辑。
    return load_resident_parameters_from_manifest(
        model,
        manifest=source_manifest,
        device=device,
        dtype=dtype,
        include_qwen_visual=include_qwen_visual,
        model_name_prefix=model_name_prefix,
        name_mapping=name_mapping,
        master_dtype=master_dtype,
    )


def load_resident_parameters_from_manifest(
        model: nn.Module,
        *,
        manifest: SafetensorsModelManifest,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        include_qwen_visual: bool = True,
        model_name_prefix: str = "qwen.",
        name_mapping: QwenWeightNameMapping | None = None,
        master_dtype: torch.dtype = torch.float32,
) -> ResidentParameterStore:
    """从已解析 manifest 加载 LoRA、Qwen 非主干参数和 GUI 自有参数。"""

    # ------------------------------- 建立目标模型参数索引 -------------------------------
    # 当前模型参数用于筛掉 manifest 中不属于本模型的 tensor，并提供目标 shape。
    model_parameters = dict(model.named_parameters())

    # model_parameter_names 用于快速判断映射后的参数是否存在于当前模型。
    model_parameter_names = set(model_parameters)

    # weight_name_mapping 将 safetensors 原始权重名映射到 GuiVLAModel 参数名。
    weight_name_mapping = name_mapping \
        if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)

    # selected_manifest_names 保存需要从官方/base safetensors 读取的原始 tensor 名。
    selected_manifest_names: list[str] = []

    # selected_model_parameter_names 保存映射后的模型参数名，用来避免 GUI 本地参数重复补入。
    selected_model_parameter_names: set[str] = set()

    # target_shapes_by_model_name 让 CPU master 创建阶段就按模型形状补齐扩词表参数。
    target_shapes_by_model_name: dict[str, tuple[int, ...]] = {}

    # model_name_overrides 记录“manifest 原名已经等于模型参数名”的特殊映射。
    model_name_overrides: dict[str, str] = {}

    # skipped_tensor_count 统计 manifest 中非主干但当前模型没有对应参数的 tensor。
    skipped_tensor_count = 0

    # padded_source_tensor_count 统计在 CPU master 创建阶段执行首维 padding 的官方权重数量。
    padded_source_tensor_count = 0

    # ------------------------------- 选择 Resident 权重条目 -------------------------------
    # 只选择非 decoder layer 参数和 LoRA 参数；base 主干 layer 参数由 resident manager 按需加载。
    for entry in manifest.entries.values():
        # LoRA 虽然挂在 layer 路径下，但属于 resident 训练参数，不能交给冻结主干 loader。
        entry_is_lora = is_lora_parameter_name(entry.name)

        # 跳过非 LoRA 的主干 decoder layer 参数，主干冻结参数由滚动 resident manager 处理。
        if entry.layer_index is not None and not entry_is_lora:
            continue

        # include_qwen_visual=False 时跳过 Qwen 原生视觉塔；GUI memory_encoder/bridge 不受该开关影响。
        if not include_qwen_visual and ".visual" in entry.name:
            continue

        # 默认映射把 HF Qwen 外部权重名转换为 GuiVLAModel 内部参数名，通常会补上 qwen. 前缀。
        model_parameter_name = weight_name_mapping.model_parameter_name(entry.name)

        # 项目导出的 resume artifact 可能已直接使用内部参数名，例如 memory_encoder 或 memory_bridge。
        if model_parameter_name not in model_parameter_names and entry.name in model_parameter_names:
            # 内部参数名无需再次映射，直接作为 CPU master store 的最终名称。
            model_parameter_name = entry.name

            # 把这个原名到本地名的关系传给底层 bucket loader。
            model_name_overrides[entry.name] = entry.name

        # 映射后仍不存在于当前模型，说明该 tensor 不属于当前生产模型结构。
        if model_parameter_name not in model_parameter_names:
            # 记录被跳过的可选/未实例化原生权重，冻结 passthrough store 会在另一条路径保留它们。
            skipped_tensor_count += 1
            continue

        # selected_manifest_names 仍保存 safetensors 原名，方便底层按 shard 读取。
        selected_manifest_names.append(entry.name)

        # selected_model_parameter_names 保存模型名，供后续判断 GUI 自有参数是否缺失。
        selected_model_parameter_names.add(model_parameter_name)

        # target_shape 是当前模型参数的真实形状，例如 GUI token 扩展后的 embedding/lm_head 行数。
        target_shape = tuple(model_parameters[model_parameter_name].shape)

        # 把目标形状交给 safetensors loader，让 CPU master bucket 创建时就按模型形状分配。
        # 后续 load_to_model 只允许同形状 bucket materialize，不再在 GPU 侧临时 padding。
        target_shapes_by_model_name[model_parameter_name] = target_shape

        # manifest 形状与目标模型不同时进入受限的首维扩展检查。
        if tuple(entry.shape) != target_shape:
            # 形状不一致只允许首维从 checkpoint 行数扩展到当前模型行数；其它维度必须完全一致。
            if not _can_pad_first_dim_at_master_creation(tuple(entry.shape), target_shape):
                raise ValueError(
                    f"Cannot pre-pad {model_parameter_name}: source={entry.shape} target={target_shape}"
                )

            # padded_source_tensor_count 只统计 CPU master 初始化阶段发生的预 padding tensor。
            padded_source_tensor_count += 1

    # ------------------------------- 补入本地初始化参数 -------------------------------
    # GUI 自有 openpilot_like/bridge 和首次训练 LoRA 若不在权重中，就本地初始化后补进同一 CPU bucket store。
    extra_model_specs, extra_model_loaders = _missing_resident_local_training_specs_and_loaders(
        model,
        selected_model_parameter_names=selected_model_parameter_names,
        dtype=master_dtype,
    )

    # ------------------------------- 构建 CPU Store 并写入设备 -------------------------------
    # 解析目标设备。
    resolved_device = _resolve_device(device)

    # 从 safetensors 读取 selected 参数到 CPU master store。
    load_started_at = perf_counter()

    # 底层 loader 会把官方权重、LoRA 和 GUI 本地参数一起打包成连续 CPU bucket。
    resident_store = load_cpu_master_store_from_safetensors(
        manifest,
        names=selected_manifest_names,
        dtype=master_dtype,
        model_name_prefix=model_name_prefix,
        name_mapping=weight_name_mapping,
        model_name_overrides=model_name_overrides,
        target_shapes_by_model_name=target_shapes_by_model_name,
        extra_model_specs=extra_model_specs,
        extra_model_loaders=extra_model_loaders,
    )

    # load_seconds 覆盖权重读取、本地参数初始化和连续 CPU bucket 填充。
    load_seconds = perf_counter() - load_started_at

    # 预估 resident 参数在目标设备上的真实字节数和参数量，并再次校验 CPU store 与模型形状一致。
    expected_materialized_bytes, materialized_parameter_count = _materialization_plan(
        model,
        resident_store,
        dtype,
    )

    # materialize_started_at 记录 resident 参数从 CPU master 写入目标设备的耗时起点。
    materialize_started_at = perf_counter()

    # --------------------------- CPU store 参数 写入GPU ---------------------------

    # 把 LoRA、Qwen 非主干参数和 GUI 自有参数一次性 materialize 到训练设备。
    resident_store.load_to_model(
        model,
        resident_store.names,
        device=resolved_device,
        dtype=dtype,
    )

    # CUDA load_to_model 是异步拷贝，必须同步后再统计 materialize_seconds。
    if resolved_device.type == "cuda":
        # 等待所有 resident 参数 H2D 完成，防止耗时统计只覆盖 enqueue。
        torch.cuda.synchronize(resolved_device)

    # 同步完成后得到包含真实 CUDA copy 的 materialize 耗时。
    materialize_seconds = perf_counter() - materialize_started_at

    # ------------------------------- 汇总加载结果 -------------------------------
    # 汇总加载统计并返回 resident store。
    load_stats = ResidentParameterLoadStats(
        # tensor_count 是最终进入 CPU bucket store 的 tensor 数，包含补入的 GUI 本地参数。
        tensor_count=len(resident_store.names),

        # source_params 是 bucket store 中所有参数元素数，包含官方权重和本地初始化权重。
        source_params=resident_store.summary().total_params,

        # materialized_params 是目标模型实际参数元素数，扩展词表 padding 后可能大于 source。
        materialized_params=materialized_parameter_count,

        # padded_tensor_count 记录 embedding/lm_head 等首维扩展导致的 padding tensor 数。
        padded_tensor_count=padded_source_tensor_count,

        # skipped_tensor_count 保留 manifest 中被当前模型结构跳过的 resident 候选 tensor 数。
        skipped_tensor_count=skipped_tensor_count,

        # expected_materialized_bytes 是按目标 dtype 估计的设备侧常驻字节数。
        expected_materialized_bytes=expected_materialized_bytes,

        # load_seconds 是读取/初始化并写入 CPU bucket 的耗时。
        load_seconds=load_seconds,

        # materialize_seconds 是从 CPU bucket 写入模型设备参数的耗时。
        materialize_seconds=materialize_seconds,
    )

    # source_manifest 随 store 返回，避免同一 Runtime 初始化链再次扫描模型 index/header。
    return ResidentParameterStore(
        store=resident_store,
        stats=load_stats,
        source_manifest=manifest,
    )


def _materialization_plan(
        model: nn.Module,
        resident_store: CpuMasterParameterStore,
        parameter_dtype: torch.dtype,
) -> tuple[int, int]:
    # params 用于查询目标模型参数形状。
    params = dict(model.named_parameters())

    # element_size 按目标 dtype 计算单元素字节数。
    element_size = torch.empty((), dtype=parameter_dtype).element_size()

    # total_params 累计 resident store 中目标模型参数的元素数。
    total_params = 0

    # 遍历 store 中每个参数，确认能装入模型目标形状。
    for name in resident_store.names:
        # store 中出现模型不存在的参数说明名称映射或本地参数补入逻辑错误。
        if name not in params:
            raise KeyError(f"Model has no parameter named {name}")

        # target_shape 是当前模型参数形状，source_shape 是 checkpoint tensor 形状。
        target_shape = tuple(params[name].shape)

        # source_shape 是 CPU master 创建阶段完成 padding 后的最终 store view 形状。
        source_shape = tuple(resident_store.tensor(name).shape)

        # target_numel 是模型最终形状对应的参数元素数。
        target_numel = params[name].numel()

        # 累加本次会常驻目标设备的参数元素数。
        total_params += target_numel

        # CPU master 创建阶段已经完成 padding；这里不再允许 materialize 时临时补形状。
        if source_shape != target_shape:
            raise ValueError(f"Cannot load {name}: source={source_shape} target={target_shape}")

    # 返回预期设备字节数和目标参数元素数；padding 已在 CPU master 创建阶段完成。
    return total_params * element_size, total_params


def _can_pad_first_dim_at_master_creation(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
    # CPU master 只允许扩词表这类首维变长；其它形状差异说明模型和权重不匹配。
    return (
            len(source_shape) == len(target_shape)
            and len(source_shape) > 0
            and source_shape[0] <= target_shape[0]
            and source_shape[1:] == target_shape[1:]
    )


def _missing_resident_local_training_specs_and_loaders(
        model: nn.Module,
        *,
        selected_model_parameter_names: set[str],
        dtype: torch.dtype,
) -> tuple[dict[str, ParameterSpec], dict[str, Callable[[], torch.Tensor]]]:
    # 官方 Qwen safetensors 之外的 resident 训练参数，初始训练时必须补入同一 bucket store。
    extra_specs: dict[str, ParameterSpec] = {}

    # extra_loaders 延迟提供真实 tensor；这样 bucket storage 先统一分配，再逐个初始化并写入。
    extra_loaders: dict[str, Callable[[], torch.Tensor]] = {}

    # openpilot_like 历史视觉编码器和 bridge 是 GUI VLA 自有参数，不属于官方 Qwen safetensors。
    for module_name in ("memory_encoder", "memory_bridge"):

        # 读取 GuiVLAModel 上对应子模块；测试模型或裁剪模型可能没有这些模块。
        module = getattr(model, module_name, None)
        if module is None:
            continue

        # 遍历模块内每个参数，同时拿到参数所属的叶子模块，用于后续按类型初始化。
        for parameter_name, owner_module, leaf_name, parameter in _owned_module_parameters(module):

            # model_name 是完整模型参数名，例如 memory_encoder.stem.weight。
            model_name = f"{module_name}.{parameter_name}"

            # 如果 checkpoint/resident 权重里已经有同名参数，就不要再生成本地初始化版本。
            if model_name in selected_model_parameter_names:
                continue

            # ParameterSpec 只记录 bucket 布局需要的元信息，不分配真实参数存储。
            extra_specs[model_name] = ParameterSpec(
                name=model_name,
                shape=tuple(parameter.shape),
                dtype=dtype,
                numel=int(parameter.numel()),
                layer_index=parameter_layer_index(model_name),
                pinned=False,
            )

            # loader 在 CpuMasterParameterStore 填充 bucket 时才被调用，返回一个 CPU tensor 写入连续 storage。
            extra_loaders[model_name] = _make_gui_local_parameter_loader(
                owner_module=owner_module,
                leaf_name=leaf_name,
                parameter=parameter,
                dtype=dtype,
            )

    # named_modules 用于从 lora_a/lora_b 参数名反查 LoRALinear 模块对象。
    modules_by_name = dict(model.named_modules())

    # LoRA adapter 挂在 Qwen layer 路径下，但它是 resident 训练参数，不来自官方 safetensors。
    for model_name, parameter in model.named_parameters():
        # 非 LoRA 参数已经由 manifest 或 GUI 本地模块分支处理。
        if not is_lora_parameter_name(model_name):
            continue

        # resume artifact 已包含该 LoRA 参数时直接使用权重，不再生成随机初始化 loader。
        if model_name in selected_model_parameter_names:
            continue

        # module_name/leaf_name 分别是 LoRALinear 模块路径和 lora_a/lora_b 参数叶子名。
        module_name, leaf_name = model_name.rsplit(".", 1)

        # owner_module 用于核验参数归属并选择正确的 LoRA 初始化规则。
        owner_module = modules_by_name[module_name]

        if not isinstance(owner_module, LoRALinear):
            # 参数名符合 LoRA 协议但归属模块类型不正确，说明模型结构已经偏离当前加载约定。
            raise RuntimeError(f"LoRA parameter owner is not LoRALinear: {model_name}")

        # LoRA ParameterSpec 进入与其它 resident 参数相同的连续 CPU bucket 布局。
        extra_specs[model_name] = ParameterSpec(
            name=model_name,
            shape=tuple(parameter.shape),
            dtype=dtype,
            numel=int(parameter.numel()),
            layer_index=parameter_layer_index(model_name),
            pinned=False,
        )

        # loader 在首次训练时初始化 LoRA，在 resume 路径则不会创建到这里。
        extra_loaders[model_name] = _make_lora_parameter_loader(
            parameter=parameter,
            leaf_name=leaf_name,
            dtype=dtype,
        )

    # 返回两张同 key 的表：spec 负责布局，loader 负责生成或读取实际数值。
    return extra_specs, extra_loaders


def _make_lora_parameter_loader(
        *,
        parameter: nn.Parameter,
        leaf_name: str,
        dtype: torch.dtype,
) -> Callable[[], torch.Tensor]:
    # 已 materialize 的 LoRA 参数通常来自测试或恢复路径，直接复制当前值。
    if not parameter.is_meta:
        return lambda: parameter.detach().to(device="cpu", dtype=dtype).clone()

    # meta LoRA 参数没有 storage；在 CPU bucket 填充阶段按 LoRA 约定初始化。
    shape = tuple(parameter.shape)

    def load() -> torch.Tensor:
        # LoRA 初始化先用 fp32，避免低精度随机初始化质量受 CPU bf16 路径影响。
        tensor = torch.empty(shape, device="cpu", dtype=torch.float32)
        if leaf_name == "lora_a":
            # lora_a 使用 kaiming_uniform，匹配 LoRALinear 非 meta 构造路径。
            nn.init.kaiming_uniform_(tensor, a=math.sqrt(5))
        elif leaf_name == "lora_b":
            # lora_b 置零，使初始 LoRA delta 为 0，不改变 base 模型输出。
            nn.init.zeros_(tensor)
        else:
            # 出现其它 LoRA 参数名说明 LoRALinear 结构变更，需要显式补初始化规则。
            raise RuntimeError(f"Unsupported LoRA parameter leaf: {leaf_name}")
        return tensor.to(dtype=dtype)

    # 返回延迟 loader，让 CpuMasterParameterStore 统一先分配 bucket 再填充。
    return load


def _owned_module_parameters(module: nn.Module) -> tuple[tuple[str, nn.Module, str, nn.Parameter], ...]:
    # named_parameters() 只给完整路径；这里额外保留“参数归属的叶子模块”，用于按 Linear/Conv/Norm 语义初始化。
    owned: list[tuple[str, nn.Module, str, nn.Parameter]] = []

    # named_modules() 逐层返回子模块；module_prefix 是该子模块相对 module 的路径。
    for module_prefix, child in module.named_modules():

        # recurse=False 只取 child 自己直接持有的参数，避免子孙参数被重复收集。
        for leaf_name, parameter in child.named_parameters(recurse=False):
            # parameter_name 是完整局部参数名，例如 stage0.0.token_mixer.0.weight。
            parameter_name = f"{module_prefix}.{leaf_name}" if module_prefix else leaf_name

            # child/leaf_name 保留参数归属关系，后续可判断它是 Linear.weight 还是 Norm.bias。
            owned.append((parameter_name, child, leaf_name, parameter))

    # 返回 tuple，避免调用方误改收集结果。
    return tuple(owned)


def _make_gui_local_parameter_loader(
        *,
        owner_module: nn.Module,
        leaf_name: str,
        parameter: nn.Parameter,
        dtype: torch.dtype,
) -> Callable[[], torch.Tensor]:
    # 非 meta 参数说明调用方传入的是已 materialize/恢复后的 GUI 模块，直接把当前值写入 bucket。
    if not parameter.is_meta:
        return lambda: parameter.detach().to(device="cpu", dtype=dtype).clone()

    # meta 参数没有 storage；loader 在 bucket 填充阶段按参数归属模块初始化一个临时 tensor。
    shape = tuple(parameter.shape)
    return lambda: _initialize_gui_local_parameter(owner_module, leaf_name, shape=shape, dtype=dtype)


def _initialize_gui_local_parameter(
        owner_module: nn.Module,
        leaf_name: str,
        *,
        shape: tuple[int, ...],
        dtype: torch.dtype,
) -> torch.Tensor:
    # 先用 fp32 初始化，再转换到 CPU master dtype，避免 CPU bf16 随机初始化路径精度和兼容性问题。
    tensor = torch.empty(shape, device="cpu", dtype=torch.float32)

    # Linear.weight/bias 使用 PyTorch Linear.reset_parameters 的 kaiming/bias 规则。
    if _is_linear_like_parameter(owner_module, leaf_name):
        _init_linear_or_conv_parameter(tensor, owner_module, leaf_name)

    # Conv2d/NonOverlappingPatchConv2d.weight/bias 使用 PyTorch Conv.reset_parameters 规则。
    elif _is_conv_like_parameter(owner_module, leaf_name):
        _init_linear_or_conv_parameter(tensor, owner_module, leaf_name)

    # Embedding.weight 默认正态初始化；padding 行需要清零，保持 nn.Embedding 语义。
    elif isinstance(owner_module, nn.Embedding) and leaf_name == "weight":
        nn.init.normal_(tensor)

        # padding_idx 可能为 None；存在时该 token 不参与有效语义，需要固定为 0。
        padding_idx = getattr(owner_module, "padding_idx", None)
        if padding_idx is not None:
            tensor[int(padding_idx)].zero_()

    # LayerNorm/RMSNorm/LayerNorm2d 的 weight=1、bias=0，与各自 reset_parameters 一致。
    elif _is_norm_like_parameter(owner_module, leaf_name):
        _init_norm_parameter(tensor, leaf_name)

    # 位置表和 type embedding 是裸 Parameter，项目约定初始为 0，避免一开始扰动视觉特征。
    elif leaf_name in {"stage2_pos", "stage3_pos", "type_embedding"}:
        nn.init.zeros_(tensor)

    # 出现未覆盖参数说明 GUI 模块新增了参数类型，必须显式补充初始化规则。
    else:
        raise RuntimeError(
            f"Unsupported GUI local parameter initializer: "
            f"module={owner_module.__class__.__name__} parameter={leaf_name} shape={shape}"
        )

    # 返回 CPU master dtype；此 tensor 随后会被拷贝进连续 bucket storage。
    return tensor.to(dtype=dtype)


def _is_linear_like_parameter(owner_module: nn.Module, leaf_name: str) -> bool:
    # Linear 参数只有 weight/bias，初始化规则与 nn.Linear.reset_parameters 一致。
    return isinstance(owner_module, nn.Linear) and leaf_name in {"weight", "bias"}


def _is_conv_like_parameter(owner_module: nn.Module, leaf_name: str) -> bool:
    # Conv2d 和项目 NonOverlappingPatchConv2d 都暴露 weight/bias、in_channels/out_channels/kernel_size。
    return (
            leaf_name in {"weight", "bias"}
            and hasattr(owner_module, "weight")
            and hasattr(owner_module, "kernel_size")
            and hasattr(owner_module, "in_channels")
            and hasattr(owner_module, "out_channels")
    )


def _is_norm_like_parameter(owner_module: nn.Module, leaf_name: str) -> bool:
    # LayerNorm2d/RMSNorm 是项目自定义类，用类名识别；nn.LayerNorm 走 isinstance。
    return (
            leaf_name in {"weight", "bias"}
            and (
                    isinstance(owner_module, nn.LayerNorm)
                    or owner_module.__class__.__name__ in {"LayerNorm2d", "RMSNorm"}
            )
    )


def _init_linear_or_conv_parameter(tensor: torch.Tensor, owner_module: nn.Module, leaf_name: str) -> None:
    # weight 使用 kaiming_uniform；bias 使用 fan_in 边界，完全贴近 PyTorch Linear/Conv reset_parameters。
    if leaf_name == "weight":
        nn.init.kaiming_uniform_(tensor, a=math.sqrt(5))
        return
    weight = getattr(owner_module, "weight")
    fan_in, _fan_out = nn.init._calculate_fan_in_and_fan_out(weight)
    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
    nn.init.uniform_(tensor, -bound, bound)


def _init_norm_parameter(tensor: torch.Tensor, leaf_name: str) -> None:
    # Norm weight 初始为 1，bias 初始为 0。
    if leaf_name == "weight":
        nn.init.ones_(tensor)
        return
    nn.init.zeros_(tensor)


def _resolve_device(device: torch.device | str) -> torch.device:
    # 统一解析 torch.device。
    resolved_device = torch.device(device)

    # 明确请求 CUDA 但当前 torch 无 CUDA 时直接失败。
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")

    # 返回经过 CUDA 可用性校验的标准设备对象。
    return resolved_device
