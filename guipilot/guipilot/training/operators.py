from __future__ import annotations

# dataclass 用于定义不可变的训练算子栈摘要。
from dataclasses import dataclass
# importlib 用于动态导入第三方模块。
import importlib
# importlib.metadata 用于读取 pip distribution 版本号。
import importlib.metadata
# importlib.util 用于在不执行 import 的情况下检查模块是否存在。
import importlib.util
# Any 兼容不同模型包装对象；Iterable 用于批量模块名校验。
from typing import Any, Iterable

# torch 提供 CUDA 可用性、设备信息、PyTorch grouped_mm 入口和 dummy tensor 构造。
import torch


@dataclass(frozen=True, slots=True)
class TrainingOperatorStack:
    # torch_version 来自第三方包 torch；记录 PyTorch 主运行时版本。
    torch_version: str
    # torch_cuda_version 来自 torch.version.cuda；记录当前 PyTorch 绑定的 CUDA 版本。
    torch_cuda_version: str | None
    # cuda_device_name 来自 torch.cuda；记录训练实际看到的 CUDA 设备名。
    cuda_device_name: str | None
    # cuda_capability 来自 torch.cuda；记录设备算力，用于判断算子架构是否匹配。
    cuda_capability: tuple[int, int] | None
    # flash_attn_version 来自第三方包 flash-attn；提供 Qwen full_attention 的 FlashAttention 2 CUDA 扩展。
    flash_attn_version: str
    # triton_version 来自第三方包 triton；提供 Liger/部分自定义 kernel 的 JIT/runtime。
    triton_version: str
    # triton_windows_version 来自第三方包 triton-windows；提供 Windows 下的 Triton 兼容运行时。
    triton_windows_version: str
    # liger_kernel_version 来自第三方包 liger-kernel；提供 fused linear cross entropy 等训练优化算子。
    liger_kernel_version: str
    # flash_linear_attention_version 来自第三方包 flash-linear-attention；提供 Qwen linear_attention 的 FLA 算子。
    flash_linear_attention_version: str
    # causal_conv1d_version 来自第三方包 causal-conv1d；提供 Qwen linear_attention 的因果卷积快路径。
    causal_conv1d_version: str
    # flash_linear_attention_available 表示 FLA 关键 Python/CUDA 入口是否完整。
    flash_linear_attention_available: bool
    # causal_conv1d_available 表示 causal-conv1d 关键 Python/CUDA 入口是否完整。
    causal_conv1d_available: bool
    # grouped_mm_available 表示 PyTorch/Transformers 暴露的 Qwen MoE grouped_mm 快路径是否可用。
    grouped_mm_available: bool


def require_training_operator_stack(
        *,
        require_cuda: bool = True,
        require_flash_attn: bool = True,
        require_liger: bool = True,
        require_qwen_linear_attention: bool = True,
        require_grouped_moe: bool = True,
) -> TrainingOperatorStack:
    """Require the production training operator stack.

    This function is intentionally strict. Production training should fail loudly
    when required kernels are unavailable instead of silently falling back to a
    slower or more memory-hungry path.
    """

    # errors 收集全部缺失项，最后一次性报错，方便定位当前环境缺哪个第三方算子包。
    errors: list[str] = []

    # CUDA 能力来自 torch；生产训练默认必须运行在 CUDA 设备上。
    if require_cuda and not torch.cuda.is_available():
        errors.append("CUDA is not available")

    # flash-attn 是 Dao-AILab FlashAttention 的 Python distribution 名称。
    # 它提供 flash_attn Python 包和 flash_attn_2_cuda CUDA 扩展，负责 Qwen full_attention。
    flash_attn_version = _dist_version("flash-attn", errors if require_flash_attn else None)

    if require_flash_attn:
        # flash_attn 是第三方包 flash-attn 的 Python API 入口。
        _require_import("flash_attn", errors)

        # flash_attn_2_cuda 是第三方包 flash-attn 编译出的 CUDA 扩展入口。
        _require_import("flash_attn_2_cuda", errors)

    # triton 是 OpenAI/Triton runtime；triton-windows 是 Windows 兼容发行包。
    # liger-kernel 依赖 Triton kernel，用于训练时的 fused loss/softmax/CE 等优化路径。
    triton_version = _dist_version("triton", errors if require_liger else None)

    triton_windows_version = _dist_version("triton-windows", errors if require_liger else None)

    liger_kernel_version = _dist_version("liger-kernel", errors if require_liger else None)

    if require_liger:
        # triton 是 Liger Kernel 和其它 Triton kernel 的运行时入口。
        _require_import("triton", errors)

        # liger_kernel 是第三方包 liger-kernel 的 Python 入口。
        _require_import("liger_kernel", errors)

        # liger-kernel 的部分路径会导入 torch.distributed.tensor，提前验证避免训练中途失败。
        _ensure_torch_distributed_tensor_loaded(errors)

    # flash-linear-attention 是 FLA 项目的 distribution，提供 Qwen linear_attention 的 gated delta rule。
    flash_linear_attention_version = _dist_version(
        "flash-linear-attention",
        errors if require_qwen_linear_attention else None,
    )

    # causal-conv1d 是 state-spaces/causal-conv1d 项目的 distribution，提供 Qwen linear_attention 的卷积核。
    causal_conv1d_version = _dist_version(
        "causal-conv1d",
        errors if require_qwen_linear_attention else None,
    )

    # 这里同时检查 transformers helper 和 fla/causal_conv1d 关键 symbol，防止包存在但 CUDA 扩展不完整。
    flash_linear_attention_available, causal_conv1d_available = _qwen_linear_attention_available(
        errors if require_qwen_linear_attention else None
    )

    if require_qwen_linear_attention:
        # FLA 不完整会让 Qwen linear_attention 退回慢速或不可训练路径，生产环境不允许。
        if not flash_linear_attention_available:
            errors.append("Qwen linear_attention fast path is unavailable: flash-linear-attention/fla is incomplete")

        # causal-conv1d 不完整会让 linear_attention 的卷积部分退回慢速或失败，生产环境不允许。
        if not causal_conv1d_available:
            errors.append("Qwen linear_attention convolution fast path is unavailable: causal-conv1d is incomplete")

    # grouped_mm 来自 PyTorch grouped_mm/_grouped_mm，并由 transformers.integrations.moe 判断是否可用于当前 Qwen MoE。
    grouped_mm_available = _qwen_grouped_mm_available(errors if require_grouped_moe else None)

    if require_grouped_moe and not grouped_mm_available:
        errors.append("Qwen MoE grouped_mm fast path is unavailable")

    # 任何必需第三方包、CUDA 扩展或模型快路径缺失，都直接失败，不做 fallback。
    if errors:
        raise RuntimeError("training operator stack is incomplete: " + "; ".join(errors))

    # CUDA 设备名用于日志确认实际训练设备；无 CUDA 且 require_cuda=False 时为 None。
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    # 设备算力用于日志确认当前 wheel/编译产物是否应支持该 GPU。
    capability = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None

    # 返回完整算子栈摘要，供 CLI/日志/测试判断当前训练环境是否满足生产要求。
    return TrainingOperatorStack(
        torch_version=torch.__version__,
        torch_cuda_version=torch.version.cuda,
        cuda_device_name=device_name,
        cuda_capability=capability,
        flash_attn_version=flash_attn_version,
        triton_version=triton_version,
        triton_windows_version=triton_windows_version,
        liger_kernel_version=liger_kernel_version,
        flash_linear_attention_version=flash_linear_attention_version,
        causal_conv1d_version=causal_conv1d_version,
        flash_linear_attention_available=flash_linear_attention_available,
        causal_conv1d_available=causal_conv1d_available,
        grouped_mm_available=grouped_mm_available,
    )


def require_qwen_model_operator_paths(model: torch.nn.Module) -> None:
    """Require that the instantiated Qwen module dispatches to production kernels."""

    # errors 收集模型实例内部的算子路径问题。
    errors: list[str] = []
    # text_model 是 Qwen language_model 主体；外层可能被 GuiVLAModel 或 qwen wrapper 包住。
    text_model = _qwen_text_model(model, errors)
    # 如果连 language_model 都找不到，后续 attention/MoE 路径都无从检查。
    if text_model is None:
        raise RuntimeError("Qwen model operator paths are invalid: " + "; ".join(errors))

    # config 保存 Transformers Qwen 模型的 attention/MoE backend 配置。
    config = getattr(text_model, "config", None)
    # _attn_implementation 应该由 Transformers 配成 flash_attention_2。
    attn_impl = getattr(config, "_attn_implementation", None)
    # full attention 必须走第三方包 flash-attn，而不是 eager/sdpa 等 fallback。
    if attn_impl != "flash_attention_2":
        errors.append(f"Qwen full_attention uses {attn_impl!r}; expected 'flash_attention_2'")
    else:
        # 配置名正确后，还要确认 Transformers registry 实际解析到 flash-attn 集成函数。
        try:
            # ALL_ATTENTION_FUNCTIONS 来自第三方包 transformers，负责把实现名映射到真实 attention 函数。
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            # attention_interface 是当前 attn_impl 对应的真实函数。
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, None)
            # module_name 用于确认它来自 transformers.integrations.flash_attention。
            module_name = getattr(attention_interface, "__module__", "")
            # function_name 用于确认函数名是 flash_attention_forward。
            function_name = getattr(attention_interface, "__name__", "")
            # flash_attention_forward 是 Transformers 对第三方 flash-attn 的正式集成入口。
            if module_name != "transformers.integrations.flash_attention" or function_name != "flash_attention_forward":
                errors.append(
                    f"Qwen full_attention resolved to {module_name}.{function_name}; expected flash_attention_forward")
        # registry 查询失败会让 full_attention 路径不可确认，因此也作为生产错误。
        except Exception as exc:
            errors.append(f"Qwen full_attention interface check failed: {exc}")

    # _experts_implementation 来自 Transformers Qwen MoE config，生产 MoE 必须设为 grouped_mm。
    experts_impl = getattr(config, "_experts_implementation", None)
    # 只有模型确实有 MoE experts 时，才要求 grouped_mm。
    if _has_qwen_moe_experts(text_model) and experts_impl != "grouped_mm":
        errors.append(f"Qwen MoE experts_implementation is {experts_impl!r}; expected 'grouped_mm'")

    # layers 是 Qwen decoder layer 列表。
    layers = tuple(getattr(text_model, "layers", ()))
    # 没有 decoder layer 说明模型结构不符合训练器预期。
    if not layers:
        errors.append("Qwen text model has no decoder layers")
    # 逐层确认 linear_attention/full_attention 的关键模块是否存在并绑定到快路径。
    for index, layer in enumerate(layers):
        # layer_type 是 Qwen 混合 linear/full attention 架构中的层类型。
        layer_type = str(getattr(layer, "layer_type", "unknown"))
        # linear_attention 层必须检查 FLA、causal-conv1d 和 fused norm 是否绑定。
        if layer_type == "linear_attention":
            _validate_linear_attention_layer(index, layer, errors)
        # full_attention 层的 flash-attn 路径由 config/registry 检查，这里确认 self_attn 存在。
        elif layer_type == "full_attention":
            # 缺少 self_attn 说明 full_attention 层无法执行。
            if getattr(layer, "self_attn", None) is None:
                errors.append(f"Qwen layer {index} full_attention is missing self_attn")

    # 任一模型路径不符合生产要求都直接失败，不允许训练时才 fallback。
    if errors:
        raise RuntimeError("Qwen model operator paths are invalid: " + "; ".join(errors))


def _dist_version(name: str, errors: list[str] | None) -> str:
    # importlib.metadata.version 读取 pip distribution 的版本号，例如 flash-attn 或 liger-kernel。
    try:
        return importlib.metadata.version(name)
    # PackageNotFoundError 表示 distribution 未安装。
    except importlib.metadata.PackageNotFoundError:
        # errors 为 None 时只返回空版本；非 None 时把缺包视为硬错误。
        if errors is not None:
            errors.append(f"Python distribution is missing: {name}")
        # 空字符串表示未能获得版本。
        return ""


def _require_import(module_name: str, errors: list[str]) -> None:
    # find_spec 只检查模块是否可解析，不执行模块 import 副作用。
    if importlib.util.find_spec(module_name) is None:
        # 模块缺失时追加错误，由上层统一抛 RuntimeError。
        errors.append(f"Python module is missing: {module_name}")


def _ensure_torch_distributed_tensor_loaded(errors: list[str]) -> None:
    # liger-kernel 的部分路径依赖 torch.distributed.tensor；这里提前验证导入。
    try:
        # 只需要导入成功，不在本函数里直接使用该模块。
        import torch.distributed.tensor  # noqa: F401
    # 这里关心错误消息，不关心具体异常类型。
    except Exception as exc:  # pragma: no cover - message matters more than subtype here.
        errors.append(f"torch.distributed.tensor failed to import: {exc}")


def _qwen_linear_attention_available(errors: list[str] | None = None) -> tuple[bool, bool]:
    # Transformers helper 会根据已安装包判断 flash-linear-attention 和 causal-conv1d 是否可用。
    try:
        # 这两个 helper 来自第三方包 transformers。
        from transformers.utils import is_causal_conv1d_available, is_flash_linear_attention_available
    # helper 无法导入时，两个 linear attention 快路径都视为不可用。
    except Exception as exc:
        # errors 为 None 时只返回状态；非 None 时记录原因。
        if errors is not None:
            errors.append(f"transformers operator availability helpers failed to import: {exc}")
        return False, False

    # flash_ok 是 Transformers 视角下第三方包 flash-linear-attention 是否可用。
    flash_ok = bool(is_flash_linear_attention_available())

    # causal_ok 是 Transformers 视角下第三方包 causal-conv1d 是否可用。
    causal_ok = bool(is_causal_conv1d_available())

    # 以下 symbol 来自 flash-linear-attention 安装后的 fla 包，是 Qwen linear_attention 的实际训练入口。
    for module_name, attr_name in (
            ("fla.modules", "FusedRMSNormGated"),
            ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
            ("fla.ops.gated_delta_rule", "fused_recurrent_gated_delta_rule"),
    ):
        # 任一 FLA symbol 缺失，都说明 flash-linear-attention 安装或编译不完整。
        if not _has_module_attr(module_name, attr_name, errors):
            flash_ok = False

    # causal_conv1d_fn / causal_conv1d_update 来自第三方包 causal-conv1d。
    for attr_name in ("causal_conv1d_fn", "causal_conv1d_update"):
        # 任一卷积 symbol 缺失，都说明 causal-conv1d 安装或编译不完整。
        if not _has_module_attr("causal_conv1d", attr_name, errors):
            causal_ok = False

    # 返回 FLA 和 causal-conv1d 两个子路径的可用性。
    return flash_ok, causal_ok


def _qwen_grouped_mm_available(errors: list[str] | None = None) -> bool:
    # transformers.integrations.moe 提供 grouped_mm 是否能服务当前 MoE 张量的判断函数。
    try:
        import transformers.integrations.moe as moe
    # Transformers MoE integration 不可导入时，grouped_mm 生产路径不可用。
    except Exception as exc:
        # errors 为 None 时只返回 False；非 None 时记录导入失败原因。
        if errors is not None:
            errors.append(f"Transformers MoE integration failed to import: {exc}")
        return False

    # grouped_mm 算子入口来自 PyTorch：新版本可能在 torch.nn.functional，旧/私有入口可能在 torch._grouped_mm。
    has_grouped_mm = hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")

    # PyTorch 没有 grouped_mm 入口时，Transformers 也无法启用 MoE 快路径。
    if not has_grouped_mm:
        # 记录缺失的 PyTorch grouped_mm 入口。
        if errors is not None:
            errors.append("PyTorch grouped_mm/_grouped_mm is missing")
        return False

    # CUDA 可用时，用最小张量调用 Transformers 的 grouped_mm 可用性判断。
    try:
        # 默认 CUDA 设备即可，检查的是当前训练进程可用设备。
        device = torch.device("cuda")

        # input_tensor 模拟 MoE token 输入。
        input_tensor = torch.empty((2, 8), device=device, dtype=torch.bfloat16)

        # weight_tensor 模拟单个 expert 的权重。
        weight_tensor = torch.empty((1, 8, 8), device=device, dtype=torch.bfloat16)

        # offsets 模拟两个 token 都路由到同一个 expert。
        offsets = torch.tensor([2], device=device, dtype=torch.int32)

        # _can_use_grouped_mm 来自 transformers.integrations.moe，会检查 dtype/device/shape 是否可走 grouped_mm。
        if not bool(moe._can_use_grouped_mm(input_tensor, weight_tensor, offsets)):
            # helper 返回 False 时，说明当前 CUDA 设备或安装版本不能用 grouped_mm。
            if errors is not None:
                errors.append("Transformers MoE integration reports grouped_mm unavailable for current CUDA device")
            return False

    # dummy 检查异常时，视为 grouped_mm 不满足生产训练要求。
    except Exception as exc:
        # 记录异常，方便区分 CUDA、dtype、PyTorch 入口或 Transformers 集成问题。
        if errors is not None:
            errors.append(f"Transformers MoE grouped_mm availability check failed: {exc}")
        return False

    # 所有检查通过，Qwen MoE grouped_mm 快路径可用。
    return True


def _qwen_text_model(model: torch.nn.Module, errors: list[str]) -> torch.nn.Module | None:
    # candidates 从当前传入对象和可能存在的 .qwen 包装对象开始。
    candidates: list[Any] = [model, getattr(model, "qwen", None)]
    # tuple(candidates) 固定第一轮候选，避免循环中 append root 导致无限遍历。
    for candidate in tuple(candidates):
        # None 候选没有可检查结构。
        if candidate is None:
            continue
        # 常见包装结构是 wrapper.model.language_model。
        root = getattr(candidate, "model", None)
        # root 存在时，把 root 也加入候选，兼容不同 Qwen 包装层。
        if root is not None:
            candidates.append(root)
            # 优先查找 root.language_model。
            language_model = getattr(root, "language_model", None)
            # 找到 Qwen language_model 后立即返回。
            if language_model is not None:
                return language_model
        # 兼容 candidate 自身直接暴露 language_model 的结构。
        language_model = getattr(candidate, "language_model", None)
        # 找到 Qwen language_model 后立即返回。
        if language_model is not None:
            return language_model
    # 所有候选都失败时，记录结构错误。
    errors.append("could not locate qwen.model.language_model")
    # None 表示上层不能继续做模型路径检查。
    return None


def _has_qwen_moe_experts(text_model: torch.nn.Module) -> bool:
    # 遍历 Qwen decoder layers。
    for layer in getattr(text_model, "layers", ()):
        # MoE experts 通常挂在 layer.mlp.experts。
        mlp = getattr(layer, "mlp", None)
        # 只要任一层存在 experts，就需要 grouped_mm 生产路径。
        if mlp is not None and hasattr(mlp, "experts"):
            return True
    # 没有 experts 时，不需要 MoE grouped_mm 路径。
    return False


def _validate_linear_attention_layer(index: int, layer: torch.nn.Module, errors: list[str]) -> None:
    # linear_attn 是 Qwen linear_attention 层的核心模块。
    linear_attn = getattr(layer, "linear_attn", None)
    # 缺少 linear_attn 表示该层结构不符合 Qwen linear attention 训练预期。
    if linear_attn is None:
        errors.append(f"Qwen layer {index} linear_attention is missing linear_attn")
        return
    # 这些属性应绑定到第三方 FLA/causal-conv1d 快路径，而不是 Transformers fallback。
    for attr_name in (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "recurrent_gated_delta_rule",
    ):
        # 从实例上读取当前实际绑定的函数。
        fn = getattr(linear_attn, attr_name, None)
        # None 表示该快路径函数未绑定。
        if fn is None:
            errors.append(f"Qwen layer {index} linear_attention {attr_name} is None")
            continue
        # fn_name 用于识别 torch_ 前缀 fallback。
        fn_name = str(getattr(fn, "__name__", ""))
        # fn_module 用于识别 transformers.models.* 内置 fallback。
        fn_module = str(getattr(fn, "__module__", ""))
        # torch_ 或 transformers.models.* 说明没有走第三方 FLA/causal-conv1d 生产路径。
        if fn_name.startswith("torch_") or fn_module.startswith("transformers.models."):
            errors.append(f"Qwen layer {index} linear_attention {attr_name} resolved to fallback {fn_module}.{fn_name}")
    # norm 应该来自第三方包 flash-linear-attention 的 fla.modules.FusedRMSNormGated。
    norm = getattr(linear_attn, "norm", None)
    # 类型名不是 FusedRMSNormGated 时，说明 fused RMSNorm+gate 路径没有生效。
    if type(norm).__name__ != "FusedRMSNormGated":
        errors.append(f"Qwen layer {index} linear_attention norm is {type(norm).__name__}; expected FusedRMSNormGated")


def _has_module_attr(module_name: str, attr_name: str, errors: list[str] | None = None) -> bool:
    # 动态导入模块，例如 fla.modules 或 causal_conv1d。
    try:
        module = importlib.import_module(module_name)
    # 模块导入失败通常表示第三方包缺失、DLL 加载失败或 CUDA 扩展不可用。
    except Exception as exc:
        # errors 为 None 时只返回 False；非 None 时把原因写给上层报错。
        if errors is not None:
            errors.append(f"Python module failed to import: {module_name}: {exc}")
        return False
    # 模块存在但目标属性不存在，说明包版本不匹配或编译产物不完整。
    if not hasattr(module, attr_name):
        # 记录缺失的完整 symbol 名称。
        if errors is not None:
            errors.append(f"Python module attribute is missing: {module_name}.{attr_name}")
        return False
    # 模块和属性都存在。
    return True


def require_no_missing_operator_names(names: Iterable[str]) -> None:
    # 批量检查模块名是否能被 Python import 系统解析。
    missing = tuple(name for name in names if importlib.util.find_spec(name) is None)
    # 任一模块缺失都直接失败，调用方不需要逐项检查。
    if missing:
        raise RuntimeError(f"missing required training operator modules: {missing}")
