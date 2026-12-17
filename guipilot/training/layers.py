from __future__ import annotations

from dataclasses import dataclass
import re

from torch import nn

from guipilot.models.qwen_lora import iter_lora_parameter_bindings
from guipilot.model_training_mode import (
    ACTION_ONLY, HISTORY_ONLY, JOINT, normalize_training_mode, train_action_model_enabled,
)

# LAYER_PARAM_RE 用于从 Qwen decoder layer 参数名里提取 layer index。
LAYER_PARAM_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.(\d+)\.")

# LoRA 参数固定以 lora_a/lora_b 结尾。
LORA_PARAMETER_SUFFIXES = (
    ".lora_a",
    ".lora_b",
    "_lora_a",
    "_lora_b",
)

_RECIPE_DIRECT_TRAINABLE_PREFIXES = (
    "memory_encoder.",
    "memory_bridge.",
    "qwen.model.visual.",
    "qwen.model.language_model.norm.",
)


@dataclass(frozen=True, slots=True)
class TrainabilitySummary:
    # total_params 统计 model.named_parameters() 可见的全部参数元素数。
    total_params: int

    # trainable_params 统计应用策略后 requires_grad=True 的参数元素数。
    trainable_params: int

    # backbone_params 统计 Qwen language_model.layers.* 参数，包含挂在这些层下的 LoRA。
    backbone_params: int

    # trainable_backbone_params 统计仍位于 Qwen layer 路径下的可训练参数。
    trainable_backbone_params: int

    # non_backbone_params 统计 embedding、lm_head、视觉塔、GUI memory 模块和 final norm 等非主干参数。
    non_backbone_params: int

    # trainable_non_backbone_params 统计 Qwen decoder layer 外部的可训练参数。
    trainable_non_backbone_params: int

    # trainable_layer_indices 列出含可训练 LoRA tensor 的 Qwen layer index。
    trainable_layer_indices: tuple[int, ...]

    # lora_params 统计 Qwen decoder layer 下 LoRA adapter 元素数。
    lora_params: int = 0

    # trainable_lora_params 统计 resident 训练启用的 LoRA 元素数。
    trainable_lora_params: int = 0


def parameter_layer_index(name: str) -> int | None:
    # 只匹配 Qwen 文本 decoder layer 参数名。
    match = LAYER_PARAM_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def is_main_backbone_parameter(name: str) -> bool:
    # 是否属于主干由 Qwen decoder layer 路径决定。
    return parameter_layer_index(name) is not None


def is_lora_parameter_name(name: str) -> bool:
    # LoRA 可训练 tensor 在 adapter projection 内命名为 lora_a/lora_b。
    return name.endswith(LORA_PARAMETER_SUFFIXES)


def set_trainability_for_lora_resident_training(model: nn.Module, *, training_mode: str | None = None) -> TrainabilitySummary:
    """生产训练策略：冻结 Qwen base layer，只训练 LoRA 和非主干常驻参数。"""

    # New recipe-driven models publish a structural manifest after attaching
    # all adapters and partitioning the input embedding.  Legacy qkv-only test
    # and artifact paths keep the former "all non-backbone" policy until they
    # are explicitly migrated.
    recipe_driven = getattr(model, "lora_manifest", None) is not None
    visual = getattr(getattr(getattr(model, "qwen", None), "model", None), "visual", None)
    freeze_vision = getattr(visual, "uses_visual_lora", False)
    mode = normalize_training_mode(training_mode if training_mode is not None else
        getattr(getattr(model, "config", None), "training_mode", JOINT))
    lora_binding_names = {
        binding.name for binding in iter_lora_parameter_bindings(model)
    }

    # ------------------------------- 初始化参数统计 -------------------------------
    # total_params 累计完整模型全部 Parameter 的元素数。
    total_params = 0

    # trainable_params 累计应用当前策略后 requires_grad=True 的元素数。
    trainable_params = 0

    # backbone_params 累计 Qwen decoder layer 路径下的 base 参数和 LoRA 参数。
    backbone_params = 0

    # trainable_backbone_params 累计主干路径下仍参与训练的 LoRA 参数。
    trainable_backbone_params = 0

    # non_backbone_params 累计 decoder layer 之外的 embedding、视觉模块、lm_head 等参数。
    non_backbone_params = 0

    # trainable_non_backbone_params 累计全部常驻 GPU 的非主干可训练参数。
    trainable_non_backbone_params = 0

    # lora_params 累计挂载在 Qwen decoder layer 投影层中的 LoRA 参数。
    lora_params = 0

    # trainable_lora_params 累计当前策略实际启用梯度的 LoRA 参数。
    trainable_lora_params = 0

    # trainable_layers 记录至少包含一个 LoRA 参数的 decoder layer 下标。
    trainable_layers: set[int] = set()

    # ------------------------------- 设置参数可训练性 -------------------------------
    # 遍历完整模型参数，根据路径决定 requires_grad。
    for name, parameter in model.named_parameters():
        # count 是当前 Parameter 的元素数，不是占用字节数。
        count = parameter.numel()

        # 每个参数无论是否训练都计入模型总参数量。
        total_params += count

        # layer_index 从 qwen.model.language_model.layers.<index> 路径提取 decoder layer 下标。
        layer_index = parameter_layer_index(name)

        # The binding manifest is authoritative for raw 3D expert Parameters;
        # suffix matching remains for legacy checkpoints.
        is_lora = name in lora_binding_names or is_lora_parameter_name(name)

        if recipe_driven or mode != JOINT:
            train_parameter = (
                is_lora
                or name.endswith(".embed_tokens.trainable_rows")
                or name == "qwen.lm_head.trainable_rows"
                or name.startswith(_RECIPE_DIRECT_TRAINABLE_PREFIXES)
            )
            if freeze_vision and name.startswith("qwen.model.visual."):
                train_parameter = is_lora
            is_history = name.startswith(("memory_encoder.", "memory_bridge."))
            if mode == HISTORY_ONLY:
                train_parameter = is_history
            elif mode == ACTION_ONLY:
                train_parameter = train_parameter and not is_history
            parameter.requires_grad_(train_parameter)
            if not train_parameter:
                parameter.grad = None

        # 没有 decoder layer 下标的参数统一归入非主干常驻模块。
        if layer_index is None:
            # Legacy models train every non-backbone parameter.  Recipe models
            # instead keep old embedding rows and lm_head base weights frozen.
            if not recipe_driven and mode == JOINT:
                parameter.requires_grad = True

            # 当前参数计入非主干参数总量。
            non_backbone_params += count

            if parameter.requires_grad:
                trainable_non_backbone_params += count
                trainable_params += count

            if is_lora:
                lora_params += count
                if parameter.requires_grad:
                    trainable_lora_params += count

            # 当前参数已经完成分类，不再进入主干分支。
            continue

        # decoder layer 路径下的 base 参数和 LoRA 参数都计入主干参数总量。
        backbone_params += count

        # 主干路径中只有 LoRA 参数允许训练。
        if is_lora:
            # LoRA adapter 位于 Qwen layer 路径下，但它是唯一可训练的主干侧 tensor。
            parameter.requires_grad = train_action_model_enabled(mode)
            if not parameter.requires_grad:
                parameter.grad = None
                lora_params += count
                continue

            # 记录当前 LoRA 所属层；set 自动消除同层多个 LoRA tensor 的重复下标。
            trainable_layers.add(int(layer_index))

            # LoRA 同时属于可训练主干参数。
            trainable_backbone_params += count

            # LoRA 同步计入全模型可训练参数。
            trainable_params += count

            # 记录全部 LoRA 参数元素数。
            lora_params += count

            # 当前策略没有冻结任何 LoRA，因此全部计入可训练 LoRA。
            trainable_lora_params += count

            # 当前 LoRA 参数已经完成分类，不进入 base 主干冻结分支。
            continue

        # Qwen base decoder-layer 参数冻结，但 forward/backward 计算仍需要 materialize。
        parameter.requires_grad = False

    # ------------------------------- 返回参数分布摘要 -------------------------------
    # 返回本次 trainability 策略的统计结果。
    return TrainabilitySummary(
        # 完整模型参数元素数。
        total_params=total_params,

        # 当前策略下全部可训练参数元素数。
        trainable_params=trainable_params,

        # Qwen decoder layer 路径下的参数元素数。
        backbone_params=backbone_params,

        # Qwen decoder layer 路径下可训练的 LoRA 参数元素数。
        trainable_backbone_params=trainable_backbone_params,

        # Qwen decoder layer 之外的参数元素数。
        non_backbone_params=non_backbone_params,

        # 非主干常驻可训练参数元素数。
        trainable_non_backbone_params=trainable_non_backbone_params,

        # 按升序输出包含可训练 LoRA 的 decoder layer 下标。
        trainable_layer_indices=tuple(sorted(trainable_layers)),

        # 全部 LoRA 参数元素数。
        lora_params=lora_params,

        # 当前策略实际启用梯度的 LoRA 参数元素数。
        trainable_lora_params=trainable_lora_params,
    )
