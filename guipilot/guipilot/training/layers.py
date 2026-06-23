from __future__ import annotations

from dataclasses import dataclass
import re

from torch import nn

# LAYER_PARAM_RE 用于从 Qwen decoder layer 参数名里提取 layer index。
LAYER_PARAM_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.(\d+)\.")

# LoRA 参数固定以 lora_a/lora_b 结尾。
LORA_PARAMETER_SUFFIXES = (".lora_a", ".lora_b")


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


def set_trainability_for_lora_resident_training(model: nn.Module) -> TrainabilitySummary:
    """生产训练策略：冻结 Qwen base layer，只训练 LoRA 和非主干常驻参数。"""

    # 以下计数用于生成训练参数分布摘要。
    total_params = 0
    trainable_params = 0
    backbone_params = 0
    trainable_backbone_params = 0
    non_backbone_params = 0
    trainable_non_backbone_params = 0
    lora_params = 0
    trainable_lora_params = 0
    trainable_layers: set[int] = set()

    # 遍历完整模型参数，根据路径决定 requires_grad。
    for name, parameter in model.named_parameters():
        count = parameter.numel()

        total_params += count

        layer_index = parameter_layer_index(name)

        is_lora = is_lora_parameter_name(name)

        if layer_index is None:
            # 非主干模块直接训练，并常驻 GPU。
            parameter.requires_grad = True

            non_backbone_params += count

            trainable_non_backbone_params += count

            trainable_params += count
            continue

        backbone_params += count

        if is_lora:
            # LoRA adapter 位于 Qwen layer 路径下，但它是唯一可训练的主干侧 tensor。
            parameter.requires_grad = True

            trainable_layers.add(int(layer_index))

            trainable_backbone_params += count

            trainable_params += count

            lora_params += count

            trainable_lora_params += count
            continue

        # Qwen base decoder-layer 参数冻结，但 forward/backward 计算仍需要 materialize。
        parameter.requires_grad = False

    # 返回本次 trainability 策略的统计结果。
    return TrainabilitySummary(
        total_params=total_params,
        trainable_params=trainable_params,
        backbone_params=backbone_params,
        trainable_backbone_params=trainable_backbone_params,
        non_backbone_params=non_backbone_params,
        trainable_non_backbone_params=trainable_non_backbone_params,
        trainable_layer_indices=tuple(sorted(trainable_layers)),
        lora_params=lora_params,
        trainable_lora_params=trainable_lora_params,
    )
