from __future__ import annotations

from dataclasses import dataclass
import re

from torch import nn

LAYER_PARAM_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.(\d+)\.")
LORA_PARAMETER_SUFFIXES = (".lora_a", ".lora_b")


@dataclass(frozen=True, slots=True)
class TrainabilitySummary:
    # total_params counts every parameter element visible from model.named_parameters().
    total_params: int
    # trainable_params counts parameters with requires_grad=True after applying the policy.
    trainable_params: int
    # backbone_params counts Qwen language_model.layers.* parameters, including LoRA under those layers.
    backbone_params: int
    # trainable_backbone_params counts trainable parameters that still live under Qwen layer paths.
    trainable_backbone_params: int
    # non_backbone_params counts embedding, lm_head, visual tower, GUI memory modules and final norm.
    non_backbone_params: int
    # trainable_non_backbone_params counts trainable parameters outside Qwen decoder layers.
    trainable_non_backbone_params: int
    # trainable_layer_indices lists Qwen layer indices that contain trainable LoRA tensors.
    trainable_layer_indices: tuple[int, ...]
    # lora_params counts LoRA adapter elements under Qwen decoder layers.
    lora_params: int = 0
    # trainable_lora_params counts LoRA elements enabled for resident training.
    trainable_lora_params: int = 0


def parameter_layer_index(name: str) -> int | None:
    # Match only Qwen text decoder layer parameter names.
    match = LAYER_PARAM_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def is_main_backbone_parameter(name: str) -> bool:
    # Main-backbone membership is defined by the Qwen decoder layer path.
    return parameter_layer_index(name) is not None


def is_lora_parameter_name(name: str) -> bool:
    # LoRA trainable tensors are named lora_a/lora_b inside an adapted projection.
    return name.endswith(LORA_PARAMETER_SUFFIXES)


def set_trainability_for_lora_resident_training(model: nn.Module) -> TrainabilitySummary:
    """Production policy: freeze Qwen base layers, train LoRA and non-backbone."""

    total_params = 0
    trainable_params = 0
    backbone_params = 0
    trainable_backbone_params = 0
    non_backbone_params = 0
    trainable_non_backbone_params = 0
    lora_params = 0
    trainable_lora_params = 0
    trainable_layers: set[int] = set()

    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total_params += count
        layer_index = parameter_layer_index(name)
        is_lora = is_lora_parameter_name(name)

        if layer_index is None:
            # Non-backbone modules are trained directly and stay resident on GPU.
            parameter.requires_grad = True
            non_backbone_params += count
            trainable_non_backbone_params += count
            trainable_params += count
            continue

        backbone_params += count
        if is_lora:
            # LoRA adapters live under Qwen layer paths but are the only trainable backbone tensors.
            parameter.requires_grad = True
            trainable_layers.add(int(layer_index))
            trainable_backbone_params += count
            trainable_params += count
            lora_params += count
            trainable_lora_params += count
            continue

        # Base Qwen decoder-layer parameters are frozen but still materialized for compute.
        parameter.requires_grad = False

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
