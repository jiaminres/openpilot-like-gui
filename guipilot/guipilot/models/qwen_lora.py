from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_QWEN36_QKV_LORA_RANK = 2816


@dataclass(frozen=True, slots=True)
class QwenQkvLoRAAttachSummary:
    # rank is the low-rank adapter width used for every targeted qkv projection.
    rank: int
    # module_names are the full module paths where LoRA was attached.
    module_names: tuple[str, ...]
    # parameter_count is the total number of trainable LoRA elements.
    parameter_count: int


class LoRALinear(nn.Module):
    """Linear layer with a resident trainable LoRA delta.

    The base weight and bias keep the same parameter names as the original
    nn.Linear (`weight` and `bias`). This preserves the existing safetensors and
    resident-manager name mapping; only `lora_a` and `lora_b` are new.
    """

    def __init__(
            self,
            linear: nn.Linear,
            *,
            rank: int,
            alpha: float | None = None,
            lora_dtype: torch.dtype = torch.float32,
    ) -> None:
        # Initialize nn.Module before registering the reused base parameters.
        super().__init__()
        # Rank zero is invalid in production because it would silently remove the adapter.
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        # Save dimensions from the original linear module.
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        # Re-register the exact original Parameter objects at the same local names.
        self.weight = linear.weight
        self.bias = linear.bias
        # LoRA scaling follows the common alpha / rank rule; alpha defaults to rank.
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)
        # LoRA parameters are trainable resident parameters and use fp32 masters.
        self.lora_a = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=lora_dtype))
        self.lora_b = nn.Parameter(torch.empty((self.out_features, self.rank), dtype=lora_dtype))
        # A random A and zero B make the initial adapter delta exactly zero.
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # base_output: [..., in] -> [..., out] through the frozen base projection.
        base_output = F.linear(input_tensor, self.weight, self.bias)
        # The adapter branch runs in the LoRA parameter dtype, normally fp32.
        lora_input = input_tensor.to(dtype=self.lora_a.dtype)
        # lora_hidden: [..., in] -> [..., rank].
        lora_hidden = F.linear(lora_input, self.lora_a)
        # lora_output: [..., rank] -> [..., out].
        lora_output = F.linear(lora_hidden, self.lora_b)
        # The residual delta is cast back to the base output dtype before addition.
        return base_output + lora_output.to(dtype=base_output.dtype) * self.scaling


def is_lora_linear(module: nn.Module) -> bool:
    # isinstance is centralized so training code does not depend on the class name string.
    return isinstance(module, LoRALinear)


def iter_lora_module_names(model: nn.Module) -> tuple[str, ...]:
    # Return stable module paths for every attached LoRA projection.
    return tuple(name for name, module in model.named_modules() if isinstance(module, LoRALinear))


def iter_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    # Yield only LoRA trainable parameters, not the frozen base weight/bias.
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_a
            yield module.lora_b


def qwen_qkv_lora_parameter_count(model: nn.Module) -> int:
    # Count resident LoRA elements for metrics and memory planning.
    return sum(parameter.numel() for parameter in iter_lora_parameters(model))


def attach_qwen_text_qkv_lora(
        model: nn.Module,
        *,
        rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
) -> QwenQkvLoRAAttachSummary:
    """Attach LoRA to Qwen text non-MoE qkv projections.

    Targets:
      - full attention: self_attn.q_proj, self_attn.k_proj, self_attn.v_proj
      - linear attention: linear_attn.in_proj_qkv

    MoE, MLP, output projection, embeddings, lm_head and visual modules are not
    adapted here. Non-backbone modules are trained directly by the resident
    trainable-module path.
    """

    # Rank is validated before any module is mutated.
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    # Qwen text layers live under qwen.model.language_model.layers in GuiVLAModel.
    text_model = getattr(getattr(getattr(model, "qwen", None), "model", None), "language_model", None)
    if text_model is None:
        raise ValueError("Qwen text model is required before attaching LoRA")
    layers = getattr(text_model, "layers", None)
    if layers is None:
        raise ValueError("Qwen text model has no decoder layers")

    attached: list[str] = []
    for layer_index, layer in enumerate(layers):
        # Full-attention layers expose separate q/k/v projection modules.
        self_attn = getattr(layer, "self_attn", None)
        if isinstance(self_attn, nn.Module):
            for projection_name in ("q_proj", "k_proj", "v_proj"):
                _replace_linear_with_lora(
                    self_attn,
                    projection_name,
                    full_name=(
                        f"qwen.model.language_model.layers.{layer_index}."
                        f"self_attn.{projection_name}"
                    ),
                    rank=rank,
                    attached=attached,
                )
            continue

        # Linear-attention layers expose one packed qkv projection.
        linear_attn = getattr(layer, "linear_attn", None)
        if isinstance(linear_attn, nn.Module):
            _replace_linear_with_lora(
                linear_attn,
                "in_proj_qkv",
                full_name=f"qwen.model.language_model.layers.{layer_index}.linear_attn.in_proj_qkv",
                rank=rank,
                attached=attached,
            )

    if not attached:
        raise RuntimeError("No Qwen text qkv projections were found for LoRA attachment")
    return QwenQkvLoRAAttachSummary(
        rank=int(rank),
        module_names=tuple(attached),
        parameter_count=qwen_qkv_lora_parameter_count(model),
    )


def _replace_linear_with_lora(
        parent: nn.Module,
        attribute_name: str,
        *,
        full_name: str,
        rank: int,
        attached: list[str],
) -> None:
    # The target must be an nn.Linear or an already-attached LoRALinear.
    projection = getattr(parent, attribute_name, None)
    if isinstance(projection, LoRALinear):
        # Re-attaching with the same rank is idempotent for resume/tests.
        if projection.rank != rank:
            raise ValueError(f"{full_name} already has LoRA rank {projection.rank}, requested {rank}")
        attached.append(full_name)
        return
    if not isinstance(projection, nn.Linear):
        raise TypeError(f"{full_name} must be nn.Linear before LoRA attachment")
    setattr(parent, attribute_name, LoRALinear(projection, rank=rank))
    attached.append(full_name)
