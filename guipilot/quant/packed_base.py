"""Native compressed-tensors INT4 groups; never round packed words through BF16."""
from __future__ import annotations

import json

import torch
from torch import nn


def bind_packed_layout(model, manifest):
    """Replace only metadata placeholders, before any frozen slot gets populated."""
    from guipilot.models.qwen_lora import LoRALinear

    suffix = ".weight_packed"
    stems = [e.name[:-len(suffix)] for e in manifest.entries.values()
             if e.layer_index is not None and e.name.endswith(suffix)]
    if not stems:
        return 0
    config = json.loads((manifest.model_path / "config.json").read_text(encoding="utf-8"))
    quant = config.get("quantization_config", {})
    groups = quant.get("config_groups", {})
    spec = groups.get("group_0", {}).get("weights", {})
    if (quant.get("format") != "pack-quantized" or len(groups) != 1
            or spec.get("num_bits") != 4 or spec.get("type") != "int"
            or spec.get("group_size") != 128 or spec.get("symmetric") is not True
            or spec.get("strategy") != "group" or spec.get("actorder") not in (None, "static")):
        raise ValueError("Expected symmetric compressed-tensors W4 groups of 128")
    layouts = []
    for stem in stems:
        name = stem if stem.startswith("qwen.") else "qwen." + stem
        layer = model.get_submodule(name)
        if not isinstance(layer, LoRALinear):
            raise ValueError(f"Unsupported packed projection: {name}")
        n, k = layer.out_features, layer.in_features
        if k % 128 or stem + ".weight" in manifest.entries:
            raise ValueError(f"Invalid W4 weight layout: {stem}")
        expected = {"weight_packed": ((n, k // 8), "I32", torch.int32),
                    "weight_scale": ((n, k // 128), "BF16", torch.bfloat16),
                    "weight_shape": ((2,), "I64", torch.int64)}
        for attr, (shape, tag, _) in expected.items():
            entry = manifest.entries.get(f"{stem}.{attr}")
            if entry is None or entry.shape != shape or entry.dtype != tag:
                raise ValueError(f"Invalid W4 tensor {stem}.{attr}, expected {tag} {shape}")
        if layer.weight is not None:
            if not layer.weight.is_meta:
                raise ValueError("W4 layout must be bound before materializing the base")
            layouts.append((layer, expected))
    for layer, expected in layouts:
        layer.weight = None
        for attr, (shape, _, dtype) in expected.items():
            layer.register_parameter(attr, nn.Parameter(
                torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False))
    return len(stems)


def unpack_weight(packed, scale, *, transpose=False):
    if packed.dtype != torch.int32 or packed.ndim != 2 or packed.shape[1] % 16:
        raise ValueError("W4 must be [N, K/8] int32, K divisible by 128")
    n, words = packed.shape
    if scale.shape != (n, words // 16) or scale.device != packed.device:
        raise ValueError("Mismatched W4 group scales")
    if packed.is_cuda:
        from .training_kernels import unpack
        return unpack(packed, scale, transpose)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    q = ((packed.unsqueeze(-1) >> shifts) & 15) - 8
    out = (q.view(n, -1, 128) * scale.unsqueeze(-1)).view(n, -1)
    return out.t().contiguous() if transpose else out
