"""Routed LoRA without materializing any expert's dense delta weight."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def routed_expert_lora_forward(module, hidden_states, top_k_index, top_k_weights):
    if hidden_states.ndim != 2 or top_k_index.shape != top_k_weights.shape:
        raise ValueError("Invalid routed-expert input shapes")
    if top_k_index.shape[0] != hidden_states.shape[0]:
        raise ValueError("Routing and token counts disagree")
    if hidden_states.device.type != "cuda":
        return _reference_forward(module, hidden_states, top_k_index, top_k_weights)
    # Keep the dependency on this backend in one adapter, rather than throughout
    # model/training code. All six GEMMs share the same routed-token permutation.
    from transformers.integrations.moe import _grouped_linear

    num_tokens, hidden_dim = hidden_states.shape
    top_k = top_k_index.shape[-1]
    expert_ids, order = top_k_index.reshape(-1).sort()
    selected = hidden_states[order // top_k]
    counts = torch.histc(expert_ids.int(), bins=module.num_experts,
                        min=0, max=module.num_experts-1)
    offsets = counts.cumsum(0, dtype=torch.int32)

    def linear(x, weight):
        return _grouped_linear(x, weight, offsets, is_transposed=False)

    def adapted(x, base, a, b):
        value = linear(x, base)
        delta = linear(linear(x, a), b)
        return value + delta.to(value.dtype)*module.expert_lora_scaling

    gate, up = adapted(selected, module.gate_up_proj,
                       module.gate_up_lora_a, module.gate_up_lora_b).chunk(2, -1)
    middle = module.act_fn(gate)*up
    output = adapted(middle, module.down_proj, module.down_lora_a, module.down_lora_b)
    weighted = output*top_k_weights.reshape(-1)[order, None]
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return weighted[inverse].reshape(num_tokens, top_k, hidden_dim).sum(1).to(hidden_states.dtype)


def _reference_forward(module, hidden, indices, scores):
    # Packed Parameters intentionally yield zero gradients for unused slices;
    # Adam's momentum semantics are identical to a packed full-weight oracle.
    output = torch.zeros_like(hidden)
    for expert in range(module.num_experts):
        token, slot = torch.where(indices == expert)
        if not token.numel():
            continue
        x = hidden[token]
        gate_up = F.linear(x, module.gate_up_proj[expert])
        gate_up = gate_up + F.linear(F.linear(x, module.gate_up_lora_a[expert]),
                                    module.gate_up_lora_b[expert])*module.expert_lora_scaling
        gate, up = gate_up.chunk(2, -1)
        middle = module.act_fn(gate)*up
        value = F.linear(middle, module.down_proj[expert])
        value = value + F.linear(F.linear(middle, module.down_lora_a[expert]),
                                module.down_lora_b[expert])*module.expert_lora_scaling
        output = output.index_add(0, token, (value*scores[token, slot, None]).to(output.dtype))
    return output
