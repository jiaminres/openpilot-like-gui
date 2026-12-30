"""Cumulative logical FLOP model for dense training, not device counters.

Count products before CUDA-only tile padding (one MAC = two operations).
Attention uses the causal triangle and the actual number of score replays.
Chunked recurrence, elementwise work and Adam are estimates. No live tensor
or graph is retained and the counter never reads CUDA tensor values.
"""
from __future__ import annotations

from collections import Counter

import torch


def attention_flops(pairs, heads, dim, *, backward, split_backward=False):
    """Include QK, PV and softmax, and the extra scores in fused backward.

    A monolithic backward does QK, dP, dV, dQ and dK. Our two traversals
    compute QK and dP twice. A forward replay is charged at its call site.
    """
    products = 2 + (7 if split_backward else 5) * int(backward)
    pointwise = 5 + (12 if split_backward else 6) * int(backward)
    return pairs * heads * (2 * dim * products + pointwise)


def _history_per_clip(cfg):
    """FLOPs per flat RGB-derived clip; no batch/chunk size assumptions."""
    sites = (cfg.image_height // 4) * (cfg.image_width // 4)
    c = cfg.stem_channels
    stem = 2 * sites * c * cfg.input_channels * 49
    conv = 0
    pointwise = 0
    for blocks, out in ((cfg.stage0_blocks, cfg.stage1_channels), (cfg.stage1_blocks, cfg.stage2_channels)):
        # Token mixer C->2C->C, depthwise 7x7, channel MLP C->4C->C.
        conv += 2 * sites * blocks * (12 * c*c + 98*c)
        pointwise += sites * blocks * 64*c
        sites //= 4
        conv += 2 * sites * (4*c) * out
        c = out
    attention = 0
    backward = 0
    dense = 0
    for stage, (blocks, heads) in enumerate(((cfg.stage2_blocks, cfg.stage2_heads), (cfg.stage3_blocks, cfg.stage3_heads))):
        dense += blocks * 2 * sites * 12 * c*c
        pointwise += blocks * sites * 41*c
        fwd = attention_flops(sites*sites, heads, c//heads, backward=False)
        attention += blocks * fwd
        backward += blocks * (attention_flops(sites*sites, heads, c//heads, backward=True) - fwd)
        if stage == 0:
            sites //= 4
            conv += 2 * sites * (4*c) * cfg.stage3_channels
            c = cfg.stage3_channels
    dense += 2 * (c + cfg.output_hidden_dim) * cfg.encoder_mlp_dim
    return stem, conv, dense, attention, backward, pointwise


class TrainingWork:
    """One per runtime. Frozen projection counts are supplied by the GEMM router."""

    def __init__(self):
        self.ops = Counter()
        self.calls = Counter()
        self.handles = []
        self.last = 0

    def attach(self, model):
        from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionEncoder, VisualMemoryBridge
        encoder = getattr(model, "memory_encoder", None)
        bridge = getattr(model, "memory_bridge", None)
        if isinstance(encoder, OpenpilotLikeVisionEncoder):
            self.clip_cost = _history_per_clip(encoder.config)
            self.handles.append(encoder.register_forward_pre_hook(self._clips))
        if isinstance(bridge, VisualMemoryBridge):
            self.handles.append(bridge.register_forward_pre_hook(self._bridge))
        qwen = getattr(model, "qwen", None)
        if qwen is not None:
            visual = getattr(qwen.model, "visual", None)
            if visual is not None and hasattr(visual, "blocks"):
                self.handles.append(visual.register_forward_pre_hook(self._vision, with_kwargs=True))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _clips(self, module, args):
        x = args[0]
        count = x.shape[0] * (x.shape[1] if x.ndim == 5 else 1)
        grad = torch.is_grad_enabled() and module.training and module.stem.weight.requires_grad
        self.history_group(count, grad=grad, checkpointed=grad)

    def history_group(self, count, *, grad, checkpointed=False):
        """A phase replay already invokes the flat encoder on both passes."""
        stem, conv, dense, att, att_bwd, element = self.clip_cost
        fwd = 1 + int(checkpointed)
        # No image-input gradient on the stem.
        self.calls["history_clips"] += count
        self.ops["history_conv"] += count * (stem * (fwd + grad) + conv * (fwd + 2*grad))
        self.ops["history_dense"] += count * dense * (fwd + 2*grad)
        self.ops["history_attention"] += count * (att*fwd + att_bwd*grad)
        self.ops["history_elementwise"] += count * element * (fwd + 2*grad)

    def _bridge(self, module, args):
        x = args[0]
        rows = x.numel() // x.shape[-1]
        for i, layer in enumerate((module.proj1, module.proj2)):
            terms = 1
            if torch.is_grad_enabled():
                terms += int(layer.weight.requires_grad)
                terms += int(x.requires_grad if i == 0 else x.requires_grad or module.proj1.weight.requires_grad)
            self.ops["bridge"] += rows * terms * (2 * layer.in_features * layer.out_features + 8*layer.out_features)

    def _vision(self, module, args, kwargs):
        grid = kwargs.get("grid_thw")
        if grid is None:
            grid = args[1]
        if not len(module.blocks):
            return
        # Input metadata is already on the host. Do not introduce a D2H sync.
        if grid.device.type != "cpu":
            self.calls["vision_grid_unavailable"] += 1
            return
        shapes = grid.tolist()
        patches = sum(t*h*w for t, h, w in shapes)
        pairs = sum(t*(h*w)**2 for t, h, w in shapes)
        layer = module.blocks[0].attn
        blocks = len(module.blocks)
        grad = torch.is_grad_enabled() and module.training
        self.calls["vision_patches"] += patches
        self.ops["vision_patch"] += 2 * args[0].numel() * layer.dim * (1+int(grad and module.patch_embed.proj.weight.requires_grad))
        self.ops["vision_attention"] += blocks * attention_flops(pairs, layer.num_heads, layer.head_dim, backward=grad)
        if grad and (getattr(module, "phase_residency", None) or getattr(module, "gradient_checkpointing", False)):
            self.ops["vision_attention"] += blocks * attention_flops(pairs, layer.num_heads, layer.head_dim, backward=False)
        self.ops["vision_elementwise"] += patches * blocks * (16*layer.dim + 6*module.blocks[0].mlp.linear_fc1.out_features) * (1+3*grad)

    def lora(self, layer, x):
        grad = torch.is_grad_enabled()
        ga = grad and layer.lora_a.requires_grad
        gx = grad and x.requires_grad
        gb = grad and layer.lora_b.requires_grad
        a = layer.in_features * (1 + ga + gx)
        b = layer.out_features * (1 + gb + (gx or ga))
        rows = x.numel() // layer.in_features
        group = "vision_lora" if layer.adapter_role.startswith("vision_") else "text_lora"
        self.ops[group] += 2 * rows * layer.rank * (a + b)
        self.ops["adapter_sum"] += 2 * rows * layer.out_features * (1 + int(gx or ga or gb))

    def decoder(self, layer, batch, length, prefix, *, grad, split, cached_delta=0):
        # Each actual pass is billed separately, including the retained VJP.
        tokens = batch * length
        self.calls["text_layer_backward" if grad else "text_layer_forward"] += 1
        if layer.layer_type == "full_attention":
            att = layer.self_attn
            pairs = batch * length * (2*prefix + length + 1) // 2
            cost = attention_flops(pairs, att.config.num_attention_heads, att.head_dim,
                                   backward=grad, split_backward=split)
            self.ops["text_attention"] += cost
            # QK norm, rotary and output gate.
            self.ops["text_elementwise"] += tokens * (1 + 2*grad) * (
                9 * (att.config.num_attention_heads + att.config.num_key_value_heads) * att.head_dim
                + 5 * att.config.num_attention_heads * att.head_dim)
        else:
            a = layer.linear_attn
            hk, hv = a.head_k_dim, a.head_v_dim
            # Chunked gated delta: 64-token local pair and state products.
            # Count calculated tiles including the partially used final one.
            chunk = 64
            rows = batch * ((length + chunk - 1) // chunk) * chunk
            fwd = 3*hk*hv + chunk*(3*hk+2*hv) + chunk*chunk//3
            # Backward repeats WY and the forward state as well as two VJPs.
            bwd = 2*fwd + chunk*(hk+hv) + 2*hk*hv
            self.ops["linear_recurrence"] += 2 * a.num_v_heads * (rows * (fwd + grad*bwd) +
                ((cached_delta + chunk - 1) // chunk) * chunk * fwd)
            self.ops["linear_conv"] += 2 * batch * (length + (a.conv_kernel_size if prefix else 0)) * (
                a.conv_dim * a.conv_kernel_size) * (1+grad)
            self.ops["text_elementwise"] += tokens * a.num_v_heads * (12*hk + 10*hv + 8) * (1+2*grad)
        self.ops["text_elementwise"] += tokens * (1 + 2*grad) * (
            12*layer.mlp.hidden_size + 6*layer.mlp.down_proj.in_features)

    def finish_step(self, head, targets, updated):
        if targets:
            # Chunked native CE: logits in forward, recomputed logits and dX.
            vocab, width = head.weight.shape
            self.ops["output_head"] += 6 * targets * vocab * width
            self.ops["loss"] += targets * (9*vocab + 8*width)
        self.ops["adam"] += 14*updated

    def metrics(self, projections):
        parts = dict(self.ops)
        parts["text_base"] = 2 * projections.get("text", 0)
        parts["vision_base"] = 2 * projections.get("vision", 0)
        total = sum(parts.values())
        delta = total - self.last
        self.last = total
        return dict(scope="dense_train_flops_v2", estimated=True, parts=parts, calls=dict(self.calls),
                    total=total, step_total=delta, complete=not self.calls["vision_grid_unavailable"])
