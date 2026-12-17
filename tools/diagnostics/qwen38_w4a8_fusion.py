"""Fuse shared-input QDA W4A8 projections in a loaded inference model.

Packed rows and their per-group scales are independent across output channels.
Concatenating both along N retains their layout and lets PackedLinear quantize
the common input only once. No change to the HF attention/MLP implementations.
"""

from __future__ import annotations

from threading import local

import torch
from torch import nn


_GROUPS = {
    "mlp": ("gate_proj", "up_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z"),
}


class _Scope(local):
    """One pending result per enclosing module call, never across calls."""

    def __init__(self):
        self.stack = []

    def enter(self, module, args):
        self.stack.append(None)

    def leave(self, module, args, output):
        # always_call also runs when e.g. q_norm fails before k_proj runs.
        if self.stack:
            self.stack.pop()


class _Projection(nn.Module):
    def __init__(self, scope, widths, index, dense, fused=None):
        super().__init__()
        self.scope = scope
        self.widths = widths
        self.index = index
        self.dense = dense
        # Only the first projection owns the buffers. Followers hold no weights.
        self.fused = fused

    def forward(self, x):
        stack = self.scope.stack
        if not stack:
            raise RuntimeError("A fused projection requires its enclosing module call")
        if self.index == 0:
            if stack[-1] is not None:
                raise RuntimeError("Repeated fused projection in one module call")
            parts = self.fused(x).split(self.widths, dim=-1)
            stack[-1] = (x, parts, 1)
        else:
            pending = stack[-1]
            if pending is None or pending[0] is not x or pending[2] != self.index:
                raise RuntimeError("Fused projection input or call order changed")
            _, parts, _ = pending
            stack[-1] = (
                None if self.index + 1 == len(parts) else (x, parts, self.index + 1)
            )
        part = parts[self.index]
        # HF conv/attention expect compact per-token rows. For decode, contiguous()
        # alone leaves singleton strides at the combined width; view_as fixes them
        # without copying. MLP's pointwise SiLU and multiply accept strided views.
        return part.contiguous().view_as(part) if self.dense else part


def _validate(owner, names):
    first = getattr(owner, names[0])
    for name in names:
        op = getattr(owner, name)
        packed, scales = getattr(op, "packed", None), getattr(op, "scales", None)
        if not (
            type(op) is type(first)
            and isinstance(packed, torch.Tensor)
            and packed.ndim == 2
            and isinstance(scales, torch.Tensor)
            and packed.dtype == torch.int32
            and packed.device == first.packed.device
            and packed.size(0) > 0
            and packed.size(0) % 16 == 0
            and packed.size(1) == first.packed.size(1) > 0
            and packed.size(1) % 16 == 0
            and scales.shape == (packed.size(0), packed.size(1) // 16)
            and scales.dtype == first.scales.dtype
            and scales.device == packed.device
            and scales.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and getattr(op, "bias", None) is None
            and getattr(op, "fast_unpack", False)
            == getattr(first, "fast_unpack", False)
        ):
            raise ValueError(
                f"Expected compatible symmetric W4A8 G128 projections: {names}"
            )


def _install(owner, kind):
    names = _GROUPS[kind]
    ops = [getattr(owner, name) for name in names]
    first = ops[0]
    widths = tuple(op.packed.size(0) for op in ops)
    packed = torch.cat([op.packed for op in ops], dim=0)
    scales = torch.cat([op.scales for op in ops], dim=0)
    fused = type(first)(packed, scales, (sum(widths), packed.size(1) * 8))
    fused.projection_widths = widths
    if hasattr(first, "fast_unpack"):
        fused.fast_unpack = first.fast_unpack
    scope = _Scope()
    for i, name in enumerate(names):
        projection = _Projection(
            scope, widths, i, kind != "mlp", fused if i == 0 else None
        )
        setattr(owner, name, projection.eval())
    owner.register_forward_pre_hook(scope.enter, prepend=True)
    owner.register_forward_hook(scope.leave, always_call=True)


@torch.no_grad()
def fuse_shared_inputs(model) -> dict:
    """Apply once after W4A8 loading, before graph capture; return JSON-safe counts."""
    if model.training:
        raise ValueError("Shared-input W4A8 fusion requires an eval model")
    groups = []
    counts = dict.fromkeys(_GROUPS, 0)
    for layer in model.model.language_model.layers:
        for kind, names in _GROUPS.items():
            owner = getattr(layer, kind, None)
            if owner is not None:
                _validate(owner, names)
                groups.append((owner, kind))
                counts[kind] += 1
    # Validate all groups before changing any. Never build a list of source
    # matrices: release each group's original buffers before merging the next.
    for owner, kind in groups:
        _install(owner, kind)
    original = sum(counts[kind] * len(names) for kind, names in _GROUPS.items())
    return dict(
        groups=counts,
        merged=len(groups),
        source_projections=original,
        saved_projections=original - len(groups),
    )
