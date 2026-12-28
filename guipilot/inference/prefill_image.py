"""Single-image prefill for the resident execution worker (no training state)."""
from __future__ import annotations

import numpy as np
import torch

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.capture.preprocess import _resize_rgb_frame, _validate_rgb_frame, qwen_smart_resize
from guipilot.inference.conversation import current_turn_prefix_ids


def patch_rows(rgb, lookup):
    """Match the recorder's (merge row,col, patch row,col, C,T,H,W) exactly."""
    h, w, _ = rgb.shape
    # A 256-entry table reproduces NumPy FP32 normalization *then* the
    # tower's dtype cast. Only send RGB bytes; duplicate time locally.
    rows = lookup[rgb.long()].view(h // 32, 2, 16, w // 32, 2, 16, 3)
    rows = rows.permute(0, 3, 1, 4, 6, 2, 5).unsqueeze(5)
    return rows.expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(-1, 1536)


class ImageLayout:
    """Geometry, not pixels. A known action prefix is plain text after the image."""

    def __init__(self, model, tokenizer, schema, height, width):
        self.size = qwen_smart_resize(height, width)
        h, w = self.size
        self.grid = torch.tensor([[1, h // 16, w // 16]], dtype=torch.long)
        self.count = h * w // 1024
        self.ids = current_turn_prefix_ids(tokenizer, image_token_count=self.count,
                                           schema=schema, action_representation=NATIVE_TEXT_V1)
        self.start = self.ids.index(schema.image_pad_id)
        self.stop = self.start + self.count
        self.pad = schema.image_pad_id
        if self.ids[self.start:self.stop] != (self.pad,) * self.count or self.ids.count(self.pad) != self.count:
            raise ValueError("Expected exactly one contiguous native image")
        ids = torch.tensor([self.ids])
        # CPU layout once, using the very same local Qwen M-RoPE implementation.
        self.positions, self.delta = model.get_rope_index(
            ids, mm_token_type_ids=(ids == self.pad).int(), image_grid_thw=self.grid)

    def extend(self, length):
        if length < len(self.ids):
            raise ValueError("Truncated image prompt")
        if length == len(self.ids):
            return self.positions
        tail = torch.arange(len(self.ids), length).view(1, 1, -1) + self.delta
        return torch.cat((self.positions, tail.expand(3, 1, -1)), dim=-1)


class CurrentImage:
    """One resident grid. Never reuse the output features of an earlier image."""

    def __init__(self, tower, layout):
        self.layout = layout
        self.tower = tower
        self.device = tower.patch_embed.proj.weight.device
        table = (np.arange(256, dtype=np.float32) / 255.0 - 0.5) / 0.5
        self.lookup = torch.from_numpy(table).to(device=self.device, dtype=tower.dtype)
        self.pixels = torch.zeros((*layout.size, 3), device=self.device, dtype=torch.uint8)

    def prepare(self):
        # Only called once on a frozen, resident tower. The training path
        # must recompute interpolation whenever the weights are updated.
        from guipilot.models.qwen_vision_ops import qwen_vision_position_embedding

        tower = self.tower
        if tower.training or torch.is_grad_enabled():
            raise RuntimeError("Only frozen inference positions may be cached")
        indices, weights, ids, self.cu = tower._get_or_build_metadata(
            self.layout.grid, target_device=self.device)
        self.bias = qwen_vision_position_embedding(tower.pos_embed.weight, indices, weights).to(tower.dtype)
        angles = tower.rotary_pos_emb(ids).reshape(self.bias.shape[0], -1)
        self.rope = (angles.cos().to(tower.dtype), angles.sin().to(tower.dtype))

    def __call__(self):
        patches = patch_rows(self.pixels, self.lookup)
        x = self.tower.patch_embed(patches) + self.bias
        for block in self.tower.blocks:
            x = block(x, cu_seqlens=self.cu, position_embeddings=self.rope)
        return self.tower.merger(x)

    def upload(self, frame):
        rgb = _validate_rgb_frame(frame)
        if qwen_smart_resize(*rgb.shape[:2]) != self.layout.size:
            raise ValueError("Image grid changed during prefill")
        resized = _resize_rgb_frame(rgb, *self.layout.size)
        self.pixels.copy_(torch.from_numpy(np.ascontiguousarray(resized)), non_blocking=True)
