"""Static image prefill for single-stream, resident Qwen3.8 benchmarks.

Owns a pair of graphs per benchmark runner (single grid / fixed prompt layout).
Neither image pixels nor the sequence states are constants. Rewind the runner
before an observation; neither graph may outlive its model or cache.
"""

from __future__ import annotations

import numpy as np
import torch

from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_cu_seqlens,
    get_vision_position_ids,
)
from tools.diagnostics import qwen38_fp8_latency as base


class StaticVision:
    """Frozen position data; pixel-dependent ops are the original HF modules."""

    def __init__(self, vision, grid):
        if vision.training or grid.shape != (1, 3) or grid[0, 0].item() != 1:
            raise ValueError(
                "Expected one still image and a frozen eval-mode vision tower"
            )
        if vision.config._attn_implementation != "sdpa":
            raise ValueError("This vision capture path requires SDPA")
        self.tower = vision
        # HF SDPA uses .tolist() for fixed split lengths; avoid any CUDA readback.
        self.cu = get_vision_cu_seqlens(grid.cpu())
        g = grid.to(device=vision.pos_embed.weight.device)
        idx, weights = get_vision_bilinear_indices_and_weights(
            g, vision.num_grid_per_side, vision.spatial_merge_size
        )
        self.bias = (
            (vision.pos_embed(idx) * weights[:, :, None])
            .sum(0)
            .to(vision.pos_embed.weight.dtype)
        )
        ids = get_vision_position_ids(g, vision.spatial_merge_size)
        rotary = vision.rotary_pos_emb(ids).reshape(self.bias.shape[0], -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        self.position_embeddings = (emb.cos(), emb.sin())

    def __call__(self, pixels):
        x = self.tower.patch_embed(pixels)
        x = (x + self.bias).reshape(x.shape[0], -1)
        for block in self.tower.blocks:
            x = block(
                x, cu_seqlens=self.cu, position_embeddings=self.position_embeddings
            )
        return self.tower.merger(x)


class GraphRun(base.Run):
    """Use normal eager prefill for the reference, then replay vision + text."""

    vision_graph = None
    prompt_graph = None

    def _visual(self):
        features = self.static_vision(self.pixels)
        self.input_rows[0].index_copy_(0, self.img_indices, features)

    def _prompt(self):
        hidden = self.forward(self.input_rows, self.pos[..., self.prefix :])
        logits = self.output(hidden)
        return logits, logits.argmax()

    def _feed(self, payload):
        if not torch.equal(payload["image_grid_thw"], self.grid):
            raise ValueError("Changed image grid requires another prefill graph")
        image = payload["pixel_values"]
        if image.shape != self.pixels.shape:
            raise ValueError("Unexpected pixel tensor size")
        self.pixels.copy_(image, non_blocking=True)
        # Refresh native text too. The visual rows are replaced inside the graph.
        self.input_rows.copy_(self.cpu_emb(self.sample["input_ids"][:, self.prefix :]))

    def image(self, timings):
        if self.vision_graph is None:
            return super().image(timings)
        if self.cache.cursor != self.prefix:
            raise RuntimeError("Incorrect cache boundary before image prefill")
        start = base.clock()
        payload = base.prepare_current_image(self.rgb)
        self._feed(payload)
        self.uploaded.record()
        self.vision_graph.replay()
        self.seen.record()
        self.prompt_graph.replay()
        self.cache.cursor = self.total  # graph advanced the device cursor
        self.predicted.record()
        token = int(self.graph_first.item())
        end = base.clock()
        vision_ms = self.uploaded.elapsed_time(self.seen)
        text_ms = self.seen.elapsed_time(self.predicted)
        hot_ms = 1000 * (end - start)
        timings.update(
            hot_ms=hot_ms,
            vision_ms=vision_ms,
            current_text_ms=text_ms,
            preprocess_ms=hot_ms - vision_ms - text_ms,
        )
        if not torch.isfinite(self.graph_logits).all().item():
            raise RuntimeError("non-finite graph logits")
        return token, self.graph_logits

    def capture_prefill(self, snapshot, ref, ids):
        if self.overlay is not None or self.graph is not None:
            raise ValueError(
                "Resident tower and prefill-before-decode capture required"
            )
        self.grid = self.sample["image_grid_thw"].cpu().clone()
        self.static_vision = StaticVision(self.model.model.visual, self.grid)
        example = base.prepare_current_image(self.rgb)
        self.pixels = torch.empty_like(
            example["pixel_values"], device="cuda", dtype=base.BF
        )
        self.input_rows = torch.empty(
            (1, self.total - self.prefix, self.embedding.shape[-1]),
            device="cuda",
            dtype=base.BF,
        )
        self.uploaded, self.seen, self.predicted = [
            torch.cuda.Event(enable_timing=True) for _ in range(3)
        ]
        self.cache.rewind(snapshot)
        self._feed(example)
        self._visual()
        warm, _ = self._prompt()
        torch.testing.assert_close(warm, ref, rtol=0, atol=0)
        self.cache.rewind(snapshot)
        base.sync()
        vision = torch.cuda.CUDAGraph()
        prompt = torch.cuda.CUDAGraph()
        with torch.cuda.graph(vision):
            self._visual()
        try:
            with torch.cuda.graph(prompt):
                self.graph_logits, self.graph_first = self._prompt()
        finally:
            # During capture Python advanced, but the kernels didn't run.
            self.cache.cursor = self.prefix
        self.vision_graph, self.prompt_graph = vision, prompt
        self.cache.rewind(snapshot)
        first, replay = self.image({})
        torch.testing.assert_close(replay, ref, rtol=0, atol=0)
        test_ids, _ = self.sequence(first, len(ids))
        if test_ids != ids:
            raise RuntimeError("Prefill graph changed initial tokens")
        # A second observation defeats a false positive from accidentally
        # capturing the first frame as a constant. Only the pixels change.
        original = self.rgb
        try:
            self.rgb = np.ascontiguousarray(original[:, ::-1, :])
            self.cache.rewind(snapshot)
            _, expected = super().image({})
            self.cache.rewind(snapshot)
            _, changed = self.image({})
            torch.testing.assert_close(changed, expected, rtol=0, atol=0)
            if torch.equal(changed, ref):
                raise RuntimeError("The second image produced unchanged logits")
        finally:
            self.rgb = original
            self.cache.rewind(snapshot)
        self.details.update(
            prefill_check="two inputs, bit-identical logits",
            vision_graph=True,
            prompt_graph=True,
        )
        base.emit(
            "prefill_graph_check",
            equal_logits=True,
            inputs=2,
            n_equal=len(ids),
            **base.mem(),
        )
