"""Bounded CUDA prefill for the desktop worker. No model or input is loaded here.

Only the worker opts in. Training, rolling-residency CLI and the reference
provider keep their own cache protocols. All launches are serialized.
"""
from __future__ import annotations

import logging

import torch

from guipilot.inference.prefill_cache import LiveCache, storage_bytes
from guipilot.inference.prefill_image import CurrentImage, ImageLayout
from guipilot.capture.preprocess import qwen_smart_resize


LOG = logging.getLogger(__name__)

# 8 sessions, 40,137 windows: median history append 33; current input
# 734 + median 12 queued tokens. Caps are for workspace, NOT for truncation.
HISTORY_SIZES = (32, 48, 128, 256)
IMAGE_TAIL_SIZES = (34, 162)
HISTORY_LIMIT = 32768
MAX_DECODE = 2048


class Prefix:
    """Identity, not just length, ties one history to the current KV contents."""

    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length


class Graph:
    """Static buffers never escape, except for immediate same-stream use."""

    def __init__(self, compute):
        stream = torch.cuda.current_stream()
        if stream == torch.cuda.default_stream():
            raise RuntimeError("Prefill graphs must be prepared on a side stream")
        for _ in range(2):
            compute()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = compute()

    def __call__(self):
        self.graph.replay()
        return self.result


class TextBucket:
    """Warm at load, capture once, replay with updated positions and true length."""

    def __init__(self, engine, size, *, predict):
        self.size = size
        self.cache = engine.cache
        self.text = engine.text
        self.head = engine.model.qwen.lm_head if predict else None
        self.rows = torch.arange(size, device=engine.device)
        self.count = torch.full((), size, dtype=torch.long, device=engine.device)
        self.x = engine.text.embed_tokens.weight.new_zeros(1, size, engine.cfg.hidden_size)
        if predict:
            self.pos = engine.layout.extend(size).to(engine.device)
        else:
            self.pos = self.rows[None, :]
        self.run = Graph(self._compute)

    def _compute(self):
        # Only nonempty prefixes use buckets. Bind the device cursor rather
        # than baking the capture-time prefix length into the RoPE positions.
        cache = self.cache
        cache.set_real_rows(self.rows, self.count)
        try:
            result = self.text(inputs_embeds=self.x, position_ids=self.pos + cache.length,
                               past_key_values=cache, use_cache=True)
        finally:
            cache.clear_real_rows()
        if self.head is not None:
            last = result.last_hidden_state.index_select(1, (self.count - 1).view(1))
            return self.head(last)[0, 0]

    def __call__(self, x):
        n = x.shape[1]
        self.x[:, :n].copy_(x)
        self.x[:, n:].zero_()
        self.count.fill_(n)
        return self.run()


class ResidentPrefill:
    def __init__(self, model, layout, *, limit=HISTORY_LIMIT, decode=MAX_DECODE, attend=None):
        self.model = model
        self.text = model.qwen.model.language_model
        self.cfg = self.text.config
        self.device = self.text.embed_tokens.weight.device
        self.layout = layout
        self.image = CurrentImage(model.qwen.model.visual, layout)
        self.image.prepare()
        self.vision = self.image
        self.history_image = self.history_input = None
        self.limit, self.decode = limit, decode
        self.cache = LiveCache(self.cfg, capacity_for(layout, limit, decode),
                               self.device, self.text.embed_tokens.weight.dtype, attend=attend)
        self.delta = layout.delta.to(self.device)
        self.prefix = None
        self.graphs = {True: [], False: []}
        self.last_sizes = {}
        self.text.rotary_emb.inv_freq = self.text.rotary_emb.inv_freq.to(self.device)

    def _history_image(self):
        return self.model.memory_bridge(self.model.memory_encoder(self.history_input))

    def supports(self, history, frame, cut):
        return (qwen_smart_resize(*frame.shape[:2]) == self.layout.size
                and history.length <= self.limit
                and history.length + len(self.layout.ids) + len(cut.prefix_ids)
                + history.config.max_native_new_tokens <= self.cache.capacity)

    def warm(self, *, history_sizes=HISTORY_SIZES, image_tails=IMAGE_TAIL_SIZES):
        """Synthetic data only. Never capture a graph under a keypress deadline."""
        self.vision = Graph(self.image)
        self.vision()
        if self.model.memory_encoder is not None:
            spec = self.model.config.vision
            self.history_input = torch.zeros((1, 1, spec.input_channels, spec.image_height, spec.image_width),
                                             device=self.device, dtype=torch.uint8)
            self.history_image = Graph(self._history_image)
            self.history_image()
        c = self.cache
        c.restore(0)
        # Seed the previous convolution and recurrence with a real text
        # forward. Each graph begins at the SAME committed prefix.
        self._text(self.text.embed_tokens(torch.zeros((1, 16), device=self.device,
                                                        dtype=torch.long)), predict=False)
        c.commit()
        for predict, sizes in [(False, history_sizes),
                               (True, [len(self.layout.ids) + n for n in image_tails])]:
            for size in sizes:
                c.restore(c.committed)
                c.require(size)
                bucket = TextBucket(self, size, predict=predict)
                self.graphs[predict].append(bucket)
                bucket.run()
        c.restore(0)

    def _text(self, x, *, predict):
        c = self.cache
        n = x.shape[1]
        bucket = next((b for b in self.graphs[predict] if n <= b.size), None)
        # Uncached first prefix and rare long deltas use the exact original
        # sequence. Never spend time capturing an unusual length during play.
        use_graph = bucket is not None and c.cursor > 0 and n > 1
        if use_graph and c.cursor + bucket.size > c.capacity:
            use_graph = False
        c.require(n)
        self.last_sizes[predict] = bucket.size if use_graph else 0
        if use_graph:
            logits = bucket(x)
        else:
            positions = self.layout.extend(n).to(self.device) + c.cursor if predict else None
            out = self.text(inputs_embeds=x, position_ids=positions, past_key_values=c, use_cache=True)
            logits = self.model.qwen.lm_head(out.last_hidden_state[:, -1:])[0, 0] if predict else None
        c.cursor += n
        c.length.add_(n)
        return logits

    def _embed_history(self, ids, indices, positions, clips):
        if not len(positions) == len(indices) == (0 if clips is None else clips.shape[1]):
            raise ValueError("History and visual slot counts disagree")
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        x = self.text.embed_tokens(inputs)
        if clips is None:
            return x
        if any(not 0 <= p < len(ids) or ids[p] != self.model.config.gui_frame_memory_pad_id
               for p in positions) or len(set(positions)) != len(positions):
            raise ValueError("History slots must reference distinct memory placeholders")
        if self.history_input is not None and clips.shape == self.history_input.shape:
            self.history_input.copy_(clips, non_blocking=True)
            slots = self.history_image()
        else:
            slots = self.model.memory_bridge(self.model.memory_encoder(clips))
        if slots.shape != (1, len(positions), x.shape[-1]):
            raise ValueError("History image embedding layout changed")
        if len(positions) == 1:
            x[:, positions[0]].copy_(slots[:, 0])
        else:
            x.index_copy_(1, torch.tensor(positions, device=self.device), slots.to(x.dtype))
        return x

    def _append(self, history, check):
        c = self.cache
        cached = history.cache
        if cached is not None and cached is not self.prefix:
            history.invalidate()
            cached = None
        history.reused = cached.length if cached else 0
        c.restore(history.reused)
        self.last_sizes.clear()
        for chunk in history._prefill_chunks():
            if not chunk[0]:
                continue
            if check:
                check()
            self._text(self._embed_history(*chunk), predict=False)
        if c.cursor != history.length or c.cursor > self.limit:
            raise RuntimeError("执行历史长度与实际写入长度不一致")
        if c.cursor != c.committed:
            c.commit()
        history.cached_turns = len(history.turns)
        self.prefix = history.cache = Prefix(c.cursor)

    @torch.inference_mode()
    def provider(self, history, frame, cut):
        check = getattr(history, "check", None)
        try:
            self._append(history, check)
            if check:
                check()
            # No repeated tokenize / position scan or full masked_scatter.
            # The text part of the suffix ends with the real pending actions.
            layout = self.layout
            if layout.pad in cut.prefix_ids:
                raise ValueError("Action prefix cannot contain an image placeholder")
            suffix = layout.ids + tuple(cut.prefix_ids)
            self.cache.require(len(suffix) + history.config.max_native_new_tokens)
            self.image.upload(frame)
            x = self.text.embed_tokens(torch.tensor([suffix], device=self.device, dtype=torch.long))
            feat = self.vision()
            if feat.shape != (layout.count, x.shape[-1]):
                raise ValueError("Image features and native placeholders differ")
            x[0, layout.start:layout.stop].copy_(feat)
            if check:
                check()
            logits = self._text(x, predict=True)
            return LiveBranch(self, logits.clone())
        except BaseException:
            self.invalidate()
            history.invalidate()
            raise

    @torch.inference_mode()
    def invalidate(self):
        self.cache.restore(0)
        self.prefix = None


class LiveBranch:
    """A single reply may extend only the current scratch tail, not the prefix."""

    def __init__(self, engine, first):
        self.engine = engine
        self.cache = engine.cache
        self.generation = self.cache.generation
        self.seen = self.cache.cursor
        self.first = first
        self.prefix = None

    @torch.inference_mode()
    def __call__(self, request):
        c, engine = self.cache, self.engine
        if c.generation != self.generation or c.cursor != self.seen:
            raise RuntimeError("上一张截图的推理分支已经失效")
        ids = request.prefix_token_ids
        if self.prefix is None and not ids:
            self.prefix = ()
            return self.first
        if self.prefix is None or not ids or ids[:-1] != self.prefix:
            raise ValueError("解码序列与缓存不连续")
        c.require(1)
        position = (engine.delta + self.seen).view(1, 1, 1).expand(3, 1, 1)
        out = engine.text(input_ids=torch.tensor([[ids[-1]]], device=engine.device),
                          position_ids=position, past_key_values=c, use_cache=True)
        c.cursor += 1
        c.length.add_(1)
        self.seen, self.prefix = c.cursor, ids
        return engine.model.qwen.lm_head(out.last_hidden_state)[0, 0]


def capacity_for(layout, limit=HISTORY_LIMIT, decode=MAX_DECODE):
    return limit + len(layout.ids) + max(IMAGE_TAIL_SIZES) + decode


@torch.inference_mode()
def prepare_execution_prefill(handle, tokenizer, schema):
    """Install only after all captures succeed, before anyone can send input."""
    try:
        return _prepare(handle, tokenizer, schema)
    except torch.cuda.OutOfMemoryError:
        # Drop every partial graph and its references first; no observation
        # or command has been accepted yet. Do not retry live model errors.
        LOG.warning("执行预热显存不足，使用普通前向")
    torch.cuda.empty_cache()
    return False


def _prepare(handle, tokenizer, schema):
    runtime = handle.model
    device = torch.device(handle.device)
    if (device.type != "cuda" or runtime.backbone_store is None
            or runtime.dtype != torch.bfloat16 or torch.cuda.get_device_capability(device) != (12, 0)):
        return False
    model = runtime.model
    qwen = model.qwen.model
    cfg = qwen.language_model.config
    if (cfg.feed_forward_kind != "dense" or qwen.visual.patch_size != 16
            or qwen.visual.spatial_merge_size != 2 or model.training):
        return False
    layout = ImageLayout(qwen, tokenizer, schema, handle.expected_rgb_height, handle.expected_rgb_width)
    capacity = capacity_for(layout)
    required = storage_bytes(cfg, capacity, runtime.dtype)
    torch.cuda.empty_cache()
    if capacity > cfg.max_position_embeddings or torch.cuda.mem_get_info(device)[0] < required + (3 << 30):
        return False
    from guipilot.models.qwen3_5_moe_runtime import qwen_ensure_native_visual_device
    with torch.cuda.device(device):
        qwen_ensure_native_visual_device(model.qwen, qwen.language_model.embed_tokens.weight.device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with torch.cuda.stream(stream):
                engine = ResidentPrefill(model, layout)
                engine.warm()
        finally:
            stream.synchronize()
    runtime.execution_prefill = engine
    return True
