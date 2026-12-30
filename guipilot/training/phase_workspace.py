"""Mutually exclusive GPU phases for the native-vocabulary, dense W4 trainer.

Host Parameters *are* the FP32 masters. Temporary BF16 leaves only exist during
one phase (including its entire reentrant backward). Never expose a device view
to AdamW or retain an autograd graph across a workspace hand-off.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import os

import torch
from torch import nn


def _align(n):
    return (n + 255) & ~255


def history_group_size(configured, frames, *, adaptive):
    """Keep private deltas lean; use a wider tile only for substantial histories."""
    return 5 if adaptive and configured == 4 and frames >= 64 else configured


def _root(x, offset, size):
    # Separate version counters for disjoint work ranges. set_ offsets are
    # relative to storage, not to the narrowed tensor.
    if x.dtype != torch.uint8 or offset < 0 or offset + size > x.numel():
        raise ValueError("phase slot outside workspace")
    return x.new_empty(0).set_(x.untyped_storage(), x.storage_offset() + offset, (size,), (1,))


@dataclass
class _Item:
    owner: nn.Module
    name: str
    master: nn.Parameter
    offset: int

    def view(self, data):
        return data.narrow(0, self.offset, self.master.numel()).view_as(self.master)


class _Group:
    def __init__(self, modules, depot):
        self.items = []
        used = 0
        # Contiguous trainable prefix; frozen tower bytes never get a gradient.
        for trainable in (True, False):
            for module, select in modules:
                for name, p in module.named_parameters():
                    if not select(name) or p.requires_grad != trainable:
                        continue
                    if p.device.type != "cpu" or (trainable and p.dtype != torch.float32):
                        raise ValueError(f"expected host Parameter: {name}")
                    parent, _, key = name.rpartition(".")
                    self.items.append(_Item(module.get_submodule(parent), key, p, used // 2))
                    used = _align(used + 2 * p.numel())
            if trainable:
                self.grad_size = used
        self.size = used
        self.buffer = depot.fixed_host(used).view(torch.bfloat16)
        self.refresh(all_items=True)

    @torch.no_grad()
    def refresh(self, *, all_items=False):
        for item in self.items:
            if all_items or item.master.grad is not None:
                item.view(self.buffer).copy_(item.master)

    @contextmanager
    def bind(self, slot, backward, queue=None):
        weights = _root(slot, 0, self.size).view(torch.bfloat16)
        weights.copy_(self.buffer, non_blocking=True)
        touched = []
        if backward:
            grads = _root(slot, self.size, self.grad_size).view(torch.bfloat16)
            grads.zero_()
        try:
            for item in self.items:
                learn = backward and item.master.requires_grad
                leaf = nn.Parameter(item.view(weights), requires_grad=learn)
                if learn:
                    leaf.grad = item.view(grads)
                    leaf.register_post_accumulate_grad_hook(lambda p, i=item: touched.append(i))
                item.owner._parameters[item.name] = leaf
            yield
            if touched:
                # CNN chunks may have accumulated into the same leaf several times.
                queue.submit(grads, tuple({id(i): i for i in touched}.values()))
        finally:
            for item in self.items:
                item.owner._parameters[item.name] = item.master


class _GradientQueue:
    """At most two ordered BF16 transfers. Only one CPU writer per window."""

    def __init__(self, max_bytes, depot):
        self.host = [depot.fixed_host(max_bytes).view(torch.bfloat16) for _ in range(2)]
        self.pending = [None, None]
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="host-grad")
        self.cursor = 0
        self.transferred = 0

    @staticmethod
    @torch.no_grad()
    def _add(event, host, touched):
        if event is not None:
            event.synchronize()
        for item in touched:
            grad = item.view(host)
            if item.master.grad is None:
                item.master.grad = grad.float()
            else:
                item.master.grad.add_(grad)

    def submit(self, packed, touched):
        i = self.cursor
        self.cursor ^= 1
        if self.pending[i] is not None:
            self.pending[i].result()
        host = self.host[i][: packed.numel()]
        host.copy_(packed.detach(), non_blocking=packed.is_cuda and host.is_pinned())
        ready = torch.cuda.current_stream(packed.device).record_event() if packed.is_cuda else None
        self.transferred += packed.nbytes
        self.pending[i] = self.worker.submit(self._add, ready, host, touched)

    def drain(self):
        for i, job in enumerate(self.pending):
            if job is not None:
                job.result()
                self.pending[i] = None

    def close(self):
        try:
            self.drain()
        finally:
            self.worker.shutdown()
            self.host.clear()


def _everything(_):
    return True


class PhaseWorkspace:
    def __init__(self, engine, optimizer):
        self.engine = engine
        self.device = engine.device
        self.model = engine.model
        self.depot = engine.activation_depot
        self.active = None
        self.previous = None
        self.stream = None
        self.pool = engine.manager.parameter_transfer_pool
        self.arena = engine.arena
        text = self.model.qwen.model.language_model
        self.visual = self.model.qwen.model.visual
        self.encoder = self.model.memory_encoder
        self.bridge = self.model.memory_bridge
        self.head = self.model.qwen.lm_head
        self.embedding = self.model.qwen.get_input_embeddings()
        self.history_chunk = int(
            os.environ.get(
                "GUIPILOT_HISTORY_CHUNK", getattr(self.encoder.config, "training_clip_chunk_size", 4)
            )
        )
        self.adaptive_history = "GUIPILOT_HISTORY_CHUNK" not in os.environ
        self.head_chunk = int(os.environ.get("GUIPILOT_HEAD_VOCAB_CHUNK", "4096"))
        if self.history_chunk <= 0 or self.head_chunk <= 0:
            raise ValueError("history/head chunk must be positive")
        self.text = [
            _Group([(layer, lambda n: n.endswith((".lora_a", ".lora_b")))], self.depot)
            for layer in text.layers
        ]
        self.vision = _Group([(self.visual, _everything)], self.depot)
        self.history = _Group([(self.encoder, _everything), (self.bridge, _everything)], self.depot)
        self.groups = (*self.text, self.vision, self.history)
        covered = {
            id(item.master) for group in self.groups for item in group.items if item.master.requires_grad
        }
        covered.update(id(p) for p in text.norm.parameters() if p.requires_grad)
        if covered != {id(p) for p in optimizer.named_parameters().values()}:
            raise RuntimeError("phase plan does not exactly cover the trainable Parameters")
        self.text_offset = sum(map(_align, self.pool.slot_capacities_bytes))
        self.text_offset += _align(self.arena.value_layout.arena_bytes) + _align(
            self.arena.layout.arena_bytes
        )
        self.adapter_stride = max(g.size + g.grad_size for g in self.text)
        self.head_stride = _align(2 * self.head.weight.shape[1] * min(self.head_chunk, len(self.head.weight)))
        self.sizes = {
            "text": self.text_offset + self.adapter_stride * engine.schedule.max_resident_layers,
            "vision": self.vision.size + self.vision.grad_size,
            "history": self.history.size + self.history.grad_size,
            "head": 2 * self.head_stride,
        }
        self.buffer = torch.empty(max(self.sizes.values()), device=self.device, dtype=torch.uint8)
        pos = 0

        def take(size):
            nonlocal pos
            view = _root(self.buffer, pos, size)
            pos += _align(size)
            return view

        self.pool.bind_workspace(take(s) for s in self.pool.slot_capacities_bytes)
        self.arena.bind_workspace(
            take(self.arena.value_layout.arena_bytes), take(self.arena.layout.arena_bytes)
        )
        self.head_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.queue = _GradientQueue(max(g.grad_size for g in self.groups), self.depot)
        self.model.phase_workspace = self
        self.head.phase_workspace = self
        optimizer.workspace = self
        self.loads = {key: 0 for key in self.sizes}
        self.shared_images = 0

    def _switch(self, phase):
        if self.active is not None:
            raise RuntimeError(f"phase {self.active} still owns the workspace requested by {phase}")
        if self.device.type == "cuda":
            current = torch.cuda.current_stream(self.device)
            if current != self.stream or self.previous != phase:
                if self.stream is not None and self.stream != current:
                    current.wait_stream(self.stream)
                if self.previous == "text":
                    # Retire speculative leases before another phase overwrites their bytes.
                    self.engine.manager.reset_execution_state()
                    for stream in (self.pool.h2d_stream, self.arena._h2d_stream, self.arena._d2h_stream):
                        if stream is not None:
                            current.wait_stream(stream)
                if self.previous == "head":
                    current.wait_stream(self.head_stream)
                if phase == "text":
                    self.pool.h2d_transfer_stream().wait_stream(current)
                    if self.arena._h2d_stream is None:
                        self.arena._h2d_stream = torch.cuda.Stream(device=self.device)
                    self.arena._h2d_stream.wait_stream(current)
                self.stream = current
        self.previous = phase
        self.loads[phase] += 1

    @contextmanager
    def bind(self, phase, *, backward=False, layers=()):
        self._switch(phase)
        self.active = phase
        try:
            with ExitStack() as stack:
                if phase == "text":
                    for index, layer in enumerate(layers):
                        slot = _root(
                            self.buffer, self.text_offset + index * self.adapter_stride, self.adapter_stride
                        )
                        stack.enter_context(self.text[layer].bind(slot, backward, self.queue))
                else:
                    stack.enter_context(getattr(self, phase).bind(self.buffer, backward, self.queue))
                yield
        finally:
            self.active = None

    def refresh(self):
        for group in self.groups:
            group.refresh()

    def close(self):
        self.queue.close()
        self.model.phase_workspace = None
        self.head.phase_workspace = None
        self.groups = self.text = ()
        self.history = self.vision = self.buffer = None

    def lookup(self, ids):
        # Image placeholders and repeated instructions can dominate a batch.
        rows, inverse = torch.unique(ids.cpu(), return_inverse=True)
        values = self.embedding(rows).to(device=ids.device)
        return values.index_select(0, inverse.flatten().to(ids.device)).view(*ids.shape, -1)

    def shared_images_for_batch(self, clips, indices, slots):
        """Prove prefix identity, including pixels; never infer equality from length alone."""
        if (
            clips.ndim != 5
            or len(clips) < 2
            or clips.is_cuda
            or slots is None
            or indices is None
            or indices.shape != clips.shape[:2]
            or len(slots) != len(clips)
        ):
            return None
        counts = slots.sum(dim=1).tolist()
        longest = max(range(len(counts)), key=counts.__getitem__)
        if counts[longest] != clips.shape[1] or counts[longest] == 0:
            return None
        frame_numbers = indices.cpu()
        for i, n in enumerate(counts):
            if (
                i != longest
                and n
                and (
                    not torch.equal(frame_numbers[i, :n], frame_numbers[longest, :n])
                    or not torch.equal(clips[i, :n], clips[longest, :n])
                )
            ):
                return None
        self.shared_images += sum(counts) - counts[longest]
        # ExpandBackward reduces every real branch contribution; unused/padded
        # slots never enter the token stream. Sum the branches in FP32.
        unique = self.encode(clips[longest : longest + 1], indices[longest : longest + 1])
        return unique.float().expand(len(counts), -1, -1)

    def encode(self, clips, indices):
        if clips.ndim not in (4, 5) or clips.shape[-3] != self.encoder.config.input_channels:
            raise ValueError("bad history clip layout")
        shape = (len(clips), clips.shape[1] if clips.ndim == 5 else 1)
        if indices is not None and (
            indices.shape != shape or indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("history frame index shape or type changed")
        anchor = torch.empty(0, device=self.device, requires_grad=True)
        return _History.apply(anchor, clips.reshape(-1, *clips.shape[-3:]), self).view(*shape, -1)

    def _history_chunk(self, chunk):
        # _forward_flat skips the module's pre-hook. Charge only this actual
        # pass (including an explicit backward recompute, not a nested one).
        meter = getattr(getattr(self, "engine", None), "frozen_compute", None)
        if meter is not None:
            meter.training_work.history_group(len(chunk), grad=torch.is_grad_enabled())
        features = self.encoder._forward_flat(chunk, compute_dtype=torch.bfloat16)
        return self.bridge(features.unsqueeze(0)).squeeze(0)

    def group_width(self, count):
        return history_group_size(self.history_chunk, count, adaptive=getattr(self, "adaptive_history", False))

    def history_backward(self, clips, gradient):
        flat = clips.reshape(-1, *clips.shape[-3:])
        dy = gradient.reshape(-1, gradient.shape[-1])
        if len(flat) != len(dy):
            raise ValueError("history image count differs from token gradients")
        with self.bind("history", backward=True), torch.enable_grad():
            width = self.group_width(len(flat))
            for start in range(0, len(flat), width):
                sl = slice(start, start + width)
                out = self._history_chunk(flat[sl])
                torch.autograd.backward(out, dy[sl])
                del out

    @contextmanager
    def summary(self):
        # Text-only summary is not a training phase. The decoding graph needs
        # stable pointers and can use the entire text tower, including adapters.
        with ExitStack() as stack:
            for group in self.text:
                slot = torch.empty(group.size, device=self.device, dtype=torch.uint8)
                stack.enter_context(group.bind(slot, False))
            for module in (self.embedding, self.head, self.model.qwen.model.language_model.norm):
                for key, p in module.named_parameters(recurse=False):
                    stack.callback(module._parameters.__setitem__, key, p)
                    module._parameters[key] = nn.Parameter(
                        p.detach().to(self.device, dtype=torch.bfloat16), requires_grad=False
                    )
            yield

    @property
    def summary_bytes(self):
        return sum(g.size for g in self.text) + self.embedding.weight.nbytes + self.head.weight.nbytes

    def head_tiles(self, weight, chunk, dtype):
        if chunk != self.head_chunk or weight.dtype != torch.bfloat16:
            raise ValueError("frozen vocabulary tile plan changed")
        self._switch("head")
        # Double buffer; only recycle after the FP32 conversion has consumed BF16.
        current = torch.cuda.current_stream(self.device) if self.head_stream is not None else None
        if current is not None:
            self.head_stream.wait_stream(current)
        pending = None
        try:
            for idx, start in enumerate(range(0, len(weight), chunk)):
                source = weight[start : start + chunk]
                dest = (
                    _root(self.buffer, (idx % 2) * self.head_stride, source.nbytes)
                    .view(source.dtype)
                    .view_as(source)
                )
                if current is None:
                    dest.copy_(source)
                    ready = None
                else:
                    self.head_stream.wait_stream(current)
                    with torch.cuda.stream(self.head_stream):
                        dest.copy_(source, non_blocking=True)
                        ready = self.head_stream.record_event()
                if pending is not None:
                    yield _head_ready(current, *pending, dtype)
                pending = (start, dest, ready)
            if pending is not None:
                yield _head_ready(current, *pending, dtype)
        finally:
            if current is not None:
                current.wait_stream(self.head_stream)


def _head_ready(stream, start, tile, ready, dtype):
    if stream is not None:
        stream.wait_event(ready)
    return start, start + len(tile), tile.to(dtype=dtype)


class _History(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, pixels, workspace):
        ctx.save_for_backward(pixels)
        ctx.workspace = workspace
        ctx.amp = torch.is_autocast_enabled(anchor.device.type)
        ctx.amp_dtype = torch.get_autocast_dtype(anchor.device.type)
        with workspace.bind("history"):
            return torch.cat(
                [workspace._history_chunk(chunk) for chunk in pixels.split(workspace.group_width(len(pixels)))]
            )

    @staticmethod
    def backward(ctx, gradient):
        (pixels,) = ctx.saved_tensors
        with torch.autocast(gradient.device.type, enabled=ctx.amp, dtype=ctx.amp_dtype):
            ctx.workspace.history_backward(pixels, gradient)
        return None, None, None
