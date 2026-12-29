"""Reusable observation history, never a cache of the native screenshot or unexecuted replies."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass

import numpy as np
import torch

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.capture.preprocess import history_rgb, rgb_frame_to_qwen_native_image_features, rgb_to_yuv420_6ch
from guipilot.inference.conversation import (
    current_turn_prefix_ids, history_observation_parts, history_turn_ids, system_message_ids, task_message_parts,
)
from guipilot.inference.prompt import GuiPrompt
from guipilot.inference.qwen_action import QwenActionLogitsProvider
from guipilot.model_training_mode import history_images_enabled


def fork_dynamic_cache(cache):
    """Dynamic K/V appends by cat; only recurrent and conv tensors update in place."""
    from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
    if type(cache) is not DynamicCache or getattr(cache, "offloading", False):
        raise TypeError("online history needs a local DynamicCache")
    branch = copy.copy(cache)
    branch.layers = []
    for layer in cache.layers:
        if type(layer) not in (DynamicLayer, LinearAttentionLayer):
            raise TypeError("unsupported mutable layer in online history")
        target = copy.copy(layer)
        if type(layer) is LinearAttentionLayer:
            for name in ("conv_states", "recurrent_states"):
                tensor = getattr(layer, name, None)
                if tensor is not None:
                    setattr(target, name, tensor.clone())
        branch.layers.append(target)
    return branch


@dataclass(frozen=True)
class Turn:
    ids: tuple
    index: int
    clip: np.ndarray | None
    # Text-only user/tool messages do not own a visual slot. A compact
    # frame-only strip shares one envelope, so only its first slot has a prefix.
    offset: int | None = None
    kind: str = "action"
    text: str = ""


class History:
    """Store immutable training-format IDs once; compact only at whole turns."""
    def __init__(self, config, model):
        self.config = config
        self.schema = config.token_schema
        self.tokenizer = config.tokenizer
        self.visual = history_images_enabled(model.training_mode)
        self.vision = getattr(getattr(getattr(model, "model", model), "config", None), "vision", None)
        self.options = dict(schema=self.schema, action_representation=NATIVE_TEXT_V1)
        contract = getattr(model, "sample_contract", None) or {}
        # Only these archived layouts need additional history delimiters.
        self.history_options = dict(self.options, legacy_gui_wrappers=contract.get("version") in (4, 5))
        if self.visual:
            self.pad_offset = len(history_observation_parts(self.tokenizer, **self.history_options)[0])
        self.fixed, self.task_range = self._task_prefix(config)
        if len(self.fixed) > config.max_history_prefix_tokens:
            raise ValueError("系统提示与任务超出历史前缀上限")
        self.turns = deque()
        self.length = len(self.fixed)
        self.previous = None
        self.previous_intention_ids = ()
        self.cache = None
        self.cached_turns = 0
        self.reused = 0

    def _task_prefix(self, config):
        system = system_message_ids(self.tokenizer, config.system_prompt, schema=self.schema)
        left, task, right = task_message_parts(self.tokenizer, config.task_text, **self.history_options)
        start = len(system) + len(left)
        return system + left + task + right, (start, start + len(task))

    def retask(self, config):
        fixed, task_range = self._task_prefix(config)
        if len(fixed) > config.max_history_prefix_tokens:
            raise ValueError("替换任务超出历史前缀上限")
        self.config = config
        self.task_range = task_range
        self.length += len(fixed) - len(self.fixed)
        self.fixed = fixed
        self.cache, self.cached_turns = None, 0

    def _history_clip(self, frame):
        if self.vision is not None:
            frame = history_rgb(frame, height=2*self.vision.image_height, width=2*self.vision.image_width)
        return rgb_to_yuv420_6ch(frame)

    def observe(self, frame, step, cut):
        if self.previous is not None:
            if not cut.executed_ids:
                raise ValueError("缺少上次观察后的执行区间")
            index, clip = self.previous
            ids = history_turn_ids(self.tokenizer, assistant_token_ids=self.previous_intention_ids + cut.executed_ids,
                                   include_visual_memory=self.visual, **self.history_options)
            self.turns.append(Turn(ids, index, clip))
            self.length += len(ids)
            cap = self.config.max_history_prefix_tokens
            if self.length > cap:
                self.cache, self.cached_turns = None, 0
                keep = min(cap, len(self.fixed) + int(.3 * cap))
                while self.turns and self.length > keep:
                    self.length -= len(self.turns.popleft().ids)
        self.previous_intention_ids = ()
        self.previous = (step, self._history_clip(frame) if self.visual else None)

    def _materialize(self, count, *, turns=None):
        if turns is None:
            turns = (self.turns[-1],) if count and count == len(self.turns)-1 else tuple(self.turns)[count:]
        ids = list(self.fixed) if not count and self.cache is None else []
        indices, positions, frames = [], [], []
        for turn in turns:
            if self.visual and turn.clip is not None:
                positions.append(len(ids) + (self.pad_offset if turn.offset is None else turn.offset))
                indices.append(turn.index)
                frames.append(turn.clip)
            ids.extend(turn.ids)
        # One closed turn is the live path. No need to copy its C6 frame
        # just to introduce the batch and memory dimensions.
        if len(frames) == 1:
            clips = torch.from_numpy(frames[0])[None, None]
        else:
            clips = torch.from_numpy(np.stack(frames)).unsqueeze(0) if frames else None
        return tuple(ids), tuple(indices), tuple(positions), clips

    def _prefill_chunks(self):
        """After a system edit or compaction avoid a multi-GiB np.stack().

        The hot path is one extra observation. During cold reconstruction
        batch at most 32 low-resolution clips / ~2K history tokens at a time.
        """
        start = self.cached_turns
        if len(self.turns)-start <= 1:
            yield self._materialize(start)
            return
        pending = tuple(self.turns)[start:]
        batch, count, slots = [], 0, 0
        for turn in pending:
            if batch and (slots >= 32 or count + len(turn.ids) > 2048):
                yield self._materialize(start, turns=batch)
                start += len(batch)
                batch, count, slots = [], 0, 0
            batch.append(turn)
            count += len(turn.ids)
            slots += int(turn.clip is not None)
        if batch:
            yield self._materialize(start, turns=batch)

    def provider(self, model, frame, cut, *, local_qwen=None):
        """An image-private cache fork or a full-pass reference provider."""
        native = rgb_frame_to_qwen_native_image_features(frame, image_token_id=self.schema.image_pad_id)
        suffix = current_turn_prefix_ids(self.tokenizer, image_token_count=native.image_token_count,
                                         **self.options) + cut.prefix_ids
        images = dict(pixel_values=torch.from_numpy(native.pixel_values),
                      image_grid_thw=torch.from_numpy(native.image_grid_thw).view(1, 3))
        if local_qwen is not None and self.config.use_incremental_cache:
            return self._branch(model, local_qwen, suffix, images)
        ids, indices, positions, clips = self._materialize(0)
        prompt = GuiPrompt(token_ids=ids + suffix, frame_indices=indices, visual_memory_pad_positions=positions,
                           task_range=self.task_range, action_history_range=(len(self.fixed), len(ids)),
                           action_representation=NATIVE_TEXT_V1)
        types = (torch.tensor([prompt.token_ids]) == self.schema.image_pad_id).int()
        return QwenActionLogitsProvider.from_prompt(
            model, prompt, history_clips=clips, model_kwargs=images, mm_token_type_ids=types,
            device=self.config.device, use_incremental_cache=self.config.use_incremental_cache)

    @torch.inference_mode()
    def _branch(self, model, local_qwen, suffix, images):
        from guipilot.models.qwen_gui_vla import qwen_local_sequence_position_ids

        device = self.config.device
        self.reused = self.cache.get_seq_length() if self.cache is not None else 0
        prefix_length = self.reused
        for ids, indices, positions, clips in self._prefill_chunks():
            if not ids:
                continue
            check = getattr(self, "check", None)
            if check:
                check()
            prefix_length += len(ids)
            inputs = torch.tensor([ids], device=device)
            kwargs = {}
            if clips is not None:
                mask = torch.zeros_like(inputs, dtype=torch.bool)
                mask[0, list(positions)] = True
                kwargs.update(history_clips=clips, frame_indices=torch.tensor([indices], device=device),
                              history_memory_mask=mask)
            try:
                outputs = model(input_ids=inputs, logits_to_keep=1, use_cache=True, past_key_values=self.cache,
                                attention_mask=torch.ones((1, prefix_length), device=device, dtype=torch.long),
                                **kwargs)
            except BaseException:
                # DynamicCache mutates layer by layer. Never reuse a partially
                # advanced cache when the user retries after a failed forward.
                self.cache, self.cached_turns = None, 0
                raise
            self.cache = outputs.past_key_values
            if self.cache is None or self.cache.get_seq_length() != prefix_length:
                self.cache, self.cached_turns = None, 0
                raise RuntimeError("模型返回了错误的历史缓存长度")
            del outputs, kwargs, clips
        if prefix_length != self.length:
            self.cache, self.cached_turns = None, 0
            raise RuntimeError("历史分块长度不一致")
        self.cached_turns = len(self.turns)
        cache = fork_dynamic_cache(self.cache)
        inputs = torch.tensor([suffix], device=device)
        types = (inputs == self.schema.image_pad_id).int()
        grid = images["image_grid_thw"].to(device)
        position = qwen_local_sequence_position_ids(
            local_qwen, input_ids=inputs, image_grid_thw=grid, video_grid_thw=None,
            attention_mask=torch.ones_like(inputs), mm_token_type_ids=types, position_offset=self.length)
        seen = self.length + len(suffix)
        cache.guipilot_mrope_deltas = (position.amax() + 1 - seen).reshape(1, 1)
        outputs = model(input_ids=inputs, position_ids=position, logits_to_keep=1, use_cache=True,
                        past_key_values=cache, mm_token_type_ids=types,
                        pixel_values=images["pixel_values"].to(device), image_grid_thw=grid,
                        attention_mask=torch.ones((1, seen), device=device, dtype=torch.long))
        return BranchLogits(model, outputs, seen)


class BranchLogits:
    """A strictly sequential decoder; the history object never sees this cache again."""
    def __init__(self, model, outputs, seen):
        self.model, self.cache, self.seen = model, outputs.past_key_values, seen
        self.first = outputs.logits[0, -1, :]
        self.prefix = None

    @torch.inference_mode()
    def __call__(self, request):
        ids = request.prefix_token_ids
        if self.prefix is None and not ids:
            self.prefix = ()
            return self.first
        if self.prefix is None or not ids or ids[:-1] != self.prefix:
            raise ValueError("解码序列与缓存不连续")
        device = self.first.device
        pos = (self.cache.guipilot_mrope_deltas + self.seen).view(1, 1, 1).expand(3, 1, 1)
        outputs = self.model(input_ids=torch.tensor([[ids[-1]]], device=device),
                             attention_mask=torch.ones((1, self.seen+1), device=device, dtype=torch.long),
                             position_ids=pos, logits_to_keep=1, use_cache=True, past_key_values=self.cache)
        self.cache = outputs.past_key_values
        self.prefix, self.seen = ids, self.seen+1
        return outputs.logits[0, -1, :]
