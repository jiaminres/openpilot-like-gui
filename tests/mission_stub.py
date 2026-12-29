"""Offline fixtures: deterministic tokenizer and action logits, never a launch option."""
from types import SimpleNamespace

import torch

from guipilot.model_training_mode import ACTION_ONLY
from guipilot.window_actions import WindowEvent, encode_window_actions, iter_action_pairs


class StubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1000 + byte for byte in str(text).encode("utf-8")]


class ScriptedRuntimeModel:
    """Stand-in for legacy, non-window missions, only in tests."""

    def __init__(self, *, adaptive_plan_steps=1):
        self.adaptive_plan_steps = adaptive_plan_steps
        self.completed_steps = self.call_count = 0
        self.last_history_shape = self.last_frame_indices = self.last_pixel_values_shape = None

    def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips=None,
                 frame_indices=None, pixel_values=None, **kwargs):
        from guipilot.models.gui_tokens import (
            FINAL_VOCAB_SIZE, GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END, QWEN_IM_END_TOKEN_ID, gui_token_id,
        )

        assert logits_to_keep == 1 and attention_mask.shape == input_ids.shape
        self.last_history_shape = None if history_clips is None else list(history_clips.shape)
        self.last_frame_indices = None if frame_indices is None else frame_indices.tolist()
        self.last_pixel_values_shape = None if pixel_values is None else list(pixel_values.shape)
        last = int(input_ids[0, -1])
        token = GUI_ACTION_STEP_BEGIN
        if last == GUI_ACTION_STEP_BEGIN:
            token = gui_token_id(4373)
        elif last == gui_token_id(4373):
            token = GUI_ACTION_STEP_END
            self.completed_steps += 1
        elif last == GUI_ACTION_STEP_END and self.completed_steps >= self.adaptive_plan_steps:
            token = QWEN_IM_END_TOKEN_ID
            self.completed_steps = 0
        logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000., device=input_ids.device)
        logits[0, 0, token] = 10.
        self.call_count += 1
        return SimpleNamespace(logits=logits)


class StubWindowModel:
    training_mode = ACTION_ONLY
    action_protocol = None

    def __init__(self):
        self.plans = (
            [(0, "key_down", "RIGHT"), (250, "key_up", "RIGHT")],
            [(0, "key_down", "SPACE"), (125, "key_up", "SPACE")],
            [(0, "absolute", (658, 403)), (0, "button_down", "left"), (125, "button_up", "left")],
            [(0, "key_down", "A"), (125, "key_up", "A"), (250, "key_down", "B"), (375, "key_up", "B")],
        )
        from guipilot.window_actions import _TEXT
        self.text = _TEXT
        self.current = None
        self.turn = 0

    def decode(self, ids, **_kwargs):
        return "".join(self.text[i] for i in ids)

    def __call__(self, **kwargs):
        # A fresh observation can terminate the last generation before EOS.
        if self.current is None or kwargs['input_ids'].shape[-1] > 1 and kwargs.get('past_key_values') is None:
            plan = self.plans[self.turn % len(self.plans)]
            self.current = iter(encode_window_actions(
                [WindowEvent(*item) for item in plan], window_ms=500, exact_offsets=True).token_ids)
            self.turn += 1
        token = next(self.current)
        from guipilot.window_actions import WINDOW_END_ID
        if token == WINDOW_END_ID:
            self.current = None
        logits = torch.zeros(1, 1, 248320)
        logits[0, 0, token] = 1.
        return SimpleNamespace(logits=logits, past_key_values=object())
