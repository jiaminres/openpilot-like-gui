"""Small deterministic source for exercising the actual pair decoder in dry-run only."""
from types import SimpleNamespace

import torch

from guipilot.model_training_mode import ACTION_ONLY
from guipilot.window_actions import WindowEvent, encode_window_actions, iter_action_pairs


class DemoModel:
    training_mode = ACTION_ONLY
    action_protocol = None

    def __init__(self):
        self.plans = (
            [(0, "key_down", "RIGHT"), (250, "key_up", "RIGHT")],
            [(0, "key_down", "SPACE"), (125, "key_up", "SPACE")],
            [(0, "absolute", (658, 403)), (0, "button_down", "left"), (125, "button_up", "left")],
            [(0, "key_down", "A"), (125, "key_up", "A"), (250, "key_down", "B"), (375, "key_up", "B")],
        )
        self.text = {ids: spelling for spelling, ids in iter_action_pairs()}
        self.current = None
        self.turn = 0

    def decode(self, ids, **_kwargs):
        return "".join(self.text[a, b] for a, b in zip(ids[::2], ids[1::2]))

    def __call__(self, **kwargs):
        if self.current is None:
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
