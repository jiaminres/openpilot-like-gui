"""Persisted action representation, independent of tokenizer and model imports."""

from __future__ import annotations

from collections.abc import Mapping


NATIVE_TEXT_V1 = "native_text_v1"
GUI_TOKENS_V1 = "gui_tokens_v1"
ACTION_REPRESENTATIONS = (NATIVE_TEXT_V1, GUI_TOKENS_V1)
NATIVE_HISTORY_PAD_ID = 248055  # Qwen <|vision_pad|>; an explicit mask owns each history slot.


def normalize_action_representation(value: str) -> str:
    if not isinstance(value, str) or value not in ACTION_REPRESENTATIONS:
        raise ValueError(f"action_representation must be one of {ACTION_REPRESENTATIONS}")
    return value


def saved_action_representation(training: Mapping) -> str:
    """Older GUI checkpoints without this declaration used added-token rows."""
    if not isinstance(training, Mapping):
        raise ValueError("saved model training metadata must be an object")
    return normalize_action_representation(training.get("action_representation", GUI_TOKENS_V1))
