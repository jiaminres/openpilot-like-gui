"""Tensor-free target-position supervision settings and legacy decoding."""
from __future__ import annotations

from collections.abc import Mapping

MOUSE_COORDINATES_ONLY = "mouse_coordinates_only"
EXCLUDE_START_TOKENS = "exclude_start_tokens"
INCLUDE_START_TOKENS = "include_start_tokens"
SUPERVISION_SCOPES = (MOUSE_COORDINATES_ONLY, EXCLUDE_START_TOKENS, INCLUDE_START_TOKENS)


def normalize_supervision_scope(value: str) -> str:
    if not isinstance(value, str) or value not in SUPERVISION_SCOPES:
        raise ValueError(f"supervision_scope must be one of {SUPERVISION_SCOPES}")
    return value


def resolve_supervision_scope(value: str | None = None, *, train_start_tokens: bool = True) -> str:
    if type(train_start_tokens) is not bool:
        raise ValueError("train_start_tokens must be a bool")
    return (normalize_supervision_scope(value) if value is not None else
            INCLUDE_START_TOKENS if train_start_tokens else EXCLUDE_START_TOKENS)


def train_start_tokens_for_scope(value: str) -> bool:
    return normalize_supervision_scope(value) == INCLUDE_START_TOKENS


def saved_supervision_scope(state: Mapping) -> str:
    legacy = state.get("train_start_tokens", True)
    if type(legacy) is not bool:
        raise ValueError("saved train_start_tokens must be a bool")
    scope = resolve_supervision_scope(state.get("supervision_scope"), train_start_tokens=legacy)
    if "supervision_scope" in state and "train_start_tokens" in state and train_start_tokens_for_scope(scope) != legacy:
        raise ValueError("saved supervision_scope disagrees with train_start_tokens")
    return scope
