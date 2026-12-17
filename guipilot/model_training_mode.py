"""Shared, tensor-free stage policy for training, saved models and inference."""
from __future__ import annotations

from collections.abc import Mapping

ACTION_ONLY = "action_only"
HISTORY_ONLY = "history_only"
JOINT = "joint"
TRAINING_MODES = (ACTION_ONLY, HISTORY_ONLY, JOINT)
DEFAULT_TRAINING_MODE = ACTION_ONLY
TRAINING_MODE_LABELS = {
    ACTION_ONLY: "阶段一：动作模型（无历史图像）",
    HISTORY_ONLY: "阶段二：仅历史编码器与桥接器",
    JOINT: "阶段三：联合训练",
}
TRAINING_MODE_DESCRIPTIONS = {
    ACTION_ONLY: "训练主干适配器、原生视觉塔和新增词元；历史只输入文本，不接入历史图像。",
    HISTORY_ONLY: "接入历史图像；只训练历史编码器及桥接器，冻结动作模型和原生视觉塔。",
    JOINT: "接入历史图像；联合训练主干适配器、原生视觉塔、新增词元、历史编码器及桥接器。",
}


def normalize_training_mode(value: str) -> str:
    if not isinstance(value, str) or value not in TRAINING_MODES:
        raise ValueError(f"training_mode must be one of {TRAINING_MODES}, got {value!r}")
    return value


def history_images_enabled(mode: str) -> bool:
    return normalize_training_mode(mode) != ACTION_ONLY


def train_history_enabled(mode: str) -> bool:
    return history_images_enabled(mode)


def train_action_model_enabled(mode: str) -> bool:
    return normalize_training_mode(mode) != HISTORY_ONLY


def resolve_saved_training_mode(payload: Mapping) -> str:
    """Legacy saved runs used joint; a raw native base starts action-only.

    Initializer-only bases are not main-training resumes. They may contain
    encoder seeds but must not silently opt a new run into using them.
    """
    training = payload.get("guipilot_training")
    if isinstance(training, Mapping):
        return normalize_training_mode(training.get("training_mode", JOINT))
    return normalize_training_mode(payload.get("training_mode", DEFAULT_TRAINING_MODE))
