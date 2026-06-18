from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from tinygrad.tensor import Tensor

from guipilot.common.datatypes import GuiIntent, GuiModelOutput, GuiState, KEY_NAMES
from guipilot.modeld.schema import ACTION_FIELDS, ACTION_DIM


class GuiModel:
  def __init__(self, model_path: str | Path):
    with Path(model_path).open("rb") as f:
      model = pickle.load(f)
    self.metadata = model["metadata"]
    self.run_vision = model["run_vision"]
    self.run_policy = model["run_policy"]
    self.last_action = np.zeros((1, ACTION_DIM), dtype=np.float32)

  def run(self, screen: np.ndarray, state: GuiState, intent: GuiIntent) -> GuiModelOutput:
    screen_t = Tensor(screen.astype(np.float32)).realize()
    state_t = Tensor(np.array([state.vector()], dtype=np.float32)).realize()
    intent_t = Tensor(np.array([intent.one_hot()], dtype=np.float32)).realize()
    last_action_t = Tensor(self.last_action).realize()

    features = self.run_vision(screen_t)
    raw = self.run_policy(features, state_t, intent_t, last_action_t).numpy().reshape(-1).astype(np.float32)
    self.last_action[0, :] = raw
    return parse_output(raw.tolist())


def parse_output(raw: list[float]) -> GuiModelOutput:
  fields = ACTION_FIELDS
  key_values = raw[fields["key_scores"]]
  mode_values = raw[fields["mode_scores"]]
  return GuiModelOutput(
    raw=raw,
    mouse_dx=raw[fields["mouse_dx"]],
    mouse_dy=raw[fields["mouse_dy"]],
    scroll_y=raw[fields["scroll_y"]],
    duration_ms=raw[fields["duration_ms"]],
    left_click_score=raw[fields["left_click_score"]],
    right_click_score=raw[fields["right_click_score"]],
    middle_click_score=raw[fields["middle_click_score"]],
    move_confidence=raw[fields["move_confidence"]],
    key_scores={name: float(score) for name, score in zip(KEY_NAMES, key_values, strict=True)},
    mode_scores={name: float(score) for name, score in zip(("NOOP", "POINT", "CLICK", "HOTKEY"), mode_values, strict=True)},
    safety_stop_score=raw[fields["safety_stop_score"]],
    recovery_score=raw[fields["recovery_score"]],
    target_x_norm=raw[fields["target_x_norm"]],
    target_y_norm=raw[fields["target_y_norm"]],
    drag_score=raw[fields["drag_score"]],
    release_score=raw[fields["release_score"]],
    policy_confidence=raw[fields["policy_confidence"]],
  )
