from __future__ import annotations

from dataclasses import dataclass

from guipilot.common.datatypes import KEY_NAMES


SCREEN_SHAPE = (1, 1, 16, 16)
VISION_FEATURE_DIM = 16
STATE_DIM = 8
INTENT_DIM = 8
LAST_ACTION_DIM = 32
ACTION_DIM = 32

ACTION_FIELDS = {
  "mouse_dx": 0,
  "mouse_dy": 1,
  "scroll_y": 2,
  "duration_ms": 3,
  "left_click_score": 4,
  "right_click_score": 5,
  "middle_click_score": 6,
  "move_confidence": 7,
  "key_scores": slice(8, 20),
  "mode_scores": slice(20, 24),
  "safety_stop_score": 24,
  "recovery_score": 25,
  "target_x_norm": 26,
  "target_y_norm": 27,
  "drag_score": 28,
  "release_score": 29,
  "policy_confidence": 30,
  "reserved": 31,
}


@dataclass(frozen=True, slots=True)
class GuiModelMetadata:
  screen_shape: tuple[int, int, int, int] = SCREEN_SHAPE
  vision_feature_dim: int = VISION_FEATURE_DIM
  state_dim: int = STATE_DIM
  intent_dim: int = INTENT_DIM
  last_action_dim: int = LAST_ACTION_DIM
  action_dim: int = ACTION_DIM
  key_names: tuple[str, ...] = KEY_NAMES
  action_fields: dict = None

  def __post_init__(self):
    object.__setattr__(self, "action_fields", ACTION_FIELDS)
