from __future__ import annotations

from dataclasses import dataclass

from guipilot.common.datatypes import KEY_NAMES


# SCREEN_SHAPE 是旧 demo 模型输入屏幕张量形状 [B, C, H, W]。
SCREEN_SHAPE = (1, 1, 16, 16)

# 以下维度定义旧 tinygrad demo 模型的各输入/输出向量宽度。
VISION_FEATURE_DIM = 16
STATE_DIM = 8
INTENT_DIM = 8
LAST_ACTION_DIM = 32
ACTION_DIM = 32

# ACTION_FIELDS 定义 action 向量中每个语义字段的位置。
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
  # screen_shape 是模型期望的屏幕输入形状。
  screen_shape: tuple[int, int, int, int] = SCREEN_SHAPE

  # feature/state/intent/last_action/action 维度记录旧模型输入输出协议。
  vision_feature_dim: int = VISION_FEATURE_DIM
  state_dim: int = STATE_DIM
  intent_dim: int = INTENT_DIM
  last_action_dim: int = LAST_ACTION_DIM
  action_dim: int = ACTION_DIM

  # key_names 是 action 向量 key_scores 切片对应的键名顺序。
  key_names: tuple[str, ...] = KEY_NAMES

  # action_fields 在 __post_init__ 中绑定到模块级 ACTION_FIELDS。
  action_fields: dict = None

  def __post_init__(self):
    # frozen dataclass 需要 object.__setattr__ 才能补默认 dict。
    object.__setattr__(self, "action_fields", ACTION_FIELDS)
