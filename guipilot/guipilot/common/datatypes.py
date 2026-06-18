from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class IntentId(IntEnum):
  NOOP = 0
  CLICK_TARGET = 1
  NAVIGATE = 2
  TYPE = 3
  SCROLL = 4
  DRAG = 5
  RECOVER = 6
  STOP = 7


class ActionMode(IntEnum):
  NOOP = 0
  POINT = 1
  CLICK = 2
  HOTKEY = 3


KEY_NAMES = (
  "ctrl",
  "alt",
  "shift",
  "enter",
  "esc",
  "tab",
  "space",
  "backspace",
  "up",
  "down",
  "left",
  "right",
)


@dataclass(slots=True)
class GuiIntent:
  intent_id: IntentId
  target_x: float = 0.5
  target_y: float = 0.5
  text_token: int = 0

  def one_hot(self) -> list[float]:
    values = [0.0] * len(IntentId)
    values[int(self.intent_id)] = 1.0
    return values


@dataclass(slots=True)
class GuiState:
  cursor_x: float = 0.5
  cursor_y: float = 0.5
  focused: float = 1.0
  stuck_seconds: float = 0.0
  last_left_click: float = 0.0
  last_right_click: float = 0.0
  last_keypress: float = 0.0
  step_index: float = 0.0

  def vector(self) -> list[float]:
    return [
      self.cursor_x,
      self.cursor_y,
      self.focused,
      self.stuck_seconds,
      self.last_left_click,
      self.last_right_click,
      self.last_keypress,
      self.step_index,
    ]


@dataclass(slots=True)
class GuiModelOutput:
  raw: list[float]
  mouse_dx: float
  mouse_dy: float
  scroll_y: float
  duration_ms: float
  left_click_score: float
  right_click_score: float
  middle_click_score: float
  move_confidence: float
  key_scores: dict[str, float]
  mode_scores: dict[str, float]
  safety_stop_score: float
  recovery_score: float
  target_x_norm: float
  target_y_norm: float
  drag_score: float
  release_score: float
  policy_confidence: float


@dataclass(slots=True)
class GuiControl:
  abs_x_norm: float | None = None
  abs_y_norm: float | None = None
  mouse_dx: int = 0
  mouse_dy: int = 0
  scroll_x: int = 0
  scroll_y: int = 0
  duration_ms: int = 50
  left_click: bool = False
  right_click: bool = False
  middle_click: bool = False
  keys: list[str] = field(default_factory=list)
  keys_down: list[str] = field(default_factory=list)
  mouse_buttons_down: list[str] = field(default_factory=list)
  release_all: bool = False
  mode: ActionMode = ActionMode.NOOP
  safety_stop: bool = False
  reason: str = ""

  def summary(self) -> str:
    clicks = [name for name, enabled in (
      ("left", self.left_click),
      ("right", self.right_click),
      ("middle", self.middle_click),
    ) if enabled]
    return (
      f"mode={self.mode.name} abs=({self.abs_x_norm},{self.abs_y_norm}) move=({self.mouse_dx},{self.mouse_dy}) "
      f"scroll=({self.scroll_x},{self.scroll_y}) clicks={clicks or '-'} keys={self.keys or '-'} "
      f"keys_down={self.keys_down or '-'} mouse_down={self.mouse_buttons_down or '-'} release_all={self.release_all} "
      f"duration={self.duration_ms}ms stop={self.safety_stop} reason={self.reason}"
    )
