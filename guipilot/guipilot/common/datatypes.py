from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class IntentId(IntEnum):
  # NOOP 表示本步不需要主动操作。
  NOOP = 0
  # CLICK_TARGET 表示点击目标位置。
  CLICK_TARGET = 1
  # NAVIGATE 表示导航/移动类意图。
  NAVIGATE = 2
  # TYPE 表示文本输入意图。
  TYPE = 3
  # SCROLL 表示滚动意图。
  SCROLL = 4
  # DRAG 表示拖拽意图。
  DRAG = 5
  # RECOVER 表示异常恢复意图。
  RECOVER = 6
  # STOP 表示安全停止。
  STOP = 7


class ActionMode(IntEnum):
  # NOOP 表示不执行动作。
  NOOP = 0
  # POINT 表示移动指针。
  POINT = 1
  # CLICK 表示点击。
  CLICK = 2
  # HOTKEY 表示组合键/热键。
  HOTKEY = 3


# KEY_NAMES 是旧版控制头使用的标准键名顺序。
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
  # intent_id 是离散 GUI 意图类别。
  intent_id: IntentId

  # target_x/target_y 是归一化目标坐标，范围通常为 [0, 1]。
  target_x: float = 0.5
  target_y: float = 0.5

  # text_token 是文本输入场景中的简单 token 占位。
  text_token: int = 0

  def one_hot(self) -> list[float]:
    # one_hot 将枚举意图转为固定长度浮点向量。
    values = [0.0] * len(IntentId)
    values[int(self.intent_id)] = 1.0
    return values


@dataclass(slots=True)
class GuiState:
  # cursor_x/cursor_y 是归一化鼠标位置。
  cursor_x: float = 0.5
  cursor_y: float = 0.5

  # focused 表示目标窗口是否处于焦点状态。
  focused: float = 1.0

  # stuck_seconds 表示当前任务疑似卡住的持续时间。
  stuck_seconds: float = 0.0

  # last_* 记录最近点击/按键距今的时间特征。
  last_left_click: float = 0.0
  last_right_click: float = 0.0
  last_keypress: float = 0.0

  # step_index 是当前控制循环步数。
  step_index: float = 0.0

  def vector(self) -> list[float]:
    # vector 输出旧版小模型使用的固定顺序状态向量。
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
  # raw 保留模型原始输出向量，便于调试或回放。
  raw: list[float]

  # mouse_dx/mouse_dy 是相对鼠标移动预测。
  mouse_dx: float
  mouse_dy: float

  # scroll_y 是垂直滚轮预测。
  scroll_y: float

  # duration_ms 是动作执行持续时间。
  duration_ms: float

  # click_score 是不同鼠标点击动作的置信度。
  left_click_score: float
  right_click_score: float
  middle_click_score: float

  # move_confidence 表示移动动作可信度。
  move_confidence: float

  # key_scores/mode_scores 是键盘与动作模式的分类分数。
  key_scores: dict[str, float]
  mode_scores: dict[str, float]

  # safety_stop_score/recovery_score 用于安全停止和恢复策略。
  safety_stop_score: float
  recovery_score: float

  # target_x_norm/target_y_norm 是绝对目标点预测。
  target_x_norm: float
  target_y_norm: float

  # drag/release/policy_confidence 是旧版策略头的附加控制分数。
  drag_score: float
  release_score: float
  policy_confidence: float


@dataclass(slots=True)
class GuiControl:
  # abs_x_norm/abs_y_norm 是绝对移动目标，None 表示该轴保持当前位置。
  abs_x_norm: float | None = None
  abs_y_norm: float | None = None

  # mouse_dx/mouse_dy 是相对移动像素增量。
  mouse_dx: int = 0
  mouse_dy: int = 0

  # scroll_x/scroll_y 是水平/垂直滚轮增量。
  scroll_x: int = 0
  scroll_y: int = 0

  # duration_ms 表示执行器可选的动作持续时间。
  duration_ms: int = 50

  # left/right/middle_click 是离散点击动作。
  left_click: bool = False
  right_click: bool = False
  middle_click: bool = False

  # keys 是一次性按键点击；keys_down 是需要保持按下的键集合。
  keys: list[str] = field(default_factory=list)
  keys_down: list[str] = field(default_factory=list)

  # mouse_buttons_down 是需要保持按下的鼠标按钮集合。
  mouse_buttons_down: list[str] = field(default_factory=list)

  # release_all 表示释放所有保持态键鼠。
  release_all: bool = False

  # mode 是旧版控制模式标记。
  mode: ActionMode = ActionMode.NOOP

  # safety_stop 表示安全保护触发，执行器应停止并释放输入。
  safety_stop: bool = False

  # reason 记录生成该控制动作的原因或安全说明。
  reason: str = ""

  def summary(self) -> str:
    # clicks 收集本次启用的一次性点击动作。
    clicks = [name for name, enabled in (
      ("left", self.left_click),
      ("right", self.right_click),
      ("middle", self.middle_click),
    ) if enabled]

    # summary 用于日志输出，保留核心控制字段。
    return (
      f"mode={self.mode.name} abs=({self.abs_x_norm},{self.abs_y_norm}) move=({self.mouse_dx},{self.mouse_dy}) "
      f"scroll=({self.scroll_x},{self.scroll_y}) clicks={clicks or '-'} keys={self.keys or '-'} "
      f"keys_down={self.keys_down or '-'} mouse_down={self.mouse_buttons_down or '-'} release_all={self.release_all} "
      f"duration={self.duration_ms}ms stop={self.safety_stop} reason={self.reason}"
    )
