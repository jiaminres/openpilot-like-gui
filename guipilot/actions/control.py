from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class ActionMode(IntEnum):
  # NOOP 表示本步不执行指针或滚轮动作。
  NOOP = 0

  # POINT 表示本步包含绝对指针、相对鼠标或滚轮动作。
  POINT = 1

  # CLICK 和 HOTKEY 保留给执行层的一次性动作描述。
  CLICK = 2
  HOTKEY = 3


@dataclass(slots=True)
class GuiControl:
  # abs_x_norm/abs_y_norm 是归一化绝对坐标；None 表示保持当前轴位置。
  abs_x_norm: float | None = None
  abs_y_norm: float | None = None

  # mouse_dx/mouse_dy 是相对指针位移。
  mouse_dx: int = 0
  mouse_dy: int = 0

  # scroll_x/scroll_y 是水平和垂直滚轮增量。
  scroll_x: int = 0
  scroll_y: int = 0

  # duration_ms 是执行器应用本步动作的持续时间。
  duration_ms: int = 50

  # click 字段描述一次性鼠标点击。
  left_click: bool = False
  right_click: bool = False
  middle_click: bool = False

  # keys 是一次性按键；keys_down 和 mouse_buttons_down 是目标保持状态。
  keys: list[str] = field(default_factory=list)
  keys_down: list[str] = field(default_factory=list)
  mouse_buttons_down: list[str] = field(default_factory=list)

  # release_all 要求执行器释放所有当前保持的键鼠输入。
  release_all: bool = False

  # mode 和 reason 用于执行日志与诊断。
  mode: ActionMode = ActionMode.NOOP
  reason: str = ""

  # safety_stop 要求执行器停止并释放全部输入。
  safety_stop: bool = False

  def summary(self) -> str:
    # clicks 只列出本步启用的一次性点击。
    clicks = [
      name
      for name, enabled in (
        ("left", self.left_click),
        ("right", self.right_click),
        ("middle", self.middle_click),
      )
      if enabled
    ]

    # 返回包含执行协议核心字段的稳定日志文本。
    return (
      f"mode={self.mode.name} abs=({self.abs_x_norm},{self.abs_y_norm}) "
      f"move=({self.mouse_dx},{self.mouse_dy}) scroll=({self.scroll_x},{self.scroll_y}) "
      f"clicks={clicks or '-'} keys={self.keys or '-'} keys_down={self.keys_down or '-'} "
      f"mouse_down={self.mouse_buttons_down or '-'} release_all={self.release_all} "
      f"duration={self.duration_ms}ms stop={self.safety_stop} reason={self.reason}"
    )
