from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from guipilot.common.datatypes import GuiControl


@dataclass(slots=True)
class SafetyLimits:
  # max_mouse_delta 限制单步相对鼠标移动像素。
  max_mouse_delta: int = 80

  # max_scroll 限制单步滚轮格数。
  max_scroll: int = 8

  # min/max_duration_ms 限制动作持续时间。
  min_duration_ms: int = 10
  max_duration_ms: int = 250

  # click/key/stop threshold 是旧版模型分数转动作时的阈值。
  click_threshold: float = 1.0
  key_threshold: float = 1.0
  stop_threshold: float = 2.0


class NativeActionGuard:
  def __init__(self, library_path: str | Path | None, limits: SafetyLimits):
    # limits 保存 Python 路径和 native 路径共享的安全边界。
    self.limits = limits

    # lib 为可选 native clamp 库；None 时使用 Python 实现。
    self.lib = None
    if library_path is not None:
      # native 库提供 clamp_gui_action，用于复用 C/C++ 安全限制。
      self.lib = ctypes.CDLL(str(library_path))

      # clamp_gui_action 会原地修改 dx/dy/scroll/duration 四个 int。
      self.lib.clamp_gui_action.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
      ]

  def clamp(self, control: GuiControl) -> GuiControl:
    # 没有 native 库时，直接在 Python 中裁剪所有可越界字段。
    if self.lib is None:
      control.mouse_dx = _clamp(control.mouse_dx, -self.limits.max_mouse_delta, self.limits.max_mouse_delta)
      control.mouse_dy = _clamp(control.mouse_dy, -self.limits.max_mouse_delta, self.limits.max_mouse_delta)
      control.scroll_x = _clamp(control.scroll_x, -self.limits.max_scroll, self.limits.max_scroll)
      control.scroll_y = _clamp(control.scroll_y, -self.limits.max_scroll, self.limits.max_scroll)
      control.duration_ms = _clamp(control.duration_ms, self.limits.min_duration_ms, self.limits.max_duration_ms)
      control.abs_x_norm = None if control.abs_x_norm is None else _clamp_float(control.abs_x_norm, 0.0, 1.0)
      control.abs_y_norm = None if control.abs_y_norm is None else _clamp_float(control.abs_y_norm, 0.0, 1.0)
      return control

    # ctypes.c_int 包装需要传给 native 函数原地修改的字段。
    dx, dy, scroll, duration = (
      ctypes.c_int(control.mouse_dx),
      ctypes.c_int(control.mouse_dy),
      ctypes.c_int(control.scroll_y),
      ctypes.c_int(control.duration_ms),
    )
    self.lib.clamp_gui_action(
      ctypes.byref(dx),
      ctypes.byref(dy),
      ctypes.byref(scroll),
      ctypes.byref(duration),
      self.limits.max_mouse_delta,
      self.limits.max_scroll,
      self.limits.min_duration_ms,
      self.limits.max_duration_ms,
    )

    # 写回 native 裁剪后的 dx/dy/scroll_y/duration。
    control.mouse_dx, control.mouse_dy, control.scroll_y, control.duration_ms = dx.value, dy.value, scroll.value, duration.value

    # scroll_x 和绝对坐标仍由 Python 路径裁剪。
    control.scroll_x = _clamp(control.scroll_x, -self.limits.max_scroll, self.limits.max_scroll)
    control.abs_x_norm = None if control.abs_x_norm is None else _clamp_float(control.abs_x_norm, 0.0, 1.0)
    control.abs_y_norm = None if control.abs_y_norm is None else _clamp_float(control.abs_y_norm, 0.0, 1.0)
    return control


def _clamp(value: int, lo: int, hi: int) -> int:
  # 将整数限制在闭区间 [lo, hi]。
  return max(lo, min(hi, value))


def _clamp_float(value: float, lo: float, hi: float) -> float:
  # 将浮点数限制在闭区间 [lo, hi]。
  return max(lo, min(hi, value))
