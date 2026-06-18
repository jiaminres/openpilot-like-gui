from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from guipilot.common.datatypes import GuiControl


@dataclass(slots=True)
class SafetyLimits:
  max_mouse_delta: int = 80
  max_scroll: int = 8
  min_duration_ms: int = 10
  max_duration_ms: int = 250
  click_threshold: float = 1.0
  key_threshold: float = 1.0
  stop_threshold: float = 2.0


class NativeActionGuard:
  def __init__(self, library_path: str | Path | None, limits: SafetyLimits):
    self.limits = limits
    self.lib = None
    if library_path is not None:
      self.lib = ctypes.CDLL(str(library_path))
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
    if self.lib is None:
      control.mouse_dx = _clamp(control.mouse_dx, -self.limits.max_mouse_delta, self.limits.max_mouse_delta)
      control.mouse_dy = _clamp(control.mouse_dy, -self.limits.max_mouse_delta, self.limits.max_mouse_delta)
      control.scroll_x = _clamp(control.scroll_x, -self.limits.max_scroll, self.limits.max_scroll)
      control.scroll_y = _clamp(control.scroll_y, -self.limits.max_scroll, self.limits.max_scroll)
      control.duration_ms = _clamp(control.duration_ms, self.limits.min_duration_ms, self.limits.max_duration_ms)
      control.abs_x_norm = None if control.abs_x_norm is None else _clamp_float(control.abs_x_norm, 0.0, 1.0)
      control.abs_y_norm = None if control.abs_y_norm is None else _clamp_float(control.abs_y_norm, 0.0, 1.0)
      return control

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
    control.mouse_dx, control.mouse_dy, control.scroll_y, control.duration_ms = dx.value, dy.value, scroll.value, duration.value
    control.scroll_x = _clamp(control.scroll_x, -self.limits.max_scroll, self.limits.max_scroll)
    control.abs_x_norm = None if control.abs_x_norm is None else _clamp_float(control.abs_x_norm, 0.0, 1.0)
    control.abs_y_norm = None if control.abs_y_norm is None else _clamp_float(control.abs_y_norm, 0.0, 1.0)
    return control


def _clamp(value: int, lo: int, hi: int) -> int:
  return max(lo, min(hi, value))


def _clamp_float(value: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, value))
