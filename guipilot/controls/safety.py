from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from guipilot.actions.control import GuiControl


@dataclass(slots=True)
class SafetyLimits:
  # max_mouse_delta 限制单步相对鼠标移动像素。
  max_mouse_delta: int = 80

  # max_scroll 限制单步滚轮格数。
  max_scroll: int = 8

  # min/max_duration_ms 限制动作持续时间。
  min_duration_ms: int = 8
  # 单个 DT token 最长表达 3000ms；超长录制间隔会在编码层拆成多个等待 step。
  max_duration_ms: int = 3000

  def validate(self) -> None:
    for name in ("max_mouse_delta", "max_scroll", "min_duration_ms", "max_duration_ms"):
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if self.max_mouse_delta < 0:
      raise ValueError("max_mouse_delta cannot be negative")
    if self.max_scroll < 0:
      raise ValueError("max_scroll cannot be negative")
    if self.min_duration_ms < 0:
      raise ValueError("min_duration_ms cannot be negative")
    if self.max_duration_ms < self.min_duration_ms:
      raise ValueError("max_duration_ms must be >= min_duration_ms")

class ActionGuard:
  def __init__(self, limits: SafetyLimits):
    # limits 保存动作执行前统一使用的安全边界。
    self.limits = limits
    self.limits.validate()

  def clamp(self, control: GuiControl) -> GuiControl:
    for name in ("abs_x_norm", "abs_y_norm"):
      value = getattr(control, name)
      if value is not None and not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    # 相对指针、滚轮和持续时间统一裁剪到配置边界。
    control.mouse_dx = _clamp(
      control.mouse_dx,
      -self.limits.max_mouse_delta,
      self.limits.max_mouse_delta,
    )
    control.mouse_dy = _clamp(
      control.mouse_dy,
      -self.limits.max_mouse_delta,
      self.limits.max_mouse_delta,
    )
    control.scroll_x = _clamp(
      control.scroll_x,
      -self.limits.max_scroll,
      self.limits.max_scroll,
    )
    control.scroll_y = _clamp(
      control.scroll_y,
      -self.limits.max_scroll,
      self.limits.max_scroll,
    )
    control.duration_ms = _clamp(
      control.duration_ms,
      self.limits.min_duration_ms,
      self.limits.max_duration_ms,
    )

    # 绝对坐标逐轴裁剪到归一化范围。
    control.abs_x_norm = (
      None
      if control.abs_x_norm is None
      else _clamp_float(control.abs_x_norm, 0.0, 1.0)
    )
    control.abs_y_norm = (
      None
      if control.abs_y_norm is None
      else _clamp_float(control.abs_y_norm, 0.0, 1.0)
    )
    return control


def _clamp(value: int, lo: int, hi: int) -> int:
  # 将整数限制在闭区间 [lo, hi]。
  return max(lo, min(hi, value))


def _clamp_float(value: float, lo: float, hi: float) -> float:
  # 将浮点数限制在闭区间 [lo, hi]。
  return max(lo, min(hi, value))
