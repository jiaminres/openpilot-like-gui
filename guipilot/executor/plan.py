from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
import threading
import time
from typing import Any

from guipilot.actions.control import GuiControl
from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK, WINDOWS_MOUSE_BUTTONS


class ActionPlanCancelled(RuntimeError):
  pass


@dataclass(frozen=True, slots=True)
class ExecutionViewport:
  """Capture viewport expressed in physical virtual-desktop pixels."""

  left: float
  top: float
  width: float
  height: float
  dpi_scale: float = 1.0
  coordinates_are_logical: bool = False

  def validate(self) -> None:
    for name in ("left", "top", "width", "height", "dpi_scale"):
      if not isfinite(float(getattr(self, name))):
        raise ValueError(f"viewport {name} must be finite")
    if self.width <= 0 or self.height <= 0:
      raise ValueError("viewport width and height must be positive")
    if self.dpi_scale <= 0:
      raise ValueError("viewport dpi_scale must be positive")

  @property
  def physical_bbox(self) -> tuple[float, float, float, float]:
    self.validate()
    scale = self.dpi_scale if self.coordinates_are_logical else 1.0
    left = self.left * scale
    top = self.top * scale
    return left, top, self.width * scale, self.height * scale

  def to_virtual_norm(
    self,
    x_norm: float,
    y_norm: float,
    *,
    virtual_desktop: tuple[int, int, int, int],
  ) -> tuple[float, float]:
    left, top, width, height = self.physical_bbox
    virtual_left, virtual_top, virtual_width, virtual_height = virtual_desktop
    if virtual_width <= 0 or virtual_height <= 0:
      raise ValueError("virtual desktop width and height must be positive")
    # 录制按像素位置 / 宽高归一化。先沿同一尺度还原，再限制到视口最后一像素；
    # 不能先把宽高减一再缩放，否则越靠右下越容易提前落到前一个像素。
    x_screen = left + min(round(_clamp_norm(x_norm) * width), max(width - 1.0, 0.0))
    y_screen = top + min(round(_clamp_norm(y_norm) * height), max(height - 1.0, 0.0))
    x_virtual = (x_screen - virtual_left) / max(float(virtual_width - 1), 1.0)
    y_virtual = (y_screen - virtual_top) / max(float(virtual_height - 1), 1.0)
    if not (0.0 <= x_virtual <= 1.0 and 0.0 <= y_virtual <= 1.0):
      raise ValueError("capture viewport falls outside the virtual desktop")
    return x_virtual, y_virtual


@dataclass(frozen=True, slots=True)
class ActionPlanExecutionResult:
  events: tuple[str, ...]
  inference_elapsed_ms: float
  waited_ms: float
  completed_controls: int


class ControlPlanScheduler:
  """Apply each target state, then hold it for its DT before advancing."""

  def __init__(
    self,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
  ) -> None:
    self._monotonic = monotonic
    self._sleep = sleep

  def execute_plan(
    self,
    executor: Any,
    controls: Iterable[GuiControl],
    *,
    observation_started_at: float,
    cancel_event: threading.Event | None = None,
  ) -> ActionPlanExecutionResult:
    plan = tuple(controls)
    executor.validate_plan(plan)

    started_waiting_at = self._monotonic()
    inference_elapsed_ms = max(0.0, (started_waiting_at - float(observation_started_at)) * 1000.0)
    waited_seconds = 0.0
    completed = 0
    try:
      for control in plan:
        if cancel_event is not None and cancel_event.is_set():
          raise ActionPlanCancelled("GUI action plan was cancelled")
        executor.execute(control)
        # DT belongs to the state just installed, never to the previous state.
        # Model latency is diagnostic only: it must not consume this hold.
        deadline = self._monotonic() + int(control.duration_ms) / 1000.0
        waited_seconds += self._wait_until(deadline, cancel_event, executor)
        if cancel_event is not None and cancel_event.is_set():
          raise ActionPlanCancelled("GUI action plan was cancelled")
        completed += 1
      return ActionPlanExecutionResult(
        events=tuple(executor.drain()),
        inference_elapsed_ms=inference_elapsed_ms,
        waited_ms=waited_seconds * 1000.0,
        completed_controls=completed,
      )
    except BaseException:
      executor.release_all_best_effort()
      raise

  def now(self) -> float:
    return self._monotonic()

  def _wait_until(
    self,
    deadline: float,
    cancel_event: threading.Event | None,
    executor: Any,
  ) -> float:
    started_at = self._monotonic()
    while True:
      if getattr(executor, "window_guard_active", False):
        executor.assert_safe_target()
      remaining = deadline - self._monotonic()
      if remaining <= 0:
        return max(0.0, self._monotonic() - started_at)
      wait_slice = min(remaining, 0.05) if getattr(executor, "window_guard_active", False) else remaining
      if cancel_event is not None:
        if cancel_event.wait(wait_slice):
          return max(0.0, self._monotonic() - started_at)
      else:
        self._sleep(wait_slice)


def validate_control(control: GuiControl) -> None:
  for name in ("scroll_x", "scroll_y", "duration_ms"):
    value = getattr(control, name)
    if isinstance(value, bool) or not isinstance(value, int):
      raise ValueError(f"{name} must be an integer")
  if control.duration_ms < 0:
    raise ValueError("duration_ms cannot be negative")
  for name in ("abs_x_norm", "abs_y_norm"):
    value = getattr(control, name)
    if value is not None and not isfinite(float(value)):
      raise ValueError(f"{name} must be finite")
  for key in (*control.keys, *control.keys_down):
    if key not in GUI_KEY_WINDOWS_VK:
      raise ValueError(f"No Windows VK mapping for GUI key: {key}")
  for button in control.mouse_buttons_down:
    if button not in WINDOWS_MOUSE_BUTTONS:
      raise ValueError(f"Unsupported mouse button: {button}")


def validate_control_plan(controls: Iterable[GuiControl]) -> tuple[GuiControl, ...]:
  plan = tuple(controls)
  for control in plan:
    validate_control(control)
  return plan


def _clamp_norm(value: float) -> float:
  resolved = float(value)
  if not isfinite(resolved):
    raise ValueError("normalized coordinate must be finite")
  return max(0.0, min(1.0, resolved))
