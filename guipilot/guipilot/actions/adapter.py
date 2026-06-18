from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from guipilot.actions.parser import GuiActionParse, GuiActionStep, parse_gui_action_tokens
from guipilot.common.datatypes import ActionMode, GuiControl
from guipilot.controls.safety import NativeActionGuard, SafetyLimits


GUI_KEY_NAMES: tuple[str, ...] = tuple(f"gui_key_{index:03d}" for index in range(128))


@dataclass(frozen=True, slots=True)
class GuiActionControlPlan:
  parse: GuiActionParse
  controls: tuple[GuiControl, ...]

  @property
  def committed_controls(self) -> tuple[GuiControl, ...]:
    return tuple(control for control in self.controls if not control.safety_stop)


class GuiActionTokenController:
  def __init__(self, *, native_library: str | None = None, limits: SafetyLimits | None = None):
    self.limits = limits or SafetyLimits()
    self.guard = NativeActionGuard(native_library, self.limits)

  def plan_tokens(
    self,
    token_ids: Iterable[int],
    *,
    strict: bool = True,
    require_commit: bool = True,
  ) -> GuiActionControlPlan:
    parsed = parse_gui_action_tokens(token_ids, strict=strict, require_commit=require_commit)
    controls = tuple(self.plan_step(step) for step in parsed.steps)
    return GuiActionControlPlan(parse=parsed, controls=controls)

  def plan_step(self, step: GuiActionStep) -> GuiControl:
    control = control_from_action_step(step)
    if control.safety_stop:
      return control
    return self.guard.clamp(control)


def control_from_action_step(step: GuiActionStep) -> GuiControl:
  duration_ms = step.dt_ms if step.dt_ms is not None else 50
  if step.cancel:
    return GuiControl(duration_ms=duration_ms, safety_stop=True, reason="action_cancel")
  if step.pause:
    return GuiControl(duration_ms=duration_ms, safety_stop=True, reason="action_pause")
  if step.release_all:
    return GuiControl(duration_ms=duration_ms, release_all=True, reason="action_release_all")

  control = GuiControl(
    abs_x_norm=step.abs_x_norm,
    abs_y_norm=step.abs_y_norm,
    mouse_dx=step.dx_units or 0,
    mouse_dy=step.dy_units or 0,
    scroll_x=step.wheel_x,
    scroll_y=step.wheel_y,
    duration_ms=duration_ms,
    keys_down=[_key_name(key_id) for key_id in step.key_down_ids],
    mouse_buttons_down=list(step.mouse_buttons_down),
    mode=_control_mode(step),
    reason=_control_reason(step),
  )
  if step.noop or step.resume:
    control.mouse_dx = 0
    control.mouse_dy = 0
    control.scroll_x = 0
    control.scroll_y = 0
  return control


def _control_mode(step: GuiActionStep) -> ActionMode:
  if step.noop or step.mode == "idle":
    return ActionMode.NOOP
  if step.mode in ("absolute_pointer", "relative_mouse", "wheel"):
    return ActionMode.POINT
  return ActionMode.NOOP


def _control_reason(step: GuiActionStep) -> str:
  if step.noop:
    return "action_noop"
  if step.resume:
    return "action_resume"
  return "action_token"


def _key_name(key_id: int) -> str:
  if key_id < 0 or key_id >= len(GUI_KEY_NAMES):
    raise ValueError(f"GUI key id out of range: {key_id}")
  return GUI_KEY_NAMES[key_id]
