from __future__ import annotations

from guipilot.common.datatypes import ActionMode, GuiControl, GuiModelOutput
from guipilot.controls.safety import NativeActionGuard, SafetyLimits


class GuiController:
  def __init__(self, native_library: str | None = None, limits: SafetyLimits | None = None):
    self.limits = limits or SafetyLimits()
    self.guard = NativeActionGuard(native_library, self.limits)

  def plan(self, model_output: GuiModelOutput) -> GuiControl:
    if model_output.safety_stop_score >= self.limits.stop_threshold:
      return GuiControl(safety_stop=True, reason="model_stop")

    mode_name = max(model_output.mode_scores, key=model_output.mode_scores.get)
    control = GuiControl(
      mouse_dx=int(round(model_output.mouse_dx)),
      mouse_dy=int(round(model_output.mouse_dy)),
      scroll_y=int(round(model_output.scroll_y)),
      duration_ms=int(round(model_output.duration_ms)),
      left_click=model_output.left_click_score >= self.limits.click_threshold,
      right_click=model_output.right_click_score >= self.limits.click_threshold,
      middle_click=model_output.middle_click_score >= self.limits.click_threshold,
      keys=[k for k, score in model_output.key_scores.items() if score >= self.limits.key_threshold],
      mode=ActionMode[mode_name],
      reason="policy",
    )

    if model_output.move_confidence < 0.2:
      control.mouse_dx = 0
      control.mouse_dy = 0
      control.reason = "low_move_confidence"

    return self.guard.clamp(control)
