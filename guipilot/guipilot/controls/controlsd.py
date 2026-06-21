from __future__ import annotations

from guipilot.common.datatypes import ActionMode, GuiControl, GuiModelOutput
from guipilot.controls.safety import NativeActionGuard, SafetyLimits


class GuiController:
  def __init__(self, native_library: str | None = None, limits: SafetyLimits | None = None):
    # limits 控制模型输出转真实动作前的阈值和裁剪边界。
    self.limits = limits or SafetyLimits()

    # guard 负责最后一道安全裁剪，可选接入 native clamp 库。
    self.guard = NativeActionGuard(native_library, self.limits)

  def plan(self, model_output: GuiModelOutput) -> GuiControl:
    # stop 分数超过阈值时直接生成安全停止控制，不再解析其它动作。
    if model_output.safety_stop_score >= self.limits.stop_threshold:
      return GuiControl(safety_stop=True, reason="model_stop")

    # mode_scores 中分数最高的模式作为本步 ActionMode。
    mode_name = max(model_output.mode_scores, key=model_output.mode_scores.get)

    # 将连续模型输出离散化为 GuiControl。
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

    # 移动置信度过低时清零鼠标移动，保留其它动作字段。
    if model_output.move_confidence < 0.2:
      control.mouse_dx = 0
      control.mouse_dy = 0
      control.reason = "low_move_confidence"

    # 返回前统一经过安全裁剪。
    return self.guard.clamp(control)
