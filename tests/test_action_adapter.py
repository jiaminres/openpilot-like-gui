from guipilot.actions import GuiActionTokenController
import pytest

from guipilot.controls.safety import SafetyLimits
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.models.gui_tokens import gui_token_id


def test_action_token_controller_plans_safe_relative_mouse_control():
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=20, max_scroll=3))

  plan = controller.plan_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(8),
      gui_token_id(2191 + 540),
      gui_token_id(3215 + 490),
      gui_token_id(10 + 7),
      gui_token_id(10 + 26),
      gui_token_id(138),
      gui_token_id(5),
    ]
  )

  assert len(plan.controls) == 1
  control = plan.controls[0]
  assert control.mouse_dx == 20
  assert control.mouse_dy == -20
  assert control.duration_ms == 50
  assert control.keys_down == ["gui_key_007", "gui_key_026"]
  assert control.mouse_buttons_down == ["left"]
  assert control.reason == "action_token"


def test_dry_run_executor_applies_hold_state_and_empty_state_release():
  controller = GuiActionTokenController()
  executor = DryRunKeyboardMouseExecutor()
  hold = controller.plan_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(8),
      gui_token_id(2191 + 520),
      gui_token_id(3215 + 512),
      gui_token_id(10 + 7),
      gui_token_id(138),
      gui_token_id(5),
    ]
  ).controls[0]
  release = controller.plan_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(5),
    ]
  ).controls[0]

  executor.execute(hold)
  executor.execute(release)

  assert executor.drain() == [
    "MOVE dx=8 dy=0 duration=50ms",
    "KEY_DOWN gui_key_007",
    "MOUSE_DOWN left",
    "KEY_UP gui_key_007",
    "MOUSE_UP left",
  ]


def test_action_token_wheel_uses_scroll_fields():
  controller = GuiActionTokenController()
  executor = DryRunKeyboardMouseExecutor()
  control = controller.plan_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(9),
      gui_token_id(4239 + 32),
      gui_token_id(4304 + 40),
      gui_token_id(5),
    ]
  ).controls[0]

  executor.execute(control)

  assert control.scroll_x == 0
  assert control.scroll_y == 8
  assert executor.drain() == ["SCROLL x=0 y=8"]


def test_action_token_absolute_pointer_uses_normalized_coordinates():
  controller = GuiActionTokenController()
  control = controller.plan_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(7),
      gui_token_id(143 + 1023),
      gui_token_id(1167 + 0),
      gui_token_id(5),
    ]
  ).controls[0]

  assert control.abs_x_norm == 1.0
  assert control.abs_y_norm == 0.0


def test_action_controller_rejects_inverted_or_negative_safety_limits():
  with pytest.raises(ValueError, match="max_mouse_delta cannot be negative"):
    GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=-1))
  with pytest.raises(ValueError, match="max_duration_ms"):
    GuiActionTokenController(limits=SafetyLimits(min_duration_ms=100, max_duration_ms=10))
