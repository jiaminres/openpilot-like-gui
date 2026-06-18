from guipilot.actions import GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.models.gui_tokens import gui_token_id


def test_action_token_controller_plans_safe_relative_mouse_control():
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=20, max_scroll=3))

  plan = controller.plan_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(34),
      gui_token_id(13),
      gui_token_id(36 + 7),
      gui_token_id(36 + 26),
      gui_token_id(14),
      gui_token_id(16),
      gui_token_id(164),
      gui_token_id(17),
      gui_token_id(2217 + 540),
      gui_token_id(3241 + 490),
      gui_token_id(4330 + 40),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ]
  )

  assert plan.parse.stopped_by_action_end is True
  assert len(plan.controls) == 1
  control = plan.controls[0]
  assert control.mouse_dx == 20
  assert control.mouse_dy == -20
  assert control.scroll_y == 3
  assert control.duration_ms == 50
  assert control.keys_down == ["gui_key_007", "gui_key_026"]
  assert control.mouse_buttons_down == ["left"]
  assert control.reason == "action_token"


def test_dry_run_executor_applies_hold_state_and_release_all():
  controller = GuiActionTokenController()
  executor = DryRunKeyboardMouseExecutor()
  hold = controller.plan_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(34),
      gui_token_id(13),
      gui_token_id(36 + 7),
      gui_token_id(14),
      gui_token_id(16),
      gui_token_id(164),
      gui_token_id(17),
      gui_token_id(2217 + 520),
      gui_token_id(3241 + 512),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ]
  ).controls[0]
  release = controller.plan_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(20),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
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
    "RELEASE_ALL",
  ]


def test_action_token_cancel_becomes_stop_control():
  controller = GuiActionTokenController()
  executor = DryRunKeyboardMouseExecutor()
  control = controller.plan_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(22),
      gui_token_id(28),
      gui_token_id(12),
    ]
  ).controls[0]

  executor.execute(control)

  assert control.safety_stop is True
  assert control.reason == "action_cancel"
  assert executor.drain() == ["STOP"]


def test_action_token_absolute_pointer_uses_normalized_coordinates():
  controller = GuiActionTokenController()
  control = controller.plan_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(33),
      gui_token_id(169 + 1023),
      gui_token_id(1193 + 0),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ]
  ).controls[0]

  assert control.abs_x_norm == 1.0
  assert control.abs_y_norm == 0.0
