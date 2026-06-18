import pytest

from guipilot.common.datatypes import GuiControl
from guipilot.executor import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
  build_keyboard_mouse_executor,
)
from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK


def test_windows_executor_requires_explicit_arming():
  with pytest.raises(RuntimeError, match="explicit real-input arming"):
    WindowsKeyboardMouseExecutor(backend=RecordingInputBackend())


def test_windows_executor_sends_stateful_keyboard_mouse_events():
  backend = RecordingInputBackend()
  executor = WindowsKeyboardMouseExecutor(_armed_config(), backend=backend)

  executor.execute(
    GuiControl(
      mouse_dx=1000,
      mouse_dy=-1000,
      scroll_y=99,
      keys_down=["gui_key_007"],
      mouse_buttons_down=["left"],
      duration_ms=500,
    )
  )
  executor.execute(GuiControl(release_all=True))

  assert backend.calls == [
    ("move_relative", 80, -80),
    ("wheel", 0, 8),
    ("key_down", GUI_KEY_WINDOWS_VK["gui_key_007"]),
    ("mouse_down", "left"),
    ("key_up", GUI_KEY_WINDOWS_VK["gui_key_007"]),
    ("mouse_up", "left"),
  ]
  assert executor.drain() == [
    "MOVE dx=80 dy=-80 duration=250ms",
    "SCROLL x=0 y=8",
    "KEY_DOWN gui_key_007",
    "MOUSE_DOWN left",
    "KEY_UP gui_key_007",
    "MOUSE_UP left",
    "RELEASE_ALL",
  ]


def test_windows_executor_absolute_move_uses_current_axis_when_partial():
  backend = RecordingInputBackend(current=(0.25, 0.75))
  executor = WindowsKeyboardMouseExecutor(_armed_config(), backend=backend)

  executor.execute(GuiControl(abs_x_norm=1.5, duration_ms=50))

  assert backend.calls == [("move_absolute", 1.0, 0.75)]
  assert executor.drain() == ["MOVE_ABS x=1.0 y=0.75 duration=50ms"]


def test_windows_executor_stop_releases_held_state():
  backend = RecordingInputBackend()
  executor = WindowsKeyboardMouseExecutor(_armed_config(), backend=backend)
  executor.execute(GuiControl(keys_down=["gui_key_000"], mouse_buttons_down=["right"]))
  executor.drain()

  executor.execute(GuiControl(safety_stop=True, reason="test"))

  assert backend.calls[-2:] == [
    ("key_up", GUI_KEY_WINDOWS_VK["gui_key_000"]),
    ("mouse_up", "right"),
  ]
  assert executor.drain() == ["KEY_UP gui_key_000", "MOUSE_UP right", "RELEASE_ALL", "STOP"]


def test_executor_factory_builds_dry_run_and_rejects_unarmed_native():
  dry = build_keyboard_mouse_executor("dry-run")
  assert dry.__class__.__name__ == "DryRunKeyboardMouseExecutor"
  with pytest.raises(RuntimeError, match="explicit real-input arming"):
    build_keyboard_mouse_executor("native")


def _armed_config():
  return WindowsKeyboardMouseExecutorConfig(
    allow_real_input=True,
    arming_phrase=REAL_INPUT_ARMING_PHRASE,
  )


class RecordingInputBackend:
  def __init__(self, current=(0.5, 0.5)):
    self.calls = []
    self.current = current

  def key_down(self, vk):
    self.calls.append(("key_down", vk))

  def key_up(self, vk):
    self.calls.append(("key_up", vk))

  def mouse_button_down(self, button):
    self.calls.append(("mouse_down", button))

  def mouse_button_up(self, button):
    self.calls.append(("mouse_up", button))

  def move_relative(self, dx, dy):
    self.calls.append(("move_relative", dx, dy))

  def move_absolute(self, x_norm, y_norm):
    self.calls.append(("move_absolute", x_norm, y_norm))

  def wheel(self, x_units, y_units):
    self.calls.append(("wheel", x_units, y_units))

  def current_x_norm(self):
    return self.current[0]

  def current_y_norm(self):
    return self.current[1]
