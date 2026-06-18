from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass, field
from typing import Protocol

from guipilot.common.datatypes import GuiControl
from guipilot.controls.safety import NativeActionGuard, SafetyLimits
from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK, WINDOWS_MOUSE_BUTTONS


REAL_INPUT_ARMING_PHRASE = "I_UNDERSTAND_THIS_SENDS_REAL_INPUT"
WHEEL_DELTA = 120


class InputBackend(Protocol):
  def key_down(self, vk: int) -> None:
    ...

  def key_up(self, vk: int) -> None:
    ...

  def mouse_button_down(self, button: str) -> None:
    ...

  def mouse_button_up(self, button: str) -> None:
    ...

  def move_relative(self, dx: int, dy: int) -> None:
    ...

  def move_absolute(self, x_norm: float, y_norm: float) -> None:
    ...

  def wheel(self, x_units: int, y_units: int) -> None:
    ...

  def current_x_norm(self) -> float:
    ...

  def current_y_norm(self) -> float:
    ...


@dataclass(frozen=True, slots=True)
class WindowsKeyboardMouseExecutorConfig:
  allow_real_input: bool = False
  arming_phrase: str = ""
  sleep_after_control: bool = False
  limits: SafetyLimits = field(default_factory=SafetyLimits)


class WindowsKeyboardMouseExecutor:
  def __init__(
    self,
    config: WindowsKeyboardMouseExecutorConfig | None = None,
    *,
    backend: InputBackend | None = None,
  ):
    self.config = config or WindowsKeyboardMouseExecutorConfig()
    if not self.config.allow_real_input or self.config.arming_phrase != REAL_INPUT_ARMING_PHRASE:
      raise RuntimeError("WindowsKeyboardMouseExecutor requires explicit real-input arming")
    self.backend = backend or WindowsSendInputBackend()
    self.guard = NativeActionGuard(None, self.config.limits)
    self.events: list[str] = []
    self.keys_down: set[str] = set()
    self.mouse_buttons_down: set[str] = set()

  def execute(self, control: GuiControl) -> None:
    control = self.guard.clamp(control)
    if control.safety_stop:
      self._release_all()
      self.events.append("STOP")
      return
    if control.release_all:
      self._release_all()
      return
    if control.abs_x_norm is not None or control.abs_y_norm is not None:
      x_norm = control.abs_x_norm if control.abs_x_norm is not None else self.backend.current_x_norm()
      y_norm = control.abs_y_norm if control.abs_y_norm is not None else self.backend.current_y_norm()
      self.backend.move_absolute(x_norm, y_norm)
      self.events.append(f"MOVE_ABS x={x_norm} y={y_norm} duration={control.duration_ms}ms")
    if control.mouse_dx or control.mouse_dy:
      self.backend.move_relative(control.mouse_dx, control.mouse_dy)
      self.events.append(f"MOVE dx={control.mouse_dx} dy={control.mouse_dy} duration={control.duration_ms}ms")
    if control.scroll_x or control.scroll_y:
      self.backend.wheel(control.scroll_x, control.scroll_y)
      self.events.append(f"SCROLL x={control.scroll_x} y={control.scroll_y}")

    self._sync_keys(control.keys_down)
    self._sync_mouse_buttons(control.mouse_buttons_down)
    for key in control.keys:
      self._tap_key(key)
    if control.left_click:
      self._click("left")
    if control.right_click:
      self._click("right")
    if control.middle_click:
      self._click("middle")
    if self.config.sleep_after_control and control.duration_ms > 0:
      time.sleep(control.duration_ms / 1000.0)

  def drain(self) -> list[str]:
    events, self.events = self.events, []
    return events

  def _sync_keys(self, desired_keys: list[str]) -> None:
    desired = set(desired_keys)
    for key in sorted(desired - self.keys_down):
      vk = _vk_for_gui_key(key)
      self.backend.key_down(vk)
      self.events.append(f"KEY_DOWN {key}")
    for key in sorted(self.keys_down - desired):
      vk = _vk_for_gui_key(key)
      self.backend.key_up(vk)
      self.events.append(f"KEY_UP {key}")
    self.keys_down = desired

  def _sync_mouse_buttons(self, desired_buttons: list[str]) -> None:
    desired = set(desired_buttons)
    for button in sorted(desired - self.mouse_buttons_down):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_down(button)
      self.events.append(f"MOUSE_DOWN {button}")
    for button in sorted(self.mouse_buttons_down - desired):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_up(button)
      self.events.append(f"MOUSE_UP {button}")
    self.mouse_buttons_down = desired

  def _release_all(self) -> None:
    for key in sorted(self.keys_down):
      self.backend.key_up(_vk_for_gui_key(key))
      self.events.append(f"KEY_UP {key}")
    for button in sorted(self.mouse_buttons_down):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_up(button)
      self.events.append(f"MOUSE_UP {button}")
    self.keys_down.clear()
    self.mouse_buttons_down.clear()
    self.events.append("RELEASE_ALL")

  def _tap_key(self, key: str) -> None:
    vk = _vk_for_gui_key(key)
    self.backend.key_down(vk)
    self.backend.key_up(vk)
    self.events.append(f"KEY {key}")

  def _click(self, button: str) -> None:
    button = _validate_mouse_button(button)
    self.backend.mouse_button_down(button)
    self.backend.mouse_button_up(button)
    self.events.append(f"CLICK {button}")


class WindowsSendInputBackend:
  def __init__(self):
    if sys.platform != "win32":
      raise OSError("WindowsSendInputBackend is only available on Windows")
    self.user32 = ctypes.WinDLL("user32", use_last_error=True)
    self._configure()

  def key_down(self, vk: int) -> None:
    self._send_keyboard(vk, key_up=False)

  def key_up(self, vk: int) -> None:
    self._send_keyboard(vk, key_up=True)

  def mouse_button_down(self, button: str) -> None:
    flags, data = self._button_event(button, down=True)
    self._send_mouse(0, 0, flags, data)

  def mouse_button_up(self, button: str) -> None:
    flags, data = self._button_event(button, down=False)
    self._send_mouse(0, 0, flags, data)

  def move_relative(self, dx: int, dy: int) -> None:
    self._send_mouse(dx, dy, self.MOUSEEVENTF_MOVE, 0)

  def move_absolute(self, x_norm: float, y_norm: float) -> None:
    dx = int(max(0.0, min(1.0, x_norm)) * 65535)
    dy = int(max(0.0, min(1.0, y_norm)) * 65535)
    flags = self.MOUSEEVENTF_MOVE | self.MOUSEEVENTF_ABSOLUTE | self.MOUSEEVENTF_VIRTUALDESK
    self._send_mouse(dx, dy, flags, 0)

  def wheel(self, x_units: int, y_units: int) -> None:
    if y_units:
      self._send_mouse(0, 0, self.MOUSEEVENTF_WHEEL, int(y_units) * WHEEL_DELTA)
    if x_units:
      self._send_mouse(0, 0, self.MOUSEEVENTF_HWHEEL, int(x_units) * WHEEL_DELTA)

  def current_x_norm(self) -> float:
    x, _ = self._cursor_pos()
    left = self.user32.GetSystemMetrics(76)
    width = max(1, self.user32.GetSystemMetrics(78) - 1)
    return (x - left) / width

  def current_y_norm(self) -> float:
    _, y = self._cursor_pos()
    top = self.user32.GetSystemMetrics(77)
    height = max(1, self.user32.GetSystemMetrics(79) - 1)
    return (y - top) / height

  def _configure(self) -> None:
    self.INPUT_MOUSE = 0
    self.INPUT_KEYBOARD = 1
    self.KEYEVENTF_KEYUP = 0x0002
    self.MOUSEEVENTF_MOVE = 0x0001
    self.MOUSEEVENTF_LEFTDOWN = 0x0002
    self.MOUSEEVENTF_LEFTUP = 0x0004
    self.MOUSEEVENTF_RIGHTDOWN = 0x0008
    self.MOUSEEVENTF_RIGHTUP = 0x0010
    self.MOUSEEVENTF_MIDDLEDOWN = 0x0020
    self.MOUSEEVENTF_MIDDLEUP = 0x0040
    self.MOUSEEVENTF_XDOWN = 0x0080
    self.MOUSEEVENTF_XUP = 0x0100
    self.MOUSEEVENTF_WHEEL = 0x0800
    self.MOUSEEVENTF_HWHEEL = 0x01000
    self.MOUSEEVENTF_VIRTUALDESK = 0x4000
    self.MOUSEEVENTF_ABSOLUTE = 0x8000
    self.XBUTTON1 = 0x0001
    self.XBUTTON2 = 0x0002

    class MOUSEINPUT(ctypes.Structure):
      _fields_ = (
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
      )

    class KEYBDINPUT(ctypes.Structure):
      _fields_ = (
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
      )

    class INPUT_UNION(ctypes.Union):
      _fields_ = (("mi", MOUSEINPUT), ("ki", KEYBDINPUT))

    class INPUT(ctypes.Structure):
      _fields_ = (("type", ctypes.c_ulong), ("union", INPUT_UNION))

    class POINT(ctypes.Structure):
      _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))

    self.INPUT = INPUT
    self.POINT = POINT

  def _send_keyboard(self, vk: int, *, key_up: bool) -> None:
    flags = self.KEYEVENTF_KEYUP if key_up else 0
    item = self.INPUT(type=self.INPUT_KEYBOARD)
    item.union.ki = item.union.ki.__class__(int(vk), 0, flags, 0, None)
    self._send_input(item)

  def _send_mouse(self, dx: int, dy: int, flags: int, mouse_data: int) -> None:
    item = self.INPUT(type=self.INPUT_MOUSE)
    item.union.mi = item.union.mi.__class__(int(dx), int(dy), int(mouse_data), int(flags), 0, None)
    self._send_input(item)

  def _send_input(self, item) -> None:
    count = self.user32.SendInput(1, ctypes.byref(item), ctypes.sizeof(item))
    if count != 1:
      raise ctypes.WinError(ctypes.get_last_error())

  def _cursor_pos(self) -> tuple[int, int]:
    point = self.POINT()
    if not self.user32.GetCursorPos(ctypes.byref(point)):
      raise ctypes.WinError(ctypes.get_last_error())
    return int(point.x), int(point.y)

  def _button_event(self, button: str, *, down: bool) -> tuple[int, int]:
    if button == "left":
      return (self.MOUSEEVENTF_LEFTDOWN if down else self.MOUSEEVENTF_LEFTUP), 0
    if button == "right":
      return (self.MOUSEEVENTF_RIGHTDOWN if down else self.MOUSEEVENTF_RIGHTUP), 0
    if button == "middle":
      return (self.MOUSEEVENTF_MIDDLEDOWN if down else self.MOUSEEVENTF_MIDDLEUP), 0
    if button == "x1":
      return (self.MOUSEEVENTF_XDOWN if down else self.MOUSEEVENTF_XUP), self.XBUTTON1
    if button == "x2":
      return (self.MOUSEEVENTF_XDOWN if down else self.MOUSEEVENTF_XUP), self.XBUTTON2
    raise ValueError(f"Unsupported mouse button: {button}")


def _vk_for_gui_key(key: str) -> int:
  try:
    return GUI_KEY_WINDOWS_VK[key]
  except KeyError as exc:
    raise ValueError(f"No Windows VK mapping for GUI key: {key}") from exc


def _validate_mouse_button(button: str) -> str:
  try:
    return WINDOWS_MOUSE_BUTTONS[button]
  except KeyError as exc:
    raise ValueError(f"Unsupported mouse button: {button}") from exc
