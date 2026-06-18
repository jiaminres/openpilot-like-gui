from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from guipilot.actions.parser import (
  GUI_ACTION_BEGIN,
  GUI_ACTION_END,
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  GUI_EXEC_COMMIT,
  GUI_KEYS_BEGIN,
  GUI_KEYS_END,
  GUI_KEYS_NONE,
  GUI_MOUSE_BUTTONS_BEGIN,
  GUI_MOUSE_BUTTONS_END,
  GUI_MOUSE_BUTTONS_NONE,
  GUI_NOOP,
)
from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK
from guipilot.models.gui_tokens import gui_token_id


WINDOWS_MOUSE_BUTTON_VK: dict[str, int] = {
  "left": 0x01,
  "right": 0x02,
  "middle": 0x04,
  "x1": 0x05,
  "x2": 0x06,
}

RAW_INPUT_MOUSE_BUTTON_ORDER = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")

_WM_INPUT = 0x00FF
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_RID_INPUT = 0x10000003
_RIDEV_INPUTSINK = 0x00000100
_RIDEV_REMOVE = 0x00000001
_RIM_TYPEMOUSE = 0
_RIM_TYPEKEYBOARD = 1
_RI_KEY_BREAK = 0x0001
_RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
_RI_MOUSE_LEFT_BUTTON_UP = 0x0002
_RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
_RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
_RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
_RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
_RI_MOUSE_BUTTON_4_DOWN = 0x0040
_RI_MOUSE_BUTTON_4_UP = 0x0080
_RI_MOUSE_BUTTON_5_DOWN = 0x0100
_RI_MOUSE_BUTTON_5_UP = 0x0200
_RI_MOUSE_WHEEL = 0x0400
_RI_MOUSE_HWHEEL = 0x0800
_PM_REMOVE = 0x0001
_WS_OVERLAPPED = 0x00000000
_WS_OVERLAPPEDWINDOW = 0x00CF0000
_SW_SHOWNORMAL = 1

MOUSE_BUTTON_TOKEN_OFFSET: dict[str, int] = {
  "left": 164,
  "right": 165,
  "middle": 166,
  "x1": 167,
  "x2": 168,
}

DT_TOKEN_BY_MS: tuple[tuple[int, int], ...] = (
  (8, gui_token_id(4395)),
  (16, gui_token_id(4396)),
  (25, gui_token_id(4397)),
  (33, gui_token_id(4398)),
  (50, gui_token_id(4399)),
  (67, gui_token_id(4400)),
  (100, gui_token_id(4401)),
  (150, gui_token_id(4402)),
  (200, gui_token_id(4403)),
  (300, gui_token_id(4404)),
  (500, gui_token_id(4405)),
)


class InputStateBackend(Protocol):
  def key_is_down(self, vk: int) -> bool:
    ...

  def cursor_pos(self) -> tuple[int, int]:
    ...


@dataclass(frozen=True, slots=True)
class GuiInputSnapshot:
  timestamp_s: float
  cursor_x: int
  cursor_y: int
  keys_down: tuple[str, ...] = ()
  mouse_buttons_down: tuple[str, ...] = ()
  wheel_delta_x: int = 0
  wheel_delta_y: int = 0


class WindowsAsyncInputStateBackend:
  def __init__(self):
    if sys.platform != "win32":
      raise OSError("WindowsAsyncInputStateBackend is only available on Windows")
    self.user32 = ctypes.WinDLL("user32", use_last_error=True)

    class POINT(ctypes.Structure):
      _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))

    self.POINT = POINT

  def key_is_down(self, vk: int) -> bool:
    return bool(self.user32.GetAsyncKeyState(int(vk)) & 0x8000)

  def cursor_pos(self) -> tuple[int, int]:
    point = self.POINT()
    if not self.user32.GetCursorPos(ctypes.byref(point)):
      raise ctypes.WinError(ctypes.get_last_error())
    return int(point.x), int(point.y)


class WindowsInputStatePoller:
  def __init__(
    self,
    *,
    backend: InputStateBackend | None = None,
    key_vk_map: Mapping[str, int] | None = None,
    mouse_button_vk_map: Mapping[str, int] | None = None,
  ):
    self.backend = backend or WindowsAsyncInputStateBackend()
    self.key_vk_map = dict(key_vk_map or GUI_KEY_WINDOWS_VK)
    self.mouse_button_vk_map = dict(mouse_button_vk_map or WINDOWS_MOUSE_BUTTON_VK)

  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    x, y = self.backend.cursor_pos()
    keys_down = tuple(key for key, vk in sorted(self.key_vk_map.items()) if self.backend.key_is_down(vk))
    mouse_buttons = tuple(
      button for button, vk in self.mouse_button_vk_map.items() if self.backend.key_is_down(vk)
    )
    return GuiInputSnapshot(
      timestamp_s=time.perf_counter() if timestamp_s is None else float(timestamp_s),
      cursor_x=int(x),
      cursor_y=int(y),
      keys_down=keys_down,
      mouse_buttons_down=mouse_buttons,
    )


class WindowsRawInputStatePoller:
  def __init__(
    self,
    *,
    cursor_backend: InputStateBackend | None = None,
    key_vk_map: Mapping[str, int] | None = None,
    visible_window: bool = False,
  ):
    if sys.platform != "win32":
      raise OSError("WindowsRawInputStatePoller is only available on Windows")
    self.cursor_backend = cursor_backend or WindowsAsyncInputStateBackend()
    self.key_by_vk = _raw_input_key_by_vk(key_vk_map)
    self.keys_down: set[str] = set()
    self.mouse_buttons_down: set[str] = set()
    self.wheel_delta_x = 0
    self.wheel_delta_y = 0
    self.last_mouse_press_cursor: tuple[int, int] | None = None
    self.last_mouse_press_buttons: tuple[str, ...] = ()
    self.last_mouse_press_event_count = 0
    self.event_count = 0
    self.keyboard_event_count = 0
    self.mouse_event_count = 0
    self.visible_window = bool(visible_window)
    self._lock = threading.Lock()
    self._stop_event = threading.Event()
    self._error: BaseException | None = None
    self._ready_events = [threading.Event(), threading.Event()]
    self._threads = [
      threading.Thread(
        target=self._message_thread,
        kwargs={"devices": ("keyboard",), "ready_event": self._ready_events[0]},
        name="windows-raw-input-keyboard-poller",
        daemon=True,
      ),
      threading.Thread(
        target=self._message_thread,
        kwargs={"devices": ("mouse",), "ready_event": self._ready_events[1]},
        name="windows-raw-input-mouse-poller",
        daemon=True,
      ),
    ]
    for thread in self._threads:
      thread.start()
    for ready_event in self._ready_events:
      if not ready_event.wait(timeout=2.0):
        raise RuntimeError("Windows Raw Input thread did not become ready")
    if self._error is not None:
      raise RuntimeError("Windows Raw Input initialization failed") from self._error

  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    self._raise_if_failed()
    x, y = self.cursor_backend.cursor_pos()
    with self._lock:
      if self.last_mouse_press_cursor is not None:
        x, y = self.last_mouse_press_cursor
        self.last_mouse_press_cursor = None
        self.last_mouse_press_buttons = ()
      keys_down = tuple(sorted(self.keys_down))
      mouse_buttons_down = tuple(sorted(self.mouse_buttons_down, key=_mouse_button_sort_key))
      wheel_delta_x = int(self.wheel_delta_x)
      wheel_delta_y = int(self.wheel_delta_y)
      self.wheel_delta_x = 0
      self.wheel_delta_y = 0
    return GuiInputSnapshot(
      timestamp_s=time.perf_counter() if timestamp_s is None else float(timestamp_s),
      cursor_x=int(x),
      cursor_y=int(y),
      keys_down=keys_down,
      mouse_buttons_down=mouse_buttons_down,
      wheel_delta_x=wheel_delta_x,
      wheel_delta_y=wheel_delta_y,
    )

  def close(self) -> None:
    self._stop_event.set()
    for thread in self._threads:
      thread.join(timeout=2.0)

  def _raise_if_failed(self) -> None:
    if self._error is not None:
      raise RuntimeError("Windows Raw Input poller failed") from self._error

  def _message_thread(self, *, devices: tuple[str, ...], ready_event: threading.Event) -> None:
    try:
      _run_raw_input_message_loop(
        stop_event=self._stop_event,
        ready_event=ready_event,
        devices=devices,
        visible_window=self.visible_window,
        on_keyboard=self._on_raw_keyboard,
        on_mouse=self._on_raw_mouse,
      )
    except BaseException as exc:
      self._error = exc
      ready_event.set()

  def _on_raw_keyboard(self, *, vkey: int, flags: int, message: int) -> None:
    event = _raw_keyboard_event_type(flags=flags, message=message)
    if event is None:
      return
    key = self.key_by_vk.get(_normalize_raw_keyboard_vk(vkey))
    if key is None:
      return
    with self._lock:
      if event == "down":
        self.keys_down.add(key)
      else:
        self.keys_down.discard(key)
      self.event_count += 1
      self.keyboard_event_count += 1

  def _on_raw_mouse(self, *, dx: int, dy: int, button_flags: int, button_data: int) -> None:
    button_events = _raw_mouse_button_events(button_flags)
    wheel_delta_y = int(round(button_data / 120)) if button_flags & _RI_MOUSE_WHEEL else 0
    wheel_delta_x = int(round(button_data / 120)) if button_flags & _RI_MOUSE_HWHEEL else 0
    pressed_buttons = tuple(button for button, event in button_events if event == "down")
    press_cursor: tuple[int, int] | None = None
    if pressed_buttons:
      try:
        press_cursor = self.cursor_backend.cursor_pos()
      except Exception:
        press_cursor = None
    with self._lock:
      for button, event in button_events:
        if event == "down":
          self.mouse_buttons_down.add(button)
        else:
          self.mouse_buttons_down.discard(button)
      self.wheel_delta_x += wheel_delta_x
      self.wheel_delta_y += wheel_delta_y
      if press_cursor is not None:
        self.last_mouse_press_cursor = press_cursor
        self.last_mouse_press_buttons = tuple(sorted(pressed_buttons, key=_mouse_button_sort_key))
        self.last_mouse_press_event_count += 1
      self.event_count += 1
      self.mouse_event_count += 1


class _RAWINPUTDEVICE(ctypes.Structure):
  _fields_ = (
    ("usUsagePage", ctypes.wintypes.USHORT),
    ("usUsage", ctypes.wintypes.USHORT),
    ("dwFlags", ctypes.wintypes.DWORD),
    ("hwndTarget", ctypes.wintypes.HWND),
  )


class _RAWINPUTHEADER(ctypes.Structure):
  _fields_ = (
    ("dwType", ctypes.wintypes.DWORD),
    ("dwSize", ctypes.wintypes.DWORD),
    ("hDevice", ctypes.wintypes.HANDLE),
    ("wParam", ctypes.wintypes.WPARAM),
  )


class _RAWKEYBOARD(ctypes.Structure):
  _fields_ = (
    ("MakeCode", ctypes.wintypes.USHORT),
    ("Flags", ctypes.wintypes.USHORT),
    ("Reserved", ctypes.wintypes.USHORT),
    ("VKey", ctypes.wintypes.USHORT),
    ("Message", ctypes.wintypes.UINT),
    ("ExtraInformation", ctypes.wintypes.ULONG),
  )


class _RAWMOUSEBUTTONS(ctypes.Structure):
  _fields_ = (
    ("usButtonFlags", ctypes.wintypes.USHORT),
    ("usButtonData", ctypes.wintypes.USHORT),
  )


class _RAWMOUSEUNION(ctypes.Union):
  _fields_ = (
    ("ulButtons", ctypes.wintypes.ULONG),
    ("button_data", _RAWMOUSEBUTTONS),
  )


class _RAWMOUSE(ctypes.Structure):
  _fields_ = (
    ("usFlags", ctypes.wintypes.USHORT),
    ("buttons", _RAWMOUSEUNION),
    ("ulRawButtons", ctypes.wintypes.ULONG),
    ("lLastX", ctypes.c_long),
    ("lLastY", ctypes.c_long),
    ("ulExtraInformation", ctypes.wintypes.ULONG),
  )


class _RAWINPUTDATA(ctypes.Union):
  _fields_ = (("mouse", _RAWMOUSE), ("keyboard", _RAWKEYBOARD))


class _RAWINPUT(ctypes.Structure):
  _fields_ = (("header", _RAWINPUTHEADER), ("data", _RAWINPUTDATA))


class _MSG(ctypes.Structure):
  _fields_ = (
    ("hwnd", ctypes.wintypes.HWND),
    ("message", ctypes.wintypes.UINT),
    ("wParam", ctypes.wintypes.WPARAM),
    ("lParam", ctypes.wintypes.LPARAM),
    ("time", ctypes.wintypes.DWORD),
    ("pt", ctypes.wintypes.POINT),
  )


def _run_raw_input_message_loop(
  *,
  stop_event: threading.Event,
  ready_event: threading.Event,
  devices: tuple[str, ...],
  visible_window: bool,
  on_keyboard,
  on_mouse,
) -> None:
  user32 = ctypes.WinDLL("user32", use_last_error=True)
  kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
  lresult = ctypes.c_ssize_t
  wndproc_type = ctypes.WINFUNCTYPE(
    lresult,
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
  )
  hinstance_type = getattr(ctypes.wintypes, "HINSTANCE", ctypes.wintypes.HANDLE)
  hmodule_type = getattr(ctypes.wintypes, "HMODULE", ctypes.wintypes.HANDLE)
  hicon_type = getattr(ctypes.wintypes, "HICON", ctypes.wintypes.HANDLE)
  hcursor_type = getattr(ctypes.wintypes, "HCURSOR", ctypes.wintypes.HANDLE)
  hbrush_type = getattr(ctypes.wintypes, "HBRUSH", ctypes.wintypes.HANDLE)
  hmenu_type = getattr(ctypes.wintypes, "HMENU", ctypes.wintypes.HANDLE)

  class WNDCLASSW(ctypes.Structure):
    _fields_ = (
      ("style", ctypes.wintypes.UINT),
      ("lpfnWndProc", wndproc_type),
      ("cbClsExtra", ctypes.c_int),
      ("cbWndExtra", ctypes.c_int),
      ("hInstance", hinstance_type),
      ("hIcon", hicon_type),
      ("hCursor", hcursor_type),
      ("hbrBackground", hbrush_type),
      ("lpszMenuName", ctypes.wintypes.LPCWSTR),
      ("lpszClassName", ctypes.wintypes.LPCWSTR),
    )

  user32.RegisterClassW.argtypes = (ctypes.POINTER(WNDCLASSW),)
  user32.RegisterClassW.restype = ctypes.wintypes.ATOM
  user32.CreateWindowExW.argtypes = (
    ctypes.wintypes.DWORD,
    ctypes.wintypes.LPCWSTR,
    ctypes.wintypes.LPCWSTR,
    ctypes.wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.wintypes.HWND,
    hmenu_type,
    hinstance_type,
    ctypes.wintypes.LPVOID,
  )
  user32.CreateWindowExW.restype = ctypes.wintypes.HWND
  user32.DefWindowProcW.argtypes = (
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
  )
  user32.DefWindowProcW.restype = lresult
  user32.RegisterRawInputDevices.argtypes = (
    ctypes.POINTER(_RAWINPUTDEVICE),
    ctypes.wintypes.UINT,
    ctypes.wintypes.UINT,
  )
  user32.RegisterRawInputDevices.restype = ctypes.wintypes.BOOL
  user32.GetRawInputData.argtypes = (
    ctypes.wintypes.HANDLE,
    ctypes.wintypes.UINT,
    ctypes.wintypes.LPVOID,
    ctypes.POINTER(ctypes.wintypes.UINT),
    ctypes.wintypes.UINT,
  )
  user32.GetRawInputData.restype = ctypes.wintypes.UINT
  user32.PeekMessageW.argtypes = (
    ctypes.POINTER(_MSG),
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.wintypes.UINT,
    ctypes.wintypes.UINT,
  )
  user32.PeekMessageW.restype = ctypes.wintypes.BOOL
  user32.TranslateMessage.argtypes = (ctypes.POINTER(_MSG),)
  user32.DispatchMessageW.argtypes = (ctypes.POINTER(_MSG),)
  user32.ShowWindow.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
  user32.UpdateWindow.argtypes = (ctypes.wintypes.HWND,)
  user32.DestroyWindow.argtypes = (ctypes.wintypes.HWND,)
  kernel32.GetModuleHandleW.argtypes = (ctypes.wintypes.LPCWSTR,)
  kernel32.GetModuleHandleW.restype = hmodule_type

  def wndproc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
    if msg == _WM_INPUT:
      _dispatch_raw_input(user32, lparam, on_keyboard=on_keyboard, on_mouse=on_mouse)
      return 0
    return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

  wndproc_ref = wndproc_type(wndproc)
  hinstance = kernel32.GetModuleHandleW(None)
  class_name = f"GuiPilotRawInputPoller{int(time.time() * 1000)}"
  wndclass = WNDCLASSW()
  wndclass.lpfnWndProc = wndproc_ref
  wndclass.hInstance = hinstance
  wndclass.lpszClassName = class_name
  if not user32.RegisterClassW(ctypes.byref(wndclass)):
    raise ctypes.WinError(ctypes.get_last_error())
  hwnd = user32.CreateWindowExW(
    0,
    class_name,
    "GUI Pilot Raw Input Poller",
    _WS_OVERLAPPEDWINDOW if visible_window else _WS_OVERLAPPED,
    80,
    80,
    420 if visible_window else 1,
    140 if visible_window else 1,
    None,
    None,
    hinstance,
    None,
  )
  if not hwnd:
    raise ctypes.WinError(ctypes.get_last_error())
  if visible_window:
    user32.ShowWindow(hwnd, _SW_SHOWNORMAL)
    user32.UpdateWindow(hwnd)
  _register_raw_input_devices(user32, hwnd, devices=devices)
  ready_event.set()
  try:
    msg = _MSG()
    while not stop_event.is_set():
      while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))
      time.sleep(0.001)
  finally:
    _unregister_raw_input_devices(user32, devices=devices)
    user32.DestroyWindow(hwnd)


def _register_raw_input_devices(user32, hwnd: int, *, devices: tuple[str, ...]) -> None:
  requested = []
  if "mouse" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_INPUTSINK, hwnd))
  if "keyboard" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_INPUTSINK, hwnd))
  if not requested:
    raise ValueError("at least one Raw Input device must be registered")
  array_type = _RAWINPUTDEVICE * len(requested)
  rids = array_type(*requested)
  ok = user32.RegisterRawInputDevices(rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE))
  if not ok:
    raise ctypes.WinError(ctypes.get_last_error())


def _unregister_raw_input_devices(user32, *, devices: tuple[str, ...]) -> None:
  requested = []
  if "mouse" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_REMOVE, None))
  if "keyboard" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_REMOVE, None))
  if requested:
    array_type = _RAWINPUTDEVICE * len(requested)
    rids = array_type(*requested)
    user32.RegisterRawInputDevices(rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE))


def _dispatch_raw_input(user32, lparam: int, *, on_keyboard, on_mouse) -> None:
  size = ctypes.wintypes.UINT(0)
  header_size = ctypes.sizeof(_RAWINPUTHEADER)
  result = user32.GetRawInputData(lparam, _RID_INPUT, None, ctypes.byref(size), header_size)
  if result == ctypes.wintypes.UINT(-1).value or size.value <= 0:
    return
  buffer = (ctypes.c_byte * size.value)()
  result = user32.GetRawInputData(lparam, _RID_INPUT, ctypes.byref(buffer), ctypes.byref(size), header_size)
  if result == ctypes.wintypes.UINT(-1).value:
    return
  header = _RAWINPUTHEADER.from_buffer_copy(buffer)
  data_offset = ctypes.sizeof(_RAWINPUTHEADER)
  if header.dwType == _RIM_TYPEKEYBOARD:
    if size.value < data_offset + ctypes.sizeof(_RAWKEYBOARD):
      return
    keyboard = _RAWKEYBOARD.from_buffer_copy(buffer, data_offset)
    on_keyboard(vkey=int(keyboard.VKey), flags=int(keyboard.Flags), message=int(keyboard.Message))
  elif header.dwType == _RIM_TYPEMOUSE:
    if size.value < data_offset + ctypes.sizeof(_RAWMOUSE):
      return
    mouse = _RAWMOUSE.from_buffer_copy(buffer, data_offset)
    on_mouse(
      dx=int(mouse.lLastX),
      dy=int(mouse.lLastY),
      button_flags=int(mouse.buttons.button_data.usButtonFlags),
      button_data=ctypes.c_short(int(mouse.buttons.button_data.usButtonData)).value,
    )


def _raw_keyboard_event_type(*, flags: int, message: int) -> str | None:
  if flags & _RI_KEY_BREAK or message in (_WM_KEYUP, _WM_SYSKEYUP):
    return "up"
  if message in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
    return "down"
  return None


def _raw_input_key_by_vk(key_vk_map: Mapping[str, int] | None) -> dict[int, str]:
  if key_vk_map is None:
    from guipilot.capture.session_recording import default_recording_keymap

    key_vk_map = {key: int(payload["vk"]) for key, payload in default_recording_keymap()["keys"].items()}
  output: dict[int, str] = {}
  for key, vk in key_vk_map.items():
    output.setdefault(_normalize_raw_keyboard_vk(int(vk)), str(key))
  return output


def _normalize_raw_keyboard_vk(vkey: int) -> int:
  left_right_aliases = {
    0xA0: 0x10,
    0xA1: 0x10,
    0xA2: 0x11,
    0xA3: 0x11,
    0xA4: 0x12,
    0xA5: 0x12,
  }
  return left_right_aliases.get(int(vkey), int(vkey))


def _raw_mouse_button_events(button_flags: int) -> tuple[tuple[str, str], ...]:
  events: list[tuple[str, str]] = []
  definitions = (
    (_RI_MOUSE_LEFT_BUTTON_DOWN, "MOUSE_LEFT", "down"),
    (_RI_MOUSE_LEFT_BUTTON_UP, "MOUSE_LEFT", "up"),
    (_RI_MOUSE_RIGHT_BUTTON_DOWN, "MOUSE_RIGHT", "down"),
    (_RI_MOUSE_RIGHT_BUTTON_UP, "MOUSE_RIGHT", "up"),
    (_RI_MOUSE_MIDDLE_BUTTON_DOWN, "MOUSE_MIDDLE", "down"),
    (_RI_MOUSE_MIDDLE_BUTTON_UP, "MOUSE_MIDDLE", "up"),
    (_RI_MOUSE_BUTTON_4_DOWN, "MOUSE_X1", "down"),
    (_RI_MOUSE_BUTTON_4_UP, "MOUSE_X1", "up"),
    (_RI_MOUSE_BUTTON_5_DOWN, "MOUSE_X2", "down"),
    (_RI_MOUSE_BUTTON_5_UP, "MOUSE_X2", "up"),
  )
  for flag, button, event in definitions:
    if button_flags & flag:
      events.append((button, event))
  return tuple(events)


def _mouse_button_sort_key(value: str) -> int:
  try:
    return RAW_INPUT_MOUSE_BUTTON_ORDER.index(value)
  except ValueError:
    return len(RAW_INPUT_MOUSE_BUTTON_ORDER)


def gui_action_tokens_from_input_snapshots(
  previous: GuiInputSnapshot,
  current: GuiInputSnapshot,
  *,
  dt_ms: int | None = None,
) -> tuple[int, ...]:
  resolved_dt_ms = _resolve_dt_ms(previous, current, dt_ms)
  dx = _clamp_delta(current.cursor_x - previous.cursor_x)
  dy = _clamp_delta(current.cursor_y - previous.cursor_y)
  keys = tuple(sorted(set(current.keys_down)))
  buttons = tuple(button for button in WINDOWS_MOUSE_BUTTON_VK if button in set(current.mouse_buttons_down))

  token_ids: list[int] = [GUI_ACTION_BEGIN, GUI_ACTION_STEP_BEGIN, nearest_dt_token_id(resolved_dt_ms)]
  if dx == 0 and dy == 0 and not keys and not buttons:
    token_ids.extend([GUI_NOOP, GUI_EXEC_COMMIT, GUI_ACTION_STEP_END, GUI_ACTION_END])
    return tuple(token_ids)

  token_ids.append(gui_token_id(34 if dx or dy else 32))
  token_ids.extend(_key_block_tokens(keys))
  token_ids.extend(_mouse_button_block_tokens(buttons))
  if dx or dy:
    token_ids.append(gui_token_id(2217 + dx + 512))
    token_ids.append(gui_token_id(3241 + dy + 512))
  token_ids.extend([GUI_EXEC_COMMIT, GUI_ACTION_STEP_END, GUI_ACTION_END])
  return tuple(token_ids)


def nearest_dt_token_id(dt_ms: int) -> int:
  if dt_ms <= 0:
    raise ValueError("dt_ms must be positive")
  _, token_id = min(DT_TOKEN_BY_MS, key=lambda item: (abs(item[0] - int(dt_ms)), item[0]))
  return token_id


def _resolve_dt_ms(previous: GuiInputSnapshot, current: GuiInputSnapshot, dt_ms: int | None) -> int:
  if dt_ms is not None:
    if dt_ms <= 0:
      raise ValueError("dt_ms must be positive")
    return int(dt_ms)
  elapsed_ms = int(round((current.timestamp_s - previous.timestamp_s) * 1000.0))
  return max(1, elapsed_ms)


def _clamp_delta(value: int) -> int:
  return max(-512, min(511, int(value)))


def _key_block_tokens(keys: tuple[str, ...]) -> tuple[int, ...]:
  if not keys:
    return (GUI_KEYS_NONE,)
  return (GUI_KEYS_BEGIN,) + tuple(gui_token_id(36 + _key_index(key)) for key in keys) + (GUI_KEYS_END,)


def _mouse_button_block_tokens(buttons: tuple[str, ...]) -> tuple[int, ...]:
  if not buttons:
    return (GUI_MOUSE_BUTTONS_NONE,)
  return (
    (GUI_MOUSE_BUTTONS_BEGIN,)
    + tuple(gui_token_id(MOUSE_BUTTON_TOKEN_OFFSET[button]) for button in buttons)
    + (GUI_MOUSE_BUTTONS_END,)
  )


def _key_index(key: str) -> int:
  if not key.startswith("gui_key_"):
    raise ValueError(f"Unsupported GUI key name: {key}")
  key_id = int(key.removeprefix("gui_key_"))
  if key_id < 0 or key_id >= 128:
    raise ValueError(f"GUI key id out of range: {key_id}")
  return key_id
