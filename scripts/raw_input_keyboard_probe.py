from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.capture.session_recording import default_recording_keymap  # noqa: E402


if sys.platform != "win32":
  raise SystemExit("raw input probe is Windows-only")


user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WM_INPUT = 0x00FF
WM_QUIT = 0x0012
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105

RID_INPUT = 0x10000003
RIDEV_INPUTSINK = 0x00000100
RIDEV_REMOVE = 0x00000001
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
RI_KEY_BREAK = 0x0001

RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
RI_MOUSE_BUTTON_4_DOWN = 0x0040
RI_MOUSE_BUTTON_4_UP = 0x0080
RI_MOUSE_BUTTON_5_DOWN = 0x0100
RI_MOUSE_BUTTON_5_UP = 0x0200
RI_MOUSE_WHEEL = 0x0400
RI_MOUSE_HWHEEL = 0x0800

PM_REMOVE = 0x0001
WS_OVERLAPPED = 0x00000000
WS_OVERLAPPEDWINDOW = 0x00CF0000
SW_SHOWNORMAL = 1


LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
  LRESULT,
  ctypes.wintypes.HWND,
  ctypes.wintypes.UINT,
  ctypes.wintypes.WPARAM,
  ctypes.wintypes.LPARAM,
)
HINSTANCE = getattr(ctypes.wintypes, "HINSTANCE", ctypes.wintypes.HANDLE)
HMODULE = getattr(ctypes.wintypes, "HMODULE", ctypes.wintypes.HANDLE)
HICON = getattr(ctypes.wintypes, "HICON", ctypes.wintypes.HANDLE)
HCURSOR = getattr(ctypes.wintypes, "HCURSOR", ctypes.wintypes.HANDLE)
HBRUSH = getattr(ctypes.wintypes, "HBRUSH", ctypes.wintypes.HANDLE)
HMENU = getattr(ctypes.wintypes, "HMENU", ctypes.wintypes.HANDLE)


class WNDCLASSW(ctypes.Structure):
  _fields_ = (
    ("style", ctypes.wintypes.UINT),
    ("lpfnWndProc", WNDPROC),
    ("cbClsExtra", ctypes.c_int),
    ("cbWndExtra", ctypes.c_int),
    ("hInstance", HINSTANCE),
    ("hIcon", HICON),
    ("hCursor", HCURSOR),
    ("hbrBackground", HBRUSH),
    ("lpszMenuName", ctypes.wintypes.LPCWSTR),
    ("lpszClassName", ctypes.wintypes.LPCWSTR),
  )


class MSG(ctypes.Structure):
  _fields_ = (
    ("hwnd", ctypes.wintypes.HWND),
    ("message", ctypes.wintypes.UINT),
    ("wParam", ctypes.wintypes.WPARAM),
    ("lParam", ctypes.wintypes.LPARAM),
    ("time", ctypes.wintypes.DWORD),
    ("pt", ctypes.wintypes.POINT),
  )


class RAWINPUTDEVICE(ctypes.Structure):
  _fields_ = (
    ("usUsagePage", ctypes.wintypes.USHORT),
    ("usUsage", ctypes.wintypes.USHORT),
    ("dwFlags", ctypes.wintypes.DWORD),
    ("hwndTarget", ctypes.wintypes.HWND),
  )


class RAWINPUTHEADER(ctypes.Structure):
  _fields_ = (
    ("dwType", ctypes.wintypes.DWORD),
    ("dwSize", ctypes.wintypes.DWORD),
    ("hDevice", ctypes.wintypes.HANDLE),
    ("wParam", ctypes.wintypes.WPARAM),
  )


class RAWKEYBOARD(ctypes.Structure):
  _fields_ = (
    ("MakeCode", ctypes.wintypes.USHORT),
    ("Flags", ctypes.wintypes.USHORT),
    ("Reserved", ctypes.wintypes.USHORT),
    ("VKey", ctypes.wintypes.USHORT),
    ("Message", ctypes.wintypes.UINT),
    ("ExtraInformation", ctypes.wintypes.ULONG),
  )


class RAWMOUSEBUTTONS(ctypes.Structure):
  _fields_ = (
    ("usButtonFlags", ctypes.wintypes.USHORT),
    ("usButtonData", ctypes.wintypes.USHORT),
  )


class RAWMOUSEUNION(ctypes.Union):
  _fields_ = (
    ("ulButtons", ctypes.wintypes.ULONG),
    ("button_data", RAWMOUSEBUTTONS),
  )


class RAWMOUSE(ctypes.Structure):
  _fields_ = (
    ("usFlags", ctypes.wintypes.USHORT),
    ("buttons", RAWMOUSEUNION),
    ("ulRawButtons", ctypes.wintypes.ULONG),
    ("lLastX", ctypes.c_long),
    ("lLastY", ctypes.c_long),
    ("ulExtraInformation", ctypes.wintypes.ULONG),
  )


class RAWINPUTDATA(ctypes.Union):
  _fields_ = (("mouse", RAWMOUSE), ("keyboard", RAWKEYBOARD))


class RAWINPUT(ctypes.Structure):
  _fields_ = (("header", RAWINPUTHEADER), ("data", RAWINPUTDATA))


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
  HMENU,
  HINSTANCE,
  ctypes.wintypes.LPVOID,
)
user32.CreateWindowExW.restype = ctypes.wintypes.HWND
user32.DefWindowProcW.argtypes = (
  ctypes.wintypes.HWND,
  ctypes.wintypes.UINT,
  ctypes.wintypes.WPARAM,
  ctypes.wintypes.LPARAM,
)
user32.DefWindowProcW.restype = LRESULT
user32.RegisterRawInputDevices.argtypes = (
  ctypes.POINTER(RAWINPUTDEVICE),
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
  ctypes.POINTER(MSG),
  ctypes.wintypes.HWND,
  ctypes.wintypes.UINT,
  ctypes.wintypes.UINT,
  ctypes.wintypes.UINT,
)
user32.PeekMessageW.restype = ctypes.wintypes.BOOL
user32.TranslateMessage.argtypes = (ctypes.POINTER(MSG),)
user32.DispatchMessageW.argtypes = (ctypes.POINTER(MSG),)
user32.GetWindowTextLengthW.argtypes = (ctypes.wintypes.HWND,)
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.LPWSTR, ctypes.c_int)
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
user32.ShowWindow.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
user32.ShowWindow.restype = ctypes.wintypes.BOOL
user32.UpdateWindow.argtypes = (ctypes.wintypes.HWND,)
user32.UpdateWindow.restype = ctypes.wintypes.BOOL
kernel32.GetModuleHandleW.argtypes = (ctypes.wintypes.LPCWSTR,)
kernel32.GetModuleHandleW.restype = HMODULE


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Probe Windows Raw Input keyboard and mouse events")
  parser.add_argument("--seconds", type=float, default=60.0)
  parser.add_argument("--output", type=Path, default=Path("outputs") / "raw_input_keyboard_probe.jsonl")
  parser.add_argument("--devices", default="keyboard,mouse", help="Comma-separated: keyboard,mouse")
  parser.add_argument("--print-events", action="store_true")
  parser.add_argument("--hidden", action="store_true")
  return parser


def main(argv: list[str] | None = None) -> int:
  try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
  except AttributeError:
    pass
  args = build_arg_parser().parse_args(argv)
  output = Path(args.output)
  output.parent.mkdir(parents=True, exist_ok=True)
  probe = RawInputProbe(
    output=output,
    devices=_parse_devices(args.devices),
    print_events=bool(args.print_events),
    visible=not bool(args.hidden),
  )
  probe.run(seconds=float(args.seconds))
  summary = probe.summary()
  print(json.dumps(summary, ensure_ascii=False, indent=2))
  return 0 if summary["event_count"] > 0 else 2


class RawInputProbe:
  def __init__(
    self,
    *,
    output: Path,
    devices: set[str],
    print_events: bool = False,
    visible: bool = True,
  ) -> None:
    self.output = output
    self.devices = set(devices)
    self.print_events = print_events
    self.visible = visible
    self.vk_to_key = _vk_to_key_name()
    self.event_count = 0
    self.keyboard_event_count = 0
    self.keyboard_down_count = 0
    self.keyboard_up_count = 0
    self.mouse_event_count = 0
    self.mouse_move_count = 0
    self.mouse_button_down_count = 0
    self.mouse_button_up_count = 0
    self.mouse_wheel_count = 0
    self.mouse_buttons_down: set[str] = set()
    self.first_event: dict[str, object] | None = None
    self.last_event: dict[str, object] | None = None
    self._wndproc_ref = WNDPROC(self._wndproc)
    self.hwnd = self._create_window()
    self._register_raw_input_devices()

  def run(self, *, seconds: float) -> None:
    end = time.perf_counter() + max(0.1, seconds)
    self.output.write_text("", encoding="utf-8")
    print(f"raw_input_probe_started seconds={seconds:g} devices={','.join(sorted(self.devices))} output={self.output}")
    print("Use the game window now: press keys, click mouse buttons, move the mouse, or scroll.")
    with self.output.open("a", encoding="utf-8") as handle:
      self._handle = handle
      try:
        msg = MSG()
        while time.perf_counter() < end:
          while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            if msg.message == WM_QUIT:
              return
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
          time.sleep(0.001)
      finally:
        self._handle = None
        self._unregister_raw_input_devices()

  def summary(self) -> dict[str, object]:
    return {
      "output": str(self.output),
      "event_count": self.event_count,
      "keyboard_event_count": self.keyboard_event_count,
      "keyboard_down_count": self.keyboard_down_count,
      "keyboard_up_count": self.keyboard_up_count,
      "mouse_event_count": self.mouse_event_count,
      "mouse_move_count": self.mouse_move_count,
      "mouse_button_down_count": self.mouse_button_down_count,
      "mouse_button_up_count": self.mouse_button_up_count,
      "mouse_wheel_count": self.mouse_wheel_count,
      "mouse_buttons_down": sorted(self.mouse_buttons_down),
      "first_event": self.first_event,
      "last_event": self.last_event,
    }

  def _create_window(self) -> int:
    hinstance = kernel32.GetModuleHandleW(None)
    class_name = f"GuiPilotRawInputProbe{int(time.time() * 1000)}"
    wndclass = WNDCLASSW()
    wndclass.lpfnWndProc = self._wndproc_ref
    wndclass.hInstance = hinstance
    wndclass.lpszClassName = class_name
    if not user32.RegisterClassW(ctypes.byref(wndclass)):
      raise ctypes.WinError(ctypes.get_last_error())
    hwnd = user32.CreateWindowExW(
      0,
      class_name,
      "GUI Pilot Raw Input Probe",
      WS_OVERLAPPEDWINDOW if self.visible else WS_OVERLAPPED,
      80,
      80,
      420 if self.visible else 1,
      140 if self.visible else 1,
      None,
      None,
      hinstance,
      None,
    )
    if not hwnd:
      raise ctypes.WinError(ctypes.get_last_error())
    if self.visible:
      user32.ShowWindow(hwnd, SW_SHOWNORMAL)
      user32.UpdateWindow(hwnd)
    return int(hwnd)

  def _register_raw_input_devices(self) -> None:
    devices: list[RAWINPUTDEVICE] = []
    if "mouse" in self.devices:
      devices.append(RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, self.hwnd))
    if "keyboard" in self.devices:
      devices.append(RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, self.hwnd))
    if not devices:
      raise ValueError("at least one Raw Input device must be selected")
    array_type = RAWINPUTDEVICE * len(devices)
    rids = array_type(*devices)
    ok = user32.RegisterRawInputDevices(rids, len(devices), ctypes.sizeof(RAWINPUTDEVICE))
    if not ok:
      raise ctypes.WinError(ctypes.get_last_error())

  def _unregister_raw_input_devices(self) -> None:
    devices: list[RAWINPUTDEVICE] = []
    if "mouse" in self.devices:
      devices.append(RAWINPUTDEVICE(0x01, 0x02, RIDEV_REMOVE, None))
    if "keyboard" in self.devices:
      devices.append(RAWINPUTDEVICE(0x01, 0x06, RIDEV_REMOVE, None))
    if devices:
      array_type = RAWINPUTDEVICE * len(devices)
      rids = array_type(*devices)
      user32.RegisterRawInputDevices(rids, len(devices), ctypes.sizeof(RAWINPUTDEVICE))

  def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
    if msg == WM_INPUT:
      self._handle_raw_input(lparam)
      return 0
    return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

  def _handle_raw_input(self, lparam: int) -> None:
    size = ctypes.wintypes.UINT(0)
    header_size = ctypes.sizeof(RAWINPUTHEADER)
    result = user32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(size), header_size)
    if result == ctypes.wintypes.UINT(-1).value or size.value <= 0:
      return
    buffer = (ctypes.c_byte * size.value)()
    result = user32.GetRawInputData(lparam, RID_INPUT, ctypes.byref(buffer), ctypes.byref(size), header_size)
    if result == ctypes.wintypes.UINT(-1).value:
      return
    raw = RAWINPUT.from_buffer_copy(buffer)
    if raw.header.dwType == RIM_TYPEMOUSE:
      self._handle_raw_mouse(raw.data.mouse)
    elif raw.header.dwType == RIM_TYPEKEYBOARD:
      self._handle_raw_keyboard(raw.data.keyboard)

  def _handle_raw_keyboard(self, keyboard: RAWKEYBOARD) -> None:
    event = _keyboard_event_type(flags=int(keyboard.Flags), message=int(keyboard.Message))
    if event is None:
      return
    key = self.vk_to_key.get(int(keyboard.VKey), f"VK_{int(keyboard.VKey):03d}")
    payload = {
      "time_s": round(time.time(), 6),
      "device_type": "keyboard",
      "event": event,
      "key": key,
      "vkey": int(keyboard.VKey),
      "make_code": int(keyboard.MakeCode),
      "flags": int(keyboard.Flags),
      "message": int(keyboard.Message),
      "foreground_title": foreground_window_title(),
    }
    self.keyboard_event_count += 1
    if event == "down":
      self.keyboard_down_count += 1
    elif event == "up":
      self.keyboard_up_count += 1
    self._emit_payload(payload)

  def _handle_raw_mouse(self, mouse: RAWMOUSE) -> None:
    button_flags = int(mouse.buttons.button_data.usButtonFlags)
    button_data = ctypes.c_short(int(mouse.buttons.button_data.usButtonData)).value
    dx = int(mouse.lLastX)
    dy = int(mouse.lLastY)
    button_events = _mouse_button_events(button_flags)
    for event in button_events:
      button = str(event["button"])
      if event["event"] == "down":
        self.mouse_buttons_down.add(button)
        self.mouse_button_down_count += 1
      elif event["event"] == "up":
        self.mouse_buttons_down.discard(button)
        self.mouse_button_up_count += 1
    wheel_delta = 0
    hwheel_delta = 0
    if button_flags & RI_MOUSE_WHEEL:
      wheel_delta = int(round(button_data / 120))
      self.mouse_wheel_count += 1
    if button_flags & RI_MOUSE_HWHEEL:
      hwheel_delta = int(round(button_data / 120))
      self.mouse_wheel_count += 1
    if dx or dy:
      self.mouse_move_count += 1
    payload = {
      "time_s": round(time.time(), 6),
      "device_type": "mouse",
      "dx": dx,
      "dy": dy,
      "button_flags": button_flags,
      "button_data": button_data,
      "button_events": button_events,
      "wheel_delta": wheel_delta,
      "hwheel_delta": hwheel_delta,
      "mouse_buttons_down": sorted(self.mouse_buttons_down),
      "foreground_title": foreground_window_title(),
    }
    self.mouse_event_count += 1
    self._emit_payload(payload)

  def _emit_payload(self, payload: dict[str, object]) -> None:
    self.event_count += 1
    if self.first_event is None:
      self.first_event = payload
    self.last_event = payload
    handle = getattr(self, "_handle", None)
    if handle is not None:
      handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
      handle.flush()
    if self.print_events:
      print(json.dumps(payload, ensure_ascii=False))


def _keyboard_event_type(*, flags: int, message: int) -> str | None:
  if flags & RI_KEY_BREAK or message in (WM_KEYUP, WM_SYSKEYUP):
    return "up"
  if message in (WM_KEYDOWN, WM_SYSKEYDOWN):
    return "down"
  return None


def _mouse_button_events(button_flags: int) -> list[dict[str, str]]:
  events: list[dict[str, str]] = []
  definitions = (
    (RI_MOUSE_LEFT_BUTTON_DOWN, "MOUSE_LEFT", "down"),
    (RI_MOUSE_LEFT_BUTTON_UP, "MOUSE_LEFT", "up"),
    (RI_MOUSE_RIGHT_BUTTON_DOWN, "MOUSE_RIGHT", "down"),
    (RI_MOUSE_RIGHT_BUTTON_UP, "MOUSE_RIGHT", "up"),
    (RI_MOUSE_MIDDLE_BUTTON_DOWN, "MOUSE_MIDDLE", "down"),
    (RI_MOUSE_MIDDLE_BUTTON_UP, "MOUSE_MIDDLE", "up"),
    (RI_MOUSE_BUTTON_4_DOWN, "MOUSE_X1", "down"),
    (RI_MOUSE_BUTTON_4_UP, "MOUSE_X1", "up"),
    (RI_MOUSE_BUTTON_5_DOWN, "MOUSE_X2", "down"),
    (RI_MOUSE_BUTTON_5_UP, "MOUSE_X2", "up"),
  )
  for flag, button, event in definitions:
    if button_flags & flag:
      events.append({"button": button, "event": event})
  return events


def _parse_devices(raw: str) -> set[str]:
  devices = {part.strip().lower() for part in str(raw).split(",") if part.strip()}
  unknown = devices - {"keyboard", "mouse"}
  if unknown:
    raise ValueError(f"unknown Raw Input devices: {', '.join(sorted(unknown))}")
  if not devices:
    raise ValueError("at least one Raw Input device must be selected")
  return devices


def _vk_to_key_name() -> dict[int, str]:
  keymap = default_recording_keymap()["keys"]
  output: dict[int, str] = {}
  for key, payload in keymap.items():
    output.setdefault(int(payload["vk"]), key)
  return output


def foreground_window_title() -> str:
  hwnd = user32.GetForegroundWindow()
  if not hwnd:
    return ""
  length = user32.GetWindowTextLengthW(hwnd)
  if length <= 0:
    return ""
  buffer = ctypes.create_unicode_buffer(length + 1)
  user32.GetWindowTextW(hwnd, buffer, length + 1)
  return buffer.value


if __name__ == "__main__":
  raise SystemExit(main())
