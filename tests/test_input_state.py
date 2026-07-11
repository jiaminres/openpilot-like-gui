import ctypes

import threading

from guipilot.actions import GuiActionTokenController
from guipilot.capture import (
  GuiInputSnapshot,
  WindowsInputStatePoller,
  gui_action_tokens_from_input_snapshots,
  nearest_dt_token_id,
)
import guipilot.capture.input_state as input_state_module
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.models.gui_tokens import gui_token_id


def test_input_snapshots_encode_noop_action():
  previous = GuiInputSnapshot(timestamp_s=1.0, cursor_x=10, cursor_y=20)
  current = GuiInputSnapshot(timestamp_s=1.05, cursor_x=10, cursor_y=20)

  token_ids = gui_action_tokens_from_input_snapshots(previous, current)

  assert token_ids == (
    gui_token_id(4),
    gui_token_id(4373),
    gui_token_id(5),
  )


def test_input_snapshots_encode_relative_move_and_held_inputs():
  previous = GuiInputSnapshot(timestamp_s=1.0, cursor_x=100, cursor_y=200)
  current = GuiInputSnapshot(
    timestamp_s=1.05,
    cursor_x=112,
    cursor_y=197,
    keys_down=("gui_key_000", "gui_key_054"),
    mouse_buttons_down=("left",),
  )

  token_ids = gui_action_tokens_from_input_snapshots(previous, current, dt_ms=50)
  plan = GuiActionTokenController().plan_tokens(token_ids)
  control = plan.controls[0]

  assert control.mouse_dx == 12
  assert control.mouse_dy == -3
  assert control.keys_down == ["gui_key_000", "gui_key_054"]
  assert control.mouse_buttons_down == ["left"]

  executor = DryRunKeyboardMouseExecutor()
  executor.execute(control)
  assert executor.drain() == [
    "MOVE dx=12 dy=-3 duration=50ms",
    "KEY_DOWN gui_key_000",
    "KEY_DOWN gui_key_054",
    "MOUSE_DOWN left",
  ]


def test_input_snapshots_encode_idle_held_inputs_without_motion():
  previous = GuiInputSnapshot(timestamp_s=1.0, cursor_x=100, cursor_y=200)
  current = GuiInputSnapshot(timestamp_s=1.05, cursor_x=100, cursor_y=200, keys_down=("gui_key_001",))

  token_ids = gui_action_tokens_from_input_snapshots(previous, current, dt_ms=50)
  plan = GuiActionTokenController().plan_tokens(token_ids)
  control = plan.controls[0]

  assert control.mouse_dx == 0
  assert control.mouse_dy == 0
  assert control.keys_down == ["gui_key_001"]


def test_nearest_dt_token_id_uses_closest_bucket():
  assert nearest_dt_token_id(49) == gui_token_id(4373)
  assert nearest_dt_token_id(120) == gui_token_id(4375)


def test_windows_input_state_poller_uses_backend_maps():
  backend = FakeInputBackend(keys_down={65, 1}, cursor=(7, 9))
  poller = WindowsInputStatePoller(
    backend=backend,
    key_vk_map={"gui_key_000": 65, "gui_key_001": 66},
    mouse_button_vk_map={"left": 1, "right": 2},
  )

  snapshot = poller.snapshot(timestamp_s=12.5)

  assert snapshot.timestamp_s == 12.5
  assert snapshot.cursor_x == 7
  assert snapshot.cursor_y == 9
  assert snapshot.keys_down == ("gui_key_000",)
  assert snapshot.mouse_buttons_down == ("left",)


def test_raw_input_dispatch_accepts_keyboard_buffer_smaller_than_mouse_union():
  header = input_state_module._RAWINPUTHEADER()
  header.dwType = input_state_module._RIM_TYPEKEYBOARD
  header.dwSize = ctypes.sizeof(input_state_module._RAWINPUTHEADER) + ctypes.sizeof(input_state_module._RAWKEYBOARD)
  keyboard = input_state_module._RAWKEYBOARD()
  keyboard.VKey = 65
  keyboard.Flags = 0
  keyboard.Message = input_state_module._WM_KEYDOWN
  payload = bytes(header) + bytes(keyboard)
  assert len(payload) < ctypes.sizeof(input_state_module._RAWINPUT)

  events = []

  input_state_module._dispatch_raw_input(
    FakeRawInputUser32(payload),
    123,
    on_keyboard=lambda **event: events.append(("keyboard", event)),
    on_mouse=lambda **event: events.append(("mouse", event)),
  )

  assert events == [("keyboard", {"vkey": 65, "flags": 0, "message": input_state_module._WM_KEYDOWN})]


def test_raw_input_poller_accumulates_high_resolution_wheel_remainders():
  # 绕过 Windows 窗口线程，只构造 _on_raw_mouse/snapshot 所需的状态。
  poller = input_state_module.WindowsRawInputStatePoller.__new__(
    input_state_module.WindowsRawInputStatePoller
  )
  poller.cursor_backend = FakeInputBackend(keys_down=set(), cursor=(7, 9))
  poller.key_by_vk = {}
  poller.keys_down = set()
  poller.mouse_buttons_down = set()
  poller.wheel_raw_delta_x = 0
  poller.wheel_raw_delta_y = 0
  poller.last_mouse_press_cursor = None
  poller.last_mouse_press_buttons = ()
  poller.last_mouse_press_event_count = 0
  poller.event_count = 0
  poller.keyboard_event_count = 0
  poller.mouse_event_count = 0
  poller._error = None
  poller._lock = threading.Lock()

  vertical_outputs = []
  for index in range(4):
    poller._on_raw_mouse(
      dx=0,
      dy=0,
      button_flags=input_state_module._RI_MOUSE_WHEEL,
      button_data=30,
    )
    vertical_outputs.append(poller.snapshot(timestamp_s=float(index)).wheel_delta_y)

  assert vertical_outputs == [0, 0, 0, 1]
  assert poller.wheel_raw_delta_y == 0

  # 负方向同样保留有符号余数，不能被 Python 负数整除规则提前变成 -1。
  negative_outputs = []
  for index in range(4):
    poller._on_raw_mouse(
      dx=0,
      dy=0,
      button_flags=input_state_module._RI_MOUSE_WHEEL,
      button_data=-30,
    )
    negative_outputs.append(poller.snapshot(timestamp_s=10.0 + index).wheel_delta_y)

  assert negative_outputs == [0, 0, 0, -1]
  assert poller.wheel_raw_delta_y == 0


class FakeInputBackend:
  def __init__(self, *, keys_down, cursor):
    self.keys_down = set(keys_down)
    self.cursor = cursor

  def key_is_down(self, vk: int) -> bool:
    return int(vk) in self.keys_down

  def cursor_pos(self) -> tuple[int, int]:
    return self.cursor


class FakeRawInputUser32:
  def __init__(self, payload: bytes):
    self.payload = payload

  def GetRawInputData(self, _lparam, _command, target, size_ptr, _header_size):
    size_ptr._obj.value = len(self.payload)
    if target:
      ctypes.memmove(target, self.payload, len(self.payload))
    return len(self.payload)
