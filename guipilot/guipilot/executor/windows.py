from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass, field
from typing import Protocol

from guipilot.common.datatypes import GuiControl
from guipilot.controls.safety import NativeActionGuard, SafetyLimits
from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK, WINDOWS_MOUSE_BUTTONS


# 真实输入执行器必须显式传入该短语，防止误触发 SendInput。
REAL_INPUT_ARMING_PHRASE = "I_UNDERSTAND_THIS_SENDS_REAL_INPUT"

# Windows 滚轮一格的标准 delta 值是 120。
WHEEL_DELTA = 120


class InputBackend(Protocol):
  # key_down 发送键盘按下事件。
  def key_down(self, vk: int) -> None:
    ...

  # key_up 发送键盘抬起事件。
  def key_up(self, vk: int) -> None:
    ...

  # mouse_button_down 发送鼠标按钮按下事件。
  def mouse_button_down(self, button: str) -> None:
    ...

  # mouse_button_up 发送鼠标按钮抬起事件。
  def mouse_button_up(self, button: str) -> None:
    ...

  # move_relative 发送相对鼠标移动。
  def move_relative(self, dx: int, dy: int) -> None:
    ...

  # move_absolute 发送归一化绝对坐标移动。
  def move_absolute(self, x_norm: float, y_norm: float) -> None:
    ...

  # wheel 发送水平/垂直滚轮。
  def wheel(self, x_units: int, y_units: int) -> None:
    ...

  # current_x_norm 返回当前鼠标 X 归一化坐标。
  def current_x_norm(self) -> float:
    ...

  # current_y_norm 返回当前鼠标 Y 归一化坐标。
  def current_y_norm(self) -> float:
    ...


@dataclass(frozen=True, slots=True)
class WindowsKeyboardMouseExecutorConfig:
  # allow_real_input 必须为 True 才允许发送真实输入。
  allow_real_input: bool = False

  # arming_phrase 必须等于 REAL_INPUT_ARMING_PHRASE。
  arming_phrase: str = ""

  # sleep_after_control 控制是否按 duration_ms 阻塞等待。
  sleep_after_control: bool = False

  # limits 是真实输入前的安全限制。
  limits: SafetyLimits = field(default_factory=SafetyLimits)


class WindowsKeyboardMouseExecutor:
  def __init__(
    self,
    config: WindowsKeyboardMouseExecutorConfig | None = None,
    *,
    backend: InputBackend | None = None,
  ):
    # 未传配置时使用默认安全配置，默认不会允许真实输入。
    self.config = config or WindowsKeyboardMouseExecutorConfig()

    # 真实输入必须同时满足 allow_real_input 和 arming_phrase。
    if not self.config.allow_real_input or self.config.arming_phrase != REAL_INPUT_ARMING_PHRASE:
      raise RuntimeError("WindowsKeyboardMouseExecutor requires explicit real-input arming")

    # backend 默认是 Win32 SendInput，也允许测试注入 RecordingInputBackend。
    self.backend = backend or WindowsSendInputBackend()

    # guard 对 GuiControl 做安全裁剪和停止判断。
    self.guard = NativeActionGuard(None, self.config.limits)

    # events 保存执行日志，供 GUI/测试 drain。
    self.events: list[str] = []

    # keys_down/mouse_buttons_down 保存当前真实执行器认为保持按下的状态。
    self.keys_down: set[str] = set()
    self.mouse_buttons_down: set[str] = set()

  def execute(self, control: GuiControl) -> None:
    # 所有真实输入先经过 safety guard 裁剪。
    control = self.guard.clamp(control)

    # safety_stop 触发时先释放所有保持态，再记录 STOP。
    if control.safety_stop:
      self._release_all()
      self.events.append("STOP")
      return

    # release_all 是显式释放保持态命令。
    if control.release_all:
      self._release_all()
      return

    # 绝对移动允许只指定一个轴；未指定轴沿用当前归一化坐标。
    if control.abs_x_norm is not None or control.abs_y_norm is not None:
      x_norm = control.abs_x_norm if control.abs_x_norm is not None else self.backend.current_x_norm()
      y_norm = control.abs_y_norm if control.abs_y_norm is not None else self.backend.current_y_norm()
      self.backend.move_absolute(x_norm, y_norm)
      self.events.append(f"MOVE_ABS x={x_norm} y={y_norm} duration={control.duration_ms}ms")

    # 相对移动直接发送 dx/dy。
    if control.mouse_dx or control.mouse_dy:
      self.backend.move_relative(control.mouse_dx, control.mouse_dy)
      self.events.append(f"MOVE dx={control.mouse_dx} dy={control.mouse_dy} duration={control.duration_ms}ms")

    # 滚轮动作按单位格发送。
    if control.scroll_x or control.scroll_y:
      self.backend.wheel(control.scroll_x, control.scroll_y)
      self.events.append(f"SCROLL x={control.scroll_x} y={control.scroll_y}")

    # 状态型键盘和鼠标按钮先同步到目标保持态。
    self._sync_keys(control.keys_down)
    self._sync_mouse_buttons(control.mouse_buttons_down)

    # keys 是一次性点击键，不进入保持态。
    for key in control.keys:
      self._tap_key(key)

    # click 字段是一次性鼠标点击，不进入保持态。
    if control.left_click:
      self._click("left")
    if control.right_click:
      self._click("right")
    if control.middle_click:
      self._click("middle")

    # 某些真实动作需要模拟持续时间时，在执行后 sleep。
    if self.config.sleep_after_control and control.duration_ms > 0:
      time.sleep(control.duration_ms / 1000.0)

  def drain(self) -> list[str]:
    # 返回并清空本轮执行事件。
    events, self.events = self.events, []
    return events

  def _sync_keys(self, desired_keys: list[str]) -> None:
    # desired 是目标保持按下的键集合。
    desired = set(desired_keys)

    # 需要新增保持的键发送 key_down。
    for key in sorted(desired - self.keys_down):
      vk = _vk_for_gui_key(key)
      self.backend.key_down(vk)
      self.events.append(f"KEY_DOWN {key}")

    # 不再保持的键发送 key_up。
    for key in sorted(self.keys_down - desired):
      vk = _vk_for_gui_key(key)
      self.backend.key_up(vk)
      self.events.append(f"KEY_UP {key}")

    # 更新执行器内部保持态。
    self.keys_down = desired

  def _sync_mouse_buttons(self, desired_buttons: list[str]) -> None:
    # desired 是目标保持按下的鼠标按钮集合。
    desired = set(desired_buttons)

    # 新增按钮发送 mouse_button_down。
    for button in sorted(desired - self.mouse_buttons_down):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_down(button)
      self.events.append(f"MOUSE_DOWN {button}")

    # 释放按钮发送 mouse_button_up。
    for button in sorted(self.mouse_buttons_down - desired):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_up(button)
      self.events.append(f"MOUSE_UP {button}")

    # 更新执行器内部鼠标保持态。
    self.mouse_buttons_down = desired

  def _release_all(self) -> None:
    # 释放所有保持的键盘按键。
    for key in sorted(self.keys_down):
      self.backend.key_up(_vk_for_gui_key(key))
      self.events.append(f"KEY_UP {key}")

    # 释放所有保持的鼠标按钮。
    for button in sorted(self.mouse_buttons_down):
      button = _validate_mouse_button(button)
      self.backend.mouse_button_up(button)
      self.events.append(f"MOUSE_UP {button}")

    # 清空保持态并记录 RELEASE_ALL。
    self.keys_down.clear()
    self.mouse_buttons_down.clear()
    self.events.append("RELEASE_ALL")

  def _tap_key(self, key: str) -> None:
    # 一次性按键由 down/up 组成。
    vk = _vk_for_gui_key(key)
    self.backend.key_down(vk)
    self.backend.key_up(vk)
    self.events.append(f"KEY {key}")

  def _click(self, button: str) -> None:
    # 一次性点击由 button down/up 组成。
    button = _validate_mouse_button(button)
    self.backend.mouse_button_down(button)
    self.backend.mouse_button_up(button)
    self.events.append(f"CLICK {button}")


class WindowsSendInputBackend:
  def __init__(self):
    # SendInput 只支持 Windows。
    if sys.platform != "win32":
      raise OSError("WindowsSendInputBackend is only available on Windows")

    # user32 提供 SendInput、GetCursorPos、GetSystemMetrics。
    self.user32 = ctypes.WinDLL("user32", use_last_error=True)

    # _configure 定义 Win32 输入结构和常量。
    self._configure()

  def key_down(self, vk: int) -> None:
    # 发送键盘按下。
    self._send_keyboard(vk, key_up=False)

  def key_up(self, vk: int) -> None:
    # 发送键盘抬起。
    self._send_keyboard(vk, key_up=True)

  def mouse_button_down(self, button: str) -> None:
    # 按钮名先转 Win32 mouse flag 和 mouseData。
    flags, data = self._button_event(button, down=True)
    self._send_mouse(0, 0, flags, data)

  def mouse_button_up(self, button: str) -> None:
    # 按钮名先转 Win32 mouse flag 和 mouseData。
    flags, data = self._button_event(button, down=False)
    self._send_mouse(0, 0, flags, data)

  def move_relative(self, dx: int, dy: int) -> None:
    # 相对移动只需要 MOUSEEVENTF_MOVE。
    self._send_mouse(dx, dy, self.MOUSEEVENTF_MOVE, 0)

  def move_absolute(self, x_norm: float, y_norm: float) -> None:
    # Win32 绝对坐标使用 0..65535 范围，先把归一化坐标裁剪再转换。
    dx = int(max(0.0, min(1.0, x_norm)) * 65535)
    dy = int(max(0.0, min(1.0, y_norm)) * 65535)

    # VIRTUALDESK 表示坐标基于整个虚拟桌面，而不是主显示器。
    flags = self.MOUSEEVENTF_MOVE | self.MOUSEEVENTF_ABSOLUTE | self.MOUSEEVENTF_VIRTUALDESK
    self._send_mouse(dx, dy, flags, 0)

  def wheel(self, x_units: int, y_units: int) -> None:
    # 垂直滚轮使用 MOUSEEVENTF_WHEEL。
    if y_units:
      self._send_mouse(0, 0, self.MOUSEEVENTF_WHEEL, int(y_units) * WHEEL_DELTA)

    # 水平滚轮使用 MOUSEEVENTF_HWHEEL。
    if x_units:
      self._send_mouse(0, 0, self.MOUSEEVENTF_HWHEEL, int(x_units) * WHEEL_DELTA)

  def current_x_norm(self) -> float:
    # 读取当前光标 x，并按虚拟桌面宽度归一化。
    x, _ = self._cursor_pos()
    left = self.user32.GetSystemMetrics(76)
    width = max(1, self.user32.GetSystemMetrics(78) - 1)
    return (x - left) / width

  def current_y_norm(self) -> float:
    # 读取当前光标 y，并按虚拟桌面高度归一化。
    _, y = self._cursor_pos()
    top = self.user32.GetSystemMetrics(77)
    height = max(1, self.user32.GetSystemMetrics(79) - 1)
    return (y - top) / height

  def _configure(self) -> None:
    # INPUT_* 和 *_EVENTF_* 常量来自 Win32 SendInput。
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
      # MOUSEINPUT 是 SendInput 鼠标事件结构。
      _fields_ = (
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
      )

    class KEYBDINPUT(ctypes.Structure):
      # KEYBDINPUT 是 SendInput 键盘事件结构。
      _fields_ = (
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
      )

    class INPUT_UNION(ctypes.Union):
      # INPUT union 根据 type 解释为鼠标或键盘输入。
      _fields_ = (("mi", MOUSEINPUT), ("ki", KEYBDINPUT))

    class INPUT(ctypes.Structure):
      # INPUT 是 SendInput 接收的顶层结构。
      _fields_ = (("type", ctypes.c_ulong), ("union", INPUT_UNION))

    class POINT(ctypes.Structure):
      # POINT 是 GetCursorPos 输出结构。
      _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))

    # 保存 ctypes 类型，后续发送事件时直接实例化。
    self.INPUT = INPUT
    self.POINT = POINT

  def _send_keyboard(self, vk: int, *, key_up: bool) -> None:
    # key_up=True 时附加 KEYEVENTF_KEYUP flag。
    flags = self.KEYEVENTF_KEYUP if key_up else 0

    # 构造 keyboard INPUT。
    item = self.INPUT(type=self.INPUT_KEYBOARD)
    item.union.ki = item.union.ki.__class__(int(vk), 0, flags, 0, None)
    self._send_input(item)

  def _send_mouse(self, dx: int, dy: int, flags: int, mouse_data: int) -> None:
    # 构造 mouse INPUT。
    item = self.INPUT(type=self.INPUT_MOUSE)
    item.union.mi = item.union.mi.__class__(int(dx), int(dy), int(mouse_data), int(flags), 0, None)
    self._send_input(item)

  def _send_input(self, item) -> None:
    # SendInput 返回成功插入的 INPUT 数量；本函数每次只发送一个。
    count = self.user32.SendInput(1, ctypes.byref(item), ctypes.sizeof(item))
    if count != 1:
      raise ctypes.WinError(ctypes.get_last_error())

  def _cursor_pos(self) -> tuple[int, int]:
    # GetCursorPos 读取当前屏幕坐标。
    point = self.POINT()
    if not self.user32.GetCursorPos(ctypes.byref(point)):
      raise ctypes.WinError(ctypes.get_last_error())
    return int(point.x), int(point.y)

  def _button_event(self, button: str, *, down: bool) -> tuple[int, int]:
    # 普通三键不需要 mouseData。
    if button == "left":
      return (self.MOUSEEVENTF_LEFTDOWN if down else self.MOUSEEVENTF_LEFTUP), 0
    if button == "right":
      return (self.MOUSEEVENTF_RIGHTDOWN if down else self.MOUSEEVENTF_RIGHTUP), 0
    if button == "middle":
      return (self.MOUSEEVENTF_MIDDLEDOWN if down else self.MOUSEEVENTF_MIDDLEUP), 0

    # X1/X2 使用相同 flag，通过 mouseData 区分按钮。
    if button == "x1":
      return (self.MOUSEEVENTF_XDOWN if down else self.MOUSEEVENTF_XUP), self.XBUTTON1
    if button == "x2":
      return (self.MOUSEEVENTF_XDOWN if down else self.MOUSEEVENTF_XUP), self.XBUTTON2

    # 未知按钮直接报错，禁止发送不可解释的输入。
    raise ValueError(f"Unsupported mouse button: {button}")


def _vk_for_gui_key(key: str) -> int:
  try:
    # GUI key 名称必须存在于 Windows VK 映射表。
    return GUI_KEY_WINDOWS_VK[key]
  except KeyError as exc:
    raise ValueError(f"No Windows VK mapping for GUI key: {key}") from exc


def _validate_mouse_button(button: str) -> str:
  try:
    # 鼠标按钮名称必须是执行器支持的稳定名称。
    return WINDOWS_MOUSE_BUTTONS[button]
  except KeyError as exc:
    raise ValueError(f"Unsupported mouse button: {button}") from exc
