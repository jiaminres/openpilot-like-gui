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


# Windows 鼠标按钮名称到 Virtual-Key code 的映射，用于 GetAsyncKeyState 轮询路径。
WINDOWS_MOUSE_BUTTON_VK: dict[str, int] = {
  "left": 0x01,
  "right": 0x02,
  "middle": 0x04,
  "x1": 0x05,
  "x2": 0x06,
}

# Raw Input 鼠标按钮输出使用 MOUSE_* 名称，这里定义稳定排序顺序。
RAW_INPUT_MOUSE_BUTTON_ORDER = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")

# 以下常量来自 Win32 消息、Raw Input 和窗口创建 API。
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

# MOUSE_BUTTON_TOKEN_OFFSET 是鼠标按钮 GUI token 在扩展词表中的 offset。
MOUSE_BUTTON_TOKEN_OFFSET: dict[str, int] = {
  "left": 164,
  "right": 165,
  "middle": 166,
  "x1": 167,
  "x2": 168,
}

# DT_TOKEN_BY_MS 是动作 step 里的时间间隔 token 离散表。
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
  # key_is_down 查询某个 Windows VK 当前是否处于按下状态。
  def key_is_down(self, vk: int) -> bool:
    ...

  # cursor_pos 返回当前屏幕鼠标坐标。
  def cursor_pos(self) -> tuple[int, int]:
    ...


@dataclass(frozen=True, slots=True)
class GuiInputSnapshot:
  # timestamp_s 是采样时间，使用秒为单位的单调时间。
  timestamp_s: float

  # cursor_x/cursor_y 是屏幕坐标系中的鼠标位置。
  cursor_x: int
  cursor_y: int

  # keys_down 是当前保持按下的 GUI 键名集合。
  keys_down: tuple[str, ...] = ()

  # mouse_buttons_down 是当前保持按下的鼠标按钮集合。
  mouse_buttons_down: tuple[str, ...] = ()

  # wheel_delta_x/y 是两次 snapshot 之间累计的滚轮增量。
  wheel_delta_x: int = 0
  wheel_delta_y: int = 0


class WindowsAsyncInputStateBackend:
  def __init__(self):
    # GetAsyncKeyState/GetCursorPos 只在 Windows 可用。
    if sys.platform != "win32":
      raise OSError("WindowsAsyncInputStateBackend is only available on Windows")

    # user32 提供键鼠状态查询 API。
    self.user32 = ctypes.WinDLL("user32", use_last_error=True)

    class POINT(ctypes.Structure):
      # POINT 是 Win32 GetCursorPos 输出结构。
      _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))

    # 保存 POINT 类型，cursor_pos 每次创建实例接收坐标。
    self.POINT = POINT

  def key_is_down(self, vk: int) -> bool:
    # 最高位 0x8000 表示该 VK 当前处于按下状态。
    return bool(self.user32.GetAsyncKeyState(int(vk)) & 0x8000)

  def cursor_pos(self) -> tuple[int, int]:
    # GetCursorPos 写入 POINT 结构。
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
    # backend 默认使用 Windows async API，也允许测试注入假 backend。
    self.backend = backend or WindowsAsyncInputStateBackend()

    # key_vk_map/mouse_button_vk_map 复制为 dict，避免外部后续修改影响 poller。
    self.key_vk_map = dict(key_vk_map or GUI_KEY_WINDOWS_VK)
    self.mouse_button_vk_map = dict(mouse_button_vk_map or WINDOWS_MOUSE_BUTTON_VK)

  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    # 先读取当前鼠标坐标。
    x, y = self.backend.cursor_pos()

    # 按 key 名排序后轮询，输出稳定顺序。
    keys_down = tuple(key for key, vk in sorted(self.key_vk_map.items()) if self.backend.key_is_down(vk))

    # 鼠标按钮按映射定义顺序轮询。
    mouse_buttons = tuple(
      button for button, vk in self.mouse_button_vk_map.items() if self.backend.key_is_down(vk)
    )

    # 未显式传 timestamp 时使用 perf_counter，适合计算两帧 dt。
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
    # Raw Input 消息循环也只支持 Windows。
    if sys.platform != "win32":
      raise OSError("WindowsRawInputStatePoller is only available on Windows")

    # cursor_backend 仍使用 GetCursorPos，Raw Input 本身只提供相对移动和按钮事件。
    self.cursor_backend = cursor_backend or WindowsAsyncInputStateBackend()

    # key_by_vk 是规范化后的 VK -> gui_key 映射。
    self.key_by_vk = _raw_input_key_by_vk(key_vk_map)

    # keys_down/mouse_buttons_down 保存 Raw Input 线程维护的保持态。
    self.keys_down: set[str] = set()
    self.mouse_buttons_down: set[str] = set()

    # wheel_delta_x/y 累计两个 snapshot 之间的滚轮增量，snapshot 后清零。
    self.wheel_delta_x = 0
    self.wheel_delta_y = 0

    # last_mouse_press_cursor 用于修正点击瞬间坐标，避免下一次轮询晚到导致标注位置偏移。
    self.last_mouse_press_cursor: tuple[int, int] | None = None
    self.last_mouse_press_buttons: tuple[str, ...] = ()
    self.last_mouse_press_event_count = 0

    # event_count 系列用于调试 Raw Input 是否持续收到键鼠事件。
    self.event_count = 0
    self.keyboard_event_count = 0
    self.mouse_event_count = 0

    # visible_window=True 时显示 Raw Input hidden window，便于调试消息接收。
    self.visible_window = bool(visible_window)

    # _lock 保护 Raw Input 线程和 snapshot 调用之间的共享状态。
    self._lock = threading.Lock()

    # _stop_event 通知两个消息线程退出。
    self._stop_event = threading.Event()

    # _error 保存消息线程异常，snapshot 时向主线程报告。
    self._error: BaseException | None = None

    # 键盘和鼠标各一个 ready event，确保注册 Raw Input 后再返回。
    self._ready_events = [threading.Event(), threading.Event()]

    # 键盘、鼠标拆成两个消息线程，降低单个 Raw Input 注册失效导致全量输入丢失的风险。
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

    # 启动 Raw Input 消息线程。
    for thread in self._threads:
      thread.start()

    # 等待两个线程都完成窗口创建和设备注册。
    for ready_event in self._ready_events:
      if not ready_event.wait(timeout=2.0):
        raise RuntimeError("Windows Raw Input thread did not become ready")

    # 初始化阶段的线程异常在这里同步抛给调用方。
    if self._error is not None:
      raise RuntimeError("Windows Raw Input initialization failed") from self._error

  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    # 如果后台线程已经失败，先中止本次采样。
    self._raise_if_failed()

    # Raw Input 鼠标移动是相对量，因此当前绝对坐标仍从 cursor_backend 读取。
    x, y = self.cursor_backend.cursor_pos()
    with self._lock:
      # 若最近收到鼠标按下事件，优先返回按下瞬间坐标，修正单帧标注的点击位置。
      if self.last_mouse_press_cursor is not None:
        x, y = self.last_mouse_press_cursor
        self.last_mouse_press_cursor = None
        self.last_mouse_press_buttons = ()

      # 输出排序后的保持态，保证 token 序列稳定。
      keys_down = tuple(sorted(self.keys_down))
      mouse_buttons_down = tuple(sorted(self.mouse_buttons_down, key=_mouse_button_sort_key))

      # 取出并清零滚轮累计值，使每个 snapshot 只消费一次滚轮事件。
      wheel_delta_x = int(self.wheel_delta_x)
      wheel_delta_y = int(self.wheel_delta_y)
      self.wheel_delta_x = 0
      self.wheel_delta_y = 0

    # 返回当前输入快照。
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
    # 通知消息线程退出。
    self._stop_event.set()

    # join 使用超时，避免 Windows 消息循环异常时阻塞关闭流程。
    for thread in self._threads:
      thread.join(timeout=2.0)

  def _raise_if_failed(self) -> None:
    # 后台线程异常延迟到主线程 snapshot 时抛出。
    if self._error is not None:
      raise RuntimeError("Windows Raw Input poller failed") from self._error

  def _message_thread(self, *, devices: tuple[str, ...], ready_event: threading.Event) -> None:
    try:
      # 每个消息线程创建自己的窗口并注册指定 Raw Input 设备。
      _run_raw_input_message_loop(
        stop_event=self._stop_event,
        ready_event=ready_event,
        devices=devices,
        visible_window=self.visible_window,
        on_keyboard=self._on_raw_keyboard,
        on_mouse=self._on_raw_mouse,
      )
    except BaseException as exc:
      # 保存异常并释放 ready_event，避免主线程一直等待。
      self._error = exc
      ready_event.set()

  def _on_raw_keyboard(self, *, vkey: int, flags: int, message: int) -> None:
    # 根据 Raw Input flags/message 归一化为 down/up。
    event = _raw_keyboard_event_type(flags=flags, message=message)
    if event is None:
      return

    # 左右 Ctrl/Shift/Alt 会被合并为同一个 GUI key。
    key = self.key_by_vk.get(_normalize_raw_keyboard_vk(vkey))
    if key is None:
      return

    # 更新键盘保持态和调试计数。
    with self._lock:
      if event == "down":
        self.keys_down.add(key)
      else:
        self.keys_down.discard(key)
      self.event_count += 1
      self.keyboard_event_count += 1

  def _on_raw_mouse(self, *, dx: int, dy: int, button_flags: int, button_data: int) -> None:
    # button_flags 同时携带按钮事件和滚轮事件。
    button_events = _raw_mouse_button_events(button_flags)

    # Windows 滚轮标准单位是 120，这里转为离散格数。
    wheel_delta_y = int(round(button_data / 120)) if button_flags & _RI_MOUSE_WHEEL else 0
    wheel_delta_x = int(round(button_data / 120)) if button_flags & _RI_MOUSE_HWHEEL else 0

    # pressed_buttons 只关心 down 事件，用于记录点击瞬间坐标。
    pressed_buttons = tuple(button for button, event in button_events if event == "down")
    press_cursor: tuple[int, int] | None = None
    if pressed_buttons:
      try:
        # 按下瞬间立刻读取光标位置，比下一次 snapshot 再读更接近真实点击点。
        press_cursor = self.cursor_backend.cursor_pos()
      except Exception:
        # 坐标读取失败时不影响按钮状态更新。
        press_cursor = None

    # 更新鼠标保持态、滚轮累计值和调试计数。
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
  # RAWINPUTDEVICE 对应 Win32 RegisterRawInputDevices 的设备注册结构。
  _fields_ = (
    ("usUsagePage", ctypes.wintypes.USHORT),
    ("usUsage", ctypes.wintypes.USHORT),
    ("dwFlags", ctypes.wintypes.DWORD),
    ("hwndTarget", ctypes.wintypes.HWND),
  )


class _RAWINPUTHEADER(ctypes.Structure):
  # RAWINPUTHEADER 是每个 Raw Input 数据包的通用头。
  _fields_ = (
    ("dwType", ctypes.wintypes.DWORD),
    ("dwSize", ctypes.wintypes.DWORD),
    ("hDevice", ctypes.wintypes.HANDLE),
    ("wParam", ctypes.wintypes.WPARAM),
  )


class _RAWKEYBOARD(ctypes.Structure):
  # RAWKEYBOARD 是键盘 Raw Input payload。
  _fields_ = (
    ("MakeCode", ctypes.wintypes.USHORT),
    ("Flags", ctypes.wintypes.USHORT),
    ("Reserved", ctypes.wintypes.USHORT),
    ("VKey", ctypes.wintypes.USHORT),
    ("Message", ctypes.wintypes.UINT),
    ("ExtraInformation", ctypes.wintypes.ULONG),
  )


class _RAWMOUSEBUTTONS(ctypes.Structure):
  # RAWMOUSE 中的按钮 flags/data 组合字段。
  _fields_ = (
    ("usButtonFlags", ctypes.wintypes.USHORT),
    ("usButtonData", ctypes.wintypes.USHORT),
  )


class _RAWMOUSEUNION(ctypes.Union):
  # Windows RAWMOUSE 把按钮数据放在 union 中，这里暴露按字段访问的视图。
  _fields_ = (
    ("ulButtons", ctypes.wintypes.ULONG),
    ("button_data", _RAWMOUSEBUTTONS),
  )


class _RAWMOUSE(ctypes.Structure):
  # RAWMOUSE 是鼠标 Raw Input payload，包含相对移动和按钮/滚轮信息。
  _fields_ = (
    ("usFlags", ctypes.wintypes.USHORT),
    ("buttons", _RAWMOUSEUNION),
    ("ulRawButtons", ctypes.wintypes.ULONG),
    ("lLastX", ctypes.c_long),
    ("lLastY", ctypes.c_long),
    ("ulExtraInformation", ctypes.wintypes.ULONG),
  )


class _RAWINPUTDATA(ctypes.Union):
  # RAWINPUTDATA 根据 header.dwType 解释为 mouse 或 keyboard。
  _fields_ = (("mouse", _RAWMOUSE), ("keyboard", _RAWKEYBOARD))


class _RAWINPUT(ctypes.Structure):
  # RAWINPUT 是 header + union payload 的完整 Raw Input 包。
  _fields_ = (("header", _RAWINPUTHEADER), ("data", _RAWINPUTDATA))


class _MSG(ctypes.Structure):
  # MSG 是 Win32 消息循环使用的消息结构。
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
  # user32 负责窗口、消息和 Raw Input API；kernel32 用于获取当前模块句柄。
  user32 = ctypes.WinDLL("user32", use_last_error=True)
  kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

  # WndProc 返回 LRESULT，ctypes.c_ssize_t 与指针宽度一致。
  lresult = ctypes.c_ssize_t

  # wndproc_type 定义窗口过程回调签名。
  wndproc_type = ctypes.WINFUNCTYPE(
    lresult,
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
  )

  # 不同 Python/Windows 版本的 wintypes 可能缺少部分别名，缺失时回退到 HANDLE。
  hinstance_type = getattr(ctypes.wintypes, "HINSTANCE", ctypes.wintypes.HANDLE)
  hmodule_type = getattr(ctypes.wintypes, "HMODULE", ctypes.wintypes.HANDLE)
  hicon_type = getattr(ctypes.wintypes, "HICON", ctypes.wintypes.HANDLE)
  hcursor_type = getattr(ctypes.wintypes, "HCURSOR", ctypes.wintypes.HANDLE)
  hbrush_type = getattr(ctypes.wintypes, "HBRUSH", ctypes.wintypes.HANDLE)
  hmenu_type = getattr(ctypes.wintypes, "HMENU", ctypes.wintypes.HANDLE)

  class WNDCLASSW(ctypes.Structure):
    # WNDCLASSW 是注册 hidden window class 的结构。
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

  # 下面显式声明 Win32 函数签名，避免 ctypes 默认 int 截断句柄。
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
    # WM_INPUT 到达时读取 Raw Input 数据并分发给键盘/鼠标回调。
    if msg == _WM_INPUT:
      _dispatch_raw_input(user32, lparam, on_keyboard=on_keyboard, on_mouse=on_mouse)
      return 0
    # 其它消息交给系统默认窗口过程。
    return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

  # 必须保存 wndproc_ref 引用，否则 Python 回调可能被 GC。
  wndproc_ref = wndproc_type(wndproc)

  # hinstance 是当前进程模块句柄，用于注册窗口类。
  hinstance = kernel32.GetModuleHandleW(None)

  # class_name 带时间戳，避免多 poller 测试时窗口类名冲突。
  class_name = f"GuiPilotRawInputPoller{int(time.time() * 1000)}"

  # 注册窗口类，只设置窗口过程和 class name。
  wndclass = WNDCLASSW()
  wndclass.lpfnWndProc = wndproc_ref
  wndclass.hInstance = hinstance
  wndclass.lpszClassName = class_name
  if not user32.RegisterClassW(ctypes.byref(wndclass)):
    raise ctypes.WinError(ctypes.get_last_error())

  # 创建 hidden window；Raw Input 的 INPUTSINK 需要一个 hwnd 接收消息。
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

  # visible_window 仅用于调试 Raw Input 消息接收。
  if visible_window:
    user32.ShowWindow(hwnd, _SW_SHOWNORMAL)
    user32.UpdateWindow(hwnd)

  # 注册键盘/鼠标 Raw Input 设备后通知主线程 ready。
  _register_raw_input_devices(user32, hwnd, devices=devices)
  ready_event.set()
  try:
    # 消息循环持续 pump WM_INPUT，直到 stop_event 被设置。
    msg = _MSG()
    while not stop_event.is_set():
      while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))
      # 轻微 sleep 避免空转占满 CPU。
      time.sleep(0.001)
  finally:
    # 线程退出时注销 Raw Input 设备并销毁窗口。
    _unregister_raw_input_devices(user32, devices=devices)
    user32.DestroyWindow(hwnd)


def _register_raw_input_devices(user32, hwnd: int, *, devices: tuple[str, ...]) -> None:
  # requested 保存需要注册到当前 hwnd 的 Raw Input 设备。
  requested = []
  if "mouse" in devices:
    # usage page 0x01 / usage 0x02 表示鼠标。
    requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_INPUTSINK, hwnd))
  if "keyboard" in devices:
    # usage page 0x01 / usage 0x06 表示键盘。
    requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_INPUTSINK, hwnd))
  if not requested:
    raise ValueError("at least one Raw Input device must be registered")

  # Win32 API 需要连续数组传入。
  array_type = _RAWINPUTDEVICE * len(requested)
  rids = array_type(*requested)
  ok = user32.RegisterRawInputDevices(rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE))
  if not ok:
    raise ctypes.WinError(ctypes.get_last_error())


def _unregister_raw_input_devices(user32, *, devices: tuple[str, ...]) -> None:
  # RIDEV_REMOVE 注销 Raw Input 设备，hwndTarget 必须为 None。
  requested = []
  if "mouse" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x02, _RIDEV_REMOVE, None))
  if "keyboard" in devices:
    requested.append(_RAWINPUTDEVICE(0x01, 0x06, _RIDEV_REMOVE, None))
  if requested:
    # 注销失败时不抛出，避免 close/finally 阶段掩盖原始异常。
    array_type = _RAWINPUTDEVICE * len(requested)
    rids = array_type(*requested)
    user32.RegisterRawInputDevices(rids, len(requested), ctypes.sizeof(_RAWINPUTDEVICE))


def _dispatch_raw_input(user32, lparam: int, *, on_keyboard, on_mouse) -> None:
  # 第一次 GetRawInputData 只查询本次 Raw Input 包大小。
  size = ctypes.wintypes.UINT(0)
  header_size = ctypes.sizeof(_RAWINPUTHEADER)
  result = user32.GetRawInputData(lparam, _RID_INPUT, None, ctypes.byref(size), header_size)
  if result == ctypes.wintypes.UINT(-1).value or size.value <= 0:
    return

  # 按查询到的 size 分配字节 buffer，再读取完整 payload。
  buffer = (ctypes.c_byte * size.value)()
  result = user32.GetRawInputData(lparam, _RID_INPUT, ctypes.byref(buffer), ctypes.byref(size), header_size)
  if result == ctypes.wintypes.UINT(-1).value:
    return

  # 先解析 header，根据 dwType 决定 payload 结构。
  header = _RAWINPUTHEADER.from_buffer_copy(buffer)
  data_offset = ctypes.sizeof(_RAWINPUTHEADER)
  if header.dwType == _RIM_TYPEKEYBOARD:
    # 防御性检查，避免短包导致 from_buffer_copy 越界。
    if size.value < data_offset + ctypes.sizeof(_RAWKEYBOARD):
      return
    keyboard = _RAWKEYBOARD.from_buffer_copy(buffer, data_offset)
    on_keyboard(vkey=int(keyboard.VKey), flags=int(keyboard.Flags), message=int(keyboard.Message))
  elif header.dwType == _RIM_TYPEMOUSE:
    # 防御性检查，避免短包导致 from_buffer_copy 越界。
    if size.value < data_offset + ctypes.sizeof(_RAWMOUSE):
      return
    mouse = _RAWMOUSE.from_buffer_copy(buffer, data_offset)
    # usButtonData 是 unsigned short，滚轮需要按 signed short 解释。
    on_mouse(
      dx=int(mouse.lLastX),
      dy=int(mouse.lLastY),
      button_flags=int(mouse.buttons.button_data.usButtonFlags),
      button_data=ctypes.c_short(int(mouse.buttons.button_data.usButtonData)).value,
    )


def _raw_keyboard_event_type(*, flags: int, message: int) -> str | None:
  # break flag 或 keyup 消息统一为 up。
  if flags & _RI_KEY_BREAK or message in (_WM_KEYUP, _WM_SYSKEYUP):
    return "up"
  # keydown/syskeydown 消息统一为 down。
  if message in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
    return "down"
  # 其它键盘消息不参与保持态。
  return None


def _raw_input_key_by_vk(key_vk_map: Mapping[str, int] | None) -> dict[int, str]:
  # 默认从录制 keymap 读取完整按键映射，避免 capture 与 executor 使用不同命名。
  if key_vk_map is None:
    from guipilot.capture.session_recording import default_recording_keymap

    key_vk_map = {key: int(payload["vk"]) for key, payload in default_recording_keymap()["keys"].items()}

  # output 使用 setdefault，遇到左右修饰键合并时保留第一个 GUI key 名称。
  output: dict[int, str] = {}
  for key, vk in key_vk_map.items():
    output.setdefault(_normalize_raw_keyboard_vk(int(vk)), str(key))
  return output


def _normalize_raw_keyboard_vk(vkey: int) -> int:
  # Raw Input 会区分左右 Shift/Ctrl/Alt；训练数据先合并成通用修饰键。
  left_right_aliases = {
    0xA0: 0x10,
    0xA1: 0x10,
    0xA2: 0x11,
    0xA3: 0x11,
    0xA4: 0x12,
    0xA5: 0x12,
  }
  # 非左右修饰键保持原始 VK。
  return left_right_aliases.get(int(vkey), int(vkey))


def _raw_mouse_button_events(button_flags: int) -> tuple[tuple[str, str], ...]:
  # events 输出 (按钮名, down/up) 列表。
  events: list[tuple[str, str]] = []

  # definitions 把 Raw Input bit flag 映射为项目内部鼠标按钮事件。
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

  # 一个 Raw Input 包可能同时包含多个按钮 flag。
  for flag, button, event in definitions:
    if button_flags & flag:
      events.append((button, event))
  return tuple(events)


def _mouse_button_sort_key(value: str) -> int:
  try:
    # 已知按钮按 RAW_INPUT_MOUSE_BUTTON_ORDER 排序。
    return RAW_INPUT_MOUSE_BUTTON_ORDER.index(value)
  except ValueError:
    # 未知按钮放到最后，保持排序函数总是可用。
    return len(RAW_INPUT_MOUSE_BUTTON_ORDER)


def gui_action_tokens_from_input_snapshots(
  previous: GuiInputSnapshot,
  current: GuiInputSnapshot,
  *,
  dt_ms: int | None = None,
) -> tuple[int, ...]:
  # resolved_dt_ms 来自显式参数或两次 snapshot 时间差。
  resolved_dt_ms = _resolve_dt_ms(previous, current, dt_ms)

  # 鼠标相对移动限制在 GUI token 可表达的 [-512, 511]。
  dx = _clamp_delta(current.cursor_x - previous.cursor_x)
  dy = _clamp_delta(current.cursor_y - previous.cursor_y)

  # keys 使用排序后的集合，确保同一输入状态生成稳定 token。
  keys = tuple(sorted(set(current.keys_down)))

  # buttons 按 WINDOWS_MOUSE_BUTTON_VK 定义顺序输出。
  buttons = tuple(button for button in WINDOWS_MOUSE_BUTTON_VK if button in set(current.mouse_buttons_down))

  # 每个动作序列以 action/step begin 和 dt token 开头。
  token_ids: list[int] = [GUI_ACTION_BEGIN, GUI_ACTION_STEP_BEGIN, nearest_dt_token_id(resolved_dt_ms)]

  # 没有移动、按键、鼠标按钮时输出 noop。
  if dx == 0 and dy == 0 and not keys and not buttons:
    token_ids.extend([GUI_NOOP, GUI_EXEC_COMMIT, GUI_ACTION_STEP_END, GUI_ACTION_END])
    return tuple(token_ids)

  # offset 34 表示带鼠标移动的操作；offset 32 表示只有键盘/鼠标按钮状态。
  token_ids.append(gui_token_id(34 if dx or dy else 32))

  # 写入键盘保持态 block 和鼠标按钮保持态 block。
  token_ids.extend(_key_block_tokens(keys))
  token_ids.extend(_mouse_button_block_tokens(buttons))

  # 鼠标移动 token 分别编码 dx/dy，中心偏移 512。
  if dx or dy:
    token_ids.append(gui_token_id(2217 + dx + 512))
    token_ids.append(gui_token_id(3241 + dy + 512))

  # commit 表示该 step 的动作可以执行。
  token_ids.extend([GUI_EXEC_COMMIT, GUI_ACTION_STEP_END, GUI_ACTION_END])
  return tuple(token_ids)


def nearest_dt_token_id(dt_ms: int) -> int:
  # dt_ms 必须为正，才能匹配最近时间间隔 token。
  if dt_ms <= 0:
    raise ValueError("dt_ms must be positive")

  # 先按绝对距离排序，距离相同选择更小 bucket。
  _, token_id = min(DT_TOKEN_BY_MS, key=lambda item: (abs(item[0] - int(dt_ms)), item[0]))
  return token_id


def _resolve_dt_ms(previous: GuiInputSnapshot, current: GuiInputSnapshot, dt_ms: int | None) -> int:
  # 显式 dt 优先，常用于固定采样间隔的录制/测试。
  if dt_ms is not None:
    if dt_ms <= 0:
      raise ValueError("dt_ms must be positive")
    return int(dt_ms)

  # 未显式提供时，根据 snapshot 时间戳计算毫秒差。
  elapsed_ms = int(round((current.timestamp_s - previous.timestamp_s) * 1000.0))

  # 至少返回 1ms，避免零间隔无法编码。
  return max(1, elapsed_ms)


def _clamp_delta(value: int) -> int:
  # 鼠标 delta token 的有效范围是 [-512, 511]。
  return max(-512, min(511, int(value)))


def _key_block_tokens(keys: tuple[str, ...]) -> tuple[int, ...]:
  # 无按键时使用 GUI_KEYS_NONE，而不是空 block。
  if not keys:
    return (GUI_KEYS_NONE,)

  # 非空按键 block：begin + 每个 gui_key token + end。
  return (GUI_KEYS_BEGIN,) + tuple(gui_token_id(36 + _key_index(key)) for key in keys) + (GUI_KEYS_END,)


def _mouse_button_block_tokens(buttons: tuple[str, ...]) -> tuple[int, ...]:
  # 无鼠标按钮时使用 GUI_MOUSE_BUTTONS_NONE。
  if not buttons:
    return (GUI_MOUSE_BUTTONS_NONE,)

  # 非空按钮 block：begin + 每个按钮 token + end。
  return (
    (GUI_MOUSE_BUTTONS_BEGIN,)
    + tuple(gui_token_id(MOUSE_BUTTON_TOKEN_OFFSET[button]) for button in buttons)
    + (GUI_MOUSE_BUTTONS_END,)
  )


def _key_index(key: str) -> int:
  # 只支持 gui_key_### 命名空间，避免直接传入 Windows VK 名称。
  if not key.startswith("gui_key_"):
    raise ValueError(f"Unsupported GUI key name: {key}")

  # key_id 是 gui_key_ 后面的十进制编号。
  key_id = int(key.removeprefix("gui_key_"))

  # 当前键盘动作 token 预留 128 个键位。
  if key_id < 0 or key_id >= 128:
    raise ValueError(f"GUI key id out of range: {key_id}")
  return key_id
