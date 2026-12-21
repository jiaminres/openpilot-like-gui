"""Windows 全局功能键、前台窗口恢复与实时标注圆盘几何辅助。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import math
import sys
import threading
from collections.abc import Callable

from .constants import NEW_TASK_HOTKEY
from .recording_config import normalize_recorder_annotation_hotkey


# Win32 全局热键和消息循环常量。
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_MOD_NOREPEAT = 0x4000

# Each registration owns a separate message thread and a thread-local ID.
_LIVE_ANNOTATION_HOTKEY_ID = 0x4750

# GetAncestor 使用 GA_ROOT=2 把 Tk 子窗口句柄规范成可激活的顶层窗口。
_GA_ROOT = 2

# ShowWindow 使用 SW_RESTORE=9 恢复最小化窗口，再交给 SetForegroundWindow 激活。
_SW_RESTORE = 9


class WindowsPoint(ctypes.Structure):
    """与 Win32 POINT 二进制布局一致的有符号屏幕坐标。"""

    # x/y 使用 LONG；负值可表示位于主显示器左侧或上方的副屏坐标。
    _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))


def windows_function_key_virtual_key(hotkey: str) -> int:
    """把 F1-F12 名称转换为 Win32 virtual-key code。"""

    # ------------------------------- 规范功能键名称 -------------------------------

    normalized = NEW_TASK_HOTKEY if hotkey == NEW_TASK_HOTKEY else normalize_recorder_annotation_hotkey(hotkey)

    # VK_F1 是 0x70，后续功能键连续递增。
    return 0x6F + int(normalized[1:])


def windows_cursor_position() -> tuple[int, int]:
    """读取当前虚拟桌面物理像素光标坐标。"""

    # ------------------------------- 校验平台并声明 Win32 签名 -------------------------------

    if sys.platform != "win32":
        raise OSError("global recording annotation controls require Windows")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_cursor_pos = user32.GetCursorPos

    get_cursor_pos.argtypes = (ctypes.POINTER(WindowsPoint),)
    get_cursor_pos.restype = ctypes.wintypes.BOOL

    # ------------------------------- 调用系统 API -------------------------------

    point = WindowsPoint()
    if not get_cursor_pos(ctypes.byref(point)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(point.x), int(point.y)


def windows_set_cursor_position(position: tuple[int, int] | None) -> bool:
    """把光标恢复到虚拟桌面物理像素位置；无位置或非 Windows 时返回 False。"""

    # ------------------------------- 处理无恢复目标 -------------------------------

    if position is None or sys.platform != "win32":
        return False

    # ------------------------------- 声明并调用 Win32 API -------------------------------

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    set_cursor_pos = user32.SetCursorPos
    set_cursor_pos.argtypes = (ctypes.c_int, ctypes.c_int)
    set_cursor_pos.restype = ctypes.wintypes.BOOL

    return bool(set_cursor_pos(int(position[0]), int(position[1])))


def windows_foreground_window() -> int | None:
    """返回当前前台顶层窗口 HWND；桌面暂时没有前台窗口时返回 None。"""

    # ------------------------------- 查询当前前台窗口 -------------------------------

    if sys.platform != "win32":
        return None

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_foreground_window = user32.GetForegroundWindow
    get_foreground_window.argtypes = ()
    get_foreground_window.restype = ctypes.wintypes.HWND

    window = get_foreground_window()
    return None if not window else int(window)


def windows_window_process_id(window: int | None) -> int | None:
    """返回窗口所属进程 PID；无效窗口句柄返回 None。"""

    # ------------------------------- 处理无窗口与非 Windows -------------------------------

    if window is None or sys.platform != "win32":
        return None

    # ------------------------------- 查询窗口所属进程 -------------------------------

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_window_thread_process_id = user32.GetWindowThreadProcessId
    get_window_thread_process_id.argtypes = (
        ctypes.wintypes.HWND,
        ctypes.POINTER(ctypes.wintypes.DWORD),
    )
    get_window_thread_process_id.restype = ctypes.wintypes.DWORD

    process_id = ctypes.wintypes.DWORD(0)
    thread_id = get_window_thread_process_id(
        ctypes.wintypes.HWND(int(window)),
        ctypes.byref(process_id),
    )
    if not thread_id or not process_id.value:
        return None
    return int(process_id.value)


def windows_activate_window(window: int | None) -> bool:
    """激活指定窗口，并在需要时先恢复最小化状态。"""

    # ------------------------------- 处理无恢复目标 -------------------------------

    if window is None or sys.platform != "win32":
        return False

    # ------------------------------- 声明 Win32 窗口 API -------------------------------

    user32 = ctypes.WinDLL("user32", use_last_error=True)

    get_ancestor = user32.GetAncestor
    get_ancestor.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.UINT)
    get_ancestor.restype = ctypes.wintypes.HWND

    is_window = user32.IsWindow
    is_window.argtypes = (ctypes.wintypes.HWND,)
    is_window.restype = ctypes.wintypes.BOOL

    is_iconic = user32.IsIconic
    is_iconic.argtypes = (ctypes.wintypes.HWND,)
    is_iconic.restype = ctypes.wintypes.BOOL

    show_window = user32.ShowWindow
    show_window.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
    show_window.restype = ctypes.wintypes.BOOL

    set_foreground_window = user32.SetForegroundWindow
    set_foreground_window.argtypes = (ctypes.wintypes.HWND,)
    set_foreground_window.restype = ctypes.wintypes.BOOL

    # ------------------------------- 规范并激活顶层窗口 -------------------------------

    requested_window = ctypes.wintypes.HWND(int(window))
    root_window = get_ancestor(requested_window, _GA_ROOT) or requested_window
    if not is_window(root_window):
        return False

    # 最小化窗口必须先恢复，否则 SetForegroundWindow 只能激活不可见的任务栏项。
    if is_iconic(root_window):
        show_window(root_window, _SW_RESTORE)

    return bool(set_foreground_window(root_window))


def radial_sector_index(
    point_x: int,
    point_y: int,
    *,
    center_x: int,
    center_y: int,
    sector_count: int,
    dead_zone_radius: int,
) -> int | None:
    """把光标位置映射到从正上方开始顺时针排列的圆盘扇区。"""

    # ------------------------------- 校验圆盘结构 -------------------------------

    if sector_count <= 0:
        raise ValueError("sector_count must be positive")
    if dead_zone_radius < 0:
        raise ValueError("dead_zone_radius cannot be negative")

    # ------------------------------- 处理中心取消区 -------------------------------

    delta_x = int(point_x) - int(center_x)
    delta_y = int(point_y) - int(center_y)
    if math.hypot(delta_x, delta_y) <= int(dead_zone_radius):
        return None

    # ------------------------------- 映射顺时针角度 -------------------------------

    # atan2 的 0 度指向右侧且逆时针为正；加 90 度后把正上方变为扇区 0。
    clockwise_angle = (math.degrees(math.atan2(delta_y, delta_x)) + 90.0) % 360.0
    sector_width = 360.0 / float(sector_count)

    # 加半个扇区让每个扇区中心而非左边界对齐正上方。
    return int((clockwise_angle + sector_width / 2.0) // sector_width) % sector_count


class WindowsGlobalHotkey:
    """在专用 Win32 消息线程中注册一个无修饰键的全局功能键。"""

    def __init__(
        self,
        hotkey: str,
        *,
        on_pressed: Callable[[], None],
    ) -> None:
        # ------------------------------- 保存不可变注册参数 -------------------------------

        # hotkey 在创建线程前完成规范化，消息线程只处理整数 VK。
        self.hotkey = NEW_TASK_HOTKEY if hotkey == NEW_TASK_HOTKEY else normalize_recorder_annotation_hotkey(hotkey)

        # on_pressed 运行在消息线程；调用方应把真正 Tk 操作投递回主线程。
        self.on_pressed = on_pressed

        # ------------------------------- 初始化线程同步状态 -------------------------------

        # _ready_event 在 RegisterHotKey 成功或失败后置位，start 不会返回半初始化对象。
        self._ready_event = threading.Event()

        # _stop_event 让重复 stop 保持幂等。
        self._stop_event = threading.Event()

        # _thread_id 用于向无窗口消息循环发送 WM_QUIT。
        self._thread_id: int | None = None

        # _error 保存注册或消息循环异常，由 start/stop 在调用线程报告。
        self._error: BaseException | None = None

        # _thread 是当前热键唯一的 Win32 消息消费者。
        self._thread = threading.Thread(
            target=self._run_message_loop,
            name=f"recorder-annotation-hotkey-{self.hotkey.lower()}",
            daemon=True,
        )

    def start(self) -> WindowsGlobalHotkey:
        """启动消息线程并等待全局热键完成注册。"""

        # ------------------------------- 启动并等待注册结果 -------------------------------

        if sys.platform != "win32":
            raise OSError("global recording annotation hotkeys require Windows")

        self._thread.start()
        if not self._ready_event.wait(timeout=2.0):
            # 注册线程失去响应时主动发送 WM_QUIT 并回收；不能只抛异常后遗留后台消息循环。
            try:
                self.close()
            except RuntimeError:
                # 超时本身是主错误；close 的二次超时不替换更准确的注册阶段诊断。
                pass
            raise RuntimeError("global annotation hotkey registration timed out")

        # RegisterHotKey 失败时保留 Win32 原因作为异常链。
        if self._error is not None:
            raise RuntimeError(
                f"unable to register global annotation hotkey {self.hotkey}"
            ) from self._error

        return self

    def close(self) -> None:
        """停止消息循环、注销热键并等待线程退出。"""

        # ------------------------------- 处理未启动或重复关闭 -------------------------------

        if self._stop_event.is_set():
            return
        self._stop_event.set()

        # ------------------------------- 唤醒并等待消息线程 -------------------------------

        thread_id = self._thread_id
        if thread_id is not None and self._thread.is_alive():
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            post_thread_message = user32.PostThreadMessageW
            post_thread_message.argtypes = (
                ctypes.wintypes.DWORD,
                ctypes.wintypes.UINT,
                ctypes.wintypes.WPARAM,
                ctypes.wintypes.LPARAM,
            )
            post_thread_message.restype = ctypes.wintypes.BOOL

            # WM_QUIT 让阻塞中的 GetMessageW 立即返回 0。
            post_thread_message(thread_id, _WM_QUIT, 0, 0)

        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self._thread.is_alive():
            raise RuntimeError("global annotation hotkey thread did not stop")

    def _run_message_loop(self) -> None:
        """注册热键并消费当前线程的 WM_HOTKEY/WM_QUIT 消息。"""

        # ------------------------------- 声明 Win32 API -------------------------------

        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

            register_hotkey = user32.RegisterHotKey
            register_hotkey.argtypes = (
                ctypes.wintypes.HWND,
                ctypes.c_int,
                ctypes.wintypes.UINT,
                ctypes.wintypes.UINT,
            )
            register_hotkey.restype = ctypes.wintypes.BOOL

            unregister_hotkey = user32.UnregisterHotKey
            unregister_hotkey.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
            unregister_hotkey.restype = ctypes.wintypes.BOOL

            get_message = user32.GetMessageW
            get_message.argtypes = (
                ctypes.POINTER(ctypes.wintypes.MSG),
                ctypes.wintypes.HWND,
                ctypes.wintypes.UINT,
                ctypes.wintypes.UINT,
            )
            get_message.restype = ctypes.wintypes.BOOL

            get_current_thread_id = kernel32.GetCurrentThreadId
            get_current_thread_id.argtypes = ()
            get_current_thread_id.restype = ctypes.wintypes.DWORD

            # ------------------------------- 注册当前功能键 -------------------------------

            self._thread_id = int(get_current_thread_id())
            registered = bool(
                register_hotkey(
                    None,
                    _LIVE_ANNOTATION_HOTKEY_ID,
                    _MOD_NOREPEAT,
                    windows_function_key_virtual_key(self.hotkey),
                )
            )
            if not registered:
                raise ctypes.WinError(ctypes.get_last_error())

            # 注册成功后才唤醒 start 调用方。
            self._ready_event.set()

            # ------------------------------- 消费线程消息 -------------------------------

            message = ctypes.wintypes.MSG()
            while not self._stop_event.is_set():
                result = int(get_message(ctypes.byref(message), None, 0, 0))
                if result == 0:
                    break
                if result < 0:
                    raise ctypes.WinError(ctypes.get_last_error())

                # 仅处理本实例注册 ID，忽略线程未来可能承载的其它消息。
                if (
                    int(message.message) == _WM_HOTKEY
                    and int(message.wParam) == _LIVE_ANNOTATION_HOTKEY_ID
                ):
                    self.on_pressed()
        except BaseException as exc:
            # 保存首个失败并解除 start 等待。
            self._error = exc
            self._ready_event.set()
        finally:
            # ------------------------------- 释放系统热键 -------------------------------

            try:
                if "unregister_hotkey" in locals():
                    unregister_hotkey(None, _LIVE_ANNOTATION_HOTKEY_ID)
            except BaseException:
                # 注销发生在进程退出清理阶段，不能覆盖注册或消息循环根因。
                pass

            self._ready_event.set()
