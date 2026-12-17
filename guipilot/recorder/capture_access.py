"""Read-only integrity preflight for the actual desktop area being recorded."""
from __future__ import annotations

from dataclasses import dataclass
import os
import sys

from .desktop_geometry import virtual_screen_bounds, visible_capture_windows
from .live_annotation_hotkey import windows_window_process_id
from .windows_integrity import process_integrity


def level_name(rid: int | None) -> str:
    if rid is None:
        return "未知"
    if rid >= 0x4000:
        return "系统级"
    if rid >= 0x3000:
        return "高权限"
    if rid >= 0x2100:
        return "中高权限"
    return "普通权限" if rid >= 0x2000 else "低权限"


@dataclass(frozen=True)
class CaptureAccess:
    recorder: int | None
    target: int | None
    program: str = ""
    hwnd: int | None = None
    pid: int | None = None

    @property
    def status(self) -> str:
        if self.recorder is None or self.target is None:
            return "unknown"
        if self.recorder < self.target:
            return "lower"
        return "higher" if self.recorder > self.target else "matched"

    def describe(self) -> str:
        if not self.program:
            return "无法确定选区中的主要窗口，请将游戏置于其他应用之上并重新取框。"
        return f"{self.program}：{level_name(self.target)}  ·  录制器：{level_name(self.recorder)}"

    def warning(self) -> str:
        if self.status == "lower":
            return (self.describe() + "\n\n录制器权限较低，可能只有画面，收不到键鼠操作或圆盘热键。"
                    "请优先以普通权限运行游戏；若游戏必须以管理员运行，请让可信的录制器使用相同权限。")
        if self.status == "unknown":
            return self.describe() + "\n\n未能确认输入权限，建议先做一次短录制，检查键鼠事件。"
        return ""


def find_capture_target(viewport, windows):
    """Estimate visible ownership, not largest bounding box (which can be behind the game).

    Require the same process under the center and at least two thirds of a
    9x9 grid. Avoid guessing among similarly sized windows or mostly desktop.
    """
    left, top, right, bottom = viewport
    if left >= right or top >= bottom:
        return None
    def owner(x, y):
        for hwnd, pid, (x1, y1, x2, y2) in windows:
            if x1 <= x < x2 and y1 <= y < y2:
                return hwnd, pid
        return None
    center = owner((left + right)//2, (top + bottom)//2)
    if not center or not center[1]:
        return None
    hits = 0
    for row in range(9):
        y = top + (2*row + 1)*(bottom - top)//18
        for column in range(9):
            x = left + (2*column + 1)*(right - left)//18
            point = owner(x, y)
            hits += int(point is not None and point[1] == center[1])
    return center if hits >= 54 else None


def check_capture_access(viewport, *, excluded_pid=None) -> CaptureAccess | None:
    if sys.platform != "win32":
        return None
    current = process_integrity(os.getpid())
    try:
        screen = virtual_screen_bounds(None)
        windows = visible_capture_windows(screen, excluded_process_id=excluded_pid or os.getpid())
        rect = screen if not viewport else (
            viewport["left"], viewport["top"], viewport["left"] + viewport["width"],
            viewport["top"] + viewport["height"])
        selected = find_capture_target(rect, windows)
        if selected:
            hwnd, pid = selected
            import psutil
            try:
                name = psutil.Process(pid).name()
            except (psutil.Error, OSError):
                name = f"目标进程 {pid}"
            target = process_integrity(pid)
            if windows_window_process_id(hwnd) == pid:
                return CaptureAccess(current, target, name, hwnd, pid)
    except (AttributeError, OSError, ValueError, OverflowError):
        pass
    return CaptureAccess(current, None)
