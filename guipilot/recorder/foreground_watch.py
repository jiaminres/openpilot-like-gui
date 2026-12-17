"""Read-only foreground boundaries on the recorder's perf_counter clock.

Native notifications preserve a short trip away from the target between
polls. They never authorize recording: every active result also requires a
fresh HWND / PID / foreground / visibility check. No input is captured here.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time

_FOREGROUND = 0x0003
_MINIMIZE_START = 0x0016
_DESTROY = 0x8001
_HIDE = 0x8003


def _event_reason(target, event, hwnd, object_id, child_id):
    if event == _FOREGROUND:
        if not hwnd:
            return "unknown"
        return "active" if hwnd == target else "background"
    if hwnd != target:
        return None
    if event == _MINIMIZE_START:
        return "minimized"
    # OBJID_WINDOW and CHILDID_SELF are zero. Destroying an accessibility
    # child or a menu must not terminate the recording of the owning window.
    if object_id == 0 and child_id == 0:
        if event == _DESTROY:
            return "closed"
        if event == _HIDE:
            return "background"
    return None


class _Windows:
    """Bind Windows lazily, on the machine that actually starts a watch."""

    def __init__(self):
        from ctypes import wintypes as w

        self.w = w
        self.user = u = ctypes.WinDLL("user32", use_last_error=True)
        for name in ("IsWindow", "IsIconic", "IsWindowVisible"):
            fn = getattr(u, name)
            fn.argtypes, fn.restype = (w.HWND,), w.BOOL
        u.GetForegroundWindow.argtypes, u.GetForegroundWindow.restype = (), w.HWND
        u.GetWindowThreadProcessId.argtypes = (w.HWND, ctypes.POINTER(w.DWORD))
        u.GetWindowThreadProcessId.restype = w.DWORD

    def query(self, hwnd, expected_pid):
        u = self.user
        if not u.IsWindow(hwnd):
            return "closed"
        pid = self.w.DWORD()
        if not u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or not pid.value:
            return "unknown" if u.IsWindow(hwnd) else "closed"
        if pid.value != expected_pid:
            return "closed"
        if u.IsIconic(hwnd):
            return "minimized"
        if not u.IsWindowVisible(hwnd):
            return "background"
        foreground = u.GetForegroundWindow()
        if not foreground:
            return "unknown"
        return "active" if foreground == hwnd else "background"

    def watch(self, hwnd, pid, notify, ready, stop):
        from guipilot.capture.windows_message_clock import WindowsMessageClock

        w, u = self.w, self.user
        callback_type = ctypes.WINFUNCTYPE(
            None, w.HANDLE, w.DWORD, w.HWND, w.LONG, w.LONG, w.DWORD, w.DWORD)
        u.SetWinEventHook.argtypes = (w.DWORD, w.DWORD, w.HMODULE, callback_type, w.DWORD, w.DWORD, w.DWORD)
        u.SetWinEventHook.restype = w.HANDLE
        u.UnhookWinEvent.argtypes, u.UnhookWinEvent.restype = (w.HANDLE,), w.BOOL
        u.PeekMessageW.argtypes = (ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
        u.PeekMessageW.restype = w.BOOL
        u.DispatchMessageW.argtypes, u.DispatchMessageW.restype = (ctypes.POINTER(w.MSG),), ctypes.c_ssize_t
        u.MsgWaitForMultipleObjectsEx.argtypes = (w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.DWORD)
        u.MsgWaitForMultipleObjectsEx.restype = w.DWORD
        clock = WindowsMessageClock()

        @callback_type
        def callback(_hook, event, source, object_id, child_id, _thread, source_ms):
            reason = _event_reason(hwnd, event, source, object_id, child_id)
            if reason is None:
                return
            now = time.perf_counter()
            try:
                stamp = min(now, clock.to_perf_counter_s(source_ms))
            except (OSError, ValueError, OverflowError):
                stamp = now
            notify(reason, stamp)

        handles = []
        try:
            # WINEVENT_OUTOFCONTEXT = 0. Foreground must cover other processes
            # too, including our own UI; the remaining hooks target one PID.
            for event, owner in ((_FOREGROUND, 0), (_MINIMIZE_START, pid), (_HIDE, pid), (_DESTROY, pid)):
                handle = u.SetWinEventHook(event, event, None, callback, owner, 0, 0)
                if handle:
                    handles.append(handle)
            if not handles:
                return
            message = w.MSG()
            ready.set()
            while not stop.is_set():
                # QS_ALLINPUT | MWMO_INPUTAVAILABLE. Wait wakes on an event;
                # the idle timeout only bounds shutdown, never timestamps.
                if u.MsgWaitForMultipleObjectsEx(0, None, 20, 0x04FF, 0x0004) == 0xFFFFFFFF:
                    return
                while not stop.is_set() and u.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
                    if message.message == 0x0012:  # WM_QUIT
                        return
                    u.DispatchMessageW(ctypes.byref(message))
        finally:
            # The registering thread owns the hook and keeps its callback
            # alive until all handles have been released.
            for handle in reversed(handles):
                u.UnhookWinEvent(handle)


class TargetWatch:
    """One target lifetime. poll() returns (reason, boundary_perf_counter_s).

    Multiple changes while the recorder is busy are conservatively folded
    into one pause from the first loss to the latest confirmed return.
    """

    def __init__(self, hwnd: int, pid: int):
        if (type(hwnd) is not int or not 0 < hwnd < 1 << (8 * ctypes.sizeof(ctypes.c_void_p))
                or type(pid) is not int or not 0 < pid <= 0xFFFFFFFF):
            raise ValueError("target window and process IDs must be positive native integers")
        self.hwnd, self.pid = hwnd, pid
        self._api = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._reported = None
        self._loss = None
        self._returned = None
        self._terminal = None

    def start(self):
        if self._stop.is_set():
            raise RuntimeError("cannot restart a closed target watch")
        if self._thread is not None or sys.platform != "win32":
            return
        try:
            self._api = _Windows()
        except (OSError, AttributeError):
            return  # No working query functions: remain unknown.
        self._thread = threading.Thread(target=self._run, daemon=True, name="recorder-foreground-watch")
        self._thread.start()
        self._ready.wait(timeout=2)

    def _run(self):
        try:
            self._api.watch(self.hwnd, self.pid, self._notify, self._ready, self._stop)
        except (OSError, AttributeError, RuntimeError, ValueError):
            # Synchronous checks remain mandatory and available even when the
            # OS cannot install a hook or calibrate the message clock.
            pass
        finally:
            self._ready.set()

    def _notify(self, reason, stamp):
        with self._lock:
            if self._terminal is not None or self._stop.is_set():
                return
            if reason == "closed":
                # A switch away immediately followed by destruction is a
                # terminal stop at the earlier loss, not a grant to record
                # events in the intervening application.
                self._terminal = min(stamp, self._loss[1]) if self._loss else stamp
                return
            if self._reported and stamp < self._reported[1]:
                # A delayed notification for an already closed epoch.
                return
            if reason == "active":
                self._returned = stamp
            else:
                if self._loss is None:
                    self._loss = (reason, stamp)
                self._returned = None

    def poll(self) -> tuple[str, float]:
        with self._lock:
            if self._terminal is not None:
                return "closed", self._terminal
            try:
                current = self._api.query(self.hwnd, self.pid) if self._api is not None else "unknown"
            except OSError:
                current = "unknown"
            now = time.perf_counter()
            if current == "closed" or self._stop.is_set():
                self._terminal = self._loss[1] if self._loss else now
                return "closed", self._terminal
            previous = self._reported[0] if self._reported else None
            loss, self._loss = self._loss, None
            if loss is not None and previous in (None, "active"):
                # A fast switch out and back must still seal the old segment.
                # Prefer the live non-active reason if a minimize generated
                # both FOREGROUND and MINIMIZESTART.
                self._reported = (loss[0] if current == "active" else current, loss[1])
                if current == "active" and self._returned is None:
                    self._returned = now
            elif previous != current:
                stamp = now
                if current == "active" and self._returned is not None:
                    stamp = self._returned
                self._reported = (current, stamp)
            if current != "active" or self._reported[0] == "active":
                self._returned = None
            return self._reported

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError("foreground watch failed to stop")


__all__ = ["TargetWatch"]
