from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import threading
from typing import Protocol


class WindowGuardViolation(RuntimeError):
  pass


@dataclass(frozen=True, slots=True)
class WindowSnapshot:
  hwnd: int
  process_id: int
  bbox: tuple[int, int, int, int]
  foreground_hwnd: int


class WindowStateBackend(Protocol):
  def snapshot(self, hwnd: int) -> WindowSnapshot: ...


@dataclass(frozen=True, slots=True)
class TargetWindowIdentity:
  hwnd: int
  process_id: int
  bbox: tuple[int, int, int, int]

  def __post_init__(self) -> None:
    if isinstance(self.hwnd, bool) or int(self.hwnd) <= 0:
      raise ValueError("target hwnd must be a positive integer")
    if isinstance(self.process_id, bool) or int(self.process_id) <= 0:
      raise ValueError("target process_id must be a positive integer")
    left, top, right, bottom = self.bbox
    if right <= left or bottom <= top:
      raise ValueError("target window bbox must be non-empty")


class WindowGuard:
  def __init__(
    self,
    identity: TargetWindowIdentity,
    *,
    backend: WindowStateBackend,
    bbox_tolerance_px: int = 0,
  ) -> None:
    if bbox_tolerance_px < 0:
      raise ValueError("bbox_tolerance_px cannot be negative")
    self.identity = identity
    self.backend = backend
    self.bbox_tolerance_px = int(bbox_tolerance_px)

  @classmethod
  def bind(
    cls,
    hwnd: int,
    *,
    backend: WindowStateBackend | None = None,
    bbox_tolerance_px: int = 0,
  ) -> "WindowGuard":
    resolved_backend = backend or WindowsWindowStateBackend()
    snapshot = resolved_backend.snapshot(int(hwnd))
    return cls(
      TargetWindowIdentity(
        hwnd=snapshot.hwnd,
        process_id=snapshot.process_id,
        bbox=snapshot.bbox,
      ),
      backend=resolved_backend,
      bbox_tolerance_px=bbox_tolerance_px,
    )

  def assert_safe(self) -> WindowSnapshot:
    snapshot = self.backend.snapshot(self.identity.hwnd)
    if snapshot.hwnd != self.identity.hwnd:
      raise WindowGuardViolation("target window no longer exists")
    if snapshot.process_id != self.identity.process_id:
      raise WindowGuardViolation("target window process identity changed")
    if snapshot.foreground_hwnd != self.identity.hwnd:
      raise WindowGuardViolation("target window lost foreground focus")
    if not _bbox_matches(snapshot.bbox, self.identity.bbox, self.bbox_tolerance_px):
      raise WindowGuardViolation("target window moved or resized")
    return snapshot


class WindowGuardWatchdog:
  """Poll focus during model inference, not only while the action scheduler waits."""

  def __init__(
    self,
    guard: WindowGuard,
    *,
    on_violation,
    external_cancel_event: threading.Event | None = None,
    poll_interval_s: float = 0.05,
  ) -> None:
    if poll_interval_s <= 0:
      raise ValueError("poll_interval_s must be positive")
    self.guard = guard
    self.on_violation = on_violation
    self.external_cancel_event = external_cancel_event
    self.poll_interval_s = float(poll_interval_s)
    self.cancel_event = threading.Event()
    self._stop_event = threading.Event()
    self._failure: BaseException | None = None
    self._thread: threading.Thread | None = None

  def start(self) -> None:
    self.guard.assert_safe()
    if self._thread is not None:
      raise RuntimeError("window guard watchdog is already running")
    self._thread = threading.Thread(
      target=self._run,
      name="guipilot-window-guard",
      daemon=True,
    )
    self._thread.start()

  def close(self) -> None:
    self._stop_event.set()
    if self._thread is not None:
      self._thread.join(timeout=max(1.0, self.poll_interval_s * 4))
      self._thread = None

  def raise_if_failed(self) -> None:
    if self._failure is not None:
      raise self._failure

  def _run(self) -> None:
    while not self._stop_event.wait(self.poll_interval_s):
      if self.external_cancel_event is not None and self.external_cancel_event.is_set():
        self.cancel_event.set()
        self.on_violation()
        return
      try:
        self.guard.assert_safe()
      except BaseException as exc:
        self._failure = exc
        self.cancel_event.set()
        self.on_violation()
        return


class WindowsWindowStateBackend:
  """Read-only Win32 target-window state used before any SendInput side effect."""

  def __init__(self) -> None:
    if sys.platform != "win32":
      raise OSError("WindowsWindowStateBackend is only available on Windows")
    self.user32 = ctypes.WinDLL("user32", use_last_error=True)

    class RECT(ctypes.Structure):
      _fields_ = (
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
      )

    self.RECT = RECT
    self.user32.IsWindow.argtypes = (ctypes.c_void_p,)
    self.user32.IsWindow.restype = ctypes.c_bool
    self.user32.GetForegroundWindow.argtypes = ()
    self.user32.GetForegroundWindow.restype = ctypes.c_void_p
    self.user32.GetWindowThreadProcessId.argtypes = (
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_ulong),
    )
    self.user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
    self.user32.GetWindowRect.argtypes = (ctypes.c_void_p, ctypes.POINTER(RECT))
    self.user32.GetWindowRect.restype = ctypes.c_bool

  def snapshot(self, hwnd: int) -> WindowSnapshot:
    resolved = int(hwnd)
    native_hwnd = ctypes.c_void_p(resolved)
    foreground = int(self.user32.GetForegroundWindow() or 0)
    if not self.user32.IsWindow(native_hwnd):
      return WindowSnapshot(0, 0, (0, 0, 0, 0), foreground)
    process_id = ctypes.c_ulong()
    self.user32.GetWindowThreadProcessId(native_hwnd, ctypes.byref(process_id))
    rect = self.RECT()
    if not self.user32.GetWindowRect(native_hwnd, ctypes.byref(rect)):
      raise ctypes.WinError(ctypes.get_last_error())
    return WindowSnapshot(
      hwnd=resolved,
      process_id=int(process_id.value),
      bbox=(int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
      foreground_hwnd=foreground,
    )


def _bbox_matches(
  actual: tuple[int, int, int, int],
  expected: tuple[int, int, int, int],
  tolerance: int,
) -> bool:
  return all(abs(int(left) - int(right)) <= tolerance for left, right in zip(actual, expected, strict=True))
