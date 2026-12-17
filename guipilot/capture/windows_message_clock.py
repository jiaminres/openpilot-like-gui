"""Map Win32 input-message stamps onto the recorder's perf_counter timeline.

MSG.time is a millisecond DWORD from the boot-time tick clock; it is neither
a QPC reading nor a hardware switch timestamp. No clock is sampled at import.
"""
from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable


_MASK = (1 << 32) - 1
_HALF = 1 << 31
_NS_PER_MS = 1_000_000


def _boot_clocks() -> tuple[Callable[[], int], Callable[[], int]]:
    if sys.platform != "win32":
        raise OSError("Win32 input-message timestamps require Windows")
    try:
        precise = ctypes.WinDLL("kernelbase").QueryInterruptTimePrecise
        uptime = ctypes.WinDLL("kernel32").GetTickCount64
    except (AttributeError, OSError) as exc:
        raise OSError("Windows precise interrupt time is required to align input and pictures") from exc
    precise.argtypes = (ctypes.POINTER(ctypes.c_uint64),)
    precise.restype = None
    uptime.argtypes = ()
    uptime.restype = ctypes.c_uint64

    def interrupt_time() -> int:
        value = ctypes.c_uint64()
        precise(ctypes.byref(value))
        return value.value

    return interrupt_time, uptime


class WindowsMessageClock:
    """Calibrate once per message pump. Preserve the OS stamp's granularity.

    QueryInterruptTimePrecise interpolates the boot interrupt clock, so the
    sub-tick phase of an arbitrary coarse GetTickCount64 call does not become
    a frozen calibration error. At dispatch only uptime is needed to identify
    the DWORD era. Neither callback time nor drain time is an event timestamp.
    """

    def __init__(
        self, *, interrupt_time_100ns: Callable[[], int] | None = None,
        uptime_ms: Callable[[], int] | None = None,
        perf_counter_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if interrupt_time_100ns is None and uptime_ms is None:
            interrupt_time_100ns, uptime_ms = _boot_clocks()
        if interrupt_time_100ns is None or uptime_ms is None:
            raise ValueError("supply both boot clocks or neither")
        self._uptime_ms = uptime_ms
        best: tuple[int, int] | None = None
        for _ in range(8):
            coarse_lo = uptime_ms()
            left = perf_counter_ns()
            boot_ns = interrupt_time_100ns() * 100
            right = perf_counter_ns()
            coarse_hi = uptime_ms()
            span = right - left
            # Ignore a descheduled sample or inconsistent clock domains. The
            # coarse clock is a sanity bound only, never the sub-tick anchor.
            if (0 <= span <= _NS_PER_MS and 0 <= coarse_lo <= coarse_hi
                    and max(0, coarse_lo - 32) * _NS_PER_MS <= boot_ns <= (coarse_hi + 32) * _NS_PER_MS):
                if best is None or span < best[0]:
                    best = span, (left + right) // 2 - boot_ns
        if best is None:
            raise RuntimeError("Cannot reliably align Windows message time with the capture clock")
        self._offset_ns = best[1]

    def to_perf_counter_s(self, msg_ms: int) -> float:
        """Convert the original stamp, accepting unsigned DWORD or signed LONG.

        The live queue must be younger than half a DWORD period (~24.9 days).
        A message just before rollover may arrive just after it. Same-tick
        messages map to exactly the same float: FIFO order breaks ties.
        """
        if type(msg_ms) is not int or not -_HALF <= msg_ms <= _MASK:
            raise ValueError("message timestamp must be a DWORD or signed LONG millisecond value")
        now_ms = self._uptime_ms()
        age_ms = (now_ms - (msg_ms & _MASK)) & _MASK
        stamp_ms = now_ms - age_ms
        if age_ms >= _HALF or stamp_ms < 0:
            raise ValueError("message timestamp is in the future, before boot, or outside its live DWORD era")
        return (stamp_ms * _NS_PER_MS + self._offset_ns) / 1_000_000_000
