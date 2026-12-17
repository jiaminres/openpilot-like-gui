"""Target-local Windows pointer timestamps; no input injection or global hooks.

Only the temporary diagnostic target imports this module. Its UI thread calls
enable_pointer_reference before creating any windows, installs the reference
after mapping them, and calls the returned cleanup before destroying them.
The reference timestamp is Windows' pointer-stack time, NOT an independent
measurement of either the physical switch or the caller's injection instant.
"""

from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import json
import os
from pathlib import Path
import time


class _PointerInfo(C.Structure):
    _fields_ = [
        ("kind", C.c_uint32), ("id", C.c_uint32), ("frame_id", C.c_uint32),
        ("flags", C.c_uint32), ("source", W.HANDLE), ("target", W.HWND),
        ("px", W.POINT), ("hm", W.POINT), ("raw_px", W.POINT), ("raw_hm", W.POINT),
        ("ticks_ms", W.DWORD), ("history_count", C.c_uint32), ("data", C.c_int32),
        ("keys", W.DWORD), ("qpc", C.c_uint64), ("change", C.c_int),
    ]


def _signature(library, name, arguments, result):
    fn = getattr(library, name)
    fn.argtypes = arguments
    fn.restype = result
    return fn


def enable_pointer_reference() -> bool:
    if os.name != "nt":
        return False
    u = C.WinDLL("user32", use_last_error=True)
    try:
        _signature(u, "EnableMouseInPointer", [W.BOOL], W.BOOL)(True)
        return bool(_signature(u, "IsMouseInPointerEnabled", [], W.BOOL)())
    except AttributeError:
        return False


def install_window_reference(hwnd: int, out: Path, enabled: bool):
    """Observe only this process' target window and its existing child windows."""
    out = Path(out)
    if os.name != "nt":
        raise RuntimeError("Windows target required")
    u = C.WinDLL("user32", use_last_error=True)
    c = C.WinDLL("comctl32", use_last_error=True)
    k = C.WinDLL("kernel32", use_last_error=True)
    ptr = C.c_size_t
    sptr = C.c_ssize_t
    hwnd_type = W.HWND
    pid = W.DWORD()
    owner = _signature(u, "GetWindowThreadProcessId", [hwnd_type, C.POINTER(W.DWORD)], W.DWORD)
    tid = owner(hwnd, C.byref(pid))
    current_thread = _signature(k, "GetCurrentThreadId", [], W.DWORD)
    if pid.value != os.getpid() or not tid or tid != current_thread():
        raise RuntimeError("Only the target GUI's own window on its UI thread may be instrumented")
    callback_t = C.WINFUNCTYPE(sptr, hwnd_type, W.UINT, ptr, sptr, ptr, ptr)
    enum_t = C.WINFUNCTYPE(W.BOOL, hwnd_type, sptr)
    enum_children = _signature(u, "EnumChildWindows", [hwnd_type, enum_t, sptr], W.BOOL)
    is_child = _signature(u, "IsChild", [hwnd_type, hwnd_type], W.BOOL)
    query = _signature(u, "GetPointerInfo", [C.c_uint32, C.POINTER(_PointerInfo)], W.BOOL)
    install = _signature(c, "SetWindowSubclass", [hwnd_type, callback_t, ptr, ptr], W.BOOL)
    remove = _signature(c, "RemoveWindowSubclass", [hwnd_type, callback_t, ptr], W.BOOL)
    default = _signature(c, "DefSubclassProc", [hwnd_type, W.UINT, ptr, sptr], sptr)
    counter = _signature(k, "QueryPerformanceCounter", [C.POINTER(C.c_int64)], W.BOOL)
    frequency = _signature(k, "QueryPerformanceFrequency", [C.POINTER(C.c_int64)], W.BOOL)
    hz = C.c_int64()
    if not frequency(C.byref(hz)) or hz.value <= 0:
        raise RuntimeError("Windows QPC unavailable")
    pairs = []
    for _ in range(16):
        ticks = C.c_int64()
        t0 = time.perf_counter()
        if not counter(C.byref(ticks)):
            raise RuntimeError("Cannot anchor QPC to perf_counter")
        t1 = time.perf_counter()
        pairs.append((t1 - t0, (t1 + t0) * .5 - ticks.value / hz.value))
    span, offset = min(pairs)
    installed = set()
    records = (out / "pointer-reference.jsonl").open("x", encoding="utf-8", buffering=1)
    stamp = 0x43A8
    last = None

    @callback_t
    def window_proc(window, message, wparam, lparam, _, __):
        nonlocal last
        try:
            if message in (0x0246, 0x0247):  # WM_POINTERDOWN / WM_POINTERUP
                received = time.perf_counter()
                v = _PointerInfo()
                if (query(wparam & 0xffff, C.byref(v)) and v.kind == 4
                        and (v.target == hwnd or is_child(hwnd, v.target))
                        and v.change == (1 if message == 0x0246 else 2)):
                    key = (v.id, v.frame_id, v.change, v.qpc, v.ticks_ms)
                    if key != last:
                        last = key
                        records.write(json.dumps({
                            "edge": "mouse_down" if v.change == 1 else "mouse_up",
                            "frame_id": v.frame_id, "pointer_qpc_ticks": v.qpc,
                            "pointer_msg_ms": v.ticks_ms,
                            "pointer_qpc_s": v.qpc / hz.value + offset if v.qpc else None,
                            "target_pointer_callback_qpc_s": received,
                        }) + "\n")
            elif message == 0x0082:  # WM_NCDESTROY: never hold a stale subclass.
                remove(window, window_proc, stamp)
                installed.discard(window)
        except Exception:
            # A failed observation must not alter ordinary mouse dispatch.
            pass
        return default(window, message, wparam, lparam)

    @enum_t
    def attach(window, _):
        wp = W.DWORD()
        if (owner(window, C.byref(wp)) == tid and wp.value == os.getpid()
                and (window == hwnd or is_child(hwnd, window))
                and install(window, window_proc, stamp, 0)):
            installed.add(window)
        return True

    if enabled:
        attach(hwnd, 0)
        enum_children(hwnd, attach, 0)
    (out / "pointer-reference-meta.json").write_text(json.dumps({
        "mouse_in_pointer": bool(enabled), "observed_target_windows": len(installed),
        "qpc_frequency": hz.value, "perf_minus_native_qpc_s": offset, "anchor_span_s": span,
    }), encoding="utf-8")

    def cleanup():
        # Closure owns window_proc throughout the installed lifetime.
        for window in list(installed):
            if remove(window, window_proc, stamp):
                installed.discard(window)
        records.close()
    return cleanup
