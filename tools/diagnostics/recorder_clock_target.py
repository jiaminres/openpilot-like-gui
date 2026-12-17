"""Visible, harmless own-window input/clock target. Never sends input.

Run with --out pointing to a new, already-created experiment directory.
ready.json publishes an interior physical-pixel bbox. target.jsonl contains
only button-1 and A-key callbacks delivered to this window's test canvas.
Closing the window, creating out/stop-target, or the timeout ends the process.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import time
import uuid


def enable_physical_coordinates() -> None:
    """Set awareness only for this process/thread, before creating Tk windows."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SetProcessDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
    user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
    user32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    user32.GetAwarenessFromDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
    user32.GetAwarenessFromDpiAwarenessContext.restype = ctypes.c_int
    user32.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
    user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    context = user32.GetThreadDpiAwarenessContext()
    if user32.GetAwarenessFromDpiAwarenessContext(context) != 2:
        # A pre-existing process manifest can prevent a process-level change.
        # The target has one GUI thread; make that thread per-monitor aware.
        user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        context = user32.GetThreadDpiAwarenessContext()
    if user32.GetAwarenessFromDpiAwarenessContext(context) != 2:
        raise RuntimeError("Cannot verify per-monitor physical coordinate awareness")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1200.)
    parser.add_argument("--moving", action="store_true", help="Refresh a stripe on the clock board")
    parser.add_argument("--x", type=int, default=36)
    parser.add_argument("--y", type=int, default=80)
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.error("This clock target requires Windows")
    if not 1 <= args.timeout <= 1200:
        parser.error("timeout must be between 1 and 1200 seconds")
    out = args.out.resolve(strict=True)
    if not out.is_dir():
        parser.error("out must be an already-created experiment directory")
    if any((out/name).exists() for name in ("ready.json", "target.jsonl", "stop-target")):
        parser.error("Choose a fresh experiment directory; existing results are not overwritten")
    enable_physical_coordinates()

    # Optional sibling diagnostic uses only this process's window tree. It is
    # not a global mouse hook and never observes another process's windows.
    pointer_reference_enabled = False
    install_reference = None
    try:
        from recorder_clock_reference import enable_pointer_reference, install_window_reference
    except ModuleNotFoundError as exc:
        if exc.name != "recorder_clock_reference":
            raise
    else:
        pointer_reference_enabled = bool(enable_pointer_reference())
        install_reference = install_window_reference

    import tkinter as tk

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    kernel32.QueryPerformanceCounter.argtypes = (ctypes.POINTER(ctypes.c_longlong),)
    kernel32.QueryPerformanceFrequency.argtypes = (ctypes.POINTER(ctypes.c_longlong),)
    kernel32.GetTickCount64.restype = ctypes.c_ulonglong
    frequency = ctypes.c_longlong()
    if not kernel32.QueryPerformanceFrequency(ctypes.byref(frequency)):
        raise ctypes.WinError(ctypes.get_last_error())

    root = tk.Tk()
    if args.moving:
        root.attributes("-topmost", True)
    root.title("GuiPilot Clock Test Target")
    root.geometry(f"520x340{args.x:+d}{args.y:+d}")
    root.resizable(False, False)
    root.configure(background="#f3f6fa")
    tk.Label(root, text="本地无害点击板", background="#f3f6fa", foreground="#162d42",
             font=("Microsoft YaHei UI", -24)).pack(anchor="w", padx=20, pady=(15, 3))
    tk.Label(root, text="仅记录本面板：左键按松、A 键按松 · 不会发送输入",
             background="#f3f6fa", foreground="#526779",
             font=("Microsoft YaHei UI", -15), wraplength=480, justify="left").pack(anchor="w", padx=20, pady=(0, 10))
    canvas = tk.Canvas(root, background="#e5edf4", height=180, highlightthickness=1,
                       highlightbackground="#b6c7d5", takefocus=True)
    canvas.pack(fill="both", expand=True, padx=20, pady=(0, 8))
    number = canvas.create_text(240, 57, text="0", fill="#162d42", font=("Segoe UI", -48))
    label = canvas.create_text(240, 112, text="点击此处取得焦点，再按 A", fill="#26465f",
                               font=("Microsoft YaHei UI", -18))
    tk.Label(root, text="可关闭本窗口；也可创建 stop-target；最长运行20分钟",
             background="#f3f6fa", foreground="#526779",
             font=("Microsoft YaHei UI", -13), wraplength=480, justify="left").pack(anchor="w", padx=20, pady=(0, 10))
    root.update_idletasks()
    # Tk idle layout can precede native Map/Configure processing on Windows.
    # Give the real window manager its initial event turn before querying HWND
    # client geometry. Physical-pixel fonts keep this small target independent
    # of the user's desktop scaling.
    root.geometry(f"520x{max(340, root.winfo_reqheight())}{args.x:+d}{args.y:+d}")
    root.update()
    root.update_idletasks()
    root_hwnd = int(user32.GetAncestor(wintypes.HWND(root.winfo_id()), 2))
    canvas_hwnd = int(canvas.winfo_id())
    owner_pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(wintypes.HWND(root_hwnd), ctypes.byref(owner_pid))
    if owner_pid.value != os.getpid():
        root.destroy()
        raise RuntimeError("Target HWND does not belong to this diagnostic process")
    rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
    if (not user32.GetClientRect(wintypes.HWND(canvas_hwnd), ctypes.byref(rect))
            or not user32.ClientToScreen(wintypes.HWND(canvas_hwnd), ctypes.byref(origin))):
        root.destroy()
        raise ctypes.WinError(ctypes.get_last_error())
    # The screenshot/interaction area excludes canvas borders and all window
    # chrome. The non-resizable target keeps this small region stable.
    bbox = {"left": int(origin.x)+10, "top": int(origin.y)+10,
            "width": int(rect.right-rect.left)-20, "height": int(rect.bottom-rect.top)-20}
    if bbox["width"] < 100 or bbox["height"] < 60:
        tk_size = (canvas.winfo_width(), canvas.winfo_height())
        root.destroy()
        raise RuntimeError(f"Target client area is too small: native={bbox}, Tk={tk_size}")

    reference_cleanup = (install_reference(root_hwnd, out, pointer_reference_enabled)
                         if install_reference is not None else None)
    stream = (out/"target.jsonl").open("x", encoding="utf-8", buffering=1)
    sequence = 0
    mouse_down = key_down = False
    closed = False
    started = time.monotonic()

    if args.moving:
        stripe = canvas.create_rectangle(24, 160, 52, 170, fill="#008476", outline="")

        def animate():
            if not closed:
                x = 24 + ((time.monotonic() - started) * 265) % 400
                canvas.coords(stripe, x, 160, x + 28, 170)
                root.after(4, animate)
        animate()

    def callback(event, kind):
        nonlocal sequence, mouse_down, key_down
        qpc = ctypes.c_longlong()
        kernel32.QueryPerformanceCounter(ctypes.byref(qpc))
        perf_ns = time.perf_counter_ns()
        if kind.startswith("button") and not (0 <= int(event.x) < canvas.winfo_width()
                and 0 <= int(event.y) < canvas.winfo_height()):
            # An implicit Tk mouse grab can deliver an outside release: it is
            # deliberately not recorded as an interaction inside the target.
            return
        if kind.startswith("key") and root.focus_get() is not canvas:
            return
        sequence += 1
        if kind == "button1_down":
            mouse_down = True
            canvas.focus_set()
        elif kind == "button1_up":
            mouse_down = False
        elif kind == "key_a_down":
            key_down = True
        else:
            key_down = False
        row = {"sequence": sequence, "event": kind,
               "qpc_ticks": int(qpc.value), "qpc_frequency_hz": int(frequency.value),
               "perf_counter_ns": perf_ns, "event_time_dword": int(event.time) & 0xffffffff,
               "tick_count64_ms": int(kernel32.GetTickCount64()),
               "client_x": int(event.x), "client_y": int(event.y),
               "mouse_button1_down": mouse_down, "key_a_down": key_down,
               "feedback_sequence": sequence, "pid": os.getpid(), "root_hwnd": root_hwnd,
               "timestamp_source": "own_target_callback_not_physical_hardware"}
        stream.write(json.dumps(row, ensure_ascii=False)+"\n")
        stream.flush()
        color = "#a38bd6" if mouse_down and key_down else "#f1ad61" if mouse_down else "#76b5e6" if key_down else "#e5edf4"
        canvas.configure(background=color)
        canvas.itemconfigure(number, text=str(sequence))
        canvas.itemconfigure(label, text=f"左键 {'按下' if mouse_down else '松开'}   ·   A {'按下' if key_down else '松开'}")

    canvas.bind("<ButtonPress-1>", lambda event: callback(event, "button1_down"))
    canvas.bind("<ButtonRelease-1>", lambda event: callback(event, "button1_up"))
    for letter in ("a", "A"):
        canvas.bind(f"<KeyPress-{letter}>", lambda event: callback(event, "key_a_down"))
        canvas.bind(f"<KeyRelease-{letter}>", lambda event: callback(event, "key_a_up"))

    def close():
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            if reference_cleanup is not None:
                reference_cleanup()
        finally:
            stream.flush()
            stream.close()
            root.destroy()

    def poll_stop():
        if (out/"stop-target").exists() or time.monotonic()-started >= args.timeout:
            close()
            return
        root.after(100, poll_stop)

    root.protocol("WM_DELETE_WINDOW", close)
    ready = {"pid": os.getpid(), "hwnd": root_hwnd, "root_hwnd": root_hwnd,
             "canvas_hwnd": canvas_hwnd, "title": root.title(), "bbox": bbox,
             "coordinate_space": "physical_screen_pixels", "dpi_aware": True,
             "qpc_frequency_hz": int(frequency.value), "target_log": "target.jsonl",
             "pointer_reference_enabled": pointer_reference_enabled,
             "stop_file": "stop-target", "timeout_seconds": args.timeout}
    temporary = out/(".ready-"+uuid.uuid4().hex+".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(ready, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(out/"ready.json")
    root.after(100, poll_stop)
    try:
        root.mainloop()
    finally:
        close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
