"""Visible, short-lived F8-only Raw Input / RegisterHotKey comparison.

Run on Windows with --hwnd <target> --out <new or empty directory>.
No elevation, input injection, general input queue or screen capture. Only
aggregate F8 counters go into summary.json. Close the panel or create out/stop.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guipilot.capture.input_state import (
    WindowsAsyncInputStateBackend, WindowsRawInputStatePoller, _raw_keyboard_event_type,
)
from guipilot.capture.screen import configure_windows_dpi_awareness
from guipilot.recorder.desktop_geometry import windows_process_is_admin
from guipilot.recorder.live_annotation_hotkey import (
    WindowsGlobalHotkey, windows_foreground_window, windows_window_process_id,
)

F8 = 0x77
TAPS = 3
PHASES = ("A · 仅 Raw Input", "B · 注册 F8 热键", "C · 注销后复测")


@dataclass
class Totals:
    raw_down: int = 0
    raw_up: int = 0
    hotkey: int = 0


class Comparison:
    """The two Windows message loops deliver events independently, in either order."""

    def __init__(self, in_front):
        self.in_front = in_front
        self.lock = threading.Lock()
        self.rounds = [Totals() for _ in PHASES]
        self.index = 0
        self.active = False
        self.registered = False
        self.down = False
        self.last_change = 0.

    def arm(self, registered: bool):
        with self.lock:
            if registered != (self.index == 1):
                raise RuntimeError("F8 registration state mismatch")
            self.registered |= registered
            self.active = True
            self.down = False

    def note(self, kind):
        with self.lock:
            if not self.active or not self.in_front():
                return
            row = self.rounds[self.index]
            if kind == "down":
                if not self.down:
                    row.raw_down += 1
                self.down = True
            elif kind == "up":
                # Key-up with no corresponding Raw key-down is the hypothesis.
                row.raw_up += 1
                self.down = False
            elif kind == "hotkey" and self.index == 1:
                row.hotkey += 1
            else:
                return
            self.last_change = time.monotonic()

    def advance(self, is_held):
        with self.lock:
            if not self.active or not self.in_front():
                return False
            row = self.rounds[self.index]
            if max(row.raw_up, row.hotkey) < TAPS:
                return False
            # Allow extra time when one channel is missing/delayed. Async
            # state is only an interlock, never a source of measured counts.
            paired = row.raw_up >= TAPS and (self.index != 1 or row.hotkey >= TAPS)
            if time.monotonic() - self.last_change < (.8 if paired else 2.) or is_held():
                return False
            self.active = False
            self.index += 1
            return True

    def totals(self):
        with self.lock:
            return [asdict(row) for row in self.rounds]


class _NoStartupState:
    @staticmethod
    def key_is_down(_vk):
        return False


class F8Only(WindowsRawInputStatePoller):
    def __init__(self, comparison):
        self.comparison = comparison
        super().__init__(cursor_backend=_NoStartupState(), key_vk_map={"KEY_F8": F8})

    def _message_thread(self, *, devices, ready_event):
        super()._message_thread(devices=("keyboard",), ready_event=ready_event)

    def _on_raw_keyboard(self, *, vkey, flags, message, **_):
        if vkey == F8:
            self.comparison.note(_raw_keyboard_event_type(flags=flags, message=message))

    def _on_raw_mouse(self, **_):
        pass


def _alive(listener):
    return listener is not None and listener._thread.is_alive() and listener._error is None


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hwnd", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if sys.platform != "win32" or args.hwnd <= 0 or not 15 <= args.timeout <= 600:
        parser.error("requires Windows, a positive HWND and 15–600 seconds")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        parser.error("use a new or empty directory")
    pid = windows_window_process_id(args.hwnd)
    if not pid:
        parser.error("target no longer exists")
    configure_windows_dpi_awareness()
    admin = windows_process_is_admin()
    state = WindowsAsyncInputStateBackend()
    test = Comparison(lambda: windows_foreground_window() == args.hwnd
                      and windows_window_process_id(args.hwnd) == pid)
    root = tk.Tk()
    root.title("GuiPilot · F8 A-B-A")
    root.geometry("416x296+24+38")
    root.configure(bg="#131A37")
    root.attributes("-topmost", True)

    def line(size, color):
        label = tk.Label(root, font=("Microsoft YaHei UI", -size, "bold"), fg=color,
                         bg="#131A37", anchor="w", justify="left")
        label.pack(fill="x", padx=18, pady=5)
        return label

    title = line(16, "#B4C6F3")
    step = line(21, "#7CE7D3")
    tip = line(16, "#FFFFFF")
    rows = [line(15, "#C5D4F6") for _ in PHASES]
    line(13, "#9CB2DB").configure(text="只数 F8，不录屏，不弹圆盘。关窗即停止。")
    start = time.monotonic()
    raw = binding = previous = None
    finished = False

    def publish(status):
        nonlocal previous
        data = dict(status=status, elevated=admin, target_in_front=test.in_front(),
                    registered_in_B=test.registered, completed_rounds=test.index,
                    rounds=dict(zip("ABC", test.totals())))
        if data != previous:
            scratch = folder / "summary.tmp"
            with scratch.open("x", encoding="utf8") as out:
                json.dump(data, out, indent=2)
            scratch.replace(folder / "summary.json")
            previous = data
        return list(data["rounds"].values())

    def stop(status="stopped"):
        nonlocal finished
        if finished:
            root.destroy()
            return
        finished = True
        with test.lock:
            test.active = False
        for listener in (binding, raw):
            if listener is not None:
                try:
                    listener.close()
                except RuntimeError:
                    status = "cleanup_failed"
        root.after(3000 if status != "stopped" else 0, root.destroy)
        title.configure(text="对照已结束")
        step.configure(text="三轮完成" if status == "complete" else "未完成 · 请查看汇总")
        tip.configure(text=status)
        publish(status)

    def refresh():
        nonlocal binding
        remaining = args.timeout - (time.monotonic() - start)
        if (folder / "stop").exists():
            return stop()
        if remaining <= 0:
            return stop("timeout")
        if windows_window_process_id(args.hwnd) != pid:
            return stop("target_changed")
        if not _alive(raw) or (test.index == 1 and not _alive(binding)):
            return stop("listener_failed")
        if test.advance(lambda: state.key_is_down(F8)):
            if test.index == 1:
                binding = WindowsGlobalHotkey("F8", on_pressed=lambda: test.note("hotkey"))
                try:
                    binding.start()
                except (OSError, RuntimeError):
                    return stop("registration_failed")
            elif test.index == 2:
                binding.close()
                binding = None
            else:
                clean = test.registered and test.rounds[1].hotkey == TAPS and all(
                    row.raw_up == TAPS and row.raw_down <= TAPS for row in test.rounds)
                return stop("complete" if clean else "inconclusive")
            test.arm(binding is not None)
        totals = publish("running")
        for name, label, item in zip("ABC", rows, totals):
            label.configure(text=f"{name}      按下 {item['raw_down']}       松开 {item['raw_up']}       热键 {item['hotkey']}")
        current = totals[test.index]
        n = max(current["raw_up"], current["hotkey"])
        title.configure(text=f"{'管理员' if admin else '普通权限'}   ·   仅游戏前台计数   ·   {int(remaining)} 秒")
        step.configure(text=f"{PHASES[test.index]}     {n} / {TAPS}")
        tip.configure(text="请切回游戏，等待此处变为按键提示" if not test.in_front() else
                      "请松开并等待，暂时不要按键" if n >= TAPS else "轻按 F8，间隔一秒，本轮共 3 次")
        root.after(60, tick)

    def tick():
        if not finished:
            try:
                refresh()
            except Exception:
                stop("diagnostic_failed")
                raise

    root.protocol("WM_DELETE_WINDOW", stop)
    try:
        raw = F8Only(test)
        test.arm(False)
        tick()
        root.mainloop()
    finally:
        if not finished:
            stop("listener_failed")


if __name__ == "__main__":
    main()
