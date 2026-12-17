"""F8 comparator tests: entirely simulated, no Windows listeners or real Tk roots."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.diagnostics import recorder_f8_ab as probe


def test_only_target_f8_edges_count_once(monkeypatch):
    front = [False]
    test = probe.Comparison(lambda: front[0])
    raw = probe.F8Only.__new__(probe.F8Only)
    raw.comparison = test
    test.arm(False)
    down = dict(vkey=probe.F8, flags=0, message=0x100)
    up = dict(vkey=probe.F8, flags=1, message=0x101)
    raw._on_raw_keyboard(**down)
    raw._on_raw_keyboard(**up)
    front[0] = True
    raw._on_raw_keyboard(vkey=65, flags=0, message=0x100)
    raw._on_raw_mouse(button_flags=1)
    assert test.rounds[0] == probe.Totals()
    raw._on_raw_keyboard(**down)
    raw._on_raw_keyboard(**down)
    raw._on_raw_keyboard(**up)
    assert test.rounds[0] == probe.Totals(1, 1, 0)
    parent = Mock()
    monkeypatch.setattr(probe.WindowsRawInputStatePoller, "_message_thread", parent)
    raw._message_thread(devices=("mouse", "keyboard"), ready_event=None)
    parent.assert_called_once_with(devices=("keyboard",), ready_event=None)


def test_interlock_and_late_notification(monkeypatch):
    t = [0.]
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: t[0]))
    test = probe.Comparison(lambda: True)
    test.arm(False)
    for _ in range(3):
        test.note("down")
        test.note("up")
    assert not test.advance(lambda: False)
    t[0] = 1.
    assert not test.advance(lambda: True)
    assert test.advance(lambda: False)
    with pytest.raises(RuntimeError):
        test.arm(False)
    test.arm(True)
    for edge in ("hotkey", "up", "up", "hotkey", "up"):
        test.note(edge)
    t[0] = 2.
    assert not test.advance(lambda: False)
    test.note("hotkey")
    assert test.rounds[1] == probe.Totals(0, 3, 3)
    assert not test.advance(lambda: False)
    t[0] = 3.
    assert test.advance(lambda: False)
    test.arm(False)
    test.note("hotkey")
    assert test.rounds[2] == probe.Totals()


@pytest.mark.parametrize("result", ("complete", "registration_failed", "timeout", "stopped", "inconclusive"))
def test_diagnostic_exit_and_cleanup(monkeypatch, tmp_path, result):
    import tkinter
    clock = [0.]
    listeners = []
    folder = tmp_path / "counter"
    queue = []

    class Listener:
        def __init__(self, *_args, **kwargs):
            self._thread = SimpleNamespace(is_alive=lambda: True)
            self._error = None
            self.notify = kwargs.get("on_pressed")
            self.closed = False
            listeners.append(self)

        def start(self):
            if result == "registration_failed":
                raise RuntimeError("busy")

        def close(self):
            self.closed = True

    def mainloop():
        for _ in range(20):
            if not queue:
                break
            tick = queue.pop(0)
            if result == "timeout":
                clock[0] = 20.
            elif result == "stopped":
                (folder / "stop").touch()
            elif test.active and not test.rounds[test.index].raw_up:
                for _ in range(3):
                    if test.index != 1:
                        test.note("down")
                    elif result != "inconclusive":
                        listeners[1].notify()
                    test.note("up")
            clock[0] += 1.
            tick()

    def make_raw(comparison):
        nonlocal test
        test = comparison
        return Listener()

    test = None
    root = Mock()
    root.mainloop = mainloop
    root.after = lambda ms, cb: queue.append(cb)
    monkeypatch.setattr(tkinter, "Tk", lambda: root)
    monkeypatch.setattr(tkinter, "Label", Mock())
    monkeypatch.setattr(probe, "F8Only", make_raw)
    monkeypatch.setattr(probe, "WindowsGlobalHotkey", Listener)
    monkeypatch.setattr(probe, "WindowsAsyncInputStateBackend", lambda: SimpleNamespace(key_is_down=lambda _: False))
    monkeypatch.setattr(probe, "configure_windows_dpi_awareness", lambda: True)
    monkeypatch.setattr(probe, "windows_process_is_admin", lambda: False)
    monkeypatch.setattr(probe, "windows_window_process_id", lambda hwnd: 76)
    monkeypatch.setattr(probe, "windows_foreground_window", lambda: 100)
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(probe.sys, "argv", ["test", "--hwnd", "100", "--out", str(folder), "--timeout", "15"])
    monkeypatch.setattr(probe, "sys", SimpleNamespace(platform="win32"))
    probe.main()
    output = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    assert output["status"] == result
    assert all(listener.closed for listener in listeners)
    if result == "complete":
        assert output["registered_in_B"] and output["completed_rounds"] == 3
        assert output["rounds"] == {
            "A": {"raw_down": 3, "raw_up": 3, "hotkey": 0},
            "B": {"raw_down": 0, "raw_up": 3, "hotkey": 3},
            "C": {"raw_down": 3, "raw_up": 3, "hotkey": 0},
        }
    if result == "registration_failed":
        assert not output["registered_in_B"]
