"""Synthetic WinEvent timelines only; no switch, input, recording or real hook."""
from types import SimpleNamespace
import ctypes
import threading

import pytest

from guipilot.recorder import foreground_watch as watcher


def _api(*, window=123, owner=456, valid=True, minimized=False, visible=True):
    def pid(_target, result):
        result._obj.value = owner
        return 99 if owner else 0

    api = watcher._Windows.__new__(watcher._Windows)
    api.w = SimpleNamespace(DWORD=ctypes.c_uint32)
    api.user = SimpleNamespace(
        IsWindow=lambda _: valid, IsIconic=lambda _: minimized,
        IsWindowVisible=lambda _: visible, GetForegroundWindow=lambda: window,
        GetWindowThreadProcessId=pid,
    )
    return api


@pytest.mark.parametrize(("settings", "reason"), [
    ({}, "active"), ({"window": 124}, "background"), ({"window": None}, "unknown"),
    ({"owner": 0}, "unknown"), ({"owner": 457}, "closed"), ({"valid": False}, "closed"),
    ({"minimized": True}, "minimized"), ({"visible": False}, "background"),
])
def test_foreground_requires_the_same_visible_hwnd_and_pid(settings, reason):
    assert _api(**settings).query(123, 456) == reason


@pytest.fixture
def watch(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(watcher, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    monitor = watcher.TargetWatch(123, 456)
    monitor._api = _api()
    assert monitor.poll() == ("active", 10.0)
    return monitor, now


def test_short_switch_preserves_first_loss_and_last_return(watch):
    monitor, now = watch
    now[0] = 20.
    monitor._notify("background", 11.3)
    monitor._notify("active", 11.4)
    monitor._notify("minimized", 12.2)
    monitor._notify("active", 17.3)
    assert monitor.poll() == ("background", 11.3)
    assert monitor.poll() == ("active", 17.3)
    monitor._notify("background", 16.)  # delayed from a sealed interval
    assert monitor.poll() == ("active", 17.3)


def test_same_tick_away_and_back_is_not_erased(watch):
    monitor, now = watch
    now[0] = 11.
    monitor._notify("background", 10.5)
    monitor._notify("active", 10.5)
    assert monitor.poll() == ("background", 10.5)
    assert monitor.poll() == ("active", 10.5)


def test_return_requires_synchronous_confirmation(watch):
    monitor, now = watch
    monitor._notify("minimized", 10.2)
    monitor._api = _api(minimized=True)
    now[0] = 12.
    assert monitor.poll() == ("minimized", 10.2)
    monitor._notify("active", 12.1)
    monitor._api = _api(window=None)
    now[0] = 13.
    assert monitor.poll() == ("unknown", 13.)
    now[0] = 14.
    monitor._api = _api()
    assert monitor.poll() == ("active", 14.)


def test_no_fabricated_margin_when_hooks_missing(watch):
    monitor, now = watch
    monitor._api = _api(window=321)
    now[0] = 14.601
    assert monitor.poll() == ("background", 14.601)
    now[0] = 15.002
    assert monitor.poll() == ("background", 14.601)
    monitor._api = _api()
    assert monitor.poll() == ("active", 15.002)


def test_foreground_event_alone_cannot_override_identity(watch):
    monitor, now = watch
    monitor._notify("active", 10.1)
    monitor._api = _api(owner=77)
    now[0] = 11.
    assert monitor.poll() == ("closed", 11.)
    monitor._api = _api()
    assert monitor.poll() == ("closed", 11.)


@pytest.mark.parametrize("native", (True, False))
def test_loss_immediately_before_close_cuts_at_the_earlier_boundary(watch, native):
    monitor, now = watch
    monitor._notify("background", 10.3)
    if native:
        monitor._notify("closed", 10.7)
    else:
        monitor._api = _api(valid=False)
    now[0] = 11.
    assert monitor.poll() == ("closed", 10.3)


def test_native_destroy_targets_only_the_registered_window(watch):
    monitor, now = watch
    event = watcher._event_reason
    assert event(123, watcher._DESTROY, 124, 0, 0) is None
    assert event(123, watcher._DESTROY, 123, -4, 0) is None
    assert event(123, watcher._DESTROY, 123, 0, 1) is None
    assert event(123, watcher._FOREGROUND, 124, 0, 0) == "background"
    assert event(123, watcher._FOREGROUND, 123, 0, 0) == "active"
    assert event(123, watcher._HIDE, 123, 0, 0) == "background"
    assert event(123, watcher._MINIMIZE_START, 123, 0, 0) == "minimized"
    monitor._notify(event(123, watcher._DESTROY, 123, 0, 0), 10.4)
    now[0] = 11.
    monitor._notify("active", 10.5)
    assert monitor.poll() == ("closed", 10.4)


@pytest.mark.parametrize("broken", [True, False])
def test_hook_thread_lifecycle_and_query_fallback(monkeypatch, broken):
    finished = threading.Event()
    backend = _api()

    def worker(hwnd, pid, notify, ready, stop):
        assert (hwnd, pid) == (123, 456)
        if broken:
            raise OSError("no hooks")
        ready.set()
        stop.wait(timeout=2)
        finished.set()

    backend.watch = worker
    monkeypatch.setattr(watcher, "_Windows", lambda: backend)
    monkeypatch.setattr(watcher, "sys", SimpleNamespace(platform="win32"))
    monitor = watcher.TargetWatch(123, 456)
    monitor.start()
    try:
        monitor.start()
        assert monitor.poll()[0] == "active"
    finally:
        monitor.close()
    monitor.close()
    assert monitor.poll()[0] == "closed" and not monitor._thread.is_alive()
    assert finished.is_set() != broken


def test_import_and_safe_unknown_without_windows(monkeypatch):
    monkeypatch.setattr(watcher, "sys", SimpleNamespace(platform="linux"))
    monitor = watcher.TargetWatch(123, 456)
    monitor.start()
    assert monitor.poll()[0] == "unknown"
    monitor.close()
    with pytest.raises(ValueError):
        watcher.TargetWatch(0, 456)
