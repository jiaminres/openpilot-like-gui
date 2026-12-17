"""Read-only recorder permission preflight, with no real game, UAC or recording."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder import capture_access as access
from guipilot.recorder import recording_page as page
from guipilot.recorder.desktop_geometry import _accepts_window_input

REGION = dict(left=-900, top=100, width=900, height=600)
BOUNDS = (-900, 100, 0, 700)


@pytest.mark.parametrize("style,extended,ok", [
    (0, 0, True), (0x08000000, 0, False), (0, 0x08000000, False),
    (0, 0x00080020, False), (0, 0x00080000, True),
])
def test_overlay_filter(style, extended, ok):
    assert _accepts_window_input(style, extended) is ok


def test_frontmost_game_beats_larger_background_and_tiny_corner_window():
    windows = [(2, 20, (-900, 100, -700, 260)), (3, 30, BOUNDS),
               (4, 40, (-1920, 0, 1920, 1200))]
    assert access.find_capture_target(BOUNDS, windows) == (3, 30)
    assert access.find_capture_target(BOUNDS, [(9, 99, BOUNDS), *windows]) == (9, 99)


def test_ambiguous_region_is_not_a_confirmed_match():
    assert access.find_capture_target(BOUNDS, ()) is None
    assert access.find_capture_target(BOUNDS, [(1, 10, (-900, 100, -450, 700)),
                                               (2, 20, (-450, 100, 0, 700))]) is None
    assert access.find_capture_target(BOUNDS, [(1, 10, (-590, 300, -300, 500)), (2, 20, BOUNDS)]) is None


@pytest.mark.parametrize("target,owner,status", [
    (0x3000, 200, "lower"), (0x2000, 200, "matched"), (0x1000, 200, "higher"),
    (None, 200, "unknown"), (0x2000, 230, "unknown"),
])
def test_ownership_checked_again_and_workbench_excluded(monkeypatch, target, owner, status):
    import psutil

    monkeypatch.setattr(access, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(access, "virtual_screen_bounds", lambda root: BOUNDS)
    windows = Mock(return_value=[(100, 200, BOUNDS)])
    monkeypatch.setattr(access, "visible_capture_windows", windows)
    monkeypatch.setattr(access, "windows_window_process_id", lambda h: owner)
    monkeypatch.setattr(access, "process_integrity", lambda pid: 0x2000 if pid == os.getpid() else target)
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(name=lambda: "game.exe"))
    report = access.check_capture_access(REGION)
    windows.assert_called_once_with(BOUNDS, excluded_process_id=os.getpid())
    assert report.status == status
    assert bool(report.warning()) == (status in ("lower", "unknown"))
    if status == "lower":
        assert "game.exe" in report.warning() and "普通权限" in report.warning()


def test_declined_warning_precedes_any_overlay_or_write(tmp_path, monkeypatch):
    app = page.RecordingPageMixin()
    app.recording_process = None
    app._restore_recording_directory = lambda: False
    app.root = Mock()
    app.status = Mock()
    path = tmp_path / "never-created"
    app._record_values = lambda: dict(output_dir=str(path), system_prompt="test", output_mode="continue")
    app._selected_viewport_geometry = lambda: REGION
    app._record_region_unavailable = False
    app._record_session_id = None
    app.show_control_window = Mock()
    check = Mock(return_value=access.CaptureAccess(0x2000, 0x3000, "game.exe"))
    monkeypatch.setattr(page, "check_capture_access", check)
    ask = Mock(return_value=False)
    monkeypatch.setattr(page.messagebox, "askyesno", ask)
    monkeypatch.setattr(page.messagebox, "showerror", Mock(side_effect=AssertionError))
    spawn = Mock(side_effect=AssertionError)
    monkeypatch.setattr(page.subprocess, "Popen", spawn)
    app.start_recording()
    check.assert_called_once_with(REGION)
    assert ask.call_args.kwargs["default"] == "no"
    app.root.withdraw.assert_not_called()
    app.show_control_window.assert_not_called()
    spawn.assert_not_called()
    assert not path.exists()
    check.return_value = access.CaptureAccess(0x3000, 0x3000, "game.exe", hwnd=37, pid=48)
    assert app._confirm_capture_access(REGION)
    assert check.call_count == 2 and ask.call_count == 1
    assert app._record_target == (37, 48)


def test_changed_target_requires_opt_in_even_if_privileges_match(monkeypatch):
    app = page.RecordingPageMixin()
    app.root = app.status = app.record_target_caption = Mock()
    app._remember_target_preview(access.CaptureAccess(0x2000, 0x2000, "game.exe", 11, 51))
    current = access.CaptureAccess(0x2000, 0x2000, "other.exe", 12, 52)
    monkeypatch.setattr(page, "check_capture_access", lambda _: current)
    ask = Mock(side_effect=[False, True])
    monkeypatch.setattr(page.messagebox, "askyesno", ask)
    assert not app._confirm_capture_access(REGION)
    assert app._record_target is None
    assert "other.exe" in ask.call_args.args[1] and ask.call_args.kwargs["default"] == "no"
    assert app._confirm_capture_access(REGION)
    assert app._record_target == (12, 52)
    assert app._confirm_capture_access(REGION)
    assert ask.call_count == 2
