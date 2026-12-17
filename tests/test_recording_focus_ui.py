"""Control strip state and process arguments, with no real input, capture or hotkeys."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder import live_annotation as live
from guipilot.recorder import recording_page as page
from guipilot.recorder.capture_access import CaptureAccess


VIEWPORT = dict(left=0, top=0, width=1000, height=600)


@pytest.fixture
def strip(tmp_path, monkeypatch):
    ctx = SimpleNamespace(now=1., foreground=11)
    monkeypatch.setattr(live, "virtual_screen_bounds", lambda root: (0, 0, 1920, 1080))
    monkeypatch.setattr(live, "windows_foreground_window", lambda: ctx.foreground)
    monkeypatch.setattr(live, "windows_window_process_id", lambda hwnd: {11: 22, 44: 55}.get(hwnd))
    for name in ("windows_set_cursor_position", "windows_activate_window", "windows_cursor_position"):
        monkeypatch.setattr(live, name, Mock(side_effect=AssertionError(name)))
    monkeypatch.setattr(live, "WindowsGlobalHotkey", Mock())
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: ctx.now, monotonic=lambda: ctx.now))
    overlay = live.LiveRecordingOverlay(
        Mock(), session_dir=tmp_path, viewport=VIEWPORT, annotation_hotkey="F8",
        replacing_existing_session=False, send_command=Mock(return_value=True),
        post_ui_callback=Mock(), on_hotkey_changed=Mock(), show_in_screenshots=True,
        control_file=tmp_path/"recorder_control.json", control_generation="run1",
        record_target=(11, 22), target_name="game.exe",
    )
    for method in ("_build_top_bar", "_build_quick_panel", "_build_history_panel", "_build_timeline_panel"):
        setattr(overlay, method, Mock())
    for button in ("pause_button", "resume_button", "finish_button", "hotkey_button",
                   "_stage_text", "_stage_dot", "status_label", "elapsed_label"):
        setattr(overlay, button, Mock())
    overlay.reader.refresh = Mock(return_value=None)
    overlay.start()
    ctx.overlay = overlay
    ctx.status = lambda: overlay.status_label.configure.call_args.kwargs["text"]
    ctx.stage = lambda: overlay._stage_text.configure.call_args.kwargs["text"]

    def report(state, reason="", generation="run1"):
        data = dict(generation=generation, state=state, reason=reason, target="game.exe")
        (tmp_path/"recorder_control.json.focus.json").write_text(json.dumps(data), encoding="utf-8")
        overlay._refresh()

    ctx.report = report
    yield ctx
    overlay.close()


def test_initial_wait_auto_pause_recovery_and_hotkey_cleanup(strip):
    overlay = strip.overlay
    assert strip.stage() == "等待中" and "game.exe" in strip.status()
    overlay._open_radial()
    assert not overlay.send_command.called and not live.WindowsGlobalHotkey.called
    strip.now = 11.
    strip.report("recording", generation="expired")
    assert overlay._live_end_ms() == 0
    strip.report("recording")
    assert strip.stage() == "录制中" and overlay.global_hotkey is not None
    strip.now = 12.25
    strip.foreground = 44
    overlay._open_radial()  # guarded against hotkeys queued just before Alt-Tab
    hotkey = overlay.global_hotkey
    strip.report("auto_paused", "minimized")
    assert strip.stage() == "自动暂停" and "最小化" in strip.status() and "自动恢复" in strip.status()
    hotkey.close.assert_called_once()
    assert overlay.resume_button.configure.call_args.kwargs["state"] == "disabled"
    assert overlay.pause_button.configure.call_args.kwargs["state"] == "normal"
    overlay._send_lifecycle_command("resume")
    assert not overlay.send_command.called
    strip.now = 40.
    strip.report("closed", "closed", generation="expired")
    assert overlay._live_end_ms() == 1250 and not overlay.finishing
    strip.foreground = 11
    strip.report("recording")
    assert "已自动恢复" in strip.status()
    assert overlay.global_hotkey is not None
    strip.now = 40.1
    assert overlay._live_end_ms() == 1350
    timer = overlay.refresh_after_id
    overlay.close()
    overlay.root.after_cancel.assert_called_once_with(timer)
    assert overlay.refresh_after_id is None
    assert not overlay.send_command.called


def test_manual_hold_overrides_old_focus_report_and_resume_still_waits(strip):
    overlay = strip.overlay
    strip.report("recording")
    strip.now = 2.
    strip.foreground = 44
    strip.report("auto_paused", "background")
    overlay.set_paused(True)
    strip.report("auto_paused", "background")
    assert strip.stage() == "手动暂停" and overlay.global_hotkey is None
    strip.report("manual_paused", "manual")
    assert overlay.resume_button.configure.call_args.kwargs["state"] == "normal"
    strip.now = 3.
    overlay.set_paused(False)
    strip.report("manual_paused", "manual")
    assert strip.stage() == "等待中"
    strip.report("auto_paused", "background")
    assert strip.stage() == "自动暂停"
    strip.now = 12.
    assert overlay._live_end_ms() == 1000
    strip.foreground = 11
    strip.report("recording")
    strip.now = 12.25
    assert overlay._live_end_ms() == 1250


def test_wheel_keeps_frozen_time_and_target_close_cannot_restore_a_dead_window(strip):
    overlay = strip.overlay
    strip.report("recording")
    strip.now = 1.5
    overlay.radial_window = Mock()
    overlay.radial_restore_foreground_window = 11
    overlay.radial_restore_cursor_position = (10, 15)
    overlay._wheel_started_ns = 1_500_000_000
    strip.now = 6.
    strip.report("auto_paused", "background")
    assert not overlay.paused and "冻结" in strip.status()
    strip.report("closed", "closed")
    assert "已关闭" in strip.status()
    assert overlay.global_hotkey is None
    assert overlay.finishing and overlay.radial_window is None and overlay._live_end_ms() == 500
    assert not overlay.send_command.called


@pytest.mark.parametrize("identified,confirm", [(False, False), (False, True), (True, True)])
def test_gui_launch_passes_validated_target_or_explicit_region_only(tmp_path, monkeypatch, identified, confirm):
    app = page.RecordingPageMixin()
    app.recording_process = None
    app._restore_recording_directory = lambda: False
    app.root = app.status = app.start_button = Mock()
    app._record_values = lambda: dict(output_dir=str(tmp_path), system_prompt="test", output_mode="continue")
    app._selected_viewport_geometry = lambda: VIEWPORT
    app._record_region_unavailable = False
    app._record_session_id = None
    app._record_target = (77, 88)  # stale previous target may never escape
    app.show_control_window = Mock()
    access = CaptureAccess(0x2000, 0x2000, "game.exe", 11, 22) if identified else CaptureAccess(0x2000, None)
    monkeypatch.setattr(page, "check_capture_access", lambda rect: access)
    ask = Mock(return_value=confirm)
    monkeypatch.setattr(page.messagebox, "askyesno", ask)
    monkeypatch.setattr(page.messagebox, "showerror", Mock(side_effect=AssertionError))
    monkeypatch.setattr(page, "threading", SimpleNamespace(Thread=Mock()))
    monkeypatch.setattr(page, "subprocess", Mock())
    app.start_recording()
    if not identified:
        assert "不会自动暂停" in ask.call_args.args[1] and ask.call_args.kwargs["default"] == "no"
        assert app._record_target is None
    else:
        assert not ask.called
    if confirm:
        argv = page.subprocess.Popen.call_args.args[0]
        if identified:
            assert argv[argv.index("--target-hwnd")+1] == "11"
            assert argv[argv.index("--target-pid")+1] == "22"
        else:
            assert "--target-hwnd" not in argv and "--target-pid" not in argv
    else:
        assert not page.subprocess.Popen.called and not app.show_control_window.called


@pytest.mark.parametrize("closed", [True, False])
def test_zero_frame_stop_never_inspects_an_older_session(tmp_path, closed):
    app = page.RecordingPageMixin()
    app.root = Mock()
    app.status = Mock()
    app.quality_panel = Mock()
    app.start_button = Mock()
    app._stop_recording_process_poll = app.close_control_window = app._set_output_mode = Mock()
    app.active_control_generation = "new"
    data = dict(ok=True, control_generation="new", output_dir=str(tmp_path), recording_not_started=True,
                recording_metrics={"target_closed": closed}, step_count=0, event_count=0)
    app.recording_finished(tmp_path, 0, process_output="warning\n" + json.dumps(data, indent=2))
    assert not app.quality_panel.request.called
    assert "未开始录制" in app.status.set.call_args.args[0]
    assert page._recording_stop_status(json.dumps(data), tmp_path, "wrong") == (False, False)
