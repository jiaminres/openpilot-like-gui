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
    monkeypatch.setattr(live, "WindowsGlobalHotkey", Mock(side_effect=lambda *args, **kwargs: Mock()))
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

    def report(state, reason="", generation="run1", **fields):
        data = dict(generation=generation, state=state, reason=reason, target="game.exe", **fields)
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
    segment_hotkey = overlay.segment_hotkey
    strip.report("auto_paused", "minimized")
    assert strip.stage() == "自动暂停" and "最小化" in strip.status() and "自动恢复" in strip.status()
    hotkey.close.assert_called_once()
    segment_hotkey.close.assert_called_once()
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


@pytest.mark.parametrize("state, started", [
    ("waiting", False), ("manual_paused", False), ("manual_paused", True), ("auto_paused", True),
])
def test_task_preset_writes_are_not_gated_by_foreground_or_previous_focus_report(
        strip, tmp_path, state, started):
    from guipilot.recorder.record_session import _consume_control_file_command

    overlay = strip.overlay
    app = page.RecordingPageMixin()
    app.live_recording_overlay = overlay
    path = tmp_path / "recorder_control.json"
    overlay.send_command = lambda command, data=None: app._send_recorder_control_command(
        path, "run1", command, data=data)
    overlay.quick_preset_notice = Mock()
    strip.foreground = 44
    strip.report(state, has_recorded=started)
    before = strip.stage()
    assert overlay.paused and overlay._has_recorded == started
    overlay._apply_quick_template(next(iter(live.TASK_PRESET_TEMPLATES)))
    assert overlay.quick_display_presets == live.DNF_TASK_PRESETS
    cmd = _consume_control_file_command(path, allowed={"set_intent_presets"}, control_generation="run1")
    assert cmd == "set_intent_presets" and cmd.data["values"] == list(live.DNF_TASK_PRESETS)
    assert not (tmp_path / "session.json").exists()
    strip.report(state, has_recorded=started)
    assert strip.stage() == before and overlay.paused
    assert overlay.quick_preset_notice.configure.call_args.kwargs["text"] == ("保存中" if started else "待开录保存")
    overlay.reader.refresh.return_value = live.LiveRecordingSnapshot((), (), (), live.DNF_TASK_PRESETS, "")
    if not started:
        # Append can expose last run's snapshot before this writer starts.
        strip.report(state, has_recorded=False)
        assert overlay.pending_intent_presets and not overlay._switch_task("不可提前切段")
        strip.foreground = 11
        strip.report("recording", has_recorded=True)
    else:
        strip.report(state, has_recorded=True)
        assert overlay.paused and strip.stage() == before
    assert overlay.pending_intent_presets is None
    assert overlay.quick_preset_notice.configure.call_args.kwargs["text"] == "已保存"
    assert not list(tmp_path.glob("*.command"))


def test_unconfirmed_template_can_be_retried_and_failed_send_never_looks_saved(strip):
    overlay = strip.overlay
    overlay.quick_preset_notice = Mock()
    strip.report("auto_paused")
    name = next(iter(live.TASK_PRESET_TEMPLATES))
    overlay.send_command.return_value = False
    overlay._apply_quick_template(name)
    assert not overlay.pending_intent_presets
    assert overlay.quick_preset_notice.configure.call_args.kwargs["text"] == "发送失败"
    overlay.send_command.return_value = True
    overlay._apply_quick_template(name)
    strip.now += 6.
    strip.report("auto_paused")
    assert overlay.quick_preset_notice.configure.call_args.kwargs["text"] == "未确认"
    overlay._apply_quick_template(name)
    assert overlay.send_command.call_count == 3 and overlay.paused
    assert overlay.quick_preset_notice.configure.call_args.kwargs["text"] == "保存中"


def test_f7_queues_exactly_one_unnamed_task_only_while_available(strip):
    overlay = strip.overlay
    strip.report("recording")
    bindings = {c.args[0]: c.kwargs["on_pressed"] for c in live.WindowsGlobalHotkey.call_args_list}
    assert set(bindings) == {"F7", "F8"}
    bindings["F7"]()
    overlay.post_ui_callback.assert_called_once_with(overlay._quick_new_task)
    overlay.post_ui_callback.call_args.args[0]()
    overlay.send_command.assert_called_once()
    command, payload = overlay.send_command.call_args.args
    assert command == "task_switch" and payload["user_instruction"] == ""
    assert not overlay.radial_window
    overlay.send_command.reset_mock()
    strip.foreground = 44
    overlay._quick_new_task()
    strip.report("auto_paused", "background")
    overlay._quick_new_task()
    overlay.send_command.assert_not_called()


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
    app._ask_initial_task = Mock(return_value=("--进入副本", False))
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
        assert "--initial-task=--进入副本" in argv
        if identified:
            assert argv[argv.index("--target-hwnd")+1] == "11"
            assert argv[argv.index("--target-pid")+1] == "22"
        else:
            assert "--target-hwnd" not in argv and "--target-pid" not in argv
    else:
        assert not page.subprocess.Popen.called and not app.show_control_window.called
        app._ask_initial_task.assert_not_called()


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
