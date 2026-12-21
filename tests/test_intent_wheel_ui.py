"""Task wheel integration tests. No desktop input, captures, preferences or real hotkeys."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import tkinter as tk

from guipilot.recorder import live_annotation as live


@pytest.fixture(scope="module")
def _host_root():
    # Like the desktop client, use one Tcl/Tk interpreter for repeated F8
    # cycles. Destroy every wheel separately before the next test.
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


@pytest.fixture
def host(_host_root, monkeypatch):
    root = _host_root
    errors = []
    root.report_callback_exception = lambda typ, value, trace: errors.append(str(value))
    monkeypatch.setattr(live, "windows_activate_window", Mock())
    monkeypatch.setattr(live, "windows_set_cursor_position", Mock())
    monkeypatch.setattr(live, "WindowsGlobalHotkey", Mock(side_effect=AssertionError))
    try:
        yield root
        root.update()
        assert not errors
    finally:
        for window in root.winfo_children():
            window.destroy()


def key(name):
    # Plain Win32 number with NumLock enabled, previously treated as a modifier.
    return SimpleNamespace(keysym=name, state=8)


def test_preview_numbers_stage_on_release_and_do_not_arm_empty_editor(host):
    wheel = live.LiveRecordingOverlay.preview(host)
    host.update()
    send = wheel.send_command = Mock(wraps=wheel.send_command)
    wheel._wheel_key_down(key("2"))
    wheel._wheel_key_down(key("2"))
    assert wheel.radial_selected_index == 1 and not send.called
    wheel._wheel_key_up(key("2"))
    wheel._wheel_key_up(key("2"))
    send.assert_not_called()
    assert wheel._pending_wheel_task == (1, live.DNF_TASK_PRESETS[1])
    assert wheel.radial_actions[1].active
    wheel._show_radial_intent_editor()
    entry = wheel.radial_intent_entry
    wheel._confirm_radial_intent()
    assert wheel.radial_intent_error_label.cget("text") and wheel.radial_intent_entry is entry
    wheel._wheel_key_down(key("2"))
    wheel._wheel_key_up(key("2"))
    entry.insert("1.0", "任务2")
    wheel._confirm_radial_intent()
    send.assert_not_called()
    assert wheel._pending_wheel_task == (4, "任务2")
    assert wheel.radial_canvas is not None
    wheel._cancel_wheel()
    send.assert_called_once()
    assert send.call_args.args[1]["user_instruction"] == "任务2"


def test_empty_slot_and_right_click_preserve_numbers_and_current_task(host):
    wheel = live.LiveRecordingOverlay.preview(host, empty=True)
    send = wheel.send_command = Mock(wraps=wheel.send_command)
    wheel._wheel_key_down(key("4"))
    wheel._wheel_key_up(key("4"))
    assert not send.called and wheel._editing_slot == 3
    wheel.radial_intent_entry.insert("1.0", "甲")
    wheel._confirm_radial_intent()
    send.assert_called_once_with("set_intent_presets", {"values": ["", "", "", "甲"]})
    assert not wheel.snapshot.task_segments
    wheel._secondary_wheel(SimpleNamespace(widget=wheel.radial_canvas, x=wheel._wheel_size//2, y=40))
    wheel.radial_intent_entry.insert("1.0", "甲")
    wheel._confirm_radial_intent()
    assert "其他槽位" in wheel.radial_intent_error_label.cget("text")
    assert send.call_count == 1
    wheel._save_wheel_slot("乙")
    assert wheel.pending_intent_presets == ("乙", "", "", "甲")
    wheel._close_radial()


def test_mouse_release_requires_same_sector_and_center_keeps_wheel_open(host):
    wheel = live.LiveRecordingOverlay.preview(host)
    send = wheel.send_command = Mock(wraps=wheel.send_command)
    size = wheel._wheel_size
    top = SimpleNamespace(x=size//2, y=45)
    center = SimpleNamespace(x=size//2, y=size//2)
    outside = SimpleNamespace(x=size+120, y=200)
    wheel._on_radial_mouse_release(top)
    wheel._on_radial_mouse_press(top)
    wheel._on_radial_mouse_release(outside)
    wheel._on_radial_mouse_press(center)
    wheel._on_radial_mouse_release(top)
    assert not send.called and wheel.radial_window is not None
    unnamed = SimpleNamespace(x=round(size*.16), y=round(size*.578))
    wheel._on_radial_mouse_press(unnamed)
    wheel._on_radial_mouse_release(unnamed)
    send.assert_not_called()
    assert wheel._pending_wheel_task == (5, "")
    assert len(wheel.radial_actions) == 7
    assert wheel.radial_actions[5].active and wheel.radial_actions[5].enabled
    assert "未命名段" in wheel._preview_hint.cget("text")
    assert sum(a.active for a in wheel.radial_actions) == 1
    wheel._on_radial_mouse_press(center)
    wheel._on_radial_mouse_release(center)
    assert wheel.radial_window is not None and not send.called
    wheel._on_radial_mouse_press(unnamed)
    wheel._on_radial_mouse_release(unnamed)
    assert not any(a.active for a in wheel.radial_actions)
    assert wheel._pending_wheel_task is None
    wheel._cancel_wheel()
    assert wheel.radial_window is None and not send.called


@pytest.fixture
def live_wheel(host, tmp_path, monkeypatch):
    # Exercise the real (non-preview) code path without global hotkeys, input
    # injection, real screen capture, or recorder subprocesses.
    monkeypatch.setattr(live, "windows_cursor_position", Mock(return_value=(420, 350)))
    monkeypatch.setattr(live, "windows_foreground_window", lambda: 12345)
    monkeypatch.setattr(live, "windows_window_process_id", lambda _: -1)
    wheel = live.LiveRecordingOverlay(
        host, session_dir=tmp_path, viewport=dict(left=0, top=0, width=1280, height=720),
        annotation_hotkey="F8", replacing_existing_session=False, send_command=Mock(return_value=True),
        post_ui_callback=host.after_idle, on_hotkey_changed=lambda _: None, show_in_screenshots=True)
    wheel.snapshot = live.LiveRecordingSnapshot((), (), (), ("进图", "整理", "补给", "回城"), "")
    wheel._open_radial()
    host.update()
    wheel.send_command.assert_called_once_with("wheel_open", {"boundary_perf_ns": wheel._wheel_started_ns})
    wheel.send_command.reset_mock()
    live.windows_activate_window.reset_mock()
    yield wheel
    wheel._close_radial()


def tap(wheel, name):
    wheel._wheel_key_down(key(name))
    wheel._wheel_key_up(key(name))


def test_no_selection_on_reopen_or_escape_even_if_unnamed_task_already_active(live_wheel):
    wheel = live_wheel
    current = live.LiveTaskSegment("current", 0, None, "", "active", "#6699ee")
    wheel.snapshot = live.LiveRecordingSnapshot((), (), (current,), wheel.snapshot.intent_text_presets, "")
    wheel._sync_radial_actions()
    assert not any(a.active for a in wheel.radial_actions)
    tap(wheel, "Return")
    assert wheel._pending_wheel_task is None
    wheel._highlight(5)
    tap(wheel, "Return")
    assert wheel._pending_wheel_task == (5, "")
    tap(wheel, "Return")
    assert wheel._pending_wheel_task is None
    wheel._cancel_wheel()
    wheel.send_command.assert_called_once()
    assert "task" not in wheel.send_command.call_args.args[1]
    wheel._open_radial()
    assert not any(a.active for a in wheel.radial_actions)
    wheel._highlight(5)
    tap(wheel, "Return")
    wheel._quick_new_task()
    wheel.send_command.reset_mock()
    wheel.send_command.return_value = False
    wheel._cancel_wheel()
    assert wheel.radial_window is not None and wheel._pending_wheel_task == (5, "")
    wheel.send_command.return_value = True
    wheel._cancel_wheel()
    assert wheel.send_command.call_args.args[1]["task"] == ""


def test_four_slot_template_preserves_custom_presets_until_confirmed(live_wheel, monkeypatch):
    wheel = live_wheel
    template = next(iter(live.TASK_PRESET_TEMPLATES))
    confirm = Mock(return_value=False)
    monkeypatch.setattr(live.messagebox, "askyesno", confirm)
    wheel._apply_quick_template(template)
    wheel.send_command.assert_not_called()
    confirm.return_value = True
    wheel._apply_quick_template(template)
    wheel.send_command.assert_called_once_with("set_intent_presets", {"values": list(live.DNF_TASK_PRESETS)})
    assert wheel._current_intent_presets() == live.DNF_TASK_PRESETS
    assert wheel._pending_wheel_task is None
    wheel._apply_quick_template(template)
    assert wheel.send_command.call_count == 1 and confirm.call_count == 2


@pytest.mark.parametrize("phase", ["manual_paused", "auto_paused"])
def test_paused_four_slot_dropdown_applies_without_switching_or_changing_clock(
        host, tmp_path, monkeypatch, phase):
    from dataclasses import replace

    monkeypatch.setattr(live, "windows_foreground_window", lambda: None)
    monkeypatch.setattr(live, "windows_window_process_id", lambda hwnd: None)
    send = Mock(return_value=True)
    overlay = live.LiveRecordingOverlay(
        host, session_dir=tmp_path, viewport=dict(left=0, top=0, width=1280, height=720),
        annotation_hotkey="F8", replacing_existing_session=False, send_command=send,
        post_ui_callback=host.after_idle, on_hotkey_changed=lambda _: None, show_in_screenshots=True)
    def hidden(**kwargs):
        window = tk.Toplevel(host, **kwargs)
        window.withdraw()
        return window

    overlay._create_overlay_window = hidden
    overlay._focus_state = phase
    overlay._has_recorded = True
    overlay._sync_capture_controls()
    active = live.LiveTaskSegment("current", 0, None, "当前目标", "active", "#6699ee")
    overlay.snapshot = live.LiveRecordingSnapshot((), (), (active,), ("",)*4, "")
    overlay._build_quick_panel()
    host.update_idletasks()
    picker = overlay.quick_template_picker
    label = picker._var.get()
    assert label in ("套用模板", "模板") and picker._menu.index("end") == 0
    assert picker._menu.entrycget(0, "label") == "DNF 正式服 · 主线升级搬砖（游戏币）"
    before = overlay._live_end_ms()
    picker._menu.invoke(0)
    assert picker._var.get() == label
    assert overlay.quick_preset_notice.cget("text") == "保存中"
    send.assert_called_once_with("set_intent_presets", {"values": list(live.DNF_TASK_PRESETS)})
    assert tuple(row.text for row in overlay.quick_rows) == live.DNF_TASK_PRESETS
    assert tuple(a.user_instruction for a in overlay._radial_action_items()[:4]) == live.DNF_TASK_PRESETS
    overlay.reader.refresh = Mock(return_value=replace(overlay.snapshot, intent_text_presets=live.DNF_TASK_PRESETS))
    overlay._refresh()
    assert overlay.quick_preset_notice.cget("text") == "已保存"
    assert overlay.paused and overlay._focus_state == phase and overlay._live_end_ms() == before
    assert overlay.snapshot.task_segments == (active,)
    assert overlay._pending_wheel_task is None and not overlay.pending_intent_presets
    overlay.close()


def test_template_registry_selects_by_name_without_discarding_an_unsaved_draft(live_wheel, monkeypatch):
    wheel = live_wheel
    name, other = "测试任务模板", ("第一个", "第二个", "第三个", "第四个")
    monkeypatch.setitem(live.TASK_PRESET_TEMPLATES, name, other)
    wheel.snapshot = live.LiveRecordingSnapshot((), (), (), ("",)*4, "")
    wheel.quick_edit_index = 2
    wheel.quick_editor_frame = Mock(saved=("",)*4)
    wheel.quick_editor_frame.values.return_value = ("", "", "我的草稿", "")
    wheel.quick_header = wheel.quick_deck = wheel.quick_window = Mock()
    confirm = Mock(return_value=False)
    monkeypatch.setattr(live.messagebox, "askyesno", confirm)
    wheel._apply_quick_template(name)
    assert wheel.quick_edit_index == 2 and not wheel.send_command.called
    assert "未保存" in confirm.call_args.args[1] and confirm.call_args.kwargs["default"] == "no"
    confirm.return_value = True
    wheel._apply_quick_template(name)
    assert wheel._current_intent_presets() == other and wheel.quick_edit_index is None
    assert tuple(a.user_instruction for a in wheel.radial_actions[:4]) == other


def test_history_shows_eleven_numbered_tasks_and_keeps_inline_draft(live_wheel, host):
    wheel = live_wheel
    def invisible(**kwargs):
        top = tk.Toplevel(host, **kwargs)
        top.attributes("-alpha", 0.0)
        top.overrideredirect(True)
        return top

    wheel._create_overlay_window = invisible
    wheel._history_panel_geometry = lambda: (0, 0, 300, 422)
    wheel._build_history_panel()
    host.update()

    def render(n):
        segments = tuple(live.LiveTaskSegment(f"t{i}", i, i+1 if i+1 < n else None, "",
                                              "achieved" if i+1 < n else "active", "#6495ED")
                         for i in range(n))
        wheel.snapshot = live.LiveRecordingSnapshot((), (), segments, ("",)*4, "")
        wheel._render_history(wheel.snapshot)
        host.update()

    render(5)
    assert wheel._history_scrollbar.winfo_ismapped()
    wheel.history_canvas.yview_moveto(1)
    wheel._start_edit_task("t1")
    host.update()

    def find_entry(widget):
        if isinstance(widget, tk.Entry):
            return widget
        for child in widget.winfo_children():
            found = find_entry(child)
            if found is not None:
                return found

    entry = find_entry(wheel.history_content)
    entry.insert(0, "城镇任务草稿")
    render(11)
    assert entry.get() == "城镇任务草稿"
    assert wheel._history_count.cget("text") == "11"
    assert len(wheel.history_content.winfo_children()) == 11
    assert wheel._history_cards["t10"][1].grid_info()["row"] == 0
    assert wheel.history_canvas.yview()[0] == 0
    assert wheel._history_scrollbar.winfo_ismapped()
    wheel._cancel_task_text_edit()
    wheel.history_canvas.yview_moveto(1)
    host.update()
    assert wheel.history_canvas.yview()[1] == 1


def test_live_tap_hotkey_then_select_repeatedly_then_escape(live_wheel):
    wheel = live_wheel
    window, canvas = wheel.radial_window, wheel.radial_canvas
    tap(wheel, "F8")
    assert wheel.radial_window is window and not wheel.send_command.called
    tap(wheel, "Down")
    tap(wheel, "Down")
    wheel._on_radial_leave(None)
    tap(wheel, "Return")
    assert wheel._pending_wheel_task == (1, "整理")
    assert wheel.radial_window is window and wheel.radial_canvas is canvas
    # A reader refresh must not change a pending choice.
    active = live.LiveTaskSegment("task1", 0, None, "整理", "active", "#6699ee")
    wheel.snapshot = live.LiveRecordingSnapshot((), (), (active,), wheel.snapshot.intent_text_presets, "")
    wheel._sync_radial_actions()
    assert wheel.radial_actions[1].active and wheel.radial_actions[-1].enabled
    assert wheel.radial_selected_index == 1
    tap(wheel, "Down")
    tap(wheel, "Return")
    assert wheel._pending_wheel_task == (2, "补给")
    tap(wheel, "4")
    assert wheel._pending_wheel_task == (3, "回城")
    wheel._open_radial()
    live.windows_cursor_position.assert_called_once()
    live.windows_set_cursor_position.assert_not_called()
    live.windows_activate_window.assert_not_called()
    assert wheel.radial_window is window and wheel.radial_selected_index == 3
    wheel._wheel_key_down(key("Return"))
    wheel._begin_wheel_exit(None)
    wheel._wheel_key_up(key("Return"))
    wheel.send_command.assert_not_called()
    wheel._cancel_wheel()
    wheel._close_radial()
    assert wheel.radial_window is None
    wheel.send_command.assert_called_once()
    assert wheel.send_command.call_args.args[0] == "wheel_close"
    assert wheel.send_command.call_args.args[1]["task"] == "回城"
    live.windows_set_cursor_position.assert_called_once_with((420, 350))
    live.windows_activate_window.assert_called_once_with(12345)


def test_live_unnamed_and_custom_editor_never_dismiss_wheel(live_wheel):
    wheel = live_wheel
    window = wheel.radial_window
    canvas = wheel.radial_canvas
    top = SimpleNamespace(widget=canvas, x=wheel._wheel_size//2, y=42)
    center = SimpleNamespace(widget=canvas, x=wheel._wheel_size//2, y=wheel._wheel_size//2)
    wheel._on_radial_mouse_press(top)
    wheel._on_radial_mouse_release(top)
    assert wheel._pending_wheel_task == (0, "进图")
    wheel._on_radial_mouse_press(center)
    wheel._on_radial_mouse_release(center)
    wheel._secondary_wheel(center)
    assert wheel.radial_window is window and not wheel.send_command.called
    tap(wheel, "Up")
    assert wheel.radial_selected_index == 6
    tap(wheel, "Up")
    assert wheel.radial_selected_index == 5
    tap(wheel, "Return")
    assert wheel._pending_wheel_task == (5, "")
    active = live.LiveTaskSegment("t", 0, None, "", "active", "#6699ee")
    wheel.snapshot = live.LiveRecordingSnapshot((), (), (active,), wheel.snapshot.intent_text_presets, "")
    wheel._sync_radial_actions()
    assert wheel.radial_actions[5].active
    tap(wheel, "Down")
    assert wheel.radial_selected_index == 6
    tap(wheel, "Down")
    assert wheel.radial_selected_index == 0
    tap(wheel, "Up")
    tap(wheel, "Up")
    tap(wheel, "Return")
    assert wheel._pending_wheel_task is None
    wheel.send_command.assert_not_called()
    assert wheel.radial_window is window and wheel.radial_canvas is canvas
    wheel._highlight(4)
    tap(wheel, "Return")
    entry = wheel.radial_intent_entry
    entry.insert("1.0", "继续收集材料")
    wheel._confirm_radial_intent()
    assert wheel.radial_window is window and wheel.radial_canvas is not None
    assert wheel._pending_wheel_task == (4, "继续收集材料")
    wheel.send_command.assert_not_called()
    tap(wheel, "Return")
    assert wheel._pending_wheel_task is None
    tap(wheel, "1")
    wheel._show_radial_intent_editor(1)
    wheel._quick_new_task()
    wheel.send_command.assert_not_called()
    wheel._cancel_wheel()
    assert wheel.radial_window is None
    wheel.send_command.assert_called_once()
    assert wheel.send_command.call_args.args[0] == "wheel_close"
    assert "task" not in wheel.send_command.call_args.args[1]
    live.windows_set_cursor_position.assert_called_once_with((420, 350))
    live.windows_activate_window.assert_called_once_with(12345)


def test_silent_switch_does_not_change_task_and_failed_send_is_not_shown(live_wheel):
    wheel = live_wheel
    remembered = wheel.snapshot
    wheel._stage_text = Mock()
    wheel.send_command.return_value = False
    tap(wheel, "5")
    assert not wheel._context_only and wheel.radial_actions[6].label == "静默"
    wheel.send_command.return_value = True
    wheel._wheel_key_down(key("5"))
    wheel._wheel_key_down(key("5"))
    assert not wheel._context_only
    wheel._wheel_key_up(key("5"))
    wheel.send_command.assert_called_with("set_context_only", {"enabled": True})
    assert wheel._context_only and wheel.radial_actions[6].label == "恢复监督"
    assert wheel.snapshot is remembered and wheel.radial_window is not None
    wheel._cancel_wheel()
    assert wheel._stage_text.configure.call_args.kwargs["text"] == "静默中"
    wheel._open_radial()
    tap(wheel, "1")
    assert wheel._context_only
    tap(wheel, "KP_5")
    wheel.send_command.assert_called_with("set_context_only", {"enabled": False})
    assert not wheel._context_only
    wheel._cancel_wheel()
    assert wheel._stage_text.configure.call_args.kwargs["text"] == "录制中"


def test_wheel_freezes_clock_once_for_all_edits_and_resumes_at_esc(live_wheel, monkeypatch):
    wheel = live_wheel
    wheel._close_radial()
    wheel.send_command.reset_mock()
    wheel.visible_clock_base_ms = 0
    wheel.visible_clock_anchor_perf = 100.
    clock = SimpleNamespace(ns=100_300_000_000)
    monkeypatch.setattr(live, "time", SimpleNamespace(
        perf_counter_ns=lambda: clock.ns, perf_counter=lambda: clock.ns / 1e9,
        monotonic=lambda: clock.ns / 1e9))
    wheel._stage_text = Mock()
    wheel._open_radial()
    assert wheel._stage_text.configure.call_args.kwargs["text"] == "标注中"
    assert not wheel.paused and wheel._live_end_ms() == 300
    clock.ns += 3_000_000_000
    wheel._open_radial()
    wheel._show_radial_intent_editor(1)
    wheel._show_wheel()
    tap(wheel, "3")
    clock.ns += 2_000_000_000
    assert wheel._live_end_ms() == 300
    wheel._cancel_wheel()
    assert wheel._stage_text.configure.call_args.kwargs["text"] == "录制中"
    clock.ns += 100_000_000
    assert wheel._live_end_ms() == 400
    commands = [item.args for item in wheel.send_command.call_args_list]
    assert commands[0] == ("wheel_open", {"boundary_perf_ns": 100_300_000_000})
    assert commands[1] == ("wheel_close", {"boundary_perf_ns": 105_300_000_000, "task": "补给",
                                          "color": live.TASK_COLORS[len(wheel.snapshot.task_segments)]})
    assert len(commands) == 2


def test_manually_paused_wheel_and_preview_never_send_clock_commands(live_wheel, host):
    wheel = live_wheel
    wheel._close_radial()
    wheel.set_paused(True)
    before = wheel._live_end_ms()
    wheel.send_command.reset_mock()
    wheel._open_radial()
    wheel._cancel_wheel()
    wheel.send_command.assert_not_called()
    assert wheel.paused and wheel._live_end_ms() == before
    demo = live.LiveRecordingOverlay.preview(host)
    assert demo._wheel_started_ns is None
    demo.send_command = Mock()
    demo._cancel_wheel()
    demo.send_command.assert_not_called()


def test_clock_command_failure_is_not_a_silent_pause_or_resume(live_wheel):
    wheel = live_wheel
    wheel._close_radial()
    wheel.send_command.reset_mock()
    wheel.send_command.side_effect = [False, True, OSError("not writable"), True]
    wheel._open_radial()
    assert wheel.radial_window is None and wheel._wheel_started_ns is None
    wheel._open_radial()
    frozen = wheel._live_end_ms()
    window = wheel.radial_window
    wheel._begin_wheel_exit(None)
    wheel._cancel_wheel()
    assert wheel.radial_window is window and not wheel._wheel_exiting
    assert wheel._live_end_ms() == frozen and "Esc" in wheel._wheel_clock_error
    wheel._cancel_wheel()
    assert wheel.radial_window is None and wheel._wheel_started_ns is None
    assert [item.args[0] for item in wheel.send_command.call_args_list] == [
        "wheel_open", "wheel_open", "wheel_close", "wheel_close"]


def test_wheel_build_failure_balances_successful_open(live_wheel, monkeypatch):
    wheel = live_wheel
    wheel._close_radial()
    wheel.send_command.reset_mock()
    monkeypatch.setattr(wheel, "_show_wheel", Mock(side_effect=tk.TclError("render")))
    with pytest.raises(tk.TclError, match="render"):
        wheel._open_radial()
    assert wheel.radial_window is None and wheel._wheel_started_ns is None
    assert [item.args[0] for item in wheel.send_command.call_args_list] == ["wheel_open", "wheel_close"]


def test_wheel_open_is_published_before_mapping_or_activating_its_hwnd(live_wheel, monkeypatch):
    wheel = live_wheel
    wheel._close_radial()
    wheel.send_command.reset_mock()
    configure = wheel._configure_overlay_window

    def verify(window, **kwargs):
        assert window.state() == "withdrawn"
        wheel.send_command.assert_called_once_with("wheel_open", {"boundary_perf_ns": wheel._wheel_started_ns})
        configure(window, **kwargs)

    monkeypatch.setattr(wheel, "_configure_overlay_window", verify)
    wheel._open_radial()
    assert wheel.radial_window.winfo_viewable()


@pytest.mark.parametrize("closing", ["closed", "finishing"])
def test_shutdown_does_not_publish_to_dead_or_finishing_recorder(live_wheel, closing):
    setattr(live_wheel, closing, True)
    live_wheel._close_radial()
    live_wheel.send_command.assert_not_called()
    assert live_wheel.radial_window is None and live_wheel._wheel_started_ns is None
