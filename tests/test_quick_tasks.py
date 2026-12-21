"""Native Tk event routing, without touching the game, hotkeys or real recordings."""
from unittest.mock import Mock

import pytest
import tkinter as tk

from guipilot.recorder import live_annotation as live
from guipilot.recorder.quick_tasks import quick_panel_bounds


@pytest.fixture(scope="module")
def root():
    try:
        host = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    host.withdraw()
    yield host
    host.destroy()


@pytest.fixture
def panel(root, monkeypatch, tmp_path):
    errors = []
    monkeypatch.setattr(root, "report_callback_exception", lambda *args: errors.append(args[:2]))
    monkeypatch.setattr(live, "virtual_screen_bounds", lambda _: (0, 0, 2560, 1440))
    monkeypatch.setattr(live, "desktop_monitor_rectangles", lambda _: ((0, 0, 2560, 1440),))
    monkeypatch.setattr(tk.Misc, "focus_force", lambda self: None)
    monkeypatch.setattr(live, "WindowsGlobalHotkey", Mock(side_effect=AssertionError))
    overlay = live.LiveRecordingOverlay(
        root, session_dir=tmp_path, viewport=dict(left=539, top=259, width=1296, height=729),
        annotation_hotkey="F8", replacing_existing_session=False, send_command=Mock(return_value=True),
        post_ui_callback=root.after_idle, on_hotkey_changed=lambda _: None, show_in_screenshots=True)

    def new(**kwargs):
        win = tk.Toplevel(root, **kwargs)
        win.attributes("-alpha", 0)
        win.overrideredirect(True)
        return win

    overlay._create_overlay_window = new
    overlay.snapshot = live.LiveRecordingSnapshot((), (), (), ("主线副本", "重复刷图", "交付主线", ""), "")
    overlay._build_quick_panel()
    root.update()
    try:
        yield overlay
        root.update()
        assert not errors
    finally:
        overlay.close()
        root.update()


def mouse(panel, kind, index, *, dx=-18, dy=24):
    deck = panel.quick_deck
    deck.event_generate(f"<{kind}>", x=deck.winfo_width() + dx, y=deck.top(index) + dy)
    panel.root.update()


def test_drag_ghost_moves_under_pointer_and_only_final_drop_swaps_once(panel):
    deck = panel.quick_deck
    mouse(panel, "ButtonPress-1", 0)
    assert deck.source == deck.target == 0 and deck.find_withtag("ghost")
    panel._quick_new_task()
    panel.send_command.assert_not_called()
    mouse(panel, "B1-Motion", 1)
    assert deck.target == 1 and "重复刷图" in deck.itemcget("return-task", "text")
    initial = deck.bbox("ghost")
    items = deck.find_withtag("ghost")
    mouse(panel, "B1-Motion", 1, dy=49)
    assert deck.bbox("ghost")[1] == initial[1]+25 and deck.find_withtag("ghost") == items
    mouse(panel, "B1-Motion", 2)
    assert deck.target == 2 and "交付主线" in deck.itemcget("return-task", "text")
    assert "松开交换" in deck.itemcget("hint", "text")
    panel._render_quick_panel()
    assert deck.target == 2 and deck.values() == panel.snapshot.intent_text_presets
    panel.send_command.assert_not_called()
    mouse(panel, "ButtonRelease-1", 2)
    expected = ["交付主线", "重复刷图", "主线副本", ""]
    panel.send_command.assert_called_once_with("set_intent_presets", {"values": expected})
    assert deck.values() == tuple(expected) and not deck.find_withtag("ghost")
    assert tuple(item.user_instruction for item in panel._radial_action_items()[:4]) == tuple(expected)
    assert deck.source is deck.target is None


@pytest.mark.parametrize("how", ["outside", "same", "esc", "focus", "changed", "empty", "failed"])
def test_cancel_or_failed_drag_never_activates_a_task_or_replaces_data(panel, how):
    deck = panel.quick_deck
    original = deck.values()
    mouse(panel, "ButtonPress-1", 3 if how == "empty" else 1)
    mouse(panel, "B1-Motion", 2)
    if how == "outside":
        mouse(panel, "B1-Motion", 2, dx=20)
        assert deck.target is None and "取消" in deck.itemcget("hint", "text")
    elif how == "esc":
        panel._escape_quick_panel(None)
    elif how == "focus":
        deck.event_generate("<FocusOut>")
    elif how == "changed":
        original = ("变化", "旧文字", "测试", "")
        deck.set_slots(original, "")
    elif how == "failed":
        panel.send_command.return_value = False
    mouse(panel, "ButtonRelease-1", 1 if how == "same" else 2, dx=20 if how == "outside" else -18)
    if how == "failed":
        assert panel.send_command.call_count == 1 and panel.send_command.call_args.args[0] == "set_intent_presets"
    else:
        panel.send_command.assert_not_called()
    assert deck.values() == original and not deck.find_withtag("ghost")
    assert not panel.pending_intent_presets and panel.quick_edit_index is None


def test_empty_destination_and_click_hit_regions(panel):
    deck = panel.quick_deck
    mouse(panel, "ButtonPress-1", 0)
    mouse(panel, "B1-Motion", 3)
    assert "移入" in deck.itemcget("hint", "text")
    mouse(panel, "ButtonRelease-1", 3)
    assert deck.values() == ("", "重复刷图", "交付主线", "主线副本")
    mouse(panel, "ButtonPress-1", 3, dx=-90)
    mouse(panel, "ButtonRelease-1", 3, dx=-90)
    assert panel.send_command.call_args.args[0] == "task_switch"
    assert panel.send_command.call_args.args[1]["user_instruction"] == "主线副本"
    mouse(panel, "ButtonPress-1", 0, dx=-90)
    mouse(panel, "ButtonRelease-1", 0, dx=-90)
    assert panel.quick_edit_index == 0
    assert panel.send_command.call_count == 2


def test_long_multi_slot_edit_switches_and_saves_a_single_transaction(panel):
    panel.set_paused(True)
    window = panel.quick_window
    original_right = window.winfo_rootx() + window.winfo_width()
    mouse(panel, "ButtonPress-1", 1, dx=-45)
    mouse(panel, "ButtonRelease-1", 1, dx=-45)
    editor = panel.quick_editor_frame
    field = panel.quick_editor_entry
    assert field.cget("wrap") == "char" and field.winfo_height() > 260
    assert field.winfo_width() > 380 and window.winfo_rootx()+window.winfo_width() == original_right
    assert panel.quick_edit_index == 1 and not panel.quick_deck.winfo_ismapped()
    value = "跟随主线进入副本，击败领主。\n返回城镇交付任务并领取奖励。" * 25
    field.replace("1.0", "end-1c", value)
    panel.root.update()
    assert field.yview()[1] - field.yview()[0] < 1
    assert "•" in editor.buttons[1].cget("text")
    assert panel.quick_preset_notice.cget("text") == "未保存"
    panel._preset_feedback("已保存")
    assert panel.quick_preset_notice.cget("text") == "未保存"
    assert str(len(value)) in editor.count.cget("text")
    field.yview_moveto(.45)
    panel.root.update()
    editor.buttons[2]._command()
    panel.quick_editor_entry.replace("1.0", "end-1c", "交付主线\n领取奖励")
    panel.root.update()
    panel._render_quick_panel()
    panel._open_radial()
    assert panel.radial_window is None
    editor.buttons[1]._command()
    panel.root.update()
    assert panel.quick_editor_entry is field and field.get("1.0", "end-1c") == value
    assert field.yview()[0] > .2
    panel.send_command.assert_not_called()
    editor.save_button._command()
    panel.root.update()
    assert panel.paused and window.winfo_width() == 284
    assert panel.quick_editor_frame is None and panel.quick_deck.winfo_ismapped()
    assert panel.quick_preset_notice.cget("text") == "保存中"
    assert window.winfo_rootx() + window.winfo_width() == original_right
    expected = ("主线副本", value, "交付主线\n领取奖励", "")
    panel.send_command.assert_called_once_with("set_intent_presets", {"values": list(expected)})
    assert panel.quick_deck.values() == expected


def test_edit_cancel_undo_duplicate_and_saving_failure_keep_original(panel):
    before = panel.quick_deck.values()
    panel.quick_header.edit._command()
    panel.root.update()
    assert panel.quick_edit_index == 3
    editor = panel.quick_editor_frame
    field = panel.quick_editor_entry
    field.insert("1.0", "写入后撤销")
    field.edit_undo()
    assert editor.values() == before
    field.insert("1.0", "主线副本")
    panel.root.update()
    panel._save_quick_preset_edit()
    assert "重复" in editor.status.cget("text") and not panel.send_command.called
    field.replace("1.0", "end-1c", "回到城镇，打开地图")
    panel.root.update()
    panel.send_command.return_value = False
    panel._save_quick_preset_edit()
    assert "保存失败" in editor.status.cget("text")
    assert panel.quick_editor_entry.get("1.0", "end-1c") == "回到城镇，打开地图"
    panel._escape_quick_panel(None)
    assert panel.quick_editor_frame is None and panel.quick_deck.values() == before
    assert panel.send_command.call_count == 1


def test_metadata_arriving_during_edit_never_loses_another_slot(panel, monkeypatch):
    from dataclasses import replace
    panel._start_quick_preset_edit(0)
    panel.quick_editor_entry.insert("end-1c", "，优先主线")
    panel.snapshot = replace(panel.snapshot, intent_text_presets=("新内容", "任务二", "任务三", "任务四"))
    panel._render_quick_panel()
    confirm = Mock(return_value=False)
    monkeypatch.setattr(live.messagebox, "askyesno", confirm)
    panel._save_quick_preset_edit()
    panel.send_command.assert_not_called()
    assert panel.quick_editor_entry.get("1.0", "end-1c") == "主线副本，优先主线"
    confirm.return_value = True
    panel._save_quick_preset_edit()
    assert panel.quick_deck.values() == ("主线副本，优先主线", "任务二", "任务三", "任务四")


@pytest.mark.parametrize("x,expected", [(539, 478), (23, 307), (0, 284), (-1700, 478), (-1910, 294)])
def test_editor_grows_only_outward_on_the_same_monitor(x, expected):
    bounds = (x, 50, 284, 600)
    monitors = ((-1920, 0, 0, 1080), (0, 0, 2560, 1440))
    assert quick_panel_bounds(bounds, monitors) == bounds
    left, top, w, h = quick_panel_bounds(bounds, monitors, editing=True)
    assert w == expected and (left+w, top, h) == (x+284, 50, 600)
