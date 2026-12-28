"""The real Tk view, mapped transparently. Never registers hotkeys, captures or sends input."""
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.execution_ui import panel_placement, check_selection
from guipilot.recorder.execution_keys import HeldKeys
from guipilot.mission.dialogue import ConversationStore, Message
from tests.test_execution_client import armed_config


@pytest.fixture(scope="module")
def workbench():
    from guipilot.recorder.app import build_arg_parser
    from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"requires Tk: {exc}")
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    try:
        gui = GuiRecorderDesktopApp(root, build_arg_parser().parse_args(["--start-tab", "execution"]))
        gui.switch_page("execution")
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1180x760+0+0")
        root.deiconify()
        root.update()
        yield gui
        assert not errors
    finally:
        root.destroy()


@pytest.fixture
def app(workbench,tmp_path,monkeypatch):
    gui=workbench
    gui.worker_ready=gui.turn_active=gui.execution_stop_requested=gui._pausing=False
    gui.execution_process=None
    gui._return_to_setup()
    gui.chat_store=ConversationStore(tmp_path/"chat")
    gui.new_conversation()
    gui.execution_target_hwnd.set("")
    gui._target=None
    gui.turn_id=0
    gui._pending_turn=None
    gui._worker_error=""
    gui.root.update()
    return gui


def ready(app, tmp_path):
    setup = armed_config(tmp_path)
    app.execution_model_path.set(str(setup.model_path))
    app._loading_path = tmp_path
    app.execution_process = SimpleNamespace(poll=lambda: None)
    app.execution_generation = "current"
    app._worker_event("current", {"event":"loaded"})
    app.execution_windows = {"game":dict(hwnd=123, pid=99, title="game", left=10, top=10, width=800, height=600)}
    app.execution_window_label.set("game")
    app.select_execution_window()
    app._command = Mock()


def test_continuous_chat_and_control_defaults(app, tmp_path):
    assert not app.execution_task.get()
    assert not hasattr(app,"execution_arm_check") and not hasattr(app,"execution_arm_entry")
    assert not hasattr(app, "execution_action_protocol_label")
    assert app.execution_action_button.cget("state") == "disabled"
    ready(app, tmp_path)
    app.execution_composer.insert("end","继续主线\n直到疲劳用完")
    app.root.update()
    cfg = app._execution_config()
    assert not hasattr(app, "execution_duration")
    assert not hasattr(cfg, "max_wall_seconds") and not hasattr(cfg, "steps")
    assert cfg.task == "继续主线\n直到疲劳用完"
    assert cfg.mission and cfg.rescue.mode == "off"
    assert not hasattr(cfg, "arming_phrase") and not hasattr(cfg, "allow_real_input")
    assert app.execution_action_button.winfo_height() > 20 and app.execution_log.winfo_height() > 100
    assert app.execution_action_button.cget("state") == "normal"


def test_send_requires_model_target_scene_and_nonempty_message_without_extra_confirmation(app, tmp_path):
    ready(app, tmp_path)
    app.execution_task.set("  ")
    assert app.execution_action_button.cget("state") == "disabled"
    app.execution_task.set("整理窗口")
    assert app.execution_action_button.cget("state") == "normal"
    app.execution_target_hwnd.set("")
    assert app.execution_action_button.cget("state") == "disabled"
    app.select_execution_window()
    app.worker_ready = False
    app._sync_execution_controls()
    assert app.execution_action_button.cget("state") == "disabled"
    app._worker_event("current", {"event":"loaded"})
    assert app.execution_action_button.cget("state") == "normal"
    app.execution_system_text.delete("1.0","end")
    app.root.update()
    assert app.execution_action_button.cget("state") == "disabled"
    app.execution_system_text.insert("end", "新提示")
    app.root.update()
    assert app.execution_action_button.cget("state") == "normal"
    app._command.assert_not_called()


def test_one_compact_action_switches_modes_and_does_not_send_a_draft_on_pause(app, tmp_path):
    ready(app, tmp_path)
    pane = app.main_chat
    button = pane.action
    assert pane.empty.winfo_ismapped() and pane.placeholder.winfo_ismapped()
    assert not pane.scroll.winfo_ismapped()
    # tk.Misc.send is a built-in Tcl method, not a second button.
    assert "pause" not in vars(pane) and "send" not in vars(pane)
    app.execution_task.set("继续")
    app.root.update()
    assert button.master == pane.input_shell and not pane.placeholder.winfo_ismapped()
    assert button.cget("text") == "发送" and button.cget("state") == "normal"
    assert pane.composer.winfo_x()+pane.composer.winfo_width() < button.winfo_x()
    assert 32 <= button.winfo_width() <= 46
    app.turn_active = True
    app._sync_execution_controls()
    assert pane.action is button and button.cget("text") == "暂停"
    button._on_return(None)
    assert app._pausing and button.cget("state") == "disabled"
    app._command.assert_called_once_with({"command":"pause"})
    app._worker_event("current",dict(event="paused",id=0,reason="pause"))
    assert button.cget("text") == "发送" and button.cget("state") == "normal"
    assert app.execution_task.get()=="继续"
    app._command.assert_called_once()


def test_message_box_grows_without_covering_action_and_shrinks_after_clear(app):
    pane=app.main_chat
    before=pane.input_shell.winfo_height()
    pane.composer.insert("end","第一行")
    pane._newline(None)
    pane.composer.insert("end","第二行\n第三行\n第四行")
    app.root.update()
    assert app.execution_task.get()=="第一行\n第二行\n第三行\n第四行"
    assert pane.input_shell.winfo_height()>before
    app.execution_task.set("这是一条很长的消息，需要换行。" * 60)
    app.root.update()
    assert pane.input_shell.winfo_height() == pane._line_height * 6 + 24
    assert pane.composer.winfo_x()+pane.composer.winfo_width() < pane.action.winfo_x()
    assert pane.action.winfo_y()+pane.action.winfo_height()==pane.input_shell.winfo_height()-8
    app.execution_task.set("")
    app.root.update()
    assert pane.input_shell.winfo_height()==before
    assert pane.composer.get("1.0","end-1c")==""


def test_two_sends_same_worker_no_old_replies_or_auto_resume(app, tmp_path, monkeypatch):
    from guipilot.recorder import execution_page
    from guipilot.executor import window_guard
    ready(app, tmp_path)
    child = app.execution_process
    monkeypatch.setattr(execution_page, "windows_activate_window", Mock())
    monkeypatch.setattr(execution_page, "desktop_monitor_rectangles", lambda _: [(0,0,1920,1080)])
    monkeypatch.setattr(window_guard, "WindowsWindowStateBackend", lambda: SimpleNamespace(
        snapshot=lambda _: window_guard.WindowSnapshot(123,99,(10,10,810,610),123)))
    monkeypatch.setattr(execution_page.messagebox,"showerror",lambda *a,**kw: pytest.fail(str(a)))
    monkeypatch.setattr(execution_page.messagebox, "askyesno", lambda *a, **kw: pytest.fail("unexpected confirmation"))
    monkeypatch.setattr(app, "_scope_dialog", lambda *_: pytest.fail("ordinary sends do not change rules"))
    monkeypatch.setattr(app, "_show_panel", Mock())
    app.execution_task.set("执行主线")
    app.execution_action_button._on_return(None)
    assert app.turn_active and app._command.call_args.args[0]["id"] == 1
    assert "arming_phrase" not in app._command.call_args.args[0]
    assert "allow_real_input" not in app._command.call_args.args[0]
    assert {"seconds", "steps"}.isdisjoint(app._command.call_args.args[0])
    app._worker_event("current", {"event":"intent","id":1,"text":"检查任务"})
    app.pause_for_typing()
    app._command.assert_called_with({"command":"pause"})
    app._worker_event("current", {"event":"paused","id":1,"reason":"hotkey"})
    assert not app.turn_active and app.worker_ready and app.execution_process is child
    app.execution_task.set("先整理背包")
    app.start_execution()
    request = app._command.call_args.args[0]
    assert request["id"] == 2
    assert [item["kind"] for item in request["chat"]["messages"]] == ["user","intent","user"]
    app._worker_event("current", {"event":"paused","id":1,"reason":"focus_lost"})
    app._worker_event("old", {"event":"intent","id":2,"text":"旧指令"})
    assert app.turn_active and app.chat.last.text == "先整理背包"
    app._worker_event("current", {"event":"message","id":2,"message":{"kind":"question","text":"哪一页？","options":["第一页"]}})
    app._worker_event("current", {"event":"paused","id":2,"reason":"waiting"})
    assert app.chat_store.load(app.chat.uid).last.kind == "question"
    assert app.main_chat.choice_box.winfo_children()
    assert "检查任务" in app.execution_log.get("1.0","end")
    assert not app.turn_active
    uid = app.chat.uid
    app.new_conversation()
    assert not app.chat.messages and app.execution_action_button.cget("state")=="disabled"
    app.show_conversation(app.chat_store.load(uid))
    app._command.assert_called_with({"command":"clear"})
    assert not app.turn_active and app.chat.last.kind=="question"


def test_target_changed_after_selection_cannot_send_to_new_process(app, tmp_path, monkeypatch):
    from guipilot.recorder import execution_page
    from guipilot.executor import window_guard
    ready(app, tmp_path)
    monkeypatch.setattr(window_guard, "WindowsWindowStateBackend", lambda: SimpleNamespace(
        snapshot=lambda _: window_guard.WindowSnapshot(123, 777, (10,10,810,610),123)))
    error = Mock()
    monkeypatch.setattr(execution_page.messagebox, "showerror", error)
    activate = Mock()
    monkeypatch.setattr(execution_page, "windows_activate_window", activate)
    app.execution_task.set("继续主线")
    app.execution_action_button._on_return(None)
    error.assert_called_once()
    assert app._target is None and app.execution_action_button.cget("state") == "disabled"
    assert not app.turn_active and not app.chat.messages and app.execution_task.get()=="继续主线"
    activate.assert_not_called()
    app._command.assert_not_called()


def test_new_chat_clears_draft_but_keeps_target_without_auto_send(app, tmp_path):
    ready(app, tmp_path)
    app._save_message(Message("user","新目标"))
    app.execution_task.set("旧草稿")
    app.new_conversation()
    assert not app.execution_task.get() and not app.turn_active
    assert app.execution_action_button.cget("state") == "disabled"
    app.execution_task.set("新指令")
    assert app.execution_action_button.cget("state") == "normal"
    app._command.assert_called_once_with({"command":"clear"})


def test_placement_depends_on_right_edge_not_just_area():
    screens = [(-1920,0,0,1080),(0,0,1920,1080)]
    a = panel_placement((-1832,100,1296,729), screens)
    assert not a.floating and -536 < a.left < 0
    assert panel_placement((1600,200,310,400), screens).floating
    assert panel_placement((0,0,1920,1080), screens).floating
    with pytest.raises(ValueError):
        check_selection(dict(left=10,top=20,width=640,height=480),(0,0,300,100))


def test_caps_keep_independent_chord_slots_and_ignore_pure_motion():
    k = HeldKeys()
    k.apply(("RIGHT","X"),(),None,1)
    assert {v[1] for v in k.entries.values()} == {1}
    k.apply(("RIGHT",),(),None,1.1)
    assert [r[:2] for r in k.visible(1.23)] == [("RIGHT",0)]
    k.apply(("RIGHT",),("left",),None,1.3)
    k.apply(("RIGHT",),("left",),None,1.35)
    assert k.entries["mouse:left"][1] == 1.3
    k.apply((),(),None,1.4)
    assert not list(k.visible(1.7))
    k.apply((),(),(0,-1),2)
    assert "wheel:下" in k.entries and not list(k.visible(2.3))


def test_inline_keys_stay_under_one_intent_without_reflow_or_history(app):
    pane = app.main_chat
    log = pane.log
    app._save_message(Message("user", "开始主线"))
    app.root.update()
    empty = dict(keys=(), buttons=(), wheel=None)
    pressed = dict(empty, keys=("RIGHT", "X"))
    pane.show_keys(empty)  # Only cursor movement, no blank field.
    assert not log.window_names() and not pane.keys.winfo_ismapped()
    before = pane.composer.winfo_y()
    pane.show_keys(pressed)
    app.root.update()
    assert log.window_names() == (str(pane.keys),)
    assert log.get("1.0", str(pane.keys)).endswith("开始主线\n")
    position = log.index(str(pane.keys))
    y = pane.keys.winfo_y()
    assert y > 0 and pane.keys.winfo_ismapped()
    assert abs(pane.keys._positions[0] - pane.keys._positions[1]) >= 45
    for event in (empty, pressed, dict(empty, keys=("RIGHT",))):
        pane.show_keys(event)
        app.root.update()
        assert log.index(str(pane.keys)) == position and pane.keys.winfo_y() == y
    start = pane.keys.keys.entries["RIGHT"][1]
    app._save_message(Message("intent","继续向右前进"))
    app.root.update()
    assert pane.keys.winfo_y() > y
    assert log.get("1.0",str(pane.keys)).endswith("继续向右前进\n")
    assert log.window_names() == (str(pane.keys),)
    assert pane.keys.keys.entries["RIGHT"][1] == start
    assert pane.composer.winfo_y() == before
    pane.hide_keys()
    app.root.update()
    assert not log.window_names() and not pane.keys.winfo_ismapped()
    assert pane.keys.winfo_exists()
    pane.show_keys(dict(empty, buttons=("left",)))
    app.root.update()
    assert pane.keys.winfo_ismapped() and "mouse:left" in pane.keys.keys.entries
    app._save_message(Message("reply","已到达。"))
    assert not log.window_names() and not pane.keys.keys.entries
    assert [m.kind for m in app.chat_store.load(app.chat.uid).messages] == ["user","intent","reply"]


def test_inline_keys_scroll_with_text_without_pulling_reader_back(app):
    pane = app.main_chat
    for i in range(14):
        app._save_message(Message("user" if i==0 else "intent", f"第 {i} 条消息，查看当前任务"))
    app.root.update()
    event = dict(keys=("X",),buttons=(),wheel=None)
    pane.show_keys(event)
    app.root.update()
    assert pane.keys.winfo_ismapped()
    assert pane.keys.winfo_y()+pane.keys.winfo_height() <= pane.log.winfo_height()
    pane.log.yview_moveto(0)
    app.root.update()
    assert not pane.keys.winfo_ismapped()
    pane.show_keys(dict(event, keys=()))
    app._save_message(Message("intent","下一条意图"))
    app.root.update()
    assert pane.log.yview()[0] == 0
    assert not pane.keys.winfo_ismapped()
    pane.log.see("end")
    app.root.update()
    assert pane.keys.winfo_ismapped()
    assert pane.log.get("1.0",str(pane.keys)).endswith("下一条意图\n")
    pane.hide_keys()


@pytest.mark.parametrize("floating", [False,True])
def test_real_detached_window_and_hud_lifecycle(app, tmp_path, monkeypatch, floating):
    from guipilot.recorder import execution_page
    ready(app, tmp_path)
    actual = tk.Toplevel
    def invisible(*args,**kwargs):
        win = actual(*args,**kwargs)
        win.withdraw()
        win.attributes("-alpha",0)
        original=win.attributes
        win.attributes=lambda *args: original("-alpha",0) if args and args[0]=="-alpha" else original(*args)
        return win
    monkeypatch.setattr(execution_page.tk,"Toplevel",invisible)
    monkeypatch.setattr(execution_page,"windows_exclude_window_from_capture",lambda _:True)
    monkeypatch.setattr(execution_page,"passthrough",lambda _:True)
    app._placement=panel_placement((0,0,1920 if floating else 1000,720),[(0,0,1920,1080)])
    app.turn_active=True
    app.turn_id=1
    app._save_message(Message("user","开始"))
    app._show_panel(running=True)
    app.root.update()
    assert app.root.state()=="withdrawn" and (app._hud is not None)==floating
    app._worker_event("current",dict(event="keys",id=1,keys=["RIGHT","X"],buttons=[],wheel=None))
    keys=app._hud_keys if floating else app._side.keys
    assert len(keys.keys.entries)==2
    app._worker_event("current",dict(event="paused",id=1,reason="hotkey"))
    app.root.update()
    assert app._hud is None and app._overlay.winfo_ismapped()
    assert not app._side.keys.keys.entries and app._side.action.cget("state")=="disabled"
    app._side.composer.insert("end","继续")
    app.root.update()
    assert app.execution_task.get()=="继续"
    app._close_side()
    app.root.update()
    assert app._overlay is None and app.root.state()!="withdrawn"
    assert len(app._panes)==1 and app.execution_composer.get("1.0","end-1c")=="继续"
