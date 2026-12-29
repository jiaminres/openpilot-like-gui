"""Directory-bound GUI settings and an end-to-end append without capturing the desktop."""
import tkinter as tk
from unittest.mock import patch

import pytest

from guipilot.capture import GuiInputSnapshot, iter_recording_steps, load_recording_session
from guipilot.recorder import execution_page, record_session, recording_page
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
from guipilot.recorder.desktop_widgets import RoundedButton
from guipilot.recorder.prompt_templates import COMMON_OPERATIONS, RECORDING_PROMPT_TEMPLATES, recording_system_prompt
from guipilot.recorder.recording_config import (
    build_launch_config_from_values, build_record_session_argv,
)
from tests.test_record_session import (
    FakeFrameSource, SequenceInputPoller, _args, run_test_recording_session,
)


def record(args):
    return run_test_recording_session(
        args,
        frame_source=FakeFrameSource(width=args.capture_width, height=args.capture_height),
        input_poller=SequenceInputPoller([
            GuiInputSnapshot(0., 30, 40),
            GuiInputSnapshot(.120, 30, 40, keys_down=("KEY_A",), capture_reason="key_press"),
            GuiInputSnapshot(.235, 30, 40, capture_reason="key_release"),
        ]),
    )


def create(path, prompt, fps, mib, left=10):
    args = _args(path, system_prompt=prompt, capture_width=200, capture_height=130,
                 left=left, top=20, overwrite=True)
    args.continuous_capture_fps = fps
    args.capture_max_buffer_mib = mib
    record(args)


def test_cli_restores_only_omitted_capture_options(tmp_path):
    folder = tmp_path / "existing"
    create(folder, "已有", 60, 192, left=-225)

    def resolve(*options):
        args = record_session.build_arg_parser().parse_args(
            ["--output-dir", str(folder), "--system-prompt", "已有", *options])
        record_session._restore_cli_capture_options(args)
        return args

    original = resolve()
    assert original.continuous_capture_fps == 60 and original.capture_max_buffer_mib == 192
    assert original.mouse_move_interval_ms == 100
    assert resolve("--mouse-move-interval-ms", "0").mouse_move_interval_ms == 0
    assert record_session._region_from_args(original).bbox == (-225, 20, -25, 150)
    changed = resolve("--continuous-capture-fps", "120", "--capture-max-buffer-mib", "512",
                      "--viewport-left", "20", "--viewport-top", "30",
                      "--viewport-width", "300", "--viewport-height", "150")
    assert changed.continuous_capture_fps == 120 and changed.capture_max_buffer_mib == 512
    assert record_session._region_from_args(changed).bbox == (20, 30, 320, 180)
    with pytest.raises(ValueError):
        record_session._validate_args(resolve("--viewport-left", "5"))
    fresh = resolve("--overwrite")
    assert fresh.continuous_capture_fps == 120 and fresh.capture_max_buffer_mib == 512
    assert record_session._region_from_args(fresh) is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda typ, value, trace: errors.append(str(value))
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    monkeypatch.setattr(recording_page, "virtual_screen_bounds", lambda _: (-800, 0, 1920, 1080))
    monkeypatch.setattr(recording_page.messagebox, "showerror", lambda title, msg: errors.append(msg))
    app = None

    def launch(directory, *options):
        nonlocal app
        args = build_arg_parser().parse_args(["--output-dir", str(directory), *options])
        app = GuiRecorderDesktopApp(root, args)
        root.update()
        return app

    try:
        yield launch
    finally:
        if app is None:
            root.destroy()
        else:
            app.on_close()
        assert not errors


def test_directory_switch_and_change_capture_settings(client, tmp_path):
    first, second, empty = tmp_path / "甲", tmp_path / "乙", tmp_path / "新"
    create(first, "甲的提示词", 60, 192, left=-235)
    create(second, "乙的提示词", 90, 256)
    original = {name: (first/name).read_bytes() for name in ("session.json", "steps.jsonl", "events.jsonl")}
    other_session = (second / "session.json").read_bytes()
    app = client(first)
    assert app.system_prompt.get() == "甲的提示词"
    assert app.desktop_viewport_rect == (-235, 20, -35, 150)
    assert float(app.recording_continuous_capture_fps.get()) == 60
    assert app.recording_capture_max_buffer_mib.get() == "192"
    app.system_prompt.set("未保存的甲文本")
    with patch.object(recording_page.filedialog, "askdirectory", return_value=str(second)):
        app.choose_output_dir()
    assert app.record_prompt_text.get("1.0", "end-1c") == "乙的提示词"
    assert app.desktop_viewport_rect == (10, 20, 210, 150)
    assert float(app.recording_continuous_capture_fps.get()) == 90
    assert app.recording_capture_max_buffer_mib.get() == "256"
    app.system_prompt.set("未保存的乙文本")
    app.output_dir.set(str(empty))
    assert app.system_prompt.get() == ""
    assert app.record_prompt_text.get("1.0", "end-1c") == ""
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert app.recording_move_entry.entry.get() == "100"
    assert not empty.exists()
    app.output_dir.set(str(first))
    app.root.update()
    assert app.system_prompt.get() == "甲的提示词"
    assert (second / "session.json").read_bytes() == other_session
    assert (first / "session.json").read_bytes() == original["session.json"]

    assert app.recording_prediction_window_ms.get() == "500"
    app.recording_prediction_window_ms.set("750")
    app.recording_move_entry.entry.delete(0, "end")
    app.recording_move_entry.entry.insert(0, "60")
    app.recording_continuous_capture_fps.set("120")
    app.recording_capture_max_buffer_mib.set("384")
    app.desktop_viewport_rect = (15, 30, 275, 210)
    assert not app._restore_recording_directory()
    config = build_launch_config_from_values(app._record_values())
    with patch.object(recording_page.messagebox, "askyesno", return_value=True) as confirm:
        assert app._confirm_recording_prompt(config)
        confirm.assert_called_once()  # Scene-only source needs approval before adding the visible reference.
    argv = build_record_session_argv(config, app._selected_viewport_geometry())
    assert "--event-main-frame-window-ms" not in argv
    assert argv[argv.index("--prediction-window-ms") + 1] == "750"
    assert argv[argv.index("--mouse-move-interval-ms") + 1] == "60"
    assert not any("lead" in value for value in argv)
    payload = record(record_session.build_arg_parser().parse_args(argv[3:]))
    assert payload["step_count"] == 4 and payload["event_count"] == 4
    data = load_recording_session(first)["session"]
    settings = data["recorder"]["continuous_capture"]
    assert settings["frames_per_second"] == 120
    assert settings["prediction_window_ms"] == 750
    assert settings["mouse_move_interval_ms"] == 60
    assert settings["max_buffer_bytes"] == 384 * 1024**2
    assert "main_frame_window_ms" not in settings
    assert data["capture"]["region"] == dict(left=15, top=30, width=260, height=180)
    assert data["system_prompt"] == recording_system_prompt("甲的提示词")
    for name in ("steps.jsonl", "events.jsonl"):
        assert (first/name).read_bytes().startswith(original[name])
    for step in iter_recording_steps(first):
        obs = step["input_observation"]
        assert not {"pre_event_window_met", "pre_event_target_window_us"}.intersection(obs)
        if obs["frame_role"] == "event_primary":
            assert obs["pre_event_frame_age_us"] == 5000
    app.output_dir.set(str(second))
    app.output_dir.set(str(first))
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert app.recording_capture_max_buffer_mib.get() == "384"
    assert app.recording_prediction_window_ms.get() == "750"
    assert app.recording_mouse_move_interval_ms.get() == "60"
    restored = record_session.build_arg_parser().parse_args(["--output-dir", str(first), "--system-prompt", "甲"])
    record_session._restore_cli_capture_options(restored)
    assert restored.mouse_move_interval_ms == 60
    assert app.desktop_viewport_rect == (15, 30, 275, 210)


def test_prompt_override_requires_confirmation_and_stays_with_initial_path(client, tmp_path):
    folder = tmp_path / "existing"
    create(folder, "旧提示", 60, 256)
    orig = (folder / "session.json").read_bytes()
    app = client(folder, "--recording-continuous-capture-fps", "120",
                 "--recording-capture-max-buffer-mib", "512", "--system-prompt", "新提示")
    assert app.system_prompt.get() == "新提示"
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert app.recording_capture_max_buffer_mib.get() == "512"
    with patch.object(recording_page.messagebox, "askyesno", return_value=False) as confirm, \
            patch.object(app, "show_control_window") as show:
        app.start_recording()
        confirm.assert_called_once()
        assert "已有样本" in confirm.call_args.args[1]
        show.assert_not_called()
    assert app.recording_process is None and (folder / "session.json").read_bytes() == orig
    assert app.system_prompt.get() == "新提示"
    with patch.object(recording_page.messagebox, "askyesno", return_value=True):
        assert app._confirm_recording_prompt(build_launch_config_from_values(app._record_values()))
    app.output_dir.set(str(tmp_path / "new"))
    assert app.system_prompt.get() == ""
    app.output_dir.set(str(folder))
    assert app.system_prompt.get() == "旧提示"
    assert float(app.recording_continuous_capture_fps.get()) == 60
    assert app.recording_capture_max_buffer_mib.get() == "256"


def test_execution_shares_scene_templates_but_not_recording_or_chat_drafts(client, tmp_path):
    from guipilot.mission.dialogue import TOOLS, ConversationStore, Message
    from guipilot.recorder.prompt_templates import split_recording_prompt

    app = client(tmp_path / "素材")
    app.switch_page("execution")
    app.chat_store = ConversationStore(tmp_path / "对话")
    app.system_prompt.set(recording_system_prompt("录制草稿"))
    name, full = next(iter(RECORDING_PROMPT_TEMPLATES.items()))
    _, scene = split_recording_prompt(full)
    assert "<intention>" not in full.lower() and "</intention>" not in full.lower()
    assert full.count("<think>") == full.count("</think>") == 1
    assert "本组完整操作：" not in full and "不给正文加标签" in full
    picker = app.execution_prompt_templates
    editor = app.execution_system_text
    assert picker._choices == app.record_prompt_templates._choices == tuple(RECORDING_PROMPT_TEMPLATES)
    assert picker._menu.entrycget(0, "label") == name
    with patch.object(execution_page.messagebox, "askyesno", return_value=False) as confirm:
        picker._menu.invoke(0)
        assert editor.get("1.0", "end-1c") == app.chat.scene == scene
        assert app.chat.system() == full
        picker._menu.invoke(0)
        confirm.assert_not_called()
        editor.insert("end", "我的修改")
        picker._menu.invoke(0)
        confirm.assert_called_once()
        assert picker._var.get() == "套用模板"
        assert editor.get("1.0", "end-1c") == scene + "我的修改"
    for message in (Message("user", "开始"), Message("rule_question", "允许吗？"),
                    Message("grant", "只选中角色"), Message("rule", "只选中角色")):
        app.chat.append(message)
    with patch.object(execution_page.messagebox, "askyesno", return_value=True):
        picker._menu.invoke(0)
    assert app.chat.system() == full + "\n\n【本会话授权规则】\n只选中角色"
    assert app.system_prompt.get() == recording_system_prompt("录制草稿")
    assert app.execution_process is None and not app.turn_active
    app.chat_store.save(app.chat)
    uid = app.chat.uid
    app.new_conversation()
    assert app.chat.scene == scene and not app.chat.messages and not app.chat.rules
    app.execution_system_text.insert("end", "本轮专用指令")
    app.new_conversation()
    assert app.chat.scene == execution_page.SYSTEM_PROMPT and app.chat.system().endswith(TOOLS)
    app.show_conversation(app.chat_store.load(uid))
    assert app.chat.scene == editor.get("1.0", "end-1c") == scene
    assert app.chat.rules == "只选中角色"


def test_choose_leveling_template_edit_record_and_reload(client, tmp_path):
    from guipilot.data.session_training import load_window_turns

    folder = tmp_path / "dnf"
    app = client(folder)
    assert app.system_prompt.get() == ""
    selector = app.record_prompt_templates
    name, = RECORDING_PROMPT_TEMPLATES
    assert selector._menu.index("end") == 0
    assert selector._menu.entrycget(0, "label") == name == "DNF 正式服 · 主线升级"
    selector._menu.invoke(0)
    app.root.update()
    scene = app.record_prompt_text.get("1.0", "end-1c")
    assert "通用操作" not in scene
    value = COMMON_OPERATIONS + "\n\n" + scene
    assert value == RECORDING_PROMPT_TEMPLATES[name] == app._record_values()["system_prompt"]
    assert "<intention>" not in value.lower() and "</intention>" not in value.lower()
    assert "本组完整操作：" not in value and "0至999" in value and "[x,y]" in value
    assert all(term in value for term in ("通用操作", "正式服", "主线", "格兰之森", "重力之泉"))
    assert "确定不穿戴且无需保留后，直接出售给 NPC 商店" in scene
    assert "来源或用途不明的物品不卖" in scene and "玩家交易、拍卖行交易" in scene
    assert "NPC 商店" not in COMMON_OPERATIONS
    assert "键盘：" in value and "时长码" in value and "滚轮" in value
    assert "切换子任务或仅写推导时" in value and "默认合并 820 毫秒" in value
    preview = app._show_recording_prompt()
    assert preview.cget("state") == "disabled" and preview.tag_ranges("locked")
    preview.delete("1.0", "end")
    assert preview.get("1.0", "end-1c") == value
    preview.winfo_toplevel().destroy()
    assert not folder.exists()
    with patch.object(recording_page.messagebox, "askyesno") as confirm:
        selector._menu.invoke(0)
        confirm.assert_not_called()
    assert app.system_prompt.get() == value
    app.record_prompt_text.insert("end", "\n本次角色：测试")
    app.root.update()
    edited = value + "\n本次角色：测试"
    config = build_launch_config_from_values(app._record_values())
    assert config.system_prompt == edited
    argv = build_record_session_argv(config, dict(left=10, top=20, width=200, height=130))
    record(record_session.build_arg_parser().parse_args(argv[3:]))
    saved = load_recording_session(folder)["session"]["system_prompt"]
    assert saved == edited
    for ms in (500, 750, 1000):
        turns, _ = load_window_turns((folder,), ms)
        assert turns and {t.system_prompt for t in turns} == {edited}
    app.output_dir.set(str(tmp_path / "other"))
    assert app.system_prompt.get() == ""
    app.output_dir.set(str(folder))
    assert app.system_prompt.get() == edited
    assert app.record_prompt_text.get("1.0", "end-1c") == scene + "\n本次角色：测试"
    assert app._record_values()["system_prompt"] == edited


def test_template_can_be_declined_and_never_silently_changes_a_session(client, tmp_path):
    folder = tmp_path / "existing"
    create(folder, "原场景", 60, 256)
    original = (folder / "session.json").read_bytes()
    app = client(folder)
    app.record_prompt_text.insert("end", "，未保存的修改")
    app.root.update()
    menu = app.record_prompt_templates._menu
    with patch.object(recording_page.messagebox, "askyesno", return_value=False) as ask:
        menu.invoke(0)
        assert ask.call_args.kwargs["default"] == "no"
    assert app.system_prompt.get() == recording_system_prompt("原场景，未保存的修改")
    assert app.record_prompt_templates._var.get() == app.record_template_label
    with patch.object(recording_page.messagebox, "askyesno", return_value=True):
        menu.invoke(0)
    assert app.system_prompt.get() == next(iter(RECORDING_PROMPT_TEMPLATES.values()))
    with patch.object(recording_page.messagebox, "askyesno", return_value=False) as ask:
        app.start_recording()
        assert "已有样本" in ask.call_args.args[1]
    assert app.recording_process is None and (folder / "session.json").read_bytes() == original


def test_blank_prompt_points_at_template_without_starting(client, tmp_path):
    folder = tmp_path / "empty"
    app = client(folder)
    app.system_prompt.set("  \n ")
    with patch.object(recording_page.messagebox, "showerror") as error, patch.object(app, "show_control_window") as show:
        app.start_recording()
        assert app.record_template_label in error.call_args.args[1]
        show.assert_not_called()
    assert not folder.exists()


def test_initial_task_dialog_requires_explicit_choice_and_cancels_before_writing(client, tmp_path, monkeypatch):
    folder = tmp_path / "session"
    app = client(folder, "--system-prompt", "角色提示")
    root = app.root
    root.attributes("-alpha", 0)
    root.overrideredirect(True)
    root.deiconify()
    root.update()
    real_wait = root.wait_window

    def descendants(parent):
        for widget in parent.winfo_children():
            yield widget
            yield from descendants(widget)

    def choose(window):
        window.attributes("-alpha", 0)
        root.update()
        buttons = {w.cget("text"): w for w in descendants(window) if isinstance(w, RoundedButton)}
        entry, = (w for w in descendants(window) if isinstance(w, tk.Entry))
        assert root.grab_current() == window and not entry.get()
        entry.insert(0, "   ")
        assert buttons["开始录制"].cget("state") == "disabled"
        assert buttons["以未命名段开始"].cget("state") == "normal"
        if choice == "开始录制":
            entry.insert("end", " 进入主线副本  ")
            assert buttons["开始录制"].cget("state") == "normal"
            assert buttons["以未命名段开始"].cget("state") == "disabled"
        button = buttons[choice]
        assert button.winfo_x() >= 0 and button.winfo_width() > 1
        assert button.winfo_x() + button.winfo_width() <= button.master.winfo_width()
        root.after_idle(button._command)
        real_wait(window)

    monkeypatch.setattr(root, "wait_window", choose)
    for choice, expected in [("开始录制", "进入主线副本"), ("以未命名段开始", "")]:
        assert app._ask_initial_task() == (expected, False)
        assert root.grab_current() is None
    choice = "取消"
    with patch.object(app, "_confirm_capture_access", return_value=True), \
            patch.object(app, "show_control_window") as show, patch.object(recording_page.subprocess, "Popen") as spawn:
        app.start_recording()
        show.assert_not_called()
        spawn.assert_not_called()
    assert "已取消" in app.status.get() and app.system_prompt.get() == "角色提示"
    assert root.grab_current() is None and not folder.exists()


def test_cancel_initial_task_after_overwrite_confirmation_preserves_old_recording(client, tmp_path):
    folder = tmp_path / "previous"
    create(folder, "系统提示词", 120, 512)
    snapshot = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    app = client(folder)
    app._set_output_mode("overwrite")
    with patch.object(recording_page.messagebox, "askyesno", return_value=True) as overwrite, \
            patch.object(app, "_confirm_capture_access", return_value=True), \
            patch.object(app, "_ask_initial_task", return_value=None) as ask, \
            patch.object(app, "show_control_window") as show, patch.object(recording_page.subprocess, "Popen") as spawn:
        app.start_recording()
    assert "确认覆盖" in overwrite.call_args.args[0]
    ask.assert_called_once()
    spawn.assert_not_called()
    show.assert_not_called()
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == snapshot


def test_append_dialog_choices_are_segment_properties_and_timeline_matches(client, tmp_path, monkeypatch):
    from guipilot.recorder.window_review import load_window_review
    from guipilot.recorder.review_steps import load_desktop_review_state

    folder = tmp_path / "three-runs"
    create(folder, "游戏助手", 120, 512)
    app = client(folder)
    root = app.root
    root.attributes("-alpha", 0)
    root.overrideredirect(True)
    root.deiconify()
    root.update()
    real_wait = root.wait_window

    def choose(dialog):
        dialog.attributes("-alpha", 0)
        root.update()
        buttons = {}
        pending = [dialog]
        while pending:
            widget = pending.pop()
            if isinstance(widget, RoundedButton):
                buttons[widget.cget("text")] = widget
            pending.extend(widget.winfo_children())
        assert "接续上次历史" in buttons and "从新历史开始" in buttons
        if reset:
            buttons["从新历史开始"]._command()
        root.after_idle(buttons["以未命名段开始"]._command)
        real_wait(dialog)

    monkeypatch.setattr(root, "wait_window", choose)
    for reset in (False, True):
        task, link = app._ask_initial_task(append_to=folder)
        assert not task and link is not reset
        config = build_launch_config_from_values(app._record_values())
        args = build_record_session_argv(config, app._selected_viewport_geometry(),
                                        initial_task=task, continue_history=link)
        assert ("--continue-history" in args) == link
        record(record_session.build_arg_parser().parse_args(args[3:]))
    meta = load_recording_session(folder)
    assert [s["history_break"] for s in meta["session"]["recorder"]["recording_segments"]] == [True, False, True]
    assert len(meta["task_segments"]) == 3 and not meta.get("window_annotations")
    doc = load_window_review(folder, 500)
    assert doc.history_starts == (0, 2) and doc.history_links == (1,)
    panel = app.window_review
    panel.doc = doc
    panel.index = 1
    panel._show()
    assert panel.current.continued_history
    raw = load_desktop_review_state(folder)
    assert raw.history_markers == ((0, True), (2, False), (4, True))
    app.review_state = raw
    app.progress_canvas.configure(width=620)
    app.render_progress()
    if app.progress_canvas.winfo_width() > 1:
        assert len(app.progress_canvas.find_withtag("history_start")) == 2
        assert len(app.progress_canvas.find_withtag("history_link")) == 1


@pytest.mark.parametrize("first_name", ["", " --打开地图  "])
def test_initial_task_survives_gui_to_child_and_append(tmp_path, first_name):
    folder = tmp_path / "new"
    config = build_launch_config_from_values(dict(output_dir=str(folder), system_prompt="游戏助手",
                                                  output_mode="continue"))
    for name in (first_name, ""):
        argv = build_record_session_argv(config, dict(left=10, top=20, width=200, height=130), initial_task=name)
        args = record_session.build_arg_parser().parse_args(argv[3:])
        assert args.initial_task == name.strip()
        record(args)
    session = load_recording_session(folder)
    assert session["session"]["system_prompt"] == "游戏助手"
    a, b = session["task_segments"]
    assert a["user_instruction"] == first_name.strip() and b["user_instruction"] == ""
    assert a["task_id"] != b["task_id"] and a["status"] == b["status"] == "achieved"
    assert a["start_step"] == 0 and a["end_step"] == b["start_step"] > 0
    assert b["end_step"] == len(tuple(iter_recording_steps(folder))) > b["start_step"]


def test_record_page_button_opens_merged_wheel_without_writing_session(client, tmp_path, monkeypatch):
    folder = tmp_path / "preview"
    prompt = next(iter(RECORDING_PROMPT_TEMPLATES.values()))
    app = client(folder, "--start-tab", "record", "--system-prompt", prompt,
                 "--recording-region", "539", "259", "1296", "729")
    root = app.root
    root.attributes("-alpha", 0.0)
    root.overrideredirect(True)
    root.deiconify()
    root.update()

    # Click through the real recording-page binding, not the overlay factory.
    # Keep the temporary wheel invisible and never take focus from another app.
    def hide_preview(window):
        window.attributes("-alpha", 0.0)

    monkeypatch.setattr(tk.Toplevel, "lift", hide_preview)
    monkeypatch.setattr(tk.Toplevel, "focus_force", lambda window: None)

    def click(widget, x, y):
        widget.event_generate("<ButtonPress-1>", x=x, y=y)
        widget.event_generate("<ButtonRelease-1>", x=x, y=y)
        root.update()

    button = app.record_wheel_button
    click(button, button.winfo_width() // 2, button.winfo_height() // 2)
    wheel = root.grab_current()
    assert isinstance(wheel, tk.Toplevel)
    canvas = next(child for child in wheel.winfo_children() if isinstance(child, tk.Canvas))
    labels = [canvas.itemcget(i, "text") for i in canvas.find_all() if canvas.type(i) == "text"]
    assert labels.count("未命名段") == 1 and "结束本段" not in labels
    assert all(label in labels for label in ("1", "2", "3", "4", "5", "静默", "手写任务"))
    click(canvas, round(canvas.winfo_width() * .23), round(canvas.winfo_height() * .28))
    assert any(isinstance(child, tk.Label) and "静默" in child.cget("text") for child in wheel.winfo_children())
    click(canvas, round(canvas.winfo_width() * .16), round(canvas.winfo_height() * .578))
    assert any(isinstance(child, tk.Label) and "待切换：未命名段" in child.cget("text")
               for child in wheel.winfo_children())
    wheel.tk.call(wheel.protocol("WM_DELETE_WINDOW"))
    assert root.grab_current() is None
    assert app.system_prompt.get() == prompt and app.desktop_viewport_rect == (539, 259, 1835, 988)
    assert app.recording_process is None and not folder.exists()


def test_initial_region_survives_template_and_is_scoped_to_first_directory(client, tmp_path):
    first, second = tmp_path / "old", tmp_path / "new"
    create(first, "已有提示词", 60, 192, left=-235)
    app = client(first, "--recording-region", "539", "259", "1296", "729")
    assert app.desktop_viewport_rect == (539, 259, 1835, 988)
    with patch.object(recording_page.messagebox, "askyesno", return_value=True):
        app.record_prompt_templates._menu.invoke(0)
    assert app._selected_viewport_geometry() == dict(left=539, top=259, width=1296, height=729)
    assert app.recording_continuous_capture_fps.get() == "60.0"
    app.output_dir.set(str(second))
    assert not app.system_prompt.get()
    assert app.desktop_viewport_rect != (539, 259, 1835, 988)
    app.output_dir.set(str(first))
    assert app.system_prompt.get() == "已有提示词"
    assert app.desktop_viewport_rect == (-235, 20, -35, 150)


@pytest.mark.parametrize("region", [("0", "0", "0", "720"), ("1700", "0", "500", "720")])
def test_bad_launch_region_needs_manual_reselection(client, tmp_path, region):
    app = client(tmp_path / "new", "--recording-region", *region, "--system-prompt", "测试")
    with patch.object(recording_page.messagebox, "showerror") as error, patch.object(app, "show_control_window") as show:
        app.start_recording()
        assert "桌面取框" in error.call_args.args[1]
        show.assert_not_called()
