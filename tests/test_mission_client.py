"""The real Tk view, mapped transparently. Never registers hotkeys, captures or sends input."""
import json
import tkinter as tk

import pytest

from guipilot.recorder.execution_page import MODEL_LABELS, SOURCE_LABELS, RESCUE_LABELS
from guipilot.recorder.execution_ui import execution_command


def label(labels, value):
    return next(text for text, code in labels.items() if code == value)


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
        # Tk only sizes children embedded in a canvas on a mapped toplevel.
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
def app(workbench):
    from guipilot.recorder.execution_page import DEMO_TASK, DURATIONS, MODE_LABELS
    workbench.execution_mode_label.set(label(MODE_LABELS, "dry-run"))
    workbench.execution_model_label.set(label(MODEL_LABELS, "scripted"))
    workbench.execution_task.set(DEMO_TASK)
    workbench.execution_duration.set(next(iter(DURATIONS)))
    workbench.root.update_idletasks()
    return workbench


def test_hour_goal_and_control_defaults(app, tmp_path):
    cfg = app._execution_config()
    cfg.validate()
    assert cfg.mission and not cfg.allow_real_input and cfg.rescue.mode == "off"
    app.execution_duration.set("1 小时")
    app.execution_composer.delete("1.0", "end")
    app.execution_composer.insert("end","继续主线\n直到疲劳用完")
    app.root.update_idletasks()
    cfg = app._execution_config()
    assert cfg.max_wall_seconds == 3600 and cfg.steps >= 7200
    assert cfg.task == "继续主线\n直到疲劳用完"
    cmd = execution_command(cfg, control_file=tmp_path/"stop.json", generation="x")
    assert "--mission" in cmd and "--allow-real-input" not in cmd and "--rescue" not in cmd
    assert cmd[cmd.index("--task")+1] == cfg.task
    assert app.execution_stop_button.winfo_height() > 20
    assert app.execution_log.winfo_height() > 100


def test_image_preview_no_desktop_or_advisor(app, tmp_path):
    from PIL import Image
    from guipilot.inference.cli import build_arg_parser, build_frame_source, _validate_args
    app.execution_model_label.set(label(MODEL_LABELS, "gui-vla"))
    assert not app.execution_task.get()
    app.execution_task.set("查看当前目标")
    app.execution_source_label.set(label(SOURCE_LABELS, "image"))
    pic = tmp_path / "preview.png"
    Image.new("RGB", (80, 100), "#49deff").save(pic)
    app.execution_image.set(str(pic))
    (tmp_path / "config.json").write_text("{}")
    app.execution_model_path.set(str(tmp_path))
    cfg = app._execution_config()
    cfg.validate()
    assert cfg.steps == 1 and cfg.preview_image == pic
    cmd = execution_command(cfg, control_file=tmp_path/"stop.json", generation="x")
    args = build_arg_parser().parse_args(cmd[cmd.index("--model"):])
    _validate_args(args)
    assert build_frame_source(args).frame().shape == (768, 1344, 3)
    for invalid in ("text", "image"):
        app.execution_rescue.set(label(RESCUE_LABELS, invalid))
        with pytest.raises(ValueError):
            app._execution_config().validate()
    args.executor = "native"
    with pytest.raises(ValueError, match="单次离线"):
        _validate_args(args)


def test_stream_and_stop_do_not_leave_a_live_queue(app):
    app._reset_mission_display()
    app.execution_generation = "current"
    def push(**event):
        encoded = "mission=" + json.dumps(dict(elapsed_ms=3625, step=123, **event))
        app.execution_pending_lines.append(("current", encoded))
        app._flush_execution_output()
        app.root.update_idletasks()
    push(event="ready", backend="gui-vla", window_ms=None, task="主线任务")
    push(event="first", first_ms=77.)
    push(event="stream", text="正在查看技能栏")
    assert app.execution_stream_box.winfo_manager()
    push(event="intent", text="查看技能栏")
    push(event="context", history_tokens=3000, pending_ms=320)
    assert not app.execution_stream_box.winfo_manager()
    assert app.execution_context_label.winfo_manager()
    push(event="end", reason="user_stop", rescues=0)
    assert not app.execution_context_label.winfo_manager()
    assert app.execution_clock == "00:00:03" and "停止" in app.execution_status.get()
    assert "查看技能栏" in app.execution_log.get("1.0","end")


def test_switching_model_and_target_invalidates_previous_confirmation(app):
    from guipilot.recorder.execution_page import MODE_LABELS
    app.execution_mode_label.set(label(MODE_LABELS, "native"))
    assert app.execution_real_fields.winfo_manager()
    assert SOURCE_LABELS[app.execution_source_label.get()] == "screen"
    app.execution_target_hwnd.set("0x2")
    app.execution_eval_report.set("old.json")
    app.execution_allow_real.set(True)
    app.execution_arming_phrase.set("old approval")
    app.execution_model_path.set("another")
    assert not app.execution_eval_report.get()
    assert not app.execution_allow_real.get() and not app.execution_arming_phrase.get()
    app.execution_allow_real.set(True)
    app.execution_target_hwnd.set("0x3")
    assert not app.execution_allow_real.get()
    app.execution_model_label.set(label(MODEL_LABELS, "scripted"))
    assert MODE_LABELS[app.execution_mode_label.get()] == "dry-run"
    assert app.execution_target_hwnd.get() == ""
    assert not app.execution_real_fields.winfo_manager()
