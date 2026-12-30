"""Exercise page rendering without input capture, model loading or execution."""
from types import SimpleNamespace
import tkinter as tk

import pytest

from guipilot.recorder import execution_page
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
from guipilot.recorder.aurora import silk, viewport_art
from guipilot.recorder.desktop_widgets import RoundedEntry


def test_artwork_is_independent_of_real_captures_and_reusable():
    with silk(304, 118, "training") as first:
        baseline = first.tobytes()
    with silk(304, 118, "training") as again:
        assert again.tobytes() == baseline
    with viewport_art(340, 180, [(6, 8, 330, 170)], (10, 20, 303, 159)) as art:
        assert art.size == (340, 180)
        assert art.getpixel((0, 0))[3] == 0
        assert art.getpixel((130, 115))[3] == 255


@pytest.mark.parametrize("scaling", (4/3, 2.0, 8/3))
def test_workbench_fields_navigation_and_execution_status(tmp_path, release_tk_cycles, monkeypatch, scaling):
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk unavailable: {error}")
    root.withdraw()
    root.tk.call("tk", "scaling", scaling)
    errors = []
    root.report_callback_exception = lambda typ, value, trace: errors.append(str(value))
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    monkeypatch.setattr(GuiRecorderDesktopApp, "_render_training_page", lambda self: None)
    app = None
    try:
        args = build_arg_parser().parse_args([
            "--output-dir", str(tmp_path / "recording"),
            "--training-output-dir", str(tmp_path / "training"),
            "--start-tab", "record", "--system-prompt", "原提示词",
        ])
        app = GuiRecorderDesktopApp(root, args)
        # Tk only sizes embedded canvas windows after their toplevel is mapped.
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1180x760+0+0")
        root.deiconify()
        root.update()
        assert app.record_prompt_text.get("1.0", "end-1c") == "原提示词"
        app.record_prompt_text.insert("end", "\n下一行")
        root.update()
        from guipilot.recorder.prompt_templates import recording_system_prompt
        assert app._record_values()["system_prompt"] == recording_system_prompt("原提示词\n下一行")
        app.system_prompt.set("从目录回填")
        root.update()
        assert app.record_prompt_text.get("1.0", "end-1c") == "从目录回填"
        app.system_prompt.set("")
        picker = app.record_prompt_templates
        picker._menu.invoke(0)
        root.update()
        assert picker.winfo_ismapped() and picker.winfo_width() == picker.winfo_reqwidth()
        assert all(w.winfo_width() == w.winfo_reqwidth() for w in picker.master.pack_slaves())
        assert app.record_prompt_text.yview()[0] == 0 and app.record_prompt_text.yview()[1] < 1
        # Tk estimates fractional lines until wrapped paragraphs are laid out.
        # Check that the end of the text is actually visible.
        app.record_prompt_text.see("end-1c")
        root.update()
        assert app.record_prompt_text.bbox("end-1c") is not None
        assert app.start_button.winfo_width() > 180
        path = tk.StringVar(root, value="D:/" + "long-name/"*10 + "checkpoint")
        editor = RoundedEntry(root, path, path_field=True)
        editor.place(x=10, y=10, width=200)
        root.update()
        assert editor.get() == path.get()
        assert editor.find_withtag("path_prefix")
        assert editor.entry.xview()[1] > .98
        path.set("D:/test")
        root.update()
        assert not editor.find_withtag("path_prefix")
        editor.destroy()
        assert not path.trace_info()
        app.switch_page("review")
        root.update_idletasks()
        windows = app.window_review
        assert not hasattr(windows, "source_button") and not hasattr(windows, "windows_button")
        assert app.player_canvas.winfo_width() > 300 and app.player_canvas.winfo_height() > 210
        assert not windows.group_details.winfo_manager()
        assert windows.plan_button.winfo_ismapped() and windows.status.winfo_ismapped()
        assert [widget.cget("text") for widget in app.review_range_widgets] == ["设为静默", "参与监督"]
        assert not hasattr(windows, "quiet") and not hasattr(app, "effective_intent_label")
        assert windows.track.winfo_ismapped() and windows.play.winfo_ismapped()
        assert app.keyboard_canvas.winfo_ismapped() and app.mouse_canvas.winfo_ismapped()
        assert app.gallery_canvas.winfo_width() > 500
        # Motion-dependent heights once made this panel bounce between two widths.
        # Crossing the scroll threshold must not change the width of its children.
        if scaling == 4/3:
            inner = app.keyboard_canvas.master
            scroll = inner.master
            windows.instruction.configure(text="选择角色，按照各自主线进度完成任务。" * 5)
            windows.intention.configure(text="请核对选中的装备、说明和相关操作，确认后再继续。" * 5)
            root.update_idletasks()
            panel_width = inner.winfo_width()
            threshold = root.winfo_height() - scroll.winfo_height() + inner.winfo_reqheight()
            assert scroll.yview()[1] < 1
            for gap in (25, -1, 1, -10, 25):
                root.geometry(f"1180x{threshold+gap}+0+0")
                root.update()  # Let Windows deliver the toplevel's resize event.
                assert inner.winfo_width() == panel_width
                assert (scroll.yview() == (0., 1.)) == (gap > 0)
            root.geometry("1180x760+0+0")
            root.update()
        windows.toggle_codes()
        root.update()
        assert not windows.codes.winfo_ismapped() and not windows.target.entry.winfo_ismapped()
        assert not hasattr(windows, "prefix") and not hasattr(windows, "image_button")
        assert windows.code_button.cget("state") == "disabled"
        assert app.player_canvas.winfo_ismapped() and app.gallery_canvas.winfo_ismapped()
        app.switch_page("execution")
        root.update_idletasks()
        assert app.execution_log.winfo_width() > 200
        assert 32 <= app.execution_action_button.winfo_width() <= 46
        assert not hasattr(app, "execution_arm_entry")
        assert not hasattr(app, "execution_arm_check")
        assert not hasattr(app, "execution_arming_phrase")
        # Replaced dropdowns must not leave callbacks pointing at deleted Tcl widgets.
        app.refresh_execution_windows()
        app.refresh_execution_windows()
        root.update()
        assert len(app.execution_window_label.trace_info()) == 1
        assert app.execution_mode_badge.cget("text") == "待启动"
        assert app.execution_action_button.cget("state") == "disabled"
        app.execution_process = SimpleNamespace()
        try:
            app._paint_execution_mode()
            assert app.execution_mode_badge.cget("text") == "加载中"
            app.worker_ready = True
            app._paint_execution_mode()
            assert app.execution_mode_badge.cget("text") == "模型就绪"
            app.turn_active = True
            app._paint_execution_mode()
            assert "真实执行" in app.execution_mode_badge.cget("text")
        finally:
            app.worker_ready = app.turn_active = False
            app.execution_process = None
        app.switch_page("record")
        root.update_idletasks()
        assert not errors
    finally:
        if app is None:
            root.destroy()
        else:
            app.on_close()
