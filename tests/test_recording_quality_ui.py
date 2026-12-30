"""Verify the recording handoff and review buttons without capturing the desktop."""
import json
import time
import tkinter as tk

import pytest

from guipilot.decision_review import build_decision_review
from guipilot.recorder import execution_page, review_loading
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
from tests.test_recording_quality import _record


def test_review_after_append_and_manual_recheck(tmp_path, release_tk_cycles, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    folder = tmp_path / "录制"
    _record(folder)
    receipt = _record(folder, "second")
    projection = build_decision_review(folder)
    monkeypatch.setattr(review_loading, "load_canonical_review", lambda *a, **kw: projection)
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    errors = []
    monkeypatch.setattr(tk.messagebox, "showerror", lambda title, msg: errors.append(msg))
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    root.report_callback_exception = lambda typ, value, trace: errors.append(str(value))
    app = None

    def loaded():
        deadline = time.monotonic() + 6
        while not errors and app.review_load_pending_dir and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        root.update()
        assert not errors
        assert not app.review_load_pending_dir and app.review_state is not None, app.status.get()
        assert app.review_render_pending == (app.current_page != "review")

    try:
        args = build_arg_parser().parse_args(["--output-dir", str(folder), "--start-tab", "record"])
        app = GuiRecorderDesktopApp(root, args)
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1180x760+0+0")
        root.deiconify()
        root.update()

        app.active_control_generation = "second"
        app.recording_finished(folder, 0, process_output=json.dumps(receipt, indent=2))
        loaded()
        panel = app.quality_panel
        assert panel.sources == (2, 3)
        assert panel.report.run and "本次已保存" in panel.caption.cget("text")
        assert "P95" in panel.caption.cget("text")
        assert panel.open.winfo_ismapped() and panel.open.find_withtag("button")
        assert any(panel.open.type(i) == "text" and panel.open.itemcget(i, "text") == "逐张复查"
                   for i in panel.open.find_all())
        assert panel.training_open.winfo_ismapped()
        assert any(panel.training_open.type(i) == "text" and
                   panel.training_open.itemcget(i, "text") == "复查操作起点"
                   for i in panel.training_open.find_all())
        assert "回看" not in panel.caption.cget("text")
        wanted = panel.report.training.review_id
        panel.training_open._command()
        deadline = time.monotonic() + 8
        while not errors and app.window_review._loading and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert not errors
        assert app.current_page == "review" and app.window_review.can_navigate
        assert app.window_review.doc.row(app.window_review.index).window_id == wanted
        assert app.window_review.at_start and app.selected_step == app.window_review.current.annotation_step
        assert "操作起点" in panel.position.cget("text")
        assert "决策" not in app.status.get()
        app.switch_page("record")
        root.update()
        panel.open._command()
        root.update()
        assert app.current_page == "review" and app.selected_step == 2
        assert panel.nav.winfo_ismapped() and "1 / 2" in panel.position.cget("text")
        assert "截图提前 5.000 ms" in panel.position.cget("text")
        assert "目标" not in panel.position.cget("text")
        app.select_step(1)
        assert "先前录制" in panel.position.cget("text")
        app.select_step(2)
        app.playing = True
        panel.move(1)
        assert not app.playing and app.selected_step == 3
        assert "2 / 2" in panel.position.cget("text")
        panel.move(1)
        assert app.selected_step == 2
        panel.move(-1)
        assert app.selected_step == 3
        app.switch_page("record")
        panel.check._command()
        loaded()
        assert panel.report.run is None and panel.sources == (0, 1, 2, 3)
        app.output_dir.set(str(tmp_path / "other"))
        assert not panel.card.winfo_manager()
        panel.open_review()
        assert app.current_page == "record" and not errors
        app.switch_page("review")
        root.update()
        assert panel.nav.winfo_ismapped() and "1 / 4" in panel.position.cget("text")
        assert app.review_state.session_dir == folder
        # Direct review from the annotation tab needs no recording-page request.
        panel.clear()
        app.session_dir.set(str(folder))
        app.load_session()
        loaded()
        assert not panel.card.winfo_manager()
        assert panel.nav.winfo_ismapped() and app.selected_step == 0
        assert "截图提前 5.000 ms" in panel.position.cget("text")
        assert "1 / 4" in panel.position.cget("text")
        app.output_dir.set(str(tmp_path / "another"))
        assert panel.nav.winfo_ismapped() and not panel.card.winfo_manager()
        app.select_step(app.review_state.navigation_steps[-1])
        assert panel.position.cget("text")  .endswith("4 / 4")
        assert not errors
    finally:
        if app is not None:
            app.on_close()
        else:
            root.destroy()
