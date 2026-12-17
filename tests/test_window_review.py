from dataclasses import replace
from queue import SimpleQueue
import threading
import tkinter as tk

import numpy as np
import pytest

from guipilot.capture import (
    GuiInputSnapshot, RecordingDirectoryLockedError, RecordingSessionWriter, load_recording_session,
    recording_output_lock,
)
from guipilot.recorder.desktop_widgets import DesktopUiMixin
from guipilot.recorder.window_review import (
    describe_actions, load_window_review, save_window_annotation, window_clock,
)
from guipilot.recorder.window_review_page import WindowReviewPanel, _preview
from guipilot.window_samples import build_window_samples


@pytest.fixture
def recording(tmp_path):
    with RecordingSessionWriter(tmp_path, system_prompt="辅助测试", capture_width=16,
                                capture_height=8, overwrite=True) as writer:
        writer.start_task("按键测试")
        for ms in (0, 1900):
            writer.write_step(np.zeros((8, 16, 3), dtype=np.uint8), timestamp_ms=ms,
                              input_snapshot=GuiInputSnapshot(ms/1000, 0, 0))
        for ms, keys in [(320, ("KEY_A",)), (395, ()), (900, ("KEY_B",)), (1650, ())]:
            writer.write_input_event(timestamp_ms=ms, timestamp_us=ms*1000, event_type="fixture_input",
                                     input_snapshot=GuiInputSnapshot(ms/1000, 0, 0, keys_down=keys))
        writer.finish_task(status="achieved")
    return tmp_path


def test_edit_matches_training_and_does_not_edit_raw_data(recording):
    files = {p: p.read_bytes() for p in recording.rglob("*") if p.suffix in (".jsonl", ".png")}
    review = load_window_review(recording, 500)
    assert len(review.rows) == 3
    assert review.rows[0].image_path == review.rows[1].image_path
    assert "按下 A" in describe_actions(review.row(0))
    assert "+75 ms" in describe_actions(review.row(0))
    assert window_clock(125678912) == "02:05.678"
    first_edit = {"task": "编辑任务", "intent": "观察", "mode": "exclude"}
    edited = save_window_annotation(review, 0, first_edit)
    assert review.annotation(0) == {}
    assert edited.annotation(0) == first_edit
    assert not edited.row(0).loss_enabled and edited.row(1).loss_enabled
    assert edited.row(1).task_text == review.row(1).task_text
    rows = build_window_samples(load_recording_session(recording), recording)
    assert rows[0] == edited.row(0) and rows[1].history_break
    assert rows[1] == edited.row(1)
    assert not load_window_review(recording, 750).annotation(0)
    with pytest.raises(RuntimeError, match="变化"):
        save_window_annotation(review, 1, {"intent": "过期"})
    restored = save_window_annotation(edited, 0, {})
    assert restored.row(0) == review.row(0)
    assert all(p.read_bytes() == content for p, content in files.items())


def test_training_quality_uses_actual_supervised_windows(recording):
    from guipilot.recorder.recording_quality import training_pictures
    review = load_window_review(recording, 500)
    rows = [review.row(i) for i in range(len(review.rows))]
    worst = max(rows, key=lambda r: r.image_age_us)
    first = training_pictures(rows, 500)
    assert first.review_id == worst.window_id and first.used == 3
    assert first.maximum_us == worst.observation_us - worst.image_timestamp_us
    updated = save_window_annotation(review, rows.index(worst), {"mode": "exclude"})
    result = training_pictures(build_window_samples(updated.session, recording), 500)
    assert result.review_id != worst.window_id and (result.used, result.skipped) == (2, 1)
    assert result.maximum_us < first.maximum_us


def test_locked_and_read_only_sessions_never_replace_metadata(recording):
    doc = load_window_review(recording, 500)
    with recording_output_lock(recording, kind="test-window-review"):
        with pytest.raises(RecordingDirectoryLockedError):
            save_window_annotation(doc, 0, {"mode": "exclude"})
    with pytest.raises(RuntimeError, match="只读"):
        save_window_annotation(replace(doc, read_only=True), 0, {"mode": "exclude"})
    assert load_recording_session(recording) == doc.session
    with pytest.raises(ValueError):
        _preview(recording, "../outside.png", 32, 32)
    assert _preview(recording, doc.row(0).image_path, 32, 32).size == (16, 8)


def test_empty_task_is_trainable_and_can_be_filled_later(recording):
    from guipilot.data.session_training import load_window_turns

    doc = save_window_annotation(load_window_review(recording, 500), 0, {"task": ""})
    first = doc.row(0)
    assert first.loss_enabled and first.task_text == ""
    turns, _ = load_window_turns((recording,), 500)
    assert turns[0].window_id == first.window_id and turns[0].task_text == ""
    doc = save_window_annotation(doc, 0, {"task": "补写任务"})
    assert doc.row(0).task_text == "补写任务"


def test_window_panel_load_navigate_change_width_save_and_destroy(recording, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    monkeypatch.setattr("guipilot.recorder.window_review_page.messagebox.showerror",
                        lambda *args, **kwargs: pytest.fail(str(args)))
    callbacks = SimpleQueue()
    app = DesktopUiMixin()
    app.root, app.review_tab = root, tk.Frame(root)
    app.session_dir = tk.StringVar(root, str(recording))
    app.recording_prediction_window_ms = tk.StringVar(root, "500")
    app.status = tk.StringVar(root)
    app.current_page = "review"
    app.initial_review_load_pending = True
    app.choose_session_dir = lambda: None
    app.steps_write_lock = threading.Lock()
    app.steps_write_running = False
    app.pending_step_replacements = {}
    app._post_ui_callback = callbacks.put
    try:
        panel = WindowReviewPanel(app)
        panel.activate()
        callbacks.get(timeout=5)()
        assert panel.active and panel.can_navigate and panel.doc.window_ms == 500
        assert "按下 A" in panel.details.get("1.0", "end")
        panel.move(1)
        assert panel.index == 1
        panel.intent.insert("end", "恢复体力")
        panel._save(toggle=True)
        assert not panel.can_navigate
        callbacks.get(timeout=5)()
        assert panel.doc.row(1).intention_text == "恢复体力" and not panel.doc.row(1).loss_enabled
        # A quality-card jump asks once, cancellation keeps the unsaved text
        # and does not get delayed until a future width change.
        app.switch_page = lambda page: setattr(app, "current_page", page)
        target = panel.doc.rows[0].window_id
        panel.intent.insert("end", "待核对")
        asked = []
        monkeypatch.setattr(tk.messagebox, "askyesno",
                            lambda *a, **kw: asked.append(1) or len(asked) == 2)
        panel.open_window(recording, target)
        assert panel.index == 1 and "待核对" in panel.intent.get("1.0", "end")
        assert panel._requested_window is None and panel._loading is None and len(asked) == 1
        panel.open_window(recording, target)
        callbacks.get(timeout=5)()
        assert panel.index == 0 and panel.doc.row(0).window_id == target and len(asked) == 2
        app.recording_prediction_window_ms.set("750")
        callbacks.get(timeout=5)()
        assert panel.doc.window_ms == 750 and panel.doc.row(panel.index).loss_enabled
        assert panel.intent.get("1.0", "end-1c") == ""
    finally:
        root.destroy()
    assert panel._closed
