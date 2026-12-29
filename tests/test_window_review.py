from dataclasses import replace
from types import SimpleNamespace
import time
import tkinter as tk

import numpy as np
import pytest

from guipilot.capture import (
    GuiInputSnapshot, RecordingDirectoryLockedError, RecordingSessionWriter, load_recording_session,
    recording_output_lock,
)
from guipilot.recorder.window_review import (
    describe_actions, load_window_review, save_supervision_ranges, save_task_boundaries, save_task_plan, window_clock,
)
from guipilot.recorder.window_review_page import _preview
from guipilot.window_samples import build_window_samples


@pytest.fixture
def recording(tmp_path):
    with RecordingSessionWriter(tmp_path, system_prompt="辅助测试", capture_width=16,
                                capture_height=8, overwrite=True) as writer:
        writer.start_task("按键测试")
        for ms in (0, 1900):
            writer.write_step(np.zeros((8, 16, 3), dtype=np.uint8), timestamp_ms=ms,
                              input_snapshot=GuiInputSnapshot(ms/1000, 0, 0))
        for ms, keys in [(320, ("KEY_A",)), (395, ()), (1140, ("KEY_B",)), (1650, ())]:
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
    edited = save_supervision_ranges(review, [(320000, 1900000)], "exclude")
    assert "supervision_ranges_us" not in review.session
    assert edited.session["supervision_ranges_us"] == [{"start_us": 320000, "end_us": 1900000, "mode": "exclude"}]
    assert all(row.context_only for row in edited.effective)
    assert edited.row(1).task_text == review.row(1).task_text
    rows = build_window_samples(load_recording_session(recording), recording, epoch=0)
    assert rows[0] == edited.row(0) and rows[0].context_only and not rows[1].history_break
    assert rows[1] == edited.row(1)
    assert all(row.context_only for row in load_window_review(recording, 750).effective)
    with pytest.raises(RuntimeError, match="变化"):
        save_supervision_ranges(review, [(0, 1)], "include")
    restored = save_supervision_ranges(edited, [(320000, 1900000)], "include")
    assert restored.row(0) == review.row(0)
    assert all(p.read_bytes() == content for p, content in files.items())


def test_raw_image_follows_action_not_next_groups_known_prefix(recording):
    doc = load_window_review(recording, 500)
    first, second = doc.effective[:2]
    assert second.observation_us == first.target_end_us == second.target_start_us
    decision = SimpleNamespace(decision_start_us=second.observation_us-1)
    state = SimpleNamespace(decision_by_source={0: decision})
    assert doc.for_source(state, 0) == 0
    decision.decision_start_us = second.target_start_us
    assert doc.for_source(state, 0) == 1
    assert doc.for_source(state, 1) is None


def test_public_goal_continues_through_examples_without_copying_the_label(tmp_path):
    from tests.test_recording_segments import _record

    for i, key in enumerate("ABCDEFGHI"):
        _record(tmp_path, "KEY_" + key, .5, link=i not in (0, 8), task=key)
    doc = load_window_review(tmp_path, 500)
    ids = [row.task_id for row in doc.rows]
    note = "<think>按键演示</think>"
    texts = ["主线", "查看任务", note, "", note + " 进入副本", note, "下一角色", note, "新历史"]
    doc = save_task_plan(doc, {k: (text, i in (0, 6)) for i, (k, text) in enumerate(zip(ids, texts))})

    def sources(review):
        assert tuple(sorted(review._annotation_steps)) == review._annotation_steps
        result = []
        for i, row in enumerate(review.effective):
            src = review.intent_source(row.task_id, group=i)
            assert src == review.intent_source(row.task_id, step=row.annotation_step)
            assert src == review.intent_source(row.task_id, step=row.annotation_step+1)
            result.append(src.public_intent if src else "")
        return result

    assert sources(doc) == ["", "查看任务", "查看任务", "查看任务", "进入副本", "进入副本", "", "", ""]
    assert doc.roles[ids[2]].public_intent == "" and not doc.row(3).subtask_intent
    assert "查看任务" not in doc.row(2).subtask_intent
    from unittest.mock import Mock
    from guipilot.recorder.window_review_page import WindowReviewPanel
    panel = SimpleNamespace(doc=doc, app=SimpleNamespace(selected_step=doc.row(2).annotation_step),
                            index=2, _view_model=True, instruction=Mock(), intention=Mock(), intent_heading=Mock())
    for panel._view_model in (True, False):
        WindowReviewPanel._task_context(panel, ids[2])
        assert panel.instruction.configure.call_args.kwargs["text"] == "主线"
        assert panel.intention.configure.call_args.kwargs["text"] == "查看任务"
        assert panel.intent_heading.configure.call_args.kwargs["text"].endswith("沿用第 2 段")
    panel.app.selected_step = doc.row(7).annotation_step
    WindowReviewPanel._task_context(panel, ids[7])
    assert panel.intention.configure.call_args.kwargs["text"] == "—"
    assert panel.intent_heading.configure.call_args.kwargs["text"] == "当前任务意图"
    at = doc.row(4).target_start_us
    quiet = save_supervision_ranges(doc, [(at, doc.row(4).target_end_us)], "exclude")
    assert sources(quiet)[4:6] == ["查看任务", "查看任务"]
    edited = save_task_plan(quiet, {ids[1]: ("确认任务要求", False)})
    assert sources(edited)[1:6] == ["确认任务要求"] * 5
    resumed = save_supervision_ranges(edited, [(at, doc.row(4).target_end_us)], "include")
    assert sources(resumed)[4:6] == ["进入副本", "进入副本"]


def test_training_quality_uses_actual_supervised_windows(recording):
    from guipilot.recorder.recording_quality import training_pictures
    review = load_window_review(recording, 500)
    rows = [review.row(i) for i in range(len(review.rows))]
    worst = max(rows, key=lambda r: r.image_age_us)
    first = training_pictures(rows, 500)
    assert first.review_id == worst.window_id and first.used == 3
    assert first.maximum_us == worst.observation_us - worst.image_timestamp_us
    updated = save_supervision_ranges(review, [(worst.target_start_us, worst.target_end_us)], "exclude")
    result = training_pictures(build_window_samples(updated.session, recording), 500)
    assert result.review_id != worst.window_id and (result.used, result.context_only, result.skipped) == (2, 1, 0)
    assert result.maximum_us < first.maximum_us


def test_locked_and_read_only_sessions_never_replace_metadata(recording):
    doc = load_window_review(recording, 500)
    with recording_output_lock(recording, kind="test-window-review"):
        with pytest.raises(RecordingDirectoryLockedError):
            save_supervision_ranges(doc, [(0, 1)], "exclude")
    with pytest.raises(RuntimeError, match="只读"):
        save_supervision_ranges(replace(doc, read_only=True), [(0, 1)], "exclude")
    assert load_recording_session(recording) == doc.session
    with pytest.raises(ValueError):
        _preview(recording, "../outside.png", 32, 32)
    assert _preview(recording, doc.row(0).image_path, 32, 32).size == (16, 8)


def test_empty_task_is_trainable_and_can_be_filled_later(recording):
    from guipilot.data.session_training import load_window_turns

    doc = load_window_review(recording, 500)
    doc = save_task_plan(doc, {doc.row(0).task_id: ("", False)})
    first = doc.row(0)
    assert first.loss_enabled and first.task_text == ""
    turns, _ = load_window_turns((recording,), 500)
    assert turns[0].window_id == first.window_id and turns[0].task_text == ""
    doc = save_task_plan(doc, {doc.row(0).task_id: ("补写任务", False)})
    assert doc.row(0).task_text == "补写任务"


def test_repartition_keeps_time_ranges_and_rejects_stale_metadata(recording, monkeypatch):
    from guipilot.recorder import review_metadata
    review = save_supervision_ranges(load_window_review(recording, 500), [(0, 400)], "exclude")
    task = review.session["task_segments"][0]
    ranges = [{**task, "end_step": 1}, {**task, "start_step": 1, "user_instruction": "新任务"}]
    monkeypatch.setattr(review_metadata, "iter_recording_steps", lambda *a, **kw: pytest.fail("rescanned the log"))
    save_task_boundaries(review, ranges, 2)
    updated = load_recording_session(recording)
    assert updated["supervision_ranges_us"] == review.session["supervision_ranges_us"]
    assert updated["task_segments"][1]["user_instruction"] == "新任务"
    with pytest.raises(RuntimeError, match="变化"):
        save_task_boundaries(review, ranges, 2)
    assert updated == load_recording_session(recording)


def test_no_fabricated_task_in_review_and_training(recording):
    from guipilot.data.session_training import load_window_turns
    from guipilot.recorder.live_annotation_state import LiveRecordingSessionReader
    from guipilot.recorder.review_metadata import write_recording_session_metadata

    data = load_recording_session(recording)
    data["task_segments"] = []
    write_recording_session_metadata(recording, data)
    before = (recording / "session.json").read_bytes()
    assert LiveRecordingSessionReader(recording).refresh() is None
    with pytest.raises(ValueError, match="任务段"):
        load_window_review(recording, 500)
    with pytest.raises(ValueError, match="任务段"):
        load_window_turns((recording,), 500)
    assert (recording / "session.json").read_bytes() == before


def test_unified_review_uses_shared_image_and_real_group_and_keeps_raw_controls(recording, monkeypatch):
    from guipilot.decision_review import build_decision_review
    from guipilot.recorder import execution_page, review_loading
    from guipilot.recorder.app import build_arg_parser
    from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda _, exc, trace: errors.append(str(exc))
    monkeypatch.setattr(tk.messagebox, "showerror", lambda *args, **kwargs: errors.append(str(args)))
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    monkeypatch.setattr(review_loading, "load_canonical_review", lambda folder, **kw: build_decision_review(folder))
    args = build_arg_parser().parse_args(["--output-dir", str(recording), "--start-tab", "record"])
    app = GuiRecorderDesktopApp(root, args)
    panel = app.window_review

    def wait():
        deadline = time.monotonic() + 12
        root.update()
        while (panel.busy or panel._audit) and time.monotonic() < deadline and not errors:
            root.update()
            time.sleep(.01)
        root.update()
        assert not errors and not panel.busy and not panel._audit, (errors, app.status.get())
        assert "失败" not in app.status.get(), app.status.get()

    try:
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1440x920+0+0")
        root.deiconify()
        root.update()  # Drain the startup page selection before manual navigation.
        app.switch_page("review")
        app.session_dir.set(str(recording))
        # Dragging and previewing a range are allowed even while training
        # owns the source. Only saving requires the write lock.
        original_metadata = (recording / "session.json").read_bytes()
        with recording_output_lock(recording, kind="guipilot-training-source"):
            app.load_session(force=True)
            wait()
            assert panel.doc.read_only
            gallery = app.gallery_canvas
            # This short recording fits on screen. Panning never changes the
            # active picture, even when released over the seek/selection lanes.
            assert gallery.find_withtag("pan_hint")
            assert panel.card_position() == 0
            gallery.event_generate("<ButtonPress-1>", x=520, y=14)
            gallery.event_generate("<B1-Motion>", x=380, y=40)
            gallery.event_generate("<ButtonRelease-1>", x=390, y=90)
            root.update()
            assert panel.card_position() == 0 and not app.gallery_selection
            assert app.gallery_drag_mode is None and app.gallery_scroll_after_id is None
            gallery.event_generate("<ButtonPress-1>", x=420, y=14)
            gallery.event_generate("<ButtonRelease-1>", x=565, y=14)
            root.update()
            assert panel.card_position() == 0 and not app.gallery_selection
            assert not panel.now.winfo_manager()
            gallery.event_generate("<ButtonPress-1>", x=45, y=83)
            gallery.event_generate("<B1-Motion>", x=190, y=90)
            gallery.event_generate("<ButtonRelease-1>", x=190, y=90)
            root.update()
            assert app.gallery_selection == {0, 1}
            assert len(gallery.find_withtag("selected_card")) == 2
            assert "监督 3" in app.review_range_hint.cget("text")
            assert all(b.cget("state") == "disabled" for b in app.review_range_widgets)
            assert app.apply_gallery_training_exclude() is False
            assert (recording / "session.json").read_bytes() == original_metadata
        app.load_session(preserve_step=True, force=True)
        wait()
        assert not panel.doc.read_only and app.gallery_selection == {0, 1}
        assert all(b.cget("state") == "normal" for b in app.review_range_widgets)
        app.apply_gallery_training_exclude()
        wait()
        assert all(row.context_only for row in panel.doc.effective)
        assert panel.silent_bar.winfo_ismapped()
        assert "静默 3 组" in panel.silent_count.cget("text")
        assert "静默 3" in app.review_range_hint.cget("text")
        assert gallery.find_withtag("silent_badge")
        assert gallery.find_withtag("silent_band") and app.progress_canvas.find_withtag("silent_band")
        panel.move_silent(1)
        assert panel.index == 0 and "静默" in panel.status.cget("text")
        # Restore the full original range, including the trailing raw card.
        gallery.event_generate("<ButtonPress-1>", x=190, y=83)
        gallery.event_generate("<B1-Motion>", x=45, y=83)
        gallery.event_generate("<ButtonRelease-1>", x=45, y=83)
        assert app.gallery_selection == {0, 1}
        app.apply_gallery_training_include()
        wait()
        assert all(row.loss_enabled for row in panel.doc.effective)
        assert not panel.silent_bar.winfo_ismapped()
        assert not gallery.find_withtag("silent_badge")
        assert not app.progress_canvas.find_withtag("silent_band")
        app.select_step(0)
        root.update()
        assert panel.can_navigate and panel.doc.window_ms == 500 and len(panel.doc.rows) == 3
        assert tuple(app.speed_dropdown._choices) == ("0.5x", "1.0x", "2.0x", "4.0x", "8.0x")
        assert app.play_pause_button.master.winfo_children() == [app.play_pause_button]
        app.speed.set("8.0x")
        app.start_playback()
        assert app.playing and app._playback_clock.speed == 8 and app._playback_frames is not None
        app.speed.set("4.0x")
        app.on_speed_selected()
        assert app.playing and app._playback_clock.speed == 4
        app.select_step(0)
        assert not app.playing and app.playback_after_id is None and app._playback_frames is None
        app.speed.set("1.0x")
        keyboard = app.keyboard_canvas
        stationary = keyboard.find_withtag("target_key_KEY_ESC")
        both_shift = keyboard.find_withtag("target_key_KEY_SHIFT")
        assert stationary and both_shift
        app.render_keyboard({"KEY_A", "KEY_SHIFT"})
        app.render_keyboard({"KEY_SHIFT"})
        assert keyboard.find_withtag("target_key_KEY_ESC") == stationary
        assert len(keyboard.find_withtag("target_key_KEY_SHIFT")) == len(both_shift)
        app.render_inspector()
        assert panel.current and panel.index == 0 and "原图" in panel.status.cget("text")
        canvas = app.player_canvas
        assert len(canvas.find_withtag("frame_nav")) == 2
        assert not canvas.find_withtag("jump_next_press") and not canvas.find_withtag("jump_prev_press")
        assert not app._handle_player_nav_click(1, 1)
        for tag, expected in (("next_frame", 1), ("prev_frame", 0)):
            x0, y0, x1, y1 = canvas.bbox(tag)
            assert app._handle_player_nav_click((x0+x1)//2, (y0+y1)//2)
            assert panel.card_position() == expected
        app.select_step(0)
        assert panel.current.history_break and not panel.training_image
        assert not panel.target.text and not panel.prefix.text and not panel.ready
        assert not panel.details.get("1.0", "end-1c") and not panel.group_details.winfo_manager()
        assert panel.code_button.cget("state") == "disabled"
        panel.toggle_codes()
        assert not panel.codes.winfo_manager()
        assert app.player_canvas.type("cursor_marker") == "polygon"
        panel.select_card(panel.timeline.by_group[0], from_gallery=True)
        assert panel.ready and "按下 A" in panel.details.get("1.0", "end")
        assert "参与监督" in panel.status.cget("text")
        assert panel.instruction.cget("text") == "按键测试"
        assert panel.intention.cget("text") == "—"
        assert panel.current.prefix_text == panel.prefix.text
        assert panel.prefix.heading.cget("text") == "已知短码"
        assert panel.target.heading.cget("text") == "预测短码"
        assert panel.target.text == panel.current.target_text
        # A worked example belongs to the training reply, not the action strip.
        plain = panel.doc
        example = replace(plain.rows[0], subtask_intent="<think>按住 75 毫秒</think> 使用 A 键")
        panel.doc = replace(plain, rows=(example, *plain.rows[1:]))
        panel._show()
        assert panel.current.response_text.startswith("<think>")
        assert panel.target.entry.get() == panel.target.text == example.target_text
        copied = []
        monkeypatch.setattr(panel.target.entry, "clipboard_clear", copied.clear)
        monkeypatch.setattr(panel.target.entry, "clipboard_append", copied.append)
        panel.target.copy()
        assert copied == [example.target_text]
        panel.doc = plain
        panel._show()
        panel.toggle_codes()
        root.update()
        assert app.player_canvas.winfo_ismapped() and panel.codes.winfo_ismapped()
        assert panel.details.winfo_width() > 240 and panel.details.winfo_height() > 100
        assert panel.prefix.entry.winfo_ismapped()
        panel._jump_time(0)
        assert panel.training_image == panel.current.image_path
        assert not panel.current.prefix_ids and panel.replay.lead == 0
        assert panel.phase.cget("text") == "已知前缀 0 ms"
        assert panel.new_duration.cget("text") == f"新增 {panel.replay.duration} ms"
        assert not panel.track.find_withtag("split")
        assert not panel._last_state.known and panel._last_state.state.keys_down == ("A",)
        assert "KEY_A" in app.keyboard_render_signature[0]
        panel.tick_action(1)
        assert not panel._last_state.state.keys_down
        panel.play_pause()
        assert panel._timer is not None
        panel.move(1)
        assert panel.index == 1 and panel._timer is None
        assert panel.training_image and "组 2" in panel.status.cget("text")
        shared = panel.timeline.cards[panel.card_position()]
        assert shared.groups == (0, 1, 2) and panel.gallery_group(shared) == 0
        panel.toggle_image()
        assert panel.index == 1 and not panel.training_image
        assert not panel.prefix.text and not panel.target.text and not panel.codes.winfo_manager()
        assert not panel.details.get("1.0", "end-1c") and not panel.group_details.winfo_manager()
        assert not panel.ready and not panel.track.find_all()
        assert panel.play.cget("state") == "disabled"
        panel.toggle_image()
        assert panel.index == 1 and panel.training_image
        root.update()
        assert panel.codes.winfo_ismapped() and panel.prefix.text == panel.current.prefix_text
        # Grow only the gallery, not the fixture's recordings. Panning must
        # keep the exact group even when it shares a decision image.
        gallery = app.gallery_canvas
        original_cards = panel.timeline.cards[:]
        panel.timeline.cards.extend([original_cards[-1]] * 35)
        app.gallery_selection = {0, 1}
        app.render_gallery()
        root.update()
        pinned = (app.selected_step, panel.card_position(), panel.index,
                  panel.training_image, panel.target.text, panel.prefix.text)
        app.review_task_field.text.insert("end-1c", "未保存")
        root.update()
        assert app.review_task_field.dirty
        app._schedule_gallery_render(300, sync_to_selected=True)
        gallery.event_generate("<ButtonPress-1>", x=660, y=14)
        header = gallery.find_withtag("pan_hint")[0]
        anchor = gallery.coords(header)[0] - gallery.canvasx(0)
        gallery.event_generate("<B1-Motion>", x=270, y=40)
        root.update()
        assert gallery.canvasx(0) == 390
        assert gallery.coords(header)[0] - gallery.canvasx(0) == anchor
        # Cross the progress track and release over a different thumbnail.
        gallery.event_generate("<B1-Motion>", x=332, y=84)
        gallery.event_generate("<ButtonRelease-1>", x=345, y=108)
        app._schedule_gallery_render(0)  # e.g. the thumbnail worker just completed
        root.update()
        assert gallery.canvasx(0) == 315
        assert not gallery.find_withtag("gallery_0")
        assert gallery.find_withtag("gallery_4")
        assert (app.selected_step, panel.card_position(), panel.index,
                panel.training_image, panel.target.text, panel.prefix.text) == pinned
        assert app.gallery_selection == {0, 1} and app.review_task_field.value().endswith("未保存")
        gallery.event_generate("<ButtonPress-1>", x=280, y=13)
        gallery.event_generate("<ButtonRelease-1>", x=595, y=94)
        root.update()
        assert gallery.canvasx(0) == 0 and gallery.find_withtag("gallery_0")
        assert panel.index == 1 and panel.training_image == pinned[3]
        app.review_task_field.text.delete("end-4c", "end-1c")
        panel.timeline.cards[:] = original_cards
        app.gallery_selection.clear()
        app.render_gallery()
        root.update()
        duration = panel.replay.duration
        assert panel.replay.lead == 0 and not panel.track.find_withtag("split")
        assert panel.play_clock.cget("text") == f"播放 0 / {duration} ms"
        for ms in (0, 100, duration):
            panel._jump_time(ms)
            root.update()
            assert panel.phase.cget("text") == "已知前缀 0 ms"
            assert panel.new_duration.cget("text") == f"新增 {duration} ms"
            assert panel.play_clock.cget("text") == f"播放 {ms} / {duration} ms"
            assert panel.phase.winfo_ismapped() and panel.now.winfo_ismapped()
            assert not panel._last_state.known
        root.geometry("1180x760+0+0")
        root.update()
        for label in (panel.phase, panel.new_duration):
            assert label.winfo_ismapped() and label.winfo_width() >= label.winfo_reqwidth()
        assert panel.track.winfo_width() > 100 and panel.now.winfo_width() > 40
        root.geometry("1440x920+0+0")
        root.update()
        original = panel.timeline
        index = original.by_group[panel.index]
        app.gallery_selection = {index}
        monkeypatch.setattr(app, "load_session", lambda **kw: pytest.fail("metadata-only edit reloaded the recording"))
        app.apply_gallery_training_exclude()
        wait()
        assert "静默" in panel.status.cget("text")
        assert original is panel.timeline and app.gallery_selection == {index}
        assert all(row.context_only for row in panel.doc.effective)
        assert panel.index == 1 and panel.training_image
        assert not panel.target.text and not panel.prefix.text and not panel.ready
        assert not panel.codes.winfo_ismapped()
        assert "window_annotations" not in panel.doc.session
        assert not panel.doc.row(2).history_break
        assert app.review_state.session == load_recording_session(recording)
        app.apply_gallery_training_include()
        wait()
        assert panel.current.loss_enabled
        assert panel.prefix.text == panel.current.prefix_text
        assert panel.target.text == panel.current.target_text
        panel.open_window(recording, panel.doc.rows[0].window_id)
        assert panel.index == 0
        app.recording_prediction_window_ms.set("1000")
        app.recording_prediction_window_ms.set("750")
        wait()
        assert panel.doc.window_ms == 750 and panel.current.loss_enabled and panel.current.subtask_intent is None
        assert panel.doc is app.review_state.window_review
        dialog = panel.open_plan()
        dialog.toggle_parent()
        dialog.editor.replace("1.0", "end-1c", "按主线任务升级，直到疲劳耗尽")
        dialog.apply()
        wait()
        assert not dialog.window.winfo_exists()
        assert panel.doc.row(0).task_text == "按主线任务升级，直到疲劳耗尽"
        assert panel.instruction.cget("text") == "按主线任务升级，直到疲劳耗尽"
        assert not panel.doc.row(0).subtask_intent
        assert load_window_review(recording, 500).row(0).parent_task_id == panel.doc.rows[0].task_id
        panel.doc = replace(panel.doc, read_only=True)
        panel._show()
        viewer = panel.open_plan()
        viewer.toggle_parent()
        assert not hasattr(viewer, "preset_bar")
        assert viewer.editor.cget("state") == "disabled" and not viewer._edits()
        viewer.close()
        assert not hasattr(panel, "quiet") and not hasattr(panel, "annotate")
        app.select_step(app.review_state.navigation_steps[-1])
        assert panel.current is None and not panel.training_image and not panel.target.text
        assert all(not label.cget("text") for label in (panel.phase, panel.new_duration, panel.play_clock))
        assert not errors
    finally:
        app.on_close()
    assert panel._closed
