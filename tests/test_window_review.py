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
    state = SimpleNamespace(decision_by_source={0: decision}, steps=[
        {"timestamp_ms": 0}, {"timestamp_ms": 1900}, {"timestamp_ms": 1141},
        {"timestamp_ms": 1250, "input_observation": {"strategy": "terminal_snapshot"}},
    ])
    assert doc.for_source(state, 0) == 0
    decision.decision_start_us = second.target_start_us
    assert doc.for_source(state, 0) == 1
    assert doc.for_source(state, 1) is None
    assert doc.for_source(state, 2) == 1
    assert doc.for_source(state, 3) is None
    # The actual input timestamp takes priority over any adjacent legacy decision.
    state.steps[0]["input_observation"] = {"event_timestamp_us": second.target_start_us-1}
    assert doc.for_source(state, 0) == 0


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
                            index=2, instruction=Mock(), intention=Mock(), intent_heading=Mock())
    for panel.index in (2, None):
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
    from guipilot.capture import iter_recording_steps
    from guipilot.recorder.recording_quality import training_pictures
    review = load_window_review(recording, 500)
    rows = [review.row(i) for i in range(len(review.rows))]
    steps = tuple(iter_recording_steps(recording))
    # Three groups start on the same photo. A training draw cannot affect the review jump.
    worst = rows[-1]
    rows[0] = replace(rows[0], image_age_us=9_000_000, lead_ms=320)
    first = training_pictures(rows, 500, steps=steps)
    assert first.review_id == worst.window_id and first.used == 3
    assert first.maximum_us == worst.target_start_us == 1_650_000
    assert "回看" not in first.summary() and "前缀" not in first.summary()
    updated = save_supervision_ranges(review, [(worst.target_start_us, worst.target_end_us)], "exclude")
    result = training_pictures(build_window_samples(updated.session, recording), 500, steps=steps)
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


@pytest.fixture
def review_client(release_tk_cycles, monkeypatch):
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
    app = None

    def wait():
        panel = app.window_review
        deadline = time.monotonic() + 12
        root.update()
        while (panel.busy or panel._audit) and time.monotonic() < deadline and not errors:
            root.update()
            time.sleep(.01)
        root.update()
        assert not errors and not panel.busy and not panel._audit, (errors, app.status.get())
        assert "失败" not in app.status.get(), app.status.get()

    def start(recording):
        nonlocal app
        args = build_arg_parser().parse_args(["--output-dir", str(recording), "--start-tab", "record"])
        app = GuiRecorderDesktopApp(root, args)
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1440x920+0+0")
        root.deiconify()
        root.update()  # Drain the startup page selection before manual navigation.
        app.switch_page("review")
        app.session_dir.set(str(recording))
        return root, app, app.window_review, wait, errors

    try:
        yield start
    finally:
        if app:
            app.on_close()
            assert app.window_review._closed
        else:
            root.destroy()


def test_unified_review_uses_shared_image_and_real_group_and_keeps_raw_controls(recording, monkeypatch, review_client):
    root, app, panel, wait, errors = review_client(recording)
    with monkeypatch.context() as patches:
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
        assert panel.current and panel.index == 0 and panel.at_start
        assert panel.ready and "参与监督" in panel.status.cget("text")
        canvas = app.player_canvas
        assert len(canvas.find_withtag("frame_nav")) == 2
        assert not canvas.find_withtag("jump_next_press") and not canvas.find_withtag("jump_prev_press")
        assert not app._handle_player_nav_click(1, 1)
        for tag, expected in (("next_frame", 1), ("prev_frame", 0)):
            x0, y0, x1, y1 = canvas.bbox(tag)
            assert app._handle_player_nav_click((x0+x1)//2, (y0+y1)//2)
            assert panel.card_position() == expected
        app.select_step(0)
        assert panel.current.history_break and panel.at_start
        assert panel.target.text == panel.current.target_text and panel.ready
        assert panel.codes.winfo_manager() and panel.group_details.winfo_manager()
        assert panel.code_button.cget("state") == "normal"
        assert panel.start_button.cget("state") == "disabled"
        assert panel.gallery_status(0)[0] == "操作起点"
        panel.toggle_codes()
        assert not panel.codes.winfo_manager()
        assert app.player_canvas.type("cursor_marker") == "polygon"
        panel.select_card(panel.timeline.by_group[0], from_gallery=True)
        assert panel.ready and "按下 A" in panel.details.get("1.0", "end")
        assert "参与监督" in panel.status.cget("text")
        assert panel.instruction.cget("text") == "按键测试"
        assert panel.intention.cget("text") == "—"
        assert not hasattr(panel, "prefix") and not hasattr(panel, "phase")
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
        patches.setattr(panel.target.entry, "clipboard_clear", copied.clear)
        patches.setattr(panel.target.entry, "clipboard_append", copied.append)
        panel.target.copy()
        assert copied == [example.target_text]
        panel.doc = plain
        panel._show()
        panel.toggle_codes()
        root.update()
        assert app.player_canvas.winfo_ismapped() and panel.codes.winfo_ismapped()
        assert panel.details.winfo_width() > 240 and panel.details.winfo_height() > 100
        assert panel.target.entry.winfo_ismapped()
        panel._jump_time(0)
        assert app.selected_step == panel.current.annotation_step
        assert panel.replay.times[0] == 0 and not panel.current.prefix_ids
        assert not panel.track.find_withtag("split")
        assert panel._last_state.state.keys_down == ("A",)
        assert "KEY_A" in app.keyboard_render_signature[0]
        panel.tick_action(1)
        assert not panel._last_state.state.keys_down
        panel.play_pause()
        assert panel._timer is not None
        panel.move(1)
        assert panel.index == 1 and panel._timer is None
        assert panel.at_start and "组 2" in panel.status.cget("text")
        shared = panel.timeline.cards[panel.card_position()]
        assert shared.groups == (0, 1, 2) and panel.gallery_group(shared) == 0
        assert panel.target.text == panel.doc.row(1).target_text
        assert "按下 B" in panel.details.get("1.0", "end-1c")
        panel.move(1)
        assert panel.index == 2 and panel.card_position() == 0
        assert "松开 B" in panel.details.get("1.0", "end-1c")
        panel.move(-1)
        assert panel.index == 1 and panel.at_start
        root.update()
        assert panel.codes.winfo_ismapped() and panel.target.text == panel.current.target_text
        # Grow only the gallery, not the fixture's recordings. Panning must
        # keep the exact group even when it shares a start picture.
        gallery = app.gallery_canvas
        original_cards = panel.timeline.cards[:]
        panel.timeline.cards.extend([original_cards[-1]] * 35)
        app.gallery_selection = {0, 1}
        app.render_gallery()
        root.update()
        pinned = (app.selected_step, panel.card_position(), panel.index, panel.at_start, panel.target.text)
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
        assert (app.selected_step, panel.card_position(), panel.index, panel.at_start, panel.target.text) == pinned
        assert app.gallery_selection == {0, 1} and app.review_task_field.value().endswith("未保存")
        gallery.event_generate("<ButtonPress-1>", x=280, y=13)
        gallery.event_generate("<ButtonRelease-1>", x=595, y=94)
        root.update()
        assert gallery.canvasx(0) == 0 and gallery.find_withtag("gallery_0")
        assert panel.index == 1 and panel.at_start
        app.review_task_field.text.delete("end-4c", "end-1c")
        panel.timeline.cards[:] = original_cards
        app.gallery_selection.clear()
        app.render_gallery()
        root.update()
        duration = panel.replay.duration
        assert panel.replay.times[0] == 0 and not panel.track.find_withtag("split")
        assert panel.play_clock.cget("text") == f"播放 0 / {duration} ms"
        for ms in (0, 100, duration):
            panel._jump_time(ms)
            root.update()
            assert panel.play_clock.cget("text") == f"播放 {ms} / {duration} ms"
            assert panel.now.winfo_ismapped() and panel.play_clock.winfo_ismapped()
            assert panel._last_state is panel.replay.at(ms)
        root.geometry("1180x760+0+0")
        root.update()
        assert panel.target.entry.winfo_ismapped() and panel.target.entry.winfo_width() > 200
        assert panel.track.winfo_width() > 100 and panel.now.winfo_width() > 40
        root.geometry("1440x920+0+0")
        root.update()
        original = panel.timeline
        index = original.by_group[panel.index]
        app.gallery_selection = {index}
        patches.setattr(app, "load_session", lambda **kw: pytest.fail("metadata-only edit reloaded the recording"))
        app.apply_gallery_training_exclude()
        wait()
        assert "静默" in panel.status.cget("text")
        assert original is panel.timeline and app.gallery_selection == {index}
        assert all(row.context_only for row in panel.doc.effective)
        assert panel.index == 1 and panel.at_start
        assert not panel.target.text and not panel.ready
        assert not panel.details.get("1.0", "end-1c") and not panel.group_details.winfo_manager()
        assert not panel.track.find_all() and panel.play.cget("state") == "disabled"
        assert not panel.codes.winfo_ismapped()
        assert "window_annotations" not in panel.doc.session
        assert not panel.doc.row(2).history_break
        assert app.review_state.session == load_recording_session(recording)
        app.apply_gallery_training_include()
        wait()
        assert panel.current.loss_enabled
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
        assert panel.current is None and not panel.at_start and not panel.target.text
        assert not panel.play_clock.cget("text") and not panel.ready
        assert not errors


def test_gallery_shows_only_predictions_at_start_and_inside_group(tmp_path, monkeypatch, review_client):
    from guipilot.recorder.review_annotation import _task_boundary_step
    from tests.test_recording_window_observations import _record

    # A is pressed on the last picture in group 1, then released at the start
    # of group 2. Training sees the preceding two events; the gallery must not.
    edges = [(100, "B"), (740, ""), (820, "A"), (965, ""), (1059, "C"),
             (1137, ""), (1600, "D"), (1730, "")]
    _record(tmp_path, stamps=[ms - 4 for ms, _ in edges], controls=[("finish", 1800)],
            events=[GuiInputSnapshot(ms / 1000, 0, 0, keys_down=("KEY_" + key,) if key else (),
                                     capture_reason="key_press" if key else "key_release")
                    for ms, key in edges])
    monkeypatch.setattr("guipilot.window_samples.draw_lookback_ms", lambda *_: 320)
    root, app, panel, wait, errors = review_client(tmp_path)
    app.load_session(force=True)
    wait()
    row = panel.doc.row(1)
    assert row.prefix_ids and (row.source_step, row.annotation_step) == (1, 3)
    assert len(panel.timeline.cards) == len(edges)
    assert panel.timeline.by_group == {0: 0, 1: 3, 2: 6}
    assert not panel.timeline.cards[1].groups
    panel.select_card(1, from_gallery=True)
    assert panel.index == 0 and app.selected_step == 1
    panel.select_card(3, from_gallery=True)
    root.update()
    assert panel.at_start and app.selected_step == 3 and panel.index == 1
    assert panel.target.entry.get() == row.target_text and panel.codes.winfo_ismapped()
    assert panel.replay.start.keys_down == ("A",) and panel._time == 0
    details = panel.details.get("1.0", "end-1c")
    assert details.startswith("+0 ms   松开 A") and "按下 A" not in details
    assert "已知" not in details and "新增" not in details and "松开 B" not in details
    assert "KEY_A" not in app.keyboard_render_signature[0]
    assert not panel.track.find_withtag("split")
    replay = panel.replay
    before = app.player_canvas.winfo_height()
    first_photo = app.player_photo
    # The physical step is at +94 ms, the compact code at +100 ms.
    gallery = app.gallery_canvas
    x = 4 * 130 + 45 - int(gallery.canvasx(0))
    gallery.event_generate("<ButtonPress-1>", x=x, y=83)
    gallery.event_generate("<ButtonRelease-1>", x=x, y=83)
    root.update()
    assert panel.index == 1 and not panel.at_start and panel.replay is replay
    assert app.selected_step == _task_boundary_step(app) == panel.card_position() == 4
    assert app.player_photo is not first_photo and panel._time == 100
    assert panel.details.index("at.first") == "2.0" and "按下 C" in panel.now.cget("text")
    assert panel.target.text == row.target_text and panel.start_button.cget("state") == "normal"
    assert panel.timeline.selected_spans({4}) == [(1_059_000, 1_059_001)]
    assert panel.timeline.selected_spans({3}) == [(965_000, 1_600_000)]
    app.next_frame()
    root.update()
    assert app.player_canvas.winfo_height() == before and not panel.now.winfo_manager()
    assert panel.index == 1 and panel._time == 175 and panel.target.text == row.target_text
    assert panel.details.index("at.first") == "3.0"
    panel.play_pause()
    panel.pause()
    assert panel._time < 100 and panel._last_state.description == "松开 A"
    assert app.selected_step == 5
    panel.go_to_start()
    assert app.selected_step == 3 and panel._time == 0
    panel.toggle_codes()
    app.next_frame()
    assert not panel.codes.winfo_manager() and panel.target.text == row.target_text
    panel.toggle_codes()
    assert panel.codes.winfo_manager()
    panel.open_window(tmp_path, row.window_id)
    assert app.selected_step == 3 and panel.at_start
    monkeypatch.setattr("guipilot.window_samples.draw_lookback_ms", lambda *_: 0)
    app.load_session(force=True, preserve_step=True)
    wait()
    assert not panel.current.prefix_ids and panel.current.source_step == 3
    assert panel.timeline.by_group == {0: 0, 1: 3, 2: 6}
    assert panel.target.text == row.target_text and panel.details.get("1.0", "end-1c") == details
    assert not errors
