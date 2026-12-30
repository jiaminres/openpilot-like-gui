"""Every deletion test builds a separate recording inside pytest's temporary directory."""
from dataclasses import replace
from pathlib import Path
from threading import Event
import time
import tkinter as tk

import pytest

from guipilot.capture import (
    GuiInputSnapshot, RecordingDirectoryLockedError, RecordingSessionWriter, iter_recording_input_events,
    iter_recording_steps, load_recording_session, recording_output_lock,
)
from guipilot.capture import history_transaction as transaction
from guipilot.recorder.history_edit import remove_history_page
from guipilot.recorder.history_pages import history_pages, removal_blocker
from guipilot.recorder.window_review import load_window_review, save_task_plan, save_supervision_ranges
from tests.test_recording_segments import _record


def _pages(doc):
    return history_pages(doc.session, tuple(iter_recording_steps(doc.root)),
                         tuple(iter_recording_input_events(doc.root)))


def _series(path):
    for key, link in zip("ABCD", (False, False, True, False)):
        _record(path, f"KEY_{key}", .5, link=link, task=f"任务 {key}")
    return load_window_review(path, 500)


def _bytes(path):
    return {name: (path / name).read_bytes() for name in transaction.LOGS}


@pytest.mark.parametrize("index,keep", [(0, "BCD"), (1, "AD"), (2, "ABC")])
def test_remove_chain_reindex_reload_and_append(tmp_path, index, keep):
    root = tmp_path / "recording"
    doc = _series(root)
    pages = _pages(doc)
    assert [(p.frames, p.events, p.parts) for p in pages] == [(2, 2, 1), (4, 4, 2), (2, 2, 1)]
    assert [list(p.row_range(doc.rows)) for p in pages] == [[0], [1,2], [3]]
    assert pages[1].task_indices(doc.session["task_segments"]) == (1, 2)
    source = {r.task_text: (root / r.image_path).stat().st_ino for r in doc.rows}
    reports = []
    assert remove_history_page(doc, pages[index], progress=lambda *args: reports.append(args)) is None
    numbers = [n for n, _, _ in reports]
    assert numbers == sorted(numbers) and 0 <= numbers[0] < numbers[-1] == 100
    assert all(n < 100 for n in numbers[:-1])
    assert {"检查原图索引", "检查键鼠记录", "核对素材文件", "整理保留画面", "整理保留操作",
            "核对训练目标与意图", "清理旧文件"} <= {name for _, name, _ in reports}
    assert any(name == "整理保留画面" and text == f"{len(keep)*2} / {len(keep)*2} 张原图"
               for _, name, text in reports)
    assert not list(root.glob(".guipilot-history-*"))
    assert len(list((root / "frames").iterdir())) == 2*len(keep)
    after = load_window_review(root, 500)
    assert len(_pages(after)) == 2 and len(after.history_starts) == 2
    assert [r.task_text for r in after.rows] == [f"任务 {key}" for key in keep]
    assert [r.target_ids for r in after.rows] == [doc.rows["ABCD".index(k)].target_ids for k in keep]
    assert [r.history_break for r in after.rows] == [k != "C" for k in keep]
    assert [s["step_index"] for s in iter_recording_steps(root)] == list(range(len(keep)*2))
    assert [s["event_index"] for s in iter_recording_input_events(root)] == list(range(len(keep)*2))
    for j, key in enumerate(keep):
        new = root / after.rows[j].image_path
        assert new.stat().st_ino == source[f"任务 {key}"] and new.stat().st_nlink == 1
    _record(root, "KEY_E", .3, link=True, task="后续")
    appended = load_window_review(root, 500)
    assert appended.rows[-1].continued_history and appended.rows[:-2] == after.rows[:-1]
    assert not list(root.glob(".guipilot-history-*"))


def test_stale_busy_single_history_and_unsafe_deletes_are_rejected(tmp_path):
    root = tmp_path / "recording"
    _record(root, "KEY_A", .25)
    one = load_window_review(root, 500)
    with pytest.raises(ValueError, match="整个会话"):
        remove_history_page(one, _pages(one)[0])
    _record(root, "KEY_B", .5, task="第二段")
    with pytest.raises(RuntimeError, match="已变化"):
        remove_history_page(one, _pages(one)[0])
    doc = load_window_review(root, 500)
    page = _pages(doc)[0]
    original = _bytes(root)
    assert removal_blocker(doc.session, _pages(doc), None)
    with pytest.raises(RuntimeError, match="只读"):
        remove_history_page(replace(doc, read_only=True), page)
    with recording_output_lock(root, kind="training"):
        with pytest.raises(RecordingDirectoryLockedError):
            remove_history_page(doc, page)
    with pytest.raises(ValueError, match="选择"):
        remove_history_page(doc, replace(page, end_step=3))
    (root / ".guipilot-pending-step-edits.json").touch()
    with pytest.raises(RuntimeError, match="未提交"):
        remove_history_page(doc, page)
    assert _bytes(root) == original


def test_history_reset_stops_parent_for_review_training_and_deletion(tmp_path, monkeypatch):
    from guipilot.data.session_training import load_turns
    from guipilot.recorder.window_review import save_task_boundaries
    from tests.test_window_training_integration import _build

    doc = _series(tmp_path)
    doc = save_task_plan(doc, {doc.rows[0].task_id: ("独立长任务", True), doc.rows[1].task_id: ("父指令", True)})
    assert [row.task_text for row in doc.effective] == ["独立长任务", "父指令", "父指令", "任务 D"]
    assert [row.subtask_intent for row in doc.effective] == [None, None, "任务 C", None]
    plan = _build(tmp_path, 500, monkeypatch)
    assert [s.turn.task_text for s in plan] == [row.task_text for row in doc.effective]
    assert [s.turn.assistant_intent_text or None for s in plan] == [None, None, "任务 C", None]
    turns, _ = load_turns((tmp_path,))
    # The raw path emits a press and release separately; the window path
    # groups them. Both must agree on instruction and one-time intent.
    assert [t.task_text for t in turns] == [row.task_text for row in doc.effective for _ in range(2)]
    assert [t.assistant_intent_text for t in turns if t.assistant_intent_text] == ["任务 C"]
    before = _bytes(tmp_path)
    a, b, c, d = doc.session["task_segments"]
    with pytest.raises(ValueError, match="历史重置"):
        save_task_boundaries(doc, [a,b,{**c, "end_step": d["end_step"]}], d["end_step"])
    assert before == _bytes(tmp_path)
    remove_history_page(doc, _pages(doc)[1])
    kept = load_window_review(tmp_path, 500)
    assert [row.task_text for row in kept.effective] == ["独立长任务", "任务 D"]
    assert kept.roles[d["task_id"]].parent_id is None


@pytest.mark.parametrize("remove", [0, 1, 2])
def test_prediction_paths_and_overlapping_annotations_follow_retained_clocks(tmp_path, remove):
    from tests.test_recording_window_observations import _record as simulate
    from guipilot.recorder.review_metadata import write_recording_session_metadata
    root = tmp_path / "pictures"
    for i in range(3):
        simulate(root, stamps=[1, 95, 675, 685, 995, 1010, 1190, 1201, 1380, 1430, 1640, 1910],
                 controls=[("finish", 1900)], window_ms=(500, 750, 1000)[i],
                 events=[GuiInputSnapshot(t/1000, k+1, 1, capture_reason="wheel", wheel_delta_y=1)
                         for k, t in enumerate((100, 1000, 1500, 1700))])
    doc = load_window_review(root, 500)
    pages = _pages(doc)
    assert len(pages) == 3 and len(doc.rows) == 9
    assert all(doc.rows[i].image_path.startswith("frames/") for i in (1, 4, 7))
    s = load_recording_session(root)
    s["frame_intent_overrides"] = {"8": {"mode": "empty", "text": ""}}
    s["frame_training_overrides"]["9"] = {"mode": "include"}
    s["training_segments"] = [{"training_segment_id": "all", "mode": "include", "start_step": 0, "end_step": 12}]
    s["window_annotations"] = {r.window_id: {"mode": "exclude"} for r in doc.rows[2::3]}
    s["pause_segments"] = [dict(pause_id=str(n), resume_step=n, duration_ms=3,
                                started_at_wall_time="2026-01-01T08:00:00", ended_at_wall_time="2026-01-01T08:00:01")
                           for n in (4, 8, 12)]
    write_recording_session_metadata(root, s)
    doc = load_window_review(root, 500)
    times = [r.target_start_us for r in doc.rows[1::3]]
    doc = save_supervision_ranges(doc, [(t, t+1) for t in times], "exclude")
    assert [r.loss_enabled for r in doc.effective] == [True, False, False]*3
    remove_history_page(doc, pages[remove])
    assert not list(root.glob(".guipilot-history-*"))
    result = load_window_review(root, 500)
    assert [r.loss_enabled for r in result.effective] == [True, False, False]*2
    assert [t["resume_step"] for t in result.session["pause_segments"]] == [4, 8]
    assert result.session["training_segments"][0]["end_step"] == 8
    assert list(result.session["frame_intent_overrides"]) == ([] if remove == 2 else ["4"])
    assert list(result.session["frame_training_overrides"]) == ([] if remove == 2 else ["5"])
    assert len(result.session["supervision_ranges_us"]) == len(result.session["window_annotations"]) == 2
    for row in result.effective:
        assert (root / row.image_path).is_file()
    for width in (750, 1000):
        assert len(_pages(load_window_review(root, width))) == 2
    _record(root, "KEY_E", .2, link=True)
    assert load_window_review(root, 500).rows[-1].continued_history


def test_failure_during_publish_rolls_back_every_picture_and_log(tmp_path, monkeypatch):
    doc = _series(tmp_path)
    initial = _bytes(tmp_path)
    remap = Path.rename
    def fail_one(self, target):
        if self.parent.name == "new" and self.name == "events.jsonl":
            raise OSError("模拟写盘中断")
        return remap(self, target)
    monkeypatch.setattr(Path, "rename", fail_one)
    with pytest.raises(OSError, match="写盘中断"):
        remove_history_page(doc, _pages(doc)[1])
    assert initial == _bytes(tmp_path)
    assert not list(tmp_path.glob(".guipilot-history-*"))
    assert load_window_review(tmp_path, 500).effective == doc.effective


def test_permanent_delete_refuses_unrelated_files_in_asset_directories(tmp_path):
    doc = _series(tmp_path)
    before = _bytes(tmp_path)
    note = tmp_path / "frames" / "manual-notes.txt"
    note.write_text("保留", encoding="utf-8")
    with pytest.raises(ValueError, match="未登记"):
        remove_history_page(doc, _pages(doc)[0])
    assert note.read_text(encoding="utf-8") == "保留" and _bytes(tmp_path) == before
    assert not list(tmp_path.glob(".guipilot-history-*"))


def test_cleanup_interruption_does_not_restore_partial_recording(tmp_path, monkeypatch):
    doc = _series(tmp_path)
    original = Path.unlink
    def stop(self, *args, **kw):
        if self.parent.parent.name == "original" and self.name == "frame_000002.png":
            raise PermissionError("file in use")
        return original(self, *args, **kw)
    reported = []
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", stop)
        with pytest.raises(RuntimeError, match="清理尚未完成"):
            remove_history_page(doc, _pages(doc)[1], progress=lambda n, *_: reported.append(n))
    assert reported and max(reported) < 100
    assert (tmp_path / transaction.JOURNAL).is_file()
    assert transaction.recover_interrupted_edit(tmp_path)
    assert not list(tmp_path.glob(".guipilot-history-*"))
    assert [r.task_text for r in load_window_review(tmp_path, 500).rows] == ["任务 A", "任务 D"]


def test_interrupted_publish_recovered_before_further_writes(tmp_path, monkeypatch):
    root = tmp_path / "session"
    doc = _series(root)
    initial = _bytes(root)
    rename = Path.rename

    def crash(self, target):
        if self.parent.name == "new" and self.name == "steps.jsonl":
            raise OSError("power off")
        return rename(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", crash)
        patch.setattr(transaction, "_backout", lambda *_: None)
        with pytest.raises(OSError, match="power off"):
            remove_history_page(doc, _pages(doc)[1])
    assert (root / transaction.JOURNAL).is_file()
    with pytest.raises(RuntimeError, match="恢复"):
        load_recording_session(root)
    with pytest.raises(RuntimeError, match="恢复"):
        RecordingSessionWriter(root, system_prompt="test", overwrite=True)
    assert transaction.recover_interrupted_edit(root)
    assert not transaction.recover_interrupted_edit(root)
    assert _bytes(root) == initial
    assert load_window_review(root, 500).effective == doc.effective


def test_failed_progress_observer_never_aborts_committed_cleanup(tmp_path):
    doc = _series(tmp_path)
    stages = []

    def broken_observer(n, title, detail):
        stages.append(title)
        if title == "清理旧文件":
            raise RuntimeError("viewer closed")

    remove_history_page(doc, _pages(doc)[1], progress=broken_observer)
    assert stages[-1] == "清理旧文件"
    assert not list(tmp_path.glob(".guipilot-history-*"))
    assert [r.task_text for r in load_window_review(tmp_path, 500).rows] == ["任务 A", "任务 D"]


def test_client_filters_first_then_cancel_delete_and_confirm_on_disposable_session(tmp_path, release_tk_cycles, monkeypatch):
    from guipilot.decision_review import build_decision_review
    from guipilot.recorder import execution_page, review_loading
    from guipilot.recorder.app import build_arg_parser
    from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp

    root_dir = tmp_path / "temporary"
    _series(root_dir)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    errors, answers, requests, results = [], [False, True], [], []
    root.report_callback_exception = lambda _, exc, trace: errors.append(str(exc))
    monkeypatch.setattr(tk.messagebox, "showerror", lambda *a, **k: errors.append(str(a)))
    monkeypatch.setattr(tk.messagebox, "showinfo", lambda *a, **k: results.append(k["detail"]))
    def confirm(*args, **kw):
        requests.append(kw)
        return answers.pop(0)
    monkeypatch.setattr(tk.messagebox, "askyesno", confirm)
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    monkeypatch.setattr(review_loading, "load_canonical_review", lambda path, **kw: build_decision_review(path))
    args = build_arg_parser().parse_args(["--output-dir", str(root_dir), "--start-tab", "record"])
    app = GuiRecorderDesktopApp(root, args)
    panel = app.window_review

    def wait():
        cutoff = time.monotonic() + 15
        root.update()
        while panel.busy and time.monotonic() < cutoff and not errors:
            root.update()
            time.sleep(.008)
        root.update()
        assert not errors and not panel.busy, (errors, app.status.get())
        assert app.review_load_progress._timer is None

    try:
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1380x860+0+0")
        root.deiconify()
        root.update()
        app.switch_page("review")
        app.load_session(force=True)
        assert app.review_load_progress._timer is not None
        wait()
        assert panel.delete_page.cget("state") == "disabled"
        panel.confirm_delete()
        assert not requests
        # "All recordings" is a viewer convenience, not a scope for parent tasks.
        dlg = panel.open_plan()
        assert dlg.tree.get_children() == ("0",)
        dlg.toggle_parent()
        assert dlg._ends[0] == 1 and dlg._parents[1] is None
        dlg.next_page._command()
        assert dlg.tree.get_children() == ("1", "2")
        assert "独立用户指令" in dlg.tree.item("1", "values")[1]
        dlg.toggle_parent()
        dlg._select_index(2)
        dlg.editor.replace("1.0", "end-1c", "第一行\n第二行")
        dlg.show_page(2)
        assert dlg._parents == (0, 1, 1, None)
        dlg.prev_page._command()
        assert dlg.selected == 2 and dlg.field.value() == "第一行\n第二行"
        assert not hasattr(dlg, "templates") and not hasattr(dlg, "preset_bar")
        dlg.window.destroy()
        panel.page_picker._select(tuple(panel._page_choices)[2])
        root.update()
        assert panel.page.parts == 2 and panel.visible_groups == range(1, 3)
        assert panel.delete_page.cget("state") == "normal"
        assert app.review_state.navigation_steps == (2, 3, 4, 5)
        assert all(i in (1, 2) for i in panel.timeline.by_group)
        assert panel.index == 1
        panel.move(-1)
        assert panel.index == 1
        panel.move(1)
        panel.move(1)
        assert panel.index == 2
        dlg = panel.open_plan()
        assert dlg.tree.get_children() == ("1", "2")
        dlg.next_page._command()
        dlg.apply()
        assert panel.page.number == 3 and panel.index == 3
        panel.choose_page(panel.pages[1])
        assert isinstance(app.review_task_field.text, tk.Text)
        assert app.review_task_field.text.winfo_height() > 100
        save = app.review_task_field._save_button
        assert not save.winfo_manager()
        assert not hasattr(app, "action_text") and not hasattr(app, "review_task_preview")
        bar_height = save.master.winfo_height()
        app.review_task_field.text.replace("1.0", "end-1c", "测试\n草稿")
        root.update()
        assert save.winfo_ismapped() and save.master.winfo_height() == bar_height
        app.review_task_field.text.edit_undo()
        root.update()
        assert not save.winfo_manager()
        app.review_task_field.text.edit_redo()
        root.update()
        assert save.winfo_ismapped()
        app.update_current_task_field()
        assert app.review_task_field.value() == "测试\n草稿"
        app.save_current_task_text()
        wait()
        assert not save.winfo_manager()
        assert load_recording_session(root_dir)["task_segments"][1]["user_instruction"] == "测试\n草稿"
        panel.move(1)
        assert app.review_task_field.value() == "任务 C"
        app.select_step(0)
        root.update()
        assert app.selected_step == 2
        size = app.player_canvas.winfo_height()
        app.next_frame()
        root.update()
        assert not panel.now.winfo_manager() and app.player_canvas.winfo_height() == size
        panel.select_card(panel.timeline.by_group[1], from_gallery=True)
        root.update()
        assert panel.now.winfo_ismapped() and app.player_canvas.winfo_height() == size
        app.next_frame()
        root.update()
        assert not panel.now.winfo_manager() and app.player_canvas.winfo_height() == size
        app.recording_prediction_window_ms.set("750")
        wait()
        assert panel.page.number == 2 and panel.visible_groups == range(1, 3)
        # The task stays editable and the prediction stays visible throughout the group.
        first, second = panel.doc.session["task_segments"][1:3]
        note_only = "<think>按 A 攻击。\n本组完整操作： A3 a2</think>"
        updated = save_task_plan(panel.doc, {
            first["task_id"]: ("推进主线", True), second["task_id"]: (note_only, False),
        })
        panel._publish_edits(panel.doc, updated, "测试", tasks=True)
        panel._select(2)
        root.update()
        assert panel.intention.cget("text") == "—"
        assert "仅推导" in app.review_task_heading.get()
        assert panel.target.text == panel.current.target_text and "<think>" not in panel.target.text
        assert panel.at_start and app.selected_step == 4
        panel.select_card(panel.timeline.by_step[5], from_gallery=True)
        root.update()
        assert panel.index == 2 and app.selected_step == 5 and not panel.at_start
        assert panel.target.text == panel.current.target_text
        assert panel.ready and panel.now.winfo_ismapped() and "松开" in panel.now.cget("text")
        assert panel.start_button.cget("state") == "normal"
        panel.go_to_start()
        assert panel.at_start and app.selected_step == 4 and panel.index == 2
        assert app.review_task_field.text.winfo_ismapped()
        assert app.review_task_field.text.tag_ranges("derivation")
        assert not app.review_task_field.text.tag_ranges("intent")
        assert app.review_task_field.value() == note_only
        assert not save.winfo_manager()
        field = app.review_task_field
        assert field.think_toggle.winfo_ismapped() and field.think_status.cget("text") == "首词 ×4"
        assert field.think_toggle.winfo_rooty() < field.text.winfo_rooty()
        field.think_toggle.invoke()
        assert save.winfo_manager() and not field.supervise_think_open
        dlg = panel.open_plan()
        root.update()
        assert dlg.tree.set("2", "think") == "抑制思考"
        dlg._toggle_selected()
        assert dlg.tree.set("2", "think") == "鼓励思考"
        dlg.close()
        assert not field.supervise_think_open and save.winfo_manager()
        field.think_toggle.invoke()
        assert not save.winfo_manager()
        field.think_toggle.invoke()
        app.save_current_task_text()
        wait()
        assert not save.winfo_manager()
        assert not load_recording_session(root_dir)["task_segments"][2]["supervise_think_open"]
        assert field.think_status.cget("text") == "双路径"
        dlg = panel.open_plan()
        root.update()
        assert dlg.tree.set("2", "think") == "抑制思考"
        dlg._select_index(2)
        dlg._toggle_selected()
        dlg.apply()
        wait()
        assert field.supervise_think_open and field.think_status.cget("text") == "首词 ×4"
        assert not save.winfo_manager() and panel.doc.row(2).supervise_think_open
        assert "supervise_think_open" not in load_recording_session(root_dir)["task_segments"][2]
        app.select_step(5 if app.selected_step == 4 else 4)
        root.update()
        assert panel.ready and panel.target.text == panel.current.target_text
        assert not panel.now.winfo_manager() and "<think>" not in panel.target.text
        assert app.review_task_field.value() == note_only
        unchanged = _bytes(root_dir)
        app.save_current_task_text()
        wait()
        assert _bytes(root_dir) == unchanged
        assert load_recording_session(root_dir)["task_segments"][2]["user_instruction"] == note_only
        editor = app.review_task_field.text
        draft = "<think>" + "按键测试" * 120 + "</think> 查看城镇的任务追踪"
        editor.replace("1.0", "end-1c", draft)
        root.update()
        assert editor.get("intent.first", "intent.last") == "查看城镇的任务追踪"
        assert editor.tag_cget("intent", "foreground") != editor.tag_cget("derivation", "foreground")
        assert save.winfo_ismapped()
        app.select_step(5)
        assert app.review_task_field.value() == draft
        app.save_current_task_text()
        wait()
        assert panel.intention.cget("text") == "查看城镇的任务追踪"
        assert not save.winfo_manager() and editor.bbox("intent.last-1c")
        assert load_recording_session(root_dir)["task_segments"][2]["user_instruction"] == draft
        original = _bytes(root_dir)
        progress = app.review_load_progress
        targets = []
        update = progress._set
        def observe(value, stage, detail):
            update(value, stage, detail)
            targets.append((progress._target, stage))
        monkeypatch.setattr(progress, "_set", observe)
        panel.delete_page._command()
        assert requests[0]["default"] == "no" and "接续" in requests[0]["detail"]
        assert _bytes(root_dir) == original and not results and not targets
        panel.delete_page._command()
        root.update_idletasks()
        assert progress.track.winfo_ismapped() and progress._deleting == 2
        wait()
        assert [n for n, _ in targets] == sorted(n for n, _ in targets)
        assert any("删除第 2 段" in stage for _, stage in targets)
        assert any(n >= 80 and "载入剩余素材" in stage for n, stage in targets)
        assert progress.ring.itemcget(progress.counter, "text") == "100%"
        assert results and "已移除" in results[0]
        assert "无法撤销" in requests[0]["detail"] and not list(root_dir.glob(".guipilot-history-*"))
        assert panel.page is None and len(panel.pages) == 2
        assert [r.task_text for r in panel.doc.rows] == ["任务 A", "任务 D"]
        assert app.review_state.navigation_steps == (0, 1, 2, 3)
        # A repeated load can reuse the validated snapshot; a forced refresh
        # or version change must not return the cached projection.
        initial = panel.timeline
        app.load_session()
        assert not progress.track.winfo_manager() and progress._deleting is None
        wait()
        assert panel.timeline is initial
        app.load_session(force=True)
        wait()
        assert panel.timeline is not initial
        new_doc = save_task_plan(panel.doc, {panel.doc.rows[0].task_id: ("新指令", True)})
        app.load_session()
        wait()
        assert panel.doc.versions == new_doc.versions
        panel._select(1)
        assert panel.instruction.cget("text") == "任务 D"
        assert panel.intention.cget("text") == "—"

        # Distinguish a pre-commit failure (nothing changed) from a refresh
        # error after a successful permanent delete (never retry the delete).
        problems = []
        monkeypatch.setattr(tk.messagebox, "showerror", lambda *a, **kw: problems.append(a))
        panel.choose_page(panel.pages[1])
        prior = _bytes(root_dir)
        with monkeypatch.context() as patch:
            def fail_delete(*args, **kwargs):
                raise PermissionError("测试文件被占用")
            patch.setattr("guipilot.recorder.history_edit.remove_history_page", fail_delete)
            answers.append(True)
            panel.confirm_delete()
            wait()
            assert _bytes(root_dir) == prior and panel.doc and not progress.winfo_manager()
            assert "测试文件被占用" in problems[-1][1]
        with monkeypatch.context() as patch:
            def fail_reload(*args, **kwargs):
                raise RuntimeError("测试重新载入失败")
            patch.setattr(review_loading, "load_canonical_review", fail_reload)
            answers.append(True)
            panel.confirm_delete()
            wait()
            assert not progress.winfo_manager() and not panel.doc
            assert "已永久删除" in problems[-1][1] and "测试重新载入失败" in problems[-1][1]
            assert len(load_window_review(root_dir, 750).rows) == 1
            assert len(results) == 1

        # A failure or a superseded load must not leave the spinner over the
        # next session. The transition to the new directory is explicit.
        missing = tmp_path / "missing"
        notices = []
        monkeypatch.setattr(tk.messagebox, "showerror", lambda *a, **kw: notices.append(a))
        app.session_dir.set(str(missing))
        app.load_session()
        wait()
        assert notices and not app.review_load_progress.winfo_manager()
        other = tmp_path / "other"
        _record(other, "KEY_Q", .4, task="新目录")
        entered = Event()
        def cancel_first(path, *, cancel_event, progress=None):
            if path == root_dir:
                entered.set()
                assert cancel_event.wait(5)
                raise InterruptedError
            return build_decision_review(path)
        monkeypatch.setattr(review_loading, "load_canonical_review", cancel_first)
        app.session_dir.set(str(root_dir))
        app.load_session(force=True)
        assert entered.wait(3)
        app.session_dir.set(str(other))
        app.load_session()
        wait()
        assert panel.doc.root == other and len(panel.pages) == 1
        assert panel.instruction.cget("text") == "新目录" and panel.intention.cget("text") == "—"
        assert len(notices) == 1
    finally:
        app.on_close()


def test_loading_settings_are_scoped_even_on_failed_and_nested_loads():
    import gc
    import sys
    from guipilot.recorder.review_loading import _responsive_review_load

    before = sys.getswitchinterval(), gc.get_threshold()
    with pytest.raises(InterruptedError):
        with _responsive_review_load():
            active = sys.getswitchinterval(), gc.get_threshold()
            with _responsive_review_load():
                assert active[0] <= before[0]
            assert (sys.getswitchinterval(), gc.get_threshold()) == active
            raise InterruptedError
    assert (sys.getswitchinterval(), gc.get_threshold()) == before
