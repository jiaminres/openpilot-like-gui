"""Integration of real input edges, pair vocabulary and both training masks."""

import json

import pytest

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.data import session_training as training
from guipilot.model_training_mode import JOINT
from guipilot.sample_contract import current_sample_contract, validate_sample_contract
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY
from guipilot.window_actions import WINDOW_END_ID, decode_window_actions
from guipilot.window_samples import build_window_samples, executed_between_observations
from tests.test_session_training import DeterministicTextTokenizer, _write_session


def _build(root, ms, monkeypatch):
    # No downloaded tokenizer needed to test the data plumbing; the real vocabulary
    # and IDs are independently checked against the actual tokenizer at launch.
    monkeypatch.setattr(
        "guipilot.window_actions.validate_window_tokenizer", lambda _: 7193
    )
    config = training.SessionTrainingBuildConfig(
        prediction_window_ms=ms,
        training_mode=JOINT,
        action_representation=NATIVE_TEXT_V1,
    )
    return training.build_session_training_samples(
        [root], tokenizer=DeterministicTextTokenizer(), config=config
    )


def _task_material(root):
    import numpy as np
    from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
    from guipilot.recorder.window_review import load_window_review

    with RecordingSessionWriter(root, system_prompt="游戏助手", capture_width=16,
                                capture_height=8, overwrite=True) as writer:
        for n, label in enumerate(("选择未满级的阿修罗，跟随主线，直到疲劳耗尽", "进入副本刷图",
                                   "完成城镇任务，与 NPC 交谈", "换角色继续升级", "", "结束前整理")):
            now = 3000 * n
            if n:
                writer.switch_task(label)
            else:
                writer.start_task(label)
            writer.write_step(np.zeros((8, 16, 3), dtype=np.uint8), timestamp_ms=now,
                              input_snapshot=GuiInputSnapshot(now/1000, 0, 0))
            if n == 5:
                continue
            for delay, keys in ((400, ("KEY_A",)), (1200, ()), (2100, ("KEY_B",)), (2200, ())):
                t = now + delay
                writer.write_input_event(timestamp_ms=t, timestamp_us=t*1000, event_type="fixture_input",
                                         input_snapshot=GuiInputSnapshot(t/1000, n + 1, 2, keys_down=keys))
        writer.finish_task(status="achieved")
    return load_window_review(root, 500)


def test_window_training_uses_native_messages_and_exact_visual_slots(tmp_path, monkeypatch):
    _task_material(tmp_path)
    current = _build(tmp_path, 500, monkeypatch)
    t = DeterministicTextTokenizer()
    assert len(current) > 1
    for row in current:
        slots = training.session_sample_history_memory_positions(row)
        assert len(slots) == row.history_frame_count
        assert all(row.context_ids[p] == training.NATIVE_HISTORY_ANCHOR_ID for p in slots)
    task = tuple(t.encode(current[0].turn.task_text))
    user, turn = training.history_context_entries(current[1].history_state)
    assert user.ids == training.message_ids(t, "user", task)
    assert turn.ids == (training.tool_response_message_ids(t, (training.NATIVE_HISTORY_ANCHOR_ID,))
                        + training.message_ids(t, "assistant", current[0].turn.executed_history_ids))


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_user_goal_once_and_child_intention_only_at_first_supervised_response(tmp_path, monkeypatch, ms):
    from guipilot.recorder.window_review import load_window_review, save_task_plan
    doc = _task_material(tmp_path)
    segments = doc.session["task_segments"]
    saved = save_task_plan(doc, {segments[i]["task_id"]: (segments[i]["user_instruction"], True)
                                 for i in (0, 3)})
    assert saved.rows != doc.rows and all(not r.subtask_intent for r in doc.rows)
    reloaded = load_window_review(tmp_path, ms)
    plan = _build(tmp_path, ms, monkeypatch)
    assert len(plan) == len(reloaded.rows)
    tokenizer = DeterministicTextTokenizer()
    seen = set()
    child_count = 0
    for i, sample in enumerate(plan):
        row = reloaded.row(i)
        segment = next(j for j, seg in enumerate(segments) if seg["task_id"] == row.task_id)
        if segment in (0, 3) and segment not in seen:
            assert row.actual_lead_us == 0 and not row.prefix_ids and not row.queued_events
            assert not sample.turn.assistant_prefix_ids and row.history_break == (i == 0)
        else:
            assert 0 <= row.actual_lead_ms <= 320 and bool(row.prefix_ids) == bool(row.actual_lead_ms)
        goal = segments[0 if segment < 3 else 3]
        assert sample.turn.task_id == row.parent_task_id == goal["task_id"]
        assert sample.turn.task_text == row.task_text == goal["user_instruction"]
        intent = segments[segment]["user_instruction"] if segment in (1, 2) and segment not in seen else None
        assert row.subtask_intent == sample.turn.assistant_intent_text == intent
        assert sample.current_suffix_ids == (
            training.tool_response_message_ids(tokenizer, training.current_observation_content_ids(
                sample.turn.current_image_token_count))
            + training.message_start_ids(tokenizer, "assistant") + row.prefix_ids)
        tag = tuple(tokenizer.encode(intent+"\n")) if intent else ()
        assert sample.target_ids == tag + row.target_ids
        assert sample.turn.action_token_ids == row.target_ids[:-1]
        assert sample.coordinate_target_positions == tuple(
            len(tag)+p for p, value in enumerate(row.coordinate_mask) if value)
        labels = training.session_training_target_labels(sample, supervision_scope=MOUSE_COORDINATES_ONLY)
        assert all(label == -100 for label in labels[:len(tag)])
        history = training.history_context_entries(sample.history_state)
        assert [entry.task_text for entry in history if entry.entry_kind.value == "task"] == [
            segments[j]["user_instruction"] for j in (0, 3) if j <= segment]
        if intent:
            child_count += 1
            assert not any(tag == entry.ids[k:k+len(tag)] for entry in history for k in range(len(entry.ids)))
            after = training.history_context_entries(plan[i+1].history_state)
            assert any(tag == after[-1].ids[k:k+len(tag)] for k in range(len(after[-1].ids)))
            assert row.response_text == intent + "\n" + row.target_text
        seen.add(segment)
    assert child_count == 2 and seen == set(range(5))


def test_worked_example_is_learned_once_never_replayed_or_used_as_coordinates(tmp_path, monkeypatch):
    from guipilot.recorder.window_review import save_task_plan

    doc = _task_material(tmp_path)
    parent, child, *_ = doc.session["task_segments"]
    text = "<think>示例：\n ML3 ml7，横坐标为画面宽度的 50%，即 500。</think> 选择入口"
    doc = save_task_plan(doc, {
        parent["task_id"]: (parent["user_instruction"], True),
        child["task_id"]: (text, False),
    })
    rows = [r for r in doc.effective if r.loss_enabled]
    i = next(i for i, r in enumerate(rows) if r.task_id == child["task_id"])
    plan = _build(tmp_path, 500, monkeypatch)
    tok = DeterministicTextTokenizer()
    projected = text
    prefix = tuple(tok.encode(projected + "\n"))
    assert rows[i].response_text == projected + "\n" + rows[i].target_text
    assert plan[i].target_ids == prefix + rows[i].target_ids
    assert training.session_training_target_labels(plan[i]) == plan[i].target_ids
    coord = training.session_training_target_labels(plan[i], supervision_scope=MOUSE_COORDINATES_ONLY)
    assert coord[:len(prefix)] == (-100,)*len(prefix)
    assert [v for v in coord if v != -100] == [
        v for v, keep in zip(rows[i].target_ids, rows[i].coordinate_mask) if keep]
    assert plan[i+1].target_ids == rows[i+1].target_ids
    entry = training.history_context_entries(plan[i+1].history_state)[-1]
    assert entry.intent == "选择入口"
    assert entry.ids == (training.tool_response_message_ids(tok, (training.NATIVE_HISTORY_ANCHOR_ID,))
                         + training.message_ids(tok, "assistant", tuple(tok.encode("选择入口\n"))
                                                + rows[i].executed_history_ids))
    # Neither resizing the window nor editing an older annotation should duplicate the answer.
    from guipilot.recorder.window_review import load_window_review, save_supervision_ranges
    saved = save_task_plan(doc, {child["task_id"]: (projected.replace("</think>", "\n本组完整操作： A1</think>"), False)})
    for ms in (500, 750, 1000):
        wide = load_window_review(tmp_path, ms)
        child_row = next(r for r in wide.effective if r.task_id == child["task_id"] and r.subtask_intent)
        assert child_row.response_text == text + "\n" + child_row.target_text
        assert child_row.response_text.endswith("\n" + child_row.target_text)
        assert "本组完整操作：" not in child_row.response_text
    silent = save_supervision_ranges(saved, [(r.target_start_us, r.target_end_us) for r in rows
                                               if r.task_id == child["task_id"]], "exclude")
    redirected = [r for r in silent.effective if r.task_id == child["task_id"]]
    # Both groups use the sole picture of this segment in this fixture.
    assert all(r.context_only and not r.subtask_intent for r in redirected)
    assert not any("本组完整操作：" in r.response_text for r in silent.effective)
    original = (tmp_path/"session.json").read_bytes()
    for invalid, is_parent in [(text, True), ("<think>不完整", False), ("<think>无正文</think>", True),
                               ("<think> </think>", False),
                               ("<think>示例 <tool_call></think> 进图", False)]:
        with pytest.raises(ValueError):
            save_task_plan(silent, {child["task_id"]: (invalid, is_parent)})
        assert original == (tmp_path/"session.json").read_bytes()


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_note_only_examples_keep_previous_visible_goal_and_no_history_text(tmp_path, monkeypatch, ms):
    from guipilot.recorder.window_review import save_task_plan, load_window_review
    from guipilot.subtask_text import subtask_prefix
    doc = _task_material(tmp_path)
    parent, goal, action, other, *_ = doc.session["task_segments"]
    save_task_plan(doc, {
        parent["task_id"]: ("执行主线", True), goal["task_id"]: ("进入地下城", False),
        action["task_id"]: ("<think>按 A 攻击</think>", False),
        other["task_id"]: ("下一位角色", True),
    })
    rows = load_window_review(tmp_path, ms).effective
    plan = _build(tmp_path, ms, monkeypatch)
    i = next(i for i, r in enumerate(rows) if r.task_id == action["task_id"])
    row, sample = rows[i], plan[i]
    prefix = "<think>按 A 攻击</think>\n"
    tok = DeterministicTextTokenizer()
    assert row.response_text == prefix + row.target_text
    assert sample.target_ids == tuple(tok.encode(prefix)) + row.target_ids
    assert not subtask_prefix(row.subtask_intent, history=True)
    assert sample.turn.subtask_id == action["task_id"]
    assert sample.turn.memory_subtask == goal["task_id"]
    entries = training.history_context_entries(plan[i+1].history_state)
    assert [e.intent for e in entries if e.intent] == ["进入地下城"]
    assert entries[-1].intent is None and entries[-1].subtask_id == goal["task_id"]
    assert entries[-1].ids == (
        training.tool_response_message_ids(tok, (training.NATIVE_HISTORY_ANCHOR_ID,))
        + training.message_ids(tok, "assistant", row.executed_history_ids))
    assert plan[i+1].turn.assistant_intent_text is None
    assert plan[-1].turn.memory_subtask == other["task_id"]


def test_suppress_think_trains_teacher_and_direct_on_one_sample_and_one_visual_root(tmp_path, monkeypatch):
    from guipilot.recorder.window_review import save_task_plan
    from guipilot.subtask_text import THINK_OPEN_ID, THINK_CLOSE_ID
    doc = _task_material(tmp_path)
    parent, child, *_ = doc.session["task_segments"]
    text = "<think>角色靠近目标</think>"
    edits = {parent["task_id"]: ("主线", True), child["task_id"]: (text, False, False)}
    doc = save_task_plan(doc, edits)
    encode = DeterministicTextTokenizer.encode

    def with_tags(self, value, **kw):
        if value.startswith("<think>"):
            return [THINK_OPEN_ID, 991, THINK_CLOSE_ID, 198]
        return encode(self, value, **kw)

    monkeypatch.setattr(DeterministicTextTokenizer, "encode", with_tags)
    plan = _build(tmp_path, 500, monkeypatch)
    pos = next(i for i, row in enumerate(doc.effective) if row.subtask_intent)
    sample = plan[pos]
    ids = sample.target_ids
    assert ids[:4] == (THINK_OPEN_ID, 991, THINK_CLOSE_ID, 198)
    assert not sample.turn.supervise_think_open
    assert training.session_training_target_labels(sample) == (-100, *ids[1:])
    assert training.session_training_supervised_target_count(sample) == len(ids)-1+len(ids[4:])
    assert all(s.turn.supervise_think_open for i, s in enumerate(plan) if i != pos)
    cycler = training.SessionTrainingBatchCycler.from_samples(
        plan, max_history_prefix_tokens=32768, micro_batch_size=len(plan)+1, training_mode=JOINT)
    batch = cycler.batch_for_step()
    ctx = batch.context_lengths[pos]
    assert int(batch.input_ids[pos, ctx]) == THINK_OPEN_ID
    assert batch.labels[pos, :ctx+1].eq(-100).all()
    assert tuple(batch.labels[pos, ctx+1:ctx+len(ids)].tolist()) == ids[1:]
    assert int((batch.labels != -100).sum()) == sum(len(x.target_ids) for x in plan)-1+len(ids[4:])
    assert batch.context_lengths[pos+1] == ctx and batch.suppress_think_rows[pos+1]
    assert batch.input_ids[pos,:ctx].equal(batch.input_ids[pos+1,:ctx])
    assert tuple(batch.labels[pos+1, ctx:ctx+len(ids[4:])].tolist()) == ids[4:]
    assert batch.vision_sources[pos] == batch.vision_sources[pos+1]
    assert cycler.sample_cursor == len(plan)
    # Starting a streaming optimizer window ON a combat group must read one
    # history root, not duplicate the whole B1 prefix for the second path.
    small = training.SessionTrainingBatchCycler.from_samples(
        plan, max_history_prefix_tokens=32768, micro_batch_size=1, training_mode=JOINT)
    small.seek_sample_cursor(pos)
    meta = small.next_streaming_batch_metadata()
    assert meta.indices == (pos,) and small.max_batch_size == 2
    with monkeypatch.context() as local:
        current = training.build_current_image_batch_tensors
        images = []
        def count(rows, tokens):
            images.append(len(rows))
            return current(rows, tokens)
        local.setattr(training, "build_current_image_batch_tensors", count)
        root, suffix = small.prepare_streaming_window_start()
    assert images == [1] and root.input_ids.shape[0] == 1 and root.pixel_values is None
    assert suffix.suppress_think_rows == (False, True) and suffix.vision_sources == (0, 0)
    assert small.sample_cursor == pos + 1
    assert meta.supervised_weight_mass == int((suffix.labels != -100).sum()) + 1
    assert tuple(suffix.labels[1][suffix.labels[1] != -100].tolist()) == ids[4:]
    doc = save_task_plan(doc, {child["task_id"]: (text, False, True)})
    again = _build(tmp_path, 500, monkeypatch)
    assert again[pos].target_ids == ids
    assert training.session_training_target_labels(again[pos]) == ids
    boosted = training.SessionTrainingBatchCycler.from_samples(again, max_history_prefix_tokens=32768,
        micro_batch_size=len(again), training_mode=JOINT).batch_for_step()
    assert not boosted.suppress_think_rows
    assert boosted.loss_weights[pos, boosted.context_lengths[pos]] == 4
    assert int((boosted.loss_weights == 4).sum()) == 1
    assert sample.ordered_data_fingerprint != again[pos].ordered_data_fingerprint
    doc = save_task_plan(doc, {child["task_id"]: (text, False, False)})
    doc = save_task_plan(doc, {child["task_id"]: ("普通意图", False)})
    assert doc.row(pos).supervise_think_open


def test_parent_switch_after_compaction_reuses_batch_prefix_and_only_labels_new_actions(tmp_path, monkeypatch):
    from guipilot.data.intent_memory import memory_ids
    from guipilot.recorder.window_review import save_task_plan

    doc = _task_material(tmp_path)
    first, child_a, child_b, second, *_ = doc.session["task_segments"]
    edits = {s["task_id"]: (s["user_instruction"], True) for s in (first, second)}
    for child in (child_a, child_b):
        edits[child["task_id"]] = ("<think>示例 ML3 ml7</think> " + child["user_instruction"], False)
    save_task_plan(doc, edits)
    raw = _build(tmp_path, 500, monkeypatch)
    # Force one compression before the new command and one just after.
    cycler = training.SessionTrainingBatchCycler.from_samples(
        raw, max_history_prefix_tokens=400, micro_batch_size=8, training_mode=JOINT)
    plan = cycler.samples
    start = next(i for i, s in enumerate(plan) if s.turn.task_id == second["task_id"])
    cycler.seek_sample_cursor(start - 1)
    assert cycler.next_batch_indices()[1] == (start - 1, start)
    req = plan[start - 1].intent_request
    assert req.intents == (child_a["user_instruction"],)
    assert plan[start].intent_request is req
    assert plan.memory.resolve(req, 0, lambda *_: "此前计划进入副本") == 1
    # 完整首组保留原本的看图 → 意图 → 动作结构，不另插一条意图消息。
    tok = DeterministicTextTokenizer()
    previous = plan[start - 1]
    intent = tuple(tok.encode(child_b["user_instruction"]+"\n"))
    assert previous.base_context_ids == (
        raw.decisions[0].base_context_ids
        + training.task_history_entry(tok, first["user_instruction"], action_representation=NATIVE_TEXT_V1).ids
        + memory_ids(tok, "此前计划进入副本"))
    assert previous.history_state.previous.entry.ids == (
        training.tool_response_message_ids(tok, (training.NATIVE_HISTORY_ANCHOR_ID,))
        + training.message_ids(tok, "assistant", intent + raw[start - 3].turn.executed_history_ids))
    switched = plan[start]
    assert switched.history_frame_count == 3 and not switched.turn.assistant_prefix_ids
    assert training.history_context_entries(switched.history_state)[-1].task_text == second["user_instruction"]
    prefix, suffix = cycler.prepare_streaming_window_start()
    assert prefix.labels.eq(-100).all()
    for i, index in enumerate((start - 1, start)):
        assert tuple(suffix.labels[i][suffix.labels[i] != -100].tolist()) == raw[index].target_ids
    assert cycler.sample_cursor == start + 1
    follow = plan[start + 1].intent_request
    assert follow.previous is req
    assert follow.past_tasks == ((first["user_instruction"], (child_b["user_instruction"],)),)
    assert follow.parent == second["user_instruction"]
    assert plan.memory.resolve(follow, 0, lambda *_: "曾计划进副本，随后计划与 NPC 交谈") == 1
    assert plan[start + 1].base_context_ids == (
        raw.decisions[start].base_context_ids
        + training.task_history_entry(tok, second["user_instruction"], action_representation=NATIVE_TEXT_V1).ids
        + memory_ids(tok, "曾计划进副本，随后计划与 NPC 交谈"))
    assert [s.target_ids for s in plan] == [s.target_ids for s in raw]


def test_parent_editor_reprojects_after_silencing_and_never_mutates_raw_data(tmp_path):
    from guipilot.recorder.window_review import save_task_plan, save_supervision_ranges
    original = _task_material(tmp_path)
    inputs = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.suffix in (".jsonl", ".png")}
    a, b, c, d, e, _ = original.session["task_segments"]
    edited = save_task_plan(original, {a["task_id"]: ("长指令", True), b["task_id"]: ("刷图", False)})
    i = next(i for i, row in enumerate(edited.rows) if row.task_id == b["task_id"])
    assert edited.row(i).subtask_intent == "刷图"
    quiet = save_supervision_ranges(edited, [(r.target_start_us, r.target_end_us) for r in edited.rows
                                             if r.task_id == b["task_id"]], "exclude")
    assert all(row.context_only and not row.subtask_intent for row in quiet.effective
               if row.task_id == b["task_id"])
    assert [quiet.row(i).subtask_intent for i in range(len(quiet.rows)) if quiet.row(i).subtask_intent] == [
        c["user_instruction"], d["user_instruction"]]
    assert all(quiet.row(i).task_text == "长指令" for i in range(len(quiet.rows)))
    with pytest.raises(RuntimeError, match="变化"):
        save_task_plan(original, {a["task_id"]: ("旧快照", True)})
    with pytest.raises(ValueError, match="长任务"):
        save_task_plan(quiet, {e["task_id"]: (" ", True)})
    with pytest.raises(ValueError, match="标签"):
        save_task_plan(quiet, {c["task_id"]: ("</intention>", False)})
    flat = save_task_plan(quiet, {a["task_id"]: ("长指令", False)})
    assert flat.row(i).task_text == "刷图" and flat.row(i+1).task_text == "刷图"
    assert all(p.read_bytes() == data for p, data in inputs.items())


def test_capture_range_reprojects_child_intention_in_real_training_plan(tmp_path, monkeypatch):
    import numpy as np
    from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
    from guipilot.recorder.window_review import load_window_review, save_task_plan, save_supervision_ranges

    with RecordingSessionWriter(tmp_path, system_prompt="测试", initial_task="持续跟随主线",
                                capture_width=16, capture_height=8) as writer:
        for ms in range(0, 5200, 100):
            if ms == 1000:
                writer.switch_task("进入副本")
            writer.write_step(np.full((8, 16, 3), ms//100, dtype=np.uint8), timestamp_ms=ms,
                              input_snapshot=GuiInputSnapshot(ms/1000, 0, 0))
        for t, keys in [(500, ("KEY_A",)), (600, ()), (1400, ("KEY_B",)), (1470, ()),
                        (2010, ("KEY_C",)), (2100, ()), (2250, ("KEY_D",)), (2280, ()),
                        (2630, ("KEY_E",)), (2700, ()), (3950, ("KEY_F",)), (4050, ())]:
            writer.write_input_event(timestamp_ms=t, event_type="fixture",
                                     input_snapshot=GuiInputSnapshot(t/1000, 0, 0, keys_down=keys))
        writer.finish_active_task()

    doc = load_window_review(tmp_path, 500)
    first, child = doc.session["task_segments"]
    doc = save_task_plan(doc, {first["task_id"]: (first["user_instruction"], True)})
    doc = save_supervision_ranges(doc, [(1_000_000, 1_600_000)], "exclude")
    starts = []
    for ms in (500, 750, 1000):
        review = load_window_review(tmp_path, ms)
        rows = [r for r in review.effective if r.task_id == child["task_id"]]
        assert rows[0].context_only and not rows[0].history_break and not rows[0].subtask_intent
        assert rows[1].loss_enabled and rows[1].subtask_intent == "进入副本"
        assert rows[1].response_text.startswith("进入副本\n")
        assert all(not r.subtask_intent for r in rows[2:])
        starts.append(rows[1].target_start_us)
        plan = _build(tmp_path, ms, monkeypatch)
        assert [s.turn.window_id for s in plan] == [r.window_id for r in review.effective if r.loss_enabled]
        assert [s.turn.assistant_intent_text for s in plan if s.turn.assistant_intent_text] == ["进入副本"]
        assert all(s.turn.task_text == "持续跟随主线" for s in plan)
        assert plan[1].history_frame_count == 2
    assert starts == [2_010_000]*3
    resumed = save_supervision_ranges(doc, [(1_000_000, 1_600_000)], "include")
    assert resumed.row(1).subtask_intent == "进入副本" and not resumed.row(2).subtask_intent
    annotated = save_task_plan(resumed, {child["task_id"]: ("<think>看入口</think> 进入副本", False)})
    assert annotated.row(1).response_text == "<think>看入口</think> 进入副本\n" + annotated.row(1).target_text
    redirected = save_supervision_ranges(annotated, [(1_000_000, 1_600_000)], "exclude")
    assert not redirected.row(1).subtask_intent
    assert redirected.row(1).target_text != redirected.row(2).target_text
    assert redirected.row(2).response_text == "<think>看入口</think> 进入副本\n" + redirected.row(2).target_text


def test_task_plan_dialog_and_training_batch_roundtrip(tmp_path, release_tk_cycles, monkeypatch):
    import tkinter as tk
    from guipilot.recorder.desktop_widgets import DesktopUiMixin
    from guipilot.recorder.task_plan_dialog import TaskPlanDialog
    from guipilot.recorder.window_review import save_task_plan
    from guipilot.data.recording_session import iter_recording_session_action_records

    doc = _task_material(tmp_path)
    segments = doc.session["task_segments"]
    first_intent, next_intent = "打开待处理的文档", "核对并归档记录"
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    app = DesktopUiMixin()
    app.root = root
    result = []
    try:
        dialog = TaskPlanDialog(app, doc, 0, lambda d, e, i: result.append((e, i)))
        root.update()
        assert len(dialog.tree.get_children()) == 6
        assert dialog.tree.item("5", "values")[-1] == "无有效操作"
        dialog.toggle_parent()
        assert "用户" in dialog.tree.item("0", "values")[1]
        assert "意图" in dialog.tree.item("1", "values")[1]
        dialog.tree.selection_set("1")
        root.update()
        dialog.editor.replace("1.0", "end-1c", first_intent)
        dialog.tree.selection_set("2")
        root.update()
        dialog.editor.replace("1.0", "end-1c", next_intent)
        dialog.apply()
        edits, index = result[0]
        assert set(edits) == {seg["task_id"] for seg in segments[:3]}
        saved = save_task_plan(doc, edits)
        task_id = doc.rows[index].task_id
        index = next(i for i, r in enumerate(saved.effective) if r.task_id == task_id and r.loss_enabled)
        assert saved.row(index).actual_lead_ms == 0 and not saved.row(index).cold_start
        assert saved.row(index).subtask_intent == next_intent
        assert saved.row(index).response_text.startswith(next_intent+"\n")
    finally:
        root.destroy()
    plan = _build(tmp_path, 500, monkeypatch)
    cycler = training.SessionTrainingBatchCycler.from_samples(
        plan, max_history_prefix_tokens=32768, micro_batch_size=len(plan),
        action_protocol=plan.config.action_protocol, training_mode=JOINT)
    batch = cycler.batch_for_step()
    assert batch.labels.shape[0] == len(plan)
    assert plan[index].turn.assistant_intent_text == next_intent
    for i, sample in enumerate(plan):
        assert (batch.labels[i, :batch.context_lengths[i]] == -100).all()
        assert tuple(batch.labels[i][batch.labels[i] != -100].tolist()) == sample.target_ids
    turns, _ = training.load_turns((tmp_path,))
    raw, _ = training.load_turns((tmp_path,), raw_task_labels=True)
    assert {t.task_text for t in turns} == {segments[0]["user_instruction"]}
    assert [t.assistant_intent_text for t in turns if t.assistant_intent_text][:2] == [
        first_intent, next_intent]
    assert next_intent in {t.task_text for t in raw}
    records = list(iter_recording_session_action_records(tmp_path))
    assert {rec.metadata["user_instruction"] for rec in records} == {segments[0]["user_instruction"]}
    assert [rec.metadata["assistant_intent"]["text"] for rec in records if rec.metadata["assistant_intent"]][:2] == [
        first_intent, next_intent]


def test_window_training_protocol_contract_is_explicit():
    from guipilot.sample_contract import validate_resume_contract
    contract = current_sample_contract(JOINT, 500)
    assert validate_sample_contract(contract) == contract
    assert validate_resume_contract(contract) == contract
    previous = dict(contract, version=7, action_codec="qwen_pair_edges",
                    pending_action_encoding="assistant_pair_prefix")
    assert validate_sample_contract(previous) == previous
    with pytest.raises(ValueError, match="新素材阶段"):
        validate_resume_contract(previous)
    assert (
        contract["prediction_lead_ms"] == 320
        and contract["prediction_window_ms"] == 500
    )
    assert "prediction_window_ms" not in current_sample_contract(JOINT)
    for k, v in (
        ("prediction_window_ms", 300),
        ("prediction_lead_ms", 250),
        ("action_codec", "legacy"),
    ):
        with pytest.raises(ValueError):
            validate_sample_contract({**contract, k: v})
    with pytest.raises(ValueError):
        training.SessionTrainingBuildConfig(prediction_window_ms=500)


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_window_client_cli_and_prompt_are_in_sync(tmp_path, ms):
    from guipilot.recorder.training_ui import NATIVE_SUPERVISION_LABELS
    from guipilot.supervision_scope import INCLUDE_START_TOKENS
    from guipilot.training import cli
    from tests.test_training_start_tokens_client import Value, form

    page = form(tmp_path, tmp_path / "fixture-model")
    page.training_action_representation = NATIVE_TEXT_V1
    page.training_supervision_scope_label = Value(
        NATIVE_SUPERVISION_LABELS[INCLUDE_START_TOKENS]
    )
    page.training_prediction_window_ms = Value(str(ms))
    from guipilot.recorder.training_ui import FROZEN_COMPUTE_LABELS
    page.training_frozen_compute = Value(FROZEN_COMPUTE_LABELS["mxfp8"])
    page._on_training_start_tokens_changed()
    argv = page._training_command()
    assert argv[argv.index("--prediction-window-ms") + 1] == str(ms)
    assert argv[argv.index("--frozen-compute") + 1] == "mxfp8"
    parser = cli.build_arg_parser()
    base = [
        "--session-dir",
        str(tmp_path),
        "--model-path",
        str(tmp_path / "model"),
        "--output-dir",
        str(tmp_path / "out"),
        "--action-representation",
        NATIVE_TEXT_V1,
        "--dry-run",
    ]
    assert cli.config_from_args(parser.parse_args(base)).prediction_window_ms == 500
    cfg = cli.config_from_args(
        parser.parse_args(base + ["--prediction-window-ms", str(ms)])
    )
    assert cfg.prediction_window_ms == ms
    p = cli._resolve_training_action_protocol(
        None,
        start_new_data_phase=False,
        action_representation=cfg.action_representation,
        prediction_window_ms=ms,
    )
    assert f"{ms}毫秒" in p.text and "320毫秒" in p.text
    assert "<|gui_action_step_begin|>" not in p.text


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_window_samples_align_review_history_masks_and_token_clock(
    tmp_path, monkeypatch, ms
):
    root = _write_session(tmp_path / "material", steps=35)
    rows = build_window_samples(
        training.load_recording_session(root), root, window_ms=ms, epoch=0
    )
    plan = _build(root, ms, monkeypatch)
    rows = tuple(row for row in rows if row.loss_enabled)
    assert len(plan) == len(rows) >= 2
    assert plan[0].history_frame_count == 0 and plan[1].history_frame_count == 1
    assert training.inspect_session_training_sequence(
        [root], prediction_window_ms=ms
    ).included_turn_count == len(plan)
    for sample, row in zip(plan, rows, strict=True):
        assert sample.turn.window_id == row.window_id
        assert (
            row.target_ids == sample.target_ids
            and sample.target_ids[-1] == WINDOW_END_ID
        )
        tokenizer = DeterministicTextTokenizer()
        assert sample.current_suffix_ids == (
            training.tool_response_message_ids(tokenizer, training.current_observation_content_ids(
                sample.turn.current_image_token_count))
            + training.message_start_ids(tokenizer, "assistant") + row.prefix_ids)
        assert row.prefix_ids == sample.turn.assistant_prefix_ids
        assert WINDOW_END_ID not in row.prefix_ids
        assert 113165 not in sample.current_suffix_ids
        assert sample.turn.decision_start_us - row.observation_us == row.actual_lead_us
        assert row.actual_lead_us in (0, 320000) or row.warmup
        assert sample.turn.decision_end_us == row.target_end_us
        assert sample.turn.dt_ms == row.duration_ms
        assert decode_window_actions(
            sample.target_ids, window_ms=ms, initial_state=row.initial_state
        )
        assert training.session_training_target_labels(sample) == sample.target_ids
        coords = training.session_training_target_labels(
            sample, supervision_scope=MOUSE_COORDINATES_ONLY
        )
        assert tuple(id != -100 for id in coords) == row.coordinate_mask
    assert any(plan[0].coordinate_target_positions)
    history = training.history_context_token_ids(plan[1].history_state)
    executed = executed_between_observations(rows[0], rows[1])
    assert executed == plan[0].turn.executed_history_ids
    assert plan[0].target_ids == rows[0].target_ids
    ending = executed + (WINDOW_END_ID,) + tuple(DeterministicTextTokenizer().encode("\n"))
    assert history[-len(ending) :] == ending
    cycler = training.SessionTrainingBatchCycler.from_samples(
        plan,
        max_history_prefix_tokens=32768,
        micro_batch_size=2,
        action_protocol=plan.config.action_protocol,
        training_mode=JOINT,
    )
    assert cycler.sample_contract == current_sample_contract(JOINT, ms)
    batch = cycler.batch_for_step()
    assert int((batch.labels != -100).sum()) == sum(
        map(lambda item: len(item.target_ids), plan[:2])
    )
    assert int(batch.history_memory_mask.sum()) == 1
    for i, sample in enumerate(plan[:2]):
        split = batch.context_lengths[i]
        prefix = sample.turn.assistant_prefix_ids
        assert batch.input_ids[i, split-len(prefix):split].tolist() == list(prefix)
        assert (batch.labels[i, :split] == -100).all()
        assert batch.labels[i, split] == sample.target_ids[0]
        assert batch.labels[i, split+len(sample.target_ids)-1] == WINDOW_END_ID


def test_three_overlapping_predictions_archive_each_edge_once_and_mask_queue(tmp_path, monkeypatch):
    import numpy as np
    from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter

    with RecordingSessionWriter(tmp_path, system_prompt="测试", initial_task="依次按键",
                                capture_width=16, capture_height=8) as writer:
        for ms in (0, 595, 1095, 1595, 2200):
            writer.write_step(np.zeros((8, 16, 3), dtype=np.uint8), timestamp_ms=ms,
                              input_snapshot=GuiInputSnapshot(ms/1000, 0, 0))
        # A/B/C use real edges as observation anchors; B/C look back to releases.
        # A and B each predict a press before, and a release after, the next observation.
        for ms, key in ((100, "X"), (200, ""), (920, "A"), (1170, ""),
                        (1420, "B"), (1670, ""), (1920, "C")):
            writer.write_input_event(timestamp_ms=ms, event_type="fixture",
                input_snapshot=GuiInputSnapshot(ms/1000, 0, 0, keys_down=("KEY_"+key,) if key else ()))
        writer.finish_active_task()
    monkeypatch.setattr("guipilot.window_samples.draw_lookback_ms", lambda *_:320)
    plan = _build(tmp_path, 500, monkeypatch)
    _, a, b, c = plan
    assert [s.turn.source_observation_us for s in (a,b,c)] == [920000,1170000,1670000]

    def events(ids, held, duration):
        groups = decode_window_actions((*ids, WINDOW_END_ID), initial_state={"keys_down":held})
        assert sum(g.duration_ms for g in groups) == duration
        return [(e.kind,e.value) for g in groups for e in g.events]

    assert events(a.turn.executed_history_ids, (), 250) == [("key_down","A")]
    assert events(b.turn.assistant_prefix_ids, ("A",), 250) == [("key_up","A")]
    assert events(b.turn.executed_history_ids, ("A",), 500) == [("key_up","A"), ("key_down","B")]
    assert events(c.turn.assistant_prefix_ids, ("B",), 250) == [("key_up","B")]
    archived = training.history_context_entries(c.history_state)[-2:]
    for item, earlier in zip(archived, (a,b), strict=True):
        suffix = earlier.turn.executed_history_ids + training.message_end_ids(DeterministicTextTokenizer())
        assert item.ids[-len(suffix):] == suffix
    batch = training.build_session_training_batch((b,c), max_context_tokens=32768,
        context_budget_kind="history_prefix", shared_prefix_token_count=0, shared_prefix_history_count=0,
        continuous_segment_id=b.continuous_segment_id)
    for i, sample in enumerate((b,c)):
        offset = batch.context_lengths[i]
        prefix = sample.turn.assistant_prefix_ids
        assert tuple(batch.input_ids[i, offset-len(prefix):offset].tolist()) == prefix
        assert batch.labels[i,:offset].eq(-100).all()
        assert tuple(batch.labels[i,offset:offset+len(sample.target_ids)].tolist()) == sample.target_ids


def test_excluded_window_preserves_earlier_context_and_timing_changes_identity(
    tmp_path, monkeypatch
):
    root = _write_session(tmp_path / "source", steps=35)
    before = _build(root, 500, monkeypatch)
    session = training.load_recording_session(root)
    session["window_annotations"] = {before[1].turn.window_id: {"mode": "exclude"}}
    (root / "session.json").write_text(json.dumps(session), encoding="utf8")
    after = _build(root, 500, monkeypatch)
    assert after[1].turn.window_id == before[2].turn.window_id
    assert (
        after[1].history_frame_count == before[2].history_frame_count == 2
        and after[1].continuous_segment_id == after[0].continuous_segment_id
    )
    other = _build(root, 750, monkeypatch)
    assert (
        before[0].ordered_data_fingerprint
        != after[0].ordered_data_fingerprint
        != other[0].ordered_data_fingerprint
    )


@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_silent_actions_and_pixels_are_context_only_in_training_and_review(tmp_path, monkeypatch, ms):
    import numpy as np
    from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, iter_recording_steps
    from guipilot.recorder.recording_quality import training_pictures
    from guipilot.recorder.window_review import load_window_review, save_supervision_ranges

    # Deliberately use three different observed images. B is fully executed
    # before C's observation, so it must occur in history, not in the queue.
    root = tmp_path / "quiet"
    with RecordingSessionWriter(root, system_prompt="测试", initial_task="整理背包",
                                capture_width=16, capture_height=8) as writer:
        for timestamp in (0, 450, 1175, 1450, 2175, 2450, 2900):
            writer.write_step(np.full((8, 16, 3), timestamp % 250, dtype=np.uint8),
                              timestamp_ms=timestamp, input_snapshot=GuiInputSnapshot(timestamp / 1000, 0, 0))
        for t, keys in [(500, ("KEY_A",)), (580, ()), (1500, ("KEY_B",)),
                        (1580, ()), (2500, ("KEY_C",)), (2580, ())]:
            writer.write_input_event(timestamp_ms=t, event_type="fixture", context_only=1500 <= t < 2500,
                                     input_snapshot=GuiInputSnapshot(t/1000, 0, 0, keys_down=keys))
        writer.finish_active_task()

    review = load_window_review(root, ms)
    a, b, c = review.rows
    assert b.context_only and b.skip_reason == "" and not c.history_break
    assert not any(e.get("context_only") for e in c.queued_events)
    report = training_pictures(review.rows, ms, steps=tuple(iter_recording_steps(root)))
    assert (report.used, report.context_only, report.skipped) == (2, 1, 0)
    assert "静默 1 组" in report.summary()
    summary = training.inspect_session_training_sequence([root], prediction_window_ms=ms)
    assert (summary.turn_count, summary.included_turn_count, summary.excluded_turn_count) == (3, 2, 1)
    plan = _build(root, ms, monkeypatch)
    assert [s.turn.window_id for s in plan] == [a.window_id, c.window_id]
    assert plan[0].continuous_segment_id == plan[1].continuous_segment_id
    assert plan[1].history_frame_count == 2
    history = training.history_context_entries(plan[1].history_state)
    assert [entry.frame_pair for entry in history if entry.frame_pair] == [
        (a.image_path, b.image_path), (b.image_path, c.image_path)]
    archived = executed_between_observations(b, c)
    assert archived in [tuple(entry.ids[-len(archived)-2:-2]) for entry in history]
    assert ("key_down", "B") in [(e.kind, e.value) for g in decode_window_actions(
        archived + (WINDOW_END_ID,), initial_state=b.source_state) for e in g.events]
    cycler = training.SessionTrainingBatchCycler.from_samples(
        plan, max_history_prefix_tokens=32768, micro_batch_size=2,
        action_protocol=plan.config.action_protocol, training_mode=JOINT)
    batch = cycler.batch_for_step()
    assert int(batch.history_memory_mask.sum()) == 2
    assert int((batch.labels != -100).sum()) == len(a.target_ids) + len(c.target_ids)
    assert (batch.labels[1, :batch.context_lengths[1]] == -100).all()
    span = [(b.target_start_us, b.target_end_us)]
    edited = save_supervision_ranges(review, span, "include")
    # With the silence boundary removed, a 1,320ms cold window absorbs B.
    assert all(row.loss_enabled for row in edited.effective)
    assert not any(row.history_break for row in edited.effective[1:])
    assert len(_build(root, ms, monkeypatch)) == (2 if ms == 1000 else 3)
    assert sum(len(row.target_events) for row in edited.effective) == 6
    excluded = save_supervision_ranges(edited, span, "exclude")
    assert excluded.row(1).keep_in_context and excluded.row(1).context_only and not excluded.row(2).history_break
    quiet_again = _build(root, ms, monkeypatch)
    assert len(quiet_again) == 2 and quiet_again[1].history_frame_count == 2
    assert training.history_context_token_ids(quiet_again[1].history_state) == training.history_context_token_ids(plan[1].history_state)
    restored = save_supervision_ranges(excluded, span, "exclude")
    assert restored is excluded
    assert restored.row(1).context_only and _build(root, ms, monkeypatch)[1].history_frame_count == 2


def test_switch_task_during_dense_inputs_keeps_both_tasks_but_separates_targets(tmp_path, monkeypatch):
    from tests.test_recorder_wheel_clock import _session
    from guipilot.recorder.window_review import load_window_review

    _session(tmp_path, [("wheel_open", 300, 0), ("task_switch", 1200, 0), ("wheel_close", 5300, 0)])
    review = load_window_review(tmp_path, 500)
    a, b = review.rows
    assert a.task_id != b.task_id and b.task_text == "整理背包"
    assert (a.target_start_us, a.target_end_us, b.target_start_us) == (100000, 400000, 400000)
    assert b.observation_us == 400000 and b.image_timestamp_us == 395000
    assert b.actual_lead_us == 0 and not b.prefix_ids and not b.queued_events
    assert not b.history_break and a.keep_in_context and b.loss_enabled
    assert [e.value for e in a.target_changes] == ["A", "A"]
    assert [e.value for e in b.target_changes] == ["B"]
    plan = _build(tmp_path, 500, monkeypatch)
    assert len(plan) == 2 and plan[1].history_frame_count == 1
    entries = training.history_context_entries(plan[1].history_state)
    assert [e.task_text for e in entries] == ["", "", "整理背包"]
    assert [e.entry_kind.value for e in entries] == ["task", "turn", "task"]
    assert plan[0].continuous_segment_id == plan[1].continuous_segment_id
    assert a.target_ids == plan[0].target_ids and b.target_ids == plan[1].target_ids
    assert "整理背包" not in [e.task_text for e in training.history_context_entries(plan[0].history_state)]


@pytest.mark.parametrize("held_ms", [3000, 5000])
@pytest.mark.parametrize("ms", [500, 750, 1000])
def test_long_walk_only_trains_down_and_release(tmp_path, monkeypatch, ms, held_ms):
    import numpy as np
    from tests.canonical_recording_helpers import EventfulTestSessionWriter
    from guipilot.capture import GuiInputSnapshot

    root = tmp_path / "walk"
    with EventfulTestSessionWriter(
        root, system_prompt="游戏助手", capture_width=16, capture_height=8,
        capture_region=dict(left=0,top=0,width=16,height=8), overwrite=True,
    ) as writer:
        writer.start_task("保持向左直到松开")
        for timestamp in [0, 500, *range(1000, 500 + held_ms, 500), 500+held_ms, 800+held_ms]:
            writer.write_step(
                np.zeros((8,16,3), dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(timestamp_s=timestamp/1000, cursor_x=5, cursor_y=5,
                    keys_down=("KEY_LEFT",) if 500 <= timestamp < 500+held_ms else ()),
                timestamp_ms=timestamp)
        writer.finish_task(status="achieved")
    plan=_build(root,ms,monkeypatch)
    assert len(plan)==2
    down, up = plan
    assert down.turn.dt_ms==held_ms
    assert len(down.target_ids)==3  # Left + duration + EOS
    assert up.history_frame_count==1
    for sample,kind in [(down,"key_down"),(up,"key_up")]:
        groups=decode_window_actions(sample.target_ids,initial_state=sample.turn.current_input_state)
        assert [(e.kind,e.value) for g in groups for e in g.events]==[(kind,"LEFT")]
    assert sum(group.duration_ms for group in decode_window_actions(down.target_ids))==held_ms
