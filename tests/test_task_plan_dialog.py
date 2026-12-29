"""Task role explanations and in-memory draft behavior; no recordings are changed."""
from types import SimpleNamespace
import tkinter as tk
from unittest.mock import Mock

import pytest

from guipilot.recorder import task_plan_dialog as module
from guipilot.recorder.desktop_widgets import DesktopUiMixin
from guipilot.task_hierarchy import task_roles


@pytest.fixture
def dialog(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda kind, error, trace: errors.append(error)
    app = DesktopUiMixin()
    app.root = root
    tasks = [
        {"task_id": str(i), "user_instruction": text}
        for i, text in enumerate(("登录游戏", "跟随主线升级", "进副本刷图", "", "换角色", "对话", "结束"))
    ]
    tasks[1]["is_parent"] = tasks[4]["is_parent"] = True
    rows = [SimpleNamespace(task_id=str(i), loss_enabled=loss)
            for i, loss in [(0, True), (1, True), (2, False), (2, True), (3, True), (4, True), (5, False)]]
    doc = SimpleNamespace(rows=rows, session={"task_segments": tasks}, row=rows.__getitem__, read_only=False)
    monkeypatch.setattr(module.messagebox, "showwarning", Mock())
    monkeypatch.setattr(module.messagebox, "askyesno", Mock(return_value=False))
    d = module.TaskPlanDialog(app, doc, 0, Mock())
    try:
        root.update()
        yield d
        root.update()
        assert not errors
    finally:
        root.destroy()


def test_think_example_preview_shows_the_visible_instruction_and_keeps_the_draft(dialog):
    d = dialog
    d._select_index(2)
    text = "<think>根据提示打开菜单。\n本组完整操作： Esc3 esc2</think> 打开菜单"
    d.editor.replace("1.0", "end-1c", text)
    d.window.update()
    assert "鼓励思考" in d.preview_title.cget("text")
    assert "打开菜单" in d.preview.cget("text") and "Esc3" not in d.preview.cget("text")
    assert d._edits()["2"] == (text, False, True)


def test_note_without_public_goal_is_editable_but_not_a_chat_intention(dialog):
    d = dialog
    d._select_index(2)
    text = "<think>目标已经靠近，A 是里·鬼剑术。\n本组完整操作： A3 a2</think>"
    d.editor.replace("1.0", "end-1c", text)
    d.window.update()
    _, role, caption, mode, _ = d.tree.item("2", "values")
    assert mode == "鼓励思考"
    assert "仅推导" in role and "目标已经靠近" in caption
    assert "A3" not in caption and "未填写意图" not in caption
    assert "不发送聊天意图" in d.preview.cget("text")
    assert d._edits()["2"] == (text, False, True)
    assert task_roles(d.tasks)["2"].public_intent == ""
    d.think_toggle.invoke()
    assert d.tree.set("2", "think") == "抑制思考"
    assert d._edits()["2"] == (text, False, False)
    assert "首词负监督" in d.preview_title.cget("text")
    d._select_index(3)
    d._select_index(2)
    assert not d.think_supervision.get()
    d.editor.replace("1.0", "end-1c", "不带推导的子目标")
    d.window.update()
    assert not d.think_toggle.winfo_manager()
    assert d._edits()["2"][2]
    assert d.tree.set("2", "think") == "—"


def test_click_think_cell_selects_and_edits_only_the_clicked_task(dialog, monkeypatch):
    d = dialog
    d._select_index(2)
    d.editor.replace("1.0", "end-1c", "<think>需要转向</think>")
    d.window.update()
    d._select_index(3)
    d.editor.replace("1.0", "end-1c", "<think>打开菜单</think> 整理物品")
    d.window.update()
    assert d.tree.heading("think", "text") == "思考策略"
    assert d.tree.set("2", "think") == d.tree.set("3", "think") == "鼓励思考"
    assert d.tree.set("1", "think") == d.tree.set("5", "think") == "—"
    monkeypatch.setattr(d.tree, "identify_region", lambda x, y: "cell")
    monkeypatch.setattr(d.tree, "identify_column", lambda x: "#4")
    monkeypatch.setattr(d.tree, "identify_row", lambda y: "2")
    event = SimpleNamespace(x=0, y=0)
    assert d._click_supervision(event) == "break"
    assert d._double_click(event) == "break"
    assert d.selected == 2 and d.tree.set("2", "think") == "抑制思考"
    assert not d.think_supervision.get() and d.tree.set("3", "think") == "鼓励思考"
    assert d._edits()["3"][0].endswith("整理物品")
    assert "supervise_think_open" not in d.originals[2]
    d._toggle_selected()
    assert d.tree.set("2", "think") == "鼓励思考"
    d.doc.read_only = True
    d._click_supervision(event)
    assert d.tree.set("2", "think") == "鼓励思考"
    d.doc.read_only = False
    d._select_index(1)
    d._toggle_selected()
    assert "1" not in d._edits()
    d._select_index(5)
    d.editor.replace("1.0", "end-1c", "<think>静默</think>")
    d.window.update()
    d._toggle_selected()
    assert d.tree.set("5", "think") == "—" and d._edits()["5"][2]


def test_user_goal_assistant_output_and_empty_task_are_distinct(dialog):
    d = dialog
    assert "user" in d.role.cget("text") and "仅用于当前" in d.range.cget("text")
    d._select_index(1)
    assert "user" in d.role.cget("text") and "2–4" in d.range.cget("text")
    assert d.preview.cget("text") == "跟随主线升级"
    d._select_index(2)
    assert "assistant" in d.role.cget("text")
    assert "意图 · 第 3 段" in d.tree.item("2", "values")[1]
    assert d.range.cget("text") == "属于第 2 段的长任务"
    assert "跟随主线升级" in d.description.cget("text")
    assert "第 4 组" in d.preview_title.cget("text")
    assert d.preview.cget("text").startswith("进副本刷图\n")
    d._select_index(3)
    assert "仅动作" in d.role.cget("text") and "仅动作 · 第 4 段" in d.tree.item("3", "values")[1]
    assert "<intention>" not in d.preview.cget("text")
    d._select_index(5)
    assert "无监督组" in d.role.cget("text")
    assert "子任务 · 第 6 段" in d.tree.item("5", "values")[1]
    assert "无监督组" == d.tree.item("5", "values")[-1]
    d._select_index(6)
    assert "无有效操作" == d.tree.item("6", "values")[-1]
    assert d._edits() == {}


def test_explicit_parent_end_leaves_later_unedited_tasks_independent(dialog):
    d = dialog
    d.tasks[2]["ends_parent"] = True
    d._refresh()
    roles = task_roles(d.tasks)
    assert roles["2"].parent_id == "1" and roles["3"].parent_id is None
    assert roles["4"].is_parent and roles["5"].parent_id == "4"
    d._select_index(1)
    assert "2–3" in d.range.cget("text")
    d._select_index(3)
    assert "独立用户指令" in d.tree.item("3", "values")[1]
    assert "user" in d.role.cget("text")
    d.tasks[2]["ends_parent"] = 1
    with pytest.raises(ValueError, match="布尔"):
        task_roles(d.tasks)


def test_live_preview_reassigns_only_until_next_start_and_saves_exact_text(dialog):
    d = dialog
    d._select_index(3)
    text = "回到城镇\n与 NPC 交谈。" * 20
    d.editor.replace("1.0", "end-1c", text)
    d.window.update()
    assert "…" in d.preview.cget("text") and "录制动作" in d.preview.cget("text")
    assert "意图" in d.tree.item("3", "values")[1]
    d._select_index(2)
    d.toggle_parent()
    assert "3–4" in d.range.cget("text")
    assert "意图 · 第 4 段" in d.tree.item("3", "values")[1]
    assert "子任务 · 第 6 段" in d.tree.item("5", "values")[1]
    d._select_index(3)
    assert d.range.cget("text") == "属于第 3 段的长任务"
    d._select_index(2)
    d.toggle_parent()
    assert "意图 · 第 4 段" in d.tree.item("3", "values")[1]
    d._step(1)
    assert d.range.cget("text") == "属于第 2 段的长任务"
    assert d.editor.get("1.0", "end-1c") == text
    assert d.doc.session["task_segments"][3]["user_instruction"] == ""
    d.apply()
    d.on_apply.assert_called_once_with(d, {"3": (text, False, True)}, 4)


def test_missing_long_goal_points_to_problem_before_saving_and_cancel_is_reversible(dialog):
    d = dialog
    d._select_index(3)
    d.toggle_parent()
    assert "第 4 段" in d.notice.cget("text") and "缺少" in d.notice.cget("text")
    d._select_index(6)
    d.apply()
    assert d.selected == 3 and not d.busy
    module.messagebox.showwarning.assert_called_once()
    d.on_apply.assert_not_called()
    d.close()
    assert d.window.winfo_exists() and not d.busy
    d.toggle_parent()
    assert not d._edits()
    assert task_roles(d.tasks)["3"].parent_id == "1"
