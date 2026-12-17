"""Read-only review is visible and inert, while navigation and full text remain usable."""
import ast
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.review_gallery import ReviewGalleryMixin
from guipilot.recorder.review_page import ReviewPageMixin
from guipilot.recorder.review_player import ReviewPlayerMixin


class Widget:
    def __init__(self): self.options = {}
    def configure(self, **kwargs): self.options.update(kwargs)


def owner(*, read_only=False, final=False, pending=False, loaded=True):
    app = ReviewPageMixin()
    app.selected_step = 0
    app.review_state = (SimpleNamespace(read_only=read_only, screenshot_by_source={
        0: SimpleNamespace(role="final_result" if final else "decision_source")}) if loaded else None)
    app.review_load_pending_dir = "pending" if pending else None
    app.review_read_only_banner = Widget()
    button, entry, navigation = Widget(), Widget(), Widget()
    app.review_edit_widgets = [button, SimpleNamespace(entry=entry)]
    app._gallery_selected_steps = lambda: []
    app.navigation = navigation
    return app, button, entry


@pytest.mark.parametrize("options,reason", [({"read_only": True}, "只读"),
    ({"final": True}, "结果画面只读"), ({"pending": True}, "刷新"), ({"loaded": False}, "尚未载入")])
def test_all_write_buttons_and_entry_interiors_disable_with_persistent_banner(options, reason):
    app, button, entry = owner(**options)
    app._refresh_review_edit_controls()
    assert button.options["state"] == entry.options["state"] == "disabled"
    assert reason in app.review_read_only_banner.options["text"]
    assert app.navigation.options == {}  # Play/seek controls were not registered as mutators.
    app.status = SimpleNamespace(set=Mock())
    app.status.set("正在构建画廊")
    assert reason in app.review_read_only_banner.options["text"]


def test_writable_reload_reenables_edits_and_bulk_result_selection_disables_them():
    app, button, entry = owner(read_only=True)
    app._refresh_review_edit_controls()
    app.review_state.read_only = False
    app._refresh_review_edit_controls()
    assert button.options["state"] == entry.options["state"] == "normal"
    assert "可编辑标注" in app.review_read_only_banner.options["text"]
    app.review_state.screenshot_by_source[7] = SimpleNamespace(role="final_result")
    app._gallery_selected_steps = lambda: [0, 7]
    app._refresh_review_edit_controls()
    assert button.options["state"] == entry.options["state"] == "disabled"
    assert "所选范围" in app.review_read_only_banner.options["text"]


def test_all_sixteen_annotation_mutators_are_registered_not_session_load_or_navigation():
    tree = ast.parse(inspect.getsource(ReviewPageMixin))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "extend"
        and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "review_edit_widgets"]
    assert len(calls) == 1
    names = {node.id for node in calls[0].args[0].elts}
    assert names == {"insert_task_button", "delete_task_button", "save_task_button", "task_text_entry",
        "exclude_range_button", "include_range_button", "clear_training_range_button", "gallery_intent_entry",
        "apply_gallery_intent_button", "clear_gallery_intent_button", "force_include_button",
        "force_exclude_button", "inherit_training_button", "text_override_button", "empty_intent_button",
        "inherit_intent_button"}


def test_read_only_progress_does_not_create_task_boundary_hitareas_but_still_seeks():
    app = SimpleNamespace(progress_canvas=Mock(), review_state=SimpleNamespace(steps=({}, {}, {}),
        read_only=True, screenshot_by_source={}), selected_step=0, _draw_task_progress_track=Mock(),
        _draw_progress_handle=Mock(), select_step=Mock(), progress_boundary_hitboxes=[(1, 1, 2, 2, 1)])
    app.progress_canvas.winfo_width.return_value = 300
    ReviewGalleryMixin.render_progress(app)
    assert app.progress_boundary_hitboxes == []
    assert app._draw_task_progress_track.call_args.kwargs["draw_boundaries"] is False
    ReviewGalleryMixin.on_progress_click(app, SimpleNamespace(x=150, y=14))
    assert app.select_step.call_count == 1


def test_read_only_gallery_selection_drag_is_inert_but_progress_drag_still_seeks():
    app = SimpleNamespace(review_state=SimpleNamespace(read_only=True, screenshot_by_source={}),
        selected_step=0, gallery_drag_mode="selection", gallery_drag_start=0, gallery_selection={2},
        _gallery_index_at=lambda _x, _y: 3, render_gallery=Mock(), _seek_gallery_progress=Mock())
    ReviewGalleryMixin.on_gallery_drag(app, SimpleNamespace(x=200, y=50))
    assert app.gallery_selection == {2} and app.gallery_drag_start is None
    assert app.render_gallery.call_count == 0
    app.gallery_drag_mode = "progress"
    ReviewGalleryMixin.on_gallery_drag(app, SimpleNamespace(x=200, y=8))
    app._seek_gallery_progress.assert_called_once_with(200)


def test_stale_image_drag_flags_cannot_preview_or_schedule_any_write_in_decision_view():
    state = SimpleNamespace(steps=({},), decision_projection=object())
    app = SimpleNamespace(review_state=state, selected_step=0, cursor_dragging=True,
        cursor_drag_moved=True, cursor_drag_target_index=3, _update_cursor_drag_preview=Mock(),
        _write_recording_steps_async=Mock())
    ReviewPlayerMixin.on_player_mouse_drag(app, SimpleNamespace(x=1, y=1))
    assert app.cursor_dragging is False and app.cursor_drag_target_index is None
    app._update_cursor_drag_preview.assert_not_called()
    app.cursor_drag_target_index = 3
    ReviewPlayerMixin._persist_cursor_drag(app)
    app._write_recording_steps_async.assert_not_called()


def test_long_merged_action_is_complete_and_viewport_returns_to_first_line():
    text = "\n".join(f"鼠标移动到第{index}个位置；保持10毫秒" for index in range(120))
    decision = SimpleNamespace(human_action_text=text, action_segments=(), annotation_step=0)
    state = SimpleNamespace(decision_projection=object(), steps=({"input_state": {
        "keys_down": [], "mouse_buttons_down": [], "cursor": {"x": 0, "y": 0}}},), session={},
        decision_by_source={0: decision}, screenshot_by_source={0: SimpleNamespace(role="decision_source")})
    app = SimpleNamespace(review_state=state, selected_step=0, render_keyboard=Mock(), render_mouse=Mock(),
        hide_mouse_warning_tooltip=Mock(), mouse_label=Mock(), action_text=Mock(),
        effective_training_label=Mock(), effective_intent_label=Mock(), effective_intent_for_step=lambda _: ("", ""))
    ReviewGalleryMixin.render_inspector(app)
    assert app.action_text.insert.call_args.args[1] == text
    app.action_text.yview_moveto.assert_called_once_with(0)
    assert app.action_text.configure.call_args.kwargs["state"] == "disabled"


def test_action_box_has_local_scrollbar_and_wheel_does_not_move_inspector():
    tree = ast.parse(inspect.getsource(ReviewPageMixin))
    wheel = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "scroll_action_text")
    app = SimpleNamespace(action_text=SimpleNamespace(yview_scroll=Mock()))
    namespace = {"self": app}
    exec(compile(ast.Module(body=[wheel], type_ignores=[]), "review-local-wheel", "exec"), namespace)
    assert namespace["scroll_action_text"](SimpleNamespace(delta=-120)) == "break"
    app.action_text.yview_scroll.assert_called_once_with(1, "units")
    body = inspect.getsource(ReviewPageMixin._build_review_tab)
    assert "self.action_scrollbar" in body and "yscrollcommand=self.action_scrollbar.set" in body
    assert "可上下滚动查看完整合并操作" in body
