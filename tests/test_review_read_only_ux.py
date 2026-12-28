"""Read-only review is visible and inert, while navigation and full text remain usable."""
import ast
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder.review_annotation import ReviewAnnotationMixin
from guipilot.recorder.review_gallery import ReviewGalleryMixin
from guipilot.recorder.review_page import ReviewPageMixin
from guipilot.recorder.review_player import ReviewPlayerMixin
from guipilot.recorder.window_review_page import WindowReviewPanel
from guipilot.task_hierarchy import session_task_roles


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


def test_only_task_and_two_range_mutators_are_registered_not_session_load_or_navigation():
    tree = ast.parse(inspect.getsource(ReviewPageMixin))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "extend"
        and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "review_edit_widgets"]
    assert len(calls) == 1
    names = {node.id for node in calls[0].args[0].elts}
    assert names == {"insert_task_button", "delete_task_button", "save_task_button", "task_text_entry",
        "exclude_range_button", "include_range_button"}


class _Progress(ReviewGalleryMixin, ReviewAnnotationMixin):
    def __init__(self, read_only):
        # The last two tasks are closer together than one pixel at this width.
        tasks = [
            dict(task_id="p", start_step=0, end_step=200, user_instruction="用户目标", is_parent=True),
            dict(task_id="a", start_step=200, end_step=400, user_instruction="选择入口"),
            dict(task_id="b", start_step=400, end_step=410, user_instruction=""),
            dict(task_id="c", start_step=410, end_step=800, user_instruction="打开背包"),
            dict(task_id="q", start_step=800, end_step=801, user_instruction="新目标", is_parent=True),
            dict(task_id="d", start_step=801, end_step=1000, user_instruction="查看提示"),
        ]
        self.review_state = SimpleNamespace(steps=range(1000), session={"task_segments": tasks},
            read_only=read_only, screenshot_by_source={0: SimpleNamespace(role="observation")})
        self.progress_canvas = Mock()
        self.progress_canvas.winfo_width.return_value = 220
        self._draw_progress_handle = Mock(return_value=99)
        self.status = Mock()
        self.pause_playback = Mock()
        self.selected_step = 0
        self.refresh_review_range_cache()

    def select_step(self, step, **kwargs):
        self.selected_step = step
        self.render_progress()


@pytest.mark.parametrize("read_only", [True, False])
def test_task_markers_navigate_in_both_modes_and_reuse_static_track(read_only):
    app = _Progress(read_only)
    app.render_progress()
    canvas = app.progress_canvas
    markers = [c for c in canvas.create_line.call_args_list if "task_boundary" in c.kwargs.get("tags", ())]
    assert [c.args[0] for c in markers] == [50, 90, 92, 170]
    assert ["task_intent" in c.kwargs["tags"] for c in markers] == [True, False, True, True]
    assert markers[0].kwargs["fill"] != markers[1].kwargs["fill"]
    assert markers[0].args[1] < markers[1].args[1]
    assert [b.label for b in app.progress_boundaries[170]] == ["用户指令", "子任务意图"]
    count = canvas.create_line.call_count
    for x, target in [(92, 410), (90, 400), (170, 800), (170, 801), (170, 800)]:
        app.on_progress_click(SimpleNamespace(x=x, y=14))
        assert app.selected_step == target
    assert "同位置 2 段" in app.status.set.call_args.args[0]
    app._draw_progress_handle.assert_called_once()
    assert canvas.create_line.call_count == count
    assert canvas.coords.call_count == 5
    assert app.review_state.read_only == read_only

    # Scrubbing through a column never snaps to the first task mapped to it.
    app.on_progress_click(SimpleNamespace(x=170, y=14, type="6"))
    assert app.selected_step == 799
    app.on_progress_click(SimpleNamespace(x=110, y=14))
    assert app.selected_step == 500


def test_marker_cache_tracks_page_resize_and_metadata_edits():
    app = _Progress(True)
    app.render_progress()
    app.review_state.history_page = SimpleNamespace(start_step=400, end_step=800)
    app.render_progress()
    assert list(app.progress_boundaries) == [15]
    assert app.progress_boundaries[15][0].number == 4
    app.progress_canvas.winfo_width.return_value = 420
    app.render_progress()
    assert list(app.progress_boundaries) == [20]
    app.review_state.session["task_segments"][3]["user_instruction"] = ""
    app.refresh_review_range_cache()
    app.render_progress()
    assert app.progress_boundaries[20][0].label == "任务边界"
    app.review_state = None
    app.render_progress()
    assert app.progress_boundaries == {}


def test_overlapping_markers_keep_navigation_priority_and_update_hover():
    app = _Progress(True)
    app.recording_prediction_window_ms = Mock()
    app.review_load_pending_dir = None
    panel = app.window_review = WindowReviewPanel(app)
    panel._same_source = lambda: True
    panel._select = Mock()
    rows = (SimpleNamespace(annotation_step=800, context_only=True, skip_reason="", history_reason=""),)
    panel.doc = SimpleNamespace(rows=rows, row=rows.__getitem__, history_starts=(0,), history_links=(),
                                roles=session_task_roles(app.review_state.session))
    app.review_state.window_review = panel.doc
    canvas = app.progress_canvas
    canvas.bbox.return_value = (5, 3, 120, 24)
    try:
        app.render_progress()
        for y in (6, 25):
            app.on_progress_click(SimpleNamespace(x=170, y=y))
            panel._select.assert_called_with(0)
        assert panel._select.call_count == 2 and app.selected_step == 0
        event = SimpleNamespace(x=170, y=14)
        panel._hover_progress(event)
        assert "用户指令" in canvas.create_text.call_args.kwargs["text"]
        app.on_progress_click(event)
        panel._hover_progress(event)
        hint = canvas.create_text.call_args.kwargs["text"]
        assert "第 6 段" in hint and "子任务意图" in hint and "同位置 2 段" in hint
        panel._hover_progress(SimpleNamespace(x=170, y=14, state=0x100))
        assert canvas.create_text.call_count == 2
        panel._compact = {0: 31}
        app.render_progress()
        assert canvas.create_polygon.call_args_list[-2].kwargs["tags"] == "compact"
        panel._compact.clear()
        app.render_progress()
        assert canvas.create_polygon.call_count == 4  # 三次静态轨道，另一次压缩点
    finally:
        panel._workers.shutdown(wait=False)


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
    assert "可上下滚动查看" not in body
