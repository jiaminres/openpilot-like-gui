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


@pytest.mark.parametrize("read_only", [True, False])
def test_gallery_drag_can_inspect_any_session_without_writing_or_seeking(read_only):
    app = ReviewGalleryMixin()
    app.review_state = SimpleNamespace(read_only=read_only, steps=range(20))
    app.gallery_keyframes = tuple(range(20))
    app.gallery_canvas = SimpleNamespace(canvasx=lambda x: x + 260, winfo_width=lambda: 700)
    app.root = Mock()
    app.playing = False
    app.gallery_selection = set()
    app.render_gallery = Mock()
    app.select_step = Mock()
    app._seek_gallery_progress = Mock()
    app.on_gallery_press(SimpleNamespace(x=264, y=146))  # caption outside the card
    assert not app.gallery_selection
    app.on_gallery_press(SimpleNamespace(x=300, y=146))
    app.on_gallery_drag(SimpleNamespace(x=5, y=46))  # y is on the progress line
    assert app.gallery_selection == {2, 3, 4}
    app.on_gallery_drag(SimpleNamespace(x=422, y=88))
    assert app.gallery_selection == {4, 5}
    app.on_gallery_release(None)
    assert app.gallery_drag_start is None
    app.root.after_cancel.assert_called_once()
    app._seek_gallery_progress.assert_not_called()
    app.gallery_drag_mode = "progress"
    app.on_gallery_drag(SimpleNamespace(x=200, y=8))
    app._seek_gallery_progress.assert_called_once_with(200)


@pytest.mark.parametrize("n", [25, 62056])
def test_header_pan_moves_only_viewport_without_snapping_or_changing_current_frame(n):
    app = ReviewGalleryMixin()
    app.review_state = SimpleNamespace(steps=range(n))
    app.gallery_keyframes = range(n)
    app.gallery_selection = {3, 4, 5}
    app.selected_step, app.current_page = 9, "review"
    app.playing = app._closing = False
    app.root, app.render_gallery, app._seek_gallery_progress = Mock(), Mock(), Mock()
    app._render_gallery_cards = Mock()
    app.select_step = Mock(side_effect=lambda i, **options: setattr(app, "selected_step", i))
    canvas = app.gallery_canvas = Mock()
    canvas.winfo_width.return_value = 800
    left = [650]
    canvas.canvasx.side_effect = lambda x: x + left[0]
    canvas.xview_moveto.side_effect = lambda fraction: left.__setitem__(0, round(fraction*(n*130 + 20)))

    def event(x, y=15):
        return SimpleNamespace(x=x, y=y)

    app.on_gallery_press(event(500))
    app.on_gallery_release(event(499))
    app.select_step.assert_not_called()
    app.on_gallery_press(event(500))
    for x in (497, 467, 403, 361, 280, 240):
        app.on_gallery_drag(event(x, 40))
    assert left[0] == 910
    app.root.after.assert_called_once()
    app._render_gallery_pan()
    app._render_gallery_cards.assert_called_once_with(panning=True)
    app.render_gallery.assert_not_called()
    app.select_step.assert_not_called()
    app.on_gallery_drag(event(640, 87))
    app.on_gallery_release(event(633, 127))
    assert left[0] == 517 and app.selected_step == 9 and app.gallery_selection == {3, 4, 5}
    app.root.after_cancel.assert_called_once()
    assert app.gallery_scroll_after_id is None and app.gallery_drag_mode is None
    app.on_gallery_press(event(400))
    app.on_gallery_release(event(400-130*n))
    assert app.selected_step == 9 and left[0] == n*130 + 20 - 800
    app.on_gallery_press(event(400))
    app.on_gallery_release(event(400+130*n))
    assert app.selected_step == 9 and left[0] == 0
    assert app.gallery_selection == {3, 4, 5}
    app.select_step.assert_not_called()
    app._seek_gallery_progress.assert_not_called()


def test_drag_can_extend_past_viewport_and_stops_on_release():
    app = ReviewGalleryMixin()
    app.review_state = SimpleNamespace(read_only=True, steps=range(20))
    app.gallery_keyframes = tuple(range(20))
    canvas = app.gallery_canvas = Mock()
    canvas.winfo_width.return_value = 512
    canvas.xview.return_value = (0, .2)
    offset = [0]
    canvas.canvasx.side_effect = lambda x: x + offset[0]
    canvas.xview_scroll.side_effect = lambda direction, _: offset.__setitem__(0, offset[0] + direction*130)
    app.root, app.select_step, app.render_gallery = Mock(), Mock(), Mock()
    app.playing = app._closing = False
    app.current_page = "review"
    app.gallery_selection = set()
    app.on_gallery_press(SimpleNamespace(x=50, y=90))
    drag = SimpleNamespace(x=580, y=145)
    app.on_gallery_drag(drag)
    assert app.gallery_selection == {0, 1, 2, 3}
    app._scroll_gallery_drag()
    assert app.gallery_selection == {0, 1, 2, 3, 4}
    app.on_gallery_release(drag)
    app._scroll_gallery_drag()
    canvas.xview_scroll.assert_called_once_with(1, "units")
    assert app.gallery_scroll_after_id is None and app.gallery_drag_mode is None
    # Even a press and release with no intervening Motion selects both ends.
    app.on_gallery_press(SimpleNamespace(x=290, y=88))
    app.on_gallery_release(SimpleNamespace(x=45, y=88))
    assert app.gallery_selection == {1, 2, 3}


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


def test_inspector_keeps_mouse_warnings_and_key_states_without_a_text_preview():
    decision = SimpleNamespace(action_segments=(), annotation_step=0)
    state = SimpleNamespace(decision_projection=object(), steps=({"input_state": {
        "keys_down": ["KEY_A"], "mouse_buttons_down": ["MOUSE_LEFT"], "cursor": {"x": -1, "y": 0}}},),
        decision_by_source={0: decision})
    app = SimpleNamespace(review_state=state, selected_step=0, render_keyboard=Mock(), render_mouse=Mock(),
                          hide_mouse_warning_tooltip=Mock(), mouse_label=Mock())
    ReviewGalleryMixin.render_inspector(app)
    app.render_keyboard.assert_called_once_with({"KEY_A"})
    app.render_mouse.assert_called_once_with({"MOUSE_LEFT"})
    assert "窗口外" in app.mouse_warning_text
    assert "[-1,0]" in app.mouse_label.configure.call_args.kwargs["text"]
    app.review_state = None
    ReviewGalleryMixin.render_inspector(app)
    app.render_keyboard.assert_called_with(set())
    app.render_mouse.assert_called_with(set())
    assert not hasattr(app, "action_text")


def test_inspector_no_longer_renders_or_formats_duplicate_per_frame_explanations():
    body = inspect.getsource(ReviewPageMixin._build_review_tab)
    assert "原始操作" not in body and "逐帧释义" not in body
    inspector = inspect.getsource(ReviewGalleryMixin.render_inspector)
    assert "action_preview" not in inspector and "action_text" not in inspector
    assert "本组释义" in inspect.getsource(WindowReviewPanel.build_inspector)
