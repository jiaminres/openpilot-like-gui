import json

import numpy as np

import guipilot.recorder.live_annotation as live_annotation_module
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
from guipilot.recorder.live_annotation import (
    LiveRecordingOverlay,
    calculate_live_overlay_layout,
)
from guipilot.recorder.live_annotation_hotkey import radial_sector_index
from guipilot.recorder.live_annotation_state import (
    LiveAnnotationPreferences,
    LiveRecordingSnapshot,
    LiveRecordingSessionReader,
    load_live_annotation_preferences,
    nearest_task_boundary_step,
    parse_live_intent_presets,
    save_live_annotation_preferences,
    task_boundary_timestamp_ms,
)


def test_live_reader_waits_for_complete_jsonl_line(tmp_path):
    # Writer 的换行是 Step 提交边界；实时 UI 不能提前解析仍在写入的半行。
    session_dir = tmp_path / "session"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    with RecordingSessionWriter(
        session_dir,
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=0,
                cursor_y=0,
            ),
            timestamp_ms=0,
        )

    reader = LiveRecordingSessionReader(session_dir)
    assert reader.refresh().step_count == 1

    second_step = json.dumps(
        {
            "step_index": 1,
            "timestamp_ms": 120,
            "frame": {"path": "frames/frame_000001.png"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    split = len(second_step) // 2
    with (session_dir / "steps.jsonl").open("ab") as handle:
        handle.write(second_step[:split])
    assert reader.refresh().step_count == 1

    with (session_dir / "steps.jsonl").open("ab") as handle:
        handle.write(second_step[split:] + b"\n")
    snapshot = reader.refresh()
    assert snapshot.step_count == 2
    assert snapshot.step_timestamps_ms == (0, 120)


def test_live_reader_does_not_publish_old_session_while_overwrite_starts(tmp_path):
    # 控制浮层先创建时，覆盖模式不能短暂读取或继续缓存目标目录中的旧任务时间轴。
    session_dir = tmp_path / "session"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)

    with RecordingSessionWriter(
        session_dir,
        session_id="old-session",
        system_prompt="旧系统提示词",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=0,
                cursor_y=0,
            ),
            timestamp_ms=0,
        )

    reader = LiveRecordingSessionReader(
        session_dir,
        wait_for_session_replacement=True,
    )

    # 子进程尚未清理目录时返回 None，右侧历史和时间轴不会渲染旧会话。
    assert reader.refresh() is None

    with RecordingSessionWriter(
        session_dir,
        session_id="new-session",
        system_prompt="新系统提示词",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=1,
                cursor_y=1,
            ),
            timestamp_ms=0,
        )

    # 新 session_id 发布后从新 JSONL 的第 0 行开始，旧 Step 不会与它拼接。
    snapshot = reader.refresh()
    assert snapshot is not None
    assert snapshot.step_count == 1
    assert snapshot.step_timestamps_ms == (0,)


def test_live_reader_resets_cached_steps_when_session_id_changes(tmp_path):
    # 即使不是“等待覆盖”启动，运行中的 Reader 也必须识别同目录 session 身份变化。
    session_dir = tmp_path / "session"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)

    with RecordingSessionWriter(
        session_dir,
        session_id="first-session",
        system_prompt="第一次录制",
        overwrite=True,
    ) as writer:
        for step_index in range(2):
            writer.write_step(
                frame,
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=float(step_index),
                    cursor_x=step_index,
                    cursor_y=step_index,
                ),
                timestamp_ms=step_index * 100,
            )

    reader = LiveRecordingSessionReader(session_dir)
    assert reader.refresh().step_count == 2

    with RecordingSessionWriter(
        session_dir,
        session_id="second-session",
        system_prompt="第二次录制",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=2,
                cursor_y=2,
            ),
            timestamp_ms=0,
        )

    snapshot = reader.refresh()
    assert snapshot.step_count == 1
    assert snapshot.step_timestamps_ms == (0,)


def test_live_task_boundary_time_mapping_includes_current_timeline_end():
    timestamps = (0, 100, 250)

    assert (
        task_boundary_timestamp_ms(
            timestamps,
            3,
            live_end_ms=480,
        )
        == 480
    )
    assert (
        nearest_task_boundary_step(
            timestamps,
            210,
            live_end_ms=480,
        )
        == 2
    )


def test_live_clock_freezes_without_rolling_back_to_last_input_step(monkeypatch):
    # 最后一条输入 Step 在 35 秒；界面继续运行 5 秒后应显示 40 秒。
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.snapshot = LiveRecordingSnapshot(
        step_timestamps_ms=(35_000,),
        frame_paths=(),
        task_segments=(),
        intent_text_presets=(),
        session_updated_at="",
    )
    overlay.visible_clock_base_ms = 35_000
    overlay.visible_clock_anchor_perf = 100.0
    overlay.paused = False
    overlay.pause_button = None
    overlay.resume_button = None

    # mutable clock 让测试依次覆盖运行、暂停等待和恢复三个阶段。
    sampled_time = {"perf": 105.0}
    monkeypatch.setattr(
        live_annotation_module.time,
        "perf_counter",
        lambda: sampled_time["perf"],
    )

    assert overlay._live_end_ms() == 40_000

    # 点击暂停必须冻结用户此刻看到的 40 秒，不能回退到最后 Step 的 35 秒。
    overlay.set_paused(True)
    sampled_time["perf"] = 112.0
    assert overlay._live_end_ms() == 40_000

    # 恢复后从冻结值继续推进，暂停期间的 7 秒不会计入录制逻辑时间。
    overlay.set_paused(False)
    sampled_time["perf"] = 114.0
    assert overlay._live_end_ms() == 42_000


def test_radial_sector_index_starts_at_top_and_uses_center_dead_zone():
    assert (
        radial_sector_index(
            100,
            20,
            center_x=100,
            center_y=100,
            sector_count=8,
            dead_zone_radius=20,
        )
        == 0
    )
    assert (
        radial_sector_index(
            180,
            100,
            center_x=100,
            center_y=100,
            sector_count=8,
            dead_zone_radius=20,
        )
        == 2
    )
    assert (
        radial_sector_index(
            105,
            105,
            center_x=100,
            center_y=100,
            sector_count=8,
            dead_zone_radius=20,
        )
        is None
    )


def test_live_annotation_preferences_round_trip(tmp_path):
    settings_path = tmp_path / "recorder_settings.json"

    save_live_annotation_preferences(
        LiveAnnotationPreferences(hotkey="F10"),
        settings_path,
    )

    assert load_live_annotation_preferences(settings_path) == (
        LiveAnnotationPreferences(hotkey="F10")
    )


def _rectangles_overlap(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> bool:
    # 测试矩形使用 (x, y, width, height)，边界接触不算覆盖。
    left_x, left_y, left_width, left_height = left
    right_x, right_y, right_width, right_height = right
    return (
        left_x < right_x + right_width
        and left_x + left_width > right_x
        and left_y < right_y + right_height
        and left_y + left_height > right_y
    )


def test_full_screen_overlay_windows_do_not_overlap():
    # 全屏捕获时四块面板回退到屏内，但仍为中央捕获区留下有效面积。
    layout = calculate_live_overlay_layout(
        (0, 0, 2560, 1440),
        (0, 0, 2560, 1440),
    )
    panels = (
        layout.top_bar,
        layout.quick_panel,
        layout.history_panel,
        layout.timeline_panel,
    )

    for index, left in enumerate(panels):
        for right in panels[index + 1 :]:
            assert not _rectangles_overlap(left, right)

    radial_x, radial_y, radial_width, radial_height = layout.radial_bounds
    assert radial_x > 0
    assert radial_y > 0
    assert radial_width > 1_000
    assert radial_height > 1_000


def test_window_capture_places_side_panels_outside_when_space_is_available():
    # 居中的窗口捕获应把左右栏、顶部和时间轴放到目标应用外侧。
    layout = calculate_live_overlay_layout(
        (0, 0, 1920, 1080),
        (475, 271, 1394, 844),
    )

    quick_x, _quick_y, quick_width, _quick_height = layout.quick_panel
    history_x, _history_y, _history_width, _history_height = layout.history_panel
    _top_x, top_y, _top_width, top_height = layout.top_bar
    _timeline_x, timeline_y, _timeline_width, _timeline_height = layout.timeline_panel

    # 四块控制面板与录制区域边界直接贴合，不暴露桌面底色形成黑缝。
    assert quick_x + quick_width == 475
    assert history_x == 1394
    assert top_y + top_height == 271
    assert timeline_y == 844
    assert layout.radial_bounds == (475, 271, 919, 573)


def test_small_desktop_overlay_panels_stay_in_bounds_without_overlap():
    # 极小桌面和贴底捕获区没有足够外侧空间，四块常驻面板必须回退到屏幕四边。
    screen_bounds = (0, 0, 320, 480)
    layout = calculate_live_overlay_layout(
        screen_bounds,
        (101, 468, 198, 480),
    )
    panels = (
        layout.top_bar,
        layout.quick_panel,
        layout.history_panel,
        layout.timeline_panel,
    )

    for panel_x, panel_y, panel_width, panel_height in panels:
        assert panel_width > 0
        assert panel_height > 0
        assert screen_bounds[0] <= panel_x
        assert screen_bounds[1] <= panel_y
        assert panel_x + panel_width <= screen_bounds[2]
        assert panel_y + panel_height <= screen_bounds[3]

    for index, left in enumerate(panels):
        for right in panels[index + 1 :]:
            assert not _rectangles_overlap(left, right)


def test_timeline_maps_complete_recording_into_visible_track():
    # 整段适配时间轴必须把 0 和当前录制末端固定映射到可见轨道的左右边界。
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.timeline_left_padding = 10
    overlay.timeline_right_edge = 990
    overlay.timeline_scale_end_ms = 768_000

    assert overlay._timeline_x(0) == 10
    assert overlay._timeline_x(768_000) == 990
    assert overlay._timeline_timestamp_ms(10) == 0
    assert overlay._timeline_timestamp_ms(990) == 768_000

    # 超出录制范围的坐标和时间都被限制在当前可拖动轨道内。
    assert overlay._timeline_x(900_000) == 990
    assert overlay._timeline_timestamp_ms(1_200) == 768_000


def test_timeline_tick_labels_expand_toward_visible_track():
    # Fake Canvas 只记录刻度文本；无需创建真实窗口即可验证首尾标签不会向外越界。
    class RecordingCanvas:
        def __init__(self) -> None:
            self.text_calls: list[tuple[float, float, dict[str, object]]] = []

        def create_line(self, *_args, **_kwargs) -> None:
            pass

        def create_text(self, x: float, y: float, **kwargs) -> None:
            self.text_calls.append((x, y, kwargs))

    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.timeline_left_padding = 10
    overlay.timeline_right_edge = 990
    overlay.timeline_scale_end_ms = 120_000
    canvas = RecordingCanvas()

    overlay._draw_timeline_ticks(canvas, live_end_ms=120_000)

    first_x, first_y, first_options = canvas.text_calls[0]
    last_x, last_y, last_options = canvas.text_calls[-1]
    assert (first_x, first_y, first_options["anchor"]) == (10, 17, "sw")
    assert (last_x, last_y, last_options["anchor"]) == (990, 17, "se")


def test_overlay_screenshot_flag_skips_windows_capture_exclusion(monkeypatch):
    # FakeWindow 覆盖 _create_overlay_window 使用的最小 Tk 顶层接口。
    class FakeWindow:
        def overrideredirect(self, _enabled: bool) -> None:
            pass

        def configure(self, **_kwargs) -> None:
            pass

        def attributes(self, *_args) -> None:
            pass

        def lift(self) -> None:
            pass

    exclusion_calls = []
    monkeypatch.setattr(
        live_annotation_module.tk,
        "Toplevel",
        lambda _root: FakeWindow(),
    )
    monkeypatch.setattr(
        live_annotation_module,
        "windows_exclude_window_from_capture",
        lambda window: exclusion_calls.append(window) or True,
    )

    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.root = object()
    overlay.show_in_screenshots = True
    overlay.windows_capture_excluded = True
    overlay._create_overlay_window(background="#FFFFFF")

    assert exclusion_calls == []

    # 关闭参数后仍执行生产截图排除，避免调试选项改变默认录制行为。
    overlay.show_in_screenshots = False
    overlay._create_overlay_window(background="#FFFFFF")
    assert len(exclusion_calls) == 1


def test_live_intent_presets_do_not_implicitly_copy_task_history():
    session = {
        "annotation": {"intent_text_presets": ["进图刷怪", "接取主线"]},
        "task_segments": [
            {
                "task_id": "task-1",
                "start_step": 0,
                "end_step": 1,
                "user_instruction": "历史任务",
                "status": "achieved",
                "color": "#00AA88",
            }
        ],
    }

    assert parse_live_intent_presets(session) == ("", "", "", "")


def test_radial_actions_use_four_presets_then_custom_and_new_unnamed_segment():
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.pending_intent_presets = None
    overlay.snapshot = LiveRecordingSnapshot(
        step_timestamps_ms=(),
        frame_paths=(),
        task_segments=(),
        intent_text_presets=("进图刷怪", "接取主线", "城镇补给", "整理背包"),
        session_updated_at="",
    )

    actions = overlay._radial_action_items()

    assert tuple(action.action for action in actions) == (
        "preset",
        "preset",
        "preset",
        "preset",
        "custom",
        "unlabeled",
        "context_only",
    )
    assert tuple(action.user_instruction for action in actions[:4]) == (
        "进图刷怪",
        "接取主线",
        "城镇补给",
        "整理背包",
    )
    assert actions[-2].label == "未命名段" and actions[-1].label == "静默"
    assert all(a.enabled and not a.active and not a.user_instruction for a in actions[-2:])


def test_radial_keyboard_selection_cycles_only_enabled_actions():
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.radial_actions = (
        live_annotation_module.RadialAction(label="一", action="preset"),
        live_annotation_module.RadialAction(
            label="禁用",
            action="preset",
            enabled=False,
        ),
        live_annotation_module.RadialAction(label="二", action="custom"),
    )
    overlay.radial_selected_index = None
    draw_calls = []
    overlay._draw_radial = lambda: draw_calls.append(overlay.radial_selected_index)

    assert overlay._move_radial_selection(1) == "break"
    assert overlay.radial_selected_index == 0

    overlay._move_radial_selection(1)
    assert overlay.radial_selected_index == 2

    overlay._move_radial_selection(-1)
    assert overlay.radial_selected_index == 0
    assert draw_calls == [0, 2, 0]


def test_closing_radial_restores_previous_cursor_and_foreground_window(monkeypatch):
    class FakeRadialWindow:
        def __init__(self) -> None:
            self.grab_released = False
            self.destroyed = False

        def grab_release(self) -> None:
            self.grab_released = True

        def destroy(self) -> None:
            self.destroyed = True

    restored = []
    monkeypatch.setattr(
        live_annotation_module,
        "windows_set_cursor_position",
        lambda position: restored.append(("cursor", position)) or True,
    )
    monkeypatch.setattr(
        live_annotation_module,
        "windows_activate_window",
        lambda window: restored.append(("window", window)) or True,
    )

    window = FakeRadialWindow()
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.radial_window = window
    overlay.radial_restore_foreground_window = 1234
    overlay.radial_restore_cursor_position = (20, 30)
    overlay.radial_canvas = object()
    overlay.radial_background_photo = object()
    overlay.radial_actions = ()
    overlay.radial_selected_index = None
    overlay.radial_intent_entry = object()
    overlay.radial_intent_error_label = object()

    overlay._close_radial()

    assert window.grab_released is True
    assert window.destroyed is True
    assert restored == [("cursor", (20, 30)), ("window", 1234)]
    assert overlay.radial_window is None


def test_failed_preset_command_does_not_publish_optimistic_ui_state():
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.pending_intent_presets = None
    overlay.send_command = lambda _command, _data: False
    render_calls = []
    overlay._render_quick_panel = lambda: render_calls.append(True)

    assert not overlay._publish_intent_presets(["进入副本"])
    assert overlay.pending_intent_presets is None
    assert render_calls == []


def test_failed_task_switch_does_not_report_success():
    overlay = LiveRecordingOverlay.__new__(LiveRecordingOverlay)
    overlay.snapshot = None
    overlay.send_command = lambda _command, _data: False
    statuses = []
    overlay.set_status = statuses.append

    overlay._switch_task("进入副本")

    assert statuses == []
