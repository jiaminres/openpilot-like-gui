import json
import os
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from guipilot.capture import (
    GuiInputSnapshot,
    RecordingSessionWriter,
    load_recording_session,
)
from guipilot.recorder import app
from guipilot.recorder.constants import RECORDING_CONTROL_POLL_INTERVAL_MS
from guipilot.recorder.recording_page import RecordingPageMixin


def _fixture_events(steps):
    """Explicit ideal event timeline for in-memory action-preview fixtures."""
    from guipilot.data.session_training import supervision_keyframe_for_transition
    events = []
    for index, step in enumerate(steps):
        step.setdefault("timestamp_ms", index * 130)
        if not index:
            continue
        previous, current = steps[index-1]["input_state"], step["input_state"]
        previous_comparison = {**previous, "wheel_delta": {"dx": 0, "dy": 0}}
        current_comparison = {**current, "wheel_delta": current.get("wheel_delta", {"dx": 0, "dy": 0})}
        if previous_comparison == current_comparison and not current.get("mouse_buttons_down"):
            continue
        _keyframe, reason = supervision_keyframe_for_transition(
            current_input_state=previous, target_input_state=current,
            semantic_keyframe_reason="")
        events.append({"event_index": len(events), "timestamp_ms": step["timestamp_ms"],
                       "event_type": reason if reason != "buffer" else "pointer_move",
                       "input_state": current})
    return events


def _preview_fixture(steps, index, *, action_space, input_events=None):
    return app.action_preview_for_step(
        steps, index, action_space=action_space,
        input_events=_fixture_events(steps) if input_events is None else input_events)


def test_desktop_review_state_loads_session_stats(tmp_path):
    session_dir = _write_session(tmp_path)

    state = app.load_desktop_review_state(session_dir)

    assert state.session_dir == session_dir
    assert state.stats["step_count"] == 3
    assert state.stats["dt_min_ms"] == 130
    assert state.stats["dt_max_ms"] == 130
    assert state.stats["dt_avg_ms"] == 130.0
    assert state.steps[0]["frame"]["path"] == "frames/frame_000000.png"
    assert state.input_events == ()
    assert state.stats["raw_event_count"] == 0


def test_desktop_review_state_honors_pre_cancelled_load(tmp_path):
    # 被更新请求替代的 worker 不能继续把完整 JSONL 载入内存。
    session_dir = _write_session(tmp_path)
    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(app.ReviewSessionLoadCancelled, match="载入已取消"):
        app.load_desktop_review_state(session_dir, cancel_event=cancel_event)


def test_desktop_review_state_loads_v3_raw_event_sidecar(tmp_path):
    session_dir = tmp_path / "v3-review"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    with RecordingSessionWriter(
        session_dir,
        system_prompt="测试系统提示词",
        overwrite=True,
        continuous_capture={
            "frames_per_second": 60.0,
            "main_frame_window_ms": 10,
            "observation_timing": "pre_event",
            "callback_lateness_ms": 100,
            "ring_seconds": 2.0,
        },
        capture_width=16,
        capture_height=8,
    ) as writer:
        writer.write_input_event(
            timestamp_ms=10,
            timestamp_us=10_000,
            event_type="key_press",
            input_snapshot=GuiInputSnapshot(
                0.01, 0, 0, keys_down=("KEY_A",)
            ),
        )
        for timestamp_ms in (0, 20):
            writer.write_step(
                frame,
                timestamp_ms=timestamp_ms,
                input_snapshot=GuiInputSnapshot(
                    timestamp_ms / 1000.0, 0, 0
                ),
                input_observation={
                    "strategy": (
                        "initial_snapshot" if timestamp_ms == 0 else "event_primary"
                    ),
                    "frame_role": "initial" if timestamp_ms == 0 else "event_primary",
                    "event_index": 0 if timestamp_ms else None,
                    "observation_timestamp_us": timestamp_ms * 1_000,
                    "changed": bool(timestamp_ms),
                },
            )
    state = app.load_desktop_review_state(session_dir)
    assert len(state.input_events) == 1
    assert state.input_events[0]["event_type"] == "key_press"
    assert state.stats["raw_event_count"] == 1
    assert state.stats["dt_avg_ms"] == 20.0
    assert "dt_ms" not in state.steps[1]
    assert state.steps[1]["dt_from_previous_observation_ms"] == 20


def test_failed_step_write_retry_merges_newer_edits_without_dropping_other_steps(
    tmp_path,
):
    # 写盘失败期间同一 session 可能收到新编辑；失败批次和新批次必须逐 step 合并。
    session_dir = tmp_path / "session"
    pending = OrderedDict(
        {
            session_dir: {
                2: {"step_index": 2, "value": "new-step-2"},
                3: {"step_index": 3, "value": "new-step-3"},
            },
            tmp_path / "other": {0: {"step_index": 0}},
        }
    )

    retry = app.prepend_failed_step_replacements(
        pending,
        session_dir,
        {
            1: {"step_index": 1, "value": "failed-step-1"},
            2: {"step_index": 2, "value": "old-step-2"},
        },
    )

    assert tuple(retry) == (session_dir, tmp_path / "other")
    assert retry[session_dir] == {
        1: {"step_index": 1, "value": "failed-step-1"},
        2: {"step_index": 2, "value": "new-step-2"},
        3: {"step_index": 3, "value": "new-step-3"},
    }


def test_pending_step_edit_recovery_roundtrip_applies_exact_file_version(tmp_path):
    # 关闭阶段的 sidecar 在下次载入前恢复，成功后必须删除，不能重复覆盖 JSONL。
    session_dir = _write_session(tmp_path)
    state = app.load_desktop_review_state(session_dir)
    replacement = dict(state.steps[1])
    replacement["input_state"] = dict(replacement["input_state"])
    replacement["input_state"]["keys_down"] = ["KEY_B"]

    recovery_path = app.save_pending_step_edits_recovery(session_dir, {1: replacement})

    assert recovery_path.exists()
    assert app.restore_pending_step_edits(session_dir) is True
    assert not recovery_path.exists()
    assert app.load_desktop_review_state(session_dir).steps[1]["input_state"][
        "keys_down"
    ] == ["KEY_B"]


def test_pending_step_edit_recovery_rejects_changed_timeline(tmp_path):
    # sidecar 生成后时间轴版本变化时不能自动覆盖，恢复文件必须原样保留供人工处理。
    session_dir = _write_session(tmp_path)
    state = app.load_desktop_review_state(session_dir)
    recovery_path = app.save_pending_step_edits_recovery(
        session_dir, {1: state.steps[1]}
    )
    steps_path = session_dir / "steps.jsonl"
    steps_path.write_text(
        steps_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="发生变化"):
        app.restore_pending_step_edits(session_dir)

    assert recovery_path.exists()


def test_derived_events_for_step_uses_state_differences(tmp_path):
    state = app.load_desktop_review_state(_write_session(tmp_path))

    events = app.derived_events_for_step(state.steps, 0, input_events=_fixture_events(state.steps))

    assert any("键盘 A 按下" in event for event in events)
    assert any("鼠标左键按下" in event for event in events)
    assert any("相对鼠标 dx=750 dy=750" in event for event in events)


def test_action_preview_switches_between_absolute_and_relative(tmp_path):
    state = app.load_desktop_review_state(_write_session(tmp_path))

    absolute = _preview_fixture(
        state.steps, 0, action_space="absolute_pointer"
    )
    relative = _preview_fixture(
        state.steps, 0, action_space="relative_mouse"
    )

    assert any("绝对鼠标 x=750 y=750" in event for event in absolute)
    assert any("相对鼠标 dx=750 dy=750" in event for event in relative)


def test_action_preview_absolute_uses_raw_cursor_values():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {
                    "x": 10,
                    "y": 20,
                    "reference_width": 1500,
                    "reference_height": 1500,
                },
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {
                    "x": -720,
                    "y": -634,
                    "reference_width": 1500,
                    "reference_height": 1500,
                },
            }
        },
    ]

    absolute = _preview_fixture(steps, 0, action_space="absolute_pointer")

    assert any("绝对鼠标 x=-720 y=-634" in event for event in absolute)


def test_action_preview_omits_unchanged_pointer_without_held_button():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 10, "y": 20},
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 10, "y": 20},
            }
        },
    ]

    assert _preview_fixture(steps, 0, action_space="absolute_pointer") == ("记录事件：0 个（无输入观察）",)


def test_action_preview_repeats_pointer_while_mouse_button_is_held():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": ["MOUSE_LEFT"],
                "cursor": {"x": 10, "y": 20},
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": ["MOUSE_LEFT"],
                "cursor": {"x": 10, "y": 20},
            }
        },
    ]

    events = _preview_fixture(steps, 0, action_space="absolute_pointer")
    assert any("鼠标左键保持" in event for event in events)
    assert any("绝对鼠标 x=10 y=20" in event for event in events)


def test_action_preview_reads_wheel_delta_from_target_snapshot():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 10, "y": 20},
                "wheel_delta": {"dx": 9, "dy": 9},
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 10, "y": 20},
                "wheel_delta": {"dx": -1, "dy": 2},
            }
        },
    ]

    assert any("滚轮 x=-1 y=2" in event for event in _preview_fixture(steps, 0, action_space="relative_mouse"))


def test_v3_action_preview_expands_unframed_fast_down_up_edges():
    def state(keys=()):
        return {
            "keys_down": list(keys),
            "mouse_buttons_down": [],
            "cursor": {"x": 10, "y": 20},
            "wheel_delta": {"dx": 0, "dy": 0},
        }

    steps = [
        {
            "timestamp_ms": 0,
            "input_state": state(),
            "input_observation": {"observation_timestamp_us": 0},
        },
        {
            "timestamp_ms": 20,
            "input_state": state(),
            "input_observation": {
                "observation_timestamp_us": 20_000,
                "frame_role": "event_primary",
                "event_index": 1,
            },
        },
    ]
    input_events = [
        {
            "event_index": 0,
            "timestamp_ms": 10,
            "timestamp_us": 10_000,
            "event_type": "key_press",
            "input_state": state(("KEY_A",)),
        },
        {
            "event_index": 1,
            "timestamp_ms": 10,
            "timestamp_us": 10_500,
            "event_type": "key_release",
            "input_state": state(),
        },
    ]

    preview = _preview_fixture(
        steps,
        0,
        action_space="relative_mouse",
        input_events=input_events,
    )
    assert preview[0] == "记录事件：2 个"
    assert any("键盘 A 按下（无独立画面）" in line for line in preview)
    assert any("键盘 A 松开" in line and "无独立画面" not in line for line in preview)
    assert app.input_down_step_indices(
        steps,
        input_events=input_events,
    ) == (0,)


def test_v3_late_observation_is_buffer_before_real_click_preview():
    def state(buttons=()):
        return {
            "keys_down": [],
            "mouse_buttons_down": list(buttons),
            "cursor": {"x": 100, "y": 200},
            "wheel_delta": {"dx": 0, "dy": 0},
        }

    steps = [
        {
            "timestamp_ms": 0,
            "input_state": state(),
            "input_observation": {"observation_timestamp_us": 0},
        },
        {
            "timestamp_ms": 1_000,
            "input_state": state(),
            "input_observation": {
                "observation_timestamp_us": 1_000_000,
                "frame_role": "late_interval_observation",
            },
        },
        {
            "timestamp_ms": 1_100,
            "input_state": state(("MOUSE_LEFT",)),
            "input_observation": {
                "observation_timestamp_us": 1_100_000,
                "frame_role": "event_primary",
                "event_index": 0,
            },
        },
    ]
    input_events = [
        {
            "event_index": 0,
            "timestamp_ms": 1_050,
            "timestamp_us": 1_050_000,
            "event_type": "mouse_press",
            "input_state": state(("MOUSE_LEFT",)),
        }
    ]
    assert _preview_fixture(
        steps, 0, action_space="absolute_pointer", input_events=input_events
    ) == ("记录事件：0 个（无输入观察）",)
    click_preview = _preview_fixture(
        steps, 1, action_space="absolute_pointer", input_events=input_events
    )
    assert click_preview[0] == "记录事件：1 个"
    assert any("鼠标左键按下" in line for line in click_preview)
    assert app.input_down_step_indices(
        steps, input_events=input_events
    ) == (1,)
    assert app.gallery_keyframe_indices(
        steps,
        {},
        interval_ms=10_000,
        input_events=input_events,
    ) == [0, 1, 2]


def test_gallery_cache_is_stale_uses_source_mtime(tmp_path):
    source = tmp_path / "frame.png"
    cache = tmp_path / "cache.png"
    source.write_bytes(b"source")

    assert app.gallery_cache_is_stale(source, cache) is True

    cache.write_bytes(b"cache")
    os.utime(cache, (1, 1))
    os.utime(source, (2, 2))
    assert app.gallery_cache_is_stale(source, cache) is True

    os.utime(cache, (3, 3))
    assert app.gallery_cache_is_stale(source, cache) is False


def test_gallery_keyframe_index_for_step_uses_nearest_keyframe():
    keyframes = [0, 10, 20, 40]

    assert app.gallery_keyframe_index_for_step([], 10) is None
    assert app.gallery_keyframe_index_for_step(keyframes, -5) == 0
    assert app.gallery_keyframe_index_for_step(keyframes, 0) == 0
    assert app.gallery_keyframe_index_for_step(keyframes, 14) == 1
    assert app.gallery_keyframe_index_for_step(keyframes, 16) == 2
    assert app.gallery_keyframe_index_for_step(keyframes, 99) == 3


def test_clear_image_reference_collections_releases_all_photo_caches():
    # MemoryError 收敛入口依赖此函数一次性清空所有可能继续持有 PhotoImage 的容器。
    preload_queue = [4, 5]
    player_cache = OrderedDict([(("frame.png", 100, 100), object())])
    gallery_photos = [object()]
    gallery_cache = OrderedDict([((1, 118, 74), object())])

    app.clear_image_reference_collections(
        player_preload_queue=preload_queue,
        player_photo_cache=player_cache,
        gallery_photos=gallery_photos,
        gallery_photo_cache=gallery_cache,
    )

    assert preload_queue == []
    assert player_cache == {}
    assert gallery_photos == []
    assert gallery_cache == {}


def test_gallery_keyframe_indices_keeps_periodic_semantic_and_input_edges():
    # 默认状态用于确认普通缓冲帧不会因为画廊名称叫“关键帧”而全部进入列表。
    steps = [
        {
            "step_index": index,
            "timestamp_ms": index * 100,
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 10, "y": 20},
                "wheel_delta": {"dx": 0, "dy": 0},
            },
        }
        for index in range(12)
    ]

    # step 2 -> 3 是按下边缘，step 3 -> 4 是释放边缘，因此 current observation 2/3 必须保留。
    steps[3]["input_state"]["keys_down"] = ["KEY_A"]

    # target step 6 保存 step 5 -> 6 区间的滚轮动作，因此关键 observation 是 step 5。
    steps[6]["input_state"]["wheel_delta"] = {"dx": 0, "dy": 1}

    session = {
        # 任务区间左闭右开，画廊保留开始帧 8 和最后一帧 9。
        "task_segments": [{"start_step": 8, "end_step": 10}],
        # 非空 text intention 是关键帧；显式 empty 不提升普通帧。
        "frame_intent_overrides": {
            "7": {"mode": "empty", "text": ""},
            "10": {"mode": "text", "text": "打开背包"},
        },
    }

    keyframes = app.gallery_keyframe_indices(steps, session, interval_ms=10_000, input_events=_fixture_events(steps))

    assert keyframes == [0, 2, 3, 5, 8, 9, 10, 11]
    assert 1 not in keyframes
    assert 4 not in keyframes
    assert 7 not in keyframes


def test_gallery_keyframe_indices_keeps_periodic_frames_from_actual_timestamps():
    steps = [
        {
            "step_index": index,
            "timestamp_ms": timestamp_ms,
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 0, "y": 0},
                "wheel_delta": {"dx": 0, "dy": 0},
            },
        }
        for index, timestamp_ms in enumerate((0, 400, 1_000, 1_500, 2_100))
    ]

    assert app.gallery_keyframe_indices(steps, {}, interval_ms=1_000) == [0, 2, 4]


def test_gallery_keyframe_indices_rejects_non_positive_interval():
    with pytest.raises(ValueError, match="interval_ms must be positive"):
        app.gallery_keyframe_indices([], {}, interval_ms=0)


def test_target_input_state_for_step_uses_next_state_for_inspector_visuals():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 0, "y": 0},
            }
        },
        {
            "input_state": {
                "keys_down": ["KEY_A"],
                "mouse_buttons_down": ["MOUSE_LEFT"],
                "cursor": {"x": 1, "y": 1},
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 2, "y": 2},
            }
        },
    ]

    assert app.target_input_state_for_step(steps, 0)["keys_down"] == ["KEY_A"]
    assert app.target_input_state_for_step(steps, 0)["mouse_buttons_down"] == [
        "MOUSE_LEFT"
    ]
    assert app.target_input_state_for_step(steps, 1)["keys_down"] == []
    assert app.target_input_state_for_step(steps, 2)["cursor"] == {"x": 2, "y": 2}


def test_set_target_cursor_for_step_updates_next_input_state():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {
                    "x": 10,
                    "y": 20,
                    "reference_width": 1500,
                    "reference_height": 1500,
                },
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {
                    "x": 30,
                    "y": 40,
                    "reference_width": 1500,
                    "reference_height": 1500,
                },
            }
        },
    ]

    target_index = app.set_target_cursor_for_step(steps, 0, cursor_x=1700, cursor_y=-20)

    assert target_index == 1
    assert steps[0]["input_state"]["cursor"]["x"] == 10
    assert steps[1]["input_state"]["cursor"]["x"] == 1500
    assert steps[1]["input_state"]["cursor"]["y"] == 0


def test_toggle_target_input_down_updates_next_state_only():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 0, "y": 0},
            }
        },
        {
            "input_state": {
                "keys_down": ["KEY_A"],
                "mouse_buttons_down": ["MOUSE_RIGHT"],
                "cursor": {"x": 1, "y": 1},
            }
        },
    ]

    target_index, enabled = app.toggle_target_input_down(
        steps, 0, field="keys_down", value="KEY_A"
    )
    assert target_index == 1
    assert enabled is False
    assert steps[0]["input_state"]["keys_down"] == []
    assert steps[1]["input_state"]["keys_down"] == []

    target_index, enabled = app.toggle_target_input_down(
        steps, 0, field="mouse_buttons_down", value="MOUSE_LEFT"
    )
    assert target_index == 1
    assert enabled is True
    assert steps[1]["input_state"]["mouse_buttons_down"] == [
        "MOUSE_LEFT",
        "MOUSE_RIGHT",
    ]


def test_target_edit_helpers_reject_last_step_without_transition():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {
                    "x": 10,
                    "y": 20,
                    "reference_width": 1500,
                    "reference_height": 1500,
                },
            }
        }
    ]

    with pytest.raises(IndexError, match="last step has no target input state"):
        app.set_target_cursor_for_step(steps, 0, cursor_x=100, cursor_y=200)

    with pytest.raises(IndexError, match="last step has no target input state"):
        app.toggle_target_input_down(steps, 0, field="keys_down", value="KEY_A")

    assert steps[0]["input_state"]["cursor"]["x"] == 10
    assert steps[0]["input_state"]["keys_down"] == []


def test_step_has_press_edge_target_marks_press_source_frame_only():
    steps = [
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 0, "y": 0},
            }
        },
        {
            "input_state": {
                "keys_down": ["KEY_A"],
                "mouse_buttons_down": [],
                "cursor": {"x": 1, "y": 1},
            }
        },
        {
            "input_state": {
                "keys_down": ["KEY_A"],
                "mouse_buttons_down": [],
                "cursor": {"x": 2, "y": 2},
            }
        },
        {
            "input_state": {
                "keys_down": [],
                "mouse_buttons_down": [],
                "cursor": {"x": 3, "y": 3},
            }
        },
    ]

    assert app.step_has_press_edge_target(steps, 0, input_events=_fixture_events(steps)) is True
    assert app.step_has_press_edge_target(steps, 1, input_events=_fixture_events(steps)) is False
    assert app.step_has_press_edge_target(steps, 2, input_events=_fixture_events(steps)) is False
    assert app.step_has_press_edge_target(steps, 3, input_events=_fixture_events(steps)) is False
    assert app.input_down_step_indices(steps, input_events=_fixture_events(steps)) == (0,)


def test_input_down_step_indices_includes_initial_held_state():
    steps = [
        {"input_state": {"keys_down": ["KEY_A"], "mouse_buttons_down": []}},
        {"input_state": {"keys_down": ["KEY_A"], "mouse_buttons_down": []}},
    ]

    assert app.input_down_step_indices(steps, input_events=_fixture_events(steps)) == (0,)


def test_build_launch_config_from_values_uses_production_values(tmp_path):
    config = app.build_launch_config_from_values(
        {
            "output_dir": str(tmp_path / "session"),
            "control_file": str(tmp_path / "session" / "recorder_control.json"),
            "system_prompt": "  你是地下城桌面操作助手。  ",
            "output_mode": "overwrite",
        }
    )

    assert config.output_dir == tmp_path / "session"
    assert not hasattr(config, "max_steps")
    assert not hasattr(config, "input_poll_ms")
    assert config.control_file == tmp_path / "session" / "recorder_control.json"
    assert config.system_prompt == "你是地下城桌面操作助手。"
    assert config.output_mode == "overwrite"


def test_build_launch_config_parses_editable_continuous_capture_fields(tmp_path):
    config = app.build_launch_config_from_values(
        {
            "output_dir": str(tmp_path / "session"),
            "system_prompt": "测试系统提示词",
            "annotation_hotkey": "F8",
            "output_mode": "continue",
            "continuous_capture_fps": "48.5",
            "capture_max_buffer_mib": "384",
        }
    )
    assert config.continuous_capture_fps == 48.5
    assert not hasattr(config, "event_main_frame_window_ms")
    assert not hasattr(config, "long_interval_threshold_ms")
    assert not hasattr(config, "late_observation_margin_ms")
    assert config.capture_max_buffer_mib == 384


def test_recording_output_mode_uses_last_explicit_selection():
    # 交替点击必须始终以最后一次选择作为唯一状态，并同步破坏性主命令文本。
    class Variable:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    controller = Mock()
    controller.output_mode = Variable("continue")
    controller.continue_mode_button = Mock()
    controller.overwrite_mode_button = Mock()
    controller.start_button = Mock()
    controller._render_output_mode = lambda: RecordingPageMixin._render_output_mode(
        controller
    )

    RecordingPageMixin._set_output_mode(controller, "overwrite")
    assert controller.output_mode.get() == "overwrite"
    controller.start_button.configure.assert_called_with(text="覆盖并开始录制")

    RecordingPageMixin._set_output_mode(controller, "continue")
    assert controller.output_mode.get() == "continue"
    controller.start_button.configure.assert_called_with(text="开始录制")


def test_recording_output_mode_rejects_unknown_internal_state():
    # 非法值不能静默退化为续录，否则 UI 外观和启动参数会产生两个事实源。
    controller = Mock()

    with pytest.raises(ValueError, match="output mode"):
        RecordingPageMixin._set_output_mode(controller, "append")


def test_gui_parser_does_not_expose_internal_recorder_controls():
    help_text = app.build_arg_parser().format_help()

    assert "--input-poll-ms" not in help_text
    assert "--max-steps" not in help_text


def test_gui_parser_prefills_editable_recording_capture_parameters():
    assert app.build_arg_parser().parse_args([]).recording_continuous_capture_fps == 120.0
    parsed = app.build_arg_parser().parse_args(
        [
            "--recording-continuous-capture-fps", "50",
            "--recording-capture-max-buffer-mib", "256",
        ]
    )
    assert parsed.recording_continuous_capture_fps == 50.0
    assert not hasattr(parsed, "recording_event_main_frame_window_ms")
    assert not hasattr(parsed, "recording_long_interval_threshold_ms")
    assert not hasattr(parsed, "recording_late_observation_margin_ms")
    assert parsed.recording_capture_max_buffer_mib == 256


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"output_dir": ""}, "output directory"),
        ({"system_prompt": None}, "system prompt must be a string"),
        ({"system_prompt": "   "}, "system prompt cannot be empty"),
        ({"output_mode": "append"}, "output mode must be continue or overwrite"),
        ({"continuous_capture_fps": 0}, "must be a positive number"),
        ({"capture_max_buffer_mib": 0}, "must be positive"),
    ),
)
def test_build_launch_config_rejects_invalid_values_before_starting_process(
    tmp_path, updates, message
):
    values = {
        "output_dir": str(tmp_path / "session"),
        "control_file": "",
        "system_prompt": "你是桌面操作助手。",
        "output_mode": "continue",
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        app.build_launch_config_from_values(values)


def test_build_record_session_argv_uses_only_production_recording_parameters(tmp_path):
    config = app.RecorderLaunchConfig(
        output_dir=tmp_path / "session",
        system_prompt="你是桌面操作助手。",
        control_file=tmp_path / "session" / "recorder_control.json",
        output_mode="overwrite",
    )

    argv = app.build_record_session_argv(
        config,
        {"left": 11, "top": 22, "width": 333, "height": 222},
        python_executable="python",
    )

    assert argv[:3] == ["python", "-m", app.RECORD_SESSION_MODULE]
    assert "--max-steps" not in argv
    assert _arg_value(argv, "--viewport-left") == "11"
    assert _arg_value(argv, "--viewport-top") == "22"
    assert _arg_value(argv, "--viewport-width") == "333"
    assert _arg_value(argv, "--viewport-height") == "222"
    assert _arg_value(argv, "--coordinate-reference-width") == "1500"
    assert _arg_value(argv, "--coordinate-reference-height") == "1500"
    assert _arg_value(argv, "--control-file") == str(
        tmp_path / "session" / "recorder_control.json"
    )
    assert _arg_value(argv, "--control-generation") == config.control_generation
    assert _arg_value(argv, "--input-poll-ms") == str(
        RECORDING_CONTROL_POLL_INTERVAL_MS
    )
    assert _arg_value(argv, "--png-compression-level") == "0"
    assert "--continuous-capture" not in argv
    assert "--no-continuous-capture" not in argv
    assert _arg_value(argv, "--continuous-capture-fps") == "120.0"
    assert "--event-main-frame-window-ms" not in argv
    assert "--long-interval-threshold-ms" not in argv
    assert "--late-observation-margin-ms" not in argv
    assert _arg_value(argv, "--capture-max-buffer-mib") == "512"
    assert _arg_value(argv, "--system-prompt") == "你是桌面操作助手。"
    assert "--task" not in argv
    assert "--interval-ms" not in argv
    assert "--overwrite" in argv
    assert "--source" not in argv
    assert "--input" not in argv
    assert "--thumbnail" not in argv

    # 同一构造器在 continue 模式下必须确定性省略破坏性 Flag。
    continue_argv = app.build_record_session_argv(
        app.RecorderLaunchConfig(
            output_dir=tmp_path / "session",
            system_prompt="你是桌面操作助手。",
            output_mode="continue",
        ),
        {"left": 11, "top": 22, "width": 333, "height": 222},
        python_executable="python",
    )
    assert "--overwrite" not in continue_argv


def test_build_record_session_argv_rejects_invalid_capture_region(tmp_path):
    config = app.RecorderLaunchConfig(
        output_dir=tmp_path / "session",
        system_prompt="测试系统提示词",
    )

    with pytest.raises(ValueError, match="width/height"):
        app.build_record_session_argv(
            config,
            {"left": 0, "top": 0, "width": 0, "height": 100},
            python_executable="python",
        )


def test_clamp_desktop_rectangle_preserves_size_on_negative_coordinate_desktop():
    # 左侧副屏会产生负坐标；夹紧时应整体平移，不能把 800x600 选区压窄。
    rectangle = app.clamp_desktop_rectangle(
        (-2100, -100, -1300, 500),
        (-1920, 0, 1920, 1080),
    )

    assert rectangle == (-1920, 0, -1120, 600)


def test_snap_desktop_rectangle_edges_aligns_corner_to_window():
    # 东南角接近目标窗口左上角时，横纵边应在同一次拖拽中分别吸附。
    rectangle, guide_x, guide_y = app.snap_desktop_rectangle_edges(
        (100, 100, 492, 394),
        "se",
        ((500, 400, 900, 800),),
        threshold=12,
    )

    assert rectangle == (100, 100, 500, 400)
    assert guide_x == (500,)
    assert guide_y == (400,)


def test_snap_desktop_rectangle_ignores_non_overlapping_window_edge():
    # 目标窗口与当前选区在垂直方向完全分离，不能仅因 X 坐标接近就发生吸附。
    rectangle, guide_x, guide_y = app.snap_desktop_rectangle_edges(
        (100, 100, 492, 300),
        "e",
        ((500, 800, 900, 1000),),
        threshold=12,
    )

    assert rectangle == (100, 100, 492, 300)
    assert guide_x == ()
    assert guide_y == ()


def test_snap_moved_desktop_rectangle_preserves_dimensions_and_stays_in_bounds():
    # 整体移动吸附时只允许平移，不能改变已确认的捕获尺寸。
    rectangle, guide_x, guide_y = app.snap_moved_desktop_rectangle(
        (608, 308, 1008, 608),
        ((100, 100, 600, 300),),
        (0, 0, 1920, 1080),
        threshold=12,
    )

    assert rectangle == (600, 300, 1000, 600)
    assert rectangle[2] - rectangle[0] == 400
    assert rectangle[3] - rectangle[1] == 300
    assert guide_x == (600,)
    assert guide_y == (300,)


@pytest.mark.parametrize(
    ("capture_region", "message"),
    (
        ({"left": 0.5, "top": 0, "width": 100, "height": 100}, "must be integers"),
        ({"left": False, "top": 0, "width": 100, "height": 100}, "must be integers"),
        ({"left": 0, "top": 0, "width": "100", "height": 100}, "must be integers"),
    ),
)
def test_build_record_session_argv_rejects_lossy_capture_region_coercion(
    tmp_path, capture_region, message
):
    config = app.RecorderLaunchConfig(
        output_dir=tmp_path / "session",
        system_prompt="测试系统提示词",
    )

    with pytest.raises(ValueError, match=message):
        app.build_record_session_argv(
            config,
            capture_region,
            python_executable="python",
        )


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"png_compression_level": False}, "png-compression-level must be an integer"),
        ({"system_prompt": None}, "system prompt cannot be empty"),
        ({"output_mode": "append"}, "output mode must be continue or overwrite"),
        ({"continuous_capture_fps": 0}, "frames_per_second must be positive"),
        ({"capture_max_buffer_mib": 0}, "must be a positive integer"),
    ),
)
def test_recorder_launch_config_rejects_lossy_type_coercion(tmp_path, updates, message):
    config_values = {"system_prompt": "测试系统提示词", **updates}
    config = app.RecorderLaunchConfig(
        output_dir=tmp_path / "session",
        **config_values,
    )

    with pytest.raises(ValueError, match=message):
        app.validate_recorder_launch_config(config)


def test_write_recorder_control_command_appends_atomic_ordered_files(tmp_path):
    control_file = tmp_path / "session" / "recorder_control.json"

    app.write_recorder_control_command(control_file, "pause")
    app.write_recorder_control_command(control_file, "resume")

    command_files = sorted(control_file.parent.glob(f"{control_file.name}.*.command"))
    assert [
        json.loads(path.read_text(encoding="utf-8"))["command"]
        for path in command_files
    ] == [
        "pause",
        "resume",
    ]
    assert not tuple(control_file.parent.glob("*.tmp"))


def test_control_generation_is_written_to_filename_and_payload(tmp_path):
    control_file = tmp_path / "session" / "recorder_control.json"

    app.write_recorder_control_command(
        control_file,
        "finish",
        control_generation="generation_123",
    )

    command_file = next(control_file.parent.glob(f"{control_file.name}.*.command"))
    assert ".generation_123." in command_file.name
    assert json.loads(command_file.read_text(encoding="utf-8")) == {
        "command": "finish",
        "generation": "generation_123",
    }


def test_task_control_command_preserves_structured_data(tmp_path):
    # 实时圆盘必须把中文意图和任务颜色与命令名放在同一个原子 JSON 对象中。
    control_file = tmp_path / "session" / "recorder_control.json"

    app.write_recorder_control_command(
        control_file,
        "task_switch",
        control_generation="generation_123",
        data={
            "user_instruction": "进图刷怪",
            "color": "#2F80ED",
            "notes": "",
        },
    )

    command_file = next(control_file.parent.glob(f"{control_file.name}.*.command"))
    assert json.loads(command_file.read_text(encoding="utf-8")) == {
        "command": "task_switch",
        "user_instruction": "进图刷怪",
        "color": "#2F80ED",
        "notes": "",
        "generation": "generation_123",
    }


def test_recording_failure_dialog_includes_subprocess_traceback(
    tmp_path,
    monkeypatch,
):
    # GUI 必须展示录制子进程的真实异常，不能只留下无法定位问题的退出码。
    process = object()
    controller = Mock()
    controller.recording_process = process
    errors: list[tuple[str, str]] = []

    monkeypatch.setattr(
        "guipilot.recorder.recording_page.messagebox.showerror",
        lambda title, message: errors.append((title, message)),
    )

    RecordingPageMixin.recording_finished(
        controller,
        tmp_path,
        1,
        process=process,
        process_output="Traceback (most recent call last):\nRuntimeError: output locked",
    )

    assert errors
    assert errors[0][0] == "录制失败"
    assert "录制进程返回码：1" in errors[0][1]
    assert "RuntimeError: output locked" in errors[0][1]
    controller.root.deiconify.assert_called_once_with()
    controller.start_button.configure.assert_called_once_with(state="normal")


def test_patch_recording_steps_rewrites_only_requested_step(tmp_path):
    session_dir = _write_session(tmp_path)
    state = app.load_desktop_review_state(session_dir)
    replacement = dict(state.steps[1])
    replacement["input_state"] = dict(replacement["input_state"])
    replacement["input_state"]["cursor"] = dict(replacement["input_state"]["cursor"])
    replacement["input_state"]["cursor"]["x"] = 321

    original_lines = (
        (session_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    )
    app.patch_recording_steps(session_dir, {1: replacement})
    updated_lines = (
        (session_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    )

    assert updated_lines[0] == original_lines[0]
    assert updated_lines[2] == original_lines[2]
    assert json.loads(updated_lines[1])["input_state"]["cursor"]["x"] == 321


def test_patch_recording_steps_rejects_invalid_replacement_without_touching_timeline(
    tmp_path,
):
    # 标注补丁必须经过与录制写入相同的 step schema 校验，非法嵌套状态不能进入正式 JSONL。
    session_dir = _write_session(tmp_path)
    replacement = dict(app.load_desktop_review_state(session_dir).steps[1])
    replacement["input_state"] = dict(replacement["input_state"])
    replacement["input_state"]["keys_down"] = "KEY_A"
    steps_path = session_dir / "steps.jsonl"
    original_text = steps_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="keys_down must be an array"):
        app.patch_recording_steps(session_dir, {1: replacement})

    assert steps_path.read_text(encoding="utf-8") == original_text
    assert not (session_dir / ".steps.jsonl.patch.tmp").exists()


def test_patch_recording_steps_rejects_active_recording_directory(tmp_path):
    session_dir = _write_session(tmp_path)
    replacement = app.load_desktop_review_state(session_dir).steps[0]

    # 测试持有与生产录制相同的系统锁；单纯残留 recording.lock 文件不再代表活动进程。
    with app.recording_output_lock(session_dir, kind="test-active-recording"):
        with pytest.raises(RuntimeError, match="停止录制后再修改"):
            app.patch_recording_steps(session_dir, {0: replacement})


def test_patch_recording_steps_rejects_stale_editor_snapshot(tmp_path):
    # 两个审核窗口从同一 JSONL 版本载入后，旧窗口不能覆盖先提交窗口对同一帧的修改。
    session_dir = _write_session(tmp_path)
    first_editor = app.load_desktop_review_state(session_dir)
    stale_editor = app.load_desktop_review_state(session_dir)

    first_replacement = dict(first_editor.steps[1])
    first_replacement["input_state"] = dict(first_replacement["input_state"])
    first_replacement["input_state"]["cursor"] = dict(
        first_replacement["input_state"]["cursor"]
    )
    first_replacement["input_state"]["cursor"]["x"] = 321

    committed_version = app.patch_recording_steps(
        session_dir,
        {1: first_replacement},
        expected_file_version=first_editor.steps_file_version,
    )

    assert committed_version is not None
    assert committed_version != first_editor.steps_file_version

    stale_replacement = dict(stale_editor.steps[1])
    stale_replacement["input_state"] = dict(stale_replacement["input_state"])
    stale_replacement["input_state"]["cursor"] = dict(
        stale_replacement["input_state"]["cursor"]
    )
    stale_replacement["input_state"]["cursor"]["x"] = 999

    with pytest.raises(RuntimeError, match="已被其它窗口修改"):
        app.patch_recording_steps(
            session_dir,
            {1: stale_replacement},
            expected_file_version=stale_editor.steps_file_version,
        )

    assert (
        app.load_desktop_review_state(session_dir).steps[1]["input_state"]["cursor"][
            "x"
        ]
        == 321
    )


def test_load_desktop_review_state_rejects_active_recording_directory(tmp_path):
    # 审核快照不能在录制器追加 JSONL 时建立，否则内存 steps 和文件版本可能来自不同时间点。
    session_dir = _write_session(tmp_path)

    with app.recording_output_lock(session_dir, kind="test-active-recording"):
        with pytest.raises(RuntimeError, match="停止占用任务再载入"):
            app.load_desktop_review_state(session_dir)


def test_write_recording_session_metadata_rejects_active_recording_directory(tmp_path):
    # session.json 与 steps.jsonl 使用同一目录锁，避免标注器覆盖录制器刚写入的任务和暂停状态。
    session_dir = _write_session(tmp_path)
    session = load_recording_session(session_dir)
    original_text = (session_dir / "session.json").read_text(encoding="utf-8")

    with app.recording_output_lock(session_dir, kind="test-active-recording"):
        with pytest.raises(RuntimeError, match="停止录制后再修改"):
            app.write_recording_session_metadata(session_dir, session)

    # 获取锁失败时不得创建临时文件或改写正式元数据。
    assert (session_dir / "session.json").read_text(encoding="utf-8") == original_text
    assert not (session_dir / "session.json.tmp").exists()


def test_write_recording_session_metadata_rejects_stale_editor_snapshot(tmp_path):
    # 两个标注窗口从同一版本载入后，后提交的旧快照不能覆盖先提交窗口的任务元数据。
    session_dir = _write_session(tmp_path)
    first_editor = load_recording_session(session_dir)
    stale_editor = load_recording_session(session_dir)

    first_editor["session"]["title"] = "第一个窗口已提交"
    app.write_recording_session_metadata(session_dir, first_editor)

    stale_editor["session"]["title"] = "旧窗口不应覆盖"
    with pytest.raises(RuntimeError, match="已被其它窗口修改"):
        app.write_recording_session_metadata(session_dir, stale_editor)

    assert load_recording_session(session_dir)["session"]["title"] == "第一个窗口已提交"


def test_next_session_metadata_updated_at_advances_when_clock_stalls_or_moves_backwards():
    previous = datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc)

    same_clock = app.next_session_metadata_updated_at(
        previous.isoformat(), now=previous
    )
    backward_clock = app.next_session_metadata_updated_at(
        previous.isoformat(),
        now=previous - timedelta(seconds=10),
    )

    assert datetime.fromisoformat(same_clock) == previous + timedelta(microseconds=1)
    assert datetime.fromisoformat(backward_clock) == previous + timedelta(
        microseconds=1
    )


def test_normalize_task_ranges_never_guesses_a_missing_task(tmp_path):
    session_dir = _write_session(tmp_path)
    session = load_recording_session(session_dir)
    session["task_segments"] = [
        {
            "task_id": "task_old",
            "start_step": 1,
            "end_step": 2,
            "user_instruction": "中间任务",
            "status": "achieved",
            "color": "#2F80ED",
            "notes": "",
        }
    ]

    with pytest.raises(ValueError, match="任务段"):
        app.normalize_task_ranges(session, 3)


@pytest.mark.parametrize("ranges", [[], [(1, 3)], [(0, 2)], [(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 4)]])
def test_task_editor_rejects_missing_or_duplicate_ownership(tmp_path, ranges):
    session_dir = _write_session(tmp_path)
    before = (session_dir / "session.json").read_bytes()
    with pytest.raises(ValueError, match="任务段"):
        app.write_task_ranges(session_dir, [dict(start_step=a, end_step=b) for a, b in ranges])
    assert (session_dir / "session.json").read_bytes() == before


def test_normalize_task_ranges_preserves_active_task_for_crash_resume(tmp_path):
    # 标注视图可把 active 的开放末尾临时展开到 step_count，但不能把状态伪装成 achieved。
    session = load_recording_session(_write_session(tmp_path))
    session["task_segments"] = [
        {
            "task_id": "task_000001",
            "start_step": 0,
            "end_step": None,
            "user_instruction": "继续战斗",
            "status": "active",
            "color": "#2F80ED",
            "notes": "",
        }
    ]

    ranges = app.normalize_task_ranges(session, 3)

    assert ranges[0]["end_step"] == 3
    assert ranges[0]["status"] == "active"


def test_choose_task_color_avoids_adjacent_colors_when_possible():
    color = app.choose_task_color(avoid={"#2F80ED", "#27AE60"}, preferred_index=0)

    assert color not in {"#2F80ED", "#27AE60"}


def test_write_task_ranges_returns_renumbered_segments(tmp_path):
    session_dir = _write_session(tmp_path)

    ranges = app.write_task_ranges(
        session_dir,
        [
            {
                "task_id": "",
                "start_step": 0,
                "end_step": 1,
                "status": "achieved",
                "color": "#2F80ED",
            },
            {
                "task_id": "",
                "start_step": 1,
                "end_step": 3,
                "status": "achieved",
                "color": "#27AE60",
            },
        ],
    )

    session = load_recording_session(session_dir)
    assert [item["task_id"] for item in ranges] == ["task_000001", "task_000002"]
    assert session["task_segments"] == ranges


def test_write_task_ranges_repairs_adjacent_duplicate_colors(tmp_path):
    session_dir = _write_session(tmp_path)

    ranges = app.write_task_ranges(
        session_dir,
        [
            {
                "task_id": "",
                "start_step": 0,
                "end_step": 1,
                "status": "achieved",
                "color": "#2F80ED",
            },
            {
                "task_id": "",
                "start_step": 1,
                "end_step": 2,
                "status": "achieved",
                "color": "#2F80ED",
            },
            {
                "task_id": "",
                "start_step": 2,
                "end_step": 3,
                "status": "achieved",
                "color": "#2F80ED",
            },
        ],
    )

    assert ranges[0]["color"] == "#2F80ED"
    assert ranges[1]["color"] != ranges[0]["color"]
    assert ranges[2]["color"] != ranges[1]["color"]


def test_frame_intent_override_roundtrip(tmp_path):
    session_dir = _write_session(tmp_path)

    app.set_frame_intent_override(session_dir, 1, {"mode": "text", "text": "拾取金币"})
    session = load_recording_session(session_dir)
    assert session["frame_intent_overrides"]["1"] == {
        "mode": "text",
        "text": "拾取金币",
    }

    app.clear_frame_intent_override(session_dir, 1)
    session = load_recording_session(session_dir)
    assert "1" not in session["frame_intent_overrides"]


def test_intent_text_presets_roundtrip_and_deduplicate(tmp_path):
    session_dir = _write_session(tmp_path)

    assert (
        app.intent_text_presets_from_session(load_recording_session(session_dir)) == []
    )

    app.upsert_intent_text_preset(session_dir, "拾取金币")
    app.upsert_intent_text_preset(session_dir, "整理技能栏")
    app.upsert_intent_text_preset(session_dir, "拾取金币")

    session = load_recording_session(session_dir)
    assert app.intent_text_presets_from_session(session) == ["拾取金币", "整理技能栏"]

    app.remove_intent_text_preset(session_dir, "拾取金币")

    session = load_recording_session(session_dir)
    assert app.intent_text_presets_from_session(session) == ["整理技能栏"]


def test_training_action_space_roundtrip(tmp_path):
    session_dir = _write_session(tmp_path)

    assert (
        app.training_action_space_from_session(load_recording_session(session_dir))
        == "absolute_pointer"
    )

    app.write_training_action_space(session_dir, "relative_mouse")

    session = load_recording_session(session_dir)
    assert session["training"]["action_space"] == "relative_mouse"
    assert app.training_action_space_from_session(session) == "relative_mouse"


def test_training_status_from_output_lines_tracks_artifact_export():
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_fixed_step_artifact=started,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint"
            ]
        )
        == "正在保存完整训练检查点"
    )
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint,path:x,verified:True"
            ]
        )
        == "完整训练检查点已保存并通过校验"
    )
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint,path:x,verified:False"
            ]
        )
        == "完整训练检查点已保存，但校验未通过"
    )
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_artifact_export=started,epoch:1,type:full_production_model"
            ]
        )
        == "正在导出生产训练产物"
    )
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_artifact_export=finished,epoch:1,type:full_production_model,path:x,verified:True"
            ]
        )
        == "生产训练产物已导出并通过校验"
    )
    assert (
        app.training_status_from_output_lines(
            [
                "qwen_production_artifact_export=finished,epoch:1,type:full_production_model,path:x,verified:False"
            ]
        )
        == "生产训练产物已导出，但校验未通过"
    )
    assert (
        app.training_status_from_output_lines(["qwen_production_session_train=ok"])
        == "生产会话训练已完成"
    )
    assert (
        app.training_status_from_output_lines(
            ["qwen_production_already_complete=True,completed_epochs:1,target_epochs:1"]
        )
        == "目标训练轮数已经完成"
    )


def test_training_memory_rows_distinguish_torch_and_process_metrics():
    gib = 1024**3
    rows = app.training_memory_rows_from_metrics(
        {
            "cuda_allocated_bytes": 8 * gib,
            "cuda_peak_allocated_bytes": 24 * gib,
            "cuda_reserved_bytes": 18 * gib,
            "cuda_peak_reserved_bytes": 25 * gib,
            "cuda_global_used_bytes": 27 * gib,
            "cuda_global_peak_used_bytes": 29 * gib,
            "cuda_global_free_bytes": 5 * gib,
            "cuda_process_peak_used_bytes": 19 * gib,
        }
    )

    assert rows == [("PyTorch 步末占用", 8.0, "#2378D4"),
                    ("PyTorch 训练累计峰值", 24.0, "#8055B2"),
                    ("该步训练段进程采样峰值", 19.0, "#7F1D1D")]


def test_training_memory_rows_can_show_torch_without_profile():
    gib = 1024**3
    rows = app.training_memory_rows_from_metrics(
        {
            "cuda_peak_allocated_bytes": 24 * gib,
            "cuda_global_peak_used_bytes": 29 * gib,
        }
    )

    assert rows == [("PyTorch 训练累计峰值", 24.0, "#8055B2")]


def test_default_training_output_dir_prefers_d_drive_when_available():
    output_dir = app.default_training_output_dir()

    if Path("D:/").exists():
        assert (
            output_dir
            == Path("D:/") / "openpilot-like-gui-train" / "production-session"
        )
    else:
        assert output_dir == Path("outputs") / "train" / "production-session"


def test_read_text_tail_lines_limits_large_metrics_file(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        "\n".join(f"line-{index}" for index in range(20)) + "\n", encoding="utf-8"
    )

    assert app._read_text_tail_lines(path, max_lines=3) == (
        "line-17",
        "line-18",
        "line-19",
    )


def test_training_step_time_lines_include_profile_top_stages():
    lines = app.training_step_time_lines_from_metrics(
        {
            "step_seconds": 12.345,
            "train_step_seconds": 10.0,
            "profile": {
                "stage_seconds": {
                    "train_step.backward": 5.5,
                    "batch_for_step": 0.2,
                    "resident_optimizer": 3.0,
                    "train_step.layers.train.grad.compute": 2.0,
                }
            },
        },
        max_profile_stages=2,
    )

    assert lines[0] == "本步流程(不含保存/指标写入)：12.35s 训练段=10.00s"
    assert lines[1] == "阶段包含耗时(含嵌套，不可相加)：train_step.backward=5.50s, resident_optimizer=3.00s"
    assert lines[2] == "层阶段包含耗时：layers.train.grad.compute=2.00s"


def test_training_step_time_lines_warn_when_profile_stage_data_missing():
    lines = app.training_step_time_lines_from_metrics({"step_seconds": 23.0})

    assert lines == (
        "本步流程(不含保存/指标写入)：23.00s 训练段=-",
        "阶段计时未开启：启用调试计时可查看瓶颈",
    )


def test_training_step_time_lines_do_not_warn_after_profile_sample_exists():
    lines = app.training_step_time_lines_from_metrics(
        {"step_seconds": 23.0},
        profile_sample_available=True,
    )

    assert lines == ("本步流程(不含保存/指标写入)：23.00s 训练段=-",)


def test_training_profile_summary_lines_rank_sampled_stage_records():
    records = [
        {
            "step": 1,
            "loss": 5.0,
            "time_unix": 100.0,
            "metrics": {
                "step_seconds": 10.0,
                "profile": {
                    "stage_seconds": {
                        "train_step.backward": 6.0,
                        "continuous_cache_prepare": 2.0,
                    }
                },
            },
        },
        {
            "step": 2,
            "loss": 4.0,
            "time_unix": 112.0,
            "metrics": {"step_seconds": 9.0},
        },
    ]

    lines = app.training_profile_summary_lines_from_records(
        records, max_profile_stages=1
    )

    assert lines == (
        "计时摘要(阶段含嵌套，不可相加)：记录=2 已分析=1",
        "阶段组包含耗时：train_step.backward total=6.00s mean=6.00s max=6.00s",
        "阶段包含耗时：train_step.backward total=6.00s mean=6.00s max=6.00s",
    )


def test_training_profile_config_line_defaults_and_formats_steps():
    assert app.training_profile_config_line(debug_profile=True, profile_steps="2") == (
        "调试计时配置：启用=True 步数=2"
    )
    assert app.training_profile_config_line(debug_profile=False, profile_steps="") == (
        "调试计时配置：启用=False 步数=3"
    )


def test_build_production_training_command_uses_production_qwen_path(tmp_path):
    argv, metrics_path = app.build_production_training_command(
        session_dirs=(tmp_path / "session1", tmp_path / "session2"),
        model_path="Qwen3.6-35B-A3B",
        output_dir=tmp_path / "train",
        target_epochs="10",
        max_context_tokens="32768",
        max_resident_layers="8",
        pinned_frozen_parameter_gb="60",
        micro_batch_size="2",
        full_save_interval_windows="10",
        learning_rate="0.00001",
    )

    assert metrics_path == tmp_path / "train" / "qwen-production-session-metrics.jsonl"
    assert argv[:3] == [app.sys.executable, "-m", app.TRAINING_MODULE]
    assert "--continuous-cache-block-size-tokens" not in argv
    assert "--max-resident-layers" in argv
    assert argv[argv.index("--max-resident-layers") + 1] == "8"
    assert "--pinned-frozen-parameter-gb" in argv
    assert argv[argv.index("--pinned-frozen-parameter-gb") + 1] == "60"
    assert "--micro-batch-size" in argv
    assert argv[argv.index("--micro-batch-size") + 1] == "2"
    assert "--supervision-policy" not in argv
    assert "--history-turn-sample-ratio" not in argv
    assert "--full-save-interval-steps" not in argv
    assert argv[argv.index("--full-save-interval-windows") + 1] == "10"
    assert "--device" in argv
    assert argv[argv.index("--device") + 1] == "cuda"
    assert "--pinned-memory-budget-gb" not in argv
    assert "--resident-vram-limit-gb" not in argv
    assert "--train-layer-window-size" not in argv
    assert "--gradient-bucket-layers" not in argv
    assert "--max-steps" in argv
    assert argv[argv.index("--max-steps") + 1] == "0"
    assert argv.count("--session-dir") == 2


def test_gui_training_startup_args_include_production_initial_values(tmp_path):
    session_dirs = f"{tmp_path / 'session1'};{tmp_path / 'session2'}"
    args = app.build_arg_parser().parse_args(
        [
            "--training-session-dirs",
            session_dirs,
            "--training-max-resident-layers",
            "8",
            "--training-pinned-frozen-parameter-gb",
            "60",
            "--training-full-save-interval-windows",
            "10",
            "--training-micro-batch-size",
            "2",
            "--training-debug-profile",
            "--training-profile-steps",
            "2",
        ]
    )

    assert args.training_session_dirs == session_dirs
    assert args.training_max_resident_layers == 8
    assert args.training_pinned_frozen_parameter_gb == 60
    assert args.training_full_save_interval_windows == 10
    assert args.training_micro_batch_size == 2
    assert not hasattr(args, "training_supervision_policy")
    assert args.training_debug_profile is True
    assert args.training_profile_steps == 2


def test_gui_recorder_screenshot_visibility_flag_is_opt_in():
    # 生产默认继续排除录制浮层；显式参数只为界面排查开启截图可见性。
    parser = app.build_arg_parser()

    assert parser.parse_args([]).show_in_screenshots is False
    assert parser.parse_args(["--show-in-screenshots"]).show_in_screenshots is True


def test_terminate_process_tree_uses_taskkill_on_windows(monkeypatch):
    calls = []

    class FakeProcess:
        pid = 1234

        def __init__(self):
            self.wait_timeouts = []

        def poll(self):
            return None

        def wait(self, *, timeout):
            self.wait_timeouts.append(timeout)
            return 1

        def kill(self):
            raise AssertionError("kill should not be needed after taskkill")

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))

    monkeypatch.setattr(app.sys, "platform", "win32")
    monkeypatch.setattr(app.subprocess, "run", fake_run)

    process = FakeProcess()
    app.terminate_process_tree(process)

    assert calls
    assert calls[0][0] == ["taskkill", "/PID", "1234", "/T", "/F"]
    assert process.wait_timeouts == [app.PROCESS_TERMINATION_TIMEOUT_SECONDS]


def test_terminate_process_tree_escalates_when_graceful_termination_times_out(
    monkeypatch,
):
    class FakeProcess:
        pid = 1234

        def __init__(self):
            self.wait_calls = 0
            self.kill_calls = 0
            self.terminate_calls = 0

        def poll(self):
            return None

        def terminate(self):
            self.terminate_calls += 1

        def wait(self, *, timeout):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise app.subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
            return -9

        def kill(self):
            self.kill_calls += 1

    monkeypatch.setattr(app.sys, "platform", "linux")
    process = FakeProcess()

    app.terminate_process_tree(process)

    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_calls == 2


def test_terminate_process_tree_skips_finished_process(monkeypatch):
    calls = []

    class FakeProcess:
        pid = 1234

        def poll(self):
            return 0

    monkeypatch.setattr(app.sys, "platform", "win32")
    monkeypatch.setattr(
        app.subprocess, "run", lambda *args, **kwargs: calls.append(args)
    )

    app.terminate_process_tree(FakeProcess())

    assert calls == []


def test_training_validity_segment_latest_wins_and_frame_override_preempts(tmp_path):
    session_dir = _write_session(tmp_path)

    app.upsert_training_segment(
        session_dir, {"start_step": 0, "end_step": 3, "mode": "exclude"}
    )
    app.upsert_training_segment(
        session_dir, {"start_step": 1, "end_step": 3, "mode": "include"}
    )
    app.set_frame_training_override(
        session_dir, 2, {"mode": "exclude", "reason": "manual"}
    )

    session = load_recording_session(session_dir)
    assert app.resolved_training_validity(session, 0)["mode"] == "exclude"
    assert app.resolved_training_validity(session, 1)["mode"] == "include"
    step_2 = app.resolved_training_validity(session, 2)
    assert step_2["mode"] == "exclude"
    assert step_2["source"] == "frame_override"
    assert app.training_exclusion_ranges(session, 3) == [(0, 1), (2, 3)]


def test_training_sequence_summary_cache_key_changes_when_timeline_changes(tmp_path):
    session_dir = _write_session(tmp_path)
    first_key = app.training_sequence_summary_cache_key(
        (session_dir,),
    )

    # 追加空白不改变 JSONL 语义，但文件版本必须使缓存失效。
    steps_path = session_dir / "steps.jsonl"
    steps_path.write_text(
        steps_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    second_key = app.training_sequence_summary_cache_key(
        (session_dir,),
    )

    assert second_key != first_key


def test_remove_training_ranges_splits_segments_and_clears_frame_overrides(tmp_path):
    session_dir = _write_session(tmp_path)

    app.upsert_training_segment(
        session_dir, {"start_step": 0, "end_step": 3, "mode": "exclude"}
    )
    app.set_frame_training_override(session_dir, 1, {"mode": "include"})

    app.remove_training_ranges(session_dir, [(1, 2)])

    session = load_recording_session(session_dir)
    assert [
        (item["start_step"], item["end_step"], item["mode"])
        for item in session["training_segments"]
    ] == [
        (0, 1, "exclude"),
        (2, 3, "exclude"),
    ]
    assert "1" not in session["frame_training_overrides"]


def test_frame_training_override_roundtrip(tmp_path):
    session_dir = _write_session(tmp_path)

    app.set_frame_training_override(
        session_dir, 1, {"mode": "exclude", "reason": "wrong_click"}
    )
    session = load_recording_session(session_dir)
    assert session["frame_training_overrides"]["1"]["mode"] == "exclude"

    app.clear_frame_training_override(session_dir, 1)
    session = load_recording_session(session_dir)
    assert "1" not in session["frame_training_overrides"]


def test_gui_recorder_app_help(capsys):
    try:
        app.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    output = capsys.readouterr().out
    assert "--session-dir" in output
    assert "--output-dir" in output
    assert "--action-window-ms" not in output
    assert "--source" not in output


def _arg_value(argv: list[str], option: str) -> str:
    # CLI 参数采用 "--name value" 形式；测试只读取紧随选项后的值。
    return argv[argv.index(option) + 1]


def _write_session(tmp_path):
    session_dir = tmp_path / "session"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    with RecordingSessionWriter(
        session_dir,
        system_prompt="测试系统提示词",
        capture_width=16,
        capture_height=8,
        capture_region={"left": 10, "top": 20, "width": 16, "height": 8},
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20),
            timestamp_ms=0,
        )
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.13,
                cursor_x=18,
                cursor_y=24,
                keys_down=("KEY_A",),
                mouse_buttons_down=("MOUSE_LEFT",),
            ),
            timestamp_ms=130,
        )
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(timestamp_s=0.26, cursor_x=20, cursor_y=25),
            timestamp_ms=260,
        )
    return session_dir
