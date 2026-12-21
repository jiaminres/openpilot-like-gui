import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guipilot.capture import (
  RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES,
  RECORDING_CURSOR_COORDINATE,
  GuiInputSnapshot,
  RecordingSessionWriter as CurrentRecordingSessionWriter,
  input_state_from_snapshot,
  iter_recording_steps,
  iter_recording_input_events,
  load_recording_session,
  normalize_recording_input_state,
  normalize_wheel_delta,
)
import guipilot.capture.session_recording as session_recording_module


def test_continuous_v3_records_raw_edges_independently_from_observation_frames(tmp_path):
  output_dir = tmp_path / "continuous"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with CurrentRecordingSessionWriter(
    output_dir,
    system_prompt="测试系统提示词",
    overwrite=True,
    continuous_capture={
      "frames_per_second": 60.0,
      "main_frame_window_ms": 30,
      "long_interval_threshold_ms": 1000,
      "late_observation_margin_ms": 30,
      "callback_lateness_ms": 100,
      "ring_seconds": 2.0,
      "calibration_status": "requires_hardware_validation",
    },
    capture_width=16,
    capture_height=8,
  ) as writer:
    writer.write_input_event(
      timestamp_ms=10,
      timestamp_us=10_000,
      event_type="key_press",
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.010,
        cursor_x=0,
        cursor_y=0,
        keys_down=("KEY_A",),
      ),
    )
    writer.write_input_event(
      timestamp_ms=10,
      timestamp_us=10_500,
      event_type="key_release",
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.0105,
        cursor_x=0,
        cursor_y=0,
      ),
    )
    writer.write_step(
      frame,
      timestamp_ms=20,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.020,
        cursor_x=3,
        cursor_y=4,
      ),
      input_observation={
        "strategy": "event_primary",
        "frame_role": "event_primary",
        "frame_id": 7,
        "event_index": 1,
        "event_timestamp_ms": 10,
        "capture_started_ms": 18,
        "capture_ended_ms": 20,
        "input_sample_timestamp_ms": 20,
        "alignment_delay_ms": 10,
        "changed": True,
      },
    )

  session = load_recording_session(output_dir)
  assert "version" not in session
  assert session["events_path"] == "events.jsonl"
  assert session["session"]["recorder"]["capture_mode"] == (
    "continuous_frames_with_input_events"
  )
  assert session["session"]["recorder"]["continuous_capture"][
    "max_buffer_bytes"
  ] == 512 * 1024 * 1024
  events = tuple(iter_recording_input_events(output_dir))
  assert [event["event_index"] for event in events] == [0, 1]
  assert [event["timestamp_ms"] for event in events] == [10, 10]
  assert [event["timestamp_us"] for event in events] == [10_000, 10_500]
  assert events[0]["input_state"]["keys_down"] == ["KEY_A"]
  assert events[1]["input_state"]["keys_down"] == []
  steps = tuple(iter_recording_steps(output_dir))
  assert len(steps) == 1
  assert steps[0]["input_observation"]["frame_id"] == 7
  assert "dt_ms" not in steps[0]
  assert steps[0]["dt_from_previous_observation_ms"] == 0


def test_empty_session_exposes_an_empty_independent_event_stream(tmp_path):
  with CurrentRecordingSessionWriter(
    tmp_path / "legacy",
    system_prompt="测试系统提示词",
    overwrite=True,
  ):
    pass
  assert tuple(iter_recording_input_events(tmp_path / "legacy")) == ()


def test_message_time_source_is_per_new_event_and_old_rows_are_not_relabelled(tmp_path):
  folder = tmp_path / "clock-change"
  args = dict(system_prompt="clock test", capture_width=16, capture_height=8)
  with CurrentRecordingSessionWriter(folder, **args) as writer:
    writer.write_input_event(timestamp_ms=10, event_type="key_press",
                             input_snapshot=GuiInputSnapshot(.01, 0, 0, keys_down=("KEY_A",)))
  before = (folder / "events.jsonl").read_bytes()
  with CurrentRecordingSessionWriter(folder, **args) as writer:
    writer.write_input_event(timestamp_ms=20, event_type="key_release",
                             input_snapshot=GuiInputSnapshot(.02, 0, 0, timestamp_source="windows_msg_time"))
  old, new = iter_recording_input_events(folder)
  assert (folder / "events.jsonl").read_bytes().startswith(before)
  assert "timestamp_source" not in old
  assert new["timestamp_source"] == "windows_msg_time"
  assert set(new) == {*old, "timestamp_source"}


def test_writer_refuses_to_mutate_unmigrated_versioned_session(tmp_path):
  session_dir = tmp_path / "legacy-immutable"
  with CurrentRecordingSessionWriter(
    session_dir,
    system_prompt="测试系统提示词",
    overwrite=True,
  ):
    pass
  session_path = session_dir / "session.json"
  payload = json.loads(session_path.read_text(encoding="utf-8"))
  payload["version"] = 1
  session_path.write_text(json.dumps(payload), encoding="utf-8")
  original_session = session_path.read_bytes()
  with pytest.raises(ValueError, match="unsupported fields"):
    CurrentRecordingSessionWriter(
      session_dir,
      system_prompt="测试系统提示词",
        continuous_capture={
        "frames_per_second": 60.0,
        "main_frame_window_ms": 30,
        "long_interval_threshold_ms": 1000,
        "late_observation_margin_ms": 30,
        "callback_lateness_ms": 100,
        "ring_seconds": 2.0,
      },
    )
  assert (session_dir / "session.json").read_bytes() == original_session
  assert (session_dir / "events.jsonl").read_bytes() == b""


def test_continuous_event_log_recovers_partial_tail_before_append(tmp_path):
  session_dir = tmp_path / "event-tail"
  continuous_config = {
    "frames_per_second": 60.0,
    "main_frame_window_ms": 30,
    "long_interval_threshold_ms": 1000,
    "late_observation_margin_ms": 30,
    "callback_lateness_ms": 100,
    "ring_seconds": 2.0,
  }
  with CurrentRecordingSessionWriter(
    session_dir,
    system_prompt="测试系统提示词",
    overwrite=True,
    continuous_capture=continuous_config,
    capture_width=16,
    capture_height=8,
  ) as writer:
    writer.write_input_event(
      timestamp_ms=10,
      timestamp_us=10_000,
      event_type="key_press",
      input_snapshot=GuiInputSnapshot(0.01, 0, 0, keys_down=("KEY_A",)),
    )
  events_path = session_dir / "events.jsonl"
  with events_path.open("ab") as handle:
    handle.write(b'{"event_index":')

  with CurrentRecordingSessionWriter(
    session_dir,
    system_prompt="测试系统提示词",
    continuous_capture=continuous_config,
    capture_width=16,
    capture_height=8,
  ) as writer:
    assert writer.event_count == 1
    writer.write_input_event(
      timestamp_ms=11,
      timestamp_us=11_000,
      event_type="key_release",
      input_snapshot=GuiInputSnapshot(0.011, 0, 0),
    )
  events = tuple(iter_recording_input_events(session_dir))
  assert [event["event_index"] for event in events] == [0, 1]


# 每个当前协议测试会话都必须显式包含系统提示词；partial 只减少夹具中的重复参数。
RecordingSessionWriter = partial(
  CurrentRecordingSessionWriter,
  system_prompt="测试系统提示词",
)


def test_recording_session_writer_requires_system_prompt(tmp_path):
  with pytest.raises(TypeError, match="system_prompt"):
    CurrentRecordingSessionWriter(tmp_path / "missing")

  with pytest.raises(ValueError, match="system_prompt must be a non-empty string"):
    CurrentRecordingSessionWriter(
      tmp_path / "empty",
      system_prompt="   ",
    )


@pytest.mark.parametrize(
  ("kwargs", "message"),
  (
    ({"thumbnail_max_side": True}, "thumbnail_max_side must be a positive integer"),
    ({"png_compression_level": 1.5}, "png_compression_level must be an integer"),
    ({"thumbnail_enabled": "false"}, "thumbnail_enabled must be a boolean"),
    ({"overwrite": 1}, "overwrite must be a boolean"),
    ({"session_id": ""}, "session_id must be a non-empty string"),
    ({"capture_width": 16, "capture_height": 8.5}, "capture_width and capture_height must be positive integers"),
    ({"app": []}, "app must be an object"),
  ),
)
def test_recording_session_writer_rejects_lossy_configuration_coercion(tmp_path, kwargs, message):
  # 配置错误必须在创建会话文件前失败，不能把截断/真值转换后的结果写入 session.json。
  with pytest.raises(ValueError, match=message):
    RecordingSessionWriter(tmp_path / "session", **kwargs)


def test_recording_session_writer_advances_metadata_version_with_stalled_clock(tmp_path):
  # 创建、初始化写入和 task 提交使用同一 wall time 时，updated_at 仍必须逐次严格递增。
  fixed_now = datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc)
  with RecordingSessionWriter(
    tmp_path / "session",
    wall_time_fn=lambda: fixed_now,
    overwrite=True,
  ) as writer:
    initial_payload = writer.session_payload
    created_at = datetime.fromisoformat(initial_payload["session"]["created_at"])
    initialized_at = datetime.fromisoformat(initial_payload["session"]["updated_at"])

    writer.start_task("测试任务")
    task_updated_at = datetime.fromisoformat(writer.session_payload["session"]["updated_at"])

    assert initialized_at > created_at
    assert task_updated_at > initialized_at


def test_recording_session_writer_saves_input_event_capture_mode_without_interval(tmp_path):
  output_dir = tmp_path / "session"

  with RecordingSessionWriter(
    output_dir,
    overwrite=True,
  ):
    pass

  recorder_payload = load_recording_session(output_dir)["session"]["recorder"]
  assert recorder_payload["capture_mode"] == RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES
  assert "interval_ms" not in recorder_payload


@pytest.mark.parametrize(
  ("normalizer", "value", "message"),
  (
    (session_recording_module.normalize_recording_input_state, [], "input_state must be an object"),
    (session_recording_module.normalize_assistant_intent, [], "assistant intent must be an object"),
    (session_recording_module.normalize_input_observation, [], "input_observation must be an object"),
  ),
)
def test_recording_normalizers_report_stable_object_errors(normalizer, value, message):
  with pytest.raises(ValueError, match=message):
    normalizer(value)


def test_input_state_from_snapshot_rejects_falsey_invalid_wheel_delta():
  snapshot = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)

  with pytest.raises(ValueError, match="wheel_delta must be an object"):
    input_state_from_snapshot(snapshot, frame_width=16, frame_height=8, wheel_delta=[])


def test_input_state_from_snapshot_does_not_coerce_focus_strings_to_boolean():
  snapshot = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)

  with pytest.raises(ValueError, match="focused must be a boolean"):
    input_state_from_snapshot(
      snapshot,
      frame_width=16,
      frame_height=8,
      app={"focused": "false"},
    )


def test_recording_session_writer_saves_png_steps_and_annotations(tmp_path):
  output_dir = tmp_path / "session"
  frame0 = np.zeros((8, 16, 3), dtype=np.uint8)
  frame1 = np.full((8, 16, 3), 64, dtype=np.uint8)

  with RecordingSessionWriter(
    output_dir,
    capture_width=16,
    capture_height=8,
    capture_region={"left": 10, "top": 20, "width": 16, "height": 8},
    thumbnail_enabled=True,
    overwrite=True,
  ) as writer:
    writer.start_task("进图杀怪", color="#FF8844")
    first = writer.write_step(
      frame0,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20),
      timestamp_ms=0,
    )
    second = writer.write_step(
      frame1,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.05,
        cursor_x=14,
        cursor_y=21,
        keys_down=("KEY_A", "KEY_SPACE"),
        mouse_buttons_down=("MOUSE_LEFT",),
      ),
      assistant_intent={"text": "杀怪", "source": "human"},
      timestamp_ms=50,
    )
    writer.finish_task(status="achieved")

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))

  assert session["schema"] == "guipilot.recording_session"
  assert "version" not in session
  assert session["steps_path"] == "steps.jsonl"
  assert session["session"]["capture"]["region"] == {
    "left": 10,
    "top": 20,
    "width": 16,
    "height": 8,
  }
  assert "recording_viewport" not in session["session"]["capture"]
  assert session["session"]["capture"]["coordinate_space"] == {
    "name": RECORDING_CURSOR_COORDINATE,
    "reference_width": 1500,
    "reference_height": 1500,
    "origin": "top_left",
    "unit": "normalized_integer",
  }
  assert session["task_segments"] == [
    {
      "task_id": "task_000001",
      "start_step": 0,
      "end_step": 2,
      "user_instruction": "进图杀怪",
      "status": "achieved",
      "color": "#FF8844",
      "notes": "",
    }
  ]
  assert len(steps) == 2
  assert steps[0]["dt_from_previous_observation_ms"] == 0
  assert steps[1]["dt_from_previous_observation_ms"] == 50
  assert steps[0]["frame"]["path"] == "frames/frame_000000.png"
  assert steps[1]["assistant_intent"]["text"] == "杀怪"
  assert steps[1]["input_state"]["keys_down"] == ["KEY_A", "KEY_SPACE"]
  assert steps[1]["input_state"]["mouse_buttons_down"] == ["MOUSE_LEFT"]
  assert steps[1]["input_state"]["cursor"] == {
    "mode": "absolute_pointer",
    "x": 375,
    "y": 188,
    "coordinate": RECORDING_CURSOR_COORDINATE,
    "reference_width": 1500,
    "reference_height": 1500,
  }
  assert output_dir / first.frame.path == output_dir / "frames" / "frame_000000.png"
  assert second.step_index == 1
  assert (output_dir / "thumbnails" / "frame_000001.png").exists()
  with Image.open(output_dir / "frames" / "frame_000001.png") as image:
    assert image.format == "PNG"
    assert image.size == (16, 8)


def test_recording_session_writer_updates_live_task_segments_atomically(tmp_path):
  # 未命名任务、即时切段、改名、边界修正和预设都写入同一份规范 session 元数据。
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    first_task = writer.switch_task("")
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.0,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=0,
    )

    second_task = writer.switch_task("接取主线", color="#27AE60")
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.1,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=100,
    )
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.2,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=200,
    )

    writer.rename_task(first_task["task_id"], "进入副本")
    writer.move_task_boundary(
      2,
      left_task_id=first_task["task_id"],
      right_task_id=second_task["task_id"],
    )
    assert writer.set_intent_text_presets(
      ["进入副本", "接取主线", "进入副本", ""]
    ) == ("进入副本", "接取主线")
    writer.finish_active_task()

  session = load_recording_session(output_dir)
  assert session["task_segments"] == [
    {
      "task_id": first_task["task_id"],
      "start_step": 0,
      "end_step": 2,
      "user_instruction": "进入副本",
      "status": "achieved",
      "color": "",
      "notes": "",
    },
    {
      "task_id": second_task["task_id"],
      "start_step": 2,
      "end_step": 3,
      "user_instruction": "接取主线",
      "status": "achieved",
      "color": "#27AE60",
      "notes": "",
    },
  ]
  assert session["annotation"]["intent_text_presets"] == [
    "进入副本",
    "接取主线",
  ]


def test_initial_task_is_transactional_and_cannot_relabel_interrupted_frames(tmp_path, monkeypatch):
  image = np.zeros((8, 16, 3), dtype=np.uint8)
  snap = GuiInputSnapshot(0., 5, 2)
  with RecordingSessionWriter(tmp_path, initial_task="旧任务") as writer:
    assert not writer.session_payload["task_segments"]
    writer.write_step(image, timestamp_ms=0, input_snapshot=snap)
    old, = load_recording_session(tmp_path)["task_segments"]
    assert old["status"] == "active" and old["user_instruction"] == "旧任务"
  before = (tmp_path / "session.json").read_bytes()
  with RecordingSessionWriter(tmp_path, initial_task="新任务"):
    pass
  assert (tmp_path / "session.json").read_bytes() == before
  with RecordingSessionWriter(tmp_path, initial_task="") as writer:
    def fail():
      raise OSError("metadata failure")
    with monkeypatch.context() as context:
      context.setattr(writer, "write_session", fail)
      with pytest.raises(session_recording_module.RecordingStepCommitError, match="metadata failure"):
        writer.write_step(image, timestamp_ms=5, input_snapshot=snap)
    assert (tmp_path / "session.json").read_bytes() == before
    assert writer.step_count == 1 and writer.session_payload["task_segments"] == [old]
    assert len(tuple(iter_recording_steps(tmp_path))) == 1
    writer.write_step(image, timestamp_ms=5, input_snapshot=snap)
    writer.finish_active_task()
  previous, current = load_recording_session(tmp_path)["task_segments"]
  assert previous == dict(old, status="aborted", end_step=1)
  assert current["start_step"] == 1 and current["end_step"] == 2
  assert current["user_instruction"] == "" and current["task_id"] != previous["task_id"]


def test_shared_task_boundary_cannot_leave_an_unowned_frame(tmp_path):
  image = np.zeros((8, 16, 3), dtype=np.uint8)
  snap = GuiInputSnapshot(0., 5, 2)
  with RecordingSessionWriter(tmp_path, initial_task="任务甲") as writer:
    writer.write_step(image, timestamp_ms=1, input_snapshot=snap)
    writer.switch_task("")
    writer.write_step(image, timestamp_ms=2, input_snapshot=snap)
    writer.write_step(image, timestamp_ms=3, input_snapshot=snap)
    a, b = writer.session_payload["task_segments"]
    for step, left, right in [(1, None, a), (2, a, None), (0, a, b), (3, a, b)]:
      with pytest.raises(ValueError):
        writer.move_task_boundary(step, left_task_id=left and left["task_id"], right_task_id=right and right["task_id"])
    assert writer.session_payload["task_segments"] == [a, b]
    writer.move_task_boundary(2, left_task_id=a["task_id"], right_task_id=b["task_id"])
    writer.finish_active_task()
    # A low-level caller writing more frames cannot accidentally create an orphan either.
    writer.write_step(image, timestamp_ms=4, input_snapshot=snap)
    writer.finish_active_task()
  segments = load_recording_session(tmp_path)["task_segments"]
  assert [(s["start_step"], s["end_step"]) for s in segments] == [(0, 2), (2, 3), (3, 4)]


def test_recording_session_writer_accepts_live_task_boundary_observation(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.0,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=0,
      input_observation={
        "strategy": "task_boundary",
        "source_step": 0,
        "timestamp_ms": 0,
        "latency_ms": 0,
        "changed": False,
        "event_type": "task_switch",
      },
    )

  step = next(iter_recording_steps(output_dir))

  assert step["input_observation"] == {
    "strategy": "task_boundary",
    "changed": False,
    "timestamp_ms": 0,
    "latency_ms": 0,
    "source_step": 0,
    "event_type": "task_switch",
  }


def test_load_recording_session_rejects_v1_files(tmp_path):
  # 当前读取端只接受 v2，旧版本必须在入口失败，不能触发隐式迁移。
  output_dir = tmp_path / "session"
  with RecordingSessionWriter(output_dir, overwrite=True):
    pass

  session_path = output_dir / "session.json"
  payload = json.loads(session_path.read_text(encoding="utf-8"))
  payload["version"] = 1
  session_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

  with pytest.raises(ValueError, match="unsupported fields"):
    load_recording_session(output_dir)


def test_load_recording_session_rejects_missing_training_segments(tmp_path):
  # v2 要求显式空数组，缺失字段不再解释成默认值。
  output_dir = tmp_path / "session"
  with RecordingSessionWriter(output_dir, overwrite=True):
    pass

  session_path = output_dir / "session.json"
  payload = json.loads(session_path.read_text(encoding="utf-8"))
  del payload["training_segments"]
  session_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

  with pytest.raises(ValueError, match="training_segments must be a list"):
    load_recording_session(output_dir)


def test_recording_session_writer_reopens_and_appends_after_scan(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )
  with RecordingSessionWriter(output_dir) as writer:
    assert writer.step_count == 1

    # 首帧的 dt_ms=0 是时间轴原点，尚未形成可统计的 transition。
    assert writer.timeline_summary.dt_count == 0
    assert writer.timeline_summary.dt_min_ms is None
    assert writer.timeline_summary.dt_max_ms is None

    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

    # 第二帧提交后只统计两帧之间唯一的 50ms transition。
    assert writer.timeline_summary.dt_count == 1
    assert writer.timeline_summary.dt_sum_ms == 50
    assert writer.timeline_summary.dt_min_ms == 50
    assert writer.timeline_summary.dt_max_ms == 50

  steps = tuple(iter_recording_steps(output_dir))
  assert [step["step_index"] for step in steps] == [0, 1]
  assert [step["frame"]["path"] for step in steps] == ["frames/frame_000000.png", "frames/frame_000001.png"]

  # 再次打开时 scan_steps 必须重建出与实时提交完全相同的 transition 摘要。
  with RecordingSessionWriter(output_dir) as writer:
    assert writer.timeline_summary.dt_count == 1
    assert writer.timeline_summary.dt_sum_ms == 50
    assert writer.timeline_summary.dt_min_ms == 50
    assert writer.timeline_summary.dt_max_ms == 50


def test_recording_session_writer_append_reuses_persisted_frame_output_config(tmp_path):
  # 续录参数不能让同一 session 的后半段静默采用另一套 PNG/缩略图协议。
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(
    output_dir,
    overwrite=True,
    thumbnail_enabled=True,
    thumbnail_max_side=96,
    png_compression_level=1,
  ) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  # 故意传入相反配置；已有 session.json 是续录输出格式的唯一来源。
  with RecordingSessionWriter(
    output_dir,
    thumbnail_enabled=False,
    thumbnail_max_side=512,
    png_compression_level=9,
  ) as writer:
    assert writer.thumbnail_enabled is True
    assert writer.thumbnail_max_side == 96
    assert writer.png_compression_level == 1
    result = writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  session = load_recording_session(output_dir)
  assert result.step_index == 1
  assert (output_dir / "thumbnails" / "frame_000001.png").exists()
  assert session["session"]["recorder"]["frame_storage"]["compression_level"] == 1
  assert session["session"]["recorder"]["thumbnail_enabled"] is True
  assert session["session"]["recorder"]["thumbnail_max_side"] == 96


def test_recording_session_writer_overwrite_clears_gallery_thumbnail_caches(tmp_path):
  output_dir = tmp_path / "session"
  current_gallery_cache = output_dir / "thumbnails" / "gallery"
  current_gallery_cache.mkdir(parents=True)
  (current_gallery_cache / "frame_000000.png").write_bytes(b"current-cache")

  # 旧时间轴的未提交标注和 patch 临时文件不能跨 overwrite 污染新会话。
  pending_edits = output_dir / session_recording_module.PENDING_STEP_EDITS_RECOVERY_NAME
  pending_edits.write_text("{}", encoding="utf-8")
  pending_edits_temp = output_dir / f"{session_recording_module.PENDING_STEP_EDITS_RECOVERY_NAME}.tmp"
  pending_edits_temp.write_text("{}", encoding="utf-8")
  patch_temp = output_dir / ".steps.jsonl.patch.tmp"
  patch_temp.write_text("old", encoding="utf-8")
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  assert not current_gallery_cache.exists()
  assert not pending_edits.exists()
  assert not pending_edits_temp.exists()
  assert not patch_temp.exists()


def test_recording_session_writer_context_preserves_body_error_when_close_fails(tmp_path, monkeypatch):
  # with 主体异常是根因；close 的次生异常只能附加说明，不能替换调用栈中的原始异常。
  writer = RecordingSessionWriter(tmp_path / "session", overwrite=True)
  original_close = writer.close

  def close_then_fail():
    original_close()
    raise OSError("关闭失败")

  monkeypatch.setattr(writer, "close", close_then_fail)

  with pytest.raises(ValueError, match="主体失败") as exc_info:
    with writer:
      raise ValueError("主体失败")

  assert any("关闭失败" in note for note in getattr(exc_info.value, "__notes__", ()))


def test_recording_session_writer_truncates_partial_tail_line(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )
  with (output_dir / "steps.jsonl").open("ab") as handle:
    handle.write(b'{"step_index":')

  with RecordingSessionWriter(output_dir) as writer:
    assert writer.step_count == 1
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  steps = tuple(iter_recording_steps(output_dir))
  assert [step["step_index"] for step in steps] == [0, 1]


def test_recording_session_writer_truncates_partial_utf8_tail(tmp_path):
  # 进程可能恰好在中文字符的 UTF-8 三字节中间退出；扫描器必须按字节截断，不能在打开文件时崩溃。
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  # “中”的 UTF-8 编码是三个字节，这里只追加前两个字节模拟系统中断。
  with (output_dir / "steps.jsonl").open("ab") as handle:
    handle.write(b'{"note":"\xe4\xb8')

  with RecordingSessionWriter(output_dir) as writer:
    assert writer.step_count == 1
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  assert [step["step_index"] for step in iter_recording_steps(output_dir)] == [0, 1]


def test_recording_session_writer_repairs_valid_tail_without_newline_before_append(tmp_path):
  # 合法尾行缺少换行时必须先修复分隔符，否则续录 JSON 会粘到旧对象后面。
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  steps_path = output_dir / "steps.jsonl"
  steps_path.write_bytes(steps_path.read_bytes().rstrip(b"\n"))

  with RecordingSessionWriter(output_dir) as writer:
    assert writer.step_count == 1
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  assert [step["step_index"] for step in iter_recording_steps(output_dir)] == [0, 1]
  assert steps_path.read_bytes().endswith(b"\n")


def test_recording_session_writer_rejects_completed_corrupt_jsonl_line(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  # 带换行符说明该行已经完整落盘，不能被误判成可恢复的半写尾行。
  with (output_dir / "steps.jsonl").open("ab") as handle:
    handle.write(b'{"step_index":\n')

  with pytest.raises(ValueError, match="corrupt JSONL step"):
    RecordingSessionWriter(output_dir)


def test_recording_session_writer_validates_metadata_before_writing_frame(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    with pytest.raises(ValueError, match="intent text cannot be empty"):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
        assistant_intent={"text": ""},
        timestamp_ms=0,
      )

    assert writer.step_count == 0
    assert not (output_dir / "frames" / "frame_000000.png").exists()


def test_recording_session_writer_rejects_float_timestamp_before_writing_frame(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    with pytest.raises(ValueError, match="non-negative integer"):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
        timestamp_ms=1.5,
      )

    assert not (output_dir / "frames" / "frame_000000.png").exists()


def test_recording_session_writer_rejects_duplicate_timestamp(tmp_path):
  # 首帧之后时间戳必须严格递增，避免生成训练协议无法解释的零时长 transition。
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

    with pytest.raises(ValueError, match="increase strictly"):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=3, cursor_y=4),
        timestamp_ms=0,
      )

    assert writer.step_count == 1
    assert not (output_dir / "frames" / "frame_000001.png").exists()


def test_recording_session_writer_removes_frame_after_confirmed_jsonl_rollback(tmp_path):
  # 第一次 flush 失败、随后 truncate 回滚成功时，未提交图片必须删除，原 step_index 可以立即重试。
  class FailFirstFlushHandle:
    def __init__(self, handle):
      # handle 是 writer 已打开的真实文本文件，包装器只注入一次 flush 故障。
      self.handle = handle
      self.flush_calls = 0

    def write(self, value):
      return self.handle.write(value)

    def tell(self):
      return self.handle.tell()

    def seek(self, offset):
      return self.handle.seek(offset)

    def truncate(self):
      return self.handle.truncate()

    def flush(self):
      self.flush_calls += 1
      if self.flush_calls == 1:
        raise OSError("injected flush failure")
      return self.handle.flush()

    def close(self):
      return self.handle.close()

  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True, thumbnail_enabled=True) as writer:
    # 替换句柄不会改变真实文件，仅让第一笔 append 进入可确认的回滚路径。
    writer._steps_handle = FailFirstFlushHandle(writer._steps_handle)

    with pytest.raises(session_recording_module.RecordingStepCommitError, match="injected flush failure") as error:
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
        timestamp_ms=0,
      )

    assert error.value.rollback_succeeded is True
    assert writer.step_count == 0
    assert not (output_dir / "frames" / "frame_000000.png").exists()
    assert not (output_dir / "thumbnails" / "frame_000000.png").exists()

    # 第二次写入复用 step_index=0；若孤立图片未清理，这里会以 FileExistsError 失败。
    result = writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

    assert result.step_index == 0
    assert writer.step_count == 1

  assert [step["step_index"] for step in iter_recording_steps(output_dir)] == [0]


def test_recording_session_writer_close_releases_steps_handle_when_resume_persist_fails(tmp_path, monkeypatch):
  writer = RecordingSessionWriter(tmp_path / "session", overwrite=True)
  writer.pause()

  def fail_write_session():
    raise OSError("session write failed")

  monkeypatch.setattr(writer, "write_session", fail_write_session)

  with pytest.raises(OSError, match="session write failed"):
    writer.close()

  assert writer._closed is True
  assert writer._steps_handle.closed is True


def test_recording_session_writer_removes_failed_session_temp_file(tmp_path, monkeypatch):
  output_dir = tmp_path / "session"
  writer = RecordingSessionWriter(output_dir, overwrite=True)
  original_replace = Path.replace

  def fail_temp_replace(path, target):
    if path.name == "session.json.tmp":
      raise OSError("replace failed")
    return original_replace(path, target)

  with monkeypatch.context() as context:
    context.setattr(Path, "replace", fail_temp_replace)
    with pytest.raises(OSError, match="replace failed"):
      writer.write_session()

  assert not (output_dir / "session.json.tmp").exists()
  writer.close()


def test_recording_session_writer_rejects_noncanonical_frame_path(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  steps_path = output_dir / "steps.jsonl"
  payload = json.loads(steps_path.read_text(encoding="utf-8"))
  payload["frame"]["path"] = "frames/renamed.png"
  (output_dir / "frames" / "renamed.png").write_bytes(
    (output_dir / "frames" / "frame_000000.png").read_bytes()
  )
  steps_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

  with pytest.raises(ValueError, match="frame path must be frames/frame_000000.png"):
    RecordingSessionWriter(output_dir)


@pytest.mark.parametrize(
  ("field", "value", "message"),
  (
    ("width", 0, "frame width/height must be positive integers"),
    ("height", True, "frame width/height must be positive integers"),
    ("format", "jpeg", "frame format must be png"),
  ),
)
def test_recording_session_reader_rejects_invalid_frame_metadata(tmp_path, field, value, message):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  steps_path = output_dir / "steps.jsonl"
  payload = json.loads(steps_path.read_text(encoding="utf-8"))
  payload["frame"][field] = value
  steps_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

  with pytest.raises(ValueError, match=message):
    tuple(iter_recording_steps(output_dir))


def test_recording_session_reader_rejects_invalid_input_state(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  steps_path = output_dir / "steps.jsonl"
  payload = json.loads(steps_path.read_text(encoding="utf-8"))
  payload["input_state"]["wheel_delta"] = None
  steps_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

  with pytest.raises(ValueError, match="invalid input_state: wheel_delta must be an object"):
    tuple(iter_recording_steps(output_dir))


@pytest.mark.parametrize(
  ("field", "value", "message"),
  (
    ("assistant_intent", "invalid", "assistant_intent must be an object or null"),
    ("input_observation", {"strategy": "unknown"}, "invalid input_observation"),
  ),
)
def test_recording_session_reader_rejects_invalid_optional_metadata(tmp_path, field, value, message):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  steps_path = output_dir / "steps.jsonl"
  payload = json.loads(steps_path.read_text(encoding="utf-8"))
  payload[field] = value
  steps_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

  with pytest.raises(ValueError, match=message):
    tuple(iter_recording_steps(output_dir))


def test_recording_session_writer_rejects_unknown_key_before_writing_frame(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  input_state = input_state_from_snapshot(
    GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
    frame_width=16,
    frame_height=8,
  )
  input_state["keys_down"] = ["KEY_NOT_REAL"]

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    with pytest.raises(ValueError, match="unsupported key name: KEY_NOT_REAL"):
      writer.write_step(frame, input_state=input_state, timestamp_ms=0)

    assert writer.step_count == 0
    assert not (output_dir / "frames" / "frame_000000.png").exists()


def test_recording_session_writer_rejects_empty_frame_dimensions(tmp_path):
  output_dir = tmp_path / "session"
  empty_frame = np.zeros((0, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    with pytest.raises(ValueError, match="height and width must be positive"):
      writer.write_step(
        empty_frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
        timestamp_ms=0,
      )

    assert writer.step_count == 0


def test_next_id_continues_after_highest_persisted_suffix():
  records = (
    {"task_id": "task_000001"},
    {"task_id": "task_000010"},
    {"task_id": "imported-task"},
  )

  assert session_recording_module.next_id("task", records, "task_id") == "task_000011"


def test_recording_session_writer_removes_uncommitted_tail_frames_before_append(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True, thumbnail_enabled=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  # 模拟进程在 PNG replace 后、JSONL 提交前崩溃，并留下原子写临时文件。
  orphan_frame = output_dir / "frames" / "frame_000001.png"
  orphan_thumbnail = output_dir / "thumbnails" / "frame_000001.png"
  orphan_frame.write_bytes((output_dir / "frames" / "frame_000000.png").read_bytes())
  orphan_thumbnail.write_bytes((output_dir / "thumbnails" / "frame_000000.png").read_bytes())
  (output_dir / "frames" / "frame_000002.png.tmp").write_bytes(b"partial")

  with RecordingSessionWriter(output_dir, thumbnail_enabled=True) as writer:
    assert writer.step_count == 1
    assert not orphan_frame.exists()
    assert not orphan_thumbnail.exists()
    assert not (output_dir / "frames" / "frame_000002.png.tmp").exists()

    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  assert orphan_frame.exists()


def test_recording_session_writer_allows_capture_region_change_during_append(tmp_path):
  output_dir = tmp_path / "session"
  first_frame = np.zeros((8, 16, 3), dtype=np.uint8)
  second_frame = np.zeros((10, 20, 3), dtype=np.uint8)

  with RecordingSessionWriter(
    output_dir,
    capture_width=16,
    capture_height=8,
    capture_region={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.write_step(
      first_frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=18, cursor_y=24),
      timestamp_ms=0,
    )

  with RecordingSessionWriter(
    output_dir,
    capture_width=20,
    capture_height=10,
    capture_region={"left": 100, "top": 200, "width": 20, "height": 10},
  ) as writer:
    writer.write_step(
      second_frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.1, cursor_x=110, cursor_y=205),
      timestamp_ms=100,
    )

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))

  # 会话级 capture 保存最近一轮区域；历史帧宽高仍由每条 Step 自己描述。
  assert session["session"]["capture"]["region"] == {
    "left": 100,
    "top": 200,
    "width": 20,
    "height": 10,
  }
  assert session["session"]["capture"]["width"] == 20
  assert session["session"]["capture"]["height"] == 10
  assert (steps[0]["frame"]["width"], steps[0]["frame"]["height"]) == (16, 8)
  assert (steps[1]["frame"]["width"], steps[1]["frame"]["height"]) == (20, 10)

  # 两轮窗口位置和尺寸不同，但窗口中心都归一化成同一个 1500 × 1500 坐标。
  assert steps[0]["input_state"]["cursor"]["x"] == 750
  assert steps[0]["input_state"]["cursor"]["y"] == 750
  assert steps[1]["input_state"]["cursor"]["x"] == 750
  assert steps[1]["input_state"]["cursor"]["y"] == 750


def test_sealed_ranges_exclude_interrupted_or_unsealed_rows_and_preserve_clocks(tmp_path, monkeypatch):
  folder = tmp_path / "ranges"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  state = GuiInputSnapshot(0., 8, 4)
  with RecordingSessionWriter(folder, overwrite=True) as writer:
    writer.write_step(frame, timestamp_ms=1, input_snapshot=state)
    # No explicit stop: a legacy or aborted recording.
  assert "recording_segments" not in load_recording_session(folder)["session"]["recorder"]
  with RecordingSessionWriter(folder) as writer:
    writer.write_step(frame, timestamp_ms=10, input_snapshot=state)
    writer.write_input_event(timestamp_ms=15, timestamp_us=15_012, event_type="key_press", input_snapshot=state)
    with pytest.raises(ValueError, match="before its last input"):
      writer.finish_recording_segment(end_us=15_011)
    with monkeypatch.context() as context:
      def fail():
        raise OSError("disk unavailable")
      context.setattr(writer, "write_session", fail)
      with pytest.raises(OSError, match="disk unavailable"):
        writer.finish_recording_segment(end_us=15_012)
    assert writer.last_recording_end_us is None
    assert "recording_segments" not in load_recording_session(folder)["session"]["recorder"]
    writer.finish_recording_segment(end_us=15_012)
    writer.finish_recording_segment(end_us=30_000)  # No additional rows.
    assert writer.last_recording_end_us == 15_012
    writer.write_step(frame, timestamp_ms=20, input_snapshot=state)
    writer.finish_recording_segment(end_us=22_998)
  session = load_recording_session(folder)
  segments = session["session"]["recorder"]["recording_segments"]
  assert segments == [
    dict(start_step=1, end_step=2, start_event=0, end_event=1, end_us=15_012, history_break=True),
    dict(start_step=2, end_step=3, start_event=1, end_event=1, end_us=22_998, history_break=True),
  ]
  original = segments[1]
  for changes in (dict(start_step=1), dict(start_event=0), dict(end_us=14_999), dict(end_step=2),
                  dict(end_step=True), dict(end_us=None), dict(end_event=1.0)):
    segments[1] = dict(original, **changes)
    with pytest.raises(ValueError, match="recording_segments"):
      session_recording_module.validate_session_payload(session)


def test_resume_keeps_old_rows_and_records_only_actual_capture_changes(tmp_path):
  folder = tmp_path / "resume"
  snapshot = GuiInputSnapshot(timestamp_s=0., cursor_x=8, cursor_y=4)
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  old_region = dict(left=0, top=0, width=16, height=8)
  new_region = dict(old_region, left=-8)
  old = dict(observation_timing="pre_event", frames_per_second=60)
  new = dict(old, frames_per_second=120, callback_lateness_ms=200,
             ring_seconds=1.0, max_buffer_bytes=128 * 1024 * 1024)
  with CurrentRecordingSessionWriter(folder, system_prompt="甲", capture_region=old_region,
                                     continuous_capture=old) as writer:
    writer.write_step(frame, timestamp_ms=1, input_snapshot=snapshot,
                      input_observation=dict(strategy="event_primary", event_timestamp_us=30_000,
                                             capture_ended_us=1_000, input_sample_timestamp_us=1_001,
                                             pre_event_frame_age_us=29_000))
    writer.write_input_event(timestamp_ms=30, event_type="key_press", input_snapshot=snapshot)

  # Model a real, already-committed historical recording with retired flags.
  session = load_recording_session(folder)
  session["session"]["recorder"]["continuous_capture"].update(
    main_frame_window_ms=10, long_interval_threshold_ms=1000, late_observation_margin_ms=30)
  (folder / "session.json").write_text(json.dumps(session), encoding="utf-8")
  step, = iter_recording_steps(folder)
  step["input_observation"].update(pre_event_target_window_us=10_000, pre_event_window_met=False)
  (folder / "steps.jsonl").write_text(json.dumps(step)+"\n", encoding="utf-8")
  original = {name: (folder / name).read_bytes() for name in ("steps.jsonl", "events.jsonl")}
  args = dict(system_prompt="乙", capture_region=new_region, continuous_capture=new)
  for start in (40, 80):
    with CurrentRecordingSessionWriter(folder, **args) as writer:
      writer.write_step(frame, timestamp_ms=start, input_snapshot=snapshot)
      writer.write_input_event(timestamp_ms=start+5, event_type="key_release", input_snapshot=snapshot)
  for name, data in original.items():
    assert (folder / name).read_bytes().startswith(data)
  session = load_recording_session(folder)["session"]
  recorder = session["recorder"]
  assert session["system_prompt"] == "乙"
  assert session["capture"]["region"] == new_region
  assert recorder["continuous_capture"] == session_recording_module.normalize_continuous_capture_config(new)
  segments = recorder["capture_segments"]
  assert [(s["start_step"], s["start_event"]) for s in segments] == [(0, 0), (1, 1)]
  assert [s["region"] for s in segments] == [old_region, new_region]
  assert [s["continuous_capture"]["frames_per_second"] for s in segments] == [60, 120]
  assert "main_frame_window_ms" not in segments[0]["continuous_capture"]
  assert list(iter_recording_steps(folder))[0] == step
  clean = session_recording_module.normalize_input_observation(step["input_observation"])
  assert clean["pre_event_frame_age_us"] == 29_000
  assert {"pre_event_target_window_us", "pre_event_window_met"}.isdisjoint(clean)
  with pytest.raises(ValueError, match="pre-event"):
    session_recording_module.normalize_input_observation(dict(clean, pre_event_frame_age_us=8_000))
  with pytest.raises(ValueError, match="pre-event"):
    session_recording_module.normalize_input_observation(dict(clean, input_sample_timestamp_us=30_000))


@pytest.mark.parametrize("event_first", [False, True])
def test_resume_config_and_prompt_publish_with_first_successful_row(tmp_path, monkeypatch, event_first):
  folder = tmp_path / "resume"
  original = dict(observation_timing="pre_event", frames_per_second=60)
  changed = dict(system_prompt="新提示", continuous_capture=dict(original, frames_per_second=120))
  snapshot = GuiInputSnapshot(timestamp_s=0., cursor_x=5, cursor_y=2)
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with CurrentRecordingSessionWriter(folder, system_prompt="旧提示", continuous_capture=original) as writer:
    writer.write_step(frame, timestamp_ms=1, input_snapshot=snapshot)
  baseline = {name: (folder / name).read_bytes() for name in ("session.json", "steps.jsonl", "events.jsonl")}
  with CurrentRecordingSessionWriter(folder, **changed):
    pass  # e.g. capture startup aborts before a frame arrives
  with CurrentRecordingSessionWriter(folder, **changed) as writer:
    def fail():
      raise OSError("session commit error")

    def write():
      if event_first:
        writer.write_input_event(timestamp_ms=10, input_snapshot=snapshot, event_type="mouse_press")
      else:
        writer.write_step(frame, timestamp_ms=10, input_snapshot=snapshot)

    with monkeypatch.context() as context:
      context.setattr(writer, "write_session", fail)
      with pytest.raises(session_recording_module.RecordingStepCommitError, match="session commit error"):
        write()
    for name, data in baseline.items():
      assert (folder / name).read_bytes() == data
    assert writer.session_payload["session"]["system_prompt"] == "旧提示"
    assert not (folder / "frames/frame_000001.png").exists()
    write()
    session = load_recording_session(folder)["session"]
    assert session["system_prompt"] == "新提示"
    assert session["recorder"]["continuous_capture"]["frames_per_second"] == 120
    assert len(session["recorder"]["capture_segments"]) == 2


def test_metadata_only_edits_do_not_install_new_capture_settings_or_prompt(tmp_path):
  folder = tmp_path / "edit"
  with CurrentRecordingSessionWriter(folder, system_prompt="原提示", continuous_capture={"frames_per_second": 60}):
    pass
  before = (folder / "session.json").read_bytes()
  with pytest.raises(ValueError, match="observation_timing"):
    CurrentRecordingSessionWriter(folder, system_prompt="新提示", continuous_capture={"observation_timing": "pre_event"})
  assert (folder / "session.json").read_bytes() == before
  with CurrentRecordingSessionWriter(folder, system_prompt="新提示", continuous_capture={"frames_per_second": 120}) as writer:
    writer.start_task("仅修改标注")
  data = load_recording_session(folder)
  assert data["task_segments"][0]["user_instruction"] == "仅修改标注"
  assert data["session"]["system_prompt"] == "原提示"
  assert data["session"]["recorder"]["continuous_capture"]["frames_per_second"] == 60
  assert "capture_segments" not in data["session"]["recorder"]


def test_recording_session_rejects_obsolete_recording_viewport(tmp_path):
  output_dir = tmp_path / "session"
  capture_region = {"left": 10, "top": 20, "width": 800, "height": 600}

  with RecordingSessionWriter(
    output_dir,
    capture_region=capture_region,
    overwrite=True,
  ):
    pass

  # 即使矩形内容与 region 相同，v2 也不接收已经删除的重复字段。
  session_path = output_dir / "session.json"
  payload = json.loads(session_path.read_text(encoding="utf-8"))
  payload["session"]["capture"]["recording_viewport"] = {
    **capture_region,
    "origin": "top_left",
    "resizable": True,
  }
  session_path.write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
  )

  with pytest.raises(ValueError, match="capture contains unsupported fields"):
    load_recording_session(output_dir)


def test_recording_session_rejects_unknown_top_level_fields(tmp_path):
  output_dir = tmp_path / "session"

  with RecordingSessionWriter(output_dir, overwrite=True):
    pass

  session_path = output_dir / "session.json"
  payload = json.loads(session_path.read_text(encoding="utf-8"))
  payload["intent_segments"] = []
  session_path.write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
  )

  with pytest.raises(ValueError, match="session contains unsupported fields"):
    load_recording_session(output_dir)


def test_recording_session_pause_records_pause_segment(tmp_path):
  class Clock:
    def __init__(self):
      self.value = 0.0

    def __call__(self):
      return self.value

  clock = Clock()
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True, time_fn=clock) as writer:
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0, cursor_x=0, cursor_y=0))
    clock.value = 1.0
    writer.pause()
    with pytest.raises(RuntimeError, match="paused"):
      writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=1, cursor_x=0, cursor_y=0))
    clock.value = 3.5
    pause = writer.resume()
    clock.value = 3.55
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=3.55, cursor_x=1, cursor_y=1))

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))
  assert pause["duration_ms"] == 2500
  assert session["pause_segments"][0]["duration_ms"] == 2500
  assert steps[1]["timestamp_ms"] == 1050


def test_recording_session_pause_accepts_request_time_before_flush(tmp_path):
  # 主循环可能在异步写入屏障上等待；显式起点保证这段等待仍属于暂停时间。
  class Clock:
    def __init__(self):
      self.value = 4.0

    def __call__(self):
      return self.value

  clock = Clock()
  started_wall_time = datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc)

  with RecordingSessionWriter(tmp_path / "session", overwrite=True, time_fn=clock) as writer:
    writer.pause(started_wall_time=started_wall_time, started_perf=1.0)
    clock.value = 5.0
    pause = writer.resume()

  assert pause is not None
  assert pause["started_at_wall_time"] == started_wall_time.isoformat()
  assert pause["duration_ms"] == 4000


def test_recording_session_pause_rejects_partial_explicit_boundary(tmp_path):
  # wall/perf 只传一项会混用两套时钟，必须在进入暂停状态前拒绝。
  with RecordingSessionWriter(tmp_path / "session", overwrite=True) as writer:
    with pytest.raises(ValueError, match="must be provided together"):
      writer.pause(started_perf=1.0)


@pytest.mark.parametrize("after_pause", ["close", "resume_no_frame", "resume_record"])
def test_sealed_pause_drops_no_extra_rows_and_never_bridges_input_states(tmp_path, after_pause):
  """Use a fake clock and synthetic pixels; no sampler or live input is involved."""
  from guipilot.window_samples import build_window_samples

  clock = [0.]
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  root = tmp_path / "focus"
  with CurrentRecordingSessionWriter(root, system_prompt="test", capture_width=16, capture_height=8,
                                     time_fn=lambda: clock[0]) as writer:
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(0., 0, 0))
    writer.write_input_event(timestamp_ms=400, event_type="key_press",
                             input_snapshot=GuiInputSnapshot(.4, 0, 0, keys_down=("KEY_A",)))
    clock[0] = .600125
    writer.finish_recording_segment(end_us=600125)
    writer.pause()
    clock[0] += 90
    with pytest.raises(RuntimeError, match="paused"):
      writer.write_input_event(timestamp_ms=90000, event_type="key_release",
                               input_snapshot=GuiInputSnapshot(90., 0, 0),
                               prediction_frame=frame, prediction_capture_us=89000000)
    assert writer.event_count == 1 and not tuple((root / "predictions").glob("*.png"))
    if after_pause != "close":
      assert writer.resume()["duration_ms"] == 90000
      writer.finish_recording_segment(end_us=600125)  # No new rows, no extra span.
    if after_pause == "resume_record":
      clock[0] += .010
      writer.write_step(frame, input_snapshot=GuiInputSnapshot(clock[0], 0, 0),
                        input_observation={"strategy": "resume_snapshot", "capture_ended_us": 610125})
      writer.write_input_event(timestamp_ms=750, event_type="key_press",
                               input_snapshot=GuiInputSnapshot(90.75, 0, 0, keys_down=("KEY_B",)))
      writer.finish_recording_segment(end_us=950000)

  session = load_recording_session(root)
  assert len(session["pause_segments"]) == 1
  assert session["pause_segments"][0]["resume_step"] == 1
  assert session["pause_segments"][0]["duration_ms"] == 90000
  segments = session["session"]["recorder"]["recording_segments"]
  assert segments[0] == dict(start_step=0, end_step=1, start_event=0, end_event=1, end_us=600125, history_break=True)
  rows = build_window_samples(session, root)
  assert len(rows) == len(segments) == (2 if after_pause == "resume_record" else 1)
  assert rows[0].target_end_us == 600125 and rows[0].final_state["keys_down"] == ["KEY_A"]
  if after_pause == "resume_record":
    assert tuple(iter_recording_steps(root))[1]["timestamp_ms"] == 610
    assert segments[1] == dict(start_step=1, end_step=2, start_event=1, end_event=2, end_us=950000, history_break=True)
    assert rows[1].history_break and rows[1].source_step == 1 and rows[1].duration_ms == 200
    assert rows[1].initial_state["keys_down"] == []
    assert [(event.kind, event.value) for event in rows[1].target_changes] == [("key_down", "B")]


def test_normalize_recording_input_state_rejects_non_absolute_cursor():
  with pytest.raises(ValueError, match="absolute_pointer"):
    normalize_recording_input_state(
      {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"mode": "relative_delta", "x": 0, "y": 0, "coordinate": RECORDING_CURSOR_COORDINATE},
      }
    )


def test_normalize_recording_input_state_rejects_old_capture_region_cursor():
  with pytest.raises(ValueError, match=RECORDING_CURSOR_COORDINATE):
    normalize_recording_input_state(
      {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"mode": "absolute_pointer", "x": 0, "y": 0, "coordinate": "capture_region"},
      }
    )


@pytest.mark.parametrize(
  ("x", "y"),
  (
    (-1, 0),
    (1501, 0),
    (0, -1),
    (0, 1501),
  ),
)
def test_normalize_recording_input_state_preserves_cursor_outside_reference_space(x, y):
  # 鼠标可合法移出录制选区；原始位置保留到审核数据，训练动作编码阶段再裁剪。
  state = normalize_recording_input_state(
    {
      "keys_down": [],
      "mouse_buttons_down": [],
      "cursor": {
        "mode": "absolute_pointer",
        "x": x,
        "y": y,
        "coordinate": RECORDING_CURSOR_COORDINATE,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    }
  )

  assert state["cursor"]["x"] == x
  assert state["cursor"]["y"] == y


@pytest.mark.parametrize(
  ("field_name", "invalid_value", "message"),
  (
    ("keys_down", "KEY_A", "keys_down must be an array"),
    ("mouse_buttons_down", None, "mouse_buttons_down must be an array"),
  ),
)
def test_normalize_recording_input_state_rejects_non_array_hold_state_fields(
  field_name,
  invalid_value,
  message,
):
  # JSON 字符串和 null 不能被隐式当成可迭代键鼠数组。
  input_state = {
    "keys_down": [],
    "mouse_buttons_down": [],
    "cursor": {
      "mode": "absolute_pointer",
      "x": 0,
      "y": 0,
      "coordinate": RECORDING_CURSOR_COORDINATE,
    },
  }
  input_state[field_name] = invalid_value

  with pytest.raises(ValueError, match=message):
    normalize_recording_input_state(input_state)


def test_normalize_recording_input_state_rejects_string_boolean_focus_state():
  # bool("false") 会得到 True，必须在规范化前拒绝这种损坏字段。
  with pytest.raises(ValueError, match="focused must be a boolean"):
    normalize_recording_input_state(
      {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {
          "mode": "absolute_pointer",
          "x": 0,
          "y": 0,
          "coordinate": RECORDING_CURSOR_COORDINATE,
        },
        "focus": {"focused": "false"},
      }
    )


def test_normalize_wheel_delta_uses_previous_to_current_interval():
  assert normalize_wheel_delta({"dx": -2, "dy": 3}) == {
    "dx": -2,
    "dy": 3,
    "unit": "detent",
    "interval": "previous_step_to_current_step",
  }

  # 已删除的反向标签不再重写成当前值。
  with pytest.raises(ValueError, match="previous_step_to_current_step"):
    normalize_wheel_delta({
      "dx": 0,
      "dy": 1,
      "interval": "current_step_to_next_step",
    })


@pytest.mark.parametrize(
  ("payload", "message"),
  (
    ({"dx": 0, "dy": 1, "unit": ["detent"]}, "wheel_delta.unit must be a string"),
    ({"dx": 0, "dy": 1, "interval": False}, "wheel_delta.interval must be a string"),
  ),
)
def test_normalize_wheel_delta_rejects_non_string_protocol_fields(payload, message):
  # unit/interval 是持久化协议文本，不能把数组或布尔值经 str(...) 静默写入 JSONL。
  with pytest.raises(ValueError, match=message):
    normalize_wheel_delta(payload)


@pytest.mark.parametrize("confidence", ("0.5", True))
def test_normalize_assistant_intent_rejects_implicitly_convertible_confidence(confidence):
  # 数字字符串和 bool 都不是真实 JSON number，训练标注不能依赖隐式 float 转换。
  with pytest.raises(ValueError, match="confidence must be a number"):
    session_recording_module.normalize_assistant_intent(
      {"text": "打开背包", "confidence": confidence}
    )


def test_normalize_input_observation_rejects_string_boolean_changed():
  # bool("false") 为 True，因此 changed 必须在落盘前保持真实 JSON boolean。
  with pytest.raises(ValueError, match="changed must be a boolean"):
    session_recording_module.normalize_input_observation(
      {"strategy": "input_event", "changed": "false"}
    )


@pytest.mark.parametrize(
  ("field_name", "obsolete_value", "message"),
  (
    ("keys_down", ["gui_key_000"], "unsupported key name"),
    ("mouse_buttons_down", ["left"], "unsupported mouse button"),
  ),
)
def test_normalize_recording_input_state_rejects_obsolete_input_names(
  field_name,
  obsolete_value,
  message,
):
  input_state = {
    "keys_down": [],
    "mouse_buttons_down": [],
    "cursor": {
      "mode": "absolute_pointer",
      "x": 0,
      "y": 0,
      "coordinate": RECORDING_CURSOR_COORDINATE,
    },
  }
  input_state[field_name] = obsolete_value

  with pytest.raises(ValueError, match=message):
    normalize_recording_input_state(input_state)


@pytest.mark.parametrize("strategy", ("first_change_after_frame", "timeout_after_frame"))
def test_normalize_input_observation_rejects_fixed_interval_strategies(strategy):
  with pytest.raises(ValueError, match="strategy is unsupported"):
    session_recording_module.normalize_input_observation(
      {"strategy": strategy, "changed": False}
    )


@pytest.mark.parametrize("width", (16.5, True, "16"))
def test_normalize_capture_region_rejects_non_integer_dimensions(width):
  # 捕获区域参与截图和坐标归一化，禁止截断 float 或接受 bool/string 伪整数。
  with pytest.raises(ValueError, match="capture region width must be an integer"):
    session_recording_module.normalize_capture_region(
      {"left": 0, "top": 0, "width": width, "height": 8}
    )


def test_input_state_from_snapshot_uses_normalized_capture_region_coordinates():
  state = input_state_from_snapshot(
    GuiInputSnapshot(timestamp_s=0.0, cursor_x=18, cursor_y=24),
    frame_width=16,
    frame_height=8,
    capture_region={"left": 10, "top": 20, "width": 16, "height": 8},
  )

  assert state["cursor"] == {
    "mode": "absolute_pointer",
    "x": 750,
    "y": 750,
    "coordinate": RECORDING_CURSOR_COORDINATE,
    "reference_width": 1500,
    "reference_height": 1500,
  }


@pytest.mark.parametrize(
  ("cursor_x", "cursor_y", "expected_x", "expected_y"),
  (
    (2, 12, -750, -1500),
    (34, 36, 2250, 3000),
  ),
)
def test_input_state_from_snapshot_preserves_cursor_outside_capture_region(
  cursor_x,
  cursor_y,
  expected_x,
  expected_y,
):
  # 用户可把鼠标移出捕获选区；录制器保留归一化后的区域外位置供审核和训练侧显式处理。
  state = input_state_from_snapshot(
    GuiInputSnapshot(timestamp_s=0.0, cursor_x=cursor_x, cursor_y=cursor_y),
    frame_width=16,
    frame_height=8,
    capture_region={"left": 10, "top": 20, "width": 16, "height": 8},
  )

  assert state["cursor"]["x"] == expected_x
  assert state["cursor"]["y"] == expected_y
