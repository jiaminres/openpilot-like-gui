import json
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.record_session as recorder
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, iter_recording_steps, load_recording_session


def test_record_session_run_with_fake_dependencies_writes_raw_timeline(tmp_path):
  output_dir = tmp_path / "session"

  payload = recorder.run_recording_session(
    _args(output_dir, max_steps=3, interval_ms=50, task="进图杀怪", overwrite=True),
    frame_source=FakeFrameSource(width=16, height=8),
    input_poller=SequenceInputPoller(
      [
        GuiInputSnapshot(timestamp_s=0.00, cursor_x=10, cursor_y=20),
        GuiInputSnapshot(timestamp_s=0.05, cursor_x=12, cursor_y=22, keys_down=("KEY_A",)),
        GuiInputSnapshot(timestamp_s=0.10, cursor_x=18, cursor_y=28, mouse_buttons_down=("left",)),
        GuiInputSnapshot(timestamp_s=0.15, cursor_x=20, cursor_y=30),
      ]
    ),
    realtime=False,
  )

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))

  assert payload["ok"] is True
  assert payload["source"] == "screen"
  assert payload["input"] == "windows"
  assert payload["step_count"] == 3
  assert payload["frame_count"] == 3
  assert payload["thumbnail_count"] == 0
  assert payload["task_segments"][0]["user_instruction"] == "进图杀怪"
  assert payload["task_segments"][0]["status"] == "achieved"
  assert session["session"]["recorder"]["frame_storage"]["format"] == "png"
  assert session["session"]["recorder"]["frame_storage"]["compression_level"] == 0
  assert session["session"]["recorder"]["thumbnail_enabled"] is False
  assert [step["timestamp_ms"] for step in steps] == [0, 50, 100]
  assert steps[0]["input_state"]["keys_down"] == []
  assert steps[1]["input_state"]["keys_down"] == ["KEY_A"]
  assert steps[2]["input_state"]["mouse_buttons_down"] == ["MOUSE_LEFT"]
  assert steps[0]["input_observation"]["strategy"] == "initial_snapshot"
  assert steps[1]["input_observation"]["strategy"] == "first_change_after_frame"
  assert steps[1]["input_observation"]["source_step"] == 0
  assert steps[1]["input_observation"]["latency_ms"] == 50
  assert steps[0]["input_state"]["cursor"]["coordinate"] == "recording_viewport_normalized"
  assert steps[0]["input_state"]["cursor"]["reference_width"] == 1500
  assert steps[0]["input_state"]["cursor"]["reference_height"] == 1500
  assert (output_dir / "frames" / "frame_000000.png").exists()
  assert (output_dir / "steps.jsonl").exists()


def test_record_session_default_interval_is_dnf_human_window(tmp_path):
  output_dir = tmp_path / "session"

  payload = recorder.run_recording_session(
    _args(output_dir, max_steps=2, overwrite=True),
    frame_source=FakeFrameSource(width=16, height=8),
    input_poller=SequenceInputPoller(
      [
        GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
        GuiInputSnapshot(timestamp_s=0.13, cursor_x=1, cursor_y=1),
        GuiInputSnapshot(timestamp_s=0.26, cursor_x=2, cursor_y=2),
      ]
    ),
    realtime=False,
  )

  steps = tuple(iter_recording_steps(output_dir))
  assert [step["timestamp_ms"] for step in steps] == [0, 130]
  assert payload["recording_metrics"]["dt_max_ms"] == 130


def test_record_session_viewport_aliases_define_normalized_coordinate_space(tmp_path):
  output_dir = tmp_path / "session"

  payload = recorder.run_recording_session(
    _args(output_dir, max_steps=1, left=10, top=20, capture_width=16, capture_height=8, overwrite=True),
    frame_source=FakeFrameSource(width=16, height=8),
    input_poller=SequenceInputPoller([GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20)]),
    realtime=False,
  )

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))
  assert payload["ok"] is True
  assert session["session"]["capture"]["recording_viewport"] == {
    "left": 10,
    "top": 20,
    "width": 16,
    "height": 8,
    "origin": "top_left",
    "resizable": True,
  }
  assert session["session"]["capture"]["coordinate_space"]["reference_width"] == 1500
  assert steps[0]["input_state"]["cursor"] == {
    "mode": "absolute_pointer",
    "x": 0,
    "y": 0,
    "coordinate": "recording_viewport_normalized",
    "reference_width": 1500,
    "reference_height": 1500,
  }


def test_record_session_append_continues_timestamp_without_process_gap(tmp_path):
  output_dir = tmp_path / "session"

  recorder.run_recording_session(
    _args(output_dir, max_steps=2, interval_ms=130, overwrite=True),
    frame_source=FakeFrameSource(width=16, height=8),
    input_poller=SequenceInputPoller(
      [
        GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
        GuiInputSnapshot(timestamp_s=0.13, cursor_x=1, cursor_y=1),
        GuiInputSnapshot(timestamp_s=0.26, cursor_x=2, cursor_y=2),
      ]
    ),
    realtime=False,
  )
  recorder.run_recording_session(
    _args(output_dir, max_steps=2, interval_ms=130, overwrite=False),
    frame_source=FakeFrameSource(width=16, height=8),
    input_poller=SequenceInputPoller(
      [
        GuiInputSnapshot(timestamp_s=0.00, cursor_x=3, cursor_y=3),
        GuiInputSnapshot(timestamp_s=0.13, cursor_x=4, cursor_y=4),
        GuiInputSnapshot(timestamp_s=0.26, cursor_x=5, cursor_y=5),
      ]
    ),
    realtime=False,
  )

  steps = tuple(iter_recording_steps(output_dir))
  assert [step["step_index"] for step in steps] == [0, 1, 2, 3]
  assert [step["timestamp_ms"] for step in steps] == [0, 130, 260, 390]
  assert [step["dt_ms"] for step in steps] == [0, 130, 130, 130]


def test_record_session_control_file_pause_is_control_event_not_input_change(tmp_path):
  control_file = tmp_path / "control.json"
  control_file.write_text('{"command":"pause"}', encoding="utf-8")
  baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
  poller = SequenceInputPoller(
    [
      GuiInputSnapshot(timestamp_s=0.001, cursor_x=5, cursor_y=6, keys_down=("KEY_A",)),
    ]
  )
  args = SimpleNamespace(interval_ms=10, input_poll_ms=1, control_file=control_file)

  snapshot, observation, control_action = recorder._sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=3,
    frame_timestamp_ms=30,
    frame_start_perf=recorder.time.perf_counter(),
  )

  assert snapshot == baseline
  assert control_action == "pause"
  assert observation["strategy"] == "control_pause_after_frame"
  assert not control_file.exists()


def test_record_session_control_file_finish_is_process_control_not_input_change(tmp_path):
  control_file = tmp_path / "control.json"
  control_file.write_text("finish", encoding="utf-8")
  baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
  poller = SequenceInputPoller([GuiInputSnapshot(timestamp_s=0.001, cursor_x=5, cursor_y=6)])
  args = SimpleNamespace(interval_ms=10, input_poll_ms=1, control_file=control_file)

  snapshot, observation, control_action = recorder._sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=3,
    frame_timestamp_ms=30,
    frame_start_perf=recorder.time.perf_counter(),
  )

  assert snapshot == baseline
  assert control_action == "finish"
  assert observation["strategy"] == "control_finish_after_frame"
  assert not control_file.exists()


def test_sample_next_input_state_ignores_cursor_only_change_until_non_cursor_input():
  baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
  poller = SequenceInputPoller(
    [
      GuiInputSnapshot(timestamp_s=0.001, cursor_x=10, cursor_y=0),
      GuiInputSnapshot(timestamp_s=0.002, cursor_x=20, cursor_y=0, mouse_buttons_down=("left",)),
    ]
  )
  args = SimpleNamespace(interval_ms=30, input_poll_ms=1, control_file=None)

  snapshot, observation, control_action = recorder._sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=3,
    frame_timestamp_ms=30,
    frame_start_perf=recorder.time.perf_counter(),
  )

  assert control_action is None
  assert snapshot.cursor_x == 20
  assert snapshot.mouse_buttons_down == ("left",)
  assert observation["strategy"] == "first_change_after_frame"
  assert observation["changed"] is True


def test_sample_next_input_state_keeps_final_cursor_for_cursor_only_window():
  baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
  poller = SequenceInputPoller(
    [
      GuiInputSnapshot(timestamp_s=0.001, cursor_x=10, cursor_y=0),
      GuiInputSnapshot(timestamp_s=0.002, cursor_x=20, cursor_y=0),
      GuiInputSnapshot(timestamp_s=0.003, cursor_x=30, cursor_y=0),
    ]
  )
  args = SimpleNamespace(interval_ms=10, input_poll_ms=1, control_file=None)

  snapshot, observation, control_action = recorder._sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=3,
    frame_timestamp_ms=30,
    frame_start_perf=recorder.time.perf_counter(),
  )

  assert control_action is None
  assert snapshot.cursor_x == 30
  assert observation["strategy"] == "timeout_after_frame"
  assert observation["changed"] is True


def test_record_session_pause_until_resume_records_pause_segment(tmp_path):
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  session_dir = tmp_path / "session"
  control_file = tmp_path / "control.json"
  control_file.write_text("resume", encoding="utf-8")
  poller = SequenceInputPoller([GuiInputSnapshot(timestamp_s=0.001, cursor_x=1, cursor_y=2)])
  args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

  with RecordingSessionWriter(session_dir, overwrite=True) as writer:
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0, cursor_x=0, cursor_y=0), timestamp_ms=0)
    snapshot, finish_requested, pause_duration_ms = recorder._pause_until_resume_or_finish(
      writer,
      poller,
      args=args,
    )

  session = load_recording_session(session_dir)
  assert finish_requested is False
  assert pause_duration_ms >= 0
  assert snapshot.cursor_x == 1
  assert len(session["pause_segments"]) == 1


def test_record_session_parser_no_longer_exposes_test_backend_switches(capsys):
  with pytest.raises(SystemExit) as exc_info:
    recorder.main(["--help"])
  assert exc_info.value.code == 0
  output = capsys.readouterr().out
  assert "--source" not in output
  assert "--input {" not in output
  assert "--input INPUT" not in output
  assert "--action-window-ms" not in output


def test_wheel_interval_event_is_detected_only_on_the_new_snapshot():
  consumed = GuiInputSnapshot(
    timestamp_s=1.0,
    cursor_x=10,
    cursor_y=20,
    wheel_delta_y=1,
  )
  idle = GuiInputSnapshot(timestamp_s=1.1, cursor_x=10, cursor_y=20)
  new_wheel = GuiInputSnapshot(
    timestamp_s=1.2,
    cursor_x=10,
    cursor_y=20,
    wheel_delta_y=-1,
  )

  # 已消费增量从 1 回到 0 不是新事件，不能额外生成一帧。
  assert recorder._snapshots_differ(consumed, idle) is False
  assert recorder._snapshot_has_non_cursor_input_change(consumed, idle) is False

  # 新 snapshot 携带非零增量时才触发当前 transition 的滚轮事件。
  assert recorder._snapshots_differ(idle, new_wheel) is True
  assert recorder._snapshot_has_non_cursor_input_change(idle, new_wheel) is True


def _args(
  output_dir,
  *,
  max_steps=None,
  interval_ms=130,
  input_poll_ms=5,
  left=None,
  top=None,
  capture_width=None,
  capture_height=None,
  task="",
  task_status="achieved",
  overwrite=False,
):
  return SimpleNamespace(
    output_dir=output_dir,
    max_steps=max_steps,
    interval_ms=interval_ms,
    input_poll_ms=input_poll_ms,
    control_file=None,
    left=left,
    top=top,
    capture_width=capture_width,
    capture_height=capture_height,
    coordinate_reference_width=1500,
    coordinate_reference_height=1500,
    title="",
    description="",
    task=task,
    task_status=task_status,
    overwrite=overwrite,
    json_output=False,
  )


class FakeFrameSource:
  def __init__(self, *, width: int, height: int):
    self.width = width
    self.height = height

  def frame(self, step_index=0):
    frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
    frame[:, :, 0] = step_index
    return frame


class SequenceInputPoller:
  def __init__(self, snapshots):
    self.snapshots = list(snapshots)
    self.index = 0

  def snapshot(self, *, timestamp_s=None):
    snapshot = self.snapshots[min(self.index, len(self.snapshots) - 1)]
    self.index += 1
    if timestamp_s is None:
      return snapshot
    return GuiInputSnapshot(
      timestamp_s=timestamp_s,
      cursor_x=snapshot.cursor_x,
      cursor_y=snapshot.cursor_y,
      keys_down=snapshot.keys_down,
      mouse_buttons_down=snapshot.mouse_buttons_down,
      wheel_delta_x=snapshot.wheel_delta_x,
      wheel_delta_y=snapshot.wheel_delta_y,
    )
