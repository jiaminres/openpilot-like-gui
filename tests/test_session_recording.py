import json

import numpy as np
import pytest
from PIL import Image

from guipilot.capture import (
  RECORDING_CURSOR_COORDINATE,
  GuiInputSnapshot,
  RecordingSessionWriter,
  input_state_from_snapshot,
  iter_recording_steps,
  load_recording_session,
  normalize_recording_input_state,
)


def test_recording_session_writer_saves_png_steps_and_annotations(tmp_path):
  output_dir = tmp_path / "session"
  frame0 = np.zeros((8, 16, 3), dtype=np.uint8)
  frame1 = np.full((8, 16, 3), 64, dtype=np.uint8)

  with RecordingSessionWriter(
    output_dir,
    interval_ms=50,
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
        keys_down=("gui_key_000", "gui_key_054"),
        mouse_buttons_down=("left",),
      ),
      assistant_intent={"text": "杀怪", "source": "human"},
      timestamp_ms=50,
    )
    writer.add_intent_segment(start_step=0, end_step=2, text="杀怪")
    writer.finish_task(status="achieved")

  session = load_recording_session(output_dir)
  steps = tuple(iter_recording_steps(output_dir))

  assert session["schema"] == "guipilot.recording_session"
  assert session["version"] == 1
  assert session["steps_path"] == "steps.jsonl"
  assert session["session"]["capture"]["recording_viewport"] == {
    "left": 10,
    "top": 20,
    "width": 16,
    "height": 8,
    "resizable": True,
    "origin": "top_left",
  }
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
  assert session["intent_segments"][0]["text"] == "杀怪"
  assert len(steps) == 2
  assert steps[0]["dt_ms"] == 0
  assert steps[1]["dt_ms"] == 50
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
  assert first.frame_path == output_dir / "frames" / "frame_000000.png"
  assert second.thumbnail_path == output_dir / "thumbnails" / "frame_000001.png"
  with Image.open(output_dir / "frames" / "frame_000001.png") as image:
    assert image.format == "PNG"
    assert image.size == (16, 8)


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
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.05, cursor_x=3, cursor_y=4),
      timestamp_ms=50,
    )

  steps = tuple(iter_recording_steps(output_dir))
  assert [step["step_index"] for step in steps] == [0, 1]
  assert [step["frame"]["path"] for step in steps] == ["frames/frame_000000.png", "frames/frame_000001.png"]


def test_recording_session_writer_overwrite_clears_gallery_thumbnail_caches(tmp_path):
  output_dir = tmp_path / "session"
  gallery_cache = output_dir / "thumbnails" / "gallery_10000ms"
  gallery_cache.mkdir(parents=True)
  (gallery_cache / "frame_000000.png").write_bytes(b"old-cache")
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )

  assert not gallery_cache.exists()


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


def test_recording_session_writer_rejects_future_intent_range(tmp_path):
  output_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(output_dir, overwrite=True) as writer:
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=1, cursor_y=2),
      timestamp_ms=0,
    )
    with pytest.raises(ValueError, match="end_step cannot exceed"):
      writer.add_intent_segment(start_step=0, end_step=2, text="杀怪")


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


def test_input_state_from_snapshot_uses_normalized_recording_viewport_coordinates():
  state = input_state_from_snapshot(
    GuiInputSnapshot(timestamp_s=0.0, cursor_x=18, cursor_y=24),
    frame_width=16,
    frame_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
  )

  assert state["cursor"] == {
    "mode": "absolute_pointer",
    "x": 750,
    "y": 750,
    "coordinate": RECORDING_CURSOR_COORDINATE,
    "reference_width": 1500,
    "reference_height": 1500,
  }
