import numpy as np
import pytest

import scripts.recording_client as client
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, load_recording_session


def test_recording_client_upserts_task_and_intent_segments(tmp_path):
  session_dir = _write_session(tmp_path)

  task = client.upsert_task_segment(
    session_dir,
    {
      "start_step": 0,
      "end_step": 2,
      "user_instruction": "进图杀怪",
      "status": "achieved",
      "color": "#FF8844",
    },
  )
  intent = client.upsert_intent_segment(
    session_dir,
    {
      "start_step": 0,
      "end_step": 2,
      "text": "杀怪",
    },
  )

  session = load_recording_session(session_dir)
  assert task["task_id"] == "task_000001"
  assert intent["intent_id"] == "intent_000001"
  assert session["task_segments"][0]["user_instruction"] == "进图杀怪"
  assert session["intent_segments"][0]["text"] == "杀怪"


def test_recording_client_rejects_overlapping_task_segments(tmp_path):
  session_dir = _write_session(tmp_path)
  client.upsert_task_segment(
    session_dir,
    {"start_step": 0, "end_step": 2, "user_instruction": "任务A", "status": "achieved"},
  )

  with pytest.raises(ValueError, match="cannot overlap"):
    client.upsert_task_segment(
      session_dir,
      {"start_step": 1, "end_step": 3, "user_instruction": "任务B", "status": "achieved"},
    )


def _write_session(tmp_path):
  session_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(session_dir, overwrite=True) as writer:
    for index in range(3):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(timestamp_s=index * 0.13, cursor_x=index, cursor_y=index),
        timestamp_ms=index * 130,
      )
  return session_dir
