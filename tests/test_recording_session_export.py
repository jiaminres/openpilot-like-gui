import json

import numpy as np

from guipilot.actions import parse_gui_action_tokens
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, load_recording_session
from guipilot.data import (
  GuiActionBatchCycler,
  export_recording_session_gui_action_jsonl,
  input_state_target_action_token_ids,
  iter_recording_session_action_records,
  load_gui_action_jsonl,
)
from guipilot.data import export_cli as export_script


def test_export_recording_session_gui_action_jsonl_builds_training_records(tmp_path):
  session_dir = _write_session(tmp_path)
  output_jsonl = session_dir / "gui_actions.jsonl"

  count = export_recording_session_gui_action_jsonl(session_dir, output_jsonl, task_token_ids=(101, 102))

  records = load_gui_action_jsonl(output_jsonl)
  first_parse = parse_gui_action_tokens(records[0].sample.target_action_ids, strict=True)
  assert count == 2
  assert len(records) == 2
  assert records[0].sample.prompt.task_range[1] - records[0].sample.prompt.task_range[0] == 2
  assert records[0].metadata["step_index"] == 0
  assert records[0].metadata["target_step_index"] == 1
  assert records[0].metadata["frame_path"] == "frames/frame_000000.png"
  assert records[0].metadata["target_input_state"]["keys_down"] == ["KEY_A"]
  assert records[0].sample.native_current_image_path == "frames/frame_000000.png"
  assert records[0].sample.prompt.token_ids.count(records[0].sample.native_image_token_id) == 1
  assert first_parse.steps[0].mode == "absolute_pointer"
  assert first_parse.steps[0].key_down_ids == (0,)
  assert first_parse.steps[0].mouse_buttons_down == ("left",)
  assert records[1].sample.prompt.action_history_range[1] > records[1].sample.prompt.action_history_range[0]
  cycler = GuiActionBatchCycler.from_samples([record.sample for record in records], root=session_dir)
  batch = cycler.batch_for_step(0)
  assert batch.input_ids.shape[0] == 1
  assert batch.target_lengths[0] == len(records[0].sample.target_action_ids)
  assert batch.pixel_values is not None
  assert batch.pixel_values.shape[1] == 1536
  assert batch.image_grid_thw is not None
  assert batch.image_grid_thw.tolist() == [[1, 2, 2]]
  assert batch.mm_token_type_ids is not None
  assert int((batch.mm_token_type_ids == 1).sum().item()) == 1


def test_export_recording_session_actions_script_outputs_json(tmp_path, capsys):
  session_dir = _write_session(tmp_path)
  output_jsonl = tmp_path / "actions.jsonl"

  result = export_script.main(
    [
      "--session-dir",
      str(session_dir),
      "--output-jsonl",
      str(output_jsonl),
      "--task-token-id",
      "101",
      "--no-action-history",
      "--no-native-current-image",
      "--json",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  records = load_gui_action_jsonl(output_jsonl)
  assert result == 0
  assert payload["ok"] is True
  assert payload["record_count"] == 2
  assert payload["include_native_current_image"] is False
  assert len(records) == 2
  assert records[1].sample.prompt.action_history_range[1] == records[1].sample.prompt.action_history_range[0]
  assert records[0].sample.native_current_image_path == ""


def test_input_state_target_action_token_ids_can_emit_relative_mouse():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": ["KEY_H"],
      "mouse_buttons_down": ["MOUSE_LEFT"],
      "cursor": {
        "x": 728,
        "y": 678,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    },
    current_input_state={
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      }
    },
    dt_ms=50,
    action_space="relative_mouse",
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert parsed.steps[0].mode == "relative_mouse"
  assert parsed.steps[0].dx_units == 19
  assert parsed.steps[0].dy_units == -15
  assert parsed.steps[0].key_down_ids == (7,)
  assert parsed.steps[0].mouse_buttons_down == ("left",)


def test_input_state_target_action_token_ids_omits_mouse_position_for_keyboard_only_step():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": ["KEY_H"],
      "mouse_buttons_down": [],
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    },
    current_input_state={
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      }
    },
    dt_ms=50,
    action_space="absolute_pointer",
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert parsed.steps[0].mode is None
  assert parsed.steps[0].abs_x_bin is None
  assert parsed.steps[0].abs_y_bin is None
  assert parsed.steps[0].key_down_ids == (7,)
  assert parsed.steps[0].mouse_buttons_down == ()


def test_input_state_target_action_token_ids_keeps_mouse_position_when_button_held():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": [],
      "mouse_buttons_down": ["MOUSE_LEFT"],
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    },
    current_input_state={
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      }
    },
    dt_ms=50,
    action_space="absolute_pointer",
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert parsed.steps[0].mode == "absolute_pointer"
  assert parsed.steps[0].abs_x_bin is not None
  assert parsed.steps[0].abs_y_bin is not None
  assert parsed.steps[0].mouse_buttons_down == ("left",)


def test_input_state_target_action_token_ids_emits_wheel_only_step():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": [],
      "mouse_buttons_down": [],
      "cursor": {"x": 700, "y": 700, "reference_width": 1500, "reference_height": 1500},
      "wheel_delta": {"dx": -2, "dy": 5},
    },
    current_input_state={
      "cursor": {"x": 700, "y": 700, "reference_width": 1500, "reference_height": 1500},
    },
    dt_ms=50,
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert len(parsed.steps) == 1
  assert parsed.steps[0].mode == "wheel"
  assert parsed.steps[0].wheel_x == -2
  assert parsed.steps[0].wheel_y == 5


def test_input_state_target_action_token_ids_splits_long_hold_before_release():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": [],
      "mouse_buttons_down": [],
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    },
    current_input_state={
      "keys_down": ["KEY_H"],
      "mouse_buttons_down": [],
      "cursor": {
        "x": 700,
        "y": 700,
        "reference_width": 1500,
        "reference_height": 1500,
      },
    },
    dt_ms=8_000,
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert [step.dt_ms for step in parsed.steps] == [3_000, 3_000, 2_000]
  assert [step.key_down_ids for step in parsed.steps] == [(7,), (7,), ()]


def test_input_state_target_action_token_ids_splits_large_wheel_delta_and_preserves_held_state():
  target_ids = input_state_target_action_token_ids(
    {
      "keys_down": ["KEY_H"],
      "mouse_buttons_down": ["MOUSE_LEFT"],
      "cursor": {"x": 720, "y": 700, "reference_width": 1500, "reference_height": 1500},
      "wheel_delta": {"dx": 70, "dy": -33},
    },
    current_input_state={
      "cursor": {"x": 700, "y": 700, "reference_width": 1500, "reference_height": 1500},
    },
    dt_ms=50,
  )

  parsed = parse_gui_action_tokens(target_ids, strict=True)

  assert [step.mode for step in parsed.steps] == ["absolute_pointer", "wheel", "wheel", "wheel"]
  assert [(step.wheel_x, step.wheel_y) for step in parsed.steps[1:]] == [(32, -32), (32, -1), (6, 0)]
  assert all(step.key_down_ids == (7,) for step in parsed.steps)
  assert all(step.mouse_buttons_down == ("left",) for step in parsed.steps)


def test_export_uses_session_relative_action_space(tmp_path):
  session_dir = _write_session(tmp_path)
  session = load_recording_session(session_dir)
  session["training"] = {"action_space": "relative_mouse"}
  session_path = session_dir / "session.json"
  session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  output_jsonl = session_dir / "gui_actions.jsonl"

  export_recording_session_gui_action_jsonl(session_dir, output_jsonl, task_token_ids=(101, 102))

  records = load_gui_action_jsonl(output_jsonl)
  parsed = parse_gui_action_tokens(records[0].sample.target_action_ids, strict=True)
  assert records[0].metadata["training_action_space"] == "relative_mouse"
  assert parsed.steps[0].mode == "relative_mouse"
  assert parsed.steps[0].dx_units == 511
  assert parsed.steps[0].dy_units == 511


def test_export_includes_training_validity_loss_mask(tmp_path):
  session_dir = _write_session(tmp_path)
  session = load_recording_session(session_dir)
  session["training_segments"] = [
    {
      "training_segment_id": "trainseg_000001",
      "start_step": 0,
      "end_step": 2,
      "mode": "exclude",
      "reason": "bad_window",
      "notes": "",
    }
  ]
  session["frame_training_overrides"] = {"1": {"mode": "include", "reason": "manual_keep", "notes": ""}}
  (session_dir / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  output_jsonl = session_dir / "gui_actions.jsonl"

  export_recording_session_gui_action_jsonl(session_dir, output_jsonl, task_token_ids=(101,))

  records = load_gui_action_jsonl(output_jsonl)
  assert records[0].metadata["exclude_from_loss"] is True
  assert records[0].metadata["keep_in_context"] is True
  assert records[0].metadata["training_validity"]["source"] == "segment"
  assert records[1].metadata["exclude_from_loss"] is False
  assert records[1].metadata["training_validity"]["source"] == "frame_override"


def test_iter_records_uses_only_frame_intent_overrides(tmp_path):
  session_dir = _write_four_step_session(tmp_path)
  session = load_recording_session(session_dir)
  session["intent_segments"] = [
    {
      "intent_id": "intent_000001",
      "start_step": 0,
      "end_step": 3,
      "text": "刷怪",
    }
  ]
  session["frame_intent_overrides"] = {
    "1": {"mode": "text", "text": "拾取金币"},
    "2": {"mode": "empty"},
  }
  (session_dir / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

  records = list(iter_recording_session_action_records(session_dir, include_native_current_image=False))

  assert records[0].metadata["assistant_intent"] is None
  assert records[1].metadata["assistant_intent"] == {
    "mode": "text",
    "source": "frame_override",
    "text": "拾取金币",
  }
  assert records[1].metadata["frame_intent_override"]["source"] == "frame_override"
  assert records[2].metadata["assistant_intent"] is None
  assert records[2].metadata["frame_intent_override"]["mode"] == "empty"
  assert "intent_segment" not in records[2].metadata


def _write_session(tmp_path):
  session_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(
    session_dir,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.start_task("进图刷怪")
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20), timestamp_ms=0)
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.13,
        cursor_x=18,
        cursor_y=24,
        keys_down=("gui_key_000",),
        mouse_buttons_down=("left",),
      ),
      timestamp_ms=130,
    )
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(timestamp_s=0.26, cursor_x=20, cursor_y=25),
      timestamp_ms=260,
    )
    writer.finish_task(status="achieved")
  return session_dir


def _write_four_step_session(tmp_path):
  session_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(
    session_dir,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20), timestamp_ms=0)
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.13, cursor_x=18, cursor_y=24), timestamp_ms=130)
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.26, cursor_x=20, cursor_y=25), timestamp_ms=260)
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.39, cursor_x=22, cursor_y=27), timestamp_ms=390)
  return session_dir
