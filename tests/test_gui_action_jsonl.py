import json

import pytest

from guipilot.data import load_gui_action_jsonl, load_gui_action_text_pair_samples_jsonl
from guipilot.capture import QWEN_NATIVE_IMAGE_TOKEN_ID
from guipilot.models.gui_tokens import gui_token_id


def test_load_gui_action_jsonl_records_and_text_pair_conversion(tmp_path):
  target_action = [
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
    gui_token_id(19),
    gui_token_id(21),
    gui_token_id(28),
    gui_token_id(12),
  ]
  path = tmp_path / "gui_actions.jsonl"
  path.write_text(
    json.dumps(
      {
        "task_ids": [101, 102],
        "visual_memory": [
          {"dt_ms": 48, "frame_index": 7, "path": "frames/frame_0007.npy"},
          {"dt_ms": 100, "path": "frames/frame_0008.npy"},
        ],
        "action_history_ids": target_action,
        "target_action_ids": target_action,
        "metadata": {"task": "click"},
      }
    )
    + "\n",
    encoding="utf-8",
  )

  records = load_gui_action_jsonl(path)
  text_pairs = load_gui_action_text_pair_samples_jsonl(path)

  assert len(records) == 1
  assert records[0].line_number == 1
  assert records[0].metadata == {"task": "click"}
  assert records[0].sample.prompt.visual_memory_pad_positions == (9, 14)
  assert records[0].sample.prompt.frame_indices == (7, 1)
  assert records[0].sample.prompt.dt_bucket_indices == (4, 6)
  assert records[0].sample.visual_memory_paths == ("frames/frame_0007.npy", "frames/frame_0008.npy")
  assert text_pairs[0].context_ids == records[0].sample.prompt.token_ids
  assert text_pairs[0].target_ids == tuple(target_action)


def test_load_gui_action_jsonl_parses_native_current_image_metadata(tmp_path):
  target_action = [
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
    gui_token_id(19),
    gui_token_id(21),
    gui_token_id(28),
    gui_token_id(12),
  ]
  path = tmp_path / "gui_actions.jsonl"
  path.write_text(
    json.dumps(
      {
        "task_ids": [101],
        "current_image_ids": [QWEN_NATIVE_IMAGE_TOKEN_ID],
        "include_current_image_block": True,
        "native_current_image": {
          "path": "native_current_images/sample_000000.npz",
          "image_token_id": QWEN_NATIVE_IMAGE_TOKEN_ID,
          "image_token_count": 1,
          "pixel_values_shape": [4, 1536],
          "image_grid_thw": [1, 2, 2],
        },
        "target_action_ids": target_action,
      }
    )
    + "\n",
    encoding="utf-8",
  )

  records = load_gui_action_jsonl(path)

  assert records[0].sample.native_current_image_path == "native_current_images/sample_000000.npz"
  assert records[0].sample.native_image_token_id == QWEN_NATIVE_IMAGE_TOKEN_ID
  assert records[0].sample.prompt.token_ids.count(QWEN_NATIVE_IMAGE_TOKEN_ID) == 1


def test_load_gui_action_jsonl_rejects_empty_files(tmp_path):
  path = tmp_path / "empty.jsonl"
  path.write_text("\n", encoding="utf-8")

  with pytest.raises(ValueError, match="contains no GUI action records"):
    load_gui_action_jsonl(path)


def test_load_gui_action_jsonl_reports_line_numbers(tmp_path):
  path = tmp_path / "bad.jsonl"
  path.write_text(
    json.dumps(
      {
        "task_ids": [101],
        "target_action_ids": [gui_token_id(11), gui_token_id(27), gui_token_id(4399)],
      }
    )
    + "\n",
    encoding="utf-8",
  )

  with pytest.raises(ValueError, match="bad.jsonl:1"):
    load_gui_action_jsonl(path)


def test_load_gui_action_jsonl_requires_expected_fields(tmp_path):
  path = tmp_path / "missing.jsonl"
  path.write_text(json.dumps({"task_ids": [101]}) + "\n", encoding="utf-8")

  with pytest.raises(ValueError, match="missing target_action_ids"):
    load_gui_action_jsonl(path)
