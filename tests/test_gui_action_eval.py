import json

import numpy as np

from guipilot.capture import rgb_frames_to_yuv420_history_clips
from guipilot.eval import evaluate_gui_action_jsonl
from guipilot.inference.runtime_models import ScriptedRuntimeModel
from guipilot.models.gui_tokens import gui_token_id


def test_evaluate_gui_action_jsonl_reports_exact_match(tmp_path):
  output_dir = tmp_path / "recording"
  dataset_path = _write_gui_action_jsonl(output_dir, frames=[np.zeros((8, 16, 3), dtype=np.uint8)])

  report = evaluate_gui_action_jsonl(
    ScriptedRuntimeModel([4399, 19, 21]),
    dataset_path,
    device="cpu",
  )

  assert report.sample_count == 1
  assert report.token_exact_count == 1
  assert report.control_exact_count == 1
  assert report.token_exact_accuracy == 1.0
  assert report.control_exact_accuracy == 1.0
  assert report.results[0].target_offsets == tuple(report.results[0].predicted_offsets)


def test_evaluate_gui_action_jsonl_reports_mismatch(tmp_path):
  output_dir = tmp_path / "recording"
  dataset_path = _write_gui_action_jsonl(output_dir, frames=[np.zeros((8, 16, 3), dtype=np.uint8)])

  report = evaluate_gui_action_jsonl(
    ScriptedRuntimeModel([4399, 20, 21]),
    dataset_path,
    device="cpu",
  )

  assert report.sample_count == 1
  assert report.token_exact_count == 0
  assert report.control_exact_count == 0
  assert report.token_exact_accuracy == 0.0


def _noop_action_ids():
  return [
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
    gui_token_id(19),
    gui_token_id(21),
    gui_token_id(28),
    gui_token_id(12),
  ]


def _write_gui_action_jsonl(output_dir, *, frames) -> object:
  output_dir.mkdir(parents=True, exist_ok=True)
  clips_dir = output_dir / "clips"
  clips_dir.mkdir(parents=True, exist_ok=True)

  visual_memory = []
  for index, clip in enumerate(rgb_frames_to_yuv420_history_clips(frames)):
    relative_path = f"clips/sample_000000_slot_{index:04d}.npy"
    np.save(output_dir / relative_path, clip)
    visual_memory.append({"dt_ms": 50, "frame_index": index, "path": relative_path})

  dataset_path = output_dir / "gui_actions.jsonl"
  dataset_path.write_text(
    json.dumps(
      {
        "task_ids": [101],
        "visual_memory": visual_memory,
        "target_action_ids": list(_noop_action_ids()),
      },
      ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
  )
  return dataset_path
