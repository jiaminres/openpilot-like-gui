import json

import numpy as np

import scripts.evaluate_gui_action_checkpoint as eval_script
from guipilot.capture import rgb_frames_to_yuv420_history_clips
from guipilot.eval import evaluate_gui_action_jsonl
from guipilot.inference.runtime_models import ScriptedRuntimeModel
from guipilot.models import build_tiny_gui_vla_model
from guipilot.models.gui_tokens import gui_token_id
from guipilot.training import TrainerState, save_training_checkpoint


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


def test_evaluate_gui_action_checkpoint_script_json(tmp_path, capsys):
  recording_dir = tmp_path / "recording"
  checkpoint_path = tmp_path / "checkpoint.pt"
  report_path = tmp_path / "eval_report.json"
  dataset_path = _write_gui_action_jsonl(
    recording_dir,
    frames=[np.zeros((64, 128, 3), dtype=np.uint8), np.full((64, 128, 3), 32, dtype=np.uint8)],
  )
  save_training_checkpoint(checkpoint_path, build_tiny_gui_vla_model(), optimizer=None, state=TrainerState(step=0))

  result = eval_script.main(
    [
      "--gui-action-jsonl",
      str(dataset_path),
      "--checkpoint",
      str(checkpoint_path),
      "--output-json",
      str(report_path),
      "--json",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  written = json.loads(report_path.read_text(encoding="utf-8"))
  assert payload["ok"] is True
  assert payload["schema"] == "guipilot.gui_action_eval"
  assert payload["model"] == "tiny-vla"
  assert payload["sample_count"] == 1
  assert payload["gate"]["passed"] is True
  assert written["checkpoint"] == str(checkpoint_path)
  assert 0.0 <= payload["token_exact_accuracy"] <= 1.0
  assert payload["model_call_count"] >= 3
  assert payload["samples"][0]["target_offsets"] == [11, 27, 4399, 19, 21, 28, 12]


def test_evaluate_gui_action_checkpoint_fail_on_threshold_returns_2(tmp_path, capsys):
  recording_dir = tmp_path / "recording"
  checkpoint_path = tmp_path / "checkpoint.pt"
  dataset_path = _write_gui_action_jsonl(
    recording_dir,
    frames=[np.zeros((64, 128, 3), dtype=np.uint8), np.full((64, 128, 3), 32, dtype=np.uint8)],
  )
  save_training_checkpoint(checkpoint_path, build_tiny_gui_vla_model(), optimizer=None, state=TrainerState(step=0))

  result = eval_script.main(
    [
      "--gui-action-jsonl",
      str(dataset_path),
      "--checkpoint",
      str(checkpoint_path),
      "--min-samples",
      "2",
      "--fail-on-threshold",
      "--json",
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 2
  assert payload["gate"]["passed"] is False
  assert any("sample_count 1 < required 2" in failure for failure in payload["gate"]["failures"])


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
