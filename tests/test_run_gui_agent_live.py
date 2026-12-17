import json

import pytest

from guipilot.deployment import EVAL_REPORT_SCHEMA
from guipilot.inference import cli as live
from guipilot.inference.runtime_models import RuntimeModelHandle, ScriptedRuntimeModel
from guipilot.models.gui_tokens import GuiTokenSchema


def test_live_observation_timing_starts_after_nonzero_capture_latency():
  clock = [10.0]

  class TimedScreenSource:
    def frame(self):
      clock[0] += 0.075
      return "captured-frame"

  frame, observation_started_at = live._capture_observation(
    TimedScreenSource(),
    step_index=0,
    now=lambda: clock[0],
  )

  assert frame == "captured-frame"
  assert observation_started_at == pytest.approx(10.075)


def test_run_gui_agent_live_synthetic_json(capsys):
  result = live.main(["--source", "synthetic", "--model", "scripted", "--task", "test", "--json", "--steps", "2", "--width", "16", "--height", "8"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["source"] == "synthetic"
  assert payload["executor"] == "dry-run"
  assert payload["model"] == "scripted"
  assert payload["target_size"] == [16, 8]
  assert payload["region_bbox"] is None
  assert payload["model_call_count"] == 8  # each plan now explicitly chooses EOS
  assert payload["last_history_shape"] == [1, 1, 6, 4, 8]
  assert payload["last_frame_indices"] == [[0]]  # encoded action-source A, not closure B
  assert payload["last_pixel_values_shape"] is not None
  assert len(payload["steps"]) == 2
  assert payload["steps"][0]["frame_shape"] == [8, 16, 3]
  assert payload["steps"][0]["events"] == []
  assert payload["steps"][0]["action_history_before"] == 0
  assert payload["steps"][1]["action_history_before"] == 3


def test_run_gui_agent_live_synthetic_text(capsys):
  result = live.main(["--source", "synthetic", "--model", "scripted", "--task", "test", "--steps", "1", "--width", "16", "--height", "8"])

  output = capsys.readouterr().out
  assert result == 0
  assert "GUI agent live loop" in output
  assert "source=synthetic executor=dry-run model=scripted target_size=(16, 8)" in output
  assert "gui_agent_live=ok" in output


def test_run_gui_agent_live_requires_complete_region_args():
  with pytest.raises(ValueError, match="must be provided together"):
    live.main(["--source", "synthetic", "--model", "scripted", "--task", "test", "--left", "0", "--top", "0"])


def test_run_gui_agent_live_requires_real_task_text():
  with pytest.raises(ValueError, match="task cannot be empty"):
    live.main(["--source", "synthetic", "--model", "scripted"])


def test_logical_capture_region_is_scaled_once_to_physical_pixels():
  args = live.build_arg_parser().parse_args(
    [
      "--task",
      "test",
      "--left",
      "10",
      "--top",
      "20",
      "--capture-width",
      "100",
      "--capture-height",
      "50",
      "--region-coordinates",
      "logical",
      "--dpi-scale",
      "1.5",
    ]
  )
  assert live._region_from_args(args).bbox == (15, 30, 165, 105)


def test_run_gui_agent_live_gui_vla_synthetic_option(monkeypatch, capsys):
  captured = {}

  def fake_build_runtime_model(*args, **kwargs):
    captured["name"] = args[0]
    captured.update(kwargs)
    return RuntimeModelHandle(
      name="gui-vla",
      model=ScriptedRuntimeModel([4, 4373, 5], adaptive_plan_steps=1),
      device="cpu",
      expected_rgb_width=1344,
      expected_rgb_height=768,
    )

  monkeypatch.setattr(live, "build_runtime_model", fake_build_runtime_model)
  monkeypatch.setattr(live, "load_runtime_tokenizer", lambda *_args, **_kwargs: live._ScriptedTokenizer())

  result = live.main(
    ["--source", "synthetic", "--task", "test", "--json", "--model", "gui-vla", "--steps", "1", "--width", "1344", "--height", "768"]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert captured["name"] == "gui-vla"
  assert captured["qwen_resident_chunk_layers"] == 6
  assert payload["model"] == "gui-vla"
  assert payload["steps"][0]["history_clips_shape"] == []
  assert payload["steps"][0]["visual_memory_count"] == 0


def test_run_gui_agent_live_native_requires_eval_report_before_arming():
  with pytest.raises(RuntimeError, match="native live execution requires --eval-report"):
    live.main(
      [
        "--executor",
        "native",
        "--model",
        "gui-vla",
        "--task",
        "test",
        "--allow-real-input",
        "--real-input-arming-phrase",
        "I_UNDERSTAND_THIS_SENDS_REAL_INPUT",
        "--left",
        "0",
        "--top",
        "0",
        "--capture-width",
        "1344",
        "--capture-height",
        "768",
        "--target-hwnd",
        "1",
      ]
    )


def test_run_gui_agent_live_dry_run_validates_eval_report(tmp_path, capsys):
  report_path = tmp_path / "eval.json"
  report_path.write_text(
    json.dumps(
      {
        "schema": EVAL_REPORT_SCHEMA,
        "version": 1,
        "ok": True,
        "model": "scripted",
        "checkpoint": None,
        "sample_count": 1,
        "token_exact_accuracy": 1.0,
        "control_exact_accuracy": 1.0,
      }
    ),
    encoding="utf-8",
  )

  result = live.main(
    [
      "--source",
      "synthetic",
      "--model",
      "scripted",
      "--task",
      "test",
      "--json",
      "--steps",
      "1",
      "--width",
      "16",
      "--height",
      "8",
      "--eval-report",
      str(report_path),
    ]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["eval_gate"]["passed"] is True


def test_run_gui_agent_live_rejects_failing_eval_report(tmp_path):
  report_path = tmp_path / "eval.json"
  report_path.write_text(
    json.dumps(
      {
        "schema": EVAL_REPORT_SCHEMA,
        "version": 1,
        "ok": True,
        "model": "scripted",
        "checkpoint": None,
        "sample_count": 1,
        "token_exact_accuracy": 1.0,
        "control_exact_accuracy": 0.0,
      }
    ),
    encoding="utf-8",
  )

  with pytest.raises(RuntimeError, match="eval report gate failed"):
    live.main(
      [
        "--source",
        "synthetic",
        "--model",
        "scripted",
        "--task",
        "test",
        "--steps",
        "1",
        "--width",
        "16",
        "--height",
        "8",
        "--eval-report",
        str(report_path),
      ]
    )


def test_runtime_token_schema_loads_artifact_metadata_and_rejects_remap(tmp_path):
  canonical = GuiTokenSchema().to_dict()
  (tmp_path / "config.json").write_text(
    json.dumps({"guipilot_training": {"token_schema": canonical}}),
    encoding="utf-8",
  )
  assert live.load_runtime_token_schema(tmp_path) == GuiTokenSchema()

  remapped = dict(canonical)
  remapped["base_token_id"] += 1
  remapped["final_vocab_size"] += 1
  remapped["memory_pad_id"] += 1
  (tmp_path / "config.json").write_text(
    json.dumps({"guipilot_training": {"token_schema": remapped}}),
    encoding="utf-8",
  )
  with pytest.raises(RuntimeError, match="token remap"):
    live.load_runtime_token_schema(tmp_path)
