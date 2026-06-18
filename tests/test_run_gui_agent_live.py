import json

import pytest

import scripts.run_gui_agent_live as live
from guipilot.deployment import EVAL_REPORT_SCHEMA
from guipilot.inference.runtime_models import RuntimeModelHandle, ScriptedRuntimeModel
from guipilot.models.gui_tokens import INTENTION_BEGIN_OFFSET, INTENTION_END_OFFSET


def test_run_gui_agent_live_synthetic_json(capsys):
  result = live.main(["--source", "synthetic", "--json", "--steps", "2", "--width", "16", "--height", "8"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["source"] == "synthetic"
  assert payload["executor"] == "dry-run"
  assert payload["model"] == "scripted"
  assert payload["target_size"] == [16, 8]
  assert payload["region_bbox"] is None
  assert payload["model_call_count"] == 14
  assert payload["last_history_shape"] == [1, 2, 12, 4, 8]
  assert payload["last_frame_indices"] == [[0, 1]]
  assert len(payload["steps"]) == 2
  assert payload["steps"][0]["frame_shape"] == [8, 16, 3]
  assert payload["steps"][0]["events"] == ["MOVE dx=4 dy=0 duration=50ms"]
  assert payload["steps"][0]["action_history_before"] == 0
  assert payload["steps"][1]["action_history_before"] == 13


def test_run_gui_agent_live_synthetic_text(capsys):
  result = live.main(["--source", "synthetic", "--steps", "1", "--width", "16", "--height", "8"])

  output = capsys.readouterr().out
  assert result == 0
  assert "GUI agent live loop" in output
  assert "source=synthetic executor=dry-run model=scripted target_size=(16, 8)" in output
  assert "gui_agent_live=ok" in output


def test_run_gui_agent_live_requires_complete_region_args():
  with pytest.raises(ValueError, match="must be provided together"):
    live.main(["--source", "synthetic", "--left", "0", "--top", "0"])


def test_run_gui_agent_live_tiny_vla_synthetic_json(capsys):
  result = live.main(
    ["--source", "synthetic", "--json", "--model", "tiny-vla", "--steps", "1", "--width", "128", "--height", "64"]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["model"] == "tiny-vla"
  assert payload["model_call_count"] >= 3
  assert payload["last_history_shape"] == [1, 2, 12, 32, 64]
  assert payload["steps"][0]["frame_shape"] == [64, 128, 3]
  assert payload["steps"][0]["token_offsets"][:3] == [INTENTION_BEGIN_OFFSET, INTENTION_END_OFFSET, 11]
  assert payload["steps"][0]["token_offsets"][-1] == 12


def test_run_gui_agent_live_tiny_vla_requires_matching_size():
  with pytest.raises(ValueError, match="tiny-vla expects RGB size 128x64"):
    live.main(["--source", "synthetic", "--model", "tiny-vla", "--steps", "1", "--width", "16", "--height", "8"])


def test_run_gui_agent_live_qwen_layerwise_synthetic_option(monkeypatch, capsys):
  captured = {}

  def fake_build_runtime_model(*args, **kwargs):
    captured["name"] = args[0]
    captured.update(kwargs)
    return RuntimeModelHandle(
      name="qwen-layerwise",
      model=ScriptedRuntimeModel([4399, 19, 21, 28, 12]),
      device="cpu",
      expected_rgb_width=1344,
      expected_rgb_height=768,
    )

  monkeypatch.setattr(live, "build_runtime_model", fake_build_runtime_model)

  result = live.main(
    ["--source", "synthetic", "--json", "--model", "qwen-layerwise", "--steps", "1", "--width", "1344", "--height", "768"]
  )

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert captured["name"] == "qwen-layerwise"
  assert captured["qwen_window_size"] == 6
  assert payload["model"] == "qwen-layerwise"
  assert payload["steps"][0]["history_clips_shape"] == [1, 2, 12, 384, 672]


def test_run_gui_agent_live_native_requires_eval_report_before_arming():
  with pytest.raises(RuntimeError, match="native live execution requires --eval-report"):
    live.main(
      [
        "--executor",
        "native",
        "--allow-real-input",
        "--real-input-arming-phrase",
        "I_UNDERSTAND_THIS_SENDS_REAL_INPUT",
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
