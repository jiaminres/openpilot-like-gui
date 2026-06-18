import json

import scripts.run_gui_agent_smoke as smoke
from guipilot.inference.runtime_models import RuntimeModelHandle, ScriptedRuntimeModel
from guipilot.models.gui_tokens import INTENTION_BEGIN_OFFSET, INTENTION_END_OFFSET


def test_run_gui_agent_smoke_json(capsys):
  result = smoke.main(["--json", "--steps", "2", "--width", "16", "--height", "8", "--max-mouse-delta", "4"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["executor"] == "dry-run"
  assert payload["model"] == "scripted"
  assert payload["model_call_count"] == 14
  assert payload["last_history_shape"] == [1, 2, 12, 4, 8]
  assert payload["last_frame_indices"] == [[0, 1]]
  assert payload["last_dt_buckets"] == [[4, 4]]
  assert len(payload["steps"]) == 2
  assert payload["steps"][0]["history_clips_shape"] == [1, 2, 12, 4, 8]
  assert payload["steps"][0]["events"] == ["MOVE dx=4 dy=0 duration=50ms"]
  assert payload["steps"][0]["action_history_before"] == 0
  assert payload["steps"][0]["action_history_after"] == 13
  assert payload["steps"][1]["action_history_before"] == 13
  assert payload["steps"][1]["action_history_after"] == 26


def test_run_gui_agent_smoke_text(capsys):
  result = smoke.main(["--steps", "2", "--width", "16", "--height", "8", "--max-mouse-delta", "4"])

  output = capsys.readouterr().out
  assert result == 0
  assert "GUI agent runtime smoke" in output
  assert "executor=dry-run" in output
  assert "model=scripted" in output
  assert "model_call_count=14" in output
  assert "action_history=0->13" in output
  assert "action_history=13->26" in output
  assert "gui_agent_runtime_smoke=ok" in output


def test_run_gui_agent_smoke_tiny_vla_json(capsys):
  result = smoke.main(["--json", "--model", "tiny-vla", "--steps", "1", "--width", "128", "--height", "64"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["model"] == "tiny-vla"
  assert payload["model_call_count"] >= 3
  assert payload["last_history_shape"] == [1, 2, 12, 32, 64]
  assert payload["last_frame_indices"] == [[0, 0]]
  assert payload["last_dt_buckets"] == [[4, 4]]
  assert payload["steps"][0]["token_offsets"][:3] == [INTENTION_BEGIN_OFFSET, INTENTION_END_OFFSET, 11]
  assert payload["steps"][0]["token_offsets"][-1] == 12


def test_run_gui_agent_smoke_qwen_layerwise_option(monkeypatch, capsys):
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

  monkeypatch.setattr(smoke, "build_runtime_model", fake_build_runtime_model)

  result = smoke.main(["--json", "--model", "qwen-layerwise", "--steps", "1", "--width", "1344", "--height", "768"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert captured["name"] == "qwen-layerwise"
  assert captured["qwen_window_size"] == 6
  assert payload["model"] == "qwen-layerwise"
  assert payload["last_history_shape"] == [1, 2, 12, 384, 672]
