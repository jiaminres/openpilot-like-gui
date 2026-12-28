import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from tests.mission_stub import StubTokenizer, ScriptedRuntimeModel
from tests.test_execution_client import armed_config
from guipilot.inference import cli as live
from guipilot.inference.runtime_models import RuntimeModelHandle
from guipilot.models.gui_tokens import GuiTokenSchema


def test_live_observation_timing_starts_after_nonzero_capture_latency():
  clock = [10.0]

  class TimedScreenSource:
    def frame(self):
      clock[0] += 0.075
      return "captured-frame"

  frame, observation_started_at = live._capture_observation(
    TimedScreenSource(),
    now=lambda: clock[0],
  )

  assert frame == "captured-frame"
  assert observation_started_at == pytest.approx(10.075)


@pytest.fixture
def live_args(tmp_path, monkeypatch):
  """Exercise real argument handling without touching any desktop devices."""
  armed_config(tmp_path)
  window = SimpleNamespace(identity=SimpleNamespace(bbox=(0, 0, 1344, 768)), assert_safe=Mock())
  output = DryRunKeyboardMouseExecutor()
  output.assert_safe_target = Mock()
  output.create_window_watchdog = Mock(return_value=None)
  monkeypatch.setattr(live, "configure_windows_dpi_awareness", lambda: True)
  monkeypatch.setattr(live.WindowGuard, "bind", lambda hwnd: window)
  monkeypatch.setattr(live, "build_keyboard_mouse_executor", lambda *a, **kw: output)
  monkeypatch.setattr(live, "build_frame_source", lambda args: SimpleNamespace(
      frame=lambda: np.zeros((args.height, args.width, 3), dtype=np.uint8)))
  monkeypatch.setattr(live, "load_runtime_tokenizer", lambda *a, **kw: StubTokenizer())
  monkeypatch.setattr(live, "build_runtime_model", lambda *a, **kw: RuntimeModelHandle(
      name="gui-vla", model=ScriptedRuntimeModel(), device="cpu"))
  return ["--executor", "native", "--task", "test", "--model-path", str(tmp_path),
          "--target-hwnd", "123",
          "--allow-real-input", "--real-input-arming-phrase", live.REAL_INPUT_ARMING_PHRASE,
          "--left", "0", "--top", "0", "--capture-width", "1344", "--capture-height", "768",
          "--width", "16", "--height", "8"]


def test_live_loop_json_and_history(live_args, capsys):
  result = live.main([*live_args, "--json", "--steps", "2"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert payload["ok"] is True
  assert payload["source"] == "screen"
  assert payload["executor"] == "native"
  assert payload["model"] == "gui-vla"
  assert "eval_gate" not in payload
  assert payload["target_size"] == [16, 8]
  assert payload["region_bbox"] == [0, 0, 1344, 768]
  assert payload["model_call_count"] == 8  # each plan now explicitly chooses EOS
  assert payload["last_history_shape"] == [1, 1, 6, 4, 8]
  assert payload["last_frame_indices"] == [[0]]  # encoded action-source A, not closure B
  assert payload["last_pixel_values_shape"] is not None
  assert len(payload["steps"]) == 2
  assert payload["steps"][0]["frame_shape"] == [8, 16, 3]
  assert payload["steps"][0]["events"] == []
  assert payload["steps"][0]["action_history_before"] == 0
  assert payload["steps"][1]["action_history_before"] == 3


def test_live_loop_text(live_args, capsys):
  result = live.main([*live_args, "--steps", "1"])

  output = capsys.readouterr().out
  assert result == 0
  assert "GUI agent live loop" in output
  assert "source=screen executor=native model=gui-vla target_size=(16, 8)" in output
  assert "gui_agent_live=ok" in output


def test_run_gui_agent_live_requires_complete_region_args():
  with pytest.raises(ValueError, match="must be provided together"):
    live.main(["--executor", "native", "--task", "test", "--left", "0", "--top", "0"])


def test_run_gui_agent_live_requires_real_task_text():
  with pytest.raises(ValueError, match="task cannot be empty"):
    live.main(["--executor", "native"])


def test_logical_capture_region_is_scaled_once_to_physical_pixels():
  args = live.build_arg_parser().parse_args(
    [
      "--executor", "native",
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


def test_live_loop_uses_configured_gui_vla_dimensions(live_args, monkeypatch, capsys):
  captured = {}

  def fake_build_runtime_model(*args, **kwargs):
    captured["name"] = args[0]
    captured.update(kwargs)
    return RuntimeModelHandle(
      name="gui-vla",
      model=ScriptedRuntimeModel(),
      device="cpu",
      expected_rgb_width=1344,
      expected_rgb_height=768,
    )

  monkeypatch.setattr(live, "build_runtime_model", fake_build_runtime_model)
  result = live.main([*live_args, "--json", "--steps", "1", "--width", "1344", "--height", "768"])

  payload = json.loads(capsys.readouterr().out)
  assert result == 0
  assert captured["name"] == "gui-vla"
  assert captured["qwen_resident_chunk_layers"] == 6
  assert payload["model"] == "gui-vla"
  assert payload["steps"][0]["history_clips_shape"] == []
  assert payload["steps"][0]["visual_memory_count"] == 0


@pytest.mark.parametrize("filename", ["config.json", "guipilot_production_manifest.json"])
def test_incomplete_artifact_stops_before_window_access_or_loading(live_args, tmp_path, monkeypatch, filename):
  (tmp_path / filename).write_text("{}", encoding="utf-8")
  blocked = Mock(side_effect=AssertionError("incomplete model must not reach the window"))
  monkeypatch.setattr(live.WindowGuard, "bind", blocked)
  monkeypatch.setattr(live, "build_runtime_model", blocked)
  with pytest.raises(ValueError, match="原生基座|完整训练产物"):
    live.main(live_args)
  blocked.assert_not_called()


def test_live_loop_honors_cooperative_stop(live_args, tmp_path, capsys):
  from guipilot.recorder.execution_ui import write_execution_stop
  path = tmp_path / "stop.json"
  write_execution_stop(path, "now")
  assert live.main([*live_args, "--steps", "100", "--interval-ms", "100", "--json",
                    "--control-file", str(path), "--control-generation", "now"]) == 0
  payload = json.loads(capsys.readouterr().out)
  assert payload["cancelled"] and payload["stop_reason"] == "user_stop"
  assert len(payload["steps"]) < 100 and not payload["shutdown_events"]


@pytest.mark.parametrize("window_ms", [None, 500])
def test_workbench_mission_uses_guarded_input_and_preserves_stop_hotkey(
    live_args, monkeypatch, tmp_path, capsys, window_ms):
  from guipilot.recorder import live_annotation_hotkey
  from guipilot.recorder.execution_ui import execution_command

  # The fixture replaces capture, window binding, model and input before main().
  hotkey = Mock()
  monkeypatch.setattr(live_annotation_hotkey, "WindowsGlobalHotkey", hotkey)
  if window_ms:
    from guipilot import window_actions
    from guipilot.action_representation import NATIVE_TEXT_V1
    from guipilot.sample_contract import current_sample_contract
    from guipilot.training import production_checkpoint
    from tests.mission_stub import StubWindowModel

    model = StubWindowModel()
    tokenizer = StubTokenizer()
    tokenizer.decode = model.decode
    contract = current_sample_contract(model.training_mode, window_ms)
    metadata = dict(action_representation=NATIVE_TEXT_V1, sample_contract=contract)
    setup = armed_config(tmp_path, mission=True, steps=1, training_state=metadata,
                         metadata={**metadata, "semantic_action_schema": GuiTokenSchema().to_dict()})
    monkeypatch.setattr(production_checkpoint, "load_checkpoint_action_protocol",
                        lambda _: pytest.fail("must not compare training protocol"))
    monkeypatch.setattr(window_actions, "validate_window_tokenizer",
                        lambda _: pytest.fail("must not scan action pairs"))
    monkeypatch.setattr(live, "load_runtime_tokenizer", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(live, "build_runtime_model", lambda *a, **kw: RuntimeModelHandle(
        name="gui-vla", model=model, device="cpu"))
  else:
    setup = armed_config(tmp_path, mission=True, steps=1)
  command = execution_command(setup, control_file=tmp_path / "control.json", generation="test")
  argv = command[command.index("guipilot.inference.cli") + 1:]
  argv[argv.index("--startup-delay-seconds") + 1] = "0"
  assert live.main(argv) == 0
  hotkey.assert_called_once()
  assert hotkey.call_args.args == ("F10",)
  hotkey.return_value.start.return_value.close.assert_called_once()
  events = [json.loads(line[8:]) for line in capsys.readouterr().out.splitlines() if line.startswith("mission=")]
  assert events[0]["event"] == "ready" and events[0]["task"] == setup.task
  assert events[0]["native"] is True and events[0]["backend"] == "gui-vla"
  assert events[0]["window_ms"] == window_ms
  if window_ms:
    actions = [e["action"] for e in events if e["event"] == "action"]
    # The vocabulary can split a 250 ms interval into 225 ms + 25 ms Hold.
    elapsed, edges = 0, []
    for action in actions:
      name, duration = action.split(" · ")
      if name != "保持":
        edges.append((elapsed, name))
      elapsed += int(duration.removesuffix(" ms"))
    assert edges == [(0, "按下 RIGHT"), (250, "松开 RIGHT")]
    assert elapsed == 500
  else:
    assert [e["event"] for e in events if e["event"] in ("plan", "action", "end")] == ["plan", "action", "end"]
  assert events[-1]["reason"] == "observation_limit"


def test_mission_rejects_unavailable_emergency_stop_before_model_loading(live_args, monkeypatch):
  from guipilot.recorder import live_annotation_hotkey
  hotkey = Mock()
  hotkey.return_value.start.side_effect = RuntimeError("F10 unavailable")
  monkeypatch.setattr(live_annotation_hotkey, "WindowsGlobalHotkey", hotkey)
  loader = Mock(side_effect=AssertionError("must not load"))
  monkeypatch.setattr(live, "build_runtime_model", loader)
  with pytest.raises(RuntimeError, match="F10 unavailable"):
    live.main([*live_args, "--mission"])
  loader.assert_not_called()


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
