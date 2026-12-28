"""Prompt-policy indicators and commands without opening Tk or running models."""
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from guipilot.action_protocol import build_action_protocol
from guipilot.recorder.action_protocol_ui import (
    LEGACY_PROTOCOL_STATUS, NEW_PROTOCOL_STATUS,
    load_saved_action_protocol, training_action_protocol_status,
)
from guipilot.recorder.execution_ui import execution_command
from guipilot.recorder.training_page import TrainingPageMixin
import guipilot.training.production_checkpoint as checkpoints
from tests.test_execution_client import armed_config
from tests.test_training_start_tokens_client import Value


def model_dir(tmp_path, *, training=True, descriptor=None, declare=False):
    path = tmp_path / "model"
    path.mkdir()
    payload = {"guipilot_training": {}} if training else {}
    if declare:
        payload["guipilot_training"]["action_protocol"] = descriptor
    (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_fresh_and_explicit_new_phase_only_display_current_policy_without_building_it(tmp_path, monkeypatch):
    import guipilot.action_protocol as protocol_module
    monkeypatch.setattr(protocol_module, "build_action_protocol", Mock(side_effect=AssertionError("UI must not build")))
    path = model_dir(tmp_path, training=False)
    assert training_action_protocol_status(path) == NEW_PROTOCOL_STATUS
    assert training_action_protocol_status(path, start_new_data_phase=True) == NEW_PROTOCOL_STATUS
    assert training_action_protocol_status(tmp_path / "unselected", start_new_data_phase=True) == NEW_PROTOCOL_STATUS


def test_legacy_missing_descriptor_remains_legacy_without_a_model_load(tmp_path, monkeypatch):
    path = model_dir(tmp_path)
    monkeypatch.setattr(checkpoints, "load_checkpoint_action_protocol", Mock(side_effect=AssertionError("no upgrade")))
    assert load_saved_action_protocol(path) is None
    assert training_action_protocol_status(path) == LEGACY_PROTOCOL_STATUS


def test_saved_descriptor_uses_backend_reader_and_its_exact_hash_not_latest_text(tmp_path, monkeypatch):
    protocol = build_action_protocol()
    path = model_dir(tmp_path, descriptor=protocol.to_dict(), declare=True)
    reader = Mock(return_value=protocol)
    monkeypatch.setattr(checkpoints, "load_checkpoint_action_protocol", reader)
    import guipilot.action_protocol as protocol_module
    monkeypatch.setattr(protocol_module, "build_action_protocol", Mock(side_effect=AssertionError("do not replace saved text")))
    before = (path / "config.json").read_bytes()
    assert protocol.checksum[:8] in training_action_protocol_status(path)
    assert all(call.args == (path.resolve(),) for call in reader.call_args_list)
    assert (path / "config.json").read_bytes() == before


def test_state_declaration_cannot_hide_behind_a_legacy_config(tmp_path, monkeypatch):
    path = model_dir(tmp_path)
    (path / "guipilot_production_manifest.json").write_text(
        json.dumps({"training_state": {"action_protocol": {"invalid": True}}}), encoding="utf-8")
    monkeypatch.setattr(checkpoints, "load_checkpoint_action_protocol", Mock(side_effect=ValueError("receipt mismatch")))
    with pytest.raises(ValueError, match="receipt mismatch"):
        load_saved_action_protocol(path)


def test_training_indicator_survives_new_phase_checkbox_consumption(tmp_path):
    path = model_dir(tmp_path)
    app = TrainingPageMixin()
    app.training_action_protocol_label = Mock()
    app.training_model_path = Value(str(path))
    app.training_start_new_data_phase = Value(True)
    app.training_process = None
    app._refresh_training_action_protocol_status()
    assert app.training_action_protocol_label.configure.call_args.kwargs["text"] == NEW_PROTOCOL_STATUS
    app.training_active_action_protocol_status = NEW_PROTOCOL_STATUS
    app.training_process = object()
    app.training_start_new_data_phase.set(False)
    app._refresh_training_action_protocol_status()
    assert app.training_action_protocol_label.configure.call_args.kwargs["text"] == NEW_PROTOCOL_STATUS
    app.training_process = None
    app._refresh_training_action_protocol_status()
    assert app.training_action_protocol_label.configure.call_args.kwargs["text"] == LEGACY_PROTOCOL_STATUS


def test_execution_prompt_does_not_require_checkpoint_or_protocol_reader(monkeypatch):
    from guipilot.mission.dialogue import Conversation
    from guipilot.recorder.prompt_templates import COMMON_OPERATIONS
    monkeypatch.setattr(checkpoints, "load_checkpoint_action_protocol", Mock(side_effect=AssertionError()))
    assert Conversation("桌面任务").system().startswith(COMMON_OPERATIONS)


def test_execution_command_preserves_domain_system_without_a_new_protocol_flag(tmp_path):
    domain = "场景角色原文；不是完整操作表"
    command = execution_command(replace(armed_config(tmp_path), system_prompt=domain),
                                control_file=tmp_path / "stop", generation="x")
    assert command[command.index("--system-prompt")+1] == domain
    assert not any("action-protocol" in part for part in command)


def test_protocol_metadata_ui_import_does_not_import_torch_or_models():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c",
        "import sys; import guipilot.recorder.action_protocol_ui; "
        "from guipilot.action_protocol import window_action_protocol_text; "
        "assert '500毫秒' in window_action_protocol_text(500); "
        "assert 'torch' not in sys.modules; assert 'guipilot.models' not in sys.modules"],
        cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
