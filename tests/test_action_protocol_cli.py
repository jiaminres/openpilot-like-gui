"""Frozen system protocol is an input identity, not a silent resume upgrade."""
from __future__ import annotations

from dataclasses import replace
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from guipilot.action_protocol import build_action_protocol
from guipilot.data import SessionTrainingBuildConfig
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.training import cli, launch_preflight
from guipilot.training.context_resume import TOTAL_CONTEXT
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (
    checkpoint_action_protocol, load_checkpoint_action_protocol, load_production_checkpoint_manifest,
)
from guipilot.training.sample_progress import SampleProgress
from tests.test_sample_progress import _artifact
from tests.test_training_launch_preflight import _dense_config
from tests.test_training_cli import FakeCheckpointOptimizer, FakeFullQwenStoreRoot, FakeTokenizer


def _config(tmp_path):
    return cli.config_from_args(cli.build_arg_parser().parse_args([
        "--dry-run", "--model-path", str(tmp_path / "base"), "--output-dir", str(tmp_path / "output")]))


def _saved_source(tmp_path, protocol):
    source = _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0})
    if protocol is None:
        return source
    blob = protocol.to_dict()
    config_path = source.artifact_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["guipilot_training"]["action_protocol"] = blob
    config["guipilot_training"]["token_schema"] = GuiTokenSchema().to_dict()
    config_path.write_text(json.dumps(config), encoding="utf-8")
    payload = json.loads(source.manifest_path.read_text(encoding="utf-8"))
    payload["training_state"].update(action_protocol=blob,
        training_phase={"phase_config": {"action_protocol": blob}})
    source.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return load_production_checkpoint_manifest(source.artifact_dir)


def test_fresh_and_explicit_new_phase_choose_current_but_ordinary_resume_preserves_saved(tmp_path, monkeypatch):
    import guipilot.action_protocol as module
    current = build_action_protocol()
    archived = replace(current, text=current.text.replace("本项目", "此项目", 1))
    legacy = _saved_source(tmp_path / "legacy", None)
    source = _saved_source(tmp_path / "saved", archived)
    calls = []
    monkeypatch.setattr(module, "build_action_protocol", lambda **kwargs: calls.append("current") or current)
    assert cli._resolve_training_action_protocol(None, start_new_data_phase=False) == current
    assert cli._resolve_training_action_protocol(legacy, start_new_data_phase=True) == current
    assert cli._resolve_training_action_protocol(source, start_new_data_phase=False) == archived
    assert cli._resolve_training_action_protocol(legacy, start_new_data_phase=False) is None
    assert calls == ["current", "current"]
    assert archived.checksum != current.checksum


def test_saved_metadata_reader_and_legacy_restore_do_not_import_torch_or_build_current(tmp_path):
    source = _saved_source(tmp_path, build_action_protocol())
    code = (
        "import sys; from guipilot.training.production_checkpoint import load_checkpoint_action_protocol; "
        f"value=load_checkpoint_action_protocol({str(source.artifact_dir)!r}); "
        f"assert value.checksum=={build_action_protocol().checksum!r}; "
        "assert not any(n.split('.')[0] in ('torch','fla','cupy') or n=='guipilot.models' "
        "or n.startswith('guipilot.models.') for n in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, timeout=30)
    assert result.returncode == 0, result.stderr
    assert checkpoint_action_protocol({}) is None
    assert checkpoint_action_protocol({"action_protocol": None,
        "training_phase": {"phase_config": {"action_protocol": None}}}) is None


@pytest.mark.parametrize("problem", ["config_missing", "config_wrong_text", "phase_missing", "phase_corrupt_hash",
                                     "schema_missing", "schema_wrong"])
def test_config_state_and_phase_must_preserve_the_identical_frozen_protocol(tmp_path, problem):
    protocol = build_action_protocol()
    source = _saved_source(tmp_path, protocol)
    path = source.artifact_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    payload = json.loads(source.manifest_path.read_text(encoding="utf-8"))
    if problem == "config_missing":
        config["guipilot_training"].pop("action_protocol")
    elif problem == "config_wrong_text":
        config["guipilot_training"]["action_protocol"] = replace(protocol,
            text=protocol.text.replace("本项目", "此项目", 1)).to_dict()
    elif problem == "phase_missing":
        payload["training_state"]["training_phase"]["phase_config"].pop("action_protocol")
    elif problem == "phase_corrupt_hash":
        payload["training_state"]["training_phase"]["phase_config"]["action_protocol"]["checksum"] = "0" * 64
    elif problem == "schema_missing":
        config["guipilot_training"].pop("token_schema")
    else:
        config["guipilot_training"]["token_schema"]["base_token_id"] += 1
    path.write_text(json.dumps(config), encoding="utf-8")
    source.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        load_checkpoint_action_protocol(source.artifact_dir)


def test_data_protocol_must_match_build_and_saved_resume_but_new_phase_allows_legacy_to_current():
    protocol = build_action_protocol()
    build = SessionTrainingBuildConfig(action_protocol=protocol)
    current = SimpleNamespace(action_protocol=protocol.to_dict())
    legacy = SimpleNamespace(training_state={})
    saved = SimpleNamespace(training_state={"action_protocol": protocol.to_dict(),
        "training_phase": {"phase_config": {"action_protocol": protocol.to_dict()}}})
    assert cli._validate_data_action_protocol(saved, build_config=build, cycler=current) == protocol.to_dict()
    with pytest.raises(RuntimeError, match="actual data cycler"):
        cli._validate_data_action_protocol(saved, build_config=build, cycler=SimpleNamespace(action_protocol=None))
    with pytest.raises(RuntimeError, match="开始训练"):
        cli._validate_data_action_protocol(legacy, build_config=build, cycler=current)
    assert cli._validate_data_action_protocol(legacy, build_config=build, cycler=current,
        new_data_phase=True) == protocol.to_dict()


def test_phase_keeps_legacy_none_and_binds_new_input_protocol_checksum(tmp_path):
    config = _config(tmp_path)
    progress = SampleProgress("same-input", 8, 8, 4, 0)
    legacy_phase = cli.build_training_phase(None, config=config, progress=progress)
    assert legacy_phase["phase_config"]["action_protocol"] is None
    legacy_phase["phase_config"].pop("action_protocol")
    source = SimpleNamespace(training_state={"training_phase": legacy_phase})
    assert cli.build_training_phase(source, config=config, progress=progress)["phase_id"] == legacy_phase["phase_id"]
    protocol = build_action_protocol()
    phase = cli.build_training_phase(None, config=config, progress=progress, action_protocol=protocol)
    assert phase["phase_config"]["action_protocol"] == protocol.to_dict()
    saved = SimpleNamespace(training_state={"training_phase": phase, "action_protocol": protocol.to_dict()})
    assert cli.build_training_phase(saved, config=config, progress=progress.advance(10),
        action_protocol=protocol) == phase


def test_preflight_validates_protocol_before_output_or_runtime_even_with_explicit_other_flags(tmp_path, monkeypatch, capsys):
    protocol = build_action_protocol()
    config = _config(tmp_path)
    config.model_path.mkdir()
    _dense_config(config.model_path)
    monkeypatch.setattr(cli, "config_from_args", lambda args: config)
    monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda path: SimpleNamespace(
        training_state={"action_protocol": protocol.to_dict()}))
    def forbidden(*args, **kwargs):
        pytest.fail("corrupt protocol must fail before output/data/runtime work")
    monkeypatch.setattr(cli, "validate_training_output_run", forbidden)
    assert launch_preflight.main([]) == 2
    assert "action_protocol" in capsys.readouterr().err
    assert not config.output_dir.exists()


def test_writer_persists_protocol_three_ways_without_mutating_input_base(tmp_path, monkeypatch):
    model = FakeFullQwenStoreRoot()
    full = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    backbone = full.subset(name for name in full.names if ".layers." in name)
    resident = full.subset(name for name in full.names if ".layers." not in name)
    base = tmp_path / "base"
    base.mkdir()
    path = base / "config.json"
    path.write_text(json.dumps({"vocab_size": 8, "text_config": {"vocab_size": 8}, "model_type": "qwen3_5_moe"}), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: SimpleNamespace(
        names=tuple(name.removeprefix("qwen.") for name in full.names if name.startswith("qwen."))))
    config = replace(_config(tmp_path / "parse-only"), context_budget_kind=TOTAL_CONTEXT)
    protocol = build_action_protocol()
    phase = cli.build_training_phase(None, config=config,
        progress=SampleProgress("tiny-input", 0, 8, 0, 0), action_protocol=protocol)
    optimizer = FakeCheckpointOptimizer()
    optimizer.artifact_config_fragment = {"guipilot_training": {"token_schema": GuiTokenSchema().to_dict()}}
    metadata = cli.save_production_session_artifact(output_dir=config.output_dir,
        artifact_type=cli.FULL_STEP_CHECKPOINT, completed_epochs=1, global_step=10, epoch_steps=5,
        target_epochs=2, model_path=base, backbone_store=backbone, resident_store=resident,
        resident_optimizer=optimizer, tokenizer=FakeTokenizer(), config=config,
        dataset_fingerprint="tiny-input", action_protocol=protocol, training_phase=phase)
    blob = protocol.to_dict()
    assert metadata.training_state["action_protocol"] == blob
    assert metadata.training_state["training_phase"]["phase_config"]["action_protocol"] == blob
    saved = json.loads((metadata.artifact_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["guipilot_training"]["action_protocol"] == blob
    assert load_checkpoint_action_protocol(metadata.artifact_dir) == protocol
    assert path.read_bytes() == before


def test_writer_rejects_inconsistent_current_protocol_before_output_creation(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="training phase"):
        cli.save_production_session_artifact(output_dir=config.output_dir, artifact_type=cli.FULL_STEP_CHECKPOINT,
            completed_epochs=0, target_epochs=1, model_path=config.model_path, backbone_store=None,
            resident_store=None, resident_optimizer=None, tokenizer=None, config=config,
            dataset_fingerprint="same", action_protocol=build_action_protocol())
    assert not config.output_dir.exists()
