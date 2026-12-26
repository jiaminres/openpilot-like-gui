"""Start-token supervision is a loss policy, not a dataset or Adam reset."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.sample_contract import current_sample_contract
from guipilot.data.session_training import (
    SessionTrainingBatchCycler, SessionTrainingBuildConfig, build_session_training_cycler,
)
from guipilot.training import cli, launch_preflight
from guipilot.training.context_resume import HISTORY_PREFIX, TOTAL_CONTEXT
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.sample_progress import SampleProgress
from tests.test_sample_progress import _artifact, _config, _fixture, _legacy
from tests.test_training_launch_preflight import _dense_config
from tests.test_training_cli import FakeCheckpointOptimizer, FakeFullQwenStoreRoot, FakeTokenizer
from tests.test_qwen_streaming_loop import _DeterministicTokenizer, _real_session_cycler


def _parse(tmp_path, *extra):
    return cli.config_from_args(cli.build_arg_parser().parse_args([
        "--model-path", str(tmp_path / "base"), "--output-dir", str(tmp_path / "output"),
        "--dry-run", *extra,
    ]))


def test_start_policy_shared_default_and_explicit_cli_modes(tmp_path):
    assert TRAINING_DEFAULTS.train_start_tokens is True
    assert training_form_defaults()["train_start_tokens"] is True
    assert _parse(tmp_path).train_start_tokens is True
    assert _parse(tmp_path, "--no-train-start-tokens").train_start_tokens is False
    assert _parse(tmp_path, "--train-start-tokens").train_start_tokens is True
    assert training_form_defaults(SimpleNamespace(training_train_start_tokens=False))["train_start_tokens"] is False
    with pytest.raises(ValueError, match="bool"):
        replace(_parse(tmp_path), train_start_tokens=1).validate()


@pytest.mark.parametrize("saved", [True, False])
def test_omitted_option_inherits_verified_checkpoint_but_explicit_choice_wins(tmp_path, saved):
    source = _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0,
                                               "train_start_tokens": saved})
    args = ["--dry-run", "--model-path", str(source.artifact_dir), "--output-dir", str(tmp_path / "output")]
    parser = cli.build_arg_parser()
    assert cli.config_from_args(parser.parse_args(args)).train_start_tokens is saved
    assert cli.config_from_args(parser.parse_args([*args, "--train-start-tokens"])).train_start_tokens is True
    assert cli.config_from_args(parser.parse_args([*args, "--no-train-start-tokens"])).train_start_tokens is False


def test_missing_saved_policy_is_old_all_target_supervision(tmp_path):
    source = _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0})
    args = ["--dry-run", "--model-path", str(source.artifact_dir), "--output-dir", str(tmp_path / "output")]
    assert cli.config_from_args(cli.build_arg_parser().parse_args(args)).train_start_tokens is True


@pytest.mark.parametrize("saved", [None, 0, 1, "false", []])
def test_malformed_saved_policy_never_silently_becomes_default(tmp_path, saved):
    # The strengthened checkpoint boundary now rejects corruption even before
    # a malformed artifact can be published, not just when CLI consumes it.
    with pytest.raises(ValueError, match="bool"):
        _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0,
                                         "train_start_tokens": saved})
    with pytest.raises(ValueError,match="bool"):
        cli._saved_train_start_tokens(SimpleNamespace(training_state={'train_start_tokens':saved}))


def test_checkpoint_policy_and_recorded_phase_must_agree():
    artifact = SimpleNamespace(training_state={"train_start_tokens": False,
        "training_phase": {"phase_config": {"train_start_tokens": True}}})
    with pytest.raises(ValueError, match="training phase"):
        cli._saved_train_start_tokens(artifact)


def test_preflight_rejects_corrupt_policy_even_with_an_explicit_override(tmp_path, monkeypatch, capsys):
    config = _parse(tmp_path, "--no-train-start-tokens")
    config.model_path.mkdir()
    _dense_config(config.model_path)
    source = SimpleNamespace(training_state={"train_start_tokens": "false"})
    monkeypatch.setattr(cli, "config_from_args", lambda args: config)
    monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda path: source)
    def forbidden(*a, **kw):
        pytest.fail("invalid source policy must fail before output/data/runtime work")
    monkeypatch.setattr(cli, "validate_training_output_run", forbidden)
    monkeypatch.setattr(cli, "build_session_training_cycler", forbidden)
    assert launch_preflight.main(["--no-train-start-tokens"]) == 2
    assert "train_start_tokens must be a bool" in capsys.readouterr().err
    assert not config.output_dir.exists()


def test_mask_policy_gets_new_phase_but_same_policy_resume_preserves_it(tmp_path):
    config = _parse(tmp_path)
    progress = SampleProgress("same-input", 8, 8, 4, 0)
    phase = cli.build_training_phase(None, config=config, progress=progress)
    source = SimpleNamespace(training_state={"training_phase": phase, "train_start_tokens": True})
    masked = replace(config, train_start_tokens=False, supervision_scope='exclude_start_tokens')
    changed = cli.build_training_phase(source, config=masked, progress=progress)
    assert changed["phase_id"] != phase["phase_id"]
    assert (changed["phase_start_global_step"], changed["phase_start_sample_cursor"]) == (4, 8)
    assert changed["phase_config"]["train_start_tokens"] is False
    resumed = SimpleNamespace(training_state={"training_phase": changed, "train_start_tokens": False})
    assert cli.build_training_phase(resumed, config=masked, progress=progress.advance(10)) == changed
    enabled = cli.build_training_phase(resumed, config=config, progress=progress.advance(10))
    assert enabled["phase_id"] != changed["phase_id"]
    assert enabled["phase_config"]["train_start_tokens"] is True


def test_old_phase_without_option_keeps_its_id_for_default_true(tmp_path):
    config = _parse(tmp_path)
    progress = SampleProgress("same-input", 8, 8, 4, 0)
    phase = cli.build_training_phase(None, config=config, progress=progress)
    phase["phase_config"].pop("train_start_tokens")
    source = SimpleNamespace(training_state={"training_phase": phase})
    resumed = cli.build_training_phase(source, config=config, progress=progress)
    assert resumed["phase_id"] == phase["phase_id"]
    assert resumed["phase_config"]["train_start_tokens"] is True


def test_completed_epoch_loss_policy_change_preserves_model_adam_and_next_data_cursor(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    old_config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), old_config)
    progress = SampleProgress(build().sample_fingerprint, 8, 8, 4, 0)
    source = _artifact(old_config.output_dir, 4,
        {**legacy.training_state, **progress.to_state(), "optimizer_step": 2}, completed=1)
    source_bytes = {p.name: p.read_bytes() for p in source.weight_files}
    source_manifest = source.manifest_path.read_bytes()
    config = replace(old_config, model_path=source.artifact_dir, train_start_tokens=False,
        supervision_scope='exclude_start_tokens', target_epochs=2)
    current = SessionTrainingBatchCycler.from_samples(samples, max_history_prefix_tokens=4096,
        micro_batch_size=2, train_start_tokens=False)
    restored, _ = cli.prepare_production_resume_progress(source, config=config, cycler=current,
        tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, train_start_tokens=False))
    assert restored == progress
    assert (restored.global_step, restored.completed_epochs, restored.sample_cursor) == (4, 1, 8)
    assert current.next_batch_indices()[1] == (0, 1)
    assert current.remaining_batch_count(2) > 0
    assert source.training_state["optimizer_step"] == 2
    assert source.manifest_path.read_bytes() == source_manifest
    assert {p.name: p.read_bytes() for p in source.weight_files} == source_bytes
    assert current.sample_fingerprint == build().sample_fingerprint


def test_retired_sample_contract_cannot_be_implicitly_changed_by_loss_policy(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    source = _legacy(tmp_path, build(), config)
    old = dict(source.training_state)
    old.pop("sample_contract")
    source = replace(source, training_state=old)
    with pytest.raises(RuntimeError, match="开始训练"):
        cli.validate_production_resume_training_state(source, config=replace(config, train_start_tokens=False),
            dataset_fingerprint=build().dataset_fingerprint, epoch_steps=build().epoch_step_count)


def test_history_protocol_completed_epoch_resumes_masked_without_replanning_or_adam_reset(tmp_path):
    session = _real_session_cycler(tmp_path).samples[0].turn.session_dir
    old_build = SessionTrainingBuildConfig(max_history_prefix_tokens=4096)
    new_build = replace(old_build, train_start_tokens=False, supervision_scope='exclude_start_tokens')
    tokenizer = _DeterministicTokenizer()
    original = build_session_training_cycler((session,), tokenizer=tokenizer, config=old_build, micro_batch_size=2)
    masked = build_session_training_cycler((session,), tokenizer=tokenizer, config=new_build, micro_batch_size=2)
    config = _parse(tmp_path, "--max-history-prefix-tokens", "4096")
    config = replace(config, sequence=replace(config.sequence, micro_batch_size=2), session_dirs=(session,))
    progress = SampleProgress(original.sample_fingerprint, original.epoch_sample_count,
                              original.epoch_sample_count, 5, 0)
    old_phase = cli.build_training_phase(None, config=config, progress=progress)
    state = {**progress.to_state(), "training_run_id": "same-training-run", "optimizer_step": 2,
        "optimizer_state_location": cli.RESIDENT_OPTIMIZER_INDEX_FILENAME,
        "dataset_fingerprint": original.dataset_fingerprint, "epoch_steps_at_save": original.epoch_step_count,
        "micro_batch_size": 2, "gradient_accumulation_steps": 1,
        "max_context_tokens": 4096, "max_history_prefix_tokens": 4096, "context_budget_kind": HISTORY_PREFIX,
        "ordered_data_fingerprint": original.ordered_data_fingerprint,
        "input_plan_fingerprint": original.input_plan_fingerprint, "plan_resume_receipts": [],
        "lora_rank": config.lora_rank, "lora_recipe": config.lora_recipe.to_dict(),
        "sample_contract": current_sample_contract(), "training_phase": old_phase}
    source = _artifact(tmp_path / "output", 5, state, completed=1)
    before = source.manifest_path.read_bytes()
    config = replace(config, train_start_tokens=False, supervision_scope='exclude_start_tokens',
        model_path=source.artifact_dir, target_epochs=2)
    with pytest.raises(RuntimeError, match="loss policy"):
        cli.prepare_production_context_progress(source, config=config, cycler=masked,
            tokenizer=tokenizer, build_config=old_build)
    with pytest.raises(RuntimeError, match="loss policy"):
        cli.prepare_production_context_progress(source, config=config, cycler=original,
            tokenizer=tokenizer, build_config=new_build)
    prepared = cli.prepare_production_context_progress(source, config=config, cycler=masked,
        tokenizer=tokenizer, build_config=new_build)
    assert prepared.progress == progress
    assert prepared.ordered_data_fingerprint == original.ordered_data_fingerprint
    assert prepared.input_plan_fingerprint == original.input_plan_fingerprint
    assert masked.next_batch_indices()[1] == (0, 1)
    assert masked.remaining_batch_count(2) == original.epoch_step_count
    assert source.training_state["optimizer_step"] == 2
    assert source.manifest_path.read_bytes() == before
    phase = cli.build_training_phase(source, config=config, progress=prepared.progress)
    assert phase["phase_id"] != old_phase["phase_id"]
    assert phase["phase_start_global_step"] == 5
    assert phase["phase_start_sample_cursor"] == original.epoch_sample_count
    assert phase["phase_config"]["train_start_tokens"] is False


def test_save_persists_policy_in_manifest_and_config_without_mutating_source(tmp_path, monkeypatch):
    model = FakeFullQwenStoreRoot()
    full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    backbone = full_store.subset(name for name in full_store.names if ".layers." in name)
    resident = full_store.subset(name for name in full_store.names if ".layers." not in name)
    source = tmp_path / "base"
    source.mkdir()
    config_path = source / "config.json"
    config_path.write_text(json.dumps({"vocab_size": 8, "text_config": {"vocab_size": 8},
        "model_type": "qwen3_5_moe", "guipilot_training": {"training_options": {"train_start_tokens": True}}}),
        encoding="utf-8")
    before = config_path.read_bytes()
    fake_manifest = SimpleNamespace(names=tuple(n.removeprefix("qwen.") for n in full_store.names if n.startswith("qwen.")))
    monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *a, **kw: fake_manifest)
    config = replace(_parse(tmp_path / "parse-only", "--no-train-start-tokens"), context_budget_kind=TOTAL_CONTEXT)
    metadata = cli.save_production_session_artifact(output_dir=tmp_path / "output",
        artifact_type=cli.FULL_STEP_CHECKPOINT, completed_epochs=1, current_epoch_step=0,
        global_step=10, epoch_steps=5, target_epochs=2, model_path=source,
        backbone_store=backbone, resident_store=resident, resident_optimizer=FakeCheckpointOptimizer(),
        tokenizer=FakeTokenizer(), config=config, dataset_fingerprint="unchanged-input")
    assert metadata.verified
    assert metadata.training_state["train_start_tokens"] is False
    saved = json.loads((metadata.artifact_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["guipilot_training"]["training_options"]["train_start_tokens"] is False
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("phase_policy", [True, 0, "false"])
def test_writer_rejects_wrong_phase_policy_before_creating_output(tmp_path, phase_policy):
    config = _parse(tmp_path, "--no-train-start-tokens")
    with pytest.raises(ValueError, match="training phase"):
        cli.save_production_session_artifact(output_dir=config.output_dir,
            artifact_type=cli.FULL_STEP_CHECKPOINT, completed_epochs=0, target_epochs=1,
            model_path=config.model_path, backbone_store=None, resident_store=None,
            resident_optimizer=None, tokenizer=None, config=config, dataset_fingerprint="same",
            training_phase={"phase_config": {"train_start_tokens": phase_policy}})
    assert not config.output_dir.exists()
