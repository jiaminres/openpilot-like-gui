"""Loss objectives are explicit, dataset-bound, resumable, and not data identities."""
from __future__ import annotations

from dataclasses import replace
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.model_training_mode import JOINT
from guipilot.training import cli, launch_preflight
from guipilot.training.context_resume import TOTAL_CONTEXT
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import checkpoint_loss_objective, load_production_checkpoint_manifest
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.token_loss_policy import LOSS_MASK_POLICY, TokenLossPolicy
from guipilot.data.session_training import SessionTrainingBatchCycler, SessionTrainingBuildConfig
from tests.test_sample_progress import _artifact
from tests.test_training_launch_preflight import _dense_config
from tests.test_qwen_streaming_loop import _DeterministicTokenizer, _real_session_cycler
from tests.test_training_cli import FakeCheckpointOptimizer, FakeFullQwenStoreRoot, FakeTokenizer


def _parse(tmp_path, *extra):
    return cli.config_from_args(cli.build_arg_parser().parse_args([
        "--model-path", str(tmp_path / "base"), "--output-dir", str(tmp_path / "output"),
        "--dry-run", *extra,
    ]))


def _policy(*, mask=False, counts=None):
    return TokenLossPolicy.from_counts(counts or {3: 10, 7: 2},
        ordered_data_fingerprint="a" * 64, train_start_tokens=mask)


def _cycler(policy):
    return SimpleNamespace(loss_weighting="inverse_frequency", token_loss_policy=policy,
        ordered_data_fingerprint=policy.ordered_data_fingerprint)


def _weighted_source(tmp_path):
    source = _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0})
    objective = _policy().to_dict()
    path = source.artifact_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["guipilot_training"].update(loss_weighting="inverse_frequency", loss_objective=objective,
        loss_mask_policy=LOSS_MASK_POLICY,
        training_options={**config["guipilot_training"].get("training_options", {}),
                          "loss_weighting": "inverse_frequency", "train_start_tokens": False})
    path.write_text(json.dumps(config), encoding="utf-8")
    manifest = json.loads(source.manifest_path.read_text(encoding="utf-8"))
    manifest["training_state"].update(train_start_tokens=False, loss_weighting="inverse_frequency",
        loss_objective=objective, loss_mask_policy=LOSS_MASK_POLICY)
    source.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return load_production_checkpoint_manifest(source.artifact_dir)


def test_shared_default_explicit_cli_and_validation(tmp_path):
    assert TRAINING_DEFAULTS.loss_weighting == "uniform"
    assert training_form_defaults()["loss_weighting"] == "uniform"
    assert training_form_defaults(SimpleNamespace(training_loss_weighting="inverse_frequency"))["loss_weighting"] == "inverse_frequency"
    assert _parse(tmp_path).loss_weighting == "uniform"
    assert _parse(tmp_path, "--loss-weighting", "inverse_frequency").loss_weighting == "inverse_frequency"
    for invalid in (None, "inverse", "", True, 1):
        with pytest.raises(ValueError, match="loss_weighting"):
            replace(_parse(tmp_path), loss_weighting=invalid).validate()
    with pytest.raises(SystemExit):
        _parse(tmp_path, "--loss-weighting", "inverse")


def test_omitted_kind_inherits_verified_full_profile_and_explicit_uniform_wins(tmp_path):
    source = _weighted_source(tmp_path)
    argv = ["--dry-run", "--model-path", str(source.artifact_dir), "--output-dir", str(tmp_path / "output")]
    assert cli.config_from_args(cli.build_arg_parser().parse_args(argv)).loss_weighting == "inverse_frequency"
    explicit = cli.config_from_args(cli.build_arg_parser().parse_args([*argv, "--loss-weighting", "uniform"]))
    assert explicit.loss_weighting == "uniform"
    assert source.training_state["optimizer_step"] == 2


def test_old_missing_objective_can_only_mean_uniform(tmp_path):
    source = _artifact(tmp_path / "source", 4, {"optimizer_step": 2, "current_epoch_step": 0})
    assert checkpoint_loss_objective(source.training_state) == ("uniform", None)
    assert cli._saved_loss_weighting(source) == "uniform"
    with pytest.raises(ValueError, match="complete loss_objective"):
        checkpoint_loss_objective({"loss_weighting": "inverse_frequency"})


@pytest.mark.parametrize("problem", ["counts", "checksum", "reference", "mask", "kind", "phase", "phase_checksum"])
def test_corrupt_or_inconsistent_inverse_profile_never_becomes_default(problem):
    objective = _policy().to_dict()
    state = {"loss_weighting": "inverse_frequency", "loss_objective": objective, "train_start_tokens": False}
    if problem == "counts":
        objective["counts"][0][1] += 1
    elif problem == "checksum":
        objective["checksum"] = "0" * 64
    elif problem == "reference":
        objective["reference"]["denominator"] += 1
    elif problem == "mask":
        state["train_start_tokens"] = True
    elif problem == "kind":
        state["loss_weighting"] = "uniform"
    elif problem == "phase":
        state["training_phase"] = {"phase_config": {"loss_weighting": "uniform"}}
    else:
        state["training_phase"] = {"phase_config": {"loss_objective_checksum": "0" * 64}}
    with pytest.raises(ValueError):
        checkpoint_loss_objective(state)


def test_model_export_and_manifest_must_carry_identical_objective(tmp_path):
    source = _weighted_source(tmp_path)
    path = source.artifact_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["guipilot_training"]["loss_objective"] = _policy(counts={3: 11, 7: 2}).to_dict()
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="model config.*loss_objective"):
        load_production_checkpoint_manifest(source.artifact_dir)


def test_same_kind_mask_requires_the_identical_global_table(tmp_path):
    policy = _policy()
    config = _parse(tmp_path, "--loss-weighting", "inverse_frequency", "--no-train-start-tokens")
    source = SimpleNamespace(training_state={"loss_weighting": "inverse_frequency",
        "loss_objective": policy.to_dict(), "train_start_tokens": False})
    assert cli._validate_resume_loss_objective(source, cycler=_cycler(policy), config=config) == policy.to_dict()
    with pytest.raises(RuntimeError, match="frequency table"):
        cli._validate_resume_loss_objective(source,
            cycler=_cycler(_policy(counts={3: 11, 7: 2})), config=config)
    with pytest.raises(RuntimeError, match="actual data cycler"):
        cli._validate_resume_loss_objective(source, cycler=_cycler(policy), config=replace(config, loss_weighting="uniform"))


def test_explicit_loss_phase_changes_keep_global_cursor_adam_and_data_identity(tmp_path):
    config = _parse(tmp_path, "--no-train-start-tokens")
    progress = SampleProgress("same-input", 8, 8, 4, 0)
    old_phase = cli.build_training_phase(None, config=config, progress=progress)
    source = SimpleNamespace(training_state={"optimizer_step": 2, "train_start_tokens": False,
        "training_phase": old_phase})
    before = copy.deepcopy(source.training_state)
    inverse = replace(config, loss_weighting="inverse_frequency")
    objective = cli._validate_resume_loss_objective(source, cycler=_cycler(_policy()), config=inverse)
    phase = cli.build_training_phase(source, config=inverse, progress=progress, loss_objective=objective)
    assert phase["phase_id"] != old_phase["phase_id"]
    assert (phase["phase_start_global_step"], phase["phase_start_sample_cursor"]) == (4, 8)
    assert phase["phase_config"]["loss_objective_checksum"] == objective["checksum"]
    assert phase["phase_config"]["loss_mask_policy"] == LOSS_MASK_POLICY
    assert source.training_state == before
    weighted_source = SimpleNamespace(training_state={"train_start_tokens": False, "loss_weighting": "inverse_frequency",
        "loss_objective": objective, "training_phase": phase})
    assert cli.build_training_phase(weighted_source, config=inverse, progress=progress.advance(10), loss_objective=objective) == phase
    # An old label mask did not ignore the same program-supplied separators.
    old_mask = copy.deepcopy(old_phase)
    old_mask["phase_config"].pop("loss_mask_policy")
    assert cli.build_training_phase(SimpleNamespace(training_state={"training_phase": old_mask}),
        config=config, progress=progress)["phase_id"] != old_mask["phase_id"]


def test_preflight_rejects_bad_profile_before_writes_even_if_kind_overridden(tmp_path, monkeypatch, capsys):
    config = _parse(tmp_path, "--loss-weighting", "uniform")
    config.model_path.mkdir()
    _dense_config(config.model_path)
    monkeypatch.setattr(cli, "config_from_args", lambda args: config)
    monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda path: SimpleNamespace(
        training_state={"loss_weighting": "inverse_frequency"}))
    def forbidden(*args, **kwargs):
        pytest.fail("corrupt profile must fail before output/runtime work")
    monkeypatch.setattr(cli, "validate_training_output_run", forbidden)
    assert launch_preflight.main([]) == 2
    assert "complete loss_objective" in capsys.readouterr().err
    assert not config.output_dir.exists()


def test_inverse_save_persists_table_in_model_and_state_without_touching_base(tmp_path, monkeypatch):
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
    config = replace(_parse(tmp_path / "parse", "--loss-weighting", "inverse_frequency", "--no-train-start-tokens"),
        context_budget_kind=TOTAL_CONTEXT)
    objective = _policy().to_dict()
    metadata = cli.save_production_session_artifact(output_dir=tmp_path / "output", artifact_type=cli.FULL_STEP_CHECKPOINT,
        completed_epochs=1, global_step=10, epoch_steps=5, target_epochs=2, model_path=base,
        backbone_store=backbone, resident_store=resident, resident_optimizer=FakeCheckpointOptimizer(),
        tokenizer=FakeTokenizer(), config=config, dataset_fingerprint="same-input", loss_objective=objective)
    assert metadata.verified
    assert metadata.training_state["loss_objective"] == objective
    saved = json.loads((metadata.artifact_dir / "config.json").read_text(encoding="utf-8"))["guipilot_training"]
    assert saved["loss_objective"] == objective
    assert saved["training_options"]["loss_weighting"] == "inverse_frequency"
    assert path.read_bytes() == before


def test_inverse_writer_requires_profile_before_creating_output(tmp_path):
    config = _parse(tmp_path, "--loss-weighting", "inverse_frequency")
    with pytest.raises(ValueError, match="complete loss_objective"):
        cli.save_production_session_artifact(output_dir=config.output_dir, artifact_type=cli.FULL_STEP_CHECKPOINT,
            completed_epochs=0, target_epochs=1, model_path=config.model_path, backbone_store=None,
            resident_store=None, resident_optimizer=None, tokenizer=None, config=config, dataset_fingerprint="same")
    assert not config.output_dir.exists()


def test_real_cycler_resume_recomputes_identical_table_without_resetting_adam_or_cursor(tmp_path):
    original = _real_session_cycler(tmp_path, history_budget=True)
    current = SessionTrainingBatchCycler.from_samples(original.samples,
        max_history_prefix_tokens=4096, micro_batch_size=2,
        train_start_tokens=False, loss_weighting="inverse_frequency")
    config = _parse(tmp_path / "parse", "--no-train-start-tokens", "--loss-weighting", "inverse_frequency",
        "--training-mode", JOINT,
        "--max-history-prefix-tokens", "4096", "--micro-batch-size", "2",
        "--gradient-accumulation-steps", "2", "--full-save-interval-steps", "0")
    progress = SampleProgress(current.sample_fingerprint, 4, current.epoch_sample_count, 2, 2)
    objective = current.token_loss_policy.to_dict()
    phase = cli.build_training_phase(None, config=config, progress=progress, loss_objective=objective)
    state = {**progress.to_state(), "optimizer_step": 1,
        "optimizer_state_location": cli.RESIDENT_OPTIMIZER_INDEX_FILENAME,
        "training_run_id": "same-real-weighted-run", "dataset_fingerprint": current.dataset_fingerprint,
        "epoch_steps_at_save": current.epoch_step_count, "micro_batch_size": 2,
        "gradient_accumulation_steps": 2, "max_context_tokens": 4096, "max_history_prefix_tokens": 4096,
        "context_budget_kind": "history_prefix", "ordered_data_fingerprint": current.ordered_data_fingerprint,
        "input_plan_fingerprint": current.input_plan_fingerprint, "plan_resume_receipts": [],
        "sample_contract": cli.current_sample_contract(JOINT), "lora_rank": config.lora_rank,
        "lora_recipe": config.lora_recipe.to_dict(), "training_phase": phase, "train_start_tokens": False}
    # Stage a genuine tiny model/Adam fixture, then attach matching model/state profile.
    initial = _artifact(tmp_path / "source", 2, {k: v for k, v in state.items() if k != "training_phase"})
    config_path = initial.artifact_dir / "config.json"
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config["guipilot_training"].update(loss_weighting="inverse_frequency", loss_objective=objective,
        loss_mask_policy=LOSS_MASK_POLICY,
        training_options={**model_config["guipilot_training"].get("training_options", {}),
                          "loss_weighting": "inverse_frequency", "train_start_tokens": False})
    config_path.write_text(json.dumps(model_config), encoding="utf-8")
    payload = json.loads(initial.manifest_path.read_text(encoding="utf-8"))
    payload["training_state"].update(state, loss_weighting="inverse_frequency", loss_objective=objective,
                                      loss_mask_policy=LOSS_MASK_POLICY)
    initial.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    source = load_production_checkpoint_manifest(initial.artifact_dir)
    before = source.manifest_path.read_bytes()
    after_schedule_change = SessionTrainingBatchCycler.from_samples(original.samples,
        max_history_prefix_tokens=4096, micro_batch_size=4,
        train_start_tokens=False, loss_weighting="inverse_frequency")
    assert after_schedule_change.token_loss_policy.to_dict() == objective
    changed = replace(config, model_path=source.artifact_dir,
        sequence=replace(config.sequence, micro_batch_size=4),
        schedule=replace(config.schedule, gradient_accumulation_steps=3))
    prepared = cli.prepare_production_context_progress(source, config=changed, cycler=after_schedule_change,
        tokenizer=_DeterministicTokenizer(), build_config=SessionTrainingBuildConfig(
            max_history_prefix_tokens=4096, train_start_tokens=False, loss_weighting="inverse_frequency", training_mode=JOINT))
    assert prepared.progress == progress
    assert source.training_state["optimizer_step"] == 1
    assert source.manifest_path.read_bytes() == before
    assert after_schedule_change.sample_cursor == 4
    assert after_schedule_change.sample_fingerprint == original.sample_fingerprint
    assert after_schedule_change.ordered_data_fingerprint == original.ordered_data_fingerprint
    assert after_schedule_change.input_plan_fingerprint != original.input_plan_fingerprint
    assert len(prepared.plan_receipts) == 1
    with pytest.raises(RuntimeError, match="build config"):
        cli.prepare_production_context_progress(source, config=changed, cycler=after_schedule_change,
            tokenizer=_DeterministicTokenizer(), build_config=SessionTrainingBuildConfig(
                max_history_prefix_tokens=4096, train_start_tokens=False))
