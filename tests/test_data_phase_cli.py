"""Explicit dataset changes keep Adam/global steps without weakening strict resume."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from guipilot.data import SessionTrainingBuildConfig
from guipilot.sample_contract import current_sample_contract
from guipilot.training import cli
from guipilot.training.context_resume import HISTORY_PREFIX
from guipilot.training.data_phase import validate_data_phase_receipts
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.sample_progress import SampleProgress
from tests.test_sample_progress import _artifact
from tests.test_training_cli import (
    FakeCheckpointOptimizer, FakeFullQwenStoreRoot, FakeTokenizer, checked_schedule_mock,
)


@pytest.fixture(autouse=True)
def _restore_training_logging():
    logger = cli.LOG
    handlers, level, propagate, disabled = tuple(logger.handlers), logger.level, logger.propagate, logger.disabled
    try:
        yield
    finally:
        for handler in tuple(logger.handlers):
            logger.removeHandler(handler)
            if handler not in handlers:
                handler.close()
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate, logger.disabled = propagate, disabled


class _NewCycler:
    sample_contract = current_sample_contract()
    context_budget_kind = HISTORY_PREFIX
    has_ordered_data_provenance = True
    max_history_prefix_tokens = 4096
    sample_fingerprint = "1" * 64
    ordered_data_fingerprint = "2" * 64
    input_plan_fingerprint = "3" * 64
    dataset_fingerprint = "4" * 64
    epoch_sample_count = 6
    epoch_step_count = 3
    samples = tuple(range(6))

    def __init__(self):
        self.sample_cursor = 0

    def seek_sample_cursor(self, cursor):
        self.sample_cursor = cursor

    def remaining_batch_count(self, target):
        return (target * self.epoch_sample_count - self.sample_cursor + 1) // 2


def _fixture(tmp_path):
    source_dir = tmp_path / "source-run" / "step-000000004"
    config = cli.config_from_args(cli.build_arg_parser().parse_args([
        "--model-path", str(source_dir), "--output-dir", str(tmp_path / "new-run"),
        "--session-dir", str(tmp_path / "new-recording"), "--device", "cpu",
        "--max-history-prefix-tokens", "4096", "--micro-batch-size", "2",
        "--gradient-accumulation-steps", "3", "--full-save-interval-steps", "0",
        "--target-epochs", "1",
    ]))
    progress = SampleProgress("a" * 64, 10, 10, 4, 0)
    state = dict(**progress.to_state(), training_run_id="source-run", dataset_fingerprint="d" * 64,
        epoch_steps_at_save=4, micro_batch_size=4, gradient_accumulation_steps=2,
        max_context_tokens=4096, max_history_prefix_tokens=4096, context_budget_kind=HISTORY_PREFIX,
        ordered_data_fingerprint="b" * 64, input_plan_fingerprint="c" * 64, plan_resume_receipts=[],
        lora_rank=config.lora_rank, lora_recipe=config.lora_recipe.to_dict(), supervision_policy="all",
        history_turn_sample_ratio=1.0, optimizer_step=2,
        optimizer_state_location=cli.RESIDENT_OPTIMIZER_INDEX_FILENAME)
    source = _artifact(source_dir.parent, 4, state, completed=1)
    config = replace(config, start_new_data_phase=True)
    (source_dir / "config.json").write_text(json.dumps({"guipilot_training": {
        "version": 1, "lora_recipe": config.lora_recipe.to_dict(),
    }}), encoding="utf-8")
    return SimpleNamespace(source=source, config=config, cycler=_NewCycler(),
                           build=SessionTrainingBuildConfig(max_history_prefix_tokens=4096))


def _prepare(env):
    return cli.prepare_new_data_phase_progress(env.source, config=env.config, cycler=env.cycler,
        build_config=env.build, training_run_id="new-run", data_phase_id="new-data-phase")


def _new_state(env, prepared, receipts, progress, adam=3):
    source_state = {k: v for k, v in env.source.training_state.items()
                    if k not in ("supervision_policy", "history_turn_sample_ratio")}
    return {**source_state, **progress.to_state(), **prepared.checkpoint_fields(),
            "sample_contract": current_sample_contract(),
            "training_run_id": "new-run", "data_phase_id": "new-data-phase",
            "data_phase_receipts": list(receipts), "optimizer_step": adam,
            "dataset_fingerprint": env.cycler.dataset_fingerprint,
            "epoch_steps_at_save": env.cycler.epoch_step_count, "gradient_window_complete": True}


def test_start_continue_replace_the_retired_new_phase_flag(tmp_path):
    parser = cli.build_arg_parser()
    parser.set_defaults(output_dir=tmp_path / "out")
    assert not cli.config_from_args(parser.parse_args(["--dry-run"])).start_new_data_phase
    with pytest.raises(ValueError, match="已移除"):
        cli.config_from_args(parser.parse_args(["--dry-run", "--start-new-data-phase"]))
    config = cli.config_from_args(parser.parse_args(["--dry-run"]))
    assert config.training_operation == "start" and config.inherit_optimizer
    with pytest.raises(ValueError, match="bool"):
        replace(config, start_new_data_phase=1).validate()


def test_new_dataset_resets_only_local_progress_and_binds_actual_content(tmp_path):
    env = _fixture(tmp_path)
    before = env.source.manifest_path.read_bytes()
    old_state = dict(env.source.training_state)
    env.cycler.sample_cursor = 4
    prepared, receipts = _prepare(env)
    p = prepared.progress
    assert (p.global_step, p.dataset_start_global_step, p.stage_microsteps) == (4, 4, 0)
    assert (p.sample_cursor, p.completed_epochs, p.current_epoch_step, env.cycler.sample_cursor) == (0, 0, 0, 0)
    assert p.sample_fingerprint == env.cycler.sample_fingerprint
    assert prepared.legacy_receipts == prepared.plan_receipts == ()
    receipt = receipts[-1]
    assert receipt["source_manifest_sha256"] == hashlib.sha256(before).hexdigest()
    assert receipt["source"]["optimizer_step"] == 2
    assert receipt["source"]["sample_cursor"] == 10
    assert receipt["target"]["training_run_id"] == "new-run"
    assert receipt["target"]["data_phase_id"] == "new-data-phase"
    assert receipt["target"]["dataset_fingerprint"] == env.cycler.dataset_fingerprint
    assert env.source.manifest_path.read_bytes() == before and env.source.training_state == old_state


@pytest.mark.parametrize("problem", ["base", "unverified", "unfinished", "Adam", "ranks", "layout", "source_changed"])
def test_explicit_flag_does_not_bypass_source_or_structure_validation(tmp_path, problem):
    env = _fixture(tmp_path)
    source, config = env.source, env.config
    if problem == "base":
        source = None
    elif problem == "unverified":
        source = replace(source, verified=False)
    elif problem == "unfinished":
        source = replace(source, training_state={**source.training_state, "gradient_window_complete": False})
    elif problem == "Adam":
        index = source.artifact_dir / cli.RESIDENT_OPTIMIZER_INDEX_FILENAME
        payload = json.loads(index.read_text())
        payload["metadata"]["optimizer_step"] = 0
        index.write_text(json.dumps(payload), encoding="utf-8")
    elif problem == "ranks":
        config = replace(config, expert_lora_rank=config.expert_lora_rank + 1)
    elif problem == "layout":
        (source.artifact_dir / "config.json").write_text("{}", encoding="utf-8")
    else:
        payload = json.loads(source.manifest_path.read_text())
        payload["global_step"] = 5
        source.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError)):
        cli.validate_new_data_phase_start(config, source)


@pytest.mark.parametrize("problem", [
    "occupied", "old_metrics", "external_metrics", "source_ancestor", "source_descendant", "material", "foreign_lock",
])
def test_new_phase_requires_independent_empty_output_and_new_metrics(tmp_path, problem):
    env = _fixture(tmp_path)
    config = env.config
    if problem == "source_ancestor":
        config = replace(config, output_dir=env.source.artifact_dir.parent)
    elif problem == "source_descendant":
        config = replace(config, output_dir=env.source.artifact_dir / "child")
    elif problem == "material":
        config = replace(config, output_dir=config.session_dirs[0] / "child")
    elif problem == "external_metrics":
        config = replace(config, metrics_jsonl=tmp_path / "external-new-metrics.jsonl")
    else:
        config.output_dir.mkdir()
        if problem == "occupied":
            (config.output_dir / "old-output.txt").write_text("old", encoding="utf-8")
        elif problem == "old_metrics":
            (config.output_dir / "qwen-production-session-metrics.jsonl").write_text("", encoding="utf-8")
        else:
            (config.output_dir / "training.lock").write_text(json.dumps({
                "pid": -1, "kind": "gui-vla-production-train",
            }), encoding="utf-8")
    with pytest.raises(RuntimeError):
        cli.validate_new_data_phase_start(config, env.source)


def test_empty_output_with_only_current_training_lock_is_accepted(tmp_path):
    env = _fixture(tmp_path)
    with cli._production_training_output_lock(env.config.output_dir):
        payload, digest = cli.validate_new_data_phase_start(env.config, env.source)
        assert payload["global_step"] == 4 and len(digest) == 64
        _prepare(env)


def test_cli_rejects_source_overlap_before_output_lock_or_device_resolution(tmp_path, monkeypatch):
    env = _fixture(tmp_path)
    forbidden_output = env.source.artifact_dir / "must-not-be-created"
    config = replace(env.config, output_dir=forbidden_output)
    monkeypatch.setattr(cli, "config_from_args", lambda _: config)
    def forbidden(*args, **kwargs):
        pytest.fail("invalid data phase reached device resolution or output mutation")
    monkeypatch.setattr(cli, "_resolve_device", forbidden)
    monkeypatch.setattr(cli, "_production_training_output_lock", forbidden)
    with pytest.raises(RuntimeError, match="overlap"):
        cli.main(["--start-new-data-phase"])
    assert not forbidden_output.exists()


def test_default_resume_still_rejects_retired_contract_after_flag_was_used(tmp_path):
    env = _fixture(tmp_path)
    _prepare(env)
    with pytest.raises(RuntimeError, match="开始训练"):
        cli.prepare_production_context_progress(env.source, config=replace(env.config, start_new_data_phase=False),
            cycler=env.cycler, tokenizer=object(), build_config=env.build)


def test_saved_new_stage_strictly_resumes_local_cursor_and_origin_without_old_source(tmp_path):
    env = _fixture(tmp_path)
    prepared, receipts = _prepare(env)
    progress = prepared.progress.advance(2)
    latest = _artifact(env.config.output_dir, progress.global_step,
                       _new_state(env, prepared, receipts, progress))
    env.source.manifest_path.unlink()  # provenance must not become a live dependency
    cfg = replace(env.config, model_path=latest.artifact_dir, start_new_data_phase=False,
                  sequence=replace(env.config.sequence, micro_batch_size=4),
                  schedule=replace(env.config.schedule, gradient_accumulation_steps=1))
    result = cli.prepare_production_context_progress(latest, config=cfg, cycler=env.cycler,
                                                   tokenizer=object(), build_config=env.build)
    assert result.progress == progress and env.cycler.sample_cursor == 2
    assert result.progress.dataset_start_global_step == 4
    assert validate_data_phase_receipts(latest.training_state, global_step=5, completed_epochs=0) == receipts
    for field in ("sample_fingerprint", "ordered_data_fingerprint", "input_plan_fingerprint"):
        bad = replace(latest, training_state={**latest.training_state, field: "f" * 64})
        with pytest.raises((RuntimeError, ValueError)):
            cli.prepare_production_context_progress(bad, config=cfg, cycler=env.cycler,
                                                   tokenizer=object(), build_config=env.build)


def test_real_writer_keeps_phase_receipts_in_state_and_config_and_clears_one_shot_option(tmp_path, monkeypatch):
    env = _fixture(tmp_path)
    prepared, receipts = _prepare(env)
    progress = prepared.progress.advance(2)
    full = CpuMasterParameterStore.from_model(FakeFullQwenStoreRoot(), dtype=torch.float32)
    backbone = full.subset(name for name in full.names if ".layers." in name)
    resident = full.subset(name for name in full.names if ".layers." not in name)
    monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: SimpleNamespace(
        names=tuple(name.removeprefix("qwen.") for name in full.names if name.startswith("qwen."))))
    optimizer = FakeCheckpointOptimizer()
    optimizer.checkpoint_step = 3
    optimizer.artifact_config_fragment = {"guipilot_training": {
        "version": 1, "lora_recipe": env.config.lora_recipe.to_dict(),
        "training_options": {"start_new_data_phase": True},
    }}
    saved = cli.save_production_session_artifact(
        output_dir=env.config.output_dir, artifact_type=cli.FULL_STEP_CHECKPOINT,
        completed_epochs=0, target_epochs=1, model_path=env.config.model_path,
        backbone_store=backbone, resident_store=resident, resident_optimizer=optimizer,
        tokenizer=FakeTokenizer(), config=env.config, current_epoch_step=1, global_step=5,
        epoch_steps=3, dataset_fingerprint=env.cycler.dataset_fingerprint, training_run_id="new-run",
        sample_progress=progress, context_resume=prepared, data_phase_id="new-data-phase",
        data_phase_receipts=receipts)
    state = saved.training_state
    assert saved.verified and state["global_step"] == 5 and state["sample_cursor"] == 2
    assert state["optimizer_step"] == 3 and state["dataset_start_global_step"] == 4
    assert state["data_phase_receipts"] == list(receipts)
    exported = json.loads((saved.artifact_dir / "config.json").read_text())["guipilot_training"]
    assert exported["data_phase_receipts"] == list(receipts) and exported["data_phase_id"] == "new-data-phase"
    assert exported["training_options"]["start_new_data_phase"] is False
    assert state["sample_contract"] == exported["sample_contract"] == current_sample_contract()
    assert "supervision_policy" not in state and "history_turn_sample_ratio" not in state


def test_current_contract_has_identity_and_pruning_never_consumes_old_weight_source(tmp_path):
    from guipilot.training.production_checkpoint import (
        checkpoint_run_identity, prune_previous_verified_step_checkpoints, same_checkpoint_trajectory,
    )
    env = _fixture(tmp_path)
    prepared, receipts = _prepare(env)
    first_progress = prepared.progress.advance(2)
    first = _artifact(env.config.output_dir, 5, _new_state(env, prepared, receipts, first_progress), completed=0)
    final_progress = first_progress.advance(4)
    final = _artifact(env.config.output_dir, 6,
        _new_state(env, prepared, receipts, final_progress, adam=4), completed=0)
    assert checkpoint_run_identity(final)[0] == "decision_spans"
    assert same_checkpoint_trajectory(first, final)
    assert not same_checkpoint_trajectory(env.source, final)
    assert prune_previous_verified_step_checkpoints(env.config.output_dir, keep=final,
        protected_artifact_dirs=(first.artifact_dir,)) == ()
    assert prune_previous_verified_step_checkpoints(env.config.output_dir, keep=final) == (first.artifact_dir,)
    assert env.source.artifact_dir.exists() and final.artifact_dir.exists()


@pytest.mark.parametrize("mutation", ["missing", "bool_version", "old_timing", "retired_field"])
def test_current_contract_resume_refuses_missing_or_changed_semantics_before_reusing_cursor(tmp_path, mutation):
    env = _fixture(tmp_path)
    prepared, receipts = _prepare(env)
    progress = prepared.progress.advance(2)
    state = _new_state(env, prepared, receipts, progress)
    valid = _artifact(env.config.output_dir, 5, state, completed=0)
    if mutation == "missing":
        state.pop("sample_contract")
    elif mutation == "bool_version":
        state["sample_contract"] = {**current_sample_contract(), "version": True}
    elif mutation == "old_timing":
        state["sample_contract"] = {**current_sample_contract(), "action_dt_semantics": "before_action"}
    else:
        state["history_turn_sample_ratio"] = 1.0
    bad = replace(valid, training_state=state)
    with pytest.raises(RuntimeError):
        cli.prepare_production_context_progress(bad, config=replace(env.config, start_new_data_phase=False),
            cycler=env.cycler, tokenizer=object(), build_config=env.build)


def test_production_entrypoint_uses_new_dataset_plan_not_completed_source_epoch(tmp_path, monkeypatch):
    env = _fixture(tmp_path)
    before = env.source.manifest_path.read_bytes()
    monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda _: object())
    monkeypatch.setattr(cli, "build_session_training_cycler", lambda *args, **kwargs: env.cycler)
    calls = []

    def train(**kwargs):
        assert kwargs["total_steps"] == 3 and kwargs["metrics_total_target_steps"] == 7
        assert kwargs["initial_global_step"] == kwargs["initial_dataset_start_global_step"] == 4
        assert kwargs["initial_completed_epochs"] == kwargs["initial_epoch_step"] == 0
        assert Path(kwargs["model_path"]) == env.source.artifact_dir
        assert kwargs["metrics_phase"]["data_phase_id"]
        assert kwargs["metrics_phase"]["dataset_start_global_step"] == 4
        env.cycler.sample_cursor = 6
        kwargs["on_fixed_step_complete"](1, 0, 7, None, None, None, None)
        return SimpleNamespace(metrics_path=kwargs["metrics_jsonl_path"], losses=(2., 1.5, 1.))

    def export(**kwargs):
        calls.append(kwargs)
        p = kwargs["sample_progress"]
        assert (p.global_step, p.dataset_start_global_step, p.sample_cursor, p.completed_epochs) == (7, 4, 6, 1)
        source_state = {k: v for k, v in env.source.training_state.items()
                        if k not in ("supervision_policy", "history_turn_sample_ratio")}
        state = {**source_state, **p.to_state(), **kwargs["context_resume"].checkpoint_fields(),
                 "sample_contract": current_sample_contract(),
                 "train_start_tokens": kwargs["config"].train_start_tokens,
                     "action_protocol": kwargs["action_protocol"].to_dict(),
                 "training_phase": kwargs["training_phase"],
                 "training_run_id": kwargs["training_run_id"], "data_phase_id": kwargs["data_phase_id"],
                 "data_phase_receipts": list(kwargs["data_phase_receipts"]), "optimizer_step": 3,
                 "dataset_fingerprint": env.cycler.dataset_fingerprint}
        assert state["training_run_id"] != "source-run"
        return _artifact(env.config.output_dir, 7, state, completed=1)

    monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(train))
    monkeypatch.setattr(cli, "save_production_session_artifact", export)
    assert cli.run_qwen_production_session_train_locked(env.config) == 0
    assert len(calls) == 1 and env.source.manifest_path.read_bytes() == before
