"""Budget-policy changes require old-plan proof, never a dropped fingerprint."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from guipilot.data import SessionTrainingBuildConfig, build_session_training_cycler
from guipilot.sample_contract import current_sample_contract
from guipilot.training import cli
from guipilot.training.context_resume import (
    HISTORY_PREFIX, PreparedContextResume, checkpoint_context_budget_kind,
)
from guipilot.training.production_checkpoint import (
    RESIDENT_OPTIMIZER_INDEX_FILENAME, load_production_checkpoint_manifest,
    prune_previous_verified_step_checkpoints, same_checkpoint_trajectory, validate_training_output_run,
)
from guipilot.training.sample_progress import SampleProgress
from tests.test_qwen_streaming_loop import _DeterministicTokenizer, _real_session_cycler
from tests.test_sample_progress import _artifact
from tests.test_qwen_lora_resident_training import install_fake_schedule_runtime, fake_training_loop_result
from guipilot.training import qwen_lora_resident_training as training


def _setup(tmp_path, monkeypatch, *, old_step=2, old_cursor=8):
    session = _real_session_cycler(tmp_path).samples[0].turn.session_dir
    tokenizer = _DeterministicTokenizer()
    old_build = SessionTrainingBuildConfig(max_history_prefix_tokens=4096, context_budget_kind=HISTORY_PREFIX,
                                         history_frame_height=8, history_frame_width=16)
    new_build = SessionTrainingBuildConfig(max_history_prefix_tokens=4096, context_budget_kind=HISTORY_PREFIX,
                                         history_frame_height=8, history_frame_width=16)
    def build(config, b):
        return build_session_training_cycler((session,), tokenizer=tokenizer, config=config, micro_batch_size=b)
    old, new = build(old_build, 4), build(new_build, 6)
    # Both synthetic cyclers use the legacy GUI registry. Do not let a real
    # Qwen installation in the user's default directory select another protocol.
    cfg = cli.config_from_args(cli.build_arg_parser().parse_args([
        "--model-path", str(tmp_path / "fixture-model"), "--action-representation", "gui_tokens_v1",
        "--session-dir", str(session), "--output-dir", str(tmp_path / "output"), "--device", "cpu",
        "--max-history-prefix-tokens", "4096", "--micro-batch-size", "6",
        "--gradient-accumulation-steps", "16", "--full-save-interval-steps", "0", "--max-steps", "1",
    ]))
    previous = SampleProgress(old.sample_fingerprint, old_cursor, old.epoch_sample_count, old_step, old_step)
    state = dict(**previous.to_state(), training_run_id="same-ordered-route",
        dataset_fingerprint=old.dataset_fingerprint, epoch_steps_at_save=old.epoch_step_count,
        micro_batch_size=4, gradient_accumulation_steps=8, max_context_tokens=4096,
        lora_rank=cfg.lora_rank, lora_recipe=cfg.lora_recipe.to_dict(), sample_contract=current_sample_contract(),
        context_budget_kind=HISTORY_PREFIX, max_history_prefix_tokens=4096,
        sample_identity_kind="stable_decision_v1",
        ordered_data_fingerprint=old.ordered_data_fingerprint, input_plan_fingerprint=old.input_plan_fingerprint,
        plan_resume_receipts=[], optimizer_step=1, optimizer_state_location=RESIDENT_OPTIMIZER_INDEX_FILENAME)
    source = _artifact(cfg.output_dir, old_step, state)
    cfg = replace(cfg, model_path=source.artifact_dir, training_operation="continue")
    def old_factory(*args, config, micro_batch_size, **kwargs):
        return build(config, micro_batch_size)
    monkeypatch.setattr(cli, "build_session_training_cycler", old_factory)
    return SimpleNamespace(old=old, new=new, config=cfg, source=source, old_build=old_build,
                           build=new_build, tokenizer=tokenizer, factory=build)


def _prepare(env, **kwargs):
    return cli.prepare_production_context_progress(env.source, config=env.config, cycler=env.new,
                                                   tokenizer=env.tokenizer, build_config=env.build, **kwargs)


def test_current_history_plan_resumes_same_order_and_cursor_after_batch_change(tmp_path, monkeypatch):
    env = _setup(tmp_path, monkeypatch)
    before = env.source.manifest_path.read_bytes()
    result = _prepare(env)
    assert result.progress.global_step == 2 and result.progress.sample_cursor == 8
    assert result.progress.sample_fingerprint == env.new.sample_fingerprint
    assert env.new.next_batch_indices()[1] == (8, 9)  # partial B6 must not align to12
    assert env.old.ordered_data_fingerprint == env.new.ordered_data_fingerprint
    assert env.old.ordered_sample_keys == env.new.ordered_sample_keys
    assert env.old.input_plan_fingerprint != env.new.input_plan_fingerprint
    assert len(result.plan_receipts) == 1
    assert env.source.manifest_path.read_bytes() == before
    assert env.source.training_state["optimizer_step"] == 1
    assert env.source.training_state["context_budget_kind"] == HISTORY_PREFIX


@pytest.mark.parametrize("problem", ["input_plan", "sample_contract", "old_content", "Adam", "numeric_N"])
def test_migration_does_not_skip_old_plan_or_optimizer_validation(tmp_path, monkeypatch, problem):
    env = _setup(tmp_path, monkeypatch)
    state = env.source.training_state
    if problem == "input_plan":
        env.source = replace(env.source, training_state={**state, "input_plan_fingerprint": "wrong"})
    elif problem == "sample_contract":
        env.source = replace(env.source, training_state={**state, "sample_contract": None})
    elif problem == "old_content":
        env.source = replace(env.source, training_state={**state, "sample_fingerprint": "wrong"})
    elif problem == "Adam":
        env.source = replace(env.source, training_state={**state, "optimizer_step": 0})
    else:
        env.config = replace(env.config, sequence=replace(env.config.sequence, max_context_tokens=4097))
    with pytest.raises((RuntimeError, ValueError)):
        _prepare(env)


@pytest.mark.parametrize("problem", ["raw_hash", "sample_hash", "provenance"])
def test_raw_identity_is_not_replaced_with_only_target_count_or_plan_hash(tmp_path, monkeypatch, problem):
    env = _setup(tmp_path, monkeypatch)
    class Proxy:
        def __getattr__(self, name):
            if name == "ordered_data_fingerprint" and problem == "raw_hash":
                return "another-material"
            if name == "sample_fingerprint" and problem == "sample_hash":
                return "changed-ordered-content"
            if name == "has_ordered_data_provenance" and problem == "provenance":
                return False
            return getattr(env.new, name)
    with pytest.raises(RuntimeError):
        cli.prepare_production_context_progress(env.source, config=env.config, cycler=Proxy(),
                                                tokenizer=env.tokenizer, build_config=env.build)


def test_new_history_protocol_locks_budget_and_plan_but_not_B_G(tmp_path, monkeypatch):
    env = _setup(tmp_path, monkeypatch)
    result = _prepare(env)
    progress = result.progress.advance(10)
    state = {**env.source.training_state, **progress.to_state(), **result.checkpoint_fields(),
             "micro_batch_size": 6, "gradient_accumulation_steps": 16, "optimizer_step": 2,
             "dataset_fingerprint": env.new.dataset_fingerprint, "epoch_steps_at_save": env.new.epoch_step_count}
    latest = _artifact(env.config.output_dir, 3, state, completed=1)
    assert same_checkpoint_trajectory(env.source, latest)
    cfg = replace(env.config, model_path=latest.artifact_dir,
                  sequence=replace(env.config.sequence, micro_batch_size=2),
                  schedule=replace(env.config.schedule, gradient_accumulation_steps=8), target_epochs=2)
    new = env.factory(env.build, 2)
    restored = cli.prepare_production_context_progress(latest, config=cfg, cycler=new,
        tokenizer=env.tokenizer, build_config=env.build)
    assert restored.progress.global_step == 3 and restored.progress.sample_cursor == 10
    assert restored.progress.completed_epochs == 1 and restored.progress.current_epoch_step == 0
    assert new.next_batch_indices()[1] == (0, 1)
    assert len(restored.plan_receipts) == len(result.plan_receipts) + 2
    assert latest.training_state["optimizer_step"] == 2
    for field, value in (("ordered_data_fingerprint", "changed"), ("input_plan_fingerprint", "changed"),
                         ("max_history_prefix_tokens", 4097)):
        corrupt = replace(latest, training_state={**latest.training_state, field: value})
        with pytest.raises((ValueError, RuntimeError)):
            cli.prepare_production_context_progress(corrupt, config=cfg, cycler=new,
                tokenizer=env.tokenizer, build_config=env.build)


def test_plan_receipt_protects_live_total_source_then_allows_success_cleanup(tmp_path, monkeypatch):
    env = _setup(tmp_path, monkeypatch)
    older = _artifact(env.config.output_dir, 1, {**env.source.training_state,
        **SampleProgress(env.old.sample_fingerprint, 4, 10, 1, 1).to_state()})
    result = _prepare(env)
    assert len(result.plan_receipts) == 2
    assert env.new.sample_cursor == 8  # sibling verification cannot leave the main cursor at4
    p = result.progress.advance(10)
    latest = _artifact(env.config.output_dir, 3, {**env.source.training_state, **p.to_state(),
        **result.checkpoint_fields(), "optimizer_step": 2}, completed=1)
    validate_training_output_run(env.config.output_dir, resume=latest)
    assert set(prune_previous_verified_step_checkpoints(env.config.output_dir, keep=latest,
        protected_artifact_dirs=(env.source.artifact_dir,))) == {older.artifact_dir}
    assert env.source.artifact_dir.exists()
    assert prune_previous_verified_step_checkpoints(env.config.output_dir, keep=latest) == (env.source.artifact_dir,)
    assert [p.name for p in env.config.output_dir.glob("step-*")] == ["step-000000003"]


@pytest.mark.parametrize("partial", [
    {"ordered_data_fingerprint": "raw"}, {"max_history_prefix_tokens": 4096},
    {"context_budget_kind": "unknown"}, {"input_plan_fingerprint": "plan"}, {"plan_resume_receipts": []},
])
def test_partial_new_budget_cannot_be_silently_decoded_as_old_total(tmp_path, monkeypatch, partial):
    env = _setup(tmp_path, monkeypatch)
    old_state = {k: v for k, v in env.source.training_state.items() if k not in (
        "context_budget_kind", "max_history_prefix_tokens", "ordered_data_fingerprint",
        "input_plan_fingerprint", "plan_resume_receipts", "sample_contract")}
    corrupt = replace(env.source, training_state={**old_state, **partial})
    with pytest.raises(ValueError):
        checkpoint_context_budget_kind(corrupt.training_state)
    with pytest.raises((ValueError, RuntimeError)):
        cli.prepare_production_context_progress(corrupt, config=env.config, cycler=env.new,
            tokenizer=env.tokenizer, build_config=env.build)


def test_cli_alias_is_only_new_command_history_budget_and_rejects_conflicts(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(cli.LOG, "warning", lambda *args: warnings.append(args))
    parser = cli.build_arg_parser()
    parser.set_defaults(output_dir=tmp_path / "out")
    cfg = cli.config_from_args(parser.parse_args(["--dry-run", "--max-context-tokens", "8192"]))
    assert cfg.context_budget_kind == HISTORY_PREFIX and cfg.max_history_prefix_tokens == 8192 and warnings
    assert cli.config_from_args(parser.parse_args(["--dry-run"])).max_history_prefix_tokens == 32768
    with pytest.raises(ValueError, match="conflicts"):
        cli.config_from_args(parser.parse_args(["--dry-run", "--max-context-tokens", "8192", "--max-history-prefix-tokens", "4096"]))


def test_actual_checkpoint_state_carries_explicit_plan_evidence_not_a_rewritten_source(tmp_path, monkeypatch):
    env = _setup(tmp_path, monkeypatch)
    result = _prepare(env)
    p = result.progress.advance(10)
    state = {**env.source.training_state, **p.to_state(), **result.checkpoint_fields(), "optimizer_step": 2}
    latest = _artifact(env.config.output_dir, 3, state, completed=1)
    raw = json.loads(latest.manifest_path.read_text())
    assert raw["training_state"]["plan_resume_receipts"] == list(result.plan_receipts)
    assert load_production_checkpoint_manifest(latest.artifact_dir).training_state["sample_cursor"] == 10
    assert json.loads(env.source.manifest_path.read_text())["training_state"]["context_budget_kind"] == HISTORY_PREFIX


def test_full_CLI_saves_new_budget_evidence_before_retiring_old_total_source(tmp_path, monkeypatch):
    env = _setup(tmp_path, monkeypatch)
    source_bytes = env.source.manifest_path.read_bytes()
    config_path = env.source.artifact_dir / "config.json"
    source_config = json.loads(config_path.read_text())
    source_config["text_config"]["max_position_embeddings"] = 8192
    config_path.write_text(json.dumps(source_config))
    real_config = SessionTrainingBuildConfig
    def small_visual_config(*args, **kwargs):
        kwargs.setdefault("history_frame_height", 8)
        kwargs.setdefault("history_frame_width", 16)
        return real_config(*args, **kwargs)
    monkeypatch.setattr(cli, "SessionTrainingBuildConfig", small_visual_config)
    monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda _: env.tokenizer)
    runtime, builds = install_fake_schedule_runtime(monkeypatch)
    consumed = []
    def execute(**kwargs):
        assert kwargs["metrics_step_offset"] == 2
        assert kwargs["steps"] == 1  # only samples8,9 remain in this epoch
        assert builds[-1]["model_path"] == env.source.artifact_dir
        cycler = kwargs["text_pair_cycler"]
        cursor, indices = cycler.next_batch_indices()
        assert cursor == 8 and indices == (8, 9)
        consumed.extend(indices)
        cycler.commit_batch_indices(cursor, indices)
        runtime.resident_optimizer.checkpoint_step = 2  # source Adam1, one complete short window
        kwargs["on_step_complete"](3, True)
        return fake_training_loop_result(kwargs["metrics_jsonl_path"], steps=1, losses=(1.0,))
    monkeypatch.setattr(training, "run_qwen_lora_resident_training_loop", execute)
    saved = []
    def export(**kwargs):
        assert env.source.manifest_path.read_bytes() == source_bytes
        assert env.source.artifact_dir.exists()
        p = kwargs["sample_progress"]
        state = {**env.source.training_state, **p.to_state(), **kwargs["context_resume"].checkpoint_fields(),
            "dataset_fingerprint": kwargs["dataset_fingerprint"], "epoch_steps_at_save": kwargs["epoch_steps"],
            "micro_batch_size": 6, "gradient_accumulation_steps": 16, "optimizer_step": 2,
            "training_phase": kwargs["training_phase"]}
        result = _artifact(kwargs["output_dir"], kwargs["global_step"], state, completed=kwargs["completed_epochs"])
        saved.append(result)
        return result
    monkeypatch.setattr(cli, "save_production_session_artifact", export)
    assert cli.run_qwen_production_session_train_locked(env.config) == 0
    assert consumed == [8, 9] and runtime.closed
    assert len(saved) == 1 and saved[0].global_step == 3
    assert saved[0].training_state["sample_cursor"] == 10 and saved[0].training_state["optimizer_step"] == 2
    assert saved[0].training_state["context_budget_kind"] == HISTORY_PREFIX
    assert saved[0].training_state["training_phase"]["model_max_position_embeddings"] == 8192
    assert same_checkpoint_trajectory(env.source, saved[0])
    assert not env.source.artifact_dir.exists() and saved[0].artifact_dir.exists()


@pytest.mark.parametrize("problem", ["missing_context", "future_K", "future_S", "wrong_limit", "wrong_fp", "wrong_epoch_N"])
def test_real_checkpoint_writer_rejects_invalid_plan_evidence_before_any_export_or_mkdir(
    tmp_path, monkeypatch, problem,
):
    output = tmp_path / "must-not-be-created"
    config = cli.config_from_args(cli.build_arg_parser().parse_args([
        "--dry-run", "--model-path", str(tmp_path / "unused-source"), "--output-dir", str(output),
        "--max-history-prefix-tokens", "4096",
    ]))
    current = SampleProgress("same-plan", 8, 10, 4, 4)
    context = PreparedContextResume(SampleProgress("same-plan", 3, 10, 2, 2), (), (), "raw-data", "input-plan", 4096)
    if problem == "missing_context":
        context = None
    elif problem == "future_K":
        context = replace(context, progress=SampleProgress("same-plan", 7, 10, 5, 5))
    elif problem == "future_S":
        context = replace(context, progress=SampleProgress("same-plan", 9, 10, 3, 3))
    elif problem == "wrong_limit":
        context = replace(context, max_history_prefix_tokens=4097)
    elif problem == "wrong_fp":
        context = replace(context, progress=SampleProgress("another-plan", 3, 10, 2, 2))
    else:
        context = replace(context, progress=SampleProgress("same-plan", 3, 12, 2, 2))
    touched = []
    def forbidden(*args, **kwargs):
        touched.append(True)
        pytest.fail("writer touched an output/export path before rejecting invalid evidence")
    for name in ("production_checkpoint_dir", "save_parameter_stores_hf_folder",
                 "save_named_tensor_state_hf_folder", "_copy_model_metadata_files", "save_production_checkpoint_manifest"):
        monkeypatch.setattr(cli, name, forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    with pytest.raises(ValueError, match="evidence"):
        # Use the real public writer, not a mocked callback/exporter. Dummy
        # stores must never be inspected: rejection precedes all filesystem I/O.
        cli.save_production_session_artifact(
            output_dir=output, artifact_type=cli.FULL_STEP_CHECKPOINT,
            completed_epochs=0, target_epochs=1, model_path=config.model_path,
            backbone_store=object(), resident_store=object(), resident_optimizer=object(),
            tokenizer=object(), config=config, current_epoch_step=4, global_step=4, epoch_steps=5,
            dataset_fingerprint="unused", sample_progress=current, context_resume=context,
        )
    assert not touched and not output.exists()
