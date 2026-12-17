from __future__ import annotations

from dataclasses import replace
import json

import pytest
import torch
from torch import nn

from guipilot.data.session_training import SessionTrainingBatchCycler, SessionTrainingBuildConfig
from guipilot.training import cli
from guipilot.training.metrics import TrainingMetricsRecord
from guipilot.training.metrics_recovery import recover_canonical_training_metrics
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (
    FULL_STEP_CHECKPOINT, RESIDENT_OPTIMIZER_INDEX_FILENAME,
    RESIDENT_OPTIMIZER_STATE_FORMAT, RESIDENT_OPTIMIZER_STATE_VERSION,
    checkpoint_run_identity, load_production_checkpoint_manifest, same_checkpoint_trajectory,
    save_named_tensor_state_hf_folder, save_parameter_store_hf_folder, save_production_checkpoint_manifest,
    prune_previous_verified_step_checkpoints, validate_training_output_run,
)
from guipilot.training.sample_progress import SampleProgress, sample_progress_from_state
from guipilot.training.context_resume import HISTORY_PREFIX
from guipilot.sample_contract import current_sample_contract
from guipilot.model_training_mode import JOINT
from guipilot.models.gui_tokens import GuiTokenSchema
from tests.test_qwen_streaming_loop import _real_session_cycler, _DeterministicTokenizer
from tests.test_qwen_lora_resident_training import install_fake_schedule_runtime, fake_training_loop_result
from guipilot.training import qwen_lora_resident_training as training


def test_progress_counts_actual_microsteps_and_samples_independently_across_schedule_changes():
    progress = SampleProgress("content", 3, 10, 2, 2)
    progress = progress.advance(7).advance(10)
    assert (progress.sample_cursor, progress.global_step, progress.completed_epochs, progress.current_epoch_step) == (10, 4, 1, 0)
    # The next epoch may use B2 without mapping old global steps to its plan.
    progress = progress.advance(12)
    assert progress.global_step == 5 and progress.current_epoch_step == 1
    assert sample_progress_from_state(progress.to_state(), completed_epochs=1, global_step=5) == progress


@pytest.mark.parametrize("kwargs", [
    {"sample_cursor": True}, {"epoch_sample_count": 0}, {"global_step": -1},
    {"current_epoch_step": 4}, {"sample_cursor": 0},
])
def test_invalid_progress_is_not_silently_coerced(kwargs):
    values = dict(sample_fingerprint="content", sample_cursor=3, epoch_sample_count=10, global_step=2, current_epoch_step=2)
    values.update(kwargs)
    with pytest.raises(ValueError):
        SampleProgress(**values)


def _config(tmp_path, session, b=2, g=2, source=None, target=1):
    args = ["--session-dir", str(session), "--output-dir", str(tmp_path / "output"),
            "--device", "cpu", "--micro-batch-size", str(b), "--gradient-accumulation-steps", str(g),
            "--max-history-prefix-tokens", "4096", "--full-save-interval-steps", "0", "--max-steps", "4",
            "--target-epochs", str(target), "--training-mode", JOINT]
    if source is not None or (tmp_path / "output").exists():
        args += ["--training-operation", "continue"]
    if source is not None:
        args += ["--model-path", str(source)]
    return cli.config_from_args(cli.build_arg_parser().parse_args(args))


def _fixture(tmp_path, monkeypatch):
    old = _real_session_cycler(tmp_path, history_budget=True)
    # Force a short old B2 batch: legacy step2 consumed exactly 3, NOT 2*2.
    samples = tuple(replace(s, continuous_segment_id=0 if i < 3 else 1,
                            has_uncropped_history_metadata=False) for i, s in enumerate(old.samples))
    def build(*args, micro_batch_size=2, **kwargs):
        return SessionTrainingBatchCycler.from_samples(samples, max_history_prefix_tokens=4096, micro_batch_size=micro_batch_size)
    monkeypatch.setattr(cli, "build_session_training_cycler", build)
    return samples, build


def _artifact(root, step, state, completed=0):
    if "training_mode" not in state and isinstance(state.get("sample_contract"), dict):
        state = {**state, "training_mode": state["sample_contract"]["training_mode"]}
    if isinstance(state.get("sample_contract"), dict) and state["sample_contract"].get("version") == 3 and state.get("progress_format") == "sample_cursor":
        state = {"sample_identity_kind": "stable_decision_v1", **state}
    if state.get("progress_format") == "sample_cursor":
        state = {**state, "gradient_window_complete": True}
    directory = root / f"step-{step:09d}"
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps({
            "model_type": "qwen3_5", "text_config": {"hidden_size": 8, "num_hidden_layers": 2,
                "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 16,
                "layer_types": ["full_attention", "full_attention"], "vocab_size": 16,
                "max_position_embeddings": 65536}, "vision_config": {"out_hidden_size": 8},
            "guipilot_training": {"version": 1, "lora_recipe": state.get("lora_recipe"),
                                  "training_mode": state.get("training_mode", "joint"),
                                  "training_options": {"training_mode": state.get("training_mode", "joint")},
                                  "action_protocol": state.get("action_protocol"),
                                  **({"token_schema": GuiTokenSchema().to_dict()}
                                     if state.get("action_protocol") is not None else {})},
        }), encoding="utf-8")
    weights = save_parameter_store_hf_folder(directory, CpuMasterParameterStore.from_model(nn.Linear(1, 1), dtype=torch.float32))
    optimizer = save_named_tensor_state_hf_folder(directory, {"exp_avg.x": torch.tensor([.25]), "exp_avg_sq.x": torch.tensor([.5])},
        index_filename=RESIDENT_OPTIMIZER_INDEX_FILENAME, shard_prefix="optimizer",
        metadata={"optimizer_step": state["optimizer_step"], "optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
                  "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION})
    save_production_checkpoint_manifest(directory, artifact_type=FULL_STEP_CHECKPOINT,
        completed_epochs=completed, target_epochs=2, global_step=step, weight_files=(*weights, *optimizer),
        full_weight_coverage=True, tokenizer={}, training_state=state)
    return load_production_checkpoint_manifest(directory)


def _legacy(tmp_path, cycler, config):
    # Shared historical helper name; an earlier CURRENT-contract B2 boundary,
    # not permission to reconstruct a retired all-sampler plan.
    state = dict(training_run_id="same-real-trajectory", dataset_fingerprint=cycler.dataset_fingerprint,
        global_step=2, current_epoch_step=2, epoch_steps_at_save=cycler.epoch_step_count,
        micro_batch_size=2, gradient_accumulation_steps=2, max_context_tokens=4096,
        lora_rank=config.lora_rank, lora_recipe=config.lora_recipe.to_dict(),
        sample_contract=current_sample_contract(JOINT), max_history_prefix_tokens=4096, context_budget_kind=HISTORY_PREFIX,
        ordered_data_fingerprint=cycler.ordered_data_fingerprint, input_plan_fingerprint=cycler.input_plan_fingerprint,
        plan_resume_receipts=[],
        optimizer_step=1, optimizer_state_location=RESIDENT_OPTIMIZER_INDEX_FILENAME)
    state.update(SampleProgress(cycler.sample_fingerprint, 3, len(cycler.samples), 2, 2).to_state())
    return _artifact(config.output_dir, 2, state)


def test_current_short_batch_resume_uses_saved_samples_not_step_times_B(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    old_config = _config(tmp_path, samples[0].turn.session_dir)
    artifact = _legacy(tmp_path, build(micro_batch_size=2), old_config)
    config = _config(tmp_path, samples[0].turn.session_dir, b=4, g=16, source=artifact.artifact_dir)
    current = build(micro_batch_size=4)
    progress, receipts = cli.prepare_production_resume_progress(artifact, config=config, cycler=current,
        tokenizer=_DeterministicTokenizer(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    assert progress.sample_cursor == current.sample_cursor == 3
    assert progress.global_step == progress.current_epoch_step == 2
    assert current.next_batch_indices()[1] == (3, 4, 5, 6)
    assert receipts == ()
    assert artifact.training_state["optimizer_step"] == 1
    assert json.loads(artifact.manifest_path.read_text())["training_state"]["progress_format"] == "sample_cursor"


@pytest.mark.parametrize("field,value", [("global_step", 3), ("ordered_data_fingerprint", "bad"), ("optimizer_step", 2),
                                        ("max_context_tokens", 8192), ("supervision_policy", "keyframes")])
def test_legacy_corruption_or_changed_locked_plan_never_produces_receipt(tmp_path, monkeypatch, field, value):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    artifact = _legacy(tmp_path, build(), config)
    bad = replace(artifact, training_state={**artifact.training_state, field: value})
    with pytest.raises((RuntimeError, ValueError)):
        cli.prepare_production_resume_progress(bad, config=config, cycler=build(),
            tokenizer=_DeterministicTokenizer(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))


def test_new_state_resumes_changed_B_G_but_locks_content_and_keeps_true_global_step(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    old_config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), old_config)
    cfg4 = _config(tmp_path, samples[0].turn.session_dir, b=4, g=8)
    progress, receipts = cli.prepare_production_resume_progress(legacy, config=cfg4, cycler=build(micro_batch_size=4),
        tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    # Remaining samples [3..7] are two real B4 batches, reaching epoch end at
    # global4 although the new canonical epoch plan has only three batches.
    progress = progress.advance(7).advance(8)
    state = {**legacy.training_state, **progress.to_state(), "micro_batch_size": 4,
             "gradient_accumulation_steps": 8, "epoch_steps_at_save": build(micro_batch_size=4).epoch_step_count,
             "optimizer_step": 2, "legacy_resume_receipts": list(receipts)}
    artifact = _artifact(cfg4.output_dir, 4, state, completed=1)
    cfg2 = _config(tmp_path, samples[0].turn.session_dir, b=2, g=16, source=artifact.artifact_dir, target=2)
    current = build(micro_batch_size=2)
    restored, inherited = cli.prepare_production_resume_progress(artifact, config=cfg2, cycler=current,
        tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    assert restored.global_step == 4 and restored.sample_cursor == 8
    assert restored.current_epoch_step == 0 and restored.completed_epochs == 1
    assert current.next_batch_indices()[1] == (0, 1)
    assert inherited == receipts and artifact.training_state["optimizer_step"] == 2
    assert current.remaining_batch_count(2) == 5
    with pytest.raises(RuntimeError, match="does not match"):
        cli.validate_production_resume_training_state(artifact, dataset_fingerprint="unused new B v1",
            epoch_steps=current.epoch_step_count, config=cfg2, sample_fingerprint="different ordered data", epoch_sample_count=8,
            ordered_data_fingerprint=current.ordered_data_fingerprint, input_plan_fingerprint=current.input_plan_fingerprint)


def test_phase_reuses_identical_config_and_marks_B_G_or_LR_change(tmp_path):
    config = _config(tmp_path, tmp_path / "session")
    progress = SampleProgress("content", 3, 8, 2, 2)
    phase = cli.build_training_phase(None, config=config, progress=progress)
    artifact = type("Metadata", (), {"training_state": {"training_phase": phase}})()
    later = progress.advance(5)
    assert cli.build_training_phase(artifact, config=config, progress=later) == phase
    changed = replace(config, learning_rate=config.learning_rate * 2)
    new = cli.build_training_phase(artifact, config=changed, progress=later)
    assert new["phase_id"] != phase["phase_id"]
    assert new["phase_start_global_step"] == 3 and new["phase_start_sample_cursor"] == 5


def test_content_retention_accepts_new_B_G_and_only_receipted_legacy_source(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), config)
    progress, receipts = cli.prepare_production_resume_progress(legacy, config=config, cycler=build(),
        tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    p3 = progress.advance(5)
    a3 = _artifact(config.output_dir, 3, {**legacy.training_state, **p3.to_state(), "legacy_resume_receipts": list(receipts)})
    p4 = p3.advance(7)
    a4 = _artifact(config.output_dir, 4, {**a3.training_state, **p4.to_state(), "micro_batch_size": 4, "gradient_accumulation_steps": 16})
    assert same_checkpoint_trajectory(legacy, a4)
    assert checkpoint_run_identity(a3) == checkpoint_run_identity(a4)
    validate_training_output_run(config.output_dir, resume=a4)
    assert prune_previous_verified_step_checkpoints(config.output_dir, keep=a4,
        protected_artifact_dirs=(legacy.artifact_dir,)) == (a3.artifact_dir,)
    assert legacy.artifact_dir.exists()
    assert prune_previous_verified_step_checkpoints(config.output_dir, keep=a4) == (legacy.artifact_dir,)
    assert not legacy.artifact_dir.exists()
    unknown = replace(legacy, global_step=1, training_state={**legacy.training_state, "global_step": 1,
        "current_epoch_step": 1, "sample_contract": None})
    assert not same_checkpoint_trajectory(unknown, a4)  # no broad inferred legacy deletion


def test_canonical_recovery_uses_saved_microstep_not_new_epoch_plan(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), config)
    progress = SampleProgress(build().sample_fingerprint, 8, 8, 4, 0)
    artifact = _artifact(config.output_dir, 4, {**legacy.training_state, **progress.to_state(), "epoch_steps_at_save": 3}, completed=1)
    path = config.output_dir / "qwen-production-session-metrics.jsonl"
    raw = [json.dumps(TrainingMetricsRecord("run", i, 1.0, {}).to_json_dict()).encode() + b"\n" for i in range(1, 7)]
    path.write_bytes(b"".join(raw))
    result = recover_canonical_training_metrics(output_dir=config.output_dir, metrics_path=path, resume=artifact)
    assert result.checkpoint_step == 4 and result.trimmed_records == 2
    assert path.read_bytes() == b"".join(raw[:4])
    assert result.diagnostic_path.read_bytes() == b"".join(raw[4:])


@pytest.mark.parametrize("batch", [4, 8])
def test_real_schedule_callback_uses_consumed_samples_across_epoch_not_new_plan_steps(tmp_path, monkeypatch, batch):
    samples, build = _fixture(tmp_path, monkeypatch)
    cycler = build(micro_batch_size=batch)
    cycler.seek_sample_cursor(3)
    runtime, _ = install_fake_schedule_runtime(monkeypatch)
    saves = []
    remaining = cycler.remaining_batch_count(1)
    def run(**kwargs):
        assert kwargs["metrics_step_offset"] == 2
        assert kwargs["metrics_append"] is True
        for i in range(remaining):
            cursor, indices = cycler.next_batch_indices()
            cycler.commit_batch_indices(cursor, indices)
            kwargs["on_step_complete"](3+i, i+1 == remaining)
        return fake_training_loop_result(tmp_path / "metrics.jsonl", steps=remaining, losses=(1.0,) * remaining)
    monkeypatch.setattr(training, "run_qwen_lora_resident_training_loop", run)
    training.train_qwen_lora_resident_schedule(
        model_path="model", schedule=cli.TrainingScheduleConfig(gradient_accumulation_steps=8),
        total_steps=remaining, text_pair_cycler=cycler, metrics_jsonl_path=tmp_path / "metrics.jsonl", device="cpu",
        epoch_steps=cycler.epoch_step_count, initial_completed_epochs=0, initial_epoch_step=2, initial_global_step=2,
        metrics_phase={"phase_id": "test"},
        on_fixed_step_complete=lambda epoch, epoch_step, global_step, *args: saves.append((epoch, epoch_step, global_step)),
    )
    assert saves == [(1, 0, 2+remaining)]
    assert cycler.sample_cursor == len(samples) and runtime.closed
    assert 2+remaining != cycler.epoch_step_count  # intentional independent coordinates


def test_cli_continues_same_output_through_B_and_G_changes_without_sample_replay(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    cfg2 = _config(tmp_path, samples[0].turn.session_dir)
    source = _legacy(tmp_path, build(), cfg2)
    source_manifest = source.manifest_path.read_bytes()
    consumed = []
    saved = []
    runtime, builds = install_fake_schedule_runtime(monkeypatch)
    monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda _: _DeterministicTokenizer())
    def execute(**kwargs):
        cycler = kwargs["text_pair_cycler"]
        artifact = load_production_checkpoint_manifest(builds[-1]["model_path"])
        optimizer_step = artifact.training_state["optimizer_step"]
        for i in range(kwargs["steps"]):
            cursor, indices = cycler.next_batch_indices()
            consumed.extend(cursor + j for j in range(len(indices)))
            cycler.commit_batch_indices(cursor, indices)
            complete = i+1 == kwargs["steps"]
            if complete:
                optimizer_step += 1  # one short complete accumulation window
            runtime.resident_optimizer.checkpoint_step = optimizer_step
            kwargs["on_step_complete"](kwargs["metrics_step_offset"]+i+1, complete)
        return fake_training_loop_result(kwargs["metrics_jsonl_path"], steps=kwargs["steps"], losses=(1.0,)*kwargs["steps"])
    monkeypatch.setattr(training, "run_qwen_lora_resident_training_loop", execute)
    def export(**kwargs):
        # Source must stay readable throughout the save, even in the same output.
        input_artifact = load_production_checkpoint_manifest(kwargs["model_path"])
        assert input_artifact.verified
        if kwargs["model_path"] == source.artifact_dir:
            assert source.manifest_path.read_bytes() == source_manifest  # never rewrite old manifest to migrate
        progress = kwargs["sample_progress"]
        state = {**input_artifact.training_state, **progress.to_state(),
                 "dataset_fingerprint": kwargs["dataset_fingerprint"], "epoch_steps_at_save": kwargs["epoch_steps"],
                 "micro_batch_size": kwargs["config"].sequence.micro_batch_size,
                 "gradient_accumulation_steps": kwargs["config"].schedule.gradient_accumulation_steps,
                 "optimizer_step": kwargs["resident_optimizer"].checkpoint_step,
                 "training_phase": kwargs["training_phase"],
                 "legacy_resume_receipts": list(kwargs["legacy_resume_receipts"])}
        artifact = _artifact(kwargs["output_dir"], kwargs["global_step"], state, completed=kwargs["completed_epochs"])
        saved.append(artifact)
        return artifact
    monkeypatch.setattr(cli, "save_production_session_artifact", export)
    first = _config(tmp_path, samples[0].turn.session_dir, b=4, g=8, source=source.artifact_dir)
    assert cli.run_qwen_production_session_train_locked(first) == 0
    assert consumed == list(range(3, 8))
    assert saved[-1].global_step == 4 and saved[-1].training_state["optimizer_step"] == 2
    assert saved[-1].training_state["sample_cursor"] == 8
    assert not source.artifact_dir.exists()  # successful final cleanup only, backed by exact receipt
    previous = saved[-1]
    second = _config(tmp_path, samples[0].turn.session_dir, b=4, g=16, source=previous.artifact_dir, target=2)
    assert cli.run_qwen_production_session_train_locked(second) == 0
    assert consumed == list(range(3, 16))
    assert saved[-1].global_step == 7 and saved[-1].training_state["sample_cursor"] == 16
    assert saved[-1].training_state["optimizer_step"] == 3
    assert saved[-1].training_state["training_run_id"] == source.training_state["training_run_id"]
    assert saved[-1].training_state["training_phase"]["phase_id"] != previous.training_state["training_phase"]["phase_id"]
    assert not previous.artifact_dir.exists()
    assert [p.name for p in first.output_dir.glob("step-*")] == ["step-000000007"]


@pytest.mark.parametrize("mutation", ["remove_format", "bad_format", "remove_version", "bad_version", "partial_only", "uncleared"])
def test_new_progress_signals_never_fall_back_to_legacy(tmp_path, monkeypatch, mutation):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), config)
    progress = SampleProgress(build().sample_fingerprint, 3, 8, 2, 2)
    state = {**legacy.training_state, **progress.to_state(), "gradient_window_complete": True}
    if mutation == "remove_format":
        state.pop("progress_format")
    elif mutation == "bad_format":
        state["progress_format"] = "unknown"
    elif mutation == "remove_version":
        state.pop("progress_version")
    elif mutation == "bad_version":
        state["progress_version"] = True
    elif mutation == "partial_only":
        state = {k: v for k, v in legacy.training_state.items()
                 if k not in ("progress_format", "progress_version", "sample_fingerprint", "epoch_sample_count")}
        state["sample_cursor"] = 3
    else:
        state["gradient_window_complete"] = False
    corrupt = replace(legacy, training_state=state)
    with pytest.raises((RuntimeError, ValueError)):
        cli.prepare_production_resume_progress(corrupt, config=config, cycler=build(),
            tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    with pytest.raises((RuntimeError, ValueError)):
        cli.validate_production_resume_training_state(corrupt, config=config,
            dataset_fingerprint=build().dataset_fingerprint, epoch_steps=build().epoch_step_count,
            sample_fingerprint=build().sample_fingerprint, epoch_sample_count=8)
    if mutation in ("remove_format", "bad_format", "partial_only"):
        assert checkpoint_run_identity(corrupt) is None
    path = config.output_dir / "qwen-production-session-metrics.jsonl"
    raw = json.dumps(TrainingMetricsRecord("run", 3, 1.0, {}).to_json_dict()).encode() + b"\n"
    path.write_bytes(raw)
    with pytest.raises((RuntimeError, ValueError)):
        recover_canonical_training_metrics(output_dir=config.output_dir, metrics_path=path, resume=corrupt)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("problem", ["missing_index", "wrong_step", "wrong_format"])
def test_new_progress_cannot_silently_reset_or_miscount_Adam(tmp_path, monkeypatch, problem):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    legacy = _legacy(tmp_path, build(), config)
    progress = SampleProgress(build().sample_fingerprint, 3, 8, 2, 2)
    artifact = _artifact(config.output_dir, 2, {**legacy.training_state, **progress.to_state()})
    if problem == "missing_index":
        artifact = replace(artifact, weight_files=tuple(p for p in artifact.weight_files if p.name != RESIDENT_OPTIMIZER_INDEX_FILENAME))
    elif problem == "wrong_step":
        artifact = replace(artifact, training_state={**artifact.training_state, "optimizer_step": 0})
    else:
        path = artifact.artifact_dir / RESIDENT_OPTIMIZER_INDEX_FILENAME
        data = json.loads(path.read_text())
        data["metadata"]["optimizer_format"] = "not-adam"
        path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="optimizer|metadata changed"):
        cli.prepare_production_resume_progress(artifact, config=config, cycler=build(),
            tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))


def test_current_output_siblings_keep_live_source_and_prune_only_older_same_plan(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    latest = _legacy(tmp_path, build(), config)
    older = _artifact(config.output_dir, 1, {**latest.training_state, "global_step": 1, "current_epoch_step": 1})
    current = build(micro_batch_size=4)
    cfg4 = _config(tmp_path, samples[0].turn.session_dir, b=4, g=8)
    progress, receipts = cli.prepare_production_resume_progress(latest, config=cfg4, cycler=current,
        tokenizer=object(), build_config=SessionTrainingBuildConfig(max_history_prefix_tokens=4096, training_mode=JOINT))
    assert current.sample_cursor == progress.sample_cursor == 3 and receipts == ()
    p3 = progress.advance(7)
    new = _artifact(config.output_dir, 3, {**latest.training_state, **p3.to_state(), "micro_batch_size": 4,
        "gradient_accumulation_steps": 8, "legacy_resume_receipts": list(receipts)})
    validate_training_output_run(config.output_dir, resume=new)
    assert same_checkpoint_trajectory(new, older) and same_checkpoint_trajectory(new, latest)
    assert set(prune_previous_verified_step_checkpoints(config.output_dir, keep=new,
        protected_artifact_dirs=(latest.artifact_dir,))) == {older.artifact_dir}
    assert latest.artifact_dir.exists()
    assert prune_previous_verified_step_checkpoints(config.output_dir, keep=new) == (latest.artifact_dir,)


def test_higher_sample_cursor_is_never_pruned_just_for_lower_microstep(tmp_path, monkeypatch):
    samples, build = _fixture(tmp_path, monkeypatch)
    config = _config(tmp_path, samples[0].turn.session_dir)
    common = dict(training_run_id="same", lora_recipe=config.lora_recipe.to_dict(), max_context_tokens=4096,
                  max_history_prefix_tokens=4096, context_budget_kind=HISTORY_PREFIX,
                  ordered_data_fingerprint=build().ordered_data_fingerprint,
                  input_plan_fingerprint=build().input_plan_fingerprint, plan_resume_receipts=[],
                  sample_contract=current_sample_contract(JOINT), optimizer_step=1)
    high_sample = _artifact(config.output_dir, 3, {**common, **SampleProgress(build().sample_fingerprint, 7, 8, 3, 3).to_state()})
    keep = _artifact(config.output_dir, 4, {**common, **SampleProgress(build().sample_fingerprint, 6, 8, 4, 4).to_state()})
    assert not prune_previous_verified_step_checkpoints(config.output_dir, keep=keep)
    assert high_sample.artifact_dir.exists()
    with pytest.raises(RuntimeError, match="样本进度"):
        validate_training_output_run(config.output_dir, resume=keep)
