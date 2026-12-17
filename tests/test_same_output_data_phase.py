"""Real verified tiny artifacts for confirmed, same-output dataset restarts."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from guipilot.model_training_mode import ACTION_ONLY
from guipilot.models.qwen_lora import LoRARecipe
from guipilot.sample_contract import current_sample_contract
from guipilot.training import production_checkpoint as pc
from guipilot.training.context_resume import HISTORY_PREFIX
from guipilot.training.data_phase import (
    build_data_phase_receipt,
    normalize_checkpoint_dataset_label,
    validate_data_phase_receipts,
)
from guipilot.training.sample_progress import SampleProgress
from tests.test_sample_progress import _artifact


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _source(root: Path, *, step=250, cursor=1000, run="original-run"):
    progress = SampleProgress(_sha("old-samples"), cursor, 1000, step, 0)
    state = dict(
        **progress.to_state(), training_run_id=run, optimizer_step=50,
        optimizer_state_location=pc.RESIDENT_OPTIMIZER_INDEX_FILENAME,
        dataset_fingerprint=_sha("old-dataset"), ordered_data_fingerprint=_sha("old-order"),
        input_plan_fingerprint=_sha("old-plan"), plan_resume_receipts=[],
        context_budget_kind=HISTORY_PREFIX, max_context_tokens=32768,
        max_history_prefix_tokens=32768, micro_batch_size=12,
        gradient_accumulation_steps=6, epoch_steps_at_save=250,
        training_mode=ACTION_ONLY, sample_contract=current_sample_contract(ACTION_ONLY),
        lora_rank=32, lora_recipe=LoRARecipe().to_dict(),
    )
    return _artifact(root, step, state, completed=progress.completed_epochs)


def _receipt(root: Path, source, *, phase="second", inherit=True):
    proof = pc.build_same_output_data_phase_proof(source, output_dir=root)
    return build_data_phase_receipt(
        json.loads(source.manifest_path.read_text(encoding="utf-8")),
        source_manifest_sha256=hashlib.sha256(source.manifest_path.read_bytes()).hexdigest(),
        target_training_run_id=f"run-{phase}", target_phase_id=f"phase-{phase}",
        target_sample_fingerprint=_sha(f"{phase}-samples"),
        target_ordered_data_fingerprint=_sha(f"{phase}-ordered"),
        target_input_plan_fingerprint=_sha(f"{phase}-plan"), target_epoch_sample_count=2000,
        target_dataset_fingerprint=_sha(f"{phase}-dataset"),
        target_training_mode=ACTION_ONLY, inherit_optimizer=inherit,
        same_output_restart_proof=proof, target_checkpoint_dataset_label="Session 2",
    )


def _stage(root: Path, source, receipt, *, local_step=1, cursor=12, optimizer_steps=1):
    target = receipt["target"]
    progress = SampleProgress(target["sample_fingerprint"], cursor, target["epoch_sample_count"],
        source.global_step + local_step, local_step if cursor % target["epoch_sample_count"] else 0,
        source.global_step)
    state = {**source.training_state, **target, **progress.to_state(),
        "data_phase_receipts": [*source.training_state.get("data_phase_receipts", []), receipt],
        "phase_step": local_step, "plan_resume_receipts": [],
        "optimizer_step": target["optimizer_origin_step"] + optimizer_steps,
        "optimizer_origin_global_step": source.global_step,
        "optimizer_origin_step": target["optimizer_origin_step"]}
    state.pop("legacy_resume_receipts", None)
    artifact = _artifact(root, progress.global_step, state, completed=progress.completed_epochs)
    destination = pc.production_checkpoint_dir(root, artifact_type=pc.FULL_STEP_CHECKPOINT, completed_epochs=progress.completed_epochs,
        global_step=artifact.global_step, checkpoint_dataset_label=target["checkpoint_dataset_label"],
        data_phase_id=target["data_phase_id"], phase_step=local_step)
    artifact.artifact_dir.rename(destination)
    return pc.load_production_checkpoint_manifest(destination)


def test_same_output_restart_is_directional_and_latest_ignores_reset_local_epoch(tmp_path):
    old = _source(tmp_path)
    receipt = _receipt(tmp_path, old)
    new = _stage(tmp_path, old, receipt)
    assert new.completed_epochs == 0 < old.completed_epochs
    assert new.training_state["sample_cursor"] == 12
    assert new.training_state["phase_step"] == 1 and new.global_step == 251
    assert pc.data_phase_receipt_proves_source(new, old)
    assert not pc.data_phase_receipt_proves_source(old, new)
    assert pc.same_checkpoint_trajectory(new, old) and pc.same_checkpoint_trajectory(old, new)
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir == new.artifact_dir
    pc.validate_training_output_run(tmp_path, resume=new)
    with pytest.raises(RuntimeError, match="更高进度"):
        pc.validate_training_output_run(tmp_path, resume=old)


def test_second_continue_and_second_restart_keep_exact_chained_ancestry(tmp_path):
    old = _source(tmp_path)
    first_receipt = _receipt(tmp_path, old)
    first = _stage(tmp_path, old, first_receipt)
    continued = _stage(tmp_path, old, first_receipt, local_step=2, cursor=24, optimizer_steps=2)
    pc.validate_training_output_run(tmp_path, resume=continued)
    assert continued.training_state["phase_step"] == 2
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir == continued.artifact_dir
    next_receipt = _receipt(tmp_path, continued, phase="third", inherit=False)
    latest = _stage(tmp_path, continued, next_receipt)
    assert len(latest.training_state["data_phase_receipts"]) == 2
    assert latest.training_state["optimizer_step"] == 1
    assert pc.data_phase_receipt_proves_source(latest, old)
    assert pc.data_phase_receipt_proves_source(latest, first)
    assert pc.data_phase_receipt_proves_source(latest, continued)
    pc.validate_training_output_run(tmp_path, resume=latest)
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir == latest.artifact_dir


def test_pruning_waits_for_verified_new_artifact_and_keeps_active_source(tmp_path):
    old = _source(tmp_path)
    receipt = _receipt(tmp_path, old)
    first = _stage(tmp_path, old, receipt)
    second = _stage(tmp_path, old, receipt, local_step=2, cursor=24, optimizer_steps=2)
    # The source still supplies metadata/tokenizer during an active job.
    removed = pc.prune_previous_verified_step_checkpoints(tmp_path, keep=second,
        protected_artifact_dirs=(old.artifact_dir,))
    assert removed == (first.artifact_dir.resolve(),)
    assert old.artifact_dir.is_dir() and second.artifact_dir.is_dir()
    assert pc.prune_previous_verified_step_checkpoints(tmp_path, keep=second) == (old.artifact_dir.resolve(),)
    pc.validate_training_output_run(tmp_path, resume=second)
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir == second.artifact_dir
    assert not pc.data_phase_receipt_proves_source(second, old)
    assert pc.data_phase_receipt_proves_source(second, old, allow_pruned_source=True)
    # The GUI's vanished-source exception is not a signature or name bypass.
    wrong = replace(old, training_state={**old.training_state, "optimizer_step": 49})
    assert not pc.data_phase_receipt_proves_source(second, wrong, allow_pruned_source=True)


def test_foreign_unknown_unverified_and_hidden_directories_are_not_disposable(tmp_path):
    old = _source(tmp_path)
    receipt = _receipt(tmp_path, old)
    new = _stage(tmp_path, old, receipt)
    foreign_root = tmp_path / "foreign-build"
    foreign = _source(foreign_root, step=200, run="unrelated")
    foreign_dir = tmp_path / "step-foreign"
    foreign.artifact_dir.rename(foreign_dir)
    hidden_root = tmp_path / "hidden-build"
    hidden = _source(hidden_root, step=999, run="unpublished")
    hidden_dir = tmp_path / ".step-incomplete"
    hidden.artifact_dir.rename(hidden_dir)
    unknown = tmp_path / "step-unknown"
    unknown.mkdir()
    (unknown / "foreign.txt").write_text("do not touch", encoding="utf-8")
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir != hidden_dir
    with pytest.raises(RuntimeError):
        pc.build_same_output_data_phase_proof(new, output_dir=tmp_path)
    assert pc.prune_previous_verified_step_checkpoints(tmp_path, keep=new) == (old.artifact_dir.resolve(),)
    assert foreign_dir.is_dir() and hidden_dir.is_dir() and unknown.is_dir()


def test_unverified_descendant_cannot_authorize_old_checkpoint_deletion(tmp_path):
    old = _source(tmp_path)
    new = _stage(tmp_path, old, _receipt(tmp_path, old))
    (new.artifact_dir / "model.safetensors.index.json").unlink()
    new = pc.load_production_checkpoint_manifest(new.artifact_dir)
    assert not pc.data_phase_receipt_proves_source(new, old)
    assert pc.prune_previous_verified_step_checkpoints(tmp_path, keep=new) == ()
    assert old.artifact_dir.is_dir()


def test_new_names_separate_same_public_step_and_refuse_foreign_collision(tmp_path):
    old = _source(tmp_path)
    new = _stage(tmp_path, old, _receipt(tmp_path, old), local_step=250, cursor=1000, optimizer_steps=30)
    assert old.artifact_dir.name == "step-000000250"
    assert new.artifact_dir.name == "step-Session-2-phase-second-000000250"
    assert pc.production_checkpoint_dir(tmp_path, artifact_type=pc.FULL_STEP_CHECKPOINT, completed_epochs=0,
        global_step=500, checkpoint_dataset_label="Session 2", data_phase_id="phase-second",
        phase_step=250) == new.artifact_dir
    with pytest.raises(RuntimeError, match="another model/history"):
        pc.production_checkpoint_dir(tmp_path, artifact_type=pc.FULL_STEP_CHECKPOINT, completed_epochs=0,
            global_step=501, checkpoint_dataset_label="Session 2", data_phase_id="phase-second", phase_step=250)
    target = pc.production_checkpoint_dir(tmp_path, artifact_type=pc.FULL_STEP_CHECKPOINT, completed_epochs=0,
        global_step=501, checkpoint_dataset_label="Session 2", data_phase_id="new-phase", phase_step=250)
    target.mkdir()
    (target / "unknown").write_text("not owned", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unknown phase checkpoint"):
        pc.production_checkpoint_dir(tmp_path, artifact_type=pc.FULL_STEP_CHECKPOINT, completed_epochs=0,
            global_step=501, checkpoint_dataset_label="Session 2", data_phase_id="new-phase", phase_step=250)
    assert normalize_checkpoint_dataset_label("../Session 2/../../") == "Session-2"
    assert "/" not in normalize_checkpoint_dataset_label("录制一")


@pytest.mark.parametrize("field,value", [("phase_step", 3), ("checkpoint_dataset_label", "Other"),
                                        ("same_output_data_phase", False)])
def test_saved_phase_name_and_step_are_bound_to_terminal_receipt(tmp_path, field, value):
    old = _source(tmp_path)
    new = _stage(tmp_path, old, _receipt(tmp_path, old))
    bad = {**new.training_state, field: value}
    with pytest.raises(ValueError, match="phase step/label"):
        validate_data_phase_receipts(bad, global_step=new.global_step, completed_epochs=0)


def test_tampered_anchor_or_existing_source_is_never_waived(tmp_path):
    old = _source(tmp_path)
    receipt = _receipt(tmp_path, old)
    new = _stage(tmp_path, old, receipt)
    bad = deepcopy(new.training_state)
    bad["data_phase_receipts"][-1]["same_output_restart"]["owned_checkpoints"][0]["manifest_sha256"] = "f" * 64
    assert not pc.data_phase_receipt_proves_source(replace(new, training_state=bad), old)
    # Even the vanished-source UI escape hatch never accepts a present bad artifact.
    (old.artifact_dir / "model.safetensors.index.json").unlink()
    old = pc.load_production_checkpoint_manifest(old.artifact_dir)
    assert not pc.data_phase_receipt_proves_source(new, old, allow_pruned_source=True)


def test_no_v3_or_ahead_source_returns_without_any_header_io(tmp_path, monkeypatch):
    old = _source(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("ordinary same-stage lookup must not inspect headers")
    monkeypatch.setattr(pc, "is_production_checkpoint_metadata_verified", forbidden)
    assert not pc.data_phase_receipt_proves_source(old, old)
    assert not pc.data_phase_receipt_proves_source(replace(old, global_step=old.global_step - 1), old)


def test_pruned_source_read_only_rebind_remains_valid_after_full_directory_removal(tmp_path):
    old = _source(tmp_path)
    new = _stage(tmp_path, old, _receipt(tmp_path, old))
    shutil.rmtree(old.artifact_dir)
    assert pc.data_phase_receipt_proves_source(new, old, allow_pruned_source=True)
    assert validate_data_phase_receipts(new.training_state, global_step=new.global_step, completed_epochs=0)
