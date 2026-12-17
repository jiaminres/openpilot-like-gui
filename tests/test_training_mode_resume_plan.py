"""Continue can change input mode without replaying already consumed decisions."""
from dataclasses import replace

import pytest

from guipilot.sample_contract import current_sample_contract
from guipilot.training import cli
from guipilot.training.context_resume import checkpoint_context_budget_kind
from guipilot.training.production_checkpoint import same_checkpoint_trajectory, validate_training_output_run
from tests.test_history_prefix_resume import _setup
from tests.test_sample_progress import _artifact


@pytest.mark.parametrize("inherit", [True, False])
def test_saved_action_mode_to_history_mode_keeps_exact_cursor_and_records_replan(tmp_path, monkeypatch, inherit):
    env = _setup(tmp_path, monkeypatch)
    source = env.source
    assert source.training_state["training_mode"] == "action_only"
    build = replace(env.build, training_mode="history_only")
    new = env.factory(build, 6)
    config = replace(env.config, training_operation="continue", training_mode="history_only",
        inherit_optimizer=inherit, optimizer_origin_global_step=0 if inherit else source.global_step,
        optimizer_origin_step=0)
    prepared = cli.prepare_production_context_progress(source, config=config, cycler=new,
        tokenizer=env.tokenizer, build_config=build)
    assert prepared.progress.sample_cursor == 8 and prepared.progress.global_step == 2
    assert new.next_batch_indices()[1] == (8, 9)
    assert source.training_state["optimizer_step"] == 1  # read-only preparation never mutates Adam
    assert prepared.plan_receipts[-1]["source_training_mode"] == "action_only"
    assert prepared.plan_receipts[-1]["destination_training_mode"] == "history_only"
    progress = prepared.progress.advance(10)
    state = {**source.training_state, **progress.to_state(), **prepared.checkpoint_fields(),
        "training_mode": "history_only", "sample_contract": current_sample_contract("history_only"),
        "optimizer_step": 2 if inherit else 1, "optimizer_origin_global_step": config.optimizer_origin_global_step,
        "optimizer_origin_step": 0}
    latest = _artifact(config.output_dir, 3, state, completed=1)
    assert latest.training_state["sample_cursor"] == 10
    assert same_checkpoint_trajectory(source, latest)
    validate_training_output_run(config.output_dir, resume=latest)
    corrupt = {**state, "plan_resume_receipts": [dict(item) for item in state["plan_resume_receipts"]]}
    corrupt["plan_resume_receipts"][-1]["destination_training_mode"] = "joint"
    with pytest.raises(ValueError, match="checksum"):
        checkpoint_context_budget_kind(corrupt)
