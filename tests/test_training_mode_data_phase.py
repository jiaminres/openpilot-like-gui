"""Internal Start receipts keep mode independent from optimizer inheritance."""
import copy

import pytest

from guipilot.training.data_phase import build_data_phase_receipt, validate_data_phase_receipts
from guipilot.training.sample_progress import SampleProgress
from tests.test_data_phase import _hash, _manifest, _rehash


def transition(source, target, *, reset, suffix="next"):
    receipt = build_data_phase_receipt(source, source_manifest_sha256=_hash("source-" + suffix),
        target_training_run_id="run-" + suffix, target_phase_id="phase-" + suffix,
        target_sample_fingerprint=_hash("samples-" + suffix), target_ordered_data_fingerprint=_hash("order-" + suffix),
        target_input_plan_fingerprint=_hash("plan-" + suffix), target_epoch_sample_count=12,
        target_dataset_fingerprint=_hash("dataset-" + suffix), target_training_mode=target,
        inherit_optimizer=not reset)
    state = {**receipt["target"], **SampleProgress(receipt["target"]["sample_fingerprint"], 0, 12,
        source["global_step"], 0, source["global_step"]).to_state(), "gradient_window_complete": True,
        "optimizer_step": receipt["target"]["optimizer_origin_step"],
        "optimizer_origin_global_step": source["global_step"] if reset else source["training_state"].get("optimizer_origin_global_step", 0),
        "optimizer_origin_step": 0 if reset else source["training_state"].get("optimizer_origin_step", 0),
        "optimizer_state_location": "optimizer.safetensors.index.json", "context_budget_kind": "history_prefix",
        "data_phase_receipts": [*source["training_state"].get("data_phase_receipts", ()), receipt]}
    return receipt, state


def test_start_fresh_adam_is_explicit_and_keeps_global_axis():
    source = _manifest()
    source["training_state"]["training_mode"] = "action_only"
    receipt, state = transition(source, "history_only", reset=True)
    assert source["training_state"]["optimizer_step"] == 3
    assert state["optimizer_step"] == 0 and state["global_step"] == 5 and state["sample_cursor"] == 0
    assert receipt["optimizer_policy"] == "fresh" and receipt["version"] == 2
    assert validate_data_phase_receipts(state, global_step=5, completed_epochs=0) == (receipt,)
    _, inherited = transition(source, "history_only", reset=False)
    assert inherited["optimizer_step"] == 3


def test_same_mode_start_allows_either_adam_choice():
    source = _manifest()
    source["training_state"]["training_mode"] = "joint"
    receipt, state = transition(source, "joint", reset=False)
    assert state["optimizer_step"] == 3 and receipt["optimizer_policy"] == "inherit_compatible"
    validate_data_phase_receipts(state, global_step=5, completed_epochs=0)
    _, fresh = transition(source, "joint", reset=True)
    assert fresh["optimizer_step"] == 0


def test_multiple_mode_changes_chain_uses_each_new_adam_origin_not_old_global_adam():
    original = _manifest()
    original["training_state"]["training_mode"] = "action_only"
    first, state = transition(original, "history_only", reset=True)
    progress = SampleProgress(state["sample_fingerprint"], 0, 12, 5, 0, 5).advance(3)
    state.update(progress.to_state(), optimizer_step=1)
    validate_data_phase_receipts(state, global_step=6, completed_epochs=0)
    second, latest = transition(_manifest(state), "joint", reset=True, suffix="joint")
    assert latest["global_step"] == 6 and latest["optimizer_step"] == 0
    assert validate_data_phase_receipts(latest, global_step=6, completed_epochs=0) == (first, second)
    bad = copy.deepcopy(latest)
    bad["data_phase_receipts"][-1]["target"]["optimizer_origin_step"] = 3
    _rehash(bad["data_phase_receipts"][-1])
    with pytest.raises(ValueError, match="inheritance policy"):
        validate_data_phase_receipts(bad, global_step=6, completed_epochs=0)
    bad = copy.deepcopy(latest)
    bad["optimizer_step"] = 3
    with pytest.raises(ValueError, match="Adam step"):
        validate_data_phase_receipts(bad, global_step=6, completed_epochs=0)


def test_mode_change_does_not_itself_reset_data_or_adam():
    _, state = transition(_manifest(), "action_only", reset=True)
    state["training_mode"] = "joint"
    validate_data_phase_receipts(state, global_step=5, completed_epochs=0)
