"""Stage selection/persistence/reset policy, without constructing a real model."""
import json
from types import SimpleNamespace

import pytest

from guipilot.model_training_mode import TRAINING_MODES
from guipilot.sample_contract import current_sample_contract
from guipilot.training import cli
from guipilot.training.production_checkpoint import checkpoint_training_mode, _validate_training_mode_model_config


@pytest.mark.parametrize("mode", TRAINING_MODES)
def test_raw_fresh_modes_are_explicit_or_default_action_only(tmp_path, mode):
    base = ["--dry-run", "--model-path", str(tmp_path / "base"), "--output-dir", str(tmp_path / "new")]
    default = cli.config_from_args(cli.build_arg_parser().parse_args(base))
    assert default.training_mode == "action_only" and default.inherit_optimizer
    explicit = cli.config_from_args(cli.build_arg_parser().parse_args([*base, "--training-mode", mode]))
    assert explicit.training_mode == mode and explicit.inherit_optimizer


def test_continue_uses_output_only_and_mode_does_not_decide_adam(monkeypatch, tmp_path):
    output = tmp_path / "output"
    artifact = SimpleNamespace(artifact_dir=output / "step-000000042", global_step=42,
        training_state={"training_mode": "history_only", "optimizer_step": 7})
    monkeypatch.setattr(cli, "find_latest_verified_production_checkpoint", lambda path: artifact if path == output else None)
    def resolve(path):
        assert path == artifact.artifact_dir
        return artifact
    monkeypatch.setattr(cli, "resolve_production_resume_artifact", resolve)
    args = ["--dry-run", "--model-path", str(tmp_path / "ignored-input"), "--output-dir", str(output),
            "--training-operation", "continue"]
    inherited = cli.config_from_args(cli.build_arg_parser().parse_args(args))
    assert inherited.training_mode == "history_only"
    assert inherited.model_path == artifact.artifact_dir and inherited.inherit_optimizer
    switched = cli.config_from_args(cli.build_arg_parser().parse_args([
        *args, "--training-mode", "joint"]))
    assert switched.training_mode == "joint" and switched.inherit_optimizer
    fresh_adam = cli.config_from_args(cli.build_arg_parser().parse_args([*args, "--no-inherit-optimizer"]))
    assert fresh_adam.training_mode == "history_only" and not fresh_adam.inherit_optimizer
    assert fresh_adam.optimizer_origin_global_step == 42 and fresh_adam.optimizer_origin_step == 0


def test_start_rejects_nonempty_output_and_continue_never_falls_back(tmp_path, monkeypatch):
    output = tmp_path / "occupied"
    output.mkdir()
    (output / "keep.txt").write_text("mine", encoding="utf-8")
    args = ["--dry-run", "--model-path", str(tmp_path / "input"), "--output-dir", str(output)]
    with pytest.raises(ValueError, match="空输出"):
        cli.config_from_args(cli.build_arg_parser().parse_args(args))
    monkeypatch.setattr(cli, "find_latest_verified_production_checkpoint", lambda _: None)
    with pytest.raises(ValueError, match="不会回退"):
        cli.config_from_args(cli.build_arg_parser().parse_args([*args, "--training-operation", "continue"]))
    assert list(output.iterdir()) == [output / "keep.txt"]


def test_old_saved_state_is_joint_and_phase_contract_conflicts_fail():
    assert checkpoint_training_mode({}) == "joint"
    for other in ({"training_phase": {"phase_config": {"training_mode": "joint"}}},
                  {"sample_contract": current_sample_contract("joint")}):
        with pytest.raises(ValueError, match="disagrees"):
            checkpoint_training_mode({"training_mode": "action_only", **other})


def test_config_state_options_all_agree_and_legacy_has_no_fresh_upgrade(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"guipilot_training": {"version": 1}}), encoding="utf-8")
    _validate_training_mode_model_config(tmp_path, {})
    payload = {"guipilot_training": {"training_mode": "action_only", "training_options": {"training_mode": "action_only"}}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    _validate_training_mode_model_config(tmp_path, {"training_mode": "action_only"})
    with pytest.raises(ValueError, match="disagree"):
        _validate_training_mode_model_config(tmp_path, {"training_mode": "joint"})
    payload["guipilot_training"]["training_options"]["training_mode"] = "joint"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="options"):
        _validate_training_mode_model_config(tmp_path, {"training_mode": "action_only"})


def test_action_only_full_coverage_needs_no_history_but_other_modes_do():
    stores = (SimpleNamespace(names=("qwen.model.language_model.embed_tokens.weight", "qwen.lm_head.weight",
        "qwen.model.language_model.embed_tokens.trainable_rows", "qwen.lm_head.trainable_rows")),)
    assert cli._stores_have_required_gui_resident_weights(stores, output_head_kind="partitioned", training_mode="action_only")
    for mode in ("joint", "history_only"):
        assert not cli._stores_have_required_gui_resident_weights(stores, output_head_kind="partitioned", training_mode=mode)
