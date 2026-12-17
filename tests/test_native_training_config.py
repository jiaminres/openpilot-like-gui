import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
from guipilot.model_training_mode import ACTION_ONLY, JOINT
from guipilot.recorder.training_ui import NATIVE_SUPERVISION_LABELS
from guipilot.supervision_scope import INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY
from guipilot.training import cli
from guipilot.training.config import TrainingRuntimeConfig
from tests.test_training_start_tokens_client import Value, form


def test_raw_qwen_and_existing_artifacts_keep_distinct_action_representations(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"text_config":{"vocab_size":248320}}), encoding="utf-8")
    assert cli._resolve_training_action_representation(tmp_path, None) == NATIVE_TEXT_V1
    old = SimpleNamespace(training_state={})
    assert cli._resolve_training_action_representation(tmp_path, old) == GUI_TOKENS_V1
    with pytest.raises(ValueError, match="旧检查点"):
        cli._resolve_training_action_representation(tmp_path, old, NATIVE_TEXT_V1)
    new = SimpleNamespace(training_state={"action_representation":NATIVE_TEXT_V1})
    assert cli._resolve_training_action_representation(tmp_path, new) == NATIVE_TEXT_V1


@pytest.mark.parametrize("scope", [INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY])
def test_native_form_only_emits_joint_with_equal_weights(tmp_path, scope):
    page = form(tmp_path, tmp_path / "test-model")
    page.training_action_representation = NATIVE_TEXT_V1
    page.training_supervision_scope_label = Value(NATIVE_SUPERVISION_LABELS[scope])
    page.training_training_mode.set(ACTION_ONLY)  # hidden legacy values may not leak into the real form
    page.training_loss_weighting.set("inverse_frequency")
    page._on_training_start_tokens_changed()
    argv = page._training_command()
    assert argv[argv.index("--action-representation") + 1] == NATIVE_TEXT_V1
    assert argv[argv.index("--training-mode") + 1] == JOINT
    assert argv[argv.index("--loss-weighting") + 1] == "uniform"
    assert argv[argv.index("--supervision-scope") + 1] == scope


def test_native_cli_never_accepts_legacy_modes_or_frequency_weights():
    config = TrainingRuntimeConfig(action_representation=NATIVE_TEXT_V1, training_mode=JOINT, dry_run=True)
    config.validate()
    with pytest.raises(ValueError, match="等权"):
        replace(config, loss_weighting="inverse_frequency").validate()
    with pytest.raises(ValueError, match="联合训练"):
        replace(config, training_mode=ACTION_ONLY).validate()
    with pytest.raises(ValueError, match="起始标签"):
        replace(config, supervision_scope="exclude_start_tokens").validate()
