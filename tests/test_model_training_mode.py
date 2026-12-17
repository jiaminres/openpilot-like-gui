import pytest

from guipilot.model_training_mode import (
    ACTION_ONLY, HISTORY_ONLY, JOINT, history_images_enabled,
    normalize_training_mode, resolve_saved_training_mode, train_action_model_enabled,
    train_history_enabled,
)


@pytest.mark.parametrize("mode,history,actions", [
    (ACTION_ONLY, False, True), (HISTORY_ONLY, True, False), (JOINT, True, True),
])
def test_stage_policy(mode, history, actions):
    assert normalize_training_mode(mode) == mode
    assert history_images_enabled(mode) is history
    assert train_history_enabled(mode) is history
    assert train_action_model_enabled(mode) is actions


@pytest.mark.parametrize("value", [None, True, "", "other"])
def test_unknown_stage_rejected(value):
    with pytest.raises(ValueError, match="training_mode"):
        normalize_training_mode(value)


def test_raw_default_vs_legacy_saved_mode():
    assert resolve_saved_training_mode({}) == ACTION_ONLY
    assert resolve_saved_training_mode({"guipilot_history_initialization": {}}) == ACTION_ONLY
    assert resolve_saved_training_mode({"guipilot_training": {}}) == JOINT
    assert resolve_saved_training_mode({"guipilot_training": {"training_mode": HISTORY_ONLY}}) == HISTORY_ONLY


def test_saved_mode_is_authoritative():
    assert resolve_saved_training_mode({"training_mode": ACTION_ONLY,
        "guipilot_training": {"training_mode": JOINT}}) == JOINT
