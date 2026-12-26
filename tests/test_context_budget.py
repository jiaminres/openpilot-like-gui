import json
from types import SimpleNamespace

import pytest

from guipilot.training.context_budget import declared_model_position_limit, validate_planned_model_context


@pytest.mark.parametrize("config", [
    {"text_config": {"max_position_embeddings": 42}},
    {"max_position_embeddings": 42},
    SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=42)),
    SimpleNamespace(max_position_embeddings=42),
])
def test_total_limit_is_text_config_not_user_history_or_vision(config):
    assert declared_model_position_limit(config) == 42


@pytest.mark.parametrize("value", [True, False, 0, -1, "32768", 2.5])
def test_present_invalid_declared_limit_is_not_silently_ignored(value):
    with pytest.raises(ValueError, match="positive integer"):
        declared_model_position_limit({"text_config": {"max_position_embeddings": value}})


@pytest.mark.parametrize("config", [None, {}, SimpleNamespace(), {"text_config": {}},
                                          {"text_config": {"max_position_embeddings": None}}])
def test_absent_declared_limit_stays_unknown(config):
    assert declared_model_position_limit(config) is None


def model_config(tmp_path, limit=100):
    (tmp_path / "config.json").write_text(json.dumps({
        "max_position_embeddings": 9999,
        "text_config": {"max_position_embeddings": limit},
        "vision_config": {"max_position_embeddings": 1},
    }), encoding="utf-8")
    return tmp_path


def sample(history, suffix):
    return SimpleNamespace(continuous_prefix_token_count=history, continuous_suffix_token_count=suffix)


def test_per_row_total_is_not_sum_of_batch_suffixes(tmp_path):
    result = validate_planned_model_context(model_path=model_config(tmp_path), samples=[sample(80, 20)]*8)
    assert result == {"model_max_position_embeddings": 100, "planned_logical_input_tokens_max": 100}


def test_current_image_and_target_still_count_against_model_declared_limit(tmp_path):
    with pytest.raises(ValueError, match=r"sample=1 history=90 suffix=11 total=101"):
        validate_planned_model_context(model_path=model_config(tmp_path), samples=[sample(80, 20), sample(90, 11)])


def test_unknown_limit_is_reported_not_invented(tmp_path):
    result = validate_planned_model_context(model_path=model_config(tmp_path, None), samples=[sample(32768, 817)])
    assert result == {"model_max_position_embeddings": None, "planned_logical_input_tokens_max": 33585}


@pytest.mark.parametrize("history,suffix", [(-1, 2), (2, -1), (True, 1), (1, "2")])
def test_bad_plan_metadata_is_rejected(tmp_path, history, suffix):
    with pytest.raises(ValueError, match="lengths"):
        validate_planned_model_context(model_path=model_config(tmp_path), samples=[sample(history, suffix)])


def test_summary_reservation_is_validated_separately_and_counted_once(tmp_path):
    row = sample(80, 10)
    model_path = model_config(tmp_path)
    for value in (True, -1, "10", 0.5):
        row.summary_reserve = value
        with pytest.raises(ValueError, match="lengths"):
            validate_planned_model_context(model_path=model_path, samples=[row])
    row.summary_reserve = 10
    assert validate_planned_model_context(model_path=model_path, samples=[row])["planned_logical_input_tokens_max"] == 100
    row.summary_reserve = 11
    with pytest.raises(ValueError, match="history=91 suffix=10 total=101"):
        validate_planned_model_context(model_path=model_path, samples=[row])
