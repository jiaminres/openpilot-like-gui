"""History-prefix setting/display contract, without model or GPU startup."""
from dataclasses import fields
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS, TrainingDefaults, resolved_form_value, training_form_defaults
from guipilot.sample_contract import current_sample_contract
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_ui import (
    build_production_training_command, training_cache_status_lines,
    training_history_prefix_status_lines, training_streaming_status_summary_lines,
)
from tests.test_training_phase_ui import resume_harness


def test_canonical_default_is_history_prefix_and_old_numeric_form_alias_is_explicit():
    assert "max_history_prefix_tokens" in {item.name for item in fields(TrainingDefaults)}
    assert "max_context_tokens" not in {item.name for item in fields(TrainingDefaults)}
    assert TRAINING_DEFAULTS.max_history_prefix_tokens == TRAINING_DEFAULTS.max_context_tokens == 32768
    values = training_form_defaults()
    assert values["max_history_prefix_tokens"] == values["max_context_tokens"] == 32768
    assert resolved_form_value("", "max_history_prefix_tokens") == resolved_form_value("", "max_context_tokens") == "32768"


def test_desktop_prefix_prefill_and_legacy_namespace_compatibility_do_not_change_defaults():
    parsed = build_arg_parser().parse_args(["--training-max-history-prefix-tokens", "8192",
                                           "--training-micro-batch-size", "8"])
    values = training_form_defaults(parsed)
    assert values["max_history_prefix_tokens"] == values["max_context_tokens"] == 8192
    assert values["micro_batch_size"] == 8 and TRAINING_DEFAULTS.max_history_prefix_tokens == 32768
    assert training_form_defaults(SimpleNamespace(training_max_context_tokens=4096))["max_history_prefix_tokens"] == 4096
    with pytest.raises(ValueError, match="conflicting"):
        training_form_defaults(SimpleNamespace(training_max_context_tokens=4096,
                                               training_max_history_prefix_tokens=8192))


def command(tmp_path, **limits):
    return build_production_training_command(
        session_dirs=[tmp_path], model_path=str(tmp_path/"model"), output_dir=tmp_path/"output",
        target_epochs="1", max_resident_layers="1", pinned_frozen_parameter_gb="8",
        micro_batch_size="6", gradient_accumulation_steps="16",
        full_save_interval_steps="0", learning_rate="0.00001", **limits)[0]


@pytest.mark.parametrize("limits", [dict(max_history_prefix_tokens="32768"),
                                   dict(max_context_tokens="32768"),
                                   dict(max_context_tokens="032768", max_history_prefix_tokens="32768"),
                                   dict(max_context_tokens="", max_history_prefix_tokens="")])
def test_gui_always_emits_canonical_history_prefix_flag_including_old_programmatic_keyword(tmp_path, limits):
    argv = command(tmp_path, **limits)
    assert "--max-context-tokens" not in argv
    assert argv[argv.index("--max-history-prefix-tokens")+1] == "32768"
    assert argv[argv.index("--micro-batch-size")+1] == "6"


def test_conflicting_programmatic_limits_are_not_silently_selected(tmp_path):
    with pytest.raises(ValueError, match="conflicting"):
        command(tmp_path, max_context_tokens="8192", max_history_prefix_tokens="32768")


def test_explicit_zero_is_left_for_strict_cli_rejection_not_silently_defaulted(tmp_path):
    argv = command(tmp_path, max_history_prefix_tokens=0)
    assert argv[argv.index("--max-history-prefix-tokens")+1] == "0"


def test_display_separates_full_input_from_each_sample_history_prefix_budget():
    metrics = dict(
        progress_format="sample_cursor", context_budget_kind="history_prefix",
        history_prefix_tokens_max=32768, history_prefix_tokens_values=(32720, 32744, 32768),
        max_history_prefix_tokens=32768, logical_input_tokens_max=33585, model_max_position_embeddings=262144,
        seq_len=817, cache_train_suffix_tokens=817, batch_size=6, configured_micro_batch_size=6,
        gradient_accumulation_steps=16, sample_cursor=1488, epoch_sample_count=15276, optimizer_step=70,
        cache_backend="cpu_authoritative_layer_streaming",
    )
    prefix = training_history_prefix_status_lines(metrics)
    assert prefix[0] == "历史前缀/上限：32768 / 32768 词元"
    assert "逐样本" in prefix[1] and "当前画面/本次预测另计" in prefix[1]
    assert prefix[2] == "完整输入/模型位置限：33585 / 262144 词元"
    # The old field remains an honest full logical length, not relabeled history.
    assert training_cache_status_lines(metrics)[1] == "完整序列/本步后缀：33585 / 817 词元"
    summary = training_streaming_status_summary_lines(metrics, step=600)
    assert len(summary) == 10 and summary[3] == prefix[0]


def test_legacy_total_sequence_records_are_never_displayed_as_history_only():
    old = dict(max_context_tokens=32768, logical_input_tokens_max=32766, cache_train_suffix_tokens=855)
    assert training_history_prefix_status_lines(old) == ()
    for bad in (None, True, -1, 1.5, float("nan")):
        values = training_history_prefix_status_lines(dict(
            context_budget_kind="history_prefix", history_prefix_tokens_max=bad,
            max_history_prefix_tokens=32768, logical_input_tokens_max=33585))
        assert values[0] == "历史前缀/上限：- / 32768 词元"
        assert values[2].endswith("33585 / - 词元")


@pytest.mark.parametrize("legacy", [True, False])
def test_continue_reads_correct_checkpoint_numeric_budget_without_rewriting_its_semantics(tmp_path, legacy):
    app = resume_harness(tmp_path)
    app.training_micro_batch_size.set("8")
    state = dict(micro_batch_size=4, gradient_accumulation_steps=16,
                 max_context_tokens=32768, sample_contract=current_sample_contract())
    if not legacy:
        state.update(context_budget_kind="history_prefix", max_history_prefix_tokens=24576)
    selected = SimpleNamespace(artifact_dir=tmp_path/"step-000000520", training_state=state)
    original = dict(state)
    app._finish_training_resume_lookup(tmp_path.resolve(), selected, "")
    assert app.training_max_context_tokens.get() == ("32768" if legacy else "24576")
    assert app.launched[1] == "8"
    assert state == original  # No manifest patch or silent total->history reinterpretation in GUI.
