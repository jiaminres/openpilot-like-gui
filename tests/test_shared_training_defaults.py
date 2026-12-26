from dataclasses import replace
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.model_training_mode import JOINT
from guipilot.recorder.app import build_arg_parser as desktop_parser
from guipilot.recorder.training_ui import build_production_training_command
from guipilot.training.cli import build_arg_parser, config_from_args


def test_mxfp8_training_starts_from_dense_model_without_changing_inference_defaults():
    from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
    from guipilot.training.config import TrainingRuntimeConfig
    from guipilot.training.preflight import build_arg_parser as preflight
    expected = TRAINING_DEFAULTS.model_path
    assert expected.name == "QDA-Qwen3.8-27B-W4A8"
    assert DEFAULT_QWEN36_LOCAL_PATH.name == "Qwen3.6-35B-A3B"
    assert TrainingRuntimeConfig().model_path == expected
    assert build_arg_parser().parse_args([]).model_path == expected
    assert preflight().parse_args([]).model_path == expected
    assert training_form_defaults()["model_path"] == expected


def test_untouched_desktop_and_cli_resolve_all_shared_training_fields_identically(tmp_path):
    base = tmp_path / "raw-model"
    out = tmp_path / "out"
    initial = training_form_defaults(desktop_parser().parse_args(["--training-model-path", str(base)]))
    assert initial["output_dir"] == build_arg_parser().parse_args([]).output_dir
    cli = config_from_args(build_arg_parser().parse_args([
        "--dry-run", "--session-dir", str(tmp_path), "--model-path", str(base),
        "--action-representation", NATIVE_TEXT_V1, "--output-dir", str(out)]))
    argv, metrics = build_production_training_command(
        session_dirs=[tmp_path], model_path=str(initial["model_path"]),
        output_dir=out, target_epochs=str(initial["target_epochs"]),
        max_context_tokens=str(initial["max_context_tokens"]),
        max_resident_layers=str(initial["max_resident_layers"]),
        pinned_frozen_parameter_gb=str(initial["pinned_frozen_parameter_gb"]),
        micro_batch_size=str(initial["micro_batch_size"]),
        full_save_interval_windows=str(initial["full_save_interval_windows"]),
        learning_rate=str(initial["learning_rate"]),
        action_representation=NATIVE_TEXT_V1, training_mode=JOINT,
    )
    gui = config_from_args(build_arg_parser().parse_args(argv[3:]+["--dry-run"]))
    assert metrics == (cli.metrics_jsonl or cli.output_dir/"qwen-production-session-metrics.jsonl")
    # GUI supplies this otherwise implicit output path to follow subprocess logs.
    assert replace(gui, metrics_jsonl=cli.metrics_jsonl) == cli
    assert initial["max_resident_layers"] == cli.max_resident_layers
    assert initial["micro_batch_size"] == gui.sequence.micro_batch_size == 8
    assert initial["gradient_accumulation_steps"] == gui.schedule.gradient_accumulation_steps == 10
    assert initial["lora_rank"] == gui.lora_recipe.attention_rank == 128
    assert initial["dense_mlp_lora_rank"] == gui.lora_recipe.dense_mlp_rank == 128
    assert "max_resident_parameter_gb" not in initial
    assert "checkpoint_recompute_layers" not in initial
    assert "continuous_cache_block_size_tokens" not in initial
    assert "--max-resident-parameter-gb" not in argv
    assert "--checkpoint-recompute-layers" not in argv


def test_blank_optional_fields_inherit_same_defaults_and_explicit_values_survive(tmp_path):
    argv, _ = build_production_training_command(
        session_dirs=[tmp_path], model_path="", output_dir=tmp_path / "out",
        target_epochs="", max_context_tokens="", max_resident_layers="",
        pinned_frozen_parameter_gb="",
        micro_batch_size="", full_save_interval_windows="",
        learning_rate="", lora_rank="", gradient_accumulation_steps="",
        dense_mlp_lora_rank="", expert_lora_rank="4", head_lora_rank="",
        max_steps="7")
    config = config_from_args(build_arg_parser().parse_args(argv[3:]+["--dry-run"]))
    assert config.sequence.micro_batch_size == 8
    assert config.schedule.gradient_accumulation_steps == 10
    assert config.lora_rank == config.dense_mlp_lora_rank == 128
    assert config.expert_lora_rank == 4
    assert config.head_lora_rank == 32
    assert config.full_save_interval_windows == 24 and config.full_save_interval_steps == 0
    assert config.max_steps == 7
    assert config.learning_rate == TRAINING_DEFAULTS.learning_rate
    assert config.model_path == TRAINING_DEFAULTS.model_path
    assert not hasattr(config, "history_turn_sample_ratio")
    assert not hasattr(config, "supervision_policy")


def test_desktop_launch_overrides_do_not_modify_global_defaults():
    values = training_form_defaults(SimpleNamespace(training_expert_lora_rank=4,
                                                    training_target_epochs=3,
                                                    training_max_resident_layers=5))
    assert values["expert_lora_rank"] == 4
    assert values["target_epochs"] == 3
    assert values["max_resident_layers"] == 5
    assert TRAINING_DEFAULTS.expert_lora_rank == 8
    assert TRAINING_DEFAULTS.target_epochs == 1
    assert TRAINING_DEFAULTS.max_resident_layers == 1


@pytest.mark.parametrize("old_option", [
    "--training-max-resident-parameter-gb", "--training-checkpoint-recompute-layers",
])
def test_desktop_parser_does_not_expose_removed_residency_knobs(old_option):
    with pytest.raises(SystemExit):
        desktop_parser().parse_args([old_option, "4"])


def test_reset_parameter_form_preserves_model_output_and_session_paths():
    from guipilot.recorder.training_page import TrainingPageMixin

    class Var:
        def __init__(self, value):
            self.value = value
        def set(self, value):
            self.value = value
        def get(self):
            return self.value
    form = SimpleNamespace(training_process=None, training_model_path=Var("my-model"),
        training_output_dir=Var("my-output"), training_session_dirs=Var("my-session"),
        training_micro_batch_size=Var("4"), training_gradient_accumulation_steps=Var("6"),
        training_lora_rank=Var("64"), training_dense_mlp_lora_rank=Var("96"),
        training_expert_lora_rank=Var("64"),
        training_max_resident_layers=Var("8"), training_full_save_interval_windows=Var("36"),
        training_debug_profile=Var(True))
    TrainingPageMixin.reset_training_defaults(form)
    assert form.training_micro_batch_size.get() == "8"
    assert form.training_gradient_accumulation_steps.get() == "10"
    assert form.training_lora_rank.get() == form.training_dense_mlp_lora_rank.get() == "128"
    assert form.training_expert_lora_rank.get() == "8"
    assert form.training_debug_profile.get() is False
    assert form.training_max_resident_layers.get() == str(TRAINING_DEFAULTS.max_resident_layers)
    assert form.training_full_save_interval_windows.get() == "24"
    assert form.training_model_path.get() == "my-model"
    assert form.training_output_dir.get() == "my-output"
    assert form.training_session_dirs.get() == "my-session"
