"""Three training stages are explicit client choices; these tests create no UI."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.model_training_mode import TRAINING_MODES, TRAINING_MODE_LABELS
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import training_mode_prefill, training_mode_status, build_production_training_command
from tests.test_training_new_data_phase_client import Value, command_options, form


@pytest.mark.parametrize("mode", TRAINING_MODES)
def test_shared_default_and_explicit_mode_argv(mode, tmp_path):
    parser = build_arg_parser()
    assert parser.parse_args([]).training_training_mode is None
    values = training_form_defaults(parser.parse_args(["--training-training-mode", mode]))
    assert values["training_mode"] == mode
    argv, _ = build_production_training_command(**command_options(tmp_path), training_mode=mode)
    assert argv[argv.index("--training-mode") + 1] == mode
    assert TRAINING_DEFAULTS.training_mode == "action_only"


@pytest.mark.parametrize("payload,expected", [({}, "action_only"),
    ({"guipilot_history_initialization": {"provenance": "unused"}}, "action_only"),
    ({"guipilot_training": {"version": 1}}, "joint"),
    ({"guipilot_training": {"training_mode": "history_only"}}, "history_only")])
def test_source_prefill_preserves_legacy_or_saved_stage_without_activation(tmp_path, payload, expected):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    assert training_mode_prefill(source, requested="action_only", explicit=False) == expected
    assert training_mode_prefill(source, requested="action_only", explicit=True) == "action_only"


def test_mode_description_keeps_optimizer_inheritance_independent(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"guipilot_training": {"training_mode": "action_only"}}), encoding="utf-8")
    (source / "guipilot_production_manifest.json").write_text("{}", encoding="utf-8")
    for new_phase in (False, True):
        text = training_mode_status(source, requested="history_only", start_new_data_phase=new_phase)
        assert "独立开关" in text and "保持样本进度" in text
        assert "全部Adam" not in text


def test_client_selection_sets_explicit_flag_and_command_does_not_lose_choice(tmp_path):
    owner = form(tmp_path)
    owner.training_training_mode = Value("action_only")
    owner.training_training_mode_label = Value(TRAINING_MODE_LABELS["history_only"])
    owner._refresh_training_mode_status = lambda: None
    TrainingPageMixin._on_training_mode_changed(owner)
    assert owner.training_training_mode.get() == "history_only" and owner.training_training_mode_explicit
    argv = TrainingPageMixin._training_command(owner)
    assert argv[argv.index("--training-mode") + 1] == "history_only"


def test_untouched_form_inherits_source_but_explicit_choice_is_not_overwritten(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"guipilot_training": {"training_mode": "joint"}}), encoding="utf-8")
    owner = SimpleNamespace(training_model_path=Value(str(source)), training_training_mode=Value("action_only"),
        training_training_mode_label=Value(""), training_training_mode_explicit=False,
        _refresh_training_mode_status=lambda: None)
    TrainingPageMixin._on_training_mode_model_changed(owner)
    assert owner.training_training_mode.get() == "joint"
    owner.training_training_mode_explicit = True
    owner.training_training_mode.set("action_only")
    TrainingPageMixin._on_training_mode_model_changed(owner)
    assert owner.training_training_mode.get() == "action_only"


def test_mode_metadata_and_desktop_entry_import_no_torch():
    code = ('import sys; from guipilot.recorder.app import build_arg_parser; '
            'from guipilot.recorder.training_ui import training_mode_prefill; '
            'assert build_arg_parser().parse_args([]).training_training_mode is None; '
            'assert "torch" not in sys.modules; assert "guipilot.models" not in sys.modules')
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
