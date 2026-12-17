"""Start-token loss choices stay visible and explicit without launching Tk/CUDA."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.sample_contract import current_sample_contract
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import build_production_training_command, training_start_tokens_prefill


ROOT = Path(__file__).resolve().parents[1]


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def source(tmp_path, saved=None, *, name="model"):
    path = tmp_path / name
    path.mkdir()
    state = {"sample_contract": current_sample_contract()}
    if saved is not None:
        state["train_start_tokens"] = saved
    (path / "guipilot_production_manifest.json").write_text(
        json.dumps({"training_state": state}), encoding="utf-8")
    return path


def form(tmp_path, model, *, requested=True, explicit=True):
    app = TrainingPageMixin()
    for name in TRAINING_DEFAULTS.__dataclass_fields__:
        setattr(app, "training_" + name, Value(getattr(TRAINING_DEFAULTS, name)))
    app.training_model_path = Value(str(model))
    app.training_output_dir = Value(str(tmp_path / "output"))
    app.training_metrics_path = Value()
    app.training_train_start_tokens = Value(requested)
    app.training_train_start_tokens_explicit = explicit
    app._training_session_dir_list = lambda: [tmp_path / "recording"]
    return app


def command_options(tmp_path):
    return dict(session_dirs=[tmp_path / "recording"], model_path=str(tmp_path / "model"),
                output_dir=tmp_path / "output", target_epochs="2", max_resident_layers="1",
                pinned_frozen_parameter_gb="64", micro_batch_size="20", gradient_accumulation_steps="3",
                max_history_prefix_tokens="32768", full_save_interval_steps="36",
                learning_rate="1e-5")


@pytest.mark.parametrize("argv,expected", [([], None), (["--training-train-start-tokens"], True),
                                         (["--no-training-train-start-tokens"], False)])
def test_app_prefill_distinguishes_unspecified_and_both_explicit_values(argv, expected):
    parsed = build_arg_parser().parse_args(argv)
    assert parsed.training_train_start_tokens is expected
    assert training_form_defaults(parsed)["train_start_tokens"] is (True if expected is None else expected)


@pytest.mark.parametrize("value", [True, False])
def test_command_always_passes_one_unambiguous_loss_policy(tmp_path, value):
    argv, _ = build_production_training_command(**command_options(tmp_path), train_start_tokens=value)
    positive, negative = "--train-start-tokens", "--no-train-start-tokens"
    assert argv.count(positive) == int(value)
    assert argv.count(negative) == int(not value)
    assert not (tmp_path / "output").exists()


def test_default_command_matches_cli_true_default(tmp_path):
    argv, _ = build_production_training_command(**command_options(tmp_path))
    assert TRAINING_DEFAULTS.train_start_tokens is True
    assert "--train-start-tokens" in argv and "--no-train-start-tokens" not in argv


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true"])
def test_command_rejects_truthiness_instead_of_silently_training_labels(tmp_path, value):
    with pytest.raises(ValueError, match="布尔"):
        build_production_training_command(**command_options(tmp_path), train_start_tokens=value)


@pytest.mark.parametrize("saved", [None, True, False])
def test_untouched_prefill_inherits_small_manifest_field_and_legacy_true(tmp_path, saved):
    model = source(tmp_path, saved)
    before = (model / "guipilot_production_manifest.json").read_bytes()
    actual = training_start_tokens_prefill(model, requested=True, explicit=False)
    assert actual is (True if saved is None else saved)
    assert (model / "guipilot_production_manifest.json").read_bytes() == before
    assert training_start_tokens_prefill(tmp_path / "base", requested=False, explicit=False) is True


@pytest.mark.parametrize("requested", [True, False])
def test_explicit_choice_wins_even_when_source_is_missing_or_damaged(tmp_path, requested):
    model = source(tmp_path, not requested)
    (model / "guipilot_production_manifest.json").write_text("invalid json", encoding="utf-8")
    assert training_start_tokens_prefill(model, requested=requested, explicit=True) is requested


@pytest.mark.parametrize("saved", ["false", 0, [], {}])
def test_untouched_prefill_rejects_invalid_saved_boolean(tmp_path, saved):
    with pytest.raises(ValueError, match="布尔"):
        training_start_tokens_prefill(source(tmp_path, saved), requested=True, explicit=False)


@pytest.mark.parametrize("explicit", [None, True, False])
def test_controller_preserves_explicit_false_separately_from_unset(explicit):
    path = ROOT / "guipilot/recorder/desktop_controller.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    attrs = {"training_train_start_tokens", "training_train_start_tokens_explicit"}
    assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and t.attr in attrs for t in n.targets)]
    owner = SimpleNamespace()
    args = SimpleNamespace(training_train_start_tokens=explicit)
    namespace = dict(self=owner, args=args, tk=SimpleNamespace(BooleanVar=Value),
                     form_defaults=training_form_defaults(args))
    exec(compile(ast.fix_missing_locations(ast.Module(body=assignments, type_ignores=[])), str(path), "exec"), namespace)
    assert owner.training_train_start_tokens.get() is (True if explicit is None else explicit)
    assert owner.training_train_start_tokens_explicit is (explicit is not None)


@pytest.mark.parametrize("requested,saved", [(False, True), (True, False)])
@pytest.mark.parametrize("is_continue", [False, True])
def test_start_and_continue_honor_visible_user_value_not_old_source(tmp_path, requested, saved, is_continue):
    app = form(tmp_path, source(tmp_path, saved), requested=requested)
    app._training_continue_launch = is_continue
    argv = app._training_command()
    assert ("--train-start-tokens" in argv) is requested
    assert ("--no-train-start-tokens" in argv) is (not requested)
    assert app.training_train_start_tokens.get() is requested


def test_saved_false_can_be_reenabled_and_new_model_prefill_does_not_override_user(tmp_path):
    app = form(tmp_path, source(tmp_path, False), explicit=False)
    app._on_training_start_tokens_model_changed()
    assert app.training_train_start_tokens.get() is False
    assert "--no-train-start-tokens" in app._training_command()
    app.training_train_start_tokens.set(True)
    app._on_training_start_tokens_changed()
    app._on_training_start_tokens_model_changed()
    assert app.training_train_start_tokens_explicit is True
    assert "--train-start-tokens" in app._training_command()


def test_untouched_model_path_changes_refresh_the_visible_saved_policy(tmp_path):
    app = form(tmp_path, source(tmp_path, False), explicit=False)
    app._on_training_start_tokens_model_changed()
    assert app.training_train_start_tokens.get() is False
    app.training_model_path.set(str(source(tmp_path, True, name="second")))
    app._on_training_start_tokens_model_changed()
    assert app.training_train_start_tokens.get() is True


def test_reset_defaults_is_an_explicit_true_choice_not_automatic_saved_false(tmp_path):
    app = form(tmp_path, source(tmp_path, False), requested=False, explicit=False)
    app.training_process = None
    app.reset_training_defaults()
    assert app.training_train_start_tokens.get() is True
    assert app.training_train_start_tokens_explicit is True
    assert "--train-start-tokens" in app._training_command()


@pytest.mark.parametrize("requested,saved,explicit,expected", [
    (False, True, True, False), (True, False, True, True), (True, False, False, False),
])
def test_real_continue_callback_preserves_explicit_value_or_inherits_saved_false(
    tmp_path, requested, saved, explicit, expected,
):
    model = source(tmp_path, saved)
    app = form(tmp_path, model, requested=requested, explicit=explicit)
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app.training_status_text = Value()
    app._reset_training_control_buttons = lambda: None
    commands = []
    app.start_training = lambda: commands.append(app._training_command())
    selected = SimpleNamespace(artifact_dir=model, training_state={"train_start_tokens": saved,
                                                                "sample_contract": current_sample_contract()})
    app._finish_training_resume_lookup((tmp_path / "output").resolve(), selected, "")
    assert ("--train-start-tokens" in commands[0]) is expected
    assert app.training_train_start_tokens.get() is expected
    assert selected.training_state == {"train_start_tokens": saved, "sample_contract": current_sample_contract()}


def test_policy_edit_during_preflight_rejects_stale_success_without_launching(tmp_path):
    app = form(tmp_path, source(tmp_path, True))
    old_argv = tuple(app._training_command())
    process = SimpleNamespace(poll=lambda: 0)
    app.training_launch_preflight_process = process
    app._training_launch_preflight_generation = 9
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app.training_status_text = Value()
    app._reset_training_control_buttons = lambda: None
    errors, launches = [], []
    app._training_configuration_error = errors.append
    app._run_training_subprocess = lambda *_args: launches.append(_args)
    app.training_train_start_tokens.set(False)
    app._on_training_start_tokens_changed()
    app._finish_training_launch_preflight(9, process, old_argv, "ready", False, "")
    assert not launches
    assert len(errors) == 1 and "配置已改变" in errors[0]


def test_client_option_and_prefill_never_import_models_training_cli_or_torch():
    script = """
import importlib.abc, sys
class NoHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'fla') or fullname.startswith('guipilot.models')
                or fullname == 'guipilot.training.cli'):
            raise AssertionError('Heavy import: '+fullname)
sys.meta_path.insert(0, NoHeavy())
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_ui import training_start_tokens_prefill
from guipilot.recorder.training_page import TrainingPageMixin
assert build_arg_parser().parse_args(['--no-training-train-start-tokens']).training_train_start_tokens is False
assert training_start_tokens_prefill('not-a-checkpoint',requested=True,explicit=False) is True
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                   capture_output=True, text=True, check=True)
