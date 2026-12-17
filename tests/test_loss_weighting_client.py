"""Objective selection/display contracts with no real GUI, model or launch."""
import json
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import (
    LOSS_WEIGHTING_LABELS, build_production_training_command, training_loss_definition,
    training_loss_weighting_label_for_value, training_loss_weighting_prefill,
    training_objective_status_lines, training_phase_markers, training_token_weighted_loss_trend,
    training_window_loss_status_line,
)
from guipilot.sample_contract import current_sample_contract
from tests.test_training_start_tokens_client import Value, command_options, form, source


def objective_source(tmp_path, policy=None):
    model = source(tmp_path, False)
    path = model / "guipilot_production_manifest.json"
    state = {"sample_contract": current_sample_contract(), "train_start_tokens": False}
    if policy is not None:
        state["loss_weighting"] = policy
    path.write_text(json.dumps({"training_state": state}), encoding="utf-8")
    return model


def objective_form(tmp_path, model, policy="inverse_frequency", *, explicit=True):
    app = form(tmp_path, model, requested=False)
    app.training_loss_weighting = Value(policy)
    app.training_loss_weighting_label = Value(training_loss_weighting_label_for_value(policy))
    app.training_loss_weighting_explicit = explicit
    return app


@pytest.mark.parametrize("argv,expected", [([], None), (["--training-loss-weighting", "uniform"], "uniform"),
                                         (["--training-loss-weighting", "inverse_frequency"], "inverse_frequency")])
def test_objective_prefill_is_explicit_or_uses_the_shared_default(argv, expected):
    args = build_arg_parser().parse_args(argv)
    assert args.training_loss_weighting == expected
    assert training_form_defaults(args)["loss_weighting"] == (TRAINING_DEFAULTS.loss_weighting if expected is None else expected)


@pytest.mark.parametrize("mode", ["uniform", "inverse_frequency"])
def test_command_forwards_exact_objective_not_groups_or_smoothing(tmp_path, mode):
    argv, _path = build_production_training_command(**command_options(tmp_path), loss_weighting=mode)
    assert argv.count("--loss-weighting") == 1
    assert argv[argv.index("--loss-weighting")+1] == mode
    assert not (tmp_path / "output").exists()
    assert set(LOSS_WEIGHTING_LABELS.values()) == {"uniform", "inverse_frequency"}


@pytest.mark.parametrize("bad", [None, True, "inverse", "smoothed", "grouped", "clipped"])
def test_unknown_objectives_are_not_silently_reinterpreted(tmp_path, bad):
    with pytest.raises(ValueError, match="损失模式"):
        build_production_training_command(**command_options(tmp_path), loss_weighting=bad)


@pytest.mark.parametrize("saved", [None, "uniform", "inverse_frequency"])
def test_untouched_form_inherits_saved_objective_or_legacy_uniform(tmp_path, saved):
    model = objective_source(tmp_path, saved)
    before = (model / "guipilot_production_manifest.json").read_bytes()
    actual = training_loss_weighting_prefill(model, requested="uniform", explicit=False)
    assert actual == (saved or "uniform")
    assert (model / "guipilot_production_manifest.json").read_bytes() == before


def test_visible_user_choice_wins_over_continue_source_policy(tmp_path):
    model = objective_source(tmp_path, "inverse_frequency")
    app = objective_form(tmp_path, model, "uniform", explicit=False)
    app._on_training_loss_weighting_model_changed()
    assert app.training_loss_weighting.get() == "inverse_frequency"
    assert app.training_loss_weighting_label.get() == "全局逆词频加权"
    app.training_loss_weighting_label.set("普通交叉熵")
    app._on_training_loss_weighting_changed()
    app._on_training_loss_weighting_model_changed()
    assert app.training_loss_weighting.get() == "uniform"
    assert app.training_loss_weighting_explicit is True
    argv = app._training_command(is_continue=True)
    assert argv[argv.index("--loss-weighting")+1] == "uniform"


def test_untouched_actual_continue_callback_loads_saved_objective_without_faking_new_stage(tmp_path):
    model = objective_source(tmp_path, "inverse_frequency")
    app = objective_form(tmp_path, model, "uniform", explicit=False)
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app.training_status_text = Value()
    app._reset_training_control_buttons = lambda: None
    commands = []
    app.start_training = lambda: commands.append(app._training_command())
    state = {"sample_contract": current_sample_contract(), "loss_weighting": "inverse_frequency"}
    app._finish_training_resume_lookup((tmp_path / "output").resolve(),
        SimpleNamespace(artifact_dir=model, training_state=state.copy()), "")
    assert commands[0][commands[0].index("--loss-weighting")+1] == "inverse_frequency"
    assert "--start-new-data-phase" not in commands[0]


def test_fresh_base_inverse_run_does_not_inherit_an_old_adam_stage(tmp_path):
    raw_model = tmp_path / "raw-qwen"
    raw_model.mkdir()
    app = objective_form(tmp_path, raw_model)
    app.training_start_new_data_phase.set(False)
    argv = app._training_command(is_continue=False)
    assert argv[argv.index("--model-path")+1] == str(raw_model.resolve())
    assert argv[argv.index("--loss-weighting")+1] == "inverse_frequency"
    assert "--no-train-start-tokens" in argv
    assert "--start-new-data-phase" not in argv
    assert not (tmp_path / "output").exists()


def test_objective_edit_during_preflight_invalidates_the_old_command(tmp_path):
    app = objective_form(tmp_path, objective_source(tmp_path, "inverse_frequency"))
    original = tuple(app._training_command())
    process = SimpleNamespace(poll=lambda: 0)
    app.training_launch_preflight_process = process
    app._training_launch_preflight_generation = 7
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app.training_status_text = Value()
    app._reset_training_control_buttons = lambda: None
    errors, launches = [], []
    app._training_configuration_error = errors.append
    app._run_training_subprocess = lambda *_args: launches.append(_args)
    app.training_loss_weighting_label.set("普通交叉熵")
    app._on_training_loss_weighting_changed()
    app._finish_training_launch_preflight(7, process, original, "ready", False, "")
    assert not launches
    assert len(errors) == 1 and "配置已改变" in errors[0]
    assert app.training_loss_weighting.get() == "uniform"


def test_trend_uses_unweighted_ce_even_when_the_training_objective_is_inverse_frequency():
    mode = {"loss_weighting": "inverse_frequency", "phase_id": "one"}
    rows = [(1, 1000., dict(mode, supervised_token_count=1, supervised_weight_mass=9., weighted_loss_sum=9000., loss_token_sum=1.)),
            (2, 9999., dict(mode, supervised_token_count=9, supervised_weight_mass=1., weighted_loss_sum=9999., loss_token_sum=27.))]
    d, a1, a9 = 2**(-9/10), 1-2**(-1/10), 1-2**(-9/10)
    expected = (d*a1+a9*3)/(d*a1+a9)
    trend = training_token_weighted_loss_trend(rows, half_life_tokens=10)
    assert trend[-1] == pytest.approx((2, expected, 10))
    shorter = training_token_weighted_loss_trend(rows, half_life_tokens=5)[-1]
    assert trend[-1][1] < shorter[1] < 3.
    assert shorter[2] == 10


def test_inverse_trend_requires_actual_unweighted_ce_instead_of_using_the_weighted_loss():
    for mass in (None, 0, True, float("nan")):
        rows = [(1, 2., dict(loss_weighting="inverse_frequency", supervised_token_count=5,
                            supervised_weight_mass=mass))]
        assert training_token_weighted_loss_trend(rows) == ()


@pytest.mark.parametrize("change", [{"loss_weighting": "uniform"}, {"phase_id": "two"},
                                    {"loss_objective_checksum": "other"}, {"loss_mask_policy": "changed"}])
def test_loss_definition_change_restarts_the_trend(change):
    base = dict(loss_weighting="inverse_frequency", phase_id="one", loss_objective_checksum="first",
                loss_mask_policy="program_provided_positions_v2", train_start_tokens=False,
                supervised_token_count=5, supervised_weight_mass=1.)
    changed = {**base, **change}
    assert training_loss_definition(base) != training_loss_definition(changed)
    rows = [(1, 9., dict(base, unweighted_loss=9.)), (2, 1., dict(changed, unweighted_loss=1.))]
    assert training_token_weighted_loss_trend(rows)[-1] == (2, 1., 5)


def test_weighted_window_and_detail_show_actual_objective_separate_from_raw_ce():
    data = dict(loss_weighting="inverse_frequency", window_weighted_loss_sum=6., window_weight_mass=2.,
                window_loss_token_sum=1000., window_supervised_token_count=100,
                window_unweighted_loss=5., unweighted_loss=4.25, supervised_weight_mass=.00001,
                gradient_accumulation_weight_mass=.00004)
    text = training_window_loss_status_line(data)
    assert "窗口加权目标：3.0000" in text and "未加权CE：5.0000" in text
    details = "\n".join(training_objective_status_lines(data, loss=2.5))
    assert "全局逆词频加权" in details and "加权目标：2.5000" in details
    assert "未加权CE（同mask）：4.2500" in details and "1e-05" in details
    assert training_objective_status_lines({}, loss=1.) == ()


def test_new_objective_phase_label_and_old_history_label_are_distinct():
    base = dict(configured_micro_batch_size=20, gradient_accumulation_steps=3, train_start_tokens=False)
    labels = training_phase_markers([(1, 1., base),
        (2, 1., dict(base, loss_weighting="inverse_frequency", phase_id="two", phase_start_global_step=1))])
    assert labels == ((1, "B20/G3 · 起始关"), (2, "B20/G3 · 起始关 · 逆频率"))


def test_chart_breaks_both_curves_at_objective_change_and_labels_the_new_objective():
    class Canvas:
        def __init__(self): self.lines, self.text = [], []
        def winfo_width(self): return 520
        def winfo_height(self): return 250
        def delete(self, *_a): pass
        def create_text(self, *_a, **kw): self.text.append(kw.get("text"))
        def create_line(self, *xy, **kw): self.lines.append((xy, kw))
        def create_oval(self, *_a, **_kw): pass
    base = dict(supervised_token_count=5, configured_micro_batch_size=20, gradient_accumulation_steps=3,
                train_start_tokens=False)
    rows = [(1, 9., base), (2, 7., base),
            (3, 3., dict(base, loss_weighting="inverse_frequency", supervised_weight_mass=1., unweighted_loss=3.)),
            (4, 1., dict(base, loss_weighting="inverse_frequency", supervised_weight_mass=1., unweighted_loss=1.))]
    canvas = Canvas()
    owner = SimpleNamespace(training_loss_canvas=canvas, _read_training_losses=lambda: rows,
                            _update_training_loss_table=lambda _rows: None)
    TrainingPageMixin.render_training_loss_canvas(owner)
    assert sum(kw.get("fill") == "#2378D4" for _xy, kw in canvas.lines) == 2
    assert sum(kw.get("fill") == "#2F9461" for _xy, kw in canvas.lines) == 2
    assert "训练损失（分段）" in canvas.text and "未加权CE EMA · 2048" in canvas.text
