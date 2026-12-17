"""Current decision-sample UI contracts, with no window/GPU/process launch."""
from dataclasses import fields
import inspect
import json
from types import SimpleNamespace

import pytest

from guipilot.deployment import EVAL_REPORT_SCHEMA
from guipilot.sample_contract import current_sample_contract
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.execution_page import ExecutionPageMixin, INTENTION_LABELS, MODEL_LABELS
from guipilot.recorder.execution_ui import (
    ARMING_PHRASE, ExecutionLaunchConfig, execution_command, validate_production_eval_report,
)
from guipilot.recorder.recording_config import (
    RecorderLaunchConfig, build_launch_config_from_values, build_record_session_argv,
)
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import (
    build_production_training_command, training_decision_sample_count, training_loss_policy,
    training_phase_markers, training_token_weighted_loss_trend,
)
from tests.test_training_start_tokens_client import Value, form, source


@pytest.mark.parametrize("flag,value", [
    ("--training-supervision-policy", "all"), ("--training-supervision-policy", "keyframes"),
    ("--training-history-turn-sample-ratio", "1.0"),
    ("--recording-long-interval-threshold-ms", "1000"), ("--recording-late-observation-margin-ms", "30"),
])
def test_removed_desktop_choices_are_rejected_not_silently_ignored(flag, value):
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args([flag, value])


def test_command_builder_has_no_legacy_sampling_choices(tmp_path):
    parameters = inspect.signature(build_production_training_command).parameters
    assert "supervision_policy" not in parameters and "history_turn_sample_ratio" not in parameters
    app = form(tmp_path, source(tmp_path, False), requested=False)
    argv = app._training_command()
    assert "--supervision-policy" not in argv and "--history-turn-sample-ratio" not in argv
    assert "--no-train-start-tokens" in argv


def test_effective_decision_preview_never_falls_back_to_all_raw_observations():
    assert training_decision_sample_count(SimpleNamespace(turn_count=900, included_turn_count=0)) == 0
    assert training_decision_sample_count(SimpleNamespace(turn_count=900, included_turn_count=12)) == 12
    summary = SimpleNamespace(turn_count=900, included_turn_count=12, decision_sample_count=7)
    assert training_decision_sample_count(summary) == 7
    assert TrainingPageMixin._training_planned_steps_per_epoch(object(), summary) == 7
    empty = SimpleNamespace(turn_count=900, included_turn_count=0)
    assert TrainingPageMixin._training_planned_steps_per_epoch(object(), empty) == 0
    owner = SimpleNamespace(_training_target_epochs_int=lambda: 1)
    assert TrainingPageMixin._training_progress_summary(owner, None, empty) == "无有效关键决策帧"


def test_old_all_checkpoint_cannot_be_labeled_as_next_decision_sample_in_continue(tmp_path):
    app = form(tmp_path, source(tmp_path), requested=False)
    app._closing = False
    app.training_start_button = SimpleNamespace(configure=lambda **_kw: None)
    app.training_status_text = Value()
    app._reset_training_control_buttons = lambda: None
    launches = []
    app.start_training = lambda: launches.append(True)
    state = {"sample_cursor": 15276, "supervision_policy": "all", "global_step": 1283}
    selected = SimpleNamespace(artifact_dir=tmp_path / "old", training_state=state.copy())
    app._finish_training_resume_lookup((tmp_path / "output").resolve(), selected, "")
    assert not launches
    assert "旧采样协议不能直接继续" in app.training_status_text.get()
    assert "样本从头开始" in app.training_status_text.get()
    assert selected.training_state == state


@pytest.mark.parametrize("invalid", [None, "false", 0, 1, []])
def test_loss_policy_display_requires_an_actual_boolean(invalid):
    assert training_loss_policy({"train_start_tokens": invalid}) is None


def test_loss_trend_restarts_when_masking_definition_changes_and_old_logs_keep_original_behavior():
    old = [(1, 9., {"supervised_token_count": 10}), (2, 1., {"supervised_token_count": 10})]
    d = 2**(-10/2048)
    assert training_token_weighted_loss_trend(old)[-1] == pytest.approx((2, (9*d+1)/(d+1), 20))
    rows = [(1, 9., {"supervised_token_count": 10, "train_start_tokens": True}),
            (2, 1., {"supervised_token_count": 10, "train_start_tokens": False})]
    assert training_token_weighted_loss_trend(rows)[-1] == (2, 1., 10)
    assert training_token_weighted_loss_trend(old[:1] + rows[1:])[-1] == (2, 1., 10)


def test_same_batch_and_accumulation_but_changed_loss_policy_gets_a_new_marker():
    base = {"configured_micro_batch_size": 20, "gradient_accumulation_steps": 3}
    rows = [(1283, 4., base), (1284, 3., dict(base, train_start_tokens=False, phase_start_global_step=1283)),
            (1290, 2., dict(base, train_start_tokens=True, phase_start_global_step=1289))]
    assert training_phase_markers(rows) == (
        (1283, "B20/G3"), (1284, "B20/G3 · 起始关"), (1290, "B20/G3 · 起始开"))


def test_green_trend_does_not_connect_points_across_loss_policy_boundaries():
    class Canvas:
        def __init__(self): self.lines = []
        def winfo_width(self): return 520
        def winfo_height(self): return 250
        def delete(self, *_args): pass
        def create_text(self, *_xy, **_options): pass
        def create_oval(self, *_xy, **_options): pass
        def create_line(self, *xy, **options): self.lines.append((xy, options))
    base = {"configured_micro_batch_size": 20, "gradient_accumulation_steps": 3, "supervised_token_count": 10}
    rows = [(10, 9., dict(base, train_start_tokens=True)), (11, 7., dict(base, train_start_tokens=True)),
            (12, 3., dict(base, train_start_tokens=False)), (13, 1., dict(base, train_start_tokens=False))]
    canvas = Canvas()
    app = SimpleNamespace(training_loss_canvas=canvas, _read_training_losses=lambda: rows,
                          _update_training_loss_table=lambda _rows: None)
    TrainingPageMixin.render_training_loss_canvas(app)
    green = [xy for xy, options in canvas.lines if options.get("fill") == "#2F9461"]
    assert len(green) == 2
    assert green[0][2] < green[1][0]


def test_recording_ui_config_has_no_target_window_or_late_insertion(tmp_path):
    args = build_arg_parser().parse_args([])
    assert not hasattr(args, "recording_event_main_frame_window_ms")
    assert "event_main_frame_window_ms" not in {field.name for field in fields(RecorderLaunchConfig)}
    assert "long_interval_threshold_ms" not in {field.name for field in fields(RecorderLaunchConfig)}
    assert "late_observation_margin_ms" not in {field.name for field in fields(RecorderLaunchConfig)}
    cfg = RecorderLaunchConfig(output_dir=tmp_path / "recording", system_prompt="test")
    argv = build_record_session_argv(cfg, {"left": 0, "top": 0, "width": 32, "height": 16})
    assert "--event-main-frame-window-ms" not in argv
    assert "--long-interval-threshold-ms" not in argv and "--late-observation-margin-ms" not in argv


@pytest.mark.parametrize("field", ["long_interval_threshold_ms", "late_observation_margin_ms"])
def test_programmatic_old_recording_controls_are_explicitly_rejected(tmp_path, field):
    with pytest.raises(ValueError, match="补帧参数已删除"):
        build_launch_config_from_values({"output_dir": str(tmp_path), "system_prompt": "test", field: 30})


@pytest.mark.parametrize("mode", ["disabled", "required", "optional"])
def test_execution_modes_and_history_cap_are_explicitly_propagated(mode, tmp_path):
    config = ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test",
                                   intention_mode=mode, max_history_prefix_tokens=8192)
    argv = execution_command(config, control_file=tmp_path / "stop.json", generation="one")
    assert argv[argv.index("--intention-mode")+1] == mode
    assert argv[argv.index("--max-history-prefix-tokens")+1] == "8192"
    assert "--memory-slots" not in argv and "--max-action-history-tokens" not in argv
    parsed = build_arg_parser().parse_args(["--execution-intention-mode", mode,
                                           "--execution-max-history-prefix-tokens", "8192"])
    assert parsed.execution_intention_mode == mode and parsed.execution_max_history_prefix_tokens == 8192


@pytest.mark.parametrize("bad", [0, -1, True, "32768", 1.5])
def test_execution_history_budget_is_a_positive_integer(bad, tmp_path):
    with pytest.raises(ValueError, match="正整数"):
        ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test",
                              max_history_prefix_tokens=bad).validate()


@pytest.mark.parametrize("trained,mode,allowed", [
    (False, "optional", False), (False, "disabled", True),
    (False, "required", True), (True, "optional", True),
])
def test_model_start_token_policy_is_checked_before_launch_without_changing_user_mode(
    tmp_path, trained, mode, allowed,
):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "guipilot_production_manifest.json"
    manifest_path.write_text(json.dumps({"training_state": {"train_start_tokens": trained}}), encoding="utf-8")
    original = manifest_path.read_bytes()
    config = ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test",
                                   model="gui-vla", intention_mode=mode)
    if allowed:
        config.validate()
        argv = execution_command(config, control_file=tmp_path / "stop", generation="one")
        assert argv[argv.index("--intention-mode")+1] == mode
    else:
        with pytest.raises(ValueError, match="此模型未训练起始标签，请选直接动作或先意图"):
            execution_command(config, control_file=tmp_path / "stop", generation="one")
    assert config.intention_mode == mode
    assert manifest_path.read_bytes() == original


@pytest.mark.parametrize("cap", [1, 64, 512])
def test_action_steps_is_an_upper_cap_not_a_fixed_one_step_default(tmp_path, cap):
    config = ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test", action_steps=cap)
    config.validate()
    assert ExecutionLaunchConfig.__dataclass_fields__["action_steps"].default == 64
    argv = execution_command(config, control_file=tmp_path / "stop", generation="one")
    assert argv[argv.index("--action-steps")+1] == str(cap)


@pytest.mark.parametrize("bad", [0, -1, True, 513, 1.5])
def test_action_segment_cap_rejects_invalid_or_unbounded_values(tmp_path, bad):
    with pytest.raises(ValueError, match="最大动作段数"):
        ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test", action_steps=bad).validate()


def report(tmp_path, **changes):
    payload = {"schema": EVAL_REPORT_SCHEMA, "version": 1, "ok": True,
               "decode_config": {"max_steps": 64, "stop_at_message_end": True}, "input_protocol": "qwen_session",
               "model": "gui-vla", "checkpoint": str(tmp_path), "sample_count": 8,
               "token_exact_accuracy": 1., "control_exact_accuracy": 1.,
               "sample_contract": current_sample_contract(), "intention_mode": "disabled",
               "max_history_prefix_tokens": 32768}
    payload.update(changes)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("changes,match", [({"intention_mode": None}, "输出模式"),
                                        ({"intention_mode": "required"}, "输出模式"),
                                        ({"max_history_prefix_tokens": 8192}, "历史前缀"),
                                        ({"sample_contract": None}, "关键决策帧协议"),
                                        ({"decode_config": {"max_steps": 64, "stop_at_message_end": False}}, "完整轨迹")])
def test_native_report_gate_binds_mode_cap_and_current_contract(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        validate_production_eval_report(report(tmp_path, **changes), tmp_path, intention_mode="disabled")


def test_native_ui_rejects_old_model_contract_before_report_validation(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"guipilot_training": {}}), encoding="utf-8")
    (tmp_path / "guipilot_production_manifest.json").write_text(json.dumps({"training_state": {}}), encoding="utf-8")
    config = ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="test", model="gui-vla",
                                   source="screen", executor="native", target_hwnd=123,
                                   allow_real_input=True, arming_phrase=ARMING_PHRASE)
    with pytest.raises(ValueError, match="旧采样协议不可执行"):
        config.validate()


def test_offline_evaluation_button_passes_same_prefix_mode_and_budget_without_launching(tmp_path, monkeypatch):
    from guipilot.recorder import execution_page
    model, session = tmp_path / "model", tmp_path / "session"
    model.mkdir()
    session.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (session / "session.json").write_text("{}", encoding="utf-8")
    launches = []
    owner = SimpleNamespace(
        _execution_busy=lambda: None, execution_model_label=Value(next(iter(MODEL_LABELS))),
        execution_model_path=Value(str(model)), execution_eval_session=Value(str(session)),
        execution_action_steps=Value("1"), execution_max_history_prefix_tokens=Value("8192"),
        execution_intention_label=Value(next(k for k, v in INTENTION_LABELS.items() if v == "required")),
        _launch_execution_job=lambda *a, **kw: launches.append((a, kw)), execution_status=Value(), root=None,
    )
    monkeypatch.setattr(execution_page, "gui_work_dir", lambda: tmp_path)
    monkeypatch.setattr(execution_page.messagebox, "showerror", lambda *_a, **_kw: pytest.fail("unexpected UI error"))
    ExecutionPageMixin.start_execution_evaluation(owner)
    argv = launches[0][0][0]
    assert argv[argv.index("--intention-mode")+1] == "required"
    assert argv[argv.index("--max-history-prefix-tokens")+1] == "8192"
    assert not (tmp_path / "execution").exists()
