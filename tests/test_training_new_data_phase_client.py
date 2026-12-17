"""Pure client tests: no Tk window, training CLI/model import, or real child."""
from __future__ import annotations

import argparse
import ast
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
from guipilot.model_training_mode import JOINT
from guipilot.config_defaults import (
    TRAINING_DEFAULTS, resolve_gui_path, resolved_form_value,
)
from guipilot.recorder import training_ui
from guipilot.sample_contract import current_sample_contract, validate_sample_contract
from guipilot.recorder.training_ui import (
    build_production_training_command,
    build_training_launch_preflight_command,
    training_launch_preflight_environment,
    training_start_new_data_phase_for_action,
    training_subprocess_log_path,
)


ROOT = Path(__file__).resolve().parents[1]


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Widget:
    def __init__(self):
        self.states = []

    def configure(self, **kwargs):
        self.states.append(kwargs)


def page_method(name, **extra):
    """Execute just the actual method AST, not the desktop import graph."""
    path = ROOT / "guipilot/recorder/training_page.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "TrainingPageMixin")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), method], type_ignores=[])
    namespace = dict(
        GUI_TOKENS_V1=GUI_TOKENS_V1, NATIVE_TEXT_V1=NATIVE_TEXT_V1, JOINT=JOINT,
        Path=Path, TRAINING_DEFAULTS=TRAINING_DEFAULTS,
        resolved_form_value=resolved_form_value, resolve_gui_path=resolve_gui_path,
        build_production_training_command=build_production_training_command,
        validate_sample_contract=validate_sample_contract,
        build_training_launch_preflight_command=build_training_launch_preflight_command,
        training_launch_preflight_environment=training_launch_preflight_environment,
        training_start_new_data_phase_for_action=training_start_new_data_phase_for_action,
        training_subprocess_log_path=training_subprocess_log_path,
    )
    namespace.update(extra)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def command_options(tmp_path):
    return dict(
        session_dirs=(tmp_path / "new material",), model_path=str(tmp_path / "old run/step-001"),
        output_dir=tmp_path / "new output", target_epochs="1", max_history_prefix_tokens="32768",
        max_resident_layers="1", pinned_frozen_parameter_gb="64", micro_batch_size="20",
        gradient_accumulation_steps="3",
        full_save_interval_steps="36", learning_rate="1e-5",
    )


@pytest.mark.parametrize('operation,inherit',[('start',True),('start',False),('continue',True),('continue',False)])
def test_command_builder_start_continue_and_optimizer_inheritance_are_independent(tmp_path,operation,inherit):
    options = command_options(tmp_path)
    ordinary, _ = build_production_training_command(**options)
    command, metrics = build_production_training_command(**options,
        training_operation=operation,inherit_optimizer=inherit)
    assert "--start-new-data-phase" not in ordinary
    assert "--start-new-data-phase" not in command
    assert ordinary[ordinary.index('--training-operation')+1]=='start'
    assert command[command.index('--training-operation')+1]==operation
    assert ('--inherit-optimizer' in command) is inherit
    assert ('--no-inherit-optimizer' in command) is (not inherit)
    assert metrics == (tmp_path / "new output/qwen-production-session-metrics.jsonl").resolve()
    assert command[command.index("--session-dir") + 1] == str((tmp_path / "new material").resolve())
    with pytest.raises(ValueError,match='新阶段选项已移除'):
        build_production_training_command(**options,start_new_data_phase=True)


def test_command_helpers_never_import_training_models_or_torch():
    script = """
import importlib.abc
import sys
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'fla') or fullname.startswith('guipilot.models')
                or fullname == 'guipilot.training.cli'):
            raise AssertionError('Heavy import from pure client helper: '+fullname)
sys.meta_path.insert(0, NoModels())
from guipilot.recorder.training_ui import training_start_new_data_phase_for_action
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.app import build_arg_parser
from guipilot.training import production_checkpoint
assert training_start_new_data_phase_for_action(True, is_continue=True) is False
assert build_arg_parser().parse_args([]).training_start_new_data_phase is False
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                   capture_output=True, text=True, check=True)


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_command_builder_does_not_accept_truthy_saved_option_values(tmp_path, value):
    with pytest.raises(ValueError, match="布尔"):
        build_production_training_command(**command_options(tmp_path), start_new_data_phase=value)


@pytest.mark.parametrize("requested,is_continue,expected", [
    (False, False, False), (True, False, True), (False, True, False), (True, True, False),
])
def test_only_explicit_start_can_enable_new_phase(requested, is_continue, expected):
    assert training_start_new_data_phase_for_action(requested, is_continue=is_continue) is expected


def test_desktop_flag_is_explicit_false_default_without_importing_app():
    path = ROOT / "guipilot/recorder/app.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
             and isinstance(n.args[0], ast.Constant)
             and n.args[0].value == "--training-start-new-data-phase"]
    assert len(calls) == 1
    parser = argparse.ArgumentParser()
    expression = ast.Module(body=[ast.Expr(value=calls[0])], type_ignores=[])
    exec(compile(ast.fix_missing_locations(expression), str(path), "exec"), {"parser": parser,"argparse":argparse})
    assert parser.parse_args([]).training_start_new_data_phase is False
    assert parser.parse_args(["--training-start-new-data-phase"]).training_start_new_data_phase is True


@pytest.mark.parametrize("explicit", [None, False, True])
def test_controller_prefill_never_inherits_artifact_training_options(explicit):
    path = ROOT / "guipilot/recorder/desktop_controller.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assignment = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Attribute) and t.attr == "training_start_new_data_phase"
                              for t in n.targets))
    args = SimpleNamespace(training_options={"start_new_data_phase": True})
    if explicit is not None:
        args.training_start_new_data_phase = explicit
    owner = SimpleNamespace()
    namespace = {"self": owner, "args": args, "tk": SimpleNamespace(BooleanVar=Value)}
    module = ast.Module(body=[assignment], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    assert owner.training_start_new_data_phase.get() is (explicit is True)


def form(tmp_path, *, requested=True, is_continue=False):
    owner = SimpleNamespace()
    for name in TRAINING_DEFAULTS.__dataclass_fields__:
        setattr(owner, "training_" + name, Value(getattr(TRAINING_DEFAULTS, name)))
    owner.training_model_path = Value(str(tmp_path / "old run/step-001"))
    owner.training_output_dir = Value(str(tmp_path / "new output"))
    owner.training_metrics_path = Value("")
    owner.training_start_new_data_phase = Value(requested)
    owner._training_continue_launch = is_continue
    owner._training_session_dir_list = lambda: [(tmp_path / "new material").resolve()]
    return owner


@pytest.mark.parametrize("is_continue", [False, True])
def test_form_command_is_pure_and_selects_operation_without_consuming_optimizer_choice(tmp_path, is_continue):
    method = page_method("_training_command")
    owner = form(tmp_path, is_continue=is_continue)
    argv = method(owner)
    assert "--start-new-data-phase" not in argv
    assert argv[argv.index('--training-operation')+1]==('continue' if is_continue else 'start')
    assert '--inherit-optimizer' in argv
    assert owner.training_inherit_optimizer.get() is True
    assert owner.training_start_new_data_phase.get() is True  # Stale hidden legacy state is ignored.
    assert not (tmp_path / "new output").exists()  # No precheck writes.


def test_form_preserves_invalid_numeric_text_for_short_preflight(tmp_path):
    owner = form(tmp_path)
    owner.training_learning_rate.set("invalid-number")
    argv = page_method("_training_command")(owner)
    assert argv[argv.index("--learning-rate")+1] == "invalid-number"
    assert owner.training_start_new_data_phase.get() is True
    assert not (tmp_path / "new output").exists()


def test_start_status_names_independent_optimizer_choice_without_launching(tmp_path):
    owner = form(tmp_path)
    owner.training_process = None
    owner.training_status_text = Value()
    owner._training_launch_preflight_busy = lambda: False
    owner._training_command = lambda **_kwargs: ["python", "--training-operation", "start", "--no-inherit-optimizer"]
    launches = []
    owner._start_training_launch_preflight = lambda argv, status, **_kwargs: launches.append((argv, status))
    page_method("start_training")(owner)
    assert "优化器按独立选项处理" in launches[0][1]
    assert launches[0][0][-1]=='--no-inherit-optimizer'
    assert owner._training_continue_launch is False


def test_continue_callback_ignores_pending_and_saved_true_flags(tmp_path):
    command = page_method("_training_command")
    owner = form(tmp_path)
    owner._closing = False
    owner.training_start_button = Widget()
    owner.training_status_text = Value()
    owner._reset_training_control_buttons = lambda: None
    captured = []
    owner.start_training = lambda: captured.extend(command(owner))
    selected = SimpleNamespace(artifact_dir=tmp_path / "new output/step-123", training_state={
        "sample_contract": current_sample_contract(),
        "start_new_data_phase": True, "training_options": {"start_new_data_phase": True},
    })
    page_method("_finish_training_resume_lookup")(
        owner, (tmp_path / "new output").resolve(), selected, "")
    assert "--start-new-data-phase" not in captured


def test_external_phase_log_is_unique_and_outside_fresh_output(tmp_path):
    output = tmp_path / "fresh"
    first = training_subprocess_log_path(output, start_new_data_phase=True)
    second = training_subprocess_log_path(output, start_new_data_phase=True)
    assert first != second
    assert first.parent == output.parent
    assert output not in first.parents
    assert training_subprocess_log_path(output) == output / "training-subprocess.log"
    assert not output.exists()


def test_preflight_uses_distinct_module_and_copied_hidden_gpu_environment(tmp_path):
    argv, _ = build_production_training_command(**command_options(tmp_path),training_operation='start',inherit_optimizer=False)
    checked = build_training_launch_preflight_command(argv)
    assert checked[:3] == [argv[0], "-m", "guipilot.training.launch_preflight"]
    assert checked[3:] == argv[3:]
    assert "guipilot.training.entrypoint" not in checked
    parent = dict(CUDA_VISIBLE_DEVICES="0", MIMALLOC_PURGE_DELAY="27")
    before = parent.copy()
    env = training_launch_preflight_environment(parent)
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["MIMALLOC_PURGE_DELAY"] == "27"
    assert parent == before


def preflight_harness(tmp_path, *, code=0, output='{"ok":true}', errors="", fail_thread=False):
    queued, callbacks, launches, popens, dialogs, killed = [], [], [], [], [], []

    class Child:
        returncode = None

        def poll(self):
            return self.returncode

        def communicate(self, *, timeout):
            self.returncode = code
            return output, errors

    child = Child()

    def popen(argv, **kwargs):
        popens.append((argv, kwargs))
        return child

    def terminate(process):
        killed.append(process)
        process.returncode = -15

    class Thread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            if fail_thread:
                raise RuntimeError("no reader")
            queued.append(self.target)

    owner = form(tmp_path)
    owner.training_process, owner._closing = None, False
    owner.training_start_button, owner.training_resume_button = Widget(), Widget()
    owner.training_start_new_data_phase_button = Widget()
    owner.training_status_text = Value()
    owner._reset_training_control_buttons = lambda: None
    owner._post_ui_callback = callbacks.append
    owner._training_configuration_error = dialogs.append
    owner._run_training_subprocess = lambda argv, status: launches.append((argv, status))
    command = page_method("_training_command")
    owner._training_command = lambda **kwargs: command(owner, **kwargs)
    busy = page_method("_training_launch_preflight_busy")
    owner._training_launch_preflight_busy = lambda: busy(owner)
    finish = page_method("_finish_training_launch_preflight")
    owner._finish_training_launch_preflight = lambda *args: finish(owner, *args)
    start = page_method(
        "_start_training_launch_preflight", os=os, json=json,
        subprocess=SimpleNamespace(Popen=popen, PIPE="PIPE", DEVNULL="DEVNULL"),
        threading=SimpleNamespace(Thread=Thread), terminate_process_tree=terminate,
    )
    owner._start_training_launch_preflight = lambda *args, **kwargs: start(owner, *args, **kwargs)
    close = page_method("_close_training_launch_preflight", terminate_process_tree=terminate)
    cancel = page_method("_cancel_training_launch_preflight")
    argv = owner._training_command()
    return SimpleNamespace(owner=owner, argv=argv, child=child, queued=queued, callbacks=callbacks,
                           launches=launches, popens=popens, dialogs=dialogs, killed=killed,
                           start=start, cancel=cancel, close=close)


def test_preflight_is_async_does_not_touch_tk_from_worker_and_gates_training(tmp_path):
    env = preflight_harness(tmp_path)
    before = dict(os.environ)
    env.start(env.owner, env.argv, "start")
    assert env.owner.training_launch_preflight_pending
    assert env.launches == [] and len(env.queued) == 1
    assert env.popens[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    assert dict(os.environ) == before
    snapshots = list(env.owner.training_start_button.states)
    env.queued.pop()()
    assert env.owner.training_launch_preflight_pending and env.launches == []
    assert env.owner.training_start_button.states == snapshots  # Worker posts only.
    env.callbacks.pop()()
    assert not env.owner.training_launch_preflight_pending
    assert len(env.launches) == 1 and env.dialogs == []
    assert env.owner.training_start_new_data_phase.get() is True  # Consumed by real Popen, not validation.
    assert not (tmp_path / "new output").exists()


def test_continue_action_survives_delayed_preflight_after_start_returns(tmp_path):
    env = preflight_harness(tmp_path)
    env.owner._training_continue_launch = True
    page_method("start_training")(env.owner)
    assert env.owner._training_continue_launch is False
    assert env.owner.training_start_new_data_phase.get() is True
    assert "--start-new-data-phase" not in env.popens[0][0]
    assert env.launches == []
    # Both worker and completion are deliberately run after Start returned,
    # when the transient _training_continue_launch marker is already cleared.
    env.queued.pop()()
    assert env.launches == []
    env.callbacks.pop()()
    assert len(env.launches) == 1 and env.dialogs == []
    assert "--start-new-data-phase" not in env.launches[0][0]


@pytest.mark.parametrize("code,output,errors", [
    (2, "", "invalid learning-rate"), (0, "{}", ""), (0, "not-json", ""),
])
def test_failed_preflight_never_launches_or_consumes_choice(tmp_path, code, output, errors):
    env = preflight_harness(tmp_path, code=code, output=output, errors=errors)
    env.start(env.owner, env.argv, "start")
    env.queued.pop()()
    env.callbacks.pop()()
    assert env.launches == [] and len(env.dialogs) == 1
    assert env.owner.training_start_new_data_phase.get() is True
    assert not env.owner.training_launch_preflight_pending
    assert not (tmp_path / "new output").exists()


def test_preflight_rechecks_user_edits_before_real_popen(tmp_path):
    env = preflight_harness(tmp_path)
    env.start(env.owner, env.argv, "start")
    env.owner.training_learning_rate.set("2e-5")
    env.queued.pop()()
    env.callbacks.pop()()
    assert env.launches == []
    assert "配置已改变" in env.dialogs[0]


def test_duplicate_start_and_continue_are_blocked_during_preflight(tmp_path):
    env = preflight_harness(tmp_path)
    env.start(env.owner, env.argv, "start")
    page_method("start_training")(env.owner)
    page_method("resume_training")(env.owner)
    assert len(env.popens) == 1 and env.launches == []


def test_closed_or_cancelled_close_never_autostarts_from_late_success(tmp_path):
    env = preflight_harness(tmp_path)
    env.start(env.owner, env.argv, "start")
    env.cancel(env.owner)
    assert env.close(env.owner) == ""
    env.queued.pop()()
    env.callbacks.pop()()
    assert env.launches == [] and env.killed == [env.child]
    assert not env.owner.training_launch_preflight_pending


def test_stale_preflight_result_cannot_clear_new_process_or_launch(tmp_path):
    env = preflight_harness(tmp_path)
    env.start(env.owner, env.argv, "start")
    env.queued.pop()()
    newer = object()
    env.owner.training_launch_preflight_process = newer
    env.callbacks.pop()()
    assert env.owner.training_launch_preflight_process is newer
    assert env.owner.training_launch_preflight_pending and env.launches == []


def test_preflight_thread_start_failure_stops_owned_child_only(tmp_path):
    env = preflight_harness(tmp_path, fail_thread=True)
    env.start(env.owner, env.argv, "start")
    assert env.killed == [env.child]
    assert env.launches == [] and len(env.dialogs) == 1
    assert env.owner.training_start_new_data_phase.get() is True


def test_controller_close_invalidates_preflight_and_joins_only_owned_thread():
    tree = ast.parse((ROOT / "guipilot/recorder/desktop_controller.py").read_text(encoding="utf-8"))
    close = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "on_close")
    attrs = [n.attr for n in ast.walk(close) if isinstance(n, ast.Attribute)]
    assert "_cancel_training_launch_preflight" in attrs
    assert "_close_training_launch_preflight" in attrs
    assert any(isinstance(n, ast.Constant) and n.value == "training_launch_preflight_thread"
               for n in ast.walk(close))


def launch_harness(tmp_path, monkeypatch, *, fail_popen=False, run_reader=False):
    callbacks, killed = [], []
    process = SimpleNamespace(stdout=None)

    def popen(*_args, **_kwargs):
        if fail_popen:
            raise OSError("prevent actual child")
        return process

    class Thread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            if run_reader:
                self.target()

    owner = form(tmp_path)
    owner.training_process = None
    owner.training_stop_thread = None
    owner.training_output_lock = threading.Lock()
    owner.training_start_button = Widget()
    owner.training_start_new_data_phase_button = Widget()
    owner.training_status_text = Value()
    owner.status = Value()
    owner._start_training_metrics_poll = lambda: None
    owner._post_ui_callback = callbacks.append
    owner.training_metrics_path.set(str(tmp_path / "new output/metrics.jsonl"))
    method = page_method(
        "_run_training_subprocess", os=os, deque=deque,
        subprocess=SimpleNamespace(Popen=popen, PIPE="PIPE", STDOUT="STDOUT"),
        threading=SimpleNamespace(Thread=Thread),
        training_runtime_environment=lambda environ: dict(environ),
        _training_source_rebind_snapshot=lambda *_args: None,
        terminate_process_tree=killed.append,
    )
    argv = ["python", "--model-path", owner.training_model_path.get(),
            "--training-operation", "start", "--inherit-optimizer"]
    return SimpleNamespace(owner=owner, method=method, argv=argv, process=process,
                           callbacks=callbacks, killed=killed)


def test_choice_consumed_after_popen_and_fresh_metrics_marked(tmp_path, monkeypatch):
    env = launch_harness(tmp_path, monkeypatch)
    env.method(env.owner, env.argv, "new phase")
    assert env.owner.training_process is env.process
    assert env.owner.training_start_new_data_phase.get() is False
    assert env.owner.training_inherit_optimizer.get() is True  # Not a one-shot option.
    assert env.owner.training_metrics_pending_fresh_run is True
    assert list((tmp_path / "new output").iterdir()) == []  # No log race inside fresh output.


def test_popen_failure_does_not_consume_choice(tmp_path, monkeypatch):
    env = launch_harness(tmp_path, monkeypatch, fail_popen=True)
    env.method(env.owner, env.argv, "new phase")
    assert env.owner.training_process is None
    assert env.owner.training_start_new_data_phase.get() is True
    assert "启动失败" in env.owner.training_status_text.get()


def test_successful_strict_resume_clears_pending_choice_without_fresh_metrics(tmp_path, monkeypatch):
    env = launch_harness(tmp_path, monkeypatch)
    source = tmp_path/'new output/step-123'
    source.mkdir(parents=True)
    (source / "guipilot_production_manifest.json").write_text("{}", encoding="utf-8")
    argv = list(env.argv)
    argv[argv.index('--model-path')+1]=str(source)
    argv[argv.index('--training-operation')+1]='continue'
    env.method(env.owner, argv, "continue")
    assert env.owner.training_start_new_data_phase.get() is False
    assert env.owner.training_metrics_pending_fresh_run is False
    assert env.owner.training_inherit_optimizer.get() is True


def test_unknown_sibling_log_never_appended_or_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(training_ui.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed"))
    target = tmp_path / "new output.training-subprocess-fixed.log"
    target.write_bytes(b"user-owned")
    env = launch_harness(tmp_path, monkeypatch, run_reader=True)
    env.method(env.owner, env.argv, "new phase")
    assert target.read_bytes() == b"user-owned"
    assert env.killed == [env.process]  # Fail closed on the exclusive-open collision.
    assert len(env.callbacks) == 1
    assert env.owner.training_start_new_data_phase.get() is False  # Child was issued once.


def test_parameter_reset_clears_only_one_shot_option(tmp_path):
    owner = form(tmp_path)
    owner.training_process = None
    page_method("reset_training_defaults")(owner)
    assert owner.training_start_new_data_phase.get() is False
    assert owner.training_model_path.get() == str(tmp_path / "old run/step-001")
    assert owner.training_output_dir.get() == str(tmp_path / "new output")
