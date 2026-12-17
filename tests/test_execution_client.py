import json
from pathlib import Path
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import pytest

from guipilot.deployment import EVAL_REPORT_SCHEMA
from guipilot.sample_contract import current_sample_contract
from guipilot.inference import cli
from guipilot.inference import runtime_models
from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionConfig
from guipilot.recorder.execution_page import ExecutionPageMixin
from guipilot.recorder.execution_ui import (
    ARMING_PHRASE, ExecutionLaunchConfig, execution_command, path_value,
    validate_production_eval_report, write_execution_stop,
)


def config(tmp_path, **kwargs):
    return ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="system", **kwargs)


def evaluation(path, model_path, protocol="qwen_session"):
    payload = {"schema": EVAL_REPORT_SCHEMA, "version": 1, "ok": True,
               "intention_mode": "optional", "max_history_prefix_tokens": 32768,
               "sample_contract": current_sample_contract(),
               "decode_config": {"max_steps": 64, "stop_at_message_end": True},
               "input_protocol": protocol, "model": "gui-vla", "checkpoint": str(model_path),
               "sample_count": 8, "token_exact_accuracy": 1.0, "control_exact_accuracy": 1.0}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_execution_defaults_are_entirely_safe_synthetic_preview(tmp_path):
    value = config(tmp_path)
    command = execution_command(value, control_file=tmp_path/"stop.json", generation="abc", python_executable="exact-python.exe")
    assert value.model == "scripted" and value.source == "synthetic" and value.executor == "dry-run"
    assert command[0] == "exact-python.exe"
    assert command[command.index("--device")+1] == "cpu"
    assert "--allow-real-input" not in command


def test_native_configuration_requires_full_explicit_arming(tmp_path):
    with pytest.raises(ValueError, match="逐字填写"):
        config(tmp_path, executor="native").validate()


def test_scripted_model_cannot_be_armed_even_with_phrase(tmp_path):
    with pytest.raises(ValueError, match="演示脚本不能武装"):
        config(tmp_path, executor="native", allow_real_input=True, arming_phrase=ARMING_PHRASE).validate()


def test_native_report_must_use_same_model_and_production_input_protocol(tmp_path):
    report = evaluation(tmp_path/"report.json", tmp_path, protocol="legacy")
    with pytest.raises(ValueError, match="旧简化"):
        validate_production_eval_report(report, tmp_path)
    evaluation(report, tmp_path/"other")
    with pytest.raises(ValueError, match="门禁未通过"):
        validate_production_eval_report(report, tmp_path)
    evaluation(report, tmp_path)
    validate_production_eval_report(report, tmp_path)


def test_command_restores_artifact_visual_dimensions_and_safety_flags(tmp_path):
    (tmp_path/"config.json").write_text(json.dumps({"guipilot_training": {"gui_config": {
        "vision": {"image_width": 448, "image_height": 256}}}}), encoding="utf-8")
    (tmp_path / "guipilot_production_manifest.json").write_text(json.dumps({
        "training_state": {"sample_contract": current_sample_contract()}}), encoding="utf-8")
    report = evaluation(tmp_path/"report.json", tmp_path)
    value = config(tmp_path, model="gui-vla", source="screen", executor="native", eval_report=report,
                   target_hwnd=123, allow_real_input=True, arming_phrase=ARMING_PHRASE)
    command = execution_command(value, control_file=tmp_path/"stop.json", generation="abc")
    assert command[command.index("--width")+1] == "896"
    assert command[command.index("--height")+1] == "512"
    assert "--require-production-eval-protocol" in command
    assert "--allow-real-input" in command
    assert command[command.index("--startup-delay-seconds")+1] == "5"


def test_relative_paths_are_independent_of_launcher_cwd():
    assert path_value("relative/model") == (Path.home()/"GuiPilot/relative/model").resolve()


def test_stop_command_is_atomic_and_generation_scoped(tmp_path):
    target = tmp_path/"stop.json"
    write_execution_stop(target, "one")
    assert json.loads(target.read_text()) == {"command": "stop", "generation": "one"}
    assert not target.with_suffix(".tmp").exists()


def test_stop_monitor_ignores_old_generation_and_honors_current(tmp_path):
    path = tmp_path/"stop.json"
    write_execution_stop(path, "old")
    monitor = cli.RuntimeStopMonitor(path, "current", 5)
    monitor.start()
    try:
        assert not monitor.cancel_event.wait(0.1)
        write_execution_stop(path, "current")
        assert monitor.cancel_event.wait(1)
        assert monitor.reason == "user_stop"
    finally:
        monitor.close()


def test_stop_monitor_has_bounded_wall_deadline():
    monitor = cli.RuntimeStopMonitor(None, "", 0.02)
    monitor.start()
    try:
        assert monitor.cancel_event.wait(1)
        assert monitor.reason == "wall_time_limit"
    finally:
        monitor.close()


def test_cli_cooperative_stop_finishes_synthetic_job_without_input(tmp_path, capsys):
    path = tmp_path/"stop.json"
    write_execution_stop(path, "stop-now")
    result = cli.main(["--source", "synthetic", "--model", "scripted", "--task", "test", "--json",
                       "--steps", "100", "--width", "16", "--height", "8", "--interval-ms", "100",
                       "--control-file", str(path), "--control-generation", "stop-now"])
    payload = json.loads(capsys.readouterr().out)
    assert result == 0 and payload["cancelled"]
    assert len(payload["steps"]) < 100
    assert payload["stop_reason"] == "user_stop"
    assert not payload["shutdown_events"]


def test_invalid_native_arming_never_attempts_model_loading(monkeypatch):
    loader = Mock(side_effect=AssertionError("must not load model"))
    monkeypatch.setattr(cli, "build_runtime_model", loader)
    with pytest.raises(RuntimeError, match="arming"):
        cli.main(["--executor", "native", "--task", "test", "--target-hwnd", "1",
                  "--left", "0", "--top", "0", "--capture-width", "10", "--capture-height", "10"])
    loader.assert_not_called()


def test_failed_dpi_preflight_never_reads_window_or_loads_model(monkeypatch):
    loader, binder = Mock(), Mock()
    monkeypatch.setattr(cli, "_validate_eval_gate", lambda _args: None)
    monkeypatch.setattr(cli, "configure_windows_dpi_awareness", lambda: False)
    monkeypatch.setattr(cli, "build_runtime_model", loader)
    monkeypatch.setattr(cli.WindowGuard, "bind", binder)
    with pytest.raises(RuntimeError, match="DPI"):
        cli.main(["--executor", "native", "--task", "test", "--target-hwnd", "1",
                  "--allow-real-input", "--real-input-arming-phrase", ARMING_PHRASE,
                  "--left", "0", "--top", "0", "--capture-width", "10", "--capture-height", "10"])
    loader.assert_not_called()
    binder.assert_not_called()


def test_runtime_handle_dimensions_come_from_restored_model(monkeypatch):
    def fake(**_kwargs):
        return SimpleNamespace(device="cpu", model=SimpleNamespace(config=SimpleNamespace(
            vision=OpenpilotLikeVisionConfig(image_width=448, image_height=256))))
    monkeypatch.setattr(runtime_models, "GuiVLARuntimeModel", fake)
    handle = runtime_models.build_runtime_model("gui-vla", steps=1, device="cpu")
    assert (handle.expected_rgb_width, handle.expected_rgb_height) == (896, 512)


def test_native_client_stop_is_cooperative_not_process_kill(tmp_path, monkeypatch):
    process = SimpleNamespace(poll=lambda: None)
    status = Mock()
    value = SimpleNamespace(execution_process=process, execution_stop_requested=False,
        execution_control_file=tmp_path/"stop.json", execution_generation="one", execution_mode="native",
        execution_stop_button=Mock(), execution_status=status)
    kill = Mock(side_effect=AssertionError("native must not be hard-killed"))
    monkeypatch.setattr("guipilot.recorder.execution_page.terminate_process_tree", kill)
    ExecutionPageMixin.stop_execution(value)
    assert value.execution_stop_requested
    assert json.loads((tmp_path/"stop.json").read_text())["generation"] == "one"
    kill.assert_not_called()


def test_client_close_waits_for_execution_shutdown():
    value = SimpleNamespace(execution_process=SimpleNamespace(poll=lambda: None),
                            stop_execution=Mock(), status=Mock())
    assert not ExecutionPageMixin._execution_close_gate(value)
    assert value.execution_close_after_exit
    value.stop_execution.assert_called_once()
    value.execution_process = SimpleNamespace(poll=lambda: 0)
    assert ExecutionPageMixin._execution_close_gate(value)


def test_stale_execution_completion_cannot_clear_new_process():
    current = object()
    value = SimpleNamespace(execution_process=current, execution_generation="new")
    ExecutionPageMixin._finish_execution_job(value, object(), "old", 0, None)
    assert value.execution_process is current


def test_execution_output_is_bounded_and_callbacks_coalesced():
    from collections import deque
    callbacks = []
    value = SimpleNamespace(execution_output_lock=threading.Lock(), execution_pending_lines=deque(maxlen=1000),
                            execution_output_callback_pending=False, _post_ui_callback=callbacks.append,
                            _flush_execution_output=lambda: None)
    for i in range(3000):
        ExecutionPageMixin._queue_execution_output(value, "one", str(i))
    assert len(value.execution_pending_lines) == 1000
    assert len(callbacks) == 1


def test_execution_exit_poll_is_generation_scoped_and_recovers_missing_reader():
    process = SimpleNamespace(poll=lambda: 0)
    finish = Mock()
    value = SimpleNamespace(execution_process=process, execution_generation="one", execution_worker_thread=None,
                            _finish_execution_job=finish, root=Mock())
    ExecutionPageMixin._poll_execution_exit(value, process, "one")
    finish.assert_called_once_with(process, "one", 0, None)
    finish.reset_mock()
    ExecutionPageMixin._poll_execution_exit(value, process, "old")
    finish.assert_not_called()


def test_native_cli_cannot_bypass_production_protocol_gate(tmp_path, monkeypatch):
    report = evaluation(tmp_path/"report.json", tmp_path, protocol="legacy")
    loader = Mock(side_effect=AssertionError("must not load model"))
    monkeypatch.setattr(cli, "build_runtime_model", loader)
    with pytest.raises(RuntimeError, match="qwen_session"):
        cli.main(["--executor", "native", "--task", "test", "--target-hwnd", "1",
                  "--allow-real-input", "--real-input-arming-phrase", ARMING_PHRASE,
                  "--left", "0", "--top", "0", "--capture-width", "10", "--capture-height", "10",
                  "--eval-report", str(report), "--model-path", str(tmp_path)])
    loader.assert_not_called()


def test_evaluation_and_execution_action_lengths_must_match(tmp_path):
    report = evaluation(tmp_path/"report.json", tmp_path)
    with pytest.raises(ValueError, match="最大动作段数不一致"):
        validate_production_eval_report(report, tmp_path, action_steps=2)


def test_all_execution_buttons_bind_to_the_real_keyword_only_signature():
    import ast
    import inspect
    import textwrap
    from guipilot.recorder.desktop_widgets import DesktopUiMixin
    signature = inspect.signature(DesktopUiMixin.record_button)
    tree = ast.parse(textwrap.dedent(inspect.getsource(ExecutionPageMixin._build_execution_tab)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "record_button"]
    assert len(calls) >= 9
    for call in calls:
        keyword_names = {keyword.arg for keyword in call.keywords}
        assert "primary" in keyword_names
        signature.bind(object(), *[object() for _argument in call.args],
                       **{keyword: object() for keyword in keyword_names})


def test_execution_page_real_widget_constructor_is_safe_and_complete():
    import tkinter as tk
    from guipilot.recorder.app import build_arg_parser
    from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable for real-widget smoke: {exc}")
    root.withdraw()
    application = None
    try:
        args = build_arg_parser().parse_args(["--start-tab", "execution"])
        application = GuiRecorderDesktopApp(root, args)
        application.switch_page("execution")
        # A withdrawn toplevel has no mapped WM size. Give the real page an
        # explicit viewport without mapping or focusing a desktop window.
        application.content_root.pack_forget()
        application.content_root.place(x=0, y=0, width=1180, height=680)
        root.update_idletasks()
        assert "execution" in application.page_frames
        assert application.execution_process is None
        assert application.execution_start_button._text == "开始预演"
        assert str(application.execution_arm_entry.entry.cget("state")) == "disabled"
        assert not application.execution_allow_real.get()
        assert application.execution_model_label.get().startswith("演示脚本")
        assert application.execution_source_label.get().startswith("合成测试画面")
        assert application.execution_status_shell.winfo_height() > 100
        application.content_root.place_configure(width=1420, height=800)
        root.update_idletasks()
        assert application.execution_status_shell.winfo_height() > 100
    finally:
        if application is not None:
            application.on_close()
        else:
            root.destroy()


def test_scripted_preview_action_steps_is_a_cap_and_each_response_can_stop_after_one_action(capsys):
    from guipilot.actions.parser import parse_gui_action_tokens
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, QWEN_IM_END_TOKEN_ID

    assert cli.main(["--model", "scripted", "--source", "synthetic", "--task", "test", "--json",
                     "--width", "16", "--height", "8", "--steps", "2", "--action-steps", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["steps"]) == 2
    assert payload["model_call_count"] == 8
    assert payload["model"] == "scripted" and payload["source"] == "synthetic"
    assert payload["executor"] == "dry-run" and not payload["shutdown_events"]
    eos_offset = QWEN_IM_END_TOKEN_ID - GUI_BASE_TOKEN_ID
    for step in payload["steps"]:
        assert step["token_offsets"] == [4, 4373, 5, eos_offset]
        plan = parse_gui_action_tokens(tuple(GUI_BASE_TOKEN_ID + offset
                                            for offset in step["token_offsets"][:-1]), strict=True)
        assert len(plan.steps) == 1
        assert not step["events"]  # This scripted wait sends no keyboard/mouse operation.
