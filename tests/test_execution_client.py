import json
from pathlib import Path
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import pytest

from guipilot.sample_contract import current_sample_contract
from guipilot.inference import cli
from guipilot.inference import runtime_models
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionConfig
from guipilot.recorder.execution_page import ExecutionPageMixin
from guipilot.recorder.execution_ui import (
    ARMING_PHRASE, ExecutionLaunchConfig, execution_command, path_value,
    write_execution_stop,
)


def config(tmp_path, **kwargs):
    return ExecutionLaunchConfig(model_path=tmp_path, task="test", system_prompt="system", **kwargs)


def armed_config(tmp_path, *, training_state=None, metadata=None, **kwargs):
    """Self-consistent files for command validation. No real input backend is created."""
    training = metadata if metadata is not None else {"token_schema": GuiTokenSchema().to_dict()}
    state = {"sample_contract": current_sample_contract(), **(training_state or {})}
    (tmp_path / "config.json").write_text(json.dumps({"guipilot_training": training}), encoding="utf-8")
    (tmp_path / "guipilot_production_manifest.json").write_text(
        json.dumps({"training_state": state, "full_weight_coverage": True}), encoding="utf-8")
    return config(tmp_path, executor="native", target_hwnd=123,
                  allow_real_input=True, arming_phrase=ARMING_PHRASE, **kwargs)


def test_execution_defaults_cannot_launch(tmp_path):
    value = config(tmp_path)
    assert not value.allow_real_input and value.executor is None
    with pytest.raises(ValueError, match="真实执行"):
        execution_command(value, control_file=tmp_path/"stop.json", generation="abc")


def test_worker_warmup_and_execution_timing_share_the_existing_status_line():
    context = []
    ui = SimpleNamespace(execution_generation="current", execution_process=object(), execution_stop_requested=False,
                         execution_engine=Mock(), execution_status=Mock(), _loading_path=Path("step1"),
                         _sync_execution_controls=Mock(), worker_ready=False,
                         execution_context=SimpleNamespace(set=context.append, get=lambda: context[-1]))
    ExecutionPageMixin._worker_event(ui, "current", dict(event="warming"))
    assert not ui.worker_ready and "预热" in ui.execution_engine.set.call_args.args[0]
    ExecutionPageMixin._worker_event(ui, "current", dict(event="loaded", prefill_graph=True))
    assert ui.worker_ready and "图加速" in ui.execution_engine.set.call_args.args[0]
    ExecutionPageMixin._worker_event(ui, "current", dict(event="context", history_tokens=2048, pending_ms=320))
    ExecutionPageMixin._worker_event(ui, "current", dict(event="metrics", first_ms=123.1, ready_ms=172.8))
    assert "首词 123 ms" in context[-1] and "首组入队 173 ms" in context[-1]
    ExecutionPageMixin._worker_event(ui, "current", dict(event="metrics", first_ms=110.4, ready_ms=None))
    assert context[-1].count("首词") == 1 and "首组" not in context[-1]
    assert "2,048" in context[-1] and "320" in context[-1]


def test_standalone_cli_still_requires_full_explicit_arming(tmp_path):
    from dataclasses import replace
    with pytest.raises(ValueError, match="命令行真实执行"):
        replace(armed_config(tmp_path), allow_real_input=False, arming_phrase="").validate()


@pytest.mark.parametrize("obsolete", [{"model": "scripted"}, {"source": "synthetic"}, {"executor": "dry-run"}])
def test_old_modes_cannot_send_input_even_with_phrase(tmp_path, obsolete):
    from dataclasses import replace
    with pytest.raises(ValueError, match="真实执行"):
        replace(armed_config(tmp_path), **obsolete).validate()


def test_command_restores_artifact_visual_dimensions_and_safety_flags(tmp_path):
    (tmp_path/"config.json").write_text(json.dumps({"guipilot_training": {"gui_config": {
        "vision": {"image_width": 448, "image_height": 256}}}}), encoding="utf-8")
    (tmp_path / "guipilot_production_manifest.json").write_text(json.dumps({
        "training_state": {"sample_contract": current_sample_contract()}}), encoding="utf-8")
    value = config(tmp_path, model="gui-vla", source="screen", executor="native",
                   target_hwnd=123, allow_real_input=True, arming_phrase=ARMING_PHRASE)
    command = execution_command(value, control_file=tmp_path/"stop.json", generation="abc")
    assert command[command.index("--width")+1] == "896"
    assert command[command.index("--height")+1] == "512"
    assert all("eval" not in arg and "accuracy" not in arg for arg in command if arg.startswith("--"))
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


@pytest.mark.parametrize("flags", [
    [], ["--executor", "dry-run"], ["--executor", "native", "--model", "scripted"],
    ["--executor", "native", "--source", "synthetic"],
    ["--executor", "native", "--preview-image", "test.png"],
    ["--executor", "native", "--w4a8-preview"],
    ["--executor", "native", "--eval-report", "old.json"],
    ["--executor", "native", "--min-control-exact-accuracy", "1"],
    ["--executor", "native", "--min-token-exact-accuracy", "1"],
    ["--executor", "native", "--min-eval-samples", "8"],
    ["--executor", "native", "--require-production-eval-protocol"],
])
def test_retired_options_or_missing_executor_never_fall_back_to_input(monkeypatch, flags):
    blocked = Mock(side_effect=AssertionError("must reject before checking the desktop or loading weights"))
    for name in ("configure_windows_dpi_awareness", "build_runtime_model",
                 "build_frame_source", "build_keyboard_mouse_executor"):
        monkeypatch.setattr(cli, name, blocked)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--mission", "--task", "test", "--target-hwnd", "1", "--allow-real-input",
                  "--real-input-arming-phrase", ARMING_PHRASE, *flags])
    assert stopped.value.code == 2
    blocked.assert_not_called()


def test_invalid_native_arming_never_attempts_model_loading(monkeypatch):
    loader = Mock(side_effect=AssertionError("must not load model"))
    monkeypatch.setattr(cli, "build_runtime_model", loader)
    with pytest.raises(RuntimeError, match="arming"):
        cli.main(["--executor", "native", "--task", "test", "--target-hwnd", "1",
                  "--left", "0", "--top", "0", "--capture-width", "10", "--capture-height", "10"])
    loader.assert_not_called()


def test_failed_dpi_preflight_never_reads_window_or_loads_model(tmp_path, monkeypatch):
    armed_config(tmp_path)
    loader, binder = Mock(), Mock()
    monkeypatch.setattr(cli, "configure_windows_dpi_awareness", lambda: False)
    monkeypatch.setattr(cli, "build_runtime_model", loader)
    monkeypatch.setattr(cli.WindowGuard, "bind", binder)
    with pytest.raises(RuntimeError, match="DPI"):
        cli.main(["--executor", "native", "--model-path", str(tmp_path), "--task", "test", "--target-hwnd", "1",
                  "--allow-real-input", "--real-input-arming-phrase", ARMING_PHRASE,
                  "--left", "0", "--top", "0", "--capture-width", "10", "--capture-height", "10"])
    loader.assert_not_called()
    binder.assert_not_called()


def test_runtime_handle_dimensions_come_from_restored_model(monkeypatch):
    def fake(**_kwargs):
        return SimpleNamespace(device="cpu", model=SimpleNamespace(config=SimpleNamespace(
            vision=OpenpilotLikeVisionConfig(image_width=448, image_height=256))))
    monkeypatch.setattr(runtime_models, "GuiVLARuntimeModel", fake)
    handle = runtime_models.build_runtime_model("gui-vla", device="cpu")
    assert (handle.expected_rgb_width, handle.expected_rgb_height) == (896, 512)


def test_native_client_pause_is_cooperative_and_keeps_worker():
    process = Mock()
    process.poll.return_value = None
    status = Mock()
    value = SimpleNamespace(execution_process=process, execution_stop_requested=False, turn_active=True,
                            _command=Mock(), _pausing=False, execution_status=status, _sync_execution_controls=Mock())
    ExecutionPageMixin.stop_execution(value)
    assert value._pausing and not value.execution_stop_requested
    value._command.assert_called_once_with({"command": "pause"})
    value._sync_execution_controls.assert_called_once_with()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_client_close_waits_for_execution_shutdown():
    value = SimpleNamespace(execution_process=SimpleNamespace(poll=lambda: None),
                            _shutdown_worker=Mock(), status=Mock())
    assert not ExecutionPageMixin._execution_close_gate(value)
    assert value.execution_close_after_exit
    value._shutdown_worker.assert_called_once()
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
    value = SimpleNamespace(_event_lock=threading.Lock(), _events=deque(), _flush_posted=False,
                            _post_ui_callback=callbacks.append, _drain_worker_events=lambda: None)
    ExecutionPageMixin._queue_worker_event(value, "one", dict(event="message", text="question"))
    for i in range(3000):
        ExecutionPageMixin._queue_worker_event(value, "one", dict(event="keys", keys=[str(i)]))
    assert len(value._events) == 256
    assert value._events[0][1]["event"] == "message" and value._events[-1][1]["keys"] == ["2999"]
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


def test_all_execution_buttons_bind_to_the_real_keyword_only_signature():
    import ast
    import inspect
    import textwrap
    from guipilot.recorder.desktop_widgets import DesktopUiMixin
    signature = inspect.signature(DesktopUiMixin.record_button)
    from guipilot.recorder.execution_chat import ChatPane
    tree = ast.parse(textwrap.dedent(inspect.getsource(ExecutionPageMixin._build_execution_tab))
                     + "\n" + textwrap.dedent(inspect.getsource(ChatPane.__init__)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "record_button"]
    commands = {call.args[2].attr for call in calls if isinstance(call.args[2], ast.Attribute)}
    assert {"toggle_model", "refresh_execution_windows", "select_execution_region"} <= commands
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
        # Tk only lays out canvas-embedded children on a mapped toplevel.
        root.attributes("-alpha", 0.0)
        root.overrideredirect(True)
        root.geometry("1180x760+0+0")
        root.deiconify()
        root.update()
        application.content_root.pack_forget()
        application.content_root.place(x=0, y=0, width=1180, height=680)
        root.update_idletasks()
        assert "execution" in application.page_frames
        assert application.execution_process is None
        assert application.execution_action_button._text == "发送"
        assert not hasattr(application, "execution_stop_button")
        assert application.execution_action_button.cget("state") == "disabled"
        assert not hasattr(application,"execution_arm_entry")
        assert not hasattr(application,"execution_arm_check")
        assert not application.execution_task.get() and not application.execution_target_hwnd.get()
        assert not application.execution_composer.bind("<Control-Return>")
        assert not hasattr(application, "execution_image")
        assert application.execution_status_shell.winfo_height() > 100
        application.content_root.place_configure(width=1420, height=800)
        root.update_idletasks()
        assert application.execution_status_shell.winfo_height() > 100
    finally:
        if application is not None:
            application.on_close()
        else:
            root.destroy()
