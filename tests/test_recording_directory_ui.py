"""Directory-bound GUI settings and an end-to-end append without capturing the desktop."""
import tkinter as tk
from unittest.mock import patch

import pytest

from guipilot.capture import GuiInputSnapshot, iter_recording_steps, load_recording_session
from guipilot.recorder import execution_page, record_session, recording_page
from guipilot.recorder.app import build_arg_parser
from guipilot.recorder.desktop_controller import GuiRecorderDesktopApp
from guipilot.recorder.recording_config import (
    build_launch_config_from_values, build_record_session_argv,
)
from tests.test_record_session import (
    FakeFrameSource, SequenceInputPoller, _args, run_test_recording_session,
)


def record(args):
    return run_test_recording_session(
        args,
        frame_source=FakeFrameSource(width=args.capture_width, height=args.capture_height),
        input_poller=SequenceInputPoller([
            GuiInputSnapshot(0., 30, 40),
            GuiInputSnapshot(.120, 30, 40, keys_down=("KEY_A",), capture_reason="key_press"),
            GuiInputSnapshot(.235, 30, 40, capture_reason="key_release"),
        ]),
    )


def create(path, prompt, fps, mib, left=10):
    args = _args(path, system_prompt=prompt, capture_width=200, capture_height=130,
                 left=left, top=20, overwrite=True)
    args.continuous_capture_fps = fps
    args.capture_max_buffer_mib = mib
    record(args)


def test_cli_restores_only_omitted_capture_options(tmp_path):
    folder = tmp_path / "existing"
    create(folder, "已有", 60, 192, left=-225)

    def resolve(*options):
        args = record_session.build_arg_parser().parse_args(
            ["--output-dir", str(folder), "--system-prompt", "已有", *options])
        record_session._restore_cli_capture_options(args)
        return args

    original = resolve()
    assert original.continuous_capture_fps == 60 and original.capture_max_buffer_mib == 192
    assert record_session._region_from_args(original).bbox == (-225, 20, -25, 150)
    changed = resolve("--continuous-capture-fps", "120", "--capture-max-buffer-mib", "512",
                      "--viewport-left", "20", "--viewport-top", "30",
                      "--viewport-width", "300", "--viewport-height", "150")
    assert changed.continuous_capture_fps == 120 and changed.capture_max_buffer_mib == 512
    assert record_session._region_from_args(changed).bbox == (20, 30, 320, 180)
    with pytest.raises(ValueError):
        record_session._validate_args(resolve("--viewport-left", "5"))
    fresh = resolve("--overwrite")
    assert fresh.continuous_capture_fps == 120 and fresh.capture_max_buffer_mib == 512
    assert record_session._region_from_args(fresh) is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda typ, value, trace: errors.append(str(value))
    monkeypatch.setattr(execution_page, "visible_execution_windows", lambda **_: [])
    monkeypatch.setattr(recording_page, "virtual_screen_bounds", lambda _: (-800, 0, 1920, 1080))
    monkeypatch.setattr(recording_page.messagebox, "showerror", lambda title, msg: errors.append(msg))
    app = None

    def launch(directory, *options):
        nonlocal app
        args = build_arg_parser().parse_args(["--output-dir", str(directory), *options])
        app = GuiRecorderDesktopApp(root, args)
        root.update()
        return app

    try:
        yield launch
    finally:
        if app is None:
            root.destroy()
        else:
            app.on_close()
        assert not errors


def test_directory_switch_and_change_capture_settings(client, tmp_path):
    first, second, empty = tmp_path / "甲", tmp_path / "乙", tmp_path / "新"
    create(first, "甲的提示词", 60, 192, left=-235)
    create(second, "乙的提示词", 90, 256)
    original = {name: (first/name).read_bytes() for name in ("session.json", "steps.jsonl", "events.jsonl")}
    other_session = (second / "session.json").read_bytes()
    app = client(first)
    assert app.system_prompt.get() == "甲的提示词"
    assert app.desktop_viewport_rect == (-235, 20, -35, 150)
    assert float(app.recording_continuous_capture_fps.get()) == 60
    assert app.recording_capture_max_buffer_mib.get() == "192"
    app.system_prompt.set("未保存的甲文本")
    with patch.object(recording_page.filedialog, "askdirectory", return_value=str(second)):
        app.choose_output_dir()
    assert app.record_prompt_text.get("1.0", "end-1c") == "乙的提示词"
    assert app.desktop_viewport_rect == (10, 20, 210, 150)
    assert float(app.recording_continuous_capture_fps.get()) == 90
    assert app.recording_capture_max_buffer_mib.get() == "256"
    app.system_prompt.set("未保存的乙文本")
    app.output_dir.set(str(empty))
    assert app.system_prompt.get() == ""
    assert app.record_prompt_text.get("1.0", "end-1c") == ""
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert not empty.exists()
    app.output_dir.set(str(first))
    app.root.update()
    assert app.system_prompt.get() == "甲的提示词"
    assert (second / "session.json").read_bytes() == other_session
    assert (first / "session.json").read_bytes() == original["session.json"]

    assert app.recording_prediction_window_ms.get() == "500"
    app.recording_prediction_window_ms.set("750")
    app.recording_continuous_capture_fps.set("120")
    app.recording_capture_max_buffer_mib.set("384")
    app.desktop_viewport_rect = (15, 30, 275, 210)
    assert not app._restore_recording_directory()
    config = build_launch_config_from_values(app._record_values())
    with patch.object(recording_page.messagebox, "askyesno") as confirm:
        assert app._confirm_recording_prompt(config)
        confirm.assert_not_called()
    argv = build_record_session_argv(config, app._selected_viewport_geometry())
    assert "--event-main-frame-window-ms" not in argv
    assert argv[argv.index("--prediction-window-ms") + 1] == "750"
    assert not any("lead" in value for value in argv)
    payload = record(record_session.build_arg_parser().parse_args(argv[3:]))
    assert payload["step_count"] == 8 and payload["event_count"] == 4
    data = load_recording_session(first)["session"]
    settings = data["recorder"]["continuous_capture"]
    assert settings["frames_per_second"] == 120
    assert settings["prediction_window_ms"] == 750
    assert settings["max_buffer_bytes"] == 384 * 1024**2
    assert "main_frame_window_ms" not in settings
    assert data["capture"]["region"] == dict(left=15, top=30, width=260, height=180)
    assert data["system_prompt"] == "甲的提示词"
    for name in ("steps.jsonl", "events.jsonl"):
        assert (first/name).read_bytes().startswith(original[name])
    for step in iter_recording_steps(first):
        obs = step["input_observation"]
        assert not {"pre_event_window_met", "pre_event_target_window_us"}.intersection(obs)
        if obs["frame_role"] == "event_primary":
            assert obs["pre_event_frame_age_us"] == 5000
    app.output_dir.set(str(second))
    app.output_dir.set(str(first))
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert app.recording_capture_max_buffer_mib.get() == "384"
    assert app.recording_prediction_window_ms.get() == "750"
    assert app.desktop_viewport_rect == (15, 30, 275, 210)


def test_prompt_override_requires_confirmation_and_stays_with_initial_path(client, tmp_path):
    folder = tmp_path / "existing"
    create(folder, "旧提示", 60, 256)
    orig = (folder / "session.json").read_bytes()
    app = client(folder, "--recording-continuous-capture-fps", "120",
                 "--recording-capture-max-buffer-mib", "512", "--system-prompt", "新提示")
    assert app.system_prompt.get() == "新提示"
    assert float(app.recording_continuous_capture_fps.get()) == 120
    assert app.recording_capture_max_buffer_mib.get() == "512"
    with patch.object(recording_page.messagebox, "askyesno", return_value=False) as confirm, \
            patch.object(app, "show_control_window") as show:
        app.start_recording()
        confirm.assert_called_once()
        assert "已有样本" in confirm.call_args.args[1]
        show.assert_not_called()
    assert app.recording_process is None and (folder / "session.json").read_bytes() == orig
    assert app.system_prompt.get() == "新提示"
    with patch.object(recording_page.messagebox, "askyesno", return_value=True):
        assert app._confirm_recording_prompt(build_launch_config_from_values(app._record_values()))
    app.output_dir.set(str(tmp_path / "new"))
    assert app.system_prompt.get() == ""
    app.output_dir.set(str(folder))
    assert app.system_prompt.get() == "旧提示"
    assert float(app.recording_continuous_capture_fps.get()) == 60
    assert app.recording_capture_max_buffer_mib.get() == "256"
