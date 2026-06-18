from pathlib import Path

import pytest

import scripts.recording_viewport_client as viewport_client


def test_build_record_session_argv_uses_viewport_and_normalized_coordinate_space(tmp_path):
  config = viewport_client.RecorderLaunchConfig(
    output_dir=tmp_path / "session",
    max_steps=7,
    interval_ms=130,
    input_poll_ms=5,
    control_file=tmp_path / "session" / "recorder_control.json",
    task="进图刷怪",
    overwrite=True,
  )

  argv = viewport_client.build_record_session_argv(
    config,
    {"left": 11, "top": 22, "width": 333, "height": 222},
    python_executable="python",
  )

  assert argv[:2] == ["python", str(viewport_client.RECORD_SESSION)]
  assert _arg_value(argv, "--max-steps") == "7"
  assert "--samples" not in argv
  assert _arg_value(argv, "--viewport-left") == "11"
  assert _arg_value(argv, "--viewport-top") == "22"
  assert _arg_value(argv, "--viewport-width") == "333"
  assert _arg_value(argv, "--viewport-height") == "222"
  assert _arg_value(argv, "--coordinate-reference-width") == "1500"
  assert _arg_value(argv, "--coordinate-reference-height") == "1500"
  assert _arg_value(argv, "--control-file") == str(tmp_path / "session" / "recorder_control.json")
  assert _arg_value(argv, "--interval-ms") == "130"
  assert _arg_value(argv, "--input-poll-ms") == "5"
  assert _arg_value(argv, "--png-compression-level") == "0"
  assert _arg_value(argv, "--task") == "进图刷怪"
  assert "--overwrite" in argv
  assert "--source" not in argv
  assert "--input" not in argv
  assert "--action-window-ms" not in argv
  assert "--thumbnail" not in argv
  assert "--stop-key" not in argv
  assert "--pause-key" not in argv
  assert "--resume-key" not in argv


def test_build_record_session_argv_rejects_invalid_viewport(tmp_path):
  config = viewport_client.RecorderLaunchConfig(output_dir=tmp_path / "session")

  with pytest.raises(ValueError, match="width/height"):
    viewport_client.build_record_session_argv(
      config,
      {"left": 0, "top": 0, "width": 0, "height": 100},
      python_executable="python",
    )


def test_build_record_session_argv_omits_step_limit_by_default(tmp_path):
  config = viewport_client.RecorderLaunchConfig(output_dir=tmp_path / "session")

  argv = viewport_client.build_record_session_argv(
    config,
    {"left": 1, "top": 2, "width": 300, "height": 200},
    python_executable="python",
  )

  assert "--max-steps" not in argv
  assert "--samples" not in argv


def test_build_review_argv_points_to_session_dir(tmp_path):
  config = viewport_client.RecorderLaunchConfig(output_dir=tmp_path / "session", review_port=9012)

  argv = viewport_client.build_review_argv(config, python_executable="python")

  assert argv == [
    "python",
    str(viewport_client.RECORDING_CLIENT),
    "--session-dir",
    str(tmp_path / "session"),
    "--port",
    "9012",
  ]


def test_config_from_args_keeps_production_surface(tmp_path):
  parser = viewport_client.build_arg_parser()
  args = parser.parse_args(["--output-dir", str(tmp_path / "session"), "--max-steps", "5", "--overwrite"])
  config = viewport_client.config_from_args(args)

  assert config.output_dir == tmp_path / "session"
  assert config.max_steps == 5
  assert config.overwrite is True


def _arg_value(argv: list[str], name: str) -> str:
  index = argv.index(name)
  return argv[index + 1]
