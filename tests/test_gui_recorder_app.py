import json
import os
from pathlib import Path

import numpy as np

import scripts.gui_recorder_app as app
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter, load_recording_session


def test_desktop_review_state_loads_session_stats(tmp_path):
  session_dir = _write_session(tmp_path)

  state = app.load_desktop_review_state(session_dir)

  assert state.session_dir == session_dir
  assert state.stats["step_count"] == 3
  assert state.stats["dt_max_ms"] == 130
  assert state.steps[0]["frame"]["path"] == "frames/frame_000000.png"


def test_derived_events_for_step_uses_state_differences(tmp_path):
  state = app.load_desktop_review_state(_write_session(tmp_path))

  events = app.derived_events_for_step(state.steps, 0)

  assert "键盘 A 按下" in events
  assert "鼠标左键按下" in events
  assert "鼠标移动 x=750 y=750" in events


def test_action_preview_switches_between_absolute_and_relative(tmp_path):
  state = app.load_desktop_review_state(_write_session(tmp_path))

  absolute = app.action_preview_for_step(state.steps, 0, action_space="absolute_pointer")
  relative = app.action_preview_for_step(state.steps, 0, action_space="relative_mouse")

  assert "鼠标移动 x=750 y=750" in absolute
  assert "鼠标移动 x=750 y=750" in relative


def test_action_preview_absolute_uses_raw_cursor_values():
  steps = [
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 10, "y": 20, "reference_width": 1500, "reference_height": 1500},
      }
    },
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": -720, "y": -634, "reference_width": 1500, "reference_height": 1500},
      }
    },
  ]

  absolute = app.action_preview_for_step(steps, 0, action_space="absolute_pointer")

  assert absolute == ("鼠标移动 x=-720 y=-634",)


def test_gallery_cache_is_stale_uses_source_mtime(tmp_path):
  source = tmp_path / "frame.png"
  cache = tmp_path / "cache.png"
  source.write_bytes(b"source")

  assert app.gallery_cache_is_stale(source, cache) is True

  cache.write_bytes(b"cache")
  os.utime(cache, (1, 1))
  os.utime(source, (2, 2))
  assert app.gallery_cache_is_stale(source, cache) is True

  os.utime(cache, (3, 3))
  assert app.gallery_cache_is_stale(source, cache) is False


def test_gallery_keyframe_index_for_step_uses_nearest_keyframe():
  keyframes = [0, 10, 20, 40]

  assert app.gallery_keyframe_index_for_step([], 10) is None
  assert app.gallery_keyframe_index_for_step(keyframes, -5) == 0
  assert app.gallery_keyframe_index_for_step(keyframes, 0) == 0
  assert app.gallery_keyframe_index_for_step(keyframes, 14) == 1
  assert app.gallery_keyframe_index_for_step(keyframes, 16) == 2
  assert app.gallery_keyframe_index_for_step(keyframes, 99) == 3


def test_target_input_state_for_step_uses_next_state_for_inspector_visuals():
  steps = [
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 0, "y": 0},
      }
    },
    {
      "input_state": {
        "keys_down": ["KEY_A"],
        "mouse_buttons_down": ["MOUSE_LEFT"],
        "cursor": {"x": 1, "y": 1},
      }
    },
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 2, "y": 2},
      }
    },
  ]

  assert app.target_input_state_for_step(steps, 0)["keys_down"] == ["KEY_A"]
  assert app.target_input_state_for_step(steps, 0)["mouse_buttons_down"] == ["MOUSE_LEFT"]
  assert app.target_input_state_for_step(steps, 1)["keys_down"] == []
  assert app.target_input_state_for_step(steps, 2)["cursor"] == {"x": 2, "y": 2}


def test_set_target_cursor_for_step_updates_next_input_state():
  steps = [
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 10, "y": 20, "reference_width": 1500, "reference_height": 1500},
      }
    },
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 30, "y": 40, "reference_width": 1500, "reference_height": 1500},
      }
    },
  ]

  target_index = app.set_target_cursor_for_step(steps, 0, cursor_x=1700, cursor_y=-20)

  assert target_index == 1
  assert steps[0]["input_state"]["cursor"]["x"] == 10
  assert steps[1]["input_state"]["cursor"]["x"] == 1500
  assert steps[1]["input_state"]["cursor"]["y"] == 0


def test_write_recording_steps_persists_cursor_edit(tmp_path):
  session_dir = _write_session(tmp_path)
  state = app.load_desktop_review_state(session_dir)
  mutable_steps = [dict(step) for step in state.steps]

  target_index = app.set_target_cursor_for_step(mutable_steps, 0, cursor_x=333, cursor_y=444)
  app.write_recording_steps(session_dir, mutable_steps)

  reloaded = app.load_desktop_review_state(session_dir)
  assert target_index == 1
  assert reloaded.steps[1]["input_state"]["cursor"]["x"] == 333
  assert reloaded.steps[1]["input_state"]["cursor"]["y"] == 444


def test_toggle_target_input_down_updates_next_state_only():
  steps = [
    {
      "input_state": {
        "keys_down": [],
        "mouse_buttons_down": [],
        "cursor": {"x": 0, "y": 0},
      }
    },
    {
      "input_state": {
        "keys_down": ["KEY_A"],
        "mouse_buttons_down": ["MOUSE_RIGHT"],
        "cursor": {"x": 1, "y": 1},
      }
    },
  ]

  target_index, enabled = app.toggle_target_input_down(steps, 0, field="keys_down", value="KEY_A")
  assert target_index == 1
  assert enabled is False
  assert steps[0]["input_state"]["keys_down"] == []
  assert steps[1]["input_state"]["keys_down"] == []

  target_index, enabled = app.toggle_target_input_down(steps, 0, field="mouse_buttons_down", value="MOUSE_LEFT")
  assert target_index == 1
  assert enabled is True
  assert steps[1]["input_state"]["mouse_buttons_down"] == ["MOUSE_LEFT", "MOUSE_RIGHT"]


def test_step_has_press_edge_target_marks_press_source_frame_only():
  steps = [
    {"input_state": {"keys_down": [], "mouse_buttons_down": [], "cursor": {"x": 0, "y": 0}}},
    {"input_state": {"keys_down": ["KEY_A"], "mouse_buttons_down": [], "cursor": {"x": 1, "y": 1}}},
    {"input_state": {"keys_down": ["KEY_A"], "mouse_buttons_down": [], "cursor": {"x": 2, "y": 2}}},
    {"input_state": {"keys_down": [], "mouse_buttons_down": [], "cursor": {"x": 3, "y": 3}}},
  ]

  assert app.step_has_press_edge_target(steps, 0) is True
  assert app.step_has_press_edge_target(steps, 1) is False
  assert app.step_has_press_edge_target(steps, 2) is False
  assert app.step_has_press_edge_target(steps, 3) is False


def test_build_launch_config_from_values_uses_production_values(tmp_path):
  config = app.build_launch_config_from_values(
    {
      "output_dir": str(tmp_path / "session"),
      "max_steps": "",
      "interval_ms": "130",
      "input_poll_ms": "5",
      "control_file": str(tmp_path / "session" / "recorder_control.json"),
      "task": "进图刷怪",
      "overwrite": True,
    }
  )

  assert config.output_dir == tmp_path / "session"
  assert config.max_steps is None
  assert config.interval_ms == 130
  assert config.input_poll_ms == 5
  assert config.control_file == tmp_path / "session" / "recorder_control.json"
  assert config.task == "进图刷怪"
  assert config.overwrite is True
  assert config.open_review is False


def test_write_recorder_control_command_is_atomic_json(tmp_path):
  control_file = tmp_path / "session" / "recorder_control.json"

  app.write_recorder_control_command(control_file, "finish")

  assert control_file.read_text(encoding="utf-8") == '{"command": "finish"}'


def test_normalize_task_ranges_covers_full_timeline(tmp_path):
  session_dir = _write_session(tmp_path)
  session = load_recording_session(session_dir)
  session["task_segments"] = [
    {
      "task_id": "task_old",
      "start_step": 1,
      "end_step": 2,
      "user_instruction": "中间任务",
      "status": "achieved",
      "color": "#2F80ED",
      "notes": "",
    }
  ]

  ranges = app.normalize_task_ranges(session, 3)

  assert [(item["start_step"], item["end_step"]) for item in ranges] == [(0, 1), (1, 2), (2, 3)]
  assert ranges[1]["user_instruction"] == "中间任务"


def test_choose_task_color_avoids_adjacent_colors_when_possible():
  color = app.choose_task_color(avoid={"#2F80ED", "#27AE60"}, preferred_index=0)

  assert color not in {"#2F80ED", "#27AE60"}


def test_write_task_ranges_returns_renumbered_segments(tmp_path):
  session_dir = _write_session(tmp_path)

  ranges = app.write_task_ranges(
    session_dir,
    [
      {"task_id": "", "start_step": 0, "end_step": 1, "status": "achieved", "color": "#2F80ED"},
      {"task_id": "", "start_step": 1, "end_step": 3, "status": "achieved", "color": "#27AE60"},
    ],
  )

  session = load_recording_session(session_dir)
  assert [item["task_id"] for item in ranges] == ["task_000001", "task_000002"]
  assert session["task_segments"] == ranges


def test_write_task_ranges_repairs_adjacent_duplicate_colors(tmp_path):
  session_dir = _write_session(tmp_path)

  ranges = app.write_task_ranges(
    session_dir,
    [
      {"task_id": "", "start_step": 0, "end_step": 1, "status": "achieved", "color": "#2F80ED"},
      {"task_id": "", "start_step": 1, "end_step": 2, "status": "achieved", "color": "#2F80ED"},
      {"task_id": "", "start_step": 2, "end_step": 3, "status": "achieved", "color": "#2F80ED"},
    ],
  )

  assert ranges[0]["color"] == "#2F80ED"
  assert ranges[1]["color"] != ranges[0]["color"]
  assert ranges[2]["color"] != ranges[1]["color"]


def test_frame_intent_override_roundtrip(tmp_path):
  session_dir = _write_session(tmp_path)

  app.set_frame_intent_override(session_dir, 1, {"mode": "text", "text": "拾取金币"})
  session = load_recording_session(session_dir)
  assert session["frame_intent_overrides"]["1"] == {"mode": "text", "text": "拾取金币"}

  app.clear_frame_intent_override(session_dir, 1)
  session = load_recording_session(session_dir)
  assert "1" not in session["frame_intent_overrides"]


def test_intent_text_presets_roundtrip_and_deduplicate(tmp_path):
  session_dir = _write_session(tmp_path)

  assert app.intent_text_presets_from_session(load_recording_session(session_dir)) == []

  app.upsert_intent_text_preset(session_dir, "拾取金币")
  app.upsert_intent_text_preset(session_dir, "整理技能栏")
  app.upsert_intent_text_preset(session_dir, "拾取金币")

  session = load_recording_session(session_dir)
  assert app.intent_text_presets_from_session(session) == ["拾取金币", "整理技能栏"]

  app.remove_intent_text_preset(session_dir, "拾取金币")

  session = load_recording_session(session_dir)
  assert app.intent_text_presets_from_session(session) == ["整理技能栏"]


def test_training_action_space_roundtrip(tmp_path):
  session_dir = _write_session(tmp_path)

  assert app.training_action_space_from_session(load_recording_session(session_dir)) == "absolute_pointer"

  app.write_training_action_space(session_dir, "relative_mouse")

  session = load_recording_session(session_dir)
  assert session["training"]["action_space"] == "relative_mouse"
  assert app.training_action_space_from_session(session) == "relative_mouse"


def test_training_status_from_output_lines_tracks_artifact_export():
  assert app.training_status_from_output_lines(["qwen_production_fixed_step_artifact=started,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint"]) == "Saving full step artifact"
  assert app.training_status_from_output_lines(["qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint,path:x,verified:True"]) == "Full step artifact saved and verified"
  assert app.training_status_from_output_lines(["qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10,type:full_step_checkpoint,path:x,verified:False"]) == "Full step artifact saved but not verified"
  assert app.training_status_from_output_lines(["qwen_production_artifact_export=started,epoch:1,type:full_production_model"]) == "Exporting production artifact"
  assert app.training_status_from_output_lines(["qwen_production_artifact_export=finished,epoch:1,type:full_production_model,path:x,verified:True"]) == "Production artifact export finished and verified"
  assert app.training_status_from_output_lines(["qwen_production_artifact_export=finished,epoch:1,type:full_production_model,path:x,verified:False"]) == "Production artifact export finished but not verified"
  assert app.training_status_from_output_lines(["qwen_production_session_train=ok"]) == "Production session training finished"
  assert app.training_status_from_output_lines(["qwen_production_already_complete=True,completed_epochs:1,target_epochs:1"]) == "Training target already complete"


def test_training_memory_rows_uses_only_process_peak_metric():
  gib = 1024**3
  rows = app.training_memory_rows_from_metrics(
    {
      "cuda_allocated_bytes": 8 * gib,
      "cuda_peak_allocated_bytes": 24 * gib,
      "cuda_reserved_bytes": 18 * gib,
      "cuda_peak_reserved_bytes": 25 * gib,
      "cuda_global_used_bytes": 27 * gib,
      "cuda_global_peak_used_bytes": 29 * gib,
      "cuda_global_free_bytes": 5 * gib,
      "cuda_process_peak_used_bytes": 19 * gib,
    }
  )

  assert rows == [("Train process peak", 19.0, "#7F1D1D")]


def test_training_memory_rows_waits_without_process_peak_metric():
  gib = 1024**3
  rows = app.training_memory_rows_from_metrics(
    {
      "cuda_peak_allocated_bytes": 24 * gib,
      "cuda_global_peak_used_bytes": 29 * gib,
    }
  )

  assert rows == []


def test_default_training_output_dir_prefers_d_drive_when_available():
  output_dir = app.default_training_output_dir()

  if Path("D:/").exists():
    assert output_dir == Path("D:/") / "openpilot-like-gui-train" / "production-session"
  else:
    assert output_dir == Path("outputs") / "train" / "production-session"


def test_read_text_tail_lines_limits_large_metrics_file(tmp_path):
  path = tmp_path / "metrics.jsonl"
  path.write_text("\n".join(f"line-{index}" for index in range(20)) + "\n", encoding="utf-8")

  assert app._read_text_tail_lines(path, max_lines=3) == ("line-17", "line-18", "line-19")


def test_training_step_time_lines_include_profile_top_stages():
  lines = app.training_step_time_lines_from_metrics(
    {
      "step_seconds": 12.345,
      "train_step_seconds": 10.0,
      "profile": {
        "stage_seconds": {
          "train_step.backward": 5.5,
          "batch_for_step": 0.2,
          "resident_non_backbone_optimizer": 3.0,
          "train_step.layers.train.grad.compute": 2.0,
        }
      },
    },
    max_profile_stages=2,
  )

  assert lines[0] == "step_time: total=12.35s train=10.00s"
  assert lines[1] == "profile_top: train_step.backward=5.50s, resident_non_backbone_optimizer=3.00s"
  assert lines[2] == "layer_top: layers.train.grad.compute=2.00s"


def test_training_step_time_lines_warn_when_profile_stage_data_missing():
  lines = app.training_step_time_lines_from_metrics({"step_seconds": 23.0})

  assert lines == (
    "step_time: total=23.00s train=-",
    "profile_missing: enable Debug profile for bottleneck stages",
  )


def test_training_step_time_lines_do_not_warn_after_profile_sample_exists():
  lines = app.training_step_time_lines_from_metrics(
    {"step_seconds": 23.0},
    profile_sample_available=True,
  )

  assert lines == ("step_time: total=23.00s train=-",)


def test_training_profile_summary_lines_rank_sampled_stage_records():
  records = [
    {
      "step": 1,
      "loss": 5.0,
      "time_unix": 100.0,
      "metrics": {
        "step_seconds": 10.0,
        "profile": {
          "stage_seconds": {
            "train_step.backward": 6.0,
            "continuous_cache_prepare": 2.0,
          }
        },
      },
    },
    {
      "step": 2,
      "loss": 4.0,
      "time_unix": 112.0,
      "metrics": {"step_seconds": 9.0},
    },
  ]

  lines = app.training_profile_summary_lines_from_records(records, max_profile_stages=1)

  assert lines == (
    "profile_summary: records=2 profiled=1",
    "profile_group: train_step.backward total=6.00s mean=6.00s max=6.00s",
    "profile_bottleneck: train_step.backward total=6.00s mean=6.00s max=6.00s",
  )


def test_training_profile_config_line_defaults_and_formats_steps():
  assert app.training_profile_config_line(debug_profile=True, layer_profile=False, profile_steps="2") == (
    "profile_config: debug=True layer=False steps=2"
  )
  assert app.training_profile_config_line(debug_profile=False, layer_profile=True, profile_steps="") == (
    "profile_config: debug=False layer=True steps=3"
  )


def test_build_production_training_command_uses_production_qwen_path(tmp_path):
  argv, metrics_path = app.build_production_training_command(
    qwen_mode="production-session-train",
    session_dirs=(tmp_path / "session1", tmp_path / "session2"),
    model_path="Qwen3.6-35B-A3B",
    output_dir=tmp_path / "train",
    target_epochs="10",
    max_context_tokens="32768",
    max_resident_parameter_gb="8",
    pinned_frozen_parameter_gb="60",
    continuous_cache_block_size_tokens="128",
    micro_batch_size="2",
    supervision_policy="keyframes",
    full_save_interval_steps="10",
    learning_rate="0.00001",
  )

  assert metrics_path == tmp_path / "train" / "qwen-production-session-metrics.jsonl"
  assert "--qwen-mode" in argv
  assert argv[argv.index("--qwen-mode") + 1] == "production-session-train"
  assert "--continuous-cache-block-size-tokens" in argv
  assert argv[argv.index("--continuous-cache-block-size-tokens") + 1] == "128"
  assert "--max-resident-parameter-gb" in argv
  assert argv[argv.index("--max-resident-parameter-gb") + 1] == "8"
  assert "--pinned-frozen-parameter-gb" in argv
  assert argv[argv.index("--pinned-frozen-parameter-gb") + 1] == "60"
  assert "--micro-batch-size" in argv
  assert argv[argv.index("--micro-batch-size") + 1] == "2"
  assert "--supervision-policy" in argv
  assert argv[argv.index("--supervision-policy") + 1] == "keyframes"
  assert "--full-save-interval-steps" in argv
  assert argv[argv.index("--full-save-interval-steps") + 1] == "10"
  assert "--device" in argv
  assert argv[argv.index("--device") + 1] == "cuda"
  assert "--pinned-memory-budget-gb" not in argv
  assert "--resident-vram-limit-gb" not in argv
  assert "--train-layer-window-size" not in argv
  assert "--gradient-bucket-layers" not in argv
  assert "--max-steps" in argv
  assert argv[argv.index("--max-steps") + 1] == "0"
  assert argv.count("--session-dir") == 2
  assert "--text-pair-jsonl" not in argv
  assert "--gui-action-jsonl" not in argv


def test_build_production_training_command_inspect_does_not_force_train_steps(tmp_path):
  argv, _metrics_path = app.build_production_training_command(
    qwen_mode="production-session-inspect",
    session_dirs=(tmp_path / "session",),
    model_path="Qwen3.6-35B-A3B",
    output_dir=tmp_path / "train",
    target_epochs="1",
    max_context_tokens="2048",
    max_resident_parameter_gb="0",
    pinned_frozen_parameter_gb="60",
    continuous_cache_block_size_tokens="128",
    micro_batch_size="1",
    supervision_policy="keyframes",
    full_save_interval_steps="100",
    learning_rate="0.00001",
  )

  assert argv[argv.index("--qwen-mode") + 1] == "production-session-inspect"
  assert "--max-steps" not in argv


def test_gui_training_startup_args_include_production_initial_values(tmp_path):
  session_dirs = f"{tmp_path / 'session1'};{tmp_path / 'session2'}"
  args = app.build_arg_parser().parse_args(
    [
      "--training-session-dirs",
      session_dirs,
      "--training-max-resident-parameter-gb",
      "8",
      "--training-pinned-frozen-parameter-gb",
      "60",
      "--training-full-save-interval-steps",
      "10",
      "--training-micro-batch-size",
      "2",
      "--training-supervision-policy",
      "keyframes",
      "--training-debug-profile",
      "--training-layer-profile",
      "--training-profile-steps",
      "2",
    ]
  )

  assert args.training_session_dirs == session_dirs
  assert args.training_max_resident_parameter_gb == 8
  assert args.training_pinned_frozen_parameter_gb == 60
  assert args.training_full_save_interval_steps == 10
  assert args.training_micro_batch_size == 2
  assert args.training_supervision_policy == "keyframes"
  assert args.training_debug_profile is True
  assert args.training_layer_profile is True
  assert args.training_profile_steps == 2


def test_terminate_process_tree_uses_taskkill_on_windows(monkeypatch):
  calls = []

  class FakeProcess:
    pid = 1234

    def poll(self):
      return None

  def fake_run(argv, **kwargs):
    calls.append((argv, kwargs))

  monkeypatch.setattr(app.sys, "platform", "win32")
  monkeypatch.setattr(app.subprocess, "run", fake_run)

  app.terminate_process_tree(FakeProcess())

  assert calls
  assert calls[0][0] == ["taskkill", "/PID", "1234", "/T", "/F"]


def test_terminate_process_tree_skips_finished_process(monkeypatch):
  calls = []

  class FakeProcess:
    pid = 1234

    def poll(self):
      return 0

  monkeypatch.setattr(app.sys, "platform", "win32")
  monkeypatch.setattr(app.subprocess, "run", lambda *args, **kwargs: calls.append(args))

  app.terminate_process_tree(FakeProcess())

  assert calls == []


def test_training_validity_segment_latest_wins_and_frame_override_preempts(tmp_path):
  session_dir = _write_session(tmp_path)

  app.upsert_training_segment(session_dir, {"start_step": 0, "end_step": 3, "mode": "exclude"})
  app.upsert_training_segment(session_dir, {"start_step": 1, "end_step": 3, "mode": "include"})
  app.set_frame_training_override(session_dir, 2, {"mode": "exclude", "reason": "manual"})

  session = load_recording_session(session_dir)
  assert app.resolved_training_validity(session, 0)["mode"] == "exclude"
  assert app.resolved_training_validity(session, 1)["mode"] == "include"
  step_2 = app.resolved_training_validity(session, 2)
  assert step_2["mode"] == "exclude"
  assert step_2["source"] == "frame_override"
  assert app.training_exclusion_ranges(session, 3) == [(0, 1), (2, 3)]


def test_remove_training_ranges_splits_segments_and_clears_frame_overrides(tmp_path):
  session_dir = _write_session(tmp_path)

  app.upsert_training_segment(session_dir, {"start_step": 0, "end_step": 3, "mode": "exclude"})
  app.set_frame_training_override(session_dir, 1, {"mode": "include"})

  app.remove_training_ranges(session_dir, [(1, 2)])

  session = load_recording_session(session_dir)
  assert [(item["start_step"], item["end_step"], item["mode"]) for item in session["training_segments"]] == [
    (0, 1, "exclude"),
    (2, 3, "exclude"),
  ]
  assert "1" not in session["frame_training_overrides"]


def test_frame_training_override_roundtrip(tmp_path):
  session_dir = _write_session(tmp_path)

  app.set_frame_training_override(session_dir, 1, {"mode": "exclude", "reason": "wrong_click"})
  session = load_recording_session(session_dir)
  assert session["frame_training_overrides"]["1"]["mode"] == "exclude"

  app.clear_frame_training_override(session_dir, 1)
  session = load_recording_session(session_dir)
  assert "1" not in session["frame_training_overrides"]


def test_remove_intent_ranges_splits_existing_segments(tmp_path):
  session_dir = _write_session(tmp_path)
  app.upsert_intent_segment(session_dir, {"start_step": 0, "end_step": 3, "text": "刷怪"})

  app.remove_intent_ranges(session_dir, [(1, 2)])

  session = load_recording_session(session_dir)
  assert [(item["start_step"], item["end_step"], item["text"]) for item in session["intent_segments"]] == [
    (0, 1, "刷怪"),
    (2, 3, "刷怪"),
  ]


def test_gui_recorder_app_help(capsys):
  try:
    app.main(["--help"])
  except SystemExit as exc:
    assert exc.code == 0
  output = capsys.readouterr().out
  assert "--session-dir" in output
  assert "--output-dir" in output
  assert "--action-window-ms" not in output
  assert "--source" not in output


def _write_session(tmp_path):
  session_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(
    session_dir,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20), timestamp_ms=0)
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.13,
        cursor_x=18,
        cursor_y=24,
        keys_down=("gui_key_000",),
        mouse_buttons_down=("left",),
      ),
      timestamp_ms=130,
    )
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.26, cursor_x=20, cursor_y=25), timestamp_ms=260)
  return session_dir
