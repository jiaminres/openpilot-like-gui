import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import guipilot.training.cli as cli
from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
from guipilot.models.gui_tokens import gui_token_id
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.cli import build_arg_parser, config_from_args
from guipilot.training.production_checkpoint import load_parameter_store_safetensors


def test_training_cli_defaults_match_confirmed_plan():
  args = build_arg_parser().parse_args(["--dry-run"])
  config = config_from_args(args)

  assert config.schedule.train_layer_window_size == 1
  assert config.schedule.train_layer_window_steps == 100
  assert config.schedule.gradient_bucket_layers == 4
  assert config.schedule.gpu_resident_chunk_layers == 1
  assert config.schedule.checkpoint_recompute_layers == 4
  assert config.schedule.h2d_prefetch_distance_layers == 1
  assert config.schedule.backbone_prefetch_layers == 1
  assert config.schedule.gradient_accumulation_steps == 1
  assert config.sequence.max_context_tokens == 32_768
  assert config.sequence.max_target_loss_tokens == 1_024
  assert config.sequence.micro_batch_size == 1
  assert args.text_pair_jsonl is None
  assert args.gui_action_jsonl is None
  assert args.recording_session_dir is None
  assert args.dataset_limit == 0
  assert args.qwen_mode == "residency"
  assert args.qwen_smoke_seq_len == 4
  assert args.qwen_layer_index == 3
  assert args.qwen_backward_window_size == 2
  assert args.train_window_index == 0
  assert args.train_window_count == 1
  assert args.transient_window_index == -1
  assert args.use_cpu_optimizer is False
  assert config.pinned_memory_budget_gb == 0.0
  assert args.resident_vram_limit_gb == 0.0
  assert args.cuda_safety_margin_gb == 5.0
  assert args.metrics_jsonl is None
  assert args.debug_profile is False
  assert args.layer_profile is False
  assert args.profile_steps == 3
  assert args.checkpoint_keep_last == 0
  assert args.full_save_interval_steps == 100
  assert args.qat_routed_experts is False


def test_training_cli_rejects_negative_dataset_limit():
  args = build_arg_parser().parse_args(["--dataset-limit", "-1"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "dataset-limit cannot be negative" in str(exc)
  else:
    raise AssertionError("config_from_args should reject negative dataset limits")


def test_training_cli_rejects_negative_checkpoint_keep_last():
  args = build_arg_parser().parse_args(["--checkpoint-keep-last", "-1"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "checkpoint-keep-last cannot be negative" in str(exc)
  else:
    raise AssertionError("config_from_args should reject negative checkpoint keep-last")


def test_training_cli_rejects_negative_full_save_interval_steps():
  args = build_arg_parser().parse_args(["--full-save-interval-steps", "-1"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "full-save-interval-steps cannot be negative" in str(exc)
  else:
    raise AssertionError("config_from_args should reject negative full-save interval")


def test_training_cli_rejects_negative_profile_steps():
  args = build_arg_parser().parse_args(["--profile-steps", "-1"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "profile-steps cannot be negative" in str(exc)
  else:
    raise AssertionError("config_from_args should reject negative profile steps")


def test_training_cli_profile_args_set_temporary_env(monkeypatch):
  args = build_arg_parser().parse_args(["--debug-profile", "--layer-profile", "--profile-steps", "2"])
  monkeypatch.delenv("GUIPILOT_TRAIN_PROFILE", raising=False)
  monkeypatch.delenv("GUIPILOT_TRAIN_LAYER_PROFILE", raising=False)
  monkeypatch.delenv("GUIPILOT_TRAIN_PROFILE_STEPS", raising=False)

  with cli._temporary_training_profile_env(args):
    assert cli.os.environ["GUIPILOT_TRAIN_PROFILE"] == "1"
    assert cli.os.environ["GUIPILOT_TRAIN_LAYER_PROFILE"] == "1"
    assert cli.os.environ["GUIPILOT_TRAIN_PROFILE_STEPS"] == "2"

  assert "GUIPILOT_TRAIN_PROFILE" not in cli.os.environ
  assert "GUIPILOT_TRAIN_LAYER_PROFILE" not in cli.os.environ
  assert "GUIPILOT_TRAIN_PROFILE_STEPS" not in cli.os.environ


def test_training_cli_rejects_multiple_dataset_sources(tmp_path):
  args = build_arg_parser().parse_args(
    [
      "--text-pair-jsonl",
      str(tmp_path / "text.jsonl"),
      "--gui-action-jsonl",
      str(tmp_path / "gui.jsonl"),
    ]
  )

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "Use only one dataset source" in str(exc)
  else:
    raise AssertionError("config_from_args should reject multiple dataset sources")


def test_training_cli_rejects_nonpositive_train_window_count():
  args = build_arg_parser().parse_args(["--train-window-count", "0"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "train-window-count must be positive" in str(exc)
  else:
    raise AssertionError("config_from_args should reject nonpositive train window count")


def test_training_cli_configures_resident_and_checkpoint_chunks_independently():
  args = build_arg_parser().parse_args(
    [
      "--gpu-resident-chunk-layers",
      "1",
      "--checkpoint-recompute-layers",
      "4",
      "--dry-run",
    ]
  )
  config = config_from_args(args)

  assert config.schedule.gpu_resident_chunk_layers == 1
  assert config.schedule.checkpoint_recompute_layers == 4
  assert config.schedule.backbone_prefetch_layers == 1


def test_training_cli_configures_h2d_prefetch_and_pinned_budget():
  args = build_arg_parser().parse_args(
    [
      "--h2d-prefetch-distance-layers",
      "3",
      "--pinned-memory-budget-gb",
      "12.5",
      "--dry-run",
    ]
  )
  config = config_from_args(args)

  assert config.schedule.h2d_prefetch_distance_layers == 3
  assert config.pinned_memory_budget_gb == 12.5


def test_training_cli_legacy_prefetch_alias_fills_missing_chunk_args():
  args = build_arg_parser().parse_args(["--backbone-prefetch-layers", "2", "--dry-run"])
  config = config_from_args(args)

  assert config.schedule.gpu_resident_chunk_layers == 2
  assert config.schedule.checkpoint_recompute_layers == 2
  assert config.schedule.backbone_prefetch_layers == 2


def test_training_cli_legacy_prefetch_alias_only_fills_missing_chunk_arg():
  args = build_arg_parser().parse_args(
    [
      "--backbone-prefetch-layers",
      "4",
      "--gpu-resident-chunk-layers",
      "1",
      "--dry-run",
    ]
  )
  config = config_from_args(args)

  assert config.schedule.gpu_resident_chunk_layers == 1
  assert config.schedule.checkpoint_recompute_layers == 4
  assert config.schedule.backbone_prefetch_layers == 1


def test_training_cli_rejects_tiny_backends_from_production_entrypoint():
  try:
    build_arg_parser().parse_args(["--backend", "tiny-layerwise-window"])
  except SystemExit as exc:
    assert exc.code == 2
  else:
    raise AssertionError("production training CLI should reject tiny backends")


def test_training_cli_rejects_cuda_when_torch_is_cpu_only(monkeypatch):
  monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)

  try:
    cli._resolve_device("cuda")
  except RuntimeError as exc:
    assert "CPU-only torch" in str(exc)
  else:
    raise AssertionError("CUDA requests must not silently fall back to CPU")


def test_production_training_output_lock_rejects_active_pid(monkeypatch, tmp_path):
  lock_path = tmp_path / "training.lock"
  lock_path.write_text(json.dumps({"pid": 12345}), encoding="utf-8")
  monkeypatch.setattr(cli, "_process_exists", lambda pid: pid == 12345)

  try:
    with cli._production_training_output_lock(tmp_path):
      raise AssertionError("lock should not be acquired")
  except RuntimeError as exc:
    assert "already locked by pid 12345" in str(exc)
  else:
    raise AssertionError("active training lock must be rejected")

  assert lock_path.exists()


def test_production_training_output_lock_replaces_stale_pid(monkeypatch, tmp_path):
  lock_path = tmp_path / "training.lock"
  lock_path.write_text(json.dumps({"pid": 12345}), encoding="utf-8")
  monkeypatch.setattr(cli, "_process_exists", lambda pid: False)

  with cli._production_training_output_lock(tmp_path) as acquired:
    assert acquired == lock_path
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["pid"] == cli.os.getpid()

  assert not lock_path.exists()


def test_production_session_train_checks_cuda_before_loading_weights(monkeypatch, tmp_path):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(tmp_path / "session"),
      "--device",
      "cuda",
    ]
  )
  config = config_from_args(args)
  monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("weights should not load")),
  )

  try:
    cli._run_qwen_production_session_train_backend(args, config)
  except RuntimeError as exc:
    assert "CPU-only torch" in str(exc)
  else:
    raise AssertionError("production training should fail before loading weights")


def test_qwen_backend_runs_residency_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(["--backend", "qwen", "--max-steps", "2", "--device", "cpu"])
  config = config_from_args(args)
  fake_manager = FakeManager()

  monkeypatch.setattr(cli.GuiVLAModel, "from_config_on_meta", staticmethod(lambda *, model_path: object()))
  monkeypatch.setattr(cli, "build_qwen_safetensors_resident_manager", lambda *args, **kwargs: fake_manager)

  result = cli._run_qwen_residency_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert fake_manager.materialized == [0, 1]
  assert fake_manager.evicted == [0, 1]
  assert fake_manager.closed is True
  assert "qwen_backend_mode=residency" in output
  assert "qwen_residency_check=ok" in output


def test_qwen_backend_runs_layerwise_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    ["--backend", "qwen", "--qwen-mode", "layerwise-smoke", "--qwen-smoke-seq-len", "2", "--device", "cpu"]
  )
  config = config_from_args(args)
  fake_manager = FakeManager()

  monkeypatch.setattr(cli.GuiVLAModel, "from_config_on_meta", staticmethod(lambda *, model_path: object()))
  monkeypatch.setattr(cli, "load_qwen_non_backbone_resident", lambda *args, **kwargs: FakeNonBackbone())
  monkeypatch.setattr(cli, "build_qwen_safetensors_resident_manager", lambda *args, **kwargs: fake_manager)
  monkeypatch.setattr(cli, "gui_vla_layerwise_forward", lambda *args, **kwargs: FakeLayerwiseOutput())

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert fake_manager.closed is True
  assert "qwen_backend_mode=layerwise-smoke" in output
  assert "qwen_layerwise_smoke=ok" in output


def test_qwen_backend_runs_train_residency_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-residency-smoke",
      "--train-window-index",
      "1",
      "--transient-window-index",
      "2",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  monkeypatch.setattr(cli, "probe_qwen_window_training_residency", lambda *args, **kwargs: FakeQwenTrainResidencyResult())

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_backend_mode=train-residency-smoke" in output
  assert "qwen_train_residency_smoke=ok" in output


def test_qwen_backend_runs_single_layer_backward_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "single-layer-backward-smoke",
      "--qwen-layer-index",
      "3",
      "--qwen-smoke-seq-len",
      "2",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  monkeypatch.setattr(cli, "probe_qwen_single_layer_backward_smoke", lambda *args, **kwargs: FakeQwenSingleLayerBackwardResult())

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_backend_mode=single-layer-backward-smoke" in output
  assert "qwen_single_layer_backward_smoke=ok" in output


def test_qwen_backend_runs_window_backward_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "window-backward-smoke",
      "--train-window-index",
      "1",
      "--qwen-backward-window-size",
      "2",
      "--qwen-smoke-seq-len",
      "2",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  monkeypatch.setattr(cli, "probe_qwen_window_backward_smoke", lambda *args, **kwargs: FakeQwenWindowBackwardResult())

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_backend_mode=window-backward-smoke" in output
  assert "qwen_window_backward_smoke=ok" in output


def test_qwen_backend_runs_train_step_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-step-smoke",
      "--train-window-index",
      "17",
      "--qwen-backward-window-size",
      "2",
      "--qwen-smoke-seq-len",
      "2",
      "--qat-routed-experts",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainStepResult()

  monkeypatch.setattr(cli, "probe_qwen_train_step_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["window_size"] == config.schedule.train_layer_window_size
  assert captured["gpu_resident_chunk_layers"] == config.schedule.gpu_resident_chunk_layers
  assert captured["checkpoint_recompute_layers"] == config.schedule.checkpoint_recompute_layers
  assert captured["qat_routed_experts"] is True
  assert "qwen_backend_mode=train-step-smoke" in output
  assert "qwen_train_step_smoke=ok" in output


def test_qwen_backend_runs_train_loop_smoke_skeleton(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-loop-smoke",
      "--train-window-index",
      "17",
      "--qwen-backward-window-size",
      "2",
      "--qwen-smoke-seq-len",
      "2",
      "--max-steps",
      "2",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult()

  monkeypatch.setattr(cli, "probe_qwen_train_loop_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["window_size"] == config.schedule.train_layer_window_size
  assert captured["gpu_resident_chunk_layers"] == config.schedule.gpu_resident_chunk_layers
  assert captured["checkpoint_recompute_layers"] == config.schedule.checkpoint_recompute_layers
  assert captured["use_continuous_cache_adapter"] is False
  assert captured["continuous_cache_block_size_tokens"] == 128
  assert "qwen_backend_mode=train-loop-smoke" in output
  assert "qwen_train_loop_batch_source=smoke" in output
  assert "qwen_train_loop_start_step=0" in output
  assert "qwen_train_loop_end_step=2" in output
  assert "qwen_train_loop_smoke=ok" in output


def test_qwen_train_loop_smoke_passes_continuous_cache_adapter_args(monkeypatch, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-loop-smoke",
      "--use-continuous-cache-adapter",
      "--continuous-cache-block-size-tokens",
      "16",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult()

  monkeypatch.setattr(cli, "probe_qwen_train_loop_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["use_continuous_cache_adapter"] is True
  assert captured["continuous_cache_block_size_tokens"] == 16
  assert "qwen_train_loop_smoke=ok" in output


def test_qwen_train_loop_smoke_uses_jsonl_batch_cycler(monkeypatch, tmp_path, capsys):
  dataset_path = tmp_path / "samples.jsonl"
  dataset_path.write_text('{"context_ids":[1],"target_ids":[2]}\n', encoding="utf-8")
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-loop-smoke",
      "--text-pair-jsonl",
      str(dataset_path),
      "--dataset-limit",
      "3",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  fake_cycler = object()
  captured = {}

  monkeypatch.setattr(cli, "load_text_pair_samples_jsonl", lambda path, *, limit: ("sample", path, limit))
  monkeypatch.setattr(cli.TextPairBatchCycler, "from_samples", staticmethod(lambda samples, config: fake_cycler))

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult()

  monkeypatch.setattr(cli, "probe_qwen_train_loop_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["text_pair_cycler"] is fake_cycler
  assert captured["checkpoint_interval_steps"] == 0
  assert captured["resume_from_checkpoint"] is None
  assert captured["metrics_jsonl_path"] is None
  assert "qwen_train_loop_batch_source=text-pair-jsonl" in output
  assert "qwen_train_loop_smoke=ok" in output


def test_qwen_train_loop_smoke_uses_gui_action_jsonl_batch_cycler(monkeypatch, tmp_path, capsys):
  dataset_path = tmp_path / "gui_actions.jsonl"
  _write_gui_action_dataset(dataset_path)
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-loop-smoke",
      "--gui-action-jsonl",
      str(dataset_path),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  fake_cycler = object()
  captured = {}

  monkeypatch.setattr(cli.GuiActionBatchCycler, "from_samples", staticmethod(lambda samples, root, config: fake_cycler))

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult()

  monkeypatch.setattr(cli, "probe_qwen_train_loop_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["text_pair_cycler"] is fake_cycler
  assert "qwen_train_loop_batch_source=gui-action-jsonl" in output
  assert "qwen_train_loop_smoke=ok" in output


def test_qwen_train_loop_smoke_passes_checkpoint_resume_args(monkeypatch, tmp_path):
  resume_path = tmp_path / "resume.pt"
  metrics_path = tmp_path / "metrics.jsonl"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-loop-smoke",
      "--checkpoint-interval",
      "2",
      "--checkpoint-keep-last",
      "3",
      "--qat-routed-experts",
      "--output-dir",
      str(tmp_path / "out"),
      "--resume-from",
      str(resume_path),
      "--metrics-jsonl",
      str(metrics_path),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  def fake_probe(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult()

  monkeypatch.setattr(cli, "probe_qwen_train_loop_smoke", fake_probe)

  result = cli._run_qwen_backend(args, config)

  assert result == 0
  assert captured["checkpoint_dir"] == tmp_path / "out"
  assert captured["checkpoint_interval_steps"] == 2
  assert captured["checkpoint_keep_last"] == 3
  assert captured["qat_routed_experts"] is True
  assert captured["resume_from_checkpoint"] == resume_path
  assert captured["metrics_jsonl_path"] == metrics_path


def test_qwen_train_window_requires_jsonl():
  args = build_arg_parser().parse_args(["--backend", "qwen", "--qwen-mode", "train-window", "--device", "cpu"])
  config = config_from_args(args)

  try:
    cli._run_qwen_backend(args, config)
  except ValueError as exc:
    assert "train-window requires --text-pair-jsonl or --gui-action-jsonl" in str(exc)
  else:
    raise AssertionError("train-window should require a dataset JSONL")


def test_qwen_train_window_uses_jsonl_and_default_metrics(monkeypatch, tmp_path, capsys):
  dataset_path = tmp_path / "samples.jsonl"
  dataset_path.write_text('{"context_ids":[1],"target_ids":[2]}\n', encoding="utf-8")
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-window",
      "--text-pair-jsonl",
      str(dataset_path),
      "--train-window-index",
      "17",
      "--qwen-backward-window-size",
      "2",
      "--max-steps",
      "2",
      "--output-dir",
      str(tmp_path / "out"),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  fake_cycler = object()
  captured = {}

  monkeypatch.setattr(cli, "load_text_pair_samples_jsonl", lambda path, *, limit: ("sample", path, limit))
  monkeypatch.setattr(cli.TextPairBatchCycler, "from_samples", staticmethod(lambda samples, config: fake_cycler))

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainLoopResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_window", fake_train)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["train_window_index"] == 17
  assert captured["window_size"] == config.schedule.train_layer_window_size
  assert captured["gpu_resident_chunk_layers"] == config.schedule.gpu_resident_chunk_layers
  assert captured["checkpoint_recompute_layers"] == config.schedule.checkpoint_recompute_layers
  assert captured["steps"] == 2
  assert captured["text_pair_cycler"] is fake_cycler
  assert captured["metrics_jsonl_path"] == tmp_path / "out" / "qwen-train-window-17-metrics.jsonl"
  assert captured["checkpoint_interval_steps"] == 0
  assert captured["checkpoint_keep_last"] == 0
  assert captured["qat_routed_experts"] is False
  assert captured["resume_from_checkpoint"] is None
  assert "qwen_backend_mode=train-window" in output
  assert "qwen_train_window_metrics_jsonl=" in output
  assert "qwen_train_window=ok" in output


def test_qwen_train_schedule_requires_jsonl():
  args = build_arg_parser().parse_args(["--backend", "qwen", "--qwen-mode", "train-schedule", "--device", "cpu"])
  config = config_from_args(args)

  try:
    cli._run_qwen_backend(args, config)
  except ValueError as exc:
    assert "train-schedule requires --text-pair-jsonl or --gui-action-jsonl" in str(exc)
  else:
    raise AssertionError("train-schedule should require a dataset JSONL")


def test_qwen_train_schedule_uses_schedule_windows(monkeypatch, tmp_path, capsys):
  dataset_path = tmp_path / "samples.jsonl"
  dataset_path.write_text('{"context_ids":[1],"target_ids":[2]}\n', encoding="utf-8")
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "train-schedule",
      "--text-pair-jsonl",
      str(dataset_path),
      "--train-layer-window-size",
      "2",
      "--train-layer-window-steps",
      "3",
      "--train-window-index",
      "4",
      "--train-window-count",
      "2",
      "--output-dir",
      str(tmp_path / "out"),
      "--checkpoint-interval",
      "1",
      "--checkpoint-keep-last",
      "2",
      "--qat-routed-experts",
      "--resume-from",
      str(tmp_path / "out"),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  fake_cycler = object()
  captured = {}

  monkeypatch.setattr(cli, "load_text_pair_samples_jsonl", lambda path, *, limit: ("sample", path, limit))
  monkeypatch.setattr(cli.TextPairBatchCycler, "from_samples", staticmethod(lambda samples, config: fake_cycler))

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_schedule", fake_train)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["schedule"].train_layer_window_size == 2
  assert captured["start_window_index"] == 4
  assert captured["window_count"] == 2
  assert captured["steps_per_window"] == 3
  assert captured["text_pair_cycler"] is fake_cycler
  assert captured["metrics_jsonl_path"] == tmp_path / "out" / "qwen-train-schedule-metrics.jsonl"
  assert captured["checkpoint_interval_steps"] == 1
  assert captured["checkpoint_keep_last"] == 2
  assert captured["qat_routed_experts"] is True
  assert captured["resume_checkpoint_dir"] == tmp_path / "out"
  assert "qwen_backend_mode=train-schedule" in output
  assert "qwen_train_schedule_window_indices=(4, 5)" in output
  assert "qwen_train_schedule_skipped_window_indices=()" in output
  assert "qwen_train_schedule=ok" in output


def test_qwen_production_session_train_uses_shared_master_store(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "2",
      "--train-window-index",
      "2",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_store = object()
  resident_path = output_dir / "epoch-000001" / "gui_resident_modules.safetensors"
  cli.save_tensor_state_safetensors(
    resident_path,
    {
      "memory_encoder.weight": torch.ones((2,), dtype=torch.float32),
      "memory_bridge.weight": torch.ones((3,), dtype=torch.float32) * 2,
    },
  )
  fake_artifact = SimpleNamespace(
    artifact_dir=output_dir / "epoch-000001",
    completed_epochs=1,
    weight_files=(resident_path,),
  )
  captured = {}

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (fake_store, "full_artifact", fake_artifact),
  )
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=("a", "b", "c")),
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["master_parameter_store"] is fake_store
  assert captured["epoch_steps"] == 3
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 0
  assert captured["metrics_total_target_steps"] == 6
  assert callable(captured["on_epoch_complete"])
  assert callable(captured["on_fixed_step_complete"])
  assert captured["fixed_step_save_interval_steps"] == 100
  assert captured["start_window_index"] == 2
  resident_state = captured["resident_training_state"]
  assert isinstance(resident_state, dict)
  assert set(resident_state["module_state"]) == {"memory_encoder.weight", "memory_bridge.weight"}
  assert resident_state["parameter_count"] == 5
  assert captured["use_parameter_transfer_slots"] is True
  assert captured["use_continuous_cache_adapter"] is True
  assert captured["continuous_cache_block_size_tokens"] == 128
  assert captured["include_openpilot_visual_resident"] is True
  assert captured["total_steps"] == 3
  assert "qwen_production_parameter_source=full_artifact" in output
  assert "qwen_production_resume_completed_epochs=1" in output
  assert "qwen_production_resume_epoch_step=0" in output
  assert "qwen_production_continuous_cache_adapter=True" in output
  assert "qwen_production_continuous_cache_block_size_tokens=128" in output


def test_qwen_production_session_train_resumes_from_current_epoch_step(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = SimpleNamespace(
    artifact_dir=output_dir / "step-000000100",
    completed_epochs=1,
    weight_files=(),
    training_state={"current_epoch_step": 2, "global_step": 100},
  )

  class FakeCycler:
    def __init__(self):
      self.samples = tuple(range(12))
      self._cursor = 0

  fake_cycler = FakeCycler()
  captured = {}

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "full_artifact", fake_artifact),
  )
  monkeypatch.setattr(cli, "_resident_training_state_from_artifact", lambda artifact, *, dtype: {})
  monkeypatch.setattr(cli, "_load_reusable_prefix_state_from_artifact", lambda *args, **kwargs: "restored-cache")
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(cli, "build_session_training_cycler", lambda *args, **kwargs: fake_cycler)

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)

  result = cli._run_qwen_production_session_train_backend(args, config)

  assert result == 0
  assert captured["epoch_steps"] == 12
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 2
  assert captured["initial_reusable_prefix_state"] == "restored-cache"
  assert captured["total_steps"] == 22
  assert fake_cycler._cursor == 2


def test_qwen_production_session_train_noops_when_target_epoch_already_complete(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = SimpleNamespace(
    artifact_dir=output_dir / "epoch-000002",
    completed_epochs=2,
    weight_files=(),
    training_state={},
  )

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "full_artifact", fake_artifact),
  )
  monkeypatch.setattr(cli, "_resident_training_state_from_artifact", lambda artifact, *, dtype: {})
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=tuple(range(12)), _cursor=0),
  )
  monkeypatch.setattr(
    cli,
    "train_qwen_rotating_schedule",
    lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("train should not start")),
  )

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_production_resume_completed_epochs=2" in output
  assert "qwen_production_target_epochs=1" in output
  assert "qwen_production_already_complete=True,completed_epochs:2,target_epochs:1" in output
  assert "qwen_production_session_train=noop" in output


def test_qwen_production_session_train_normalizes_resume_step_when_session_combo_shortens(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = SimpleNamespace(
    artifact_dir=output_dir / "step-000000010",
    completed_epochs=0,
    weight_files=(),
    training_state={"current_epoch_step": 10, "global_step": 10},
  )
  captured = {}

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "full_artifact", fake_artifact),
  )
  monkeypatch.setattr(cli, "_resident_training_state_from_artifact", lambda artifact, *, dtype: {})
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=tuple(range(5)), _cursor=0),
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["initial_completed_epochs"] == 2
  assert captured["initial_epoch_step"] == 0
  assert captured["total_steps"] == 5
  assert "qwen_production_resume_epoch_step_normalized=True" in output


def test_qwen_production_session_train_requires_cache_state_for_mid_epoch_resume(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "1",
    ]
  )
  config = config_from_args(args)
  fake_artifact = SimpleNamespace(
    artifact_dir=output_dir / "step-000000100",
    completed_epochs=1,
    weight_files=(),
    training_state={"current_epoch_step": 2, "global_step": 100},
  )

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "full_artifact", fake_artifact),
  )
  monkeypatch.setattr(cli, "_resident_training_state_from_artifact", lambda artifact, *, dtype: {})
  monkeypatch.setattr(cli, "_load_reusable_prefix_state_from_artifact", lambda *args, **kwargs: None)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=tuple(range(12)), _cursor=0),
  )

  try:
    cli._run_qwen_production_session_train_backend(args, config)
  except RuntimeError as exc:
    assert "lacks qwen continuous cache state" in str(exc)
  else:
    raise AssertionError("mid-epoch resume without cache state should fail")


def test_qwen_production_session_train_passes_micro_batch_size(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "1",
      "--micro-batch-size",
      "2",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  assert config.sequence.micro_batch_size == 2

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "base_model", None),
  )
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())

  def fake_cycler(*args, **kwargs):
    captured["cycler_kwargs"] = kwargs
    return SimpleNamespace(samples=tuple(range(5)))

  def fake_train(*args, **kwargs):
    captured["train_kwargs"] = kwargs
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "build_session_training_cycler", fake_cycler)
  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)

  result = cli._run_qwen_production_session_train_backend(args, config)

  assert result == 0
  assert captured["cycler_kwargs"]["micro_batch_size"] == 2
  assert captured["train_kwargs"]["epoch_steps"] == 3
  assert captured["train_kwargs"]["total_steps"] == 3
  assert captured["train_kwargs"]["metrics_total_target_steps"] == 3


def test_qwen_production_session_train_omits_static_resource_profile(monkeypatch, tmp_path, capsys):
  class FakeLanguageModel(nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])

  class FakeRoot(nn.Module):
    def __init__(self):
      super().__init__()
      self.language_model = FakeLanguageModel()

  class FakeWrappedQwen(nn.Module):
    def __init__(self):
      super().__init__()
      self.model = FakeRoot()

  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-steps",
      "1",
    ]
  )
  config = config_from_args(args)
  store = CpuMasterParameterStore.from_model(FakeWrappedQwen(), dtype=torch.bfloat16)

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (store, "base_model", None),
  )
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=("a",)),
  )
  monkeypatch.setattr(
    cli,
    "train_qwen_rotating_schedule",
    lambda *args, **kwargs: FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"]),
  )

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "pinned_memory_budget_resolved=" not in output
  assert "pinned_transfer_buffers_estimated=" not in output
  assert "pinned_host_param_budget=" not in output
  assert "cpu_ram_estimated=" not in output
  assert "pinned_ram_allocated=" not in output
  assert "vram_estimated=" not in output


def test_pinned_budget_resolution_prints_resolved_cuda_budget(monkeypatch, tmp_path, capsys):
  class FakeLanguageModel(nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])

  class FakeRoot(nn.Module):
    def __init__(self):
      super().__init__()
      self.language_model = FakeLanguageModel()

  class FakeWrappedQwen(nn.Module):
    def __init__(self):
      super().__init__()
      self.model = FakeRoot()

  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(tmp_path / "session"),
      "--device",
      "cuda",
      "--pinned-memory-budget-gb",
      "0",
    ]
  )
  config = config_from_args(args)
  store = CpuMasterParameterStore.from_model(FakeWrappedQwen(), dtype=torch.bfloat16)

  monkeypatch.setattr(cli, "_current_available_cpu_ram_bytes", lambda: 128 * 1024**2)

  budget = cli._resolve_pinned_host_parameter_budget_if_possible(args, config, store)

  output = capsys.readouterr().out
  assert budget is not None
  assert "pinned_memory_budget_resolved=mode:auto_capped" in output
  assert "pinned_transfer_buffers_estimated=" in output
  assert "pinned_host_param_budget=" in output


def test_runtime_pinned_memory_margin_keeps_required_buffers_available():
  gib = 1024**3

  margin = cli._runtime_pinned_memory_margin_bytes(80 * gib, minimum_required_bytes=16 * gib)

  assert margin == 8 * gib
  assert cli._runtime_pinned_memory_margin_bytes(20 * gib, minimum_required_bytes=19 * gib) == 1 * gib
  assert cli._runtime_pinned_memory_margin_bytes(20 * gib, minimum_required_bytes=20 * gib) == 0


def test_preferred_pinned_layer_order_defers_current_train_window():
  args = SimpleNamespace(train_window_index=1)
  config = SimpleNamespace(schedule=SimpleNamespace(num_layers=10, train_layer_window_size=3))

  order = cli._preferred_pinned_layer_order(args, config)

  assert order == (6, 7, 8, 9, 0, 1, 2, 3, 4, 5)


def test_qwen_production_session_train_applies_pinned_host_param_plan(monkeypatch, capsys):
  class FakeLanguageModel(nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])

  class FakeRoot(nn.Module):
    def __init__(self):
      super().__init__()
      self.language_model = FakeLanguageModel()

  class FakeWrappedQwen(nn.Module):
    def __init__(self):
      super().__init__()
      self.model = FakeRoot()

  store = CpuMasterParameterStore.from_model(FakeWrappedQwen(), dtype=torch.float32)
  args = SimpleNamespace(device="cuda", train_window_index=0)
  config = SimpleNamespace(schedule=SimpleNamespace(num_layers=2, train_layer_window_size=1))
  captured = {}

  def fake_pin_by_plan(plan):
    captured["plan"] = plan
    return plan

  monkeypatch.setattr(store, "pin_by_plan", fake_pin_by_plan)

  cli._apply_pinned_host_parameter_plan_if_possible(args, config, store, 16)

  output = capsys.readouterr().out
  assert captured["plan"].pinned_bytes == 16
  assert len(captured["plan"].names) == 1
  assert "pinned_host_params_applied=bytes:16,tensors:1" in output


def test_qwen_production_session_train_epoch_callback_saves_final_artifact(monkeypatch, tmp_path, capsys):
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(tmp_path / "session"),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  saved = []
  pruned = []

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "base_model", None),
  )
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: FakeTokenizer())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=("a", "b")),
  )

  def fake_train(*args, **kwargs):
    kwargs["on_epoch_complete"](1)
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  def fake_save(**kwargs):
    saved.append(kwargs)
    return SimpleNamespace(artifact_dir=output_dir / "production-000001", verified=True)

  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)
  monkeypatch.setattr(cli, "_save_production_session_artifact", fake_save)
  monkeypatch.setattr(cli, "prune_verified_epoch_checkpoints", lambda output_dir: pruned.append(output_dir) or ())

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert saved[0]["artifact_type"] == cli.FULL_PRODUCTION_MODEL
  assert saved[0]["completed_epochs"] == 1
  assert pruned == [output_dir]
  assert "qwen_production_saved_artifacts=" in output
  assert "qwen_production_saved_artifacts_verified=[True]" in output


def test_qwen_production_session_train_fixed_step_callback_saves_step_artifact(monkeypatch, tmp_path, capsys):
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(tmp_path / "session"),
      "--target-epochs",
      "2",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--full-save-interval-steps",
      "10",
    ]
  )
  config = config_from_args(args)
  saved = []
  pruned = []

  monkeypatch.setattr(
    cli,
    "_load_production_backbone_master_store",
    lambda args, config, *, dtype: (object(), "base_model", None),
  )
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: FakeTokenizer())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: SimpleNamespace(samples=tuple(range(20))),
  )

  def fake_train(*args, **kwargs):
    kwargs["on_fixed_step_complete"](0, 10, 10, "cache-state")
    return FakeQwenTrainScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  def fake_save(**kwargs):
    saved.append(kwargs)
    return SimpleNamespace(artifact_dir=output_dir / "step-000000010", verified=True)

  monkeypatch.setattr(cli, "train_qwen_rotating_schedule", fake_train)
  monkeypatch.setattr(cli, "_save_production_session_artifact", fake_save)
  monkeypatch.setattr(cli, "prune_previous_verified_step_checkpoints", lambda output_dir, *, keep: pruned.append((output_dir, keep)) or ())

  result = cli._run_qwen_production_session_train_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert saved[0]["artifact_type"] == cli.FULL_STEP_CHECKPOINT
  assert saved[0]["completed_epochs"] == 0
  assert saved[0]["current_epoch_step"] == 10
  assert saved[0]["global_step"] == 10
  assert saved[0]["epoch_steps"] == 20
  assert saved[0]["reusable_prefix_state"] == "cache-state"
  assert pruned and pruned[0][0] == output_dir
  assert "qwen_production_fixed_step_artifact=started,epoch:0,epoch_step:10,step:10" in output
  assert "qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10" in output


def test_production_base_model_master_store_loads_full_qwen_weights(monkeypatch, tmp_path):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "production-session-train",
      "--session-dir",
      str(tmp_path / "session"),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  captured = {}

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda resume_root: None)
  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda model_path: "manifest")

  def fake_load(manifest, **kwargs):
    captured["manifest"] = manifest
    captured.update(kwargs)
    return object()

  monkeypatch.setattr(cli, "load_cpu_master_store_from_safetensors", fake_load)

  store, source, artifact = cli._load_production_backbone_master_store(args, config, dtype=torch.bfloat16)

  assert store is not None
  assert source == "base_model"
  assert artifact is None
  assert captured["manifest"] == "manifest"
  assert "layer_indices" not in captured
  assert "names" not in captured
  assert captured["model_name_prefix"] == "qwen."


def test_save_production_session_artifact_writes_verified_full_files(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  visual_name = "qwen.model.visual.weight"
  before = store.tensor(visual_name).clone()
  resident_state = {
    "module_state": {
      "memory_encoder.weight": torch.ones((1,), dtype=torch.float32),
      "memory_bridge.weight": torch.ones((1,), dtype=torch.float32) * 2,
      "qwen_visual.weight": torch.ones_like(store.tensor(visual_name)) * 7,
    },
    "parameter_count": 3,
  }
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in store.names),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli._save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    model_path=tmp_path / "base",
    master_store=store,
    resident_training_state=resident_state,
    tokenizer=FakeTokenizer(),
    config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
  )

  assert metadata.verified is True
  assert metadata.artifact_type == cli.FULL_EPOCH_CHECKPOINT
  assert (metadata.artifact_dir / "qwen_model.safetensors").exists()
  assert (metadata.artifact_dir / "gui_resident_modules.safetensors").exists()
  restored = load_parameter_store_safetensors(metadata.artifact_dir / "qwen_model.safetensors")
  assert not torch.allclose(before, restored.tensor(visual_name))
  assert torch.allclose(restored.tensor(visual_name), torch.ones_like(before) * 7)


def test_save_production_step_artifact_writes_continuous_cache_state(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  resident_state = {
    "module_state": {
      "memory_encoder.weight": torch.ones((1,), dtype=torch.float32),
      "memory_bridge.weight": torch.ones((1,), dtype=torch.float32) * 2,
    },
    "parameter_count": 2,
  }
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in store.names),
  )
  cache_tensors = {
    "input_ids": torch.tensor([1, 2], dtype=torch.long),
    "full_kv_keys": torch.zeros((1, 1, 2, 1, 1), dtype=torch.float32),
  }
  cache_metadata = {
    "format": "guipilot.qwen_reusable_continuous_prefix_state",
    "version": 1,
    "context_token_count": 2,
    "full_kv_committed_block_count": 1,
  }

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)
  monkeypatch.setattr(cli, "snapshot_qwen_reusable_prefix_state", lambda state: (cache_tensors, cache_metadata))

  metadata = cli._save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_STEP_CHECKPOINT,
    completed_epochs=0,
    current_epoch_step=10,
    global_step=10,
    epoch_steps=20,
    target_epochs=2,
    model_path=tmp_path / "base",
    master_store=store,
    resident_training_state=resident_state,
    tokenizer=FakeTokenizer(),
    config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
    reusable_prefix_state=object(),
  )

  cache_file = metadata.artifact_dir / "qwen_continuous_cache_state.safetensors"
  assert metadata.verified is True
  assert cache_file.exists()
  assert cache_file in metadata.weight_files
  assert metadata.training_state["continuous_cache_state"]["file"] == "qwen_continuous_cache_state.safetensors"
  assert metadata.training_state["continuous_cache_state"]["context_token_count"] == 2


def test_save_production_session_artifact_requires_non_layer_qwen_weights(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  layer_only_names = [name for name in full_store.names if ".layers." in name]
  layer_only_store = full_store.subset(layer_only_names)
  resident_state = {
    "module_state": {
      "memory_encoder.weight": torch.ones((1,), dtype=torch.float32),
      "memory_bridge.weight": torch.ones((1,), dtype=torch.float32) * 2,
    },
    "parameter_count": 2,
  }
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in full_store.names),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli._save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    model_path=tmp_path / "base",
    master_store=layer_only_store,
    resident_training_state=resident_state,
    tokenizer=FakeTokenizer(),
    config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
  )

  assert metadata.full_weight_coverage is False
  assert metadata.verified is False


def test_qwen_schedule_inspect_prints_resume_plan(monkeypatch, tmp_path, capsys):
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "schedule-inspect",
      "--train-layer-window-size",
      "2",
      "--train-layer-window-steps",
      "3",
      "--train-window-index",
      "4",
      "--train-window-count",
      "2",
      "--resume-from",
      str(tmp_path / "out"),
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)
  fake_plan = FakeQwenScheduleResumePlan()
  captured = {}

  def fake_build_plan(*args, **kwargs):
    captured.update(kwargs)
    return fake_plan

  monkeypatch.setattr(cli, "build_qwen_schedule_resume_plan", fake_build_plan)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert captured["schedule"].train_layer_window_size == 2
  assert captured["start_window_index"] == 4
  assert captured["window_count"] == 2
  assert captured["steps_per_window"] == 3
  assert captured["resume_checkpoint_dir"] == tmp_path / "out"
  assert "qwen_backend_mode=schedule-inspect" in output
  assert "qwen_schedule_inspect_window_indices=(4, 5)" in output
  assert "qwen_schedule_inspect_skipped_window_indices=(4,)" in output
  assert "qwen_schedule_window_plan=index:4,layers:8-9,action:skip_completed" in output
  assert "qwen_schedule_window_plan=index:5,layers:10-11,action:resume" in output
  assert "qwen_schedule_inspect=ok" in output


def test_qwen_dataset_inspect_requires_jsonl():
  args = build_arg_parser().parse_args(["--backend", "qwen", "--qwen-mode", "dataset-inspect", "--device", "cpu"])
  config = config_from_args(args)

  try:
    cli._run_qwen_backend(args, config)
  except ValueError as exc:
    assert "requires --text-pair-jsonl, --gui-action-jsonl, or --recording-session-dir" in str(exc)
  else:
    raise AssertionError("dataset-inspect should require a dataset JSONL")


def test_qwen_dataset_inspect_prints_packing_summary(tmp_path, capsys):
  dataset_path = tmp_path / "samples.jsonl"
  dataset_path.write_text(
    '{"context_ids":[1,2],"target_ids":[10,11,12]}\n'
    '{"context_ids":[3],"target_ids":[20,21]}\n',
    encoding="utf-8",
  )
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "dataset-inspect",
      "--text-pair-jsonl",
      str(dataset_path),
      "--max-context-tokens",
      "8",
      "--max-target-loss-tokens",
      "2",
      "--micro-batch-size",
      "1",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_backend_mode=dataset-inspect" in output
  assert "qwen_dataset_records=2" in output
  assert "qwen_dataset_target_chunks=3" in output
  assert "qwen_dataset_first_batch_input_shape=(1, 4)" in output
  assert "qwen_dataset_first_batch_target_chunk_starts=(0,)" in output
  assert "qwen_dataset_inspect=ok" in output


def test_qwen_dataset_inspect_accepts_gui_action_jsonl(tmp_path, capsys):
  dataset_path = tmp_path / "gui_actions.jsonl"
  _write_gui_action_dataset(dataset_path)
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "dataset-inspect",
      "--gui-action-jsonl",
      str(dataset_path),
      "--max-context-tokens",
      "64",
      "--max-target-loss-tokens",
      "8",
      "--micro-batch-size",
      "1",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_dataset_source=gui-action-jsonl" in output
  assert "qwen_dataset_records=1" in output
  assert "qwen_dataset_target_chunks=1" in output
  assert "qwen_dataset_first_batch_history_shape=(1, 1, 12, 2, 4)" in output
  assert "qwen_dataset_first_batch_frame_indices=((0,),)" in output
  assert "qwen_dataset_first_batch_dt_buckets=((4,),)" in output
  assert "qwen_dataset_inspect=ok" in output


def test_qwen_dataset_inspect_accepts_recording_session_dir(tmp_path, capsys):
  session_dir = _write_recording_session_dataset(tmp_path / "session")
  args = build_arg_parser().parse_args(
    [
      "--backend",
      "qwen",
      "--qwen-mode",
      "dataset-inspect",
      "--recording-session-dir",
      str(session_dir),
      "--max-context-tokens",
      "64",
      "--max-target-loss-tokens",
      "8",
      "--micro-batch-size",
      "1",
      "--device",
      "cpu",
    ]
  )
  config = config_from_args(args)

  result = cli._run_qwen_backend(args, config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_dataset_source=recording-session" in output
  assert "qwen_dataset_records=2" in output
  assert "qwen_dataset_first_batch_pixel_values_shape=(4, 1536)" in output
  assert "qwen_dataset_first_batch_image_grid_thw=((1, 2, 2),)" in output
  assert "qwen_dataset_first_batch_mm_image_tokens=1" in output
  assert "qwen_dataset_inspect=ok" in output


def _write_gui_action_dataset(path: Path) -> None:
  clip_dir = path.parent / "frames"
  clip_dir.mkdir(parents=True, exist_ok=True)
  np.save(clip_dir / "frame_0000.npy", np.zeros((12, 2, 4), dtype=np.uint8))
  action = [
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
    gui_token_id(19),
    gui_token_id(21),
    gui_token_id(28),
    gui_token_id(12),
  ]
  path.write_text(
    json.dumps(
      {
        "task_ids": [101, 102],
        "visual_memory": [{"dt_ms": 50, "frame_index": 0, "path": "frames/frame_0000.npy"}],
        "action_history_ids": [],
        "target_action_ids": action,
      }
    )
    + "\n",
    encoding="utf-8",
  )


def _write_recording_session_dataset(session_dir: Path) -> Path:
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
      input_snapshot=GuiInputSnapshot(timestamp_s=0.13, cursor_x=18, cursor_y=24, keys_down=("gui_key_000",)),
      timestamp_ms=130,
    )
    writer.write_step(frame, input_snapshot=GuiInputSnapshot(timestamp_s=0.26, cursor_x=20, cursor_y=25), timestamp_ms=260)
  return session_dir


@dataclass
class FakeStats:
  window_index: int
  layer_indices: tuple[int, ...]
  tensor_count: int = 1
  total_params: int = 4
  load_seconds: float = 0.0
  materialize_seconds: float = 0.0
  evict_seconds: float = 0.0


@dataclass
class FakePlan:
  total_bytes: int = 8


@dataclass
class FakeActive:
  stats: FakeStats
  plan: FakePlan


class FakeManager:
  def __init__(self):
    self.materialized = []
    self.evicted = []
    self.closed = False
    self._active = None

  @property
  def active(self):
    return self._active

  def materialize_window(self, window_index):
    self.materialized.append(window_index)
    self._active = FakeStats(window_index=window_index, layer_indices=(window_index,))
    return FakeActive(stats=self._active, plan=FakePlan())

  def evict_active(self):
    if self._active is None:
      return None
    stats = FakeStats(
      window_index=self._active.window_index,
      layer_indices=self._active.layer_indices,
      evict_seconds=0.0,
    )
    self.evicted.append(stats.window_index)
    self._active = None
    return stats

  def close(self):
    self.closed = True


@dataclass
class FakeNonBackboneStats:
  tensor_count: int = 3
  materialized_params: int = 12
  padded_tensor_count: int = 2
  skipped_tensor_count: int = 1


@dataclass
class FakeNonBackbone:
  stats: FakeNonBackboneStats = field(default_factory=FakeNonBackboneStats)


@dataclass
class FakeLayerwiseOutput:
  logits: object = field(default_factory=lambda: FakeLogits())


class FakeLogits:
  shape = (1, 1, 8)


@dataclass
class FakeLoadStats:
  materialized_params: int = 10


@dataclass
class FakeResidentStats:
  total_params: int = 20


@dataclass
class FakeQwenTrainResidencyResult:
  train_window_index: int = 1
  transient_window_index: int = 2
  active_windows_after_materialize: tuple[int, ...] = (1, 2)
  active_windows_after_transient_evict: tuple[int, ...] = (1,)
  trainable_parameter_tensors: int = 6
  trainable_parameter_count: int = 123
  estimated_gradient_gb: float = 0.1
  estimated_adamw_state_gb: float = 0.2
  non_backbone: FakeLoadStats = field(default_factory=FakeLoadStats)
  train_window: FakeResidentStats = field(default_factory=FakeResidentStats)
  transient_window: FakeResidentStats = field(default_factory=FakeResidentStats)
  device: str = "cpu"
  cuda_peak_allocated_gb: float = 0.0
  cuda_allocated_after_close_gb: float = 0.0


@dataclass
class FakeGradientSlot:
  tensor_count: int = 4


@dataclass
class FakeCpuUpdate:
  updated_tensors: int = 4
  updated_params: int = 16
  step: int = 1


@dataclass
class FakeQwenSingleLayerBackwardResult:
  layer_index: int = 3
  layer_type: str = "full_attention"
  seq_len: int = 2
  loss: float = 0.5
  materialized_parameter_count: int = 32
  gradient_slot: FakeGradientSlot = field(default_factory=FakeGradientSlot)
  gradient_parameter_count: int = 16
  cpu_update: FakeCpuUpdate = field(default_factory=FakeCpuUpdate)
  cpu_optimizer_state_tensors: int = 8
  cpu_optimizer_state_gb: float = 0.1
  device: str = "cpu"
  cuda_peak_allocated_gb: float = 0.0
  cuda_allocated_after_close_gb: float = 0.0


@dataclass
class FakeQwenWindowBackwardResult:
  train_window_index: int = 1
  window_size: int = 2
  layer_indices: tuple[int, ...] = (2, 3)
  layer_types: tuple[str, ...] = ("linear_attention", "full_attention")
  seq_len: int = 2
  loss: float = 0.5
  materialized_parameter_count: int = 64
  gradient_slots: tuple[FakeGradientSlot, ...] = field(default_factory=lambda: (FakeGradientSlot(2), FakeGradientSlot(3)))
  gradient_parameter_count: int = 32
  cpu_update: FakeCpuUpdate = field(default_factory=FakeCpuUpdate)
  cpu_optimizer_state_tensors: int = 10
  cpu_optimizer_state_gb: float = 0.2
  resident_update_params: int = 0
  resident_optimizer_state_tensors: int = 0
  resident_optimizer_state_numel: int = 0
  qat_materialized_tensors: int = 0
  qat_materialized_params: int = 0
  device: str = "cpu"
  cuda_peak_allocated_gb: float = 0.0
  cuda_allocated_after_close_gb: float = 0.0


@dataclass
class FakeQwenTrainStepResult:
  train_window_index: int = 17
  window_size: int = 2
  layer_indices: tuple[int, ...] = (34, 35)
  layer_types: tuple[str, ...] = ("linear_attention", "full_attention")
  prefix_window_count: int = 17
  suffix_window_count: int = 2
  seq_len: int = 2
  loss: float = 0.5
  non_backbone: FakeLoadStats = field(default_factory=FakeLoadStats)
  train_window: FakeResidentStats = field(default_factory=FakeResidentStats)
  gradient_slots: tuple[FakeGradientSlot, ...] = field(default_factory=lambda: (FakeGradientSlot(2), FakeGradientSlot(3)))
  gradient_parameter_count: int = 32
  cpu_update: FakeCpuUpdate = field(default_factory=FakeCpuUpdate)
  cpu_optimizer_state_tensors: int = 10
  cpu_optimizer_state_gb: float = 0.2
  resident_update_params: int = 0
  resident_optimizer_state_tensors: int = 0
  resident_optimizer_state_numel: int = 0
  qat_materialized_tensors: int = 0
  qat_materialized_params: int = 0
  device: str = "cpu"
  cuda_peak_allocated_gb: float = 0.0
  cuda_allocated_after_close_gb: float = 0.0


@dataclass
class FakeQwenTrainLoopResult:
  train_window_index: int = 17
  window_size: int = 2
  layer_indices: tuple[int, ...] = (34, 35)
  layer_types: tuple[str, ...] = ("linear_attention", "full_attention")
  prefix_window_count: int = 17
  suffix_window_count: int = 2
  start_step: int = 0
  end_step: int = 2
  seq_len: int = 2
  steps: int = 2
  losses: tuple[float, ...] = (0.5, 0.4)
  checkpoint_paths: tuple[str, ...] = ()
  metrics_path: str | None = None
  cpu_updates: tuple[FakeCpuUpdate, ...] = field(default_factory=lambda: (FakeCpuUpdate(step=1), FakeCpuUpdate(step=2)))
  non_backbone: FakeLoadStats = field(default_factory=FakeLoadStats)
  train_window: FakeResidentStats = field(default_factory=FakeResidentStats)
  gradient_slots_per_step: tuple[tuple[FakeGradientSlot, ...], ...] = field(
    default_factory=lambda: ((FakeGradientSlot(2), FakeGradientSlot(3)), (FakeGradientSlot(2), FakeGradientSlot(3)))
  )
  gradient_parameter_count: int = 32
  cpu_optimizer_state_tensors: int = 10
  cpu_optimizer_state_gb: float = 0.2
  resident_update_params: int = 0
  resident_optimizer_state_tensors: int = 0
  resident_optimizer_state_numel: int = 0
  qat_materialized_tensors: int = 0
  qat_materialized_params: int = 0
  device: str = "cpu"
  cuda_peak_allocated_gb: float = 0.0
  cuda_allocated_after_close_gb: float = 0.0


@dataclass
class FakeQwenTrainScheduleResult:
  start_window_index: int = 4
  window_count: int = 2
  steps_per_window: int = 3
  window_indices: tuple[int, ...] = (4, 5)
  skipped_window_indices: tuple[int, ...] = ()
  resumed_checkpoint_paths: tuple[str, ...] = ()
  metrics_path: str | None = None
  checkpoint_paths: tuple[str, ...] = ()
  losses_by_window: tuple[tuple[float, ...], ...] = ((0.5, 0.4, 0.3), (0.6, 0.5, 0.4))
  cuda_peak_allocated_gb: float = 0.0


@dataclass
class FakeQwenSchedulePlanItem:
  window_index: int
  layer_indices: tuple[int, ...]
  action: str
  checkpoint_path: Path | None
  checkpoint_step: int
  remaining_steps: int
  layer_types: tuple[str, ...] = ("linear_attention", "full_attention")


@dataclass
class FakeQwenScheduleResumePlan:
  start_window_index: int = 4
  window_count: int = 2
  steps_per_window: int = 3
  items: tuple[FakeQwenSchedulePlanItem, ...] = field(
    default_factory=lambda: (
      FakeQwenSchedulePlanItem(
        window_index=4,
        layer_indices=(8, 9),
        action="skip_completed",
        checkpoint_path=Path("completed.pt"),
        checkpoint_step=3,
        remaining_steps=0,
      ),
      FakeQwenSchedulePlanItem(
        window_index=5,
        layer_indices=(10, 11),
        action="resume",
        checkpoint_path=Path("partial.pt"),
        checkpoint_step=1,
        remaining_steps=2,
      ),
    )
  )

  @property
  def window_indices(self) -> tuple[int, ...]:
    return tuple(item.window_index for item in self.items)

  @property
  def skipped_window_indices(self) -> tuple[int, ...]:
    return tuple(item.window_index for item in self.items if item.action == "skip_completed")

  @property
  def resumed_checkpoint_paths(self) -> tuple[Path, ...]:
    return tuple(item.checkpoint_path for item in self.items if item.checkpoint_path is not None and item.action == "resume")


class FakeFullQwenStoreRoot(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.qwen = torch.nn.Module()
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = torch.nn.Module()
    self.qwen.model.language_model.embed_tokens = torch.nn.Embedding(4, 2)
    self.qwen.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
    self.qwen.model.visual = torch.nn.Linear(2, 2, bias=False)
    self.qwen.lm_head = torch.nn.Linear(2, 4, bias=False)


class FakeTokenizer:
  def __len__(self) -> int:
    return 252926


@dataclass
class FakeLayerwiseWindowState:
  step: int = 3
  losses: list[float] = field(default_factory=lambda: [3.0, 2.0, 1.0])
  train_window_indices: list[int] = field(default_factory=lambda: [2, 2, 2])
  trainable_parameter_names: tuple[str, ...] = ("layer.2.weight",)
  gradient_parameter_names: tuple[str, ...] = ("layer.2.weight",)
  cpu_optimizer_updates: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass
class FakeLayerwiseWindowResult:
  state: FakeLayerwiseWindowState = field(default_factory=FakeLayerwiseWindowState)
  checkpoint_path: str = "fake.pt"
