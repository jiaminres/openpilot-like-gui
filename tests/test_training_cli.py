import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest
from torch import nn

import guipilot.training.cli as cli
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (
  RESIDENT_OPTIMIZER_INDEX_FILENAME,
  load_named_tensor_state_hf_folder,
  save_parameter_store_hf_folder,
)
from guipilot.training.cli import build_arg_parser, config_from_args
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors


def test_training_cli_defaults_match_confirmed_plan():
  args = build_arg_parser().parse_args(["--dry-run"])
  config = config_from_args(args)

  assert config.schedule.resident_bucket_slots == 2
  assert config.schedule.checkpoint_recompute_layers == 4
  assert config.schedule.gradient_accumulation_steps == 1
  assert config.sequence.max_context_tokens == 32_768
  assert config.sequence.max_target_loss_tokens == 1_024
  assert config.sequence.micro_batch_size == 1
  assert config.max_resident_parameter_gb == 0.0
  assert config.pinned_frozen_parameter_gb == 60.0
  assert config.metrics_jsonl is None
  assert config.debug_profile is False
  assert config.profile_steps == 3
  assert config.full_save_interval_steps == 100
  assert config.qat_routed_experts is False
  assert config.session_dirs == ()
  assert config.supervision_policy == cli.SUPERVISION_POLICY_ALL
  assert config.history_turn_sample_ratio == 1.0


def test_training_logging_uses_chinese_level_and_message(capsys):
  cli._configure_training_logging(debug=True)

  cli.LOG.debug("训练计时测试")

  assert "| 调试 | 训练计时测试" in capsys.readouterr().out


def test_training_cli_requires_session_dir_for_production_train():
  args = build_arg_parser().parse_args([])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "production training requires one or more --session-dir" in str(exc)
  else:
    raise AssertionError("config_from_args should require session-dir outside dry-run")


def test_training_cli_rejects_manifest_file_model_path(tmp_path):
  manifest_path = tmp_path / "guipilot_production_manifest.json"
  args = build_arg_parser().parse_args(["--dry-run", "--model-path", str(manifest_path)])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "model-path must be a model or production artifact directory" in str(exc)
  else:
    raise AssertionError("config_from_args should reject manifest file model-path")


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


def test_training_cli_profile_args_set_runtime_config():
  args = build_arg_parser().parse_args(["--dry-run", "--debug-profile", "--profile-steps", "2"])

  config = config_from_args(args)

  assert config.debug_profile is True
  assert config.profile_steps == 2


def test_training_cli_rejects_invalid_history_turn_sample_ratio():
  args = build_arg_parser().parse_args(["--dry-run", "--history-turn-sample-ratio", "1.5"])

  try:
    config_from_args(args)
  except ValueError as exc:
    assert "history-turn-sample-ratio must be in [0, 1]" in str(exc)
  else:
    raise AssertionError("config_from_args should reject invalid history turn sample ratio")


def test_training_cli_requires_checkpoint_interval_at_gradient_boundary():
  args = build_arg_parser().parse_args(
    [
      "--dry-run",
      "--gradient-accumulation-steps",
      "4",
      "--full-save-interval-steps",
      "10",
    ]
  )

  with pytest.raises(ValueError, match="must be divisible"):
    config_from_args(args)


def test_resolve_production_resume_artifact_uses_manifest_presence(tmp_path):
  base_model_dir = tmp_path / "base-model"
  base_model_dir.mkdir()

  assert cli._resolve_production_resume_artifact(base_model_dir) is None

  artifact_dir = tmp_path / "artifact"
  store = CpuMasterParameterStore.from_model(nn.Linear(2, 2), dtype=torch.float32)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store)

  cli.save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  metadata = cli._resolve_production_resume_artifact(artifact_dir)

  assert metadata is not None
  assert metadata.artifact_dir == artifact_dir
  assert metadata.completed_epochs == 1


def test_resolve_production_resume_artifact_rejects_unverified_manifest(tmp_path):
  artifact_dir = tmp_path / "artifact"
  artifact_dir.mkdir()
  weight_file = artifact_dir / "model.safetensors.index.json"
  weight_file.write_text("{}", encoding="utf-8")

  cli.save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    weight_files=[weight_file],
    full_weight_coverage=False,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  try:
    cli._resolve_production_resume_artifact(artifact_dir)
  except RuntimeError as exc:
    assert "manifest is not verified" in str(exc)
  else:
    raise AssertionError("unverified training manifest should not silently start from zero")


def test_training_cli_configures_max_resident_parameter_budget():
  args = build_arg_parser().parse_args(
    [
      "--max-resident-parameter-gb",
      "12.5",
      "--pinned-frozen-parameter-gb",
      "48",
      "--dry-run",
    ]
  )
  config = config_from_args(args)

  assert config.max_resident_parameter_gb == 12.5
  assert config.pinned_frozen_parameter_gb == 48.0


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


def test_production_train_resolves_cuda_before_training(monkeypatch):
  monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)

  try:
    cli._resolve_device("cuda")
  except RuntimeError as exc:
    assert "CPU-only torch" in str(exc)
  else:
    raise AssertionError("CUDA requests must fail before training starts")


def test_qwen_production_session_train_uses_shared_master_store(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "2",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = fake_resume_artifact(
    output_dir / "epoch-000001",
    config=config,
    completed_epochs=1,
    current_epoch_step=0,
    epoch_steps=3,
  )
  captured = {}

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda root: fake_artifact)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(("a", "b", "c")),
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert "backbone_weight_path" not in captured
  assert captured["epoch_steps"] == 3
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 0
  assert captured["metrics_total_target_steps"] == 6
  assert captured["on_epoch_complete"] is None
  assert callable(captured["on_fixed_step_complete"])
  assert captured["fixed_step_save_interval_steps"] == 100
  assert "start_window_index" not in captured
  assert "resident_training_state" not in captured
  assert captured["continuous_cache_block_size_tokens"] == 128
  assert captured["total_steps"] == 3
  assert "qwen_production_resume_completed_epochs=1" in output
  assert "qwen_production_resume_epoch_step=0" in output
  assert "qwen_production_continuous_cache_block_size_tokens=128" in output


def test_qwen_production_session_train_passes_resident_parameter_limit(monkeypatch, tmp_path):
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(tmp_path / "session"),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "1",
    ]
  )
  config = config_from_args(args)

  captured = {}

  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(("a",)),
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  assert result == 0
  assert "backbone_weight_path" not in captured
  assert captured["max_resident_parameter_bytes"] == 4 * 1024**3
  assert captured["pinned_frozen_parameter_bytes"] == 60 * 1024**3


def test_qwen_production_session_train_resumes_from_current_epoch_step(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = fake_resume_artifact(
    output_dir / "step-000000014",
    config=config,
    completed_epochs=1,
    current_epoch_step=2,
    epoch_steps=12,
  )

  fake_cycler = FakeSessionCycler(range(12))
  captured = {}

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda root: fake_artifact)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(cli, "build_session_training_cycler", lambda *args, **kwargs: fake_cycler)

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  assert result == 0
  assert captured["epoch_steps"] == 12
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 2
  assert captured["initial_reusable_prefix_state"] is None
  assert captured["total_steps"] == 22
  assert fake_cycler.seek_calls == [2]


def test_qwen_production_session_train_noops_when_target_epoch_already_complete(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = fake_resume_artifact(
    output_dir / "epoch-000002",
    config=config,
    completed_epochs=2,
    current_epoch_step=0,
    epoch_steps=12,
  )

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda root: fake_artifact)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(range(12)),
  )
  monkeypatch.setattr(
    cli,
    "train_qwen_lora_resident_schedule",
    lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("train should not start")),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert "qwen_production_resume_completed_epochs=2" in output
  assert "qwen_production_target_epochs=1" in output
  assert "qwen_production_already_complete=True,completed_epochs:2,target_epochs:1" in output
  assert "qwen_production_session_train=noop" in output


def test_qwen_production_session_train_rejects_changed_epoch_batch_plan(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "0",
    ]
  )
  config = config_from_args(args)
  fake_artifact = fake_resume_artifact(
    output_dir / "step-000000010",
    config=config,
    completed_epochs=1,
    current_epoch_step=0,
    epoch_steps=10,
  )

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda root: fake_artifact)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(range(5)),
  )

  monkeypatch.setattr(
    cli,
    "train_qwen_lora_resident_schedule",
    lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("mismatched resume must not train")),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  with pytest.raises(RuntimeError, match="does not match current training plan"):
    cli._run_qwen_production_session_train_locked(config)


def test_qwen_production_session_train_replays_prefix_for_mid_epoch_resume(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "3",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "1",
    ]
  )
  config = config_from_args(args)
  fake_artifact = fake_resume_artifact(
    output_dir / "step-000000014",
    config=config,
    completed_epochs=1,
    current_epoch_step=2,
    epoch_steps=12,
  )

  monkeypatch.setattr(cli, "_resolve_production_resume_artifact", lambda root: fake_artifact)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  fake_cycler = FakeSessionCycler(range(12))
  captured = {}
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: fake_cycler,
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)

  assert cli._run_qwen_production_session_train_locked(config) == 0
  assert captured["initial_reusable_prefix_state"] is None
  assert fake_cycler.seek_calls == [2]


def test_qwen_production_session_train_passes_micro_batch_size(monkeypatch, tmp_path):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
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
      "--max-resident-parameter-gb",
      "4",
    ]
  )
  config = config_from_args(args)
  captured = {}

  assert config.sequence.micro_batch_size == 2

  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())

  def fake_cycler(*args, **kwargs):
    captured["cycler_kwargs"] = kwargs
    return FakeSessionCycler(range(5), epoch_step_count=3)

  def fake_train(*args, **kwargs):
    captured["train_kwargs"] = kwargs
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "build_session_training_cycler", fake_cycler)
  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  assert result == 0
  assert captured["cycler_kwargs"]["micro_batch_size"] == 2
  assert captured["train_kwargs"]["epoch_steps"] == 3
  assert captured["train_kwargs"]["total_steps"] == 3
  assert captured["train_kwargs"]["metrics_total_target_steps"] == 3


def test_qwen_production_session_train_omits_static_resource_profile(monkeypatch, tmp_path, capsys):
  session_dir = tmp_path / "session"
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(session_dir),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--max-steps",
      "1",
    ]
  )
  config = config_from_args(args)
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(("a",)),
  )
  monkeypatch.setattr(
    cli,
    "train_qwen_lora_resident_schedule",
    lambda *args, **kwargs: FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"]),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert "pinned_memory_budget_resolved=" not in output
  assert "pinned_transfer_buffers_accounted=" not in output
  assert "pinned_host_param_budget=" not in output
  assert "cpu_ram_estimated=" not in output
  assert "pinned_ram_allocated=" not in output
  assert "vram_estimated=" not in output


def test_qwen_production_session_train_does_not_save_epoch_artifact(monkeypatch, tmp_path, capsys):
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(tmp_path / "session"),
      "--target-epochs",
      "1",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
    ]
  )
  config = config_from_args(args)
  saved = []

  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: FakeTokenizer())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(("a", "b")),
  )

  def fake_train(*args, **kwargs):
    assert kwargs["on_epoch_complete"] is None
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  def fake_save(**kwargs):
    saved.append(kwargs)
    return SimpleNamespace(artifact_dir=output_dir / "production-000001", verified=True)

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)
  monkeypatch.setattr(cli, "_save_production_session_artifact", fake_save)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert saved == []
  assert "qwen_production_saved_artifacts=" in output
  assert "qwen_production_saved_artifacts_verified=[]" in output


def test_qwen_production_session_train_fixed_step_callback_saves_step_artifact(monkeypatch, tmp_path, capsys):
  output_dir = tmp_path / "out"
  args = build_arg_parser().parse_args(
    [
      "--session-dir",
      str(tmp_path / "session"),
      "--target-epochs",
      "2",
      "--output-dir",
      str(output_dir),
      "--device",
      "cpu",
      "--max-resident-parameter-gb",
      "4",
      "--full-save-interval-steps",
      "10",
    ]
  )
  config = config_from_args(args)
  saved = []
  pruned = []

  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: FakeTokenizer())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(range(20)),
  )

  def fake_train(*args, **kwargs):
    kwargs["on_fixed_step_complete"](
      0,
      10,
      10,
      "runtime-backbone-store",
      "runtime-passthrough-store",
      "runtime-resident-store",
      "runtime-resident-optimizer",
    )
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  def fake_save(**kwargs):
    saved.append(kwargs)
    return SimpleNamespace(artifact_dir=output_dir / "step-000000010", verified=True)

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", fake_train)
  monkeypatch.setattr(cli, "_save_production_session_artifact", fake_save)
  monkeypatch.setattr(cli, "prune_previous_verified_step_checkpoints", lambda output_dir, *, keep: pruned.append((output_dir, keep)) or ())

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli._run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert saved[0]["artifact_type"] == cli.FULL_STEP_CHECKPOINT
  assert saved[0]["completed_epochs"] == 0
  assert saved[0]["current_epoch_step"] == 10
  assert saved[0]["global_step"] == 10
  assert saved[0]["epoch_steps"] == 20
  assert saved[0]["backbone_store"] == "runtime-backbone-store"
  assert saved[0]["frozen_passthrough_store"] == "runtime-passthrough-store"
  assert saved[0]["resident_store"] == "runtime-resident-store"
  assert saved[0]["resident_optimizer"] == "runtime-resident-optimizer"
  assert pruned and pruned[0][0] == output_dir
  assert "qwen_production_fixed_step_artifact=started,epoch:0,epoch_step:10,step:10" in output
  assert "qwen_production_fixed_step_artifact=finished,epoch:0,epoch_step:10,step:10" in output


def test_save_production_session_artifact_writes_verified_full_files(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  backbone_store = full_store.subset(name for name in full_store.names if ".layers." in name)
  resident_store = full_store.subset(name for name in full_store.names if ".layers." not in name)
  passthrough_model = nn.Module()
  passthrough_model.qwen = nn.Module()
  passthrough_model.qwen.mtp = nn.Linear(2, 2, bias=False)
  passthrough_store = CpuMasterParameterStore.from_model(passthrough_model, dtype=torch.float32)
  base_model_dir = tmp_path / "base"
  base_model_dir.mkdir()
  (base_model_dir / "config.json").write_text(
    json.dumps({"vocab_size": 8, "text_config": {"vocab_size": 8}, "model_type": "qwen3_5_moe"}),
    encoding="utf-8",
  )
  visual_name = "qwen.model.visual.weight"
  before = resident_store.tensor(visual_name).clone()
  fake_manifest = SimpleNamespace(
    names=(
      *tuple(name.removeprefix("qwen.") for name in full_store.names if name.startswith("qwen.")),
      "mtp.weight",
    ),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli._save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    model_path=base_model_dir,
    backbone_store=backbone_store,
    frozen_passthrough_store=passthrough_store,
    resident_store=resident_store,
    resident_optimizer=FakeCheckpointOptimizer(),
    tokenizer=FakeTokenizer(),
    config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
    dataset_fingerprint="test-dataset",
  )

  assert metadata.verified is True
  assert metadata.artifact_type == cli.FULL_EPOCH_CHECKPOINT
  assert (metadata.artifact_dir / "model.safetensors.index.json").exists()
  exported_config = json.loads((metadata.artifact_dir / "config.json").read_text(encoding="utf-8"))
  assert exported_config["vocab_size"] == cli.FINAL_VOCAB_SIZE
  assert exported_config["text_config"]["vocab_size"] == cli.FINAL_VOCAB_SIZE
  assert not (metadata.artifact_dir / "qwen_model.safetensors").exists()
  assert not (metadata.artifact_dir / "gui_resident_modules.safetensors").exists()
  assert (metadata.artifact_dir / RESIDENT_OPTIMIZER_INDEX_FILENAME).exists()
  assert (metadata.artifact_dir / "tokenizer_config.json").exists()
  restored = load_cpu_master_store_from_safetensors(
    build_safetensors_manifest(metadata.artifact_dir),
    names=("model.visual.weight",),
    dtype=torch.float32,
  )
  assert torch.allclose(before, restored.tensor(visual_name))
  exported_index = json.loads(
    (metadata.artifact_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
  )
  assert "mtp.weight" in exported_index["weight_map"]


def test_save_production_step_artifact_writes_optimizer_state_without_kv_cache(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  backbone_store = full_store.subset(name for name in full_store.names if ".layers." in name)
  resident_store = full_store.subset(name for name in full_store.names if ".layers." not in name)
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in full_store.names if name.startswith("qwen.")),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli._save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_STEP_CHECKPOINT,
    completed_epochs=0,
    current_epoch_step=10,
    global_step=10,
    epoch_steps=20,
    target_epochs=2,
    model_path=tmp_path / "base",
    backbone_store=backbone_store,
    resident_store=resident_store,
    resident_optimizer=FakeCheckpointOptimizer(),
    tokenizer=FakeTokenizer(),
    config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
    dataset_fingerprint="test-dataset",
  )

  optimizer_index = metadata.artifact_dir / RESIDENT_OPTIMIZER_INDEX_FILENAME
  assert metadata.verified is True
  assert optimizer_index.exists()
  assert "continuous_cache_state" not in metadata.training_state
  assert not (metadata.artifact_dir / "qwen_continuous_cache_state.safetensors").exists()
  targets = {
    "exp_avg.test": torch.empty((2,), dtype=torch.float32),
    "exp_avg_sq.test": torch.empty((2,), dtype=torch.float32),
  }
  optimizer_metadata = load_named_tensor_state_hf_folder(
    metadata.artifact_dir,
    targets,
    index_filename=RESIDENT_OPTIMIZER_INDEX_FILENAME,
  )
  assert int(optimizer_metadata["optimizer_step"]) == 7
  assert torch.equal(targets["exp_avg.test"], torch.zeros((2,), dtype=torch.float32))
  assert torch.equal(targets["exp_avg_sq.test"], torch.ones((2,), dtype=torch.float32))


def test_save_production_session_artifact_requires_non_layer_qwen_weights(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  layer_only_names = [name for name in full_store.names if ".layers." in name]
  layer_only_store = full_store.subset(layer_only_names)
  gui_only_store = full_store.subset(name for name in full_store.names if name.startswith("memory_"))
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in full_store.names if name.startswith("qwen.")),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  with pytest.raises(RuntimeError, match="Production checkpoint verification failed"):
    cli._save_production_session_artifact(
      output_dir=tmp_path,
      artifact_type=cli.FULL_EPOCH_CHECKPOINT,
      completed_epochs=1,
      target_epochs=2,
      model_path=tmp_path / "base",
      backbone_store=layer_only_store,
      resident_store=gui_only_store,
      resident_optimizer=FakeCheckpointOptimizer(),
      tokenizer=FakeTokenizer(),
      config=config_from_args(build_arg_parser().parse_args(["--dry-run"])),
      dataset_fingerprint="test-dataset",
    )

  # 校验失败的目录只保留在隐藏 staging，不会占用正式 checkpoint 名称。
  assert not (tmp_path / "epoch-000001").exists()
  payload = json.loads(
    (tmp_path / ".epoch-000001.incomplete" / "guipilot_production_manifest.json").read_text(encoding="utf-8")
  )
  assert payload["full_weight_coverage"] is False
  assert payload["verified"] is False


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
class FakeLoadStats:
  materialized_params: int = 10


@dataclass
class FakeResidentStats:
  total_params: int = 20


@dataclass
class FakeQwenLoraResidentScheduleResult:
  metrics_path: str | None = None
  checkpoint_paths: tuple[str, ...] = ()
  losses: tuple[float, ...] = (0.5, 0.4, 0.3, 0.6, 0.5, 0.4)
  cuda_peak_allocated_gb: float = 0.0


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
    self.memory_encoder = torch.nn.Linear(2, 2, bias=False)
    self.memory_bridge = torch.nn.Linear(2, 2, bias=False)


class FakeTokenizer:
  def __len__(self) -> int:
    return 252926

  def save_pretrained(self, model_dir: str) -> tuple[str, ...]:
    path = Path(model_dir) / "tokenizer_config.json"
    path.write_text(json.dumps({"tokenizer_class": "FakeTokenizer"}), encoding="utf-8")
    return (str(path),)


class FakeSessionCycler:
  def __init__(self, samples, *, epoch_step_count: int | None = None) -> None:
    self.samples = tuple(samples)
    self.epoch_step_count = len(self.samples) if epoch_step_count is None else int(epoch_step_count)
    self.dataset_fingerprint = "fake-session-dataset-v1"
    self.seek_calls: list[int] = []

  def seek_epoch_step(self, epoch_step: int) -> None:
    self.seek_calls.append(int(epoch_step))


def fake_resume_artifact(
  artifact_dir: Path,
  *,
  config,
  completed_epochs: int,
  current_epoch_step: int,
  epoch_steps: int,
):
  global_step = int(completed_epochs) * int(epoch_steps) + int(current_epoch_step)
  return SimpleNamespace(
    artifact_dir=artifact_dir,
    completed_epochs=int(completed_epochs),
    global_step=global_step,
    weight_files=(artifact_dir / "model.safetensors.index.json",),
    training_state={
      "current_epoch_step": int(current_epoch_step),
      "global_step": global_step,
      "dataset_fingerprint": "fake-session-dataset-v1",
      "epoch_steps_at_save": int(epoch_steps),
      "micro_batch_size": int(config.sequence.micro_batch_size),
      "max_context_tokens": int(config.sequence.max_context_tokens),
      "lora_rank": int(config.lora_rank),
      "supervision_policy": str(config.supervision_policy),
      "history_turn_sample_ratio": float(config.history_turn_sample_ratio),
      "gradient_accumulation_steps": int(config.schedule.gradient_accumulation_steps),
    },
  )


class FakeCheckpointOptimizer:
  checkpoint_step = 7

  def checkpoint_state_tensor_views(self) -> dict[str, torch.Tensor]:
    return {
      "exp_avg.test": torch.zeros((2,), dtype=torch.float32),
      "exp_avg_sq.test": torch.ones((2,), dtype=torch.float32),
    }
