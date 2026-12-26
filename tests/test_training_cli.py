import inspect
import json
from dataclasses import dataclass, field, replace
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
from guipilot.training.cli import build_arg_parser as production_arg_parser, config_from_args
from guipilot.action_representation import GUI_TOKENS_V1
from guipilot.sample_contract import current_sample_contract
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.context_resume import HISTORY_PREFIX
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors


_REAL_TRAIN_SCHEDULE = cli.train_qwen_lora_resident_schedule


def build_arg_parser():
  # The fixtures in this module explicitly simulate the previous expanded-row
  # checkpoint contract. Native production coverage lives in dedicated tests.
  parser = production_arg_parser()
  parser.set_defaults(action_representation=GUI_TOKENS_V1)
  return parser


@pytest.fixture(autouse=True)
def isolated_default_output(monkeypatch, tmp_path):
  # CLI defaults tests must not inspect the user's real training checkpoints.
  monkeypatch.setattr(cli, "TRAINING_DEFAULTS", replace(cli.TRAINING_DEFAULTS, output_dir=tmp_path / "default"))


@pytest.fixture(autouse=True)
def restore_training_logger_after_cli_test():
  """CLI tests must not disable caplog propagation in later test modules."""
  previous_handlers = tuple(cli.LOG.handlers)
  previous_level, previous_propagate, previous_disabled = cli.LOG.level, cli.LOG.propagate, cli.LOG.disabled
  try:
    yield
  finally:
    for handler in tuple(cli.LOG.handlers):
      if handler not in previous_handlers:
        cli.LOG.removeHandler(handler)
        handler.close()
    cli.LOG.handlers[:] = previous_handlers
    cli.LOG.setLevel(previous_level)
    cli.LOG.propagate, cli.LOG.disabled = previous_propagate, previous_disabled


def checked_schedule_mock(callback):
  """Keep lightweight entrypoint tests bound to the real production API."""
  def checked(*args, **kwargs):
    inspect.signature(_REAL_TRAIN_SCHEDULE).bind(*args, **kwargs)
    return callback(*args, **kwargs)
  return checked


def test_training_cli_defaults_match_confirmed_plan():
  args = build_arg_parser().parse_args(["--dry-run"])
  config = config_from_args(args)

  assert config.schedule.resident_bucket_slots == 1
  assert config.schedule.checkpoint_recompute_layers == cli.TRAINING_DEFAULTS.max_resident_layers
  assert config.schedule.gradient_accumulation_steps == 10
  assert config.lora_recipe.attention_rank == config.lora_recipe.dense_mlp_rank == 128
  assert config.sequence.max_context_tokens == 32_768
  assert config.sequence.max_target_loss_tokens == 1_024
  assert config.sequence.micro_batch_size == 8
  assert config.max_resident_layers == cli.TRAINING_DEFAULTS.max_resident_layers
  assert config.pinned_frozen_parameter_gb == 60.0
  assert config.metrics_jsonl is None
  assert config.debug_profile is False
  assert config.profile_steps == 3
  assert config.full_save_interval_steps == 0
  assert config.full_save_interval_windows == 24
  assert config.qat_routed_experts is False
  assert config.session_dirs == ()
  assert not hasattr(config, "supervision_policy")
  assert not hasattr(config, "history_turn_sample_ratio")
  assert not hasattr(config, "continuous_cache_block_size_tokens")


def test_permissive_training_mock_is_checked_against_real_production_signature(tmp_path):
  calls = []
  wrapped = checked_schedule_mock(lambda **kwargs: calls.append(kwargs))
  kwargs = dict(schedule=cli.TrainingScheduleConfig(), total_steps=1,
                text_pair_cycler=object(), metrics_jsonl_path=tmp_path/'metrics.jsonl')
  wrapped(**kwargs)
  assert len(calls) == 1
  with pytest.raises(TypeError, match="continuous_cache_block_size_tokens"):
    wrapped(**kwargs, continuous_cache_block_size_tokens=128)
  assert len(calls) == 1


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
    assert "full-save-interval-steps must be a nonnegative integer" in str(exc)
  else:
    raise AssertionError("config_from_args should reject negative full-save interval")


@pytest.mark.parametrize("windows", [0, 5, 24])
def test_checkpoint_windows_are_independent_of_accumulation_width(windows):
  args = build_arg_parser().parse_args(["--dry-run", "--gradient-accumulation-steps", "7",
    "--full-save-interval-windows", str(windows)])
  config = config_from_args(args)
  assert config.full_save_interval_windows == windows and config.full_save_interval_steps == 0


def test_checkpoint_window_flag_rejects_negative_and_conflicting_legacy_values():
  parser = build_arg_parser()
  with pytest.raises(ValueError, match="full-save-interval-windows"):
    config_from_args(parser.parse_args(["--dry-run", "--full-save-interval-windows", "-1"]))
  with pytest.raises(SystemExit):
    parser.parse_args(["--full-save-interval-windows", "24", "--full-save-interval-steps", "36"])
  with pytest.raises(ValueError, match="must be divisible"):
    config_from_args(parser.parse_args(["--dry-run", "--full-save-interval-steps", "36"]))
  old = config_from_args(parser.parse_args([
    "--dry-run", "--gradient-accumulation-steps", "6", "--full-save-interval-steps", "36"]))
  assert old.full_save_interval_steps == 36 and old.full_save_interval_windows == 0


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


@pytest.mark.parametrize("retired", [["--history-turn-sample-ratio", "1.0"], ["--supervision-policy", "all"]])
def test_training_cli_rejects_retired_sampling_options(retired):
  with pytest.raises(SystemExit) as error:
    build_arg_parser().parse_args(["--dry-run", *retired])
  assert error.value.code == 2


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


def testresolve_production_resume_artifact_uses_manifest_presence(tmp_path):
  base_model_dir = tmp_path / "base-model"
  base_model_dir.mkdir()

  assert cli.resolve_production_resume_artifact(base_model_dir) is None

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

  metadata = cli.resolve_production_resume_artifact(artifact_dir)

  assert metadata is not None
  assert metadata.artifact_dir == artifact_dir
  assert metadata.completed_epochs == 1


def testresolve_production_resume_artifact_rejects_unverified_manifest(tmp_path):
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
    cli.resolve_production_resume_artifact(artifact_dir)
  except RuntimeError as exc:
    assert "manifest is not verified" in str(exc)
  else:
    raise AssertionError("unverified training manifest should not silently start from zero")


def test_training_cli_configures_one_resident_layer_limit():
  args = build_arg_parser().parse_args(
    [
      "--max-resident-layers",
      "6",
      "--pinned-frozen-parameter-gb",
      "48",
      "--dry-run",
    ]
  )
  config = config_from_args(args)

  assert config.max_resident_layers == 6
  assert config.schedule.checkpoint_recompute_layers == 6
  assert config.pinned_frozen_parameter_gb == 48.0


@pytest.mark.parametrize("old_option", [
  "--max-resident-parameter-gb", "--checkpoint-recompute-layers", "--continuous-cache-block-size-tokens",
])
def test_removed_production_residency_options_are_not_accepted(old_option):
  with pytest.raises(SystemExit):
    build_arg_parser().parse_args(["--dry-run", old_option, "4"])


@pytest.mark.parametrize("resident_layers", ["0", "-1"])
def test_cli_rejects_nonpositive_resident_layers(resident_layers):
  with pytest.raises(ValueError, match="max_resident_layers"):
    config_from_args(build_arg_parser().parse_args([
        "--dry-run", "--max-resident-layers", resident_layers]))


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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda root: fake_artifact)
  config = replace(config, model_path=fake_artifact.artifact_dir, training_operation="continue")
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(("a", "b", "c")),
  )

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

  output = capsys.readouterr().out
  assert result == 0
  assert "backbone_weight_path" not in captured
  assert captured["epoch_steps"] == 3
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 0
  assert captured["metrics_total_target_steps"] == 6
  assert captured["on_epoch_complete"] is None
  assert callable(captured["on_fixed_step_complete"])
  assert captured["fixed_step_save_interval_steps"] == 0
  assert captured["fixed_save_interval_windows"] == 24
  assert "start_window_index" not in captured
  assert "resident_training_state" not in captured
  assert "continuous_cache_block_size_tokens" not in captured
  assert captured["total_steps"] == 3
  assert "qwen_production_resume_completed_epochs=1" in output
  assert "qwen_production_resume_epoch_step=0" in output
  assert "qwen_production_continuous_cache_block_size_tokens" not in output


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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

  assert result == 0
  assert "backbone_weight_path" not in captured
  assert captured["schedule"].max_resident_layers == 4
  assert captured["schedule"].checkpoint_recompute_layers == 4
  assert "max_resident_parameter_bytes" not in captured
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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda root: fake_artifact)
  config = replace(config, model_path=fake_artifact.artifact_dir, training_operation="continue")
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(cli, "build_session_training_cycler", lambda *args, **kwargs: fake_cycler)

  def fake_train(*args, **kwargs):
    captured.update(kwargs)
    return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

  assert result == 0
  assert captured["epoch_steps"] == 12
  assert captured["initial_completed_epochs"] == 1
  assert captured["initial_epoch_step"] == 2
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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda root: fake_artifact)
  config = replace(config, model_path=fake_artifact.artifact_dir, training_operation="continue")
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(range(12)),
  )
  monkeypatch.setattr(
    cli,
    "train_qwen_lora_resident_schedule",
    checked_schedule_mock(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("train should not start"))),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda root: fake_artifact)
  config = replace(config, model_path=fake_artifact.artifact_dir, training_operation="continue")
  monkeypatch.setattr(cli, "load_qwen_tokenizer_for_gui", lambda model_path: object())
  monkeypatch.setattr(
    cli,
    "build_session_training_cycler",
    lambda *args, **kwargs: FakeSessionCycler(range(5)),
  )

  monkeypatch.setattr(
    cli,
    "train_qwen_lora_resident_schedule",
    checked_schedule_mock(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("mismatched resume must not train"))),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  with pytest.raises(RuntimeError, match="does not match current training plan"):
    cli.run_qwen_production_session_train_locked(config)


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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "resolve_production_resume_artifact", lambda root: fake_artifact)
  config = replace(config, model_path=fake_artifact.artifact_dir, training_operation="continue")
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

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))

  assert cli.run_qwen_production_session_train_locked(config) == 0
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
      "--max-resident-layers",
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
  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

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
      "--max-resident-layers",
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
    checked_schedule_mock(lambda *args, **kwargs: FakeQwenLoraResidentScheduleResult(metrics_path=kwargs["metrics_jsonl_path"])),
  )

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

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
      "--max-resident-layers",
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

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))
  monkeypatch.setattr(cli, "save_production_session_artifact", fake_save)

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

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
      "--max-resident-layers",
      "4",
      "--gradient-accumulation-steps",
      "1",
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
    kwargs["text_pair_cycler"].seek_sample_cursor(10)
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

  monkeypatch.setattr(cli, "train_qwen_lora_resident_schedule", checked_schedule_mock(fake_train))
  monkeypatch.setattr(cli, "save_production_session_artifact", fake_save)
  monkeypatch.setattr(cli, "prune_previous_verified_step_checkpoints", lambda output_dir, *, keep, **kwargs: pruned.append((output_dir, keep)) or ())

  cli._configure_training_logging(debug=config.debug_profile)
  result = cli.run_qwen_production_session_train_locked(config)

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


@pytest.mark.parametrize("history_seed", [None, {"format": "test-history-seed-provenance"}])
@pytest.mark.parametrize("seed_is_provenance", [False, True])
@pytest.mark.parametrize("replace_training_fragment", [False, True])
def testsave_production_session_artifact_writes_verified_full_files(
    monkeypatch, tmp_path, history_seed, seed_is_provenance, replace_training_fragment):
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
  base_config = {"vocab_size": 8, "text_config": {"vocab_size": 8}, "model_type": "qwen3_5_moe"}
  if history_seed is not None:
    if seed_is_provenance:
      base_config["guipilot_training"] = {"history_initialization_provenance": history_seed}
    else:
      base_config["guipilot_history_initialization"] = history_seed
  (base_model_dir / "config.json").write_text(
    json.dumps(base_config),
    encoding="utf-8",
  )
  source_config_bytes = (base_model_dir / "config.json").read_bytes()
  optimizer = FakeCheckpointOptimizer()
  if replace_training_fragment:
    # Production emits a completely new nested layout, not a deep merge of
    # source guipilot_training. Provenance must survive this replacement.
    optimizer.artifact_config_fragment = {"guipilot_training": {"version": 1, "new_layout_marker": True}}
  visual_name = "qwen.model.visual.weight"
  before = resident_store.tensor(visual_name).clone()
  fake_manifest = SimpleNamespace(
    names=(
      *tuple(name.removeprefix("qwen.") for name in full_store.names if name.startswith("qwen.")),
      "mtp.weight",
    ),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli.save_production_session_artifact(
    output_dir=tmp_path,
    artifact_type=cli.FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=2,
    model_path=base_model_dir,
    backbone_store=backbone_store,
    frozen_passthrough_store=passthrough_store,
    resident_store=resident_store,
    resident_optimizer=optimizer,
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
  assert "guipilot_history_initialization" not in exported_config
  assert exported_config["guipilot_training"].get("history_initialization_provenance") == history_seed
  assert (base_model_dir / "config.json").read_bytes() == source_config_bytes
  if replace_training_fragment:
    assert exported_config["guipilot_training"]["new_layout_marker"] is True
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


def test_history_seed_two_main_exports_keep_origin_without_seed_directory_dependency(monkeypatch, tmp_path):
  """Real tiny seed/base + real exports; no mocks of metadata/index readers."""
  from dataclasses import asdict
  from safetensors.torch import save_file
  from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig, OpenpilotLikeVisionEncoder, VisualMemoryBridge, VisualMemoryBridgeConfig,
  )
  from guipilot.models.qwen_gui_vla import GuiVLAModelConfig
  from guipilot.models.trainable_embeddings import PartitionedEmbedding, PartitionedOutputHead
  from guipilot.training import history_initialization as seed

  bases = tmp_path / "bases"
  bases.mkdir()
  monkeypatch.setattr(seed, "BASE_PARENT", bases)
  original, aligned = bases / seed.SOURCE_NAME, bases / seed.OUTPUT_NAME
  original.mkdir()
  native_name = "model-00001-of-00001.safetensors"
  native_key = "model.language_model.norm.weight"
  save_file({native_key: torch.ones(2)}, str(original / native_name))
  raw = {"model_type": "qwen3_5", "text_config": {"hidden_size": 2, "vocab_size": 2,
    "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
    "intermediate_size": 4, "layer_types": ["full_attention"]}, "vision_config": {"out_hidden_size": 2}}
  (original / "config.json").write_text(json.dumps(raw), encoding="utf-8")
  (original / "model.safetensors.index.json").write_text(json.dumps({"metadata": {},
    "weight_map": {native_key: native_name}}), encoding="utf-8")
  vision = OpenpilotLikeVisionConfig(input_channels=6, image_height=32, image_width=32,
    stem_channels=4, stage0_blocks=0, stage1_channels=4, stage1_blocks=0,
    stage2_channels=4, stage2_blocks=0, stage2_heads=1, stage3_channels=4,
    stage3_blocks=0, stage3_heads=1, output_hidden_dim=4, encoder_mlp_dim=4)
  bridge_config = VisualMemoryBridgeConfig(memory_hidden_dim=4, qwen_hidden_dim=2, bridge_hidden_dim=4)
  encoder, bridge = OpenpilotLikeVisionEncoder(vision), VisualMemoryBridge(bridge_config)
  gui = {"vision": asdict(vision), "bridge": asdict(bridge_config)}
  seed.export_history_initialization_base(original, aligned, encoder_state=encoder.state_dict(),
    bridge_state=bridge.state_dict(), gui_config=gui, receipt={"status": "complete", "epochs": 1})
  seed_config_bytes = (aligned / "config.json").read_bytes()
  seed_index_bytes = (aligned / "model.safetensors.index.json").read_bytes()
  origin = json.loads(seed_config_bytes)[seed.CONFIG_KEY]
  assert cli.resolve_production_resume_artifact(original) is None
  assert cli.resolve_production_resume_artifact(aligned) is None
  fresh = GuiVLAModelConfig.from_model_path(aligned, action_representation=GUI_TOKENS_V1)
  assert fresh.vision.input_channels == 6
  assert fresh.output_head_kind == "partitioned"
  assert fresh.input_embedding_initialization_kind == "semantic_mean_norm_noise_v1"

  model = FakeFullQwenStoreRoot()
  model.qwen.model.language_model.norm = nn.LayerNorm(2)
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens, base_vocab_size=2)
  model.qwen.lm_head = PartitionedOutputHead.from_linear(model.qwen.lm_head, base_vocab_size=2)
  model.memory_encoder, model.memory_bridge = encoder, bridge
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  backbone = full_store.subset(name for name in full_store.names if ".layers." in name)
  resident = full_store.subset(name for name in full_store.names if ".layers." not in name)
  config = config_from_args(build_arg_parser().parse_args(["--dry-run"]))

  def save(source, step):
    optimizer = FakeCheckpointOptimizer()
    optimizer.checkpoint_step = step
    # A fresh replacement dictionary on EACH export deliberately omits all
    # source provenance. This is the real shallow-overwrite failure boundary.
    optimizer.artifact_config_fragment = {"guipilot_training": {"version": 1,
      "gui_config": json.loads(json.dumps(gui)), "lora_recipe": config.lora_recipe.to_dict(),
      "input_embedding": {"base_vocab_size": 2, "initialization": {"kind": "semantic_mean_norm_noise_v1"}},
      "output_head": {"kind": "partitioned", "base_vocab_size": 2},
      "token_schema": {"final_vocab_size": 4, "memory_pad_id": 3}, "fresh_fragment_marker": step}}
    return cli.save_production_session_artifact(output_dir=tmp_path / "main-output",
      artifact_type=cli.FULL_STEP_CHECKPOINT, completed_epochs=0, current_epoch_step=step,
      global_step=step, epoch_steps=20, target_epochs=2, model_path=source,
      backbone_store=backbone, resident_store=resident, resident_optimizer=optimizer,
      tokenizer=FakeTokenizer(), config=config, dataset_fingerprint="toy-history-provenance")

  conflicting_payload = json.loads(seed_config_bytes)
  conflicting_payload["guipilot_training"] = {
    "history_initialization_provenance": {**origin, "checksum": "different-origin"}}
  (aligned / "config.json").write_text(json.dumps(conflicting_payload), encoding="utf-8")
  with pytest.raises(ValueError, match="conflicts"):
    save(aligned, 7)
  assert not (tmp_path / "main-output" / "step-000000007").exists()
  (aligned / "config.json").write_bytes(seed_config_bytes)
  first = save(aligned, 7)
  assert first.verified and cli.resolve_production_resume_artifact(first.artifact_dir).verified
  first_config_bytes = (first.artifact_dir / "config.json").read_bytes()
  first_config = json.loads(first_config_bytes)
  assert seed.CONFIG_KEY not in first_config
  assert first_config["guipilot_training"]["history_initialization_provenance"] == origin
  assert (aligned / "config.json").read_bytes() == seed_config_bytes
  assert (aligned / "model.safetensors.index.json").read_bytes() == seed_index_bytes

  # Simulate learned parameters after the seed was consumed, then make the
  # original seed unavailable. Full checkpoints must own all required values.
  history_name = "memory_encoder.stem.weight"
  resident.tensor(history_name).fill_(0.375)
  aligned.rename(aligned.with_name(aligned.name + ".offline"))
  monkeypatch.setattr(seed, "verify_history_initialization_files",
    lambda *_a, **_k: pytest.fail("a full main artifact must not open its historical seed"))
  first_read = GuiVLAModelConfig.from_model_path(first.artifact_dir)
  assert first_read.vision == vision and first_read.output_head_kind == "partitioned"
  second = save(first.artifact_dir, 8)
  second_payload = json.loads((second.artifact_dir / "config.json").read_text(encoding="utf-8"))
  assert second.verified and cli.resolve_production_resume_artifact(second.artifact_dir).verified
  assert seed.CONFIG_KEY not in second_payload
  assert second_payload["guipilot_training"]["history_initialization_provenance"] == origin
  assert second_payload["guipilot_training"]["fresh_fragment_marker"] == 8
  assert (first.artifact_dir / "config.json").read_bytes() == first_config_bytes
  assert GuiVLAModelConfig.from_model_path(second.artifact_dir).vision == vision
  restored = load_cpu_master_store_from_safetensors(build_safetensors_manifest(second.artifact_dir),
    names=(history_name,), dtype=torch.float32, model_name_prefix="")
  assert torch.equal(restored.tensor(history_name), torch.full_like(resident.tensor(history_name), 0.375))


def test_save_production_step_artifact_writes_optimizer_state_without_kv_cache(monkeypatch, tmp_path):
  model = FakeFullQwenStoreRoot()
  full_store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  backbone_store = full_store.subset(name for name in full_store.names if ".layers." in name)
  resident_store = full_store.subset(name for name in full_store.names if ".layers." not in name)
  fake_manifest = SimpleNamespace(
    names=tuple(name.removeprefix("qwen.") for name in full_store.names if name.startswith("qwen.")),
  )

  monkeypatch.setattr(cli, "build_safetensors_manifest", lambda *args, **kwargs: fake_manifest)

  metadata = cli.save_production_session_artifact(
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
  assert metadata.training_state["max_resident_layers"] == cli.TRAINING_DEFAULTS.max_resident_layers
  assert "resident_bucket_slots" not in metadata.training_state
  assert "checkpoint_recompute_layers" not in metadata.training_state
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


def testsave_production_session_artifact_requires_non_layer_qwen_weights(monkeypatch, tmp_path):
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
    cli.save_production_session_artifact(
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
  losses: tuple[float, ...] = (0.5, 0.4, 0.3, 0.6, 0.5, 0.4)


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
    self.sample_cursor = 0
    self.epoch_sample_count = len(self.samples)
    self.sample_fingerprint = f"fake-samples-{self.epoch_sample_count}"
    self.ordered_data_fingerprint = f"fake-order-{self.epoch_sample_count}"
    self.input_plan_fingerprint = f"fake-plan-{self.epoch_sample_count}"
    self.context_budget_kind = HISTORY_PREFIX
    self.max_history_prefix_tokens = 32768
    self.has_ordered_data_provenance = True
    self.train_start_tokens = True
    self.sample_contract = current_sample_contract()

  def seek_sample_cursor(self, cursor):
    self.sample_cursor = int(cursor)
    self.seek_calls.append(self.sample_cursor % self.epoch_sample_count)

  def remaining_batch_count(self, target):
    cursor, count = self.sample_cursor, 0
    width = max(1, (self.epoch_sample_count + self.epoch_step_count - 1) // self.epoch_step_count)
    while cursor < target * self.epoch_sample_count:
      cursor += min(width, self.epoch_sample_count - cursor % self.epoch_sample_count)
      count += 1
    return count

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
  from tests.test_sample_progress import _artifact
  return _artifact(artifact_dir.parent, global_step, {
      "current_epoch_step": int(current_epoch_step),
      "global_step": global_step,
      "dataset_fingerprint": "fake-session-dataset-v1",
      "epoch_steps_at_save": int(epoch_steps),
      "micro_batch_size": int(config.sequence.micro_batch_size),
      "max_context_tokens": int(config.sequence.max_context_tokens),
      "lora_rank": int(config.lora_rank),
      "sample_contract": current_sample_contract(),
      "training_mode": config.training_mode,
      "max_history_prefix_tokens": config.max_history_prefix_tokens,
      "context_budget_kind": HISTORY_PREFIX,
      "ordered_data_fingerprint": f"fake-order-{epoch_steps}",
      "input_plan_fingerprint": f"fake-plan-{epoch_steps}", "plan_resume_receipts": [],
      "lora_recipe": config.lora_recipe.to_dict(), "training_run_id": "fake-run",
      "optimizer_step": global_step // config.schedule.gradient_accumulation_steps,
      "optimizer_state_location": RESIDENT_OPTIMIZER_INDEX_FILENAME,
      "gradient_accumulation_steps": int(config.schedule.gradient_accumulation_steps),
      **SampleProgress(f"fake-samples-{epoch_steps}", completed_epochs*epoch_steps+current_epoch_step,
                       epoch_steps, global_step, current_epoch_step).to_state(),
    }, completed=completed_epochs)


class FakeCheckpointOptimizer:
  checkpoint_step = 7

  def checkpoint_state_tensor_views(self) -> dict[str, torch.Tensor]:
    return {
      "exp_avg.test": torch.zeros((2,), dtype=torch.float32),
      "exp_avg_sq.test": torch.ones((2,), dtype=torch.float32),
    }


def _tiny_live_source_artifact(root, step, config):
    directory = cli.production_checkpoint_dir(root, completed_epochs=0,
        artifact_type=cli.FULL_STEP_CHECKPOINT, global_step=step)
    result = fake_resume_artifact(directory, config=config, completed_epochs=0,
                                  current_epoch_step=step, epoch_steps=100)
    path = directory/'config.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['fixture'] = 'source metadata survives'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return result


@pytest.mark.parametrize('same_directory', [True, False])
@pytest.mark.parametrize('outcome', ['complete', 'train_error', 'interrupt', 'save_error'])
def test_periodic_resume_preserves_live_source_for_second_save_then_releases_only_on_success(
    tmp_path, monkeypatch, same_directory, outcome,
):
    output = tmp_path/'output'
    source_root = output  # Continue never uses an external input checkpoint.
    unrelated = tmp_path/'separate-input'
    if not same_directory:
        unrelated.mkdir()
        (unrelated/'keep.txt').write_text('not the Continue source', encoding='utf-8')
    config = config_from_args(build_arg_parser().parse_args([
        '--model-path', str(source_root/'step-000000006'), '--output-dir', str(output),
        '--session-dir', str(tmp_path/'session'), '--device', 'cpu', '--target-epochs', '1',
        '--gradient-accumulation-steps', '2', '--max-steps', '8', '--full-save-interval-steps', '4',
    ]))
    source = _tiny_live_source_artifact(source_root, 6, config)
    older = _tiny_live_source_artifact(output, 2, config)
    config = replace(config, model_path=source.artifact_dir, training_operation='continue')
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda _path: FakeTokenizer())
    monkeypatch.setattr(cli, 'build_session_training_cycler', lambda *args, **kwargs: FakeSessionCycler(range(100)))
    metadata_reads, callback_steps = [], []
    state = {'save_count': 0}

    def exporter(**kwargs):
        # Read the *original* live input for every save, just like the real
        # exporter reads model config and its coverage manifest. Real pruning
        # of that input after callback one would break callback two here.
        live_input = Path(kwargs['model_path'])
        assert json.loads((live_input/'config.json').read_text())['fixture'] == 'source metadata survives'
        assert json.loads((live_input/'model.safetensors.index.json').read_text())['weight_map']
        assert cli.load_production_checkpoint_manifest(live_input).verified
        metadata_reads.append(live_input.resolve())
        state['save_count'] += 1
        if outcome == 'save_error' and state['save_count'] == 2:
            raise RuntimeError('simulated second exporter failure')
        return _tiny_live_source_artifact(kwargs['output_dir'], kwargs['global_step'], config)

    def train(**kwargs):
        start = kwargs['initial_epoch_step']
        assert kwargs['total_steps'] == 8
        assert kwargs['fixed_step_save_interval_steps'] == 4
        first = output/f'step-{start+4:09d}'
        for offset in (4, 8):
            step = start+offset  # interval is relative to this invocation, not step % interval
            kwargs['text_pair_cycler'].seek_sample_cursor(step)
            kwargs['on_fixed_step_complete'](0, step, step, None, None, None, None)
            callback_steps.append(step)
            assert Path(config.model_path).exists()
            if offset == 4:
                assert not older.artifact_dir.exists()  # real same-identity lower progress pruning
                if outcome == 'train_error':
                    raise RuntimeError('simulated later training failure')
                if outcome == 'interrupt':
                    raise KeyboardInterrupt('simulated interruption')
            else:
                assert not first.exists()  # intermediate checkpoint really got pruned
        return FakeQwenLoraResidentScheduleResult(metrics_path=kwargs['metrics_jsonl_path'])

    monkeypatch.setattr(cli, 'save_production_session_artifact', exporter)
    monkeypatch.setattr(cli, 'train_qwen_lora_resident_schedule', checked_schedule_mock(train))
    if outcome != 'complete':
        error = KeyboardInterrupt if outcome == 'interrupt' else RuntimeError
        with pytest.raises(error, match='simulated'):
            cli.run_qwen_production_session_train_locked(config)
        assert source.artifact_dir.exists()
        assert (output/'step-000000010').exists()
        assert not (output/'step-000000014').exists()
    else:
        assert cli.run_qwen_production_session_train_locked(config) == 0
        assert callback_steps == [10, 14]  # source step6; first save is not global step8
        assert not source.artifact_dir.exists()
        assert (output/'step-000000014').exists()
        # Continue once more from the just-saved input, proving the protection
        # is per-runtime and not accidentally pinned to the first source path.
        config = replace(config, model_path=output/'step-000000014')
        assert cli.run_qwen_production_session_train_locked(config) == 0
        assert callback_steps == [10, 14, 18, 22]
        assert not (output/'step-000000014').exists()
        assert (output/'step-000000022').exists()
        assert metadata_reads == [source.artifact_dir.resolve()]*2 + [(output/'step-000000014').resolve()]*2
        if not same_directory:
            assert (unrelated/'keep.txt').read_text(encoding='utf-8') == 'not the Continue source'


def test_loss_summary_labels_raw_values_without_treating_zero_as_convergence():
    summary = cli._format_loss_summary((2.0, 0.0, 1.0))
    assert "可能含跳过占位" in summary
    assert "有效损失请看监督指标" in summary
    assert "最低：0.000000" in summary  # raw value retained, not silently filtered by value
    assert cli._format_loss_summary(()) == "步数：0"
