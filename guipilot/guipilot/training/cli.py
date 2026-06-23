from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import psutil
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

import torch

from guipilot.data import (
  GuiActionBatchCycler,
  SequencePackingConfig,
  SessionTrainingBuildConfig,
  SUPERVISION_POLICIES,
  SUPERVISION_POLICY_ALL,
  TextPairBatchCycler,
  build_session_training_cycler,
  inspect_session_training_sequence,
  load_qwen_tokenizer_for_gui,
  iter_recording_session_action_records,
  load_gui_action_jsonl,
  load_text_pair_jsonl,
  load_text_pair_samples_jsonl,
)
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel
from guipilot.models.qwen_lora import DEFAULT_QWEN36_QKV_LORA_RANK
from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING
from guipilot.training.config import TrainingRuntimeConfig
from guipilot.training.non_backbone import load_qwen_non_backbone_resident
from guipilot.training.production_checkpoint import (
  FULL_EPOCH_CHECKPOINT,
  FULL_PRODUCTION_MODEL,
  FULL_STEP_CHECKPOINT,
  ProductionCheckpointMetadata,
  find_latest_verified_production_checkpoint,
  load_production_checkpoint_manifest,
  load_parameter_store_safetensors,
  load_tensor_state_safetensors,
  production_checkpoint_dir,
  prune_previous_verified_epoch_checkpoints,
  prune_previous_verified_step_checkpoints,
  prune_verified_epoch_checkpoints,
  save_parameter_store_safetensors,
  save_production_checkpoint_manifest,
  save_tensor_state_safetensors,
  verify_production_checkpoint_manifest,
)
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.continuous_batch import QwenLinearAttentionCacheSpec
from guipilot.training.qwen_lora_resident_training import (
  restore_qwen_reusable_prefix_state,
  snapshot_qwen_reusable_prefix_state,
  train_qwen_lora_resident_schedule,
)
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors
from guipilot.training.schedule import (
  TrainingScheduleConfig,
  estimate_h2d_staging_bucket_slots,
  estimate_resident_parameter_bucket_slots,
)


DEFAULT_AUTO_PINNED_HOST_PARAM_BYTES = 60 * 1024**3
DEFAULT_AUTO_RESIDENT_PARAMETER_BYTES = 8 * 1024**3


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="GUI VLA training entrypoint")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "train")
  parser.add_argument("--backend", choices=("qwen",), default="qwen")
  parser.add_argument(
    "--qwen-mode",
    choices=(
      "production-session-inspect",
      "production-session-train",
      "dataset-inspect",
    ),
    default="production-session-train",
  )
  parser.add_argument("--max-resident-parameter-gb", type=float, default=0.0)
  parser.add_argument("--max-context-tokens", type=int, default=32_768)
  parser.add_argument("--max-target-loss-tokens", type=int, default=1_024)
  parser.add_argument("--micro-batch-size", type=int, default=1)
  parser.add_argument("--text-pair-jsonl", type=Path, default=None)
  parser.add_argument("--gui-action-jsonl", type=Path, default=None)
  parser.add_argument("--recording-session-dir", type=Path, default=None)
  parser.add_argument("--session-dir", dest="session_dirs", type=Path, action="append", default=[])
  parser.add_argument("--supervision-policy", choices=SUPERVISION_POLICIES, default=SUPERVISION_POLICY_ALL)
  parser.add_argument("--target-epochs", type=int, default=1)
  parser.add_argument("--dataset-limit", type=int, default=0)
  parser.add_argument("--max-steps", type=int, default=10)
  parser.add_argument("--learning-rate", type=float, default=1e-3)
  parser.add_argument("--lora-rank", type=int, default=DEFAULT_QWEN36_QKV_LORA_RANK)
  parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
  parser.add_argument("--full-save-interval-steps", type=int, default=100)
  parser.add_argument("--qat-routed-experts", action="store_true")
  parser.add_argument("--use-continuous-cache-adapter", action="store_true")
  parser.add_argument("--continuous-cache-block-size-tokens", type=int, default=128)
  parser.add_argument("--metrics-jsonl", type=Path, default=None)
  parser.add_argument("--debug-profile", action="store_true")
  parser.add_argument("--layer-profile", action="store_true")
  parser.add_argument("--profile-steps", type=int, default=3)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--use-cpu-optimizer", action="store_true")
  parser.add_argument("--resume-from", type=Path, default=None)
  parser.add_argument("--dry-run", action="store_true")
  return parser


def config_from_args(args: argparse.Namespace) -> TrainingRuntimeConfig:
  dataset_sources = [
    args.text_pair_jsonl is not None,
    args.gui_action_jsonl is not None,
    args.recording_session_dir is not None,
    bool(args.session_dirs),
  ]
  if sum(dataset_sources) > 1:
    raise ValueError("Use only one dataset source: --text-pair-jsonl, --gui-action-jsonl, or --recording-session-dir")
  if args.dataset_limit < 0:
    raise ValueError("dataset-limit cannot be negative")
  if args.full_save_interval_steps < 0:
    raise ValueError("full-save-interval-steps cannot be negative")
  if args.target_epochs <= 0:
    raise ValueError("target-epochs must be positive")
  if args.continuous_cache_block_size_tokens <= 0:
    raise ValueError("continuous-cache-block-size-tokens must be positive")
  if args.profile_steps < 0:
    raise ValueError("profile-steps cannot be negative")
  if args.max_resident_parameter_gb < 0:
    raise ValueError("max-resident-parameter-gb cannot be negative")
  if args.lora_rank <= 0:
    raise ValueError("lora-rank must be positive")
  if args.gradient_accumulation_steps <= 0:
    raise ValueError("gradient-accumulation-steps must be positive")
  schedule = TrainingScheduleConfig(gradient_accumulation_steps=args.gradient_accumulation_steps)
  sequence = SequencePackingConfig(
    max_context_tokens=args.max_context_tokens,
    max_target_loss_tokens=args.max_target_loss_tokens,
    micro_batch_size=args.micro_batch_size,
  )
  config = TrainingRuntimeConfig(
    model_path=args.model_path,
    output_dir=args.output_dir,
    schedule=schedule,
    sequence=sequence,
    max_resident_parameter_gb=args.max_resident_parameter_gb,
    dry_run=args.dry_run,
  )
  config.validate()
  return config


def main(argv: list[str] | None = None) -> int:
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  config = config_from_args(args)

  print("GUI VLA training config")
  print(f"model_path={config.model_path}")
  print(f"backend={args.backend}")
  print(f"qwen_mode={args.qwen_mode}")
  print(f"output_dir={config.output_dir}")
  print(f"max_resident_parameter_gb={config.max_resident_parameter_gb}")
  print(f"max_context_tokens={config.sequence.max_context_tokens}")
  print(f"max_target_loss_tokens={config.sequence.max_target_loss_tokens}")
  print(f"micro_batch_size={config.sequence.micro_batch_size}")
  print(f"text_pair_jsonl={args.text_pair_jsonl}")
  print(f"gui_action_jsonl={args.gui_action_jsonl}")
  print(f"recording_session_dir={args.recording_session_dir}")
  print(f"session_dirs={[str(path) for path in args.session_dirs]}")
  print(f"supervision_policy={args.supervision_policy}")
  print(f"target_epochs={args.target_epochs}")
  print(f"dataset_limit={args.dataset_limit}")
  print(f"max_steps={args.max_steps}")
  print(f"learning_rate={args.learning_rate}")
  print(f"lora_rank={args.lora_rank}")
  print(f"gradient_accumulation_steps={config.schedule.gradient_accumulation_steps}")
  print(f"full_save_interval_steps={args.full_save_interval_steps}")
  print(f"qat_routed_experts={args.qat_routed_experts}")
  effective_continuous_cache_adapter = args.use_continuous_cache_adapter or args.qwen_mode == "production-session-train"
  print(f"use_continuous_cache_adapter={effective_continuous_cache_adapter}")
  print(f"continuous_cache_block_size_tokens={args.continuous_cache_block_size_tokens}")
  print(f"metrics_jsonl={args.metrics_jsonl}")
  print(f"debug_profile={args.debug_profile}")
  print(f"layer_profile={args.layer_profile}")
  print(f"profile_steps={args.profile_steps}")
  print(f"device={args.device}")
  if args.qwen_mode == "production-session-train":
    print("backbone_cpu_optimizer=false")
    print("resident_optimizer_state_location=cpu")
    print("resident_trainable_params=lora_qkv_plus_non_backbone")
  else:
    print(f"use_cpu_optimizer={args.use_cpu_optimizer}")
  print(f"resume_from={args.resume_from}")
  print("resident_chunks=" + ",".join(f"{w.start}-{w.end_exclusive - 1}" for w in config.schedule.windows()))

  if config.dry_run:
    return 0

  if args.backend == "qwen":
    with _temporary_training_profile_env(args):
      return _run_qwen_backend(args, config)

  raise SystemExit(f"Unsupported backend: {args.backend}")


def _run_qwen_backend(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  if args.qwen_mode == "production-session-inspect":
    return _run_qwen_production_session_inspect_backend(args, config)
  if args.qwen_mode == "production-session-train":
    return _run_qwen_production_session_train_backend(args, config)
  if args.qwen_mode == "dataset-inspect":
    return _run_qwen_dataset_inspect_backend(args, config)
  raise SystemExit(f"Unsupported qwen mode: {args.qwen_mode}")


def _run_qwen_production_session_inspect_backend(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  if not args.session_dirs:
    raise ValueError("production-session-inspect requires one or more --session-dir")
  limit = args.dataset_limit if args.dataset_limit > 0 else None
  build_config = SessionTrainingBuildConfig(
    max_context_tokens=config.sequence.max_context_tokens,
    supervision_policy=args.supervision_policy,
  )
  summary = inspect_session_training_sequence(args.session_dirs)
  cycler = build_session_training_cycler(
    args.session_dirs,
    config=build_config,
    limit=limit,
    sequential=False,
  )
  first_batch = cycler.batch_for_step(0)

  print("qwen_backend_mode=production-session-inspect")
  print(f"qwen_production_session_count={len(summary.session_dirs)}")
  print(f"qwen_production_turn_count={summary.turn_count}")
  print(f"qwen_production_included_turn_count={summary.included_turn_count}")
  print(f"qwen_production_excluded_turn_count={summary.excluded_turn_count}")
  print(f"qwen_production_keyframe_turn_count={summary.keyframe_turn_count}")
  print(f"qwen_production_keyframe_included_turn_count={summary.keyframe_included_turn_count}")
  print(f"qwen_production_total_duration_ms={summary.total_duration_ms}")
  for boundary in summary.session_boundaries:
    print(
      "qwen_production_session_boundary="
      f"index:{boundary.session_index},"
      f"id:{boundary.session_id},"
      f"start_ms:{boundary.start_ms},"
      f"end_ms:{boundary.end_ms},"
      f"steps:{boundary.step_count},"
      f"transitions:{boundary.transition_count},"
      f"path:{boundary.session_dir}"
    )
  print(f"qwen_production_sample_count={len(cycler.samples)}")
  print(f"qwen_production_first_batch_input_shape={tuple(first_batch.input_ids.shape)}")
  print(f"qwen_production_first_batch_label_shape={tuple(first_batch.labels.shape)}")
  print(f"qwen_production_first_batch_attention_shape={tuple(first_batch.attention_mask.shape)}")
  print(f"qwen_production_first_batch_context_lengths={first_batch.context_lengths}")
  print(f"qwen_production_first_batch_target_lengths={first_batch.target_lengths}")
  print(f"qwen_production_first_batch_supervised_tokens={int((first_batch.labels != config.sequence.ignore_index).sum().item())}")
  print(f"qwen_production_first_batch_history_shape={None if first_batch.history_clips is None else tuple(first_batch.history_clips.shape)}")
  print(f"qwen_production_first_batch_pixel_values_shape={None if first_batch.pixel_values is None else tuple(first_batch.pixel_values.shape)}")
  print(f"qwen_production_first_batch_image_grid_thw={None if first_batch.image_grid_thw is None else tuple(tuple(row) for row in first_batch.image_grid_thw.tolist())}")
  print(f"qwen_production_first_batch_mm_image_tokens={0 if first_batch.mm_token_type_ids is None else int((first_batch.mm_token_type_ids == 1).sum().item())}")
  print("qwen_production_session_inspect=ok")
  return 0


@contextlib.contextmanager
def _production_training_output_lock(output_dir: str | Path) -> Iterator[Path]:
  root = Path(output_dir)
  root.mkdir(parents=True, exist_ok=True)
  lock_path = root / "training.lock"
  payload = {
    "pid": os.getpid(),
    "started_at": time.time(),
    "kind": "qwen-production-session-train",
  }
  while True:
    try:
      with lock_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
      break
    except FileExistsError:
      existing = _read_training_lock_payload(lock_path)
      existing_pid = int(existing.get("pid", -1)) if existing else -1
      if existing_pid > 0 and _process_exists(existing_pid):
        raise RuntimeError(f"training output directory is already locked by pid {existing_pid}: {lock_path}")
      try:
        lock_path.unlink()
      except FileNotFoundError:
        pass
  try:
    yield lock_path
  finally:
    existing = _read_training_lock_payload(lock_path)
    if existing is not None and int(existing.get("pid", -1)) == os.getpid():
      try:
        lock_path.unlink()
      except FileNotFoundError:
        pass


def _read_training_lock_payload(path: Path) -> dict[str, Any] | None:
  try:
    payload = json.loads(path.read_text(encoding="utf-8"))
  except (FileNotFoundError, json.JSONDecodeError, OSError):
    return None
  return payload if isinstance(payload, dict) else None


def _process_exists(pid: int) -> bool:
  if pid <= 0:
    return False
  if os.name == "nt":
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
      return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True
  try:
    os.kill(int(pid), 0)
  except ProcessLookupError:
    return False
  except PermissionError:
    return True
  return True


def _run_qwen_production_session_train_backend(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  if not args.session_dirs:
    raise ValueError("production-session-train requires one or more --session-dir")
  _resolve_device(args.device)
  with _production_training_output_lock(config.output_dir):
    return _run_qwen_production_session_train_backend_locked(args, config)


def _run_qwen_production_session_train_backend_locked(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  if not args.session_dirs:
    raise ValueError("production-session-train requires one or more --session-dir")
  _resolve_device(args.device)
  dtype = torch.bfloat16
  profile_start = time.perf_counter()
  stage_start = profile_start
  profile_enabled = _train_profile_enabled()
  master_store, parameter_source, resume_artifact = _load_production_backbone_master_store(
    args,
    config,
    dtype=dtype,
  )
  config = _config_with_derived_schedule_for_store(config, master_store)
  resident_parameter_limit_bytes = _resident_parameter_materialization_limit_bytes(config, master_store)
  _print_train_profile_stage("startup.load_parameter_store", stage_start, enabled=profile_enabled)
  stage_start = time.perf_counter()
  pinned_host_param_budget = _resolve_pinned_host_parameter_budget_if_possible(args, config, master_store)
  _print_train_profile_stage("startup.resolve_pinned_memory", stage_start, enabled=profile_enabled)
  stage_start = time.perf_counter()
  _apply_pinned_host_parameter_plan_if_possible(args, config, master_store, pinned_host_param_budget)
  _print_train_profile_stage("startup.pin_host_params", stage_start, enabled=profile_enabled)
  stage_start = time.perf_counter()
  tokenizer = load_qwen_tokenizer_for_gui(config.model_path)
  build_config = SessionTrainingBuildConfig(
    max_context_tokens=config.sequence.max_context_tokens,
    supervision_policy=args.supervision_policy,
  )
  cycler = build_session_training_cycler(
    args.session_dirs,
    tokenizer=tokenizer,
    config=build_config,
    limit=args.dataset_limit if args.dataset_limit > 0 else None,
    sequential=True,
    micro_batch_size=config.sequence.micro_batch_size,
  )
  _print_train_profile_stage("startup.build_dataset_cycler", stage_start, enabled=profile_enabled)
  metrics_path = args.metrics_jsonl or config.output_dir / "qwen-production-session-metrics.jsonl"
  epoch_steps = (len(cycler.samples) + config.sequence.micro_batch_size - 1) // config.sequence.micro_batch_size
  print(f"qwen_production_supervision_policy={args.supervision_policy}", flush=True)
  print(f"qwen_production_sample_count={len(cycler.samples)}", flush=True)
  print(f"qwen_production_epoch_steps={epoch_steps}", flush=True)
  completed_epochs, resume_epoch_step = _resume_epoch_position_from_artifact(resume_artifact)
  if resume_epoch_step >= epoch_steps and epoch_steps > 0:
    original_completed_epochs = completed_epochs
    original_resume_epoch_step = resume_epoch_step
    completed_epochs += resume_epoch_step // epoch_steps
    resume_epoch_step = resume_epoch_step % epoch_steps
    print(
      "qwen_production_resume_epoch_step_normalized=True,"
      f"completed_epochs:{original_completed_epochs}->{completed_epochs},"
      f"current_epoch_step:{original_resume_epoch_step}->{resume_epoch_step},"
      f"epoch_steps:{epoch_steps}",
      flush=True,
    )
  if resume_epoch_step > 0 and hasattr(cycler, "_cursor"):
    cycler._cursor = resume_epoch_step * config.sequence.micro_batch_size
  planned_steps = max(0, (args.target_epochs - completed_epochs) * epoch_steps - resume_epoch_step)
  target_steps = epoch_steps * args.target_epochs
  total_steps = min(args.max_steps, planned_steps) if args.max_steps > 0 else planned_steps
  resident_training_state: dict[str, Any] = {}
  if resume_artifact is not None:
    resident_training_state.update(_resident_training_state_from_artifact(resume_artifact, dtype=dtype))
  initial_reusable_prefix_state = None
  if resume_artifact is not None and resume_epoch_step > 0:
    initial_reusable_prefix_state = _load_reusable_prefix_state_from_artifact(
      resume_artifact,
      device=args.device,
      max_context_tokens=config.sequence.max_context_tokens,
      micro_batch_size=config.sequence.micro_batch_size,
      cache_block_size_tokens=args.continuous_cache_block_size_tokens,
    )
    if initial_reusable_prefix_state is None:
      raise RuntimeError(
        "resume artifact is inside an unfinished epoch but lacks qwen continuous cache state; "
        "this artifact cannot resume without replaying the full historical prefix"
      )
  saved_artifacts: list[ProductionCheckpointMetadata] = []
  def on_epoch_complete(epoch: int) -> None:
    artifact_type = FULL_PRODUCTION_MODEL if epoch >= args.target_epochs else FULL_EPOCH_CHECKPOINT
    print(f"qwen_production_artifact_export=started,epoch:{epoch},type:{artifact_type}", flush=True)
    metadata = _save_production_session_artifact(
      output_dir=config.output_dir,
      artifact_type=artifact_type,
      completed_epochs=epoch,
      current_epoch_step=0,
      global_step=epoch * epoch_steps,
      epoch_steps=epoch_steps,
      target_epochs=args.target_epochs,
      model_path=config.model_path,
      master_store=master_store,
      resident_training_state=resident_training_state,
      tokenizer=tokenizer,
      config=config,
      reusable_prefix_state=None,
      lora_rank=args.lora_rank,
    )
    saved_artifacts.append(metadata)
    print(
      "qwen_production_artifact_export="
      f"finished,epoch:{epoch},type:{artifact_type},path:{metadata.artifact_dir},verified:{metadata.verified}",
      flush=True,
    )
    if metadata.verified and artifact_type == FULL_EPOCH_CHECKPOINT:
      prune_previous_verified_epoch_checkpoints(config.output_dir, keep=metadata)
    if metadata.verified and artifact_type == FULL_PRODUCTION_MODEL:
      prune_verified_epoch_checkpoints(config.output_dir)

  def on_fixed_step_complete(epoch: int, epoch_step: int, global_step: int, reusable_prefix_state: object | None) -> None:
    print(
      "qwen_production_fixed_step_artifact=started,"
      f"epoch:{epoch},epoch_step:{epoch_step},step:{global_step},type:{FULL_STEP_CHECKPOINT}",
      flush=True,
    )
    metadata = _save_production_session_artifact(
      output_dir=config.output_dir,
      artifact_type=FULL_STEP_CHECKPOINT,
      completed_epochs=epoch,
      current_epoch_step=epoch_step,
      global_step=global_step,
      epoch_steps=epoch_steps,
      target_epochs=args.target_epochs,
      model_path=config.model_path,
      master_store=master_store,
      resident_training_state=resident_training_state,
      tokenizer=tokenizer,
      config=config,
      reusable_prefix_state=reusable_prefix_state,
      lora_rank=args.lora_rank,
    )
    saved_artifacts.append(metadata)
    print(
      "qwen_production_fixed_step_artifact="
      f"finished,epoch:{epoch},epoch_step:{epoch_step},step:{global_step},"
      f"type:{FULL_STEP_CHECKPOINT},path:{metadata.artifact_dir},verified:{metadata.verified}",
      flush=True,
    )
    if metadata.verified:
      prune_previous_verified_step_checkpoints(config.output_dir, keep=metadata)

  if total_steps <= 0:
    print("qwen_backend_mode=production-session-train")
    print(f"qwen_production_session_dirs={[str(path) for path in args.session_dirs]}")
    print(f"qwen_production_parameter_source={parameter_source}")
    print(f"qwen_production_resume_artifact={None if resume_artifact is None else resume_artifact.artifact_dir}")
    print(f"qwen_production_resume_completed_epochs={completed_epochs}")
    print(f"qwen_production_resume_epoch_step={resume_epoch_step}")
    print(f"qwen_production_target_epochs={args.target_epochs}")
    print(f"qwen_production_supervision_policy={args.supervision_policy}")
    print(f"qwen_production_sample_count={len(cycler.samples)}")
    print(f"qwen_production_epoch_steps={epoch_steps}")
    print(f"qwen_production_full_save_interval_steps={args.full_save_interval_steps}")
    print(f"qwen_production_lora_rank={args.lora_rank}")
    print("qwen_production_continuous_cache_adapter=True")
    print(f"qwen_production_continuous_cache_block_size_tokens={args.continuous_cache_block_size_tokens}")
    print("qwen_production_requested_steps=0")
    if completed_epochs >= args.target_epochs:
      print(
        "qwen_production_already_complete=True,"
        f"completed_epochs:{completed_epochs},target_epochs:{args.target_epochs},"
        "hint:set a larger --target-epochs to continue",
        flush=True,
      )
    print("qwen_production_session_train=noop")
    _print_train_profile_stage("startup.total", profile_start, enabled=profile_enabled)
    return 0
  stage_start = time.perf_counter()
  result = train_qwen_lora_resident_schedule(
    model_path=config.model_path,
    schedule=config.schedule,
    total_steps=total_steps,
    text_pair_cycler=cycler,
    metrics_jsonl_path=metrics_path,
    device=args.device,
    dtype=dtype,
    learning_rate=args.learning_rate,
    max_materialized_bytes=resident_parameter_limit_bytes,
    cuda_safety_margin_bytes=0,
    qat_routed_experts=args.qat_routed_experts,
    master_parameter_store=master_store,
    resident_training_state=resident_training_state,
    epoch_steps=epoch_steps,
    initial_completed_epochs=completed_epochs,
    initial_epoch_step=resume_epoch_step,
    metrics_total_target_steps=target_steps,
    on_epoch_complete=None,
    fixed_step_save_interval_steps=args.full_save_interval_steps,
    on_fixed_step_complete=on_fixed_step_complete if args.full_save_interval_steps > 0 else None,
    initial_reusable_prefix_state=initial_reusable_prefix_state,
    use_parameter_transfer_slots=True,
    use_continuous_cache_adapter=True,
    continuous_cache_block_size_tokens=args.continuous_cache_block_size_tokens,
    lora_rank=args.lora_rank,
  )
  _print_train_profile_stage("train_loop.total", stage_start, enabled=profile_enabled)
  _print_train_profile_stage("startup_and_train.total", profile_start, enabled=profile_enabled)
  print("qwen_backend_mode=production-session-train")
  print(f"qwen_production_session_dirs={[str(path) for path in args.session_dirs]}")
  print(f"qwen_production_parameter_source={parameter_source}")
  print(f"qwen_production_resume_artifact={None if resume_artifact is None else resume_artifact.artifact_dir}")
  print(f"qwen_production_resume_completed_epochs={completed_epochs}")
  print(f"qwen_production_resume_epoch_step={resume_epoch_step}")
  print(f"qwen_production_target_epochs={args.target_epochs}")
  print(f"qwen_production_supervision_policy={args.supervision_policy}")
  print(f"qwen_production_sample_count={len(cycler.samples)}")
  print(f"qwen_production_epoch_steps={epoch_steps}")
  print(f"qwen_production_full_save_interval_steps={args.full_save_interval_steps}")
  print(f"qwen_production_lora_rank={args.lora_rank}")
  print("qwen_production_continuous_cache_adapter=True")
  print(f"qwen_production_continuous_cache_block_size_tokens={args.continuous_cache_block_size_tokens}")
  print(f"qwen_production_requested_steps={total_steps}")
  print(f"qwen_production_step_segment_count={len(result.step_results)}")
  print(f"qwen_production_metrics_jsonl={result.metrics_path}")
  print(f"qwen_production_saved_artifacts={[str(item.artifact_dir) for item in saved_artifacts]}")
  print(f"qwen_production_saved_artifacts_verified={[item.verified for item in saved_artifacts]}")
  print(f"qwen_production_losses_by_step_segment={[list(losses) for losses in result.losses_by_step_segment]}")
  print("qwen_production_session_train=ok")
  return 0


def _config_with_derived_schedule_for_store(
  config: TrainingRuntimeConfig,
  master_store: CpuMasterParameterStore | None,
) -> TrainingRuntimeConfig:
  if master_store is None:
    raise RuntimeError("production Qwen training requires a startup-loaded CPU backbone bucket store")
  max_resident_parameter_bytes = _max_resident_parameter_bytes(config)
  # schedule 细节由参数 bucket 布局和驻留预算推导。
  schedule = _derive_schedule_from_resident_parameter_budget(
    config.schedule,
    master_store,
    max_resident_parameter_bytes=max_resident_parameter_bytes,
  )
  # 输出简短派生结果，供日志确认实际生产配置。
  resident_slots = estimate_resident_parameter_bucket_slots(schedule)
  resident_limit_bytes = _resident_parameter_materialization_limit_bytes(replace(config, schedule=schedule), master_store)
  print(
    "qwen_production_derived_schedule="
    f"max_resident_parameter_bytes:{0 if max_resident_parameter_bytes is None else max_resident_parameter_bytes},"
    f"resident_materialization_limit_bytes:{0 if resident_limit_bytes is None else resident_limit_bytes},"
    f"resident_bucket_slots:{resident_slots},"
    f"current_bucket_slots:{schedule.gpu_resident_chunk_layers},"
    f"prefetch_bucket_slots:{schedule.h2d_prefetch_distance_layers},"
    f"checkpoint_recompute_layers:{schedule.checkpoint_recompute_layers}",
    flush=True,
  )
  # TrainingRuntimeConfig 是 frozen dataclass，replace 返回新配置。
  return replace(config, schedule=schedule)


def _resident_parameter_materialization_limit_bytes(
  config: TrainingRuntimeConfig,
  master_store: object,
) -> int | None:
  if not isinstance(master_store, CpuMasterParameterStore):
    return _max_resident_parameter_bytes(config)
  parameter_bucket_bytes = [
    master_store.bucket_storage(bucket.index).numel()
    for bucket in master_store.bucket_layout.buckets
    if bucket.layer_indices
  ]
  if not parameter_bucket_bytes:
    raise RuntimeError("Cannot derive resident parameter materialization limit without backbone buckets")
  resident_slots = estimate_resident_parameter_bucket_slots(config.schedule)
  if resident_slots <= 0:
    raise RuntimeError("resident parameter slot count must be positive")
  bucket_slot_budget = int(resident_slots) * int(max(parameter_bucket_bytes))
  current_window_budget = _max_backbone_layer_window_bytes(
    master_store,
    layer_count=config.schedule.gpu_resident_chunk_layers,
  )
  return max(bucket_slot_budget, current_window_budget)


def _max_backbone_layer_window_bytes(
  master_store: CpuMasterParameterStore,
  *,
  layer_count: int,
) -> int:
  if layer_count <= 0:
    raise ValueError("layer_count must be positive")
  bytes_by_layer: dict[int, int] = {}
  for name in master_store.names:
    spec = master_store.spec(name)
    if spec.layer_index is None:
      continue
    tensor = master_store.tensor(name)
    layer_index = int(spec.layer_index)
    bytes_by_layer[layer_index] = bytes_by_layer.get(layer_index, 0) + tensor.numel() * tensor.element_size()
  if not bytes_by_layer:
    raise RuntimeError("Cannot derive resident parameter window bytes without backbone parameters")
  max_layer = max(bytes_by_layer)
  max_window_bytes = 0
  for start in range(0, max_layer + 1, layer_count):
    window_bytes = sum(bytes_by_layer.get(layer_index, 0) for layer_index in range(start, start + layer_count))
    max_window_bytes = max(max_window_bytes, window_bytes)
  return max_window_bytes



def _max_backbone_layer_bucket_count(master_store: CpuMasterParameterStore) -> int:
  buckets_by_layer: dict[int, int] = {}
  for bucket in master_store.bucket_layout.buckets:
    for layer_index in bucket.layer_indices:
      buckets_by_layer[int(layer_index)] = buckets_by_layer.get(int(layer_index), 0) + 1
  if not buckets_by_layer:
    raise RuntimeError("Cannot derive resident checkpoint span without backbone buckets")
  return max(buckets_by_layer.values())
def _derive_schedule_from_resident_parameter_budget(
  base_schedule: TrainingScheduleConfig,
  master_store: CpuMasterParameterStore,
  *,
  max_resident_parameter_bytes: int | None,
) -> TrainingScheduleConfig:
  # parameter_bucket_bytes 只统计主干参数 bucket；非主干 resident 模块由独立路径常驻训练。
  parameter_bucket_bytes = [
    master_store.bucket_storage(bucket.index).numel()
    for bucket in master_store.bucket_layout.buckets
    if bucket.layer_indices
  ]
  # 必须能看到主干参数 bucket。
  if not parameter_bucket_bytes:
    raise RuntimeError("Cannot derive training schedule: master store has no backbone parameter buckets")
  # max_bucket_bytes 是单个 bucket 最坏驻留字节，用它推导可同时驻留的 bucket 数。
  max_bucket_bytes = max(parameter_bucket_bytes)
  max_current_layer_bytes = _max_backbone_layer_window_bytes(master_store, layer_count=1)
  if max_resident_parameter_bytes is None or max_resident_parameter_bytes <= 0:
    resident_slots = _auto_resident_bucket_slots(
      max_bucket_bytes=max_bucket_bytes,
      max_current_layer_bytes=max_current_layer_bytes,
      bucket_count=len(parameter_bucket_bytes),
    )
  else:
    # 当前 layer entry 仍会一次 materialize 一个 layer 的所有 byte buckets。
    required_single_window_bytes = max(max_bucket_bytes, max_current_layer_bytes)
    if max_resident_parameter_bytes < required_single_window_bytes:
      raise RuntimeError(
        "max resident parameter budget is smaller than one resident parameter window: "
        f"budget={max_resident_parameter_bytes} required={required_single_window_bytes}"
      )
    # 用最大 bucket 做保守估算，保证任意 slot 组合不超过用户预算。
    resident_slots = max(1, max_resident_parameter_bytes // max_bucket_bytes)
  # 参数传输以 byte bucket 为单位；Qwen layer entry 仍用单层 chunk 触发 materialize。
  chunk_layers = 1
  # prefetch_distance 是剩余 slot 可容纳的 future bucket 数。
  prefetch_distance = max(0, resident_slots - chunk_layers)
  # Checkpoint segment is capped by actual bucket pressure: resident_slots must hold all buckets in the recompute segment.
  max_buckets_per_layer = _max_backbone_layer_bucket_count(master_store)
  checkpoint_slot_layers = max(1, resident_slots // max_buckets_per_layer)
  checkpoint_layers = max(1, min(base_schedule.checkpoint_recompute_layers, checkpoint_slot_layers))
  return TrainingScheduleConfig(
    num_layers=base_schedule.num_layers,
    gpu_resident_chunk_layers=chunk_layers,
    checkpoint_recompute_layers=checkpoint_layers,
    h2d_prefetch_distance_layers=prefetch_distance,
    gradient_accumulation_steps=base_schedule.gradient_accumulation_steps,
    layer_types=base_schedule.layer_types,
  )


def _auto_resident_bucket_slots(
  *,
  max_bucket_bytes: int,
  max_current_layer_bytes: int,
  bucket_count: int,
) -> int:
  if max_bucket_bytes <= 0:
    raise ValueError("max_bucket_bytes must be positive")
  if bucket_count <= 0:
    raise ValueError("bucket_count must be positive")
  slots_for_one_layer = max(1, (int(max_current_layer_bytes) + int(max_bucket_bytes) - 1) // int(max_bucket_bytes))
  slots_for_auto_budget = max(1, int(DEFAULT_AUTO_RESIDENT_PARAMETER_BYTES) // int(max_bucket_bytes))
  target_slots = max(slots_for_one_layer + 1, slots_for_auto_budget)
  return max(1, min(int(bucket_count), int(target_slots)))

def _resolve_pinned_host_parameter_budget_if_possible(
  args: argparse.Namespace,
  config: TrainingRuntimeConfig,
  master_store: object,
) -> int | None:
  if not isinstance(master_store, CpuMasterParameterStore):
    return None
  if args.device != "cuda":
    return None
  transfer_buffers = _estimate_pinned_transfer_buffer_bytes(
    master_store,
    config.schedule,
    lora_rank=args.lora_rank,
  )
  loaded_host_param_bytes = sum(
    master_store.tensor(name).numel() * master_store.tensor(name).element_size()
    for name in master_store.names
  )
  available_ram = _current_available_cpu_ram_bytes()
  host_param_budget_target = min(
    loaded_host_param_bytes,
    DEFAULT_AUTO_PINNED_HOST_PARAM_BYTES,
    max(0, available_ram - transfer_buffers - _gb_to_bytes(4.0)),
  )
  effective_budget = transfer_buffers + host_param_budget_target
  pinned_runtime_margin = min(
    max(0, available_ram - effective_budget),
    _runtime_pinned_memory_margin_bytes(
      effective_budget + _gb_to_bytes(4.0),
      minimum_required_bytes=transfer_buffers,
    ),
  )
  resolved_pinned_budget = effective_budget + pinned_runtime_margin
  if effective_budget < transfer_buffers:
    raise RuntimeError(
      "Requested pinned memory budget is below required transfer buffers: "
      f"requested={effective_budget} required={transfer_buffers}"
    )
  host_param_budget = max(0, min(host_param_budget_target, effective_budget - transfer_buffers))
  print(
    "pinned_memory_budget_resolved="
    "mode:auto_capped,"
    f"bytes:{resolved_pinned_budget},"
    f"gib:{resolved_pinned_budget / 1024**3:.3f}"
  )
  if pinned_runtime_margin > 0:
    print(
      "pinned_memory_runtime_margin="
      f"bytes:{pinned_runtime_margin},"
      f"gib:{pinned_runtime_margin / 1024**3:.3f}"
    )
  print(
    "pinned_transfer_buffers_estimated="
    f"bytes:{transfer_buffers},"
    f"gib:{transfer_buffers / 1024**3:.3f}"
  )
  print(
    "pinned_host_param_budget="
    f"bytes:{host_param_budget},"
    f"gib:{host_param_budget / 1024**3:.3f}"
  )
  return host_param_budget


def _estimate_pinned_transfer_buffer_bytes(
  master_store: CpuMasterParameterStore,
  schedule: TrainingScheduleConfig,
  *,
  lora_rank: int,
) -> int:
  bucket_sizes = sorted(
    (
      master_store.bucket_storage(bucket.index).numel()
      for bucket in master_store.bucket_layout.buckets
      if bucket.layer_indices
    ),
    reverse=True,
  )
  if not bucket_sizes:
    return 512 * 1024**2
  h2d_stage_slots = estimate_h2d_staging_bucket_slots(schedule)
  h2d_stage_bytes = sum(bucket_sizes[: max(1, min(h2d_stage_slots, len(bucket_sizes)))])
  resident_gradient_bytes = _estimate_resident_trainable_buffer_bytes(master_store, lora_rank=lora_rank, element_size=2)
  resident_reload_stage_bytes = _estimate_resident_trainable_buffer_bytes(master_store, lora_rank=lora_rank, element_size=2)
  metadata_bytes = 512 * 1024**2
  return int(h2d_stage_bytes + resident_gradient_bytes + resident_reload_stage_bytes + metadata_bytes)


def _estimate_resident_trainable_buffer_bytes(
  master_store: CpuMasterParameterStore,
  *,
  lora_rank: int,
  element_size: int,
) -> int:
  qwen_non_backbone_bytes = sum(
    master_store.tensor(name).numel() * int(element_size)
    for name in master_store.names
    if _is_qwen_resident_trainable_name(str(name))
  )
  lora_bytes = _estimate_qwen_qkv_lora_parameter_bytes(master_store, lora_rank=lora_rank, element_size=element_size)
  return int(qwen_non_backbone_bytes + lora_bytes)


def _is_qwen_resident_trainable_name(name: str) -> bool:
  return ".language_model.layers." not in name

def _estimate_qwen_qkv_lora_parameter_bytes(
  master_store: CpuMasterParameterStore,
  *,
  lora_rank: int,
  element_size: int,
) -> int:
  if lora_rank <= 0:
    raise ValueError("lora_rank must be positive")
  total_elements = 0
  suffixes = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
  )
  for name in master_store.names:
    if not str(name).endswith(suffixes):
      continue
    tensor = master_store.tensor(name)
    if tensor.ndim != 2:
      continue
    out_features, in_features = int(tensor.shape[0]), int(tensor.shape[1])
    total_elements += int(lora_rank) * (in_features + out_features)
  return int(total_elements) * int(element_size)


def _current_available_cpu_ram_bytes() -> int:
  return int(psutil.virtual_memory().available)


def _apply_pinned_host_parameter_plan_if_possible(
  args: argparse.Namespace,
  config: TrainingRuntimeConfig,
  master_store: object,
  pinned_host_param_budget_bytes: int | None,
) -> None:
  if args.device != "cuda":
    return
  if not isinstance(master_store, CpuMasterParameterStore):
    return
  if pinned_host_param_budget_bytes is None:
    raise RuntimeError("CUDA production training requires a pinned host parameter budget")
  host_param_budget = int(pinned_host_param_budget_bytes)
  if host_param_budget <= 0:
    print("pinned_host_params_applied=bytes:0,tensors:0,skipped_bytes:0,skipped_tensors:0")
    return
  plan = master_store.plan_pinning_by_budget(
    host_param_budget,
    preferred_layer_indices=_preferred_pinned_layer_order(args, config),
  )
  applied = master_store.pin_by_plan(plan)
  print(
    "pinned_host_params_applied="
    f"bytes:{applied.pinned_bytes},"
    f"tensors:{len(applied.names)},"
    f"skipped_bytes:{applied.skipped_bytes},"
    f"skipped_tensors:{len(applied.skipped_names)}"
  )


def _preferred_pinned_layer_order(args: argparse.Namespace, config: TrainingRuntimeConfig) -> tuple[int, ...]:
  del args
  num_layers = int(config.schedule.num_layers)
  if num_layers <= 0:
    return ()
  return tuple(range(num_layers))


def _load_production_backbone_master_store(
  args: argparse.Namespace,
  config: TrainingRuntimeConfig,
  *,
  dtype: torch.dtype,
) -> tuple[CpuMasterParameterStore | None, str, ProductionCheckpointMetadata | None]:
  resume_root = args.resume_from or config.output_dir
  resume_artifact = _resolve_production_resume_artifact(resume_root)
  if resume_artifact is not None:
    return load_parameter_store_safetensors(_qwen_weight_file_from_artifact(resume_artifact), dtype=dtype), "full_artifact", resume_artifact

  # LoRA production training freezes the Qwen base backbone, but forward/backward still needs those weights every step.
  # Load the frozen backbone once into a contiguous CPU bucket store so resident manager can use bucket H2D transfer slots.
  manifest = build_safetensors_manifest(config.model_path)
  store = load_cpu_master_store_from_safetensors(
    manifest,
    layer_indices=range(config.schedule.num_layers),
    dtype=dtype,
    model_name_prefix="qwen.",
  )
  return store, "base_model_bucket_store", None

def _qwen_hidden_size_from_config(model_path: Path) -> int:
  return int(_qwen_text_config(model_path).get("hidden_size", 2048))


def _qwen_text_config(model_path: Path) -> dict[str, Any]:
  config_path = Path(model_path) / "config.json"
  if not config_path.exists():
    return {}
  data = json.loads(config_path.read_text(encoding="utf-8"))
  for container in (
    data,
    data.get("text_config") if isinstance(data.get("text_config"), dict) else None,
    data.get("llm_config") if isinstance(data.get("llm_config"), dict) else None,
  ):
    if not isinstance(container, dict):
      continue
    if "hidden_size" in container or "head_dim" in container or "num_key_value_heads" in container:
      return dict(container)
  return {}


def _qwen_linear_cache_spec_from_text_config(
  text_config: dict[str, Any],
  *,
  schedule: TrainingScheduleConfig,
  batch_size: int,
  device: torch.device | str,
  conv_dtype: torch.dtype,
) -> QwenLinearAttentionCacheSpec | None:
  linear_layer_count = sum(1 for layer_type in schedule.layer_types if layer_type == "linear_attention")
  if linear_layer_count <= 0:
    return None
  linear_num_key_heads = int(text_config.get("linear_num_key_heads", 16))
  linear_num_value_heads = int(text_config.get("linear_num_value_heads", 32))
  linear_key_head_dim = int(text_config.get("linear_key_head_dim", 128))
  linear_value_head_dim = int(text_config.get("linear_value_head_dim", 128))
  conv_kernel_size = int(text_config.get("linear_conv_kernel_dim", 4))
  key_dim = linear_num_key_heads * linear_key_head_dim
  value_dim = linear_num_value_heads * linear_value_head_dim
  conv_dim = key_dim * 2 + value_dim
  return QwenLinearAttentionCacheSpec(
    layer_count=linear_layer_count,
    batch_size=batch_size,
    conv_dim=conv_dim,
    conv_kernel_size=conv_kernel_size,
    num_value_heads=linear_num_value_heads,
    key_head_dim=linear_key_head_dim,
    value_head_dim=linear_value_head_dim,
    conv_dtype=conv_dtype,
    recurrent_dtype=torch.float32,
    device=device,
  )


def _save_production_session_artifact(
  *,
  output_dir: Path,
  artifact_type: str,
  completed_epochs: int,
  target_epochs: int,
  model_path: Path,
  master_store: CpuMasterParameterStore,
  resident_training_state: dict[str, Any],
  tokenizer: object,
  config: TrainingRuntimeConfig,
  current_epoch_step: int = 0,
  global_step: int = 0,
  epoch_steps: int | None = None,
  reusable_prefix_state: object | None = None,
  lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
) -> ProductionCheckpointMetadata:
  _overlay_resident_qwen_visual_state(master_store, resident_training_state)
  artifact_dir = production_checkpoint_dir(
    output_dir,
    completed_epochs=completed_epochs,
    artifact_type=artifact_type,
    global_step=global_step if artifact_type == FULL_STEP_CHECKPOINT else None,
  )
  qwen_weights = save_parameter_store_safetensors(artifact_dir / "qwen_model.safetensors", master_store)
  weight_files: list[Path] = [qwen_weights]
  module_state = resident_training_state.get("module_state")
  has_memory_encoder = False
  has_memory_bridge = False
  if isinstance(module_state, dict) and module_state:
    resident_weights = save_tensor_state_safetensors(artifact_dir / "gui_resident_modules.safetensors", module_state)
    weight_files.append(resident_weights)
    has_memory_encoder = any(str(name).startswith("memory_encoder.") for name in module_state)
    has_memory_bridge = any(str(name).startswith("memory_bridge.") for name in module_state)
  continuous_cache_state: dict[str, Any] | None = None
  if reusable_prefix_state is not None:
    cache_tensors, cache_metadata = snapshot_qwen_reusable_prefix_state(reusable_prefix_state)
    cache_weights = save_tensor_state_safetensors(artifact_dir / "qwen_continuous_cache_state.safetensors", cache_tensors)
    weight_files.append(cache_weights)
    continuous_cache_state = {
      **cache_metadata,
      "file": cache_weights.name,
    }
  elif artifact_type == FULL_STEP_CHECKPOINT and current_epoch_step > 0:
    raise RuntimeError("full step checkpoint inside an unfinished epoch requires reusable_prefix_state")
  _copy_tokenizer_files(model_path, artifact_dir / "tokenizer")
  full_weight_coverage = _qwen_store_covers_base_manifest(model_path, master_store) and has_memory_encoder and has_memory_bridge
  manifest_path = save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=artifact_type,
    completed_epochs=completed_epochs,
    global_step=global_step,
    target_epochs=target_epochs,
    weight_files=weight_files,
    full_weight_coverage=full_weight_coverage,
    training_state={
      "completed_epochs": completed_epochs,
      "current_epoch_step": current_epoch_step,
      "epoch_position_step": current_epoch_step,
      "current_epoch_sequence_position": current_epoch_step,
      "epoch_steps_at_save": epoch_steps,
      "global_step": global_step,
      "continuous_cache_state": continuous_cache_state,
      "lora_rank": int(lora_rank),
      "gpu_resident_chunk_layers": config.schedule.gpu_resident_chunk_layers,
      "checkpoint_recompute_layers": config.schedule.checkpoint_recompute_layers,
      "optimizer_state_location": "cpu",
      "qwen_parameter_count": master_store.summary().total_params,
      "resident_parameter_count": int(resident_training_state.get("parameter_count", 0)),
    },
    tokenizer=_tokenizer_manifest_info(tokenizer),
    base_model_path=model_path,
    final_vocab_size=FINAL_VOCAB_SIZE,
    embedding_rows=_store_first_dim(master_store, "qwen.model.language_model.embed_tokens.weight"),
    lm_head_rows=_store_first_dim(master_store, "qwen.lm_head.weight"),
  )
  return load_production_checkpoint_manifest(manifest_path)


def _qwen_weight_file_from_artifact(artifact: ProductionCheckpointMetadata) -> Path:
  for path in artifact.weight_files:
    if path.name == "qwen_model.safetensors":
      return path
  return artifact.weight_files[0]


def _resident_weight_file_from_artifact(artifact: ProductionCheckpointMetadata) -> Path | None:
  for path in artifact.weight_files:
    if path.name == "gui_resident_modules.safetensors":
      return path
  return None


def _resident_training_state_from_artifact(
  artifact: ProductionCheckpointMetadata,
  *,
  dtype: torch.dtype,
) -> dict[str, Any]:
  resident_weights = _resident_weight_file_from_artifact(artifact)
  if resident_weights is None:
    return {}
  module_state = load_tensor_state_safetensors(resident_weights, dtype=dtype)
  return {
    "module_state": module_state,
    "parameter_names": tuple(module_state),
    "parameter_count": sum(tensor.numel() for tensor in module_state.values()),
  }


def _continuous_cache_file_from_artifact(artifact: ProductionCheckpointMetadata) -> Path | None:
  cache_state = artifact.training_state.get("continuous_cache_state")
  if isinstance(cache_state, dict):
    raw_file = cache_state.get("file")
    if raw_file:
      path = artifact.artifact_dir / Path(str(raw_file))
      if path.exists() and path.is_file():
        return path
  for path in artifact.weight_files:
    if path.name == "qwen_continuous_cache_state.safetensors":
      return path
  return None


def _load_reusable_prefix_state_from_artifact(
  artifact: ProductionCheckpointMetadata,
  *,
  device: torch.device | str,
  max_context_tokens: int,
  micro_batch_size: int,
  cache_block_size_tokens: int,
) -> object | None:
  cache_state = artifact.training_state.get("continuous_cache_state")
  if not isinstance(cache_state, dict):
    return None
  cache_file = _continuous_cache_file_from_artifact(artifact)
  if cache_file is None:
    return None
  if max_context_tokens <= 0:
    raise ValueError("max_context_tokens must be positive")
  if micro_batch_size <= 0:
    raise ValueError("micro_batch_size must be positive")
  if cache_block_size_tokens <= 0:
    raise ValueError("cache_block_size_tokens must be positive")
  tensors = load_tensor_state_safetensors(cache_file)
  committed_blocks = max(1, int(cache_state.get("full_kv_committed_block_count", 1)))
  max_context_blocks = (max_context_tokens + cache_block_size_tokens - 1) // cache_block_size_tokens
  additional_full_kv_blocks = max(0, max_context_blocks * max(1, micro_batch_size) - committed_blocks)
  return restore_qwen_reusable_prefix_state(
    tensors,
    cache_state,
    device=device,
    additional_full_kv_blocks=additional_full_kv_blocks,
  )


def _resume_epoch_position_from_artifact(
  artifact: ProductionCheckpointMetadata | None,
) -> tuple[int, int]:
  if artifact is None:
    return 0, 0
  completed_epochs = max(0, int(getattr(artifact, "completed_epochs", 0) or 0))
  state = getattr(artifact, "training_state", {}) or {}
  if not isinstance(state, dict):
    return completed_epochs, 0
  raw_step = state.get("current_epoch_step", state.get("epoch_position_step", 0))
  try:
    current_epoch_step = int(raw_step)
  except (TypeError, ValueError):
    current_epoch_step = 0
  return completed_epochs, max(0, current_epoch_step)


def _overlay_resident_qwen_visual_state(
  master_store: CpuMasterParameterStore,
  resident_training_state: dict[str, Any],
) -> None:
  mapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING
  module_state = resident_training_state.get("module_state")
  if not isinstance(module_state, dict):
    return
  master_names = set(master_store.names)
  for name, tensor in module_state.items():
    if not isinstance(tensor, torch.Tensor):
      continue
    if not str(name).startswith("qwen_visual."):
      continue
    master_name = mapping.resident_qwen_visual_name_to_model_parameter(str(name))
    if master_name is None:
      continue
    if master_name not in master_names:
      continue
    target = master_store.tensor(master_name)
    if tuple(target.shape) != tuple(tensor.shape):
      continue
    target.copy_(tensor.to(dtype=target.dtype, device="cpu"))


def _qwen_store_covers_base_manifest(model_path: Path, store: CpuMasterParameterStore) -> bool:
  manifest = build_safetensors_manifest(model_path, read_metadata=False)
  mapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING
  expected = {mapping.model_parameter_name(name) for name in manifest.names}
  return expected.issubset(set(store.names))


def _copy_tokenizer_files(model_path: Path, target_dir: Path) -> None:
  target_dir.mkdir(parents=True, exist_ok=True)
  for name in (
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
  ):
    source = model_path / name
    if source.exists() and source.is_file():
      shutil.copy2(source, target_dir / name)


def _tokenizer_manifest_info(tokenizer: object) -> dict[str, Any]:
  vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else None
  return {
    "final_vocab_size": FINAL_VOCAB_SIZE,
    "tokenizer_vocab_size": vocab_size,
    "tokenizer_vocab_hash": "not_computed",
    "added_tokens_hash": "not_computed",
    "gui_token_schema_version": "2026-06-07-v0.1",
    "openpilot_like_visual_token_schema_version": "2026-06-13-v0.1",
    "qwen_chat_multimodal_token_compatibility": "requires-sequence-inspection-test",
  }


def _store_first_dim(store: CpuMasterParameterStore, name: str) -> int | None:
  if name not in set(store.names):
    return None
  shape = tuple(store.tensor(name).shape)
  return int(shape[0]) if shape else None


def _resolve_production_resume_artifact(path: str | Path | None) -> ProductionCheckpointMetadata | None:
  if path is None:
    return None
  resolved = Path(path)
  manifest_path = resolved if resolved.name == "guipilot_production_manifest.json" else resolved / "guipilot_production_manifest.json"
  if manifest_path.exists() and verify_production_checkpoint_manifest(manifest_path):
    return load_production_checkpoint_manifest(manifest_path)
  return find_latest_verified_production_checkpoint(resolved)


def _run_qwen_dataset_inspect_backend(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  if _dataset_path_from_args(args) is None:
    raise ValueError("dataset-inspect requires --text-pair-jsonl, --gui-action-jsonl, or --recording-session-dir")
  dataset = _load_dataset_records_from_args(args)
  cycler = _build_text_pair_cycler_from_args(args, config)
  if cycler is None:
    raise RuntimeError("dataset-inspect failed to build a dataset cycler")
  first_batch = cycler.batch_for_step(0)

  print("qwen_backend_mode=dataset-inspect")
  print(f"qwen_dataset_source={dataset.source}")
  print(f"qwen_dataset_path={dataset.path}")
  print(f"qwen_dataset_records={dataset.record_count}")
  print(f"qwen_dataset_target_chunks={len(cycler.plan)}")
  print(f"qwen_dataset_first_line={dataset.first_line}")
  print(f"qwen_dataset_last_line={dataset.last_line}")
  print(f"qwen_dataset_first_batch_input_shape={tuple(first_batch.input_ids.shape)}")
  print(f"qwen_dataset_first_batch_label_shape={tuple(first_batch.labels.shape)}")
  print(f"qwen_dataset_first_batch_attention_shape={tuple(first_batch.attention_mask.shape)}")
  print(f"qwen_dataset_first_batch_context_lengths={first_batch.context_lengths}")
  print(f"qwen_dataset_first_batch_target_lengths={first_batch.target_lengths}")
  print(f"qwen_dataset_first_batch_target_chunk_starts={first_batch.target_chunk_starts}")
  print(f"qwen_dataset_first_batch_history_shape={None if first_batch.history_clips is None else tuple(first_batch.history_clips.shape)}")
  print(f"qwen_dataset_first_batch_frame_indices={None if first_batch.frame_indices is None else tuple(tuple(row) for row in first_batch.frame_indices.tolist())}")
  print(f"qwen_dataset_first_batch_dt_buckets={None if first_batch.dt_buckets is None else tuple(tuple(row) for row in first_batch.dt_buckets.tolist())}")
  print(f"qwen_dataset_first_batch_pixel_values_shape={None if first_batch.pixel_values is None else tuple(first_batch.pixel_values.shape)}")
  print(f"qwen_dataset_first_batch_image_grid_thw={None if first_batch.image_grid_thw is None else tuple(tuple(row) for row in first_batch.image_grid_thw.tolist())}")
  print(f"qwen_dataset_first_batch_mm_token_type_shape={None if first_batch.mm_token_type_ids is None else tuple(first_batch.mm_token_type_ids.shape)}")
  print(f"qwen_dataset_first_batch_mm_image_tokens={0 if first_batch.mm_token_type_ids is None else int((first_batch.mm_token_type_ids == 1).sum().item())}")
  print("qwen_dataset_inspect=ok")
  return 0


def _gb_to_bytes(value: float) -> int:
  return int(value * 1024**3)


def _max_resident_parameter_bytes(config: TrainingRuntimeConfig) -> int | None:
  # 0 表示自动推导，不设置硬上限。
  if config.max_resident_parameter_gb <= 0:
    return None
  return _gb_to_bytes(config.max_resident_parameter_gb)


def _runtime_pinned_memory_margin_bytes(
  budget_bytes: int,
  *,
  minimum_required_bytes: int,
) -> int:
  if budget_bytes <= minimum_required_bytes:
    return 0
  desired = max(_gb_to_bytes(4.0), int(budget_bytes * 0.10))
  return max(0, min(desired, budget_bytes - minimum_required_bytes))


def _train_profile_enabled() -> bool:
  value = os.environ.get("GUIPILOT_TRAIN_PROFILE", "")
  return value.strip().lower() not in ("", "0", "false", "no", "off")


@contextlib.contextmanager
def _temporary_training_profile_env(args: argparse.Namespace) -> Iterator[None]:
  keys = (
    "GUIPILOT_TRAIN_PROFILE",
    "GUIPILOT_TRAIN_LAYER_PROFILE",
    "GUIPILOT_TRAIN_PROFILE_STEPS",
  )
  previous = {key: os.environ.get(key) for key in keys}
  try:
    if bool(getattr(args, "debug_profile", False)) or bool(getattr(args, "layer_profile", False)):
      os.environ["GUIPILOT_TRAIN_PROFILE"] = "1"
      os.environ["GUIPILOT_TRAIN_PROFILE_STEPS"] = str(max(0, int(getattr(args, "profile_steps", 3))))
    if bool(getattr(args, "layer_profile", False)):
      os.environ["GUIPILOT_TRAIN_LAYER_PROFILE"] = "1"
    yield
  finally:
    for key, value in previous.items():
      if value is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = value


def _print_train_profile_stage(stage: str, start: float, *, enabled: bool) -> None:
  if not enabled:
    return
  print(f"train_profile=stage:{stage},seconds:{time.perf_counter() - start:.6f}", flush=True)


def _build_text_pair_cycler_from_args(args: argparse.Namespace, config: TrainingRuntimeConfig) -> TextPairBatchCycler | GuiActionBatchCycler | None:
  if _dataset_path_from_args(args) is None:
    return None
  if args.gui_action_jsonl is not None:
    records = load_gui_action_jsonl(args.gui_action_jsonl, limit=args.dataset_limit if args.dataset_limit > 0 else None)
    return GuiActionBatchCycler.from_samples(
      tuple(record.sample for record in records),
      root=args.gui_action_jsonl.parent,
      config=config.sequence,
    )
  if args.recording_session_dir is not None:
    records = _load_recording_session_action_records(args)
    return GuiActionBatchCycler.from_samples(
      tuple(record.sample for record in records),
      root=args.recording_session_dir,
      config=config.sequence,
    )
  dataset = _load_dataset_records_from_args(args)
  return TextPairBatchCycler.from_samples(dataset.samples, config.sequence)


def _text_pair_batch_source(args: argparse.Namespace) -> str:
  if args.gui_action_jsonl is not None:
    return "gui-action-jsonl"
  if args.recording_session_dir is not None:
    return "recording-session"
  if args.text_pair_jsonl is not None:
    return "text-pair-jsonl"
  return "none"


@dataclass(frozen=True, slots=True)
class _LoadedDataset:
  source: str
  path: Path
  record_count: int
  first_line: int
  last_line: int
  samples: tuple


@dataclass(frozen=True, slots=True)
class _RecordingSessionDatasetRecord:
  line_number: int
  sample: object


def _dataset_path_from_args(args: argparse.Namespace) -> Path | None:
  return args.gui_action_jsonl or args.text_pair_jsonl or args.recording_session_dir


def _load_dataset_records_from_args(args: argparse.Namespace) -> _LoadedDataset:
  limit = args.dataset_limit if args.dataset_limit > 0 else None
  if args.gui_action_jsonl is not None:
    records = load_gui_action_jsonl(args.gui_action_jsonl, limit=limit)
    samples = tuple(record.sample.to_text_pair_sample() for record in records)
    return _LoadedDataset(
      source="gui-action-jsonl",
      path=args.gui_action_jsonl,
      record_count=len(records),
      first_line=records[0].line_number,
      last_line=records[-1].line_number,
      samples=samples,
    )
  if args.recording_session_dir is not None:
    records = _load_recording_session_action_records(args)
    samples = tuple(record.sample.to_text_pair_sample() for record in records)
    return _LoadedDataset(
      source="recording-session",
      path=args.recording_session_dir,
      record_count=len(records),
      first_line=records[0].line_number,
      last_line=records[-1].line_number,
      samples=samples,
    )
  if args.text_pair_jsonl is not None:
    records = load_text_pair_jsonl(args.text_pair_jsonl, limit=limit)
    samples = tuple(record.sample for record in records)
    return _LoadedDataset(
      source="text-pair-jsonl",
      path=args.text_pair_jsonl,
      record_count=len(records),
      first_line=records[0].line_number,
      last_line=records[-1].line_number,
      samples=samples,
    )
  raise ValueError("dataset source is required: --text-pair-jsonl, --gui-action-jsonl, or --recording-session-dir")


def _load_recording_session_action_records(args: argparse.Namespace):
  limit = args.dataset_limit if args.dataset_limit > 0 else None
  records = tuple(iter_recording_session_action_records(args.recording_session_dir))
  if limit is not None:
    records = records[:limit]
  if not records:
    raise ValueError(f"{args.recording_session_dir} contains no recording session action records")
  return tuple(
    _RecordingSessionDatasetRecord(
      line_number=record.step_index + 1,
      sample=record.to_gui_action_sample(),
    )
    for record in records
  )


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
  return torch.device(device)


if __name__ == "__main__":
  raise SystemExit(main())
