from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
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
from guipilot.training.config import DEFAULT_PINNED_FROZEN_PARAMETER_GB, TrainingRuntimeConfig
from guipilot.training.non_backbone import load_qwen_non_backbone_resident
from guipilot.training.production_checkpoint import (
  FULL_EPOCH_CHECKPOINT,
  FULL_STEP_CHECKPOINT,
  ProductionCheckpointMetadata,
  find_latest_verified_production_checkpoint,
  load_production_checkpoint_manifest,
  load_tensor_state_safetensors,
  production_checkpoint_dir,
  prune_previous_verified_step_checkpoints,
  save_parameter_store_hf_folder,
  save_production_checkpoint_manifest,
  save_tensor_state_safetensors,
  verify_production_checkpoint_manifest,
)
from guipilot.training.layers import parameter_layer_index
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec
from guipilot.training.continuous_batch import QwenLinearAttentionCacheSpec
from guipilot.training.qwen_lora_resident_training import (
  restore_qwen_reusable_prefix_state,
  snapshot_qwen_reusable_prefix_state,
  train_qwen_lora_resident_schedule,
)
from guipilot.training.safetensors_manifest import build_safetensors_manifest
from guipilot.training.schedule import TrainingScheduleConfig


LOG = logging.getLogger("guipilot.training")
_CLI_LOG_HANDLER_MARKER = "_guipilot_training_cli_handler"


def _configure_training_logging(*, debug: bool = False) -> None:
  # CLI 每次启动都把 logger 绑定到当前 stdout，保证 GUI 子进程和 pytest capsys 都能捕获输出。
  for handler in tuple(LOG.handlers):
    if getattr(handler, _CLI_LOG_HANDLER_MARKER, False):
      LOG.removeHandler(handler)
      handler.close()
  handler = logging.StreamHandler(sys.stdout)
  setattr(handler, _CLI_LOG_HANDLER_MARKER, True)
  handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%H:%M:%S"))
  LOG.addHandler(handler)
  LOG.setLevel(logging.DEBUG if debug else logging.INFO)
  LOG.propagate = False


def _ensure_training_logging(*, debug: bool = False) -> None:
  # backend 可能被测试或 GUI 多次直接调用，每次都重新绑定当前 stdout。
  _configure_training_logging(debug=debug)


def _log_line(message: str) -> None:
  # 保留原有 key=value 消息体，GUI 仍可按子串识别训练状态。
  LOG.info("%s", message)


def _log_kv(key: str, value: Any) -> None:
  # 单项 key=value 输出用于 CLI/GUI 解析和人工阅读。
  _log_line(f"{key}={value}")


def _format_loss_summary(loss_segments: tuple[tuple[float, ...], ...]) -> str:
  # 最终日志只输出 loss 摘要，避免长训练结束时把全部 step loss 列表刷到 CLI。
  flat = [float(loss) for segment in loss_segments for loss in segment]
  if not flat:
    return "segments:0,steps:0"
  return (
    f"segments:{len(loss_segments)},"
    f"steps:{len(flat)},"
    f"first:{flat[0]:.6f},"
    f"last:{flat[-1]:.6f},"
    f"min:{min(flat):.6f},"
    f"max:{max(flat):.6f}"
  )


def _format_loss_segment_summary(index: int, losses: tuple[float, ...]) -> str:
  # 每个固定保存 segment 输出一条短摘要，方便判断保存前后 loss 走势。
  if not losses:
    return f"index:{index},steps:0"
  values = [float(loss) for loss in losses]
  return (
    f"index:{index},"
    f"steps:{len(values)},"
    f"first:{values[0]:.6f},"
    f"last:{values[-1]:.6f},"
    f"min:{min(values):.6f},"
    f"max:{max(values):.6f}"
  )


def _log_training_start_config(args: argparse.Namespace, config: TrainingRuntimeConfig) -> None:
  # 启动摘要只打印影响训练行为的关键配置，避免面试演示时刷屏。
  effective_continuous_cache_adapter = args.use_continuous_cache_adapter or args.qwen_mode == "production-session-train"
  rows = (
    ("model_path", config.model_path),
    ("output_dir", config.output_dir),
    ("backend", args.backend),
    ("qwen_mode", args.qwen_mode),
    ("device", args.device),
    ("session_dirs", [str(path) for path in args.session_dirs]),
    ("supervision_policy", args.supervision_policy),
    ("target_epochs", args.target_epochs),
    ("max_steps", args.max_steps),
    ("max_context_tokens", config.sequence.max_context_tokens),
    ("micro_batch_size", config.sequence.micro_batch_size),
    ("gradient_accumulation_steps", config.schedule.gradient_accumulation_steps),
    ("max_resident_parameter_gb", config.max_resident_parameter_gb),
    ("pinned_frozen_parameter_gb", config.pinned_frozen_parameter_gb),
    ("lora_rank", args.lora_rank),
    ("learning_rate", args.learning_rate),
    ("full_save_interval_steps", args.full_save_interval_steps),
    ("continuous_cache_adapter", effective_continuous_cache_adapter),
    ("continuous_cache_block_size_tokens", args.continuous_cache_block_size_tokens),
    ("metrics_jsonl", args.metrics_jsonl),
    ("debug_profile", args.debug_profile),
    ("layer_profile", args.layer_profile),
    ("resume_source", "model_path"),
  )
  LOG.info("GUI VLA training config")
  for key, value in rows:
    LOG.info("  %-38s %s", key + ":", value)
  if args.qwen_mode == "production-session-train":
    LOG.info("  %-38s %s", "resident_trainable_params:", "lora_qkv_plus_non_backbone")
    LOG.info("  %-38s %s", "resident_optimizer_state_location:", "cpu")
  else:
    LOG.info("  %-38s %s", "use_cpu_optimizer:", args.use_cpu_optimizer)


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
  parser.add_argument("--pinned-frozen-parameter-gb", type=float, default=DEFAULT_PINNED_FROZEN_PARAMETER_GB)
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
  if args.pinned_frozen_parameter_gb < 0:
    raise ValueError("pinned-frozen-parameter-gb cannot be negative")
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
    pinned_frozen_parameter_gb=args.pinned_frozen_parameter_gb,
    dry_run=args.dry_run,
  )
  config.validate()
  return config


def main(argv: list[str] | None = None) -> int:
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  config = config_from_args(args)
  _configure_training_logging(debug=bool(args.debug_profile or args.layer_profile))
  _log_training_start_config(args, config)

  if config.dry_run:
    return 0

  if args.backend == "qwen":
    with _temporary_training_profile_env(args):
      return _run_qwen_backend(args, config)

  raise SystemExit(f"Unsupported backend: {args.backend}")


def _run_qwen_backend(args: argparse.Namespace, config: TrainingRuntimeConfig) -> int:
  _ensure_training_logging(debug=bool(getattr(args, "debug_profile", False) or getattr(args, "layer_profile", False)))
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

  _log_line("qwen_backend_mode=production-session-inspect")
  _log_kv("qwen_production_session_count", len(summary.session_dirs))
  _log_kv("qwen_production_turn_count", summary.turn_count)
  _log_kv("qwen_production_included_turn_count", summary.included_turn_count)
  _log_kv("qwen_production_excluded_turn_count", summary.excluded_turn_count)
  _log_kv("qwen_production_keyframe_turn_count", summary.keyframe_turn_count)
  _log_kv("qwen_production_keyframe_included_turn_count", summary.keyframe_included_turn_count)
  _log_kv("qwen_production_total_duration_ms", summary.total_duration_ms)
  for boundary in summary.session_boundaries:
    _log_line(
      "qwen_production_session_boundary="
      f"index:{boundary.session_index},"
      f"id:{boundary.session_id},"
      f"start_ms:{boundary.start_ms},"
      f"end_ms:{boundary.end_ms},"
      f"steps:{boundary.step_count},"
      f"transitions:{boundary.transition_count},"
      f"path:{boundary.session_dir}"
    )
  _log_kv("qwen_production_sample_count", len(cycler.samples))
  _log_kv("qwen_production_first_batch_input_shape", tuple(first_batch.input_ids.shape))
  _log_kv("qwen_production_first_batch_label_shape", tuple(first_batch.labels.shape))
  _log_kv("qwen_production_first_batch_attention_shape", tuple(first_batch.attention_mask.shape))
  _log_kv("qwen_production_first_batch_context_lengths", first_batch.context_lengths)
  _log_kv("qwen_production_first_batch_target_lengths", first_batch.target_lengths)
  _log_kv("qwen_production_first_batch_supervised_tokens", int((first_batch.labels != config.sequence.ignore_index).sum().item()))
  _log_kv("qwen_production_first_batch_history_shape", None if first_batch.history_clips is None else tuple(first_batch.history_clips.shape))
  _log_kv("qwen_production_first_batch_pixel_values_shape", None if first_batch.pixel_values is None else tuple(first_batch.pixel_values.shape))
  _log_kv("qwen_production_first_batch_image_grid_thw", None if first_batch.image_grid_thw is None else tuple(tuple(row) for row in first_batch.image_grid_thw.tolist()))
  _log_kv("qwen_production_first_batch_mm_image_tokens", 0 if first_batch.mm_token_type_ids is None else int((first_batch.mm_token_type_ids == 1).sum().item()))
  _log_line("qwen_production_session_inspect=ok")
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
  _ensure_training_logging(debug=bool(getattr(args, "debug_profile", False) or getattr(args, "layer_profile", False)))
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
  resume_artifact = _resolve_production_resume_artifact(config.model_path)
  if resume_artifact is not None:
    parameter_source = "model_path_production_artifact"
  else:
    parameter_source = "model_path_base_model"
  _print_train_profile_stage("startup.resolve_parameter_source", stage_start, enabled=profile_enabled)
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
  _log_kv("qwen_production_supervision_policy", args.supervision_policy)
  _log_kv("qwen_production_sample_count", len(cycler.samples))
  _log_kv("qwen_production_epoch_steps", epoch_steps)
  completed_epochs, resume_epoch_step = _resume_epoch_position_from_artifact(resume_artifact)
  if resume_epoch_step >= epoch_steps and epoch_steps > 0:
    original_completed_epochs = completed_epochs
    original_resume_epoch_step = resume_epoch_step
    completed_epochs += resume_epoch_step // epoch_steps
    resume_epoch_step = resume_epoch_step % epoch_steps
    _log_line(
      "qwen_production_resume_epoch_step_normalized=True,"
      f"completed_epochs:{original_completed_epochs}->{completed_epochs},"
      f"current_epoch_step:{original_resume_epoch_step}->{resume_epoch_step},"
      f"epoch_steps:{epoch_steps}"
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
  def on_fixed_step_complete(
    epoch: int,
    epoch_step: int,
    global_step: int,
    reusable_prefix_state: object | None,
    master_store: CpuMasterParameterStore,
  ) -> None:
    _log_line(
      "qwen_production_fixed_step_artifact=started,"
      f"epoch:{epoch},epoch_step:{epoch_step},step:{global_step},type:{FULL_STEP_CHECKPOINT}"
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
    _log_line(
      "qwen_production_fixed_step_artifact="
      f"finished,epoch:{epoch},epoch_step:{epoch_step},step:{global_step},"
      f"type:{FULL_STEP_CHECKPOINT},path:{metadata.artifact_dir},verified:{metadata.verified}"
    )
    if metadata.verified:
      prune_previous_verified_step_checkpoints(config.output_dir, keep=metadata)

  if total_steps <= 0:
    _log_line("qwen_backend_mode=production-session-train")
    _log_kv("qwen_production_session_dirs", [str(path) for path in args.session_dirs])
    _log_kv("qwen_production_parameter_source", parameter_source)
    _log_kv("qwen_production_resume_artifact", None if resume_artifact is None else resume_artifact.artifact_dir)
    _log_kv("qwen_production_resume_completed_epochs", completed_epochs)
    _log_kv("qwen_production_resume_epoch_step", resume_epoch_step)
    _log_kv("qwen_production_target_epochs", args.target_epochs)
    _log_kv("qwen_production_supervision_policy", args.supervision_policy)
    _log_kv("qwen_production_sample_count", len(cycler.samples))
    _log_kv("qwen_production_epoch_steps", epoch_steps)
    _log_kv("qwen_production_full_save_interval_steps", args.full_save_interval_steps)
    _log_kv("qwen_production_lora_rank", args.lora_rank)
    _log_line("qwen_production_continuous_cache_adapter=True")
    _log_kv("qwen_production_continuous_cache_block_size_tokens", args.continuous_cache_block_size_tokens)
    _log_line("qwen_production_requested_steps=0")
    if completed_epochs >= args.target_epochs:
      _log_line(
        "qwen_production_already_complete=True,"
        f"completed_epochs:{completed_epochs},target_epochs:{args.target_epochs},"
        "hint:set a larger --target-epochs to continue"
      )
    _log_line("qwen_production_session_train=noop")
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
    qat_routed_experts=args.qat_routed_experts,
    max_resident_parameter_bytes=_max_resident_parameter_bytes(config),
    pinned_frozen_parameter_bytes=_pinned_frozen_parameter_bytes(config),
    resident_training_state=resident_training_state,
    epoch_steps=epoch_steps,
    initial_completed_epochs=completed_epochs,
    initial_epoch_step=resume_epoch_step,
    metrics_total_target_steps=target_steps,
    on_epoch_complete=None,
    fixed_step_save_interval_steps=args.full_save_interval_steps,
    on_fixed_step_complete=on_fixed_step_complete if args.full_save_interval_steps > 0 else None,
    initial_reusable_prefix_state=initial_reusable_prefix_state,
    use_continuous_cache_adapter=True,
    continuous_cache_block_size_tokens=args.continuous_cache_block_size_tokens,
    lora_rank=args.lora_rank,
  )
  _print_train_profile_stage("train_loop.total", stage_start, enabled=profile_enabled)
  _print_train_profile_stage("startup_and_train.total", profile_start, enabled=profile_enabled)
  _log_line("qwen_backend_mode=production-session-train")
  _log_kv("qwen_production_session_dirs", [str(path) for path in args.session_dirs])
  _log_kv("qwen_production_parameter_source", parameter_source)
  _log_kv("qwen_production_resume_artifact", None if resume_artifact is None else resume_artifact.artifact_dir)
  _log_kv("qwen_production_resume_completed_epochs", completed_epochs)
  _log_kv("qwen_production_resume_epoch_step", resume_epoch_step)
  _log_kv("qwen_production_target_epochs", args.target_epochs)
  _log_kv("qwen_production_supervision_policy", args.supervision_policy)
  _log_kv("qwen_production_sample_count", len(cycler.samples))
  _log_kv("qwen_production_epoch_steps", epoch_steps)
  _log_kv("qwen_production_full_save_interval_steps", args.full_save_interval_steps)
  _log_kv("qwen_production_lora_rank", args.lora_rank)
  _log_line("qwen_production_continuous_cache_adapter=True")
  _log_kv("qwen_production_continuous_cache_block_size_tokens", args.continuous_cache_block_size_tokens)
  _log_kv("qwen_production_requested_steps", total_steps)
  _log_kv("qwen_production_step_segment_count", len(result.step_results))
  _log_kv("qwen_production_metrics_jsonl", result.metrics_path)
  _log_kv("qwen_production_saved_artifacts", [str(item.artifact_dir) for item in saved_artifacts])
  _log_kv("qwen_production_saved_artifacts_verified", [item.verified for item in saved_artifacts])
  _log_kv("qwen_production_loss_summary", _format_loss_summary(result.losses_by_step_segment))
  for segment_index, segment_losses in enumerate(result.losses_by_step_segment):
    _log_kv(
      "qwen_production_loss_segment",
      _format_loss_segment_summary(segment_index, segment_losses),
    )
  _log_line("qwen_production_session_train=ok")
  return 0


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
  artifact_dir = production_checkpoint_dir(
    output_dir,
    completed_epochs=completed_epochs,
    artifact_type=artifact_type,
    global_step=global_step if artifact_type == FULL_STEP_CHECKPOINT else None,
  )
  full_store = _build_full_production_parameter_store(master_store, resident_training_state)
  weight_files: list[Path] = list(
    save_parameter_store_hf_folder(
      artifact_dir,
      full_store,
      name_mapping=DEFAULT_QWEN_WEIGHT_NAME_MAPPING,
    )
  )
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
  _copy_model_metadata_files(model_path, artifact_dir)
  base_weight_coverage = _qwen_store_covers_base_manifest(model_path, full_store)
  gui_weight_coverage = _store_has_required_gui_resident_weights(full_store)
  full_weight_coverage = base_weight_coverage and gui_weight_coverage
  _log_line(
    "qwen_production_full_weight_coverage="
    f"base:{base_weight_coverage},"
    f"gui:{gui_weight_coverage},"
    f"full:{full_weight_coverage}"
  )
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
      "resident_bucket_slots": config.schedule.resident_bucket_slots,
      "checkpoint_recompute_layers": config.schedule.checkpoint_recompute_layers,
      "optimizer_state_location": "cpu",
      "qwen_parameter_count": full_store.summary().total_params,
      "resident_parameter_count": int(resident_training_state.get("parameter_count", 0)),
    },
    tokenizer=_tokenizer_manifest_info(tokenizer),
    base_model_path=model_path,
    final_vocab_size=FINAL_VOCAB_SIZE,
    embedding_rows=_store_first_dim(full_store, "qwen.model.language_model.embed_tokens.weight"),
    lm_head_rows=_store_first_dim(full_store, "qwen.lm_head.weight"),
  )
  return load_production_checkpoint_manifest(manifest_path)


def _build_full_production_parameter_store(
  backbone_store: CpuMasterParameterStore,
  resident_training_state: dict[str, Any],
) -> CpuMasterParameterStore:
  # tensors 先复制冻结主干 CPU bucket store；保存过程不能引用运行时可变 view。
  tensors = {
    name: backbone_store.tensor(name).detach().cpu().clone()
    for name in backbone_store.names
  }
  # specs 与 tensors 同步，后续新增 resident 参数会补自己的 spec。
  specs = {
    name: ParameterSpec(
      name=name,
      shape=tuple(tensor.shape),
      dtype=tensor.dtype,
      numel=int(tensor.numel()),
      layer_index=backbone_store.spec(name).layer_index,
      pinned=False,
    )
    for name, tensor in tensors.items()
  }
  # module_state 是 resident 训练参数快照，名字来自 _build_resident_non_backbone_modules 的 ModuleDict。
  module_state = resident_training_state.get("module_state")
  if not isinstance(module_state, dict):
    module_state = {}
  # 把 resident ModuleDict 名映射回完整 GuiVLAModel 参数名，然后并入同一个 full store。
  for module_name, tensor in module_state.items():
    if not isinstance(tensor, torch.Tensor):
      continue
    store_name = _resident_module_state_store_name(str(module_name))
    cpu_tensor = tensor.detach().cpu().clone()
    tensors[store_name] = cpu_tensor
    specs[store_name] = ParameterSpec(
      name=store_name,
      shape=tuple(cpu_tensor.shape),
      dtype=cpu_tensor.dtype,
      numel=int(cpu_tensor.numel()),
      layer_index=parameter_layer_index(store_name),
      pinned=False,
    )
  # 重新打包成连续 bucket，导出顺序沿用参数执行顺序。
  return CpuMasterParameterStore(tensors, specs)


def _resident_module_state_store_name(module_parameter_name: str) -> str:
  # qwen_input_embeddings 对应完整模型中的 qwen.model.language_model.embed_tokens。
  if module_parameter_name.startswith("qwen_input_embeddings."):
    return "qwen.model.language_model.embed_tokens." + module_parameter_name.removeprefix(
      "qwen_input_embeddings.")
  # qwen_final_norm 对应完整模型中的 qwen.model.language_model.norm。
  if module_parameter_name.startswith("qwen_final_norm."):
    return "qwen.model.language_model.norm." + module_parameter_name.removeprefix("qwen_final_norm.")
  # qwen_lm_head 对应完整模型中的 qwen.lm_head。
  if module_parameter_name.startswith("qwen_lm_head."):
    return "qwen.lm_head." + module_parameter_name.removeprefix("qwen_lm_head.")
  # qwen_visual 对应完整模型中的 qwen.model.visual。
  if module_parameter_name.startswith("qwen_visual."):
    return "qwen.model.visual." + module_parameter_name.removeprefix("qwen_visual.")
  # qwen_text_lora 的中间层 key 用双下划线编码原模块路径，这里恢复成完整模型参数名。
  if module_parameter_name.startswith("qwen_text_lora."):
    lora_name = module_parameter_name.removeprefix("qwen_text_lora.")
    encoded_module_name, parameter_leaf = lora_name.rsplit(".", 1)
    return f"{encoded_module_name.replace('__', '.')}.{parameter_leaf}"
  # memory_encoder/memory_bridge 等 GUI 自有模块在 ModuleDict 与完整模型中共享前缀。
  return module_parameter_name


def _resident_training_state_from_artifact(
  artifact: ProductionCheckpointMetadata,
  *,
  dtype: torch.dtype,
) -> dict[str, Any]:
  # 生产 artifact 的模型参数全部在 model.safetensors.index.json 指向的权重分片中。
  # 当前没有独立 optimizer 状态文件时，训练 runtime 只需要从 model_path 权重目录恢复 resident 参数。
  del artifact, dtype
  return {}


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


def _qwen_store_covers_base_manifest(model_path: Path, store: CpuMasterParameterStore) -> bool:
  manifest = build_safetensors_manifest(model_path, read_metadata=False)
  mapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING
  store_names = set(store.names)
  for name in manifest.names:
    # 原生 Qwen 权重名需要映射成 qwen.*；项目自有参数在导出目录中已经是内部名。
    mapped_name = mapping.model_parameter_name(name)
    if mapped_name in store_names or name in store_names:
      continue
    return False
  return True


def _store_has_required_gui_resident_weights(store: CpuMasterParameterStore) -> bool:
  # 完整生产目录必须包含 GUI 历史视觉编码器和 bridge，避免 resume 时重新随机初始化。
  names = set(store.names)
  return (
    any(name.startswith("memory_encoder.") for name in names)
    and any(name.startswith("memory_bridge.") for name in names)
  )


def _copy_model_metadata_files(model_path: Path, target_dir: Path) -> None:
  # artifact 根目录要像 HuggingFace 模型目录一样直接包含 config/tokenizer 文件。
  target_dir.mkdir(parents=True, exist_ok=True)
  for name in (
    "config.json",
    "generation_config.json",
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

  _log_line("qwen_backend_mode=dataset-inspect")
  _log_kv("qwen_dataset_source", dataset.source)
  _log_kv("qwen_dataset_path", dataset.path)
  _log_kv("qwen_dataset_records", dataset.record_count)
  _log_kv("qwen_dataset_target_chunks", len(cycler.plan))
  _log_kv("qwen_dataset_first_line", dataset.first_line)
  _log_kv("qwen_dataset_last_line", dataset.last_line)
  _log_kv("qwen_dataset_first_batch_input_shape", tuple(first_batch.input_ids.shape))
  _log_kv("qwen_dataset_first_batch_label_shape", tuple(first_batch.labels.shape))
  _log_kv("qwen_dataset_first_batch_attention_shape", tuple(first_batch.attention_mask.shape))
  _log_kv("qwen_dataset_first_batch_context_lengths", first_batch.context_lengths)
  _log_kv("qwen_dataset_first_batch_target_lengths", first_batch.target_lengths)
  _log_kv("qwen_dataset_first_batch_target_chunk_starts", first_batch.target_chunk_starts)
  _log_kv("qwen_dataset_first_batch_history_shape", None if first_batch.history_clips is None else tuple(first_batch.history_clips.shape))
  _log_kv("qwen_dataset_first_batch_frame_indices", None if first_batch.frame_indices is None else tuple(tuple(row) for row in first_batch.frame_indices.tolist()))
  _log_kv("qwen_dataset_first_batch_dt_buckets", None if first_batch.dt_buckets is None else tuple(tuple(row) for row in first_batch.dt_buckets.tolist()))
  _log_kv("qwen_dataset_first_batch_pixel_values_shape", None if first_batch.pixel_values is None else tuple(first_batch.pixel_values.shape))
  _log_kv("qwen_dataset_first_batch_image_grid_thw", None if first_batch.image_grid_thw is None else tuple(tuple(row) for row in first_batch.image_grid_thw.tolist()))
  _log_kv("qwen_dataset_first_batch_mm_token_type_shape", None if first_batch.mm_token_type_ids is None else tuple(first_batch.mm_token_type_ids.shape))
  _log_kv("qwen_dataset_first_batch_mm_image_tokens", 0 if first_batch.mm_token_type_ids is None else int((first_batch.mm_token_type_ids == 1).sum().item()))
  _log_line("qwen_dataset_inspect=ok")
  return 0


def _gb_to_bytes(value: float) -> int:
  return int(value * 1024**3)


def _max_resident_parameter_bytes(config: TrainingRuntimeConfig) -> int:
  # 生产训练必须显式设置冻结主干最大常驻参数容量；0/负数不再表示自动推导。
  if config.max_resident_parameter_gb <= 0:
    raise ValueError("max-resident-parameter-gb must be positive for production training")
  return _gb_to_bytes(config.max_resident_parameter_gb)


def _pinned_frozen_parameter_bytes(config: TrainingRuntimeConfig) -> int:
  # pinned_frozen_parameter_gb 控制冻结主干 CPU 参数最多 pin 多少；0 表示不 pin 冻结主干参数。
  if config.pinned_frozen_parameter_gb < 0:
    raise ValueError("pinned-frozen-parameter-gb cannot be negative")
  return _gb_to_bytes(config.pinned_frozen_parameter_gb)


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
  LOG.debug("train_profile=stage:%s,seconds:%.6f", stage, time.perf_counter() - start)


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
