from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
from typing import Any

import torch

from guipilot.models.gui_tokens import (
  FINAL_VOCAB_SIZE,
  GUI_BASE_TOKEN_ID,
  GUI_FRAME_MEMORY_PAD_ID,
  GUI_TOKEN_COUNT,
  extend_tokenizer_for_gui,
)
from guipilot.config_defaults import TRAINING_DEFAULTS
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.models.backbone import ModelSpec
from guipilot.quant import summarize_qat_parameters
from guipilot.training import TrainingScheduleConfig, build_safetensors_manifest, load_cpu_master_store_from_safetensors


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run GUI VLA local environment preflight checks")
  parser.add_argument("--model-path", type=Path, default=TRAINING_DEFAULTS.model_path)
  parser.add_argument("--allow-system-python", action="store_true")
  parser.add_argument("--min-free-vram-gb", type=float, default=0.0)
  parser.add_argument("--require-fast-linear-attention", action="store_true")
  parser.add_argument("--skip-model-checks", action="store_true")
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  report: dict[str, Any] = {"ok": True, "checks": {}}

  def record(name: str, ok: bool, **details: Any) -> None:
    report["checks"][name] = {"ok": ok, **details}
    if not ok:
      report["ok"] = False

  executable = Path(sys.executable).resolve()
  virtual_environment_active = sys.prefix != sys.base_prefix
  record(
    "virtual_environment",
    virtual_environment_active or args.allow_system_python,
    executable=str(executable),
    environment_prefix=str(Path(sys.prefix).resolve()),
    required=not args.allow_system_python,
  )

  try:
    import torch
    import transformers
    import accelerate

    record(
      "python",
      sys.version_info[:2] == (3, 12),
      version=sys.version.split()[0],
    )
    record(
      "torch_cuda",
      torch.cuda.is_available(),
      torch_version=torch.__version__,
      cuda_version=torch.version.cuda,
      device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    if torch.cuda.is_available():
      free_bytes, total_bytes = torch.cuda.mem_get_info()
      min_free_bytes = int(args.min_free_vram_gb * 1024**3)
      record(
        "cuda_free_vram",
        free_bytes >= min_free_bytes,
        free_gb=round(free_bytes / 1024**3, 3),
        total_gb=round(total_bytes / 1024**3, 3),
        required_free_gb=args.min_free_vram_gb,
      )
    else:
      record(
        "cuda_free_vram",
        args.min_free_vram_gb <= 0,
        free_gb=0.0,
        total_gb=0.0,
        required_free_gb=args.min_free_vram_gb,
      )
    record("transformers", True, version=transformers.__version__)
    record("accelerate", True, version=accelerate.__version__)
    try:
      from transformers.utils import is_causal_conv1d_available, is_flash_linear_attention_available

      fla_ok = bool(is_flash_linear_attention_available())
      causal_conv1d_ok = bool(is_causal_conv1d_available())
      record(
        "qwen_linear_attention_fast_path",
        (fla_ok and causal_conv1d_ok) or not args.require_fast_linear_attention,
        flash_linear_attention=fla_ok,
        causal_conv1d=causal_conv1d_ok,
        required=args.require_fast_linear_attention,
      )
    except Exception as exc:
      record(
        "qwen_linear_attention_fast_path",
        not args.require_fast_linear_attention,
        error=repr(exc),
        required=args.require_fast_linear_attention,
      )
  except Exception as exc:
    record("python_deps", False, error=repr(exc))

  model_path = args.model_path
  required_files = [
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
  ]
  missing_files = [name for name in required_files if not (model_path / name).exists()]
  record("qwen_local_files", not missing_files, model_path=str(model_path), missing=missing_files)

  if args.skip_model_checks:
    record("model_deep_checks", True, skipped=True)
    _print_report(report, json_output=args.json_output)
    return 0 if report["ok"] else 1

  try:
    from transformers import AutoConfig, AutoTokenizer

    qwen_config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    extend_tokenizer_for_gui(tokenizer)
    record(
      "tokenizer_extension",
      len(tokenizer) == FINAL_VOCAB_SIZE and tokenizer.convert_tokens_to_ids("<|gui_frame_memory_pad|>") == GUI_FRAME_MEMORY_PAD_ID,
      tokenizer_len=len(tokenizer),
      frame_memory_pad_id=tokenizer.convert_tokens_to_ids("<|gui_frame_memory_pad|>"),
    )
    _record_core_contract(record, qwen_config, model_path=model_path)
  except Exception as exc:
    record("tokenizer_extension", False, error=repr(exc))
    record("core_arch_contract", False, error=repr(exc))

  try:
    _record_openpilot_like_vision_contract(record)
  except Exception as exc:
    record("openpilot_like_vision_contract", False, error=repr(exc))

  try:
    _record_visual_memory_bridge_contract(record)
  except Exception as exc:
    record("visual_memory_bridge_contract", False, error=repr(exc))

  manifest = None
  try:
    manifest = build_safetensors_manifest(model_path)
    manifest_summary = manifest.summary()
    record(
      "safetensors_manifest",
      manifest_summary.shard_count > 0 and manifest_summary.tensor_count > 0,
      tensor_count=manifest_summary.tensor_count,
      shard_count=manifest_summary.shard_count,
      total_params=manifest_summary.total_params,
      total_bytes=manifest_summary.total_bytes,
      qat_target_tensors=manifest_summary.qat_target_tensors,
      qat_target_params=manifest_summary.qat_target_params,
    )
  except Exception as exc:
    record("safetensors_manifest", False, error=repr(exc))

  try:
    if manifest is None:
      raise RuntimeError("manifest is unavailable")
    small_store = load_cpu_master_store_from_safetensors(
      manifest,
      names=["model.language_model.layers.0.input_layernorm.weight"],
      dtype=torch.bfloat16,
      model_name_prefix="qwen.",
    )
    small_name = "qwen.model.language_model.layers.0.input_layernorm.weight"
    record(
      "safetensors_selective_load",
      small_store.tensor(small_name).shape == (ModelSpec.from_model_path(model_path).hidden_size,),
      tensor_name=small_name,
      shape=tuple(small_store.tensor(small_name).shape),
      dtype=str(small_store.tensor(small_name).dtype),
    )
  except Exception as exc:
    record("safetensors_selective_load", False, error=repr(exc))

  try:
    model = GuiVLAModel.from_config_on_meta(model_path=model_path)
    qat_summary = summarize_qat_parameters(model)
    spec = ModelSpec.from_model_path(model_path)
    windows = replace(TrainingScheduleConfig(), num_layers=spec.num_layers, layer_types=spec.layer_types).windows()
    record(
      "model_meta",
      len(windows) == spec.num_layers and (
        (qat_summary.target_tensors == 2*spec.num_layers and qat_summary.target_params > 0)
        if spec.adapter.feed_forward_kind == "moe" else qat_summary.target_tensors == 0),
      qwen_class=type(model.qwen).__name__,
      embedding_rows=model.qwen.get_input_embeddings().num_embeddings,
      qat_target_tensors=qat_summary.target_tensors,
      qat_target_params=qat_summary.target_params,
      layer_windows=[f"{window.start}-{window.end_exclusive - 1}" for window in windows],
    )
  except Exception as exc:
    record("model_meta", False, error=repr(exc))

  if args.json_output:
    _print_report(report, json_output=True)
  else:
    _print_report(report, json_output=False)

  return 0 if report["ok"] else 1


def _print_report(report: dict[str, Any], *, json_output: bool) -> None:
  if json_output:
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return

  print("GUI VLA preflight")
  for name, check in report["checks"].items():
    status = "ok" if check["ok"] else "fail"
    details = " ".join(f"{key}={value}" for key, value in check.items() if key != "ok")
    print(f"{name}: {status} {details}".rstrip())
  print(f"overall: {'ok' if report['ok'] else 'fail'}")


def _record_core_contract(record, qwen_config, *, model_path=None) -> None:
  payload = qwen_config.to_dict()
  spec = ModelSpec.from_payload(payload)
  # File-backed sources use the same evidence-checked architecture migration
  # as training/inference; raw payload-only probes stay strict.
  gui_config = (
    GuiVLAModelConfig.from_model_path(model_path)
    if model_path is not None else
    GuiVLAModelConfig.from_backbone_payload(
      getattr(qwen_config, "model_path", ""), spec.hidden_size, payload)
  )
  text_config = getattr(qwen_config, "text_config", qwen_config)
  vision_config = getattr(qwen_config, "vision_config", None)
  text_hidden_size = getattr(text_config, "hidden_size", None)
  text_vocab_size = getattr(text_config, "vocab_size", None)
  text_layers = getattr(text_config, "num_hidden_layers", None)
  text_experts = getattr(text_config, "num_experts", None)
  text_topk = getattr(text_config, "num_experts_per_tok", None)
  qwen_vision_out = None if vision_config is None else getattr(vision_config, "out_hidden_size", None)

  ok = (
    getattr(qwen_config, "model_type", None) in ("qwen3_5_moe", "qwen3_5")
    and text_vocab_size in (gui_config.gui_base_vocab_size, gui_config.final_vocab_size)
    and FINAL_VOCAB_SIZE == GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT
    and text_hidden_size == gui_config.bridge.qwen_hidden_dim
    and qwen_vision_out == gui_config.bridge.qwen_hidden_dim
    and gui_config.vision.output_hidden_dim == gui_config.bridge.memory_hidden_dim
    and text_layers == spec.num_layers and text_layers > 0
    and (spec.adapter.feed_forward_kind == "dense" or (text_experts > 0 and 0 < text_topk <= text_experts))
  )
  record(
    "core_arch_contract",
    ok,
    qwen_model_type=getattr(qwen_config, "model_type", None),
    text_model_type=getattr(text_config, "model_type", None),
    qwen_base_vocab_size=text_vocab_size,
    final_vocab_size=FINAL_VOCAB_SIZE,
    gui_token_count=GUI_TOKEN_COUNT,
    text_hidden_size=text_hidden_size,
    qwen_vision_out_hidden_size=qwen_vision_out,
    bridge_qwen_hidden_dim=gui_config.bridge.qwen_hidden_dim,
    vision_output_hidden_dim=gui_config.vision.output_hidden_dim,
    bridge_memory_hidden_dim=gui_config.bridge.memory_hidden_dim,
    text_layers=text_layers,
    text_num_experts=text_experts,
    text_num_experts_per_tok=text_topk,
  )


def _record_openpilot_like_vision_contract(record) -> None:
  cfg = GuiVLAModelConfig().vision
  stage0_hw = (cfg.image_height // 4, cfg.image_width // 4)
  stage1_hw = (cfg.image_height // 8, cfg.image_width // 8)
  stage2_hw = (cfg.image_height // 16, cfg.image_width // 16)
  stage3_hw = (cfg.image_height // 32, cfg.image_width // 32)
  ok = (
    cfg.input_channels == 6
    and cfg.image_height % 32 == 0
    and cfg.image_width % 32 == 0
    and cfg.stem_channels == 192
    and cfg.stage1_channels == 384
    and cfg.stage2_channels == 768
    and cfg.stage3_channels == 1024
    and cfg.output_hidden_dim == 4096
  )
  record(
    "openpilot_like_vision_contract",
    ok,
    input_shape=[cfg.input_channels, cfg.image_height, cfg.image_width],
    stage0_shape=[cfg.stem_channels, *stage0_hw],
    stage1_shape=[cfg.stage1_channels, *stage1_hw],
    stage2_shape=[cfg.stage2_channels, *stage2_hw],
    stage3_shape=[cfg.stage3_channels, *stage3_hw],
    stage_blocks=[cfg.stage0_blocks, cfg.stage1_blocks, cfg.stage2_blocks, cfg.stage3_blocks],
    stage_attention_heads=[None, None, cfg.stage2_heads, cfg.stage3_heads],
    output_hidden_dim=cfg.output_hidden_dim,
  )


def _record_visual_memory_bridge_contract(record) -> None:
  from guipilot.models.openpilot_like_vision import VisualMemoryBridge

  cfg = GuiVLAModelConfig().bridge
  bridge = VisualMemoryBridge(cfg)
  raw = torch.zeros((1, 2, cfg.memory_hidden_dim), dtype=torch.float32)
  frame_indices = torch.tensor([[0, 1]], dtype=torch.long)
  with torch.no_grad():
    tokens = bridge(raw, frame_indices=frame_indices)
  record(
    "visual_memory_bridge_contract",
    tokens.shape == (1, 2, cfg.qwen_hidden_dim) and torch.isfinite(tokens).all().item(),
    input_shape=[1, 2, cfg.memory_hidden_dim],
    output_shape=list(tokens.shape),
    bridge_hidden_dim=cfg.bridge_hidden_dim,
    qwen_hidden_dim=cfg.qwen_hidden_dim,
    history_position_encoding=cfg.history_position_encoding,
  )


if __name__ == "__main__":
  raise SystemExit(main())
