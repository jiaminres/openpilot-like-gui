from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel
from guipilot.training import (
  TrainingScheduleConfig,
  build_qwen_safetensors_resident_manager,
  gui_vla_layerwise_forward,
  load_qwen_non_backbone_resident,
)


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run a real Qwen3.6 layerwise forward smoke test")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--seq-len", type=int, default=4)
  parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
  parser.add_argument("--train-layer-window-size", type=int, default=6)
  parser.add_argument("--cuda-safety-margin-gb", type=float, default=5.0)
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  if args.seq_len <= 0:
    raise ValueError("seq-len must be positive")

  dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
  device = _resolve_device(args.device)
  safety_margin = int(args.cuda_safety_margin_gb * 1024**3)
  model = GuiVLAModel.from_config_on_meta(model_path=args.model_path)

  non_backbone = load_qwen_non_backbone_resident(
    model,
    model_path=args.model_path,
    device=device,
    dtype=dtype,
    cuda_safety_margin_bytes=safety_margin,
  )
  schedule = TrainingScheduleConfig(train_layer_window_size=args.train_layer_window_size)
  manager = build_qwen_safetensors_resident_manager(
    model,
    model_path=args.model_path,
    schedule=schedule,
    device=device,
    dtype=dtype,
    cuda_safety_margin_bytes=safety_margin,
  )

  input_ids = (torch.arange(args.seq_len, dtype=torch.long, device=device).unsqueeze(0) + 10)
  attention_mask = torch.ones_like(input_ids)
  if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)

  try:
    with torch.inference_mode():
      outputs = gui_vla_layerwise_forward(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=1,
        resident_controller=manager,
      )
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    payload = {
      "model_path": str(args.model_path),
      "device": str(device),
      "dtype": str(dtype),
      "seq_len": args.seq_len,
      "logits_shape": tuple(outputs.logits.shape),
      "non_backbone_tensors": non_backbone.stats.tensor_count,
      "non_backbone_source_params": non_backbone.stats.source_params,
      "non_backbone_materialized_params": non_backbone.stats.materialized_params,
      "non_backbone_padded_tensors": non_backbone.stats.padded_tensor_count,
      "non_backbone_skipped_tensors": non_backbone.stats.skipped_tensor_count,
      "non_backbone_expected_gb": non_backbone.stats.expected_materialized_gb,
      "non_backbone_load_seconds": non_backbone.stats.load_seconds,
      "non_backbone_materialize_seconds": non_backbone.stats.materialize_seconds,
      "active_window_after_forward": manager.active.window.index if manager.active is not None else None,
      "cuda_allocated_gb": _cuda_allocated_gb(device),
      "cuda_reserved_gb": _cuda_reserved_gb(device),
      "cuda_peak_allocated_gb": _cuda_peak_allocated_gb(device),
    }
  finally:
    manager.close()

  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("Qwen layerwise smoke")
    for key, value in payload.items():
      print(f"{key}={value}")
  return 0


def _resolve_device(device: str) -> torch.device:
  if device == "cuda" and not torch.cuda.is_available():
    return torch.device("cpu")
  return torch.device(device)


def _cuda_allocated_gb(device: torch.device) -> float:
  if device.type != "cuda":
    return 0.0
  return torch.cuda.memory_allocated(device) / 1_000_000_000


def _cuda_reserved_gb(device: torch.device) -> float:
  if device.type != "cuda":
    return 0.0
  return torch.cuda.memory_reserved(device) / 1_000_000_000


def _cuda_peak_allocated_gb(device: torch.device) -> float:
  if device.type != "cuda":
    return 0.0
  return torch.cuda.max_memory_allocated(device) / 1_000_000_000


if __name__ == "__main__":
  raise SystemExit(main())
