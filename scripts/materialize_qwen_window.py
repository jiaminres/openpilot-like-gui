from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.window_load_probe import probe_qwen_window_materialize


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Materialize a real Qwen3.6 layer window into a meta model")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--window-index", type=int, default=0)
  parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--pin-backbone-layers", type=int, default=0)
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
  result = probe_qwen_window_materialize(
    model_path=args.model_path,
    window_index=args.window_index,
    dtype=dtype,
    device=args.device,
    pin_backbone_layers=args.pin_backbone_layers,
  )
  payload = {
    "model_path": str(result.model_path),
    "window_index": result.window_index,
    "layer_indices": result.plan.layer_indices,
    "device": result.device,
    "tensor_count": result.plan.tensor_count,
    "total_params": result.plan.total_params,
    "total_bytes": result.plan.total_bytes,
    "qat_target_tensors": result.plan.qat_target_tensors,
    "qat_target_params": result.plan.qat_target_params,
    "cpu_load_seconds": result.cpu_load_seconds,
    "materialize_seconds": result.materialize_seconds,
    "store_tensor_count": result.store_tensor_count,
    "materialized_tensor_count": result.materialized_tensor_count,
    "materialized_params": result.materialized_params,
    "expected_materialized_bytes": result.expected_materialized_bytes,
    "cuda_allocated_matches_plan": result.cuda_allocated_matches_plan,
    "rss_before_gb": result.memory_before.rss_gb,
    "rss_after_gb": result.memory_after.rss_gb,
    "rss_delta_gb": result.rss_delta_gb,
    "cuda_allocated_before_gb": result.cuda_before.allocated_gb,
    "cuda_allocated_after_gb": result.cuda_after.allocated_gb,
    "cuda_allocated_delta_gb": result.cuda_allocated_delta_gb,
    "cuda_reserved_before_gb": result.cuda_before.reserved_gb,
    "cuda_reserved_after_gb": result.cuda_after.reserved_gb,
    "cuda_reserved_delta_gb": result.cuda_reserved_delta_gb,
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("Qwen window materialize probe")
    for key, value in payload.items():
      print(f"{key}={value}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
