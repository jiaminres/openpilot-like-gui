from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.window_load_probe import probe_qwen_window_lifecycle


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Load, materialize, and evict real Qwen3.6 layer windows")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--window-indices", type=int, nargs="+", default=[0, 1])
  parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--pin-backbone-layers", type=int, default=0)
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
  result = probe_qwen_window_lifecycle(
    model_path=args.model_path,
    window_indices=tuple(args.window_indices),
    dtype=dtype,
    device=args.device,
    pin_backbone_layers=args.pin_backbone_layers,
  )
  payload = {
    "model_path": str(result.model_path),
    "device": result.device,
    "window_indices": result.window_indices,
    "all_allocated_matches_plan": result.all_allocated_matches_plan,
    "all_evicted_to_meta": result.all_evicted_to_meta,
    "no_cuda_allocated_leak": result.no_cuda_allocated_leak,
    "peak_allocated_gb": result.peak_allocated_gb,
    "events": [
      {
        "window_index": event.window_index,
        "layer_indices": event.layer_indices,
        "tensor_count": event.tensor_count,
        "total_params": event.total_params,
        "expected_materialized_bytes": event.expected_materialized_bytes,
        "cpu_load_seconds": event.cpu_load_seconds,
        "materialize_seconds": event.materialize_seconds,
        "evict_seconds": event.evict_seconds,
        "store_tensor_count": event.store_tensor_count,
        "materialized_tensor_count": event.materialized_tensor_count,
        "materialized_params": event.materialized_params,
        "evicted_tensor_count": event.evicted_tensor_count,
        "cuda_allocated_matches_plan": event.cuda_allocated_matches_plan,
        "cuda_allocated_released": event.cuda_allocated_released,
        "rss_before_gb": event.memory_before.rss_gb,
        "rss_after_load_gb": event.memory_after_load.rss_gb,
        "rss_after_evict_gb": event.memory_after_evict.rss_gb,
        "rss_load_delta_gb": event.rss_load_delta_gb,
        "rss_after_evict_delta_gb": event.rss_after_evict_delta_gb,
        "cuda_allocated_before_gb": event.cuda_before.allocated_gb,
        "cuda_allocated_after_materialize_gb": event.cuda_after_materialize.allocated_gb,
        "cuda_allocated_after_evict_gb": event.cuda_allocated_after_evict_gb,
        "cuda_allocated_delta_gb": event.cuda_allocated_delta_gb,
        "cuda_reserved_before_gb": event.cuda_before.reserved_gb,
        "cuda_reserved_after_materialize_gb": event.cuda_after_materialize.reserved_gb,
        "cuda_reserved_after_evict_gb": event.cuda_after_evict.reserved_gb,
      }
      for event in result.events
    ],
  }

  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("Qwen window lifecycle probe")
    for key, value in payload.items():
      if key == "events":
        continue
      print(f"{key}={value}")
    for event in payload["events"]:
      print(f"event={json.dumps(event, ensure_ascii=False)}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
