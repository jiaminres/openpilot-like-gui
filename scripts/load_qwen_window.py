from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.training.window_load_probe import probe_qwen_window_load


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Plan or load a real Qwen3.6 layer window into CPU master storage")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--window-index", type=int, default=0)
  parser.add_argument("--load", action="store_true", help="Actually load the selected window tensors")
  parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
  parser.add_argument("--pin-backbone-layers", type=int, default=0)
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
  result = probe_qwen_window_load(
    model_path=args.model_path,
    window_index=args.window_index,
    load=args.load,
    dtype=dtype,
    pin_backbone_layers=args.pin_backbone_layers,
  )
  payload = {
    "model_path": str(result.model_path),
    "window_index": result.window_index,
    "layer_indices": result.plan.layer_indices,
    "tensor_count": result.plan.tensor_count,
    "shard_files": result.plan.shard_files,
    "shard_count": len(result.plan.shard_files),
    "total_params": result.plan.total_params,
    "total_bytes": result.plan.total_bytes,
    "qat_target_tensors": result.plan.qat_target_tensors,
    "qat_target_params": result.plan.qat_target_params,
    "loaded": result.loaded,
    "load_seconds": result.load_seconds,
    "store_tensor_count": result.store_tensor_count,
    "store_total_params": result.store_total_params,
    "store_backbone_params": result.store_backbone_params,
    "rss_before_gb": result.memory_before.rss_gb,
    "rss_after_gb": result.memory_after.rss_gb,
    "rss_delta_gb": result.rss_delta_gb,
  }

  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("Qwen window load probe")
    for key, value in payload.items():
      print(f"{key}={value}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
