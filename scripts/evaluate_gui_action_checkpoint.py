from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.actions import GuiActionDecodeConfig, GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.deployment import EvalReportGateConfig, build_eval_report_payload, write_eval_report
from guipilot.eval import evaluate_gui_action_jsonl
from guipilot.inference import build_runtime_model


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Evaluate a GUI action checkpoint on supervised GUI action JSONL")
  parser.add_argument("--gui-action-jsonl", type=Path, required=True)
  parser.add_argument("--model", choices=("tiny-vla",), default="tiny-vla")
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--limit", type=int, default=0)
  parser.add_argument("--max-decode-steps", type=int, default=1)
  parser.add_argument("--max-mouse-delta", type=int, default=20)
  parser.add_argument("--min-samples", type=int, default=1)
  parser.add_argument("--min-token-exact-accuracy", type=float, default=0.0)
  parser.add_argument("--min-control-exact-accuracy", type=float, default=0.0)
  parser.add_argument("--output-json", type=Path)
  parser.add_argument("--fail-on-threshold", action="store_true")
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  if args.limit < 0:
    raise ValueError("limit cannot be negative")
  if args.max_decode_steps <= 0:
    raise ValueError("max-decode-steps must be positive")
  gate_config = EvalReportGateConfig(
    min_samples=args.min_samples,
    min_token_exact_accuracy=args.min_token_exact_accuracy,
    min_control_exact_accuracy=args.min_control_exact_accuracy,
  )
  gate_config.validate()

  handle = build_runtime_model(
    args.model,
    steps=max(1, args.limit or 1),
    device=args.device,
    checkpoint_path=args.checkpoint,
  )
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=args.max_mouse_delta))
  report = evaluate_gui_action_jsonl(
    handle.model,
    args.gui_action_jsonl,
    device=handle.device,
    limit=args.limit if args.limit > 0 else None,
    decode_config=GuiActionDecodeConfig(max_steps=args.max_decode_steps),
    controller=controller,
  )
  payload = build_eval_report_payload(
    model=handle.name,
    checkpoint=args.checkpoint,
    gui_action_jsonl=args.gui_action_jsonl,
    model_call_count=handle.call_count,
    report=report,
    gate_config=gate_config,
  )
  if args.output_json is not None:
    write_eval_report(args.output_json, payload)
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI action checkpoint evaluation")
    print(f"model={payload['model']}")
    print(f"checkpoint={payload['checkpoint']}")
    print(f"gui_action_jsonl={payload['gui_action_jsonl']}")
    print(f"sample_count={payload['sample_count']}")
    print(f"token_exact_accuracy={payload['token_exact_accuracy']:.6f}")
    print(f"control_exact_accuracy={payload['control_exact_accuracy']:.6f}")
    print(f"gate_passed={payload['gate']['passed']}")
    print(f"model_call_count={payload['model_call_count']}")
    print("evaluate_gui_action_checkpoint=ok")
  if args.fail_on_threshold and not payload["gate"]["passed"]:
    return 2
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
