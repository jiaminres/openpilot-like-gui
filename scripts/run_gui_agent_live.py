from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.actions import GuiActionTokenController
from guipilot.capture import PillowScreenSource, ScreenCaptureRegion, SyntheticRgbScreenSource
from guipilot.controls.safety import SafetyLimits
from guipilot.deployment import EvalReportGateConfig, require_eval_report_gate, validate_eval_report_file
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.inference import GuiAgentRuntime, GuiAgentRuntimeConfig, RuntimeModelHandle, build_runtime_model


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run the online GUI agent loop against screen frames")
  parser.add_argument("--steps", type=int, default=2)
  parser.add_argument("--interval-ms", type=int, default=0)
  parser.add_argument("--source", choices=("screen", "synthetic"), default="screen")
  parser.add_argument("--width", type=int, default=1344)
  parser.add_argument("--height", type=int, default=768)
  parser.add_argument("--left", type=int)
  parser.add_argument("--top", type=int)
  parser.add_argument("--capture-width", type=int)
  parser.add_argument("--capture-height", type=int)
  parser.add_argument("--memory-slots", type=int, default=2)
  parser.add_argument("--max-mouse-delta", type=int, default=4)
  parser.add_argument("--model", choices=("scripted", "tiny-vla", "qwen-layerwise"), default="scripted")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--qwen-window-size", type=int, default=6)
  parser.add_argument("--cuda-safety-margin-gb", type=float, default=5.0)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=123)
  parser.add_argument("--json", action="store_true", dest="json_output")
  parser.add_argument("--executor", choices=("dry-run", "native"), default="dry-run")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  parser.add_argument("--eval-report", type=Path)
  parser.add_argument("--min-eval-samples", type=int, default=1)
  parser.add_argument("--min-token-exact-accuracy", type=float, default=0.0)
  parser.add_argument("--min-control-exact-accuracy", type=float, default=1.0)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  _validate_args(args)
  eval_gate = _validate_eval_gate(args)

  handle = build_runtime_model(
    args.model,
    steps=args.steps,
    device=args.device,
    seed=args.seed,
    checkpoint_path=args.checkpoint,
    model_path=args.model_path,
    qwen_window_size=args.qwen_window_size,
    cuda_safety_margin_gb=args.cuda_safety_margin_gb,
  )
  _validate_runtime_dimensions(args, handle)
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=args.max_mouse_delta))
  executor = build_keyboard_mouse_executor(
    args.executor,
    allow_real_input=args.allow_real_input,
    arming_phrase=args.real_input_arming_phrase,
    safety_limits=controller.limits,
  )
  source = build_frame_source(args)
  runtime = GuiAgentRuntime(
    model=handle.model,
    executor=executor,
    controller=controller,
    config=GuiAgentRuntimeConfig.from_sequences(
      task_token_ids=[101, 102, 103],
      visual_memory_slots=args.memory_slots,
      dt_ms=50,
      device=handle.device,
    ),
  )

  step_payloads = []
  try:
    for step_index in range(args.steps):
      frame = source.frame(step_index) if isinstance(source, SyntheticRgbScreenSource) else source.frame()
      result = runtime.step(frame)
      step_payloads.append(
        {
          "step_index": result.step_index,
          "frame_shape": list(frame.shape),
          "token_offsets": list(result.action_result.token_offsets),
          "events": list(result.events),
          "history_clips_shape": list(result.history_clips_shape),
          "action_history_before": result.action_history_token_count_before,
          "action_history_after": result.action_history_token_count_after,
          "prompt_token_count": len(result.prompt.token_ids),
          "visual_memory_count": result.prompt.visual_memory_count,
        }
      )
      if args.interval_ms > 0 and step_index + 1 < args.steps:
        time.sleep(args.interval_ms / 1000.0)
  finally:
    handle.close()

  payload = {
    "ok": True,
    "source": args.source,
    "executor": args.executor,
    "model": handle.name,
    "target_size": [args.width, args.height],
    "region_bbox": _region_bbox_for_payload(args),
    "steps": step_payloads,
    "model_call_count": handle.call_count,
    "last_history_shape": handle.last_history_shape,
    "last_frame_indices": handle.last_frame_indices,
    "last_dt_buckets": handle.last_dt_buckets,
    "eval_gate": None if eval_gate is None else eval_gate.to_json_dict(),
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI agent live loop")
    print(
      f"source={payload['source']} executor={payload['executor']} "
      f"model={payload['model']} target_size={tuple(payload['target_size'])}"
    )
    if payload["eval_gate"] is not None:
      print(f"eval_gate_passed={payload['eval_gate']['passed']}")
    print(f"model_call_count={payload['model_call_count']}")
    for step in step_payloads:
      print(
        "step="
        f"{step['step_index']},frame_shape={tuple(step['frame_shape'])},"
        f"history_shape={tuple(step['history_clips_shape'])},"
        f"action_history={step['action_history_before']}->{step['action_history_after']},"
        f"events={step['events']}"
      )
    print("gui_agent_live=ok")
  return 0


def build_frame_source(args):
  if args.source == "synthetic":
    return SyntheticRgbScreenSource(width=args.width, height=args.height)
  return PillowScreenSource(region=_region_from_args(args), target_size=(args.width, args.height))


def _validate_args(args) -> None:
  if args.steps <= 0:
    raise ValueError("steps must be positive")
  if args.interval_ms < 0:
    raise ValueError("interval-ms cannot be negative")
  if args.width <= 0 or args.height <= 0 or args.width % 2 or args.height % 2:
    raise ValueError("width and height must be positive even integers")
  if args.memory_slots <= 0:
    raise ValueError("memory-slots must be positive")
  if args.min_eval_samples < 0:
    raise ValueError("min-eval-samples cannot be negative")
  _validate_accuracy(args.min_token_exact_accuracy, "min-token-exact-accuracy")
  _validate_accuracy(args.min_control_exact_accuracy, "min-control-exact-accuracy")
  region_values = [args.left, args.top, args.capture_width, args.capture_height]
  if any(value is not None for value in region_values) and any(value is None for value in region_values):
    raise ValueError("left, top, capture-width, and capture-height must be provided together")


def _validate_runtime_dimensions(args, handle: RuntimeModelHandle) -> None:
  if handle.expected_rgb_width is None or handle.expected_rgb_height is None:
    return
  if args.width != handle.expected_rgb_width or args.height != handle.expected_rgb_height:
    raise ValueError(
      f"{handle.name} expects RGB size {handle.expected_rgb_width}x{handle.expected_rgb_height}; "
      f"got {args.width}x{args.height}"
    )


def _validate_eval_gate(args):
  if args.executor == "native" and args.eval_report is None:
    raise RuntimeError("native live execution requires --eval-report")
  if args.eval_report is None:
    return None
  config = EvalReportGateConfig(
    min_samples=args.min_eval_samples,
    min_token_exact_accuracy=args.min_token_exact_accuracy,
    min_control_exact_accuracy=args.min_control_exact_accuracy,
    expected_model=args.model,
    expected_checkpoint=args.checkpoint,
  )
  if args.executor == "native":
    return require_eval_report_gate(args.eval_report, config=config)
  result = validate_eval_report_file(args.eval_report, config=config)
  if not result.passed:
    raise RuntimeError("eval report gate failed: " + "; ".join(result.failures))
  return result


def _region_from_args(args) -> ScreenCaptureRegion | None:
  if args.left is None:
    return None
  return ScreenCaptureRegion(args.left, args.top, args.capture_width, args.capture_height)


def _region_bbox_for_payload(args) -> list[int] | None:
  region = _region_from_args(args)
  return list(region.bbox) if region is not None else None


def _validate_accuracy(value: float, name: str) -> None:
  if value < 0.0 or value > 1.0:
    raise ValueError(f"{name} must be in [0, 1]")


if __name__ == "__main__":
  raise SystemExit(main())
