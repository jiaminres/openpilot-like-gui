from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from guipilot.actions import GuiActionConstrainedDecoder, GuiActionDecodeConfig, GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.executor import ControlPlanScheduler
from guipilot.models.gui_tokens import gui_token_id
from guipilot.actions.native_cli import add_native_target_arguments, build_native_execution_context


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Constrained-decode GUI action tokens from sparse logits/top-k scores")
  parser.add_argument("--logits-json", type=Path, required=True)
  parser.add_argument("--scores-are-offsets", action="store_true")
  parser.add_argument("--max-steps", type=int, default=1)
  parser.add_argument("--max-keys-per-step", type=int, default=4)
  parser.add_argument("--max-mouse-buttons-per-step", type=int, default=2)
  parser.add_argument("--max-mouse-delta", type=int, default=80)
  parser.add_argument("--max-scroll", type=int, default=8)
  parser.add_argument("--min-duration-ms", type=int, default=8)
  parser.add_argument("--max-duration-ms", type=int, default=3000)
  parser.add_argument("--executor", choices=("dry-run", "native"), default="dry-run")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  parser.add_argument("--json", action="store_true", dest="json_output")
  add_native_target_arguments(parser)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  scheduler = ControlPlanScheduler()
  observation_started_at = scheduler.now()
  logits = _read_logits(args.logits_json, scores_are_offsets=args.scores_are_offsets)
  controller = GuiActionTokenController(
    limits=SafetyLimits(
      max_mouse_delta=args.max_mouse_delta,
      max_scroll=args.max_scroll,
      min_duration_ms=args.min_duration_ms,
      max_duration_ms=args.max_duration_ms,
    )
  )
  decoder = GuiActionConstrainedDecoder(
    config=GuiActionDecodeConfig(
      max_steps=args.max_steps,
      max_keys_per_step=args.max_keys_per_step,
      max_mouse_buttons_per_step=args.max_mouse_buttons_per_step,
    ),
    controller=controller,
  )
  result = decoder.decode(logits)
  viewport, window_guard = build_native_execution_context(args)
  executor = build_keyboard_mouse_executor(
    args.executor,
    allow_real_input=args.allow_real_input,
    arming_phrase=args.real_input_arming_phrase,
    safety_limits=controller.limits,
    viewport=viewport,
    window_guard=window_guard,
  )
  events: list[str] = []
  try:
    execution = scheduler.execute_plan(
      executor,
      result.controls,
      observation_started_at=observation_started_at,
    )
    events.extend(execution.events)
  finally:
    executor.close()
    events.extend(executor.drain())

  payload = {
    "ok": True,
    "token_ids": list(result.token_ids),
    "token_offsets": list(result.token_offsets),
    "controls": [_control_to_dict(control) for control in result.controls],
    "events": events,
    "executor": args.executor,
    "traces": [_trace_to_dict(trace) for trace in result.traces],
    "inference_elapsed_ms": execution.inference_elapsed_ms,
    "scheduled_wait_ms": execution.waited_ms,
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI action constrained decode")
    print(f"executor={args.executor}")
    print(f"token_offsets={payload['token_offsets']}")
    for control_index, control in enumerate(result.controls):
      print(f"control[{control_index}]={control.summary()}")
    for event in events:
      print(f"event={event}")
    print("gui_action_decode=ok")
  return 0


def _read_logits(path: Path, *, scores_are_offsets: bool) -> list[dict[int, float]]:
  payload = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(payload, list):
    raise ValueError(f"{path}: logits JSON must be a list of sparse score maps")
  output: list[dict[int, float]] = []
  for position, item in enumerate(payload):
    if not isinstance(item, dict):
      raise ValueError(f"{path}: logits[{position}] must be a JSON object")
    scores: dict[int, float] = {}
    for raw_token, raw_score in item.items():
      token = int(raw_token)
      token_id = gui_token_id(token) if scores_are_offsets else token
      scores[token_id] = float(raw_score)
    output.append(scores)
  return output


def _control_to_dict(control) -> dict[str, Any]:
  return {
    "abs_x_norm": control.abs_x_norm,
    "abs_y_norm": control.abs_y_norm,
    "mouse_dx": control.mouse_dx,
    "mouse_dy": control.mouse_dy,
    "scroll_x": control.scroll_x,
    "scroll_y": control.scroll_y,
    "duration_ms": control.duration_ms,
    "keys_down": list(control.keys_down),
    "mouse_buttons_down": list(control.mouse_buttons_down),
    "release_all": control.release_all,
    "mode": control.mode.name,
    "safety_stop": control.safety_stop,
    "reason": control.reason,
  }


def _trace_to_dict(trace) -> dict[str, Any]:
  return {
    "state": trace.state,
    "selected_token_id": trace.selected_token_id,
    "selected_token_offset": trace.selected_token_offset,
    "allowed_count": trace.allowed_count,
    "forced": trace.forced,
  }


if __name__ == "__main__":
  raise SystemExit(main())
