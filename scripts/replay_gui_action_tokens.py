from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.actions import GuiActionTokenController
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.models.gui_tokens import gui_token_id


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Replay GUI action tokens through safety and dry-run executor")
  parser.add_argument("--token-id", type=int, action="append", default=[])
  parser.add_argument("--token-offset", type=int, action="append", default=[])
  parser.add_argument("--token-file", type=Path, default=None)
  parser.add_argument("--allow-uncommitted", action="store_true")
  parser.add_argument("--nonstrict", action="store_true")
  parser.add_argument("--max-mouse-delta", type=int, default=80)
  parser.add_argument("--max-scroll", type=int, default=8)
  parser.add_argument("--min-duration-ms", type=int, default=10)
  parser.add_argument("--max-duration-ms", type=int, default=250)
  parser.add_argument("--executor", choices=("dry-run", "native"), default="dry-run")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  token_ids = _collect_token_ids(args)
  if not token_ids:
    raise ValueError("Provide at least one --token-id, --token-offset, or --token-file token")

  controller = GuiActionTokenController(
    limits=SafetyLimits(
      max_mouse_delta=args.max_mouse_delta,
      max_scroll=args.max_scroll,
      min_duration_ms=args.min_duration_ms,
      max_duration_ms=args.max_duration_ms,
    )
  )
  plan = controller.plan_tokens(
    token_ids,
    strict=not args.nonstrict,
    require_commit=not args.allow_uncommitted,
  )
  executor = build_keyboard_mouse_executor(
    args.executor,
    allow_real_input=args.allow_real_input,
    arming_phrase=args.real_input_arming_phrase,
    safety_limits=controller.limits,
  )
  for control in plan.controls:
    executor.execute(control)
  events = executor.drain()

  if args.json_output:
    print(
      json.dumps(
        {
          "ok": True,
          "token_count": len(token_ids),
          "control_count": len(plan.controls),
          "stopped_by_action_end": plan.parse.stopped_by_action_end,
          "warnings": list(plan.parse.warnings),
          "executor": args.executor,
          "controls": [_control_to_dict(control) for control in plan.controls],
          "events": events,
        },
        indent=2,
        ensure_ascii=False,
      )
    )
  else:
    print("GUI action token replay")
    print(f"token_count={len(token_ids)}")
    print(f"control_count={len(plan.controls)}")
    print(f"stopped_by_action_end={plan.parse.stopped_by_action_end}")
    print(f"warnings={list(plan.parse.warnings)}")
    print(f"executor={args.executor}")
    for index, control in enumerate(plan.controls):
      print(f"control[{index}]={control.summary()}")
    for event in events:
      print(f"event={event}")
    print("gui_action_replay=ok")
  return 0


def _collect_token_ids(args: argparse.Namespace) -> list[int]:
  token_ids = list(args.token_id)
  token_ids.extend(gui_token_id(offset) for offset in args.token_offset)
  if args.token_file is not None:
    token_ids.extend(_read_token_file(args.token_file))
  return token_ids


def _read_token_file(path: Path) -> list[int]:
  text = path.read_text(encoding="utf-8").strip()
  if not text:
    return []
  if text.startswith("["):
    payload = json.loads(text)
    if not isinstance(payload, list):
      raise ValueError(f"{path}: JSON token file must contain a list")
    return [int(item) for item in payload]
  return [int(part) for part in re.split(r"[\s,]+", text) if part]


def _control_to_dict(control) -> dict[str, Any]:
  return {
    "abs_x_norm": control.abs_x_norm,
    "abs_y_norm": control.abs_y_norm,
    "mouse_dx": control.mouse_dx,
    "mouse_dy": control.mouse_dy,
    "scroll_x": control.scroll_x,
    "scroll_y": control.scroll_y,
    "duration_ms": control.duration_ms,
    "keys": list(control.keys),
    "keys_down": list(control.keys_down),
    "mouse_buttons_down": list(control.mouse_buttons_down),
    "release_all": control.release_all,
    "mode": control.mode.name,
    "safety_stop": control.safety_stop,
    "reason": control.reason,
  }


if __name__ == "__main__":
  raise SystemExit(main())
