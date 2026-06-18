from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.data import export_recording_session_gui_action_jsonl  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Export recorder session steps to GUI action JSONL")
  parser.add_argument("--session-dir", type=Path, required=True)
  parser.add_argument("--output-jsonl", type=Path, default=None)
  parser.add_argument("--task-token-id", type=int, action="append", dest="task_token_ids")
  parser.add_argument("--no-action-history", action="store_true")
  parser.add_argument("--no-native-current-image", action="store_true")
  parser.add_argument("--max-history-token-count", type=int, default=2048)
  parser.add_argument("--action-space", choices=("absolute_pointer", "relative_mouse"), default=None)
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  output_jsonl = args.output_jsonl or args.session_dir / "gui_actions.jsonl"
  task_token_ids = tuple(args.task_token_ids or [101])
  count = export_recording_session_gui_action_jsonl(
    args.session_dir,
    output_jsonl,
    task_token_ids=task_token_ids,
    include_action_history=not args.no_action_history,
    include_native_current_image=not args.no_native_current_image,
    max_history_token_count=args.max_history_token_count,
    action_space=args.action_space,
  )
  payload = {
    "ok": True,
    "session_dir": str(args.session_dir),
    "output_jsonl": str(output_jsonl),
    "record_count": count,
    "task_token_ids": list(task_token_ids),
    "include_action_history": not args.no_action_history,
    "include_native_current_image": not args.no_native_current_image,
    "max_history_token_count": args.max_history_token_count,
    "action_space": args.action_space,
  }
  if args.json_output:
    print(json.dumps(payload, ensure_ascii=False, indent=2))
  else:
    print("recording_session_export=ok")
    print(f"output_jsonl={output_jsonl}")
    print(f"record_count={count}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
