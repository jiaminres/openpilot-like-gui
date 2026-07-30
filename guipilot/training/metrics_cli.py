from __future__ import annotations

import argparse
from pathlib import Path

from guipilot.training.metrics import (
  format_training_metrics_bottleneck_summary,
  load_training_metrics_jsonl,
  summarize_training_metrics_bottlenecks,
)


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Summarize GUI training metrics bottlenecks")
  parser.add_argument("metrics_jsonl", type=Path)
  parser.add_argument("--top", type=int, default=10)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  records = load_training_metrics_jsonl(args.metrics_jsonl)
  summary = summarize_training_metrics_bottlenecks(records, top_n=args.top)
  print(format_training_metrics_bottleneck_summary(summary))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
