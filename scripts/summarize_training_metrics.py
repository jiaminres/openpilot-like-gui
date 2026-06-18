from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "guipilot"))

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
