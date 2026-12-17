from __future__ import annotations

import argparse
from math import isfinite

from guipilot.executor import ExecutionViewport, WindowGuard
from guipilot.executor import REAL_INPUT_ARMING_PHRASE
from guipilot.capture import configure_windows_dpi_awareness


def add_native_target_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--target-hwnd", type=lambda value: int(value, 0))
  parser.add_argument("--left", type=int)
  parser.add_argument("--top", type=int)
  parser.add_argument("--capture-width", type=int)
  parser.add_argument("--capture-height", type=int)
  parser.add_argument("--dpi-scale", type=float, default=1.0)
  parser.add_argument("--region-coordinates", choices=("physical", "logical"), default="physical")


def build_native_execution_context(args) -> tuple[ExecutionViewport | None, WindowGuard | None]:
  if args.executor != "native":
    return None, None
  if not args.allow_real_input or args.real_input_arming_phrase != REAL_INPUT_ARMING_PHRASE:
    raise RuntimeError("WindowsKeyboardMouseExecutor requires explicit real-input arming")
  if args.target_hwnd is None:
    raise ValueError("native execution requires --target-hwnd")
  values = (args.left, args.top, args.capture_width, args.capture_height)
  if any(value is None for value in values):
    raise ValueError("native execution requires left, top, capture-width, and capture-height")
  if not isfinite(float(args.dpi_scale)) or args.dpi_scale <= 0:
    raise ValueError("dpi-scale must be positive")
  if args.capture_width <= 0 or args.capture_height <= 0:
    raise ValueError("capture-width and capture-height must be positive")
  if not configure_windows_dpi_awareness():
    raise RuntimeError("Unable to establish physical DPI coordinates; native input remains disabled")
  scale = args.dpi_scale if args.region_coordinates == "logical" else 1.0
  viewport = ExecutionViewport(
    left=int(round(args.left * scale)),
    top=int(round(args.top * scale)),
    width=int(round(args.capture_width * scale)),
    height=int(round(args.capture_height * scale)),
  )
  viewport.validate()
  return viewport, WindowGuard.bind(args.target_hwnd)
