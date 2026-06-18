from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


ROOT = Path(__file__).resolve().parents[1]
RECORD_SESSION = ROOT / "scripts" / "record_session.py"
RECORDING_CLIENT = ROOT / "scripts" / "recording_client.py"


@dataclass(frozen=True, slots=True)
class RecorderLaunchConfig:
  output_dir: Path
  max_steps: int | None = None
  interval_ms: int = 130
  input_poll_ms: int = 5
  png_compression_level: int = 0
  control_file: Path | None = None
  task: str = ""
  overwrite: bool = False
  open_review: bool = False
  review_port: int = 8765


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Open a resizable GUI recording viewport client")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--max-steps", type=int, default=None)
  parser.add_argument("--samples", type=int, dest="max_steps")
  parser.add_argument("--interval-ms", type=int, default=130)
  parser.add_argument("--input-poll-ms", type=int, default=5)
  parser.add_argument("--png-compression-level", type=int, default=0)
  parser.add_argument("--control-file", type=Path, default=None)
  parser.add_argument("--task", default="")
  parser.add_argument("--overwrite", action="store_true")
  parser.add_argument("--open-review", action="store_true")
  parser.add_argument("--review-port", type=int, default=8765)
  return parser


def config_from_args(args: argparse.Namespace) -> RecorderLaunchConfig:
  return RecorderLaunchConfig(
    output_dir=args.output_dir,
    max_steps=None if args.max_steps is None else int(args.max_steps),
    interval_ms=int(args.interval_ms),
    input_poll_ms=int(args.input_poll_ms),
    png_compression_level=int(args.png_compression_level),
    control_file=args.control_file,
    task=str(args.task),
    overwrite=bool(args.overwrite),
    open_review=bool(args.open_review),
    review_port=int(args.review_port),
  )


def build_record_session_argv(
  config: RecorderLaunchConfig,
  viewport: Mapping[str, int],
  *,
  python_executable: str = sys.executable,
) -> list[str]:
  _validate_viewport(viewport)
  argv = [
    python_executable,
    str(RECORD_SESSION),
    "--output-dir",
    str(config.output_dir),
    "--interval-ms",
    str(config.interval_ms),
    "--input-poll-ms",
    str(config.input_poll_ms),
    "--png-compression-level",
    str(config.png_compression_level),
    "--viewport-left",
    str(int(viewport["left"])),
    "--viewport-top",
    str(int(viewport["top"])),
    "--viewport-width",
    str(int(viewport["width"])),
    "--viewport-height",
    str(int(viewport["height"])),
    "--coordinate-reference-width",
    "1500",
    "--coordinate-reference-height",
    "1500",
  ]
  if config.max_steps is not None:
    argv.extend(["--max-steps", str(config.max_steps)])
  if config.control_file is not None:
    argv.extend(["--control-file", str(config.control_file)])
  if config.task:
    argv.extend(["--task", config.task])
  if config.overwrite:
    argv.append("--overwrite")
  return argv


def build_review_argv(
  config: RecorderLaunchConfig,
  *,
  python_executable: str = sys.executable,
) -> list[str]:
  return [
    python_executable,
    str(RECORDING_CLIENT),
    "--session-dir",
    str(config.output_dir),
    "--port",
    str(config.review_port),
  ]


def main(argv: list[str] | None = None) -> int:
  config = config_from_args(build_arg_parser().parse_args(argv))
  _validate_config(config)
  _run_tk_client(config)
  return 0


def _run_tk_client(config: RecorderLaunchConfig) -> None:
  import tkinter as tk
  from tkinter import messagebox, ttk

  root = tk.Tk()
  root.title("GUI Recording Viewport")
  root.geometry("1180x760+80+80")
  root.minsize(640, 420)
  root.attributes("-topmost", True)

  status = tk.StringVar(value="Align the target window inside the viewport, then start recording.")
  toolbar = ttk.Frame(root, padding=(8, 6))
  toolbar.pack(side=tk.TOP, fill=tk.X)
  ttk.Label(toolbar, textvariable=status).pack(side=tk.LEFT, fill=tk.X, expand=True)
  start_button = ttk.Button(toolbar, text="Start Recording")
  start_button.pack(side=tk.RIGHT)

  viewport = tk.Frame(root, background="#020617")
  viewport.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

  process_holder: dict[str, subprocess.Popen | None] = {"process": None}

  def start_recording() -> None:
    if process_holder["process"] is not None:
      return
    root.update_idletasks()
    geometry = _viewport_geometry(viewport)
    argv = build_record_session_argv(config, geometry)
    status.set(f"Recording: viewport={geometry['left']},{geometry['top']} {geometry['width']}x{geometry['height']}")
    start_button.configure(state=tk.DISABLED)
    root.withdraw()

    def worker() -> None:
      process = subprocess.Popen(argv, cwd=str(ROOT))
      process_holder["process"] = process
      return_code = process.wait()
      process_holder["process"] = None
      root.after(0, lambda: _recording_finished(return_code))

    threading.Thread(target=worker, daemon=True).start()

  def _recording_finished(return_code: int) -> None:
    root.deiconify()
    root.attributes("-topmost", True)
    start_button.configure(state=tk.NORMAL)
    if return_code == 0:
      status.set("Recording saved.")
    else:
      status.set(f"Recorder exited: {return_code}")
      messagebox.showerror("Recording failed", f"record_session.py exited with code {return_code}")

  def on_close() -> None:
    process = process_holder["process"]
    if process is not None:
      process.terminate()
    root.destroy()

  start_button.configure(command=start_recording)
  root.protocol("WM_DELETE_WINDOW", on_close)
  root.mainloop()


def _viewport_geometry(widget) -> dict[str, int]:
  left = int(widget.winfo_rootx())
  top = int(widget.winfo_rooty())
  width = int(widget.winfo_width())
  height = int(widget.winfo_height())
  viewport = {"left": left, "top": top, "width": width, "height": height}
  _validate_viewport(viewport)
  return viewport


def _validate_config(config: RecorderLaunchConfig) -> None:
  if config.max_steps is not None and config.max_steps <= 0:
    raise ValueError("max steps must be positive")
  if config.interval_ms <= 0 or config.input_poll_ms <= 0:
    raise ValueError("timing values must be positive")
  if config.review_port <= 0:
    raise ValueError("review port must be positive")


def _validate_viewport(viewport: Mapping[str, int]) -> None:
  for key in ("left", "top", "width", "height"):
    if key not in viewport:
      raise ValueError(f"viewport missing {key}")
  if int(viewport["width"]) <= 0 or int(viewport["height"]) <= 0:
    raise ValueError("viewport width/height must be positive")


if __name__ == "__main__":
  raise SystemExit(main())
