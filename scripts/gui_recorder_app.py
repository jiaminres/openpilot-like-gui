from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.capture import iter_recording_steps, load_recording_session  # noqa: E402
from guipilot.data import inspect_session_training_sequence  # noqa: E402
from guipilot.training.metrics import summarize_training_metrics_bottlenecks  # noqa: E402
from scripts.recording_viewport_client import (  # noqa: E402
  RecorderLaunchConfig,
  build_record_session_argv,
)


TASK_COLORS = (
  "#2F80ED",
  "#27AE60",
  "#9B51E0",
  "#F2994A",
  "#EB5757",
  "#00A3A3",
  "#6C63FF",
  "#8A6A4F",
)

MOUSE_BUTTON_ORDER = {
  "MOUSE_LEFT": 0,
  "MOUSE_RIGHT": 1,
  "MOUSE_MIDDLE": 2,
  "MOUSE_X1": 3,
  "MOUSE_X2": 4,
}

TRAINING_MODE_INCLUDE = "include"
TRAINING_MODE_EXCLUDE = "exclude"
TRAINING_MODES = {TRAINING_MODE_INCLUDE, TRAINING_MODE_EXCLUDE}


def training_status_from_output_lines(lines: Sequence[str]) -> str | None:
  if any(line.startswith("qwen_production_already_complete=True") for line in lines):
    return "Training target already complete"
  for line in reversed(tuple(lines)):
    if line.startswith("qwen_production_session_train=ok"):
      return "Production session training finished"
    if line.startswith("qwen_production_session_inspect=ok"):
      return "Production session inspect finished"
    if line.startswith("qwen_production_fixed_step_artifact=finished"):
      if "verified:True" in line:
        return "Full step artifact saved and verified"
      if "verified:False" in line:
        return "Full step artifact saved but not verified"
      return "Full step artifact saved"
    if line.startswith("qwen_production_fixed_step_artifact=started"):
      return "Saving full step artifact"
    if line.startswith("qwen_production_artifact_export=finished"):
      if "verified:True" in line:
        return "Production artifact export finished and verified"
      if "verified:False" in line:
        return "Production artifact export finished but not verified"
      return "Production artifact export finished"
    if line.startswith("qwen_production_artifact_export=started"):
      return "Exporting production artifact"
  return None


def training_memory_rows_from_metrics(
  metrics: dict[str, Any],
) -> list[tuple[str, float, str]]:
  process_peak = int(metrics.get("cuda_process_peak_used_bytes", 0) or 0) / 1024**3
  if process_peak <= 0:
    return []
  return [("Train process peak", process_peak, "#7F1D1D")]


def training_step_time_lines_from_metrics(
  metrics: Mapping[str, Any],
  *,
  max_profile_stages: int = 3,
  profile_sample_available: bool = False,
) -> tuple[str, ...]:
  lines: list[str] = []
  step_seconds = _format_seconds_field(metrics.get("step_seconds"))
  train_step_seconds = _format_seconds_field(metrics.get("train_step_seconds"))
  if step_seconds or train_step_seconds:
    lines.append(f"step_time: total={step_seconds or '-'} train={train_step_seconds or '-'}")
  profile = metrics.get("profile", {})
  stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
  async_adam = profile.get("captured_gradient_async", {}) if isinstance(profile, Mapping) else {}
  if isinstance(async_adam, Mapping):
    adam_parts: list[str] = []
    for label, key in (
      ("buckets", "bucket_count"),
      ("tasks", "adam_task_count"),
      ("workers", "adam_worker_count_max"),
      ("chunk", "adam_update_chunk_numel"),
    ):
      value = _format_int_field(async_adam.get(key))
      if value:
        adam_parts.append(f"{label}={value}")
    if adam_parts:
      lines.append(f"adam_async: {' '.join(adam_parts)}")
  if isinstance(stage_seconds, Mapping) and stage_seconds:
    ranked = sorted(
      ((str(name), float(value)) for name, value in stage_seconds.items()),
      key=lambda item: item[1],
      reverse=True,
    )
    top = ", ".join(f"{name}={value:.2f}s" for name, value in ranked[:max_profile_stages])
    if top:
      lines.append(f"profile_top: {top}")
    layer_ranked = [(name, value) for name, value in ranked if name.startswith("train_step.layers.")]
    if layer_ranked:
      layer_top = ", ".join(f"{name.removeprefix('train_step.')}={value:.2f}s" for name, value in layer_ranked[:max_profile_stages])
      lines.append(f"layer_top: {layer_top}")
  elif step_seconds and not profile_sample_available:
    lines.append("profile_missing: enable Debug profile for bottleneck stages")
  return tuple(lines)


def training_profile_summary_lines_from_records(
  records: Sequence[Mapping[str, Any]],
  *,
  max_profile_stages: int = 3,
) -> tuple[str, ...]:
  if not records:
    return ()
  summary = summarize_training_metrics_bottlenecks(tuple(dict(record) for record in records), top_n=max_profile_stages)
  profile_count = int(summary.get("profile_record_count", 0) or 0)
  lines = [
    f"profile_summary: records={int(summary.get('record_count', 0) or 0)} profiled={profile_count}",
  ]
  if profile_count <= 0:
    return tuple(lines)
  for item in tuple(summary.get("stage_group_top", ()))[:max_profile_stages]:
    lines.append(
      "profile_group: "
      f"{item['name']} total={float(item['total_seconds']):.2f}s "
      f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
    )
  for item in tuple(summary.get("stage_top", ()))[:max_profile_stages]:
    lines.append(
      "profile_bottleneck: "
      f"{item['name']} total={float(item['total_seconds']):.2f}s "
      f"mean={float(item['mean_seconds']):.2f}s max={float(item['max_seconds']):.2f}s"
    )
  return tuple(lines)


def training_profile_config_line(*, debug_profile: bool, layer_profile: bool, profile_steps: Any) -> str:
  steps = _format_int_field(profile_steps)
  if not steps:
    steps = "3"
  return f"profile_config: debug={bool(debug_profile)} layer={bool(layer_profile)} steps={steps}"


def _metrics_payload_has_profile_stage_seconds(payload: Mapping[str, Any]) -> bool:
  metrics = payload.get("metrics", {})
  profile = metrics.get("profile", {}) if isinstance(metrics, Mapping) else {}
  stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, Mapping) else {}
  return isinstance(stage_seconds, Mapping) and bool(stage_seconds)


def _format_int_field(value: Any) -> str:
  if value is None or value == "":
    return ""
  try:
    return str(int(value))
  except (TypeError, ValueError):
    return str(value)


def _format_seconds_field(value: Any) -> str:
  if value is None or value == "":
    return ""
  try:
    return f"{float(value):.2f}s"
  except (TypeError, ValueError):
    return str(value)


def default_training_output_dir() -> Path:
  d_root = Path("D:/")
  if d_root.exists():
    return d_root / "openpilot-like-gui-train" / "production-session"
  return Path("outputs") / "train" / "production-session"


def _parse_gib_fields(payload: str) -> dict[str, float]:
  fields: dict[str, float] = {}
  for part in payload.split(","):
    if ":" not in part:
      continue
    key, raw_value = part.split(":", 1)
    value = raw_value.strip()
    if value.endswith("GiB"):
      value = value[:-3]
    try:
      fields[key.strip()] = float(value)
    except ValueError:
      continue
  return fields


def _compact_training_artifact_line(line: str) -> str:
  payload = line.split("=", 1)[1] if "=" in line else line
  fields: dict[str, str] = {}
  for part in payload.split(","):
    if ":" not in part:
      continue
    key, value = part.split(":", 1)
    fields[key.strip()] = value.strip()
  step = fields.get("step", "-")
  epoch = fields.get("epoch", "-")
  epoch_step = fields.get("epoch_step", "-")
  verified = fields.get("verified", "-")
  return f"step={step} epoch={epoch} epoch_step={epoch_step} verified={verified}"


def build_production_training_command(
  *,
  qwen_mode: str,
  session_dirs: Sequence[Path],
  model_path: str,
  output_dir: Path,
  target_epochs: str,
  max_context_tokens: str,
  train_layer_window_size: str,
  train_layer_window_steps: str,
  gradient_bucket_layers: str,
  gpu_resident_chunk_layers: str,
  checkpoint_recompute_layers: str,
  continuous_cache_block_size_tokens: str,
  micro_batch_size: str,
  supervision_policy: str,
  full_save_interval_steps: str,
  learning_rate: str,
) -> tuple[list[str], Path]:
  if not session_dirs:
    raise ValueError("至少选择一个 session 目录")
  metrics_path = output_dir / "qwen-production-session-metrics.jsonl"
  argv = [
    sys.executable,
    str(ROOT / "scripts" / "train_gui_vla.py"),
    "--backend",
    "qwen",
    "--qwen-mode",
    qwen_mode,
    "--model-path",
    str(model_path),
    "--output-dir",
    str(output_dir),
    "--target-epochs",
    str(target_epochs),
    "--max-context-tokens",
    str(max_context_tokens),
    "--train-layer-window-size",
    str(train_layer_window_size),
    "--train-layer-window-steps",
    str(train_layer_window_steps),
    "--gradient-bucket-layers",
    str(gradient_bucket_layers),
    "--gpu-resident-chunk-layers",
    str(gpu_resident_chunk_layers),
    "--checkpoint-recompute-layers",
    str(checkpoint_recompute_layers),
    "--continuous-cache-block-size-tokens",
    str(continuous_cache_block_size_tokens),
    "--micro-batch-size",
    str(micro_batch_size),
    "--supervision-policy",
    str(supervision_policy),
    "--full-save-interval-steps",
    str(full_save_interval_steps),
    "--learning-rate",
    str(learning_rate),
    "--device",
    "cuda",
    "--pinned-memory-budget-gb",
    "0",
    "--resident-vram-limit-gb",
    "0",
    "--metrics-jsonl",
    str(metrics_path),
  ]
  if qwen_mode == "production-session-train":
    argv.extend(["--max-steps", "0"])
  for session_dir in session_dirs:
    argv.extend(["--session-dir", str(session_dir)])
  return argv, metrics_path


def terminate_process_tree(process: subprocess.Popen) -> None:
  if process.poll() is not None:
    return
  if sys.platform == "win32":
    subprocess.run(
      ["taskkill", "/PID", str(process.pid), "/T", "/F"],
      stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
      check=False,
    )
    return
  process.terminate()


def softened_hex_color(color: str, white_ratio: float = 0.82) -> str:
  raw = color.strip().lstrip("#")
  if len(raw) != 6:
    return "#EAF1F9"
  try:
    channels = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
  except ValueError:
    return "#EAF1F9"
  mixed = [round(value * (1.0 - white_ratio) + 255 * white_ratio) for value in channels]
  return "#" + "".join(f"{value:02X}" for value in mixed)


@dataclass(frozen=True, slots=True)
class DesktopReviewState:
  session_dir: Path
  session: dict[str, Any]
  steps: tuple[dict[str, Any], ...]
  stats: dict[str, Any]


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Open the unified GUI recorder desktop app")
  parser.add_argument("--session-dir", type=Path, default=None)
  parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "dnf-session")
  parser.add_argument("--max-steps", type=int, default=None)
  parser.add_argument("--samples", type=int, dest="max_steps")
  parser.add_argument("--interval-ms", type=int, default=130)
  parser.add_argument("--input-poll-ms", type=int, default=5)
  parser.add_argument("--task", default="")
  parser.add_argument("--overwrite", action="store_true")
  parser.add_argument("--start-tab", choices=("record", "review", "playback", "training", "settings"), default=None)
  parser.add_argument("--training-output-dir", type=Path, default=None)
  parser.add_argument("--training-target-epochs", type=int, default=None)
  parser.add_argument("--training-metrics-path", type=Path, default=None)
  parser.add_argument("--training-session-dirs", type=str, default=None)
  parser.add_argument("--training-full-save-interval-steps", type=int, default=None)
  parser.add_argument("--training-micro-batch-size", type=int, default=None)
  parser.add_argument("--training-supervision-policy", choices=("all", "keyframes"), default="keyframes")
  parser.add_argument("--training-debug-profile", action="store_true")
  parser.add_argument("--training-layer-profile", action="store_true")
  parser.add_argument("--training-profile-steps", type=int, default=3)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  run_desktop_app(args)
  return 0


def windows_process_is_admin() -> bool:
  if sys.platform != "win32":
    return True
  try:
    return bool(ctypes.windll.shell32.IsUserAnAdmin())
  except Exception:
    return False


def load_desktop_review_state(session_dir: str | Path) -> DesktopReviewState:
  root = Path(session_dir)
  session = load_recording_session(root)
  steps = tuple(iter_recording_steps(root))
  return DesktopReviewState(session_dir=root, session=session, steps=steps, stats=_stats(steps))


def derived_events_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> tuple[str, ...]:
  return action_preview_for_step(steps, index, action_space="relative_mouse")


def action_preview_for_step(steps: Sequence[Mapping[str, Any]], index: int, *, action_space: str) -> tuple[str, ...]:
  if index < 0 or index + 1 >= len(steps):
    return ()
  current = steps[index]["input_state"]
  next_state = steps[index + 1]["input_state"]
  events: list[str] = []
  _append_human_input_diff(current.get("keys_down", ()), next_state.get("keys_down", ()), "key", events)
  _append_human_input_diff(current.get("mouse_buttons_down", ()), next_state.get("mouse_buttons_down", ()), "mouse", events)
  current_cursor = current["cursor"]
  next_cursor = next_state["cursor"]
  if action_space == "absolute_pointer":
    raw_x = int(next_cursor["x"])
    raw_y = int(next_cursor["y"])
    events.append(f"鼠标移动 x={raw_x} y={raw_y}")
  elif action_space == "relative_mouse":
    dx = int(next_cursor["x"]) - int(current_cursor["x"])
    dy = int(next_cursor["y"]) - int(current_cursor["y"])
    if dx or dy:
      events.append(f"鼠标移动 x={dx} y={dy}")
  else:
    raise ValueError(f"unsupported action space: {action_space}")
  wheel = current.get("wheel_delta", {"dx": 0, "dy": 0})
  if int(wheel.get("dx", 0)) or int(wheel.get("dy", 0)):
    events.append(f"滚轮 x={wheel.get('dx', 0)} y={wheel.get('dy', 0)}")
  return tuple(events)


def target_input_state_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> Mapping[str, Any]:
  if index < 0 or index >= len(steps):
    raise IndexError("step index out of range")
  if index + 1 < len(steps):
    return steps[index + 1]["input_state"]
  return steps[index]["input_state"]


def target_step_index_for_step(steps: Sequence[Mapping[str, Any]], index: int) -> int:
  if index < 0 or index >= len(steps):
    raise IndexError("step index out of range")
  return index + 1 if index + 1 < len(steps) else index


def set_target_cursor_for_step(
  steps: Sequence[dict[str, Any]],
  index: int,
  *,
  cursor_x: int,
  cursor_y: int,
) -> int:
  target_index = target_step_index_for_step(steps, index)
  input_state = steps[target_index].setdefault("input_state", {})
  cursor = dict(input_state.get("cursor") or {})
  reference_width = int(cursor.get("reference_width", 1500))
  reference_height = int(cursor.get("reference_height", 1500))
  reference_width = max(1, reference_width)
  reference_height = max(1, reference_height)
  cursor["x"] = max(0, min(int(round(cursor_x)), reference_width))
  cursor["y"] = max(0, min(int(round(cursor_y)), reference_height))
  cursor.setdefault("reference_width", reference_width)
  cursor.setdefault("reference_height", reference_height)
  cursor.setdefault("coordinate", "recording_viewport_normalized")
  cursor.setdefault("mode", "absolute_pointer")
  input_state["cursor"] = cursor
  return target_index


def toggle_target_input_down(
  steps: Sequence[dict[str, Any]],
  index: int,
  *,
  field: str,
  value: str,
) -> tuple[int, bool]:
  if field not in {"keys_down", "mouse_buttons_down"}:
    raise ValueError(f"unsupported input down field: {field}")
  if not value:
    raise ValueError("input down value must not be empty")
  target_index = target_step_index_for_step(steps, index)
  input_state = steps[target_index].setdefault("input_state", {})
  current = {str(item) for item in input_state.get(field, ())}
  if value in current:
    current.remove(value)
    enabled = False
  else:
    current.add(value)
    enabled = True
  if field == "mouse_buttons_down":
    input_state[field] = sorted(current, key=lambda item: MOUSE_BUTTON_ORDER.get(item, 999))
  else:
    input_state[field] = sorted(current)
  return target_index, enabled


def write_recording_steps(session_dir: str | Path, steps: Sequence[Mapping[str, Any]]) -> None:
  root = Path(session_dir)
  steps_path = root / "steps.jsonl"
  temp_path = root / ".steps.jsonl.tmp"
  with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
    for step in steps:
      handle.write(json.dumps(step, ensure_ascii=False, sort_keys=True) + "\n")
  temp_path.replace(steps_path)


def step_has_press_edge_target(steps: Sequence[Mapping[str, Any]], index: int) -> bool:
  if index < 0 or index + 1 >= len(steps):
    return False
  current_state = steps[index]["input_state"]
  target_state = steps[index + 1]["input_state"]
  current_keys = set(current_state.get("keys_down", ()))
  target_keys = set(target_state.get("keys_down", ()))
  current_buttons = set(current_state.get("mouse_buttons_down", ()))
  target_buttons = set(target_state.get("mouse_buttons_down", ()))
  return bool((target_keys - current_keys) or (target_buttons - current_buttons))


def gallery_cache_is_stale(source_path: Path, cache_path: Path) -> bool:
  if not cache_path.exists():
    return True
  try:
    return cache_path.stat().st_mtime < source_path.stat().st_mtime
  except OSError:
    return True


def gallery_keyframe_index_for_step(keyframes: Sequence[int], step_index: int) -> int | None:
  if not keyframes:
    return None
  target = int(step_index)
  position = bisect_left(keyframes, target)
  if position <= 0:
    return 0
  if position >= len(keyframes):
    return len(keyframes) - 1
  previous_index = position - 1
  previous_step = int(keyframes[previous_index])
  next_step = int(keyframes[position])
  if abs(target - previous_step) <= abs(next_step - target):
    return previous_index
  return position


def build_launch_config_from_values(values: Mapping[str, Any]) -> RecorderLaunchConfig:
  raw_steps = values.get("max_steps", values.get("samples", ""))
  return RecorderLaunchConfig(
    output_dir=Path(str(values["output_dir"])),
    max_steps=None if raw_steps in (None, "") else int(raw_steps),
    interval_ms=int(values["interval_ms"]),
    input_poll_ms=int(values["input_poll_ms"]),
    control_file=None if not values.get("control_file") else Path(str(values["control_file"])),
    task=str(values.get("task", "")),
    overwrite=bool(values.get("overwrite", False)),
    open_review=False,
  )


def run_desktop_app(args: argparse.Namespace) -> None:
  import tkinter as tk
  from tkinter import filedialog, messagebox, simpledialog, ttk

  from PIL import Image, ImageTk

  def widget_background(widget, fallback: str = "#FFFFFF") -> str:
    try:
      value = widget.cget("background")
      if value:
        return str(value)
    except Exception:
      pass
    return fallback

  def draw_round_rect(canvas, x1: int, y1: int, x2: int, y2: int, radius: int, *, fill: str, outline: str = "", tags: str = "") -> None:
    radius = max(1, min(radius, max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)))
    canvas.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill=fill, outline="", tags=tags)
    canvas.create_rectangle(x1, y1 + radius, x2, y2 - radius, fill=fill, outline="", tags=tags)
    canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, fill=fill, outline="", tags=tags)
    canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, fill=fill, outline="", tags=tags)
    canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, fill=fill, outline="", tags=tags)
    canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, fill=fill, outline="", tags=tags)
    if outline:
      canvas.create_line(x1 + radius, y1, x2 - radius, y1, fill=outline, tags=tags)
      canvas.create_line(x2, y1 + radius, x2, y2 - radius, fill=outline, tags=tags)
      canvas.create_line(x1 + radius, y2, x2 - radius, y2, fill=outline, tags=tags)
      canvas.create_line(x1, y1 + radius, x1, y2 - radius, fill=outline, tags=tags)
      canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, outline=outline, style=tk.ARC, tags=tags)
      canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, outline=outline, style=tk.ARC, tags=tags)
      canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, outline=outline, style=tk.ARC, tags=tags)
      canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, outline=outline, style=tk.ARC, tags=tags)

  class RoundedButton(tk.Canvas):
    def __init__(self, parent, text: str, command, *, primary: bool):
      self._command = command
      self._text = text
      self._normal_fill = "#2176D2" if primary else "#FFFFFF"
      self._active_fill = "#1D67B8" if primary else "#F2F6FB"
      self._pressed_fill = "#185AA4" if primary else "#E8EEF7"
      self._text_fill = "#FFFFFF" if primary else "#0F172A"
      self._outline = "#2176D2" if primary else "#CBD5E1"
      self._state = tk.NORMAL
      self._hovered = False
      self._pressed = False
      bg = widget_background(parent)
      width = max(72, min(240, len(text) * 14 + 34))
      super().__init__(
        parent,
        width=width,
        height=32,
        background=bg,
        highlightthickness=0,
        bd=0,
        cursor="hand2",
      )
      self.bind("<Configure>", lambda _event: self._redraw())
      self.bind("<Enter>", self._on_enter)
      self.bind("<Leave>", self._on_leave)
      self.bind("<ButtonPress-1>", self._on_press)
      self.bind("<ButtonRelease-1>", self._on_release)
      self._redraw()

    def configure(self, cnf=None, **kwargs):
      if cnf is not None:
        if isinstance(cnf, str):
          return super().configure(cnf)
        kwargs.update(cnf)
      custom = {
        "text",
        "background",
        "activebackground",
        "foreground",
        "activeforeground",
        "highlightbackground",
        "highlightcolor",
        "state",
      }
      for key in list(kwargs):
        value = kwargs[key]
        if key not in custom:
          continue
        kwargs.pop(key)
        if key == "text":
          self._text = str(value)
        elif key == "background":
          self._normal_fill = str(value)
        elif key == "activebackground":
          self._active_fill = str(value)
        elif key == "foreground":
          self._text_fill = str(value)
        elif key in {"highlightbackground", "highlightcolor"}:
          self._outline = str(value)
        elif key == "state":
          self._state = str(value)
      if kwargs:
        super().configure(**kwargs)
      self._redraw()

    config = configure

    def cget(self, key):
      if key == "text":
        return self._text
      if key == "state":
        return self._state
      return super().cget(key)

    def _current_fill(self) -> str:
      if self._state == tk.DISABLED:
        return "#E5EAF1"
      if self._pressed:
        return self._pressed_fill
      if self._hovered:
        return self._active_fill
      return self._normal_fill

    def _redraw(self) -> None:
      self.delete("all")
      width = max(2, self.winfo_width())
      height = max(2, self.winfo_height())
      text_fill = "#94A3B8" if self._state == tk.DISABLED else self._text_fill
      outline = "#CBD5E1" if self._state == tk.DISABLED else self._outline
      draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill=self._current_fill(), outline=outline, tags="button")
      self.create_text(
        width // 2,
        height // 2,
        text=self._text,
        fill=text_fill,
        font=("Microsoft YaHei UI", 10),
        width=max(20, width - 14),
      )

    def _on_enter(self, _event) -> None:
      self._hovered = True
      self._redraw()

    def _on_leave(self, _event) -> None:
      self._hovered = False
      self._pressed = False
      self._redraw()

    def _on_press(self, _event) -> None:
      if self._state == tk.DISABLED:
        return
      self._pressed = True
      self._redraw()

    def _on_release(self, event) -> None:
      if self._state == tk.DISABLED:
        return
      was_pressed = self._pressed
      self._pressed = False
      self._redraw()
      if was_pressed and 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
        self._command()

  class RoundedEntry(tk.Canvas):
    def __init__(self, parent, var):
      bg = widget_background(parent)
      super().__init__(parent, height=34, background=bg, highlightthickness=0, bd=0)
      self._outline = "#CBD5E1"
      self.configure(height=32)
      self.entry = tk.Entry(
        self,
        textvariable=var,
        relief=tk.FLAT,
        borderwidth=0,
        highlightthickness=0,
        background="#FFFFFF",
        foreground="#0F172A",
        insertbackground="#0F172A",
        font=("Microsoft YaHei UI", 10),
      )
      self._window = self.create_window(11, 6, anchor=tk.NW, window=self.entry)
      self.bind("<Configure>", self._redraw)
      self.bind("<Button-1>", lambda _event: self.entry.focus_set())
      self.entry.bind("<FocusIn>", lambda _event: self._set_focus(True))
      self.entry.bind("<FocusOut>", lambda _event: self._set_focus(False))
      self._redraw()

    def _set_focus(self, focused: bool) -> None:
      self._outline = "#7BA7D9" if focused else "#CBD5E1"
      self._redraw()

    def _redraw(self, _event=None) -> None:
      super().delete("entry_bg")
      width = max(2, self.winfo_width())
      height = max(2, self.winfo_height())
      draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill="#FFFFFF", outline=self._outline, tags="entry_bg")
      self.tag_lower("entry_bg")
      self.itemconfigure(self._window, width=max(1, width - 22), height=max(1, height - 12))

    def get(self):
      return self.entry.get()

    def delete(self, *args):
      return self.entry.delete(*args)

    def insert(self, *args):
      return self.entry.insert(*args)

  class RoundedDropdown(tk.Canvas):
    def __init__(self, parent, var, *, choices: Sequence[str], command=None):
      self._var = var
      self._choices = tuple(str(choice) for choice in choices)
      self._command = command
      self._hovered = False
      self._menu = tk.Menu(parent, tearoff=0, borderwidth=0, activeborderwidth=0)
      for choice in self._choices:
        self._menu.add_command(label=choice, command=lambda value=choice: self._select(value))
      bg = widget_background(parent)
      super().__init__(
        parent,
        width=74,
        height=32,
        background=bg,
        highlightthickness=0,
        bd=0,
        cursor="hand2",
      )
      self.bind("<Configure>", lambda _event: self._redraw())
      self.bind("<Enter>", self._on_enter)
      self.bind("<Leave>", self._on_leave)
      self.bind("<Button-1>", self._show_menu)
      try:
        self._var.trace_add("write", lambda *_args: self._redraw())
      except Exception:
        pass
      self._redraw()

    def _select(self, value: str) -> None:
      self._var.set(value)
      self._redraw()
      if self._command is not None:
        self._command()

    def _show_menu(self, _event=None) -> None:
      self._menu.post(self.winfo_rootx(), self.winfo_rooty() + self.winfo_height() + 2)

    def _on_enter(self, _event=None) -> None:
      self._hovered = True
      self._redraw()

    def _on_leave(self, _event=None) -> None:
      self._hovered = False
      self._redraw()

    def _redraw(self) -> None:
      self.delete("all")
      width = max(2, self.winfo_width())
      height = max(2, self.winfo_height())
      outline = "#9DB5D3" if self._hovered else "#CBD5E1"
      fill = "#F7FAFE" if self._hovered else "#FFFFFF"
      draw_round_rect(self, 1, 1, width - 1, height - 1, 8, fill=fill, outline=outline, tags="dropdown")
      self.create_text(
        13,
        height // 2,
        anchor=tk.W,
        text=str(self._var.get()),
        fill="#0F172A",
        font=("Microsoft YaHei UI", 10),
      )
      cx = width - 15
      cy = height // 2 + 1
      self.create_polygon(cx - 4, cy - 2, cx + 4, cy - 2, cx, cy + 3, fill="#5B6B82", outline="")

  class IntentTextDialog:
    def __init__(self, app, *, title: str, initial_text: str):
      self.app = app
      self.tk = app.tk
      self.result: str | None = None
      self.window = self.tk.Toplevel(app.root)
      self.window.title(title)
      self.window.configure(background="#F4F7FB")
      self.window.transient(app.root)
      self.window.grab_set()
      self.window.resizable(True, True)
      self.window.geometry("620x430")

      root = self.tk.Frame(self.window, background="#F4F7FB", padx=18, pady=16)
      root.pack(fill=self.tk.BOTH, expand=True)

      self.tk.Label(
        root,
        text="当前帧意图",
        background="#F4F7FB",
        foreground="#0F172A",
        font=("Microsoft YaHei UI", 11, "bold"),
      ).pack(anchor=self.tk.W)

      self.text = self.tk.Text(
        root,
        height=5,
        wrap=self.tk.WORD,
        relief=self.tk.FLAT,
        borderwidth=0,
        highlightthickness=1,
        highlightbackground="#CBD5E1",
        highlightcolor="#7BA7D9",
        background="#FFFFFF",
        foreground="#0F172A",
        insertbackground="#0F172A",
        font=("Microsoft YaHei UI", 10),
      )
      self.text.pack(fill=self.tk.X, pady=(8, 14))
      self.text.insert("1.0", initial_text)

      middle = self.tk.Frame(root, background="#F4F7FB")
      middle.pack(fill=self.tk.BOTH, expand=True)
      left = self.tk.Frame(middle, background="#F4F7FB")
      left.pack(side=self.tk.LEFT, fill=self.tk.BOTH, expand=True)
      right = self.tk.Frame(middle, background="#F4F7FB")
      right.pack(side=self.tk.LEFT, fill=self.tk.Y, padx=(12, 0))

      self.tk.Label(
        left,
        text="保留的意图文本",
        background="#F4F7FB",
        foreground="#334155",
        font=("Microsoft YaHei UI", 10),
      ).pack(anchor=self.tk.W)
      list_frame = self.tk.Frame(left, background="#FFFFFF", highlightthickness=1, highlightbackground="#CBD5E1")
      list_frame.pack(fill=self.tk.BOTH, expand=True, pady=(6, 0))
      self.listbox = self.tk.Listbox(
        list_frame,
        relief=self.tk.FLAT,
        borderwidth=0,
        activestyle="none",
        background="#FFFFFF",
        foreground="#0F172A",
        selectbackground="#DCEBFF",
        selectforeground="#0F172A",
        font=("Microsoft YaHei UI", 10),
        height=7,
      )
      scrollbar = self.tk.Scrollbar(list_frame, orient=self.tk.VERTICAL, command=self.listbox.yview)
      self.listbox.configure(yscrollcommand=scrollbar.set)
      self.listbox.pack(side=self.tk.LEFT, fill=self.tk.BOTH, expand=True, padx=8, pady=8)
      scrollbar.pack(side=self.tk.RIGHT, fill=self.tk.Y)
      self.listbox.bind("<<ListboxSelect>>", self._apply_selected)
      self.listbox.bind("<Double-Button-1>", self._apply_selected)

      app._record_button(right, "保留", self._keep_current_text, primary=True).pack(fill=self.tk.X, ipadx=18, ipady=4, pady=(26, 8))
      app._record_button(right, "删除选项", self._delete_selected, primary=False).pack(fill=self.tk.X, ipadx=18, ipady=4)

      bottom = self.tk.Frame(root, background="#F4F7FB")
      bottom.pack(fill=self.tk.X, pady=(16, 0))
      app._record_button(bottom, "OK", self._ok, primary=True).pack(side=self.tk.RIGHT, ipadx=28, ipady=4)
      app._record_button(bottom, "Cancel", self._cancel, primary=False).pack(side=self.tk.RIGHT, padx=(0, 10), ipadx=22, ipady=4)

      self.window.protocol("WM_DELETE_WINDOW", self._cancel)
      self.window.bind("<Control-Return>", lambda _event: self._ok())
      self.window.bind("<Escape>", lambda _event: self._cancel())
      self._refresh_list()
      self.text.focus_set()

      self.window.update_idletasks()
      width = self.window.winfo_width()
      height = self.window.winfo_height()
      x = app.root.winfo_rootx() + max(0, (app.root.winfo_width() - width) // 2)
      y = app.root.winfo_rooty() + max(0, (app.root.winfo_height() - height) // 2)
      self.window.geometry(f"{width}x{height}+{x}+{y}")

    def show(self) -> str | None:
      self.app.root.wait_window(self.window)
      return self.result

    def _current_text(self) -> str:
      return self.text.get("1.0", self.tk.END).strip()

    def _set_text(self, value: str) -> None:
      self.text.delete("1.0", self.tk.END)
      self.text.insert("1.0", value)
      self.text.focus_set()

    def _refresh_list(self) -> None:
      self.listbox.delete(0, self.tk.END)
      if self.app.review_state is None:
        return
      for item in intent_text_presets_from_session(self.app.review_state.session):
        self.listbox.insert(self.tk.END, item)

    def _apply_selected(self, _event=None) -> None:
      selection = self.listbox.curselection()
      if not selection:
        return
      self._set_text(str(self.listbox.get(selection[0])))

    def _keep_current_text(self) -> None:
      text = self._current_text()
      if not text or self.app.review_state is None:
        return
      upsert_intent_text_preset(self.app.review_state.session_dir, text)
      self.app.review_state = load_desktop_review_state(self.app.review_state.session_dir)
      self._refresh_list()

    def _delete_selected(self) -> None:
      selection = self.listbox.curselection()
      if not selection or self.app.review_state is None:
        return
      text = str(self.listbox.get(selection[0]))
      remove_intent_text_preset(self.app.review_state.session_dir, text)
      self.app.review_state = load_desktop_review_state(self.app.review_state.session_dir)
      self._refresh_list()

    def _ok(self) -> None:
      self.result = self._current_text()
      self.window.destroy()

    def _cancel(self) -> None:
      self.result = None
      self.window.destroy()

  class GuiRecorderDesktopApp:
    def __init__(self, root: tk.Tk):
      self.root = root
      self.root.title("GUI Recorder Studio")
      self.root.geometry("1420x880+40+40")
      self.root.minsize(1180, 760)
      self.root.configure(background="#F4F7FB")
      self.recording_process: subprocess.Popen | None = None
      self.training_process: subprocess.Popen | None = None
      self.control_window = None
      self.review_state: DesktopReviewState | None = None
      self.selected_step = 0
      self.keyframe_interval_s = tk.StringVar(value="10")
      self.gallery_keyframes: list[int] = []
      self.gallery_selection: set[int] = set()
      self.gallery_drag_start: int | None = None
      self.gallery_drag_mode: str | None = None
      self.player_photo = None
      self.player_bg_photo = None
      self.player_photo_cache: OrderedDict[tuple[str, int, int], tuple[Any, tuple[int, int]]] = OrderedDict()
      self.player_bg_photo_cache: OrderedDict[tuple[int, int], Any] = OrderedDict()
      self.player_photo_cache_limit = 72
      self.player_preload_after_id = None
      self.player_render_size: tuple[int, int] | None = None
      self.player_image_bounds: tuple[int, int, int, int] | None = None
      self.player_cursor_marker: tuple[float, float, int] | None = None
      self.cursor_dragging = False
      self.cursor_drag_moved = False
      self.cursor_drag_target_index: int | None = None
      self.gallery_photos: list[Any] = []
      self.gallery_photo_cache: dict[tuple[int, int, int], Any] = {}
      self.gallery_cache_paths: dict[int, Path] = {}
      self.gallery_cache_lock = threading.Lock()
      self.gallery_cache_generation = 0
      self.gallery_cache_done = 0
      self.gallery_cache_total = 0
      self.gallery_cache_building = False
      self.gallery_cache_message = ""
      self.steps_write_lock = threading.Lock()
      self.steps_write_generation = 0
      self.steps_write_running = False
      self.steps_write_status = ""
      self.gallery_render_after_id = None
      self.gallery_render_sync_to_selected = False
      self.progress_handle_photo = None
      self.gallery_handle_photo = None
      self.progress_boundary_hitboxes: list[tuple[int, int, int, int, int]] = []
      self.playing = False
      self.fast_forward_active = False
      self.speed_overlay_text = ""
      self.speed_overlay_until = 0.0
      self.review_sash_initialized = False
      self.current_page = "record"
      self.viewport_rect: tuple[int, int, int, int] | None = None
      self.drag_handle: str | None = None

      self.output_dir = tk.StringVar(value=str(args.output_dir))
      self.session_dir = tk.StringVar(value=str(args.session_dir or args.output_dir))
      self.max_steps = tk.StringVar(value="" if args.max_steps is None else str(args.max_steps))
      self.interval_ms = tk.StringVar(value=str(args.interval_ms))
      self.input_poll_ms = tk.StringVar(value=str(args.input_poll_ms))
      self.task = tk.StringVar(value=args.task)
      self.output_mode = tk.StringVar(value="overwrite" if args.overwrite else "continue")
      self.status = tk.StringVar(value="Ready")
      self.current_task_text = tk.StringVar(value="")
      self.gallery_intent_text = tk.StringVar(value="")
      self.frame_intent_text = tk.StringVar(value="")
      self.training_action_space = tk.StringVar(value="absolute_pointer")
      self.training_session_dirs = tk.StringVar(value=str(args.training_session_dirs or args.session_dir or args.output_dir))
      self.training_model_path = tk.StringVar(value=str(Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.6-35B-A3B"))
      training_output_dir = args.training_output_dir or default_training_output_dir()
      self.training_output_dir = tk.StringVar(value=str(training_output_dir))
      self.training_target_epochs = tk.StringVar(value=str(args.training_target_epochs or 5))
      self.training_max_context_tokens = tk.StringVar(value="32768")
      self.training_window_layers = tk.StringVar(value="1")
      self.training_window_steps = tk.StringVar(value="100")
      self.training_full_save_interval_steps = tk.StringVar(value=str(args.training_full_save_interval_steps or 100))
      self.training_learning_rate = tk.StringVar(value="0.00001")
      self.training_gradient_bucket_layers = tk.StringVar(value="4")
      self.training_gpu_resident_chunk_layers = tk.StringVar(value="2")
      self.training_checkpoint_recompute_layers = tk.StringVar(value="2")
      self.training_continuous_cache_block_size = tk.StringVar(value="128")
      self.training_micro_batch_size = tk.StringVar(value=str(args.training_micro_batch_size or 4))
      self.training_supervision_policy = tk.StringVar(value=str(args.training_supervision_policy or "keyframes"))
      self.training_debug_profile = tk.BooleanVar(value=bool(args.training_debug_profile))
      self.training_layer_profile = tk.BooleanVar(value=bool(args.training_layer_profile))
      self.training_profile_steps = tk.StringVar(value=str(args.training_profile_steps if args.training_profile_steps is not None else 3))
      self.training_metrics_path = tk.StringVar(value="" if args.training_metrics_path is None else str(args.training_metrics_path))
      self.training_progress_text = tk.StringVar(value="未开始")
      self.training_status_text = tk.StringVar(value="等待训练")
      self.training_latest_full_save_text = "-"
      self.training_summary_cache_key: tuple[str, ...] = ()
      self.training_summary_cache = None
      self.training_metrics_poll_after_id = None
      self.training_stop_requested = False
      self.mouse_warning_text = ""
      self.mouse_tooltip = None

      self._build_ui(ttk, tk, filedialog, messagebox, simpledialog, Image, ImageTk)
      start_tab = args.start_tab
      if args.session_dir is not None:
        self.load_session()
        self.switch_page(start_tab or "review")
      else:
        self.root.after(0, lambda page=start_tab or "record": self.switch_page(page))

    def _build_ui(self, ttk, tk, filedialog, messagebox, simpledialog, Image, ImageTk) -> None:
      self.ttk = ttk
      self.tk = tk
      self.filedialog = filedialog
      self.messagebox = messagebox
      self.simpledialog = simpledialog
      self.Image = Image
      self.ImageTk = ImageTk
      self._setup_style()

      self.nav_items: dict[str, tuple[Any, Any]] = {}
      self.page_frames: dict[str, Any] = {}
      header = tk.Frame(self.root, background="#FFFFFF", height=58, highlightbackground="#D6DEE9", highlightthickness=1)
      header.pack(fill=tk.X)
      header.pack_propagate(False)
      tk.Label(
        header,
        text="GUI Recorder Studio",
        background="#FFFFFF",
        foreground="#0F172A",
        font=("Microsoft YaHei UI", 12),
      ).pack(side=tk.LEFT, padx=(22, 42))
      nav = tk.Frame(header, background="#FFFFFF")
      nav.pack(side=tk.LEFT, fill=tk.Y)
      for key, label in (("record", "录制"), ("review", "标注"), ("playback", "回放"), ("settings", "设置")):
        self._make_nav_item(nav, key, label)

      self._make_nav_item(nav, "training", "训练")

      self.content_root = tk.Frame(self.root, background="#F4F7FB")
      self.content_root.pack(fill=tk.BOTH, expand=True)
      self.record_tab = tk.Frame(self.content_root, background="#F4F7FB")
      self.review_tab = tk.Frame(self.content_root, background="#F4F7FB")
      self.playback_tab = tk.Frame(self.content_root, background="#F4F7FB")
      self.training_tab = tk.Frame(self.content_root, background="#F4F7FB")
      self.settings_tab = tk.Frame(self.content_root, background="#F4F7FB")
      self.page_frames = {
        "record": self.record_tab,
        "review": self.review_tab,
        "playback": self.playback_tab,
        "training": self.training_tab,
        "settings": self.settings_tab,
      }
      self._build_record_tab()
      self._build_review_tab()
      self._build_playback_tab()
      self._build_training_tab()
      self._build_settings_tab()
      self.switch_page("record")
      ttk.Label(self.root, textvariable=self.status, anchor=tk.W, padding=(10, 5), style="Status.TLabel").pack(fill=tk.X)
      self.root.bind_all("<Left>", self.on_review_previous_frame_key, add="+")
      self.root.bind_all("<Right>", self.on_review_next_frame_key, add="+")
      self.root.bind_all("<Control-Left>", self.on_review_previous_input_down_key, add="+")
      self.root.bind_all("<Control-Right>", self.on_review_next_input_down_key, add="+")
      self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _setup_style(self) -> None:
      style = self.ttk.Style()
      style.theme_use("clam")
      style.configure(".", font=("Microsoft YaHei UI", 9))
      style.configure("TNotebook", background="#FFFFFF", borderwidth=0)
      style.configure("TNotebook.Tab", background="#FFFFFF", foreground="#64748B", padding=(22, 10), borderwidth=0)
      style.map("TNotebook.Tab", background=[("selected", "#FFFFFF")], foreground=[("selected", "#111827")])
      style.configure("App.TFrame", background="#F4F7FB")
      style.configure("Rail.TFrame", background="#FFFFFF")
      style.configure("Panel.TFrame", background="#FFFFFF")
      style.configure("Status.TLabel", background="#F8FAFC", foreground="#4B5563")
      style.configure("Muted.TLabel", background="#FFFFFF", foreground="#64748B")
      style.configure("RailMuted.TLabel", background="#FFFFFF", foreground="#64748B")
      style.configure("PanelTitle.TLabel", background="#FFFFFF", foreground="#111827", font=("Microsoft YaHei UI", 11, "bold"))
      style.configure("Primary.TButton", background="#2176D2", foreground="#FFFFFF", bordercolor="#2176D2", focusthickness=0, padding=(12, 9))
      style.map("Primary.TButton", background=[("active", "#1D67B8"), ("pressed", "#185AA4")], foreground=[("disabled", "#CBD5E1")])
      style.configure("Compact.TButton", background="#FFFFFF", foreground="#111827", bordercolor="#CBD5E1", focusthickness=0, padding=(9, 6))
      style.map("Compact.TButton", background=[("active", "#F2F6FB"), ("pressed", "#E8EEF7")])
      style.configure("TEntry", fieldbackground="#FFFFFF", bordercolor="#CBD5E1", lightcolor="#CBD5E1", darkcolor="#CBD5E1", padding=(6, 4))
      style.configure("TLabelframe", background="#FFFFFF", bordercolor="#D6DEE9")
      style.configure("TLabelframe.Label", background="#FFFFFF", foreground="#64748B")
      style.configure("TRadiobutton", background="#FFFFFF", foreground="#111827")

    def _make_nav_item(self, parent, key: str, label: str) -> None:
      wrapper = self.tk.Frame(parent, background="#FFFFFF", width=70)
      wrapper.pack(side=self.tk.LEFT, fill=self.tk.Y, padx=(0, 2))
      wrapper.pack_propagate(False)
      text = self.tk.Label(
        wrapper,
        text=label,
        background="#FFFFFF",
        foreground="#64748B",
        font=("Microsoft YaHei UI", 10),
        cursor="hand2",
      )
      text.pack(fill=self.tk.BOTH, expand=True)
      underline = self.tk.Frame(wrapper, background="#FFFFFF", height=3)
      underline.pack(fill=self.tk.X, padx=13, pady=(0, 10))
      text.bind("<Button-1>", lambda _event, page=key: self.switch_page(page))
      wrapper.bind("<Button-1>", lambda _event, page=key: self.switch_page(page))
      self.nav_items[key] = (text, underline)

    def switch_page(self, key: str) -> None:
      self.current_page = key
      for page in self.page_frames.values():
        page.pack_forget()
      self.page_frames[key].pack(fill=self.tk.BOTH, expand=True)
      for item_key, (label, underline) in self.nav_items.items():
        active = item_key == key
        label.configure(foreground="#111827" if active else "#64748B")
        underline.configure(background="#2176D2" if active else "#FFFFFF")

    def _review_frame_navigation_allowed(self) -> bool:
      if self.current_page != "review" or self.review_state is None or not self.review_state.steps:
        return False
      focus = self.root.focus_get()
      if focus is None:
        return True
      try:
        widget_class = str(focus.winfo_class())
      except Exception:
        return True
      return widget_class not in {"Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "Listbox"}

    def on_review_previous_frame_key(self, event=None):
      if event is not None and int(getattr(event, "state", 0)) & 0x0004:
        return None
      if not self._review_frame_navigation_allowed():
        return None
      self.previous_frame()
      return "break"

    def on_review_next_frame_key(self, event=None):
      if event is not None and int(getattr(event, "state", 0)) & 0x0004:
        return None
      if not self._review_frame_navigation_allowed():
        return None
      self.next_frame()
      return "break"

    def on_review_previous_input_down_key(self, event=None):
      if not self._review_frame_navigation_allowed():
        return None
      self.previous_input_down_frame()
      return "break"

    def on_review_next_input_down_key(self, event=None):
      if not self._review_frame_navigation_allowed():
        return None
      self.next_input_down_frame()
      return "break"

    def _initialize_review_sash(self, event) -> None:
      if self.review_sash_initialized:
        return
      total_width = int(getattr(event, "width", 0))
      if total_width < 720:
        return
      desired_right_width = 360
      sash_x = max(360, min(total_width - desired_right_width, total_width - 300))
      self.review_paned.sash_place(0, sash_x, 0)
      self.review_sash_initialized = True

    def _build_record_tab(self) -> None:
      tk = self.tk
      root = tk.Frame(self.record_tab, background="#F4F7FB")
      root.pack(fill=tk.BOTH, expand=True)

      rail_shell, rail = self._rounded_container(root, width=328, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      rail_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(22, 25), pady=(26, 24))
      rail.pack_propagate(False)
      rail_inner = tk.Frame(rail, background="#FFFFFF")
      rail_inner.pack(fill=tk.BOTH, expand=True, padx=23, pady=28)
      tk.Label(
        rail_inner,
        text="录制配置",
        background="#FFFFFF",
        foreground="#0F172A",
        font=("Microsoft YaHei UI", 13),
      ).pack(anchor=tk.W, pady=(0, 10))

      self._record_label(rail_inner, "输出目录")
      self._record_entry(rail_inner, self.output_dir).pack(fill=tk.X)
      self._record_button(rail_inner, "选择", self.choose_output_dir, primary=False).pack(anchor=tk.W, pady=(12, 39), ipadx=22)

      self._record_label(rail_inner, "输出模式")
      self.continue_mode_button = self._record_button(
        rail_inner,
        "续录当前目录",
        lambda: self._set_output_mode("continue"),
        primary=True,
      )
      self.continue_mode_button.pack(fill=tk.X, pady=(0, 12))
      self.overwrite_mode_button = self._record_button(
        rail_inner,
        "覆盖并从 0 开始",
        lambda: self._set_output_mode("overwrite"),
        primary=False,
      )
      self.overwrite_mode_button.pack(fill=tk.X, pady=(0, 36))
      self._render_output_mode()

      self._record_label(rail_inner, "任务")
      self._record_entry(rail_inner, self.task).pack(fill=tk.X)
      timing = tk.Frame(rail_inner, background="#FFFFFF")
      timing.pack(fill=tk.X, pady=(4, 12))
      self._record_small_entry(timing, "dt(ms)", self.interval_ms, 0)
      self._record_small_entry(timing, "poll(ms)", self.input_poll_ms, 1)

      advanced = tk.Frame(rail_inner, background="#FFFFFF")
      advanced.pack(fill=tk.X, pady=(0, 12))
      self._record_label(advanced, "最大步数(调试，可空)")
      self._record_entry(advanced, self.max_steps).pack(fill=tk.X)

      tk.Label(
        rail_inner,
        text="拖动右侧矩形四角调整捕获区域。坐标保存为 1500 x 1500 参考系，截图保存原始 PNG。",
        wraplength=250,
        background="#FFFFFF",
        foreground="#64748B",
        justify=tk.LEFT,
        font=("Microsoft YaHei UI", 9),
      ).pack(side=tk.BOTTOM, fill=tk.X, pady=(16, 0))
      self.start_button = self._record_button(rail_inner, "开始录制", self.start_recording, primary=True)
      self.start_button.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 8), ipady=5)

      canvas_shell, canvas_panel = self._rounded_container(root, fill="#E8EEF6", bg="#F4F7FB", radius=16, border="#D6DEE9", pad=8)
      canvas_shell.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 22), pady=(26, 24))
      self.record_canvas = tk.Canvas(canvas_panel, background="#E8EEF6", highlightthickness=0, bd=0)
      self.record_canvas.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)
      self.record_canvas.bind("<Configure>", self._on_record_canvas_configure)
      self.record_canvas.bind("<ButtonPress-1>", self._on_viewport_press)
      self.record_canvas.bind("<B1-Motion>", self._on_viewport_drag)
      self.record_canvas.bind("<ButtonRelease-1>", self._on_viewport_release)

    def _build_review_tab(self) -> None:
      ttk = self.ttk
      tk = self.tk
      root = ttk.Frame(self.review_tab, style="App.TFrame", padding=22)
      root.pack(fill=tk.BOTH, expand=True)

      left_shell, left = self._rounded_container(root, width=368, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      left_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 28))
      left.pack_propagate(False)
      left_scroll = tk.Canvas(left, background="#FFFFFF", highlightthickness=0, bd=0)
      left_scroll.pack(fill=tk.BOTH, expand=True, padx=23, pady=14)
      left_inner = tk.Frame(left_scroll, background="#FFFFFF")
      left_window = left_scroll.create_window(0, 0, anchor=tk.NW, window=left_inner)

      def update_left_scrollregion(_event=None) -> None:
        left_scroll.configure(scrollregion=left_scroll.bbox("all"))

      def resize_left_inner(event) -> None:
        left_scroll.itemconfigure(left_window, width=max(1, event.width))

      def on_left_mousewheel(event) -> str:
        left_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
        return "break"

      left_inner.bind("<Configure>", update_left_scrollregion)
      left_scroll.bind("<Configure>", resize_left_inner)
      left_scroll.bind("<MouseWheel>", on_left_mousewheel)
      left_inner.bind("<MouseWheel>", on_left_mousewheel)
      tk.Label(left_inner, text="标注配置", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 10))
      self._record_label(left_inner, "录制目录")
      self._record_entry(left_inner, self.session_dir).pack(fill=tk.X)
      btn_row = tk.Frame(left_inner, background="#FFFFFF")
      btn_row.pack(fill=tk.X, pady=(4, 8))
      self._record_button(btn_row, "打开录制", self.choose_session_dir, primary=False).pack(side=tk.LEFT, fill=tk.X, padx=(0, 8), ipadx=12)
      self._record_button(btn_row, "载入", self.load_session, primary=False).pack(side=tk.LEFT, fill=tk.X, expand=True)

      self._record_label(left_inner, "关键帧间隔")
      interval_row = tk.Frame(left_inner, background="#FFFFFF")
      interval_row.pack(fill=tk.X, pady=(2, 8))
      self._record_entry(interval_row, self.keyframe_interval_s).pack(side=tk.LEFT, fill=tk.X, expand=True)
      self._record_button(interval_row, "重建画廊", self.rebuild_gallery, primary=False).pack(side=tk.LEFT, padx=(14, 0), ipadx=14)

      self._record_label(left_inner, "训练坐标空间")
      action_space_row = tk.Frame(left_inner, background="#FFFFFF")
      action_space_row.pack(fill=tk.X, pady=(2, 8))
      self.absolute_action_space_button = self._record_button(
        action_space_row,
        "绝对坐标",
        lambda: self.set_training_action_space("absolute_pointer"),
        primary=True,
      )
      self.absolute_action_space_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
      self.relative_action_space_button = self._record_button(
        action_space_row,
        "相对坐标",
        lambda: self.set_training_action_space("relative_mouse"),
        primary=False,
      )
      self.relative_action_space_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
      self.render_training_action_space_buttons()

      task_box = tk.Frame(left_inner, background="#FFFFFF")
      task_box.pack(fill=tk.X, pady=(8, 6))
      tk.Label(task_box, text="任务切分", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 10))
      self._record_button(task_box, "从当前帧新建任务", self.insert_task_boundary, primary=True).pack(fill=tk.X, ipady=4)
      self._record_button(task_box, "删除当前边界", self.delete_task_boundary, primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)
      self._record_label(task_box, "当前任务")
      self._record_entry(task_box, self.current_task_text).pack(fill=tk.X)
      self._record_button(task_box, "保存当前任务", self.save_current_task_text, primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)

      training_box = tk.Frame(left_inner, background="#FFFFFF")
      training_box.pack(fill=tk.X, pady=(8, 6))
      tk.Label(training_box, text="训练有效性", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 4))
      tk.Label(training_box, text="拖动 / 多选关键帧后批量设置是否参与训练", background="#FFFFFF", foreground="#64748B", font=("Microsoft YaHei UI", 9)).pack(anchor=tk.W)
      self._record_button(training_box, "选中范围设为废弃", self.apply_gallery_training_exclude, primary=False).pack(fill=tk.X, pady=(8, 0), ipady=3)
      self._record_button(training_box, "选中范围设为使用", self.apply_gallery_training_include, primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)
      self._record_button(training_box, "清除范围覆盖", self.clear_gallery_training_validity, primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)

      intent_box = tk.Frame(left_inner, background="#FFFFFF")
      intent_box.pack(fill=tk.X)
      tk.Label(intent_box, text="画廊意图", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 10)).pack(anchor=tk.W, pady=(0, 4))
      tk.Label(intent_box, text="拖动 / 多选关键帧后批量标注", background="#FFFFFF", foreground="#64748B", font=("Microsoft YaHei UI", 9)).pack(anchor=tk.W)
      self._record_entry(intent_box, self.gallery_intent_text).pack(fill=tk.X, pady=(6, 8))
      self._record_button(intent_box, "应用到选中缩略图", self.apply_gallery_intent, primary=True).pack(fill=tk.X, ipady=3)
      self._record_button(intent_box, "清除选中意图", self.clear_gallery_intent, primary=False).pack(fill=tk.X, pady=(6, 0), ipady=3)
      self.root.after(0, lambda: self._bind_mousewheel_tree(left_inner, on_left_mousewheel))

      workspace = ttk.Frame(root, style="App.TFrame")
      workspace.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
      top_work = tk.PanedWindow(
        workspace,
        orient=tk.HORIZONTAL,
        background="#F4F7FB",
        bd=0,
        sashwidth=2,
        sashrelief=tk.FLAT,
        opaqueresize=True,
      )
      top_work.pack(fill=tk.BOTH, expand=True)
      self.review_paned = top_work

      center = ttk.Frame(top_work, style="App.TFrame")
      player_shell, player_panel = self._rounded_container(center, fill="#FFFFFF", bg="#F4F7FB", radius=12, border="#D3DCE8", pad=10)
      player_shell.pack(fill=tk.BOTH, expand=True)
      self.player_canvas = tk.Canvas(player_panel, background="#FFFFFF", highlightthickness=0, height=340)
      self.player_canvas.pack(fill=tk.BOTH, expand=True)
      self.player_canvas.bind("<Configure>", lambda _event: self.render_player())
      self.player_canvas.bind("<ButtonPress-1>", self.on_player_mouse_down)
      self.player_canvas.bind("<B1-Motion>", self.on_player_mouse_drag)
      self.player_canvas.bind("<ButtonRelease-1>", self.on_player_mouse_up)

      controls = ttk.Frame(player_panel, style="Panel.TFrame")
      controls.pack(fill=tk.X, pady=(10, 0))

      control_left = ttk.Frame(controls, style="Panel.TFrame")
      control_left.pack(side=tk.LEFT)
      control_right = ttk.Frame(controls, style="Panel.TFrame")
      control_right.pack(side=tk.RIGHT)

      self.play_pause_button = self._icon_button(control_left, "play_pause", self.toggle_play)
      self.play_pause_button.pack(side=tk.LEFT, padx=(0, 6))
      self.fast_forward_button = self._icon_button(control_left, "fast_forward", self.fast_forward_playback)
      self.fast_forward_button.pack(side=tk.LEFT, padx=(0, 8))
      self.time_label = ttk.Label(control_right, text="00:00 / 00:00", style="Muted.TLabel")
      self.time_label.pack(side=tk.LEFT, padx=(0, 18))
      controls = control_right
      ttk.Label(controls, text="速度", style="Muted.TLabel").pack(side=tk.LEFT, padx=(10, 4))
      self.speed = tk.StringVar(value="1.0x")
      self.speed_dropdown = RoundedDropdown(
        control_right,
        self.speed,
        choices=("0.5x", "1.0x", "2.0x", "4.0x"),
        command=self.on_speed_selected,
      )
      self.speed_dropdown.pack(side=tk.LEFT)

      self.progress_canvas = tk.Canvas(player_panel, height=28, background="#FFFFFF", highlightthickness=0)
      self.progress_canvas.pack(fill=tk.X, pady=(8, 2))
      self.progress_canvas.bind("<Configure>", lambda _event: self.render_progress())
      self.progress_canvas.bind("<Button-1>", self.on_progress_click)
      self.progress_canvas.bind("<B1-Motion>", self.on_progress_click)

      right_wrapper = tk.Frame(top_work, background="#F4F7FB", width=360)
      resize_grip = tk.Canvas(right_wrapper, width=12, background="#F4F7FB", highlightthickness=0, bd=0, cursor="sb_h_double_arrow")
      resize_grip.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

      def draw_inspector_resize_grip(event) -> None:
        resize_grip.delete("all")
        cy = max(44, event.height // 2)
        self._draw_round_rect(resize_grip, 4, cy - 32, 8, cy + 32, 3, fill="#D8E2EF", outline="#D8E2EF", tags="grip")
        for offset in (-14, 0, 14):
          resize_grip.create_oval(4, cy + offset - 2, 8, cy + offset + 2, fill="#8EA0B8", outline="", tags="grip")

      def drag_inspector_resize_grip(event) -> None:
        total_width = max(1, top_work.winfo_width())
        sash_x = event.x_root - top_work.winfo_rootx()
        sash_x = max(360, min(sash_x, total_width - 300))
        top_work.sash_place(0, sash_x, 0)

      resize_grip.bind("<Configure>", draw_inspector_resize_grip)
      resize_grip.bind("<ButtonPress-1>", drag_inspector_resize_grip)
      resize_grip.bind("<B1-Motion>", drag_inspector_resize_grip)

      right_shell, right = self._rounded_container(right_wrapper, width=340, fill="#FFFFFF", bg="#F4F7FB", radius=12, border="#D3DCE8", pad=12)
      right_shell.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
      right.pack_propagate(False)
      right_scroll = tk.Canvas(right, background="#FFFFFF", highlightthickness=0, bd=0)
      right_scroll.pack(fill=tk.BOTH, expand=True)
      right_inner = tk.Frame(right_scroll, background="#FFFFFF")
      right_window = right_scroll.create_window(0, 0, anchor=tk.NW, window=right_inner)

      def update_right_scrollregion(_event=None) -> None:
        right_scroll.configure(scrollregion=right_scroll.bbox("all"))

      def resize_right_inner(event) -> None:
        right_scroll.itemconfigure(right_window, width=max(1, event.width))

      def on_right_mousewheel(event) -> str:
        right_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")
        return "break"

      right_inner.bind("<Configure>", update_right_scrollregion)
      right_scroll.bind("<Configure>", resize_right_inner)
      right_scroll.bind("<MouseWheel>", on_right_mousewheel)
      right_inner.bind("<MouseWheel>", on_right_mousewheel)
      right = right_inner
      ttk.Label(right, text="当前帧检查", style="PanelTitle.TLabel").pack(anchor=tk.W)
      self.keyboard_canvas = tk.Canvas(right, height=116, background="#FFFFFF", highlightthickness=0)
      self.keyboard_canvas.pack(fill=tk.X, pady=(8, 4))
      self.keyboard_canvas.bind("<Configure>", lambda _event: self.render_inspector())
      self.mouse_canvas = tk.Canvas(right, height=68, background="#FFFFFF", highlightthickness=0)
      self.mouse_canvas.pack(fill=tk.X, pady=(0, 4))
      self.mouse_canvas.bind("<Configure>", lambda _event: self.render_inspector())
      self.keyboard_canvas.configure(cursor="hand2")
      self.mouse_canvas.configure(cursor="hand2")
      self.mouse_label = tk.Label(
        right,
        text="鼠标: -",
        background="#FFFFFF",
        foreground="#64748B",
        anchor=tk.W,
        font=("Microsoft YaHei UI", 9),
      )
      self.mouse_label.pack(fill=tk.X)
      self.mouse_label.bind("<Enter>", self.show_mouse_warning_tooltip)
      self.mouse_label.bind("<Leave>", self.hide_mouse_warning_tooltip)
      self.mouse_canvas.bind("<Enter>", self.show_mouse_warning_tooltip)
      self.mouse_canvas.bind("<Leave>", self.hide_mouse_warning_tooltip)

      tk.Label(right, text="操作", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(8, 5))
      action_shell, action_box = self._rounded_container(right, height=74, fill="#FFFFFF", bg="#FFFFFF", radius=10, border="#D3DCE8", pad=10)
      action_shell.pack(fill=tk.X)
      self.action_text = tk.Text(action_box, height=3, wrap=tk.WORD, borderwidth=0, background="#F8FAFC")
      self.action_text.pack(fill=tk.X)

      tk.Label(right, text="当前帧训练", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 5))
      training_shell, training_frame = self._rounded_container(right, height=74, fill="#FFF7F5", bg="#FFFFFF", radius=10, border="#F7C7BE", pad=10)
      training_shell.pack(fill=tk.X)
      training_row = tk.Frame(training_frame, background="#FFF7F5")
      training_row.pack(fill=tk.X, pady=(8, 0))
      self.effective_training_label = self._record_button(training_row, "默认：参与训练", lambda: None, primary=False)
      self.effective_training_label.configure(background="#FCE6E2", activebackground="#FCE6E2", highlightbackground="#FCE6E2")
      self.effective_training_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=3)
      self._record_button(training_row, "强制使用", lambda: self.set_current_frame_training_override(TRAINING_MODE_INCLUDE), primary=False).pack(side=tk.LEFT, padx=(0, 8), ipadx=8, ipady=3)
      self._record_button(training_row, "强制废弃", lambda: self.set_current_frame_training_override(TRAINING_MODE_EXCLUDE), primary=False).pack(side=tk.LEFT, padx=(0, 8), ipadx=8, ipady=3)
      self._record_button(training_row, "恢复继承", self.clear_current_frame_training_override, primary=False).pack(side=tk.LEFT, ipadx=8, ipady=3)

      tk.Label(right, text="意图", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(10, 5))
      intent_shell, intent_frame = self._rounded_container(right, height=92, fill="#FFFFFF", bg="#FFFFFF", radius=10, border="#D3DCE8", pad=10)
      intent_shell.pack(fill=tk.X)
      intent_row = tk.Frame(intent_frame, background="#FFFFFF")
      intent_row.pack(fill=tk.X, pady=(8, 0))
      self.effective_intent_label = self._record_button(intent_row, "继承: -", self.clear_frame_intent_override, primary=False)
      self.effective_intent_label.configure(background="#E7F6EC", activebackground="#DDF1E5", highlightbackground="#E7F6EC")
      self.effective_intent_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=3)
      self._record_button(intent_row, "文字覆盖", self.save_frame_intent_override, primary=False).pack(side=tk.LEFT, padx=(0, 8), ipadx=8, ipady=3)
      self._record_button(intent_row, "显式置空", self.set_frame_intent_empty, primary=False).pack(side=tk.LEFT, ipadx=8, ipady=3)

      self.root.after(0, lambda: self._bind_mousewheel_tree(right_inner, on_right_mousewheel))

      top_work.add(center, minsize=360)
      top_work.add(right_wrapper, minsize=300)
      top_work.bind("<Configure>", self._initialize_review_sash)

      gallery_shell, gallery_panel = self._rounded_container(workspace, height=178, fill="#FFFFFF", bg="#F4F7FB", radius=12, border="#D3DCE8", pad=10)
      gallery_shell.pack(fill=tk.X, pady=(22, 0))
      self.gallery_canvas = tk.Canvas(gallery_panel, height=152, background="#FFFFFF", highlightthickness=0)
      self.gallery_canvas.configure(xscrollcommand=self.on_gallery_xscroll)
      self.gallery_canvas.pack(fill=tk.X)
      self.gallery_canvas.bind("<Configure>", lambda _event: self.render_gallery())
      self.gallery_scroll_first = 0.0
      self.gallery_scroll_last = 1.0
      self.gallery_canvas.bind("<ButtonPress-1>", self.on_gallery_press)
      self.gallery_canvas.bind("<B1-Motion>", self.on_gallery_drag)
      self.gallery_canvas.bind("<ButtonRelease-1>", self.on_gallery_release)

    def _build_playback_tab(self) -> None:
      frame = self.ttk.Frame(self.playback_tab, style="App.TFrame", padding=18)
      frame.pack(fill=self.tk.BOTH, expand=True)
      self.ttk.Label(frame, text="回放执行器将在训练和量化链路稳定后接入。", style="Muted.TLabel").pack(anchor=self.tk.W)

    def _build_training_tab(self) -> None:
      tk = self.tk
      root = tk.Frame(self.training_tab, background="#F4F7FB")
      root.pack(fill=tk.BOTH, expand=True)

      rail_shell, rail = self._rounded_container(root, width=330, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      rail_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(22, 25), pady=(26, 24))
      rail.pack_propagate(False)
      rail_inner = tk.Frame(rail, background="#FFFFFF")
      rail_inner.pack(fill=tk.BOTH, expand=True, padx=23, pady=28)
      tk.Label(rail_inner, text="训练配置", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 10))

      self._record_label(rail_inner, "Sessions")
      self._record_entry(rail_inner, self.training_session_dirs).pack(fill=tk.X)
      session_buttons = tk.Frame(rail_inner, background="#FFFFFF")
      session_buttons.pack(fill=tk.X, pady=(12, 18))
      self._record_button(session_buttons, "添加", self.add_training_session_dir, primary=False).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8), ipady=3)
      self._record_button(session_buttons, "清空", self.clear_training_session_dirs, primary=False).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=3)

      self._record_label(rail_inner, "Base model")
      self._record_entry(rail_inner, self.training_model_path).pack(fill=tk.X)
      self._record_label(rail_inner, "Output / Resume")
      self._record_entry(rail_inner, self.training_output_dir).pack(fill=tk.X)

      small = tk.Frame(rail_inner, background="#FFFFFF")
      small.pack(fill=tk.X, pady=(4, 8))
      self._record_small_entry(small, "Epochs", self.training_target_epochs, 0)
      self._record_small_entry(small, "Context tokens", self.training_max_context_tokens, 1)

      batch = tk.Frame(rail_inner, background="#FFFFFF")
      batch.pack(fill=tk.X, pady=(0, 8))
      self._record_small_entry(batch, "Micro batch", self.training_micro_batch_size, 0)
      self._record_small_entry(batch, "Full save", self.training_full_save_interval_steps, 1)

      self._record_label(rail_inner, "Supervision")
      supervision_menu = tk.OptionMenu(rail_inner, self.training_supervision_policy, "keyframes", "all")
      supervision_menu.configure(
        background="#FFFFFF",
        activebackground="#EEF5FF",
        foreground="#0F172A",
        highlightthickness=1,
        highlightbackground="#C9D7E8",
        relief=tk.FLAT,
      )
      supervision_menu.pack(fill=tk.X, pady=(0, 8), ipady=3)

      window = tk.Frame(rail_inner, background="#FFFFFF")
      window.pack(fill=tk.X, pady=(0, 8))
      self._record_small_entry(window, "Window layers", self.training_window_layers, 0)
      self._record_small_entry(window, "Window steps", self.training_window_steps, 1)

      advanced = tk.Frame(rail_inner, background="#FFFFFF")
      advanced.pack(fill=tk.X, pady=(0, 10))
      self._record_label(advanced, "高级显存参数")
      self._record_label(advanced, "Learning rate")
      self._record_entry(advanced, self.training_learning_rate).pack(fill=tk.X, pady=(0, 6))
      self._record_label(advanced, "Gradient bucket layers")
      self._record_entry(advanced, self.training_gradient_bucket_layers).pack(fill=tk.X, pady=(0, 6))
      self._record_label(advanced, "GPU chunk layers")
      self._record_entry(advanced, self.training_gpu_resident_chunk_layers).pack(fill=tk.X, pady=(0, 6))
      self._record_label(advanced, "Recompute layers")
      self._record_entry(advanced, self.training_checkpoint_recompute_layers).pack(fill=tk.X, pady=(0, 6))
      self._record_label(advanced, "Cache block tokens")
      self._record_entry(advanced, self.training_continuous_cache_block_size).pack(fill=tk.X, pady=(0, 6))
      tk.Checkbutton(
        advanced,
        text="Debug profile",
        variable=self.training_debug_profile,
        background="#FFFFFF",
        activebackground="#FFFFFF",
        foreground="#0F172A",
        selectcolor="#FFFFFF",
        anchor=tk.W,
      ).pack(fill=tk.X)
      tk.Checkbutton(
        advanced,
        text="Detailed layer profile",
        variable=self.training_layer_profile,
        background="#FFFFFF",
        activebackground="#FFFFFF",
        foreground="#0F172A",
        selectcolor="#FFFFFF",
        anchor=tk.W,
      ).pack(fill=tk.X)
      self._record_label(advanced, "Profile steps")
      self._record_entry(advanced, self.training_profile_steps).pack(fill=tk.X, pady=(0, 6))

      self._record_button(rail_inner, "检查数据", self.inspect_training_sessions, primary=False).pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 10), ipady=4)
      self._record_button(rail_inner, "开始训练", self.start_training, primary=True).pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 8), ipady=5)

      center = tk.Frame(root, background="#F4F7FB")
      center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 22), pady=(26, 24))
      loss_shell, loss_panel = self._rounded_container(center, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      loss_shell.pack(fill=tk.BOTH, expand=True, pady=(0, 18))
      tk.Label(loss_panel, text="Loss 曲线 + 明细表", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, padx=18, pady=(16, 4))
      self.training_loss_canvas = tk.Canvas(loss_panel, background="#FFFFFF", highlightthickness=0, height=250)
      self.training_loss_canvas.pack(fill=tk.X, padx=22, pady=(0, 8))
      self.training_loss_table = tk.Text(loss_panel, height=7, background="#FFFFFF", foreground="#0F172A", relief=tk.FLAT, font=("Consolas", 9))
      self.training_loss_table.pack(fill=tk.X, padx=22, pady=(0, 18))
      self.training_loss_table.insert("1.0", "Step    Epoch   位置             Window   Loss     Session\n")
      self.training_loss_table.configure(state=tk.DISABLED)
      self.training_loss_canvas.bind("<Configure>", self.render_training_loss_canvas)

      timeline_shell, timeline_panel = self._rounded_container(center, height=245, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      timeline_shell.pack(fill=tk.X)
      timeline_shell.pack_propagate(False)
      tk.Label(timeline_panel, text="Epoch / Session 时间线", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, padx=18, pady=(16, 4))
      self.training_timeline_canvas = tk.Canvas(timeline_panel, background="#FFFFFF", highlightthickness=0, height=150)
      self.training_timeline_canvas.pack(fill=tk.X, expand=True, padx=22, pady=(0, 12))
      self.training_timeline_canvas.bind("<Configure>", self.render_training_timeline_canvas)

      right_shell, right = self._rounded_container(root, width=430, fill="#FFFFFF", bg="#F4F7FB", radius=14, border="#D3DCE8", pad=8)
      right_shell.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 22), pady=(26, 24))
      right.pack_propagate(False)
      right_inner = tk.Frame(right, background="#FFFFFF")
      right_inner.pack(fill=tk.BOTH, expand=True, padx=20, pady=22)
      tk.Label(right_inner, text="状态与产物", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 13)).pack(anchor=tk.W, pady=(0, 12))
      self.training_status_box = tk.Text(right_inner, height=10, background="#F8FAFC", foreground="#0F172A", relief=tk.FLAT, font=("Consolas", 9))
      self.training_status_box.pack(fill=tk.X, pady=(0, 14))
      self.training_status_box.insert("1.0", "current_window: -\nwindow_step: -\ncurrent_session: -\nepoch_position: -\ncache: -\ncache_tokens: -\nkv_blocks: -\nlast_checkpoint: -\n")
      self.training_status_box.configure(state=tk.DISABLED)
      tk.Label(right_inner, text="最近输出", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 8))
      self.training_output_box = tk.Text(right_inner, height=6, background="#F8FAFC", foreground="#0F172A", relief=tk.FLAT, font=("Consolas", 8))
      self.training_output_box.pack(fill=tk.X, pady=(0, 14))
      self.training_output_box.insert("1.0", "等待输出")
      self.training_output_box.configure(state=tk.DISABLED)
      tk.Label(right_inner, text="显存 / 内存", background="#FFFFFF", foreground="#0F172A", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor=tk.W, pady=(2, 8))
      self.training_memory_canvas = tk.Canvas(right_inner, background="#FFFFFF", highlightthickness=0, height=104)
      self.training_memory_canvas.pack(fill=tk.X, pady=(0, 16))
      self.training_memory_canvas.bind("<Configure>", self.render_training_memory_canvas)
      control = tk.Frame(right_inner, background="#FFFFFF")
      control.pack(fill=tk.X, pady=(0, 18))
      self._record_button(control, "Resume", self.resume_training, primary=False).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10), ipady=4)
      self._record_button(control, "Stop", self.stop_training, primary=False).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
      tk.Label(right_inner, textvariable=self.training_progress_text, background="#EAF8EF", foreground="#0F172A", font=("Microsoft YaHei UI", 9), anchor=tk.W, justify=tk.LEFT, wraplength=360, padx=12, pady=10).pack(fill=tk.X)
      tk.Label(right_inner, textvariable=self.training_status_text, background="#FFFFFF", foreground="#64748B", font=("Microsoft YaHei UI", 9), anchor=tk.W, wraplength=360, justify=tk.LEFT).pack(fill=tk.X, pady=(12, 0))

      self.root.after(0, self.render_training_loss_canvas)
      self.root.after(0, self.render_training_timeline_canvas)
      self.root.after(0, self.render_training_memory_canvas)

    def _build_settings_tab(self) -> None:
      frame = self.ttk.Frame(self.settings_tab, style="App.TFrame", padding=18)
      frame.pack(fill=self.tk.BOTH, expand=True)
      self.ttk.Label(frame, text="热键和缩略图高级设置预留。当前默认关闭热键，缩略图缓存默认启用。", style="Muted.TLabel").pack(anchor=self.tk.W)

    def _labeled_entry(self, parent, label: str, var) -> None:
      self.ttk.Label(parent, text=label, style="Muted.TLabel").pack(anchor=self.tk.W, pady=(8, 2))
      self.ttk.Entry(parent, textvariable=var).pack(fill=self.tk.X)

    def _small_labeled_entry(self, parent, label: str, var, column: int) -> None:
      box = self.ttk.Frame(parent, style="Rail.TFrame")
      box.grid(row=0, column=column, sticky=self.tk.EW, padx=(0 if column == 0 else 6, 0))
      parent.grid_columnconfigure(column, weight=1)
      self.ttk.Label(box, text=label, style="Muted.TLabel").pack(anchor=self.tk.W)
      self.ttk.Entry(box, textvariable=var, width=10).pack(fill=self.tk.X)

    def _record_label(self, parent, text: str) -> None:
      self.tk.Label(
        parent,
        text=text,
        background="#FFFFFF",
        foreground="#64748B",
        font=("Microsoft YaHei UI", 9),
      ).pack(anchor=self.tk.W, pady=(7, 3))

    def _record_entry(self, parent, var):
      return RoundedEntry(parent, var)

    def _record_small_entry(self, parent, label: str, var, column: int) -> None:
      box = self.tk.Frame(parent, background="#FFFFFF")
      box.grid(row=0, column=column, sticky=self.tk.EW, padx=(0 if column == 0 else 24, 0), pady=(14, 10))
      parent.grid_columnconfigure(column, weight=1)
      self.tk.Label(
        box,
        text=label,
        background="#FFFFFF",
        foreground="#64748B",
        font=("Microsoft YaHei UI", 9),
      ).pack(anchor=self.tk.W, pady=(0, 6))
      self._record_entry(box, var).pack(fill=self.tk.X)

    def _record_button(self, parent, text: str, command, *, primary: bool):
      return RoundedButton(parent, text, command, primary=primary)

    def _bind_mousewheel_tree(self, widget, callback) -> None:
      try:
        widget.bind("<MouseWheel>", callback, add="+")
      except Exception:
        return
      for child in widget.winfo_children():
        self._bind_mousewheel_tree(child, callback)

    def _icon_button(self, parent, kind: str, command):
      canvas = self.tk.Canvas(
        parent,
        width=38,
        height=32,
        background="#FFFFFF",
        highlightthickness=0,
        bd=0,
        cursor="hand2",
      )
      canvas._gui_icon_kind = kind
      canvas._gui_icon_hover = False

      def redraw(_event=None) -> None:
        self._draw_icon_button(canvas)

      def enter(_event=None) -> None:
        canvas._gui_icon_hover = True
        self._draw_icon_button(canvas)

      def leave(_event=None) -> None:
        canvas._gui_icon_hover = False
        self._draw_icon_button(canvas)

      canvas.bind("<Configure>", redraw)
      canvas.bind("<Enter>", enter)
      canvas.bind("<Leave>", leave)
      canvas.bind("<Button-1>", lambda _event: command())
      self.root.after(0, redraw)
      return canvas

    def _draw_icon_button(self, canvas) -> None:
      canvas.delete("all")
      width = max(38, int(canvas.winfo_width() or 38))
      height = max(32, int(canvas.winfo_height() or 32))
      hover = bool(getattr(canvas, "_gui_icon_hover", False))
      kind = str(getattr(canvas, "_gui_icon_kind", ""))
      scale = 4
      image = self.Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 0))
      draw = self.ImageDraw.Draw(image) if hasattr(self, "ImageDraw") else None
      if draw is None:
        from PIL import ImageDraw

        self.ImageDraw = ImageDraw
        draw = self.ImageDraw.Draw(image)
      active = kind == "fast_forward" and self.fast_forward_active
      if hover or active:
        bg = "#EAF3FF" if active else "#F2F7FD"
        draw.rounded_rectangle(
          (2 * scale, 2 * scale, (width - 2) * scale, (height - 2) * scale),
          radius=9 * scale,
          fill=bg,
        )
      icon = "#2F80ED" if active else "#5B6B82"
      cx = width * scale // 2
      cy = height * scale // 2
      if kind == "play_pause" and self.playing:
        bar_w = 4 * scale
        bar_h = 15 * scale
        gap = 4 * scale
        radius = 1 * scale
        draw.rounded_rectangle((cx - gap - bar_w, cy - bar_h // 2, cx - gap, cy + bar_h // 2), radius=radius, fill=icon)
        draw.rounded_rectangle((cx + gap, cy - bar_h // 2, cx + gap + bar_w, cy + bar_h // 2), radius=radius, fill=icon)
      elif kind == "play_pause":
        draw.polygon(
          [
            (cx - 5 * scale, cy - 9 * scale),
            (cx - 5 * scale, cy + 9 * scale),
            (cx + 10 * scale, cy),
          ],
          fill=icon,
        )
      elif kind == "fast_forward":
        draw.polygon(
          [
            (cx - 12 * scale, cy - 8 * scale),
            (cx - 12 * scale, cy + 8 * scale),
            (cx - 1 * scale, cy),
          ],
          fill=icon,
        )
        draw.polygon(
          [
            (cx - 1 * scale, cy - 8 * scale),
            (cx - 1 * scale, cy + 8 * scale),
            (cx + 10 * scale, cy),
          ],
          fill=icon,
        )
      image = image.resize((width, height), self.Image.Resampling.LANCZOS)
      photo = self.ImageTk.PhotoImage(image)
      canvas._gui_icon_photo = photo
      canvas.create_image(0, 0, anchor=self.tk.NW, image=photo)

    def _render_playback_controls(self) -> None:
      if hasattr(self, "play_pause_button"):
        self._draw_icon_button(self.play_pause_button)
      if hasattr(self, "fast_forward_button"):
        self._draw_icon_button(self.fast_forward_button)

    def _rounded_container(
      self,
      parent,
      *,
      width: int | None = None,
      height: int | None = None,
      fill: str = "#FFFFFF",
      bg: str = "#F4F7FB",
      radius: int = 8,
      border: str = "#D3DCE8",
      pad: int = 8,
    ):
      canvas = self.tk.Canvas(
        parent,
        width=width if width is not None else 1,
        height=height if height is not None else 1,
        background=bg,
        highlightthickness=0,
        bd=0,
      )
      inner = self.tk.Frame(canvas, background=fill)
      window = canvas.create_window(pad, pad, anchor=self.tk.NW, window=inner)

      def redraw(event) -> None:
        canvas.delete("rounded_bg")
        self._draw_round_rect(
          canvas,
          1,
          1,
          max(2, event.width - 1),
          max(2, event.height - 1),
          radius,
          fill=fill,
          outline=border,
          tags="rounded_bg",
        )
        canvas.tag_lower("rounded_bg")
        canvas.itemconfigure(window, width=max(1, event.width - pad * 2), height=max(1, event.height - pad * 2))

      canvas.bind("<Configure>", redraw)
      return canvas, inner

    def _draw_round_rect(self, canvas, x1: int, y1: int, x2: int, y2: int, radius: int, *, fill: str, outline: str, tags: str) -> None:
      radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
      canvas.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill=fill, outline="", tags=tags)
      canvas.create_rectangle(x1, y1 + radius, x2, y2 - radius, fill=fill, outline="", tags=tags)
      canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, fill=fill, outline="", tags=tags)
      canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, fill=fill, outline="", tags=tags)
      canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, fill=fill, outline="", tags=tags)
      canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, fill=fill, outline="", tags=tags)
      canvas.create_line(x1 + radius, y1, x2 - radius, y1, fill=outline, tags=tags)
      canvas.create_line(x2, y1 + radius, x2, y2 - radius, fill=outline, tags=tags)
      canvas.create_line(x1 + radius, y2, x2 - radius, y2, fill=outline, tags=tags)
      canvas.create_line(x1, y1 + radius, x1, y2 - radius, fill=outline, tags=tags)
      canvas.create_arc(x1, y1, x1 + radius * 2, y1 + radius * 2, start=90, extent=90, outline=outline, style=self.tk.ARC, tags=tags)
      canvas.create_arc(x2 - radius * 2, y1, x2, y1 + radius * 2, start=0, extent=90, outline=outline, style=self.tk.ARC, tags=tags)
      canvas.create_arc(x2 - radius * 2, y2 - radius * 2, x2, y2, start=270, extent=90, outline=outline, style=self.tk.ARC, tags=tags)
      canvas.create_arc(x1, y2 - radius * 2, x1 + radius * 2, y2, start=180, extent=90, outline=outline, style=self.tk.ARC, tags=tags)

    def _draw_progress_handle(self, canvas, x: int, y: int, attr_name: str) -> None:
      size = 17
      scale = 4
      image = self.Image.new("RGBA", (size * scale, size * scale), (255, 255, 255, 0))
      draw = self.ImageDraw.Draw(image) if hasattr(self, "ImageDraw") else None
      if draw is None:
        from PIL import ImageDraw

        self.ImageDraw = ImageDraw
        draw = self.ImageDraw.Draw(image)
      inset = 3 * scale
      draw.ellipse(
        (inset, inset, size * scale - inset - 1, size * scale - inset - 1),
        fill="#FFFFFF",
        outline="#2F80ED",
        width=2 * scale,
      )
      image = image.resize((size, size), self.Image.Resampling.LANCZOS)
      photo = self.ImageTk.PhotoImage(image)
      setattr(self, attr_name, photo)
      canvas.create_image(x, y, image=photo)

    def _set_output_mode(self, value: str) -> None:
      self.output_mode.set(value)
      self._render_output_mode()

    def _render_output_mode(self) -> None:
      if not hasattr(self, "continue_mode_button"):
        return
      for value, button in (("continue", self.continue_mode_button), ("overwrite", self.overwrite_mode_button)):
        active = self.output_mode.get() == value
        button.configure(
          background="#2176D2" if active else "#FFFFFF",
          activebackground="#1D67B8" if active else "#F2F6FB",
          foreground="#FFFFFF" if active else "#0F172A",
          activeforeground="#FFFFFF" if active else "#0F172A",
          highlightbackground="#2176D2" if active else "#CBD5E1",
          highlightcolor="#2176D2" if active else "#CBD5E1",
        )

    def render_training_action_space_buttons(self) -> None:
      if not hasattr(self, "absolute_action_space_button"):
        return
      for value, button in (
        ("absolute_pointer", self.absolute_action_space_button),
        ("relative_mouse", self.relative_action_space_button),
      ):
        active = self.training_action_space.get() == value
        button.configure(
          background="#2176D2" if active else "#FFFFFF",
          activebackground="#1D67B8" if active else "#F2F6FB",
          foreground="#FFFFFF" if active else "#0F172A",
          activeforeground="#FFFFFF" if active else "#0F172A",
          highlightbackground="#2176D2" if active else "#CBD5E1",
          highlightcolor="#2176D2" if active else "#CBD5E1",
        )

    def set_training_action_space(self, value: str) -> None:
      if value not in ("absolute_pointer", "relative_mouse"):
        raise ValueError(f"unsupported action space: {value}")
      self.training_action_space.set(value)
      self.render_training_action_space_buttons()
      if self.review_state is None:
        return
      write_training_action_space(self.review_state.session_dir, value)
      self.review_state = load_desktop_review_state(self.review_state.session_dir)
      self.training_action_space.set(training_action_space_from_session(self.review_state.session))
      self.render_training_action_space_buttons()
      self.render_selected_step()
      self.status.set("训练坐标空间已保存")

    def choose_output_dir(self) -> None:
      selected = self.filedialog.askdirectory(initialdir=str(Path(self.output_dir.get()).parent))
      if selected:
        self.output_dir.set(selected)

    def choose_session_dir(self) -> None:
      selected = self.filedialog.askdirectory(initialdir=str(Path(self.session_dir.get()).parent))
      if selected:
        self.session_dir.set(selected)

    def add_training_session_dir(self) -> None:
      initial = self._training_session_dir_list()
      initialdir = str(initial[-1].parent if initial else Path(self.training_session_dirs.get() or ".").parent)
      selected = self.filedialog.askdirectory(initialdir=initialdir)
      if not selected:
        return
      values = [str(path) for path in initial]
      if selected not in values:
        values.append(selected)
      self.training_session_dirs.set(";".join(values))
      self.render_training_timeline_canvas()

    def clear_training_session_dirs(self) -> None:
      self.training_session_dirs.set("")
      self.render_training_timeline_canvas()

    def inspect_training_sessions(self) -> None:
      try:
        argv = self._training_command("production-session-inspect")
      except Exception as exc:
        self.messagebox.showerror("训练配置错误", str(exc))
        return
      self._run_training_subprocess(argv, "Inspecting training sessions")

    def start_training(self) -> None:
      try:
        argv = self._training_command("production-session-train")
      except Exception as exc:
        self.messagebox.showerror("训练配置错误", str(exc))
        return
      self._run_training_subprocess(argv, "Training started")

    def resume_training(self) -> None:
      self.start_training()

    def stop_training(self) -> None:
      if self.training_process is None:
        self.training_status_text.set("没有正在运行的训练进程")
        return
      try:
        self.training_stop_requested = True
        terminate_process_tree(self.training_process)
      except Exception as exc:
        self.training_status_text.set(f"停止失败: {exc}")
        return
      self.training_status_text.set("Stop 已发送；当前未完成 epoch 效果允许丢失")

    def _training_session_dir_list(self) -> list[Path]:
      raw = self.training_session_dirs.get().replace("\n", ";")
      return [Path(item.strip()) for item in raw.split(";") if item.strip()]

    def _training_command(self, qwen_mode: str) -> list[str]:
      session_dirs = self._training_session_dir_list()
      if not session_dirs:
        raise ValueError("至少选择一个 session 目录")
      output_dir = Path(self.training_output_dir.get())
      argv, metrics_path = build_production_training_command(
        qwen_mode=qwen_mode,
        session_dirs=session_dirs,
        model_path=self.training_model_path.get(),
        output_dir=output_dir,
        target_epochs=self.training_target_epochs.get(),
        max_context_tokens=self.training_max_context_tokens.get(),
        train_layer_window_size=self.training_window_layers.get(),
        train_layer_window_steps=self.training_window_steps.get(),
        gradient_bucket_layers=self.training_gradient_bucket_layers.get(),
        gpu_resident_chunk_layers=self.training_gpu_resident_chunk_layers.get(),
        checkpoint_recompute_layers=self.training_checkpoint_recompute_layers.get(),
        continuous_cache_block_size_tokens=self.training_continuous_cache_block_size.get(),
        micro_batch_size=self.training_micro_batch_size.get(),
        supervision_policy=self.training_supervision_policy.get(),
        full_save_interval_steps=self.training_full_save_interval_steps.get(),
        learning_rate=self.training_learning_rate.get(),
      )
      self.training_metrics_path.set(str(metrics_path))
      return argv

    def _run_training_subprocess(self, argv: Sequence[str], status: str) -> None:
      if self.training_process is not None:
        self.training_status_text.set("训练进程已经在运行")
        return
      log_path = Path(self.training_output_dir.get()) / "training-subprocess.log"
      log_path.parent.mkdir(parents=True, exist_ok=True)
      self.training_status_text.set(status)
      self.status.set(status)
      self.training_stop_requested = False
      self._start_training_metrics_poll()

      def worker() -> None:
        output: list[str] = []
        try:
          env = dict(os.environ)
          env["PYTHONUNBUFFERED"] = "1"
          if bool(self.training_debug_profile.get()) or bool(self.training_layer_profile.get()):
            env["GUIPILOT_TRAIN_PROFILE"] = "1"
            env["GUIPILOT_TRAIN_PROFILE_STEPS"] = str(max(0, int(self.training_profile_steps.get() or "3")))
          if bool(self.training_layer_profile.get()):
            env["GUIPILOT_TRAIN_LAYER_PROFILE"] = "1"
          with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write("\n" + "=" * 80 + "\n")
            log_file.write(f"command={' '.join(str(item) for item in argv)}\n")
            log_file.flush()
            self.root.after(0, lambda path=log_path: self.training_status_text.set(f"{status}; log: {path}"))
            process = subprocess.Popen(
              list(argv),
              cwd=str(ROOT),
              stdout=subprocess.PIPE,
              stderr=subprocess.STDOUT,
              text=True,
              encoding="utf-8",
              errors="replace",
              env=env,
            )
            self.training_process = process
            assert process.stdout is not None
            for line in process.stdout:
              log_file.write(line)
              log_file.flush()
              output.append(line.rstrip())
              if len(output) > 12:
                output = output[-12:]
              self.root.after(0, lambda lines=tuple(output): self._update_training_status_output(lines))
            return_code = process.wait()
            log_file.write(f"return_code={return_code}\n")
            log_file.flush()
        except Exception as exc:
          self.training_process = None
          self.root.after(0, self._stop_training_metrics_poll)
          self.root.after(0, lambda: self.training_status_text.set(f"训练命令失败: {exc}"))
          return
        self.training_process = None
        self.root.after(0, lambda: self._training_subprocess_finished(return_code, tuple(output)))

      threading.Thread(target=worker, daemon=True).start()

    def _start_training_metrics_poll(self) -> None:
      self._stop_training_metrics_poll()
      self.training_metrics_poll_after_id = self.root.after(750, self._poll_training_metrics)

    def _stop_training_metrics_poll(self) -> None:
      if self.training_metrics_poll_after_id is None:
        return
      try:
        self.root.after_cancel(self.training_metrics_poll_after_id)
      except Exception:
        pass
      self.training_metrics_poll_after_id = None

    def _poll_training_metrics(self) -> None:
      self.training_metrics_poll_after_id = None
      self.render_training_loss_canvas()
      self.render_training_timeline_canvas()
      self.render_training_memory_canvas()
      if self.training_process is not None:
        self.training_metrics_poll_after_id = self.root.after(1000, self._poll_training_metrics)

    def _update_training_status_output(self, lines: Sequence[str]) -> None:
      phase_status = self._training_status_from_output_lines(lines)
      if phase_status:
        self.training_status_text.set(phase_status)
        self.status.set(phase_status)
      for line in lines:
        if line.startswith("qwen_production_fixed_step_artifact=finished"):
          self.training_latest_full_save_text = _compact_training_artifact_line(line)
      output_box = getattr(self, "training_output_box", None)
      if output_box is not None:
        output_box.configure(state=self.tk.NORMAL)
        output_box.delete("1.0", self.tk.END)
        output_box.insert("1.0", "\n".join(lines) if lines else "等待输出")
        output_box.configure(state=self.tk.DISABLED)
      self.render_training_loss_canvas()
      self.render_training_timeline_canvas()
      self.render_training_memory_canvas()

    def _training_status_from_output_lines(self, lines: Sequence[str]) -> str | None:
      return training_status_from_output_lines(lines)

    def _training_subprocess_finished(self, return_code: int, lines: Sequence[str]) -> None:
      self._stop_training_metrics_poll()
      self._update_training_status_output(lines)
      if return_code == 0:
        self.training_status_text.set("训练命令完成")
        self.status.set("Training command finished")
      elif self.training_stop_requested:
        self.training_status_text.set("训练已停止；当前未完成 epoch 效果允许丢失")
        self.status.set("Training stopped")
      else:
        self.training_status_text.set(f"训练命令退出: {return_code}")
        self.status.set(f"Training exited: {return_code}")
      self.render_training_loss_canvas()
      self.render_training_timeline_canvas()

    def render_training_loss_canvas(self, _event=None) -> None:
      canvas = getattr(self, "training_loss_canvas", None)
      if canvas is None:
        return
      canvas.delete("all")
      width = max(300, int(canvas.winfo_width() or 300))
      height = max(180, int(canvas.winfo_height() or 220))
      left, top, right, bottom = 48, 18, width - 18, height - 28
      for index in range(5):
        y = top + index * (bottom - top) / 4
        canvas.create_line(left, y, right, y, fill="#D9E2EF")
      for index in range(7):
        x = left + index * (right - left) / 6
        canvas.create_line(x, top, x, bottom, fill="#EDF2F8")
      losses = self._read_training_losses()
      if not losses:
        canvas.create_text((left + right) / 2, (top + bottom) / 2, text="等待 loss 指标", fill="#64748B", font=("Microsoft YaHei UI", 10))
        self._update_training_loss_table(())
        return
      values = [loss for _step, loss, _metrics in losses[-40:]]
      min_loss = min(values)
      max_loss = max(values)
      if min_loss == max_loss:
        min_loss -= 0.5
        max_loss += 0.5
      points = []
      for index, value in enumerate(values):
        x = left + (right - left) * index / max(1, len(values) - 1)
        y = bottom - (value - min_loss) * (bottom - top) / (max_loss - min_loss)
        points.append((x, y))
      for a, b in zip(points, points[1:]):
        canvas.create_line(a[0], a[1], b[0], b[1], fill="#2378D4", width=3)
      for point in points[:: max(1, len(points) // 6)]:
        canvas.create_oval(point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3, fill="#FFFFFF", outline="#2378D4", width=2)
      canvas.create_text(left, bottom + 15, text=f"step {losses[-len(values)][0]}", fill="#64748B", anchor=self.tk.W, font=("Microsoft YaHei UI", 8))
      canvas.create_text(right, bottom + 15, text=f"latest {losses[-1][0]}", fill="#64748B", anchor=self.tk.E, font=("Microsoft YaHei UI", 8))
      self._update_training_loss_table(losses[-6:])

    def render_training_timeline_canvas(self, _event=None) -> None:
      canvas = getattr(self, "training_timeline_canvas", None)
      if canvas is None:
        return
      canvas.delete("all")
      width = max(320, int(canvas.winfo_width() or 600))
      left, right = 30, width - 30
      y = 40
      session_dirs = self._training_session_dir_list()
      colors = ["#2378D4", "#2F9461", "#8055B2", "#D57A2A", "#0B8A8F"]
      latest = self._latest_training_metric()
      self._update_training_status_box(latest)
      summary = self._training_sequence_summary()
      boundaries = tuple(getattr(summary, "session_boundaries", ()) or ())
      total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
      if boundaries and total_duration_ms > 0:
        for index, boundary in enumerate(boundaries):
          start_frac = max(0.0, min(1.0, int(boundary.start_ms) / total_duration_ms))
          end_frac = max(start_frac, min(1.0, int(boundary.end_ms) / total_duration_ms))
          x = left + (right - left) * start_frac
          next_x = left + (right - left) * end_frac
          if next_x <= x:
            next_x = min(right, x + 1)
          color = colors[index % len(colors)]
          canvas.create_line(x, y, next_x, y, fill=color, width=10, capstyle=self.tk.ROUND)
          if index > 0:
            canvas.create_line(x, y - 20, x, y + 28, fill="#111827", width=2)
          label = f"Session {index + 1}"
          canvas.create_text(x + 6, y + 25, text=label, fill="#64748B", anchor=self.tk.W, font=("Microsoft YaHei UI", 8))
      else:
        count = max(1, len(session_dirs))
        x = left
        for index in range(count):
          next_x = left + (right - left) * (index + 1) / count
          color = colors[index % len(colors)]
          canvas.create_line(x, y, next_x, y, fill=color, width=10, capstyle=self.tk.ROUND)
          if index > 0:
            canvas.create_line(x, y - 20, x, y + 28, fill="#111827", width=2)
          label = f"Session {index + 1}"
          canvas.create_text(x + 6, y + 25, text=label, fill="#64748B", anchor=self.tk.W, font=("Microsoft YaHei UI", 8))
          x = next_x
      handle_x = left + (right - left) * self._training_timeline_fraction(latest, summary)
      canvas.create_oval(handle_x - 8, y - 12, handle_x + 8, y + 12, fill="#FFFFFF", outline="#2378D4", width=3)
      canvas.create_text(handle_x, y + 52, text="当前", fill="#2378D4", font=("Microsoft YaHei UI", 8))
      progress = self._training_progress_summary(latest, summary)
      self.training_progress_text.set(progress)
      canvas.create_text(left, y + 76, text=progress, fill="#0F172A", anchor=self.tk.W, font=("Microsoft YaHei UI", 10))

    def _training_sequence_summary(self):
      session_dirs = self._training_session_dir_list()
      key = tuple(str(path) for path in session_dirs) + (self.training_supervision_policy.get(),)
      if key == self.training_summary_cache_key:
        return self.training_summary_cache
      self.training_summary_cache_key = key
      self.training_summary_cache = None
      if not session_dirs:
        return None
      try:
        self.training_summary_cache = inspect_session_training_sequence(session_dirs)
      except Exception:
        self.training_summary_cache = None
      return self.training_summary_cache

    def render_training_memory_canvas(self, _event=None) -> None:
      canvas = getattr(self, "training_memory_canvas", None)
      if canvas is None:
        return
      canvas.delete("all")
      width = max(260, int(canvas.winfo_width() or 320))
      rows = self._training_memory_rows()
      if not rows:
        canvas.create_text(width / 2, 58, text="等待 metrics", fill="#64748B", font=("Microsoft YaHei UI", 9))
        return
      max_value = max(1.0, max(value for _label, value, _color in rows))
      y = 10
      for label, value, color in rows[:5]:
        frac = min(1.0, value / max_value)
        canvas.create_text(4, y, text=f"{label}: {value:.2f} GiB", fill="#64748B", anchor=self.tk.W, font=("Microsoft YaHei UI", 8))
        canvas.create_rectangle(4, y + 14, width - 4, y + 23, fill="#EDF2F7", outline="#EDF2F7")
        canvas.create_rectangle(4, y + 14, 4 + (width - 8) * frac, y + 23, fill=color, outline=color)
        y += 23

    def _training_memory_rows(self) -> list[tuple[str, float, str]]:
      latest = self._latest_training_metric()
      metrics = latest[2] if latest is not None else {}
      return training_memory_rows_from_metrics(metrics)

    def _update_training_status_box(self, latest: tuple[int, float, dict[str, Any]] | None) -> None:
      box = getattr(self, "training_status_box", None)
      if box is None:
        return
      if latest is None:
        lines = [
          "current_window: -",
          "window_step: -",
          "current_session: -",
          "epoch_position: -",
          "cache: -",
          "cache_tokens: -",
          "kv_blocks: -",
          "last_checkpoint: -",
          f"full_save: {getattr(self, 'training_latest_full_save_text', '-')}",
          training_profile_config_line(
            debug_profile=bool(self.training_debug_profile.get()),
            layer_profile=bool(self.training_layer_profile.get()),
            profile_steps=self.training_profile_steps.get(),
          ),
        ]
      else:
        step, _loss, metrics = latest
        metric_payloads = self._read_training_metric_payloads()
        profile_sample_available = any(_metrics_payload_has_profile_stage_seconds(payload) for payload in metric_payloads)
        epoch_position = metrics.get("epoch_position", "-")
        epoch_steps = metrics.get("epoch_steps", "-")
        checkpoint = metrics.get("checkpoint_path") or "-"
        cache_enabled = metrics.get("continuous_cache_adapter", "-")
        cache_replayed = metrics.get("continuous_cache_prefix_replayed", "-")
        cache_base = metrics.get("cache_base_seq_len", "-")
        cache_suffix = metrics.get("cache_train_suffix_tokens", "-")
        full_seq = metrics.get("full_batch_nonpad_tokens", metrics.get("full_batch_seq_len", "-"))
        cache_blocks = metrics.get("cache_working_kv_blocks", "-")
        cache_block_tokens = metrics.get("continuous_cache_block_size_tokens", "-")
        batch_size = metrics.get("batch_size", "-")
        lines = [
          f"current_window: {metrics.get('train_window_index', '-')}",
          f"window_step: {metrics.get('cpu_optimizer_step', step)}",
          f"batch_size: {batch_size}",
          f"current_session: {metrics.get('session_id', '-')}",
          f"epoch_position: {epoch_position} / {epoch_steps}",
          *training_step_time_lines_from_metrics(metrics, profile_sample_available=profile_sample_available),
          *training_profile_summary_lines_from_records(metric_payloads),
          f"cache: enabled={cache_enabled} replay={cache_replayed}",
          f"cache_tokens: base={cache_base} suffix={cache_suffix} full={full_seq}",
          f"kv_blocks: working={cache_blocks} block_tokens={cache_block_tokens}",
          f"last_checkpoint: {checkpoint}",
          f"full_save: {getattr(self, 'training_latest_full_save_text', '-')}",
          training_profile_config_line(
            debug_profile=bool(self.training_debug_profile.get()),
            layer_profile=bool(self.training_layer_profile.get()),
            profile_steps=self.training_profile_steps.get(),
          ),
        ]
      box.configure(state=self.tk.NORMAL)
      box.delete("1.0", self.tk.END)
      box.insert("1.0", "\n".join(lines))
      box.configure(state=self.tk.DISABLED)

    def _read_training_metric_payloads(self, *, max_lines: int = 240) -> tuple[dict[str, Any], ...]:
      path = Path(self.training_metrics_path.get()) if self.training_metrics_path.get() else Path(self.training_output_dir.get()) / "qwen-production-session-metrics.jsonl"
      if not path.exists():
        return ()
      records: list[dict[str, Any]] = []
      try:
        for line in _read_text_tail_lines(path, max_lines=max_lines):
          if not line:
            continue
          payload = json.loads(line)
          if isinstance(payload, dict):
            records.append(payload)
      except Exception:
        return ()
      return tuple(records)

    def _read_training_losses(self, *, include_skipped: bool = False) -> tuple[tuple[int, float, dict[str, Any]], ...]:
      records: list[tuple[int, float, dict[str, Any]]] = []
      try:
        for payload in self._read_training_metric_payloads(max_lines=240):
          metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics", {}), dict) else {}
          if bool(metrics.get("loss_skipped")) and not include_skipped:
            continue
          records.append((int(payload.get("step", len(records) + 1)), float(payload["loss"]), metrics))
      except Exception:
        return ()
      return tuple(records)

    def _latest_training_metric(self) -> tuple[int, float, dict[str, Any]] | None:
      losses = self._read_training_losses(include_skipped=True)
      return losses[-1] if losses else None

    def _training_timeline_fraction(self, latest: tuple[int, float, dict[str, Any]] | None, summary) -> float:
      if latest is None:
        return 0.0
      step, _loss, metrics = latest
      sequence_position_ms = metrics.get("sequence_position_ms")
      total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
      if sequence_position_ms is not None and total_duration_ms > 0:
        return max(0.0, min(1.0, int(sequence_position_ms) / total_duration_ms))
      epoch_position = metrics.get("epoch_position")
      epoch_steps = metrics.get("epoch_steps")
      if epoch_position is not None and epoch_steps:
        return max(0.0, min(1.0, int(epoch_position) / max(1, int(epoch_steps))))
      target_steps = metrics.get("target_steps")
      if target_steps:
        return max(0.0, min(1.0, int(step) / max(1, int(target_steps))))
      return 0.0

    def _training_progress_summary(self, latest: tuple[int, float, dict[str, Any]] | None, summary) -> str:
      target_epochs = self._training_target_epochs_int()
      if latest is None:
        planned_turns = self._training_planned_steps_per_epoch(summary)
        if planned_turns:
          return f"planned epoch: {target_epochs}   total step: {planned_turns * target_epochs}"
        return "not started"
      step, loss, metrics = latest
      target_steps = int(metrics.get("target_steps") or max(1, step))
      epoch_steps = int(metrics.get("epoch_steps") or max(1, self._training_planned_steps_per_epoch(summary) or 1))
      completed_epochs = int(step) // max(1, epoch_steps)
      sequence_position_ms = int(metrics.get("sequence_position_ms", 0))
      total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)
      position_text = format_ms(sequence_position_ms)
      if total_duration_ms > 0:
        position_text = f"{position_text} / {format_ms(total_duration_ms)}"
      loss_text = "skipped" if bool(metrics.get("loss_skipped")) else f"{loss:.4f}"
      return f"epoch: {completed_epochs} / {target_epochs}   current: {position_text}\nstep: {step} / {target_steps}   loss: {loss_text}"

    def _training_planned_steps_per_epoch(self, summary) -> int:
      if summary is None:
        return 0
      if self.training_supervision_policy.get() == "keyframes":
        keyframes = int(getattr(summary, "keyframe_included_turn_count", 0) or 0)
        if keyframes:
          return keyframes
      return int(getattr(summary, "turn_count", 0) or 0)

    def _training_target_epochs_int(self) -> int:
      try:
        return max(1, int(self.training_target_epochs.get()))
      except Exception:
        return 1

    def _update_training_loss_table(self, rows: Sequence[tuple[int, float, dict[str, Any]]]) -> None:
      table = getattr(self, "training_loss_table", None)
      if table is None:
        return
      lines = ["Step    Epoch   位置             Window   Loss     Session"]
      for step, loss, metrics in rows:
        epoch = metrics.get("epoch", "-")
        position = metrics.get("sequence_position", metrics.get("sequence_position_ms", "-"))
        if isinstance(position, int):
          position = format_ms(position)
        window = metrics.get("train_window_index", metrics.get("window", "-"))
        session = metrics.get("session_id", metrics.get("session_index", metrics.get("session", "-")))
        lines.append(f"{step:<7} {epoch:<7} {str(position):<16} {str(window):<8} {loss:<8.4f} {session}")
      table.configure(state=self.tk.NORMAL)
      table.delete("1.0", self.tk.END)
      table.insert("1.0", "\n".join(lines))
      table.configure(state=self.tk.DISABLED)

    def start_recording(self) -> None:
      if self.recording_process is not None:
        return
      self.root.update_idletasks()
      try:
        values = self._record_values()
        output_dir = Path(values["output_dir"])
        values["control_file"] = str(output_dir / "recorder_control.json")
        config = build_launch_config_from_values(values)
        viewport = self._selected_viewport_geometry()
        argv = build_record_session_argv(config, viewport)
      except Exception as exc:
        self.messagebox.showerror("配置错误", str(exc))
        return
      if sys.platform == "win32" and not windows_process_is_admin():
        keep_going = self.messagebox.askyesno(
          "权限提示",
          "当前客户端不是管理员权限。DNF 等受保护游戏可能无法采集键盘和鼠标按下事件。\n\n"
          "建议关闭客户端后，以管理员身份重新启动再录制。\n\n仍然继续录制吗？",
        )
        if not keep_going:
          self.status.set("Recording cancelled: administrator privilege required for protected games")
          return
      self.status.set(f"Recording: viewport={viewport['left']},{viewport['top']} {viewport['width']}x{viewport['height']}")
      self.start_button.configure(state=self.tk.DISABLED)
      self.root.withdraw()
      self.show_control_window(config.control_file)

      def worker() -> None:
        process = subprocess.Popen(argv, cwd=str(ROOT))
        self.recording_process = process
        return_code = process.wait()
        self.recording_process = None
        self.root.after(0, lambda: self.recording_finished(config.output_dir, return_code))

      threading.Thread(target=worker, daemon=True).start()

    def recording_finished(self, output_dir: Path, return_code: int) -> None:
      self.root.deiconify()
      self.close_control_window()
      self.start_button.configure(state=self.tk.NORMAL)
      if return_code == 0:
        self.status.set("Recording saved")
        self.session_dir.set(str(output_dir))
        self.load_session()
      else:
        self.status.set(f"Recording exited: {return_code}")
        self.messagebox.showerror("录制失败", f"record_session.py exited with code {return_code}")

    def _record_values(self) -> dict[str, Any]:
      return {
        "output_dir": self.output_dir.get(),
        "max_steps": self.max_steps.get(),
        "interval_ms": self.interval_ms.get(),
        "input_poll_ms": self.input_poll_ms.get(),
        "task": self.task.get(),
        "overwrite": self.output_mode.get() == "overwrite",
      }

    def show_control_window(self, control_file: Path | None) -> None:
      if control_file is None:
        return
      window = self.tk.Toplevel(self.root)
      window.title("录制控制")
      window.geometry("330x116+80+80")
      window.attributes("-topmost", True)
      window.protocol("WM_DELETE_WINDOW", lambda: write_recorder_control_command(control_file, "finish"))
      self.ttk.Label(window, text="录制进行中", padding=(10, 8)).pack(anchor=self.tk.W)
      row = self.ttk.Frame(window, padding=(8, 4))
      row.pack(fill=self.tk.X)
      self.ttk.Button(row, text="暂停", command=lambda: write_recorder_control_command(control_file, "pause"), style="Compact.TButton").pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
      self.ttk.Button(row, text="继续", command=lambda: write_recorder_control_command(control_file, "resume"), style="Compact.TButton").pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
      self.ttk.Button(row, text="保存并关闭", command=lambda: write_recorder_control_command(control_file, "finish"), style="Compact.TButton").pack(side=self.tk.LEFT, expand=True, fill=self.tk.X, padx=3)
      self.control_window = window

    def close_control_window(self) -> None:
      if self.control_window is None:
        return
      try:
        self.control_window.destroy()
      except Exception:
        pass
      self.control_window = None

    def _on_record_canvas_configure(self, _event=None) -> None:
      width = self.record_canvas.winfo_width()
      height = self.record_canvas.winfo_height()
      if self.viewport_rect is None:
        margin_x = min(44, max(24, width // 12))
        margin_y = min(44, max(24, height // 12))
        self.viewport_rect = (margin_x, margin_y, max(margin_x + 120, width - margin_x), max(margin_y + 80, height - margin_y))
      self.render_record_viewport()

    def render_record_viewport(self) -> None:
      canvas = self.record_canvas
      canvas.delete("all")
      width = canvas.winfo_width()
      height = canvas.winfo_height()
      canvas.create_rectangle(0, 0, width, height, fill="#E8EEF6", outline="")
      if self.viewport_rect is None:
        return
      x1, y1, x2, y2 = self.viewport_rect
      self._draw_round_rect(canvas, x1, y1, x2, y2, 10, fill="#F8FAFC", outline="#111827", tags="viewport")
      grid_color = "#DDE5EF"
      for index in range(1, 11):
        gx = x1 + int((x2 - x1) * index / 11)
        canvas.create_line(gx, y1, gx, y2, fill=grid_color)
      for index in range(1, 8):
        gy = y1 + int((y2 - y1) * index / 8)
        canvas.create_line(x1, gy, x2, gy, fill=grid_color)
      info = f"录制区域 {max(0, x2 - x1)}×{max(0, y2 - y1)}  坐标 1500×1500"
      pill_x1 = x1 + 20
      pill_y1 = y1 + 22
      pill_w = 360
      pill_h = 34
      self._draw_round_rect(canvas, pill_x1, pill_y1, pill_x1 + pill_w, pill_y1 + pill_h, 10, fill="#FFFFFF", outline="#CBD5E1", tags="viewport_info")
      canvas.create_text(
        pill_x1 + 14,
        pill_y1 + pill_h // 2,
        anchor=self.tk.W,
        text=info,
        fill="#111827",
        font=("Microsoft YaHei UI", 9),
      )
      for name, x, y in self._viewport_handles():
        self._draw_round_rect(canvas, x - 7, y - 7, x + 7, y + 7, 4, fill="#FFFFFF", outline="#111827", tags=name)

    def _viewport_handles(self) -> tuple[tuple[str, int, int], ...]:
      if self.viewport_rect is None:
        return ()
      x1, y1, x2, y2 = self.viewport_rect
      return (("nw", x1, y1), ("ne", x2, y1), ("sw", x1, y2), ("se", x2, y2))

    def _on_viewport_press(self, event) -> None:
      self.drag_handle = None
      for name, x, y in self._viewport_handles():
        if abs(event.x - x) <= 12 and abs(event.y - y) <= 12:
          self.drag_handle = name
          return

    def _on_viewport_drag(self, event) -> None:
      if self.drag_handle is None or self.viewport_rect is None:
        return
      x1, y1, x2, y2 = self.viewport_rect
      x = max(0, min(event.x, self.record_canvas.winfo_width()))
      y = max(0, min(event.y, self.record_canvas.winfo_height()))
      if "n" in self.drag_handle:
        y1 = min(y, y2 - 80)
      if "s" in self.drag_handle:
        y2 = max(y, y1 + 80)
      if "w" in self.drag_handle:
        x1 = min(x, x2 - 120)
      if "e" in self.drag_handle:
        x2 = max(x, x1 + 120)
      self.viewport_rect = (int(x1), int(y1), int(x2), int(y2))
      self.render_record_viewport()

    def _on_viewport_release(self, _event) -> None:
      self.drag_handle = None

    def _selected_viewport_geometry(self) -> dict[str, int]:
      if self.viewport_rect is None:
        raise ValueError("viewport is not initialized")
      x1, y1, x2, y2 = self.viewport_rect
      root_x = self.record_canvas.winfo_rootx()
      root_y = self.record_canvas.winfo_rooty()
      viewport = {
        "left": int(root_x + x1),
        "top": int(root_y + y1),
        "width": int(x2 - x1),
        "height": int(y2 - y1),
      }
      if viewport["width"] <= 0 or viewport["height"] <= 0:
        raise ValueError("viewport width/height must be positive")
      return viewport

    def load_session(self, *, preserve_step: bool = False) -> None:
      previous_step = int(self.selected_step)
      try:
        state = load_desktop_review_state(self.session_dir.get())
      except Exception as exc:
        self.messagebox.showerror("载入失败", str(exc))
        return
      self.review_state = state
      if preserve_step and state.steps:
        self.selected_step = max(0, min(previous_step, len(state.steps) - 1))
      else:
        self.selected_step = 0
      self.gallery_selection.clear()
      self.player_photo_cache.clear()
      self.player_bg_photo_cache.clear()
      self.player_render_size = None
      if self.player_preload_after_id is not None:
        try:
          self.root.after_cancel(self.player_preload_after_id)
        except Exception:
          pass
        self.player_preload_after_id = None
      self.training_action_space.set(training_action_space_from_session(state.session))
      self.render_training_action_space_buttons()
      self._ensure_task_cover()
      self.rebuild_gallery()
      self.render_selected_step()
      self.status.set(f"Loaded session: {state.session_dir} / steps={state.stats['step_count']}")

    def rebuild_gallery(self) -> None:
      if self.review_state is None:
        return
      try:
        interval_s = max(1.0, float(self.keyframe_interval_s.get()))
      except ValueError:
        interval_s = 10.0
        self.keyframe_interval_s.set("10")
      interval_ms = int(interval_s * 1000)
      keyframes: list[int] = []
      next_ts = 0
      for step in self.review_state.steps:
        timestamp = int(step["timestamp_ms"])
        if not keyframes or timestamp >= next_ts:
          keyframes.append(int(step["step_index"]))
          next_ts = timestamp + interval_ms
      self.gallery_keyframes = keyframes
      self.gallery_selection.clear()
      self.gallery_photo_cache.clear()
      self.gallery_cache_paths = {}
      if self.gallery_render_after_id is not None:
        try:
          self.root.after_cancel(self.gallery_render_after_id)
        except Exception:
          pass
        self.gallery_render_after_id = None
      self._start_gallery_cache_build(interval_ms=interval_ms)
      self.render_gallery()

    def _start_gallery_cache_build(self, *, interval_ms: int) -> None:
      if self.review_state is None:
        return
      self.gallery_cache_generation += 1
      generation = self.gallery_cache_generation
      keyframes = list(self.gallery_keyframes)
      session_dir = self.review_state.session_dir
      steps = self.review_state.steps
      cache_dir = session_dir / "thumbnails" / f"gallery_{int(interval_ms)}ms"
      with self.gallery_cache_lock:
        self.gallery_cache_done = 0
        self.gallery_cache_total = len(keyframes)
        self.gallery_cache_building = bool(keyframes)
        self.gallery_cache_message = "正在构建画廊" if keyframes else ""
      if not keyframes:
        return

      def worker() -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for offset, step_index in enumerate(keyframes, start=1):
          if generation != self.gallery_cache_generation:
            return
          try:
            step = steps[step_index]
            source_path = session_dir / step["frame"]["path"]
            cache_path = cache_dir / f"frame_{int(step_index):06d}.png"
            if gallery_cache_is_stale(source_path, cache_path):
              image = self.Image.open(source_path).convert("RGB")
              image.thumbnail((220, 138), self.Image.Resampling.BILINEAR)
              image.save(cache_path, format="PNG", compress_level=1)
            with self.gallery_cache_lock:
              self.gallery_cache_paths[int(step_index)] = cache_path
              self.gallery_cache_done = offset
              self.gallery_cache_message = f"正在构建画廊 {offset} / {len(keyframes)}"
          except Exception as exc:
            with self.gallery_cache_lock:
              self.gallery_cache_done = offset
              self.gallery_cache_message = f"画廊缓存跳过帧 {step_index}: {exc}"
        if generation == self.gallery_cache_generation:
          with self.gallery_cache_lock:
            self.gallery_cache_building = False
            self.gallery_cache_done = len(keyframes)
            self.gallery_cache_message = f"画廊缓存完成 {len(keyframes)} / {len(keyframes)}"

      threading.Thread(target=worker, name="gallery-cache-builder", daemon=True).start()
      self.root.after(80, lambda token=generation: self._poll_gallery_cache_build(token))

    def _poll_gallery_cache_build(self, generation: int) -> None:
      if generation != self.gallery_cache_generation:
        return
      with self.gallery_cache_lock:
        building = self.gallery_cache_building
        message = self.gallery_cache_message
      if message:
        self.status.set(message)
      self.render_gallery()
      if building:
        self.root.after(160, lambda token=generation: self._poll_gallery_cache_build(token))

    def render_selected_step(self, *, redraw_gallery: bool = True) -> None:
      self.render_player()
      self.render_progress()
      self.render_inspector()
      if redraw_gallery:
        self.render_gallery()
      self.update_current_task_field()
      self.update_time_label()

    def render_player(self) -> None:
      canvas = self.player_canvas
      canvas.delete("all")
      self.player_image_bounds = None
      self.player_cursor_marker = None
      width = canvas.winfo_width()
      height = canvas.winfo_height()
      self._draw_player_background(canvas, width, height)
      if self.review_state is None or not self.review_state.steps:
        canvas.create_text(width // 2, height // 2, text="未载入录制", fill="#CBD5E1")
        return
      max_w = max(100, width - 30)
      max_h = max(100, height - 30)
      photo, image_size = self._player_photo_for_step(self.selected_step, max_w=max_w, max_h=max_h)
      self.player_photo = photo
      self.player_render_size = (max_w, max_h)
      cx = width // 2
      cy = height // 2
      canvas.create_image(cx, cy, image=self.player_photo)
      image_w, image_h = image_size
      image_bounds = (
        cx - image_w // 2,
        cy - image_h // 2,
        cx - image_w // 2 + image_w,
        cy - image_h // 2 + image_h,
      )
      self.player_image_bounds = image_bounds
      marker_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
      self.player_cursor_marker = self._draw_player_cursor_marker(canvas, marker_state, image_bounds)
      self._draw_speed_overlay(canvas, cx, cy)
      if not self.playing:
        self._draw_player_nav_controls(canvas, width, cy)
      self._schedule_player_preload()

    def _player_photo_for_step(self, step_index: int, *, max_w: int, max_h: int):
      if self.review_state is None or not self.review_state.steps:
        raise ValueError("recording session is not loaded")
      bounded_index = max(0, min(int(step_index), len(self.review_state.steps) - 1))
      step = self.review_state.steps[bounded_index]
      path = self.review_state.session_dir / step["frame"]["path"]
      key = (str(path), int(max_w), int(max_h))
      cached = self.player_photo_cache.get(key)
      if cached is not None:
        self.player_photo_cache.move_to_end(key)
        return cached
      image = self.Image.open(path).convert("RGB")
      image.thumbnail((max_w, max_h), self.Image.Resampling.BILINEAR)
      photo = self.ImageTk.PhotoImage(image)
      cached = (photo, tuple(image.size))
      self.player_photo_cache[key] = cached
      self.player_photo_cache.move_to_end(key)
      while len(self.player_photo_cache) > self.player_photo_cache_limit:
        self.player_photo_cache.popitem(last=False)
      return cached

    def _schedule_player_preload(self) -> None:
      if self.player_preload_after_id is not None:
        try:
          self.root.after_cancel(self.player_preload_after_id)
        except Exception:
          pass
      self.player_preload_after_id = self.root.after_idle(self._preload_neighbor_player_frames)

    def _preload_neighbor_player_frames(self) -> None:
      self.player_preload_after_id = None
      if self.review_state is None or not self.review_state.steps or self.player_render_size is None:
        return
      max_w, max_h = self.player_render_size
      step_count = len(self.review_state.steps)
      for offset in (1, -1, 2, -2):
        index = self.selected_step + offset
        if 0 <= index < step_count:
          try:
            self._player_photo_for_step(index, max_w=max_w, max_h=max_h)
          except Exception:
            continue

    def _draw_player_cursor_marker(
      self,
      canvas,
      state: Mapping[str, Any],
      image_bounds: tuple[int, int, int, int],
    ) -> tuple[float, float, int] | None:
      cursor = state.get("cursor", {})
      try:
        cursor_x = float(cursor.get("x", 0))
        cursor_y = float(cursor.get("y", 0))
        reference_width = float(cursor.get("reference_width", 1500))
        reference_height = float(cursor.get("reference_height", 1500))
      except (TypeError, ValueError):
        return None
      if reference_width <= 0 or reference_height <= 0:
        return None
      if cursor_x < 0 or cursor_y < 0 or cursor_x > reference_width or cursor_y > reference_height:
        return None

      left, top, right, bottom = image_bounds
      marker_x = left + (right - left) * cursor_x / reference_width
      marker_y = top + (bottom - top) * cursor_y / reference_height
      radius = max(7, min(14, int(min(right - left, bottom - top) * 0.018)))
      size = radius * 2 + 6
      dot = self.Image.new("RGBA", (size, size), (255, 255, 255, 0))
      draw = self.ImageDraw.Draw(dot) if hasattr(self, "ImageDraw") else None
      if draw is None:
        from PIL import ImageDraw

        self.ImageDraw = ImageDraw
        draw = self.ImageDraw.Draw(dot)
      inset = 3
      draw.ellipse(
        (inset, inset, size - inset - 1, size - inset - 1),
        fill=(100, 116, 139, 150),
        outline=(255, 255, 255, 170),
        width=max(1, radius // 4),
      )
      self.player_cursor_dot_photo = self.ImageTk.PhotoImage(dot)
      canvas.create_image(marker_x, marker_y, image=self.player_cursor_dot_photo, tags="cursor_marker")
      return marker_x, marker_y, radius

    def _draw_player_background(self, canvas, width: int, height: int) -> None:
      width = max(2, int(width))
      height = max(2, int(height))
      key = (width, height)
      cached = self.player_bg_photo_cache.get(key)
      if cached is not None:
        self.player_bg_photo_cache.move_to_end(key)
        self.player_bg_photo = cached
        canvas.create_image(0, 0, anchor=self.tk.NW, image=self.player_bg_photo, tags="player_bg")
        return
      scale = 4
      image = self.Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 0))
      draw = self.ImageDraw.Draw(image) if hasattr(self, "ImageDraw") else None
      if draw is None:
        from PIL import ImageDraw

        self.ImageDraw = ImageDraw
        draw = self.ImageDraw.Draw(image)
      draw.rounded_rectangle(
        (1 * scale, 1 * scale, (width - 1) * scale, (height - 1) * scale),
        radius=12 * scale,
        fill="#111827",
      )
      image = image.resize((width, height), self.Image.Resampling.LANCZOS)
      self.player_bg_photo = self.ImageTk.PhotoImage(image)
      self.player_bg_photo_cache[key] = self.player_bg_photo
      self.player_bg_photo_cache.move_to_end(key)
      while len(self.player_bg_photo_cache) > 8:
        self.player_bg_photo_cache.popitem(last=False)
      canvas.create_image(0, 0, anchor=self.tk.NW, image=self.player_bg_photo, tags="player_bg")

    def _draw_speed_overlay(self, canvas, cx: int, cy: int) -> None:
      if not self.speed_overlay_text:
        return
      if time.perf_counter() > self.speed_overlay_until:
        self.speed_overlay_text = ""
        return
      canvas.create_text(
        cx,
        cy,
        text=self.speed_overlay_text,
        fill="#94A3B8",
        font=("Microsoft YaHei UI", 20, "bold"),
      )

    def _show_speed_overlay(self) -> None:
      self.speed_overlay_text = self._format_speed_label(self._speed_factor())
      self.speed_overlay_until = time.perf_counter() + 0.75
      self.render_player()
      self.root.after(760, self.render_player)

    def _draw_player_nav_controls(self, canvas, width: int, cy: int) -> None:
      fill = "#A8B3C4"
      active_fill = "#D8E2EF"
      canvas.create_text(30, cy, text="<<", fill=fill, font=("Segoe UI", 17), tags="jump_prev_press")
      canvas.create_text(66, cy, text="<", fill=active_fill, font=("Segoe UI", 22), tags="prev_frame")
      canvas.create_text(width - 66, cy, text=">", fill=active_fill, font=("Segoe UI", 22), tags="next_frame")
      canvas.create_text(width - 30, cy, text=">>", fill=fill, font=("Segoe UI", 17), tags="jump_next_press")

    def on_player_mouse_down(self, event) -> None:
      self.cursor_dragging = False
      self.cursor_drag_moved = False
      self.cursor_drag_target_index = None
      if self._event_hits_cursor_marker(event):
        self.pause_playback()
        self.cursor_dragging = True
        self.cursor_drag_target_index = self._cursor_drag_target_index()
        self._update_cursor_drag_preview(event.x, event.y)
        return
      self._handle_player_nav_click(event.x)

    def on_player_mouse_drag(self, event) -> None:
      if not self.cursor_dragging:
        return
      self.cursor_drag_moved = True
      self._update_cursor_drag_preview(event.x, event.y)

    def on_player_mouse_up(self, event) -> None:
      if not self.cursor_dragging:
        return
      self._update_cursor_drag_preview(event.x, event.y)
      self._persist_cursor_drag()
      self.cursor_dragging = False
      self.cursor_drag_moved = False
      self.cursor_drag_target_index = None

    def _handle_player_nav_click(self, x: int) -> None:
      width = self.player_canvas.winfo_width()
      if x < 48:
        self.previous_input_down_frame()
      elif x < 90:
        self.previous_frame()
      elif x > width - 48:
        self.next_input_down_frame()
      elif x > width - 90:
        self.next_frame()

    def _event_hits_cursor_marker(self, event) -> bool:
      if self.review_state is None or not self.review_state.steps or self.player_cursor_marker is None:
        return False
      marker_x, marker_y, radius = self.player_cursor_marker
      hit_radius = max(radius + 10, 18)
      return (float(event.x) - marker_x) ** 2 + (float(event.y) - marker_y) ** 2 <= hit_radius**2

    def _cursor_drag_target_index(self) -> int | None:
      if self.review_state is None or not self.review_state.steps:
        return None
      return target_step_index_for_step(self.review_state.steps, self.selected_step)

    def _cursor_from_player_canvas_point(self, x: int, y: int) -> tuple[int, int] | None:
      if self.review_state is None or not self.review_state.steps or self.player_image_bounds is None:
        return None
      target_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
      cursor = target_state.get("cursor", {})
      try:
        reference_width = max(1, int(cursor.get("reference_width", 1500)))
        reference_height = max(1, int(cursor.get("reference_height", 1500)))
      except (TypeError, ValueError):
        reference_width = 1500
        reference_height = 1500
      left, top, right, bottom = self.player_image_bounds
      image_width = max(1, right - left)
      image_height = max(1, bottom - top)
      normalized_x = (float(x) - left) * reference_width / image_width
      normalized_y = (float(y) - top) * reference_height / image_height
      cursor_x = max(0, min(int(round(normalized_x)), reference_width))
      cursor_y = max(0, min(int(round(normalized_y)), reference_height))
      return cursor_x, cursor_y

    def _update_cursor_drag_preview(self, x: int, y: int) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      cursor = self._cursor_from_player_canvas_point(x, y)
      if cursor is None:
        return
      target_index = set_target_cursor_for_step(
        self.review_state.steps,
        self.selected_step,
        cursor_x=cursor[0],
        cursor_y=cursor[1],
      )
      self.cursor_drag_target_index = target_index
      self.render_player()
      self.render_inspector()

    def _persist_cursor_drag(self) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      target_index = self.cursor_drag_target_index
      self._write_recording_steps_async(
        status_message=(
        "Cursor target saved"
        if target_index is None
        else f"Cursor target saved: frame {self.selected_step} -> input_state {target_index}"
        )
      )

    def toggle_target_key_down(self, key: str) -> str:
      self._toggle_target_input_down(field="keys_down", value=key, label=key)
      return "break"

    def toggle_target_mouse_button_down(self, button: str) -> str:
      self._toggle_target_input_down(field="mouse_buttons_down", value=button, label=button)
      return "break"

    def _toggle_target_input_down(self, *, field: str, value: str, label: str) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      if not value:
        return
      if self.playing:
        self.pause_playback()
      target_index, enabled = toggle_target_input_down(
        self.review_state.steps,
        self.selected_step,
        field=field,
        value=value,
      )
      state_text = "down" if enabled else "up"
      self._write_recording_steps_async(
        status_message=f"Target input saved: frame {self.selected_step} -> input_state {target_index}, {label} {state_text}"
      )
      self.render_inspector()

    def _write_recording_steps_async(self, *, status_message: str) -> None:
      if self.review_state is None:
        return
      with self.steps_write_lock:
        self.steps_write_generation += 1
        self.steps_write_status = status_message
        if self.steps_write_running:
          self.status.set(f"{status_message} (saving)")
          return
        self.steps_write_running = True
        session_dir = self.review_state.session_dir
      self.status.set(f"{status_message} (saving)")
      threading.Thread(
        target=self._recording_steps_write_worker,
        args=(session_dir,),
        name="recording-steps-writer",
        daemon=True,
      ).start()

    def _recording_steps_write_worker(self, session_dir: Path) -> None:
      while True:
        with self.steps_write_lock:
          generation = self.steps_write_generation
          status_message = self.steps_write_status
        try:
          state = self.review_state
          if state is None or state.session_dir != session_dir:
            with self.steps_write_lock:
              self.steps_write_running = False
            return
          steps_snapshot = copy.deepcopy(state.steps)
          write_recording_steps(session_dir, steps_snapshot)
        except Exception as exc:
          def fail(message=str(exc)) -> None:
            self.status.set(f"Save steps failed: {message}")

          self.root.after(0, fail)
          with self.steps_write_lock:
            self.steps_write_running = False
          return
        with self.steps_write_lock:
          if generation != self.steps_write_generation:
            continue
          self.steps_write_running = False

        def done(message=status_message) -> None:
          self.status.set(message)

        self.root.after(0, done)
        return

    def render_progress(self) -> None:
      canvas = self.progress_canvas
      canvas.delete("all")
      self.progress_boundary_hitboxes = []
      width = canvas.winfo_width()
      if width <= 1:
        return
      left = 10
      right = max(left + 1, width - 10)
      y = 14
      self._draw_task_progress_track(canvas, left, right, y, draw_boundaries=True)
      if self.review_state is None or not self.review_state.steps:
        return
      count = len(self.review_state.steps)
      handle_x = left + int((right - left) * self.selected_step / max(1, count - 1))
      self._draw_progress_handle(canvas, handle_x, y, "progress_handle_photo")

    def on_progress_click(self, event) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      for x1, y1, x2, y2, step_index in self.progress_boundary_hitboxes:
        if x1 <= event.x <= x2 and y1 <= event.y <= y2:
          self.pause_playback()
          self.select_step(step_index, redraw_gallery=False, clear_gallery_selection=True, sync_gallery_view=True)
          self.status.set(f"Task boundary selected at frame {step_index}")
          return
      width = max(1, self.progress_canvas.winfo_width())
      count = len(self.review_state.steps)
      left = 10
      right = max(left + 1, width - 10)
      x = max(left, min(event.x, right))
      self.select_step(
        int(round((x - left) * (count - 1) / (right - left))),
        redraw_gallery=False,
        clear_gallery_selection=True,
        sync_gallery_view=True,
      )

    def _render_gallery_without_cache_legacy(self) -> None:
      sync_to_selected = False
      canvas = self.gallery_canvas
      canvas.delete("all")
      self.gallery_photos = []
      width = max(1, canvas.winfo_width())
      canvas.create_text(14, 10, anchor=self.tk.NW, text="关键帧画廊：拖动 / 多选设置意图", fill="#0F172A", font=("Microsoft YaHei UI", 10))
      track_y = 42
      if self.review_state is None or not self.gallery_keyframes:
        viewport_left = int(canvas.canvasx(0))
        track_left = viewport_left + 14
        track_right = max(track_left + 1, viewport_left + width - 14)
        self._draw_task_progress_track(canvas, track_left, track_right, track_y)
        canvas.configure(scrollregion=(0, 0, 0, 0))
        self.gallery_scroll_first = 0.0
        self.gallery_scroll_last = 1.0
        return
      x = 10
      y = 60
      item_w = 118
      item_h = 74
      count = len(self.review_state.steps)
      content_width = max(width, 20 + len(self.gallery_keyframes) * (item_w + 12))
      canvas.configure(scrollregion=(0, 0, content_width, 152))
      if sync_to_selected:
        self._sync_gallery_view_to_selected_step()
      viewport_left = int(canvas.canvasx(0))
      track_left = viewport_left + 14
      track_right = max(track_left + 1, viewport_left + width - 14)
      self._draw_task_progress_track(canvas, track_left, track_right, track_y)
      if count > 1:
        handle_x = track_left + int((track_right - track_left) * self.selected_step / (count - 1))
        self._draw_progress_handle(canvas, handle_x, track_y, "gallery_handle_photo")
      for index, step_index in enumerate(self.gallery_keyframes):
        step = self.review_state.steps[step_index]
        task = self._task_for_step(step_index)
        color = task.get("color") or "#CBD5E1"
        card_fill = softened_hex_color(str(color), 0.82)
        selected_outline = "#2176D2"
        selected = index in self.gallery_selection
        self._draw_round_rect(
          canvas,
          x - 4,
          y - 4,
          x + item_w,
          y + item_h,
          9,
          fill=card_fill,
          outline=selected_outline if selected else card_fill,
          tags=f"gallery_{index}",
        )
        if selected:
          self._draw_round_rect(canvas, x - 1, y - 1, x + item_w - 3, y + item_h - 3, 8, fill=card_fill, outline=selected_outline, tags=f"gallery_{index}")
        try:
          image = self.Image.open(self.review_state.session_dir / step["frame"]["path"]).convert("RGB")
          image.thumbnail((item_w - 20, item_h - 12), self.Image.Resampling.BILINEAR)
          photo = self.ImageTk.PhotoImage(image)
          self.gallery_photos.append(photo)
          canvas.create_image(x + item_w // 2 - 2, y + item_h // 2, image=photo, tags=(f"gallery_{index}",))
        except Exception:
          self._draw_round_rect(canvas, x + 18, y + 16, x + item_w - 22, y + item_h - 16, 4, fill=softened_hex_color(str(color), 0.55), outline="", tags=f"gallery_{index}")
        ts = int(step["timestamp_ms"])
        canvas.create_text(x + 4, y + item_h + 14, anchor=self.tk.W, text=f"{format_ms(ts)}", fill="#334155", font=("Microsoft YaHei UI", 8), tags=(f"gallery_{index}",))
        x += item_w + 12
      canvas.configure(scrollregion=(0, 0, x + 10, 152))

    def render_gallery(self) -> None:
      sync_to_selected = False
      if self.gallery_render_after_id is not None:
        sync_to_selected = self.gallery_render_sync_to_selected
        self.gallery_render_sync_to_selected = False
        try:
          self.root.after_cancel(self.gallery_render_after_id)
        except Exception:
          pass
        self.gallery_render_after_id = None
      canvas = self.gallery_canvas
      canvas.delete("all")
      self.gallery_photos = []
      width = max(1, canvas.winfo_width())
      canvas.create_text(14, 10, anchor=self.tk.NW, text="关键帧画廊：拖动 / 多选设置意图", fill="#0F172A", font=("Microsoft YaHei UI", 10))
      track_y = 42
      if self.review_state is None or not self.gallery_keyframes:
        viewport_left = int(canvas.canvasx(0))
        track_left = viewport_left + 14
        track_right = max(track_left + 1, viewport_left + width - 14)
        self._draw_task_progress_track(canvas, track_left, track_right, track_y)
        canvas.configure(scrollregion=(0, 0, 0, 0))
        self.gallery_scroll_first = 0.0
        self.gallery_scroll_last = 1.0
        return
      with self.gallery_cache_lock:
        cache_paths = dict(self.gallery_cache_paths)
        cache_done = int(self.gallery_cache_done)
        cache_total = int(self.gallery_cache_total)
        cache_building = bool(self.gallery_cache_building)
        cache_message = str(self.gallery_cache_message)
      x = 10
      y = 60
      item_w = 118
      item_h = 74
      count = len(self.review_state.steps)
      content_width = max(width, 20 + len(self.gallery_keyframes) * (item_w + 12))
      canvas.configure(scrollregion=(0, 0, content_width, 152))
      if sync_to_selected:
        self._sync_gallery_view_to_selected_step()
      viewport_left = int(canvas.canvasx(0))
      track_left = viewport_left + 14
      track_right = max(track_left + 1, viewport_left + width - 14)
      self._draw_task_progress_track(canvas, track_left, track_right, track_y)
      if count > 1:
        handle_x = track_left + int((track_right - track_left) * self.selected_step / (count - 1))
        self._draw_progress_handle(canvas, handle_x, track_y, "gallery_handle_photo")
      if cache_total:
        progress_x = track_left + int((track_right - track_left) * min(cache_done, cache_total) / max(1, cache_total))
        canvas.create_line(track_left, track_y + 12, track_right, track_y + 12, fill="#E2E8F0", width=3, capstyle=self.tk.ROUND)
        canvas.create_line(track_left, track_y + 12, progress_x, track_y + 12, fill="#27AE60", width=3, capstyle=self.tk.ROUND)
        if cache_building or cache_done < cache_total:
          canvas.create_text(
            track_right,
            10,
            anchor=self.tk.NE,
            text=cache_message or f"正在构建画廊 {cache_done} / {cache_total}",
            fill="#64748B",
            font=("Microsoft YaHei UI", 9),
          )
      for index, step_index in enumerate(self.gallery_keyframes):
        step = self.review_state.steps[step_index]
        task = self._task_for_step(step_index)
        color = task.get("color") or "#CBD5E1"
        card_fill = softened_hex_color(str(color), 0.82)
        selected = index in self.gallery_selection
        selected_outline = "#2176D2"
        self._draw_round_rect(
          canvas,
          x - 4,
          y - 4,
          x + item_w,
          y + item_h,
          9,
          fill=card_fill,
          outline=selected_outline if selected else card_fill,
          tags=f"gallery_{index}",
        )
        if selected:
          self._draw_round_rect(canvas, x - 1, y - 1, x + item_w - 3, y + item_h - 3, 8, fill=card_fill, outline=selected_outline, tags=f"gallery_{index}")
        photo = self._gallery_photo_for_step(step_index, item_w=item_w, item_h=item_h, cache_paths=cache_paths)
        if photo is None:
          self._draw_round_rect(canvas, x + 18, y + 16, x + item_w - 22, y + item_h - 16, 4, fill=softened_hex_color(str(color), 0.55), outline="", tags=f"gallery_{index}")
        else:
          self.gallery_photos.append(photo)
          canvas.create_image(x + item_w // 2 - 2, y + item_h // 2, image=photo, tags=(f"gallery_{index}",))
        if resolved_training_validity(self.review_state.session, step_index)["exclude_from_loss"]:
          self._draw_training_exclusion_card_overlay(canvas, x - 4, y - 4, x + item_w, y + item_h, tags=f"gallery_{index}")
          if selected:
            self._draw_round_rect(canvas, x - 1, y - 1, x + item_w - 3, y + item_h - 3, 8, fill="", outline=selected_outline, tags=f"gallery_{index}")
        ts = int(step["timestamp_ms"])
        canvas.create_text(x + 4, y + item_h + 14, anchor=self.tk.W, text=f"{format_ms(ts)}", fill="#334155", font=("Microsoft YaHei UI", 8), tags=(f"gallery_{index}",))
        x += item_w + 12
      canvas.configure(scrollregion=(0, 0, max(content_width, x + 10), 152))

    def _draw_training_exclusion_card_overlay(self, canvas, x1: int, y1: int, x2: int, y2: int, *, tags: str) -> None:
      self._draw_round_rect(canvas, x1, y1, x2, y2, 8, fill="#D8DEE8", outline="#D8DEE8", tags=tags)
      step = 9
      diag = 12
      sx = x1 - diag
      while sx <= x2:
        ax = max(x1, sx)
        bx = min(x2, sx + diag)
        if bx > ax:
          canvas.create_line(ax, y2, bx, y1, fill="#111827", width=1, tags=tags)
        sx += step

    def _gallery_photo_for_step(self, step_index: int, *, item_w: int, item_h: int, cache_paths: Mapping[int, Path]):
      key = (int(step_index), int(item_w), int(item_h))
      cached = self.gallery_photo_cache.get(key)
      if cached is not None:
        return cached
      path = cache_paths.get(int(step_index))
      if path is None or not path.exists():
        return None
      try:
        image = self.Image.open(path).convert("RGB")
        image.thumbnail((item_w - 20, item_h - 12), self.Image.Resampling.BILINEAR)
        photo = self.ImageTk.PhotoImage(image)
      except Exception:
        return None
      self.gallery_photo_cache[key] = photo
      return photo

    def on_gallery_xscroll(self, first: str, last: str) -> None:
      self.gallery_scroll_first = float(first)
      self.gallery_scroll_last = float(last)

    def on_gallery_press(self, event) -> None:
      if self._gallery_progress_hit(event.x, event.y):
        self.gallery_drag_mode = "progress"
        self.gallery_drag_start = None
        self._seek_gallery_progress(event.x)
        return
      index = self._gallery_index_at(event.x, event.y)
      if index is None:
        if self._gallery_clear_selection_hit(event.y):
          self.gallery_selection.clear()
          self.render_gallery()
        return
      self.gallery_drag_mode = "selection"
      self.gallery_drag_start = index
      self._toggle_gallery_selection(index)
      self.select_step(self.gallery_keyframes[index], redraw_gallery=False)
      self.render_gallery()

    def on_gallery_drag(self, event) -> None:
      if self.gallery_drag_mode == "progress":
        self._seek_gallery_progress(event.x)
        return
      if self.gallery_drag_start is None:
        return
      index = self._gallery_index_at(event.x, event.y)
      if index is None:
        return
      self.gallery_selection = set(range(min(self.gallery_drag_start, index), max(self.gallery_drag_start, index) + 1))
      self.render_gallery()

    def on_gallery_release(self, _event) -> None:
      self.gallery_drag_start = None
      self.gallery_drag_mode = None

    def _toggle_gallery_selection(self, index: int) -> None:
      if index in self.gallery_selection:
        self.gallery_selection.remove(index)
      else:
        self.gallery_selection.add(index)

    def _gallery_clear_selection_hit(self, y: int) -> bool:
      return int(y) >= 136

    def _gallery_progress_hit(self, _x: int, y: int) -> bool:
      if self.review_state is None or not self.review_state.steps:
        return False
      return 28 <= int(y) <= 56

    def _seek_gallery_progress(self, x: int) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      width = max(1, self.gallery_canvas.winfo_width())
      left = 14
      right = max(left + 1, width - 14)
      bounded_x = max(left, min(int(x), right))
      count = len(self.review_state.steps)
      step_index = int(round((bounded_x - left) * (count - 1) / (right - left)))
      self.select_step(step_index, redraw_gallery=True, clear_gallery_selection=True, sync_gallery_view=True)

    def _gallery_index_at(self, x: int, y: int) -> int | None:
      canvas_x = int(self.gallery_canvas.canvasx(x))
      item_w = 118
      gap = 12
      start = 6
      if y < 56 or y > 136 or canvas_x < start:
        return None
      index = (canvas_x - start) // (item_w + gap)
      local = (canvas_x - start) % (item_w + gap)
      if 0 <= index < len(self.gallery_keyframes) and local <= item_w + 4:
        return int(index)
      return None

    def render_inspector(self) -> None:
      if self.review_state is None or not self.review_state.steps:
        self.keyboard_canvas.delete("all")
        if hasattr(self, "mouse_canvas"):
          self.mouse_canvas.delete("all")
        self.action_text.delete("1.0", self.tk.END)
        return
      step = self.review_state.steps[self.selected_step]
      state = step["input_state"]
      visual_state = target_input_state_for_step(self.review_state.steps, self.selected_step)
      keys_down = set(visual_state.get("keys_down", ()))
      self.render_keyboard(keys_down)
      mouse_buttons_down = set(visual_state.get("mouse_buttons_down", ()))
      self.render_mouse(mouse_buttons_down)
      cursor = visual_state["cursor"]
      cursor_x = int(cursor["x"])
      cursor_y = int(cursor["y"])
      reference_width = int(cursor.get("reference_width", 1500))
      reference_height = int(cursor.get("reference_height", 1500))
      outside = cursor_x < 0 or cursor_y < 0 or cursor_x > reference_width or cursor_y > reference_height
      self.mouse_warning_text = (
        f"鼠标在录制窗口外：当前为 {cursor_x},{cursor_y} / {reference_width}x{reference_height}。"
        "原始数据会保留 signed 坐标；训练绝对坐标目标会 clamp 到合法范围。"
        if outside
        else ""
      )
      if not outside:
        self.hide_mouse_warning_tooltip()
      self.mouse_label.configure(
        text=f"鼠标位置: {cursor_x},{cursor_y} / {reference_width} * {reference_height}",
        foreground="#DC2626" if outside else "#64748B",
      )
      events = action_preview_for_step(
        self.review_state.steps,
        self.selected_step,
        action_space=self.training_action_space.get(),
      )
      self.action_text.delete("1.0", self.tk.END)
      self.action_text.insert("1.0", "\n".join(events) if events else "最后一帧无后续操作")
      training = resolved_training_validity(self.review_state.session, self.selected_step)
      training_status = "废弃训练" if training["mode"] == TRAINING_MODE_EXCLUDE else "参与训练"
      self.effective_training_label.configure(text=f"{training['label']}：{training_status}")
      text, source = self.effective_intent_for_step(self.selected_step)
      self.effective_intent_label.configure(text=f"{source}: {text or '-'}")

    def render_mouse(self, buttons_down: set[str]) -> None:
      canvas = self.mouse_canvas
      canvas.delete("all")
      width = max(1, canvas.winfo_width())
      x = max(6, width // 2 - 58)
      y = 6
      body_w = 116
      body_h = 48

      def active(button: str) -> bool:
        return button in buttons_down

      def part(coords, button: str, label: str, radius: int = 7) -> None:
        is_active = active(button)
        fill = "#EF4B5A" if is_active else "#F8FAFC"
        outline = "#EF4B5A" if is_active else "#C8D2E2"
        text_fill = "#FFFFFF" if is_active else "#334155"
        self._draw_round_rect(canvas, *coords, radius, fill=fill, outline=outline, tags="mouse")
        x1, y1, x2, y2 = coords
        canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2, text=label, fill=text_fill, font=("Segoe UI", 7))

      part((x, y, x + 44, y + 24), "MOUSE_LEFT", "L")
      part((x + 72, y, x + body_w, y + 24), "MOUSE_RIGHT", "R")
      part((x + 47, y, x + 69, y + 24), "MOUSE_MIDDLE", "滚", radius=6)
      part((x, y + 28, x + 54, y + body_h), "MOUSE_X1", "侧1")
      part((x + 62, y + 28, x + body_w, y + body_h), "MOUSE_X2", "侧2")

    def _inspector_visual_scale(self, width: int) -> float:
      return max(1.0, min(2.75, width / 480.0))

    def render_mouse(self, buttons_down: set[str]) -> None:
      canvas = self.mouse_canvas
      canvas.delete("all")
      width = max(1, canvas.winfo_width())
      scale = self._inspector_visual_scale(width)
      target_height = int(68 * scale)
      if int(canvas.cget("height")) != target_height:
        canvas.configure(height=target_height)

      body_w = int(116 * scale)
      body_h = int(48 * scale)
      x = max(int(6 * scale), width // 2 - body_w // 2)
      y = int(6 * scale)
      gap = max(2, int(4 * scale))
      radius = max(6, int(7 * scale))
      font_size = max(7, int(7 * scale))
      top_h = int(24 * scale)
      lower_y = y + top_h + gap

      def active(button: str) -> bool:
        return button in buttons_down

      def part(coords, button: str, label: str, part_radius: int | None = None) -> None:
        is_active = active(button)
        fill = "#EF4B5A" if is_active else "#F8FAFC"
        outline = "#EF4B5A" if is_active else "#C8D2E2"
        text_fill = "#FFFFFF" if is_active else "#334155"
        x1, y1, x2, y2 = coords
        tag = f"target_mouse_{button}"
        self._draw_round_rect(
          canvas,
          x1,
          y1,
          x2,
          y2,
          part_radius or radius,
          fill=fill,
          outline=outline,
          tags=("mouse", tag),
        )
        canvas.create_text(
          (x1 + x2) // 2,
          (y1 + y2) // 2,
          text=label,
          fill=text_fill,
          font=("Segoe UI", font_size),
          tags=("mouse", tag),
        )
        canvas.tag_bind(tag, "<Button-1>", lambda _event, name=button: self.toggle_target_mouse_button_down(name))

      part((x, y, x + int(44 * scale), y + top_h), "MOUSE_LEFT", "L")
      part((x + int(72 * scale), y, x + body_w, y + top_h), "MOUSE_RIGHT", "R")
      part((x + int(47 * scale), y, x + int(69 * scale), y + top_h), "MOUSE_MIDDLE", "滚轮", max(5, int(6 * scale)))
      part((x, lower_y, x + int(54 * scale), y + body_h), "MOUSE_X1", "侧1")
      part((x + int(62 * scale), lower_y, x + body_w, y + body_h), "MOUSE_X2", "侧2")

    def show_mouse_warning_tooltip(self, _event) -> None:
      if not self.mouse_warning_text or self.mouse_tooltip is not None:
        return
      tooltip = self.tk.Toplevel(self.root)
      tooltip.wm_overrideredirect(True)
      tooltip.configure(background="#991B1B")
      x = self.mouse_label.winfo_rootx()
      y = self.mouse_label.winfo_rooty() + self.mouse_label.winfo_height() + 6
      tooltip.geometry(f"+{x}+{y}")
      self.tk.Label(
        tooltip,
        text=self.mouse_warning_text,
        background="#991B1B",
        foreground="#FFFFFF",
        justify=self.tk.LEFT,
        wraplength=360,
        padx=10,
        pady=7,
        font=("Microsoft YaHei UI", 9),
      ).pack()
      self.mouse_tooltip = tooltip

    def hide_mouse_warning_tooltip(self, _event=None) -> None:
      if self.mouse_tooltip is None:
        return
      try:
        self.mouse_tooltip.destroy()
      except Exception:
        pass
      self.mouse_tooltip = None

    def render_keyboard(self, keys_down: set[str]) -> None:
      canvas = self.keyboard_canvas
      canvas.delete("all")
      canvas_width = max(280, canvas.winfo_width())
      key_w = max(13, min(16, int((canvas_width - 18) / 19)))
      key_h = max(12, int(key_w * 0.84))
      gap = max(2, int(key_w * 0.15))
      x0 = 4
      y = 4

      def key_width(width_units: float) -> int:
        return int(key_w * width_units + gap * max(0, width_units - 1))

      def draw_key_px(label: str, key: str, x: int, y_pos: int, width: int) -> None:
        active = key in keys_down
        fill = "#EF4B5A" if active else "#F8FAFC"
        outline = "#EF4B5A" if active else "#C8D2E2"
        text_fill = "#FFFFFF" if active else "#1F2937"
        self._draw_round_rect(canvas, x, y_pos, x + width, y_pos + key_h, 4, fill=fill, outline=outline, tags="key")
        canvas.create_text(x + width // 2, y_pos + key_h // 2, text=label, fill=text_fill, font=("Segoe UI", 6))

      def draw_key(label: str, key: str, x: int, y_pos: int, width_units: float = 1.0) -> int:
        width = key_width(width_units)
        draw_key_px(label, key, x, y_pos, width)
        return x + width + gap

      x = x0
      x = draw_key("Esc", "KEY_ESC", x, y, 1.25) + gap
      for i in range(1, 13):
        x = draw_key(f"F{i}", f"KEY_F{i}", x, y)
      y += key_h + gap + 2

      x = x0
      for label, key in [("`", ""), *[(str(i), f"KEY_{i}") for i in range(1, 10)], ("0", "KEY_0"), ("-", ""), ("=", ""), ("Backspace", "KEY_BACKSPACE")]:
        units = 2.45 if label == "Backspace" else 1.0
        x = draw_key(label, key, x, y, units)
      y += key_h + gap

      x = x0
      x = draw_key("Tab", "KEY_TAB", x, y, 1.5)
      for letter in "QWERTYUIOP":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key("[", "", x, y)
      x = draw_key("]", "", x, y)
      draw_key("\\", "", x, y, 1.35)
      y += key_h + gap

      x = x0
      x = draw_key("Caps", "KEY_CAPSLOCK", x, y, 1.75)
      for letter in "ASDFGHJKL":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key(";", "", x, y)
      x = draw_key("'", "", x, y)
      draw_key("Enter", "KEY_ENTER", x, y, 1.9)
      y += key_h + gap

      x = x0
      x = draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
      for letter in "ZXCVBNM":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key(",", "", x, y)
      x = draw_key(".", "", x, y)
      x = draw_key("/", "", x, y)
      draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
      y += key_h + gap

      x = x0
      x = draw_key("Ctrl", "KEY_CTRL", x, y, 1.35)
      x = draw_key("Alt", "KEY_ALT", x, y, 1.35)
      arrow_block_w = key_w * 3 + gap * 2
      arrow_x = max(x + key_width(3.0) + gap, canvas_width - arrow_block_w - 5)
      space_width = max(key_width(3.8), arrow_x - x - gap)
      draw_key_px("Space", "KEY_SPACE", x, y, space_width)
      draw_key("↑", "KEY_UP", arrow_x + key_w + gap, y - key_h - gap)
      draw_key("←", "KEY_LEFT", arrow_x, y)
      draw_key("↓", "KEY_DOWN", arrow_x + key_w + gap, y)
      draw_key("→", "KEY_RIGHT", arrow_x + (key_w + gap) * 2, y)

    def render_keyboard(self, keys_down: set[str]) -> None:
      canvas = self.keyboard_canvas
      canvas.delete("all")
      canvas_width = max(280, canvas.winfo_width())
      scale = self._inspector_visual_scale(canvas_width)
      key_w = max(13, int(16 * scale))
      key_h = max(12, int(13 * scale))
      gap = max(2, int(3 * scale))
      radius = max(4, int(4 * scale))
      font_size = max(6, int(6 * scale))
      x0 = max(4, int(4 * scale))
      y = max(4, int(4 * scale))
      target_height = int(116 * scale)
      if int(canvas.cget("height")) != target_height:
        canvas.configure(height=target_height)

      def key_width(width_units: float) -> int:
        return int(key_w * width_units + gap * max(0, width_units - 1))

      def draw_key_px(label: str, key: str, x: int, y_pos: int, width: int) -> None:
        active = key in keys_down
        fill = "#EF4B5A" if active else "#F8FAFC"
        outline = "#EF4B5A" if active else "#C8D2E2"
        text_fill = "#FFFFFF" if active else "#1F2937"
        tags = ("key", f"target_key_{key}") if key else ("key",)
        self._draw_round_rect(canvas, x, y_pos, x + width, y_pos + key_h, radius, fill=fill, outline=outline, tags=tags)
        canvas.create_text(x + width // 2, y_pos + key_h // 2, text=label, fill=text_fill, font=("Segoe UI", font_size), tags=tags)
        if key:
          canvas.tag_bind(f"target_key_{key}", "<Button-1>", lambda _event, name=key: self.toggle_target_key_down(name))

      def draw_key(label: str, key: str, x: int, y_pos: int, width_units: float = 1.0) -> int:
        width = key_width(width_units)
        draw_key_px(label, key, x, y_pos, width)
        return x + width + gap

      x = x0
      x = draw_key("Esc", "KEY_ESC", x, y, 1.25) + gap
      for i in range(1, 13):
        x = draw_key(f"F{i}", f"KEY_F{i}", x, y)
      y += key_h + gap + int(2 * scale)

      x = x0
      for label, key in [("`", ""), *[(str(i), f"KEY_{i}") for i in range(1, 10)], ("0", "KEY_0"), ("-", ""), ("=", ""), ("Backspace", "KEY_BACKSPACE")]:
        x = draw_key(label, key, x, y, 2.45 if label == "Backspace" else 1.0)
      y += key_h + gap

      x = x0
      x = draw_key("Tab", "KEY_TAB", x, y, 1.5)
      for letter in "QWERTYUIOP":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key("[", "", x, y)
      x = draw_key("]", "", x, y)
      draw_key("\\", "", x, y, 1.35)
      y += key_h + gap

      x = x0
      x = draw_key("Caps", "KEY_CAPSLOCK", x, y, 1.75)
      for letter in "ASDFGHJKL":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key(";", "", x, y)
      x = draw_key("'", "", x, y)
      draw_key("Enter", "KEY_ENTER", x, y, 1.9)
      y += key_h + gap

      x = x0
      x = draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
      for letter in "ZXCVBNM":
        x = draw_key(letter, f"KEY_{letter}", x, y)
      x = draw_key(",", "", x, y)
      x = draw_key(".", "", x, y)
      x = draw_key("/", "", x, y)
      draw_key("Shift", "KEY_SHIFT", x, y, 2.15)
      y += key_h + gap

      x = x0
      x = draw_key("Ctrl", "KEY_CTRL", x, y, 1.35)
      x = draw_key("Alt", "KEY_ALT", x, y, 1.35)
      arrow_block_w = key_w * 3 + gap * 2
      arrow_x = max(x + key_width(3.0) + gap, canvas_width - arrow_block_w - int(5 * scale))
      space_width = max(key_width(3.8), arrow_x - x - gap)
      draw_key_px("Space", "KEY_SPACE", x, y, space_width)
      draw_key("↑", "KEY_UP", arrow_x + key_w + gap, y - key_h - gap)
      draw_key("←", "KEY_LEFT", arrow_x, y)
      draw_key("↓", "KEY_DOWN", arrow_x + key_w + gap, y)
      draw_key("→", "KEY_RIGHT", arrow_x + (key_w + gap) * 2, y)

    def update_time_label(self) -> None:
      if self.review_state is None or not self.review_state.steps:
        self.time_label.configure(text="00:00 / 00:00")
        return
      current = int(self.review_state.steps[self.selected_step]["timestamp_ms"])
      total = int(self.review_state.steps[-1]["timestamp_ms"])
      self.time_label.configure(text=f"{format_ms(current)} / {format_ms(total)}")

    def select_step(
      self,
      index: int,
      *,
      redraw_gallery: bool = True,
      clear_gallery_selection: bool | None = None,
      sync_gallery_view: bool = False,
    ) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      if clear_gallery_selection is None:
        clear_gallery_selection = redraw_gallery
      previous_step = self.selected_step
      self.selected_step = max(0, min(int(index), len(self.review_state.steps) - 1))
      if clear_gallery_selection:
        self.gallery_selection.clear()
      if redraw_gallery and sync_gallery_view:
        self._sync_gallery_view_to_selected_step()
      self.render_selected_step(redraw_gallery=redraw_gallery)
      if not redraw_gallery and (previous_step != self.selected_step or sync_gallery_view):
        self._schedule_gallery_render(sync_to_selected=sync_gallery_view)

    def _schedule_gallery_render(self, delay_ms: int = 140, *, sync_to_selected: bool = False) -> None:
      if sync_to_selected:
        self.gallery_render_sync_to_selected = True
      if self.gallery_render_after_id is not None:
        try:
          self.root.after_cancel(self.gallery_render_after_id)
        except Exception:
          pass
      self.gallery_render_after_id = self.root.after(delay_ms, self._run_scheduled_gallery_render)

    def _run_scheduled_gallery_render(self) -> None:
      self.gallery_render_after_id = None
      sync_to_selected = self.gallery_render_sync_to_selected
      self.gallery_render_sync_to_selected = False
      self.render_gallery()
      if sync_to_selected:
        self._sync_gallery_view_to_selected_step()

    def _sync_gallery_view_to_selected_step(self) -> None:
      if self.review_state is None or not self.gallery_keyframes:
        return
      keyframe_index = gallery_keyframe_index_for_step(self.gallery_keyframes, self.selected_step)
      if keyframe_index is None:
        return
      canvas = self.gallery_canvas
      viewport_width = max(1, int(canvas.winfo_width()))
      item_w = 118
      gap = 12
      item_x = 10 + keyframe_index * (item_w + gap)
      item_center = item_x + item_w // 2
      content_width = max(viewport_width, 20 + len(self.gallery_keyframes) * (item_w + gap))
      max_left = max(1, content_width - viewport_width)
      target_left = max(0, min(item_center - viewport_width // 2, max_left))
      canvas.xview_moveto(target_left / max_left)

    def previous_frame(self) -> None:
      self.select_step(self.selected_step - 1, redraw_gallery=False, clear_gallery_selection=True)

    def next_frame(self) -> None:
      self.select_step(self.selected_step + 1, redraw_gallery=False, clear_gallery_selection=True)

    def previous_input_down_frame(self) -> None:
      target = self._find_input_down_frame(direction=-1)
      if target is None:
        self.status.set("No previous initial key/mouse down frame")
        return
      self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def next_input_down_frame(self) -> None:
      target = self._find_input_down_frame(direction=1)
      if target is None:
        self.status.set("No next initial key/mouse down frame")
        return
      self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def _find_input_down_frame(self, *, direction: int) -> int | None:
      if self.review_state is None or not self.review_state.steps:
        return None
      step_count = len(self.review_state.steps)
      index = self.selected_step + (1 if direction > 0 else -1)
      while 0 <= index < step_count:
        if self._step_has_initial_input_down(index):
          return index
        index += 1 if direction > 0 else -1
      return None

    def _step_has_initial_input_down(self, index: int) -> bool:
      if self.review_state is None:
        return False
      return step_has_press_edge_target(self.review_state.steps, index)

    def start_playback(self) -> None:
      if self.playing:
        return
      self.playing = True
      self._render_playback_controls()
      self.render_player()
      self._play_tick()

    def pause_playback(self) -> None:
      self.playing = False
      self._render_playback_controls()
      self.render_player()

    def fast_forward_playback(self) -> None:
      self.fast_forward_active = not self.fast_forward_active
      self._render_playback_controls()
      if self.fast_forward_active:
        self._show_speed_overlay()
      else:
        self.speed_overlay_text = ""
        self.render_player()

    def on_speed_selected(self) -> None:
      self.fast_forward_active = False
      self._render_playback_controls()

    def toggle_play(self) -> None:
      self.playing = not self.playing
      self._render_playback_controls()
      self.render_player()
      if self.playing:
        self._play_tick()

    def _play_tick(self) -> None:
      if not self.playing or self.review_state is None:
        return
      if self.selected_step >= len(self.review_state.steps) - 1:
        self.playing = False
        self._render_playback_controls()
        self.render_player()
        return
      current = self.review_state.steps[self.selected_step]
      delay = max(20, int(int(current.get("dt_ms", 130)) / self._speed_factor()))
      self.select_step(self.selected_step + 1, redraw_gallery=False, clear_gallery_selection=True)
      self.root.after(delay, self._play_tick)

    def _speed_factor(self) -> float:
      value = self.speed.get().removesuffix("x")
      try:
        base = max(0.1, float(value))
      except ValueError:
        base = 1.0
      return base * (2.0 if self.fast_forward_active else 1.0)

    def _format_speed_label(self, value: float) -> str:
      if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}x"
      return f"{value:.1f}x"

    def _draw_task_progress_track(
      self,
      canvas,
      left: int,
      right: int,
      y: int,
      *,
      width: int = 8,
      draw_boundaries: bool = False,
    ) -> None:
      canvas.create_line(left, y, right, y, fill="#D5DCE8", width=width, capstyle=self.tk.ROUND)
      if self.review_state is None or not self.review_state.steps:
        return
      step_count = len(self.review_state.steps)
      if step_count <= 0:
        return
      track_width = max(1, right - left)
      task_ranges = self._task_ranges()
      for task in task_ranges:
        start = max(0, min(step_count, int(task["start_step"])))
        end = max(start, min(step_count, int(task["end_step"])))
        if end <= start:
          continue
        x1 = left + int(round(track_width * start / step_count))
        x2 = left + int(round(track_width * end / step_count))
        if end == step_count:
          x2 = right
        if x2 <= x1:
          x2 = min(right, x1 + 1)
        color = str(task.get("color") or "#CBD5E1")
        canvas.create_line(x1, y, x2, y, fill=color, width=width, capstyle=self.tk.ROUND)
      self._draw_training_exclusion_progress_overlay(canvas, left, right, y, width=width + 2)
      if draw_boundaries:
        self._draw_task_boundary_controls(canvas, task_ranges, left, right, y, step_count=step_count)

    def _draw_training_exclusion_progress_overlay(self, canvas, left: int, right: int, y: int, *, width: int) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      step_count = len(self.review_state.steps)
      track_width = max(1, right - left)
      half = max(4, width // 2)
      for start, end in training_exclusion_ranges(self.review_state.session, step_count):
        x1 = left + int(round(track_width * start / step_count))
        x2 = right if end >= step_count else left + int(round(track_width * end / step_count))
        if x2 <= x1:
          x2 = min(right, x1 + 1)
        canvas.create_line(x1, y, x2, y, fill="#D8DEE8", width=width, capstyle=self.tk.BUTT)
        stripe_step = 9
        stripe_len = 7
        sx = x1 - stripe_len
        while sx <= x2:
          ax = max(x1, sx)
          bx = min(x2, sx + stripe_len)
          if bx > ax:
            canvas.create_line(ax, y + half, bx, y - half, fill="#111827", width=1)
          sx += stripe_step

    def _draw_task_boundary_controls(
      self,
      canvas,
      task_ranges: Sequence[Mapping[str, Any]],
      left: int,
      right: int,
      y: int,
      *,
      step_count: int,
    ) -> None:
      if step_count <= 1:
        return
      track_width = max(1, right - left)
      for task in task_ranges[1:]:
        step_index = max(1, min(step_count - 1, int(task["start_step"])))
        x = left + int(round(track_width * step_index / step_count))
        canvas.create_line(x, y - 15, x, y + 15, fill="#334155", width=2)
        canvas.create_line(x - 5, y - 15, x + 5, y - 15, fill="#334155", width=2)
        self.progress_boundary_hitboxes.append((x - 8, y - 20, x + 8, y + 20, step_index))

    def _task_ranges(self) -> list[dict[str, Any]]:
      if self.review_state is None:
        return []
      return normalize_task_ranges(self.review_state.session, len(self.review_state.steps))

    def _task_for_step(self, step_index: int) -> dict[str, Any]:
      for task in self._task_ranges():
        if int(task["start_step"]) <= step_index < int(task["end_step"]):
          return task
      return {"color": "#CBD5E1", "user_instruction": ""}

    def _ensure_task_cover(self) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      ranges = normalize_task_ranges(self.review_state.session, len(self.review_state.steps))
      if ranges != self.review_state.session.get("task_segments", []):
        self.review_state.session["task_segments"] = write_task_ranges(self.review_state.session_dir, ranges)
        self.review_state = load_desktop_review_state(self.review_state.session_dir)

    def _commit_task_ranges(self, ranges: Sequence[Mapping[str, Any]], *, status: str) -> None:
      if self.review_state is None:
        return
      self.review_state.session["task_segments"] = write_task_ranges(self.review_state.session_dir, ranges)
      self.render_progress()
      self.render_gallery()
      self.update_current_task_field()
      self.status.set(status)

    def insert_task_boundary(self) -> None:
      if self.review_state is None or not self.review_state.steps:
        return
      boundary = self.selected_step
      if boundary <= 0 or boundary >= len(self.review_state.steps):
        self.status.set("边界必须位于首尾之间")
        return
      ranges = self._task_ranges()
      output: list[dict[str, Any]] = []
      changed = False
      for task_index, task in enumerate(ranges):
        start = int(task["start_step"])
        end = int(task["end_step"])
        if start < boundary < end:
          left = {**task, "end_step": boundary}
          avoid_colors = {str(task.get("color") or "")}
          if task_index + 1 < len(ranges):
            avoid_colors.add(str(ranges[task_index + 1].get("color") or ""))
          right = {
            **task,
            "task_id": "",
            "start_step": boundary,
            "user_instruction": "",
            "notes": "",
            "color": choose_task_color(avoid=avoid_colors, preferred_index=len(output) + 1),
          }
          output.extend([left, right])
          changed = True
        else:
          output.append(task)
      if not changed:
        self.status.set("当前帧已经是任务边界")
        return
      self._commit_task_ranges(output, status=f"Task boundary inserted at frame {boundary}")

    def delete_task_boundary(self) -> None:
      if self.review_state is None:
        return
      boundary = self.selected_step
      ranges = self._task_ranges()
      index = next((i for i, task in enumerate(ranges) if i > 0 and int(task["start_step"]) == boundary), None)
      if index is None:
        self.status.set("当前帧不是任务边界")
        return
      left = ranges[index - 1]
      right = ranges[index]
      merged_text = self._merge_task_text(left.get("user_instruction", ""), right.get("user_instruction", ""))
      if merged_text is None:
        return
      merged = {
        **left,
        "end_step": right["end_step"],
        "user_instruction": merged_text,
        "notes": _join_notes(left.get("notes", ""), right.get("notes", "")),
      }
      output = ranges[: index - 1] + [merged] + ranges[index + 1 :]
      self._commit_task_ranges(output, status=f"Task boundary deleted at frame {boundary}")

    def _merge_task_text(self, left: str, right: str) -> str | None:
      left = str(left).strip()
      right = str(right).strip()
      if not left or left == right:
        return right or left
      if not right:
        return left
      answer = self.messagebox.askyesnocancel("任务说明冲突", "两个任务都有不同说明。\n是=保留左侧，否=保留右侧，取消=手动输入")
      if answer is True:
        return left
      if answer is False:
        return right
      custom = self.simpledialog.askstring("合并任务说明", "请输入合并后的任务说明", initialvalue=f"{left}；{right}")
      return None if custom is None else custom.strip()

    def update_current_task_field(self) -> None:
      task = self._task_for_step(self.selected_step)
      self.current_task_text.set(str(task.get("user_instruction", "")))

    def save_current_task_text(self) -> None:
      if self.review_state is None:
        return
      ranges = self._task_ranges()
      for task in ranges:
        if int(task["start_step"]) <= self.selected_step < int(task["end_step"]):
          task["user_instruction"] = self.current_task_text.get().strip()
          break
      self._commit_task_ranges(ranges, status="Current task text saved")

    def apply_gallery_intent(self) -> None:
      if self.review_state is None:
        return
      text = self.gallery_intent_text.get().strip()
      if not text:
        self.messagebox.showerror("标注失败", "意图不能为空")
        return
      for start_step, end_step in self._gallery_selected_ranges():
        upsert_intent_segment(self.review_state.session_dir, {"start_step": start_step, "end_step": end_step, "text": text})
      self.load_session(preserve_step=True)

    def clear_gallery_intent(self) -> None:
      if self.review_state is None:
        return
      remove_intent_ranges(self.review_state.session_dir, self._gallery_selected_ranges())
      self.load_session(preserve_step=True)

    def apply_gallery_training_exclude(self) -> None:
      self._apply_gallery_training_mode(TRAINING_MODE_EXCLUDE)

    def apply_gallery_training_include(self) -> None:
      self._apply_gallery_training_mode(TRAINING_MODE_INCLUDE)

    def _apply_gallery_training_mode(self, mode: str) -> None:
      if self.review_state is None:
        return
      ranges = self._gallery_selected_ranges()
      if not ranges:
        self.status.set("No gallery frames selected")
        return
      normalized = normalize_training_mode(mode)
      for start_step, end_step in ranges:
        upsert_training_segment(
          self.review_state.session_dir,
          {
            "start_step": start_step,
            "end_step": end_step,
            "mode": normalized,
            "reason": "manual_gallery_range",
          },
        )
      self.load_session(preserve_step=True)

    def clear_gallery_training_validity(self) -> None:
      if self.review_state is None:
        return
      ranges = self._gallery_selected_ranges()
      if not ranges:
        self.status.set("No gallery frames selected")
        return
      remove_training_ranges(self.review_state.session_dir, ranges)
      self.load_session(preserve_step=True)

    def _gallery_selected_ranges(self) -> list[tuple[int, int]]:
      if self.review_state is None or not self.gallery_selection:
        return []
      selected = sorted(self.gallery_selection)
      ranges: list[tuple[int, int]] = []
      start = selected[0]
      previous = selected[0]
      for index in selected[1:]:
        if index == previous + 1:
          previous = index
          continue
        ranges.append(self._gallery_index_range_to_step_range(start, previous))
        start = previous = index
      ranges.append(self._gallery_index_range_to_step_range(start, previous))
      return ranges

    def _gallery_index_range_to_step_range(self, start_index: int, end_index: int) -> tuple[int, int]:
      start_step = self.gallery_keyframes[start_index]
      if end_index + 1 < len(self.gallery_keyframes):
        end_step = self.gallery_keyframes[end_index + 1]
      elif self.review_state is not None:
        end_step = len(self.review_state.steps)
      else:
        end_step = start_step + 1
      return start_step, max(start_step + 1, end_step)

    def effective_intent_for_step(self, step_index: int) -> tuple[str, str]:
      if self.review_state is None:
        return "", "未载入"
      overrides = self.review_state.session.get("frame_intent_overrides", {})
      override = overrides.get(str(step_index)) if isinstance(overrides, Mapping) else None
      if isinstance(override, Mapping):
        if override.get("mode") == "empty":
          return "", "显式置空"
        if override.get("mode") == "text":
          return str(override.get("text", "")), "单帧覆盖"
      for segment in reversed(self.review_state.session.get("intent_segments", [])):
        if int(segment["start_step"]) <= step_index < int(segment["end_step"]):
          return str(segment.get("text", "")), "范围意图"
      return "", "未标注"

    def save_frame_intent_override(self) -> None:
      if self.review_state is None:
        return
      current_text, _source = self.effective_intent_for_step(self.selected_step)
      text = IntentTextDialog(self, title="文字覆盖", initial_text=current_text).show()
      if text is None:
        return
      text = text.strip()
      if not text:
        self.messagebox.showerror("保存失败", "文字覆盖不能为空；如需空意图请使用显式置空")
        return
      self._set_frame_intent_override_fast({"mode": "text", "text": text})
      self.status.set(f"Frame intent saved: {self.selected_step}")

    def set_frame_intent_empty(self) -> None:
      if self.review_state is None:
        return
      self._set_frame_intent_override_fast({"mode": "empty"})
      self.status.set(f"Frame intent cleared to empty: {self.selected_step}")

    def clear_frame_intent_override(self) -> None:
      if self.review_state is None:
        return
      self._clear_frame_intent_override_fast()
      self.status.set(f"Frame intent override removed: {self.selected_step}")

    def set_current_frame_training_override(self, mode: str) -> None:
      if self.review_state is None:
        return
      normalized = normalize_training_mode(mode)
      self._set_frame_training_override_fast(
        {"mode": normalized, "reason": "manual_frame_override", "notes": ""}
      )
      self.status.set(f"Frame training mode saved: {self.selected_step} -> {normalized}")

    def clear_current_frame_training_override(self) -> None:
      if self.review_state is None:
        return
      self._clear_frame_training_override_fast()
      self.status.set(f"Frame training override removed: {self.selected_step}")

    def _set_frame_intent_override_fast(self, override: Mapping[str, Any]) -> None:
      if self.review_state is None:
        return
      overrides = dict(self.review_state.session.get("frame_intent_overrides", {}))
      overrides[str(int(self.selected_step))] = dict(override)
      self.review_state.session["frame_intent_overrides"] = overrides
      self._write_review_session_and_refresh(redraw_gallery=False)

    def _clear_frame_intent_override_fast(self) -> None:
      if self.review_state is None:
        return
      overrides = dict(self.review_state.session.get("frame_intent_overrides", {}))
      overrides.pop(str(int(self.selected_step)), None)
      self.review_state.session["frame_intent_overrides"] = overrides
      self._write_review_session_and_refresh(redraw_gallery=False)

    def _set_frame_training_override_fast(self, override: Mapping[str, Any]) -> None:
      if self.review_state is None:
        return
      mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))
      overrides = dict(self.review_state.session.get("frame_training_overrides", {}))
      overrides[str(int(self.selected_step))] = {
        "mode": mode,
        "reason": str(override.get("reason", "")),
        "notes": str(override.get("notes", "")),
      }
      self.review_state.session["frame_training_overrides"] = overrides
      self._write_review_session_and_refresh(redraw_gallery=True)

    def _clear_frame_training_override_fast(self) -> None:
      if self.review_state is None:
        return
      overrides = dict(self.review_state.session.get("frame_training_overrides", {}))
      overrides.pop(str(int(self.selected_step)), None)
      self.review_state.session["frame_training_overrides"] = overrides
      self._write_review_session_and_refresh(redraw_gallery=True)

    def _write_review_session_and_refresh(self, *, redraw_gallery: bool) -> None:
      if self.review_state is None:
        return
      try:
        _write_session(self.review_state.session_dir, self.review_state.session)
      except Exception as exc:
        self.messagebox.showerror("save failed", str(exc))
        return
      self.render_selected_step(redraw_gallery=redraw_gallery)

    def on_close(self) -> None:
      if self.recording_process is not None:
        try:
          self.recording_process.terminate()
        except Exception:
          pass
      if self.training_process is not None:
        try:
          terminate_process_tree(self.training_process)
        except Exception:
          pass
      self._stop_training_metrics_poll()
      self.close_control_window()
      self.root.destroy()

  root = tk.Tk()
  GuiRecorderDesktopApp(root)
  root.mainloop()


def _stats(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  dts = [int(step["dt_ms"]) for step in steps]
  return {
    "step_count": len(steps),
    "dt_min_ms": min(dts) if dts else None,
    "dt_max_ms": max(dts) if dts else None,
    "dt_avg_ms": None if not dts else round(sum(dts) / len(dts), 3),
  }


def _diff_set(previous: Sequence[str], current: Sequence[str], prefix: str, output: list[str]) -> None:
  before = set(previous)
  after = set(current)
  for item in current:
    if item not in before:
      output.append(f"{prefix}_DOWN {item}")
  for item in previous:
    if item not in after:
      output.append(f"{prefix}_UP {item}")
  for item in current:
    if item in before:
      output.append(f"{prefix}_HOLD {item}")


def _append_human_input_diff(previous: Sequence[str], current: Sequence[str], kind: str, output: list[str]) -> None:
  before = set(previous)
  after = set(current)
  for item in current:
    if item not in before:
      output.append(_human_input_event(kind, item, "按下"))
  for item in previous:
    if item not in after:
      output.append(_human_input_event(kind, item, "松开"))
  for item in current:
    if item in before:
      output.append(_human_input_event(kind, item, "保持"))


def _human_input_event(kind: str, item: str, action: str) -> str:
  if kind == "mouse":
    return f"鼠标{_human_mouse_button(item)}{action}"
  return f"键盘 {_human_key_name(item)} {action}"


def _human_key_name(item: str) -> str:
  if item.startswith("KEY_"):
    item = item[4:]
  names = {
    "SPACE": "空格",
    "ENTER": "回车",
    "RETURN": "回车",
    "BACKSPACE": "退格",
    "TAB": "Tab",
    "ESC": "Esc",
    "ESCAPE": "Esc",
    "SHIFT": "Shift",
    "CTRL": "Ctrl",
    "CONTROL": "Ctrl",
    "ALT": "Alt",
    "UP": "上方向",
    "DOWN": "下方向",
    "LEFT": "左方向",
    "RIGHT": "右方向",
  }
  return names.get(item, item)


def _human_mouse_button(item: str) -> str:
  names = {
    "MOUSE_LEFT": "左键",
    "MOUSE_RIGHT": "右键",
    "MOUSE_MIDDLE": "中键",
    "MOUSE_X1": "侧键1",
    "MOUSE_X2": "侧键2",
  }
  return names.get(item, item.removeprefix("MOUSE_"))


def normalize_task_ranges(session: Mapping[str, Any], step_count: int) -> list[dict[str, Any]]:
  if step_count <= 0:
    return []
  raw_segments = sorted(
    [dict(segment) for segment in session.get("task_segments", [])],
    key=lambda item: (int(item.get("start_step", 0)), int(item.get("end_step") or step_count)),
  )
  output: list[dict[str, Any]] = []
  cursor = 0
  for segment in raw_segments:
    start = max(0, min(step_count, int(segment.get("start_step", 0))))
    end = segment.get("end_step", step_count)
    end = max(start, min(step_count, int(step_count if end is None else end)))
    if start > cursor:
      output.append(_empty_task_segment(cursor, start, len(output)))
      cursor = start
    if end <= cursor:
      continue
    segment["start_step"] = cursor
    segment["end_step"] = end
    segment["status"] = str(segment.get("status", "achieved") if segment.get("status") != "active" else "achieved")
    segment["color"] = str(segment.get("color") or TASK_COLORS[len(output) % len(TASK_COLORS)])
    segment["user_instruction"] = str(segment.get("user_instruction", ""))
    segment["notes"] = str(segment.get("notes", ""))
    output.append(segment)
    cursor = end
  if cursor < step_count:
    output.append(_empty_task_segment(cursor, step_count, len(output)))
  return _renumber_task_ranges(output)


def write_task_ranges(session_dir: Path, ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  session = load_recording_session(session_dir)
  task_segments = _renumber_task_ranges([dict(item) for item in ranges])
  session["task_segments"] = task_segments
  _write_session(session_dir, session)
  return task_segments


def choose_task_color(*, avoid: Iterable[str] = (), preferred_index: int = 0) -> str:
  avoided = {str(color).upper() for color in avoid if str(color).strip()}
  colors = list(TASK_COLORS)
  if colors:
    start = int(preferred_index) % len(colors)
    colors = colors[start:] + colors[:start]
  for color in colors:
    if color.upper() not in avoided:
      return color
  return TASK_COLORS[int(preferred_index) % len(TASK_COLORS)]


def upsert_intent_segment(session_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
  session = load_recording_session(session_dir)
  step_count = len(tuple(iter_recording_steps(session_dir)))
  start_step = int(payload["start_step"])
  end_step = int(payload["end_step"])
  if start_step < 0 or end_step <= start_step or end_step > step_count:
    raise ValueError("intent range must satisfy 0 <= start < end <= step_count")
  text = str(payload.get("text", "")).strip()
  if not text:
    raise ValueError("intent text cannot be empty")
  existing = list(session.get("intent_segments", []))
  intent_id = f"intent_{len(existing) + 1:06d}"
  existing.append(
    {
      "intent_id": intent_id,
      "start_step": start_step,
      "end_step": end_step,
      "text": text,
      "source": str(payload.get("source", "human")),
      "confidence": float(payload.get("confidence", 1.0)),
      "notes": str(payload.get("notes", "")),
    }
  )
  session["intent_segments"] = sorted(existing, key=lambda item: (int(item["start_step"]), int(item["end_step"])))
  _write_session(session_dir, session)
  return session["intent_segments"][-1]


def remove_intent_ranges(session_dir: Path, ranges: Sequence[tuple[int, int]]) -> None:
  if not ranges:
    return
  session = load_recording_session(session_dir)
  output = []
  for segment in session.get("intent_segments", []):
    remaining = [(int(segment["start_step"]), int(segment["end_step"]))]
    for remove_start, remove_end in ranges:
      next_remaining: list[tuple[int, int]] = []
      for start, end in remaining:
        if end <= remove_start or start >= remove_end:
          next_remaining.append((start, end))
          continue
        if start < remove_start:
          next_remaining.append((start, remove_start))
        if remove_end < end:
          next_remaining.append((remove_end, end))
      remaining = next_remaining
    for start, end in remaining:
      if end <= start:
        continue
      output.append({**segment, "start_step": start, "end_step": end})
  session["intent_segments"] = _renumber_intent_ranges(output)
  _write_session(session_dir, session)


def intent_text_presets_from_session(session: Mapping[str, Any]) -> list[str]:
  annotation = session.get("annotation", {})
  if not isinstance(annotation, Mapping):
    return []
  raw_items = annotation.get("intent_text_presets", [])
  if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
    return []
  output: list[str] = []
  seen: set[str] = set()
  for item in raw_items:
    text = str(item).strip()
    if not text or text in seen:
      continue
    seen.add(text)
    output.append(text)
  return output


def upsert_intent_text_preset(session_dir: Path, text: str, *, limit: int = 100) -> list[str]:
  clean = str(text).strip()
  if not clean:
    return intent_text_presets_from_session(load_recording_session(session_dir))
  session = load_recording_session(session_dir)
  items = [item for item in intent_text_presets_from_session(session) if item != clean]
  items.insert(0, clean)
  items = items[: max(1, int(limit))]
  annotation = dict(session.get("annotation", {})) if isinstance(session.get("annotation", {}), Mapping) else {}
  annotation["intent_text_presets"] = items
  session["annotation"] = annotation
  _write_session(session_dir, session)
  return items


def remove_intent_text_preset(session_dir: Path, text: str) -> list[str]:
  clean = str(text).strip()
  session = load_recording_session(session_dir)
  items = [item for item in intent_text_presets_from_session(session) if item != clean]
  annotation = dict(session.get("annotation", {})) if isinstance(session.get("annotation", {}), Mapping) else {}
  annotation["intent_text_presets"] = items
  session["annotation"] = annotation
  _write_session(session_dir, session)
  return items


def set_frame_intent_override(session_dir: Path, step_index: int, override: Mapping[str, Any]) -> None:
  session = load_recording_session(session_dir)
  overrides = dict(session.get("frame_intent_overrides", {}))
  overrides[str(int(step_index))] = dict(override)
  session["frame_intent_overrides"] = overrides
  _write_session(session_dir, session)


def clear_frame_intent_override(session_dir: Path, step_index: int) -> None:
  session = load_recording_session(session_dir)
  overrides = dict(session.get("frame_intent_overrides", {}))
  overrides.pop(str(int(step_index)), None)
  session["frame_intent_overrides"] = overrides
  _write_session(session_dir, session)


def normalize_training_mode(mode: Any) -> str:
  value = str(mode).strip().lower()
  if value not in TRAINING_MODES:
    raise ValueError(f"unsupported training mode: {mode}")
  return value


def resolved_training_validity(session: Mapping[str, Any], step_index: int) -> dict[str, Any]:
  index = int(step_index)
  overrides = session.get("frame_training_overrides", {})
  override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
  if isinstance(override, Mapping):
    try:
      mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))
    except ValueError:
      mode = TRAINING_MODE_INCLUDE
    return {
      "mode": mode,
      "source": "frame_override",
      "label": "单帧覆盖",
      "exclude_from_loss": mode == TRAINING_MODE_EXCLUDE,
      "keep_in_context": True,
      "reason": str(override.get("reason", "")),
      "notes": str(override.get("notes", "")),
    }
  for segment in reversed(tuple(session.get("training_segments", ()))):
    if not isinstance(segment, Mapping):
      continue
    try:
      start = int(segment.get("start_step", 0))
      end = int(segment.get("end_step", 0))
    except (TypeError, ValueError):
      continue
    if start <= index < end:
      try:
        mode = normalize_training_mode(segment.get("mode", TRAINING_MODE_INCLUDE))
      except ValueError:
        mode = TRAINING_MODE_INCLUDE
      return {
        "mode": mode,
        "source": "segment",
        "label": "区间覆盖",
        "exclude_from_loss": mode == TRAINING_MODE_EXCLUDE,
        "keep_in_context": True,
        "reason": str(segment.get("reason", "")),
        "notes": str(segment.get("notes", "")),
      }
  return {
    "mode": TRAINING_MODE_INCLUDE,
    "source": "default",
    "label": "默认",
    "exclude_from_loss": False,
    "keep_in_context": True,
    "reason": "",
    "notes": "",
  }


def training_exclusion_ranges(session: Mapping[str, Any], step_count: int) -> list[tuple[int, int]]:
  output: list[tuple[int, int]] = []
  start: int | None = None
  for index in range(max(0, int(step_count))):
    excluded = bool(resolved_training_validity(session, index)["exclude_from_loss"])
    if excluded and start is None:
      start = index
    elif not excluded and start is not None:
      output.append((start, index))
      start = None
  if start is not None:
    output.append((start, max(0, int(step_count))))
  return output


def upsert_training_segment(session_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
  session = load_recording_session(session_dir)
  step_count = len(tuple(iter_recording_steps(session_dir)))
  start_step = int(payload["start_step"])
  end_step = int(payload["end_step"])
  if start_step < 0 or end_step <= start_step or end_step > step_count:
    raise ValueError("training range must satisfy 0 <= start < end <= step_count")
  mode = normalize_training_mode(payload.get("mode", TRAINING_MODE_INCLUDE))
  existing = list(session.get("training_segments", []))
  existing.append(
    {
      "training_segment_id": "",
      "start_step": start_step,
      "end_step": end_step,
      "mode": mode,
      "reason": str(payload.get("reason", "")),
      "notes": str(payload.get("notes", "")),
    }
  )
  session["training_segments"] = _renumber_training_ranges(existing)
  _write_session(session_dir, session)
  return session["training_segments"][-1]


def remove_training_ranges(session_dir: Path, ranges: Sequence[tuple[int, int]]) -> None:
  if not ranges:
    return
  session = load_recording_session(session_dir)
  output = []
  for segment in session.get("training_segments", []):
    remaining = [(int(segment["start_step"]), int(segment["end_step"]))]
    for remove_start, remove_end in ranges:
      next_remaining: list[tuple[int, int]] = []
      for start, end in remaining:
        if end <= remove_start or start >= remove_end:
          next_remaining.append((start, end))
          continue
        if start < remove_start:
          next_remaining.append((start, remove_start))
        if remove_end < end:
          next_remaining.append((remove_end, end))
      remaining = next_remaining
    for start, end in remaining:
      if end <= start:
        continue
      output.append({**segment, "start_step": start, "end_step": end})
  overrides = dict(session.get("frame_training_overrides", {}))
  for key in list(overrides):
    try:
      index = int(key)
    except ValueError:
      continue
    if any(start <= index < end for start, end in ranges):
      overrides.pop(key, None)
  session["training_segments"] = _renumber_training_ranges(output)
  session["frame_training_overrides"] = overrides
  _write_session(session_dir, session)


def set_frame_training_override(session_dir: Path, step_index: int, override: Mapping[str, Any]) -> None:
  session = load_recording_session(session_dir)
  mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))
  overrides = dict(session.get("frame_training_overrides", {}))
  overrides[str(int(step_index))] = {
    "mode": mode,
    "reason": str(override.get("reason", "")),
    "notes": str(override.get("notes", "")),
  }
  session["frame_training_overrides"] = overrides
  _write_session(session_dir, session)


def clear_frame_training_override(session_dir: Path, step_index: int) -> None:
  session = load_recording_session(session_dir)
  overrides = dict(session.get("frame_training_overrides", {}))
  overrides.pop(str(int(step_index)), None)
  session["frame_training_overrides"] = overrides
  _write_session(session_dir, session)


def training_action_space_from_session(session: Mapping[str, Any]) -> str:
  training = session.get("training", {})
  if not isinstance(training, Mapping):
    return "absolute_pointer"
  value = str(training.get("action_space", "absolute_pointer"))
  return value if value in ("absolute_pointer", "relative_mouse") else "absolute_pointer"


def write_training_action_space(session_dir: Path, action_space: str) -> None:
  if action_space not in ("absolute_pointer", "relative_mouse"):
    raise ValueError(f"unsupported action space: {action_space}")
  session = load_recording_session(session_dir)
  training = dict(session.get("training", {})) if isinstance(session.get("training", {}), Mapping) else {}
  training["action_space"] = action_space
  session["training"] = training
  _write_session(session_dir, session)


def _empty_task_segment(start_step: int, end_step: int, index: int) -> dict[str, Any]:
  return {
    "task_id": "",
    "start_step": int(start_step),
    "end_step": int(end_step),
    "user_instruction": "",
    "status": "achieved",
    "color": TASK_COLORS[index % len(TASK_COLORS)],
    "notes": "",
  }


def _renumber_task_ranges(ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  output = []
  for index, item in enumerate(ranges, start=1):
    segment = dict(item)
    segment["task_id"] = f"task_{index:06d}"
    segment["start_step"] = int(segment["start_step"])
    segment["end_step"] = int(segment["end_step"])
    segment["status"] = str(segment.get("status", "achieved"))
    color = str(segment.get("color") or TASK_COLORS[(index - 1) % len(TASK_COLORS)])
    if output and color.upper() == str(output[-1].get("color", "")).upper():
      color = choose_task_color(avoid={color}, preferred_index=index - 1)
    segment["color"] = color
    segment["user_instruction"] = str(segment.get("user_instruction", ""))
    segment["notes"] = str(segment.get("notes", ""))
    output.append(segment)
  return output


def _renumber_intent_ranges(ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  ordered = sorted((dict(item) for item in ranges), key=lambda item: (int(item["start_step"]), int(item["end_step"])))
  output = []
  for index, item in enumerate(ordered, start=1):
    item["intent_id"] = f"intent_{index:06d}"
    output.append(item)
  return output


def _renumber_training_ranges(ranges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  output = []
  for index, item in enumerate((dict(value) for value in ranges), start=1):
    try:
      item["mode"] = normalize_training_mode(item.get("mode", TRAINING_MODE_INCLUDE))
    except ValueError:
      item["mode"] = TRAINING_MODE_INCLUDE
    item["training_segment_id"] = f"trainseg_{index:06d}"
    item["start_step"] = int(item["start_step"])
    item["end_step"] = int(item["end_step"])
    item["reason"] = str(item.get("reason", ""))
    item["notes"] = str(item.get("notes", ""))
    output.append(item)
  return output


def _join_notes(left: str, right: str) -> str:
  parts = [part.strip() for part in (left, right) if str(part).strip()]
  return "\n".join(parts)


def _write_session(session_dir: Path, session: Mapping[str, Any]) -> None:
  session_path = Path(session_dir) / "session.json"
  temp_path = session_path.with_suffix(".json.tmp")
  temp_path.write_text(json.dumps(session, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  temp_path.replace(session_path)


def format_ms(value: int) -> str:
  value = max(0, int(value))
  seconds = value // 1000
  minutes = seconds // 60
  hours = minutes // 60
  if hours:
    return f"{hours:02d}:{minutes % 60:02d}:{seconds % 60:02d}"
  return f"{minutes:02d}:{seconds % 60:02d}"


def _read_text_tail_lines(path: str | Path, *, max_lines: int) -> tuple[str, ...]:
  if max_lines <= 0:
    return ()
  resolved = Path(path)
  block_size = 8192
  chunks: list[bytes] = []
  line_count = 0
  with resolved.open("rb") as handle:
    handle.seek(0, os.SEEK_END)
    position = handle.tell()
    while position > 0 and line_count <= max_lines:
      read_size = min(block_size, position)
      position -= read_size
      handle.seek(position)
      chunk = handle.read(read_size)
      chunks.append(chunk)
      line_count += chunk.count(b"\n")
  if not chunks:
    return ()
  text = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
  return tuple(line for line in text.splitlines()[-max_lines:] if line.strip())


def write_recorder_control_command(path: str | Path, command: str) -> None:
  resolved = Path(path)
  resolved.parent.mkdir(parents=True, exist_ok=True)
  value = str(command).strip().lower()
  if value not in {"pause", "resume", "finish"}:
    raise ValueError("recorder control command must be pause, resume, or finish")
  temp_path = resolved.with_suffix(resolved.suffix + ".tmp")
  temp_path.write_text(json.dumps({"command": value}, ensure_ascii=False), encoding="utf-8")
  temp_path.replace(resolved)


if __name__ == "__main__":
  raise SystemExit(main())
