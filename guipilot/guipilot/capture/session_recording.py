from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from guipilot.capture.input_state import GuiInputSnapshot


RECORDING_SESSION_SCHEMA = "guipilot.recording_session"
RECORDING_SESSION_VERSION = 1
DEFAULT_STEPS_NAME = "steps.jsonl"
DEFAULT_SESSION_NAME = "session.json"
DEFAULT_FRAME_DIR = "frames"
DEFAULT_THUMBNAIL_DIR = "thumbnails"
TASK_STATUSES = frozenset({"active", "achieved", "failed", "aborted", "invalid"})
INTENT_SOURCES = frozenset({"human", "auto", "model", "imported"})
RECORDING_CURSOR_COORDINATE = "recording_viewport_normalized"
DEFAULT_COORDINATE_REFERENCE_WIDTH = 1500
DEFAULT_COORDINATE_REFERENCE_HEIGHT = 1500


@dataclass(frozen=True, slots=True)
class RecordingFrameRef:
  path: str
  width: int
  height: int
  format: str = "png"


@dataclass(frozen=True, slots=True)
class RecordingStep:
  step_index: int
  timestamp_ms: int
  dt_ms: int
  frame: RecordingFrameRef
  input_state: dict[str, Any]
  assistant_intent: dict[str, Any] | None = None
  input_observation: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class RecordingWriteResult:
  step: RecordingStep
  frame_path: Path
  thumbnail_path: Path | None


class RecordingSessionWriter:
  def __init__(
    self,
    output_dir: str | Path,
    *,
    session_id: str | None = None,
    title: str = "",
    description: str = "",
    interval_ms: int = 50,
    source: str = "screen",
    capture_width: int | None = None,
    capture_height: int | None = None,
    capture_region: Mapping[str, int] | None = None,
    recording_viewport: Mapping[str, Any] | None = None,
    coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
    coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
    app: Mapping[str, Any] | None = None,
    keymap: Mapping[str, Any] | None = None,
    thumbnail_enabled: bool = False,
    thumbnail_max_side: int = 256,
    png_compression_level: int = 3,
    overwrite: bool = False,
    time_fn: Callable[[], float] | None = None,
    wall_time_fn: Callable[[], datetime] | None = None,
  ) -> None:
    if interval_ms <= 0:
      raise ValueError("interval_ms must be positive")
    if thumbnail_max_side <= 0:
      raise ValueError("thumbnail_max_side must be positive")
    if not (0 <= png_compression_level <= 9):
      raise ValueError("png_compression_level must be in [0, 9]")

    self.output_dir = Path(output_dir)
    self.session_path = self.output_dir / DEFAULT_SESSION_NAME
    self.steps_path = self.output_dir / DEFAULT_STEPS_NAME
    self.frames_dir = self.output_dir / DEFAULT_FRAME_DIR
    self.thumbnails_dir = self.output_dir / DEFAULT_THUMBNAIL_DIR
    self.interval_ms = int(interval_ms)
    requested_capture_region = _normalize_capture_region(capture_region)
    requested_recording_viewport = _normalize_recording_viewport(
      recording_viewport if recording_viewport is not None else requested_capture_region,
      fallback_width=capture_width,
      fallback_height=capture_height,
    )
    requested_coordinate_space = _normalize_coordinate_space(
      {
        "reference_width": coordinate_reference_width,
        "reference_height": coordinate_reference_height,
      }
    )
    self.capture_region = requested_capture_region
    self.recording_viewport = requested_recording_viewport
    self.coordinate_space = requested_coordinate_space
    self.app = dict(app or {})
    self.thumbnail_enabled = bool(thumbnail_enabled)
    self.thumbnail_max_side = int(thumbnail_max_side)
    self.png_compression_level = int(png_compression_level)
    self._time_fn = time_fn or time.perf_counter
    self._wall_time_fn = wall_time_fn or _now_local
    self._closed = False
    self._pause_started_wall_time: datetime | None = None
    self._pause_started_perf: float | None = None
    self._paused_effective_ms = 0

    self.output_dir.mkdir(parents=True, exist_ok=True)
    self.frames_dir.mkdir(parents=True, exist_ok=True)
    self.thumbnails_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
      self._clear_existing_artifacts()

    existing_session = _load_json_file(self.session_path) if self.session_path.exists() else None
    if existing_session is None:
      created_at = self._wall_time_fn().isoformat()
      self._session_payload = {
        "schema": RECORDING_SESSION_SCHEMA,
        "version": RECORDING_SESSION_VERSION,
        "session": {
          "session_id": session_id or _default_session_id(created_at),
          "created_at": created_at,
          "updated_at": created_at,
          "title": title,
          "description": description,
          "recorder": {
            "interval_ms": self.interval_ms,
            "frame_storage": {
              "format": "png",
              "mode": "lossless",
              "extension": ".png",
              "compression_level": self.png_compression_level,
            },
            "thumbnail_enabled": self.thumbnail_enabled,
            "thumbnail_max_side": self.thumbnail_max_side,
          },
          "capture": {
            "source": source,
            "width": capture_width,
            "height": capture_height,
            "region": self.capture_region,
            "recording_viewport": self.recording_viewport,
            "coordinate_space": self.coordinate_space,
          },
          "app": dict(self.app),
          "keymap": dict(keymap or default_recording_keymap()),
        },
        "task_segments": [],
        "intent_segments": [],
        "training_segments": [],
        "frame_training_overrides": {},
        "pause_segments": [],
        "steps_path": DEFAULT_STEPS_NAME,
      }
    else:
      _validate_session_payload(existing_session)
      self._session_payload = existing_session
      capture_payload = self._session_payload["session"].get("capture", {})
      self.capture_region = _normalize_capture_region(capture_payload.get("region"))
      self.recording_viewport = _normalize_recording_viewport(
        capture_payload.get("recording_viewport") or self.capture_region,
        fallback_width=capture_payload.get("width"),
        fallback_height=capture_payload.get("height"),
      )
      self.coordinate_space = _normalize_coordinate_space(capture_payload.get("coordinate_space"))

    self._valid_step_count, self._last_timestamp_ms = self._scan_steps()
    now_perf = self._time_fn()
    self._start_perf = now_perf - (self._last_timestamp_ms / 1000.0 if self._last_timestamp_ms is not None else 0.0)
    self._steps_handle = self.steps_path.open("a", encoding="utf-8")
    self._write_session()

  def __enter__(self) -> "RecordingSessionWriter":
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()

  @property
  def step_count(self) -> int:
    return self._valid_step_count

  @property
  def last_timestamp_ms(self) -> int | None:
    return self._last_timestamp_ms

  @property
  def session_payload(self) -> dict[str, Any]:
    return json.loads(json.dumps(self._session_payload, ensure_ascii=False))

  def write_step(
    self,
    rgb_frame: np.ndarray,
    *,
    input_snapshot: GuiInputSnapshot | None = None,
    input_state: Mapping[str, Any] | None = None,
    assistant_intent: Mapping[str, Any] | None = None,
    input_observation: Mapping[str, Any] | None = None,
    timestamp_ms: int | None = None,
  ) -> RecordingWriteResult:
    self._ensure_open()
    if self._pause_started_wall_time is not None:
      raise RuntimeError("cannot write steps while recording is paused")
    if (input_snapshot is None) == (input_state is None):
      raise ValueError("provide exactly one of input_snapshot or input_state")

    frame = _validate_rgb_frame(rgb_frame)
    step_index = self._valid_step_count
    resolved_timestamp_ms = self._resolve_timestamp_ms(timestamp_ms)
    dt_ms = 0 if self._last_timestamp_ms is None else max(0, resolved_timestamp_ms - self._last_timestamp_ms)
    frame_ref, frame_path, thumbnail_path = self._write_frame(frame, step_index)
    state = (
      normalize_recording_input_state(input_state)
      if input_state is not None
      else input_state_from_snapshot(
        input_snapshot,
        frame_width=frame_ref.width,
        frame_height=frame_ref.height,
        capture_region=self.capture_region,
        recording_viewport=self.recording_viewport,
        coordinate_reference_width=self.coordinate_space["reference_width"],
        coordinate_reference_height=self.coordinate_space["reference_height"],
        app=self.app,
        wheel_delta={
          "dx": int(getattr(input_snapshot, "wheel_delta_x", 0)),
          "dy": int(getattr(input_snapshot, "wheel_delta_y", 0)),
        },
      )
    )
    step = RecordingStep(
      step_index=step_index,
      timestamp_ms=resolved_timestamp_ms,
      dt_ms=dt_ms,
      frame=frame_ref,
      input_state=state,
      assistant_intent=None if assistant_intent is None else normalize_assistant_intent(assistant_intent),
      input_observation=None if input_observation is None else normalize_input_observation(input_observation),
    )
    self._append_step(step)
    self._valid_step_count += 1
    self._last_timestamp_ms = resolved_timestamp_ms
    return RecordingWriteResult(step=step, frame_path=frame_path, thumbnail_path=thumbnail_path)

  def start_task(self, user_instruction: str, *, color: str = "", notes: str = "") -> dict[str, Any]:
    self._ensure_open()
    if not user_instruction:
      raise ValueError("user_instruction cannot be empty")
    if _active_task(self._session_payload["task_segments"]) is not None:
      raise ValueError("cannot start a new task while another task is active")
    task_id = _next_id("task", self._session_payload["task_segments"], "task_id")
    segment = {
      "task_id": task_id,
      "start_step": self._valid_step_count,
      "end_step": None,
      "user_instruction": str(user_instruction),
      "status": "active",
      "color": str(color),
      "notes": str(notes),
    }
    self._session_payload["task_segments"].append(segment)
    self._write_session()
    return dict(segment)

  def finish_task(self, *, status: str = "achieved", notes: str | None = None) -> dict[str, Any]:
    self._ensure_open()
    if status not in TASK_STATUSES - {"active"}:
      raise ValueError(f"task finish status must be one of {sorted(TASK_STATUSES - {'active'})}")
    segment = _active_task(self._session_payload["task_segments"])
    if segment is None:
      raise ValueError("no active task to finish")
    segment["end_step"] = self._valid_step_count
    segment["status"] = status
    if notes is not None:
      segment["notes"] = str(notes)
    self._write_session()
    return dict(segment)

  def add_intent_segment(
    self,
    *,
    start_step: int,
    end_step: int,
    text: str,
    source: str = "human",
    confidence: float = 1.0,
    notes: str = "",
  ) -> dict[str, Any]:
    self._ensure_open()
    if start_step < 0 or end_step < start_step:
      raise ValueError("intent segment range must satisfy 0 <= start_step <= end_step")
    if end_step > self._valid_step_count:
      raise ValueError("intent segment end_step cannot exceed current step_count")
    intent = normalize_assistant_intent(
      {"text": text, "source": source, "confidence": confidence, "notes": notes}
    )
    intent_id = _next_id("intent", self._session_payload["intent_segments"], "intent_id")
    segment = {"intent_id": intent_id, "start_step": int(start_step), "end_step": int(end_step), **intent}
    self._session_payload["intent_segments"].append(segment)
    self._write_session()
    return dict(segment)

  def pause(self) -> None:
    self._ensure_open()
    if self._pause_started_wall_time is not None:
      return
    self._pause_started_wall_time = self._wall_time_fn()
    self._pause_started_perf = self._time_fn()

  def resume(self) -> dict[str, Any] | None:
    self._ensure_open()
    if self._pause_started_wall_time is None or self._pause_started_perf is None:
      return None
    ended_wall = self._wall_time_fn()
    duration_ms = max(0, int(round((self._time_fn() - self._pause_started_perf) * 1000.0)))
    self._paused_effective_ms += duration_ms
    pause_id = _next_id("pause", self._session_payload["pause_segments"], "pause_id")
    segment = {
      "pause_id": pause_id,
      "started_at_wall_time": self._pause_started_wall_time.isoformat(),
      "ended_at_wall_time": ended_wall.isoformat(),
      "duration_ms": duration_ms,
      "resume_step": self._valid_step_count,
    }
    self._session_payload["pause_segments"].append(segment)
    self._pause_started_wall_time = None
    self._pause_started_perf = None
    self._write_session()
    return dict(segment)

  def close(self) -> None:
    if self._closed:
      return
    if self._pause_started_wall_time is not None:
      self.resume()
    self._steps_handle.flush()
    self._steps_handle.close()
    self._write_session()
    self._closed = True

  def _write_frame(self, frame: np.ndarray, step_index: int) -> tuple[RecordingFrameRef, Path, Path | None]:
    height, width, _ = frame.shape
    frame_path = self.frames_dir / f"frame_{step_index:06d}.png"
    if frame_path.exists():
      raise FileExistsError(f"recording frame already exists: {frame_path}")
    _save_png(frame_path, frame, compress_level=self.png_compression_level)
    thumbnail_path = None
    if self.thumbnail_enabled:
      thumbnail_path = self.thumbnails_dir / frame_path.name
      _save_thumbnail_png(
        thumbnail_path,
        frame,
        max_side=self.thumbnail_max_side,
        compress_level=self.png_compression_level,
      )
    return (
      RecordingFrameRef(
        path=_relative_posix(frame_path, self.output_dir),
        width=int(width),
        height=int(height),
        format="png",
      ),
      frame_path,
      thumbnail_path,
    )

  def _append_step(self, step: RecordingStep) -> None:
    self._steps_handle.write(json.dumps(_step_to_dict(step), sort_keys=True, ensure_ascii=False) + "\n")
    self._steps_handle.flush()

  def _write_session(self) -> None:
    self._session_payload["session"]["updated_at"] = self._wall_time_fn().isoformat()
    temp_path = self.session_path.with_suffix(".json.tmp")
    temp_path.write_text(
      json.dumps(self._session_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    temp_path.replace(self.session_path)

  def _scan_steps(self) -> tuple[int, int | None]:
    if not self.steps_path.exists():
      return 0, None
    count = 0
    last_timestamp_ms = None
    with self.steps_path.open("r+", encoding="utf-8") as handle:
      line_number = 0
      while True:
        line_start = handle.tell()
        raw_line = handle.readline()
        if raw_line == "":
          break
        line_number += 1
        line = raw_line.strip()
        if not line:
          continue
        try:
          payload = json.loads(line)
        except json.JSONDecodeError as exc:
          rest = handle.read()
          if not rest.strip():
            handle.seek(line_start)
            handle.truncate()
            break
          raise ValueError(f"{self.steps_path}:{line_number}: corrupt JSONL step") from exc
        if payload.get("step_index") != count:
          raise ValueError(f"{self.steps_path}:{line_number}: non-continuous step_index")
        frame_path = self.output_dir / payload["frame"]["path"]
        if not frame_path.exists():
          raise FileNotFoundError(f"{self.steps_path}:{line_number}: missing frame {frame_path}")
        last_timestamp_ms = int(payload["timestamp_ms"])
        count += 1
    return count, last_timestamp_ms

  def _resolve_timestamp_ms(self, timestamp_ms: int | None) -> int:
    if timestamp_ms is not None:
      if isinstance(timestamp_ms, bool) or int(timestamp_ms) < 0:
        raise ValueError("timestamp_ms must be a non-negative integer")
      return int(timestamp_ms)
    elapsed_ms = int(round((self._time_fn() - self._start_perf) * 1000.0))
    return max(0, elapsed_ms - self._paused_effective_ms)

  def _clear_existing_artifacts(self) -> None:
    for path in (self.session_path, self.steps_path):
      if path.exists() and path.is_file():
        path.unlink()
    for directory, pattern in ((self.frames_dir, "frame_*.png"), (self.thumbnails_dir, "frame_*.png")):
      if not directory.exists():
        continue
      for path in directory.glob(pattern):
        if path.is_file():
          path.unlink()
    if self.thumbnails_dir.exists():
      for path in self.thumbnails_dir.glob("gallery_*"):
        if path.is_dir():
          shutil.rmtree(path)

  def _ensure_open(self) -> None:
    if self._closed:
      raise ValueError("recording session writer is closed")


def load_recording_session(output_dir: str | Path) -> dict[str, Any]:
  payload = _load_json_file(Path(output_dir) / DEFAULT_SESSION_NAME)
  _validate_session_payload(payload)
  return payload


def iter_recording_steps(output_dir: str | Path) -> Iterable[dict[str, Any]]:
  root = Path(output_dir)
  session = load_recording_session(root)
  steps_path = root / session["steps_path"]
  with steps_path.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line:
        continue
      try:
        yield json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{steps_path}:{line_number}: corrupt JSONL step") from exc


def input_state_from_snapshot(
  snapshot: GuiInputSnapshot,
  *,
  frame_width: int,
  frame_height: int,
  capture_region: Mapping[str, int] | None = None,
  recording_viewport: Mapping[str, Any] | None = None,
  coordinate_reference_width: int = DEFAULT_COORDINATE_REFERENCE_WIDTH,
  coordinate_reference_height: int = DEFAULT_COORDINATE_REFERENCE_HEIGHT,
  app: Mapping[str, Any] | None = None,
  wheel_delta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  region = _normalize_recording_viewport(
    recording_viewport if recording_viewport is not None else capture_region,
    fallback_width=frame_width,
    fallback_height=frame_height,
  )
  coordinate_space = _normalize_coordinate_space(
    {
      "reference_width": coordinate_reference_width,
      "reference_height": coordinate_reference_height,
    }
  )
  cursor = _cursor_from_snapshot(
    snapshot,
    frame_width=frame_width,
    frame_height=frame_height,
    recording_viewport=region,
    reference_width=coordinate_space["reference_width"],
    reference_height=coordinate_space["reference_height"],
  )
  app_info = dict(app or {})
  state = {
    "keys_down": [_canonical_key_name(key) for key in sorted(set(snapshot.keys_down))],
    "mouse_buttons_down": [_canonical_mouse_button(button) for button in sorted(set(snapshot.mouse_buttons_down))],
    "cursor": cursor,
    "wheel_delta": normalize_wheel_delta(
      wheel_delta
      or {
        "dx": int(getattr(snapshot, "wheel_delta_x", 0)),
        "dy": int(getattr(snapshot, "wheel_delta_y", 0)),
      }
    ),
    "focus": {
      "focused": bool(app_info.get("focused", True)),
      "window_title": str(app_info.get("window_title", "")),
      "process_name": str(app_info.get("process_name", "")),
    },
  }
  return normalize_recording_input_state(state)


def normalize_recording_input_state(input_state: Mapping[str, Any]) -> dict[str, Any]:
  keys = [_canonical_key_name(key) for key in input_state.get("keys_down", ())]
  buttons = [_canonical_mouse_button(button) for button in input_state.get("mouse_buttons_down", ())]
  cursor = input_state.get("cursor", None)
  if not isinstance(cursor, Mapping):
    raise ValueError("input_state.cursor must be an object")
  if cursor.get("mode") != "absolute_pointer":
    raise ValueError("input_state.cursor.mode must be absolute_pointer")
  if cursor.get("coordinate") != RECORDING_CURSOR_COORDINATE:
    raise ValueError(f"input_state.cursor.coordinate must be {RECORDING_CURSOR_COORDINATE}")
  reference_width = cursor.get("reference_width", DEFAULT_COORDINATE_REFERENCE_WIDTH)
  reference_height = cursor.get("reference_height", DEFAULT_COORDINATE_REFERENCE_HEIGHT)
  coordinate_space = _normalize_coordinate_space(
    {
      "reference_width": reference_width,
      "reference_height": reference_height,
    }
  )
  x = cursor.get("x", None)
  y = cursor.get("y", None)
  if isinstance(x, bool) or not isinstance(x, int) or isinstance(y, bool) or not isinstance(y, int):
    raise ValueError("input_state.cursor.x/y must be integers")
  focus = input_state.get("focus", {})
  if focus is None:
    focus = {}
  if not isinstance(focus, Mapping):
    raise ValueError("input_state.focus must be an object")
  return {
    "keys_down": sorted(set(keys)),
    "mouse_buttons_down": sorted(set(buttons), key=_mouse_button_sort_key),
    "cursor": {
      "mode": "absolute_pointer",
      "x": int(x),
      "y": int(y),
      "coordinate": RECORDING_CURSOR_COORDINATE,
      "reference_width": coordinate_space["reference_width"],
      "reference_height": coordinate_space["reference_height"],
    },
    "wheel_delta": normalize_wheel_delta(input_state.get("wheel_delta", {"dx": 0, "dy": 0})),
    "focus": {
      "focused": bool(focus.get("focused", True)),
      "window_title": str(focus.get("window_title", "")),
      "process_name": str(focus.get("process_name", "")),
    },
  }


def normalize_wheel_delta(value: Mapping[str, Any]) -> dict[str, Any]:
  dx = value.get("dx", 0)
  dy = value.get("dy", 0)
  if isinstance(dx, bool) or not isinstance(dx, int) or isinstance(dy, bool) or not isinstance(dy, int):
    raise ValueError("wheel_delta dx/dy must be integers")
  unit = str(value.get("unit", "detent"))
  interval = str(value.get("interval", "current_step_to_next_step"))
  if unit != "detent":
    raise ValueError("wheel_delta.unit must be detent")
  if interval != "current_step_to_next_step":
    raise ValueError("wheel_delta.interval must be current_step_to_next_step")
  return {"dx": int(dx), "dy": int(dy), "unit": unit, "interval": interval}


def normalize_assistant_intent(value: Mapping[str, Any]) -> dict[str, Any]:
  text = value.get("text", "")
  if not isinstance(text, str) or not text.strip():
    raise ValueError("assistant intent text cannot be empty")
  source = str(value.get("source", "human"))
  if source not in INTENT_SOURCES:
    raise ValueError(f"assistant intent source must be one of {sorted(INTENT_SOURCES)}")
  confidence = float(value.get("confidence", 1.0))
  if not (0.0 <= confidence <= 1.0):
    raise ValueError("assistant intent confidence must be in [0, 1]")
  return {
    "text": text.strip(),
    "source": source,
    "confidence": confidence,
    "notes": str(value.get("notes", "")),
  }


def normalize_input_observation(value: Mapping[str, Any]) -> dict[str, Any]:
  strategy = str(value.get("strategy", ""))
  if strategy not in {
    "initial_snapshot",
    "first_change_after_frame",
    "timeout_after_frame",
    "instant_snapshot",
    "resume_snapshot",
  }:
    raise ValueError("input_observation.strategy is unsupported")
  timestamp_ms = value.get("timestamp_ms", None)
  if timestamp_ms is not None and (isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0):
    raise ValueError("input_observation.timestamp_ms must be a non-negative integer")
  latency_ms = value.get("latency_ms", None)
  if latency_ms is not None and (isinstance(latency_ms, bool) or not isinstance(latency_ms, int) or latency_ms < 0):
    raise ValueError("input_observation.latency_ms must be a non-negative integer")
  source_step = value.get("source_step", None)
  if source_step is not None and (isinstance(source_step, bool) or not isinstance(source_step, int) or source_step < 0):
    raise ValueError("input_observation.source_step must be a non-negative integer")
  poll_interval_ms = value.get("poll_interval_ms", None)
  if poll_interval_ms is not None and (
    isinstance(poll_interval_ms, bool) or not isinstance(poll_interval_ms, int) or poll_interval_ms <= 0
  ):
    raise ValueError("input_observation.poll_interval_ms must be a positive integer")
  output: dict[str, Any] = {
    "strategy": strategy,
    "changed": bool(value.get("changed", False)),
  }
  if timestamp_ms is not None:
    output["timestamp_ms"] = int(timestamp_ms)
  if latency_ms is not None:
    output["latency_ms"] = int(latency_ms)
  if source_step is not None:
    output["source_step"] = int(source_step)
  if poll_interval_ms is not None:
    output["poll_interval_ms"] = int(poll_interval_ms)
  return output


def default_recording_keymap() -> dict[str, Any]:
  return {
    "platform": "windows",
    "keys": {
      canonical: {"vk": vk, "display": display}
      for canonical, vk, display in _canonical_windows_key_entries()
    },
    "mouse_buttons": {
      "MOUSE_LEFT": {"button": "left", "display": "Left Button"},
      "MOUSE_RIGHT": {"button": "right", "display": "Right Button"},
      "MOUSE_MIDDLE": {"button": "middle", "display": "Middle Button"},
      "MOUSE_X1": {"button": "x1", "display": "X1 Button"},
      "MOUSE_X2": {"button": "x2", "display": "X2 Button"},
    },
  }


def _canonical_windows_key_entries() -> tuple[tuple[str, int, str], ...]:
  entries: list[tuple[str, int, str]] = []
  for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    entries.append((f"KEY_{letter}", ord(letter), letter))
  for digit in "0123456789":
    entries.append((f"KEY_{digit}", ord(digit), digit))
  for index in range(1, 13):
    entries.append((f"KEY_F{index}", 0x6F + index, f"F{index}"))
  entries.extend(
    [
      ("KEY_CTRL", 0x11, "Ctrl"),
      ("KEY_ALT", 0x12, "Alt"),
      ("KEY_SHIFT", 0x10, "Shift"),
      ("KEY_ENTER", 0x0D, "Enter"),
      ("KEY_ESC", 0x1B, "Esc"),
      ("KEY_TAB", 0x09, "Tab"),
      ("KEY_SPACE", 0x20, "Space"),
      ("KEY_BACKSPACE", 0x08, "Backspace"),
      ("KEY_UP", 0x26, "Up"),
      ("KEY_DOWN", 0x28, "Down"),
      ("KEY_LEFT", 0x25, "Left"),
      ("KEY_RIGHT", 0x27, "Right"),
      ("KEY_DELETE", 0x2E, "Delete"),
      ("KEY_INSERT", 0x2D, "Insert"),
      ("KEY_HOME", 0x24, "Home"),
      ("KEY_END", 0x23, "End"),
      ("KEY_PAGE_UP", 0x21, "Page Up"),
      ("KEY_PAGE_DOWN", 0x22, "Page Down"),
      ("KEY_CAPSLOCK", 0x14, "Caps Lock"),
    ]
  )
  for digit in "0123456789":
    entries.append((f"KEY_NUMPAD_{digit}", 0x60 + int(digit), f"Numpad {digit}"))
  return tuple(entries)


def _canonical_key_name(value: Any) -> str:
  if not isinstance(value, str) or not value:
    raise ValueError("key names must be non-empty strings")
  if value.startswith("KEY_"):
    return value
  if value.startswith("gui_key_"):
    return _legacy_gui_key_to_canonical(value)
  raise ValueError(f"unsupported key name: {value}")


def _legacy_gui_key_to_canonical(value: str) -> str:
  try:
    index = int(value.removeprefix("gui_key_"))
  except ValueError as exc:
    raise ValueError(f"unsupported GUI key name: {value}") from exc
  if 0 <= index <= 25:
    return f"KEY_{chr(ord('A') + index)}"
  if 26 <= index <= 35:
    return f"KEY_{index - 26}"
  if 36 <= index <= 47:
    return f"KEY_F{index - 35}"
  named = {
    48: "KEY_CTRL",
    49: "KEY_ALT",
    50: "KEY_SHIFT",
    51: "KEY_ENTER",
    52: "KEY_ESC",
    53: "KEY_TAB",
    54: "KEY_SPACE",
    55: "KEY_BACKSPACE",
    56: "KEY_UP",
    57: "KEY_DOWN",
    58: "KEY_LEFT",
    59: "KEY_RIGHT",
    60: "KEY_DELETE",
    61: "KEY_INSERT",
    62: "KEY_HOME",
    63: "KEY_END",
    64: "KEY_PAGE_UP",
    65: "KEY_PAGE_DOWN",
    66: "KEY_CAPSLOCK",
  }
  if index in named:
    return named[index]
  if 67 <= index <= 76:
    return f"KEY_NUMPAD_{index - 67}"
  raise ValueError(f"GUI key id out of canonical recording range: {index}")


def _canonical_mouse_button(value: Any) -> str:
  if not isinstance(value, str) or not value:
    raise ValueError("mouse button names must be non-empty strings")
  if value.startswith("MOUSE_"):
    if value not in _MOUSE_ORDER:
      raise ValueError(f"unsupported mouse button: {value}")
    return value
  mapping = {
    "left": "MOUSE_LEFT",
    "right": "MOUSE_RIGHT",
    "middle": "MOUSE_MIDDLE",
    "x1": "MOUSE_X1",
    "x2": "MOUSE_X2",
  }
  if value not in mapping:
    raise ValueError(f"unsupported mouse button: {value}")
  return mapping[value]


_MOUSE_ORDER = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")


def _mouse_button_sort_key(value: str) -> int:
  return _MOUSE_ORDER.index(value)


def _cursor_from_snapshot(
  snapshot: GuiInputSnapshot,
  *,
  frame_width: int,
  frame_height: int,
  recording_viewport: Mapping[str, Any] | None,
  reference_width: int,
  reference_height: int,
) -> dict[str, Any]:
  if recording_viewport is None:
    left = 0
    top = 0
    region_width = frame_width
    region_height = frame_height
  else:
    left = int(recording_viewport["left"])
    top = int(recording_viewport["top"])
    region_width = int(recording_viewport["width"])
    region_height = int(recording_viewport["height"])
  local_x = snapshot.cursor_x - left
  local_y = snapshot.cursor_y - top
  x = int(round(local_x * reference_width / region_width))
  y = int(round(local_y * reference_height / region_height))
  return {
    "mode": "absolute_pointer",
    "x": x,
    "y": y,
    "coordinate": RECORDING_CURSOR_COORDINATE,
    "reference_width": int(reference_width),
    "reference_height": int(reference_height),
  }


def _validate_rgb_frame(frame: np.ndarray) -> np.ndarray:
  array = np.asarray(frame)
  if array.ndim != 3 or array.shape[2] != 3:
    raise ValueError("recording frame must have shape H x W x 3")
  if array.dtype != np.uint8:
    raise ValueError("recording frame dtype must be uint8")
  return array


def _save_png(path: Path, frame: np.ndarray, *, compress_level: int) -> None:
  from PIL import Image

  image = Image.fromarray(frame, mode="RGB")
  image.save(path, format="PNG", compress_level=compress_level)


def _save_thumbnail_png(path: Path, frame: np.ndarray, *, max_side: int, compress_level: int) -> None:
  from PIL import Image

  image = Image.fromarray(frame, mode="RGB")
  image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
  image.save(path, format="PNG", compress_level=compress_level)


def _normalize_capture_region(value: Mapping[str, int] | None) -> dict[str, int] | None:
  if value is None:
    return None
  required = ("left", "top", "width", "height")
  region = {key: int(value[key]) for key in required}
  if region["width"] <= 0 or region["height"] <= 0:
    raise ValueError("capture region width and height must be positive")
  return region


def _normalize_recording_viewport(
  value: Mapping[str, Any] | None,
  *,
  fallback_width: int | None = None,
  fallback_height: int | None = None,
) -> dict[str, Any] | None:
  if value is None:
    if fallback_width is None or fallback_height is None:
      return None
    value = {"left": 0, "top": 0, "width": fallback_width, "height": fallback_height}
  region = _normalize_capture_region(value)
  if region is None:
    return None
  origin = str(value.get("origin", "top_left"))
  if origin != "top_left":
    raise ValueError("recording viewport origin must be top_left")
  return {
    **region,
    "resizable": bool(value.get("resizable", True)),
    "origin": origin,
  }


def _normalize_coordinate_space(value: Mapping[str, Any] | None) -> dict[str, Any]:
  if value is None:
    value = {}
  reference_width = value.get("reference_width", DEFAULT_COORDINATE_REFERENCE_WIDTH)
  reference_height = value.get("reference_height", DEFAULT_COORDINATE_REFERENCE_HEIGHT)
  if (
    isinstance(reference_width, bool)
    or not isinstance(reference_width, int)
    or reference_width <= 0
    or isinstance(reference_height, bool)
    or not isinstance(reference_height, int)
    or reference_height <= 0
  ):
    raise ValueError("coordinate reference width/height must be positive integers")
  name = str(value.get("name", RECORDING_CURSOR_COORDINATE))
  if name != RECORDING_CURSOR_COORDINATE:
    raise ValueError(f"coordinate_space.name must be {RECORDING_CURSOR_COORDINATE}")
  origin = str(value.get("origin", "top_left"))
  if origin != "top_left":
    raise ValueError("coordinate_space.origin must be top_left")
  unit = str(value.get("unit", "normalized_integer"))
  if unit != "normalized_integer":
    raise ValueError("coordinate_space.unit must be normalized_integer")
  return {
    "name": RECORDING_CURSOR_COORDINATE,
    "reference_width": int(reference_width),
    "reference_height": int(reference_height),
    "origin": origin,
    "unit": unit,
  }


def _step_to_dict(step: RecordingStep) -> dict[str, Any]:
  return {
    "step_index": step.step_index,
    "timestamp_ms": step.timestamp_ms,
    "dt_ms": step.dt_ms,
    "frame": {
      "path": step.frame.path,
      "width": step.frame.width,
      "height": step.frame.height,
      "format": step.frame.format,
    },
    "input_state": step.input_state,
    "assistant_intent": step.assistant_intent,
    "input_observation": step.input_observation,
  }


def _load_json_file(path: Path) -> dict[str, Any]:
  payload = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(payload, dict):
    raise ValueError(f"{path}: expected JSON object")
  return payload


def _validate_session_payload(payload: Mapping[str, Any]) -> None:
  if payload.get("schema") != RECORDING_SESSION_SCHEMA:
    raise ValueError("recording session schema mismatch")
  if payload.get("version") != RECORDING_SESSION_VERSION:
    raise ValueError("recording session version mismatch")
  if payload.get("steps_path") != DEFAULT_STEPS_NAME:
    raise ValueError("recording session steps_path must be steps.jsonl")


def _active_task(segments: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
  for segment in reversed(segments):
    if segment.get("status") == "active":
      return segment
  return None


def _next_id(prefix: str, records: Sequence[Mapping[str, Any]], field_name: str) -> str:
  return f"{prefix}_{len(records) + 1:06d}"


def _relative_posix(path: Path, root: Path) -> str:
  return path.relative_to(root).as_posix()


def _now_local() -> datetime:
  return datetime.now().astimezone()


def _default_session_id(created_at: str) -> str:
  compact = created_at.replace("-", "").replace(":", "").replace("+", "_").replace(".", "_")
  return compact
