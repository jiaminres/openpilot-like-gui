from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.capture import (  # noqa: E402
  GuiInputSnapshot,
  PillowScreenSource,
  RecordingSessionWriter,
  ScreenCaptureRegion,
  WindowsInputStatePoller,
  WindowsRawInputStatePoller,
  iter_recording_steps,
  load_recording_session,
)


class FrameSource(Protocol):
  def frame(self, *args) -> np.ndarray:
    ...


class InputPoller(Protocol):
  def snapshot(self, *, timestamp_s: float | None = None) -> GuiInputSnapshot:
    ...


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Record a production GUI trajectory session")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--max-steps", type=int, default=None)
  parser.add_argument("--samples", type=int, dest="max_steps")
  parser.add_argument("--interval-ms", type=int, default=130)
  parser.add_argument("--input-poll-ms", type=int, default=5)
  parser.add_argument("--control-file", type=Path, default=None)
  parser.add_argument("--viewport-left", type=int, dest="left")
  parser.add_argument("--viewport-top", type=int, dest="top")
  parser.add_argument("--viewport-width", type=int, dest="capture_width")
  parser.add_argument("--viewport-height", type=int, dest="capture_height")
  parser.add_argument("--coordinate-reference-width", type=int, default=1500)
  parser.add_argument("--coordinate-reference-height", type=int, default=1500)
  parser.add_argument("--png-compression-level", type=int, default=0)
  parser.add_argument("--title", default="")
  parser.add_argument("--description", default="")
  parser.add_argument("--task", default="")
  parser.add_argument("--task-status", choices=("achieved", "failed", "aborted", "invalid"), default="achieved")
  parser.add_argument("--overwrite", action="store_true")
  parser.add_argument("--json", action="store_true", dest="json_output")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  payload = run_recording_session(args)

  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI recording session")
    print(f"session_json={payload['session_json']}")
    print(f"steps_jsonl={payload['steps_jsonl']}")
    print(f"step_count={payload['step_count']}")
    print(f"frame_count={payload['frame_count']}")
    print(f"thumbnail_count={payload['thumbnail_count']}")
    print(f"dt_max_ms={payload['recording_metrics']['dt_max_ms']}")
    print("record_session=ok")
  return 0


def run_recording_session(
  args: argparse.Namespace,
  *,
  frame_source: FrameSource | None = None,
  input_poller: InputPoller | None = None,
  realtime: bool = True,
) -> dict[str, object]:
  _validate_args(args)
  region = _region_from_args(args)
  capture_region = None if region is None else {"left": region.left, "top": region.top, "width": region.width, "height": region.height}
  source = frame_source or PillowScreenSource(region=region)
  poller = input_poller or _default_input_poller()
  metrics = RecordingLoopMetrics()
  _clear_control_file(args.control_file)

  writer_capture_width = None if region is None else region.width
  writer_capture_height = None if region is None else region.height
  with RecordingSessionWriter(
    args.output_dir,
    title=args.title,
    description=args.description,
    interval_ms=args.interval_ms,
    source="screen",
    capture_width=writer_capture_width,
    capture_height=writer_capture_height,
    capture_region=capture_region,
    recording_viewport=capture_region,
    coordinate_reference_width=args.coordinate_reference_width,
    coordinate_reference_height=args.coordinate_reference_height,
    thumbnail_enabled=False,
    png_compression_level=int(getattr(args, "png_compression_level", 0)),
    overwrite=args.overwrite,
  ) as writer:
    if args.task:
      writer.start_task(args.task)
    async_writer = AsyncRecordingStepWriter(writer)
    async_writer.start()

    session_offset_ms = 0 if writer.last_timestamp_ms is None else writer.last_timestamp_ms + int(args.interval_ms)
    pending_snapshot = _initial_snapshot(poller, realtime=realtime)
    pending_observation = {
      "strategy": "initial_snapshot",
      "timestamp_ms": session_offset_ms,
      "changed": False,
    }
    start_perf = time.perf_counter()
    next_frame_perf = start_perf
    paused_effective_ms = 0
    run_step_index = 0
    enqueued_step_count = writer.step_count

    try:
      while args.max_steps is None or run_step_index < args.max_steps:
        if realtime:
          _sleep_until(next_frame_perf)
        frame_start_perf = time.perf_counter()
        run_timestamp_ms = _run_timestamp_ms(
          run_step_index=run_step_index,
          frame_start_perf=frame_start_perf,
          start_perf=start_perf,
          paused_effective_ms=paused_effective_ms,
          interval_ms=args.interval_ms,
          realtime=realtime,
        )
        timestamp_ms = session_offset_ms + run_timestamp_ms
        frame = _source_frame(source, run_step_index)
        frame_captured_perf = time.perf_counter()

        next_snapshot, next_observation, control_action = _sample_or_poll_next_input_state(
          poller,
          baseline=pending_snapshot,
          args=args,
          frame_step=run_step_index,
          frame_timestamp_ms=timestamp_ms,
          frame_start_perf=frame_start_perf,
          realtime=realtime,
        )

        async_writer.write_step(
          frame=frame,
          input_snapshot=pending_snapshot,
          timestamp_ms=timestamp_ms,
          input_observation=pending_observation,
        )
        enqueued_step_count += 1
        queued_perf = time.perf_counter()
        metrics.observe(
          frame_capture_ms=int(round((frame_captured_perf - frame_start_perf) * 1000.0)),
          write_delay_ms=int(round((queued_perf - frame_captured_perf) * 1000.0)),
        )

        if control_action == "finish":
          metrics.observe_control_event("finish", step_index=enqueued_step_count - 1, timestamp_ms=timestamp_ms)
          break
        if control_action == "pause":
          async_writer.flush()
          metrics.observe_control_event("pause", step_index=enqueued_step_count - 1, timestamp_ms=timestamp_ms)
          resume_snapshot, finish_requested, pause_duration_ms = _pause_until_resume_or_finish(
            writer,
            poller,
            args=args,
          )
          paused_effective_ms += pause_duration_ms
          if finish_requested:
            metrics.observe_control_event(
              "finish_after_pause",
              step_index=enqueued_step_count - 1,
              timestamp_ms=session_offset_ms
              + max(0, int(round((time.perf_counter() - start_perf) * 1000.0)) - paused_effective_ms),
            )
            break
          pending_snapshot = resume_snapshot
          pending_observation = {
            "strategy": "resume_snapshot",
            "timestamp_ms": session_offset_ms
            + max(0, int(round((time.perf_counter() - start_perf) * 1000.0)) - paused_effective_ms),
            "changed": False,
          }
          next_frame_perf = time.perf_counter()
          run_step_index += 1
          continue

        pending_snapshot = next_snapshot
        pending_observation = next_observation
        if realtime:
          next_frame_perf = frame_start_perf + args.interval_ms / 1000.0
          _sleep_until(next_frame_perf)
        run_step_index += 1
    finally:
      async_writer.close()

    if args.task:
      writer.finish_task(status=args.task_status)

  session = load_recording_session(args.output_dir)
  steps = tuple(iter_recording_steps(args.output_dir))
  return {
    "ok": True,
    "output_dir": str(args.output_dir),
    "session_json": str(args.output_dir / "session.json"),
    "steps_jsonl": str(args.output_dir / session["steps_path"]),
    "source": "screen",
    "input": "windows",
    "step_count": len(steps),
    "frame_count": len(list((args.output_dir / "frames").glob("frame_*.png"))),
    "thumbnail_count": len(list((args.output_dir / "thumbnails").glob("frame_*.png"))),
    "task_segments": session["task_segments"],
    "intent_segments": session["intent_segments"],
    "first_step": None if not steps else steps[0],
    "last_step": None if not steps else steps[-1],
    "recording_metrics": _recording_metrics_payload(steps, metrics),
  }


class RecordingLoopMetrics:
  def __init__(self) -> None:
    self.frame_capture_ms: list[int] = []
    self.write_delay_ms: list[int] = []
    self.control_events: list[dict[str, int | str]] = []

  def observe(self, *, frame_capture_ms: int, write_delay_ms: int) -> None:
    self.frame_capture_ms.append(int(frame_capture_ms))
    self.write_delay_ms.append(int(write_delay_ms))

  def observe_control_event(self, event_type: str, *, step_index: int, timestamp_ms: int) -> None:
    self.control_events.append(
      {
        "type": str(event_type),
        "step_index": int(step_index),
        "timestamp_ms": int(timestamp_ms),
      }
    )


class AsyncRecordingStepWriter:
  _STOP = object()

  def __init__(self, writer: RecordingSessionWriter, *, max_queue_size: int = 32) -> None:
    self.writer = writer
    self.queue: queue.Queue[dict[str, object] | object] = queue.Queue(maxsize=max_queue_size)
    self.thread = threading.Thread(target=self._run, name="recording-step-writer", daemon=True)
    self.error: BaseException | None = None
    self.started = False
    self.closed = False

  def start(self) -> None:
    if self.started:
      return
    self.started = True
    self.thread.start()

  def write_step(
    self,
    *,
    frame: np.ndarray,
    input_snapshot: GuiInputSnapshot,
    timestamp_ms: int,
    input_observation: dict[str, object],
  ) -> None:
    self._raise_if_failed()
    self.queue.put(
      {
        "frame": frame,
        "input_snapshot": input_snapshot,
        "timestamp_ms": int(timestamp_ms),
        "input_observation": dict(input_observation),
      }
    )
    self._raise_if_failed()

  def flush(self) -> None:
    self.queue.join()
    self._raise_if_failed()

  def close(self) -> None:
    if self.closed:
      self._raise_if_failed()
      return
    self.closed = True
    if self.started:
      self.queue.put(self._STOP)
      self.queue.join()
      self.thread.join()
    self._raise_if_failed()

  def _run(self) -> None:
    while True:
      item = self.queue.get()
      try:
        if item is self._STOP:
          return
        payload = item
        if not isinstance(payload, dict):
          raise TypeError("invalid async recording payload")
        self.writer.write_step(
          payload["frame"],
          input_snapshot=payload["input_snapshot"],
          timestamp_ms=int(payload["timestamp_ms"]),
          input_observation=payload["input_observation"],
        )
      except BaseException as exc:
        self.error = exc
      finally:
        self.queue.task_done()

  def _raise_if_failed(self) -> None:
    if self.error is not None:
      raise RuntimeError("background recording writer failed") from self.error


def _source_frame(source: FrameSource, step_index: int) -> np.ndarray:
  try:
    return source.frame(step_index)
  except TypeError:
    return source.frame()


def _region_from_args(args: argparse.Namespace) -> ScreenCaptureRegion | None:
  if args.left is None:
    return None
  return ScreenCaptureRegion(args.left, args.top, args.capture_width, args.capture_height)


def _validate_args(args: argparse.Namespace) -> None:
  if args.max_steps is not None and args.max_steps <= 0:
    raise ValueError("max steps must be positive")
  if args.interval_ms <= 0:
    raise ValueError("interval-ms must be positive")
  if args.input_poll_ms <= 0:
    raise ValueError("input-poll-ms must be positive")
  if args.coordinate_reference_width <= 0 or args.coordinate_reference_height <= 0:
    raise ValueError("coordinate reference width/height must be positive")
  png_compression_level = int(getattr(args, "png_compression_level", 0))
  if png_compression_level < 0 or png_compression_level > 9:
    raise ValueError("png-compression-level must be in [0, 9]")
  region_values = [args.left, args.top, args.capture_width, args.capture_height]
  if any(value is not None for value in region_values) and any(value is None for value in region_values):
    raise ValueError("viewport-left, viewport-top, viewport-width, and viewport-height must be provided together")
  if args.capture_width is not None and (args.capture_width <= 0 or args.capture_height <= 0):
    raise ValueError("viewport width/height must be positive")


def _initial_snapshot(poller: InputPoller, *, realtime: bool) -> GuiInputSnapshot:
  return poller.snapshot() if realtime else poller.snapshot(timestamp_s=0.0)


def _sample_or_poll_next_input_state(
  poller: InputPoller,
  *,
  baseline: GuiInputSnapshot,
  args: argparse.Namespace,
  frame_step: int,
  frame_timestamp_ms: int,
  frame_start_perf: float,
  realtime: bool,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
  if not realtime:
    snapshot = poller.snapshot(timestamp_s=(frame_step + 1) * args.interval_ms / 1000.0)
    changed = _snapshots_differ(baseline, snapshot)
    return snapshot, {
      "strategy": "first_change_after_frame" if changed else "timeout_after_frame",
      "source_step": frame_step,
      "timestamp_ms": frame_timestamp_ms + int(args.interval_ms),
      "latency_ms": int(args.interval_ms),
      "changed": changed,
      "poll_interval_ms": int(args.input_poll_ms),
    }, None
  return _sample_next_input_state(
    poller,
    baseline=baseline,
    args=args,
    frame_step=frame_step,
    frame_timestamp_ms=frame_timestamp_ms,
    frame_start_perf=frame_start_perf,
  )


def _sample_next_input_state(
  poller: InputPoller,
  *,
  baseline: GuiInputSnapshot,
  args: argparse.Namespace,
  frame_step: int,
  frame_timestamp_ms: int,
  frame_start_perf: float,
) -> tuple[GuiInputSnapshot, dict[str, object], str | None]:
  deadline = frame_start_perf + int(args.interval_ms) / 1000.0
  last_snapshot = baseline
  while True:
    now = time.perf_counter()
    if now >= deadline:
      break
    time.sleep(min(args.input_poll_ms / 1000.0, max(0.0, deadline - now)))
    file_control = _consume_control_file_command(getattr(args, "control_file", None), allowed={"finish", "pause"})
    if file_control is not None:
      latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))
      return baseline, {
        "strategy": f"control_{file_control}_after_frame",
        "source_step": frame_step,
        "timestamp_ms": frame_timestamp_ms + latency_ms,
        "latency_ms": latency_ms,
        "changed": False,
        "poll_interval_ms": int(args.input_poll_ms),
      }, file_control
    snapshot = poller.snapshot()
    last_snapshot = snapshot
    latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))
    if _snapshot_has_non_cursor_input_change(baseline, snapshot):
      return snapshot, {
        "strategy": "first_change_after_frame",
        "source_step": frame_step,
        "timestamp_ms": frame_timestamp_ms + latency_ms,
        "latency_ms": latency_ms,
        "changed": True,
        "poll_interval_ms": int(args.input_poll_ms),
      }, None
  latency_ms = max(0, int(round((time.perf_counter() - frame_start_perf) * 1000.0)))
  return last_snapshot, {
    "strategy": "timeout_after_frame",
    "source_step": frame_step,
    "timestamp_ms": frame_timestamp_ms + latency_ms,
    "latency_ms": latency_ms,
    "changed": _snapshots_differ(baseline, last_snapshot),
    "poll_interval_ms": int(args.input_poll_ms),
  }, None


def _pause_until_resume_or_finish(
  writer: RecordingSessionWriter,
  poller: InputPoller,
  *,
  args: argparse.Namespace,
) -> tuple[GuiInputSnapshot, bool, int]:
  writer.pause()
  try:
    last_snapshot = poller.snapshot()
    while True:
      time.sleep(args.input_poll_ms / 1000.0)
      last_snapshot = poller.snapshot()
      file_control = _consume_control_file_command(getattr(args, "control_file", None), allowed={"resume", "finish"})
      if file_control == "finish":
        pause = writer.resume()
        return last_snapshot, True, int(0 if pause is None else pause["duration_ms"])
      if file_control == "resume":
        pause = writer.resume()
        return last_snapshot, False, int(0 if pause is None else pause["duration_ms"])
  except BaseException:
    writer.resume()
    raise


def _snapshots_differ(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
  return (
    first.cursor_x != second.cursor_x
    or first.cursor_y != second.cursor_y
    or set(first.keys_down) != set(second.keys_down)
    or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
    or int(getattr(first, "wheel_delta_x", 0)) != int(getattr(second, "wheel_delta_x", 0))
    or int(getattr(first, "wheel_delta_y", 0)) != int(getattr(second, "wheel_delta_y", 0))
  )


def _snapshot_has_non_cursor_input_change(first: GuiInputSnapshot, second: GuiInputSnapshot) -> bool:
  return (
    set(first.keys_down) != set(second.keys_down)
    or set(first.mouse_buttons_down) != set(second.mouse_buttons_down)
    or int(getattr(first, "wheel_delta_x", 0)) != int(getattr(second, "wheel_delta_x", 0))
    or int(getattr(first, "wheel_delta_y", 0)) != int(getattr(second, "wheel_delta_y", 0))
  )


def _default_input_poller() -> InputPoller:
  if sys.platform == "win32":
    try:
      return WindowsRawInputStatePoller()
    except Exception:
      return WindowsInputStatePoller()
  return WindowsInputStatePoller()


def _run_timestamp_ms(
  *,
  run_step_index: int,
  frame_start_perf: float,
  start_perf: float,
  paused_effective_ms: int,
  interval_ms: int,
  realtime: bool,
) -> int:
  if not realtime:
    return run_step_index * int(interval_ms)
  return max(0, int(round((frame_start_perf - start_perf) * 1000.0)) - int(paused_effective_ms))


def _sleep_until(target_perf: float) -> None:
  while True:
    remaining = target_perf - time.perf_counter()
    if remaining <= 0:
      return
    time.sleep(min(remaining, 0.02))


def _recording_metrics_payload(steps: tuple[dict[str, object], ...], metrics: RecordingLoopMetrics) -> dict[str, object]:
  dts = [int(step["dt_ms"]) for step in steps]
  return {
    "dt_min_ms": min(dts) if dts else None,
    "dt_max_ms": max(dts) if dts else None,
    "dt_avg_ms": None if not dts else round(sum(dts) / len(dts), 3),
    "frame_capture_max_ms": max(metrics.frame_capture_ms) if metrics.frame_capture_ms else None,
    "write_delay_max_ms": max(metrics.write_delay_ms) if metrics.write_delay_ms else None,
    "control_events": metrics.control_events,
  }


def _clear_control_file(path: Path | None) -> None:
  if path is None:
    return
  try:
    path.unlink()
  except FileNotFoundError:
    return


def _consume_control_file_command(path: Path | None, *, allowed: set[str]) -> str | None:
  if path is None or not path.exists():
    return None
  try:
    raw = path.read_text(encoding="utf-8").strip()
  except OSError:
    return None
  try:
    path.unlink()
  except OSError:
    pass
  if not raw:
    return None
  try:
    payload = json.loads(raw)
    command = payload.get("command", "")
  except json.JSONDecodeError:
    command = raw
  command = str(command).strip().lower()
  if command not in allowed:
    return None
  return command


if __name__ == "__main__":
  raise SystemExit(main())
