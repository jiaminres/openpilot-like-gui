from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TRAINING_METRICS_JSONL_SCHEMA = "guipilot.training_metrics"
TRAINING_METRICS_JSONL_VERSION = 1
PROFILE_LAYER_STAGE_RE = re.compile(r"layer_\d+")


@dataclass(frozen=True, slots=True)
class TrainingMetricsRecord:
  run: str
  step: int
  loss: float
  metrics: dict[str, Any]

  def to_json_dict(self) -> dict[str, Any]:
    if self.step <= 0:
      raise ValueError("step must be positive")
    return {
      "schema": TRAINING_METRICS_JSONL_SCHEMA,
      "version": TRAINING_METRICS_JSONL_VERSION,
      "time_unix": time.time(),
      "run": self.run,
      "step": self.step,
      "loss": float(self.loss),
      "metrics": _jsonable(self.metrics),
    }


class TrainingMetricsJsonlWriter:
  def __init__(self, path: str | Path, *, append: bool = True) -> None:
    self.path = Path(path)
    self.append = append
    self._handle = None

  def __enter__(self) -> "TrainingMetricsJsonlWriter":
    self.path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if self.append else "w"
    self._handle = self.path.open(mode, encoding="utf-8")
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()

  def write(self, record: TrainingMetricsRecord) -> None:
    if self._handle is None:
      raise RuntimeError("TrainingMetricsJsonlWriter is not open")
    self._handle.write(json.dumps(record.to_json_dict(), sort_keys=True) + "\n")
    self._handle.flush()

  def close(self) -> None:
    if self._handle is not None:
      self._handle.close()
      self._handle = None


def load_training_metrics_jsonl(path: str | Path) -> tuple[dict[str, Any], ...]:
  records: list[dict[str, Any]] = []
  with Path(path).open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line:
        continue
      try:
        payload = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line_number}: invalid metrics JSONL") from exc
      _validate_metrics_payload(payload, path=Path(path), line_number=line_number)
      records.append(payload)
  return tuple(records)


def summarize_training_metrics_bottlenecks(
  records: tuple[dict[str, Any], ...] | list[dict[str, Any]],
  *,
  top_n: int = 10,
) -> dict[str, Any]:
  """Summarize measured step/profile bottlenecks from training metrics JSONL.

  The summary intentionally separates model-reported step_seconds from adjacent
  metrics write intervals. The latter is not a perfect profiler, but it is the
  best GUI-observable wall-clock signal when debug profile was not enabled.
  """

  if top_n <= 0:
    raise ValueError("top_n must be positive")
  ordered = tuple(records)
  if not ordered:
    return {
      "record_count": 0,
      "step_count": 0,
      "stage_top": (),
      "stage_group_top": (),
      "notes": ("no_metrics_records",),
    }

  steps = [_optional_int(record.get("step")) for record in ordered]
  losses = [_optional_float(record.get("loss")) for record in ordered]
  metrics_values = [record.get("metrics", {}) if isinstance(record.get("metrics"), dict) else {} for record in ordered]
  step_seconds = [_optional_float(metrics.get("step_seconds")) for metrics in metrics_values]
  train_step_seconds = [_optional_float(metrics.get("train_step_seconds")) for metrics in metrics_values]
  time_values = [_optional_float(record.get("time_unix")) for record in ordered]
  wall_intervals = [
    later - earlier
    for earlier, later in zip(time_values, time_values[1:], strict=False)
    if earlier is not None and later is not None and later >= earlier
  ]
  paired_overheads = [
    interval - float(step)
    for interval, step in zip(wall_intervals, step_seconds[1:], strict=False)
    if step is not None
  ]

  stage_values: dict[str, list[float]] = {}
  stage_group_values: dict[str, list[float]] = {}
  profile_record_count = 0
  for metrics in metrics_values:
    profile = metrics.get("profile", {})
    stage_seconds = profile.get("stage_seconds", {}) if isinstance(profile, dict) else {}
    if not isinstance(stage_seconds, dict) or not stage_seconds:
      continue
    profile_record_count += 1
    for name, value in stage_seconds.items():
      numeric = _optional_float(value)
      if numeric is None:
        continue
      stage_values.setdefault(str(name), []).append(numeric)
      group_name = profile_stage_group_name(str(name))
      stage_group_values.setdefault(group_name, []).append(numeric)

  stage_top = _rank_stage_values(stage_values, top_n=top_n)
  stage_group_top = _rank_stage_values(stage_group_values, top_n=top_n)

  notes: list[str] = []
  if profile_record_count == 0:
    notes.append("no_profile_stage_seconds")
  if wall_intervals and _mean(_compact_float_values(paired_overheads)) > 5.0:
    notes.append("wall_record_interval_exceeds_reported_step_seconds")

  compact_steps = [step for step in steps if step is not None]
  compact_losses = [loss for loss in losses if loss is not None]
  return {
    "record_count": len(ordered),
    "step_count": len(compact_steps),
    "first_step": compact_steps[0] if compact_steps else None,
    "last_step": compact_steps[-1] if compact_steps else None,
    "loss_first": compact_losses[0] if compact_losses else None,
    "loss_last": compact_losses[-1] if compact_losses else None,
    "loss_delta": (compact_losses[-1] - compact_losses[0]) if len(compact_losses) >= 2 else None,
    "step_seconds": _numeric_summary(step_seconds),
    "train_step_seconds": _numeric_summary(train_step_seconds),
    "wall_record_interval_seconds": _numeric_summary(wall_intervals),
    "wall_minus_reported_step_seconds": _numeric_summary(paired_overheads),
    "profile_record_count": profile_record_count,
    "stage_top": stage_top,
    "stage_group_top": stage_group_top,
    "notes": tuple(notes),
  }


def format_training_metrics_bottleneck_summary(summary: dict[str, Any]) -> str:
  lines = [
    f"records={summary.get('record_count', 0)} steps={summary.get('first_step')}..{summary.get('last_step')}",
    (
      "loss="
      f"{_format_float(summary.get('loss_first'))}->{_format_float(summary.get('loss_last'))} "
      f"delta={_format_float(summary.get('loss_delta'))}"
    ),
    f"step_seconds={_format_numeric_summary(summary.get('step_seconds'))}",
    f"train_step_seconds={_format_numeric_summary(summary.get('train_step_seconds'))}",
    f"wall_record_interval_seconds={_format_numeric_summary(summary.get('wall_record_interval_seconds'))}",
    f"wall_minus_reported_step_seconds={_format_numeric_summary(summary.get('wall_minus_reported_step_seconds'))}",
    f"profile_records={summary.get('profile_record_count', 0)}",
  ]
  stage_top = summary.get("stage_top", ())
  stage_group_top = summary.get("stage_group_top", ())
  if stage_group_top:
    lines.append("stage_group_top:")
    for item in stage_group_top:
      lines.append(
        "  "
        f"{item['name']}: total={item['total_seconds']:.3f}s "
        f"mean={item['mean_seconds']:.3f}s max={item['max_seconds']:.3f}s count={item['count']}"
      )
  if stage_top:
    lines.append("stage_top:")
    for item in stage_top:
      lines.append(
        "  "
        f"{item['name']}: total={item['total_seconds']:.3f}s "
        f"mean={item['mean_seconds']:.3f}s max={item['max_seconds']:.3f}s count={item['count']}"
      )
  notes = summary.get("notes", ())
  if notes:
    lines.append(f"notes={','.join(str(note) for note in notes)}")
  return "\n".join(lines)


def profile_stage_group_name(stage_name: str) -> str:
  """Return a stable grouped name for profile stages.

  Detailed layer profile contains layer_N tokens. For bottleneck attribution we
  want layer-index aggregation without erasing the operation type that follows.
  """

  return PROFILE_LAYER_STAGE_RE.sub("layer.*", str(stage_name))


def _rank_stage_values(stage_values: dict[str, list[float]], *, top_n: int) -> tuple[dict[str, Any], ...]:
  return tuple(
    {
      "name": name,
      "count": len(values),
      "total_seconds": sum(values),
      "mean_seconds": _mean(values),
      "max_seconds": max(values),
    }
    for name, values in sorted(
      stage_values.items(),
      key=lambda item: (sum(item[1]), _mean(item[1])),
      reverse=True,
    )[:top_n]
  )


def _validate_metrics_payload(payload: Any, *, path: Path, line_number: int) -> None:
  if not isinstance(payload, dict):
    raise ValueError(f"{path}:{line_number}: metrics record must be an object")
  if payload.get("schema") != TRAINING_METRICS_JSONL_SCHEMA:
    raise ValueError(f"{path}:{line_number}: unsupported metrics schema")
  if int(payload.get("version", -1)) != TRAINING_METRICS_JSONL_VERSION:
    raise ValueError(f"{path}:{line_number}: unsupported metrics version")
  if int(payload.get("step", 0)) <= 0:
    raise ValueError(f"{path}:{line_number}: metrics step must be positive")
  if "loss" not in payload:
    raise ValueError(f"{path}:{line_number}: metrics record missing loss")
  if not isinstance(payload.get("metrics"), dict):
    raise ValueError(f"{path}:{line_number}: metrics field must be an object")


def _optional_float(value: Any) -> float | None:
  if value is None or value == "":
    return None
  try:
    return float(value)
  except (TypeError, ValueError):
    return None


def _optional_int(value: Any) -> int | None:
  if value is None or value == "":
    return None
  try:
    return int(value)
  except (TypeError, ValueError):
    return None


def _compact_float_values(values: list[float | None] | tuple[float | None, ...]) -> list[float]:
  return [float(value) for value in values if value is not None]


def _numeric_summary(values: list[float | None] | tuple[float | None, ...]) -> dict[str, Any]:
  compact = _compact_float_values(values)
  if not compact:
    return {"count": 0}
  return {
    "count": len(compact),
    "mean": _mean(compact),
    "median": float(statistics.median(compact)),
    "min": min(compact),
    "max": max(compact),
  }


def _mean(values: list[float] | tuple[float, ...]) -> float:
  if not values:
    return 0.0
  return float(sum(values) / len(values))


def _format_float(value: Any) -> str:
  numeric = _optional_float(value)
  if numeric is None:
    return "-"
  return f"{numeric:.6g}"


def _format_numeric_summary(value: Any) -> str:
  if not isinstance(value, dict) or int(value.get("count", 0) or 0) <= 0:
    return "count=0"
  return (
    f"count={int(value['count'])} "
    f"mean={float(value['mean']):.3f}s "
    f"median={float(value['median']):.3f}s "
    f"min={float(value['min']):.3f}s "
    f"max={float(value['max']):.3f}s"
  )


def _jsonable(value: Any) -> Any:
  if isinstance(value, dict):
    return {str(key): _jsonable(item) for key, item in value.items()}
  if isinstance(value, tuple):
    return [_jsonable(item) for item in value]
  if isinstance(value, list):
    return [_jsonable(item) for item in value]
  if isinstance(value, Path):
    return str(value)
  return value
