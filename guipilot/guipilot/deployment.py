from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EVAL_REPORT_SCHEMA = "guipilot.gui_action_eval"
EVAL_REPORT_VERSION = 1


@dataclass(frozen=True, slots=True)
class EvalReportGateConfig:
  min_samples: int = 1
  min_token_exact_accuracy: float = 0.0
  min_control_exact_accuracy: float = 1.0
  expected_model: str | None = None
  expected_checkpoint: str | Path | None = None

  def validate(self) -> None:
    if self.min_samples < 0:
      raise ValueError("min_samples cannot be negative")
    _validate_accuracy(self.min_token_exact_accuracy, "min_token_exact_accuracy")
    _validate_accuracy(self.min_control_exact_accuracy, "min_control_exact_accuracy")


@dataclass(frozen=True, slots=True)
class EvalReportGateResult:
  passed: bool
  failures: tuple[str, ...]
  sample_count: int
  token_exact_accuracy: float
  control_exact_accuracy: float
  report_model: str | None
  report_checkpoint: str | None

  def to_json_dict(self) -> dict[str, Any]:
    return {
      "passed": self.passed,
      "failures": list(self.failures),
      "sample_count": self.sample_count,
      "token_exact_accuracy": self.token_exact_accuracy,
      "control_exact_accuracy": self.control_exact_accuracy,
      "report_model": self.report_model,
      "report_checkpoint": self.report_checkpoint,
    }


def build_eval_report_payload(
  *,
  model: str,
  checkpoint: str | Path | None,
  gui_action_jsonl: str | Path,
  model_call_count: int | None,
  report,
  gate_config: EvalReportGateConfig | None = None,
) -> dict[str, Any]:
  payload = {
    "schema": EVAL_REPORT_SCHEMA,
    "version": EVAL_REPORT_VERSION,
    "ok": True,
    "model": model,
    "checkpoint": str(checkpoint) if checkpoint is not None else None,
    "gui_action_jsonl": str(gui_action_jsonl),
    "model_call_count": model_call_count,
    **report.to_json_dict(),
  }
  config = gate_config or EvalReportGateConfig(min_control_exact_accuracy=0.0)
  gate = validate_eval_report_payload(payload, config=config)
  payload["gate"] = {
    "min_samples": config.min_samples,
    "min_token_exact_accuracy": config.min_token_exact_accuracy,
    "min_control_exact_accuracy": config.min_control_exact_accuracy,
    **gate.to_json_dict(),
  }
  return payload


def load_eval_report(path: str | Path) -> dict[str, Any]:
  with Path(path).open("r", encoding="utf-8") as handle:
    payload = json.load(handle)
  if not isinstance(payload, dict):
    raise ValueError("eval report must be a JSON object")
  return payload


def write_eval_report(path: str | Path, payload: dict[str, Any]) -> None:
  resolved = Path(path)
  resolved.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
  tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
  tmp_path.replace(resolved)


def validate_eval_report_file(path: str | Path, *, config: EvalReportGateConfig) -> EvalReportGateResult:
  return validate_eval_report_payload(load_eval_report(path), config=config)


def validate_eval_report_payload(payload: dict[str, Any], *, config: EvalReportGateConfig) -> EvalReportGateResult:
  config.validate()
  failures: list[str] = []
  if payload.get("ok") is not True:
    failures.append("eval report ok must be true")
  if payload.get("schema") not in (None, EVAL_REPORT_SCHEMA):
    failures.append(f"eval report schema must be {EVAL_REPORT_SCHEMA}")
  if payload.get("version") not in (None, EVAL_REPORT_VERSION):
    failures.append(f"eval report version must be {EVAL_REPORT_VERSION}")

  report_model = _optional_str(payload.get("model"))
  report_checkpoint = _optional_str(payload.get("checkpoint"))
  if config.expected_model is not None and report_model != config.expected_model:
    failures.append(f"eval report model {report_model!r} != expected {config.expected_model!r}")
  if config.expected_checkpoint is not None:
    if report_checkpoint is None:
      failures.append("eval report checkpoint is missing")
    elif _resolved_path(report_checkpoint) != _resolved_path(config.expected_checkpoint):
      failures.append(f"eval report checkpoint {report_checkpoint!r} does not match expected checkpoint")

  sample_count = _int_field(payload, "sample_count", failures)
  token_exact_accuracy = _float_field(payload, "token_exact_accuracy", failures)
  control_exact_accuracy = _float_field(payload, "control_exact_accuracy", failures)
  if sample_count < config.min_samples:
    failures.append(f"sample_count {sample_count} < required {config.min_samples}")
  if token_exact_accuracy < config.min_token_exact_accuracy:
    failures.append(
      f"token_exact_accuracy {token_exact_accuracy:.6f} < required {config.min_token_exact_accuracy:.6f}"
    )
  if control_exact_accuracy < config.min_control_exact_accuracy:
    failures.append(
      f"control_exact_accuracy {control_exact_accuracy:.6f} < required {config.min_control_exact_accuracy:.6f}"
    )
  return EvalReportGateResult(
    passed=not failures,
    failures=tuple(failures),
    sample_count=sample_count,
    token_exact_accuracy=token_exact_accuracy,
    control_exact_accuracy=control_exact_accuracy,
    report_model=report_model,
    report_checkpoint=report_checkpoint,
  )


def require_eval_report_gate(path: str | Path, *, config: EvalReportGateConfig) -> EvalReportGateResult:
  result = validate_eval_report_file(path, config=config)
  if not result.passed:
    raise RuntimeError("eval report gate failed: " + "; ".join(result.failures))
  return result


def _int_field(payload: dict[str, Any], field: str, failures: list[str]) -> int:
  value = payload.get(field, 0)
  if isinstance(value, bool) or not isinstance(value, int):
    failures.append(f"{field} must be an integer")
    return 0
  return int(value)


def _float_field(payload: dict[str, Any], field: str, failures: list[str]) -> float:
  value = payload.get(field, 0.0)
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    failures.append(f"{field} must be numeric")
    return 0.0
  return float(value)


def _optional_str(value) -> str | None:
  if value is None:
    return None
  return str(value)


def _resolved_path(path: str | Path) -> Path:
  return Path(path).expanduser().resolve()


def _validate_accuracy(value: float, name: str) -> None:
  if value < 0.0 or value > 1.0:
    raise ValueError(f"{name} must be in [0, 1]")
