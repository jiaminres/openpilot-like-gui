import json

import pytest

from guipilot.deployment import (
  EVAL_REPORT_SCHEMA,
  EvalReportGateConfig,
  build_eval_report_payload,
  require_eval_report_gate,
  validate_eval_report_payload,
  write_eval_report,
)


def test_eval_report_gate_passes_matching_report(tmp_path):
  checkpoint = tmp_path / "checkpoint.pt"
  checkpoint.write_bytes(b"fake")
  payload = _payload(checkpoint=checkpoint, control_exact_accuracy=1.0)

  result = validate_eval_report_payload(
    payload,
    config=EvalReportGateConfig(
      min_samples=1,
      min_control_exact_accuracy=1.0,
      expected_model="gui-vla",
      expected_checkpoint=checkpoint,
    ),
  )

  assert result.passed is True
  assert result.failures == ()


def test_eval_report_gate_rejects_low_accuracy_and_wrong_checkpoint(tmp_path):
  expected = tmp_path / "expected.pt"
  actual = tmp_path / "actual.pt"
  expected.write_bytes(b"expected")
  actual.write_bytes(b"actual")
  payload = _payload(checkpoint=actual, sample_count=1, control_exact_accuracy=0.25)

  result = validate_eval_report_payload(
    payload,
    config=EvalReportGateConfig(
      min_samples=2,
      min_control_exact_accuracy=1.0,
      expected_model="gui-vla",
      expected_checkpoint=expected,
    ),
  )

  assert result.passed is False
  assert any("sample_count 1 < required 2" in failure for failure in result.failures)
  assert any("control_exact_accuracy 0.250000 < required 1.000000" in failure for failure in result.failures)
  assert any("does not match expected checkpoint" in failure for failure in result.failures)


def test_require_eval_report_gate_raises_on_failure(tmp_path):
  report_path = tmp_path / "eval.json"
  write_eval_report(report_path, _payload(control_exact_accuracy=0.0))

  with pytest.raises(RuntimeError, match="eval report gate failed"):
    require_eval_report_gate(report_path, config=EvalReportGateConfig(min_control_exact_accuracy=1.0))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_eval_report_gate_rejects_nonfinite_or_out_of_range_accuracy(value):
  payload = _payload(control_exact_accuracy=value)
  payload["token_exact_accuracy"] = value

  result = validate_eval_report_payload(
    payload,
    config=EvalReportGateConfig(min_control_exact_accuracy=0.0),
  )

  assert result.passed is False


def test_build_eval_report_payload_adds_schema_and_gate():
  class Report:
    def to_json_dict(self):
      return {
        "sample_count": 1,
        "token_exact_count": 1,
        "control_exact_count": 1,
        "token_exact_accuracy": 1.0,
        "control_exact_accuracy": 1.0,
        "samples": [],
      }

  payload = build_eval_report_payload(
    model="gui-vla",
    checkpoint="checkpoint.pt",
    gui_action_jsonl="actions.jsonl",
    model_call_count=3,
    report=Report(),
    gate_config=EvalReportGateConfig(min_control_exact_accuracy=1.0),
  )

  assert payload["schema"] == EVAL_REPORT_SCHEMA
  assert payload["gate"]["passed"] is True


def test_write_eval_report_writes_json_atomically(tmp_path):
  report_path = tmp_path / "nested" / "eval.json"

  write_eval_report(report_path, _payload())

  assert json.loads(report_path.read_text(encoding="utf-8"))["ok"] is True


def _payload(*, checkpoint="checkpoint.pt", sample_count=1, control_exact_accuracy=1.0):
  return {
    "schema": EVAL_REPORT_SCHEMA,
    "version": 1,
    "ok": True,
    "model": "gui-vla",
    "checkpoint": str(checkpoint),
    "sample_count": sample_count,
    "token_exact_accuracy": 1.0,
    "control_exact_accuracy": control_exact_accuracy,
  }
