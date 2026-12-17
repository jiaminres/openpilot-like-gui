from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any


# EVAL_REPORT_SCHEMA/VERSION 标识评估报告 JSON 格式。
EVAL_REPORT_SCHEMA = "guipilot.gui_action_eval"
EVAL_REPORT_VERSION = 1


@dataclass(frozen=True, slots=True)
class EvalReportGateConfig:
  # min_samples 是评估报告必须覆盖的最少样本数。
  min_samples: int = 1

  # min_token_exact_accuracy 是 token 序列完全匹配率下限。
  min_token_exact_accuracy: float = 0.0

  # min_control_exact_accuracy 是解码后控制计划完全匹配率下限。
  min_control_exact_accuracy: float = 1.0

  # expected_model/expected_checkpoint 用于部署前校验报告来源。
  expected_model: str | None = None
  expected_checkpoint: str | Path | None = None
  expected_input_protocol: str | None = None

  def validate(self) -> None:
    # min_samples 可以为 0，但不能为负。
    if self.min_samples < 0:
      raise ValueError("min_samples cannot be negative")

    # accuracy 阈值必须在 [0, 1]。
    _validate_accuracy(self.min_token_exact_accuracy, "min_token_exact_accuracy")
    _validate_accuracy(self.min_control_exact_accuracy, "min_control_exact_accuracy")


@dataclass(frozen=True, slots=True)
class EvalReportGateResult:
  # passed 表示 gate 是否通过。
  passed: bool

  # failures 保存所有失败原因，便于一次性报告。
  failures: tuple[str, ...]

  # 以下字段从评估报告中提取，供部署日志展示。
  sample_count: int
  token_exact_accuracy: float
  control_exact_accuracy: float
  report_model: str | None
  report_checkpoint: str | None

  def to_json_dict(self) -> dict[str, Any]:
    # 转为 JSON 可序列化 dict。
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
  # payload 是完整评估报告，report.to_json_dict() 提供样本级统计。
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

  # 未传 gate_config 时，默认不强制 control accuracy，便于普通评估输出。
  config = gate_config or EvalReportGateConfig(min_control_exact_accuracy=0.0)

  # 立刻运行 gate，把 gate 结果写回 payload。
  gate = validate_eval_report_payload(payload, config=config)
  payload["gate"] = {
    "min_samples": config.min_samples,
    "min_token_exact_accuracy": config.min_token_exact_accuracy,
    "min_control_exact_accuracy": config.min_control_exact_accuracy,
    **gate.to_json_dict(),
  }
  return payload


def load_eval_report(path: str | Path) -> dict[str, Any]:
  # 从磁盘加载评估报告 JSON。
  with Path(path).open("r", encoding="utf-8") as handle:
    payload = json.load(handle)

  # 顶层必须是 JSON object。
  if not isinstance(payload, dict):
    raise ValueError("eval report must be a JSON object")
  return payload


def write_eval_report(path: str | Path, payload: dict[str, Any]) -> None:
  # 写报告前确保父目录存在。
  resolved = Path(path)
  resolved.parent.mkdir(parents=True, exist_ok=True)

  # 使用临时文件 + replace，避免半写报告。
  tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
  tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
  tmp_path.replace(resolved)


def validate_eval_report_file(path: str | Path, *, config: EvalReportGateConfig) -> EvalReportGateResult:
  # 文件版本 gate：先加载再校验。
  return validate_eval_report_payload(load_eval_report(path), config=config)


def validate_eval_report_payload(payload: dict[str, Any], *, config: EvalReportGateConfig) -> EvalReportGateResult:
  # 校验 gate 配置本身。
  config.validate()
  failures: list[str] = []

  # ok/schema/version 是报告格式的基础约束。
  if payload.get("ok") is not True:
    failures.append("eval report ok must be true")
  if payload.get("schema") != EVAL_REPORT_SCHEMA:
    failures.append(f"eval report schema must be {EVAL_REPORT_SCHEMA}")
  if payload.get("version") != EVAL_REPORT_VERSION:
    failures.append(f"eval report version must be {EVAL_REPORT_VERSION}")
  if config.expected_input_protocol is not None and payload.get("input_protocol") != config.expected_input_protocol:
    failures.append(f"eval report input_protocol must be {config.expected_input_protocol}")

  # 提取报告中的模型和 checkpoint 字段。
  report_model = _optional_str(payload.get("model"))
  report_checkpoint = _optional_str(payload.get("checkpoint"))

  # 如果部署配置指定 expected_model，则必须完全一致。
  if config.expected_model is not None and report_model != config.expected_model:
    failures.append(f"eval report model {report_model!r} != expected {config.expected_model!r}")

  # expected_checkpoint 用 resolve 后路径比较，减少相对路径差异。
  if config.expected_checkpoint is not None:
    if report_checkpoint is None:
      failures.append("eval report checkpoint is missing")
    elif _resolved_path(report_checkpoint) != _resolved_path(config.expected_checkpoint):
      failures.append(f"eval report checkpoint {report_checkpoint!r} does not match expected checkpoint")

  # 提取数值字段；类型错误会写入 failures 并返回默认 0。
  sample_count = _int_field(payload, "sample_count", failures)
  token_exact_accuracy = _float_field(payload, "token_exact_accuracy", failures)
  control_exact_accuracy = _float_field(payload, "control_exact_accuracy", failures)

  for field, value in (
    ("token_exact_accuracy", token_exact_accuracy),
    ("control_exact_accuracy", control_exact_accuracy),
  ):
    if not isfinite(value):
      failures.append(f"{field} must be finite")
    elif value < 0.0 or value > 1.0:
      failures.append(f"{field} must be in [0, 1]")

  # 应用数量和准确率门槛。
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

  # 返回 gate 结果和提取出的报告关键字段。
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
  # 部署强制 gate：失败时抛 RuntimeError。
  result = validate_eval_report_file(path, config=config)
  if not result.passed:
    raise RuntimeError("eval report gate failed: " + "; ".join(result.failures))
  return result


def _int_field(payload: dict[str, Any], field: str, failures: list[str]) -> int:
  # 读取 int 字段，bool 显式拒绝。
  value = payload.get(field, 0)
  if isinstance(value, bool) or not isinstance(value, int):
    failures.append(f"{field} must be an integer")
    return 0
  return int(value)


def _float_field(payload: dict[str, Any], field: str, failures: list[str]) -> float:
  # 读取 numeric 字段，int/float 都接受，bool 显式拒绝。
  value = payload.get(field, 0.0)
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    failures.append(f"{field} must be numeric")
    return 0.0
  return float(value)


def _optional_str(value) -> str | None:
  # None 保持 None，其它值统一转 str。
  if value is None:
    return None
  return str(value)


def _resolved_path(path: str | Path) -> Path:
  # 路径比较前展开 user 并 resolve。
  return Path(path).expanduser().resolve()


def _validate_accuracy(value: float, name: str) -> None:
  # accuracy 必须落在闭区间 [0, 1]。
  if not isfinite(float(value)) or value < 0.0 or value > 1.0:
    raise ValueError(f"{name} must be in [0, 1]")
