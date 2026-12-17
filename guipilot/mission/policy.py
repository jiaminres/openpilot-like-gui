"""Shared launch checks for the task runner. Never run window artifacts as legacy tags."""
from __future__ import annotations

import json
from pathlib import Path

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.deployment import EvalReportGateConfig, validate_eval_report_payload
from guipilot.sample_contract import saved_prediction_window_ms, validate_sample_contract

MAX_SECONDS = 7200
MAX_OBSERVATIONS = 50000
STOP_HOTKEY = "F10"


def window_metadata(path: Path):
    def read(name):
        file = path / name
        data = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
        if not isinstance(data, dict):
            raise ValueError("训练产物配置格式错误")
        return data

    config = read("config.json")
    manifest = read("guipilot_production_manifest.json")
    window = saved_prediction_window_ms(config, manifest)
    if window is None:
        return None
    metadata = config.get("guipilot_training", {})
    state = manifest.get("training_state", {})
    if (not isinstance(state, dict) or not isinstance(metadata, dict)
            or manifest.get("full_weight_coverage") is not True
            or not state.get("sample_contract") or not metadata.get("sample_contract")
            or metadata.get("action_representation") != NATIVE_TEXT_V1
            or state.get("action_representation") != NATIVE_TEXT_V1):
        raise ValueError("预测窗口执行需要完整的原生文本训练产物及双份一致的采样配置")
    from guipilot.action_protocol import build_window_action_protocol
    from guipilot.training.production_checkpoint import load_checkpoint_action_protocol
    protocol = load_checkpoint_action_protocol(path)
    if protocol is None or protocol.to_dict() != build_window_action_protocol(window).to_dict():
        raise ValueError("预测窗口模型的双词元操作协议与执行器不一致")
    return metadata


def validate_window_report(report, path, metadata, *, max_history_prefix_tokens, max_new_tokens=2048,
                           min_samples=8, min_token_accuracy=0.0):
    if report is None or not Path(report).is_file():
        raise ValueError("真实执行需要预测窗口评估报告")
    from guipilot.action_protocol import build_window_action_protocol
    payload = json.loads(Path(report).read_text(encoding="utf-8"))
    contract = validate_sample_contract(metadata["sample_contract"])
    window = contract["prediction_window_ms"]
    required = dict(
        input_protocol="qwen_window_session", evaluation_mode="offline_window_free_generation",
        sample_contract=contract, prediction_window_ms=window,
        action_representation=NATIVE_TEXT_V1, intention_mode="none",
        control_exact_namespace="scheduled_edges_motion_and_total_duration",
        token_exact_namespace="qwen_pair_edges_native_bpe",
        history_content="executed_intervals_and_assistant_prefix", history_teacher_forced=True,
        executes_actions=False, max_history_prefix_tokens=max_history_prefix_tokens,
        action_protocol=build_window_action_protocol(window).to_dict(),
        semantic_action_schema=metadata["semantic_action_schema"],
        decode_config=dict(forced_token_count=0, max_new_tokens=max_new_tokens, stop_at_message_end=True))
    if not isinstance(payload, dict):
        raise ValueError("评估报告应为 JSON 对象")
    for key, value in required.items():
        if json.dumps(payload.get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"预测窗口报告与当前执行配置不一致：{key}")
    gate = validate_eval_report_payload(payload, config=EvalReportGateConfig(
        min_samples=max(8, min_samples), min_control_exact_accuracy=1.0,
        min_token_exact_accuracy=min_token_accuracy, expected_model="gui-vla", expected_checkpoint=path))
    if not gate.passed:
        raise ValueError("预测窗口评估未通过：" + "; ".join(gate.failures))
    rows = payload.get("samples")
    if (not isinstance(rows, list) or len(rows) != payload.get("sample_count")
            or any(not isinstance(row, dict) or row.get("control_exact_match") is not True
                   or not row.get("window_id") or row.get("prediction_window_ms") != window
                   or row.get("strict_parse_ok") is not True or row.get("stop_reason") != "eos"
                   or row.get("strict_parse_error") is not None
                   or not isinstance(row.get("target_controls"), list)
                   or type(row.get("target_duration_ms")) is not int
                   or row["target_duration_ms"] <= 0
                   or row.get("predicted_controls") != row.get("target_controls")
                   or row.get("target_duration_ms") != row.get("predicted_duration_ms")
                   for row in rows)):
        raise ValueError("预测窗口报告缺少逐样本的控制匹配依据")
    return gate
