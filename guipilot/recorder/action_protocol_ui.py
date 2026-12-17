"""Small prompt-policy indicators; never build a model or the current protocol."""
from __future__ import annotations

import json
from pathlib import Path

from guipilot.config_defaults import resolve_gui_path


NEW_PROTOCOL_STATUS = "共享操作协议：开始训练自动附加；继续训练恢复保存版本，场景提示词原文保留，无需重复粘贴。"
LEGACY_PROTOCOL_STATUS = "操作协议：沿用旧模型，不额外附加操作表；场景提示词原文保留。"


def _model_config(model_path: str | Path) -> tuple[Path, dict]:
    source = resolve_gui_path(str(model_path))
    payload = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("模型config.json必须是对象")
    if not isinstance(payload.get("guipilot_training", {}), dict):
        raise ValueError("模型guipilot_training必须是对象")
    return source, payload


def load_saved_action_protocol(model_path: str | Path):
    """Read saved policy only. Missing legacy fields never mean current policy.

    Legacy metadata does not need a new protocol verifier. Once either metadata
    location declares this field, use the backend's strict, header-only reader
    so the indicator cannot accept a mismatching config/state/phase receipt.
    """
    source, payload = _model_config(model_path)
    declared = "action_protocol" in payload.get("guipilot_training", {})
    manifest = source / "guipilot_production_manifest.json"
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not isinstance(metadata.get("training_state", {}), dict):
            raise ValueError("模型检查点训练配置无效")
        state = metadata.get("training_state", {})
        phase = state.get("training_phase", {})
        settings = phase.get("phase_config", {}) if isinstance(phase, dict) else {}
        declared = declared or "action_protocol" in state or (
            isinstance(settings, dict) and "action_protocol" in settings)
    if not declared:
        return None
    from guipilot.training.production_checkpoint import load_checkpoint_action_protocol
    return load_checkpoint_action_protocol(source)


def _saved_status(model_path: str | Path) -> str:
    protocol = load_saved_action_protocol(model_path)
    if protocol is None:
        return LEGACY_PROTOCOL_STATUS
    return (f"共享操作协议：按模型保存版本自动附加（{protocol.checksum[:8]}）；"
            "场景提示词原文保留，无需重复粘贴。")


def training_action_protocol_status(model_path: str | Path, *, start_new_data_phase: bool = False) -> str:
    if type(start_new_data_phase) is not bool:
        raise ValueError("新阶段标记必须为布尔值")
    if start_new_data_phase:
        return NEW_PROTOCOL_STATUS
    source, payload = _model_config(model_path)
    if "guipilot_training" not in payload and not (source / "guipilot_production_manifest.json").is_file():
        return NEW_PROTOCOL_STATUS
    return _saved_status(source)


def execution_action_protocol_status(model_path: str | Path, *, model: str = "gui-vla") -> str:
    if model == "scripted":
        return "操作协议：演示脚本不加载模型协议，不能代表真实模型质量。"
    return _saved_status(model_path)
