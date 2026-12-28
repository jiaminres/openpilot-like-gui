"""Shared launch checks for the task runner. Never run window artifacts as legacy tags."""
from __future__ import annotations

import json
from pathlib import Path

from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, saved_action_representation

MAX_SECONDS = 7200
MAX_OBSERVATIONS = 50000
STOP_HOTKEY = "F10"


def inference_sample_settings(config, manifest):
    """Only select the decoder and history layout. This is not a resume check."""
    for section in (config.get("guipilot_training"), manifest.get("training_state")):
        settings = section.get("sample_contract") if isinstance(section, dict) else None
        if isinstance(settings, dict) and "prediction_window_ms" in settings:
            return settings
    return None


def execution_window_metadata(path: Path, *, mission: bool, intention_mode: str) -> dict | None:
    """Select the trained action grammar before binding a window or loading weights."""
    def read(name):
        file = path / name
        data = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
        if not isinstance(data, dict):
            raise ValueError("训练产物配置格式错误")
        return data

    if not (path / "config.json").is_file():
        raise ValueError("请选择完整的本地模型或训练产物目录")
    receipt = path / "guipilot_download_receipt.json"
    if receipt.exists() and read(receipt.name).get("status") != "complete":
        raise ValueError("模型下载尚未完成，不能启动")
    config = read("config.json")
    manifest = read("guipilot_production_manifest.json")
    settings = inference_sample_settings(config, manifest)
    if settings is not None and not mission:
        raise ValueError("预测窗口模型请使用执行页或 --mission，旧版逐帧循环不支持提前排队。")
    metadata = config.get("guipilot_training")
    if not isinstance(metadata, dict):
        raise ValueError("真实执行须选择项目训练产物，不能使用尚未训练GUI模块的原生基座")
    state = manifest.get("training_state", {})
    if not isinstance(state, dict) or not state:
        raise ValueError("真实执行需要完整训练产物")
    start_tokens = state.get("train_start_tokens", True)
    if type(start_tokens) is not bool:
        raise ValueError("train_start_tokens metadata must be a boolean")
    representation = saved_action_representation(state)
    if saved_action_representation(metadata) != representation:
        raise ValueError("模型配置与检查点的动作表示不一致")
    if settings is None:
        if representation == GUI_TOKENS_V1 and not start_tokens and intention_mode == "optional":
            raise ValueError("此模型未训练起始标签，请选直接动作或先意图")
        return None
    if manifest.get("full_weight_coverage") is not True or representation != NATIVE_TEXT_V1:
        raise ValueError("预测窗口执行需要完整的原生文本模型")
    if intention_mode == "required":
        raise ValueError("双词元模型不能强制插入意图，请选择由模型决定")
    return {**metadata, "sample_contract": settings}
