"""Execution-page configuration and commands, without Torch or UI side effects."""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys

from guipilot.config_defaults import TRAINING_DEFAULTS, resolve_gui_path
from guipilot.deployment import EvalReportGateConfig, validate_eval_report_file
from guipilot.sample_contract import is_window_evaluation_report, require_legacy_execution_model, validate_sample_contract
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, saved_action_representation
from .action_protocol_ui import load_saved_action_protocol
from guipilot.mission.advisor import RescueSettings
from guipilot.mission.policy import MAX_OBSERVATIONS, MAX_SECONDS, window_metadata, validate_window_report


ARMING_PHRASE = "I_UNDERSTAND_THIS_SENDS_REAL_INPUT"


@dataclass(frozen=True, slots=True)
class ExecutionLaunchConfig:
    model_path: Path
    task: str
    system_prompt: str
    model: str = "scripted"
    source: str = "synthetic"
    executor: str = "dry-run"
    steps: int = 2
    action_steps: int = 64
    intention_mode: str = "optional"
    max_history_prefix_tokens: int = TRAINING_DEFAULTS.max_history_prefix_tokens
    max_wall_seconds: float = 120.0
    interval_ms: int = 200
    left: int = 0
    top: int = 0
    capture_width: int = 1344
    capture_height: int = 768
    target_hwnd: int | None = None
    eval_report: Path | None = None
    allow_real_input: bool = False
    arming_phrase: str = ""
    mission: bool = False
    rescue: RescueSettings = RescueSettings()
    profile_pearl: bool = False
    packed_preview: bool = False
    preview_image: Path | None = None

    def validate(self) -> None:
        if self.model not in ("scripted", "gui-vla") or self.source not in ("synthetic", "screen"):
            raise ValueError("请选择有效的模型和画面来源")
        if self.executor not in ("dry-run", "native"):
            raise ValueError("请选择有效的执行模式")
        if self.intention_mode not in ("disabled", "required", "optional"):
            raise ValueError("请选择有效的输出模式（直接动作、先意图或模型选择）")
        if type(self.max_history_prefix_tokens) is not int or not 1 <= self.max_history_prefix_tokens <= 32768:
            raise ValueError("历史前缀上限必须是 1 至 32768 的正整数，当前画面和预测另计")
        if not self.task.strip() or not self.system_prompt.strip():
            raise ValueError("系统提示词和本次任务不能为空")
        limit = MAX_OBSERVATIONS if self.mission else 10000
        if not 1 <= self.steps <= limit:
            raise ValueError(f"观察次数应为 1 至 {limit}")
        self.rescue.validate()
        if self.mission and self.source == "screen" and not self.target_hwnd:
            raise ValueError("请先刷新并选择目标窗口")
        if self.preview_image is not None and (not self.mission or self.model != "gui-vla"
                or self.executor != "dry-run" or self.source != "synthetic" or self.steps != 1
                or self.rescue.mode != "off" or not self.preview_image.is_file()):
            raise ValueError("单图预演需要本地模型、有效图片、仅预演模式和关闭救场")
        if self.packed_preview and (not self.mission or self.executor != "dry-run" or self.model != "gui-vla"
                or not (self.model_path/"guipilot_production_manifest.json").is_file()):
            raise ValueError("W4A8 仅限完整训练产物预演，不能发送真实输入")
        if self.rescue.mode != "off" and (not self.mission or self.model != "gui-vla"
                or self.source != "screen" or not self.target_hwnd):
            raise ValueError("救场只用于绑定窗口的本地模型。演示脚本不联网。")
        if type(self.action_steps) is not int or not 1 <= self.action_steps <= 512:
            raise ValueError("最大动作段数应为1至512；轨迹会在结束标记处提前停止")
        seconds = MAX_SECONDS if self.mission else 1800
        if not isfinite(self.max_wall_seconds) or not 0 < self.max_wall_seconds <= seconds:
            raise ValueError(f"安全时长应大于 0 且不超过 {seconds} 秒")
        if not 0 <= self.interval_ms <= 60000:
            raise ValueError("观察间隔应为0至60000毫秒")
        if self.capture_width <= 0 or self.capture_height <= 0:
            raise ValueError("截图区域宽高必须大于0")
        metadata = None
        if self.model == "gui-vla":
            if not self.model_path.is_dir() or not (self.model_path/"config.json").is_file():
                raise ValueError("请选择完整的本地模型或训练产物目录")
            receipt = self.model_path/"guipilot_download_receipt.json"
            if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "complete":
                raise ValueError("模型下载尚未完成，不能启动")
            if self.mission:
                metadata = window_metadata(self.model_path)
                if metadata and self.intention_mode == "required":
                    raise ValueError("双词元模型只输出动作流，请选择由模型决定")
            else:
                require_legacy_execution_model(self.model_path)
            manifest_path = self.model_path / "guipilot_production_manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                state = manifest.get("training_state", {}) if isinstance(manifest, dict) else {}
                if (isinstance(state, dict) and saved_action_representation(state) == GUI_TOKENS_V1
                        and state.get("train_start_tokens") is False
                        and self.intention_mode == "optional"):
                    raise ValueError("此模型未训练起始标签，请选直接动作或先意图")
        if self.executor == "native":
            if not self.allow_real_input or self.arming_phrase != ARMING_PHRASE:
                raise ValueError("真实执行需要勾选允许输入并逐字填写确认短语")
            if self.model != "gui-vla" or self.source != "screen":
                raise ValueError("真实执行仅接受训练产物和指定窗口画面，演示脚本不能武装")
            if self.target_hwnd is None or self.target_hwnd <= 0:
                raise ValueError("请选择目标窗口，不能向不确定的窗口发送输入")
            payload = json.loads((self.model_path/"config.json").read_text(encoding="utf-8"))
            if not isinstance(payload.get("guipilot_training"), dict):
                raise ValueError("真实执行须选择项目训练产物，不能使用尚未训练GUI模块的原生基座")
            try:
                manifest = json.loads((self.model_path / "guipilot_production_manifest.json").read_text(encoding="utf-8"))
                validate_sample_contract(manifest.get("training_state", {}).get("sample_contract"))
            except (OSError, ValueError, AttributeError) as exc:
                raise ValueError("真实执行须使用当前关键决策帧协议的完整训练产物，旧采样协议不可执行") from exc
            if metadata:
                validate_window_report(self.eval_report, self.model_path, metadata,
                                       max_history_prefix_tokens=self.max_history_prefix_tokens)
                return
            validate_production_eval_report(self.eval_report, self.model_path, action_steps=self.action_steps,
                                            intention_mode=self.intention_mode,
                                            max_history_prefix_tokens=self.max_history_prefix_tokens)


def validate_production_eval_report(report: Path | None, model_path: Path, *, action_steps: int = 64,
                                    intention_mode: str = "optional",
                                    max_history_prefix_tokens: int = TRAINING_DEFAULTS.max_history_prefix_tokens) -> None:
    if report is None or not report.is_file():
        raise ValueError("真实执行需要选择生产会话评估报告")
    payload = json.loads(report.read_text(encoding="utf-8"))
    if is_window_evaluation_report(payload):
        raise ValueError("预测窗口评估报告仅供离线分析，不能用于旧版在线执行。")
    if payload.get("input_protocol") != "qwen_session":
        raise ValueError("旧简化提示词评估不能用于真实执行；请生成Qwen生产会话评估报告")
    try:
        validate_sample_contract(payload.get("sample_contract"))
    except ValueError as exc:
        raise ValueError("评估报告缺少当前关键决策帧协议，请重新评估") from exc
    decode = payload.get("decode_config")
    if not isinstance(decode, dict) or decode.get("max_steps") != action_steps:
        raise ValueError("评估与执行的最大动作段数不一致，请按当前配置重新评估")
    if decode.get("stop_at_message_end") is not True:
        raise ValueError("生产评估必须记录按消息结束标记停止完整轨迹，请重新评估")
    if payload.get("intention_mode") != intention_mode:
        raise ValueError("评估与执行的输出模式不一致或报告未记录输出模式，请按当前配置重新评估")
    if payload.get("max_history_prefix_tokens") != max_history_prefix_tokens:
        raise ValueError("评估与执行的历史前缀上限不一致或报告未记录上限，请按当前配置重新评估")
    config_path = model_path / "config.json"
    saved_training = (json.loads(config_path.read_text(encoding="utf-8")).get("guipilot_training", {})
                      if config_path.is_file() else {})
    representation = saved_action_representation(saved_training)
    if payload.get("action_representation", GUI_TOKENS_V1) != representation:
        raise ValueError("评估与执行的动作文本表示不一致，请使用当前模型重新评估")
    if representation == NATIVE_TEXT_V1:
        semantic_schema = saved_training.get("semantic_action_schema")
        if (not isinstance(semantic_schema, dict) or payload.get("semantic_action_schema") != semantic_schema
                or payload.get("token_exact_namespace") != "semantic_action_tokens_not_model_bpe"):
            raise ValueError("原生文本评估缺少一致的动作语义映射，请重新评估")
    # A legacy model/report pair stays legacy. A saved shared protocol must be
    # reproduced exactly, not substituted with this installation's latest text.
    saved_protocol = (load_saved_action_protocol(model_path)
                      if (model_path / "config.json").is_file()
                      or (model_path / "guipilot_production_manifest.json").is_file() else None)
    reported_protocol = payload.get("action_protocol")
    if reported_protocol is not None:
        from guipilot.action_protocol import ActionProtocol
        reported_protocol = ActionProtocol.from_dict(reported_protocol).to_dict()
    if reported_protocol != (None if saved_protocol is None else saved_protocol.to_dict()):
        raise ValueError("评估与执行的共享操作协议不一致或报告缺少协议，请按当前模型重新评估")
    result = validate_eval_report_file(report, config=EvalReportGateConfig(
        min_samples=8, min_control_exact_accuracy=1.0,
        expected_model="gui-vla", expected_checkpoint=model_path))
    if not result.passed:
        raise ValueError("评估门禁未通过：" + "; ".join(result.failures))


def model_rgb_size(path: Path) -> tuple[int, int]:
    payload = json.loads((path/"config.json").read_text(encoding="utf-8"))
    vision = payload.get("guipilot_training", {}).get("gui_config", {}).get("vision", {})
    return int(vision.get("image_width", 672))*2, int(vision.get("image_height", 384))*2


def execution_command(config: ExecutionLaunchConfig, *, control_file: Path, generation: str,
                      python_executable: str = sys.executable) -> list[str]:
    config.validate()
    width, height = model_rgb_size(config.model_path) if config.model == "gui-vla" else (1344, 768)
    command = [python_executable, "-u", "-m", "guipilot.inference.cli",
               "--model", config.model, "--model-path", str(config.model_path),
               "--source", config.source, "--executor", config.executor,
               "--device", "cpu" if config.model == "scripted" else "cuda",
               "--task", config.task, "--system-prompt", config.system_prompt,
               "--steps", str(config.steps), "--max-wall-seconds", str(config.max_wall_seconds),
               "--action-steps", str(config.action_steps),
               "--intention-mode", config.intention_mode,
               "--max-history-prefix-tokens", str(config.max_history_prefix_tokens),
               "--interval-ms", str(config.interval_ms), "--width", str(width), "--height", str(height),
               "--control-file", str(control_file), "--control-generation", generation]
    if config.mission:
        command.append("--mission")
        if config.packed_preview:
            command.append("--w4a8-preview")
        if config.preview_image is not None:
            command.extend(["--preview-image", str(config.preview_image)])
        if config.rescue.mode != "off":
            command.extend(["--rescue", config.rescue.mode, "--rescue-model", config.rescue.model,
                            "--rescue-budget", str(config.rescue.budget)])
        if config.profile_pearl and config.model == "gui-vla":
            command.append("--profile-pearl")
        if config.source == "screen" and config.executor != "native" and config.target_hwnd:
            command.extend(["--target-hwnd", str(config.target_hwnd), "--startup-delay-seconds", "5"])
    if config.source == "screen":
        command.extend(["--left", str(config.left), "--top", str(config.top),
                        "--capture-width", str(config.capture_width), "--capture-height", str(config.capture_height)])
    if config.executor == "native":
        command.extend(["--allow-real-input", "--real-input-arming-phrase", config.arming_phrase,
                        "--target-hwnd", str(config.target_hwnd), "--eval-report", str(config.eval_report),
                        "--min-eval-samples", "8",
                        "--require-production-eval-protocol", "--startup-delay-seconds", "5"])
    return command


def write_execution_stop(path: Path, generation: str) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"command": "stop", "generation": generation}), encoding="utf-8")
    temporary.replace(path)


def path_value(value: str) -> Path:
    return resolve_gui_path(str(value).strip())


def visible_execution_windows(*, excluded_pid: int) -> tuple[dict, ...]:
    """Read visible window identity/physical rectangles; never activate a target."""
    if sys.platform != "win32":
        return ()
    import ctypes
    from ctypes import wintypes
    from guipilot.executor.window_guard import WindowsWindowStateBackend
    backend = WindowsWindowStateBackend()
    user32 = backend.user32
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = (wintypes.HWND,)
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.GetWindowTextW.restype = ctypes.c_int
    values = []

    def collect(hwnd, _data):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            snapshot = backend.snapshot(int(hwnd))
            if snapshot.process_id == excluded_pid or snapshot.hwnd <= 0:
                return True
            buffer = ctypes.create_unicode_buffer(length+1)
            user32.GetWindowTextW(hwnd, buffer, length+1)
            left, top, right, bottom = snapshot.bbox
            if right > left and bottom > top:
                values.append({"hwnd": snapshot.hwnd, "title": buffer.value,
                               "left": left, "top": top, "width": right-left, "height": bottom-top})
        except (OSError, ValueError):
            pass  # Windows may close while enumeration is in progress.
        return True

    callback = callback_type(collect)
    if not user32.EnumWindows(callback, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return tuple(values)
