"""Execution-page configuration and commands, without Torch or UI side effects."""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys

from guipilot.config_defaults import TRAINING_DEFAULTS, resolve_gui_path
from guipilot.mission.advisor import RescueSettings
from guipilot.mission.policy import MAX_OBSERVATIONS, MAX_SECONDS, execution_window_metadata


ARMING_PHRASE = "I_UNDERSTAND_THIS_SENDS_REAL_INPUT"


@dataclass(frozen=True, slots=True)
class ExecutionSettings:
    """Bound desktop settings. Only a fresh user message can start a chat turn."""
    model_path: Path
    task: str
    system_prompt: str
    model: str = "gui-vla"
    source: str = "screen"
    executor: str | None = None  # Callers must explicitly request real input.
    action_steps: int = 64
    intention_mode: str = "optional"
    max_history_prefix_tokens: int = TRAINING_DEFAULTS.max_history_prefix_tokens
    left: int = 0
    top: int = 0
    capture_width: int = 1344
    capture_height: int = 768
    target_hwnd: int | None = None
    mission: bool = False
    rescue: RescueSettings = RescueSettings()
    allow_thinking: bool = True

    def validate(self) -> None:
        if type(self.allow_thinking) is not bool:
            raise ValueError("推导开关必须为布尔值")
        if self.intention_mode not in ("disabled", "required", "optional"):
            raise ValueError("请选择有效的输出模式（直接动作、先意图或模型选择）")
        if type(self.max_history_prefix_tokens) is not int or not 1 <= self.max_history_prefix_tokens <= 32768:
            raise ValueError("历史前缀上限必须是 1 至 32768 的正整数，当前画面和预测另计")
        if not self.task.strip() or not self.system_prompt.strip():
            raise ValueError("系统提示词和本次任务不能为空")
        self.rescue.validate()
        if self.rescue.mode != "off" and not self.mission:
            raise ValueError("救场仅适用于持续任务")
        if type(self.action_steps) is not int or not 1 <= self.action_steps <= 512:
            raise ValueError("最大动作段数应为1至512；轨迹会在结束标记处提前停止")
        if self.capture_width <= 0 or self.capture_height <= 0:
            raise ValueError("截图区域宽高必须大于0")
        if (self.model, self.source, self.executor) != ("gui-vla", "screen", "native"):
            raise ValueError("真实执行仅接受本地训练产物、指定窗口和显式选择的真实输入")
        if type(self.target_hwnd) is not int or self.target_hwnd <= 0:
            raise ValueError("请选择目标窗口，不能向不确定的窗口发送输入")
        execution_window_metadata(self.model_path, mission=self.mission, intention_mode=self.intention_mode)


@dataclass(frozen=True, slots=True)
class ExecutionLaunchConfig(ExecutionSettings):
    """Compatibility command builder for standalone CLI jobs, not chat messages."""
    steps: int = 2
    max_wall_seconds: float = 120.0
    interval_ms: int = 200
    allow_real_input: bool = False
    arming_phrase: str = ""

    def validate(self) -> None:
        ExecutionSettings.validate(self)
        limit = MAX_OBSERVATIONS if self.mission else 10000
        if not 1 <= self.steps <= limit:
            raise ValueError(f"观察次数应为 1 至 {limit}")
        seconds = MAX_SECONDS if self.mission else 1800
        if not isfinite(self.max_wall_seconds) or not 0 < self.max_wall_seconds <= seconds:
            raise ValueError(f"安全时长应大于 0 且不超过 {seconds} 秒")
        if not 0 <= self.interval_ms <= 60000:
            raise ValueError("观察间隔应为0至60000毫秒")
        if self.allow_real_input is not True or self.arming_phrase != ARMING_PHRASE:
            raise ValueError("命令行真实执行需要显式授权和确认短语")


def model_rgb_size(path: Path) -> tuple[int, int]:
    payload = json.loads((path/"config.json").read_text(encoding="utf-8"))
    vision = payload.get("guipilot_training", {}).get("gui_config", {}).get("vision", {})
    return int(vision.get("image_width", 672))*2, int(vision.get("image_height", 384))*2


def execution_command(config: ExecutionLaunchConfig, *, control_file: Path, generation: str,
                      python_executable: str = sys.executable) -> list[str]:
    config.validate()
    width, height = model_rgb_size(config.model_path)
    command = [python_executable, "-u", "-m", "guipilot.inference.cli",
               "--model", config.model, "--model-path", str(config.model_path),
               "--source", config.source, "--executor", config.executor,
               "--device", "cuda",
               "--task", config.task, "--system-prompt", config.system_prompt,
               "--steps", str(config.steps), "--max-wall-seconds", str(config.max_wall_seconds),
               "--action-steps", str(config.action_steps),
               "--intention-mode", config.intention_mode,
               "--max-history-prefix-tokens", str(config.max_history_prefix_tokens),
               "--interval-ms", str(config.interval_ms), "--width", str(width), "--height", str(height),
               "--control-file", str(control_file), "--control-generation", generation]
    if config.mission:
        command.append("--mission")
        if not config.allow_thinking:
            command.append("--no-thinking")
        if config.rescue.mode != "off":
            command.extend(["--rescue", config.rescue.mode, "--rescue-model", config.rescue.model,
                            "--rescue-budget", str(config.rescue.budget)])
    command.extend(["--left", str(config.left), "--top", str(config.top),
                    "--capture-width", str(config.capture_width), "--capture-height", str(config.capture_height)])
    command.extend(["--allow-real-input", "--real-input-arming-phrase", config.arming_phrase,
                    "--target-hwnd", str(config.target_hwnd), "--startup-delay-seconds", "5"])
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
                values.append({"hwnd": snapshot.hwnd, "title": buffer.value, "pid": snapshot.process_id,
                               "left": left, "top": top, "width": right-left, "height": bottom-top})
        except (OSError, ValueError):
            pass  # Windows may close while enumeration is in progress.
        return True

    callback = callback_type(collect)
    if not user32.EnumWindows(callback, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return tuple(values)


@dataclass(frozen=True)
class PanelPlacement:
    floating: bool
    left: int
    top: int
    width: int
    height: int
    monitor: tuple


def panel_placement(region, monitors, *, desired_width=368, margin=12):
    """Use actual free space on the target monitor, including negative origins."""
    x, y, w, h = region
    def area(r):
        return max(0, min(x+w, r[2])-max(x, r[0])) * max(0, min(y+h, r[3])-max(y, r[1]))
    screen = max(monitors, key=area)
    if w <= 0 or h <= 0 or not area(screen):
        raise ValueError("目标区域不在可用显示器内")
    l, t, r, b = screen
    available = r - (x+w) - 2*margin
    floating = available < 320
    width = min(desired_width, (r-l)-2*margin if floating else available)
    height = min(b-t-2*margin, max(480, min(h, 740)) if not floating else 520)
    if width < 280 or height < 300:
        raise ValueError("显示器无法容纳会话窗口")
    return PanelPlacement(floating, r-width-margin if floating else x+w+margin,
                          min(b-height-margin, max(t+margin, y+margin if floating else y)),
                          width, height, screen)


def window_bounds(row):
    return (row["left"], row["top"], row["left"] + row["width"], row["top"] + row["height"])


def check_selection(row, region):
    x, y, w, h = region
    l, t, r, b = window_bounds(row)
    if not (l <= x < x+w <= r and t <= y < y+h <= b):
        raise ValueError("请在已选窗口内取框，不能跨到其他窗口")


def window_message(config: ExecutionSettings, row, chat, turn_id):
    """Only native window artifacts can be attached to the chat worker."""
    config.validate()
    if not config.mission or config.rescue.mode != "off":
        raise ValueError("会话模式仅支持本机推理")
    if row is None or row["hwnd"] != config.target_hwnd or not row.get("pid"):
        raise ValueError("请刷新并选择有效的目标窗口")
    if not chat.last or not chat.last.user or chat.last.text != config.task:
        raise ValueError("缺少本轮用户消息")
    region = (config.left, config.top, config.capture_width, config.capture_height)
    check_selection(row, region)
    return dict(command="send", id=turn_id, chat=chat.payload(),
                hwnd=row["hwnd"], pid=row["pid"], bounds=window_bounds(row), region=region,
                prefix=config.max_history_prefix_tokens, actions=config.action_steps,
                allow_thinking=config.allow_thinking)
