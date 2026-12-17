from __future__ import annotations

from guipilot.controls.safety import SafetyLimits
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from guipilot.executor.windows import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
)
from guipilot.executor.plan import ExecutionViewport
from guipilot.executor.window_guard import WindowGuard


def build_keyboard_mouse_executor(
  executor: str,
  *,
  allow_real_input: bool = False,
  arming_phrase: str = "",
  safety_limits: SafetyLimits | None = None,
  viewport: ExecutionViewport | None = None,
  window_guard: WindowGuard | None = None,
):
  # dry-run 执行器只记录事件，不发送真实键鼠输入。
  if executor == "dry-run":
    return DryRunKeyboardMouseExecutor()

  # native 执行器会调用 Windows SendInput，必须显式允许并传入武装短语。
  if executor == "native":
    return WindowsKeyboardMouseExecutor(
      WindowsKeyboardMouseExecutorConfig(
        allow_real_input=allow_real_input,
        arming_phrase=arming_phrase,
        limits=safety_limits or SafetyLimits(),
        viewport=viewport,
        window_guard=window_guard,
      )
    )

  # 未知 executor 名称直接报错，避免静默退回真实输入或 dry-run。
  raise ValueError(f"Unsupported executor: {executor}")


# 对外只暴露真实输入武装短语和执行器工厂。
__all__ = ["REAL_INPUT_ARMING_PHRASE", "build_keyboard_mouse_executor"]
