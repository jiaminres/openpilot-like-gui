from __future__ import annotations

from guipilot.controls.safety import SafetyLimits
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from guipilot.executor.windows import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
)


def build_keyboard_mouse_executor(
  executor: str,
  *,
  allow_real_input: bool = False,
  arming_phrase: str = "",
  safety_limits: SafetyLimits | None = None,
):
  if executor == "dry-run":
    return DryRunKeyboardMouseExecutor()
  if executor == "native":
    return WindowsKeyboardMouseExecutor(
      WindowsKeyboardMouseExecutorConfig(
        allow_real_input=allow_real_input,
        arming_phrase=arming_phrase,
        limits=safety_limits or SafetyLimits(),
      )
    )
  raise ValueError(f"Unsupported executor: {executor}")


__all__ = ["REAL_INPUT_ARMING_PHRASE", "build_keyboard_mouse_executor"]
