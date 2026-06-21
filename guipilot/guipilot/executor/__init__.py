# executor 包对外导出 dry-run 和 Windows 真实键鼠执行器入口。
from guipilot.executor.factory import REAL_INPUT_ARMING_PHRASE, build_keyboard_mouse_executor
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from guipilot.executor.windows import WindowsKeyboardMouseExecutor, WindowsKeyboardMouseExecutorConfig

__all__ = [
  "DryRunKeyboardMouseExecutor",
  "REAL_INPUT_ARMING_PHRASE",
  "WindowsKeyboardMouseExecutor",
  "WindowsKeyboardMouseExecutorConfig",
  "build_keyboard_mouse_executor",
]
