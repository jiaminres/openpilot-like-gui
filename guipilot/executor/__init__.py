# executor 包对外导出 dry-run 和 Windows 真实键鼠执行器入口。
from guipilot.executor.factory import REAL_INPUT_ARMING_PHRASE, build_keyboard_mouse_executor
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from guipilot.executor.plan import (
  ActionPlanCancelled,
  ActionPlanExecutionResult,
  ControlPlanScheduler,
  ExecutionViewport,
  validate_control_plan,
)
from guipilot.executor.windows import WindowsKeyboardMouseExecutor, WindowsKeyboardMouseExecutorConfig
from guipilot.executor.window_guard import (
  TargetWindowIdentity,
  WindowGuard,
  WindowGuardViolation,
  WindowGuardWatchdog,
  WindowSnapshot,
  WindowsWindowStateBackend,
)

__all__ = [
  "DryRunKeyboardMouseExecutor",
  "ActionPlanCancelled",
  "ActionPlanExecutionResult",
  "ControlPlanScheduler",
  "ExecutionViewport",
  "TargetWindowIdentity",
  "WindowGuard",
  "WindowGuardViolation",
  "WindowGuardWatchdog",
  "WindowSnapshot",
  "WindowsWindowStateBackend",
  "REAL_INPUT_ARMING_PHRASE",
  "WindowsKeyboardMouseExecutor",
  "WindowsKeyboardMouseExecutorConfig",
  "build_keyboard_mouse_executor",
  "validate_control_plan",
]
