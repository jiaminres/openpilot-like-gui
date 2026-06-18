from guipilot.inference.qwen_action import (
  QwenActionLogitsProvider,
  generate_gui_action_from_prompt,
  generate_gui_action_from_model,
)
from guipilot.inference.prompt import (
  GuiPrompt,
  GuiVisualMemorySlot,
  build_gui_prompt,
  gui_dt_bucket_index_for_ms,
  gui_dt_token_id_for_ms,
)
from guipilot.inference.runtime import (
  GuiAgentRuntime,
  GuiAgentRuntimeConfig,
  GuiAgentStepResult,
  GuiVisualMemoryBuffer,
)

__all__ = [
  "GuiAgentRuntime",
  "GuiAgentRuntimeConfig",
  "GuiAgentStepResult",
  "GuiPrompt",
  "GuiVisualMemorySlot",
  "GuiVisualMemoryBuffer",
  "QwenActionLogitsProvider",
  "QwenLayerwiseRuntimeModel",
  "RuntimeModelHandle",
  "build_gui_prompt",
  "build_runtime_model",
  "generate_gui_action_from_prompt",
  "generate_gui_action_from_model",
  "gui_dt_bucket_index_for_ms",
  "gui_dt_token_id_for_ms",
]


def __getattr__(name: str):
  if name in {"QwenLayerwiseRuntimeModel", "RuntimeModelHandle", "build_runtime_model"}:
    from guipilot.inference.runtime_models import QwenLayerwiseRuntimeModel, RuntimeModelHandle, build_runtime_model

    values = {
      "QwenLayerwiseRuntimeModel": QwenLayerwiseRuntimeModel,
      "RuntimeModelHandle": RuntimeModelHandle,
      "build_runtime_model": build_runtime_model,
    }
    return values[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
