from guipilot.inference.qwen_action import (
  QwenActionLogitsProvider,
  generate_gui_action_from_prompt,
  generate_gui_action_from_model,
)
from guipilot.inference.prompt import (
  GuiConversationHistoryTurn,
  GuiPrompt,
  build_gui_prompt,
  build_qwen_gui_conversation_prompt,
  gui_dt_bucket_index_for_ms,
  gui_dt_token_id_for_ms,
)
from guipilot.inference.runtime import (
  GuiAgentRuntime,
  GuiAgentRuntimeConfig,
  GuiAgentStepResult,
  GuiVisualMemoryBuffer,
)

# inference 包对外导出 GUI prompt 构造、Qwen action 推理和运行时封装。
__all__ = [
  "GuiAgentRuntime",
  "GuiAgentRuntimeConfig",
  "GuiAgentStepResult",
  "GuiPrompt",
  "GuiConversationHistoryTurn",
  "GuiVisualMemoryBuffer",
  "QwenActionLogitsProvider",
  "GuiVLARuntimeModel",
  "RuntimeModelHandle",
  "build_gui_prompt",
  "build_qwen_gui_conversation_prompt",
  "build_runtime_model",
  "generate_gui_action_from_prompt",
  "generate_gui_action_from_model",
  "gui_dt_bucket_index_for_ms",
  "gui_dt_token_id_for_ms",
]


def __getattr__(name: str):
  if name in {"GuiVLARuntimeModel", "RuntimeModelHandle", "build_runtime_model"}:
    from guipilot.inference.runtime_models import GuiVLARuntimeModel, RuntimeModelHandle, build_runtime_model

    values = {
      "GuiVLARuntimeModel": GuiVLARuntimeModel,
      "RuntimeModelHandle": RuntimeModelHandle,
      "build_runtime_model": build_runtime_model,
    }
    return values[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
