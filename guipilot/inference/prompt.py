from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation

from guipilot.inference.conversation import (
  current_turn_prefix_ids,
  history_turn_ids,
  system_message_ids,
  task_message_ids,
)
from guipilot.models.gui_tokens import (
  DT_BUCKETS_MS,
  DT_TOKEN_ID_BY_MS,
  GUI_BASE_TOKEN_ID,
  GUI_FRAME_MEMORY_PAD_ID,
  GUI_TASK_BEGIN_TOKEN_ID,
  GUI_TASK_END_TOKEN_ID,
  GUI_TOKEN_COUNT,
  GUI_VISUAL_MEMORY_BEGIN_TOKEN_ID,
  GUI_VISUAL_MEMORY_END_TOKEN_ID,
  QWEN_VISION_END_TOKEN_ID,
  QWEN_VISION_START_TOKEN_ID,
  GuiTokenSchema,
)


# 以下常量是 prompt 结构 token，全部通过 GUI token offset 映射到最终 Qwen 词表 id。
GUI_TASK_BEGIN = GUI_TASK_BEGIN_TOKEN_ID
GUI_TASK_END = GUI_TASK_END_TOKEN_ID
GUI_VISUAL_MEMORY_BEGIN = GUI_VISUAL_MEMORY_BEGIN_TOKEN_ID
GUI_VISUAL_MEMORY_END = GUI_VISUAL_MEMORY_END_TOKEN_ID
GUI_FRAME_MEMORY_PAD = GUI_FRAME_MEMORY_PAD_ID


@dataclass(frozen=True, slots=True)
class GuiPrompt:
  # token_ids 是最终送入 Qwen 的 prompt token 序列。
  token_ids: tuple[int, ...]

  # visual_memory_pad_positions 标记哪些 token 位置需要替换为 openpilot_like 历史视觉 embedding。
  visual_memory_pad_positions: tuple[int, ...]

  # frame_indices 与 visual_memory_pad_positions 一一对应，传给 VisualMemoryBridge 做帧位置编码。
  frame_indices: tuple[int, ...]

  # task_range 是任务文本 token 在 token_ids 中的左闭右开范围。
  task_range: tuple[int, int]

  # action_history_range 是历史 action token 在 token_ids 中的左闭右开范围。
  action_history_range: tuple[int, int]
  action_representation: str = GUI_TOKENS_V1

  @property
  def visual_memory_count(self) -> int:
    # 视觉 memory 数量等于需要替换 embedding 的 pad token 数量。
    return len(self.visual_memory_pad_positions)


@dataclass(frozen=True, slots=True)
class GuiConversationHistoryTurn:
  """One completed observation/assistant turn retained by online inference."""

  frame_index: int
  assistant_token_ids: tuple[int, ...]
  assistant_token_ids_are_gui_only: bool = False


def gui_dt_bucket_index_for_ms(dt_ms: int) -> int:
  # bool 是 int 的子类，这里显式拒绝，避免 True/False 被当作毫秒数。
  if isinstance(dt_ms, bool) or not isinstance(dt_ms, int):
    raise TypeError("dt_ms must be an integer millisecond value")
  # 时间间隔必须为正数，否则无法表达历史顺序。
  if dt_ms <= 0:
    raise ValueError("dt_ms must be positive")
  # 选择与真实毫秒数距离最近的离散 bucket。
  return min(range(len(DT_BUCKETS_MS)), key=lambda index: abs(DT_BUCKETS_MS[index] - dt_ms))


def gui_dt_token_id_for_ms(dt_ms: int) -> int:
  # 先选择最近毫秒 bucket，再从 gui_tokens.py 的统一协议表取得最终 token ID。
  return DT_TOKEN_ID_BY_MS[DT_BUCKETS_MS[gui_dt_bucket_index_for_ms(dt_ms)]]


def build_gui_prompt(
  *,
  task_token_ids: Sequence[int],
  visual_memory_frame_indices: Sequence[int | None] = (),
  action_history_token_ids: Sequence[int] = (),
  current_image_token_ids: Sequence[int] = (),
  include_current_image_block: bool = False,
) -> GuiPrompt:
  # task 是当前用户任务，不能为空；它会被固定放在 context 开头。
  task = _validate_token_sequence(task_token_ids, name="task_token_ids", allow_empty=False)

  # action_history 只能由 GUI token 构成，避免普通文本 token 混入动作历史区域。
  action_history = _validate_token_sequence(
    action_history_token_ids,
    name="action_history_token_ids",
    allow_empty=True,
    require_gui_tokens=True,
  )

  # current_image 是 Qwen 原生视觉占位相关 token，允许为空。
  current_image = _validate_token_sequence(
    current_image_token_ids,
    name="current_image_token_ids",
    allow_empty=True,
  )
  if current_image and not include_current_image_block:
    raise ValueError("current_image_token_ids require include_current_image_block=True")

  # prompt 结构从 task 块开始；Qwen message 边界已经提供外层上下文边界。
  tokens: list[int] = [GUI_TASK_BEGIN]

  # task_start/task_end 记录任务 token 的范围，不包含边界特殊 token。
  task_start = len(tokens)
  tokens.extend(task)
  task_end = len(tokens)
  tokens.extend([GUI_TASK_END, GUI_VISUAL_MEMORY_BEGIN])

  # 这些 side metadata 与 visual memory pad 位置一一对应。
  memory_pad_positions: list[int] = []
  frame_indices: list[int] = []
  # 每个历史视觉槽位只写一个 frame_memory_pad；历史时间跨度由交替 action step 的 dt token 表达。
  for ordinal, frame_index_value in enumerate(visual_memory_frame_indices):
    # 未显式传 frame_index 时，使用当前槽位序号作为稳定默认位置。
    frame_index = (
      ordinal
      if frame_index_value is None
      else _validate_non_negative_int(
        frame_index_value,
        f"visual_memory_frame_indices[{ordinal}]",
      )
    )

    # pad 位置会在模型 forward 中替换成 VisualMemoryBridge 输出的 embedding。
    memory_pad_positions.append(len(tokens))
    tokens.append(GUI_FRAME_MEMORY_PAD)
    frame_indices.append(frame_index)

  tokens.append(GUI_VISUAL_MEMORY_END)

  # 当前图像块直接使用 Qwen 原生 vision_start/image_pad/vision_end。
  if include_current_image_block and current_image:
    tokens.append(QWEN_VISION_START_TOKEN_ID)
    tokens.extend(current_image)
    tokens.append(QWEN_VISION_END_TOKEN_ID)

  # 动作历史位于视觉上下文之后，表示此前 assistant 已输出过的 GUI action token。
  action_history_start = len(tokens)
  tokens.extend(action_history)
  action_history_end = len(tokens)

  # 返回 token 序列和所有需要模型侧对齐的范围/side metadata。
  return GuiPrompt(
    token_ids=tuple(tokens),
    visual_memory_pad_positions=tuple(memory_pad_positions),
    frame_indices=tuple(frame_indices),
    task_range=(task_start, task_end),
    action_history_range=(action_history_start, action_history_end),
  )


def build_qwen_gui_conversation_prompt(
  *,
  tokenizer,
  system_prompt: str,
  task_text: str,
  history_turns: Sequence[GuiConversationHistoryTurn] = (),
  current_image_token_count: int,
  token_schema: GuiTokenSchema | None = None,
  action_protocol=None,
  include_history_visual_memory: bool = True,
  action_representation: str = GUI_TOKENS_V1,
) -> GuiPrompt:
  """Build the same role/tool-response conversation shape used by production training."""

  tokens: list[int] = []
  schema = token_schema or GuiTokenSchema()
  representation = normalize_action_representation(action_representation)
  if action_protocol is not None:
    from guipilot.action_protocol import validate_action_protocol_for_schema
    validate_action_protocol_for_schema(action_protocol, schema)
  common = {"action_representation": representation} if representation == NATIVE_TEXT_V1 else {}
  tokens.extend(system_message_ids(tokenizer, system_prompt, schema=schema, protocol=action_protocol))

  task_message = task_message_ids(tokenizer, task_text, schema=schema, **common)
  if representation == NATIVE_TEXT_V1:
    # Native task delimiters are BPE text, never assumed to occupy one ID.
    task_start, task_stop = len(tokens), len(tokens) + len(task_message)
  else:
    task_begin = task_message.index(schema.token_ids["<|gui_task_begin|>"])
    task_end = task_message.index(schema.token_ids["<|gui_task_end|>"])
    task_start, task_stop = len(tokens) + task_begin + 1, len(tokens) + task_end
  tokens.extend(task_message)

  memory_pad_positions: list[int] = []
  frame_indices: list[int] = []
  history_action_start = len(tokens)
  for turn_index, turn in enumerate(history_turns):
    frame_index = _validate_non_negative_int(turn.frame_index, f"history_turns[{turn_index}].frame_index")
    turn_ids = history_turn_ids(
      tokenizer,
      assistant_token_ids=turn.assistant_token_ids,
      schema=schema,
      assistant_token_ids_are_gui_only=turn.assistant_token_ids_are_gui_only,
      include_visual_memory=include_history_visual_memory,
      **common,
    )
    if include_history_visual_memory:
      try:
        from guipilot.action_representation import NATIVE_HISTORY_PAD_ID
        pad_offset = turn_ids.index(NATIVE_HISTORY_PAD_ID if representation == NATIVE_TEXT_V1 else schema.memory_pad_id)
      except ValueError as exc:  # pragma: no cover - fixed protocol invariant
        raise RuntimeError("history turn is missing GUI frame memory pad") from exc
      memory_pad_positions.append(len(tokens) + pad_offset)
      frame_indices.append(frame_index)
    tokens.extend(turn_ids)
  history_action_end = len(tokens)

  tokens.extend(
    current_turn_prefix_ids(
      tokenizer,
      image_token_count=current_image_token_count,
      schema=schema,
      **common,
    )
  )

  return GuiPrompt(
    token_ids=tuple(tokens),
    visual_memory_pad_positions=tuple(memory_pad_positions),
    frame_indices=tuple(frame_indices),
    task_range=(task_start, task_stop),
    action_history_range=(history_action_start, history_action_end),
    action_representation=representation,
  )


def _validate_token_sequence(
  token_ids: Sequence[int],
  *,
  name: str,
  allow_empty: bool,
  require_gui_tokens: bool = False,
) -> tuple[int, ...]:
  # allow_empty=False 时用于强制任务 token 这类必需字段非空。
  if not token_ids and not allow_empty:
    raise ValueError(f"{name} cannot be empty")
  output: list[int] = []
  for index, token_id in enumerate(token_ids):
    # 每个 token 必须是非负整数，错误信息带上原始字段位置。
    token = _validate_non_negative_int(token_id, f"{name}[{index}]")
    # action history 只允许 GUI token，保证 decoder 能按动作词表解析。
    if require_gui_tokens and not (GUI_BASE_TOKEN_ID <= token < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT):
      raise ValueError(f"{name}[{index}] must be a GUI token id")
    output.append(token)
  return tuple(output)


def _validate_non_negative_int(value: int, name: str) -> int:
  # bool 不是合法 token/帧序号输入，必须和普通 int 区分。
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"{name} must be an integer")
  # token id、frame index 都不能为负数。
  if value < 0:
    raise ValueError(f"{name} must be non-negative")
  return value
