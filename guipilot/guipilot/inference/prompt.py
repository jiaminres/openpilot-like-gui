from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT, gui_token_id


# DT_BUCKETS_MS 是历史帧间隔的离散桶，prompt 里用专用 GUI token 表达近似时间差。
DT_BUCKETS_MS: tuple[int, ...] = (8, 16, 25, 33, 50, 67, 100, 150, 200, 300, 500)

# DT_TOKEN_OFFSET_START 是时间间隔 token 在 GUI 扩展词表内的起始 offset。
DT_TOKEN_OFFSET_START = 4395

# 以下常量是 prompt 结构 token，全部通过 GUI token offset 映射到最终 Qwen 词表 id。
GUI_CONTEXT_BEGIN = gui_token_id(0)
GUI_CONTEXT_END = gui_token_id(1)
GUI_TASK_BEGIN = gui_token_id(2)
GUI_TASK_END = gui_token_id(3)
GUI_VISUAL_MEMORY_BEGIN = gui_token_id(4)
GUI_VISUAL_MEMORY_END = gui_token_id(5)
GUI_FRAME_HIDDEN = gui_token_id(6)
GUI_FRAME_DT = gui_token_id(7)
GUI_ACTION_HISTORY_BEGIN = gui_token_id(9)
GUI_ACTION_HISTORY_END = gui_token_id(10)
GUI_CURRENT_IMAGE_BEGIN = gui_token_id(25)
GUI_CURRENT_IMAGE_END = gui_token_id(26)
GUI_FRAME_MEMORY_PAD = gui_token_id(29)
GUI_FRAME_SEP = gui_token_id(30)


@dataclass(frozen=True, slots=True)
class GuiVisualMemorySlot:
  # dt_ms 表示该历史视觉槽位相对相邻帧或当前帧的时间间隔。
  dt_ms: int = 50

  # frame_index 是原始视频/推理流中的帧序号；None 时按槽位顺序自动填充。
  frame_index: int | None = None


@dataclass(frozen=True, slots=True)
class GuiPrompt:
  # token_ids 是最终送入 Qwen 的 prompt token 序列。
  token_ids: tuple[int, ...]

  # visual_memory_pad_positions 标记哪些 token 位置需要替换为 openpilot_like 历史视觉 embedding。
  visual_memory_pad_positions: tuple[int, ...]

  # frame_indices 与 visual_memory_pad_positions 一一对应，传给 VisualMemoryBridge 做帧位置编码。
  frame_indices: tuple[int, ...]

  # dt_bucket_indices 是 dt_ms 离散化后的 bucket 下标，传给 VisualMemoryBridge 做时间间隔编码。
  dt_bucket_indices: tuple[int, ...]

  # dt_token_ids 是写进文本 token 序列的时间间隔 GUI token。
  dt_token_ids: tuple[int, ...]

  # task_range 是任务文本 token 在 token_ids 中的左闭右开范围。
  task_range: tuple[int, int]

  # action_history_range 是历史 action token 在 token_ids 中的左闭右开范围。
  action_history_range: tuple[int, int]

  @property
  def visual_memory_count(self) -> int:
    # 视觉 memory 数量等于需要替换 embedding 的 pad token 数量。
    return len(self.visual_memory_pad_positions)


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
  # bucket 下标先转为 GUI token offset，再映射到最终 Qwen token id。
  return gui_token_id(DT_TOKEN_OFFSET_START + gui_dt_bucket_index_for_ms(dt_ms))


def build_gui_prompt(
  *,
  task_token_ids: Sequence[int],
  visual_memory_slots: Sequence[GuiVisualMemorySlot] = (),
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

  # prompt 结构从 context/task 块开始：[context_begin, task_begin, task..., task_end, visual_memory_begin, ...]。
  tokens: list[int] = [GUI_CONTEXT_BEGIN, GUI_TASK_BEGIN]

  # task_start/task_end 记录任务 token 的范围，不包含边界特殊 token。
  task_start = len(tokens)
  tokens.extend(task)
  task_end = len(tokens)
  tokens.extend([GUI_TASK_END, GUI_VISUAL_MEMORY_BEGIN])

  # 这些 side metadata 与 visual memory pad 位置一一对应。
  memory_pad_positions: list[int] = []
  frame_indices: list[int] = []
  dt_bucket_indices: list[int] = []
  dt_token_ids: list[int] = []

  # 每个历史视觉槽位写成：frame_hidden, frame_dt, dt_token, frame_memory_pad, frame_sep。
  for ordinal, slot in enumerate(visual_memory_slots):
    # 未显式传 frame_index 时，使用当前槽位序号作为稳定默认位置。
    frame_index = ordinal if slot.frame_index is None else _validate_non_negative_int(slot.frame_index, "frame_index")

    # dt_ms 同时进入文本 token 和 bridge 的 side metadata。
    dt_bucket = gui_dt_bucket_index_for_ms(slot.dt_ms)
    dt_token = gui_token_id(DT_TOKEN_OFFSET_START + dt_bucket)

    tokens.extend([GUI_FRAME_HIDDEN, GUI_FRAME_DT, dt_token])
    # pad 位置会在模型 forward 中替换成 VisualMemoryBridge 输出的 embedding。
    memory_pad_positions.append(len(tokens))
    tokens.append(GUI_FRAME_MEMORY_PAD)
    tokens.append(GUI_FRAME_SEP)
    frame_indices.append(frame_index)
    dt_bucket_indices.append(dt_bucket)
    dt_token_ids.append(dt_token)

  tokens.append(GUI_VISUAL_MEMORY_END)

  # 当前图像块用于 Qwen 原生视觉路径；只有显式要求或存在 current_image token 时才写入。
  if include_current_image_block or current_image:
    tokens.append(GUI_CURRENT_IMAGE_BEGIN)
    tokens.extend(current_image)
    tokens.append(GUI_CURRENT_IMAGE_END)

  # 动作历史位于视觉上下文之后，表示此前 assistant 已输出过的 GUI action token。
  tokens.append(GUI_ACTION_HISTORY_BEGIN)
  action_history_start = len(tokens)
  tokens.extend(action_history)
  action_history_end = len(tokens)
  tokens.extend([GUI_ACTION_HISTORY_END, GUI_CONTEXT_END])

  # 返回 token 序列和所有需要模型侧对齐的范围/side metadata。
  return GuiPrompt(
    token_ids=tuple(tokens),
    visual_memory_pad_positions=tuple(memory_pad_positions),
    frame_indices=tuple(frame_indices),
    dt_bucket_indices=tuple(dt_bucket_indices),
    dt_token_ids=tuple(dt_token_ids),
    task_range=(task_start, task_end),
    action_history_range=(action_history_start, action_history_end),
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
