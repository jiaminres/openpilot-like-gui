from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


# GUI token 被追加到 Qwen 原生词表之后，所有 GUI offset 都相对该基址计算。
GUI_BASE_TOKEN_ID = 248_320

# GUI_TOKEN_COUNT 是本文件额外追加的 GUI token 总数；修改任何分段都必须同步它。
GUI_TOKEN_COUNT = 4_606

# FINAL_VOCAB_SIZE 是 Qwen + GUI 扩展后的最终 embedding/lm_head 词表大小。
FINAL_VOCAB_SIZE = GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT

# intention token 包住 action 前的意图文本，训练时用于显式监督模型先描述意图。
INTENTION_BEGIN_TOKEN = "<intention>"
INTENTION_END_TOKEN = "</intention>"

# intention token 放在 reserved 段开头，固定 offset 方便训练/推理直接引用 token id。
INTENTION_BEGIN_OFFSET = 4_406
INTENTION_END_OFFSET = 4_407
INTENTION_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_BEGIN_OFFSET
INTENTION_END_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_END_OFFSET

# 结构 token 必须保持当前顺序；actions/parser.py 等模块通过固定 offset 读取这些 token。
STRUCTURE_TOKENS: tuple[str, ...] = (
  # GUI 上下文整体边界。
  "<|gui_context_begin|>",
  "<|gui_context_end|>",
  # 用户任务文本边界。
  "<|gui_task_begin|>",
  "<|gui_task_end|>",
  # openpilot_like 历史视觉 memory token 序列边界。
  "<|gui_visual_memory_begin|>",
  "<|gui_visual_memory_end|>",
  # 单个历史帧压缩表示、时间间隔和帧序号的语义标记。
  "<|gui_frame_hidden|>",
  "<|gui_frame_dt|>",
  "<|gui_frame_index|>",
  # 历史 action 文本/token 的上下文边界。
  "<|gui_action_history_begin|>",
  "<|gui_action_history_end|>",
  # 当前监督/推理 action 输出边界。
  "<|gui_action_begin|>",
  "<|gui_action_end|>",
  # 键盘状态列表边界；none 表示本步没有按键。
  "<|gui_keys_begin|>",
  "<|gui_keys_end|>",
  "<|gui_keys_none|>",
  # 鼠标按键状态列表边界；none 表示本步没有鼠标按键。
  "<|gui_mouse_buttons_begin|>",
  "<|gui_mouse_buttons_end|>",
  "<|gui_mouse_buttons_none|>",
  # 执行动作控制 token。
  "<|gui_noop|>",
  "<|gui_release_all|>",
  "<|gui_exec_commit|>",
  "<|gui_exec_cancel|>",
  "<|gui_exec_pause|>",
  "<|gui_exec_resume|>",
  # 当前 Qwen 原生高保真图像输入边界。
  "<|gui_current_image_begin|>",
  "<|gui_current_image_end|>",
  # 一个 action step 的边界，允许一次 assistant 输出包含多个低层操作。
  "<|gui_action_step_begin|>",
  "<|gui_action_step_end|>",
  # 历史视觉 memory pad 占位，forward 时会被 VisualMemoryBridge 输出替换。
  "<|gui_frame_memory_pad|>",
  # 多帧历史视觉 memory 之间的分隔符。
  "<|gui_frame_sep|>",
  # 保留结构位，避免未来新增结构 token 破坏后面分段 offset。
  "<|gui_reserved_struct_00|>",
)

# mode token 描述本步 action 的空间语义，例如绝对坐标、相对鼠标或滚轮。
MODE_TOKENS: tuple[str, ...] = (
  "<|gui_mode_idle|>",
  "<|gui_mode_abs_pointer|>",
  "<|gui_mode_rel_mouse|>",
  "<|gui_mode_wheel|>",
)

# 鼠标按键 token 与 Windows 常见按钮语义对应，顺序同样是固定协议的一部分。
MOUSE_BUTTON_TOKENS: tuple[str, ...] = (
  "<|gui_mb_left|>",
  "<|gui_mb_right|>",
  "<|gui_mb_middle|>",
  "<|gui_mb_x1|>",
  "<|gui_mb_x2|>",
)

# dt token 是离散时间间隔，用于表达两个关键帧/action step 之间的停留时间。
DT_TOKENS: tuple[str, ...] = (
  "<|gui_dt_008ms|>",
  "<|gui_dt_016ms|>",
  "<|gui_dt_025ms|>",
  "<|gui_dt_033ms|>",
  "<|gui_dt_050ms|>",
  "<|gui_dt_067ms|>",
  "<|gui_dt_100ms|>",
  "<|gui_dt_150ms|>",
  "<|gui_dt_200ms|>",
  "<|gui_dt_300ms|>",
  "<|gui_dt_500ms|>",
)

# frame memory pad 的固定 id 由 qwen_gui_vla.py 用来定位并替换历史视觉 embedding。
GUI_FRAME_MEMORY_PAD_ID = GUI_BASE_TOKEN_ID + 29


@dataclass(frozen=True, slots=True)
class GuiTokenRange:
  """描述 GUI 词表中一段连续 offset 区间。"""

  # name 只用于调试和文档说明，不参与 token id 计算。
  name: str

  # start_offset/count 都是相对 GUI_BASE_TOKEN_ID 的偏移。
  start_offset: int
  count: int

  @property
  def end_offset(self) -> int:
    # offset 区间是闭区间，因此末尾 offset 需要减 1。
    return self.start_offset + self.count - 1

  @property
  def start_id(self) -> int:
    # 真实 token id = Qwen 词表基址 + GUI offset。
    return GUI_BASE_TOKEN_ID + self.start_offset

  @property
  def end_id(self) -> int:
    # end_id 同样是闭区间末端 id。
    return GUI_BASE_TOKEN_ID + self.end_offset


# 分段表定义了 build_gui_added_tokens 的生成顺序，任何新增段都要同时维护这里和测试。
GUI_TOKEN_RANGES: tuple[GuiTokenRange, ...] = (
  # 0..31: 手写结构 token。
  GuiTokenRange("structure", 0, 32),
  # 32..35: action mode。
  GuiTokenRange("mode", 32, 4),
  # 36..163: 键盘 token，当前预留 128 个扫描码/虚拟键位。
  GuiTokenRange("keyboard", 36, 128),
  # 164..168: 鼠标按钮。
  GuiTokenRange("mouse_button", 164, 5),
  # 169..2216: 绝对屏幕坐标，x/y 各 1024 个离散桶。
  GuiTokenRange("abs_x", 169, 1024),
  GuiTokenRange("abs_y", 1193, 1024),
  # 2217..4264: 相对鼠标移动，dx/dy 各 1024 个离散桶。
  GuiTokenRange("dx", 2217, 1024),
  GuiTokenRange("dy", 3241, 1024),
  # 4265..4394: 滚轮 x/y，各覆盖 -32..32 共 65 个离散值。
  GuiTokenRange("wheel_x", 4265, 65),
  GuiTokenRange("wheel_y", 4330, 65),
  # 4395..4405: 时间间隔 bucket。
  GuiTokenRange("dt", 4395, 11),
  # 4406..4605: intention token 和未来扩展保留位。
  GuiTokenRange("reserved", 4406, 200),
)


def gui_token_id(offset: int) -> int:
  """把 GUI offset 转成最终 Qwen 词表 token id。"""

  # offset 必须落在本文件维护的 GUI 扩展词表范围内。
  if offset < 0 or offset >= GUI_TOKEN_COUNT:
    raise ValueError(f"GUI token offset out of range: {offset}")

  # 所有调用方只传 offset，避免在业务代码里散落 GUI_BASE_TOKEN_ID 加法。
  return GUI_BASE_TOKEN_ID + offset


def _numbered(prefix: str, count: int, width: int = 4) -> Iterable[str]:
  # 生成形如 <|gui_abs_x_0000|> 的连续离散桶 token。
  for index in range(count):
    yield f"<|{prefix}_{index:0{width}d}|>"


def build_gui_added_tokens() -> list[str]:
  """按固定 offset 顺序生成完整 GUI 追加 token 表。"""

  # tokens 的 append 顺序就是 token offset 顺序，不能随意重排。
  tokens: list[str] = []

  # 0..31: 手写结构 token。
  tokens.extend(STRUCTURE_TOKENS)

  # 32..35: action mode token。
  tokens.extend(MODE_TOKENS)

  # 36..163: 键盘 token，index 对应录制/解析侧使用的键位编号。
  tokens.extend(f"<|gui_key_{index:03d}|>" for index in range(128))

  # 164..168: 鼠标按钮 token。
  tokens.extend(MOUSE_BUTTON_TOKENS)

  # 169..4264: 坐标与相对移动 token，1024 桶用于离散化屏幕位置/位移。
  tokens.extend(_numbered("gui_abs_x", 1024))
  tokens.extend(_numbered("gui_abs_y", 1024))
  tokens.extend(_numbered("gui_dx", 1024))
  tokens.extend(_numbered("gui_dy", 1024))

  # 4265..4394: 滚轮离散值，字符串中保留正负号便于人工检查。
  tokens.extend(f"<|gui_wheel_x_{value:+03d}|>" for value in range(-32, 33))
  tokens.extend(f"<|gui_wheel_y_{value:+03d}|>" for value in range(-32, 33))

  # 4395..4405: 时间间隔 bucket。
  tokens.extend(DT_TOKENS)

  # 4406..4407: intention 标签 token。
  tokens.extend((INTENTION_BEGIN_TOKEN, INTENTION_END_TOKEN))

  # 4408..4605: 保留 token，从 2 开始是因为 reserved 段前两位已经给 intention 使用。
  tokens.extend(f"<|gui_reserved_{index:03d}|>" for index in range(2, 200))

  # 长度校验保护 offset 协议；一旦分段数量不匹配，启动/测试阶段直接失败。
  if len(tokens) != GUI_TOKEN_COUNT:
    raise AssertionError(f"GUI token table has {len(tokens)} entries, expected {GUI_TOKEN_COUNT}")

  return tokens


def build_token_id_map() -> dict[str, int]:
  """构造 token 字符串到最终 token id 的映射。"""

  # enumerate offset 后加 GUI_BASE_TOKEN_ID，得到与 tokenizer 中一致的最终 id。
  return {token: GUI_BASE_TOKEN_ID + offset for offset, token in enumerate(build_gui_added_tokens())}


def empty_intention_token_ids() -> tuple[int, int]:
  """返回空意图的边界 token，用于没有人工意图文本时仍保留 intention 槽位。"""

  return (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)


def extend_tokenizer_for_gui(tokenizer) -> int:
  """Append gap filler tokens plus GUI tokens so GUI ids start at 248320.

  Qwen3.6 config reserves text vocab rows up to 248320, while the tokenizer may
  expose fewer concrete tokens. The filler tokens are inert placeholders; GUI
  semantics start exactly at GUI_BASE_TOKEN_ID.
  """
  # current_len 是 tokenizer 当前可寻址 token 数，可能小于 Qwen 配置里的保留词表大小。
  current_len = len(tokenizer)

  # 如果 tokenizer 已经越过 GUI 基址，只允许它已经按本协议完成过扩展。
  if current_len > GUI_BASE_TOKEN_ID:
    first_gui_id = tokenizer.convert_tokens_to_ids(STRUCTURE_TOKENS[0])
    if first_gui_id == GUI_BASE_TOKEN_ID:
      return 0
    raise ValueError(f"Tokenizer length {current_len} already passed GUI base {GUI_BASE_TOKEN_ID}")

  added = 0

  # Qwen 配置保留到 GUI_BASE_TOKEN_ID，但 tokenizer 可能缺少中间 token；先填 inert gap。
  if current_len < GUI_BASE_TOKEN_ID:
    gap_tokens = [f"<|gui_reserved_qwen_gap_{index:03d}|>" for index in range(GUI_BASE_TOKEN_ID - current_len)]
    added += tokenizer.add_special_tokens({"additional_special_tokens": gap_tokens})

  # gap 补齐后追加 GUI token，确保 STRUCTURE_TOKENS[0] 正好落在 GUI_BASE_TOKEN_ID。
  gui_tokens = build_gui_added_tokens()
  added += tokenizer.add_special_tokens({"additional_special_tokens": gui_tokens})

  # 逐项验证 tokenizer 分配的 id 与本文件的静态协议一致。
  token_map = build_token_id_map()
  for token, expected_id in token_map.items():
    actual_id = tokenizer.convert_tokens_to_ids(token)
    if actual_id != expected_id:
      raise ValueError(f"Token id mismatch for {token}: got {actual_id}, expected {expected_id}")

  # 最终长度必须精确等于 Qwen 原生保留词表 + GUI 扩展词表。
  if len(tokenizer) != FINAL_VOCAB_SIZE:
    raise ValueError(f"Tokenizer length {len(tokenizer)} != final vocab size {FINAL_VOCAB_SIZE}")

  # 返回 HuggingFace tokenizer 实际新增 token 数，供调用方决定是否 resize embedding。
  return added
