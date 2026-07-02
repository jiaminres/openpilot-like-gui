from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# GUI token 被追加到 Qwen 原生词表之后，所有 GUI offset 都相对该基址计算。
GUI_BASE_TOKEN_ID = 248_320

# GUI_TOKEN_COUNT 是本文件额外追加的 GUI token 总数；修改任何分段都必须同步它。
GUI_TOKEN_COUNT = 4_582

# FINAL_VOCAB_SIZE 是 Qwen + GUI 扩展后的最终 embedding/lm_head 词表大小。
FINAL_VOCAB_SIZE = GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT

# Qwen chat 模板的 role 开始 token。
QWEN_IM_START_TOKEN_ID = 248_045
# Qwen chat 模板的 role 结束 token。
QWEN_IM_END_TOKEN_ID = 248_046
# Qwen 原生视觉块开始 token。
QWEN_VISION_START_TOKEN_ID = 248_053
# Qwen 原生视觉块结束 token。
QWEN_VISION_END_TOKEN_ID = 248_054
# Qwen 原生图像占位 token。
QWEN_NATIVE_IMAGE_TOKEN_ID = 248_056
# Qwen 默认 tool role 会被 chat template 渲染成 user message 内的 tool_response 块。
QWEN_TOOL_RESPONSE_BEGIN_TEXT = "<tool_response>\n"
QWEN_TOOL_RESPONSE_END_TEXT = "\n</tool_response>"

# intention token 包住 action 前的意图文本，训练时用于显式监督模型先描述意图。
INTENTION_BEGIN_TOKEN = "<intention>"
INTENTION_END_TOKEN = "</intention>"

# 结构段只保留仍参与 prompt/action 协议的 token，不再为旧 action block 留空洞。
GUI_TASK_BEGIN_OFFSET = 0
GUI_TASK_END_OFFSET = 1
GUI_VISUAL_MEMORY_BEGIN_OFFSET = 2
GUI_VISUAL_MEMORY_END_OFFSET = 3
GUI_ACTION_STEP_BEGIN_OFFSET = 4
GUI_ACTION_STEP_END_OFFSET = 5
GUI_FRAME_MEMORY_PAD_OFFSET = 6

# action mode 只表达有坐标/滚轮变化的空间语义；没有 mode 就表示本步没有坐标变化。
GUI_MODE_OFFSET_START = 7

# 后续分段从精简后的 structure/mode 段连续推导，保证没有镂空占位符。
GUI_KEY_OFFSET_START = 10
GUI_MOUSE_BUTTON_OFFSET_START = 138
GUI_ABS_X_OFFSET_START = 143
GUI_ABS_Y_OFFSET_START = 1_167
GUI_DX_OFFSET_START = 2_191
GUI_DY_OFFSET_START = 3_215
GUI_WHEEL_X_OFFSET_START = 4_239
GUI_WHEEL_Y_OFFSET_START = 4_304
GUI_DT_OFFSET_START = 4_369
GUI_INTENTION_OFFSET_START = 4_380
GUI_RESERVED_OFFSET_START = 4_382

# intention token 是正式协议段，不占用 reserved 段。
INTENTION_BEGIN_OFFSET = GUI_INTENTION_OFFSET_START
INTENTION_END_OFFSET = GUI_INTENTION_OFFSET_START + 1
INTENTION_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_BEGIN_OFFSET
INTENTION_END_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_END_OFFSET
GUI_TASK_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_TASK_BEGIN_OFFSET
GUI_TASK_END_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_TASK_END_OFFSET
GUI_VISUAL_MEMORY_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_VISUAL_MEMORY_BEGIN_OFFSET
GUI_VISUAL_MEMORY_END_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_VISUAL_MEMORY_END_OFFSET
GUI_ACTION_STEP_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_ACTION_STEP_BEGIN_OFFSET
GUI_ACTION_STEP_END_TOKEN_ID = GUI_BASE_TOKEN_ID + GUI_ACTION_STEP_END_OFFSET
GUI_FRAME_MEMORY_PAD_ID = GUI_BASE_TOKEN_ID + GUI_FRAME_MEMORY_PAD_OFFSET

SEQUENCE_MARKER_NAMES = {
    QWEN_IM_START_TOKEN_ID: "<|im_start|>",
    QWEN_IM_END_TOKEN_ID: "<|im_end|>",
    QWEN_VISION_START_TOKEN_ID: "<|vision_start|>",
    QWEN_VISION_END_TOKEN_ID: "<|vision_end|>",
    QWEN_NATIVE_IMAGE_TOKEN_ID: "<|image_pad|>",
    GUI_TASK_BEGIN_TOKEN_ID: "<|gui_task_begin|>",
    GUI_TASK_END_TOKEN_ID: "<|gui_task_end|>",
    GUI_VISUAL_MEMORY_BEGIN_TOKEN_ID: "<|gui_visual_memory_begin|>",
    GUI_VISUAL_MEMORY_END_TOKEN_ID: "<|gui_visual_memory_end|>",
    GUI_FRAME_MEMORY_PAD_ID: "<|gui_frame_memory_pad|>",
    INTENTION_BEGIN_TOKEN_ID: "<intention>",
    INTENTION_END_TOKEN_ID: "</intention>",
    GUI_ACTION_STEP_BEGIN_TOKEN_ID: "<|gui_action_step_begin|>",
    GUI_ACTION_STEP_END_TOKEN_ID: "<|gui_action_step_end|>",
}

# 结构 token 必须保持当前顺序；parser/decoder 会按固定 offset 读取 step 边界。
STRUCTURE_TOKENS: tuple[str, ...] = (
    # 用户任务文本边界。
    "<|gui_task_begin|>",
    "<|gui_task_end|>",
    # openpilot_like 历史视觉 memory token 序列边界。
    "<|gui_visual_memory_begin|>",
    "<|gui_visual_memory_end|>",
    # 一个可立即执行的 action step 边界。
    "<|gui_action_step_begin|>",
    "<|gui_action_step_end|>",
    # 历史视觉 memory pad 占位，forward 时会被 VisualMemoryBridge 输出替换。
    "<|gui_frame_memory_pad|>",
)

# mode token 描述本 step 的空间语义；无 mode 表示只更新键鼠保持态或纯等待。
MODE_TOKENS: tuple[str, ...] = (
    "<|gui_mode_abs_pointer|>",
    "<|gui_mode_rel_mouse|>",
    "<|gui_mode_wheel|>",
)

# 鼠标按键 token 与 Windows 常见按钮语义对应，顺序是固定协议的一部分。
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


@dataclass(frozen=True, slots=True)
class GuiTokenSpec:
    """描述一个 GUI token 的完整人工可读映射。"""

    # range_name 是 token 所属协议段，例如 structure/abs_x/reserved。
    range_name: str

    # offset 是相对 GUI_BASE_TOKEN_ID 的偏移。
    offset: int

    # token_id 是最终写入模型输入/输出序列的 id。
    token_id: int

    # token 是 tokenizer 中可读的特殊 token 字符串。
    token: str


# 分段表定义了 build_gui_added_tokens 的生成顺序，任何新增段都要同步维护测试。
GUI_TOKEN_RANGES: tuple[GuiTokenRange, ...] = (
    # 0..6: 精简结构 token。
    GuiTokenRange("structure", 0, 7),
    # 7..9: action mode。
    GuiTokenRange("mode", GUI_MODE_OFFSET_START, 3),
    # 10..137: 键盘 token，当前预留 128 个扫描码/虚拟键位。
    GuiTokenRange("keyboard", GUI_KEY_OFFSET_START, 128),
    # 138..142: 鼠标按钮。
    GuiTokenRange("mouse_button", GUI_MOUSE_BUTTON_OFFSET_START, 5),
    # 143..2190: 绝对屏幕坐标，x/y 各 1024 个离散桶。
    GuiTokenRange("abs_x", GUI_ABS_X_OFFSET_START, 1024),
    GuiTokenRange("abs_y", GUI_ABS_Y_OFFSET_START, 1024),
    # 2191..4238: 相对鼠标移动，dx/dy 各 1024 个离散桶。
    GuiTokenRange("dx", GUI_DX_OFFSET_START, 1024),
    GuiTokenRange("dy", GUI_DY_OFFSET_START, 1024),
    # 4239..4368: 滚轮 x/y，各覆盖 -32..32 共 65 个离散值。
    GuiTokenRange("wheel_x", GUI_WHEEL_X_OFFSET_START, 65),
    GuiTokenRange("wheel_y", GUI_WHEEL_Y_OFFSET_START, 65),
    # 4369..4379: 时间间隔 bucket。
    GuiTokenRange("dt", GUI_DT_OFFSET_START, 11),
    # 4380..4381: intention 标签 token。
    GuiTokenRange("intention", GUI_INTENTION_OFFSET_START, 2),
    # 4382..4581: 未来扩展保留位。
    GuiTokenRange("reserved", GUI_RESERVED_OFFSET_START, 200),
)


def gui_token_range_name_for_offset(offset: int) -> str:
    """返回指定 GUI offset 所属的协议段名称。"""

    # ranges 是闭区间；命中后直接返回段名。
    for token_range in GUI_TOKEN_RANGES:
        if token_range.start_offset <= int(offset) <= token_range.end_offset:
            return token_range.name

    # 没有命中说明 offset 不属于当前 GUI token 表。
    raise ValueError(f"GUI token offset has no range: {offset}")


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

    # 0..6: 精简结构 token。
    tokens.extend(STRUCTURE_TOKENS)

    # 7..9: action mode token。
    tokens.extend(MODE_TOKENS)

    # 10..137: 键盘 token，index 对应录制/解析侧使用的键位编号。
    tokens.extend(f"<|gui_key_{index:03d}|>" for index in range(128))

    # 138..142: 鼠标按钮 token。
    tokens.extend(MOUSE_BUTTON_TOKENS)

    # 143..4238: 坐标与相对移动 token，1024 桶用于离散化屏幕位置/位移。
    tokens.extend(_numbered("gui_abs_x", 1024))
    tokens.extend(_numbered("gui_abs_y", 1024))
    tokens.extend(_numbered("gui_dx", 1024))
    tokens.extend(_numbered("gui_dy", 1024))

    # 4239..4368: 滚轮离散值，字符串中保留正负号便于人工检查。
    tokens.extend(f"<|gui_wheel_x_{value:+03d}|>" for value in range(-32, 33))
    tokens.extend(f"<|gui_wheel_y_{value:+03d}|>" for value in range(-32, 33))

    # 4369..4379: 时间间隔 bucket。
    tokens.extend(DT_TOKENS)

    # 4380..4381: intention 标签 token，属于正式协议段，不占用 reserved。
    tokens.extend((INTENTION_BEGIN_TOKEN, INTENTION_END_TOKEN))

    # 4382..4581: 完整保留 200 个 reserved token，供后续协议扩展使用。
    tokens.extend(f"<|gui_reserved_{index:03d}|>" for index in range(200))

    # 长度校验保护 offset 协议；一旦分段数量不匹配，启动/测试阶段直接失败。
    if len(tokens) != GUI_TOKEN_COUNT:
        raise AssertionError(f"GUI token table has {len(tokens)} entries, expected {GUI_TOKEN_COUNT}")

    return tokens


def build_gui_token_specs() -> tuple[GuiTokenSpec, ...]:
    """生成完整 GUI token 对照表：range/offset/token_id/token。"""

    # 按 offset 顺序枚举 token，得到人工可查的稳定表。
    return tuple(
        GuiTokenSpec(
            range_name=gui_token_range_name_for_offset(offset),
            offset=offset,
            token_id=GUI_BASE_TOKEN_ID + offset,
            token=token,
        )
        for offset, token in enumerate(build_gui_added_tokens())
    )


def build_token_id_map() -> dict[str, int]:
    """构造 token 字符串到最终 token id 的映射。"""

    # enumerate offset 后加 GUI_BASE_TOKEN_ID，得到与 tokenizer 中一致的最终 id。
    return {token: GUI_BASE_TOKEN_ID + offset for offset, token in enumerate(build_gui_added_tokens())}


def build_token_id_to_token_map() -> dict[int, str]:
    """构造最终 token id 到 token 字符串的映射，方便人工查阅输出 id。"""

    # token_id -> token 是 build_token_id_map 的反向可读索引。
    return {spec.token_id: spec.token for spec in build_gui_token_specs()}


def empty_intention_token_ids() -> tuple[int, int]:
    """返回空意图的边界 token，用于没有人工意图文本时仍保留 intention 槽位。"""

    return (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)


def extend_tokenizer_for_gui(tokenizer) -> int:
    """
    追加 gap filler tokens（空隙填充 token）和 GUI tokens，
    使 GUI token 的 id 从 248320 开始。
    Qwen3.6 的配置会把文本词表行预留到 248320，
    而 tokenizer 实际暴露出来的具体 token 可能更少。
    filler tokens 是惰性的占位符；GUI 语义会严格从 GUI_BASE_TOKEN_ID 开始。
    """

    # ------------------------------ 当前词表状态 ------------------------------
    # current_len 是 tokenizer 当前可寻址 token 数，可能小于 Qwen 配置里的保留词表大小。
    current_len = len(tokenizer)

    # 如果 tokenizer 已经越过 GUI 基址，只允许它已经按本协议完成过扩展。
    if current_len > GUI_BASE_TOKEN_ID:
        first_gui_id = tokenizer.convert_tokens_to_ids(STRUCTURE_TOKENS[0])
        if first_gui_id == GUI_BASE_TOKEN_ID:
            return 0
        raise ValueError(f"Tokenizer length {current_len} already passed GUI base {GUI_BASE_TOKEN_ID}")

    added = 0

    # ------------------------------ 补齐 Qwen 保留词表空洞 ------------------------------
    # Qwen 配置保留到 GUI_BASE_TOKEN_ID，但 tokenizer 可能缺少中间 token；先填 inert gap。
    if current_len < GUI_BASE_TOKEN_ID:
        gap_tokens = [f"<|gui_reserved_qwen_gap_{index:03d}|>" for index in range(GUI_BASE_TOKEN_ID - current_len)]
        added += tokenizer.add_special_tokens({"additional_special_tokens": gap_tokens})

    # ------------------------------ 追加 GUI 协议 token ------------------------------
    # gap 补齐后追加 GUI token，确保 STRUCTURE_TOKENS[0] 正好落在 GUI_BASE_TOKEN_ID。
    gui_tokens = build_gui_added_tokens()
    added += tokenizer.add_special_tokens({"additional_special_tokens": gui_tokens})

    # ------------------------------ 校验固定 token id 协议 ------------------------------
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
