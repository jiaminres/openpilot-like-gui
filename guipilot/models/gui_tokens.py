from __future__ import annotations

from dataclasses import dataclass

# GUI_BASE_TOKEN_ID 是 GUI 扩展词表的固定起点；所有 GUI offset 都相对该基址计算。
GUI_BASE_TOKEN_ID = 248_320

# QWEN_IM_START_TOKEN_ID 对应 <|im_start|>，用于开始一条 chat message。
QWEN_IM_START_TOKEN_ID = 248_045

# QWEN_IM_END_TOKEN_ID 对应 <|im_end|>，用于结束当前 chat message。
QWEN_IM_END_TOKEN_ID = 248_046

# QWEN_VISION_START_TOKEN_ID 对应 <|vision_start|>，用于开始一个原生视觉块。
QWEN_VISION_START_TOKEN_ID = 248_053

# QWEN_VISION_END_TOKEN_ID 对应 <|vision_end|>，用于结束一个原生视觉块。
QWEN_VISION_END_TOKEN_ID = 248_054

# QWEN_NATIVE_IMAGE_TOKEN_ID 对应 <|image_pad|> 图片占位符，不是图片起始 token。
QWEN_NATIVE_IMAGE_TOKEN_ID = 248_056

# QWEN_TOOL_RESPONSE_BEGIN_TEXT 是 Qwen 默认 tool response 文本块的开始标签和换行。
QWEN_TOOL_RESPONSE_BEGIN_TEXT = "<tool_response>\n"

# QWEN_TOOL_RESPONSE_END_TEXT 先换行再关闭 tool response 文本块。
QWEN_TOOL_RESPONSE_END_TEXT = "\n</tool_response>"

# ------------------------------ GUI 协议原始声明 ------------------------------
# 本区只声明 token 文字和对应语义值；后面的 offset、ID、范围和映射全部自动派生。

# STRUCTURE_TOKENS 的顺序直接决定固定结构 token 的 offset，禁止在中间随意插入兼容占位。
STRUCTURE_TOKENS: tuple[str, ...] = (
    # task_begin/task_end 包住当前 user 任务文本。
    "<|gui_task_begin|>",
    "<|gui_task_end|>",
    # visual_memory_begin/visual_memory_end 包住 openpilot_like 历史视觉 memory 槽位。
    "<|gui_visual_memory_begin|>",
    "<|gui_visual_memory_end|>",
    # action_step_begin/action_step_end 是一个可立即执行 action step 的唯一结构边界。
    "<|gui_action_step_begin|>",
    "<|gui_action_step_end|>",
    # frame_memory_pad 在 forward 时由 VisualMemoryBridge 输出替换为历史视觉 embedding。
    "<|gui_frame_memory_pad|>",
)

# MODE_TOKEN_ITEMS 同时声明执行层 mode 名和对应 token 文字，供正反向映射共同使用。
MODE_TOKEN_ITEMS: tuple[tuple[str, str], ...] = (
    # absolute_pointer 后面必须跟 abs_x 和 abs_y token。
    ("absolute_pointer", "<|gui_mode_abs_pointer|>"),
    # relative_mouse 后面必须跟 dx 和 dy token。
    ("relative_mouse", "<|gui_mode_rel_mouse|>"),
    # wheel 后面必须跟 wheel_x 和 wheel_y token。
    ("wheel", "<|gui_mode_wheel|>"),
)

# MODE_TOKENS 只提取 token 文字，并保持 MODE_TOKEN_ITEMS 的协议顺序。
MODE_TOKENS: tuple[str, ...] = tuple(token for _mode, token in MODE_TOKEN_ITEMS)

# KEY_TOKENS 生成 128 个键盘 token：<|gui_key_000|>..<|gui_key_127|>。
KEY_TOKENS: tuple[str, ...] = tuple(f"<|gui_key_{index:03d}|>" for index in range(128))

# MOUSE_BUTTON_TOKEN_ITEMS 统一声明执行层按钮名和固定 token 文字。
MOUSE_BUTTON_TOKEN_ITEMS: tuple[tuple[str, str], ...] = (
    # left/right/middle 对应三种标准鼠标按钮。
    ("left", "<|gui_mb_left|>"),
    ("right", "<|gui_mb_right|>"),
    ("middle", "<|gui_mb_middle|>"),
    # x1/x2 对应 Windows 常见的两个侧键。
    ("x1", "<|gui_mb_x1|>"),
    ("x2", "<|gui_mb_x2|>"),
)

# MOUSE_BUTTON_TOKENS 只提取 token 文字，并保持按钮协议顺序。
MOUSE_BUTTON_TOKENS: tuple[str, ...] = tuple(token for _button, token in MOUSE_BUTTON_TOKEN_ITEMS)

# ABS_X_TOKENS 是归一化屏幕 x 坐标的 1024 个离散桶，后缀范围 0000..1023。
ABS_X_TOKENS: tuple[str, ...] = tuple(f"<|gui_abs_x_{index:04d}|>" for index in range(1024))

# ABS_Y_TOKENS 是归一化屏幕 y 坐标的 1024 个离散桶，后缀范围 0000..1023。
ABS_Y_TOKENS: tuple[str, ...] = tuple(f"<|gui_abs_y_{index:04d}|>" for index in range(1024))

# DX_TOKENS 是相对 x 位移桶；bucket 减去 512 后得到 -512..511 的相对单位。
DX_TOKENS: tuple[str, ...] = tuple(f"<|gui_dx_{index:04d}|>" for index in range(1024))

# DY_TOKENS 是相对 y 位移桶；bucket 减去 512 后得到 -512..511 的相对单位。
DY_TOKENS: tuple[str, ...] = tuple(f"<|gui_dy_{index:04d}|>" for index in range(1024))

# range(-32, 33) 是左闭右开区间，实际生成 -32..32 共 65 个滚轮值。
WHEEL_VALUES: tuple[int, ...] = tuple(range(-32, 33))

# WHEEL_X_TOKENS 直接把水平滚轮 detent 值写入 token 后缀。
WHEEL_X_TOKENS: tuple[str, ...] = tuple(f"<|gui_wheel_x_{value:+03d}|>" for value in WHEEL_VALUES)

# WHEEL_Y_TOKENS 直接把垂直滚轮 detent 值写入 token 后缀。
WHEEL_Y_TOKENS: tuple[str, ...] = tuple(f"<|gui_wheel_y_{value:+03d}|>" for value in WHEEL_VALUES)

# DT_BUCKETS_MS 按升序声明动作时间间隔桶，历史稀疏抽样最长 3000ms 可由一个 token 表达。
DT_BUCKETS_MS: tuple[int, ...] = (
    8,
    16,
    25,
    33,
    50,
    67,
    100,
    150,
    200,
    300,
    500,
    750,
    1_000,
    1_500,
    2_000,
    2_500,
    3_000,
)

# DT_TOKENS 根据毫秒值生成文字，例如 8 -> <|gui_dt_008ms|>、3000 -> <|gui_dt_3000ms|>。
DT_TOKENS: tuple[str, ...] = tuple(f"<|gui_dt_{milliseconds:03d}ms|>" for milliseconds in DT_BUCKETS_MS)

# INTENTION_BEGIN_TOKEN 开始 assistant 在 action 前输出的自然语言意图。
INTENTION_BEGIN_TOKEN = "<intention>"

# INTENTION_END_TOKEN 结束自然语言意图，后续紧接 action step token。
INTENTION_END_TOKEN = "</intention>"

# INTENTION_TOKENS 固定保持 begin/end 顺序，供 ID 批量派生。
INTENTION_TOKENS: tuple[str, ...] = (INTENTION_BEGIN_TOKEN, INTENTION_END_TOKEN)

# RESERVED_TOKENS 完整保留 200 个未来协议扩展位置，当前不承载业务语义。
RESERVED_TOKENS: tuple[str, ...] = tuple(f"<|gui_reserved_{index:03d}|>" for index in range(200))

# GUI_TOKEN_SEGMENTS 是词表布局的唯一顺序来源；新增或移动协议段只修改此表及对应原始声明。
GUI_TOKEN_SEGMENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # 固定结构边界最先分配，便于人工识别低 offset token。
    ("structure", STRUCTURE_TOKENS),
    # mode 紧随结构段，供 action parser 快速判断后续参数语义。
    ("mode", MODE_TOKENS),
    # 键盘和鼠标按钮组成离散键鼠保持态段。
    ("keyboard", KEY_TOKENS),
    ("mouse_button", MOUSE_BUTTON_TOKENS),
    # 绝对坐标 x/y 各占 1024 个连续 token。
    ("abs_x", ABS_X_TOKENS),
    ("abs_y", ABS_Y_TOKENS),
    # 相对位移 dx/dy 各占 1024 个连续 token。
    ("dx", DX_TOKENS),
    ("dy", DY_TOKENS),
    # 水平和垂直滚轮各占 65 个连续 token。
    ("wheel_x", WHEEL_X_TOKENS),
    ("wheel_y", WHEEL_Y_TOKENS),
    # 时间、意图和预留段放在数值 action 段之后。
    ("dt", DT_TOKENS),
    ("intention", INTENTION_TOKENS),
    ("reserved", RESERVED_TOKENS),
)

# ------------------------------ 自动派生布局 ------------------------------

# GUI_ADDED_TOKENS 按 GUI_TOKEN_SEGMENTS 顺序展平，tuple 下标就是 token 的 GUI offset。
GUI_ADDED_TOKENS: tuple[str, ...] = tuple(
    # token 是当前 segment 中的单个 token 文字。
    token
    # 外层遍历固定 segment 顺序，不使用 segment_name 参与数值计算。
    for _segment_name, segment_tokens in GUI_TOKEN_SEGMENTS
    # 内层保持每个 segment 自身声明顺序。
    for token in segment_tokens
)

# GUI_SEGMENT_START_OFFSETS 记录每段首 token 相对 GUI_BASE_TOKEN_ID 的 offset。
GUI_SEGMENT_START_OFFSETS: dict[str, int] = {
    # 当前段起点等于所有前置段 token 数之和。
    segment_name: sum(len(previous_tokens) for _name, previous_tokens in GUI_TOKEN_SEGMENTS[:segment_index])
    # enumerate 提供当前段下标，切片仅用于启动期构造一次小型布局表。
    for segment_index, (segment_name, _segment_tokens) in enumerate(GUI_TOKEN_SEGMENTS)
}

# GUI_TOKEN_OFFSET_BY_TEXT 提供 token 文字到 GUI 局部 offset 的唯一索引。
GUI_TOKEN_OFFSET_BY_TEXT: dict[str, int] = {
    # enumerate 的 offset 与 GUI_ADDED_TOKENS 的最终顺序严格一致。
    token: offset for offset, token in enumerate(GUI_ADDED_TOKENS)
}

# GUI_TOKEN_ID_BY_TEXT 把局部 offset 加上 Qwen GUI 基址，得到模型使用的最终 token ID。
GUI_TOKEN_ID_BY_TEXT: dict[str, int] = {
    # 所有业务调用方都应复用该映射或下面派生的常量，不能重复手算 ID。
    token: GUI_BASE_TOKEN_ID + offset for token, offset in GUI_TOKEN_OFFSET_BY_TEXT.items()
}

# GUI_TOKEN_COUNT 直接取展平 token 表长度，新增 DT 等 token 时不需要人工同步总数。
GUI_TOKEN_COUNT = len(GUI_ADDED_TOKENS)

# FINAL_VOCAB_SIZE 是 Qwen 原生保留行与全部 GUI 扩展行之和。
FINAL_VOCAB_SIZE = GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT


@dataclass(frozen=True, slots=True)
class GuiTokenSchema:
    """Model-specific numeric IDs for the stable GUI token text/offset protocol."""

    base_token_id: int = GUI_BASE_TOKEN_ID
    im_start_id: int = QWEN_IM_START_TOKEN_ID
    im_end_id: int = QWEN_IM_END_TOKEN_ID
    vision_start_id: int = QWEN_VISION_START_TOKEN_ID
    vision_end_id: int = QWEN_VISION_END_TOKEN_ID
    image_pad_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1 or self.base_token_id <= 0:
            raise ValueError("Unsupported GUI token schema")
        markers = (self.im_start_id, self.im_end_id, self.vision_start_id,
                   self.vision_end_id, self.image_pad_id)
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < self.base_token_id
               for v in markers) or len(set(markers)) != len(markers):
            raise ValueError("Native message/vision IDs must be distinct reserved vocabulary rows")

    @property
    def final_vocab_size(self) -> int:
        return self.base_token_id + GUI_TOKEN_COUNT

    @property
    def token_ids(self) -> dict[str, int]:
        return {token: self.base_token_id+offset for offset, token in enumerate(GUI_ADDED_TOKENS)}

    @property
    def memory_pad_id(self) -> int:
        return self.token_ids["<|gui_frame_memory_pad|>"]

    def gui_id(self, offset: int) -> int:
        if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset < GUI_TOKEN_COUNT:
            raise ValueError("GUI token offset outside protocol")
        return self.base_token_id+offset

    def remap_gui_ids(self, canonical_gui_ids) -> tuple[int, ...]:
        """Only for known GUI-only action/history arrays, NOT arbitrary text IDs."""
        return tuple(self.gui_id(int(value)-GUI_BASE_TOKEN_ID) for value in canonical_gui_ids)

    def to_dict(self) -> dict:
        return {"version": self.version, "base_token_id": self.base_token_id,
                "im_start_id": self.im_start_id, "im_end_id": self.im_end_id,
                "vision_start_id": self.vision_start_id, "vision_end_id": self.vision_end_id,
                "image_pad_id": self.image_pad_id, "final_vocab_size": self.final_vocab_size,
                "memory_pad_id": self.memory_pad_id}

    @classmethod
    def from_dict(cls, payload: dict) -> "GuiTokenSchema":
        fields = cls.__dataclass_fields__
        unknown = set(payload)-set(fields)-{"final_vocab_size", "memory_pad_id"}
        if unknown:
            raise ValueError(f"Unknown token schema fields: {sorted(unknown)}")
        result = cls(**{key: value for key, value in payload.items() if key in fields})
        if payload.get("final_vocab_size", result.final_vocab_size) != result.final_vocab_size:
            raise ValueError("Saved final vocabulary size does not match GUI protocol")
        if payload.get("memory_pad_id", result.memory_pad_id) != result.memory_pad_id:
            raise ValueError("Saved memory pad does not match GUI protocol")
        return result

# ------------------------------ 固定 ID 与范围 ------------------------------
# 当前实际 ID 对照：
# structure 248320..248326；mode 248327..248329；keyboard 248330..248457；
# mouse_button 248458..248462；abs_x 248463..249486；abs_y 249487..250510；
# dx 250511..251534（bucket 0..1023 -> 位移 -512..511）；
# dy 251535..252558（bucket 0..1023 -> 位移 -512..511）；
# wheel_x 252559..252623、wheel_y 252624..252688（数值 -32..32）；
# dt 252689..252705（8ms..3000ms）；intention 252706..252707；reserved 252708..252907。

# 结构 token ID 严格沿用 STRUCTURE_TOKENS 的声明顺序。
(
    # 248320 -> <|gui_task_begin|>。
    GUI_TASK_BEGIN_TOKEN_ID,
    # 248321 -> <|gui_task_end|>。
    GUI_TASK_END_TOKEN_ID,
    # 248322 -> <|gui_visual_memory_begin|>。
    GUI_VISUAL_MEMORY_BEGIN_TOKEN_ID,
    # 248323 -> <|gui_visual_memory_end|>。
    GUI_VISUAL_MEMORY_END_TOKEN_ID,
    # 248324 -> <|gui_action_step_begin|>。
    GUI_ACTION_STEP_BEGIN_TOKEN_ID,
    # 248325 -> <|gui_action_step_end|>。
    GUI_ACTION_STEP_END_TOKEN_ID,
    # 248326 -> <|gui_frame_memory_pad|>。
    GUI_FRAME_MEMORY_PAD_ID,
) = tuple(GUI_TOKEN_ID_BY_TEXT[token] for token in STRUCTURE_TOKENS)

# intention token ID 严格沿用 INTENTION_TOKENS 的声明顺序，当前分别是 252706 和 252707。
INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID = tuple(
    # 从统一 token 文字索引读取 ID，避免 DT 段长度变化后保留旧硬编码。
    GUI_TOKEN_ID_BY_TEXT[token] for token in INTENTION_TOKENS
)

# GUI_ACTION_STEP_BEGIN 是 parser/decoder/录制器共同使用的 step 起始 ID 简洁别名。
GUI_ACTION_STEP_BEGIN = GUI_ACTION_STEP_BEGIN_TOKEN_ID

# GUI_ACTION_STEP_END 是 parser/decoder/录制器共同使用的 step 结束 ID 简洁别名。
GUI_ACTION_STEP_END = GUI_ACTION_STEP_END_TOKEN_ID

# 三个 mode ID 严格按照 MODE_TOKENS 的 absolute/relative/wheel 顺序派生。
ABSOLUTE_POINTER_MODE, RELATIVE_MOUSE_MODE, WHEEL_MODE = tuple(
    GUI_TOKEN_ID_BY_TEXT[token] for token in MODE_TOKENS
)

# MODE_BY_ID 供 parser 把 mode token ID 还原为执行层 mode 名。
MODE_BY_ID: dict[int, str] = {
    # mode/token 来自同一条 MODE_TOKEN_ITEMS 声明，不维护第二份平行表。
    GUI_TOKEN_ID_BY_TEXT[token]: mode for mode, token in MODE_TOKEN_ITEMS
}

# DT_MS_BY_ID 供 parser 把 dt token ID 还原为毫秒 bucket。
DT_MS_BY_ID: dict[int, int] = dict(
    # strict=True 保证 DT_TOKENS 和 DT_BUCKETS_MS 数量不一致时启动即失败。
    zip((GUI_TOKEN_ID_BY_TEXT[token] for token in DT_TOKENS), DT_BUCKETS_MS, strict=True)
)

# DT_TOKEN_ID_BY_MS 是录制/训练编码路径使用的毫秒 bucket 到 token ID 反向索引。
DT_TOKEN_ID_BY_MS: dict[int, int] = {
    milliseconds: token_id for token_id, milliseconds in DT_MS_BY_ID.items()
}

# MOUSE_BUTTON_BY_ID 供 parser 把按钮 token ID 还原为 left/right/middle/x1/x2。
MOUSE_BUTTON_BY_ID: dict[int, str] = {
    GUI_TOKEN_ID_BY_TEXT[token]: button for button, token in MOUSE_BUTTON_TOKEN_ITEMS
}

# MOUSE_BUTTON_TOKEN_ID_BY_NAME 供录制/训练编码路径根据按钮名生成 token ID。
MOUSE_BUTTON_TOKEN_ID_BY_NAME: dict[str, int] = {
    button: token_id for token_id, button in MOUSE_BUTTON_BY_ID.items()
}

# KEY_START/KEY_END 是 128 个键盘 token 的闭区间 [248330, 248457]。
KEY_START = GUI_TOKEN_ID_BY_TEXT[KEY_TOKENS[0]]
KEY_END = GUI_TOKEN_ID_BY_TEXT[KEY_TOKENS[-1]]

# ABS_X_START/ABS_X_END 是绝对 x 坐标 token 的闭区间 [248463, 249486]。
ABS_X_START = GUI_TOKEN_ID_BY_TEXT[ABS_X_TOKENS[0]]
ABS_X_END = GUI_TOKEN_ID_BY_TEXT[ABS_X_TOKENS[-1]]

# ABS_Y_START/ABS_Y_END 是绝对 y 坐标 token 的闭区间 [249487, 250510]。
ABS_Y_START = GUI_TOKEN_ID_BY_TEXT[ABS_Y_TOKENS[0]]
ABS_Y_END = GUI_TOKEN_ID_BY_TEXT[ABS_Y_TOKENS[-1]]

# DX_START/DX_END 是相对 x 位移 token 的闭区间 [250511, 251534]。
DX_START = GUI_TOKEN_ID_BY_TEXT[DX_TOKENS[0]]
DX_END = GUI_TOKEN_ID_BY_TEXT[DX_TOKENS[-1]]

# DY_START/DY_END 是相对 y 位移 token 的闭区间 [251535, 252558]。
DY_START = GUI_TOKEN_ID_BY_TEXT[DY_TOKENS[0]]
DY_END = GUI_TOKEN_ID_BY_TEXT[DY_TOKENS[-1]]

# WHEEL_X_START/WHEEL_X_END 是水平滚轮 -32..32 的 65-token 闭区间 [252559, 252623]。
WHEEL_X_START = GUI_TOKEN_ID_BY_TEXT[WHEEL_X_TOKENS[0]]
WHEEL_X_END = GUI_TOKEN_ID_BY_TEXT[WHEEL_X_TOKENS[-1]]

# WHEEL_Y_START/WHEEL_Y_END 是垂直滚轮 -32..32 的 65-token 闭区间 [252624, 252688]。
WHEEL_Y_START = GUI_TOKEN_ID_BY_TEXT[WHEEL_Y_TOKENS[0]]
WHEEL_Y_END = GUI_TOKEN_ID_BY_TEXT[WHEEL_Y_TOKENS[-1]]

# Qwen 原生 marker 手工声明；GUI 结构和 intention marker 直接从词表声明派生。
SEQUENCE_MARKER_NAMES = {
    # Qwen chat message 的开始和结束 marker。
    QWEN_IM_START_TOKEN_ID: "<|im_start|>",
    QWEN_IM_END_TOKEN_ID: "<|im_end|>",
    # Qwen 原生视觉块的开始、结束和图片占位 marker。
    QWEN_VISION_START_TOKEN_ID: "<|vision_start|>",
    QWEN_VISION_END_TOKEN_ID: "<|vision_end|>",
    QWEN_NATIVE_IMAGE_TOKEN_ID: "<|image_pad|>",
    # GUI 结构和 intention token 已在统一词表中声明，直接展开其 ID -> 文字映射。
    **{
        GUI_TOKEN_ID_BY_TEXT[token]: token
        for token in (*STRUCTURE_TOKENS, *INTENTION_TOKENS)
    },
}


@dataclass(frozen=True, slots=True)
class GuiTokenRange:
    """描述 GUI 词表中一段连续 offset 区间。"""

    # name 是 structure/mode/keyboard 等协议段名称，仅用于索引和人工检查。
    name: str

    # start_offset 是该段首 token 相对 GUI_BASE_TOKEN_ID 的局部偏移。
    start_offset: int

    # count 是该段连续 token 数量。
    count: int

    @property
    def end_offset(self) -> int:
        # offset 使用闭区间，因此末端等于起点加数量再减 1。
        return self.start_offset + self.count - 1

    @property
    def start_id(self) -> int:
        # 最终起始 ID 等于 Qwen GUI 基址加局部起始 offset。
        return GUI_BASE_TOKEN_ID + self.start_offset

    @property
    def end_id(self) -> int:
        # 最终结束 ID 同样由 GUI 基址和闭区间 end_offset 得到。
        return GUI_BASE_TOKEN_ID + self.end_offset


@dataclass(frozen=True, slots=True)
class GuiTokenSpec:
    """描述一个 GUI token 的完整人工可读映射。"""

    # range_name 标记当前 token 属于哪个协议段。
    range_name: str

    # offset 是当前 token 在 GUI 扩展词表中的局部下标。
    offset: int

    # token_id 是模型 embedding/lm_head 实际使用的最终词表 ID。
    token_id: int

    # token 是 tokenizer 中可人工查阅的完整特殊 token 文字。
    token: str


# GUI_TOKEN_RANGES 为每个 segment 生成一条连续区间描述，顺序与 GUI_TOKEN_SEGMENTS 一致。
GUI_TOKEN_RANGES: tuple[GuiTokenRange, ...] = tuple(
    # 每个 range 的起点来自统一 segment offset 表，数量来自该段真实 token tuple。
    GuiTokenRange(
        name=segment_name,
        start_offset=GUI_SEGMENT_START_OFFSETS[segment_name],
        count=len(segment_tokens),
    )
    for segment_name, segment_tokens in GUI_TOKEN_SEGMENTS
)


def gui_token_range_name_for_offset(offset: int) -> str:
    """返回指定 GUI offset 所属的协议段名称。"""

    # 逐段检查闭区间；segment 数量很少，该函数主要服务调试和生成完整说明表。
    for token_range in GUI_TOKEN_RANGES:
        # 命中当前连续区间时直接返回稳定段名。
        if token_range.start_offset <= int(offset) <= token_range.end_offset:
            return token_range.name

    # 合法 GUI token 必须属于且只属于一个已声明 segment。
    raise ValueError(f"GUI token offset has no range: {offset}")


def gui_token_id(offset: int) -> int:
    """把 GUI offset 转成最终 Qwen 词表 token ID。"""

    # offset 必须位于完整 GUI 扩展词表的左闭右开范围 [0, GUI_TOKEN_COUNT)。
    if offset < 0 or offset >= GUI_TOKEN_COUNT:
        raise ValueError(f"GUI token offset out of range: {offset}")

    # 合法 offset 只需加固定基址即可得到最终 token ID。
    return GUI_BASE_TOKEN_ID + offset


def build_gui_added_tokens() -> list[str]:
    """按 GUI_TOKEN_SEGMENTS 的固定顺序返回完整 GUI 追加 token 表。"""

    # dict 长度小于 tuple 长度表示存在重复 token 文字，重复项会破坏固定 ID 协议。
    if len(GUI_TOKEN_OFFSET_BY_TEXT) != GUI_TOKEN_COUNT:
        raise AssertionError("GUI token table contains duplicate token text")

    # tokenizer API 接受 list；返回新 list 避免调用方修改模块级不可变 tuple。
    return list(GUI_ADDED_TOKENS)


def build_gui_token_specs() -> tuple[GuiTokenSpec, ...]:
    """生成完整 GUI token 对照表：range/offset/token_id/token。"""

    # enumerate 同时得到稳定 offset 和 token 文字，再补齐段名与最终 token ID。
    return tuple(
        GuiTokenSpec(
            # range_name 让人工导出的表可按协议段分组查看。
            range_name=gui_token_range_name_for_offset(offset),
            # offset 保留 GUI 局部坐标，方便 parser/debug 输出。
            offset=offset,
            # token_id 是加入 Qwen 基址后的模型词表坐标。
            token_id=GUI_BASE_TOKEN_ID + offset,
            # token 保存 tokenizer 中实际注册的特殊 token 文字。
            token=token,
        )
        for offset, token in enumerate(GUI_ADDED_TOKENS)
    )


def build_token_id_map() -> dict[str, int]:
    """构造 token 字符串到最终 token ID 的映射。"""

    # 返回副本，避免外部修改模块级 GUI_TOKEN_ID_BY_TEXT。
    return dict(GUI_TOKEN_ID_BY_TEXT)


def build_token_id_to_token_map() -> dict[int, str]:
    """构造最终 token ID 到 token 字符串的映射。"""

    # 反转唯一 token 文字映射，供调试输出和测试按 ID 查文字。
    return {token_id: token for token, token_id in GUI_TOKEN_ID_BY_TEXT.items()}


def empty_intention_token_ids() -> tuple[int, int]:
    """返回显式空意图的边界 token。"""

    # begin/end 之间不放文本 token，即表示人工标注的显式空 intention。
    return (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)


def extend_tokenizer_for_gui(tokenizer, *, schema: GuiTokenSchema | None = None) -> int:
    """补齐 Qwen 保留词表空洞并追加当前 GUI 协议 token。"""

    # current_len 是 tokenizer 当前可寻址 token 数，可能小于 Qwen 配置预留的 248320 行。
    schema = schema or GuiTokenSchema()
    current_len = len(tokenizer)

    # 已越过 GUI 基址说明 tokenizer 应当已经扩展过；完整校验后保持幂等返回。
    if current_len > schema.base_token_id:
        validate_gui_tokenizer_layout(tokenizer, schema=schema)
        return 0

    # added 累计本次实际注册的 gap token 和 GUI token 数量。
    added = 0

    # tokenizer 未暴露 Qwen 预留行时，先用无业务语义 gap token 补齐到固定 GUI 基址。
    if current_len < schema.base_token_id:
        # 每个 gap token 都有唯一编号，保证 tokenizer 不会去重导致 GUI 起始 ID 前移。
        gap_tokens = [f"<|gui_reserved_qwen_gap_{index:03d}|>" for index in range(schema.base_token_id - current_len)]

        # add_special_tokens 返回当前调用实际新增数量。
        added += tokenizer.add_special_tokens({"additional_special_tokens": gap_tokens})

    # 基址补齐后按唯一 segment 顺序追加全部 GUI token。
    added += tokenizer.add_special_tokens({"additional_special_tokens": build_gui_added_tokens()})

    # 注册后立即验证长度和逐 token ID，禁止带错位词表进入训练或推理。
    validate_gui_tokenizer_layout(tokenizer, schema=schema)

    # 返回实际新增数量，供调用方决定是否需要 resize embedding/lm_head。
    return added


def validate_gui_tokenizer_layout(tokenizer, *, schema: GuiTokenSchema | None = None) -> None:
    """验证 tokenizer 与当前 GUI 固定 token 协议完全一致。"""

    # 最终长度必须精确覆盖 Qwen 原生保留行和当前全部 GUI 扩展 token。
    schema = schema or GuiTokenSchema()
    if len(tokenizer) != schema.final_vocab_size:
        raise ValueError(f"Tokenizer length {len(tokenizer)} != final vocab size {schema.final_vocab_size}")

    # 逐项验证 token 文字对应的最终 ID，长度相同也不能掩盖顺序错位。
    for token, expected_id in schema.token_ids.items():
        # convert_tokens_to_ids 读取 tokenizer 实际注册 ID。
        actual_id = tokenizer.convert_tokens_to_ids(token)

        # 任一 token ID 不一致都会破坏 embedding、训练标签和 action parser 的共同协议。
        if actual_id != expected_id:
            raise ValueError(f"Token id mismatch for {token}: got {actual_id}, expected {expected_id}")
