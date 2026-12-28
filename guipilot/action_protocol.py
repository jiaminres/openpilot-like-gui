"""Versioned, frozen action instructions; metadata operations use stdlib only.

Legacy artifacts opt out with ``None``. Constructing the current protocol is
explicit and lazily reads the live GUI vocabulary/executor map; importing this
module or validating/restoring a saved descriptor never imports model code.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import re
from typing import Any

ACTION_PROTOCOL_FORMAT = "guipilot.action_protocol"
ACTION_PROTOCOL_VERSION = 1
ACTION_PROTOCOL_BEGIN = "【键鼠控制协议 v1】"
ACTION_PROTOCOL_END = "【键鼠控制协议结束】"
COORDINATE_TABLE_BEGIN = "【逐项鼠标坐标映射】"
COORDINATE_SYSTEM_TOKEN_LIMIT = 20_000


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(value: Any) -> str:
    return _sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False))


def _valid_hash(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_protocol_text(text: Any) -> str:
    if not isinstance(text, str) or text != text.strip() or not text:
        raise ValueError("action protocol text must be nonempty canonical text")
    if (not text.startswith(ACTION_PROTOCOL_BEGIN+"\n") or not text.endswith("\n"+ACTION_PROTOCOL_END)
            or text.count(ACTION_PROTOCOL_BEGIN) != 1 or text.count(ACTION_PROTOCOL_END) != 1):
        raise ValueError("action protocol must have one complete protocol block")
    # Real native message/vision markers would be interpreted by the tokenizer,
    # even when quoted in Markdown. They do not belong inside system prose.
    for prefix in ("<|im_", "<|vision_", "<|image_", "<|video_", "<tool_response", "</tool_response",
                   "<think", "</think", "<|gui_task_", "<|gui_visual_memory_", "<|gui_frame_memory_",
                   "<|gui_reserved_"):
        if prefix in text:
            raise ValueError("action protocol contains a native/input-only or reserved marker")
    for tag in re.findall(r"<[^<>]*>", text):
        if re.fullmatch(r"</?intention>", tag):  # Only for reading pre-v7 checkpoint receipts.
            continue
        if tag in ("<|gui_action_step_begin|>", "<|gui_action_step_end|>",
                   "<|gui_mode_abs_pointer|>", "<|gui_mode_rel_mouse|>", "<|gui_mode_wheel|>",
                   "<|gui_mb_left|>", "<|gui_mb_right|>", "<|gui_mb_middle|>",
                   "<|gui_mb_x1|>", "<|gui_mb_x2|>"):
            continue
        match = re.fullmatch(r"<\|gui_(key|abs_x|abs_y|dx|dy)_(\d+)\|>", tag)
        if match:
            family, digits = match.groups()
            if len(digits) == (3 if family == "key" else 4) and int(digits) <= (127 if family == "key" else 1023):
                continue
        match = re.fullmatch(r"<\|gui_wheel_[xy]_([+-]\d{2})\|>", tag)
        if match and -32 <= int(match[1]) <= 32 and match[1] != "-00":
            continue
        match = re.fullmatch(r"<\|gui_dt_(\d{3,4})ms\|>", tag)
        if match and 8 <= int(match[1]) <= 3000 and match[1] == f"{int(match[1]):03d}":
            continue
        raise ValueError(f"action protocol contains an invalid or placeholder label: {tag}")
    return text


@dataclass(frozen=True, slots=True)
class ActionProtocol:
    text: str
    gui_token_schema_sha256: str
    version: int = ACTION_PROTOCOL_VERSION
    text_sha256: str = field(init=False)
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != ACTION_PROTOCOL_VERSION:
            raise ValueError("unsupported action protocol version")
        _validate_protocol_text(self.text)
        if not _valid_hash(self.gui_token_schema_sha256):
            raise ValueError("action protocol GUI schema hash is invalid")
        object.__setattr__(self, "text_sha256", _sha256(self.text))
        object.__setattr__(self, "checksum", _digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return dict(format=ACTION_PROTOCOL_FORMAT, version=self.version, text=self.text,
                    text_sha256=self.text_sha256, gui_token_schema_sha256=self.gui_token_schema_sha256)

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "checksum": self.checksum}

    @classmethod
    def from_dict(cls, value: Any) -> ActionProtocol:
        fields = {"format", "version", "text", "text_sha256", "gui_token_schema_sha256", "checksum"}
        if not isinstance(value, Mapping) or set(value) != fields or value["format"] != ACTION_PROTOCOL_FORMAT:
            raise ValueError("invalid action protocol descriptor fields/format")
        result = cls(value["text"], value["gui_token_schema_sha256"], value["version"])
        if value["text_sha256"] != result.text_sha256 or value["checksum"] != result.checksum:
            raise ValueError("action protocol text hash/checksum mismatch")
        return result


def validate_action_protocol_descriptor(value: Any) -> dict[str, Any]:
    """Normalize a saved descriptor, without silently upgrading it to current."""
    return ActionProtocol.from_dict(value).to_dict()


def validate_action_protocol_for_schema(value: ActionProtocol | Mapping[str, Any], schema) -> dict[str, Any]:
    """Verify the actual registry after schema construction, never guess it.

    Metadata-only callers use from_dict instead. This explicit second stage
    catches, for example, a well-spelled but unregistered DT009 label without
    duplicating the model's complete vocabulary in this pure module.
    """
    resolved = value if isinstance(value, ActionProtocol) else ActionProtocol.from_dict(value)
    if resolved.gui_token_schema_sha256 != _digest(schema.to_dict()):
        raise ValueError("action protocol GUI schema hash differs from the active model schema")
    registry = schema.token_ids
    for label in re.findall(r"<[^<>]*>", resolved.text):
        if label not in registry and not re.fullmatch(r"</?intention>", label):
            raise ValueError(f"action protocol label is absent from the active GUI schema: {label}")
    return resolved.to_dict()


def compose_system_prompt(domain: str, *, protocol: ActionProtocol | Mapping[str, Any] | None = None) -> str:
    """Append exactly one explicit frozen block; ``None`` preserves legacy text."""
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("system_prompt cannot be empty")
    domain = domain.strip()
    if protocol is None:
        return domain
    resolved = protocol if isinstance(protocol, ActionProtocol) else ActionProtocol.from_dict(protocol)
    if ACTION_PROTOCOL_BEGIN in domain or ACTION_PROTOCOL_END in domain:
        suffix = "\n\n"+resolved.text
        if (domain.endswith(suffix) and domain.count(ACTION_PROTOCOL_BEGIN) == 1
                and domain.count(ACTION_PROTOCOL_END) == 1 and domain[:-len(suffix)].strip()):
            return domain
        raise ValueError("system prompt already has a different or malformed action protocol")
    return domain+"\n\n"+resolved.text


@lru_cache(maxsize=16)
def _complete_coordinate_table(text: str) -> bool:
    entries = re.findall(r"<\|gui_(abs_x|abs_y|dx|dy)_(\d{4})\|>=?(-?\d+)(?=<\||\n|$)",text)
    actual = {(family,int(index)):int(value) for family,index,value in entries}
    return (len(entries)==4096 and len(actual)==4096 and all(
        actual.get((family,index)) == (index if family.startswith("abs_") else index-512)
        for family in ("abs_x","abs_y","dx","dy") for index in range(1024)))


def has_full_mouse_coordinate_protocol(value: ActionProtocol | Mapping[str, Any] | None) -> bool:
    if value is None:
        return False
    resolved = value if isinstance(value,ActionProtocol) else ActionProtocol.from_dict(value)
    return COORDINATE_TABLE_BEGIN in resolved.text and _complete_coordinate_table(resolved.text)


def validate_coordinate_system_prompt_budget(tokenizer, domain: str,
        protocol: ActionProtocol | Mapping[str, Any], *, max_system_tokens: int = COORDINATE_SYSTEM_TOKEN_LIMIT) -> dict[str, Any]:
    """Count the exact system message, including domain and Qwen envelope.

    The tokenizer is supplied by a CPU planning/runtime caller. This module
    remains tensor-free and never loads or extends a tokenizer implicitly.
    """
    if not has_full_mouse_coordinate_protocol(protocol):
        raise ValueError("mouse coordinate supervision requires the complete frozen coordinate protocol")
    if type(max_system_tokens) is not int or not 0<max_system_tokens<=COORDINATE_SYSTEM_TOKEN_LIMIT:
        raise ValueError("coordinate system-token limit must be positive and at most 20000")
    # Budget the actual message, not a hypothetical protocol-augmented one.
    prompt = domain
    count = 2+len(tokenizer.encode("system\n",add_special_tokens=False))+len(
        tokenizer.encode(prompt,add_special_tokens=False))+len(tokenizer.encode("\n",add_special_tokens=False))
    if count>max_system_tokens:
        raise ValueError(f"coordinate system prompt exceeds its token budget: {count} > {max_system_tokens}")
    return dict(system_token_count=count,max_system_tokens=max_system_tokens,
                composed_system_sha256=_sha256(prompt),coordinate_labels=4096)


def _keyboard_description(keys: Mapping[str, int], key_tokens: tuple[str, ...]) -> str:
    # The executor owns token-index -> VK. Describe its live VK values rather
    # than maintaining a second token-index -> meaning table in the prompt.
    if len(set(keys.values())) != len(keys):
        raise ValueError("action protocol cannot silently describe aliased keyboard mappings")
    named = {0x11:"Ctrl控制键", 0x12:"Alt修饰键", 0x10:"Shift上档键", 0x0D:"Enter回车键",
             0x1B:"Esc键", 0x09:"Tab制表键", 0x20:"Space空格键", 0x08:"Backspace退格键",
             0x26:"向上方向键", 0x28:"向下方向键", 0x25:"向左方向键", 0x27:"向右方向键",
             0x2E:"Delete删除键", 0x2D:"Insert插入键", 0x24:"Home键", 0x23:"End键",
             0x21:"PageUp上翻页键", 0x22:"PageDown下翻页键", 0x14:"CapsLock大小写锁定键"}
    def meaning(vk):
        if 0x41 <= vk <= 0x5A:
            return f"字母{chr(vk)}键"
        if 0x30 <= vk <= 0x39:
            return f"主键盘数字{chr(vk)}键"
        if 0x70 <= vk <= 0x7B:
            return f"F{vk-0x70+1}功能键"
        if 0x60 <= vk <= 0x69:
            return f"小键盘数字{vk-0x60}键"
        if vk not in named:
            raise ValueError("executable keyboard VK has no action protocol meaning")
        return named[vk]
    return "\n".join(f"{key_tokens[int(name.removeprefix('gui_key_'))]}={meaning(vk)}。"
                     for name,vk in sorted(keys.items()))


def window_action_protocol_text(window_ms: int) -> str:
    """Canonical window description, also available before Torch is imported."""
    from guipilot.window_actions import window_system_prompt
    from guipilot.window_policy import validate_prediction_window, PREDICTION_LEAD_MS
    return (ACTION_PROTOCOL_BEGIN + "\n双词元动作流。以首次按下、松开或滚轮为起点，合并其后"
            f"{validate_prediction_window(window_ms)}毫秒内的密集操作，通常提前{PREDICTION_LEAD_MS}毫秒观察。"
            "这是合并范围，不是定时采样。长按和等待只写一次，末状态维持到下一次操作，可超过合并范围。"
            "历史图后的动作记录到下一观察时刻。当前回复开头的动作由程序预填，"
            "表示已经安排但尚未执行的操作。沿用其结束时的按住状态，从已有短码后续写。"
            "不要重复已有动作，全组只在最后结束一次。\n"
            + window_system_prompt() + "\n" + ACTION_PROTOCOL_END)


def build_window_action_protocol(window_ms: int, *, schema=None) -> ActionProtocol:
    from guipilot.models.gui_tokens import GuiTokenSchema
    resolved = schema or GuiTokenSchema()
    protocol = ActionProtocol(window_action_protocol_text(window_ms), _digest(resolved.to_dict()))
    validate_action_protocol_for_schema(protocol, resolved)
    return protocol


def build_action_protocol(*, schema=None, supervision_scope: str | None = None,
        action_representation: str = "gui_tokens_v1") -> ActionProtocol:
    """Explicit current renderer. Lazy schema imports can load Torch, not weights.

    Before-Torch metadata/preflight callers should restore a saved descriptor
    instead. This function belongs to explicit fresh/new-input-phase planning.
    """
    from importlib import import_module
    from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY, resolve_supervision_scope
    from guipilot.action_representation import NATIVE_TEXT_V1, normalize_action_representation
    native = normalize_action_representation(action_representation) == NATIVE_TEXT_V1
    # Complete the public action package first: executor's package facade
    # otherwise reaches its safety/adapter imports while they are incomplete.
    import_module("guipilot.actions")
    from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK
    from guipilot.models.gui_tokens import (
        ABS_X_TOKENS, ABS_Y_TOKENS, DT_BUCKETS_MS, DT_TOKENS, DX_TOKENS, DY_TOKENS,
        KEY_TOKENS, MODE_TOKEN_ITEMS,
        MOUSE_BUTTON_TOKEN_ITEMS, WHEEL_X_TOKENS, WHEEL_Y_TOKENS, GuiTokenSchema,
    )
    resolved = GuiTokenSchema() if schema is None else schema
    registry = resolved.token_ids
    def tag(value):
        if value not in registry:
            raise ValueError(f"action protocol tag is absent from the GUI schema: {value}")
        return value
    modes = dict(MODE_TOKEN_ITEMS)
    mouse_names = {"left":"左","right":"右","middle":"中","x1":"侧键1","x2":"侧键2"}
    mouse = "\n".join(tag(token)+"=鼠标"+mouse_names[name]+"按钮。" for name,token in MOUSE_BUTTON_TOKEN_ITEMS)
    key_indices = sorted(int(name.removeprefix("gui_key_")) for name in GUI_KEY_WINDOWS_VK)
    if key_indices != list(range(key_indices[-1]+1)):
        raise ValueError("current executable keyboard indices must form one contiguous range")
    forbidden_keys = (f"键盘编号{key_indices[-1]+1:03d}到{len(KEY_TOKENS)-1:03d}没有当前执行映射，不输出这些标签。"
                      if key_indices[-1]+1 < len(KEY_TOKENS) else "")
    # Choose examples by semantic source values, never duplicate GUI token IDs.
    down_index = next(int(name.removeprefix("gui_key_")) for name,vk in GUI_KEY_WINDOWS_VK.items() if vk == 0x28)
    durations = "\n".join(f"{tag(token)}=先执行本段，再保持{milliseconds}毫秒。"
                           for milliseconds,token in zip(DT_BUCKETS_MS,DT_TOKENS,strict=True))
    begin, end = tag("<|gui_action_step_begin|>"), tag("<|gui_action_step_end|>")
    example = (begin+tag(DT_TOKENS[DT_BUCKETS_MS.index(150)])+tag(KEY_TOKENS[down_index])+end
               +begin+tag(DT_TOKENS[DT_BUCKETS_MS.index(100)])+end)
    body = (
        "根据任务、画面与历史输出本项目键鼠标签，不用普通click语句、JSON或Markdown。\n"
        "可直接输出动作串；也可先写一行简短意图正文，换行后输出动作串。"
        f"程序已提供的入口不要重复。每段以{begin}开始，以{end}结束；相邻动作段之间不加文字或换行，完成后正常结束本轮回复。\n"
        "每段字段顺序固定：一个DT，然后可选的模式及成对两轴，再列完整键鼠按下集合；不带模式则不移动鼠标也不滚动。"
        "键盘与鼠标按钮表示本段要保持按下的完整集合：重复列出表示继续按住，未列出的释放，空集合表示全部松开。"
        "动作段结束标签本身不松开按键；后续目标集合决定释放。先执行本段，再保持DT时长；DT不是执行前等待。位移与滚轮每段只执行一次。\n"
        "合法标签族与数字规则；下面等号左边是实际特殊标签，右边只是含义说明，不跟随标签输出：\n"
        "1. 每段只选一个DT：\n"+durations+"\n"
        "2. 可执行键盘标签逐项含义；标签表示将该键列入本段按下集合，不是输入普通字母文本：\n"
        +_keyboard_description(GUI_KEY_WINDOWS_VK,KEY_TOKENS)+"\n"+forbidden_keys+"\n"
        f"3. 鼠标按钮标签逐项含义：\n{mouse}\n拖拽的移动段继续列出同一按钮，松开用后续不列该按钮的段。\n"
        "4. 一段最多一种指针或滚轮模式，有模式时必须给出对应两轴的完整标签：\n"
        f"{tag(modes['absolute_pointer'])}=绝对指针移动，给出横向abs_x和纵向abs_y两轴坐标。\n"
        f"{tag(modes['relative_mouse'])}=相对鼠标移动，给出横向dx和纵向dy两轴位移。\n"
        f"{tag(modes['wheel'])}=滚轮操作，给出横向wheel_x和纵向wheel_y两轴格数。\n"
        f"绝对坐标如{tag(ABS_X_TOKENS[0])}=最左、{tag(ABS_X_TOKENS[-1])}=最右、"
        f"{tag(ABS_Y_TOKENS[0])}=最上、{tag(ABS_Y_TOKENS[-1])}=最下；"
        "后缀固定四位0000到1023，除以1023得到归一化坐标；视口左上为原点，X向右、Y向下，映射到当前捕获视口，不是整桌面像素。\n"
        f"相对位移后缀也是四位0000到1023，实际位移单位=后缀数值减512；{tag(DX_TOKENS[512])}与{tag(DY_TOKENS[512])}表示零位移，"
        "0513表示正1、0511表示负1。单位由执行器按视口适配，不等同于绝对桌面像素。\n"
        f"滚轮后缀是带符号两位数-32到+32，如{tag(WHEEL_X_TOKENS[32])}和{tag(WHEEL_Y_TOKENS[33])}；单位为滚轮格，不是像素。\n"
        "上述范围仅说明合法标签族，输出必须选真实完整标签，不输出范围、占位符或未定义/保留标签。"
        "不要复写程序提供的任务、图像或角色包裹；最后一个动作后正常结束回复。\n"
        "例：按向下键150毫秒，再松开并等待100毫秒：\n"+example
    )
    if native:
        body = ("动作标签是完整的协议字符串，由Qwen原生分词器编码为若干子词；不是新增的单个特殊词元。"
                "必须完整拼写标签，不输出子词ID。\n" + body.replace("实际特殊标签", "实际完整标签"))
    text = ACTION_PROTOCOL_BEGIN+"\n"+body+"\n"+ACTION_PROTOCOL_END
    if not native and resolve_supervision_scope(supervision_scope)==MOUSE_COORDINATES_ONLY:
        domain = ("你是《地下城与勇士》（DNF）的桌面操作助手。根据当前任务、截图和历史操作，"
            "判断角色选择、城镇、地下城战斗、装备、物品及任务界面。只依据可见信息行动，"
            "不虚构画面外信息，不宣称未经确认的任务完成。\n")
        sections = (
            ("绝对横向X：标签后的数为坐标桶，位置=值/1023；0为视口最左，1023为最右。",ABS_X_TOKENS,False),
            ("绝对纵向Y：标签后的数为坐标桶，位置=值/1023；0为视口最上，1023为最下。",ABS_Y_TOKENS,False),
            ("相对横向dx：标签后的数为相对位移单位；负数向左，正数向右，0不动。",DX_TOKENS,True),
            ("相对纵向dy：标签后的数为相对位移单位；负数向上，正数向下，0不动。",DY_TOKENS,True),
        )
        table = [COORDINATE_TABLE_BEGIN,
            "以下逐项写成‘真实特殊标签＋解释数值’，解释到下一标签前结束；数值对应本节轴与单位，仅为释义，不跟随标签输出。"]
        for heading,tokens,relative in sections:
            table.append(heading)
            entries = [f"{tag(token)}{index-512 if relative else index}" for index,token in enumerate(tokens)]
            table.extend("".join(entries[index:index+16]) for index in range(0,len(entries),16))
        text = ACTION_PROTOCOL_BEGIN+"\n"+domain+body+"\n"+"\n".join(table)+"\n"+ACTION_PROTOCOL_END
    for label in re.findall(r"<\|gui_[^>]+\|>", text):
        tag(label)
    result = ActionProtocol(text, _digest(resolved.to_dict()))
    validate_action_protocol_for_schema(result, resolved)
    return result
