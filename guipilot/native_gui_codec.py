"""GUI protocol text encoded by an unchanged Qwen tokenizer.

Semantic GUI IDs identify the existing recording grammar only.  They are never
model vocabulary rows in this representation.  Fragment spans are recorded as
we encode so a prose mention of a coordinate cannot accidentally acquire loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from functools import lru_cache
import re
import threading
from typing import Any, Sequence
import weakref

from guipilot.action_representation import NATIVE_HISTORY_PAD_ID


NATIVE_HISTORY_ANCHOR_ID = NATIVE_HISTORY_PAD_ID
NATIVE_HISTORY_ANCHOR_TEXT = "<|vision_pad|>"
_ENCODINGS = weakref.WeakKeyDictionary()
_ENCODINGS_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class NativeGuiSpan:
    start: int
    end: int
    text: str
    semantic_token_id: int | None = None
    kind: str = "text"

    @property
    def is_coordinate(self) -> bool:
        return self.kind == "coordinate"


@dataclass(frozen=True, slots=True)
class NativeGuiEncoding:
    token_ids: tuple[int, ...]
    spans: tuple[NativeGuiSpan, ...]
    # Fixed legacy program-entry positions are retained only for deliberate
    # legacy-style audits. Native full supervision trains ALL target positions.
    ignored_start_positions: tuple[int, ...] = ()

    @property
    def coordinate_positions(self) -> tuple[int, ...]:
        return tuple(index for span in self.spans if span.is_coordinate
                     for index in range(span.start, span.end))


@dataclass(frozen=True, slots=True)
class NativeActionTextParse:
    intention_text: str | None
    semantic_action_token_ids: tuple[int, ...]
    steps: tuple[Any, ...]
    had_message_end: bool = False

    @property
    def action_token_ids(self) -> tuple[int, ...]:
        return self.semantic_action_token_ids


def _schema(schema=None):
    if schema is None:
        from guipilot.models.gui_tokens import GuiTokenSchema
        schema = GuiTokenSchema()
    return schema


def _native_ids(tokenizer, text: str, schema) -> tuple[int, ...]:
    # Native tokenizers are immutable for this path and validated at load.
    # HF's len(tokenizer) can enumerate the full vocabulary, so doing it
    # before each fragment cache lookup makes dataset planning very slow.
    key=(schema.base_token_id,text)
    cache=None
    try:
        with _ENCODINGS_LOCK:
            cache=_ENCODINGS.get(tokenizer)
            if cache is None:
                cache=OrderedDict()
                _ENCODINGS[tokenizer]=cache
            cached=cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
    except TypeError:
        pass  # Tiny/custom tokenizer objects may be unhashable or not weakref-able.
    ids = tuple(int(token) for token in tokenizer.encode(text, add_special_tokens=False))
    if any(token < 0 or token >= schema.base_token_id for token in ids):
        raise ValueError("native_text_v1 requires an unextended native tokenizer; GUI IDs are not model tokens")
    if text and not ids:
        raise ValueError("native tokenizer erased a nonempty GUI text fragment")
    if cache is not None:
        with _ENCODINGS_LOCK:
            cache[key]=ids
            if len(cache)>8192:
                cache.popitem(last=False)
    return ids


@lru_cache(maxsize=1)
def _semantic_text_by_id() -> dict[int,str]:
    from guipilot.models.gui_tokens import GUI_TOKEN_ID_BY_TEXT
    return {value: text for text, value in GUI_TOKEN_ID_BY_TEXT.items()}


def semantic_gui_text(token_id: int, *, schema=None) -> str:
    # Recorded actions always use the canonical semantic namespace; a
    # model-specific schema changes only legacy model rows/native boundaries.
    reverse = _semantic_text_by_id()
    try:
        return reverse[int(token_id)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"not a semantic GUI protocol ID: {token_id!r}") from exc


def _coordinate_text(text: str) -> bool:
    return re.fullmatch(r"<\|gui_(?:abs_x|abs_y|dx|dy)_\d{4}\|>", text) is not None


def encode_semantic_gui_ids(tokenizer, token_ids: Sequence[int], *, schema=None) -> NativeGuiEncoding:
    resolved = _schema(schema)
    ids: list[int] = []
    spans: list[NativeGuiSpan] = []
    for token in token_ids:
        text = semantic_gui_text(token, schema=resolved)
        fragment = _native_ids(tokenizer, text, resolved)
        start = len(ids)
        ids.extend(fragment)
        spans.append(NativeGuiSpan(start, len(ids), text, int(token),
                                   "coordinate" if _coordinate_text(text) else "action"))
    return NativeGuiEncoding(tuple(ids), tuple(spans))


def encode_assistant_target(tokenizer, *, action_token_ids: Sequence[int],
        intention_text: str | None = None, include_message_end: bool = True,
        schema=None) -> NativeGuiEncoding:
    resolved = _schema(schema)
    ids: list[int] = []
    spans: list[NativeGuiSpan] = []
    ignored: list[int] = []

    def append(text: str, kind: str, semantic_id=None, *, fixed=False):
        start = len(ids)
        ids.extend(_native_ids(tokenizer, text, resolved))
        spans.append(NativeGuiSpan(start, len(ids), text, semantic_id, kind))
        if fixed:
            ignored.extend(range(start, len(ids)))

    if intention_text is not None:
        append("<intention>", "intention_begin", fixed=True)
        append(str(intention_text), "intention_body")
        append("</intention>", "intention_end", fixed=not bool(intention_text))
        append("\n", "program_separator", fixed=True)
    actions = encode_semantic_gui_ids(tokenizer, action_token_ids, schema=resolved)
    offset = len(ids)
    ids.extend(actions.token_ids)
    spans.extend(NativeGuiSpan(span.start + offset, span.end + offset, span.text,
                             span.semantic_token_id, span.kind) for span in actions.spans)
    first_begin = next((span for span in spans if span.text == "<|gui_action_step_begin|>"), None)
    if first_begin is not None:
        ignored.extend(range(first_begin.start, first_begin.end))
    if include_message_end:
        start = len(ids)
        ids.append(resolved.im_end_id)
        spans.append(NativeGuiSpan(start, start + 1, "<|im_end|>", kind="message_end"))
        append("\n", "program_separator", fixed=True)
    return NativeGuiEncoding(tuple(ids), tuple(spans), tuple(sorted(set(ignored))))


def parse_native_action_text(text: str, *, schema=None) -> NativeActionTextParse:
    """Parse decoded native BPE text back into the unchanged action grammar.

    Whitespace between complete tags is harmless; arbitrary prose outside the
    optional leading intention is not. No token-ID search over native pieces
    is involved, and incomplete/truncated tags fail strict parsing.
    """
    if not isinstance(text, str):
        raise TypeError("native action text must be text")
    resolved = _schema(schema)
    value = text.strip()
    had_end = value.endswith("<|im_end|>")
    if had_end:
        value = value[:-len("<|im_end|>")].rstrip()
    if "<|im_end|>" in value or "<|im_start|>" in value:
        raise ValueError("native action text contains an unexpected message boundary")
    intention = None
    if value.startswith("<intention>"):
        end = value.find("</intention>", len("<intention>"))
        if end < 0:
            raise ValueError("unterminated intention text")
        intention = value[len("<intention>"):end]
        if ("<intention>" in intention or "</intention>" in intention
                or re.search(r"<\|(?:im_start|im_end|vision_start|vision_end|image_pad|vision_pad|video_pad)\|>", intention)):
            raise ValueError("intention text contains a nested or native control boundary")
        value = value[end + len("</intention>"):].lstrip()
    actions: list[int] = []
    cursor = 0
    registry=resolved.token_ids
    for match in re.finditer(r"<\|gui_[^<>]+\|>", value):
        if value[cursor:match.start()].strip():
            raise ValueError("unexpected prose or incomplete GUI tag in action text")
        tag = match.group()
        if tag not in registry:
            raise ValueError(f"unknown GUI action tag: {tag}")
        actions.append(registry[tag])
        cursor = match.end()
    if value[cursor:].strip() or not actions:
        raise ValueError("native action text has no complete canonical action sequence")
    from guipilot.actions.parser import parse_gui_action_tokens
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID
    canonical = tuple(token-resolved.base_token_id+GUI_BASE_TOKEN_ID for token in actions)
    parsed = parse_gui_action_tokens(canonical, strict=True)
    if any(step.dt_ms is None for step in parsed.steps):
        raise ValueError("every native action step must specify its post-action hold time")
    from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK
    if any(f"gui_key_{key:03d}" not in GUI_KEY_WINDOWS_VK for step in parsed.steps for key in step.key_down_ids):
        raise ValueError("native action text uses an unmapped keyboard key")
    return NativeActionTextParse(intention, canonical, parsed.steps, had_end)
