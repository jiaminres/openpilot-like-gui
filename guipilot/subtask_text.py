"""Shared grammar for hand-written annotations, labels and visible history.

The action sequence is always supplied by the recorder. Never tokenize text
examples as actions or re-encode the two-token action pairs as free prose.
"""
from __future__ import annotations

import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
ACTION_LINE = "\n"
ASSEMBLED_ACTIONS = "\n本组完整操作："

_RESERVED = re.compile(
    r"<\||</?\s*(?:think|intention|tool_call|tool_response|function|parameter)\b|[\x00\ufffd]", re.I)


def split_think(text: str, *, allow_empty_think: bool = False,
                allow_note_only: bool = False) -> tuple[str, str]:
    """Separate one optional leading block before parsing prose, tools or actions."""
    text = text.strip()
    note = ""
    if text.startswith(THINK_OPEN):
        note, end, text = text[len(THINK_OPEN):].partition(THINK_CLOSE)
        if not end or (not note.strip() and not allow_empty_think):
            raise ValueError("推导标签必须成对且内容非空：<think>推导</think>")
        text = text.strip()
        if not text and not allow_note_only:
            raise ValueError("推导标签后还需要填写子任务意图")
    if _RESERVED.search(note) or re.search(r"</?\s*think\b", text, re.I):
        raise ValueError("请勿嵌套标签或填写消息、工具及旧版意图标签")
    return note.strip(), text


def split_subtask(text: str) -> tuple[str, str]:
    """Return (optional derivation, visible intent). The caller owns the raw draft."""
    # 只有动作标注可以省略公开意图。普通问答和工具调用仍须有正文。
    note, text = split_think(text, allow_note_only=True)
    if _RESERVED.search(text):
        raise ValueError("意图正文不能包含消息、工具或旧版意图标签")
    if ASSEMBLED_ACTIONS in note:
        explanation, _, actions = note.partition(ASSEMBLED_ACTIONS)
        if not explanation.strip() or not actions.strip() or "\n" in actions:
            raise ValueError("本组完整操作只能放在推导末行，由当前监督组自动生成")
    return note, text


def with_assembled_actions(text: str | None, target_text: str) -> str | None:
    """Ground a worked example in the *current* supervised window.

    The annotation can contain a saved example for display. Reproject its
    last line when regrouping or moving the first supervised row. It must
    not include queued actions, a second EOS, or literal token separators.
    """
    if not text or THINK_OPEN not in text:
        return text
    note, visible = split_subtask(text)
    explanation = note.partition(ASSEMBLED_ACTIONS)[0].rstrip()
    if not target_text.startswith(" ") or "\n" in target_text or "<" in target_text:
        raise ValueError("缺少可拼接的本组新增动作短码")
    block = f"{THINK_OPEN}{explanation}{ASSEMBLED_ACTIONS}{target_text}{THINK_CLOSE}"
    return f"{block} {visible}" if visible else block


def visible_intent(text: str | None) -> str:
    return split_subtask(text)[1] if text else ""


def subtask_prefix(text: str | None, *, history: bool = False) -> str:
    """A blank annotation keeps the original action-only sequence byte-for-byte."""
    if not text or not text.strip():
        return ""
    note, intent = split_subtask(text)
    # 无公开意图时，推导与真正动作之间只换行一次；历史中连换行也不留。
    intent = " ".join(line.strip() for line in intent.splitlines() if line.strip())
    if note and not history:
        block = f"{THINK_OPEN}{note}{THINK_CLOSE}"
        return (f"{block} {intent}" if intent else block) + ACTION_LINE
    return intent + ACTION_LINE if intent else ""
