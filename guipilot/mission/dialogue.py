"""Text-only execution conversations. No desktop, CUDA or network dependencies.

The store and tool parser share one allow-list. In particular, never persist
raw worker events (they can contain observations, action IDs or diagnostics).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import time
import uuid

from guipilot.subtask_text import split_think


TOOLS = """【会话工具 · 只读】
需要操作时遵循键鼠协议。若只需文字答复或提问，直接输出正文并结束，等待用户。
也可单独输出一次工具调用，不与动作、意图或普通文字混用：
<tool_call>
<function=ask_user>
<parameter=kind>
question
</parameter>
<parameter=question>
下一步要做什么？
</parameter>
<parameter=options>
["继续当前任务","返回城镇"]
</parameter>
</function>
</tool_call>
ask_user 的 kind 是 question 或 rule，options 为字符串数组。rule 的每个选项须写为完整规则。
用户可自拟文字。仅当用户明确授权本会话时，下一次调用 update_system_prompt，
唯一参数 rule 必须逐字复制用户确认的规则。未授权不得改写规则。单次许可不可复用。
用户目标全部完成时调用 finish_task，唯一参数 message 为简短结果。工具参数用相同的 XML 格式。"""

_CALL = re.compile(r"<tool_call>\s*<function=(ask_user|update_system_prompt|finish_task)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"\s*<parameter=([a-z_]+)>(.*?)</parameter>", re.S)
_KINDS = {"user", "intent", "reply", "question", "rule_question", "answer",
          "grant", "once", "deny", "rule", "finish", "notice"}


def clean(value, limit=8192):
    if (not isinstance(value, str) or not value.strip() or len(value) > limit
            or any(s in value for s in ("<|", "\x00", "\ufffd", "<tool_call", "</tool_call", "<function=",
                                       "<parameter=", "</parameter>", "<think>", "</think>"))
            or re.search(r"</?intention\b", value, re.I)):
        raise ValueError("内容为空、过长或包含协议控制符")
    value.encode("utf-8")
    return value.strip()


@dataclass(frozen=True)
class Message:
    kind: str
    text: str
    options: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError("未知对话类型")
        limit = 512 if self.kind in ("rule", "grant", "once") else 8192
        object.__setattr__(self, "text", clean(self.text, limit))
        if not isinstance(self.options, (tuple, list)) or len(self.options) > 6:
            raise ValueError("询问选项必须为至多六项的列表")
        opts = tuple(clean(o, 240) for o in self.options)
        if len(set(opts)) != len(opts) or (opts and self.kind not in ("question", "rule_question")):
            raise ValueError("无效询问选项")
        object.__setattr__(self, "options", opts)

    @property
    def user(self):
        return self.kind in {"user", "answer", "grant", "once", "deny"}

    @property
    def label(self):
        return {"question": "询问", "rule_question": "本会话规则申请", "rule": "已更新本会话规则",
                "finish": "任务完成", "intent": "意图", "grant": "授权本会话", "deny": "拒绝修改",
                "once": "仅本次", "notice": "执行器"}.get(self.kind, "你" if self.user else "GuiPilot")

    def content(self, *, active=False):
        if self.kind in ("rule_question", "question"):
            kind = "rule" if self.kind == "rule_question" else "question"
            return tool_call("ask_user", kind=kind, question=self.text,
                             options=json.dumps(self.options, ensure_ascii=False))
        if self.kind == "finish":
            return tool_call("finish_task", message=self.text)
        if self.kind == "rule":
            return tool_call("update_system_prompt", rule=self.text)
        if self.kind in ("once", "grant"):
            scope = ("仅限下一次操作" if self.kind == "once" else "允许更新本会话规则") if active else "过往答复，非新授权"
            return f"{scope}：{self.text}"
        if self.kind == "deny":
            return "拒绝修改会话规则。" + self.text
        return self.text


def tool_call(name, **kwargs):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in kwargs.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def parse_reply(text: str) -> Message:
    """Accept exactly one Qwen XML call, or ordinary prose, never executable code."""
    _, text = split_think(text, allow_empty_think=True)
    match = _CALL.fullmatch(text)
    if not match:
        if text.startswith("<") or "</function>" in text:
            raise ValueError("未知或不完整的工具调用")
        return Message("reply", text)
    name, body = match.groups()
    values = {}
    pos = 0
    while body[pos:].strip():
        param = _PARAM.match(body, pos)
        if not param or param[1] in values:
            raise ValueError("工具参数损坏或重复")
        values[param[1]] = clean(param[2])
        pos = param.end()
    if name == "ask_user" and values.keys() in ({"kind", "question"}, {"kind", "question", "options"}):
        if values["kind"] not in ("question", "rule"):
            raise ValueError("未知询问类型")
        options = json.loads(values.get("options", "[]"))
        return Message("question" if values["kind"] == "question" else "rule_question", values["question"], options)
    if name == "finish_task" and values.keys() == {"message"}:
        return Message("finish", values["message"])
    if name == "update_system_prompt" and values.keys() == {"rule"}:
        return Message("rule", values["rule"])
    raise ValueError("工具参数与声明不符")


@dataclass
class Conversation:
    scene: str
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    title: str = "新会话"
    messages: list[Message] = field(default_factory=list)
    revision: int = 0
    updated: float = 0

    @property
    def last(self):
        return self.messages[-1] if self.messages else None

    @property
    def rules(self):
        # Only the last confirmed update is effective. Previous versions stay
        # in the transcript, never as simultaneous conflicting system rules.
        return next((m.text for m in reversed(self.messages) if m.kind == "rule"), "")

    def system(self):
        from guipilot.recorder.prompt_templates import RECORDING_PROMPT_TEMPLATES, recording_system_prompt
        if not self.scene.strip() or "<|" in self.scene or "\x00" in self.scene:
            raise ValueError("请提供有效场景提示词")
        base = recording_system_prompt(self.scene)
        # 原版录制模板与训练样本逐字对齐。解析工具的能力独立于提示词本身；
        # 通用会话仍附上工具用法，已经明确授权的会话规则始终生效。
        is_recording_template = base in RECORDING_PROMPT_TEMPLATES.values()
        if self.rules:
            base += "\n\n【本会话授权规则】\n" + self.rules
        return base if is_recording_template else base + "\n\n" + TOOLS

    def append(self, message: Message):
        prev = self.last
        kind = message.kind
        if not prev and kind != "user":
            raise ValueError("第一条消息必须是用户指令")
        if kind in ("grant", "once", "deny") and prev.kind != "rule_question":
            raise ValueError("没有待处理的规则询问")
        if kind == "answer" and prev.kind != "question":
            raise ValueError("没有待回答的问题")
        if kind == "rule" and (prev.kind != "grant" or prev.text != message.text):
            raise ValueError("禁止修改未经用户逐字确认的会话规则")
        if kind == "user" and not self.messages and self.title == "新会话":
            self.title = " ".join(message.text.split())[:32]
        self.messages.append(message)

    def payload(self):
        return asdict(self)

    @classmethod
    def from_payload(cls, payload):
        obj = cls(payload["scene"], uid=payload["uid"], title=clean(payload["title"], 100),
                  revision=int(payload["revision"]), updated=float(payload["updated"]))
        if not re.fullmatch("[0-9a-f]{32}", obj.uid) or not isinstance(obj.scene, str):
            raise ValueError("会话格式错误")
        for row in payload["messages"]:
            obj.append(Message(**row))
        obj.title = payload["title"]
        return obj


class ConversationStore:
    """Local per-user store. SQLite transactions prevent lost writes from two workbenches."""
    def __init__(self, directory: Path):
        self.path = directory / "conversations.sqlite3"

    def _db(self):
        import sqlite3
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=1)
        db.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, "
                   "updated REAL, rev INTEGER, body TEXT NOT NULL)")
        return db

    def listing(self):
        from contextlib import closing
        if not self.path.exists():
            return []
        with closing(self._db()) as db:
            return db.execute("SELECT id,title FROM chats ORDER BY updated DESC").fetchall()

    def load(self, uid):
        from contextlib import closing
        with closing(self._db()) as db:
            row = db.execute("SELECT body FROM chats WHERE id=?", (uid,)).fetchone()
            if not row:
                raise ValueError("会话已被删除")
            obj = Conversation.from_payload(json.loads(row[0]))
            if obj.uid != uid:
                raise ValueError("会话编号不一致")
            return obj

    def save(self, chat):
        from contextlib import closing
        rev, now = chat.revision + 1, time.time()
        body = json.dumps(dict(chat.payload(), revision=rev, updated=now), ensure_ascii=False, allow_nan=False)
        with closing(self._db()) as db, db:
            if not chat.revision:
                db.execute("INSERT INTO chats VALUES(?,?,?,?,?)", (chat.uid, chat.title, now, rev, body))
            elif not db.execute("UPDATE chats SET title=?,updated=?,rev=?,body=? WHERE id=? AND rev=?",
                                (chat.title, now, rev, body, chat.uid, chat.revision)).rowcount:
                raise ValueError("会话已由另一窗口修改，请重新打开")
        chat.revision, chat.updated = rev, now

    def delete(self, chat):
        from contextlib import closing
        with closing(self._db()) as db, db:
            if not db.execute("DELETE FROM chats WHERE id=? AND rev=?", (chat.uid, chat.revision)).rowcount:
                raise ValueError("会话已更改，请重新打开")
