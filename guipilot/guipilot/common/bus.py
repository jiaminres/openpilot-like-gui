from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Message:
  # topic 是消息主题名。
  topic: str

  # payload 是该主题携带的任意业务数据。
  payload: Any

  # frame_id 标记消息对应的帧序号或控制循环步数。
  frame_id: int


class MessageBus:
  def __init__(self, history: int = 16):
    # _history 是每个 topic 保留的最大历史消息数。
    self._history = history

    # _topics 为每个 topic 懒创建一个固定长度 deque。
    self._topics: dict[str, deque[Message]] = defaultdict(lambda: deque(maxlen=history))

  def publish(self, topic: str, payload: Any, frame_id: int) -> None:
    # publish 将消息追加到对应 topic 的历史队列。
    self._topics[topic].append(Message(topic, payload, frame_id))

  def latest(self, topic: str) -> Message | None:
    # latest 返回该 topic 最新消息；没有消息时返回 None。
    q = self._topics.get(topic)
    return None if not q else q[-1]

  def history(self, topic: str) -> list[Message]:
    # history 返回该 topic 的历史快照，避免调用方直接修改内部 deque。
    return list(self._topics.get(topic, ()))
