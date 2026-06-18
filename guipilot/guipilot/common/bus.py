from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Message:
  topic: str
  payload: Any
  frame_id: int


class MessageBus:
  def __init__(self, history: int = 16):
    self._history = history
    self._topics: dict[str, deque[Message]] = defaultdict(lambda: deque(maxlen=history))

  def publish(self, topic: str, payload: Any, frame_id: int) -> None:
    self._topics[topic].append(Message(topic, payload, frame_id))

  def latest(self, topic: str) -> Message | None:
    q = self._topics.get(topic)
    return None if not q else q[-1]

  def history(self, topic: str) -> list[Message]:
    return list(self._topics.get(topic, ()))
