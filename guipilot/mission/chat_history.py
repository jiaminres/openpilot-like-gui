"""A live execution prefix: text transcript + volatile, causally closed observations."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future

import torch

from guipilot.capture.preprocess import rgb_to_yuv420_6ch
from guipilot.data.intent_memory import IntentRequest, memory_ids, summary_reservation
from guipilot.data.session_training import TRAINING_SUBTASK_RETAIN_TOKENS, TRAINING_SUBTASK_OLDER_FRAMES
from guipilot.inference.conversation import (
    encode_raw_text, history_observation_parts, history_turn_ids, message_ids, system_message_ids,
    task_message_parts, tool_response_message_ids,
)
from guipilot.mission.dialogue import Message
from guipilot.mission.history import History, Turn
from guipilot.subtask_text import visible_intent


class ChatHistory(History):
    """Hold one live thread. A new user message is an append, never a prefix rewrite."""

    def __init__(self, config, model):
        super().__init__(config, model)
        self.fixed = self._system(config)
        self.length = len(self.fixed)
        self.task_range = (0, 0)
        self.summary = ""
        self.summary_request = None
        self.sequence = 0
        self.transcript = []

    def _system(self, config):
        return system_message_ids(self.tokenizer, config.system_prompt, schema=self.schema)

    def invalidate(self):
        self.cache, self.cached_turns = None, 0

    def provider(self, model, frame, cut, *, local_qwen=None):
        engine = getattr(model, "execution_prefill", None)
        if engine is not None and local_qwen is not None and self.config.use_incremental_cache:
            if engine.supports(self, frame, cut):
                return engine.provider(self, frame, cut)
            # Cannot hand a static prefix handle to DynamicCache or vice versa.
            from guipilot.inference.resident_prefill import Prefix
            if isinstance(self.cache, Prefix):
                engine.invalidate()
                self.invalidate()
        return super().provider(model, frame, cut, local_qwen=local_qwen)

    def _append(self, turn):
        self.turns.append(turn)
        self.length += len(turn.ids)

    def configure(self, config):
        self.config = config
        fixed = self._system(config)
        if fixed != self.fixed:
            delta = len(fixed) - len(self.fixed)
            self.task_range = tuple(x + delta for x in self.task_range)
            self.length += delta
            self.fixed = fixed
            self.invalidate()

    def message(self, msg: Message, *, active=False):
        """Restore only visible text; the fresh input owns the current screenshot."""
        if msg.kind == "notice":
            self.transcript.append(msg)
            return
        text = msg.content(active=active)
        if msg.user:
            left, content, right = task_message_parts(self.tokenizer, text, **self.history_options)
            self.task_range = self.length + len(left), self.length + len(left) + len(content)
            self._append(Turn(left + content + right, -1, None, kind="user", text=text))
        else:
            ids = message_ids(self.tokenizer, "assistant", encode_raw_text(self.tokenizer, text),
                              schema=self.schema)
            self._append(Turn(ids, -1, None, kind=msg.kind, text=msg.text))
            if msg.kind == "rule":
                self._append(Turn(tool_response_message_ids(self.tokenizer,
                                  encode_raw_text(self.tokenizer, "已更新本会话规则。"), schema=self.schema),
                                  -1, None, kind="tool"))
        self.transcript.append(msg)

    def expire_authorization(self, message):
        """A single turn's permission must not stay live in a warm KV prefix."""
        if message.kind not in ("once", "grant"):
            return
        for i in range(len(self.turns)-1, -1, -1):
            turn = self.turns[i]
            if turn.kind != "user":
                continue
            if turn.text == message.content(active=True):
                text = message.content()
                left, body, right = task_message_parts(self.tokenizer, text, **self.history_options)
                ids = left + body + right
                self.length += len(ids) - len(turn.ids)
                self.turns[i] = Turn(ids, -1, None, kind="user", text=text)
                self.invalidate()
            break

    def observe(self, frame, step, cut, *, encoder=None):
        self.seal(cut.executed_ids)
        # 本帧到下一次 seal 才作为历史图使用。复制 RGB，避免抓屏源复用缓冲区；
        # 已提交的 Turn 仍然只持有原来的 uint8 C6，不能保留 Future 或整张 RGB。
        clip = None
        if self.visual:
            clip = (rgb_to_yuv420_6ch(frame) if encoder is None
                    else encoder.submit(rgb_to_yuv420_6ch, frame.copy()))
        self.previous = self.sequence, clip
        self.sequence += 1

    def needs_compaction(self, executed_ids):
        if self.previous is None:
            return self.length > self.config.max_history_prefix_tokens
        tokens = history_turn_ids(self.tokenizer, assistant_token_ids=self.previous_intention_ids + executed_ids,
                                  include_visual_memory=self.visual, **self.history_options)
        return self.length + len(tokens) > self.config.max_history_prefix_tokens

    def seal(self, executed=(), *, reply=None):
        if self.previous is None:
            return
        index, clip = self.previous
        if isinstance(clip, Future):
            clip = clip.result()
        self.previous = None
        intent = self.previous_intention_ids
        self.previous_intention_ids = ()
        if reply is not None and intent:
            raise ValueError("动作意图和文字回复不能混合")
        text = ""
        kind = "action"
        if intent:
            decoded = self.tokenizer.decode(intent, skip_special_tokens=False)
            text = visible_intent(decoded)
            kind = "intent"
        if reply is not None:
            # The elapsed tail belongs to the previous physical queue, not
            # to the tool call. Give them separate assistant messages.
            if executed:
                ids = history_turn_ids(self.tokenizer, assistant_token_ids=executed,
                                       include_visual_memory=self.visual, **self.history_options)
                self._append(Turn(ids, index, clip))
                self.message(reply)
                return
            kind, text = reply.kind, reply.text
            self.transcript.append(reply)
            intent = encode_raw_text(self.tokenizer, reply.content())
        if not (intent or executed):
            return
        ids = history_turn_ids(self.tokenizer, assistant_token_ids=intent + tuple(executed),
                               include_visual_memory=self.visual, **self.history_options)
        self._append(Turn(ids, index, clip, kind=kind, text=text))
        if reply is not None and reply.kind == "rule":
            self._append(Turn(tool_response_message_ids(self.tokenizer, encode_raw_text(
                               self.tokenizer, "已更新本会话规则。"), schema=self.schema), -1, None, kind="tool"))

    def _strip(self, earlier, free):
        if not self.visual:
            return []
        before, pad, after = history_observation_parts(self.tokenizer, **self.history_options)
        slots = min(TRAINING_SUBTASK_OLDER_FRAMES, free - len(before) - len(after))
        if slots < 1:
            return []
        frames = [e for e in earlier if e.clip is not None][-slots:]
        strip = []
        for i, old in enumerate(frames):
            prefix = () if i else before
            suffix = after if i == len(frames)-1 else ()
            strip.append(Turn(prefix + (pad,) + suffix, old.index, old.clip, len(prefix), "frame"))
        return strip

    def compact(self, summarize):
        """Same training budgets, triggered only at overflow, never at a user switch."""
        cap = self.config.max_history_prefix_tokens
        if self.length <= cap:
            return False
        entries = list(self.turns)
        task_at = max(i for i, e in enumerate(entries) if e.kind == "user")
        task = entries[task_at]
        past = []
        for e in entries[:task_at]:
            if e.kind == "user":
                past.append((e.text, []))
            elif e.text and e.kind != "summary" and past:
                past[-1][1].append(e.text)
        now = entries[task_at+1:]
        boundary = max((i for i, e in enumerate(now) if e.kind == "intent"), default=0)
        old = [e.text for e in now[:boundary] if e.text and e.kind != "summary"]
        current = [e for e in now[boundary:] if e.kind != "summary"]
        capacity = cap - len(self.fixed) - len(task.ids)
        if capacity < 0:
            raise ValueError("当前系统提示词与用户指令超出历史预算")
        overhead = len(memory_ids(self.tokenizer, ""))
        limit = summary_reservation(capacity - overhead)
        summary = self.summary
        req = self.summary_request
        if past or old:
            if limit < 1:
                raise ValueError("当前任务没有足够的历史摘要空间")
            self.invalidate()
            active = next((e.text for e in current if e.kind == "intent"), "")
            req = IntentRequest.create("live", task.text, old, req, self.sequence, limit,
                                       past_tasks=past, active_intent=active)
            summary = req.rewrite(self.tokenizer, summary, summarize)
        keep = [task]
        if summary:
            ids = memory_ids(self.tokenizer, summary)
            keep.append(Turn(ids, -1, None, kind="summary"))
            capacity -= max(len(ids), overhead+limit)
            if capacity < 0:
                raise ValueError("完整摘要超过当前历史预算，保留原上下文")
        full = min(capacity, TRAINING_SUBTASK_RETAIN_TOKENS)
        if (sum(len(e.ids) for e in current) <= full
                and not any(e.kind == "frame" for e in current)):
            keep.extend(current)
        else:
            if current and current[0].kind == "intent":
                ids = memory_ids(self.tokenizer, current[0].text, current=True)
                keep.append(Turn(ids, -1, None, kind="intent", text=current[0].text))
                capacity -= len(ids)
            if capacity < 0:
                raise ValueError("当前指令、摘要和子任务意图超出历史预算")
            tail = []
            budget = min(capacity, full)
            for e in reversed(current):
                if e.kind in ("intent", "frame") or len(e.ids) > budget:
                    break
                tail.append(e)
                capacity -= len(e.ids)
                budget -= len(e.ids)
            keep.extend(self._strip(current[:len(current)-len(tail)], capacity))
            keep.extend(reversed(tail))
        self.summary = summary
        self.summary_request = req
        self.turns = deque(keep)
        self.length = len(self.fixed) + sum(len(e.ids) for e in keep)
        start = len(self.fixed) + len(task_message_parts(self.tokenizer, task.text, **self.history_options)[0])
        self.task_range = start, start + len(encode_raw_text(self.tokenizer, task.text))
        self.invalidate()
        return True


@torch.inference_mode()
def local_summary(model, config, check, prompt, limit):
    """Text-only prefill with a private KV cache; never forward an image to a remote model."""
    from guipilot.training.intent_summary import _decode, _thinking_slots
    cache = None

    def next_logits(ids):
        nonlocal cache
        check()
        tokens = torch.tensor([ids[-1:] if ids else prompt], device=config.device, dtype=torch.long)
        out = model(input_ids=tokens, use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = out.past_key_values
        return out.logits[0, -1]

    return _decode(config.tokenizer, config.device, limit, next_logits, thinking_slots=_thinking_slots(prompt))
