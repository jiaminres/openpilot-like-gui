"""One interruptible user turn using the resident model. No UI or persistence."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from itertools import count
import time

from guipilot.mission.chat_history import ChatHistory, local_summary
from guipilot.mission.dialogue import Message
from guipilot.mission.runner import Progress, Stuck, Telemetry, decode_pairs
from guipilot.mission.timeline import Cut, PlanClock, describe_group
from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS


class _SingleGroupComplete(Exception):
    """A single-use grant may dispatch one complete group, never its suffix."""


class LiveConversation:
    """Keep the volatile prefix only for the bound conversation/target.

    Only the worker owns the model. The parent persists the human-readable
    messages; no cache or device state crosses the process boundary.
    """
    def __init__(self, model):
        self.model = model
        self.history = None
        self.identity = None

    def clear(self):
        engine = getattr(self.model, "execution_prefill", None)
        if engine is not None:
            engine.invalidate()
        self.history = self.identity = None

    def prepare(self, chat, config, target, check):
        if not chat.last or not chat.last.user:
            raise ValueError("需要新的用户输入才可开始执行")
        identity = (chat.uid, target)
        h = self.history
        if (h is None or self.identity != identity
                or h.transcript != chat.messages[:len(h.transcript)]):
            self.clear()
            h = ChatHistory(config, self.model)
            self.history, self.identity = h, identity
        if h.transcript:
            # Also cover cancellation while composing the previous user prefix.
            for prior in reversed(h.transcript):
                if prior.user:
                    h.expire_authorization(prior)
                    break
        h.configure(config)
        if len(h.transcript) >= len(chat.messages):
            raise ValueError("拒绝重复发送相同轮次")
        for i in range(len(h.transcript), len(chat.messages)):
            check()
            h.message(chat.messages[i], active=i == len(chat.messages)-1)
            if h.length > config.max_history_prefix_tokens:
                h.compact(lambda ids, n: local_summary(self.model, config, check, ids, n))
        return h

    def run(self, *, chat, config, target, executor, controller, capture, emit, cancel):
        timer = PlanClock(executor, cancel, emit, limits=controller.limits, decode=config.decode_config)
        check = timer.check
        h = self.prepare(chat, config, target, check)
        stats, progress = Telemetry(emit), Progress()
        contract = getattr(self.model, "sample_contract", None) or {}
        window_ms = contract.get("prediction_window_ms", DEFAULT_PREDICTION_WINDOW_MS)
        empty_replies = 0
        local = getattr(getattr(self.model, "model", None), "qwen", None)
        reply = None
        try:
            # At most one pending C6 conversion. Exit the clock first so a
            # pause releases held controls before waiting for the CPU worker.
            with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="history-frame")
                  if h.visual else nullcontext()) as encoder, timer:
                # One user instruction may require arbitrarily many observations.
                # Cancellation, a reply/tool or the safety guards end the turn.
                for step in count(1):
                    cut = timer.observe()
                    check()
                    # Commit the old interval before any potentially slow work.
                    # If compression is needed, release pending controls and
                    # reacquire a fresh image rather than acting on a stale one.
                    if h.needs_compaction(cut.executed_ids):
                        h.seal(cut.executed_ids + timer.cut_for_refresh())
                        h.compact(lambda ids, n: local_summary(self.model, config, check, ids, n))
                        emit("compacted", history_tokens=h.length)
                        cut = timer.observe()
                    else:
                        h.seal(cut.executed_ids)
                    started = time.perf_counter()
                    frame = capture()
                    check()
                    h.observe(frame, h.sequence, Cut(), encoder=encoder)
                    check()
                    stats.begin(step, started)
                    emit("context", step=step, history_tokens=h.length, pending_ms=cut.pending_ms)
                    h.check = check
                    try:
                        provider = h.provider(self.model, frame, cut, local_qwen=local.model if local else None)
                    except BaseException:
                        h.invalidate()
                        raise
                    finally:
                        h.check = None
                    first_group_ms = None

                    def accept(group):
                        nonlocal first_group_ms
                        timer.submit_group(group, step)
                        if first_group_ms is None:
                            first_group_ms = round(1000*(time.perf_counter()-started), 1)
                            emit("enqueued", step=step, ready_ms=first_group_ms)
                        if chat.last.kind == "once":
                            raise _SingleGroupComplete

                    try:
                        groups, result = decode_pairs(
                            provider, config.tokenizer, cut, config, check=check, telemetry=stats,
                            window_ms=window_ms, cold_start=step == 1,
                            dispatch=accept, allow_dialogue=True, text_only=chat.last.kind == "grant")
                    except _SingleGroupComplete:
                        timer.finish()
                        reason = "once"
                        break
                    finally:
                        del provider
                        if stats.intention_ids:
                            h.previous_intention_ids = stats.intention_ids
                            text = config.tokenizer.decode(stats.intention_ids, skip_special_tokens=False)
                            h.transcript.append(Message("intent", text.strip()))
                    stats.result(reused=h.reused, ready_ms=first_group_ms,
                                 first_ms=(round(1000*(stats.first-started), 1)
                                           if stats.first is not None else None))
                    if groups and result is None:
                        # 重复空等待已在完整组边界结束，原队列走完后再观察。
                        timer.wait_for_queue()
                    if not groups and result is None:
                        # 空 EOS 不应成为一条空消息；等已排队的操作完成，避免在
                        # 同一段 320 ms 前缀上反复预测。只归档真正发生的动作。
                        empty_replies += 1
                        timer.wait_for_queue()
                        check()
                        if executor.keys_down or executor.mouse_buttons_down:
                            h.seal(timer.cut_for_refresh())
                        if chat.last.kind == "once":
                            reason = "once"
                            break
                        if empty_replies >= 3:
                            raise Stuck("连续 3 次只输出结束符，没有新增动作。请补充指令。")
                        continue
                    empty_replies = 0
                    if not groups:
                        if result.kind == "rule" and (chat.last.kind != "grant" or result.text != chat.last.text):
                            raise Stuck("规则与本次明确授权不符，已拒绝修改")
                        if chat.last.kind == "grant" and result.kind != "rule":
                            raise Stuck("模型未返回对应的规则更新调用，本会话规则没有变化")
                        reply = result
                        reason = "finish" if reply.kind == "finish" else "waiting"
                        break
                    progress.check(frame, tuple(describe_group(g) for g in groups))
        finally:
            h.expire_authorization(chat.last)
            # The dispatcher has joined. Freeze time at the release, even
            # if a slow GPU call only returned seconds after the user paused.
            if executor.keys_down or executor.mouse_buttons_down:
                self.clear()
                raise RuntimeError("未能确认释放所有键鼠，请手动检查")
            if cancel.is_set():
                reply = None
            if timer.ledger.start is not None:
                log = timer.ledger
                occupied = bool(log.executed or log.initial.keys_down or log.initial.mouse_buttons_down)
                executed = log.close_interval(timer.released_at or timer.now())
                h.seal(executed if occupied or not reply else (), reply=reply)
            if reply:
                emit("message", step=step, message=asdict(reply))
        return reason
