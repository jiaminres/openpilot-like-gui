"""Bounded mission loop shared by the GUI and --mission CLI."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import replace
import re
import time

import numpy as np
from PIL import Image
import torch

from guipilot.actions.decoder import GuiActionLogitsRequest
from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.inference.native_action import NativeActionGenerationError
from guipilot.inference.runtime import GuiAgentRuntime
from guipilot.mission.advisor import AdviceUnavailable, Advisor
from guipilot.mission.history import History
from guipilot.mission.dialogue import parse_reply
from guipilot.mission.timeline import PlanClock, describe_group
from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN
from guipilot.window_actions import (
    WINDOW_END_ID, WindowReplyDecoder, display_key_name, is_action_head, decode_window_actions,
)
from guipilot.mission.policy import STOP_HOTKEY
from guipilot.subtask_text import THINK_OPEN_ID, THINK_CLOSE_ID, split_think
from guipilot.window_policy import PREDICTION_LEAD_MS, validate_prediction_window


class Stuck(Exception):
    """A recoverable model/scene problem. Never catch device, I/O, focus or safety errors here."""


class InvalidReply(Stuck):
    """Exactly one fresh local observation may recover a malformed message."""


class Progress:
    def __init__(self):
        self.scenes = deque(maxlen=12)
        self.invalid = 0

    def check(self, frame, signal):
        self.invalid = 0
        preview = Image.fromarray(frame).convert("L").resize((32, 18), Image.Resampling.BOX)
        thumb = np.asarray(preview, dtype=np.int16)
        self.scenes.append((thumb, signal))
        if len(self.scenes) < self.scenes.maxlen:
            return
        frames, actions = zip(*self.scenes)
        if (all(np.abs(f - frames[0]).mean() <= 2.5 for f in frames)
                and any(actions[period:] == actions[:-period] for period in (1, 2, 3))):
            raise Stuck("连续 12 次画面几乎不变，且动作重复")


def describe_control(control):
    parts = []
    if control.abs_x_norm is not None or control.abs_y_norm is not None:
        pos = ["—" if v is None else f"{v:.1%}" for v in (control.abs_x_norm, control.abs_y_norm)]
        parts.append("定位 " + ", ".join(pos))
    if control.scroll_x or control.scroll_y:
        parts.append(f"滚轮 ({control.scroll_x}, {control.scroll_y})")
    held = [display_key_name(k) for k in control.keys_down] + list(control.mouse_buttons_down)
    parts.append("按住 " + " + ".join(held) if held else "无按住键")
    return " · ".join([*parts, f"{control.duration_ms} ms"])


def intention(reply, tokenizer):
    if hasattr(reply, "intention_text"):
        return (reply.intention_text or "").strip()
    tokens = tuple(reply.token_ids)
    if not tokens or tokens[0] == GUI_ACTION_STEP_BEGIN or not hasattr(tokenizer, "decode"):
        return ""
    if GUI_ACTION_STEP_BEGIN not in tokens:
        return ""
    return tokenizer.decode(list(tokens[:tokens.index(GUI_ACTION_STEP_BEGIN)]),
                            skip_special_tokens=False).strip()


class Telemetry:
    def __init__(self, emit):
        self.emit = emit

    def begin(self, step, now):
        self.step = step
        self.start = now
        self.first = self.last = None
        self.calls = 0
        self.stream_ids = []
        self.intention_ids = ()
        self.metrics_sent = False

    def arrived(self):
        self.last = time.perf_counter()
        self.calls += 1
        if self.first is None:
            self.first = self.last
            self.emit("first", step=self.step, first_ms=round(1000*(self.first-self.start), 1))

    def result(self, tokens=None, **data):
        if self.metrics_sent:
            return
        self.metrics_sent = True
        elapsed = (self.last - self.first) if self.first is not None else 0
        n = self.calls if tokens is None else tokens
        self.emit("metrics", step=self.step, tokens=n, total_ms=round(1000*(time.perf_counter()-self.start), 1),
                  decode_tps=round((n-1)/elapsed, 2) if n > 1 and elapsed > 0 else None, **data)


def _unspaced_line(tokenizer, raw, state, thinking):
    """Repair only a complete standalone action line, never search prose.

    No event is submitted before EOS and a strict parse of the WHOLE line.
    A single optional note may precede the line. Tools, captions, markdown
    and malformed or redundant edges must not turn into partial actions.
    """
    if not raw or not hasattr(tokenizer, "encode"):
        return ()
    ids = raw
    if ids[0] == THINK_OPEN_ID:
        if not thinking or ids.count(THINK_CLOSE_ID) != 1:
            return ()
        end = ids.index(THINK_CLOSE_ID) + 1
        try:
            split_think(tokenizer.decode(ids[:end], skip_special_tokens=False), allow_note_only=True)
        except ValueError:
            return ()
        ids = ids[end:]
    line = tokenizer.decode(ids, skip_special_tokens=False)
    if raw[0] == THINK_OPEN_ID:
        if not line.startswith("\n"):
            return ()
        line = line[1:]
    if not re.fullmatch(r"[A-Za-z][^\r\n<>`]*", line) or line != line.strip():
        return ()
    candidate = " " + line
    tokens = tuple(tokenizer.encode(candidate, add_special_tokens=False))
    if not tokens or not is_action_head(tokens[0]) or tokenizer.decode(tokens, skip_special_tokens=False) != candidate:
        return ()
    try:
        return decode_window_actions((*tokens, WINDOW_END_ID), initial_state=state)
    except ValueError:
        return ()


def decode_pairs(provider, tokenizer, cut, config, *, check, telemetry,
                 dispatch=None, allow_dialogue=False, text_only=False, window_ms=None, cold_start=False):
    """One immutable reply branch: text/tool OR intent + complete action groups.

    A prose response containing example key pairs must never cause input.
    Conversely, after the first group has been accepted no trailing tool may
    take effect. A malformed continuation aborts the live queue.
    """
    thinking = getattr(config, "allow_thinking", True)
    decoder = WindowReplyDecoder(tokenizer, initial_state=cut.state, skip_redundant_edges=True,
                                 allow_thinking=thinking)
    raw, groups = [], []
    horizon = (validate_prediction_window(window_ms) + (PREDICTION_LEAD_MS if cold_start else 0)
               if window_ms is not None else None)

    def accept(group):
        if len(groups) >= config.decode_config.max_steps:
            raise InvalidReply("模型输出动作过多，拒绝截断")
        groups.append(group)
        if dispatch is not None:
            check()
            dispatch(group)
        telemetry.emit("plan", step=telemetry.step, action=describe_group(group))
        # Clock starts AFTER the known queue. Stop only between closed groups.
        # A final held state may extend beyond W (including a multi-second Hold).
        return horizon is not None and group.offset_ms + group.duration_ms >= horizon

    spaces = 0
    for _ in range(config.max_native_new_tokens):
        check()
        logits = provider(GuiActionLogitsRequest("window_full_vocabulary", tuple(raw), ()))
        check()
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("推理结果包含非有限数值")
        if not thinking and not raw and logits.numel() > THINK_OPEN_ID:
            # Qwen 原生单词元；关闭时只阻止新推导起头，不伪造空块、动作或队列前缀。
            logits = logits.clone()
            logits[THINK_OPEN_ID] = -torch.inf
        token = int(logits.argmax().item())
        telemetry.arrived()
        raw.append(token)
        telemetry.stream_ids.append(token)
        if allow_dialogue and not text_only and len(raw) == 1 and token == WINDOW_END_ID:
            # 已知队尾后直接结束：本轮没有新增操作，不是空聊天消息或完成工具调用。
            return (), None
        if text_only and len(raw) == 1 and is_action_head(token):
            raise InvalidReply("规则确认只能返回规则工具调用，未发送键鼠")
        if not text_only and token == WINDOW_END_ID and not decoder.in_actions:
            repaired = _unspaced_line(tokenizer, raw[:-1], cut.state, thinking)
            if repaired:
                accepted = [g for g in repaired if horizon is None or g.offset_ms < horizon]
                if len(accepted) > config.decode_config.max_steps:
                    raise InvalidReply("模型输出动作过多，拒绝截断")
                for item in accepted:
                    accept(item)
                return tuple(groups), ""
        if text_only or (allow_dialogue and token == WINDOW_END_ID and not decoder.in_actions):
            if token == WINDOW_END_ID:
                try:
                    answer = tokenizer.decode(raw[:-1], skip_special_tokens=False)
                    if not thinking and "<think>" in answer:
                        raise ValueError("当前已关闭推导")
                    return (), parse_reply(answer)
                except ValueError as exc:
                    raise InvalidReply(str(exc)) from exc
            continue
        # 当前原生 Qwen 词表的 220 是单独的 ASCII 空格。只在已经识别
        # 为动作后忽略，保留模型的原始 KV 和前缀，不改意图、对话或工具参数。
        if token == 220 and decoder.in_actions and not decoder.actions.reading_point:
            spaces += 1
            if spaces > 4:
                raise InvalidReply("动作中出现连续多余空格，没有可执行的参数")
            continue
        spaces = 0
        try:
            group = decoder.feed(token)
        except ValueError as exc:
            raise InvalidReply(f"动作格式不完整：{exc}") from exc
        if group is not None and decoder.intention_text and not telemetry.intention_ids:
            telemetry.intention_ids = tuple(decoder.intention_ids)
            telemetry.emit("intent", step=telemetry.step, text=decoder.intention_text)
        if group is not None:
            if accept(group):
                # A normal horizon is not a stall: observe at queue_end-320,
                # without draining the accepted tail or appending another EOS.
                return tuple(groups), tokenizer.decode(raw, skip_special_tokens=False).partition("</think>")[-1]
            # 真实选角测试出现过 65 次 Hold瞬，十几秒都在解同一张旧图。
            # 只在完整且空闲的短等待连续重复时换图，不丢掉已排入队列的时长。
            if (allow_dialogue and dispatch is not None and len(groups) >= 8
                    and group.duration_ms <= 33 and not group.state.keys_down
                    and not group.state.mouse_buttons_down
                    and all(not g.events and g.duration_ms == group.duration_ms for g in groups[-8:])):
                return tuple(groups), None
        if token == WINDOW_END_ID:
            complete = decoder.finish()
            return complete, tokenizer.decode(raw[:-1], skip_special_tokens=False).partition("</think>")[-1]
    raise InvalidReply("动作流未正常结束")


class Mission:
    """Keeps the original user goal authoritative across compaction and short rescue hints."""
    def __init__(self, *, model, executor, controller, config, capture, emit, cancel,
                 window_ms=None, advisor: Advisor):
        self.model, self.executor, self.controller = model, executor, controller
        self.base = config
        self.capture, self.emit, self.cancel = capture, emit, cancel
        self.window_ms = window_ms
        self.advisor = advisor
        self.metrics = Telemetry(emit)
        self.recent = deque(maxlen=5)
        self.progress = Progress()
        self.timer = None
        self.step = 0
        self.reason = ""
        self._reset()

    def _reset(self, hint=""):
        task = self.base.task_text
        if hint:
            task += "\n临时参考（不得改变原目标，画面不符时忽略）：" + hint
        self.config = replace(self.base, task_text=task)
        self.hint_until = self.step + 4 if hint else None
        self._reset_runtime()

    def _reset_runtime(self):
        if self.window_ms is None:
            self.runtime = GuiAgentRuntime(
                model=self.model, executor=self.executor, controller=self.controller, config=self.config,
                before_dispatch=self._legacy_plan, on_logits=self._legacy_logits,
                on_native_token=self._native_token)
        else:
            self.history = History(self.config, self.model)

    def _check(self):
        if self.timer:
            self.timer.check()
        if self.cancel.is_set():
            raise ActionPlanCancelled("已停止")
        self.executor.assert_safe_target()

    def _release(self):
        if self.timer:
            self.timer.reset()
        else:
            self.executor.release_all_best_effort()
            self.executor.drain()
        if self.executor.keys_down or self.executor.mouse_buttons_down:
            raise RuntimeError("未能确认键鼠全部释放，停止求助与后续执行")

    def _legacy_logits(self, output, kwargs):
        if self.runtime.action_representation != NATIVE_TEXT_V1:
            self.metrics.arrived()

    def _native_token(self, token):
        self.metrics.arrived()
        ids = self.metrics.stream_ids
        ids.append(token)
        if len(ids) == 1 or len(ids) % 4 == 0 or token == WINDOW_END_ID:
            self._stream()

    def _stream(self, rejected=False):
        ids = self.metrics.stream_ids
        if not ids:
            return
        try:
            text = self.config.tokenizer.decode(ids[-180:], skip_special_tokens=False)
        except (ValueError, KeyError, IndexError, UnicodeError, TypeError, OverflowError):
            text = str(ids[-24:])
        self.emit("rejected" if rejected else "stream", step=self.step, text=text[-420:])

    def _legacy_plan(self, reply):
        self._check()
        text = intention(reply, self.config.tokenizer)
        self.emit("intent", step=self.step, text=text[:500])
        if re.search("需要帮助|请求帮助|无法判断|不知道下一步|卡住了", text):
            raise Stuck("模型报告遇到困难")
        descriptions = []
        for control in reply.controls:
            if STOP_HOTKEY in map(display_key_name, (*control.keys_down, *control.keys)):
                raise ValueError("动作包含紧急停止热键")
            descriptions.append(describe_control(control))
        for action in descriptions:
            self.emit("plan", step=self.step, action=action)
        self.progress.check(self.frame, tuple(descriptions))
        self.recent.append("；".join(descriptions)[:180])
        tokens = getattr(reply, "raw_generated_token_ids", None)
        self.metrics.result(len(tokens) if tokens is not None else self.metrics.calls)

    def _legacy(self, now):
        try:
            result = self.runtime.step(self.frame, observation_started_at=now, cancel_event=self.cancel)
        except NativeActionGenerationError as exc:
            if exc.inspection.get("generation_error"):
                raise
            text = exc.inspection.get("assembled_text", "")
            if not exc.inspection.get("natural_message_end"):
                reason = "输出达到上限但未闭合消息，整条动作未执行"
            else:
                reason = "模型输出未通过动作解析，整条动作未执行"
            raise InvalidReply(reason) from exc
        self.emit("action", step=self.step, action="；".join(result.events)[:440] or "保持当前状态")

    def _window(self, cut):
        self.history.observe(self.frame, self.step, cut)
        local = getattr(getattr(self.model, "model", None), "qwen", None)
        self.emit("context", step=self.step, pending_ms=cut.pending_ms, history_tokens=self.history.length)
        self.emit("intent", step=self.step, text="")
        provider = self.history.provider(self.model, self.frame, cut,
                                         local_qwen=local.model if local is not None else None)
        groups, text = decode_pairs(provider, self.config.tokenizer, cut, self.config,
                                    check=self._check, telemetry=self.metrics,
                                    window_ms=self.window_ms, cold_start=self.step == 1)
        del provider
        self.emit("raw", step=self.step, text=text[:300])
        descriptions = tuple(describe_group(g) for g in groups)
        self.progress.check(self.frame, descriptions)
        late = self.timer.submit(groups, self.step)
        self.history.previous_intention_ids = self.metrics.intention_ids
        self.metrics.result(late_ms=late, reused=self.history.reused)
        self.recent.append("；".join(descriptions)[:180])

    def _rescue(self, issue):
        self._check()
        self.emit("stalled", step=self.step, reason=str(issue))
        try:
            if self.advisor.settings.mode != "off":
                self.emit("request", step=self.step, mode=self.advisor.settings.mode)
            # Capture only a fresh, explicitly chosen region, after releasing all inputs.
            frame = self.capture(self.step - 1) if self.advisor.settings.mode == "image" else None
            self._check()
            reply = self.advisor.consult(
                cancel=self.cancel, guard=self._check, task=self.base.task_text, frame=frame,
                recent=self.recent, reason=str(issue))
        except AdviceUnavailable as exc:
            self._check()
            self.emit("blocked", step=self.step, reason=str(exc))
            self.reason = "needs_user"
            return False
        self._check()
        self.emit("advice", step=self.step, text=reply.message, status=reply.status, used=self.advisor.used)
        if reply.status != "suggest":
            self.reason = "advisor_complete" if reply.status == "complete" else "needs_user"
            return False
        self._reset(reply.message)
        self.progress = Progress()
        return True

    def run(self, *, observations, interval_ms=0):
        with ExitStack() as stack:
            stack.callback(self.executor.release_all_best_effort)
            if self.window_ms:
                self.timer = stack.enter_context(PlanClock(
                    self.executor, self.cancel, self.emit, limits=self.controller.limits,
                    decode=self.config.decode_config))
            for index in range(observations):
                self._check()
                self.step = index + 1
                if self.hint_until and self.step > self.hint_until:
                    # The task has changed, so rebuild its prefix. Keep the physical queue alive.
                    self.config = self.base
                    self.hint_until = None
                    if self.window_ms:
                        self.history.retask(self.base)
                    else:
                        self.runtime.config = self.base
                    self.emit("hint_expired", step=self.step)
                cut = self.timer.observe() if self.timer else None
                self._check()
                start = time.perf_counter()
                self.frame = self.capture(index)
                self._check()
                self.metrics.begin(self.step, start)
                try:
                    if self.window_ms:
                        self._window(cut)
                    else:
                        self._legacy(time.monotonic())
                except Stuck as exc:
                    self._release()
                    self.metrics.result()
                    if isinstance(exc, InvalidReply):
                        self._stream(rejected=True)
                    self.progress.invalid += 1
                    if isinstance(exc, InvalidReply) and self.progress.invalid == 1 and index + 1 < observations:
                        self.emit("retry", step=self.step, reason=str(exc))
                        self._reset_runtime()
                        self.cancel.wait(.1)
                        continue
                    if not self._rescue(exc):
                        return self.reason
                if not self.timer and index + 1 < observations:
                    self.cancel.wait(interval_ms / 1000)
            if self.timer:
                self.timer.finish()
            return "observation_limit"
