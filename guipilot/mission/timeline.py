"""Clock of already accepted plans. No model, Tk or CUDA imports.

The dispatch thread owns physical input; generation can run concurrently with
the tail of the previous plan. At most one previous tail + one new plan exist.
Only fully decoded, bounded messages are admitted, not partial model output.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import threading
import time

from guipilot.actions.control import GuiControl
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.mission.policy import STOP_HOTKEY
from guipilot.window_actions import (
    WindowGroup, WindowState, encode_window_actions, executor_key_name,
)
from guipilot.window_policy import PREDICTION_LEAD_MS


class PlanExpired(RuntimeError):
    """A deadline miss may not be followed by a burst of stale real input."""


@dataclass(frozen=True, slots=True)
class Cut:
    executed_ids: tuple[int, ...] = ()
    prefix_ids: tuple[int, ...] = ()
    state: WindowState = WindowState()  # after known assistant prefix
    pending_ms: int = 0


def group_control(group: WindowGroup, limits, decode) -> GuiControl:
    keys = group.state.keys_down
    buttons = group.state.mouse_buttons_down
    if len(keys) > decode.max_keys_per_step or len(buttons) > decode.max_mouse_buttons_per_step:
        raise ValueError("同时按下的键鼠数量超限")
    if STOP_HOTKEY in keys:
        raise ValueError("动作包含执行器的停止热键")
    control = GuiControl(keys_down=[executor_key_name(k) for k in keys],
                         mouse_buttons_down=list(buttons), duration_ms=group.duration_ms)
    for event in group.events:
        if event.kind == "absolute":
            control.abs_x_norm, control.abs_y_norm = (v / 1023 for v in event.value)
        elif event.kind == "relative":
            if max(map(abs, event.value)) > limits.max_mouse_delta:
                raise ValueError("相对鼠标位移超出执行安全限制")
            control.mouse_dx, control.mouse_dy = event.value
        elif event.kind == "wheel":
            if max(map(abs, event.value)) > limits.max_scroll:
                raise ValueError("滚轮超出执行安全限制")
            control.scroll_x, control.scroll_y = event.value
    return control


def describe_group(group):
    edges = []
    for event in group.events:
        kind, value = event.kind, event.value
        if kind in ("relative", "absolute", "wheel"):
            label = {"relative": "移动", "absolute": "定位", "wheel": "滚轮"}[kind]
            edges.append(f"{label} ({value[0]}, {value[1]})")
        else:
            if kind.startswith("button"):
                value = {"left": "左键", "right": "右键", "middle": "中键",
                         "x1": "侧键 1", "x2": "侧键 2"}[value]
            edges.append(("按下 " if kind.endswith("down") else "松开 ") + value)
    return f"{' ＋ '.join(edges) or '保持'} · {group.duration_ms} ms"


class Ledger:
    """Compose native history and assistant-prefix slices from events, not token slices."""
    def __init__(self):
        self.start = None
        self.initial = WindowState()
        self.current = WindowState()
        self.executed = []
        self.pending = deque()
        self.end = 0

    def append(self, start, groups, step):
        for group in groups:
            self.pending.append((start + group.offset_ms, group, step))
        self.end = start + groups[-1].offset_ms + groups[-1].duration_ms

    def commit(self, now):
        due, group, step = self.pending.popleft()
        self.executed.extend(replace(e, offset_ms=now - self.start) for e in group.events)
        self.current = group.state
        return due, group, step

    def observe(self, now):
        history = ()
        if self.start is not None:
            elapsed = now - self.start
            if elapsed <= 0:
                raise ValueError("观察时钟未推进")
            history = encode_window_actions(self.executed, window_ms=elapsed,
                                            initial_state=self.initial, exact_end=True).token_ids[:-1]
        self.executed.clear()
        self.initial, self.start = self.current, now
        remaining = max(0, self.end - now)
        prefix, state = (), self.current
        if remaining:
            events = [replace(e, offset_ms=due - now) for due, group, _ in self.pending for e in group.events]
            encoded = encode_window_actions(events, window_ms=remaining,
                                            initial_state=self.current, exact_offsets=True)
            prefix, state = encoded.token_ids[:-1], encoded.groups[-1].state
        return Cut(history, prefix, state, remaining)


class PlanClock:
    """One cancellable thread per mission; clock units are monotonic milliseconds."""
    def __init__(self, executor, cancel, emit, *, limits, decode, native=False, now=None):
        self.executor = executor
        self.cancel = cancel
        self.emit = emit
        self.limits, self.decode = limits, decode
        self.native = native
        self.now = now or (lambda: time.perf_counter_ns() // 1_000_000)
        self.ledger = Ledger()
        self._cv = threading.Condition()
        self._closed = False
        self._failure = None
        self._finishing = False
        self._thread = threading.Thread(target=self._run, name="guipilot-dispatch", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join()
        if self._failure:
            raise self._failure

    def check(self):
        if self._failure:
            raise self._failure
        if self.cancel.is_set() or self._closed:
            raise ActionPlanCancelled("任务已停止")
        if self.native:
            self.executor.assert_safe_target()

    def submit(self, groups, step):
        if not groups or len(groups) > self.decode.max_steps:
            raise ValueError("动作组数量越界")
        if sum(g.duration_ms for g in groups) > 30000:
            raise ValueError("单次计划超过 30 秒，已停止执行")
        controls = [group_control(g, self.limits, self.decode) for g in groups]
        with self._cv:
            self.check()
            self.executor.validate_plan(controls)
            now = self.now()
            late = max(0, now - self.ledger.end) if self.ledger.end else 0
            if self.native and late > 250 and (self.ledger.current.keys_down or self.ledger.current.mouse_buttons_down):
                raise PlanExpired("后续动作未能及时接续")
            self.ledger.append(max(now, self.ledger.end), groups, step)
            self._cv.notify_all()
            return late

    def observe(self):
        with self._cv:
            while True:
                self.check()
                now = self.now()
                due = self.ledger.end - PREDICTION_LEAD_MS
                if self.ledger.start is not None:
                    # [previous, now) excludes edges applied at exactly now.
                    due = max(due, self.ledger.start + 1)
                    if self.ledger.executed:
                        due = max(due, self.ledger.start + self.ledger.executed[-1].offset_ms + 1)
                overdue = self.ledger.pending and self.ledger.pending[0][0] < now
                if now >= due and not overdue:
                    return self.ledger.observe(now)
                self._cv.wait(.002 if overdue else min(.035, (due - now) / 1000))

    def finish(self):
        with self._cv:
            self._finishing = True
            while self.ledger.pending or self.now() < self.ledger.end:
                self.check()
                self._cv.wait(.02)

    def reset(self):
        with self._cv:
            self.ledger = Ledger()
            self.executor.release_all_best_effort()
            self.executor.drain()
            self._cv.notify_all()

    def _run(self):
        try:
            with self._cv:
                while not self._closed and not self.cancel.is_set():
                    self.check()
                    now = self.now()
                    future = self.ledger.pending
                    if not future:
                        state = self.ledger.current
                        if (self.native and not self._finishing and self.ledger.end
                                and now > self.ledger.end + 250
                                and (state.keys_down or state.mouse_buttons_down)):
                            raise PlanExpired("下一计划晚到超过 250 ms，已释放全部保持键")
                        self._cv.wait(.015)
                        continue
                    due, group, step = future[0]
                    if due > now:
                        self._cv.wait(min(.015, (due-now)/1000))
                        continue
                    if self.native and now > due + 250:
                        raise PlanExpired("动作调度已超时，拒绝突发补发")
                    control = group_control(group, self.limits, self.decode)
                    self.executor.execute(control)
                    self.executor.drain()
                    self.ledger.commit(now)
                    self._cv.notify_all()
                    self.emit("action", step=step, action=describe_group(group), late_ms=now-due)
                    # Preserve distinct millisecond edges even after a scheduling hiccup.
                    if future and future[0][0] <= now:
                        self._cv.wait(.001)
        except BaseException as exc:
            if not (self.cancel.is_set() and isinstance(exc, ActionPlanCancelled)):
                self._failure = exc
                self.cancel.set()
        finally:
            self.executor.release_all_best_effort()
            with self._cv:
                self._cv.notify_all()
