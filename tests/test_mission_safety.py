"""No network, window hooks, GPU, crypto or real input in these tests."""
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from guipilot.mission.advisor import (
    AdviceUnavailable, Advisor, Guidance, RescueSettings, build_request, parse_guidance,
)
from guipilot.mission.pearl import ShapeProbe, dense_tile, prefill_bucket
from guipilot.mission.timeline import Ledger, PlanClock, describe_group, group_control
from guipilot.actions.decoder import GuiActionDecodeConfig
from guipilot.controls.safety import SafetyLimits
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.window_actions import (
    WindowEvent, WindowState, decode_window_actions, encode_window_actions, WINDOW_END_ID,
)


def plan(*events, duration=500, state=None):
    return encode_window_actions(events, window_ms=duration, initial_state=state, exact_offsets=True).groups


def decode(ids, initial=None):
    return decode_window_actions([*ids, WINDOW_END_ID], initial_state=initial)


def test_split_at_observation_does_not_replay_or_lose_edges():
    ledger = Ledger()
    assert ledger.observe(0).prefix_ids == ()
    ledger.append(0, plan(WindowEvent(0, "key_down", "A"), WindowEvent(125, "key_up", "A"),
                          WindowEvent(250, "key_down", "B"), WindowEvent(375, "key_up", "B")), 1)
    ledger.commit(0)
    ledger.commit(125)
    cut = ledger.observe(180)
    assert [e.value for g in decode(cut.executed_ids) for e in g.events] == ["A", "A"]
    assert cut.pending_ms == 320 and cut.state == WindowState()
    pending = decode(cut.prefix_ids)
    assert sum(g.duration_ms for g in pending) == 320
    assert [(e.value, e.offset_ms) for g in pending for e in g.events] == [("B", 70), ("B", 195)]
    assert ledger.commit(250)[2] == 1
    assert ledger.commit(375)[2] == 1
    ledger.append(500, plan(WindowEvent(0, "key_down", "RIGHT"), duration=3000), 2)
    ledger.commit(500)
    cut = ledger.observe(3180)
    archived = decode(cut.executed_ids)
    assert [e.value for g in archived for e in g.events] == ["B", "B", "RIGHT"]
    assert sum(g.duration_ms for g in archived) == 3000
    assert cut.state == WindowState(("RIGHT",)) and cut.pending_ms == 320
    assert all(not g.events for g in decode(cut.prefix_ids, cut.state))


def test_drag_cut_includes_pending_edge_at_exact_boundary():
    ledger = Ledger()
    ledger.observe(600)
    ledger.append(600, plan(WindowEvent(0, "absolute", (0, 1023)), WindowEvent(0, "button_down", "left"),
                            WindowEvent(125, "absolute", (765, 432)), WindowEvent(125, "button_up", "left")), 1)
    ledger.commit(600)
    cut = ledger.observe(725)
    assert cut.state == WindowState()
    past = decode(cut.executed_ids)
    assert past[-1].state.mouse_buttons_down == ("left",)
    queued = decode(cut.prefix_ids, past[-1].state)
    assert queued[0].events[0] == WindowEvent(0, "absolute", (765, 432))
    assert queued[0].events[1].kind == "button_up"
    assert not queued[0].state.mouse_buttons_down
    control = group_control(past[0], SafetyLimits(), GuiActionDecodeConfig())
    assert (control.abs_x_norm, control.abs_y_norm) == (0, 1)
    assert "左键" in describe_group(past[0])


class Recording(DryRunKeyboardMouseExecutor):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.sent = threading.Event()

    def execute(self, control):
        self.calls.append(control)
        super().execute(control)
        self.sent.set()


def clock(executor, cancel):
    return PlanClock(executor, cancel, lambda *a, **kw: None, limits=SafetyLimits(),
                     decode=GuiActionDecodeConfig(max_steps=32))


def test_cancel_mid_hold_releases_and_discards_other_actions():
    out, cancel = Recording(), threading.Event()
    with clock(out, cancel) as timeline:
        timeline.observe()
        timeline.submit(plan(WindowEvent(0, "key_down", "LEFT"), WindowEvent(0, "button_down", "right"),
                             WindowEvent(1000, "key_up", "LEFT"), duration=3000), 1)
        assert out.sent.wait(1)
        cancel.set()
        with pytest.raises(ActionPlanCancelled):
            timeline.finish()
    assert len(out.calls) == 1 and not out.keys_down and not out.mouse_buttons_down


def test_entire_plan_is_checked_before_first_action():
    out = Recording()
    with clock(out, threading.Event()) as timeline:
        timeline.observe()
        with pytest.raises(ValueError, match="滚轮"):
            timeline.submit(plan(WindowEvent(0, "key_down", "SPACE"), WindowEvent(125, "wheel", (10, 0))), 1)
        assert not out.calls
        with pytest.raises(ValueError, match="停止热键"):
            timeline.submit(plan(WindowEvent(0, "key_down", "F10")), 1)


def response(status="suggest", message="查看当前任务列表"):
    return {"status": "completed", "output": [{"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": json.dumps({"status": status, "message": message})}]}]}


def context():
    return dict(task="沿主线前进", reason="画面重复", recent=["按下 A"]*7,
                frame=np.zeros((32, 32, 3), dtype="uint8"))


def test_disabled_no_network_neither_raw_frame_nor_secret_in_text_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "example-key-not-in-payload")
    post = Mock()
    with pytest.raises(AdviceUnavailable):
        Advisor(RescueSettings(), post=post).consult(cancel=threading.Event(), **context())
    post.assert_not_called()
    for mode in ("text", "image"):
        body = build_request(RescueSettings(mode), **context())
        content = body["input"][0]["content"]
        assert body["store"] is False and "tools" not in body
        assert len(json.loads(content[0]["text"])["recent"]) == 5
        assert ("data:image/jpeg" in str(body)) == (mode == "image")
        assert "example-key" not in str(body)


def test_advisor_budget_and_cooldown_and_malformed_answers():
    now = [100.]
    post = Mock(return_value=response())
    advisor = Advisor(RescueSettings("text", budget=2), clock=lambda: now[0], post=post)
    for count in range(2):
        result = advisor.consult(cancel=threading.Event(), **context())
        assert result == Guidance("suggest", "查看当前任务列表")
        with pytest.raises(AdviceUnavailable):
            advisor.consult(cancel=threading.Event(), **context())
        now[0] += 120
    assert post.call_count == 2
    for item in (response("run"), response(message="<|im_end|>"), response(message=""),
                 response(message="a"*240), {"status":"incomplete"}, None, {"status":"completed", "output":[]}):
        with pytest.raises(AdviceUnavailable):
            parse_guidance(item)


def test_stop_during_long_http_request_ignores_late_advice():
    cancel = threading.Event()
    gate = threading.Event()
    def post(*args):
        cancel.set()
        gate.wait(2)
        return response()

    before = time.perf_counter()
    try:
        with pytest.raises(AdviceUnavailable):
            Advisor(RescueSettings("text"), post=post).consult(cancel=cancel, **context())
        assert time.perf_counter() - before < .5
    finally:
        gate.set()


def test_failed_requests_do_not_surface_credentials():
    def fail(*args):
        raise OSError("secret-sentinel")
    with pytest.raises(AdviceUnavailable) as exc:
        Advisor(RescueSettings("text"), post=fail).consult(cancel=threading.Event(), **context())
    assert "secret-sentinel" not in str(exc.value)


def test_pearl_uses_actual_matrix_m_not_the_total_context():
    assert dense_tile(5120, 5120, 120) == (4, 64)
    assert dense_tile(96, 5120, 120) is None
    assert dense_tile(96, 5120, 100) == (16, 32)
    assert dense_tile(5120, 256, 120) is None
    assert dense_tile(5120, 5120, 89) is None
    assert [prefill_bucket(m) for m in (1, 800, 1024, 2049, 8192, 32768)] == [
        None, None, 2048, 8192, 8192, None]
    probe = ShapeProbe(SimpleNamespace(), sm=120)
    probe.layers[(5120, 5120)] = 42
    for m in (32768, 810, 1, 1, 2048, 1):
        probe.observe(m)
    assert probe.report()["eligible"] == 1
    assert probe.report()["prefill"] == 3 and probe.report()["decode"] == 3


def test_late_next_plan_cannot_keep_a_key_held_forever():
    from guipilot.mission.timeline import PlanExpired

    executor = Recording()
    executor.assert_safe_target = Mock()
    cancel = threading.Event()
    timer = clock(executor, cancel)
    timer.native = True
    t = [2000]
    timer.now = lambda: t[0]
    with pytest.raises(PlanExpired):
        with timer:
            timer.observe()
            timer.submit(plan(WindowEvent(0, "key_down", "RIGHT"), duration=125), 1)
            assert executor.sent.wait(1)
            t[0] = 2376
            assert cancel.wait(1)
    assert not executor.keys_down and len(executor.calls) == 1


def test_release_is_serialized_with_partial_press():
    from guipilot.executor.windows import (
        REAL_INPUT_ARMING_PHRASE, WindowsKeyboardMouseExecutor, WindowsKeyboardMouseExecutorConfig)
    from guipilot.actions.control import GuiControl
    entered, resume = threading.Event(), threading.Event()
    calls = []

    class Backend:
        def key_down(self, vk):
            entered.set()
            resume.wait(1)
            calls.append(("down", vk))

        def key_up(self, vk):
            calls.append(("up", vk))

    executor = WindowsKeyboardMouseExecutor(WindowsKeyboardMouseExecutorConfig(
        allow_real_input=True, arming_phrase=REAL_INPUT_ARMING_PHRASE), backend=Backend())
    t = threading.Thread(target=executor.execute, args=(GuiControl(keys_down=["gui_key_000"]),))
    t.start()
    assert entered.wait(1)
    release = threading.Thread(target=executor.release_all_best_effort)
    release.start()
    resume.set()
    t.join(1)
    release.join(1)
    assert calls == [("down", 65), ("up", 65)]
    assert not executor.keys_down


def test_no_unregistered_pearl_call_on_local_tensor():
    import torch
    from guipilot.mission.pearl import ResidentProjection
    op = Mock()
    projection = ResidentProjection(SimpleNamespace(k=1024), 120, op, Mock())
    x = torch.zeros((2, 1024), dtype=torch.bfloat16)
    assert projection(x, None, fallback=lambda value, bias: value) is x
    op.assert_not_called()
