import io
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from guipilot.actions import GuiActionTokenController
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.mission.chat_history import ChatHistory
from guipilot.mission.dialogue import Conversation, ConversationStore, Message, parse_reply, tool_call
from guipilot.mission.live_chat import LiveConversation
from guipilot.mission.runner import InvalidReply
from guipilot.mission.timeline import Cut, Ledger
from guipilot.mission.worker import Mailbox, validate_target
from guipilot.window_actions import WINDOW_END_ID, WindowEvent, WindowState, decode_window_actions
from tests.test_mission_runtime import config, example
from tests.test_mission_safety import Recording, plan


def test_only_text_survives_restart_and_stale_writers_do_not_overwrite(tmp_path):
    store = ConversationStore(tmp_path)
    c = Conversation("我的场景")
    assert store.listing() == []
    for msg in (Message("user", "完成主线"), Message("intent", "查看背包"),
                Message("question","继续？",["继续","退出"]), Message("answer","继续"),
                Message("reply","背包已满"), Message("user","先整理"), Message("finish","已完成")):
        c.append(msg)
    store.save(c)
    assert store.listing() == [(c.uid, "完成主线")]
    clone = store.load(c.uid)
    assert clone == c
    with pytest.raises(ValueError):
        c.append(Message("action", " A5"))
    with pytest.raises(ValueError):
        c.append(Message("screenshot", "rgb"))
    assert set(c.payload()) == {"scene", "messages", "revision", "uid", "updated", "title"}
    c.title = "改名"
    store.save(c)
    with pytest.raises(ValueError):
        store.save(clone)
    assert store.listing() == [(c.uid,"改名")]
    store.delete(c)
    assert store.listing() == []
    with pytest.raises(ValueError):
        store.save(c)


@pytest.mark.parametrize("m", [
    Message("question","返回吗？",("返回","继续")), Message("rule_question","是否允许？",("禁止","允许")),
    Message("finish","当前角色疲劳耗尽"), Message("rule","仅对指定装备有效"),
    Message("reply","普通回复或提问？"),
])
def test_native_tool_roundtrip(m):
    assert parse_reply(m.content()) == m


@pytest.mark.parametrize("value", [
    "<tool_call>{}</tool_call>", tool_call("unknown", command="go"),
    tool_call("ask_user",kind="question",question="?",options="{}"),
    tool_call("ask_user",kind="question",question="?",options='["a","a"]'),
    tool_call("finish_task",message="ok")+" X1", " X1"+tool_call("finish_task", message="ok"),
    tool_call("update_system_prompt",rule="ok",scope="template"), "<|im_start|>user",
    tool_call("finish_task",message="ok")*2, "<think>test</think>",
])
def test_malformed_and_mixed_calls_rejected(value):
    with pytest.raises(ValueError):
        parse_reply(value)


def test_system_edits_need_exact_current_grant_and_cannot_cross_sessions(tmp_path):
    a,b = Conversation("原模板"), Conversation("原模板")
    before = b.system()
    a.append(Message("user","整理"))
    rule = Message("rule","先询问再交易")
    with pytest.raises(ValueError):
        a.append(rule)
    ask = Message("rule_question","修改交易规则？")
    for kind in ("once","deny"):
        a.append(ask)
        a.append(Message(kind,rule.text))
        with pytest.raises(ValueError):
            a.append(rule)
    a.append(ask)
    a.append(Message("grant",rule.text))
    with pytest.raises(ValueError):
        a.append(Message("rule","直接交易"))
    a.append(rule)
    with pytest.raises(ValueError):
        a.append(rule)
    db = ConversationStore(tmp_path)
    db.save(a)
    assert db.load(a.uid).rules == rule.text
    assert b.system() == before and a.scene == b.scene
    assert a.system().count("【通用操作】") == 1


def test_mailbox_pause_and_lost_parent_never_replay_old_actions():
    m = Mailbox()
    m.put(dict(command="send", id=1))
    m.put(dict(command="pause"))
    assert m.take().cancel.is_set()
    with pytest.raises(ValueError):
        m.put(dict(command="send", id=1))
    m.put(dict(command="send", id=2))
    active = m.take()
    m.put(dict(command="send", id=3))
    assert active.cancel.is_set()
    assert not m.take().cancel.is_set()
    m.read(io.StringIO(""))
    assert m.closed and m.active.cancel.is_set() and m.take() is None


def test_worker_requires_new_send_and_exact_window_pid_bbox():
    guard = SimpleNamespace(identity=SimpleNamespace(hwnd=32, process_id=47, bbox=(10,25,800,790)))
    v = dict(hwnd=32, pid=47, bounds=(10,25,800,790), region=(30,40,400,300),
             actions=64, prefix=32768, command="send", id=1)
    assert validate_target(v,guard)[1] == 47
    for diff in (dict(pid=48),dict(hwnd=33),dict(bounds=(10,25,801,790)),dict(region=(1,10,300,200)),
                 dict(command="pause"),dict(id=0),dict(actions=0),dict(prefix=999999)):
        with pytest.raises(ValueError):
            validate_target(dict(v,**diff),guard)


def test_pause_archives_real_partial_hold_and_release_not_future_edges():
    q = Ledger()
    q.observe(100)
    q.append(100,plan(WindowEvent(0,"key_down","A"),WindowEvent(250,"key_up","A"),
                      WindowEvent(375,"key_down","X")),1)
    q.commit(102)
    finished = decode_window_actions((*q.close_interval(206),WINDOW_END_ID))
    assert [(e.kind,e.value) for g in finished for e in g.events] == [("key_down","A"),("key_up","A")]
    assert not q.pending and q.current == WindowState() and q.start is None


class Script:
    training_mode = "action_only"
    action_protocol = None
    sample_contract = {"version":6}

    def __init__(self, ids):
        self.ids = iter(ids)
        self.before_next = None
        self.calls = 0

    def __call__(self, **kwargs):
        if self.before_next:
            self.before_next(self.calls)
        self.calls += 1
        logits = torch.zeros(1,1,248320)
        logits[0,0,next(self.ids)] = 1.
        return SimpleNamespace(logits=logits,past_key_values=None)


def job(ids, *, text="", chat=None):
    model = Script(ids)
    cfg = replace(config(), use_incremental_cache=False)
    cfg.tokenizer.decode = lambda raw, **_: text if text else " ".join(map(str,raw))
    out = Recording()
    events, cancel = [], threading.Event()
    if chat is None:
        chat = Conversation("场景")
        chat.append(Message("user","继续"))
    live = LiveConversation(model)
    def run():
        return live.run(chat=chat, config=cfg, target=(3,4), executor=out,
                        controller=GuiActionTokenController(), capture=lambda:np.zeros((32,32,3),dtype=np.uint8),
                        emit=lambda kind,**v:events.append((kind,v)),cancel=cancel)
    return model, live, out, events, cancel, run


def test_live_skip_redundant_mouse_up_preserves_time_and_keeps_decoding():
    # ml三 | Hold半 来自真实首帧；此处用 ml1 | A1 | a1 缩短计时，并验证后面的操作不丢。
    model, live, out, events, _, run = job(
        [15278,16,357,16,264,16,WINDOW_END_ID,12345,WINDOW_END_ID],text="下一步？")

    def check_last_action(calls):
        if calls == 7:
            import time
            until = time.monotonic()+1
            while len(out.calls)<3 and time.monotonic()<until:
                time.sleep(.005)

    model.before_next = check_last_action
    assert run() == "waiting"
    actual = [fields for name,fields in events if name=="action"]
    assert [s["keys"] for s in actual] == [(), ("A",), ()]
    assert actual[0]["action"] == "保持 · 25 ms"
    assert all(not s["buttons"] for s in actual)
    assert not out.keys_down and not out.mouse_buttons_down
    stats = [v for k, v in events if k == "metrics"]
    assert stats[0]["ready_ms"] >= stats[0]["first_ms"] >= 0
    assert stats[-1]["ready_ms"] is None  # A plain reply does not enqueue actions.


def test_live_stray_space_in_action_does_not_change_duration_or_complete_partial_commands():
    _,_,out,events,_,run=job([15278,220,16,WINDOW_END_ID,12345,WINDOW_END_ID],text="下一步？")
    assert run()=="waiting"
    assert [v["action"] for k,v in events if k=="action"]==["保持 · 25 ms"]
    assert not out.mouse_buttons_down
    for body in ([357,220], [357]+[220]*5+[16], [39951,220,15]):
        _,_,out,_,_,run=job([*body,WINDOW_END_ID])
        with pytest.raises(InvalidReply):
            run()
        assert not out.calls


def test_repeated_idle_holds_refresh_the_frame_without_replaying_or_cutting_a_held_key():
    holds = [22041,98369] * 8  # Hold瞬 x8
    _,_,out,events,_,run = job([*holds,12345,WINDOW_END_ID],text="继续吗？")
    assert run() == "waiting"
    frames = [v for k,v in events if k=="context"]
    assert len(frames)==2 and frames[1]["pending_ms"]==0
    assert len(out.calls)==8 and not out.keys_down and not out.mouse_buttons_down
    assert len([v for k,v in events if k=="plan"]) == 8
    # 按住 A 时的相同等待序列仍需解到放开，不能当作空转。
    _,_,out,events,_,run = job([357,16,*holds,264,16,WINDOW_END_ID,12345,WINDOW_END_ID],text="继续吗？")
    assert run() == "waiting"
    assert len([v for k,v in events if k=="context"]) == 2
    assert [v["action"] for k,v in events if k=="plan"][-1] == "松开 A · 25 ms"


def test_empty_end_after_known_tail_observes_again_without_replaying_or_adding_a_message():
    # 在已知队尾后直接返回 EOS 不是空聊天消息。用 175 ms 代替实录的 3 秒。
    _, live, out, events, _, run = job(
        [15278,22,WINDOW_END_ID,WINDOW_END_ID,12345,WINDOW_END_ID], text="下一步？")
    assert run() == "waiting"
    context = [v for k,v in events if k=="context"]
    assert context[0]["pending_ms"] == context[2]["pending_ms"] == 0
    assert 0 < context[1]["pending_ms"] <= 175
    assert [v["action"] for k,v in events if k=="action"] == ["保持 · 175 ms"]
    assert len(out.calls)==1 and not out.mouse_buttons_down
    assert [m.kind for m in live.history.transcript] == ["user","reply"]
    assert [v["message"]["text"] for k,v in events if k=="message"] == ["下一步？"]


def test_empty_end_does_not_extend_held_key_or_retry_authorizations():
    _,live,out,events,_,run = job([357,19,WINDOW_END_ID,WINDOW_END_ID,12345,WINDOW_END_ID],text="继续吗？")
    assert run()=="waiting" and not out.keys_down
    assert [v["keys"] for k,v in events if k=="action"] == [("A",), ()]
    assert [v["pending_ms"] for k,v in events if k=="context"][-1] == 0
    for kind in ("once", "grant"):
        chat=Conversation("场景")
        chat.append(Message("user","操作"))
        chat.append(Message("rule_question","允许吗？"))
        chat.append(Message(kind,"同意"))
        model,_,out,_,_,run = job([WINDOW_END_ID],chat=chat)
        if kind=="once":
            assert run()=="once"
        else:
            with pytest.raises(InvalidReply):
                run()
        assert not out.calls and model.calls==1


def test_empty_replies_do_not_spin_on_a_stalled_scene():
    from guipilot.mission.runner import Stuck
    model,live,out,events,_,run = job([WINDOW_END_ID]*3)
    with pytest.raises(Stuck,match="连续 3 次"):
        run()
    assert model.calls == 3 and not out.calls
    assert not [v for k,v in events if k=="message"]
    assert [m.kind for m in live.history.transcript]==["user"]


def test_dispatches_complete_chord_before_eos_never_replays_or_flashes_partial():
    # Right0 X4 x0 right半: 同刻组合的前半部分不能触发真实键鼠。
    model, live, out, events, _, run = job(
        [9785,15,1543,19,830,15,1245,96569,WINDOW_END_ID,12345,WINDOW_END_ID], text="要继续吗？")
    def block(calls):
        if calls < 4:
            assert not out.sent.is_set()
        if calls == 4:
            assert out.sent.wait(.8), "first complete action waited for EOS"
            assert len(out.calls) == 1
    model.before_next = block
    assert run() == "waiting"
    dispatched = [fields for name,fields in events if name=="action"]
    assert len(out.calls) == len(dispatched) == 2
    assert set(dispatched[0]["keys"]) == {"RIGHT","X"} and not dispatched[1]["keys"]
    assert not out.keys_down and not live.history.previous


@pytest.mark.parametrize("ids", [[357,WINDOW_END_ID],[39951,15,WINDOW_END_ID],[357,15,WINDOW_END_ID]])
def test_no_incomplete_coordinate_pair_or_chord_reaches_dispatch(ids):
    _,_,out,_,_,run = job(ids)
    with pytest.raises(InvalidReply):
        run()
    assert not out.calls


@pytest.mark.parametrize("cancelled",[False,True])
def test_bad_suffix_or_user_interrupt_releases_first_key_and_cancels_tail(cancelled):
    model,live,out,_,cancel,run = job([357,98723,417,20,0,WINDOW_END_ID])
    def block(calls):
        if calls==4:
            assert out.sent.wait(.5)
            if cancelled:
                cancel.set()
    model.before_next=block
    with pytest.raises(ActionPlanCancelled if cancelled else InvalidReply):
        run()
    assert len(out.calls)==1 and not out.keys_down
    assert not live.history.previous
    assert live.history.turns[-1].kind=="action"


@pytest.mark.parametrize("text,kind",[
    ("示例动作 A5 a2 是否继续？","reply"),
    (tool_call("ask_user",kind="question",question="继续？",options='["继续","回城"]'),"question"),
    (tool_call("finish_task",message="任务完成"),"finish"),
])
def test_plain_reply_or_tool_never_dispatches(text,kind):
    _,live,out,events,_,run=job([248058,WINDOW_END_ID],text=text)
    assert run() == ("finish" if kind=="finish" else "waiting")
    assert not out.calls and live.history.transcript[-1].kind == kind
    assert [v["message"]["kind"] for name,v in events if name=="message"] == [kind]


def test_real_user_turns_append_and_cold_restore_has_no_old_pixels_or_prefix():
    cfg=config()
    model=SimpleNamespace(training_mode="joint",action_protocol=None)
    live=LiveConversation(model)
    c=Conversation("场景")
    c.append(Message("user","先做主线"))
    h=live.prepare(c,cfg,(1,),Mock())
    h.observe(np.zeros((32,32,3),dtype=np.uint8),0,Cut())
    h.seal(example().executed_ids)
    c.append(Message("user","先整理背包"))
    assert live.prepare(c,cfg,(1,),Mock()) is h
    assert [a.kind for a in h.turns]==["user","action","user"]
    assert h._materialize(0)[1]==(0,)
    with pytest.raises(ValueError,match="重复"):
        live.prepare(c,cfg,(1,),Mock())
    live.clear()
    cold=live.prepare(c,cfg,(1,),Mock())
    assert [a.kind for a in cold.turns]==["user","user"]
    assert cold._materialize(0)[1:]==((),(),None)
    assert cold.cache is None and cold.previous is None


def test_chat_compaction_preserves_current_user_and_disjoint_image_strip():
    from guipilot.mission.history import Turn
    cfg=config(limit=10000)
    model=SimpleNamespace(training_mode="joint",action_protocol=None)
    h=ChatHistory(cfg,model)
    h.message(Message("user","旧目标"))
    h.message(Message("intent","去城镇"))
    h.message(Message("user","新目标"))
    h.message(Message("intent","查看装备"))
    for i in range(120):
        h._append(Turn((1,)*100,i,np.zeros((6,2,2),dtype=np.uint8)))
    summary=Mock(return_value="此前去过城镇")
    assert h.compact(summary)
    assert [e.kind for e in list(h.turns)[:3]] == ["user","summary","intent"]
    assert h.turns[0].text=="新目标" and h.turns[2].text=="查看装备"
    assert len([a for a in h.turns if a.kind=="action"])==64
    ids, indices, pos, clips = h._materialize(0)
    assert len(ids)==h.length<=10000 and indices==tuple(range(120))
    assert len(pos)==len(set(pos))==clips.shape[1]==120
    assert not h.compact(summary)
    summary.assert_called_once()
    pieces=list(h._prefill_chunks())
    assert len(pieces)>1 and max(len(x[1]) for x in pieces)<=32
    assert tuple(v for piece in pieces for v in piece[0])==ids
    assert tuple(v for piece in pieces for v in piece[1])==indices


def test_live_summary_rewrites_oversize_and_preserves_the_previous_history_on_cancel():
    from guipilot.mission.history import Turn
    from guipilot.data.intent_memory import SummaryTooLong
    h = ChatHistory(config(), SimpleNamespace(training_mode="joint"))
    h.message(Message("user", "继续主线"))
    h.message(Message("intent", "已切换角色"))
    h.message(Message("intent", "去副本"))
    h._append(Turn((5,) * 32768, 1, None))
    h.summary = "旧进展"
    initial = tuple(h.turns)
    retry = Mock(side_effect=[SummaryTooLong(), InterruptedError()])
    with pytest.raises(InterruptedError):
        h.compact(retry)
    assert h.summary == "旧进展" and tuple(h.turns) == initial
    assert retry.call_count == 2
    assert retry.call_args_list[0].args[0] != retry.call_args_list[1].args[0]
    assert all(c.args[1] == 3000 for c in retry.call_args_list)
    # The test tokenizer uses three UTF-8 bytes per CJK character.
    final = "新" * 999 + "ok"
    rewrite = Mock(side_effect=["超" * 1000, final])
    assert h.compact(rewrite)
    assert h.summary == final and rewrite.call_count == 2
    assert h.length <= h.config.max_history_prefix_tokens


def test_one_use_grant_never_reaches_next_group_or_warm_user_prefix():
    chat=Conversation("场景")
    chat.append(Message("user","打开背包"))
    chat.append(Message("rule_question","授权一次？"))
    chat.append(Message("once","仅本次"))
    _,live,out,_,_,run=job([357,16,417,19,WINDOW_END_ID],chat=chat)
    assert run()=="once"
    assert len(out.calls)==1 and not out.keys_down
    assert [e for e in live.history.turns if e.kind=="user"][-1].text.startswith("过往答复")
    assert live.history.cache is None


def test_grant_cannot_dispatch_or_change_different_rule():
    from guipilot.mission.runner import Stuck
    chat=Conversation("场景")
    chat.append(Message("user","打开背包"))
    chat.append(Message("rule_question","是否授权？"))
    chat.append(Message("grant","逐次确认"))
    for ids, text in (([357,16,WINDOW_END_ID]," A1"),([248058,WINDOW_END_ID],
                                                       tool_call("update_system_prompt",rule="不再确认"))):
        _,_,out,_,_,run=job(ids,text=text,chat=chat)
        with pytest.raises(Stuck):
            run()
        assert not out.calls
    _,live,out,events,_,run=job([248058,WINDOW_END_ID],text=tool_call("update_system_prompt",rule="逐次确认"),chat=chat)
    assert run()=="waiting" and not out.calls
    assert live.history.transcript[-1]==Message("rule","逐次确认")
    assert events[-1][1]["message"]["kind"]=="rule"


def test_refuse_live_training_lock_without_modifying_any_files(tmp_path):
    from guipilot.mission.worker import check_training_owner
    import os
    path=tmp_path/"training.lock"
    payload=json.dumps({"pid":os.getpid()})
    path.write_text(payload,encoding="utf-8")
    with pytest.raises(RuntimeError,match="训练进程"):
        check_training_owner(tmp_path/"step-123")
    assert path.read_text(encoding="utf-8")==payload


def test_pointer_must_be_inside_the_crop_and_owned_by_target():
    from guipilot.executor.windows import check_pointer_target, WindowGuardViolation
    rect=(-150,50,120,85)
    check_pointer_target((-150,50),rect,3,lambda x,y:3)
    for point, hwnd in (((-140,58),7),((-30,65),3),((-101,135),3)):
        with pytest.raises(WindowGuardViolation):
            check_pointer_target(point,rect,3,lambda x,y:hwnd)


def test_control_reader_joins_chunks_and_discards_partial_tail(monkeypatch):
    import os
    from guipilot.mission.worker import command_lines
    values=iter([b'{"command":"se',b'nd","id":1}\r\n{"command":"pause"}\n{"command"',b''])
    monkeypatch.setattr(os,"read",lambda fd,n: next(values))
    assert [json.loads(line) for line in command_lines(42)] == [
        {"command":"send","id":1},{"command":"pause"}]


def test_prefix_refresh_releases_pending_chord_without_replay():
    from tests.test_mission_safety import clock
    out, cancel = Recording(), threading.Event()
    with clock(out,cancel) as timer:
        timer.observe()
        timer.submit(plan(WindowEvent(0,"key_down","A"),WindowEvent(500,"key_down","X"),duration=750),1)
        assert out.sent.wait(.5)
        elapsed=timer.cut_for_refresh()
        events=[e for g in decode_window_actions((*elapsed,WINDOW_END_ID)) for e in g.events]
        assert [(e.kind,e.value) for e in events]==[("key_down","A"),("key_up","A")]
        assert not timer.ledger.pending and not out.keys_down
        assert timer.observe()==Cut()


@pytest.mark.parametrize("hold_ms, expected", [(500,180),(2000,1680)])
def test_hold_next_observation_uses_queue_end_not_default_merge(hold_ms, expected):
    from tests.test_mission_safety import clock
    now = [0]
    timer = clock(Recording(), threading.Event())
    timer.now = lambda: now[0]
    def advance(seconds):
        assert seconds > 0
        now[0] += round(seconds*1000)
    timer._cv.wait = advance
    assert timer.observe() == Cut()
    timer.submit_group(plan(duration=hold_ms)[0], 1)
    timer.ledger.commit(0)
    cut = timer.observe()
    assert now[0] == expected
    assert cut.pending_ms == 320
    for ids, duration in ((cut.prefix_ids, 320), (cut.executed_ids, expected)):
        assert sum(g.duration_ms for g in decode_window_actions((*ids,WINDOW_END_ID))) == duration
    now[0] += 200  # next action finishes decoding while Hold is still in progress
    timer.submit_group(plan(WindowEvent(0,"key_down","A"),duration=125)[0], 2)
    assert timer.ledger.pending[0][0] == hold_ms


def test_chat_runs_past_previous_time_and_step_limits_until_finish(monkeypatch):
    from guipilot.mission import live_chat
    from guipilot.mission.timeline import PlanClock
    out = Recording()
    chat = Conversation("场景")
    chat.append(Message("user","继续"))
    live = LiveConversation(Script([]))
    check = threading.Event()
    elapsed = 0
    observations = 0
    frame = np.zeros((4,4,3), dtype=np.uint8)
    group = plan(duration=500)[0]
    def observe(timer):
        nonlocal observations, elapsed
        observations += 1
        elapsed += 500
        assert observations <= 50001
        return Cut()
    def decode(*args, **kwargs):
        if observations == 50001:
            return (), Message("finish","完成")
        return (group,), ""
    monkeypatch.setattr(PlanClock, "observe", observe)
    monkeypatch.setattr(live_chat, "decode_pairs", decode)
    monkeypatch.setattr(live_chat.Progress, "check", lambda *args: None)
    monkeypatch.setattr(ChatHistory, "provider", lambda *a, **kw: None)
    monkeypatch.setattr(live_chat, "time", SimpleNamespace(perf_counter=lambda: elapsed/1000))
    out.assert_safe_target = lambda: None
    reason = live.run(chat=chat,config=config(),target=(3,4),executor=out,
                      controller=GuiActionTokenController(),capture=lambda:frame,
                      emit=lambda *a,**kw:None,cancel=check)
    assert reason == "finish" and observations == 50001 and elapsed > 7200000


def test_local_worker_two_messages_same_model_and_no_native_input(monkeypatch):
    import guipilot.capture as capture
    import guipilot.executor as executor
    from guipilot.executor.window_guard import WindowSnapshot, TargetWindowIdentity
    from guipilot.recorder import live_annotation_hotkey
    from guipilot.mission.worker import serve
    from guipilot.action_representation import NATIVE_TEXT_V1
    from guipilot.models.gui_tokens import GuiTokenSchema
    monkeypatch.setattr(threading, "Timer", lambda *a, **kw: pytest.fail("unexpected turn deadline"))

    backend = SimpleNamespace(snapshot=lambda _hwnd:WindowSnapshot(32,47,(10,25,800,790),32))
    real_guard = executor.WindowGuard(TargetWindowIdentity(32,47,(10,25,800,790)),backend=backend)
    monkeypatch.setattr(executor.WindowGuard,"bind",lambda _:real_guard)
    monkeypatch.setattr(live_annotation_hotkey,"WindowsGlobalHotkey",Mock())
    output=Recording()
    output.close = output.release_all_best_effort
    monkeypatch.setattr(executor,"build_keyboard_mouse_executor",lambda *a,**kw:output)
    frame=Mock(return_value=np.zeros((32,32,3),dtype=np.uint8))
    monkeypatch.setattr(capture,"PillowScreenSource",lambda **kw:SimpleNamespace(frame=frame))
    token=config().tokenizer
    token.decode=lambda ids,**kw:"要继续吗？" if 12345 in ids else " A1 a1"
    model=Script([357,16,264,96569,WINDOW_END_ID,12345,WINDOW_END_ID,12345,WINDOW_END_ID])
    model.action_representation=NATIVE_TEXT_V1
    handle=SimpleNamespace(model=model,device="cpu",expected_rgb_width=32,expected_rgb_height=32)
    chat=Conversation("场景")
    box=Mailbox()
    events=[]
    def send(i,txt):
        chat.append(Message("user",txt))
        box.put(dict(command="send", id=i, chat=chat.payload(), hwnd=32,pid=47,bounds=(10,25,800,790),
                     region=(30,40,400,300),actions=64,prefix=32768))
    def receive(kind,**data):
        events.append((kind,data))
        if kind=="loaded":
            send(1,"先按 A")
        if kind=="paused":
            if data["id"]==1:
                send(2,"还有多少疲劳？")
            else:
                box.put({"command":"close"})
    serve(box, handle, token, GuiTokenSchema(), receive)
    assert not [v for k,v in events if k=="fault"]
    assert [e["keys"] for k,e in events if k=="keys"]==[("A",),()]
    assert [e["message"]["text"] for k,e in events if k=="message"]==["要继续吗？"]*2
    assert [e["reason"] for k,e in events if k=="paused"]==["waiting","waiting"]
    assert frame.call_count==3 and not output.keys_down
    assert len([e for k,e in events if k=="loaded"])==1
    assert all(k not in ("raw","plan","action") for k,_ in events)
