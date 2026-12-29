from contextlib import nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.data import session_training as data
from guipilot.data.intent_memory import (
    IntentMemory, IntentRequest, SUMMARY_TARGET, SUMMARY_LIMIT, SUMMARY_PROMPT, SummaryTooLong, memory_ids,
)
from guipilot.training.intent_summary import generate_summary, prepare_intent_memory
from guipilot.sample_contract import current_sample_contract, validate_sample_contract
from tests.test_session_training_planning import make_sample


class Tokens:
    eos_token_id = 1
    all_special_ids = [0, 1]

    def __len__(self):
        return 65536

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if 0 <= i < len(self))


def planned(tmp_path, sequence, budget=600, *, frames=False, parents=None):
    tok = Tokens()
    config = data.SessionTrainingBuildConfig(max_history_prefix_tokens=budget,
        training_mode="joint", prediction_window_ms=500, action_representation=NATIVE_TEXT_V1)
    rows = []
    system = (10, 11)
    parents = {0: ("parent", "主线任务"), **(parents or {})}
    history = None
    for i, (child, intent, size) in enumerate(sequence):
        if i in parents:
            parent_id, text = parents[i]
            task = data.task_history_entry(tok, text, action_representation=NATIVE_TEXT_V1)
            history = data.append_history_context_state(history, task)
        row = make_sample(tmp_path, index=i, segment_id=0)
        turn = replace(row.turn, task_id=parent_id, task_text=text, subtask_id=child,
                       window_id=str(i), prediction_window_ms=500, assistant_intent_text=intent)
        rows.append(replace(row, turn=turn, base_context_ids=system, history_state=history,
                            uncropped_history_state=history, has_uncropped_history_metadata=True,
                            action_representation=NATIVE_TEXT_V1))
        entry = data.HistoryContextEntry(ids=(500+i,)*size, intent=intent,
                                         task_text=turn.task_text, parent_id=parent_id, subtask_id=child)
        if frames:
            entry = replace(entry, frame_pair=(f"{i}.png", None), frame_index=i,
                            ids=(data.NATIVE_HISTORY_ANCHOR_ID,) + entry.ids[1:], visual_memory_positions=(0,))
        history = data.append_history_context_state(history, entry)
    return data.LazySessionTrainingInputPlan(rows, config, tokenizer=tok)


def test_summary_is_causal_text_only_shared_and_unsupervised(tmp_path, monkeypatch):
    # The historical entries themselves exceed 600; no GUI delimiters are needed to trigger compaction.
    plan = planned(tmp_path,[("a","先去城镇",350),("a",None,110),("b","检查背包",150),
                             ("b",None,80),("c","后续不可见",320)])
    assert plan[2].intent_request is None
    request = plan[3].intent_request
    assert request.intents == ("先去城镇",)
    assert not plan[3].partial_subtask
    assert plan[3].history_token_count == 150
    assert plan[3].summary_reserve
    with pytest.raises(RuntimeError, match="尚未生成"):
        data._session_history_prefix_ids(plan[3], 0)
    calls = []

    def summary(prompt, limit):
        text = Tokens().decode(prompt)
        assert "主线任务" in text and "先去城镇" in text
        assert request.active_intent == "检查背包"
        assert text.count("检查背包") == 1 and "后续不可见" not in text
        assert 500 not in prompt and 501 not in prompt
        calls.append(prompt)
        return "曾计划前往城镇。"

    assert plan.memory.resolve(request, 0, summary) == 1
    assert plan.memory.resolve(plan[4].intent_request, 0, summary) == 0
    assert len(calls) == 1
    sample = plan[3]
    assert not sample.summary_reserve
    assert sample.base_context_ids == (10,11) + plan.decisions[0].history_state.entry.ids + memory_ids(
        Tokens(), "曾计划前往城镇。")
    assert sample.context_ids[:sample.continuous_prefix_token_count] == data._session_history_prefix_ids(sample,0)
    assert plan[4].context_ids[:sample.continuous_prefix_token_count] == data._session_history_prefix_ids(sample,0)
    monkeypatch.setattr(data, "build_current_image_batch_tensors", lambda *a: (None, None, None))
    batch = data.build_session_training_batch((sample,), max_context_tokens=600, context_budget_kind="history_prefix",
        shared_prefix_token_count=0, shared_prefix_history_count=0, continuous_segment_id=sample.continuous_segment_id)
    assert batch.labels[0,:batch.context_lengths[0]].eq(-100).all()
    assert tuple(batch.labels[0, batch.context_lengths[0]:].tolist()) == sample.target_ids
    state = plan.memory.checkpoint()
    fresh = IntentMemory(Tokens())
    fresh.restore(state)
    assert not fresh.resolve(request, 0, lambda *_: pytest.fail("checkpoint must reuse stored summary"))
    assert fresh.messages == plan.memory.messages
    assert fresh.resolve(request, 1, summary) == 1
    assert len(calls) == 2


def test_oversize_preserves_intent_and_does_not_resummarize_active_subtask(tmp_path):
    plan = planned(tmp_path, [("a","入场",450),("b","当前目标",160),("b",None,160),
                              ("b",None,160),("b",None,290),("c","尚未发生",50)])
    assert plan[2].intent_request.intents == ("入场",)
    assert plan[4].partial_subtask and plan[4].current_intent_ids == memory_ids(Tokens(),"当前目标",current=True)
    assert plan[4].intent_request is plan[2].intent_request
    before = plan[4]
    assert len(before.context_ids) == before.continuous_prefix_token_count + len(before.current_suffix_ids)
    assert [e.ids[0] for e in data.history_context_entries(plan[4].history_state)] == [502,503]
    assert plan[5].intent_request.intents == ("当前目标",)
    assert plan[5].intent_request.previous is plan[2].intent_request
    assert not plan[5].current_intent_ids
    calls = []
    def decode(ids, limit):
        calls.append(Tokens().decode(ids))
        return "上次摘要"
    assert plan.memory.resolve(plan[4].intent_request, 0, decode) == 1
    after = plan[4]
    assert len(after.context_ids) == after.continuous_prefix_token_count + len(after.current_suffix_ids)
    assert after.base_context_ids == (before.base_context_ids[:-len(before.current_intent_ids)]
                                      + memory_ids(Tokens(), "上次摘要") + before.current_intent_ids)
    assert plan.memory.resolve(plan[5].intent_request, 0, decode) == 1
    assert "上次摘要" in calls[-1] and "尚未发生" not in calls[-1]
    assert "入场" not in calls[-1] and "当前目标" in calls[-1]
    assert plan[4].summary_reserve  # Older samples cannot see a future summary.
    assert all(len(s.context_ids) - len(s.current_suffix_ids) <= 600 for s in plan)


def test_training_cap_is_only_applied_at_prefix_overflow(tmp_path):
    seq = [("a", "进城", 18_000), ("b", "检查背包", 3_000)] + [("b", None, 1_000)] * 40
    train = planned(tmp_path, seq, budget=32_768)
    assert train[13].history_token_count > 30_000 and not train[13].intent_request
    sample = train[14]
    assert sample.partial_subtask and sample.intent_request.intents == ("进城",)
    assert sample.intent_request.limit == 3_000 == SUMMARY_LIMIT
    assert sample.summary_reserve == len(memory_ids(Tokens(), "")) + 3_000
    assert sample.current_intent_ids == memory_ids(Tokens(), "检查背包", current=True)
    assert sample.history_token_count == 6_000
    assert [e.ids[0] for e in data.history_context_entries(sample.history_state)] == list(range(508,514))
    assert train[16].history_token_count == 8_000
    assert train[16].continuous_segment_id == sample.continuous_segment_id
    assert train[-1].intent_request is sample.intent_request
    assert train[-1].continuous_segment_id > sample.continuous_segment_id
    assert all(s.continuous_prefix_token_count+s.summary_reserve <= 32_768 for s in train)
    train.clear_cached_input_plan()
    assert train[14].context_ids == sample.context_ids


def test_training_compaction_keeps_old_source_frames_without_old_actions(tmp_path):
    seq = [("a", "进城", 18_000), ("b", "检查背包", 3_000)] + [("b", None, 1_000)] * 44
    plan = planned(tmp_path, seq, budget=32_768, frames=True)
    assert not plan[13].partial_subtask
    sample = plan[14]
    entries = data.history_context_entries(sample.history_state)
    older = [e for e in entries if e.frame_only]
    recent = [e for e in entries if not e.frame_only]
    assert [e.frame_index for e in older] == list(range(1, 8))
    assert [e.frame_index for e in recent] == list(range(8, 14))
    assert sum(len(e.ids) for e in recent) == 6000
    assert sample.intent_request.intents == ("进城",)
    assert all(e.intent is None and 500 + e.frame_index not in e.ids for e in older)
    assert all(e.ids[e.visual_memory_positions[0]] == data.NATIVE_HISTORY_ANCHOR_ID for e in entries)
    assert sample.history_frame_count == len(entries) == len(data.session_sample_history_memory_positions(sample))
    assert plan.memory.resolve(sample.intent_request, 0, lambda *_: "已计划进城") == 1
    sample = plan[14]
    positions = data.session_sample_history_memory_positions(sample)
    ids = data._session_history_prefix_ids(sample, 0)
    assert all(ids[pos] == data.NATIVE_HISTORY_ANCHOR_ID for pos in positions)
    assert data._session_history_prefix_ids(plan[15], 0)[:len(ids)] == ids
    assert plan[-1].continuous_segment_id > sample.continuous_segment_id
    assert plan[-1].intent_request is sample.intent_request
    final = data.history_context_entries(plan[-1].history_state)
    assert [e.frame_index for e in final] == list(range(1, len(plan)-1))
    assert all(e.intent is None for e in final)
    assert sum(t == data.QWEN_IM_START_TOKEN_ID for e in final if e.frame_only for t in e.ids) == 1


@pytest.mark.parametrize("budget", [6_800, 32_768])
def test_full_turn_budget_is_inclusive_and_has_priority_over_images(tmp_path, budget):
    # The penultimate decision still fits. The last one triggers compaction
    # with 6,400 tokens in the newest two turns and one much older source.
    seq = [("a", "入场", budget - 6_000), ("a", None, 3_401), ("a", None, 2_999),
           ("a", None, 100)]
    plan = planned(tmp_path, seq, budget=budget, frames=True)
    assert not plan[2].partial_subtask
    sample = plan[3]
    old, first, second = data.history_context_entries(sample.history_state)
    assert old.frame_only and old.frame_index == 0
    assert not first.frame_only and not second.frame_only
    assert (first.frame_index, second.frame_index) == (1, 2)
    assert len(first.ids) + len(second.ids) == 6_400
    assert sample.base_context_ids[-len(memory_ids(Tokens(), "入场", current=True)):] == memory_ids(
        Tokens(), "入场", current=True)
    assert sample.continuous_prefix_token_count <= budget


def test_frame_strip_retains_latest_3600_with_exact_budget_and_singleton():
    entries = [data.HistoryContextEntry(ids=(1,2), frame_index=i, frame_pair=(str(i),None),
                visual_memory_positions=(0,)) for i in range(3700)]
    out = data._frame_only_strip(Tokens(), entries, 10_000)
    assert [e.frame_index for e in out] == list(range(100, 3700))
    # One Qwen tool response for the entire strip, with no per-frame text wrappers.
    assert tuple(t for entry in out for t in entry.ids) == data.tool_response_message_ids(
        Tokens(), (data.NATIVE_HISTORY_ANCHOR_ID,) * 3600)
    overhead = sum(len(e.ids) for e in out) - 3600
    assert not data._frame_only_strip(Tokens(), entries, overhead)
    one, = data._frame_only_strip(Tokens(), entries, overhead+1)
    assert one.frame_index == 3699 and len(one.ids) == overhead+1
    assert one.ids[one.visual_memory_positions[0]] == data.NATIVE_HISTORY_ANCHOR_ID


@pytest.mark.parametrize("size", [1_500, 1_501, 2_999])
def test_full_summary_above_target_survives_checkpoint(tmp_path, size):
    plan = planned(tmp_path, [("a","进入副本",32_000),("b","交任务",1_000),("b",None,100)], budget=32_768)
    request = plan[2].intent_request
    assert "1500 token" in SUMMARY_PROMPT and SUMMARY_TARGET == 1_500
    assert "重写" in SUMMARY_PROMPT and "禁止照抄" in SUMMARY_PROMPT
    assert request.limit == 3_000
    body = "甲" * (size - 1) + "。"
    assert plan.memory.resolve(request, 0, lambda *_: body) == 1
    assert plan.memory.records[request.key] == body
    assert plan.memory.messages[request.key] == memory_ids(Tokens(), body)
    state = plan.memory.checkpoint()
    restored = IntentMemory(Tokens())
    restored.restore(state)
    assert not restored.resolve(request, 0, lambda *_:pytest.fail("unexpected re-generation"))
    assert restored.messages == plan.memory.messages


def test_no_target_or_silent_label_used_and_epoch_invalidates(tmp_path):
    plan = planned(tmp_path, [("a", None,600),("b","不能提前看到",40)])
    assert plan[1].intent_request is None and not plan[1].history_state
    assert "不能提前看到" not in Tokens().decode(plan[1].context_ids)
    assert not prepare_intent_memory(None,SimpleNamespace(samples=plan,sample_cursor=1))["intent_summary_generated"]


def test_saved_plan_repartition_keeps_real_cursor_and_reuses_generated_memory(tmp_path):
    plan = planned(tmp_path, [("a","去城镇",420),("b","进入副本",200),("b",None,30),("c","回城",10)])
    source = data.SessionTrainingBatchCycler.from_samples(plan, max_history_prefix_tokens=600, micro_batch_size=3)
    assert source.next_accumulation_window_size(6,10)[0] == 1
    source.seek_sample_cursor(2)
    req = source.samples[2].intent_request
    source.samples.memory.resolve(req, 0, lambda *_:"计划前往城镇")
    after = source.reconfigured_for_input_plan(micro_batch_size=1)
    assert after.sample_cursor == 2
    assert source.sample_fingerprint == after.sample_fingerprint
    assert source.input_plan_fingerprint != after.input_plan_fingerprint
    assert not after.samples.memory.resolve(after.samples[2].intent_request,0,lambda *_:pytest.fail("regenerated"))
    assert after.samples[2].context_ids == source.samples[2].context_ids
    assert after.samples[2].continuous_prefix_token_count <= 600


def test_summary_not_reused_across_a_history_reset(tmp_path):
    plan = planned(tmp_path,[("a","去城镇",420),("b","进入副本",200),("b",None,30),("c","回城",10)])
    old, last = plan.decisions[:-1],plan.decisions[-1]
    last = replace(last,turn=replace(last.turn,window_chain=1),
                   uncropped_history_state=plan.decisions[0].uncropped_history_state)
    new = data.LazySessionTrainingInputPlan((*old,last),plan.config,tokenizer=Tokens())
    assert new[2].intent_request
    assert not new[3].intent_request and new[3].continuous_segment_id != new[2].continuous_segment_id
    assert new[3].context_ids == new[0].context_ids


def test_new_user_message_preserves_compacted_prefix_and_recent_actions(tmp_path):
    plan = planned(tmp_path, [("a","去城镇",420), ("b","进副本",200), ("b",None,30),
                             ("c","修理",10)], frames=True, parents={3: ("second","新任务")})
    req = plan[2].intent_request
    assert req and req is plan[3].intent_request
    assert plan.memory.resolve(req, 0, lambda *_: "此前计划去城镇") == 1
    before, after = plan[2], plan[3]
    assert before.continuous_segment_id == after.continuous_segment_id
    assert before.base_context_ids == after.base_context_ids
    assert data._session_history_prefix_ids(after, 0)[:before.continuous_prefix_token_count] == (
        data._session_history_prefix_ids(before, 0))
    entries = data.history_context_entries(after.history_state)
    assert [e.frame_index for e in entries] == [1, 2, None]
    assert entries[-1].ids == data.task_history_entry(
        Tokens(), "新任务", action_representation=NATIVE_TEXT_V1).ids
    assert "修理" not in Tokens().decode(after.context_ids)
    assert plan.memory.resolve(req, 0, lambda *_: pytest.fail("新指令不应触发压缩")) == 0


def test_two_user_goals_and_four_subtasks_are_summarized_in_order(tmp_path):
    plan = planned(tmp_path, [("a","进入副本",160), ("b","回城交任务",160),
                             ("c","打开背包",160), ("d","检查装备",160), ("d",None,10)],
                   parents={2: ("second","整理背包")}, frames=True)
    assert plan[3].intent_request is None
    req = plan[4].intent_request
    assert req.parent == "整理背包"
    assert req.past_tasks == (("主线任务", ("进入副本", "回城交任务")),)
    assert req.intents == ("打开背包",)
    body = Tokens().decode(req.prompt(Tokens()))
    assert req.active_intent == "检查装备"
    payload, _ = json.JSONDecoder().raw_decode(body[body.index("{"):])
    assert payload["当前子任务意图（已知，单独保留原文）"] == "检查装备"
    assert payload["先前任务"] == [{"用户指令": "主线任务", "子任务意图": ["进入副本", "回城交任务"]}]
    assert payload["当前用户指令"] == "整理背包"
    assert payload["当前指令下较早的子任务意图"] == []
    assert payload["最近归档的子任务意图（按时间顺序，最后一条最新）"] == ["打开背包"]
    summary = "曾计划刷图并回城，随后改为整理背包。"
    assert plan.memory.resolve(req, 0, lambda *_: summary) == 1
    sample = plan[4]
    assert sample.base_context_ids == ((10,11) + data.task_history_entry(
        Tokens(), "整理背包", action_representation=NATIVE_TEXT_V1).ids + memory_ids(Tokens(), summary))
    assert sample.history_state.entry.intent == "检查装备"
    assert [e.frame_index for e in data.history_context_entries(sample.history_state)] == [3]
    assert sample.target_ids == plan.decisions[4].target_ids


def test_boundary_overflow_summarizes_earlier_instructions_even_without_intents(tmp_path):
    plan = planned(tmp_path, [("a", None, 250), ("a", "先打开物品栏", 250),
                             ("b", None, 65), ("c", "不能偷看", 10)],
                   parents={1: ("second", "主线任务"), 3: ("third", "继续之前的任务")})
    assert plan[2].intent_request is None
    req = plan[3].intent_request
    assert req.past_tasks == (("主线任务", ()), ("主线任务", ("先打开物品栏",)))
    assert req.parent == "继续之前的任务" and req.intents == ()
    assert "不能偷看" not in Tokens().decode(req.prompt(Tokens()))
    assert not plan[3].history_state


def test_prior_goal_pinned_intent_rolls_forward_once_and_survives_resume(tmp_path):
    seq = [("a","进城",18_000), ("b","准备进图",15_000), ("b",None,200),
           ("c","检查装备",17_000), ("d","修理装备",15_000), ("d",None,100),
           ("d",None,31_000), ("e","未看到的答案",100)]
    plan = planned(tmp_path, seq, budget=32_768, frames=True, parents={3: ("second","先整理背包")})
    first = plan[2].intent_request
    assert plan[2].partial_subtask and first is plan[3].intent_request
    assert plan[2].continuous_segment_id == plan[3].continuous_segment_id
    second = plan[5].intent_request
    assert second.previous is first
    assert second.past_tasks == (("主线任务", ("准备进图",)),)
    assert second.intents == ("检查装备",)
    third = plan[7].intent_request
    assert third.previous is second and not third.past_tasks and third.intents == ("修理装备",)
    prompts = []
    def summarize(ids, limit):
        prompts.append(Tokens().decode(ids))
        return f"记忆{len(prompts)}"
    assert plan.memory.resolve(first, 0, summarize) == 1
    assert plan.memory.resolve(second, 0, summarize) == 1
    assert "记忆1" in prompts[1] and "进城" not in prompts[1]
    assert prompts[1].count("准备进图") == 1 and prompts[1].count("修理装备") == 1
    fresh = data.LazySessionTrainingInputPlan(plan.decisions, plan.config, tokenizer=Tokens())
    fresh.memory.restore(plan.memory.checkpoint())
    assert fresh.memory.resolve(fresh[7].intent_request, 0, summarize) == 1
    assert "记忆2" in prompts[2] and "准备进图" not in prompts[2]
    assert prompts[2].count("修理装备") == 1 and "未看到的答案" not in prompts[2]
    assert all(s.continuous_prefix_token_count + s.summary_reserve <= 32_768 for s in fresh)


def test_window_contract_preserves_read_only_legacy_descriptor_without_silent_upgrade():
    from guipilot.sample_contract import validate_resume_contract
    current = current_sample_contract("joint",500)
    assert current["version"] == 9
    v8 = dict(current, version=8)
    assert validate_sample_contract(v8) == v8
    with pytest.raises(ValueError, match="新素材阶段"):
        validate_resume_contract(v8)
    assert validate_resume_contract(current) == current
    for version in (4, 5, 6, 7):
        legacy = dict(current, version=version, action_codec="qwen_pair_edges",
                      pending_action_encoding="assistant_pair_prefix")
        if version == 4:
            legacy["compact_policy"] = "recent_contiguous"
        assert validate_sample_contract(legacy) == legacy != current
        with pytest.raises(ValueError, match="新素材阶段"):
            validate_resume_contract(legacy)
    with pytest.raises(ValueError):
        validate_sample_contract(dict(current,compact_policy="recent_contiguous"))


def test_original_evidence_keeps_equal_parent_switches_and_each_delta_exactly_once():
    first = IntentRequest.create("a", "相同", ["进入甲"], None, 1, SUMMARY_LIMIT)
    second = IntentRequest.create("b", "相同", ["进入乙"], first, 2, SUMMARY_LIMIT,
                                  past_tasks=[("相同", ("离开甲",))])
    third = IntentRequest.create("c", "新任务", ["进入丙"], second, 3, SUMMARY_LIMIT,
                                 past_tasks=[("相同", ("离开乙",)), ("中途任务", ())])
    past, active = third.source_tasks()
    assert past == [("相同", ("进入甲", "离开甲")), ("相同", ("进入乙", "离开乙")), ("中途任务", ())]
    assert active == ("进入丙",)
    assert first.source_tasks() == ([], ("进入甲",))


@pytest.mark.parametrize("old_policy", ["rewrite_v1", "thinking_timeline_v3"])
def test_obsolete_memory_is_never_reused_even_with_a_matching_key(old_policy):
    mem = IntentMemory(Tokens())
    first = IntentRequest.create("a", "任务", ["进城"], None, 1, SUMMARY_LIMIT)
    mem.restore(dict(epoch=0, summary_policy=old_policy, records={first.key: "错误的旧地点"}), request=first)
    assert not mem.records and not mem.messages


def test_summary_prompt_dates_the_previous_draft_and_prioritizes_active_observations():
    class WithChatTemplate(Tokens):
        chat_template = "qwen"

        def apply_chat_template(self, messages, **options):
            assert options == dict(add_generation_prompt=True, enable_thinking=True,
                                   reasoning_effort="low", tokenize=True, return_dict=False)
            assert [m["role"] for m in messages] == ["system", "user"]
            assert messages[0]["content"] == SUMMARY_PROMPT
            assert "上轮摘要" in SUMMARY_PROMPT and "过时" in SUMMARY_PROMPT
            self.payload = json.loads(messages[1]["content"])
            return [248068, 198]

    tok = WithChatTemplate()
    earlier = IntentRequest.create("p", "按主线升级", ["白色大地"], None, 1, SUMMARY_LIMIT)
    req = IntentRequest.create("p", "按主线升级", ["贝里科蒂斯", "堕落之光"], earlier, 2,
                               SUMMARY_LIMIT, active_intent="结算页列出了圣者之眼")
    assert req.prompt(tok, "旧地点：白色大地") == (248068, 198)
    assert tok.payload["上轮摘要（可能已过时，仅供核对背景）"] == "旧地点：白色大地"
    assert tok.payload["最近归档的子任务意图（按时间顺序，最后一条最新）"] == ["贝里科蒂斯", "堕落之光"]
    assert tok.payload["当前子任务意图（已知，单独保留原文）"] == req.active_intent
    assert tok.payload["当前用户指令"] == req.parent
    assert "<think>" not in req.source_content(tok, "<think>")  # text cannot change the role template
    assert req.prompt(Tokens())[-8:] == tuple(map(ord, "<think>\n"))


@pytest.mark.parametrize("body", ["已返回城镇。", "已返回城镇。\n\n当前角色的流心绑定 S。\n上次入场因名望不足失败。"])
def test_summary_length_follows_evidence_and_preserves_paragraphs(body):
    tok = Tokens()
    req = IntentRequest.create("p", "继续主线", ["已返回城镇，流心绑定 S，上次入场因名望不足失败。"],
                               None, 1, SUMMARY_LIMIT)
    prompt = tok.decode(req.prompt(tok))
    assert "有效信息量" in prompt and "技能与键位" in prompt and "不设最低字数" in prompt
    assert all(rule not in prompt for rule in ("优先两三句", "只输出一段中文", "不写按键"))
    memory = IntentMemory(tok)
    assert memory.resolve(req, 0, lambda *_: body) == 1
    restored = IntentMemory(tok)
    restored.restore(memory.checkpoint(), request=req)
    assert restored.records[req.key] == body
    assert restored.resolve(req, 0, lambda *_: pytest.fail("unexpected re-generation")) == 0
    assert body in tok.decode(restored.messages[req.key])


def test_rebuild_keeps_latest_evidence_when_old_summary_or_history_does_not_fit(monkeypatch):
    import guipilot.data.intent_memory as memory
    tok = Tokens()
    older = IntentRequest.create("p", "主线", ["较早" * 200], None, 1, SUMMARY_LIMIT)
    req = IntentRequest.create("p", "主线", ["结算页面已经出现"], older, 2, SUMMARY_LIMIT,
                               active_intent="检查下一项")
    monkeypatch.setattr(memory, "SOURCE_BUDGET", 250)
    source = req.source_content(tok, "过时" * 200)
    assert len(tok.encode(source)) <= 250
    assert "过时过时" not in source and "较早较早" not in source
    assert "结算页面已经出现" in source and "检查下一项" in source


def test_decode_uses_live_parameters_and_restores_modes_even_on_failure():
    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(max_position_embeddings=256)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(1,1)])
            self.seen = []

        def forward(self, input_ids, past_key_values, use_cache):
            assert not torch.is_grad_enabled() and not self.training
            assert use_cache and past_key_values == (None if not self.seen else "local")
            self.seen.append(input_ids.tolist())
            return SimpleNamespace(past_key_values="local",last_hidden_state=torch.zeros((1,1,1)))

    text = Text()
    head = torch.nn.Linear(1, 256)
    tokens = iter([65,1])
    def logits(*_):
        result = torch.zeros(1,1,256)
        result[0,0,next(tokens)] = 10
        return result
    head.forward = logits
    qwen = torch.nn.Module()
    qwen.model = torch.nn.Module()
    qwen.model.language_model = text
    qwen.lm_head = head.eval()
    reset = []
    manager = SimpleNamespace(parameter_execution=lambda *a,**k:nullcontext(),reset_execution_state=lambda:reset.append(1))
    runtime = SimpleNamespace(model=SimpleNamespace(qwen=qwen), resolved_device="cpu",
                              backbone_resident_manager=manager)
    assert generate_summary(runtime,Tokens(),(5,6),5) == "A"
    assert text.seen == [[[5,6]],[[65]]] and reset == [1]
    assert text.training and not head.training
    text.seen.clear()
    with pytest.raises(StopIteration):
        generate_summary(runtime,Tokens(),(5,6),5)
    assert text.training and not head.training and reset == [1,1]


def test_summary_reads_full_vocab_once_and_ignores_extra_output_rows():
    from guipilot.training.intent_summary import _decode

    class CountingTokens:
        vocab_size = 3  # Base vocab excludes the added token at index 3.
        eos_token_id = 1
        all_special_ids = [0, 1, 5]
        reads = 0

        def __len__(self):
            self.reads += 1
            return 4

        def decode(self, ids, **kwargs):
            assert ids == [3, 2, 3]
            return "完成。"

    tokenizer = CountingTokens()
    scores = torch.tensor([50., 0., 0., 0., 100., 99.])

    def logits(ids):
        # Row 0 is blocked; rows 4 and 5 are padding, not valid tokens.
        row = scores.clone()
        row[(3, 2, 3, 1)[len(ids)]] = 10.
        return row

    assert _decode(tokenizer, "cpu", 8, logits) == "完成。"
    assert tokenizer.reads == 1


@pytest.mark.parametrize("end", ["close", "eos", "cap"])
def test_summary_private_tokens_do_not_use_body_budget_or_reach_decoder(monkeypatch, end, caplog):
    from guipilot.training import intent_summary as summary
    monkeypatch.setattr(summary, "THINK_OPEN_ID", 8)
    monkeypatch.setattr(summary, "THINK_CLOSE_ID", 9)
    monkeypatch.setattr(summary, "SUMMARY_THINK_LIMIT", 2)
    caplog.set_level("INFO", logger=summary.LOG.name)
    monkeypatch.setattr(summary.LOG, "propagate", True)

    class SmallTokens(Tokens):
        all_special_ids = [0, 1, 8, 9]
        def __len__(self):
            return 11

        def encode(self, text, **kwargs):
            assert text == "\n\n"
            return [6]

        def decode(self, ids, **kwargs):
            # Only body tokens are ever converted to text.
            assert ids == [4, 5]
            return "可见正文"

    calls = []
    # Logits after the last allowed thought must be consumed exactly once.
    steps = [2, {"eos": 1, "close": 9, "cap": 3}[end]]
    if end == "cap":
        steps.append(7)
    steps.extend([7, 4, 5, 1])
    def logits(ids):
        assert len(ids) == len(calls)
        calls.append(tuple(ids))
        scores = torch.zeros(11)
        scores[8] = 400  # A second opening tag is never allowed.
        if 6 in ids:
            scores[9] = 300  # Nor a closing tag within the body.
        scores[steps[len(calls)-1]] = 10
        return scores

    slots = summary._thinking_slots((7, 8, 10))
    assert slots == 4
    assert summary._decode(SmallTokens(), "cpu", 3, logits, thinking_slots=slots) == "可见正文"
    assert calls[-1] == ((2, 3) if end == "cap" else (2,)) + (9, 6, 4, 5)
    assert "历史摘要思考" in caplog.text
    assert ("达到预算" in caplog.text) == (end == "cap")
    calls.clear()
    with pytest.raises(SummaryTooLong):
        summary._decode(SmallTokens(), "cpu", 2, logits, thinking_slots=slots)


def test_summary_decoder_obeys_token_not_character_budget():
    from guipilot.training.intent_summary import _decode

    class LongToken(Tokens):
        def decode(self, ids, **kwargs):
            return "游戏" * 20 * len(ids)

    calls = []
    def logits(ids):
        calls.append(len(ids))
        return torch.tensor([2., float(len(ids) == 80) * 3, 1.])

    assert _decode(LongToken(), "cpu", SUMMARY_LIMIT, logits) == "游戏" * 1600
    assert len(calls) == 81


def test_2999_and_eos_is_complete_but_3000_raw_tokens_are_not():
    from guipilot.training.intent_summary import _decode
    logits, end = torch.tensor([2., 0., 1.]), torch.tensor([2., 3., 1.])
    assert _decode(Tokens(), "cpu", 3000, lambda ids: end if len(ids) == 2999 else logits) == chr(2)*2999
    with pytest.raises(SummaryTooLong):
        _decode(Tokens(), "cpu", 3000, lambda ids: logits)


def test_retry_uses_fresh_prompt_and_only_commits_the_finished_summary(caplog):
    mem = IntentMemory(Tokens())
    first = IntentRequest.create("a", "升级", ["角色2"], None, 1, 3000)
    second = IntentRequest.create("a", "升级", ["换为角色5"], first, 2, 3000)
    mem.resolve(first, 0, lambda *_: "旧进度")
    prompts = []

    def generate(ids, limit):
        assert limit == 3000
        assert second.key not in mem.records and second.key not in mem.messages
        text = Tokens().decode(ids)
        assert "旧进度" in text and "换为角色5" in text and "错误草稿" not in text
        prompts.append(text)
        if len(prompts) == 1:
            raise SummaryTooLong
        if len(prompts) < 5:
            return "错误草稿" * 750
        return "角色5已登录。"

    assert mem.resolve(second, 0, generate) == 1
    assert len(set(prompts)) == 5
    assert "内容过长" not in prompts[0] and all("内容过长" in p for p in prompts[1:])
    assert mem.records == {second.key: "角色5已登录。"}
    assert set(mem.messages) == {second.key}
    assert caplog.text.count("整稿作废") == 4


def test_summary_memory_rejects_nontext_and_does_not_cache_failure(tmp_path):
    plan = planned(tmp_path,[("a","进城",420),("b","后续",200),("b",None,30)])
    request = plan[2].intent_request
    for result in ("", "<|im_end|>", "<intention>行动</intention>", "<think>"):
        with pytest.raises(ValueError,match="纯文本历史摘要"):
            plan.memory.resolve(request,0,lambda *_:result)
        assert not plan.memory.records and not plan.memory.messages
    assert plan.memory.resolve(request,0,lambda *_:"进城意图") == 1


def test_resume_skips_obsolete_character_drafts_then_reuses_new_checkpoint():
    tok = Tokens()
    first = IntentRequest.create("a", "主线", ["旧角色"], None, 1, SUMMARY_LIMIT)
    second = IntentRequest.create("a", "主线", ["更换角色"], first, 2, SUMMARY_LIMIT)
    mem = IntentMemory(tok)
    mem.restore({"epoch": 0, "records": {first.key: "旧版被截断的半句"}})
    assert not mem.records and not mem.messages
    assert mem.resolve(first, 0, lambda *_: "第一稿完整。") == 1
    saved = mem.checkpoint()
    mem = IntentMemory(tok)
    mem.restore(saved)
    calls = []

    def complete(ids, limit):
        calls.append(tok.decode(ids))
        return "换到新角色。"

    assert mem.resolve(second, 0, complete) == 1
    assert len(calls) == 1 and "第一稿完整。" in calls[0] and "旧版被截断" not in calls[0]
    payload, _ = json.JSONDecoder().raw_decode(calls[0][calls[0].index("{"):])
    assert payload["最近归档的子任务意图（按时间顺序，最后一条最新）"] == ["更换角色"]
    assert payload["上轮摘要（可能已过时，仅供核对背景）"] == "第一稿完整。"
    assert mem.resolve(second, 0, complete) == 0
    assert len(calls) == 1
    mem.restore({**saved, "records": {first.key: "甲" * 3000}})
    assert not mem.records and not mem.messages
    assert mem.resolve(first, 0, lambda *_:"重建进展。") == 1
    assert mem.records == {first.key: "重建进展。"}


def test_latest_summary_only_roundtrip_and_resume_across_multiple_compressions():
    tok = Tokens()
    mem = IntentMemory(tok)
    first = IntentRequest.create("a", "任务", ["整理背包"], None, 1, SUMMARY_LIMIT)
    second = IntentRequest.create("a", "任务", ["离开城镇"], first, 2, SUMMARY_LIMIT)
    third = IntentRequest.create("a", "任务", ["进入副本"], second, 3, SUMMARY_LIMIT)
    drafts = iter(["早期摘要", "近期摘要"])
    assert mem.resolve(first, 0, lambda *_: next(drafts)) == 1
    assert mem.resolve(second, 0, lambda *_: next(drafts)) == 1
    state = json.loads(json.dumps(mem.checkpoint(), sort_keys=True))
    assert state["records"] == {second.key: "近期摘要"}
    assert list(mem.messages) == [second.key]
    assert mem.generated_count == 2
    mem = IntentMemory(tok)
    mem.restore(state, request=second)
    assert not mem.resolve(second, 0, lambda *_: pytest.fail("must not regenerate ancestors"))
    assert mem.messages[second.key] == memory_ids(tok, "近期摘要")
    # Older multi-record snapshots can be ordered arbitrarily.
    state["records"][first.key] = "早期摘要"
    mem.restore(state, request=third)
    assert mem.records == {second.key: "近期摘要"}

    def next_summary(ids, limit):
        prompt = tok.decode(ids)
        assert "近期摘要" in prompt and "早期摘要" not in prompt and "进入副本" in prompt
        assert "整理背包" not in prompt and "离开城镇" not in prompt
        return "最新进展"

    assert mem.resolve(third, 0, next_summary) == 1
    assert mem.checkpoint()["records"] == {third.key: "最新进展"}
    assert mem.resolve(None, 0, lambda *_: pytest.fail("reset must not generate")) == 0
    assert mem.checkpoint()["records"] == {} and not mem.messages


@pytest.mark.parametrize("bad", ["", " ", "未结束\x00", "错\ufffd", "<think>内容</think> 旧摘要",
                                 "<|im_end|>", "甲" * 3000, 123, None], ids=(
    "empty", "blank", "null", "invalid_unicode", "tag", "eos", "long", "number", "missing"))
def test_nonconforming_saved_summary_is_discarded_and_rebuilt(bad):
    mem = IntentMemory(Tokens())
    req = IntentRequest.create("a", "任务", ["进城"], None, 1, SUMMARY_LIMIT)
    state = dict(mem.checkpoint(), epoch=0, records={req.key: bad})
    mem.restore(state, request=req)
    assert not mem.records and not mem.messages
    assert mem.resolve(req, 0, lambda *_: "重新生成。") == 1
    assert mem.checkpoint()["records"] == {req.key: "重新生成。"}


def test_no_foreign_summary_reused_for_epoch_history_or_smaller_budget():
    mem = IntentMemory(Tokens())
    req = IntentRequest.create("a", "任务", ["进城"], None, 1, 10)
    foreign = IntentRequest.create("b", "任务", ["进城"], None, 2, 10)
    for epoch, key, text in [(1, req.key, "错轮次"), (0, foreign.key, "错历史"), (0, req.key, "甲"*11)]:
        mem.restore(dict(mem.checkpoint(), epoch=epoch, records={key: text}), request=req)
        assert mem.resolve(req, 0, lambda *_: "新进展。") == 1
        assert mem.records == {req.key: "新进展。"}
