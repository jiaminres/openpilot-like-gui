from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.data import session_training as data
from guipilot.data.intent_memory import (
    IntentMemory, SUMMARY_CHARACTER_LIMIT, SUMMARY_LIMIT, SUMMARY_PROMPT, memory_ids,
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


def planned(tmp_path, sequence, budget=600, *, frames=False):
    tok = Tokens()
    config = data.SessionTrainingBuildConfig(max_history_prefix_tokens=budget,
        training_mode="joint", prediction_window_ms=500, action_representation=NATIVE_TEXT_V1)
    rows = []
    system = (10, 11)
    task = data.task_history_entry(tok, "主线任务", action_representation=NATIVE_TEXT_V1)
    history = data.append_history_context_state(None, task)
    for i, (child, intent, size) in enumerate(sequence):
        row = make_sample(tmp_path, index=i, segment_id=0)
        turn = replace(row.turn, task_id="parent", task_text="主线任务", subtask_id=child,
                       window_id=str(i), prediction_window_ms=500, assistant_intent_text=intent)
        rows.append(replace(row, turn=turn, base_context_ids=system, history_state=history,
                            uncropped_history_state=history, has_uncropped_history_metadata=True,
                            action_representation=NATIVE_TEXT_V1))
        entry = data.HistoryContextEntry(ids=(500+i,)*size, intent=intent,
                                         task_text=turn.task_text, parent_id="parent", subtask_id=child)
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
        assert "检查背包" not in text and "后续不可见" not in text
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
    assert plan.memory.resolve(plan[5].intent_request, 0, decode) == 2
    after = plan[4]
    assert len(after.context_ids) == after.continuous_prefix_token_count + len(after.current_suffix_ids)
    assert after.base_context_ids == (before.base_context_ids[:-len(before.current_intent_ids)]
                                      + memory_ids(Tokens(), "上次摘要") + before.current_intent_ids)
    assert "上次摘要" in calls[-1] and "尚未发生" not in calls[-1]
    assert all(len(s.context_ids) - len(s.current_suffix_ids) <= 600 for s in plan)


def test_training_cap_is_only_applied_at_prefix_overflow_and_not_during_inference(tmp_path):
    seq = [("a", "进城", 18_000), ("b", "检查背包", 3_000)] + [("b", None, 1_000)] * 40
    train = planned(tmp_path, seq, budget=32_768)
    inference = data.LazySessionTrainingInputPlan(
        train.decisions, train.config, tokenizer=Tokens(), for_inference=True)
    assert train[13].history_token_count > 30_000 and not train[13].intent_request
    sample = train[14]
    assert sample.partial_subtask and sample.intent_request.intents == ("进城",)
    assert sample.intent_request.limit == 2_000 == SUMMARY_LIMIT
    assert sample.summary_reserve == len(memory_ids(Tokens(), "")) + 2_000
    assert sample.current_intent_ids == memory_ids(Tokens(), "检查背包", current=True)
    assert sample.history_token_count == 6_000
    assert [e.ids[0] for e in data.history_context_entries(sample.history_state)] == list(range(508,514))
    assert train[16].history_token_count == 8_000
    assert train[16].continuous_segment_id == sample.continuous_segment_id
    assert not inference[14].partial_subtask and inference[14].history_token_count == 15_000
    assert inference[14].target_ids == train[14].target_ids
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


def test_summary_accepts_long_chinese_text_and_bounds_it_before_checkpointing(tmp_path):
    plan = planned(tmp_path, [("a","进入副本",32_000),("b","交任务",1_000),("b",None,100)], budget=32_768)
    request = plan[2].intent_request
    assert "1000字" in SUMMARY_PROMPT and SUMMARY_CHARACTER_LIMIT == 1_000
    assert request.limit == 2_000
    body = "甲乙丙丁。" * 200
    assert plan.memory.resolve(request, 0, lambda *_: body+"多余文字") == 1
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


def test_new_parent_cannot_inherit_another_parents_summary(tmp_path):
    plan = planned(tmp_path,[("a","去城镇",420),("b","进副本",200),("b",None,30),("c","修理",10)])
    before, row = plan.decisions[:-1], plan.decisions[-1]
    boundary = data.task_history_entry(Tokens(), "新任务", action_representation=NATIVE_TEXT_V1)
    state = data.append_history_context_state(row.uncropped_history_state, boundary)
    row = replace(row, turn=replace(row.turn,task_id="second",task_text="新任务"),uncropped_history_state=state)
    new = data.LazySessionTrainingInputPlan((*before,row),plan.config,tokenizer=Tokens())
    assert new[2].intent_request and new[2].continuous_segment_id != new[3].continuous_segment_id
    assert new[3].intent_request is None
    assert new[3].context_ids == (10,11) + boundary.ids + row.current_suffix_ids


def test_window_contract_preserves_read_only_legacy_descriptor_without_silent_upgrade():
    current = current_sample_contract("joint",500)
    assert current["version"] == 6
    wrapped = dict(current, version=5)
    assert validate_sample_contract(wrapped) == wrapped != current
    legacy = dict(current,version=4,compact_policy="recent_contiguous")
    assert validate_sample_contract(legacy) == legacy != current
    with pytest.raises(ValueError):
        validate_sample_contract(dict(current,compact_policy="recent_contiguous"))


def test_offline_summary_matches_training_input(tmp_path):
    from guipilot.training.intent_summary import resolve_evaluation_sample
    plan = planned(tmp_path,[("a","去城镇",420),("b","进入副本",200),("b",None,30)])
    calls = []

    def model(input_ids, attention_mask, logits_to_keep, past_key_values=None, use_cache=False, **kwargs):
        assert not torch.is_grad_enabled() and logits_to_keep == 1 and use_cache
        assert not kwargs.get("history_clips") and not kwargs.get("pixel_values")
        assert (past_key_values is None) == (not calls)
        calls.append(input_ids.shape[1])
        logits = torch.zeros((1,1,65536))
        logits[0,0,ord("记") if len(calls) == 1 else 1] = 10.
        return SimpleNamespace(logits=logits,past_key_values=SimpleNamespace())

    result = resolve_evaluation_sample(plan,2,model,"cpu")
    assert len(calls) == 2 and calls[1] == 1
    assert not result.summary_reserve and "记" in Tokens().decode(result.context_ids)
    assert resolve_evaluation_sample(plan,2,model,"cpu").context_ids == result.context_ids
    assert len(calls) == 2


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


def test_summary_decoder_does_not_stream_past_the_character_budget():
    from guipilot.training.intent_summary import _decode

    class LongToken(Tokens):
        def decode(self, ids, **kwargs):
            return "游戏" * 20 * len(ids)

    calls = []
    def logits(ids):
        calls.append(len(ids))
        return torch.tensor([2., 0., 1.])

    assert _decode(LongToken(), "cpu", 2000, logits) == "游戏" * 500
    assert len(calls) == 32


def test_summary_memory_rejects_nontext_and_does_not_cache_failure(tmp_path):
    plan = planned(tmp_path,[("a","进城",420),("b","后续",200),("b",None,30)])
    request = plan[2].intent_request
    for result in ("", "<|im_end|>", "<intention>行动</intention>", "<think>"):
        with pytest.raises(ValueError,match="纯文本历史摘要"):
            plan.memory.resolve(request,0,lambda *_:result)
        assert not plan.memory.records and not plan.memory.messages
    assert plan.memory.resolve(request,0,lambda *_:"进城意图") == 1
