"""A protocol changes conditioning, never the recorded supervised answer."""
import hashlib

import pytest

from guipilot.action_protocol import build_action_protocol, compose_system_prompt
from guipilot.data.session_training import (
    SessionTrainingBuildConfig, SessionTrainingBatchCycler,
    build_session_training_samples, build_session_training_cycler,
    build_session_training_batch, session_training_target_labels,
    HISTORY_PREFIX_BUDGET,
)
from guipilot.inference.prompt import build_qwen_gui_conversation_prompt
from tests.test_decision_sample_contract import Tokenizer, timeline, row


def recording(tmp_path):
    return timeline(tmp_path/'recording',
        [row(0), row(20, ('KEY_A',)), row(100), row(180), row(220, ('KEY_B',)), row(260)],
        [row(10, ('KEY_A',)), row(90), row(200, ('KEY_B',))])


def config(protocol=None, **kwargs):
    return SessionTrainingBuildConfig(max_history_prefix_tokens=32768,
        history_frame_height=8, history_frame_width=16, action_protocol=protocol, **kwargs)


def test_protocol_changes_conditioning_plan_not_stable_decisions_or_targets_or_raw_material(tmp_path):
    root = recording(tmp_path)
    raw_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in root.iterdir() if p.is_file()}
    tokenizer, protocol = Tokenizer(), build_action_protocol()
    old = build_session_training_cycler((root,), tokenizer=tokenizer,
        config=config(train_start_tokens=False, loss_weighting='inverse_frequency'), micro_batch_size=2)
    new = build_session_training_cycler((root,), tokenizer=tokenizer,
        config=config(protocol, train_start_tokens=False, loss_weighting='inverse_frequency'), micro_batch_size=2)
    assert len(old.samples) == len(new.samples)
    for left, right in zip(old.samples, new.samples, strict=True):
        assert right.turn.system_prompt == compose_system_prompt(left.turn.system_prompt, protocol=protocol)
        assert left.target_ids == right.target_ids
        assert session_training_target_labels(left, train_start_tokens=False) == session_training_target_labels(
            right, train_start_tokens=False)
        assert left.current_image_path == right.current_image_path
        assert left.history_frame_count == right.history_frame_count
        assert left.base_context_ids != right.base_context_ids
    for name in ('dataset_fingerprint', 'sample_fingerprint'):
        assert getattr(old, name) == getattr(new, name)
    for name in ('ordered_data_fingerprint', 'input_plan_fingerprint'):
        assert getattr(old, name) != getattr(new, name)
    assert old.token_loss_policy.counts == new.token_loss_policy.counts
    assert old.token_loss_policy.checksum != new.token_loss_policy.checksum
    assert new.action_protocol == protocol.to_dict()
    assert raw_before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in root.iterdir() if p.is_file()}


def test_training_and_online_prefill_share_exact_protocol_context_once(tmp_path):
    root = recording(tmp_path)
    tokenizer, protocol = Tokenizer(), build_action_protocol()
    sample = build_session_training_samples((root,), tokenizer=tokenizer, config=config(protocol))[0]
    prompt = build_qwen_gui_conversation_prompt(tokenizer=tokenizer,
        system_prompt='desktop helper', task_text=sample.turn.task_text,
        current_image_token_count=sample.turn.current_image_token_count,
        action_protocol=protocol)
    assert prompt.token_ids == sample.context_ids
    already = build_qwen_gui_conversation_prompt(tokenizer=tokenizer,
        system_prompt=sample.turn.system_prompt, task_text=sample.turn.task_text,
        current_image_token_count=sample.turn.current_image_token_count, action_protocol=protocol.to_dict())
    assert already.token_ids == prompt.token_ids


def test_protocol_dictionary_is_context_only_not_additional_loss_targets(tmp_path):
    root = recording(tmp_path)
    sample = build_session_training_samples((root,), tokenizer=Tokenizer(), config=config(build_action_protocol()))[0]
    batch = build_session_training_batch((sample,), max_context_tokens=32768,
        context_budget_kind=HISTORY_PREFIX_BUDGET, train_start_tokens=False,
        shared_prefix_token_count=0, shared_prefix_history_count=0,
        continuous_segment_id=sample.continuous_segment_id)
    assert (batch.labels[0, :len(sample.context_ids)] == -100).all()
    labels = session_training_target_labels(sample, train_start_tokens=False)
    assert len(labels) == len(sample.target_ids)
    assert labels[0] == -100


def test_protocol_metadata_is_copied_validated_and_cannot_claim_unmodified_samples(tmp_path):
    root = recording(tmp_path)
    tokenizer, protocol = Tokenizer(), build_action_protocol()
    payload = protocol.to_dict()
    cfg = config(payload)
    payload['text'] = 'modified by caller'
    assert cfg.action_protocol == protocol.to_dict()
    samples = build_session_training_samples((root,), tokenizer=tokenizer, config=config())
    with pytest.raises(ValueError, match='declared action protocol'):
        SessionTrainingBatchCycler.from_samples(samples, action_protocol=protocol)
    bound = build_session_training_cycler((root,), tokenizer=tokenizer, config=config(protocol))
    bound.action_protocol['text'] = 'tampered'
    with pytest.raises(ValueError):
        bound.batch_for_step()


def test_protocol_fixed_system_still_counts_against_history_budget(tmp_path):
    root = recording(tmp_path)
    with pytest.raises((RuntimeError, ValueError), match='budget|context'):
        build_session_training_samples((root,), tokenizer=Tokenizer(),
            config=SessionTrainingBuildConfig(max_history_prefix_tokens=64,
                action_protocol=build_action_protocol(), history_frame_height=8, history_frame_width=16))[0]
