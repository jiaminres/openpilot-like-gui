"""Loss-only start-tag policy: keep teacher-forced inputs and data identity."""
from dataclasses import fields, replace
import json

import numpy as np
import pytest
import torch

from guipilot.capture import GuiInputSnapshot, load_recording_session
from guipilot.data.session_training import (
    HISTORY_PREFIX_BUDGET,
    SessionTrainingBatchCycler,
    SessionTrainingBuildConfig,
    TrainingMode,
    build_session_training_batch,
    build_session_training_cycler,
    build_session_training_samples,
    session_training_supervised_target_count,
    session_training_target_labels,
    streaming_shared_continuous_prefix_metadata,
)
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models.gui_tokens import (
    DT_TOKEN_ID_BY_MS,
    FINAL_VOCAB_SIZE,
    GUI_ACTION_STEP_BEGIN as BEGIN,
    GUI_ACTION_STEP_END as END,
    INTENTION_BEGIN_TOKEN_ID as INTENT,
    INTENTION_END_TOKEN_ID as INTENT_END,
    QWEN_IM_END_TOKEN_ID as EOS,
)
from tests.canonical_recording_helpers import EventfulTestSessionWriter


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [1000 + ord(char) % 60_000 for char in text]


def _config(train_start_tokens=True):
    return SessionTrainingBuildConfig(
        max_history_prefix_tokens=2048,
        history_frame_height=8,
        history_frame_width=16,
        train_start_tokens=train_start_tokens,
    )


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "session"
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    with EventfulTestSessionWriter(
        path, system_prompt="test desktop", capture_width=16, capture_height=8,
        capture_region={"left": 0, "top": 0, "width": 16, "height": 8}, overwrite=True,
    ) as writer:
        writer.start_task("test task")
        for index in range(7):
            writer.write_step(
                frame, timestamp_ms=index * 130,
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=index * 0.13, cursor_x=index, cursor_y=0,
                    keys_down=("KEY_A",) if index % 2 else (),
                ),
            )
        writer.finish_task(status="achieved")
    payload = load_recording_session(path)
    payload["frame_intent_overrides"] = {
        "1": {"mode": "text", "text": "close menu"},
        "3": {"mode": "empty"},
    }
    payload["frame_training_overrides"] = {"2": {"mode": "exclude"}}
    (path / "session.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def samples(recording):
    return build_session_training_samples((recording,), tokenizer=_Tokenizer(), config=_config())


def _batch(samples, **kwargs):
    prefix, history = streaming_shared_continuous_prefix_metadata(samples)
    return build_session_training_batch(
        samples, max_context_tokens=2048, context_budget_kind=HISTORY_PREFIX_BUDGET,
        shared_prefix_token_count=prefix, shared_prefix_history_count=history,
        continuous_segment_id=samples[0].continuous_segment_id, **kwargs,
    )


def _active_count(batch, ignore_index=IGNORE_INDEX):
    return int((batch.labels[:, 1:] != ignore_index).sum().item())


def _assert_same_input_batch(left, right):
    for item in fields(left):
        if item.name in {"labels", "loss_weights"}:
            continue
        a, b = getattr(left, item.name), getattr(right, item.name)
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), item.name
        else:
            assert a == b, item.name


def test_direct_action_masks_start_and_program_tail_but_not_dt_key_end_or_eos(samples):
    sample = samples[0]
    assert sample.target_ids[0] == BEGIN
    assert session_training_target_labels(sample) == sample.target_ids
    masked = session_training_target_labels(sample, train_start_tokens=False)
    assert masked == (IGNORE_INDEX,) + sample.target_ids[1:-1] + (IGNORE_INDEX,)
    assert masked[-2] == EOS and masked[-1] == IGNORE_INDEX
    assert END in masked and any(value in DT_TOKEN_ID_BY_MS.values() for value in masked)
    assert session_training_supervised_target_count(sample, train_start_tokens=False) == len(masked) - 2


def test_nonempty_intention_masks_only_intent_start_and_action_starts(samples):
    sample = samples[1]
    assert sample.target_ids[0] == INTENT
    assert sample.turn.assistant_intent_text == "close menu"
    masked = session_training_target_labels(sample, train_start_tokens=False)
    ignored = [index for index, value in enumerate(masked) if value == IGNORE_INDEX]
    assert ignored == [0, sample.target_ids.index(INTENT_END) + 1, sample.target_ids.index(BEGIN), len(masked) - 1]
    end = sample.target_ids.index(INTENT_END)
    assert masked[end] == INTENT_END
    assert masked[end + 1] == IGNORE_INDEX  # only the program separator, not body newlines
    assert masked[1:end] == sample.target_ids[1:end]


def test_explicit_empty_intention_also_masks_its_fixed_closing_tag(samples):
    sample = next(item for item in samples if item.turn.assistant_intent_text == "")
    assert sample.target_ids[:2] == (INTENT, INTENT_END)
    masked = session_training_target_labels(sample, train_start_tokens=False)
    ignored = [index for index, value in enumerate(masked) if value == IGNORE_INDEX]
    assert ignored == [0, 1, 2, sample.target_ids.index(BEGIN), len(masked) - 1]
    assert masked[2] == IGNORE_INDEX
    assert masked[-2:] == (EOS, IGNORE_INDEX)


def test_only_first_action_start_is_fixed_later_starts_learn_trajectory_continuation(samples):
    dt = DT_TOKEN_ID_BY_MS[33]
    # Even an unexpected GUI-looking token inside nonempty intent is not an
    # action-structure position: mask positions, not that vocabulary class.
    target = (INTENT, 1234, BEGIN, INTENT_END, 1010, BEGIN, dt, END, BEGIN, dt, END, EOS, 1010)
    sample = replace(samples[0], target_ids=target)
    masked = session_training_target_labels(sample, train_start_tokens=False)
    assert [i for i, value in enumerate(masked) if value == IGNORE_INDEX] == [0, 4, 5, 12]
    assert masked[2] == BEGIN and masked[3] == INTENT_END
    assert masked[8] == BEGIN
    assert session_training_supervised_target_count(sample, train_start_tokens=False) == len(target) - 4


def test_body_newlines_stay_supervised_and_separator_matching_is_exact(samples):
    dt = DT_TOKEN_ID_BY_MS[33]
    target = (INTENT, 1234, 1010, 1235, INTENT_END, 1010, BEGIN, dt, END, EOS, 1010)
    sample = replace(samples[0], target_ids=target)
    masked = session_training_target_labels(sample, train_start_tokens=False)
    assert masked[2] == 1010
    assert masked[5] == masked[-1] == IGNORE_INDEX
    unexpected = replace(sample, target_ids=target[:5] + (999, 1010) + target[6:])
    unexpected_labels = session_training_target_labels(unexpected, train_start_tokens=False)
    assert unexpected_labels[5:7] == (999, 1010)
    unrecognized = replace(sample, program_separator_token_ids=(444,))
    unrecognized_labels = session_training_target_labels(unrecognized, train_start_tokens=False)
    assert unrecognized_labels[5] == unrecognized_labels[-1] == 1010


def test_program_separator_can_be_multiple_tokens_without_masking_body_occurrences(samples):
    dt = DT_TOKEN_ID_BY_MS[33]
    target = (INTENT, 900, 901, 1234, INTENT_END, 900, 901, BEGIN, dt, END, EOS, 900, 901)
    sample = replace(samples[0], target_ids=target, program_separator_token_ids=(900, 901))
    masked = session_training_target_labels(sample, train_start_tokens=False)
    assert masked[1:3] == (900, 901)
    assert [i for i, token in enumerate(masked) if token == IGNORE_INDEX] == [0, 5, 6, 7, 11, 12]
    assert masked[4] == INTENT_END and masked[-3] == EOS


@pytest.mark.parametrize("train_start_tokens", [True, False])
def test_excluded_sample_never_contributes_to_labels_or_count(samples, train_start_tokens):
    sample = replace(samples[0], turn=replace(samples[0].turn, training_mode=TrainingMode("exclude", "test")))
    assert not sample.turn.loss_enabled
    assert session_training_supervised_target_count(sample, train_start_tokens=train_start_tokens) == 0
    assert session_training_target_labels(sample, train_start_tokens=train_start_tokens) == (
        IGNORE_INDEX,
    ) * len(sample.target_ids)


def test_mask_changes_only_labels_in_real_batch_with_padding_and_images(samples):
    full = _batch(samples[:4])
    masked = _batch(samples[:4], train_start_tokens=False)
    _assert_same_input_batch(full, masked)
    assert not torch.equal(full.labels, masked.labels)
    for row, sample in enumerate(samples[:4]):
        start = masked.context_lengths[row]
        length = masked.target_lengths[row]
        assert tuple(masked.labels[row, start:start + length].tolist()) == session_training_target_labels(
            sample, train_start_tokens=False)
        assert torch.equal(masked.input_ids[row, start:start + length], torch.tensor(sample.target_ids))
    assert _active_count(masked) == sum(
        session_training_supervised_target_count(sample, train_start_tokens=False) for sample in samples[:4])


def test_full_and_loaded_prefix_delta_use_identical_target_masks(samples):
    selected = samples[3:5]
    prefix, history = streaming_shared_continuous_prefix_metadata(selected)
    full = _batch(selected, train_start_tokens=False)
    delta = _batch(selected, train_start_tokens=False,
                   loaded_prefix_token_count=prefix, loaded_history_start=history)
    for row, length in enumerate(delta.context_lengths):
        target_length = delta.target_lengths[row]
        assert torch.equal(
            delta.labels[row, length:length + target_length],
            full.labels[row, full.context_lengths[row]:full.context_lengths[row] + target_length])
    assert _active_count(full) == _active_count(delta)


def test_factory_mask_does_not_change_raw_targets_history_or_fingerprints(recording):
    enabled = build_session_training_cycler(
        (recording,), tokenizer=_Tokenizer(), config=_config(), micro_batch_size=2)
    disabled = build_session_training_cycler(
        (recording,), tokenizer=_Tokenizer(), config=_config(False), micro_batch_size=2)
    assert enabled.train_start_tokens is True and disabled.train_start_tokens is False
    assert enabled.samples == disabled.samples
    for attribute in ("dataset_fingerprint", "sample_fingerprint", "ordered_data_fingerprint",
                      "input_plan_fingerprint", "epoch_sample_count", "epoch_step_count",
                      "max_continuous_suffix_tokens", "max_logical_input_tokens"):
        assert getattr(enabled, attribute) == getattr(disabled, attribute), attribute
    a, b = enabled.batch_for_step(), disabled.batch_for_step()
    _assert_same_input_batch(a, b)
    assert _active_count(a) > _active_count(b)
    assert disabled.metrics_for_last_batch()["train_start_tokens"] is False


@pytest.mark.parametrize("train_start_tokens", [True, False])
def test_window_previews_match_real_loss_tokens_across_short_segments_and_epoch_wrap(samples, train_start_tokens):
    split = tuple(replace(sample, continuous_segment_id=0 if i < 2 else 1 if i < 5 else 2)
                  for i, sample in enumerate(samples))
    cycler = SessionTrainingBatchCycler.from_samples(
        split, max_history_prefix_tokens=2048, micro_batch_size=2, train_start_tokens=train_start_tokens)
    while cycler.sample_cursor < len(split):
        before = cycler.sample_cursor
        size, tokens = cycler.next_accumulation_window_size(max_microbatches=9, remaining_steps=20)
        assert size > 0 and cycler.sample_cursor == before
        assert tokens == cycler.supervised_token_count_for_next_batches(size)
        assert tokens == sum(_active_count(cycler.batch_for_step()) for _ in range(size))
    assert cycler.sample_cursor == len(split)
    before = cycler.sample_cursor
    tokens = cycler.supervised_token_count_for_next_batches(5)
    assert cycler.sample_cursor == before
    assert tokens == sum(_active_count(cycler.batch_for_step()) for _ in range(5))


def test_streaming_window_start_preallocations_and_replay_keep_the_same_mask(samples):
    enabled = SessionTrainingBatchCycler.from_samples(samples, max_history_prefix_tokens=2048, micro_batch_size=2)
    disabled = SessionTrainingBatchCycler.from_samples(
        samples, max_history_prefix_tokens=2048, micro_batch_size=2, train_start_tokens=False)
    enabled.seek_sample_cursor(3)
    disabled.seek_sample_cursor(3)
    expected = disabled.supervised_token_count_for_next_batches(1)
    replay_a, suffix_a = enabled.prepare_streaming_window_start()
    replay_b, suffix_b = disabled.prepare_streaming_window_start()
    _assert_same_input_batch(replay_a, replay_b)
    assert torch.equal(replay_a.labels, replay_b.labels)
    _assert_same_input_batch(suffix_a, suffix_b)
    assert _active_count(replay_b) == 0
    assert _active_count(suffix_b) == expected
    assert _active_count(suffix_a) > expected


def test_actual_causal_ce_ignores_start_prediction_but_still_trains_its_input_embedding(samples):
    from guipilot.training.qwen_lora_resident_training import masked_causal_lm_loss_from_hidden

    torch.manual_seed(37)
    batch = _batch(samples[:1], train_start_tokens=False)
    embedding = torch.nn.Embedding(FINAL_VOCAB_SIZE, 4)
    head = torch.nn.Linear(4, FINAL_VOCAB_SIZE, bias=False)
    hidden = embedding(batch.input_ids).cumsum(dim=1)
    hidden.retain_grad()
    loss = masked_causal_lm_loss_from_hidden(
        hidden, head, batch.labels,
        prevalidated_supervised_token_count=session_training_supervised_target_count(
            samples[0], train_start_tokens=False))
    assert torch.isfinite(loss)
    loss.backward()
    supervised = batch.labels[:, 1:] != IGNORE_INDEX
    assert torch.count_nonzero(hidden.grad[:, :-1][~supervised]) == 0
    assert torch.all(hidden.grad[:, :-1][supervised].abs().sum(dim=-1) > 0)
    assert embedding.weight.grad[BEGIN].abs().sum() > 0


def test_custom_ignore_index_applies_to_start_and_excluded_positions(samples):
    ignore = -777
    masked = _batch(samples[:4], train_start_tokens=False, ignore_index=ignore)
    assert _active_count(masked, ignore) == sum(
        session_training_supervised_target_count(sample, train_start_tokens=False) for sample in samples[:4])
    assert not torch.any(masked.labels == IGNORE_INDEX)


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_non_boolean_policy_is_rejected_without_truthiness_coercion(samples, value):
    with pytest.raises(ValueError, match="train_start_tokens must be a bool"):
        _config(value).validate()
    with pytest.raises(ValueError, match="train_start_tokens must be a bool"):
        SessionTrainingBatchCycler.from_samples(samples, train_start_tokens=value)
    with pytest.raises(ValueError, match="train_start_tokens must be a bool"):
        _batch(samples[:1], train_start_tokens=value)
    with pytest.raises(ValueError, match="train_start_tokens must be a bool"):
        session_training_target_labels(samples[0], train_start_tokens=value)
    with pytest.raises(ValueError, match="train_start_tokens must be a bool"):
        session_training_supervised_target_count(samples[0], train_start_tokens=value)
