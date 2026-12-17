"""The frozen corpus objective follows actual masked labels and window cuts."""
from collections import Counter
from dataclasses import replace
import math

import pytest
import torch

from guipilot.data.session_training import (
    SessionTrainingBatchCycler, SessionTrainingBuildConfig, build_session_training_cycler,
    session_training_target_labels,
)
from guipilot.data.text_pair import (
    IGNORE_INDEX, build_continuous_prefix_replay_batch, build_continuous_suffix_batch,
)
from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN as BEGIN
from guipilot.training.token_loss_policy import LOSS_MASK_POLICY, TokenLossPolicy
from tests.test_session_start_token_loss import (
    _Tokenizer, _assert_same_input_batch, _batch,
    recording as recording, samples as samples,
)


def _cycler(samples, **kwargs):
    return SessionTrainingBatchCycler.from_samples(samples, max_history_prefix_tokens=2048,
        micro_batch_size=2, train_start_tokens=False, loss_weighting="inverse_frequency", **kwargs)


def _mass(batch):
    valid = batch.labels[:, 1:] != IGNORE_INDEX
    if batch.loss_weights is None:
        return float(valid.sum())
    return batch.loss_weights[:, 1:][valid].double().sum().item()


def test_full_training_corpus_not_batch_local_counts_and_masked_tags(samples):
    cycler = _cycler(samples)
    policy = cycler.token_loss_policy
    expected = Counter(token for sample in samples for token in session_training_target_labels(
        sample, train_start_tokens=False) if token != IGNORE_INDEX)
    assert dict(policy.counts) == expected
    assert BEGIN not in expected  # These real fixture spans each contain one action.
    assert samples[0].program_separator_token_ids[0] not in expected
    assert policy.mask_policy == LOSS_MASK_POLICY
    batch = cycler.batch_for_step()
    assert batch.loss_weights.shape == batch.labels.shape
    assert batch.loss_weights.dtype == torch.float32
    valid = batch.labels != IGNORE_INDEX
    assert torch.all(batch.loss_weights[~valid] == 0)
    assert torch.all(torch.isfinite(batch.loss_weights[valid]) & (batch.loss_weights[valid] > 0))
    for token, weight in zip(batch.labels[valid], batch.loss_weights[valid], strict=True):
        assert weight.item() == torch.tensor(policy.reference / expected[token.item()], dtype=torch.float32).item()
    assert batch.input_ids.device.type == "cpu"


def test_uniform_keeps_none_and_mode_does_not_change_any_input_or_fingerprint(recording):
    kwargs = dict(max_history_prefix_tokens=2048, history_frame_height=8, history_frame_width=16,
        train_start_tokens=False)
    uniform = build_session_training_cycler((recording,), tokenizer=_Tokenizer(), micro_batch_size=2,
        config=SessionTrainingBuildConfig(**kwargs))
    inverse = build_session_training_cycler((recording,), tokenizer=_Tokenizer(), micro_batch_size=2,
        config=SessionTrainingBuildConfig(**kwargs, loss_weighting="inverse_frequency"))
    assert uniform.token_loss_policy is None
    assert uniform.batch_for_step().loss_weights is None
    uniform.seek_sample_cursor(0)
    assert uniform.samples == inverse.samples
    for name in ("dataset_fingerprint", "sample_fingerprint", "ordered_data_fingerprint", "input_plan_fingerprint"):
        assert getattr(uniform, name) == getattr(inverse, name), name
    a, b = uniform.batch_for_step(), inverse.batch_for_step()
    _assert_same_input_batch(a, b)
    assert torch.equal(a.labels, b.labels)
    metrics = inverse.metrics_for_last_batch()
    assert metrics["loss_weighting"] == "inverse_frequency"
    assert metrics["loss_mask_policy"] == LOSS_MASK_POLICY
    assert metrics["loss_objective_checksum"] == inverse.token_loss_policy.checksum


def test_policy_reuse_keeps_full_corpus_counts_for_a_selected_batch(samples):
    cycler = _cycler(samples)
    policy = TokenLossPolicy.from_dict(cycler.token_loss_policy.to_dict())
    batch = _batch(samples[3:5], train_start_tokens=False, token_loss_policy=policy)
    assert batch.loss_weights is not None
    expected = _batch(samples[3:5], train_start_tokens=False)
    _assert_same_input_batch(batch, expected)
    assert dict(policy.counts) != Counter(token for sample in samples[3:5] for token in
        session_training_target_labels(sample, train_start_tokens=False) if token != IGNORE_INDEX)
    with pytest.raises(ValueError, match="absent"):
        _batch((replace(samples[0], target_ids=samples[0].target_ids + (777_777,)),),
            train_start_tokens=False, token_loss_policy=policy)


def test_loss_weights_survive_loaded_prefix_suffix_and_pure_replay(samples):
    cycler = _cycler(samples)
    cycler.seek_sample_cursor(3)
    count = cycler.supervised_weight_mass_for_next_batches(1)
    replay, suffix = cycler.prepare_streaming_window_start()
    assert replay.loss_weights is not None and torch.count_nonzero(replay.loss_weights) == 0
    assert suffix.loss_weights is not None and _mass(suffix) == pytest.approx(count, rel=1e-12)
    cycler.seek_sample_cursor(3)
    full = cycler.batch_for_step()
    sliced = build_continuous_suffix_batch(full)
    replay_again = build_continuous_prefix_replay_batch(full)
    assert _mass(sliced) == _mass(full)
    assert replay_again.loss_weights is not None and torch.count_nonzero(replay_again.loss_weights) == 0
    assert torch.count_nonzero(replay_again.labels != IGNORE_INDEX) == 0


def test_weight_mass_previews_match_real_labels_across_segments_save_cuts_and_wrap(samples):
    samples = tuple(replace(sample, continuous_segment_id=0 if i < 2 else 1) for i, sample in enumerate(samples))
    cycler = _cycler(samples)
    while cycler.sample_cursor < len(samples):
        before = cycler.sample_cursor
        size, mass = cycler.next_accumulation_window_weight_mass(9, 20, steps_until_save=2)
        size_tokens, _ = cycler.next_accumulation_window_size(9, 20, steps_until_save=2)
        assert size == size_tokens and 0 < size <= 2 and cycler.sample_cursor == before
        assert mass == cycler.supervised_weight_mass_for_next_batches(size)
        assert mass == pytest.approx(math.fsum(_mass(cycler.batch_for_step()) for _ in range(size)), rel=1e-12)
    before = cycler.sample_cursor
    expected = cycler.supervised_weight_mass_for_next_batches(6)
    assert cycler.sample_cursor == before
    assert expected == pytest.approx(math.fsum(_mass(cycler.batch_for_step()) for _ in range(6)), rel=1e-12)


@pytest.mark.parametrize("field,value", [("loss_weighting", "uniform"), ("train_start_tokens", True),
                                       ("token_loss_policy", None)])
def test_loss_objective_cannot_be_changed_inside_a_cycler(samples, field, value):
    cycler = _cycler(samples)
    setattr(cycler, field, value)
    with pytest.raises(RuntimeError, match="frozen"):
        cycler.supervised_weight_mass_for_next_batches(1)
    with pytest.raises(RuntimeError, match="frozen"):
        cycler.batch_for_step()


def test_wrong_policy_identity_and_uniform_with_policy_are_rejected(samples):
    cycler = _cycler(samples)
    policy = cycler.token_loss_policy
    with pytest.raises(ValueError, match="identity"):
        _cycler(samples, token_loss_policy=replace(policy, ordered_data_fingerprint="a" * 64))
    with pytest.raises(ValueError, match="uniform"):
        SessionTrainingBatchCycler.from_samples(samples, token_loss_policy=policy)
    with pytest.raises(ValueError, match="policy"):
        _batch(samples[:1], train_start_tokens=True, token_loss_policy=policy)
