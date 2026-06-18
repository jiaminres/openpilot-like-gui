import pytest
import torch

from guipilot.data import (
  GuiTextPairBatch,
  GuiTextPairSample,
  SequencePackingConfig,
  TextPairBatchCycler,
  build_continuous_prefix_replay_batch,
  build_continuous_suffix_batch,
  build_text_pair_batch,
  continuous_safe_commit_suffix_lengths,
)
from guipilot.data.text_pair import IGNORE_INDEX


def test_text_pair_batch_masks_context_and_keeps_target_loss():
  sample = GuiTextPairSample.from_sequences(context_ids=[1, 2, 3, 4], target_ids=[10, 11, 12])
  batch = build_text_pair_batch([sample], SequencePackingConfig(max_context_tokens=8, max_target_loss_tokens=2))

  assert batch.input_ids.tolist() == [[1, 2, 3, 4, 10, 11]]
  assert batch.labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 10, 11]]
  assert batch.attention_mask.tolist() == [[1, 1, 1, 1, 1, 1]]
  assert batch.context_lengths == (4,)
  assert batch.target_lengths == (2,)


def test_text_pair_batch_trims_context_to_leave_target_window():
  sample = GuiTextPairSample.from_sequences(context_ids=list(range(10)), target_ids=[100, 101, 102])
  batch = build_text_pair_batch([sample], SequencePackingConfig(max_context_tokens=6, max_target_loss_tokens=2))

  assert batch.input_ids.tolist() == [[6, 7, 8, 9, 100, 101]]
  assert batch.labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 100, 101]]


def test_text_pair_batch_supports_target_chunks():
  sample = GuiTextPairSample.from_sequences(context_ids=[1, 2], target_ids=[10, 11, 12, 13])
  batch = build_text_pair_batch(
    [sample],
    SequencePackingConfig(max_context_tokens=8, max_target_loss_tokens=2),
    target_chunk_start=2,
  )

  assert batch.input_ids.tolist() == [[1, 2, 12, 13]]
  assert batch.labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, 12, 13]]
  assert batch.target_chunk_starts == (2,)


def test_text_pair_batch_supports_per_sample_target_chunks():
  samples = [
    GuiTextPairSample.from_sequences(context_ids=[1, 2], target_ids=[10, 11, 12, 13]),
    GuiTextPairSample.from_sequences(context_ids=[3, 4], target_ids=[20, 21, 22, 23]),
  ]
  batch = build_text_pair_batch(
    samples,
    SequencePackingConfig(max_context_tokens=8, max_target_loss_tokens=2, micro_batch_size=2),
    target_chunk_starts=[0, 2],
  )

  assert batch.input_ids.tolist() == [[1, 2, 10, 11], [3, 4, 22, 23]]
  assert batch.labels.tolist() == [
    [IGNORE_INDEX, IGNORE_INDEX, 10, 11],
    [IGNORE_INDEX, IGNORE_INDEX, 22, 23],
  ]
  assert batch.target_chunk_starts == (0, 2)


def test_text_pair_batch_cycler_walks_sample_chunks():
  samples = [
    GuiTextPairSample.from_sequences(context_ids=[1], target_ids=[10, 11, 12]),
    GuiTextPairSample.from_sequences(context_ids=[2], target_ids=[20, 21]),
  ]
  cycler = TextPairBatchCycler.from_samples(
    samples,
    SequencePackingConfig(max_context_tokens=8, max_target_loss_tokens=2, micro_batch_size=2),
  )

  first = cycler.batch_for_step(0)
  second = cycler.batch_for_step(1)

  assert first.input_ids.tolist() == [[1, 10, 11], [1, 12, 248044]]
  assert first.labels.tolist() == [[IGNORE_INDEX, 10, 11], [IGNORE_INDEX, 12, IGNORE_INDEX]]
  assert first.attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
  assert first.target_chunk_starts == (0, 2)
  assert second.input_ids.tolist() == [[2, 20, 21], [1, 10, 11]]
  assert second.target_chunk_starts == (0, 0)


def test_continuous_suffix_batch_supports_private_multi_sample_suffixes():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2, 3, 10, 11, 248044], [1, 2, 3, 20, 21, 22]], dtype=torch.long),
    labels=torch.tensor(
      [
        [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 11, IGNORE_INDEX],
        [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 21, 22],
      ],
      dtype=torch.long,
    ),
    attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long),
    context_lengths=(4, 4),
    target_lengths=(1, 2),
    target_chunk_starts=(0, 0),
    history_clips=torch.zeros((2, 1, 12, 2, 2), dtype=torch.uint8),
    frame_indices=torch.tensor([[3], [3]], dtype=torch.long),
    dt_buckets=torch.tensor([[4], [4]], dtype=torch.long),
    pixel_values=torch.ones((2, 3), dtype=torch.float32),
    image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long),
    mm_token_type_ids=torch.tensor([[0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1]], dtype=torch.int32),
    continuous_prefix_lengths=(3, 3),
    continuous_suffix_lengths=(2, 3),
    current_context_suffix_lengths=(1, 1),
  )

  suffix = build_continuous_suffix_batch(batch)

  assert suffix.input_ids.tolist() == [[10, 11, 248044], [20, 21, 22]]
  assert suffix.labels.tolist() == [[IGNORE_INDEX, 11, IGNORE_INDEX], [IGNORE_INDEX, 21, 22]]
  assert suffix.attention_mask.tolist() == [[1, 1, 0], [1, 1, 1]]
  assert suffix.context_lengths == (1, 1)
  assert suffix.target_lengths == (1, 2)
  assert suffix.history_clips is None
  assert suffix.frame_indices is None
  assert suffix.dt_buckets is None
  assert suffix.pixel_values is batch.pixel_values
  assert suffix.image_grid_thw is batch.image_grid_thw
  assert suffix.mm_token_type_ids.tolist() == [[1, 1, 0], [1, 1, 1]]


def test_continuous_safe_commit_suffix_lengths_report_stable_suffix_prefix():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2, 3, 10, 11, 248044], [1, 2, 3, 20, 21, 22]], dtype=torch.long),
    labels=torch.tensor(
      [
        [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 11, IGNORE_INDEX],
        [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 22],
      ],
      dtype=torch.long,
    ),
    attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long),
    context_lengths=(4, 5),
    target_lengths=(1, 1),
    target_chunk_starts=(0, 0),
    continuous_prefix_lengths=(3, 3),
    continuous_suffix_lengths=(2, 3),
    current_context_suffix_lengths=(1, 2),
    continuous_safe_commit_lengths=(3, 4),
  )

  suffix = build_continuous_suffix_batch(batch)

  assert continuous_safe_commit_suffix_lengths(batch) == (0, 1)
  assert continuous_safe_commit_suffix_lengths(suffix) == (0, 1)
  assert suffix.continuous_safe_commit_lengths == (3, 4)


def test_continuous_prefix_replay_batch_uses_single_shared_prefix():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2, 3, 10], [1, 2, 3, 20]], dtype=torch.long),
    labels=torch.full((2, 4), IGNORE_INDEX, dtype=torch.long),
    attention_mask=torch.ones((2, 4), dtype=torch.long),
    context_lengths=(4, 4),
    target_lengths=(1, 1),
    target_chunk_starts=(0, 0),
    history_clips=torch.zeros((2, 1, 12, 2, 2), dtype=torch.uint8),
    frame_indices=torch.tensor([[3], [3]], dtype=torch.long),
    dt_buckets=torch.tensor([[4], [4]], dtype=torch.long),
    mm_token_type_ids=torch.zeros((2, 4), dtype=torch.int32),
    continuous_prefix_lengths=(3, 3),
    continuous_suffix_lengths=(1, 1),
    current_context_suffix_lengths=(1, 1),
  )

  prefix = build_continuous_prefix_replay_batch(batch)

  assert prefix.input_ids.tolist() == [[1, 2, 3]]
  assert prefix.labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]]
  assert prefix.attention_mask.tolist() == [[1, 1, 1]]
  assert prefix.context_lengths == (3,)
  assert prefix.history_clips is not None
  assert tuple(prefix.history_clips.shape) == (1, 1, 12, 2, 2)
  assert prefix.frame_indices is not None
  assert prefix.frame_indices.tolist() == [[3]]


def test_continuous_prefix_replay_rejects_non_shared_prefix_tokens():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2, 3, 10], [1, 9, 3, 20]], dtype=torch.long),
    labels=torch.full((2, 4), IGNORE_INDEX, dtype=torch.long),
    attention_mask=torch.ones((2, 4), dtype=torch.long),
    context_lengths=(4, 4),
    target_lengths=(1, 1),
    target_chunk_starts=(0, 0),
    continuous_prefix_lengths=(3, 3),
    continuous_suffix_lengths=(1, 1),
    current_context_suffix_lengths=(1, 1),
  )

  with pytest.raises(ValueError, match="identical prefix tokens"):
    build_continuous_prefix_replay_batch(batch)


def test_text_pair_sample_rejects_invalid_token_ids():
  with pytest.raises(ValueError, match="context_ids\\[0\\] must be an integer"):
    GuiTextPairSample.from_sequences(context_ids=[True], target_ids=[1])
  with pytest.raises(ValueError, match="target_ids\\[0\\] cannot be negative"):
    GuiTextPairSample.from_sequences(context_ids=[1], target_ids=[-1])
