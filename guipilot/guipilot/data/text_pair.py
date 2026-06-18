from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class SequencePackingConfig:
  max_context_tokens: int = 32_768
  max_target_loss_tokens: int = 1_024
  micro_batch_size: int = 1
  pad_token_id: int = 248_044
  ignore_index: int = IGNORE_INDEX

  def validate(self) -> None:
    if self.max_context_tokens <= 0:
      raise ValueError("max_context_tokens must be positive")
    if self.max_target_loss_tokens <= 0:
      raise ValueError("max_target_loss_tokens must be positive")
    if self.micro_batch_size <= 0:
      raise ValueError("micro_batch_size must be positive")


@dataclass(frozen=True, slots=True)
class GuiTextPairSample:
  context_ids: tuple[int, ...]
  target_ids: tuple[int, ...]

  @classmethod
  def from_sequences(cls, context_ids: Sequence[int], target_ids: Sequence[int]) -> "GuiTextPairSample":
    return cls(_validate_token_ids(context_ids, field_name="context_ids"), _validate_token_ids(target_ids, field_name="target_ids"))


@dataclass(frozen=True, slots=True)
class GuiTextPairBatch:
  input_ids: torch.LongTensor
  labels: torch.LongTensor
  attention_mask: torch.LongTensor
  context_lengths: tuple[int, ...]
  target_lengths: tuple[int, ...]
  target_chunk_starts: tuple[int, ...]
  history_clips: torch.Tensor | None = None
  frame_indices: torch.LongTensor | None = None
  dt_buckets: torch.LongTensor | None = None
  pixel_values: torch.Tensor | None = None
  pixel_values_videos: torch.Tensor | None = None
  image_grid_thw: torch.LongTensor | None = None
  video_grid_thw: torch.LongTensor | None = None
  mm_token_type_ids: torch.IntTensor | None = None
  continuous_prefix_lengths: tuple[int, ...] = ()
  continuous_suffix_lengths: tuple[int, ...] = ()
  current_context_suffix_lengths: tuple[int, ...] = ()
  continuous_prefix_history_lengths: tuple[int, ...] = ()
  continuous_suffix_history_lengths: tuple[int, ...] = ()
  continuous_safe_commit_lengths: tuple[int, ...] = ()
  continuous_safe_commit_history_lengths: tuple[int, ...] = ()
  loaded_history_start_lengths: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TextPairBatchPlanItem:
  sample_index: int
  target_chunk_start: int


@dataclass(frozen=True, slots=True)
class TextPairBatchCycler:
  samples: tuple[GuiTextPairSample, ...]
  config: SequencePackingConfig
  plan: tuple[TextPairBatchPlanItem, ...]

  @classmethod
  def from_samples(cls, samples: Sequence[GuiTextPairSample], config: SequencePackingConfig = SequencePackingConfig()) -> "TextPairBatchCycler":
    config.validate()
    if not samples:
      raise ValueError("samples cannot be empty")
    immutable_samples = tuple(samples)
    plan: list[TextPairBatchPlanItem] = []
    for sample_index, sample in enumerate(immutable_samples):
      for chunk_start in range(0, len(sample.target_ids), config.max_target_loss_tokens):
        plan.append(TextPairBatchPlanItem(sample_index=sample_index, target_chunk_start=chunk_start))
    if not plan:
      raise ValueError("samples produce no target chunks")
    return cls(samples=immutable_samples, config=config, plan=tuple(plan))

  def batch_for_step(self, step: int) -> GuiTextPairBatch:
    if step < 0:
      raise ValueError("step cannot be negative")
    selected = [
      self.plan[(step * self.config.micro_batch_size + offset) % len(self.plan)]
      for offset in range(self.config.micro_batch_size)
    ]
    return build_text_pair_batch(
      [self.samples[item.sample_index] for item in selected],
      self.config,
      target_chunk_starts=[item.target_chunk_start for item in selected],
    )


def build_text_pair_batch(
  samples: Sequence[GuiTextPairSample],
  config: SequencePackingConfig = SequencePackingConfig(),
  *,
  target_chunk_start: int = 0,
  target_chunk_starts: Sequence[int] | None = None,
) -> GuiTextPairBatch:
  config.validate()
  if not samples:
    raise ValueError("samples cannot be empty")
  if len(samples) > config.micro_batch_size:
    raise ValueError(f"batch size {len(samples)} exceeds micro_batch_size {config.micro_batch_size}")
  if target_chunk_start < 0:
    raise ValueError("target_chunk_start cannot be negative")
  if target_chunk_starts is not None:
    if len(target_chunk_starts) != len(samples):
      raise ValueError("target_chunk_starts length must match samples")
    chunk_start_values = tuple(_validate_chunk_start(value) for value in target_chunk_starts)
  else:
    chunk_start_values = tuple(target_chunk_start for _ in samples)

  packed_inputs: list[list[int]] = []
  packed_labels: list[list[int]] = []
  context_lengths: list[int] = []
  target_lengths: list[int] = []
  chunk_starts: list[int] = []

  for sample, chunk_start in zip(samples, chunk_start_values, strict=True):
    target_chunk = sample.target_ids[chunk_start : chunk_start + config.max_target_loss_tokens]
    if not target_chunk:
      raise ValueError("target_chunk_start is past the sample target length")

    available_context = max(config.max_context_tokens - len(target_chunk), 1)
    context = sample.context_ids[-available_context:]

    input_ids = list(context) + list(target_chunk)
    labels = [config.ignore_index] * len(context) + list(target_chunk)

    packed_inputs.append(input_ids)
    packed_labels.append(labels)
    context_lengths.append(len(context))
    target_lengths.append(len(target_chunk))
    chunk_starts.append(chunk_start)

  max_len = max(len(row) for row in packed_inputs)
  batch_input_ids: list[list[int]] = []
  batch_labels: list[list[int]] = []
  batch_attention: list[list[int]] = []

  for input_ids, labels in zip(packed_inputs, packed_labels, strict=True):
    pad_count = max_len - len(input_ids)
    batch_input_ids.append(input_ids + [config.pad_token_id] * pad_count)
    batch_labels.append(labels + [config.ignore_index] * pad_count)
    batch_attention.append([1] * len(input_ids) + [0] * pad_count)

  return GuiTextPairBatch(
    input_ids=torch.tensor(batch_input_ids, dtype=torch.long),
    labels=torch.tensor(batch_labels, dtype=torch.long),
    attention_mask=torch.tensor(batch_attention, dtype=torch.long),
    context_lengths=tuple(context_lengths),
    target_lengths=tuple(target_lengths),
    target_chunk_starts=tuple(chunk_starts),
  )


def build_continuous_suffix_batch(batch: GuiTextPairBatch) -> GuiTextPairBatch:
  if not batch.continuous_prefix_lengths:
    raise ValueError("batch is missing continuous_prefix_lengths")
  if not batch.continuous_suffix_lengths:
    raise ValueError("batch is missing continuous_suffix_lengths")
  if not batch.current_context_suffix_lengths:
    raise ValueError("batch is missing current_context_suffix_lengths")
  batch_size = int(batch.input_ids.shape[0])
  if not (
    len(batch.continuous_prefix_lengths)
    == len(batch.continuous_suffix_lengths)
    == len(batch.current_context_suffix_lengths)
    == len(batch.target_lengths)
    == batch_size
  ):
    raise ValueError("continuous length metadata must have one entry per sample")
  _validate_continuous_safe_commit_metadata(batch)
  suffix_inputs: list[torch.Tensor] = []
  suffix_labels: list[torch.Tensor] = []
  suffix_attention: list[torch.Tensor] = []
  suffix_mm: list[torch.Tensor] = []
  context_lengths: list[int] = []
  target_lengths: list[int] = []
  max_suffix_len = max(int(length) for length in batch.continuous_suffix_lengths)
  for batch_index in range(batch_size):
    prefix_len = int(batch.continuous_prefix_lengths[batch_index])
    suffix_len = int(batch.continuous_suffix_lengths[batch_index])
    current_context_suffix_len = int(batch.current_context_suffix_lengths[batch_index])
    if prefix_len < 0 or suffix_len <= 0 or current_context_suffix_len <= 0:
      raise ValueError("continuous suffix lengths must be positive, except prefix may be zero")
    if current_context_suffix_len >= suffix_len:
      raise ValueError("continuous suffix must include target tokens after the current context suffix")
    non_pad_len = int(batch.attention_mask[batch_index].sum().item())
    if prefix_len + suffix_len != non_pad_len:
      raise ValueError(
        "continuous prefix/suffix lengths do not match non-padding length: "
        f"prefix={prefix_len} suffix={suffix_len} non_pad={non_pad_len}"
      )
    target_len = suffix_len - current_context_suffix_len
    if target_len != int(batch.target_lengths[batch_index]):
      raise ValueError(
        "continuous suffix target length mismatch: "
        f"suffix_target={target_len} batch_target={batch.target_lengths[batch_index]}"
      )
    start = prefix_len
    end = prefix_len + suffix_len
    pad_count = max_suffix_len - suffix_len
    suffix_inputs.append(_right_pad_tensor(batch.input_ids[batch_index, start:end], pad_count, batch.input_ids.new_tensor(248_044)))
    suffix_labels.append(_right_pad_tensor(batch.labels[batch_index, start:end], pad_count, batch.labels.new_tensor(IGNORE_INDEX)))
    suffix_attention.append(_right_pad_tensor(batch.attention_mask[batch_index, start:end], pad_count, batch.attention_mask.new_tensor(0)))
    if batch.mm_token_type_ids is not None:
      suffix_mm.append(_right_pad_tensor(batch.mm_token_type_ids[batch_index, start:end], pad_count, batch.mm_token_type_ids.new_tensor(0)))
    context_lengths.append(current_context_suffix_len)
    target_lengths.append(target_len)
  mm_token_type_ids = torch.stack(suffix_mm, dim=0).contiguous() if suffix_mm else None
  suffix_history = _slice_history_batch(
    batch,
    start_lengths=batch.continuous_prefix_history_lengths or tuple(0 for _index in range(batch_size)),
    slice_lengths=batch.continuous_suffix_history_lengths or tuple(0 for _index in range(batch_size)),
    first_row_only=False,
  )
  return GuiTextPairBatch(
    input_ids=torch.stack(suffix_inputs, dim=0).contiguous(),
    labels=torch.stack(suffix_labels, dim=0).contiguous(),
    attention_mask=torch.stack(suffix_attention, dim=0).contiguous(),
    context_lengths=tuple(context_lengths),
    target_lengths=tuple(target_lengths),
    target_chunk_starts=batch.target_chunk_starts,
    history_clips=suffix_history[0],
    frame_indices=suffix_history[1],
    dt_buckets=suffix_history[2],
    pixel_values=batch.pixel_values,
    pixel_values_videos=batch.pixel_values_videos,
    image_grid_thw=batch.image_grid_thw,
    video_grid_thw=batch.video_grid_thw,
    mm_token_type_ids=mm_token_type_ids,
    continuous_prefix_lengths=batch.continuous_prefix_lengths,
    continuous_suffix_lengths=batch.continuous_suffix_lengths,
    current_context_suffix_lengths=batch.current_context_suffix_lengths,
    continuous_prefix_history_lengths=tuple(0 for _index in range(batch_size)),
    continuous_suffix_history_lengths=batch.continuous_suffix_history_lengths,
    continuous_safe_commit_lengths=batch.continuous_safe_commit_lengths,
    continuous_safe_commit_history_lengths=batch.continuous_safe_commit_history_lengths,
  )


def build_continuous_prefix_replay_batch(batch: GuiTextPairBatch) -> GuiTextPairBatch:
  if not batch.continuous_prefix_lengths:
    raise ValueError("batch is missing continuous_prefix_lengths")
  prefix_len = int(batch.continuous_prefix_lengths[0])
  if prefix_len <= 0:
    raise ValueError("continuous prefix replay requires a nonzero prefix")
  for batch_index, current_prefix_len in enumerate(batch.continuous_prefix_lengths):
    if int(current_prefix_len) != prefix_len:
      raise ValueError("continuous prefix replay requires all samples to share the same prefix length")
    non_pad_len = int(batch.attention_mask[batch_index].sum().item())
    if prefix_len > non_pad_len:
      raise ValueError(f"continuous prefix length {prefix_len} exceeds non-padding length {non_pad_len}")
    if not torch.equal(batch.input_ids[batch_index, :prefix_len], batch.input_ids[0, :prefix_len]):
      raise ValueError("continuous prefix replay requires identical prefix tokens across samples")
  prefix_mm_token_type_ids = None
  if batch.mm_token_type_ids is not None:
    prefix_mm_token_type_ids = batch.mm_token_type_ids[:1, :prefix_len].contiguous()
    if int((prefix_mm_token_type_ids == 1).sum().item()) != 0:
      raise ValueError("continuous prefix replay cannot contain current Qwen native image tokens")
  batch_size = int(batch.input_ids.shape[0])
  if batch.continuous_prefix_history_lengths:
    prefix_history_lengths = batch.continuous_prefix_history_lengths
  elif batch.history_clips is not None:
    prefix_history_lengths = tuple(int(batch.history_clips.shape[1]) for _index in range(batch_size))
  else:
    prefix_history_lengths = tuple(0 for _index in range(batch_size))
  _validate_continuous_safe_commit_metadata(batch)
  prefix_history = _slice_history_batch(
    batch,
    start_lengths=tuple(0 for _index in range(batch_size)),
    slice_lengths=prefix_history_lengths,
    first_row_only=True,
  )
  return GuiTextPairBatch(
    input_ids=batch.input_ids[:1, :prefix_len].contiguous(),
    labels=torch.full_like(batch.labels[:1, :prefix_len], IGNORE_INDEX),
    attention_mask=batch.attention_mask[:1, :prefix_len].contiguous(),
    context_lengths=(prefix_len,),
    target_lengths=(0,),
    target_chunk_starts=(0,),
    history_clips=prefix_history[0],
    frame_indices=prefix_history[1],
    dt_buckets=prefix_history[2],
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    mm_token_type_ids=prefix_mm_token_type_ids,
    continuous_prefix_lengths=(0,),
    continuous_suffix_lengths=(prefix_len,),
    current_context_suffix_lengths=(prefix_len,),
    continuous_prefix_history_lengths=(0,),
    continuous_suffix_history_lengths=(prefix_history_lengths[0],),
    continuous_safe_commit_lengths=(prefix_len,),
    continuous_safe_commit_history_lengths=(prefix_history_lengths[0],),
  )


def continuous_safe_commit_suffix_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
  _validate_continuous_safe_commit_metadata(batch)
  if not batch.continuous_safe_commit_lengths:
    return ()
  return tuple(
    max(0, int(commit_len) - int(prefix_len))
    for commit_len, prefix_len in zip(batch.continuous_safe_commit_lengths, batch.continuous_prefix_lengths, strict=True)
  )


def _validate_continuous_safe_commit_metadata(batch: GuiTextPairBatch) -> None:
  if not batch.continuous_safe_commit_lengths and not batch.continuous_safe_commit_history_lengths:
    return
  batch_size = int(batch.input_ids.shape[0])
  if not batch.continuous_safe_commit_lengths:
    raise ValueError("continuous_safe_commit_history_lengths requires continuous_safe_commit_lengths")
  if len(batch.continuous_safe_commit_lengths) != batch_size:
    raise ValueError("continuous_safe_commit_lengths must have one entry per sample")
  if not batch.continuous_prefix_lengths or len(batch.continuous_prefix_lengths) != batch_size:
    raise ValueError("continuous_safe_commit_lengths requires continuous_prefix_lengths per sample")
  if not batch.continuous_suffix_lengths or len(batch.continuous_suffix_lengths) != batch_size:
    raise ValueError("continuous_safe_commit_lengths requires continuous_suffix_lengths per sample")
  for index, (commit_len, prefix_len, suffix_len) in enumerate(
    zip(
      batch.continuous_safe_commit_lengths,
      batch.continuous_prefix_lengths,
      batch.continuous_suffix_lengths,
      strict=True,
    )
  ):
    commit_len = int(commit_len)
    prefix_len = int(prefix_len)
    suffix_len = int(suffix_len)
    non_pad_len = int(batch.attention_mask[index].sum().item())
    total_coordinate_non_pad_len = non_pad_len if non_pad_len >= prefix_len + suffix_len else prefix_len + non_pad_len
    if commit_len < prefix_len:
      raise ValueError("continuous_safe_commit_lengths cannot be smaller than continuous_prefix_lengths")
    if commit_len > prefix_len + suffix_len or commit_len > total_coordinate_non_pad_len:
      raise ValueError("continuous_safe_commit_lengths cannot exceed non-padding sample length")
  if batch.continuous_safe_commit_history_lengths:
    if len(batch.continuous_safe_commit_history_lengths) != batch_size:
      raise ValueError("continuous_safe_commit_history_lengths must have one entry per sample")
    if batch.continuous_prefix_history_lengths and len(batch.continuous_prefix_history_lengths) != batch_size:
      raise ValueError("continuous_prefix_history_lengths must have one entry per sample")
    if batch.continuous_suffix_history_lengths and len(batch.continuous_suffix_history_lengths) != batch_size:
      raise ValueError("continuous_suffix_history_lengths must have one entry per sample")
    for index, commit_history_len in enumerate(batch.continuous_safe_commit_history_lengths):
      commit_history_len = int(commit_history_len)
      prefix_history_len = int(batch.continuous_prefix_history_lengths[index]) if batch.continuous_prefix_history_lengths else 0
      suffix_history_len = int(batch.continuous_suffix_history_lengths[index]) if batch.continuous_suffix_history_lengths else 0
      if commit_history_len < prefix_history_len:
        raise ValueError("continuous_safe_commit_history_lengths cannot be smaller than continuous_prefix_history_lengths")
      if commit_history_len > prefix_history_len + suffix_history_len:
        raise ValueError("continuous_safe_commit_history_lengths cannot exceed available history slots")


def _right_pad_tensor(values: torch.Tensor, pad_count: int, pad_value: torch.Tensor) -> torch.Tensor:
  if pad_count <= 0:
    return values.contiguous()
  padding = torch.full((pad_count,), int(pad_value.item()), dtype=values.dtype, device=values.device)
  return torch.cat((values, padding), dim=0)


def _slice_history_batch(
  batch: GuiTextPairBatch,
  *,
  start_lengths: tuple[int, ...],
  slice_lengths: tuple[int, ...],
  first_row_only: bool,
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
  if batch.history_clips is None:
    if any(int(length) > 0 for length in slice_lengths):
      raise ValueError("history length metadata requires history_clips")
    return None, None, None
  batch_size = int(batch.input_ids.shape[0])
  if len(start_lengths) != batch_size or len(slice_lengths) != batch_size:
    raise ValueError("history length metadata must have one entry per sample")
  loaded_starts = (
    tuple(int(value) for value in batch.loaded_history_start_lengths)
    if batch.loaded_history_start_lengths
    else tuple(0 for _index in range(batch_size))
  )
  if len(loaded_starts) != batch_size:
    raise ValueError("loaded_history_start_lengths must have one entry per sample")
  rows = (0,) if first_row_only else tuple(range(batch_size))
  selected_lengths = tuple(int(slice_lengths[row]) for row in rows)
  max_len = max(selected_lengths, default=0)
  if max_len <= 0:
    return None, None, None
  history_slots = int(batch.history_clips.shape[1])
  for row in rows:
    start = int(start_lengths[row])
    length = int(slice_lengths[row])
    loaded_start = int(loaded_starts[row])
    if start < 0 or length < 0:
      raise ValueError("history start/length metadata cannot be negative")
    if start < loaded_start:
      raise ValueError(
        "history slice starts before loaded memory slots: "
        f"start={start} loaded_start={loaded_start}"
      )
    relative_start = start - loaded_start
    if relative_start + length > history_slots:
      raise ValueError(
        "history slice exceeds available memory slots: "
        f"start={start} loaded_start={loaded_start} length={length} slots={history_slots}"
      )
  if (
    first_row_only
    and batch_size == 1
    and int(start_lengths[0]) == 0
    and int(slice_lengths[0]) == history_slots
  ):
    return batch.history_clips, batch.frame_indices, batch.dt_buckets
  clips = torch.zeros(
    (len(rows), max_len, *tuple(batch.history_clips.shape[2:])),
    dtype=batch.history_clips.dtype,
    device=batch.history_clips.device,
  )
  frame_indices = None
  dt_buckets = None
  if batch.frame_indices is not None:
    frame_indices = torch.zeros((len(rows), max_len), dtype=batch.frame_indices.dtype, device=batch.frame_indices.device)
  if batch.dt_buckets is not None:
    dt_buckets = torch.zeros((len(rows), max_len), dtype=batch.dt_buckets.dtype, device=batch.dt_buckets.device)
  for output_row, source_row in enumerate(rows):
    start = int(start_lengths[source_row])
    length = int(slice_lengths[source_row])
    if length <= 0:
      continue
    loaded_start = int(loaded_starts[source_row])
    relative_start = start - loaded_start
    clips[output_row, :length].copy_(batch.history_clips[source_row, relative_start : relative_start + length])
    if frame_indices is not None and batch.frame_indices is not None:
      frame_indices[output_row, :length].copy_(batch.frame_indices[source_row, relative_start : relative_start + length])
    if dt_buckets is not None and batch.dt_buckets is not None:
      dt_buckets[output_row, :length].copy_(batch.dt_buckets[source_row, relative_start : relative_start + length])
  return clips.contiguous(), frame_indices, dt_buckets


def _validate_token_ids(token_ids: Sequence[int], *, field_name: str) -> tuple[int, ...]:
  if not token_ids:
    raise ValueError(f"{field_name} cannot be empty")
  output: list[int] = []
  for index, token_id in enumerate(token_ids):
    if isinstance(token_id, bool) or not isinstance(token_id, int):
      raise ValueError(f"{field_name}[{index}] must be an integer token id")
    if token_id < 0:
      raise ValueError(f"{field_name}[{index}] cannot be negative")
    output.append(int(token_id))
  return tuple(output)


def _validate_chunk_start(value: int) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError("target_chunk_starts must contain integer offsets")
  if value < 0:
    raise ValueError("target_chunk_starts cannot contain negative offsets")
  return int(value)
