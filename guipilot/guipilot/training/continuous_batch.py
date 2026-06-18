from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import ceil
from typing import Any, Sequence

import torch


class CommitStateSource(str, Enum):
  DETACHED_REPLAY = "detached_replay"
  WORKING_BATCH = "working_batch"
  QWEN_NATIVE_FRAME = "qwen_native_frame"


@dataclass(frozen=True, slots=True)
class BaseKVState:
  state_id: str
  context_token_count: int
  full_kv_block_table: tuple[int, ...] = ()
  linear_state_ref: str | None = None

  def validate(self) -> None:
    if not self.state_id:
      raise ValueError("state_id cannot be empty")
    if self.context_token_count < 0:
      raise ValueError("context_token_count cannot be negative")
    if any(block < 0 for block in self.full_kv_block_table):
      raise ValueError("full_kv_block_table cannot contain negative block ids")


@dataclass(frozen=True, slots=True)
class ContinuousBatchSamplePlan:
  sample_id: str
  base_state_id: str
  sample_prefix_len: int
  sample_suffix_len: int
  sample_positions: tuple[int, ...]
  full_kv_working_block_table: tuple[int, ...]
  loss_token_indices: tuple[int, ...]

  def validate(self) -> None:
    if not self.sample_id:
      raise ValueError("sample_id cannot be empty")
    if not self.base_state_id:
      raise ValueError("base_state_id cannot be empty")
    if self.sample_prefix_len < 0:
      raise ValueError("sample_prefix_len cannot be negative")
    if self.sample_suffix_len <= 0:
      raise ValueError("sample_suffix_len must be positive")
    expected_positions = tuple(range(self.sample_prefix_len, self.sample_prefix_len + self.sample_suffix_len))
    if self.sample_positions != expected_positions:
      raise ValueError("sample_positions must be contiguous logical suffix positions")
    invalid_loss_indices = [index for index in self.loss_token_indices if index < 0 or index >= self.sample_suffix_len]
    if invalid_loss_indices:
      raise ValueError(f"loss_token_indices outside suffix: {invalid_loss_indices}")


@dataclass(frozen=True, slots=True)
class ContinuousBatchPlan:
  base_state: BaseKVState
  samples: tuple[ContinuousBatchSamplePlan, ...]
  max_context_tokens: int
  kv_block_size_tokens: int

  @property
  def sample_prefix_lens(self) -> tuple[int, ...]:
    return tuple(sample.sample_prefix_len for sample in self.samples)

  @property
  def sample_suffix_lens(self) -> tuple[int, ...]:
    return tuple(sample.sample_suffix_len for sample in self.samples)

  @property
  def sample_positions(self) -> tuple[tuple[int, ...], ...]:
    return tuple(sample.sample_positions for sample in self.samples)

  @property
  def full_kv_working_block_table(self) -> tuple[tuple[int, ...], ...]:
    return tuple(sample.full_kv_working_block_table for sample in self.samples)

  def validate(self) -> None:
    self.base_state.validate()
    if self.max_context_tokens <= 0:
      raise ValueError("max_context_tokens must be positive")
    if self.kv_block_size_tokens <= 0:
      raise ValueError("kv_block_size_tokens must be positive")
    if not self.samples:
      raise ValueError("continuous batch must contain at least one sample")
    seen_sample_ids: set[str] = set()
    seen_working_blocks: set[int] = set()
    for sample in self.samples:
      sample.validate()
      if sample.sample_id in seen_sample_ids:
        raise ValueError(f"duplicate sample_id: {sample.sample_id}")
      seen_sample_ids.add(sample.sample_id)
      if sample.base_state_id != self.base_state.state_id:
        raise ValueError("all samples in a continuous batch must share the same base_state")
      if sample.sample_prefix_len != self.base_state.context_token_count:
        raise ValueError("sample_prefix_len must match base_state.context_token_count")
      if sample.sample_prefix_len + sample.sample_suffix_len > self.max_context_tokens:
        raise ValueError(
          "sample exceeds max_context_tokens: "
          f"prefix={sample.sample_prefix_len} suffix={sample.sample_suffix_len} max={self.max_context_tokens}"
        )
      overlap = seen_working_blocks.intersection(sample.full_kv_working_block_table)
      if overlap:
        raise ValueError(f"samples must not share private working KV blocks: {sorted(overlap)}")
      seen_working_blocks.update(sample.full_kv_working_block_table)


@dataclass(frozen=True, slots=True)
class CommitStateUpdate:
  base_state_id: str
  source: CommitStateSource
  committed_token_count: int
  context_token_count_after_commit: int
  position_base: int

  def validate(self) -> None:
    if self.source != CommitStateSource.DETACHED_REPLAY:
      raise RuntimeError(f"Commit state requires detached replay source, got {self.source.value}")
    if self.committed_token_count <= 0:
      raise ValueError("committed_token_count must be positive")
    if self.context_token_count_after_commit < self.committed_token_count:
      raise ValueError("context_token_count_after_commit is smaller than committed_token_count")
    if self.position_base != self.context_token_count_after_commit:
      raise ValueError("position_base must match context_token_count_after_commit")


@dataclass(frozen=True, slots=True)
class FullAttentionKVCacheSpec:
  layer_count: int
  block_count: int
  block_size_tokens: int
  kv_heads: int
  head_dim: int
  dtype: torch.dtype = torch.bfloat16
  device: torch.device | str = "cuda"

  @property
  def bytes_per_block_per_layer(self) -> int:
    return 2 * self.block_size_tokens * self.kv_heads * self.head_dim * torch.empty((), dtype=self.dtype).element_size()

  @property
  def total_bytes(self) -> int:
    return self.layer_count * self.block_count * self.bytes_per_block_per_layer

  def validate(self) -> None:
    for name, value in (
      ("layer_count", self.layer_count),
      ("block_count", self.block_count),
      ("block_size_tokens", self.block_size_tokens),
      ("kv_heads", self.kv_heads),
      ("head_dim", self.head_dim),
    ):
      if value <= 0:
        raise ValueError(f"{name} must be positive")
    resolved = torch.device(self.device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
      raise RuntimeError("CUDA KV cache requires CUDA-enabled torch")


class FullAttentionKVBlockPool:
  def __init__(self, spec: FullAttentionKVCacheSpec) -> None:
    spec.validate()
    self.spec = spec
    requested_device = torch.device(spec.device)
    shape = (spec.layer_count, spec.block_count, spec.block_size_tokens, spec.kv_heads, spec.head_dim)
    self.keys = torch.empty(shape, dtype=spec.dtype, device=requested_device)
    self.values = torch.empty(shape, dtype=spec.dtype, device=requested_device)
    self.device = self.keys.device
    self._free_blocks = list(range(spec.block_count))
    self._allocated_blocks: set[int] = set()

  @property
  def free_block_count(self) -> int:
    return len(self._free_blocks)

  @property
  def allocated_block_count(self) -> int:
    return len(self._allocated_blocks)

  def allocate(self, block_count: int) -> tuple[int, ...]:
    if block_count <= 0:
      raise ValueError("block_count must be positive")
    if block_count > len(self._free_blocks):
      raise RuntimeError(
        "KV block pool exhausted: "
        f"requested={block_count} free={len(self._free_blocks)}"
      )
    blocks = tuple(self._free_blocks[:block_count])
    del self._free_blocks[:block_count]
    self._allocated_blocks.update(blocks)
    for block in blocks:
      self.keys[:, block].zero_()
      self.values[:, block].zero_()
    return blocks

  def release(self, blocks: tuple[int, ...]) -> None:
    if not blocks:
      raise ValueError("blocks cannot be empty")
    for block in blocks:
      if block not in self._allocated_blocks:
        raise RuntimeError(f"KV block {block} is not allocated")
    for block in blocks:
      self._allocated_blocks.remove(block)
      self._free_blocks.append(block)
    self._free_blocks.sort()

  def layer_block_view(self, *, layer_index: int, block_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    self._validate_layer_and_block(layer_index=layer_index, block_id=block_id)
    return self.keys[layer_index, block_id], self.values[layer_index, block_id]

  def write_sequence(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    key_states: torch.Tensor,
    value_states: torch.Tensor,
  ) -> None:
    self._validate_sequence_tensors(key_states=key_states, value_states=value_states)
    self.validate_block_table(block_table)
    for block_id in block_table:
      key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=block_id)
      key_block.zero_()
      value_block.zero_()
    self.write_sequence_at(
      layer_index=layer_index,
      block_table=block_table,
      token_offset=0,
      key_states=key_states,
      value_states=value_states,
    )

  def write_sequence_at(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    token_offset: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
  ) -> None:
    self._validate_sequence_tensors(key_states=key_states, value_states=value_states)
    self._validate_sequence_range(
      block_table=block_table,
      token_offset=token_offset,
      token_count=int(key_states.shape[0]),
      operation="write",
    )
    cursor = 0
    token_count = int(key_states.shape[0])
    while cursor < token_count:
      absolute_token = token_offset + cursor
      block_table_index = absolute_token // self.spec.block_size_tokens
      block_offset = absolute_token % self.spec.block_size_tokens
      block_id = block_table[block_table_index]
      take = min(self.spec.block_size_tokens - block_offset, token_count - cursor)
      key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=block_id)
      key_block[block_offset : block_offset + take].copy_(key_states[cursor : cursor + take])
      value_block[block_offset : block_offset + take].copy_(value_states[cursor : cursor + take])
      cursor += take

  def read_sequence(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    token_count: int,
    token_offset: int = 0,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    self._validate_sequence_range(
      block_table=block_table,
      token_offset=token_offset,
      token_count=token_count,
      operation="read",
    )
    key_chunks: list[torch.Tensor] = []
    value_chunks: list[torch.Tensor] = []
    cursor = 0
    while cursor < token_count:
      absolute_token = token_offset + cursor
      block_table_index = absolute_token // self.spec.block_size_tokens
      block_offset = absolute_token % self.spec.block_size_tokens
      block_id = block_table[block_table_index]
      take = min(self.spec.block_size_tokens - block_offset, token_count - cursor)
      key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=block_id)
      key_chunks.append(key_block[block_offset : block_offset + take])
      value_chunks.append(value_block[block_offset : block_offset + take])
      cursor += take
    return torch.cat(key_chunks, dim=0), torch.cat(value_chunks, dim=0)

  def validate_block_table(self, block_table: tuple[int, ...]) -> None:
    if not block_table:
      raise ValueError("block_table cannot be empty")
    invalid = [block for block in block_table if block not in self._allocated_blocks]
    if invalid:
      raise RuntimeError(f"block_table references unallocated KV blocks: {invalid}")

  def _validate_layer_and_block(self, *, layer_index: int, block_id: int) -> None:
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")
    if block_id < 0 or block_id >= self.spec.block_count:
      raise ValueError(f"block_id must be in [0, {self.spec.block_count - 1}]")
    if block_id not in self._allocated_blocks:
      raise RuntimeError(f"KV block {block_id} is not allocated")

  def _validate_sequence_tensors(self, *, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
    expected_tail = (self.spec.kv_heads, self.spec.head_dim)
    if tuple(key_states.shape[1:]) != expected_tail:
      raise ValueError(f"key_states must have shape [tokens, {self.spec.kv_heads}, {self.spec.head_dim}]")
    if tuple(value_states.shape[1:]) != expected_tail:
      raise ValueError(f"value_states must have shape [tokens, {self.spec.kv_heads}, {self.spec.head_dim}]")
    if key_states.shape != value_states.shape:
      raise ValueError("key_states and value_states must have identical shape")
    if key_states.dtype != self.spec.dtype or value_states.dtype != self.spec.dtype:
      raise ValueError("key_states and value_states dtype must match KV cache dtype")
    if key_states.device != self.device or value_states.device != self.device:
      raise ValueError("key_states and value_states device must match KV cache device")

  def _validate_sequence_range(
    self,
    *,
    block_table: tuple[int, ...],
    token_offset: int,
    token_count: int,
    operation: str,
  ) -> None:
    if token_offset < 0:
      raise ValueError("token_offset cannot be negative")
    if token_count <= 0:
      raise ValueError("token_count must be positive")
    self.validate_block_table(block_table)
    capacity = len(block_table) * self.spec.block_size_tokens
    if token_offset + token_count > capacity:
      raise RuntimeError(
        f"KV sequence {operation} exceeds block table capacity: "
        f"offset={token_offset} tokens={token_count} capacity={capacity}"
      )


@dataclass(frozen=True, slots=True)
class LinearAttentionStateSpec:
  layer_count: int
  state_shape: tuple[int, ...]
  dtype: torch.dtype = torch.float32
  device: torch.device | str = "cuda"

  @property
  def total_bytes(self) -> int:
    element_count = self.layer_count
    for dim in self.state_shape:
      element_count *= dim
    return element_count * torch.empty((), dtype=self.dtype).element_size()

  def validate(self) -> None:
    if self.layer_count <= 0:
      raise ValueError("layer_count must be positive")
    if not self.state_shape:
      raise ValueError("state_shape cannot be empty")
    if any(dim <= 0 for dim in self.state_shape):
      raise ValueError("state_shape dimensions must be positive")
    resolved = torch.device(self.device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
      raise RuntimeError("CUDA linear attention state requires CUDA-enabled torch")


class LinearAttentionStateStore:
  def __init__(self, spec: LinearAttentionStateSpec) -> None:
    spec.validate()
    self.spec = spec
    requested_device = torch.device(spec.device)
    self.states = torch.zeros((spec.layer_count, *spec.state_shape), dtype=spec.dtype, device=requested_device)
    self.device = self.states.device

  def state_view(self, layer_index: int) -> torch.Tensor:
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")
    return self.states[layer_index]

  def zero_layer(self, layer_index: int) -> None:
    self.state_view(layer_index).zero_()


@dataclass(frozen=True, slots=True)
class QwenLinearAttentionCacheSpec:
  layer_count: int
  batch_size: int
  conv_dim: int
  conv_kernel_size: int
  num_value_heads: int
  key_head_dim: int
  value_head_dim: int
  conv_dtype: torch.dtype = torch.bfloat16
  recurrent_dtype: torch.dtype = torch.float32
  device: torch.device | str = "cuda"

  @property
  def conv_state_shape(self) -> tuple[int, int, int, int]:
    return (self.layer_count, self.batch_size, self.conv_dim, self.conv_kernel_size)

  @property
  def recurrent_state_shape(self) -> tuple[int, int, int, int, int]:
    return (
      self.layer_count,
      self.batch_size,
      self.num_value_heads,
      self.key_head_dim,
      self.value_head_dim,
    )

  @property
  def conv_state_bytes(self) -> int:
    return _shape_numel(self.conv_state_shape) * torch.empty((), dtype=self.conv_dtype).element_size()

  @property
  def recurrent_state_bytes(self) -> int:
    return _shape_numel(self.recurrent_state_shape) * torch.empty((), dtype=self.recurrent_dtype).element_size()

  @property
  def total_bytes(self) -> int:
    return self.conv_state_bytes + self.recurrent_state_bytes

  def validate(self) -> None:
    for name, value in (
      ("layer_count", self.layer_count),
      ("batch_size", self.batch_size),
      ("conv_dim", self.conv_dim),
      ("conv_kernel_size", self.conv_kernel_size),
      ("num_value_heads", self.num_value_heads),
      ("key_head_dim", self.key_head_dim),
      ("value_head_dim", self.value_head_dim),
    ):
      if value <= 0:
        raise ValueError(f"{name} must be positive")
    resolved = torch.device(self.device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
      raise RuntimeError("CUDA Qwen linear attention cache requires CUDA-enabled torch")


class QwenLinearAttentionCacheStore:
  def __init__(self, spec: QwenLinearAttentionCacheSpec) -> None:
    spec.validate()
    self.spec = spec
    requested_device = torch.device(spec.device)
    self.conv_states = torch.zeros(spec.conv_state_shape, dtype=spec.conv_dtype, device=requested_device)
    self.recurrent_states = torch.zeros(spec.recurrent_state_shape, dtype=spec.recurrent_dtype, device=requested_device)
    self.device = self.conv_states.device

  def conv_state_view(self, layer_index: int) -> torch.Tensor:
    self._validate_layer_index(layer_index)
    return self.conv_states[layer_index]

  def recurrent_state_view(self, layer_index: int) -> torch.Tensor:
    self._validate_layer_index(layer_index)
    return self.recurrent_states[layer_index]

  def zero_layer(self, layer_index: int) -> None:
    self.conv_state_view(layer_index).zero_()
    self.recurrent_state_view(layer_index).zero_()

  def replace_layer_state(
    self,
    layer_index: int,
    *,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
  ) -> None:
    target_conv = self.conv_state_view(layer_index)
    target_recurrent = self.recurrent_state_view(layer_index)
    if conv_states.shape != target_conv.shape:
      raise ValueError(f"conv_states shape {tuple(conv_states.shape)} != expected {tuple(target_conv.shape)}")
    if recurrent_states.shape != target_recurrent.shape:
      raise ValueError(
        f"recurrent_states shape {tuple(recurrent_states.shape)} != expected {tuple(target_recurrent.shape)}"
      )
    new_conv_states = self.conv_states.clone()
    new_recurrent_states = self.recurrent_states.clone()
    new_conv_states[layer_index].copy_(conv_states.detach())
    new_recurrent_states[layer_index].copy_(recurrent_states.detach())
    self.conv_states = new_conv_states
    self.recurrent_states = new_recurrent_states
    self.device = self.conv_states.device

  def _validate_layer_index(self, layer_index: int) -> None:
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")


@dataclass(frozen=True, slots=True)
class QwenCacheLayerSnapshot:
  model_layer_index: int
  layer_type: str
  has_previous_state: bool
  full_kv_token_count: int
  conv_states: torch.Tensor | None = None
  recurrent_states: torch.Tensor | None = None


def _normalize_full_kv_working_tables(
  block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
  if not block_table:
    return ((),)
  first = block_table[0]
  if isinstance(first, tuple):
    tables = tuple(tuple(int(block) for block in table) for table in block_table)  # type: ignore[arg-type]
  else:
    tables = (tuple(int(block) for block in block_table),)  # type: ignore[arg-type]
  if not tables:
    raise ValueError("full_kv_block_table cannot be empty")
  for table in tables:
    if not table:
      raise ValueError("per-sample full_kv_block_table cannot be empty")
    if any(block < 0 for block in table):
      raise ValueError("full_kv_block_table cannot contain negative block ids")
  return tables


class QwenCacheLayerAdapter:
  def __init__(
    self,
    *,
    layer_type: str,
    model_layer_index: int,
    full_layer_index: int | None,
    linear_layer_index: int | None,
    full_kv_pool: FullAttentionKVBlockPool,
    linear_cache_store: QwenLinearAttentionCacheStore,
    full_kv_block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
    base_full_kv_block_table: tuple[int, ...] = (),
    base_full_kv_token_count: int = 0,
  ) -> None:
    self.layer_type = layer_type
    self.model_layer_index = model_layer_index
    self.full_layer_index = full_layer_index
    self.linear_layer_index = linear_layer_index
    self.full_kv_pool = full_kv_pool
    self.linear_cache_store = linear_cache_store
    self.full_kv_block_tables = _normalize_full_kv_working_tables(full_kv_block_table)
    self.full_kv_block_table = self.full_kv_block_tables[0]
    self.base_full_kv_block_table = base_full_kv_block_table
    self.base_full_kv_token_count = base_full_kv_token_count
    self.has_previous_state = layer_type == "linear_attention" and base_full_kv_token_count > 0
    self.full_kv_token_count = 0
    if self.base_full_kv_token_count < 0:
      raise ValueError("base_full_kv_token_count cannot be negative")
    if self.layer_type == "full_attention" and self.base_full_kv_token_count > 0 and not self.base_full_kv_block_table:
      raise ValueError("base_full_kv_block_table is required when base_full_kv_token_count is positive")

  @property
  def conv_states(self) -> torch.Tensor:
    if self.linear_layer_index is None:
      raise ValueError("conv_states is only available for linear_attention layers")
    return self.linear_cache_store.conv_state_view(self.linear_layer_index).detach().clone()

  @property
  def recurrent_states(self) -> torch.Tensor:
    if self.linear_layer_index is None:
      raise ValueError("recurrent_states is only available for linear_attention layers")
    return self.linear_cache_store.recurrent_state_view(self.linear_layer_index).detach().clone()

  def update_full_attention(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if self.full_layer_index is None:
      raise ValueError("full-attention update called on a non-full-attention layer")
    if key_states.ndim != 4 or value_states.ndim != 4:
      raise ValueError("key_states and value_states must have shape [batch, heads, tokens, head_dim]")
    if key_states.shape != value_states.shape:
      raise ValueError("key_states and value_states must have identical shape")
    batch_size = int(key_states.shape[0])
    if len(self.full_kv_block_tables) != batch_size:
      raise RuntimeError(
        "QwenCacheLayerAdapter working block tables must match batch size: "
        f"tables={len(self.full_kv_block_tables)} batch={batch_size}"
      )
    output_keys: list[torch.Tensor] = []
    output_values: list[torch.Tensor] = []
    self.full_kv_token_count = int(key_states.shape[2])
    base_keys: torch.Tensor | None = None
    base_values: torch.Tensor | None = None
    if self.base_full_kv_token_count > 0:
      base_keys, base_values = self.full_kv_pool.read_sequence(
        layer_index=self.full_layer_index,
        block_table=self.base_full_kv_block_table,
        token_count=self.base_full_kv_token_count,
      )
    for batch_index, block_table in enumerate(self.full_kv_block_tables):
      sequence_keys = key_states[batch_index].permute(1, 0, 2).contiguous()
      sequence_values = value_states[batch_index].permute(1, 0, 2).contiguous()
      self.full_kv_pool.write_sequence(
        layer_index=self.full_layer_index,
        block_table=block_table,
        key_states=sequence_keys,
        value_states=sequence_values,
      )
      current_keys, current_values = self.full_kv_pool.read_sequence(
        layer_index=self.full_layer_index,
        block_table=block_table,
        token_count=self.full_kv_token_count,
      )
      if base_keys is not None and base_values is not None:
        current_keys = torch.cat((base_keys, current_keys), dim=0)
        current_values = torch.cat((base_values, current_values), dim=0)
      output_keys.append(current_keys.permute(1, 0, 2).contiguous())
      output_values.append(current_values.permute(1, 0, 2).contiguous())
    return (
      torch.stack(output_keys, dim=0).contiguous(),
      torch.stack(output_values, dim=0).contiguous(),
    )

  def get_seq_length(self) -> int:
    return self.base_full_kv_token_count

  def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
    if query_length <= 0:
      raise ValueError("query_length must be positive")
    return self.base_full_kv_token_count + query_length, 0

  def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
    if self.linear_layer_index is None:
      raise ValueError("conv_states is only available for linear_attention layers")
    target = self.linear_cache_store.conv_state_view(self.linear_layer_index)
    if conv_states.shape != target.shape:
      raise ValueError(f"conv_states shape {tuple(conv_states.shape)} != expected {tuple(target.shape)}")
    target.copy_(conv_states)
    self.has_previous_state = True
    return target

  def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
    if self.linear_layer_index is None:
      raise ValueError("recurrent_states is only available for linear_attention layers")
    target = self.linear_cache_store.recurrent_state_view(self.linear_layer_index)
    if recurrent_states.shape != target.shape:
      raise ValueError(f"recurrent_states shape {tuple(recurrent_states.shape)} != expected {tuple(target.shape)}")
    target.copy_(recurrent_states)
    return target

  def snapshot(self) -> QwenCacheLayerSnapshot:
    if self.layer_type == "linear_attention":
      return QwenCacheLayerSnapshot(
        model_layer_index=self.model_layer_index,
        layer_type=self.layer_type,
        has_previous_state=self.has_previous_state,
        full_kv_token_count=self.full_kv_token_count,
        conv_states=self.conv_states.detach().clone(),
        recurrent_states=self.recurrent_states.detach().clone(),
      )
    return QwenCacheLayerSnapshot(
      model_layer_index=self.model_layer_index,
      layer_type=self.layer_type,
      has_previous_state=self.has_previous_state,
      full_kv_token_count=self.full_kv_token_count,
    )

  def restore(self, snapshot: QwenCacheLayerSnapshot) -> None:
    if snapshot.model_layer_index != self.model_layer_index:
      raise ValueError("snapshot model_layer_index does not match cache layer")
    if snapshot.layer_type != self.layer_type:
      raise ValueError("snapshot layer_type does not match cache layer")
    self.has_previous_state = snapshot.has_previous_state
    self.full_kv_token_count = snapshot.full_kv_token_count
    if self.layer_type == "linear_attention":
      if snapshot.conv_states is None or snapshot.recurrent_states is None:
        raise ValueError("linear_attention snapshot is missing conv/recurrent states")
      if self.linear_layer_index is None:
        raise ValueError("linear_attention cache layer is missing linear_layer_index")
      self.linear_cache_store.replace_layer_state(
        self.linear_layer_index,
        conv_states=snapshot.conv_states,
        recurrent_states=snapshot.recurrent_states,
      )


class QwenContinuousCacheAdapter:
  def __init__(
    self,
    *,
    layer_types: tuple[str, ...],
    full_kv_pool: FullAttentionKVBlockPool,
    linear_cache_store: QwenLinearAttentionCacheStore,
    full_kv_block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
    base_full_kv_block_table: tuple[int, ...] = (),
    base_full_kv_token_count: int = 0,
  ) -> None:
    if not layer_types:
      raise ValueError("layer_types cannot be empty")
    self.layer_types = layer_types
    self.full_kv_pool = full_kv_pool
    self.linear_cache_store = linear_cache_store
    self.full_kv_working_block_tables = _normalize_full_kv_working_tables(full_kv_block_table)
    self.full_kv_block_table = self.full_kv_working_block_tables[0]
    self.base_full_kv_block_table = base_full_kv_block_table
    self.base_full_kv_token_count = base_full_kv_token_count
    self.layers: list[QwenCacheLayerAdapter] = []
    full_layer_index = 0
    linear_layer_index = 0
    for model_layer_index, layer_type in enumerate(layer_types):
      if layer_type == "full_attention":
        self.layers.append(
          QwenCacheLayerAdapter(
            layer_type=layer_type,
            model_layer_index=model_layer_index,
            full_layer_index=full_layer_index,
            linear_layer_index=None,
            full_kv_pool=full_kv_pool,
            linear_cache_store=linear_cache_store,
            full_kv_block_table=full_kv_block_table,
            base_full_kv_block_table=base_full_kv_block_table,
            base_full_kv_token_count=base_full_kv_token_count,
          )
        )
        full_layer_index += 1
      elif layer_type == "linear_attention":
        self.layers.append(
          QwenCacheLayerAdapter(
            layer_type=layer_type,
            model_layer_index=model_layer_index,
            full_layer_index=None,
            linear_layer_index=linear_layer_index,
            full_kv_pool=full_kv_pool,
            linear_cache_store=linear_cache_store,
            full_kv_block_table=full_kv_block_table,
            base_full_kv_block_table=base_full_kv_block_table,
            base_full_kv_token_count=base_full_kv_token_count,
          )
        )
        linear_layer_index += 1
      else:
        raise ValueError(f"Unsupported Qwen layer_type for continuous cache: {layer_type}")
    if full_layer_index > full_kv_pool.spec.layer_count:
      raise ValueError(
        f"layer_types require {full_layer_index} full-attention cache layers, "
        f"but pool only has {full_kv_pool.spec.layer_count}"
      )
    if linear_layer_index > linear_cache_store.spec.layer_count:
      raise ValueError(
        f"layer_types require {linear_layer_index} linear-attention cache layers, "
        f"but store only has {linear_cache_store.spec.layer_count}"
      )

  def __len__(self) -> int:
    return len(self.layers)

  def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    return self.layers[layer_idx].update_full_attention(key_states, value_states)

  def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    return self.layers[layer_idx].update_conv_state(conv_states)

  def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    return self.layers[layer_idx].update_recurrent_state(recurrent_states)

  def has_previous_state(self, layer_idx: int | None = None) -> bool:
    if layer_idx is None:
      return any(layer.has_previous_state for layer in self.layers if layer.layer_type == "linear_attention")
    return self.layers[layer_idx].has_previous_state

  def get_seq_length(self, layer_idx: int = 0) -> int:
    if self.layers[layer_idx].layer_type == "full_attention":
      return self.layers[layer_idx].get_seq_length()
    for layer in self.layers:
      if layer.layer_type == "full_attention":
        return layer.get_seq_length()
    return 0

  def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
    if self.layers[layer_idx].layer_type == "full_attention":
      return self.layers[layer_idx].get_mask_sizes(query_length)
    for layer in self.layers:
      if layer.layer_type == "full_attention":
        return layer.get_mask_sizes(query_length)
    raise ValueError("get_mask_sizes requires at least one full_attention layer")

  def snapshot_layers(self, layer_indices: Sequence[int]) -> tuple[QwenCacheLayerSnapshot, ...]:
    return tuple(self.layers[layer_index].snapshot() for layer_index in layer_indices)

  def restore_layers(self, snapshots: Sequence[QwenCacheLayerSnapshot]) -> None:
    for snapshot in snapshots:
      self.layers[snapshot.model_layer_index].restore(snapshot)


@dataclass(frozen=True, slots=True)
class QwenContinuousCacheAdapterBuildResult:
  adapter: QwenContinuousCacheAdapter
  full_kv_pool: FullAttentionKVBlockPool
  linear_cache_store: QwenLinearAttentionCacheStore
  base_full_kv_block_table: tuple[int, ...]
  full_kv_working_block_table: tuple[int, ...] | tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class QwenCommittedCacheState:
  state_id: str
  context_token_count: int
  full_kv_pool: FullAttentionKVBlockPool
  linear_cache_store: QwenLinearAttentionCacheStore
  full_kv_block_table: tuple[int, ...]

  def validate(self) -> None:
    if not self.state_id:
      raise ValueError("state_id cannot be empty")
    if self.context_token_count <= 0:
      raise ValueError("context_token_count must be positive")
    self.full_kv_pool.validate_block_table(self.full_kv_block_table)
    capacity = len(self.full_kv_block_table) * self.full_kv_pool.spec.block_size_tokens
    if self.context_token_count > capacity:
      raise ValueError(
        "committed context exceeds full KV block capacity: "
        f"context={self.context_token_count} capacity={capacity}"
      )


def build_qwen_continuous_cache_adapter(
  *,
  text_config: Any,
  suffix_token_count: int,
  kv_block_size_tokens: int,
  batch_size: int,
  device: torch.device | str,
  layer_types: Sequence[str] | None = None,
  base_full_kv_token_count: int = 0,
  full_kv_dtype: torch.dtype = torch.bfloat16,
  linear_conv_dtype: torch.dtype = torch.bfloat16,
  linear_recurrent_dtype: torch.dtype = torch.float32,
  additional_full_kv_blocks: int = 0,
) -> QwenContinuousCacheAdapterBuildResult:
  if suffix_token_count <= 0:
    raise ValueError("suffix_token_count must be positive")
  if kv_block_size_tokens <= 0:
    raise ValueError("kv_block_size_tokens must be positive")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  if base_full_kv_token_count < 0:
    raise ValueError("base_full_kv_token_count cannot be negative")
  if additional_full_kv_blocks < 0:
    raise ValueError("additional_full_kv_blocks cannot be negative")
  resolved_layer_types = tuple(layer_types if layer_types is not None else getattr(text_config, "layer_types"))
  if not resolved_layer_types:
    raise ValueError("Qwen layer_types cannot be empty")
  full_layer_count = sum(1 for layer_type in resolved_layer_types if layer_type == "full_attention")
  linear_layer_count = sum(1 for layer_type in resolved_layer_types if layer_type == "linear_attention")
  if full_layer_count <= 0:
    raise ValueError("Qwen continuous cache requires at least one full_attention layer")
  if linear_layer_count <= 0:
    raise ValueError("Qwen continuous cache requires at least one linear_attention layer")

  kv_heads = int(getattr(text_config, "num_key_value_heads"))
  head_dim = int(getattr(text_config, "head_dim"))
  linear_num_key_heads = int(getattr(text_config, "linear_num_key_heads", 16))
  linear_num_value_heads = int(getattr(text_config, "linear_num_value_heads", 32))
  linear_key_head_dim = int(getattr(text_config, "linear_key_head_dim", 128))
  linear_value_head_dim = int(getattr(text_config, "linear_value_head_dim", 128))
  linear_conv_kernel_dim = int(getattr(text_config, "linear_conv_kernel_dim", 4))
  conv_dim = 2 * (linear_num_key_heads * linear_key_head_dim) + (
    linear_num_value_heads * linear_value_head_dim
  )

  base_block_count = ceil(base_full_kv_token_count / kv_block_size_tokens) if base_full_kv_token_count > 0 else 0
  working_block_count = ceil(suffix_token_count / kv_block_size_tokens)
  full_kv_pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=full_layer_count,
      block_count=base_block_count + working_block_count * batch_size + additional_full_kv_blocks,
      block_size_tokens=kv_block_size_tokens,
      kv_heads=kv_heads,
      head_dim=head_dim,
      dtype=full_kv_dtype,
      device=device,
    )
  )
  base_blocks = full_kv_pool.allocate(base_block_count) if base_block_count > 0 else ()
  if batch_size == 1:
    working_blocks: tuple[int, ...] | tuple[tuple[int, ...], ...] = full_kv_pool.allocate(working_block_count)
  else:
    working_blocks = tuple(full_kv_pool.allocate(working_block_count) for _index in range(batch_size))
  linear_cache_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=linear_layer_count,
      batch_size=batch_size,
      conv_dim=conv_dim,
      conv_kernel_size=linear_conv_kernel_dim,
      num_value_heads=linear_num_value_heads,
      key_head_dim=linear_key_head_dim,
      value_head_dim=linear_value_head_dim,
      conv_dtype=linear_conv_dtype,
      recurrent_dtype=linear_recurrent_dtype,
      device=device,
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=resolved_layer_types,
    full_kv_pool=full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=working_blocks,
    base_full_kv_block_table=base_blocks,
    base_full_kv_token_count=base_full_kv_token_count,
  )
  return QwenContinuousCacheAdapterBuildResult(
    adapter=adapter,
    full_kv_pool=full_kv_pool,
    linear_cache_store=linear_cache_store,
    base_full_kv_block_table=base_blocks,
    full_kv_working_block_table=working_blocks,
  )


def commit_qwen_cache_adapter_working_state(
  *,
  build_result: QwenContinuousCacheAdapterBuildResult,
  state_id: str,
  context_token_count: int,
) -> QwenCommittedCacheState:
  if not state_id:
    raise ValueError("state_id cannot be empty")
  if context_token_count <= 0:
    raise ValueError("context_token_count must be positive")
  if build_result.full_kv_working_block_table and isinstance(build_result.full_kv_working_block_table[0], tuple):
    raise ValueError("committing a multi-sample working KV table is not allowed; use detached replay commit")
  capacity = len(build_result.full_kv_working_block_table) * build_result.full_kv_pool.spec.block_size_tokens
  if context_token_count > capacity:
    raise ValueError(
      "committed context exceeds working KV block capacity: "
      f"context={context_token_count} capacity={capacity}"
    )
  state = QwenCommittedCacheState(
    state_id=state_id,
    context_token_count=context_token_count,
    full_kv_pool=build_result.full_kv_pool,
    linear_cache_store=build_result.linear_cache_store,
    full_kv_block_table=build_result.full_kv_working_block_table,
  )
  state.validate()
  return state


def commit_qwen_cache_adapter_sample_working_state(
  *,
  build_result: QwenContinuousCacheAdapterBuildResult,
  state_id: str,
  sample_index: int,
  context_token_count: int,
  boundary_linear_cache_store: QwenLinearAttentionCacheStore | None = None,
  committed_working_block_count: int | None = None,
) -> QwenCommittedCacheState:
  if not state_id:
    raise ValueError("state_id cannot be empty")
  if sample_index < 0:
    raise ValueError("sample_index cannot be negative")
  if context_token_count <= 0:
    raise ValueError("context_token_count must be positive")
  adapter = build_result.adapter
  base_token_count = int(adapter.base_full_kv_token_count)
  if context_token_count < base_token_count:
    raise ValueError("context_token_count cannot be smaller than base context")
  working_tables = _normalize_full_kv_working_tables(build_result.full_kv_working_block_table)
  if sample_index >= len(working_tables):
    raise ValueError(f"sample_index must be in [0, {len(working_tables) - 1}]")
  selected_working_table = tuple(working_tables[sample_index])
  if committed_working_block_count is not None:
    if committed_working_block_count < 0:
      raise ValueError("committed_working_block_count cannot be negative")
    if committed_working_block_count > len(selected_working_table):
      raise ValueError(
        "committed_working_block_count exceeds selected working KV table: "
        f"requested={committed_working_block_count} available={len(selected_working_table)}"
      )
    selected_working_table = selected_working_table[:committed_working_block_count]
  committed_table = tuple(build_result.base_full_kv_block_table) + selected_working_table
  capacity = len(committed_table) * build_result.full_kv_pool.spec.block_size_tokens
  if context_token_count > capacity:
    raise ValueError(
      "committed context exceeds selected working KV block capacity: "
      f"context={context_token_count} capacity={capacity}"
    )

  committed_suffix_tokens = context_token_count - base_token_count
  final_suffix_tokens = _adapter_full_attention_suffix_token_count(adapter)
  if boundary_linear_cache_store is None:
    if committed_suffix_tokens != final_suffix_tokens:
      raise ValueError("partial sample commit requires boundary_linear_cache_store")
    linear_cache_store = _single_sample_linear_cache_store(build_result.linear_cache_store, sample_index)
  else:
    _validate_boundary_linear_cache_store(
      build_result.linear_cache_store,
      boundary_linear_cache_store,
    )
    linear_cache_store = boundary_linear_cache_store

  state = QwenCommittedCacheState(
    state_id=state_id,
    context_token_count=context_token_count,
    full_kv_pool=build_result.full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=committed_table,
  )
  state.validate()
  return state


def build_qwen_continuous_cache_adapter_from_committed_state(
  *,
  committed_state: QwenCommittedCacheState,
  layer_types: Sequence[str],
  suffix_token_count: int,
  batch_size: int = 1,
) -> QwenContinuousCacheAdapterBuildResult:
  committed_state.validate()
  if suffix_token_count <= 0:
    raise ValueError("suffix_token_count must be positive")
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  working_block_count = ceil(suffix_token_count / committed_state.full_kv_pool.spec.block_size_tokens)
  if batch_size == 1:
    working_blocks: tuple[int, ...] | tuple[tuple[int, ...], ...] = committed_state.full_kv_pool.allocate(working_block_count)
  else:
    working_blocks = tuple(committed_state.full_kv_pool.allocate(working_block_count) for _index in range(batch_size))
  linear_cache_store = _linear_cache_store_for_batch(committed_state.linear_cache_store, batch_size=batch_size)
  adapter = QwenContinuousCacheAdapter(
    layer_types=tuple(layer_types),
    full_kv_pool=committed_state.full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=working_blocks,
    base_full_kv_block_table=committed_state.full_kv_block_table,
    base_full_kv_token_count=committed_state.context_token_count,
  )
  return QwenContinuousCacheAdapterBuildResult(
    adapter=adapter,
    full_kv_pool=committed_state.full_kv_pool,
    linear_cache_store=linear_cache_store,
    base_full_kv_block_table=committed_state.full_kv_block_table,
    full_kv_working_block_table=working_blocks,
  )


def _linear_cache_store_for_batch(
  store: QwenLinearAttentionCacheStore,
  *,
  batch_size: int,
) -> QwenLinearAttentionCacheStore:
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  if store.spec.batch_size == batch_size:
    return store
  if store.spec.batch_size != 1:
    raise ValueError(
      "linear cache base state can only be expanded from batch size 1: "
      f"source_batch={store.spec.batch_size} target_batch={batch_size}"
    )
  expanded = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=store.spec.layer_count,
      batch_size=batch_size,
      conv_dim=store.spec.conv_dim,
      conv_kernel_size=store.spec.conv_kernel_size,
      num_value_heads=store.spec.num_value_heads,
      key_head_dim=store.spec.key_head_dim,
      value_head_dim=store.spec.value_head_dim,
      conv_dtype=store.spec.conv_dtype,
      recurrent_dtype=store.spec.recurrent_dtype,
      device=store.device,
    )
  )
  expanded.conv_states.copy_(store.conv_states[:, :1].expand(-1, batch_size, -1, -1).contiguous())
  expanded.recurrent_states.copy_(
    store.recurrent_states[:, :1].expand(-1, batch_size, -1, -1, -1).contiguous()
  )
  return expanded


def _adapter_full_attention_suffix_token_count(adapter: QwenContinuousCacheAdapter) -> int:
  counts = tuple(layer.full_kv_token_count for layer in adapter.layers if layer.layer_type == "full_attention")
  return max(counts, default=0)


def _single_sample_linear_cache_store(
  store: QwenLinearAttentionCacheStore,
  sample_index: int,
) -> QwenLinearAttentionCacheStore:
  if sample_index < 0 or sample_index >= store.spec.batch_size:
    raise ValueError(f"sample_index must be in [0, {store.spec.batch_size - 1}]")
  selected = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=store.spec.layer_count,
      batch_size=1,
      conv_dim=store.spec.conv_dim,
      conv_kernel_size=store.spec.conv_kernel_size,
      num_value_heads=store.spec.num_value_heads,
      key_head_dim=store.spec.key_head_dim,
      value_head_dim=store.spec.value_head_dim,
      conv_dtype=store.spec.conv_dtype,
      recurrent_dtype=store.spec.recurrent_dtype,
      device=store.device,
    )
  )
  selected.conv_states.copy_(store.conv_states[:, sample_index : sample_index + 1].contiguous())
  selected.recurrent_states.copy_(store.recurrent_states[:, sample_index : sample_index + 1].contiguous())
  return selected


def _validate_boundary_linear_cache_store(
  reference: QwenLinearAttentionCacheStore,
  boundary: QwenLinearAttentionCacheStore,
) -> None:
  if boundary.spec.batch_size != 1:
    raise ValueError("boundary_linear_cache_store must have batch_size=1")
  for attr in (
    "layer_count",
    "conv_dim",
    "conv_kernel_size",
    "num_value_heads",
    "key_head_dim",
    "value_head_dim",
    "conv_dtype",
    "recurrent_dtype",
  ):
    if getattr(boundary.spec, attr) != getattr(reference.spec, attr):
      raise ValueError(f"boundary_linear_cache_store {attr} does not match reference")


def apply_detached_replay_commit_to_base_state(
  *,
  base_state: BaseKVState,
  update: CommitStateUpdate,
  state_id: str,
  full_kv_block_table: tuple[int, ...],
  linear_state_ref: str | None,
) -> BaseKVState:
  base_state.validate()
  update.validate()
  if update.base_state_id != base_state.state_id:
    raise ValueError("commit update base_state_id does not match base_state")
  if not state_id:
    raise ValueError("state_id cannot be empty")
  return BaseKVState(
    state_id=state_id,
    context_token_count=update.context_token_count_after_commit,
    full_kv_block_table=full_kv_block_table,
    linear_state_ref=linear_state_ref,
  )


def build_continuous_batch_plan(
  *,
  base_state: BaseKVState,
  suffix_token_counts: tuple[int, ...],
  max_context_tokens: int,
  kv_block_size_tokens: int,
  first_working_block_id: int = 0,
  sample_id_prefix: str = "sample",
  supervise_all_suffix_tokens: bool = True,
) -> ContinuousBatchPlan:
  base_state.validate()
  if not suffix_token_counts:
    raise ValueError("suffix_token_counts cannot be empty")
  if max_context_tokens <= 0:
    raise ValueError("max_context_tokens must be positive")
  if kv_block_size_tokens <= 0:
    raise ValueError("kv_block_size_tokens must be positive")
  if first_working_block_id < 0:
    raise ValueError("first_working_block_id cannot be negative")
  samples: list[ContinuousBatchSamplePlan] = []
  next_block_id = first_working_block_id
  for index, suffix_len in enumerate(suffix_token_counts):
    if suffix_len <= 0:
      raise ValueError("suffix_token_counts must be positive")
    if base_state.context_token_count + suffix_len > max_context_tokens:
      raise ValueError(
        "sample exceeds max_context_tokens: "
        f"prefix={base_state.context_token_count} suffix={suffix_len} max={max_context_tokens}"
      )
    block_count = ceil(suffix_len / kv_block_size_tokens)
    blocks = tuple(range(next_block_id, next_block_id + block_count))
    next_block_id += block_count
    loss_indices = tuple(range(suffix_len)) if supervise_all_suffix_tokens else ()
    samples.append(
      ContinuousBatchSamplePlan(
        sample_id=f"{sample_id_prefix}_{index}",
        base_state_id=base_state.state_id,
        sample_prefix_len=base_state.context_token_count,
        sample_suffix_len=suffix_len,
        sample_positions=tuple(range(base_state.context_token_count, base_state.context_token_count + suffix_len)),
        full_kv_working_block_table=blocks,
        loss_token_indices=loss_indices,
      )
    )
  plan = ContinuousBatchPlan(
    base_state=base_state,
    samples=tuple(samples),
    max_context_tokens=max_context_tokens,
    kv_block_size_tokens=kv_block_size_tokens,
  )
  plan.validate()
  return plan


def build_commit_state_update(
  *,
  base_state: BaseKVState,
  committed_token_count: int,
  source: CommitStateSource,
  max_context_tokens: int,
) -> CommitStateUpdate:
  base_state.validate()
  if max_context_tokens <= 0:
    raise ValueError("max_context_tokens must be positive")
  next_context_count = min(max_context_tokens, base_state.context_token_count + committed_token_count)
  update = CommitStateUpdate(
    base_state_id=base_state.state_id,
    source=source,
    committed_token_count=committed_token_count,
    context_token_count_after_commit=next_context_count,
    position_base=next_context_count,
  )
  update.validate()
  return update


def _shape_numel(shape: tuple[int, ...]) -> int:
  numel = 1
  for dim in shape:
    numel *= dim
  return numel
