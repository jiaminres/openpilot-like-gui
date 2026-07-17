from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import ceil
from typing import Any, Sequence

import torch


class CommitStateSource(str, Enum):
  # DETACHED_REPLAY 表示通过无梯度 replay 得到可提交 base_state。
  DETACHED_REPLAY = "detached_replay"
  # WORKING_BATCH 是训练 batch 内临时工作状态，按规范不能直接提交。
  WORKING_BATCH = "working_batch"
  # QWEN_NATIVE_FRAME 表示状态包含 Qwen 原生当前帧，也不能直接提交为历史 base。
  QWEN_NATIVE_FRAME = "qwen_native_frame"


@dataclass(frozen=True, slots=True)
class BaseKVState:
  # state_id 标识当前已提交历史 KV/linear state 的逻辑版本。
  state_id: str
  # context_token_count 是已提交历史上下文 token 数，也就是下一个 suffix 的位置起点。
  context_token_count: int
  # full_kv_block_table 是 full attention 层已提交 prefix 所占 KV block。
  full_kv_block_table: tuple[int, ...] = ()
  # linear_state_ref 是 linear attention 状态外部引用，当前主要给 checkpoint/日志定位。
  linear_state_ref: str | None = None

  def validate(self) -> None:
    # state_id 不能为空，否则无法把 batch plan 和 base_state 对齐。
    if not self.state_id:
      # 直接报错，避免训练过程引用匿名状态。
      raise ValueError("state_id cannot be empty")
    # context_token_count 不能为负。
    if self.context_token_count < 0:
      # 负上下文长度会破坏位置编码和截断判断。
      raise ValueError("context_token_count cannot be negative")
    # block id 必须为非负整数。
    if any(block < 0 for block in self.full_kv_block_table):
      # 负 block id 不能索引 KV pool。
      raise ValueError("full_kv_block_table cannot contain negative block ids")


@dataclass(frozen=True, slots=True)
class ContinuousBatchSamplePlan:
  # sample_id 标识 continuous batch 内的单个样本。
  sample_id: str
  # base_state_id 指向共享的 BaseKVState。
  base_state_id: str
  # sample_prefix_len 是共享历史 prefix token 数，等于 base_state.context_token_count。
  sample_prefix_len: int
  # sample_suffix_len 是该样本私有 suffix token 数，形状语义为 [T_suffix]。
  sample_suffix_len: int
  # sample_positions 是 suffix 每个 token 的逻辑位置，长度为 sample_suffix_len。
  sample_positions: tuple[int, ...]
  # full_kv_working_block_table 是该样本私有 suffix 写入的临时 full KV block。
  full_kv_working_block_table: tuple[int, ...]
  # loss_token_indices 是 suffix 内参与监督的 token 下标，范围 [0, sample_suffix_len)。
  loss_token_indices: tuple[int, ...]

  def validate(self) -> None:
    # sample_id 不能为空。
    if not self.sample_id:
      # 空 id 会让错误定位和 batch trace 失效。
      raise ValueError("sample_id cannot be empty")
    # base_state_id 不能为空。
    if not self.base_state_id:
      # continuous batch 必须能明确引用共享 base_state。
      raise ValueError("base_state_id cannot be empty")
    # prefix 长度允许为 0，但不能为负。
    if self.sample_prefix_len < 0:
      # 负 prefix 会让 sample_positions 起点无意义。
      raise ValueError("sample_prefix_len cannot be negative")
    # suffix 至少包含 1 个 token。
    if self.sample_suffix_len <= 0:
      # 空 suffix 无法形成一次训练前向。
      raise ValueError("sample_suffix_len must be positive")
    # expected_positions 是从 prefix 后紧接开始的连续位置序列，形状 [T_suffix]。
    expected_positions = tuple(range(self.sample_prefix_len, self.sample_prefix_len + self.sample_suffix_len))
    # suffix positions 必须连续，保证 Qwen position/mrope 语义正确。
    if self.sample_positions != expected_positions:
      # 不连续说明调用方错误构造了位置元数据。
      raise ValueError("sample_positions must be contiguous logical suffix positions")
    # invalid_loss_indices 收集越界的 loss 下标。
    invalid_loss_indices = [index for index in self.loss_token_indices if index < 0 or index >= self.sample_suffix_len]
    # loss 下标只能落在当前样本私有 suffix 内。
    if invalid_loss_indices:
      # 报出全部坏下标，便于检查 labels 切片。
      raise ValueError(f"loss_token_indices outside suffix: {invalid_loss_indices}")


@dataclass(frozen=True, slots=True)
class ContinuousBatchPlan:
  # base_state 是本 batch 所有样本共享的历史 prefix。
  base_state: BaseKVState
  # samples 是不同进度样本的私有 suffix 计划。
  samples: tuple[ContinuousBatchSamplePlan, ...]
  # max_context_tokens 是训练配置允许的最长上下文 token 数。
  max_context_tokens: int
  # kv_block_size_tokens 是 full KV cache 的 block 粒度。
  kv_block_size_tokens: int

  @property
  def sample_prefix_lens(self) -> tuple[int, ...]:
    # 返回每个样本共享 prefix 长度，形状语义为 [B]。
    return tuple(sample.sample_prefix_len for sample in self.samples)

  @property
  def sample_suffix_lens(self) -> tuple[int, ...]:
    # 返回每个样本私有 suffix 长度，形状语义为 [B]。
    return tuple(sample.sample_suffix_len for sample in self.samples)

  @property
  def sample_positions(self) -> tuple[tuple[int, ...], ...]:
    # 返回每个样本 suffix 的逻辑位置序列，形状语义为 ragged [B, T_suffix_i]。
    return tuple(sample.sample_positions for sample in self.samples)

  @property
  def full_kv_working_block_table(self) -> tuple[tuple[int, ...], ...]:
    # 返回每个样本私有 working KV block table，形状语义为 ragged [B, blocks_i]。
    return tuple(sample.full_kv_working_block_table for sample in self.samples)

  def validate(self) -> None:
    # 先验证共享 base_state。
    self.base_state.validate()
    # 最大上下文必须为正。
    if self.max_context_tokens <= 0:
      # 非正上下文无法容纳任何训练样本。
      raise ValueError("max_context_tokens must be positive")
    # KV block 粒度必须为正。
    if self.kv_block_size_tokens <= 0:
      # 非正 block size 无法计算 block 数。
      raise ValueError("kv_block_size_tokens must be positive")
    # continuous batch 至少需要一个样本。
    if not self.samples:
      # 空 batch 没有训练意义。
      raise ValueError("continuous batch must contain at least one sample")
    # seen_sample_ids 用于检测 batch 内重复样本 id。
    seen_sample_ids: set[str] = set()
    # seen_working_blocks 用于检测不同样本私有 KV block 是否重叠。
    seen_working_blocks: set[int] = set()
    # 逐个样本检查共享 prefix 和私有 suffix 约束。
    for sample in self.samples:
      # 样本自身字段先做局部验证。
      sample.validate()
      # sample_id 必须唯一。
      if sample.sample_id in seen_sample_ids:
        # 重复 id 会导致日志和状态追踪歧义。
        raise ValueError(f"duplicate sample_id: {sample.sample_id}")
      # 记录已见 sample_id。
      seen_sample_ids.add(sample.sample_id)
      # 所有样本必须指向同一个 base_state。
      if sample.base_state_id != self.base_state.state_id:
        # 不同 base_state 不能放进同一个 continuous batch。
        raise ValueError("all samples in a continuous batch must share the same base_state")
      # sample_prefix_len 必须与 base_state.context_token_count 完全一致。
      if sample.sample_prefix_len != self.base_state.context_token_count:
        # 否则 position 和 KV prefix 长度会错位。
        raise ValueError("sample_prefix_len must match base_state.context_token_count")
      # prefix + suffix 不能超过配置最长上下文。
      if sample.sample_prefix_len + sample.sample_suffix_len > self.max_context_tokens:
        # 超长样本会在注意力或 KV cache 写入时越界。
        raise ValueError(
          "sample exceeds max_context_tokens: "
          f"prefix={sample.sample_prefix_len} suffix={sample.sample_suffix_len} max={self.max_context_tokens}"
        )
      # overlap 是当前样本 working block 与此前样本 working block 的交集。
      overlap = seen_working_blocks.intersection(sample.full_kv_working_block_table)
      # 私有 suffix block 不能跨样本复用。
      if overlap:
        # 共享 working block 会导致不同样本 KV 相互覆盖。
        raise ValueError(f"samples must not share private working KV blocks: {sorted(overlap)}")
      # 记录当前样本占用的 working block。
      seen_working_blocks.update(sample.full_kv_working_block_table)


@dataclass(frozen=True, slots=True)
class CommitStateUpdate:
  # base_state_id 是被更新的旧 base_state。
  base_state_id: str
  # source 表示新状态来自哪里，当前只允许 detached replay。
  source: CommitStateSource
  # committed_token_count 是本次提交新增 token 数。
  committed_token_count: int
  # context_token_count_after_commit 是提交后的总上下文长度。
  context_token_count_after_commit: int
  # position_base 是下一轮 suffix 的位置起点，必须等于提交后上下文长度。
  position_base: int

  def validate(self) -> None:
    # 只有 detached replay 得到的状态允许提交。
    if self.source != CommitStateSource.DETACHED_REPLAY:
      # working batch 或 Qwen native 当前帧状态不能污染历史 base。
      raise RuntimeError(f"Commit state requires detached replay source, got {self.source.value}")
    # 本次提交 token 数必须为正。
    if self.committed_token_count <= 0:
      # 零长度提交不改变状态，通常表示调用方逻辑错误。
      raise ValueError("committed_token_count must be positive")
    # 提交后上下文至少要覆盖本次新增 token。
    if self.context_token_count_after_commit < self.committed_token_count:
      # 该错误通常来自截断/commit 长度计算不一致。
      raise ValueError("context_token_count_after_commit is smaller than committed_token_count")
    # position_base 必须与新上下文长度一致。
    if self.position_base != self.context_token_count_after_commit:
      # 否则下一轮位置编码会从错误位置开始。
      raise ValueError("position_base must match context_token_count_after_commit")


@dataclass(frozen=True, slots=True)
class FullAttentionKVCacheSpec:
  # layer_count 是 full attention 层数量。
  layer_count: int
  # block_count 是预分配 KV block 总数。
  block_count: int
  # block_size_tokens 是每个 block 可容纳 token 数。
  block_size_tokens: int
  # kv_heads 是 Qwen full attention 的 key/value head 数。
  kv_heads: int
  # head_dim 是每个 KV head 的维度。
  head_dim: int
  # dtype 是 KV cache dtype，生产默认 bf16。
  dtype: torch.dtype = torch.bfloat16
  # device 是 KV cache 分配设备。
  device: torch.device | str = "cuda"

  @property
  def bytes_per_block_per_layer(self) -> int:
    # 单层单 block 同时保存 K 和 V，形状为 2 * [block_size, kv_heads, head_dim]。
    return 2 * self.block_size_tokens * self.kv_heads * self.head_dim * torch.empty((), dtype=self.dtype).element_size()

  @property
  def total_bytes(self) -> int:
    # 总显存 = 层数 * block 数 * 单层单 block 字节数。
    return self.layer_count * self.block_count * self.bytes_per_block_per_layer

  def validate(self) -> None:
    # 所有尺寸参数都必须为正。
    for name, value in (
      ("layer_count", self.layer_count),
      ("block_count", self.block_count),
      ("block_size_tokens", self.block_size_tokens),
      ("kv_heads", self.kv_heads),
      ("head_dim", self.head_dim),
    ):
      # 任一尺寸非正都会导致空张量或错误索引。
      if value <= 0:
        # 指明具体坏字段。
        raise ValueError(f"{name} must be positive")
    # resolved 是标准化后的 torch.device。
    resolved = torch.device(self.device)
    # CUDA 设备要求当前 torch 支持 CUDA。
    if resolved.type == "cuda" and not torch.cuda.is_available():
      # 生产训练不 fallback 到 CPU KV cache。
      raise RuntimeError("CUDA KV cache requires CUDA-enabled torch")


class FullAttentionKVBlockPool:
  def __init__(self, spec: FullAttentionKVCacheSpec) -> None:
    # 校验 KV cache 尺寸和设备配置。
    spec.validate()
    # 保存规格，后续索引和字节估算都依赖它。
    self.spec = spec
    # requested_device 是实际分配 KV 张量的设备。
    requested_device = torch.device(spec.device)
    # shape 是 K/V pool 形状 [L_full, block_count, block_size, kv_heads, head_dim]。
    shape = (spec.layer_count, spec.block_count, spec.block_size_tokens, spec.kv_heads, spec.head_dim)
    # keys 是 full attention 的 K cache，形状 [L_full, Bk, T_block, H_kv, D_head]。
    self.keys = torch.empty(shape, dtype=spec.dtype, device=requested_device)
    # values 是 full attention 的 V cache，形状与 keys 相同。
    self.values = torch.empty(shape, dtype=spec.dtype, device=requested_device)
    # device 记录实际张量设备，可能由 torch 解析为 cuda:0。
    self.device = self.keys.device
    # _free_blocks 保存可分配 block id。
    self._free_blocks = list(range(spec.block_count))
    # _allocated_blocks 保存已分配 block id，用于防止非法读写。
    self._allocated_blocks: set[int] = set()

  @property
  def free_block_count(self) -> int:
    # 返回当前可分配 block 数。
    return len(self._free_blocks)

  @property
  def allocated_block_count(self) -> int:
    # 返回当前已分配 block 数。
    return len(self._allocated_blocks)

  def allocate(self, block_count: int, *, zero_initialize: bool = True) -> tuple[int, ...]:
    # block_count 必须为正。
    if block_count <= 0:
      # 分配 0 个 block 通常表示调用方应直接使用空表。
      raise ValueError("block_count must be positive")
    # 空闲 block 必须足够。
    if block_count > len(self._free_blocks):
      # KV pool 耗尽说明 batch/context 配置超过预分配容量。
      raise RuntimeError(
        "KV block pool exhausted: "
        f"requested={block_count} free={len(self._free_blocks)}"
      )
    # blocks 取空闲队列头部，保证分配稳定可复现。
    blocks = tuple(self._free_blocks[:block_count])
    # 从空闲列表删除已分配 block。
    del self._free_blocks[:block_count]
    # 记录为已分配。
    self._allocated_blocks.update(blocks)
    if zero_initialize:
      try:
        # 公共分配默认返回零块；生产 working table 会在每层 forward 中完整写入并显式跳过该重复清零。
        block_indices = torch.tensor(blocks, dtype=torch.long, device=self.device)
        self.keys.index_fill_(1, block_indices, 0)
        self.values.index_fill_(1, block_indices, 0)
      except BaseException:
        # 清零或索引张量分配失败时恢复 allocator 元数据，不能永久吞掉 KV block。
        self._allocated_blocks.difference_update(blocks)
        self._free_blocks.extend(blocks)
        self._free_blocks.sort()
        raise
    # 返回分配到的 block id tuple。
    return blocks

  def release(self, blocks: tuple[int, ...]) -> None:
    # release 必须明确释放至少一个 block。
    if not blocks:
      # 空释放可能掩盖上层 block 生命周期错误。
      raise ValueError("blocks cannot be empty")
    # 同一个 block 不能在一次调用中重复释放，否则会在中途修改 allocator 状态后失败。
    if len(set(blocks)) != len(blocks):
      raise ValueError("blocks cannot contain duplicate KV block ids")
    # 先检查全部 block 已分配，避免半释放。
    for block in blocks:
      # 未分配 block 不能释放。
      if block not in self._allocated_blocks:
        # 抛错保持 pool 状态不变。
        raise RuntimeError(f"KV block {block} is not allocated")
    # 检查通过后逐个归还。
    for block in blocks:
      # 从已分配集合移除。
      self._allocated_blocks.remove(block)
      # 放回空闲列表。
      self._free_blocks.append(block)
    # 排序让后续分配顺序稳定。
    self._free_blocks.sort()

  def layer_block_view(self, *, layer_index: int, block_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    # 校验层号和 block id 都可访问。
    self._validate_layer_and_block(layer_index=layer_index, block_id=block_id)
    # 返回单层单 block 的 K/V view，形状均为 [T_block, H_kv, D_head]。
    return self.keys[layer_index, block_id], self.values[layer_index, block_id]

  def write_sequence(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    key_states: torch.Tensor,
    value_states: torch.Tensor,
  ) -> None:
    # key/value 必须是 [tokens, kv_heads, head_dim] 且 dtype/device 匹配。
    self._validate_sequence_tensors(key_states=key_states, value_states=value_states)
    # block_table 必须引用已分配 block。
    self.validate_block_table(block_table)
    # 从 token_offset=0 开始写入完整序列。
    self.write_sequence_at(
      layer_index=layer_index,
      block_table=block_table,
      token_offset=0,
      key_states=key_states,
      value_states=value_states,
    )
    # valid_token_count 之后的容量不会参与本次 attention，但仍清零，保持 block 尾部无陈旧数据的原有语义。
    valid_token_count = int(key_states.shape[0])
    capacity = len(block_table) * self.spec.block_size_tokens
    trailing_token_count = capacity - valid_token_count
    if trailing_token_count > 0:
      # working table 通常只多出最后一个 block 的尾部；通用路径也支持调用方传入额外空 block。
      trailing_cursor = valid_token_count
      while trailing_cursor < capacity:
        block_table_index = trailing_cursor // self.spec.block_size_tokens
        block_offset = trailing_cursor % self.spec.block_size_tokens
        trailing_block_id = block_table[block_table_index]
        key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=trailing_block_id)
        key_block[block_offset:].zero_()
        value_block[block_offset:].zero_()
        trailing_cursor += self.spec.block_size_tokens - block_offset

  def write_sequence_at(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    token_offset: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
  ) -> None:
    # 校验 K/V 张量形状 [tokens, kv_heads, head_dim]。
    self._validate_sequence_tensors(key_states=key_states, value_states=value_states)
    # 校验写入范围不超过 block_table 容量。
    self._validate_sequence_range(
      block_table=block_table,
      token_offset=token_offset,
      token_count=int(key_states.shape[0]),
      operation="write",
    )
    # cursor 是 key_states/value_states 内当前已写 token 数。
    cursor = 0
    # token_count 是本次写入 token 数。
    token_count = int(key_states.shape[0])
    # 循环把连续 token 切分写入一个或多个 KV block。
    while cursor < token_count:
      # absolute_token 是相对 block_table 开头的目标 token 位置。
      absolute_token = token_offset + cursor
      # block_table_index 定位 absolute_token 所在 block_table 槽位。
      block_table_index = absolute_token // self.spec.block_size_tokens
      # block_offset 是该 token 在 block 内的偏移。
      block_offset = absolute_token % self.spec.block_size_tokens
      # block_id 是实际 KV pool block id。
      block_id = block_table[block_table_index]
      # take 是本次能连续写入当前 block 的 token 数。
      take = min(self.spec.block_size_tokens - block_offset, token_count - cursor)
      # 获取目标 block 的 K/V view，形状 [T_block, H_kv, D_head]。
      key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=block_id)
      # 将 key_states 的 [take, H_kv, D_head] 切片写入 block。
      key_block[block_offset : block_offset + take].copy_(key_states[cursor : cursor + take])
      # 将 value_states 的 [take, H_kv, D_head] 切片写入 block。
      value_block[block_offset : block_offset + take].copy_(value_states[cursor : cursor + take])
      # 前进 cursor。
      cursor += take

  def read_sequence(
    self,
    *,
    layer_index: int,
    block_table: tuple[int, ...],
    token_count: int,
    token_offset: int = 0,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    # 校验读取范围不超过 block_table 容量。
    self._validate_sequence_range(
      block_table=block_table,
      token_offset=token_offset,
      token_count=token_count,
      operation="read",
    )
    # 计算本次读取实际覆盖的 block_table 半开区间。
    first_table_index = token_offset // self.spec.block_size_tokens
    end_token_offset = token_offset + token_count
    end_table_index = ceil(end_token_offset / self.spec.block_size_tokens)
    selected_blocks = block_table[first_table_index:end_table_index]

    # allocator 的正常生产分配是连续 block；该路径直接返回 pool view，避免每层每步复制整段 committed prefix。
    if all(block_id == selected_blocks[0] + offset for offset, block_id in enumerate(selected_blocks)):
      first_block_id = selected_blocks[0]
      self._validate_layer_and_block(layer_index=layer_index, block_id=first_block_id)
      block_count = len(selected_blocks)
      local_token_offset = token_offset % self.spec.block_size_tokens
      flat_keys = self.keys[
        layer_index,
        first_block_id:first_block_id + block_count,
      ].reshape(-1, self.spec.kv_heads, self.spec.head_dim)
      flat_values = self.values[
        layer_index,
        first_block_id:first_block_id + block_count,
      ].reshape(-1, self.spec.kv_heads, self.spec.head_dim)
      return (
        flat_keys[local_token_offset:local_token_offset + token_count],
        flat_values[local_token_offset:local_token_offset + token_count],
      )

    # key_chunks 收集跨 block 读取到的 K 切片，每项形状 [take, H_kv, D_head]。
    key_chunks: list[torch.Tensor] = []
    # value_chunks 收集跨 block 读取到的 V 切片，每项形状 [take, H_kv, D_head]。
    value_chunks: list[torch.Tensor] = []
    # cursor 是已经读取的 token 数。
    cursor = 0
    # 循环把 block_table 中的离散 block 拼回连续序列。
    while cursor < token_count:
      # absolute_token 是相对 block_table 开头的读取位置。
      absolute_token = token_offset + cursor
      # block_table_index 定位当前 token 所在 block_table 槽位。
      block_table_index = absolute_token // self.spec.block_size_tokens
      # block_offset 是当前 token 在 block 内的偏移。
      block_offset = absolute_token % self.spec.block_size_tokens
      # block_id 是实际 KV pool block id。
      block_id = block_table[block_table_index]
      # take 是本次能从当前 block 连续读取的 token 数。
      take = min(self.spec.block_size_tokens - block_offset, token_count - cursor)
      # 获取当前 block 的 K/V view。
      key_block, value_block = self.layer_block_view(layer_index=layer_index, block_id=block_id)
      # 追加 K 切片，形状 [take, H_kv, D_head]。
      key_chunks.append(key_block[block_offset : block_offset + take])
      # 追加 V 切片，形状 [take, H_kv, D_head]。
      value_chunks.append(value_block[block_offset : block_offset + take])
      # 前进 cursor。
      cursor += take
    # 拼回连续 K/V，形状均为 [token_count, H_kv, D_head]。
    return torch.cat(key_chunks, dim=0), torch.cat(value_chunks, dim=0)

  def validate_block_table(self, block_table: tuple[int, ...]) -> None:
    # block_table 不能为空。
    if not block_table:
      # 空表无法承载任何 sequence read/write。
      raise ValueError("block_table cannot be empty")
    # 重复 block 会让不同 token 区间覆盖同一段 K/V storage，必须在读写前拒绝。
    if len(set(block_table)) != len(block_table):
      raise ValueError("block_table cannot contain duplicate KV block ids")
    # invalid 收集未分配的 block id。
    invalid = [block for block in block_table if block not in self._allocated_blocks]
    # 所有 block 必须已分配。
    if invalid:
      # 未分配 block 读写说明 cache 生命周期错误。
      raise RuntimeError(f"block_table references unallocated KV blocks: {invalid}")

  def _validate_layer_and_block(self, *, layer_index: int, block_id: int) -> None:
    # layer_index 必须落入 full attention 层范围。
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      # 指出合法闭区间。
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")
    # block_id 必须落入 pool 的 block 范围。
    if block_id < 0 or block_id >= self.spec.block_count:
      # 指出合法闭区间。
      raise ValueError(f"block_id must be in [0, {self.spec.block_count - 1}]")
    # block 必须已分配才能访问。
    if block_id not in self._allocated_blocks:
      # 防止读写已释放或从未分配的 cache。
      raise RuntimeError(f"KV block {block_id} is not allocated")

  def _validate_sequence_tensors(self, *, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
    # expected_tail 是 K/V 单 token 尾部形状 [kv_heads, head_dim]。
    expected_tail = (self.spec.kv_heads, self.spec.head_dim)
    # key_states 必须是 [tokens, kv_heads, head_dim]。
    if tuple(key_states.shape[1:]) != expected_tail:
      # 尾部形状不匹配会导致写入 block 时维度错误。
      raise ValueError(f"key_states must have shape [tokens, {self.spec.kv_heads}, {self.spec.head_dim}]")
    # value_states 必须是 [tokens, kv_heads, head_dim]。
    if tuple(value_states.shape[1:]) != expected_tail:
      # 尾部形状不匹配会导致写入 block 时维度错误。
      raise ValueError(f"value_states must have shape [tokens, {self.spec.kv_heads}, {self.spec.head_dim}]")
    # K/V 完整形状必须一致。
    if key_states.shape != value_states.shape:
      # token 数不同会破坏注意力 cache 对齐。
      raise ValueError("key_states and value_states must have identical shape")
    # K/V dtype 必须匹配 cache dtype。
    if key_states.dtype != self.spec.dtype or value_states.dtype != self.spec.dtype:
      # 不隐式 cast，避免生产训练走隐藏慢路径。
      raise ValueError("key_states and value_states dtype must match KV cache dtype")
    # K/V device 必须匹配 cache device。
    if key_states.device != self.device or value_states.device != self.device:
      # 跨设备 copy 应由调用方显式完成。
      raise ValueError("key_states and value_states device must match KV cache device")

  def _validate_sequence_range(
    self,
    *,
    block_table: tuple[int, ...],
    token_offset: int,
    token_count: int,
    operation: str,
  ) -> None:
    # token_offset 不能为负。
    if token_offset < 0:
      # 负偏移无法映射到 block_table。
      raise ValueError("token_offset cannot be negative")
    # token_count 必须为正。
    if token_count <= 0:
      # 空读写由调用方跳过。
      raise ValueError("token_count must be positive")
    # block_table 必须引用已分配 block。
    self.validate_block_table(block_table)
    # capacity 是 block_table 总 token 容量。
    capacity = len(block_table) * self.spec.block_size_tokens
    # offset + count 不能超过容量。
    if token_offset + token_count > capacity:
      # 越界说明 block_count 估算不足或上下文长度错误。
      raise RuntimeError(
        f"KV sequence {operation} exceeds block table capacity: "
        f"offset={token_offset} tokens={token_count} capacity={capacity}"
      )


@dataclass(frozen=True, slots=True)
class LinearAttentionStateSpec:
  # layer_count 是线性注意力层数量。
  layer_count: int
  # state_shape 是单层线性注意力状态形状，不包含 layer 维。
  state_shape: tuple[int, ...]
  # dtype 是状态张量 dtype。
  dtype: torch.dtype = torch.float32
  # device 是状态张量所在设备。
  device: torch.device | str = "cuda"

  @property
  def total_bytes(self) -> int:
    # element_count 从 layer 维开始累计。
    element_count = self.layer_count
    # state_shape 的每个维度都会复制到每一层。
    for dim in self.state_shape:
      # 累乘得到 [L, *state_shape] 的总元素数。
      element_count *= dim
    # 总字节数 = 元素数 * dtype element_size。
    return element_count * torch.empty((), dtype=self.dtype).element_size()

  def validate(self) -> None:
    # layer_count 必须为正。
    if self.layer_count <= 0:
      # 非正层数无法分配状态张量。
      raise ValueError("layer_count must be positive")
    # state_shape 不能为空。
    if not self.state_shape:
      # 空状态形状没有明确的线性注意力状态语义。
      raise ValueError("state_shape cannot be empty")
    # state_shape 内每个维度都必须为正。
    if any(dim <= 0 for dim in self.state_shape):
      # 非正维度会产生非法张量形状。
      raise ValueError("state_shape dimensions must be positive")
    # resolved 是标准化后的 torch.device。
    resolved = torch.device(self.device)
    # CUDA 状态要求当前 torch 支持 CUDA。
    if resolved.type == "cuda" and not torch.cuda.is_available():
      # 生产训练不静默回退到 CPU 状态。
      raise RuntimeError("CUDA linear attention state requires CUDA-enabled torch")


class LinearAttentionStateStore:
  def __init__(self, spec: LinearAttentionStateSpec) -> None:
    # 校验线性注意力状态规格。
    spec.validate()
    # 保存规格，后续 view 和校验依赖它。
    self.spec = spec
    # requested_device 是状态张量分配设备。
    requested_device = torch.device(spec.device)
    # states 是通用线性注意力状态，形状 [L_linear, *state_shape]。
    self.states = torch.zeros((spec.layer_count, *spec.state_shape), dtype=spec.dtype, device=requested_device)
    # device 记录实际张量设备。
    self.device = self.states.device

  def state_view(self, layer_index: int) -> torch.Tensor:
    # layer_index 必须落入线性注意力层范围。
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      # 指出合法闭区间，方便定位错误层。
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")
    # 返回单层状态 view，形状 [*state_shape]。
    return self.states[layer_index]

  def zero_layer(self, layer_index: int) -> None:
    # 清零指定线性注意力层状态。
    self.state_view(layer_index).zero_()


@dataclass(frozen=True, slots=True)
class QwenLinearAttentionCacheSpec:
  # layer_count 是 Qwen linear_attention 层数量。
  layer_count: int
  # batch_size 是 cache state 当前服务的 batch 行数。
  batch_size: int
  # conv_dim 是 Qwen linear attention conv state 的通道维。
  conv_dim: int
  # conv_kernel_size 是短卷积状态窗口大小。
  conv_kernel_size: int
  # num_value_heads 是 recurrent state 的 value head 数。
  num_value_heads: int
  # key_head_dim 是 recurrent state 的 key 维。
  key_head_dim: int
  # value_head_dim 是 recurrent state 的 value 维。
  value_head_dim: int
  # conv_dtype 是 conv_states dtype，通常 bf16。
  conv_dtype: torch.dtype = torch.bfloat16
  # recurrent_dtype 是 recurrent_states dtype，通常 fp32 保持累积稳定。
  recurrent_dtype: torch.dtype = torch.float32
  # device 是 cache 分配设备。
  device: torch.device | str = "cuda"

  @property
  def conv_state_shape(self) -> tuple[int, int, int, int]:
    # conv state 形状为 [L_linear, B, conv_dim, kernel]。
    return (self.layer_count, self.batch_size, self.conv_dim, self.conv_kernel_size)

  @property
  def recurrent_state_shape(self) -> tuple[int, int, int, int, int]:
    # recurrent state 形状为 [L_linear, B, value_heads, key_dim, value_dim]。
    return (
      self.layer_count,
      self.batch_size,
      self.num_value_heads,
      self.key_head_dim,
      self.value_head_dim,
    )

  @property
  def conv_state_bytes(self) -> int:
    # conv_states 字节数 = numel([L, B, C, K]) * conv_dtype bytes。
    return _shape_numel(self.conv_state_shape) * torch.empty((), dtype=self.conv_dtype).element_size()

  @property
  def recurrent_state_bytes(self) -> int:
    # recurrent_states 字节数 = numel([L, B, H_v, D_k, D_v]) * recurrent_dtype bytes。
    return _shape_numel(self.recurrent_state_shape) * torch.empty((), dtype=self.recurrent_dtype).element_size()

  @property
  def total_bytes(self) -> int:
    # Qwen linear attention cache 总字节数是 conv + recurrent 两部分。
    return self.conv_state_bytes + self.recurrent_state_bytes

  def validate(self) -> None:
    # 所有形状参数都必须为正。
    for name, value in (
      ("layer_count", self.layer_count),
      ("batch_size", self.batch_size),
      ("conv_dim", self.conv_dim),
      ("conv_kernel_size", self.conv_kernel_size),
      ("num_value_heads", self.num_value_heads),
      ("key_head_dim", self.key_head_dim),
      ("value_head_dim", self.value_head_dim),
    ):
      # 任一尺寸非正都会破坏状态张量分配。
      if value <= 0:
        # 指明具体坏字段。
        raise ValueError(f"{name} must be positive")
    # resolved 是标准化后的 torch.device。
    resolved = torch.device(self.device)
    # CUDA cache 要求当前 torch 支持 CUDA。
    if resolved.type == "cuda" and not torch.cuda.is_available():
      # 不在训练路径回退 CPU。
      raise RuntimeError("CUDA Qwen linear attention cache requires CUDA-enabled torch")


class QwenLinearAttentionCacheStore:
  def __init__(self, spec: QwenLinearAttentionCacheSpec) -> None:
    # 校验 Qwen linear attention cache 规格。
    spec.validate()
    # 保存规格，后续视图和复制都依赖它。
    self.spec = spec
    # requested_device 是 cache 分配设备。
    requested_device = torch.device(spec.device)
    # conv_states 形状 [L_linear, B, conv_dim, kernel]，保存短卷积历史。
    self.conv_states = torch.zeros(spec.conv_state_shape, dtype=spec.conv_dtype, device=requested_device)
    # recurrent_states 形状 [L_linear, B, H_v, D_k, D_v]，保存线性注意力递推状态。
    self.recurrent_states = torch.zeros(spec.recurrent_state_shape, dtype=spec.recurrent_dtype, device=requested_device)
    # device 记录实际张量设备。
    self.device = self.conv_states.device

  def conv_state_view(self, layer_index: int) -> torch.Tensor:
    # 校验 linear attention 层号。
    self._validate_layer_index(layer_index)
    # 返回单层 conv state，形状 [B, conv_dim, kernel]。
    return self.conv_states[layer_index]

  def recurrent_state_view(self, layer_index: int) -> torch.Tensor:
    # 校验 linear attention 层号。
    self._validate_layer_index(layer_index)
    # 返回单层 recurrent state，形状 [B, H_v, D_k, D_v]。
    return self.recurrent_states[layer_index]

  def zero_layer(self, layer_index: int) -> None:
    # 清零指定层 conv state。
    self.conv_state_view(layer_index).zero_()
    # 清零指定层 recurrent state。
    self.recurrent_state_view(layer_index).zero_()

  def replace_layer_state(
    self,
    layer_index: int,
    *,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
  ) -> None:
    # target_conv 是目标层 conv state view，形状 [B, conv_dim, kernel]。
    target_conv = self.conv_state_view(layer_index)
    # target_recurrent 是目标层 recurrent state view，形状 [B, H_v, D_k, D_v]。
    target_recurrent = self.recurrent_state_view(layer_index)
    # 新 conv state 必须与目标形状一致。
    if conv_states.shape != target_conv.shape:
      # 形状不一致会导致 batch 或配置错位。
      raise ValueError(f"conv_states shape {tuple(conv_states.shape)} != expected {tuple(target_conv.shape)}")
    # 新 recurrent state 必须与目标形状一致。
    if recurrent_states.shape != target_recurrent.shape:
      # 形状不一致会导致线性注意力递推状态错位。
      raise ValueError(
        f"recurrent_states shape {tuple(recurrent_states.shape)} != expected {tuple(target_recurrent.shape)}"
      )
    # cache 输入在层 adapter 读取时已经使用 detached clone；这里只原位覆盖目标层，无需为每层复制整套 L 层状态。
    with torch.no_grad():
      target_conv.copy_(conv_states.detach())
      target_recurrent.copy_(recurrent_states.detach())

  def _validate_layer_index(self, layer_index: int) -> None:
    # layer_index 必须落入 linear attention 层范围。
    if layer_index < 0 or layer_index >= self.spec.layer_count:
      # 指出合法闭区间。
      raise ValueError(f"layer_index must be in [0, {self.spec.layer_count - 1}]")


@dataclass(frozen=True, slots=True)
class QwenCacheLayerSnapshot:
  # model_layer_index 是 Qwen 原始 layer index。
  model_layer_index: int
  # layer_type 是 full_attention 或 linear_attention。
  layer_type: str
  # has_previous_state 表示该层 cache 是否已有 prefix 状态。
  has_previous_state: bool
  # full_kv_token_count 是 full attention 层当前 suffix 已写 token 数。
  full_kv_token_count: int
  # conv_states 是 linear attention 层快照，形状 [B, conv_dim, kernel]。
  conv_states: torch.Tensor | None = None
  # recurrent_states 是 linear attention 层快照，形状 [B, H_v, D_k, D_v]。
  recurrent_states: torch.Tensor | None = None


def _normalize_full_kv_working_tables(
  block_table: tuple[int, ...] | tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
  # 空 block_table 只在无 full KV working block 的边界场景出现，标准化成单样本空表。
  if not block_table:
    # 返回 [()]，让调用方按 batch 表处理。
    return ((),)
  # first 用于判断输入是单样本 tuple[int] 还是多样本 tuple[tuple[int]]。
  first = block_table[0]
  # 多样本输入时，每一项已经是一个样本的 block table。
  if isinstance(first, tuple):
    # tables 统一转成 tuple[tuple[int, ...], ...]，形状语义为 ragged [B, blocks_i]。
    tables = tuple(tuple(int(block) for block in table) for table in block_table)  # type: ignore[arg-type]
  # 单样本输入时，整个 block_table 就是一条样本表。
  else:
    # 将 [blocks] 包装成 [1, blocks]。
    tables = (tuple(int(block) for block in block_table),)  # type: ignore[arg-type]
  # tables 本身不能为空。
  if not tables:
    # 该分支主要防御类型规整后的异常空结果。
    raise ValueError("full_kv_block_table cannot be empty")
  # 逐个样本检查 block table。
  for table in tables:
    # 每个样本必须至少有一个 working block。
    if not table:
      # 空 per-sample table 无法写入 suffix KV。
      raise ValueError("per-sample full_kv_block_table cannot be empty")
    # block id 必须为非负整数。
    if any(block < 0 for block in table):
      # 负 block id 不能索引 KV pool。
      raise ValueError("full_kv_block_table cannot contain negative block ids")
  # 返回标准化后的 per-sample table。
  return tables


def _allocate_full_kv_working_tables(
  pool: FullAttentionKVBlockPool,
  *,
  blocks_per_sample: int,
  batch_size: int,
  zero_initialize: bool = True,
) -> tuple[int, ...] | tuple[tuple[int, ...], ...]:
  # 公共 cache 构造默认返回零 working table；训练内部确认 forward 成功后才发布状态时可显式跳过。
  allocated = pool.allocate(
    blocks_per_sample * batch_size,
    zero_initialize=zero_initialize,
  )
  if batch_size == 1:
    return allocated
  # 按样本切成独立 block table；所有 table 仍引用同一次原子申请得到的互异 block。
  return tuple(
    allocated[index * blocks_per_sample: (index + 1) * blocks_per_sample]
    for index in range(batch_size)
  )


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
    # layer_type 决定该 adapter 走 full attention KV 还是 linear attention state。
    self.layer_type = layer_type
    # model_layer_index 是 Qwen 原始层号，和 HF cache API 的 layer_idx 对齐。
    self.model_layer_index = model_layer_index
    # full_layer_index 是压缩后的 full attention 层号，仅 full_attention 层有值。
    self.full_layer_index = full_layer_index
    # linear_layer_index 是压缩后的 linear attention 层号，仅 linear_attention 层有值。
    self.linear_layer_index = linear_layer_index
    # full_kv_pool 保存所有 full attention 层的 K/V block。
    self.full_kv_pool = full_kv_pool
    # linear_cache_store 保存所有 linear attention 层的 conv/recurrent 状态。
    self.linear_cache_store = linear_cache_store
    # full_kv_block_tables 是当前 working suffix 的 per-sample block table。
    self.full_kv_block_tables = _normalize_full_kv_working_tables(full_kv_block_table)
    # full_kv_block_table 保留单样本兼容字段。
    self.full_kv_block_table = self.full_kv_block_tables[0]
    # base_full_kv_block_table 是已提交 prefix 的 full KV block table。
    self.base_full_kv_block_table = base_full_kv_block_table
    # base_full_kv_token_count 是已提交 prefix token 数。
    self.base_full_kv_token_count = base_full_kv_token_count
    # linear_attention 在已有 base prefix 时认为有 previous_state。
    self.has_previous_state = layer_type == "linear_attention" and base_full_kv_token_count > 0
    # full_kv_token_count 记录本层 working suffix 当前写入 token 数。
    self.full_kv_token_count = 0
    # base token 数不能为负。
    if self.base_full_kv_token_count < 0:
      # 负 prefix 长度无法映射 cache。
      raise ValueError("base_full_kv_token_count cannot be negative")
    # full attention 有 base prefix 时必须提供 base block table。
    if self.layer_type == "full_attention" and self.base_full_kv_token_count > 0 and not self.base_full_kv_block_table:
      # 否则无法把 prefix K/V 拼到当前 suffix 前面。
      raise ValueError("base_full_kv_block_table is required when base_full_kv_token_count is positive")

  @property
  def conv_states(self) -> torch.Tensor:
    # conv state 只属于 linear attention 层。
    if self.linear_layer_index is None:
      # full attention 层没有 conv state。
      raise ValueError("conv_states is only available for linear_attention layers")
    # 返回 detached clone，形状 [B, conv_dim, kernel]，避免外部修改 store。
    return self.linear_cache_store.conv_state_view(self.linear_layer_index).detach().clone()

  @property
  def recurrent_states(self) -> torch.Tensor:
    # recurrent state 只属于 linear attention 层。
    if self.linear_layer_index is None:
      # full attention 层没有 recurrent state。
      raise ValueError("recurrent_states is only available for linear_attention layers")
    # 返回 detached clone，形状 [B, H_v, D_k, D_v]，避免外部修改 store。
    return self.linear_cache_store.recurrent_state_view(self.linear_layer_index).detach().clone()

  def update_full_attention(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # full_layer_index 为 None 表示该层不是 full attention。
    if self.full_layer_index is None:
      # HF cache 不应对 linear 层调用 update。
      raise ValueError("full-attention update called on a non-full-attention layer")
    # Qwen/HF 传入 K/V 形状必须是 [B, H_kv, T_current, D_head]。
    if key_states.ndim != 4 or value_states.ndim != 4:
      # 维度不对无法转换为 KV pool 的 [T, H, D]。
      raise ValueError("key_states and value_states must have shape [batch, heads, tokens, head_dim]")
    # K/V 完整形状必须一致。
    if key_states.shape != value_states.shape:
      # K/V token 或 head 对不齐会破坏注意力。
      raise ValueError("key_states and value_states must have identical shape")
    # batch_size 是当前 forward 的样本数 B。
    batch_size = int(key_states.shape[0])
    # working block table 数量必须等于 batch 行数。
    if len(self.full_kv_block_tables) != batch_size:
      # 否则某些样本会没有独立 KV 写入位置。
      raise RuntimeError(
        "QwenCacheLayerAdapter working block tables must match batch size: "
        f"tables={len(self.full_kv_block_tables)} batch={batch_size}"
      )
    # full_kv_token_count 是当前 suffix token 数 T_current。
    self.full_kv_token_count = int(key_states.shape[2])
    # base_keys 缓存已提交 prefix K，形状 [T_prefix, H_kv, D]。
    base_keys: torch.Tensor | None = None
    # base_values 缓存已提交 prefix V，形状 [T_prefix, H_kv, D]。
    base_values: torch.Tensor | None = None
    # 有已提交 prefix 时先从 pool 读取一次，供所有 batch 样本共享。
    if self.base_full_kv_token_count > 0:
      # read_sequence 返回 [T_prefix, H_kv, D]。
      base_keys, base_values = self.full_kv_pool.read_sequence(
        layer_index=self.full_layer_index,
        block_table=self.base_full_kv_block_table,
        token_count=self.base_full_kv_token_count,
      )
    # 逐样本把当前 suffix K/V 写入各自 working blocks。
    for batch_index, block_table in enumerate(self.full_kv_block_tables):
      # key_states[batch_index] 转为 [T_current, H_kv, D]；保留转置 view，目标 copy_ 可直接按 stride 读取。
      sequence_keys = key_states[batch_index].permute(1, 0, 2)
      # value_states 使用相同的零分配转置 view，避免写入 pool 前先复制整段 V。
      sequence_values = value_states[batch_index].permute(1, 0, 2)
      # cache 只保存数值状态；写入时切断 autograd，输出仍直接沿用原 key_states/value_states 的梯度路径。
      with torch.no_grad():
        self.full_kv_pool.write_sequence(
          layer_index=self.full_layer_index,
          block_table=block_table,
          key_states=sequence_keys.detach(),
          value_states=sequence_values.detach(),
        )

    # 没有 committed prefix 时直接返回当前 K/V，避免写入 pool 后立即读回并再次 stack。
    if base_keys is None or base_values is None:
      return key_states, value_states

    # base KV 只转换一次为 [1, H_kv, T_prefix, D]，再扩展成只读 batch view。
    batched_base_keys = base_keys.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
    batched_base_values = base_values.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)

    # 单次 batch cat 拼接 committed prefix 与当前 suffix，输出 [B, H_kv, T_prefix+T_current, D]。
    return (
      torch.cat((batched_base_keys, key_states), dim=2),
      torch.cat((batched_base_values, value_states), dim=2),
    )

  def get_seq_length(self) -> int:
    # HF cache API 用该值表示历史 prefix 长度。
    return self.base_full_kv_token_count

  def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
    # query_length 是当前 suffix 的 token 数，必须为正。
    if query_length <= 0:
      # 空 query 没有 attention mask。
      raise ValueError("query_length must be positive")
    # 返回 key/value 总长度和 sink token 数；当前没有 sink token。
    return self.base_full_kv_token_count + query_length, 0

  def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
    # conv state 只属于 linear attention 层。
    if self.linear_layer_index is None:
      # full attention 层不应调用该方法。
      raise ValueError("conv_states is only available for linear_attention layers")
    # target 是目标 linear 层 conv cache view，形状 [B, conv_dim, kernel]。
    target = self.linear_cache_store.conv_state_view(self.linear_layer_index)
    # 输入 conv_states 必须与 target 形状完全一致。
    if conv_states.shape != target.shape:
      # 形状不一致通常表示 batch_size 或 Qwen linear 配置错位。
      raise ValueError(f"conv_states shape {tuple(conv_states.shape)} != expected {tuple(target.shape)}")
    # cache 是跨 step 持久状态，写入时必须切断当前前向图，避免 store 长期持有 autograd graph。
    with torch.no_grad():
      target.copy_(conv_states.detach())
    # 标记该 linear 层已经有 previous_state。
    self.has_previous_state = True
    # 返回 target view，兼容 Qwen cache API。
    return target

  def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
    # recurrent state 只属于 linear attention 层。
    if self.linear_layer_index is None:
      # full attention 层不应调用该方法。
      raise ValueError("recurrent_states is only available for linear_attention layers")
    # target 是目标 linear 层 recurrent cache view，形状 [B, H_v, D_k, D_v]。
    target = self.linear_cache_store.recurrent_state_view(self.linear_layer_index)
    # 输入 recurrent_states 必须与 target 形状完全一致。
    if recurrent_states.shape != target.shape:
      # 形状不一致通常表示 batch_size 或 Qwen linear 配置错位。
      raise ValueError(f"recurrent_states shape {tuple(recurrent_states.shape)} != expected {tuple(target.shape)}")
    # recurrent cache 同样只保存数值状态，不参与当前 step 的反向图。
    with torch.no_grad():
      target.copy_(recurrent_states.detach())
    # 返回 target view，兼容 Qwen cache API。
    return target

  def snapshot(self) -> QwenCacheLayerSnapshot:
    # linear_attention 需要保存 conv/recurrent 两类状态。
    if self.layer_type == "linear_attention":
      # 返回带状态张量的 layer snapshot。
      return QwenCacheLayerSnapshot(
        model_layer_index=self.model_layer_index,
        layer_type=self.layer_type,
        has_previous_state=self.has_previous_state,
        full_kv_token_count=self.full_kv_token_count,
        conv_states=self.conv_states.detach().clone(),
        recurrent_states=self.recurrent_states.detach().clone(),
      )
    # full_attention 的 K/V 已经在 pool 里，只需记录 token_count 等元数据。
    return QwenCacheLayerSnapshot(
      model_layer_index=self.model_layer_index,
      layer_type=self.layer_type,
      has_previous_state=self.has_previous_state,
      full_kv_token_count=self.full_kv_token_count,
    )

  def restore(self, snapshot: QwenCacheLayerSnapshot) -> None:
    # snapshot 必须属于同一个模型层。
    if snapshot.model_layer_index != self.model_layer_index:
      # 层号不一致会把状态恢复到错误层。
      raise ValueError("snapshot model_layer_index does not match cache layer")
    # snapshot layer_type 必须一致。
    if snapshot.layer_type != self.layer_type:
      # full/linear 状态结构不同，不能互换。
      raise ValueError("snapshot layer_type does not match cache layer")
    # 恢复 previous_state 标记。
    self.has_previous_state = snapshot.has_previous_state
    # 恢复 full attention 当前 suffix token 数。
    self.full_kv_token_count = snapshot.full_kv_token_count
    # linear attention 还需要恢复 conv/recurrent 状态张量。
    if self.layer_type == "linear_attention":
      # linear snapshot 必须包含两类状态。
      if snapshot.conv_states is None or snapshot.recurrent_states is None:
        # 缺状态无法恢复 linear cache。
        raise ValueError("linear_attention snapshot is missing conv/recurrent states")
      # 当前 adapter 必须有 linear 层索引。
      if self.linear_layer_index is None:
        # 这说明 adapter 构造异常。
        raise ValueError("linear_attention cache layer is missing linear_layer_index")
      # 替换该层的 conv/recurrent 状态。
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
    # layer_types 是 Qwen 每层的 full_attention/linear_attention 类型序列。
    if not layer_types:
      # 没有层无法构造 cache adapter。
      raise ValueError("layer_types cannot be empty")
    # 保存 Qwen 层类型序列。
    self.layer_types = layer_types
    # 保存 full attention KV pool。
    self.full_kv_pool = full_kv_pool
    # 保存 linear attention state store。
    self.linear_cache_store = linear_cache_store
    # full_kv_working_block_tables 是当前 suffix 的 per-sample working block table。
    self.full_kv_working_block_tables = _normalize_full_kv_working_tables(full_kv_block_table)
    # full_kv_block_table 保留单样本兼容字段。
    self.full_kv_block_table = self.full_kv_working_block_tables[0]
    # base_full_kv_block_table 是已提交 prefix 的 block table。
    self.base_full_kv_block_table = base_full_kv_block_table
    # base_full_kv_token_count 是已提交 prefix token 数。
    self.base_full_kv_token_count = base_full_kv_token_count
    # layers 按 Qwen 原始层号保存每层 adapter。
    self.layers: list[QwenCacheLayerAdapter] = []
    # full_layer_index 是 full attention 压缩层号。
    full_layer_index = 0
    # linear_layer_index 是 linear attention 压缩层号。
    linear_layer_index = 0
    # 按模型层顺序构造 per-layer adapter。
    for model_layer_index, layer_type in enumerate(layer_types):
      # full_attention 层使用 full KV pool。
      if layer_type == "full_attention":
        # 添加 full attention adapter。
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
        # 消耗一个 full attention cache 层。
        full_layer_index += 1
      # linear_attention 层使用 linear cache store。
      elif layer_type == "linear_attention":
        # 添加 linear attention adapter。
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
        # 消耗一个 linear attention cache 层。
        linear_layer_index += 1
      # 其他 layer_type 暂不支持。
      else:
        # 直接报错，避免静默走错误 cache 语义。
        raise ValueError(f"Unsupported Qwen layer_type for continuous cache: {layer_type}")
    # 实际需要的 full attention cache 层数不能超过 pool 规格。
    if full_layer_index > full_kv_pool.spec.layer_count:
      # pool 过小会导致某些 full attention 层无法写 KV。
      raise ValueError(
        f"layer_types require {full_layer_index} full-attention cache layers, "
        f"but pool only has {full_kv_pool.spec.layer_count}"
      )
    # 实际需要的 linear attention cache 层数不能超过 store 规格。
    if linear_layer_index > linear_cache_store.spec.layer_count:
      # store 过小会导致某些 linear attention 层无法保存状态。
      raise ValueError(
        f"layer_types require {linear_layer_index} linear-attention cache layers, "
        f"but store only has {linear_cache_store.spec.layer_count}"
      )

  def __len__(self) -> int:
    # 返回 Qwen 原始层数。
    return len(self.layers)

  def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    # HF full attention cache API 入口，按原始 layer_idx 分发。
    return self.layers[layer_idx].update_full_attention(key_states, value_states)

  def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    # HF linear attention conv state API 入口。
    return self.layers[layer_idx].update_conv_state(conv_states)

  def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int, **kwargs) -> torch.Tensor:
    # HF linear attention recurrent state API 入口。
    return self.layers[layer_idx].update_recurrent_state(recurrent_states)

  def has_previous_state(self, layer_idx: int | None = None) -> bool:
    # layer_idx=None 时返回任一 linear attention 层是否有 previous_state。
    if layer_idx is None:
      # full attention prefix 由 get_seq_length/mask 处理，这里只看 linear attention。
      return any(layer.has_previous_state for layer in self.layers if layer.layer_type == "linear_attention")
    # 指定层时返回该层自身 previous_state 标记。
    return self.layers[layer_idx].has_previous_state

  def get_seq_length(self, layer_idx: int = 0) -> int:
    # full attention 层直接返回该层 base prefix 长度。
    if self.layers[layer_idx].layer_type == "full_attention":
      # 该长度用于 HF 计算 attention mask/key length。
      return self.layers[layer_idx].get_seq_length()
    # 如果调用来自 linear 层，则找任一 full attention 层作为全局序列长度来源。
    for layer in self.layers:
      # 找到第一个 full attention 层。
      if layer.layer_type == "full_attention":
        # 返回共享 base prefix 长度。
        return layer.get_seq_length()
    # 没有 full attention 层时返回 0。
    return 0

  def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
    # full attention 层直接返回 mask size。
    if self.layers[layer_idx].layer_type == "full_attention":
      # 返回 (key_value_length, sink_length)。
      return self.layers[layer_idx].get_mask_sizes(query_length)
    # 如果调用来自 linear 层，则找任一 full attention 层作为 mask 长度来源。
    for layer in self.layers:
      # 找到第一个 full attention 层。
      if layer.layer_type == "full_attention":
        # 返回共享 prefix + query 的 mask size。
        return layer.get_mask_sizes(query_length)
    # Qwen continuous cache 需要至少一个 full attention 层。
    raise ValueError("get_mask_sizes requires at least one full_attention layer")

  def snapshot_layers(self, layer_indices: Sequence[int]) -> tuple[QwenCacheLayerSnapshot, ...]:
    # 按原始 Qwen layer index 捕获若干层 cache 快照。
    return tuple(self.layers[layer_index].snapshot() for layer_index in layer_indices)

  def restore_layers(self, snapshots: Sequence[QwenCacheLayerSnapshot]) -> None:
    # 逐层恢复此前 snapshot。
    for snapshot in snapshots:
      # snapshot.model_layer_index 指向原始 Qwen 层号。
      self.layers[snapshot.model_layer_index].restore(snapshot)


@dataclass(frozen=True, slots=True)
class QwenContinuousCacheAdapterBuildResult:
  # adapter 是传给 Qwen forward 的 cache 对象。
  adapter: QwenContinuousCacheAdapter
  # full_kv_pool 是底层 full attention KV block pool。
  full_kv_pool: FullAttentionKVBlockPool
  # linear_cache_store 是底层 linear attention state store。
  linear_cache_store: QwenLinearAttentionCacheStore
  # base_full_kv_block_table 是已提交 prefix 的 block table。
  base_full_kv_block_table: tuple[int, ...]
  # full_kv_working_block_table 是当前 suffix working block，单样本为 tuple[int]，多样本为 tuple[tuple[int]]。
  full_kv_working_block_table: tuple[int, ...] | tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class QwenCommittedCacheState:
  # state_id 标识已经可复用的 committed cache 状态。
  state_id: str
  # context_token_count 是该状态覆盖的上下文 token 数。
  context_token_count: int
  # full_kv_pool 保存该状态引用的 full KV blocks。
  full_kv_pool: FullAttentionKVBlockPool
  # linear_cache_store 保存该状态对应的 linear attention 状态。
  linear_cache_store: QwenLinearAttentionCacheStore
  # full_kv_block_table 是 committed prefix 的 full KV block table。
  full_kv_block_table: tuple[int, ...]

  def validate(self) -> None:
    # state_id 不能为空。
    if not self.state_id:
      # 空 id 会让 resume/cache 追踪歧义。
      raise ValueError("state_id cannot be empty")
    # committed 状态必须覆盖正数 token。
    if self.context_token_count <= 0:
      # 空状态不能作为下一轮 base prefix。
      raise ValueError("context_token_count must be positive")
    # block table 必须引用已分配 full KV blocks。
    self.full_kv_pool.validate_block_table(self.full_kv_block_table)
    # capacity 是该 block table 可容纳 token 数。
    capacity = len(self.full_kv_block_table) * self.full_kv_pool.spec.block_size_tokens
    # committed token 数不能超过 block table 容量。
    if self.context_token_count > capacity:
      # 超容量意味着 commit 时 block 数估算错误。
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
  zero_initialize_working_blocks: bool = True,
) -> QwenContinuousCacheAdapterBuildResult:
  # suffix_token_count 是本次 working suffix 最大 token 数，必须为正。
  if suffix_token_count <= 0:
    # 空 suffix 无法分配 working KV block。
    raise ValueError("suffix_token_count must be positive")
  # KV block size 必须为正。
  if kv_block_size_tokens <= 0:
    # 非正 block size 无法计算 block 数。
    raise ValueError("kv_block_size_tokens must be positive")
  # batch_size 必须为正。
  if batch_size <= 0:
    # 空 batch 没有 cache 语义。
    raise ValueError("batch_size must be positive")
  # base_full_kv_token_count 是已有 prefix token 数，允许为 0。
  if base_full_kv_token_count < 0:
    # 负 prefix 无法分配 base blocks。
    raise ValueError("base_full_kv_token_count cannot be negative")
  # additional_full_kv_blocks 是预留块数量，不能为负。
  if additional_full_kv_blocks < 0:
    # 负预留会破坏 pool block_count 计算。
    raise ValueError("additional_full_kv_blocks cannot be negative")
  # resolved_layer_types 来自显式参数或 Qwen text_config.layer_types。
  resolved_layer_types = tuple(layer_types if layer_types is not None else getattr(text_config, "layer_types"))
  # Qwen 层类型序列不能为空。
  if not resolved_layer_types:
    # 没有 layer_types 无法构造 per-layer cache adapter。
    raise ValueError("Qwen layer_types cannot be empty")
  # full_layer_count 是 full_attention 层数量。
  full_layer_count = sum(1 for layer_type in resolved_layer_types if layer_type == "full_attention")
  # linear_layer_count 是 linear_attention 层数量。
  linear_layer_count = sum(1 for layer_type in resolved_layer_types if layer_type == "linear_attention")
  # continuous cache 需要至少一个 full attention 层提供 KV prefix。
  if full_layer_count <= 0:
    # 没有 full attention 层时当前 adapter 设计不成立。
    raise ValueError("Qwen continuous cache requires at least one full_attention layer")
  # continuous cache 也需要 linear attention state store。
  if linear_layer_count <= 0:
    # 没有 linear 层通常说明 text_config 与 Qwen3.6 预期不符。
    raise ValueError("Qwen continuous cache requires at least one linear_attention layer")

  # kv_heads 是 full attention K/V head 数。
  kv_heads = int(getattr(text_config, "num_key_value_heads"))
  # head_dim 是 full attention 单 head 维度。
  head_dim = int(getattr(text_config, "head_dim"))
  # linear_num_key_heads 是 linear attention key head 数，缺失时使用 Qwen3.6 默认。
  linear_num_key_heads = int(getattr(text_config, "linear_num_key_heads", 16))
  # linear_num_value_heads 是 linear attention value head 数。
  linear_num_value_heads = int(getattr(text_config, "linear_num_value_heads", 32))
  # linear_key_head_dim 是 linear attention key 维度。
  linear_key_head_dim = int(getattr(text_config, "linear_key_head_dim", 128))
  # linear_value_head_dim 是 linear attention value 维度。
  linear_value_head_dim = int(getattr(text_config, "linear_value_head_dim", 128))
  # linear_conv_kernel_dim 是 Qwen linear attention 短卷积 kernel 大小。
  linear_conv_kernel_dim = int(getattr(text_config, "linear_conv_kernel_dim", 4))
  # conv_dim 是 Qwen linear attention conv state 通道数：key/value 投影拼接后的维度。
  conv_dim = 2 * (linear_num_key_heads * linear_key_head_dim) + (
    linear_num_value_heads * linear_value_head_dim
  )

  # base_block_count 是 committed prefix 需要的 full KV block 数。
  base_block_count = ceil(base_full_kv_token_count / kv_block_size_tokens) if base_full_kv_token_count > 0 else 0
  # working_block_count 是每个样本 suffix 需要的 full KV block 数。
  working_block_count = ceil(suffix_token_count / kv_block_size_tokens)
  # full_kv_pool 一次性分配 base blocks、每个样本 working blocks 和额外预留 blocks。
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
  # base_blocks 是已提交 prefix 占用的 KV block，长度 base_block_count。
  base_blocks = full_kv_pool.allocate(base_block_count) if base_block_count > 0 else ()
  # working blocks 以整个 batch 为原子单位申请，避免容量不足时只分配了部分样本。
  working_blocks = _allocate_full_kv_working_tables(
    full_kv_pool,
    blocks_per_sample=working_block_count,
    batch_size=batch_size,
    zero_initialize=zero_initialize_working_blocks,
  )
  # linear_cache_store 保存所有 linear attention 层的状态，形状随 batch_size 展开。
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
  # adapter 是传给 Qwen forward 的 cache 对象。
  adapter = QwenContinuousCacheAdapter(
    layer_types=resolved_layer_types,
    full_kv_pool=full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=working_blocks,
    base_full_kv_block_table=base_blocks,
    base_full_kv_token_count=base_full_kv_token_count,
  )
  # 返回 adapter 与底层 pool/store，调用方可在 forward 后提交或释放 working blocks。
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
  # state_id 是新 committed state 的 id。
  if not state_id:
    # committed state 不能匿名。
    raise ValueError("state_id cannot be empty")
  # context_token_count 必须为正。
  if context_token_count <= 0:
    # 空 context 不能作为下一轮 base。
    raise ValueError("context_token_count must be positive")
  # 多样本 working table 不能整体 commit，因为不同样本 suffix 互相独立。
  if build_result.full_kv_working_block_table and isinstance(build_result.full_kv_working_block_table[0], tuple):
    # 多样本提交必须选择某个样本或使用 detached replay。
    raise ValueError("committing a multi-sample working KV table is not allowed; use detached replay commit")
  # capacity 是单样本 working block table 可容纳 token 数。
  capacity = len(build_result.full_kv_working_block_table) * build_result.full_kv_pool.spec.block_size_tokens
  # context_token_count 不能超过 working table 容量。
  if context_token_count > capacity:
    # 超容量说明 commit 长度或 block 分配错误。
    raise ValueError(
      "committed context exceeds working KV block capacity: "
      f"context={context_token_count} capacity={capacity}"
    )
  # 构造 committed state，复用当前 build_result 的 pool/store。
  state = QwenCommittedCacheState(
    state_id=state_id,
    context_token_count=context_token_count,
    full_kv_pool=build_result.full_kv_pool,
    linear_cache_store=build_result.linear_cache_store,
    full_kv_block_table=build_result.full_kv_working_block_table,
  )
  # 校验新状态引用的 block table 合法。
  state.validate()
  # 返回可作为下一轮 base 的 committed state。
  return state


def _copy_full_kv_sequence_between_tables(
  pool: FullAttentionKVBlockPool,
  *,
  source_table: tuple[int, ...],
  source_offset: int,
  target_table: tuple[int, ...],
  target_offset: int,
  token_count: int,
) -> None:
  # token_count 为 0 时没有 KV 需要搬运。
  if token_count <= 0:
    # 直接返回，避免 read_sequence 处理空序列。
    return
  # 对每个 full attention 层复制同一段 token 的 K/V。
  for layer_index in range(pool.spec.layer_count):
    # read_sequence 会把跨 block 的 K/V 拼成连续临时 tensor，避免源/目标 block 重叠时覆盖未读数据。
    key_states, value_states = pool.read_sequence(
      layer_index=layer_index,
      block_table=source_table,
      token_offset=source_offset,
      token_count=token_count,
    )
    # read_sequence 对连续 block 返回零拷贝 view；提交 packing 的源/目标可能重叠，写入前必须固定源快照。
    key_states = key_states.clone()
    value_states = value_states.clone()
    # write_sequence_at 把连续 K/V 写入目标 block table 的指定偏移。
    pool.write_sequence_at(
      layer_index=layer_index,
      block_table=target_table,
      token_offset=target_offset,
      key_states=key_states,
      value_states=value_states,
    )


def _packed_committed_full_kv_block_table(
  *,
  pool: FullAttentionKVBlockPool,
  base_table: tuple[int, ...],
  base_token_count: int,
  selected_working_table: tuple[int, ...],
  committed_suffix_tokens: int,
) -> tuple[int, ...]:
  # committed_suffix_tokens 为 0 时，新 committed state 完全复用旧 base。
  if committed_suffix_tokens == 0:
    # 不再保留任何 working block。
    return base_table
  # 负数说明 context_token_count 小于 base_token_count，上层已校验，这里再次保护。
  if committed_suffix_tokens < 0:
    # 负提交没有合法语义。
    raise ValueError("committed_suffix_tokens cannot be negative")
  # block_size 是 full KV cache 的 token 粒度。
  block_size = int(pool.spec.block_size_tokens)
  # source_capacity 是 selected working blocks 能提供的最大 token 数。
  source_capacity = len(selected_working_table) * block_size
  # 要提交的 suffix token 必须落在 selected working table 内。
  if committed_suffix_tokens > source_capacity:
    # 否则说明 safe boundary 选择的 block 数不足。
    raise ValueError(
      "committed suffix exceeds selected working KV block capacity: "
      f"suffix={committed_suffix_tokens} capacity={source_capacity}"
    )
  # 没有旧 base 时，working table 的前缀本身就是 packed committed table。
  if not base_table:
    # needed_blocks 是 suffix 自身需要保留的 block 数。
    needed_blocks = ceil(committed_suffix_tokens / block_size)
    # 返回 working table 前缀，未使用的 working blocks 由调用方释放。
    return selected_working_table[:needed_blocks]
  # base_tail_offset 是旧 base 最后一块里已经占用的 token 数。
  base_tail_offset = base_token_count % block_size
  # 旧 base 正好在 block 边界结束时，直接追加 working block 前缀即可。
  if base_tail_offset == 0:
    # needed_blocks 是 suffix 需要追加的新 block 数。
    needed_blocks = ceil(committed_suffix_tokens / block_size)
    # 返回旧 base + working 前缀。
    return base_table + selected_working_table[:needed_blocks]
  # tail_capacity 是旧 base 最后一块尚未使用的 token 空间。
  tail_capacity = block_size - base_tail_offset
  # tail_take 是可以直接塞进旧 base 最后一块的 suffix token 数。
  tail_take = min(tail_capacity, committed_suffix_tokens)
  # 把 suffix 开头 KV 填入旧 base 最后一块的空洞，消除小步提交造成的 block 碎片。
  _copy_full_kv_sequence_between_tables(
    pool,
    source_table=selected_working_table,
    source_offset=0,
    target_table=(base_table[-1],),
    target_offset=base_tail_offset,
    token_count=tail_take,
  )
  # remaining 是填满 base 尾块后仍需保留的新 suffix token 数。
  remaining = committed_suffix_tokens - tail_take
  # suffix 全部塞入旧 base 尾块时，不再保留任何 working block。
  if remaining <= 0:
    # committed table 仍然只是旧 base table。
    return base_table
  # needed_new_blocks 是剩余 suffix 需要的新 committed block 数。
  needed_new_blocks = ceil(remaining / block_size)
  # destination_table 复用 selected working table 前缀作为新的 committed blocks。
  destination_table = selected_working_table[:needed_new_blocks]
  # 如果前面已经挪走 tail_take token，剩余 KV 需要左移到 destination_table 的开头。
  _copy_full_kv_sequence_between_tables(
    pool,
    source_table=selected_working_table,
    source_offset=tail_take,
    target_table=destination_table,
    target_offset=0,
    token_count=remaining,
  )
  # 返回 packed 后的 committed table：旧 base + 真正仍需保留的新 blocks。
  return base_table + destination_table


def commit_qwen_cache_adapter_sample_working_state(
  *,
  build_result: QwenContinuousCacheAdapterBuildResult,
  state_id: str,
  sample_index: int,
  context_token_count: int,
  boundary_linear_cache_store: QwenLinearAttentionCacheStore | None = None,
  committed_working_block_count: int | None = None,
) -> QwenCommittedCacheState:
  # state_id 是新 committed state 的 id。
  if not state_id:
    # committed state 不能匿名。
    raise ValueError("state_id cannot be empty")
  # sample_index 必须非负。
  if sample_index < 0:
    # 负索引不允许隐式倒数选择样本。
    raise ValueError("sample_index cannot be negative")
  # context_token_count 必须为正。
  if context_token_count <= 0:
    # 空 context 不能作为下一轮 base。
    raise ValueError("context_token_count must be positive")
  # adapter 保存 base prefix 长度和当前 suffix 写入状态。
  adapter = build_result.adapter
  # base_token_count 是 committed prefix 的 token 数。
  base_token_count = int(adapter.base_full_kv_token_count)
  # 新 committed context 不能比旧 base 还短。
  if context_token_count < base_token_count:
    # 该情况说明 safe commit 边界计算错误。
    raise ValueError("context_token_count cannot be smaller than base context")
  # working_tables 是每个样本的 private working block table。
  working_tables = _normalize_full_kv_working_tables(build_result.full_kv_working_block_table)
  # sample_index 必须落在 batch 范围内。
  if sample_index >= len(working_tables):
    # 报出合法最大 index。
    raise ValueError(f"sample_index must be in [0, {len(working_tables) - 1}]")
  # selected_working_table 是被提交样本的 suffix block table。
  selected_working_table = tuple(working_tables[sample_index])
  # committed_working_block_count 允许只提交该样本 working table 的前缀部分。
  if committed_working_block_count is not None:
    # committed_working_block_count 不能为负。
    if committed_working_block_count < 0:
      # 负 block 数无意义。
      raise ValueError("committed_working_block_count cannot be negative")
    # 提交 block 数不能超过该样本实际 working block 数。
    if committed_working_block_count > len(selected_working_table):
      # 超出说明 safe commit boundary 和 block table 不匹配。
      raise ValueError(
        "committed_working_block_count exceeds selected working KV table: "
        f"requested={committed_working_block_count} available={len(selected_working_table)}"
      )
    # 只保留可提交的 working block 前缀。
    selected_working_table = selected_working_table[:committed_working_block_count]

  # committed_suffix_tokens 是相对旧 base 新提交的 token 数。
  committed_suffix_tokens = context_token_count - base_token_count

  # 先完整校验并准备 linear boundary，再修改旧 base 尾部 KV；失败时旧 committed state 必须保持不变。
  final_suffix_tokens = _adapter_full_attention_suffix_token_count(adapter)
  if boundary_linear_cache_store is None:
    # 没有边界 store 时只能提交完整 suffix 末尾，否则 linear recurrent state 与 token 边界不一致。
    if committed_suffix_tokens != final_suffix_tokens:
      raise ValueError("partial sample commit requires boundary_linear_cache_store")
    linear_cache_store = _single_sample_linear_cache_store(build_result.linear_cache_store, sample_index)
  else:
    # 显式 boundary store 必须与当前 adapter 的 linear cache 规格完全一致。
    _validate_boundary_linear_cache_store(
      build_result.linear_cache_store,
      boundary_linear_cache_store,
    )
    linear_cache_store = boundary_linear_cache_store

  # committed_table 会把新 KV 尽量 pack 到旧 base 尾块，避免每次小提交浪费整块 KV block。
  committed_table = _packed_committed_full_kv_block_table(
    pool=build_result.full_kv_pool,
    base_table=tuple(build_result.base_full_kv_block_table),
    base_token_count=base_token_count,
    selected_working_table=selected_working_table,
    committed_suffix_tokens=committed_suffix_tokens,
  )
  # capacity 是 packed 后 committed_table 可容纳 token 数。
  capacity = len(committed_table) * build_result.full_kv_pool.spec.block_size_tokens
  # context_token_count 不能超过 packed committed_table 容量。
  if context_token_count > capacity:
    # 超容量说明提交 block 数或 pack 逻辑错误。
    raise ValueError(
      "committed context exceeds packed KV block capacity: "
      f"context={context_token_count} capacity={capacity}"
    )
  # 构造新的 committed state。
  state = QwenCommittedCacheState(
    state_id=state_id,
    context_token_count=context_token_count,
    full_kv_pool=build_result.full_kv_pool,
    linear_cache_store=linear_cache_store,
    full_kv_block_table=committed_table,
  )
  # 校验 committed block table 与上下文长度。
  state.validate()
  # 返回可作为下一轮 base 的 committed state。
  return state


def build_qwen_continuous_cache_adapter_from_committed_state(
  *,
  committed_state: QwenCommittedCacheState,
  layer_types: Sequence[str],
  suffix_token_count: int,
  batch_size: int = 1,
  zero_initialize_working_blocks: bool = True,
) -> QwenContinuousCacheAdapterBuildResult:
  # 先验证 committed_state 自身合法。
  committed_state.validate()
  # suffix_token_count 是下一轮 working suffix 最大 token 数。
  if suffix_token_count <= 0:
    # 空 suffix 无法分配 working block。
    raise ValueError("suffix_token_count must be positive")
  # batch_size 必须为正。
  if batch_size <= 0:
    # 空 batch 没有 forward 语义。
    raise ValueError("batch_size must be positive")
  # working_block_count 是每个样本下一轮 suffix 需要的 block 数。
  working_block_count = ceil(suffix_token_count / committed_state.full_kv_pool.spec.block_size_tokens)
  # 整个 batch 的 working blocks 一次性申请，失败时 pool 状态保持不变。
  working_blocks = _allocate_full_kv_working_tables(
    committed_state.full_kv_pool,
    blocks_per_sample=working_block_count,
    batch_size=batch_size,
    zero_initialize=zero_initialize_working_blocks,
  )
  try:
    # linear_cache_store 按目标 batch_size 扩展 committed linear state。
    linear_cache_store = _linear_cache_store_for_batch(committed_state.linear_cache_store, batch_size=batch_size)
    # adapter 使用 committed_state 作为 base prefix，并使用新 working blocks 接收 suffix。
    adapter = QwenContinuousCacheAdapter(
      layer_types=tuple(layer_types),
      full_kv_pool=committed_state.full_kv_pool,
      linear_cache_store=linear_cache_store,
      full_kv_block_table=working_blocks,
      base_full_kv_block_table=committed_state.full_kv_block_table,
      base_full_kv_token_count=committed_state.context_token_count,
    )
  except BaseException:
    # working blocks 属于持久 pool；后续对象构造失败时必须全部归还，不能污染下一 step 容量。
    allocated = tuple(block for table in _normalize_full_kv_working_tables(working_blocks) for block in table)
    committed_state.full_kv_pool.release(allocated)
    raise
  # 返回新一轮 forward 可使用的 adapter/build result。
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
  # batch_size 必须为正。
  if batch_size <= 0:
    # 空 batch 不可展开 linear cache。
    raise ValueError("batch_size must be positive")
  # 若 store 已经是目标 batch_size，直接复用。
  if store.spec.batch_size == batch_size:
    # 返回同一对象，避免不必要复制。
    return store
  # 只有 batch=1 的 committed base state 可以扩展到多样本 batch。
  if store.spec.batch_size != 1:
    # 多样本 state 无法确定哪一行才是共享 base。
    raise ValueError(
      "linear cache base state can only be expanded from batch size 1: "
      f"source_batch={store.spec.batch_size} target_batch={batch_size}"
    )
  # expanded 是目标 batch_size 的新 linear cache store。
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
  # copy_ 可直接读取 expand 的零分配广播 view，避免先构造一份 [L, B, C, K] 临时副本。
  expanded.conv_states.copy_(store.conv_states[:, :1].expand(-1, batch_size, -1, -1))
  # recurrent state 同样直接从广播 view 写入目标 store，避免峰值显存额外增加一份完整状态。
  expanded.recurrent_states.copy_(
    store.recurrent_states[:, :1].expand(-1, batch_size, -1, -1, -1)
  )
  # 返回 batch 展开后的 store。
  return expanded


def _adapter_full_attention_suffix_token_count(adapter: QwenContinuousCacheAdapter) -> int:
  # counts 收集所有 full attention 层的当前 suffix token 数。
  counts = tuple(layer.full_kv_token_count for layer in adapter.layers if layer.layer_type == "full_attention")
  # 不同 full attention 层应一致；这里取 max 作为保守边界。
  return max(counts, default=0)


def _single_sample_linear_cache_store(
  store: QwenLinearAttentionCacheStore,
  sample_index: int,
) -> QwenLinearAttentionCacheStore:
  # sample_index 必须落入 store batch 范围。
  if sample_index < 0 or sample_index >= store.spec.batch_size:
    # 指出合法闭区间。
    raise ValueError(f"sample_index must be in [0, {store.spec.batch_size - 1}]")
  # selected 是 batch_size=1 的新 linear cache store。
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
  # 复制指定样本 conv state，形状 [L, 1, C, K]。
  selected.conv_states.copy_(store.conv_states[:, sample_index : sample_index + 1])
  # 复制指定样本 recurrent state，形状 [L, 1, H_v, D_k, D_v]。
  selected.recurrent_states.copy_(store.recurrent_states[:, sample_index : sample_index + 1])
  # 返回只包含单样本状态的 store。
  return selected


def _validate_boundary_linear_cache_store(
  reference: QwenLinearAttentionCacheStore,
  boundary: QwenLinearAttentionCacheStore,
) -> None:
  # boundary store 必须是单样本 committed boundary。
  if boundary.spec.batch_size != 1:
    # 多样本 boundary 无法作为一个 base_state。
    raise ValueError("boundary_linear_cache_store must have batch_size=1")
  # 这些规格字段必须与 reference 一致。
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
    # 逐字段比较 boundary 和 reference 规格。
    if getattr(boundary.spec, attr) != getattr(reference.spec, attr):
      # 任一字段不一致都会导致后续 Qwen 层状态形状错误。
      raise ValueError(f"boundary_linear_cache_store {attr} does not match reference")


def apply_detached_replay_commit_to_base_state(
  *,
  base_state: BaseKVState,
  update: CommitStateUpdate,
  state_id: str,
  full_kv_block_table: tuple[int, ...],
  linear_state_ref: str | None,
) -> BaseKVState:
  # 校验旧 base_state。
  base_state.validate()
  # 校验 commit update 来源和长度。
  update.validate()
  # update 必须作用在当前 base_state 上。
  if update.base_state_id != base_state.state_id:
    # 防止把别的轨迹 commit 到当前轨迹。
    raise ValueError("commit update base_state_id does not match base_state")
  # 新 state_id 不能为空。
  if not state_id:
    # base_state 需要稳定 id 供下一轮 batch 引用。
    raise ValueError("state_id cannot be empty")
  # 返回新的 base_state 元数据，full/linear 实体引用由调用方保存。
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
  # 先校验共享 base_state。
  base_state.validate()
  # 至少要有一个样本 suffix。
  if not suffix_token_counts:
    # 空 suffix 列表无法构造 batch。
    raise ValueError("suffix_token_counts cannot be empty")
  # 最大上下文必须为正。
  if max_context_tokens <= 0:
    # 非正上下文无法容纳样本。
    raise ValueError("max_context_tokens must be positive")
  # KV block size 必须为正。
  if kv_block_size_tokens <= 0:
    # 非正 block size 无法计算 block_count。
    raise ValueError("kv_block_size_tokens must be positive")
  # first_working_block_id 不能为负。
  if first_working_block_id < 0:
    # 负 block id 不能索引 KV pool。
    raise ValueError("first_working_block_id cannot be negative")
  # samples 累积每个样本的 continuous batch 计划。
  samples: list[ContinuousBatchSamplePlan] = []
  # next_block_id 是下一个可分配 working block id。
  next_block_id = first_working_block_id
  # 每个 suffix_len 对应一个 batch 样本。
  for index, suffix_len in enumerate(suffix_token_counts):
    # suffix_len 必须为正。
    if suffix_len <= 0:
      # 空 suffix 没有训练意义。
      raise ValueError("suffix_token_counts must be positive")
    # base prefix + suffix 不能超过最大上下文。
    if base_state.context_token_count + suffix_len > max_context_tokens:
      # 超限会导致位置/KV/cache 越界。
      raise ValueError(
        "sample exceeds max_context_tokens: "
        f"prefix={base_state.context_token_count} suffix={suffix_len} max={max_context_tokens}"
      )
    # block_count 是该 suffix 需要的 KV block 数。
    block_count = ceil(suffix_len / kv_block_size_tokens)
    # blocks 是该样本私有 working block ids。
    blocks = tuple(range(next_block_id, next_block_id + block_count))
    # 更新下一个可用 block id，确保不同样本不重叠。
    next_block_id += block_count
    # loss_indices 表示 suffix 内哪些 token 参与 loss，默认全部监督。
    loss_indices = tuple(range(suffix_len)) if supervise_all_suffix_tokens else ()
    # 添加当前样本 plan。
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
  # 汇总 batch plan。
  plan = ContinuousBatchPlan(
    base_state=base_state,
    samples=tuple(samples),
    max_context_tokens=max_context_tokens,
    kv_block_size_tokens=kv_block_size_tokens,
  )
  # 最终统一校验所有样本共享 base 和 working blocks 不重叠。
  plan.validate()
  # 返回可供训练循环使用的 batch plan。
  return plan


def build_commit_state_update(
  *,
  base_state: BaseKVState,
  committed_token_count: int,
  source: CommitStateSource,
  max_context_tokens: int,
) -> CommitStateUpdate:
  # 校验旧 base_state。
  base_state.validate()
  # max_context_tokens 必须为正。
  if max_context_tokens <= 0:
    # 非正上下文无法计算提交后长度。
    raise ValueError("max_context_tokens must be positive")
  # next_context_count 是提交后的上下文长度，超过最大上下文时按上限截断。
  next_context_count = min(max_context_tokens, base_state.context_token_count + committed_token_count)
  # update 记录本次 detached replay commit 的长度和下一轮位置起点。
  update = CommitStateUpdate(
    base_state_id=base_state.state_id,
    source=source,
    committed_token_count=committed_token_count,
    context_token_count_after_commit=next_context_count,
    position_base=next_context_count,
  )
  # 校验 source 必须是 DETACHED_REPLAY，且长度关系正确。
  update.validate()
  # 返回 commit update 元数据。
  return update


def _shape_numel(shape: tuple[int, ...]) -> int:
  # numel 从 1 开始累计。
  numel = 1
  # 逐个维度相乘。
  for dim in shape:
    # 累乘当前维度。
    numel *= dim
  # 返回 shape 的总元素数。
  return numel
