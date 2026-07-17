import pytest
import torch
from types import SimpleNamespace

from guipilot.training import (
  BaseKVState,
  CommitStateSource,
  FullAttentionKVBlockPool,
  FullAttentionKVCacheSpec,
  LinearAttentionStateSpec,
  LinearAttentionStateStore,
  QwenContinuousCacheAdapter,
  QwenLinearAttentionCacheSpec,
  QwenLinearAttentionCacheStore,
  apply_detached_replay_commit_to_base_state,
  build_commit_state_update,
  build_continuous_batch_plan,
  build_qwen_continuous_cache_adapter,
  build_qwen_continuous_cache_adapter_from_committed_state,
  commit_qwen_cache_adapter_sample_working_state,
  commit_qwen_cache_adapter_working_state,
)


def test_continuous_batch_plan_uses_shared_base_and_private_suffix_blocks():
  base = BaseKVState(
    state_id="base-0",
    context_token_count=100,
    full_kv_block_table=(0, 1, 2),
    linear_state_ref="linear-state-0",
  )

  plan = build_continuous_batch_plan(
    base_state=base,
    suffix_token_counts=(8, 12, 4),
    max_context_tokens=128,
    kv_block_size_tokens=4,
    first_working_block_id=10,
  )

  assert plan.sample_prefix_lens == (100, 100, 100)
  assert plan.sample_suffix_lens == (8, 12, 4)
  assert plan.sample_positions == (
    tuple(range(100, 108)),
    tuple(range(100, 112)),
    tuple(range(100, 104)),
  )
  assert plan.full_kv_working_block_table == ((10, 11), (12, 13, 14), (15,))
  assert [sample.base_state_id for sample in plan.samples] == ["base-0", "base-0", "base-0"]


def test_full_attention_kv_pool_rolls_back_allocator_when_block_clear_fails(monkeypatch):
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  original_index_fill = torch.Tensor.index_fill_

  def fail_pool_clear(tensor, dim, index, value):
    if tensor.data_ptr() == pool.keys.data_ptr():
      raise RuntimeError("clear failed")
    return original_index_fill(tensor, dim, index, value)

  monkeypatch.setattr(torch.Tensor, "index_fill_", fail_pool_clear)

  with pytest.raises(RuntimeError, match="clear failed"):
    pool.allocate(1)

  assert pool.free_block_count == 2
  assert pool.allocated_block_count == 0


def test_continuous_batch_plan_rejects_cross_sample_working_block_overlap():
  base = BaseKVState(state_id="base-0", context_token_count=2)
  plan = build_continuous_batch_plan(
    base_state=base,
    suffix_token_counts=(2, 2),
    max_context_tokens=8,
    kv_block_size_tokens=2,
  )
  bad_sample = plan.samples[1].__class__(
    sample_id="bad",
    base_state_id="base-0",
    sample_prefix_len=2,
    sample_suffix_len=2,
    sample_positions=(2, 3),
    full_kv_working_block_table=plan.samples[0].full_kv_working_block_table,
    loss_token_indices=(0, 1),
  )
  bad_plan = plan.__class__(
    base_state=base,
    samples=(plan.samples[0], bad_sample),
    max_context_tokens=8,
    kv_block_size_tokens=2,
  )

  with pytest.raises(ValueError, match="must not share private working KV blocks"):
    bad_plan.validate()


def test_continuous_batch_plan_rejects_suffix_over_context_limit():
  base = BaseKVState(state_id="base-0", context_token_count=7)

  with pytest.raises(ValueError, match="exceeds max_context_tokens"):
    build_continuous_batch_plan(
      base_state=base,
      suffix_token_counts=(2,),
      max_context_tokens=8,
      kv_block_size_tokens=4,
    )


def test_commit_state_update_requires_detached_replay_source():
  base = BaseKVState(state_id="base-0", context_token_count=100)

  update = build_commit_state_update(
    base_state=base,
    committed_token_count=12,
    source=CommitStateSource.DETACHED_REPLAY,
    max_context_tokens=128,
  )

  assert update.base_state_id == "base-0"
  assert update.context_token_count_after_commit == 112
  assert update.position_base == 112

  with pytest.raises(RuntimeError, match="detached replay"):
    build_commit_state_update(
      base_state=base,
      committed_token_count=12,
      source=CommitStateSource.WORKING_BATCH,
      max_context_tokens=128,
    )

  with pytest.raises(RuntimeError, match="detached replay"):
    build_commit_state_update(
      base_state=base,
      committed_token_count=12,
      source=CommitStateSource.QWEN_NATIVE_FRAME,
      max_context_tokens=128,
    )


def test_commit_state_update_clamps_context_count_at_max_context():
  base = BaseKVState(state_id="base-0", context_token_count=120)

  update = build_commit_state_update(
    base_state=base,
    committed_token_count=20,
    source=CommitStateSource.DETACHED_REPLAY,
    max_context_tokens=128,
  )

  assert update.context_token_count_after_commit == 128
  assert update.position_base == 128


def test_apply_detached_replay_commit_to_base_state_updates_committed_context_refs():
  base = BaseKVState(
    state_id="base-0",
    context_token_count=12,
    full_kv_block_table=(0, 1),
    linear_state_ref="linear-0",
  )
  update = build_commit_state_update(
    base_state=base,
    committed_token_count=5,
    source=CommitStateSource.DETACHED_REPLAY,
    max_context_tokens=32,
  )

  committed = apply_detached_replay_commit_to_base_state(
    base_state=base,
    update=update,
    state_id="base-1",
    full_kv_block_table=(2, 3, 4),
    linear_state_ref="linear-1",
  )

  assert committed == BaseKVState(
    state_id="base-1",
    context_token_count=17,
    full_kv_block_table=(2, 3, 4),
    linear_state_ref="linear-1",
  )


def test_apply_detached_replay_commit_to_base_state_rejects_wrong_base_state():
  base = BaseKVState(state_id="base-0", context_token_count=12)
  other = BaseKVState(state_id="base-other", context_token_count=12)
  update = build_commit_state_update(
    base_state=base,
    committed_token_count=5,
    source=CommitStateSource.DETACHED_REPLAY,
    max_context_tokens=32,
  )

  with pytest.raises(ValueError, match="does not match"):
    apply_detached_replay_commit_to_base_state(
      base_state=other,
      update=update,
      state_id="base-1",
      full_kv_block_table=(2,),
      linear_state_ref=None,
    )


def test_full_attention_kv_block_pool_allocates_private_blocks_and_views():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=2,
      block_count=4,
      block_size_tokens=3,
      kv_heads=2,
      head_dim=5,
      dtype=torch.float32,
      device="cpu",
    )
  )

  blocks = pool.allocate(2)
  key, value = pool.layer_block_view(layer_index=1, block_id=blocks[0])

  assert blocks == (0, 1)
  assert pool.allocated_block_count == 2
  assert pool.free_block_count == 2
  assert tuple(key.shape) == (3, 2, 5)
  assert tuple(value.shape) == (3, 2, 5)

  key.fill_(3.0)
  assert torch.equal(pool.keys[1, blocks[0]], torch.full((3, 2, 5), 3.0))
  pool.validate_block_table(blocks)
  pool.release(blocks)

  assert pool.allocated_block_count == 0
  assert pool.free_block_count == 4


def test_full_attention_working_block_can_skip_redundant_clear_before_write():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=1,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  pool.keys.fill_(7.0)
  pool.values.fill_(8.0)

  blocks = pool.allocate(1, zero_initialize=False)

  assert torch.equal(pool.keys[0, 0], torch.full((2, 1, 2), 7.0))
  assert torch.equal(pool.values[0, 0], torch.full((2, 1, 2), 8.0))

  pool.write_sequence(
    layer_index=0,
    block_table=blocks,
    key_states=torch.ones((1, 1, 2)),
    value_states=torch.full((1, 1, 2), 2.0),
  )

  assert torch.equal(pool.keys[0, 0, 0], torch.ones((1, 2)))
  assert torch.equal(pool.values[0, 0, 0], torch.full((1, 2), 2.0))
  assert torch.equal(pool.keys[0, 0, 1], torch.zeros((1, 2)))
  assert torch.equal(pool.values[0, 0, 1], torch.zeros((1, 2)))


def test_full_attention_kv_block_pool_writes_sequence_through_sample_working_blocks():
  base = BaseKVState(state_id="base-0", context_token_count=4)
  plan = build_continuous_batch_plan(
    base_state=base,
    suffix_token_counts=(5,),
    max_context_tokens=16,
    kv_block_size_tokens=2,
  )
  sample = plan.samples[0]
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=4,
      block_size_tokens=2,
      kv_heads=2,
      head_dim=3,
      dtype=torch.float32,
      device="cpu",
    )
  )
  allocated = pool.allocate(3)
  key_states = torch.arange(5 * 2 * 3, dtype=torch.float32).view(5, 2, 3)
  value_states = key_states + 100

  assert allocated == sample.full_kv_working_block_table

  pool.write_sequence(
    layer_index=0,
    block_table=sample.full_kv_working_block_table,
    key_states=key_states,
    value_states=value_states,
  )
  keys, values = pool.read_sequence(
    layer_index=0,
    block_table=sample.full_kv_working_block_table,
    token_count=5,
  )

  assert torch.equal(keys, key_states)
  assert torch.equal(values, value_states)
  assert torch.equal(pool.keys[0, sample.full_kv_working_block_table[-1], 1], torch.zeros((2, 3)))


def test_full_attention_kv_block_pool_writes_noncontiguous_token_major_views():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=3,
      kv_heads=2,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(2)
  head_major_keys = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
  head_major_values = head_major_keys + 100
  key_states = head_major_keys.permute(1, 0, 2)
  value_states = head_major_values.permute(1, 0, 2)

  assert not key_states.is_contiguous()
  assert not value_states.is_contiguous()

  pool.write_sequence(
    layer_index=0,
    block_table=blocks,
    key_states=key_states,
    value_states=value_states,
  )
  stored_keys, stored_values = pool.read_sequence(
    layer_index=0,
    block_table=blocks,
    token_count=5,
  )

  assert torch.equal(stored_keys, key_states)
  assert torch.equal(stored_values, value_states)


def test_full_attention_kv_block_pool_reads_contiguous_blocks_without_prefix_copy():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=4,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(2)
  key_states = torch.arange(16, dtype=torch.float32).reshape(8, 1, 2)
  value_states = key_states + 100
  pool.write_sequence(
    layer_index=0,
    block_table=blocks,
    key_states=key_states,
    value_states=value_states,
  )

  keys, values = pool.read_sequence(
    layer_index=0,
    block_table=blocks,
    token_offset=1,
    token_count=6,
  )

  assert torch.equal(keys, key_states[1:7])
  assert torch.equal(values, value_states[1:7])
  assert keys.data_ptr() == pool.keys[0, blocks[0], 1].data_ptr()
  assert values.data_ptr() == pool.values[0, blocks[0], 1].data_ptr()


def test_full_attention_kv_block_pool_writes_and_reads_sequence_at_offset():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=3,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(2)
  pool.write_sequence(
    layer_index=0,
    block_table=blocks,
    key_states=torch.full((6, 1, 2), -1.0),
    value_states=torch.full((6, 1, 2), -2.0),
  )
  key_states = torch.arange(3 * 1 * 2, dtype=torch.float32).view(3, 1, 2)
  value_states = key_states + 10

  pool.write_sequence_at(
    layer_index=0,
    block_table=blocks,
    token_offset=2,
    key_states=key_states,
    value_states=value_states,
  )
  keys, values = pool.read_sequence(layer_index=0, block_table=blocks, token_offset=2, token_count=3)
  prefix_keys, prefix_values = pool.read_sequence(layer_index=0, block_table=blocks, token_count=2)

  assert torch.equal(keys, key_states)
  assert torch.equal(values, value_states)
  assert torch.equal(prefix_keys, torch.full((2, 1, 2), -1.0))
  assert torch.equal(prefix_values, torch.full((2, 1, 2), -2.0))


def test_full_attention_kv_block_pool_rejects_unallocated_blocks():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=1,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )

  with pytest.raises(RuntimeError, match="not allocated"):
    pool.layer_block_view(layer_index=0, block_id=0)
  with pytest.raises(RuntimeError, match="exhausted"):
    pool.allocate(2)


def test_full_attention_kv_block_pool_rejects_duplicate_ids_without_partial_release():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(2)

  with pytest.raises(ValueError, match="duplicate"):
    pool.release((blocks[0], blocks[0]))
  with pytest.raises(ValueError, match="duplicate"):
    pool.validate_block_table((blocks[0], blocks[0]))

  assert pool.allocated_block_count == 2
  assert pool.free_block_count == 0
  pool.release(blocks)


def test_full_attention_kv_block_pool_rejects_sequence_over_block_capacity():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=1,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(1)

  with pytest.raises(RuntimeError, match="write exceeds"):
    pool.write_sequence(
      layer_index=0,
      block_table=blocks,
      key_states=torch.zeros((3, 1, 2)),
      value_states=torch.zeros((3, 1, 2)),
    )


def test_linear_attention_state_store_exposes_per_layer_state_views():
  store = LinearAttentionStateStore(
    LinearAttentionStateSpec(
      layer_count=3,
      state_shape=(2, 4),
      dtype=torch.float32,
      device="cpu",
    )
  )

  state = store.state_view(1)
  state.fill_(7.0)

  assert torch.equal(store.states[1], torch.full((2, 4), 7.0))
  store.zero_layer(1)
  assert torch.equal(store.states[1], torch.zeros((2, 4)))
  with pytest.raises(ValueError, match="layer_index"):
    store.state_view(3)


def test_qwen_linear_attention_cache_store_owns_conv_and_recurrent_states():
  store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=2,
      batch_size=1,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.bfloat16,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )

  conv = store.conv_state_view(1)
  recurrent = store.recurrent_state_view(1)
  conv.fill_(2.0)
  recurrent.fill_(4.0)

  assert tuple(store.conv_states.shape) == (2, 1, 6, 4)
  assert tuple(store.recurrent_states.shape) == (2, 1, 3, 5, 7)
  assert store.spec.conv_state_bytes == 2 * 1 * 6 * 4 * 2
  assert store.spec.recurrent_state_bytes == 2 * 1 * 3 * 5 * 7 * 4
  assert torch.equal(store.conv_states[1], torch.full((1, 6, 4), 2.0, dtype=torch.bfloat16))
  assert torch.equal(store.recurrent_states[1], torch.full((1, 3, 5, 7), 4.0))
  store.zero_layer(1)
  assert torch.equal(store.conv_states[1], torch.zeros((1, 6, 4), dtype=torch.bfloat16))
  assert torch.equal(store.recurrent_states[1], torch.zeros((1, 3, 5, 7)))


def test_qwen_continuous_cache_adapter_writes_full_attention_blocks():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=2,
      block_size_tokens=3,
      kv_heads=2,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(2)
  linear_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      device="cpu",
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=("full_attention",),
    full_kv_pool=pool,
    linear_cache_store=linear_store,
    full_kv_block_table=blocks,
  )
  key_states = torch.arange(1 * 2 * 5 * 4, dtype=torch.float32).view(1, 2, 5, 4)
  value_states = key_states + 100

  keys, values = adapter.update(key_states, value_states, layer_idx=0)

  assert len(adapter) == 1
  assert adapter.get_seq_length(0) == 0
  assert adapter.get_mask_sizes(query_length=5, layer_idx=0) == (5, 0)
  assert torch.equal(keys, key_states)
  assert torch.equal(values, value_states)
  cached_keys, cached_values = pool.read_sequence(layer_index=0, block_table=blocks, token_count=5)
  assert torch.equal(cached_keys, key_states[0].permute(1, 0, 2))
  assert torch.equal(cached_values, value_states[0].permute(1, 0, 2))


def test_qwen_continuous_cache_adapter_returns_prefix_plus_current_full_attention():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=4,
      block_size_tokens=2,
      kv_heads=2,
      head_dim=3,
      dtype=torch.float32,
      device="cpu",
    )
  )
  base_blocks = pool.allocate(2)
  working_blocks = pool.allocate(1)
  base_keys = torch.arange(3 * 2 * 3, dtype=torch.float32).view(3, 2, 3)
  base_values = base_keys + 100
  pool.write_sequence(
    layer_index=0,
    block_table=base_blocks,
    key_states=base_keys,
    value_states=base_values,
  )
  linear_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      device="cpu",
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=("full_attention",),
    full_kv_pool=pool,
    linear_cache_store=linear_store,
    full_kv_block_table=working_blocks,
    base_full_kv_block_table=base_blocks,
    base_full_kv_token_count=3,
  )
  current_keys = torch.arange(1 * 2 * 2 * 3, dtype=torch.float32).view(1, 2, 2, 3) + 1000
  current_values = current_keys + 100

  keys, values = adapter.update(current_keys, current_values, layer_idx=0)

  expected_keys = torch.cat((base_keys, current_keys[0].permute(1, 0, 2)), dim=0).permute(1, 0, 2).unsqueeze(0)
  expected_values = torch.cat((base_values, current_values[0].permute(1, 0, 2)), dim=0).permute(1, 0, 2).unsqueeze(0)
  assert adapter.get_seq_length(0) == 3
  assert adapter.get_mask_sizes(query_length=2, layer_idx=0) == (5, 0)
  assert torch.equal(keys, expected_keys)
  assert torch.equal(values, expected_values)


def test_qwen_continuous_cache_adapter_updates_linear_attention_states():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=1,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(1)
  linear_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.bfloat16,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=("linear_attention", "full_attention"),
    full_kv_pool=pool,
    linear_cache_store=linear_store,
    full_kv_block_table=blocks,
  )
  conv_state = torch.full((1, 6, 4), 2.0, dtype=torch.bfloat16)
  recurrent_state = torch.full((1, 3, 5, 7), 4.0)

  assert adapter.has_previous_state(0) is False
  returned_conv = adapter.update_conv_state(conv_state, layer_idx=0)
  returned_recurrent = adapter.update_recurrent_state(recurrent_state, layer_idx=0)

  assert adapter.has_previous_state(0) is True
  assert adapter.has_previous_state() is True
  assert torch.equal(returned_conv, conv_state)
  assert torch.equal(returned_recurrent, recurrent_state)
  assert torch.equal(adapter.layers[0].conv_states, conv_state)
  assert torch.equal(adapter.layers[0].recurrent_states, recurrent_state)


def test_qwen_continuous_cache_adapter_snapshots_and_restores_linear_states():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=1,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=4,
      dtype=torch.float32,
      device="cpu",
    )
  )
  blocks = pool.allocate(1)
  linear_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.bfloat16,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=("linear_attention",),
    full_kv_pool=pool,
    linear_cache_store=linear_store,
    full_kv_block_table=blocks,
    base_full_kv_token_count=3,
  )
  snapshot = adapter.snapshot_layers((0,))
  conv_data_ptr_before_restore = linear_store.conv_states.data_ptr()
  recurrent_data_ptr_before_restore = linear_store.recurrent_states.data_ptr()
  adapter.update_conv_state(torch.full((1, 6, 4), 5.0, dtype=torch.bfloat16), layer_idx=0)
  adapter.update_recurrent_state(torch.full((1, 3, 5, 7), 6.0), layer_idx=0)
  adapter.layers[0].has_previous_state = False

  adapter.restore_layers(snapshot)

  assert linear_store.conv_states.data_ptr() == conv_data_ptr_before_restore
  assert linear_store.recurrent_states.data_ptr() == recurrent_data_ptr_before_restore
  assert adapter.has_previous_state(0) is True
  assert torch.equal(adapter.layers[0].conv_states, torch.zeros((1, 6, 4), dtype=torch.bfloat16))
  assert torch.equal(adapter.layers[0].recurrent_states, torch.zeros((1, 3, 5, 7)))


def test_build_qwen_continuous_cache_adapter_from_text_config():
  text_config = SimpleNamespace(
    layer_types=("linear_attention", "full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )

  result = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=5,
    kv_block_size_tokens=2,
    batch_size=1,
    base_full_kv_token_count=3,
    device="cpu",
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.bfloat16,
    linear_recurrent_dtype=torch.float32,
  )

  assert result.full_kv_pool.spec.layer_count == 1
  assert result.full_kv_pool.spec.block_count == 5
  assert result.base_full_kv_block_table == (0, 1)
  assert result.full_kv_working_block_table == (2, 3, 4)
  assert result.linear_cache_store.spec.layer_count == 2
  assert result.linear_cache_store.spec.conv_dim == 2 * (2 * 5) + (3 * 7)
  assert result.adapter.get_seq_length(1) == 3
  assert result.adapter.has_previous_state(0) is True
  assert result.adapter.has_previous_state(2) is True


def test_committed_cache_state_reuses_replay_working_blocks_as_next_base():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  replay = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=3,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    full_kv_dtype=torch.float32,
    additional_full_kv_blocks=2,
  )
  base_keys = torch.arange(3 * 2 * 3, dtype=torch.float32).view(3, 2, 3)
  base_values = base_keys + 100
  replay.full_kv_pool.write_sequence(
    layer_index=0,
    block_table=replay.full_kv_working_block_table,
    key_states=base_keys,
    value_states=base_values,
  )

  committed = commit_qwen_cache_adapter_working_state(
    build_result=replay,
    state_id="base-1",
    context_token_count=3,
  )
  next_build = build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=committed,
    layer_types=text_config.layer_types,
    suffix_token_count=2,
  )
  current_keys = torch.arange(1 * 2 * 2 * 3, dtype=torch.float32).view(1, 2, 2, 3) + 1000
  current_values = current_keys + 100

  keys, values = next_build.adapter.update(current_keys, current_values, layer_idx=0)

  expected_keys = torch.cat((base_keys, current_keys[0].permute(1, 0, 2)), dim=0).permute(1, 0, 2).unsqueeze(0)
  expected_values = torch.cat((base_values, current_values[0].permute(1, 0, 2)), dim=0).permute(1, 0, 2).unsqueeze(0)
  assert committed.state_id == "base-1"
  assert committed.context_token_count == 3
  assert committed.full_kv_block_table == replay.full_kv_working_block_table
  assert next_build.base_full_kv_block_table == replay.full_kv_working_block_table
  assert next_build.full_kv_working_block_table == (2,)
  assert next_build.adapter.get_seq_length(0) == 3
  assert torch.equal(keys, expected_keys)
  assert torch.equal(values, expected_values)


def test_committed_cache_state_expands_linear_base_state_for_multi_sample_suffix():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  replay = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=3,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    full_kv_dtype=torch.float32,
    additional_full_kv_blocks=4,
  )
  replay.linear_cache_store.conv_states[0, 0].fill_(2.0)
  replay.linear_cache_store.recurrent_states[0, 0].fill_(4.0)

  committed = commit_qwen_cache_adapter_working_state(
    build_result=replay,
    state_id="base-1",
    context_token_count=3,
  )
  next_build = build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=committed,
    layer_types=text_config.layer_types,
    suffix_token_count=2,
    batch_size=2,
  )

  assert next_build.full_kv_working_block_table == ((2,), (3,))
  assert next_build.linear_cache_store.spec.batch_size == 2
  assert torch.equal(next_build.linear_cache_store.conv_states[0, 0], replay.linear_cache_store.conv_states[0, 0])
  assert torch.equal(next_build.linear_cache_store.conv_states[0, 1], replay.linear_cache_store.conv_states[0, 0])
  assert torch.equal(next_build.linear_cache_store.recurrent_states[0, 0], replay.linear_cache_store.recurrent_states[0, 0])
  assert torch.equal(next_build.linear_cache_store.recurrent_states[0, 1], replay.linear_cache_store.recurrent_states[0, 0])


def test_commit_qwen_cache_adapter_sample_working_state_selects_one_sample():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  build = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=3,
    kv_block_size_tokens=2,
    batch_size=2,
    base_full_kv_token_count=2,
    device="cpu",
    full_kv_dtype=torch.float32,
  )
  key_states = torch.arange(2 * 2 * 3 * 3, dtype=torch.float32).view(2, 2, 3, 3)
  build.adapter.update(key_states, key_states + 100, layer_idx=0)
  build.linear_cache_store.conv_states[0, 0].fill_(1.0)
  build.linear_cache_store.conv_states[0, 1].fill_(2.0)
  build.linear_cache_store.recurrent_states[0, 0].fill_(3.0)
  build.linear_cache_store.recurrent_states[0, 1].fill_(4.0)

  committed = commit_qwen_cache_adapter_sample_working_state(
    build_result=build,
    state_id="sample-1",
    sample_index=1,
    context_token_count=5,
  )

  assert committed.context_token_count == 5
  assert committed.full_kv_block_table == (0, 3, 4)
  assert committed.linear_cache_store.spec.batch_size == 1
  assert torch.equal(
    committed.linear_cache_store.conv_states[0, 0],
    torch.full_like(committed.linear_cache_store.conv_states[0, 0], 2.0),
  )
  assert torch.equal(
    committed.linear_cache_store.recurrent_states[0, 0],
    torch.full_like(committed.linear_cache_store.recurrent_states[0, 0], 4.0),
  )


def test_commit_qwen_cache_adapter_sample_working_state_packs_into_base_tail_block():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=1,
    head_dim=2,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  build = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=2,
    kv_block_size_tokens=8,
    batch_size=2,
    base_full_kv_token_count=6,
    device="cpu",
    full_kv_dtype=torch.float32,
  )
  key_states = torch.arange(2 * 1 * 2 * 2, dtype=torch.float32).view(2, 1, 2, 2)
  value_states = key_states + 100
  build.adapter.update(key_states, value_states, layer_idx=0)

  committed = commit_qwen_cache_adapter_sample_working_state(
    build_result=build,
    state_id="packed-tail",
    sample_index=1,
    context_token_count=8,
  )

  assert committed.context_token_count == 8
  assert committed.full_kv_block_table == (0,)
  committed_keys, committed_values = committed.full_kv_pool.read_sequence(
    layer_index=0,
    block_table=committed.full_kv_block_table,
    token_offset=6,
    token_count=2,
  )
  assert torch.equal(committed_keys, key_states[1].permute(1, 0, 2))
  assert torch.equal(committed_values, value_states[1].permute(1, 0, 2))


def test_commit_qwen_cache_adapter_sample_working_state_requires_boundary_for_partial_suffix():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  build = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=4,
    kv_block_size_tokens=2,
    batch_size=2,
    base_full_kv_token_count=2,
    device="cpu",
    full_kv_dtype=torch.float32,
  )
  key_states = torch.arange(2 * 2 * 4 * 3, dtype=torch.float32).view(2, 2, 4, 3)
  build.adapter.update(key_states, key_states + 100, layer_idx=0)
  boundary_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=2 * (2 * 5) + (3 * 7),
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.bfloat16,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )
  boundary_store.conv_states[0, 0].fill_(7.0)
  boundary_store.recurrent_states[0, 0].fill_(8.0)

  with pytest.raises(ValueError, match="partial sample commit requires boundary_linear_cache_store"):
    commit_qwen_cache_adapter_sample_working_state(
      build_result=build,
      state_id="partial",
      sample_index=1,
      context_token_count=4,
    )

  committed = commit_qwen_cache_adapter_sample_working_state(
    build_result=build,
    state_id="partial",
    sample_index=1,
    context_token_count=4,
    boundary_linear_cache_store=boundary_store,
  )

  assert committed.context_token_count == 4
  assert committed.full_kv_block_table == (0, 3)
  assert torch.equal(
    committed.linear_cache_store.conv_states[0, 0],
    torch.full_like(committed.linear_cache_store.conv_states[0, 0], 7.0),
  )
  assert torch.equal(
    committed.linear_cache_store.recurrent_states[0, 0],
    torch.full_like(committed.linear_cache_store.recurrent_states[0, 0], 8.0),
  )


def test_commit_qwen_cache_adapter_sample_working_state_can_truncate_working_blocks():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  build = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=5,
    kv_block_size_tokens=2,
    batch_size=2,
    base_full_kv_token_count=2,
    device="cpu",
    full_kv_dtype=torch.float32,
  )
  key_states = torch.arange(2 * 2 * 5 * 3, dtype=torch.float32).view(2, 2, 5, 3)
  build.adapter.update(key_states, key_states + 100, layer_idx=0)
  boundary_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=2 * (2 * 5) + (3 * 7),
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.bfloat16,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )

  committed = commit_qwen_cache_adapter_sample_working_state(
    build_result=build,
    state_id="partial-truncated",
    sample_index=1,
    context_token_count=4,
    boundary_linear_cache_store=boundary_store,
    committed_working_block_count=1,
  )

  assert committed.context_token_count == 4
  assert committed.full_kv_block_table == (0, 4)


def test_qwen_continuous_cache_adapter_supports_multi_sample_full_attention_working_blocks():
  pool = FullAttentionKVBlockPool(
    FullAttentionKVCacheSpec(
      layer_count=1,
      block_count=4,
      block_size_tokens=2,
      kv_heads=1,
      head_dim=2,
      dtype=torch.float32,
      device="cpu",
    )
  )
  base_blocks = pool.allocate(1)
  first_blocks = pool.allocate(1)
  second_blocks = pool.allocate(1)
  base_keys = torch.tensor([[[1.0, 2.0]]])
  base_values = torch.tensor([[[3.0, 4.0]]])
  pool.write_sequence(
    layer_index=0,
    block_table=base_blocks,
    key_states=base_keys,
    value_states=base_values,
  )
  linear_store = QwenLinearAttentionCacheStore(
    QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=2,
      conv_dim=6,
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      device="cpu",
    )
  )
  adapter = QwenContinuousCacheAdapter(
    layer_types=("full_attention",),
    full_kv_pool=pool,
    linear_cache_store=linear_store,
    full_kv_block_table=(first_blocks, second_blocks),
    base_full_kv_block_table=base_blocks,
    base_full_kv_token_count=1,
  )
  key_states = torch.arange(2 * 1 * 2 * 2, dtype=torch.float32).view(2, 1, 2, 2) + 10
  value_states = key_states + 100

  keys, values = adapter.update(key_states, value_states, layer_idx=0)

  assert tuple(keys.shape) == (2, 1, 3, 2)
  assert tuple(values.shape) == (2, 1, 3, 2)
  assert torch.equal(keys[:, :, 0, :], base_keys.permute(1, 0, 2).expand(2, -1, -1))
  assert torch.equal(values[:, :, 0, :], base_values.permute(1, 0, 2).expand(2, -1, -1))
  assert torch.equal(keys[0, :, 1:, :], key_states[0])
  assert torch.equal(keys[1, :, 1:, :], key_states[1])
  first_cached, _ = pool.read_sequence(layer_index=0, block_table=first_blocks, token_count=2)
  second_cached, _ = pool.read_sequence(layer_index=0, block_table=second_blocks, token_count=2)
  assert torch.equal(first_cached, key_states[0].permute(1, 0, 2))
  assert torch.equal(second_cached, key_states[1].permute(1, 0, 2))


def test_build_qwen_continuous_cache_adapter_allocates_private_tables_for_batch():
  text_config = SimpleNamespace(
    layer_types=("full_attention", "linear_attention"),
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )

  result = build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=5,
    kv_block_size_tokens=2,
    batch_size=2,
    base_full_kv_token_count=3,
    device="cpu",
    full_kv_dtype=torch.float32,
  )

  assert result.base_full_kv_block_table == (0, 1)
  assert result.full_kv_working_block_table == ((2, 3, 4), (5, 6, 7))
  assert result.linear_cache_store.spec.batch_size == 2
