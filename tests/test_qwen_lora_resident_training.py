import pytest
import torch
from torch.nn import functional as F
from types import SimpleNamespace

import guipilot.training.qwen_lora_resident_training as training_mod
from guipilot.data import GuiTextPairBatch
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID, gui_token_id
from guipilot.training.metrics import load_training_metrics_jsonl
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import save_parameter_store_hf_folder
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.qwen_lora_resident_training import (
  CpuResidentOptimizer,
  _QwenTrainStepInternalResult,
  _layer_span_chunks,
  _local_layer_span_chunks,
  _masked_causal_lm_loss,
  _masked_causal_lm_loss_from_hidden,
  _prefetch_future_chunks,
  _pinned_transfer_buffer_account,
  prepare_resident_training,
  prepare_qwen_session_continuous_cache_training_batch,
  _run_qwen_checkpointed_chunks,
  run_qwen_detached_replay_to_cache,
  _run_qwen_no_grad_chunks,
  _run_qwen_window_layers,
  run_qwen_lora_resident_training_loop,
  train_qwen_lora_resident_schedule,
)


class StaticBatchCycler:
  def __init__(self, batch: GuiTextPairBatch | None = None) -> None:
    self.batch = batch or GuiTextPairBatch(
      input_ids=torch.tensor([[10, 11]], dtype=torch.long),
      labels=torch.tensor([[-100, 11]], dtype=torch.long),
      attention_mask=torch.ones((1, 2), dtype=torch.long),
      context_lengths=(1,),
      target_lengths=(1,),
      target_chunk_starts=(0,),
      continuous_prefix_lengths=(1,),
      current_context_suffix_lengths=(0,),
      continuous_suffix_lengths=(1,),
      continuous_prefix_history_lengths=(0,),
      continuous_suffix_history_lengths=(0,),
      continuous_safe_commit_lengths=(1,),
      continuous_safe_commit_history_lengths=(0,),
      continuous_segment_ids=(0,),
    )
    self.max_context_tokens = int(self.batch.input_ids.shape[1])
    self._cursor = 0

  @property
  def max_continuous_suffix_tokens(self) -> int:
    return int(self.batch.input_ids.shape[1])

  @property
  def max_batch_size(self) -> int:
    return int(self.batch.input_ids.shape[0])

  def supervised_token_count_for_next_batches(self, batch_count: int) -> int:
    per_batch = int((self.batch.labels[:, 1:] != IGNORE_INDEX).sum().item())
    return per_batch * int(batch_count)

  def batch_for_step(self) -> GuiTextPairBatch:
    self._cursor += 1
    return self.batch

  def next_batch_indices(self):
    return self._cursor, (0,)

  def build_batch_for_indices(self, indices, **kwargs):
    del indices, kwargs
    return self.batch

  def commit_batch_indices(self, raw_cursor, indices):
    del raw_cursor, indices
    self._cursor += 1

  def metrics_for_last_batch(self):
    return {}


def patch_fake_continuous_cache_prepare(monkeypatch, *, adapter=None, captured=None):
  fake_adapter = adapter or SimpleNamespace(get_seq_length=lambda layer_idx=0: 1)

  def fake_prepare(**kwargs):
    if captured is not None:
      captured.update(kwargs)
    batch = kwargs["batch"]
    return SimpleNamespace(
      replay=None,
      suffix_batch=batch,
      suffix_cache_build=SimpleNamespace(
        adapter=fake_adapter,
        full_kv_pool=SimpleNamespace(release=lambda blocks: None),
        full_kv_working_block_table=(),
      ),
      committed_prefix_state=SimpleNamespace(context_token_count=int(batch.continuous_prefix_lengths[0])),
      prefix_token_count=int(batch.continuous_prefix_lengths[0]),
      delta_token_count=0,
      prefix_reused=True,
      safe_commit_boundary=None,
    )

  monkeypatch.setattr(training_mod, "prepare_qwen_session_continuous_cache_training_batch", fake_prepare)


class TinyResidentTrainableModule(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.first = torch.nn.Parameter(torch.tensor([[1.0, -2.0]], dtype=torch.float32))
    self.second = torch.nn.Parameter(torch.tensor([[3.0, -4.0]], dtype=torch.float32))


def install_fake_schedule_runtime(monkeypatch):
  runtime = SimpleNamespace(
    closed=False,
    backbone_store=SimpleNamespace(name="runtime-backbone-store"),
    frozen_passthrough_store=SimpleNamespace(name="runtime-passthrough-store"),
    resident_parameters=SimpleNamespace(store=SimpleNamespace(name="runtime-resident-store")),
    resident_optimizer=SimpleNamespace(name="runtime-resident-optimizer"),
  )

  def close():
    runtime.closed = True

  runtime.close = close
  builds = []

  def fake_build_runtime(**kwargs):
    builds.append(kwargs)
    return runtime

  monkeypatch.setattr(training_mod, "build_qwen_lora_resident_training_runtime", fake_build_runtime)
  return runtime, builds


def build_fake_qwen_lora_runtime(
  *,
  model_path: str = "fake-model",
  device: torch.device | str = "cpu",
  dtype: torch.dtype = torch.float32,
  learning_rate: float = 1e-4,
  qat_routed_experts: bool = False,
  max_resident_parameter_bytes: int = 1024,
  gradient_accumulation_steps: int = 1,
):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    resident_bucket_slots=2,
    checkpoint_recompute_layers=1,
    gradient_accumulation_steps=gradient_accumulation_steps,
    layer_types=("linear_attention",) * 4,
  )
  return training_mod.build_qwen_lora_resident_training_runtime(
    model_path=model_path,
    requested_schedule=schedule,
    device=device,
    dtype=dtype,
    learning_rate=learning_rate,
    qat_routed_experts=qat_routed_experts,
    max_resident_parameter_bytes=max_resident_parameter_bytes,
    lora_rank=4,
  )


def patch_fake_backbone_loader(monkeypatch, master_store: CpuMasterParameterStore) -> None:
  def fake_load_frozen_backbone_store(*args, **kwargs):
    del args, kwargs
    layer_indices = tuple(
      sorted(
        {
          int(master_store.spec(name).layer_index)
          for name in master_store.names
          if master_store.spec(name).layer_index is not None
        }
      )
    )
    stats = SimpleNamespace(
      total_params=master_store.summary().total_params,
      tensor_count=len(master_store.names),
      layer_indices=layer_indices,
    )
    return master_store, None, stats

  monkeypatch.setattr(training_mod, "load_frozen_backbone_store_from_source", fake_load_frozen_backbone_store)


def test_frozen_backbone_loader_separates_uninstantiated_qwen_weights(tmp_path):
  # source 模拟原生 Qwen：decoder layer 参与本地 forward，MTP 权重只需要冻结透传。
  source = torch.nn.Module()
  source.qwen = torch.nn.Module()
  source.qwen.model = torch.nn.Module()
  source.qwen.model.language_model = torch.nn.Module()
  source.qwen.model.language_model.layers = torch.nn.ModuleList([
    torch.nn.Linear(2, 2, bias=False),
  ])
  source.qwen.mtp = torch.nn.Linear(2, 3, bias=False)
  with torch.no_grad():
    source.qwen.mtp.weight.copy_(torch.arange(6, dtype=torch.float32).view(3, 2))

  source_store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  save_parameter_store_hf_folder(
    tmp_path,
    source_store,
    name_mapping=training_mod.DEFAULT_QWEN_WEIGHT_NAME_MAPPING,
  )

  # target 是实际本地模型结构，不实例化原生 MTP 模块。
  target = torch.nn.Module()
  target.qwen = torch.nn.Module()
  target.qwen.model = torch.nn.Module()
  target.qwen.model.language_model = torch.nn.Module()
  target.qwen.model.language_model.layers = torch.nn.ModuleList([
    torch.nn.Linear(2, 2, bias=False),
  ])

  backbone_store, passthrough_store, stats = training_mod.load_frozen_backbone_store_from_source(
    training_model=target,
    model_path=tmp_path,
    dtype=torch.float32,
  )

  assert backbone_store.names == ("qwen.model.language_model.layers.0.weight",)
  assert passthrough_store is not None
  assert passthrough_store.names == ("qwen.mtp.weight",)
  assert torch.equal(passthrough_store.tensor("qwen.mtp.weight"), source.qwen.mtp.weight)
  assert stats.layer_indices == (0,)


def test_resident_optimizer_allocates_bucket_aligned_cpu_buffers():
  module = TinyResidentTrainableModule()
  store = CpuMasterParameterStore.from_model(
    module,
    dtype=torch.float32,
    names=("first", "second"),
  )
  optimizer = CpuResidentOptimizer(
    module,
    learning_rate=1e-3,
    resident_parameter_store=store,
  )

  bucket_index = optimizer.parameter_store.bucket_indices_for_names(optimizer.names)[0]
  gradient_storage = optimizer.gradient_bucket_storages[bucket_index]
  first_gradient = optimizer.gradient_buffers["first"]
  second_gradient = optimizer.gradient_buffers["second"]

  assert optimizer.cpu_optimizer._bucket_exp_avg_flat
  assert gradient_storage.is_contiguous()
  assert first_gradient.data_ptr() == gradient_storage.data_ptr()
  assert second_gradient.data_ptr() > gradient_storage.data_ptr()
  optimizer.cpu_optimizer.close()


def test_resident_optimizer_reuses_provided_cpu_master_store():
  root = torch.nn.Module()
  root.qwen = torch.nn.Module()
  root.qwen.lm_head = torch.nn.Linear(2, 2, bias=False)
  resident_modules = torch.nn.ModuleDict({"qwen_lm_head": root.qwen.lm_head})
  store = CpuMasterParameterStore.from_model(
    root,
    dtype=torch.float32,
    names=("qwen.lm_head.weight",),
  )

  optimizer = CpuResidentOptimizer(
    resident_modules,
    learning_rate=1e-3,
    resident_parameter_store=store,
  )

  assert optimizer.names == ("qwen.lm_head.weight",)
  assert optimizer.parameter_store.tensor("qwen.lm_head.weight").data_ptr() == store.tensor(
    "qwen.lm_head.weight").data_ptr()

  optimizer.cpu_optimizer.close()


def patch_fake_lora_attachment(monkeypatch) -> None:
  monkeypatch.setattr(
    training_mod,
    "attach_qwen_text_qkv_lora",
    lambda model, rank: SimpleNamespace(rank=rank, module_names=(), parameter_count=0),
  )


def fake_resident_parameter_store(model: torch.nn.Module) -> SimpleNamespace:
  resident_modules = training_mod.build_resident_trainable_modules(model)
  names = tuple(
    training_mod._resident_module_parameter_store_name(name)
    for name, parameter in resident_modules.named_parameters()
    if parameter.requires_grad
  )
  store = CpuMasterParameterStore.from_model(
    model,
    dtype=torch.float32,
    names=names,
  )
  return SimpleNamespace(
    stats=SimpleNamespace(
      materialized_params=sum(int(store.tensor(name).numel()) for name in store.names),
      tensor_count=len(store.names),
    ),
    store=store,
    names=store.names,
    source_manifest=SimpleNamespace(name="fake-source-manifest"),
  )


def test_masked_causal_lm_loss_uses_shifted_target_tokens_only():
  logits = torch.tensor(
    [
      [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 3.0, 0.0],
        [0.0, 0.0, 1.0, 4.0],
        [9.0, 0.0, 0.0, 0.0],
      ]
    ]
  )
  labels = torch.tensor([[-100, -100, 2, 3]])

  loss = _masked_causal_lm_loss(logits, labels)
  expected = F.cross_entropy(
    torch.stack((logits[0, 1], logits[0, 2])),
    torch.tensor([2, 3]),
  )

  assert torch.allclose(loss, expected)


def test_cuda_memory_sample_interval_defaults_to_100ms(monkeypatch):
  monkeypatch.delenv("GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS", raising=False)

  assert training_mod._cuda_process_memory_sample_interval_seconds() == pytest.approx(0.1)

  monkeypatch.setenv("GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS", "25")

  assert training_mod._cuda_process_memory_sample_interval_seconds() == pytest.approx(0.025)


def test_boundary_gated_delta_state_matches_token_recurrence():
  torch.manual_seed(7)
  query = torch.randn((2, 7, 2, 3), dtype=torch.float32)
  key = torch.randn((2, 7, 2, 3), dtype=torch.float32)
  value = torch.randn((2, 7, 2, 4), dtype=torch.float32)
  g = -F.softplus(torch.randn((2, 7, 2), dtype=torch.float32))
  beta = torch.sigmoid(torch.randn((2, 7, 2), dtype=torch.float32))
  initial_state = torch.randn((2, 2, 3, 4), dtype=torch.float32)

  actual = training_mod._torch_qwen_boundary_gated_delta_state(
    query,
    key,
    value,
    g,
    beta,
    initial_state=initial_state,
    use_qk_l2norm_in_kernel=True,
    chunk_size=4,
  )

  normalized_key = (
    key.float() * torch.rsqrt((key.float() * key.float()).sum(dim=-1, keepdim=True) + 1e-6)
  ).transpose(1, 2)
  transposed_value = value.float().transpose(1, 2)
  transposed_g = g.float().transpose(1, 2)
  transposed_beta = beta.float().transpose(1, 2)
  expected = initial_state.clone()
  for token_index in range(key.shape[1]):
    key_token = normalized_key[:, :, token_index]
    value_token = transposed_value[:, :, token_index]
    expected = expected * transposed_g[:, :, token_index].exp().unsqueeze(-1).unsqueeze(-1)
    memory_value = (expected * key_token.unsqueeze(-1)).sum(dim=-2)
    delta = (value_token - memory_value) * transposed_beta[:, :, token_index].unsqueeze(-1)
    expected = expected + key_token.unsqueeze(-1) * delta.unsqueeze(-2)

  assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)


def test_masked_causal_lm_loss_rejects_batches_without_supervised_tokens():
  logits = torch.zeros((1, 3, 4))
  labels = torch.full((1, 3), -100, dtype=torch.long)

  with pytest.raises(ValueError, match="no supervised token"):
    _masked_causal_lm_loss(logits, labels)


def test_masked_causal_lm_loss_from_hidden_matches_shifted_logits_on_cpu():
  hidden_states = torch.tensor(
    [
      [
        [1.0, 0.0],
        [0.5, 1.0],
        [2.0, -1.0],
        [0.0, 0.25],
      ]
    ]
  )
  lm_head = torch.nn.Linear(2, 4, bias=False)
  with torch.no_grad():
    lm_head.weight.copy_(
      torch.tensor(
        [
          [1.0, 0.0],
          [0.0, 1.0],
          [1.0, 1.0],
          [-1.0, 0.5],
        ]
      )
    )
  labels = torch.tensor([[-100, -100, 2, 3]])

  loss = _masked_causal_lm_loss_from_hidden(hidden_states, lm_head, labels)
  expected = _masked_causal_lm_loss(lm_head(hidden_states), labels)

  assert torch.allclose(loss, expected)


def test_masked_causal_lm_loss_from_hidden_requires_cuda_when_fused_is_forced():
  hidden_states = torch.ones((1, 3, 2))
  lm_head = torch.nn.Linear(2, 4, bias=False)
  labels = torch.tensor([[-100, 2, 3]])

  with pytest.raises(RuntimeError, match="requires CUDA"):
    _masked_causal_lm_loss_from_hidden(hidden_states, lm_head, labels, require_fused=True)


def test_local_layer_span_chunks_use_parent_local_layer_types():
  parent = _layer_span_chunks(
    start=6,
    end_exclusive=10,
    chunk_size=4,
    layer_types=tuple(f"type_{index}" for index in range(12)),
  )[0]

  chunks = _local_layer_span_chunks(parent=parent, chunk_size=1)

  assert [chunk.layer_indices for chunk in chunks] == [(6,), (7,), (8,), (9,)]
  assert [chunk.layer_types for chunk in chunks] == [("type_6",), ("type_7",), ("type_8",), ("type_9",)]


def test_prefetch_future_chunks_respects_layer_distance_budget():
  calls = []
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=4,
    chunk_size=1,
    layer_types=("linear_attention",) * 4,
  )
  manager = SimpleNamespace(
    prefetch_enabled=True,
    free_parameter_transfer_slots=2,
    schedule=TrainingScheduleConfig(
      num_layers=4,
      resident_bucket_slots=3,
      layer_types=("linear_attention",) * 4,
    ),
    prefetch_layer_window=lambda window, *, block: calls.append((window.index, block)),
  )

  _prefetch_future_chunks(manager, chunks, current_index=0)

  assert calls == [(1, False), (2, False)]


def test_prefetch_future_chunks_skips_chunk_over_layer_distance_budget():
  calls = []
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=6,
    chunk_size=3,
    layer_types=("linear_attention",) * 6,
  )
  manager = SimpleNamespace(
    prefetch_enabled=True,
    free_parameter_transfer_slots=1,
    schedule=TrainingScheduleConfig(
      num_layers=6,
      resident_bucket_slots=2,
      layer_types=("linear_attention",) * 6,
    ),
    prefetch_layer_window=lambda window, *, block: calls.append((window.index, block)),
  )

  _prefetch_future_chunks(manager, chunks, current_index=0)

  assert calls == []


def test_prefetch_future_chunks_skips_when_parameter_ring_has_no_free_slot():
  calls = []
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=3,
    chunk_size=1,
    layer_types=("linear_attention",) * 3,
  )
  manager = SimpleNamespace(
    prefetch_enabled=True,
    free_parameter_transfer_slots=0,
    schedule=TrainingScheduleConfig(
      num_layers=3,
      resident_bucket_slots=3,
      layer_types=("linear_attention",) * 3,
    ),
    prefetch_layer_window=lambda window, *, block: calls.append((window.index, block)),
  )

  _prefetch_future_chunks(manager, chunks, current_index=0)

  assert calls == []


def test_prefetch_future_chunks_skips_when_parameter_ring_lacks_full_chunk_slots():
  calls = []
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=6,
    chunk_size=3,
    layer_types=("linear_attention",) * 6,
  )
  manager = SimpleNamespace(
    prefetch_enabled=True,
    free_parameter_transfer_slots=2,
    schedule=TrainingScheduleConfig(
      num_layers=6,
      resident_bucket_slots=4,
      layer_types=("linear_attention",) * 6,
    ),
    prefetch_layer_window=lambda window, *, block: calls.append((window.index, block)),
  )

  _prefetch_future_chunks(manager, chunks, current_index=0)

  assert calls == []


def test_checkpoint_segment_can_stream_smaller_resident_chunks():
  text_model = FakeQwenTextModel(layer_count=4)
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=4,
    chunk_size=4,
    layer_types=("linear_attention",) * 4,
  )

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    segments=segments,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=True,
  )
  output.sum().backward()

  first_forward_materialized = [event for event in manager.events if event[0] == "materialize" and event[1] is False]
  backward_materialized = [event for event in manager.events if event[0] == "materialize" and event[1] is True]
  evicted = [event for event in manager.events if event[0] == "evict"]
  assert [event[2] for event in first_forward_materialized] == [(0,), (1,), (2,), (3,)]
  assert [event[2] for event in backward_materialized] == [(0,), (1,), (2,), (3,)]
  assert [event[2] for event in evicted] == [0, 1, 2, 3]


def test_grad_chunks_can_disable_checkpoint_recompute_for_suffix_like_path():
  text_model = FakeQwenTextModel(layer_count=3)
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=3,
    chunk_size=3,
    layer_types=("linear_attention",) * 3,
  )

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    segments=segments,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=False,
    use_checkpoint=False,
  )
  output.sum().backward()

  materialized = [event for event in manager.events if event[0] == "materialize"]
  evicted = [event for event in manager.events if event[0] == "evict"]
  assert [event[2] for event in materialized] == [(0,), (1,), (2,)]
  assert all(event[1] is True for event in materialized)
  assert [event[2] for event in evicted] == [0, 1, 2]


def test_qwen_train_step_cleanup_default_avoids_aggressive_global_cleanup(monkeypatch):
  events = []
  monkeypatch.setattr(training_mod.gc, "collect", lambda: events.append("gc"))
  monkeypatch.setattr(training_mod.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
  monkeypatch.setattr(training_mod.torch.cuda, "synchronize", lambda device=None: events.append(("sync", str(device))))
  monkeypatch.delenv("GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP", raising=False)
  monkeypatch.delenv("GUIPILOT_TRAIN_FORCE_GC_EACH_STEP", raising=False)
  monkeypatch.delenv("GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP", raising=False)
  monkeypatch.delenv("GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP", raising=False)

  training_mod._qwen_train_step_cleanup(torch.device("cuda"))

  assert events == []


def test_qwen_train_step_cleanup_can_restore_aggressive_debug_behavior(monkeypatch):
  events = []
  monkeypatch.setattr(training_mod.gc, "collect", lambda: events.append("gc"))
  monkeypatch.setattr(training_mod.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
  monkeypatch.setattr(training_mod.torch.cuda, "synchronize", lambda device=None: events.append(("sync", str(device))))
  monkeypatch.setenv("GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP", "1")

  training_mod._qwen_train_step_cleanup(torch.device("cuda"))

  assert events == ["gc", "empty_cache", ("sync", "cuda")]


def test_train_profile_step_limit_gates_profile_by_loop_step():
  assert training_mod._train_profile_enabled_for_loop_step(
    0,
    profile_enabled=True,
    profile_steps=2,
  ) is True
  assert training_mod._train_profile_enabled_for_loop_step(
    1,
    profile_enabled=True,
    profile_steps=2,
  ) is True
  assert training_mod._train_profile_enabled_for_loop_step(
    2,
    profile_enabled=True,
    profile_steps=2,
  ) is False


def test_train_profile_step_limit_allows_unbounded_when_unset():
  assert training_mod._train_profile_enabled_for_loop_step(
    1000,
    profile_enabled=True,
    profile_steps=None,
  ) is True


def test_qwen_window_layer_runner_passes_cache_to_mask_and_layers():
  text_model = FakeQwenTextModel(layer_count=2)
  hidden_states = torch.ones((1, 2, 3))
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  window = _layer_span_chunks(
    start=0,
    end_exclusive=2,
    chunk_size=2,
    layer_types=("linear_attention", "linear_attention"),
  )[0]
  cache = object()

  _run_qwen_window_layers(
    text_model,
    hidden_states,
    window=window,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    cache_params=cache,
  )

  assert text_model.mask_cache_args == [cache, cache]
  assert [layer.seen_past_key_values for layer in text_model.layers] == [[cache], [cache]]
  assert [layer.seen_use_cache for layer in text_model.layers] == [[True], [True]]


def test_checkpointed_chunks_reject_full_attention_cache_without_replay_safe_snapshot_support(monkeypatch):
  text_model = FakeQwenTextModel(layer_count=1)
  text_model.layers[0].layer_type = "full_attention"
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=1,
    chunk_size=1,
    layer_types=("full_attention",),
  )
  monkeypatch.setattr(training_mod, "_qwen_layer_attention_mask", lambda *args, **kwargs: None)

  with pytest.raises(RuntimeError, match="snapshot_layers/restore_layers"):
    _run_qwen_checkpointed_chunks(
      manager=manager,
      text_model=text_model,
      hidden_states=hidden_states,
      segments=segments,
      attention_mask=attention_mask,
      text_position_ids=text_position_ids,
      position_embeddings=position_embeddings,
      resident_chunk_layers=1,
      keep_resident_on_grad=True,
      cache_params=object(),
    )


def test_checkpointed_chunks_snapshot_and_restore_replay_safe_full_attention_cache(monkeypatch):
  text_model = FakeQwenTextModel(layer_count=1)
  text_model.layers[0].layer_type = "full_attention"
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=1,
    chunk_size=1,
    layer_types=("full_attention",),
  )
  cache = FakeReplaySafeCache()
  monkeypatch.setattr(training_mod, "_qwen_layer_attention_mask", lambda *args, **kwargs: None)

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    segments=segments,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=True,
    cache_params=cache,
  )
  output.sum().backward()

  assert cache.snapshot_calls == [(0,), (0,)]
  assert [snapshot[0] for snapshot in cache.restore_calls] == ["snapshot", "snapshot"]
  assert text_model.layers[0].seen_past_key_values == [cache, cache]


def test_checkpointed_chunks_runs_linear_attention_cache_without_checkpoint(monkeypatch):
  text_model = FakeQwenTextModel(layer_count=1)
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=1,
    chunk_size=1,
    layer_types=("linear_attention",),
  )
  cache = FakeReplaySafeCache()
  monkeypatch.setattr(training_mod, "checkpoint", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("checkpoint called")))

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    segments=segments,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=True,
    cache_params=cache,
  )
  output.sum().backward()

  assert cache.snapshot_calls == []
  assert cache.restore_calls == []
  assert text_model.mask_cache_args == [cache]
  assert text_model.layers[0].seen_past_key_values == [cache]


def test_checkpointed_chunks_allows_checkpoint_safe_linear_attention_cache():
  text_model = FakeQwenTextModel(layer_count=1)
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=1,
    chunk_size=1,
    layer_types=("linear_attention",),
  )
  cache = FakeReplaySafeCache()
  cache.checkpoint_safe = True

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    segments=segments,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=True,
    cache_params=cache,
  )
  output.sum().backward()

  assert cache.snapshot_calls == [(0,), (0,)]
  assert [snapshot[0] for snapshot in cache.restore_calls] == ["snapshot", "snapshot"]
  assert text_model.mask_cache_args == [cache, cache]
  assert text_model.layers[0].seen_past_key_values == [cache, cache]


def test_no_grad_chunks_can_restore_replay_safe_cache_after_forward():
  text_model = FakeQwenTextModel(layer_count=2)
  manager = FakeMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3))
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=2,
    chunk_size=1,
    layer_types=("linear_attention", "linear_attention"),
  )
  cache = FakeReplaySafeCache()

  _run_qwen_no_grad_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    chunks=chunks,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    cache_params=cache,
    restore_cache_after_forward=True,
  )

  assert cache.snapshot_calls == [(0,), (1,)]
  assert [snapshot[1] for snapshot in cache.restore_calls] == [(0,), (1,)]
  assert text_model.mask_cache_args == [cache, cache]


def test_no_grad_chunks_use_lazy_parameter_bucket_runtime_when_available():
  text_model = FakeQwenTextModel(layer_count=1)
  manager = FakeLazyMultiResidentManager()
  hidden_states = torch.ones((1, 2, 3))
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  chunks = _layer_span_chunks(
    start=0,
    end_exclusive=1,
    chunk_size=1,
    layer_types=("linear_attention",),
  )

  _run_qwen_no_grad_chunks(
    manager=manager,
    text_model=text_model,
    hidden_states=hidden_states,
    chunks=chunks,
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
  )

  assert not any(event[0] == "materialize" for event in manager.events)
  assert not any(event[0] == "evict" for event in manager.events)
  assert ("lazy_create", True, (0,)) in manager.events
  assert ("lazy_enter", True, (0,)) in manager.events
  assert ("lazy_close", True, 0) in manager.events
  assert ("lazy_ensure_module", "FakeQwenLayer") in manager.events


def test_detached_replay_to_cache_commits_adapter_working_state(monkeypatch):
  model = FakeGuiVLAForResidentCheckpoint()
  text_model = model.qwen.model.language_model
  text_model.layers[0].layer_type = "full_attention"
  text_model.layers[1].layer_type = "linear_attention"
  text_model.config = SimpleNamespace(
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  text_model.rotary_emb = lambda hidden_states, rope_position_ids: (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[11, 12, 13]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, 13]], dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(2,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
  )
  captured = {}

  def fake_prepare(*args, **kwargs):
    del args, kwargs
    return torch.zeros((1, 3, 3), dtype=torch.float32), None

  def fake_run_no_grad_chunks(**kwargs):
    captured["cache_params"] = kwargs["cache_params"]
    cache_params = kwargs["cache_params"]
    key_states = torch.arange(1 * 2 * 3 * 3, dtype=torch.float32).view(1, 2, 3, 3)
    cache_params.update(key_states, key_states + 100, layer_idx=0)
    return kwargs["hidden_states"]

  monkeypatch.setattr(training_mod, "prepare_qwen_training_inputs", fake_prepare)
  monkeypatch.setattr(training_mod, "_run_qwen_no_grad_chunks", fake_run_no_grad_chunks)

  result = run_qwen_detached_replay_to_cache(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    cache_block_size_tokens=2,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
    additional_full_kv_blocks=1,
    layer_types=("full_attention", "linear_attention"),
  )

  assert captured["cache_params"] is result.cache_build.adapter
  assert result.context_token_count == 3
  assert result.batch_size == 1
  assert result.committed_state.state_id == "base-1"
  assert result.committed_state.context_token_count == 3
  assert result.committed_state.full_kv_block_table == result.cache_build.full_kv_working_block_table
  assert result.cache_build.full_kv_pool.free_block_count == 1


def test_prepare_session_continuous_cache_training_batch_replays_prefix_then_builds_suffix_cache(monkeypatch):
  model = FakeGuiVLAForResidentCheckpoint()
  text_model = model.qwen.model.language_model
  text_model.layers[0].layer_type = "full_attention"
  text_model.layers[1].layer_type = "linear_attention"
  text_model.config = SimpleNamespace(
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[11, 12, 21, 22, 23]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, -100, 22, 23]], dtype=torch.long),
    attention_mask=torch.ones((1, 5), dtype=torch.long),
    context_lengths=(4,),
    target_lengths=(2,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(2,),
    current_context_suffix_lengths=(1,),
    continuous_suffix_lengths=(3,),
    continuous_segment_ids=(0,),
  )
  captured = {}

  def fake_replay(**kwargs):
    replay_batch = kwargs["batch"]
    captured["replay_batch"] = replay_batch
    captured["additional_full_kv_blocks"] = kwargs["additional_full_kv_blocks"]
    build_result = training_mod.build_qwen_continuous_cache_adapter(
      text_config=text_model.config,
      suffix_token_count=int(replay_batch.input_ids.shape[1]),
      kv_block_size_tokens=kwargs["cache_block_size_tokens"],
      batch_size=1,
      device=kwargs["device"],
      layer_types=("full_attention", "linear_attention"),
      base_full_kv_token_count=0,
      full_kv_dtype=kwargs["dtype"],
      linear_conv_dtype=kwargs["dtype"],
      linear_recurrent_dtype=torch.float32,
      additional_full_kv_blocks=kwargs["additional_full_kv_blocks"],
    )
    committed_state = training_mod.commit_qwen_cache_adapter_working_state(
      build_result=build_result,
      state_id=kwargs["state_id"],
      context_token_count=int(replay_batch.input_ids.shape[1]),
    )
    return training_mod._QwenDetachedReplayCacheResult(
      cache_build=build_result,
      committed_state=committed_state,
      context_token_count=int(replay_batch.input_ids.shape[1]),
      batch_size=1,
    )

  monkeypatch.setattr(training_mod, "run_qwen_detached_replay_to_cache", fake_replay)

  prepared = prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    cache_block_size_tokens=2,
    cache_reserved_context_tokens=5,
    cache_reserved_suffix_tokens=3,
    cache_reserved_batch_size=1,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
    layer_types=("full_attention", "linear_attention"),
  )

  replay_batch = captured["replay_batch"]
  assert replay_batch.input_ids.tolist() == [[11, 12]]
  assert replay_batch.labels.tolist() == [[-100, -100]]
  assert replay_batch.target_lengths == (0,)
  assert captured["additional_full_kv_blocks"] == 4
  assert prepared.suffix_batch.input_ids.tolist() == [[21, 22, 23]]
  assert prepared.suffix_batch.labels.tolist() == [[-100, 22, 23]]
  assert prepared.suffix_batch.context_lengths == (1,)
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2
  assert prepared.suffix_cache_build.base_full_kv_block_table == prepared.replay.committed_state.full_kv_block_table
  assert len(prepared.suffix_cache_build.full_kv_working_block_table) == 2
  assert prepared.suffix_cache_build.full_kv_pool.free_block_count == 2


def test_prepare_session_continuous_cache_training_batch_accepts_prebuilt_delta_batch(monkeypatch):
  model = FakeGuiVLAForResidentCheckpoint()
  text_model = model.qwen.model.language_model
  text_model.layers[0].layer_type = "full_attention"
  text_model.layers[1].layer_type = "linear_attention"
  text_model.config = SimpleNamespace(
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  base_build = training_mod.build_qwen_continuous_cache_adapter(
    text_config=text_model.config,
    suffix_token_count=2,
    kv_block_size_tokens=2,
    batch_size=1,
    device=torch.device("cpu"),
    layer_types=("full_attention", "linear_attention"),
    base_full_kv_token_count=0,
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.float32,
    linear_recurrent_dtype=torch.float32,
    additional_full_kv_blocks=2,
  )
  committed = training_mod.commit_qwen_cache_adapter_working_state(
    build_result=base_build,
    state_id="base",
    context_token_count=2,
  )
  reusable = training_mod._QwenReusableContinuousPrefixState(
    committed_state=committed,
    input_ids=torch.tensor([11, 12], dtype=torch.long),
    history_count=0,
    segment_id=0,
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[21, 22, 23]], dtype=torch.long),
    labels=torch.tensor([[-100, 22, 23]], dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(1,),
    target_lengths=(2,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(2,),
    current_context_suffix_lengths=(1,),
    continuous_suffix_lengths=(3,),
    continuous_segment_ids=(0,),
  )

  def fail_replay(**kwargs):
    del kwargs
    raise AssertionError("prebuilt delta batch must not replay prefix")

  monkeypatch.setattr(training_mod, "run_qwen_detached_replay_to_cache", fail_replay)

  prepared = prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    cache_block_size_tokens=2,
    cache_reserved_context_tokens=5,
    cache_reserved_suffix_tokens=3,
    cache_reserved_batch_size=1,
    state_id="delta-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
    layer_types=("full_attention", "linear_attention"),
    reusable_prefix_state=reusable,
  )

  assert prepared.replay is None
  assert prepared.suffix_batch is batch
  assert prepared.prefix_reused is True
  assert prepared.delta_token_count == 0
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2


def test_prepare_session_continuous_cache_training_batch_reports_safe_commit_boundary(monkeypatch):
  model = FakeGuiVLAForResidentCheckpoint()
  text_model = model.qwen.model.language_model
  text_model.layers[0].layer_type = "full_attention"
  text_model.layers[1].layer_type = "linear_attention"
  text_model.config = SimpleNamespace(
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor(
      [
        [11, 12, 21, 22, 23, 248044],
        [11, 12, 31, 32, 33, 34],
      ],
      dtype=torch.long,
    ),
    labels=torch.tensor(
      [
        [-100, -100, -100, 22, 23, -100],
        [-100, -100, -100, -100, 33, 34],
      ],
      dtype=torch.long,
    ),
    attention_mask=torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long),
    context_lengths=(3, 4),
    target_lengths=(2, 2),
    target_chunk_starts=(0, 0),
    mm_token_type_ids=torch.tensor(
      [
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
      ],
      dtype=torch.int32,
    ),
    continuous_prefix_lengths=(2, 2),
    current_context_suffix_lengths=(1, 2),
    continuous_suffix_lengths=(3, 4),
    continuous_safe_commit_lengths=(2, 3),
    continuous_segment_ids=(0, 0),
  )

  def fake_replay(**kwargs):
    replay_batch = kwargs["batch"]
    build_result = training_mod.build_qwen_continuous_cache_adapter(
      text_config=text_model.config,
      suffix_token_count=int(replay_batch.input_ids.shape[1]),
      kv_block_size_tokens=kwargs["cache_block_size_tokens"],
      batch_size=1,
      device=kwargs["device"],
      layer_types=("full_attention", "linear_attention"),
      base_full_kv_token_count=0,
      full_kv_dtype=kwargs["dtype"],
      linear_conv_dtype=kwargs["dtype"],
      linear_recurrent_dtype=torch.float32,
      additional_full_kv_blocks=kwargs["additional_full_kv_blocks"],
    )
    committed_state = training_mod.commit_qwen_cache_adapter_working_state(
      build_result=build_result,
      state_id=kwargs["state_id"],
      context_token_count=int(replay_batch.input_ids.shape[1]),
    )
    return training_mod._QwenDetachedReplayCacheResult(
      cache_build=build_result,
      committed_state=committed_state,
      context_token_count=int(replay_batch.input_ids.shape[1]),
      batch_size=1,
    )

  monkeypatch.setattr(training_mod, "run_qwen_detached_replay_to_cache", fake_replay)

  prepared = prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    cache_block_size_tokens=2,
    cache_reserved_context_tokens=6,
    cache_reserved_suffix_tokens=4,
    cache_reserved_batch_size=2,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
    layer_types=("full_attention", "linear_attention"),
  )

  assert prepared.safe_commit_boundary is not None
  assert prepared.safe_commit_boundary.sample_index == 1
  assert prepared.safe_commit_boundary.total_token_count == 3
  assert prepared.safe_commit_boundary.suffix_token_count == 1
  assert prepared.suffix_batch.input_ids.tolist() == [[21, 22, 23, 248044], [31, 32, 33, 34]]
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2
  assert getattr(prepared.suffix_cache_build.adapter, "_training_boundary_delta_tokens") == 1
  assert getattr(prepared.suffix_cache_build.adapter, "_training_boundary_sample_index") == 1
  assert getattr(prepared.suffix_cache_build.adapter, "_training_boundary_expected_full_attention_layers") == 1
  assert getattr(prepared.suffix_cache_build.adapter, "_training_boundary_captured_full_attention_layers") == set()


def test_prepare_session_continuous_cache_training_batch_reuses_prebuilt_delta_with_history(monkeypatch):
  model = FakeGuiVLAForResidentCheckpoint()
  text_model = model.qwen.model.language_model
  text_model.layers[0].layer_type = "full_attention"
  text_model.layers[1].layer_type = "linear_attention"
  text_model.config = SimpleNamespace(
    num_key_value_heads=2,
    head_dim=3,
    linear_num_key_heads=2,
    linear_num_value_heads=3,
    linear_key_head_dim=5,
    linear_value_head_dim=7,
    linear_conv_kernel_dim=4,
  )
  base_build = training_mod.build_qwen_continuous_cache_adapter(
    text_config=text_model.config,
    suffix_token_count=2,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    layer_types=("full_attention", "linear_attention"),
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.float32,
    additional_full_kv_blocks=4,
  )
  committed = training_mod.commit_qwen_cache_adapter_working_state(
    build_result=base_build,
    state_id="base-a",
    context_token_count=2,
  )
  reusable = training_mod._QwenReusableContinuousPrefixState(
    committed_state=committed,
    input_ids=torch.tensor([11, GUI_FRAME_MEMORY_PAD_ID], dtype=torch.long),
    history_count=1,
    segment_id=0,
    frame_indices=torch.tensor([101], dtype=torch.long),
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[21, GUI_FRAME_MEMORY_PAD_ID, 31, 32]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, -100, 32]], dtype=torch.long),
    attention_mask=torch.ones((1, 4), dtype=torch.long),
    context_lengths=(3,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=torch.ones((1, 1, 12, 2, 2), dtype=torch.uint8),
    frame_indices=torch.tensor([[102]], dtype=torch.long),
    continuous_prefix_lengths=(4,),
    current_context_suffix_lengths=(1,),
    continuous_suffix_lengths=(2,),
    continuous_safe_commit_lengths=(4,),
    continuous_prefix_history_lengths=(2,),
    continuous_suffix_history_lengths=(0,),
    continuous_safe_commit_history_lengths=(2,),
    loaded_history_start_lengths=(1,),
    continuous_segment_ids=(0,),
  )

  def fail_replay(**kwargs):
    del kwargs
    raise AssertionError("reusable prefix path must not replay the full prefix")

  monkeypatch.setattr(training_mod, "run_qwen_detached_replay_to_cache", fail_replay)

  prepared = prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    cache_block_size_tokens=2,
    cache_reserved_context_tokens=6,
    cache_reserved_suffix_tokens=4,
    cache_reserved_batch_size=1,
    state_id="step-1-prefix",
    device=torch.device("cpu"),
    dtype=torch.float32,
    layer_types=("full_attention", "linear_attention"),
    reusable_prefix_state=reusable,
  )

  assert prepared.replay is None
  assert prepared.prefix_reused is True
  assert prepared.prefix_token_count == 4
  assert prepared.delta_token_count == 2
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2
  assert prepared.suffix_batch is batch
  assert prepared.suffix_batch.input_ids.tolist() == [[21, GUI_FRAME_MEMORY_PAD_ID, 31, 32]]
  assert prepared.suffix_batch.labels.tolist() == [[-100, -100, -100, 32]]
  assert prepared.suffix_batch.context_lengths == (3,)
  assert prepared.suffix_batch.history_clips is not None
  assert prepared.suffix_batch.history_clips.shape == (1, 1, 12, 2, 2)
  assert prepared.suffix_batch.frame_indices is not None
  assert prepared.suffix_batch.frame_indices.tolist() == [[102]]
  assert prepared.safe_commit_boundary is not None
  assert prepared.safe_commit_boundary.total_token_count == 4
  assert prepared.safe_commit_boundary.suffix_token_count == 2
  assert prepared.safe_commit_boundary.history_count == 2
  assert prepared.safe_commit_boundary.suffix_history_count == 1
  assert getattr(prepared.suffix_cache_build.adapter, "_training_boundary_delta_tokens") == 2


def test_usable_reusable_prefix_state_requires_exact_token_and_history_offsets():
  state = training_mod._QwenReusableContinuousPrefixState(
    committed_state=SimpleNamespace(context_token_count=2),
    input_ids=torch.tensor([11, 12], dtype=torch.long),
    history_count=1,
    segment_id=0,
  )
  full_batch = GuiTextPairBatch(
    input_ids=torch.tensor([[11, 12, 21]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, 21]], dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(2,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(2,),
    continuous_suffix_lengths=(1,),
    continuous_prefix_history_lengths=(1,),
    loaded_history_start_lengths=(1,),
    continuous_segment_ids=(0,),
  )
  wrong_history_start_batch = GuiTextPairBatch(
    input_ids=torch.tensor([[21]], dtype=torch.long),
    labels=torch.tensor([[21]], dtype=torch.long),
    attention_mask=torch.ones((1, 1), dtype=torch.long),
    context_lengths=(0,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(2,),
    continuous_suffix_lengths=(1,),
    continuous_prefix_history_lengths=(1,),
    loaded_history_start_lengths=(0,),
    continuous_segment_ids=(0,),
  )

  assert training_mod._usable_reusable_prefix_state(state, full_batch) is None
  assert training_mod._usable_reusable_prefix_state(state, wrong_history_start_batch) is None


def test_read_only_qwen_training_cache_captures_full_attention_boundary_per_sample():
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
  base_build = training_mod.build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=2,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    layer_types=("full_attention", "linear_attention"),
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.float32,
    additional_full_kv_blocks=8,
  )
  committed = training_mod.commit_qwen_cache_adapter_working_state(
    build_result=base_build,
    state_id="base",
    context_token_count=2,
  )
  build = training_mod.build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=committed,
    layer_types=("full_attention", "linear_attention"),
    suffix_token_count=3,
    batch_size=2,
  )
  boundary = training_mod._QwenContinuousSafeCommitBoundary(
    sample_index=1,
    total_token_count=4,
    suffix_token_count=2,
    history_count=0,
    suffix_history_count=0,
  )
  training_mod._configure_qwen_safe_boundary_capture(
    build,
    safe_commit_boundary=boundary,
    expected_full_attention_layers=1,
  )
  read_only_cache = training_mod._ReadOnlyQwenTrainingCache(build.adapter)
  key_states = torch.arange(2 * 2 * 3 * 3, dtype=torch.float32).view(2, 2, 3, 3)

  with torch.no_grad():
    combined_keys, combined_values = read_only_cache.update(key_states, key_states + 100, layer_idx=0)

  working_tables = training_mod._normalize_qwen_working_block_tables(build.full_kv_working_block_table)
  captured_keys, captured_values = build.full_kv_pool.read_sequence(
    layer_index=0,
    block_table=working_tables[1],
    token_count=2,
  )
  untouched_keys, _ = build.full_kv_pool.read_sequence(
    layer_index=0,
    block_table=working_tables[0],
    token_count=2,
  )

  assert torch.equal(captured_keys, key_states[1, :, :2, :].permute(1, 0, 2).contiguous())
  assert torch.equal(captured_values, (key_states[1, :, :2, :] + 100).permute(1, 0, 2).contiguous())
  assert torch.equal(untouched_keys, torch.zeros_like(untouched_keys))
  assert combined_keys.shape == (2, 2, 5, 3)
  assert combined_values.shape == (2, 2, 5, 3)
  assert torch.equal(combined_keys[:, :, :2], torch.zeros_like(combined_keys[:, :, :2]))
  assert torch.equal(combined_keys[:, :, 2:], key_states)
  assert torch.equal(combined_values[:, :, 2:], key_states + 100)
  assert getattr(build.adapter, "_training_boundary_captured_full_attention_layers") == {0}


def test_commit_qwen_safe_boundary_keeps_only_committed_delta_blocks():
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
  base_build = training_mod.build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=2,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    layer_types=("full_attention", "linear_attention"),
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.float32,
    additional_full_kv_blocks=8,
  )
  committed = training_mod.commit_qwen_cache_adapter_working_state(
    build_result=base_build,
    state_id="base",
    context_token_count=2,
  )
  build = training_mod.build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=committed,
    layer_types=("full_attention", "linear_attention"),
    suffix_token_count=5,
    batch_size=2,
  )
  boundary_store = training_mod.QwenLinearAttentionCacheStore(
    training_mod.QwenLinearAttentionCacheSpec(
      layer_count=1,
      batch_size=1,
      conv_dim=2 * (2 * 5) + (3 * 7),
      conv_kernel_size=4,
      num_value_heads=3,
      key_head_dim=5,
      value_head_dim=7,
      conv_dtype=torch.float32,
      recurrent_dtype=torch.float32,
      device="cpu",
    )
  )
  boundary = training_mod._QwenContinuousSafeCommitBoundary(
    sample_index=1,
    total_token_count=4,
    suffix_token_count=2,
    history_count=1,
    suffix_history_count=1,
  )
  setattr(build.adapter, "_training_boundary_expected_full_attention_layers", 1)
  setattr(build.adapter, "_training_boundary_captured_full_attention_layers", {0})
  setattr(build.adapter, "_training_boundary_linear_cache_store", boundary_store)
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[11, 12, 21, 22, 31, 32]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, -100, -100, -100, 32]], dtype=torch.long),
    attention_mask=torch.ones((1, 6), dtype=torch.long),
    context_lengths=(5,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
  )
  prepared = training_mod._QwenPreparedContinuousCacheBatch(
    replay=None,
    suffix_batch=batch,
    suffix_cache_build=build,
    committed_prefix_state=committed,
    prefix_token_count=4,
    delta_token_count=2,
    prefix_reused=True,
    safe_commit_boundary=boundary,
  )

  committed_state, keep_blocks = training_mod._commit_qwen_safe_boundary_working_state(
    prepared,
    state_id="safe",
  )
  training_mod._release_qwen_suffix_working_blocks(build, keep_blocks=keep_blocks)

  assert committed_state.context_token_count == 4
  assert committed_state.full_kv_block_table == committed.full_kv_block_table + keep_blocks
  assert keep_blocks == (4,)
  assert build.full_kv_pool.free_block_count == 7


def test_make_reusable_prefix_state_at_boundary_uses_safe_commit_sample():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor(
      [
        [11, 12, 91, 92, 0],
        [11, 12, 31, 32, 33],
      ],
      dtype=torch.long,
    ),
    labels=torch.full((2, 5), -100, dtype=torch.long),
    attention_mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long),
    context_lengths=(4, 5),
    target_lengths=(0, 0),
    target_chunk_starts=(0, 0),
    frame_indices=torch.tensor([[1, 2, 90], [1, 2, 30]], dtype=torch.long),
    continuous_segment_ids=(0, 0),
  )
  committed_state = SimpleNamespace(context_token_count=4)

  state = training_mod._make_reusable_prefix_state_at_boundary(
    batch,
    committed_state,
    history_count=3,
    sample_index=1,
  )

  assert state.committed_state is committed_state
  assert state.input_ids.tolist() == [11, 12, 31, 32]
  assert state.frame_indices.tolist() == [1, 2, 30]


def test_make_reusable_prefix_state_at_boundary_combines_delta_batch_prefix():
  base_committed = SimpleNamespace(context_token_count=2)
  base_state = training_mod._QwenReusableContinuousPrefixState(
    committed_state=base_committed,
    input_ids=torch.tensor([11, 12], dtype=torch.long),
    history_count=1,
    segment_id=0,
    frame_indices=torch.tensor([7], dtype=torch.long),
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[31, 32, 41]], dtype=torch.long),
    labels=torch.full((1, 3), -100, dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(3,),
    target_lengths=(0,),
    target_chunk_starts=(0,),
    frame_indices=torch.tensor([[8]], dtype=torch.long),
    continuous_prefix_lengths=(4,),
    continuous_suffix_lengths=(1,),
    loaded_history_start_lengths=(1,),
    continuous_segment_ids=(0,),
  )
  committed_state = SimpleNamespace(context_token_count=4)

  state = training_mod._make_reusable_prefix_state_at_boundary(
    batch,
    committed_state,
    history_count=2,
    sample_index=0,
    base_reusable_prefix_state=base_state,
  )

  assert state.committed_state is committed_state
  assert state.input_ids.tolist() == [11, 12, 31, 32]
  assert state.frame_indices.tolist() == [7, 8]


def test_pad_continuous_suffix_batch_uses_bucket_alignment():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
    labels=torch.tensor([[11, 12, 13]], dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(0,),
    target_lengths=(3,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(1,),
    continuous_suffix_lengths=(3,),
  )

  padded = training_mod._pad_continuous_suffix_batch_for_sdpa_alignment(batch, alignment=8, pad_token_id=0)

  assert padded.input_ids.shape == (1, 8)
  assert padded.input_ids[0, 3:].tolist() == [0, 0, 0, 0, 0]
  assert padded.labels[0, 3:].tolist() == [IGNORE_INDEX] * 5
  assert padded.attention_mask[0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
  assert padded.continuous_suffix_lengths == (8,)


def test_pad_continuous_suffix_batch_defaults_to_128_token_bucket():
  seq_len = 257
  batch = GuiTextPairBatch(
    input_ids=torch.arange(seq_len, dtype=torch.long).view(1, -1),
    labels=torch.arange(seq_len, dtype=torch.long).view(1, -1),
    attention_mask=torch.ones((1, seq_len), dtype=torch.long),
    context_lengths=(0,),
    target_lengths=(seq_len,),
    target_chunk_starts=(0,),
    continuous_prefix_lengths=(1,),
    continuous_suffix_lengths=(seq_len,),
  )

  padded = training_mod._pad_continuous_suffix_batch_for_sdpa_alignment(batch, pad_token_id=0)

  assert padded.input_ids.shape == (1, 384)
  assert padded.continuous_suffix_lengths == (384,)


def test_resident_non_backbone_training_includes_native_visual_when_available():
  model = FakeGuiVLAWithNativeVisual()
  resident_parameters = fake_resident_parameter_store(model)
  resident_modules, optimizer = prepare_resident_training(
    model,
    device=torch.device("cpu"),
    dtype=torch.float32,
    learning_rate=1e-3,
    resident_parameter_store=resident_parameters.store,
  )
  before = model.qwen.model.visual.weight.detach().clone()

  assert set(resident_modules.keys()) == {
    "memory_encoder",
    "memory_bridge",
    "qwen_input_embeddings",
    "qwen_final_norm",
    "qwen_lm_head",
    "qwen_visual",
  }
  loss = model.qwen.model.visual(torch.ones(1, 2)).sum()
  loss.backward()
  assert model.qwen.model.visual.weight.grad is not None
  optimizer.step()
  optimizer.zero_grad(set_to_none=True)

  assert not torch.allclose(model.qwen.model.visual.weight, before)
  assert model.qwen.model.visual.weight.grad is None


def test_resident_non_backbone_training_rejects_meta_gui_modules():
  model = FakeGuiVLAWithNativeVisual()
  with torch.device("meta"):
    memory_encoder = torch.nn.Linear(2, 2, bias=False)
    memory_bridge = torch.nn.Linear(2, 2, bias=False)
  model.memory_encoder = memory_encoder
  model.memory_bridge = memory_bridge

  try:
    prepare_resident_training(
      model,
      device=torch.device("cpu"),
      dtype=torch.float32,
      learning_rate=1e-3,
      resident_parameter_store=fake_resident_parameter_store(FakeGuiVLAWithNativeVisual()).store,
    )
  except RuntimeError as exc:
    assert "GUI visual modules must be materialized" in str(exc)
  else:
    raise AssertionError("Expected resident training prep to reject meta GUI modules")


def test_qwen_schedule_runs_one_segment_without_train_windows(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    resident_bucket_slots=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []
  runtime, builds = install_fake_schedule_runtime(monkeypatch)

  def fake_run(*args, **kwargs):
    del args
    calls.append(kwargs)
    return SimpleNamespace(
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      steps=int(kwargs["steps"]),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_lora_resident_training_loop", fake_run)

  result = train_qwen_lora_resident_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=8,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    max_resident_parameter_bytes=1024,
  )

  assert len(calls) == 1
  assert calls[0]["steps"] == 8
  assert "train_window_index" not in calls[0]
  assert calls[0]["metrics_append"] is False
  assert calls[0]["metrics_step_offset"] == 0
  assert calls[0]["metrics_target_steps"] == 8
  assert calls[0]["runtime"] is runtime
  assert len(builds) == 1
  assert builds[0]["max_resident_parameter_bytes"] == 1024
  assert runtime.closed is True
  assert result.steps == 8


def test_qwen_schedule_keeps_one_loop_across_epoch_and_fixed_save_boundaries(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    resident_bucket_slots=4,
    checkpoint_recompute_layers=4,
    gradient_accumulation_steps=3,
    layer_types=("linear_attention",) * 4,
  )
  calls = []
  fixed_saves = []
  completed_epochs = []
  runtime, builds = install_fake_schedule_runtime(monkeypatch)

  def fake_run(*args, **kwargs):
    del args
    calls.append(kwargs)
    for local_step in range(1, int(kwargs["steps"]) + 1):
      kwargs["on_step_complete"](
        int(kwargs["metrics_step_offset"]) + local_step,
        local_step % schedule.gradient_accumulation_steps == 0 or local_step == int(kwargs["steps"]),
      )
    return SimpleNamespace(
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      steps=int(kwargs["steps"]),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
      final_reusable_prefix_state=SimpleNamespace(name="final-state"),
    )

  monkeypatch.setattr(training_mod, "run_qwen_lora_resident_training_loop", fake_run)

  result = train_qwen_lora_resident_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=4,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    epoch_steps=5,
    initial_completed_epochs=1,
    initial_epoch_step=2,
    max_resident_parameter_bytes=1024,
    on_epoch_complete=completed_epochs.append,
    fixed_step_save_interval_steps=3,
    on_fixed_step_complete=lambda epoch, epoch_step, global_step, backbone_store, passthrough_store,
                                  resident_store, resident_optimizer: fixed_saves.append(
      (epoch, epoch_step, global_step, backbone_store, passthrough_store, resident_store, resident_optimizer)
    ),
  )

  assert [call["steps"] for call in calls] == [4]
  assert [call["metrics_step_offset"] for call in calls] == [7]
  assert [call["metrics_append"] for call in calls] == [True]
  assert [call["initial_reusable_prefix_state"] for call in calls] == [None]
  assert [call["runtime"] for call in calls] == [runtime]
  assert len(builds) == 1
  assert runtime.closed is True
  assert all("train_window_index" not in call for call in calls)
  assert fixed_saves == [
    (
      2,
      0,
      10,
      runtime.backbone_store,
      runtime.frozen_passthrough_store,
      runtime.resident_parameters.store,
      runtime.resident_optimizer,
    ),
    (
      2,
      1,
      11,
      runtime.backbone_store,
      runtime.frozen_passthrough_store,
      runtime.resident_parameters.store,
      runtime.resident_optimizer,
    ),
  ]
  assert completed_epochs == [2]
  assert result.steps == 4


def test_qwen_schedule_does_not_split_at_epoch_without_epoch_callback(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    resident_bucket_slots=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []
  runtime, builds = install_fake_schedule_runtime(monkeypatch)

  def fake_run(*args, **kwargs):
    del args
    calls.append(kwargs)
    return SimpleNamespace(
      checkpoint_paths=(),
      losses=(1.0,) * int(kwargs["steps"]),
      steps=int(kwargs["steps"]),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
      final_reusable_prefix_state=None,
    )

  monkeypatch.setattr(training_mod, "run_qwen_lora_resident_training_loop", fake_run)

  result = train_qwen_lora_resident_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=3,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    epoch_steps=1,
    max_resident_parameter_bytes=1024,
    on_epoch_complete=None,
  )

  assert [call["steps"] for call in calls] == [3]
  assert calls[0]["runtime"] is runtime
  assert len(builds) == 1
  assert runtime.closed is True
  assert result.steps == 3


def test_pinned_transfer_account_uses_actual_resident_optimizer_buffers():
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  schedule = TrainingScheduleConfig(
    num_layers=4,
    resident_bucket_slots=2,
    checkpoint_recompute_layers=1,
    layer_types=("linear_attention",) * 4,
  )
  resident_optimizer = SimpleNamespace(
    gradient_bucket_storages={
      0: torch.empty(3, dtype=torch.bfloat16),
      1: torch.empty(5, dtype=torch.bfloat16),
    },
    reload_staging_bucket_storages={
      0: torch.empty(7, dtype=torch.float16),
    },
  )

  account = _pinned_transfer_buffer_account(
    master_store,
    resolved_schedule=schedule,
    resident_optimizer=resident_optimizer,
  )

  assert account.resident_gradient_bytes == (3 + 5) * 2
  assert account.resident_reload_stage_bytes == 7 * 2
  assert account.total_bytes == (
    account.h2d_stage_bytes
    + account.resident_gradient_bytes
    + account.resident_reload_stage_bytes
  )


def test_runtime_build_failure_releases_owned_resources_without_masking_original_error(monkeypatch):
  events: list[str] = []
  model = FakeGuiVLAForResidentCheckpoint()

  class FakeResidentStore:
    names = ("resident.weight",)

    def evict_from_model(self, owner_model, names):
      assert owner_model is model
      assert tuple(names) == self.names
      events.append("resident")

  class FakeResidentOptimizer:
    gradient_bucket_storages = {}
    reload_staging_bucket_storages = {}

    def load_checkpoint_from_model_dir(self, model_path):
      del model_path

    def close(self):
      events.append("optimizer")

  class FailingTransferPool:
    def close(self):
      events.append("pool")
      raise RuntimeError("pool cleanup failed")

  class FakeManager:
    def close(self):
      events.append("manager")

  resident_store = FakeResidentStore()
  resident_optimizer = FakeResidentOptimizer()
  backbone_store = SimpleNamespace(name="backbone")

  monkeypatch.setattr(
    training_mod.GuiVLAModel,
    "from_config_on_meta",
    staticmethod(lambda **kwargs: model),
  )
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(
    training_mod,
    "set_trainability_for_lora_resident_training",
    lambda owner_model: SimpleNamespace(model=owner_model),
  )
  monkeypatch.setattr(
    training_mod,
    "load_qwen_resident_parameters",
    lambda *args, **kwargs: SimpleNamespace(
      store=resident_store,
      names=resident_store.names,
      source_manifest=SimpleNamespace(name="fake-source-manifest"),
    ),
  )
  monkeypatch.setattr(
    training_mod,
    "prepare_resident_training",
    lambda *args, **kwargs: (torch.nn.ModuleDict(), resident_optimizer),
  )
  monkeypatch.setattr(
    training_mod,
    "load_frozen_backbone_store_from_source",
    lambda **kwargs: (backbone_store, None, SimpleNamespace(total_params=1)),
  )
  monkeypatch.setattr(
    training_mod,
    "derive_schedule_from_resident_parameter_budget",
    lambda requested_schedule, *args, **kwargs: requested_schedule,
  )
  monkeypatch.setattr(
    training_mod,
    "build_shared_parameter_transfer_pool",
    lambda *args, **kwargs: FailingTransferPool(),
  )
  monkeypatch.setattr(
    training_mod,
    "build_qwen_safetensors_multi_resident_manager",
    lambda *args, **kwargs: FakeManager(),
  )
  monkeypatch.setattr(
    training_mod,
    "qwen_layer_types",
    lambda text_model: (_ for _ in ()).throw(RuntimeError("layer types failed")),
  )

  with pytest.raises(RuntimeError, match="layer types failed"):
    training_mod.build_qwen_lora_resident_training_runtime(
      model_path="fake-model",
      requested_schedule=TrainingScheduleConfig(
        num_layers=2,
        resident_bucket_slots=1,
        checkpoint_recompute_layers=1,
        layer_types=("full_attention", "linear_attention"),
      ),
      device="cpu",
      dtype=torch.float32,
      learning_rate=1e-4,
      qat_routed_experts=False,
      max_resident_parameter_bytes=1024,
      lora_rank=4,
    )

  assert events == ["manager", "pool", "optimizer", "resident"]


def test_qwen_train_loop_uses_shared_master_store_for_manager_and_optimizer(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  layer0_name = "qwen.model.language_model.layers.0.weight"
  before = master_store.tensor(layer0_name).detach().clone()
  captured = {}
  completed_steps = []

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  def fake_build_manager(*args, **kwargs):
    captured["backbone_store_override"] = kwargs["backbone_store_override"]
    captured["parameter_transfer_pool"] = kwargs["parameter_transfer_pool"]
    return FakeClosableManager()

  def fake_train_step(**kwargs):
    captured["train_step_kwargs"] = kwargs
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  patch_fake_backbone_loader(monkeypatch, master_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)
  patch_fake_continuous_cache_prepare(monkeypatch)

  runtime = build_fake_qwen_lora_runtime(gradient_accumulation_steps=3)
  run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=3,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    on_step_complete=lambda step, accumulation_complete: completed_steps.append(
      (step, accumulation_complete)
    ),
  )

  assert captured["backbone_store_override"] is master_store
  assert captured["parameter_transfer_pool"] is not None
  assert "cpu_optimizer" not in captured["train_step_kwargs"]
  assert torch.allclose(master_store.tensor(layer0_name), before)
  assert completed_steps == [(1, False), (2, False), (3, True)]


def test_qwen_train_loop_can_pass_continuous_cache_adapter_to_train_step(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}
  fake_cache = SimpleNamespace(get_seq_length=lambda layer_idx=0: 1)

  def fake_from_config_on_meta(**kwargs):
    model = FakeGuiVLAForResidentCheckpoint()
    model.qwen.model.language_model.config = SimpleNamespace()
    return model

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  def fake_build_manager(*args, **kwargs):
    return FakeClosableManager()

  def fake_train_step(*, cache_params, **kwargs):
    captured["cache_params"] = cache_params
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  patch_fake_backbone_loader(monkeypatch, master_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)
  patch_fake_continuous_cache_prepare(monkeypatch, adapter=fake_cache, captured=captured)

  runtime = build_fake_qwen_lora_runtime()
  stale_prefix_state = training_mod._QwenReusableContinuousPrefixState(
    committed_state=SimpleNamespace(context_token_count=1),
    input_ids=torch.tensor([10], dtype=torch.long),
    history_count=0,
    segment_id=1,
  )
  run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    continuous_cache_block_size_tokens=16,
    initial_reusable_prefix_state=stale_prefix_state,
  )

  assert captured["cache_params"] is fake_cache
  assert captured["cache_block_size_tokens"] == 16
  assert captured["cache_reserved_batch_size"] == 1
  assert captured["layer_types"] == ("full_attention", "linear_attention")
  assert captured["reusable_prefix_state"] is None


def test_qwen_train_loop_cleanup_failure_does_not_mask_training_error(monkeypatch, tmp_path, caplog):
  events = []
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)

  monkeypatch.setattr(
    training_mod.GuiVLAModel,
    "from_config_on_meta",
    staticmethod(lambda **kwargs: FakeGuiVLAForResidentCheckpoint()),
  )
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(
    training_mod,
    "load_qwen_resident_parameters",
    lambda model, *args, **kwargs: fake_resident_parameter_store(model),
  )
  patch_fake_backbone_loader(monkeypatch, master_store)
  monkeypatch.setattr(
    training_mod,
    "build_qwen_safetensors_multi_resident_manager",
    lambda *args, **kwargs: FakeClosableManager(),
  )

  def fail_train_step(**kwargs):
    del kwargs
    raise RuntimeError("primary training failure")

  def fail_working_block_release(*args, **kwargs):
    del args, kwargs
    events.append("release")
    raise RuntimeError("working block cleanup failure")

  def record_step_cleanup(device):
    del device
    events.append("step_cleanup")

  monkeypatch.setattr(training_mod, "qwen_train_step_once", fail_train_step)
  monkeypatch.setattr(training_mod, "_release_qwen_suffix_working_blocks", fail_working_block_release)
  monkeypatch.setattr(training_mod, "_qwen_train_step_cleanup", record_step_cleanup)
  patch_fake_continuous_cache_prepare(monkeypatch)

  with caplog.at_level("ERROR"), pytest.raises(RuntimeError, match="primary training failure"):
    run_qwen_lora_resident_training_loop(
      runtime=build_fake_qwen_lora_runtime(),
      steps=1,
      text_pair_cycler=StaticBatchCycler(),
      metrics_jsonl_path=tmp_path / "metrics.jsonl",
    )

  assert events == ["release", "step_cleanup"]
  assert "continuous_cache_working_blocks" in caplog.text
  assert "working block cleanup failure" in caplog.text


def test_qwen_train_loop_always_trains_resident_non_backbone_without_history(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    captured["from_config_kwargs"] = dict(kwargs)
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  def fake_train_step(*, resident_optimizer, **kwargs):
    captured["resident_optimizer_present"] = resident_optimizer is not None
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  patch_fake_backbone_loader(monkeypatch, master_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)
  patch_fake_continuous_cache_prepare(monkeypatch)

  runtime = build_fake_qwen_lora_runtime()
  run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
  )

  assert "materialize_gui_modules" not in captured["from_config_kwargs"]
  assert captured["resident_optimizer_present"] is True


def test_qwen_train_loop_prepares_nonzero_session_prefix_before_cache_train_step(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    model = FakeGuiVLAForResidentCheckpoint()
    model.qwen.model.language_model.config = SimpleNamespace()
    return model

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  class PrefixBatchCycler:
    max_context_tokens = 3
    max_continuous_suffix_tokens = 2
    max_batch_size = 1

    def supervised_token_count_for_next_batches(self, batch_count: int) -> int:
      return int(batch_count)

    def batch_for_step(self):
      return GuiTextPairBatch(
        input_ids=torch.tensor([[11, 12, 13]], dtype=torch.long),
        labels=torch.tensor([[-100, -100, 13]], dtype=torch.long),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        context_lengths=(2,),
        target_lengths=(1,),
        target_chunk_starts=(0,),
        continuous_prefix_lengths=(1,),
        current_context_suffix_lengths=(1,),
        continuous_suffix_lengths=(2,),
        continuous_segment_ids=(0,),
      )

    def metrics_for_last_batch(self):
      return {}

  def fake_prepare_cache_batch(**kwargs):
    captured["prepared_batch"] = kwargs["batch"]
    captured["cache_block_size_tokens"] = kwargs["cache_block_size_tokens"]
    captured["state_id"] = kwargs["state_id"]
    captured["reusable_prefix_state"] = kwargs["reusable_prefix_state"]
    suffix_batch = GuiTextPairBatch(
      input_ids=torch.tensor([[12, 13]], dtype=torch.long),
      labels=torch.tensor([[-100, 13]], dtype=torch.long),
      attention_mask=torch.ones((1, 2), dtype=torch.long),
      context_lengths=(1,),
      target_lengths=(1,),
      target_chunk_starts=(0,),
      continuous_prefix_lengths=(1,),
      current_context_suffix_lengths=(1,),
      continuous_suffix_lengths=(2,),
    )
    return SimpleNamespace(
      replay=SimpleNamespace(context_token_count=1),
      suffix_batch=suffix_batch,
      suffix_cache_build=SimpleNamespace(
        adapter=SimpleNamespace(get_seq_length=lambda layer_idx=0: 1),
        full_kv_pool=SimpleNamespace(release=lambda table: captured.setdefault("released_blocks", tuple(table))),
        full_kv_working_block_table=(3,),
      ),
      committed_prefix_state=SimpleNamespace(context_token_count=1),
      prefix_token_count=1,
      delta_token_count=1,
      prefix_reused=True,
      safe_commit_boundary=None,
    )

  def fake_train_step(*, batch, cache_params, **kwargs):
    captured["train_batch"] = batch
    captured["cache_params"] = cache_params
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=int(batch.input_ids.shape[1]),
      batch_size=int(batch.input_ids.shape[0]),
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  patch_fake_backbone_loader(monkeypatch, master_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "prepare_qwen_session_continuous_cache_training_batch", fake_prepare_cache_batch)
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)

  runtime = build_fake_qwen_lora_runtime()
  result = run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=1,
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    text_pair_cycler=PrefixBatchCycler(),
    continuous_cache_block_size_tokens=16,
    profile_enabled=True,
  )

  assert result.losses == (1.0,)
  assert captured["prepared_batch"].continuous_prefix_lengths == (1,)
  assert captured["cache_block_size_tokens"] == 16
  assert captured["state_id"] == "step-0-prefix"
  assert captured["reusable_prefix_state"] is None
  assert captured["train_batch"].input_ids.tolist() == [[12, 13]]
  assert captured["cache_params"].get_seq_length() == 1
  records = load_training_metrics_jsonl(tmp_path / "metrics.jsonl")
  metrics = records[0]["metrics"]
  assert metrics["continuous_cache_adapter"] is True
  assert metrics["continuous_cache_prefix_replayed"] is False
  assert metrics["continuous_cache_prefix_reused"] is True
  assert metrics["cache_replay_prefix_tokens"] == 1
  assert metrics["cache_delta_tokens"] == 1
  assert metrics["cache_train_suffix_tokens"] == 2
  assert metrics["cache_base_seq_len"] == 1
  assert metrics["cache_working_kv_blocks"] == 1
  assert captured["released_blocks"] == (3,)
  assert metrics["full_batch_seq_len"] == 3
  assert metrics["full_batch_nonpad_tokens"] == 3
  assert metrics["seq_len"] == 2
  assert metrics["step_seconds"] >= metrics["train_step_seconds"] >= 0
  assert "batch_for_step" in metrics["profile"]["stage_seconds"]
  assert "continuous_cache_prepare" in metrics["profile"]["stage_seconds"]
  assert metrics["loss_skipped"] is False


def test_qwen_train_loop_passes_qat_post_materialize_hook(monkeypatch, tmp_path):
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  def fake_load_frozen_backbone_store(*args, **kwargs):
    store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
    stats = SimpleNamespace(total_params=store.summary().total_params, tensor_count=len(store.names), layer_indices=(0, 1))
    return store, None, stats

  def fake_build_manager(*args, **kwargs):
    captured.update(kwargs)
    return FakeClosableManager()

  def fake_train_step(**kwargs):
    assert "cpu_optimizer" not in kwargs
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "load_frozen_backbone_store_from_source", fake_load_frozen_backbone_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)
  patch_fake_continuous_cache_prepare(monkeypatch)

  runtime = build_fake_qwen_lora_runtime(qat_routed_experts=True)
  run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
  )

  assert captured["post_materialize_hook"] is not None


def test_qwen_train_loop_writes_profile_metrics_when_enabled(monkeypatch, tmp_path):
  profile_enabled_values = []

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(model, *args, **kwargs):
    del args, kwargs
    return fake_resident_parameter_store(model)

  def fake_load_frozen_backbone_store(*args, **kwargs):
    store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
    stats = SimpleNamespace(total_params=store.summary().total_params, tensor_count=len(store.names), layer_indices=(0, 1))
    return store, None, stats

  def fake_train_step(**kwargs):
    assert "cpu_optimizer" not in kwargs
    profile_enabled = bool(kwargs.get("profile_enabled"))
    profile_enabled_values.append(profile_enabled)
    profile = (
      {
        "enabled": True,
        "stage_seconds": {"fake_compute": 1.25},
        "stage_cuda_allocated_bytes": {},
        "stage_cuda_peak_allocated_bytes": {},
      }
      if profile_enabled
      else {}
    )
    return _QwenTrainStepInternalResult(
      loss=1.0,
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
      profile=profile,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  patch_fake_lora_attachment(monkeypatch)
  monkeypatch.setattr(training_mod, "load_qwen_resident_parameters", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "load_frozen_backbone_store_from_source", fake_load_frozen_backbone_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "qwen_train_step_once", fake_train_step)
  patch_fake_continuous_cache_prepare(monkeypatch)

  runtime = build_fake_qwen_lora_runtime()
  run_qwen_lora_resident_training_loop(
    runtime=runtime,
    steps=2,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    profile_enabled=True,
    profile_steps=1,
  )

  records = load_training_metrics_jsonl(tmp_path / "metrics.jsonl")
  assert profile_enabled_values == [True, False]
  assert records[0]["metrics"]["profile"]["enabled"] is True
  assert records[0]["metrics"]["profile"]["stage_seconds"]["train_step.fake_compute"] == 1.25
  assert "profile" not in records[1]["metrics"]


class FakeQwenLayer(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.layer_type = "linear_attention"
    self.seen_past_key_values = []
    self.seen_use_cache = []

  def forward(self, hidden_states, **kwargs):
    self.seen_past_key_values.append(kwargs.get("past_key_values"))
    self.seen_use_cache.append(kwargs.get("use_cache"))
    return hidden_states * 1.01


class FakeQwenTextModel(torch.nn.Module):
  def __init__(self, *, layer_count: int) -> None:
    super().__init__()
    self.layers = torch.nn.ModuleList(FakeQwenLayer() for _ in range(layer_count))
    self.mask_cache_args = []

  def _update_linear_attn_mask(self, attention_mask, past_key_values=None):
    self.mask_cache_args.append(past_key_values)
    return None


class FakeTrainableQwenLayer(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.layer_type = "linear_attention"
    self.weight = torch.nn.Parameter(torch.eye(3))

  def forward(self, hidden_states, **kwargs):
    del kwargs
    return hidden_states + torch.matmul(hidden_states, self.weight) * 0.01


class FakeTrainableQwenTextModel(torch.nn.Module):
  def __init__(self, *, layer_count: int) -> None:
    super().__init__()
    self.layers = torch.nn.ModuleList(FakeTrainableQwenLayer() for _ in range(layer_count))
    self.mask_cache_args = []

  def _update_linear_attn_mask(self, attention_mask, past_key_values=None):
    self.mask_cache_args.append(past_key_values)
    return None


class FakeTrainableQwenRoot(torch.nn.Module):
  def __init__(self, text_model: torch.nn.Module) -> None:
    super().__init__()
    self.qwen = torch.nn.Module()
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = text_model


class FakeGuiVLAForResidentCheckpoint(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.memory_encoder = torch.nn.Linear(2, 2, bias=False)
    self.memory_bridge = torch.nn.Linear(2, 2, bias=False)
    self.qwen = torch.nn.Module()
    self.qwen.lm_head = torch.nn.Linear(2, 4, bias=False)
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = FakeQwenTextModel(layer_count=2)
    self.qwen.model.language_model.layers[0].layer_type = "full_attention"
    self.qwen.model.language_model.config = SimpleNamespace(
      layer_types=("full_attention", "linear_attention"),
      num_key_value_heads=1,
      head_dim=2,
      linear_num_key_heads=1,
      linear_num_value_heads=1,
      linear_key_head_dim=2,
      linear_value_head_dim=2,
      linear_conv_kernel_dim=2,
    )
    self.qwen.model.language_model.embed_tokens = torch.nn.Embedding(4, 2)
    self.qwen.model.language_model.norm = torch.nn.LayerNorm(2)
    self.qwen.model.visual = torch.nn.Linear(2, 2, bias=False)
    self.qwen.get_input_embeddings = lambda: self.qwen.model.language_model.embed_tokens


class FakeGuiVLAWithNativeVisual(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.memory_encoder = torch.nn.Linear(2, 2, bias=False)
    self.memory_bridge = torch.nn.Linear(2, 2, bias=False)
    self.qwen = torch.nn.Module()
    self.qwen.lm_head = torch.nn.Linear(2, 4, bias=False)
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = torch.nn.Module()
    self.qwen.model.language_model.embed_tokens = torch.nn.Embedding(4, 2)
    self.qwen.model.language_model.norm = torch.nn.LayerNorm(2)
    self.qwen.model.visual = torch.nn.Linear(2, 2, bias=False)
    self.qwen.get_input_embeddings = lambda: self.qwen.model.language_model.embed_tokens


class FakeBackboneParameterRoot(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.qwen = torch.nn.Module()
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = torch.nn.Module()
    self.qwen.model.language_model.layers = torch.nn.ModuleList(
      torch.nn.Linear(2, 2, bias=False) for _ in range(4)
    )


class FakeMultiResidentManager:
  def __init__(self) -> None:
    self.events = []
    self.prefetch_enabled = False

  def materialize_layer_window(self, window):
    self.events.append(("materialize", torch.is_grad_enabled(), window.layer_indices))
    return SimpleNamespace(window=window)

  def evict_window(self, window_index):
    self.events.append(("evict", torch.is_grad_enabled(), window_index))
    return None


class FakeLazyParameterRuntime:
  def __init__(self, manager, window) -> None:
    self.manager = manager
    self.window = window

  def __enter__(self):
    self.manager.events.append(("lazy_enter", torch.is_grad_enabled(), self.window.layer_indices))
    return SimpleNamespace(window=self.window)

  def close(self) -> None:
    self.manager.events.append(("lazy_close", torch.is_grad_enabled(), self.window.index))

  def ensure_module(self, module) -> None:
    self.manager.events.append(("lazy_ensure_module", type(module).__name__))


class FakeLazyMultiResidentManager(FakeMultiResidentManager):
  @property
  def supports_lazy_parameter_buckets(self) -> bool:
    return True

  def lazy_parameter_window(self, window):
    self.events.append(("lazy_create", torch.is_grad_enabled(), window.layer_indices))
    return FakeLazyParameterRuntime(self, window)


class FakeReplaySafeCache:
  def __init__(self) -> None:
    self.snapshot_calls = []
    self.restore_calls = []

  def snapshot_layers(self, layer_indices):
    layer_indices = tuple(layer_indices)
    self.snapshot_calls.append(layer_indices)
    return ("snapshot", layer_indices, len(self.snapshot_calls))

  def restore_layers(self, snapshot):
    self.restore_calls.append(snapshot)


class FakeClosableManager:
  def close(self):
    return None


class FakeVisualBatchCycler:
  def batch_for_step(self):
    return SimpleNamespace(
      input_ids=torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, gui_token_id(4)]], dtype=torch.long),
      labels=torch.tensor([[-100, gui_token_id(4)]], dtype=torch.long),
      attention_mask=torch.ones((1, 2), dtype=torch.long),
      history_clips=torch.zeros((1, 1, 12, 32, 64), dtype=torch.uint8),
    )
