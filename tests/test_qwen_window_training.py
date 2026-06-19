import pytest
import torch
import inspect
from torch.nn import functional as F
from types import MethodType, SimpleNamespace

import guipilot.training.qwen_window_training as training_mod
from guipilot.data import GuiTextPairBatch
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models import build_tiny_gui_vla_model
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID, gui_token_id
from guipilot.training.cpu_adamw import CpuAdamWUpdateSummary
from guipilot.training.metrics import load_training_metrics_jsonl
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.async_pipeline import LayerParameterTransferPool
from guipilot.training.resident_window import MultiLayerWindowResidentManager
from guipilot.training.safetensors_manifest import LayerWindowLoadPlan
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.qwen_window_training import (
  build_qwen_schedule_resume_plan,
  _QwenTrainStepInternalResult,
  _layer_span_chunks,
  _local_layer_span_chunks,
  _masked_causal_lm_loss,
  _masked_causal_lm_loss_from_hidden,
  _cycler_may_use_visual_memory,
  _EvictedParameterGradientCapture,
  _apply_captured_layer_gradients,
  _prefetch_future_chunks,
  _prepare_qwen_training_inputs_embeds,
  _prepare_resident_visual_training,
  _prepare_qwen_session_continuous_cache_training_batch,
  _run_qwen_checkpointed_chunks,
  _run_qwen_detached_replay_to_cache,
  _run_qwen_no_grad_chunks,
  _run_qwen_window_layers,
  run_qwen_window_training_loop,
  train_qwen_schedule,
  train_qwen_rotating_schedule,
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
    )

  def batch_for_step(self, step: int) -> GuiTextPairBatch:
    del step
    return self.batch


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
  monkeypatch.delenv("GUIPILOT_CUDA_GLOBAL_MEMORY_SAMPLE_MS", raising=False)
  monkeypatch.delenv("GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS", raising=False)

  assert training_mod._cuda_process_memory_sample_interval_seconds() == pytest.approx(0.1)

  monkeypatch.setenv("GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS", "25")

  assert training_mod._cuda_process_memory_sample_interval_seconds() == pytest.approx(0.025)

  monkeypatch.delenv("GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS", raising=False)
  monkeypatch.setenv("GUIPILOT_CUDA_GLOBAL_MEMORY_SAMPLE_MS", "50")

  assert training_mod._cuda_global_memory_sample_interval_seconds() == pytest.approx(0.05)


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


def test_prepare_qwen_training_inputs_skips_redundant_visual_module_to():
  model = build_tiny_gui_vla_model()
  encoder_to = model.memory_encoder.to
  bridge_to = model.memory_bridge.to
  model.memory_encoder.to_calls = 0
  model.memory_bridge.to_calls = 0

  def counting_encoder_to(self, *args, **kwargs):
    self.to_calls += 1
    return encoder_to(*args, **kwargs)

  def counting_bridge_to(self, *args, **kwargs):
    self.to_calls += 1
    return bridge_to(*args, **kwargs)

  model.memory_encoder.to = MethodType(counting_encoder_to, model.memory_encoder)
  model.memory_bridge.to = MethodType(counting_bridge_to, model.memory_bridge)
  input_ids = torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, 10]], dtype=torch.long)
  batch = GuiTextPairBatch(
    input_ids=input_ids,
    labels=torch.full_like(input_ids, IGNORE_INDEX),
    attention_mask=torch.ones_like(input_ids),
    context_lengths=(1,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8),
  )

  _prepare_qwen_training_inputs_embeds(model, batch, input_ids=input_ids, device=torch.device("cpu"))

  assert model.memory_encoder.to_calls == 0
  assert model.memory_bridge.to_calls == 0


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
      train_layer_window_size=1,
      h2d_prefetch_distance_layers=2,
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
      train_layer_window_size=3,
      h2d_prefetch_distance_layers=1,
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
      train_layer_window_size=1,
      h2d_prefetch_distance_layers=2,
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
      train_layer_window_size=3,
      h2d_prefetch_distance_layers=3,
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


def test_checkpointed_train_chunks_capture_gradients_while_evicting_backward_layers():
  text_model = FakeTrainableQwenTextModel(layer_count=2)
  root = FakeTrainableQwenRoot(text_model)
  manager = FakeGradientCaptureResidentManager(root)
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=2,
    chunk_size=2,
    layer_types=("linear_attention", "linear_attention"),
  )
  capture = _EvictedParameterGradientCapture()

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
    gradient_capture=capture,
  )
  output.sum().backward()

  forward_evictions = [event for event in manager.events if event == ("evict", False, 0) or event == ("evict", False, 1)]
  backward_evictions = [event for event in manager.events if event == ("evict", True, 0) or event == ("evict", True, 1)]
  assert forward_evictions == [("evict", False, 0), ("evict", False, 1)]
  assert backward_evictions == [("evict", True, 0), ("evict", True, 1)]
  gradients = capture.gradients()
  assert set(gradients) == {
    "qwen.model.language_model.layers.0.weight",
    "qwen.model.language_model.layers.1.weight",
  }
  assert all(gradient.device.type == "cpu" for gradient in gradients.values())

  store = CpuMasterParameterStore.from_model(root, dtype=torch.float32)
  before = store.tensor("qwen.model.language_model.layers.0.weight").clone()
  optimizer = training_mod.CpuAdamWStateStore(
    store,
    store.names,
    training_mod.CpuAdamWConfig(learning_rate=0.01, weight_decay=0.0),
  )
  update, slots = _apply_captured_layer_gradients(
    capture=capture,
    layer_indices=(0, 1),
    layer_types=("linear_attention", "linear_attention"),
    cpu_optimizer=optimizer,
  )

  assert update.updated_tensors == 2
  assert update.step == 1
  assert [slot.tensor_count for slot in slots] == [1, 1]
  assert not torch.equal(store.tensor("qwen.model.language_model.layers.0.weight"), before)
  capture.close()


def test_async_captured_gradient_consumer_updates_cpu_store_with_bounded_bucket():
  text_model = FakeTrainableQwenTextModel(layer_count=2)
  root = FakeTrainableQwenRoot(text_model)
  store = CpuMasterParameterStore.from_model(root, dtype=torch.float32)
  optimizer = training_mod.CpuAdamWStateStore(
    store,
    store.names,
    training_mod.CpuAdamWConfig(learning_rate=0.01, weight_decay=0.0),
  )
  manager = FakeGradientCaptureResidentManager(root)
  capture = _EvictedParameterGradientCapture(
    cpu_optimizer=optimizer,
    layer_indices=(0, 1),
    layer_types=("linear_attention", "linear_attention"),
    capacity_layers=1,
    device=torch.device("cpu"),
  )
  expected_slot_bytes = max(
    store.bucket_storage(bucket.index).numel()
    for bucket in store.bucket_layout.buckets
    if bucket.layer_indices
  )
  assert capture._captured_slot_bytes == expected_slot_bytes
  assert len(capture._captured_slot_storage) == 1
  assert capture._captured_slot_storage[0].numel() == expected_slot_bytes
  before = store.tensor("qwen.model.language_model.layers.0.weight").clone()
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))
  segments = _layer_span_chunks(
    start=0,
    end_exclusive=2,
    chunk_size=2,
    layer_types=("linear_attention", "linear_attention"),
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
    gradient_capture=capture,
  )
  output.sum().backward()
  update, slots = capture.finish_async()
  async_profile = capture.async_profile_metrics()
  capture.close()

  assert update.step == 1
  assert update.updated_tensors == 2
  expected_bucket_indices = store.bucket_indices_for_layers([0, 1])
  assert [slot.bucket_index for slot in slots] == list(expected_bucket_indices)
  assert [slot.layer_index for slot in slots] == [
    store.bucket_layout.buckets[bucket_index].layer_indices[0]
    for bucket_index in expected_bucket_indices
  ]
  assert [slot.tensor_count for slot in slots] == [
    len(store.bucket_names(bucket_index))
    for bucket_index in expected_bucket_indices
  ]
  assert async_profile["bucket_count"] == len(expected_bucket_indices)
  assert async_profile["adam_task_count"] == update.updated_tensors
  assert async_profile["adam_worker_count_max"] >= 1
  assert async_profile["adam_update_chunk_numel"] > 0
  assert async_profile["cpu_adam_seconds"] >= 0.0
  assert async_profile["d2h_event_wait_seconds"] >= 0.0
  assert not torch.equal(store.tensor("qwen.model.language_model.layers.0.weight"), before)


def test_cuda_captured_gradient_hook_enqueues_d2h_without_waiting_on_backward_stream():
  source = inspect.getsource(_EvictedParameterGradientCapture._async_gradient_hook)

  assert "detached.record_stream(state.d2h_stream)" in source
  assert "source_stream.wait_event(copy_event)" not in source
  assert "torch.cuda.Stream" not in source
  assert "torch.cuda.Event" not in source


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


def test_train_profile_step_limit_gates_profile_by_loop_step(monkeypatch):
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE", "1")
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE_STEPS", "2")

  assert training_mod._train_profile_enabled_for_loop_step(0) is True
  assert training_mod._train_profile_enabled_for_loop_step(1) is True
  assert training_mod._train_profile_enabled_for_loop_step(2) is False


def test_train_profile_step_limit_allows_unbounded_when_unset(monkeypatch):
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE", "1")
  monkeypatch.delenv("GUIPILOT_TRAIN_PROFILE_STEPS", raising=False)

  assert training_mod._train_profile_enabled_for_loop_step(1000) is True


def test_async_captured_gradient_bucket_groups_multiple_tensors_per_layer():
  class TwoTensorLayer(torch.nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.layer_type = "linear_attention"
      self.weight = torch.nn.Parameter(torch.eye(3))
      self.bias = torch.nn.Parameter(torch.ones(3))

    def forward(self, hidden_states, **kwargs):
      del kwargs
      return hidden_states + torch.matmul(hidden_states, self.weight) * 0.01 + self.bias.view(1, 1, 3) * 0.01

  class TwoTensorTextModel(torch.nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.layers = torch.nn.ModuleList([TwoTensorLayer()])

    def _update_linear_attn_mask(self, attention_mask, past_key_values=None):
      del attention_mask, past_key_values
      return None

  class TwoTensorManager(FakeGradientCaptureResidentManager):
    def materialize_layer_window(self, window):
      self.events.append(("materialize", torch.is_grad_enabled(), window.layer_indices))
      return SimpleNamespace(
        window=window,
        names=(
          "qwen.model.language_model.layers.0.weight",
          "qwen.model.language_model.layers.0.bias",
        ),
      )

  text_model = TwoTensorTextModel()
  root = FakeTrainableQwenRoot(text_model)
  store = CpuMasterParameterStore.from_model(root, dtype=torch.float32)
  optimizer = training_mod.CpuAdamWStateStore(
    store,
    store.names,
    training_mod.CpuAdamWConfig(learning_rate=0.01, weight_decay=0.0),
  )
  capture = _EvictedParameterGradientCapture(
    cpu_optimizer=optimizer,
    layer_indices=(0,),
    layer_types=("linear_attention",),
    capacity_layers=1,
    device=torch.device("cpu"),
  )
  hidden_states = torch.ones((1, 2, 3), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))

  output = _run_qwen_checkpointed_chunks(
    manager=TwoTensorManager(root),
    text_model=text_model,
    hidden_states=hidden_states,
    segments=_layer_span_chunks(
      start=0,
      end_exclusive=1,
      chunk_size=1,
      layer_types=("linear_attention",),
    ),
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=False,
    gradient_capture=capture,
  )
  output.sum().backward()
  update, slots = capture.finish_async()
  capture.close()

  assert update.updated_tensors == 2
  assert len(slots) == 1
  assert slots[0].layer_index == 0
  assert slots[0].bucket_index == 0
  assert slots[0].tensor_count == 2
  assert slots[0].numel == 12


def test_checkpointed_lazy_bucket_runtime_rolls_slots_through_backward_recompute():
  class TwoBucketLayer(torch.nn.Module):
    def __init__(self, *, device: str | torch.device | None = None) -> None:
      super().__init__()
      self.layer_type = "linear_attention"
      self.first = torch.nn.Linear(2, 2, bias=False, device=device)
      self.second = torch.nn.Linear(2, 2, bias=False, device=device)

    def forward(self, hidden_states, **kwargs):
      del kwargs
      return self.second(self.first(hidden_states))

  class TwoBucketTextModel(torch.nn.Module):
    def __init__(self, *, device: str | torch.device | None = None) -> None:
      super().__init__()
      self.layers = torch.nn.ModuleList([TwoBucketLayer(device=device)])

    def _update_linear_attn_mask(self, attention_mask, past_key_values=None):
      del attention_mask, past_key_values
      return None

  source_text_model = TwoBucketTextModel()
  target_text_model = TwoBucketTextModel(device="meta")
  with torch.no_grad():
    source_text_model.layers[0].first.weight.copy_(torch.eye(2) * 2.0)
    source_text_model.layers[0].second.weight.copy_(torch.eye(2) * 3.0)
  source_root = FakeTrainableQwenRoot(source_text_model)
  target_root = FakeTrainableQwenRoot(target_text_model)
  full_store = CpuMasterParameterStore.from_model(
    source_root,
    dtype=torch.float32,
    bucket_max_bytes=16,
  )

  def store_factory(window):
    names = full_store.names_for_layers(window.layer_indices)
    store = full_store.subset(names)
    return store, LayerWindowLoadPlan(
      layer_indices=window.layer_indices,
      tensor_count=len(names),
      shard_files=("fake.safetensors",),
      total_params=sum(store.spec(name).numel for name in names),
      total_bytes=sum(store.spec(name).numel * 4 for name in names),
      qat_target_tensors=0,
      qat_target_params=0,
    )

  schedule = TrainingScheduleConfig(
    num_layers=1,
    train_layer_window_size=1,
    train_layer_window_steps=1,
    gpu_resident_chunk_layers=1,
    checkpoint_recompute_layers=1,
    layer_types=("linear_attention",),
  )
  transfer_pool = LayerParameterTransferPool(
    target_root,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  manager = MultiLayerWindowResidentManager(
    target_root,
    schedule,
    store_factory,
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )
  optimizer = training_mod.CpuAdamWStateStore(
    full_store,
    full_store.names_for_layers([0]),
    training_mod.CpuAdamWConfig(learning_rate=0.01, weight_decay=0.0),
  )
  capture = _EvictedParameterGradientCapture(
    cpu_optimizer=optimizer,
    layer_indices=(0,),
    layer_types=("linear_attention",),
    capacity_layers=1,
    device=torch.device("cpu"),
  )
  hidden_states = torch.ones((1, 2, 2), requires_grad=True)
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  text_position_ids = torch.arange(2, dtype=torch.long).view(1, -1)
  position_embeddings = (torch.zeros_like(hidden_states), torch.zeros_like(hidden_states))

  output = _run_qwen_checkpointed_chunks(
    manager=manager,
    text_model=target_text_model,
    hidden_states=hidden_states,
    segments=_layer_span_chunks(
      start=0,
      end_exclusive=1,
      chunk_size=1,
      layer_types=("linear_attention",),
    ),
    attention_mask=attention_mask,
    text_position_ids=text_position_ids,
    position_embeddings=position_embeddings,
    resident_chunk_layers=1,
    keep_resident_on_grad=False,
    gradient_capture=capture,
  )
  output.sum().backward()
  update, slots = capture.finish_async()
  capture.close()

  assert update.updated_tensors == 2
  assert [slot.bucket_index for slot in slots] == list(full_store.bucket_indices_for_layers([0]))
  assert manager.active_windows == ()
  assert transfer_pool.free_parameter_slots == 1
  params = dict(target_root.named_parameters())
  assert params["qwen.model.language_model.layers.0.first.weight"].is_meta
  assert params["qwen.model.language_model.layers.0.second.weight"].is_meta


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
  assert ("lazy_create", True, (0,), None) in manager.events
  assert ("lazy_enter", True, (0,), None) in manager.events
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

  monkeypatch.setattr(training_mod, "_prepare_qwen_training_inputs", fake_prepare)
  monkeypatch.setattr(training_mod, "_run_qwen_no_grad_chunks", fake_run_no_grad_chunks)

  result = _run_qwen_detached_replay_to_cache(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      train_layer_window_size=1,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    gpu_resident_chunk_layers=1,
    cache_block_size_tokens=2,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
    additional_full_kv_blocks=1,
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

  monkeypatch.setattr(training_mod, "_run_qwen_detached_replay_to_cache", fake_replay)

  prepared = _prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      train_layer_window_size=1,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    gpu_resident_chunk_layers=1,
    cache_block_size_tokens=2,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
  )

  replay_batch = captured["replay_batch"]
  assert replay_batch.input_ids.tolist() == [[11, 12]]
  assert replay_batch.labels.tolist() == [[-100, -100]]
  assert replay_batch.target_lengths == (0,)
  assert captured["additional_full_kv_blocks"] == 2
  assert prepared.suffix_batch.input_ids.tolist() == [[21, 22, 23]]
  assert prepared.suffix_batch.labels.tolist() == [[-100, 22, 23]]
  assert prepared.suffix_batch.context_lengths == (1,)
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2
  assert prepared.suffix_cache_build.base_full_kv_block_table == prepared.replay.committed_state.full_kv_block_table
  assert len(prepared.suffix_cache_build.full_kv_working_block_table) == 2
  assert prepared.suffix_cache_build.full_kv_pool.free_block_count == 0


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

  monkeypatch.setattr(training_mod, "_run_qwen_detached_replay_to_cache", fake_replay)

  prepared = _prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      train_layer_window_size=1,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    gpu_resident_chunk_layers=1,
    cache_block_size_tokens=2,
    state_id="base-1",
    device=torch.device("cpu"),
    dtype=torch.float32,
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


def test_prepare_session_continuous_cache_training_batch_reuses_base_and_merges_delta(monkeypatch):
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
    frame_indices=torch.tensor([101], dtype=torch.long),
    dt_buckets=torch.tensor([3], dtype=torch.long),
  )
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[11, GUI_FRAME_MEMORY_PAD_ID, 21, GUI_FRAME_MEMORY_PAD_ID, 31, 32]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, -100, -100, -100, 32]], dtype=torch.long),
    attention_mask=torch.ones((1, 6), dtype=torch.long),
    context_lengths=(5,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=torch.ones((1, 1, 12, 2, 2), dtype=torch.uint8),
    frame_indices=torch.tensor([[102]], dtype=torch.long),
    dt_buckets=torch.tensor([[7]], dtype=torch.long),
    continuous_prefix_lengths=(4,),
    current_context_suffix_lengths=(1,),
    continuous_suffix_lengths=(2,),
    continuous_safe_commit_lengths=(4,),
    continuous_prefix_history_lengths=(2,),
    continuous_suffix_history_lengths=(0,),
    continuous_safe_commit_history_lengths=(2,),
    loaded_history_start_lengths=(1,),
  )

  def fail_replay(**kwargs):
    del kwargs
    raise AssertionError("reusable prefix path must not replay the full prefix")

  monkeypatch.setattr(training_mod, "_run_qwen_detached_replay_to_cache", fail_replay)

  prepared = _prepare_qwen_session_continuous_cache_training_batch(
    model=model,
    manager=FakeClosableManager(),
    schedule=TrainingScheduleConfig(
      num_layers=2,
      train_layer_window_size=1,
      layer_types=("full_attention", "linear_attention"),
    ),
    batch=batch,
    gpu_resident_chunk_layers=1,
    cache_block_size_tokens=2,
    state_id="step-1-prefix",
    device=torch.device("cpu"),
    dtype=torch.float32,
    reusable_prefix_state=reusable,
  )

  assert prepared.replay is None
  assert prepared.prefix_reused is True
  assert prepared.prefix_token_count == 4
  assert prepared.delta_token_count == 2
  assert prepared.suffix_cache_build.adapter.get_seq_length(0) == 2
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
    read_only_cache.update(key_states, key_states + 100, layer_idx=0)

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
    dt_buckets=torch.tensor([[4, 4, 9], [4, 4, 3]], dtype=torch.long),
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
  assert state.dt_buckets.tolist() == [4, 4, 3]


def test_qwen_reusable_prefix_state_snapshot_restore_keeps_committed_cache():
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
  build = training_mod.build_qwen_continuous_cache_adapter(
    text_config=text_config,
    suffix_token_count=2,
    kv_block_size_tokens=2,
    batch_size=1,
    device="cpu",
    layer_types=("full_attention", "linear_attention"),
    full_kv_dtype=torch.float32,
    linear_conv_dtype=torch.float32,
    linear_recurrent_dtype=torch.float32,
  )
  key_states = torch.arange(1 * 2 * 2 * 3, dtype=torch.float32).view(1, 2, 2, 3)
  build.adapter.update(key_states, key_states + 100, layer_idx=0)
  build.linear_cache_store.conv_states.add_(3)
  build.linear_cache_store.recurrent_states.add_(7)
  committed = training_mod.commit_qwen_cache_adapter_working_state(
    build_result=build,
    state_id="saved-base",
    context_token_count=2,
  )
  reusable = training_mod._QwenReusableContinuousPrefixState(
    committed_state=committed,
    input_ids=torch.tensor([11, 12], dtype=torch.long),
    history_count=1,
    frame_indices=torch.tensor([100], dtype=torch.long),
    dt_buckets=torch.tensor([4], dtype=torch.long),
  )

  tensors, metadata = training_mod.snapshot_qwen_reusable_prefix_state(reusable)
  restored = training_mod.restore_qwen_reusable_prefix_state(
    tensors,
    metadata,
    device="cpu",
    additional_full_kv_blocks=2,
  )

  restored_keys, restored_values = restored.committed_state.full_kv_pool.read_sequence(
    layer_index=0,
    block_table=restored.committed_state.full_kv_block_table,
    token_count=2,
  )
  assert restored.input_ids.tolist() == [11, 12]
  assert restored.history_count == 1
  assert restored.frame_indices.tolist() == [100]
  assert restored.dt_buckets.tolist() == [4]
  assert restored.committed_state.full_kv_pool.free_block_count == 2
  assert torch.equal(restored_keys, key_states[0].permute(1, 0, 2).contiguous())
  assert torch.equal(restored_values, (key_states[0] + 100).permute(1, 0, 2).contiguous())
  assert torch.equal(restored.committed_state.linear_cache_store.conv_states, torch.full_like(restored.committed_state.linear_cache_store.conv_states, 3))
  assert torch.equal(
    restored.committed_state.linear_cache_store.recurrent_states,
    torch.full_like(restored.committed_state.linear_cache_store.recurrent_states, 7),
  )
  next_build = training_mod.build_qwen_continuous_cache_adapter_from_committed_state(
    committed_state=restored.committed_state,
    layer_types=("full_attention", "linear_attention"),
    suffix_token_count=2,
    batch_size=2,
  )
  assert len(training_mod._normalize_qwen_working_block_tables(next_build.full_kv_working_block_table)) == 2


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


def test_session_batch_prefetcher_consumes_matching_sequential_batch(monkeypatch):
  captured = {}

  def fake_build_session_training_batch(samples, **kwargs):
    captured["samples"] = tuple(samples)
    captured["kwargs"] = dict(kwargs)
    return GuiTextPairBatch(
      input_ids=torch.ones((len(samples), 2), dtype=torch.long),
      labels=torch.ones((len(samples), 2), dtype=torch.long),
      attention_mask=torch.ones((len(samples), 2), dtype=torch.long),
      context_lengths=tuple(1 for _sample in samples),
      target_lengths=tuple(1 for _sample in samples),
      target_chunk_starts=tuple(0 for _sample in samples),
    )

  import guipilot.data.session_training as session_training_mod

  monkeypatch.setattr(session_training_mod, "build_session_training_batch", fake_build_session_training_batch)
  cycler = SimpleNamespace(
    samples=("s0", "s1", "s2"),
    sequential=True,
    _cursor=0,
    _last_sample_indices=(),
    micro_batch_size=2,
    max_context_tokens=8,
    ignore_index=IGNORE_INDEX,
    pad_token_id=0,
  )
  prefetcher = training_mod._SessionTrainingBatchPrefetcher()
  try:
    prefetcher.submit_next(cycler, loaded_history_start_count=3)
    assert prefetcher._future is not None
    prefetcher._future.result(timeout=5)

    batch = prefetcher.consume_if_ready(cycler, reusable_prefix_state=SimpleNamespace(history_count=3))
  finally:
    prefetcher.close()

  assert batch is not None
  assert batch.input_ids.shape == (2, 2)
  assert cycler._cursor == 2
  assert cycler._last_sample_indices == (0, 1)
  assert captured["samples"] == ("s0", "s1")
  assert captured["kwargs"]["loaded_history_start_counts"] == (3, 3)


def test_session_batch_prefetcher_rejects_history_mismatch(monkeypatch):
  def fake_build_session_training_batch(samples, **kwargs):
    del kwargs
    return GuiTextPairBatch(
      input_ids=torch.ones((len(samples), 2), dtype=torch.long),
      labels=torch.ones((len(samples), 2), dtype=torch.long),
      attention_mask=torch.ones((len(samples), 2), dtype=torch.long),
      context_lengths=tuple(1 for _sample in samples),
      target_lengths=tuple(1 for _sample in samples),
      target_chunk_starts=tuple(0 for _sample in samples),
    )

  import guipilot.data.session_training as session_training_mod

  monkeypatch.setattr(session_training_mod, "build_session_training_batch", fake_build_session_training_batch)
  cycler = SimpleNamespace(
    samples=("s0", "s1"),
    sequential=True,
    _cursor=0,
    _last_sample_indices=(),
    micro_batch_size=1,
    max_context_tokens=8,
    ignore_index=IGNORE_INDEX,
    pad_token_id=0,
  )
  prefetcher = training_mod._SessionTrainingBatchPrefetcher()
  try:
    prefetcher.submit_next(cycler, loaded_history_start_count=3)
    assert prefetcher._future is not None
    prefetcher._future.result(timeout=5)

    batch = prefetcher.consume_if_ready(cycler, reusable_prefix_state=SimpleNamespace(history_count=2))
  finally:
    prefetcher.close()

  assert batch is None
  assert cycler._cursor == 0
  assert cycler._last_sample_indices == ()


def test_prepare_qwen_training_inputs_embeds_injects_gui_visual_memory():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, GUI_FRAME_MEMORY_PAD_ID, gui_token_id(11)]], dtype=torch.long),
    labels=torch.tensor([[-100, -100, gui_token_id(11)]], dtype=torch.long),
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    context_lengths=(2,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=torch.randint(0, 255, (1, 2, 12, 32, 64), dtype=torch.uint8),
    frame_indices=torch.tensor([[0, 1]], dtype=torch.long),
    dt_buckets=torch.tensor([[4, 4]], dtype=torch.long),
  )
  model = build_tiny_gui_vla_model()

  embeds = _prepare_qwen_training_inputs_embeds(model, batch, batch.input_ids, torch.device("cpu"))

  assert batch.history_clips is not None
  assert embeds.shape == (1, batch.input_ids.shape[1], 32)
  assert torch.isfinite(embeds).all()


def test_cycler_may_use_visual_memory_checks_future_session_samples():
  first_batch = GuiTextPairBatch(
    input_ids=torch.tensor([[gui_token_id(11)]], dtype=torch.long),
    labels=torch.tensor([[gui_token_id(11)]], dtype=torch.long),
    attention_mask=torch.ones((1, 1), dtype=torch.long),
    context_lengths=(0,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=None,
  )
  cycler = SimpleNamespace(
    samples=(
      SimpleNamespace(history_frame_pairs=()),
      SimpleNamespace(history_frame_pairs=(("prev.png", "cur.png"),)),
    )
  )

  assert _cycler_may_use_visual_memory(cycler, first_batch) is True


def test_qwen_window_training_requires_qwen_native_visual_methods_for_pixels():
  model = build_tiny_gui_vla_model()
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, gui_token_id(11)]], dtype=torch.long),
    labels=torch.tensor([[-100, gui_token_id(11)]], dtype=torch.long),
    attention_mask=torch.ones((1, 2), dtype=torch.long),
    context_lengths=(1,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    history_clips=torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8),
    pixel_values=torch.ones((1, 3, 4, 4), dtype=torch.float32),
    image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
  )

  with pytest.raises(NotImplementedError, match="native Qwen visual inputs"):
    _prepare_qwen_training_inputs_embeds(model, batch, batch.input_ids, torch.device("cpu"))


def test_resident_visual_modules_update_with_gpu_style_optimizer():
  model = build_tiny_gui_vla_model()
  for parameter in model.qwen.parameters():
    parameter.requires_grad = False
  visual_modules, optimizer = _prepare_resident_visual_training(
    model,
    device=torch.device("cpu"),
    dtype=torch.float32,
    learning_rate=1e-3,
  )
  before = model.memory_bridge.proj2.weight.detach().clone()
  input_ids = torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, gui_token_id(11)]], dtype=torch.long)
  labels = torch.tensor([[-100, gui_token_id(11)]], dtype=torch.long)
  history_clips = torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8)

  output = model(input_ids=input_ids, labels=labels, history_clips=history_clips)
  assert output.loss is not None
  output.loss.backward()

  visual_grad_params = [parameter for parameter in visual_modules.parameters() if parameter.grad is not None]
  assert visual_grad_params
  assert all(parameter.grad.device.type == "cpu" for parameter in visual_grad_params)
  optimizer.step()
  optimizer.zero_grad(set_to_none=True)

  assert not torch.allclose(model.memory_bridge.proj2.weight, before)
  assert all(parameter.grad is None for parameter in visual_modules.parameters())


def test_resident_visual_training_can_select_qwen_native_visual_only():
  model = FakeGuiVLAWithNativeVisual()
  visual_modules, optimizer = _prepare_resident_visual_training(
    model,
    device=torch.device("cpu"),
    dtype=torch.float32,
    learning_rate=1e-3,
    train_openpilot_visual=False,
    train_qwen_native_visual=True,
  )
  before = model.qwen.model.visual.weight.detach().clone()

  assert list(visual_modules.keys()) == ["qwen_visual"]
  loss = model.qwen.model.visual(torch.ones(1, 2)).sum()
  loss.backward()
  assert model.qwen.model.visual.weight.grad is not None
  optimizer.step()
  optimizer.zero_grad(set_to_none=True)

  assert not torch.allclose(model.qwen.model.visual.weight, before)
  assert model.qwen.model.visual.weight.grad is None


def test_resident_non_backbone_training_selects_qwen_text_modules():
  model = build_tiny_gui_vla_model()
  for parameter in model.qwen.parameters():
    parameter.requires_grad = False

  resident_modules, optimizer = _prepare_resident_visual_training(
    model,
    device=torch.device("cpu"),
    dtype=torch.float32,
    learning_rate=1e-3,
    train_qwen_text_non_backbone=True,
    train_openpilot_visual=False,
    train_qwen_native_visual=False,
  )

  assert "qwen_input_embeddings" in resident_modules
  assert "qwen_lm_head" in resident_modules
  assert all(parameter.requires_grad for parameter in resident_modules.parameters())
  assert any(name.startswith("qwen_input_embeddings.") for name in optimizer.names)
  assert any(name.startswith("qwen_lm_head.") for name in optimizer.names)


def test_train_qwen_schedule_skips_completed_and_resumes_partial_windows(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=6,
    train_layer_window_size=2,
    train_layer_window_steps=3,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 6,
  )
  completed = SimpleNamespace(checkpoint_path=tmp_path / "done.pt", global_step=3)
  partial = SimpleNamespace(checkpoint_path=tmp_path / "partial.pt", global_step=1)
  latest_by_window = {0: completed, 1: partial}
  calls = []

  def fake_find(checkpoint_dir, *, train_window_index, window_size, layer_indices):
    return latest_by_window.get(train_window_index)

  def fake_run(*args, **kwargs):
    calls.append(kwargs)
    return SimpleNamespace(
      checkpoint_paths=(),
      losses=(float(kwargs["train_window_index"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "find_latest_qwen_window_training_checkpoint", fake_find)
  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  result = train_qwen_schedule(
    model_path="model",
    schedule=schedule,
    start_window_index=0,
    window_count=3,
    steps_per_window=3,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    resume_checkpoint_dir=tmp_path,
  )

  assert result.skipped_window_indices == (0,)
  assert result.resumed_checkpoint_paths == (tmp_path / "partial.pt",)
  assert result.window_indices == (0, 1, 2)
  assert [call["train_window_index"] for call in calls] == [1, 2]
  assert calls[0]["resume_from_checkpoint"] == tmp_path / "partial.pt"
  assert calls[1]["resume_from_checkpoint"] is None
  assert calls[0]["metrics_append"] is True
  assert calls[1]["metrics_append"] is True


def test_train_qwen_schedule_passes_shared_master_store_to_windows(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=1,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  calls = []

  def fake_run(*args, **kwargs):
    calls.append(kwargs)
    return SimpleNamespace(
      checkpoint_paths=(),
      losses=(float(kwargs["train_window_index"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  train_qwen_schedule(
    model_path="model",
    schedule=schedule,
    start_window_index=0,
    window_count=2,
    steps_per_window=1,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    master_parameter_store=master_store,
  )

  assert [call["train_window_index"] for call in calls] == [0, 1]
  assert [call["master_parameter_store"] for call in calls] == [master_store, master_store]


def test_qwen_rotating_schedule_consumes_total_steps_and_wraps_windows(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=3,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  calls = []

  def fake_run(*args, **kwargs):
    calls.append(kwargs)
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  result = train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=8,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    master_parameter_store=master_store,
  )

  assert [call["train_window_index"] for call in calls] == [0, 1, 0]
  assert [call["steps"] for call in calls] == [3, 3, 2]
  assert [call["metrics_append"] for call in calls] == [False, True, True]
  assert [call["metrics_step_offset"] for call in calls] == [0, 3, 6]
  assert [call["metrics_epoch_steps"] for call in calls] == [None, None, None]
  assert [call["metrics_target_steps"] for call in calls] == [8, 8, 8]
  assert [call["master_parameter_store"] for call in calls] == [master_store, master_store, master_store]
  assert result.total_steps == 8
  assert result.window_indices == (0, 1, 0)


def test_qwen_rotating_schedule_honors_start_window_index(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=2,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []

  def fake_run(*args, **kwargs):
    del args
    calls.append(kwargs)
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  result = train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=5,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    start_window_index=1,
    device="cpu",
  )

  assert [call["train_window_index"] for call in calls] == [1, 0, 1]
  assert [call["steps"] for call in calls] == [2, 2, 1]
  assert result.window_indices == (1, 0, 1)


def test_qwen_rotating_schedule_trains_resident_non_backbone_on_every_window(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=2,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []

  def fake_run(*args, **kwargs):
    del args
    calls.append(kwargs)
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=5,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    train_openpilot_visual_resident=True,
    device="cpu",
  )

  assert [call["train_window_index"] for call in calls] == [0, 1, 0]
  assert [call["train_resident_non_backbone"] for call in calls] == [True, True, True]
  assert [call["train_openpilot_visual_resident"] for call in calls] == [True, True, True]


def test_qwen_rotating_schedule_carries_reusable_prefix_state_across_segments(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=2,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []
  states = [SimpleNamespace(name=f"state-{index}") for index in range(3)]

  def fake_run(*args, **kwargs):
    del args
    segment_index = len(calls)
    calls.append(kwargs)
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
      final_reusable_prefix_state=states[segment_index],
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=5,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    use_continuous_cache_adapter=True,
  )

  assert [call["train_window_index"] for call in calls] == [0, 1, 0]
  assert [call["steps"] for call in calls] == [2, 2, 1]
  assert [call["initial_reusable_prefix_state"] for call in calls] == [None, states[0], states[1]]


def test_qwen_rotating_schedule_splits_at_epoch_boundaries_without_resetting_window(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=5,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  resident_state = {}
  calls = []
  completed_epochs = []

  def fake_run(*args, **kwargs):
    calls.append(kwargs)
    kwargs["resident_training_state"]["module_state"] = {"memory_encoder.weight": torch.ones(1)}
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  result = train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=6,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    resident_training_state=resident_state,
    epoch_steps=3,
    initial_completed_epochs=2,
    on_epoch_complete=completed_epochs.append,
    use_parameter_transfer_slots=True,
    use_continuous_cache_adapter=True,
    continuous_cache_block_size_tokens=32,
  )

  assert [call["train_window_index"] for call in calls] == [0, 0, 1]
  assert [call["steps"] for call in calls] == [3, 2, 1]
  assert [call["metrics_step_offset"] for call in calls] == [6, 9, 11]
  assert [call["metrics_epoch_steps"] for call in calls] == [3, 3, 3]
  assert [call["metrics_target_steps"] for call in calls] == [12, 12, 12]
  assert [call["resident_training_state"] for call in calls] == [resident_state, resident_state, resident_state]
  assert [call["use_parameter_transfer_slots"] for call in calls] == [True, True, True]
  assert [call["use_continuous_cache_adapter"] for call in calls] == [True, True, True]
  assert [call["continuous_cache_block_size_tokens"] for call in calls] == [32, 32, 32]
  assert completed_epochs == [3, 4]
  assert result.window_indices == (0, 0, 1)


def test_qwen_rotating_schedule_fixed_step_callback_uses_epoch_position(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=4,
    train_layer_window_size=2,
    train_layer_window_steps=10,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 4,
  )
  calls = []
  fixed_saves = []
  completed_epochs = []

  def fake_run(*args, **kwargs):
    calls.append(kwargs)
    return SimpleNamespace(
      train_window_index=kwargs["train_window_index"],
      checkpoint_paths=(),
      losses=(float(kwargs["steps"]),),
      cuda_peak_allocated_gb=0.0,
      device="cpu",
    )

  monkeypatch.setattr(training_mod, "run_qwen_window_training_loop", fake_run)

  result = train_qwen_rotating_schedule(
    model_path="model",
    schedule=schedule,
    total_steps=4,
    text_pair_cycler=object(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    epoch_steps=5,
    initial_completed_epochs=1,
    initial_epoch_step=2,
    on_epoch_complete=completed_epochs.append,
    fixed_step_save_interval_steps=3,
    on_fixed_step_complete=lambda epoch, epoch_step, global_step, cache_state: fixed_saves.append(
      (epoch, epoch_step, global_step, cache_state)
    ),
  )

  assert [call["steps"] for call in calls] == [2, 1, 1]
  assert [call["metrics_step_offset"] for call in calls] == [7, 9, 10]
  assert [call["metrics_append"] for call in calls] == [True, True, True]
  assert fixed_saves == [(1, 4, 9, None)]
  assert completed_epochs == [2]
  assert result.window_indices == (0, 0, 0)


def test_qwen_train_loop_uses_shared_master_store_for_manager_and_optimizer(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  layer0_name = "qwen.model.language_model.layers.0.weight"
  before = master_store.tensor(layer0_name).detach().clone()
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_build_manager(*args, **kwargs):
    captured["override_store"] = kwargs["override_store"]
    captured["use_parameter_transfer_slots"] = kwargs["use_parameter_transfer_slots"]
    captured["parameter_transfer_pool"] = kwargs["parameter_transfer_pool"]
    return FakeClosableManager()

  def fake_train_step(*, cpu_optimizer, **kwargs):
    captured["optimizer_names"] = cpu_optimizer.names
    gradients = {name: torch.ones_like(cpu_optimizer.parameter_store.tensor(name)) for name in cpu_optimizer.names}
    update = cpu_optimizer.apply_gradients(gradients)
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=update,
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)

  run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=1,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    master_parameter_store=master_store,
    use_parameter_transfer_slots=True,
  )

  assert captured["override_store"] is master_store
  assert captured["use_parameter_transfer_slots"] is True
  assert captured["parameter_transfer_pool"] is not None
  assert captured["optimizer_names"] == (layer0_name,)
  assert not torch.allclose(master_store.tensor(layer0_name), before)


def test_qwen_train_loop_can_pass_continuous_cache_adapter_to_train_step(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}
  fake_cache = object()

  def fake_from_config_on_meta(**kwargs):
    model = FakeGuiVLAForResidentCheckpoint()
    model.qwen.model.language_model.config = SimpleNamespace()
    return model

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_build_manager(*args, **kwargs):
    return FakeClosableManager()

  def fake_build_cache(**kwargs):
    captured["cache_builder_kwargs"] = kwargs
    return SimpleNamespace(adapter=fake_cache, full_kv_working_block_table=(5,))

  def fake_train_step(*, cache_params, **kwargs):
    captured["cache_params"] = cache_params
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=1),
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "build_qwen_continuous_cache_adapter", fake_build_cache)
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)

  run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=1,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    master_parameter_store=master_store,
    use_continuous_cache_adapter=True,
    continuous_cache_block_size_tokens=16,
  )

  assert captured["cache_params"] is fake_cache
  assert captured["cache_builder_kwargs"]["suffix_token_count"] == 2
  assert captured["cache_builder_kwargs"]["kv_block_size_tokens"] == 16
  assert captured["cache_builder_kwargs"]["batch_size"] == 1
  assert captured["cache_builder_kwargs"]["layer_types"] == ("linear_attention", "linear_attention")


def test_qwen_train_loop_can_force_openpilot_visual_resident_without_history(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}
  resident_state: dict[str, object] = {}

  def fake_from_config_on_meta(**kwargs):
    captured["materialize_gui_modules"] = kwargs.get("materialize_gui_modules")
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_train_step(*, visual_optimizer, **kwargs):
    captured["visual_optimizer_present"] = visual_optimizer is not None
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=1),
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)

  run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=1,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    master_parameter_store=master_store,
    resident_training_state=resident_state,
    train_openpilot_visual_resident=True,
  )

  assert captured["materialize_gui_modules"] is True
  assert captured["visual_optimizer_present"] is True
  assert "module_state" in resident_state
  assert any(str(name).startswith("memory_encoder.") for name in resident_state["module_state"])
  assert any(str(name).startswith("memory_bridge.") for name in resident_state["module_state"])


def test_qwen_train_loop_prepares_nonzero_session_prefix_before_cache_train_step(monkeypatch, tmp_path):
  master_store = CpuMasterParameterStore.from_model(FakeBackboneParameterRoot(), dtype=torch.float32)
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    model = FakeGuiVLAForResidentCheckpoint()
    model.qwen.model.language_model.config = SimpleNamespace()
    return model

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  class PrefixBatchCycler:
    def batch_for_step(self, step):
      del step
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
      )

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
    )

  def fake_train_step(*, batch, cache_params, **kwargs):
    captured["train_batch"] = batch
    captured["cache_params"] = cache_params
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=1),
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=int(batch.input_ids.shape[1]),
      batch_size=int(batch.input_ids.shape[0]),
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "_prepare_qwen_session_continuous_cache_training_batch", fake_prepare_cache_batch)
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE", "1")

  result = run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=1,
    steps=1,
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    master_parameter_store=master_store,
    text_pair_cycler=PrefixBatchCycler(),
    use_continuous_cache_adapter=True,
    continuous_cache_block_size_tokens=16,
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


def test_qwen_schedule_resume_plan_reports_actions(monkeypatch, tmp_path):
  schedule = TrainingScheduleConfig(
    num_layers=6,
    train_layer_window_size=2,
    train_layer_window_steps=3,
    gpu_resident_chunk_layers=4,
    checkpoint_recompute_layers=4,
    layer_types=("linear_attention",) * 6,
  )
  completed = SimpleNamespace(checkpoint_path=tmp_path / "done.pt", global_step=3)
  partial = SimpleNamespace(checkpoint_path=tmp_path / "partial.pt", global_step=1)
  latest_by_window = {0: completed, 1: partial}

  def fake_find(checkpoint_dir, *, train_window_index, window_size, layer_indices):
    return latest_by_window.get(train_window_index)

  monkeypatch.setattr(training_mod, "find_latest_qwen_window_training_checkpoint", fake_find)

  plan = build_qwen_schedule_resume_plan(
    schedule=schedule,
    start_window_index=0,
    window_count=3,
    steps_per_window=3,
    resume_checkpoint_dir=tmp_path,
  )

  assert plan.window_indices == (0, 1, 2)
  assert [item.action for item in plan.items] == ["skip_completed", "resume", "train"]
  assert [item.remaining_steps for item in plan.items] == [0, 2, 3]
  assert plan.skipped_window_indices == (0,)
  assert plan.resumed_checkpoint_paths == (tmp_path / "partial.pt",)


def test_qwen_train_loop_checkpoint_restores_resident_visual_state(monkeypatch, tmp_path):
  checkpoint_dir = tmp_path / "checkpoints"
  checkpoint_state_seen_by_resume = []

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_load_train_window_store(*args, **kwargs):
    source = torch.nn.Module()
    source.weight = torch.nn.Parameter(torch.ones(2, 2))
    store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
    stats = SimpleNamespace(total_params=4, tensor_count=1, layer_indices=(0, 1))
    return store, stats

  def fake_train_step(*, model, cpu_optimizer, visual_optimizer, batch, **kwargs):
    if visual_optimizer is not None:
      checkpoint_state_seen_by_resume.append(bool(visual_optimizer.state_dict()["state"]))
      visual_optimizer.zero_grad(set_to_none=True)
      visual_loss = sum(parameter.float().sum() for parameter in model.memory_bridge.parameters())
      visual_loss.backward()
      visual_optimizer.step()
      visual_optimizer.zero_grad(set_to_none=True)
    gradients = {"weight": torch.ones_like(cpu_optimizer.parameter_store.tensor("weight"))}
    update = cpu_optimizer.apply_gradients(gradients)
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=update,
      gradient_slots=(),
      resident_update_params=sum(parameter.numel() for parameter in model.memory_bridge.parameters()),
      resident_optimizer_state_tensors=2,
      resident_optimizer_state_numel=8,
      seq_len=int(batch.input_ids.shape[1]),
      batch_size=int(batch.input_ids.shape[0]),
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "_load_train_window_store", fake_load_train_window_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)

  first = run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=2,
    steps=1,
    text_pair_cycler=FakeVisualBatchCycler(),
    checkpoint_dir=checkpoint_dir,
    checkpoint_interval_steps=1,
    metrics_jsonl_path=tmp_path / "first_metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    train_openpilot_visual_resident=True,
  )
  checkpoint_path = first.checkpoint_paths[0]

  import json

  sidecar = json.loads(checkpoint_path.with_suffix(checkpoint_path.suffix + ".metadata.json").read_text(encoding="utf-8"))
  assert sidecar["version"] == 2
  assert sidecar["metadata"]["resident_parameter_names"] == [
    "memory_encoder.weight",
    "memory_bridge.weight",
  ]
  assert sidecar["metadata"]["resident_optimizer_state_tensors"] > 0

  checkpoint_state_seen_by_resume.clear()
  resumed = run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=2,
    steps=2,
    text_pair_cycler=FakeVisualBatchCycler(),
    resume_from_checkpoint=checkpoint_path,
    metrics_jsonl_path=tmp_path / "resume_metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
    train_openpilot_visual_resident=True,
  )

  assert resumed.start_step == 1
  assert resumed.losses == (1.0, 1.0)
  assert checkpoint_state_seen_by_resume == [True]


def test_qwen_train_loop_passes_qat_post_materialize_hook(monkeypatch, tmp_path):
  captured = {}

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_load_train_window_store(*args, **kwargs):
    source = torch.nn.Module()
    source.weight = torch.nn.Parameter(torch.ones(2, 2))
    store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
    stats = SimpleNamespace(total_params=4, tensor_count=1, layer_indices=(0, 1))
    return store, stats

  def fake_build_manager(*args, **kwargs):
    captured.update(kwargs)
    return FakeClosableManager()

  def fake_train_step(*, cpu_optimizer, **kwargs):
    gradients = {"weight": torch.ones_like(cpu_optimizer.parameter_store.tensor("weight"))}
    update = cpu_optimizer.apply_gradients(gradients)
    return _QwenTrainStepInternalResult(
      loss=1.0,
      update=update,
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "_load_train_window_store", fake_load_train_window_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", fake_build_manager)
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)

  run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=2,
    steps=1,
    text_pair_cycler=StaticBatchCycler(),
    qat_routed_experts=True,
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
  )

  assert captured["post_materialize"] is not None


def test_qwen_train_loop_writes_profile_metrics_when_enabled(monkeypatch, tmp_path):
  profile_enabled_values = []

  def fake_from_config_on_meta(**kwargs):
    return FakeGuiVLAForResidentCheckpoint()

  def fake_load_non_backbone(*args, **kwargs):
    return SimpleNamespace(
      stats=SimpleNamespace(materialized_params=0, tensor_count=0),
      store=SimpleNamespace(evict_from_model=lambda *args, **kwargs: None),
      names=(),
    )

  def fake_load_train_window_store(*args, **kwargs):
    source = torch.nn.Module()
    source.weight = torch.nn.Parameter(torch.ones(2, 2))
    store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
    stats = SimpleNamespace(total_params=4, tensor_count=1, layer_indices=(0,))
    return store, stats

  def fake_train_step(*, cpu_optimizer, **kwargs):
    profile_enabled = bool(kwargs.get("profile_enabled"))
    profile_enabled_values.append(profile_enabled)
    gradients = {"weight": torch.ones_like(cpu_optimizer.parameter_store.tensor("weight"))}
    update = cpu_optimizer.apply_gradients(gradients)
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
      update=update,
      gradient_slots=(),
      resident_update_params=0,
      resident_optimizer_state_tensors=0,
      resident_optimizer_state_numel=0,
      seq_len=2,
      batch_size=1,
      profile=profile,
    )

  monkeypatch.setattr(training_mod.GuiVLAModel, "from_config_on_meta", staticmethod(fake_from_config_on_meta))
  monkeypatch.setattr(training_mod, "set_trainability_for_layer_window", lambda *args, **kwargs: None)
  monkeypatch.setattr(training_mod, "load_qwen_non_backbone_resident", fake_load_non_backbone)
  monkeypatch.setattr(training_mod, "_load_train_window_store", fake_load_train_window_store)
  monkeypatch.setattr(training_mod, "build_qwen_safetensors_multi_resident_manager", lambda *args, **kwargs: FakeClosableManager())
  monkeypatch.setattr(training_mod, "_qwen_train_step_once", fake_train_step)
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE", "1")
  monkeypatch.setenv("GUIPILOT_TRAIN_PROFILE_STEPS", "1")

  run_qwen_window_training_loop(
    model_path="fake-model",
    train_window_index=0,
    window_size=1,
    steps=2,
    text_pair_cycler=StaticBatchCycler(),
    metrics_jsonl_path=tmp_path / "metrics.jsonl",
    device="cpu",
    dtype=torch.float32,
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
    self.qwen = SimpleNamespace(model=SimpleNamespace(language_model=FakeQwenTextModel(layer_count=2)))


class FakeGuiVLAWithNativeVisual(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.qwen = SimpleNamespace(model=SimpleNamespace(visual=torch.nn.Linear(2, 2, bias=False)))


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
  def __init__(self, manager, window, gradient_capture=None) -> None:
    self.manager = manager
    self.window = window
    self.gradient_capture = gradient_capture

  def __enter__(self):
    self.manager.events.append(("lazy_enter", torch.is_grad_enabled(), self.window.layer_indices, self.gradient_capture))
    return SimpleNamespace(window=self.window)

  def close(self) -> None:
    self.manager.events.append(("lazy_close", torch.is_grad_enabled(), self.window.index))

  def ensure_module(self, module) -> None:
    self.manager.events.append(("lazy_ensure_module", type(module).__name__))


class FakeLazyMultiResidentManager(FakeMultiResidentManager):
  @property
  def supports_lazy_parameter_buckets(self) -> bool:
    return True

  def lazy_parameter_window(self, window, *, gradient_capture=None):
    self.events.append(("lazy_create", torch.is_grad_enabled(), window.layer_indices, gradient_capture))
    return FakeLazyParameterRuntime(self, window, gradient_capture=gradient_capture)


class FakeGradientCaptureResidentManager:
  def __init__(self, model: torch.nn.Module) -> None:
    self.model = model
    self.events = []
    self.prefetch_enabled = False

  def materialize_layer_window(self, window):
    self.events.append(("materialize", torch.is_grad_enabled(), window.layer_indices))
    names = tuple(f"qwen.model.language_model.layers.{index}.weight" for index in window.layer_indices)
    return SimpleNamespace(window=window, names=names)

  def evict_window(self, window_index):
    self.events.append(("evict", torch.is_grad_enabled(), window_index))
    return None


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
  def batch_for_step(self, step: int):
    return SimpleNamespace(
      input_ids=torch.tensor([[GUI_FRAME_MEMORY_PAD_ID, gui_token_id(11)]], dtype=torch.long),
      labels=torch.tensor([[-100, gui_token_id(11)]], dtype=torch.long),
      attention_mask=torch.ones((1, 2), dtype=torch.long),
      history_clips=torch.zeros((1, 1, 12, 32, 64), dtype=torch.uint8),
    )
