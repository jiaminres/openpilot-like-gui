import torch
from torch import nn
import pytest

from guipilot.training import (
  CpuMasterParameterStore,
  LayerParameterTransferPool,
  LayerWindowResidentManager,
  ParameterBucketResidentManager,
  TrainingScheduleConfig,
)
from guipilot.training.safetensors_manifest import LayerWindowLoadPlan
from guipilot.training.async_pipeline import ParameterStagingBackpressure


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(3)])


class FakeRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeWrappedQwen(nn.Module):
  def __init__(self):
    super().__init__()
    self.model = FakeRoot()
    self.head = nn.Linear(2, 1, bias=False)


class FakeTwoModuleLayer(nn.Module):
  def __init__(self, *, device: str | torch.device | None = None):
    super().__init__()
    self.first = nn.Linear(2, 2, bias=False, device=device)
    self.second = nn.Linear(2, 2, bias=False, device=device)

  def forward(self, value):
    return self.second(self.first(value))


class FakeTwoModuleLanguageModel(nn.Module):
  def __init__(self, *, layer_count: int = 1, device: str | torch.device | None = None):
    super().__init__()
    self.layers = nn.ModuleList(
      FakeTwoModuleLayer(device=device)
      for _index in range(layer_count)
    )


class FakeTwoModuleRoot(nn.Module):
  def __init__(self, *, layer_count: int = 1, device: str | torch.device | None = None):
    super().__init__()
    self.language_model = FakeTwoModuleLanguageModel(
      layer_count=layer_count,
      device=device,
    )


class FakeTwoModuleWrappedQwen(nn.Module):
  def __init__(self, *, layer_count: int = 1, device: str | torch.device | None = None):
    super().__init__()
    self.model = FakeTwoModuleRoot(layer_count=layer_count, device=device)


def make_schedule() -> TrainingScheduleConfig:
  return TrainingScheduleConfig(
    num_layers=3,
    resident_bucket_slots=2,
    checkpoint_recompute_layers=4,
    gradient_accumulation_steps=1,
    layer_types=("linear_attention", "linear_attention", "full_attention"),
  )


def make_store_factory(source_model: nn.Module):
  def factory(window):
    full_store = CpuMasterParameterStore.from_model(source_model, dtype=torch.float32)
    names = full_store.names_for_layers(window.layer_indices)
    tensors = {name: full_store.tensor(name).clone() for name in names}
    specs = {name: full_store.spec(name) for name in names}
    store = CpuMasterParameterStore(tensors, specs)
    plan = LayerWindowLoadPlan(
      layer_indices=window.layer_indices,
      tensor_count=len(names),
      shard_files=("fake.safetensors",),
      total_params=sum(store.spec(name).numel for name in names),
      total_bytes=sum(store.spec(name).numel * 4 for name in names),
      qat_target_tensors=0,
      qat_target_params=0,
    )
    return store, plan

  return factory


def make_one_layer_schedule() -> TrainingScheduleConfig:
  return TrainingScheduleConfig(
    num_layers=1,
    resident_bucket_slots=2,
    checkpoint_recompute_layers=4,
    gradient_accumulation_steps=1,
    layer_types=("linear_attention",),
  )


def make_bucket_store(source_model: nn.Module) -> CpuMasterParameterStore:
  return CpuMasterParameterStore.from_model(
    source_model,
    dtype=torch.float32,
    bucket_max_bytes=16,
  )


def test_resident_manager_materializes_and_evicts_window():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = LayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  active = manager.materialize_window(0)
  name = "model.language_model.layers.0.weight"

  assert active.window.index == 0
  assert active.stats.tensor_count == 1
  assert dict(target.named_parameters())[name].is_meta is False

  stats = manager.evict_active()

  assert stats is not None
  assert stats.evict_seconds >= 0
  assert manager.active is None
  assert dict(target.named_parameters())[name].is_meta is True


def test_resident_manager_can_materialize_with_parameter_transfer_slots():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(6.0)
  manager = LayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
  )

  active = manager.materialize_window(0)
  name = "model.language_model.layers.0.weight"
  parameter = dict(target.named_parameters())[name]

  assert active.transfer_pool is not None
  assert len(active.transfer_results) == 1
  assert torch.equal(parameter.detach(), torch.full((2, 2), 6.0))
  result = active.transfer_results[0]
  slot_storage = active.transfer_pool._slot_storage[result.slot_id]
  parameter_offset = result.specs[0].offset_bytes
  assert parameter.detach().data_ptr() == slot_storage.data_ptr() + parameter_offset

  manager.evict_active()
  assert dict(target.named_parameters())[name].is_meta is True
  assert active.transfer_pool._closed is True


def test_resident_manager_reuses_shared_parameter_transfer_slot_after_evict():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(4.0)
    source.model.language_model.layers[1].weight.fill_(5.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=16,
    device="cpu",
  )
  manager = LayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    parameter_transfer_pool=transfer_pool,
  )

  first = manager.materialize_window(0)
  first_slot_id = first.transfer_results[0].slot_id
  manager.evict_active()
  second = manager.materialize_window(1)

  assert second.transfer_pool is transfer_pool
  assert second.transfer_results[0].slot_id == first_slot_id
  assert torch.equal(
    dict(target.named_parameters())["model.language_model.layers.1.weight"].detach(),
    torch.full((2, 2), 5.0),
  )


def test_resident_manager_switches_windows_by_evicting_previous():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = LayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  manager.materialize_window(0)
  manager.materialize_window(1)

  params = dict(target.named_parameters())
  assert params["model.language_model.layers.0.weight"].is_meta is True
  assert params["model.language_model.layers.1.weight"].is_meta is False
  assert manager.active is not None
  assert manager.active.window.index == 1


def test_resident_manager_ensure_layer_resident_reuses_active_window():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = LayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  first = manager.ensure_layer_resident(0)
  second = manager.ensure_layer_resident(0)

  assert first is second
  assert manager.active is first


def test_resident_manager_rejects_window_switch_without_evict():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = LayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  manager.materialize_window(0)

  try:
    manager.materialize_window(1, evict_existing=False)
  except RuntimeError as exc:
    assert "already resident" in str(exc)
  else:
    raise AssertionError("Expected resident manager to reject overlapping windows")


def test_resident_manager_syncs_active_window_to_cpu_store():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = LayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  active = manager.materialize_window(0)
  name = "model.language_model.layers.0.weight"
  with torch.no_grad():
    dict(target.named_parameters())[name].fill_(9.0)

  manager.sync_active_to_cpu()

  assert torch.allclose(active.store.tensor(name), torch.full((2, 2), 9.0))
  assert active.stats.sync_seconds >= 0


def test_resident_manager_runs_post_materialize_hook_on_working_copy_only():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  seen = []

  def hook(model, window, names):
    seen.append((window.index, names))
    with torch.no_grad():
      dict(model.named_parameters())[names[0]].fill_(7.0)

  manager = LayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    post_materialize=hook,
  )

  active = manager.materialize_window(0)
  name = "model.language_model.layers.0.weight"

  assert seen == [(0, (name,))]
  assert torch.allclose(dict(target.named_parameters())[name], torch.full((2, 2), 7.0))
  assert not torch.allclose(active.store.tensor(name), torch.full((2, 2), 7.0))


def make_global_parameter_manager(*, layer_count: int = 1, slot_count: int = 2):
  source = FakeTwoModuleWrappedQwen(layer_count=layer_count)
  target = FakeTwoModuleWrappedQwen(layer_count=layer_count, device="meta")
  store = make_bucket_store(source)
  schedule = TrainingScheduleConfig(
    num_layers=layer_count,
    resident_bucket_slots=slot_count,
    checkpoint_recompute_layers=1,
    gradient_accumulation_steps=1,
    layer_types=("linear_attention",) * layer_count,
  )
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=slot_count,
    max_bucket_bytes=16,
    device="cpu",
  )
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    store,
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  return source, target, store, transfer_pool, manager


def test_global_parameter_manager_rolls_no_grad_forward_with_one_slot_and_persistent_hooks():
  source, target, _store, transfer_pool, manager = make_global_parameter_manager(
    slot_count=1,
  )
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.fill_(2.0)
    source.model.language_model.layers[0].second.weight.fill_(3.0)

  # Store 在 helper 构造时已经复制参数，因此同步写入测试值。
  manager.backbone_store.tensor(
    "model.language_model.layers.0.first.weight"
  ).fill_(2.0)
  manager.backbone_store.tensor(
    "model.language_model.layers.0.second.weight"
  ).fill_(3.0)

  first = target.model.language_model.layers[0].first
  second = target.model.language_model.layers[0].second
  persistent_hook_count = manager.persistent_hook_count

  with manager.parameter_execution((0,), retain_for_backward=False):
    with torch.no_grad():
      first_output = first(torch.eye(2))
      second_output = second(first_output)

  assert torch.equal(first_output, torch.full((2, 2), 2.0))
  assert torch.equal(second_output, torch.full((2, 2), 12.0))
  assert transfer_pool.free_parameter_slots == 1
  assert all(parameter.is_meta for parameter in target.parameters())
  assert manager.persistent_hook_count == persistent_hook_count == 4
  assert first._forward_pre_hooks and first._backward_hooks
  assert second._forward_pre_hooks and second._backward_hooks

  # 第二次执行复用同一套 Module Hook 和同一块参数 Ring。
  with manager.parameter_execution((0,), retain_for_backward=False):
    with torch.no_grad():
      second_output = second(first(torch.eye(2)))
  assert torch.equal(second_output, torch.full((2, 2), 12.0))
  assert manager.persistent_hook_count == persistent_hook_count

  manager.close()
  assert not first._forward_pre_hooks and not first._backward_hooks
  assert not second._forward_pre_hooks and not second._backward_hooks


def test_global_parameter_manager_does_not_wait_twice_when_releasing_consumed_buckets(
    monkeypatch,
):
  _source, target, store, _transfer_pool, manager = make_global_parameter_manager()
  waited_bucket_indices = []
  original_wait_ready = manager.parameter_transfer_pool.wait_ready

  def record_wait_ready(result):
    waited_bucket_indices.append(result.bucket_index)
    original_wait_ready(result)

  monkeypatch.setattr(
    manager.parameter_transfer_pool,
    "wait_ready",
    record_wait_ready,
  )

  with manager.parameter_execution((0,), retain_for_backward=False):
    with torch.no_grad():
      target.model.language_model.layers[0](torch.eye(2))

  expected_bucket_indices = store.bucket_indices_for_layers((0,))
  assert len(waited_bucket_indices) == len(expected_bucket_indices)
  assert set(waited_bucket_indices) == set(expected_bucket_indices)
  manager.close()


def test_global_parameter_manager_waits_for_unconsumed_prefetch_before_release(
    monkeypatch,
):
  _source, _target, store, _transfer_pool, manager = make_global_parameter_manager()
  waited_bucket_indices = []
  original_wait_ready = manager.parameter_transfer_pool.wait_ready

  def record_wait_ready(result):
    waited_bucket_indices.append(result.bucket_index)
    original_wait_ready(result)

  monkeypatch.setattr(
    manager.parameter_transfer_pool,
    "wait_ready",
    record_wait_ready,
  )

  execution = manager.parameter_execution((0,), retain_for_backward=False)
  execution.__enter__()
  manager.reset_execution_state()

  expected_bucket_indices = store.bucket_indices_for_layers((0,))
  assert len(waited_bucket_indices) == len(expected_bucket_indices)
  assert set(waited_bucket_indices) == set(expected_bucket_indices)
  manager.close()


def test_global_parameter_manager_reset_returns_slots_without_removing_hooks():
  _source, target, _store, transfer_pool, manager = make_global_parameter_manager(
    slot_count=1,
  )
  first = target.model.language_model.layers[0].first
  hook_count = manager.persistent_hook_count

  execution = manager.parameter_execution((0,), retain_for_backward=False)
  execution.__enter__()
  assert transfer_pool.free_parameter_slots == 0

  manager.reset_execution_state()

  assert transfer_pool.free_parameter_slots == 1
  assert manager.persistent_hook_count == hook_count
  assert first._forward_pre_hooks and first._backward_hooks
  assert all(parameter.is_meta for parameter in target.parameters())
  manager.close()


def test_global_parameter_manager_rejects_bucket_request_outside_prefetch_order():
  _source, target, store, transfer_pool, manager = make_global_parameter_manager(
    layer_count=2,
    slot_count=2,
  )
  bucket_indices = store.visible_bucket_indices()
  assert len(bucket_indices) >= 3

  with pytest.raises(RuntimeError, match="ordered parameter prefetch invariant violated"):
    with manager.parameter_execution((0, 1), retain_for_backward=False) as execution:
      # 初始预取严格占用前两个槽位；跳过第二个 Bucket 访问第三个表示实际执行顺序与布局不一致。
      execution.ensure_buckets((bucket_indices[0], bucket_indices[2]))

  assert transfer_pool.free_parameter_slots == 2
  assert all(parameter.is_meta for parameter in target.parameters())
  manager.close()


@pytest.mark.parametrize("retain_for_backward", [False, True])
def test_staging_backpressure_defers_prefetch_without_skipping_bucket_or_gradient(
    monkeypatch, retain_for_backward,
):
  _source, target, store, pool, manager = make_global_parameter_manager()
  for parameter in target.parameters():
    parameter.requires_grad_(False)
  bucket_indices = store.bucket_indices_for_layers((0,))
  original_copy = pool._copy_bucket_storage_to_slot
  calls = []
  staging_busy = True

  def copy_with_staging_backpressure(*args, **kwargs):
    nonlocal staging_busy
    calls.append(kwargs["block"])
    if staging_busy and not kwargs["block"]:
      raise ParameterStagingBackpressure("in-flight DMA")
    staging_busy = False
    return original_copy(*args, **kwargs)

  monkeypatch.setattr(pool, "_copy_bucket_storage_to_slot", copy_with_staging_backpressure)
  value = torch.eye(2, requires_grad=retain_for_backward)
  with manager.parameter_execution((0,), retain_for_backward=retain_for_backward) as execution:
    # Initial prefetch found a free GPU slot but no reusable CPU staging slot.
    assert execution._prefetch_cursor_position == 0
    assert not manager.submitted_bucket_indices
    assert pool.free_parameter_slots == pool.bucket_slot_count
    output = target.model.language_model.layers[0](value)
    assert execution._prefetch_cursor_position == len(bucket_indices)

  assert calls[:2] == [False, True]
  if retain_for_backward:
    output.sum().backward()
    assert value.grad is not None and torch.count_nonzero(value.grad)
  assert pool.free_parameter_slots == pool.bucket_slot_count
  manager.close()


def test_global_parameter_manager_retains_recompute_buckets_until_backward():
  _source, target, _store, transfer_pool, manager = make_global_parameter_manager()
  for parameter in target.parameters():
    parameter.requires_grad_(False)

  value = torch.eye(2, requires_grad=True)
  with manager.parameter_execution((0,), retain_for_backward=True):
    output = target.model.language_model.layers[0](value)

  assert transfer_pool.free_parameter_slots == 0
  output.sum().backward()

  assert value.grad is not None
  assert transfer_pool.free_parameter_slots == 2
  assert all(parameter.is_meta for parameter in target.parameters())
  manager.close()


def test_global_parameter_manager_prefetches_next_backward_segment_into_released_slots():
  _source, target, store, transfer_pool, manager = make_global_parameter_manager(
    layer_count=2,
    slot_count=3,
  )
  for parameter in target.parameters():
    parameter.requires_grad_(False)

  layer_zero_buckets = store.bucket_indices_for_layers((0,))
  value = torch.eye(2, requires_grad=True)
  with manager.parameter_execution(
      (1,),
      retain_for_backward=True,
      prefetch_layer_indices=(0,),
  ):
    output = target.model.language_model.layers[1](value)

  output.sum().backward()

  # 当前段 Backward 释放出的槽位已经被前一段参数占用，不需要等待整段淘汰后再开始 H2D。
  assert set(manager.submitted_bucket_indices) == set(layer_zero_buckets)
  assert transfer_pool.free_parameter_slots == 1

  next_value = torch.eye(2, requires_grad=True)
  with manager.parameter_execution((0,), retain_for_backward=True):
    next_output = target.model.language_model.layers[0](next_value)
  next_output.sum().backward()

  assert next_value.grad is not None
  assert transfer_pool.free_parameter_slots == 3
  manager.close()


def test_backward_prefetch_staging_backpressure_recovers_in_next_execution(monkeypatch):
  _source, target, store, pool, manager = make_global_parameter_manager(
    layer_count=2, slot_count=2,
  )
  for parameter in target.parameters():
    parameter.requires_grad_(False)
  value = torch.eye(2, requires_grad=True)
  execution = manager.parameter_execution(
    (1,), retain_for_backward=True, prefetch_layer_indices=(0,),
  )
  with execution:
    output = target.model.language_model.layers[1](value)

  original_copy = pool._copy_bucket_storage_to_slot
  blocked_calls = []

  def staging_busy(*args, **kwargs):
    if not kwargs["block"]:
      blocked_calls.append(True)
      raise ParameterStagingBackpressure("in-flight DMA")
    return original_copy(*args, **kwargs)

  monkeypatch.setattr(pool, "_copy_bucket_storage_to_slot", staging_busy)
  output.sum().backward()
  assert blocked_calls
  assert pool.free_parameter_slots == 2
  assert not manager.submitted_bucket_indices
  assert execution._prefetch_cursor_position == len(store.bucket_indices_for_layers((1,)))

  next_value = torch.eye(2, requires_grad=True)
  with manager.parameter_execution((0,), retain_for_backward=True):
    next_output = target.model.language_model.layers[0](next_value)
  next_output.sum().backward()
  assert next_value.grad is not None and torch.count_nonzero(next_value.grad)
  assert pool.free_parameter_slots == 2
  manager.close()


def test_global_parameter_execution_enter_failure_recovers_partially_loaded_slots(monkeypatch):
  _source, target, _store, transfer_pool, manager = make_global_parameter_manager()
  original_start = manager.start_bucket_transfer
  calls = 0

  def fail_second_transfer(bucket_index: int, *, block: bool):
    nonlocal calls
    calls += 1
    if calls == 2:
      raise RuntimeError("injected transfer failure")
    return original_start(bucket_index, block=block)

  monkeypatch.setattr(manager, "start_bucket_transfer", fail_second_transfer)

  with pytest.raises(RuntimeError, match="injected transfer failure"):
    manager.parameter_execution((0,), retain_for_backward=False).__enter__()

  assert transfer_pool.free_parameter_slots == 2
  assert manager._active_forward_execution is None
  assert all(parameter.is_meta for parameter in target.parameters())
  manager.close()
