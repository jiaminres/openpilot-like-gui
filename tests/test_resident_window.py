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
  def __init__(self, *, device: str | torch.device | None = None):
    super().__init__()
    self.layers = nn.ModuleList([FakeTwoModuleLayer(device=device)])


class FakeTwoModuleRoot(nn.Module):
  def __init__(self, *, device: str | torch.device | None = None):
    super().__init__()
    self.language_model = FakeTwoModuleLanguageModel(device=device)


class FakeTwoModuleWrappedQwen(nn.Module):
  def __init__(self, *, device: str | torch.device | None = None):
    super().__init__()
    self.model = FakeTwoModuleRoot(device=device)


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


def make_bucket_store_factory(source_model: nn.Module):
  def factory(window):
    full_store = CpuMasterParameterStore.from_model(
      source_model,
      dtype=torch.float32,
      bucket_max_bytes=16,
    )
    names = full_store.names_for_layers(window.layer_indices)
    store = full_store.subset(names)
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
  slot_storage = active.transfer_pool._slot_storage[result.slot.slot_id]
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
  first_slot_id = first.transfer_results[0].slot.slot_id
  manager.evict_active()
  second = manager.materialize_window(1)

  assert second.transfer_pool is transfer_pool
  assert second.transfer_results[0].slot.slot_id == first_slot_id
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


def test_parameter_bucket_manager_rolls_no_grad_forward_with_one_slot():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.fill_(2.0)
    source.model.language_model.layers[0].second.weight.fill_(3.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )

  with manager.parameter_bucket_window(schedule.windows()[0]) as active:
    params = dict(target.named_parameters())
    assert len(active.transfer_results) == 1
    assert params["model.language_model.layers.0.first.weight"].is_meta is False
    assert params["model.language_model.layers.0.second.weight"].is_meta

    with torch.no_grad():
      first_output = target.model.language_model.layers[0].first(torch.eye(2))

    params = dict(target.named_parameters())
    assert torch.equal(first_output, torch.full((2, 2), 2.0))
    assert params["model.language_model.layers.0.first.weight"].is_meta is False

    with torch.no_grad():
      second_output = target.model.language_model.layers[0].second(first_output)

    params = dict(target.named_parameters())
    assert torch.equal(second_output, torch.full((2, 2), 12.0))
    assert params["model.language_model.layers.0.first.weight"].is_meta
    assert params["model.language_model.layers.0.second.weight"].is_meta is False

  params = dict(target.named_parameters())
  assert params["model.language_model.layers.0.first.weight"].is_meta
  assert params["model.language_model.layers.0.second.weight"].is_meta
  assert transfer_pool.free_parameter_slots == 1


def test_parameter_bucket_manager_close_aborts_active_window():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )

  runtime = manager.parameter_bucket_window(schedule.windows()[0])
  runtime.__enter__()

  assert transfer_pool.free_parameter_slots == 0
  manager.close()

  params = dict(target.named_parameters())
  assert transfer_pool.free_parameter_slots == 1
  assert params["model.language_model.layers.0.first.weight"].is_meta
  assert params["model.language_model.layers.0.second.weight"].is_meta
  assert not target.model.language_model.layers[0].first._forward_pre_hooks
  assert not target.model.language_model.layers[0].second._forward_pre_hooks


def test_parameter_bucket_manager_close_attempts_every_active_window():
  class FakeContext:
    def __init__(self, *, fail: bool = False):
      self.fail = fail
      self.abort_calls = 0

    def abort(self):
      self.abort_calls += 1
      if self.fail:
        raise RuntimeError("injected abort failure")

  first = FakeContext(fail=True)
  second = FakeContext()
  manager = object.__new__(ParameterBucketResidentManager)
  manager._active_contexts = {0: first, 1: second}

  with pytest.raises(RuntimeError, match="Failed to close 1 resident parameter window"):
    manager.close()

  assert first.abort_calls == 1
  assert second.abort_calls == 1


def test_parameter_bucket_window_enter_preserves_primary_error_when_abort_fails(monkeypatch):
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])

  def fail_registration() -> None:
    raise RuntimeError("injected registration failure")

  def fail_abort() -> None:
    raise RuntimeError("injected abort failure")

  monkeypatch.setattr(runtime, "_register_module_pre_hooks", fail_registration)
  monkeypatch.setattr(runtime, "abort", fail_abort)

  with pytest.raises(RuntimeError, match="injected registration failure"):
    runtime.__enter__()


def test_parameter_bucket_window_abort_attempts_every_loaded_bucket():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])
  runtime.__enter__()
  bucket_indices = tuple(runtime._results_by_bucket)
  assert len(bucket_indices) == 2

  original_release_bucket = runtime._release_bucket
  release_calls: list[int] = []

  def fail_first_bucket(bucket_index: int) -> None:
    release_calls.append(bucket_index)
    if bucket_index == bucket_indices[0]:
      raise RuntimeError("injected bucket release failure")
    original_release_bucket(bucket_index)

  runtime._release_bucket = fail_first_bucket
  with pytest.raises(RuntimeError, match="Failed to fully abort resident parameter window"):
    runtime.abort()

  assert release_calls == list(bucket_indices)
  assert tuple(runtime._results_by_bucket) == (bucket_indices[0],)

  # 恢复真实释放函数后再次 abort，验证失败 bucket 和上下文仍可被完整回收。
  runtime._release_bucket = original_release_bucket
  runtime.abort()
  assert transfer_pool.free_parameter_slots == 2
  assert not manager._active_contexts


def test_parameter_bucket_manager_retains_slots_until_backward_finishes():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  for parameter in target.parameters():
    parameter.requires_grad_(False)
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.fill_(2.0)
    source.model.language_model.layers[0].second.weight.fill_(3.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])

  with runtime:
    value = torch.eye(2, requires_grad=True)
    with runtime.backward_bucket_lifetime():
      output = target.model.language_model.layers[0](value)

  assert transfer_pool.free_parameter_slots == 0
  output.sum().backward()

  params = dict(target.named_parameters())
  assert transfer_pool.free_parameter_slots == 2
  assert value.grad is not None
  assert params["model.language_model.layers.0.first.weight"].is_meta
  assert params["model.language_model.layers.0.second.weight"].is_meta


def test_parameter_bucket_manager_retains_manually_accessed_module_until_input_backward():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  for parameter in target.parameters():
    parameter.requires_grad_(False)
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.fill_(2.0)
    source.model.language_model.layers[0].second.weight.fill_(3.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])

  with runtime:
    value = torch.eye(2, requires_grad=True)
    first = target.model.language_model.layers[0].first
    with runtime.backward_bucket_lifetime():
      runtime.ensure_module(first)
      runtime.defer_modules_until_tensor_backward((first,), value)
      output = value @ first.weight

  assert transfer_pool.free_parameter_slots == 1
  assert not dict(target.named_parameters())["model.language_model.layers.0.first.weight"].is_meta

  output.sum().backward()

  params = dict(target.named_parameters())
  assert transfer_pool.free_parameter_slots == 2
  assert value.grad is not None
  assert params["model.language_model.layers.0.first.weight"].is_meta
  assert params["model.language_model.layers.0.second.weight"].is_meta


def test_parameter_bucket_window_preserves_training_error_when_exit_cleanup_fails(monkeypatch):
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])
  original_close = runtime.close

  def fail_close():
    raise RuntimeError("injected close failure")

  monkeypatch.setattr(runtime, "close", fail_close)
  with pytest.raises(ValueError, match="primary training failure") as raised:
    with runtime:
      raise ValueError("primary training failure")

  assert any("injected close failure" in note for note in raised.value.__notes__)

  monkeypatch.setattr(runtime, "close", original_close)
  runtime.abort()


def test_backward_bucket_lifetime_resets_for_base_exception():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  transfer_pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = ParameterBucketResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    parameter_transfer_pool=transfer_pool,
  )
  runtime = manager.parameter_bucket_window(schedule.windows()[0])

  with pytest.raises(KeyboardInterrupt):
    with runtime.backward_bucket_lifetime():
      raise KeyboardInterrupt

  assert runtime._release_by_backward_hooks is False
