import pytest
import torch
from torch import nn

from guipilot.training import (
  CpuMasterParameterStore,
  LayerParameterTransferPool,
  LayerWindowResidentManager,
  MultiLayerWindowResidentManager,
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
    train_layer_window_size=1,
    train_layer_window_steps=1,
    gradient_bucket_layers=4,
    gpu_resident_chunk_layers=4,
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
    train_layer_window_size=1,
    train_layer_window_steps=1,
    gradient_bucket_layers=4,
    gpu_resident_chunk_layers=4,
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
    use_parameter_transfer_slots=True,
  )

  active = manager.materialize_window(0)
  name = "model.language_model.layers.0.weight"
  parameter = dict(target.named_parameters())[name]

  assert active.transfer_pool is not None
  assert len(active.transfer_results) == 1
  assert torch.equal(parameter.detach(), torch.full((2, 2), 6.0))
  assert parameter.detach().data_ptr() == active.transfer_pool.slot_view(
    active.transfer_results[0].slot.slot_id,
    active.transfer_results[0].specs[0],
  ).data_ptr()

  manager.evict_active()
  assert dict(target.named_parameters())[name].is_meta is True


def test_resident_manager_reuses_shared_parameter_transfer_slot_after_evict():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(4.0)
    source.model.language_model.layers[1].weight.fill_(5.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  manager = LayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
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


def test_resident_manager_rejects_window_over_materialized_limit():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  target.model.language_model.layers[0] = nn.Linear(2, 2, bias=False, device="meta")
  manager = LayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    max_materialized_bytes=1,
  )

  try:
    manager.materialize_window(0)
  except RuntimeError as exc:
    assert "exceeds configured materialized limit" in str(exc)
  else:
    raise AssertionError("Expected resident manager to reject over-budget window")

  assert manager.active is None
  assert dict(target.named_parameters())["model.language_model.layers.0.weight"].is_meta is True


def test_multi_resident_manager_keeps_multiple_windows_resident():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  target.model.language_model.layers[0] = nn.Linear(2, 2, bias=False, device="meta")
  target.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")
  manager = MultiLayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  manager.materialize_window(0)
  manager.materialize_window(1)

  params = dict(target.named_parameters())
  assert manager.active_windows == (0, 1)
  assert params["model.language_model.layers.0.weight"].is_meta is False
  assert params["model.language_model.layers.1.weight"].is_meta is False

  manager.evict_window(1)

  params = dict(target.named_parameters())
  assert manager.active_windows == (0,)
  assert params["model.language_model.layers.0.weight"].is_meta is False
  assert params["model.language_model.layers.1.weight"].is_meta is True


def test_multi_resident_manager_can_use_parameter_transfer_slots():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(2.0)
    source.model.language_model.layers[1].weight.fill_(3.0)
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
  )

  first = manager.materialize_window(0)
  second = manager.materialize_window(1)

  assert first.transfer_pool is not None
  assert second.transfer_pool is not None
  assert torch.equal(dict(target.named_parameters())["model.language_model.layers.0.weight"].detach(), torch.full((2, 2), 2.0))
  assert torch.equal(dict(target.named_parameters())["model.language_model.layers.1.weight"].detach(), torch.full((2, 2), 3.0))


def test_multi_resident_manager_reuses_shared_parameter_transfer_slot_after_evict():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(2.0)
    source.model.language_model.layers[1].weight.fill_(3.0)
    source.model.language_model.layers[2].weight.fill_(8.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=2,
    max_layer_bytes=16,
    device="cpu",
  )
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )

  first = manager.materialize_window(0)
  second = manager.materialize_window(1)
  first_slot_id = first.transfer_results[0].slot.slot_id
  assert second.transfer_results[0].slot.slot_id != first_slot_id

  manager.evict_window(0)
  third = manager.materialize_window(2)

  assert third.transfer_pool is transfer_pool
  assert third.transfer_results[0].slot.slot_id == first_slot_id
  assert torch.equal(
    dict(target.named_parameters())["model.language_model.layers.2.weight"].detach(),
    torch.full((2, 2), 8.0),
  )


def test_multi_resident_manager_prefetches_and_materializes_shared_slot():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(9.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )

  prefetched = manager.prefetch_layer_window(make_schedule().windows()[0])

  assert manager.active_windows == ()
  assert manager.prefetched_windows == (0,)
  assert prefetched.transfer_pool is transfer_pool

  active = manager.materialize_window(0)

  assert active is prefetched
  assert manager.active_windows == (0,)
  assert manager.prefetched_windows == ()
  assert torch.equal(
    dict(target.named_parameters())["model.language_model.layers.0.weight"].detach(),
    torch.full((2, 2), 9.0),
  )


def test_multi_resident_manager_lazy_bucket_window_rolls_forward_chain_to_slot_limit():
  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.fill_(2.0)
    source.model.language_model.layers[0].second.weight.fill_(3.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = MultiLayerWindowResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )

  with manager.lazy_parameter_window(schedule.windows()[0]) as active:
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


def test_lazy_bucket_window_reloads_saved_bucket_for_backward_then_releases():
  class CallbackGradientCapture:
    def __init__(self) -> None:
      self.callbacks: dict[int, object] = {}
      self.handles = []
      self.registered: set[int] = set()
      self.completed: list[int] = []

    def register_bucket_complete_callback(self, bucket_index: int, callback) -> None:
      self.callbacks[int(bucket_index)] = callback

    def register_active_window(self, model: nn.Module, active) -> None:
      params = dict(model.named_parameters())
      for name in active.names:
        parameter = params[name]
        if parameter.is_meta or id(parameter) in self.registered:
          continue
        self.registered.add(id(parameter))
        bucket_index = active.store.bucket_layout.specs_by_name[name].bucket_index

        def hook(grad, bucket_index=bucket_index):
          self.completed.append(int(bucket_index))
          callback = self.callbacks.get(int(bucket_index))
          if callback is not None:
            callback()
          return grad

        self.handles.append(parameter.register_hook(hook))

  source = FakeTwoModuleWrappedQwen()
  target = FakeTwoModuleWrappedQwen(device="meta")
  with torch.no_grad():
    source.model.language_model.layers[0].first.weight.copy_(torch.eye(2) * 2.0)
    source.model.language_model.layers[0].second.weight.copy_(torch.eye(2) * 3.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  schedule = make_one_layer_schedule()
  manager = MultiLayerWindowResidentManager(
    target,
    schedule,
    make_bucket_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )
  capture = CallbackGradientCapture()
  runtime = manager.lazy_parameter_window(schedule.windows()[0], gradient_capture=capture)
  runtime.__enter__()

  value = torch.eye(2, requires_grad=True)
  with runtime.saved_tensors_context():
    hidden = target.model.language_model.layers[0].first(value)
    assert dict(target.named_parameters())["model.language_model.layers.0.first.weight"].is_meta is False
    output = target.model.language_model.layers[0].second(hidden)
    params = dict(target.named_parameters())
    assert params["model.language_model.layers.0.first.weight"].is_meta
    assert params["model.language_model.layers.0.second.weight"].is_meta is False

  runtime.close()
  assert manager.active_windows == (0,)
  assert dict(target.named_parameters())["model.language_model.layers.0.second.weight"].is_meta

  output.sum().backward()

  assert manager.active_windows == ()
  assert set(capture.completed) == set(capture.callbacks)
  params = dict(target.named_parameters())
  assert params["model.language_model.layers.0.first.weight"].is_meta
  assert params["model.language_model.layers.0.second.weight"].is_meta


def test_multi_resident_manager_close_releases_prefetched_slot():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[1].weight.fill_(5.0)
  transfer_pool = LayerParameterTransferPool(
    target,
    capacity_layers=1,
    max_layer_bytes=16,
    device="cpu",
  )
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
    parameter_transfer_pool=transfer_pool,
  )

  prefetched = manager.prefetch_layer_window(make_schedule().windows()[0])
  slot_id = prefetched.transfer_results[0].slot.slot_id
  manager.close()
  active = manager.materialize_window(1)

  assert manager.prefetched_windows == ()
  assert active.transfer_results[0].slot.slot_id == slot_id
  assert torch.equal(
    dict(target.named_parameters())["model.language_model.layers.1.weight"].detach(),
    torch.full((2, 2), 5.0),
  )


def test_multi_resident_manager_prefetch_requires_shared_transfer_pool():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    use_parameter_transfer_slots=True,
  )

  with pytest.raises(RuntimeError, match="Layer prefetch requires"):
    manager.prefetch_layer_window(make_schedule().windows()[0])


def test_multi_resident_manager_evict_except_keeps_train_window():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  for index in range(3):
    target.model.language_model.layers[index] = nn.Linear(2, 2, bias=False, device="meta")
  manager = MultiLayerWindowResidentManager(target, make_schedule(), make_store_factory(source), device="cpu", dtype=torch.float32)

  manager.materialize_window(0)
  manager.materialize_window(1)
  manager.materialize_window(2)

  evicted = manager.evict_except({1})

  assert tuple(stats.window_index for stats in evicted) == (0, 2)
  assert manager.active_windows == (1,)
  assert dict(target.named_parameters())["model.language_model.layers.1.weight"].is_meta is False


def test_multi_resident_manager_enforces_total_materialized_limit():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  target.model.language_model.layers[0] = nn.Linear(2, 2, bias=False, device="meta")
  target.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")
  manager = MultiLayerWindowResidentManager(
    target,
    make_schedule(),
    make_store_factory(source),
    device="cpu",
    dtype=torch.float32,
    max_materialized_bytes=16,
  )

  manager.materialize_window(0)
  try:
    manager.materialize_window(1)
  except RuntimeError as exc:
    assert "Resident windows exceed configured materialized limit" in str(exc)
  else:
    raise AssertionError("Expected total resident limit to reject second window")

  assert manager.active_windows == (0,)
