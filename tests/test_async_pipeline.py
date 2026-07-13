import pytest
import torch
from torch import nn

from guipilot.training import (
  CpuMasterParameterStore,
  LayerParameterSlotPool,
  LayerParameterTransferPool,
  LayerSlotStatus,
  PinnedTensorStagingBuffer,
)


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


class CountingReadyEvent:
  def __init__(self):
    self.wait_count = 0

  def wait(self):
    self.wait_count += 1


class FailingReadyEvent:
  def wait(self):
    raise RuntimeError("reuse event failed")


class TwoParameterSource(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.ones((2, 2)))
    self.bias = nn.Parameter(torch.ones((2,)))


class WeightOnlyTarget(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros((2, 2)))


def test_layer_parameter_slot_pool_enforces_lifecycle_and_recycles():
  pool = LayerParameterSlotPool(bucket_slot_count=1)

  slot = pool.acquire_for_h2d(layer_index=3)
  assert slot.status == LayerSlotStatus.H2D_PENDING
  assert slot.layer_index == 3

  assert pool.mark_ready(slot.slot_id).status == LayerSlotStatus.READY
  assert pool.mark_in_forward(slot.slot_id).status == LayerSlotStatus.IN_FORWARD
  assert pool.mark_needed_for_backward(slot.slot_id).status == LayerSlotStatus.NEEDED_FOR_BACKWARD
  assert pool.mark_reusable(slot.slot_id).status == LayerSlotStatus.REUSABLE

  recycled = pool.acquire_for_h2d(layer_index=4)
  assert recycled.slot_id == slot.slot_id
  assert recycled.layer_index == 4


def test_layer_parameter_slot_pool_rejects_invalid_transition():
  pool = LayerParameterSlotPool(bucket_slot_count=1)
  slot = pool.acquire_for_h2d(layer_index=0)

  with pytest.raises(RuntimeError, match="Invalid layer slot transition"):
    pool.mark_in_forward(slot.slot_id)


def test_tensor_staging_buffer_packs_cpu_tensors_and_restores_views():
  staging = PinnedTensorStagingBuffer(64, pin_memory=False)
  first = torch.arange(4, dtype=torch.float32).reshape(2, 2)
  second = torch.tensor([1, 2, 3], dtype=torch.int64)

  specs = staging.stage_tensors({"first": first, "second": second})

  assert staging.used_bytes == first.numel() * first.element_size() + second.numel() * second.element_size()
  assert torch.equal(staging.view(specs[0]), first)
  assert torch.equal(staging.view(specs[1]), second)


def test_tensor_staging_buffer_rejects_overflow():
  staging = PinnedTensorStagingBuffer(4, pin_memory=False)

  with pytest.raises(RuntimeError, match="capacity exceeded"):
    staging.stage_tensors({"too_big": torch.ones(2, dtype=torch.float32)})


def test_layer_parameter_transfer_pool_loads_layer_into_preallocated_slot():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[1].weight.fill_(7.0)
    target.model.language_model.layers[1].weight.zero_()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )

  result = pool.load_layer(store, layer_index=1)
  pool.wait_ready(result)

  parameter = target.model.language_model.layers[1].weight
  assert result.slot.status == LayerSlotStatus.READY
  assert result.direct_tensor_count == 1
  assert result.staged_tensor_count == 0
  assert torch.equal(parameter.detach(), torch.full((2, 2), 7.0))
  assert parameter.detach().data_ptr() == pool.slot_view(result.slot.slot_id, result.specs[0]).data_ptr()


def test_layer_parameter_transfer_pool_loads_contiguous_parameter_bucket():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[1].weight.fill_(11.0)
    target.model.language_model.layers[1].weight.zero_()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([1])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )

  result = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(result)

  parameter = target.model.language_model.layers[1].weight
  assert result.bucket_index == bucket_index
  assert result.direct_tensor_count == len(result.names)
  assert result.staged_tensor_count == 0
  assert torch.equal(parameter.detach(), torch.full((2, 2), 11.0))
  spec_by_name = {spec.name: spec for spec in result.specs}
  assert parameter.detach().data_ptr() == pool.slot_view(result.slot.slot_id, spec_by_name["model.language_model.layers.1.weight"]).data_ptr()


def test_layer_parameter_transfer_pool_uses_contiguous_device_slot_ring():
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=2,
    max_bucket_bytes=64,
    device="cpu",
  )

  first = pool.slot_storage(0)
  second = pool.slot_storage(1)

  assert second.data_ptr() - first.data_ptr() == 64


def test_layer_parameter_transfer_pool_can_force_staging_before_slot_copy():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(4.0)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  staging = PinnedTensorStagingBuffer(64, pin_memory=False)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
    staging_buffer=staging,
    force_staging=True,
  )

  result = pool.load_layer(store, layer_index=0)

  assert result.staged_tensor_count == 1
  assert result.direct_tensor_count == 0
  assert torch.equal(target.model.language_model.layers[0].weight.detach(), torch.full((2, 2), 4.0))


def test_layer_parameter_transfer_pool_uses_slot_local_staging_ring():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(4.0)
    source.model.language_model.layers[1].weight.fill_(6.0)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  staging = PinnedTensorStagingBuffer(128, pin_memory=False)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=2,
    max_bucket_bytes=64,
    device="cpu",
    staging_buffer=staging,
    force_staging=True,
  )

  first = pool.load_layer(store, layer_index=0)
  second = pool.load_layer(store, layer_index=1)

  assert first.slot.slot_id != second.slot.slot_id
  assert torch.equal(staging.storage[0:16].view(torch.float32), torch.full((4,), 4.0))
  assert torch.equal(staging.storage[64:80].view(torch.float32), torch.full((4,), 6.0))
  assert torch.equal(target.model.language_model.layers[0].weight.detach(), torch.full((2, 2), 4.0))
  assert torch.equal(target.model.language_model.layers[1].weight.detach(), torch.full((2, 2), 6.0))


def test_layer_parameter_transfer_pool_rejects_staging_buffer_smaller_than_slot_ring():
  with pytest.raises(RuntimeError, match="H2D staging buffer is smaller"):
    LayerParameterTransferPool(
      FakeWrappedQwen(),
      bucket_slot_count=2,
      max_bucket_bytes=64,
      device="cpu",
      staging_buffer=PinnedTensorStagingBuffer(64, pin_memory=False),
      force_staging=True,
    )


def test_layer_parameter_transfer_pool_rejects_layer_larger_than_slot():
  source = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=1,
    max_bucket_bytes=4,
    device="cpu",
  )

  with pytest.raises(RuntimeError, match="slot capacity exceeded"):
    pool.load_layer(store, layer_index=0)


def test_layer_parameter_transfer_pool_waits_for_reuse_event_before_h2d():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(3.0)
    source.model.language_model.layers[1].weight.fill_(9.0)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )

  first = pool.load_layer(store, layer_index=0)
  pool.wait_ready(first)
  event = CountingReadyEvent()
  pool.release_loaded_slot(first.slot.slot_id, reuse_ready_event=event)

  second = pool.load_layer(store, layer_index=1)

  assert second.slot.slot_id == first.slot.slot_id
  assert event.wait_count == 1
  assert torch.equal(target.model.language_model.layers[1].weight.detach(), torch.full((2, 2), 9.0))


def test_layer_parameter_transfer_pool_returns_slot_when_reuse_wait_fails():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )

  first = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(first)
  pool.release_loaded_slot(first.slot.slot_id, reuse_ready_event=FailingReadyEvent())

  with pytest.raises(RuntimeError, match="reuse event failed"):
    pool.load_bucket(store, bucket_index=bucket_index)

  assert pool.free_parameter_slots == 1
  recovered = pool.load_bucket(store, bucket_index=bucket_index)
  assert recovered.slot.status == LayerSlotStatus.READY


def test_layer_parameter_transfer_pool_binding_failure_is_atomic():
  source = TwoParameterSource()
  target = WeightOnlyTarget()
  original_weight = target.weight
  original_data_ptr = target.weight.data_ptr()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )

  with pytest.raises(KeyError, match="bias"):
    pool.load_bucket(store, bucket_index=0)

  assert target.weight is original_weight
  assert target.weight.data_ptr() == original_data_ptr
  assert pool.free_parameter_slots == 1


def test_layer_parameter_transfer_pool_close_releases_storage_references():
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=2,
    max_bucket_bytes=64,
    device="cpu",
  )

  pool.close()
  pool.close()

  assert pool._slot_storage == ()
  assert pool._slot_storage_base is None
  assert pool.staging_buffer is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned direct H2D transfer")
def test_layer_parameter_transfer_pool_uses_direct_h2d_for_pinned_host_params():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(8.0)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pin_plan = store.plan_pinning_by_budget(1024)
  store.pin_by_plan(pin_plan)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cuda",
  )

  result = pool.load_layer(store, layer_index=0)
  pool.wait_ready(result)

  assert result.direct_tensor_count == 1
  assert result.staged_tensor_count == 0
  assert target.model.language_model.layers[0].weight.device.type == "cuda"
  assert torch.equal(target.model.language_model.layers[0].weight.detach().cpu(), torch.full((2, 2), 8.0))
