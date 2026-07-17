import pytest
import torch
from torch import nn

from guipilot.training import CpuMasterParameterStore, LayerParameterTransferPool
from guipilot.training.async_pipeline import CudaReadyEvent, LayerSlotStatus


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


class FailOnceReadyEvent:
  def __init__(self):
    self.wait_count = 0

  def wait(self):
    self.wait_count += 1
    if self.wait_count == 1:
      raise RuntimeError("reuse event failed")


class FakeCudaEvent:
  def __init__(self):
    self.waiting_streams = []


class FakeCudaStream:
  def __init__(self):
    self.waited_events = []

  def wait_event(self, event):
    self.waited_events.append(event)


class TwoParameterSource(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.ones((2, 2)))
    self.bias = nn.Parameter(torch.ones((2,)))


class WeightOnlyTarget(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros((2, 2)))


def test_parameter_transfer_pool_loads_contiguous_bucket_and_binds_views():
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
    max_bucket_bytes=store.bucket_storage(bucket_index).numel(),
    device="cpu",
  )

  result = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(result)

  parameter = target.model.language_model.layers[1].weight
  spec_by_name = {spec.name: spec for spec in result.specs}
  parameter_spec = spec_by_name["model.language_model.layers.1.weight"]
  slot_view = pool._slot_storage[result.slot.slot_id][
    parameter_spec.offset_bytes: parameter_spec.offset_bytes + parameter_spec.num_bytes
  ].view(parameter_spec.dtype).view(parameter_spec.shape)
  assert result.bucket_index == bucket_index
  assert result.slot.bucket_index == bucket_index
  assert result.slot.status == LayerSlotStatus.READY
  assert result.direct_tensor_count == len(result.names)
  assert result.staged_tensor_count == 0
  assert torch.equal(parameter.detach(), torch.full((2, 2), 11.0))
  assert parameter.detach().data_ptr() == slot_view.data_ptr()


def test_parameter_transfer_pool_uses_contiguous_device_slot_ring():
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=2,
    max_bucket_bytes=64,
    device="cpu",
  )

  first, second = pool._slot_storage

  assert second.data_ptr() - first.data_ptr() == 64


def test_parameter_transfer_pool_rejects_bucket_larger_than_slot():
  source = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=1,
    max_bucket_bytes=4,
    device="cpu",
  )

  with pytest.raises(RuntimeError, match="slot capacity exceeded"):
    pool.load_bucket(store, bucket_index=bucket_index)


def test_parameter_transfer_pool_waits_for_reuse_event_before_h2d():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(bucket_index).numel(),
    device="cpu",
  )

  first = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(first)
  event = CountingReadyEvent()
  pool.release_loaded_slot(first.slot.slot_id, reuse_ready_event=event)
  second = pool.load_bucket(store, bucket_index=bucket_index)

  assert second.slot.slot_id == first.slot.slot_id
  assert event.wait_count == 1


def test_cuda_parameter_slot_reuse_wait_is_enqueued_on_h2d_stream_without_cpu_sync():
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )
  fake_stream = FakeCudaStream()
  fake_event = FakeCudaEvent()
  ready_event = CudaReadyEvent(fake_event)

  # 只替换设备语义和 stream，不分配 CUDA tensor；该测试验证复用依赖的调度方式。
  pool.device = torch.device("cuda")
  pool.h2d_stream = fake_stream
  pool._slot_reuse_events[0] = ready_event

  pool._wait_slot_reuse_event(0)

  assert fake_stream.waited_events == [fake_event]
  assert pool._slot_reuse_events == {}


def test_parameter_transfer_pool_retains_reuse_dependency_when_wait_fails():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(bucket_index).numel(),
    device="cpu",
  )

  first = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(first)
  event = FailOnceReadyEvent()
  pool.release_loaded_slot(first.slot.slot_id, reuse_ready_event=event)

  with pytest.raises(RuntimeError, match="reuse event failed"):
    pool.load_bucket(store, bucket_index=bucket_index)

  assert pool.free_parameter_slots == 1
  assert pool._slot_reuse_events == {first.slot.slot_id: event}
  recovered = pool.load_bucket(store, bucket_index=bucket_index)
  assert recovered.slot.status == LayerSlotStatus.READY
  assert event.wait_count == 2
  assert pool._slot_reuse_events == {}


def test_parameter_transfer_pool_binding_failure_is_atomic():
  source = TwoParameterSource()
  target = WeightOnlyTarget()
  original_weight = target.weight
  original_data_ptr = target.weight.data_ptr()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(0).numel(),
    device="cpu",
  )

  with pytest.raises(KeyError, match="bias"):
    pool.load_bucket(store, bucket_index=0)

  assert target.weight is original_weight
  assert target.weight.data_ptr() == original_data_ptr
  assert pool.free_parameter_slots == 1


def test_parameter_transfer_pool_preserves_primary_error_when_failed_transfer_cleanup_fails(monkeypatch):
  source = TwoParameterSource()
  target = WeightOnlyTarget()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(0).numel(),
    device="cpu",
  )

  def fail_cleanup(*args, **kwargs):
    del args, kwargs
    raise RuntimeError("injected cleanup failure")

  monkeypatch.setattr(pool, "_abort_failed_transfer", fail_cleanup)

  with pytest.raises(KeyError, match="bias") as raised:
    pool.load_bucket(store, bucket_index=0)

  assert any("injected cleanup failure" in note for note in raised.value.__notes__)


def test_parameter_transfer_pool_close_releases_storage_references():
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


def test_parameter_transfer_pool_close_retains_failed_reuse_event_for_retry():
  pool = LayerParameterTransferPool(
    FakeWrappedQwen(),
    bucket_slot_count=1,
    max_bucket_bytes=64,
    device="cpu",
  )
  event = FailOnceReadyEvent()
  pool._slot_reuse_events[0] = event

  with pytest.raises(RuntimeError, match="Failed to wait for 1 parameter slot reuse event"):
    pool.close()

  assert pool._slot_reuse_events == {0: event}
  assert pool._slot_storage_base is not None

  pool.close()

  assert event.wait_count == 2
  assert pool._slot_reuse_events == {}
  assert pool._slot_storage_base is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pageable staging H2D")
def test_parameter_transfer_pool_stages_pageable_bucket_before_h2d():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(bucket_index).numel(),
    device="cuda",
  )

  result = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(result)

  assert result.staged_tensor_count == len(result.names)
  assert result.direct_tensor_count == 0
  assert target.model.language_model.layers[0].weight.device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned direct H2D")
def test_parameter_transfer_pool_uses_direct_h2d_for_pinned_bucket():
  source = FakeWrappedQwen()
  target = FakeWrappedQwen()
  with torch.no_grad():
    source.model.language_model.layers[0].weight.fill_(8.0)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  store.pin_by_plan(store.plan_pinning_by_budget(1024))
  bucket_index = store.bucket_indices_for_layers([0])[0]
  pool = LayerParameterTransferPool(
    target,
    bucket_slot_count=1,
    max_bucket_bytes=store.bucket_storage(bucket_index).numel(),
    device="cuda",
  )

  result = pool.load_bucket(store, bucket_index=bucket_index)
  pool.wait_ready(result)

  assert result.direct_tensor_count == len(result.names)
  assert result.staged_tensor_count == 0
  assert target.model.language_model.layers[0].weight.device.type == "cuda"
  assert torch.equal(target.model.language_model.layers[0].weight.detach().cpu(), torch.full((2, 2), 8.0))
