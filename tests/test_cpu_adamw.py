import torch
from torch import nn

import guipilot.training.cpu_adamw as cpu_adamw_mod
from guipilot.training import CpuAdamWConfig, CpuAdamWStateStore, CpuMasterParameterStore
from guipilot.training.cpu_adamw import _partition_tasks


class SingleParameterModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.tensor([[1.0, -2.0], [3.0, -4.0]], dtype=torch.float32))


class TwoParameterModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Parameter(torch.tensor([[1.0, -2.0]], dtype=torch.float32))
    self.second = nn.Parameter(torch.tensor([[3.0, -4.0]], dtype=torch.float32))


def test_cpu_adamw_matches_torch_adamw_one_step():
  source = SingleParameterModel()
  reference = SingleParameterModel()
  grad = torch.tensor([[0.1, -0.2], [0.3, -0.4]], dtype=torch.float32)
  source.weight.grad = grad.clone()
  reference.weight.grad = grad.clone()

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.01),
  )
  torch_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.01)

  summary = cpu_optimizer.apply_gradients({"weight": grad})
  torch_optimizer.step()

  assert summary.updated_tensors == 1
  assert summary.updated_params == 4
  assert summary.step == 1
  assert summary.task_count == 1
  assert summary.worker_count == 1
  assert summary.update_chunk_numel == 16_777_216
  assert torch.allclose(store.tensor("weight"), reference.weight.detach(), atol=1e-7)


def test_cpu_adamw_matches_torch_adamw_multiple_steps():
  source = SingleParameterModel()
  reference = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=2e-3, beta1=0.8, beta2=0.95, eps=1e-6, weight_decay=0.02),
  )
  torch_optimizer = torch.optim.AdamW(reference.parameters(), lr=2e-3, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.02)

  for scale in (1.0, 0.5, -0.25):
    grad = torch.full((2, 2), scale, dtype=torch.float32)
    reference.weight.grad = grad.clone()
    cpu_optimizer.apply_gradients({"weight": grad})
    torch_optimizer.step()
    torch_optimizer.zero_grad(set_to_none=True)

  assert cpu_optimizer.step == 3
  assert torch.allclose(store.tensor("weight"), reference.weight.detach(), atol=1e-7)


def test_cpu_adamw_can_apply_one_step_in_gradient_chunks():
  source = TwoParameterModel()
  reference = TwoParameterModel()
  first_grad = torch.tensor([[0.1, -0.2]], dtype=torch.float32)
  second_grad = torch.tensor([[0.3, -0.4]], dtype=torch.float32)
  reference.first.grad = first_grad.clone()
  reference.second.grad = second_grad.clone()

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["first", "second"],
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.01, update_chunk_numel=2),
  )
  torch_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.01)

  first = cpu_optimizer.apply_gradients({"first": first_grad})
  second = cpu_optimizer.apply_gradients({"second": second_grad}, advance_step=False)
  torch_optimizer.step()

  assert first.step == 1
  assert second.step == 1
  assert cpu_optimizer.step == 1
  assert torch.allclose(store.tensor("first"), reference.first.detach(), atol=1e-7)
  assert torch.allclose(store.tensor("second"), reference.second.detach(), atol=1e-7)


def test_cpu_adamw_parallel_matches_torch_adamw():
  source = TwoParameterModel()
  reference = TwoParameterModel()
  first_grad = torch.tensor([[0.1, -0.2]], dtype=torch.float32)
  second_grad = torch.tensor([[0.3, -0.4]], dtype=torch.float32)
  reference.first.grad = first_grad.clone()
  reference.second.grad = second_grad.clone()

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["first", "second"],
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.01, update_chunk_numel=1),
  )
  torch_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.01)

  summary = cpu_optimizer.apply_gradients_parallel(
    {"first": first_grad, "second": second_grad},
    max_workers=2,
  )
  torch_optimizer.step()

  assert summary.updated_tensors == 2
  assert summary.updated_params == 4
  assert summary.step == 1
  assert summary.task_count == 4
  assert summary.worker_count == 2
  assert summary.update_chunk_numel == 1
  assert torch.allclose(store.tensor("first"), reference.first.detach(), atol=1e-7)
  assert torch.allclose(store.tensor("second"), reference.second.detach(), atol=1e-7)


def test_cpu_adamw_bucketed_gradients_match_parameter_path():
  source = TwoParameterModel()
  reference = TwoParameterModel()
  names = ("first", "second")
  source_store = CpuMasterParameterStore.from_model(source, dtype=torch.float32, bucket_max_bytes=1024)
  reference_store = CpuMasterParameterStore.from_model(reference, dtype=torch.float32, pack_buckets=False)
  source_optimizer = CpuAdamWStateStore(
    source_store,
    names,
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.0, update_chunk_numel=2),
  )
  reference_optimizer = CpuAdamWStateStore(
    reference_store,
    names,
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.0, update_chunk_numel=2),
  )
  gradients = {
    "first": torch.tensor([[0.125, -0.25]], dtype=torch.bfloat16),
    "second": torch.tensor([[0.5, -0.75]], dtype=torch.bfloat16),
  }

  bucket_storages = {}
  bucket_index = source_store.bucket_indices_for_names(names)[0]
  bucket_storage = torch.empty(source_store.bucket_storage(bucket_index).numel() // 4, dtype=torch.bfloat16)
  for spec in source_store.bucket_tensor_specs(bucket_index):
    offset = spec.offset_bytes // 4
    bucket_storage[offset: offset + spec.numel].view(spec.shape).copy_(gradients[spec.name])
  bucket_storages[bucket_index] = bucket_storage

  source_summary = source_optimizer.apply_bucketed_gradients_parallel(
    gradients,
    gradient_bucket_storages=bucket_storages,
    max_workers=2,
  )
  reference_summary = reference_optimizer.apply_gradients_parallel(gradients, max_workers=2)

  assert source_summary.updated_params == reference_summary.updated_params == 4
  assert source_summary.step == reference_summary.step == 1
  assert source_optimizer._bucket_exp_avg_flat
  assert source_optimizer._dense_fp32_bucket_indices == {bucket_index}
  assert torch.allclose(source_store.tensor("first"), reference_store.tensor("first"), atol=1e-7)
  assert torch.allclose(source_store.tensor("second"), reference_store.tensor("second"), atol=1e-7)


def test_cpu_adamw_bucketed_path_can_skip_redundant_finite_scan(monkeypatch):
  source = TwoParameterModel()
  names = ("first", "second")
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32, bucket_max_bytes=1024)
  optimizer = CpuAdamWStateStore(
    store,
    names,
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.0),
  )
  gradients = {
    "first": torch.full_like(source.first, 0.25),
    "second": torch.full_like(source.second, -0.5),
  }
  bucket_index = store.bucket_indices_for_names(names)[0]
  gradient_storage = torch.cat(tuple(gradients[name].reshape(-1) for name in names))

  def fail_if_scanned(_gradients):
    raise AssertionError("finite gradients were scanned twice")

  monkeypatch.setattr(cpu_adamw_mod, "_validate_finite_gradients", fail_if_scanned)

  summary = optimizer.apply_bucketed_gradients_parallel(
    gradients,
    gradient_bucket_storages={bucket_index: gradient_storage},
    gradients_prevalidated=True,
  )

  assert summary.updated_tensors == 2
  assert summary.updated_params == 4


def test_cpu_adamw_bf16_gradient_updates_match_fp32_state_formula():
  source = SingleParameterModel().to(dtype=torch.bfloat16)
  store = CpuMasterParameterStore.from_model(source, dtype=torch.bfloat16)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.01, update_chunk_numel=2),
  )
  original = store.tensor("weight").detach().clone()
  grad = torch.tensor([[0.125, -0.25], [0.5, -0.75]], dtype=torch.bfloat16)

  summary = cpu_optimizer.apply_gradients_parallel({"weight": grad}, max_workers=2)

  beta1 = cpu_optimizer.config.beta1
  beta2 = cpu_optimizer.config.beta2
  step_size = cpu_optimizer.config.learning_rate / (1 - beta1)
  bias_correction2_sqrt = (1 - beta2) ** 0.5
  grad_fp32 = grad.to(torch.float32)
  exp_avg = grad_fp32 * (1 - beta1)
  exp_avg_sq = grad_fp32.square() * (1 - beta2)
  denom = exp_avg_sq.sqrt().div(bias_correction2_sqrt).add(cpu_optimizer.config.eps)
  expected = original.to(torch.float32).mul(1 - cpu_optimizer.config.learning_rate * cpu_optimizer.config.weight_decay)
  expected.addcdiv_(exp_avg, denom, value=-step_size)

  assert summary.updated_params == 4
  assert torch.equal(store.tensor("weight"), expected.to(torch.bfloat16))


def test_cpu_adamw_parallel_reuses_worker_pool_between_updates():
  source = TwoParameterModel()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["first", "second"],
    CpuAdamWConfig(learning_rate=1e-3, weight_decay=0.0, update_chunk_numel=1),
  )

  gradients = {
    "first": torch.tensor([[0.1, -0.2]], dtype=torch.float32),
    "second": torch.tensor([[0.3, -0.4]], dtype=torch.float32),
  }
  cpu_optimizer.apply_gradients_parallel(gradients, max_workers=2)
  first_executor = cpu_optimizer._parallel_executor
  cpu_optimizer.apply_gradients_parallel(gradients, max_workers=2)

  assert first_executor is not None
  assert cpu_optimizer._parallel_executor is first_executor
  cpu_optimizer.close()
  assert cpu_optimizer._parallel_executor is None


def test_cpu_adamw_partitions_many_chunks_into_worker_groups():
  tasks = [("weight", index, index + 1) for index in range(10)]

  groups = _partition_tasks(tasks, worker_count=3)

  assert len(groups) == 3
  assert sorted(task for group in groups for task in group) == tasks
  assert max(len(group) for group in groups) - min(len(group) for group in groups) <= 1


def test_cpu_adamw_default_worker_count_uses_physical_cores(monkeypatch):
  import psutil

  monkeypatch.setattr(cpu_adamw_mod.os, "cpu_count", lambda: 32)
  monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 16 if logical is False else 32)

  assert cpu_adamw_mod._choose_cpu_adam_workers(128) == 16
  assert cpu_adamw_mod._choose_cpu_adam_workers(8) == 8


def test_cpu_adamw_reuses_thread_local_scratch_for_chunks():
  source = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.bfloat16)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=1e-3, update_chunk_numel=2),
  )

  grad = torch.ones((2, 2), dtype=torch.bfloat16)
  cpu_optimizer.apply_gradients({"weight": grad})
  first_scratch = cpu_optimizer._thread_local.adam_scratch
  cpu_optimizer.apply_gradients({"weight": grad})

  assert cpu_optimizer._thread_local.adam_scratch is first_scratch
  assert first_scratch.capacity_numel == 2
  cpu_optimizer.close()
  assert not hasattr(cpu_optimizer._thread_local, "adam_scratch")


def test_cpu_adamw_fp32_master_does_not_allocate_unused_parameter_scratch():
  source = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=1e-3, update_chunk_numel=2),
  )

  cpu_optimizer.apply_gradients({"weight": torch.ones((2, 2), dtype=torch.bfloat16)})

  scratch = cpu_optimizer._thread_local.adam_scratch
  assert scratch.grad_fp32.numel() == 2
  assert scratch.denom.numel() == 2
  assert scratch.param_fp32 is None
  cpu_optimizer.close()


def test_cpu_adamw_apply_hot_path_uses_cached_parameter_tensors():
  source = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(
    store,
    ["weight"],
    CpuAdamWConfig(learning_rate=1e-3, update_chunk_numel=2),
  )

  def fail_tensor_lookup(name):
    raise AssertionError(f"unexpected parameter_store.tensor lookup for {name}")

  store.tensor = fail_tensor_lookup

  grad = torch.ones((2, 2), dtype=torch.float32)
  sequential = cpu_optimizer.apply_gradients({"weight": grad})
  parallel = cpu_optimizer.apply_gradients_parallel({"weight": grad}, max_workers=1)

  assert sequential.updated_params == 4
  assert parallel.updated_params == 4
  assert parallel.step == 2


def test_cpu_adamw_rejects_unmanaged_gradient_name():
  model = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(store, ["weight"])

  try:
    cpu_optimizer.apply_gradients({"missing": torch.ones(2, 2)})
  except KeyError as exc:
    assert "not managed" in str(exc)
  else:
    raise AssertionError("Expected CpuAdamW to reject unmanaged gradient names")


def test_cpu_adamw_rejects_non_finite_gradient():
  model = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  cpu_optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(validate_gradients=True))
  grad = torch.ones(2, 2)
  grad[0, 0] = float("nan")

  try:
    cpu_optimizer.apply_gradients({"weight": grad})
  except RuntimeError as exc:
    assert "Non-finite gradient" in str(exc)
  else:
    raise AssertionError("Expected CpuAdamW to reject non-finite gradients")


def test_cpu_adamw_default_disables_extra_gradient_finite_scan():
  config = CpuAdamWConfig()

  assert config.validate_gradients is False


def test_cpu_adamw_restores_checkpoint_views_and_step_in_place():
  model = SingleParameterModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  optimizer.apply_gradients({"weight": torch.ones(2, 2)})
  saved_views = {
    name: tensor.clone()
    for name, tensor in optimizer.state_tensor_views().items()
  }

  restored = CpuAdamWStateStore(store, ["weight"])
  restored_views = restored.state_tensor_views()
  for name, tensor in saved_views.items():
    restored_views[name].copy_(tensor)
  restored.restore_step(optimizer.step)

  assert restored.step == optimizer.step
  assert restored.state_tensor_count == 2
  assert restored.state_numel == 8
  assert all(torch.equal(restored_views[name], tensor) for name, tensor in saved_views.items())
