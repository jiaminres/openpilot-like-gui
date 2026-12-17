import torch
from torch import nn
import pytest

from guipilot.training import CpuMasterParameterStore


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


def test_cpu_master_parameter_store_summarizes_backbone_and_non_backbone():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)
  summary = store.summary()

  assert summary.tensor_count == len(list(model.named_parameters()))
  assert summary.total_params == sum(parameter.numel() for parameter in model.parameters())
  assert summary.backbone_params == sum(parameter.numel() for parameter in model.model.language_model.layers.parameters())
  assert summary.non_backbone_params == model.head.weight.numel()


def test_cpu_master_parameter_store_plans_layer_order_pinning_by_budget():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16, bucket_max_bytes=8)

  plan = store.plan_pinning_by_budget(16)

  assert plan.names == (
    "model.language_model.layers.0.weight",
    "model.language_model.layers.1.weight",
  )
  assert plan.pinned_bytes == 16
  assert "model.language_model.layers.2.weight" in plan.skipped_names
  assert "head.weight" in plan.skipped_names


def test_cpu_master_parameter_store_prioritizes_preferred_layers_for_pinning():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16, bucket_max_bytes=8)

  plan = store.plan_pinning_by_budget(16, preferred_layer_indices=(2, 0, 1))

  assert plan.names == (
    "model.language_model.layers.2.weight",
    "model.language_model.layers.0.weight",
  )
  assert "model.language_model.layers.1.weight" in plan.skipped_names
  assert "head.weight" in plan.skipped_names


def test_cpu_master_parameter_store_names_for_layers_and_sync_roundtrip():
  model = FakeWrappedQwen()
  with torch.no_grad():
    model.model.language_model.layers[1].weight.fill_(3.0)

  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  names = store.names_for_layers([1])

  assert names == ("model.language_model.layers.1.weight",)

  with torch.no_grad():
    model.model.language_model.layers[1].weight.fill_(9.0)
  store.load_to_model(model, names)
  assert torch.allclose(model.model.language_model.layers[1].weight, torch.full((2, 2), 3.0))

  with torch.no_grad():
    model.model.language_model.layers[1].weight.fill_(5.0)
  store.sync_from_model(model, names)
  assert torch.allclose(store.tensor(names[0]), torch.full((2, 2), 5.0))


def test_cpu_master_parameter_store_replaces_meta_parameters():
  model = FakeWrappedQwen()
  meta_model = FakeWrappedQwen()
  meta_model.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")
  with torch.no_grad():
    model.model.language_model.layers[1].weight.fill_(7.0)

  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  name = "model.language_model.layers.1.weight"
  assert dict(meta_model.named_parameters())[name].is_meta

  store.load_to_model(meta_model, [name], device="cpu")

  loaded = dict(meta_model.named_parameters())[name]
  assert loaded.is_meta is False
  assert loaded.device.type == "cpu"
  assert torch.allclose(loaded, torch.full((2, 2), 7.0))


def test_cpu_master_parameter_store_preserves_store_dtype_for_meta_parameters():
  model = FakeWrappedQwen()
  meta_model = FakeWrappedQwen()
  meta_model.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")

  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)
  name = "model.language_model.layers.1.weight"
  store.load_to_model(meta_model, [name], device="cpu")

  loaded = dict(meta_model.named_parameters())[name]
  assert loaded.is_meta is False
  assert loaded.dtype == torch.bfloat16


def test_cpu_master_parameter_store_can_override_materialize_dtype():
  model = FakeWrappedQwen()
  meta_model = FakeWrappedQwen()
  meta_model.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")

  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)
  name = "model.language_model.layers.1.weight"
  store.load_to_model(meta_model, [name], device="cpu", dtype=torch.float32)

  loaded = dict(meta_model.named_parameters())[name]
  assert loaded.dtype == torch.float32


def test_cpu_master_parameter_store_loads_pre_padded_extended_vocab():
  source = nn.Module()
  padded_weight = torch.zeros((5, 2), dtype=torch.float32)
  padded_weight[:3].copy_(torch.arange(6, dtype=torch.float32).reshape(3, 2))
  source.weight = nn.Parameter(padded_weight)
  target = nn.Module()
  target.weight = nn.Parameter(torch.empty((5, 2), device="meta"))

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  store.load_to_model(target, ["weight"], device="cpu")

  loaded = target.weight
  assert loaded.is_meta is False
  assert tuple(loaded.shape) == (5, 2)
  assert torch.allclose(loaded[:3], torch.arange(6, dtype=torch.float32).reshape(3, 2))
  assert torch.allclose(loaded[3:], torch.zeros(2, 2))


def test_cpu_master_parameter_store_rejects_shape_mismatch_without_padding():
  source = nn.Module()
  source.weight = nn.Parameter(torch.ones(3, 2))
  target = nn.Module()
  target.weight = nn.Parameter(torch.empty((5, 2), device="meta"))

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  try:
    store.load_to_model(target, ["weight"], device="cpu")
  except ValueError as exc:
    assert "Shape mismatch" in str(exc)
  else:
    raise AssertionError("Expected shape mismatch because CPU master was not pre-padded")


def test_cpu_master_parameter_store_evicts_materialized_parameter_to_meta():
  model = FakeWrappedQwen()
  meta_model = FakeWrappedQwen()
  meta_model.model.language_model.layers[1] = nn.Linear(2, 2, bias=False, device="meta")

  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)
  name = "model.language_model.layers.1.weight"
  store.load_to_model(meta_model, [name], device="cpu")

  loaded = dict(meta_model.named_parameters())[name]
  assert loaded.is_meta is False
  assert loaded.dtype == torch.bfloat16

  store.evict_from_model(meta_model, [name])

  evicted = dict(meta_model.named_parameters())[name]
  assert evicted.is_meta is True
  assert evicted.dtype == torch.bfloat16
  assert tuple(evicted.shape) == (2, 2)


def test_cpu_master_parameter_store_can_evict_first_dim_padded_parameter():
  source = nn.Module()
  source.weight = nn.Parameter(torch.ones(5, 2))
  target = nn.Module()
  target.weight = nn.Parameter(torch.empty((5, 2), device="meta"))

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  store.load_to_model(target, ["weight"], device="cpu")
  store.evict_from_model(target, ["weight"])

  assert target.weight.is_meta is True
  assert tuple(target.weight.shape) == (5, 2)


def test_cpu_master_parameter_store_evict_preserves_requires_grad():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  name = "model.language_model.layers.1.weight"
  model.model.language_model.layers[1].weight.requires_grad_(False)

  store.evict_from_model(model, [name])

  evicted = dict(model.named_parameters())[name]
  assert evicted.is_meta is True
  assert evicted.requires_grad is False


def test_cpu_master_parameter_store_evict_rejects_unknown_name():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)

  try:
    store.evict_from_model(model, ["missing.weight"])
  except KeyError as exc:
    assert "Parameter store has no tensor named" in str(exc)
  else:
    raise AssertionError("Expected evict_from_model to reject unknown store names")


def test_cpu_master_parameter_store_uses_contiguous_byte_bucket_views():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)

  name = "model.language_model.layers.1.weight"
  bucket_index = store.bucket_indices_for_layers([1])[0]
  bucket = store.bucket_layout.buckets[bucket_index]
  tensor_spec = store.bucket_layout.specs_by_name[name]
  parameter = store.tensor(name)
  storage = store.bucket_storage(bucket_index)

  assert name in bucket.names
  assert len(bucket.names) > 1
  assert parameter.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
  assert parameter.data_ptr() == storage.data_ptr() + tensor_spec.offset_bytes


def test_cpu_master_parameter_store_materializes_model_parameters_as_bucket_views():
  model = FakeWrappedQwen()
  target = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  bucket = store.bucket_layout.buckets[0]
  first_name, second_name = bucket.names[:2]

  store.load_to_model(target, [first_name], device="cpu")

  params = dict(target.named_parameters())
  first = params[first_name]
  second = params[second_name]
  first_spec = store.bucket_layout.specs_by_name[first_name]
  second_spec = store.bucket_layout.specs_by_name[second_name]
  base_ptr = first.untyped_storage().data_ptr()

  assert second.untyped_storage().data_ptr() == base_ptr
  assert first.data_ptr() == base_ptr + first_spec.offset_bytes
  assert second.data_ptr() == base_ptr + second_spec.offset_bytes


def test_cpu_master_parameter_store_splits_byte_buckets_by_capacity():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32, bucket_max_bytes=16)

  layer_0_bucket = store.bucket_indices_for_layers([0])[0]
  layer_1_bucket = store.bucket_indices_for_layers([1])[0]
  layer_2_bucket = store.bucket_indices_for_layers([2])[0]

  assert layer_0_bucket != layer_1_bucket
  assert layer_1_bucket != layer_2_bucket
  assert store.bucket_layout.buckets[layer_0_bucket].total_bytes <= 16
  assert store.bucket_layout.buckets[layer_1_bucket].total_bytes <= 16


def test_cpu_master_parameter_store_subset_shares_parent_bucket_view():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  name = "model.language_model.layers.2.weight"
  subset = store.subset([name])

  subset.tensor(name).fill_(12.0)

  assert torch.equal(store.tensor(name), torch.full((2, 2), 12.0))
  assert subset.bucket_storage(subset.bucket_indices_for_layers([2])[0]).data_ptr() == store.bucket_storage(store.bucket_indices_for_layers([2])[0]).data_ptr()


def test_layer_bucket_option_is_explicit_and_does_not_pack_other_stores_by_default():
  model = FakeWrappedQwen()
  names = [name for name, _value in model.named_parameters() if '.layers.' in name]
  generic = CpuMasterParameterStore.from_model(model, names=names, dtype=torch.float32)
  layered = CpuMasterParameterStore.from_model(model, names=names, dtype=torch.float32, bucket_by_layer=True)
  assert generic.bucket_count == 1
  assert layered.bucket_count == 3
  assert [bucket.layer_indices for bucket in layered.bucket_layout.buckets] == [(0,), (1,), (2,)]
  for name in names:
    assert torch.equal(layered.tensor(name), generic.tensor(name))
  assert len({storage.data_ptr() for storage in layered.bucket_storages}) == 3


def test_layer_bucket_option_rejects_non_backbone_selection():
  with pytest.raises(ValueError, match='requires only backbone layer parameters'):
    CpuMasterParameterStore.from_model(FakeWrappedQwen(), bucket_by_layer=True)


def test_layer_streaming_loader_ignores_byte_target_and_preserves_tensor_views():
  from guipilot.training.parameter_store import ParameterSpec
  names = ('model.language_model.layers.0.a.weight', 'model.language_model.layers.0.b.weight',
           'model.language_model.layers.1.a.weight')
  values = {name: torch.full((4,), index + 1, dtype=torch.float32) for index, name in enumerate(names)}
  specs = {name: ParameterSpec(name, (4,), torch.float32, 4, 0 if index < 2 else 1, False)
           for index, name in enumerate(names)}
  store = CpuMasterParameterStore.from_specs_and_tensor_loader(
    specs, values.__getitem__, bucket_max_bytes=1, bucket_by_layer=True,
  )
  assert [bucket.total_bytes for bucket in store.bucket_layout.buckets] == [32, 16]
  for name in names:
    assert torch.equal(store.tensor(name), values[name])
    spec = store.bucket_layout.specs_by_name[name]
    assert store.tensor(name).data_ptr() == store.bucket_storage(spec.bucket_index).data_ptr() + spec.offset_bytes


def test_layer_packing_groups_interleaved_specs_in_layer_order_and_aligns_dtypes():
  from guipilot.training.parameter_store import ParameterSpec
  tensors = {
    'later': torch.tensor([5], dtype=torch.bfloat16),
    'bytes': torch.tensor([1, 2, 3], dtype=torch.uint8),
    'floats': torch.tensor([2.0, 3.0], dtype=torch.float32),
  }
  specs = {name: ParameterSpec(name, tuple(value.shape), value.dtype, value.numel(),
                              1 if name == 'later' else 0, False)
           for name, value in tensors.items()}
  store = CpuMasterParameterStore(tensors, specs, bucket_by_layer=True, bucket_max_bytes=1)
  assert [bucket.names for bucket in store.bucket_layout.buckets] == [('bytes', 'floats'), ('later',)]
  assert store.bucket_layout.specs_by_name['floats'].offset_bytes == 4
  assert store.bucket_layout.buckets[0].total_bytes == 12
  for name, value in tensors.items():
    assert torch.equal(store.tensor(name), value)
