import torch
from torch import nn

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
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)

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
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)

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


def test_cpu_master_parameter_store_state_dict_validates_names():
  model = FakeWrappedQwen()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  state = store.state_dict()
  other = CpuMasterParameterStore.from_model(model, dtype=torch.float32)

  other.load_state_dict(state)

  state.pop(next(iter(state)))
  try:
    other.load_state_dict(state)
  except ValueError as exc:
    assert "missing" in str(exc)
  else:
    raise AssertionError("Expected load_state_dict to reject missing tensors")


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


def test_cpu_master_parameter_store_can_pad_first_dim_for_extended_vocab():
  source = nn.Module()
  source.weight = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2))
  target = nn.Module()
  target.weight = nn.Parameter(torch.empty((5, 2), device="meta"))

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  store.load_to_model(target, ["weight"], device="cpu", allow_first_dim_padding=True)

  loaded = target.weight
  assert loaded.is_meta is False
  assert tuple(loaded.shape) == (5, 2)
  assert torch.allclose(loaded[:3], source.weight)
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
    raise AssertionError("Expected shape mismatch without explicit first-dim padding")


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
  source.weight = nn.Parameter(torch.ones(3, 2))
  target = nn.Module()
  target.weight = nn.Parameter(torch.empty((5, 2), device="meta"))

  store = CpuMasterParameterStore.from_model(source, dtype=torch.float32)
  store.load_to_model(target, ["weight"], device="cpu", allow_first_dim_padding=True)
  store.evict_from_model(target, ["weight"], allow_first_dim_padding=True)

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
