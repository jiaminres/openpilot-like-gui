import torch
from torch import nn

from guipilot.training import LayerGradientBucket


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(5)])


class FakeRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeWrappedQwen(nn.Module):
  def __init__(self):
    super().__init__()
    self.model = FakeRoot()


def test_layer_gradient_bucket_copies_whole_layer_grads_and_releases():
  model = FakeWrappedQwen()
  parameter = model.model.language_model.layers[2].weight
  parameter.grad = torch.full_like(parameter, 3.0)
  bucket = LayerGradientBucket(capacity_layers=4)

  slot = bucket.acquire_from_model(model, layer_index=2, layer_type="linear_attention")
  gradients = bucket.gradients(slot.slot_id)

  assert slot.layer_index == 2
  assert slot.layer_type == "linear_attention"
  assert slot.tensor_count == 1
  assert slot.numel == parameter.numel()
  assert torch.equal(gradients["model.language_model.layers.2.weight"], torch.full((2, 2), 3.0))
  assert bucket.used_slots == 1

  bucket.release(slot.slot_id)
  assert bucket.used_slots == 0
  assert bucket.free_slots == 4


def test_layer_gradient_bucket_can_clear_model_grads_after_copy():
  model = FakeWrappedQwen()
  parameter = model.model.language_model.layers[2].weight
  parameter.grad = torch.full_like(parameter, 3.0)
  bucket = LayerGradientBucket(capacity_layers=4)

  slot = bucket.acquire_from_model(model, layer_index=2, layer_type="linear_attention", clear_model_grads=True)

  assert parameter.grad is None
  assert torch.equal(bucket.gradients(slot.slot_id)["model.language_model.layers.2.weight"], torch.full((2, 2), 3.0))


def test_layer_gradient_bucket_enforces_capacity():
  model = FakeWrappedQwen()
  for layer in model.model.language_model.layers:
    layer.weight.grad = torch.ones_like(layer.weight)
  bucket = LayerGradientBucket(capacity_layers=4)

  for index in range(4):
    bucket.acquire_from_model(model, layer_index=index, layer_type="linear_attention")

  assert bucket.has_free_slot() is False
  try:
    bucket.acquire_from_model(model, layer_index=4, layer_type="full_attention")
  except RuntimeError as exc:
    assert "No free" in str(exc)
  else:
    raise AssertionError("Expected bucket capacity error")


def test_layer_gradient_bucket_rejects_non_multiple_capacity():
  try:
    LayerGradientBucket(capacity_layers=6)
  except ValueError as exc:
    assert "multiple of 4" in str(exc)
  else:
    raise AssertionError("Expected invalid capacity error")
