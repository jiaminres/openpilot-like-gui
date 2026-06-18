from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index


@dataclass(frozen=True, slots=True)
class GradientBucketSlot:
  slot_id: int
  layer_index: int
  layer_type: str
  tensor_count: int
  numel: int


class LayerGradientBucket:
  """Single-buffer whole-layer CPU mirror gradient bucket."""

  def __init__(self, capacity_layers: int):
    if capacity_layers < 4 or capacity_layers % 4 != 0:
      raise ValueError("capacity_layers must be a multiple of 4 and >= 4")
    self.capacity_layers = capacity_layers
    self._slots: dict[int, tuple[GradientBucketSlot, dict[str, torch.Tensor]]] = {}
    self._next_slot_id = 0

  @property
  def used_slots(self) -> int:
    return len(self._slots)

  @property
  def free_slots(self) -> int:
    return self.capacity_layers - len(self._slots)

  def has_free_slot(self) -> bool:
    return self.free_slots > 0

  def acquire_from_model(
    self,
    model: nn.Module,
    *,
    layer_index: int,
    layer_type: str,
    clear_model_grads: bool = False,
  ) -> GradientBucketSlot:
    if not self.has_free_slot():
      raise RuntimeError("No free gradient bucket slots")

    gradients: dict[str, torch.Tensor] = {}
    numel = 0
    for name, parameter in model.named_parameters():
      if parameter_layer_index(name) != layer_index:
        continue
      if parameter.grad is None:
        continue
      grad = parameter.grad.detach().to(device="cpu", dtype=parameter.grad.dtype)
      gradients[name] = grad
      numel += grad.numel()
      if clear_model_grads:
        parameter.grad = None

    slot = GradientBucketSlot(
      slot_id=self._next_slot_id,
      layer_index=layer_index,
      layer_type=layer_type,
      tensor_count=len(gradients),
      numel=numel,
    )
    self._next_slot_id += 1
    self._slots[slot.slot_id] = (slot, gradients)
    return slot

  def gradients(self, slot_id: int) -> dict[str, torch.Tensor]:
    return dict(self._slots[slot_id][1])

  def release(self, slot_id: int) -> None:
    if slot_id not in self._slots:
      raise KeyError(f"Unknown gradient bucket slot {slot_id}")
    del self._slots[slot_id]

  def clear(self) -> None:
    self._slots.clear()
