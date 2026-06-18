from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index


@dataclass(frozen=True, slots=True)
class ParameterSpec:
  name: str
  shape: tuple[int, ...]
  dtype: torch.dtype
  numel: int
  layer_index: int | None
  pinned: bool

  @property
  def is_backbone(self) -> bool:
    return self.layer_index is not None


@dataclass(frozen=True, slots=True)
class ParameterStoreSummary:
  total_params: int
  backbone_params: int
  non_backbone_params: int
  pinned_params: int
  tensor_count: int


@dataclass(frozen=True, slots=True)
class ParameterPinningPlan:
  names: tuple[str, ...]
  pinned_bytes: int
  skipped_names: tuple[str, ...]
  skipped_bytes: int


class CpuMasterParameterStore:
  """CPU bf16 master parameter mirror for windowed backbone training.

  The store owns CPU tensors. Model parameters can be loaded from the store for
  a layer window or synced back after optimizer updates.
  """

  def __init__(self, tensors: dict[str, torch.Tensor], specs: dict[str, ParameterSpec]):
    self._tensors = tensors
    self._specs = specs

  @classmethod
  def from_model(
    cls,
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    pin_backbone_layers: int = 0,
    names: Iterable[str] | None = None,
  ) -> "CpuMasterParameterStore":
    tensors: dict[str, torch.Tensor] = {}
    specs: dict[str, ParameterSpec] = {}
    selected_names = None if names is None else set(names)

    for name, parameter in model.named_parameters():
      if selected_names is not None and name not in selected_names:
        continue
      layer_index = parameter_layer_index(name)
      should_pin = layer_index is not None and layer_index < pin_backbone_layers
      tensor = parameter.detach().to(device="cpu", dtype=dtype).clone()
      pinned = False
      if should_pin:
        try:
          tensor = tensor.pin_memory()
          pinned = tensor.is_pinned()
        except RuntimeError:
          pinned = False
      tensors[name] = tensor
      specs[name] = ParameterSpec(
        name=name,
        shape=tuple(parameter.shape),
        dtype=dtype,
        numel=parameter.numel(),
        layer_index=layer_index,
        pinned=pinned,
      )

    if selected_names is not None:
      missing = selected_names - set(tensors)
      if missing:
        raise KeyError(f"Model is missing selected parameters: {sorted(missing)}")
    return cls(tensors, specs)

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(self._tensors.keys())

  def subset(self, names: Iterable[str]) -> "CpuMasterParameterStore":
    selected = tuple(names)
    missing = [name for name in selected if name not in self._tensors]
    if missing:
      raise KeyError(f"Parameter store missing tensors: {missing}")
    return CpuMasterParameterStore(
      {name: self._tensors[name] for name in selected},
      {name: self._specs[name] for name in selected},
    )

  def tensor(self, name: str) -> torch.Tensor:
    return self._tensors[name]

  def spec(self, name: str) -> ParameterSpec:
    return self._specs[name]

  def names_for_layers(self, layer_indices: Iterable[int]) -> tuple[str, ...]:
    layers = set(layer_indices)
    return tuple(name for name, spec in self._specs.items() if spec.layer_index in layers)

  def summary(self) -> ParameterStoreSummary:
    total = sum(spec.numel for spec in self._specs.values())
    backbone = sum(spec.numel for spec in self._specs.values() if spec.is_backbone)
    pinned = sum(spec.numel for spec in self._specs.values() if spec.pinned)
    return ParameterStoreSummary(
      total_params=total,
      backbone_params=backbone,
      non_backbone_params=total - backbone,
      pinned_params=pinned,
      tensor_count=len(self._specs),
    )

  def plan_pinning_by_budget(
    self,
    budget_bytes: int,
    *,
    preferred_layer_indices: Iterable[int] | None = None,
  ) -> ParameterPinningPlan:
    if budget_bytes < 0:
      raise ValueError("budget_bytes cannot be negative")
    selected: list[str] = []
    skipped: list[str] = []
    used = 0
    skipped_bytes = 0
    for name in _pinning_order(self._specs, preferred_layer_indices=preferred_layer_indices):
      tensor = self._tensors[name]
      spec = self._specs[name]
      tensor_bytes = tensor.numel() * tensor.element_size()
      if spec.pinned:
        selected.append(name)
        continue
      if used + tensor_bytes <= budget_bytes:
        selected.append(name)
        used += tensor_bytes
      else:
        skipped.append(name)
        skipped_bytes += tensor_bytes
    return ParameterPinningPlan(
      names=tuple(selected),
      pinned_bytes=used,
      skipped_names=tuple(skipped),
      skipped_bytes=skipped_bytes,
    )

  def pin_by_plan(self, plan: ParameterPinningPlan) -> ParameterPinningPlan:
    pinned_bytes = 0
    for name in plan.names:
      if name not in self._tensors:
        raise KeyError(f"Parameter store missing tensor {name}")
      tensor = self._tensors[name]
      if tensor.device.type != "cpu":
        raise RuntimeError(f"Cannot pin non-CPU tensor {name}")
      if not tensor.is_pinned():
        tensor = tensor.pin_memory()
        if not tensor.is_pinned():
          raise RuntimeError(f"Failed to pin parameter tensor {name}")
        self._tensors[name] = tensor
      if not self._specs[name].pinned:
        pinned_bytes += tensor.numel() * tensor.element_size()
        self._specs[name] = replace(self._specs[name], pinned=True)
    return ParameterPinningPlan(
      names=plan.names,
      pinned_bytes=pinned_bytes,
      skipped_names=plan.skipped_names,
      skipped_bytes=plan.skipped_bytes,
    )

  def load_to_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    non_blocking: bool = True,
    allow_first_dim_padding: bool = False,
  ) -> None:
    params = dict(model.named_parameters())
    for name in names:
      if name not in params:
        raise KeyError(f"Model has no parameter named {name}")
      target = params[name]
      source = self._tensors[name]
      target_device = device if device is not None else target.device
      target_dtype = dtype if dtype is not None else (source.dtype if target.is_meta else target.dtype)
      with torch.no_grad():
        if target.is_meta:
          loaded = _prepare_loaded_tensor(
            source,
            target=target,
            device=target_device,
            dtype=target_dtype,
            non_blocking=non_blocking,
            allow_first_dim_padding=allow_first_dim_padding,
          )
          _replace_parameter(model, name, loaded, requires_grad=target.requires_grad)
        elif (
          tuple(source.shape) == tuple(target.shape)
          and torch.device(target_device) == target.device
          and target_dtype == target.dtype
        ):
          target.copy_(source, non_blocking=non_blocking)
        else:
          loaded = _prepare_loaded_tensor(
            source,
            target=target,
            device=target_device,
            dtype=target_dtype,
            non_blocking=non_blocking,
            allow_first_dim_padding=allow_first_dim_padding,
          )
          target.data = loaded

  def sync_from_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    non_blocking: bool = True,
  ) -> None:
    params = dict(model.named_parameters())
    for name in names:
      if name not in params:
        raise KeyError(f"Model has no parameter named {name}")
      source = params[name].detach()
      destination = self._tensors[name]
      copied = source.to(device="cpu", dtype=destination.dtype, non_blocking=non_blocking)
      destination.copy_(copied)

  def evict_from_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    allow_first_dim_padding: bool = False,
  ) -> None:
    """Replace materialized model parameters with meta tensors.

    This releases resident CPU/GPU storage for a layer window while preserving
    the module topology. Optimizers that reference the evicted parameters must be
    rebuilt after eviction.
    """

    params = dict(model.named_parameters())
    for name in names:
      if name not in self._specs:
        raise KeyError(f"Parameter store has no tensor named {name}")
      if name not in params:
        raise KeyError(f"Model has no parameter named {name}")

      target = params[name]
      spec = self._specs[name]
      target_shape = tuple(target.shape)
      if target_shape != spec.shape and not (allow_first_dim_padding and _can_pad_first_dim(spec.shape, target_shape)):
        raise ValueError(f"Shape mismatch for {name}: model={tuple(target.shape)} store={spec.shape}")

      dtype = target.dtype if not target.is_meta else spec.dtype
      meta_tensor = torch.empty(target_shape, device="meta", dtype=dtype)
      _replace_parameter(model, name, meta_tensor, requires_grad=target.requires_grad)

  def state_dict(self) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in self._tensors.items()}

  def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
    missing = set(self._tensors) - set(state)
    unexpected = set(state) - set(self._tensors)
    if missing or unexpected:
      raise ValueError(f"Parameter store state mismatch: missing={sorted(missing)} unexpected={sorted(unexpected)}")
    for name, tensor in state.items():
      self._tensors[name].copy_(tensor.to(dtype=self._tensors[name].dtype))


def _replace_parameter(model: nn.Module, name: str, tensor: torch.Tensor, *, requires_grad: bool) -> None:
  module = model
  if "." in name:
    module_path, parameter_name = name.rsplit(".", 1)
    for part in module_path.split("."):
      module = getattr(module, part)
  else:
    parameter_name = name
  if parameter_name not in module._parameters:
    raise KeyError(f"{name} is not a direct parameter of {module.__class__.__name__}")
  setattr(module, parameter_name, nn.Parameter(tensor, requires_grad=requires_grad))


def _prepare_loaded_tensor(
  source: torch.Tensor,
  *,
  target: torch.Tensor,
  device: torch.device | str,
  dtype: torch.dtype,
  non_blocking: bool,
  allow_first_dim_padding: bool,
) -> torch.Tensor:
  target_shape = tuple(target.shape)
  source_shape = tuple(source.shape)
  loaded = source.to(device=device, dtype=dtype, non_blocking=non_blocking)
  if source_shape == target_shape:
    if loaded.device == source.device and loaded.data_ptr() == source.data_ptr():
      return loaded.clone()
    return loaded
  if not allow_first_dim_padding or not _can_pad_first_dim(source_shape, target_shape):
    raise ValueError(f"Shape mismatch: source={source_shape} target={target_shape}")

  padded = torch.zeros(target_shape, device=device, dtype=dtype)
  row_count = source_shape[0]
  padded[:row_count].copy_(loaded)
  return padded


def _can_pad_first_dim(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
  return (
    len(source_shape) == len(target_shape)
    and len(source_shape) > 0
    and source_shape[0] <= target_shape[0]
    and source_shape[1:] == target_shape[1:]
  )


def _pinning_order(
  specs: dict[str, ParameterSpec],
  *,
  preferred_layer_indices: Iterable[int] | None = None,
) -> tuple[str, ...]:
  preferred_rank = (
    {}
    if preferred_layer_indices is None
    else {int(layer_index): rank for rank, layer_index in enumerate(preferred_layer_indices)}
  )
  return tuple(
    sorted(
      specs,
      key=lambda name: (
        _pinning_layer_group(specs[name], preferred_rank),
        _pinning_layer_rank(specs[name], preferred_rank),
        name,
      ),
    )
  )


def _pinning_layer_group(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
  if spec.layer_index is None:
    return 2
  if int(spec.layer_index) in preferred_rank:
    return 0
  return 1


def _pinning_layer_rank(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
  if spec.layer_index is None:
    return -1
  layer_index = int(spec.layer_index)
  return preferred_rank.get(layer_index, layer_index)
