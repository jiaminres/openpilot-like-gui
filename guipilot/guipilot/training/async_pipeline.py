from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from queue import Empty, Queue
from collections.abc import Mapping
from typing import Protocol

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index


class ReadyEvent(Protocol):
  def wait(self) -> None:
    ...


class LayerSlotStatus(str, Enum):
  EMPTY = "empty"
  H2D_PENDING = "h2d_pending"
  READY = "ready"
  IN_FORWARD = "in_forward"
  NEEDED_FOR_BACKWARD = "needed_for_backward"
  GRAD_D2H_PENDING = "grad_d2h_pending"
  REUSABLE = "reusable"


@dataclass(frozen=True, slots=True)
class LayerParameterSlot:
  slot_id: int
  layer_index: int | None
  status: LayerSlotStatus


@dataclass(frozen=True, slots=True)
class StagedTensorSpec:
  name: str
  shape: tuple[int, ...]
  dtype: torch.dtype
  offset_bytes: int
  num_bytes: int


@dataclass(frozen=True, slots=True)
class LayerParameterTransferResult:
  slot: LayerParameterSlot
  names: tuple[str, ...]
  specs: tuple[StagedTensorSpec, ...]
  bytes_used: int
  staged_tensor_count: int
  direct_tensor_count: int
  ready_event: ReadyEvent
  staging_slot_id: int | None = None


@dataclass(frozen=True, slots=True)
class AsyncGradientBucketSlot:
  slot_id: int
  layer_index: int
  layer_type: str
  tensor_count: int
  numel: int


@dataclass(slots=True)
class _SlotState:
  slot: AsyncGradientBucketSlot
  gradients: dict[str, torch.Tensor]
  ready_event: ReadyEvent


class CpuReadyEvent:
  def __init__(self) -> None:
    self._event = threading.Event()
    self._event.set()

  def wait(self) -> None:
    self._event.wait()


class CudaReadyEvent:
  def __init__(self, event: torch.cuda.Event) -> None:
    self._event = event

  def wait(self) -> None:
    self._event.synchronize()


class AsyncLayerGradientBucketPool:
  """Bounded gradient bucket pool with explicit ready/recycle events.

  The pool models the cross CPU/GPU capacity described by
  `gradient_bucket_layers`: a GPU D2H producer must acquire an empty slot before
  enqueueing gradient copies, and a CPU optimizer consumer recycles the slot only
  after it has finished updating host parameters.
  """

  def __init__(
    self,
    capacity_layers: int,
    *,
    device: torch.device | str = "cuda",
    require_pinned_for_cuda: bool = True,
    d2h_stream: torch.cuda.Stream | None = None,
    max_slot_bytes: int | None = None,
  ) -> None:
    if capacity_layers < 1:
      raise ValueError("capacity_layers must be positive")
    if max_slot_bytes is not None and max_slot_bytes <= 0:
      raise ValueError("max_slot_bytes must be positive when provided")
    self.capacity_layers = capacity_layers
    self.device = torch.device(device)
    self.require_pinned_for_cuda = require_pinned_for_cuda
    self.d2h_stream = d2h_stream
    self.max_slot_bytes = None if max_slot_bytes is None else int(max_slot_bytes)
    self._empty_slots: Queue[int] = Queue(maxsize=capacity_layers)
    for slot_id in range(capacity_layers):
      self._empty_slots.put(slot_id)
    self._ready: dict[int, _SlotState] = {}
    self._slot_storage = _allocate_gradient_slot_storage(
      capacity_layers=capacity_layers,
      max_slot_bytes=self.max_slot_bytes,
      require_pinned_for_cuda=require_pinned_for_cuda and self.device.type == "cuda",
    )
    self._lock = threading.Lock()

  @property
  def used_slots(self) -> int:
    with self._lock:
      return len(self._ready)

  @property
  def free_slots(self) -> int:
    return self.capacity_layers - self.used_slots

  def acquire_from_model(
    self,
    model: nn.Module,
    *,
    layer_index: int,
    layer_type: str,
    clear_model_grads: bool = False,
    block: bool = True,
  ) -> AsyncGradientBucketSlot:
    try:
      slot_id = self._empty_slots.get(block=block)
    except Empty as exc:
      raise RuntimeError("No empty gradient bucket slots available") from exc
    gradients: dict[str, torch.Tensor] = {}
    cuda_sources: list[tuple[torch.Tensor, torch.Tensor]] = []
    numel = 0
    try:
      grad_sources: dict[str, torch.Tensor] = {}
      for name, parameter in model.named_parameters():
        if parameter_layer_index(name) != layer_index:
          continue
        if parameter.grad is not None:
          grad_sources[name] = parameter.grad.detach()

      if self._slot_storage is not None:
        gradients = _allocate_slot_gradient_destinations(
          grad_sources,
          self._slot_storage[slot_id],
          max_slot_bytes=self.max_slot_bytes or 0,
        )
      else:
        gradients = {
          name: _allocate_cpu_gradient_destination(
            grad,
            require_pinned_for_cuda=self.require_pinned_for_cuda,
          )
          for name, grad in grad_sources.items()
        }
      for name, parameter in model.named_parameters():
        if name not in grad_sources:
          continue
        grad = grad_sources[name]
        dst = gradients[name]
        if grad.device.type == "cuda":
          cuda_sources.append((dst, grad))
        else:
          dst.copy_(grad)
        numel += dst.numel()
        if clear_model_grads:
          parameter.grad = None

      ready_event = self._enqueue_cuda_copies(cuda_sources)
      slot = AsyncGradientBucketSlot(
        slot_id=slot_id,
        layer_index=layer_index,
        layer_type=layer_type,
        tensor_count=len(gradients),
        numel=numel,
      )
      with self._lock:
        self._ready[slot_id] = _SlotState(slot=slot, gradients=gradients, ready_event=ready_event)
      return slot
    except Exception:
      self._empty_slots.put(slot_id)
      raise

  def gradients(self, slot_id: int, *, wait: bool = True) -> dict[str, torch.Tensor]:
    with self._lock:
      state = self._ready[slot_id]
    if wait:
      state.ready_event.wait()
    return dict(state.gradients)

  def wait_ready(self, slot_id: int) -> None:
    with self._lock:
      state = self._ready[slot_id]
    state.ready_event.wait()

  def release(self, slot_id: int) -> None:
    with self._lock:
      if slot_id not in self._ready:
        raise KeyError(f"Unknown gradient bucket slot {slot_id}")
      del self._ready[slot_id]
    self._empty_slots.put(slot_id)

  def slot_storage(self, slot_id: int) -> torch.Tensor:
    if self._slot_storage is None:
      raise RuntimeError("Gradient bucket pool was not created with preallocated slot storage")
    return self._slot_storage[slot_id]

  def _enqueue_cuda_copies(self, copies: list[tuple[torch.Tensor, torch.Tensor]]) -> ReadyEvent:
    if not copies:
      return CpuReadyEvent()
    if not torch.cuda.is_available():
      raise RuntimeError("CUDA gradients were provided, but torch reports CUDA unavailable")
    stream = self.d2h_stream
    if stream is None:
      stream = torch.cuda.Stream(device=copies[0][1].device)
      self.d2h_stream = stream
    with torch.cuda.stream(stream):
      for dst, src in copies:
        if self.require_pinned_for_cuda and not dst.is_pinned():
          raise RuntimeError("CUDA D2H gradient destination is not pinned")
        dst.copy_(src, non_blocking=True)
      event = torch.cuda.Event()
      event.record(stream)
    return CudaReadyEvent(event)


def _allocate_cpu_gradient_destination(
  grad: torch.Tensor,
  *,
  require_pinned_for_cuda: bool,
) -> torch.Tensor:
  if grad.device.type != "cuda":
    return torch.empty_like(grad, device="cpu")
  if require_pinned_for_cuda and not torch.cuda.is_available():
    raise RuntimeError("Pinned CUDA D2H path requires CUDA-enabled torch")
  dst = torch.empty(
    tuple(grad.shape),
    dtype=grad.dtype,
    layout=grad.layout,
    device="cpu",
    pin_memory=require_pinned_for_cuda,
  )
  if require_pinned_for_cuda and not dst.is_pinned():
    raise RuntimeError("CUDA D2H gradient destination allocation is not pinned")
  return dst


def _allocate_gradient_slot_storage(
  *,
  capacity_layers: int,
  max_slot_bytes: int | None,
  require_pinned_for_cuda: bool,
) -> tuple[torch.Tensor, ...] | None:
  if max_slot_bytes is None:
    return None
  if require_pinned_for_cuda and not torch.cuda.is_available():
    raise RuntimeError("Pinned CUDA D2H gradient buckets require CUDA-enabled torch")
  storage = tuple(
    torch.empty(
      max_slot_bytes,
      dtype=torch.uint8,
      device="cpu",
      pin_memory=require_pinned_for_cuda,
    )
    for _ in range(capacity_layers)
  )
  if require_pinned_for_cuda:
    for slot_id, tensor in enumerate(storage):
      if not tensor.is_pinned():
        raise RuntimeError(f"Gradient bucket slot {slot_id} allocation is not pinned")
  return storage


def _allocate_slot_gradient_destinations(
  gradients: Mapping[str, torch.Tensor],
  storage: torch.Tensor,
  *,
  max_slot_bytes: int,
) -> dict[str, torch.Tensor]:
  specs = _build_staged_specs_from_tensors(gradients, require_cpu=False)
  bytes_used = max((spec.offset_bytes + spec.num_bytes for spec in specs), default=0)
  if bytes_used > max_slot_bytes:
    raise RuntimeError(
      "Gradient bucket slot capacity exceeded: "
      f"needed={bytes_used} capacity={max_slot_bytes}"
    )
  return {spec.name: _storage_view(storage, spec) for spec in specs}


class LayerParameterSlotPool:
  """Layer parameter slot state machine for H2D/compute/D2H scheduling."""

  _ALLOWED: dict[LayerSlotStatus, tuple[LayerSlotStatus, ...]] = {
    LayerSlotStatus.EMPTY: (LayerSlotStatus.H2D_PENDING,),
    LayerSlotStatus.H2D_PENDING: (LayerSlotStatus.READY,),
    LayerSlotStatus.READY: (LayerSlotStatus.IN_FORWARD,),
    LayerSlotStatus.IN_FORWARD: (LayerSlotStatus.NEEDED_FOR_BACKWARD,),
    LayerSlotStatus.NEEDED_FOR_BACKWARD: (LayerSlotStatus.GRAD_D2H_PENDING,),
    LayerSlotStatus.GRAD_D2H_PENDING: (LayerSlotStatus.REUSABLE,),
    LayerSlotStatus.REUSABLE: (LayerSlotStatus.H2D_PENDING, LayerSlotStatus.EMPTY),
  }

  def __init__(self, capacity_layers: int) -> None:
    if capacity_layers < 1:
      raise ValueError("capacity_layers must be positive")
    self.capacity_layers = capacity_layers
    self._slots = {
      slot_id: LayerParameterSlot(slot_id=slot_id, layer_index=None, status=LayerSlotStatus.EMPTY)
      for slot_id in range(capacity_layers)
    }
    self._empty_slots: Queue[int] = Queue(maxsize=capacity_layers)
    for slot_id in range(capacity_layers):
      self._empty_slots.put(slot_id)
    self._lock = threading.Lock()

  @property
  def free_slots(self) -> int:
    return self._empty_slots.qsize()

  def acquire_for_h2d(self, *, layer_index: int, block: bool = True) -> LayerParameterSlot:
    try:
      slot_id = self._empty_slots.get(block=block)
    except Empty as exc:
      raise RuntimeError("No reusable layer parameter slots available") from exc
    with self._lock:
      current = self._slots[slot_id]
      if current.status not in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE):
        self._empty_slots.put(slot_id)
        raise RuntimeError(f"Slot {slot_id} is not reusable: {current.status.value}")
      slot = LayerParameterSlot(slot_id=slot_id, layer_index=layer_index, status=LayerSlotStatus.H2D_PENDING)
      self._slots[slot_id] = slot
      return slot

  def mark_ready(self, slot_id: int) -> LayerParameterSlot:
    return self._transition(slot_id, LayerSlotStatus.READY)

  def mark_in_forward(self, slot_id: int) -> LayerParameterSlot:
    return self._transition(slot_id, LayerSlotStatus.IN_FORWARD)

  def mark_needed_for_backward(self, slot_id: int) -> LayerParameterSlot:
    return self._transition(slot_id, LayerSlotStatus.NEEDED_FOR_BACKWARD)

  def mark_grad_d2h_pending(self, slot_id: int) -> LayerParameterSlot:
    return self._transition(slot_id, LayerSlotStatus.GRAD_D2H_PENDING)

  def mark_reusable(self, slot_id: int) -> LayerParameterSlot:
    slot = self._transition(slot_id, LayerSlotStatus.REUSABLE)
    self._empty_slots.put(slot_id)
    return slot

  def release(self, slot_id: int, *, allow_h2d_pending: bool = False) -> LayerParameterSlot:
    """Return a caller-owned slot to the reusable queue after compute is done."""

    with self._lock:
      current = self._slots[slot_id]
      if current.status == LayerSlotStatus.EMPTY:
        raise RuntimeError(f"Cannot release empty layer parameter slot {slot_id}")
      if current.status == LayerSlotStatus.H2D_PENDING and not allow_h2d_pending:
        raise RuntimeError(f"Cannot release H2D-pending layer parameter slot {slot_id}")
      if current.status == LayerSlotStatus.REUSABLE:
        return current
      slot = LayerParameterSlot(slot_id=slot_id, layer_index=None, status=LayerSlotStatus.REUSABLE)
      self._slots[slot_id] = slot
    self._empty_slots.put(slot_id)
    return slot

  def slot(self, slot_id: int) -> LayerParameterSlot:
    with self._lock:
      return self._slots[slot_id]

  def _transition(self, slot_id: int, status: LayerSlotStatus) -> LayerParameterSlot:
    with self._lock:
      current = self._slots[slot_id]
      allowed = self._ALLOWED[current.status]
      if status not in allowed:
        raise RuntimeError(f"Invalid layer slot transition: {current.status.value} -> {status.value}")
      slot = LayerParameterSlot(slot_id=slot_id, layer_index=current.layer_index, status=status)
      if status == LayerSlotStatus.EMPTY:
        slot = LayerParameterSlot(slot_id=slot_id, layer_index=None, status=status)
      self._slots[slot_id] = slot
      return slot


class PinnedTensorStagingBuffer:
  """Fixed-size CPU uint8 staging buffer for batched transfer packing."""

  def __init__(self, capacity_bytes: int, *, pin_memory: bool = True) -> None:
    if capacity_bytes <= 0:
      raise ValueError("capacity_bytes must be positive")
    if pin_memory and not torch.cuda.is_available():
      raise RuntimeError("Pinned staging buffer requires CUDA-enabled torch")
    self.capacity_bytes = int(capacity_bytes)
    self.storage = torch.empty(
      self.capacity_bytes,
      dtype=torch.uint8,
      device="cpu",
      pin_memory=pin_memory,
    )
    if pin_memory and not self.storage.is_pinned():
      raise RuntimeError("Staging buffer allocation is not pinned")
    self._cursor = 0

  @property
  def used_bytes(self) -> int:
    return self._cursor

  @property
  def free_bytes(self) -> int:
    return self.capacity_bytes - self._cursor

  def reset(self) -> None:
    self._cursor = 0

  def stage_tensors(self, tensors: Mapping[str, torch.Tensor], *, reset: bool = True) -> tuple[StagedTensorSpec, ...]:
    if reset:
      self.reset()
    specs: list[StagedTensorSpec] = []
    for name, tensor in tensors.items():
      if tensor.device.type != "cpu":
        raise RuntimeError(f"Cannot stage non-CPU tensor {name}")
      source = tensor.detach().contiguous()
      byte_view = source.view(torch.uint8).view(-1)
      num_bytes = int(byte_view.numel())
      offset = self._cursor
      end = offset + num_bytes
      if end > self.capacity_bytes:
        raise RuntimeError(
          "Staging buffer capacity exceeded: "
          f"needed={end} capacity={self.capacity_bytes}"
        )
      self.storage[offset:end].copy_(byte_view)
      specs.append(
        StagedTensorSpec(
          name=name,
          shape=tuple(tensor.shape),
          dtype=tensor.dtype,
          offset_bytes=offset,
          num_bytes=num_bytes,
        )
      )
      self._cursor = end
    return tuple(specs)

  def view(self, spec: StagedTensorSpec) -> torch.Tensor:
    end = spec.offset_bytes + spec.num_bytes
    if spec.offset_bytes < 0 or end > self.capacity_bytes:
      raise ValueError(f"Staged tensor spec is outside buffer: {spec}")
    return self.storage[spec.offset_bytes:end].view(spec.dtype).view(spec.shape)


class LayerParameterTransferPool:
  """Preallocated layer parameter transfer slots.

  Each slot owns a flat uint8 storage tensor on the target device. Loading a
  layer copies CPU master parameters into the slot and binds model parameters to
  views of that storage. The class is intentionally stream/event based so the
  caller can later overlap H2D copies with compute.
  """

  def __init__(
    self,
    model: nn.Module,
    *,
    capacity_layers: int,
    max_layer_bytes: int,
    device: torch.device | str = "cuda",
    h2d_stream: torch.cuda.Stream | None = None,
    staging_buffer: PinnedTensorStagingBuffer | None = None,
    staging_capacity_layers: int | None = None,
    force_staging: bool = False,
  ) -> None:
    if max_layer_bytes <= 0:
      raise ValueError("max_layer_bytes must be positive")
    if staging_capacity_layers is not None and staging_capacity_layers <= 0:
      raise ValueError("staging_capacity_layers must be positive when provided")
    self.model = model
    self.device = torch.device(device)
    if self.device.type == "cuda" and not torch.cuda.is_available():
      raise RuntimeError("CUDA layer transfer pool requires CUDA-enabled torch")
    self.max_layer_bytes = int(max_layer_bytes)
    self.slot_pool = LayerParameterSlotPool(capacity_layers)
    self.h2d_stream = h2d_stream
    self.force_staging = force_staging
    self.staging_capacity_layers = capacity_layers if staging_capacity_layers is None else int(staging_capacity_layers)
    self.staging_buffer = staging_buffer
    if self.staging_buffer is None and (self.device.type == "cuda" or self.force_staging):
      self.staging_buffer = PinnedTensorStagingBuffer(
        self.max_layer_bytes * self.staging_capacity_layers,
        pin_memory=self.device.type == "cuda",
      )
    if self.device.type == "cuda" and self.staging_buffer is not None and not self.staging_buffer.storage.is_pinned():
      raise RuntimeError("CUDA H2D staging buffer must be pinned")
    if self.staging_buffer is not None:
      required_staging_bytes = self.max_layer_bytes * self.staging_capacity_layers
      if self.staging_buffer.capacity_bytes < required_staging_bytes:
        raise RuntimeError(
          "H2D staging buffer is smaller than the transfer slot ring: "
          f"capacity={self.staging_buffer.capacity_bytes} required={required_staging_bytes}"
        )
    self._empty_staging_slots: Queue[int] | None = None
    if self.staging_buffer is not None:
      self._empty_staging_slots = Queue(maxsize=self.staging_capacity_layers)
      for staging_slot_id in range(self.staging_capacity_layers):
        self._empty_staging_slots.put(staging_slot_id)
    self._active_staging_keys: set[tuple[int, int, int]] = set()
    self._staging_lock = threading.Lock()
    self._slot_reuse_events: dict[int, ReadyEvent] = {}
    self._slot_reuse_lock = threading.Lock()
    self._slot_storage = tuple(
      torch.empty(self.max_layer_bytes, dtype=torch.uint8, device=self.device)
      for _ in range(capacity_layers)
    )
    self._slot_specs: dict[int, tuple[StagedTensorSpec, ...]] = {}

  @property
  def free_parameter_slots(self) -> int:
    return self.slot_pool.free_slots

  def load_layer(
    self,
    parameter_store,
    *,
    layer_index: int,
    names: tuple[str, ...] | None = None,
    bind_to_model: bool = True,
    block: bool = True,
  ) -> LayerParameterTransferResult:
    selected_names = names if names is not None else parameter_store.names_for_layers([layer_index])
    if not selected_names:
      raise ValueError(f"No parameter names found for layer {layer_index}")
    tensors = {name: parameter_store.tensor(name) for name in selected_names}
    specs = _build_staged_specs(tensors)
    bytes_used = max((spec.offset_bytes + spec.num_bytes for spec in specs), default=0)
    if bytes_used > self.max_layer_bytes:
      raise RuntimeError(
        "Layer parameter slot capacity exceeded: "
        f"needed={bytes_used} capacity={self.max_layer_bytes}"
      )

    slot = self.slot_pool.acquire_for_h2d(layer_index=layer_index, block=block)
    self._wait_slot_reuse_event(slot.slot_id)
    storage = self._slot_storage[slot.slot_id]
    try:
      ready_event, staged_count, direct_count, staging_slot_id = self._copy_tensors_to_slot(
        slot.slot_id,
        storage,
        tensors,
        specs,
        block=block,
      )
      ready_slot = self.slot_pool.mark_ready(slot.slot_id)
      self._slot_specs[slot.slot_id] = specs
      if bind_to_model:
        self.bind_slot_to_model(ready_slot.slot_id)
      return LayerParameterTransferResult(
        slot=ready_slot,
        names=selected_names,
        specs=specs,
        bytes_used=bytes_used,
        staged_tensor_count=staged_count,
        direct_tensor_count=direct_count,
        ready_event=ready_event,
        staging_slot_id=staging_slot_id,
      )
    except Exception:
      # The slot cannot be trusted after a partial copy. Mark it through the
      # lifecycle to reusable so callers are not deadlocked during tests.
      self.release_loaded_slot(slot.slot_id, allow_h2d_pending=True)
      raise

  def bind_slot_to_model(self, slot_id: int) -> None:
    specs = self._slot_specs[slot_id]
    storage = self._slot_storage[slot_id]
    for spec in specs:
      _replace_model_parameter_with_view(
        self.model,
        spec.name,
        _storage_view(storage, spec),
      )

  def wait_ready(self, result: LayerParameterTransferResult) -> None:
    result.ready_event.wait()
    self._release_result_staging_slot(result)

  def slot_storage(self, slot_id: int) -> torch.Tensor:
    return self._slot_storage[slot_id]

  def slot_view(self, slot_id: int, spec: StagedTensorSpec) -> torch.Tensor:
    return _storage_view(self._slot_storage[slot_id], spec)

  def mark_in_forward(self, slot_id: int) -> LayerParameterSlot:
    return self.slot_pool.mark_in_forward(slot_id)

  def mark_needed_for_backward(self, slot_id: int) -> LayerParameterSlot:
    return self.slot_pool.mark_needed_for_backward(slot_id)

  def mark_grad_d2h_pending(self, slot_id: int) -> LayerParameterSlot:
    return self.slot_pool.mark_grad_d2h_pending(slot_id)

  def mark_reusable(self, slot_id: int) -> LayerParameterSlot:
    return self.slot_pool.mark_reusable(slot_id)

  def release_loaded_slot(
    self,
    slot_id: int,
    *,
    allow_h2d_pending: bool = False,
    reuse_ready_event: ReadyEvent | None = None,
  ) -> LayerParameterSlot:
    self._slot_specs.pop(slot_id, None)
    if reuse_ready_event is not None:
      with self._slot_reuse_lock:
        self._slot_reuse_events[slot_id] = reuse_ready_event
    return self.slot_pool.release(slot_id, allow_h2d_pending=allow_h2d_pending)

  def _wait_slot_reuse_event(self, slot_id: int) -> None:
    with self._slot_reuse_lock:
      event = self._slot_reuse_events.pop(slot_id, None)
    if event is not None:
      event.wait()

  def _copy_tensors_to_slot(
    self,
    slot_id: int,
    storage: torch.Tensor,
    tensors: Mapping[str, torch.Tensor],
    specs: tuple[StagedTensorSpec, ...],
    *,
    block: bool,
  ) -> tuple[ReadyEvent, int, int, int | None]:
    staged_count = 0
    direct_count = 0
    needs_staging = self.force_staging or (
      self.device.type == "cuda" and any(not tensor.is_pinned() for tensor in tensors.values())
    )
    staging_slot_id: int | None = self._acquire_staging_slot(block=block) if needs_staging else None
    if self.device.type == "cuda":
      stream = self.h2d_stream
      if stream is None:
        stream = torch.cuda.Stream(device=self.device)
        self.h2d_stream = stream
      try:
        with torch.cuda.stream(stream):
          for spec in specs:
            source = tensors[spec.name]
            target = _storage_view(storage, spec)
            if not self.force_staging and source.is_pinned():
              target.copy_(source, non_blocking=True)
              direct_count += 1
              continue
            if staging_slot_id is None:
              raise RuntimeError(f"Parameter {spec.name} requires pinned staging before H2D")
            staging_view = self._staging_view(staging_slot_id, spec)
            staging_view.copy_(source)
            target.copy_(staging_view, non_blocking=True)
            staged_count += 1
          event = torch.cuda.Event()
          event.record(stream)
        ready_event = CudaReadyEvent(event)
        if staging_slot_id is not None:
          self._register_staging_slot(slot_id, staging_slot_id, ready_event)
        return ready_event, staged_count, direct_count, staging_slot_id
      except Exception:
        if staging_slot_id is not None:
          self._release_staging_slot(staging_slot_id)
        raise

    try:
      for spec in specs:
        source = tensors[spec.name]
        target = _storage_view(storage, spec)
        if self.force_staging:
          if staging_slot_id is None:
            raise RuntimeError("force_staging requires a staging buffer")
          staging_view = self._staging_view(staging_slot_id, spec)
          staging_view.copy_(source)
          target.copy_(staging_view)
          staged_count += 1
        else:
          target.copy_(source)
          direct_count += 1
      return CpuReadyEvent(), staged_count, direct_count, None
    finally:
      if staging_slot_id is not None:
        self._release_staging_slot(staging_slot_id)

  def _acquire_staging_slot(self, *, block: bool) -> int:
    if self.staging_buffer is None or self._empty_staging_slots is None:
      raise RuntimeError("H2D staging buffer is not configured")
    try:
      return self._empty_staging_slots.get(block=block)
    except Empty as exc:
      raise RuntimeError("No reusable H2D staging slots available") from exc

  def _register_staging_slot(self, slot_id: int, staging_slot_id: int, ready_event: ReadyEvent) -> None:
    with self._staging_lock:
      self._active_staging_keys.add((slot_id, staging_slot_id, id(ready_event)))

  def _release_result_staging_slot(self, result: LayerParameterTransferResult) -> None:
    if result.staging_slot_id is None:
      return
    key = (result.slot.slot_id, result.staging_slot_id, id(result.ready_event))
    with self._staging_lock:
      if key not in self._active_staging_keys:
        return
      self._active_staging_keys.remove(key)
    self._release_staging_slot(result.staging_slot_id)

  def _release_staging_slot(self, staging_slot_id: int) -> None:
    if self._empty_staging_slots is None:
      return
    self._empty_staging_slots.put(staging_slot_id)

  def _staging_view(self, staging_slot_id: int, spec: StagedTensorSpec) -> torch.Tensor:
    if self.staging_buffer is None:
      raise RuntimeError("H2D staging buffer is not configured")
    offset = staging_slot_id * self.max_layer_bytes + spec.offset_bytes
    end = offset + spec.num_bytes
    if offset < 0 or end > self.staging_buffer.capacity_bytes:
      raise RuntimeError(
        "Staged tensor spec is outside slot-local H2D staging buffer: "
        f"staging_slot={staging_slot_id} name={spec.name}"
      )
    return self.staging_buffer.storage[offset:end].view(spec.dtype).view(spec.shape)


def _build_staged_specs(tensors: Mapping[str, torch.Tensor]) -> tuple[StagedTensorSpec, ...]:
  return _build_staged_specs_from_tensors(tensors, require_cpu=True)


def _build_staged_specs_from_tensors(
  tensors: Mapping[str, torch.Tensor],
  *,
  require_cpu: bool,
) -> tuple[StagedTensorSpec, ...]:
  specs: list[StagedTensorSpec] = []
  offset = 0
  for name, tensor in tensors.items():
    if require_cpu and tensor.device.type != "cpu":
      raise RuntimeError(f"Cannot transfer non-CPU master tensor {name}")
    if not tensor.is_contiguous():
      raise RuntimeError(f"Parameter tensor {name} must be contiguous")
    item_size = tensor.element_size()
    offset = _align_to(offset, item_size)
    num_bytes = tensor.numel() * item_size
    specs.append(
      StagedTensorSpec(
        name=name,
        shape=tuple(tensor.shape),
        dtype=tensor.dtype,
        offset_bytes=offset,
        num_bytes=num_bytes,
      )
    )
    offset += num_bytes
  return tuple(specs)


def _align_to(value: int, alignment: int) -> int:
  if alignment <= 1:
    return value
  remainder = value % alignment
  return value if remainder == 0 else value + alignment - remainder


def _storage_view(storage: torch.Tensor, spec: StagedTensorSpec) -> torch.Tensor:
  end = spec.offset_bytes + spec.num_bytes
  if end > storage.numel():
    raise RuntimeError(f"Spec {spec.name} exceeds slot storage")
  return storage[spec.offset_bytes:end].view(spec.dtype).view(spec.shape)


def _replace_model_parameter_with_view(model: nn.Module, name: str, view: torch.Tensor) -> None:
  module = model
  if "." in name:
    module_path, parameter_name = name.rsplit(".", 1)
    for part in module_path.split("."):
      module = getattr(module, part)
  else:
    parameter_name = name
  if parameter_name not in module._parameters:
    raise KeyError(f"{name} is not a direct parameter of {module.__class__.__name__}")
  existing = module._parameters[parameter_name]
  requires_grad = True if existing is None else bool(existing.requires_grad)
  module._parameters[parameter_name] = nn.Parameter(view, requires_grad=requires_grad)
