"""Bounded, version-isolated cache values/gradients for layer-sized execution.

The two byte arenas are allocated once. Typed tensors use independent set_
roots, NOT slices sharing a version counter. A lease is a lifetime contract:
the caller must finish all graph consumers before offloading/releasing it.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
import threading
from types import MappingProxyType
from typing import Any, Callable

import torch


class CacheArenaBackpressure(RuntimeError):
    """The required home still owns live compute or transfer state."""


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _itemsize(dtype: torch.dtype) -> int:
    if not dtype.is_floating_point:
        raise ValueError("cache states must have a floating-point dtype")
    return torch.empty((), dtype=dtype, device="meta").element_size()


def _align(value: int, alignment: int) -> int:
    return (value+alignment-1)//alignment*alignment


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(prod(shape[index+1:]) for index in range(len(shape)))


@dataclass(frozen=True)
class LayerCacheTensorSpec:
    name: str
    dtype: torch.dtype
    max_shape: tuple[int, ...]
    prefix_axis: int | None = None


@dataclass(frozen=True)
class LayerCacheTensorLayout:
    spec: LayerCacheTensorSpec
    offset_bytes: int
    capacity_bytes: int


@dataclass(frozen=True)
class LayerCacheLayerLayout:
    layer_index: int
    home_slot: int
    tensors: tuple[LayerCacheTensorLayout, ...]
    total_bytes: int


@dataclass(frozen=True)
class LayerCacheArenaLayout:
    layers: Mapping[int, LayerCacheLayerLayout]
    slot_capacities_bytes: tuple[int, ...]
    slot_offsets_bytes: tuple[int, ...]
    arena_bytes: int

    @property
    def slot_count(self) -> int:
        return len(self.slot_capacities_bytes)


def plan_layer_cache_layout(
    specs_by_layer: Mapping[int, Sequence[LayerCacheTensorSpec]],
    layer_to_home: Mapping[int, int],
) -> LayerCacheArenaLayout:
    if not specs_by_layer or set(specs_by_layer) != set(layer_to_home):
        raise ValueError("cache specs and home mapping must cover the same nonempty layer set")
    layers = {}
    alignment = 1
    for layer, specs in specs_by_layer.items():
        _integer(layer, "layer index")
        home = _integer(layer_to_home[layer], "home slot")
        packed = []
        offset = 0
        names = set()
        for spec in specs:
            if not spec.name or spec.name in names or not spec.max_shape:
                raise ValueError("cache tensor names must be nonempty and unique")
            names.add(spec.name)
            if any(_integer(size, "max shape", 1) <= 0 for size in spec.max_shape):
                raise ValueError("invalid maximum cache shape")
            if spec.prefix_axis is not None:
                _integer(spec.prefix_axis, "prefix axis")
                if spec.prefix_axis >= len(spec.max_shape):
                    raise ValueError("prefix axis exceeds tensor rank")
            size = _itemsize(spec.dtype)
            alignment = max(alignment, size)
            offset = _align(offset, size)
            capacity = prod(spec.max_shape)*size
            packed.append(LayerCacheTensorLayout(spec, offset, capacity))
            offset += capacity
        if not packed:
            raise ValueError("each layer requires at least one cache tensor")
        layers[layer] = LayerCacheLayerLayout(layer, home, tuple(packed), offset)
    homes = {layout.home_slot for layout in layers.values()}
    if homes != set(range(max(homes)+1)):
        raise ValueError("home slots must be consecutive and every slot must be used")
    capacities = tuple(_align(max(layer.total_bytes for layer in layers.values() if layer.home_slot == home), alignment)
                       for home in range(len(homes)))
    offsets = tuple(sum(capacities[:home]) for home in range(len(homes)))
    return LayerCacheArenaLayout(MappingProxyType(layers), capacities, offsets, sum(capacities))


def plan_qwen_layer_cache_layout(
    text_config: Any,
    layer_types: Sequence[str],
    max_context_tokens: int,
    layer_to_home: Mapping[int, int],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> LayerCacheArenaLayout:
    maximum = _integer(max_context_tokens, "max_context_tokens", 1)
    def field(name: str) -> int:
        value = text_config[name] if isinstance(text_config, Mapping) else getattr(text_config, name)
        return _integer(value, name, 1)
    specs = {}
    for layer, kind in enumerate(layer_types):
        if kind == "full_attention":
            shape = (maximum, field("num_key_value_heads"), field("head_dim"))
            specs[layer] = (LayerCacheTensorSpec("full_key", dtype, shape, 0),
                            LayerCacheTensorSpec("full_value", dtype, shape, 0))
        elif kind == "linear_attention":
            heads = field("linear_num_value_heads")
            key_dim = field("linear_key_head_dim")
            value_dim = field("linear_value_head_dim")
            conv_dim = 2*field("linear_num_key_heads")*key_dim + heads*value_dim
            specs[layer] = (
                LayerCacheTensorSpec("linear_conv", dtype, (1, conv_dim, field("linear_conv_kernel_dim"))),
                LayerCacheTensorSpec("linear_recurrent", torch.float32, (1, heads, key_dim, value_dim)),
            )
        else:
            raise ValueError(f"unsupported cache layer type {kind!r}")
    return plan_layer_cache_layout(specs, layer_to_home)


def _packed_value_layout(layout: LayerCacheArenaLayout) -> LayerCacheArenaLayout:
    """The original layout still owns the BF16 cotangents. Linear states are unchanged."""
    specs = {}
    for index, layer in layout.layers.items():
        items = [item.spec for item in layer.tensors]
        if {s.name for s in items} == {"full_key", "full_value"}:
            packed = []
            for spec in items:
                if spec.dtype != torch.bfloat16 or len(spec.max_shape) != 3 or spec.prefix_axis != 0:
                    raise ValueError("packed attention requires BF16 gradients [tokens, heads, width]")
                packed.append(LayerCacheTensorSpec(spec.name, torch.float8_e4m3fn, spec.max_shape, 0))
                packed.append(LayerCacheTensorSpec(spec.name + "_scale", torch.float32, spec.max_shape[:-1], 0))
            items = packed
        specs[index] = items
    return plan_layer_cache_layout(specs, {i: layer.home_slot for i, layer in layout.layers.items()})


class _ImmediateEvent:
    def wait(self) -> None:
        return None

    def is_complete(self) -> bool:
        return True


class _CudaEvent:
    def __init__(self, event: torch.cuda.Event):
        self.event = event

    def wait(self) -> None:
        self.event.synchronize()

    def is_complete(self) -> bool:
        return bool(self.event.query())

    def wait_on_stream(self, stream: torch.cuda.Stream) -> None:
        stream.wait_event(self.event)


def _wait(event: Any) -> None:
    if isinstance(event, torch.cuda.Event):
        event.synchronize()
    else:
        event.wait()


def _complete(event: Any) -> bool:
    if hasattr(event, "is_complete"):
        return bool(event.is_complete())
    if hasattr(event, "query"):
        return bool(event.query())
    return False


@dataclass(frozen=True)
class LayerCacheIdentity:
    layer_index: int
    parameter_version: int
    segment_id: int
    boundary_id: Hashable
    generation: int


class LayerCacheTransfer:
    def __init__(self, cpu_tensors: Mapping[str, torch.Tensor], event: Any,
                 finalize: Callable[[], None], failure: Callable[[], None], keepalive: tuple[Any, ...]):
        self.cpu_tensors = MappingProxyType(dict(cpu_tensors))
        self.event = event
        self._finalize: Callable[[], None] | None = finalize
        self._failure: Callable[[], None] | None = failure
        self._keepalive = keepalive
        self.completed = False
        self._finish_lock = threading.Lock()

    def _finish(self) -> None:
        with self._finish_lock:
            if not self.completed:
                if self._finalize is not None:
                    self._finalize()
                self.completed = True
                self._keepalive = ()
                # Successful DMA/CPU publication no longer needs its lease or
                # accumulation closure. In particular, do not retain the
                # lease -> transfer -> failure-callback -> lease cycle.
                self._finalize = None
                self._failure = None

    def wait(self) -> Mapping[str, torch.Tensor]:
        if self.completed:
            return self.cpu_tensors
        try:
            _wait(self.event)
            self._finish()
        except BaseException:
            if self._failure is not None:
                self._failure()
            raise
        return self.cpu_tensors

    def is_complete(self) -> bool:
        try:
            if not self.completed and _complete(self.event):
                self._finish()
        except BaseException:
            if self._failure is not None:
                self._failure()
            raise
        return self.completed


class LayerCacheLease:
    def __init__(self, owner: LayerCacheArena, identity: LayerCacheIdentity, home_slot: int,
                 values: dict[str, torch.Tensor], grad_buffers: dict[str, torch.Tensor], requires_grad: bool):
        self._owner = owner
        self.identity = identity
        self.home_slot = home_slot
        self._values = values
        self._grad_buffers = grad_buffers
        self.requires_grad = requires_grad
        self.gradient_seen: set[str] = set()
        self.ready_event: Any = _ImmediateEvent()
        self.release_event: Any = _ImmediateEvent()
        self.gradient_transfer: LayerCacheTransfer | None = None
        self.release_requested = False
        self.quarantined = False
        self.retired = False
        self._hooks: list[Any] = []
        self._source_keepalive: tuple[torch.Tensor, ...] = ()

    @property
    def values(self) -> Mapping[str, torch.Tensor]:
        self._owner._validate(self)
        if self.release_requested:
            raise RuntimeError("cache lease has already been released")
        return MappingProxyType(self._values)

    @property
    def grad_buffers(self) -> Mapping[str, torch.Tensor]:
        self._owner._validate(self)
        return MappingProxyType(self._grad_buffers)


class LayerCacheArena:
    def __init__(self, layout: LayerCacheArenaLayout, *, device: torch.device | str = "cuda",
                 pin_transfer_buffers: bool = True, packed_kv: bool = False,
                 defer_storage: bool = False):
        self.layout = layout
        self.value_layout = _packed_value_layout(layout) if packed_kv else layout
        self.device = torch.device(device)
        self.pin_transfer_buffers = bool(pin_transfer_buffers)
        # Exactly two nonempty device allocations. Zero-length typed wrappers
        # below do not allocate another payload or share version counters.
        self.value_arena = self.grad_arena = None
        if not defer_storage:
            self.value_arena = torch.empty(self.value_layout.arena_bytes, dtype=torch.uint8, device=self.device)
            self.grad_arena = torch.empty(layout.arena_bytes, dtype=torch.uint8, device=self.device)
        self._leases: list[LayerCacheLease | None] = [None]*layout.slot_count
        self._generations = [0]*layout.slot_count
        self._home_locks = tuple(threading.RLock() for _ in range(layout.slot_count))
        self._h2d_stream: torch.cuda.Stream | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._closed = False

    @property
    def allocated_bytes(self) -> int:
        return self.value_layout.arena_bytes + self.layout.arena_bytes

    def bind_workspace(self, values, gradients):
        if self._closed or self.value_arena is not None or self.grad_arena is not None:
            raise RuntimeError("cache workspace was already bound or closed")
        for buf, layout in ((values, self.value_layout), (gradients, self.layout)):
            if (buf.numel() != layout.arena_bytes or buf.dtype != torch.uint8 or not buf.is_contiguous()
                    or buf.device.type != self.device.type
                    or (self.device.index is not None and buf.device != self.device)):
                raise ValueError("invalid deferred cache workspace")
        self.value_arena, self.grad_arena = values, gradients

    def _validate(self, lease: LayerCacheLease) -> None:
        if (self._closed or lease._owner is not self or lease.retired
                or self._leases[lease.home_slot] is not lease
                or lease.identity.generation != self._generations[lease.home_slot]):
            raise RuntimeError("stale or foreign cache lease")
        if lease.quarantined:
            raise RuntimeError("cache home is quarantined until successful close")

    def _quarantine(self, lease: LayerCacheLease) -> None:
        lease.quarantined = True

    def _typed_root(self, arena: torch.Tensor, byte_offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        size = _itemsize(dtype)
        if byte_offset % size or byte_offset+prod(shape)*size > arena.numel():
            raise RuntimeError("cache root alignment or bounds are invalid")
        return torch.empty(0, dtype=dtype, device=self.device).set_(
            arena.untyped_storage(), (arena.storage_offset()+byte_offset)//size, shape, _strides(shape))

    def _retire(self, lease: LayerCacheLease) -> None:
        if lease.gradient_transfer is not None and not lease.gradient_transfer.completed:
            raise RuntimeError("cannot retire a cache lease with pending gradient DMA")
        for hook in lease._hooks:
            hook.remove()
        lease._hooks.clear()
        lease._source_keepalive = ()
        lease._values.clear()
        lease._grad_buffers.clear()
        lease.gradient_transfer = None
        lease.retired = True
        self._leases[lease.home_slot] = None

    def _try_retire(self, lease: LayerCacheLease, *, block: bool) -> bool:
        if not lease.release_requested or lease.quarantined:
            return False
        try:
            events = (lease.ready_event, lease.release_event)
            if block:
                for event in events:
                    _wait(event)
                if lease.gradient_transfer is not None:
                    lease.gradient_transfer.wait()
            else:
                if not all(_complete(event) for event in events):
                    return False
                if lease.gradient_transfer is not None and not lease.gradient_transfer.is_complete():
                    return False
            self._retire(lease)
            return True
        except BaseException:
            self._quarantine(lease)
            raise

    def load_layer(self, layer_index: int, cpu_values: Mapping[str, torch.Tensor], *,
                   parameter_version: int, segment_id: int, boundary_id: Hashable,
                   requires_grad: bool = True, block: bool = False) -> LayerCacheLease:
        _integer(layer_index, "layer_index")
        with self._home_locks[self.layout.layers[layer_index].home_slot]:
            return self._load_layer(layer_index, cpu_values, parameter_version=parameter_version,
                                    segment_id=segment_id, boundary_id=boundary_id,
                                    requires_grad=requires_grad, block=block)

    def _load_layer(self, layer_index: int, cpu_values: Mapping[str, torch.Tensor], *,
                    parameter_version: int, segment_id: int, boundary_id: Hashable,
                    requires_grad: bool, block: bool) -> LayerCacheLease:
        if self._closed:
            raise RuntimeError("cache arena is closed")
        _integer(parameter_version, "parameter_version")
        _integer(segment_id, "segment_id")
        hash(boundary_id)
        layer = self.value_layout.layers[layer_index]
        if set(cpu_values) != {item.spec.name for item in layer.tensors}:
            raise ValueError("CPU cache keys do not match the layer layout")
        prefixes = set()
        for item in layer.tensors:
            source = cpu_values[item.spec.name]
            shape = tuple(source.shape)
            if source.device.type != "cpu" or source.dtype != item.spec.dtype or not source.is_contiguous():
                raise ValueError("CPU cache tensors must be contiguous and have the planned dtype")
            if len(shape) != len(item.spec.max_shape):
                raise ValueError("CPU cache tensor rank mismatch")
            for axis, (actual, maximum) in enumerate(zip(shape, item.spec.max_shape, strict=True)):
                if axis == item.spec.prefix_axis:
                    if not 0 <= actual <= maximum:
                        raise ValueError("cache prefix exceeds max_context_tokens")
                    prefixes.add(actual)
                elif actual != maximum:
                    raise ValueError("CPU cache tensor shape mismatch")
        if len(prefixes) > 1:
            raise ValueError("K/V effective prefix lengths must agree")
        home = layer.home_slot
        previous = self._leases[home]
        if previous is not None and not self._try_retire(previous, block=block):
            raise CacheArenaBackpressure(f"cache home {home} remains active or quarantined")
        self._generations[home] += 1
        values = {}
        gradients = {}
        for item in layer.tensors:
            offset = self.value_layout.slot_offsets_bytes[home]+item.offset_bytes
            shape = tuple(cpu_values[item.spec.name].shape)
            values[item.spec.name] = self._typed_root(self.value_arena, offset, shape, item.spec.dtype)
        for item in self.layout.layers[layer_index].tensors:
            offset = self.layout.slot_offsets_bytes[home]+item.offset_bytes
            shape = tuple(cpu_values[item.spec.name].shape)
            gradients[item.spec.name] = self._typed_root(self.grad_arena, offset, shape, item.spec.dtype)
        identity = LayerCacheIdentity(layer_index, parameter_version, segment_id, boundary_id, self._generations[home])
        lease = LayerCacheLease(self, identity, home, values, gradients, requires_grad)
        self._leases[home] = lease
        lease._source_keepalive = tuple(cpu_values.values())
        stream = None
        try:
            if self.device.type == "cuda":
                if self._h2d_stream is None:
                    self._h2d_stream = torch.cuda.Stream(device=self.device)
                stream = self._h2d_stream
                with torch.cuda.stream(stream), torch.no_grad():
                    for name, value in values.items():
                        value.copy_(cpu_values[name], non_blocking=cpu_values[name].is_pinned())
                    for gradient in gradients.values():
                        gradient.zero_()
                    event = torch.cuda.Event()
                    event.record(stream)
                lease.ready_event = _CudaEvent(event)
            else:
                with torch.no_grad():
                    for name, value in values.items():
                        value.copy_(cpu_values[name])
                    for gradient in gradients.values():
                        gradient.zero_()
            for name, gradient in gradients.items():
                value = values[name]
                if value.dtype != gradient.dtype:  # Packed history receives direct VJP stores only.
                    continue
                value.requires_grad_(requires_grad)
                if requires_grad:
                    value.grad = gradients[name]
                    lease._hooks.append(value.register_hook(lambda gradient, name=name: self._mark_gradient(lease, name, gradient)))
            return lease
        except BaseException as error:
            try:
                if stream is not None:
                    stream.synchronize()
                self._retire(lease)
            except BaseException as cleanup:
                self._quarantine(lease)
                error.add_note(f"cache H2D cleanup failed; home quarantined: {cleanup}")
            raise

    @staticmethod
    def _mark_gradient(lease: LayerCacheLease, name: str, gradient: torch.Tensor) -> torch.Tensor:
        lease.gradient_seen.add(name)
        return gradient

    def validate_direct_gradient_write(self, lease: LayerCacheLease, names: tuple[str, ...]) -> None:
        """Validate an exclusive preallocated destination before a kernel writes.

        Direct shared-prefix attention is an explicit cache-boundary VJP, not
        an additional autograd contribution to an already-bound leaf .grad.
        The owner must retain this lease until its complete segment backward.
        """
        self._validate(lease)
        if not lease.requires_grad or lease.release_requested or lease.gradient_transfer is not None:
            raise RuntimeError("cache lease cannot receive direct gradient writes")
        for name in names:
            if name not in lease._grad_buffers or not self._binding_valid(lease, name):
                raise RuntimeError("direct cache gradient destination is not the bound leaf buffer")
            if name in lease.gradient_seen:
                raise RuntimeError("a direct cache gradient destination already received feedback")

    @staticmethod
    def _binding_valid(lease: LayerCacheLease, name: str) -> bool:
        value, grad = lease._values[name], lease._grad_buffers[name]
        if value.dtype == torch.float8_e4m3fn and grad.dtype == torch.bfloat16:
            return not value.requires_grad and value.grad is None
        return value.grad is grad

    def finish_direct_gradient_write(self, lease: LayerCacheLease, names: tuple[str, ...]) -> None:
        """Publish enqueued stores; normal offload records/waits their producer."""
        self.validate_direct_gradient_write(lease, names)
        lease.gradient_seen.update(names)

    def direct_gradient_buffers(self, lease: LayerCacheLease, names: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
        self.validate_direct_gradient_write(lease, names)
        return tuple(lease._grad_buffers[name] for name in names)

    def wait_ready(self, lease: LayerCacheLease) -> None:
        self._validate(lease)
        try:
            if self.device.type == "cuda" and hasattr(lease.ready_event, "wait_on_stream"):
                lease.ready_event.wait_on_stream(torch.cuda.current_stream(self.device))
            else:
                _wait(lease.ready_event)
        except BaseException:
            self._quarantine(lease)
            raise

    def restore_grad_bindings(self, lease: LayerCacheLease, *, zero: bool = False) -> None:
        self._validate(lease)
        if not lease.requires_grad or lease.release_requested or lease.gradient_transfer is not None:
            raise RuntimeError("cache lease cannot accept another backward")
        self.wait_ready(lease)
        for name, gradient in lease._grad_buffers.items():
            value = lease._values[name]
            if value.dtype != gradient.dtype:
                if not self._binding_valid(lease, name):
                    raise RuntimeError("packed KV cannot own autograd gradients")
                if zero:
                    gradient.zero_()
                continue
            if value.grad is not None and value.grad.data_ptr() != gradient.data_ptr():
                raise RuntimeError("cache gradient binding was replaced; higher-order backward is unsupported")
            value.grad = gradient
            if zero:
                gradient.zero_()
        if zero:
            lease.gradient_seen.clear()

    def offload_gradients(self, lease: LayerCacheLease, target_cpu: Mapping[str, torch.Tensor] | None = None,
                          *, accumulate: bool = False, require_all: bool = True) -> LayerCacheTransfer:
        self._validate(lease)
        if not lease.requires_grad or lease.release_requested or lease.gradient_transfer is not None:
            raise RuntimeError("cache gradients may be offloaded only once after backward")
        expected = {name for name, grad in lease._grad_buffers.items() if grad.numel()}
        if require_all and not expected.issubset(lease.gradient_seen):
            raise RuntimeError(f"cache states received no gradient: {sorted(expected-lease.gradient_seen)}")
        for name in lease._grad_buffers:
            if not self._binding_valid(lease, name):
                raise RuntimeError("cache gradient binding is missing or was replaced")
        pinned = self.device.type == "cuda" and self.pin_transfer_buffers
        if target_cpu is None:
            # There is nothing to add to. Every destination element is overwritten
            # by the transfer, even for inactive states (zeroed on layer load).
            # Avoid a CPU memset and a second pinned allocation for this case.
            accumulate = False
            target_cpu = {name: torch.empty_like(gradient, device="cpu", pin_memory=pinned)
                          for name, gradient in lease._grad_buffers.items()}
        if set(target_cpu) != set(lease._grad_buffers):
            raise ValueError("CPU gradient target keys mismatch")
        for name, value in target_cpu.items():
            source = lease._grad_buffers[name]
            if value.device.type != "cpu" or value.dtype != source.dtype or value.shape != source.shape or not value.is_contiguous():
                raise ValueError("CPU gradient target must match shape/dtype and be contiguous")
        destinations = ({name: torch.empty_like(value, pin_memory=pinned) for name, value in target_cpu.items()}
                        if accumulate else dict(target_cpu))
        stream = None
        try:
            if self.device.type == "cuda":
                if self._d2h_stream is None:
                    self._d2h_stream = torch.cuda.Stream(device=self.device)
                stream = self._d2h_stream
                produced = torch.cuda.Event()
                produced.record(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream), torch.no_grad():
                    stream.wait_event(produced)
                    for name, destination in destinations.items():
                        destination.copy_(lease._grad_buffers[name], non_blocking=destination.is_pinned())
                    event = torch.cuda.Event()
                    event.record(stream)
                ready: Any = _CudaEvent(event)
            else:
                for name, destination in destinations.items():
                    destination.copy_(lease._grad_buffers[name])
                ready = _ImmediateEvent()
        except BaseException as error:
            try:
                if stream is not None:
                    stream.synchronize()
            except BaseException as cleanup:
                self._quarantine(lease)
                error.add_note(f"cache D2H cleanup failed; home quarantined: {cleanup}")
            raise
        def finalize() -> None:
            if accumulate:
                with torch.no_grad():
                    for name, value in target_cpu.items():
                        value.add_(destinations[name])
        transfer = LayerCacheTransfer(target_cpu, ready, finalize, lambda: self._quarantine(lease),
                                      (lease, tuple(destinations.values()), tuple(lease._grad_buffers.values())))
        lease.gradient_transfer = transfer
        return transfer

    def release(self, lease: LayerCacheLease, *, compute_event: Any | None = None,
                discard_gradients: bool = False) -> None:
        self._validate(lease)
        if lease.release_requested:
            return
        if lease.requires_grad and lease.gradient_transfer is None and not discard_gradients:
            raise RuntimeError("offload cache gradients or explicitly discard them before release")
        try:
            if compute_event is None and self.device.type == "cuda":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.device))
                compute_event = _CudaEvent(event)
            lease.release_event = compute_event if compute_event is not None else _ImmediateEvent()
            lease.release_requested = True
            self._try_retire(lease, block=False)
        except BaseException:
            self._quarantine(lease)
            raise

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        active = tuple(lease for lease in self._leases if lease is not None)
        if any(not lease.release_requested and not lease.quarantined for lease in active) and not force:
            raise RuntimeError("cannot close cache arena with active leases")
        # Retain both arenas and every lease if synchronization fails.
        for stream in (self._h2d_stream, self._d2h_stream):
            if stream is not None:
                stream.synchronize()
        if self.device.type == "cuda" and (force or any(lease.quarantined for lease in active)):
            torch.cuda.synchronize(self.device)
        for lease in active:
            _wait(lease.ready_event)
            _wait(lease.release_event)
            if lease.gradient_transfer is not None:
                lease.gradient_transfer.wait()
        for lease in active:
            self._retire(lease)
        self.value_arena = None
        self.grad_arena = None
        self._closed = True
