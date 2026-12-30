"""Explicit ownership of in-place CUDA registration for frozen CPU buckets.

Only complete owned CPU uint8 roots are eligible. No tensor, weight, address,
offset, dtype or bucket layout is replaced. External registrations do not belong
to Torch's caching host allocator, so this owner strongly retains A and requires
all producers/consumers to stop before close drains and unregisters it.

There is deliberately no destructor that unregisters or releases active A.
Global live/quarantine retention survives a caller dropping a runtime. Explicit
successful close is the only normal path that removes that ownership.
"""
from __future__ import annotations

from dataclasses import dataclass
import mmap
from numbers import Integral
import struct
import threading
import weakref
from typing import Any, Callable

import torch

from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterPinningPlan


_PAGE_SIZE = mmap.PAGESIZE
_REGISTRATION_LOCK = threading.RLock()
_ACTIVE_HOST_REGISTRATIONS: dict[int, FrozenHostRegistrationOwner] = {}
_QUARANTINED_HOST_REGISTRATIONS: dict[int, FrozenHostRegistrationOwner] = {}


@dataclass(frozen=True, slots=True)
class _Region:
    bucket_index: int
    storage: torch.Tensor
    names: tuple[str, ...]
    address: int
    payload_bytes: int
    page_start: int
    page_end: int


def _overlap(left: _Region, right: _Region) -> bool:
    return left.page_start < right.page_end and right.page_start < left.page_end


def _region(store: CpuMasterParameterStore, bucket_index: int) -> _Region:
    storage = store.bucket_storage(bucket_index)
    if storage.device.type != 'cpu' or storage.dtype != torch.uint8:
        raise ValueError('host registration requires CPU uint8 bucket storage')
    if (storage.layout != torch.strided or storage.ndim != 1 or not storage.is_contiguous()
            or storage.storage_offset() != 0 or storage._base is not None
            or storage.numel() <= 0 or storage.untyped_storage().nbytes() != storage.numel()):
        raise ValueError('host registration requires complete contiguous owned bucket roots')
    address, size = int(storage.data_ptr()), int(storage.numel())
    if address <= 0 or address + size > (1 << (8 * struct.calcsize('P'))):
        raise ValueError('host registration bucket address range is invalid')
    bucket = store.bucket_layout.buckets[bucket_index]
    if tuple(store.bucket_names(bucket_index)) != tuple(bucket.names):
        raise ValueError('host registration cannot use an incomplete bucket subset')
    for spec in bucket.tensor_specs:
        tensor = store.tensor(spec.name)
        if (tensor.device.type != 'cpu' or tensor.layout != torch.strided or tensor.requires_grad
                or not tensor.is_contiguous() or tensor.dtype != spec.dtype
                or tuple(tensor.shape) != tuple(spec.shape)
                or tensor.numel() * tensor.element_size() != spec.num_bytes
                or spec.offset_bytes < 0 or spec.offset_bytes + spec.num_bytes > size
                or tensor.untyped_storage().data_ptr() != address
                or tensor.data_ptr() != address + spec.offset_bytes):
            raise ValueError('host registration parameter views must match the complete CPU bucket layout')
    return _Region(bucket_index, storage, tuple(bucket.names), address, size,
                   address // _PAGE_SIZE * _PAGE_SIZE,
                   (address + size + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE)


def registration_size(store: CpuMasterParameterStore, names: tuple[str, ...]) -> tuple[int, int]:
    """Exact payload and page coverage using the registration path's own geometry."""
    regions = [_region(store, i) for i in store.bucket_indices_for_names(names)]
    return sum(r.payload_bytes for r in regions), sum(r.page_end - r.page_start for r in regions)


class FrozenHostRegistrationOwner:
    """Runtime-only page-registration lease; call close after GPU users stop.

    ``api`` is injectable for CPU tests and follows public cudart signatures:
    cudaHostRegister(address, size, 0), cudaHostUnregister(address), returning
    integer status codes. ``synchronize`` is an optional no-argument drain.
    With an injected API, the owner never calls CUDA except that injected drain.
    """

    @classmethod
    def from_store(
        cls, store: CpuMasterParameterStore, *, plan: ParameterPinningPlan,
        device: torch.device | str, api: Any | None = None,
        synchronize: Callable[[], None] | None = None,
    ) -> FrozenHostRegistrationOwner | None:
        if isinstance(plan.pinned_bytes, bool) or not isinstance(plan.pinned_bytes, Integral) or plan.pinned_bytes < 0:
            raise ValueError('host registration plan byte budget must be nonnegative')
        names = tuple(plan.names)
        if len(set(names)) != len(names):
            raise ValueError('host registration plan names must be unique')
        # Zero is an additional-lock budget. In particular, do not inspect
        # is_pinned or initialize cudart just to rediscover existing pinning.
        if not names or int(plan.pinned_bytes) == 0:
            return None
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError('host registration requires a CUDA target device')
        visible = set(store.names)
        if any(name not in visible for name in names):
            raise ValueError('host registration plan contains unknown bucket parameter names')
        selected = set(names)
        indices = store.bucket_indices_for_names(names)
        for index in indices:
            if not set(store.bucket_layout.buckets[index].names).issubset(selected):
                raise ValueError('host registration plan must select complete buckets')
        with _REGISTRATION_LOCK:
            # Check every visible bucket's page coverage before any API call:
            # pinning one partial shared page must not make an unselected
            # bucket accidentally take a mixed registered/pageable direct copy.
            all_regions = tuple(_region(store, index) for index in store.visible_bucket_indices())
            by_index = {region.bucket_index: region for region in all_regions}
            requested = tuple(by_index[index] for index in indices)
            for region in requested:
                if any(other.bucket_index != region.bucket_index and _overlap(region, other) for other in all_regions):
                    raise ValueError('host registration bucket logical/page coverage overlap')
                for owner in _ACTIVE_HOST_REGISTRATIONS.values():
                    if any(_overlap(region, active) for active in owner._regions):
                        raise ValueError('host registration overlaps another live registration owner')
            regions = tuple(region for region in requested if not region.storage.is_pinned())
            if not regions:
                store.refresh_pinned_metadata(names)
                return None
            if sum(region.payload_bytes for region in regions) > int(plan.pinned_bytes):
                raise ValueError('host registration complete bucket payload exceeds plan budget')
            owner = cls(store, regions, device=device, api=api, synchronize=synchronize)
            # A missing binding/runtime initialization failure happens before
            # any registration attempt, not an ambiguously acquired region.
            owner._ensure_api()
            try:
                owner._register()
                store.refresh_pinned_metadata(names)
            except BaseException as error:
                # Only successful calls acquired unregister obligations.
                # Never unregister the failed/already-registered region.
                try:
                    owner.close()
                except BaseException as cleanup:
                    owner.quarantine()
                    error.add_note(f'host registration rollback failed: {type(cleanup).__name__}')
                raise
            return owner

    @classmethod
    def from_buffer(cls, buffer, *, device, budget):
        """Register one fixed transfer buffer, with no rounded pinned copy."""
        if (buffer.device.type != 'cpu' or buffer.dtype != torch.uint8 or buffer.ndim != 1
                or not buffer.is_contiguous() or buffer.storage_offset() != 0
                or buffer._base is not None or buffer.untyped_storage().nbytes() != buffer.numel()):
            raise ValueError('expected a complete owned CPU byte buffer')
        start, size = buffer.data_ptr(), buffer.numel()
        region = _Region(0, buffer, (), start, size, start // _PAGE_SIZE * _PAGE_SIZE,
                         (start + size + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE)
        if not size or region.page_end - region.page_start > budget or torch.device(device).type != 'cuda':
            return None
        with _REGISTRATION_LOCK:
            if any(_overlap(region, r) for o in _ACTIVE_HOST_REGISTRATIONS.values() for r in o._regions):
                return None
            if buffer.is_pinned():
                return None
            owner = cls(None, (region,), device=torch.device(device), api=None, synchronize=None)
            owner._ensure_api()
            try:
                owner._register()
            except BaseException:
                owner.close()
                raise
            return owner

    def __init__(self, store, regions, *, device, api, synchronize):
        # Retain only selected A roots, not an entire unselected frozen model
        # through a strong store reference after a failed runtime teardown.
        self._store_ref = weakref.ref(store) if store is not None else lambda: None
        self._metadata_family = store._pin_metadata_family if store is not None else ()
        self._regions = tuple(regions)
        self._registered: list[_Region] = []
        self._metadata_names = tuple(name for region in regions for name in region.names)
        self._device = device
        self._injected = api is not None
        self._api = api
        self._synchronize = synchronize
        self._closed = False
        self._quarantined = False
        self._uncertain_registration = False
        if api is not None and synchronize is None:
            raise ValueError('injected host registration API requires an explicit synchronization callback')
        if synchronize is not None and not callable(synchronize):
            raise ValueError('host registration synchronization callback must be callable')

    def _ensure_api(self):
        if self._api is None:
            with torch.cuda.device(self._device):
                self._api = torch.cuda.cudart()
        if not all(callable(getattr(self._api, name, None)) for name in ('cudaHostRegister', 'cudaHostUnregister')):
            raise RuntimeError('CUDA host registration APIs are unavailable; no copy fallback was performed')

    def _call(self, name, *arguments):
        if self._injected:
            return getattr(self._api, name)(*arguments)
        with torch.cuda.device(self._device):
            return getattr(self._api, name)(*arguments)

    def _drain(self):
        try:
            if self._synchronize is not None:
                self._synchronize()
            elif not self._injected:
                torch.cuda.synchronize(self._device)
        except BaseException:
            self.quarantine()
            raise

    def _refresh(self, names=None):
        selected = self._metadata_names if names is None else names
        for peer in tuple(self._metadata_family):
            visible = set(peer.names)
            matching = tuple(name for name in selected if name in visible)
            if matching:
                peer.refresh_pinned_metadata(matching)

    def _register(self):
        for region in self._regions:
            try:
                status = int(self._call('cudaHostRegister', region.address, region.payload_bytes, 0))
            except BaseException:
                # An exception does not establish whether a foreign call
                # registered its range. Do not invent ownership or free A.
                self._uncertain_registration = True
                self.quarantine()
                raise
            if status != 0:
                raise RuntimeError(f'cudaHostRegister failed for frozen bucket {region.bucket_index}: status={status}')
            self._registered.append(region)
            _ACTIVE_HOST_REGISTRATIONS[id(self)] = self
            store = self._store_ref()
            if (not region.storage.is_pinned()
                    or (store is not None and any(not store.tensor(name).is_pinned() for name in region.names))):
                raise RuntimeError('cudaHostRegister succeeded but complete bucket pin state is not visible to Torch')
            self._refresh(region.names)

    @property
    def registered_payload_bytes(self) -> int:
        return sum(region.payload_bytes for region in self._registered)

    @property
    def page_covered_bytes(self) -> int:
        return sum(region.page_end - region.page_start for region in self._registered)

    @property
    def region_count(self) -> int:
        return len(self._registered)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for region in self._registered for name in region.names)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def quarantined(self) -> bool:
        return self._quarantined

    def quarantine(self) -> None:
        """Keep all CPU owners alive without unregistering unknown GPU users."""
        with _REGISTRATION_LOCK:
            if self._closed:
                return
            self._quarantined = True
            _ACTIVE_HOST_REGISTRATIONS[id(self)] = self
            _QUARANTINED_HOST_REGISTRATIONS[id(self)] = self

    def close(self) -> None:
        """Stop/drain GPU users first; then unregister owned regions in reverse.

        Failed drain/unregister leaves A strongly retained and close retryable.
        No unregistration runs from a destructor or CUDA callback.
        """
        with _REGISTRATION_LOCK:
            if self._closed:
                return
            try:
                if self._registered:
                    self._drain()
                while self._registered:
                    region = self._registered[-1]
                    status = int(self._call('cudaHostUnregister', region.address))
                    if status != 0:
                        raise RuntimeError(f'cudaHostUnregister failed for frozen bucket {region.bucket_index}: status={status}')
                    self._registered.pop()
                    # A partial close still changes real driver state. Keep
                    # parent/subset metadata truthful even if a later region
                    # fails and remains quarantined for retry.
                    self._refresh(region.names)
                self._refresh()
                if self._uncertain_registration:
                    raise RuntimeError('host registration ownership is unknown after an API exception; A remains quarantined')
            except BaseException:
                self.quarantine()
                raise
            self._closed = True
            self._quarantined = False
            _ACTIVE_HOST_REGISTRATIONS.pop(id(self), None)
            _QUARANTINED_HOST_REGISTRATIONS.pop(id(self), None)
            self._regions = ()
            self._metadata_family = ()
