"""CPU-only public CUDA host-registration lifecycle and storage oracles."""

from __future__ import annotations

from dataclasses import replace
import gc
import mmap
import os
import weakref

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import guipilot.training.host_registration as registration
from guipilot.training.host_registration import FrozenHostRegistrationOwner
from guipilot.training.parameter_store import (
    CpuMasterParameterStore,
    ParameterBucket,
    ParameterBucketLayout,
    ParameterBucketTensorSpec,
    ParameterPinningPlan,
    ParameterSpec,
)


_PAGE = mmap.PAGESIZE
_DEVICE = torch.device("cuda:0")


def _root(size=_PAGE, *, misalignment=0):
    # The full bytearray remains owned by frombuffer's Storage. Each root has
    # exact nbytes, offset=0, _base=None, and separate backing pages. Tiny
    # torch.empty allocations can share a page and are intentionally avoided.
    backing = bytearray(size + 3 * _PAGE)
    raw = torch.frombuffer(backing, dtype=torch.uint8)
    offset = (-raw.data_ptr()) % _PAGE + misalignment
    result = torch.frombuffer(backing, dtype=torch.uint8, count=size, offset=offset)
    assert result._base is None and result.storage_offset() == 0
    assert result.untyped_storage().nbytes() == size
    assert result.data_ptr() % _PAGE == misalignment
    return result


def _store(roots=None):
    roots = tuple((_root(), _root(2 * _PAGE)) if roots is None else roots)
    tensors, specs, layout_specs, buckets = {}, {}, {}, []
    for index, root in enumerate(roots):
        size = int(root.numel())
        assert size % 8 == 0
        half = size // 2
        current = []
        for part, offset in (("left", 0), ("right", half)):
            name = f"model.language_model.layers.{index}.{part}"
            count = half // 4
            tensor = root[offset:offset + half].view(torch.float32)
            tensor.fill_(index + 0.25 + (part == "right"))
            tensors[name] = tensor
            specs[name] = ParameterSpec(name, (count,), torch.float32, count, index, False)
            tensor_spec = ParameterBucketTensorSpec(name, (count,), torch.float32, count, index, index, offset, half)
            layout_specs[name] = tensor_spec
            current.append(tensor_spec)
        buckets.append(ParameterBucket(
            index, tuple(spec.name for spec in current), (index,), tuple(current), size,
            index - 1 if index else None, index + 1 if index + 1 < len(roots) else None,
        ))
    return CpuMasterParameterStore(
        tensors, specs, bucket_layout=ParameterBucketLayout(tuple(buckets), layout_specs),
        bucket_storages=roots, pack_buckets=False,
    )


def _plan(store, *, names=None, budget=None):
    names = store.names if names is None else tuple(names)
    selected = set(store.bucket_indices_for_names(names))
    payload = sum(store.bucket_storage(index).numel() for index in selected)
    skipped = tuple(name for name in store.names if name not in names)
    return ParameterPinningPlan(
        names, payload if budget is None else budget, skipped,
        sum(store.tensor(name).numel() * store.tensor(name).element_size() for name in skipped),
    )


class _FakeCudart:
    def __init__(self):
        self.registered = {}
        self.preexisting = {}
        self.events = []
        self.register_fail_call = None
        self.unregister_failures = {}
        self.sync_failures = 0
        self._registration_calls = 0

    def is_pinned(self, tensor):
        if tensor.device.type != "cpu" or not tensor.numel():
            return False
        start = tensor.data_ptr()
        stop = start + tensor.numel() * tensor.element_size()
        return any(left <= start and stop <= left + size for left, size in (self.registered | self.preexisting).items())

    def cudaHostRegister(self, address, nbytes, flags):
        assert flags == 0, "registration must use public default flags, not mapped/device-pointer aliasing"
        self.events.append(("register", address, nbytes, flags))
        self._registration_calls += 1
        if self._registration_calls == self.register_fail_call:
            return 17
        assert address not in self.registered and address not in self.preexisting
        self.registered[address] = nbytes
        return 0

    def cudaHostUnregister(self, address):
        self.events.append(("unregister", address))
        assert address not in self.preexisting, "nonowned pinned roots must never be unregistered"
        assert address in self.registered, "unregister must use the same original registered pointer"
        remaining = self.unregister_failures.get(address, 0)
        if remaining:
            self.unregister_failures[address] = remaining - 1
            return 23
        del self.registered[address]
        return 0

    def synchronize(self):
        self.events.append(("synchronize",))
        if self.sync_failures:
            self.sync_failures -= 1
            raise RuntimeError("injected synchronization failure")


@pytest.fixture
def api(monkeypatch):
    fake = _FakeCudart()
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor, *args, **kwargs: fake.is_pinned(tensor))

    def unexpected(*args, **kwargs):
        raise AssertionError("injected host-registration tests must not invoke real CUDA")

    monkeypatch.setattr(torch.cuda, "cudart", unexpected)
    monkeypatch.setattr(torch.cuda, "current_device", unexpected)
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    yield fake
    # Tests must drain even intentionally failed lifecycle attempts.
    for registry in (registration._ACTIVE_HOST_REGISTRATIONS, registration._QUARANTINED_HOST_REGISTRATIONS):
        for owner in tuple(registry.values()):
            if getattr(owner, "_api", None) is fake:
                fake.sync_failures = 0
                fake.unregister_failures.clear()
                # A deliberately raised fake API call can prove quarantine
                # but cannot emulate CUDA's unknown native side effects. Test
                # cleanup alone resolves that uncertainty after asserting no
                # fake registration remains; production must never do this.
                if getattr(owner, "_uncertain_registration", False) and not fake.registered:
                    owner._uncertain_registration = False
                owner.close()
    assert not fake.registered


def _register(store, api, *, plan=None):
    return FrozenHostRegistrationOwner.from_store(
        store, plan=_plan(store) if plan is None else plan, device=_DEVICE,
        api=api, synchronize=api.synchronize,
    )


def test_host_registration_registers_existing_roots_without_copy_then_drains_reverse_unregister(api, monkeypatch):
    store = _store()
    subset = store.subset((store.names[0], store.names[-1]))
    roots = store.bucket_storages
    pointers = tuple(root.data_ptr() for root in roots)
    storages = tuple(root.untyped_storage().data_ptr() for root in roots)
    views = {name: (id(store.tensor(name)), store.tensor(name).data_ptr(), store.tensor(name).clone()) for name in store.names}

    def no_copy(*args, **kwargs):
        raise AssertionError("host registration must not clone or pin-copy A")

    monkeypatch.setattr(torch.Tensor, "clone", no_copy)
    monkeypatch.setattr(torch.Tensor, "pin_memory", no_copy)
    monkeypatch.setattr(torch.Tensor, "copy_", no_copy)
    owner = _register(store, api)
    assert owner is not None
    try:
        assert not owner.closed and not owner.quarantined
        assert owner.region_count == 2
        assert owner.registered_payload_bytes == owner.page_covered_bytes == 3 * _PAGE
        assert owner.names == store.names
        assert api.events == [
            ("register", pointers[0], _PAGE, 0),
            ("register", pointers[1], 2 * _PAGE, 0),
        ]
        assert tuple(root.data_ptr() for root in store.bucket_storages) == pointers
        assert tuple(root.untyped_storage().data_ptr() for root in store.bucket_storages) == storages
        for name, (identity, pointer, value) in views.items():
            assert id(store.tensor(name)) == identity and store.tensor(name).data_ptr() == pointer
            assert torch.equal(store.tensor(name), value)
            assert store.spec(name).pinned and store.tensor(name).is_pinned()
        assert store.summary().pinned_params == store.summary().total_params
        assert all(subset.spec(name).pinned for name in subset.names)
        created_after_registration = store.subset((store.names[1],))
        assert all(created_after_registration.spec(name).pinned for name in created_after_registration.names)
        assert registration._ACTIVE_HOST_REGISTRATIONS[id(owner)] is owner
    finally:
        owner.close()
    assert owner.closed and not owner.quarantined
    assert api.events[-3:] == [("synchronize",), ("unregister", pointers[1]), ("unregister", pointers[0])]
    assert all(not store.spec(name).pinned for name in store.names)
    assert all(not subset.spec(name).pinned for name in subset.names)
    assert all(not created_after_registration.spec(name).pinned for name in created_after_registration.names)
    assert store.summary().pinned_params == 0
    assert id(owner) not in registration._ACTIVE_HOST_REGISTRATIONS
    owner.close()
    assert api.events[-3:] == [("synchronize",), ("unregister", pointers[1]), ("unregister", pointers[0])]


def test_original_unaligned_pointer_and_page_coverage_are_reported_separately(api):
    root = _root(_PAGE + 128, misalignment=64)
    store = _store((root,))
    original_pointer = root.data_ptr()
    owner = _register(store, api)
    assert owner is not None
    try:
        assert owner.registered_payload_bytes == _PAGE + 128
        assert owner.page_covered_bytes == 2 * _PAGE
        assert api.events == [("register", original_pointer, _PAGE + 128, 0)]
    finally:
        owner.close()
    assert api.events[-1] == ("unregister", original_pointer)


def test_zero_budget_returns_none_without_inspection_or_cuda():
    class InaccessibleStore:
        def __getattribute__(self, name):
            raise AssertionError(f"zero-budget plan must not inspect store: {name}")

    result = FrozenHostRegistrationOwner.from_store(
        InaccessibleStore(), plan=ParameterPinningPlan((), 0, (), 0), device=_DEVICE,
    )
    assert result is None


def test_already_pinned_roots_are_nonowned_and_budget_counts_only_new_payload(api):
    store = _store()
    old_pointer = store.bucket_storage(0).data_ptr()
    new_pointer = store.bucket_storage(1).data_ptr()
    api.preexisting[old_pointer] = _PAGE
    store.refresh_pinned_metadata()
    owner = _register(store, api, plan=_plan(store, budget=2 * _PAGE))
    assert owner is not None
    try:
        assert owner.registered_payload_bytes == 2 * _PAGE
        assert owner.page_covered_bytes == 2 * _PAGE
        assert owner.region_count == 1
        assert owner.names == store.bucket_names(1)
        assert api.events == [("register", new_pointer, 2 * _PAGE, 0)]
    finally:
        owner.close()
    assert old_pointer in api.preexisting
    assert api.events[-2:] == [("synchronize",), ("unregister", new_pointer)]
    assert all(store.spec(name).pinned for name in store.bucket_names(0))
    assert all(not store.spec(name).pinned for name in store.bucket_names(1))


def test_all_requested_roots_preexisting_pinned_returns_none_without_registration_or_drain(api):
    store = _store()
    for root in store.bucket_storages:
        api.preexisting[root.data_ptr()] = root.numel()
    assert _register(store, api) is None
    assert api.events == []
    assert all(store.spec(name).pinned for name in store.names)


@pytest.mark.parametrize("unsupported", ["cudaHostRegister", "cudaHostUnregister", "synchronize"])
def test_unsupported_api_binding_acquires_no_ownership_and_changes_no_metadata(api, monkeypatch, unsupported):
    store = _store()
    before_active = set(registration._ACTIVE_HOST_REGISTRATIONS)
    before_quarantined = set(registration._QUARANTINED_HOST_REGISTRATIONS)
    synchronize = api.synchronize
    if unsupported == "synchronize":
        synchronize = 42
        expected, message = ValueError, "synchronization callback must be callable"
    else:
        monkeypatch.setattr(api, unsupported, None)
        expected, message = RuntimeError, "APIs are unavailable"
    with pytest.raises(expected, match=message):
        FrozenHostRegistrationOwner.from_store(
            store, plan=_plan(store), device=_DEVICE, api=api, synchronize=synchronize,
        )
    assert api.events == [] and not api.registered
    assert set(registration._ACTIVE_HOST_REGISTRATIONS) == before_active
    assert set(registration._QUARANTINED_HOST_REGISTRATIONS) == before_quarantined
    assert all(not store.spec(name).pinned for name in store.names)


def test_closed_owner_quarantine_and_repeated_close_are_noops(api):
    store = _store()
    owner = _register(store, api)
    identity = id(owner)
    owner.close()
    events = list(api.events)
    owner.quarantine()
    owner.close()
    assert owner.closed and not owner.quarantined
    assert api.events == events
    assert identity not in registration._ACTIVE_HOST_REGISTRATIONS
    assert identity not in registration._QUARANTINED_HOST_REGISTRATIONS


def test_trainable_cpu_parameter_view_is_rejected_without_registration(api):
    store = _store()
    store.tensor(store.names[0]).requires_grad_(True)
    with pytest.raises(ValueError, match="parameter views|bucket|frozen"):
        _register(store, api)
    assert api.events == [] and not api.registered
    assert all(not store.spec(name).pinned for name in store.names)


@pytest.mark.parametrize("kind", ["duplicate_names", "partial_bucket", "unknown_name", "insufficient_budget"])
def test_invalid_plans_fail_before_any_registration(api, kind):
    store = _store()
    plan = _plan(store)
    if kind == "duplicate_names":
        plan = replace(plan, names=(*plan.names, plan.names[0]))
    elif kind == "partial_bucket":
        plan = replace(plan, names=(store.names[0],))
    elif kind == "unknown_name":
        plan = replace(plan, names=(*plan.names, "missing"))
    else:
        plan = replace(plan, pinned_bytes=plan.pinned_bytes - 1)
    with pytest.raises(ValueError):
        _register(store, api, plan=plan)
    assert api.events == [] and not api.registered


@pytest.mark.parametrize("kind", ["noncpu", "noncontiguous", "nonuint8", "sparse", "root_view", "offset_view", "storage_tail"])
def test_invalid_bucket_roots_fail_before_any_registration(api, kind):
    store = _store()
    roots = list(store.bucket_storages)
    root = roots[0]
    if kind == "noncpu":
        roots[0] = torch.empty(_PAGE, device="meta", dtype=torch.uint8)
    elif kind == "noncontiguous":
        roots[0] = root.reshape(64, _PAGE // 64).t()
    elif kind == "nonuint8":
        roots[0] = root.view(torch.int32)
    elif kind == "sparse":
        roots[0] = root.to_sparse()
    elif kind == "root_view":
        roots[0] = root[:]
    elif kind == "offset_view":
        roots[0] = root[8:]
    else:
        roots[0] = torch.empty(0, dtype=torch.uint8).set_(root.untyped_storage(), 0, (_PAGE // 2,), (1,))
        assert roots[0]._base is None and roots[0].storage_offset() == 0
    store._bucket_storages = tuple(roots)
    with pytest.raises(ValueError):
        _register(store, api)
    assert api.events == [] and not api.registered


@pytest.mark.parametrize("kind", ["different_storage", "dtype", "shape", "offset"])
def test_parameter_views_must_match_exact_bucket_storage_layout_before_registration(api, kind):
    store = _store()
    name = store.names[0]
    tensor = store.tensor(name)
    if kind == "different_storage":
        store._tensors[name] = tensor.clone()
    elif kind == "dtype":
        store._tensors[name] = tensor.to(torch.float64)
    elif kind == "shape":
        store._tensors[name] = tensor.reshape(2, -1)
    else:
        store._tensors[name] = store.tensor(store.names[1])
    with pytest.raises(ValueError, match="bucket|layout"):
        _register(store, api)
    assert api.events == [] and not api.registered


@pytest.mark.parametrize("selected_buckets", [(0, 1), (0,)])
@pytest.mark.parametrize("kind", ["logical", "page_only"])
def test_overlapping_roots_reject_even_if_neighbor_bucket_is_not_selected(api, selected_buckets, kind):
    backing = bytearray(4 * _PAGE)
    raw = torch.frombuffer(backing, dtype=torch.uint8)
    offset = (-raw.data_ptr()) % _PAGE
    left = torch.frombuffer(backing, dtype=torch.uint8, count=512, offset=offset)
    right = torch.frombuffer(backing, dtype=torch.uint8, count=512, offset=offset + (256 if kind == "logical" else 1024))
    store = _store((left, right))
    names = tuple(name for index in selected_buckets for name in store.bucket_names(index))
    with pytest.raises(ValueError, match="overlap"):
        _register(store, api, plan=_plan(store, names=names))
    assert api.events == [] and not api.registered


def test_active_registry_rejects_second_owner_of_same_or_overlapping_pages(api):
    store = _store((_root(),))
    owner = _register(store, api)
    try:
        with pytest.raises(ValueError, match="overlap|registered|owner"):
            _register(store, api)
        assert len([event for event in api.events if event[0] == "register"]) == 1
    finally:
        owner.close()


def test_active_global_registry_retains_owner_and_A_after_caller_drop_without_gc(api):
    enabled = gc.isenabled()
    gc.disable()

    def abandon_caller():
        store = _store()
        owner = _register(store, api)
        return id(owner), weakref.ref(owner), [StorageWeakRef(root.untyped_storage()) for root in store.bucket_storages]

    try:
        identity, owner_ref, references = abandon_caller()
        assert owner_ref() is registration._ACTIVE_HOST_REGISTRATIONS[identity]
        assert all(not reference.expired() for reference in references)
        recovered = registration._ACTIVE_HOST_REGISTRATIONS[identity]
        recovered.close()
        assert all(reference.expired() for reference in references)
        assert identity not in registration._ACTIVE_HOST_REGISTRATIONS
        del recovered
        assert owner_ref() is None
    finally:
        if enabled:
            gc.enable()


def test_owner_retains_only_selected_A_not_unselected_store_roots_without_gc(api):
    enabled = gc.isenabled()
    gc.disable()

    def abandon_caller():
        store = _store()
        references = [StorageWeakRef(root.untyped_storage()) for root in store.bucket_storages]
        store_ref = weakref.ref(store)
        selected_names = store.bucket_names(0)
        owner = _register(store, api, plan=_plan(store, names=selected_names))
        return id(owner), weakref.ref(owner), store_ref, references

    try:
        identity, owner_ref, store_ref, references = abandon_caller()
        assert store_ref() is None, "owner must not strongly retain the full frozen-model store"
        assert owner_ref() is registration._ACTIVE_HOST_REGISTRATIONS[identity]
        assert not references[0].expired(), "registered selected A must stay alive"
        assert references[1].expired(), "unselected model root is not the registration owner's resource"
        recovered = registration._ACTIVE_HOST_REGISTRATIONS[identity]
        recovered.close()
        assert all(reference.expired() for reference in references)
        del recovered
        assert owner_ref() is None
    finally:
        if enabled:
            gc.enable()


def test_partial_subset_metadata_restores_after_original_store_dies_without_gc(api):
    enabled = gc.isenabled()
    gc.disable()

    def abandon_original_store():
        store = _store()
        owner = _register(store, api, plan=_plan(store, names=store.bucket_names(0)))
        subset = store.subset((store.names[0],))
        references = [StorageWeakRef(root.untyped_storage()) for root in store.bucket_storages]
        return owner, subset, weakref.ref(store), references

    try:
        owner, subset, store_ref, references = abandon_original_store()
        assert store_ref() is None
        assert subset.spec(subset.names[0]).pinned
        owner.close()
        assert owner.closed and not subset.spec(subset.names[0]).pinned
        # Native subset() deliberately shares the whole bucket-storage tuple.
        # That independent alias, not the now-closed registration owner, keeps
        # both roots alive until the subset itself is released.
        assert all(not reference.expired() for reference in references)
        del subset
        assert all(reference.expired() for reference in references)
    finally:
        if enabled:
            gc.enable()


def test_partial_known_registration_failure_rolls_back_only_successful_roots_after_drain(api):
    store = _store()
    first, second = (root.data_ptr() for root in store.bucket_storages)
    api.register_fail_call = 2
    with pytest.raises(RuntimeError, match="cudaHostRegister"):
        _register(store, api)
    assert api.events == [
        ("register", first, _PAGE, 0), ("register", second, 2 * _PAGE, 0),
        ("synchronize",), ("unregister", first),
    ]
    assert not api.registered
    assert all(not store.spec(name).pinned for name in store.names)


def test_close_drain_failure_retains_registration_and_A_then_retries(api):
    store = _store()
    owner = _register(store, api)
    identity = id(owner)
    api.sync_failures = 1
    before = list(api.events)
    with pytest.raises(RuntimeError, match="synchronization"):
        owner.close()
    assert api.events == [*before, ("synchronize",)]
    assert not owner.closed and owner.quarantined
    assert registration._QUARANTINED_HOST_REGISTRATIONS[identity] is owner
    assert len(api.registered) == 2
    assert all(store.spec(name).pinned for name in store.names)
    owner.close()
    assert owner.closed and not owner.quarantined
    assert identity not in registration._ACTIVE_HOST_REGISTRATIONS
    assert identity not in registration._QUARANTINED_HOST_REGISTRATIONS
    assert all(not store.spec(name).pinned for name in store.names)


def test_close_unregister_failure_retains_only_remaining_registration_for_retry(api):
    store = _store()
    owner = _register(store, api)
    first, second = (root.data_ptr() for root in store.bucket_storages)
    api.unregister_failures[first] = 1
    with pytest.raises(RuntimeError, match="cudaHostUnregister"):
        owner.close()
    assert owner.quarantined and not owner.closed
    assert first in api.registered
    # Reverse close already released the later-registered root before failure;
    # retry must never unregister that successful release a second time.
    assert second not in api.registered
    assert all(store.spec(name).pinned for name in store.bucket_names(0))
    assert all(not store.spec(name).pinned for name in store.bucket_names(1))
    api.events.clear()
    owner.close()
    assert api.events == [("synchronize",), ("unregister", first)]
    assert owner.closed and not owner.quarantined


def test_explicit_quarantine_never_frees_and_close_recovers_registered_roots(api):
    store = _store()
    owner = _register(store, api)
    before = list(api.events)
    owner.quarantine()
    assert owner.quarantined and not owner.closed
    assert api.events == before and len(api.registered) == 2
    assert registration._QUARANTINED_HOST_REGISTRATIONS[id(owner)] is owner
    owner.close()
    assert owner.closed and not owner.quarantined


def test_partial_failure_rollback_drain_failure_quarantines_until_later_close(api):
    store = _store()
    first = store.bucket_storage(0).data_ptr()
    api.register_fail_call = 2
    api.sync_failures = 1
    before = set(registration._QUARANTINED_HOST_REGISTRATIONS)
    with pytest.raises(RuntimeError, match="cudaHostRegister"):
        _register(store, api)
    created = set(registration._QUARANTINED_HOST_REGISTRATIONS) - before
    assert len(created) == 1
    owner = registration._QUARANTINED_HOST_REGISTRATIONS[created.pop()]
    assert first in api.registered and owner.quarantined
    assert all(event[0] != "unregister" for event in api.events)
    owner.close()
    assert owner.closed and not api.registered


def test_ambiguous_registration_exception_rolls_back_known_success_but_reserves_unknown_pages(api, monkeypatch):
    store = _store()
    first, second = (root.data_ptr() for root in store.bucket_storages)
    original = api.cudaHostRegister

    def register(address, nbytes, flags):
        if address == second:
            api.events.append(("register_raises", address, nbytes, flags))
            raise RuntimeError("injected ambiguous native registration exception")
        return original(address, nbytes, flags)

    monkeypatch.setattr(api, "cudaHostRegister", register)
    before = set(registration._QUARANTINED_HOST_REGISTRATIONS)
    with pytest.raises(RuntimeError, match="ambiguous native"):
        _register(store, api)
    created = set(registration._QUARANTINED_HOST_REGISTRATIONS) - before
    assert len(created) == 1
    owner = registration._QUARANTINED_HOST_REGISTRATIONS[created.pop()]
    assert owner.quarantined and not owner.closed
    assert api.events == [
        ("register", first, _PAGE, 0), ("register_raises", second, 2 * _PAGE, 0),
        ("synchronize",), ("unregister", first),
    ]
    assert not api.registered
    # The raising foreign call might have pinned the second root; neither it
    # nor its original backing owner may be freed/reused or claimed anew.
    assert registration._ACTIVE_HOST_REGISTRATIONS[id(owner)] is owner
    events = list(api.events)
    with pytest.raises(ValueError, match="overlap|registered|owner"):
        _register(store, api)
    assert api.events == events
    with pytest.raises(RuntimeError, match="unknown|uncertain"):
        owner.close()


_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("GUIPILOT_RUN_HOST_REGISTRATION_CUDA") != "1",
    reason="real CUDA host registration requires GUIPILOT_RUN_HOST_REGISTRATION_CUDA=1",
)


@_CUDA_ONLY
def test_cuda_real_registration_preserves_A_and_close_drains_pending_h2d_before_unregistration():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not callable(getattr(torch.cuda, "_sleep", None)):
        pytest.skip("CUDA test delay helper unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    store = _store((_root(),))
    pointers = tuple(root.data_ptr() for root in store.bucket_storages)
    originals = {name: store.tensor(name).clone() for name in store.names}
    assert not any(root.is_pinned() for root in store.bucket_storages)
    owner = FrozenHostRegistrationOwner.from_store(store, plan=_plan(store), device=device)
    assert owner is not None
    try:
        assert owner.registered_payload_bytes == _PAGE
        assert all(store.tensor(name).is_pinned() and store.spec(name).pinned for name in store.names)
        assert tuple(root.data_ptr() for root in store.bucket_storages) == pointers
        targets = {name: torch.empty_like(value, device=device) for name, value in originals.items()}
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            # Bounded test-only delay, as in the transfer/arena CUDA oracles:
            # make the tiny copy observably pending instead of merely hoping
            # a 4-KiB transfer has not finished before close reaches its drain.
            torch.cuda._sleep(50_000_000)
            for name, target in targets.items():
                target.copy_(store.tensor(name), non_blocking=True)
            completed = torch.cuda.Event()
            completed.record(stream)
        assert not completed.query()
        # No explicit stream wait here: close must drain every submitted reader
        # of these original A roots before cudaHostUnregister or storage release.
        owner.close()
        assert completed.query()
        for name, target in targets.items():
            assert torch.equal(target.cpu(), originals[name]), name
            assert torch.equal(store.tensor(name), originals[name]), name
        assert tuple(root.data_ptr() for root in store.bucket_storages) == pointers
        assert all(not root.is_pinned() for root in store.bucket_storages)
        assert all(not store.spec(name).pinned for name in store.names)
    finally:
        owner.close()
