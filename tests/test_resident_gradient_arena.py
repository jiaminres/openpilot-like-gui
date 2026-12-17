"""Exact CPU oracles; tiny CUDA tests require a separate explicit opt-in."""

from __future__ import annotations

from dataclasses import replace
import gc
import os
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import guipilot.training.resident_gradient_arena as arena_module
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_lora_resident_training import CpuResidentOptimizer
from guipilot.training.resident_gradient_arena import ResidentGradientArena


class _TinyModel(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.main = torch.nn.Parameter(torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4) / 32)
        self.branch = torch.nn.Parameter(torch.arange(6, dtype=torch.bfloat16, device=device).reshape(3, 2) / 32)
        self.precise = torch.nn.Parameter(torch.arange(6, dtype=torch.float64, device=device).reshape(2, 3) / 32)
        self.conditional = torch.nn.Parameter(torch.arange(4, dtype=torch.float32, device=device).reshape(2, 2) / 32)
        self.never = torch.nn.Parameter(torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3) / 32)

    def loss(self, token_count, branch):
        x = torch.arange(token_count * 4, dtype=torch.float32, device=self.main.device).reshape(token_count, 4) / 128
        result = (x @ self.main.t()).double().square().mean(1)
        if branch == 0:
            result = result + (x[:, :2].to(self.branch.dtype) @ self.branch.t()).double().square().mean(1) * 0.03
        elif branch == 1:
            result = result + (x[:, :3].double() @ self.precise.t()).square().mean(1) * 0.04
        elif branch == 2:
            result = result + (x[:, :2] @ self.conditional.t()).double().square().mean(1) * 0.05
        return result.mean()


class _NestedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, compute):
        ctx.compute, ctx.anchor_dtype = compute, anchor.dtype
        return compute().detach()

    @staticmethod
    def backward(ctx, coefficient):
        try:
            with torch.enable_grad():
                loss = ctx.compute()
            torch.autograd.backward(loss, coefficient)
            return coefficient.to(dtype=ctx.anchor_dtype) * 0, None
        finally:
            ctx.compute = None


def _optimizer(model, *, arena=None, persistent=False):
    # Homogeneous reload dtype per bucket is a real optimizer requirement.
    store = CpuMasterParameterStore.from_model(model, dtype=torch.float32, bucket_max_bytes=1)
    if any(parameter.device.type == "cuda" for parameter in model.parameters()):
        original = {
            name: (id(parameter), parameter.dtype, parameter.device, parameter.detach().clone())
            for name, parameter in model.named_parameters()
        }
        # CUDA reload writes the store's tracked materialized device buckets,
        # not arbitrary model allocations. Match production materialization
        # before optimizer indexing/arena hooks; None dtype/device preserve each
        # real target's existing dtype/device, including mixed-dtype models.
        store.load_to_model(model, store.names, non_blocking=False)
        for name, parameter in model.named_parameters():
            identity, dtype, device, value = original[name]
            assert (id(parameter), parameter.dtype, parameter.device) == (identity, dtype, device)
            assert torch.equal(parameter, value), name
    if persistent:
        assert arena is None
        arena = ResidentGradientArena.from_model(
            model, device=next(model.parameters()).device, persistent=True,
        )
    result = CpuResidentOptimizer(
        model, learning_rate=1e-3, resident_parameter_store=store, resident_gradient_arena=arena,
    )
    result.cpu_optimizer.config = replace(result.cpu_optimizer.config, weight_decay=0.07, update_chunk_numel=4)
    return result


def _exact_gradients(left, right):
    for (name, baseline), (other, current) in zip(left.named_parameters(), right.named_parameters(), strict=True):
        assert name == other
        assert (baseline.grad is None) == (current.grad is None), name
        if baseline.grad is not None:
            assert torch.equal(baseline.grad, current.grad), name
            assert torch.isfinite(current.grad).all(), name


def _exact_optimizer(left, right):
    assert left.checkpoint_step == right.checkpoint_step
    assert left.names == right.names
    for name in left.names:
        assert torch.equal(left.parameter_store.tensor(name), right.parameter_store.tensor(name)), name
        assert torch.equal(left.named_parameters()[name], right.named_parameters()[name]), name
    lstate, rstate = left.checkpoint_state_tensor_views(), right.checkpoint_state_tensor_views()
    assert lstate.keys() == rstate.keys()
    for name in lstate:
        assert torch.equal(lstate[name], rstate[name]), name


def _storage_refs(arena):
    return [StorageWeakRef(buffer.untyped_storage()) for buffer in arena._buffers.values()]


def test_real_cpu_adam_exact_many_windows_token_means_nested_vjp_unused_and_no_loss():
    baseline, current = _TinyModel(), _TinyModel()
    initial_never = baseline.never.detach().clone()
    left, right = _optimizer(baseline), _optimizer(current)
    arena = ResidentGradientArena.from_model(current, device=torch.device("cpu"))
    assert arena is not None
    references = _storage_refs(arena)
    pointers = {name: slot.root.data_ptr() for name, slot in arena._slots.items()}
    plan = (
        ((1, 9, 0, 3), (0, 1, 2, 0)),
        ((2, 1, 4, 0), (2, 2, 1, 0)),
        ((0, 0, 0, 0), (0, 1, 2, 0)),
        ((3, 0, 1, 2), (0, 2, 2, 1)),
        ((7, 2, 1, 3), (0, 1, 2, 0)),
        ((1, 1, 1, 1), (2, 2, 2, 2)),
    ) * 3
    enabled, steps = gc.isenabled(), 0
    gc.disable()
    try:
        assert all(parameter.grad is None for parameter in current.parameters())
        for buffer in arena._buffers.values():
            buffer.fill_(float("nan"))
        del buffer
        for window, (counts, branches) in enumerate(plan):
            left.zero_grad(set_to_none=True)
            right.zero_grad(set_to_none=True)
            tokens = sum(counts)
            for micro, (count, branch) in enumerate(zip(counts, branches, strict=True)):
                if not count:
                    continue
                for model in (baseline, current):
                    def compute(owner=model, n=count, route=branch):
                        return owner.loss(n, route)

                    loss = (
                        _NestedBackward.apply(torch.zeros((), requires_grad=True), compute)
                        if (micro + window) % 2 else compute()
                    )
                    (loss * (count / tokens)).backward()
                    del loss, compute, model
                _exact_gradients(baseline, current)
            assert current.never.grad is None
            if tokens:
                snapshots = {name: parameter.grad.clone() for name, parameter in current.named_parameters() if parameter.grad is not None}
                left.step()
                right.step()
                for name, gradient in snapshots.items():
                    assert torch.equal(dict(current.named_parameters())[name].grad, gradient)
                steps += 1
            else:
                assert all(parameter.grad is None for parameter in current.parameters())
            _exact_optimizer(left, right)
            assert right.checkpoint_step == steps
            assert torch.equal(right.parameter_store.tensor("never"), initial_never)
            for name, value in right.checkpoint_state_tensor_views().items():
                if name.startswith("never") or name.endswith("never"):
                    assert torch.count_nonzero(value) == 0
            left.zero_grad(set_to_none=True)
            right.zero_grad(set_to_none=True)
            assert all(parameter.grad is None for parameter in current.parameters())
            assert all(not reference.expired() for reference in references)
            assert {name: slot.root.data_ptr() for name, slot in arena._slots.items()} == pointers
        right.close()
        arena.close()
        assert all(reference.expired() for reference in references)
        assert not arena._slots and not arena._buffers and not arena._handles
    finally:
        left.close()
        right.close()
        arena.close()
        if enabled:
            gc.enable()


def test_real_optimizer_zero_false_detach_then_accumulate_is_exact():
    baseline, current = _TinyModel(), _TinyModel()
    left, right = _optimizer(baseline), _optimizer(current)
    arena = ResidentGradientArena.from_model(current, device=torch.device("cpu"))
    try:
        baseline.loss(3, 0).backward()
        current.loss(3, 0).backward()
        bound = {name: parameter.grad for name, parameter in current.named_parameters()}
        left.zero_grad(set_to_none=False)
        right.zero_grad(set_to_none=False)
        _exact_gradients(baseline, current)
        for name, parameter in current.named_parameters():
            assert parameter.grad is bound[name]
        baseline.loss(4, 1).backward()
        current.loss(4, 1).backward()
        _exact_gradients(baseline, current)
        left.step()
        right.step()
        _exact_optimizer(left, right)
    finally:
        left.close()
        right.close()
        arena.close()


def test_nested_history_adds_to_live_vision_lora_new_input_and_external_input_grads():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = torch.nn.Linear(3, 3, bias=False)
            self.lora = torch.nn.Linear(3, 3, bias=False)
            self.new_input = torch.nn.Parameter(torch.arange(3, dtype=torch.float32) / 32)
            with torch.no_grad():
                self.vision.weight.copy_(torch.arange(9).reshape(3, 3) / 32)
                self.lora.weight.copy_(torch.arange(9).reshape(3, 3) / 64)

        def loss(self, frame, scale):
            return (self.vision(frame) + self.lora(frame) + self.new_input).tanh().square().mean() * scale

    baseline, current = Model(), Model()
    inputs = [torch.arange(6, dtype=torch.float32).reshape(2, 3).div(16).requires_grad_() for _ in range(2)]
    arena = ResidentGradientArena.from_model(current, device=torch.device("cpu"))
    try:
        for model, frame in zip((baseline, current), inputs, strict=True):
            suffix = model.loss(frame, 0.3)
            history = _NestedBackward.apply(
                torch.zeros((), requires_grad=True), lambda m=model, x=frame: m.loss(x, 0.7)
            )
            earlier = _NestedBackward.apply(
                torch.zeros((), requires_grad=True), lambda m=model, x=frame: m.loss(x, 0.2)
            )
            (suffix + history + earlier).backward()
        _exact_gradients(baseline, current)
        assert torch.equal(inputs[0].grad, inputs[1].grad)
        assert torch.count_nonzero(inputs[1].grad) > 0
        assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in current.parameters())
    finally:
        arena.close()


def test_one_nonempty_allocation_per_dtype_and_no_parameters_kept_alive(monkeypatch):
    model = _TinyModel()
    original, allocations = torch.empty, []

    def empty(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.device.type == "cpu" and result.numel():
            allocations.append(result.dtype)
        return result

    monkeypatch.setattr(torch, "empty", empty)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    parameter_refs = [weakref.ref(p) for p in model.parameters()]
    try:
        assert sorted(map(str, allocations)) == sorted(map(str, (torch.float32, torch.bfloat16, torch.float64)))
        del model
        assert all(reference() is None for reference in parameter_refs)
    finally:
        arena.close()


def test_alignment_disjoint_independent_roots_minimal_bytes_and_tied_uniqueness():
    model = _TinyModel()
    model.tied = model.main
    model.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    model.off_device = torch.nn.Parameter(torch.ones(2, device="meta"))
    names, identities = tuple(model.state_dict()), {name: id(p) for name, p in model.named_parameters()}
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    try:
        assert arena.parameter_count == 5 and arena.storage_count == 3
        assert arena.logical_bytes == 12 * 4 + 6 * 2 + 6 * 8 + 4 * 4 + 6 * 4
        assert arena.logical_bytes <= arena.allocated_bytes < arena.logical_bytes + 5 * 256
        assert arena.allocated_bytes == sum(buffer.untyped_storage().nbytes() for buffer in arena._buffers.values())
        assert tuple(model.state_dict()) == names
        assert {name: id(p) for name, p in model.named_parameters()} == identities
        for dtype, buffer in arena._buffers.items():
            ranges = []
            for slot in arena._slots.values():
                if slot.dtype == dtype:
                    assert slot.root._base is None
                    assert slot.root.data_ptr() % 256 == 0
                    start = slot.root.data_ptr() - buffer.data_ptr()
                    ranges.append((start, start + slot.root.numel() * slot.root.element_size()))
                    assert slot.parameter().grad is None
            ranges.sort()
            assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
        roots = [slot.root for slot in arena._slots.values()]
        versions = [root._version for root in roots]
        roots[0].add_(1)
        assert roots[0]._version == versions[0] + 1
        assert [root._version for root in roots[1:]] == versions[1:]
        assert not model.frozen._post_accumulate_grad_hooks
        assert not model.off_device._post_accumulate_grad_hooks
    finally:
        arena.close()


def test_empty_or_frozen_model_returns_none_and_cpu_uses_no_cuda_api(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("CPU arena must not call CUDA")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(torch.cuda, "current_device", unexpected)
    monkeypatch.setattr(torch.cuda, "is_available", unexpected)
    assert ResidentGradientArena.from_model(torch.nn.Module(), device=torch.device("cpu")) is None
    model = torch.nn.Linear(2, 2).requires_grad_(False)
    assert ResidentGradientArena.from_model(model, device=torch.device("cpu")) is None
    model.requires_grad_(True)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu:0"))
    model(torch.ones(1, 2)).sum().backward()
    arena.close()


@pytest.mark.parametrize("invalid", ["noncontiguous", "complex", "empty", "existing_grad", "sparse_parameter"])
def test_unsupported_parameters_rejected_before_hook_registration(invalid):
    model = torch.nn.Module()
    model.first = torch.nn.Parameter(torch.ones(2))
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    if invalid == "noncontiguous":
        parameter = torch.nn.Parameter(parameter.detach().t())
    elif invalid == "complex":
        parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.complex64))
    elif invalid == "empty":
        parameter = torch.nn.Parameter(torch.empty(0))
    elif invalid == "sparse_parameter":
        parameter = torch.nn.Parameter(torch.eye(2).to_sparse())
    else:
        parameter.grad = torch.ones_like(parameter)
    model.second = parameter
    with pytest.raises(ValueError, match="gradient arena parameter"):
        ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    assert not model.first._post_accumulate_grad_hooks
    assert not parameter._post_accumulate_grad_hooks


@pytest.mark.parametrize("change", ["dtype", "stride", "shape"])
def test_parameter_changes_fail_closed(change):
    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    try:
        # Test-only replacement: the arena itself never mutates parameter data.
        if change == "dtype":
            model.double()
        else:
            with torch.no_grad():
                old = model.weight.detach()
                model.weight.set_(old.t() if change == "stride" else old.reshape(4))
        with pytest.raises(RuntimeError, match="parameter layout/dtype/device changed"):
            model.weight.square().sum().backward()
    finally:
        model.weight.grad = None
        arena.close()


def test_sparse_gradient_rejected_without_fake_dense_binding():
    model = torch.nn.Embedding(5, 3, sparse=True)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    try:
        with pytest.raises(RuntimeError, match="dense contiguous gradients"):
            model(torch.tensor([1, 3])).sum().backward()
        assert model.weight.grad.layout != torch.strided
    finally:
        model.weight.grad = None
        arena.close()


def test_noncontiguous_external_gradient_rejected_without_binding():
    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    external = torch.ones(2, 2).t()
    model.weight.grad = external
    try:
        with pytest.raises(RuntimeError, match="dense contiguous gradients"):
            model.weight.square().sum().backward()
        assert model.weight.grad is external
    finally:
        model.weight.grad = None
        arena.close()


def test_create_graph_rejected_instead_of_silent_detach():
    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    try:
        with pytest.raises(RuntimeError, match="first-order backward"):
            model.weight.square().sum().backward(create_graph=True)
    finally:
        model.weight.grad = None
        arena.close()


def test_hook_registration_failure_rolls_back_without_gc(monkeypatch):
    enabled = gc.isenabled()
    gc.disable()
    original = torch.Tensor.register_post_accumulate_grad_hook

    def construct():
        model = _TinyModel()
        owner_refs, references, calls = [], [], []

        def register(parameter, callback):
            owner = callback.__defaults__[-1]()
            if not owner_refs:
                owner_refs.append(weakref.ref(owner))
                references.extend(_storage_refs(owner))
            if calls:
                raise RuntimeError("injected registration failure")
            calls.append(1)
            return original(parameter, callback)

        monkeypatch.setattr(torch.Tensor, "register_post_accumulate_grad_hook", register)
        with pytest.raises(RuntimeError, match="injected registration failure"):
            ResidentGradientArena.from_model(model, device=torch.device("cpu"))
        assert all(not p._post_accumulate_grad_hooks for p in model.parameters())
        return owner_refs, references

    try:
        owner_refs, references = construct()
        assert owner_refs[0]() is None
        assert all(reference.expired() for reference in references)
    finally:
        if enabled:
            gc.enable()


def test_close_clears_only_owned_gradients_and_is_idempotent():
    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    model.weight.sum().backward()
    assert model.weight.grad is arena._slots["weight"].root
    external = torch.full_like(model.weight, 3.0)
    model.weight.grad = external
    references = _storage_refs(arena)
    arena.close()
    arena.close()
    assert model.weight.grad is external
    assert arena.closed
    assert all(reference.expired() for reference in references)
    assert not model.weight._post_accumulate_grad_hooks


def test_close_hook_removal_failure_releases_storage_and_can_retry():
    class FailsOnce:
        def __init__(self, handle):
            self.handle, self.fail = handle, True

        def remove(self):
            if self.fail:
                self.fail = False
                raise RuntimeError("injected remove failure")
            self.handle.remove()

    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    arena._handles[:] = [FailsOnce(handle) for handle in arena._handles]
    model.weight.sum().backward()
    references = _storage_refs(arena)
    with pytest.raises(RuntimeError, match="could not remove all hooks"):
        arena.close()
    assert arena.closed and model.weight.grad is None and len(arena._handles) == 1
    assert all(reference.expired() for reference in references)
    with pytest.raises(RuntimeError, match="arena is closed"):
        model.weight.sum().backward()
    model.weight.grad = None
    arena.close()
    assert not arena._handles and not model.weight._post_accumulate_grad_hooks


def test_cuda_sync_failure_quarantines_then_retry_releases_without_running_cuda(monkeypatch):
    model = torch.nn.Linear(2, 2, bias=False)
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
    model.weight.sum().backward()
    references = _storage_refs(arena)
    # Exercise only lifecycle dispatch with CPU tensors: no CUDA initialization.
    arena._device = torch.device("cuda:0")
    calls = []

    def synchronize(device):
        calls.append(device)
        assert all(not reference.expired() for reference in references)
        assert model.weight.grad is not None
        if len(calls) == 1:
            raise RuntimeError("injected synchronize failure")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    with pytest.raises(RuntimeError, match="injected synchronize failure"):
        arena.close()
    assert arena.closed and model.weight.grad is not None and arena._buffers
    assert arena_module._QUARANTINED_ARENAS[id(arena)] is arena
    arena.close()
    assert len(calls) == 2 and model.weight.grad is None
    assert id(arena) not in arena_module._QUARANTINED_ARENAS
    assert all(reference.expired() for reference in references)


def test_producer_failure_quarantine_survives_runtime_drop_without_gc_or_cuda(monkeypatch):
    enabled = gc.isenabled()
    gc.disable()
    model = torch.nn.Linear(2, 2, bias=False)

    def unexpected(*args, **kwargs):
        raise AssertionError("quarantine and CPU close must not invoke CUDA")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)

    def abandon_failed_runtime():
        arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
        runtime = SimpleNamespace(resident_gradient_arena=arena)
        model.weight.sum().backward()
        owner_ref, references = weakref.ref(arena), _storage_refs(arena)
        identity = id(arena)
        # Simulate a producer/exporter close error: runtime must not free storage
        # or remove hooks while that producer could still enqueue new reads.
        runtime.resident_gradient_arena.quarantine()
        assert arena.closed and model.weight.grad is not None
        assert model.weight._post_accumulate_grad_hooks
        del runtime, arena
        return identity, owner_ref, references

    try:
        identity, owner_ref, references = abandon_failed_runtime()
        assert owner_ref() is arena_module._QUARANTINED_ARENAS[identity]
        assert all(not reference.expired() for reference in references)
        with pytest.raises(RuntimeError, match="arena is closed"):
            model.weight.sum().backward()
        # The producer has now stopped; recover ownership and retry cleanup.
        recovered = arena_module._QUARANTINED_ARENAS[identity]
        recovered.close()
        assert model.weight.grad is None and not model.weight._post_accumulate_grad_hooks
        assert identity not in arena_module._QUARANTINED_ARENAS
        assert all(reference.expired() for reference in references)
        del recovered
        assert owner_ref() is None
    finally:
        if enabled:
            gc.enable()


def test_model_and_arena_lifetime_no_cycles_with_gc_disabled():
    enabled = gc.isenabled()
    gc.disable()

    def lifecycle():
        model = _TinyModel()
        optimizer = _optimizer(model)
        arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"))
        owner_ref, model_ref = weakref.ref(arena), weakref.ref(model)
        references = _storage_refs(arena)
        _NestedBackward.apply(torch.zeros((), requires_grad=True), lambda: model.loss(3, 0)).backward()
        optimizer.close()
        arena.close()
        assert all(p.grad is None and not p._post_accumulate_grad_hooks for p in model.parameters())
        return owner_ref, model_ref, references

    try:
        for _ in range(8):
            owner_ref, model_ref, references = lifecycle()
            assert owner_ref() is None and model_ref() is None
            assert all(reference.expired() for reference in references)
    finally:
        if enabled:
            gc.enable()


# Explicit opt-in avoids even querying CUDA availability during normal CPU runs.
_CUDA_ONLY = pytest.mark.skipif(
    os.environ.get("GUIPILOT_TEST_RESIDENT_GRADIENT_ARENA_CUDA") != "1",
    reason="tiny CUDA oracles require GUIPILOT_TEST_RESIDENT_GRADIENT_ARENA_CUDA=1",
)


@_CUDA_ONLY
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_native_gradients_real_cpu_adam_and_source_snapshots_exact(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    baseline, current = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    with torch.no_grad():
        baseline.weight.copy_(torch.arange(12).reshape(3, 4) / 32)
        baseline.bias.zero_()
        current.weight.copy_(baseline.weight)
        current.bias.copy_(baseline.bias)
    baseline, current = baseline.to(device=device, dtype=dtype), current.to(device=device, dtype=dtype)
    left, right = _optimizer(baseline), _optimizer(current, persistent=True)
    arena = right.resident_gradient_arena
    pointers = {name: slot.root.data_ptr() for name, slot in arena._slots.items()}
    try:
        assert arena.storage_count == 1 and arena.parameter_count == 2
        assert all(slot.root._base is None for slot in arena._slots.values())
        assert all(pointer % 256 == 0 for pointer in pointers.values())
        roots = [slot.root for slot in arena._slots.values()]
        sibling_version = roots[1]._version
        roots[0].zero_()
        assert roots[1]._version == sibling_version
        for step in range(4):
            left.zero_grad(set_to_none=True)
            right.zero_grad(set_to_none=True)
            for count in (1, 4, 2):
                x = torch.arange(count * 4, device=device, dtype=dtype).reshape(count, 4) / 64
                for model in (baseline, current):
                    (model(x).float().square().mean() * (count / 7)).backward()
                _exact_gradients(baseline, current)
            snapshots = {name: parameter.grad.clone() for name, parameter in current.named_parameters()}
            left.step()
            right.step()
            for name, parameter in current.named_parameters():
                assert torch.equal(parameter.grad, snapshots[name]), (step, name)
            _exact_optimizer(left, right)
            assert {name: slot.root.data_ptr() for name, slot in arena._slots.items()} == pointers
            if step % 2:
                left.zero_grad(set_to_none=False)
                right.zero_grad(set_to_none=False)
                assert torch.count_nonzero(current.weight.grad) == 0
    finally:
        left.close()
        right.close()
        arena.close()


@_CUDA_ONLY
def test_cuda_close_waits_for_pending_side_stream_gradient_to_pinned_dma():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    model = torch.nn.Linear(32, 32, bias=False, device=device, dtype=torch.bfloat16)
    arena = ResidentGradientArena.from_model(model, device=device, persistent=True)
    model.weight.sum().backward()
    source = model.weight.grad
    destination = torch.empty_like(source, device="cpu", pin_memory=True)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        destination.copy_(source, non_blocking=True)
        finished = torch.cuda.Event()
        finished.record(stream)
    del source
    arena.close()
    assert finished.query() and torch.equal(destination, torch.ones_like(destination))
    assert model.weight.grad is None and not arena._buffers


@_CUDA_ONLY
def test_cuda_persistent_mixed_dtype_unused_nested_history_and_no_loss_match_none_baseline():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    baseline, current = _TinyModel(device), _TinyModel(device)
    left, right = _optimizer(baseline), _optimizer(current, persistent=True)
    arena = right.resident_gradient_arena
    pointers = {name: parameter.grad.data_ptr() for name, parameter in current.named_parameters()}
    try:
        for counts, routes in (((1, 4, 2), (0, 1, 2)), ((0, 0, 0), (0, 1, 2)), ((3, 1, 0), (2, 2, 0))):
            left.zero_grad(set_to_none=True)
            right.zero_grad(set_to_none=True)
            for count, route in zip(counts, routes, strict=True):
                if count:
                    for model in (baseline, current):
                        def compute(owner=model, n=count, branch=route):
                            return owner.loss(n, branch)

                        loss = _NestedBackward.apply(torch.zeros((), device=device, requires_grad=True), compute)
                        (loss * (count / sum(counts))).backward()
            for (name, native), (other, parameter) in zip(baseline.named_parameters(), current.named_parameters(), strict=True):
                assert name == other and right.has_gradient(parameter) == (native.grad is not None)
                if native.grad is not None:
                    assert torch.equal(native.grad, parameter.grad), name
            assert not right.has_gradient(current.never)
            left.step()
            right.step()
            _exact_optimizer(left, right)
            assert {name: parameter.grad.data_ptr() for name, parameter in current.named_parameters()} == pointers
    finally:
        left.close()
        right.close()
        arena.close()


@_CUDA_ONLY
@pytest.mark.parametrize("kind", ["create_graph", "sparse"])
def test_cuda_negative_graph_and_sparse_paths(kind):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    model = torch.nn.Embedding(5, 3, sparse=kind == "sparse", device=device)
    arena = ResidentGradientArena.from_model(model, device=device, persistent=True)
    try:
        with pytest.raises(RuntimeError, match="first-order backward|dense contiguous gradients"):
            loss = model(torch.tensor([1, 3], device=device)).square().sum()
            loss.backward(create_graph=kind == "create_graph")
    finally:
        model.weight.grad = None
        arena.close()
