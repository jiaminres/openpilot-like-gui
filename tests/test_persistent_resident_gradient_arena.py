"""Persistent slots must retain native None-baseline optimizer semantics."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

import guipilot.training.resident_gradient_arena as arena_module
from guipilot.training.resident_gradient_arena import ResidentGradientArena
from tests.test_resident_gradient_arena import (
    _exact_optimizer,
    _NestedBackward,
    _optimizer,
    _storage_refs,
    _TinyModel,
)


def _persistent(model):
    arena = ResidentGradientArena.from_model(model, device=torch.device("cpu"), persistent=True)
    assert arena is not None and arena.persistent
    return arena


def _effective_gradients_equal(baseline, current, arena):
    for (name, left), (other, right) in zip(baseline.named_parameters(), current.named_parameters(), strict=True):
        assert name == other
        assert arena.has_gradient(right) == (left.grad is not None), name
        if left.grad is None:
            # A bound zero is not evidence that this parameter took part.
            if right.grad is not None:
                assert torch.count_nonzero(right.grad) == 0, name
        else:
            assert torch.equal(left.grad, right.grad), name
            assert torch.isfinite(right.grad).all(), name


def _window_loss(model, count, route):
    value = model.loss(count, route)
    if route == 3:
        # This is a real, numerically zero derivative, not an unused branch.
        value = value + model.zero_visited.square().sum() * 0
    return value


def _optimizer_snapshot(optimizer):
    return (
        {name: optimizer.parameter_store.tensor(name).clone() for name in optimizer.names},
        {name: value.clone() for name, value in optimizer.checkpoint_state_tensor_views().items()},
    )


def _assert_untouched_unchanged(optimizer, untouched, before):
    masters, states = before
    current_states = optimizer.checkpoint_state_tensor_views()
    for name in untouched:
        assert torch.equal(optimizer.parameter_store.tensor(name), masters[name]), name
        for kind in ("exp_avg", "exp_avg_sq"):
            key = f"{kind}.{name}"
            assert torch.equal(current_states[key], states[key]), key


def test_persistent_real_cpu_adam_matches_none_baseline_across_18_weighted_windows():
    baseline, current = _TinyModel(), _TinyModel()
    for model in (baseline, current):
        model.zero_visited = torch.nn.Parameter(torch.full((3,), 0.125))
    original_never = current.never.detach().clone()
    original_zero_visited = current.zero_visited.detach().clone()
    arena = _persistent(current)
    left, right = _optimizer(baseline), _optimizer(current, arena=arena)
    references = _storage_refs(arena)
    pointers = {name: parameter.grad.data_ptr() for name, parameter in current.named_parameters()}
    state_names = tuple(current.state_dict())
    identities = {name: id(parameter) for name, parameter in current.named_parameters()}
    plan = (
        ((1, 9, 0, 3), (0, 1, 2, 3)),
        ((2, 1, 4, 0), (2, 2, 3, 0)),
        ((0, 0, 0, 0), (0, 1, 2, 3)),
        ((3, 0, 1, 2), (0, 2, 2, 1)),
        ((7, 2, 1, 3), (3, 3, 3, 3)),
        ((1, 1, 1, 1), (2, 2, 2, 2)),
    ) * 3
    enabled, steps = gc.isenabled(), 0
    gc.disable()
    try:
        assert arena.parameter_count == 6 and arena.storage_count == 3
        assert all(parameter.grad is not None and not arena.has_gradient(parameter) for parameter in current.parameters())
        for window, (counts, branches) in enumerate(plan):
            left.zero_grad(set_to_none=True)
            # Both persistent reset spellings are equivalent to a new None
            # window, not native zeroFalse's decay/momentum-on-old-zero behavior.
            right.zero_grad(set_to_none=window % 2 == 0)
            assert arena.touched_parameter_count == 0
            before = _optimizer_snapshot(right)
            tokens = sum(counts)
            for micro, (count, branch) in enumerate(zip(counts, branches, strict=True)):
                if not count:
                    continue
                for model in (baseline, current):
                    def compute(owner=model, n=count, route=branch):
                        return _window_loss(owner, n, route)

                    loss = (
                        _NestedBackward.apply(torch.zeros((), requires_grad=True), compute)
                        if (micro + window) % 2 else compute()
                    )
                    (loss * (count / tokens)).backward()
                    del loss, compute, model
                # Marks accumulate across ALL G microbatches and nested VJPs.
                _effective_gradients_equal(baseline, current, arena)
            used = tuple(name for name, parameter in baseline.named_parameters() if parameter.grad is not None)
            untouched = tuple(name for name, parameter in baseline.named_parameters() if parameter.grad is None)
            assert arena.touched_parameter_count == len(used)
            assert not arena.has_gradient(current.never)
            if "zero_visited" in used:
                assert arena.has_gradient(current.zero_visited)
                assert torch.count_nonzero(current.zero_visited.grad) == 0
            # D2H/export must exclude prebound-but-untouched slots and include
            # true zero derivatives. NoLoss exports an empty dictionary.
            exported = right.copy_gradients_to_cpu_buffers(right.named_parameters())
            assert tuple(exported) == used
            snapshots = {name: parameter.grad.clone() for name, parameter in current.named_parameters()}
            left.step()
            right.step()
            if tokens:
                steps += 1
            else:
                assert right.last_update.updated_tensors == 0
                assert right.last_update.updated_params == 0
            assert right.last_update.updated_tensors == len(used)
            assert right.checkpoint_step == steps
            _exact_optimizer(left, right)
            _assert_untouched_unchanged(right, untouched, before)
            for name, parameter in current.named_parameters():
                assert parameter.grad is arena._slots[name].root
                assert parameter.grad.data_ptr() == pointers[name]
                assert torch.equal(parameter.grad, snapshots[name]), name
            assert tuple(current.state_dict()) == state_names
            assert {name: id(parameter) for name, parameter in current.named_parameters()} == identities
            assert all(not reference.expired() for reference in references)
        assert torch.equal(current.never, original_never)
        # True zero gradients still trigger baseline AdamW's weight decay.
        assert not torch.equal(current.zero_visited, original_zero_visited)
        right.close()
        assert all(parameter.grad is not None for parameter in current.parameters())
        arena.close()
        assert all(parameter.grad is None for parameter in current.parameters())
        assert all(reference.expired() for reference in references)
    finally:
        left.close()
        right.close()
        arena.close()
        if enabled:
            gc.enable()


def test_persistent_external_none_reset_recovers_fixed_slots_before_accumulation_without_copy(monkeypatch):
    baseline, current = _TinyModel(), _TinyModel()
    arena = _persistent(current)
    left, right = _optimizer(baseline), _optimizer(current, arena=arena)
    pointers = {name: parameter.grad.data_ptr() for name, parameter in current.named_parameters()}
    root_ids = {id(parameter.grad) for parameter in current.parameters()}
    original_copy = torch.Tensor.copy_

    def no_slot_copy(target, *args, **kwargs):
        assert id(target) not in root_ids, "persistent slots must never copy an operator's returned gradient"
        return original_copy(target, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", no_slot_copy)
    try:
        for count, route in ((3, 0), (4, 1), (2, 2)):
            # Model/library calls can still clear .grad externally. The prehook
            # zeros/rebinds each used root before native AccumulateGrad, rather
            # than accepting a fresh allocation and copying it afterward.
            baseline.zero_grad(set_to_none=True)
            current.zero_grad(set_to_none=True)
            assert not any(arena.has_gradient(parameter) for parameter in current.parameters())
            baseline.loss(count, route).backward()
            current.loss(count, route).backward()
            _effective_gradients_equal(baseline, current, arena)
            for name, parameter in current.named_parameters():
                if arena.has_gradient(parameter):
                    assert parameter.grad.data_ptr() == pointers[name]
                    assert id(parameter.grad) in root_ids
            left.step()
            right.step()
            _exact_optimizer(left, right)
        # A regular window boundary also restores slots that remained unused
        # after the external reset, without fabricating participation.
        right.zero_grad(set_to_none=True)
        assert all(parameter.grad.data_ptr() == pointers[name] for name, parameter in current.named_parameters())
        assert not any(arena.has_gradient(parameter) for parameter in current.parameters())
    finally:
        left.close()
        right.close()
        arena.close()


def test_persistent_window_reset_is_cpu_only_zeroes_in_place_and_preserves_parameter_keys(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("CPU persistent arena must not invoke CUDA APIs")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(torch.cuda, "current_device", unexpected)
    model = _TinyModel()
    before_names = tuple(model.state_dict())
    arena = _persistent(model)
    pointers = {name: parameter.grad.data_ptr() for name, parameter in model.named_parameters()}
    try:
        model.loss(3, 0).backward()
        assert arena.touched_parameter_count == 2
        arena.begin_window()
        assert arena.touched_parameter_count == 0
        assert tuple(model.state_dict()) == before_names
        for name, parameter in model.named_parameters():
            assert not arena.has_gradient(parameter)
            assert torch.count_nonzero(parameter.grad) == 0
            assert parameter.grad.data_ptr() == pointers[name]
            assert parameter.grad._base is None and not parameter.grad.requires_grad
    finally:
        arena.close()


def test_persistent_true_zero_gradient_updates_but_untouched_zero_does_not():
    baseline, current = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    current.load_state_dict(baseline.state_dict())
    arena = _persistent(current)
    left, right = _optimizer(baseline), _optimizer(current, arena=arena)
    try:
        # Establish nonzero momentum for BOTH parameters first.
        for model in (baseline, current):
            model(torch.ones(2, 2)).square().sum().backward()
        left.step()
        right.step()
        _exact_optimizer(left, right)
        left.zero_grad(set_to_none=True)
        right.zero_grad(set_to_none=True)
        before = _optimizer_snapshot(right)
        for model in (baseline, current):
            (model.weight.square().sum() * 0).backward()
        assert arena.has_gradient(current.weight)
        assert not arena.has_gradient(current.bias)
        assert torch.count_nonzero(current.weight.grad) == 0
        assert torch.count_nonzero(current.bias.grad) == 0
        left.step()
        right.step()
        _exact_optimizer(left, right)
        _assert_untouched_unchanged(right, ("bias",), before)
        assert not torch.equal(right.parameter_store.tensor("weight"), before[0]["weight"])
        assert not torch.equal(right.checkpoint_state_tensor_views()["exp_avg.weight"], before[1]["exp_avg.weight"])
    finally:
        left.close()
        right.close()
        arena.close()


def test_persistent_begin_window_fence_precedes_zero_and_failure_quarantines_until_retry(monkeypatch):
    enabled = gc.isenabled()
    gc.disable()
    model = torch.nn.Linear(2, 2, bias=False)
    arena = _persistent(model)
    model.weight.sum().backward()
    before = model.weight.grad.clone()
    pointer = model.weight.grad.data_ptr()
    references = _storage_refs(arena)
    arena._device = torch.device("cuda:0")
    calls = []

    def synchronize(device):
        calls.append(device)
        assert torch.equal(model.weight.grad, before), "fence must run before zeroing or freeing storage"
        assert model.weight.grad.data_ptr() == pointer
        assert all(not reference.expired() for reference in references)
        if len(calls) == 1:
            raise RuntimeError("injected pending-DMA failure")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    try:
        runtime = SimpleNamespace(arena=arena)
        identity, owner_ref = id(arena), weakref.ref(arena)
        with pytest.raises(RuntimeError, match="pending-DMA failure"):
            runtime.arena.begin_window()
        assert arena.closed and arena._touched == {"weight"}
        assert torch.equal(model.weight.grad, before)
        assert len(model.weight._post_accumulate_grad_hooks) == 1
        assert len(model.weight._backward_hooks) == 1
        del runtime, arena
        assert owner_ref() is arena_module._QUARANTINED_ARENAS[identity]
        recovered = arena_module._QUARANTINED_ARENAS[identity]
        with pytest.raises(RuntimeError, match="arena is closed"):
            model.weight.sum().backward()
        recovered.close()
        assert len(calls) == 2
        assert model.weight.grad is None
        assert not model.weight._post_accumulate_grad_hooks and not model.weight._backward_hooks
        assert identity not in arena_module._QUARANTINED_ARENAS
        assert all(reference.expired() for reference in references)
        del recovered
        assert owner_ref() is None
    finally:
        if enabled:
            gc.enable()


def test_persistent_lifecycle_no_parameter_or_graph_cycles_without_gc():
    enabled = gc.isenabled()
    gc.disable()

    def lifecycle():
        model = _TinyModel()
        arena = _persistent(model)
        optimizer = _optimizer(model, arena=arena)
        owner_ref, model_ref = weakref.ref(arena), weakref.ref(model)
        references = _storage_refs(arena)
        _NestedBackward.apply(torch.zeros((), requires_grad=True), lambda: model.loss(3, 0)).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert not any(arena.has_gradient(parameter) for parameter in model.parameters())
        optimizer.close()
        arena.close()
        assert all(parameter.grad is None for parameter in model.parameters())
        assert all(not parameter._post_accumulate_grad_hooks and not parameter._backward_hooks for parameter in model.parameters())
        return owner_ref, model_ref, references

    try:
        for _ in range(6):
            owner_ref, model_ref, references = lifecycle()
            assert owner_ref() is None and model_ref() is None
            assert all(reference.expired() for reference in references)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("kind", ["sparse", "create_graph", "external_binding"])
def test_persistent_rejects_invalid_backward_without_marking_unused_slots(kind):
    model = torch.nn.Embedding(5, 3, sparse=kind == "sparse")
    arena = _persistent(model)
    try:
        if kind == "external_binding":
            model.weight.grad = torch.ones_like(model.weight)
        with pytest.raises(RuntimeError, match="dense contiguous gradients|first-order backward|binding was replaced"):
            loss = model(torch.tensor([1, 3])).square().sum()
            loss.backward(create_graph=kind == "create_graph")
        assert arena.touched_parameter_count == 0
    finally:
        model.weight.grad = None
        arena.close()
