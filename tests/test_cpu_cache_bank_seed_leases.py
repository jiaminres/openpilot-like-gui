"""Internal replay seed views and final-root numerical-value retirement, CPU only."""
from __future__ import annotations

import gc

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from guipilot.training.cpu_cache_bank import CpuCacheBank
from tests.test_cpu_cache_bank import full_spec, grads, identity, linear_spec, publish
from tests.test_cpu_cache_bank import (
    test_single_full_gradient_bank_matches_full_graph_and_old_multiboundary_vjp as _full_graph_oracle,
)


def _bank():
    bank = CpuCacheBank([full_spec(), linear_spec()], 8)
    root, child = identity(2), identity(5)
    publish(bank, root)
    publish(bank, child, root)
    for boundary, value in ((root, 2), (child, 3)):
        for layer in bank.layer_specs:
            bank.add_layer_grads(boundary, layer, grads(bank, boundary, layer, value))
    return bank, root, child


def _state(bank, boundary):
    segment = bank._segments[boundary.segment_key]
    return (segment.latest, set(segment.boundaries), dict(segment.parents), segment.reverse_started,
            segment.reverse_boundary, dict(segment.pending_seeds), set(segment.consumed_seeds),
            segment.retired_root_values, bank.value_bytes, bank.gradient_bytes,
            {layer: tuple((name, value.data_ptr()) for name, value in full.values.items())
             for layer, full in segment.full_layers.items()})


def _advance_to_root(bank, root, child):
    for layer in bank.layer_specs:
        bank._borrow_output_seed(child, root, layer)
    for layer in bank.layer_specs:
        bank.consume_output_seed(child, root, layer)
    bank.release_linear_values(child)


def test_borrowed_newborns_do_not_copy_and_parent_feedback_cannot_change_them():
    bank, root, child = _bank()
    control, _, _ = _bank()
    full = bank._segments[root.segment_key].full_layers[0]
    seeds = {layer: bank._borrow_output_seed(child, root, layer) for layer in bank.layer_specs}
    clones = {layer: control.take_output_seed(child, root, layer) for layer in control.layer_specs}
    saved = {layer: {name: tensor.clone() for name, tensor in values.items()} for layer, values in seeds.items()}
    for name, tensor in seeds[0].items():
        assert tensor.data_ptr() == full.grads[name][root.token_count:].data_ptr()
        assert tensor.untyped_storage().data_ptr() == full.grads[name].untyped_storage().data_ptr()
        assert tensor.storage_offset() == root.token_count * 2
    linear = bank._segments[root.segment_key].linear_grads[child][1]
    for name, tensor in seeds[1].items():
        assert tensor.data_ptr() == linear[name].data_ptr() and tensor._base is not None
    for owner in (bank, control):
        for layer in owner.layer_specs:
            owner.add_input_feedback(root, layer, grads(owner, root, layer, 4))
    for layer, values in seeds.items():
        for name, value in values.items():
            assert torch.equal(value, saved[layer][name])
            assert torch.equal(value, clones[layer][name])
        bank.consume_output_seed(child, root, layer)
        control.consume_output_seed(child, root, layer)
    # Internal Full views expire logically at consumption and now show the
    # cleared bank; public clones retain their original independent values.
    assert all(torch.count_nonzero(value) == 0 for value in seeds[0].values())
    assert all(torch.all(value == 3) for value in clones[0].values())
    # Popping a Linear owner cannot physically destroy a still-borrowed view.
    assert all(torch.all(value == 3) for value in seeds[1].values())
    for layer in bank.layer_specs:
        borrowed = bank._borrow_output_seed(root, None, layer)
        expected = control.take_output_seed(root, None, layer)
        assert all(torch.equal(value, expected[name]) for name, value in borrowed.items())


def test_missing_linear_borrow_is_independent_zero_not_an_invented_bank_gradient():
    bank = CpuCacheBank([linear_spec()], 4)
    root = identity(2)
    publish(bank, root)
    before = bank.gradient_bytes
    seeds = bank._borrow_output_seed(root, None, 1)
    assert not bank._segments[root.segment_key].linear_grads
    assert bank.gradient_bytes == before == 0
    assert all(torch.count_nonzero(value) == 0 and value._base is None for value in seeds.values())
    assert len({value.data_ptr() for value in seeds.values()}) == len(seeds)
    bank.retire_root_values(root)
    bank.consume_output_seed(root, None, 1)
    assert bank.value_bytes == bank.gradient_bytes == 0


@pytest.mark.parametrize("borrow", [False, True])
@pytest.mark.parametrize("failure_at", [1, 2])
def test_seed_allocation_failure_does_not_publish_reverse_or_pending_state(monkeypatch, borrow, failure_at):
    bank = CpuCacheBank([linear_spec()], 4)
    root = identity(2)
    publish(bank, root)
    before = _state(bank, root)
    empty, count = bank._empty, 0
    references = []

    def fail_empty(*args, **kwargs):
        nonlocal count
        count += 1
        if count == failure_at:
            raise MemoryError("injected seed allocation failure")
        value = empty(*args, **kwargs)
        references.append(StorageWeakRef(value.untyped_storage()))
        return value

    monkeypatch.setattr(bank, "_empty", fail_empty)
    enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(MemoryError, match="seed allocation failure"):
            (bank._borrow_output_seed if borrow else bank.take_output_seed)(root, None, 1)
        assert _state(bank, root) == before
        assert all(reference.expired() for reference in references)
        with pytest.raises(RuntimeError, match="active final reverse root"):
            bank.retire_root_values(root)
        assert _state(bank, root) == before
    finally:
        if enabled:
            gc.enable()


def test_retire_final_root_drops_only_C_and_preserves_G_identity_and_consume_without_gc():
    bank, root, child = _bank()
    _advance_to_root(bank, root, child)
    segment = bank._segments[root.segment_key]
    full_refs = [StorageWeakRef(tensor.untyped_storage()) for layer in segment.full_layers.values()
                 for tensor in layer.values.values()]
    linear_refs = [StorageWeakRef(tensor.untyped_storage()) for values in segment.linear_values[root].values()
                   for tensor in values.values()]
    gradient_refs = [StorageWeakRef(tensor.untyped_storage()) for layer in segment.full_layers.values()
                     for tensor in layer.grads.values()]
    seeds = {layer: bank._borrow_output_seed(root, None, layer) for layer in bank.layer_specs}
    gradient_bytes = bank.gradient_bytes
    metadata = segment.latest, set(segment.boundaries), dict(segment.parents), dict(segment.pending_seeds)
    enabled = gc.isenabled()
    gc.disable()
    try:
        bank.retire_root_values(root)
        assert bank.value_bytes == 0 and bank.gradient_bytes == gradient_bytes
        assert all(reference.expired() for reference in (*full_refs, *linear_refs))
        assert all(not reference.expired() for reference in gradient_refs)
        assert (segment.latest, segment.boundaries, segment.parents, segment.pending_seeds) == metadata
        assert bank.latest_boundary(root.parameter_version, root.segment_id) == child
        for boundary in (root, child):
            with pytest.raises(ValueError, match="retired for root replay"):
                bank.read_layer(boundary, 0)
        with pytest.raises(ValueError, match="retired for root replay"):
            bank.read_layer(root, 1)
        with pytest.raises(RuntimeError, match="already retired"):
            bank.retire_root_values(root)
        for layer in bank.layer_specs:
            bank.consume_output_seed(root, None, layer)
        assert segment.reverse_boundary is None and not segment.pending_seeds
        assert all(torch.count_nonzero(value) == 0 for value in seeds[0].values())
        bank.release_window()
        # A lease can physically retain G storage beyond bank destruction,
        # without retaining or reviving numerical C or its segment metadata.
        assert bank.total_bytes == 0 and all(not reference.expired() for reference in gradient_refs)
        del seeds
        assert all(reference.expired() for reference in gradient_refs)
    finally:
        if enabled:
            gc.enable()


def test_retired_C_can_still_be_owned_by_an_existing_shadow_read_view():
    bank, root, child = _bank()
    _advance_to_root(bank, root, child)
    shadow = bank.read_layer(root, 0)
    references = [StorageWeakRef(value.untyped_storage()) for value in shadow.values()]
    expected = {name: value.clone() for name, value in shadow.items()}
    for layer in bank.layer_specs:
        bank._borrow_output_seed(root, None, layer)
    bank.retire_root_values(root)
    assert bank.value_bytes == 0
    assert all(not reference.expired() for reference in references)
    assert all(torch.equal(value, expected[name]) for name, value in shadow.items())
    del shadow
    assert all(reference.expired() for reference in references)


@pytest.mark.parametrize("failure", ["not_reverse", "child", "missing_layer", "consumed_layer", "active_append"])
def test_root_value_retirement_rejects_invalid_stage_without_mutating_bank(failure):
    bank, root, child = _bank()
    transaction = None
    if failure == "active_append":
        transaction = bank.begin(identity(6), child)
    if failure == "child":
        for layer in bank.layer_specs:
            bank._borrow_output_seed(child, root, layer)
        target = child
    elif failure == "not_reverse":
        target = root
    else:
        _advance_to_root(bank, root, child)
        bank._borrow_output_seed(root, None, 0)
        if failure != "missing_layer":
            bank._borrow_output_seed(root, None, 1)
        if failure == "consumed_layer":
            bank.consume_output_seed(root, None, 0)
        target = root
    before = _state(bank, target)
    with pytest.raises(RuntimeError, match="active final reverse root|all root layer seeds"):
        bank.retire_root_values(target)
    assert _state(bank, target) == before
    assert bank.read_layer(root, 0)
    if transaction is not None:
        transaction.rollback()


@pytest.mark.parametrize("hybrid", [False, True])
def test_borrowed_seeds_and_early_root_retirement_match_the_existing_full_graph_vjp(monkeypatch, hybrid):
    retired = []
    consume = CpuCacheBank.consume_output_seed

    def consume_and_release_completed_values(bank, boundary, parent, layer):
        consume(bank, boundary, parent, layer)
        segment = bank._segments[boundary.segment_key]
        if all((boundary, index) in segment.consumed_seeds for index in bank.layer_specs):
            # Match the production flush's existing post-backward cleanup.
            bank.release_linear_values(boundary)

    def borrow_for_oracle(bank, boundary, parent, layer):
        seed = bank._borrow_output_seed(boundary, parent, layer)
        segment = bank._segments[boundary.segment_key]
        if parent is None and all((boundary, index) in segment.pending_seeds for index in bank.layer_specs):
            gradient_bytes = bank.gradient_bytes
            bank.retire_root_values(boundary)
            assert bank.value_bytes == 0 and bank.gradient_bytes == gradient_bytes
            retired.append(boundary)
        return seed

    # Reuse the established exact Full/hybrid mathematical oracle, changing
    # only its seed source and final root C lifetime, never its equations.
    monkeypatch.setattr(CpuCacheBank, "take_output_seed", borrow_for_oracle)
    monkeypatch.setattr(CpuCacheBank, "consume_output_seed", consume_and_release_completed_values)
    _full_graph_oracle(hybrid)
    assert len(retired) == 1
