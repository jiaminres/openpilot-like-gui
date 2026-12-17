from dataclasses import replace
import json

import pytest
import torch
from safetensors.torch import save_file

from guipilot.training.layer_residency_layout import plan_layer_residency
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterBucketLayout, ParameterSpec
from guipilot.training.safetensors_manifest import build_safetensors_manifest, load_cpu_master_store_from_safetensors


def make_store(*, bucket_by_layer=True, bucket_max_bytes=512):
    specs = {}
    values = {}
    for layer in range(3):
        for index, size in enumerate((2 + layer, 1)):
            name = f'model.language_model.layers.{layer}.part{index}.weight'
            values[name] = torch.full((size,), float(layer + index), dtype=torch.float32)
            specs[name] = ParameterSpec(name, (size,), torch.float32, size, layer, False)
    return CpuMasterParameterStore.from_specs_and_tensor_loader(
        specs, values.__getitem__, bucket_by_layer=bucket_by_layer,
        bucket_max_bytes=bucket_max_bytes,
    )


def test_planner_ranks_each_group_by_bytes_including_last_short_group():
    sizes = dict(enumerate((10, 6, 8, 7, 13, 2, 9, 4, 5, 11)))
    plan = plan_layer_residency(sizes, 4)
    assert plan.checkpoint_groups == ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9))
    assert plan.slot_capacities_bytes == (13, 9, 7, 6)
    assert plan.bucket_home_slots == {0: 0, 2: 1, 3: 2, 1: 3, 4: 0, 6: 1, 7: 2, 5: 3, 9: 0, 8: 1}
    assert plan.layer_to_bucket == {layer: layer for layer in sizes}
    assert plan.allocated_bytes == 35
    assert plan.slot_count == 4
    assert plan.layer_bytes == sizes
    for group in plan.checkpoint_groups:
        slots = [plan.bucket_home_slots[plan.layer_to_bucket[layer]] for layer in group]
        assert len(set(slots)) == len(group)
        assert all(sizes[layer] <= plan.slot_capacities_bytes[slot] for layer, slot in zip(group, slots))


def test_planner_equal_size_tie_break_is_layer_id_not_mapping_insertion_order():
    plan = plan_layer_residency({3: 8, 1: 8, 2: 8, 0: 8, 4: 8}, 3)
    assert plan.slot_capacities_bytes == (8, 8, 8)
    assert plan.bucket_home_slots == {0: 0, 1: 1, 2: 2, 3: 0, 4: 1}


def test_planner_caps_use_every_group_not_just_first_group():
    plan = plan_layer_residency({0: 2, 1: 1, 2: 5, 3: 6}, 2)
    assert plan.slot_capacities_bytes == (6, 5)
    assert plan.bucket_home_slots == {0: 0, 1: 1, 3: 0, 2: 1}


def test_planner_real_qwen38_layer_sizes_without_loading_weights():
    linear_bytes, full_bytes = 766546368, 744510464
    sizes = {layer: full_bytes if layer % 4 == 3 else linear_bytes for layer in range(64)}
    plan = plan_layer_residency(sizes, 4)
    assert plan.slot_capacities_bytes == (linear_bytes, linear_bytes, linear_bytes, full_bytes)
    assert plan.allocated_bytes == 3044149568
    assert all(plan.bucket_home_slots[layer] == layer % 4 for layer in sizes)
    assert plan_layer_residency(sizes, 2).slot_capacities_bytes == (linear_bytes, linear_bytes)


def test_planner_r_greater_than_model_only_allocates_useful_slots():
    plan = plan_layer_residency({0: 1, 1: 9, 2: 7}, 8)
    assert plan.max_resident_layers == 8
    assert plan.slot_capacities_bytes == (9, 7, 1)
    assert plan.checkpoint_groups == ((0, 1, 2),)
    assert plan.bucket_home_slots == {1: 0, 2: 1, 0: 2}


@pytest.mark.parametrize('resident_layers', [0, -1, True, 1.5, '2', None])
def test_planner_rejects_invalid_resident_layers(resident_layers):
    with pytest.raises(ValueError, match='max_resident_layers'):
        plan_layer_residency({0: 8}, resident_layers)


@pytest.mark.parametrize('sizes', [
    {}, {1: 8}, {0: 8, 2: 9}, {-1: 8}, {True: 8}, {0.0: 8},
    {0: 0}, {0: -1}, {0: True}, {0: 1.5},
])
def test_planner_rejects_invalid_layer_metadata(sizes):
    with pytest.raises(ValueError):
        plan_layer_residency(sizes, 2)


def test_mapping_planner_never_allocates_tensor_or_cuda_storage(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('metadata planning must not allocate tensors')
    monkeypatch.setattr(torch, 'empty', forbidden)
    plan = plan_layer_residency({0: 2**48, 1: 2**47, 2: 2**49}, 2)
    assert plan.slot_capacities_bytes == (2**49, 2**47)


def test_store_planner_reads_metadata_without_inspecting_parameter_data(monkeypatch):
    store = make_store()
    def forbidden(*args, **kwargs):
        raise AssertionError('planning must not read parameter tensors')
    monkeypatch.setattr(store, 'tensor', forbidden)
    plan = plan_layer_residency(store, 2)
    assert plan.layer_to_bucket == {0: 0, 1: 1, 2: 2}
    assert plan.slot_capacities_bytes == (20, 12)


def test_store_planner_rejects_cross_layer_bucket():
    with pytest.raises(ValueError, match='one backbone layer per bucket'):
        plan_layer_residency(make_store(bucket_by_layer=False), 2)


def test_store_planner_rejects_multiple_buckets_per_layer():
    with pytest.raises(ValueError, match='spans multiple buckets'):
        plan_layer_residency(make_store(bucket_by_layer=False, bucket_max_bytes=4), 2)


def test_store_planner_rejects_partial_layer_bucket():
    store = make_store()
    partial = store.subset([store.names[0]])
    with pytest.raises(ValueError, match='complete, not partial'):
        plan_layer_residency(partial, 2)


def test_store_planner_rejects_inconsistent_bucket_layer_metadata():
    store = make_store()
    layout = store.bucket_layout
    changed = replace(layout.buckets[0], layer_indices=(2,))
    corrupt = CpuMasterParameterStore(
        {name: store.tensor(name) for name in store.names},
        {name: store.spec(name) for name in store.names},
        bucket_layout=ParameterBucketLayout((changed, *layout.buckets[1:]), layout.specs_by_name),
        bucket_storages=store.bucket_storages, pack_buckets=False,
    )
    with pytest.raises(ValueError, match='inconsistent layer metadata'):
        plan_layer_residency(corrupt, 2)


def test_store_planner_rejects_visible_parameter_missing_from_bucket_layout():
    store = make_store()
    tensors = {name: store.tensor(name) for name in store.names}
    specs = {name: store.spec(name) for name in store.names}
    orphan = 'model.language_model.layers.3.orphan.weight'
    tensors[orphan] = torch.ones(1)
    specs[orphan] = ParameterSpec(orphan, (1,), torch.float32, 1, 3, False)
    corrupt = CpuMasterParameterStore(
        tensors, specs, bucket_layout=store.bucket_layout,
        bucket_storages=store.bucket_storages, pack_buckets=False,
    )
    with pytest.raises(ValueError, match='do not cover all visible'):
        plan_layer_residency(corrupt, 2)


def test_safetensors_loader_layer_option_is_explicit_and_preserves_values(tmp_path):
    values = {
        'model.language_model.layers.0.a.weight': torch.arange(3, dtype=torch.float32),
        'model.language_model.layers.0.b.weight': torch.ones(2, dtype=torch.float32),
        'model.language_model.layers.1.a.weight': torch.full((2,), 4.0),
    }
    shard = 'model-00001-of-00001.safetensors'
    save_file(values, tmp_path/shard)
    (tmp_path/'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {name: shard for name in values}}), encoding='utf-8',
    )
    manifest = build_safetensors_manifest(tmp_path)
    generic = load_cpu_master_store_from_safetensors(manifest)
    layered = load_cpu_master_store_from_safetensors(manifest, bucket_by_layer=True)
    assert generic.bucket_count == 1
    assert layered.bucket_count == 2
    assert [bucket.layer_indices for bucket in layered.bucket_layout.buckets] == [(0,), (1,)]
    for name in layered.names:
        assert torch.equal(layered.tensor(name), generic.tensor(name))
