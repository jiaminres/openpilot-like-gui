"""The production layer-sized layout, rolling hooks and checkpoint graph together."""

import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from guipilot.training.parameter_residency import ParameterBucketResidentManager
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_lora_resident_training import (
    build_shared_parameter_transfer_pool,
    derive_layer_resident_schedule,
)
from guipilot.training.schedule import TrainingScheduleConfig


class VariableLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Linear(4, width, bias=False)
        self.second = nn.Linear(width, 4, bias=False)
        self.adapter = nn.Linear(4, 4, bias=False)
        self.first.weight.requires_grad_(False)
        self.second.weight.requires_grad_(False)

    def forward(self, value):
        return value + self.second(self.first(value).tanh()) + self.adapter(value) * 0.1


class VariableModel(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(VariableLayer(width) for width in widths)

    @property
    def language_model(self):
        return self.model.language_model

    def forward(self, value):
        for layer in self.language_model.layers:
            value = layer(value)
        return value


def checkpointed_forward(model, manager, value):
    layers = model.language_model.layers
    r = manager.schedule.max_resident_layers
    groups = tuple(tuple(range(start, min(start + r, len(layers))))
                   for start in range(0, len(layers), r))
    with manager.parameter_execution(tuple(range(len(layers))), retain_for_backward=False):
        for group_index, group in enumerate(groups):
            previous = groups[group_index - 1] if group_index else ()

            def run_segment(hidden, group=group, previous=previous):
                def run():
                    result = hidden
                    for index in group:
                        result = layers[index](result)
                    return result

                if not torch.is_grad_enabled():
                    return run()
                with manager.parameter_execution(
                    group, retain_for_backward=True, prefetch_layer_indices=previous,
                ):
                    return run()

            value = checkpoint(run_segment, value, use_reentrant=True)
    return value


def _assert_checkpoint_matches_resident(r, device="cpu"):
    torch.manual_seed(41)
    # Different group mixtures, unequal sizes and a short final group. No
    # assumption about a 3:1 attention-type ratio may enter the allocator.
    reference = VariableModel((8, 8, 8, 4, 4, 8, 4, 8, 5)).to(device)
    target = copy.deepcopy(reference)
    frozen_names = tuple(name for name, parameter in reference.named_parameters()
                         if not parameter.requires_grad)
    store = CpuMasterParameterStore.from_model(
        reference, names=frozen_names, dtype=torch.float32, bucket_by_layer=True,
    )
    requested = TrainingScheduleConfig(
        num_layers=9, max_resident_layers=r, layer_types=("linear_attention",) * 9,
    )
    schedule = derive_layer_resident_schedule(requested, store)
    assert schedule.max_resident_layers == schedule.checkpoint_recompute_layers == min(r, 9)
    store.evict_from_model(target, store.names)
    pool = build_shared_parameter_transfer_pool(
        target, store, resolved_schedule=schedule, target_device=torch.device(device),
    )
    manager = ParameterBucketResidentManager(
        target, schedule, store, device=device, parameter_transfer_pool=pool,
    )
    pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    capacities = tuple(storage.numel() for storage in pool._slot_storage)
    assert capacities == pool.slot_capacities_bytes
    assert len(capacities) == min(r, 9)

    try:
        for _window in range(2):
            reference.zero_grad(set_to_none=True)
            target.zero_grad(set_to_none=True)
            source_input = torch.randn(2, 4, device=device, requires_grad=True)
            target_input = source_input.detach().clone().requires_grad_()
            expected = reference(source_input)
            actual = checkpointed_forward(target, manager, target_input)
            torch.testing.assert_close(actual, expected)
            expected.square().mean().backward()
            actual.square().mean().backward()
            torch.testing.assert_close(target_input.grad, source_input.grad)
            for (name, parameter), (_, reference_parameter) in zip(
                target.named_parameters(), reference.named_parameters(), strict=True,
            ):
                if "adapter" in name:
                    torch.testing.assert_close(parameter.grad, reference_parameter.grad)
            assert pool.free_parameter_slots == len(capacities)
            assert manager.submitted_bucket_indices == ()
            assert tuple(storage.data_ptr() for storage in pool._slot_storage) == pointers
            assert all(dict(target.named_parameters())[name].is_meta for name in frozen_names)
    finally:
        manager.close()
        pool.close()


@pytest.mark.parametrize("r", [1, 2, 3, 4, 8, 20])
def test_layer_sized_checkpoint_matches_resident_gradients_without_extra_storage(r):
    _assert_checkpoint_matches_resident(r)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("r", [2, 4])
def test_cuda_layer_sized_checkpoint_matches_resident_gradients(r):
    # KiB-scale model only: exercise actual H2D/reuse events, not 27B training.
    _assert_checkpoint_matches_resident(r, device="cuda")


def test_misaligned_recompute_group_fails_instead_of_waiting_on_its_own_home():
    model = VariableModel((8, 4, 8, 4))
    frozen = tuple(name for name, param in model.named_parameters() if not param.requires_grad)
    store = CpuMasterParameterStore.from_model(
        model, names=frozen, dtype=torch.float32, bucket_by_layer=True,
    )
    schedule = derive_layer_resident_schedule(TrainingScheduleConfig(
        num_layers=4, max_resident_layers=2, layer_types=("linear_attention",) * 4,
    ), store)
    pool = build_shared_parameter_transfer_pool(
        model, store, resolved_schedule=schedule, target_device=torch.device("cpu"),
    )
    manager = ParameterBucketResidentManager(
        model, schedule, store, device="cpu", parameter_transfer_pool=pool,
    )
    try:
        with pytest.raises(RuntimeError, match="conflicts with layer-sized parameter homes"):
            manager.parameter_execution((0, 2), retain_for_backward=True)
        assert pool.free_parameter_slots == 2
    finally:
        manager.close()
        pool.close()
