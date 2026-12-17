"""Saved layer-local adapters must never enter frozen rolling parameter plans."""
from dataclasses import replace
import json

import pytest
import torch
from torch import nn

from guipilot.models.qwen_lora import LoRALinear, iter_lora_parameter_bindings
from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING
from guipilot.training.async_pipeline import LayerParameterTransferPool
from guipilot.training.layers import is_lora_parameter_name, set_trainability_for_lora_resident_training
from guipilot.training.non_backbone import load_qwen_resident_parameters
from guipilot.training.parameter_store import CpuMasterParameterStore, ParameterSpec
from guipilot.training.production_checkpoint import (
    RESIDENT_OPTIMIZER_INDEX_FILENAME, RESIDENT_OPTIMIZER_SHARD_PREFIX,
    RESIDENT_OPTIMIZER_STATE_FORMAT, RESIDENT_OPTIMIZER_STATE_VERSION,
    save_named_tensor_state_hf_folder, save_parameter_store_hf_folder,
)
from guipilot.training.qwen_lora_resident_training import (
    load_frozen_backbone_store_from_source, prepare_resident_training,
)
from guipilot.training.resident_window import build_qwen_parameter_bucket_resident_manager
from guipilot.training.safetensors_manifest import SafetensorsModelManifest, build_safetensors_manifest
from guipilot.training.schedule import TrainingScheduleConfig


class TinyResumeModel(nn.Module):
    def __init__(self, kind="dense", *, device="cpu"):
        super().__init__()
        self.qwen = nn.Module()
        self.qwen.model = nn.Module()
        text = self.qwen.model.language_model = nn.Module()
        text.embed_tokens = nn.Embedding(4, 2, device=device)
        text.norm = nn.LayerNorm(2, device=device)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = LoRALinear(nn.Linear(2, 2, bias=False, device=device),
                                           rank=1, lora_dtype=torch.float32)
        layer.mlp = nn.Module()
        if kind == "dense":
            layer.mlp.up_proj = LoRALinear(nn.Linear(2, 3, bias=False, device=device),
                                           rank=1, lora_dtype=torch.float32, role="dense_mlp")
        else:
            experts = layer.mlp.experts = nn.Module()
            for name, shape in {
                "gate_up_proj": (2, 4, 2), "down_proj": (2, 2, 2),
                "gate_up_lora_a": (2, 1, 2), "gate_up_lora_b": (2, 4, 1),
                "down_lora_a": (2, 1, 2), "down_lora_b": (2, 2, 1),
            }.items():
                experts.register_parameter(name, nn.Parameter(torch.empty(shape, device=device)))
        text.layers = nn.ModuleList([layer])
        self.qwen.model.visual = nn.Linear(2, 2, device=device)
        self.qwen.lm_head = nn.Linear(2, 4, device=device)
        self.qwen.get_input_embeddings = lambda: self.qwen.model.language_model.embed_tokens
        self.memory_encoder = nn.Linear(2, 2, device=device)
        self.memory_bridge = nn.Linear(2, 2, device=device)


def write_adapter_checkpoint(root, kind="dense"):
    model = TinyResumeModel(kind)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.fill_(0.25 + index / 100)
    set_trainability_for_lora_resident_training(model)
    all_parameters = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
    save_parameter_store_hf_folder(root, all_parameters, name_mapping=DEFAULT_QWEN_WEIGHT_NAME_MAPPING)
    (root / "config.json").write_text(json.dumps({"guipilot_training": {"version": 1}}), encoding="utf-8")
    return model, build_safetensors_manifest(root)


def manager_for(model, root, manifest, store):
    schedule = TrainingScheduleConfig(num_layers=1, resident_bucket_slots=1,
        checkpoint_recompute_layers=1, layer_types=("full_attention",))
    pool = LayerParameterTransferPool(model, bucket_slot_count=1,
        max_bucket_bytes=max(bucket.total_bytes for bucket in store.bucket_layout.buckets), device="cpu")
    try:
        manager = build_qwen_parameter_bucket_resident_manager(
            model, model_path=root, model_manifest=manifest, resolved_schedule=schedule,
            target_device="cpu", backbone_store=store, parameter_transfer_pool=pool,
        )
    except BaseException:
        pool.close()
        raise
    return manager, pool


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_saved_adapter_checkpoint_restores_resident_lora_and_optimizer_with_frozen_plan(tmp_path, kind):
    source, manifest = write_adapter_checkpoint(tmp_path, kind)
    resident_master = CpuMasterParameterStore.from_model(source, dtype=torch.float32,
        names=tuple(name for name, parameter in source.named_parameters() if parameter.requires_grad))
    _, optimizer = prepare_resident_training(source, device=torch.device("cpu"), dtype=torch.float32,
                                             learning_rate=1e-3, resident_parameter_store=resident_master)
    target_optimizer = manager = pool = None
    try:
        optimizer.cpu_optimizer.restore_step(3)
        expected_moments = optimizer.checkpoint_state_tensor_views()
        for index, tensor in enumerate(expected_moments.values()):
            tensor.fill_(0.125 + index / 1000)
        save_named_tensor_state_hf_folder(tmp_path, expected_moments,
            index_filename=RESIDENT_OPTIMIZER_INDEX_FILENAME,
            shard_prefix=RESIDENT_OPTIMIZER_SHARD_PREFIX,
            metadata={"optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
                "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION, "optimizer_step": 3})

        target = TinyResumeModel(kind, device="meta")
        set_trainability_for_lora_resident_training(target)
        resident = load_qwen_resident_parameters(target, model_path=tmp_path, device="cpu", dtype=torch.float32)
        assert resident.locally_initialized_parameter_names == ()
        frozen, passthrough, _stats = load_frozen_backbone_store_from_source(
            training_model=target, model_path=tmp_path, dtype=torch.float32, model_manifest=manifest)
        assert passthrough is None
        lora_names = {binding.name for binding in iter_lora_parameter_bindings(target)}
        assert lora_names and lora_names.isdisjoint(frozen.names)
        assert lora_names.issubset(resident.store.names)
        assert manifest.load_plan_for_layers((0,)).tensor_count > len(frozen.names)
        target_parameters = dict(target.named_parameters())
        original_lora = {name: target_parameters[name] for name in lora_names}
        for name in lora_names:
            assert original_lora[name].requires_grad and not original_lora[name].is_meta
            torch.testing.assert_close(original_lora[name], dict(source.named_parameters())[name])

        manager, pool = manager_for(target, tmp_path, manifest, frozen)
        _, target_optimizer = prepare_resident_training(target, device=torch.device("cpu"), dtype=torch.float32,
            learning_rate=1e-3, resident_parameter_store=resident.store)
        target_optimizer.load_checkpoint_from_model_dir(tmp_path)
        assert target_optimizer.checkpoint_step == 3
        for name, tensor in target_optimizer.checkpoint_state_tensor_views().items():
            torch.testing.assert_close(tensor, expected_moments[name])
        for name, parameter in original_lora.items():
            assert dict(target.named_parameters())[name] is parameter
            assert target_optimizer.named_parameters()[name] is parameter
            assert parameter.requires_grad and not parameter.is_meta
    finally:
        if manager is not None:
            manager.close()
        if pool is not None:
            pool.close()
        if target_optimizer is not None:
            target_optimizer.close()
        optimizer.close()


def frozen_fixture(root):
    model, manifest = write_adapter_checkpoint(root)
    frozen, _passthrough, _stats = load_frozen_backbone_store_from_source(
        training_model=model, model_path=root, dtype=torch.float32, model_manifest=manifest)
    return model, manifest, frozen


def test_base_only_manifest_keeps_same_frozen_manager_contract(tmp_path):
    model, manifest, frozen = frozen_fixture(tmp_path)
    base_only = SafetensorsModelManifest(tmp_path,
        {name: entry for name, entry in manifest.entries.items() if not is_lora_parameter_name(name)}, {})
    manager, pool = manager_for(model, tmp_path, base_only, frozen)
    manager.close()
    pool.close()


@pytest.mark.parametrize("corruption", ["missing", "wrong_same_count", "resident_lora_extra", "shape"])
def test_frozen_plan_still_rejects_incomplete_or_mispartitioned_store(tmp_path, corruption):
    model, manifest, frozen = frozen_fixture(tmp_path)
    tensors = {name: frozen.tensor(name).clone() for name in frozen.names}
    specs = {name: frozen.spec(name) for name in frozen.names}
    selected = frozen.names[0]
    if corruption == "missing":
        del tensors[selected], specs[selected]
    elif corruption == "wrong_same_count":
        other = "qwen.model.language_model.layers.0.wrong.weight"
        tensors[other] = tensors.pop(selected)
        specs[other] = replace(specs.pop(selected), name=other)
    elif corruption == "resident_lora_extra":
        other = next(binding.name for binding in iter_lora_parameter_bindings(model))
        value = dict(model.named_parameters())[other].detach().clone()
        tensors[other] = value
        specs[other] = ParameterSpec(other, tuple(value.shape), value.dtype, value.numel(), 0, False)
    else:
        tensors[selected] = tensors[selected].reshape(-1)
        specs[selected] = replace(specs[selected], shape=tuple(tensors[selected].shape))
    corrupted = CpuMasterParameterStore(tensors, specs)
    with pytest.raises(ValueError, match="Backbone store"):
        manager_for(model, tmp_path, manifest, corrupted)
