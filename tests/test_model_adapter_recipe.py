from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from guipilot.models.backbone import ModelSpec
from guipilot.models.qwen3_5_moe_local import (
    GuiPilotQwen3_5MoeDecoderLayer, GuiPilotQwen3_5MoeExperts,
    GuiPilotQwen3_5MoeTextModel,
    GuiPilotQwen3_5MoeForConditionalGeneration,
    LocalQwen3_5MoeConfig, LocalQwen3_5MoeTextConfig,
    load_local_qwen3_5_moe_config,
)
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.models.qwen_lora import (
    LoRALinear, LoRARecipe, _attach_expert_parameters, attach_qwen_lora,
    configure_gui_training_modules, iter_lora_parameter_bindings,
)
from guipilot.models.trainable_embeddings import PartitionedEmbedding, PartitionedOutputHead


def payload(kind="qwen3_5"):
    return {"model_type": kind,
            "text_config": {"model_type": "qwen3_5_text" if kind == "qwen3_5" else "qwen3_5_moe_text",
                "hidden_size": 16, "num_hidden_layers": 2, "vocab_size": 64,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
                "layer_types": ["full_attention", "full_attention"],
                "intermediate_size": 32, "moe_intermediate_size": 8,
                "num_experts": 4, "num_experts_per_tok": 2},
            "vision_config": {"out_hidden_size": 16, "depth": 1, "hidden_size": 16,
                "num_heads": 4, "intermediate_size": 32, "patch_size": 2,
                "spatial_merge_size": 1, "temporal_patch_size": 1,
                "num_position_embeddings": 64}}


def test_dense_architecture_dispatch_and_config_driven_bridge(tmp_path):
    data = payload()
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    spec = ModelSpec.from_model_path(tmp_path)
    assert spec.adapter.feed_forward_kind == "dense"
    assert "routed_experts" not in spec.required_capabilities
    assert "linear_attention" not in spec.required_capabilities
    config = load_local_qwen3_5_moe_config(tmp_path)
    assert config.model_type == "qwen3_5"
    assert config.text_config.feed_forward_kind == "dense"
    assert config.text_config.num_experts == 0
    assert "num_experts" not in config.text_config.to_dict()
    assert GuiVLAModelConfig.from_model_path(tmp_path).bridge.qwen_hidden_dim == 16
    layer = GuiPilotQwen3_5MoeDecoderLayer(config.text_config, 0).double()
    x = torch.randn(2, 3, 16, dtype=torch.double, requires_grad=True)
    expected = F.linear(F.silu(F.linear(x, layer.mlp.gate_proj.weight)) *
                        F.linear(x, layer.mlp.up_proj.weight), layer.mlp.down_proj.weight)
    torch.testing.assert_close(layer.mlp(x), expected)


def test_real_qwen38_geometry_constructs_on_meta_without_experts():
    data = payload()
    data["text_config"].update(hidden_size=5120, num_hidden_layers=64, vocab_size=248320,
        intermediate_size=17408, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
        layer_types=["full_attention"]*64)
    data["vision_config"]["out_hidden_size"] = 5120
    # Full-only removes native CUDA operator requirements from this CPU oracle;
    # a separate spec checks the actual 48-linear/16-full released geometry.
    spec_data = copy.deepcopy(data)
    spec_data["text_config"].update(
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)],
        linear_num_key_heads=16, linear_num_value_heads=48,
        linear_key_head_dim=128, linear_value_head_dim=128)
    spec = ModelSpec.from_payload(spec_data)
    assert spec.layer_types.count("linear_attention") == 48
    assert spec.layer_types.count("full_attention") == 16
    with torch.device("meta"):
        config = LocalQwen3_5MoeConfig(data)
        layer = GuiPilotQwen3_5MoeDecoderLayer(config.text_config, 63)
    assert layer.mlp.up_proj.weight.shape == (17408, 5120)
    assert layer.self_attn.k_proj.weight.shape == (1024, 5120)
    assert not hasattr(layer.mlp, "experts")


def test_complete_64_layer_hybrid_dense_gui_model_and_recipe_are_meta_only():
    import guipilot.models.qwen3_5_moe_local as local
    if local.FusedRMSNormGated is None:
        pytest.skip("optional FLA package is needed to construct native linear-attention modules")
    data = payload()
    data["text_config"].update(hidden_size=5120, num_hidden_layers=64, vocab_size=248320,
        intermediate_size=17408, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)],
        linear_num_key_heads=16, linear_num_value_heads=48,
        linear_key_head_dim=128, linear_value_head_dim=128)
    data["vision_config"]["out_hidden_size"] = 5120
    # This test specifically exercises the legacy partitioned head. Native
    # checkpoints now use the untouched head and have a separate contract.
    from guipilot.action_representation import GUI_TOKENS_V1
    gui_config = GuiVLAModelConfig.from_backbone_payload(
        "unused", 5120, data, action_representation=GUI_TOKENS_V1)
    with torch.device("meta"):
        backbone = GuiPilotQwen3_5MoeForConditionalGeneration(LocalQwen3_5MoeConfig(data))
        model = GuiVLAModel(backbone, gui_config)
        # The parameter count below belongs to the legacy rank-32 recipe,
        # independent of the current rank used when creating a new run.
        summary = configure_gui_training_modules(model, LoRARecipe(attention_rank=32, dense_mlp_rank=32))
    assert len(model.qwen.model.language_model.layers) == 64
    assert sum(hasattr(layer, "linear_attn") for layer in model.qwen.model.language_model.layers) == 48
    assert all(not hasattr(layer.mlp, "experts") for layer in model.qwen.model.language_model.layers)
    assert model.config.bridge.qwen_hidden_dim == 5120
    assert isinstance(model.qwen.lm_head, PartitionedOutputHead)
    assert summary.parameter_count == 241_712_512 - 32 * (
        model.qwen.lm_head.in_features + model.qwen.lm_head.out_features)
    assert all(parameter.is_meta for parameter in model.parameters())


def test_meta_linear_constructor_never_chooses_a_real_cuda_device(monkeypatch):
    import guipilot.models.qwen3_5_moe_local as local
    if local.FusedRMSNormGated is None:
        pytest.skip("FLA constructor is optional in CPU-only environments")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    def forbidden_cuda_device():
        raise AssertionError("meta construction must not query/allocate CUDA")
    monkeypatch.setattr(torch.cuda, "current_device", forbidden_cuda_device)
    with torch.device("meta"):
        layer = local.GuiPilotQwen3_5MoeGatedDeltaNet(LocalQwen3_5MoeTextConfig(), 0)
    assert all(p.is_meta for p in layer.parameters())


def test_native_visual_block_checkpoint_matches_resident_full_gradient(monkeypatch):
    import guipilot.models.qwen3_5_moe_local as local

    def cpu_vision_attention(self, hidden_states, cu_seqlens, position_embeddings=None):
        seq = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq, 3, self.num_heads, -1).permute(1, 2, 0, 3)
        scores = (q @ k.transpose(-2, -1))*q.shape[-1]**-.5
        out = scores.softmax(-1) @ v
        return self.proj(out.transpose(0, 1).reshape(seq, -1))
    monkeypatch.setattr(local.GuiPilotQwen3_5MoeVisionAttention, "forward", cpu_vision_attention)
    values = payload()["vision_config"]
    values["depth"] = 2
    config = local.LocalQwen3_5MoeVisionConfig(values)
    direct = local.GuiPilotQwen3_5MoeVisionModel(config).double().train()
    recompute = copy.deepcopy(direct)
    recompute.gradient_checkpointing = True
    x = torch.randn(4, 12, dtype=torch.double, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    grid = torch.tensor([[1, 2, 2]])
    expected = direct(x, grid).pooler_output
    actual = recompute(xr, grid).pooler_output
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-12, atol=1e-12)
    for name, p in direct.named_parameters():
        other = dict(recompute.named_parameters())[name]
        torch.testing.assert_close(p.grad, other.grad, rtol=1e-10, atol=1e-12)


def test_unknown_architecture_and_bad_vision_contract_fail_early():
    data = payload("future_architecture")
    with pytest.raises(ValueError, match="Unsupported backbone"):
        ModelSpec.from_payload(data)
    data = payload()
    data["vision_config"]["out_hidden_size"] = 17
    with pytest.raises(ValueError, match="Native vision"):
        ModelSpec.from_payload(data)


def test_partitioned_embedding_only_updates_new_rows_and_exports_full_lookup():
    torch.manual_seed(5)
    original = nn.Embedding(12, 6, dtype=torch.double)
    embedding = PartitionedEmbedding.from_embedding(original, base_vocab_size=9)
    ids = torch.tensor([[0, 9, 3, 11]])
    torch.testing.assert_close(embedding(ids), F.embedding(ids, original.weight))
    old = embedding.weight.detach().clone()
    new = embedding.trainable_rows.detach().clone()
    optimizer = torch.optim.AdamW(embedding.parameters(), lr=.01)
    embedding(ids).square().sum().backward()
    assert embedding.weight.grad is None
    optimizer.step()
    assert embedding.weight not in optimizer.state
    torch.testing.assert_close(embedding.weight, old, rtol=0, atol=0)
    assert not torch.equal(embedding.trainable_rows, new)
    torch.testing.assert_close(embedding(ids), F.embedding(ids, embedding.merged_weight()))


def test_routed_lora_matches_explicit_dense_delta_and_all_factor_gradients():
    torch.manual_seed(7)
    config = LocalQwen3_5MoeTextConfig({"hidden_size": 8, "moe_intermediate_size": 4,
                                      "num_experts": 3, "num_experts_per_tok": 2})
    experts = GuiPilotQwen3_5MoeExperts(config).double()
    for p in experts.parameters():
        nn.init.normal_(p, std=.1)
    _attach_expert_parameters(experts, 2)
    for name, p in experts.named_parameters():
        if "lora_b" in name:
            nn.init.normal_(p, std=.1)
    reference = copy.deepcopy(experts)
    x = torch.randn(4, 8, dtype=torch.double, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    indices = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    scores = torch.tensor([[.7, .3]]*4, dtype=torch.double)
    actual = experts(x, indices, scores)
    expected = torch.zeros_like(xr)
    for e in range(3):
        rows, slots = torch.where(indices == e)
        if not rows.numel():
            continue
        gate_up = reference.gate_up_proj[e] + reference.gate_up_lora_b[e] @ reference.gate_up_lora_a[e]
        down = reference.down_proj[e] + reference.down_lora_b[e] @ reference.down_lora_a[e]
        gate, up = F.linear(xr[rows], gate_up).chunk(2, -1)
        value = F.linear(F.silu(gate)*up, down)*scores[rows, slots, None]
        expected = expected.index_add(0, rows, value)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-10, atol=1e-12)
    for name, p in experts.named_parameters():
        if "lora_" in name:
            torch.testing.assert_close(p.grad, dict(reference.named_parameters())[name].grad,
                                       rtol=1e-10, atol=1e-12)
            assert torch.count_nonzero(p.grad[2]) == 0
        else:
            assert p.grad is None


def test_recipe_covers_attention_mlp_head_with_distinct_parameter_roles():
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            layer = nn.Module()
            layer.layer_type = "full_attention"
            layer.self_attn = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, nn.Linear(16, 16, bias=False))
            layer.mlp = nn.Module()
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, nn.Linear(16, 16, bias=False))
            self.model.language_model.layers = nn.ModuleList([layer])
            self.lm_head = nn.Linear(16, 40, bias=False)
    root = nn.Module()
    root.qwen = Backbone()
    root.config = SimpleNamespace()
    recipe = LoRARecipe(attention_rank=4, dense_mlp_rank=6, head_rank=8)
    summary = attach_qwen_lora(root, recipe)
    assert isinstance(root.qwen.lm_head, LoRALinear)
    assert root.qwen.lm_head.rank == 8
    assert root.qwen.model.language_model.layers[0].self_attn.o_proj.rank == 4
    bindings = list(iter_lora_parameter_bindings(root))
    assert len(bindings) == 16
    assert {p.role for p in bindings} == {"attention", "dense_mlp", "lm_head"}
    assert len({p.name for p in bindings}) == len(bindings)
    assert LoRARecipe.from_dict(recipe.to_dict()) == recipe
    assert summary.to_dict()["recipe"] == recipe.to_dict()


def test_dense_text_forward_and_gradients_match_official_transformers_reference(monkeypatch):
    # Only the CUDA attention primitive is substituted by exact CPU attention.
    # Projection/gating, RMSNorm, RoPE, residuals and dense FFN remain real code.
    import guipilot.models.qwen3_5_moe_local as local
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    def cpu_attention(q, k, v, mask, *, dropout, scaling, causal):
        if q.shape[1] != k.shape[1]:
            groups = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        scores = (q @ k.transpose(-2, -1))*scaling
        if causal:
            allowed = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril(
                diagonal=k.shape[-2]-q.shape[-2])
            scores = scores.masked_fill(~allowed, -torch.inf)
        if mask is not None:
            if mask.ndim == 2:
                scores = scores.masked_fill(~mask[:, None, None, :].bool(), -torch.inf)
            else:
                scores = scores+mask
        # Match the official eager reference's float32 softmax accumulator.
        return (scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ v).transpose(1, 2)

    monkeypatch.setattr(local, "_flash_attention_direct", cpu_attention)
    values = payload()["text_config"]
    values.update(partial_rotary_factor=1., rope_parameters={
        "rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 1.,
        "mrope_interleaved": True, "mrope_section": [1, 1, 0]},
        attention_dropout=0., hidden_act="silu", use_cache=False)
    official_config = Qwen3_5TextConfig(**values)
    official_config._attn_implementation = "eager"
    official = Qwen3_5TextModel(official_config).double().eval()
    own = GuiPilotQwen3_5MoeTextModel(LocalQwen3_5MoeTextConfig(values)).double().eval()
    own.load_state_dict(official.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3, 4]])
    reference = official(input_ids=ids, use_cache=False).last_hidden_state
    actual = own(input_ids=ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-8)
    actual.square().sum().backward()
    reference.square().sum().backward()
    for name, param in own.named_parameters():
        expected_grad = dict(official.named_parameters())[name].grad
        if expected_grad is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, expected_grad, rtol=1e-5, atol=1e-7)
