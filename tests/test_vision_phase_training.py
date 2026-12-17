import copy
import pytest
import torch

from guipilot.models import qwen3_5_moe_local as local
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.models.qwen_lora import LoRARecipe, configure_gui_training_modules
from guipilot.training.activation_depot import ActivationDepot
from guipilot.training.layers import set_trainability_for_lora_resident_training
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.vision_residency import VisionResidency
from tests.test_model_adapter_recipe import payload


def tiny_tower():
    cfg = payload()
    cfg["vision_config"].update(depth=2)
    model = GuiVLAModel(local.GuiPilotQwen3_5MoeForConditionalGeneration(local.LocalQwen3_5MoeConfig(cfg)),
                        GuiVLAModelConfig.from_backbone_payload("raw", 16, cfg))
    recipe = LoRARecipe(attention_rank=3, dense_mlp_rank=5)
    summary = configure_gui_training_modules(model, recipe)
    set_trainability_for_lora_resident_training(model)
    tower = model.qwen.model.visual
    assert tower.merger.linear_fc2.rank == tower.blocks[1].mlp.linear_fc1.rank == 5
    assert tower.blocks[0].attn.qkv.rank == tower.blocks[0].attn.proj.rank == 3
    assert not model.qwen.lm_head.weight.requires_grad
    assert sum(k.startswith("qwen.model.visual.") for k in summary.module_names) == 10
    for name, p in tower.named_parameters():
        assert p.requires_grad == name.endswith(("lora_a", "lora_b"))
        if name.endswith("lora_b"):
            torch.nn.init.normal_(p, std=.01)
    return model


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA"))])
@pytest.mark.parametrize("budget", [0, 16 << 20])
def test_all_vision_boundaries_match_connected_gradient(device, budget, monkeypatch):
    def attention(self, x, cu_seqlens, position_embeddings):
        q, k, v = self.qkv(x).chunk(3, -1)
        return self.proj((q @ k.T / 4).softmax(-1) @ v)

    monkeypatch.setattr(local.GuiPilotQwen3_5MoeVisionAttention, "forward", attention)
    model = tiny_tower()
    tower = model.qwen.model.visual.to(device)
    reference = copy.deepcopy(tower)
    frozen = [n for n, p in model.named_parameters()
              if n.startswith("qwen.model.visual.") and not p.requires_grad]
    store = CpuMasterParameterStore.from_model(model, dtype=torch.float32, names=frozen)
    depot = ActivationDepot(device, budget)
    phases = VisionResidency(model, store, depot, device=device, dtype=torch.float32)
    assert tower.patch_embed.proj.weight.is_meta
    for index in range(2):
        x = torch.randn(24, 16, device=device, requires_grad=bool(index))
        x_ref = x.detach().requires_grad_(bool(index))
        with phases.phase():
            last, result = phases.run(x, None, None)
        assert tower.merger.linear_fc1.weight.is_meta
        x_ref_out = x_ref
        for block in reference.blocks:
            x_ref_out = block(x_ref_out, None, None)
        baseline = reference.merger(x_ref_out)
        torch.testing.assert_close(result, baseline)
        (result.square().mean() + last.mean()).backward()
        (baseline.square().mean() + x_ref_out.mean()).backward()
        if index:
            torch.testing.assert_close(x.grad, x_ref.grad)
        assert tower.blocks[0].attn.qkv.weight.is_meta
        for (_, p), (_, expected) in zip(tower.named_parameters(), reference.named_parameters(), strict=True):
            if p.requires_grad:
                assert p.grad is not None
                torch.testing.assert_close(p.grad, expected.grad)
    assert phases.loads == 4 and depot.used_bytes == 0
    assert depot.peak_bytes <= budget
    if device == "cuda" and budget:
        assert depot.peak_bytes > 0
    phases.close()
    depot.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real async DMA")
def test_depot_reuses_inflight_regions_and_never_exceeds_shared_limit():
    depot = ActivationDepot("cuda", 1 << 20)
    restored = []
    for index in range(32):
        # The next write to the same host range must not race the previous H2D.
        x = torch.full((101 + index, 1024), index, dtype=torch.bfloat16, device="cuda")
        handle = depot.pack(x)
        assert handle.tensor.is_pinned()
        depot.prefetch(handle)
        restored.append(depot.unpack(handle))
        del handle
        assert depot.used_bytes == 0
    assert all(float(x.amin()) == float(x.amax()) == i for i, x in enumerate(restored))
    assert depot.reserved_bytes == 1 << 20
    oversized = depot.pack(torch.ones(1 << 20, device="cuda", dtype=torch.float32))
    assert not oversized.tensor.is_pinned() and depot.pageable_bytes == 4 << 20
    assert depot.used_bytes == 0
    depot.close()
    assert depot.reserved_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real async DMA")
def test_decoder_prefetch_uses_only_the_previous_segment_in_its_own_chain():
    depot = ActivationDepot("cuda", 8 << 20)
    pending = []

    class Save(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * 2

        @staticmethod
        def backward(ctx, dy):
            (x,) = ctx.saved_tensors
            pending.append(x)
            return dy * 2

    def chain(value):
        hooks = depot.decoder_hooks()
        x = leaf = torch.full((100, 50), value, dtype=torch.float32, device="cuda", requires_grad=True)
        for _ in range(4):
            with hooks():
                x = Save.apply(x)
        return leaf, x

    a, y = chain(1)
    b, z = chain(3)
    y.sum().backward()
    z.sum().backward()
    assert [float(t.mean()) for t in pending] == [8, 4, 2, 1, 24, 12, 6, 3]
    assert float(a.grad.mean()) == float(b.grad.mean()) == 16
    assert depot.used_bytes == 0
    depot.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cudaHostRegister")
def test_vision_registration_shares_the_depot_budget_and_releases_it():
    model = tiny_tower()
    frozen = [n for n, p in model.named_parameters()
              if n.startswith("qwen.model.visual.") and not p.requires_grad]
    store = CpuMasterParameterStore.from_model(model, dtype=torch.float32, names=frozen)
    total = 4 << 20
    depot = ActivationDepot("cuda", total)
    phases = VisionResidency(model, store, depot, device="cuda", dtype=torch.float32)
    phases.register_within_budget(total)
    assert phases.registration is None and depot.limit_bytes == total
    phases.register_within_budget(total // 4)
    owner = phases.registration
    assert owner is not None
    assert depot.limit_bytes + owner.page_covered_bytes == total
    with phases.phase():
        assert model.qwen.model.visual.merger.linear_fc1.weight.is_cuda
    phases.close()
    assert owner.closed
    depot.close()
