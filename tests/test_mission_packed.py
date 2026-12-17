"""Kernel reference checks for packaging an unrotated, project-trained model."""
import json

import pytest
import torch

from guipilot.mission.packed import pack_int4, PackedProjection
from guipilot.models.qwen_lora import LoRALinear


def unpack(packed, scales):
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32) * 4
    codes = ((packed.unsqueeze(-1) >> shifts) & 15) - 8
    return codes.float().flatten(start_dim=1) * scales.float().repeat_interleave(128, dim=1)


def test_packed_zero_and_nibble_order():
    w = torch.zeros((16, 256))
    w[0,:8] = torch.arange(-7, 1)
    w[1,128:136] = torch.arange(8)
    packed, scales = pack_int4(w)
    assert packed[0,0].item() & 0xffffffff == 0x87654321
    assert packed[1,16].item() & 0xffffffff == 0xfedcba98
    assert torch.equal(unpack(packed, scales), w)
    with pytest.raises(ValueError):
        pack_int4(w[:, 1:])
    w[0,0] = float("nan")
    with pytest.raises(ValueError):
        pack_int4(w)


def test_packed_preview_not_eligible_for_native_or_scripted(tmp_path):
    from guipilot.inference.cli import main
    from guipilot.recorder.execution_ui import ExecutionLaunchConfig
    for kwargs in ({"model":"scripted"}, {"model":"gui-vla", "executor":"native"}):
        with pytest.raises(ValueError, match="W4A8"):
            ExecutionLaunchConfig(tmp_path, "test", "scenario", mission=True, packed_preview=True, **kwargs).validate()
    with pytest.raises(ValueError, match="W4A8"):
        main(["--mission","--w4a8-preview","--task","test","--executor","native"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120")
@torch.inference_mode()
def test_packed_lora_and_restoration(tmp_path):
    from torch import nn
    from safetensors.torch import save_file
    from guipilot.mission.packed import PackedResidentManager
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    torch.manual_seed(130)
    root = nn.Module()
    root.qwen = nn.Module()
    root.qwen.model = nn.Module()
    lm = root.qwen.model.language_model = nn.Module()
    layer = nn.Module()
    lm.layers = nn.ModuleList([layer])
    before = layer.q_proj = LoRALinear(nn.Linear(256, 128, device="cuda", dtype=torch.bfloat16),
                                        rank=8, lora_dtype=torch.bfloat16)
    before.lora_b.normal_(0, .01)
    w = before.weight.detach().cpu()
    name = "model.language_model.layers.0.q_proj"
    state = {name+".weight":w, name+".bias":before.bias.detach().cpu()}
    save_file(state, str(tmp_path/"layer.safetensors"))
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({
        "weight_map":{key:"layer.safetensors" for key in state}}))
    manager = PackedResidentManager(root, tmp_path, torch.device("cuda"))
    try:
        op = layer.q_proj
        assert isinstance(op, PackedProjection)
        assert op.lora_a is before.lora_a
        assert op.lora_b is before.lora_b
        for m in (1, 31, 734):
            x = torch.randn(1, m, 256, device="cuda", dtype=torch.bfloat16)
            y = op(x)
            xs = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12)/448.
            a = (x.float()/xs).clamp(-448,448).to(torch.float8_e4m3fn).float()*xs
            expected = (a @ unpack(op.packed, op.scales).T).bfloat16() + op.bias
            expected += ((x @ before.lora_a.T) @ before.lora_b.T) * before.scaling
            assert (y.float()-expected).norm()/expected.float().norm() < .005
    finally:
        manager.close()
    assert layer.q_proj is before
    assert torch.equal(before.weight.cpu(), w)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_registered_projection_does_not_drop_or_double_lora():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from guipilot.mission.pearl import ResidentProjection
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    layer = LoRALinear(torch.nn.Linear(1024, 128, device="cuda", dtype=torch.bfloat16), rank=8)
    layer.lora_b.normal_(0, .03)
    local = PackedProjection(layer, layer.weight)
    x = torch.randn((2, 1024), device="cuda", dtype=torch.bfloat16)
    normal = local(x)
    state = SimpleNamespace(n=128, k=1024, weight=torch.zeros((128, 1024), device="cuda", dtype=torch.int8))
    operation = Mock(return_value=torch.zeros_like(normal))
    registry = Mock(return_value=state)
    local.bind_pearl(ResidentProjection(state, 120, operation, registry))
    got = local(x)
    expected = ((x @ layer.lora_a.T) @ layer.lora_b.T) * layer.scaling
    torch.testing.assert_close(expected, got)
    assert operation.call_count == 1
    registry.side_effect = RuntimeError("registration expired")
    torch.testing.assert_close(normal, local(x))
    assert operation.call_count == 1
    local.bind_pearl(None)
    torch.testing.assert_close(normal, local(x))
