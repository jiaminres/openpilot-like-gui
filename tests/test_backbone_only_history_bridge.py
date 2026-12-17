"""The historical bridge has no frame-ID parameter or index-dependent math.

These are CPU contracts. The root integration run schedules Torch imports and
real CUDA checks after all shared-source changes are frozen.
"""
from dataclasses import asdict
import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from guipilot.models.openpilot_like_vision import VisualMemoryBridge, VisualMemoryBridgeConfig
from guipilot.models.qwen_gui_vla import GuiVLAModelConfig


def small_bridge():
    return VisualMemoryBridge(VisualMemoryBridgeConfig(
        memory_hidden_dim=4, qwen_hidden_dim=12, bridge_hidden_dim=7,
    )).double()


def test_new_bridge_config_has_one_canonical_position_semantics_and_no_frame_capacity():
    config = VisualMemoryBridgeConfig()
    payload = json.loads(json.dumps(asdict(config)))
    assert payload["history_position_encoding"] == "backbone_only"
    assert "max_memory_slots" not in payload
    assert not hasattr(config, "max_memory_slots")
    assert VisualMemoryBridgeConfig(**payload) == config
    with pytest.raises(ValueError, match="history_position_encoding"):
        VisualMemoryBridgeConfig(history_position_encoding="frame_index_embedding")
    with pytest.raises(TypeError, match="max_memory_slots"):
        VisualMemoryBridgeConfig(max_memory_slots=4096)


def test_bridge_keeps_all_content_and_type_parameters_without_frame_table():
    bridge = small_bridge()
    names = set(dict(bridge.named_parameters()))
    assert names == {
        "norm.weight", "norm.bias", "proj1.weight", "proj1.bias",
        "proj2.weight", "proj2.bias", "out_norm.weight", "type_embedding",
    }
    assert not hasattr(bridge, "frame_index_embedding")
    assert not any(isinstance(module, torch.nn.Embedding) for module in bridge.modules())
    assert not any("frame_index" in name for name in bridge.state_dict())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_frame_ids_are_metadata_only_including_values_past_old_table(dtype):
    torch.manual_seed(7)
    bridge = small_bridge()
    raw = torch.randn(2, 3, 4, dtype=torch.float64)
    ordinary = torch.tensor([[0, 1, 2], [7, 8, 9]], dtype=dtype)
    past_limit = torch.tensor([[4094, 4095, 4096], [5000, 1000000, -1]], dtype=dtype)
    assert torch.equal(bridge(raw, ordinary), bridge(raw, past_limit))
    assert torch.equal(bridge(raw, ordinary), bridge(raw))


def test_frame_metadata_need_not_be_on_the_feature_device_or_materialized():
    torch.manual_seed(8)
    bridge = small_bridge()
    raw = torch.randn(2, 3, 4, dtype=torch.float64)
    metadata = torch.empty(2, 3, dtype=torch.int64, device="meta")
    assert torch.equal(bridge(raw, metadata), bridge(raw))


def test_no_default_frame_index_allocation(monkeypatch):
    bridge = small_bridge()
    raw = torch.randn(1, 2, 4, dtype=torch.float64)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("bridge must not manufacture a positional index tensor")

    monkeypatch.setattr(torch, "arange", forbidden)
    assert bridge(raw).shape == (1, 2, 12)


def test_more_than_4096_historical_slots_has_no_bridge_table_bound():
    bridge = small_bridge()
    raw = torch.randn(1, 5002, 4, dtype=torch.float64)
    ids = torch.arange(5002).unsqueeze(0)
    output = bridge(raw, ids)
    assert output.shape == (1, 5002, 12)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("metadata", [torch.zeros(2, 2, dtype=torch.int64),
                                      torch.zeros(2, 3, dtype=torch.float32),
                                      torch.zeros(2, 3, dtype=torch.bool)])
def test_frame_metadata_still_validates_layout_and_integer_type(metadata):
    bridge = small_bridge()
    with pytest.raises(ValueError, match="frame_indices"):
        bridge(torch.randn(2, 3, 4, dtype=torch.float64), metadata)


def test_forward_is_content_projection_plus_type_and_all_remaining_gradients_flow():
    torch.manual_seed(12)
    bridge = small_bridge()
    with torch.no_grad():
        bridge.type_embedding.copy_(torch.linspace(-0.3, 0.4, 12, dtype=torch.float64))
    raw = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[1, 2, 3], [4095, 4096, 5000]])
    output = bridge(raw, ids)
    expected = bridge.out_norm(bridge.proj2(F.silu(bridge.proj1(bridge.norm(raw)))))
    expected = expected + bridge.type_embedding
    assert torch.equal(output, expected)
    probe = torch.linspace(-0.8, 1.3, output.numel(), dtype=output.dtype).reshape_as(output)
    (output * probe).sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.abs().max() > 0
    for name, parameter in bridge.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().max() > 0, name


def test_different_visual_contents_remain_distinguishable_with_identical_frame_metadata():
    torch.manual_seed(19)
    bridge = small_bridge()
    raw = torch.randn(1, 2, 4, dtype=torch.float64)
    output = bridge(raw, torch.full((1, 2), 5000, dtype=torch.int64))
    assert not torch.allclose(output[:, 0], output[:, 1])


def test_gui_config_roundtrip_uses_backbone_positions_and_rejects_unsanitized_legacy():
    original = GuiVLAModelConfig()
    payload = {"guipilot_training": {"gui_config": {
        "vision": asdict(original.vision), "bridge": asdict(original.bridge),
    }}}
    restored = GuiVLAModelConfig.from_backbone_payload(
        original.qwen_model_path, original.bridge.qwen_hidden_dim, json.loads(json.dumps(payload)),
    )
    assert restored.vision == original.vision
    assert restored.bridge == original.bridge
    payload["guipilot_training"]["gui_config"]["bridge"]["max_memory_slots"] = 4096
    with pytest.raises(ValueError, match="explicit checkpoint migration"):
        GuiVLAModelConfig.from_backbone_payload(original.qwen_model_path, 2048, payload)


def test_path_config_uses_only_source_verified_migration_payload_without_source_write(monkeypatch, tmp_path):
    import guipilot.models.backbone as backbone
    import guipilot.training.history_position_migration as migration

    original = {"guipilot_training": {"gui_config": {
        "vision": {"output_hidden_dim": 4},
        "bridge": {"qwen_hidden_dim": 12, "memory_hidden_dim": 4,
                   "bridge_hidden_dim": 7, "max_memory_slots": 16},
    }}}
    source = tmp_path / "config.json"
    source.write_text(json.dumps(original), encoding="utf-8")
    source_bytes = source.read_bytes()
    canonical = copy.deepcopy(original)
    clean_bridge = canonical["guipilot_training"]["gui_config"]["bridge"]
    del clean_bridge["max_memory_slots"]
    clean_bridge["history_position_encoding"] = "backbone_only"
    observed = []

    def verified(path, *, payload):
        observed.append((path, copy.deepcopy(payload)))
        assert payload == original
        return SimpleNamespace(canonical_payload=canonical)

    monkeypatch.setattr(backbone.ModelSpec, "from_model_path", lambda _path: SimpleNamespace(hidden_size=12))
    monkeypatch.setattr(migration, "prepare_history_position_migration", verified)
    config = GuiVLAModelConfig.from_model_path(tmp_path)
    assert observed == [(tmp_path, original)]
    assert config.bridge.history_position_encoding == "backbone_only"
    assert config.bridge.qwen_hidden_dim == 12
    assert not hasattr(config.bridge, "max_memory_slots")
    assert source.read_bytes() == source_bytes


def test_path_config_does_not_fall_back_after_migration_source_rejection(monkeypatch, tmp_path):
    import guipilot.models.backbone as backbone
    import guipilot.training.history_position_migration as migration

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(backbone.ModelSpec, "from_model_path", lambda _path: SimpleNamespace(hidden_size=12))

    def reject(*_args, **_kwargs):
        raise ValueError("legacy source tensor proof is invalid")

    monkeypatch.setattr(migration, "prepare_history_position_migration", reject)
    with pytest.raises(ValueError, match="source tensor proof"):
        GuiVLAModelConfig.from_model_path(tmp_path)
