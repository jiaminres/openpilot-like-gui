"""Opt-in actual device check of the new bridge, including high source IDs."""
import os

import pytest
import torch

from guipilot.models.openpilot_like_vision import VisualMemoryBridge, VisualMemoryBridgeConfig


@pytest.mark.skipif(os.environ.get('GUIPILOT_RUN_FRAME_BRIDGE_CUDA') != '1',
                    reason='actual CUDA bridge validation needs exclusive GPU ownership')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_cuda_bridge_has_no_frame_table_limit_and_preserves_content_gradients(dtype):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(188)
    bridge = VisualMemoryBridge(VisualMemoryBridgeConfig(
        memory_hidden_dim=16, qwen_hidden_dim=32, bridge_hidden_dim=24)).to('cuda', dtype=dtype)
    contents = torch.randn((1, 5002, 16), device='cuda', dtype=dtype, requires_grad=True)
    indices = torch.arange(5002, device='cuda').unsqueeze(0)
    actual = bridge(contents, indices)
    same_content_other_ids = bridge(contents, indices+100_000)
    assert actual.shape == (1, 5002, 32)
    assert torch.equal(actual, same_content_other_ids)
    assert not torch.equal(actual[:, 0], actual[:, 1])
    assert not any('frame_index_embedding' in name for name, _ in bridge.named_parameters())
    # A weighted loss avoids the symmetry of squared normalized outputs.
    loss = (actual.float()*torch.linspace(-1, 2, 32, device='cuda')).sum()/5002
    loss.backward()
    assert contents.grad is not None and torch.isfinite(contents.grad).all()
    assert contents.grad.abs().sum() > 0
    for name, parameter in bridge.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
