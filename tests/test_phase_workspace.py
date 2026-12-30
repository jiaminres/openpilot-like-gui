"""Training-only lifetime, numerical and slot-offset regressions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from guipilot.training.activation_depot import ActivationDepot
from guipilot.training.frozen_head_loss import chunked_frozen_linear_cross_entropy
from guipilot.training.phase_workspace import PhaseWorkspace, _Group, _GradientQueue, _everything, _root, history_group_size
from guipilot.training.layer_cache_arena import LayerCacheArena


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def test_dynamic_chunk_only_applies_to_large_default_histories():
    assert history_group_size(4, 63, adaptive=True) == 4
    assert history_group_size(4, 64, adaptive=True) == 5
    assert history_group_size(4, 128, adaptive=False) == 4
    assert history_group_size(2, 128, adaptive=True) == 2
    assert history_group_size(7, 128, adaptive=False) == 7


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("row", [0, 1, 2])
def test_root_delta_and_private_share_one_cpu_range(device, row):
    depot = ActivationDepot(device, 8 << 20)
    try:
        depot.reserve_history(2, 64, 16, torch.bfloat16)
        root = torch.randn(1, 23, 16, dtype=torch.bfloat16, device=device)
        depot.pack_history(0, 0, root)
        x = torch.randn(3, 15, 16, dtype=torch.bfloat16, device=device)
        expected = x.clone()
        shared = depot.pack_history(0, 23, x[row : row + 1, :8])
        packed = depot._split(x, shared, row)
        assert sum(b.tensor.numel() for _, b in packed.fragments) == x.numel()
        assert shared.tensor.data_ptr() == depot.history[0][:, 23:].data_ptr()
        assert shared is packed.fragments[0][1]
        torch.testing.assert_close(depot.unpack(packed), expected, rtol=0, atol=0)
        torch.testing.assert_close(depot.unpack(shared), expected[row : row + 1, :8])
        torch.testing.assert_close(depot.history[0][:, :23], root.cpu())
        assert depot.fixed_pinned_bytes + depot.limit_bytes == 8 << 20
        assert depot.shared_bytes == 8 * 16 * 2
    finally:
        depot.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pinned", [0, 1 << 20])
def test_right_padding_preserves_every_valid_gradient_and_shared_view(device, pinned):
    depot = ActivationDepot(device, pinned)
    try:
        depot.reserve_history(1, 16, 8, torch.float32)
        x = torch.randn(3, 7, 8, device=device, requires_grad=True)
        lengths = (2, 7, 4)
        valid = torch.arange(7, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        shared = depot.pack_history(0, 5, x[1:2, :3])
        with depot.decoder_hooks(lengths)(shared, 1):
            loss_rows = x.square()
        loss_rows[valid].sum().backward()
        torch.testing.assert_close(x.grad, torch.where(valid[:, :, None], 2 * x, 0))
        torch.testing.assert_close(depot.unpack(shared), x[1:2, :3])
        assert depot.shared_bytes == 3 * 8 * 4
        assert depot.padding_bytes == 8 * 8 * 4
        assert depot.used_bytes == 0
    finally:
        depot.close()


def test_host_parameters_are_the_saved_master_and_can_be_rebound(tmp_path):
    from tests.test_non_backbone import FakeGuiRoot, write_fake_model
    from guipilot.training.non_backbone import load_qwen_resident_parameters

    write_fake_model(tmp_path)
    model = FakeGuiRoot()
    model.qwen.model.language_model.embed_tokens.weight.requires_grad_(False)
    model.qwen.lm_head.weight.requires_grad_(False)
    loaded = load_qwen_resident_parameters(
        model, model_path=tmp_path, device="cpu", dtype=torch.bfloat16, host_parameters=True
    )
    params = dict(model.named_parameters())
    for name in loaded.store.names:
        assert params[name].data_ptr() == loaded.store.tensor(name).data_ptr()
        assert params[name].requires_grad and params[name].dtype == torch.float32
    for name in loaded.frozen_store.names:
        assert params[name].data_ptr() == loaded.frozen_store.tensor(name).data_ptr()
        assert not params[name].requires_grad and params[name].dtype == torch.bfloat16
    loaded.store.tensor("qwen.model.language_model.norm.weight").fill_(3)
    assert (model.qwen.model.language_model.norm.weight == 3).all()


@pytest.mark.parametrize("resident", [1, 2])
def test_static_history_reuse_matches_whole_graph_on_two_updates(monkeypatch, resident):
    from tests import test_qwen_streaming_cache as ref

    create = ref.tiny_runtime

    def build(model, kinds, layers, device):
        target, engine, manager, pool = create(model, kinds, layers, device)
        engine.activation_depot = ActivationDepot(device, 0)
        engine.activation_depot.reserve_history((len(kinds) + layers - 1) // layers, 16, 2, torch.float64)
        return target, engine, manager, pool

    monkeypatch.setattr(ref, "tiny_runtime", build)
    ref.assert_window(
        monkeypatch, ("linear_attention", "full_attention", "linear_attention"), resident, "cpu"
    )


def test_kv_byte_offset_does_not_alias_frozen_parameters():
    """The arena can be a nonzero view of a larger text workspace."""
    backing = torch.full((4096,), 9, dtype=torch.uint8)
    kv = _root(backing, 1024, 2048)
    values = LayerCacheArena._typed_root(SimpleNamespace(device="cpu"), kv, 256, (2, 64), torch.bfloat16)
    values.zero_()
    assert torch.all(backing[:1280] == 9) and torch.all(backing[1536:] == 9)
    assert torch.all(backing[1280:1536] == 0)


@pytest.mark.parametrize("device", DEVICES)
def test_parameter_lifetime_sparse_accumulation_and_rebind(device):
    depot = ActivationDepot(device, 0)
    module = nn.ModuleList([nn.Linear(4, 3), nn.Linear(3, 2)])
    saved = tuple(module.parameters())
    group = _Group([(module, _everything)], depot)
    queue = _GradientQueue(group.grad_size, depot)
    slot = torch.empty(group.size + group.grad_size, dtype=torch.uint8, device=device)
    try:
        for factor in (1.0, 0.001, -1.0):
            with group.bind(slot, True, queue):
                x = torch.full((2, 4), factor, device=device, dtype=torch.bfloat16)
                module[0](x).sum().backward()
            assert all(a is b for a, b in zip(saved, module.parameters()))
            slot.fill_(0xEE)
        queue.drain()
        assert module[1].weight.grad is None and module[1].bias.grad is None
        assert module[0].weight.grad.dtype == torch.float32
        torch.testing.assert_close(
            module[0].weight.grad, torch.full((3, 4), 0.002, dtype=torch.bfloat16).float()
        )
        with torch.no_grad():
            module[0].weight.add_(1)
        expected = module[0].weight.bfloat16()
        group.refresh()
        with pytest.raises(ValueError, match="abort"):
            with group.bind(slot, False):
                torch.testing.assert_close(module[0].weight.cpu(), expected)
                raise ValueError("abort")
        assert all(a is b for a, b in zip(saved, module.parameters()))
    finally:
        queue.close()
        depot.close()


@pytest.mark.parametrize("device", DEVICES)
def test_head_chunk_last_partial_and_branch_gradients(device):
    torch.manual_seed(125)
    head = torch.randn(37, 8, dtype=torch.bfloat16)
    x = torch.randn(13, 8, device=device, requires_grad=True)
    labels = torch.arange(13, device=device) * 3
    phase = PhaseWorkspace.__new__(PhaseWorkspace)
    phase.device = torch.device(device)
    phase.stream = phase.previous = phase.active = None
    phase.head_stream = torch.cuda.Stream() if device == "cuda" else None
    phase.head_chunk, phase.head_stride = 5, 256
    phase.buffer = torch.empty(512, dtype=torch.uint8, device=device)
    phase.loads = {"head": 0}
    args = dict(
        chunk_size=5,
        negative_rows=torch.tensor([1, 3, 5], device=device),
        negative_token=7,
        token_weights=torch.linspace(0.5, 2, 13, device=device),
    )
    y = chunked_frozen_linear_cross_entropy(head, x, labels, workspace=phase, **args)
    ref = chunked_frozen_linear_cross_entropy(head.to(device), x, labels, **args)
    phase.buffer.zero_()
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(torch.autograd.grad(y, x)[0], torch.autograd.grad(ref, x)[0])
    assert phase.loads["head"] == 2


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(input_channels=2)
        self.proj = nn.Linear(2, 4)

    def _forward_flat(self, x, *, compute_dtype):
        return self.proj(x.flatten(1).to(dtype=compute_dtype, device=self.proj.weight.device))


@pytest.mark.parametrize("device", DEVICES)
def test_history_group_reloads_once_and_reduces_duplicate_prefixes(device):
    depot = ActivationDepot(device, 0)
    ws = PhaseWorkspace.__new__(PhaseWorkspace)
    ws.device = torch.device(device)
    ws.active = ws.previous = ws.stream = None
    ws.encoder, ws.bridge = _Encoder(), nn.Linear(4, 5)
    ws.history = _Group([(ws.encoder, _everything), (ws.bridge, _everything)], depot)
    ws.history_chunk = 2
    ws.shared_images = 0
    ws.loads = {"history": 0}
    ws.buffer = torch.empty(ws.history.size + ws.history.grad_size, dtype=torch.uint8, device=device)
    ws.queue = _GradientQueue(ws.history.grad_size, depot)
    baseline = deepcopy(nn.Sequential(ws.encoder.proj, ws.bridge)).to(device, torch.bfloat16)
    clips = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2, 1, 1).repeat(3, 1, 1, 1, 1)
    indices = torch.tensor([[4, 0, 0], [4, 5, 6], [4, 5, 0]])
    clips[0, 1:] = clips[2, 2:] = 0
    try:
        out = ws.shared_images_for_batch(clips, indices, indices > 0)
        assert out.shape == (3, 3, 5) and ws.shared_images == 3
        expected = baseline(clips[1].flatten(1).to(device, torch.bfloat16))
        torch.testing.assert_close(out[1], expected.float())
        ws.buffer.zero_()
        out[(indices > 0).to(device)].sum().backward()
        ws.queue.drain()
        for i, chunk in enumerate(expected.split(2)):
            chunk.backward(
                torch.tensor([3.0, 2.0, 1.0], device=device)[2 * i : 2 * i + 2, None].expand_as(chunk),
                retain_graph=i == 0,
            )
        for item, p in zip(ws.history.items, baseline.parameters(), strict=True):
            assert item.master.grad.device.type == "cpu"
            torch.testing.assert_close(item.master.grad, p.grad.float().cpu(), rtol=0.03, atol=0.1)
        assert ws.loads["history"] == 2
        clips[0, 0] += 1
        assert ws.shared_images_for_batch(clips, indices, indices > 0) is None
    finally:
        ws.queue.close()
        depot.close()
