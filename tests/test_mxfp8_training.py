"""Frozen MXFP8 projection and cache regression tests."""
import copy
import sys

import pytest
import torch

from guipilot.models.qwen_lora import LoRALinear
from guipilot.quant.packed_base import unpack_weight
from guipilot.recorder.training_ui import compute_status
from guipilot.training.frozen_compute import FrozenCompute, geometry, validate_backend


def test_projection_geometry_is_not_a_mining_gate():
    for k, n in ((1152, 3456), (3456, 1152), (1152, 1152), (1152, 4304), (4304, 1152)):
        plan = geometry(k, n, True)
        assert plan.k % 128 == plan.n % 128 == 0
        assert plan.k - k == (48 if k == 4304 else 0)
        assert plan.n - n == (48 if n == 4304 else 0)
    assert geometry(5120, 17408, False)
    assert geometry(384, 256, False)
    assert geometry(48, 5120, False) is None
    assert geometry(5120, 48, False) is None


def test_reject_old_backend_and_ignore_archived_gateway_status():
    from guipilot.training.config import TrainingRuntimeConfig
    from guipilot.training.cli import build_arg_parser
    assert TrainingRuntimeConfig().frozen_compute == "mxfp8"
    assert build_arg_parser().parse_args([]).frozen_compute == "mxfp8"
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--frozen-compute", "bf16"])
    with pytest.raises(ValueError):
        FrozenCompute("pearl")
    with pytest.raises(ValueError):
        TrainingRuntimeConfig(frozen_compute="pearl").validate()
    with pytest.raises(ValueError):
        validate_backend("pearl", torch.device("cuda"), None, probe_gpu=False)
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--frozen-compute", "pearl"])
    metrics = dict(frozen_compute="pearl", pearl_counts={"queued":23}, compute_launch_id="old")
    assert compute_status(metrics, live=False) == ""
    metrics["frozen_compute"] = "mxfp8"
    assert "等待" in compute_status(metrics, live=True, launch_id="new")
    assert compute_status(metrics, live=True, launch_id="old") == "MXFP8"
    assert compute_status(metrics, live=False) == "上次 · MXFP8"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA"))])
def test_qda_both_orientations_and_autograd(device):
    torch.manual_seed(668)
    packed = torch.randint(-2**31, 2**31, (64, 128), device=device, dtype=torch.int32)
    scales = torch.rand(64, 8, device=device).bfloat16()
    shifts = torch.arange(0, 32, 4, device=device)
    codes = ((packed[..., None] >> shifts) & 15) - 8
    reference = (codes.view(64, 8, 128) * scales[..., None]).view(64, 1024)
    for transpose in (True, False):
        assert torch.equal(unpack_weight(packed, scales, transpose=transpose),
                           reference.T if transpose else reference)
    layer = LoRALinear(torch.nn.Linear(1024, 64, bias=False, device=device, dtype=torch.bfloat16), rank=4)
    layer.weight = None
    layer.weight_packed, layer.weight_scale = packed, scales
    backend = FrozenCompute("mxfp8")  # narrow gates keep native precision
    backend.attach(layer)
    x = torch.randn((2, 8, 1024), device=device, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert torch.equal(y, x @ reference.T)
    y.float().sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(y) @ reference)
    assert layer.lora_b.grad.count_nonzero()


@pytest.mark.skipif(not torch.cuda.device_count() or torch.cuda.get_device_capability() != (12, 0),
                    reason="training MMA is SM120 only")
def test_mx_vision_padding_gradients_and_instruction():
    from guipilot.quant.training_kernels import mx_linear
    x = torch.randn((35, 1152), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer = LoRALinear(torch.nn.Linear(1152, 4304, device="cuda", dtype=x.dtype),
                       rank=3, role="vision_mlp")
    compute = FrozenCompute("mxfp8")
    compute.attach(layer)
    y = layer(x)
    assert y.shape == (35, 4304) and torch.isfinite(y).all()
    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.isfinite(x.grad).all() and layer.weight.grad is None
    assert (x.grad - dy @ layer.weight).float().norm() / x.grad.float().norm() < .08
    debug = {}
    mx_linear(x.detach(), layer.weight, inspect=debug)
    assert "kind::mxf8f6f4.block_scale" in debug["kernel"].asm["ptx"]


@pytest.mark.skipif(not torch.cuda.device_count() or torch.cuda.get_device_capability() != (12, 0),
                    reason="training MMA is SM120 only")
@pytest.mark.parametrize("transpose", [False, True])
def test_direct_w4_mx_projection_matches_bf16_intermediate_bit_for_bit(transpose):
    from guipilot.quant.training_kernels import mx_linear, mx_packed, mx_quant
    p = torch.randint(-2**31, 2**31, (1536, 128), device="cuda", dtype=torch.int32)
    s = torch.rand(1536, 8, device="cuda").bfloat16() * .005
    s[:4] = 0
    w = unpack_weight(p, s, transpose=transpose)
    a, sa = mx_packed(p, s, transpose=transpose)
    b, sb = mx_quant(w)
    assert sa.dtype == torch.float32 and sa.shape == (w.shape[0],)
    torch.testing.assert_close(sa, w.float().abs().amax(1).clamp_min(1.e-30) / 448., atol=0, rtol=2.e-7)
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) and torch.equal(sa, sb)
    x = torch.randn(37, w.shape[1], dtype=torch.bfloat16, device="cuda")
    engine = FrozenCompute("mxfp8")
    y = engine.multiply(x, p, s, vision=False, transpose=transpose)
    assert torch.equal(y, mx_linear(x, w))
    assert engine.counts["mx_fused_w4"] == 1


@pytest.mark.skipif(not torch.cuda.device_count() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("m,n,k,expected", [
    (129, 512, 512, (64, 64, 0)),
    (257, 1152, 512, (64, 128, 0)),
    (1025, 512, 512, (128, 128, 0)),
    (8193, 384, 4096, (128, 128, 32)),
    (8773, 640, 4096, (128, 128, 32)),
])
def test_tile_selection_and_partial_band_match_original_mma(m, n, k, expected):
    from guipilot.quant.training_kernels import _mx_mm, mx_apply, mx_quant
    torch.manual_seed(13)
    x = torch.randn((m,k), device="cuda", dtype=torch.bfloat16)
    a, sa = mx_quant(x)
    b, sb = mx_quant(torch.randn((n,k), device="cuda", dtype=x.dtype))
    orig = x.new_empty(m, n)
    _mx_mm[((m+63)//64, (n+127)//128)](a, sa, b, sb, orig, m, n, k, 64, 128, 128,
                                        num_warps=4, num_stages=2)
    inspect = {}
    got = mx_apply(x, b, sb, inspect=inspect)
    assert (*inspect["tile"][:2], inspect["group"]) == expected
    assert "kind::mxf8f6f4.block_scale" in inspect["kernel"].asm["ptx"]
    assert torch.equal(got, orig)


def test_default_cache_bounds_large_projections_without_touching_meta_storage(monkeypatch):
    monkeypatch.delenv("GUIPILOT_MX_SCALE_CACHE_MIB", raising=False)
    engine = FrozenCompute("mxfp8")
    packed = torch.empty((17408, 5120//8), dtype=torch.int32, device="meta")
    scale = torch.empty((17408, 5120//128), dtype=torch.bfloat16, device="meta")
    cached, source = engine.cache.get(("w", False), packed, scale)
    assert cached is None and source[0] is packed
    stats = engine.metrics()["mx_weight_cache"]
    assert stats["limit_bytes"] == 256 << 20 and "large_skips" not in stats
    assert not stats["bytes"] and not stats["entries"]
    assert not {"lottery", "step_lottery", "fraction"} & engine.metrics()["training_flops"].keys()
    engine.close()


def test_owner_keys_follow_store_not_recycled_gpu_slots_and_obey_limit():
    from guipilot.training.frozen_compute import _ScaleCache

    class Store:
        def __init__(self):
            self.values = {f"{name}.weight": torch.ones(32, 32) for name in ("a", "b")}

        def tensor(self, name):
            return self.values[name]

    cache = _ScaleCache(3 * 32 * 4)
    store = Store()
    layer = torch.nn.Linear(32, 32)
    slot = torch.empty(32, 32)
    for name in ("a", "b"):
        cache.bind(name, layer, store)
        for transpose in (False, True):
            key = (name, transpose)
            cached, sources = cache.get(key, slot, None)
            assert cached is None
            cache.put(key, sources, torch.full((32,), len(cache.entries), dtype=torch.float32))
    assert cache.size == cache.limit and cache.stats["budget_skips"] == 1
    slot.fill_(123)
    for key, expected in [(("a", False), 0), (("a", True), 1), (("b", False), 2)]:
        cached, _ = cache.get(key, slot, None)
        assert cached.eq(expected).all()
    store.tensor("a.weight").mul_(2)
    assert cache.get(("a", False), slot, None)[0] is None
    store.values["b.weight"] = store.values["b.weight"].clone()
    assert cache.get(("b", False), slot, None)[0] is None
    assert cache.size == 32 * 4 and cache.stats["invalidations"] == 2
    cache.clear()
    assert cache.size == 0 and not cache.sources and not cache.entries


def test_cache_budget_disable_and_single_training_backend(monkeypatch):
    monkeypatch.setenv("GUIPILOT_MX_SCALE_CACHE_MIB", "0")
    backend = FrozenCompute("mxfp8")
    assert not backend.cache.limit
    assert backend.cache.get(("text", False), torch.empty(10), None) == (None, None)
    monkeypatch.setenv("GUIPILOT_MX_SCALE_CACHE_MIB", "-1")
    with pytest.raises(ValueError, match="CACHE_MIB"):
        FrozenCompute("mxfp8")
    with pytest.raises(ValueError, match="MXFP8"):
        FrozenCompute("bf16")


@pytest.mark.skipif(not torch.cuda.device_count() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("kind", ["packed", "vision", "square"])
def test_cached_checkpoint_fwd_dx_and_lora_match_exactly_across_updates(kind):
    torch.manual_seed(99)
    n, k = (4304, 1152) if kind == "vision" else ((512, 512) if kind == "square" else (512, 768))
    layer = LoRALinear(torch.nn.Linear(k, n, device="cuda", dtype=torch.bfloat16), rank=8,
                       role="vision_mlp" if kind == "vision" else "attention")
    torch.nn.init.normal_(layer.lora_b, std=.01)
    if kind != "vision":
        layer.weight = None
        layer.weight_packed = torch.randint(-2**31, 2**31, (n, k//8), dtype=torch.int32, device="cuda")
        layer.weight_scale = torch.rand(n, k//128, device="cuda").bfloat16() * .005
        layer.weight_scale[::7] = 0
    reference = copy.deepcopy(layer)
    before = set(sys.modules)
    hot, cold = FrozenCompute("mxfp8", cache_bytes=4<<20), FrozenCompute("mxfp8", cache_bytes=0)
    hot.attach(layer)
    cold.attach(reference)
    keys = list(layer.state_dict())
    try:
        for index, rows in enumerate((33, 1050, 19)):
            x = (torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * (8**index)).requires_grad_()
            dy = torch.randn(rows, n, device="cuda", dtype=x.dtype)
            with torch.no_grad():
                first = layer(x)
            out, ref = layer(x), reference(x)
            assert torch.equal(out, first) and torch.equal(out, ref)
            grads = torch.autograd.grad(out, (x, layer.lora_a, layer.lora_b), dy)
            expected = torch.autograd.grad(ref, (x, reference.lora_a, reference.lora_b), dy)
            for a, b in zip(grads, expected, strict=True):
                assert torch.isfinite(a).all() and torch.equal(a, b)
            with torch.no_grad():
                for m in (layer, reference):
                    m.lora_b.add_(grads[2], alpha=-1.e-5)
                    if index == 1:
                        (m.weight if kind == "vision" else m.weight_scale).mul_(.0625)
        stats = hot.metrics()["mx_weight_cache"]
        assert stats["entries"] == 2 and stats["invalidations"] == 2
        assert stats["dx_hits"] == 1 and stats["forward_hits"] == 4
        assert list(layer.state_dict()) == keys
        assert not any("pearl" in name for name in set(sys.modules) - before)
        assert cold.cache.size == 0
    finally:
        hot.close()
        cold.close()
    assert not hot.cache.size and not hasattr(layer, "frozen_compute")
