"""GPU-only checks for opt-in experiments, independent of any recorded material."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires SM120"
)


@pytest.mark.parametrize("m,n,k", [(19, 512, 384), (151, 256, 1024), (1033, 512, 256)])
def test_experimental_projection_orientation_and_precision(m, n, k):
    from guipilot.quant.training_kernels import mx_packed, mx_apply, mx_quant
    from tools.diagnostics.mx_w4_kernels import weight_factors, project, fold_quant

    rnd = torch.Generator(device="cuda").manual_seed(131)
    w = torch.randint(-(2**31), 2**31, (n, k // 8), device="cuda", generator=rnd, dtype=torch.int32)
    s = (torch.rand(n, k // 128, device="cuda", generator=rnd) * 0.04).bfloat16()
    s[0] = 0
    s[:, 0] = 0
    x = torch.randn(k, m, device="cuda", generator=rnd).bfloat16().t()
    dy = torch.randn(n, m, device="cuda", generator=rnd).bfloat16().t()
    x[0] = 0
    dy[0] = 0
    b, sb = mx_packed(w, s)
    bt, st = mx_packed(w, s, True)
    assert torch.equal(weight_factors(w, s), st)
    assert torch.equal(weight_factors(w, s, transpose=False), sb)
    qa, sa = mx_quant(x)
    # Materialize every group only in this small independent reference.
    codes = (((w[..., None] >> torch.arange(0, 32, 4, device="cuda")) & 15) - 8).reshape(n, k).float()
    parts = [
        qa[:, j : j + 128].float() @ codes[:, j : j + 128].T * s[:, j // 128].float() for j in range(0, k, 128)
    ]
    wanted = (sum(parts) * sa[:, None]).bfloat16()
    debug = {}
    y = project("fused", x, w, s, debug=debug)
    torch.testing.assert_close(y, wanted, rtol=0.008, atol=1.0e-5)
    assert "kind::mxf8f6f4.block_scale" in debug["kernel"].asm["ptx"]
    assert torch.equal(project("exact", x, w, s, factors=sb), mx_apply(x, b, sb))
    direct = project("packed", dy, w, s, factors=st, debug=debug)
    assert torch.equal(direct, mx_apply(dy, bt, st))
    assert "kind::mxf8f6f4.block_scale" in debug["kernel"].asm["ptx"]
    folded = dy.float() * sb
    factors = folded.abs().amax(1).clamp(min=1.0e-30) * (1.0 / 448.0)
    q, qs = fold_quant(dy, sb)
    assert torch.equal(qs, factors)
    ref = (folded * factors.reciprocal()[:, None]).to(torch.float8_e4m3fn)
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
    reused = project("reuse", dy, b, None, factors=sb, debug=debug)
    expected = (ref.float() @ b.float() * factors[:, None]).bfloat16()
    torch.testing.assert_close(reused, expected, rtol=0.008, atol=2.0e-5)
    assert "kind::mxf8f6f4.block_scale" in debug["kernel"].asm["ptx"]


@pytest.mark.parametrize("mode", ["reuse", "fused", "exact"])
def test_trial_scope_preserves_lora_and_does_not_hold_nograd_weights(mode):
    from guipilot.models.qwen_lora import LoRALinear
    from guipilot.training import frozen_compute as fc
    from tools.diagnostics.mx_w4_trials import experiment
    from tools.diagnostics.mx_w4_kernels import project
    from guipilot.quant.training_kernels import mx_packed, mx_apply

    original = fc._FrozenProjection
    gen = torch.Generator(device="cuda").manual_seed(17)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    n, k = 512, 256
    layer = LoRALinear(torch.nn.Linear(k, n, bias=False, **kw), rank=8)
    layer.weight = None
    w = layer.weight_packed = torch.randint(
        -(2**31), 2**31, (n, k // 8), generator=gen, dtype=torch.int32, device="cuda"
    )
    s = layer.weight_scale = torch.rand(n, k // 128, generator=gen, **kw)
    engine = fc.FrozenCompute("mxfp8")
    engine.attach(layer)
    x = torch.randn(2, 19, k, generator=gen, requires_grad=True, **kw)
    dy = torch.randn(2, 19, n, generator=gen, **kw)
    try:
        with experiment(mode) as stats:
            with torch.no_grad():
                y0 = layer(x)
            assert stats["saved_tensors"] == stats["saved_live"] == 0
            y = layer(x)
            assert torch.equal(y, y0)
            assert stats["saved_live"] == (n * k if mode == "reuse" else 0)
            y.backward(dy)
            assert stats["saved_live"] == 0 and stats["dx"] == 1
            assert layer.lora_b.grad.abs().max() > 0
            if mode == "reuse":
                b, sb = mx_packed(w, s)
                expected = project("reuse", dy.flatten(0, 1), b, None, factors=sb)
            else:
                expected = mx_apply(dy.flatten(0, 1), *mx_packed(w, s, True))
            assert torch.equal(expected, x.grad.flatten(0, 1))
        assert fc._FrozenProjection is original
    finally:
        engine.close()
