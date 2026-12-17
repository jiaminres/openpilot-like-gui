"""CPU contract oracles and opt-in, bounded actual-FLA CUDA comparisons.

GUIPILOT_RUN_DYNAMIC_NORM_GATE_CUDA=1 is required before any FLA import/GPU
availability query. This candidate is not enabled in native or training code.
"""
import os
import subprocess
import sys

import pytest
import torch

from guipilot.training import dynamic_norm_gate as kernel_module
from guipilot.training.dynamic_norm_gate import (
    dynamic_norm_gate,
    dynamic_norm_gate_backward,
    dynamic_norm_gate_forward,
    reference_dynamic_norm_gate,
)


CUDA = pytest.mark.skipif(
    os.environ.get("GUIPILOT_RUN_DYNAMIC_NORM_GATE_CUDA") != "1" or not torch.cuda.is_available(),
    reason="actual-FLA norm-gate checks require explicit GPU ownership",
)


def _strided(values):
    storage = torch.empty((*values.shape[:-1], values.shape[-1] * 2), dtype=values.dtype, device=values.device)
    storage[..., ::2].copy_(values)
    return storage[..., ::2]


def _formula(x, gate, weight, dy, eps):
    # FLA input_guard also makes strided inputs/upstream feedback contiguous
    # before FP32 work. CPU sigmoid may choose a different SIMD path for a
    # strided view, so preserve that layout contract in the independent oracle.
    xf, gf, wf, df = (value.detach().contiguous().float() for value in (x, gate, weight, dy))
    inv = 1. / (xf.square().mean(-1, keepdim=True) + eps).sqrt()
    xhat = xf * inv
    sigmoid = gf.sigmoid()
    y = ((xhat * wf) * gf * sigmoid).to(x.dtype)
    dg = (df * (xhat * wf) * (sigmoid + gf * sigmoid * (1 - sigmoid))).to(gate.dtype)
    gated_dy = df * gf * sigmoid
    z = gated_dy * wf
    dx = ((z - xhat * (xhat * z).mean(-1, keepdim=True)) * inv).to(x.dtype)
    dw = (gated_dy * xhat).reshape(-1, x.shape[-1]).sum(0).to(weight.dtype)
    return y, dx, dg, dw


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [1, 17, 32, 128, 511, 512])
@pytest.mark.parametrize("strided", [False, True])
def test_cpu_explicit_fla_formula_all_three_gradients(dtype, d, strided):
    torch.manual_seed(620)
    values = [torch.randn(2, 3, d, dtype=dtype), torch.randn(2, 3, d, dtype=dtype),
              torch.randn(d, dtype=torch.float32)]
    xs = [(_strided(value) if strided else value).requires_grad_() for value in values]
    dy = _strided(torch.randn_like(xs[0]))
    before = [value.detach().clone() for value in (*xs, dy)]
    y = reference_dynamic_norm_gate(*xs, eps=3e-5)
    grads = torch.autograd.grad(y, xs, dy)
    for actual, expected in zip((y, *grads), _formula(*xs, dy, 3e-5), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.is_contiguous()
    for value, saved in zip((*xs, dy), before, strict=True):
        torch.testing.assert_close(value, saved, rtol=0, atol=0)
    assert y.data_ptr() != xs[0].data_ptr()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("value", [0., 1e-8, 1e-4, 10.])
def test_cpu_zero_tiny_large_rows_and_extreme_finite_gates(dtype, value):
    x = torch.full((3, 17), value, dtype=dtype, requires_grad=True)
    gate = torch.tensor([-50., -.5, 50.], dtype=dtype).view(3, 1).expand(3, 17).clone().requires_grad_()
    w = torch.ones(17, dtype=dtype, requires_grad=True)
    dy = torch.full_like(x, .125)
    y = reference_dynamic_norm_gate(x, gate, w)
    grads = torch.autograd.grad(y, (x, gate, w), dy)
    for actual, expected in zip((y, *grads), _formula(x, gate, w, dy, 1e-6), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.isfinite(actual).all()
    if value == 0:
        assert not torch.count_nonzero(y)
        assert not torch.count_nonzero(grads[1]) and not torch.count_nonzero(grads[2])
        assert torch.count_nonzero(grads[0][1:]) == grads[0][1:].numel()


def test_cpu_gate_order_and_unrounded_activation_are_part_of_contract():
    torch.manual_seed(621)
    x = torch.randn(3, 17, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(17, dtype=x.dtype, requires_grad=True)
    y = reference_dynamic_norm_gate(x, gate, weight)
    gated = x.float() * torch.nn.functional.silu(gate.float())
    gate_before_norm = (gated * (gated.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight.float()).to(x.dtype)
    assert not torch.equal(y, gate_before_norm)
    dy = torch.randn_like(x)
    _, actual_dg, _ = torch.autograd.grad(y, (x, gate, weight), dy)
    xf, gf = x.float(), gate.float()
    rounded = (xf * (xf.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight.float()).to(x.dtype).float()
    sigmoid = gf.sigmoid()
    rounded_dg = (dy.float() * rounded * (sigmoid + gf * sigmoid * (1 - sigmoid))).to(x.dtype)
    assert not torch.equal(actual_dg, rounded_dg), "fixture must detect using rounded forward activation in gate backward"


@pytest.mark.parametrize("value", [None, 0., 1e-5])
def test_cpu_first_derivative_matches_independent_full_precision_autograd(value):
    torch.manual_seed(625)
    data = [torch.randn(2, 3, 17), torch.randn(2, 3, 17), torch.randn(17)]
    if value is not None:
        data[0].fill_(value)
    xs, references = ([value.clone().requires_grad_() for value in data] for _ in range(2))
    y = reference_dynamic_norm_gate(*xs, eps=3e-5)
    x, gate, weight = references
    expected = x * (x.square().mean(-1, keepdim=True) + 3e-5).rsqrt() * weight * torch.nn.functional.silu(gate)
    seed = torch.randn_like(y)
    actual_grads = torch.autograd.grad(y, xs, seed)
    expected_grads = torch.autograd.grad(expected, references, seed)
    for actual, reference in zip((y, *actual_grads), (expected, *expected_grads), strict=True):
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("shape", [(17,), (0, 17), (2, 0, 17)])
def test_cpu_vector_and_empty_leading_dimensions(shape):
    x = torch.randn(shape, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    w = torch.ones(17, requires_grad=True)
    y = reference_dynamic_norm_gate(x, g, w)
    grads = torch.autograd.grad(y, (x, g, w), torch.ones_like(y))
    assert y.shape == grads[0].shape == grads[1].shape == x.shape
    assert grads[2].shape == w.shape
    if not x.numel():
        assert torch.count_nonzero(grads[2]) == 0


def test_cpu_weight_gradient_uses_normal_autograd_accumulation_and_existing_grad_root():
    torch.manual_seed(622)
    weight = torch.nn.Parameter(torch.randn(17))
    weight.grad = torch.zeros_like(weight)
    pointer, version = weight.grad.data_ptr(), weight.detach().clone()
    expected = torch.zeros_like(weight)
    touched = []
    hook = weight.register_post_accumulate_grad_hook(lambda parameter: touched.append(parameter.grad.data_ptr()))
    for _ in range(3):
        x, g, dy = (torch.randn(2, 3, 17) for _ in range(3))
        y = reference_dynamic_norm_gate(x, g, weight)
        expected.add_(_formula(x, g, weight, dy, 1e-6)[3])
        y.backward(dy)
        assert weight.grad.data_ptr() == pointer
    hook.remove()
    assert touched == [pointer] * 3
    torch.testing.assert_close(weight.grad, expected, rtol=0, atol=0)
    torch.testing.assert_close(weight, version, rtol=0, atol=0)


def test_cpu_first_order_only_and_saved_input_version_checks():
    x, g = (torch.randn(2, 17, requires_grad=True) for _ in range(2))
    w = torch.ones(17, requires_grad=True)
    y = reference_dynamic_norm_gate(x, g, w)
    dy = torch.ones_like(y, requires_grad=True)
    dx, = torch.autograd.grad(y, x, dy, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice|does not require grad|not have been used"):
        torch.autograd.grad(dx.sum(), (x, dy))
    y = reference_dynamic_norm_gate(x, g, w)
    with torch.no_grad():
        w.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


@pytest.mark.parametrize("rows", [0, 1, 15, 16, 17, 255, 2048, 2049, 32768 * 48, 10**9])
@pytest.mark.parametrize("cap", [1, 17, 170, 256])
def test_cpu_weight_partial_plan_is_bounded_and_covers_rows_exactly(rows, cap):
    parts, per_part = kernel_module._partial_plan(rows, cap)
    assert parts <= cap <= 256
    if not rows:
        assert (parts, per_part) == (0, 0)
    else:
        assert parts > 0 and per_part > 0
        # Each partition owns [i*per_part,min((i+1)*per_part,rows)).
        assert sum(max(0, min((i+1) * per_part, rows) - i * per_part) for i in range(parts)) == rows
        assert parts * 128 * 4 <= 256 * 128 * 4
        if rows >= 32768 * 48:
            assert parts * 128 * 4 < ((rows+15) // 16) * 128 * 4


@pytest.mark.parametrize("rows,cap", [(-1, 2), (True, 2), (1.5, 2), (2, 0), (2, 257), (2, True)])
def test_cpu_invalid_partial_plan(rows, cap):
    with pytest.raises(ValueError):
        kernel_module._partial_plan(rows, cap)


@pytest.mark.parametrize("eps", [0., -1., False, float("nan"), float("inf"), 1e-100, 1e100, "bad"])
def test_cpu_rejects_invalid_epsilon(eps):
    with pytest.raises(ValueError, match="eps"):
        reference_dynamic_norm_gate(torch.ones(2, 17), torch.ones(2, 17), torch.ones(17), eps=eps)


@pytest.mark.parametrize("case", ["scalar", "empty_features", "too_wide", "gate_shape", "gate_dtype", "weight_shape", "weight_dtype", "sparse", "not_tensor"])
def test_cpu_rejects_unsupported_inputs(case):
    x, g, w = torch.ones(2, 17), torch.ones(2, 17), torch.ones(17)
    if case == "scalar":
        x = g = torch.ones(())
    elif case == "empty_features":
        x = g = torch.ones(2, 0)
    elif case == "too_wide":
        x = g = torch.ones(2, 513)
    elif case == "gate_shape":
        g = torch.ones(1, 17)
    elif case == "gate_dtype":
        g = g.half()
    elif case == "weight_shape":
        w = w.unsqueeze(0)
    elif case == "weight_dtype":
        w = w.double()
    elif case == "sparse":
        x = x.to_sparse()
    else:
        w = None
    with pytest.raises((ValueError, TypeError)):
        reference_dynamic_norm_gate(x, g, w)


def test_cuda_only_api_has_no_cpu_fallback_or_unknown_configuration_guessing():
    x, g, w = torch.ones(2, 17), torch.ones(2, 17), torch.ones(17)
    for fn in (dynamic_norm_gate, dynamic_norm_gate_forward):
        with pytest.raises(ValueError, match="CUDA"):
            fn(x, g, w)
    with pytest.raises(ValueError, match="CUDA"):
        dynamic_norm_gate_backward(x, g, w, torch.ones(2), x)
    with pytest.raises(TypeError, match="unexpected keyword"):
        reference_dynamic_norm_gate(x, g, w, group_size=4)
    with pytest.raises(TypeError, match="unexpected keyword"):
        reference_dynamic_norm_gate(x, g, w, bias=torch.ones(17))


def test_module_and_cpu_oracle_do_not_import_fla_or_initialize_cuda():
    result = subprocess.run([
        sys.executable, "-c", "import torch,sys; from guipilot.training.dynamic_norm_gate import reference_dynamic_norm_gate; "
        "x=torch.randn(2,17,requires_grad=True); g=torch.randn_like(x,requires_grad=True); w=torch.ones(17,requires_grad=True); "
        "reference_dynamic_norm_gate(x,g,w).sum().backward(); assert not torch.cuda.is_initialized(); "
        "assert not any(n=='fla' or n.startswith('fla.') for n in sys.modules)",
    ], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [17, 32, 128])
@pytest.mark.parametrize("strided", [False, True])
def test_cuda_forward_rstd_backward_matches_actual_fla(dtype, d, strided):
    from fla.modules.fused_norm_gate import layer_norm_gated_bwd, layer_norm_gated_fwd

    torch.manual_seed(623)
    values = [torch.randn(2, 129, d, dtype=dtype, device="cuda"),
              torch.randn(2, 129, d, dtype=dtype, device="cuda"),
              torch.randn(d, dtype=torch.float32, device="cuda")]
    xs = [(_strided(value) if strided else value).requires_grad_() for value in values]
    dy = _strided(torch.randn_like(xs[0]))
    xf, gf, wf = (value.contiguous() for value in xs)
    ey, _, erstd, saved_x = layer_norm_gated_fwd(xf.reshape(-1, d), gf.reshape(-1, d), wf,
        None, activation="silu", eps=3e-5, is_rms_norm=True)
    edx, edg, edw, _, _ = layer_norm_gated_bwd(dy.contiguous().reshape(-1, d), saved_x,
        gf.reshape(-1, d), wf, None, activation="silu", eps=3e-5,
        rstd=erstd, is_rms_norm=True, x_dtype=xf.dtype)
    y, rstd = dynamic_norm_gate_forward(*xs, eps=3e-5)
    grads = dynamic_norm_gate_backward(*xs, rstd, dy)
    ag_y = dynamic_norm_gate(*xs, eps=3e-5)
    ag_grads = torch.autograd.grad(ag_y, xs, dy)
    torch.cuda.synchronize()
    atol, rtol = ((5e-5, 5e-5) if dtype == torch.float32 else
                  (3e-2, 3e-2) if dtype == torch.bfloat16 else (4e-3, 7e-3))
    torch.testing.assert_close(rstd.reshape(-1), erstd, atol=3e-6, rtol=3e-6)
    expected = (ey.reshape_as(y), edx.reshape_as(y), edg.reshape_as(y), edw)
    for actual, reference in zip((y, *grads), expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    for actual, reference in zip((ag_y, *ag_grads), expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)


@CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_zero_tiny_large_rows_and_regular_parameter_grad_accumulation(dtype):
    from fla.modules import FusedRMSNormGated

    torch.manual_seed(624)
    native = FusedRMSNormGated(128, eps=1e-6, activation="silu", device="cuda", dtype=dtype)
    candidate_weight = torch.nn.Parameter(native.weight.detach().clone())
    candidate_weight.grad = torch.zeros_like(candidate_weight)
    grad_pointer = candidate_weight.grad.data_ptr()
    for rows in (17, 8193):
        values = [torch.randn(rows, 128, dtype=dtype, device="cuda") for _ in range(2)]
        values[0][:3].zero_()
        values[0][3:6].mul_(1e-8)
        actual_inputs = [value.clone().requires_grad_() for value in values]
        expected_inputs = [value.clone().requires_grad_() for value in values]
        y = dynamic_norm_gate(*actual_inputs, candidate_weight)
        ey = native(*expected_inputs)
        dy = _strided(torch.randn_like(y))
        actual_inputs[0].retain_grad()
        expected_inputs[0].retain_grad()
        y.backward(dy)
        ey.backward(dy)
        torch.cuda.synchronize()
        atol, rtol = ((5e-3, 1e-4) if dtype == torch.float32 else (1., 4e-2))
        torch.testing.assert_close(y, ey, atol=atol, rtol=rtol)
        for a, e in zip(actual_inputs, expected_inputs, strict=True):
            torch.testing.assert_close(a.grad, e.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(candidate_weight.grad, native.weight.grad, atol=atol, rtol=rtol)
        assert candidate_weight.grad.data_ptr() == grad_pointer


@CUDA
def test_cuda_runtime_rows_eps_and_partition_counts_reuse_compiled_kernels():
    device = torch.cuda.current_device()
    counts = None
    for rows in (1, 15, 16, 17, 2047, 2048, 2049, 65537):
        x = torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        gate = torch.randn_like(x, requires_grad=True)
        weight = torch.ones(128, dtype=x.dtype, device=x.device, requires_grad=True)
        y = dynamic_norm_gate(x, gate, weight, eps=3e-5 if rows % 2 else 1e-6)
        torch.autograd.grad(y, (x, gate, weight), torch.ones_like(y))
        torch.cuda.synchronize()
        current = tuple(len(kernel.device_caches[device][0])
                        for kernel in (kernel_module._forward, kernel_module._backward, kernel_module._reduce_weight))
        if counts is None:
            counts = current
        assert current == counts, "runtime rows/eps/partition extents unexpectedly created kernel variants"


@CUDA
def test_cuda_backward_tensor_workspace_is_bounded_not_one_partial_per_tile():
    x = torch.randn(65537, 128, dtype=torch.bfloat16, device="cuda")
    gate, weight, dy = torch.randn_like(x), torch.ones(128, dtype=x.dtype, device=x.device), torch.randn_like(x)
    _, rstd = dynamic_norm_gate_forward(x, gate, weight)
    grads = dynamic_norm_gate_backward(x, gate, weight, rstd, dy)
    del grads
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    grads = dynamic_norm_gate_backward(x, gate, weight, rstd, dy)
    torch.cuda.synchronize()
    assert len(grads) == 3
    bound = 2 * x.numel() * x.element_size() + 256 * 128 * 4 + weight.numel() * weight.element_size()
    assert torch.cuda.max_memory_allocated() - start <= bound + 2**20


@CUDA
def test_cuda_empty_and_first_order_only():
    x = torch.empty(2, 0, 128, device="cuda", requires_grad=True)
    g = torch.empty_like(x, requires_grad=True)
    w = torch.ones(128, device="cuda", requires_grad=True)
    y = dynamic_norm_gate(x, g, w)
    dx, dg, dw = torch.autograd.grad(y, (x, g, w), torch.ones_like(y))
    assert dx.shape == dg.shape == x.shape and torch.count_nonzero(dw) == 0
    x = torch.randn(2, 128, device="cuda", requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    seed = torch.ones_like(x, requires_grad=True)
    dx, = torch.autograd.grad(dynamic_norm_gate(x, g, w), x, seed, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice|does not require grad|not have been used"):
        torch.autograd.grad(dx.sum(), (x, seed))
