"""Rounded-output CPU oracles and explicitly opt-in actual FLA CUDA checks.

Set GUIPILOT_RUN_DYNAMIC_L2NORM_CUDA=1 only after obtaining GPU ownership.
Default collection neither imports FLA nor asks CUDA whether it is available.
"""
import os
import subprocess
import sys

import pytest
import torch

from guipilot.training import dynamic_l2norm as kernel_module
from guipilot.training.dynamic_l2norm import (
    dynamic_l2norm,
    dynamic_l2norm_backward,
    dynamic_l2norm_forward,
    reference_dynamic_l2norm,
)


CUDA = pytest.mark.skipif(
    os.environ.get("GUIPILOT_RUN_DYNAMIC_L2NORM_CUDA") != "1" or not torch.cuda.is_available(),
    reason="actual FLA checks require explicit GPU ownership",
)


def _formula(x, dy, eps):
    # Independent explicit formula, not native autograd of an ideal norm.
    xf = x.detach().float()
    inv = 1. / torch.sqrt(torch.sum(xf.square(), dim=-1, keepdim=True) + eps)
    y = (xf * inv).to(x.dtype)
    yf, df = y.float(), dy.float()
    dx = (df * inv - (df * yf).sum(-1, keepdim=True) * yf * inv).to(x.dtype)
    return y, dx


def _strided(values):
    backing = torch.empty((*values.shape[:-1], values.shape[-1] * 2), dtype=values.dtype, device=values.device)
    backing[..., ::2].copy_(values)
    return backing[..., ::2]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [1, 17, 32, 128, 511, 512])
@pytest.mark.parametrize("strided", [False, True])
def test_cpu_reference_explicit_rounded_y_forward_and_gradient(dtype, d, strided):
    torch.manual_seed(301)
    values = torch.randn(2, 3, d, dtype=dtype)
    x = (_strided(values) if strided else values).requires_grad_()
    seed = _strided(torch.randn_like(values))
    original, original_seed = x.detach().clone(), seed.clone()
    y = reference_dynamic_l2norm(x, eps=3e-5)
    dx, = torch.autograd.grad(y, x, seed)
    expected_y, expected_dx = _formula(x, seed, 3e-5)
    torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
    torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    torch.testing.assert_close(seed, original_seed, rtol=0, atol=0)
    assert y.is_contiguous() and dx.is_contiguous()
    assert y.data_ptr() != x.data_ptr() and dx.data_ptr() not in (x.data_ptr(), y.data_ptr())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("value", [0., 1e-8, 1e-4, 10.])
def test_cpu_zero_tiny_and_large_rows_have_no_implicit_padding_mask(dtype, value):
    x = torch.full((2, 17), value, dtype=dtype, requires_grad=True)
    dy = torch.full_like(x, .125)
    y = reference_dynamic_l2norm(x)
    dx, = torch.autograd.grad(y, x, dy)
    ey, edx = _formula(x, dy, 1e-6)
    torch.testing.assert_close(y, ey, rtol=0, atol=0)
    torch.testing.assert_close(dx, edx, rtol=0, atol=0)
    assert torch.isfinite(y).all() and torch.isfinite(dx).all()
    if value == 0:
        assert torch.count_nonzero(y) == 0
        assert torch.count_nonzero(dx) == dx.numel()
        torch.testing.assert_close(dx, torch.full_like(dx, 125.), rtol=.005, atol=.001)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cpu_normalize_after_repeat_preserves_each_head_feedback(dtype):
    torch.manual_seed(302)
    source = torch.randn(2, 3, 2, 17, dtype=dtype, requires_grad=True)
    repeated = source.repeat_interleave(3, dim=2)
    y = reference_dynamic_l2norm(repeated)
    seed = torch.randn_like(y)
    dx, = torch.autograd.grad(y, source, seed)
    _, drepeated = _formula(repeated, seed, 1e-6)
    # RepeatInterleave's own ordinary-autograd gradient accumulation remains
    # outside the normalization, including its input-dtype rounding policy.
    expected, = torch.autograd.grad(repeated, source, drepeated)
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)


def test_cpu_contract_is_rounded_y_not_unrounded_ideal_derivative():
    x = torch.tensor([[.75, -.23, .11, .94, -.62]], dtype=torch.bfloat16, requires_grad=True)
    dy = torch.tensor([[.13, -.38, .82, .63, .47]], dtype=x.dtype)
    actual, = torch.autograd.grad(reference_dynamic_l2norm(x), x, dy)
    xf = x.float()
    ideal = (xf / torch.sqrt(xf.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
    ideal_grad, = torch.autograd.grad(ideal, x, dy)
    assert not torch.equal(actual, ideal_grad), "fixture must detect replacing FLA's rounded-y backward"


@pytest.mark.parametrize("shape", [(17,), (0, 17), (2, 0, 17)])
def test_cpu_vector_and_empty_leading_dimensions(shape):
    x = torch.zeros(shape, requires_grad=True)
    y = reference_dynamic_l2norm(x)
    dx, = torch.autograd.grad(y, x, torch.ones_like(x))
    assert y.shape == dx.shape == x.shape
    assert y.dtype == dx.dtype == x.dtype
    if x.numel():
        torch.testing.assert_close(dx, torch.full_like(dx, 1000.), rtol=1e-6, atol=0)


def test_cpu_first_order_only_and_saved_values_immutable():
    x = torch.randn(2, 17, requires_grad=True)
    y = reference_dynamic_l2norm(x)
    seed = torch.ones_like(y, requires_grad=True)
    dx, = torch.autograd.grad(y, x, seed, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice|does not require grad|not have been used"):
        torch.autograd.grad(dx.sum(), (x, seed))

    y = reference_dynamic_l2norm(x)
    with torch.no_grad():
        y.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


@pytest.mark.parametrize("eps", [False, 0., -1., float("inf"), float("nan"), 1e-100, 1e100, "1e-6"])
def test_cpu_rejects_invalid_epsilon(eps):
    with pytest.raises(ValueError, match="eps"):
        reference_dynamic_l2norm(torch.zeros(2, 17), eps=eps)


@pytest.mark.parametrize("x,error", [
    (None, TypeError), (torch.zeros(()), ValueError), (torch.zeros(2, 0), ValueError),
    (torch.zeros(2, 513), ValueError), (torch.zeros(2, 17, dtype=torch.float64), ValueError),
    (torch.zeros(2, 17, dtype=torch.int32), ValueError), (torch.eye(3).to_sparse(), ValueError),
])
def test_cpu_input_validation(x, error):
    with pytest.raises(error):
        reference_dynamic_l2norm(x)


def test_cuda_entrypoints_never_silently_fall_back_to_cpu():
    x = torch.randn(2, 17)
    for fn in (dynamic_l2norm, dynamic_l2norm_forward):
        with pytest.raises(ValueError, match="CUDA"):
            fn(x)
    with pytest.raises(ValueError, match="CUDA"):
        dynamic_l2norm_backward(x, torch.ones(2), torch.ones_like(x))


def test_module_import_and_cpu_reference_do_not_initialize_cuda_or_import_fla():
    result = subprocess.run([
        sys.executable, "-c",
        "import sys, torch; from guipilot.training.dynamic_l2norm import reference_dynamic_l2norm; "
        "x=torch.randn(2,17,requires_grad=True); reference_dynamic_l2norm(x).sum().backward(); "
        "assert not torch.cuda.is_initialized(); assert not any(n=='fla' or n.startswith('fla.') for n in sys.modules)",
    ], check=False, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d", [17, 32, 128])
@pytest.mark.parametrize("strided", [False, True])
def test_cuda_forward_backward_matches_actual_fla(dtype, d, strided):
    # Import only inside the guarded body: FLA may initialize CUDA at import.
    from fla.modules.l2norm import l2norm_bwd, l2norm_fwd

    torch.manual_seed(303)
    values = torch.randn(2, 19, 3, d, dtype=dtype, device="cuda")
    x = (_strided(values) if strided else values).requires_grad_()
    seed = _strided(torch.randn_like(values))
    old_x, old_seed = x.detach().clone(), seed.clone()
    expected_y, expected_rstd = l2norm_fwd(x.contiguous(), eps=3e-5)
    expected_dx = l2norm_bwd(expected_y, expected_rstd, seed.contiguous(), eps=3e-5)
    actual_y, actual_rstd = dynamic_l2norm_forward(x, eps=3e-5)
    low_dx = dynamic_l2norm_backward(actual_y, actual_rstd, seed)
    y = dynamic_l2norm(x, eps=3e-5)
    dx, = torch.autograd.grad(y, x, seed)
    torch.cuda.synchronize()
    atol, rtol = ((5e-6, 3e-5) if dtype == torch.float32 else
                  (4e-3, 2e-2) if dtype == torch.bfloat16 else (8e-4, 3e-3))
    torch.testing.assert_close(actual_rstd, expected_rstd, atol=3e-6, rtol=3e-6)
    for actual, expected in ((actual_y, expected_y), (y, expected_y), (low_dx, expected_dx), (dx, expected_dx)):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(x, old_x, atol=0, rtol=0)
    torch.testing.assert_close(seed, old_seed, atol=0, rtol=0)
    assert y.is_contiguous() and dx.is_contiguous()
    assert y.data_ptr() != x.data_ptr() and dx.data_ptr() not in (x.data_ptr(), y.data_ptr())


@CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_zero_tiny_repeat_and_noncontiguous_upstream(dtype):
    from fla.modules.l2norm import l2norm

    torch.manual_seed(304)
    a = torch.randn(2, 17, 2, 128, dtype=dtype, device="cuda")
    a[:, :2].zero_()
    a[:, 2:4].mul_(1e-8)
    x, reference_x = a.clone().requires_grad_(), a.clone().requires_grad_()
    y = dynamic_l2norm(x.repeat_interleave(3, dim=2))
    expected = l2norm(reference_x.repeat_interleave(3, dim=2))
    dy = _strided(torch.randn_like(y))
    dx, = torch.autograd.grad(y, x, dy)
    expected_dx, = torch.autograd.grad(expected, reference_x, dy)
    torch.cuda.synchronize()
    atol, rtol = ((2e-4, 3e-5) if dtype == torch.float32 else (4e-2, 3e-2))
    torch.testing.assert_close(y, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx, expected_dx, atol=atol, rtol=rtol)
    assert torch.isfinite(y).all() and torch.isfinite(dx).all()
    assert torch.count_nonzero(dx[:, :2]) > 0


@CUDA
def test_cuda_runtime_rows_reuse_one_compiled_variant_per_direction():
    # Pinned Triton 3.7 cache introspection is test-only, never production.
    device = torch.cuda.current_device()
    counts = None
    for rows in (1, 15, 16, 17, 127, 128, 129, 2047, 2048, 2049):
        x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = dynamic_l2norm(x, eps=1e-6 if rows % 2 else 3e-5)
        torch.autograd.grad(y, x, torch.ones_like(y))
        torch.cuda.synchronize()
        current = tuple(len(k.device_caches[device][0]) for k in (kernel_module._forward, kernel_module._backward))
        if counts is None:
            counts = current
        assert current == counts, "runtime rows/eps unexpectedly specialized a kernel"


@CUDA
def test_cuda_saved_values_and_first_order_contract():
    x = torch.randn(2, 17, device="cuda", requires_grad=True)
    y = dynamic_l2norm(x)
    seed = torch.ones_like(y, requires_grad=True)
    dx, = torch.autograd.grad(y, x, seed, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice|does not require grad|not have been used"):
        torch.autograd.grad(dx.sum(), (x, seed))
    y = dynamic_l2norm(x)
    with torch.no_grad():
        y.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


@CUDA
def test_cuda_low_level_validation_and_empty_rows():
    x = torch.zeros(0, 17, device="cuda", requires_grad=True)
    y = dynamic_l2norm(x)
    dx, = torch.autograd.grad(y, x, torch.ones_like(x))
    assert y.shape == dx.shape == x.shape
    x = torch.randn(2, 17, device="cuda")
    y, rstd = dynamic_l2norm_forward(x)
    for invalid_std in (rstd.half(), rstd[:1], rstd.cpu()):
        with pytest.raises(ValueError, match="rstd"):
            dynamic_l2norm_backward(y, invalid_std, y)
    for invalid_grad in (y.half(), y[:1], y.cpu()):
        with pytest.raises(ValueError, match="output gradient"):
            dynamic_l2norm_backward(y, rstd, invalid_grad)
    with pytest.raises(ValueError, match="contiguous"):
        dynamic_l2norm_backward(_strided(y), rstd, y)


@CUDA
def test_cuda_chunk_external_norm_matches_internal_norm_outputs_and_all_gradients():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.manual_seed(305)
    shapes = [(2, 67, 4, 32)] * 3 + [(2, 67, 4)] * 2 + [(2, 4, 32, 32)]
    values = [torch.randn(s, dtype=torch.bfloat16, device="cuda") for s in shapes]
    values[3] = (-values[3].float().abs() * .05).contiguous()
    values[4] = values[4].sigmoid()
    values[5] = (values[5].float() * .1).contiguous()
    actual_inputs = [v.clone().requires_grad_() for v in values]
    expected_inputs = [v.clone().requires_grad_() for v in values]
    q, k, v, g, beta, h0 = actual_inputs
    actual_y, actual_h = chunk_gated_delta_rule(
        dynamic_l2norm(q), dynamic_l2norm(k), v, g, beta,
        initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=False)
    q, k, v, g, beta, h0 = expected_inputs
    expected_y, expected_h = chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=h0, output_final_state=True,
        use_qk_l2norm_in_kernel=True)
    seeds = (torch.randn_like(actual_y), torch.randn_like(actual_h))
    actual_grads = torch.autograd.grad((actual_y, actual_h), actual_inputs, seeds)
    expected_grads = torch.autograd.grad((expected_y, expected_h), expected_inputs, seeds)
    torch.cuda.synchronize()
    for actual, expected in zip((actual_y, actual_h, *actual_grads), (expected_y, expected_h, *expected_grads)):
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=3e-2)
