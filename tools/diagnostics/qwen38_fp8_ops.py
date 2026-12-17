"""Inference-only blockwise W8A8 kernels for the Qwen3.8-27B-FP8 benchmark.

No model loading, GPU allocations, autotuning or network access on import.
Each fp32 MMA partial covers exactly one 128-wide K group, so only the
partial is rescaled; neither operand is unpacked to a full BF16 matrix.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guipilot.inference.w4a8_ops import _finish_split, _base_plan as _plan


@triton.jit
def _quantize_128(X, Q, S, num_blocks, ROWS: tl.constexpr):
    block = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    idx = block[:, None] * 128 + tl.arange(0, 128)[None, :]
    values = tl.load(X + idx, mask=block[:, None] < num_blocks, other=0.).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), axis=1), 1.0e-12) / 448.
    quantized = tl.maximum(-448., tl.minimum(448., values / scale[:, None]))
    tl.store(Q + idx, quantized.to(tl.float8e4nv), mask=block[:, None] < num_blocks)
    tl.store(S + block, scale, mask=block < num_blocks)


@triton.jit
def _w8a8(Q, W, XS, WS, OUT, M, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr, SINGLE: tl.constexpr):
    # BN divides 128 and each tile therefore uses a single weight scale per K group.
    pid = tl.program_id(0)
    split = tl.program_id(1)
    if SINGLE:
        # The smallest FP8 mma tile has more than one row. Duplicate the
        # activation in registers and write only row zero, not a padded buffer.
        mb, nb = 0, pid
    else:
        # Work on 8 adjacent M tiles in a band to reuse the weight in L2.
        group = pid // (8 * (N // BN))
        count = tl.minimum(tl.cdiv(M, BM) - group * 8, 8)
        local = pid % (8 * (N // BN))
        mb, nb = group * 8 + local % count, local // count
    row = mb * BM + tl.arange(0, BM)
    col = nb * BN + tl.arange(0, BN)
    kk = tl.arange(0, 128)
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(split, K // 128, SPLIT):
        if SINGLE:
            x = tl.load(Q + g * 128 + kk)
            a = tl.broadcast_to(x[None, :], (BM, 128))
            xs = tl.load(XS + g)
        else:
            a = tl.load(Q + row[:, None] * K + g * 128 + kk[None, :],
                        mask=row[:, None] < M, other=0.)
            xs = tl.load(XS + row * (K // 128) + g, mask=row < M, other=0.)
        b = tl.load(W + col[:, None] * K + g * 128 + kk[None, :])
        ws = tl.load(WS + (nb * BN // 128) * (K // 128) + g).to(tl.float32)
        partial = tl.dot(a, tl.trans(b), out_dtype=tl.float32)
        if SINGLE:
            acc += partial * (xs * ws)
        else:
            acc += partial * ((xs * ws)[:, None])
    tl.store(OUT + (split * M + row[:, None]) * N + col[None, :], acc, mask=row[:, None] < M)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale_inv: torch.Tensor,
               *, _debug: dict | None = None) -> torch.Tensor:
    """Apply Qwen's dynamic FP8 linear; x [...,K], W [N,K], scale [N/128,K/128]."""
    n, k = weight.shape
    if not x.is_cuda or weight.device != x.device or weight_scale_inv.device != x.device:
        raise ValueError("Expected three tensors on the same CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected BF16 activations and E4M3FN weights")
    if weight_scale_inv.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected BF16/FP32 block scales")
    if (k <= 0 or n <= 0 or k % 128 or n % 128 or x.shape[-1] != k
            or weight_scale_inv.shape != (n // 128, k // 128)):
        raise ValueError("Expected aligned 128x128 Qwen3.8-FP8 block geometry")
    if not weight.is_contiguous() or not weight_scale_inv.is_contiguous():
        raise ValueError("Make weights/scales contiguous once at model initialization")
    x = x.contiguous()
    m = x.numel() // k
    if max(x.numel(), m*n, n*k) >= 2**31:
        raise ValueError("Prefill must be chunked for 32-bit index arithmetic")
    out = x.new_empty((*x.shape[:-1], n))
    if not m:
        return out
    qx = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    xs = x.new_empty((m, k // 128), dtype=torch.float32)
    rows = 1 if m == 1 else 8
    _quantize_128[(triton.cdiv(xs.numel(), rows),)](
        x, qx, xs, xs.numel(), rows, num_warps=1 if m == 1 else 4)
    bm, bn, split, warps, stages = _plan(m, n, k)
    partial = out if split == 1 else x.new_empty((split, n), dtype=torch.float32)
    kernel = _w8a8[(triton.cdiv(m, bm)*(n//bn), split)](
        qx, weight, xs, weight_scale_inv, partial, m, n, k, bm, bn, split, m == 1,
        num_warps=warps, num_stages=stages)
    if split > 1:
        _finish_split[(n//128,)](partial, out, n, split, 128, num_warps=4)
    if _debug is not None:
        _debug.update(qx=qx, xs=xs, kernel=kernel)
    return out


def _check_ptx(kernel) -> str:
    for line in kernel.asm["ptx"].splitlines():
        if "mma.sync" in line and ".f32.e4m3.e4m3.f32" in line:
            return line.strip().split()[0]
    raise RuntimeError("E4M3 MMA not found; refusing to report an FP8 benchmark")


def _compile_sm120():
    """Offline compiler inspection. No physical device or CUDA context needed."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    def compile_one(fn, types, constants, warps, stages):
        sig = dict(zip(fn.arg_names, [*types, *(["constexpr"] * len(constants))], strict=True))
        env = dict(zip(fn.arg_names[len(types):], constants, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, typ in enumerate(types) if typ.startswith("*")}
        src = ASTSource(fn, signature=sig, constexprs=env, attrs=attrs)
        return triton.compile(src, target=GPUTarget("cuda", 120, 32),
                              options={"num_warps": warps, "num_stages": stages})

    for m, n, k in [(1, 1024, 5120), (1, 5120, 17408), (1, 17408, 5120),
                    (3, 6144, 5120), (35, 5120, 6144), (1024, 10240, 5120)]:
        bm, bn, split, warps, stages = _plan(m, n, k)
        kernel = compile_one(
            _w8a8, ["*fp8e4nv", "*fp8e4nv", "*fp32", "*bf16", "*fp32" if split > 1 else "*bf16", "i32"],
            [n, k, bm, bn, split, m == 1], warps, stages)
        print("sm120 offline", (m, n, k), _check_ptx(kernel), "shared bytes", kernel.metadata.shared)
        if split > 1:
            compile_one(_finish_split, ["*fp32", "*bf16"], [n, split, 128], 4, 3)
    for rows in (1, 8):
        compile_one(_quantize_128, ["*bf16", "*fp8e4nv", "*fp32", "i32"], [rows], 1 if rows == 1 else 4, 3)


@torch.inference_mode()
def _verify_cuda():
    """Numerical tests; the expanded FP32 reference is for these small tests only."""
    torch.manual_seed(181)
    torch.set_float32_matmul_precision("highest")
    for m, n, k in [(1, 128, 640), (1, 1024, 5120), (1, 2176, 640), (1, 8320, 640),
                    (3, 384, 256), (35, 256, 384), (515, 384, 256)]:
        x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)
        x[:, :, :128] = 0
        # Test masked rows, zero activation groups and varying N/K scale indices.
        w = (torch.randn(n, k, device="cuda") * 25).clamp(-448, 448).to(torch.float8_e4m3fn)
        ws = (torch.rand(n//128, k//128, device="cuda") / 32 + 0.003).to(torch.bfloat16)
        debug = {}
        out = fp8_linear(x, w, ws, _debug=debug)
        assert out.shape == (1, m, n) and out.dtype == torch.bfloat16
        op = _check_ptx(debug["kernel"])
        scales = x.float().reshape(m, -1, 128).abs().amax(-1).clamp_min(1.e-12) / 448.
        torch.testing.assert_close(debug["xs"], scales, atol=1.e-18, rtol=1.e-6)
        expanded = scales.repeat_interleave(128, dim=1)
        ref_qx = (x.float().view(m, k) / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
        ref_x = ref_qx.float() * expanded
        ref_w = w.float() * ws.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        ref = ref_x @ ref_w.T
        exact_input_ref = (debug["qx"].float().reshape(m, k) * expanded) @ ref_w.T
        relative = ((out.float().view(m, n) - ref).norm() / ref.norm()).item()
        isolated = ((out.float().view(m, n) - exact_input_ref).norm() / exact_input_ref.norm()).item()
        if not (relative < .01 and isolated < .004):
            raise RuntimeError(f"W8A8 error at M,N,K={m,n,k}: reference={relative}, MMA={isolated}")
        print("verified", (m, n, k), op, "rel_l2", relative, "mma_rel_l2", isolated, flush=True)
    graph = torch.cuda.CUDAGraph()
    one = x[:, :1].contiguous()
    fp8_linear(one, w, ws)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = fp8_linear(one, w, ws)
    one.neg_()
    graph.replay()
    torch.testing.assert_close(captured, fp8_linear(one, w, ws), rtol=0, atol=0)
    print("CUDA graph: single-token replay matches eager")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile-sm120", action="store_true", help="Offline PTX inspection, no GPU needed")
    mode.add_argument("--verify", action="store_true", help="Test FP8 against FP32 reference and CUDA graph on GPU")
    if parser.parse_args().verify:
        _verify_cuda()
    else:
        _compile_sm120()
