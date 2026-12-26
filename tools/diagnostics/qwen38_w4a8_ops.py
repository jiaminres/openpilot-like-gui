"""QDA Qwen3.8 W4A8 diagnostics: K-packed INT4, token-wise E4M3 and FP8 MMA.

Matches compressed-tensors pack-quantized symmetric INT4, 128 contiguous input
columns per group (static, no g_idx permutation). The only weight expansion
inside inference is a register tile: INT4 values -8..7 are exact in E4M3.
Unlike the W8A8 checkpoint, the activation scale here is **one per token**.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__" and "--verify-cpu" in sys.argv:
    os.environ["TRITON_INTERPRET"] = "1"

import torch
import triton
import triton.language as tl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.diagnostics.qwen38_fp8_ops import _check_ptx
from guipilot.inference.w4a8_ops import (
    _finish_split, _plan, _quantize_token, _test_prmt_kernel, _w4a8, _launch, w4a8_linear,
)


def _compile_sm120(*, fast_unpack=False):
    """Offline PTX inspection with the same tensor signatures used by inference."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    def compile_one(fn, types, constants, warps, stages):
        sig = dict(zip(fn.arg_names, [*types, *(["constexpr"] * len(constants))], strict=True))
        env = dict(zip(fn.arg_names[len(types):], constants, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, typ in enumerate(types) if typ.startswith("*")}
        src = ASTSource(fn, signature=sig, constexprs=env, attrs=attrs)
        return triton.compile(src, target=GPUTarget("cuda", 120, 32),
                              options={"num_warps": warps, "num_stages": stages})

    if fast_unpack:
        _verify_prmt_table(cpu=True)
        compile_one(_test_prmt_kernel, ["*u8", "*u8"], [], 1, 1)
    for m, n, k in [(1, 48, 5120), (1, 1024, 5120), (1, 5120, 17408), (1, 17408, 5120),
                    (3, 6144, 5120), (35, 5120, 6144), (734, 17408, 5120), (1024, 5120, 17408),
                    (734, 5120, 17408), (1024, 6144, 5120)]:
        bm, bn, split, warps, stages = _plan(m, n, k)
        kernel = compile_one(
            _w4a8, ["*fp8e4nv", "*u8", "*fp32", "*bf16", "*fp32" if split > 1 else "*bf16", "i32"],
            [n, k, bm, bn, split, m == 1, fast_unpack, False], warps, stages)
        if fast_unpack and "prmt.b32 a, 0x65666768" not in kernel.asm["ptx"]:
            raise RuntimeError("PRMT lookup not found in PTX")
        print("sm120 offline", (m, n, k), _check_ptx(kernel), "shared bytes", kernel.metadata.shared, flush=True)
        if split > 1:
            compile_one(_finish_split, ["*fp32", "*bf16"], [n, split, min(128, n & -n)], 4, 3)
        width = triton.next_power_of_2(k)
        compile_one(_quantize_token, ["*bf16", "*fp8e4nv", "*fp32"], [k, width],
                    8 if width >= 16384 else 4, 3)


def _unpack_reference(packed):
    # Independent int32 shift/mask reference. See compressed-tensors'
    # compressors/pack_quantized/helpers.py, pack_to_int32 and unpack_from_int32.
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    return ((packed[..., None] >> shifts) & 15).flatten(1) - 8


def _verify_prmt_table(*, cpu):
    """Check every nibble and byte position; only the GPU runs the actual PTX."""
    # 65536 input pairs cover every possible low or high selector word.
    pairs = torch.arange(65536, dtype=torch.int64)
    packed = (pairs | ((pairs ^ 0xA53C) << 16)).to(torch.int32)[:, None]
    expected = _unpack_reference(packed).to(torch.float8_e4m3fn).view(torch.uint8)
    if cpu:
        # The Triton CPU interpreter cannot execute inline PTX. Emulate
        # its sign-replication, byte ordering and final two permutations.
        def prmt(first, second, selector):
            indices = (selector[:, None] >> torch.arange(0, 16, 4)) & 15
            table = torch.tensor(list(first.to_bytes(4, "little") + second.to_bytes(4, "little")))
            values = table[indices & 7]
            return torch.where(indices < 8, values, (values >> 7) * 255)

        def decode_four(selector):
            neg = prmt(0x65666768, 0x5C606264, selector)
            pos = prmt(0x22201C00, 0x27262524, selector ^ 0x8888)
            return (neg | pos) << 1

        expanded = torch.cat((decode_four(pairs), decode_four(pairs ^ 0xA53C)), dim=1)
        shifts = torch.arange(0, 16, 4)
        low = expanded[:, (0x6420 >> shifts) & 15]
        high = expanded[:, (0x7531 >> shifts) & 15]
        actual = torch.stack((low, high), dim=-1).flatten(1).to(torch.uint8)
    else:
        raw = packed.view(torch.uint8).cuda()
        result = torch.empty_like(expected, device="cuda")
        _test_prmt_kernel[(raw.numel() // 256,)](raw, result, num_warps=1)
        actual = result.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("Exact E4M3 bytes for 65536 selector pairs:", "CPU table emulation" if cpu else "CUDA PTX")


def _sample_layer(checkpoint):
    """Read just 128 output channels of the first available QDA projection."""
    import json
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text(encoding="utf-8"))
    files = index["weight_map"]
    for name, shard in files.items():
        if not name.endswith(".weight_packed") or not (checkpoint / shard).is_file():
            continue
        prefix = name.removesuffix("packed")
        keys = [name, prefix + "scale", prefix + "shape"]
        if not all((checkpoint / files[key]).is_file() for key in keys):
            continue
        sample = []
        for key in keys:
            with safe_open(checkpoint / files[key], framework="pt", device="cpu") as data:
                sample.append(data.get_slice(key)[:128])
        packed, scales, shape = sample
        n, k = shape.tolist()
        if packed.shape != (min(n, 128), k // 8) or scales.shape != (min(n, 128), k // 128):
            raise ValueError(f"Incompatible compressed layout for {name}")
        print("Checking", name, (n, k), packed.dtype, scales.dtype, flush=True)
        return packed, scales
    raise FileNotFoundError("No complete packed layer available")


@torch.inference_mode()
def _verify(*, cpu, checkpoint=None, fast_unpack=False):
    """Only the small test reference expands weights to floating point."""
    torch.manual_seed(181)
    torch.set_float32_matmul_precision("highest")
    if fast_unpack:
        _verify_prmt_table(cpu=cpu)
    device = "cpu" if cpu else "cuda"
    words = torch.tensor([[0x76543210, 0xFEDCBA98 - (1 << 32)]], dtype=torch.int32)
    torch.testing.assert_close(_unpack_reference(words), torch.arange(-8, 8, dtype=torch.int32)[None, :])
    cases = [(1, 128, 640), (1, 48, 256), (3, 256, 256), (17, 128, 384),
             (67, 256, 256), (734, 128, 256), (1024, 128, 128)]
    if not cpu:
        cases.extend([(1, 1024, 5120), (1, 2176, 640), (1, 8320, 640), (734, 256, 5120)])
    if checkpoint is not None:
        sample, ws = _sample_layer(checkpoint)
        cases.append((1, sample.size(0), sample.size(1) * 8))
    for i, (m, n, k) in enumerate(cases):
        if checkpoint is not None and i == len(cases) - 1:
            packed, scales = sample.to(device), ws.to(device)
        else:
            packed = torch.randint(-(1 << 31), 1 << 31, (n, k//8), device=device, dtype=torch.int32)
            scales = (torch.rand(n, k//128, device=device) / 32 + .003).to(torch.bfloat16)
        if cpu:
            # Choose exact E4M3 values to isolate layout checks from interpreter rounding.
            x = torch.randint(-8, 8, (1, m, k), device=device).to(torch.bfloat16)
            x[..., 0] = 448
            x[:, ::2] *= 0.5
        else:
            x = torch.randn(1, m, k, device=device, dtype=torch.bfloat16)
        if m > 1:
            x[:, -1] = 0
        debug = {}
        out = (_launch(x, packed, scales, debug=debug) if cpu
               else w4a8_linear(x, packed, scales, fast_unpack=fast_unpack, _debug=debug))
        if fast_unpack and not cpu:
            torch.testing.assert_close(out, w4a8_linear(x, packed, scales), atol=0, rtol=0)
        assert out.shape == (1, m, n) and out.dtype == torch.bfloat16
        op = "CPU interpreter (arithmetic unpack)" if cpu else _check_ptx(debug["kernel"])
        sx = x.float().view(m, k).abs().amax(1).clamp_min(1.e-12) / 448.
        torch.testing.assert_close(debug["xs"], sx, atol=1.e-18, rtol=1.e-6)
        qx = (x.float().view(m, k) / sx[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        ref_w = _unpack_reference(packed).float() * scales.float().repeat_interleave(128, 1)
        ref = (qx.float() * sx[:, None]) @ ref_w.T
        exact = (debug["qx"].float().view(m, k) * sx[:, None]) @ ref_w.T
        relative = ((out.float().view(m, n) - ref).norm() / ref.norm()).item()
        isolated = ((out.float().view(m, n) - exact).norm() / exact.norm()).item()
        if not (relative < .01 and isolated < (.007 if cpu else .004)):
            raise RuntimeError(f"W4A8 error at M,N,K={m,n,k}: reference={relative}, MMA={isolated}")
        print("verified", (m, n, k), op, "rel_l2", relative, "mma_rel_l2", isolated, flush=True)
    if cpu:
        return
    one = x[:, :1].clone().contiguous()
    w4a8_linear(one, packed, scales, fast_unpack=fast_unpack)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = w4a8_linear(one, packed, scales, fast_unpack=fast_unpack)
    one.neg_()
    graph.replay()
    torch.testing.assert_close(captured, w4a8_linear(one, packed, scales, fast_unpack=fast_unpack), rtol=0, atol=0)
    print("CUDA graph: single-token replay matches eager")
    _check_fused_decode(fast_unpack)


def _check_fused_decode(fast_unpack):
    # Regression: changing GDN QKV from eight to sixteen K partitions may
    # alter only a few rounded output elements, yet change later GUI tokens.
    torch.manual_seed(191)
    for widths in ((10240, 6144), (12288, 1024, 1024), (17408, 17408)):
        n, k = sum(widths), 5120
        packed = torch.randint(-(1 << 31), 1 << 31, (n, k//8), device="cuda", dtype=torch.int32)
        scales = (torch.rand(n, k//128, device="cuda")/256).bfloat16()
        for _ in range(36):
            x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
            ref = torch.cat([w4a8_linear(x, p, s) for p, s in
                             zip(packed.split(widths), scales.split(widths), strict=True)], -1)
            actual = w4a8_linear(x, packed, scales, projection_widths=widths, fast_unpack=fast_unpack)
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        print("Fused decode exact:", widths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile-sm120", action="store_true", help="Offline FP8 PTX checks")
    mode.add_argument("--verify-cpu", action="store_true", help="Offline layout test with Triton interpreter")
    mode.add_argument("--verify", action="store_true", help="GPU numerical, FP8 PTX and CUDA graph checks")
    parser.add_argument("--fast-unpack", action="store_true", help="Check the exact PRMT lookup variant")
    parser.add_argument("--checkpoint", type=Path, help="Also check a real QDA layer from this directory")
    args = parser.parse_args()
    if args.compile_sm120:
        _compile_sm120(fast_unpack=args.fast_unpack)
    else:
        _verify(cpu=args.verify_cpu, checkpoint=args.checkpoint, fast_unpack=args.fast_unpack)
