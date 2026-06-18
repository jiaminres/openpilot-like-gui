from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.distributed.tensor  # noqa: F401 - Liger expects torch.distributed.tensor to be loaded.
import triton
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from liger_kernel.transformers.swiglu import LigerSiLUMulFunction


def _sync() -> None:
    torch.cuda.synchronize()


def _run(name: str, fn) -> None:
    torch.cuda.empty_cache()
    start = time.perf_counter()
    result = fn()
    _sync()
    elapsed = time.perf_counter() - start
    print(f"PASS {name} {elapsed:.3f}s {result}")


def main() -> None:
    cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", "outputs/triton_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir.resolve())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Liger kernel verification")

    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print("triton", triton.__version__)
    print("triton_cache", os.environ["TRITON_CACHE_DIR"])

    _run(
        "rms_norm_bf16_fwd_bwd",
        lambda: (
            lambda x, mod: (
                mod(x).float().pow(2).mean().backward(),
                (x.grad is not None, mod.weight.grad is not None),
            )
        )(
            torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            LigerRMSNorm(4096, eps=1e-6, in_place=False).to(device="cuda", dtype=torch.bfloat16),
        )[1],
    )

    _run(
        "swiglu_bf16_fwd_bwd",
        lambda: (
            lambda a, b: (
                LigerSiLUMulFunction.apply(a, b).float().pow(2).mean().backward(),
                (a.grad is not None, b.grad is not None),
            )
        )(
            torch.randn(32, 11008, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            torch.randn(32, 11008, device="cuda", dtype=torch.bfloat16, requires_grad=True),
        )[1],
    )

    _run(
        "rope_bf16_fwd_bwd",
        lambda: (
            lambda q, k, cos, sin: (
                sum(t.float().pow(2).mean() for t in liger_rotary_pos_emb(q, k, cos, sin)).backward(),
                (q.grad is not None, k.grad is not None),
            )
        )(
            torch.randn(2, 8, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            torch.randn(2, 8, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16),
        )[1],
    )

    _run(
        "fused_linear_ce_bf16_fwd_bwd",
        lambda: (
            lambda x, w, target, loss_fn: (
                loss_fn(w, x, target).backward(),
                (x.grad is not None, w.grad is not None),
            )
        )(
            torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True),
            (torch.randn(8192, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_(),
            torch.randint(0, 8192, (64,), device="cuda", dtype=torch.long),
            LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean", accum_dtype=torch.float32),
        )[1],
    )


if __name__ == "__main__":
    main()
