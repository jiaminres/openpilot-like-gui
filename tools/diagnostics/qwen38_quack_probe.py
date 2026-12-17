"""Isolated optional Quack 0.6.5 probe. No checkouts are modified."""
from __future__ import annotations

import os
import sys
import types
import re
from contextlib import contextmanager

import torch


def load_ops():
    # Quack imports POSIX locking even when the on-disk cache is disabled.
    # Fail closed if the upstream code tries to use fcntl. Single process only.
    os.environ["QUACK_CACHE_ENABLED"] = "0"
    missing = sys.platform == "win32" and "fcntl" not in sys.modules
    if missing:
        sys.modules["fcntl"] = types.ModuleType("fcntl")
    try:
        import quack.gemm_w4 as w4
        import quack.blockscaled.nvfp4_utils as quant
        return w4, quant
    finally:
        if missing:
            sys.modules.pop("fcntl",None)


@contextmanager
def select_mma(w4, mx):
    import quack.gemm_sm120 as sm
    from quack.gemm_runtime.host import _compile_gemm_epi
    cached = w4._w4a8_folded_scale
    original = sm._MXF8F6F4_DTYPES
    cached._plan_cache.clear()
    cached._call_cache.clear()
    _compile_gemm_epi.cache_clear()
    try:
        if not mx:
            sm._MXF8F6F4_DTYPES = ()
        yield
    finally:
        sm._MXF8F6F4_DTYPES = original


def instructions(w4):
    plans = list(w4._w4a8_folded_scale._plan_cache.values())
    codes = sorted({op for plan in plans for op in
                    re.findall(r"mma\.sync[.a-zA-Z0-9_:]+", plan.compiled_fn.__ptx__ or "")})
    return plans, codes


def smoke():
    torch.manual_seed(41)
    w4, quant = load_ops()
    weight = torch.randn((1024, 5120), dtype=torch.bfloat16, device="cuda") * .02
    x = torch.randn((734,5120), dtype=torch.bfloat16, device="cuda")
    q, s = quant.quantize_int4sm_reference(weight)
    sf, chan = quant.fold_int4sm_scales(s)
    blob, layout = w4.prepare_w4_weight(q, (sf, chan), "int4smf")
    outputs = []
    for mx in (False, True):
        with select_mma(w4, mx):
            for m in (734, 1):
                y = w4.gemm_w4a8(x[:m], blob, layout, chan_scale=chan, wformat="int4smf",
                                  tile_m=128, tile_n=128 if m>1 else 16, split_k=1)
                print(mx, y.shape, y.float().norm().item())
                if m > 1:
                    outputs.append(y)
            plans, codes = instructions(w4)
            print("quack",len(plans),codes)
    print("exact", torch.equal(*outputs))


if __name__ == "__main__":
    smoke()
