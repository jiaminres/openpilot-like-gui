"""Diagnostic-only RTX 5090 W4A8 A/B: isolate the FP8 MMA change.

Quack v0.6.4 (quack/gemm_sm120.py) and Pearl SM120 use unit UE8M0
scales for the higher-throughput instruction. Retain QDA's exact integer
layout, activation scale and per-128 weight scales; no model conversion.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import re
import threading

PLAIN = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
MX = ("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale."
      "scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0")
PATTERN = re.compile(r"(?m)^([ \t]*)" + re.escape(PLAIN) + r"([ \t]+\{[^;\n]+\});")
VERSION = "guipilot-5090-w4a8-unitmx-v1"


def unit_ptx(text, *, entry="_w4a8"):
    """Change only the targeted instruction. Refuse partial rewrites or compiler changes."""
    if (entry not in ("_w4a8", "_attention_mx") or ".target sm_120a" not in text
            or f".entry {entry}(" not in text or MX in text):
        raise ValueError("Expected an approved vanilla FP8 kernel compiled for SM120a")
    if "gp_unit_sf" in text:
        raise ValueError("register collision")
    def replace(match):
        indent, regs = match.groups()
        if regs.count("{") != 4 or regs.count("}") != 4:
            raise ValueError("Unexpected MMA register layout")
        return (indent + MX + regs +
                ", gp_unit_sf, {0, 0}, gp_unit_sf, {0, 0};")
    result, n = PATTERN.subn(replace, text)
    if not n or PLAIN in result or result.count("mma.sync.") != n:
        raise RuntimeError("missing or unrecognized FP8 instructions")
    pos = result.index("{", result.index(f".entry {entry}(")) + 1
    return (result[:pos] + "\n\t.reg .b32 gp_unit_sf;\n\tmov.b32 gp_unit_sf, 0x7f7f7f7f;" +
            result[pos:])


def _stage_hook(*args, entry="_w4a8"):
    if not args:
        key = VERSION if entry == "_w4a8" else "guipilot-attention-mx-v1"
        return key, hashlib.sha256(key.encode()).hexdigest()
    _, stages, _, _, capability = args
    if capability != 120:
        raise RuntimeError("This diagnostic is only qualified for SM120")
    old = stages["ptx"]

    def generate(src, metadata):
        text = old(src, metadata)
        if f".entry {entry}(" not in text:
            return text
        return unit_ptx(text, entry=entry)

    stages["ptx"] = generate


@contextmanager
def mx_dispatch(enabled, *, entry="_w4a8"):
    """Scope the separate JIT + disk specialization to one projection launch."""
    if not enabled:
        yield
        return
    from triton import knobs
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Use a dedicated single-threaded benchmark process")
    if knobs.runtime.add_stages_inspection_hook is not None:
        raise RuntimeError("Refusing to override an existing compilation hook")
    try:
        from functools import partial
        knobs.runtime.add_stages_inspection_hook = partial(_stage_hook, entry=entry)
        yield
    finally:
        knobs.runtime.add_stages_inspection_hook = None

def verify_kernel(kernel, mx):
    ptx = kernel.asm["ptx"]
    expect, reject = (MX, PLAIN) if mx else (PLAIN, MX)
    if expect not in ptx or reject in ptx or ptx.count("mma.sync.") != ptx.count(expect):
        raise RuntimeError("Unexpected instruction variant: " + expect)
    return dict(op=expect, count=ptx.count(expect), registers=kernel.n_regs,
                spills=kernel.n_spills, cubin=hashlib.sha256(kernel.asm["cubin"]).hexdigest())


def smoke():
    from guipilot.config_defaults import runtime_cache_environment
    import os
    os.environ.update(runtime_cache_environment())
    import torch
    from guipilot.inference.w4a8_ops import w4a8_linear
    torch.manual_seed(20261213)
    for m, n, k in ((1,1024,5120), (734,1024,5120), (1024,6144,5120), (734,5120,17408)):
        x = torch.randn((1,m,k), device="cuda", dtype=torch.bfloat16)
        packed = torch.randint(-(1<<31),1<<31, (n,k//8), device="cuda", dtype=torch.int32)
        scales = (torch.rand((n,k//128), device="cuda")/256+.001).bfloat16()
        for mx in (False, True, False):
            debug = {}
            with mx_dispatch(mx):
                out = w4a8_linear(x,packed,scales,fast_unpack=True,_debug=debug)
            print(m, n, k, verify_kernel(debug["kernel"], mx), flush=True)
            if mx:
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
            else:
                ref = out
    print("smoke: exact", flush=True)


if __name__ == "__main__":
    smoke()
