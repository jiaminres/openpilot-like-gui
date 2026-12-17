"""Quack 0.6.5 SM120 W4A8 folded-scale experiment: NOT the original QDA arithmetic.

Use an isolated dependency directory. No destructive repack, no model files
written. Compare two instruction paths on the SAME in-memory INT4SMF copy.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
import hashlib
from importlib.metadata import version
import os
from pathlib import Path

from tools.diagnostics import qwen38_mx_ab as ab
from tools.diagnostics.qwen38_quack_probe import load_ops, select_mma, instructions
import torch


class Folded(torch.nn.Module):
    def __init__(self, op, lut, ops, stats):
        super().__init__()
        self.ops, quant = ops
        # QDA uses signed int4 plus offset 8. SMF uses sign-magnitude.
        # Saturate only -8, count every such code. Do not change source weights.
        raw = op.packed.view(torch.uint8)
        stats.add_(((raw & 15) == 0).sum() + ((raw >> 4) == 0).sum())
        signed = torch.empty_like(raw)
        for off in range(0, raw.shape[0], 2048):
            signed[off:off+2048] = lut[raw[off:off+2048].long()]
        scales, self.channel_scale = quant.fold_int4sm_scales(op.scales)
        self.blob, self.sf = self.ops.prepare_w4_weight(signed, (scales, self.channel_scale), "int4smf")
        self.n, self.k = raw.shape[0], raw.shape[1]*2
        if self.n % 128 or self.k % 128:
            raise ValueError("Unaligned folded projection")
        self.audit = None

    def forward(self,x):
        flat = x.view(-1, self.k)
        m = flat.shape[0]
        # Equal CTA layout and split-K on both paths. Quack owns all multiply,
        # weight decoding and output rescaling. Use its per-token activation path.
        if self.audit is not None:
            self.audit.calls[f"{m}x{self.n}x{self.k}"] += 1
        out = self.ops.gemm_w4a8(flat, self.blob, self.sf, chan_scale=self.channel_scale,
                                 wformat="int4smf", tile_m=128, tile_n=128 if m>1 else 16, split_k=1)
        return out.view(*x.shape[:-1], self.n)


class QuackAudit:
    def __init__(self,mx):
        self.mx = mx
        self.calls = Counter()
        self.records = {}

    @contextmanager
    def enabled(self):
        for module in self.folded:
            module.audit = self
        try:
            with select_mma(self.ops, self.mx):
                yield
                self.plans, codes = instructions(self.ops)
                if not codes or any(("mxf8f6f4.block_scale" in c) != self.mx or
                                    ".f32.e4m3.e4m3.f32" not in c for c in codes):
                    raise AssertionError(f"Mixed or invalid operator variants: {codes}")
                for p in self.plans:
                    ptx = p.compiled_fn.__ptx__
                    if not ptx or not p.compiled_fn.__cubin__:
                        raise ValueError("Require CuTe CUTE_DSL_KEEP=ptx,cubin")
                    digest = hashlib.sha256(p.compiled_fn.__cubin__).hexdigest()
                    self.records[digest] = dict(cubin=digest, op=codes, count=ptx.count("mma.sync."))
                ab.emit("quack_ptx", mx=self.mx, codes=codes)
        finally:
            for module in self.folded:
                module.audit = None


def compare(runner,args, *, benchmark=ab.compare):
    w4, quant = load_ops()
    if version("quack-kernels") != "0.6.5":
        raise ValueError("Recheck MMA selector for this Quack version")
    def code(n):
        x = n - 8
        return min(-x, 7) + 8 if x < 0 else x
    lut = torch.tensor([code(i%16) + 16*code(i//16) for i in range(256)], device="cuda", dtype=torch.uint8)
    changed = torch.zeros((),dtype=torch.int64, device="cuda")
    names = [n for n, layer in runner.model.named_modules() if isinstance(layer,ab.entry.PackedLinear)]
    layers = []
    for i,name in enumerate(names):
        layer = Folded(runner.model.get_submodule(name),lut,(w4,quant),changed)
        runner.model.set_submodule(name, layer.eval(), strict=True)
        layers.append(layer)
        if i % 64 == 63:
            ab.emit("repacked", count=i+1, **ab.base.mem())
    if len(layers) != 256:
        raise AssertionError("Expected 256 fused QDA projections")
    QuackAudit.folded, QuackAudit.ops = layers, w4
    runner.details.update(backend="quack-0.6.5-native", compute="int4smf_g128_per_token",
                          changed_minus8=changed.item(), total_weights=sum(m.n*m.k for m in layers),
                          group_scales_folded=True, tiled_m=128, decode_n=16, prefill_n=128, split_k=1)
    ab.emit("quack_loaded", **runner.details)
    torch.cuda.empty_cache()
    benchmark(runner, args, audit_cls=QuackAudit)


if __name__ == "__main__":
    if os.environ.get("CUTE_DSL_KEEP") != "ptx,cubin" or not os.environ.get("CUTE_DSL_DUMP_DIR"):
        raise ValueError("Set CUTE_DSL_KEEP=ptx,cubin and choose an isolated CUTE_DSL_DUMP_DIR")
    Path(os.environ["CUTE_DSL_DUMP_DIR"]).mkdir(parents=True, exist_ok=True)
    ab.entry.main(benchmark=compare)
