"""No GPU compilation or inference needed for these guard-rail tests."""
from unittest.mock import patch

import pytest

from tools.diagnostics import qwen38_unit_mx as mx

PTX = """.version 8.7
.target sm_120a
.visible .entry _w4a8()
.reqntid 32
{
    %s { %%r0, %%r1, %%r2, %%r3 }, { %%r4, %%r5, %%r6, %%r7 }, { %%r8, %%r9 }, { %%r0, %%r1, %%r2, %%r3 };
    ret;
}
""" % mx.PLAIN


def test_unit_scale_rewrite_and_match_guards():
    compiled = mx.unit_ptx(PTX)
    assert mx.MX in compiled and mx.PLAIN not in compiled
    assert compiled.count("0x7f7f7f7f") == 1
    assert compiled.count("gp_unit_sf, {0, 0}") == 2
    for invalid in [PTX.replace("120a", "90a"), PTX.replace("_w4a8", "_w8a8"),
                    compiled, PTX.replace(mx.PLAIN, "mma.sync.something")]:
        with pytest.raises((RuntimeError, ValueError)):
            mx.unit_ptx(invalid)


def test_scope_separates_specializations_restores_and_ignores_other_kernels():
    from triton import knobs
    with patch.object(knobs.runtime, "add_stages_inspection_hook", None):
        with pytest.raises(ArithmeticError):
            with mx.mx_dispatch(True):
                hook = knobs.runtime.add_stages_inspection_hook
                key, digest = hook()
                assert key and len(digest) == 64
                stages = {"ptx": lambda source, metadata: source}
                hook(None, stages, None, None, 120)
                assert mx.MX in stages["ptx"](PTX, {})
                other = PTX.replace("_w4a8", "_other")
                assert stages["ptx"](other, {}) == other
                raise ArithmeticError
        assert knobs.runtime.add_stages_inspection_hook is None


def test_balanced_timing_and_p95():
    from tools.diagnostics.qwen38_mx_ab import order, stats
    assert tuple(order(2)) == ("plain","unit_mx","unit_mx","plain")
    assert stats(range(1,41))["p95"] == 38
