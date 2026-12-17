"""Checks for CPU accounting, table correctness and optional real SM120 verification."""

import os
from types import SimpleNamespace

import pytest
import torch

from tools.diagnostics.pearl_resident_bench import Arena, Resident
from tools.diagnostics.pearl_static_bench import sizes

pytest.importorskip("triton")
from tools.diagnostics.pearl_static_weight import build_tables, validate_source


def test_row_memory_accounting():
    b = sizes({(1024, 5120): 2, (5120, 6144): 1})
    n, k = 2 * 1024 + 5120, 2 * 5120 + 6144
    assert b["matrix_count"] == 3
    assert b["bytes"]["E2"] == 32 * n
    assert b["bytes"]["F1_F2"] == 64 * k
    assert b["bytes"]["peel"] == 128 * n
    assert b["bytes"]["l2"] == 2 * n
    assert b["bytes"]["alpha_beta"] == 4 * n
    assert b["bytes"]["seed"] == 96


def test_arena_has_disjoint_owned_slices_and_guards_capacity():
    arena = Arena(48, "cpu")
    src = torch.ones((2, 4), dtype=torch.bfloat16)
    first = arena.put(src)
    with pytest.raises(ValueError, match="Incomplete"):
        arena.finish()
    last = arena.put(torch.arange(8, dtype=torch.int32))
    arena.finish()
    assert last.data_ptr() - first.data_ptr() == 16
    assert first.untyped_storage().data_ptr() == last.untyped_storage().data_ptr()
    src.zero_()
    assert first.sum() == 8 and last.sum() == 28
    with pytest.raises(ValueError, match="size"):
        arena.put(src)


def test_anchor_and_config_both_required():
    active = [bytes(108)]
    item = Resident("test", None, None, active[0], b"cfg", None, (), None, None, None, True)
    job = SimpleNamespace(keeps_ancestor=lambda h: h in active[:4])
    for i in range(4):
        assert item.valid_for(job, b"cfg")
        assert not item.valid_for(job, b"other")
        active.insert(0, bytes([i + 1]) * 108)
    assert not item.valid_for(job, b"cfg")


def test_compact_lookup_every_exponent_and_mantissa():
    table, scales = build_tables()
    mini, small = build_tables(compact=True)
    # The compact representation only strips binary exponent. Check all
    # supported scales and all values allowed by a block maximum.
    for e in range(-80, 81):
        i = (127 + e) * 128
        valid = torch.arange(-8, 8).abs()[None, :] <= torch.arange(9)[:, None]
        assert torch.equal(mini[:, valid], table[i : i + 128][:, valid])
        expected = small.view(torch.int16).clone()
        expected[:, 1:] += e * 128
        assert torch.equal(expected, scales[i : i + 128].view(torch.int16))
    assert mini.nbytes + small.nbytes == 20736


@pytest.mark.parametrize("bad", [-1.0, float("inf"), float("nan"), 0.0, 2.0**82])
def test_scales_outside_compact_range_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_source(
            torch.zeros(16, 16, dtype=torch.int32),
            torch.full((16, 1), bad, dtype=torch.bfloat16),
            compact=True,
        )


@pytest.mark.skipif(
    os.getenv("GUIPILOT_TEST_STATIC_B") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0),
    reason="opt-in SM120 and local V4 libraries",
)
def test_rebuild_and_ancestor_rollover():
    from guipilot.quant.pearl_runtime import require_pearl

    require_pearl()
    import pearl_gemm as g
    from guipilot.quant.training_kernels import unpack
    from tools.diagnostics.pearl_static_weight import launch, outputs, rebuild
    from tools.diagnostics.pearl_static_proof import verify_jobs
    from tools.diagnostics.pearl_resident_bench import prepare
    from tools.diagnostics.pearl_fixture import offline_work

    torch.manual_seed(109)
    w = torch.randint(-(2**31), 2**31, (1024, 128), device="cuda", dtype=torch.int32)
    # Include all-zero groups and the entire signed nibble range.
    w[:, 0] = -2004318072
    w[:, 1] = 0x76543210
    w[:, 2] = -0x1234568
    s = torch.rand((1024, 8), device=w.device).clamp_min(0.005).bfloat16()
    validate_source(w, s, compact=True)
    ref = outputs(w)
    tmp = outputs(w)
    g.pre_quant(unpack(w, s), *ref)
    job = offline_work()
    item, prime = prepare("probe", w, s, job)
    slot = torch.empty_like(prime)
    options = {
        "compact": build_tables(w.device, compact=True),
        "table": build_tables(w.device),
        "direct": None,
    }
    for mode, tables in options.items():
        launch(w, s, tmp, mode, tables)
        assert all(torch.equal(x, y) for x, y in zip(tmp, ref, strict=True))
        rebuild(w, s, item.factors, slot, mode, tables)
        assert torch.equal(slot.view(torch.uint8), prime.view(torch.uint8))
    results = verify_jobs([("probe", w, s)], job, options, slot.flatten())
    assert len(results) == 9
    assert all(r["output_bit_equal"] for r in results)
    # A device hit may be rejected by the separate jackpot policy even
    # with the reference kernel. Do not count a rejected hit as verified.
    assert all(r["verified"] != r["same_tile_rejected_by_reference"] for r in results)
    assert any(r["verified"] for r in results)
