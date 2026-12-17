"""CPU-only guard rails for the cached-image Pearl performance comparison."""
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from tools.diagnostics import qwen38_pearl_prefill as trial

pytest.importorskip("triton")
from tools.diagnostics.pearl_prefill_ops import PrefillOps, launch_shape, pad2d
from tools.diagnostics.pearl_prefill_weights import folded_addresses


def test_geometry():
    for m in (0, 1, 2, 3):
        assert launch_shape(m, 5120, 6144, vision=False) is None
    assert launch_shape(734, 5120, 6144, vision=False) == (736, 5120, 6144)
    assert launch_shape(2880, 4304, 1152, vision=True) == (2880, 4352, 1152)
    assert launch_shape(2880, 1152, 4304, vision=True) == (2880, 1152, 4352)
    assert not launch_shape(734, 6144, 1152, vision=False)
    assert not launch_shape(734, 6144, 512, vision=False)
    assert not launch_shape(734, 129, 5120, vision=False)


def test_padding_is_local_and_reversible():
    x = torch.randn((734, 14)).bfloat16()
    z = pad2d(x, 736, 16)
    assert torch.equal(z[:734, :14], x)
    assert not z[734:].any() and not z[:, 14:].any()
    with pytest.raises(ValueError):
        pad2d(x, 733, 16)


def test_fallback_and_single_token_are_never_mined():
    obj = PrefillOps.__new__(PrefillOps)
    obj.projections = [SimpleNamespace(real=(734, 128, 1024), shape=(736, 128, 1024), name="probe")]
    obj.device = torch.device("cpu")
    obj.calls, obj.enabled, obj.excluded = Counter(), {0}, set()
    one = torch.zeros((1, 1, 1024), dtype=torch.bfloat16)
    assert obj.apply(0, one, lambda x: x) is one
    x = one.expand(1, 734, 1024)
    with pytest.raises(ValueError, match="geometry"):
        obj.apply(0, x[:, :500], lambda v: v)
    obj.excluded = {0}
    assert obj.apply(0, x, lambda v: v) is x
    obj.enabled = obj.excluded = set()
    assert obj.apply(0, x, lambda v: v) is x
    assert obj.calls == Counter(decode=1, fallback=2)


def test_folded_addresses_are_bijective():
    rows, k = 128, 512
    raw, scale = folded_addresses(torch.arange(rows)[:, None], torch.arange(k)[None, :], k)
    assert torch.equal(raw[:, ::2], raw[:, 1::2])
    assert torch.equal(raw[:, ::2].flatten().sort()[0], torch.arange(rows*k//2))
    assert torch.equal(scale[:, ::128].flatten().sort()[0], torch.arange(rows*k//128))
    assert torch.equal(scale, scale[:, ::128].repeat_interleave(128, dim=1))


def test_order_and_gates():
    sequence = list(trial.order(6))
    assert Counter(sequence) == {k: 6 for k in trial.ARMS}
    assert len({tuple(sequence[i:i+3]) for i in range(0, 18, 3)}) == 6
    timings = trial.deadlines([{"arrivals_ms": [320+i*20 for i in range(9)]},
                               {"arrivals_ms": [321+i*25 for i in range(9)]}])
    assert timings["by_320ms"]["token_1"] == .5
    assert timings["by_500ms"]["token_9"] == .5
    with pytest.raises(ValueError):
        trial.deadlines([])


def test_busy_guard(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, "process_iter",
                        lambda _: [SimpleNamespace(info={"name": "SRBMiner-MULTI.exe"})])
    with pytest.raises(RuntimeError, match="SRBMiner"):
        trial.run(None, None, None)
