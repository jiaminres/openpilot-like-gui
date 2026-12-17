"""Selected-row snapshot parity; real FLA checks require explicit GPU ownership."""
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from guipilot.models import qwen3_5_moe_local as local


class LegacyCache:
    read_only_training_cache = True

    def __init__(self, delta):
        self.boundary_delta_tokens = delta
        self.calls = []

    def capture_linear_attention_boundary(self, **kwargs):
        self.calls.append(("legacy", kwargs))

    def has_previous_state(self, layer_idx):
        return False


class SelectedCache(LegacyCache):
    def __init__(self, delta, row):
        super().__init__(delta)
        self.boundary_capture_row = row

    def capture_selected_linear_attention_boundary(self, **kwargs):
        assert kwargs["selected_row"] == self.boundary_capture_row
        assert kwargs["conv_states"].shape[0] == kwargs["recurrent_states"].shape[0] == 1
        self.calls.append(("selected", kwargs))


@pytest.fixture(autouse=True)
def single_cpu_thread():
    # Tiny reference tensors otherwise pay large CPU thread-pool overhead.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _snapshot_inputs(batch, tokens, initial):
    channels, heads, kd, vd, window = 12, 2, 4, 3, 4
    x = {
        "projected_qkv": torch.randn(batch, channels, tokens),
        "query": torch.randn(batch, tokens, heads, kd),
        "key": torch.randn(batch, tokens, heads, kd),
        "value": torch.randn(batch, tokens, heads, vd),
        "g": -torch.rand(batch, tokens, heads)*.1,
        "beta": torch.rand(batch, tokens, heads),
        "conv_state": None,
        "recurrent_state": None,
    }
    if initial != "none":
        ib = 1 if initial == "broadcast" else batch
        x["conv_state"] = torch.randn(ib, channels, window)
        x["recurrent_state"] = torch.randn(ib, heads, kd, vd)
        if initial == "full":
            # Deliberately distinguish rows, preventing an accidental row-0
            # selection from passing because initial histories were identical.
            x["conv_state"] += torch.arange(batch)[:, None, None]
            x["recurrent_state"] += torch.arange(batch)[:, None, None, None]
    return x


def _capture(layer, cache, values):
    local.GuiPilotQwen3_5MoeGatedDeltaNet.capture_read_only_boundary(layer, cache=cache, **values)


ROWS = [(b, r) for b in (1, 2, 6, 8) for r in sorted({0, b//2, b-1})]


@pytest.mark.parametrize("batch,row", ROWS)
@pytest.mark.parametrize("delta", [1, 3, 4, 63, 64, 129])
@pytest.mark.parametrize("initial", ["none", "broadcast", "full"])
def test_selected_snapshot_matches_old_full_batch(batch, row, delta, initial):
    torch.manual_seed(104+batch+delta)
    layer = SimpleNamespace(layer_idx=3, conv_kernel_size=4)
    values = _snapshot_inputs(batch, delta+2, initial)
    untouched = {name: value.clone() for name, value in values.items() if value is not None}
    old_values = dict(values)
    if initial == "broadcast":
        # The main cache normally broadcasts conv U to B before the legacy
        # capture. The new selected path must accept its canonical B1 form.
        old_values["conv_state"] = values["conv_state"].expand(batch, -1, -1)
    legacy, selected = LegacyCache(delta), SelectedCache(delta, row)
    with torch.no_grad():
        _capture(layer, legacy, old_values)
        _capture(layer, selected, values)
    assert len(legacy.calls) == len(selected.calls) == 1
    assert legacy.calls[0][0] == "legacy" and selected.calls[0][0] == "selected"
    a, e = selected.calls[0][1], legacy.calls[0][1]
    assert a["layer_idx"] == e["layer_idx"] == 3
    assert a["selected_row"] == row
    torch.testing.assert_close(a["conv_states"], e["conv_states"][row:row+1], atol=0, rtol=0)
    torch.testing.assert_close(a["recurrent_states"], e["recurrent_states"][row:row+1], atol=2e-6, rtol=2e-6)
    for name, expected in untouched.items():
        torch.testing.assert_close(values[name], expected, atol=0, rtol=0)


@pytest.mark.parametrize("row", [True, False, -1, 6, 1.0, "1"])
def test_selected_snapshot_rejects_invalid_rows(row):
    with torch.no_grad(), pytest.raises(ValueError, match="boundary_capture_row"):
        _capture(SimpleNamespace(layer_idx=0, conv_kernel_size=4), SelectedCache(3, row), _snapshot_inputs(6, 5, "full"))


@pytest.mark.parametrize("name", ["conv_state", "recurrent_state"])
def test_selected_snapshot_rejects_invalid_initial_batch(name):
    values = _snapshot_inputs(6, 5, "full")
    values[name] = values[name][:2]
    with torch.no_grad(), pytest.raises(ValueError, match="state batch"):
        _capture(SimpleNamespace(layer_idx=0, conv_kernel_size=4), SelectedCache(3, 4), values)


def test_selected_snapshot_protocol_and_guards(monkeypatch):
    layer = SimpleNamespace(layer_idx=0, conv_kernel_size=4)
    values = _snapshot_inputs(6, 5, "full")
    cache = SelectedCache(3, 4)
    cache.capture_selected_linear_attention_boundary = None
    with torch.no_grad(), pytest.raises(TypeError, match="selected callback"):
        _capture(layer, cache, values)
    # No capability (or explicit None) keeps the full-B legacy callback.
    legacy = SelectedCache(3, None)
    with torch.no_grad():
        _capture(layer, legacy, values)
    assert legacy.calls[0][0] == "legacy"
    assert legacy.calls[0][1]["conv_states"].shape[0] == 6
    # Grad-enabled recomputation and empty deltas never validate/capture rows.
    invalid = SelectedCache(3, "invalid")
    _capture(layer, invalid, values)
    invalid.boundary_delta_tokens = 0
    with torch.no_grad():
        _capture(layer, invalid, values)
    assert invalid.calls == []
    # The snapshot is clamped to available projected tokens, as before.
    clamped, exact = SelectedCache(99, 3), SelectedCache(5, 3)
    with torch.no_grad():
        _capture(layer, clamped, values)
        _capture(layer, exact, values)
    for name in ("conv_states", "recurrent_states"):
        torch.testing.assert_close(clamped.calls[0][1][name], exact.calls[0][1][name], atol=0, rtol=0)


class Gate(nn.Module):
    def forward(self, values, gate):
        return values*gate.sigmoid()


class Conv(nn.Module):
    def forward(self, values, *, state=None):
        assert state is None
        return F.silu(values)


def _cpu_prediction_layer(calls):
    # Real native forward control flow with tiny differentiable CPU operators.
    layer = local.GuiPilotQwen3_5MoeGatedDeltaNet.__new__(local.GuiPilotQwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(layer)
    layer.layer_idx, layer.conv_kernel_size = 0, 4
    layer.key_dim = layer.value_dim = 4
    layer.head_k_dim = layer.head_v_dim = 2
    layer.num_k_heads = layer.num_v_heads = 2
    layer.in_proj_qkv, layer.in_proj_z = nn.Linear(4, 12, bias=False), nn.Linear(4, 4, bias=False)
    layer.in_proj_b, layer.in_proj_a = nn.Linear(4, 2, bias=False), nn.Linear(4, 2, bias=False)
    layer.A_log, layer.dt_bias = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    layer.conv1d, layer.norm, layer.out_proj = Conv(), Gate(), nn.Linear(4, 4, bias=False)
    def chunk(q, k, v, *, g, beta, **kwargs):
        calls.append((q.shape[0], kwargs["output_final_state"], torch.is_grad_enabled()))
        return v+.1*q+.2*k+.03*g.unsqueeze(-1)+.04*beta.unsqueeze(-1), None
    layer.chunk_gated_delta_rule = chunk
    return layer


def test_snapshot_leaves_main_full_batch_prediction_and_gradients_unchanged():
    torch.manual_seed(106)
    calls = []
    layer = _cpu_prediction_layer(calls)
    hidden = torch.randn(6, 7, 4, requires_grad=True)
    legacy, selected = LegacyCache(3), SelectedCache(3, 4)
    with torch.no_grad():
        expected = layer(hidden, cache_params=legacy)
        actual = layer(hidden, cache_params=selected)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert calls == [(6, False, False), (6, False, False)]
    assert len(legacy.calls) == len(selected.calls) == 1
    seed = torch.randn_like(actual)
    xs = (hidden, *layer.parameters())
    a = torch.autograd.grad(layer(hidden, cache_params=selected), xs, seed)
    e = torch.autograd.grad(layer(hidden, cache_params=legacy), xs, seed)
    for av, ev in zip(a, e):
        torch.testing.assert_close(av, ev, atol=0, rtol=0)
    assert calls[-2:] == [(6, False, True), (6, False, True)]
    assert len(legacy.calls) == len(selected.calls) == 1


@pytest.mark.skipif(os.environ.get("GUIPILOT_RUN_SELECTED_BOUNDARY_CUDA") != "1", reason="real FLA needs explicit GPU ownership")
def test_actual_fla_selected_snapshot_and_follow_history_vjp(record_property):
    """Production H48/K128/V128 snapshot; never run implicitly with CPU tests."""
    assert torch.cuda.is_available() and local.chunk_gated_delta_rule is not None
    torch.manual_seed(109)
    b, delta, h, d, row = 6, 129, 48, 128, 4
    config = local.LocalQwen3_5MoeTextConfig({
        "dtype": "bfloat16", "hidden_size": 64,
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": h,
        "linear_num_value_heads": h, "linear_key_head_dim": d,
        "linear_value_head_dim": d,
    })
    layer = local.GuiPilotQwen3_5MoeGatedDeltaNet(config, 0).to(device="cuda", dtype=torch.bfloat16)
    layer.A_log.data.fill_(-2)
    layer.dt_bias.data.zero_()
    values = {
        "projected_qkv": torch.randn(b, h*d*3, delta, device="cuda", dtype=torch.bfloat16),
        "query": torch.randn(b, delta, h, d, device="cuda", dtype=torch.bfloat16),
        "key": torch.randn(b, delta, h, d, device="cuda", dtype=torch.bfloat16),
        "value": torch.randn(b, delta, h, d, device="cuda", dtype=torch.bfloat16),
        "g": -torch.rand(b, delta, h, device="cuda", dtype=torch.float32)*.02,
        "beta": torch.rand(b, delta, h, device="cuda", dtype=torch.bfloat16),
        "conv_state": torch.randn(b, h*d*3, 4, device="cuda", dtype=torch.bfloat16),
        "recurrent_state": torch.randn(b, h, d, d, device="cuda", dtype=torch.float32)*.1,
    }
    legacy, selected = LegacyCache(delta), SelectedCache(delta, row)
    calls, real_chunk = [], layer.chunk_gated_delta_rule
    def counted_chunk(q, *args, **kwargs):
        calls.append(q.shape[0]*q.shape[1]*q.shape[2])
        return real_chunk(q, *args, **kwargs)
    layer.chunk_gated_delta_rule = counted_chunk
    with torch.no_grad():
        _capture(layer, legacy, values)
        _capture(layer, selected, values)
    torch.cuda.synchronize()
    assert calls == [37152, 6192]
    e, a = legacy.calls[0][1], selected.calls[0][1]
    torch.testing.assert_close(a["conv_states"], e["conv_states"][row:row+1], atol=0, rtol=0)
    reference_state = e["recurrent_states"][row:row+1]
    record_property("selected_state_max_error", float((a["recurrent_states"]-reference_state).abs().max()))
    torch.testing.assert_close(a["recurrent_states"], reference_state, atol=.03, rtol=.03)
    # A later history segment consumes the actual snapshots as independent
    # U/S leaves. Compare its outputs and the full input/parameter VJP.
    hidden = torch.randn(1, 3, 64, device="cuda", dtype=torch.bfloat16)
    seed = torch.randn_like(hidden)
    results = []
    for u, s in ((e["conv_states"][row:row+1], reference_state),
                 (a["conv_states"], a["recurrent_states"])):
        x, u, s = (t.detach().clone().requires_grad_() for t in (hidden, u, s))
        cache = LegacyCache(0)
        cache.layers = [SimpleNamespace(conv_states=u, recurrent_states=s)]
        cache.has_previous_state = lambda _: True
        out = layer(x, cache_params=cache)
        grads = torch.autograd.grad(out, (x, u, s, *layer.parameters()), seed)
        results.append((out.detach(), tuple(g.detach() for g in grads)))
    torch.cuda.synchronize()
    torch.testing.assert_close(results[0][0], results[1][0], atol=.03, rtol=.03)
    for e, a in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, e, atol=.03, rtol=.03)
