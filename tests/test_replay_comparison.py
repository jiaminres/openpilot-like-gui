"""Tiny CPU-only oracles for the offline pre-Adam comparison."""
import json
from types import SimpleNamespace

import pytest
import torch

from tools.diagnostics.replay_compare import compare, pair_conditions
from tools.diagnostics.replay_measure import measure


class _Optimizer:
    parameter_store = SimpleNamespace(tensor=lambda name: torch.tensor([1.0]))

    def copy_gradients_to_cpu_buffers(self, params):
        return params


def _make(folder, value, monkeypatch, dtype=torch.bfloat16):
    from contextlib import nullcontext
    from tools.diagnostics import replay_measure
    # Substitute a minimal monitor without importing NVML.
    monitor = nullcontext()
    monitor.data = {"samples": 1}
    monkeypatch.setattr(replay_measure, "WindowMonitor", lambda: monitor)
    folder.mkdir()
    with measure(folder, _Optimizer, start=4, seed=17, input_key="x"):
        _Optimizer().copy_gradients_to_cpu_buffers({
            "memory_encoder.weight": torch.tensor(value[:2], dtype=dtype),
            "qwen.visual.lora_B": torch.tensor(value[2:], dtype=dtype),
        })
    data = dict(batch_size=2, history_prefix_tokens_values=[3, 6], logical_input_tokens_values=[5, 8],
                supervised_token_count=4, gradient_accumulation_steps=1)
    (folder / "metrics.jsonl").write_text(json.dumps(dict(metrics=data)), encoding="utf-8")
    return folder


def test_mixed_storage_gradients_are_compared_without_rounding_fp32(tmp_path, monkeypatch):
    a = _make(tmp_path/"a", [1., 0., 2.], monkeypatch)
    b = _make(tmp_path/"b", [1.0001, 0., 2.], monkeypatch, torch.float32)
    result = compare(a, b)
    assert result["all"]["relative_error"] == pytest.approx(1e-4 / 5**.5, rel=.001)
    assert result["vision_lora"]["relative_error"] == 0.


def test_pre_adam_norm_includes_all_coordinates_and_modules(tmp_path, monkeypatch):
    original = _Optimizer.copy_gradients_to_cpu_buffers
    a = _make(tmp_path/"a", [3., 4., 0.], monkeypatch)
    b = _make(tmp_path/"b", [0., 4., 3.], monkeypatch)
    assert original is _Optimizer.copy_gradients_to_cpu_buffers
    result = compare(a, b)
    assert result["all"]["reference_norm"] == result["all"]["norm"] == 5.
    assert result["all"]["cosine"] == pytest.approx(16 / 25)
    assert result["all"]["relative_error"] == pytest.approx(18 ** .5 / 5)
    assert result["history_encoder"]["relative_error"] == pytest.approx(.6)
    assert result["vision_lora"]["cosine"] is None
    assert result["vision_lora"]["opposite_sign_fraction"] is None
    assert result["all"]["nonzero_in_both"] == 1
    c = _make(tmp_path/"c", [-3., 4., 2.], monkeypatch)
    assert compare(a, c)["all"]["opposite_sign_fraction"] == .5
    assert compare(a, a)["all"]["relative_error"] == 0.


def test_comparison_distinguishes_unknown_from_different_kernel_settings():
    run = dict(batch=4, accumulation=6, resident_layers=1, pinned_frozen_gib=42, history_limit=32768,
               padded_history=10, samples=24, tokens=9, max_history=32768, fla_tuning_sha256="abc",
               seconds=2., vjp_seconds=1., logical_mac={"total": 8}, step_losses=[3., 2.])
    assert pair_conditions(run, run)["same_recorded_tuning"] is True
    assert pair_conditions(run, dict(run, fla_tuning_sha256=None))["same_recorded_tuning"] is None
    other = pair_conditions(run, dict(run, seconds=1., fla_tuning_sha256="b", step_losses=[2., 3.]))
    assert not other["same_recorded_tuning"] and not other["same_step_losses"]
    assert other["seconds_change_pct"] == -50.
    with pytest.raises(ValueError, match="history_limit"):
        pair_conditions(run, dict(run, history_limit=65536))


@pytest.mark.parametrize("field,expected", [
    ("seed", "inputs"), ("input_key", "inputs"), ("before_sha256", "initialization"),
    ("shape", "parameter set"), ("truncated", "truncated"), ("bad", "Non-finite"),
])
def test_invalid_or_mismatched_captures_fail_closed(tmp_path, monkeypatch, field, expected):
    a = _make(tmp_path/"a", [3., 4., 0.], monkeypatch)
    b = _make(tmp_path/"b", [float("nan") if field == "bad" else 0., 4., 3.], monkeypatch)
    manifest = b/"measurement.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    capture = data["captures"][0]
    if field == "truncated":
        (b/capture["filename"]).write_bytes(b"")
    elif field == "shape":
        capture["tensors"]["memory_encoder.weight"]["shape"] = [1]
    elif field == "before_sha256":
        capture[field] = "mismatch"
    elif field != "bad":
        data[field] = "mismatch"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        compare(a, b)
