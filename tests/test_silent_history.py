"""One logical sample cursor even with standalone silent-history transitions."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
from guipilot.data import session_training as data
from guipilot.training.cpu_cache_bank import CacheBoundaryId
from guipilot.training.silent_history import build_slice, plan_slices, combine_steps, inline_gap
from guipilot.training import qwen_lora_resident_training as core
from tests.test_window_training_integration import _build


def test_gap_cost_uses_real_tokens_and_never_overrides_the_safety_cap():
    assert inline_gap(4, 8, 462, between=False)
    assert not inline_gap(5, 8, 494, between=False)
    assert inline_gap(5, 8, 455, between=True)
    assert inline_gap(6, 8, 185, between=True)
    assert not inline_gap(6, 8, 529, between=True)
    assert not inline_gap(27, 8, 1764, between=True)
    assert not inline_gap(1, 16, 300, between=False, override=5)
    assert not inline_gap(1, 8, 20, between=True, override=0)


def _quiet_cycler(root, monkeypatch, *, micro):
    with RecordingSessionWriter(
        root, system_prompt="测试", initial_task="背包", capture_width=16, capture_height=8
    ) as writer:
        for timestamp in (0, 450, 1175, 1450, 2175, 2450, 2900, 3175, 3450, 3900):
            writer.write_step(
                np.full((8, 16, 3), timestamp % 250, dtype=np.uint8),
                timestamp_ms=timestamp,
                input_snapshot=GuiInputSnapshot(timestamp / 1000, 0, 0),
            )
        for idx, key in enumerate("ABCD"):
            for dt, keys in [(0, ("KEY_" + key,)), (80, ())]:
                t = idx * 1000 + 500 + dt
                writer.write_input_event(
                    timestamp_ms=t,
                    event_type="fixture",
                    context_only=key == "B",
                    input_snapshot=GuiInputSnapshot(t / 1000, 0, 0, keys_down=keys),
                )
        writer.finish_active_task()
    samples = _build(root, 500, monkeypatch)
    return data.SessionTrainingBatchCycler.from_samples(
        samples,
        max_history_prefix_tokens=32768,
        micro_batch_size=micro,
        action_protocol=samples.config.action_protocol,
        training_mode="joint",
    )


@pytest.mark.parametrize("between", [False, True])
def test_silent_append_contains_only_history_and_preserves_logical_labels(tmp_path, monkeypatch, between):
    c = _quiet_cycler(tmp_path / "quiet", monkeypatch, micro=3)
    assert len(c.samples) == 3
    c.seek_sample_cursor(int(between))
    meta = c.next_streaming_batch_metadata()
    version = 5
    prior = (
        CacheBoundaryId(meta.segment_id, c.samples[0].continuous_prefix_token_count, 0, version)
        if between
        else None
    )
    assert not plan_slices(c, meta, prior)
    monkeypatch.setenv("GUIPILOT_SILENT_INLINE_GROUPS", "0")
    plan = plan_slices(c, meta, prior)
    assert [s.indices for s in plan] == ([(1, 2)] if between else [(0,), (1, 2)])
    baseline = c.build_batch_for_indices(meta.indices)
    engine = SimpleNamespace(base=prior)
    history = []

    def append(replay, identity):
        assert replay.input_ids.shape[0] == 1 and replay.pixel_values is None
        assert (replay.labels == -100).all()
        history.append(replay)
        engine.base = identity

    engine.prefill = engine.append_history = append
    batches = [build_slice(c, meta, s, engine, version)[0] for s in plan]
    labels = torch.cat([b.labels[b.labels != -100] for b in batches])
    assert torch.equal(labels, baseline.labels[baseline.labels != -100])
    assert history[-1].history_clips.shape[:2] == (1, 2)
    assert engine.base.token_count == meta.prefix_lengths[int(not between)]
    assert c.sample_cursor == int(between)
    c.commit_batch_indices(meta.raw_cursor, meta.indices)
    assert c.sample_cursor == 3


def test_physical_results_keep_window_mass_and_one_step():
    def result(tokens, mass, loss, updated):
        return core._QwenTrainStepInternalResult(
            loss=loss,
            resident_update_params=3 if updated else 0,
            resident_optimizer_state_tensors=4,
            resident_optimizer_state_numel=6,
            seq_len=10 + tokens,
            batch_size=2,
            resident_optimizer_step_applied=updated,
            supervised_token_count=tokens,
            unweighted_loss=loss + 1.0,
            supervised_weight_mass=mass,
        )

    step = combine_steps([result(2, 6, 3, False), result(4, 4, 8, True)])
    assert step.loss == 5 and step.unweighted_loss == pytest.approx(44 / 6)
    assert step.resident_optimizer_step_applied and step.supervised_weight_mass == 10
    assert step.seq_len == 14 and step.batch_size == 4 and step.supervised_token_count == 6
