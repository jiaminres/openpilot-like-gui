"""Real batch/storage ownership at the entry to a long root prefill; CPU only."""
from __future__ import annotations

import gc
import json
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from guipilot.data.session_training import (
    SessionTrainingBatchCycler, SessionTrainingBuildConfig, TrainingMode,
    build_session_training_samples,
)
from guipilot.data.text_pair import GuiTextPairBatch
from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_loop as loop
from guipilot.training.cpu_cache_bank import CacheBoundaryId
from tests.test_qwen_streaming_loop import (
    _DeterministicTokenizer, _real_session_cycler, environment as _environment_fixture,
)


@pytest.fixture
def environment(monkeypatch):
    return _environment_fixture.__wrapped__(monkeypatch)


def _snapshot(batch):
    if batch is None:
        return None
    return {field.name: (value.clone() if isinstance(value := getattr(batch, field.name), torch.Tensor) else value)
            for field in fields(GuiTextPairBatch)}


def _assert_batch(batch, expected):
    assert isinstance(batch, GuiTextPairBatch)
    for field in fields(GuiTextPairBatch):
        actual, reference = getattr(batch, field.name), expected[field.name]
        if isinstance(reference, torch.Tensor):
            assert actual.dtype == reference.dtype and actual.shape == reference.shape, field.name
            assert torch.equal(actual, reference), field.name
        else:
            assert actual == reference, field.name


def _storage_refs(batch):
    return [StorageWeakRef(tensor.untyped_storage()) for name in (
        "input_ids", "labels", "attention_mask", "history_clips", "frame_indices", "mm_token_type_ids",
    ) if (tensor := getattr(batch, name)) is not None]


class ObservedCycler(SessionTrainingBatchCycler):
    def prepare_streaming_window_start(self):
        # A small test-only full batch supplies an independent old-path
        # oracle. Release it before exercising the actual split production
        # API; only its cloned expected values survive into prefill.
        before_preparation_rng = torch.get_rng_state()
        _, indices = self.next_batch_indices()
        reference = super().build_batch_for_indices(indices)
        expected_root = _snapshot(core.build_continuous_prefix_replay_batch(reference))
        expected_train = _snapshot(core.build_continuous_suffix_batch(reference))
        identity = CacheBoundaryId(
            core.continuous_segment_id(reference), reference.continuous_prefix_lengths[0],
            reference.continuous_prefix_history_lengths[0], self.engine.windows[-1],
        )
        full_width = int(reference.input_ids.shape[1])
        reference_boundary = core.select_qwen_continuous_safe_commit_boundary(
            reference, base_prefix_token_count=identity.token_count,
            base_prefix_history_count=identity.history_count,
        )
        expected_delta = (None if reference_boundary is None else _snapshot(
            core.build_qwen_safe_commit_delta_replay_batch(
                reference, boundary=reference_boundary, base_identity=identity)))
        reference_refs = _storage_refs(reference)
        del reference
        assert all(ref.expired() for ref in reference_refs)

        self.preparing = True
        try:
            prefix, suffix = super().prepare_streaming_window_start()
        finally:
            self.preparing = False
        _assert_batch(prefix, expected_root)
        _assert_batch(suffix, expected_train)
        self.expected_root = expected_root
        self.full_widths.append(full_width)
        self.loaded_widths.append(int(suffix.input_ids.shape[1]))
        self._observe_training_batch(suffix, identity)
        if reference_boundary is not None:
            actual_delta = core.build_qwen_safe_commit_delta_replay_batch(
                suffix, boundary=reference_boundary, base_identity=identity)
            _assert_batch(actual_delta, expected_delta)
        assert torch.equal(torch.get_rng_state(), before_preparation_rng)
        self.before_prefill_rng = before_preparation_rng
        return prefix, suffix

    def build_batch_for_indices(self, indices, **kwargs):
        batch = super().build_batch_for_indices(indices, **kwargs)
        if self.engine.base is None:
            # The new API exposes only the temporary B1 full-history parent
            # here, never the B-wide training suffix returned afterward.
            assert self.preparing and len(indices) == 1
            self.raw_refs = _storage_refs(batch)
            self.raw_history_bytes.append(0 if batch.history_clips is None else batch.history_clips.untyped_storage().nbytes())
        else:
            self._observe_training_batch(batch, self.engine.base)
        return batch

    def _observe_training_batch(self, batch, identity):
        self.expected_train = _snapshot(batch)
        self.expected_base = identity
        boundary = core.select_qwen_continuous_safe_commit_boundary(
            batch, base_prefix_token_count=identity.token_count,
            base_prefix_history_count=identity.history_count,
        )
        if boundary is not None:
            self.expected_deltas[boundary.total_token_count] = _snapshot(
                core.build_qwen_safe_commit_delta_replay_batch(batch, boundary=boundary, base_identity=identity))


def _configure(env, monkeypatch, samples, *, batch_size=2, failure=None):
    cycler = ObservedCycler.from_samples(samples, max_context_tokens=4096, micro_batch_size=batch_size)
    cycler.engine = env.engine
    cycler.raw_refs, cycler.full_widths, cycler.loaded_widths, cycler.raw_history_bytes = [], [], [], []
    cycler.expected_deltas = {}
    cycler.delta_builds = 0
    for name in (
        "build_continuous_prefix_replay_batch", "build_continuous_suffix_batch",
        "select_qwen_continuous_safe_commit_boundary", "build_qwen_safe_commit_delta_replay_batch",
        "batch_omitted_prefix_token_count",
    ):
        setattr(env.core, name, getattr(core, name))
    prefills = []
    live_payloads = []
    original_prefill, original_flush = env.engine.prefill, env.engine.flush

    def prefill(batch, identity):
        assert not gc.isenabled()
        assert torch.equal(torch.get_rng_state(), cycler.before_prefill_rng)
        assert all(reference.expired() for reference in cycler.raw_refs)
        _assert_batch(batch, cycler.expected_root)
        assert identity == cycler.expected_base and env.engine.bank.active is None
        prefills.append(identity)
        live_payloads.extend(_storage_refs(batch))
        if failure == "prefill":
            # Do not retain the test callee's own argument in its traceback.
            del batch
            raise RuntimeError("injected prefill failure")
        original_prefill(batch, identity)

    def flush():
        for identity, (parent, batch) in env.engine.transitions.items():
            if parent is not None:
                _assert_batch(batch, cycler.expected_deltas[identity.token_count])
        original_flush()

    def train(**kwargs):
        batch = kwargs["batch"]
        _assert_batch(batch, cycler.expected_train)
        context = kwargs["streaming_context"]
        assert context.base == cycler.expected_base
        count = int((batch.labels != -100).sum())
        actual_batch_size = int(batch.input_ids.shape[0])
        assert [core.batch_omitted_prefix_token_count(batch, row) for row in range(actual_batch_size)] == [context.base.token_count] * actual_batch_size
        if failure == "train":
            raise RuntimeError("injected train failure")
        if context.transaction is not None:
            context.transaction.ready = True
        updated = bool(kwargs["apply_resident_optimizer"] and kwargs["gradient_accumulation_supervised_tokens"])
        if updated:
            kwargs["before_resident_optimizer_step"]()
            env.optimizer.updates += 1
        else:
            assert kwargs["before_resident_optimizer_step"] is None
        return SimpleNamespace(
            loss=1.0 if count else 0.0, loss_skipped=not count,
            seq_len=int(batch.input_ids.shape[1]), batch_size=actual_batch_size,
            resident_update_params=5 if updated else 0, resident_optimizer_step_applied=updated,
            gradient_accumulation_supervised_tokens=kwargs["gradient_accumulation_supervised_tokens"],
            supervised_token_count=count, resident_optimizer_state_tensors=2, resident_optimizer_state_numel=8,
            gradient_probes=None,
        )
    if failure == "publish":
        env.engine.bank.fail_publish = True
    env.engine.prefill, env.engine.flush = prefill, flush
    env.core.qwen_train_step_once = train
    # Also track the pre-extracted delta itself, rather than only its source.
    def delta(*args, **kwargs):
        cycler.delta_builds += 1
        result = core.build_qwen_safe_commit_delta_replay_batch(*args, **kwargs)
        live_payloads.extend(_storage_refs(result))
        return result
    env.core.build_qwen_safe_commit_delta_replay_batch = delta
    return cycler, prefills, live_payloads


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("case", ["include", "no_loss", "empty_root_history", "compact", "session", "single_final"])
def test_root_prefill_releases_real_parent_storage_and_preserves_all_inputs(
    environment, tmp_path, monkeypatch, batch_size, case,
):
    env = environment
    source = _real_session_cycler(tmp_path)
    samples = source.samples[:batch_size * 4]
    if case == "no_loss":
        samples = tuple(replace(sample, turn=replace(sample.turn, training_mode=TrainingMode("exclude", "test")))
                        for sample in samples)
    elif case == "empty_root_history":
        samples = build_session_training_samples(
            (source.samples[0].turn.session_dir,), tokenizer=_DeterministicTokenizer(),
            config=SessionTrainingBuildConfig(training_mode="joint",max_context_tokens=4096, history_frame_height=8, history_frame_width=16),
        )[:batch_size * 4]
        assert samples[0].history_frame_count == 0
    elif case == "session":
        split = batch_size * 2
        second_dir = _real_session_cycler(tmp_path / "second").samples[0].turn.session_dir
        # These are one real ordered two-session dataset, not a hand-splice of
        # separately fingerprinted datasets. Keep the actual session indices,
        # history resets and factory provenance rather than overriding a hash.
        joint = build_session_training_samples(
            (source.samples[0].turn.session_dir, second_dir), tokenizer=_DeterministicTokenizer(),
            config=SessionTrainingBuildConfig(training_mode="joint",max_context_tokens=4096,
                                             history_frame_height=8, history_frame_width=16),
        )
        first = tuple(sample for sample in joint if sample.turn.session_index == 0)[2:2+split]
        second = tuple(sample for sample in joint if sample.turn.session_index == 1)[2:2+split]
        samples = first+second
        assert len(first) == len(second) == split
        assert first[0].history_frame_count == second[0].history_frame_count == 2
        assert first[0].turn.session_dir != second[0].turn.session_dir
        assert first[0].continuous_segment_id != second[0].continuous_segment_id
        assert len({sample.ordered_data_fingerprint for sample in samples}) == 1
    elif case == "compact":
        split = batch_size * 2
        second = samples[split:]
        # This ownership test intentionally supplies custom preplanned engine
        # boundaries, not a production lazy Compact policy.
        samples = tuple(replace(sample, continuous_segment_id=0 if i < split else 1,
                                has_uncropped_history_metadata=False,uncropped_history_state=None)
                        for i, sample in enumerate((*samples[:split], *second)))
    elif case == "single_final":
        samples = tuple(replace(sample, continuous_segment_id=i // batch_size,
                                has_uncropped_history_metadata=False,uncropped_history_state=None)
                        for i, sample in enumerate(samples))
    cycler, prefills, payloads = _configure(env, monkeypatch, samples, batch_size=batch_size)
    if case == "no_loss":
        # A fully excluded window now advances only the cursor. Exercise the
        # production zero-supervision path, not the obsolete prefill mock.
        from tests.test_zero_supervision_streaming import Optimizer
        env.optimizer = env.runtime.resident_optimizer = Optimizer()
        env.runtime.backbone_resident_manager = SimpleNamespace(reset_execution_state=lambda: None)
        env.core.qwen_skip_unsupervised_step = core.qwen_skip_unsupervised_step
    fingerprint = cycler.dataset_fingerprint
    enabled = gc.isenabled()
    gc.disable()
    try:
        result = loop.run_streaming_training_loop(
            runtime=env.runtime, steps=4, text_pair_cycler=cycler, metrics_jsonl_path=tmp_path / "metrics.jsonl")
        assert result.steps == 4
        assert len(prefills) == (0 if case == "no_loss" else 4 if case == "single_final" else
                                 2 if case in ("compact", "session") else 1)
        if case == "single_final":
            assert cycler.delta_builds == 0  # root is also final: no newborn commit
        assert all(reference.expired() for reference in payloads)
        assert cycler.dataset_fingerprint == fingerprint
        assert env.engine.base is None and not env.engine.transitions and env.engine.bank.total_bytes == 0
        rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
        if case == "no_loss":
            assert not cycler.raw_refs and not cycler.delta_builds
            assert all(row["metrics"]["empty_supervision_window"] for row in rows)
        first_rows = [row for row in rows if row["metrics"]["continuous_cache_prefix_replayed"]]
        assert [row["metrics"]["loaded_input_width_tokens"] for row in first_rows] == cycler.loaded_widths
        assert [row["metrics"]["full_batch_seq_len"] for row in first_rows] == cycler.full_widths
        assert all(row["metrics"]["cache_delta_tokens"] == 0 for row in first_rows)
        assert env.optimizer.updates == (0 if case == "no_loss" else len(prefills))
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("failure", ["prefill", "train", "publish"])
def test_early_extracted_payloads_rollback_without_parent_storage_retention(
    environment, tmp_path, monkeypatch, failure,
):
    source = _real_session_cycler(tmp_path)
    cycler, prefills, payloads = _configure(environment, monkeypatch, source.samples, failure=failure)
    enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(RuntimeError, match="failure|publish failed"):
            loop.run_streaming_training_loop(
                runtime=environment.runtime, steps=4, text_pair_cycler=cycler,
                metrics_jsonl_path=tmp_path / "metrics.jsonl")
        assert prefills and all(reference.expired() for reference in cycler.raw_refs)
        assert all(reference.expired() for reference in payloads)
        assert environment.engine.aborts == 1 and environment.engine.bank.active is None
        assert not environment.engine.transitions and environment.engine.base is None
        assert environment.engine.bank.total_bytes == 0
    finally:
        if enabled:
            gc.enable()


def test_phase_metrics_keep_global_axis_samples_Adam_and_token_weighted_window_independent(
    environment, tmp_path, monkeypatch,
):
    source = _real_session_cycler(tmp_path)
    env = environment
    cycler, _, _ = _configure(env, monkeypatch, source.samples, batch_size=4)
    cycler.seek_sample_cursor(3)  # resume old B2 partial position, not aligned to B4
    env.optimizer.checkpoint_step = 7
    original = env.core.qwen_train_step_once
    losses = iter((4.0, 1.0))
    def train(**kwargs):
        step = original(**kwargs)
        step.loss = next(losses)
        if step.resident_optimizer_step_applied:
            env.optimizer.checkpoint_step += 1
        return step
    env.core.qwen_train_step_once = train
    phase = dict(phase_id="B4-stage", phase_start_global_step=2, phase_start_sample_cursor=3,
                 phase_config={"micro_batch_size": 4, "gradient_accumulation_steps": 4})
    enabled = gc.isenabled()
    gc.disable()
    try:
        loop.run_streaming_training_loop(runtime=env.runtime, steps=2, text_pair_cycler=cycler,
            metrics_jsonl_path=tmp_path / "phase.jsonl", metrics_step_offset=2,
            metrics_epoch_steps=cycler.epoch_step_count, metrics_target_steps=4,
            initial_epoch_step=2, metrics_phase=phase)
    finally:
        if enabled:
            gc.enable()
    rows = [json.loads(line) for line in (tmp_path / "phase.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [3, 4]
    metrics = [row["metrics"] for row in rows]
    assert [m["sample_cursor"] for m in metrics] == [7, 8]
    assert [m["batch_start_sample_cursor"] for m in metrics] == [3, 7]
    assert [m["batch_size"] for m in metrics] == [4, 1]
    assert [m["configured_micro_batch_size"] for m in metrics] == [4, 4]
    assert [m["optimizer_step"] for m in metrics] == [7, 8]  # not ceil(global/G)
    assert [m["epoch_position"] for m in metrics] == [3, 4]  # canonical B4 epoch length is only 2
    assert [m["current_epoch_step"] for m in metrics] == [3, 0]
    assert [m["completed_epochs"] for m in metrics] == [0, 1]
    assert [m["epoch_sample_cursor"] for m in metrics] == [7, 0]
    assert all(m["phase_id"] == "B4-stage" for m in metrics)
    n0, n1 = (m["supervised_token_count"] for m in metrics)
    assert metrics[-1]["window_supervised_token_count"] == n0 + n1
    assert metrics[-1]["window_loss_token_sum"] == 4*n0+n1
    assert metrics[-1]["window_loss"] == (4*n0+n1)/(n0+n1)
    assert metrics[-1]["window_loss"] != (4.0+1.0)/2
