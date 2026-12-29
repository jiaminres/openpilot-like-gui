"""CPU orchestration and real data-boundary checks; no model or CUDA context."""
from contextlib import contextmanager
from dataclasses import replace
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch

from guipilot.capture import GuiInputSnapshot
from guipilot.data.session_training import (
    SessionTrainingBatchCycler,
    SessionTrainingBuildConfig,
    build_session_training_samples,
)
from guipilot.data.text_pair import GuiTextPairBatch
from guipilot.training import qwen_lora_resident_training as real_core
from guipilot.training import qwen_streaming_loop as loop
from guipilot.training.qwen_lora_resident_training import continuous_segment_id
from guipilot.training.schedule import TrainingScheduleConfig
from tests.canonical_recording_helpers import EventfulTestSessionWriter


def test_window_trim_is_noop_on_cpu_or_uninitialized_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("unexpected CUDA action"))
    assert loop._release_idle_device_cache(torch.device("cpu")) == {}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert loop._release_idle_device_cache(torch.device("cuda")) == {}


def test_window_trim_reports_reserved_not_fake_allocated_bytes(monkeypatch):
    events = []
    reserved = iter([24, 9])
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: next(reserved))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("trim_idle"))
    result = loop._release_idle_device_cache(torch.device("cuda"))
    assert events == ["trim_idle"]
    assert result == {"cuda_reserved_before_window_release": 24,
                      "cuda_reserved_after_window_release": 9}


def history_budget_batch(*, omitted=0, histories=(10, 12)):
    ids = torch.ones((2, 18-omitted), dtype=torch.long)
    return GuiTextPairBatch(input_ids=ids, labels=torch.full_like(ids, -100),
        attention_mask=torch.ones_like(ids), context_lengths=(18-omitted,)*2,
        target_lengths=(0, 0), target_chunk_starts=(0, 0),
        continuous_prefix_lengths=(10, 10), continuous_suffix_lengths=(8, 8),
        continuous_safe_commit_lengths=histories)


@pytest.mark.parametrize("omitted", [0, 10])
def test_history_only_bound_accepts_full_rows_longer_than_N_without_summing_suffixes(omitted):
    batch = history_budget_batch(omitted=omitted)
    loop._validate_batch(real_core, batch, 12, context_budget_kind="history_prefix",
                         model_max_position_embeddings=18)


@pytest.mark.parametrize("omitted", [0, 10])
def test_second_row_incremental_history_cannot_hide_behind_shared_root(omitted):
    batch = history_budget_batch(omitted=omitted, histories=(10, 13))
    with pytest.raises(ValueError, match="historical prefix exceeds N: 13 > 12"):
        loop._validate_batch(real_core, batch, 12, context_budget_kind="history_prefix")


def test_model_total_limit_still_counts_private_suffix():
    with pytest.raises(ValueError, match="model_max_position_embeddings: 18 > 17"):
        loop._validate_batch(real_core, history_budget_batch(omitted=10), 12,
                             context_budget_kind="history_prefix", model_max_position_embeddings=17)


def test_new_history_budget_never_falls_back_to_only_the_shared_prefix():
    batch = replace(history_budget_batch(), continuous_safe_commit_lengths=())
    with pytest.raises(ValueError, match="each row's complete historical prefix"):
        loop._validate_batch(real_core, batch, 12, context_budget_kind="history_prefix")


def test_explicit_old_total_budget_is_only_a_legacy_validation_contract():
    with pytest.raises(ValueError, match="context bound N: 18 > 12"):
        loop._validate_batch(real_core, history_budget_batch(), 12, context_budget_kind="total_context")


@pytest.mark.parametrize("bad", [12.9, True, -1, "12"])
def test_historical_lengths_are_not_silently_rounded_or_coerced(bad):
    with pytest.raises(ValueError, match="historical prefix lengths must be nonnegative integers"):
        loop._validate_batch(real_core, history_budget_batch(histories=(10, bad)), 12,
                             context_budget_kind="history_prefix")


class Cycler:
    def prepare_epoch(self):
        # Synthetic rows have no recording timeline to resample.
        pass

    next_accumulation_window_size = SessionTrainingBatchCycler.next_accumulation_window_size
    next_batch_indices = SessionTrainingBatchCycler.next_batch_indices
    commit_batch_indices = SessionTrainingBatchCycler.commit_batch_indices
    _runtime_segment_id = SessionTrainingBatchCycler._runtime_segment_id
    batch_for_step = SessionTrainingBatchCycler.batch_for_step

    def _assert_frozen_loss_policy(self):
        # This metadata toy has no tokenizer/profile. Its manually frozen
        # objective counts still cannot drift underneath a window preview.
        assert self._sample_supervised_counts == tuple(count//2 for count in self.counts for _ in range(2))

    def _indices_for_sample_cursor(self, cursor):
        # This fixed-B toy has only canonical B2 starts; real arbitrary-cursor
        # behavior is exercised by production-cycler integration tests below.
        return self._epoch_batch_by_start[cursor % len(self.samples)]

    def __init__(self, segments, token_counts):
        self.segments, self.counts = segments, token_counts
        self.train_start_tokens = True
        self.supervision_scope = 'include_start_tokens'
        self._cursor, self._last_batch_segment_id = 0, None
        self._last_sample_indices = ()
        self._segment_stride = max(segments)+1
        self.max_context_tokens = 128
        self.micro_batch_size = 2
        self.samples = tuple(SimpleNamespace(
            continuous_segment_id=segment,
            turn=SimpleNamespace(session_dir=Path('session'), loss_enabled=count > 0),
            target_ids=(9,)*(count//2),
        ) for segment, count in zip(segments, token_counts) for _ in range(2))
        self._sample_supervised_counts = tuple(count//2 for count in token_counts for _ in range(2))
        self._epoch_batch_by_start = {i: (i, i+1) for i in range(0, len(self.samples), 2)}
        self.loads, self.native_refs = [], []

    def build_batch_for_indices(self, indices, *, loaded_history_start=None, loaded_prefix_token_count=None):
        item = indices[0]//2
        segment = self.segments[item]
        local = item
        while local > 0 and self.segments[local-1] == segment:
            local -= 1
        position = item-local
        prefix = 10+2*position
        offset = loaded_prefix_token_count or 0
        width = prefix-offset+8
        ids = torch.ones((2, width), dtype=torch.long)
        labels = torch.full_like(ids, -100)
        count = self.counts[item]
        if count:
            labels[:, -count//2:] = 9
        native = torch.ones(2)
        self.native_refs.append(weakref.ref(native))
        self.loads.append((item, loaded_history_start, loaded_prefix_token_count))
        return SimpleNamespace(
            input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
            continuous_segment_ids=((self._cursor//len(self.samples))*self._segment_stride+segment,)*2,
            continuous_prefix_lengths=(prefix, prefix),
            continuous_prefix_history_lengths=(position, position),
            loaded_history_start_lengths=((loaded_history_start,)*2 if loaded_history_start is not None else ()),
            omitted_prefix_lengths=(offset, offset), pixel_values=native, item=item,
        )

    def metrics_for_last_batch(self):
        return dict(sample_index=self._last_sample_indices[0], session_id='toy-session')


class Bank:
    def __init__(self, events):
        self.events = events
        self.boundaries = []
        self.active = None
        self.fail_publish = False

    @property
    def boundary_count(self):
        return len(self.boundaries)

    @property
    def segment_count(self):
        return int(bool(self.boundaries))

    @property
    def value_bytes(self):
        return 16*len(self.boundaries)

    @property
    def gradient_bytes(self):
        return 8*len(self.boundaries)

    @property
    def total_bytes(self):
        return self.value_bytes+self.gradient_bytes

    def begin(self, identity, parent=None):
        assert self.active is None
        tx = Transaction(self, identity, parent)
        self.active = tx
        return tx

    def release_window(self):
        assert self.active is None
        self.events.append(('clear', len(self.boundaries)))
        self.boundaries.clear()


class Transaction:
    def __init__(self, bank, identity, parent):
        self.bank, self.identity, self.parent = bank, identity, parent
        self.start, self.end = (0 if parent is None else parent.token_count), identity.token_count
        self.ready, self.closed = False, False

    def publish(self):
        if self.bank.fail_publish and self.parent is not None:
            raise RuntimeError('publish failed')
        assert self.ready
        self.bank.boundaries.append(self.identity)
        self.bank.events.append(('publish', self.identity.token_count))
        self.bank.active = None
        self.closed = True
        return self.identity

    def rollback(self):
        if not self.closed:
            self.bank.events.append(('rollback', self.identity.token_count))
            self.bank.active = None
            self.closed = True


class Engine:
    def __init__(self):
        self.events = []
        self.bank = Bank(self.events)
        self.arena = SimpleNamespace(layout=SimpleNamespace(arena_bytes=64, slot_count=2), allocated_bytes=128)
        self.base, self.transitions = None, {}
        self.windows, self.flushes, self.aborts = [], [], 0

    def begin_window(self, version):
        self.bank.release_window()
        self.base, self.transitions = None, {}
        self.windows.append(version)

    def prefill(self, batch, identity):
        tx = self.bank.begin(identity)
        tx.ready = True
        tx.publish()
        self.transitions[identity] = (None, batch)
        self.base = identity
        self.events.append(('prefill', identity.parameter_version, identity.segment_id))

    def flush(self):
        self.flushes.append(tuple(self.transitions))
        self.events.append(('flush', len(self.transitions)))

    def abort_execution(self):
        self.aborts += 1
        self.events.append(('abort',))


class Profiler:
    def __init__(self, **kwargs):
        self.stopped = False
        self.enabled = bool(kwargs.get("enabled", False))

    @contextmanager
    def stage(self, _name):
        yield

    def start_process_memory_sampling(self):
        pass

    def stop_process_memory_sampling(self):
        self.stopped = True

    def to_metrics(self):
        return {}


@pytest.fixture
def environment(monkeypatch):
    engine = Engine()
    calls = []
    optimizer = SimpleNamespace(last_update=SimpleNamespace(updated_params=5), updates=0)
    core = SimpleNamespace(
        _TrainStepProfiler=Profiler, LOG=logging.getLogger('stream-loop-test'),
        train_profile_enabled_for_loop_step=lambda *args, **kwargs: False,
        continuous_segment_id=continuous_segment_id,
        batch_omitted_prefix_token_count=lambda batch, row: batch.omitted_prefix_lengths[row],
        QwenLoraResidentTrainingLoopResult=SimpleNamespace,
        optimizer_state_tensor_count=lambda _optimizer: 2,
        optimizer_state_numel=lambda _optimizer: 8,
        cuda_allocated_bytes=lambda _device: 0,
        cuda_peak_allocated_bytes=lambda _device: 0,
        cuda_reserved_bytes=lambda _device: 0,
        cuda_peak_reserved_bytes=lambda _device: 0,
    )

    def prefix(batch):
        width = batch.continuous_prefix_lengths[0]
        return SimpleNamespace(input_ids=torch.ones((1, width), dtype=torch.long))

    def suffix(batch):
        values = vars(batch).copy()
        offset = batch.continuous_prefix_lengths[0]
        for name in ('input_ids', 'labels', 'attention_mask'):
            values[name] = getattr(batch, name)[:, offset:]
        values['omitted_prefix_lengths'] = (offset, offset)
        return SimpleNamespace(**values)

    def boundary(batch, *, base_prefix_token_count, base_prefix_history_count):
        end = batch.continuous_prefix_lengths[0]+2
        return SimpleNamespace(sample_index=1, total_token_count=end,
            suffix_token_count=end-base_prefix_token_count, history_count=base_prefix_history_count+1)

    def delta(batch, *, boundary, base_identity):
        return SimpleNamespace(input_ids=torch.ones((1, boundary.total_token_count-base_identity.token_count)),
                               item=batch.item)

    def train(**kwargs):
        context = kwargs['streaming_context']
        assert context is kwargs['cache_params']
        count = int((kwargs['batch'].labels != -100).sum())
        calls.append(dict(item=kwargs['batch'].item, reset=kwargs['reset_resident_gradients'],
                          final=kwargs['apply_resident_optimizer'],
                          size=kwargs['gradient_accumulation_scale'],
                          tokens=kwargs['gradient_accumulation_supervised_tokens'],
                          base=context.base, transaction=context.transaction is not None))
        if context.transaction is not None:
            context.transaction.ready = True
        updated = kwargs['apply_resident_optimizer'] and kwargs['gradient_accumulation_supervised_tokens'] > 0
        if updated:
            assert kwargs['before_resident_optimizer_step'] is not None
            kwargs['before_resident_optimizer_step']()
            optimizer.updates += 1
            engine.events.append(('optimizer', optimizer.updates))
        else:
            assert kwargs['before_resident_optimizer_step'] is None
        return SimpleNamespace(loss=1.25 if count else 0.0, loss_skipped=count == 0,
            seq_len=int(kwargs['batch'].input_ids.shape[1]), batch_size=2,
            resident_update_params=5 if updated else 0,
            resident_optimizer_step_applied=updated,
            gradient_accumulation_supervised_tokens=kwargs['gradient_accumulation_supervised_tokens'],
            supervised_token_count=count, resident_optimizer_state_tensors=2,
            resident_optimizer_state_numel=8, gradient_probes=None)

    core.build_continuous_prefix_replay_batch = prefix
    core.build_continuous_suffix_batch = suffix
    core.select_qwen_continuous_safe_commit_boundary = boundary
    core.build_qwen_safe_commit_delta_replay_batch = delta
    core.qwen_train_step_once = train
    monkeypatch.setattr(loop, '_core', lambda: core)
    runtime = SimpleNamespace(
        model_path=Path('model'), resolved_device=torch.device('cpu'), dtype=torch.float32,
        schedule=TrainingScheduleConfig(num_layers=2, layer_types=('full_attention',)*2,
                                        gradient_accumulation_steps=4),
        streaming_cache=engine, model=object(), backbone_resident_manager=object(),
        resident_optimizer=optimizer, qwen_layer_types_by_index=('full_attention',)*2,
        qat_post_materialize_hook=None, parameter_transfer_pool=SimpleNamespace(slot_capacities_bytes=(8, 12)),
        lora_summary=SimpleNamespace(rank=2, parameter_count=4),
        trainability=SimpleNamespace(trainable_params=5, trainable_lora_params=4),
        resident_parameter_load_stats=object(), backbone_store_stats=object(),
    )
    return SimpleNamespace(runtime=runtime, engine=engine, core=core, calls=calls, optimizer=optimizer)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_native_two_epoch_mixed_thought_stream_advances_by_decision(environment, tmp_path, monkeypatch):
    """Real loader, grouping, visual packing, cache slicing and planner; stub only the model."""
    from guipilot.recorder.window_review import save_task_plan
    from guipilot.subtask_text import THINK_CLOSE_ID, THINK_OPEN_ID
    from tests.test_window_training_integration import _task_material, _build, DeterministicTextTokenizer
    doc = _task_material(tmp_path)
    parent, attack, npc, *_ = doc.session["task_segments"]
    save_task_plan(doc, {
        parent["task_id"]: ("完成任务", True),
        attack["task_id"]: ("<think>战斗</think>", False, False),
        npc["task_id"]: ("<think>对话</think> 接任务", False, True),
    })
    encode = DeterministicTextTokenizer.encode
    def tokens(self, value, **kw):
        if value.startswith("<think>"):
            return [THINK_OPEN_ID, 991, THINK_CLOSE_ID, 198]
        return encode(self, value, **kw)
    monkeypatch.setattr(DeterministicTextTokenizer, "encode", tokens)
    plan = _build(tmp_path, 500, monkeypatch)
    c = SessionTrainingBatchCycler.from_samples(plan, max_history_prefix_tokens=32768, micro_batch_size=4)
    c.stop_sample_cursor = 2 * len(plan)
    for name in ("select_qwen_continuous_safe_commit_boundary",
                 "build_qwen_safe_commit_delta_replay_batch", "batch_omitted_prefix_token_count"):
        setattr(environment.core, name, getattr(real_core, name))
    original = environment.core.qwen_train_step_once
    def model(**kwargs):
        b = kwargs["batch"]
        kwargs["batch"] = SimpleNamespace(labels=b.labels, input_ids=b.input_ids, item=0)
        result = original(**kwargs)
        result.batch_size = len(b.context_lengths)
        return result
    environment.core.qwen_train_step_once = model
    path = tmp_path / "mixed.jsonl"
    result = loop.run_streaming_training_loop(
        runtime=environment.runtime, steps=c.stop_sample_cursor, text_pair_cycler=c,
        metrics_jsonl_path=path, metrics_epoch_steps=c.epoch_step_count, metrics_target_steps=42,
        metrics_phase={"data_phase_id":"teacher"})
    metrics = [r["metrics"] for r in records(path)]
    assert metrics[-1]["target_steps"] == result.steps == len(metrics)
    assert metrics[-1]["completed_epochs"] == 2
    assert sum(m["direct_action_branches"] for m in metrics) == 2
    assert sum(m["logical_batch_size"] for m in metrics) == c.sample_cursor == 2 * len(plan)
    assert sum(m["batch_size"] for m in metrics) == c.sample_cursor + 2
    assert sum(m["supervised_weight_mass"]-m["supervised_token_count"] for m in metrics) == 8
    assert c._planned_epoch == 1 and environment.engine.bank.total_bytes == 0


def test_four_microsteps_append_only_safe_history_then_one_flush_and_update(environment, tmp_path):
    env = environment
    cycler = Cycler([0]*4, [2, 4, 6, 8])
    path = tmp_path/'metrics.jsonl'
    callbacks = []

    def callback(step, complete):
        assert len(records(path)) == len(callbacks)  # persist progress/save BEFORE current metrics
        assert cycler.native_refs[-1]() is None  # no current image held across a full-save callback
        callbacks.append((step, complete))

    result = loop.run_streaming_training_loop(
        runtime=env.runtime, steps=4, text_pair_cycler=cycler, metrics_jsonl_path=path,
        metrics_step_offset=10, metrics_epoch_steps=10, metrics_target_steps=100,
        on_step_complete=callback)
    assert callbacks == [(11, False), (12, False), (13, False), (14, True)]
    assert [x['tokens'] for x in env.calls] == [20]*4
    assert [x['reset'] for x in env.calls] == [True, False, False, False]
    assert [x['transaction'] for x in env.calls] == [True, True, True, False]
    assert [x['base'].token_count for x in env.calls] == [10, 12, 14, 16]
    assert len(env.engine.flushes) == env.optimizer.updates == 1
    assert [item.token_count for item in env.engine.flushes[0]] == [10, 12, 14, 16]
    assert env.engine.events.index(('flush', 4)) < env.engine.events.index(('optimizer', 1))
    assert env.engine.base is None and not env.engine.transitions and env.engine.bank.total_bytes == 0
    assert result.steps == 4
    rows = records(path)
    assert [r['step'] for r in rows] == [11, 12, 13, 14]
    assert [r['metrics']['epoch_position'] for r in rows] == [1, 2, 3, 4]
    assert rows[-1]['metrics']['prefix_vjp_flushed_before_optimizer'] is True
    assert rows[-1]['metrics']['cache_cpu_bytes_after_window_release'] == 0
    assert rows[0]['metrics']['cache_gpu_arena_bytes'] == 128
    assert 'cache_working_kv_blocks' not in rows[0]['metrics']


def test_mx_uses_private_safe_row_without_second_delta_projection(environment, tmp_path):
    env = environment
    env.engine.frozen_compute = SimpleNamespace(mode="mxfp8", metrics=lambda: {})
    env.engine.append_history = lambda *args: pytest.fail("duplicate history-only projection")
    path = tmp_path/"metrics.jsonl"
    loop.run_streaming_training_loop(runtime=env.runtime, steps=4, text_pair_cycler=Cycler([0]*4,[2,4,6,8]),
                                     metrics_jsonl_path=path)
    assert [step["transaction"] for step in env.calls] == [True, True, True, False]
    assert [item.token_count for item in env.engine.flushes[0]] == [10, 12, 14, 16]
    assert len(env.engine.flushes) == env.optimizer.updates == 1


def test_compact_cuts_window_and_periodic_save_distance_remains_relative(environment, tmp_path):
    env = environment
    cycler = Cycler([0, 0]+[1]*6, [2]*8)
    path = tmp_path/'metrics.jsonl'
    callbacks = []
    loop.run_streaming_training_loop(
        runtime=env.runtime, steps=8, text_pair_cycler=cycler, metrics_jsonl_path=path,
        fixed_step_save_interval_steps=5, metrics_step_offset=12,
        on_step_complete=lambda step, done: callbacks.append((step, done)))
    assert env.engine.windows == [0, 2, 5]
    assert [x['size'] for x in env.calls] == [2, 2, 3, 3, 3, 3, 3, 3]
    assert [x['tokens'] for x in env.calls] == [4, 4, 6, 6, 6, 6, 6, 6]
    assert [s for s, done in callbacks if done] == [14, 17, 20]
    assert env.optimizer.updates == 3


@pytest.mark.parametrize('scope', ['include_start_tokens', 'mouse_coordinates_only'])
def test_all_excluded_window_completes_without_vjp_or_optimizer(environment, tmp_path, scope):
    env = environment
    flags = []
    cycler = Cycler([0]*4, [0]*4)
    cycler.supervision_scope = scope
    cycler.train_start_tokens = scope == 'include_start_tokens'
    loop.run_streaming_training_loop(
        runtime=env.runtime, steps=4, text_pair_cycler=cycler,
        metrics_jsonl_path=tmp_path/'metrics.jsonl',
        on_step_complete=lambda step, done: flags.append(done))
    assert flags == [False, False, False, True]
    assert not env.engine.flushes and env.optimizer.updates == 0
    assert env.engine.bank.total_bytes == 0
    assert cycler._cursor == len(cycler.samples)
    rows = records(tmp_path/'metrics.jsonl')
    assert all(row['metrics']['loss_skipped'] for row in rows)
    assert all(row['metrics']['loss_skip_reason'] == 'no_active_supervised_target_positions' for row in rows)
    assert all(row['metrics']['empty_supervision_window'] for row in rows)
    assert all(row['metrics']['window_loss'] is None for row in rows)
    assert all(row['metrics']['supervision_scope'] == scope for row in rows)


@pytest.mark.parametrize('failure', ['train', 'publish', 'save', 'nonfinite'])
def test_failed_step_rolls_back_cache_and_does_not_publish_metrics(environment, tmp_path, failure):
    env = environment
    path = tmp_path/'metrics.jsonl'
    callback_calls = []
    original_train = env.core.qwen_train_step_once
    if failure == 'publish':
        env.engine.bank.fail_publish = True
    if failure in ('train', 'nonfinite'):
        def fail(**kwargs):
            if failure == 'train':
                raise RuntimeError('train failed')
            result = original_train(**kwargs)
            result.loss = float('nan')
            return result
        env.core.qwen_train_step_once = fail

    def callback(step, done):
        callback_calls.append((step, done))
        if failure == 'save':
            raise RuntimeError('save failed')

    with pytest.raises((RuntimeError, ValueError)):
        loop.run_streaming_training_loop(
            runtime=env.runtime, steps=4, text_pair_cycler=Cycler([0]*4, [2]*4),
            metrics_jsonl_path=path, on_step_complete=callback)
    assert records(path) == []
    assert env.engine.aborts == 1
    assert env.engine.bank.total_bytes == 0 and env.engine.base is None
    if failure in ('train', 'publish'):
        assert ('rollback', 12) in env.engine.events
    if failure == 'nonfinite':
        assert not callback_calls


@pytest.mark.parametrize(
    ('segment_ids', 'expected_error'),
    [((7, 7), None), ((7, 8), 'cannot mix session/compact segments'),
     ((7,), 'one entry per sample'), ((), 'one entry per sample'),
     ((-1, -1), 'negative values')],
)
def test_segment_uses_real_batch_row_contract(segment_ids, expected_error):
    # GuiTextPairBatch has slots and only the plural, per-row identity field.
    # A SimpleNamespace with an invented singular attribute hid this failure.
    batch = GuiTextPairBatch(
        input_ids=torch.ones((2, 3), dtype=torch.long),
        labels=torch.full((2, 3), -100, dtype=torch.long),
        attention_mask=torch.ones((2, 3), dtype=torch.long),
        context_lengths=(3, 3), target_lengths=(0, 0), target_chunk_starts=(0, 0),
        continuous_segment_ids=segment_ids,
    )
    assert not hasattr(batch, 'continuous_segment_id')
    if expected_error is None:
        assert loop._segment(batch) == 7
    else:
        with pytest.raises(ValueError, match=expected_error):
            loop._segment(batch)


class _DeterministicTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [1000 + ord(character) % 60000 for character in text]


def _real_session_cycler(tmp_path, *, micro_batch_size=2, sample_count=8, history_budget=False):
    session = tmp_path/'real-data-contract'
    with EventfulTestSessionWriter(
            session, system_prompt='你是测试桌面助手。', capture_width=16, capture_height=8,
            capture_region={'left': 10, 'top': 20, 'width': 16, 'height': 8}, overwrite=True,
    ) as writer:
        writer.start_task('测试键鼠历史')
        for index in range(sample_count+3):
            writer.write_step(
                np.full((8, 16, 3), index*10, dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=index*0.13, cursor_x=10+index, cursor_y=20+index,
                    keys_down=('KEY_A',) if index % 2 else (),
                ),
                timestamp_ms=index*130,
            )
        writer.finish_task(status='achieved')
    samples = build_session_training_samples(
        (session,), tokenizer=_DeterministicTokenizer(),
        config=SessionTrainingBuildConfig(
            training_mode="joint",
            **({"max_history_prefix_tokens": 4096} if history_budget else {"max_context_tokens": 4096}),
            history_frame_height=8, history_frame_width=16,
        ),
    )[2:2+sample_count]
    assert len(samples) == sample_count and samples[0].history_frame_count == 2
    return SessionTrainingBatchCycler.from_samples(samples, micro_batch_size=micro_batch_size,
        **({"max_history_prefix_tokens": 4096} if history_budget else {"max_context_tokens": 4096}))


@pytest.mark.parametrize("batch_size", [6, 8])
def test_real_history_budget_wide_batch_omitted_root_and_metrics_are_absolute(environment, tmp_path, batch_size):
    env = environment
    cycler = _real_session_cycler(tmp_path, micro_batch_size=batch_size,
                                  sample_count=2*batch_size, history_budget=True)
    for name in (
        'build_continuous_prefix_replay_batch', 'build_continuous_suffix_batch',
        'select_qwen_continuous_safe_commit_boundary',
        'build_qwen_safe_commit_delta_replay_batch', 'batch_omitted_prefix_token_count',
    ):
        setattr(env.core, name, getattr(real_core, name))
    env.runtime.model = SimpleNamespace(qwen=SimpleNamespace(config=SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=5000))))
    train_batches = []

    def train(**kwargs):
        batch, context = kwargs['batch'], kwargs['streaming_context']
        train_batches.append((batch, context.base))
        if context.transaction is not None:
            context.transaction.ready = True
        updated = kwargs['apply_resident_optimizer']
        if updated:
            kwargs['before_resident_optimizer_step']()
            env.optimizer.updates += 1
        return SimpleNamespace(loss=1.0, loss_skipped=False, seq_len=batch.input_ids.shape[1],
            batch_size=batch.input_ids.shape[0], resident_update_params=5 if updated else 0,
            resident_optimizer_step_applied=updated,
            gradient_accumulation_supervised_tokens=kwargs['gradient_accumulation_supervised_tokens'],
            supervised_token_count=int((batch.labels != -100).sum()),
            resident_optimizer_state_tensors=2, resident_optimizer_state_numel=8, gradient_probes=None)

    env.core.qwen_train_step_once = train
    output = tmp_path / 'wide-history-metrics.jsonl'
    loop.run_streaming_training_loop(runtime=env.runtime, steps=2, text_pair_cycler=cycler,
        metrics_jsonl_path=output, metrics_phase={"model_max_position_embeddings": None,
                                                "history_prefix_tokens_max": -1})
    rows = records(output)
    assert env.optimizer.updates == 1 and cycler.sample_cursor == 2*batch_size
    for index, row in enumerate(rows):
        expected = cycler.samples[index*batch_size:(index+1)*batch_size]
        metrics = row['metrics']
        assert metrics['context_budget_kind'] == 'history_prefix'
        assert metrics['max_history_prefix_tokens'] == 4096
        assert metrics['model_max_position_embeddings'] == 5000
        assert metrics['history_prefix_tokens_values'] == [s.continuous_prefix_token_count for s in expected]
        assert metrics['history_prefix_tokens_max'] == max(metrics['history_prefix_tokens_values'])
        assert metrics['logical_input_tokens_values'] == [
            s.continuous_prefix_token_count+s.continuous_suffix_token_count for s in expected]
        assert metrics['sample_cursor'] == (index+1)*batch_size
        batch, base = train_batches[index]
        assert [real_core.batch_omitted_prefix_token_count(batch, r) for r in range(batch_size)] == [base.token_count]*batch_size
    assert rows[1]['metrics']['continuous_cache_prefix_reused']


@pytest.mark.parametrize("dataset_origin", [0, 1000])
def test_streaming_loop_real_data_batch_and_real_replay_slicing(environment, tmp_path, dataset_origin):
    """Use production data packing, coordinates and slicers; fake only execution."""
    env = environment
    cycler = _real_session_cycler(tmp_path)
    for name in (
            'build_continuous_prefix_replay_batch', 'build_continuous_suffix_batch',
            'select_qwen_continuous_safe_commit_boundary',
            'build_qwen_safe_commit_delta_replay_batch', 'batch_omitted_prefix_token_count',
    ):
        setattr(env.core, name, getattr(real_core, name))

    train_batches, contexts, replay_snapshots, root_batches = [], [], [], []
    prefill, flush = env.engine.prefill, env.engine.flush

    def record_prefill(batch, identity):
        assert isinstance(batch, GuiTextPairBatch)
        root_batches.append(batch)
        prefill(batch, identity)

    def record_flush():
        replay_snapshots.append(dict(env.engine.transitions))
        flush()

    env.engine.prefill, env.engine.flush = record_prefill, record_flush

    def train(**kwargs):
        batch = kwargs['batch']
        context = kwargs['streaming_context']
        assert isinstance(batch, GuiTextPairBatch)
        assert kwargs['cache_params'] is context
        train_batches.append(batch)
        contexts.append(context)
        if context.transaction is not None:
            context.transaction.ready = True
        updated = kwargs['apply_resident_optimizer']
        if updated:
            kwargs['before_resident_optimizer_step']()
            env.optimizer.updates += 1
        count = int((batch.labels != -100).sum().item())
        return SimpleNamespace(
            loss=1.0, loss_skipped=False, seq_len=int(batch.input_ids.shape[1]),
            batch_size=int(batch.input_ids.shape[0]), resident_update_params=5 if updated else 0,
            resident_optimizer_step_applied=updated,
            gradient_accumulation_supervised_tokens=kwargs['gradient_accumulation_supervised_tokens'],
            supervised_token_count=count, resident_optimizer_state_tensors=2,
            resident_optimizer_state_numel=8, gradient_probes=None,
        )

    env.core.qwen_train_step_once = train
    result = loop.run_streaming_training_loop(
        runtime=env.runtime, steps=4, text_pair_cycler=cycler,
        metrics_jsonl_path=tmp_path/'real-metrics.jsonl',
        **({"metrics_phase": {"data_phase_id": "new-dataset-test", "checkpoint_dataset_label": "new-samples"},
            "metrics_step_offset": dataset_origin,
            "initial_dataset_start_global_step": dataset_origin} if dataset_origin else {}),
    )
    assert result.steps == 4 and env.optimizer.updates == 1
    assert cycler._cursor == len(cycler.samples)
    assert len(root_batches) == len(replay_snapshots) == 1
    root = root_batches[0]
    assert root.input_ids.shape[0] == 1 and root.history_clips.shape[1] == 2
    assert root.pixel_values is None and root.image_grid_thw is None
    assert torch.all(root.labels == -100)
    assert not torch.any(root.mm_token_type_ids == 1)

    # Current native patches remain private in every real train batch; the
    # next batch omits exactly the last committed token/history coordinates.
    assert [context.base.history_count for context in contexts] == [2, 3, 5, 7]
    assert [batch.loaded_history_start_lengths for batch in train_batches] == [
        (2, 2), (3, 3), (5, 5), (7, 7),
    ]
    for batch, context in zip(train_batches, contexts, strict=True):
        assert batch.pixel_values is not None and batch.image_grid_thw.shape == (2, 3)
        assert torch.any(batch.mm_token_type_ids == 1)
        assert continuous_segment_id(batch) == context.base.segment_id
        assert [real_core.batch_omitted_prefix_token_count(batch, row) for row in range(2)] == [
            context.base.token_count,
        ]*2
    assert contexts[-1].transaction is None

    transitions = replay_snapshots[0]
    assert len(transitions) == 4  # one root and three safe newborn deltas
    for identity, (parent, replay) in transitions.items():
        assert isinstance(replay, GuiTextPairBatch)
        assert replay.pixel_values is None and replay.image_grid_thw is None
        assert torch.all(replay.labels == -100)
        assert not torch.any(replay.mm_token_type_ids == 1)
        assert replay.input_ids.shape == (1, identity.token_count-(0 if parent is None else parent.token_count))
        if parent is not None:
            assert replay.loaded_history_start_lengths == (parent.history_count,)
            assert replay.history_clips.shape[1] == identity.history_count-parent.history_count
            assert replay.frame_indices.shape[1] == replay.history_clips.shape[1]
    rows = records(tmp_path/'real-metrics.jsonl')
    assert [row['step'] for row in rows] == [dataset_origin+i for i in range(1, 5)]
    if dataset_origin:
        # A new phase owns its visible step, cursor and epoch. The JSONL
        # ordering key stays monotonic for append and rollback protection.
        assert [row['metrics']['phase_step'] for row in rows] == [1, 2, 3, 4]
        assert [row['metrics']['sample_cursor'] for row in rows] == [2, 4, 6, 8]
        assert [row['metrics']['completed_epochs'] for row in rows] == [0, 0, 0, 1]
        assert [row['metrics']['current_epoch_step'] for row in rows] == [1, 2, 3, 0]
        assert [row['metrics']['epoch_position'] for row in rows] == [1, 2, 3, 4]
        assert all(row['metrics']['dataset_start_global_step'] == dataset_origin for row in rows)
        assert rows[-1]['metrics']['epoch_sample_cursor'] == 0
    expected_tokens = sum(len(sample.target_ids) for sample in cycler.samples)
    assert [row['metrics']['gradient_accumulation_supervised_tokens'] for row in rows] == [expected_tokens]*4
    assert [row['metrics']['cache_safe_commit_applied'] for row in rows] == [True]*3+[False]
    assert env.engine.bank.total_bytes == 0 and not env.engine.transitions


@pytest.mark.parametrize("bad_origin", [-1, True, 1.5, "1000"])
def test_streaming_loop_rejects_invalid_dataset_origin_before_training(environment, tmp_path, bad_origin):
    with pytest.raises(ValueError, match="initial_dataset_start_global_step"):
        loop.run_streaming_training_loop(
            runtime=environment.runtime, steps=1, text_pair_cycler=Cycler([0], [2]),
            metrics_jsonl_path=tmp_path/'invalid-origin.jsonl',
            initial_dataset_start_global_step=bad_origin,
        )
    assert not environment.calls


def test_streaming_loop_does_not_silently_ignore_nonzero_dataset_origin(environment, tmp_path):
    with pytest.raises(ValueError, match="sample-progress metrics"):
        loop.run_streaming_training_loop(
            runtime=environment.runtime, steps=1, text_pair_cycler=Cycler([0], [2]),
            metrics_jsonl_path=tmp_path/'missing-coordinates.jsonl',
            initial_dataset_start_global_step=1000,
        )
    assert not environment.calls
