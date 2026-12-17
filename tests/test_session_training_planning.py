from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from guipilot.data.session_training import (
    SessionTrainingBatchCycler,
    HistoryContextEntry,
    append_history_context_state,
    SessionTrainingSample,
    SessionTrainingTurn,
    TrainingMode,
    session_training_dataset_fingerprint,
    session_training_sample_fingerprint,
)


def test_session_training_cycler_precomputes_segment_bounded_epoch_plan(tmp_path: Path):
    samples = tuple(
        make_sample(
            tmp_path,
            index=index,
            segment_id=segment_id,
        )
        for index, segment_id in enumerate((0, 0, 0, 1, 1, 2))
    )

    cycler = SessionTrainingBatchCycler(
        samples=samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # segment 0 的尾样本不能与 segment 1 首样本合批，因此形成一个短 batch。
    assert cycler._epoch_batches == ((0, 1), (2,), (3, 4), (5,))

    # 首样本下标索引应与真实 epoch 计划一一对应。
    assert cycler._epoch_batch_by_start == {
        0: (0, 1),
        2: (2,),
        3: (3, 4),
        5: (5,),
    }

    # 派生预算来自完整计划，不受最后短 batch 影响。
    assert cycler.epoch_step_count == 4
    assert cycler.max_batch_size == 2
    assert cycler.max_continuous_suffix_tokens == 5
    assert cycler._segment_stride == 3


def test_session_training_cycler_seeks_by_real_segmented_batch_step(tmp_path: Path):
    samples = tuple(
        make_sample(
            tmp_path,
            index=index,
            segment_id=segment_id,
        )
        for index, segment_id in enumerate((0, 0, 0, 1, 1, 2))
    )
    cycler = SessionTrainingBatchCycler(
        samples=samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # 第 2 个 batch 位于 compact 后的样本 3，不能按 2 * micro_batch_size 推导成样本 4。
    cycler._last_sample_indices = (0, 1)
    cycler._last_batch_segment_id = 0
    cycler.seek_epoch_step(2)

    assert cycler._cursor == 3
    assert cycler._last_sample_indices == ()
    assert cycler._last_batch_segment_id is None

    # 右端点表示本轮全部 batch 已消费，cursor 应落在样本序列末端哨兵。
    cycler.seek_epoch_step(cycler.epoch_step_count)
    assert cycler._cursor == len(samples)

    # 负数和超过右端点的坐标都不能被取模或截断。
    with pytest.raises(ValueError, match="epoch_step must be in"):
        cycler.seek_epoch_step(-1)
    with pytest.raises(ValueError, match="epoch_step must be in"):
        cycler.seek_epoch_step(cycler.epoch_step_count + 1)


def test_session_training_dataset_fingerprint_is_stable_and_binds_inputs(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=index, segment_id=0) for index in range(2))

    fingerprint = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )
    repeated = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # 相同样本、顺序、文件版本和 batch 约束必须得到相同 SHA-256。
    assert repeated == fingerprint
    assert len(fingerprint) == 64

    # B affects the disposable input plan, never the decision dataset.
    different_batch_plan = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=1,
    )
    assert different_batch_plan == fingerprint

    # 同路径图片被替换后，即使样本对象没有重建，也必须得到新的数据指纹。
    image_path = samples[0].turn.session_dir / samples[0].current_image_path
    image_path.write_bytes(image_path.read_bytes() + b"new-version")
    changed_image = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )
    assert changed_image != fingerprint

    different_visual_shape = session_training_dataset_fingerprint(
        (replace(samples[0], history_frame_height=512, history_frame_width=896), samples[1]),
        max_context_tokens=128,
        micro_batch_size=2,
    )
    assert different_visual_shape == changed_image


def test_session_training_fingerprint_binds_history_only_visual_files(tmp_path: Path):
    sample = make_sample(tmp_path, index=0, segment_id=0)
    history_image = sample.turn.session_dir / "history-only.bin"
    history_image.write_bytes(b"history-v1")
    history_state = append_history_context_state(
        None,
        HistoryContextEntry(
            ids=(91, 92),
            frame_pair=(history_image.name, history_image.name),
            frame_index=7,
        ),
    )
    sample = replace(sample, history_state=history_state)
    first = session_training_dataset_fingerprint(
        (sample,),
        max_context_tokens=128,
        micro_batch_size=1,
    )
    first_plan = SessionTrainingBatchCycler.from_samples((sample,),max_history_prefix_tokens=128).input_plan_fingerprint
    history_image.write_bytes(b"history-v2-longer")
    second = session_training_dataset_fingerprint(
        (sample,),
        max_context_tokens=128,
        micro_batch_size=1,
    )
    assert second == first
    assert SessionTrainingBatchCycler.from_samples((sample,),max_history_prefix_tokens=128).input_plan_fingerprint != first_plan


def test_accumulation_plan_stops_at_compact_and_counts_short_batches(tmp_path: Path, monkeypatch):
    import guipilot.data.session_training as session_training
    samples = tuple(make_sample(tmp_path, index=i, segment_id=segment)
                    for i, segment in enumerate((0, 0, 0, 1, 1, 2)))
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    previous = (cycler._cursor, cycler._last_sample_indices, cycler._last_batch_segment_id)
    monkeypatch.setattr(session_training, 'build_session_training_batch',
                        lambda *args, **kwargs: pytest.fail('planning must not build batch/image tensors'))
    assert cycler.next_accumulation_window_size(4, 99) == (2, 6)
    assert cycler.next_accumulation_window_size(4, 99) == (2, 6)
    assert previous == (cycler._cursor, cycler._last_sample_indices, cycler._last_batch_segment_id)
    cycler.seek_epoch_step(2)
    assert cycler.next_accumulation_window_size(4, 99) == (1, 4)
    cycler.seek_epoch_step(3)
    assert cycler.next_accumulation_window_size(4, 99) == (1, 2)


def test_accumulation_plan_cannot_cross_an_epoch_generation(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(6))
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    assert cycler.next_accumulation_window_size(4, 99) == (3, 12)
    cycler.seek_epoch_step(2)
    assert cycler.next_accumulation_window_size(4, 99) == (1, 4)
    cursor, indices = cycler.next_batch_indices()
    cycler.commit_batch_indices(cursor, indices)
    assert cycler._cursor == len(samples)
    previous = (cycler._cursor, cycler._last_sample_indices, cycler._last_batch_segment_id)
    assert cycler.next_accumulation_window_size(4, 99) == (3, 12)
    assert previous == (cycler._cursor, cycler._last_sample_indices, cycler._last_batch_segment_id)


def test_accumulation_plan_cuts_session_even_if_local_segment_ids_repeat(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(6))
    samples = samples[:3] + tuple(
        replace(sample, turn=replace(sample.turn, session_dir=tmp_path/'second-session', session_index=1))
        for sample in samples[3:]
    )
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    assert cycler._epoch_batches == ((0, 1), (2,), (3, 4), (5,))
    assert cycler.next_accumulation_window_size(4, 99) == (2, 6)
    cycler.seek_epoch_step(2)
    assert cycler.next_accumulation_window_size(4, 99) == (2, 6)


def test_accumulation_plan_uses_actual_supervised_tokens_not_batch_count(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(5))
    lengths = (3, 7, 0, 5, 2)
    samples = tuple(replace(sample, target_ids=tuple(range(lengths[i])),
                            turn=replace(sample.turn, training_mode=TrainingMode(
                                mode='exclude' if i == 1 else 'include', source='test')))
                    for i, sample in enumerate(samples))
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    assert cycler.next_accumulation_window_size(4, 99) == (3, 10)
    assert cycler.next_accumulation_window_size(4, 2) == (2, 8)
    assert cycler.next_accumulation_window_size(4, 99, steps_until_save=1) == (1, 3)
    assert cycler._cursor == 0


def test_accumulation_plan_preserves_an_all_excluded_window(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(4))
    samples = tuple(replace(sample, turn=replace(sample.turn, training_mode=TrainingMode(
        mode='exclude', source='test'))) for sample in samples)
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=1)
    assert cycler.next_accumulation_window_size(4, 99) == (4, 0)


def test_accumulation_plan_cuts_at_run_end_and_save_distance_after_compact(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=segment)
                    for i, segment in enumerate((0,)*4 + (1,)*12))
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    completed = 0
    windows = []
    while completed < 8:
        remaining_to_save = 5 - completed % 5
        count, tokens = cycler.next_accumulation_window_size(
            4, 8-completed, steps_until_save=remaining_to_save)
        assert tokens == cycler.supervised_token_count_for_next_batches(count)
        windows.append(count)
        for _ in range(count):
            cursor, indices = cycler.next_batch_indices()
            cycler.commit_batch_indices(cursor, indices)
        completed += count
    assert windows == [2, 3, 3]
    assert completed == 8
    assert cycler.next_accumulation_window_size(4, 0) == (0, 0)


@pytest.mark.parametrize('kwargs', [
    dict(max_microbatches=0, remaining_steps=4),
    dict(max_microbatches=-1, remaining_steps=4),
    dict(max_microbatches=1.5, remaining_steps=4),
    dict(max_microbatches=True, remaining_steps=4),
    dict(max_microbatches=4, remaining_steps=-1),
    dict(max_microbatches=4, remaining_steps=1.5),
    dict(max_microbatches=4, remaining_steps=4, steps_until_save=0),
    dict(max_microbatches=4, remaining_steps=4, steps_until_save=-1),
    dict(max_microbatches=4, remaining_steps=4, steps_until_save=1.5),
])
def test_accumulation_plan_rejects_invalid_limits(tmp_path: Path, kwargs):
    cycler = SessionTrainingBatchCycler(
        samples=(make_sample(tmp_path, index=0, segment_id=0),), max_context_tokens=128)
    with pytest.raises(ValueError):
        cycler.next_accumulation_window_size(**kwargs)


def test_accumulation_plan_accepts_unaligned_sample_cursor_without_mutation(tmp_path: Path):
    cycler = SessionTrainingBatchCycler(
        samples=tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(4)),
        max_context_tokens=128, micro_batch_size=2)
    cycler._cursor = 1
    assert cycler.next_batch_indices() == (1, (1, 2))
    assert cycler.next_accumulation_window_size(4, 4) == (2, 6)
    assert cycler.supervised_token_count_for_next_batches(2) == 6
    assert cycler._cursor == 1
    assert cycler._last_sample_indices == ()
    assert cycler._last_batch_segment_id is None


@pytest.mark.parametrize('consumed', [100, 101])
def test_change_B1_to_B4_continues_exact_samples_and_new_G_preview(tmp_path, consumed):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(110))
    old = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=1)
    for _ in range(consumed):
        cursor, indices = old.next_batch_indices()
        old.commit_batch_indices(cursor, indices)
    new = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=4)
    assert old.sample_fingerprint == new.sample_fingerprint
    assert old.dataset_fingerprint == new.dataset_fingerprint
    assert old.input_plan_fingerprint != new.input_plan_fingerprint
    new.seek_sample_cursor(old.sample_cursor)
    assert new.next_batch_indices() == (consumed, tuple(range(consumed, consumed+4)))
    assert new.epoch_sample_count == 110
    assert new.next_sample_index == consumed
    assert new.remaining_batch_count(1) == 3
    # G is selected by the caller; a new G=2 previews these actual next two B4 batches.
    assert new.next_accumulation_window_size(2, 3) == (2, 16)
    seen = []
    while new.sample_cursor < new.epoch_sample_count:
        cursor, indices = new.next_batch_indices()
        seen.extend(indices)
        new.commit_batch_indices(cursor, indices)
    assert seen == list(range(consumed, 110))
    assert new.sample_cursor == 110 and new.next_sample_index == 0
    assert new.remaining_batch_count(1) == 0


def segmented_samples(tmp_path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=sid)
                    for i, sid in enumerate((0,)*5+(1,)*4+(1,)*3+(2,)*2))
    # A new session remains a boundary even if its local segment ID repeats.
    return samples[:9]+tuple(replace(s, turn=replace(s.turn, session_dir=tmp_path/'second-session'))
                             for s in samples[9:])


def test_sample_cursor_repartition_stops_at_compact_session_and_epoch(tmp_path):
    samples = segmented_samples(tmp_path)
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=4)
    cycler.seek_sample_cursor(3)
    assert cycler.remaining_batch_count(1) == 4  # ceil(11/4) would incorrectly give 3.
    assert cycler.next_accumulation_window_size(8, 99) == (1, 4)
    seen = []
    for expected in ((3, 4), (5, 6, 7, 8), (9, 10, 11), (12, 13)):
        cursor, indices = cycler.next_batch_indices()
        assert indices == expected
        seen.extend(indices)
        cycler.commit_batch_indices(cursor, indices)
    assert seen == list(range(3, 14))
    assert cycler.sample_cursor == 14
    assert cycler.next_batch_indices() == (14, (0, 1, 2, 3))


def test_sample_cursor_remaining_count_and_consumption_across_epochs(tmp_path):
    cycler = SessionTrainingBatchCycler(samples=segmented_samples(tmp_path), max_context_tokens=128,
                                       micro_batch_size=4)
    cycler.seek_sample_cursor(2*14+3)
    assert cycler.remaining_batch_count(4) == 9  # Four partial-epoch batches plus five full-epoch batches.
    consumed = []
    for _ in range(9):
        cursor, indices = cycler.next_batch_indices()
        assert tuple(i % 14 for i in range(cursor, cursor+len(indices))) == indices
        consumed.extend(range(cursor, cursor+len(indices)))
        cycler.commit_batch_indices(cursor, indices)
    assert consumed == list(range(31, 56))
    assert cycler.sample_cursor == 56 and cycler.remaining_batch_count(4) == 0
    assert cycler.remaining_batch_count(5) == cycler.epoch_step_count == 5


def test_legacy_short_batch_cursor_migrates_to_new_B_without_step_times_B(tmp_path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=sid)
                    for i, sid in enumerate((0, 0, 0, 1, 1, 2)))
    old = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=2)
    old.seek_epoch_step(2)
    assert old.sample_cursor == 3  # Not2*B=4: the second old batch was short.
    new = SessionTrainingBatchCycler(samples=samples, max_context_tokens=128, micro_batch_size=4)
    new.seek_sample_cursor(2*old.epoch_sample_count+old.sample_cursor)
    assert new.next_batch_indices() == (15, (3, 4))
    assert new.remaining_batch_count(3) == 2
    assert old.sample_fingerprint == new.sample_fingerprint


@pytest.mark.parametrize('B', [1, 2, 4, 9])
def test_remaining_batch_count_matches_actual_dynamic_consumption_for_all_small_cursors(tmp_path, B):
    cycler = SessionTrainingBatchCycler(samples=segmented_samples(tmp_path), max_context_tokens=128,
                                       micro_batch_size=B)
    goal = 3*cycler.epoch_sample_count
    for cursor in range(goal+2):
        cycler.seek_sample_cursor(cursor)
        expected = 0
        pos = cursor
        while pos < goal:
            indices = cycler._indices_for_sample_cursor(pos)
            pos += len(indices)
            expected += 1
        assert cycler.remaining_batch_count(3) == expected


@pytest.mark.parametrize('value', [-1, 1.5, True, '3'])
def test_sample_cursor_seek_rejects_noninteger_or_negative(tmp_path, value):
    cycler = SessionTrainingBatchCycler(samples=(make_sample(tmp_path, index=0, segment_id=0),))
    with pytest.raises(ValueError, match='sample_cursor'):
        cycler.seek_sample_cursor(value)
    assert cycler.sample_cursor == 0


@pytest.mark.parametrize('value', [-1, 1.5, True, '3'])
def test_remaining_batch_count_rejects_invalid_target(tmp_path, value):
    cycler = SessionTrainingBatchCycler(samples=(make_sample(tmp_path, index=0, segment_id=0),))
    with pytest.raises(ValueError, match='target_epochs'):
        cycler.remaining_batch_count(value)


def test_sample_commit_validates_before_publishing_progress(tmp_path):
    cycler = SessionTrainingBatchCycler(
        samples=tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(5)),
        micro_batch_size=2)
    cycler.seek_sample_cursor(1)
    for cursor, indices, error in ((0, (0, 1), RuntimeError), (1, (2, 3), ValueError),
                                   (1, (1,), ValueError), (1, (), ValueError)):
        with pytest.raises(error):
            cycler.commit_batch_indices(cursor, indices)
        assert cycler.sample_cursor == 1 and cycler._last_sample_indices == ()
        assert cycler._last_batch_start_sample_cursor is None
    cycler.commit_batch_indices(1, (1, 2))
    metrics = cycler.metrics_for_last_batch()
    assert metrics['batch_start_sample_cursor'] == 1
    assert metrics['sample_cursor'] == 3
    assert metrics['epoch_sample_count'] == 5
    cycler.seek_sample_cursor(3)
    assert cycler.metrics_for_last_batch() == {}


def test_max_suffix_covers_start_inside_old_canonical_batch(tmp_path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(4))
    prefixes = (2, 12, 112, 122)
    samples = tuple(replace(s, base_context_ids=tuple(range(prefixes[i])),
                            continuous_prefix_token_count=prefixes[i])
                    for i, s in enumerate(samples))
    cycler = SessionTrainingBatchCycler(samples=samples, max_context_tokens=256, micro_batch_size=2)
    # Canonical groups (0,1)/(2,3) need only15 tokens; resumed (1,2) needs105.
    assert cycler.max_continuous_suffix_tokens == 105
    cycler.seek_sample_cursor(1)
    assert cycler.next_batch_indices() == (1, (1, 2))


class StableFingerprintPath:
    """Platform-independent path/stat fixture for contract-bound hash goldens."""
    stat_calls = []

    def __init__(self, value):
        self.value = value

    def resolve(self, strict=False):
        return self

    def __truediv__(self, relative):
        return StableFingerprintPath(self.value+'/'+str(relative))

    def __str__(self):
        return self.value

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return isinstance(other, StableFingerprintPath) and self.value == other.value

    def stat(self):
        self.stat_calls.append(self.value)
        return SimpleNamespace(st_size=123, st_mtime_ns=456)


def stable_fingerprint_sample(tmp_path):
    sample = make_sample(tmp_path, index=0, segment_id=0)
    turn = replace(sample.turn, session_dir=StableFingerprintPath('/stable/session'),
                   system_prompt='fixed', current_frame_path='frame0.bin', previous_frame_path='frame0.bin')
    return replace(sample, turn=turn, current_image_path='frame0.bin')


@pytest.mark.parametrize(('B', 'expected'), [
    (1, 'd206bc96362349833a8178701682688e41a2fb4e34ba9df2b2c0c62d0b1c2bfa'),
    (2, 'd206bc96362349833a8178701682688e41a2fb4e34ba9df2b2c0c62d0b1c2bfa'),
    (4, 'd206bc96362349833a8178701682688e41a2fb4e34ba9df2b2c0c62d0b1c2bfa'),
])
def test_current_contract_dataset_hash_bytes_are_stable(tmp_path, B, expected):
    sample = stable_fingerprint_sample(tmp_path)
    assert session_training_dataset_fingerprint((sample,), max_context_tokens=128,
                                                micro_batch_size=B) == expected


@pytest.mark.parametrize(('field', 'changed'), [
    ('action_dt_semantics', 'before_action'),
    ('history_visual_alignment', 'unobserved_future'),
    ('history_visual_encoding', 'paired_source_and_result_yuv12'),
    ('compact_policy', 'priority_with_holes'),
    ('sample_selection', 'periodic_observations'),
])
def test_fingerprints_bind_the_explicit_causal_sample_contract(tmp_path, monkeypatch, field, changed):
    import guipilot.data.session_training as data
    sample = stable_fingerprint_sample(tmp_path)
    before_data = session_training_dataset_fingerprint((sample,), max_context_tokens=128, micro_batch_size=2)
    before_sample = session_training_sample_fingerprint((sample,), max_context_tokens=128)
    before_plan = SessionTrainingBatchCycler.from_samples((sample,), max_history_prefix_tokens=128).input_plan_fingerprint
    contract = data.current_sample_contract('joint')
    monkeypatch.setattr(data, 'current_sample_contract', lambda mode='joint': {**contract, field: changed})
    assert session_training_dataset_fingerprint((sample,), max_context_tokens=128, micro_batch_size=2) == before_data
    assert session_training_sample_fingerprint((sample,), max_context_tokens=128) == before_sample
    assert SessionTrainingBatchCycler.from_samples((sample,), max_history_prefix_tokens=128).input_plan_fingerprint != before_plan


def test_sample_fingerprint_excludes_B_but_binds_content_and_uses_one_stat_pass(tmp_path):
    # Real builders already supply raw provenance; only the two historical
    # plan hashes are computed by this class's single traversal/stat pass.
    sample = replace(stable_fingerprint_sample(tmp_path), ordered_data_fingerprint='fixed-raw-provenance')
    fingerprints = []
    for B in (1, 2, 4):
        StableFingerprintPath.stat_calls.clear()
        cycler = SessionTrainingBatchCycler(samples=(sample,), max_context_tokens=128, micro_batch_size=B)
        assert StableFingerprintPath.stat_calls == ['/stable/session/frame0.bin','/stable/session/frame0.bin',
                                                     '/stable/session/result_0000.bin']
        fingerprints.append(cycler.sample_fingerprint)
    assert len(set(fingerprints)) == 1
    assert fingerprints[0] == session_training_sample_fingerprint((sample,), max_context_tokens=128)
    changed = replace(sample, target_ids=(30, 32))
    assert session_training_sample_fingerprint((changed,), max_context_tokens=128) != fingerprints[0]
    assert session_training_sample_fingerprint((sample,), max_context_tokens=129) == fingerprints[0]


def test_sample_fingerprint_binds_order_loss_mode_and_image_versions(tmp_path):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(2))
    original = session_training_sample_fingerprint(samples, max_context_tokens=128)
    assert session_training_sample_fingerprint(tuple(reversed(samples)), max_context_tokens=128) != original
    excluded = replace(samples[0], turn=replace(samples[0].turn, training_mode=TrainingMode(
        mode='exclude', source='test')))
    assert session_training_sample_fingerprint((excluded, samples[1]), max_context_tokens=128) != original
    image = samples[0].turn.session_dir/samples[0].current_image_path
    image.write_bytes(image.read_bytes()+b'changed')
    assert session_training_sample_fingerprint(samples, max_context_tokens=128) != original


def make_sample(
        root: Path,
        *,
        index: int,
        segment_id: int,
) -> SessionTrainingSample:
    # 每个样本使用独立图片，便于验证文件版本是否进入数据指纹。
    session_dir = root / "session"
    session_dir.mkdir(exist_ok=True)
    image_name = f"frame_{index:04d}.bin"
    (session_dir / image_name).write_bytes(bytes((index, index + 1)))
    result_name = f"result_{index:04d}.bin"
    (session_dir / result_name).write_bytes(bytes((index + 2, index + 3)))

    # turn 只填充 planning/fingerprint 所需的稳定元数据，不构造真实 batch tensor。
    turn = SessionTrainingTurn(
        sequence_index=index,
        session_index=0,
        session_dir=session_dir,
        session_id="session-0",
        system_prompt="测试系统提示词",
        source_step=index,
        target_step=index + 1,
        timestamp_ms=index * 100,
        sequence_position_ms=index * 100,
        dt_ms=100,
        task_text="test task",
        assistant_intent_text=None,
        current_input_state={},
        target_input_state={},
        action_space="absolute_pointer",
        action_token_ids=(30 + index,),
        training_mode=TrainingMode(mode="include", source="test"),
        current_frame_path=image_name,
        result_frame_path=result_name,
        previous_frame_path=image_name,
        source_observation_us=index * 100_000,
        result_observation_us=(index + 1) * 100_000,
        decision_start_us=index * 100_000 + 1,
        decision_end_us=(index + 1) * 100_000,
        source_event_gap_us=1,
        current_image_token_count=1,
        supervision_keyframe=True,
        supervision_reason="test",
    )

    # context=5、target=2、shared prefix=2，因此每行 continuous suffix 固定为 5 token。
    return SessionTrainingSample(
        turn=turn,
        base_context_ids=(10, 11),
        history_state=None,
        current_suffix_ids=(20, 21, 22),
        target_ids=(30, 31),
        continuous_prefix_token_count=2,
        current_context_suffix_token_count=3,
        continuous_suffix_token_count=5,
        current_image_path=image_name,
        continuous_segment_id=segment_id,
    )
