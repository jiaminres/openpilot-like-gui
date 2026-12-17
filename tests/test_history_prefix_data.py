"""CPU metadata-only checks of per-sample history budgets and raw identity."""
from dataclasses import replace
import json

import pytest

import guipilot.data.session_training as data
from guipilot.data.text_pair import build_continuous_suffix_batch
from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END
from tests.test_session_training_planning import make_sample


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [1000+ord(char) for char in text]


def _legacy_turn_loader(turns):
    def load(dirs, *, action_protocol=None, training_mode='joint'):
        assert action_protocol is None, "budget-only toy turns intentionally preserve the legacy system input"
        assert training_mode == 'joint'
        return turns, ()
    return load


def raw_fixture(tmp_path, monkeypatch, *, count=45, excluded=False):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(count))
    turns = tuple(replace(sample.turn, current_image_token_count=64,
                          action_token_ids=(GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END),
                          supervision_keyframe=True,
                          training_mode=data.TrainingMode(
                              mode='exclude' if excluded and i % 2 else 'include', source='test'))
                  for i, sample in enumerate(samples))
    monkeypatch.setattr(data, 'validate_session_dirs', lambda dirs: tuple(dirs))
    monkeypatch.setattr(data, 'load_turns', _legacy_turn_loader(turns))
    monkeypatch.setattr(data, 'load_history_rgb', lambda *args, **kwargs: pytest.fail('metadata must not decode PNG'))
    return turns, CharacterTokenizer()


def build(tmp_path, tokenizer, *, N=256, kind='history_prefix', B=2):
    config = data.SessionTrainingBuildConfig(training_mode="joint", max_history_prefix_tokens=N, context_budget_kind=kind)
    return data.build_session_training_cycler((tmp_path/'session',), tokenizer=tokenizer,
                                             config=config, micro_batch_size=B)


def test_default_is_history_prefix_but_explicit_old_alias_is_legacy():
    assert data.SessionTrainingBuildConfig(training_mode="joint", ).context_budget_kind == 'history_prefix'
    canonical = data.SessionTrainingBuildConfig(training_mode="joint", max_history_prefix_tokens=32768)
    assert canonical.max_history_prefix_tokens == canonical.max_context_tokens == 32768
    legacy = data.SessionTrainingBuildConfig(training_mode="joint", max_context_tokens=32768)
    assert legacy.context_budget_kind == 'total_context'
    assert replace(legacy, train_start_tokens=False).context_budget_kind == 'total_context'
    with pytest.raises(TypeError):
        data.SessionTrainingBuildConfig(training_mode="joint", supervision_policy='all')
    with pytest.raises(TypeError):
        data.SessionTrainingBuildConfig(training_mode="joint", history_turn_sample_ratio=1.0)
    assert data.SessionTrainingBuildConfig(training_mode="joint", max_context_tokens=12,
        context_budget_kind='history_prefix').context_budget_kind == 'history_prefix'
    with pytest.raises(ValueError, match='conflicting'):
        data.SessionTrainingBuildConfig(training_mode="joint", max_context_tokens=12, max_history_prefix_tokens=13)
    with pytest.raises(ValueError, match='kind'):
        data.SessionTrainingBuildConfig(training_mode="joint", context_budget_kind='unknown').validate()


@pytest.mark.parametrize('B', [1, 2, 6, 8])
def test_history_budget_is_per_sample_and_does_not_reserve_current_or_target(tmp_path, monkeypatch, B):
    _, tokenizer = raw_fixture(tmp_path, monkeypatch)
    current = build(tmp_path, tokenizer, B=B)
    assert current.context_budget_kind == 'history_prefix'
    assert current.max_history_prefix_tokens == 256
    assert current.max_logical_input_tokens > 256
    assert max(s.continuous_prefix_token_count for s in current.samples) <= 256
    assert any(s.continuous_prefix_token_count+s.continuous_suffix_token_count > 256 for s in current.samples)
    seen = []
    while current.sample_cursor < current.epoch_sample_count:
        cursor, indices = current.next_batch_indices()
        selected = [current.samples[i] for i in indices]
        assert len({s.continuous_segment_id for s in selected}) == 1
        assert all(s.continuous_prefix_token_count <= 256 for s in selected)
        seen.extend(indices)
        current.commit_batch_indices(cursor, indices)
    assert seen == list(range(45))


def test_raw_identity_survives_budget_plan_change_but_old_hash_channels_stay_distinct(tmp_path, monkeypatch):
    _, tokenizer = raw_fixture(tmp_path, monkeypatch)
    old = build(tmp_path, tokenizer, kind='total_context', B=4)
    new = build(tmp_path, tokenizer, kind='history_prefix', B=6)
    larger = build(tmp_path, tokenizer, N=512, B=8)
    assert old.has_ordered_data_provenance and new.has_ordered_data_provenance
    assert old.ordered_data_fingerprint == new.ordered_data_fingerprint == larger.ordered_data_fingerprint
    assert old.ordered_sample_keys == new.ordered_sample_keys == larger.ordered_sample_keys
    assert old.epoch_sample_count == new.epoch_sample_count == 45
    assert old.sample_fingerprint == new.sample_fingerprint == larger.sample_fingerprint
    assert old.input_plan_fingerprint != new.input_plan_fingerprint != larger.input_plan_fingerprint
    assert all(s.continuous_prefix_token_count+s.continuous_suffix_token_count <= 256 for s in old.samples)
    old.seek_epoch_step(2)
    cursor = old.sample_cursor
    new.seek_sample_cursor(cursor)
    assert new.next_batch_indices()[1][0] == cursor


def test_input_plan_marker_binds_mode_N_B_even_before_any_compact(tmp_path, monkeypatch):
    _, tokenizer = raw_fixture(tmp_path, monkeypatch, count=2)
    old = build(tmp_path, tokenizer, N=1024, kind='total_context', B=1)
    new = build(tmp_path, tokenizer, N=1024, B=8)
    another_B = build(tmp_path, tokenizer, N=1024, B=6)
    assert old.sample_fingerprint == new.sample_fingerprint
    assert old.input_plan_fingerprint != new.input_plan_fingerprint
    assert new.input_plan_fingerprint != another_B.input_plan_fingerprint
    assert old.ordered_data_fingerprint == new.ordered_data_fingerprint


def test_raw_identity_binds_excluded_decision_frame_not_emitted_for_supervision(tmp_path, monkeypatch):
    turns, tokenizer = raw_fixture(tmp_path, monkeypatch, excluded=True)
    first = build(tmp_path, tokenizer)
    assert 1 not in [s.turn.source_step for s in first.samples]
    path = turns[1].session_dir/turns[1].current_frame_path
    path.write_bytes(path.read_bytes()+b'new-version')
    second = build(tmp_path, tokenizer)
    assert first.ordered_sample_keys == second.ordered_sample_keys
    assert first.ordered_data_fingerprint != second.ordered_data_fingerprint


def test_raw_identity_binds_actual_tokenizer_semantics_not_padding_runtime_state(tmp_path, monkeypatch):
    _, tokenizer = raw_fixture(tmp_path, monkeypatch)
    payload = {'model': {'vocab': {'a': 1}}, 'padding': None, 'truncation': None}
    class Backend:
        def to_str(self):
            return json.dumps(payload)
    tokenizer.backend_tokenizer = Backend()
    first = build(tmp_path, tokenizer)
    payload['padding'] = {'length': 128}
    assert build(tmp_path, tokenizer).ordered_data_fingerprint == first.ordered_data_fingerprint
    payload['model']['vocab']['a'] = 2
    assert build(tmp_path, tokenizer).ordered_data_fingerprint != first.ordered_data_fingerprint


def test_each_row_history_is_absolute_after_omission_and_suffix_slicing(tmp_path, monkeypatch):
    samples = tuple(make_sample(tmp_path, index=i, segment_id=0) for i in range(2))
    samples = tuple(replace(s, base_context_ids=tuple(range(prefix)), continuous_prefix_token_count=prefix,
                            current_suffix_ids=tuple(range(12)), current_context_suffix_token_count=12,
                            continuous_suffix_token_count=14) for s, prefix in zip(samples, (100,120)))
    monkeypatch.setattr(data, 'build_current_image_batch_tensors', lambda *args: (None,None,None))
    batch = data.build_session_training_batch(samples, max_context_tokens=120,
        context_budget_kind='history_prefix', shared_prefix_token_count=100,
        shared_prefix_history_count=0, loaded_prefix_token_count=80, continuous_segment_id=0)
    assert batch.continuous_prefix_lengths == (100,100)
    assert batch.continuous_safe_commit_lengths == (100,120)
    full = [s.continuous_prefix_token_count+s.continuous_suffix_token_count for s in samples]
    assert tuple(total-int(mask.sum()) for total,mask in zip(full,batch.attention_mask)) == (80,80)
    full_batch = data.build_session_training_batch(samples, max_context_tokens=120,
        context_budget_kind='history_prefix', shared_prefix_token_count=100,
        shared_prefix_history_count=0, continuous_segment_id=0)
    # This slicer is the initial full-batch path; already-loaded batches go
    # directly to training and retain the same absolute metadata above.
    suffix = build_continuous_suffix_batch(full_batch)
    assert suffix.continuous_safe_commit_lengths == (100,120)
    assert tuple(total-int(mask.sum()) for total,mask in zip(full,suffix.attention_mask)) == (100,100)
    # The second full logical history is120, not shared100 or120+omitted80.
    bad = replace(samples[1], base_context_ids=tuple(range(121)), continuous_prefix_token_count=121)
    with pytest.raises(ValueError, match='history prefix'):
        data.build_session_training_batch((samples[0],bad), max_context_tokens=120,
            context_budget_kind='history_prefix', shared_prefix_token_count=100, shared_prefix_history_count=0,
            continuous_segment_id=0)


def test_only_raw_provenance_agreement_is_accepted_when_reblocking_samples(tmp_path, monkeypatch):
    _, tokenizer = raw_fixture(tmp_path, monkeypatch)
    planned = build(tmp_path, tokenizer)
    mixed = (replace(planned.samples[0], ordered_data_fingerprint='different'),)+planned.samples[1:]
    with pytest.raises(ValueError, match='provenance'):
        data.SessionTrainingBatchCycler.from_samples(mixed, max_history_prefix_tokens=256)


def test_completed_result_is_archived_for_next_decision_but_not_its_own_input(tmp_path, monkeypatch):
    turns, tokenizer = raw_fixture(tmp_path, monkeypatch, count=3)
    planned = build(tmp_path, tokenizer, N=1024)
    assert planned.samples[0].history_frame_count == 0
    entries = data.history_visual_entries_from_offset(planned.samples[1].history_state, 0)
    assert len(entries) == 1
    assert entries[0].frame_pair == (turns[0].current_frame_path, turns[0].result_frame_path)
    assert turns[1].result_frame_path not in entries[0].frame_pair
    future = (replace(turns[0], result_observation_us=turns[1].source_observation_us+1),) + turns[1:]
    monkeypatch.setattr(data, 'load_turns', _legacy_turn_loader(future))
    with pytest.raises(ValueError, match='future picture'):
        build(tmp_path, tokenizer, N=1024)
