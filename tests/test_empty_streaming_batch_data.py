"""Loss-free microbatches never need a native-current image to maintain history."""
from dataclasses import fields,replace
from types import SimpleNamespace

import pytest
import torch

from guipilot.data.session_training import (SessionTrainingBatchCycler,SessionTrainingBuildConfig,
    TrainingMode,build_session_training_samples)
from guipilot.data.text_pair import build_continuous_prefix_replay_batch
from guipilot.training.qwen_lora_resident_training import (select_qwen_continuous_safe_commit_boundary,
    build_qwen_safe_commit_delta_replay_batch)
from tests.test_decision_sample_contract import timeline,row,Tokenizer


def cycler_fixture(tmp_path,*,mode='action_only',B=2,weighting='uniform'):
    root=timeline(tmp_path/'recording',
        [row(i*40,('KEY_A',) if i%2 else ()) for i in range(10)],
        [row(i*40+10,('KEY_A',) if i%2 else ()) for i in range(9)])
    samples=build_session_training_samples((root,),tokenizer=Tokenizer(),
        config=SessionTrainingBuildConfig(training_mode=mode,max_history_prefix_tokens=4096,
            history_frame_height=8,history_frame_width=16))
    # Deliberately loss-free custom samples retain the exact real producer
    # prefix/targets, without relabelling or rewriting the recording itself.
    values=tuple(replace(sample,turn=replace(sample.turn,training_mode=TrainingMode('exclude','fixture')),
        has_uncropped_history_metadata=False) for sample in samples[2:8])
    if weighting=='inverse_frequency':
        values=(*values[:-1],replace(values[-1],turn=replace(values[-1].turn,training_mode=TrainingMode('include','fixture'))))
    return SessionTrainingBatchCycler.from_samples(values,max_history_prefix_tokens=4096,micro_batch_size=B,
        train_start_tokens=False,loss_weighting=weighting)


def assert_batch_exact(left,right):
    for item in fields(left):
        a,b=getattr(left,item.name),getattr(right,item.name)
        if isinstance(a,torch.Tensor):
            assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b),item.name
        else:
            assert a==b,item.name


@pytest.mark.parametrize('mode',['action_only','history_only','joint'])
@pytest.mark.parametrize('B',[1,2,4])
def test_history_views_match_original_selector_root_and_delta_without_any_native_decode(tmp_path,monkeypatch,mode,B):
    cycler=cycler_fixture(tmp_path,mode=mode,B=B)
    meta=cycler.next_streaming_batch_metadata()
    original=cycler.build_batch_for_indices(meta.indices)
    assert meta.current_context_suffix_lengths==original.current_context_suffix_lengths
    assert meta.prefix_lengths==original.continuous_safe_commit_lengths
    assert meta.history_lengths==original.continuous_safe_commit_history_lengths
    root_reference=build_continuous_prefix_replay_batch(original)
    boundary=select_qwen_continuous_safe_commit_boundary(original,
        base_prefix_token_count=meta.shared_prefix_token_count,
        base_prefix_history_count=meta.shared_prefix_history_count)
    delta_reference=(None if boundary is None else build_qwen_safe_commit_delta_replay_batch(original,
        boundary=boundary,base_identity=SimpleNamespace(token_count=meta.shared_prefix_token_count,
            history_count=meta.shared_prefix_history_count,segment_id=meta.segment_id)))
    import guipilot.data.session_training as data
    monkeypatch.setattr(data,'build_current_image_batch_tensors',lambda *_a,**_k:pytest.fail('decoded native current image'))
    root,delta=cycler.build_unsupervised_streaming_history(meta)
    assert_batch_exact(root_reference,root)
    if delta_reference is None:
        assert delta is None
    else:
        assert_batch_exact(delta_reference,delta)
        assert meta.selected_safe_sample_index==boundary.sample_index
        assert meta.selected_safe_total_tokens==boundary.total_token_count
    assert cycler.sample_cursor==0  # assembling inputs is not committing a batch
    assert root.pixel_values is None and root.image_grid_thw is None
    if mode=='action_only':
        assert root.history_clips is None and (delta is None or delta.history_clips is None)
    else:
        assert root.history_clips.shape[2]==6
    for batch in (root,delta):
        if batch is not None:
            assert batch.input_ids.untyped_storage().nbytes()==batch.input_ids.numel()*batch.input_ids.element_size()


@pytest.mark.parametrize('mode',['action_only','joint'])
def test_existing_base_builds_only_identical_selected_safe_delta_and_keeps_current_picture_out(tmp_path,monkeypatch,mode):
    cycler=cycler_fixture(tmp_path,mode=mode,B=2)
    base_sample=cycler.samples[0]
    cycler.seek_sample_cursor(2)
    meta=cycler.next_streaming_batch_metadata()
    base=SimpleNamespace(token_count=base_sample.continuous_prefix_token_count,
        history_count=base_sample.history_frame_count,segment_id=meta.segment_id)
    full=cycler.build_batch_for_indices(meta.indices)
    selected=select_qwen_continuous_safe_commit_boundary(full,base_prefix_token_count=base.token_count,
        base_prefix_history_count=base.history_count)
    expected=build_qwen_safe_commit_delta_replay_batch(full,boundary=selected,base_identity=base)
    import guipilot.data.session_training as data
    loaded=[]
    original=data.load_history_rgb
    def history(path,**kwargs):
        loaded.append(path)
        return original(path,**kwargs)
    monkeypatch.setattr(data,'load_history_rgb',history)
    monkeypatch.setattr(data,'build_current_image_batch_tensors',lambda *_a,**_k:pytest.fail('native image decode'))
    root,delta=cycler.build_unsupervised_streaming_history(meta,loaded_prefix_token_count=base.token_count,
        loaded_history_start=base.history_count,loaded_segment_id=base.segment_id)
    assert root is None
    assert_batch_exact(expected,delta)
    selected_sample=cycler.samples[meta.indices[meta.selected_safe_sample_index]]
    assert selected_sample.turn.session_dir/selected_sample.current_image_path not in loaded


def test_empty_window_metadata_and_cursor_progress_use_no_tensors_no_pixels_and_no_repeated_label_scan(tmp_path,monkeypatch):
    cycler=cycler_fixture(tmp_path,B=2)
    fingerprint=cycler.input_plan_fingerprint
    import guipilot.data.session_training as data
    def forbidden(*args,**kwargs):raise AssertionError('metadata-only path allocated/decoded/rescanned')
    monkeypatch.setattr(data,'build_current_image_batch_tensors',forbidden)
    monkeypatch.setattr(data,'load_history_rgb',forbidden)
    monkeypatch.setattr(data,'session_training_supervised_target_count',forbidden)
    monkeypatch.setattr(data,'session_training_target_labels',forbidden)
    monkeypatch.setattr(torch,'tensor',forbidden)
    assert cycler.next_accumulation_window_size(3,3)==(3,0)
    assert cycler.next_accumulation_window_weight_mass(3,3)==(3,0.0)
    for expected in (0,2,4):
        meta=cycler.next_streaming_batch_metadata()
        assert meta.raw_cursor==expected and meta.supervised_count==meta.supervised_weight_mass==0
        assert meta.metrics['batch_size']==2
        cycler.commit_batch_indices(meta.raw_cursor,meta.indices)
    assert cycler.sample_cursor==6 and cycler.input_plan_fingerprint==fingerprint


def test_history_builder_rejects_stale_metadata_and_invalid_or_cross_segment_base(tmp_path):
    cycler=cycler_fixture(tmp_path,mode='joint',B=2)
    meta=cycler.next_streaming_batch_metadata()
    with pytest.raises(ValueError,match='another segment'):
        cycler.build_unsupervised_streaming_history(meta,loaded_segment_id=meta.segment_id+1)
    with pytest.raises(ValueError,match='both token and image-slot'):
        cycler.build_unsupervised_streaming_history(meta,loaded_prefix_token_count=0)
    with pytest.raises(ValueError,match='outside the shared safe prefix'):
        cycler.build_unsupervised_streaming_history(meta,loaded_prefix_token_count=meta.shared_prefix_token_count+1,
            loaded_history_start=meta.shared_prefix_history_count)
    cycler.commit_batch_indices(meta.raw_cursor,meta.indices)
    with pytest.raises(RuntimeError,match='stale'):
        cycler.build_unsupervised_streaming_history(meta)


def test_tied_safe_boundary_chooses_first_row_like_old_selector(tmp_path):
    cycler=cycler_fixture(tmp_path,B=2)
    source=cycler.samples[0]
    values=tuple(replace(source,turn=replace(source.turn,sequence_index=index)) for index in range(2))
    tied=SessionTrainingBatchCycler.from_samples(values,max_history_prefix_tokens=4096,micro_batch_size=2,
        train_start_tokens=False)
    meta=tied.next_streaming_batch_metadata()
    assert meta.selected_safe_sample_index==0
    root,delta=tied.build_unsupervised_streaming_history(meta)
    assert root is not None and delta is None


def test_inverse_frequency_history_views_have_owned_zero_weight_storage(tmp_path,monkeypatch):
    cycler=cycler_fixture(tmp_path,mode='joint',B=2,weighting='inverse_frequency')
    meta=cycler.next_streaming_batch_metadata()
    full=cycler.build_batch_for_indices(meta.indices)
    expected_root=build_continuous_prefix_replay_batch(full)
    boundary=select_qwen_continuous_safe_commit_boundary(full,base_prefix_token_count=meta.shared_prefix_token_count,
        base_prefix_history_count=meta.shared_prefix_history_count)
    expected_delta=build_qwen_safe_commit_delta_replay_batch(full,boundary=boundary,base_identity=SimpleNamespace(
        token_count=meta.shared_prefix_token_count,history_count=meta.shared_prefix_history_count,segment_id=meta.segment_id))
    import guipilot.data.session_training as data
    monkeypatch.setattr(data,'build_current_image_batch_tensors',lambda *_a,**_k:pytest.fail('native image decode'))
    root,delta=cycler.build_unsupervised_streaming_history(meta)
    assert_batch_exact(expected_root,root)
    assert_batch_exact(expected_delta,delta)
    assert root.loss_weights is not None and torch.count_nonzero(root.loss_weights)==0
    assert root.loss_weights.untyped_storage().nbytes()==root.loss_weights.numel()*4
    assert delta.loss_weights is None  # Same history-only contract as the existing core delta builder.
