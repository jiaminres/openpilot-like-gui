"""Coordinate loss is a positional mask, not row freezing or token deletion."""
from dataclasses import replace
import math

import pytest
import torch

from guipilot.data.session_training import (SessionTrainingBatchCycler,session_training_target_labels,
    session_training_supervised_target_count)
from guipilot.models.gui_tokens import GUI_TOKEN_ID_BY_TEXT as T,QWEN_IM_END_TOKEN_ID
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY,EXCLUDE_START_TOKENS,INCLUDE_START_TOKENS
from tests.test_session_start_token_loss import samples as samples,recording as recording,_assert_same_input_batch


def sample_with_actions(sample,actions,*,intent=()):
    prefix=(T['<intention>'],*intent,T['</intention>'],1010) if intent else ()
    target=(*prefix,*actions,QWEN_IM_END_TOKEN_ID,1010)
    return replace(sample,turn=replace(sample.turn,action_token_ids=tuple(actions)),target_ids=target,
        continuous_suffix_token_count=len(sample.current_suffix_ids)+len(target),program_separator_token_ids=(1010,),
        has_uncropped_history_metadata=False)


def pointer_target():
    return (T['<|gui_action_step_begin|>'],T['<|gui_dt_150ms|>'],T['<|gui_mode_abs_pointer|>'],
        T['<|gui_abs_x_0742|>'],T['<|gui_abs_y_0517|>'],T['<|gui_mb_left|>'],T['<|gui_action_step_end|>'],
        T['<|gui_action_step_begin|>'],T['<|gui_dt_100ms|>'],T['<|gui_mode_rel_mouse|>'],
        T['<|gui_dx_0513|>'],T['<|gui_dy_0511|>'],T['<|gui_key_000|>'],T['<|gui_action_step_end|>'])


def test_coordinates_only_action_fragment_positions_not_intent_tags_or_body_coordinates(samples):
    value=sample_with_actions(samples[0],pointer_target(),intent=(42,1010,T['<|gui_abs_x_0001|>']))
    labels=session_training_target_labels(value,supervision_scope=MOUSE_COORDINATES_ONLY)
    expected=(T['<|gui_abs_x_0742|>'],T['<|gui_abs_y_0517|>'],T['<|gui_dx_0513|>'],T['<|gui_dy_0511|>'])
    assert tuple(token for token in labels if token!=-100)==expected
    assert labels[3]==-100  # Same special coordinate ID inside intention is NOT an action position.
    assert session_training_supervised_target_count(value,supervision_scope=MOUSE_COORDINATES_ONLY)==4
    assert value.target_ids[3]==T['<|gui_abs_x_0001|>']


def test_existing_two_scopes_preserve_legacy_exact_masks(samples):
    for value in samples:
        assert session_training_target_labels(value,supervision_scope=INCLUDE_START_TOKENS)==session_training_target_labels(value,train_start_tokens=True)
        assert session_training_target_labels(value,supervision_scope=EXCLUDE_START_TOKENS)==session_training_target_labels(value,train_start_tokens=False)


def test_empty_coordinate_batch_is_legal_but_window_mass_and_all_counts_match_actual_labels(samples):
    keyboard=(T['<|gui_action_step_begin|>'],T['<|gui_dt_100ms|>'],T['<|gui_key_000|>'],T['<|gui_action_step_end|>'])
    values=(sample_with_actions(samples[0],keyboard),sample_with_actions(samples[0],pointer_target()))
    common=dict(max_history_prefix_tokens=2048,micro_batch_size=1,loss_weighting='inverse_frequency')
    cycler=SessionTrainingBatchCycler.from_samples(values,supervision_scope=MOUSE_COORDINATES_ONLY,**common)
    assert cycler.next_accumulation_window_size(2,2)==(2,4)
    size,mass=cycler.next_accumulation_window_weight_mass(2,2)
    assert size==2 and mass==4.0
    first=cycler.batch_for_step()
    assert torch.all(first.labels==-100) and torch.all(first.loss_weights==0)
    second=cycler.batch_for_step()
    assert int((second.labels[:,1:]!=-100).sum())==4
    assert math.fsum(second.loss_weights[:,1:].double().flatten().tolist())==mass
    assert cycler.sample_cursor==2
    assert cycler.token_loss_policy.to_dict()['version']==2
    assert cycler.token_loss_policy.supervision_scope==MOUSE_COORDINATES_ONLY


@pytest.mark.parametrize('weighting',['uniform','inverse_frequency'])
def test_whole_dataset_without_coordinate_positions_is_explicitly_rejected(samples,weighting):
    keyboard=(T['<|gui_action_step_begin|>'],T['<|gui_dt_100ms|>'],T['<|gui_key_000|>'],T['<|gui_action_step_end|>'])
    value=sample_with_actions(samples[0],keyboard)
    with pytest.raises(ValueError,match='no supervised mouse-coordinate positions'):
        SessionTrainingBatchCycler.from_samples((value,),supervision_scope=MOUSE_COORDINATES_ONLY,
            max_history_prefix_tokens=2048,loss_weighting=weighting)


def test_scope_changes_only_labels_inputs_targets_and_stable_identity_unchanged_for_same_prompt(samples):
    value=sample_with_actions(samples[0],pointer_target())
    a=SessionTrainingBatchCycler.from_samples((value,),max_history_prefix_tokens=2048,train_start_tokens=False)
    b=SessionTrainingBatchCycler.from_samples((value,),max_history_prefix_tokens=2048,supervision_scope=MOUSE_COORDINATES_ONLY)
    _assert_same_input_batch(a.batch_for_step(),b.batch_for_step())
    for field in ('sample_fingerprint','dataset_fingerprint','ordered_data_fingerprint','input_plan_fingerprint'):
        assert getattr(a,field)==getattr(b,field)
