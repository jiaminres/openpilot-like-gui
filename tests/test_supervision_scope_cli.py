from dataclasses import replace
from types import SimpleNamespace

import pytest

from guipilot.action_protocol import build_action_protocol,has_full_mouse_coordinate_protocol
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY,EXCLUDE_START_TOKENS,INCLUDE_START_TOKENS
from guipilot.training import cli
from guipilot.training.production_checkpoint import checkpoint_supervision_scope,checkpoint_loss_objective
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.token_loss_policy import TokenLossPolicy,COORDINATE_MASK_POLICY


def config(tmp_path,*extra):
    return cli.config_from_args(cli.build_arg_parser().parse_args(['--model-path',str(tmp_path/'base'),
        '--output-dir',str(tmp_path/'output'),'--dry-run',*extra]))


def saved_state(protocol, **settings):
    payload = protocol.to_dict()
    return {**settings, 'action_protocol': payload,
            'training_phase': {'phase_config': {**settings, 'action_protocol': payload}}}


@pytest.mark.parametrize('scope,starts',[(MOUSE_COORDINATES_ONLY,False),(EXCLUDE_START_TOKENS,False),(INCLUDE_START_TOKENS,True)])
def test_cli_new_three_way_scope_has_single_canonical_legacy_boolean(tmp_path,scope,starts):
    result=config(tmp_path,'--supervision-scope',scope)
    assert result.resolved_supervision_scope==scope and result.train_start_tokens is starts
    assert result.supervision_scope==scope


def test_cli_conflicting_explicit_old_and_new_flags_are_not_silently_reinterpreted(tmp_path):
    with pytest.raises(ValueError,match='conflicts'):
        config(tmp_path,'--supervision-scope',MOUSE_COORDINATES_ONLY,'--train-start-tokens')
    assert config(tmp_path,'--no-train-start-tokens').resolved_supervision_scope==EXCLUDE_START_TOKENS


def test_coordinate_prompt_is_automatic_and_continue_needs_stable_old_plan_proof(tmp_path):
    compact=build_action_protocol()
    source=SimpleNamespace(training_state=saved_state(compact, train_start_tokens=False))
    ordinary=config(tmp_path,'--supervision-scope',EXCLUDE_START_TOKENS)
    coord=replace(ordinary,supervision_scope=MOUSE_COORDINATES_ONLY)
    with pytest.raises(ValueError,match='旧计划验证'):
        cli.validate_supervision_scope_transition(replace(coord,training_operation='continue'),source)
    cli.validate_supervision_scope_transition(coord,source)  # Start keeps weights but consumes a new dataset phase.
    full=cli._resolve_training_action_protocol(source,start_new_data_phase=True,supervision_scope=MOUSE_COORDINATES_ONLY)
    assert has_full_mouse_coordinate_protocol(full)
    assert cli._resolve_training_action_protocol(source,start_new_data_phase=False,
        supervision_scope=INCLUDE_START_TOKENS)==compact
    saved=SimpleNamespace(training_state=saved_state(full, train_start_tokens=False,
        supervision_scope=MOUSE_COORDINATES_ONLY))
    assert cli._resolve_training_action_protocol(saved,start_new_data_phase=False,
        supervision_scope=MOUSE_COORDINATES_ONLY)==full
    assert cli._resolve_training_action_protocol(saved,start_new_data_phase=False,
        supervision_scope=EXCLUDE_START_TOKENS)==compact


def test_saved_scope_phase_prompt_and_inverse_profile_are_bound_in_one_contract(tmp_path):
    full=build_action_protocol(supervision_scope=MOUSE_COORDINATES_ONLY)
    profile=TokenLossPolicy.from_counts({9:2},ordered_data_fingerprint='a'*64,train_start_tokens=False,
        supervision_scope=MOUSE_COORDINATES_ONLY)
    state=saved_state(full, train_start_tokens=False, supervision_scope=MOUSE_COORDINATES_ONLY,
        loss_weighting='inverse_frequency',loss_mask_policy=COORDINATE_MASK_POLICY,loss_objective=profile.to_dict())
    assert checkpoint_supervision_scope(state)==MOUSE_COORDINATES_ONLY
    assert checkpoint_loss_objective(state)[1]==profile.to_dict()
    with pytest.raises(ValueError,match='prompt disagree'):
        checkpoint_supervision_scope(saved_state(build_action_protocol(), train_start_tokens=False,
            supervision_scope=MOUSE_COORDINATES_ONLY))
    with pytest.raises(ValueError,match='training phase'):
        checkpoint_supervision_scope({**state,'training_phase':{'phase_config':{'train_start_tokens':False,
            'supervision_scope':EXCLUDE_START_TOKENS}}})
    current=config(tmp_path,'--supervision-scope',MOUSE_COORDINATES_ONLY,
                   '--loss-weighting','inverse_frequency')
    phase=cli.build_training_phase(None,config=current,progress=SampleProgress('sample',0,1,0,0),
        loss_objective=profile.to_dict(),action_protocol=full)
    assert phase['phase_config']['supervision_scope']==MOUSE_COORDINATES_ONLY
    assert phase['phase_config']['loss_mask_policy']==COORDINATE_MASK_POLICY
