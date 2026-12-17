"""Canonical decision review is a projection, never another recorder/sampler."""
from dataclasses import replace
import json
import os
import subprocess
import sys

import pytest

from guipilot.decision_review import (
    DECISION_REVIEW_RECIPE,build_decision_review,decision_review_cache_key,load_decision_review,main,
)
from guipilot.capture import iter_recording_steps,load_recording_session
from guipilot.data.session_training import load_turns
from tests.test_decision_sample_contract import timeline,row


def held(root):
    return timeline(root,[row(0),row(20,('KEY_A',)),row(50,('KEY_A',)),row(80,('KEY_A',)),
        row(120),row(180),row(220,('KEY_B',)),row(260,('KEY_B',))],
        [row(10,('KEY_A',)),row(100),row(200,('KEY_B',))])


def files(root):
    return {str(path.relative_to(root)):path.read_bytes() for path in root.rglob('*') if path.is_file()}


def test_gui_reader_module_cold_import_has_no_torch_data_or_models():
    script="import sys; import guipilot.decision_review; assert 'torch' not in sys.modules; assert 'guipilot.data' not in sys.modules; assert 'guipilot.models' not in sys.modules"
    result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'},check=False)
    assert result.returncode==0,result.stderr


def test_projection_uses_exact_canonical_decisions_and_hides_polling_middle_without_any_source_write(tmp_path):
    root=held(tmp_path/'recording')
    before=files(root)
    turns,_=load_turns((root,))
    result=build_decision_review(root,turns=turns,steps=tuple(iter_recording_steps(root)),session=load_recording_session(root))
    assert result.recipe==DECISION_REVIEW_RECIPE
    assert [decision.source_step for decision in result.decisions]==[0,3,5]
    assert [decision.result_step for decision in result.decisions]==[3,5,7]
    assert [decision.action_token_ids for decision in result.decisions]==[turn.action_token_ids for turn in turns]
    assert [(d.decision_start_us,d.decision_end_us,d.hold_ms) for d in result.decisions]==[
        (turn.decision_start_us,turn.decision_end_us,turn.dt_ms) for turn in turns]
    assert [row.source_step for row in result.screenshots]==[0,3,5,7]
    assert result.screenshots[-1].role=='final_result' and result.screenshots[-1].decision_index is None
    assert result.decisions[0].action_segments[0].target_keys==('A',)
    assert result.decisions[1].action_segments[0].target_keys==()
    assert 'A' in result.decisions[0].human_action_text
    text=json.dumps(result.to_dict(),ensure_ascii=False)
    for forbidden in ('raw_input_event','event_index','event_count','legacy_poll','offset','不独立'):
        assert forbidden not in text
    assert files(root)==before
    assert not list(root.glob('*lock*'))


def test_pointer_trajectory_and_release_remain_complete_without_intermediate_review_images(tmp_path):
    root=timeline(tmp_path/'drag',
        [row(0),row(20,('KEY_A',),('MOUSE_LEFT',),1,1),row(70,('KEY_A',),('MOUSE_LEFT',),2,1),
         row(120,('KEY_A',),('MOUSE_LEFT',),2,2),row(150,('KEY_A',),('MOUSE_LEFT',),2,2),row(170),row(220)],
        [row(10,('KEY_A',),('MOUSE_LEFT',),1,1),row(60,('KEY_A',),('MOUSE_LEFT',),2,1),
         row(110,('KEY_A',),('MOUSE_LEFT',),2,2),row(160)])
    result=build_decision_review(root)
    first=result.decisions[0]
    assert len(first.action_segments)==3
    assert [part.dt_ms for part in first.action_segments]==[50,50,50]
    assert all(part.target_keys==('A',) and part.mouse_buttons==('left',) for part in first.action_segments)
    assert first.action_segments[0].abs_x_bin<first.action_segments[1].abs_x_bin==first.action_segments[2].abs_x_bin
    assert '左键' in first.human_action_text and 'gui_key' not in first.human_action_text
    assert [screen.source_step for screen in result.screenshots]==[0,4,6]


def test_semantic_annotation_without_pending_action_remains_a_boundary_not_fake_decision(tmp_path):
    root=held(tmp_path/'recording')
    path=root/'session.json'
    metadata=json.loads(path.read_text(encoding='utf-8'))
    metadata['frame_intent_overrides']={'7':{'mode':'empty','text':''}}
    path.write_text(json.dumps(metadata),encoding='utf-8')
    turns,_=load_turns((root,))
    result=build_decision_review(root)
    assert len(result.decisions)==len(turns)
    last=result.screenshots[-1]
    assert last.source_step==7 and last.role=='semantic_boundary'
    assert last.decision_index is None and last.intention_text==''


def test_lookup_maps_canonical_record_indices_to_raw_list_positions_without_guessing(tmp_path):
    root=held(tmp_path/'recording')
    turns,_=load_turns((root,))
    original=tuple(iter_recording_steps(root))
    mapping={int(step['step_index']):100+10*index for index,step in enumerate(original)}
    steps=tuple({**step,'step_index':mapping[int(step['step_index'])]} for step in original)
    remapped=tuple(replace(turn,source_step=mapping[turn.source_step],target_step=mapping[turn.target_step],
        annotation_step=mapping[turn.annotation_step]) for turn in turns)
    result=build_decision_review(root,turns=remapped,steps=steps,session=load_recording_session(root))
    assert [item.source_step for item in result.decisions]==[0,3,5]
    assert [item.result_step for item in result.decisions]==[3,5,7]
    assert all(item.annotation_step in range(len(steps)) for item in result.decisions)


def test_cached_json_reader_is_pure_and_roundtrips_all_segments(tmp_path,monkeypatch):
    root=held(tmp_path/'recording')
    projection=build_decision_review(root)
    cache=tmp_path/'cache.json'
    cache.write_text(json.dumps(projection.to_dict()),encoding='utf-8')
    import guipilot.decision_review as module
    monkeypatch.setattr(module,'build_decision_review',lambda *_a,**_k:pytest.fail('reader recomputed producer'))
    assert load_decision_review(cache)==projection


def test_end_timestamp_can_close_the_last_action_without_a_result_reference(tmp_path):
    root = held(tmp_path / "recording")
    turns, _ = load_turns((root,))
    last = replace(turns[-1], target_step=None, result_frame_path=None, result_observation_us=None)
    steps = tuple(iter_recording_steps(root))[:last.source_step + 1]
    projection = build_decision_review(root, turns=(*turns[:-1], last), steps=steps)
    action = projection.decisions[-1]
    assert action.result_step is None and action.result_image is None
    assert action.decision_end_us == last.decision_end_us
    assert projection.screenshots[-1].source_step == last.source_step
    assert projection.screenshots[-1].role == "decision_source"
    assert projection.screenshots[-1].decision_index == 2
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps(projection.to_dict()), encoding="utf-8")
    assert load_decision_review(cache) == projection


def test_idle_segment_terminal_is_visible_read_only_even_at_an_annotation_boundary(tmp_path):
    from tests.test_recorder_control_boundaries import _run_boundary_session
    from tests.test_recording_quality import _record

    root, _, _ = _run_boundary_session(tmp_path, idle=True)
    _record(root, "second")
    session = load_recording_session(root)
    session["frame_intent_overrides"] = {"1": {"mode": "empty", "text": ""}}
    projection = build_decision_review(root, session=session)
    screens = {screen.source_step: screen for screen in projection.screenshots}
    assert screens[1].role == "final_result" and screens[1].decision_index is None
    assert screens[5].role == "final_result" and screens[5].decision_index is None
    assert [d.source_step for d in projection.decisions] == [3, 4]


def test_projection_does_not_decode_images_or_hide_excluded_focus_boundary(tmp_path,monkeypatch):
    from PIL import Image
    root=held(tmp_path/'recording')
    path=root/'events.jsonl'
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    rows[1]['input_state']['focus']['focused']=False
    path.write_text(''.join(json.dumps(value)+'\n' for value in rows),encoding='utf-8')
    monkeypatch.setattr(Image,'open',lambda *_a,**_k:pytest.fail('projection decoded a screenshot'))
    turns,_=load_turns((root,))
    result=build_decision_review(root)
    assert [value.included for value in result.decisions]==[turn.loss_enabled for turn in turns]
    assert any(not value.included for value in result.decisions)


@pytest.mark.parametrize('change', ['unknown_role','result_with_action','invalid_source_path','bad_duration',
                                    'missing_index','missing_image','missing_result_screen','old_recipe'])
def test_cached_json_rejects_misleading_picture_roles_or_actions(tmp_path,change):
    root=held(tmp_path/'recording')
    value=build_decision_review(root).to_dict()
    # JSON roundtrip creates a mutable version of frozen nested tuples.
    value=json.loads(json.dumps(value))
    if change=='unknown_role':
        value['screenshots'][0]['role']='periodic_frame'
    elif change=='result_with_action':
        value['screenshots'][-1]['decision_index']=0
    elif change=='invalid_source_path':
        value['decisions'][0]['source_image']='../escape.png'
    elif change=='missing_index':
        value['decisions'][-1]['result_step']=None
    elif change=='missing_image':
        value['decisions'][-1]['result_image']=None
    elif change=='missing_result_screen':
        value['screenshots'].pop()
    elif change=='old_recipe':
        value['recipe']='canonical_decision_review_v1'
    else:
        value['decisions'][0]['training_hold_ms']+=1
    cache=tmp_path/'bad.json'
    cache.write_text(json.dumps(value),encoding='utf-8')
    with pytest.raises(ValueError):
        load_decision_review(cache)


def test_cli_writes_only_external_appdata_cache_and_preserves_source_snapshot(tmp_path,monkeypatch):
    root=held(tmp_path/'recording')
    appdata=tmp_path/'AppData'
    appdata.mkdir()
    monkeypatch.setenv('LOCALAPPDATA',str(appdata))
    before=files(root)
    output=appdata/'GuiPilot'/'review.json'
    assert main(['--session-dir',str(root),'--output',str(output)])==0
    result=load_decision_review(output)
    assert result.cache_key==decision_review_cache_key(root)
    assert result.decisions and files(root)==before
    with pytest.raises(SystemExit):
        main(['--session-dir',str(root),'--output',str(root/'forbidden.json')])
    assert files(root)==before and not (root/'forbidden.json').exists()


def test_cache_publication_failure_keeps_old_cache_and_cleans_only_its_appdata_temporary(tmp_path,monkeypatch):
    import guipilot.decision_review as module
    root=held(tmp_path/'recording')
    appdata=tmp_path/'AppData'
    appdata.mkdir()
    monkeypatch.setenv('LOCALAPPDATA',str(appdata))
    output=appdata/'cache.json'
    output.write_bytes(b'old verified cache')
    before=files(root)
    def reject(*args,**kwargs):raise OSError('cache publication interrupted')
    monkeypatch.setattr(module.os,'replace',reject)
    with pytest.raises(OSError,match='publication interrupted'):
        main(['--session-dir',str(root),'--output',str(output)])
    assert output.read_bytes()==b'old verified cache'
    assert not list(appdata.glob('.decision-review-*'))
    assert files(root)==before
