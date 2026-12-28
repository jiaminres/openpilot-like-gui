"""The coordinate table is scope-bound; ordinary scopes share the plain-intent protocol."""
import hashlib
import json
from pathlib import Path
import re

import pytest

from guipilot.action_protocol import (ActionProtocol,build_action_protocol,compose_system_prompt,
    has_full_mouse_coordinate_protocol,validate_coordinate_system_prompt_budget)
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY,EXCLUDE_START_TOKENS,INCLUDE_START_TOKENS
from guipilot.data.session_training import (SessionTrainingBuildConfig,build_session_training_cycler,
    load_qwen_tokenizer_for_gui)
from guipilot.inference.conversation import system_message_ids
from tests.test_decision_sample_contract import timeline,row

BASE = Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.8-27B-ModelScope"


def test_ordinary_scopes_share_the_plain_intent_checksum_without_the_full_coordinate_prompt():
    legacy=build_action_protocol()
    assert legacy.checksum=='2d3c048fc0ea516385ebbc8eb5a6ea66289771f0fc538f767ee56c971d459b37'
    assert "简短意图正文" in legacy.text and "<intention>" not in legacy.text
    for scope in (None,INCLUDE_START_TOKENS,EXCLUDE_START_TOKENS):
        assert build_action_protocol(supervision_scope=scope).to_dict()==legacy.to_dict()
        assert not has_full_mouse_coordinate_protocol(build_action_protocol(supervision_scope=scope))
    assert SessionTrainingBuildConfig().action_protocol is None
    assert SessionTrainingBuildConfig(train_start_tokens=False).action_protocol is None


def test_full_prompt_enumerates_every_actual_coordinate_and_explicit_numeric_meaning():
    protocol=build_action_protocol(supervision_scope=MOUSE_COORDINATES_ONLY)
    assert has_full_mouse_coordinate_protocol(protocol)
    entries=re.findall(r'<\|gui_(abs_x|abs_y|dx|dy)_(\d{4})\|>(-?\d+)(?=<\||\n|$)',protocol.text)
    assert len(entries)==4096
    assert {(family,int(number)):int(value) for family,number,value in entries}=={
        (family,index):index if family.startswith('abs_') else index-512
        for family in ('abs_x','abs_y','dx','dy') for index in range(1024)}
    assert 'DNF' in protocol.text and '单位' in protocol.text
    assert ActionProtocol.from_dict(protocol.to_dict())==protocol
    text=compose_system_prompt('DNF助手',protocol=protocol)
    assert compose_system_prompt(text,protocol=protocol)==text
    for dangerous in ('<|im_','<|image_','<|vision_','<|gui_reserved_','<think'):
        assert dangerous not in protocol.text


def test_coordinate_scope_automatically_selects_full_protocol_and_rejects_wrong_explicit_one():
    config=SessionTrainingBuildConfig(supervision_scope=MOUSE_COORDINATES_ONLY)
    assert config.train_start_tokens is False and has_full_mouse_coordinate_protocol(config.action_protocol)
    with pytest.raises(ValueError,match='complete frozen mouse-coordinate protocol'):
        SessionTrainingBuildConfig(supervision_scope=MOUSE_COORDINATES_ONLY,action_protocol=build_action_protocol())


@pytest.mark.skipif(not BASE.is_dir(),reason='the project original local tokenizer is unavailable')
def test_actual_project_tokenizer_full_session1_and_2_systems_fit_20000_and_small_context_fails(tmp_path):
    tokenizer=load_qwen_tokenizer_for_gui(BASE)
    protocol=build_action_protocol(supervision_scope=MOUSE_COORDINATES_ONLY)
    for root in (Path('D:/dnf-session'),Path('D:/dnf-session2')):
        if not (root/'session.json').exists():
            continue
        before=hashlib.sha256((root/'session.json').read_bytes()).hexdigest()
        domain=json.loads((root/'session.json').read_text(encoding='utf-8'))['session']['system_prompt']
        report=validate_coordinate_system_prompt_budget(tokenizer,domain,protocol)
        assert report['system_token_count']==len(system_message_ids(tokenizer,domain,protocol=protocol))
        assert report['system_token_count']==len(system_message_ids(tokenizer,domain))
        assert report['system_token_count']<=20000
        assert hashlib.sha256((root/'session.json').read_bytes()).hexdigest()==before
    recording=timeline(tmp_path/'source',[row(0),row(30),row(80)],[row(10,('KEY_A',)),row(50)])
    from guipilot.capture import load_recording_session
    from guipilot.recorder.review_metadata import write_recording_session_metadata
    saved = load_recording_session(recording)
    saved['session']['system_prompt'] = compose_system_prompt('测试场景', protocol=protocol)
    write_recording_session_metadata(recording, saved)
    with pytest.raises(ValueError,match='coordinate system prompt uses .*max_history_prefix_tokens=8192'):
        build_session_training_cycler((recording,),tokenizer=tokenizer,
            config=SessionTrainingBuildConfig(supervision_scope=MOUSE_COORDINATES_ONLY,max_history_prefix_tokens=8192))
    with pytest.raises(ValueError,match='exceeds its token budget'):
        validate_coordinate_system_prompt_budget(tokenizer,'超长领域说明'*10000,protocol)
