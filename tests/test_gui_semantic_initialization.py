from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from guipilot.models.gui_semantic_initialization import (
    CALIBRATION_KIND, SEMANTIC_INITIALIZATION_KIND, apply_prepared_semantic_rows_,
    apply_semantic_rows_, prepare_semantic_rows, semantic_token_descriptions,
)
from guipilot.models.gui_tokens import GUI_TOKEN_COUNT, GUI_TOKEN_OFFSET_BY_TEXT
from guipilot.models.qwen_gui_vla import GuiVLAModelConfig


class Tokenizer:
    def __init__(self, ids=(1,2,1,3)):
        self.ids=ids
        self.calls=[]

    def encode(self,text,*,add_special_tokens):
        assert add_special_tokens is False
        assert '<' not in text and 'gui_' not in text
        self.calls.append(text)
        return list(self.ids)


def rows(hidden=4):
    # Distinct positive norms make all means/calibration safely nondegenerate.
    return torch.arange(1,8*hidden+1,dtype=torch.float32).reshape(8,hidden)*.1


def destination(hidden=4,dtype=torch.float32):
    return torch.full((GUI_TOKEN_COUNT,hidden),.123,dtype=dtype)


def test_scope_is_exactly_77_executable_keys_and_five_buttons_and_not_other_gui_families():
    descriptions=semantic_token_descriptions()
    assert len(descriptions)==82
    assert sum(tag.startswith('<|gui_key_') for tag in descriptions)==77
    assert sum(tag.startswith('<|gui_mb_') for tag in descriptions)==5
    assert descriptions['<|gui_key_000|>']=='按住键盘 A 键'
    assert descriptions['<|gui_key_026|>']=='按住主键盘数字 0 键'
    assert descriptions['<|gui_key_067|>']=='按住小键盘数字 0 键'
    assert descriptions['<|gui_key_052|>']=='按住键盘 Esc 键'
    assert descriptions['<|gui_mb_left|>']=='按住鼠标左键'
    assert '<|gui_key_077|>' not in descriptions
    assert all(any(tag.startswith(prefix) for prefix in ('<|gui_key_','<|gui_mb_')) for tag in descriptions)
    descriptions.clear()
    assert len(semantic_token_descriptions())==82


def test_key_description_uses_live_executor_vk_mapping_not_duplicate_index_meanings(monkeypatch):
    import guipilot.executor.keymap as keymap
    mapping=dict(keymap.GUI_KEY_WINDOWS_VK)
    mapping['gui_key_056'],mapping['gui_key_057']=mapping['gui_key_057'],mapping['gui_key_056']
    monkeypatch.setattr(keymap,'GUI_KEY_WINDOWS_VK',mapping)
    descriptions=semantic_token_descriptions()
    assert descriptions['<|gui_key_056|>']=='按住键盘向下方向键'
    assert descriptions['<|gui_key_057|>']=='按住键盘向上方向键'


def test_fp32_mean_preserves_repeated_native_tokens_then_calibrates_to_unique_row_median():
    tokenizer=Tokenizer()
    old=rows()
    dest=destination()
    before=dest.clone()
    plan=prepare_semantic_rows(tokenizer,base_vocab_size=len(old))
    assert len(tokenizer.calls)==82 and plan.unique_old_token_ids==(1,2,3)
    assert plan.description_token_ids[0]==(1,2,1,3)
    selected=old[list(plan.unique_old_token_ids)]
    expected_mean=old[[1,2,1,3]].mean(0)
    expected_norm=selected.norm(dim=1).sort().values[1]
    expected=expected_mean*(expected_norm/expected_mean.norm())
    result=apply_prepared_semantic_rows_(dest,selected,plan,noise_ratio=0)
    torch.testing.assert_close(dest[list(plan.destination_row_indices)],expected.expand(82,-1))
    other=torch.ones(GUI_TOKEN_COUNT,dtype=torch.bool)
    other[list(plan.destination_row_indices)]=False
    torch.testing.assert_close(dest[other],before[other],rtol=0,atol=0)
    assert result['covered_rows']==82 and result['fallback_rows']==4506
    assert result['calibration_kind']==CALIBRATION_KIND
    assert result['calibration_l2_norm']==float(expected_norm)
    assert result['kind']==SEMANTIC_INITIALIZATION_KIND and result['compute_dtype']=='float32'
    assert all(not isinstance(value,torch.Tensor) for value in result.values())
    json.dumps(result,allow_nan=False)


def test_even_unique_row_count_uses_standard_middle_pair_average_not_lower_median():
    tokenizer=Tokenizer((1,2))
    old=rows()
    dest=destination()
    result=apply_semantic_rows_(dest,old,tokenizer,base_vocab_size=len(old),noise_ratio=0)
    expected=(old[1].norm()+old[2].norm())*.5
    assert result['calibration_l2_norm']==float(expected)


def test_noise_is_one_percent_l2_per_row_reproducible_local_and_preserves_global_rng():
    old=rows()
    tokenizer=Tokenizer()
    plan=prepare_semantic_rows(tokenizer,base_vocab_size=len(old))
    clean,noisy,repeat,changed=(destination() for _ in range(4))
    result=apply_prepared_semantic_rows_(clean,old[[1,2,3]],plan,noise_ratio=0)
    state=torch.get_rng_state().clone()
    apply_prepared_semantic_rows_(noisy,old[[1,2,3]],plan,noise_ratio=.01,seed=0)
    torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
    apply_prepared_semantic_rows_(repeat,old[[1,2,3]],plan,noise_ratio=.01,seed=0)
    apply_prepared_semantic_rows_(changed,old[[1,2,3]],plan,noise_ratio=.01,seed=1)
    torch.testing.assert_close(noisy,repeat,rtol=0,atol=0)
    assert not torch.equal(noisy,changed)
    indices=list(plan.destination_row_indices)
    actual=(noisy[indices]-clean[indices]).norm(dim=1)
    torch.testing.assert_close(actual,torch.full((82,),result['calibration_l2_norm']*.01),rtol=2e-5,atol=2e-7)


def test_row_reader_is_called_once_for_only_unique_old_rows_and_full_matrix_is_not_copied():
    old=rows()
    calls=[]
    def reader(ids):
        calls.append(ids)
        return old[list(ids)]
    first,second=destination(),destination()
    apply_semantic_rows_(first,reader,Tokenizer(),base_vocab_size=len(old))
    apply_semantic_rows_(second,old,Tokenizer(),base_vocab_size=len(old))
    assert calls==[(1,2,3)]
    torch.testing.assert_close(first,second,rtol=0,atol=0)


@pytest.mark.parametrize('ids',[(),(1,8),(-1,), (True,), (1.0,)])
def test_empty_new_or_nonintegral_description_token_ids_are_rejected_before_any_write(ids):
    dest=destination()
    before=dest.clone()
    with pytest.raises(ValueError,match='native vocabulary IDs'):
        apply_semantic_rows_(dest,rows(),Tokenizer(ids),base_vocab_size=8)
    torch.testing.assert_close(dest,before,rtol=0,atol=0)


@pytest.mark.parametrize('bad', ['nan','zero','cancellation','tiny'])
def test_invalid_or_nearzero_native_rows_or_mean_fail_atomically(bad):
    old=rows()
    tokenizer=Tokenizer((1,2))
    if bad=='nan':
        old[1,0]=torch.nan
    elif bad=='zero':
        old[1]=0
    elif bad=='tiny':
        old[1]=1e-30
    else:
        old[2]=-old[1]
    dest=destination()
    before=dest.clone()
    with pytest.raises(ValueError,match='non-finite or near-zero'):
        apply_semantic_rows_(dest,old,tokenizer,base_vocab_size=8)
    torch.testing.assert_close(dest,before,rtol=0,atol=0)


def test_replacement_underflow_or_overflow_after_low_precision_conversion_is_rejected():
    for magnitude in (1e-9,1e10):
        dest=destination(dtype=torch.float16)
        before=dest.clone()
        with pytest.raises(ValueError,match='after destination conversion'):
            apply_semantic_rows_(dest,rows()*magnitude,Tokenizer(),base_vocab_size=8,noise_ratio=0)
        torch.testing.assert_close(dest,before,rtol=0,atol=0)


def test_plan_scope_or_checksum_tampering_is_rejected_without_writing_other_rows():
    plan=prepare_semantic_rows(Tokenizer(),base_vocab_size=8)
    dest=destination()
    before=dest.clone()
    altered=replace(plan,destination_row_indices=(0,)+plan.destination_row_indices[1:])
    with pytest.raises(ValueError,match='approved 82-token scope'):
        apply_prepared_semantic_rows_(dest,rows()[[1,2,3]],altered)
    with pytest.raises(ValueError,match='checksum'):
        apply_prepared_semantic_rows_(dest,rows()[[1,2,3]],replace(plan,description_sha256='0'*64))
    torch.testing.assert_close(dest,before,rtol=0,atol=0)


@pytest.mark.parametrize('ratio,seed',[(float('nan'),0),(float('inf'),0),(-.01,0),(.01,True),(.01,-1)])
def test_invalid_noise_configuration_is_rejected(ratio,seed):
    with pytest.raises(ValueError,match='noise ratio'):
        apply_semantic_rows_(destination(),rows(),Tokenizer(),base_vocab_size=8,noise_ratio=ratio,seed=seed)


def test_gui_token_mode_uses_semantic_initialization_and_respects_saved_descriptor():
    from guipilot.action_representation import GUI_TOKENS_V1

    assert GuiVLAModelConfig().input_embedding_initialization_kind==SEMANTIC_INITIALIZATION_KIND
    legacy = GuiVLAModelConfig.from_backbone_payload('unused',16,{},action_representation=GUI_TOKENS_V1)
    assert legacy.input_embedding_initialization_kind == SEMANTIC_INITIALIZATION_KIND
    native = GuiVLAModelConfig.from_backbone_payload('unused',16,{'vocab_size':248320})
    assert native.input_embedding_initialization_kind == 'native_frozen'
    old={'guipilot_training':{'version':1}}
    assert GuiVLAModelConfig.from_backbone_payload('unused',16,old).input_embedding_initialization_kind=='qwen_normal'
    saved={'guipilot_training':{'input_embedding':{'initialization':{'kind':SEMANTIC_INITIALIZATION_KIND,'seed':0}}}}
    assert GuiVLAModelConfig.from_backbone_payload('unused',16,saved).input_embedding_initialization_kind==SEMANTIC_INITIALIZATION_KIND
    assert saved['guipilot_training']['input_embedding']['initialization']['seed']==0
    with pytest.raises(ValueError,match='Unsupported input embedding initialization'):
        GuiVLAModelConfig(input_embedding_initialization_kind='other')
    with pytest.raises(ValueError,match='declarations disagree'):
        GuiVLAModelConfig.from_backbone_payload('unused',16,{'guipilot_training':{'input_embedding':{
            'initialization':{'kind':SEMANTIC_INITIALIZATION_KIND},'initialization_kind':'qwen_normal'}}})


def test_original_local_tokenizer_plan_contains_only_native_ids_and_no_model_or_cuda():
    from transformers import AutoTokenizer
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID
    source=Path.home()/'.cache/huggingface/manual_models/Qwen3.8-27B-ModelScope'
    if not (source/'tokenizer.json').is_file():
        pytest.skip('Local original Qwen tokenizer missing; downloads forbidden')
    tokenizer=AutoTokenizer.from_pretrained(str(source),local_files_only=True)
    plan=prepare_semantic_rows(tokenizer,base_vocab_size=GUI_BASE_TOKEN_ID)
    assert len(plan.descriptions)==82 and len(plan.destination_row_indices)==82
    assert all(0<=value<GUI_BASE_TOKEN_ID for value in plan.unique_old_token_ids)
    assert plan.destination_row_indices[0]==GUI_TOKEN_OFFSET_BY_TEXT['<|gui_key_000|>']


def test_cold_cpu_import_and_preparation_do_not_depend_on_warmed_action_imports():
    code='''
from guipilot.models.gui_semantic_initialization import prepare_semantic_rows
import torch
class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [1, 2]
plan=prepare_semantic_rows(Tokenizer(),base_vocab_size=8)
assert len(plan.descriptions)==82
assert not torch.cuda.is_initialized()
print('cold CPU semantic plan passed')
'''
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'},check=True)
    assert result.stdout.strip()=='cold CPU semantic plan passed'
