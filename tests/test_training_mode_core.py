import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from guipilot.model_training_mode import ACTION_ONLY,HISTORY_ONLY,JOINT
from guipilot.models.qwen_lora import configure_gui_training_modules
from guipilot.training.layers import set_trainability_for_lora_resident_training
from guipilot.training.non_backbone import load_qwen_resident_parameters
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import save_parameter_stores_hf_folder,save_named_tensor_state_hf_folder
from guipilot.training.qwen_lora_resident_training import (
    CpuResidentOptimizer,build_resident_trainable_modules,history_only_batch_has_no_visual_dependency,
    load_frozen_backbone_store_from_source,resolve_runtime_training_mode,restore_runtime_optimizer,
)
from guipilot.training.resident_gradient_arena import ResidentGradientArena
from tests.test_partitioned_output_head import TinyBackbone,recipe


class ModeModel(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.config=SimpleNamespace(training_mode=mode,gui_base_vocab_size=9,output_head_kind='partitioned',
            input_embedding_initialization_kind='qwen_normal')
        self.qwen=TinyBackbone().float()
        self.qwen.model.language_model.norm=nn.LayerNorm(4)
        self.qwen.model.visual=nn.Linear(4,4)
        self.memory_encoder=None if mode==ACTION_ONLY else nn.Linear(4,4)
        self.memory_bridge=None if mode==ACTION_ONLY else nn.Linear(4,4)
        configure_gui_training_modules(self,recipe())
        set_trainability_for_lora_resident_training(self)

    def forward(self,ids,native,history=None):
        hidden=self.qwen.get_input_embeddings()(ids)+self.qwen.model.visual(native).unsqueeze(1)
        if history is not None:
            assert self.memory_encoder is not None and self.memory_bridge is not None
            hidden=hidden+self.memory_bridge(torch.tanh(self.memory_encoder(history))).unsqueeze(1)
        layer=self.qwen.model.language_model.layers[0]
        hidden=hidden+layer.self_attn.o_proj(torch.tanh(layer.self_attn.q_proj(hidden)))
        return self.qwen.lm_head(self.qwen.model.language_model.norm(hidden))


@pytest.mark.parametrize('mode',[ACTION_ONLY,HISTORY_ONLY,JOINT])
def test_mode_backward_and_persistent_arena_optimizer_select_only_correct_parameters(mode):
    torch.manual_seed(42)
    model=ModeModel(mode)
    if mode==ACTION_ONLY:
        assert model.memory_encoder is None and model.memory_bridge is None
    arena=ResidentGradientArena.from_model(model,device=torch.device('cpu'),persistent=True)
    modules=build_resident_trainable_modules(model)
    names=tuple(name for name,p in model.named_parameters() if p.requires_grad)
    store=CpuMasterParameterStore.from_model(model,dtype=torch.float32,names=names)
    optimizer=CpuResidentOptimizer(modules,learning_rate=1e-3,resident_parameter_store=store,resident_gradient_arena=arena)
    try:
        ids=torch.tensor([[9,10]])
        logits=model(ids,torch.randn(1,4),None if mode==ACTION_ONLY else torch.randn(1,4))
        F.cross_entropy(logits.reshape(-1,12),torch.tensor([10,11])).backward()
        if mode==HISTORY_ONLY:
            for name,p in model.named_parameters():
                if name.startswith(('memory_encoder.','memory_bridge.')):
                    assert p.grad is not None and p.grad.count_nonzero()>0
                    assert arena.owns_parameter(p)
                else:
                    assert p.grad is None and not arena.owns_parameter(p)
            assert all(name.startswith(('memory_encoder.','memory_bridge.')) for name in optimizer.names)
        else:
            assert model.qwen.get_input_embeddings().trainable_rows.grad.count_nonzero()>0
            assert model.qwen.lm_head.trainable_rows.grad.count_nonzero()>0
            assert model.qwen.model.visual.weight.grad.count_nonzero()>0
            assert any(p.grad is not None and p.grad.count_nonzero()>0 for name,p in model.named_parameters() if 'lora_' in name)
        assert set(optimizer.names)==set(names)
        optimizer.step()
        assert optimizer.checkpoint_step==1
        assert not model.qwen.get_input_embeddings().weight.requires_grad
        assert model.qwen.get_input_embeddings().weight.grad is None
    finally:
        optimizer.close()
        arena.close()


def save_model_source(path,model,mode):
    path.mkdir()
    tensors={name:value.detach().cpu().contiguous() for name,value in model.state_dict().items()}
    filename='model.safetensors'
    save_file(tensors,path/filename)
    (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:filename for name in tensors}}))
    write_mode_config(path,mode)


def write_mode_config(path,mode):
    (path/'config.json').write_text(json.dumps({'guipilot_training':{'version':1,'training_mode':mode,
        'input_embedding':{'kind':'partitioned','base_vocab_size':9,'initialization':{'kind':'qwen_normal'}},
        'output_head':{'kind':'partitioned'},'lora_recipe':recipe().to_dict()}}))


def test_stage1_to_stage2_to_joint_restores_all_action_weights_bitwise_and_initializes_only_missing_history(tmp_path):
    source=ModeModel(ACTION_ONLY)
    with torch.no_grad():
        for index,(name,p) in enumerate(source.named_parameters()):
            if p.requires_grad:
                p.fill_(.1000001+index*.000013)
    original={name:p.detach().clone() for name,p in source.named_parameters()}
    first=tmp_path/'stage1'
    save_model_source(first,source,ACTION_ONLY)
    second_model=ModeModel(HISTORY_ONLY)
    with pytest.raises(RuntimeError,match='cannot initialize missing'):
        load_qwen_resident_parameters(second_model,model_path=first,device='cpu',dtype=torch.bfloat16)
    loaded=load_qwen_resident_parameters(second_model,model_path=first,device='cpu',dtype=torch.bfloat16,
        allow_missing_history_initialization=True)
    assert loaded.store.names and all(name.startswith(('memory_encoder.','memory_bridge.')) for name in loaded.store.names)
    assert all(name.startswith(('memory_encoder.','memory_bridge.')) for name in loaded.locally_initialized_parameter_names)
    for name,value in original.items():
        if name in loaded.frozen_store.names:
            torch.testing.assert_close(loaded.frozen_store.tensor(name),value,rtol=0,atol=0)
    backbone,passthrough,_=load_frozen_backbone_store_from_source(training_model=second_model,model_path=first,
        dtype=torch.float32,model_manifest=loaded.source_manifest)
    second=tmp_path/'stage2'
    save_parameter_stores_hf_folder(second,tuple(store for store in (backbone,passthrough,loaded.store,loaded.frozen_store) if store is not None))
    write_mode_config(second,HISTORY_ONLY)
    joint_model=ModeModel(JOINT)
    joint=load_qwen_resident_parameters(joint_model,model_path=second,device='cpu',dtype=torch.float32)
    assert joint.locally_initialized_parameter_names==()
    for name,value in original.items():
        if name in joint.store.names:
            torch.testing.assert_close(joint.store.tensor(name),value,rtol=0,atol=0)
    assert any(name.startswith('memory_encoder.') for name in joint.store.names)


def test_new_stage_history_exception_cannot_hide_missing_action_rows_or_lora(tmp_path):
    source=ModeModel(ACTION_ONLY)
    path=tmp_path/'source'
    save_model_source(path,source,ACTION_ONLY)
    index=json.loads((path/'model.safetensors.index.json').read_text())
    del index['weight_map']['qwen.model.language_model.layers.0.self_attn.q_proj.lora_b']
    (path/'model.safetensors.index.json').write_text(json.dumps(index))
    with pytest.raises(RuntimeError,match='cannot initialize missing'):
        load_qwen_resident_parameters(ModeModel(HISTORY_ONLY),model_path=path,device='cpu',dtype=torch.float32,
            allow_missing_history_initialization=True)


def test_mode_transition_is_independent_of_optimizer_inheritance_choice(tmp_path):
    write_mode_config(tmp_path,ACTION_ONLY)
    assert resolve_runtime_training_mode(tmp_path,HISTORY_ONLY,False)==(HISTORY_ONLY,ACTION_ONLY,True)
    assert resolve_runtime_training_mode(tmp_path,HISTORY_ONLY,True)==(HISTORY_ONLY,ACTION_ONLY,True)
    assert resolve_runtime_training_mode(tmp_path,None,False)==(ACTION_ONLY,ACTION_ONLY,False)
    calls=[]
    optimizer=SimpleNamespace(checkpoint_step=0,load_checkpoint_from_model_dir=lambda path:calls.append(path))
    restore_runtime_optimizer(optimizer,tmp_path,inherit_optimizer=False)
    assert calls==[] and optimizer.checkpoint_step==0 and not optimizer.inherit_optimizer
    restore_runtime_optimizer(optimizer,tmp_path)
    assert calls==[tmp_path]


def test_history_only_zero_history_first_sample_is_explicitly_nondifferentiable_not_a_fake_update():
    model=SimpleNamespace(config=SimpleNamespace(training_mode=HISTORY_ONLY))
    batch=SimpleNamespace(history_clips=None,continuous_safe_commit_history_lengths=(0,),continuous_prefix_history_lengths=(0,))
    assert history_only_batch_has_no_visual_dependency(model,batch)
    batch.continuous_safe_commit_history_lengths=(1,)
    assert not history_only_batch_has_no_visual_dependency(model,batch)


def cpu_optimizer(model):
    names=tuple(name for name,p in model.named_parameters() if p.requires_grad)
    store=CpuMasterParameterStore.from_model(model,dtype=torch.float32,names=names)
    return CpuResidentOptimizer(build_resident_trainable_modules(model),learning_rate=1e-3,resident_parameter_store=store)


def save_adam(path,optimizer):
    path.mkdir(exist_ok=True)
    save_named_tensor_state_hf_folder(path,optimizer.checkpoint_state_tensor_views(),
        index_filename='optimizer.safetensors.index.json',shard_prefix='optimizer',
        metadata=optimizer.checkpoint_state_metadata(),max_shard_bytes=1024)


def test_named_optimizer_mode_inheritance_restores_common_and_new_history_starts_own_step_zero(tmp_path):
    source=cpu_optimizer(ModeModel(ACTION_ONLY))
    destination=cpu_optimizer(ModeModel(JOINT))
    restored=cpu_optimizer(ModeModel(JOINT))
    try:
        for _ in range(2):
            for parameter in source.named_parameters().values():
                parameter.grad=torch.ones_like(parameter)
            source.step()
        save_adam(tmp_path/'old',source)
        destination.load_checkpoint_from_model_dir(tmp_path/'old',compatible=True)
        assert destination.checkpoint_step==2
        new={name for name in destination.names if name.startswith(('memory_encoder.','memory_bridge.'))}
        assert new
        for name,step in destination.cpu_optimizer.parameter_steps.items():
            assert step==(0 if name in new else 2)
        for name in source.names:
            torch.testing.assert_close(destination.cpu_optimizer.state_tensor_views()['exp_avg.'+name],
                source.cpu_optimizer.state_tensor_views()['exp_avg.'+name],rtol=0,atol=0)
        for name,parameter in destination.named_parameters().items():
            parameter.grad=torch.ones_like(parameter) if name in new else None
        destination.step()
        assert destination.checkpoint_step==3
        assert all(destination.cpu_optimizer.parameter_steps[name]==1 for name in new)
        assert all(destination.cpu_optimizer.parameter_steps[name]==2 for name in set(destination.names)-new)
        save_adam(tmp_path/'new',destination)
        restored.load_checkpoint_from_model_dir(tmp_path/'new')
        assert restored.cpu_optimizer.parameter_steps==destination.cpu_optimizer.parameter_steps
        assert restored.checkpoint_step==3
    finally:
        source.close()
        destination.close()
        restored.close()


def test_user_can_disable_inheritance_without_resetting_or_overwriting_model_weights(tmp_path):
    model=ModeModel(JOINT)
    optimizer=cpu_optimizer(model)
    before={name:parameter.detach().clone() for name,parameter in model.named_parameters()}
    try:
        restore_runtime_optimizer(optimizer,tmp_path,inherit_optimizer=False)
        assert optimizer.checkpoint_step==0 and all(value==0 for value in optimizer.cpu_optimizer.parameter_steps.values())
        for name,parameter in model.named_parameters():
            torch.testing.assert_close(parameter,before[name],rtol=0,atol=0)
        assert optimizer.optimizer_inheritance_summary['reason']=='user_disabled'
    finally:
        optimizer.close()
