"""Original frozen word matrices, explicit historical slots and exact bounded native CE."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from guipilot.action_representation import NATIVE_TEXT_V1,GUI_TOKENS_V1
from guipilot.models.qwen_gui_vla import GuiVLAModel,GuiVLAModelConfig,prepare_gui_vla_inputs_embeds
from guipilot.models.qwen_lora import configure_gui_training_modules,LoRARecipe
from guipilot.training.layers import set_trainability_for_lora_resident_training
from guipilot.training.frozen_head_loss import chunked_frozen_linear_cross_entropy
from guipilot.training import qwen_lora_resident_training as core
from guipilot.training.non_backbone import load_qwen_resident_parameters
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.config import TrainingRuntimeConfig
from guipilot.training.context_resume import PreparedContextResume
from guipilot.training.sample_progress import SampleProgress
from guipilot.training import cli
from guipilot.training.production_checkpoint import load_production_checkpoint_manifest
from guipilot.action_protocol import build_action_protocol
from guipilot.data.text_pair import GuiTextPairBatch
from guipilot.training.cpu_cache_bank import CacheBoundaryId
from tests.test_training_cli import FakeCheckpointOptimizer
from tests.test_qwen_lora import _FakeDecoderLayer
from tests.test_training_mode_data_and_inference import tiny_config


class Qwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        self.model.language_model=nn.Module()
        self.model.language_model.config=SimpleNamespace(initializer_range=.02)
        self.model.language_model.embed_tokens=nn.Embedding(32,8)
        self.model.language_model.norm=nn.LayerNorm(8)
        self.model.language_model.layers=nn.ModuleList([_FakeDecoderLayer(),_FakeDecoderLayer(linear_attention=True)])
        self.model.visual=nn.Linear(8,8,bias=False)
        self.lm_head=nn.Linear(8,32,bias=False)
    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens
    def set_input_embeddings(self,value):
        self.model.language_model.embed_tokens=value
    def resize_token_embeddings(self,*args):
        pytest.fail('Native model must never resize either word matrix')


def config():
    old=tiny_config('joint')
    return replace(old,action_representation=NATIVE_TEXT_V1,gui_base_vocab_size=32,final_vocab_size=32,
        gui_frame_memory_pad_id=2,bridge=replace(old.bridge,qwen_hidden_dim=8))


def test_raw_payload_is_native_joint_but_saved_legacy_remains_unchanged():
    payload={'text_config':{'vocab_size':32}}
    native=GuiVLAModelConfig.from_backbone_payload('raw',8,payload)
    assert native.action_representation==NATIVE_TEXT_V1 and native.training_mode=='joint'
    assert native.final_vocab_size==native.gui_base_vocab_size==32
    assert native.output_head_kind==native.input_embedding_initialization_kind=='native_frozen'
    legacy=GuiVLAModelConfig.from_backbone_payload('raw',8,payload,action_representation=GUI_TOKENS_V1)
    assert legacy.final_vocab_size>legacy.gui_base_vocab_size and legacy.output_head_kind=='partitioned'
    saved={'guipilot_training':{'version':1}}
    assert GuiVLAModelConfig.from_backbone_payload('old',8,saved).action_representation==GUI_TOKENS_V1
    with pytest.raises(ValueError,match='silently'):
        GuiVLAModelConfig.from_backbone_payload('old',8,saved,action_representation=NATIVE_TEXT_V1)


def test_native_configuration_preserves_word_objects_weights_and_has_no_vocabulary_adapters():
    qwen=Qwen()
    embedding,head=qwen.get_input_embeddings(),qwen.lm_head
    old_input,old_output=embedding.weight.detach().clone(),head.weight.detach().clone()
    model=GuiVLAModel(qwen,config())
    configure_gui_training_modules(model,recipe=LoRARecipe(attention_rank=2,shared_mlp_rank=2,expert_rank=2,dense_mlp_rank=2,head_rank=2))
    set_trainability_for_lora_resident_training(model)
    assert model.qwen.get_input_embeddings() is embedding and model.qwen.lm_head is head
    assert torch.equal(embedding.weight,old_input) and torch.equal(head.weight,old_output)
    assert not embedding.weight.requires_grad and not head.weight.requires_grad
    with pytest.raises(ValueError,match='fixed'):
        model.resize_qwen_token_embeddings(33)
    assert all(not name.endswith(('trainable_rows','lm_head.lora_a','lm_head.lora_b')) for name,_ in model.named_parameters())
    assert all(parameter.requires_grad for parameter in model.memory_encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.memory_bridge.parameters())
    assert all(parameter.requires_grad for parameter in model.qwen.model.visual.parameters())
    fragment=core.build_guipilot_training_artifact_config(model,lora_recipe=LoRARecipe(attention_rank=2))['guipilot_training']
    assert fragment['native_vocab_size']==32 and 'token_schema' not in fragment
    assert fragment['semantic_action_schema'] and fragment['output_head']['kind']=='native_frozen'


def test_explicit_history_mask_never_replaces_literal_pad_or_current_native_image(monkeypatch):
    import guipilot.models.qwen_gui_vla as module
    model=GuiVLAModel(Qwen(),config())
    configure_gui_training_modules(model,recipe=LoRARecipe(attention_rank=2))
    set_trainability_for_lora_resident_training(model)
    ids=torch.tensor([[2,2,3,10]])  # first 2 is ordinary text; second owns one historical slot
    mask=torch.tensor([[False,True,False,False]])
    literal=model.qwen.get_input_embeddings()(ids)[0,0].clone()
    monkeypatch.setattr(module,'qwen_native_image_embeds',lambda qwen,pixels,*args:qwen.model.visual(pixels))
    monkeypatch.setattr(module,'qwen_placeholder_mask',lambda qwen,input_ids,embeds,**kwargs:
        ((input_ids==3).unsqueeze(-1).expand_as(embeds),None))
    hidden,_=prepare_gui_vla_inputs_embeds(model,input_ids=ids,history_memory_mask=mask,
        history_clips=torch.randint(0,255,(1,1,6,32,64),dtype=torch.uint8),frame_indices=torch.tensor([[0]]),
        pixel_values=torch.ones((1,8)),image_grid_thw=torch.tensor([[1,1,1]]),position_ids=torch.arange(4)[None])
    assert torch.equal(hidden[0,0],literal)
    assert torch.equal(hidden[0,2],model.qwen.model.visual(torch.ones((1,8)))[0])
    prediction=hidden+model.qwen.model.language_model.layers[0].self_attn.q_proj(hidden)
    labels=torch.tensor([[-100,-100,12,13]])
    core.masked_causal_lm_loss_from_hidden(prediction,model.qwen.lm_head,labels,require_fused=False).backward()
    assert model.memory_encoder.stem.weight.grad is not None
    assert model.memory_bridge.proj1.weight.grad is not None
    assert model.qwen.model.visual.weight.grad is not None
    assert model.qwen.lm_head.weight.grad is None and model.qwen.get_input_embeddings().weight.grad is None
    with pytest.raises(ValueError,match='explicit slot'):
        model.prepare_inputs_embeds(ids,torch.zeros((1,1,6,32,64)))
    with pytest.raises(ValueError,match='non-history'):
        model.prepare_inputs_embeds(ids,torch.zeros((1,1,6,32,64)),history_memory_mask=torch.tensor([[False,False,True,False]]))


@pytest.mark.parametrize('weighted',[False,True])
@pytest.mark.parametrize('chunk',[1,4,64])
def test_native_chunked_softmax_matches_full_vocab_and_hidden_gradient(weighted,chunk):
    torch.manual_seed(3)
    weight=torch.randn(11,7,dtype=torch.float64)
    hidden=torch.randn(5,7,dtype=torch.float64,requires_grad=True)
    labels=torch.tensor([0,3,5,8,10])
    weights=torch.tensor([.01,4.,.5,2.,1.],dtype=torch.float64) if weighted else None
    actual,raw=chunked_frozen_linear_cross_entropy(weight,hidden,labels,chunk_size=chunk,
        token_weights=weights,return_unweighted_loss=True)
    gradient,=torch.autograd.grad(actual,hidden)
    reference=hidden.detach().clone().requires_grad_(True)
    losses=torch.nn.functional.cross_entropy(reference@weight.T,labels,reduction='none')
    expected=losses.mean() if weights is None else (losses*weights).sum()/weights.sum()
    expected_gradient,=torch.autograd.grad(expected,reference)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(raw,losses.mean(),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(gradient,expected_gradient,rtol=1e-12,atol=1e-12)
    assert weight.grad is None


def test_native_loader_never_initializes_vocabulary_and_preserves_frozen_cpu_values(tmp_path,monkeypatch):
    import guipilot.models.gui_semantic_initialization as semantic
    original=Qwen()
    tensors={name:value.contiguous() for name,value in original.state_dict().items()}
    save_file(tensors,tmp_path/'model.safetensors')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:'model.safetensors' for name in tensors}}),encoding='utf-8')
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'qwen3_5','text_config':{'vocab_size':32,'hidden_size':8}}),encoding='utf-8')
    monkeypatch.setattr(semantic,'prepare_semantic_rows',lambda *args,**kwargs:pytest.fail('No GUI initialization'))
    with torch.device('meta'):
        model=GuiVLAModel(Qwen(),config())
    configure_gui_training_modules(model,recipe=LoRARecipe(attention_rank=2))
    set_trainability_for_lora_resident_training(model)
    result=load_qwen_resident_parameters(model,model_path=tmp_path,device='cpu',dtype=torch.float32)
    assert result.stats.padded_tensor_count==0
    assert result.input_embedding_initialization_receipt=={'kind':'native_frozen','vocab_size':32}
    for internal,source in (('qwen.model.language_model.embed_tokens.weight','model.language_model.embed_tokens.weight'),
                            ('qwen.lm_head.weight','lm_head.weight')):
        assert internal not in result.store.names and internal in result.frozen_store.names
        assert torch.equal(result.frozen_store.tensor(internal),tensors[source])


def test_native_safe_history_delta_keeps_only_its_explicit_slot_mask():
    ids=torch.tensor([[2,2,3,10]])
    mask=torch.tensor([[False,True,False,False]])
    batch=GuiTextPairBatch(input_ids=ids,labels=torch.tensor([[-100,-100,-100,10]]),attention_mask=torch.ones_like(ids),
        context_lengths=(3,),target_lengths=(1,),target_chunk_starts=(0,),history_memory_mask=mask,
        history_clips=torch.zeros((1,1,6,32,64),dtype=torch.uint8),frame_indices=torch.tensor([[0]]),
        continuous_prefix_lengths=(0,),continuous_safe_commit_lengths=(2,),continuous_prefix_history_lengths=(0,),
        continuous_safe_commit_history_lengths=(1,),mm_token_type_ids=torch.tensor([[0,0,1,0]]))
    boundary=core.select_qwen_continuous_safe_commit_boundary(batch,base_prefix_token_count=0,base_prefix_history_count=0)
    delta=core.build_qwen_safe_commit_delta_replay_batch(batch,boundary=boundary,base_identity=CacheBoundaryId(0,0,0,0))
    assert delta.history_memory_mask.tolist()==[[False,True]]
    assert delta.history_memory_mask.data_ptr()!=mask.data_ptr()
    assert delta.pixel_values is None and not bool((delta.mm_token_type_ids==1).any())


@pytest.mark.parametrize('scope',['include_start_tokens','mouse_coordinates_only'])
def test_native_full_export_keeps_original_shapes_values_and_saved_model_contract(tmp_path,scope):
    source=tmp_path/'source'
    source.mkdir()
    qwen=Qwen()
    originals={name:value.contiguous() for name,value in qwen.state_dict().items()}
    save_file(originals,source/'model.safetensors')
    (source/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:'model.safetensors' for name in originals}}),encoding='utf-8')
    (source/'config.json').write_text(json.dumps({'model_type':'qwen3_5','vocab_size':32,
        'text_config':{'hidden_size':8,'vocab_size':32,'num_hidden_layers':2,
            'num_attention_heads':2,'num_key_value_heads':1,'intermediate_size':16,
            'linear_num_key_heads':1,'linear_num_value_heads':1,'linear_key_head_dim':4,'linear_value_head_dim':8,
            'layer_types':['full_attention','linear_attention']},'vision_config':{'out_hidden_size':8}}),encoding='utf-8')
    before={path.name:path.read_bytes() for path in source.iterdir()}
    model=GuiVLAModel(qwen,config())
    recipe=LoRARecipe(attention_rank=2,shared_mlp_rank=2,expert_rank=2,dense_mlp_rank=2,head_rank=2)
    configure_gui_training_modules(model,recipe=recipe)
    set_trainability_for_lora_resident_training(model)
    params=dict(model.named_parameters())
    master=CpuMasterParameterStore.from_model(model,dtype=torch.float32)
    backbone=master.subset(name for name,p in params.items() if '.layers.' in name and not p.requires_grad)
    resident=master.subset(name for name,p in params.items() if p.requires_grad)
    frozen=master.subset(name for name,p in params.items() if '.layers.' not in name and not p.requires_grad)
    optimizer=FakeCheckpointOptimizer()
    optimizer.checkpoint_step=1
    optimizer.frozen_resident_store=frozen
    optimizer.artifact_config_fragment=core.build_guipilot_training_artifact_config(model,lora_recipe=recipe)
    class Tokenizer:
        def __len__(self):return 32
        def save_pretrained(self,target):
            from pathlib import Path
            (Path(target)/'tokenizer_config.json').write_text('{"native":true}',encoding='utf-8')
    cfg=TrainingRuntimeConfig(model_path=source,output_dir=tmp_path/'output',device='cpu',training_mode='joint',
        action_representation=NATIVE_TEXT_V1,lora_rank=2,shared_mlp_lora_rank=2,expert_lora_rank=2,
        dense_mlp_lora_rank=2,head_lora_rank=2,supervision_scope=scope)
    initial=SampleProgress('a'*64,0,1)
    progress=initial.advance(1)
    protocol=build_action_protocol(action_representation=NATIVE_TEXT_V1)
    phase=cli.build_training_phase(None,config=cfg,progress=initial,action_protocol=protocol)
    prepared=PreparedContextResume(initial,(),(),'b'*64,'c'*64,cfg.max_history_prefix_tokens)
    metadata=cli.save_production_session_artifact(output_dir=cfg.output_dir,artifact_type=cli.FULL_STEP_CHECKPOINT,
        completed_epochs=1,global_step=1,current_epoch_step=0,epoch_steps=1,target_epochs=1,model_path=source,
        backbone_store=backbone,resident_store=resident,resident_optimizer=optimizer,tokenizer=Tokenizer(),config=cfg,
        dataset_fingerprint='d'*64,training_run_id='native-test-run',sample_progress=progress,
        context_resume=prepared,training_phase=phase,action_protocol=protocol,sample_identity_kind='stable_decision_v1')
    loaded=load_production_checkpoint_manifest(metadata.artifact_dir)
    assert loaded.verified and loaded.training_state['native_vocab_size']==32
    saved=json.loads((loaded.artifact_dir/'config.json').read_text(encoding='utf-8'))
    assert saved['text_config']['vocab_size']==saved['vocab_size']==32
    assert 'token_schema' not in saved['guipilot_training']
    assert saved['guipilot_training']['semantic_action_schema']
    restored=GuiVLAModelConfig.from_model_path(loaded.artifact_dir)
    assert restored.final_vocab_size==32 and restored.action_representation==NATIVE_TEXT_V1
    assert restored.gui_frame_memory_pad_id==model.config.gui_frame_memory_pad_id
    from safetensors import safe_open
    index=json.loads((loaded.artifact_dir/'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
    for name in ('model.language_model.embed_tokens.weight','lm_head.weight'):
        with safe_open(loaded.artifact_dir/index[name],framework='pt') as handle:
            assert torch.equal(handle.get_tensor(name),originals[name])
    assert all(path.read_bytes()==before[path.name] for path in source.iterdir())
    saved['text_config']['vocab_size']=33
    (loaded.artifact_dir/'config.json').write_text(json.dumps(saved),encoding='utf-8')
    with pytest.raises(ValueError,match='frozen vocabulary declaration'):
        load_production_checkpoint_manifest(loaded.artifact_dir)
