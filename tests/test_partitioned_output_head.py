from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from guipilot.models.qwen_gui_vla import GuiVLAModelConfig
from guipilot.models.qwen_lora import (
    LoRALinear, LoRARecipe, attach_qwen_lora, configure_gui_training_modules,
    iter_lora_parameter_bindings,
)
from guipilot.models.trainable_embeddings import PartitionedEmbedding, PartitionedOutputHead


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        self.model.language_model=nn.Module()
        self.model.language_model.embed_tokens=nn.Embedding(12,4,dtype=torch.double)
        layer=nn.Module()
        layer.layer_type='full_attention'
        layer.self_attn=nn.Module()
        for name in ('q_proj','k_proj','v_proj','o_proj'):
            setattr(layer.self_attn,name,nn.Linear(4,4,bias=False,dtype=torch.double))
        layer.mlp=nn.Module()
        for name in ('gate_proj','up_proj','down_proj'):
            setattr(layer.mlp,name,nn.Linear(4,8,bias=False,dtype=torch.double))
        self.model.language_model.layers=nn.ModuleList([layer])
        self.lm_head=nn.Linear(4,12,bias=False,dtype=torch.double)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self,value):
        self.model.language_model.embed_tokens=value


def model(kind='partitioned'):
    root=nn.Module()
    root.qwen=TinyBackbone()
    root.config=SimpleNamespace(gui_base_vocab_size=9,output_head_kind=kind)
    return root


def recipe():
    return LoRARecipe(attention_rank=2,dense_mlp_rank=2,head_rank=2)


def test_partitioned_forward_and_both_trainable_gradients_equal_explicit_full_reference(monkeypatch):
    torch.manual_seed(3)
    head=PartitionedOutputHead.from_linear(nn.Linear(4,12,bias=False,dtype=torch.double),base_vocab_size=9)
    reference_rows=head.trainable_rows.detach().clone().requires_grad_()
    frozen=head.weight.detach().clone()
    x=torch.randn(2,3,4,dtype=torch.double,requires_grad=True)
    reference_x=x.detach().clone().requires_grad_()
    expected=F.linear(reference_x,torch.cat((frozen[:9],reference_rows)))
    monkeypatch.setattr(head,'merged_weight',lambda:pytest.fail('forward/loss must not merge W'))
    actual=head(x)
    # Split and combined CPU GEMMs can differ at float64 rounding precision.
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    labels=torch.tensor([0,9,10,4,11,2])
    F.cross_entropy(actual.reshape(-1,12),labels).backward()
    F.cross_entropy(expected.reshape(-1,12),labels).backward()
    torch.testing.assert_close(x.grad,reference_x.grad,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(head.trainable_rows.grad,reference_rows.grad,rtol=1e-12,atol=1e-12)
    assert head.weight.grad is None
    assert torch.count_nonzero(head.trainable_rows.grad)==head.trainable_rows.numel()
    weight,rows,boundary=head.partitioned_loss_components()
    assert weight is head.weight and rows is head.trainable_rows and boundary==9


def test_only_full_rank_gui_rows_own_adam_state_and_frozen_old_logits_stay_exact():
    torch.manual_seed(4)
    head=PartitionedOutputHead.from_linear(nn.Linear(4,12,bias=False,dtype=torch.double),base_vocab_size=9)
    before=head.weight.detach().clone()
    rows=head.trainable_rows.detach().clone()
    x=torch.randn(3,4,dtype=torch.double)
    native=head(x)[:,:9].detach().clone()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.01)
    F.cross_entropy(head(x),torch.tensor([9,10,11])).backward()
    optimizer.step()
    assert set(optimizer.state)=={head.trainable_rows}
    assert head.weight.grad is None
    torch.testing.assert_close(head.weight,before,rtol=0,atol=0)
    torch.testing.assert_close(head(x)[:,:9],native,rtol=0,atol=0)
    assert not torch.equal(rows,head.trainable_rows)


def test_fresh_configure_copies_input_gui_values_once_but_not_storage_or_backbone_lora():
    root=model()
    summary=configure_gui_training_modules(root,recipe())
    embedding=root.qwen.get_input_embeddings()
    head=root.qwen.lm_head
    assert isinstance(embedding,PartitionedEmbedding) and isinstance(head,PartitionedOutputHead)
    torch.testing.assert_close(head.trainable_rows,embedding.trainable_rows,rtol=0,atol=0)
    assert head.trainable_rows is not embedding.trainable_rows
    assert head.trainable_rows.data_ptr()!=embedding.trainable_rows.data_ptr()
    assert not any('lm_head' in name for name in summary.module_names)
    assert list(iter_lora_parameter_bindings(root))
    assert all(binding.role!='lm_head' for binding in iter_lora_parameter_bindings(root))
    with torch.no_grad():
        head.trainable_rows.add_(7)
    saved=head.trainable_rows.detach().clone()
    configure_gui_training_modules(root,recipe())
    torch.testing.assert_close(head.trainable_rows,saved,rtol=0,atol=0)
    assert not torch.equal(head.trainable_rows,embedding.trainable_rows)


def test_partitioned_saved_rows_restore_independently_not_reinitialized_by_forward_or_reconfigure():
    source=model()
    configure_gui_training_modules(source,recipe())
    with torch.no_grad():
        source.qwen.get_input_embeddings().trainable_rows.fill_(.2)
        source.qwen.lm_head.trainable_rows.fill_(.7)
    saved=deepcopy(source.state_dict())
    restored=model()
    configure_gui_training_modules(restored,recipe())
    restored.load_state_dict(saved,strict=True)
    configure_gui_training_modules(restored,recipe())
    restored.qwen.lm_head(torch.ones(2,4,dtype=torch.double))
    torch.testing.assert_close(restored.qwen.get_input_embeddings().trainable_rows,
        source.qwen.get_input_embeddings().trainable_rows,rtol=0,atol=0)
    torch.testing.assert_close(restored.qwen.lm_head.trainable_rows,source.qwen.lm_head.trainable_rows,rtol=0,atol=0)
    assert restored.qwen.lm_head.trainable_rows.data_ptr()!=restored.qwen.get_input_embeddings().trainable_rows.data_ptr()


def test_legacy_head_lora_is_explicit_and_direct_attach_default_stays_compatible():
    legacy=model('lora')
    summary=configure_gui_training_modules(legacy,recipe())
    assert isinstance(legacy.qwen.lm_head,LoRALinear)
    assert 'qwen.lm_head' in summary.module_names
    assert legacy.qwen.lm_head.rank==2
    direct=model()
    attach_qwen_lora(direct,recipe())
    assert isinstance(direct.qwen.lm_head,LoRALinear)
    with pytest.raises(ValueError,match='migration'):
        configure_gui_training_modules(legacy,recipe(),output_head_kind='partitioned')
    with pytest.raises(ValueError,match='silently excluded'):
        attach_qwen_lora(legacy,recipe(),include_output_head=False)
    fresh=model()
    configure_gui_training_modules(fresh,recipe())
    with pytest.raises(ValueError,match='migration'):
        configure_gui_training_modules(fresh,recipe(),output_head_kind='lora')


def test_meta_construction_and_configuration_allocate_no_real_gpu_storage():
    with torch.device('meta'):
        root=model()
        configure_gui_training_modules(root,recipe())
        head=root.qwen.lm_head
        result=head(torch.empty(2,3,4,dtype=torch.double))
    assert isinstance(head,PartitionedOutputHead)
    assert result.is_meta and result.shape==(2,3,12)
    assert all(parameter.is_meta for parameter in root.parameters())
    with pytest.raises(RuntimeError,match='before materialization'):
        head.initialize_trainable_rows_from_input(root.qwen.get_input_embeddings().trainable_rows)


@pytest.mark.parametrize('boundary',[0,12,-1,True,9.0])
def test_invalid_output_vocab_boundary_is_rejected(boundary):
    with pytest.raises(ValueError):
        PartitionedOutputHead.from_linear(nn.Linear(4,12,bias=False),base_vocab_size=boundary)


def test_output_head_rejects_bias_and_copy_geometry_mismatch():
    with pytest.raises(TypeError,match='bias-free'):
        PartitionedOutputHead.from_linear(nn.Linear(4,12),base_vocab_size=9)
    head=PartitionedOutputHead.from_linear(nn.Linear(4,12,bias=False),base_vocab_size=9)
    with pytest.raises(ValueError,match='geometry'):
        head.initialize_trainable_rows_from_input(torch.randn(2,4))


def test_gui_token_mode_defaults_partitioned_and_saved_kind_is_not_silently_upgraded():
    from guipilot.action_representation import GUI_TOKENS_V1

    assert GuiVLAModelConfig().output_head_kind=='partitioned'
    assert GuiVLAModelConfig.from_backbone_payload(
        'unused',16,{},action_representation=GUI_TOKENS_V1).output_head_kind=='partitioned'
    assert GuiVLAModelConfig.from_backbone_payload('unused',16,{'vocab_size':248320}).output_head_kind=='native_frozen'
    legacy={'guipilot_training':{'version':1}}
    assert GuiVLAModelConfig.from_backbone_payload('unused',16,legacy).output_head_kind=='lora'
    for kind in ('lora','partitioned'):
        payload={'guipilot_training':{'output_head':{'kind':kind}}}
        assert GuiVLAModelConfig.from_backbone_payload('unused',16,payload).output_head_kind==kind
    with pytest.raises(ValueError,match='Unsupported output head kind'):
        GuiVLAModelConfig(output_head_kind='unknown')
    with pytest.raises(ValueError,match='Unsupported saved output head'):
        GuiVLAModelConfig.from_backbone_payload('unused',16,{'guipilot_training':{'output_head':{'kind':'other'}}})
    with pytest.raises(ValueError,match='declarations disagree'):
        GuiVLAModelConfig.from_backbone_payload('unused',16,{'guipilot_training':{
            'output_head':{'kind':'partitioned'},'gui_config':{'output_head_kind':'lora'}}})
    with pytest.raises(ValueError,match='vocabulary boundaries disagree'):
        GuiVLAModelConfig.from_backbone_payload('unused',16,{'guipilot_training':{
            'input_embedding':{'base_vocab_size':9},'output_head':{'kind':'partitioned','base_vocab_size':8}}})
