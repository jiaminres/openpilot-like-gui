"""Real stage-specific inputs: text history never disappears with image history."""
import numpy as np
import pytest
import torch

from guipilot.data.session_training import (
    LazySessionTrainingInputPlan, SessionTrainingBuildConfig, build_session_training_cycler,
    build_session_training_samples, history_context_entries,
)
from guipilot.model_training_mode import ACTION_ONLY, HISTORY_ONLY, JOINT
from guipilot.models.gui_tokens import GUI_TOKEN_ID_BY_TEXT
from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionConfig, VisualMemoryBridgeConfig
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.sample_contract import current_sample_contract, validate_sample_contract
from tests.test_decision_sample_contract import Tokenizer, timeline, row


def recording(path):
    return timeline(path, [row(0),row(40,('KEY_A',)),row(80),row(140),row(180,('KEY_B',))],
                    [row(10,('KEY_A',)),row(60),row(160,('KEY_B',))])


def build(path, mode):
    return build_session_training_cycler((path,), tokenizer=Tokenizer(),
        config=SessionTrainingBuildConfig(training_mode=mode, max_history_prefix_tokens=4096,
            history_frame_height=8, history_frame_width=16), micro_batch_size=2)


def test_fresh_defaults_action_only_but_mode_specific_contracts_are_explicit():
    assert SessionTrainingBuildConfig().training_mode == ACTION_ONLY
    assert GuiVLAModelConfig().training_mode == ACTION_ONLY
    for mode in (ACTION_ONLY,HISTORY_ONLY,JOINT):
        value=current_sample_contract(mode)
        assert value['training_mode'] == mode
        assert validate_sample_contract(value,mode) == value
        assert value['history_visual_encoding'] == ('none_text_history_only' if mode==ACTION_ONLY
                                                    else 'action_source_single_frame_yuv6')
    with pytest.raises(ValueError,match='sample_contract'):
        validate_sample_contract(current_sample_contract(JOINT),ACTION_ONLY)


def test_action_only_keeps_every_action_intent_task_token_without_loading_historical_pixels(tmp_path,monkeypatch):
    path=recording(tmp_path/'recording')
    joint=build(path,JOINT)
    import guipilot.data.session_training as data
    def forbidden(*args,**kwargs):
        raise AssertionError('action_only must never decode or allocate historical image inputs')
    monkeypatch.setattr(data,'load_history_rgb',forbidden)
    action=build(path,ACTION_ONLY)
    assert action.training_mode == ACTION_ONLY and not action.may_use_visual_memory
    assert [s.target_ids for s in action.samples] == [s.target_ids for s in joint.samples]
    for text,visual in zip(action.samples,joint.samples,strict=True):
        assert text.history_frame_count == 0
        assert all(entry.frame_pair is None for entry in history_context_entries(text.history_state))
        assert all(GUI_TOKEN_ID_BY_TEXT['<|gui_frame_memory_pad|>'] not in entry.ids
                   for entry in history_context_entries(text.history_state))
    batch=action.batch_for_step()
    assert batch.history_clips is None and batch.frame_indices is None
    assert batch.pixel_values is not None  # native CURRENT picture remains present
    assert set(batch.continuous_safe_commit_history_lengths) == {0}


def test_only_input_plan_fingerprint_binds_training_mode_while_decisions_and_order_stay_stable(tmp_path):
    path=recording(tmp_path/'recording')
    modes=[build(path,mode) for mode in (ACTION_ONLY,HISTORY_ONLY,JOINT)]
    for field in ('dataset_fingerprint','sample_fingerprint','ordered_data_fingerprint'):
        assert len({getattr(c,field) for c in modes}) == 1
    assert len({c.input_plan_fingerprint for c in modes}) == 3
    assert [s.context_ids for s in modes[1].samples] == [s.context_ids for s in modes[2].samples]
    assert [s.history_frame_count for s in modes[1].samples] == [0,1,2]


def test_history_cuts_are_lazy_and_mode_N_B_switch_preserves_exact_unconsumed_decisions(tmp_path,monkeypatch):
    path=timeline(tmp_path/'long',
        [row(i*40,('KEY_A',) if i%2 else ()) for i in range(32)],
        [row(i*40+10,('KEY_A',) if i%2 else ()) for i in range(31)])
    config=SessionTrainingBuildConfig(training_mode=ACTION_ONLY,max_history_prefix_tokens=1024,
        history_frame_height=8,history_frame_width=16,loss_weighting='inverse_frequency')
    raw=build_session_training_samples((path,),tokenizer=Tokenizer(),config=config)
    assert isinstance(raw,LazySessionTrainingInputPlan) and raw.cached_plan_count==0
    assert raw.decisions[-1].uncropped_history_state.visual_count>0
    old=build_session_training_cycler((path,),tokenizer=Tokenizer(),config=config,micro_batch_size=2)
    assert old.samples.cached_plan_count==0  # startup performed only a disposable allocation scan
    old.seek_sample_cursor(7)
    assert old.samples.cached_plan_count==0
    import guipilot.data.session_training as data
    monkeypatch.setattr(data,'load_history_rgb',lambda *_a,**_k: pytest.fail('metadata replan read pixels'))
    new=old.reconfigured_for_input_plan(training_mode=JOINT,max_history_prefix_tokens=256,micro_batch_size=3)
    assert new.sample_cursor==old.sample_cursor==7
    assert new.samples.cached_plan_count==0
    assert old.sample_identity_kind==new.sample_identity_kind=='stable_decision_v1'
    for field in ('dataset_fingerprint','sample_fingerprint','ordered_data_fingerprint'):
        assert getattr(old,field)==getattr(new,field)
    assert old.input_plan_fingerprint!=new.input_plan_fingerprint
    assert old.token_loss_policy.checksum==new.token_loss_policy.checksum
    fresh=build_session_training_cycler((path,),tokenizer=Tokenizer(),
        config=SessionTrainingBuildConfig(training_mode=JOINT,max_history_prefix_tokens=256,
            history_frame_height=8,history_frame_width=16,loss_weighting='inverse_frequency'),micro_batch_size=3)
    visited=[]
    while new.sample_cursor<len(new.samples):
        cursor,indices=new.next_batch_indices()
        for index in indices:
            assert new.samples[index].context_ids==fresh.samples[index].context_ids
            assert new.samples[index].continuous_prefix_token_count<=256
            visited.append(index)
        new.commit_batch_indices(cursor,indices)
    assert visited==list(range(7,len(new.samples)))
    assert old.sample_cursor==7  # replacing a plan does not mutate the old runtime/cursor


def test_action_only_offline_history_ids_equal_actual_runtime_text_history_without_empty_observations(tmp_path):
    from guipilot.inference.runtime import GuiAgentRuntime,GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import ScriptedRuntimeModel
    from guipilot.inference import conversation
    from guipilot.executor import DryRunKeyboardMouseExecutor,ControlPlanScheduler
    from guipilot.actions import GuiActionDecodeConfig
    from tests.test_executor_plan import FakeClock
    path=recording(tmp_path/'recording')
    data=build(path,ACTION_ONLY)
    first,second=data.samples[:2]
    tokenizer=Tokenizer()
    model=ScriptedRuntimeModel([],adaptive_plan_steps=1)
    model.training_mode=ACTION_ONLY
    clock=FakeClock()
    runtime=GuiAgentRuntime(model=model,executor=DryRunKeyboardMouseExecutor(),
        scheduler=ControlPlanScheduler(monotonic=clock.monotonic,sleep=clock.sleep),
        config=GuiAgentRuntimeConfig.from_text(tokenizer=tokenizer,system_prompt=first.turn.system_prompt,
            task_text=first.turn.task_text,decode_config=GuiActionDecodeConfig(max_steps=2,stop_at_message_end=True)))
    body=conversation.assistant_payload_ids(tokenizer,action_token_ids=first.turn.action_token_ids,
        intention_text=first.turn.assistant_intent_text,include_message_end=False)
    runtime._pending_transition=(None,body,first.turn.source_step)
    runtime.step_index=1
    result=runtime.step(np.zeros((8,16,3),dtype=np.uint8))
    assert result.prompt.token_ids==second.context_ids
    entries=[entry for entry in history_context_entries(second.history_state) if entry.entry_kind.value=='turn']
    assert len(entries)==1
    assert entries[0].ids==conversation.history_turn_ids(tokenizer,assistant_token_ids=body,include_visual_memory=False)


class TinyQwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=torch.nn.Embedding(10,4)
    def get_input_embeddings(self): return self.embedding


def tiny_config(mode):
    return GuiVLAModelConfig(training_mode=mode,gui_base_vocab_size=5,final_vocab_size=10,gui_frame_memory_pad_id=2,
        vision=OpenpilotLikeVisionConfig(image_height=32,image_width=64,stem_channels=4,stage0_blocks=1,
            stage1_channels=8,stage1_blocks=1,stage2_channels=8,stage2_blocks=1,stage2_heads=2,
            stage3_channels=8,stage3_blocks=1,stage3_heads=2,output_hidden_dim=8,encoder_mlp_dim=16),
        bridge=VisualMemoryBridgeConfig(memory_hidden_dim=8,qwen_hidden_dim=4,bridge_hidden_dim=8))


def test_action_only_does_not_even_construct_history_modules(monkeypatch):
    import guipilot.models.qwen_gui_vla as module
    def forbidden(*args,**kwargs): raise AssertionError('historical modules must not be allocated')
    monkeypatch.setattr(module,'OpenpilotLikeVisionEncoder',forbidden)
    monkeypatch.setattr(module,'VisualMemoryBridge',forbidden)
    model=GuiVLAModel(TinyQwen(),tiny_config(ACTION_ONLY),resize_qwen_vocab=False)
    assert model.memory_encoder is None and model.memory_bridge is None
    assert all(not name.startswith(('memory_encoder.','memory_bridge.')) for name,_ in model.named_parameters())
    assert model.prepare_inputs_embeds(torch.tensor([[1,3]])).shape == (1,2,4)
    with pytest.raises(ValueError,match='action_only'):
        model.prepare_inputs_embeds(torch.tensor([[1,2]]),torch.zeros((1,1,6,32,64)))


@pytest.mark.parametrize('mode',[HISTORY_ONLY,JOINT])
def test_history_modes_keep_single_frame_encoder_and_bridge_connected(mode):
    model=GuiVLAModel(TinyQwen(),tiny_config(mode),resize_qwen_vocab=False)
    output=model.prepare_inputs_embeds(torch.tensor([[1,2,3]]),
        torch.randint(0,256,(1,1,6,32,64),dtype=torch.uint8),torch.tensor([[0]]))
    assert output.shape == (1,3,4)
    output.square().sum().backward()
    assert model.memory_encoder.stem.weight.grad is not None
    assert any(p.grad is not None for p in model.memory_bridge.parameters())


def test_saved_legacy_artifact_stays_legacy_and_raw_native_base_defaults_joint():
    raw={'text_config':{'vocab_size':16}}
    assert GuiVLAModelConfig.from_backbone_payload('raw',4,raw).training_mode == JOINT
    assert GuiVLAModelConfig.from_backbone_payload('raw',4,raw,action_representation='gui_tokens_v1').training_mode == ACTION_ONLY
    saved={'guipilot_training':{'version':1}}
    assert GuiVLAModelConfig.from_backbone_payload('old',4,saved).training_mode == JOINT
    saved['guipilot_training']['training_mode']=HISTORY_ONLY
    assert GuiVLAModelConfig.from_backbone_payload('saved',4,saved).training_mode == HISTORY_ONLY
    saved['guipilot_training']['gui_config']={'training_mode':ACTION_ONLY}
    with pytest.raises(ValueError,match='declarations disagree'):
        GuiVLAModelConfig.from_backbone_payload('saved',4,saved)


def test_action_only_runtime_retains_history_text_but_no_rgb_buffer_or_pixel_copy():
    from guipilot.inference.runtime import GuiAgentRuntime,GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import ScriptedRuntimeModel
    from guipilot.inference.cli import _ScriptedTokenizer
    from guipilot.executor import DryRunKeyboardMouseExecutor,ControlPlanScheduler
    from guipilot.actions import GuiActionDecodeConfig
    from tests.test_executor_plan import FakeClock
    clock=FakeClock()
    model=ScriptedRuntimeModel([],adaptive_plan_steps=1)
    model.training_mode=ACTION_ONLY
    runtime=GuiAgentRuntime(model=model,executor=DryRunKeyboardMouseExecutor(),
        scheduler=ControlPlanScheduler(monotonic=clock.monotonic,sleep=clock.sleep),
        config=GuiAgentRuntimeConfig.from_text(tokenizer=_ScriptedTokenizer(),system_prompt='system',task_text='task',
            decode_config=GuiActionDecodeConfig(max_steps=2,stop_at_message_end=True)))
    assert runtime.visual_memory is None
    first=runtime.step(np.zeros((8,16,3),dtype=np.uint8))
    assert runtime._pending_transition[0] is None
    second=runtime.step(np.full((8,16,3),80,dtype=np.uint8))
    assert first.history_clips_shape == second.history_clips_shape == ()
    assert len(runtime.history_turns)==1 and second.prompt.visual_memory_count==0
    assert runtime.history_turns[0].assistant_token_ids
    assert model.last_history_shape is None
    with pytest.raises(ValueError,match='saved model'):
        GuiAgentRuntime(model=model,executor=DryRunKeyboardMouseExecutor(),
            config=GuiAgentRuntimeConfig.from_text(tokenizer=_ScriptedTokenizer(),system_prompt='s',task_text='t',training_mode=JOINT))
