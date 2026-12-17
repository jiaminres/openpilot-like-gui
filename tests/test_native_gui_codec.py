# Imported pytest fixtures intentionally share their fixture argument name.
# ruff: noqa: F811
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
from guipilot.data import session_training as data
from guipilot.data.text_pair import IGNORE_INDEX, build_continuous_prefix_replay_batch, build_continuous_suffix_batch
from guipilot.inference import conversation
from guipilot.model_training_mode import ACTION_ONLY, JOINT
from guipilot.models.gui_tokens import (
    ABS_X_START, ABS_Y_START, DT_TOKEN_ID_BY_MS, DX_START, DY_START, GUI_ACTION_STEP_BEGIN,
    GUI_ACTION_STEP_END, GUI_BASE_TOKEN_ID, GuiTokenSchema, KEY_START, QWEN_IM_END_TOKEN_ID,
)
from guipilot.native_gui_codec import (
    NATIVE_HISTORY_ANCHOR_ID, encode_assistant_target, encode_semantic_gui_ids, parse_native_action_text,
)
from guipilot.supervision_scope import INCLUDE_START_TOKENS, MOUSE_COORDINATES_ONLY
from tests.test_session_start_token_loss import recording  # noqa: F401


class CharNativeTokenizer:
    """No added GUI words; every GUI tag has many ordinary native pieces."""
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char)+1000 for char in text]

    def decode(self, ids, **kwargs):
        return "".join("<|im_end|>" if token==QWEN_IM_END_TOKEN_ID else chr(token-1000) for token in ids)


def _actions():
    schema=GuiTokenSchema()
    return (GUI_ACTION_STEP_BEGIN,DT_TOKEN_ID_BY_MS[150],schema.token_ids["<|gui_mode_abs_pointer|>"],
            ABS_X_START+123,ABS_Y_START+456,KEY_START,GUI_ACTION_STEP_END,
            GUI_ACTION_STEP_BEGIN,DT_TOKEN_ID_BY_MS[100],GUI_ACTION_STEP_END)


def test_native_fragments_roundtrip_and_coordinates_include_every_bpe_piece_only():
    tokenizer=CharNativeTokenizer()
    encoded=encode_assistant_target(tokenizer,action_token_ids=_actions(),
        intention_text="向<|gui_abs_x_0123|>移动\n再检查")
    assert all(token<GUI_BASE_TOKEN_ID for token in encoded.token_ids)
    spans=[span for span in encoded.spans if span.is_coordinate]
    assert [span.text for span in spans]==["<|gui_abs_x_0123|>","<|gui_abs_y_0456|>"]
    assert all(span.end-span.start>1 for span in spans)
    assert len(encoded.coordinate_positions)==sum(span.end-span.start for span in spans)
    parsed=parse_native_action_text(tokenizer.decode(encoded.token_ids))
    assert parsed.action_token_ids==_actions()
    assert parsed.intention_text=="向<|gui_abs_x_0123|>移动\n再检查"
    assert parsed.steps[0].dt_ms==150 and parsed.steps[0].key_down_ids==(0,)
    assert parsed.steps[1].dt_ms==100 and parsed.steps[1].key_down_ids==()
    assert parsed.had_message_end


@pytest.mark.parametrize("text",[
    "<|gui_action_step_begin|><|gui_action_step_end|>",
    "<|gui_action_step_begin|><|gui_dt_150ms|><|gui_abs_x_1024|><|gui_action_step_end|>",
    "click [1, 2]", "<|gui_action_step_begin|><|gui_dt_150ms|>",
    "<intention>text<intention>nested</intention><|gui_action_step_begin|><|gui_dt_150ms|><|gui_action_step_end|>",
    "<intention><|vision_pad|></intention><|gui_action_step_begin|><|gui_dt_150ms|><|gui_action_step_end|>",
    "<|gui_action_step_begin|><|gui_dt_150ms|><|gui_key_077|><|gui_action_step_end|>",
])
def test_native_parser_refuses_incomplete_unknown_unsafe_or_implicit_hold(text):
    with pytest.raises(ValueError):
        parse_native_action_text(text)


def test_extended_tokenizer_is_not_silently_used_as_native_bpe():
    class Extended:
        def encode(self, text, **kwargs):
            return [GuiTokenSchema().token_ids[text]]
    with pytest.raises(ValueError,match="unextended"):
        encode_semantic_gui_ids(Extended(),(GUI_ACTION_STEP_BEGIN,))


def test_fragment_cache_does_not_enumerate_the_native_vocabulary():
    class Tokenizer(CharNativeTokenizer):
        calls = 0

        def __len__(self):
            raise AssertionError("per-fragment vocab scan")

        def encode(self, text, add_special_tokens=False):
            self.calls += 1
            return super().encode(text, add_special_tokens=add_special_tokens)

    tokenizer = Tokenizer()
    for _ in range(4):
        result = encode_semantic_gui_ids(tokenizer, (GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END))
        assert result.token_ids
    assert tokenizer.calls == 2


def test_relative_axis_labels_preserve_all_native_pieces_too():
    schema=GuiTokenSchema()
    actions=(GUI_ACTION_STEP_BEGIN,DT_TOKEN_ID_BY_MS[100],schema.token_ids["<|gui_mode_rel_mouse|>"],
        DX_START+513,DY_START+511,GUI_ACTION_STEP_END)
    encoded=encode_assistant_target(CharNativeTokenizer(),action_token_ids=actions)
    assert [span.text for span in encoded.spans if span.is_coordinate]==["<|gui_dx_0513|>","<|gui_dy_0511|>"]
    assert parse_native_action_text(CharNativeTokenizer().decode(encoded.token_ids)).steps[0].dx_units==1


def test_custom_schema_still_returns_canonical_control_ids_not_model_ids():
    schema=GuiTokenSchema(base_token_id=300000)
    native=encode_semantic_gui_ids(CharNativeTokenizer(),_actions(),schema=schema)
    parsed=parse_native_action_text(CharNativeTokenizer().decode(native.token_ids),schema=schema)
    assert parsed.semantic_action_token_ids==_actions()


def _config(mode=ACTION_ONLY,scope=INCLUDE_START_TOKENS):
    return data.SessionTrainingBuildConfig(max_history_prefix_tokens=8192,training_mode=mode,
        action_representation=NATIVE_TEXT_V1,supervision_scope=scope,
        history_frame_height=8,history_frame_width=16)


def test_native_data_full_labels_train_start_close_eos_and_all_coordinate_pieces(recording):
    samples=data.build_session_training_samples((recording,),tokenizer=CharNativeTokenizer(),config=_config())
    # One semantic decision/order, but no recorded GUI semantic ID is a model row.
    assert samples[0].turn.action_token_ids[0]==GUI_ACTION_STEP_BEGIN
    assert all(token<GUI_BASE_TOKEN_ID for token in samples[1].context_ids+samples[1].target_ids)
    sample=replace(samples[1],turn=replace(samples[1].turn,action_token_ids=_actions(),
        assistant_intent_text="<|gui_abs_x_0123|>只是正文"))
    encoded=encode_assistant_target(CharNativeTokenizer(),action_token_ids=_actions(),intention_text=sample.turn.assistant_intent_text)
    sample=replace(sample,target_ids=encoded.token_ids,coordinate_target_positions=encoded.coordinate_positions)
    # Native full scope does not inherit the retired fixed-start loophole.
    assert data.session_training_target_labels(sample,train_start_tokens=False)==sample.target_ids
    assert data.session_training_supervised_target_count(sample,train_start_tokens=False)==len(sample.target_ids)
    labels=data.session_training_target_labels(sample,supervision_scope=MOUSE_COORDINATES_ONLY)
    assert [i for i,token in enumerate(labels) if token!=IGNORE_INDEX]==list(encoded.coordinate_positions)
    assert data.session_training_supervised_target_count(sample,supervision_scope=MOUSE_COORDINATES_ONLY)==len(encoded.coordinate_positions)
    assert any(token==IGNORE_INDEX and sample.target_ids[i] in set(labels) for i,token in enumerate(labels))


def test_native_visual_slots_are_explicit_and_prose_reserved_ids_are_not_images(recording,monkeypatch):
    samples=data.build_session_training_samples((recording,),tokenizer=CharNativeTokenizer(),config=_config(JOINT))
    sample=samples[1]
    assert sample.history_frame_count==1
    positions=data.session_sample_history_memory_positions(sample)
    assert len(positions)==1 and sample.context_ids[positions[0]]==NATIVE_HISTORY_ANCHOR_ID
    # The same native vocabulary row can appear in system text without becoming
    # another memory slot. It is neither counted nor replaced by the bridge.
    sample=replace(sample,base_context_ids=(NATIVE_HISTORY_ANCHOR_ID,)+sample.base_context_ids,
        continuous_prefix_token_count=sample.continuous_prefix_token_count+1)
    monkeypatch.setattr(data,"build_current_image_batch_tensors",lambda *args:(None,None,None))
    monkeypatch.setattr(data,"build_history_batch_tensors",lambda *args,**kwargs:(torch.zeros(1,1,6,4,8),torch.tensor([[1]])))
    prefix=sample.continuous_prefix_token_count
    batch=data.build_session_training_batch((sample,),max_context_tokens=8192,context_budget_kind=data.HISTORY_PREFIX_BUDGET,
        shared_prefix_token_count=prefix,shared_prefix_history_count=1,continuous_segment_id=sample.continuous_segment_id)
    assert batch.history_memory_mask.dtype==torch.bool
    assert batch.history_memory_mask.sum().item()==1 and not batch.history_memory_mask[0,0]
    replay=build_continuous_prefix_replay_batch(batch)
    suffix=build_continuous_suffix_batch(batch)
    assert replay.history_memory_mask.sum().item()==1
    assert suffix.history_memory_mask.sum().item()==0
    assert batch.mm_token_type_ids is None


def test_native_training_history_text_is_identical_to_shared_runtime_builder(recording):
    tokenizer=CharNativeTokenizer()
    samples=data.build_session_training_samples((recording,),tokenizer=tokenizer,config=_config(JOINT))
    prior=samples[0].turn
    entry=data.history_entry_from_completed_turn(tokenizer,prior,include_visual_memory=True,
        action_representation=NATIVE_TEXT_V1)
    native_payload=conversation.assistant_payload_ids(tokenizer,action_token_ids=prior.action_token_ids,
        intention_text=prior.assistant_intent_text,include_message_end=False,action_representation=NATIVE_TEXT_V1)
    assert entry.ids==conversation.history_turn_ids(tokenizer,assistant_token_ids=native_payload,
        action_representation=NATIVE_TEXT_V1)
    assert data.task_history_entry(tokenizer,prior.task_text,action_representation=NATIVE_TEXT_V1).ids==conversation.task_message_ids(
        tokenizer,prior.task_text,action_representation=NATIVE_TEXT_V1)


def test_native_action_only_has_no_history_memory_or_fake_images(recording,monkeypatch):
    samples=data.build_session_training_samples((recording,),tokenizer=CharNativeTokenizer(),config=_config())
    assert all(sample.history_frame_count==0 for sample in samples)
    monkeypatch.setattr(data,"build_current_image_batch_tensors",lambda *args:(torch.tensor([1.]),torch.tensor([[1,1,1]]),None))
    cycler=data.SessionTrainingBatchCycler.from_samples(samples,max_history_prefix_tokens=8192,micro_batch_size=2)
    batch=cycler.batch_for_step()
    assert cycler.action_representation==NATIVE_TEXT_V1
    assert batch.history_memory_mask is not None and not batch.history_memory_mask.any()
    assert batch.history_clips is None and batch.pixel_values is not None


def test_native_uniform_requirement_does_not_change_legacy_default():
    assert data.SessionTrainingBuildConfig().action_representation==GUI_TOKENS_V1
    with pytest.raises(ValueError,match="equal-weight"):
        data.SessionTrainingBuildConfig(action_representation=NATIVE_TEXT_V1,loss_weighting="inverse_frequency").validate()


def test_native_empty_coordinate_microbatch_keeps_real_history_mask_without_native_current_pixels(recording,monkeypatch):
    tokenizer=CharNativeTokenizer()
    source=data.build_session_training_samples((recording,),tokenizer=tokenizer,config=_config(JOINT))
    first=source[1]
    actions=(GUI_ACTION_STEP_BEGIN,DT_TOKEN_ID_BY_MS[100],KEY_START,GUI_ACTION_STEP_END)
    encoded=encode_assistant_target(tokenizer,action_token_ids=actions,intention_text=first.turn.assistant_intent_text)
    first=replace(first,turn=replace(first.turn,action_token_ids=actions),target_ids=encoded.token_ids,
        coordinate_target_positions=(),continuous_suffix_token_count=len(first.current_suffix_ids)+len(encoded.token_ids))
    # The following supervised real mouse decision makes the dataset nonempty.
    cycler=data.SessionTrainingBatchCycler.from_samples((first,source[2]),max_history_prefix_tokens=8192,
        micro_batch_size=1,supervision_scope=MOUSE_COORDINATES_ONLY)
    def forbidden(*args,**kwargs):
        raise AssertionError("empty coordinate microbatch must not read current native image")
    monkeypatch.setattr(data,"build_current_image_batch_tensors",forbidden)
    metadata=cycler.next_streaming_batch_metadata()
    assert metadata.supervised_count==0 and metadata.supervised_weight_mass==0
    root,delta=cycler.build_unsupervised_streaming_history(metadata)
    assert root is not None and root.history_memory_mask.sum().item()==first.history_frame_count
    assert root.history_clips is not None and root.history_clips.shape[2]==6
    assert root.pixel_values is None and (delta is None or delta.pixel_values is None)
    assert cycler.sample_cursor==0


def test_real_original_qwen_tokenizer_uses_native_pieces_without_any_added_gui_rows():
    source = Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.8-27B-ModelScope"
    if not (source/"tokenizer.json").is_file():
        pytest.skip("original local Qwen tokenizer is not available")
    tokenizer=data.load_qwen_tokenizer_for_gui(source,action_representation=NATIVE_TEXT_V1)
    before=tokenizer.get_vocab()
    encoded=encode_assistant_target(tokenizer,action_token_ids=_actions(),intention_text="移动后检查装备。")
    assert all(token<GUI_BASE_TOKEN_ID for token in encoded.token_ids)
    assert all(span.end-span.start>1 for span in encoded.spans if span.semantic_token_id is not None)
    text=tokenizer.decode(encoded.token_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert parse_native_action_text(text).action_token_ids==_actions()
    from guipilot.action_protocol import build_action_protocol,compose_system_prompt
    full=build_action_protocol(action_representation=NATIVE_TEXT_V1)
    coords=build_action_protocol(action_representation=NATIVE_TEXT_V1,supervision_scope=MOUSE_COORDINATES_ONLY)
    assert full==coords  # Neither target scope silently installs the old long coordinate table.
    assert "多个" in full.text or "若干子词" in full.text
    assert len(tokenizer.encode(compose_system_prompt("你是DNF桌面操作助手。",protocol=full),add_special_tokens=False))<8000
    assert tokenizer.get_vocab()==before


def test_native_loader_rejects_previously_extended_gui_tokenizer(monkeypatch):
    class Poisoned(CharNativeTokenizer):
        def get_vocab(self):
            return {"<|gui_abs_x_0100|>":ABS_X_START+100}
    from transformers import AutoTokenizer
    monkeypatch.setattr(AutoTokenizer,"from_pretrained",lambda *args,**kwargs:Poisoned())
    with pytest.raises(ValueError,match="registered added GUI"):
        data.load_qwen_tokenizer_for_gui("unused",action_representation=NATIVE_TEXT_V1)
