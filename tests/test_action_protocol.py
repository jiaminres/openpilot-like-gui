from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from guipilot.action_protocol import (
    ACTION_PROTOCOL_BEGIN, ACTION_PROTOCOL_END, ActionProtocol, build_action_protocol,
    compose_system_prompt, validate_action_protocol_descriptor,
    validate_action_protocol_for_schema,
)


@pytest.fixture
def protocol():
    return build_action_protocol()


def test_current_protocol_is_deterministic_domain_independent_and_frozen(protocol):
    assert build_action_protocol() == protocol
    assert len(protocol.text) < 6500 and "DNF" not in protocol.text
    assert "动作段结束标签本身不松开按键" in protocol.text
    assert "实际位移单位=后缀数值减512" in protocol.text
    assert "除以1023" in protocol.text and "视口左上为原点" in protocol.text
    assert "完成后正常结束本轮回复" in protocol.text
    assert "一个DT，然后可选的模式及成对两轴，再列完整键鼠按下集合" in protocol.text
    assert "不带模式则不移动鼠标也不滚动" in protocol.text
    assert "最后一个动作后正常结束回复" in protocol.text
    assert len(protocol.text_sha256) == len(protocol.checksum) == 64
    with pytest.raises(AttributeError):
        protocol.text = "changed"


def test_descriptor_round_trip_is_exact_and_detached_from_mutable_metadata(protocol):
    saved = json.loads(json.dumps(protocol.to_dict()))
    restored = ActionProtocol.from_dict(saved)
    assert restored == protocol
    assert validate_action_protocol_descriptor(saved) == protocol.to_dict()
    saved["text"] += "改动"
    assert restored.text == protocol.text


@pytest.mark.parametrize("field,value", [
    ("format", "other"), ("version", True), ("version", 2), ("text", "missing block"),
    ("text_sha256", "0"*64), ("gui_token_schema_sha256", "invalid"), ("checksum", "f"*64),
])
def test_descriptor_rejects_changed_or_invalid_metadata(protocol, field, value):
    payload = deepcopy(protocol.to_dict())
    payload[field] = value
    with pytest.raises(ValueError):
        ActionProtocol.from_dict(payload)


def test_descriptor_rejects_unknown_and_missing_fields(protocol):
    payload = protocol.to_dict()
    payload["default_current"] = True
    with pytest.raises(ValueError, match="fields"):
        ActionProtocol.from_dict(payload)
    payload = protocol.to_dict()
    del payload["checksum"]
    with pytest.raises(ValueError, match="fields"):
        ActionProtocol.from_dict(payload)


@pytest.mark.parametrize("marker", [
    "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
    "<|video_pad|>", "<tool_response>", "</tool_response>", "<think>", "</think>",
    "<|gui_task_begin|>", "<|gui_visual_memory_begin|>", "<|gui_frame_memory_pad|>",
    "<|gui_reserved_001|>", "<|gui_abs_x_NNNN|>", "<|gui_abs_x_1024|>",
    "<|gui_key_128|>", "<|gui_wheel_y_-00|>", "<|gui_mode_abs|>",
])
def test_descriptor_blocks_input_boundary_markers_and_fake_label_spellings(protocol, marker):
    with pytest.raises(ValueError):
        replace(protocol, text=protocol.text.replace("合法标签族", marker+"合法标签族", 1))


def test_compose_is_explicit_legacy_by_default_and_idempotent(protocol):
    domain = "  你是DNF桌面操作助手。  "
    assert compose_system_prompt(domain) == "你是DNF桌面操作助手。"
    assert compose_system_prompt(domain, protocol=None) == compose_system_prompt(domain)
    combined = compose_system_prompt(domain, protocol=protocol)
    assert combined.startswith("你是DNF桌面操作助手。\n\n"+ACTION_PROTOCOL_BEGIN)
    assert combined.count("你是DNF") == 1
    assert compose_system_prompt(combined, protocol=protocol.to_dict()) == combined
    assert compose_system_prompt(combined, protocol=protocol) == combined
    # None never strips an intentionally pre-existing legacy string either.
    assert compose_system_prompt(combined, protocol=None) == combined
    alternate = replace(protocol, text=protocol.text.replace("简短意图正文", "简短自然语言意图"))
    assert alternate.text != protocol.text
    with pytest.raises(ValueError, match="different or malformed"):
        compose_system_prompt(combined, protocol=alternate)
    with pytest.raises(ValueError, match="different or malformed"):
        compose_system_prompt("domain\n"+ACTION_PROTOCOL_BEGIN, protocol=protocol)
    with pytest.raises(ValueError, match="empty"):
        compose_system_prompt("  ", protocol=protocol)


def test_all_concrete_labels_are_registered_and_input_only_tags_never_appear(protocol):
    from guipilot.models.gui_tokens import (
        DT_BUCKETS_MS, DT_TOKENS, GuiTokenSchema, MODE_TOKEN_ITEMS, MOUSE_BUTTON_TOKEN_ITEMS,
    )
    schema = GuiTokenSchema()
    labels = re.findall(r"<[^<>]*>", protocol.text)
    assert labels and all(label in schema.token_ids for label in labels)
    assert all("memory" not in label and "reserved" not in label and "task" not in label for label in labels)
    assert all(f"{token}=先执行本段，再保持{value}毫秒。" in protocol.text
               for value,token in zip(DT_BUCKETS_MS,DT_TOKENS,strict=True))
    assert all(token in protocol.text for _, token in MODE_TOKEN_ITEMS)
    assert all(token in protocol.text for _, token in MOUSE_BUTTON_TOKEN_ITEMS)


def test_concrete_two_step_example_is_accepted_by_real_strict_parser(protocol):
    from guipilot.actions.parser import parse_gui_action_tokens
    from guipilot.models.gui_tokens import GuiTokenSchema
    schema = GuiTokenSchema()
    example = protocol.text.splitlines()[-2]
    names = re.findall(r"<[^<>]*>", example)
    assert "".join(names) == example  # No placeholder/ordinary text/newline between segments.
    result = parse_gui_action_tokens([schema.token_ids[name] for name in names], strict=True)
    assert len(result.steps) == 2
    first, second = result.steps
    assert first.dt_ms == 150 and first.key_down_ids == (57,)
    assert second.dt_ms == 100 and second.key_down_ids == () and second.mouse_buttons_down == ()


def test_key_mapping_examples_derive_from_live_executor_mapping(monkeypatch):
    import guipilot.executor.keymap as keymap
    changed = dict(keymap.GUI_KEY_WINDOWS_VK)
    changed["gui_key_056"], changed["gui_key_057"] = changed["gui_key_057"], changed["gui_key_056"]
    monkeypatch.setattr(keymap, "GUI_KEY_WINDOWS_VK", changed)
    text = build_action_protocol().text
    assert "<|gui_key_056|>=向下方向键。" in text
    assert "<|gui_key_057|>=向上方向键。" in text


def test_every_executable_key_has_one_actual_tag_meaning_and_unknown_vk_refuses(protocol,monkeypatch):
    import guipilot.executor.keymap as keymap
    from guipilot.models.gui_tokens import KEY_TOKENS
    definitions=re.findall(r"^(<\|gui_key_\d{3}\|>)=([^\n]+)$",protocol.text,re.MULTILINE)
    expected=[KEY_TOKENS[int(name.removeprefix('gui_key_'))] for name in sorted(keymap.GUI_KEY_WINDOWS_VK)]
    assert len(definitions)==77
    assert [token for token,_ in definitions]==expected
    meanings=dict(definitions)
    assert meanings[KEY_TOKENS[0]]=='字母A键。'
    assert meanings[KEY_TOKENS[26]]=='主键盘数字0键。'
    assert meanings[KEY_TOKENS[36]]=='F1功能键。'
    assert meanings[KEY_TOKENS[52]]=='Esc键。'
    assert meanings[KEY_TOKENS[67]]=='小键盘数字0键。'
    changed=dict(keymap.GUI_KEY_WINDOWS_VK)
    changed['gui_key_052']=0xFF
    monkeypatch.setattr(keymap,'GUI_KEY_WINDOWS_VK',changed)
    with pytest.raises(ValueError,match='no action protocol meaning'):
        build_action_protocol()


def test_dt_mouse_and_mode_definitions_are_complete_actual_tags(protocol):
    from guipilot.models.gui_tokens import DT_TOKENS,MODE_TOKEN_ITEMS,MOUSE_BUTTON_TOKEN_ITEMS
    dt=re.findall(r"^(<\|gui_dt_\d+ms\|>)=",protocol.text,re.MULTILINE)
    mouse=re.findall(r"^(<\|gui_mb_[^>]+\|>)=",protocol.text,re.MULTILINE)
    modes=re.findall(r"^(<\|gui_mode_[^>]+\|>)=",protocol.text,re.MULTILINE)
    assert dt==list(DT_TOKENS) and len(dt)==17
    assert mouse==[token for _,token in MOUSE_BUTTON_TOKEN_ITEMS] and len(mouse)==5
    assert modes==[token for _,token in MODE_TOKEN_ITEMS] and len(modes)==3
    assert '<|gui_mode_abs_pointer|>=绝对指针移动，给出横向abs_x和纵向abs_y两轴坐标。' in protocol.text
    assert '<|gui_mode_rel_mouse|>=相对鼠标移动，给出横向dx和纵向dy两轴位移。' in protocol.text
    assert '<|gui_mode_wheel|>=滚轮操作，给出横向wheel_x和纵向wheel_y两轴格数。' in protocol.text


def test_saved_older_protocol_text_is_not_rewritten_by_explicit_current_renderer(protocol):
    old=replace(protocol,text=ACTION_PROTOCOL_BEGIN+'\n旧保存的有限键位范围说明。\n'+ACTION_PROTOCOL_END)
    restored=ActionProtocol.from_dict(json.loads(json.dumps(old.to_dict())))
    assert restored.text==old.text and restored.checksum==old.checksum
    assert restored.checksum!=protocol.checksum
    assert compose_system_prompt('场景原文',protocol=restored)=='场景原文\n\n'+old.text


def test_actual_local_tokenizer_recognizes_all_explicit_labels_inside_full_system(protocol):
    from guipilot.data.session_training import load_qwen_tokenizer_for_gui
    from guipilot.models.gui_tokens import (
        DT_TOKENS,GuiTokenSchema,KEY_TOKENS,MODE_TOKEN_ITEMS,MOUSE_BUTTON_TOKEN_ITEMS,
    )
    from guipilot.executor.keymap import GUI_KEY_WINDOWS_VK
    model=Path(os.environ.get('GUIPILOT_LOCAL_TOKENIZER',str(
        Path.home()/'.cache/huggingface/manual_models/Qwen3.8-27B-ModelScope')))
    if not (model/'tokenizer.json').is_file():
        pytest.skip('Local original Qwen tokenizer is not installed; no downloads allowed')
    tokenizer=load_qwen_tokenizer_for_gui(model)
    schema=GuiTokenSchema()
    text=compose_system_prompt('你是DNF桌面操作助手。',protocol=protocol)
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=encoded['input_ids']
    spans={tuple(offset):token for offset,token in zip(encoded['offset_mapping'],ids,strict=True)}
    keys=[KEY_TOKENS[int(name.removeprefix('gui_key_'))] for name in GUI_KEY_WINDOWS_VK]
    requested=keys+list(DT_TOKENS)+[token for _,token in MOUSE_BUTTON_TOKEN_ITEMS]+[token for _,token in MODE_TOKEN_ITEMS]
    assert (len(keys),len(DT_TOKENS),len(MOUSE_BUTTON_TOKEN_ITEMS))==(77,17,5)
    for tag in requested:
        assert tokenizer.encode(tag,add_special_tokens=False)==[schema.token_ids[tag]]
        for match in re.finditer(re.escape(tag),text):
            assert spans[match.span()]==schema.token_ids[tag]
    assert text.count(ACTION_PROTOCOL_BEGIN)==text.count(ACTION_PROTOCOL_END)==1


def test_gui_schema_identity_is_bound_even_if_concrete_label_text_is_the_same(protocol):
    from guipilot.models.gui_tokens import GuiTokenSchema
    alternate = build_action_protocol(schema=GuiTokenSchema(base_token_id=300_000))
    assert alternate.text == protocol.text
    assert alternate.gui_token_schema_sha256 != protocol.gui_token_schema_sha256
    assert alternate.text_sha256 == protocol.text_sha256
    assert alternate.checksum != protocol.checksum
    with pytest.raises(ValueError, match="schema hash"):
        validate_action_protocol_for_schema(protocol, GuiTokenSchema(base_token_id=300_000))


def test_actual_schema_validation_rejects_well_spelled_but_unregistered_dt_without_duplicate_table(protocol):
    from guipilot.models.gui_tokens import GuiTokenSchema
    changed = replace(protocol, text=protocol.text.replace("<|gui_dt_050ms|>", "<|gui_dt_009ms|>"))
    # Pure format/hash metadata validation is not a hidden live-vocabulary import.
    assert ActionProtocol.from_dict(changed.to_dict()) == changed
    with pytest.raises(ValueError, match="absent.*gui_dt_009ms"):
        validate_action_protocol_for_schema(changed, GuiTokenSchema())
    assert validate_action_protocol_for_schema(protocol.to_dict(), GuiTokenSchema()) == protocol.to_dict()


def test_conversation_system_is_exact_even_with_codec_metadata(protocol):
    from guipilot.inference.conversation import system_message_ids
    from guipilot.models.gui_tokens import GuiTokenSchema
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return [1000+ord(char) for char in text]
    tokenizer, schema = Tokenizer(), GuiTokenSchema()
    expected = ((schema.im_start_id,)+tuple(tokenizer.encode("system\ndomain"))
                +(schema.im_end_id,)+tuple(tokenizer.encode("\n")))
    assert system_message_ids(tokenizer, " domain ") == (
        (schema.im_start_id,)+tuple(tokenizer.encode("system\n domain "))+(schema.im_end_id,)+tuple(tokenizer.encode("\n")))
    explicit = system_message_ids(tokenizer, "domain", protocol=protocol.to_dict())
    combined = compose_system_prompt("domain", protocol=protocol)
    assert explicit == expected
    assert system_message_ids(tokenizer, combined) == system_message_ids(tokenizer, combined, protocol=protocol)
    assert explicit.count(schema.im_start_id) == explicit.count(schema.im_end_id) == 1


def test_import_restore_and_compose_saved_protocol_are_pure_without_torch_or_env_mutation(protocol):
    code = """
import json, os, sys
before = dict(os.environ)
from guipilot.action_protocol import ActionProtocol, compose_system_prompt
saved = json.loads(sys.argv[1])
restored = ActionProtocol.from_dict(saved)
assert compose_system_prompt('domain', protocol=restored).endswith(restored.text)
assert 'torch' not in sys.modules
assert not any(name.startswith(('guipilot.models', 'guipilot.inference', 'guipilot.executor')) for name in sys.modules)
assert dict(os.environ) == before
print('pure')
"""
    result = subprocess.run([sys.executable, "-c", code, json.dumps(protocol.to_dict())],
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1"}, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "pure"


def test_protocol_block_end_marker_is_not_a_native_message_end(protocol):
    assert protocol.text.endswith(ACTION_PROTOCOL_END)
    assert "<|im_end|>" not in protocol.text
