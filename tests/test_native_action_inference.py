"""Native multi-piece text decoding with CPU scripts, never a real executor."""
from __future__ import annotations

from dataclasses import replace
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1
from guipilot.actions import GuiActionDecodeConfig, GuiActionLogitsRequest, GuiActionTokenController
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.inference import inspect_cli
from guipilot.inference.native_action import (
    NativeActionGenerationError, analyze_native_generated_tokens,
    generate_native_action_from_prompt, generate_native_unconstrained, native_program_prefix,
)
from guipilot.inference.prompt import GuiPrompt, GuiConversationHistoryTurn, build_qwen_gui_conversation_prompt
from guipilot.inference.qwen_action import QwenActionLogitsProvider
from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_ID_BY_TEXT, GuiTokenSchema
from guipilot.native_gui_codec import encode_assistant_target


SCHEMA = GuiTokenSchema()
BEGIN, END = "<|gui_action_step_begin|>", "<|gui_action_step_end|>"
ACTION = BEGIN + "<|gui_dt_150ms|><|gui_key_057|>" + END
POINTER = BEGIN + "<|gui_dt_100ms|><|gui_mode_abs_pointer|><|gui_abs_x_0100|><|gui_abs_y_0300|><|gui_mb_left|>" + END


class NativeTokenizer:
    """UTF8-byte BPE surrogate: every GUI tag spans many original IDs."""
    special = {"<|im_start|>": SCHEMA.im_start_id, "<|im_end|>": SCHEMA.im_end_id,
        "<|vision_pad|>": NATIVE_HISTORY_PAD_ID, "<|vision_start|>": SCHEMA.vision_start_id,
        "<|vision_end|>": SCHEMA.vision_end_id, "<|image_pad|>": SCHEMA.image_pad_id}
    eos_token_id = SCHEMA.im_end_id

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        chunks = re.split("(" + "|".join(re.escape(value) for value in self.special) + ")", text)
        return [value for chunk in chunks for value in
                ([self.special[chunk]] if chunk in self.special else [byte + 1 for byte in chunk.encode()])]

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        reverse = {value: text for text, value in self.special.items()}
        output, buffer = [], bytearray()
        for value in ids:
            if value in reverse:
                output.append(buffer.decode(errors="replace"))
                buffer.clear()
                output.append(reverse[value])
            else:
                buffer.append(value - 1)
        output.append(buffer.decode(errors="replace"))
        return "".join(output)

    def convert_ids_to_tokens(self, ids):
        reverse = {value: text for text, value in self.special.items()}
        return [reverse.get(value, f"byte{value}") for value in ids]


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Provider:
    def __init__(self, text):
        self.tokens = NativeTokenizer().encode(text)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        assert request.allowed_token_ids == ()
        assert request.prefix_token_ids == tuple(self.tokens[:len(request.prefix_token_ids)])
        token = self.tokens[len(request.prefix_token_ids)]
        logits = torch.full((SCHEMA.base_token_id,), -10.)
        logits[token] = 10.
        return logits


def provider_model(provider):
    def model(**kwargs):
        # No actual embedding/backbone is loaded. Tokens after the fixed [9]
        # prompt are exactly the request-local native generated prefix.
        prefix = tuple(kwargs["input_ids"][0, 1:].tolist())
        logits = provider(GuiActionLogitsRequest("fake", prefix, ()))
        return SimpleNamespace(logits=logits.view(1, 1, -1))
    return model


def prompt():
    return GuiPrompt((9,), (), (), (0, 0), (0, 0), action_representation=NATIVE_TEXT_V1)


def test_full_native_multistep_intention_is_not_a_gui_single_token_sequence():
    text = "<intention>按住A，再点击</intention>\n" + ACTION + POINTER + "<|im_end|>"
    provider = Provider(text)
    result = generate_native_unconstrained(provider, NativeTokenizer())
    assert result["strict_parse_ok"] and result["natural_message_end"]
    assert result["raw_token_ids"] == provider.tokens
    assert result["assembled_text"] == text
    assert result["intention_text"] == "按住A，再点击"
    assert len(result["parsed_action_steps"]) == 2
    assert max(result["raw_token_ids"]) < GUI_BASE_TOKEN_ID
    assert min(result["semantic_action_token_ids"]) >= GUI_BASE_TOKEN_ID
    assert result["forced_token_count"] == 0 and not result["vocabulary_whitelist_used"]
    decoded = generate_native_action_from_prompt(provider_model(Provider(text)), prompt(), tokenizer=NativeTokenizer(),
        decode_config=GuiActionDecodeConfig(max_steps=4), use_incremental_cache=False)
    assert decoded.token_ids == tuple(provider.tokens)
    assert decoded.semantic_action_token_ids == tuple(result["semantic_action_token_ids"])
    expected = GuiActionTokenController().plan_tokens(decoded.semantic_action_token_ids)
    assert decoded.controls == expected.controls and len(decoded.controls) == 2
    assert not hasattr(decoded, "token_offsets")


def test_guided_intention_prefix_and_handshake_are_multi_bpe_and_auditable():
    text = "<intention>打开菜单</intention>\n" + ACTION + "<|im_end|>"
    result = generate_native_unconstrained(Provider(text), NativeTokenizer(), output_mode="intention")
    assert result["strict_parse_ok"] and result["assembled_text"] == text
    assert len(result["forced_insertions"]) == 2
    assert all(len(row["token_ids"]) > 1 for row in result["forced_insertions"])
    assert result["forced_token_count"] + len(result["raw_token_ids"]) == len(result["assembled_token_ids"])
    assert result["raw_token_ids"] != result["assembled_token_ids"]
    assert len(native_program_prefix(NativeTokenizer(), "action")) > 1


def test_guided_empty_intention_matches_training_fragment_encoding():
    tokenizer = NativeTokenizer()
    prefix = native_program_prefix(tokenizer, "empty-intention")
    training = encode_assistant_target(tokenizer, action_token_ids=(GUI_TOKEN_ID_BY_TEXT[BEGIN],),
                                      intention_text="", include_message_end=False)
    assert prefix == training.token_ids
    text = "<intention></intention>\n" + ACTION + "<|im_end|>"
    result = generate_native_unconstrained(Provider(text), tokenizer, output_mode="empty-intention")
    assert result["strict_parse_ok"] and result["intention_text"] == ""


@pytest.mark.parametrize("text", ["I cannot do this.<|im_end|>", BEGIN + END + "<|im_end|>",
    ACTION + "unexpected prose<|im_end|>", "<intention><|vision_pad|></intention>" + ACTION + "<|im_end|>"])
def test_invalid_full_vocab_output_is_kept_not_repaired_or_executed(text):
    result = generate_native_unconstrained(Provider(text), NativeTokenizer())
    assert not result["strict_parse_ok"] and result["assembled_text"] == text
    assert result["raw_token_ids"] == NativeTokenizer().encode(text)
    with pytest.raises(NativeActionGenerationError) as error:
        generate_native_action_from_prompt(provider_model(Provider(text)), prompt(), tokenizer=NativeTokenizer(),
                                           use_incremental_cache=False)
    assert error.value.inspection["assembled_text"] == text


def test_missing_eos_and_action_segment_cap_never_execute_partial_plan():
    text = ACTION + "<|im_end|>"
    length = len(NativeTokenizer().encode(ACTION))
    result = generate_native_unconstrained(Provider(text), NativeTokenizer(), max_new_tokens=length)
    assert result["strict_parse_ok"] and not result["natural_message_end"] and result["truncated"]
    with pytest.raises(NativeActionGenerationError, match="incomplete"):
        generate_native_action_from_prompt(provider_model(Provider(text)), prompt(), tokenizer=NativeTokenizer(),
            max_new_tokens=length, use_incremental_cache=False)
    with pytest.raises(NativeActionGenerationError, match="no trajectory truncated"):
        generate_native_action_from_prompt(provider_model(Provider(ACTION + POINTER + "<|im_end|>")), prompt(),
            tokenizer=NativeTokenizer(), decode_config=GuiActionDecodeConfig(max_steps=1), use_incremental_cache=False)


def test_cancel_is_cooperative_and_propagated_to_runtime_without_execution():
    provider = Provider(ACTION + "<|im_end|>")
    result = generate_native_unconstrained(provider, NativeTokenizer(), cancelled=lambda: len(provider.requests) == 2)
    assert result["stop_reason"] == "cancelled" and len(result["raw_token_ids"]) == 2
    def cancelled(**_kw):
        raise ActionPlanCancelled("cancel test")
    with pytest.raises(ActionPlanCancelled, match="cancel test"):
        generate_native_action_from_prompt(cancelled, prompt(), tokenizer=NativeTokenizer())


def test_explicit_history_mask_does_not_claim_literal_anchor_and_only_prefills_once():
    calls = []
    class Model:
        supports_cpu_history_clips = True
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(logits=torch.zeros((1, 1, 20)), past_key_values=SimpleNamespace())
    context = (NATIVE_HISTORY_PAD_ID, 1, NATIVE_HISTORY_PAD_ID, SCHEMA.image_pad_id)
    native_prompt = GuiPrompt(context, (2,), (7,), (0, 0), (0, 0), action_representation=NATIVE_TEXT_V1)
    clips = torch.zeros((1, 1, 6, 4, 4), dtype=torch.uint8)
    provider = QwenActionLogitsProvider.from_prompt(Model(), native_prompt, history_clips=clips,
        mm_token_type_ids=torch.tensor([[0, 0, 0, 1]]), model_kwargs={"pixel_values": torch.ones((1, 3))},
        use_incremental_cache=True)
    provider(GuiActionLogitsRequest("native", (), ()))
    provider(GuiActionLogitsRequest("native", (8,), ()))
    assert calls[0]["history_memory_mask"].tolist() == [[False, False, True, False]]
    assert calls[0]["history_clips"] is clips and calls[0]["mm_token_type_ids"].tolist() == [[0, 0, 0, 1]]
    assert calls[1]["input_ids"].tolist() == [[8]]
    assert not {"history_memory_mask", "history_clips", "pixel_values"}.intersection(calls[1])


def test_native_prompt_has_explicit_slots_and_no_extended_gui_ids():
    tokenizer = NativeTokenizer()
    history = tuple(tokenizer.encode(ACTION))
    native_prompt = build_qwen_gui_conversation_prompt(tokenizer=tokenizer, system_prompt="执行任务",
        task_text="文字里提到<|vision_pad|>不等于历史图", current_image_token_count=2,
        history_turns=(GuiConversationHistoryTurn(8, history),), action_representation=NATIVE_TEXT_V1)
    assert max(native_prompt.token_ids) < GUI_BASE_TOKEN_ID
    assert native_prompt.token_ids.count(NATIVE_HISTORY_PAD_ID) == 2
    assert len(native_prompt.visual_memory_pad_positions) == 1 and native_prompt.frame_indices == (8,)


def test_native_online_runtime_preserves_history_bpe_and_source_frame_slot(monkeypatch):
    from guipilot.inference import runtime as module
    scripts = NativeTokenizer().encode(ACTION + POINTER + "<|im_end|>")
    calls = []
    class Model:
        action_representation = NATIVE_TEXT_V1
        training_mode = "joint"
        action_protocol = None
        supports_cpu_history_clips = True
        def __call__(self, **kwargs):
            if kwargs.get("past_key_values") is None:
                self.index = 0
            token = scripts[self.index]
            self.index += 1
            calls.append(kwargs)
            logits = torch.full((1, 1, SCHEMA.base_token_id), -10.)
            logits[0, 0, token] = 10.
            return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace())
    native = SimpleNamespace(image_token_count=2, pixel_values=np.zeros((2, 3), dtype=np.float32),
                             image_grid_thw=np.array([1, 2, 4]))
    monkeypatch.setattr(module, "rgb_frame_to_qwen_native_image_features", lambda *_a, **_kw: native)
    releases, plans = [], []
    executor = SimpleNamespace(release_all_best_effort=lambda: releases.append(True))
    scheduler = SimpleNamespace(now=lambda: 1., execute_plan=lambda _e, controls, **_kw:
        plans.append(controls) or SimpleNamespace(events=("preview only",), inference_elapsed_ms=0., waited_ms=0.))
    config = GuiAgentRuntimeConfig.from_text(tokenizer=NativeTokenizer(), system_prompt="执行任务", task_text="按键",
        decode_config=GuiActionDecodeConfig(max_steps=4), action_representation=NATIVE_TEXT_V1)
    runtime = GuiAgentRuntime(model=Model(), executor=executor, config=config, scheduler=scheduler)
    first = runtime.step(np.zeros((8, 8, 3), dtype=np.uint8))
    second = runtime.step(np.full((8, 8, 3), 255, dtype=np.uint8))
    assert len(plans) == 2 and not releases
    assert first.history_clips_shape == () and second.history_clips_shape == (1, 1, 6, 4, 4)
    assert runtime.history_turns[0].assistant_token_ids == tuple(scripts[:-1])
    prefills = [call for call in calls if call.get("past_key_values") is None]
    assert len(prefills) == 2 and "history_memory_mask" not in prefills[0]
    assert prefills[1]["history_memory_mask"].sum().item() == 1
    assert all(int(call["input_ids"].max()) < GUI_BASE_TOKEN_ID for call in calls)
    with pytest.raises(ValueError, match="disagrees"):
        GuiAgentRuntime(model=Model(), executor=executor, config=replace(config, action_representation="gui_tokens_v1"))


def test_inspector_native_sample_uses_mask_and_returns_unrepaired_raw_bpe(monkeypatch):
    batch = SimpleNamespace(input_ids=torch.tensor([[4, NATIVE_HISTORY_PAD_ID, 8, 99]]), context_lengths=(3,),
        history_memory_mask=torch.tensor([[False, True, False, False]]), frame_indices=torch.tensor([[2]]),
        history_clips=torch.zeros((1, 1, 6, 4, 4), dtype=torch.uint8), mm_token_type_ids=torch.zeros((1, 4), dtype=torch.int32),
        pixel_values=torch.ones((1, 3)), image_grid_thw=torch.tensor([[1, 2, 4]]), pixel_values_videos=None, video_grid_thw=None)
    monkeypatch.setattr(inspect_cli, "build_session_training_batch", lambda *_a, **_kw: batch)
    tokens = NativeTokenizer().encode(ACTION + "<|im_end|>")
    class Model:
        supports_cpu_history_clips = True
        def __init__(self):
            self.calls = []
        def __call__(self, **kwargs):
            token = tokens[len(self.calls)]
            self.calls.append(kwargs)
            logits = torch.full((1, 1, SCHEMA.base_token_id), -10.)
            logits[0, 0, token] = 10.
            return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace())
    model = Model()
    sample = SimpleNamespace(action_representation=NATIVE_TEXT_V1, continuous_segment_id="segment",
        current_image_path="source.png", turn=SimpleNamespace(assistant_intent_text=None, source_step=2,
            target_step=3, session_id="s", action_token_ids=(), loss_enabled=True))
    result = inspect_cli.inspect_session_sample(model, sample, NativeTokenizer(), device="cpu",
        max_history_prefix_tokens=32768, max_new_tokens=1024)
    assert result["strict_parse_ok"] and result["raw_token_ids"] == tokens
    assert result["history_frame_count"] == 1 and result["current_target_supplied_to_model"] is False
    assert model.calls[0]["input_ids"].tolist() == [[4, NATIVE_HISTORY_PAD_ID, 8]]
    assert model.calls[0]["history_memory_mask"].tolist() == [[False, True, False]]
    assert json.loads(json.dumps(result))["action_representation"] == NATIVE_TEXT_V1


def test_analysis_does_not_call_plain_text_or_incomplete_tags_a_valid_action():
    for value in ("hello", BEGIN[:-2], ACTION + "<|im_start|>"):
        result = analyze_native_generated_tokens(NativeTokenizer().encode(value), NativeTokenizer())
        assert not result["strict_parse_ok"] and result["decoded_text"] == value


def native_metadata():
    from guipilot.models.qwen_lora import LoRARecipe
    return {"guipilot_training": {"version": 1, "action_representation": NATIVE_TEXT_V1,
        "native_vocab_size": SCHEMA.base_token_id, "semantic_action_schema": SCHEMA.to_dict(),
        "lora_recipe": LoRARecipe().to_dict(), "input_embedding": {"kind": "native_frozen",
            "base_vocab_size": SCHEMA.base_token_id, "initialization": {
                "kind": "native_frozen", "vocab_size": SCHEMA.base_token_id}},
        "output_head": {"kind": "native_frozen", "vocab_size": SCHEMA.base_token_id}, "gui_config": {}}}


def test_saved_native_runtime_configuration_keeps_original_vocab_no_partition_or_head_lora(tmp_path, monkeypatch):
    from guipilot.inference.runtime_models import _configure_runtime_training_modules
    from guipilot.models import qwen_lora
    payload = native_metadata()
    config = tmp_path / "config.json"
    before = json.dumps(payload).encode()
    config.write_bytes(before)
    calls = []
    monkeypatch.setattr(qwen_lora, "configure_gui_training_modules", lambda *a, **kw: calls.append((a, kw)))
    model = SimpleNamespace(config=SimpleNamespace(action_representation=NATIVE_TEXT_V1))
    _configure_runtime_training_modules(model, tmp_path)
    assert len(calls) == 1 and calls[0][1]["output_head_kind"] == "native_frozen"
    assert calls[0][1]["base_vocab_size"] == SCHEMA.base_token_id
    assert config.read_bytes() == before
    payload["guipilot_training"]["output_head"]["kind"] = "lora"
    config.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="output head"):
        _configure_runtime_training_modules(model, tmp_path)


def test_native_cli_loads_semantic_schema_and_never_extends_tokenizer(tmp_path, monkeypatch):
    from guipilot.inference.cli import load_runtime_action_representation, load_runtime_token_schema, load_runtime_tokenizer
    import transformers
    from guipilot.models import gui_tokens
    path = tmp_path / "config.json"
    path.write_text(json.dumps(native_metadata()))
    before = path.read_bytes()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: NativeTokenizer())
    monkeypatch.setattr(gui_tokens, "extend_tokenizer_for_gui", lambda *_a, **_kw: pytest.fail("native extension"))
    schema = load_runtime_token_schema(tmp_path)
    tokenizer = load_runtime_tokenizer("gui-vla", tmp_path, token_schema=schema)
    assert load_runtime_action_representation(tmp_path) == NATIVE_TEXT_V1
    assert tokenizer.encode(BEGIN) != [GUI_TOKEN_ID_BY_TEXT[BEGIN]]
    assert schema == SCHEMA and path.read_bytes() == before
    path.write_text("{}")  # An original raw base also stays native/unextended.
    assert load_runtime_action_representation(tmp_path) == NATIVE_TEXT_V1
    assert load_runtime_token_schema(tmp_path) == SCHEMA
    load_runtime_tokenizer("gui-vla", tmp_path, token_schema=schema)


def test_native_offline_evaluation_compares_parsed_semantics_not_model_bpe(monkeypatch):
    from guipilot.eval import evaluate_gui_session_samples
    from guipilot.data import session_training
    from guipilot.native_gui_codec import parse_native_action_text
    ids = parse_native_action_text(ACTION).semantic_action_token_ids
    batch = SimpleNamespace(input_ids=torch.tensor([[9, 99]]), context_lengths=(1,), frame_indices=None,
        history_memory_mask=torch.zeros((1, 2), dtype=torch.bool), history_clips=None, mm_token_type_ids=None,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None)
    monkeypatch.setattr(session_training, "build_session_training_batch", lambda *_a, **_kw: batch)
    sample = SimpleNamespace(action_representation=NATIVE_TEXT_V1, continuous_segment_id="segment",
        base_context_ids=(9,), history_token_count=0, turn=SimpleNamespace(loss_enabled=True,
            source_step=0, action_token_ids=ids))
    result = evaluate_gui_session_samples(provider_model(Provider(ACTION + "<|im_end|>")), (sample,),
        tokenizer=NativeTokenizer(), intention_mode="optional")
    assert result.sample_count == result.token_exact_count == result.control_exact_count == 1
    assert result.results[0].predicted_offsets == tuple(value - GUI_BASE_TOKEN_ID for value in ids)


def test_invalid_generated_model_row_is_preserved_even_when_tokenizer_cannot_decode():
    def provider(_request):
        logits = torch.zeros(SCHEMA.base_token_id + 1)
        logits[-1] = 10.
        return logits
    result = generate_native_unconstrained(provider, NativeTokenizer())
    assert result["raw_token_ids"] == [SCHEMA.base_token_id]
    assert result["generation_error"] and result["raw_decode_error"]
    assert not result["strict_parse_ok"]


def test_unmapped_original_padding_row_cannot_disappear_into_apparently_valid_text():
    class PaddedTokenizer(NativeTokenizer):
        def convert_ids_to_tokens(self, ids):
            return [None if value == 12345 else super(PaddedTokenizer, self).convert_ids_to_tokens([value])[0]
                    for value in ids]
        def decode(self, ids, **kw):
            return super().decode([value for value in ids if value != 12345], **kw)
    tokens = [12345, *NativeTokenizer().encode(ACTION + "<|im_end|>")]
    result = analyze_native_generated_tokens(tokens, PaddedTokenizer())
    assert result["raw_token_ids"] == tokens and not result["strict_parse_ok"]
    assert result["text_decode_error"] and not result["text_integrity_ok"]


def test_native_execution_config_does_not_apply_legacy_start_token_gate(tmp_path):
    from guipilot.recorder.execution_ui import ExecutionLaunchConfig
    (tmp_path / "config.json").write_text(json.dumps(native_metadata()))
    (tmp_path / "guipilot_production_manifest.json").write_text(json.dumps({"training_state": {
        "action_representation": NATIVE_TEXT_V1, "train_start_tokens": False}}))
    ExecutionLaunchConfig(model_path=tmp_path, model="gui-vla", task="test", system_prompt="system",
                          intention_mode="optional").validate()


@pytest.mark.parametrize("change", ["representation", "schema", "namespace", None])
def test_native_execution_ui_requires_matching_native_semantics_report(tmp_path, monkeypatch, change):
    from guipilot.recorder import execution_ui
    from guipilot.sample_contract import current_sample_contract
    (tmp_path / "config.json").write_text(json.dumps(native_metadata()))
    payload = dict(input_protocol="qwen_session", sample_contract=current_sample_contract(),
        decode_config={"max_steps": 64, "stop_at_message_end": True}, intention_mode="optional",
        max_history_prefix_tokens=32768, action_representation=NATIVE_TEXT_V1,
        semantic_action_schema=SCHEMA.to_dict(), token_exact_namespace="semantic_action_tokens_not_model_bpe",
        action_protocol=None)
    if change == "representation":
        payload.pop("action_representation")
    elif change == "schema":
        payload["semantic_action_schema"] = {}
    elif change == "namespace":
        payload["token_exact_namespace"] = "native_bpe"
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(payload))
    calls = []
    monkeypatch.setattr(execution_ui, "load_saved_action_protocol", lambda _path: None)
    monkeypatch.setattr(execution_ui, "validate_eval_report_file", lambda *_a, **_kw:
        calls.append(True) or SimpleNamespace(passed=True))
    if change:
        with pytest.raises(ValueError, match="动作文本表示|动作语义映射"):
            execution_ui.validate_production_eval_report(path, tmp_path)
        assert not calls
    else:
        execution_ui.validate_production_eval_report(path, tmp_path)
        assert calls == [True]
