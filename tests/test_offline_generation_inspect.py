"""Free-vocabulary CPU checks: invalid model output must remain visibly invalid."""
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.inference import inspect_cli as inspect
from guipilot.inference.qwen_action import QwenActionLogitsProvider
from guipilot.models.gui_tokens import (
    ABS_X_START, DT_TOKEN_ID_BY_MS, FINAL_VOCAB_SIZE, GUI_ACTION_STEP_BEGIN,
    GUI_ACTION_STEP_END, GUI_TOKEN_ID_BY_TEXT, INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID, QWEN_IM_END_TOKEN_ID, GuiTokenSchema,
    GUI_FRAME_MEMORY_PAD_ID, GUI_BASE_TOKEN_ID, QWEN_IM_START_TOKEN_ID,
    QWEN_VISION_START_TOKEN_ID, QWEN_NATIVE_IMAGE_TOKEN_ID,
)


BEGIN, END, EOS = GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END, QWEN_IM_END_TOKEN_ID
DT = DT_TOKEN_ID_BY_MS[100]


class Tokenizer:
    eos_token_id = EOS
    texts = {value: name for name, value in GUI_TOKEN_ID_BY_TEXT.items()}
    texts.update({10: "\n", 42: "打开菜单", 43: "\ufffd乱码", 44: "unrelated text", EOS: "<|im_end|>"})

    def encode(self, text, add_special_tokens=False):
        assert text == "\n" and add_special_tokens is False
        return [10]

    def convert_ids_to_tokens(self, ids):
        return [self.texts.get(value, f"[{value}]") for value in ids]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        return "".join(self.convert_ids_to_tokens(ids))


class FullVocabularyProvider:
    def __init__(self, tokens, *, failure_at=None):
        self.tokens, self.failure_at, self.requests = tokens, failure_at, []

    def __call__(self, request):
        assert request.allowed_token_ids == ()  # Never use a schema whitelist.
        assert request.prefix_token_ids == tuple(self.tokens[:len(self.requests)])
        if len(self.requests) == self.failure_at:
            raise RuntimeError("injected model failure")
        token = self.tokens[len(self.requests)]
        self.requests.append(request)
        logits = torch.full((FINAL_VOCAB_SIZE,), -1000.)
        logits[token] = 10
        return logits


def test_free_generation_preserves_invalid_highest_logit_instead_of_forcing_action_begin():
    provider = FullVocabularyProvider([43, EOS])
    result = inspect.generate_unconstrained(provider, Tokenizer(), eos_token_ids=(EOS,))
    assert result["raw_token_ids"] == [43, EOS]
    assert result["decoded_text"] == "\ufffd乱码<|im_end|>"
    assert result["unicode_replacement_character_count"] == 1
    assert not result["strict_parse_ok"] and result["strict_parse_error"]
    assert result["forced_token_count"] == 0 and not result["vocabulary_whitelist_used"]
    assert result["stop_reason"] == "eos" and not result["truncated"]


def test_optional_intention_and_action_are_chosen_by_full_vocab_and_parsed_without_executor():
    tokens = [INTENTION_BEGIN_TOKEN_ID, 42, INTENTION_END_TOKEN_ID, 10, BEGIN, DT, END, EOS]
    result = inspect.generate_unconstrained(FullVocabularyProvider(tokens), Tokenizer(), eos_token_ids=(EOS,))
    assert result["raw_token_ids"] == tokens
    assert result["intention_text"] == "打开菜单"
    assert result["action_token_ids"] == [BEGIN, DT, END]
    assert result["strict_parse_ok"] and result["parsed_action_steps"][0]["dt_ms"] == 100
    assert result["intention_content_error"] is None and result["text_integrity_ok"]


@pytest.mark.parametrize("control_token", [
    GUI_FRAME_MEMORY_PAD_ID, GUI_BASE_TOKEN_ID, FINAL_VOCAB_SIZE-1,
    INTENTION_BEGIN_TOKEN_ID, QWEN_IM_START_TOKEN_ID, EOS,
    QWEN_VISION_START_TOKEN_ID, QWEN_NATIVE_IMAGE_TOKEN_ID, 248319,
])
def test_intention_cannot_hide_gui_nested_role_vision_or_reserved_control_tokens(control_token):
    tokens = [INTENTION_BEGIN_TOKEN_ID, control_token, INTENTION_END_TOKEN_ID, BEGIN, DT, END]
    result = inspect.analyze_generated_tokens(tokens, Tokenizer())
    assert result["raw_token_ids"] == tokens
    assert result["action_token_ids"] == [BEGIN, DT, END]
    assert result["intention_content_error"]["invalid_tokens"] == [dict(position=1, token_id=control_token)]
    assert result["format_errors"] and not result["strict_parse_ok"]


def test_tokenizer_special_ids_inside_base_text_domain_are_also_rejected():
    class ExtraControlTokenizer(Tokenizer):
        all_special_ids = [47]

    tokens = [INTENTION_BEGIN_TOKEN_ID, 47, INTENTION_END_TOKEN_ID, BEGIN, DT, END]
    result = inspect.analyze_generated_tokens(tokens, ExtraControlTokenizer())
    assert result["intention_content_error"] and not result["strict_parse_ok"]


def test_natural_multilingual_intention_is_not_automatically_called_garbled():
    class ForeignTokenizer(Tokenizer):
        texts = {**Tokenizer.texts, 45: "Öppna menyn / 日本語 / مرحبا"}

    tokens = [INTENTION_BEGIN_TOKEN_ID, 45, INTENTION_END_TOKEN_ID, BEGIN, DT, END]
    result = inspect.analyze_generated_tokens(tokens, ForeignTokenizer())
    assert result["strict_parse_ok"] and result["text_integrity_ok"]
    assert result["text_integrity_warning"] is None
    assert result["language_quality_not_automatically_judged"]


def test_every_action_step_requires_dt_without_adding_or_repairing_it():
    tokens = [BEGIN, END, BEGIN, DT, END]
    result = inspect.analyze_generated_tokens(tokens, Tokenizer())
    assert result["raw_token_ids"] == result["action_token_ids"] == tokens
    assert not result["strict_parse_ok"] and result["strict_parse_error"] is None
    assert result["parsed_action_steps"][0]["dt_ms"] is None
    assert result["parsed_action_steps"][1]["dt_ms"] == 100
    assert result["format_errors"] == ["Action step 0 is missing its required DT token"]
    assert inspect.analyze_generated_tokens([BEGIN, DT, END], Tokenizer())["strict_parse_ok"]


@pytest.mark.parametrize("tokens", [
    [BEGIN, DT, GUI_TOKEN_ID_BY_TEXT["<|gui_mode_abs_pointer|>"], ABS_X_START, END, EOS],
    [INTENTION_BEGIN_TOKEN_ID, 42, BEGIN, DT, END, EOS],
    [BEGIN, DT, END, 44, EOS],
    [EOS],
])
def test_malformed_outputs_are_reported_and_not_repaired(tokens):
    result = inspect.generate_unconstrained(FullVocabularyProvider(tokens), Tokenizer(), eos_token_ids=(EOS,))
    assert result["raw_token_ids"] == tokens
    assert not result["strict_parse_ok"]
    assert result["strict_parse_error"] is not None or result["format_errors"]


def test_max_tokens_and_optional_natural_step_end_are_distinct():
    tokens = [BEGIN, DT, END, 44, EOS]
    incomplete = inspect.generate_unconstrained(FullVocabularyProvider(tokens), Tokenizer(), max_new_tokens=2)
    assert incomplete["raw_token_ids"] == tokens[:2]
    assert incomplete["stop_reason"] == "max_new_tokens" and incomplete["truncated"]
    assert not incomplete["strict_parse_ok"]
    ended = inspect.generate_unconstrained(FullVocabularyProvider(tokens), Tokenizer(), stop_on_step_end=True)
    assert ended["raw_token_ids"] == tokens[:3] and ended["stop_reason"] == "step_end"
    assert ended["strict_parse_ok"]


def test_cancellation_deadline_and_model_error_keep_partial_original_tokens():
    provider = FullVocabularyProvider([42, EOS])
    cancelled = inspect.generate_unconstrained(provider, Tokenizer(), cancelled=lambda: bool(provider.requests))
    assert cancelled["raw_token_ids"] == [42] and cancelled["stop_reason"] == "cancelled"
    expired = inspect.generate_unconstrained(provider, Tokenizer(), deadline=0)
    assert expired["raw_token_ids"] == [] and expired["stop_reason"] == "wall_time_limit"
    failed = inspect.generate_unconstrained(FullVocabularyProvider([42, EOS], failure_at=1), Tokenizer())
    assert failed["raw_token_ids"] == [42] and failed["stop_reason"] == "generation_error"
    assert failed["generation_error"]["message"] == "injected model failure"


def test_nonfinite_full_vocabulary_logits_are_not_silently_masked():
    result = inspect.generate_unconstrained(lambda _: torch.full((10,), float("nan")), Tokenizer())
    assert result["raw_token_ids"] == []
    assert result["generation_error"]["type"] == "ValueError"


class CachedModel:
    def __init__(self, tokens=(BEGIN, DT, END, EOS), *, returns_cache=True, fail=False):
        self.tokens, self.returns_cache, self.fail, self.calls = tokens, returns_cache, fail, []

    def __call__(self, **kwargs):
        if self.fail:
            raise RuntimeError("fake forward failed")
        index = len(self.calls)
        self.calls.append(kwargs)
        logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.)
        logits[0, 0, self.tokens[index]] = 10
        return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace() if self.returns_cache else None)


def batch_fixture():
    return SimpleNamespace(
        input_ids=torch.tensor([[11, 12, 99, 42, BEGIN, END]]), context_lengths=(3,),
        frame_indices=None, history_clips=None, pixel_values=torch.ones(2, 3),
        image_grid_thw=torch.ones(1, 3), pixel_values_videos=None, video_grid_thw=None,
        mm_token_type_ids=torch.zeros(1, 6, dtype=torch.int32),
    )


def sample_fixture(index=0):
    return SimpleNamespace(continuous_segment_id=0, current_image_path=f"frames/{index}.png",
        ordered_data_fingerprint="same-dataset",
        turn=SimpleNamespace(source_step=index, target_step=index+1, session_id="fixed-session",
                             assistant_intent_text="CURRENT_TARGET_MUST_NOT_LEAK", action_token_ids=(BEGIN, DT, END)))


def test_session_path_uses_context_only_then_real_incremental_cache_without_repeated_images(monkeypatch):
    monkeypatch.setattr(inspect, "build_session_training_batch", lambda *a, **k: batch_fixture())
    model = CachedModel()
    result = inspect.inspect_session_sample(model, sample_fixture(), Tokenizer(), device="cpu",
        max_history_prefix_tokens=32768, max_new_tokens=16)
    assert result["strict_parse_ok"]
    assert model.calls[0]["input_ids"].tolist() == [[11, 12, 99]]
    assert [row["input_tokens"] for row in result["cache_forward_calls"]] == [3, 1, 1, 1]
    assert [row["native_image_supplied"] for row in result["cache_forward_calls"]] == [True, False, False, False]
    assert result["current_target_supplied_to_model"] is False


def test_missing_incremental_cache_is_visible_error_not_whole_prefix_recompute():
    model = CachedModel(tokens=(42, EOS), returns_cache=False)
    trace = inspect._TraceCachedModel(model)
    provider = QwenActionLogitsProvider.from_sequences(trace, [11, 12], device="cpu")
    provider.use_incremental_cache = provider._cache_supported = True
    result = inspect.generate_unconstrained(provider, Tokenizer())
    assert len(model.calls) == 1
    assert result["raw_token_ids"] == [42]
    assert "Incremental cache unavailable" in result["generation_error"]["message"]


def test_session_inspection_reports_segment_and_does_not_invent_a_result_image(monkeypatch):
    monkeypatch.setattr(inspect, "build_session_training_batch", lambda *a, **k: batch_fixture())
    sample = sample_fixture(17)
    sample.turn.target_step = None
    sample.turn.recording_segment_index = 3
    result = inspect.inspect_session_sample(CachedModel(), sample, Tokenizer(), device="cpu",
        max_history_prefix_tokens=32768, max_new_tokens=16)
    assert result["recording_segment_index"] == 3
    assert result["source_step"] == 17 and result["target_step"] is None
    assert result["current_frame_path"] == "frames/17.png"
    assert result["current_target_supplied_to_model"] is False


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    from guipilot.training import production_checkpoint
    # This fake manifest exercises generation/reporting, not the full artifact
    # reader; dedicated metadata tests cover verified protocol restoration.
    monkeypatch.setattr(production_checkpoint, 'load_checkpoint_action_protocol', lambda _: None)
    model, source = tmp_path/"model", tmp_path/"session"
    model.mkdir()
    source.mkdir()
    from guipilot.sample_contract import current_sample_contract
    manifest = dict(full_weight_coverage=True, global_step=568, training_state=dict(
        ordered_data_fingerprint="same-dataset", sample_cursor=2, completed_epochs=0,
        sample_contract=current_sample_contract()))
    (model/"guipilot_production_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (model/"config.json").write_text(json.dumps(dict(guipilot_training=dict(token_schema=GuiTokenSchema().to_dict()))), encoding="utf-8")
    monkeypatch.setattr(inspect.GuiVLAModelConfig, "from_model_path", lambda _: SimpleNamespace(training_mode="action_only",vision=SimpleNamespace(image_height=4, image_width=8)))
    monkeypatch.setattr(inspect, "load_qwen_tokenizer_for_gui", lambda _: Tokenizer())
    monkeypatch.setattr(inspect, "build_session_training_batch", lambda *a, **k: batch_fixture())
    monkeypatch.setattr(inspect, "build_session_training_samples", lambda *a, **k: [sample_fixture(i) for i in range(3)])
    closed, built = [], []
    actual_model = CachedModel(tokens=(BEGIN, DT, END, EOS)*3)

    def build(*args, **kwargs):
        built.append(kwargs)
        return SimpleNamespace(model=actual_model, device="cpu", close=lambda: closed.append(True))

    monkeypatch.setattr(inspect, "build_runtime_model", build)
    args = ["--model-path", str(model), "--session-dir", str(source), "--sample-index", "0",
            "--sample-index", "2", "--output", str(tmp_path/"report.json"), "--device", "cpu"]
    return SimpleNamespace(args=args, output=tmp_path/"report.json", model=actual_model, closed=closed, built=built, source=source)


def test_cli_restores_saved_protocol_for_sample_context_and_report(cli_env, monkeypatch):
    from guipilot.action_protocol import build_action_protocol
    from guipilot.training import production_checkpoint
    protocol = build_action_protocol()
    monkeypatch.setattr(production_checkpoint, 'load_checkpoint_action_protocol', lambda _: protocol)
    configs = []
    def samples(*args, **kwargs):
        configs.append(kwargs['config'])
        return [sample_fixture(i) for i in range(3)]
    monkeypatch.setattr(inspect, 'build_session_training_samples', samples)
    assert inspect.main(cli_env.args) == 0
    report = json.loads(cli_env.output.read_text(encoding='utf-8'))
    assert configs[0].action_protocol == report['action_protocol'] == protocol.to_dict()
    assert report['current_generation_unconstrained']
    assert all(not row['current_target_supplied_to_model'] for row in report['samples'])


def test_cli_only_offline_outputs_seen_unseen_raw_tokens_and_closes(cli_env):
    env = cli_env
    assert inspect.main(env.args) == 0
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert env.closed == [True] and env.built[0]["qwen_resident_chunk_layers"] == 1
    assert not report["executes_actions"] and not report["captures_screen"]
    assert report["dataset_order_verified"]
    assert [row["training_coverage"] for row in report["samples"]] == ["seen_before_checkpoint", "not_yet_seen_at_checkpoint"]
    assert all(row["raw_token_ids"] == [BEGIN, DT, END, EOS] for row in report["samples"])


def test_cli_failure_returns_nonzero_report_and_closes(cli_env):
    env = cli_env
    env.model.fail = True
    assert inspect.main(env.args) == 1
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert env.closed == [True] and report["errors"][0]["message"] == "fake forward failed"
    assert report["samples"][0]["generation_error"]


def test_cli_invalid_or_garbled_free_output_is_nonzero_not_a_fabricated_valid_action(cli_env):
    env = cli_env
    env.model.tokens = (43, EOS)*3
    assert inspect.main(env.args) == 2
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert env.closed == [True]
    assert report["status"] == "invalid_output" and report["strict_parse_success_count"] == 0
    assert report["samples"][0]["raw_token_ids"] == [43, EOS]


def test_cli_replacement_character_in_valid_intention_is_warning_and_nonzero(cli_env):
    env = cli_env
    tokens = (INTENTION_BEGIN_TOKEN_ID, 43, INTENTION_END_TOKEN_ID, BEGIN, DT, END, EOS)
    env.model.tokens = tokens*3
    assert inspect.main(env.args) == 2
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert report["status"] == "text_integrity_warning"
    assert report["text_integrity_failure_count"] == 2
    assert report["strict_parse_success_count"] == 2
    assert report["samples"][0]["intention_text"] == "\ufffd乱码"
    assert report["samples"][0]["raw_token_ids"] == list(tokens)


def test_offline_trace_forwards_only_explicit_cpu_history_capability():
    capable = SimpleNamespace(supports_cpu_history_clips=True)
    assert inspect._TraceCachedModel(capable).supports_cpu_history_clips is True
    assert inspect._TraceCachedModel(SimpleNamespace()).supports_cpu_history_clips is False
    assert inspect._TraceCachedModel(SimpleNamespace(supports_cpu_history_clips="yes")).supports_cpu_history_clips is False


def test_cli_pre_cancel_does_not_load_model(cli_env, monkeypatch):
    env = cli_env
    control = env.output.with_name("control.json")
    control.write_text(json.dumps(dict(command="stop", generation="run1")), encoding="utf-8")
    monkeypatch.setattr(inspect, "build_runtime_model", lambda *a, **k: pytest.fail("cancelled request loaded weights"))
    assert inspect.main([*env.args, "--control-file", str(control), "--control-generation", "run1"]) == 0
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert report["samples"] == [] and report["stop_reason"] == "cancelled"


def test_cli_cleanup_failure_is_saved_and_returns_nonzero(cli_env, monkeypatch):
    env = cli_env

    def close():
        env.closed.append(True)
        raise RuntimeError("injected cleanup failure")

    monkeypatch.setattr(inspect, "build_runtime_model", lambda *a, **k: SimpleNamespace(
        model=env.model, device="cpu", close=close))
    assert inspect.main(env.args) == 1
    report = json.loads(env.output.read_text(encoding="utf-8"))
    assert env.closed == [True] and report["errors"][-1]["message"] == "injected cleanup failure"
    assert len(report["samples"]) == 2


def test_cli_rejects_source_directory_output_and_existing_report(cli_env):
    env = cli_env
    args = list(env.args)
    args[args.index("--output")+1] = str(env.source/"report.json")
    with pytest.raises(SystemExit):
        inspect.main(args)
    env.output.write_text("preserve me", encoding="utf-8")
    with pytest.raises(SystemExit):
        inspect.main(env.args)
    assert env.output.read_text() == "preserve me"


def test_cli_rejects_mismatched_ordered_dataset_before_loading(cli_env, monkeypatch):
    env = cli_env
    bad = sample_fixture()
    bad.ordered_data_fingerprint = "different-dataset"
    monkeypatch.setattr(inspect, "build_session_training_samples", lambda *a, **k: [bad]*3)
    with pytest.raises(SystemExit):
        inspect.main(env.args)
    assert env.built == []
