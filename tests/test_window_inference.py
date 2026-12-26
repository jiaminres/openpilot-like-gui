"""Offline window evaluation uses native IDs and never routes to a keyboard."""
import json
from types import SimpleNamespace

import pytest
import torch

import guipilot.eval_cli as evaluation_cli
from guipilot import eval as evaluation
from guipilot.action_protocol import build_window_action_protocol
from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1
from guipilot.data import session_training
from guipilot.inference import cli as live, inspect_cli
from guipilot.inference.window_action import generate_window_unconstrained
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.recorder.execution_ui import ExecutionLaunchConfig, validate_production_eval_report
from guipilot.sample_contract import current_sample_contract, saved_prediction_window_ms
from guipilot.window_actions import WINDOW_END_ID, WindowEvent, encode_window_actions


class Tokenizer:
    def convert_ids_to_tokens(self, values):
        return [str(v) for v in values]

    def decode(self, values, **kwargs):
        return " ".join(map(str, values))


class Script:
    action_representation = NATIVE_TEXT_V1
    supports_cpu_history_clips = True

    def __init__(self, tokens):
        self.tokens = tokens
        self.calls = []
        self.closed = False

    def __call__(self, **kwargs):
        token = self.tokens[len(self.calls)]
        self.calls.append(kwargs)
        logits = torch.full((1, 1, 248320), -100.0)
        logits[0, 0, token] = 1.
        return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace())


@pytest.fixture
def case(monkeypatch):
    start_state = dict(keys_down=["KEY_A"])
    target = encode_window_actions([WindowEvent(0, "key_up", "A")], window_ms=3000, initial_state=start_state)
    turn = SimpleNamespace(prediction_window_ms=750, window_id="edge-w750-l320-s0-e1-t320000", dt_ms=3000,
                           assistant_prefix_ids=(357, 20), current_input_state=start_state,
                           action_token_ids=target.token_ids[:-1], loss_enabled=True,
                           source_step=3, target_step=None, assistant_intent_text=None, session_id="session")
    sample = SimpleNamespace(turn=turn, target_ids=target.token_ids, action_representation=NATIVE_TEXT_V1,
                             base_context_ids=(1,), history_token_count=2, continuous_segment_id=0,
                             current_image_path="observations/screen.png")
    prompt = (NATIVE_HISTORY_PAD_ID, 3, NATIVE_HISTORY_PAD_ID, 248056, *turn.assistant_prefix_ids)
    full = torch.tensor([[*prompt, *target.token_ids]])
    mask = torch.zeros_like(full, dtype=torch.bool)
    mask[0, 2] = True
    batch = SimpleNamespace(input_ids=full, context_lengths=(len(prompt),), frame_indices=torch.tensor([[0]]),
                            history_memory_mask=mask, mm_token_type_ids=(full == 248056).to(torch.int32),
                            history_clips=torch.zeros((1, 1, 6, 2, 4), dtype=torch.uint8),
                            pixel_values=torch.ones((1, 42)), image_grid_thw=torch.tensor([[1, 2, 2]]),
                            pixel_values_videos=None, video_grid_thw=None)
    for module in (session_training, inspect_cli):
        monkeypatch.setattr(module, "build_session_training_batch", lambda *a, **kw: batch)
    return sample, Script(target.token_ids), prompt


@pytest.mark.parametrize("body, ok", [
    ("<intention>进图</intention>", True),
    ("<intention>进图", False), ("<intention></intention>", False),
    ("<intention>进图<|im_end|></intention>", False),
    ("<intention>进图<intention>再来</intention>", False),
    ("<intention>进图</intention><intention>继续</intention>", False),
    ("进图", False),
])
def test_intention_is_optional_and_must_close_before_the_first_new_pair(case, body, ok):
    from guipilot.inference.window_action import compare_window_prediction
    sample, _, _ = case
    class Bpe(Tokenizer):
        def decode(self, ids, **kwargs):
            return "".join(chr(i-1000) if 1000 < i < 100000 else "!" for i in ids)
    pieces = tuple(ord(ch) + 1000 for ch in body)
    tokens = pieces + sample.target_ids
    def predict(request):
        logits = torch.zeros(WINDOW_END_ID + 1)
        logits[tokens[len(request.prefix_token_ids)]] = 1.
        return logits
    result = generate_window_unconstrained(predict, Bpe(), window_ms=750, initial_state=sample.turn.current_input_state,
                                           assistant_prefix_ids=sample.turn.assistant_prefix_ids)
    assert result["strict_parse_ok"] is ok
    if ok:
        assert result["intention_text"] == "进图"
        assert result["action_token_ids"] == list(sample.turn.action_token_ids)
        assert result["assembled_token_ids"] == [*sample.turn.assistant_prefix_ids, *tokens]
        sample.turn.assistant_intent_text = "进图"
        sample.target_ids = tokens
        comparison = compare_window_prediction(sample, result)
        assert comparison["token_exact_match"] and comparison["control_exact_match"] and comparison["intention_exact_match"]
    else:
        assert not result["action_token_ids"] and not result["parsed_action_steps"]


def test_initial_held_state_is_used_and_only_context_reaches_free_generation(case):
    sample, model, prompt = case
    result = inspect_cli.inspect_session_sample(model, sample, Tokenizer(), device="cpu",
        max_history_prefix_tokens=32768, max_new_tokens=128)
    assert result["strict_parse_ok"] and result["control_exact_match"] and result["token_exact_match"]
    assert result["forced_token_count"] == 0 and not result["vocabulary_whitelist_used"]
    assert result["raw_token_ids"] == list(sample.target_ids)
    assert result["predicted_duration_ms"] == result["target_duration_ms"] == result["recorded_duration_ms"] == 3000
    assert result["parsed_action_steps"][0]["events"][0]["kind"] == "key_up"
    assert model.calls[0]["input_ids"].tolist() == [list(prompt)]
    assert model.calls[0]["history_memory_mask"].tolist() == [[False, False, True, False, False, False]]
    assert result["program_prefix_token_ids"] == [357,20]
    assert result["assembled_token_ids"] == [357,20,*sample.target_ids]
    assert [row["input_ids"].item() for row in model.calls[1:]] == list(sample.target_ids[:-1])
    assert all("pixel_values" not in row and "history_clips" not in row for row in model.calls[1:])


@pytest.mark.parametrize("mode", ["sample", "action", "intention", "empty-intention"])
def test_window_never_accepts_legacy_guidance(case, mode):
    sample, model, _ = case
    with pytest.raises(ValueError, match="free"):
        inspect_cli.inspect_session_sample(model, sample, Tokenizer(), device="cpu",
            max_history_prefix_tokens=32768, max_new_tokens=128, output_mode=mode)
    assert not model.calls


def test_invalid_pairs_missing_end_or_duplicate_key_remain_visible(case):
    sample, _, _ = case
    for tokens in ((42, WINDOW_END_ID), sample.target_ids[:-1], (sample.target_ids[0], WINDOW_END_ID),
                   encode_window_actions([WindowEvent(0, "key_down", "A")], window_ms=750).token_ids):
        def provider(request):
            i = len(request.prefix_token_ids)
            assert request.prefix_token_ids == tuple(tokens[:i]) and request.allowed_token_ids == ()
            logits = torch.zeros(248320)
            logits[tokens[i]] = 10.
            return logits
        result = generate_window_unconstrained(provider, Tokenizer(), window_ms=750,
            initial_state=sample.turn.current_input_state, max_new_tokens=len(tokens))
        assert result["raw_token_ids"] == list(tokens) and result["strict_parse_error"]
        assert not result["strict_parse_ok"] and not result["predicted_controls"]
        assert result["truncated"] == (tokens[-1] != WINDOW_END_ID)


def test_exact_native_stream_distinguished_from_equivalent_hold_and_invalid_plan(case):
    sample, _, _ = case
    shorter = encode_window_actions([WindowEvent(0, "key_up", "A")], window_ms=1000,
                                    initial_state=sample.turn.current_input_state).token_ids
    equivalent = (*shorter[:-1], *encode_window_actions([], window_ms=2000).token_ids)
    for tokens, exact, same in ((sample.target_ids, True, True), (equivalent, False, True),
                                (shorter, False, False), ((WINDOW_END_ID,), False, False),
                                ((42, WINDOW_END_ID), False, False)):
        result = evaluation.evaluate_gui_session_samples(Script(tokens), [sample], tokenizer=Tokenizer())
        row = result.to_json_dict()["samples"][0]
        assert row["token_exact_match"] is exact and row["control_exact_match"] is same
        assert row["predicted_token_ids"] == list(tokens) and "predicted_offsets" not in row
        assert row["window_id"] == sample.turn.window_id


def _model(tmp_path, *, config_contract=True, manifest_contract=True, version=6):
    root = tmp_path / "model"
    root.mkdir()
    metadata = dict(action_representation=NATIVE_TEXT_V1, semantic_action_schema=GuiTokenSchema().to_dict())
    state = {}
    if config_contract:
        metadata["sample_contract"] = dict(current_sample_contract("joint", 750), version=version)
    if manifest_contract:
        state["sample_contract"] = dict(current_sample_contract("joint", 750), version=version)
    (root/"config.json").write_text(json.dumps({"guipilot_training": metadata}), encoding="utf-8")
    (root/"guipilot_production_manifest.json").write_text(json.dumps(dict(
        training_state=state, full_weight_coverage=True)), encoding="utf-8")
    return root


@pytest.mark.parametrize("inspect", [True, False])
@pytest.mark.parametrize("version", [5, 6])
def test_offline_cli_uses_saved_cadence_and_reports_native_ids(tmp_path, monkeypatch, case, inspect, version):
    from guipilot.training import production_checkpoint

    sample, model, _ = case
    module = inspect_cli if inspect else evaluation_cli
    root = _model(tmp_path, version=version)
    source = tmp_path / "session"
    source.mkdir()
    report = tmp_path / "report.json"
    args = ["--model-path", str(root), "--session-dir", str(source), "--output", str(report),
            "--device", "cpu"]
    if inspect:
        args += ["--sample-index", "0"]
    protocol_module = production_checkpoint if inspect else module
    monkeypatch.setattr(protocol_module, "load_checkpoint_action_protocol", lambda *_: build_window_action_protocol(750))
    monkeypatch.setattr(module.GuiVLAModelConfig, "from_model_path", lambda _: SimpleNamespace(
        vision=SimpleNamespace(image_height=2, image_width=4), action_representation=NATIVE_TEXT_V1,
        training_mode="joint"))
    monkeypatch.setattr(module, "load_qwen_tokenizer_for_gui", lambda *a, **kw: Tokenizer())

    def build(*a, config, **kw):
        assert kw["for_inference"] is True
        assert kw["saved_window_version"] == version
        assert config.prediction_window_ms == 750
        assert config.action_protocol == build_window_action_protocol(750).to_dict()
        return [sample]

    monkeypatch.setattr(module, "build_session_training_samples", build)
    monkeypatch.setattr(module, "build_runtime_model", lambda *a, **kw: SimpleNamespace(
        model=model, device="cpu", close=lambda: setattr(model, "closed", True)))
    assert module.main(args) == 0 and model.closed
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["input_protocol"] == "qwen_window_session" and not result["executes_actions"]
    assert result["prediction_window_ms"] == 750
    assert result["token_exact_namespace"] == "qwen_pair_edges_native_bpe"
    assert result["samples"][0]["token_exact_match"] and result["samples"][0]["control_exact_match"]
    if not inspect:
        assert result["sample_contract"] == dict(current_sample_contract("joint", 750), version=version)


@pytest.mark.parametrize("config,manifest", [(True, False), (False, True), (True, True)])
def test_window_model_is_offline_only_even_in_legacy_preview(tmp_path, config, manifest):
    root = _model(tmp_path, config_contract=config, manifest_contract=manifest)
    with pytest.raises(ValueError, match="离线"):
        ExecutionLaunchConfig(root, "test", "system", model="gui-vla").validate()
    args = live.build_arg_parser().parse_args(["--model-path", str(root), "--task", "demo", "--source", "synthetic"])
    with pytest.raises(ValueError, match="离线"):
        live._validate_args(args)


def test_mismatched_width_and_disguised_window_report_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        saved_prediction_window_ms({"guipilot_training": {"sample_contract": current_sample_contract("joint", 500)}},
                                   {"training_state": {"sample_contract": current_sample_contract("joint", 750)}})
    report = tmp_path / "offline.json"
    report.write_text(json.dumps(dict(input_protocol="qwen_session",
                                      sample_contract=current_sample_contract("joint", 500))), encoding="utf-8")
    with pytest.raises(ValueError, match="离线"):
        validate_production_eval_report(report, tmp_path)
    with pytest.raises(RuntimeError, match="offline"):
        live._validate_eval_gate(SimpleNamespace(executor="dry-run", eval_report=report))
