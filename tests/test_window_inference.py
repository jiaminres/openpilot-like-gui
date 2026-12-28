"""Window checkpoints launch directly through the mission loop, never as legacy tags."""
import json

import pytest

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.inference import cli as live
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.recorder.execution_ui import ExecutionLaunchConfig, execution_command
from guipilot.sample_contract import current_sample_contract, saved_prediction_window_ms
from guipilot.window_actions import WINDOW_END_ID, WindowActionDecoder, WindowEvent, WindowReplyDecoder, encode_window_actions


@pytest.mark.parametrize("body, ok", [
    ("进图\n", True), ("<think>门已开启</think> 进图\n", True),
    ("<think>进图", False), ("<think></think> 进图\n", False),
    ("<think>进图<|im_end|></think> 进图\n", False),
    ("<think>进图<think>再来</think> 进图\n", False),
    ("<think>进图</think><think>继续</think> 进图\n", False),
    ("<think>进图</think>\n", True),
    ("<think>进图</think>", False),
    ("<think>进图</think>\n\n", False),
    ("<think></think>\n", False),
    ("<intention>进图</intention>\n", False),
    ("进图", False),
    ("示例：\n", False), ("是否继续？\n", False),
])
def test_intention_is_optional_and_must_close_before_the_first_new_pair(body, ok):
    class Bpe:
        def encode(self, text, **kwargs):
            return [ord(ch)+1000 for ch in text]
        def decode(self, ids, **kwargs):
            return "".join(chr(i-1000) if 1000 < i < 100000 else "!" for i in ids)

    held = {"keys_down": ["KEY_A"]}
    reply = WindowReplyDecoder(Bpe(), initial_state=held)
    actions = encode_window_actions([WindowEvent(0, "key_up", "A")], window_ms=3000, initial_state=held)
    tokens = tuple(ord(ch) + 1000 for ch in body) + actions.token_ids

    def decode():
        for token in tokens:
            reply.feed(token)
        return reply.finish()

    if ok:
        assert decode() == actions.groups
        if body.endswith("</think>\n"):
            assert reply.intention_text is None and not reply.intention_ids
        else:
            assert reply.intention_text == "进图"
    else:
        with pytest.raises(ValueError):
            decode()


@pytest.mark.parametrize("public", [True, False])
def test_native_think_with_full_action_copy_only_decodes_the_public_line_once(public):
    from guipilot.subtask_text import THINK_OPEN_ID, THINK_CLOSE_ID
    class Codes:
        calls = 0
        def decode(self, ids, **kwargs):
            self.calls += 1
            return "".join({THINK_OPEN_ID:"<think>", THINK_CLOSE_ID:"</think>",
                            96:"练习\n本组完整操作：", 357:" A", 20:"5",
                            97:" 按键\n" if public else "\n"}[i] for i in ids)
        def encode(self, text, **kwargs):
            assert text == "按键\n"
            return [123]
    tokenizer = Codes()
    decoder = WindowReplyDecoder(tokenizer)
    for token in (THINK_OPEN_ID, 96, 357, 20, THINK_CLOSE_ID, 97):
        assert decoder.feed(token) is None
    assert not decoder.in_actions and tokenizer.calls == 0
    assert decoder.feed(357) is None
    assert decoder.feed(20).duration_ms == 125
    decoder.feed(WINDOW_END_ID)
    assert len(decoder.finish()) == tokenizer.calls == 1
    assert decoder.intention_ids == ((123,) if public else ())
    assert decoder.intention_text == ("按键" if public else None)
    with pytest.raises(ValueError):
        WindowReplyDecoder(tokenizer, allow_thinking=False).feed(THINK_OPEN_ID)


@pytest.mark.parametrize("invalid", [(42, WINDOW_END_ID), (357,), (357, WINDOW_END_ID), (357, 20, WINDOW_END_ID)])
def test_incomplete_or_duplicate_key_is_rejected_while_held(invalid):
    decoder = WindowActionDecoder(initial_state={"keys_down": ["KEY_A"]})
    with pytest.raises(ValueError):
        for token in invalid:
            decoder.feed(token)
        decoder.finish()


def _model(tmp_path, *, config_contract=True, manifest_contract=True, version=6):
    root = tmp_path / "model"
    root.mkdir()
    metadata = dict(action_representation=NATIVE_TEXT_V1, semantic_action_schema=GuiTokenSchema().to_dict())
    state = dict(action_representation=NATIVE_TEXT_V1)
    if config_contract:
        metadata["sample_contract"] = dict(current_sample_contract("joint", 750), version=version)
    if manifest_contract:
        state["sample_contract"] = dict(current_sample_contract("joint", 750), version=version)
    (root/"config.json").write_text(json.dumps({"guipilot_training": metadata}), encoding="utf-8")
    (root/"guipilot_production_manifest.json").write_text(json.dumps(dict(
        training_state=state, full_weight_coverage=True)), encoding="utf-8")
    return root


@pytest.mark.parametrize("version", [5, 6, 7])
def test_saved_window_model_goes_from_workbench_to_mission_without_a_report(tmp_path, monkeypatch, version):
    from guipilot.training import production_checkpoint

    model = _model(tmp_path, version=version)
    monkeypatch.setattr(production_checkpoint, "load_checkpoint_action_protocol",
                        lambda path: pytest.fail("execution must not read the saved action protocol"))
    launch = ExecutionLaunchConfig(model, "继续主线", "系统原文", executor="native", mission=True,
                                   target_hwnd=123, allow_real_input=True,
                                   arming_phrase=live.REAL_INPUT_ARMING_PHRASE)
    command = execution_command(launch, control_file=tmp_path/"control.json", generation="one")
    args = live.build_arg_parser().parse_args(command[command.index("guipilot.inference.cli")+1:])
    live._validate_args(args)
    assert args.mission_metadata["sample_contract"] == dict(current_sample_contract("joint", 750), version=version)
    assert args.task == "继续主线" and args.system_prompt == "系统原文"
    assert not any("report" in arg or "accuracy" in arg for arg in command if arg.startswith("--"))
    config = json.loads((model/"config.json").read_text(encoding="utf-8"))
    training = config["guipilot_training"]
    training.pop("semantic_action_schema")
    training["action_protocol"] = {"text": "旧的描述", "checksum": "obsolete"}
    training["sample_contract"]["compact_policy"] = "older_setting"
    (model/"config.json").write_text(json.dumps(config), encoding="utf-8")
    live._validate_args(args)
    assert live.load_runtime_token_schema(model) == GuiTokenSchema()
    assert args.mission_metadata["sample_contract"]["prediction_window_ms"] == 750


@pytest.mark.parametrize("config,manifest", [(True, False), (False, True), (True, True)])
def test_window_model_is_rejected_by_legacy_loop(tmp_path, config, manifest):
    root = _model(tmp_path, config_contract=config, manifest_contract=manifest)
    with pytest.raises(ValueError, match="--mission"):
        ExecutionLaunchConfig(root, "test", "system", executor="native", target_hwnd=1, allow_real_input=True,
                              arming_phrase=live.REAL_INPUT_ARMING_PHRASE).validate()
    args = live.build_arg_parser().parse_args([
        "--model-path", str(root), "--task", "test", "--executor", "native", "--target-hwnd", "1",
        "--left", "0", "--top", "0", "--capture-width", "16", "--capture-height", "8",
        "--allow-real-input", "--real-input-arming-phrase", live.REAL_INPUT_ARMING_PHRASE])
    with pytest.raises(ValueError, match="--mission"):
        live._validate_args(args)


def test_mismatched_width_is_rejected():
    with pytest.raises(ValueError, match="disagree"):
        saved_prediction_window_ms({"guipilot_training": {"sample_contract": current_sample_contract("joint", 500)}},
                                   {"training_state": {"sample_contract": current_sample_contract("joint", 750)}})
