"""Inference uses the supplied prompt, independent of frozen training receipts."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from guipilot.action_protocol import build_action_protocol
from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
from tests.test_decision_sample_contract import Tokenizer


def config(**kwargs):
    return GuiAgentRuntimeConfig.from_text(tokenizer=Tokenizer(), system_prompt='desktop helper',
        task_text='task A', intention_mode='disabled', **kwargs)


@pytest.mark.parametrize("saved", [None, {"text":"旧协议","checksum":"stale"}])
def test_inference_does_not_require_or_revalidate_saved_protocol(saved):
    runtime = GuiAgentRuntime(model=SimpleNamespace(action_protocol=saved), executor=object(),
                              config=config(action_protocol=build_action_protocol()))
    assert runtime.config.system_prompt == 'desktop helper'


def test_runtime_ignores_different_explicit_protocol_and_counts_real_system_budget():
    protocol = build_action_protocol()
    other = replace(protocol, text=protocol.text.replace('合法标签族', '允许的标签族'))
    runtime = GuiAgentRuntime(model=SimpleNamespace(action_protocol=protocol), executor=object(),
        config=config(action_protocol=other,max_history_prefix_tokens=64))
    runtime._compact_history_prefix()  # Only the small, actual system message counts.
    excessive = replace(config(max_history_prefix_tokens=64), system_prompt=protocol.text)
    with pytest.raises(ValueError, match='budget'):
        GuiAgentRuntime(model=SimpleNamespace(action_protocol=protocol), executor=object(),
                        config=excessive)._compact_history_prefix()


def test_inference_discovery_skips_protocol_not_missing_weights(tmp_path):
    import json
    from guipilot.training import production_checkpoint as pc
    from tests.test_sample_progress import _artifact

    first = _artifact(tmp_path, 1, {"optimizer_step":1, "current_epoch_step":1})
    second = _artifact(tmp_path, 2, {"optimizer_step":2, "current_epoch_step":2})
    raw = json.loads(second.manifest_path.read_text(encoding="utf-8"))
    raw["training_state"]["action_protocol"] = {"text":"保存时的旧描述","checksum":"obsolete"}
    second.manifest_path.write_text(json.dumps(raw),encoding="utf-8")
    assert pc.load_inference_checkpoint(second.artifact_dir).verified
    assert pc.find_latest_inference_checkpoint(tmp_path).artifact_dir == second.artifact_dir
    with pytest.raises(ValueError,match="action protocol"):
        pc.load_production_checkpoint_manifest(second.artifact_dir)
    assert pc.find_latest_verified_production_checkpoint(tmp_path).artifact_dir == first.artifact_dir
    raw["weight_files"].append("missing.safetensors")
    second.manifest_path.write_text(json.dumps(raw),encoding="utf-8")
    with pytest.raises(ValueError, match="权重分片"):
        pc.load_inference_checkpoint(second.artifact_dir)
    assert pc.find_latest_inference_checkpoint(tmp_path).artifact_dir == first.artifact_dir
