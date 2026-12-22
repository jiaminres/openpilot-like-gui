"""Runtime inherits saved input policy; the domain task stays user supplied."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from guipilot.action_protocol import build_action_protocol
from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
from tests.test_decision_sample_contract import Tokenizer


def config(**kwargs):
    return GuiAgentRuntimeConfig.from_text(tokenizer=Tokenizer(), system_prompt='desktop helper',
        task_text='task A', intention_mode='disabled', **kwargs)


def test_runtime_inherits_saved_protocol_without_changing_domain_text():
    protocol = build_action_protocol()
    model = SimpleNamespace(action_protocol=protocol.to_dict())
    runtime = GuiAgentRuntime(model=model, executor=object(), config=config())
    assert runtime.action_protocol == protocol.to_dict()
    assert runtime.config.system_prompt == 'desktop helper'


def test_legacy_saved_policy_is_not_silently_upgraded():
    runtime = GuiAgentRuntime(model=SimpleNamespace(action_protocol=None), executor=object(), config=config())
    assert runtime.action_protocol is None
    with pytest.raises(ValueError, match='disagrees'):
        GuiAgentRuntime(model=SimpleNamespace(action_protocol=None), executor=object(),
            config=config(action_protocol=build_action_protocol()))


def test_runtime_rejects_different_explicit_protocol_and_counts_saved_system_budget():
    protocol = build_action_protocol()
    other = replace(protocol, text=protocol.text.replace('合法标签族', '允许的标签族'))
    with pytest.raises(ValueError, match='disagrees'):
        GuiAgentRuntime(model=SimpleNamespace(action_protocol=protocol), executor=object(),
            config=config(action_protocol=other))
    runtime = GuiAgentRuntime(model=SimpleNamespace(action_protocol=protocol), executor=object(),
        config=config(max_history_prefix_tokens=64))
    runtime._compact_history_prefix()  # Only the small, actual system message counts.
    excessive = replace(config(max_history_prefix_tokens=64), system_prompt=protocol.text)
    with pytest.raises(ValueError, match='budget'):
        GuiAgentRuntime(model=SimpleNamespace(action_protocol=protocol), executor=object(),
                        config=excessive)._compact_history_prefix()
