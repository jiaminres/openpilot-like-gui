"""CPU evaluation contracts using real canonical recordings and batch building."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from guipilot.actions import GuiActionTokenController
from guipilot.capture import GuiInputSnapshot, recording_output_lock, RecordingDirectoryLockedError
from guipilot.data.session_training import (
    SessionTrainingBuildConfig, build_session_training_samples, build_session_training_batch,
)
from guipilot.deployment import EvalReportGateConfig, validate_eval_report_payload
import guipilot.eval as evaluation
import guipilot.eval_cli as cli
from guipilot.inference.conversation import message_start_ids
from guipilot.inference.runtime_models import RuntimeModelHandle, ScriptedRuntimeModel
from guipilot.models.gui_tokens import INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID
from tests.canonical_recording_helpers import EventfulTestSessionWriter


class Tokenizer:
    def encode(self, value, add_special_tokens=False):
        return [1000+ord(char) for char in value]


class SpyModel:
    def __init__(self):
        self.inner = ScriptedRuntimeModel([4, 4373, 5]*100, adaptive_plan_steps=1)
        self.seen = []
        self.closed = False

    @property
    def call_count(self):
        return self.inner.call_count

    def __call__(self, **kwargs):
        self.seen.append({
            'ids': tuple(kwargs['input_ids'][0].tolist()),
            'native': kwargs.get('pixel_values') is not None,
            'grid': kwargs.get('image_grid_thw'),
            'mm_shape': tuple(kwargs['mm_token_type_ids'].shape),
            'history': kwargs.get('history_clips'),
        })
        return self.inner(**kwargs)

    def close(self):
        self.closed = True


def fixture(tmp_path, *, excluded=(), build_samples=True):
    source = tmp_path/'session'
    frame = np.zeros((64, 128, 3), dtype=np.uint8)
    with EventfulTestSessionWriter(source, system_prompt='evaluation system', overwrite=True) as writer:
        for index, keys in enumerate(((), ('KEY_A',), (), ('KEY_B',))):
            writer.write_step(frame+index, timestamp_ms=index*130,
                              input_snapshot=GuiInputSnapshot(index*.13, 0, 0, keys_down=keys))
    metadata = json.loads((source/'session.json').read_text(encoding='utf-8'))
    metadata['frame_intent_overrides'] = {
        str(index): {'mode': 'text', 'text': f'CURRENT_TARGET_INTENTION_{index}'} for index in range(3)
    }
    metadata['frame_training_overrides'] = {str(index): {'mode': 'exclude'} for index in excluded}
    (source/'session.json').write_text(json.dumps(metadata), encoding='utf-8')
    model = tmp_path/'model'
    model.mkdir()
    config = {'model_type': 'qwen3_5',
              'text_config': {'hidden_size': 16, 'num_hidden_layers': 1, 'vocab_size': 248320,
                              'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 4,
                              'layer_types': ['full_attention'], 'intermediate_size': 32},
              'vision_config': {'out_hidden_size': 16},
              'guipilot_training': {'gui_config': {'vision': {'image_height': 4, 'image_width': 8}}}}
    (model/'config.json').write_text(json.dumps(config), encoding='utf-8')
    tokenizer = Tokenizer()
    samples = (build_session_training_samples((source,), tokenizer=tokenizer,
        config=SessionTrainingBuildConfig(training_mode="joint", max_history_prefix_tokens=2048, history_frame_height=8, history_frame_width=16))
        if build_samples else ())
    return source, model, tokenizer, samples


def has_sequence(haystack, needle):
    return any(tuple(haystack[start:start+len(needle)]) == tuple(needle)
               for start in range(len(haystack)-len(needle)+1))


def test_session_eval_uses_real_context_visual_tensors_without_current_target_leak(tmp_path, monkeypatch):
    _, _, tokenizer, samples = fixture(tmp_path)
    calls = []
    def generate(model, prompt, **kwargs):
        sample = samples[len(calls)]
        batch = build_session_training_batch((sample,), max_context_tokens=2048,
            shared_prefix_token_count=0, shared_prefix_history_count=0,
            continuous_segment_id=sample.continuous_segment_id)
        length = batch.context_lengths[0]
        assert prompt.token_ids == tuple(batch.input_ids[0, :length].tolist())
        assert prompt.token_ids[-len(message_start_ids(tokenizer, 'assistant')):] == message_start_ids(tokenizer, 'assistant')
        assert kwargs['model_kwargs']['pixel_values'].ndim == 2
        assert kwargs['model_kwargs']['image_grid_thw'].shape == (1, 3)
        assert kwargs['mm_token_type_ids'].shape == (1, length)
        assert not has_sequence(prompt.token_ids, tokenizer.encode(sample.turn.assistant_intent_text))
        if calls:
            assert kwargs['history_clips'].shape == (1, len(calls), 6, 4, 8)
            assert prompt.visual_memory_count == len(calls)
            assert has_sequence(prompt.token_ids, tokenizer.encode(samples[0].turn.assistant_intent_text))
        else:
            assert kwargs['history_clips'] is None
        calls.append(prompt)
        target = sample.turn.action_token_ids
        controls = GuiActionTokenController().plan_tokens(target).controls
        # An ordinary generated intention is not part of action agreement.
        return SimpleNamespace(token_ids=(INTENTION_BEGIN_TOKEN_ID, 42, INTENTION_END_TOKEN_ID, *target), controls=controls)
    monkeypatch.setattr(evaluation, 'generate_gui_action_from_prompt', generate)
    report = evaluation.evaluate_gui_session_samples(object(), samples, tokenizer=tokenizer, max_context_tokens=2048)
    assert len(calls) == 3
    assert report.token_exact_count == report.control_exact_count == 3
    assert report.results[0].target_offsets == report.results[0].predicted_offsets


def test_session_eval_runs_real_generation_with_scripted_logits_and_native_history(tmp_path):
    _, _, tokenizer, samples = fixture(tmp_path)
    model = SpyModel()
    report = evaluation.evaluate_gui_session_samples(model, samples[:2], tokenizer=tokenizer, max_context_tokens=2048)
    assert report.sample_count == 2
    assert model.call_count == 6
    assert all(call['native'] for call in model.seen)
    assert model.seen[0]['history'] is None
    assert model.seen[3]['history'].shape == (1, 1, 6, 4, 8)
    for call in model.seen:
        assert call['mm_shape'] == (1, len(call['ids']))


def test_excluded_samples_are_not_scored_but_recorded_history_remains(tmp_path, monkeypatch):
    _, _, tokenizer, samples = fixture(tmp_path, excluded=(1,))
    included = [sample for sample in samples if sample.turn.loss_enabled]
    calls = []
    def generate(model, prompt, **kwargs):
        target = included[len(calls)].turn.action_token_ids
        calls.append(prompt)
        return SimpleNamespace(token_ids=target, controls=GuiActionTokenController().plan_tokens(target).controls)
    monkeypatch.setattr(evaluation, 'generate_gui_action_from_prompt', generate)
    report = evaluation.evaluate_gui_session_samples(object(), samples, tokenizer=tokenizer, max_context_tokens=2048)
    assert report.sample_count == 2
    assert [item.line_number for item in report.results] == [1, 3]
    assert calls[1].visual_memory_count == 2


def test_all_excluded_session_eval_never_calls_the_model(tmp_path):
    source, _, tokenizer, samples = fixture(tmp_path, excluded=(0, 1, 2), build_samples=False)
    with pytest.raises(ValueError, match='no effective decision samples'):
        build_session_training_samples((source,), tokenizer=tokenizer)
    model = SpyModel()
    with pytest.raises(ValueError, match='included supervision'):
        evaluation.evaluate_gui_session_samples(model, samples, tokenizer=tokenizer, max_context_tokens=2048)
    assert model.call_count == 0


def cli_args(source, model, output):
    return ['--model-path', str(model), '--session-dir', str(source), '--output', str(output),
            '--model', 'gui-vla', '--device', 'cpu', '--limit', '2', '--max-history-prefix-tokens', '2048']


def test_cli_report_is_bound_to_model_and_teacher_forced_protocol_and_closes(tmp_path, monkeypatch):
    source, model, tokenizer, _ = fixture(tmp_path)
    lock_checks = []
    def require_source_lock(stage):
        with pytest.raises(RecordingDirectoryLockedError):
            with recording_output_lock(source):
                raise AssertionError('evaluation must hold source through model shutdown')
        lock_checks.append(stage)
    class LockedSpy(SpyModel):
        def __call__(self, **kwargs):
            require_source_lock('forward')
            return super().__call__(**kwargs)
        def close(self):
            require_source_lock('close')
            super().close()
    spy = LockedSpy()
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda path: tokenizer)
    monkeypatch.setattr(cli, 'build_runtime_model', lambda *args, **kwargs: RuntimeModelHandle('gui-vla', spy, 'cpu'))
    output = tmp_path/'report.json'
    assert cli.main(cli_args(source, model, output)) == 0
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert spy.closed
    assert lock_checks[-1] == 'close'
    assert lock_checks.count('forward') == spy.call_count
    with recording_output_lock(source):
        pass  # The source becomes available again after evaluation is closed.
    assert payload['checkpoint'] == str(model.resolve())
    assert payload['input_protocol'] == 'qwen_session'
    assert payload['evaluation_mode'] == 'offline_teacher_forced'
    assert payload['environment_feedback'] is False
    assert payload['decode_config']['max_steps'] == 64
    assert payload['decode_config']['stop_at_message_end'] is True
    assert payload['sample_count'] == 2
    assert payload['action_protocol'] is None
    gate = validate_eval_report_payload(payload, config=EvalReportGateConfig(
        expected_model='gui-vla', expected_checkpoint=model, expected_input_protocol='qwen_session',
        min_control_exact_accuracy=0.0))
    assert gate.passed


def test_cli_restores_saved_protocol_for_real_samples_and_report_without_rebuilding(tmp_path, monkeypatch):
    from guipilot.action_protocol import build_action_protocol
    protocol = build_action_protocol()
    source, model, tokenizer, _ = fixture(tmp_path)
    metadata = json.loads((model / 'config.json').read_text(encoding='utf-8'))
    metadata['guipilot_training']['action_protocol'] = protocol.to_dict()
    (model / 'config.json').write_text(json.dumps(metadata), encoding='utf-8')
    source_before = (source / 'session.json').read_bytes()
    spy = SpyModel()
    spy.action_protocol = protocol.to_dict()
    reader = []
    def saved(path):
        reader.append(path)
        return protocol
    monkeypatch.setattr(cli, 'load_checkpoint_action_protocol', saved)
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda path: tokenizer)
    monkeypatch.setattr(cli, 'build_runtime_model', lambda *a, **k: RuntimeModelHandle('gui-vla', spy, 'cpu'))
    import guipilot.action_protocol as protocol_module
    monkeypatch.setattr(protocol_module, 'build_action_protocol',
                        lambda **kw: (_ for _ in ()).throw(AssertionError('must restore saved text')))
    output = tmp_path / 'shared-protocol-report.json'
    args = cli_args(source, model, output)
    args[args.index('--max-history-prefix-tokens')+1] = '8192'
    assert cli.main(args) == 0
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert reader == [model.resolve()]
    assert payload['action_protocol'] == protocol.to_dict()
    system = tokenizer.encode('evaluation system')
    assert all(not has_sequence(row['ids'], tokenizer.encode(protocol.text)) for row in spy.seen)
    assert all(has_sequence(row['ids'], system) for row in spy.seen)
    assert all(not has_sequence(row['ids'], tokenizer.encode('CURRENT_TARGET_INTENTION_0'))
               for row in spy.seen[:3])
    assert source_before == (source / 'session.json').read_bytes()
    assert spy.closed


def test_cli_bad_saved_protocol_is_rejected_before_tokenizer_or_model(tmp_path, monkeypatch):
    source, model, _, _ = fixture(tmp_path)
    metadata = json.loads((model / 'config.json').read_text(encoding='utf-8'))
    metadata['guipilot_training']['action_protocol'] = {'bad': 'receipt'}
    (model / 'config.json').write_text(json.dumps(metadata), encoding='utf-8')
    def reject(_path):
        raise ValueError('invalid saved protocol')
    def forbidden(*args, **kwargs):
        raise AssertionError('bad protocol must fail before model/tokenizer')
    monkeypatch.setattr(cli, 'load_checkpoint_action_protocol', reject)
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', forbidden)
    monkeypatch.setattr(cli, 'build_runtime_model', forbidden)
    with pytest.raises(ValueError, match='saved protocol'):
        cli.main(cli_args(source, model, tmp_path / 'report.json'))


def test_cli_closes_model_when_evaluation_fails_without_publishing_report(tmp_path, monkeypatch):
    source, model, tokenizer, _ = fixture(tmp_path)
    spy = SpyModel()
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda path: tokenizer)
    monkeypatch.setattr(cli, 'build_runtime_model', lambda *args, **kwargs: RuntimeModelHandle('gui-vla', spy, 'cpu'))
    def fail(*args, **kwargs):
        raise RuntimeError('model failed')
    monkeypatch.setattr(cli, 'evaluate_gui_session_samples', fail)
    output = tmp_path/'report.json'
    with pytest.raises(RuntimeError, match='model failed'):
        cli.main(cli_args(source, model, output))
    assert spy.closed
    assert not output.exists()


def test_cli_rejects_unfinished_download_before_tokenizer_or_model(tmp_path, monkeypatch):
    source, model, _, _ = fixture(tmp_path)
    (model/'guipilot_download_receipt.json').write_text(json.dumps({'status': 'downloading'}))
    def forbidden(*args, **kwargs):
        raise AssertionError('must reject before loading')
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', forbidden)
    monkeypatch.setattr(cli, 'build_runtime_model', forbidden)
    with pytest.raises(SystemExit):
        cli.main(cli_args(source, model, tmp_path/'report.json'))


@pytest.mark.parametrize('destination', ('model', 'source'))
def test_cli_never_writes_report_into_model_or_recording(tmp_path, monkeypatch, destination):
    source, model, _, _ = fixture(tmp_path)
    output = (model if destination == 'model' else source)/'report.json'
    with pytest.raises(SystemExit):
        cli.main(cli_args(source, model, output))
    assert not output.exists()


def test_cli_validates_broken_recording_before_loading_model(tmp_path, monkeypatch):
    source, model, tokenizer, _ = fixture(tmp_path)
    (source/'session.json').write_text('{}')
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda path: tokenizer)
    def forbidden(*args, **kwargs):
        raise AssertionError('bad recording must fail before model allocation')
    monkeypatch.setattr(cli, 'build_runtime_model', forbidden)
    with pytest.raises(ValueError):
        cli.main(cli_args(source, model, tmp_path/'report.json'))


def test_cli_rejects_all_excluded_limit_before_loading_model(tmp_path, monkeypatch):
    source, model, tokenizer, _ = fixture(tmp_path, excluded=(0, 1, 2), build_samples=False)
    monkeypatch.setattr(cli, 'load_qwen_tokenizer_for_gui', lambda path: tokenizer)
    def forbidden(*args, **kwargs):
        raise AssertionError('no included supervision must fail before model allocation')
    monkeypatch.setattr(cli, 'build_runtime_model', forbidden)
    with pytest.raises((ValueError, SystemExit), match='included|监督|exclude|effective decision'):
        cli.main(cli_args(source, model, tmp_path/'report.json'))
