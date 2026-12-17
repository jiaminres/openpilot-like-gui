"""Decision plans preserve trajectories without requiring intermediate images."""
import pytest

from guipilot.actions.decoder import GuiActionDecodeConfig, decode_gui_action_from_provider
from guipilot.models.gui_tokens import GUI_TOKEN_ID_BY_TEXT, QWEN_IM_END_TOKEN_ID
from guipilot.inference.inspect_cli import generate_unconstrained

T = GUI_TOKEN_ID_BY_TEXT
B, E = T['<|gui_action_step_begin|>'], T['<|gui_action_step_end|>']
DT = T['<|gui_dt_050ms|>']


@pytest.mark.parametrize('count', [1, 3])
def test_variable_plan_stops_at_eos_not_at_fixed_cap(count):
    choices = []
    for index in range(count):
        choices.extend([DT, T['<|gui_mode_abs_pointer|>'], T[f'<|gui_abs_x_{100+index:04d}|>'],
                        T['<|gui_abs_y_0100|>'], T['<|gui_key_000|>'], T['<|gui_mb_left|>'], E,
                        B if index < count-1 else QWEN_IM_END_TOKEN_ID])
    requests = []

    def provider(request):
        selected = choices[len(requests)]
        requests.append(request)
        assert selected in request.allowed_token_ids
        return {selected: 10.0}

    result = decode_gui_action_from_provider(provider,
        config=GuiActionDecodeConfig(max_steps=8, stop_at_message_end=True))
    assert len(result.controls) == count
    assert result.token_ids[-1] == QWEN_IM_END_TOKEN_ID
    assert [c.duration_ms for c in result.controls] == [50]*count
    assert all(c.keys_down == ['gui_key_000'] and c.mouse_buttons_down == ['left'] for c in result.controls)
    assert sum(trace.forced for trace in result.traces) == 1


def test_variable_plan_refuses_to_silently_truncate_trajectory():
    choices = iter((DT, E, B))
    with pytest.raises(ValueError, match='exceeded max_steps'):
        decode_gui_action_from_provider(lambda _: {next(choices): 10.0},
            config=GuiActionDecodeConfig(max_steps=1, stop_at_message_end=True))


def test_program_prefix_is_audited_not_reported_as_model_generated():
    from tests.test_offline_generation_inspect import Tokenizer, EOS
    import torch
    outputs = iter((DT, E, EOS))
    prefixes = []

    def provider(request):
        prefixes.append(request.prefix_token_ids)
        assert not request.allowed_token_ids
        logits = torch.full((max(T.values())+1,), -1000.)
        logits[next(outputs)] = 10
        return logits

    result = generate_unconstrained(provider, Tokenizer(), eos_token_ids=(EOS,),
                                   program_prefix_token_ids=(B,))
    assert result['strict_parse_ok']
    assert result['raw_token_ids'] == [DT, E, EOS]
    assert result['assembled_token_ids'] == [B, DT, E, EOS]
    assert result['forced_token_count'] == 1
    assert prefixes == [(B,), (B, DT), (B, DT, E)]


def test_intention_program_supplies_fixed_action_start_but_not_text_or_end():
    from tests.test_offline_generation_inspect import Tokenizer, EOS
    import torch
    ib, ie = T['<intention>'], T['</intention>']
    outputs = iter((42, ie, DT, E, EOS))
    prefixes = []

    def provider(request):
        prefixes.append(request.prefix_token_ids)
        logits = torch.full((max(T.values())+1,), -1000.)
        logits[next(outputs)] = 10
        return logits

    result = generate_unconstrained(provider, Tokenizer(), eos_token_ids=(EOS,),
        program_prefix_token_ids=(ib,), force_action_after_intention=True,
        intention_separator_token_ids=(10,))
    assert result['strict_parse_ok'] and result['intention_text'] == '打开菜单'
    assert result['raw_token_ids'] == [42, ie, DT, E, EOS]
    assert result['assembled_token_ids'] == [ib, 42, ie, 10, B, DT, E, EOS]
    assert result['forced_token_count'] == 3
    assert prefixes[2] == (ib, 42, ie, 10, B)


def test_completed_pair_is_archived_only_after_next_real_observation_and_survives_compact():
    import numpy as np
    from tests.test_executor_plan import FakeClock
    from guipilot.executor.plan import ControlPlanScheduler
    from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
    from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import ScriptedRuntimeModel
    from guipilot.inference.cli import _ScriptedTokenizer
    from guipilot.inference.conversation import system_message_ids, task_message_ids, history_turn_ids
    from guipilot.capture.preprocess import rgb_frames_to_yuv420_history_clips
    tokenizer = _ScriptedTokenizer()
    system, task = 'system ' + 'x'*300, 'task'
    fixed = len(system_message_ids(tokenizer, system)) + len(task_message_ids(tokenizer, task))
    per_turn = len(history_turn_ids(tokenizer, assistant_token_ids=(B, T['<|gui_dt_050ms|>'], E)))
    cap = fixed + per_turn + 1
    assert int(cap*0.3) >= per_turn
    clock = FakeClock()
    runtime = GuiAgentRuntime(
        model=ScriptedRuntimeModel([], adaptive_plan_steps=1), executor=DryRunKeyboardMouseExecutor(),
        scheduler=ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep),
        config=GuiAgentRuntimeConfig.from_text(tokenizer=tokenizer, system_prompt=system, task_text=task,
            max_history_prefix_tokens=cap, decode_config=GuiActionDecodeConfig(max_steps=8, stop_at_message_end=True)))
    first, second, third = [np.full((8,16,3), value, dtype=np.uint8) for value in (0,80,240)]
    runtime.step(first)
    assert not runtime.history_turns  # no result image exists yet
    runtime.step(second)
    clips, indices = runtime.visual_memory.clips_and_frame_indices(pad_to_slots=False)
    assert indices == (0,)
    np.testing.assert_array_equal(clips[0,0].numpy(), rgb_frames_to_yuv420_history_clips((first,))[0])
    runtime.step(third)
    clips, indices = runtime.visual_memory.clips_and_frame_indices(pad_to_slots=False)
    assert indices == (1,)  # only the latest whole entry fits the recent budget
    np.testing.assert_array_equal(clips[0,0].numpy(), rgb_frames_to_yuv420_history_clips((second,))[0])


def test_old_timing_artifact_is_rejected_before_device_or_weight_loading(tmp_path, monkeypatch):
    import json
    from guipilot.inference import runtime_models
    (tmp_path/'guipilot_production_manifest.json').write_text(json.dumps({'training_state': {}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('must reject old timing before any device or weights')
    monkeypatch.setattr(runtime_models, '_resolve_device', forbidden)
    with pytest.raises(ValueError, match='sample_contract'):
        runtime_models.GuiVLARuntimeModel(model_path=tmp_path)


def test_multiple_actions_keep_one_pending_source_index_and_one_source_picture():
    import numpy as np
    from tests.test_executor_plan import FakeClock
    from guipilot.executor.plan import ControlPlanScheduler
    from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
    from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import ScriptedRuntimeModel
    from guipilot.inference.cli import _ScriptedTokenizer
    from guipilot.capture.preprocess import rgb_to_yuv420_6ch
    clock = FakeClock()
    runtime = GuiAgentRuntime(model=ScriptedRuntimeModel([], adaptive_plan_steps=3),
        executor=DryRunKeyboardMouseExecutor(),
        scheduler=ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep),
        config=GuiAgentRuntimeConfig.from_text(tokenizer=_ScriptedTokenizer(), system_prompt='system', task_text='task',
            decode_config=GuiActionDecodeConfig(max_steps=4, stop_at_message_end=True)))
    source = np.full((8,16,3),30,dtype=np.uint8)
    first = runtime.step(source)
    assert len(first.action_result.controls) == 3
    assert not runtime.history_turns and runtime._pending_transition[2] == 0
    source[:] = 250  # pending owns a source copy
    runtime.step(np.full_like(source,80))
    clips, indices = runtime.visual_memory.clips_and_frame_indices(pad_to_slots=False)
    assert indices == (0,) and len(runtime.history_turns) == 1
    np.testing.assert_array_equal(clips[0,0].numpy(), rgb_to_yuv420_6ch(np.full_like(source,30)))


@pytest.mark.parametrize('focus_failure', [False, True])
def test_stop_or_focus_failure_during_decode_prevents_next_model_call_and_releases(focus_failure):
    import threading
    import numpy as np
    from tests.test_executor_plan import FakeClock
    from guipilot.executor.plan import ControlPlanScheduler
    from guipilot.actions.control import GuiControl
    from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
    from guipilot.inference.runtime import GuiAgentRuntime, GuiAgentRuntimeConfig
    from guipilot.inference.runtime_models import ScriptedRuntimeModel
    from guipilot.inference.cli import _ScriptedTokenizer
    cancel = threading.Event()
    failed = [False]
    closed = []

    class Watchdog:
        def start(self): pass
        def close(self): closed.append(True)
        def raise_if_failed(self):
            if failed[0]:
                raise RuntimeError('target focus lost')

    class Executor(DryRunKeyboardMouseExecutor):
        def create_window_watchdog(self, event): return Watchdog()

    class Model(ScriptedRuntimeModel):
        def __call__(self, **kwargs):
            result = super().__call__(**kwargs)
            if focus_failure:
                failed[0] = True
            else:
                cancel.set()
            return result

    model = Model([], adaptive_plan_steps=1)
    executor = Executor()
    executor.execute(GuiControl(keys_down=['gui_key_000']))
    clock = FakeClock()
    runtime = GuiAgentRuntime(model=model, executor=executor,
        scheduler=ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep),
        config=GuiAgentRuntimeConfig.from_text(tokenizer=_ScriptedTokenizer(), system_prompt='system', task_text='task',
            decode_config=GuiActionDecodeConfig(max_steps=64, stop_at_message_end=True)))
    with pytest.raises(RuntimeError, match='focus lost|cancelled'):
        runtime.step(np.zeros((8,16,3),dtype=np.uint8), cancel_event=cancel)
    assert model.call_count == 1
    assert not executor.keys_down
    assert closed == [True]
    assert runtime._pending_transition is None


def test_cli_rejects_masked_auto_route_before_loading_any_weights(tmp_path, monkeypatch):
    import json
    from guipilot.inference import cli
    (tmp_path/'guipilot_production_manifest.json').write_text(json.dumps(
        {'training_state': {'train_start_tokens': False}}))
    def forbidden(*args, **kwargs):
        raise AssertionError('bad route must be rejected before model loading')
    monkeypatch.setattr(cli, 'build_runtime_model', forbidden)
    with pytest.raises(ValueError, match='did not train start tokens'):
        cli.main(['--model', 'gui-vla', '--model-path', str(tmp_path), '--source', 'synthetic',
                  '--task', 'test', '--device', 'cpu', '--intention-mode', 'optional'])
