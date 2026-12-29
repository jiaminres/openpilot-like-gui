"""Checkpoint cadence follows closed supervised windows, never individual microsteps."""
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_loop as loop
from tests.test_qwen_streaming_loop import environment as _environment_fixture,records
from tests.test_zero_supervision_streaming import FastCycler,configure


@pytest.fixture
def env(monkeypatch):
    return configure(_environment_fixture.__wrapped__(monkeypatch))


def test_streaming_window_events_include_empty_tail_and_ignore_whole_empty_window(env,tmp_path):
    cycler=FastCycler([0]*12,[0,0,2,0,0,0,0,0,2,0,2,0])
    events=[]
    previews=[]
    original=cycler.next_accumulation_window_size
    def preview(*args,**kwargs):
        previews.append(kwargs.get('steps_until_save'))
        return original(*args,**kwargs)
    cycler.next_accumulation_window_size=preview
    path=tmp_path/'metrics.jsonl'
    loop.run_streaming_training_loop(runtime=env.runtime,steps=12,text_pair_cycler=cycler,
        metrics_jsonl_path=path,metrics_step_offset=100,fixed_save_interval_windows=2,
        on_accumulation_window_complete=lambda step,tokens,mass:events.append(('window',step,tokens,mass)),
        on_step_complete=lambda step,closed:events.append(('step',step,closed)))
    assert [event for event in events if event[0]=='window']==[
        ('window',104,2,2.0),('window',108,0,0.0),('window',112,4,4.0)]
    assert all(value is None for value in previews) and env.engine.windows==[0,4,8]
    for step in (104,108,112):
        assert events.index(next(event for event in events if event[:2]==('window',step))) < events.index(('step',step,True))
    rows=records(path)
    assert [row['step'] for row in rows if row['metrics']['periodic_window_checkpoint_due']]==[112]
    assert [row['metrics']['effective_loss_windows_completed'] for row in rows if row['step'] in(104,108,112)]==[1,1,2]
    assert rows[-1]['metrics']['loss_skipped'] is True  # last microbatch is empty, window is not
    assert rows[-1]['metrics']['effective_loss_window_closed'] is True


def run_schedule(env,monkeypatch,tmp_path,counts,interval=2,save=None):
    cycler=FastCycler([0]*len(counts),counts)
    env.runtime.closed=False
    env.runtime.close=lambda:setattr(env.runtime,'closed',True)
    env.runtime.backbone_store=object()
    env.runtime.frozen_passthrough_store=None
    env.runtime.resident_parameter_store=object()
    env.core.QwenLoraResidentTrainingLoopResult=core.QwenLoraResidentTrainingLoopResult
    monkeypatch.setattr(core,'build_qwen_lora_resident_training_runtime',lambda **kwargs:env.runtime)
    saves=[]
    def checkpoint(*args):
        saves.append(args[2])
        if save is not None:
            save(*args)
    core.train_qwen_lora_resident_schedule(model_path='test-source',schedule=env.runtime.schedule,
        total_steps=len(counts),text_pair_cycler=cycler,metrics_jsonl_path=tmp_path/'metrics.jsonl',
        device='cpu',epoch_steps=100,initial_completed_epochs=1,initial_epoch_step=0,
        fixed_save_interval_windows=interval,on_fixed_step_complete=checkpoint)
    return saves


def test_schedule_saves_after_two_loss_windows_not_empty_windows_and_always_final(env,monkeypatch,tmp_path):
    counts=[2,0,0,0]+[0]*4+[2,0,2,0]+[0]*4
    assert run_schedule(env,monkeypatch,tmp_path,counts)==[112,116]
    assert env.runtime.closed and env.optimizer.updates==2
    assert env.engine.windows==[0,4,8,12]


def test_all_empty_run_still_saves_final_model_without_periodic_empty_saves(env,monkeypatch,tmp_path):
    assert run_schedule(env,monkeypatch,tmp_path,[0]*8,interval=1)==[108]
    assert env.optimizer.updates==0 and env.runtime.closed


def test_logical_epoch_stop_finishes_short_window_and_saves_once(env, monkeypatch, tmp_path):
    # The budget is a conservative bound, not a promise to train past the
    # actual last decision of an epoch with a different batch count.
    c = FastCycler([0]*5, [2]*5)
    c.stop_sample_cursor = len(c.samples)
    c.epoch_step_count = 5
    monkeypatch.setattr(FastCycler, "sample_cursor", property(lambda self: self._cursor), raising=False)
    env.runtime.close = lambda: None
    env.runtime.backbone_store = object()
    env.runtime.frozen_passthrough_store = None
    env.runtime.resident_parameter_store = object()
    env.core.QwenLoraResidentTrainingLoopResult = core.QwenLoraResidentTrainingLoopResult
    monkeypatch.setattr(core, "build_qwen_lora_resident_training_runtime", lambda **kw: env.runtime)
    saves = []
    path = tmp_path/"metrics.jsonl"
    result = core.train_qwen_lora_resident_schedule(
        model_path="test-source", schedule=env.runtime.schedule, total_steps=10,
        text_pair_cycler=c, metrics_jsonl_path=path, device="cpu", epoch_steps=5,
        fixed_save_interval_windows=24, on_fixed_step_complete=lambda *args: saves.append(args[:3]))
    assert result.steps == 5 and c.sample_cursor == 10
    assert saves == [(1, 0, 5)]
    assert env.engine.windows == [0, 4] and env.optimizer.updates == 2
    assert records(path)[-1]["metrics"]["target_steps"] == 5


def test_history_only_real_supervised_zero_loss_counts_even_without_trainable_dependency(env,monkeypatch,tmp_path):
    env.runtime.model=SimpleNamespace(config=SimpleNamespace(training_mode='history_only'))
    def loss_without_gradient(**kwargs):
        batch,context=kwargs['batch'],kwargs['streaming_context']
        if context.transaction is not None:
            context.transaction.ready=True
        count=int((batch.labels!=-100).sum())
        return core._QwenTrainStepInternalResult(loss=0.0,unweighted_loss=0.0,
            resident_update_params=0,resident_optimizer_state_tensors=2,resident_optimizer_state_numel=2,
            seq_len=batch.input_ids.shape[1],batch_size=2,supervised_token_count=count,
            history_only_no_visual_dependency=True)
    env.core.qwen_train_step_once=loss_without_gradient
    assert run_schedule(env,monkeypatch,tmp_path,[2,0,0,0]+[0]*4,interval=1)==[104,108]
    assert env.optimizer.updates==0
    rows=records(tmp_path/'metrics.jsonl')
    assert rows[3]['metrics']['effective_loss_window_closed'] and rows[3]['loss']==0


def test_coincident_period_and_final_boundary_save_only_once(env,monkeypatch,tmp_path):
    assert run_schedule(env,monkeypatch,tmp_path,[2,0,0,0],interval=1)==[104]


def test_each_process_starts_effective_window_counter_from_zero_not_source_adam(env,tmp_path):
    env.optimizer.checkpoint_step=279
    for offset in (100,104):
        cycler=FastCycler([0]*4,[2,0,0,0])
        path=tmp_path/f'metrics-{offset}.jsonl'
        loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
            metrics_jsonl_path=path,metrics_step_offset=offset,fixed_save_interval_windows=2)
        rows=records(path)
        assert rows[-1]['metrics']['effective_loss_windows_completed']==1
        assert not rows[-1]['metrics']['periodic_window_checkpoint_due']


def test_failed_periodic_save_does_not_publish_trigger_step(env,monkeypatch,tmp_path):
    def fail(*args):
        raise RuntimeError('save failed')
    with pytest.raises(RuntimeError,match='save failed'):
        run_schedule(env,monkeypatch,tmp_path,[2,0,0,0]+[0]*4,interval=1,save=fail)
    assert env.runtime.closed and [row['step'] for row in records(tmp_path/'metrics.jsonl')]==[101,102,103]


@pytest.mark.parametrize('bad',[-1,True,1.5])
def test_invalid_window_interval_is_rejected_before_any_model_step(env,tmp_path,bad):
    with pytest.raises(ValueError,match='nonnegative integer'):
        loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=FastCycler([0]*4,[0]*4),
            metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_save_interval_windows=bad)


def test_window_cadence_cannot_silently_mix_with_legacy_microstep_interval(env,tmp_path):
    with pytest.raises(ValueError,match='mutually exclusive'):
        loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=FastCycler([0]*4,[0]*4),
            metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_save_interval_windows=2,fixed_step_save_interval_steps=3)
    assert env.engine.windows==[]


def test_natural_compact_boundaries_close_short_windows_without_save_induced_cuts(env,tmp_path):
    cycler=FastCycler([0,0,1,1],[2,0,2,0])
    events=[]
    loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
        metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_save_interval_windows=1,
        on_accumulation_window_complete=lambda step,tokens,mass:events.append((step,tokens,mass)))
    assert events==[(2,2,2.),(4,2,2.)] and env.engine.windows==[0,2]


def test_inverse_weight_mass_event_uses_whole_window_even_when_final_batch_has_zero_mass(env,tmp_path):
    cycler=FastCycler([0]*4,[2,0,0,0])
    cycler.loss_weighting='inverse_frequency'
    cycler.next_accumulation_window_weight_mass=lambda *args,**kwargs:(4,5.0)
    build=cycler.build_batch_for_indices
    def weighted_batch(*args,**kwargs):
        batch=build(*args,**kwargs)
        batch.loss_weights=(batch.labels!=-100).to(dtype=torch.float32)*2.5
        return batch
    cycler.build_batch_for_indices=weighted_batch
    events=[]
    loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
        metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_save_interval_windows=1,
        on_accumulation_window_complete=lambda step,tokens,mass:events.append((step,tokens,mass)))
    assert events==[(4,2,5.)]
    last=records(tmp_path/'metrics.jsonl')[-1]['metrics']
    assert last['supervised_weight_mass']==0 and last['window_weight_mass']==5
    assert last['effective_loss_window_closed']


def test_public_loop_dispatch_forwards_new_interval_and_window_event(monkeypatch,tmp_path):
    calls=[]
    result=object()
    def dispatched(**kwargs):
        calls.append(kwargs)
        return result
    monkeypatch.setattr(loop,'run_streaming_training_loop',dispatched)
    def callback(step,tokens,mass):
        pass
    actual=core.run_qwen_lora_resident_training_loop(runtime=SimpleNamespace(streaming_cache=object()),
        text_pair_cycler=object(),metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_save_interval_windows=3,
        on_accumulation_window_complete=callback)
    assert actual is result and calls[0]['fixed_save_interval_windows']==3
    assert calls[0]['on_accumulation_window_complete'] is callback
