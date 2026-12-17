"""Metadata-only empty windows and causal pure-history mixed-window steps."""
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_loop as loop
from tests.test_qwen_streaming_loop import Cycler, environment as _environment_fixture, records


@pytest.fixture
def environment(monkeypatch):
    return _environment_fixture.__wrapped__(monkeypatch)


class FastCycler(Cycler):
    def __init__(self,segments,counts):
        super().__init__(segments,counts)
        self.history_calls=[]

    def next_streaming_batch_metadata(self):
        cursor,indices=self.next_batch_indices()
        item=indices[0]//2
        local=item
        while local>0 and self.segments[local-1]==self.segments[local]:
            local-=1
        position=item-local
        prefix=10+2*position
        return SimpleNamespace(raw_cursor=cursor,indices=indices,
            segment_id=self._runtime_segment_id(cursor,indices[0]),
            shared_prefix_token_count=prefix,shared_prefix_history_count=position,
            selected_safe_total_tokens=prefix+2,selected_safe_history_count=position+1,
            selected_safe_sample_index=1,logical_lengths=(prefix+8,prefix+8),
            prefix_lengths=(prefix,prefix+2),history_lengths=(position,position+1),
            supervised_count=self.counts[item],supervised_weight_mass=float(self.counts[item]))

    def build_unsupervised_streaming_history(self,metadata,*,loaded_prefix_token_count=None,
            loaded_history_start=None,loaded_segment_id=None):
        assert metadata.supervised_count==0 and metadata.raw_cursor==self._cursor
        self.history_calls.append(metadata.indices[0]//2)
        root=None
        start=loaded_prefix_token_count
        if start is None:
            start=metadata.shared_prefix_token_count
            root=SimpleNamespace(input_ids=torch.ones((1,start),dtype=torch.long))
        elif loaded_segment_id!=metadata.segment_id:
            raise RuntimeError('crossed segment')
        delta=SimpleNamespace(input_ids=torch.ones((1,metadata.selected_safe_total_tokens-start),dtype=torch.long))
        return root,delta

    def build_batch_for_indices(self,indices,**kwargs):
        if self.counts[indices[0]//2]==0:
            pytest.fail('empty microbatch must not allocate/load a private native image batch')
        return super().build_batch_for_indices(indices,**kwargs)


class Optimizer:
    persistent_gradients=False
    state_tensor_count=2
    state_numel=2

    def __init__(self):
        self.parameter=torch.nn.Parameter(torch.tensor(0.0,dtype=torch.float64))
        self.param_groups=[dict(params=[self.parameter])]
        self.last_update=SimpleNamespace(updated_params=0)
        self.checkpoint_step=self.updates=self.zero_calls=0
        self.fail=False

    def zero_grad(self,set_to_none=True):
        self.zero_calls+=1
        self.parameter.grad=None

    def step(self,**kwargs):
        if self.fail:
            raise RuntimeError('optimizer failed')
        with torch.no_grad():
            self.parameter.add_(self.parameter.grad,alpha=-.1)
        self.checkpoint_step+=1
        self.updates+=1
        self.last_update=SimpleNamespace(updated_params=1)


def configure(env):
    optimizer=Optimizer()
    env.runtime.resident_optimizer=optimizer
    env.runtime.backbone_resident_manager=SimpleNamespace(reset_execution_state=lambda:None)
    env.optimizer=optimizer
    original_begin=env.engine.begin_window
    def begin(version):
        original_begin(version)
        env.engine.parameter_version=version
    env.engine.begin_window=begin
    def append(batch,identity):
        parent=env.engine.base
        tx=env.engine.bank.begin(identity,parent)
        try:
            tx.ready=True
            tx.publish()
        except BaseException:
            tx.rollback()
            raise
        env.engine.transitions[identity]=(parent,batch)
        env.engine.base=identity
        env.engine.events.append(('append_history',identity.token_count))
    env.engine.append_history=append
    def train(**kwargs):
        batch,context=kwargs['batch'],kwargs['streaming_context']
        count=int((batch.labels!=-100).sum())
        assert count>0
        env.calls.append(batch.item)
        env.engine.events.append(('private_prediction',batch.item))
        if kwargs['reset_resident_gradients']:
            optimizer.zero_grad()
        gradient=optimizer.parameter.new_tensor(count/kwargs['gradient_accumulation_supervised_tokens'])
        optimizer.parameter.grad=gradient if optimizer.parameter.grad is None else optimizer.parameter.grad+gradient
        if context.transaction is not None:
            context.transaction.ready=True
        update=core.finalize_qwen_resident_window(model=env.runtime.model,resident_optimizer=optimizer,
            profiler=kwargs['profiler'],apply_resident_optimizer=kwargs['apply_resident_optimizer'],
            accumulation_supervised_tokens=kwargs['gradient_accumulation_supervised_tokens'],
            before_resident_optimizer_step=kwargs['before_resident_optimizer_step'])
        return core._QwenTrainStepInternalResult(loss=1.25,**update,seq_len=batch.input_ids.shape[1],batch_size=2,
            resident_optimizer_state_tensors=2,resident_optimizer_state_numel=2,supervised_token_count=count,
            unweighted_loss=1.25)
    env.core.qwen_train_step_once=train
    env.core.qwen_skip_unsupervised_step=core.qwen_skip_unsupervised_step
    return env


@pytest.mark.parametrize('counts',[(0,2,0,2),(2,0,2,0),(0,2,0,0)])
def test_mixed_empty_batches_append_history_at_original_time_and_final_empty_still_updates(environment,tmp_path,counts):
    env=configure(environment)
    cycler=FastCycler([0]*4,counts)
    path=tmp_path/'metrics.jsonl'
    completed=[]
    loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
        metrics_jsonl_path=path,on_step_complete=lambda step,done:completed.append((step,done)))
    assert env.calls==[index for index,count in enumerate(counts) if count]
    expected_history=[index for index,count in enumerate(counts) if not count and any(counts[index+1:])]
    assert cycler.history_calls==expected_history
    assert env.optimizer.updates==1 and len(env.engine.flushes)==1
    assert float(env.optimizer.parameter.detach())==pytest.approx(-.1)
    assert env.optimizer.parameter.grad is None
    assert cycler._cursor==8 and completed[-1]==(4,True)
    metrics=[record['metrics'] for record in records(path)]
    for index,count in enumerate(counts):
        if count:
            assert metrics[index]['private_prediction_suffix_executed'] is True
        else:
            assert metrics[index]['seq_len']==0
            assert metrics[index]['private_native_visual_executed'] is False
            assert metrics[index]['private_prediction_suffix_executed'] is False
    assert metrics[-1]['prefix_vjp_flushed_before_optimizer'] is True
    assert metrics[-1]['resident_optimizer_step_applied'] is True
    assert metrics[-1]['window_loss']==1.25
    if counts[0]==0:
        events=env.engine.events
        assert next(i for i,event in enumerate(events) if event[0]=='append_history') < next(
            i for i,event in enumerate(events) if event[0]=='private_prediction')


def test_entire_empty_window_has_no_model_calls_but_keeps_cursor_metrics_and_save_boundary(environment,tmp_path):
    env=configure(environment)
    cycler=FastCycler([0]*4,[0]*4)
    env.engine.prefill=lambda *_:pytest.fail('no root model forward in an empty window')
    env.engine.append_history=lambda *_:pytest.fail('no history model forward in an empty window')
    env.core.qwen_train_step_once=lambda **_:pytest.fail('no current visual/suffix/loss in an empty window')
    env.engine.flush=lambda:pytest.fail('no backward in an empty window')
    flags=[]
    path=tmp_path/'metrics.jsonl'
    loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
        metrics_jsonl_path=path,on_step_complete=lambda step,done:flags.append(done))
    assert cycler.history_calls==[] and cycler.loads==[] and cycler._cursor==8
    assert flags==[False,False,False,True] and env.optimizer.updates==0
    assert all(record['metrics']['zero_supervision_fast_path']=='empty_window' for record in records(path))
    assert all(record['metrics']['window_loss'] is None for record in records(path))


def test_empty_windows_respect_compact_and_periodic_save_cuts(environment,tmp_path):
    env=configure(environment)
    cycler=FastCycler([0,0,1,1,1,1],[0]*6)
    flags=[]
    loop.run_streaming_training_loop(runtime=env.runtime,steps=6,text_pair_cycler=cycler,
        metrics_jsonl_path=tmp_path/'metrics.jsonl',fixed_step_save_interval_steps=3,
        on_step_complete=lambda step,done:flags.append((step,done)))
    assert [step for step,done in flags if done]==[2,3,6]
    assert env.optimizer.updates==0 and cycler._cursor==12


@pytest.mark.parametrize('fault',['append','flush','optimizer','save'])
def test_failed_shortcut_does_not_publish_failed_step_and_releases_window(environment,tmp_path,fault):
    env=configure(environment)
    cycler=FastCycler([0]*4,[0,2,0,0])
    if fault=='append':
        env.engine.bank.fail_publish=True
    if fault=='flush':
        def bad_flush():
            raise RuntimeError('flush failed')
        env.engine.flush=bad_flush
    if fault=='optimizer':
        env.optimizer.fail=True
    def callback(step,done):
        if fault=='save' and done:
            raise RuntimeError('save failed')
    path=tmp_path/'metrics.jsonl'
    with pytest.raises(RuntimeError,match='failed'):
        loop.run_streaming_training_loop(runtime=env.runtime,steps=4,text_pair_cycler=cycler,
            metrics_jsonl_path=path,on_step_complete=callback)
    assert len(records(path))==(0 if fault=='append' else 3)
    assert env.engine.aborts==1 and env.engine.base is None and env.engine.bank.total_bytes==0


@pytest.mark.parametrize('mode',['action_only','history_only','joint'])
def test_empty_finalization_adds_prefix_gradient_before_adam_without_a_model_forward(mode):
    optimizer=Optimizer()
    optimizer.parameter.grad=torch.tensor(1.,dtype=torch.float64)
    from tests.test_qwen_streaming_loop import Profiler
    profiler=Profiler()
    calls=[]
    def prefix():
        calls.append('VJP')
        optimizer.parameter.grad.add_(2.)
    result=core.qwen_skip_unsupervised_step(model=SimpleNamespace(config=SimpleNamespace(training_mode=mode)),
        manager=SimpleNamespace(reset_execution_state=lambda:calls.append('reset')),
        resident_optimizer=optimizer,profiler=profiler,batch_size=2,reset_resident_gradients=False,
        apply_resident_optimizer=True,gradient_accumulation_scale=4,gradient_accumulation_supervised_tokens=6,
        gradient_accumulation_weight_mass=7.0,before_resident_optimizer_step=prefix,window_has_trainable_loss=True)
    assert calls==['VJP','reset'] and optimizer.updates==1
    assert result.resident_gradient_max_abs==3 and float(optimizer.parameter.detach())==pytest.approx(-.3)
    assert result.loss_skipped and result.resident_optimizer_step_applied


def test_history_only_window_without_any_history_dependency_does_not_invent_gradients():
    from tests.test_qwen_streaming_loop import Profiler
    optimizer=Optimizer()
    result=core.qwen_skip_unsupervised_step(model=SimpleNamespace(config=SimpleNamespace(training_mode='history_only')),
        manager=SimpleNamespace(reset_execution_state=lambda:None), resident_optimizer=optimizer,profiler=Profiler(),
        batch_size=1,reset_resident_gradients=False,apply_resident_optimizer=True,
        gradient_accumulation_scale=2,gradient_accumulation_supervised_tokens=3,
        gradient_accumulation_weight_mass=3.,before_resident_optimizer_step=lambda:pytest.fail('no useful VJP'),
        window_has_trainable_loss=False)
    assert result.history_only_no_visual_dependency and not result.resident_optimizer_step_applied
    assert optimizer.updates==0 and optimizer.parameter.grad is None
