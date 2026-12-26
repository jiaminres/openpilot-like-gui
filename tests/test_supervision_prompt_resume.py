"""Resume revalidates the old plan; the recorded system message does not depend on loss scope."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.action_protocol import build_action_protocol
from guipilot.data import SessionTrainingBuildConfig, build_session_training_cycler
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.sample_contract import current_sample_contract
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY, EXCLUDE_START_TOKENS
from guipilot.training import cli
from guipilot.training.context_resume import SUPERVISION_PROMPT_REBUILD, checkpoint_context_budget_kind
from guipilot.training.data_phase import build_data_phase_receipt, validate_data_phase_receipts
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (RESIDENT_OPTIMIZER_INDEX_FILENAME,
    load_production_checkpoint_manifest, same_checkpoint_trajectory, validate_training_output_run,
    prune_previous_verified_step_checkpoints)
from guipilot.training.sample_progress import SampleProgress
from tests.test_qwen_streaming_loop import _DeterministicTokenizer, _real_session_cycler
from tests.test_data_phase import _manifest as initial_data_source_manifest
from tests.test_sample_progress import _artifact
from tests.test_training_cli import FakeCheckpointOptimizer, FakeFullQwenStoreRoot, FakeTokenizer


class Tokenizer(_DeterministicTokenizer):
    def encode(self, text, add_special_tokens=False):
        # Keep real special-token targets, but bound this CPU toy's large system.
        if len(text) > 1000:
            return [2000 + int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) % 1000]
        return super().encode(text, add_special_tokens=add_special_tokens)


def save(root, step, state, completed=0):
    directory = root / f"step-{step:09d}"
    directory.mkdir(parents=True, exist_ok=True)
    training = dict(lora_recipe=state['lora_recipe'], training_mode=state['training_mode'],
        action_protocol=state['action_protocol'], token_schema=GuiTokenSchema().to_dict(),
        supervision_scope=state['supervision_scope'], loss_weighting=state['loss_weighting'],
        loss_objective=state['loss_objective'], loss_mask_policy=state['loss_mask_policy'],
        training_options=dict(training_mode=state['training_mode'], supervision_scope=state['supervision_scope'],
            train_start_tokens=state['train_start_tokens'], loss_weighting=state['loss_weighting']))
    (directory/'config.json').write_text(json.dumps(dict(model_type='qwen3_5',
        text_config=dict(hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, intermediate_size=16, layer_types=['full_attention']*2,
            vocab_size=16, max_position_embeddings=65536), vision_config=dict(out_hidden_size=8),
        guipilot_training=training)), encoding='utf-8')
    return _artifact(root, step, state, completed=completed)


def setup(tmp_path, *, staged=False):
    session = _real_session_cycler(tmp_path).samples[0].turn.session_dir
    tokenizer = Tokenizer()
    old_build = SessionTrainingBuildConfig(max_history_prefix_tokens=4096,
        supervision_scope=EXCLUDE_START_TOKENS, loss_weighting='inverse_frequency',
        action_protocol=build_action_protocol(), history_frame_height=8, history_frame_width=16)
    old = build_session_training_cycler((session,), tokenizer=tokenizer, config=old_build, micro_batch_size=2)
    new_build = replace(old_build, supervision_scope=MOUSE_COORDINATES_ONLY,
        action_protocol=build_action_protocol(supervision_scope=MOUSE_COORDINATES_ONLY))
    new = build_session_training_cycler((session,), tokenizer=tokenizer, config=new_build, micro_batch_size=3)
    output = tmp_path/'output'
    config = cli.config_from_args(cli.build_arg_parser().parse_args(['--model-path',str(tmp_path/'base'),
        '--output-dir',str(output), '--session-dir',str(session), '--device','cpu', '--micro-batch-size','3',
        '--max-history-prefix-tokens','4096', '--target-epochs','2', '--loss-weighting','inverse_frequency',
        '--supervision-scope',MOUSE_COORDINATES_ONLY]))
    # One completed epoch plus two samples: Continue must not restart either.
    origin = initial_data_source_manifest()['global_step'] if staged else 0
    progress = SampleProgress(old.sample_fingerprint, old.epoch_sample_count+2, old.epoch_sample_count,
        9, 1, origin)
    old_runtime = replace(config, supervision_scope=EXCLUDE_START_TOKENS,
        sequence=replace(config.sequence,micro_batch_size=2))
    phase = cli.build_training_phase(None,config=old_runtime,progress=progress,
        loss_objective=old.token_loss_policy.to_dict(), action_protocol=old_build.action_protocol)
    state = {**progress.to_state(), 'training_run_id':'scope-rebuild-same-run',
        'dataset_fingerprint':old.dataset_fingerprint, 'micro_batch_size':2,
        'gradient_accumulation_steps':6, 'lora_rank':config.lora_rank,'lora_recipe':config.lora_recipe.to_dict(),
        'sample_contract':current_sample_contract(), 'training_mode':config.training_mode,
        'sample_identity_kind':'stable_decision_v1', 'max_context_tokens':4096,'max_history_prefix_tokens':4096,
        'context_budget_kind':'history_prefix', 'ordered_data_fingerprint':old.ordered_data_fingerprint,
        'input_plan_fingerprint':old.input_plan_fingerprint,'plan_resume_receipts':[],
        'optimizer_step':3,'optimizer_state_location':RESIDENT_OPTIMIZER_INDEX_FILENAME,
        'train_start_tokens':False,'supervision_scope':EXCLUDE_START_TOKENS, 'action_protocol':old_build.action_protocol,
        'training_phase':phase, 'loss_weighting':'inverse_frequency', 'loss_objective':old.token_loss_policy.to_dict(),
        'loss_mask_policy':old.token_loss_policy.mask_policy}
    if staged:
        stage_receipt = build_data_phase_receipt(initial_data_source_manifest(),
            source_manifest_sha256=hashlib.sha256(b'previous data phase').hexdigest(),
            target_training_run_id=state['training_run_id'], target_phase_id='data-second-session',
            target_sample_fingerprint=old.sample_fingerprint, target_ordered_data_fingerprint=old.ordered_data_fingerprint,
            target_input_plan_fingerprint=old.input_plan_fingerprint, target_epoch_sample_count=old.epoch_sample_count,
            target_dataset_fingerprint=old.dataset_fingerprint, target_training_mode=config.training_mode)
        state.update(data_phase_id='data-second-session', data_phase_receipts=[stage_receipt],
                     gradient_window_complete=True)
    source = save(output,9,state,completed=1)
    config = replace(config,model_path=source.artifact_dir,training_operation='continue')
    return SimpleNamespace(source=source, config=config, old=old, new=new, old_build=old_build,
        build=new_build, tokenizer=tokenizer)


def prepare(env, cycler=None, config=None, build=None):
    return cli.prepare_production_context_progress(env.source,config=config or env.config,
        cycler=cycler or env.new,tokenizer=env.tokenizer,build_config=build or env.build)


def advanced(env, prepared, *, step=10):
    progress = prepared.progress.advance(prepared.progress.sample_cursor+2)
    objective = env.new.token_loss_policy.to_dict()
    phase = cli.build_training_phase(env.source,config=env.config,progress=prepared.progress,
        action_protocol=env.build.action_protocol,loss_objective=objective)
    state = {**env.source.training_state,**progress.to_state(),**prepared.checkpoint_fields(),
        'optimizer_step':4, 'micro_batch_size':3, 'supervision_scope':MOUSE_COORDINATES_ONLY,
        'action_protocol':env.build.action_protocol, 'training_phase':phase,
        'loss_mask_policy':env.new.token_loss_policy.mask_policy, 'loss_objective':objective}
    return save(env.config.output_dir,step,state,completed=1)


def test_scope_change_preserves_cursor_adam_and_recorded_prompt_but_replans_inputs(tmp_path):
    env = setup(tmp_path)
    before = env.source.manifest_path.read_bytes()
    result = prepare(env)
    assert result.progress.sample_cursor == env.old.epoch_sample_count+2
    assert result.progress.completed_epochs==1 and result.progress.global_step==9
    assert env.new.sample_cursor==result.progress.sample_cursor
    assert env.new.next_batch_indices()[1][0]==2
    assert env.source.training_state['optimizer_step']==3
    assert env.config.inherit_optimizer is True and env.config.target_epochs==2
    assert env.old.sample_fingerprint==env.new.sample_fingerprint
    # The saved codec changes, not the recording's system message or ordered decision stream.
    from guipilot.inference.conversation import system_message_ids
    assert env.old.action_protocol != env.new.action_protocol
    assert env.old.ordered_data_fingerprint == env.new.ordered_data_fingerprint
    for old, new in zip(env.old.samples, env.new.samples, strict=True):
        assert old.turn.system_prompt == new.turn.system_prompt
        assert old.base_context_ids == new.base_context_ids == system_message_ids(env.tokenizer, old.turn.system_prompt)
    assert env.old.input_plan_fingerprint!=env.new.input_plan_fingerprint
    assert env.old.token_loss_policy.checksum!=env.new.token_loss_policy.checksum
    receipt, = result.plan_receipts
    assert receipt['kind']==SUPERVISION_PROMPT_REBUILD and receipt['source_plan_revalidated'] is True
    assert receipt['source_optimizer_step']==3 and receipt['target_epochs']==2
    assert receipt['inherit_optimizer'] is True and receipt['destination_initial_optimizer_step']==3
    assert receipt['source_sample_cursor']==result.progress.sample_cursor
    assert receipt['source_manifest_sha256']==hashlib.sha256(before).hexdigest()
    assert env.source.manifest_path.read_bytes()==before


@pytest.mark.parametrize('fault',['old_plan','raw_order','profile','current_sample','current_count'])
def test_changed_material_or_old_plan_is_never_granted_a_migration_receipt(tmp_path,monkeypatch,fault):
    env = setup(tmp_path)
    original = cli.build_session_training_cycler
    class Proxy:
        def __init__(self, wrapped, name, value):
            self.wrapped,self.name,self.value=wrapped,name,value
        def __getattr__(self,name):
            return self.value if name==self.name else getattr(self.wrapped,name)
    if fault in ('old_plan','raw_order','profile'):
        def build(*args,**kwargs):
            old = original(*args,**kwargs)
            name,value={'old_plan':('input_plan_fingerprint','a'*64),
                'raw_order':('ordered_data_fingerprint','a'*64),
                'profile':('token_loss_policy',None)}[fault]
            return Proxy(old,name,value)
        monkeypatch.setattr(cli,'build_session_training_cycler',build)
        candidate=env.new
    else:
        name,value=('sample_fingerprint','a'*64) if fault=='current_sample' else ('epoch_sample_count',1)
        candidate=Proxy(env.new,name,value)
    with pytest.raises((ValueError,RuntimeError)):
        prepare(env,cycler=candidate)
    assert list(env.config.output_dir.glob('step-*'))==[env.source.artifact_dir]


def test_saved_migration_is_same_output_trajectory_and_protects_source_until_verified_close(tmp_path):
    env=setup(tmp_path)
    result=prepare(env)
    latest=advanced(env,result)
    assert same_checkpoint_trajectory(latest,env.source)
    validate_training_output_run(env.config.output_dir,resume=latest)
    assert prune_previous_verified_step_checkpoints(env.config.output_dir,keep=latest,
        protected_artifact_dirs=(env.source.artifact_dir,))==()
    assert env.source.artifact_dir.exists()
    # Ordinary same-scope restoration needs no new migration or current renderer.
    env.source=latest
    restored=prepare(env,config=replace(env.config,model_path=latest.artifact_dir))
    assert restored.plan_receipts==result.plan_receipts
    assert restored.progress.sample_cursor==latest.training_state['sample_cursor']
    assert prune_previous_verified_step_checkpoints(env.config.output_dir,keep=latest)==(env.config.output_dir/'step-000000009',)


def test_receipt_tamper_or_dropped_edge_cannot_rebind_old_checkpoint(tmp_path):
    env=setup(tmp_path)
    result=prepare(env)
    latest=advanced(env,result)
    state=latest.training_state
    corrupt=replace(latest,training_state={**state,'plan_resume_receipts':[]})
    assert not same_checkpoint_trajectory(corrupt,env.source)
    receipt={**state['plan_resume_receipts'][0],'source_sample_cursor':0}
    corrupt=replace(latest,training_state={**state,'plan_resume_receipts':[receipt]})
    assert not same_checkpoint_trajectory(corrupt,env.source)
    with pytest.raises(ValueError,match='checksum'):
        checkpoint_context_budget_kind(corrupt.training_state)
    assert load_production_checkpoint_manifest(latest.artifact_dir).training_state==state


def test_old_sibling_and_later_batch_replan_follow_exact_receipt_chain(tmp_path):
    env=setup(tmp_path)
    old_progress=SampleProgress(env.old.sample_fingerprint,env.old.epoch_sample_count,
        env.old.epoch_sample_count,8,0)
    older=save(env.config.output_dir,8,{**env.source.training_state,**old_progress.to_state()},completed=1)
    result=prepare(env)
    assert len(result.plan_receipts)==2
    latest=advanced(env,result)
    assert same_checkpoint_trajectory(latest,older) and same_checkpoint_trajectory(latest,env.source)
    config=replace(env.config,model_path=latest.artifact_dir,
        sequence=replace(env.config.sequence,micro_batch_size=4))
    replanned=build_session_training_cycler(config.session_dirs,tokenizer=env.tokenizer,
        config=env.build,micro_batch_size=4)
    rebuilt=cli.prepare_production_context_progress(latest,config=config,cycler=replanned,
        tokenizer=env.tokenizer,build_config=env.build)
    progress=rebuilt.progress.advance(rebuilt.progress.sample_cursor+1)
    state={**latest.training_state,**progress.to_state(),**rebuilt.checkpoint_fields(),
        'micro_batch_size':4,'optimizer_step':5}
    newest=save(env.config.output_dir,11,state,completed=1)
    assert same_checkpoint_trajectory(newest,latest)
    assert same_checkpoint_trajectory(newest,env.source)
    assert same_checkpoint_trajectory(newest,older)
    validate_training_output_run(env.config.output_dir,resume=newest)


def test_real_checkpoint_writer_saves_and_restores_a_scope_switch_inside_an_existing_data_phase(tmp_path, monkeypatch):
    env = setup(tmp_path, staged=True)
    prepared = prepare(env)
    phase_id = env.source.training_state['data_phase_id']
    phase_receipts = tuple(env.source.training_state['data_phase_receipts'])
    original_bytes = env.source.manifest_path.read_bytes()
    progress = prepared.progress.advance(prepared.progress.sample_cursor+2)
    objective = env.new.token_loss_policy.to_dict()
    phase = cli.build_training_phase(env.source, config=env.config, progress=prepared.progress,
        action_protocol=env.build.action_protocol, loss_objective=objective)
    full = CpuMasterParameterStore.from_model(FakeFullQwenStoreRoot(), dtype=torch.float32)
    backbone = full.subset(name for name in full.names if '.layers.' in name)
    resident = full.subset(name for name in full.names if '.layers.' not in name)
    monkeypatch.setattr(cli, 'build_safetensors_manifest', lambda *args, **kwargs: SimpleNamespace(
        names=tuple(name.removeprefix('qwen.') for name in full.names if name.startswith('qwen.'))))
    optimizer = FakeCheckpointOptimizer()
    optimizer.checkpoint_step = 4
    latest = cli.save_production_session_artifact(
        output_dir=env.config.output_dir, artifact_type=cli.FULL_STEP_CHECKPOINT,
        completed_epochs=progress.completed_epochs, target_epochs=2, model_path=env.source.artifact_dir,
        backbone_store=backbone, resident_store=resident, resident_optimizer=optimizer,
        tokenizer=FakeTokenizer(), config=env.config, current_epoch_step=progress.current_epoch_step,
        global_step=progress.global_step, epoch_steps=env.new.epoch_step_count,
        dataset_fingerprint=env.new.dataset_fingerprint, training_run_id=env.source.training_state['training_run_id'],
        sample_progress=progress, context_resume=prepared, data_phase_id=phase_id,
        data_phase_receipts=phase_receipts, training_phase=phase, loss_objective=objective,
        action_protocol=env.build.action_protocol, sample_identity_kind='stable_decision_v1')
    assert latest.verified and env.source.manifest_path.read_bytes() == original_bytes
    state = latest.training_state
    assert state['data_phase_receipts'] == list(phase_receipts)
    assert state['ordered_data_fingerprint'] == phase_receipts[0]['target']['ordered_data_fingerprint']
    assert state['input_plan_fingerprint'] != phase_receipts[0]['target']['input_plan_fingerprint']
    assert state['supervision_scope'] == MOUSE_COORDINATES_ONLY
    assert state['optimizer_step'] == 4 and state['sample_cursor'] == progress.sample_cursor
    assert same_checkpoint_trajectory(latest, env.source)
    validate_training_output_run(env.config.output_dir, resume=latest)
    assert validate_data_phase_receipts(state, global_step=latest.global_step,
        completed_epochs=latest.completed_epochs) == phase_receipts
    without_prompt_proof = {**state, 'plan_resume_receipts': []}
    with pytest.raises(ValueError, match='valid replan receipt'):
        validate_data_phase_receipts(without_prompt_proof, global_step=latest.global_step,
            completed_epochs=latest.completed_epochs)
    for field, changed in [('source_ordered_data_fingerprint', 'f'*64),
                           ('dataset_fingerprint', 'f'*64), ('source_sample_cursor', progress.sample_cursor+1)]:
        bad = {key: value for key, value in prepared.plan_receipts[-1].items() if key != 'receipt_sha256'}
        bad[field] = changed
        bad['receipt_sha256'] = hashlib.sha256(json.dumps(bad, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        with pytest.raises(ValueError, match='valid replan receipt'):
            validate_data_phase_receipts({**state, 'plan_resume_receipts': [bad]},
                global_step=latest.global_step, completed_epochs=latest.completed_epochs)
    env.source = latest
    resumed = prepare(env, config=replace(env.config, model_path=latest.artifact_dir))
    assert resumed.progress == progress and resumed.plan_receipts == prepared.plan_receipts

    # A later true dataset change keeps the old stage's intervening prompt proof.
    later_receipt = build_data_phase_receipt(json.loads(latest.manifest_path.read_text(encoding='utf-8')),
        source_manifest_sha256=hashlib.sha256(latest.manifest_path.read_bytes()).hexdigest(),
        target_training_run_id='third-run', target_phase_id='third-stage',
        target_sample_fingerprint='a'*64, target_ordered_data_fingerprint='b'*64,
        target_input_plan_fingerprint='c'*64, target_epoch_sample_count=33,
        target_dataset_fingerprint='d'*64, target_training_mode=env.config.training_mode)
    assert later_receipt['source']['plan_resume_receipts'] == list(prepared.plan_receipts)
