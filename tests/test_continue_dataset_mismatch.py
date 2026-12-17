"""Only physical sample changes offer a confirmed, source-bound restart."""
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from guipilot.training import cli
from guipilot.training.continue_errors import (CONTINUE_DATASET_MISMATCH_PREFIX,ContinueDatasetMismatch,
    parse_continue_dataset_mismatch,training_request_fingerprint)
from guipilot.sample_contract import current_sample_contract
from guipilot.training.sample_progress import SampleProgress
from guipilot.data import SessionTrainingBuildConfig
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (find_latest_verified_production_checkpoint,
    prune_previous_verified_step_checkpoints,validate_training_output_run)
from tests.test_sample_progress import _artifact
from tests.test_supervision_prompt_resume import setup as real_fixture
from tests.test_data_phase_cli import _NewCycler
from tests.test_training_cli import FakeCheckpointOptimizer,FakeFullQwenStoreRoot,FakeTokenizer


@pytest.fixture(autouse=True)
def restore_logger():
    logger=cli.LOG
    handlers,level,propagate,disabled=tuple(logger.handlers),logger.level,logger.propagate,logger.disabled
    yield
    for handler in tuple(logger.handlers):
        logger.removeHandler(handler)
        if handler not in handlers:
            handler.close()
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate,logger.disabled=propagate,disabled


def test_protocol_is_pure_and_rejects_unrelated_or_malformed_errors():
    result=subprocess.run([sys.executable,'-B','-c',
        "import guipilot.training.continue_errors,sys; assert 'torch' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    error=ContinueDatasetMismatch(source_checkpoint=Path('source'),source_manifest_sha256='a'*64,
        mismatches={'sample_fingerprint':dict(saved='b'*64,current='c'*64)})
    line=error.marker_line(output_dir=Path('output'),supervision_scope='exclude_start_tokens',
        request_sha256=training_request_fingerprint(['--training-operation','continue']))
    assert parse_continue_dataset_mismatch(line)['code']=='physical_samples_changed'
    assert parse_continue_dataset_mismatch('RuntimeError: '+line) is None
    assert parse_continue_dataset_mismatch(CONTINUE_DATASET_MISMATCH_PREFIX+'{}') is None
    assert training_request_fingerprint(['a','b'])!=training_request_fingerprint(['b','a'])


@pytest.mark.parametrize('scope',['exclude_start_tokens','mouse_coordinates_only'])
def test_inverse_frequency_reports_physical_identity_before_reading_new_loss_table(tmp_path,scope):
    env=real_fixture(tmp_path)
    config=replace(env.config,supervision_scope=scope)
    class Changed:
        def __getattr__(self,name):
            if name=='sample_fingerprint':
                return 'e'*64
            if name=='token_loss_policy':
                pytest.fail('loss-profile error must not obscure actual changed samples')
            return getattr(env.new,name)
    with pytest.raises(ContinueDatasetMismatch) as info:
        cli._validate_resume_loss_objective(env.source,cycler=Changed(),config=config)
    assert set(info.value.mismatches)=={'sample_fingerprint'}
    assert info.value.source_manifest_sha256==hashlib.sha256(env.source.manifest_path.read_bytes()).hexdigest()


def test_same_samples_wrong_loss_table_and_bad_identity_do_not_offer_restart(tmp_path):
    env=real_fixture(tmp_path)
    config=replace(env.config,supervision_scope='exclude_start_tokens')
    class WrongTable:
        def __getattr__(self,name):
            if name=='token_loss_policy':
                return None
            return getattr(env.old,name)
    with pytest.raises((RuntimeError,ValueError)) as info:
        cli._validate_resume_loss_objective(env.source,cycler=WrongTable(),config=config)
    assert not isinstance(info.value,ContinueDatasetMismatch)
    class Malformed:
        def __getattr__(self,name):
            return 'not-a-digest' if name=='sample_fingerprint' else getattr(env.old,name)
    with pytest.raises(RuntimeError) as info:
        cli._validate_resume_loss_objective(env.source,cycler=Malformed(),config=config)
    assert not isinstance(info.value,ContinueDatasetMismatch)


def test_main_emits_one_bound_marker_and_nonzero_without_automatically_starting(tmp_path,monkeypatch,capsys):
    env=real_fixture(tmp_path)
    monkeypatch.setattr(cli,'config_from_args',lambda args:env.config)
    monkeypatch.setattr(cli,'_resolve_device',lambda device:None)
    monkeypatch.setattr(cli,'_production_training_output_lock',lambda output:nullcontext())
    monkeypatch.setattr(cli,'_training_source_locks',lambda sessions:nullcontext())
    def mismatch(config):
        raise ContinueDatasetMismatch(source_checkpoint=env.source.artifact_dir,
            source_manifest_sha256=hashlib.sha256(env.source.manifest_path.read_bytes()).hexdigest(),
            mismatches={'epoch_sample_count':dict(saved=8,current=9)})
    monkeypatch.setattr(cli,'run_qwen_production_session_train_locked',mismatch)
    argv=['--training-operation','continue','--output-dir',str(env.config.output_dir)]
    assert cli.main(argv)==2
    marker=[parse_continue_dataset_mismatch(line) for line in capsys.readouterr().err.splitlines()]
    marker=[item for item in marker if item is not None]
    assert len(marker)==1 and marker[0]['request_sha256']==training_request_fingerprint(argv)
    assert marker[0]['output_dir']==str(env.config.output_dir.resolve())
    assert [path.name for path in env.config.output_dir.glob('step-*')]==['step-000000009']


def test_real_worker_dataset_proof_precedes_metrics_recovery_and_model_loading(tmp_path,monkeypatch,capsys):
    env=real_fixture(tmp_path)
    canonical=env.config.output_dir/'qwen-production-session-metrics.jsonl'
    canonical.write_bytes(b'old metrics must remain byte-identical\n')
    source_bytes=env.source.manifest_path.read_bytes()
    class Changed:
        def __getattr__(self,name):
            return 'f'*64 if name=='dataset_fingerprint' else getattr(env.new,name)
    monkeypatch.setattr(cli,'config_from_args',lambda args:env.config)
    monkeypatch.setattr(cli,'_resolve_device',lambda device:None)
    monkeypatch.setattr(cli,'_production_training_output_lock',lambda output:nullcontext())
    monkeypatch.setattr(cli,'_training_source_locks',lambda sessions:nullcontext())
    monkeypatch.setattr(cli,'load_qwen_tokenizer_for_gui',lambda path:env.tokenizer)
    monkeypatch.setattr(cli,'build_session_training_cycler',lambda *args,**kwargs:Changed())
    def forbidden(*args,**kwargs):
        pytest.fail('mismatch must precede model loading, recovery and saves')
    for name in ('recover_canonical_training_metrics','train_qwen_lora_resident_schedule','save_production_session_artifact'):
        monkeypatch.setattr(cli,name,forbidden)
    assert cli.main(['--training-operation','continue'])==2
    assert any(parse_continue_dataset_mismatch(line) for line in capsys.readouterr().err.splitlines())
    assert canonical.read_bytes()==b'old metrics must remain byte-identical\n'
    assert env.source.manifest_path.read_bytes()==source_bytes


def restart_fixture(tmp_path):
    root=tmp_path/'output'
    base=cli.config_from_args(cli.build_arg_parser().parse_args(['--output-dir',str(root),'--dry-run']))
    state={**SampleProgress('a'*64,10,10,4,0).to_state(),
        'training_run_id':'old-output-run','dataset_fingerprint':'d'*64,'sample_identity_kind':'stable_decision_v1',
        'micro_batch_size':2,'gradient_accumulation_steps':2,'max_context_tokens':4096,
        'max_history_prefix_tokens':4096,'context_budget_kind':'history_prefix',
        'ordered_data_fingerprint':'b'*64,'input_plan_fingerprint':'c'*64,'plan_resume_receipts':[],
        'sample_contract':current_sample_contract(),'lora_rank':base.lora_rank,'lora_recipe':base.lora_recipe.to_dict(),
        'optimizer_step':2,'optimizer_state_location':cli.RESIDENT_OPTIMIZER_INDEX_FILENAME}
    source=_artifact(root,4,state,completed=1)
    digest=hashlib.sha256(source.manifest_path.read_bytes()).hexdigest()
    argv=['--training-operation','continue','--output-dir',str(root),'--restart-data-phase',
        '--restart-source-checkpoint',str(source.artifact_dir),'--restart-source-sha256',digest,
        '--device','cpu','--max-history-prefix-tokens','4096','--dry-run']
    return source,argv


def test_restart_flag_preserves_source_global_and_accepts_same_output_only_when_exactly_bound(tmp_path):
    source,argv=restart_fixture(tmp_path)
    config=cli.config_from_args(cli.build_arg_parser().parse_args(argv))
    assert config.restart_data_phase and config.start_new_data_phase and config.inherit_optimizer
    assert config.model_path==source.artifact_dir
    payload,digest=cli.validate_new_data_phase_start(config,source)
    assert payload['global_step']==4 and payload['training_state']['optimizer_step']==2
    assert digest==config.restart_source_sha256
    assert config.output_dir.resolve()==source.artifact_dir.parent.resolve()


@pytest.mark.parametrize('fault',['start','sha','source','unbound','external_metrics'])
def test_bad_confirmation_or_operation_never_grants_same_output_restart(tmp_path,fault):
    source,argv=restart_fixture(tmp_path)
    config=cli.config_from_args(cli.build_arg_parser().parse_args(argv))
    if fault=='start':
        argv[argv.index('continue')]='start'
        with pytest.raises(ValueError):
            cli.config_from_args(cli.build_arg_parser().parse_args(argv))
    elif fault=='unbound':
        with pytest.raises(ValueError):
            replace(config,restart_source_sha256=None).validate()
    else:
        if fault=='sha':
            config=replace(config,restart_source_sha256='e'*64)
        elif fault=='source':
            config=replace(config,restart_source_checkpoint=tmp_path/'other')
        else:
            config=replace(config,metrics_jsonl=tmp_path/'external.jsonl')
        with pytest.raises(RuntimeError):
            cli.validate_new_data_phase_start(config,source)
    assert not (tmp_path/'external.jsonl').exists()


def test_newer_checkpoint_after_confirmation_is_rejected_in_locked_validation(tmp_path):
    source,argv=restart_fixture(tmp_path)
    config=cli.config_from_args(cli.build_arg_parser().parse_args(argv))
    progress=SampleProgress('a'*64,12,10,5,1)
    _artifact(config.output_dir,5,{**source.training_state,**progress.to_state(),'optimizer_step':3},completed=1)
    with pytest.raises(RuntimeError,match='来源已改变'):
        cli.validate_new_data_phase_start(config,source)


def test_same_output_restart_and_next_continue_keep_phase_local_names_and_protect_original(tmp_path,monkeypatch):
    source,argv=restart_fixture(tmp_path)
    config=cli.config_from_args(cli.build_arg_parser().parse_args(argv))
    config=replace(config,session_dirs=(tmp_path/'New Samples',))
    before=source.manifest_path.read_bytes()
    protocol=cli._resolve_training_action_protocol(source,start_new_data_phase=True,
        supervision_scope=config.resolved_supervision_scope)
    build=SessionTrainingBuildConfig(max_history_prefix_tokens=4096,action_protocol=protocol)
    cycler=_NewCycler()
    prepared,receipts=cli.prepare_new_data_phase_progress(source,config=config,cycler=cycler,build_config=build,
        training_run_id='new-output-run',data_phase_id='new-data-phase')
    assert prepared.progress.sample_cursor==0 and prepared.progress.global_step==4
    assert prepared.progress.stage_microsteps==0 and cycler.sample_cursor==0
    display=cli._same_output_stage_fields(receipts,global_step=4,origin=4)
    assert display['phase_step']==0 and display['same_output_data_phase']
    store=CpuMasterParameterStore.from_model(FakeFullQwenStoreRoot(),dtype=torch.float32)
    backbone=store.subset(name for name in store.names if '.layers.' in name)
    resident=store.subset(name for name in store.names if '.layers.' not in name)
    optimizer=FakeCheckpointOptimizer()
    optimizer.artifact_config_fragment={'guipilot_training':dict(version=1,training_mode=config.training_mode,
        lora_recipe=config.lora_recipe.to_dict(),token_schema=GuiTokenSchema().to_dict())}
    monkeypatch.setattr(cli,'_qwen_stores_cover_base_manifest',lambda *args:True)
    monkeypatch.setattr(cli,'_stores_have_required_gui_resident_weights',lambda *args,**kwargs:True)
    phase=cli.build_training_phase(None,config=config,progress=prepared.progress,action_protocol=protocol)
    def save(progress,cfg):
        optimizer.checkpoint_step=2+progress.stage_microsteps
        return cli.save_production_session_artifact(output_dir=cfg.output_dir,artifact_type=cli.FULL_STEP_CHECKPOINT,
            completed_epochs=progress.completed_epochs,current_epoch_step=progress.current_epoch_step,
            global_step=progress.global_step,epoch_steps=3,target_epochs=1,model_path=cfg.model_path,
            backbone_store=backbone,resident_store=resident,resident_optimizer=optimizer,tokenizer=FakeTokenizer(),
            config=cfg,dataset_fingerprint=cycler.dataset_fingerprint,training_run_id='new-output-run',
            sample_progress=progress,training_phase=phase,context_resume=prepared,data_phase_id='new-data-phase',
            data_phase_receipts=receipts,action_protocol=protocol,sample_identity_kind='stable_decision_v1')
    first=save(prepared.progress.advance(2),config)
    assert first.global_step==5 and first.training_state['phase_step']==1
    assert first.artifact_dir.name=='step-New-Samples-new-data-phase-000000001'
    validate_training_output_run(config.output_dir,resume=first)
    assert prune_previous_verified_step_checkpoints(config.output_dir,keep=first,
        protected_artifact_dirs=(source.artifact_dir,))==()
    assert source.manifest_path.read_bytes()==before
    def files(directory):
        return {str(path.relative_to(directory)):path.read_bytes() for path in directory.rglob('*') if path.is_file()}
    first_files=files(first.artifact_dir)
    with pytest.raises(RuntimeError,match='已存在'):
        save(prepared.progress.advance(2),config)
    assert files(first.artifact_dir)==first_files
    # A later ordinary Continue has no one-shot flag, but retains the frozen label.
    continued=replace(config,model_path=first.artifact_dir,start_new_data_phase=False,restart_data_phase=False,
        restart_source_checkpoint=None,restart_source_sha256=None)
    second=save(prepared.progress.advance(2).advance(4),continued)
    assert second.artifact_dir.name=='step-New-Samples-new-data-phase-000000002'
    saved=json.loads((second.artifact_dir/'config.json').read_text(encoding='utf-8'))['guipilot_training']
    assert saved['checkpoint_dataset_label']=='New-Samples' and saved['phase_step']==2
    assert saved['training_options']['restart_data_phase'] is False
    assert find_latest_verified_production_checkpoint(config.output_dir).artifact_dir==second.artifact_dir
    assert source.manifest_path.read_bytes()==before
    third=cli.production_checkpoint_dir(config.output_dir,completed_epochs=1,artifact_type=cli.FULL_STEP_CHECKPOINT,
        global_step=7,checkpoint_dataset_label='New-Samples',data_phase_id='new-data-phase',phase_step=3)
    previous=third.with_name('.'+third.name+'.previous')
    previous.mkdir()
    sentinel=previous/'unexplained.txt'
    sentinel.write_bytes(b'not owned by this save')
    second_files=files(second.artifact_dir)
    with pytest.raises(RuntimeError,match='已存在'):
        save(prepared.progress.advance(2).advance(4).advance(6),continued)
    assert sentinel.read_bytes()==b'not owned by this save' and not third.exists()
    assert files(second.artifact_dir)==second_files
