"""Early process-local allocator defaults without CUDA or heavy model startup."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from guipilot.config_defaults import runtime_cache_environment, training_runtime_environment


ROOT = Path(__file__).resolve().parents[1]
ALLOCATOR_KEYS = ("MIMALLOC_PURGE_DELAY", "MIMALLOC_PURGE_DECOMMITS")


def clean_environment(**updates):
    result = dict(os.environ)
    for key in ALLOCATOR_KEYS:
        result.pop(key, None)
    result.update(updates)
    return result


def fresh_python(code, *, environment=None):
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            env=clean_environment() if environment is None else environment,
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_windows_training_environment_is_pure_and_reuses_kernel_cache_paths():
    source = {"LOCALAPPDATA": "C:/task/cache", "TRITON_CACHE_DIR": "custom-triton", "USER_OPTION": "keep"}
    before = dict(source)
    configured = training_runtime_environment(source, platform="win32")
    expected = runtime_cache_environment(source)
    threads = str(min(4, os.cpu_count() or 1))
    expected.update(MIMALLOC_PURGE_DELAY="0", MIMALLOC_PURGE_DECOMMITS="1",
                    MKL_NUM_THREADS=threads, OMP_NUM_THREADS=threads, TRITON_CACHE_AUTOTUNING="1")
    assert configured == expected
    assert source == before and configured is not source
    assert "MIMALLOC_VERBOSE" not in configured and "MIMALLOC_SHOW_STATS" not in configured


@pytest.mark.parametrize("delay,decommit", [("17", "0"), ("-1", "1"), ("", "")])
def test_explicit_user_allocator_options_are_not_overwritten(delay, decommit):
    original = dict(MIMALLOC_PURGE_DELAY=delay, MIMALLOC_PURGE_DECOMMITS=decommit,
                    MIMALLOC_VERBOSE="user-value", TRITON_CACHE_DIR="cache", TORCH_EXTENSIONS_DIR="extensions",
                    OMP_NUM_THREADS="8", TRITON_CACHE_AUTOTUNING="0")
    assert training_runtime_environment(original, platform="win32") == original


@pytest.mark.parametrize("key", ["MKL_NUM_THREADS", "OMP_NUM_THREADS"])
def test_single_thread_override_does_not_get_shadowed(key):
    env = training_runtime_environment({key: "2"}, platform="win32")
    assert {k:v for k,v in env.items() if k.endswith("_NUM_THREADS")} == {key:"2"}


@pytest.mark.parametrize("platform", ["linux", "darwin", "freebsd"])
def test_non_windows_does_not_add_or_modify_allocator_options(platform):
    for source in ({}, dict(MIMALLOC_PURGE_DELAY="123", MIMALLOC_PURGE_DECOMMITS="0")):
        assert training_runtime_environment(source, platform=platform) == runtime_cache_environment(source)


def test_import_training_and_dir_are_torch_free_and_environment_neutral():
    result = fresh_python("""
import json, os, sys
before = dict(os.environ)
import guipilot.training as training
assert len(training.__all__) == 80
assert 'TrainingRuntimeConfig' in dir(training)
assert 'continuous_batch' in dir(training)
try:
    training.this_symbol_does_not_exist
except AttributeError:
    pass
else:
    raise AssertionError('unknown attributes must fail')
print(json.dumps(dict(torch_loaded='torch' in sys.modules, unchanged=dict(os.environ)==before,
                     bootstrap_loaded='guipilot.training._bootstrap' in sys.modules)))
""")
    assert result == dict(torch_loaded=False, unchanged=True, bootstrap_loaded=False)


def test_every_historical_public_export_and_module_retains_object_identity():
    import guipilot.training as training
    # Explicit historical contract, not merely an assertion against the new map.
    exports = """
DEFAULT_QWEN36_LAYER_TYPES FULL_EPOCH_CHECKPOINT FULL_PRODUCTION_MODEL FULL_STEP_CHECKPOINT
PRODUCTION_CHECKPOINT_FORMAT PRODUCTION_CHECKPOINT_VERSION TRAINING_METRICS_JSONL_SCHEMA
TRAINING_METRICS_JSONL_VERSION ActiveResidentWindow CpuAdamWConfig CpuAdamWStateStore CpuAdamWUpdateSummary
CpuMasterParameterStore FullAttentionKVBlockPool FullAttentionKVCacheSpec LayerParameterTransferPool
LayerWindow LayerWindowLoadPlan LayerWindowResidentManager ParameterBucketExecution ParameterBucketResidentManager
ResidentParameterLoadResult ResidentParameterLoadStats ParameterBucket ParameterBucketLayout ParameterBucketTensorSpec
ParameterPinningPlan ParameterSpec ParameterStoreSummary ProductionCheckpointMetadata QwenContinuousCacheLayer
QwenCacheLayerSnapshot QwenCommittedCacheState QwenContinuousCache QwenLinearAttentionCachePool
QwenLinearAttentionCacheSpec QwenLinearAttentionCacheStore QwenLoraResidentTrainingLoopResult ResidentWindowStats
SafetensorsManifestSummary SafetensorsModelManifest SafetensorsTensorEntry TrainabilitySummary
TrainingMetricsJsonlWriter TrainingMetricsRecord TrainingRuntimeConfig TrainingScheduleConfig
build_layer_windows build_qwen_continuous_cache build_qwen_continuous_cache_from_committed_state
build_qwen_linear_attention_cache_pool build_qwen_parameter_bucket_resident_manager
build_qwen_safetensors_resident_manager build_safetensors_manifest commit_qwen_continuous_cache_sample_working_state
commit_qwen_continuous_cache_working_state ensure_triton_allocator_for_cuda estimate_resident_parameter_bucket_slots
find_latest_verified_production_checkpoint is_lora_parameter_name is_main_backbone_parameter
load_cpu_master_store_from_safetensors load_resident_parameters_from_manifest load_named_tensor_state_hf_folder
load_production_checkpoint_manifest load_qwen_resident_parameters load_training_metrics_jsonl parameter_layer_index
production_checkpoint_dir prune_previous_verified_epoch_checkpoints prune_previous_verified_step_checkpoints
prune_verified_epoch_checkpoints run_qwen_lora_resident_training_loop save_named_tensor_state_hf_folder
save_parameter_store_hf_folder save_parameter_stores_hf_folder save_production_checkpoint_manifest
set_trainability_for_lora_resident_training train_qwen_lora_resident_schedule verify_production_checkpoint_manifest
""".split()
    assert training.__all__ == exports
    assert set(exports) == set(training._EXPORT_MODULES)
    for name in exports:
        original = importlib.import_module("guipilot.training."+training._EXPORT_MODULES[name])
        assert getattr(training, name) is getattr(original, name)
        assert training.__dict__[name] is getattr(original, name)
    for name in training._EXPORT_GROUPS:
        assert getattr(training, name) is importlib.import_module("guipilot.training."+name)
    namespace = {}
    exec("from guipilot.training import *", namespace)
    assert all(namespace[name] is getattr(training, name) for name in exports)


@pytest.mark.parametrize("module", ["guipilot.data", "guipilot.inference"])
def test_ordinary_non_entrypoint_imports_do_not_apply_training_allocator_policy(module):
    result = fresh_python(f"""
import importlib, json, os, sys
before = {{key: os.environ.get(key) for key in {ALLOCATOR_KEYS!r}}}
importlib.import_module({module!r})
print(json.dumps(dict(unchanged=before=={{key: os.environ.get(key) for key in {ALLOCATOR_KEYS!r}}},
                     bootstrap_loaded='guipilot.training._bootstrap' in sys.modules)))
""")
    assert result == dict(unchanged=True, bootstrap_loaded=False)


@pytest.mark.parametrize("launch", ["import_cli", "module_cli", "import_entrypoint", "module_entrypoint"])
@pytest.mark.parametrize("explicit", [False, True])
def test_fresh_cli_bootstraps_environment_before_first_torch_import(launch, explicit):
    environment = clean_environment()
    if explicit:
        environment.update(MIMALLOC_PURGE_DELAY="19", MIMALLOC_PURGE_DECOMMITS="0")
    result = fresh_python(f"""
import importlib, importlib.abc, json, os, runpy, sys
class StopAtTorch(Exception): pass
class TorchGate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch':
            raise StopAtTorch()
sys.meta_path.insert(0, TorchGate())
try:
    launch = {launch!r}
    if launch == 'import_cli': importlib.import_module('guipilot.training.cli')
    elif launch == 'module_cli': runpy.run_module('guipilot.training.cli', run_name='__main__')
    elif launch == 'import_entrypoint': importlib.import_module('guipilot.training.entrypoint')
    else: runpy.run_module('guipilot.training.entrypoint', run_name='__main__')
except StopAtTorch:
    print(json.dumps(dict(allocator={{key: os.environ.get(key) for key in {ALLOCATOR_KEYS!r}}},
                         torch_loaded='torch' in sys.modules,
                         bootstrap_loaded='guipilot.training._bootstrap' in sys.modules,
                         triton_cache=bool(os.environ.get('TRITON_CACHE_DIR')),
                         extension_cache=bool(os.environ.get('TORCH_EXTENSIONS_DIR')))))
else:
    raise AssertionError('entry must reach intercepted Torch import')
""", environment=environment)
    expected = (dict(MIMALLOC_PURGE_DELAY="19", MIMALLOC_PURGE_DECOMMITS="0") if explicit else
                {key: "0" if key.endswith("DELAY") else "1" for key in ALLOCATOR_KEYS}
                if sys.platform == "win32" else dict.fromkeys(ALLOCATOR_KEYS))
    assert result == dict(allocator=expected, torch_loaded=False, bootstrap_loaded=True,
                         triton_cache=True, extension_cache=True)


def test_gui_passes_same_training_environment_to_child_without_mutating_parent(tmp_path, monkeypatch):
    from guipilot.recorder import training_page
    from guipilot.recorder.training_page import TrainingPageMixin

    class Value:
        def __init__(self, value=""): self.value = value
        def get(self): return self.value
        def set(self, value): self.value = value
    class IdleThread:
        def __init__(self, **_kwargs): pass
        def start(self): pass
    class Harness(TrainingPageMixin):
        pass

    for key in ALLOCATOR_KEYS:
        monkeypatch.delenv(key, raising=False)
    original = dict(os.environ)
    captured = {}
    process = SimpleNamespace(pid=123)
    def popen(argv, **kwargs):
        captured.update(kwargs)
        return process
    monkeypatch.setattr(training_page.subprocess, "Popen", popen)
    monkeypatch.setattr(training_page.threading, "Thread", IdleThread)
    app = Harness()
    app.training_process, app.training_stop_thread = None, None
    app.training_output_dir = Value(str(tmp_path/"output"))
    app.training_metrics_path = Value(str(tmp_path/"output"/"metrics.jsonl"))
    app.training_status_text, app.status = Value(), Value()
    app.training_start_button = SimpleNamespace(configure=lambda **_kwargs: None)
    app.training_output_lock = threading.Lock()
    app._start_training_metrics_poll = lambda: None
    argv = [sys.executable, "-m", "guipilot.training.entrypoint", "--model-path", str(tmp_path/"native"),
            "--output-dir", str(tmp_path/"output")]
    app._run_training_subprocess(argv, "start")
    expected = training_runtime_environment(original)
    assert len(app._compute_launch_id) == 32
    assert int(app._compute_launch_id, 16) > 0
    expected["GUIPILOT_COMPUTE_LAUNCH"] = app._compute_launch_id
    expected.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    assert captured["env"] == expected and dict(os.environ) == original
    assert app.training_process is process


@pytest.mark.parametrize("explicit", [False, True])
def test_gui_preflight_environment_is_copied_without_cli_or_torch_import(explicit):
    environment = clean_environment()
    if explicit:
        environment.update(MIMALLOC_PURGE_DELAY="27", MIMALLOC_PURGE_DECOMMITS="")
    result = fresh_python(f"""
import importlib.abc, json, os, sys
from guipilot.recorder.training_ui import training_launch_preflight_environment
before = {{key: os.environ.get(key) for key in {ALLOCATOR_KEYS!r}}}
original = dict(os.environ)
class TorchGate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname == 'guipilot.training.cli':
            raise AssertionError('GUI environment helper imported heavy code')
sys.meta_path.insert(0, TorchGate())
child = training_launch_preflight_environment(os.environ)
after = {{key: os.environ.get(key) for key in {ALLOCATOR_KEYS!r}}}
print(json.dumps(dict(before=before, after=after,
                     child={{key: child.get(key) for key in {ALLOCATOR_KEYS!r}}},
                     torch_loaded='torch' in sys.modules,
                     env_unchanged=original == dict(os.environ), child_hidden=child.get('CUDA_VISIBLE_DEVICES') == '-1',
                     child_caches=bool(child.get('TRITON_CACHE_DIR')) and bool(child.get('TORCH_EXTENSIONS_DIR')))))
""", environment=environment)
    expected_parent = dict(MIMALLOC_PURGE_DELAY="27", MIMALLOC_PURGE_DECOMMITS="") if explicit else dict.fromkeys(ALLOCATOR_KEYS)
    expected_child = (expected_parent if explicit else
                      dict(MIMALLOC_PURGE_DELAY="0", MIMALLOC_PURGE_DECOMMITS="1")
                      if sys.platform == "win32" else dict.fromkeys(ALLOCATOR_KEYS))
    assert result == dict(before=expected_parent, after=expected_parent, child=expected_child,
                         torch_loaded=False, env_unchanged=True, child_hidden=True, child_caches=True)


@pytest.mark.parametrize("original", [dict(), dict(MIMALLOC_PURGE_DELAY="", MIMALLOC_PURGE_DECOMMITS="9")])
def test_gui_preflight_child_environment_preserves_parent_and_explicit_values(monkeypatch, original):
    from guipilot.recorder.training_ui import training_launch_preflight_environment
    for key in ALLOCATOR_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in original.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TRITON_CACHE_DIR", "initial-cache")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    before = dict(os.environ)
    child = training_launch_preflight_environment(os.environ)
    assert dict(os.environ) == before
    assert child["CUDA_VISIBLE_DEVICES"] == "-1"
    assert child["TRITON_CACHE_DIR"] == "initial-cache"
    for key, value in original.items():
        assert child[key] == value
