"""Lazy public training API, with no Torch import or environment side effects.

Entry modules explicitly import _bootstrap before requesting model modules.
PEP 562 preserves the old public objects and module attributes on first use.
"""
from __future__ import annotations

from importlib import import_module


_EXPORT_GROUPS = {
  "async_pipeline": ("LayerParameterTransferPool",),
  "config": ("TrainingRuntimeConfig",),
  "continuous_batch": (
    "FullAttentionKVBlockPool", "FullAttentionKVCacheSpec", "QwenContinuousCacheLayer",
    "QwenCacheLayerSnapshot", "QwenCommittedCacheState", "QwenContinuousCache",
    "QwenLinearAttentionCachePool", "QwenLinearAttentionCacheSpec", "QwenLinearAttentionCacheStore",
    "build_qwen_continuous_cache", "build_qwen_continuous_cache_from_committed_state",
    "build_qwen_linear_attention_cache_pool", "commit_qwen_continuous_cache_sample_working_state",
    "commit_qwen_continuous_cache_working_state",
  ),
  "cpu_adamw": ("CpuAdamWConfig", "CpuAdamWStateStore", "CpuAdamWUpdateSummary"),
  "layers": (
    "TrainabilitySummary", "is_lora_parameter_name", "is_main_backbone_parameter",
    "parameter_layer_index", "set_trainability_for_lora_resident_training",
  ),
  "metrics": (
    "TRAINING_METRICS_JSONL_SCHEMA", "TRAINING_METRICS_JSONL_VERSION", "TrainingMetricsJsonlWriter",
    "TrainingMetricsRecord", "load_training_metrics_jsonl",
  ),
  "non_backbone": (
    "ResidentParameterLoadResult", "ResidentParameterLoadStats", "load_qwen_resident_parameters",
    "load_resident_parameters_from_manifest",
  ),
  "parameter_store": (
    "CpuMasterParameterStore", "ParameterBucket", "ParameterBucketLayout", "ParameterBucketTensorSpec",
    "ParameterPinningPlan", "ParameterSpec", "ParameterStoreSummary",
  ),
  "production_checkpoint": (
    "FULL_EPOCH_CHECKPOINT", "FULL_PRODUCTION_MODEL", "FULL_STEP_CHECKPOINT",
    "PRODUCTION_CHECKPOINT_FORMAT", "PRODUCTION_CHECKPOINT_VERSION", "ProductionCheckpointMetadata",
    "find_latest_verified_production_checkpoint", "load_named_tensor_state_hf_folder",
    "load_production_checkpoint_manifest", "production_checkpoint_dir",
    "prune_previous_verified_epoch_checkpoints", "prune_previous_verified_step_checkpoints",
    "prune_verified_epoch_checkpoints", "save_named_tensor_state_hf_folder", "save_parameter_store_hf_folder",
    "save_parameter_stores_hf_folder", "save_production_checkpoint_manifest", "verify_production_checkpoint_manifest",
  ),
  "qwen_lora_resident_training": (
    "QwenLoraResidentTrainingLoopResult", "run_qwen_lora_resident_training_loop", "train_qwen_lora_resident_schedule",
  ),
  "parameter_residency": ("ParameterBucketExecution", "ParameterBucketResidentManager"),
  "resident_window": (
    "ActiveResidentWindow", "LayerWindowResidentManager", "ResidentWindowStats",
    "build_qwen_parameter_bucket_resident_manager", "build_qwen_safetensors_resident_manager",
  ),
  "safetensors_manifest": (
    "LayerWindowLoadPlan", "SafetensorsManifestSummary", "SafetensorsModelManifest", "SafetensorsTensorEntry",
    "build_safetensors_manifest", "load_cpu_master_store_from_safetensors",
  ),
  "schedule": (
    "DEFAULT_QWEN36_LAYER_TYPES", "LayerWindow", "TrainingScheduleConfig",
    "build_layer_windows", "estimate_resident_parameter_bucket_slots",
  ),
  "triton_runtime": ("ensure_triton_allocator_for_cuda",),
}
_EXPORT_MODULES = {name: module for module, names in _EXPORT_GROUPS.items() for name in names}
_SUBMODULES = frozenset((
  *_EXPORT_GROUPS, "_bootstrap", "cli", "entrypoint", "verify_operators", "sample_progress", "preflight",
  "qwen_streaming_cache", "qwen_streaming_loop", "metrics_recovery", "metrics_cli", "operators", "losses",
  "layer_residency_layout", "layer_cache_arena", "gradient_probes", "cpu_cache_bank", "cpu_adamw_fused",
  "data_phase", "launch_preflight",
))


def __getattr__(name: str):
  if name in _EXPORT_MODULES:
    module = import_module(f".{_EXPORT_MODULES[name]}", __name__)
    value = getattr(module, name)
  elif name in _SUBMODULES:
    value = import_module(f".{name}", __name__)
  else:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  globals()[name] = value
  return value


def __dir__():
  return sorted(set(globals()) | set(__all__) | _SUBMODULES)

__all__ = [
  "DEFAULT_QWEN36_LAYER_TYPES",
  "FULL_EPOCH_CHECKPOINT",
  "FULL_PRODUCTION_MODEL",
  "FULL_STEP_CHECKPOINT",
  "PRODUCTION_CHECKPOINT_FORMAT",
  "PRODUCTION_CHECKPOINT_VERSION",
  "TRAINING_METRICS_JSONL_SCHEMA",
  "TRAINING_METRICS_JSONL_VERSION",
  "ActiveResidentWindow",
  "CpuAdamWConfig",
  "CpuAdamWStateStore",
  "CpuAdamWUpdateSummary",
  "CpuMasterParameterStore",
  "FullAttentionKVBlockPool",
  "FullAttentionKVCacheSpec",
  "LayerParameterTransferPool",
  "LayerWindow",
  "LayerWindowLoadPlan",
  "LayerWindowResidentManager",
  "ParameterBucketExecution",
  "ParameterBucketResidentManager",
  "ResidentParameterLoadResult",
  "ResidentParameterLoadStats",
  "ParameterBucket",
  "ParameterBucketLayout",
  "ParameterBucketTensorSpec",
  "ParameterPinningPlan",
  "ParameterSpec",
  "ParameterStoreSummary",
  "ProductionCheckpointMetadata",
  "QwenContinuousCacheLayer",
  "QwenCacheLayerSnapshot",
  "QwenCommittedCacheState",
  "QwenContinuousCache",
  "QwenLinearAttentionCachePool",
  "QwenLinearAttentionCacheSpec",
  "QwenLinearAttentionCacheStore",
  "QwenLoraResidentTrainingLoopResult",
  "ResidentWindowStats",
  "SafetensorsManifestSummary",
  "SafetensorsModelManifest",
  "SafetensorsTensorEntry",
  "TrainabilitySummary",
  "TrainingMetricsJsonlWriter",
  "TrainingMetricsRecord",
  "TrainingRuntimeConfig",
  "TrainingScheduleConfig",
  "build_layer_windows",
  "build_qwen_continuous_cache",
  "build_qwen_continuous_cache_from_committed_state",
  "build_qwen_linear_attention_cache_pool",
  "build_qwen_parameter_bucket_resident_manager",
  "build_qwen_safetensors_resident_manager",
  "build_safetensors_manifest",
  "commit_qwen_continuous_cache_sample_working_state",
  "commit_qwen_continuous_cache_working_state",
  "ensure_triton_allocator_for_cuda",
  "estimate_resident_parameter_bucket_slots",
  "find_latest_verified_production_checkpoint",
  "is_lora_parameter_name",
  "is_main_backbone_parameter",
  "load_cpu_master_store_from_safetensors",
  "load_resident_parameters_from_manifest",
  "load_named_tensor_state_hf_folder",
  "load_production_checkpoint_manifest",
  "load_qwen_resident_parameters",
  "load_training_metrics_jsonl",
  "parameter_layer_index",
  "production_checkpoint_dir",
  "prune_previous_verified_epoch_checkpoints",
  "prune_previous_verified_step_checkpoints",
  "prune_verified_epoch_checkpoints",
  "run_qwen_lora_resident_training_loop",
  "save_named_tensor_state_hf_folder",
  "save_parameter_store_hf_folder",
  "save_parameter_stores_hf_folder",
  "save_production_checkpoint_manifest",
  "set_trainability_for_lora_resident_training",
  "train_qwen_lora_resident_schedule",
  "verify_production_checkpoint_manifest",
]
