from __future__ import annotations

import ctypes
import gc
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from guipilot.data import (
    GuiTextPairBatch,
    SessionTrainingBatchCycler,
    build_continuous_prefix_replay_batch,
    build_continuous_suffix_batch,
    continuous_safe_commit_suffix_lengths,
)
from guipilot.data.text_pair import IGNORE_INDEX
from guipilot.models.qwen3_5_moe_local import (
    GuiPilotQwen3_5MoeDecoderLayer,
    GuiPilotQwen3_5MoeTextModel,
)
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.models.backbone import ModelSpec
from guipilot.models.qwen3_5_moe_runtime import (
    qwen_create_causal_mask,
    qwen_final_norm,
    qwen_layer_type,
    qwen_layer_types,
    qwen_rotary_position_embeddings,
    qwen_update_linear_attention_mask,
)
from guipilot.config_defaults import TRAINING_DEFAULTS
from guipilot.models.qwen_gui_vla import (
    GuiVLAModel,
    prepare_gui_vla_inputs_embeds,
    split_qwen_text_and_rope_position_ids,
)
from guipilot.models.qwen_lora import (
    DEFAULT_QWEN36_QKV_LORA_RANK,
    LoRAAttachSummary,
    LoRARecipe,
    QwenQkvLoRAAttachSummary,
    configure_gui_training_modules,
    iter_lora_parameter_bindings,
)
from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING
from guipilot.quant import W4A16QATConfig, fake_quantize_routed_expert_parameters_inplace_
from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore, CpuAdamWUpdateSummary
from guipilot.training.async_pipeline import LayerParameterTransferPool
from guipilot.training.continuous_batch import (
    FullAttentionKVBlockPool,
    QwenCacheLayerSnapshot,
    QwenContinuousCacheLayer,
    QwenContinuousCache,
    QwenLinearAttentionCachePool,
    QwenCommittedCacheState,
    build_qwen_continuous_cache_from_committed_state,
    build_qwen_continuous_cache,
    commit_qwen_continuous_cache_sample_working_state,
    commit_qwen_continuous_cache_working_state,
)
from guipilot.training.layers import (
    TrainabilitySummary,
    is_lora_parameter_name,
    set_trainability_for_lora_resident_training,
)
from guipilot.training.metrics import TrainingMetricsJsonlWriter, TrainingMetricsRecord
from guipilot.training.sample_progress import SampleProgress
from guipilot.training.history_position_migration import (
    MIGRATION_FIELD, history_position_migration_receipts, prepare_history_position_migration,
)
from guipilot.training.gradient_probes import cuda_host_allocator_stats, make_gradient_probe
from guipilot.training.non_backbone import (
    ResidentParameterLoadStats,
    load_qwen_resident_parameters,
)
from guipilot.training.operators import require_training_operator_stack
from guipilot.training.parameter_residency import (
    ParameterBucketExecution,
    ParameterBucketResidentManager,
)
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.layer_residency_layout import plan_layer_residency
from guipilot.training.production_checkpoint import (
    RESIDENT_OPTIMIZER_INDEX_FILENAME,
    RESIDENT_OPTIMIZER_STATE_FORMAT,
    RESIDENT_OPTIMIZER_STATE_VERSION,
    load_named_tensor_state_hf_folder,
)
from guipilot.training.resident_window import (
    ResidentWindowStats,
    build_qwen_parameter_bucket_resident_manager,
)
from guipilot.training.safetensors_manifest import (
    SafetensorsModelManifest,
    load_cpu_master_store_from_safetensors,
)
from guipilot.training.schedule import (
    LayerWindow,
    TrainingScheduleConfig,
)
from guipilot.training.triton_runtime import ensure_triton_allocator_for_cuda

LOG = logging.getLogger("guipilot.training")
# _NVML_LOCK 保护 pynvml 初始化和查询，避免多线程同时初始化 NVML。
_NVML_LOCK = threading.Lock()
# _NVML_MODULE 缓存 pynvml 模块对象。
_NVML_MODULE: Any | None = None
# _WINDOWS_GPU_PROCESS_COUNTER_LOCK 保护 Windows PDH counter 单例。
_WINDOWS_GPU_PROCESS_COUNTER_LOCK = threading.Lock()
# _WINDOWS_GPU_PROCESS_COUNTER 缓存当前进程显存占用 counter。
_WINDOWS_GPU_PROCESS_COUNTER: _WindowsGpuProcessMemoryCounter | None = None
# 默认最多将 60GiB 冻结主干 CPU 参数转为 pinned host 参数。
DEFAULT_PINNED_FROZEN_PARAMETER_BYTES = 60 * 1024 ** 3


def output_head_training_kind(model: Any) -> str:
    head = getattr(getattr(model, "qwen", None), "lm_head", None)
    if getattr(head,'native_frozen_vocab',False):
        return 'native_frozen'
    if callable(getattr(head, "partitioned_loss_components", None)):
        return "partitioned"
    if callable(getattr(head, "lora_loss_components", None)):
        return "lora"
    return "legacy_full"


def input_embedding_initialization_kind(model: Any) -> str:
    receipt = getattr(model, "input_embedding_initialization_receipt", None)
    if isinstance(receipt, Mapping):
        return str(receipt.get("kind", "qwen_normal"))
    return str(getattr(getattr(model, "config", None), "input_embedding_initialization_kind", "qwen_normal"))


def build_guipilot_training_artifact_config(
        model: GuiVLAModel,
        *,
        lora_recipe: LoRARecipe,
        model_spec: ModelSpec | None = None,
) -> dict[str, Any]:
    """Build the self-describing config fragment saved with a training artifact.

    The caller merges the returned top-level mapping into the source
    ``config.json``.  Keeping this helper outside the CLI makes checkpoint and
    inference exporters share one schema without teaching them how the model
    was assembled in memory.
    """

    config = model.config
    from guipilot.action_representation import NATIVE_TEXT_V1,GUI_TOKENS_V1
    representation=getattr(config,'action_representation',GUI_TOKENS_V1)
    native=representation==NATIVE_TEXT_V1
    from guipilot.model_training_mode import JOINT, normalize_training_mode
    training_mode = normalize_training_mode(getattr(config, "training_mode", JOINT))
    input_embeddings = model.qwen.get_input_embeddings()
    base_vocab_size = getattr(input_embeddings, "base_vocab_size", None)
    if base_vocab_size is None:
        base_vocab_size = getattr(config, "gui_base_vocab_size", None)
    if base_vocab_size is None or int(base_vocab_size) <= 0:
        raise ValueError("partitioned input embedding requires a positive base_vocab_size")

    lora_manifest = getattr(model, "lora_manifest", None)
    if not isinstance(lora_manifest, Mapping):
        raise ValueError("training artifact export requires model.lora_manifest")

    output_head = model.qwen.lm_head
    partitioned_output = callable(getattr(output_head, "partitioned_loss_components", None))
    output_policy = ({'kind':'native_frozen','vocab_size':int(input_embeddings.weight.shape[0]),
        'base_weight':'frozen'} if native else {
        "kind": "partitioned", "base_vocab_size": int(output_head.base_vocab_size),
        "base_rows": "frozen", "gui_rows": "trainable",
        "initialization": "copy_input_gui_rows_once", "shared_input_output_parameters": False,
    } if partitioned_output else {
        "kind": "lora", "base_weight": "frozen", "rank": int(lora_recipe.head_rank),
    })
    if partitioned_output and int(output_head.base_vocab_size) != int(base_vocab_size):
        raise ValueError("Input/output vocabulary partitions differ")
    initialization = getattr(model, "input_embedding_initialization_receipt", None)
    if initialization is None:
        initialization = {"kind": getattr(config, "input_embedding_initialization_kind", "qwen_normal")}
    if native:
        initialization={'kind':'native_frozen','vocab_size':int(input_embeddings.weight.shape[0])}
        if (output_head.weight.shape!=input_embeddings.weight.shape or output_head.weight.requires_grad
                or input_embeddings.weight.requires_grad or hasattr(input_embeddings,'trainable_rows')
                or partitioned_output or callable(getattr(output_head,'lora_loss_components',None))):
            raise ValueError('Native artifact must retain both original frozen vocabulary matrices')
    if (not isinstance(initialization, Mapping) or initialization.get("kind") not in
            ("qwen_normal", "semantic_mean_norm_noise_v1",'native_frozen')):
        raise ValueError("Input embedding initialization descriptor is invalid")
    if ("base_vocab_size" in initialization
            and initialization["base_vocab_size"] != int(base_vocab_size)):
        raise ValueError("Input initialization vocabulary boundary differs from model")
    training_payload: dict[str, Any] = {
        "version": 1,
        "training_mode": training_mode,
        'action_representation':representation,
        "lora_recipe": lora_recipe.to_dict(),
        "lora_manifest": dict(lora_manifest),
        "native_vision_kind": "lora" if any(
            name.startswith("qwen.model.visual.") for name in lora_manifest.get("module_ranks", {})
        ) else "full",
        **({'semantic_action_schema':GuiTokenSchema().to_dict(),'native_vocab_size':int(input_embeddings.weight.shape[0])}
           if native else {'token_schema':GuiTokenSchema().to_dict()}),
        "input_embedding": {
            "kind": "native_frozen" if native else "partitioned",
            "base_vocab_size": int(base_vocab_size),
            "base_rows": "frozen",
            "gui_rows": "absent" if native else "trainable",
            "initialization": dict(initialization),
        },
        "output_head": output_policy,
        "gui_config": {
            'action_representation':representation,
            **({'history_memory_pad_id':int(config.gui_frame_memory_pad_id)} if native else {}),
            "vision": asdict(config.vision),
            "bridge": asdict(config.bridge),
        },
        "training_options": {
            "native_vision_checkpointing": bool(
                getattr(
                    getattr(getattr(model.qwen, "model", None), "visual", None),
                    "gradient_checkpointing",
                    False,
                )
            ),
            "prefix_vjp": "deferred_transition_v1",
        },
    }
    if model_spec is not None:
        # ModelSpec.manifest retains the source model_type (qwen3_5 versus
        # qwen3_5_moe); never infer architecture from a marketing model name.
        training_payload["architecture"] = model_spec.manifest()
    return {"guipilot_training": training_payload}


def require_deterministic_prefix_vjp_replay(model: GuiVLAModel) -> None:
    """Reject stochastic modules whose masks cannot be reconstructed from a cache artifact."""

    stochastic_dropout = tuple(
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Dropout) and float(module.p) != 0.0
    )
    attention_dropout = float(
        getattr(model.qwen.model.language_model.config, "attention_dropout", 0.0)
    )
    if stochastic_dropout or attention_dropout != 0.0:
        raise RuntimeError(
            "deferred prefix VJP requires deterministic prefix replay; "
            f"dropout_modules={stochastic_dropout} attention_dropout={attention_dropout}"
        )


@dataclass(frozen=True, slots=True)
class QwenPrefixBoundaryIdentity:
    """A stable identity for one differentiable prefix-cache boundary.

    ``parameter_version`` is a training-window generation chosen by the caller.
    It prevents cotangents produced by different optimizer versions from being
    merged merely because their token/history coordinates happen to match.
    """

    segment_id: int
    token_count: int
    history_count: int
    parameter_version: int

    def __post_init__(self) -> None:
        for name, value in (
                ("segment_id", self.segment_id),
                ("token_count", self.token_count),
                ("history_count", self.history_count),
                ("parameter_version", self.parameter_version),
        ):
            if int(value) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True, slots=True)
class QwenPrefixBoundary:
    """Named tensors forming a complete cache cut-set at one prefix boundary.

    Names are deliberately supplied by the model/cache adapter.  The training
    engine therefore does not assume that every architecture has only K/V, or
    that linear-attention state is laid out like the current Qwen model.
    """

    identity: QwenPrefixBoundaryIdentity
    tensors: tuple[tuple[str, torch.Tensor], ...]

    @classmethod
    def from_mapping(
            cls,
            identity: QwenPrefixBoundaryIdentity,
            tensors: Mapping[str, torch.Tensor],
    ) -> QwenPrefixBoundary:
        return cls(identity=identity, tensors=tuple(tensors.items()))

    def __post_init__(self) -> None:
        if not self.tensors:
            raise ValueError("prefix cache boundary cannot be empty")
        names = tuple(name for name, _tensor in self.tensors)
        if any(not name for name in names):
            raise ValueError("prefix cache tensor names cannot be empty")
        if len(set(names)) != len(names):
            raise ValueError("prefix cache tensor names must be unique")
        for name, tensor in self.tensors:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"prefix cache entry is not a tensor: {name}")
            if not torch.is_floating_point(tensor):
                raise TypeError(f"prefix cache tensor must be floating point: {name}")

    def tensor_mapping(self) -> dict[str, torch.Tensor]:
        return dict(self.tensors)

    def detached_leaf_copy(self) -> QwenPrefixBoundary:
        """Clone the boundary before a reusable pool slot may be overwritten."""

        return QwenPrefixBoundary(
            identity=self.identity,
            tensors=tuple(
                (name, tensor.detach().clone().requires_grad_(True))
                for name, tensor in self.tensors
            ),
        )

    def detached_cpu_copy(self) -> QwenPrefixBoundary:
        """Archive one immutable numerical boundary outside reusable GPU pools."""

        return QwenPrefixBoundary(
            identity=self.identity,
            tensors=tuple(
                (name, tensor.detach().to(device="cpu", copy=True))
                for name, tensor in self.tensors
            ),
        )


def _qwen_prefix_cache_tensor_name(model_layer_index: int, state_name: str) -> str:
    return f"layers.{int(model_layer_index)}.{state_name}"


def extract_qwen_prefix_boundary(
        cache: QwenContinuousCache,
        identity: QwenPrefixBoundaryIdentity,
) -> QwenPrefixBoundary:
    """Copy the committed cache cut-set before its pool slots can be reused."""

    base_state = cache.base_state
    if base_state is None:
        raise ValueError("a differentiable prefix boundary requires a committed base state")
    if int(base_state.context_token_count) != int(identity.token_count):
        raise ValueError(
            "prefix boundary identity token count does not match committed cache: "
            f"identity={identity.token_count} cache={base_state.context_token_count}"
        )

    tensors: dict[str, torch.Tensor] = {}
    for layer in cache.layers:
        model_layer_index = int(layer.model_layer_index)
        if layer.layer_type == "full_attention":
            if layer.full_layer_index is None:
                raise RuntimeError("full-attention cache layer has no compressed layer index")
            key_states, value_states = cache.full_kv_pool.read_sequence(
                layer_index=int(layer.full_layer_index),
                block_table=base_state.full_kv_block_table,
                token_count=int(base_state.context_token_count),
            )
            tensors[_qwen_prefix_cache_tensor_name(model_layer_index, "full_key")] = key_states
            tensors[_qwen_prefix_cache_tensor_name(model_layer_index, "full_value")] = value_states
            continue

        if layer.linear_layer_index is None:
            raise RuntimeError("linear-attention cache layer has no compressed layer index")
        if cache.linear_cache_pool is None or base_state.linear_cache_slot is None:
            raise RuntimeError("linear-attention prefix boundary is missing its committed state slot")
        state_store = cache.linear_cache_pool.state_store(base_state.linear_cache_slot)
        tensors[_qwen_prefix_cache_tensor_name(model_layer_index, "linear_conv")] = (
            state_store.conv_state_view(int(layer.linear_layer_index))
        )
        tensors[_qwen_prefix_cache_tensor_name(model_layer_index, "linear_recurrent")] = (
            state_store.recurrent_state_view(int(layer.linear_layer_index))
        )

    # Pool views remain valid for the whole suffix step: safe-commit writes a
    # different KV table/linear slot, and the base is released only after the
    # deferred VJP/optimizer boundary.  Avoid cloning a 32K KV cache on GPU;
    # ``QwenPrefixVJPWindow`` archives the numerical value directly to CPU.
    return QwenPrefixBoundary(
        identity=identity,
        tensors=tuple(
            (name, tensor.detach())
            for name, tensor in tensors.items()
        ),
    )


class QwenPrefixCotangentAccumulator:
    """Accumulate already-normalized cache cotangents for deferred prefix VJP.

    The class never applies an additional micro-batch or token-count scale.
    Callers must backpropagate the same token-normalized loss used for direct
    suffix parameter gradients before calling :meth:`capture_leaf_grads`.
    """

    def __init__(
            self,
            *,
            storage_device: torch.device | str | None = None,
            require_all_grads: bool = False,
    ) -> None:
        self._cotangents: dict[
            QwenPrefixBoundaryIdentity,
            dict[str, torch.Tensor],
        ] = {}
        self.storage_device = (
            None if storage_device is None else torch.device(storage_device)
        )
        self.require_all_grads = bool(require_all_grads)

    @property
    def boundary_count(self) -> int:
        return len(self._cotangents)

    @property
    def total_bytes(self) -> int:
        return sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensors in self._cotangents.values()
            for tensor in tensors.values()
        )

    def capture_leaf_grads(self, boundary: QwenPrefixBoundary) -> None:
        """Clone and accumulate gradients before cache storage is recycled."""

        captured: dict[str, torch.Tensor] = {}
        for name, tensor in boundary.tensors:
            if not tensor.is_leaf or not tensor.requires_grad:
                raise ValueError(
                    f"suffix cache boundary must contain grad-enabled leaves: {name}"
                )
            gradient = tensor.grad
            if gradient is None and self.require_all_grads:
                raise RuntimeError(
                    "prefix cache state received no suffix cotangent; the active attention "
                    f"kernel cannot support exact deferred VJP for {name}"
                )
            if gradient is None:
                captured_gradient = torch.zeros_like(
                    tensor,
                    device=(tensor.device if self.storage_device is None else self.storage_device),
                )
            elif self.storage_device is None:
                captured_gradient = gradient.detach().clone()
            else:
                # Transfer directly from leaf.grad; cloning on the GPU first
                # would transiently double a long-prefix KV cotangent.
                captured_gradient = gradient.detach().to(
                    device=self.storage_device,
                    copy=True,
                )
            captured[name] = captured_gradient
            # A boundary leaf is single-use.  Clearing the field makes an
            # accidental second capture without another backward observable.
            tensor.grad = None

        existing = self._cotangents.get(boundary.identity)
        if existing is None:
            self._cotangents[boundary.identity] = captured
            return

        if tuple(existing) != tuple(captured):
            raise ValueError("prefix cache tensor layout changed for one boundary")
        for name, gradient in captured.items():
            previous = existing[name]
            if (
                    previous.shape != gradient.shape
                    or previous.dtype != gradient.dtype
                    or previous.device != gradient.device
            ):
                raise ValueError(
                    f"prefix cache cotangent geometry changed for {name}"
                )
            existing[name] = previous + gradient

    @property
    def identities(self) -> tuple[QwenPrefixBoundaryIdentity, ...]:
        return tuple(self._cotangents)

    def cotangents_for(
            self,
            identity: QwenPrefixBoundaryIdentity,
            *,
            like: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if identity not in self._cotangents:
            return {}
        result: dict[str, torch.Tensor] = {}
        for name, gradient in self._cotangents[identity].items():
            if like is None:
                result[name] = gradient
                continue
            target = like.get(name)
            if target is None:
                raise ValueError(f"prefix cache layout is missing cotangent target {name}")
            result[name] = gradient.to(device=target.device, dtype=target.dtype)
        return result

    def add_cotangents(
            self,
            identity: QwenPrefixBoundaryIdentity,
            cotangents: Mapping[str, torch.Tensor],
    ) -> None:
        """Add a transition VJP propagated from a later cache boundary."""

        captured: dict[str, torch.Tensor] = {}
        for name, gradient in cotangents.items():
            value = gradient.detach()
            if self.storage_device is not None:
                value = value.to(device=self.storage_device, copy=True)
            else:
                value = value.clone()
            captured[str(name)] = value
        if not captured:
            return
        existing = self._cotangents.get(identity)
        if existing is None:
            self._cotangents[identity] = captured
            return
        if tuple(existing) != tuple(captured):
            raise ValueError("propagated prefix cotangent layout changed for one boundary")
        for name, gradient in captured.items():
            previous = existing[name]
            if previous.shape != gradient.shape or previous.dtype != gradient.dtype:
                raise ValueError(f"propagated prefix cotangent geometry changed for {name}")
            existing[name] = previous + gradient

    def discard(self, identity: QwenPrefixBoundaryIdentity) -> None:
        self._cotangents.pop(identity, None)

    def clear(self) -> None:
        self._cotangents.clear()

    def apply_recomputed_vjp(
            self,
            recomputed_boundaries: Sequence[QwenPrefixBoundary],
            *,
            clear: bool = True,
    ) -> None:
        """Apply all boundary cotangents to one connected recomputation graph.

        Passing every evolving boundary in a single call is important: later
        boundaries may depend on earlier ones, and autograd must see those
        dependencies when summing the tuple VJP.
        """

        recomputed_by_identity: dict[
            QwenPrefixBoundaryIdentity,
            QwenPrefixBoundary,
        ] = {}
        for boundary in recomputed_boundaries:
            if boundary.identity in recomputed_by_identity:
                raise ValueError("duplicate recomputed prefix boundary identity")
            recomputed_by_identity[boundary.identity] = boundary

        expected = set(self._cotangents)
        actual = set(recomputed_by_identity)
        if expected != actual:
            raise ValueError(
                "recomputed prefix boundaries do not match captured cotangents: "
                f"missing={sorted(expected - actual, key=repr)} "
                f"unexpected={sorted(actual - expected, key=repr)}"
            )

        outputs: list[torch.Tensor] = []
        cotangents: list[torch.Tensor] = []
        for identity, captured in self._cotangents.items():
            recomputed = recomputed_by_identity[identity].tensor_mapping()
            if tuple(recomputed) != tuple(captured):
                raise ValueError(
                    f"recomputed prefix cache layout changed at {identity}"
                )
            for name, gradient in captured.items():
                output = recomputed[name]
                if not output.requires_grad:
                    raise ValueError(
                        f"recomputed prefix cache tensor has no grad_fn: {name}"
                    )
                if (
                        output.shape != gradient.shape
                        or output.dtype != gradient.dtype
                ):
                    raise ValueError(
                        f"recomputed prefix cache geometry changed for {name}"
                    )
                outputs.append(output)
                cotangents.append(gradient.to(device=output.device))

        torch.autograd.backward(outputs, grad_tensors=cotangents)
        if clear:
            self._cotangents.clear()


@dataclass(frozen=True, slots=True)
class QwenPrefixReplayTransition:
    """One initial-prefix or incremental-prefix replay in an optimizer window."""

    output_identity: QwenPrefixBoundaryIdentity
    batch: GuiTextPairBatch
    input_identity: QwenPrefixBoundaryIdentity | None = None

    def __post_init__(self) -> None:
        if int(self.batch.input_ids.shape[0]) != 1:
            raise ValueError("prefix replay transition batch size must be 1")
        expected_delta = int(self.output_identity.token_count) - (
            0 if self.input_identity is None else int(self.input_identity.token_count)
        )
        if expected_delta <= 0:
            raise ValueError("prefix replay transition must advance the token boundary")
        if int(self.batch.attention_mask.sum().item()) != expected_delta:
            raise ValueError(
                "prefix replay transition token count does not match its identities: "
                f"batch={int(self.batch.attention_mask.sum().item())} expected={expected_delta}"
            )
        if self.input_identity is not None:
            if self.input_identity.segment_id != self.output_identity.segment_id:
                raise ValueError("prefix replay transition cannot cross compact/session segments")
            if self.input_identity.parameter_version != self.output_identity.parameter_version:
                raise ValueError("prefix replay transition cannot cross parameter versions")


class QwenPrefixVJPWindow:
    """CPU-offloaded cache cotangents plus reverse transition replay metadata."""

    def __init__(self, *, parameter_version: int) -> None:
        if int(parameter_version) < 0:
            raise ValueError("parameter_version cannot be negative")
        self.parameter_version = int(parameter_version)
        self.cotangents = QwenPrefixCotangentAccumulator(
            storage_device="cpu",
            require_all_grads=True,
        )
        self._archived_boundaries: dict[
            QwenPrefixBoundaryIdentity,
            QwenPrefixBoundary,
        ] = {}
        self._transitions: dict[
            QwenPrefixBoundaryIdentity,
            QwenPrefixReplayTransition,
        ] = {}

    @property
    def boundary_count(self) -> int:
        return len(self._archived_boundaries)

    @property
    def transition_count(self) -> int:
        return len(self._transitions)

    def leaf_for_cache(
            self,
            cache: QwenContinuousCache,
            identity: QwenPrefixBoundaryIdentity,
            *,
            archive_for_transition: bool = True,
    ) -> QwenPrefixBoundary:
        if identity.parameter_version != self.parameter_version:
            raise ValueError("prefix cache boundary belongs to another parameter version")
        numerical = extract_qwen_prefix_boundary(cache, identity)
        return self.leaf_for_boundary(
            numerical,
            archive_for_transition=archive_for_transition,
        )

    def leaf_for_boundary(
            self,
            numerical: QwenPrefixBoundary,
            *,
            archive_for_transition: bool = True,
    ) -> QwenPrefixBoundary:
        identity = numerical.identity
        if identity.parameter_version != self.parameter_version:
            raise ValueError("prefix cache boundary belongs to another parameter version")
        if archive_for_transition:
            archived = self._archived_boundaries.get(identity)
            if archived is None:
                self._archived_boundaries[identity] = numerical.detached_cpu_copy()
            else:
                current = numerical.tensor_mapping()
                previous = archived.tensor_mapping()
                if tuple(current) != tuple(previous):
                    raise ValueError("prefix cache tensor layout changed for one archived boundary")
                for name in current:
                    if current[name].shape != previous[name].shape or current[name].dtype != previous[name].dtype:
                        raise ValueError(f"prefix cache geometry changed for archived tensor {name}")
        # ``extract_qwen_prefix_boundary`` already returned private clones, so
        # they can become leaves in place after the CPU archive is complete.
        return QwenPrefixBoundary(
            identity=identity,
            tensors=tuple(
                (name, tensor.detach().requires_grad_(True))
                for name, tensor in numerical.tensors
            ),
        )

    def record_transition(self, transition: QwenPrefixReplayTransition) -> None:
        if transition.output_identity.parameter_version != self.parameter_version:
            raise ValueError("prefix replay transition belongs to another parameter version")
        previous = self._transitions.get(transition.output_identity)
        if previous is not None and previous is not transition:
            raise ValueError("multiple transitions produce the same prefix boundary")
        self._transitions[transition.output_identity] = transition

    def capture_leaf_grads(self, boundary: QwenPrefixBoundary) -> None:
        self.cotangents.capture_leaf_grads(boundary)

    def apply_reverse_vjp(
            self,
            recompute: Callable[
                [QwenPrefixReplayTransition, QwenPrefixBoundary | None],
                QwenPrefixBoundary,
            ],
            *,
            device: torch.device | str,
    ) -> None:
        """Replay each transition once in reverse, never each sample's full history."""

        while self.cotangents.identities:
            # Child boundaries always have larger token coordinates within one
            # segment, so processing the furthest boundary first accumulates
            # every downstream contribution before its parent VJP.
            identity = max(
                self.cotangents.identities,
                key=lambda value: (value.segment_id, value.token_count, value.history_count),
            )
            transition = self._transitions.get(identity)
            if transition is None:
                raise RuntimeError(f"missing prefix replay transition for {identity}")

            base_leaf: QwenPrefixBoundary | None = None
            if transition.input_identity is not None:
                archived_base = self._archived_boundaries.get(transition.input_identity)
                if archived_base is None:
                    raise RuntimeError(
                        f"missing archived input boundary for {transition.input_identity}"
                    )
                base_leaf = QwenPrefixBoundary(
                    identity=archived_base.identity,
                    tensors=tuple(
                        (
                            name,
                            tensor.to(device=torch.device(device)).detach().requires_grad_(True),
                        )
                        for name, tensor in archived_base.tensors
                    ),
                )

            recomputed = recompute(transition, base_leaf)
            output_mapping = recomputed.tensor_mapping()
            gradients = self.cotangents.cotangents_for(identity, like=output_mapping)
            if tuple(output_mapping) != tuple(gradients):
                raise ValueError("recomputed prefix cache layout changed during reverse VJP")
            torch.autograd.backward(
                tuple(output_mapping.values()),
                grad_tensors=tuple(gradients.values()),
            )
            self.cotangents.discard(identity)

            if base_leaf is not None:
                missing_base_grads = tuple(
                    name for name, tensor in base_leaf.tensors if tensor.grad is None
                )
                if missing_base_grads:
                    raise RuntimeError(
                        "prefix transition kernel did not propagate cache-state gradients: "
                        f"{missing_base_grads}"
                    )
                propagated = {
                    name: cast(torch.Tensor, tensor.grad)
                    for name, tensor in base_leaf.tensors
                }
                self.cotangents.add_cotangents(base_leaf.identity, propagated)
                del propagated

            # Only one transition graph may remain live on the GPU.  Parameter
            # .grad survives; cache outputs/leaves and moved cotangents do not.
            del recomputed
            del output_mapping
            del gradients
            del base_leaf

        self._archived_boundaries.clear()
        self._transitions.clear()


def abort_parameter_execution(
        execution: ParameterBucketExecution,
        primary_error: BaseException,
        *,
        context: str,
) -> None:
    # 参数回收是异常清理动作；失败只能附加诊断，不能替换原始计算或 Cache 错误。
    try:
        execution.__exit__(
            type(primary_error),
            primary_error,
            primary_error.__traceback__,
        )
    except BaseException as cleanup_error:
        primary_error.add_note(f"{context} parameter cleanup also failed: {cleanup_error}")
        LOG.error(
            "参数执行异常清理失败 | 场景：%s | 错误：%s",
            context,
            cleanup_error,
            exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
        )


@dataclass(frozen=True, slots=True)
class QwenLoraResidentTrainingLoopResult:
    # model_path 是 Qwen 模型目录。
    model_path: Path
    # device 是训练 loop 使用的设备。
    device: str
    # dtype 是模型权重/激活 dtype。
    dtype: str
    # seq_len 是输入序列长度 T。
    seq_len: int
    # batch_size 是 batch 行数 B。
    batch_size: int
    # steps 是本 loop 实际训练 step 数。
    steps: int
    # losses 是每个 step 的 loss 序列。
    losses: tuple[float, ...]
    # metrics_path 是训练 metrics JSONL 路径。
    metrics_path: Path | None
    # resident_parameter_load_stats 是 LoRA、Qwen 非主干模块和 GUI 自有模块的加载统计。
    resident_parameter_load_stats: ResidentParameterLoadStats
    # backbone_resident 是冻结主干 CPU master/resident 统计。
    backbone_resident: ResidentWindowStats
    # resident_update_params 是 resident optimizer 最近一次更新的参数元素数。
    resident_update_params: int
    # resident_optimizer_state_tensors 是 resident optimizer 状态张量数。
    resident_optimizer_state_tensors: int
    # resident_optimizer_state_numel 是 resident optimizer 状态总元素数。
    resident_optimizer_state_numel: int
    # qat_materialized_tensors 是 QAT materialize 张量数。
    qat_materialized_tensors: int
    # qat_materialized_params 是 QAT materialize 参数元素数。
    qat_materialized_params: int
    # cuda_peak_allocated_bytes 是 PyTorch allocator 峰值分配。
    cuda_peak_allocated_bytes: int
    # cuda_allocated_after_close_bytes 是清理后的 PyTorch allocator 分配。
    cuda_allocated_after_close_bytes: int

@dataclass(slots=True)
class QwenLoraResidentTrainingRuntime:
    """持有一次生产训练任务共享的模型、参数存储、优化器和 resident 传输资源。"""

    # model_path 是本次生产训练使用的 Qwen 模型目录。
    model_path: Path

    # resolved_device 是训练真实运行设备。
    resolved_device: torch.device

    # dtype 是设备侧模型参数和激活 dtype。
    dtype: torch.dtype

    # schedule 是预算解析后的最终 resident bucket/checkpoint 配置。
    schedule: TrainingScheduleConfig

    # model 是已经挂载 LoRA 且加载 resident 非主干参数的 GUI VLA 模型。
    model: GuiVLAModel

    # lora_summary 记录 LoRA rank、模块路径和参数量。
    lora_summary: QwenQkvLoRAAttachSummary | LoRAAttachSummary

    # trainability 记录冻结主干、训练 LoRA 和非主干参数后的参数分布。
    trainability: TrainabilitySummary

    # resident_parameter_store 只保存可训练 LoRA/非主干参数的 CPU FP32 master。
    resident_parameter_store: CpuMasterParameterStore

    # resident_parameter_load_stats 保存上述参数的加载、补齐和 Materialize 统计。
    resident_parameter_load_stats: ResidentParameterLoadStats

    # resident_trainable_modules 是需要训练并常驻设备的模块集合。
    resident_trainable_modules: torch.nn.ModuleDict

    # resident_optimizer 是全部 resident 训练参数对应的 CPU AdamW 优化器。
    resident_optimizer: CpuResidentOptimizer

    # backbone_store 是冻结 Qwen 主干的 CPU bucket store。
    backbone_store: CpuMasterParameterStore

    # frozen_passthrough_store 保存本地模型不实例化但导出时必须原样保留的 Qwen 冻结权重，例如 MTP。
    frozen_passthrough_store: CpuMasterParameterStore | None

    # backbone_store_stats 是冻结主干 CPU bucket store 的加载统计。
    backbone_store_stats: ResidentWindowStats

    # qat_post_materialize_hook 是 routed expert materialize 后处理钩子；未启用 QAT 时为 None。
    qat_post_materialize_hook: RoutedExpertQATMaterializeHook | None

    # backbone_resident_manager 负责冻结主干参数 bucket 的 H2D、prefetch 和 evict。
    backbone_resident_manager: ParameterBucketResidentManager

    # 固定的逐层大小 GPU 空间及配套 pinned staging；容量只由 R 与真实层布局派生。
    parameter_transfer_pool: LayerParameterTransferPool

    # qwen_layer_types_by_index 按 decoder layer 下标缓存 attention 类型，避免每个 segment 重复读取。
    qwen_layer_types_by_index: tuple[str, ...]

    # continuous_kv_pool 在 Runtime 构造期按数据集上限一次性分配，训练期间只复用其中的 Block。
    continuous_kv_pool: FullAttentionKVBlockPool | None = field(repr=False)

    # continuous_linear_cache_pool 固定持有两套单行状态槽和最大 Micro Batch 工作区。
    continuous_linear_cache_pool: QwenLinearAttentionCachePool | None = field(repr=False)

    # frozen_resident_store 保存无需 FP32 master/moment 的常驻冻结输入/输出 base 权重。
    frozen_resident_store: CpuMasterParameterStore | None = field(default=None, repr=False)
    # Production cache state lives on CPU; two bounded arenas serve R layers.
    streaming_cache: Any | None = field(default=None, repr=False)
    # Physical model-parameter .grad storage only. Not a KV/cache-state arena,
    # registered model buffer, checkpoint weight or optimizer identity field.
    resident_gradient_arena: Any | None = field(default=None, repr=False, kw_only=True)
    # Owns in-place registrations of existing frozen CPU storage. External
    # registrations are not managed by Torch's caching host allocator.
    frozen_host_registration_owner: Any | None = field(default=None, repr=False, kw_only=True)

    # _closed 防止 schedule 和异常路径重复释放资源。
    _closed: bool = False

    def close(self) -> None:
        # close 需要幂等，schedule 正常结束和异常 finally 都可能调用。
        if self._closed:
            # 资源已经释放时直接返回，避免重复关闭线程池或释放同一个 transfer slot。
            return

        # cleanup_errors 保存各资源的关闭异常；单项失败不能阻止后续资源释放。
        cleanup_errors: list[tuple[str, BaseException]] = []

        def run_cleanup(name: str, callback: Callable[[], None]) -> bool:
            # 每个清理动作独立执行，并保留原异常作为最终错误原因。
            try:
                # callback 是一个无参数资源释放动作。
                callback()
                return True
            except BaseException as exc:
                # 保存阶段名和原异常，继续释放后续相互独立的资源。
                cleanup_errors.append((name, exc))
                return False

        # backbone_resident_manager 先释放冻结主干 active/prefetched 参数 bucket。
        producers_closed = run_cleanup("resident_manager", self.backbone_resident_manager.close)

        # manager 归还全部 slot 后，释放固定 GPU slot ring 和 pinned staging ring。
        producers_closed = run_cleanup("parameter_transfer_pool", self.parameter_transfer_pool.close) and producers_closed

        if self.resolved_device.type == "cuda":
            # resident 参数回灌使用当前 CUDA stream；释放其 staging/参数引用前必须等待全部设备工作完成。
            producers_closed = run_cleanup("cuda_synchronize", lambda: torch.cuda.synchronize(self.resolved_device)) and producers_closed

        def close_continuous_kv_pool() -> None:
            # Runtime close 发生在训练 Forward/Backward 完成后，可统一撤销仍残留的 Block 所有权记录。
            allocated_blocks = 0
            if self.continuous_kv_pool is not None:
                allocated_blocks = int(self.continuous_kv_pool.allocated_block_count)
                self.continuous_kv_pool.reset_allocator()
            # 解除 Runtime 对 keys/values Storage 的引用，后续 empty_cache 才能真正归还空闲显存。
            self.continuous_kv_pool = None
            if allocated_blocks:
                raise RuntimeError(
                    "continuous KV pool still owned blocks at runtime close: "
                    f"allocated={allocated_blocks}"
                )

        # KV Pool 的 keys/values 是 Runtime 级持久显存；全部 CUDA 工作完成后再执行统一关闭。
        if self.streaming_cache is not None:
            producers_closed = run_cleanup("streaming_cache", self.streaming_cache.close) and producers_closed
        producers_closed = run_cleanup("continuous_kv_pool", close_continuous_kv_pool) and producers_closed

        def close_continuous_linear_cache_pool() -> None:
            # Linear State Storage 同样由 Runtime 持有；关闭时解除最后一层长期引用。
            if self.continuous_linear_cache_pool is not None:
                self.continuous_linear_cache_pool.reset()
            self.continuous_linear_cache_pool = None

        # Linear Cache Pool 不持有异步事件，CUDA 同步后可直接清零并解除引用。
        producers_closed = run_cleanup("continuous_linear_cache_pool", close_continuous_linear_cache_pool) and producers_closed

        # CPU AdamW 线程池关闭后，不再有线程访问 master/moment storage。
        producers_closed = run_cleanup("resident_optimizer", self.resident_optimizer.close) and producers_closed
        if self.frozen_host_registration_owner is not None:
            if producers_closed:
                released = run_cleanup("frozen_host_registration", self.frozen_host_registration_owner.close)
                if not released:
                    run_cleanup("frozen_host_registration_quarantine", self.frozen_host_registration_owner.quarantine)
                producers_closed = released and producers_closed
            else:
                run_cleanup("frozen_host_registration_quarantine", self.frozen_host_registration_owner.quarantine)
                LOG.warning("冻结CPU权重注册保留：生产者或DMA清理未完成，不能注销或释放原存储")
        if self.resident_gradient_arena is not None:
            # closed may mean a quarantined failed close, not released storage.
            # Always retry close once every producer/drain has succeeded.
            if producers_closed:
                run_cleanup("resident_gradient_arena", self.resident_gradient_arena.close)
            else:
                run_cleanup("resident_gradient_arena_quarantine", self.resident_gradient_arena.quarantine)
                LOG.warning("常驻参数梯度连续区保留：生产者或梯度传输清理未完成，可重试关闭")

        # 驱逐 resident 训练参数，释放 embedding/norm/lm_head/LoRA/视觉模块等显存。
        run_cleanup(
            "resident_parameters",
            lambda: self.resident_parameter_store.evict_from_model(
                self.model,
                self.resident_parameter_store.names,
            ),
        )
        if self.frozen_resident_store is not None:
            run_cleanup(
                "frozen_resident_parameters",
                lambda: self.frozen_resident_store.evict_from_model(
                    self.model,
                    self.frozen_resident_store.names,
                ),
            )

        if self.resolved_device.type == "cuda":
            # 参数引用解除后再归还 caching allocator 的空闲块。
            run_cleanup("cuda_empty_cache", torch.cuda.empty_cache)

        if cleanup_errors:
            # 不提交 _closed，允许调用方重试仍未成功的 manager/slot/stream 清理。
            failed_stages = ", ".join(name for name, _exc in cleanup_errors)
            raise RuntimeError(f"Training runtime cleanup failed: {failed_stages}") from cleanup_errors[0][1]

        # 所有清理阶段均成功后才提交关闭状态；此前失败路径保持可重试。
        self._closed = True


def resolve_runtime_training_mode(model_path, training_mode, reset_optimizer_on_mode_change=False):
    from guipilot.model_training_mode import normalize_training_mode, resolve_saved_training_mode
    if not isinstance(reset_optimizer_on_mode_change, bool):
        raise TypeError("reset_optimizer_on_mode_change must be a bool")
    source_config_path = Path(model_path)/"config.json"
    source_payload = json.loads(source_config_path.read_text(encoding="utf-8")) if source_config_path.exists() else {}
    source_mode = resolve_saved_training_mode(source_payload)
    requested_mode = normalize_training_mode(training_mode) if training_mode is not None else source_mode
    changed_mode = isinstance(source_payload.get("guipilot_training"), dict) and requested_mode != source_mode
    return requested_mode, source_mode, changed_mode


def restore_runtime_optimizer(optimizer, model_path, *, inherit_optimizer=True, compatible=False):
    if not isinstance(inherit_optimizer, bool):
        raise TypeError("inherit_optimizer must be a bool")
    if not inherit_optimizer:
        if optimizer.checkpoint_step != 0:
            raise RuntimeError("Fresh optimizer selection requires a newly constructed zero-state Adam optimizer")
        optimizer.optimizer_inheritance_summary = {"inherited": False, "source": str(model_path), "reason": "user_disabled"}
    else:
        if compatible:
            optimizer.load_checkpoint_from_model_dir(model_path, compatible=True)
        else:
            optimizer.load_checkpoint_from_model_dir(model_path)
    optimizer.inherit_optimizer = inherit_optimizer


def build_qwen_lora_resident_training_runtime(
        *,
        model_path: str | Path,
        requested_schedule: TrainingScheduleConfig,
        device: torch.device | str,
        dtype: torch.dtype,
        learning_rate: float,
        qat_routed_experts: bool,
        max_context_tokens: int,
        lora_rank: int,
        lora_recipe: LoRARecipe | None = None,
        native_vision_checkpointing: bool = True,
        frozen_compute: str = "mxfp8",
        pinned_frozen_parameter_bytes: int = DEFAULT_PINNED_FROZEN_PARAMETER_BYTES,
        training_mode: str | None = None,
        action_representation: str | None = None,
        reset_optimizer_on_mode_change: bool = False,
        inherit_optimizer: bool = True,
) -> QwenLoraResidentTrainingRuntime:
    """构造一次生产训练共享的模型、CPU master、优化器、传输池和冻结主干 manager。

    ``requested_schedule.max_resident_layers`` 是唯一的主干驻留设置，checkpoint
    段宽与其相等。冻结权重按层连续存储，复用空间按真实层大小规划，不再由 GiB
    预算推导统一桶槽数。
    ``pinned_frozen_parameter_bytes`` 控制冻结参数、视觉和文本重算边界共享预算，不包含优化器已实际
    分配的梯度与 reload staging storage。``lora_rank`` 是 attention role 的兼容入口，
    完整角色宽度由 ``lora_recipe`` 控制，
    ``qat_routed_experts`` 决定是否在冻结 expert materialize 后执行 W4A16 fake quant。
    """

    gradient_arena_requested = resident_parameter_gradient_arena_requested()
    if not isinstance(inherit_optimizer, bool):
        raise TypeError("inherit_optimizer must be a bool")
    from guipilot.model_training_mode import history_images_enabled
    requested_mode, source_mode, changed_mode = resolve_runtime_training_mode(
        model_path, training_mode, reset_optimizer_on_mode_change)
    # Model geometry is authoritative.  The caller supplies runtime knobs, not
    # a second hard-coded copy of layer count/type metadata.
    resolved_model_path = Path(model_path)
    model_spec = ModelSpec.from_model_path(resolved_model_path)
    requested_schedule = replace(
        requested_schedule,
        num_layers=int(model_spec.num_layers),
        layer_types=tuple(model_spec.layer_types),
    )
    requested_schedule.validate()

    # learning_rate 必须在创建大模型和 CPU optimizer 之前完成校验，避免无效配置触发高成本初始化。
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    # lora_rank 是 attention role 的兼容值，非正值无法构造有效 adapter。
    if lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    if not isinstance(native_vision_checkpointing, bool):
        raise TypeError("native_vision_checkpointing must be a bool")

    # KV Pool 容量在 Runtime 构造期固定，所有数据集上限必须在创建模型前完成校验。
    for name, value in (
            ("max_context_tokens", max_context_tokens),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")

    # pinned 冻结参数预算允许为 0，但负数没有物理含义。
    if pinned_frozen_parameter_bytes < 0:
        raise ValueError("pinned_frozen_parameter_bytes cannot be negative")

    # resolved_device 标准化设备。
    resolved_device = resolve_device(device)

    # ------------------------------- 核验训练设备与算子 -------------------------------
    from guipilot.training.frozen_compute import validate_backend
    # CPU is only used for the small reference harness; no CUDA fallback.
    if resolved_device.type == "cuda":
        validate_backend(frozen_compute, resolved_device, model_spec)
        if dtype != torch.bfloat16:
            raise ValueError("MXFP8 training requires BF16 activation storage")

    # CUDA 路径检查训练算子并重置显存统计；这是整个 schedule 生命周期的一次性操作。
    if resolved_device.type == "cuda":
        # require_training_operator_stack 确认 flash-attn/Triton/Liger 等生产 CUDA 算子可用。
        require_training_operator_stack(
            require_qwen_linear_attention="linear_attention" in model_spec.layer_types,
            require_grouped_moe=model_spec.adapter.feed_forward_kind == "moe",
        )

        # 清理上一次同进程运行遗留的空闲 allocator block，避免影响本次初始化基线。
        torch.cuda.empty_cache()

        # 峰值统计从本次 Runtime 生命周期重新计数。
        torch.cuda.reset_peak_memory_stats(resolved_device)

    # ------------------------------- 注册构建失败清理栈 -------------------------------
    # build_cleanup 只在 runtime 构造失败时执行；成功后通过 pop_all 把资源所有权交给 runtime。
    with (ExitStack() as build_cleanup):
        build_producers_closed = True

        def register_cleanup(
                name: str, callback: Callable[[], None], *, drains_gradient_arena: bool = False,
        ) -> None:
            # 构建失败的清理不能覆盖原始初始化异常，因此单项失败只写日志并继续。
            def run_cleanup() -> None:
                nonlocal build_producers_closed
                try:
                    # callback 释放当前阶段已经创建成功的资源。
                    callback()
                except BaseException:
                    if drains_gradient_arena:
                        build_producers_closed = False
                    # 清理异常写日志但不向上抛出，保留真正的 Runtime 初始化异常。
                    LOG.exception("训练 Runtime 构建失败后的资源清理异常 | 阶段：%s", name)

            # ExitStack 按注册逆序执行，调用处按资源依赖顺序注册即可得到正确释放顺序。
            build_cleanup.callback(run_cleanup)

        if resolved_device.type == "cuda":
            # 最先注册所以最后执行，确保参数引用解除后再归还 allocator 空闲块。
            register_cleanup("cuda_empty_cache", torch.cuda.empty_cache)

        # ------------------------------- 构造 Meta 模型与 LoRA -------------------------------

        # 构造统一 meta 模型；Qwen、openpilot_like 视觉模块和 bridge 后续由加载/驻留流程整体 materialize。
        training_model = GuiVLAModel.from_config_on_meta(model_path=resolved_model_path,
            **({"training_mode": requested_mode} if training_mode is not None else {}),
            **({"action_representation":action_representation} if action_representation is not None else {}))
        if training_mode is not None and getattr(training_model.config, "training_mode", requested_mode) != requested_mode:
            raise ValueError("Constructed model training mode differs from the requested runtime mode")
        training_model.qwen.model.visual.gradient_checkpointing = bool(
            native_vision_checkpointing
        )

        # Partition old/new input rows and attach the versioned role-specific
        # adapter recipe.  The scalar CLI rank remains a compatibility
        # override for the attention role only.
        lora_recipe = lora_recipe or LoRARecipe(attention_rank=int(lora_rank))
        if int(lora_recipe.attention_rank) != int(lora_rank):
            raise ValueError(
                "lora_rank compatibility value must match recipe.attention_rank"
            )
        lora_attach_summary = configure_gui_training_modules(
            training_model,
            recipe=lora_recipe,
        )

        # Prefix cache VJP recomputes transitions at the window boundary; a
        # stochastic prefix would require recording per-transition RNG masks.
        require_deterministic_prefix_vjp_replay(training_model)

        # 生产策略冻结 Qwen base 主干，只训练 LoRA 和非主干常驻参数。
        trainability_summary = set_trainability_for_lora_resident_training(training_model,
            training_mode=requested_mode if training_mode is not None else None)

        # -------- 加载 Resident 训练参数, 包括CPU fp32 和 GPU bf16 -------------------------------

        # 加载 LoRA、Qwen 非主干模块和 GUI 自有模块，并保留本次读取的 source manifest。
        phase_mode = os.environ.get("GUIPILOT_PHASE_STREAMING", "1")
        if phase_mode not in ("0", "1"):
            raise ValueError("GUIPILOT_PHASE_STREAMING must be 0 or 1")
        stream_phases = (resolved_device.type == "cuda" and phase_mode == "1"
                         and native_vision_checkpointing and output_head_training_kind(training_model) == "native_frozen"
                         and getattr(training_model.qwen.model.visual, "uses_visual_lora", False)
                         and model_spec.adapter.feed_forward_kind != "moe"
                         and getattr(training_model.config, "training_mode", None) == "joint")
        phase_args = {"host_parameters": True} if stream_phases else {}
        resident_parameter_load = load_qwen_resident_parameters(
            training_model,
            **phase_args,
            model_path=resolved_model_path,
            device=resolved_device,
            dtype=dtype,
            allow_missing_history_initialization=changed_mode and not history_images_enabled(source_mode)
                and history_images_enabled(requested_mode),
        )

        # 构造失败时把已经 materialize 的 resident 参数恢复为 meta，立即释放其设备 storage。
        def evict_loaded_resident_parameters() -> None:
            resident_parameter_load.store.evict_from_model(
                training_model,
                resident_parameter_load.store.names,
            )
            frozen_resident_store = getattr(resident_parameter_load, "frozen_store", None)
            if frozen_resident_store is not None:
                frozen_resident_store.evict_from_model(
                    training_model,
                    frozen_resident_store.names,
                )

        register_cleanup(
            "resident_parameters",
            evict_loaded_resident_parameters,
        )

        # Attach only after actual trainable device Parameters exist, but
        # before the CPU optimizer's cleanup registration. The reverse failure
        # stack then drains/closes the optimizer before the grad storage owner.
        resident_gradient_arena = build_resident_parameter_gradient_arena(
            training_model, device=resolved_device, requested=gradient_arena_requested and not stream_phases,
        )
        if resident_gradient_arena is not None:
            def close_built_gradient_arena() -> None:
                if build_producers_closed:
                    resident_gradient_arena.close()
                else:
                    # A caller may drop a failed build immediately. Retain
                    # storage globally until the unknown readers are drained.
                    resident_gradient_arena.quarantine()
                    LOG.warning("常驻参数梯度连续区保留：构建清理未完成，需排空传输后重试关闭")

            register_cleanup("resident_gradient_arena", close_built_gradient_arena)
            LOG.info(
                "常驻参数梯度连续区 | 启用：是（启动预绑定）| 空间：%.3f MiB | 有效梯度：%.3f MiB | 参数张量：%d | dtype空间数：%d",
                resident_gradient_arena.allocated_bytes / 1024**2,
                resident_gradient_arena.logical_bytes / 1024**2,
                resident_gradient_arena.parameter_count, resident_gradient_arena.storage_count,
            )
        else:
            LOG.info("常驻参数梯度连续区 | 启用：否%s",
                     "（当前非CUDA设备，保持原行为）" if gradient_arena_requested else "（已显式关闭）")

        # Pre-register a deferred owner cleanup BEFORE every producer/drain.
        # ExitStack reverses registration order: even late sync/optimizer
        # cleanup failures must be known before deciding whether A may unpin.
        frozen_host_registration_owner = None

        def close_built_host_registration() -> None:
            if frozen_host_registration_owner is None:
                return
            if build_producers_closed:
                frozen_host_registration_owner.close()
            else:
                frozen_host_registration_owner.quarantine()
                LOG.warning("冻结CPU权重注册保留：构建清理未完成，需排空DMA后重试")

        register_cleanup("frozen_host_registration", close_built_host_registration,
                         drains_gradient_arena=True)

        # ------------------------------- 构建 Resident CPU 优化器 -------------------------------

        # 非主干模块默认训练，并复用加载阶段创建的 CPU master store。
        # 包括梯度 bf16 CPU空间 和 主参数fp32 --> bf16 的 stage CPU空间
        resident_trainable_modules, resident_optimizer = prepare_resident_training(
            training_model,
            **phase_args,
            device=resolved_device,
            dtype=dtype,
            learning_rate=learning_rate,
            resident_parameter_store=resident_parameter_load.store,
            resident_gradient_arena=resident_gradient_arena,
        )
        # optimizer 可能持有线程池和 pinned gradient/reload storage，后续任一步失败都必须关闭。
        register_cleanup("resident_optimizer", resident_optimizer.close, drains_gradient_arena=True)

        # The CLI save callback intentionally receives stores/optimizer rather
        # than the live model.  Carry the versioned reconstruction schema on
        # the optimizer so every artifact exporter writes identical metadata.
        resident_optimizer.artifact_config_fragment = build_guipilot_training_artifact_config(
            training_model,
            lora_recipe=lora_recipe,
            model_spec=model_spec,
        )
        resident_optimizer.frozen_resident_store = getattr(
            resident_parameter_load,
            "frozen_store",
            None,
        )

        if resolved_device.type == "cuda":
            # 逆序执行时该同步位于 transfer pool 之后、optimizer 和 resident 参数之前。
            register_cleanup(
                "cuda_synchronize", lambda: torch.cuda.synchronize(resolved_device),
                drains_gradient_arena=True,
            )

        # 项目导出目录存在 optimizer index 时原位恢复 moment；原生 Qwen 目录没有该文件，AdamW 从 0 开始。
        restore_runtime_optimizer(resident_optimizer, resolved_model_path,
            inherit_optimizer=inherit_optimizer, compatible=changed_mode)
        LOG.info("优化器继承 | 选择：%s | 状态：%s", inherit_optimizer,
            getattr(resident_optimizer, "optimizer_inheritance_summary", {}))

        # ------------------------------- 加载冻结主干 CPU Store -------------------------------

        # backbone_store 在 runtime 内部加载，外层只传 resume/base 来源，不提前创建主干 store。
        backbone_store, frozen_passthrough_store, backbone_store_stats = (
            load_frozen_backbone_store_from_source(
                training_model=training_model,
                model_path=resolved_model_path,
                dtype=dtype,
                model_manifest=resident_parameter_load.source_manifest,
            )
        )

        # ------------------------------- 派生最终训练调度 -------------------------------

        # R 同时控制完整层驻留数与重算段宽；CPU 布局必须已经是一层一块。
        resolved_schedule = derive_layer_resident_schedule(
            requested_schedule=requested_schedule,
            backbone_store=backbone_store,
        )

        # 派生后再次校验，保证 manager 看到的是最终生产 schedule。
        resolved_schedule.validate()

        # 输出最终派生的 resident 配置，供 GUI/日志确认实际训练运行参数。
        residency_layout = plan_layer_residency(
            backbone_store, max_resident_layers=resolved_schedule.max_resident_layers,
        )
        LOG.info(
            "训练调度 | 最大常驻层数 R：%d | checkpoint 段宽：%d | 冻结参数空间：%.3f GiB | 各层空间 MiB：%s",
            resolved_schedule.max_resident_layers,
            resolved_schedule.checkpoint_recompute_layers,
            sum(residency_layout.slot_capacities_bytes) / 1024 ** 3,
            ", ".join(f"{size / 1024 ** 2:.3f}" for size in residency_layout.slot_capacities_bytes),
        )

        # ------------------------------- 规划冻结主干锁页内存 -------------------------------

        # CUDA 训练在 runtime 内部对冻结主干 CPU bucket store 做 pinned host 参数规划。
        if resolved_device.type == "cuda":
            from guipilot.training.activation_depot import checkpoint_budget
            pinned_backbone_budget_bytes = resolve_pinned_host_parameter_budget(
                backbone_store,
                pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes - checkpoint_budget(
                    pinned_frozen_parameter_bytes),
            )

            # Register existing A in place: no replacement, payload copy or
            # host-allocator power-of-two allocation for these masters.
            frozen_host_registration_owner = register_frozen_host_parameter_plan(
                backbone_store,
                resolved_schedule=resolved_schedule,
                pinned_backbone_budget_bytes=pinned_backbone_budget_bytes,
                device=resolved_device,
            )

        # qat_post_materialize_hook 只在 routed expert QAT 开启时创建，普通训练保持 None。
        qat_post_materialize_hook = (
            build_routed_expert_qat_post_materialize_hook()
            if qat_routed_experts
            else None
        )

        # ------------------------------- 构建冻结主干传输与驻留资源 -------------------------------

        # parameter_transfer_pool 是共享 H2D 参数 staging/prefetch slot，整个 schedule 生命周期复用。
        parameter_transfer_pool = build_shared_parameter_transfer_pool(
            training_model,
            backbone_store,
            resolved_schedule=resolved_schedule,
            target_device=resolved_device,
            **({"defer_storage": True} if stream_phases else {}),
        )

        # pool 持有固定 GPU 参数 slot ring 和 pinned staging ring，manager 构造失败时也必须释放。
        register_cleanup("parameter_transfer_pool", parameter_transfer_pool.close, drains_gradient_arena=True)

        # backbone_resident_manager 负责按运行 chunk materialize/evict 冻结 Qwen 层参数。
        backbone_resident_manager = build_qwen_parameter_bucket_resident_manager(
            training_model,
            model_path=resolved_model_path,
            model_manifest=resident_parameter_load.source_manifest,
            resolved_schedule=resolved_schedule,
            target_device=resolved_device,
            backbone_store=backbone_store,
            post_materialize_hook=qat_post_materialize_hook,
            parameter_transfer_pool=parameter_transfer_pool,
        )

        # manager 可能持有 active/prefetched bucket，必须在 transfer pool 之前关闭。
        register_cleanup("resident_manager", backbone_resident_manager.close, drains_gradient_arena=True)

        # qwen_layer_types_by_index 按层下标缓存 attention 类型，训练 segment 和 KV 规划反复使用。
        qwen_layer_types_by_index = qwen_layer_types(training_model.qwen.model.language_model)
        if qwen_layer_types_by_index != tuple(model_spec.layer_types):
            raise RuntimeError(
                "Constructed model layer types do not match the resolved model spec"
            )

        # CPU is authoritative; only R layer-sized cache values/gradients
        # reside on device. No all-layer KV pool, B-row working table or Smax.
        from guipilot.training.qwen_streaming_cache import StreamingCacheRuntime
        streaming_cache = StreamingCacheRuntime.for_runtime(
            training_model, backbone_resident_manager, resolved_schedule, residency_layout,
            max_tokens=max_context_tokens, device=resolved_device, dtype=dtype,
            packed_kv=resolved_device.type == "cuda",
            **({"defer_storage": True} if stream_phases else {}),
        )
        register_cleanup("streaming_cache", streaming_cache.close, drains_gradient_arena=True)
        if resolved_device.type == "cuda":
            from guipilot.training.frozen_compute import FrozenCompute
            streaming_cache.frozen_compute = FrozenCompute(frozen_compute)
            streaming_cache.frozen_compute.attach(
                training_model, backbone_store=backbone_store,
                vision_store=getattr(resident_parameter_load, "frozen_store", None),
            )
            LOG.info("MXFP8 投影和文本全注意力 | 历史 KV FP8 | 视觉注意力与 LoRA BF16 | 缩放缓存上限 %.0f MiB",
                     streaming_cache.frozen_compute.cache.limit / 1024**2)
            from guipilot.training.activation_depot import ActivationDepot
            from guipilot.training.vision_residency import VisionResidency
            registered = getattr(frozen_host_registration_owner, "page_covered_bytes", 0)
            remaining = max(0, pinned_frozen_parameter_bytes - registered)
            streaming_cache.activation_depot = ActivationDepot(resolved_device, remaining)
            if stream_phases:
                from guipilot.training.phase_workspace import PhaseWorkspace
                workspace = PhaseWorkspace(streaming_cache, resident_optimizer)
                streaming_cache.workspace = workspace
                segments = layer_span_chunks(
                    start=0, end_exclusive=resolved_schedule.num_layers,
                    chunk_size=resolved_schedule.max_resident_layers, layer_types=resolved_schedule.layer_types)
                depot = streaming_cache.activation_depot
                depot.reserve_history(len(segments), max_context_tokens, training_model.qwen.lm_head.weight.shape[1],
                                      dtype, reserve=min(depot.limit_bytes // 3, 8 << 30))
                LOG.info("分阶段显存复用 | 各组 MiB %s | 实际 %.1f MiB | CPU 历史激活 %.2f GiB | 历史分组 %s 张",
                         {k: round(v/2**20, 1) for k, v in workspace.sizes.items()},
                         workspace.buffer.nbytes / 2**20, depot.history_bytes / 2**30, workspace.history_chunk)
            if native_vision_checkpointing and getattr(training_model.qwen.model.visual, "uses_visual_lora", False):
                streaming_cache.vision_residency = VisionResidency(
                    training_model, resident_parameter_load.frozen_store, streaming_cache.activation_depot,
                    device=resolved_device, dtype=dtype,
                )
                if not stream_phases:
                    streaming_cache.vision_residency.register_within_budget(checkpoint_budget(pinned_frozen_parameter_bytes))
                remaining = streaming_cache.activation_depot.limit_bytes
                registered = pinned_frozen_parameter_bytes - remaining
            LOG.info("共享锁页预算 | 固定区 %.2f GiB | 临时文本和视觉边界可用 %.2f GiB",
                     registered / 1024**3, remaining / 1024**3)
        continuous_kv_pool = None
        continuous_linear_cache_pool = None
        LOG.info(
            "统一缓存 | CPU底稿 | GPU常驻层数：%d | 数值大池：%.3f MiB | 梯度大池：%.3f MiB | 检查点输入：%s",
            resolved_schedule.max_resident_layers,
            getattr(streaming_cache.arena, "value_layout", streaming_cache.arena.layout).arena_bytes / 1024 ** 2,
            streaming_cache.arena.layout.arena_bytes / 1024 ** 2,
            streaming_cache.checkpoint_activation_storage,
        )

        # ------------------------------- 交付 Runtime 资源所有权 -------------------------------
        # 构造可跨 segment 复用的训练 runtime。
        training_runtime = QwenLoraResidentTrainingRuntime(
            model_path=resolved_model_path,
            resolved_device=resolved_device,
            dtype=dtype,
            schedule=resolved_schedule,
            model=training_model,
            lora_summary=lora_attach_summary,
            trainability=trainability_summary,
            resident_parameter_store=resident_parameter_load.store,
            resident_parameter_load_stats=resident_parameter_load.stats,
            resident_trainable_modules=resident_trainable_modules,
            resident_optimizer=resident_optimizer,
            backbone_store=backbone_store,
            frozen_passthrough_store=frozen_passthrough_store,
            backbone_store_stats=backbone_store_stats,
            qat_post_materialize_hook=qat_post_materialize_hook,
            backbone_resident_manager=backbone_resident_manager,
            parameter_transfer_pool=parameter_transfer_pool,
            qwen_layer_types_by_index=qwen_layer_types_by_index,
            continuous_kv_pool=continuous_kv_pool,
            continuous_linear_cache_pool=continuous_linear_cache_pool,
            streaming_cache=streaming_cache,
            resident_gradient_arena=resident_gradient_arena,
            frozen_host_registration_owner=frozen_host_registration_owner,
            frozen_resident_store=getattr(resident_parameter_load, "frozen_store", None),
        )

        # runtime 已接管全部资源；退出 with 时不执行构建失败回调。
        build_cleanup.pop_all()
        return training_runtime


def resident_parameter_gradient_arena_requested(environ: Mapping[str, str] | None = None) -> bool:
    """Default CUDA backend; a process-local 0 preserves diagnostic fallback."""
    value = (os.environ if environ is None else environ).get("GUIPILOT_RESIDENT_GRAD_ARENA")
    if value not in (None, "0", "1"):
        raise ValueError("GUIPILOT_RESIDENT_GRAD_ARENA must be exactly 0 or 1")
    return value != "0"


def build_resident_parameter_gradient_arena(model, *, device: torch.device, requested: bool):
    """CUDA runtime gate; CPU callers keep their existing gradient behavior."""
    device = torch.device(device)
    if not requested or device.type != "cuda":
        return None
    devices = {parameter.device for _name, parameter in model.named_parameters() if parameter.requires_grad}
    if (len(devices) != 1 or any(item.type != "cuda" for item in devices)
            or (device.index is not None and next(iter(devices)).index != device.index)):
        raise ValueError("常驻参数梯度连续区要求全部可训练参数已完整载入同一CUDA设备")
    from guipilot.training.resident_gradient_arena import ResidentGradientArena
    # A concrete index avoids accidental current-device resolution in tests
    # and makes target-device selection explicit after materialization.
    arena = ResidentGradientArena.from_model(model, device=next(iter(devices)), persistent=True)
    if arena is None:
        raise RuntimeError("已启用常驻参数梯度连续区，但没有可用的CUDA训练参数")
    return arena


def resident_parameter_gradient_arena_metrics(runtime) -> dict[str, int | bool]:
    arena = getattr(runtime, "resident_gradient_arena", None)
    if arena is not None and arena.closed:
        raise RuntimeError("常驻参数梯度连续区已关闭，不能继续训练或复用")
    return {
        "resident_parameter_gradient_arena_enabled": arena is not None,
        "resident_parameter_gradient_arena_bytes": 0 if arena is None else int(arena.allocated_bytes),
        "resident_parameter_gradient_arena_logical_bytes": 0 if arena is None else int(arena.logical_bytes),
        "resident_parameter_gradient_arena_storage_count": 0 if arena is None else int(arena.storage_count),
        "resident_parameter_gradient_arena_parameter_count": 0 if arena is None else int(arena.parameter_count),
        "resident_parameter_gradient_arena_persistent": bool(arena is not None and getattr(arena, "persistent", False)),
        "resident_parameter_gradient_arena_touched_parameter_count": 0 if arena is None else int(getattr(arena, "touched_parameter_count", 0)),
    }


def resident_optimizer_has_gradient(optimizer, parameter: torch.nn.Parameter) -> bool:
    """True backward participation, with compatibility for native/fake optimizers."""
    predicate = getattr(optimizer, "has_gradient", None)
    return bool(predicate(parameter)) if predicate is not None else parameter.grad is not None


def wait_for_resident_parameter_gradient_arena_reuse(runtime) -> None:
    """Fence every new accumulation window, not every microbatch.

    The resident optimizer's D2H event is already synchronous. This extra
    opt-in fence also covers other streams/diagnostic gradient consumers and
    finishes weight reloads before prefill or any new fixed-slot zeroing.
    A failed fence must not begin the next window or overwrite old slots.
    """
    arena = getattr(runtime, "resident_gradient_arena", None)
    if arena is None:
        return
    if arena.closed:
        raise RuntimeError("常驻参数梯度连续区已关闭，不能开始新累积窗口")
    device = torch.device(runtime.resolved_device)
    if device.type == "cuda":
        try:
            torch.cuda.synchronize(device)
        except BaseException:
            arena.quarantine()
            raise


def run_qwen_lora_resident_training_loop(
        *,
        runtime: QwenLoraResidentTrainingRuntime,
        steps: int = 2,
        text_pair_cycler: SessionTrainingBatchCycler,
        metrics_jsonl_path: str | Path,
        metrics_run_name: str = "qwen_lora_resident_training_loop",
        metrics_append: bool = False,
        metrics_step_offset: int = 0,
        metrics_epoch_steps: int | None = None,
        metrics_target_steps: int | None = None,
        continuous_cache_block_size_tokens: int = 128,
        profile_enabled: bool = False,
        profile_steps: int | None = 3,
        on_step_complete: Callable[[int, bool], None] | None = None,
        fixed_step_save_interval_steps: int = 0,
        fixed_save_interval_windows: int = 0,
        on_accumulation_window_complete: Callable[[int, int, float], None] | None = None,
        metrics_phase: dict[str, Any] | None = None,
        initial_epoch_step: int = 0,
        initial_dataset_start_global_step: int = 0,
) -> QwenLoraResidentTrainingLoopResult:
    if type(initial_dataset_start_global_step) is not int or initial_dataset_start_global_step < 0:
        raise ValueError("initial_dataset_start_global_step must be a nonnegative integer")
    if type(fixed_save_interval_windows) is not int or fixed_save_interval_windows < 0:
        raise ValueError("fixed_save_interval_windows must be a nonnegative integer")
    if fixed_save_interval_windows and fixed_step_save_interval_steps:
        raise ValueError("window-based and legacy microstep-based checkpoint intervals are mutually exclusive")
    if getattr(runtime, "streaming_cache", None) is not None:
        from guipilot.training.qwen_streaming_loop import run_streaming_training_loop
        return run_streaming_training_loop(
            runtime=runtime, steps=steps, text_pair_cycler=text_pair_cycler,
            metrics_jsonl_path=metrics_jsonl_path, metrics_run_name=metrics_run_name,
            metrics_append=metrics_append, metrics_step_offset=metrics_step_offset,
            metrics_epoch_steps=metrics_epoch_steps, metrics_target_steps=metrics_target_steps,
            profile_enabled=profile_enabled, profile_steps=profile_steps,
            on_step_complete=on_step_complete,
            fixed_step_save_interval_steps=fixed_step_save_interval_steps,
            fixed_save_interval_windows=fixed_save_interval_windows,
            on_accumulation_window_complete=on_accumulation_window_complete,
            metrics_phase=metrics_phase, initial_epoch_step=initial_epoch_step,
            initial_dataset_start_global_step=initial_dataset_start_global_step,
        )
    if initial_dataset_start_global_step != 0:
        raise ValueError("data-phase coordinates require the streaming training runtime")
    # ------------------ 参数校验与入口配置 ------------------

    # steps 是 loop 总目标 step 数，必须为正。
    if steps <= 0:
        # 0 step 不会产生训练结果。
        raise ValueError("steps must be positive")

    # continuous_cache_block_size_tokens 是 KV block 粒度，必须为正。
    if continuous_cache_block_size_tokens <= 0:
        # 0 token block 无法分配 KV cache。
        raise ValueError("continuous_cache_block_size_tokens must be positive")

    # metrics_step_offset 不能为负。
    if metrics_step_offset < 0:
        # metrics step 需要单调非负。
        raise ValueError("metrics_step_offset cannot be negative")

    # metrics_epoch_steps 若提供必须为正。
    if metrics_epoch_steps is not None and metrics_epoch_steps <= 0:
        # epoch 进度条不能使用非正步数。
        raise ValueError("metrics_epoch_steps must be positive when provided")

    # metrics_target_steps 若提供必须为正。
    if metrics_target_steps is not None and metrics_target_steps <= 0:
        # 目标步数不能为 0 或负数。
        raise ValueError("metrics_target_steps must be positive when provided")

    # metrics_jsonl_path 是 GUI/CLI 监控训练状态的生产输出，不允许省略。
    if metrics_jsonl_path is None:
        # 禁止静默跳过 metrics JSONL。
        raise ValueError("run_qwen_lora_resident_training_loop requires metrics_jsonl_path")

    # profile_steps 限制 debug profile 覆盖的前 N 个 step，None 表示不限步数。
    if profile_steps is not None and profile_steps < 0:
        # 负数没有可解释的 profile 范围。
        raise ValueError("profile_steps cannot be negative")

    # ----------------------- runtime 环境属性 --------------------------------------------

    # model_path 是本次训练的唯一模型目录，可能是原生 Qwen 目录，也可能是项目导出的 resume 目录。
    model_path = runtime.model_path

    # resolved_device 是实际训练设备，CUDA 路径会用于显存统计、cache 分配和参数 H2D。
    resolved_device = runtime.resolved_device

    # dtype 是设备侧模型参数、KV cache 和主要激活使用的浮点类型，生产默认 bf16。
    dtype = runtime.dtype

    # schedule 是上层已经派生完成的生产调度配置，包含 resident bucket slot、checkpoint 和梯度累积。
    schedule = runtime.schedule

    # model 是统一 GUI VLA 顶层模型，已挂载 LoRA，并已 materialize resident 非主干参数。
    model = runtime.model

    # lora_summary 记录本次挂载的 qkv LoRA rank、模块数量和参数量，主要用于 metrics。
    lora_summary = runtime.lora_summary

    # trainability 记录冻结主干、可训练 LoRA、可训练非主干参数的数量分布，主要用于 metrics。
    trainability = runtime.trainability

    # resident_parameter_load_stats 保存 Resident 参数加载和设备常驻统计。
    resident_parameter_load_stats = runtime.resident_parameter_load_stats

    # resident_optimizer 管理 LoRA、embedding、lm_head、视觉塔等常驻训练参数的 CPU AdamW。
    resident_optimizer = runtime.resident_optimizer

    # backbone_resident_stats 是冻结 Qwen decoder 主干 CPU bucket store 的加载统计，用于结果汇总。
    backbone_resident_stats = runtime.backbone_store_stats

    # qat_hook 是 routed expert 参数 materialize 后的 QAT 处理钩子；默认未启用时为 None。
    qat_hook = runtime.qat_post_materialize_hook

    # manager 管理冻结主干参数 bucket 的滚动 H2D、prefetch、materialize 和 evict。
    manager = runtime.backbone_resident_manager

    # all_layer_types 缓存每个 Qwen decoder layer 的 attention 类型，供 cache/forward 路径复用。
    all_layer_types = runtime.qwen_layer_types_by_index

    # checkpoint_recompute_layers 必须跟随 runtime.schedule，外部 runtime 可能使用不同于默认参数的重算配置。
    checkpoint_recompute_layers = schedule.checkpoint_recompute_layers

    # ------------------ Optimizer、resume 与统计容器初始化 ------------------
    # losses 收集本次训练片段内新增 loss。
    losses: list[float] = []

    # max_seq_len/max_batch_size 只保留峰值，避免为最终汇总常驻 O(step) 的整数列表。
    max_seq_len = 0
    max_batch_size = 0

    # reusable_prefix_state 只在当前连续训练 Loop 内跨 step 复用，不进入 Checkpoint 或跨 Loop 传递。
    reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None

    # persistent_full_kv_pool 由 Runtime 独立持有；State 失效只归还 Block，不再释放整块 keys/values Storage。
    persistent_full_kv_pool = cast(FullAttentionKVBlockPool, runtime.continuous_kv_pool)

    # persistent_linear_cache_pool 同样在 Runtime 构造期完成分配，Step 内只切换和覆盖固定状态槽。
    persistent_linear_cache_pool = runtime.continuous_linear_cache_pool

    # accumulation_supervised_tokens 是当前梯度窗口的监督 token 总数，窗口起点由 cycler 一次预览得出。
    accumulation_supervised_tokens = 0
    effective_loss_windows_completed = 0

    # prefix_vjp_window 在同一参数版本的梯度累积窗口内保存 cache cotangent 与增量 replay 链。
    prefix_vjp_window: QwenPrefixVJPWindow | None = None

    # metrics_writer 每个 step 写一条 JSONL，供 GUI/CLI 监控 loss、耗时、cache 和显存状态。
    metrics_writer = TrainingMetricsJsonlWriter(metrics_jsonl_path, append=metrics_append)

    # metrics 是生产训练硬要求，with 退出时会关闭文件句柄。
    with metrics_writer as writer:
        # ------------------ 主 step 循环 ------------------
        # 逐 step 训练。
        for step_index in range(steps):
            # step_iteration_started 用于统计整个 loop iteration 耗时。
            step_iteration_started = perf_counter()

            # step_profile 根据显式配置决定是否记录详细阶段耗时/显存。
            step_profile = _TrainStepProfiler(
                enabled=train_profile_enabled_for_loop_step(
                    step_index,
                    profile_enabled=profile_enabled,
                    profile_steps=profile_steps,
                ),
                device=resolved_device,
            )

            # ------------------------------- 梯度累积窗口规划 -------------------------------
            # gradient_accumulation_steps 控制多少个 micro-batch 后才执行一次 CPU AdamW 更新。
            gradient_accumulation_steps = int(max(1, schedule.gradient_accumulation_steps))

            # step_index 就是当前 Loop 内相对步号；每个 Loop 从完整累积窗口起点开始。
            accumulation_relative_step = step_index

            # accumulation_cycle_start 是当前累积窗口的全局 step 起点。
            accumulation_cycle_start = step_index - (accumulation_relative_step % gradient_accumulation_steps)

            # accumulation_cycle_end 是当前累积窗口的开区间终点，最后一个窗口允许不足 N 步。
            accumulation_cycle_end = min(steps, accumulation_cycle_start + gradient_accumulation_steps)

            # accumulation_scale 是本窗口真实 micro-batch 数，用于预览窗口监督 token 和记录 metrics。
            accumulation_scale = max(1, accumulation_cycle_end - accumulation_cycle_start)

            # reset_resident_gradients 只在累积窗口第一步清空梯度。
            reset_resident_gradients = step_index == accumulation_cycle_start

            # 累积窗口首步预览全部 micro-batch 的监督 token 总数，供 loss 按 token 数加权。
            # 必须早于 batch_for_step；后者会推进 cursor，先取 batch 会使统计窗口错后一批。
            if reset_resident_gradients:
                accumulation_supervised_tokens = int(
                    text_pair_cycler.supervised_token_count_for_next_batches(accumulation_scale)
                )
                if accumulation_supervised_tokens < 0:
                    raise RuntimeError("gradient accumulation supervised token count cannot be negative")
                prefix_vjp_window = QwenPrefixVJPWindow(
                    parameter_version=accumulation_cycle_start,
                )
                # A reverse replay chain may not cross accumulation windows.
                # Rebuild the first boundary so its exact token/history inputs
                # are recorded under the current fixed parameter version.
                if reusable_prefix_state is not None:
                    release_qwen_reusable_prefix_state_blocks(
                        reusable_prefix_state,
                        full_kv_pool=persistent_full_kv_pool,
                    )
                    reusable_prefix_state = None

            # apply_resident_optimizer 只在累积窗口最后一步执行 D2H、CPU AdamW 和 H2D reload。
            apply_resident_optimizer = step_index + 1 >= accumulation_cycle_end

            # actual_accumulation_supervised_tokens 从窗口首批开始累计实际消费的 labels，用于核对 cycler 预览。
            if reset_resident_gradients:
                actual_accumulation_supervised_tokens = 0

            # Prefix-VJP replay chains never cross accumulation windows.  The
            # final micro-step therefore never captures a state that would be
            # invalidated/replayed immediately, even for an all-ignore window.
            capture_safe_commit = not apply_resident_optimizer

            # ------------------------------- 获取当前训练 Batch -------------------------------

            # batch_for_step 阶段包含 prefetch 消费和必要时同步构造 batch。
            with step_profile.stage("batch_for_step"):
                # helper 同时返回已完成一致性校验的 reusable state，避免主 Loop 重复扫描 Batch 元数据。
                previous_reusable_prefix_state = reusable_prefix_state

                batch, reusable_prefix_state = cycler_batch_for_training_step(
                    text_pair_cycler,
                    reusable_prefix_state=reusable_prefix_state,
                )

                # segment/offset 失配时 helper 会返回 None；新 Replay 分配前归还旧 State 的 Committed Block。
                if previous_reusable_prefix_state is not None and reusable_prefix_state is None:
                    # 只归还旧 State 的 Committed Block；Runtime Pool 本身继续服务新 Segment/Epoch。
                    release_qwen_reusable_prefix_state_blocks(
                        previous_reusable_prefix_state,
                        full_kv_pool=persistent_full_kv_pool,
                    )

            # batch_metrics 来自 cycler 最近一次 batch 的 session/epoch 信息。
            batch_metrics = text_pair_cycler.metrics_for_last_batch()

            # prepared_cache_batch_for_release 用于 step 后释放 working KV blocks。
            prepared_cache_batch_for_release: _QwenPreparedContinuousCacheBatch | None = None

            # ------------------------------- 准备 Continuous KV Prefix -------------------------------
            # continuous_cache_metrics 是写入 metrics JSONL 的 cache 统计字段。
            continuous_cache_metrics: dict[str, Any] = {
                # ------------------------------- Cache 配置与输入规模 -------------------------------
                # continuous_cache_enabled 标记本 step 使用项目的连续 KV Cache 训练路径。
                "continuous_cache_enabled": True,

                # continuous_cache_block_size_tokens 是每个 full-attention KV Block 的 Token 容量。
                "continuous_cache_block_size_tokens": continuous_cache_block_size_tokens,

                # full_batch_seq_len 是进入 Cache prepare 前 input_ids 的右侧补齐序列宽度。
                "full_batch_seq_len": int(batch.input_ids.shape[1]),

                # full_batch_nonpad_tokens 是整个 batch 在 prepare 前实际携带的非 Padding Token 总数。
                "full_batch_nonpad_tokens": int(batch.attention_mask.sum().item()),

                # ------------------------------- Prefix Replay 与复用状态 -------------------------------
                # continuous_cache_prefix_replayed 表示本 step 是否重新前向计算共享 Prefix。
                "continuous_cache_prefix_replayed": False,

                # continuous_cache_prefix_reused 表示本 step 是否直接沿用已有 committed Prefix State。
                "continuous_cache_prefix_reused": False,

                # ------------------------------- Token 工作量统计 -------------------------------
                # cache_replay_prefix_tokens 是 Replay 路径处理的完整共享 Prefix Token 数。
                "cache_replay_prefix_tokens": 0,

                # cache_delta_tokens 是已有 committed state 后新增并需要追加计算的 Prefix Token 数。
                "cache_delta_tokens": 0,

                # cache_train_suffix_tokens 是最终进入带梯度训练前向的 Suffix 序列宽度。
                "cache_train_suffix_tokens": 0,

                # ------------------------------- KV Cache 基址与工作区 -------------------------------
                # cache_base_seq_len 是 Suffix 前向开始时 Continuous Cache 已持有的基础序列长度。
                "cache_base_seq_len": 0,

                # cache_working_kv_blocks 是当前 Suffix 前向临时占用的 full-attention KV Block 数量。
                "cache_working_kv_blocks": 0,

                # ------------------------------- Safe Commit 候选边界 -------------------------------
                # cache_safe_commit_sample_index 是本 batch 中提供可提交边界的样本行下标。
                "cache_safe_commit_sample_index": None,

                # cache_safe_commit_total_tokens 是提交后新 reusable Prefix 的完整 Token 长度。
                "cache_safe_commit_total_tokens": 0,

                # cache_safe_commit_suffix_tokens 是需要从本轮 Suffix 捕获并追加到 Prefix 的 Token 数。
                "cache_safe_commit_suffix_tokens": 0,

                # cache_safe_commit_history_slots 是提交后 reusable Prefix 覆盖的历史视觉槽位总数。
                "cache_safe_commit_history_slots": 0,

                # cache_safe_commit_suffix_history_slots 是本轮 Suffix 新增并需要提交的历史视觉槽位数。
                "cache_safe_commit_suffix_history_slots": 0,

                # ------------------------------- 历史视觉加载范围 -------------------------------
                # loaded_history_start_slots 是 committed Cache 已覆盖、因而从输入中省略的历史槽位数。
                "loaded_history_start_slots": (
                    0
                    if not batch.loaded_history_start_lengths
                    else max(int(value) for value in batch.loaded_history_start_lengths)
                ),

                # loaded_history_slots 是本 step 实际装入 history_clips 的视觉槽位宽度。
                "loaded_history_slots": (
                    0
                    if batch.history_clips is None
                    else int(batch.history_clips.shape[1])
                ),

                # ------------------------------- Safe Commit 结果与失效状态 -------------------------------
                # cache_safe_commit_applied 表示候选边界是否成功发布为下一步 reusable state。
                "cache_safe_commit_applied": False,

                # cache_committed_base_seq_len 是成功提交后 reusable state 的完整上下文长度。
                "cache_committed_base_seq_len": 0,

                # cache_kept_working_kv_blocks 是提交后从临时工作区保留给 reusable state 的 Block 数量。
                "cache_kept_working_kv_blocks": 0,

                # cache_skipped_reason 记录本 step 未捕获 Safe Commit 的显式原因。
                "cache_skipped_reason": None,

                # cache_invalidated_after_parameter_update 表示参数更新后是否主动丢弃旧 Cache State。
                "cache_invalidated_after_parameter_update": False,

                # Prefix VJP 使用独立 cache cut-set leaves，并在累积窗口末尾统一反向重算。
                "prefix_vjp_enabled": False,
                "prefix_vjp_archived_boundaries": 0,
                "prefix_vjp_recorded_transitions": 0,
                "prefix_vjp_cotangent_cpu_bytes": 0,
                "prefix_vjp_flushed_before_optimizer": False,
            }
            # cache prepare 返回后仍有元数据发布步骤；两者任一失败都必须立即释放 working KV block。
            try:
                # continuous_cache_prepare 阶段可能 replay prefix 或复用 reusable_prefix_state。
                with step_profile.stage("continuous_cache_prepare"):

                    # prepared_cache_batch 包含 suffix batch、continuous cache 和 safe commit 边界。
                    prepared_cache_batch = prepare_qwen_session_continuous_cache_training_batch(
                        # ------------------------------- 模型与参数驻留调度 -------------------------------
                        model=model,
                        manager=manager,

                        # ------------------------------- 当前完整 Batch 与 KV Block 粒度 -------------------------------
                        batch=batch,

                        # ------------------------------- 整个数据集的预计算容量上限 -------------------------------
                        max_context_tokens=int(text_pair_cycler.max_context_tokens),
                        max_continuous_suffix_tokens=int(text_pair_cycler.max_continuous_suffix_tokens),

                        # ------------------------------- 跨 Step 复用的 Full-Attention KV Pool -------------------------------
                        persistent_full_kv_pool=persistent_full_kv_pool,

                        # Linear Attention 的 Committed 槽与最大 Batch 工作区同样由 Runtime 固定持有。
                        persistent_linear_cache_pool=persistent_linear_cache_pool,

                        # ------------------------------- 当前 State 身份与计算设备 -------------------------------
                        state_id=f"step-{step_index}-prefix",
                        device=resolved_device,
                        layer_types=all_layer_types,

                        # ------------------------------- Safe Commit 与现有 Prefix State -------------------------------
                        allow_safe_commit=capture_safe_commit,
                        reusable_prefix_state=reusable_prefix_state,

                        # ------------------------------- 可选性能采样 -------------------------------
                        profiler=step_profile,
                    )

                # 保存引用，step 结束后需要释放 working KV blocks。
                prepared_cache_batch_for_release = prepared_cache_batch

                # Prepare 只能领取 Runtime 预分配 Pool 中的 Block，禁止在训练热路径替换 Storage。
                prepared_full_kv_pool = prepared_cache_batch.suffix_cache.full_kv_pool

                if prepared_full_kv_pool is not persistent_full_kv_pool:
                    raise RuntimeError("continuous cache prepare replaced the runtime full KV pool")

                # train_batch 替换为 suffix-only batch，形状 [B, T_suffix]。
                train_batch = prepared_cache_batch.suffix_batch

                # cache_params 是 suffix forward 使用的 continuous cache。
                cache_params = prepared_cache_batch.suffix_cache

                # Prepared Suffix Cache 必须直接持有其 Committed Prefix Base，不能在外层重复保存同一引用。
                prepared_base_state = cache_params.base_state

                if prepared_base_state is None:
                    raise RuntimeError("prepared suffix cache is missing its committed prefix base")

                # safe_commit 描述本 step 后可提交到 reusable prefix 的边界。
                safe_commit = prepared_cache_batch.safe_commit_boundary

                prefix_boundary_leaf: QwenPrefixBoundary | None = None
                base_boundary_identity: QwenPrefixBoundaryIdentity | None = None
                if isinstance(cache_params, QwenContinuousCache):
                    if prefix_vjp_window is None:
                        raise RuntimeError("prefix VJP window was not initialized")

                    if prepared_cache_batch.prefix_reused:
                        if reusable_prefix_state is None or reusable_prefix_state.boundary_identity is None:
                            raise RuntimeError("reused prefix cache is missing its VJP boundary identity")
                        base_boundary_identity = reusable_prefix_state.boundary_identity
                    else:
                        base_boundary_identity = QwenPrefixBoundaryIdentity(
                            segment_id=continuous_segment_id(batch),
                            token_count=int(prepared_base_state.context_token_count),
                            history_count=int(continuous_prefix_history_lengths(batch)[0]),
                            parameter_version=prefix_vjp_window.parameter_version,
                        )
                        prefix_replay_batch = prepared_cache_batch.prefix_replay_batch
                        if prefix_replay_batch is None:
                            raise RuntimeError("cache miss is missing its initial prefix replay batch")
                        prefix_vjp_window.record_transition(
                            QwenPrefixReplayTransition(
                                output_identity=base_boundary_identity,
                                batch=prefix_replay_batch,
                            )
                        )

                    # Suffix backward reads independent leaves instead of the
                    # detached pool views.  The numerical boundary is archived on
                    # CPU before a later safe commit can recycle its slots.
                    prefix_boundary_leaf = prefix_vjp_window.leaf_for_cache(
                        cache_params,
                        base_boundary_identity,
                        archive_for_transition=safe_commit is not None,
                    )
                    continuous_cache_metrics["prefix_vjp_enabled"] = True

                # prefix 没复用时，需要用 replay 得到的 committed state 生成新的 reusable state。
                if not prepared_cache_batch.prefix_reused:
                    # reusable_prefix_state 记录当前 batch prefix 的 committed cache。
                    reusable_prefix_state = make_reusable_prefix_state(
                        batch,
                        prepared_base_state,
                        boundary_identity=base_boundary_identity,
                    )

                # 更新 continuous cache metrics。
                continuous_cache_metrics.update(
                    {
                        "continuous_cache_prefix_replayed": not prepared_cache_batch.prefix_reused,
                        "continuous_cache_prefix_reused": prepared_cache_batch.prefix_reused,
                        "cache_replay_prefix_tokens": prepared_cache_batch.prefix_token_count,
                        "cache_delta_tokens": prepared_cache_batch.delta_token_count,
                        "cache_train_suffix_tokens": int(train_batch.input_ids.shape[1]),
                        "cache_base_seq_len": prepared_cache_batch.suffix_cache.get_seq_length(0),
                        "cache_working_kv_blocks": (
                            prepared_cache_batch.suffix_cache.full_kv_working_block_count
                        ),
                        "cache_safe_commit_sample_index": (
                            None if safe_commit is None else safe_commit.sample_index
                        ),
                        "cache_safe_commit_total_tokens": (
                            0 if safe_commit is None else safe_commit.total_token_count
                        ),
                        "cache_safe_commit_suffix_tokens": (
                            0 if safe_commit is None else safe_commit.suffix_token_count
                        ),
                        "cache_safe_commit_history_slots": (
                            0 if safe_commit is None else safe_commit.history_count
                        ),
                        "cache_safe_commit_suffix_history_slots": (
                            0 if safe_commit is None else safe_commit.suffix_history_count
                        ),
                    }
                )
                if not capture_safe_commit:
                    # 累积窗口边界主动跳过 safe commit，避免把正常失效误判成捕获失败。
                    continuous_cache_metrics["cache_skipped_reason"] = "accumulation_window_boundary"
            except BaseException:
                # 先记录已发布 State，避免 Replay State 发布中途失败时重复释放同一张 Committed Block 表。
                released_committed_state = (
                    None if reusable_prefix_state is None else reusable_prefix_state.committed_state
                )

                # 准备失败后旧 State 不再可复用；只归还其 Block，Runtime Pool 的 K/V Storage 保持常驻。
                release_qwen_reusable_prefix_state_blocks(
                    reusable_prefix_state,
                    full_kv_pool=persistent_full_kv_pool,
                )
                reusable_prefix_state = None

                # Replay 已成功但 Reusable State 尚未发布时，Replay Committed Block 需要单独归还。
                if (
                        prepared_cache_batch_for_release is not None
                        and not prepared_cache_batch_for_release.prefix_reused
                        and prepared_cache_batch_for_release.suffix_cache.base_state is not released_committed_state
                ):
                    release_qwen_committed_cache_state_blocks(
                        prepared_cache_batch_for_release.suffix_cache.base_state,
                        full_kv_pool=persistent_full_kv_pool,
                    )

                if prepared_cache_batch_for_release is not None:
                    try:
                        # 尚未进入训练，不存在可保留的 safe-commit block，全部 working block 都应归还。
                        release_qwen_suffix_working_blocks(
                            prepared_cache_batch_for_release.suffix_cache,
                        )
                    except BaseException as cleanup_error:
                        # 清理异常只记录，不能覆盖 cache prepare 的原始错误和 traceback。
                        LOG.error(
                            "Continuous Cache 准备失败后释放 KV Block 异常 | 错误：%s",
                            cleanup_error,
                            exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                        )

                # Replay 异常可能中断参数执行域；归还 Slot，但保留 Runtime 级永久 Hook。
                try:
                    manager.reset_execution_state()
                except BaseException as cleanup_error:
                    LOG.error(
                        "Continuous Cache 准备失败后重置参数执行状态异常 | 错误：%s",
                        cleanup_error,
                        exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                    )

                raise
            # ------------------------------- 执行单步训练 -------------------------------
            # train_step_started 用于统计纯训练 step 耗时。
            train_step_started = perf_counter()

            # 阶段计时、PyTorch Allocator 与进程级显存共用本 Step 的 Profile 启停配置。
            step_profile.start_process_memory_sampling()

            # keep_working_blocks 是 safe commit 后暂时保留的 KV block。
            keep_working_blocks: tuple[int, ...] = ()

            # training_error 保存主训练路径异常，清理失败时不能覆盖它。
            training_error: BaseException | None = None

            # 训练 step 和释放 cache block 必须成对执行。
            try:
                # current_supervised_tokens 是当前 suffix 在 causal shift 后真正参与 loss 的标签数。
                current_supervised_tokens = (
                    int((train_batch.labels[:, 1:] != IGNORE_INDEX).sum().item())
                    if train_batch.labels.shape[1] > 1
                    else 0
                )

                # next_actual_supervised_tokens 是包含当前 batch 后，本累积窗口已经实际消费的监督 token 数。
                next_actual_supervised_tokens = (
                    actual_accumulation_supervised_tokens
                    + current_supervised_tokens
                )

                # 实际消费量不能超过窗口开始时预览的总量，否则 loss 已按错误分母缩放。
                if next_actual_supervised_tokens > accumulation_supervised_tokens:
                    raise RuntimeError(
                        "gradient accumulation consumed more supervised tokens than previewed: "
                        f"actual={next_actual_supervised_tokens} "
                        f"previewed={accumulation_supervised_tokens}"
                    )

                # 窗口末步要求实际总量与预览严格一致，防止 cursor、compact 或 batch 计划错位。
                if (
                        apply_resident_optimizer
                        and next_actual_supervised_tokens != accumulation_supervised_tokens
                ):
                    raise RuntimeError(
                        "gradient accumulation supervised token preview mismatch: "
                        f"actual={next_actual_supervised_tokens} "
                        f"previewed={accumulation_supervised_tokens}"
                    )

                # 执行一次 Qwen 训练 step，阶段指标直接写入当前 Step 的统一 Profiler。
                def apply_prefix_vjp_before_optimizer() -> None:
                    if prefix_vjp_window is None:
                        raise RuntimeError("prefix VJP window was not initialized")

                    def recompute_transition(
                            transition: QwenPrefixReplayTransition,
                            base_boundary: QwenPrefixBoundary | None,
                    ) -> QwenPrefixBoundary:
                        # Each reverse transition owns a fresh frozen-parameter
                        # schedule.  The preceding suffix/transition backward
                        # has completed before this callback is invoked.
                        manager.reset_execution_state()
                        return recompute_qwen_prefix_transition(
                            model=model,
                            manager=manager,
                            schedule=schedule,
                            checkpoint_recompute_layers=checkpoint_recompute_layers,
                            device=resolved_device,
                            layer_types=all_layer_types,
                            transition=transition,
                            base_boundary=base_boundary,
                            profiler=step_profile,
                        )

                    continuous_cache_metrics.update({
                        "prefix_vjp_archived_boundaries": prefix_vjp_window.boundary_count,
                        "prefix_vjp_recorded_transitions": prefix_vjp_window.transition_count,
                        "prefix_vjp_cotangent_cpu_bytes": prefix_vjp_window.cotangents.total_bytes,
                        "prefix_vjp_flushed_before_optimizer": True,
                    })
                    prefix_vjp_window.apply_reverse_vjp(
                        recompute_transition,
                        device=resolved_device,
                    )

                step = qwen_train_step_once(
                    # ------------------------------- 模型与主干驻留调度 -------------------------------
                    model=model,
                    manager=manager,
                    schedule=schedule,
                    checkpoint_recompute_layers=checkpoint_recompute_layers,
                    device=resolved_device,

                    # ------------------------------- 当前 Suffix Batch 与 Resident Optimizer -------------------------------
                    batch=train_batch,
                    resident_optimizer=resident_optimizer,
                    all_layer_types=all_layer_types,
                    cache_params=cache_params,

                    # ------------------------------- Profile 与梯度累积边界 -------------------------------
                    profiler=step_profile,
                    reset_resident_gradients=reset_resident_gradients,
                    apply_resident_optimizer=apply_resident_optimizer,
                    gradient_accumulation_scale=accumulation_scale,
                    gradient_accumulation_supervised_tokens=accumulation_supervised_tokens,
                    prefix_boundary=prefix_boundary_leaf,
                    prefix_cotangent_accumulator=prefix_vjp_window.cotangents,
                    before_resident_optimizer_step=(
                        apply_prefix_vjp_before_optimizer
                        if apply_resident_optimizer
                        else None
                    ),
                )

                if prefix_vjp_window is not None and not apply_resident_optimizer:
                    continuous_cache_metrics.update({
                        "prefix_vjp_archived_boundaries": prefix_vjp_window.boundary_count,
                        "prefix_vjp_recorded_transitions": prefix_vjp_window.transition_count,
                        "prefix_vjp_cotangent_cpu_bytes": prefix_vjp_window.cotangents.total_bytes,
                    })

                # 训练 step 成功后才提交实际消费量；异常重试不会把失败 batch 重复计入窗口。
                actual_accumulation_supervised_tokens = next_actual_supervised_tokens

                # 参数未更新时，训练前向生成的 cache 仍与当前权重版本一致，可以提交 safe boundary。
                if (
                        prepared_cache_batch_for_release is not None
                        and not step.resident_optimizer_step_applied
                ):
                    # safe_commit_result 包含新 committed state 和需要保留的 working blocks。
                    safe_commit_result = commit_qwen_safe_boundary_working_state(
                        prepared_cache_batch_for_release,
                        state_id=f"step-{step_index}-safe-commit",
                    )

                    # None 表示本 step 没有可提交边界。
                    if safe_commit_result is not None:
                        # committed_safe_state 是 safe boundary 对应的新 base_state。
                        committed_safe_state, candidate_keep_working_blocks = safe_commit_result

                        # safe_commit_boundary 是边界元数据。
                        safe_commit_boundary = prepared_cache_batch_for_release.safe_commit_boundary

                        # 有结果却没有边界是内部错误。
                        if safe_commit_boundary is None:
                            # 这会破坏 reusable prefix cache 语义。
                            raise RuntimeError("safe commit result missing boundary metadata")

                        committed_boundary_identity: QwenPrefixBoundaryIdentity | None = None
                        if base_boundary_identity is not None:
                            if prefix_vjp_window is None:
                                raise RuntimeError("prefix VJP window was not initialized")
                            committed_boundary_identity = QwenPrefixBoundaryIdentity(
                                segment_id=base_boundary_identity.segment_id,
                                token_count=int(safe_commit_boundary.total_token_count),
                                history_count=int(safe_commit_boundary.history_count),
                                parameter_version=prefix_vjp_window.parameter_version,
                            )
                            delta_replay_batch = build_qwen_safe_commit_delta_replay_batch(
                                batch,
                                boundary=safe_commit_boundary,
                                base_identity=base_boundary_identity,
                            )
                            prefix_vjp_window.record_transition(
                                QwenPrefixReplayTransition(
                                    input_identity=base_boundary_identity,
                                    output_identity=committed_boundary_identity,
                                    batch=delta_replay_batch,
                                )
                            )

                        # 先完整构造下一版 reusable state；失败时 finally 仍会释放全部 working block。
                        next_reusable_prefix_state = make_reusable_prefix_state_at_boundary(
                            batch,
                            committed_safe_state,
                            history_count=int(safe_commit_boundary.history_count),
                            sample_index=int(safe_commit_boundary.sample_index),
                            base_reusable_prefix_state=reusable_prefix_state,
                            boundary_identity=committed_boundary_identity,
                        )

                        # state 构造成功后再原子发布引用和保留集合，避免异常路径遗留无人持有的 KV block。
                        reusable_prefix_state = next_reusable_prefix_state
                        keep_working_blocks = candidate_keep_working_blocks
                        # 更新 metrics 中的 safe commit 信息。
                        continuous_cache_metrics.update(
                            {
                                "cache_safe_commit_applied": True,
                                "cache_committed_base_seq_len": int(committed_safe_state.context_token_count),
                                "cache_kept_working_kv_blocks": len(keep_working_blocks),
                            }
                        )
                elif step.resident_optimizer_step_applied:
                    # 参数更新只使旧 Cache 内容失效；归还 Committed Block 后仍保留 Runtime Pool 显存。
                    release_qwen_reusable_prefix_state_blocks(
                        reusable_prefix_state,
                        full_kv_pool=persistent_full_kv_pool,
                    )
                    reusable_prefix_state = None
                    continuous_cache_metrics["cache_invalidated_after_parameter_update"] = True
            except BaseException as exc:
                # 保留原始训练异常；finally 仍需执行全部临时资源清理。
                training_error = exc
                raise
            finally:
                # ------------------------------- 清理单步临时资源 -------------------------------
                # cleanup_errors 收集各项清理异常，确保前一项失败不会阻止后续释放。
                cleanup_errors: list[tuple[str, BaseException]] = []
                if training_error is not None:
                    # 失败 step 不可复用 Committed State；归还其 Block，Pool Storage 由 Runtime 继续持有。
                    try:
                        release_qwen_reusable_prefix_state_blocks(
                            reusable_prefix_state,
                            full_kv_pool=persistent_full_kv_pool,
                        )
                    except BaseException as exc:
                        cleanup_errors.append(("continuous_cache_committed_blocks", exc))
                    reusable_prefix_state = None
                # 停止并回收本 Step Profiler 持有的进程显存采样线程。
                step_profile.stop_process_memory_sampling()
                # 正常路径已归还 Slot；异常路径在这里强制重置执行状态，永久 Hook 继续服务后续 Step。
                try:
                    manager.reset_execution_state()
                except BaseException as exc:
                    # resident window 释放失败会持续占用显存，属于必须暴露的关键清理错误。
                    cleanup_errors.append(("resident_parameter_manager", exc))
                # anomaly 是进程级 autograd 状态；训练异常不能让后续同进程调用继续承受异常检测开销。
                if os.environ.get("GUIPILOT_TRAIN_ANOMALY") == "1":
                    try:
                        torch.autograd.set_detect_anomaly(False)
                    except BaseException as exc:
                        cleanup_errors.append(("autograd_anomaly_state", exc))
                # continuous cache working blocks 需要在 step 后释放。
                if prepared_cache_batch_for_release is not None:
                    try:
                        # keep_blocks 会保留 safe commit 后仍被 reusable state 引用的 blocks。
                        release_qwen_suffix_working_blocks(
                            prepared_cache_batch_for_release.suffix_cache,
                            keep_blocks=keep_working_blocks,
                        )
                    except BaseException as exc:
                        # KV 释放失败也不能跳过引用解除和训练 step 清理。
                        cleanup_errors.append(("continuous_cache_working_blocks", exc))
                # 解除本 step 对 suffix cache build 和 cache 的引用；reusable state 只保留真正 committed 的 pool。
                del cache_params
                del prepared_cache_batch_for_release
                del prepared_cache_batch
                # 清理 step 中产生的临时 CUDA/Python 状态。
                try:
                    qwen_train_step_cleanup(resolved_device)
                except BaseException as exc:
                    # allocator/GC 清理失败同样延后处理。
                    cleanup_errors.append(("train_step_cleanup", exc))
                # 主训练路径已经失败时只记录清理错误，保留原异常和 traceback。
                if cleanup_errors and training_error is not None:
                    for cleanup_name, cleanup_error in cleanup_errors:
                        LOG.error(
                            "训练步骤清理异常 | 资源：%s | 错误：%s",
                            cleanup_name,
                            cleanup_error,
                            exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                        )
                # 主训练成功但清理失败时，首个清理错误决定本 step 失败，其他错误先写日志。
                elif cleanup_errors:
                    for cleanup_name, cleanup_error in cleanup_errors[1:]:
                        LOG.error(
                            "训练步骤清理异常 | 资源：%s | 错误：%s",
                            cleanup_name,
                            cleanup_error,
                            exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                        )
                    cleanup_name, cleanup_error = cleanup_errors[0]
                    raise RuntimeError(f"Qwen train step cleanup failed: {cleanup_name}") from cleanup_error

            # ------------------------------- 汇总训练结果与 Profile -------------------------------
            # train_step_seconds 是纯训练 step 耗时。
            train_step_seconds = perf_counter() - train_step_started
            # step_seconds 是本 iteration 总耗时。
            step_seconds = perf_counter() - step_iteration_started

            # 外层准备、训练内部阶段和进程显存均已写入同一个 Step Profiler。
            profile_metrics = step_profile.to_metrics()
            # 记录本 step loss。
            losses.append(step.loss)
            # 只更新本 Loop 的序列宽度和 Batch 行数峰值。
            max_seq_len = max(max_seq_len, int(step.seq_len))
            max_batch_size = max(max_batch_size, int(step.batch_size))
            # completed_step 是 1-based 训练进度。
            completed_step = step_index + 1
            # ------------------------------- 写出 Metrics JSONL -------------------------------
            # metric_step 加上外部 offset，便于跨窗口/epoch 汇总。
            metric_step = metrics_step_offset + completed_step
            window_weight_mass = getattr(step, "gradient_accumulation_weight_mass", None)
            window_weight_mass = float(accumulation_supervised_tokens if window_weight_mass is None else window_weight_mass)
            effective_window_closed = bool(apply_resident_optimizer and accumulation_supervised_tokens > 0
                                           and window_weight_mass > 0)
            if effective_window_closed:
                effective_loss_windows_completed += 1
            # metric_payload 是 GUI/日志消费的指标字典。
            metric_payload: dict[str, Any] = {
                "batch_source": "training_cycler",
                "effective_loss_window_closed": effective_window_closed,
                "effective_loss_windows_completed": effective_loss_windows_completed,
                "fixed_save_interval_windows": fixed_save_interval_windows,
                "checkpoint_interval_unit": ("effective_loss_windows" if fixed_save_interval_windows
                    else "legacy_microsteps" if fixed_step_save_interval_steps else "disabled"),
                "periodic_window_checkpoint_due": bool(effective_window_closed and fixed_save_interval_windows
                    and effective_loss_windows_completed % fixed_save_interval_windows == 0),
                "trainable_parameter_policy": (
                    "role_lora_plus_full_vision_partitioned_input"
                ),
                "output_head_kind": output_head_training_kind(runtime.model),
                "input_embedding_initialization_kind": input_embedding_initialization_kind(runtime.model),
                "frozen_backbone_layers": schedule.num_layers,
                "max_resident_layers": schedule.max_resident_layers,
                "checkpoint_recompute_layers": schedule.checkpoint_recompute_layers,
                "frozen_parameter_allocated_bytes": sum(
                    runtime.parameter_transfer_pool.slot_capacities_bytes
                ),
                "seq_len": step.seq_len,
                "batch_size": step.batch_size,
                "step_seconds": step_seconds,
                "train_step_seconds": train_step_seconds,
                "resident_update_params": step.resident_update_params,
                "resident_optimizer_step_applied": step.resident_optimizer_step_applied,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "gradient_accumulation_scale": accumulation_scale,
                "supervised_token_count": step.supervised_token_count,
                "gradient_accumulation_supervised_tokens": (
                    step.gradient_accumulation_supervised_tokens
                ),
                "gradient_accumulation_position": (step_index - accumulation_cycle_start) + 1,
                "resident_optimizer_state_tensors": step.resident_optimizer_state_tensors,
                "resident_optimizer_state_numel": step.resident_optimizer_state_numel,
                "lora_rank": int(
                    getattr(
                        lora_summary,
                        "rank",
                        getattr(getattr(lora_summary, "recipe", None), "attention_rank", 0),
                    )
                ),
                "lora_parameter_count": lora_summary.parameter_count,
                "trainable_parameter_count": trainability.trainable_params,
                "trainable_lora_parameter_count": trainability.trainable_lora_params,
                "qat_routed_experts": qat_hook is not None,
                "qat_materialized_tensors": 0 if qat_hook is None else qat_hook.quantized_tensors,
                "qat_materialized_params": 0 if qat_hook is None else qat_hook.quantized_params,
                "cuda_allocated_bytes": cuda_allocated_bytes(resolved_device),
                "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes(resolved_device),
                "cuda_reserved_bytes": cuda_reserved_bytes(resolved_device),
                "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes(resolved_device),
                # 保留顶层字段兼容现有 GUI；值由统一 Step Profile 提供，未启用时为 0。
                "cuda_process_used_bytes": int(
                    profile_metrics.get("cuda_process_used_bytes", 0)
                ),
                "cuda_process_peak_used_bytes": int(
                    profile_metrics.get("cuda_process_peak_used_bytes", 0)
                ),
                "cuda_process_sample_count": int(
                    profile_metrics.get("cuda_process_sample_count", 0)
                ),
                "loss_skipped": step.loss_skipped,
            }
            if getattr(step, "gradient_probes", None) is not None:
                metric_payload["gradient_probes"] = step.gradient_probes
            if profile_metrics.get("cuda_host_allocator") is not None:
                metric_payload["cuda_host_allocator"] = profile_metrics["cuda_host_allocator"]
            # 合并 cycler/session 指标。
            metric_payload.update(batch_metrics)
            # 合并 continuous cache 指标。
            metric_payload.update(continuous_cache_metrics)
            # 有 profile 时写入 profile 子对象。
            if profile_metrics:
                # profile 包含阶段耗时和显存采样信息。
                metric_payload["profile"] = profile_metrics
            # 有 epoch 步数时写入 epoch 进度。
            if metrics_epoch_steps is not None:
                # epoch 从 1 开始，epoch_position 也是 1-based。
                metric_payload.update(
                    {
                        "epoch": (metric_step - 1) // metrics_epoch_steps + 1,
                        "epoch_position": (metric_step - 1) % metrics_epoch_steps + 1,
                        "epoch_steps": metrics_epoch_steps,
                    }
                )
            # 有总目标步数时写入 target_steps。
            if metrics_target_steps is not None:
                # GUI 用它渲染总体进度。
                metric_payload["target_steps"] = metrics_target_steps
            # metric_record 先在内存中完成序列化对象构造；持久化必须晚于 checkpoint/progress 回调成功。
            metric_record = TrainingMetricsRecord(
                run=metrics_run_name,
                step=metric_step,
                loss=step.loss,
                metrics=metric_payload,
            )

            # checkpoint 可能持续较长时间，进入回调前先释放本 step 的 CPU 图像和 token tensor 引用。
            del train_batch
            del batch

            try:
                # schedule 回调先提交 epoch/checkpoint 状态；失败时不得留下声称该 step 已持久化的 metrics 记录。
                if apply_resident_optimizer and on_accumulation_window_complete is not None:
                    on_accumulation_window_complete(metric_step, accumulation_supervised_tokens, window_weight_mass)
                if on_step_complete is not None:
                    # metric_step 是绝对完成步；第二项表示本步结束完整或最终短 accumulation window。
                    on_step_complete(metric_step, bool(apply_resident_optimizer))

                # 回调成功后再写出本 step metrics JSONL，使指标进度不领先于可恢复 checkpoint 状态。
                writer.write(metric_record)
            except BaseException:
                # 持久化失败会终止 Loop；归还最后一个 Committed Block，但保留 Runtime Pool 统一收尾。
                release_qwen_reusable_prefix_state_blocks(
                    reusable_prefix_state,
                    full_kv_pool=persistent_full_kv_pool,
                )
                reusable_prefix_state = None
                raise

            # CLI 演示需要看到训练持续推进；每 step 输出一条紧凑进度日志。
            loss_text = "跳过" if step.loss_skipped else f"{float(step.loss):.6f}"
            # allocator峰值沿用现有训练启动后的累计值；不为显示新增reset。
            allocator_peak_gib = float(metric_payload["cuda_peak_allocated_bytes"]) / 1024 ** 3
            # 进程采样仅覆盖该步训练段；未开启或采样失败不等于实际显存为零。
            process_peak_text = (
                f"{float(profile_metrics.get('cuda_process_peak_used_bytes', 0)) / 1024 ** 3:.3f} GiB"
                if int(profile_metrics.get("cuda_process_sample_count", 0)) > 0 else "未采样"
            )
            LOG.info(
                "训练进度 | 步数：%d | 损失：%s | 总耗时：%.3f 秒 | 训练耗时：%.3f 秒 | "
                "参数更新：%s | 批量：%d | 序列长度：%d | PyTorch训练累计峰值：%.3f GiB | "
                "该步训练段进程采样峰值：%s",
                metric_step,
                loss_text,
                step_seconds,
                train_step_seconds,
                "是" if step.resident_optimizer_step_applied else "否",
                step.batch_size,
                step.seq_len,
                allocator_peak_gib,
                process_peak_text,
            )

    # ------------------------------- 正常结束后的资源收尾 -------------------------------
    # Loop 不向外暴露依赖当前参数版本的 KV State；归还最终 Committed Block，Pool Storage 由 Runtime 继续持有。
    release_qwen_reusable_prefix_state_blocks(
        reusable_prefix_state,
        full_kv_pool=persistent_full_kv_pool,
    )

    # ------------------------------- 返回 Loop 汇总结果 -------------------------------
    # 返回训练 loop 汇总结果。
    return QwenLoraResidentTrainingLoopResult(
        model_path=model_path,
        device=str(resolved_device),
        dtype=str(dtype),
        seq_len=max_seq_len,
        batch_size=max_batch_size,
        steps=steps,
        losses=tuple(losses),
        metrics_path=Path(metrics_jsonl_path),
        resident_parameter_load_stats=resident_parameter_load_stats,
        backbone_resident=backbone_resident_stats,
        resident_update_params=int(resident_optimizer.last_update.updated_params),
        resident_optimizer_state_tensors=optimizer_state_tensor_count(resident_optimizer),
        resident_optimizer_state_numel=optimizer_state_numel(resident_optimizer),
        qat_materialized_tensors=0 if qat_hook is None else qat_hook.quantized_tensors,
        qat_materialized_params=0 if qat_hook is None else qat_hook.quantized_params,
        cuda_peak_allocated_bytes=cuda_peak_allocated_bytes(resolved_device),
        cuda_allocated_after_close_bytes=cuda_allocated_bytes(resolved_device),
    )


def train_qwen_lora_resident_schedule(
        *,
        model_path: str | Path = TRAINING_DEFAULTS.model_path,
        schedule: TrainingScheduleConfig,
        total_steps: int,
        text_pair_cycler: SessionTrainingBatchCycler,
        metrics_jsonl_path: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        learning_rate: float = 1e-4,
        qat_routed_experts: bool = False,
        pinned_frozen_parameter_bytes: int = DEFAULT_PINNED_FROZEN_PARAMETER_BYTES,
        epoch_steps: int | None = None,
        initial_completed_epochs: int = 0,
        initial_epoch_step: int = 0,
        initial_global_step: int | None = None,
        initial_dataset_start_global_step: int = 0,
        metrics_phase: dict[str, Any] | None = None,
        metrics_total_target_steps: int | None = None,
        on_epoch_complete: Callable[[int], None] | None = None,
        fixed_step_save_interval_steps: int = 0,
        fixed_save_interval_windows: int = 0,
        on_fixed_step_complete: Callable[
                                    [int, int, int, CpuMasterParameterStore, CpuMasterParameterStore | None,
                                     CpuMasterParameterStore,
                                     CpuResidentOptimizer], None
                                ] | None = None,
        lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
        lora_recipe: LoRARecipe | None = None,
        native_vision_checkpointing: bool = True,
        frozen_compute: str = "mxfp8",
        profile_enabled: bool = False,
        profile_steps: int | None = 3,
        training_mode: str | None = None,
        action_representation: str | None = None,
        reset_optimizer_on_mode_change: bool = False,
        inherit_optimizer: bool = True,
) -> QwenLoraResidentTrainingLoopResult:
    """初始化一次生产 Runtime，并在单个连续 Loop 中完成训练、进度提交和 Checkpoint 回调。

    调度层只负责训练任务生命周期，不直接实现单步 forward/backward：

        校验入口与恢复坐标
                |
                v
        构建唯一 QwenLoraResidentTrainingRuntime
                |
                v
        运行唯一连续 Training Loop
                |
                +--> 每步校验绝对 Step 顺序
                +--> 推进 Epoch 坐标
                +--> 在完整梯度累积边界保存固定间隔 Checkpoint
                |
                v
        补存训练终点 Checkpoint
                |
                v
        丢弃易失 KV Prefix 引用并关闭 Runtime

    单个连续 Loop 保证梯度累积、CPU Optimizer、Bucket Resident 状态和 reusable KV cache
    不会因 Epoch 或保存边界被拆成多个函数调用。
    """

    # ------------------------------- 校验数据源与输出约束 -------------------------------

    # LoRA resident schedule 必须由真实 cycler 提供数据。
    if text_pair_cycler is None:
        # 不允许回退 synthetic 数据。
        raise ValueError("train_qwen_lora_resident_schedule requires a text_pair_cycler")
    if training_mode is not None and getattr(text_pair_cycler, "training_mode", training_mode) != training_mode:
        raise ValueError("Training data and model training modes must agree")

    # LoRA resident schedule 必须写 metrics。
    if metrics_jsonl_path is None:
        # GUI 依赖 metrics JSONL 渲染训练状态。
        raise ValueError("train_qwen_lora_resident_schedule requires metrics_jsonl_path")

    # total_steps 必须为正。
    if total_steps <= 0:
        # 0 step 没有训练意义。
        raise ValueError("total_steps must be positive")

    # ------------------------------- 校验 Epoch 与恢复坐标 -------------------------------

    # epoch_steps 若提供必须为正。
    if epoch_steps is not None and epoch_steps <= 0:
        # epoch 长度不能为 0。
        raise ValueError("epoch_steps must be positive when provided")

    # initial_completed_epochs 不能为负。
    if initial_completed_epochs < 0:
        # 已完成 epoch 数不能为负。
        raise ValueError("initial_completed_epochs cannot be negative")

    # initial_epoch_step 不能为负。
    if initial_epoch_step < 0:
        # 当前 epoch 内 step 不能为负。
        raise ValueError("initial_epoch_step cannot be negative")

    # 如果给出 epoch_steps，当前 epoch 位置必须小于 epoch 长度。
    if initial_global_step is None and epoch_steps is not None and initial_epoch_step >= epoch_steps:
        # 等于或超过时应折算为 completed_epochs。
        raise ValueError("initial_epoch_step must be smaller than epoch_steps")

    # metrics_total_target_steps 若提供必须为正。
    if metrics_total_target_steps is not None and metrics_total_target_steps <= 0:
        # 目标总步数不能为 0。
        raise ValueError("metrics_total_target_steps must be positive when provided")

    # ------------------------------- 校验保存、Cache 与 Profile 配置 -------------------------------

    # fixed_step_save_interval_steps 不能为负。
    if fixed_step_save_interval_steps < 0:
        # 负保存间隔没有语义。
        raise ValueError("fixed_step_save_interval_steps cannot be negative")
    if type(fixed_save_interval_windows) is not int or fixed_save_interval_windows < 0:
        raise ValueError("fixed_save_interval_windows must be a nonnegative integer")
    if fixed_save_interval_windows and fixed_step_save_interval_steps:
        raise ValueError("window-based and legacy microstep-based checkpoint intervals are mutually exclusive")

    # profile_steps 限制 debug profile 覆盖的前 N 个 step，None 表示不限步数。
    if profile_steps is not None and profile_steps < 0:
        # 负数没有可解释的 profile 范围。
        raise ValueError("profile_steps cannot be negative")

    # LoRA rank 必须为正，否则 resident adapter 路径没有可训练参数。
    if lora_rank <= 0:
        raise ValueError("lora_rank must be positive")

    # ------------------------------- 校验训练 Schedule 约束 -------------------------------

    # 校验 schedule。
    schedule.validate()

    # fixed-step checkpoint 会切分 loop，必须位于完整梯度累积窗口边界。
    if (
            fixed_step_save_interval_steps > 0
            and fixed_step_save_interval_steps % schedule.gradient_accumulation_steps != 0
    ):
        raise ValueError(
            "fixed_step_save_interval_steps must be divisible by schedule.gradient_accumulation_steps"
        )

    # ------------------------------- 标准化路径与 Metrics 绝对坐标 -------------------------------

    # model_path 标准化为 Path。
    model_path = Path(model_path)

    # metrics_path 标准化为 Path。
    metrics_path = Path(metrics_jsonl_path)

    # 有 epoch_steps 时，把初始 epoch 进度折算成 metrics 绝对偏移。
    if epoch_steps is not None:
        # 已完成 epoch 贡献 initial_completed_epochs * epoch_steps。
        metrics_absolute_step_offset = initial_completed_epochs * epoch_steps
    else:
        # 没有 epoch 概念时，绝对偏移从 0 开始。
        metrics_absolute_step_offset = 0

    # 加上当前 epoch 内已完成位置。
    metrics_absolute_step_offset += initial_epoch_step
    progress = None
    if type(initial_dataset_start_global_step) is not int or initial_dataset_start_global_step < 0:
        raise ValueError("initial_dataset_start_global_step must be a nonnegative integer")
    if initial_global_step is None and initial_dataset_start_global_step:
        raise ValueError("data-phase coordinates require an explicit initial_global_step")
    if initial_global_step is not None:
        progress = SampleProgress(text_pair_cycler.sample_fingerprint, text_pair_cycler.sample_cursor,
                                  text_pair_cycler.epoch_sample_count, initial_global_step, initial_epoch_step,
                                  dataset_start_global_step=initial_dataset_start_global_step)
        if progress.completed_epochs != initial_completed_epochs:
            raise ValueError("initial sample cursor and completed epochs disagree")
        metrics_absolute_step_offset = progress.global_step

    # metrics_target_steps 是 GUI 总目标步数。
    metrics_target_steps = (
            metrics_total_target_steps or metrics_absolute_step_offset + int(total_steps)
    )

    # ------------------------------- 初始化 Epoch 与保存状态 -------------------------------

    # current_completed_epochs 是训练开始时已完成 epoch 数。
    current_completed_epochs = int(initial_completed_epochs)

    # current_epoch_step 是当前 epoch 内位置。
    current_epoch_step = int(initial_epoch_step)

    # current_run_completed_steps 是当前进程从启动或 resume 位置开始实际完成的训练 step 数。
    # 它同时用于校验回调顺序、计算固定保存边界和确认连续 loop 是否完整报告全部 step。
    current_run_completed_steps = 0
    current_run_effective_loss_windows = 0
    pending_window_event: tuple[int, int, float] | None = None
    pending_window_checkpoint_step: int | None = None

    # ------------------------------- 构建唯一生产 Training Runtime -------------------------------

    # schedule_runtime 承载模型、参数 store、resident manager 和 optimizer，整个训练任务只初始化一次。
    schedule_runtime = build_qwen_lora_resident_training_runtime(
        # ------------------------------- 模型来源与计算设备 -------------------------------

        # model_path 指向原生 Qwen 模型目录或经过校验的项目训练产物目录。
        model_path=model_path,
        training_mode=training_mode,
        **({"action_representation":action_representation} if action_representation is not None else {}),
        reset_optimizer_on_mode_change=reset_optimizer_on_mode_change,
        inherit_optimizer=inherit_optimizer,

        # device 是模型计算、参数 Bucket 和 Continuous KV Pool 所在设备。
        device=device,

        # dtype 是设备侧参数、激活和 Full-Attention KV Cache 的计算精度。
        dtype=dtype,

        # ------------------------------- 训练与参数策略 -------------------------------

        # requested_schedule 提供层数、梯度累积和期望的 Checkpoint 重算粒度。
        requested_schedule=schedule,

        # learning_rate 是 Resident CPU AdamW 更新全部可训练参数时使用的学习率。
        learning_rate=learning_rate,

        # lora_rank 是 attention role 的兼容值；其余角色由完整 recipe 决定。
        lora_rank=lora_rank,
        lora_recipe=lora_recipe,
        native_vision_checkpointing=native_vision_checkpointing,
        frozen_compute=frozen_compute,

        # qat_routed_experts 控制 Routed Expert 参数加载后是否执行量化感知处理。
        qat_routed_experts=qat_routed_experts,

        # ------------------------------- 参数驻留与主机内存 -------------------------------


        # pinned_frozen_parameter_bytes 限制冻结主干 CPU Store 可转换为锁页内存的容量。
        pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,

        # The sole sequence limit includes history, current image and targets.
        max_context_tokens=int(text_pair_cycler.max_context_tokens),
    )

    # ------------------------------- 定义逐 Step 进度提交回调 -------------------------------

    def handle_accumulation_window_complete(absolute_step: int, supervised_tokens: int, weight_mass: float) -> None:
        nonlocal current_run_effective_loss_windows, pending_window_event, pending_window_checkpoint_step
        expected = metrics_absolute_step_offset + current_run_completed_steps + 1
        if absolute_step != expected or pending_window_event is not None:
            raise RuntimeError("accumulation-window event is duplicated or out of step order")
        if (type(supervised_tokens) is not int or supervised_tokens < 0
                or not math.isfinite(weight_mass) or weight_mass < 0
                or (supervised_tokens == 0) != (weight_mass == 0)):
            raise RuntimeError("accumulation-window event has invalid supervised token/weight mass")
        pending_window_event = (absolute_step, supervised_tokens, weight_mass)
        if supervised_tokens > 0 and weight_mass > 0:
            current_run_effective_loss_windows += 1
            if current_run_effective_loss_windows % fixed_save_interval_windows == 0:
                pending_window_checkpoint_step = absolute_step

    def handle_schedule_step_complete(
            absolute_completed_step: int,
            accumulation_window_complete: bool,
    ) -> None:
        # 回调需要更新外层 epoch/checkpoint 状态。
        nonlocal current_completed_epochs, current_epoch_step, current_run_completed_steps, progress
        nonlocal pending_window_event, pending_window_checkpoint_step

        # --------------------------- 校验并提交绝对 Step 顺序 ---------------------------

        # absolute_completed_step 必须与本次连续 loop 的下一步严格一致。
        expected_step = metrics_absolute_step_offset + current_run_completed_steps + 1

        if int(absolute_completed_step) != expected_step:
            raise RuntimeError(
                "training step callback is out of order: "
                f"expected={expected_step} actual={absolute_completed_step}"
            )
        if fixed_save_interval_windows and on_fixed_step_complete is not None:
            if accumulation_window_complete != (pending_window_event is not None):
                raise RuntimeError("closed-window progress requires its explicit token/weight event before saving")
            if pending_window_event is not None and pending_window_event[0] != absolute_completed_step:
                raise RuntimeError("accumulation-window event does not match this step")

        # 先提交本次调用内完成步数，后续固定保存间隔以 resume 起点为基准。
        current_run_completed_steps += 1

        # --------------------------- 推进 Epoch 内部坐标 ---------------------------

        # reached_epoch_boundary 标记当前 step 是否恰好结束一个 epoch。
        reached_epoch_boundary = False

        if progress is not None:
            previous_epoch = progress.completed_epochs
            progress = progress.advance(text_pair_cycler.sample_cursor)
            if progress.global_step != absolute_completed_step:
                raise RuntimeError("sample cursor and global microstep callback disagree")
            current_completed_epochs, current_epoch_step = progress.completed_epochs, progress.current_epoch_step
            reached_epoch_boundary = progress.completed_epochs > previous_epoch
        elif epoch_steps is not None:
            # 每完成一个训练 step，当前 epoch 位置前进 1。
            current_epoch_step += 1

            if current_epoch_step >= epoch_steps:
                # 单步回调最多跨一个 epoch 边界。
                current_completed_epochs += 1
                current_epoch_step = 0
                reached_epoch_boundary = True

        # --------------------------- 处理固定边界或训练终点 Checkpoint ---------------------------

        # 固定保存按本次启动/resume 后新增 step 计数，保证与 accumulation 起点稳定对齐。
        reached_fixed_save_boundary = (
                fixed_step_save_interval_steps > 0
                and current_run_completed_steps % fixed_step_save_interval_steps == 0
        ) or pending_window_checkpoint_step == absolute_completed_step
        # 训练终点也必须在 metrics 写入前保存，防止最终保存失败后 JSONL 进度领先于可恢复状态。
        stop_cursor = getattr(text_pair_cycler, "stop_sample_cursor", None)
        reached_current_run_end = (current_run_completed_steps == total_steps
            or (stop_cursor is not None and text_pair_cycler.sample_cursor == stop_cursor))

        if (reached_fixed_save_boundary or reached_current_run_end) and on_fixed_step_complete is not None:
            # 固定边界和最终短窗口都必须已经完成参数更新，才能保存可恢复状态。
            if not accumulation_window_complete:
                raise RuntimeError("checkpoint boundary must complete a gradient accumulation window")

            # 回调负责保存全量生产 checkpoint。
            on_fixed_step_complete(
                current_completed_epochs,
                current_epoch_step,
                int(absolute_completed_step),
                schedule_runtime.backbone_store,
                schedule_runtime.frozen_passthrough_store,
                schedule_runtime.resident_parameter_store,
                schedule_runtime.resident_optimizer,
            )
        pending_window_event = None
        pending_window_checkpoint_step = None

        # --------------------------- 通知 Epoch 完成事件 ---------------------------

        # epoch 通知不拆分训练 loop，也不改变梯度累积窗口。
        if reached_epoch_boundary and on_epoch_complete is not None:
            on_epoch_complete(current_completed_epochs)

    # ------------------------------- 选择是否注册 Step Callback -------------------------------

    # 只有需要逐 step epoch/checkpoint 通知时才注册回调。
    step_callback = (
        handle_schedule_step_complete
        if on_epoch_complete is not None or on_fixed_step_complete is not None
        else None
    )

    # ------------------------------- 执行唯一连续 Training Loop -------------------------------

    try:
        # 整个 schedule 只运行一个连续 loop，梯度和 reusable cache 不再跨函数边界传递。
        loop_result = run_qwen_lora_resident_training_loop(
            # --------------------------- Runtime 与执行步数 ---------------------------

            # runtime 持有本次任务唯一的模型、CPU 参数 Store、Bucket Manager 和 Resident Optimizer。
            runtime=schedule_runtime,

            # steps 是当前进程从启动或 resume 位置开始需要实际执行的训练 Step 数。
            steps=total_steps,

            # --------------------------- 训练数据与 Metrics 坐标 ---------------------------

            # text_pair_cycler 按生产顺序提供 Session Batch，并维护当前 Epoch 内的数据游标。
            text_pair_cycler=text_pair_cycler,

            # metrics_jsonl_path 是逐 Step 训练指标的持久化文件。
            metrics_jsonl_path=metrics_path,

            # metrics_run_name 标识该指标流来自 Resident Schedule 的唯一连续 Loop。
            metrics_run_name="qwen_lora_resident_schedule",

            # resume 后追加已有 JSONL；从零训练时重新创建指标文件。
            metrics_append=metrics_absolute_step_offset > 0,

            # metrics_step_offset 把本进程局部 Step 映射为跨 Epoch/Resume 的绝对 Step。
            metrics_step_offset=metrics_absolute_step_offset,

            # metrics_epoch_steps 用于计算并输出当前 Epoch 内进度；None 表示不展示 Epoch 坐标。
            metrics_epoch_steps=epoch_steps,

            # metrics_target_steps 是 GUI 进度条使用的完整训练目标 Step 数。
            metrics_target_steps=metrics_target_steps,

            # --------------------------- Continuous KV Cache ---------------------------

            # --------------------------- Profile 与逐 Step 回调 ---------------------------

            # profile_enabled 控制是否记录训练阶段耗时明细。
            profile_enabled=profile_enabled,

            # profile_steps 限制 Profile 覆盖的前 N 个 Step；None 表示不限制。
            profile_steps=profile_steps,

            # on_step_complete 推进 Epoch 坐标并触发固定间隔 Checkpoint；无需通知时为 None。
            on_step_complete=step_callback,
            fixed_step_save_interval_steps=(
                fixed_step_save_interval_steps if on_fixed_step_complete is not None else 0
            ),
            fixed_save_interval_windows=(fixed_save_interval_windows if on_fixed_step_complete is not None else 0),
            on_accumulation_window_complete=(handle_accumulation_window_complete
                if fixed_save_interval_windows and on_fixed_step_complete is not None else None),
            metrics_phase=(metrics_phase if progress is None else (metrics_phase or {})),
            initial_epoch_step=initial_epoch_step,
            initial_dataset_start_global_step=initial_dataset_start_global_step,
        )

        # --------------------------- 校验逐 Step 回调完整性 ---------------------------

        stopped_at_target = (getattr(text_pair_cycler, "stop_sample_cursor", None) is not None
                             and text_pair_cycler.sample_cursor == text_pair_cycler.stop_sample_cursor)
        if step_callback is not None and current_run_completed_steps != total_steps and not stopped_at_target:
            # callback 漏步会让 epoch 和 checkpoint 元数据落后于真实参数状态。
            raise RuntimeError(
                "training loop did not report every completed step: "
                f"reported={current_run_completed_steps} expected={total_steps}"
            )

    # ------------------------------- 关闭 Runtime 并处理清理异常 -------------------------------

    except BaseException:
        # 训练/保存异常是主错误；runtime 清理失败只记录，不能覆盖原始堆栈。
        try:
            schedule_runtime.close()
        except Exception:
            LOG.exception("训练失败后关闭调度 Runtime 时再次发生异常")
        raise
    else:
        # 正常结束时清理失败必须暴露给调用方。
        schedule_runtime.close()

        # run loop 返回时 Runtime 仍持有 resident 参数和传输池；关闭完成后重新采样，保证字段名与真实时点一致。
        loop_result = replace(
            loop_result,
            cuda_allocated_after_close_bytes=cuda_allocated_bytes(schedule_runtime.resolved_device),
        )

    # ------------------------------- 返回连续 Loop 结果 -------------------------------

    # schedule 不再包装单元素 segment 结果，直接返回唯一连续训练 loop 的结果。
    return loop_result


def qwen_layer_attention_mask(
        text_model: GuiPilotQwen3_5MoeTextModel,
        *,
        layer_type: str,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: QwenContinuousCache | QwenReadOnlyTrainingCache | None = None,
) -> torch.Tensor | None:
    # linear attention 使用 Qwen 自带线性 attention mask 更新。
    if layer_type == "linear_attention":
        # 返回形状由 Qwen linear attention 实现决定，通常与 [B, T] 对齐。
        return qwen_update_linear_attention_mask(
            text_model,
            attention_mask,
            past_key_values,
            query_length=int(hidden_states.shape[1]),
        )

    # create_causal_mask 返回 full attention 所需 causal mask。
    return qwen_create_causal_mask(
        config=text_model.config,
        inputs_embeds=hidden_states,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
    )


def qwen_attention_masks_by_layer_type(
        text_model: GuiPilotQwen3_5MoeTextModel,
        *,
        layer_types: Sequence[str],
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: QwenContinuousCache | QwenReadOnlyTrainingCache | None,
) -> dict[str, torch.Tensor | None]:
    # 同一轮 forward 中 mask 只依赖序列/cache 坐标，与具体层号和 hidden 数值无关。
    unique_layer_types = tuple(dict.fromkeys(str(layer_type) for layer_type in layer_types))
    return {
        layer_type: qwen_layer_attention_mask(
            text_model,
            layer_type=layer_type,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        for layer_type in unique_layer_types
    }


def run_qwen_window_layers(
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
        *,
        window: LayerWindow,
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: QwenContinuousCache | QwenReadOnlyTrainingCache | None = None,
        attention_masks_by_layer_type: dict[str, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    # ------------------------------- 准备执行环境 -------------------------------

    # CUDA 路径确保 Triton allocator 已安装，避免算子分配走错误路径。
    if hidden_states.device.type == "cuda":
        # hidden_states 形状 [B, T, hidden]，其 device 决定 allocator 设备。
        ensure_triton_allocator_for_cuda(hidden_states.device)

    # output 是逐层传递的隐藏状态，形状 [B, T, hidden]。
    output = hidden_states

    # ------------------------------- 解析共享 Attention Mask -------------------------------

    # 直接调用本函数时也只按 attention 类型构造一次 mask；生产 chunk runner 会传入跨窗口共享结果。
    resolved_attention_masks = attention_masks_by_layer_type

    if resolved_attention_masks is None:
        resolved_attention_masks = qwen_attention_masks_by_layer_type(
            text_model,
            layer_types=window.layer_types,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=cache_params,
        )

    # ------------------------------- 按顺序执行 Decoder Layer -------------------------------

    # window.layer_indices 已按模型执行顺序排列，参数 Runtime 据此连续预取后续 Bucket。
    for layer_index in window.layer_indices:
        # ------------------------------- 解析当前层信息 -------------------------------

        # ModuleList 索引的类型桩只返回 nn.Module；cast 收紧为真实 Decoder Layer，不改变对象。
        layer = cast(
            GuiPilotQwen3_5MoeDecoderLayer,
            text_model.layers[layer_index],
        )

        # layer_type 是当前层固定的 full_attention 或 linear_attention。
        layer_type = qwen_layer_type(text_model, layer_index)

        # 同类型层复用同一个 mask，避免每层重复构造及 full-attention GPU 同步。
        if layer_type not in resolved_attention_masks:
            raise RuntimeError(
                "missing precomputed attention mask for layer type: "
                f"{layer_type}"
            )

        # layer_mask 是当前 Attention 类型对应的共享 Mask；全可见 Full Attention 通常为 None。
        layer_mask = resolved_attention_masks[layer_type]

        # ------------------------------- 执行标准 Decoder Layer Forward -------------------------------

        # 所有层统一调用真实 Module Forward：
        # - Full Attention 由 Cache 组合 Committed Prefix KV 与当前 Suffix KV；
        # - Linear Replay 使用可写 Cache 发布新的 Conv/Recurrent State；
        # - Linear 训练 Suffix 由 Read-only Cache 保持 Base State 不变，并捕获独立 Safe Boundary。
        # 直接持有参数的叶子 Module 会自然触发永久 Forward Pre-Hook，H2D 不在此处显式调度。
        output = layer(
            output,
            position_embeddings=position_embeddings,
            attention_mask=layer_mask,
            position_ids=text_position_ids,
            past_key_values=cache_params,
        )

    # ------------------------------- 返回窗口输出 -------------------------------

    # 返回窗口末层输出，形状 [B, T, hidden]。
    return output


def run_qwen_no_grad_backbone(
        *,
        manager: ParameterBucketResidentManager,
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
        layer_types: tuple[str, ...],
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: QwenContinuousCache | None = None,
        attention_masks_by_layer_type: dict[str, torch.Tensor | None] | None = None,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "no_grad",
) -> torch.Tensor:
    # ------------------------------- 构造完整主干执行范围 -------------------------------

    # output 是当前隐藏状态，形状 [B, T, hidden]。
    output = hidden_states

    # backbone_span 只描述本次完整前向的层范围，不控制参数驻留；Module Hook 按真实 Bucket 依赖滚动传输。
    backbone_span = LayerWindow(
        index=0,
        start=0,
        end_exclusive=len(layer_types),
        layer_types=layer_types,
    )

    # ------------------------------- 准备共享 Attention Mask -------------------------------

    # 所有主干层共享序列/cache 坐标，Mask 在进入参数滚动前一次构造。
    resolved_attention_masks = attention_masks_by_layer_type

    if resolved_attention_masks is None:
        resolved_attention_masks = qwen_attention_masks_by_layer_type(
            text_model,
            layer_types=layer_types,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=cache_params,
        )

    # ------------------------------- 创建完整前向参数执行域 -------------------------------

    # 一个完整 no_grad Forward 只创建一个参数执行域，Bucket 可跨全部 Decoder Layer 连续预取。
    parameter_runtime = manager.parameter_execution(
        backbone_span.layer_indices,
        retain_for_backward=False,
    )

    with profile_stage(profiler, f"layers.{profile_scope}.nograd.materialize"):
        parameter_runtime.__enter__()

    # ------------------------------- 执行完整无梯度主干 -------------------------------

    try:
        # Replay 需要把完整 Prefix 写入 Cache，因此该路径不执行 Checkpoint Cache Snapshot/Restore。
        with (
                torch.no_grad(),
                profile_stage(profiler, f"layers.{profile_scope}.nograd.compute"),
        ):
            # output 依次经过全部 Decoder Layer，层内参数由永久 Module Hook 按需加载。
            output = run_qwen_window_layers(
                # ------------------------------- 模型与隐藏状态 -------------------------------

                # text_model 提供完整 Decoder Layer 列表和 Attention 配置。
                text_model,

                # output 是当前逐层传递的 Prefix Hidden State，形状为 [1, T, D_qwen]。
                output,

                # ------------------------------- 层范围与注意力位置 -------------------------------

                # backbone_span 覆盖全部 Decoder Layer，只描述执行范围，不控制参数驻留数量。
                window=backbone_span,

                # attention_mask 是 Replay Prefix 的有效 Token Mask，形状为 [1, T]。
                attention_mask=attention_mask,

                # Replay 的原始 position_ids 为 None，但 split helper 会生成从 0 到 T-1 的
                # text_position_ids，因此传到这里时不是 None，形状为 [1, T]。
                text_position_ids=text_position_ids,

                # position_embeddings=(cos, sin)，形状均为 [1, T, D_rope]，由所有 Full Attention 层复用。
                position_embeddings=position_embeddings,

                # ------------------------------- Cache 与预计算 Mask -------------------------------

                # cache_params 接收本轮 Replay 写出的 Full KV 和 Linear Attention State。
                cache_params=cache_params,

                # resolved_attention_masks 已按 Attention 类型预计算，避免每个 Decoder Layer 重复构造。
                attention_masks_by_layer_type=resolved_attention_masks,
            )

    except BaseException as primary_error:
        # 执行域异常退出会归还全局 Bucket，但不会拆除 Runtime 级永久 Hook。
        abort_parameter_execution(
            parameter_runtime,
            primary_error,
            context=f"{profile_scope}.nograd",
        )
        raise
    else:
        # 正常退出只归还本次 Forward 的 Bucket Slot。
        with profile_stage(profiler, f"layers.{profile_scope}.nograd.evict"):
            parameter_runtime.close()

    # 返回只读前缀/后缀处理后的隐藏状态。
    return output


def run_qwen_checkpointed_chunks(
        *,
        manager: ParameterBucketResidentManager,
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
        segments: tuple[LayerWindow, ...],
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache_params: QwenReadOnlyTrainingCache | None = None,
        attention_masks_by_layer_type: dict[str, torch.Tensor | None] | None = None,
        profiler: _TrainStepProfiler | None = None,
        profile_scope: str = "checkpoint",
) -> torch.Tensor:
    # output 是当前隐藏状态，形状 [B, T, hidden]。
    output = hidden_states
    # mask 与 checkpoint segment 无关；一次构造后同时供首次 no_grad forward 和 backward 重算使用。
    resolved_attention_masks = attention_masks_by_layer_type
    if resolved_attention_masks is None:
        resolved_attention_masks = qwen_attention_masks_by_layer_type(
            text_model,
            layer_types=tuple(layer_type for segment in segments for layer_type in segment.layer_types),
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=cache_params,
        )
    # 首次 checkpoint Forward 覆盖完整主干，只建立一个全局无梯度参数执行域。
    initial_parameter_execution = manager.parameter_execution(
        tuple(layer_index for segment in segments for layer_index in segment.layer_indices),
        retain_for_backward=False,
    )
    initial_parameter_execution.__enter__()

    try:
        # segment 只决定 activation checkpoint 边界，不再决定参数 Store 或 Hook 生命周期。
        for segment_index, segment in enumerate(segments):
            # 反向按 segment 倒序发生；当前段释放 Slot 时可以提前预取它前面的下一重算段。
            next_backward_layer_indices = (
                segments[segment_index - 1].layer_indices
                if segment_index > 0
                else ()
            )

            output = checkpoint(
                _CheckpointedQwenSegment(
                    manager,
                    text_model,
                    segment,
                    attention_mask,
                    text_position_ids,
                    position_embeddings,
                    next_backward_layer_indices=next_backward_layer_indices,
                    cache_params=cache_params,
                    attention_masks_by_layer_type=resolved_attention_masks,
                    profiler=profiler,
                    profile_scope=profile_scope,
                ),
                output,
                use_reentrant=True,
            )
    except BaseException as primary_error:
        abort_parameter_execution(
            initial_parameter_execution,
            primary_error,
            context=f"{profile_scope}.checkpoint_forward",
        )
        raise
    else:
        # 首次无梯度 Forward 完成后归还参数 Slot；永久 Hook 保持到 Runtime close。
        initial_parameter_execution.close()
    # 返回所有 segment 后的隐藏状态。
    return output


def layer_span_chunks(
        *,
        start: int,
        end_exclusive: int,
        chunk_size: int,
        layer_types: tuple[str, ...],
) -> tuple[LayerWindow, ...]:
    # chunk_size 必须为正。
    if chunk_size <= 0:
        # 0 层 chunk 无法调度。
        raise ValueError("chunk_size must be positive")
    # start/end_exclusive 必须构成合法半开区间。
    if start < 0 or end_exclusive < start:
        # 非法区间无法切层。
        raise ValueError("invalid layer span")
    # chunks 收集切出的 LayerWindow。
    chunks: list[LayerWindow] = []
    # 按 chunk_size 从 start 到 end_exclusive 切分。
    for chunk_start in range(start, end_exclusive, chunk_size):
        # chunk_end 不超过 end_exclusive。
        chunk_end = min(end_exclusive, chunk_start + chunk_size)
        # 添加一个全局 layer index 坐标的窗口。
        chunks.append(
            LayerWindow(
                index=chunk_start,
                start=chunk_start,
                end_exclusive=chunk_end,
                layer_types=layer_types[chunk_start:chunk_end],
            )
        )
    # 返回不可变 chunk 列表。
    return tuple(chunks)


def load_frozen_backbone_store_from_source(
        *,
        training_model: torch.nn.Module,
        model_path: Path,
        dtype: torch.dtype,
        model_manifest: SafetensorsModelManifest,
) -> tuple[CpuMasterParameterStore, CpuMasterParameterStore | None, ResidentWindowStats]:
    """使用 Runtime 已解析的 manifest 加载冻结 decoder 主干和导出透传权重。"""

    # resolved_model_path 是用于权重读取和 manifest 一致性校验的规范化模型目录。
    resolved_model_path = Path(model_path)

    # manifest 必须与 model_path 指向同一目录，禁止把两套模型权重静默混用。
    if model_manifest.model_path.resolve(strict=False) != resolved_model_path.resolve(strict=False):
        raise ValueError(
            "model_manifest does not belong to model_path: "
            f"manifest={model_manifest.model_path} model_path={resolved_model_path}"
        )

    # load_started_at 只统计真实权重读取和连续 CPU bucket 打包，不重复计算已复用的 manifest 扫描。
    load_started_at = perf_counter()

    # model_parameter_names 用于识别本地模型没有实例化、但完整导出仍必须保留的原生冻结权重。
    model_parameter_names = {name for name, _parameter in training_model.named_parameters()}
    position_migration = prepare_history_position_migration(resolved_model_path)
    removed_model_names = set(() if position_migration is None else position_migration.removed_model_names)
    if removed_model_names & model_parameter_names:
        raise ValueError('history position migration requires a model without the retired frame-index table')

    # 冻结主干只包含 base decoder layer 参数；LoRA 虽然在 layer 路径下，但属于 resident 训练参数。
    # entry.layer_index 来自 safetensors 参数名解析，非 None 表示该参数属于 language_model.layers.N。
    backbone_entry_names = tuple(
        # entry.name 保留外部 safetensors 原始参数名，后续 loader 再映射为 GuiVLAModel 内部参数名。
        entry.name
        for entry in model_manifest.entries.values()
        if entry.layer_index is not None and not is_lora_parameter_name(entry.name)
    )

    if not backbone_entry_names:
        # 没有任何 decoder layer 参数说明 model_path 不是可训练/可恢复的 Qwen 模型目录。
        raise RuntimeError("Cannot load frozen backbone: model manifest has no decoder layer tensors")

    # passthrough_entry_names 只包含本地 forward 不使用的原生非主干权重，例如 Qwen MTP 预测头。
    # 它们不进入 GPU resident manager、pinning 或 optimizer，只在 CPU 中原样保留供 checkpoint 导出。
    passthrough_entry_names = tuple(
        entry.name
        for entry in model_manifest.entries.values()
        if (
                entry.layer_index is None
                and not is_lora_parameter_name(entry.name)
                and entry.name not in removed_model_names
                and DEFAULT_QWEN_WEIGHT_NAME_MAPPING.model_parameter_name(entry.name) not in model_parameter_names
                and entry.name not in model_parameter_names
        )
    )

    # 将筛出的冻结主干参数加载进连续 CPU bucket store。
    # dtype 通常为 bf16；冻结主干不维护 optimizer master/moment，只负责 H2D 推理/反向重算读取。
    backbone_store = load_cpu_master_store_from_safetensors(
        model_manifest,
        names=backbone_entry_names,
        dtype=dtype,
        model_name_prefix="qwen.",
        bucket_by_layer=True,
    )

    # 未实例化的冻结权重使用独立连续 store，避免与最后一个 decoder layer 混入同一 H2D bucket。
    frozen_passthrough_store = (
        load_cpu_master_store_from_safetensors(
            model_manifest,
            names=passthrough_entry_names,
            dtype=dtype,
            model_name_prefix="qwen.",
            preserve_source_dtype=True,
        )
        if passthrough_entry_names
        else None
    )

    # load_seconds 只覆盖真实参数加载和 bucket 打包耗时。
    load_seconds = perf_counter() - load_started_at

    # store.names 是内部模型参数名，例如 qwen.model.language_model.layers.0...。
    # 再次按 layer_index 过滤用于统计，防止未来 manifest 扩展时把非主干条目混入统计。
    backbone_names = tuple(
        name
        for name in backbone_store.names
        if backbone_store.spec(name).layer_index is not None
    )

    if not backbone_names:
        # store 构建成功但没有主干参数，属于名称映射或 manifest 解析错误。
        raise ValueError("backbone parameter store has no Qwen layer tensors")

    # layer_indices 是本次冻结主干覆盖的真实 decoder layer 编号集合，用于 resident stats 和日志展示。
    layer_indices = tuple(
        sorted({int(backbone_store.spec(name).layer_index) for name in backbone_names})
    )

    # total_params 统计冻结主干参数量；LoRA 和非主干常驻参数不计入这里。
    total_params = sum(int(backbone_store.spec(name).numel) for name in backbone_names)

    # ResidentWindowStats 复用 resident window 的统计结构；冻结主干一次性加载 CPU store，所以 window_index 固定为 0。
    return backbone_store, frozen_passthrough_store, ResidentWindowStats(
        # window_index=0 表示这是全冻结主干 store 的加载统计，不是某个滚动训练窗口。
        window_index=0,
        # layer_indices 记录所有冻结 decoder layer，供上层日志确认覆盖范围。
        layer_indices=layer_indices,
        # names 记录 CPU bucket store 中实际参与冻结主干调度的内部参数名。
        names=backbone_names,
        # tensor_count 是冻结主干 tensor 数量。
        tensor_count=len(backbone_names),
        # total_params 是冻结主干参数总量。
        total_params=total_params,
        # load_seconds 是 CPU 侧读取 safetensors 并打包 bucket 的耗时。
        load_seconds=load_seconds,
        # materialize_seconds 为 0：GPU materialize 由 transfer pool 在训练时滚动完成，不在这里发生。
        materialize_seconds=0.0,
    )


def derive_layer_resident_schedule(
        requested_schedule: TrainingScheduleConfig,
        backbone_store: CpuMasterParameterStore,
) -> TrainingScheduleConfig:
    """Validate the per-layer layout and resolve the single R control.

    No byte budget shrinks checkpoint width behind the user's back. If R is
    larger than the model, only the useful model layers are allocated.
    """
    requested_schedule.validate()
    effective_r = min(requested_schedule.max_resident_layers, requested_schedule.num_layers)
    layout = plan_layer_residency(backbone_store, max_resident_layers=effective_r)
    if len(layout.layer_to_bucket) != requested_schedule.num_layers:
        raise ValueError("frozen parameter layout does not cover every decoder layer")
    return replace(
        requested_schedule,
        max_resident_layers=effective_r,
        resident_bucket_slots=effective_r,
    )




def resolve_pinned_host_parameter_budget(
        backbone_store: CpuMasterParameterStore,
        *,
        pinned_frozen_parameter_bytes: int,
) -> int:
    """按可见完整 CPU bucket 存储容量限制预算，包含参数间对齐字节。"""

    # 用户配置的 pinned 冻结参数预算不能为负；0 表示不 pin 冻结主干参数。
    if pinned_frozen_parameter_bytes < 0:
        raise ValueError("pinned_frozen_parameter_bytes cannot be negative")

    # 与 plan_pinning_by_budget 使用同一整 bucket 成本口径。Subset 中多个
    # 参数可共享一个底层 bucket；只计可见 bucket 一次，但不能只计参数 payload。
    # 这是现有 CPU uint8 storage 容量，不是 CUDA host allocator 的二次幂取整。
    loaded_backbone_bytes = sum(
        backbone_store.bucket_storage(index).numel()
        for index in backbone_store.visible_bucket_indices()
    )

    # pinned_backbone_budget_bytes 不得超过用户预算，也不超过可见 bucket 总容量。
    pinned_backbone_budget_bytes = min(loaded_backbone_bytes, int(pinned_frozen_parameter_bytes))

    LOG.info(
        "冻结参数锁页预算 | 配置：%.3f GiB | 实际：%.3f GiB | "
        "口径：可见CPU Bucket存储容量（含对齐，不含锁页分配器取整）",
        pinned_frozen_parameter_bytes / 1024 ** 3,
        pinned_backbone_budget_bytes / 1024 ** 3,
    )

    # 返回真正交给冻结主干 bucket pinning 计划的字节预算。
    return pinned_backbone_budget_bytes


def apply_pinned_host_parameter_plan(
        backbone_store: CpuMasterParameterStore,
        *,
        resolved_schedule: TrainingScheduleConfig,
        pinned_backbone_budget_bytes: int,
) -> None:
    """按最终 layer 顺序把预算内冻结主干 bucket 转为 pinned CPU storage。"""

    # resolved_pinned_budget_bytes 把调用方预算标准化为整数，单位始终是字节。
    resolved_pinned_budget_bytes = int(pinned_backbone_budget_bytes)

    if resolved_pinned_budget_bytes <= 0:
        # 0 预算不申请或解除锁页；已有 pinned 参数也必须如实报告。
        # 逐参数统计实际 payload，而不是新增预算或可能含 padding 的 bucket 容量。
        pinned_bytes = skipped_bytes = pinned_count = skipped_count = 0
        for name in backbone_store.names:
            tensor = backbone_store.tensor(name)
            payload_bytes = tensor.numel() * tensor.element_size()
            if tensor.is_pinned():
                pinned_bytes += payload_bytes
                pinned_count += 1
            else:
                skipped_bytes += payload_bytes
                skipped_count += 1
        LOG.info(
            "冻结参数锁页结果 | 已锁页：%.3f GiB（%d 个张量）| 未锁页：%.3f GiB（%d 个张量）",
            pinned_bytes / 1024 ** 3,
            pinned_count,
            skipped_bytes / 1024 ** 3,
            skipped_count,
        )
        return

    # pinned 优先级按 layer 顺序推进，匹配前向/反向执行顺序。
    pinning_plan = backbone_store.plan_pinning_by_budget(
        resolved_pinned_budget_bytes,
        preferred_layer_indices=tuple(range(int(resolved_schedule.num_layers))),
    )

    # pin_by_plan 将预算内 bucket storage 转成 pinned 内存；失败时提示用户显式降低 CLI 预算。
    try:
        applied_plan = backbone_store.pin_by_plan(pinning_plan)
    except RuntimeError as exc:
        raise RuntimeError(
            "Failed to allocate pinned frozen parameter buckets. "
            "Reduce --pinned-frozen-parameter-gb and restart training. "
            f"requested_bytes={resolved_pinned_budget_bytes}"
        ) from exc

    LOG.info(
        "冻结参数锁页结果 | 已锁页：%.3f GiB（%d 个张量）| 未锁页：%.3f GiB（%d 个张量）",
        applied_plan.pinned_bytes / 1024 ** 3,
        len(applied_plan.names),
        applied_plan.skipped_bytes / 1024 ** 3,
        len(applied_plan.skipped_names),
    )


def register_frozen_host_parameter_plan(
        backbone_store: CpuMasterParameterStore, *, resolved_schedule: TrainingScheduleConfig,
        pinned_backbone_budget_bytes: int, device: torch.device,
):
    """Runtime-only in-place registration; never silently copies on failure."""
    if pinned_backbone_budget_bytes <= 0:
        # Compatibility utility's zero path is read-only and reports existing
        # state. It does NOT allocate a pinned replacement or register pages.
        apply_pinned_host_parameter_plan(backbone_store, resolved_schedule=resolved_schedule,
                                        pinned_backbone_budget_bytes=0)
        return None
    from guipilot.training.host_registration import FrozenHostRegistrationOwner
    plan = backbone_store.plan_pinning_by_budget(
        int(pinned_backbone_budget_bytes),
        preferred_layer_indices=tuple(range(int(resolved_schedule.num_layers))),
    )
    try:
        owner = FrozenHostRegistrationOwner.from_store(backbone_store, plan=plan, device=device)
    except Exception as error:
        raise RuntimeError(
            "Failed to register existing frozen CPU parameter storage in place; "
            "no copying pin_memory fallback was used. Reduce --pinned-frozen-parameter-gb "
            "or inspect CUDA registration support/lifetime diagnostics."
        ) from error
    pinned_bytes = sum(backbone_store.tensor(name).numel()*backbone_store.tensor(name).element_size()
                       for name in backbone_store.names if backbone_store.tensor(name).is_pinned())
    LOG.info(
        "冻结CPU权重锁页 | 方式：原地注册（不复制）| 已锁页数据：%.3f GiB | 本次注册：%.3f GiB | 页覆盖：%.3f GiB | 注册块：%d",
        pinned_bytes/1024**3, 0 if owner is None else owner.registered_payload_bytes/1024**3,
        0 if owner is None else owner.page_covered_bytes/1024**3, 0 if owner is None else owner.region_count,
    )
    return owner


def frozen_host_registration_metrics(runtime) -> dict[str, int | bool | str]:
    owner = getattr(runtime, "frozen_host_registration_owner", None)
    return {
        "frozen_host_pinning_strategy": "in_place_host_register",
        "frozen_host_registered_payload_bytes": 0 if owner is None else int(owner.registered_payload_bytes),
        "frozen_host_registered_page_bytes": 0 if owner is None else int(owner.page_covered_bytes),
        "frozen_host_registered_bucket_count": 0 if owner is None else int(owner.region_count),
        "frozen_host_registration_quarantined": bool(owner is not None and owner.quarantined),
        "frozen_host_registration_accounting": "external_registered_pages_not_in_torch_host_allocator",
    }


def build_shared_parameter_transfer_pool(
        training_model: torch.nn.Module,
        backbone_store: CpuMasterParameterStore,
        *,
        resolved_schedule: TrainingScheduleConfig,
        target_device: torch.device,
        defer_storage: bool = False,
) -> LayerParameterTransferPool:
    """Allocate R independent layer-sized regions, never R uniform max buckets.

    Each checkpoint group assigns its largest layer to home 0, next to home 1,
    etc. A home's capacity is the maximum real footprint assigned to it. Busy
    homes defer prefetch rather than borrowing another layer's space.
    """
    layout = plan_layer_residency(
        backbone_store, max_resident_layers=resolved_schedule.max_resident_layers,
    )
    return LayerParameterTransferPool(
        training_model,
        bucket_slot_count=len(layout.slot_capacities_bytes),
        slot_capacities_bytes=layout.slot_capacities_bytes,
        bucket_home_slots=layout.bucket_home_slots,
        device=target_device,
        defer_storage=defer_storage,
    )




class _CheckpointedQwenSegment:
    def __init__(
            self,
            manager: ParameterBucketResidentManager,
            text_model: GuiPilotQwen3_5MoeTextModel,
            segment: LayerWindow,
            attention_mask: torch.Tensor,
            text_position_ids: torch.Tensor | None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            *,
            next_backward_layer_indices: tuple[int, ...],
            cache_params: QwenReadOnlyTrainingCache | None = None,
            attention_masks_by_layer_type: dict[str, torch.Tensor | None] | None = None,
            profiler: _TrainStepProfiler | None = None,
            profile_scope: str = "checkpoint",
    ) -> None:
        # manager 负责 checkpoint forward/backward 重算时 materialize/evict 参数。
        self.manager = manager
        # text_model 是 Qwen language_model。
        self.text_model = text_model
        # segment 只定义 activation checkpoint 重算边界，不创建参数 Store 视图。
        self.segment = segment
        # attention_mask 形状 [B, T] 或 attention 实现要求的 mask。
        self.attention_mask = attention_mask
        # text_position_ids 形状 [B, T]。
        self.text_position_ids = text_position_ids
        # position_embeddings 是 rotary_emb 结果。
        self.position_embeddings = position_embeddings
        # 当前 Segment 反向释放 Slot 后，可提前预取它前面的下一重算 Segment。
        self.next_backward_layer_indices = next_backward_layer_indices
        # cache_params 是 Qwen continuous cache。
        self.cache_params = cache_params
        # attention_masks_by_layer_type 在所有 resident chunk 和 checkpoint 重算之间复用。
        self.attention_masks_by_layer_type = attention_masks_by_layer_type
        # profiler 记录阶段耗时。
        self.profiler = profiler
        # profile_scope 是 profile 名称前缀。
        self.profile_scope = profile_scope

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Reentrant Checkpoint 首次 Forward 运行在 no_grad，直接复用外层完整主干执行域。
        is_recompute = torch.is_grad_enabled()
        mode = "grad" if is_recompute else "nograd"
        parameter_runtime = (
            self.manager.parameter_execution(
                self.segment.layer_indices,
                retain_for_backward=True,
                prefetch_layer_indices=self.next_backward_layer_indices,
            )
            if is_recompute
            else self.manager.current_execution()
        )

        if is_recompute:
            with profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.materialize"):
                parameter_runtime.__enter__()

        # Snapshot/Restore 保证首次 Forward 和 Backward 重算都不会重复写 Continuous Cache。
        cache_snapshot = snapshot_qwen_cache_layers_for_checkpoint(
            self.cache_params,
            self.segment.layer_indices,
        )

        try:
            with profile_stage(self.profiler, f"layers.{self.profile_scope}.{mode}.compute"):
                output = run_qwen_window_layers(
                    self.text_model,
                    hidden_states,
                    window=self.segment,
                    attention_mask=self.attention_mask,
                    text_position_ids=self.text_position_ids,
                    position_embeddings=self.position_embeddings,
                    cache_params=self.cache_params,
                    attention_masks_by_layer_type=self.attention_masks_by_layer_type,
                )
        except BaseException as primary_error:
            try:
                restore_qwen_cache_layers_after_checkpoint(self.cache_params, cache_snapshot)
            except BaseException as cleanup_error:
                primary_error.add_note(f"checkpoint cache restore also failed: {cleanup_error}")

            if is_recompute:
                abort_parameter_execution(
                    parameter_runtime,
                    primary_error,
                    context=f"{self.profile_scope}.checkpoint_recompute",
                )
            raise
        else:
            try:
                # 正常计算也必须恢复 Snapshot，避免 Checkpoint 重算重复推进 Cache State。
                restore_qwen_cache_layers_after_checkpoint(self.cache_params, cache_snapshot)
            except BaseException as primary_error:
                if is_recompute:
                    # Cache 恢复失败后不会进入该段 Backward，立即取消其参数引用并归还 Slot。
                    abort_parameter_execution(
                        parameter_runtime,
                        primary_error,
                        context=f"{self.profile_scope}.checkpoint_cache_restore",
                    )
                raise

            if is_recompute:
                # Forward 执行域关闭后，永久 Backward Hook 继续持有真实使用过的 Bucket。
                parameter_runtime.close()
            return output


def _qwen_prefix_state_names_for_layers(
        layer_types: Sequence[str],
        layer_indices: Sequence[int],
) -> tuple[str, ...]:
    names: list[str] = []
    for layer_index in layer_indices:
        layer_type = str(layer_types[int(layer_index)])
        if layer_type == "full_attention":
            names.extend((
                _qwen_prefix_cache_tensor_name(layer_index, "full_key"),
                _qwen_prefix_cache_tensor_name(layer_index, "full_value"),
            ))
        elif layer_type == "linear_attention":
            names.extend((
                _qwen_prefix_cache_tensor_name(layer_index, "linear_conv"),
                _qwen_prefix_cache_tensor_name(layer_index, "linear_recurrent"),
            ))
        else:
            raise ValueError(f"unsupported Qwen layer type {layer_type!r}")
    return tuple(names)


class _CheckpointedQwenPrefixTransitionSegment:
    def __init__(
            self,
            manager: ParameterBucketResidentManager,
            text_model: GuiPilotQwen3_5MoeTextModel,
            segment: LayerWindow,
            attention_mask: torch.Tensor,
            text_position_ids: torch.Tensor | None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            *,
            layer_types: tuple[str, ...],
            output_identity: QwenPrefixBoundaryIdentity,
            base_boundary: QwenPrefixBoundary | None,
            next_backward_layer_indices: tuple[int, ...],
            attention_masks_by_layer_type: dict[str, torch.Tensor | None],
            profiler: _TrainStepProfiler | None,
    ) -> None:
        self.manager = manager
        self.text_model = text_model
        self.segment = segment
        self.attention_mask = attention_mask
        self.text_position_ids = text_position_ids
        self.position_embeddings = position_embeddings
        self.layer_types = layer_types
        self.output_identity = output_identity
        self.base_boundary = base_boundary
        self.next_backward_layer_indices = next_backward_layer_indices
        self.attention_masks_by_layer_type = attention_masks_by_layer_type
        self.profiler = profiler
        self.state_names = _qwen_prefix_state_names_for_layers(
            layer_types,
            segment.layer_indices,
        )

    def __call__(
            self,
            hidden_states: torch.Tensor,
            *base_state_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if self.base_boundary is None:
            if base_state_tensors:
                raise ValueError("initial prefix transition cannot receive base cache tensors")
            local_base = None
        else:
            if len(base_state_tensors) != len(self.state_names):
                raise ValueError("prefix transition checkpoint received the wrong cache tensor count")
            base_mapping = self.base_boundary.tensor_mapping()
            base_mapping.update(zip(self.state_names, base_state_tensors, strict=True))
            local_base = QwenPrefixBoundary.from_mapping(
                self.base_boundary.identity,
                base_mapping,
            )

        cache = _QwenDifferentiableTransitionCache(
            layer_types=self.layer_types,
            output_identity=self.output_identity,
            base_boundary=local_base,
        )
        is_recompute = torch.is_grad_enabled()
        parameter_runtime = (
            self.manager.parameter_execution(
                self.segment.layer_indices,
                retain_for_backward=True,
                prefetch_layer_indices=self.next_backward_layer_indices,
            )
            if is_recompute
            else self.manager.current_execution()
        )
        if is_recompute:
            with profile_stage(
                    self.profiler,
                    "train_step.prefix_vjp.layers.grad.materialize",
            ):
                parameter_runtime.__enter__()
        try:
            with profile_stage(
                    self.profiler,
                    f"train_step.prefix_vjp.layers.{'grad' if is_recompute else 'nograd'}.compute",
            ):
                output = run_qwen_window_layers(
                    self.text_model,
                    hidden_states,
                    window=self.segment,
                    attention_mask=self.attention_mask,
                    text_position_ids=self.text_position_ids,
                    position_embeddings=self.position_embeddings,
                    cache_params=cache,
                    attention_masks_by_layer_type=self.attention_masks_by_layer_type,
                )
                state_tensors = tuple(
                    tensor for _name, tensor in cache.output_tensors_for_layers(
                        self.segment.layer_indices
                    )
                )
        except BaseException as primary_error:
            if is_recompute:
                abort_parameter_execution(
                    parameter_runtime,
                    primary_error,
                    context="prefix_vjp.checkpoint_recompute",
                )
            raise
        else:
            if is_recompute:
                parameter_runtime.close()
            return (output, *state_tensors)


def run_qwen_checkpointed_prefix_transition(
        *,
        manager: ParameterBucketResidentManager,
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
        segments: tuple[LayerWindow, ...],
        layer_types: tuple[str, ...],
        attention_mask: torch.Tensor,
        text_position_ids: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        output_identity: QwenPrefixBoundaryIdentity,
        base_boundary: QwenPrefixBoundary | None,
        profiler: _TrainStepProfiler | None = None,
) -> QwenPrefixBoundary:
    """Replay one prefix delta with segment checkpointing and explicit cache outputs."""

    cache_for_masks = _QwenDifferentiableTransitionCache(
        layer_types=layer_types,
        output_identity=output_identity,
        base_boundary=base_boundary,
    )
    attention_masks = qwen_attention_masks_by_layer_type(
        text_model,
        layer_types=layer_types,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        past_key_values=cache_for_masks,
    )
    # Reentrant checkpoint needs a grad-enabled input even when this prefix is
    # old frozen text only.  The zero anchor does not detach a real visual or
    # partitioned-embedding graph when one exists.
    anchor = hidden_states.new_zeros((), requires_grad=True)
    output = hidden_states + anchor * 0
    base_mapping = {} if base_boundary is None else base_boundary.tensor_mapping()
    boundary_outputs: dict[str, torch.Tensor] = {}
    initial_parameter_execution = manager.parameter_execution(
        tuple(layer_index for segment in segments for layer_index in segment.layer_indices),
        retain_for_backward=False,
    )
    initial_parameter_execution.__enter__()
    try:
        for segment_index, segment in enumerate(segments):
            state_names = _qwen_prefix_state_names_for_layers(
                layer_types,
                segment.layer_indices,
            )
            state_inputs = (
                ()
                if base_boundary is None
                else tuple(base_mapping[name] for name in state_names)
            )
            result = checkpoint(
                _CheckpointedQwenPrefixTransitionSegment(
                    manager,
                    text_model,
                    segment,
                    attention_mask,
                    text_position_ids,
                    position_embeddings,
                    layer_types=layer_types,
                    output_identity=output_identity,
                    base_boundary=base_boundary,
                    next_backward_layer_indices=(
                        segments[segment_index - 1].layer_indices
                        if segment_index > 0
                        else ()
                    ),
                    attention_masks_by_layer_type=attention_masks,
                    profiler=profiler,
                ),
                output,
                *state_inputs,
                use_reentrant=True,
            )
            if not isinstance(result, tuple):
                raise RuntimeError("prefix transition checkpoint must return hidden and cache tensors")
            output = result[0]
            state_outputs = result[1:]
            if len(state_outputs) != len(state_names):
                raise RuntimeError("prefix transition checkpoint returned the wrong cache tensor count")
            boundary_outputs.update(zip(state_names, state_outputs, strict=True))
    except BaseException as primary_error:
        abort_parameter_execution(
            initial_parameter_execution,
            primary_error,
            context="prefix_vjp.checkpoint_forward",
        )
        raise
    else:
        initial_parameter_execution.close()

    ordered_names = _qwen_prefix_state_names_for_layers(
        layer_types,
        tuple(range(len(layer_types))),
    )
    return QwenPrefixBoundary(
        identity=output_identity,
        tensors=tuple((name, boundary_outputs[name]) for name in ordered_names),
    )


def snapshot_qwen_cache_layers_for_checkpoint(
        cache_params: QwenContinuousCache | QwenReadOnlyTrainingCache | None,
        layer_indices: Sequence[int],
) -> tuple[QwenCacheLayerSnapshot, ...] | tuple[int, ...] | None:
    # 没有 cache 时无需 snapshot。
    if cache_params is None:
        # 返回 None 表示无状态。
        return None
    # checkpointed cache 必须支持 snapshot/restore。
    if not hasattr(cache_params, "snapshot_layers") or not hasattr(cache_params, "restore_layers"):
        # 否则 activation checkpoint 重算会重复写 cache。
        raise RuntimeError("Qwen checkpointed cache requires replay-safe snapshot_layers/restore_layers support")
    # 返回指定 layer 的 cache snapshot。
    return cache_params.snapshot_layers(tuple(layer_indices))


def restore_qwen_cache_layers_after_checkpoint(
        cache_params: QwenContinuousCache | QwenReadOnlyTrainingCache | None,
        snapshot: tuple[QwenCacheLayerSnapshot, ...] | tuple[int, ...] | None,
) -> None:
    # 没有 cache 时无需恢复。
    if cache_params is None:
        # 直接返回。
        return
    # 有 cache 时必须提供 snapshot。
    if snapshot is None:
        # 缺少 snapshot 无法保证重算无副作用。
        raise RuntimeError("Qwen checkpointed cache restore requested without a snapshot")
    # 恢复指定层 cache。
    cache_params.restore_layers(snapshot)


class QwenReadOnlyTrainingCacheLayer:
    def __init__(
            self,
            parent: QwenReadOnlyTrainingCache,
            layer: QwenContinuousCacheLayer,
    ) -> None:
        # parent 是 read-only cache 总包装器。
        self._parent = parent
        # layer 是原始 cache layer。
        self._layer = layer

    @property
    def layer_type(self) -> str:
        # Layer 类型由原始 Continuous Cache 的唯一类型表提供。
        return self._layer.layer_type

    @property
    def model_layer_index(self) -> int:
        # 模型层号直接读取原始 Cache Layer。
        return self._layer.model_layer_index

    @property
    def has_previous_state(self) -> bool:
        # Previous-State 标记随原始 Cache Layer 更新，不在包装层复制。
        return self._layer.has_previous_state

    @property
    def conv_states(self) -> torch.Tensor:
        # 单 Token causal-conv Kernel 会原位滚动状态，因此只读路径必须返回私有副本。
        return self._parent.linear_boundary_state(
            self._layer,
            state_name="linear_conv",
        ).clone()

    @property
    def recurrent_states(self) -> torch.Tensor:
        # Gated Delta Kernel 只读取 initial state 并返回新状态；保留 boundary leaf 的梯度路径。
        return self._parent.linear_boundary_state(
            self._layer,
            state_name="linear_recurrent",
        )

    def update_full_attention(self, key_states: torch.Tensor, value_states: torch.Tensor) -> tuple[
        torch.Tensor, torch.Tensor]:
        # full_layer_index 是 full attention cache pool 中的层号。
        full_layer_index = self._layer.full_layer_index
        # 该方法只能用于 full attention 层。
        if full_layer_index is None:
            # 防止 linear attention 层误调用。
            raise ValueError("full-attention update called on a non-full-attention layer")

        # base_state 是当前只读 Cache 绑定的 Committed Prefix。
        base_state = self._layer.cache.base_state

        # base_token_count 是 committed prefix 的 token 数。
        base_token_count = (
            0
            if base_state is None
            else int(base_state.context_token_count)
        )

        # base_block_table 是 committed prefix KV block 表。
        base_block_table = (
            ()
            if base_state is None
            else base_state.full_kv_block_table
        )

        # pool 是 full attention KV block pool。
        pool = self._layer.cache.full_kv_pool
        # batch_size 是 suffix batch 行数 B。
        batch_size = int(key_states.shape[0])
        # base_keys 初始为空。
        base_keys: torch.Tensor | None = None
        # base_values 初始为空。
        base_values: torch.Tensor | None = None
        # 有 committed prefix 时，从 KV pool 读取 base key/value。
        if base_token_count > 0:
            # 可微训练路径从独立 leaf 读取；普通路径仍从 Runtime KV pool 读取。
            boundary_pair = self._parent.full_attention_boundary_state(self._layer)
            if boundary_pair is None:
                # base_keys/base_values 形状通常 [base_T, heads, head_dim]。
                base_keys, base_values = pool.read_sequence(
                    layer_index=full_layer_index,
                    block_table=base_block_table,
                    token_count=base_token_count,
                )
            else:
                base_keys, base_values = boundary_pair
        # 逐样本构造 full attention 可见 KV。
        for batch_index in range(batch_size):
            # current_keys 是当前 suffix key，形状 [heads, suffix_T, head_dim] 或 Qwen 内部兼容形状。
            current_keys = key_states[batch_index]
            # current_values 是当前 suffix value。
            current_values = value_states[batch_index]
            # 捕获 safe boundary 所需的当前 suffix KV。
            self._parent.capture_full_attention_boundary(
                layer=self._layer,
                batch_index=batch_index,
                key_states=current_keys,
                value_states=current_values,
            )

        # 没有 committed prefix 时直接返回当前 suffix，避免无意义的逐样本 stack copy。
        if base_keys is None or base_values is None:
            return key_states, value_states

        # base KV 只转换一次为 [1, heads, base_T, head_dim]，再以只读 batch view 扩展。
        batched_base_keys = base_keys.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)
        batched_base_values = base_values.permute(1, 0, 2).unsqueeze(0).expand(batch_size, -1, -1, -1)

        # 单次批量 cat 输出 [B, heads, base_T+suffix_T, head_dim]，避免 B 次 base 复制和最终 stack。
        return (
            torch.cat((batched_base_keys, key_states), dim=2),
            torch.cat((batched_base_values, value_states), dim=2),
        )

    def update_conv_state(self, conv_states: torch.Tensor) -> torch.Tensor:
        # read-only cache 不接受当前 forward 写入的新 conv_states。
        del conv_states
        # 返回原始 committed conv state。
        return self._layer.conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor) -> torch.Tensor:
        # read-only cache 不接受当前 forward 写入的新 recurrent_states。
        del recurrent_states
        # 返回原始 committed recurrent state。
        return self._layer.recurrent_states

    def get_seq_length(self) -> int:
        # 委托原始 cache layer 返回已提交序列长度。
        return self._layer.get_seq_length()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # 委托原始 cache layer 计算 mask size。
        return self._layer.get_mask_sizes(query_length)


class QwenReadOnlyTrainingCache:
    # checkpoint_safe=True 表示该 wrapper 自身支持 snapshot/restore 语义。
    checkpoint_safe = True
    # read_only_training_cache=True 让 layer forward 选择只读 cache 路径。
    read_only_training_cache = True

    def __init__(
            self,
            cache: QwenContinuousCache,
            *,
            prefix_boundary: QwenPrefixBoundary | None = None,
    ) -> None:
        # _cache 是原始 continuous cache。
        self._cache = cache
        self.prefix_boundary = prefix_boundary
        # A cache-boundary leaf needs a differentiable conv-state read even for
        # a one-token suffix; the model keeps the in-place inference kernel for
        # ordinary detached cache use.
        self.differentiable_transition_cache = prefix_boundary is not None
        self._prefix_boundary_tensors = (
            {} if prefix_boundary is None else prefix_boundary.tensor_mapping()
        )
        if prefix_boundary is not None:
            base_state = cache.base_state
            if base_state is None:
                raise ValueError("prefix boundary cannot be attached to a cache without base state")
            if int(prefix_boundary.identity.token_count) != int(base_state.context_token_count):
                raise ValueError("prefix boundary token count does not match read-only cache base")
        # layers 为每个原始 cache layer 包一层 read-only view。
        self.layers = [
            QwenReadOnlyTrainingCacheLayer(self, layer)
            for layer in cache.layers
        ]

    def full_attention_boundary_state(
            self,
            layer: QwenContinuousCacheLayer,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.prefix_boundary is None:
            return None
        model_layer_index = int(layer.model_layer_index)
        key_name = _qwen_prefix_cache_tensor_name(model_layer_index, "full_key")
        value_name = _qwen_prefix_cache_tensor_name(model_layer_index, "full_value")
        try:
            key_states = self._prefix_boundary_tensors[key_name]
            value_states = self._prefix_boundary_tensors[value_name]
        except KeyError as exc:
            raise ValueError(
                f"prefix boundary is missing full-attention state for layer {model_layer_index}"
            ) from exc
        return key_states, value_states

    def linear_boundary_state(
            self,
            layer: QwenContinuousCacheLayer,
            *,
            state_name: str,
    ) -> torch.Tensor:
        if state_name not in {"linear_conv", "linear_recurrent"}:
            raise ValueError(f"unsupported linear boundary state {state_name!r}")
        if self.prefix_boundary is None:
            return (
                layer.conv_states
                if state_name == "linear_conv"
                else layer.recurrent_states
            )
        name = _qwen_prefix_cache_tensor_name(int(layer.model_layer_index), state_name)
        try:
            single_state = self._prefix_boundary_tensors[name]
        except KeyError as exc:
            raise ValueError(
                f"prefix boundary is missing {state_name} for layer {layer.model_layer_index}"
            ) from exc
        batch_size = len(self._cache.full_kv_working_block_tables)
        if int(single_state.shape[0]) != 1:
            raise ValueError(f"committed {state_name} must have batch size 1")
        if batch_size == 1:
            return single_state
        expanded = single_state.expand(batch_size, *single_state.shape[1:])
        if state_name == "linear_conv":
            # The caller clones conv state because single-token kernels may
            # update it in place.
            return expanded
        # FLA recurrent initial-state kernels require a materialized contiguous
        # batch; contiguous() keeps a differentiable copy back to the leaf.
        return expanded.contiguous()

    def __len__(self) -> int:
        # 返回 cache layer 数。
        return len(self.layers)

    @property
    def boundary_delta_tokens(self) -> int:
        # Safe-Boundary 长度始终读取原始 Cache，避免包装层复制后发生状态分叉。
        return int(self._cache.safe_commit_delta_tokens)

    def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 委托对应 layer 拼接 base KV，但不把 suffix 写回 committed cache。
        return self.layers[layer_idx].update_full_attention(key_states, value_states)

    def update_conv_state(
            self,
            conv_states: torch.Tensor,
            layer_idx: int,
    ) -> torch.Tensor:
        # 返回 committed conv state，不接受本次 forward 写入。
        return self.layers[layer_idx].update_conv_state(conv_states)

    def update_recurrent_state(
            self,
            recurrent_states: torch.Tensor,
            layer_idx: int,
    ) -> torch.Tensor:
        # 返回 committed recurrent state，不接受本次 forward 写入。
        return self.layers[layer_idx].update_recurrent_state(recurrent_states)

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        # 不指定层时，检查任意 linear attention 层是否有历史状态。
        if layer_idx is None:
            # 只对 linear attention 层检查 previous_state。
            return any(layer.has_previous_state for layer in self.layers if layer.layer_type == "linear_attention")
        # 指定层时返回该层状态标记。
        return self.layers[layer_idx].has_previous_state

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # full attention 层用 layer 自己的 seq length。
        if self.layers[layer_idx].layer_type == "full_attention":
            # 返回 committed prefix 长度。
            return self.layers[layer_idx].get_seq_length()
        # linear attention 仍委托原始 cache。
        return self._cache.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        # full attention 层用 layer 自己的 mask size。
        if self.layers[layer_idx].layer_type == "full_attention":
            # query_length 是当前 suffix 查询长度。
            return self.layers[layer_idx].get_mask_sizes(query_length)
        # linear attention mask size 委托原始 cache。
        return self._cache.get_mask_sizes(query_length, layer_idx)

    def snapshot_layers(self, layer_indices: Sequence[int]) -> tuple[int, ...]:
        # read-only wrapper 不修改 committed KV/linear state；层号 tuple 只作为 checkpoint 配对标记。
        return tuple(int(layer_index) for layer_index in layer_indices)

    def restore_layers(self, snapshots: Sequence[int]) -> None:
        # 校验层号仍属于当前 cache；无需复制或恢复任何大型状态张量。
        if any(int(layer_index) < 0 or int(layer_index) >= len(self.layers) for layer_index in snapshots):
            raise IndexError("read-only cache checkpoint contains an invalid layer index")

    def capture_full_attention_boundary(
            self,
            *,
            layer: QwenContinuousCacheLayer,
            batch_index: int,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
    ) -> None:
        # 只有 no_grad boundary replay 才捕获 full attention boundary。
        if self._cache.safe_commit_delta_tokens <= 0 or torch.is_grad_enabled():
            # 训练 suffix 期间不能写 committed boundary。
            return
        # 只捕获指定样本行。
        if int(batch_index) != self._cache.safe_commit_sample_index:
            # 其他样本是 batch 冗余训练行。
            return
        # full_layer_index 是 full KV pool 中的层号。
        full_layer_index = layer.full_layer_index
        # 非 full attention 层跳过。
        if full_layer_index is None:
            # 没有 full KV 可写。
            return
        # token_count 是本次要写入 boundary 的 token 数。
        token_count = min(
            self._cache.safe_commit_delta_tokens,
            int(key_states.shape[1]),
        )
        # token_count 必须为正。
        if token_count <= 0:
            # 没有 delta token 可提交。
            return

        # 按 batch_index 取得该样本唯一的 Working Block 表。
        block_table = layer.cache.full_kv_working_block_tables[int(batch_index)]

        # pool 是 full attention KV block pool。
        pool = layer.cache.full_kv_pool
        # sequence_keys 转成 [token_count, heads, head_dim]；保留转置 view，目标 copy_ 可直接按 stride 读取。
        sequence_keys = key_states[:, :token_count, :].permute(1, 0, 2)
        # sequence_values 同样保留转置 view，避免边界捕获前额外复制整段 V。
        sequence_values = value_states[:, :token_count, :].permute(1, 0, 2)
        # 将 boundary KV 写入 working block 表。
        pool.write_sequence(
            layer_index=int(full_layer_index),
            block_table=block_table,
            key_states=sequence_keys,
            value_states=sequence_values,
        )
        # captured 记录已经捕获 boundary 的 full attention 层。
        # 后续 commit 会检查所有 Full Attention 层是否完成捕获。
        self._cache.safe_commit_captured_full_attention_layers.add(
            int(full_layer_index)
        )

    def capture_linear_attention_boundary(
            self,
            *,
            layer_idx: int,
            conv_states: torch.Tensor,
            recurrent_states: torch.Tensor,
    ) -> None:
        # 只有 no_grad boundary replay 才捕获 linear attention boundary。
        if self._cache.safe_commit_delta_tokens <= 0 or torch.is_grad_enabled():
            # 训练 suffix 期间不能写 committed linear state。
            return
        # 取原始 cache layer。
        layer = self.layers[int(layer_idx)]._layer
        # linear_layer_index 是 linear cache store 中的层号。
        linear_layer_index = layer.linear_layer_index
        # 非 linear attention 层跳过。
        if linear_layer_index is None:
            # 没有 linear cache 可写。
            return
        # store 是 Runtime 双槽中专门保存本轮 Safe Boundary 的单行状态槽。
        store = self._cache.safe_commit_linear_cache_store
        if store is None:
            raise RuntimeError(
                "safe boundary capture is missing the runtime linear cache store"
            )
        # sample 是需要提交的 batch 行。
        sample = self._cache.safe_commit_sample_index
        # 写入该层 boundary conv/recurrent state，形状批维为 [1, ...]。
        store.replace_layer_state(
            int(linear_layer_index),
            conv_states=conv_states[sample: sample + 1].detach(),
            recurrent_states=recurrent_states[sample: sample + 1].detach(),
        )


def read_only_qwen_training_cache(
        cache_params: QwenContinuousCache | QwenReadOnlyTrainingCache | None,
        *,
        prefix_boundary: QwenPrefixBoundary | None = None,
) -> QwenReadOnlyTrainingCache | None:
    # 没有 cache 时无需构造只读包装。
    if cache_params is None:
        if prefix_boundary is not None:
            raise ValueError("prefix boundary requires cache_params")
        return cache_params

    # 已经是只读训练 Cache 时直接复用。
    if isinstance(cache_params, QwenReadOnlyTrainingCache):
        if prefix_boundary is not None and cache_params.prefix_boundary is not prefix_boundary:
            raise ValueError("cannot replace the prefix boundary on an existing read-only cache")
        return cache_params

    # 包装成 read-only cache，避免训练 suffix forward 写回 committed state。
    return QwenReadOnlyTrainingCache(
        cache_params,
        prefix_boundary=prefix_boundary,
    )


class _QwenDifferentiableTransitionCacheLayer:
    def __init__(
            self,
            parent: _QwenDifferentiableTransitionCache,
            *,
            model_layer_index: int,
            layer_type: str,
    ) -> None:
        self.cache = parent
        self.model_layer_index = int(model_layer_index)
        self.layer_type = str(layer_type)
        self._working_conv_state: torch.Tensor | None = None

    @property
    def has_previous_state(self) -> bool:
        return self.layer_type == "linear_attention" and self.cache.base_boundary is not None

    @property
    def conv_states(self) -> torch.Tensor:
        if self.layer_type != "linear_attention":
            raise ValueError("conv_states is only available for linear_attention layers")
        if self._working_conv_state is None:
            base = self.cache.input_state(self.model_layer_index, "linear_conv")
            # A private clone permits kernels that update their state argument;
            # the clone remains connected to the boundary leaf.
            self._working_conv_state = base.clone()
        return self._working_conv_state

    @property
    def recurrent_states(self) -> torch.Tensor:
        if self.layer_type != "linear_attention":
            raise ValueError("recurrent_states is only available for linear_attention layers")
        return self.cache.input_state(self.model_layer_index, "linear_recurrent")


class _QwenDifferentiableTransitionCache:
    """Functional cache used while replaying exactly one prefix transition.

    It never writes the runtime KV/linear pools.  Its tensor outputs are
    explicit autograd values, which lets a reverse transition VJP propagate a
    cotangent into the preceding cache boundary.
    """

    checkpoint_safe = True
    differentiable_transition_cache = True

    def __init__(
            self,
            *,
            layer_types: Sequence[str],
            output_identity: QwenPrefixBoundaryIdentity,
            base_boundary: QwenPrefixBoundary | None,
    ) -> None:
        self.layer_types = tuple(str(value) for value in layer_types)
        self.output_identity = output_identity
        self.base_boundary = base_boundary
        self._input_states = (
            {} if base_boundary is None else base_boundary.tensor_mapping()
        )
        self._output_states: dict[str, torch.Tensor] = {}
        self.layers = [
            _QwenDifferentiableTransitionCacheLayer(
                self,
                model_layer_index=index,
                layer_type=layer_type,
            )
            for index, layer_type in enumerate(self.layer_types)
        ]

    @property
    def base_token_count(self) -> int:
        return 0 if self.base_boundary is None else int(self.base_boundary.identity.token_count)

    def input_state(self, model_layer_index: int, state_name: str) -> torch.Tensor:
        name = _qwen_prefix_cache_tensor_name(model_layer_index, state_name)
        try:
            return self._input_states[name]
        except KeyError as exc:
            raise ValueError(f"transition cache input is missing {name}") from exc

    def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(key_states.shape[0]) != 1 or int(value_states.shape[0]) != 1:
            raise ValueError("differentiable prefix replay requires batch size 1")
        key_name = _qwen_prefix_cache_tensor_name(layer_idx, "full_key")
        value_name = _qwen_prefix_cache_tensor_name(layer_idx, "full_value")
        if self.base_boundary is None:
            combined_keys = key_states
            combined_values = value_states
        else:
            base_keys = self.input_state(layer_idx, "full_key").permute(1, 0, 2).unsqueeze(0)
            base_values = self.input_state(layer_idx, "full_value").permute(1, 0, 2).unsqueeze(0)
            combined_keys = torch.cat((base_keys, key_states), dim=2)
            combined_values = torch.cat((base_values, value_states), dim=2)
        # Boundary layout is the pool-native [tokens, kv_heads, head_dim].
        self._output_states[key_name] = combined_keys[0].permute(1, 0, 2)
        self._output_states[value_name] = combined_values[0].permute(1, 0, 2)
        return combined_keys, combined_values

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        name = _qwen_prefix_cache_tensor_name(layer_idx, "linear_conv")
        self._output_states[name] = conv_states
        self.layers[int(layer_idx)]._working_conv_state = conv_states
        return conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        name = _qwen_prefix_cache_tensor_name(layer_idx, "linear_recurrent")
        self._output_states[name] = recurrent_states
        return recurrent_states

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        if layer_idx is None:
            return self.base_boundary is not None and any(
                layer_type == "linear_attention" for layer_type in self.layer_types
            )
        return self.layers[int(layer_idx)].has_previous_state

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return self.base_token_count

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        del layer_idx
        return self.base_token_count + int(query_length), 0

    def output_boundary(self) -> QwenPrefixBoundary:
        expected_names: list[str] = []
        for layer_index, layer_type in enumerate(self.layer_types):
            if layer_type == "full_attention":
                expected_names.extend((
                    _qwen_prefix_cache_tensor_name(layer_index, "full_key"),
                    _qwen_prefix_cache_tensor_name(layer_index, "full_value"),
                ))
            elif layer_type == "linear_attention":
                conv_name = _qwen_prefix_cache_tensor_name(layer_index, "linear_conv")
                recurrent_name = _qwen_prefix_cache_tensor_name(layer_index, "linear_recurrent")
                # The one-token inference kernel may update its private conv
                # state in-place; publish that value if the model did not call
                # update_conv_state explicitly.
                if conv_name not in self._output_states:
                    working = self.layers[layer_index]._working_conv_state
                    if working is not None:
                        self._output_states[conv_name] = working
                expected_names.extend((conv_name, recurrent_name))
            else:
                raise ValueError(f"unsupported Qwen layer type {layer_type!r}")
        missing = tuple(name for name in expected_names if name not in self._output_states)
        if missing:
            raise RuntimeError(f"prefix transition did not publish cache states: {missing}")
        return QwenPrefixBoundary(
            identity=self.output_identity,
            tensors=tuple((name, self._output_states[name]) for name in expected_names),
        )

    def output_tensors_for_layers(
            self,
            layer_indices: Sequence[int],
    ) -> tuple[tuple[str, torch.Tensor], ...]:
        names: list[str] = []
        for layer_index in layer_indices:
            layer_type = self.layer_types[int(layer_index)]
            if layer_type == "full_attention":
                names.extend((
                    _qwen_prefix_cache_tensor_name(layer_index, "full_key"),
                    _qwen_prefix_cache_tensor_name(layer_index, "full_value"),
                ))
            else:
                names.extend((
                    _qwen_prefix_cache_tensor_name(layer_index, "linear_conv"),
                    _qwen_prefix_cache_tensor_name(layer_index, "linear_recurrent"),
                ))
                conv_name = names[-2]
                if conv_name not in self._output_states:
                    working = self.layers[int(layer_index)]._working_conv_state
                    if working is not None:
                        self._output_states[conv_name] = working
        missing = tuple(name for name in names if name not in self._output_states)
        if missing:
            raise RuntimeError(f"prefix transition segment did not publish cache states: {missing}")
        return tuple((name, self._output_states[name]) for name in names)


@dataclass(frozen=True, slots=True)
class _QwenTrainStepInternalResult:
    # loss 是单个训练 step 的标量 loss。
    loss: float
    # resident_update_params 是 resident 视觉模块更新参数数。
    resident_update_params: int
    # resident_optimizer_state_tensors 是 resident optimizer 状态张量数。
    resident_optimizer_state_tensors: int
    # resident_optimizer_state_numel 是 resident optimizer 状态元素数。
    resident_optimizer_state_numel: int
    # seq_len 是本 step 实际序列长度 T。
    seq_len: int
    # batch_size 是本 step 实际 batch 行数 B。
    batch_size: int
    # loss_skipped 表示当前 batch 没有有效监督 token。
    loss_skipped: bool = False
    # resident_optimizer_step_applied 表示本 step 是否执行了 resident 参数更新。
    resident_optimizer_step_applied: bool = False
    # gradient_accumulation_scale 是本 step 所属累积窗口的 micro-batch 数。
    gradient_accumulation_scale: int = 1
    # supervised_token_count 是当前 micro-batch causal shift 后的有效监督 token 数。
    supervised_token_count: int = 0
    # gradient_accumulation_supervised_tokens 是整个累计窗口的有效监督 token 总数。
    gradient_accumulation_supervised_tokens: int = 0
    # Optional bounded diagnostic samples; never a full-role gradient norm.
    gradient_probes: dict[str, Any] | None = None
    idle_cache_trims: dict[str, Any] | None = None
    # Diagnostics use the same label mask but never change the weighted objective.
    unweighted_loss: float | None = None
    supervised_weight_mass: float | None = None
    gradient_accumulation_weight_mass: float | None = None
    resident_gradient_max_abs: float | None = None
    history_only_no_visual_dependency: bool = False


def release_idle_training_phase_cache(device: torch.device, *, minimum_idle_bytes: int = 256 * 1024**2) -> dict[str, Any]:
    """Retire inactive allocator blocks only, never live graphs or arenas.

    Vision and text use different temporary shapes. Keeping the vision cache
    while text checkpoint inputs accumulate on CPU can exhaust WDDM commit
    even though live device tensors fit. A reserved/allocated gap triggers a
    request; split or event-pending blocks need not be releasable, so report
    actual reserved bytes before/after instead of promising the entire gap.
    """
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return {}
    with torch.cuda.device(device):
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except RuntimeError:
            return {"skipped_capture_query": True}
        if capturing:
            return {"skipped_cuda_graph": True}
        before = int(torch.cuda.memory_reserved(device))
        allocated = int(torch.cuda.memory_allocated(device))
        applied = before - allocated >= minimum_idle_bytes
        if applied:
            torch.cuda.empty_cache()
        after = int(torch.cuda.memory_reserved(device))
    return {"reserved_before": before, "allocated_before": allocated,
            "reserved_after": after, "released_bytes": max(0, before-after), "applied": applied}


class _TrainStepProfiler:
    def __init__(self, *, enabled: bool, device: torch.device) -> None:
        # enabled 控制是否真正记录 profile。
        self.enabled = enabled
        # device 用于 CUDA 同步和 allocator 读取。
        self.device = device
        # stage_seconds 累计每个阶段耗时。
        self.stage_seconds: dict[str, float] = {}
        # cuda_allocated_after_stage 记录阶段结束时 PyTorch allocator 分配量。
        self.cuda_allocated_after_stage: dict[str, int] = {}
        # cuda_peak_after_stage 记录阶段结束时 PyTorch allocator 峰值。
        self.cuda_peak_after_stage: dict[str, int] = {}

        # ------------------------------- 进程级 CUDA 显存采样状态 -------------------------------

        # process_memory_start_used_bytes 是后台采样启动时的当前进程显存。
        self.process_memory_start_used_bytes = 0
        # process_memory_end_used_bytes 是最近一次或停止时的当前进程显存。
        self.process_memory_end_used_bytes = 0
        # process_memory_peak_used_bytes 是本 Step 采样期间的当前进程峰值显存。
        self.process_memory_peak_used_bytes = 0
        # process_memory_sample_count 是已经完成的 NVML/PDH 查询次数。
        self.process_memory_sample_count = 0

        # _process_memory_interval_seconds 保存后台查询间隔。
        self._process_memory_interval_seconds = 0.0
        # _process_memory_stop 通知后台线程结束。
        self._process_memory_stop = threading.Event()
        # _process_memory_lock 保护线程与训练主线程共享的采样值。
        self._process_memory_lock = threading.Lock()
        # _process_memory_thread 是当前 Profiler 独占的后台采样线程。
        self._process_memory_thread: threading.Thread | None = None
        # _process_memory_error 保存后台查询异常，停止时只记录日志而不中断训练。
        self._process_memory_error: BaseException | None = None
        # _process_memory_started 防止同一 Step 重复启动采样。
        self._process_memory_started = False
        # _process_memory_stopped 保证停止和线程回收只执行一次。
        self._process_memory_stopped = False

    def start_process_memory_sampling(self) -> None:
        # 进程显存与阶段计时共用 enabled；CPU 或未启用 Profile 时不创建线程。
        if not self.enabled or self.device.type != "cuda":
            return

        # 同一 Step Profiler 只能启动一次进程显存采样。
        if self._process_memory_started:
            raise RuntimeError("TrainStepProfiler process memory sampling already started")

        try:
            # interval_seconds 由统一 Profile 环境配置解析。
            self._process_memory_interval_seconds = cuda_process_memory_sample_interval_seconds()
            # 启动前先记录当前训练进程显存。
            used_bytes = cuda_process_used_bytes(self.device)
        except Exception as exc:
            # 遥测初始化失败不影响训练；当前 Profiler 保持零值指标。
            LOG.warning("训练 Profile 无法启动进程显存采样 | 错误：%s", exc)
            return

        # ------------------------------- 初始化采样值并启动线程 -------------------------------

        self._process_memory_started = True
        self.process_memory_start_used_bytes = used_bytes
        self.process_memory_end_used_bytes = used_bytes
        self.process_memory_peak_used_bytes = used_bytes
        self.process_memory_sample_count = 1

        try:
            self._process_memory_thread = threading.Thread(
                target=self.run_process_memory_sampling,
                name="gui-train-step-profiler",
                daemon=True,
            )
            self._process_memory_thread.start()
        except Exception as exc:
            # 线程初始化同样属于辅助遥测，失败时撤销启动状态并继续训练。
            self._process_memory_started = False
            self._process_memory_thread = None
            LOG.warning("训练 Profile 无法启动进程显存采样线程 | 错误：%s", exc)

    def stop_process_memory_sampling(self) -> None:
        # 未启动、已停止或非 CUDA Profile 都没有线程需要回收。
        if not self._process_memory_started or self._process_memory_stopped:
            return

        # 先标记停止，保证异常清理重复调用时不会再次 join 或查询驱动。
        self._process_memory_stopped = True
        self._process_memory_stop.set()

        # ------------------------------- 等待后台采样线程退出 -------------------------------

        if self._process_memory_thread is not None:
            # 驱动查询可能阻塞；辅助遥测最多等待 1 秒或十个采样周期。
            join_timeout_seconds = max(
                1.0,
                self._process_memory_interval_seconds * 10.0,
            )
            self._process_memory_thread.join(timeout=join_timeout_seconds)

            if self._process_memory_thread.is_alive():
                LOG.warning(
                    "训练 Profile 进程显存采样线程未按时退出 | 等待：%.3f 秒",
                    join_timeout_seconds,
                )
                return

        # 后台查询失败时保留已经取得的样本，不让遥测异常改变训练结果。
        if self._process_memory_error is not None:
            LOG.warning(
                "训练 Profile 进程显存采样失败 | 错误：%s",
                self._process_memory_error,
            )
            return

        try:
            # 停止时补充最终查询，使 end 指标对应本轮训练结束位置。
            used_bytes = cuda_process_used_bytes(self.device)
        except Exception as exc:
            LOG.warning("训练 Profile 无法读取结束显存 | 错误：%s", exc)
            return

        with self._process_memory_lock:
            self.process_memory_end_used_bytes = used_bytes
            self.process_memory_peak_used_bytes = max(
                self.process_memory_peak_used_bytes,
                used_bytes,
            )
            self.process_memory_sample_count += 1

    def run_process_memory_sampling(self) -> None:
        # 后台线程只更新当前 Profiler 的进程级显存值。
        try:
            while not self._process_memory_stop.wait(
                    self._process_memory_interval_seconds
            ):
                # NVML/PDH 返回当前 Python 进程在目标 GPU 上的总显存占用。
                used_bytes = cuda_process_used_bytes(self.device)

                with self._process_memory_lock:
                    self.process_memory_end_used_bytes = used_bytes
                    self.process_memory_peak_used_bytes = max(
                        self.process_memory_peak_used_bytes,
                        used_bytes,
                    )
                    self.process_memory_sample_count += 1
        except BaseException as exc:
            # 主线程会在 stop 时读取并记录异常。
            self._process_memory_error = exc

    @contextmanager
    def stage(self, name: str):
        # 未启用 profile 时直接执行代码块。
        if not self.enabled:
            # yield 让调用方代码运行。
            yield
            # 结束空 profile。
            return

        # 开始计时前同步 CUDA，避免异步 kernel 污染阶段归因。
        self.sync_cuda()

        # started 是阶段开始时间。
        started = perf_counter()

        # 运行调用方阶段代码。
        try:
            # 进入代码块。
            yield
        finally:
            # 结束计时前同步 CUDA。
            self.sync_cuda()

            # 累计该阶段耗时。
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + perf_counter() - started

            # CUDA 路径记录 allocator 统计。
            if self.device.type == "cuda":
                # 阶段结束时当前 PyTorch 分配字节数。
                self.cuda_allocated_after_stage[name] = int(torch.cuda.memory_allocated(self.device))

                # 阶段结束时 PyTorch 峰值分配字节数。
                self.cuda_peak_after_stage[name] = int(torch.cuda.max_memory_allocated(self.device))

    def to_metrics(self) -> dict[str, Any]:
        # 未启用 profile 时返回空 dict。
        if not self.enabled:
            # metrics 不写 profile 字段。
            return {}
        # 返回可 JSON 序列化的 profile 指标。
        return {
            "enabled": True,
            "stage_seconds": dict(self.stage_seconds),
            "stage_cuda_allocated_bytes": dict(self.cuda_allocated_after_stage),
            "stage_cuda_peak_allocated_bytes": dict(self.cuda_peak_after_stage),
            "profiled_stage_seconds_total": sum(self.stage_seconds.values()),
            "cuda_process_start_used_bytes": self.process_memory_start_used_bytes,
            "cuda_process_used_bytes": self.process_memory_end_used_bytes,
            "cuda_process_peak_used_bytes": self.process_memory_peak_used_bytes,
            "cuda_process_sample_count": self.process_memory_sample_count,
            "cuda_host_allocator": cuda_host_allocator_stats(enabled=self.enabled, device=self.device),
        }

    def sync_cuda(self) -> None:
        # 只有 CUDA 设备需要同步。
        if self.device.type == "cuda":
            # 同步当前 device 上所有已排队工作。
            torch.cuda.synchronize(self.device)


def train_profile_enabled_for_loop_step(
        step_index: int,
        *,
        profile_enabled: bool,
        profile_steps: int | None,
) -> bool:
    # 总开关未开启时不 profile。
    if not profile_enabled:
        # 返回 False。
        return False

    # profile_steps 为 None 表示不限步数。
    if profile_steps is None:
        # debug profile 对所有 step 生效。
        return True

    # step 限制不能为负。
    if profile_steps < 0:
        # 负数无意义。
        raise ValueError("profile_steps cannot be negative")

    # 当前 step 小于限制时启用；profile_steps=0 表示不采样 step profile。
    return int(step_index) < int(profile_steps)


def train_env_flag(name: str) -> bool:
    # raw 是环境变量字符串，转小写。
    raw = os.environ.get(name, "").strip().lower()
    # 空值和常见 false 字符串表示关闭。
    if raw in ("", "0", "false", "no", "off"):
        # 返回 False。
        return False
    # 常见 true 字符串表示开启。
    if raw in ("1", "true", "yes", "on"):
        # 返回 True。
        return True
    # 其他值视为配置错误。
    raise ValueError(f"{name} must be a boolean flag")


def qwen_train_step_cleanup(device: torch.device) -> None:
    # aggressive 打开时强制执行所有清理动作。
    aggressive = train_env_flag("GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP")
    # 根据环境变量选择是否每步 GC。
    if aggressive or train_env_flag("GUIPILOT_TRAIN_FORCE_GC_EACH_STEP"):
        # 回收 Python 对象引用。
        gc.collect()
    # 根据环境变量选择是否每步 empty_cache。
    if device.type == "cuda" and (aggressive or train_env_flag("GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP")):
        # 释放 PyTorch allocator 可释放缓存。
        torch.cuda.empty_cache()
    # 根据环境变量选择是否每步同步。
    if device.type == "cuda" and (aggressive or train_env_flag("GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP")):
        # 同步 CUDA 设备，便于调试泄露或耗时。
        torch.cuda.synchronize(device)


def cuda_process_memory_sample_interval_seconds() -> float:
    # 读取当前进程显存采样间隔环境变量。
    env_name = "GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS"
    # raw 是毫秒字符串。
    raw = os.environ.get(env_name, "").strip()
    # 未配置时默认 100ms。
    if not raw:
        # 返回秒。
        return 0.1
    # 解析毫秒值。
    try:
        # value_ms 是浮点毫秒。
        value_ms = float(raw)
    except ValueError as exc:
        # 非数字配置直接报错。
        raise ValueError(f"{env_name} must be numeric") from exc
    # 采样间隔必须为正。
    if value_ms <= 0:
        # 非正值无效。
        raise ValueError(f"{env_name} must be positive")
    # 转换为秒。
    return value_ms / 1000.0


def profile_stage(profiler: _TrainStepProfiler | None, name: str):
    # profiler 为空或未启用时返回空上下文。
    if profiler is None or not profiler.enabled:
        # 不记录任何 profile。
        return nullcontext()
    # 返回实际 profile stage 上下文。
    return profiler.stage(name)


@dataclass(frozen=True, slots=True)
class _QwenContinuousSafeCommitBoundary:
    # sample_index 是 continuous batch 中作为 safe commit 边界的样本行。
    sample_index: int
    # total_token_count 是完整 prefix+suffix 坐标下可提交 token 终点。
    total_token_count: int
    # suffix_token_count 是 suffix 内可提交 token 数。
    suffix_token_count: int
    # history_count 是完整历史坐标下可提交视觉 history slot 终点。
    history_count: int
    # suffix_history_count 是 suffix 内可提交历史视觉 slot 数。
    suffix_history_count: int


@dataclass(frozen=True, slots=True)
class _QwenPreparedContinuousCacheBatch:
    # suffix_batch 是真正参与训练的 suffix batch，形状 [B, T_suffix]。
    suffix_batch: GuiTextPairBatch

    # suffix_cache 是 suffix forward 使用的可写 Continuous Cache。
    suffix_cache: QwenContinuousCache

    # prefix_token_count 是共享 prefix token 数。
    prefix_token_count: int

    # delta_token_count 是本次相对 reusable prefix 新增的 prefix token 数。
    delta_token_count: int

    # prefix_reused 表示是否直接复用了 reusable prefix state。
    prefix_reused: bool

    # 完整 cache miss 时保存唯一初始 replay；增量命中时为 None。
    # Prefix-VJP 窗口只重算一次该初始前缀，后续逐条重算 delta transition。
    prefix_replay_batch: GuiTextPairBatch | None = None

    # safe_commit_boundary 是训练后可提交的最远安全边界。
    safe_commit_boundary: _QwenContinuousSafeCommitBoundary | None = None


@dataclass(frozen=True, slots=True)
class _QwenReusableContinuousPrefixState:
    # committed_state 是可跨 step 复用的 committed cache state。
    committed_state: QwenCommittedCacheState
    # history_count 是该 prefix 已包含的历史视觉 slot 数。
    history_count: int
    # segment_id 标识该 cache 所属 session/compact 段，禁止相同长度的 cache 跨轨迹误复用。
    segment_id: int
    # boundary_identity 绑定同参数版本下 Prefix-VJP transition；跨窗口 cache 会在更新时失效。
    boundary_identity: QwenPrefixBoundaryIdentity | None = None


def release_qwen_committed_cache_state_blocks(
        committed_state: QwenCommittedCacheState | None,
        *,
        full_kv_pool: FullAttentionKVBlockPool,
) -> None:
    """把一个 Committed State 占用的 Block 归还 Runtime Pool，但保留 Pool Storage。"""
    # None 没有任何 Committed Block 所有权需要归还。
    if committed_state is None:
        return

    # committed_blocks 是该 State 当前独占的 Prefix Block 表；
    # Working Block 由单步 finally 单独释放。
    committed_blocks = committed_state.full_kv_block_table
    if committed_blocks:
        # release 只更新 Block 分配表，不释放 keys/values Storage；下一次 Replay 会覆盖相同位置。
        full_kv_pool.release(committed_blocks)


def release_qwen_reusable_prefix_state_blocks(
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None,
        *,
        full_kv_pool: FullAttentionKVBlockPool,
) -> None:
    """使一个 Reusable Prefix State 失效，并把其 Committed Block 归还 Runtime Pool。"""
    committed_state = None if reusable_prefix_state is None else reusable_prefix_state.committed_state
    release_qwen_committed_cache_state_blocks(
        committed_state,
        full_kv_pool=full_kv_pool,
    )


def select_qwen_continuous_safe_commit_boundary(
        batch: GuiTextPairBatch,
        *,
        base_prefix_token_count: int | None = None,
        base_prefix_history_count: int | None = None,
) -> _QwenContinuousSafeCommitBoundary | None:
    # ------------------------------- 校验 Safe Commit 基础元数据 -------------------------------
    # 没有 safe commit token 元数据时不提交。
    if not batch.continuous_safe_commit_lengths:
        # 返回 None 表示无安全边界。
        return None

    # safe commit 依赖 prefix 长度。
    if not batch.continuous_prefix_lengths:
        # 缺失 prefix 元数据无法解释 commit 坐标。
        raise ValueError("safe commit metadata requires continuous_prefix_lengths")

    # ------------------------------- 计算各行可提交 Suffix Token 数 -------------------------------
    # 没有 reusable base 时，用完整 batch 的 prefix/suffix 坐标。
    if base_prefix_token_count is None:
        # suffix_commit_lengths 是每行 suffix 内可提交 token 数。
        suffix_commit_lengths = continuous_safe_commit_suffix_lengths(batch)
    else:
        # 有 reusable base 时，commit_len 减去 base_prefix_token_count。
        suffix_commit_lengths = tuple(
            max(0, int(commit_len) - int(base_prefix_token_count))
            for commit_len in batch.continuous_safe_commit_lengths
        )

    # 没有可提交 suffix 时返回 None。
    if not suffix_commit_lengths:
        # 无边界。
        return None

    # ------------------------------- 选择最远 Safe Commit 样本行 -------------------------------
    # batch_size 是 batch 行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # best_index 选择可提交 suffix token 最多的样本行。
    best_index = max(range(batch_size), key=lambda index: int(suffix_commit_lengths[index]))

    # best_suffix_len 是该行 suffix 内可提交 token 数。
    best_suffix_len = int(suffix_commit_lengths[best_index])

    # 没有正数提交长度时返回 None。
    if best_suffix_len <= 0:
        # 无安全边界。
        return None

    # ------------------------------- 换算全局与本地 Token 坐标 -------------------------------
    # total_commit_len 是完整坐标系的提交终点。
    total_commit_len = int(batch.continuous_safe_commit_lengths[best_index])

    # omitted_prefix_len 是当前 batch.input_ids 左侧已经省略的完整坐标 token 数。
    omitted_prefix_len = batch_omitted_prefix_token_count(batch, best_index)

    # base_token_count 是当前 reusable base 长度。
    base_token_count = (
        int(batch.continuous_prefix_lengths[best_index])
        if base_prefix_token_count is None
        else int(base_prefix_token_count)
    )

    # ------------------------------- 校验 Commit 不回退已有 Prefix -------------------------------
    # commit 边界不能早于 base prefix。
    if total_commit_len < base_token_count:
        # 这会回退已提交 cache。
        raise ValueError("safe commit boundary cannot be before the reusable base prefix")

    # local_commit_len 是本地 input_ids 坐标下的提交终点；省略的 prefix 不在当前 batch 张量内。
    local_commit_len = max(0, total_commit_len - omitted_prefix_len)

    # 本地提交终点不能超过当前行非 padding 长度。
    if local_commit_len > batch_non_padding_length(batch, best_index):
        raise ValueError("safe commit boundary exceeds local non-padding batch length")

    # ------------------------------- 排除监督 Target Token -------------------------------
    # safe commit 不能包含监督 label token。
    if int((batch.labels[best_index, :local_commit_len] != IGNORE_INDEX).sum().item()) != 0:
        # 被监督的当前预测部分不能直接写入历史 cache。
        raise ValueError("safe commit boundary cannot include supervised label tokens")

    # ------------------------------- 排除当前 Qwen 原生视觉 Token -------------------------------
    # safe commit 不能包含当前 Qwen 原生视觉 token。
    if batch.mm_token_type_ids is not None:
        # 完整 Replay：base_token_count 是共享 Prefix 长度，omitted_prefix_len=0，
        # 因此从本地完整 input_ids 的 Prefix 末尾开始检查。
        # Reusable Delta：base_token_count 等于已经省略的 Committed Prefix 长度，
        # 因此差值为 0，从本地 Delta input_ids 的第一个 Token 开始检查。
        local_base_token_count = max(0, base_token_count - omitted_prefix_len)

        # 检查 base 到 commit 边界之间是否有 native image token。
        unsafe_native_tokens = int(
            (batch.mm_token_type_ids[best_index, local_base_token_count:local_commit_len] == 1).sum().item())

        # 有 native image token 则不安全。
        if unsafe_native_tokens != 0:
            # 当前原生视觉需要训练后转换为 openpilot 历史表示才能提交。
            raise ValueError("safe commit boundary cannot include current native Qwen image tokens")

    # ------------------------------- 计算历史视觉 Slot 提交边界 -------------------------------
    # history_count 默认 0。
    history_count = 0

    # suffix_history_count 默认 0。
    suffix_history_count = 0

    # 有 history commit 元数据时计算视觉 history 边界。
    if batch.continuous_safe_commit_history_lengths:
        # history_count 是完整历史坐标系提交终点。
        history_count = int(batch.continuous_safe_commit_history_lengths[best_index])

        # 有 reusable base 时使用传入 base_prefix_history_count。
        if base_prefix_history_count is not None:
            # prefix_history_count 是已提交历史 slot 数。
            prefix_history_count = int(base_prefix_history_count)
        else:
            # 否则从 batch prefix history metadata 读取。
            prefix_history_count = (
                int(batch.continuous_prefix_history_lengths[best_index])
                if batch.continuous_prefix_history_lengths
                else 0
            )

        # suffix_history_count 是 suffix 内新增可提交历史 slot 数。
        suffix_history_count = max(0, history_count - prefix_history_count)

    # ------------------------------- 返回 Safe Commit 边界 -------------------------------
    # 返回 safe commit boundary。
    return _QwenContinuousSafeCommitBoundary(
        # sample_index 指定后续捕获 Suffix State 时读取的 batch 行。
        sample_index=best_index,

        # total_token_count 是提交后 reusable Prefix 在完整上下文坐标中的长度。
        total_token_count=total_commit_len,

        # suffix_token_count 是本轮需要从本地 Suffix 捕获并追加的 Token 数。
        suffix_token_count=best_suffix_len,

        # history_count 是提交后 reusable Prefix 覆盖的历史视觉 Slot 总数。
        history_count=history_count,

        # suffix_history_count 是相对已有视觉 Prefix 新增的历史 Slot 数。
        suffix_history_count=suffix_history_count,
    )


def build_qwen_safe_commit_delta_replay_batch(
        batch: GuiTextPairBatch,
        *,
        boundary: _QwenContinuousSafeCommitBoundary,
        base_identity: QwenPrefixBoundaryIdentity,
) -> GuiTextPairBatch:
    """Own only the newly committed delta, not its parent batch's storage."""

    row = int(boundary.sample_index)
    omitted_tokens = batch_omitted_prefix_token_count(batch, row)
    local_start = int(base_identity.token_count) - omitted_tokens
    local_end = int(boundary.total_token_count) - omitted_tokens
    if local_start < 0 or local_end <= local_start:
        raise ValueError("safe-commit delta is outside the locally loaded token window")
    if local_end > batch_non_padding_length(batch, row):
        raise ValueError("safe-commit delta exceeds the locally loaded token window")
    if int((batch.labels[row, local_start:local_end] != IGNORE_INDEX).sum().item()) != 0:
        raise ValueError("safe-commit delta replay cannot include supervised targets")

    mm_token_type_ids: torch.IntTensor | None = None
    if batch.mm_token_type_ids is not None:
        mm_token_type_ids = cast(
            torch.IntTensor,
            batch.mm_token_type_ids[row: row + 1, local_start:local_end].clone(memory_format=torch.contiguous_format),
        )
        if int((mm_token_type_ids == 1).sum().item()) != 0:
            raise ValueError("safe-commit delta replay cannot include native image tokens")

    history_delta = int(boundary.history_count) - int(base_identity.history_count)
    if history_delta < 0:
        raise ValueError("safe-commit history boundary cannot move backwards")
    history_clips: torch.Tensor | None = None
    frame_indices: torch.LongTensor | None = None
    if history_delta > 0:
        if batch.history_clips is None:
            raise ValueError("safe-commit history delta requires loaded history clips")
        loaded_start = (
            int(batch.loaded_history_start_lengths[row])
            if batch.loaded_history_start_lengths
            else 0
        )
        relative_start = int(base_identity.history_count) - loaded_start
        relative_end = relative_start + history_delta
        if relative_start < 0 or relative_end > int(batch.history_clips.shape[1]):
            raise ValueError("safe-commit history delta is outside the loaded slot window")
        history_clips = batch.history_clips[
            row: row + 1,
            relative_start:relative_end,
        ].clone(memory_format=torch.contiguous_format)
        if batch.frame_indices is not None:
            frame_indices = cast(
                torch.LongTensor,
                batch.frame_indices[
                    row: row + 1,
                    relative_start:relative_end,
                ].clone(memory_format=torch.contiguous_format),
            )

    input_ids = cast(
        torch.LongTensor,
        batch.input_ids[row: row + 1, local_start:local_end].clone(memory_format=torch.contiguous_format),
    )
    delta_tokens = int(input_ids.shape[1])
    if delta_tokens != int(boundary.suffix_token_count):
        raise ValueError(
            "safe-commit replay delta length does not match boundary metadata: "
            f"batch={delta_tokens} boundary={boundary.suffix_token_count}"
        )
    labels = cast(torch.LongTensor, torch.full_like(input_ids, IGNORE_INDEX))
    attention_mask = cast(
        torch.LongTensor,
        batch.attention_mask[row: row + 1, local_start:local_end].clone(memory_format=torch.contiguous_format),
    )
    if int(attention_mask.sum().item()) != delta_tokens:
        raise ValueError("safe-commit replay delta cannot contain padding")

    return GuiTextPairBatch(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        context_lengths=(delta_tokens,),
        target_lengths=(0,),
        target_chunk_starts=(0,),
        history_clips=history_clips,
        frame_indices=frame_indices,
        history_memory_mask=(None if getattr(batch,'history_memory_mask',None) is None else
            batch.history_memory_mask[row:row+1,local_start:local_end].clone(memory_format=torch.contiguous_format)),
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=mm_token_type_ids,
        continuous_prefix_lengths=(int(base_identity.token_count),),
        continuous_suffix_lengths=(delta_tokens,),
        current_context_suffix_lengths=(delta_tokens,),
        continuous_prefix_history_lengths=(int(base_identity.history_count),),
        continuous_suffix_history_lengths=(history_delta,),
        continuous_safe_commit_lengths=(int(boundary.total_token_count),),
        continuous_safe_commit_history_lengths=(int(boundary.history_count),),
        loaded_history_start_lengths=(int(base_identity.history_count),),
        continuous_segment_ids=(int(base_identity.segment_id),),
    )


def prepare_qwen_session_continuous_cache_training_batch(
        *,
        model: GuiVLAModel,
        manager: ParameterBucketResidentManager,
        batch: GuiTextPairBatch,
        max_context_tokens: int,
        max_continuous_suffix_tokens: int,
        persistent_full_kv_pool: FullAttentionKVBlockPool,
        persistent_linear_cache_pool: QwenLinearAttentionCachePool | None,
        state_id: str,
        device: torch.device,
        layer_types: Sequence[str],
        allow_safe_commit: bool = True,
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
        profiler: _TrainStepProfiler | None = None,
) -> _QwenPreparedContinuousCacheBatch:
    # ------------------------------- 校验 Cache 容量配置 -------------------------------
    # max_context_tokens 是 Cycler 的训练输入长度上限，包含 Prefix、当前上下文和 Target。
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be positive")

    # max_continuous_suffix_tokens 是整轮 batch 计划中的最大私有 Suffix 宽度。
    if max_continuous_suffix_tokens <= 0:
        raise ValueError("max_continuous_suffix_tokens must be positive")

    # ------------------------------- 校验 Batch Continuous 元数据 -------------------------------
    # batch 必须有 continuous prefix 元数据。
    if not batch.continuous_prefix_lengths:
        # 否则无法构造 prefix cache。
        raise ValueError("batch is missing continuous_prefix_lengths")

    # batch 必须有 continuous suffix 元数据。
    if not batch.continuous_suffix_lengths:
        # 否则无法切训练 suffix。
        raise ValueError("batch is missing continuous_suffix_lengths")

    # batch_size 是完整 batch 行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # continuous prefix/suffix 元数据必须逐行提供，缺行会让本地输入和全局 cache 坐标错位。
    if len(batch.continuous_prefix_lengths) != batch_size:
        raise ValueError("continuous_prefix_lengths must have one entry per sample")

    if len(batch.continuous_suffix_lengths) != batch_size:
        raise ValueError("continuous_suffix_lengths must have one entry per sample")

    # ------------------------------- 校验共享 Prefix 与训练 Suffix 边界 -------------------------------
    # prefix_len 是共享 prefix token 数。
    prefix_len = int(batch.continuous_prefix_lengths[0])

    # prefix 必须非空。
    if prefix_len <= 0:
        # 0 prefix 无需 detached replay。
        raise ValueError("continuous session cache preparation requires a nonzero prefix")

    # 一个 continuous batch 只能绑定一个共享 prefix；逐行不同意味着 cycler 跨了 compact/session 边界。
    if any(int(length) != prefix_len for length in batch.continuous_prefix_lengths[1:]):
        raise ValueError("continuous batch rows must share the same prefix length")

    # 每行 suffix 必须非空。
    if any(int(length) <= 0 for length in batch.continuous_suffix_lengths):
        # 空 suffix 无训练内容。
        raise ValueError("continuous session cache preparation requires a nonzero suffix")

    # ------------------------------- 解析层类型与 Safe Commit 边界 -------------------------------
    # layer_types 由 runtime 初始化时读取一次，后续 cache 构造复用同一层类型表。
    all_layer_types = tuple(str(layer_type) for layer_type in layer_types)

    # 参数不更新的 step 才需要捕获可复用边界；更新步的旧权重 cache 必然会被清空。
    safe_commit_boundary = (
        select_qwen_continuous_safe_commit_boundary(
            batch,
            base_prefix_token_count=(
                reusable_prefix_state.committed_state.context_token_count
                if reusable_prefix_state is not None
                else None
            ),
            base_prefix_history_count=(
                reusable_prefix_state.history_count
                if reusable_prefix_state is not None
                else None
            ),
        )
        if allow_safe_commit
        else None
    )

    # ------------------------------- 复用 Committed Prefix 的增量路径 -------------------------------
    # 如果 reusable prefix 可用，只 replay 新增 delta，不重放全部 prefix。
    if reusable_prefix_state is not None:
        # cycler 已按 committed token/history 起点构造 delta/suffix，prepare 层不再二次切分完整 batch。
        suffix_batch = batch

        # current_suffix_tokens 是本轮 Delta + Suffix Forward 的右侧补齐宽度。
        current_suffix_tokens = int(suffix_batch.input_ids.shape[1])

        # Runtime Working Pool 按 Cycler 上界固定分配；过大的 Prefix Delta 必须回退完整 Replay。
        if current_suffix_tokens > max_continuous_suffix_tokens:
            raise ValueError(
                "reusable delta plus suffix exceeds max_continuous_suffix_tokens: "
                f"current={current_suffix_tokens} maximum={max_continuous_suffix_tokens}"
            )

        # ------------------------------- 复用路径分配 Suffix Working Cache -------------------------------
        # 构造函数内部负责回滚自身分配失败；正常返回后 Cache 直接拥有本轮 Working Block。
        reused_suffix_cache = build_qwen_continuous_cache_from_committed_state(
            committed_state=reusable_prefix_state.committed_state,
            layer_types=all_layer_types,
            suffix_token_count=current_suffix_tokens,
            batch_size=batch_size,
            full_kv_pool=persistent_full_kv_pool,
            linear_cache_pool=persistent_linear_cache_pool,
            # 训练只会发布已完成 safe-boundary 捕获的 block，未提交表会在 finally 直接释放。
            zero_initialize_working_blocks=False,
        )

        # BuildResult 已成功取得；后续捕获配置失败时由当前函数归还其 Working Block。
        try:
            # 配置 safe boundary 捕获元数据。
            configure_qwen_safe_boundary_capture(
                reused_suffix_cache,
                safe_commit_boundary=safe_commit_boundary,
            )
        except BaseException:
            # reused_suffix_cache 尚未转交调用方，异常时仍由当前函数负责释放。
            try:
                # cache 尚未交给调用方，所有新分配的 suffix working block 都可直接释放。
                release_qwen_suffix_working_blocks(reused_suffix_cache)
            except BaseException as cleanup_error:
                # 保留 cache 构造原始异常；释放故障作为附加诊断写入日志。
                LOG.error(
                    "复用 Prefix 构造 Cache 失败后释放 Working Block 异常 | 错误：%s",
                    cleanup_error,
                    exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
                )
            raise

        # ------------------------------- 发布复用路径 Prepared Batch -------------------------------
        # 返回复用 prefix 的 prepared batch。
        return _QwenPreparedContinuousCacheBatch(
            # suffix_batch 只包含 committed Prefix 后的 Delta 和本轮训练 Suffix。
            suffix_batch=suffix_batch,

            # reused_suffix_cache 持有本轮 Suffix 前向使用的 Working Block。
            suffix_cache=reused_suffix_cache,

            # prefix_token_count 是当前 Batch 要达到的完整共享 Prefix 长度。
            prefix_token_count=prefix_len,

            # delta_token_count 是旧 committed Prefix 到当前共享 Prefix 之间的新增 Token 数。
            delta_token_count=prefix_len - reusable_prefix_state.committed_state.context_token_count,

            # prefix_reused=True 告诉训练循环本轮没有完整 Replay Prefix。
            prefix_reused=True,

            # safe_commit_boundary 描述本轮训练后可继续提交的新 Prefix 边界。
            safe_commit_boundary=safe_commit_boundary,
        )

    # ------------------------------- 无可复用 Prefix 的完整 Replay 路径 -------------------------------
    # 没有 reusable prefix 时，构造 prefix replay batch。
    prefix_replay_batch = build_continuous_prefix_replay_batch(batch)

    # 构造完整 suffix batch。
    suffix_batch = build_continuous_suffix_batch(batch)

    # current_suffix_tokens 是当前 Suffix Forward 的右侧补齐宽度。
    current_suffix_tokens = int(suffix_batch.input_ids.shape[1])

    # ------------------------------- 校验当前 Batch 容量边界 -------------------------------
    # 当前 Suffix 不可能超过 Cycler 从完整数据集预计算出的最大值；越界说明容量元数据已经错位。
    if current_suffix_tokens > max_continuous_suffix_tokens:
        raise ValueError(
            "current suffix exceeds max_continuous_suffix_tokens: "
            f"current={current_suffix_tokens} maximum={max_continuous_suffix_tokens}"
        )

    # current_batch_width 是当前 Batch 右侧补齐后的输入宽度，正常情况下不会超过数据集上限。
    current_batch_width = int(batch.input_ids.shape[1])

    # 越界说明样本打包结果与 Cycler 提供的容量元数据不一致，不能静默扩张 KV Pool。
    if current_batch_width > max_context_tokens:
        raise ValueError(
            "current batch exceeds max_context_tokens: "
            f"current={current_batch_width} maximum={max_context_tokens}"
        )

    # ------------------------------- Detached Replay 共享 Prefix -------------------------------
    # detached replay 将 prefix 前向写入 committed cache，不保留训练图。
    replay_state = run_qwen_detached_replay_to_cache(
        model=model,
        manager=manager,
        batch=prefix_replay_batch,
        state_id=state_id,
        device=device,
        layer_types=all_layer_types,
        persistent_full_kv_pool=persistent_full_kv_pool,
        persistent_linear_cache_pool=persistent_linear_cache_pool,
        profiler=profiler,
    )

    # ------------------------------- Replay 路径构造 Suffix Cache -------------------------------
    # replay 成功后 committed block 的所有权暂时仍在本函数；只有 prepared result 返回后才转交给调用方。
    replay_suffix_cache_for_cleanup: QwenContinuousCache | None = None

    try:
        # replay 后的 context 长度必须等于 prefix_len。
        if replay_state.context_token_count != prefix_len:
            # 不一致说明 prefix replay batch 或 continuous cache 构造错误。
            raise RuntimeError(
                "detached replay context length does not match continuous prefix: "
                f"replay={replay_state.context_token_count} prefix={prefix_len}"
            )

        # 从 replay committed state 构造 suffix continuous cache。
        replay_suffix_cache = build_qwen_continuous_cache_from_committed_state(
            committed_state=replay_state,
            layer_types=all_layer_types,
            suffix_token_count=current_suffix_tokens,
            batch_size=batch_size,
            full_kv_pool=persistent_full_kv_pool,
            linear_cache_pool=persistent_linear_cache_pool,
            # 训练只会发布已完成 safe-boundary 捕获的 block，未提交表会在 finally 直接释放。
            zero_initialize_working_blocks=False,
        )

        # 保存清理引用；从这里到 Prepared Batch 发布前发生异常时必须归还 Working Block。
        replay_suffix_cache_for_cleanup = replay_suffix_cache

        # 配置 safe boundary 捕获。
        configure_qwen_safe_boundary_capture(
            replay_suffix_cache,
            safe_commit_boundary=safe_commit_boundary,
        )

        # ------------------------------- 发布 Replay 路径 Prepared Batch -------------------------------
        # prepared result 构造成功后，replay committed block 和 suffix working block 一并转交给调用方。
        return _QwenPreparedContinuousCacheBatch(
            # suffix_batch 是 Replay Prefix 后真正执行带梯度前向的输入。
            suffix_batch=suffix_batch,

            # replay_suffix_cache 持有本轮 Suffix Continuous Cache 与 Working Block。
            suffix_cache=replay_suffix_cache,

            # 完整 Replay 覆盖当前全部 Prefix Token。
            prefix_token_count=prefix_len,

            # 没有旧 State 时，整个 Prefix 都计作本轮 Delta 工作量。
            delta_token_count=prefix_len,

            # prefix_reused=False 标记本轮执行了完整 Detached Replay。
            prefix_reused=False,

            # 保存唯一的初始 replay 输入，供本累积窗口末尾重算 prefix VJP。
            prefix_replay_batch=prefix_replay_batch,

            # safe_commit_boundary 描述 Suffix 前向后可发布的下一版 Prefix。
            safe_commit_boundary=safe_commit_boundary,
        )
    except BaseException as primary_error:
        # ------------------------------- Replay 路径异常回滚 -------------------------------
        # cleanup_errors 收集释放失败，主异常仍保持为最终抛出的根因。
        cleanup_errors: list[BaseException] = []

        # Suffix Working Block 尚未发布时由当前函数负责归还。
        if replay_suffix_cache_for_cleanup is not None:
            try:
                # prepared batch 尚未发布，suffix working block 不属于任何可复用 state。
                release_qwen_suffix_working_blocks(replay_suffix_cache_for_cleanup)
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)

        try:
            # replay committed block 同样尚未发布；suffix 清理后归还 base，恢复整个临时 pool 的空闲状态。
            release_qwen_committed_cache_state_blocks(
                replay_state,
                full_kv_pool=persistent_full_kv_pool,
            )
        except BaseException as cleanup_error:
            cleanup_errors.append(cleanup_error)

        # 清理异常作为附加说明挂到主异常上，避免丢失真正失败位置。
        for cleanup_error in cleanup_errors:
            primary_error.add_note(f"replay cache cleanup also failed: {cleanup_error}")

        # 保留原始 traceback 继续向训练循环传播。
        raise


def usable_reusable_prefix_state(
        state: _QwenReusableContinuousPrefixState | None,
        batch: GuiTextPairBatch,
) -> _QwenReusableContinuousPrefixState | None:
    # ------------------------------- 检查基础复用条件 -------------------------------
    # 没有 state 或 batch 没有 continuous prefix 时不可复用。
    if state is None or not batch.continuous_prefix_lengths:
        # 返回 None 表示需要重新 replay prefix。
        return None

    # ------------------------------- 校验连续轨迹 Segment 身份 -------------------------------
    # cache 只能在同一个 session/compact 段中复用，不能只依靠 token 内容判断轨迹身份。
    if int(state.segment_id) != continuous_segment_id(batch):
        return None

    # ------------------------------- 校验已提交 Token 前缀长度 -------------------------------
    # base_len 是 reusable state 已提交 token 数。
    base_len = int(state.committed_state.context_token_count)

    # prefix_len 是当前 batch 共享 prefix 长度。
    prefix_len = int(batch.continuous_prefix_lengths[0])

    # base 必须为正且不能超过当前 prefix。
    if base_len <= 0 or base_len > prefix_len:
        # 不匹配时不能复用。
        return None

    # ------------------------------- 校验各行 Token 省略量 -------------------------------
    # batch_size 是当前 batch 行数。
    batch_size = int(batch.input_ids.shape[0])

    # 每行都必须精确省略 committed prefix；完整、部分省略或省略过多都需要重新 Replay。
    if any(batch_omitted_prefix_token_count(batch, row) != base_len for row in range(batch_size)):
        return None

    # ------------------------------- 校验视觉历史加载起点 -------------------------------
    # history 起点与 token prefix 必须来自同一个 committed state，不能重复或漏载视觉槽位。
    loaded_history_starts = loaded_history_start_lengths(batch)

    if any(int(start) != int(state.history_count) for start in loaded_history_starts):
        return None

    # ------------------------------- 校验视觉历史共享容量 -------------------------------
    # prefix_history_lengths 是每行 prefix 已包含历史视觉 slot 数。
    prefix_history_lengths = continuous_prefix_history_lengths(batch)

    # State 历史数必须非负，且不能超过任一行共享 Prefix 已包含的视觉槽位数。
    if state.history_count < 0 or any(int(length) < state.history_count for length in prefix_history_lengths):
        return None

    # ------------------------------- 返回可复用状态 -------------------------------
    # 所有检查通过，返回原 state。
    return state


def make_reusable_prefix_state(
        batch: GuiTextPairBatch,
        committed_state: QwenCommittedCacheState,
        *,
        boundary_identity: QwenPrefixBoundaryIdentity | None = None,
) -> _QwenReusableContinuousPrefixState:

    # prefix_len 是 committed_state 对应 token 数。
    prefix_len = int(committed_state.context_token_count)

    # prefix_len 必须为正。
    if prefix_len <= 0:
        # 空 prefix 不作为 reusable state。
        raise ValueError("committed prefix state requires a positive context length")

    # committed prefix 必须等于 batch continuous prefix。
    if not batch.continuous_prefix_lengths or int(batch.continuous_prefix_lengths[0]) != prefix_len:
        # 不一致说明 replay state 不是当前 batch prefix。
        raise ValueError("committed prefix state must match the batch continuous prefix length")

    # history_count 是 prefix 对应历史视觉 slot 数。
    history_count = int(continuous_prefix_history_lengths(batch)[0])

    # reusable state 只保存 cache 坐标和轨迹身份；完整 token/history 数据仍由 cycler 持有，避免逐步复制长前缀。
    return _QwenReusableContinuousPrefixState(
        committed_state=committed_state,
        history_count=history_count,
        segment_id=continuous_segment_id(batch),
        boundary_identity=boundary_identity,
    )


def make_reusable_prefix_state_at_boundary(
        batch: GuiTextPairBatch,
        committed_state: QwenCommittedCacheState,
        *,
        history_count: int,
        sample_index: int = 0,
        base_reusable_prefix_state: _QwenReusableContinuousPrefixState | None = None,
        boundary_identity: QwenPrefixBoundaryIdentity | None = None,
) -> _QwenReusableContinuousPrefixState:
    # prefix_len 是 boundary committed state 的 token 数。
    prefix_len = int(committed_state.context_token_count)
    # prefix_len 必须为正。
    if prefix_len <= 0:
        # 空边界不保存。
        raise ValueError("committed prefix state requires a positive context length")
    # row 是用于 safe boundary 的样本行。
    row = int(sample_index)
    # row 必须落在 batch 范围内。
    if row < 0 or row >= int(batch.input_ids.shape[0]):
        # 越界无法切 token/history。
        raise ValueError("committed boundary sample index is outside the batch")
    # non_pad_len 是该行有效 token 数。
    non_pad_len = batch_non_padding_length(batch, row)
    # omitted_prefix_len 是本地 batch 左侧已经省略的 committed prefix token 数。
    omitted_prefix_len = batch_omitted_prefix_token_count(batch, row)
    # local_prefix_len 是需要从当前 batch.input_ids 中保存的新增 prefix token 数。
    local_prefix_len = prefix_len - omitted_prefix_len
    # local_prefix_len 必须落在当前 batch 有效 token 范围内。
    if local_prefix_len < 0 or local_prefix_len > non_pad_len:
        # 否则会保存 padding token 或回退已省略 prefix。
        raise ValueError("committed boundary exceeds local batch non-padding length")
    # delta batch 必须绑定到被省略前缀对应的旧 state；完整 token 内容由 cycler 保留，无需在 cache state 中复制。
    if omitted_prefix_len > 0:
        # 省略旧 prefix 时必须提供旧 reusable state 才能验证 cache 起点。
        if base_reusable_prefix_state is None:
            raise ValueError("base reusable prefix state is required for delta batch boundary")
        # 旧 committed cache 的 token 数必须正好等于省略长度。
        if int(base_reusable_prefix_state.committed_state.context_token_count) != omitted_prefix_len:
            raise ValueError("base reusable prefix token length does not match omitted prefix length")
    # history_count 不能为负。
    if history_count < 0:
        # 负历史 slot 无意义。
        raise ValueError("history_count cannot be negative")
    # segment_id 来自 batch 的显式轨迹身份，safe boundary 不改变所属段。
    segment_id = continuous_segment_id(batch)
    # loaded_history_start 是该行历史加载起点。
    loaded_history_start = loaded_history_start_lengths(batch)[row]
    # delta batch 的 token/history 起点必须来自同一个旧 committed state。
    if omitted_prefix_len > 0 and base_reusable_prefix_state is not None:
        # 旧 state 还必须属于当前轨迹段，不能只凭长度相等接受跨段 cache。
        if int(base_reusable_prefix_state.segment_id) != segment_id:
            raise ValueError("base reusable prefix segment does not match boundary segment")
        # base_history_count 是旧 prefix 已提交的 history slot 数。
        base_history_count = int(base_reusable_prefix_state.history_count)
        # new_history_count 是本次边界相对旧 prefix 新增的 history slot 数。
        new_history_count = history_count - base_history_count
        # 新增 history 不能为负。
        if new_history_count < 0:
            raise ValueError("history boundary cannot be before base reusable history")
        # 当前 batch 的视觉 suffix 必须紧接旧 state 的 history 末尾，不能重复或漏载 slot。
        if int(loaded_history_start) != base_history_count:
            raise ValueError("loaded history start does not match base reusable history length")
    elif int(loaded_history_start) != 0:
        # 完整 token batch 也必须从第 0 个 history slot 开始，防止 token/history 坐标来源不一致。
        raise ValueError("full boundary batch must load history from slot zero")
    # 构造 safe boundary reusable state。
    return _QwenReusableContinuousPrefixState(
        committed_state=committed_state,
        history_count=history_count,
        segment_id=segment_id,
        boundary_identity=boundary_identity,
    )


def configure_qwen_safe_boundary_capture(
        cache: QwenContinuousCache,
        *,
        safe_commit_boundary: _QwenContinuousSafeCommitBoundary | None,
) -> None:
    # ------------------------------- 清理上一次捕获状态 -------------------------------

    # 重置本轮需要从 Suffix 捕获的 Token 数。
    cache.safe_commit_delta_tokens = 0

    # 重置捕获来源为 Batch 第 0 行；存在边界时会在下方覆盖。
    cache.safe_commit_sample_index = 0

    # 清空上轮已经完成捕获的 Full Attention 层索引。
    cache.safe_commit_captured_full_attention_layers.clear()

    # 解除上轮 Linear Attention 边界状态槽引用。
    cache.safe_commit_linear_cache_store = None

    # 没有 safe boundary 时不配置捕获。
    if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
        # suffix 没有可提交 token。
        return

    # ------------------------------- 配置本轮捕获边界 -------------------------------

    # 保存需要捕获的 delta token 数。
    cache.safe_commit_delta_tokens = int(safe_commit_boundary.suffix_token_count)

    # 保存需要捕获的样本行。
    cache.safe_commit_sample_index = int(safe_commit_boundary.sample_index)

    # Safe Commit 只能在已存在 Committed Prefix 的 Suffix Cache 上捕获。
    if cache.base_state is None:
        raise RuntimeError("safe boundary capture requires a committed base state")

    # 选择当前 Base 状态槽之外的单行槽，避免捕获新边界时覆盖仍在读取的 Linear State。
    if cache.linear_cache_pool is not None:
        if cache.base_state.linear_cache_slot is None:
            raise RuntimeError("hybrid safe boundary is missing a linear cache slot")
        cache.safe_commit_linear_cache_store = cache.linear_cache_pool.boundary_store(
            cache.linear_cache_pool.state_store(cache.base_state.linear_cache_slot)
        )


def continuous_prefix_history_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # 优先使用显式 prefix history 长度。
    if batch.continuous_prefix_history_lengths:
        # 长度必须每行一个。
        if len(batch.continuous_prefix_history_lengths) != batch_size:
            # 不一致会导致历史坐标错位。
            raise ValueError("continuous_prefix_history_lengths must have one entry per sample")
        # 返回 int tuple。
        return tuple(int(length) for length in batch.continuous_prefix_history_lengths)

    # 没有显式长度但有 history_clips 时，默认所有 history 都属于 prefix。
    if batch.history_clips is not None:
        # 返回每行相同的 history slot 数。
        return tuple(int(batch.history_clips.shape[1]) for _index in range(batch_size))

    # 无 history 时返回全 0。
    return tuple(0 for _index in range(batch_size))


def loaded_history_start_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # 优先使用显式加载起点。
    if batch.loaded_history_start_lengths:

        # 长度必须每行一个。
        if len(batch.loaded_history_start_lengths) != batch_size:
            # 不一致会导致全局/局部 history 坐标错位。
            raise ValueError("loaded_history_start_lengths must have one entry per sample")

        # 返回 int tuple。
        return tuple(int(length) for length in batch.loaded_history_start_lengths)

    # 默认从全局 history 0 开始加载。
    return tuple(0 for _index in range(batch_size))


def continuous_segment_id(batch: GuiTextPairBatch) -> int:
    # continuous segment identity 必须逐行提供，生产 cache 不能依赖 token 相等推断会话身份。

    # batch_size 读取 input_ids 的行数，作为 Segment 元数据必须覆盖的样本数量。
    batch_size = int(batch.input_ids.shape[0])

    # continuous_segment_ids 必须与 batch 每一行一一对应，不能缺少或多出轨迹身份。
    if len(batch.continuous_segment_ids) != batch_size:
        # 行数不一致时无法判断哪些样本能够共享 committed cache，直接拒绝该 batch。
        raise ValueError("continuous_segment_ids must have one entry per sample")

    # segment_id 以第 0 行作为当前 batch 的共享 Segment 身份基准。
    segment_id = int(batch.continuous_segment_ids[0])

    # Segment ID 使用非负整数表示 session、compact 段和 epoch generation 的组合身份。
    if segment_id < 0:
        # 负值不属于生产 Segment 编号空间，通常表示上游元数据未正确初始化。
        raise ValueError("continuous_segment_ids cannot contain negative values")

    # 逐行比较剩余 Segment ID，确保整个 batch 都位于同一条可连续复用的轨迹段中。
    if any(int(value) != segment_id for value in batch.continuous_segment_ids[1:]):
        # 混合不同 session、compact 段或 epoch 的样本会导致 KV/history cache 错位。
        raise ValueError("continuous batch cannot mix session/compact segments")

    # 全部检查通过后返回唯一 Segment ID，供 reusable prefix state 绑定和比对。
    return segment_id


def batch_non_padding_length(batch: GuiTextPairBatch, row: int) -> int:
    # attention_mask 中 1 的数量就是该行真实输入 token 数，不包含右侧 padding。
    return int(batch.attention_mask[int(row)].sum().item())


def batch_omitted_prefix_token_count(batch: GuiTextPairBatch, row: int) -> int:
    # ------------------------------- 处理无连续坐标元数据的 Batch -------------------------------

    # 没有 continuous metadata 时，batch 没有省略任何左侧 prefix。
    if not batch.continuous_prefix_lengths or not batch.continuous_suffix_lengths:
        return 0

    # ------------------------------- 读取完整坐标与本地输入长度 -------------------------------

    # prefix_len/suffix_len 属于完整坐标系；non_pad_len 是当前 batch 实际携带的局部 token 数。
    prefix_len = int(batch.continuous_prefix_lengths[int(row)])
    suffix_len = int(batch.continuous_suffix_lengths[int(row)])
    non_pad_len = batch_non_padding_length(batch, int(row))

    # ------------------------------- 推导并校验已省略 Prefix -------------------------------

    # 完整长度减去实际长度，就是已由 committed KV cache 覆盖并从 input_ids 左侧省略的 token 数。
    omitted = prefix_len + suffix_len - non_pad_len

    # 省略量必须位于共享 prefix 内；越界说明 input_ids、attention_mask 或 continuous metadata 已错位。
    if omitted < 0 or omitted > prefix_len:
        raise ValueError(
            "omitted continuous prefix token count is outside the shared prefix: "
            f"row={row} omitted={omitted} prefix={prefix_len} suffix={suffix_len} non_pad={non_pad_len}"
        )

    # ------------------------------- 返回本地输入左侧偏移 -------------------------------

    # 完整 batch omitted=0；delta batch omitted>0。
    return int(omitted)


def release_qwen_suffix_working_blocks(
        cache: QwenContinuousCache,
        *,
        keep_blocks: Iterable[int] = (),
) -> None:
    # Cache 统一展平单样本或多样本 Working Block Table。
    working_block_ids = cache.full_kv_working_block_ids
    # 没有 working blocks 时无需释放。
    if not working_block_ids:
        # 直接返回。
        return
    # keep 是 safe commit 后仍需保留的 block 集合。
    keep = {int(block) for block in keep_blocks}
    # releasable 排除 Safe Commit 接管的 Block；Pool.release 会先完整校验再修改 allocator 元数据。
    releasable = tuple(
        block
        for block in working_block_ids
        if block not in keep
    )
    # 有可释放 block 时一次归还，避免某行失败留下前几行已经释放的半清理状态。
    if releasable:
        cache.full_kv_pool.release(releasable)


def commit_qwen_safe_boundary_working_state(
        prepared: _QwenPreparedContinuousCacheBatch,
        *,
        state_id: str,
) -> tuple[QwenCommittedCacheState, tuple[int, ...]] | None:
    # safe_commit_boundary 是训练前选择的安全提交边界。
    safe_commit_boundary = getattr(prepared, "safe_commit_boundary", None)
    # 没有安全边界或边界为空时不提交。
    if safe_commit_boundary is None or safe_commit_boundary.suffix_token_count <= 0:
        # 返回 None 表示没有 commit。
        return None
    # cache 是 Suffix Forward 使用并持有 Working Block 的 Continuous Cache。
    cache = prepared.suffix_cache
    # expected_full_layers 直接来自 Runtime Pool 的 Full Attention 层数。
    expected_full_layers = int(cache.full_kv_pool.spec.layer_count)

    # captured_full_layers 是实际捕获到的 full attention 层集合。
    captured_full_layers = cache.safe_commit_captured_full_attention_layers

    # 如果存在 full attention 层，实际捕获数量必须完整匹配。
    if expected_full_layers > 0 and len(captured_full_layers) != expected_full_layers:
        # 否则 committed full KV 不完整。
        raise RuntimeError(
            "safe commit boundary did not capture every full-attention layer: "
            f"captured={len(captured_full_layers)} expected={expected_full_layers}"
        )
    # linear attention boundary store 必须存在。
    boundary_linear_cache_store = cache.safe_commit_linear_cache_store
    # Hybrid attention requires a captured linear state.  Full-only models do
    # not allocate one and commit only their K/V boundary.
    if cache.linear_cache_pool is not None and boundary_linear_cache_store is None:
        # linear attention recurrent state 会缺失。
        raise RuntimeError("safe commit boundary did not capture linear-attention state")
    # block_size 是 full KV block token 容量。
    block_size = int(cache.full_kv_pool.spec.block_size_tokens)
    # committed_working_block_count 是 safe boundary 覆盖的 working block 数。
    committed_working_block_count = (int(safe_commit_boundary.suffix_token_count) + block_size - 1) // block_size
    # sample_index 是要提交的样本行。
    sample_index = int(safe_commit_boundary.sample_index)
    # 将指定样本 working state 提交为新的 committed state。
    committed_state = commit_qwen_continuous_cache_sample_working_state(
        cache=cache,
        state_id=state_id,
        sample_index=sample_index,
        context_token_count=int(safe_commit_boundary.total_token_count),
        boundary_linear_cache_store=boundary_linear_cache_store,
        committed_working_block_count=committed_working_block_count,
    )
    # base_blocks 是提交前已存在的 committed blocks。
    base_blocks = {
        int(block)
        for block in (
            ()
            if cache.base_state is None
            else cache.base_state.full_kv_block_table
        )
    }
    # keep_blocks 只能来自新 committed state 实际新增引用的 working blocks；packing 可能让数量少于 committed_working_block_count。
    keep_blocks = tuple(block for block in committed_state.full_kv_block_table if int(block) not in base_blocks)
    # 返回新 committed state 和需要保留的 block。
    return committed_state, keep_blocks


def run_qwen_detached_replay_to_cache(
        *,
        model: GuiVLAModel,
        manager: ParameterBucketResidentManager,
        batch: GuiTextPairBatch,
        state_id: str,
        device: torch.device,
        layer_types: Sequence[str],
        persistent_full_kv_pool: FullAttentionKVBlockPool,
        persistent_linear_cache_pool: QwenLinearAttentionCachePool | None,
        profiler: _TrainStepProfiler | None = None,
) -> QwenCommittedCacheState:
    # ------------------------------- 校验 Detached Replay 输入 -------------------------------

    # detached replay 用于单条历史前缀，不承担 micro-batch 训练。
    if int(batch.input_ids.shape[0]) != 1:
        raise RuntimeError("detached replay currently supports batch size 1")

    # ------------------------------- 准备共享 Prefix 输入 -------------------------------

    # text_model 是 Qwen 语言模型主体。
    text_model = model.qwen.model.language_model

    # input_ids 形状为 [1, T]，搬到训练设备。
    input_ids = cast(torch.LongTensor, batch.input_ids.to(device=device))

    # attention_mask 形状为 [1, T]，搬到训练设备。
    attention_mask = batch.attention_mask.to(device=device)

    # batch_size 固定为 1，但保留变量便于下游统一。
    batch_size = int(input_ids.shape[0])

    # replay_token_count 是需要写入 Committed Cache 的共享 Prefix Token 数 T。
    replay_token_count = int(input_ids.shape[1])

    # hidden_states 形状为 [1, T, hidden]，position_ids 是 Qwen/MRoPE 位置。
    # Detached replay is a numerical cache fill only.  Build visual/input
    # embeddings under no_grad as well, otherwise the history/native towers
    # allocate a large graph that is discarded before the backbone replay.
    with torch.no_grad():
        hidden_states, position_ids = prepare_qwen_training_inputs(
            model,
            batch,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device=device,
            cache_params=None,
            position_offset=0,
        )

    # ------------------------------- 拆分 Replay 位置坐标 -------------------------------

    # 生产 Detached Replay 已排除当前 Qwen 原生图像，因此上一步返回的 position_ids 为 None。
    # split helper 会生成 text_position_ids=[1, T] 和 rope_position_ids=[3, 1, T]，
    # 两者都使用从 0 到 T-1 的普通文本位置。
    # 训练 Suffix 含原生图像时则直接使用 [3, B, T] M-RoPE，并返回 text_position_ids=None。
    text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
        # 当前 Replay 固定传入 None；参数保留变量形式以维持统一输入构造接口。
        position_ids=position_ids,

        # Detached Replay 固定为单行 Batch。
        batch_size=batch_size,

        # replay_token_count 是需要写入 Committed Cache 的完整 Prefix Token 数。
        seq_len=replay_token_count,

        # 文本位置和三维 RoPE 张量直接在训练设备上生成。
        device=device,
    )

    # position_embeddings=(cos, sin)，两个张量形状均为 [1, T_replay, D_rope]，供所有 Full Attention 层复用。
    position_embeddings = qwen_rotary_position_embeddings(
        text_model,
        hidden_states,
        rope_position_ids,
    )

    # ------------------------------- 固定完整主干层类型 -------------------------------

    # resolved_layer_types 由 runtime 初始化阶段缓存，Replay 不再重复扫描模型配置。
    resolved_layer_types = tuple(str(layer_type) for layer_type in layer_types)

    # ------------------------------- 构造 Replay Working Cache -------------------------------

    # replay_cache 为完整共享 Prefix 建立可写的 Full KV 与 Linear Attention Working State。
    replay_cache = build_qwen_continuous_cache(
        # ------------------------------- Replay 输入规模 -------------------------------
        # 本轮从空 Base 开始写入完整共享 Prefix。
        suffix_token_count=replay_token_count,

        # Detached Replay 固定为单行 Batch。
        batch_size=batch_size,

        # ------------------------------- 模型层布局 -------------------------------
        # 层类型决定每层读取 Full KV 还是 Linear State。
        layer_types=resolved_layer_types,

        # ------------------------------- Runtime 固定 Pool -------------------------------
        # Full KV Storage 已在 Runtime 初始化时按训练上界一次性分配。
        full_kv_pool=persistent_full_kv_pool,

        # Linear State 双槽与 Batch 工作区同样由 Runtime 预分配。
        linear_cache_pool=persistent_linear_cache_pool,

        # ------------------------------- 初始化策略 -------------------------------
        # replay 必须完整成功后才能 commit；每层 write_sequence 会覆盖有效 KV 并清零尾部。
        zero_initialize_working_blocks=False,
    )

    # ------------------------------- 执行无梯度 Replay 并提交 Prefix -------------------------------

    try:
        # replay 不训练，只把当前 batch 的输出状态写入 continuous cache。
        with torch.no_grad():
            # hidden_states 依次穿过所有 Qwen 层，continuous cache 记录每层 state。
            run_qwen_no_grad_backbone(
                # Resident manager 在同一完整前向执行域内按 Module 依赖滚动传输 Bucket。
                manager=manager,
                text_model=text_model,

                # Replay 输入、完整层类型表和注意力位置数据。
                hidden_states=hidden_states,
                layer_types=resolved_layer_types,
                attention_mask=attention_mask,
                text_position_ids=text_position_ids,
                position_embeddings=position_embeddings,

                # Cache 接收每层 Full KV 与 Linear Attention State。
                cache_params=replay_cache,

                # profiler 只记录阶段耗时，不改变 Replay 计算。
                profiler=profiler,
                profile_scope="cache_replay",
            )

        # 将 working state 提交成可复用 prefix state。
        committed_prefix_state = commit_qwen_continuous_cache_working_state(
            cache=replay_cache,
            state_id=state_id,
            context_token_count=replay_token_count,
        )

    except BaseException as primary_error:
        # ------------------------------- Replay 失败时归还 Working Block -------------------------------

        try:
            # replay 结果尚未发布，全部 working KV block 都归当前函数所有，失败时必须原子归还。
            release_qwen_suffix_working_blocks(replay_cache)
        except BaseException as cleanup_error:
            primary_error.add_note(f"detached replay KV cleanup also failed: {cleanup_error}")
        raise

    # ------------------------------- 返回已提交的 Prefix Cache -------------------------------

    # 调用方只需要跨 Step 的 Prefix 所有权，不再返回已经完成使命的 Replay Cache。
    return committed_prefix_state


class CpuResidentOptimizer:
    """用 CPU fp32 AdamW 更新常驻训练参数，并管理梯度接收与 H2D 回载缓冲区。"""

    host_parameters = False
    workspace = None

    def __init__(
            self,
            resident_modules: torch.nn.Module,
            *,
            learning_rate: float,
            resident_parameter_store: CpuMasterParameterStore,
            resident_gradient_arena: Any | None = None,
            host_parameters: bool = False,
    ) -> None:
        # resident_modules 是常驻训练设备的 LoRA、Qwen 非主干模块和 GUI 自有模块集合。
        self.resident_modules = resident_modules
        self.resident_gradient_arena = resident_gradient_arena
        # Runtime 构造完成后填入，供不持有 live model 的 checkpoint callback 合并配置与冻结权重。
        self.artifact_config_fragment: dict[str, Any] | None = None
        self.frozen_resident_store: CpuMasterParameterStore | None = None
        self.history_position_migration_receipts: tuple[dict[str, Any], ...] = ()

        # module_parameter_names 是 ModuleDict 内部参数名，可能与完整 GuiVLAModel 参数名不同。
        self.module_parameter_names = tuple(
            name for name, parameter in resident_modules.named_parameters()
            if parameter.requires_grad
        )

        # 没有可训练参数时，该 optimizer 没有实际意义。
        if not self.module_parameter_names:
            raise ValueError("CpuResidentOptimizer requires trainable parameters")

        # store_name_by_module_name 把 ModuleDict 内部名映射到 CPU master store 使用的完整模型参数名。
        self.store_name_by_module_name = {
            name: resident_module_parameter_store_name(name)
            for name in self.module_parameter_names
        }

        # module_name_by_store_name 反向映射，后续从 CPU store 名找到当前 GPU resident Parameter。
        self.module_name_by_store_name = {
            store_name: module_name
            for module_name, store_name in self.store_name_by_module_name.items()
        }

        # 反向映射数量减少表示两个模块参数错误映射到了同一个 CPU store 名。
        if len(self.module_name_by_store_name) != len(self.store_name_by_module_name):
            raise RuntimeError("Resident parameter name mapping is not one-to-one")

        # resident 模块在 Runtime 生命周期内不会替换 Parameter；一次建立 CPU store 名到设备参数的稳定索引。
        module_parameters = dict(self.resident_modules.named_parameters())
        self.parameters_by_store_name = {
            store_name: module_parameters[module_name]
            for store_name, module_name in self.module_name_by_store_name.items()
        }
        if resident_gradient_arena is not None and any(
            not resident_gradient_arena.owns_parameter(parameter)
            for parameter in self.parameters_by_store_name.values()
        ):
            raise ValueError("Resident gradient arena must cover every optimizer parameter")

        # names 是 CPU master store 的参数名；CPU AdamW、gradient buffer 和 reload 都按该命名空间运行。
        self.names = tuple(self.store_name_by_module_name[name]
                           for name in self.module_parameter_names)

        # 生产路径要求加载阶段的 store 已经包含 resident 非主干和 LoRA 全部训练参数。
        missing_store_names = [
            name
            for name in self.names
            if name not in resident_parameter_store.names
        ]

        if missing_store_names:
            # 缺少任一 master 参数都会使 AdamW 或更新后 H2D reload 无法完成。
            raise KeyError(f"Resident CPU master store missing parameters: {missing_store_names}")

        # 校验 CPU master store 形状与当前 resident GPU 参数一致。
        self.validate_parameter_store_shapes(resident_parameter_store)

        # subset 共享外部 store 的 bucket view，不复制第二份 CPU master 参数。
        self.parameter_store = resident_parameter_store.subset(self.names)

        # ------------------------------- 分配 CPU FP32 AdamW 动量状态 -------------------------------
        # cpu_optimizer 为每个 resident 参数分配并维护 fp32 一阶动量 m 和二阶动量 v。
        self.cpu_optimizer = CpuAdamWStateStore(
            self.parameter_store,
            self.names,
            CpuAdamWConfig(learning_rate=learning_rate, weight_decay=0.0),
        )

        # ------------------------------- 分配 CPU BF16 梯度接收区 -------------------------------
        # gradient_buffers 是 CPU 侧 bf16 梯度接收区，按参数名复用，避免 D2H 时把 bf16 梯度扩成 fp32 传输。
        self.workspace = None
        self.host_parameters = host_parameters
        self.gradient_buffers, self.gradient_bucket_storages = (
            ({}, {}) if host_parameters else self.allocate_gradient_buffers())

        # ------------------------------- 复用/分配 CPU BF16 H2D Reload Staging -------------------------------
        # CUDA 生产路径的梯度接收区与回载 staging 具有相同布局且生命周期互斥，优先复用同一份 pinned storage。
        # 只有 CPU 兼容路径出现 dtype 不同时才额外分配独立回载区。
        self.reload_staging_buffers, self.reload_staging_bucket_storages = (
            ({}, {}) if host_parameters else self.allocate_reload_staging_buffers())

        # param_groups 模拟 torch optimizer 接口，供统计参数量和 checkpoint 使用。
        self.param_groups = [{"params": list(self.named_parameters().values())}]

        # last_update 记录最近一次 CPU AdamW 更新摘要。
        self.last_update = CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=0)

        # _closed 防止 runtime 正常/异常收尾重复关闭 CPU AdamW 线程池。
        self._closed = False

    @property
    def state_tensor_count(self) -> int:
        # 返回 CPU AdamW 状态张量数量。
        return self.cpu_optimizer.state_tensor_count

    @property
    def state_numel(self) -> int:
        # 返回 CPU AdamW 状态元素总数。
        return self.cpu_optimizer.state_numel

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.workspace is not None:
            self.workspace.queue.drain()
        if self.persistent_gradients:
            # A G-window reset, not a native zeroFalse optimizer semantic:
            # unused prebound zeros are excluded by the arena's touched mask.
            self.resident_gradient_arena.begin_window()
            return
        # 遍历当前 optimizer 管理的全部可训练参数。
        for parameter in self.named_parameters().values():
            # 没有梯度则无需清理。
            if parameter.grad is None:
                continue
            # set_to_none=True 可以释放 grad tensor 引用。
            if set_to_none:
                parameter.grad = None
            else:
                # set_to_none=False 保留 grad tensor 并原地清零。
                parameter.grad.detach_()
                parameter.grad.zero_()

    @property
    def persistent_gradients(self) -> bool:
        return bool(self.resident_gradient_arena is not None and self.resident_gradient_arena.persistent)

    def has_gradient(self, parameter: torch.nn.Parameter) -> bool:
        if self.resident_gradient_arena is not None:
            return self.resident_gradient_arena.has_gradient(parameter)
        return parameter.grad is not None

    def close(self) -> None:
        # close 是幂等资源收尾；CPU master/moment 仍由 store 管理，但训练期 GPU/pinned 引用必须立即解除。
        if self._closed:
            # CPU AdamW 线程池已经关闭时不重复执行 close。
            return

        # cleanup_errors 延后报告关闭故障，确保一项失败不会阻止其余大型引用解除。
        cleanup_errors: list[BaseException] = []

        try:
            # 先关闭 CPU AdamW 内部线程池，确保没有后台任务继续访问 moment storage。
            self.cpu_optimizer.close()
        except BaseException as error:
            cleanup_errors.append(error)

        try:
            # 释放设备梯度；异常退出时它们可能仍持有完整 resident 参数大小的 CUDA storage。
            # Persistent grad lifetime belongs to the separate arena owner;
            # never zero/rebind while shutdown may still have unknown readers.
            if not self.persistent_gradients:
                self.zero_grad(set_to_none=True)
        except BaseException as error:
            cleanup_errors.append(error)

        # param_groups 和稳定参数索引都直接引用旧 GPU Parameter；模型稍后替换为 meta 时不会自动更新这些引用。
        self.param_groups.clear()
        self.parameters_by_store_name.clear()

        # 生产 ModuleDict 还包含共享模块和独立 LoRA 参数包装器；清空注册表可释放模型外的第二组参数引用。
        if isinstance(self.resident_modules, torch.nn.ModuleDict):
            self.resident_modules.clear()
        self.resident_modules = torch.nn.Module()

        # D2H 梯度区和 H2D reload 区都是大块 pinned storage；关闭后不再有异步传输读取它们。
        self.gradient_buffers.clear()
        self.gradient_bucket_storages.clear()
        self.reload_staging_buffers.clear()
        self.reload_staging_bucket_storages.clear()

        if cleanup_errors:
            # 保持可重入状态，调用方可再次 close；大型设备和 pinned 引用已经尽可能解除。
            raise RuntimeError("Failed to fully close resident optimizer") from cleanup_errors[0]

        # 标记关闭完成，供 Runtime 异常清理和 finally 重入判断。
        self._closed = True

    @property
    def checkpoint_step(self) -> int:
        # checkpoint 中的 AdamW step 来自 CPU optimizer，决定 bias correction。
        return int(self.cpu_optimizer.step)

    def checkpoint_state_tensor_views(self) -> dict[str, torch.Tensor]:
        # 返回现有 fp32 moment view；writer 按 shard 消费，不复制全量 optimizer 状态。
        return self.cpu_optimizer.state_tensor_views()

    def checkpoint_state_metadata(self) -> dict[str, Any]:
        return {"optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
                "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION,
                "optimizer_step": self.checkpoint_step,
                "parameter_steps": self.cpu_optimizer.parameter_steps}

    def load_checkpoint_from_model_dir(self, model_dir: str | Path, *, compatible: bool = False) -> None:
        # resolved_model_dir 把 str | Path 统一为 checkpoint 目录对象。
        resolved_model_dir = Path(model_dir)

        # 原生 Qwen 目录没有 optimizer index，表示从 0 开始训练。
        index_path = resolved_model_dir / RESIDENT_OPTIMIZER_INDEX_FILENAME

        if not index_path.exists():
            # 没有 optimizer index 是原生模型目录的正常从 0 训练路径。
            self.optimizer_inheritance_summary = {"inherited": False, "reason": "source_has_no_optimizer",
                "restored_parameters": 0, "new_parameters": len(self.names)}
            return
        if compatible:
            self._load_compatible_checkpoint(resolved_model_dir)
            return

        position_migration = prepare_history_position_migration(
            resolved_model_dir, require_optimizer=True,
        )
        receipts = history_position_migration_receipts(resolved_model_dir)
        if position_migration is not None and position_migration.receipt not in receipts:
            receipts = (*receipts, position_migration.receipt)

        # 按现有 moment view 原位加载 checkpoint，避免额外构造完整 optimizer state_dict。
        metadata = load_named_tensor_state_hf_folder(
            resolved_model_dir,
            self.checkpoint_state_tensor_views(),
            index_filename=RESIDENT_OPTIMIZER_INDEX_FILENAME,
            expected_metadata={
                "optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
                "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION,
            },
            **({"history_position_migration": position_migration} if position_migration is not None else {}),
        )

        # 恢复 AdamW step，保证 bias correction 与保存前连续。
        self.cpu_optimizer.restore_step(int(metadata.get("optimizer_step", -1)),
            **({"parameter_steps":metadata["parameter_steps"]} if "parameter_steps" in metadata else {}))
        self.optimizer_inheritance_summary = {"inherited": True, "compatible": False,
            "restored_parameters": len(self.names), "new_parameters": 0,
            "legacy_global_steps_assumed": "parameter_steps" not in metadata}
        self.history_position_migration_receipts = receipts
        if receipts and self.artifact_config_fragment is not None:
            self.artifact_config_fragment['guipilot_training'][MIGRATION_FIELD] = list(receipts)
        if position_migration is not None:
            LOG.info(
                "历史位置结构迁移 | 移除帧号参数：%s | 移除对应Adam状态：%s | "
                "保留其余权重与动量、Adam步数：%d | 新位置机制：backbone_only",
                position_migration.removed_model_names, position_migration.removed_optimizer_names,
                self.cpu_optimizer.step,
            )

        # last_update 只记录恢复后的 step，不伪造本进程尚未执行的参数更新数量。
        self.last_update = CpuAdamWUpdateSummary(
            updated_tensors=0,
            updated_params=0,
            step=self.cpu_optimizer.step,
        )

    def _load_compatible_checkpoint(self, model_dir: Path) -> None:
        """Restore only name/shape-compatible active moments; new names stay zero."""
        from safetensors import safe_open
        payload = json.loads((model_dir/RESIDENT_OPTIMIZER_INDEX_FILENAME).read_text(encoding="utf-8"))
        metadata, weight_map = payload.get("metadata", {}), payload.get("weight_map", {})
        if (metadata.get("optimizer_format") != RESIDENT_OPTIMIZER_STATE_FORMAT
                or metadata.get("optimizer_version") != RESIDENT_OPTIMIZER_STATE_VERSION
                or not isinstance(weight_map, dict) or not weight_map):
            raise ValueError("Unsupported compatible optimizer checkpoint")
        step = metadata.get("optimizer_step")
        if type(step) is not int or step < 0 or self.checkpoint_step != 0:
            raise ValueError("Compatible Adam restore requires a fresh destination and a valid source step")
        first = {name.removeprefix("exp_avg.") for name in weight_map if name.startswith("exp_avg.")}
        second = {name.removeprefix("exp_avg_sq.") for name in weight_map if name.startswith("exp_avg_sq.")}
        if first != second or len(weight_map) != 2*len(first):
            raise ValueError("Optimizer checkpoint must contain exact named first/second moment pairs")
        saved_steps = metadata.get("parameter_steps", {name:step for name in first})
        if (not isinstance(saved_steps, dict) or set(saved_steps) != first
                or any(type(value) is not int or not 0 <= value <= step for value in saved_steps.values())):
            raise ValueError("Saved per-parameter Adam step metadata differs from named moment pairs")
        targets = self.checkpoint_state_tensor_views()
        restored, incompatible = [], []
        with torch.no_grad():
            for name in self.names:
                if name not in first:
                    continue
                tensors = []
                for prefix in ("exp_avg.", "exp_avg_sq."):
                    key = prefix+name
                    shard = (model_dir/weight_map[key]).resolve()
                    if model_dir.resolve() not in shard.parents:
                        raise ValueError("Optimizer shard escapes its checkpoint directory")
                    with safe_open(shard, framework="pt", device="cpu") as handle:
                        view = handle.get_slice(key)
                        tensors.append((key, tuple(view.get_shape()), view.get_dtype(), shard))
                if tensors[0][1] != tensors[1][1]:
                    raise ValueError("Optimizer first/second moment shapes disagree")
                if tensors[0][1] != tuple(targets[tensors[0][0]].shape):
                    incompatible.append(name)
                    continue
                for key, _shape, dtype, shard in tensors:
                    if dtype != "F32":
                        raise ValueError("Compatible Adam moments must retain their saved FP32 precision")
                    with safe_open(shard, framework="pt", device="cpu") as handle:
                        targets[key].copy_(handle.get_tensor(key))
                restored.append(name)
        parameter_steps = {name:saved_steps[name] if name in restored else 0 for name in self.names}
        self.cpu_optimizer.restore_step(step, parameter_steps=parameter_steps)
        self.last_update = CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=step)
        self.optimizer_inheritance_summary = {"inherited": True, "compatible": True,
            "restored_parameters": len(restored), "new_parameters": len(self.names)-len(restored),
            "shape_incompatible_parameters": incompatible,
            "not_inherited_frozen_or_absent_parameters": len(first-set(self.names)),
            "legacy_global_steps_assumed": "parameter_steps" not in metadata,
            "new_parameter_bias_correction_step": 0}

    def step(
            self,
            *,
            profiler: _TrainStepProfiler | None = None,
            gradients_prevalidated: bool = False,
    ) -> CpuAdamWUpdateSummary:
        # params 是当前可训练参数名到 GPU 参数的映射。
        params = self.named_parameters()
        # grad_d2h 阶段把 GPU 梯度拷到 CPU。
        with (
                profiler.stage("train_step.resident_optimizer.grad_d2h")
                if profiler is not None
                else nullcontext()
        ):
            # gradients 中每个张量形状与对应参数相同，实际 storage 来自复用的 CPU gradient_buffers。
            gradients = self.copy_gradients_to_cpu_buffers(params)
        # cpu_adam 阶段在 CPU 主参数和 m/v 上执行 AdamW。
        with (
                profiler.stage("train_step.resident_optimizer.cpu_adam")
                if profiler is not None
                else nullcontext()
        ):
            if self.host_parameters:
                self.last_update = self.cpu_optimizer.apply_gradients_parallel(
                    gradients, gradients_prevalidated=gradients_prevalidated)
                self.workspace.refresh()
                return self.last_update
            self.last_update = self.cpu_optimizer.apply_bucketed_gradients_parallel(
                gradients,
                gradient_bucket_storages=self.gradient_bucket_storages,
                gradients_prevalidated=gradients_prevalidated,
            )
        # 有梯度更新时，需要把 CPU 主参数重新装载回常驻模块。
        if gradients:
            # reload_h2d 阶段把更新后的主参数写回 GPU 参数。
            with (
                    profiler.stage("train_step.resident_optimizer.reload_h2d")
                    if profiler is not None
                    else nullcontext()
            ):
                # 只回灌本轮实际有梯度的参数 bucket，避免无梯度视觉/LoRA bucket 做无效 cast 和 H2D。
                self.load_updated_parameters_to_module(gradients.keys())
        # 返回本次更新摘要。
        return self.last_update

    def named_parameters(self) -> dict[str, torch.nn.Parameter]:
        # 参数对象在 Runtime 内保持稳定；直接复用初始化索引，避免每次优化器 step 重扫全部 resident 模块。
        return self.parameters_by_store_name

    def validate_parameter_store_shapes(self, resident_parameter_store: CpuMasterParameterStore) -> None:
        # 校验外部 CPU master store 的参数形状与当前 resident module 参数一致。
        for module_name, store_name in self.store_name_by_module_name.items():
            # module_shape 是设备侧 resident Parameter 的目标形状。
            module_shape = tuple(self.parameters_by_store_name[store_name].shape)

            # store_shape 是 CPU master 中同名参数 view 的形状。
            store_shape = tuple(resident_parameter_store.tensor(store_name).shape)

            if module_shape != store_shape:
                # 形状不一致时禁止构造 optimizer，避免梯度 D2H 或 reload H2D 越界。
                raise RuntimeError(
                    f"Resident parameter shape mismatch: module={module_name} store={store_name} "
                    f"module_shape={module_shape} store_shape={store_shape}"
                )

    def allocate_gradient_buffers(self) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # CUDA 生产路径优先使用 pinned CPU 梯度缓冲，配合 foreach non_blocking D2H。
        parameters = self.named_parameters()

        # 任意可训练参数位于 CUDA 时，就要求梯度缓冲可 pinned。
        require_pinned = any(parameter.device.type == "cuda" for parameter in parameters.values())

        # dtype_fn 决定每个参数的梯度接收 dtype；CUDA 路径保持 bf16 字节宽度，CPU 测试路径用 fp32。
        def dtype_fn(name: str) -> torch.dtype:
            parameter = parameters[name]
            return parameter.dtype if parameter.device.type == "cuda" else torch.float32

        # 按参数 bucket 生成连续梯度接收 storage 和参数 view。
        return self.allocate_bucket_aligned_buffers(
            dtype_for_name=dtype_fn,
            require_pinned=require_pinned,
            failure_message="Failed to allocate pinned resident gradient buffer; reduce frozen pinned host parameter budget",
        )

    def allocate_reload_staging_buffers(self) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # CUDA 生产路径使用 CPU pinned bf16 staging，避免 fp32 master 直接 H2D 传 4 bytes/param。
        parameters = self.named_parameters()

        # D2H 完成并且 CPU AdamW 返回后，梯度数值已不再使用；dtype 相同时可原位覆盖为回载参数。
        can_reuse_gradient_buffers = all(
            self.gradient_buffers[name].dtype == parameter.dtype
            for name, parameter in parameters.items()
        )
        if can_reuse_gradient_buffers:
            # 复制字典而不复制 tensor；两个命名视图共享同一组连续 storage，close 时仍可独立清空引用。
            return dict(self.gradient_buffers), dict(self.gradient_bucket_storages)

        # CPU 兼容路径的梯度 buffer 可能是 fp32、目标参数却是 bf16，此时必须分配目标 dtype staging。
        require_pinned = any(parameter.device.type == "cuda" for parameter in parameters.values())

        # dtype_fn 使用目标 resident 参数 dtype，保证 CPU master -> staging -> resident 的 dtype 语义一致。
        def dtype_fn(name: str) -> torch.dtype:
            parameter = parameters[name]
            return parameter.dtype

        # 按参数 bucket 生成连续 H2D reload staging storage 和参数 view。
        return self.allocate_bucket_aligned_buffers(
            dtype_for_name=dtype_fn,
            require_pinned=require_pinned,
            failure_message="Failed to allocate pinned resident H2D staging buffer; reduce frozen pinned host parameter budget",
        )

    def allocate_bucket_aligned_buffers(
            self,
            *,
            dtype_for_name: Callable[[str], torch.dtype],
            require_pinned: bool,
            failure_message: str,
    ) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
        # dtype_for_name 让同一套逻辑同时服务两类 buffer。
        # 梯度 D2H buffer 和 H2D reload staging 都必须与 CPU master bucket 一比一覆盖。

        # views 按参数名暴露 buffer view，保持现有 foreach copy 调用方式。
        # 例如 views["qwen.lm_head.weight"] 的形状与对应参数完全一致，但底层可能共享同一个 bucket storage。
        views: dict[str, torch.Tensor] = {}

        # storages 按 bucket index 保存连续底层 storage，CPU AdamW 可用它做整 bucket 更新。
        # 当前生产约束要求每个 buffer storage 都完整覆盖对应 CPU master bucket。
        storages: dict[int, torch.Tensor] = {}

        # names_set 用于过滤当前 optimizer 管理的参数。
        # set 查询是 O(1)，避免每个 bucket 内反复线性查找 self.names。
        names_set = set(self.names)

        # 按参数 store 的 bucket 顺序创建对应 buffer。
        # 该顺序与 CPU master store 的连续 bucket 链一致，便于后续 foreach copy 和 bucket Adam 保持稳定遍历。
        for bucket_index in self.parameter_store.bucket_indices_for_names(self.names):
            # spec 记录参数名、形状和元素数；
            # 这里不复用 CPU master 的 offset，而是为当前 buffer 重新紧凑排布。
            specs = tuple(
                spec for spec in self.parameter_store.bucket_tensor_specs(bucket_index) if spec.name in names_set)

            if not specs:
                # 理论上 bucket_indices_for_names 已经过滤过，这里保留空 bucket 防御是为了兼容未来 bucket layout 变化。
                continue

            # bucket_names 是 CPU master store 对该 bucket 的完整参数顺序。
            bucket_names = tuple(self.parameter_store.bucket_names(bucket_index))

            # 当前 optimizer 的 buffer 必须完整覆盖 CPU master bucket，不能只覆盖子集。
            spec_names = tuple(spec.name for spec in specs)

            if spec_names != bucket_names:
                raise RuntimeError(
                    f"Resident bucket buffer does not cover full CPU master bucket: "
                    f"bucket={bucket_index} specs={spec_names} bucket_names={bucket_names}"
                )

            # dtypes 收集本 bucket 中每个参数的目标 buffer dtype。
            dtype_by_name = {spec.name: dtype_for_name(spec.name) for spec in specs}

            # dtype_for_name 不允许返回 None；None 等价于丢失该参数 buffer，会破坏一比一 bucket 对应关系。
            missing_dtype_names = tuple(spec.name for spec in specs if dtype_by_name[spec.name] is None)

            if missing_dtype_names:
                raise RuntimeError(
                    f"Resident bucket buffer dtype is missing: "
                    f"bucket={bucket_index} names={missing_dtype_names}"
                )

            # dtypes 用来判断能否把当前 bucket 的全部参数放进同一个 typed storage。
            dtypes = {dtype_by_name[spec.name] for spec in specs}

            # 同一 bucket 内 dtype 不一致说明 bucket 规划不满足连续 typed storage 语义。
            if len(dtypes) != 1:
                # 生产路径不允许回退到逐参数 buffer，否则会破坏整 bucket copy/update 的性能假设。
                dtype_report = {
                    spec.name: str(dtype_by_name[spec.name])
                    for spec in specs
                }
                raise RuntimeError(
                    f"Resident bucket contains mixed buffer dtypes: "
                    f"bucket={bucket_index} dtypes={dtype_report}"
                )

            dtype = next(iter(dtypes))
            assert dtype is not None

            # storage_numel 按该 bucket 的参数元素顺序连续累加。
            # 所有参数 dtype 一致，因此可以用元素数而不是字节数计算一维 storage 长度。
            storage_numel = sum(int(spec.numel) for spec in specs)

            try:
                # torch.empty 不初始化内容；后续 D2H copy 或 fp32->bf16 staging copy 会完整覆盖这些位置。
                storage = torch.empty(
                    storage_numel,
                    dtype=dtype,
                    device="cpu",
                    pin_memory=require_pinned
                )

            except RuntimeError as exc:
                # pinned 分配失败通常说明系统可锁页内存不足，按生产约束直接抛出调用方提供的错误信息。
                raise RuntimeError(failure_message) from exc

            if require_pinned and not storage.is_pinned():
                # 某些环境可能接受 pin_memory 参数但实际没有返回 pinned tensor，这种情况不能继续训练。
                raise RuntimeError(f"Resident bucket buffer is not pinned: bucket={bucket_index}")

            # offset 是一维 storage 中的元素偏移，不是 byte offset。
            offset = 0

            for spec in specs:
                # view 与 storage 共享底层内存，形状恢复为参数原始 shape，供 foreach copy 按参数列表使用。
                view = storage[offset: offset + spec.numel].view(spec.shape)

                views[spec.name] = view

                # 推进到下一个参数在当前 compact storage 中的起点。
                offset += int(spec.numel)

            # 校验通过后，storage 与 CPU master bucket 一比一对应，可以登记为整 bucket storage。
            storages[bucket_index] = storage

        # views 用于按参数 copy；storages 用于可整 bucket 处理的快速路径。
        return views, storages

    def copy_gradients_to_cpu_buffers(
            self,
            params: dict[str, torch.nn.Parameter],
    ) -> dict[str, torch.Tensor]:
        # names_with_grad 保持参数遍历顺序，便于 foreach copy 与目标 buffer 对齐。
        if self.host_parameters:
            self.workspace.queue.drain()
            return {name: p.grad.detach() for name, p in params.items() if p.grad is not None}
        names_with_grad = tuple(name for name, parameter in params.items() if self.has_gradient(parameter))
        # 没有梯度时返回空字典，CPU Adam 不推进 step。
        if not names_with_grad:
            return {}
        # sources 是设备侧梯度，targets 是复用 CPU bf16 buffer；D2H 传输保持 bf16 字节宽度。
        sources = [params[name].grad.detach() for name in names_with_grad]
        targets = [self.gradient_buffers[name] for name in names_with_grad]

        # 同一轮 foreach D2H 的源梯度必须全部位于同一设备；在提交 copy 前失败可避免部分 buffer 被覆盖。
        source_device = sources[0].device
        if any(source.device != source_device for source in sources[1:]):
            raise RuntimeError("Resident gradients in one optimizer step must use the same device")

        # foreach_copy_ 一次提交一批 D2H copy，减少 Python 循环和每张量调度开销。
        torch._foreach_copy_(targets, sources, non_blocking=True)
        # pinned D2H 是异步提交；CPU Adam 读取 buffer 前必须等待 copy event 完成。
        if source_device.type == "cuda":
            d2h_ready = torch.cuda.Event()
            d2h_ready.record(torch.cuda.current_stream(source_device))
            d2h_ready.synchronize()
        # 返回给 CPU Adam 的梯度字典引用复用 buffer，不再分配新 CPU tensor。
        return {name: self.gradient_buffers[name] for name in names_with_grad}

    def load_updated_parameters_to_module(self, names: Iterable[str]) -> None:
        # params 用来读取每个目标参数当前所在设备和 dtype。
        params = self.named_parameters()
        # selected 固定本次需要回灌的参数顺序。
        selected = tuple(names)
        if not selected:
            return

        # 全部回载目标必须位于同一设备；先校验再 cast/copy，避免混合设备错误留下部分已更新参数。
        target_device = params[selected[0]].device
        if any(params[name].device != target_device for name in selected[1:]):
            raise RuntimeError("Resident parameters in one optimizer reload must use the same device")

        with torch.no_grad():
            # CUDA 路径使用 reload_staging_bucket_storages 作为真正同 dtype 的 H2D 源。
            if target_device.type == "cuda":
                self.load_updated_parameters_to_cuda_buckets(selected)
                return

            # CPU 测试路径直接复制；生产 CUDA 路径不会走这里。
            sources = [self.parameter_store.tensor(name) for name in selected]
            targets = [params[name] for name in selected]
            torch._foreach_copy_(targets, sources, non_blocking=True)

    def load_updated_parameters_to_cuda_buckets(self, selected: tuple[str, ...]) -> None:
        # 每个 selected 参数所在 bucket 都整 bucket 回灌，避免逐参数 H2D。
        for bucket_index in self.parameter_store.bucket_indices_for_names(selected):
            # bucket_names 是该 resident optimizer 可见的完整 bucket 参数顺序。
            bucket_names = self.parameter_store.bucket_names(bucket_index)

            # sources 是 CPU fp32 master view，仍然负责保存优化器更新后的主参数。
            sources = [self.parameter_store.tensor(name) for name in bucket_names]

            # staging_views 是 CPU pinned bf16/fp16 view，dtype 与 GPU resident 参数一致。
            staging_views = [self.reload_staging_buffers[name] for name in bucket_names]

            # CPU fp32 master -> CPU bf16/fp16 staging；这里只做 dtype cast，不跨 PCIe。
            torch._foreach_copy_(staging_views, sources)

            # staging_storage 是整 bucket typed storage；view(uint8) 后才能拷到 GPU uint8 bucket。
            staging_storage = self.reload_staging_bucket_storages[bucket_index]
            staging_bytes = staging_storage.view(torch.uint8)

            # target_storage 是 load_to_model 时绑定到模型参数的 GPU uint8 bucket storage。
            target_storage = self.parameter_store.materialized_bucket_storage(bucket_index)
            if target_storage.dtype != torch.uint8:
                raise RuntimeError(f"Resident target bucket storage must be uint8: bucket={bucket_index}")
            if staging_bytes.numel() != target_storage.numel():
                raise RuntimeError(
                    f"Resident reload bucket byte size mismatch: "
                    f"bucket={bucket_index} staging={staging_bytes.numel()} target={target_storage.numel()}"
                )

            # CPU pinned staging bucket -> GPU resident bucket；这是本轮更新后真正的整段 H2D。
            target_storage.copy_(staging_bytes, non_blocking=True)


def history_only_batch_has_no_visual_dependency(model, batch) -> bool:
    from guipilot.model_training_mode import HISTORY_ONLY
    if getattr(getattr(model, "config", None), "training_mode", None) != HISTORY_ONLY:
        return False
    if any(int(value) > 0 for name in ("continuous_safe_commit_history_lengths",
            "continuous_prefix_history_lengths") for value in (getattr(batch, name, ()) or ())):
        return False
    clips = getattr(batch, "history_clips", None)
    return clips is None or clips.numel() == 0


def finalize_qwen_resident_window(
        *, model, resident_optimizer, profiler, apply_resident_optimizer: bool,
        accumulation_supervised_tokens: int, before_resident_optimizer_step=None,
        no_visual_dependency: bool = False,
) -> dict[str, Any]:
    """Finish existing gradients without requiring a current prediction forward."""
    resident_update_params = 0
    # optimizer_step_applied 表示本 step 是否真的执行了 D2H、CPU AdamW 和 H2D reload。
    optimizer_step_applied = False
    gradient_probe_metrics: dict[str, Any] | None = None
    resident_gradient_max_abs = None
    # 非窗口末步不扫描全部常驻参数梯度；此前 micro-batch 只负责继续累积。
    if apply_resident_optimizer:
        workspace = getattr(resident_optimizer, "workspace", None)
        if workspace is not None:
            workspace.queue.drain()
        gradient_probe = make_gradient_probe(
            model, enabled=bool(profiler.enabled and before_resident_optimizer_step is not None),
            gradient_present=lambda parameter: resident_optimizer_has_gradient(resident_optimizer, parameter),
        )
        gradient_before = None if gradient_probe is None else gradient_probe.capture()
        # 历史 Prefix VJP 必须在同一参数版本下、且在 finite-check/optimizer.step 之前并入 .grad。
        if before_resident_optimizer_step is not None and not no_visual_dependency:
            with profiler.stage("train_step.prefix_vjp"):
                before_resident_optimizer_step()
        if workspace is not None:
            workspace.queue.drain()
        if gradient_probe is not None:
            gradient_probe_metrics = gradient_probe.compare(gradient_before, gradient_probe.capture())
            del gradient_before
            del gradient_probe
        # 较早 micro-batch 可能已有梯度；窗口末尾一次性收集现存梯度供校验和更新判断复用。
        resident_gradients = tuple(
            parameter.grad
            for group in resident_optimizer.param_groups
            for parameter in group["params"]
            if resident_optimizer_has_gradient(resident_optimizer, parameter)
        )
        # 存在任意累计梯度时执行一次参数更新。
        if resident_gradients:
            # 有限性校验在 GPU 上聚合完成，只在每个累积窗口末尾同步一次，避免坏梯度污染 CPU 主参数和检查点。
            with profiler.stage("train_step.resident_gradient_finite_check"):
                try:
                    gradient_max = torch.nn.utils.get_total_norm(
                        resident_gradients,
                        norm_type=float("inf"),
                        error_if_nonfinite=True,
                        foreach=True,
                    )
                    resident_gradient_max_abs = float(gradient_max.detach().cpu())
                except RuntimeError as error:
                    raise RuntimeError(
                        "Non-finite resident gradients detected before CPU AdamW update"
                    ) from error

            # resident_optimizer 阶段执行梯度 D2H、CPU AdamW 和 H2D reload。
            with profiler.stage("train_step.resident_optimizer"):
                resident_optimizer.step(
                    profiler=profiler if profiler.enabled else None,
                    # resident_gradient_finite_check 已在 D2H 前覆盖本窗口全部设备梯度。
                    gradients_prevalidated=True,
                )
                # 标记本 step 已经完成一次参数更新。
                optimizer_step_applied = True
                # CPU AdamW 摘要已经精确记录本轮实际更新元素数，避免再次遍历全部常驻参数。
                resident_update_params = int(resident_optimizer.last_update.updated_params)
                # 更新后清空 resident 模块梯度。
                if not getattr(resident_optimizer, "persistent_gradients", False):
                    resident_optimizer.zero_grad(set_to_none=True)
        else:
            # 窗口声明存在监督 token 却没有梯度，说明计算图或训练参数绑定已经断裂，不能静默跳过更新。
            if accumulation_supervised_tokens > 0 and not no_visual_dependency:
                raise RuntimeError(
                    "supervised gradient accumulation window produced no resident parameter gradients"
                )

            # 整个累积窗口确实没有监督 token 时不推进 Adam step，只清理窗口状态。
            if not getattr(resident_optimizer, "persistent_gradients", False):
                resident_optimizer.zero_grad(set_to_none=True)


    return dict(resident_update_params=resident_update_params,
        resident_optimizer_step_applied=optimizer_step_applied,
        gradient_probes=gradient_probe_metrics, resident_gradient_max_abs=resident_gradient_max_abs)


def qwen_skip_unsupervised_step(
        *, model, manager, resident_optimizer, profiler, batch_size: int,
        reset_resident_gradients: bool, apply_resident_optimizer: bool,
        gradient_accumulation_scale: int, gradient_accumulation_supervised_tokens: int,
        gradient_accumulation_weight_mass: float, before_resident_optimizer_step=None,
        window_has_trainable_loss: bool = False,
) -> _QwenTrainStepInternalResult:
    """No private pixels, decoder suffix, logits or loss graph for an empty microbatch."""
    if batch_size <= 0 or gradient_accumulation_scale <= 0:
        raise ValueError("empty-supervision metadata requires positive batch/window sizes")
    if reset_resident_gradients:
        resident_optimizer.zero_grad(set_to_none=True)
    from guipilot.model_training_mode import HISTORY_ONLY
    no_visual_dependency = bool(gradient_accumulation_supervised_tokens and not window_has_trainable_loss
        and getattr(getattr(model, "config", None), "training_mode", None) == HISTORY_ONLY)
    update = finalize_qwen_resident_window(
        model=model, resident_optimizer=resident_optimizer, profiler=profiler,
        apply_resident_optimizer=apply_resident_optimizer,
        accumulation_supervised_tokens=gradient_accumulation_supervised_tokens,
        before_resident_optimizer_step=before_resident_optimizer_step,
        no_visual_dependency=no_visual_dependency)
    with profiler.stage("train_step.manager_reset"):
        manager.reset_execution_state()
    return _QwenTrainStepInternalResult(
        loss=0.0, **update, resident_optimizer_state_tensors=optimizer_state_tensor_count(resident_optimizer),
        resident_optimizer_state_numel=optimizer_state_numel(resident_optimizer), seq_len=0,
        batch_size=batch_size, loss_skipped=True, gradient_accumulation_scale=gradient_accumulation_scale,
        supervised_token_count=0, gradient_accumulation_supervised_tokens=gradient_accumulation_supervised_tokens,
        unweighted_loss=0.0, supervised_weight_mass=0.0,
        gradient_accumulation_weight_mass=gradient_accumulation_weight_mass,
        history_only_no_visual_dependency=no_visual_dependency)


def qwen_train_step_once(
        *,
        model: GuiVLAModel,
        manager: ParameterBucketResidentManager,
        schedule: TrainingScheduleConfig,
        checkpoint_recompute_layers: int,
        device: torch.device,
        batch: GuiTextPairBatch,
        resident_optimizer: CpuResidentOptimizer,
        all_layer_types: Sequence[str],
        profiler: _TrainStepProfiler,
        cache_params: QwenContinuousCache | None = None,
        reset_resident_gradients: bool = True,
        apply_resident_optimizer: bool = True,
        gradient_accumulation_scale: int = 1,
        gradient_accumulation_supervised_tokens: int = 0,
        gradient_accumulation_weight_mass: float | None = None,
        prefix_boundary: QwenPrefixBoundary | None = None,
        prefix_cotangent_accumulator: QwenPrefixCotangentAccumulator | None = None,
        before_resident_optimizer_step: Callable[[], None] | None = None,
        streaming_context: Any | None = None,
) -> _QwenTrainStepInternalResult:
    # ------------------------------- 校验 Step 与梯度累积状态 -------------------------------

    # anomaly_enabled 用环境变量临时打开 autograd 异常定位。
    anomaly_enabled = os.environ.get("GUIPILOT_TRAIN_ANOMALY") == "1"
    # 打开 anomaly 后 PyTorch 会在 backward 出错时保留更详细的图信息。
    if anomaly_enabled:
        torch.autograd.set_detect_anomaly(True, check_nan=False)
    # resident optimizer 是生产训练必需项，不能用 None 表示冻结 resident 参数。
    if resident_optimizer is None:
        raise RuntimeError("resident optimizer is required for production Qwen training")
    # 梯度累积窗口第一步才清空上一轮残留梯度；窗口内后续 micro-batch 保留已累积梯度。
    if reset_resident_gradients:
        resident_optimizer.zero_grad(set_to_none=True)
    # accumulation_scale 必须为正，用于描述当前梯度累积窗口的 micro-batch 数。
    accumulation_scale = int(gradient_accumulation_scale)
    if accumulation_scale <= 0:
        raise ValueError("gradient_accumulation_scale must be positive")
    # accumulation_supervised_tokens 决定变长 micro-batch 的精确 token 权重。
    accumulation_supervised_tokens = int(gradient_accumulation_supervised_tokens)
    if accumulation_supervised_tokens < 0:
        raise ValueError("gradient_accumulation_supervised_tokens cannot be negative")

    # ------------------------------- 在 CPU 校验监督 Label -------------------------------

    # 在 CPU batch 上统计并校验监督标签，避免主干前向结束后为 count/min/max 连续同步 CUDA。
    batch_labels = batch.labels
    if batch_labels.ndim != 2:
        raise ValueError("batch labels must have shape [batch, sequence]")
    shifted_batch_labels = batch_labels[:, 1:]
    supervised_batch_labels = shifted_batch_labels[shifted_batch_labels != IGNORE_INDEX]
    supervised_token_count = int(supervised_batch_labels.numel())
    batch_loss_weights = getattr(batch, "loss_weights", None)
    supervised_weight_mass = float(supervised_token_count)
    if batch_loss_weights is not None:
        if (batch_loss_weights.shape != batch_labels.shape or not batch_loss_weights.is_floating_point()
                or batch_loss_weights.requires_grad or batch_loss_weights.device.type != "cpu"):
            raise ValueError("batch loss weights must be fixed CPU floating values matching labels")
        if (not bool(torch.isfinite(batch_loss_weights).all())
                or bool((batch_loss_weights[batch_labels == IGNORE_INDEX] != 0).any())):
            raise ValueError("ignored/padded labels must have zero loss weight; all weights must be finite")
        active_weights = batch_loss_weights[:, 1:][shifted_batch_labels != IGNORE_INDEX]
        if active_weights.numel() and bool((active_weights <= 0).any()):
            raise ValueError("supervised labels require positive loss weights")
        supervised_weight_mass = float(active_weights.sum(dtype=torch.float64).item())
        if gradient_accumulation_weight_mass is None:
            raise ValueError("weighted batches require the complete accumulation-window weight mass")
    negative_rows = None
    branches = getattr(batch, "suppress_think_rows", ())
    if branches:
        if len(branches) != batch_labels.shape[0] or any(type(x) is not bool for x in branches):
            raise ValueError("invalid branch metadata")
        # Indices are in the compact, causal-shifted supervised matrix,
        # not the full padded suffix. The first label must be a real action.
        from guipilot.window_actions import is_action_head
        offsets = (shifted_batch_labels != IGNORE_INDEX).sum(dim=1).cumsum(0)
        rows = []
        for i, direct in enumerate(branches):
            if direct:
                pos = batch.context_lengths[i]
                if (not 0 < pos < batch.labels.shape[1] or not is_action_head(int(batch.labels[i, pos]))
                        or bool((batch.labels[i, :pos] != IGNORE_INDEX).any())):
                    raise ValueError("direct branch requires a supervised first action")
                rows.append(int(offsets[i-1]) if i else 0)
        if rows:
            negative_rows = torch.tensor(rows, dtype=torch.long, device=device)
            supervised_weight_mass += len(rows)
    accumulation_weight_mass = (float(accumulation_supervised_tokens) if gradient_accumulation_weight_mass is None
                                else float(gradient_accumulation_weight_mass))
    if not math.isfinite(accumulation_weight_mass) or accumulation_weight_mass < 0:
        raise ValueError("gradient accumulation weight mass must be finite and nonnegative")
    if (batch_loss_weights is not None or gradient_accumulation_weight_mass is not None) and supervised_weight_mass > accumulation_weight_mass and not math.isclose(
            supervised_weight_mass, accumulation_weight_mass, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("batch loss weight mass exceeds the accumulation window")
    if supervised_token_count > 0:
        vocab_size = int(model.qwen.lm_head.weight.shape[0])
        min_label = int(supervised_batch_labels.amin().item())
        max_label = int(supervised_batch_labels.amax().item())
        if min_label < 0 or max_label >= vocab_size:
            raise RuntimeError(
                f"Supervised label outside lm_head vocab: min={min_label} max={max_label} vocab={vocab_size}"
            )

    # ------------------------------- 搬运当前 Token Batch -------------------------------

    # text_model 是 Qwen 语言主干。
    text_model = model.qwen.model.language_model
    # batch_to_device 阶段只处理训练必需的一维/二维 token 张量。
    with profiler.stage("train_step.batch_to_device"):
        # input_ids 形状为 [B, T]。
        input_ids = cast(torch.LongTensor, batch.input_ids.to(device=device))
        # labels 形状为 [B, T]，非监督位置为 IGNORE_INDEX。
        labels = batch_labels.to(device=device)
        # attention_mask 形状为 [B, T]。
        attention_mask = batch.attention_mask.to(device=device)
    # batch_size 从真实输入重新读取，避免调用方参数与 batch 不一致。
    batch_size = int(input_ids.shape[0])
    # seq_len 是本次 suffix/训练序列长度 T。
    seq_len = int(input_ids.shape[1])

    # ------------------------------- 融合多模态输入并生成位置编码 -------------------------------

    # cache_position_offset 是当前 suffix 之前已经提交的逻辑 token 数。
    cache_position_offset = 0 if cache_params is None else int(cache_params.get_seq_length())
    # prepare_inputs_embeds 阶段把 token、当前图像和历史视觉压缩合成 Qwen 输入 embedding。
    with profiler.stage("train_step.prepare_inputs_embeds"):
        # hidden_states 形状为 [B, T, hidden]；position_ids 是 Qwen 位置编码输入。
        hidden_states, position_ids = prepare_qwen_training_inputs(
            model,
            batch,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device=device,
            cache_params=cache_params,
            position_offset=cache_position_offset,
        )
    idle_cache_trims: dict[str, Any] = {}
    with profiler.stage("train_step.release_idle_after_visual_inputs"):
        idle_cache_trims.update({f"visual_idle_trim_{key}": value
                                for key, value in release_idle_training_phase_cache(device).items()})
    # position_embeddings 阶段生成每层复用的 RoPE 嵌入。
    with profiler.stage("train_step.position_embeddings"):
        # text_position_ids 形状为 [B, T]，rope_position_ids 是 Qwen MRoPE 需要的位置张量。
        text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
            position_ids=position_ids,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            position_offset=cache_position_offset,
        )
        # position_embeddings=(cos, sin)，两个张量形状均为 [B, T, D_rope]，device/dtype 与 hidden_states 一致。
        position_embeddings = qwen_rotary_position_embeddings(text_model, hidden_states, rope_position_ids)

    # ------------------------------- 构造主干 Checkpoint Segment -------------------------------

    # all_layer_types 由 runtime 初始化阶段缓存，训练热路径不再重复读取层配置。
    all_layer_types = tuple(str(layer_type) for layer_type in all_layer_types)
    # checkpoint 段宽始终等于 R，与逐层冻结参数空间采用同一分组。
    checkpoint_segment_layers = checkpoint_recompute_layers
    # backbone_segments 覆盖完整 Qwen 文本主干；base 参数冻结，LoRA 参数通过 autograd 训练。
    backbone_segments = layer_span_chunks(
        start=0,
        end_exclusive=schedule.num_layers,
        chunk_size=checkpoint_segment_layers,
        layer_types=all_layer_types,
    )
    # training_cache_params 是只读 committed prefix cache 包装器。
    training_cache_params = (
        streaming_context if streaming_context is not None
        else read_only_qwen_training_cache(cache_params, prefix_boundary=prefix_boundary)
    )

    # ------------------------------- 执行冻结主干与 LoRA 前向 -------------------------------

    # backbone_forward 阶段运行完整冻结主干，并让 LoRA/非主干保留梯度路径。
    with profiler.stage("train_step.backbone_forward"):
        # hidden_states 形状保持 [B, T, hidden]，主干 base 不更新但参与反向传播。
        if streaming_context is not None:
            hidden_states = streaming_context.run_backbone(
                hidden_states, attention_mask=attention_mask,
                text_position_ids=text_position_ids, position_embeddings=position_embeddings,
            )
        else:
            hidden_states = run_qwen_checkpointed_chunks(
                manager=manager, text_model=text_model, hidden_states=hidden_states,
                segments=backbone_segments, attention_mask=attention_mask,
                text_position_ids=text_position_ids, position_embeddings=position_embeddings,
                cache_params=training_cache_params, profiler=profiler,
                profile_scope="train_step.backbone",
            )

    # ------------------------------- 只在监督 Token 上计算 Loss -------------------------------

    # has_supervised_labels 表示至少有一个 token 参与 loss。
    has_supervised_labels = supervised_token_count > 0
    # loss_forward 阶段只在监督 token 上计算 causal LM loss。
    with profiler.stage("train_step.loss_forward"):
        # 有监督标签才需要 norm + lm_head。
        if has_supervised_labels:
            # text_model.norm 输入输出都是 [B, T, hidden]。
            if getattr(model, "phase_workspace", None) is not None:
                hidden_states = torch.func.functional_call(
                    text_model.norm, {"weight": text_model.norm.weight.to(device=device, dtype=hidden_states.dtype)},
                    (hidden_states,))
            else:
                hidden_states = qwen_final_norm(text_model, hidden_states)
            # fused CE 只抽取 labels 有效的位置，避免构造完整 [B, T, vocab] logits。
            loss_kwargs = dict(require_fused=device.type == "cuda",
                               prevalidated_supervised_token_count=supervised_token_count)
            if negative_rows is not None:
                loss_kwargs["negative_rows"] = negative_rows
            if batch_loss_weights is None and output_head_training_kind(model) != "native_frozen":
                loss = masked_causal_lm_loss_from_hidden(hidden_states, model.qwen.lm_head, labels, **loss_kwargs)
                unweighted_loss_tensor = loss.detach()
            else:
                loss, unweighted_loss_tensor = masked_causal_lm_loss_from_hidden(
                    hidden_states, model.qwen.lm_head, labels, **loss_kwargs,
                    token_weights=None if batch_loss_weights is None else batch_loss_weights.to(device=device),
                    return_unweighted_loss=True,
                )
        else:
            # 没有监督 token 时返回零 loss，并跳过 backward。
            loss = hidden_states.new_zeros(())
            unweighted_loss_tensor = loss

    # loss_to_cpu 只同步一次：既用于更新前的有限性校验，也直接复用为 metrics 标量。
    with profiler.stage("train_step.loss_to_cpu"):
        if has_supervised_labels and (batch_loss_weights is not None or output_head_training_kind(model) == "native_frozen"):
            loss_value, unweighted_loss_value = map(float, torch.stack(
                (loss.detach(), unweighted_loss_tensor.detach())).cpu().tolist())
        else:
            loss_value = float(loss.detach().cpu()) if has_supervised_labels else 0.0
            unweighted_loss_value = loss_value
    if not (-float("inf") < loss_value < float("inf")):
        raise RuntimeError(f"Non-finite Qwen training loss: {loss_value}")

    # ------------------------------- 按 Token 权重执行反向传播 -------------------------------

    # 有监督 token 时才执行 backward 和优化器更新。
    no_visual_dependency = history_only_batch_has_no_visual_dependency(model, batch)
    if has_supervised_labels and not no_visual_dependency:
        with profiler.stage("train_step.release_idle_before_suffix_backward"):
            idle_cache_trims.update({f"backward_idle_trim_{key}": value
                                    for key, value in release_idle_training_phase_cache(device).items()})
        # backward 阶段从 loss 回传到训练窗口参数和可训练视觉模块。
        with profiler.stage("train_step.backward"):
            # 当前 loss 是本批监督 token 均值；乘以 token 占比后，多批累计严格等价于全窗口 token 均值。
            if accumulation_supervised_tokens <= 0 or accumulation_weight_mass <= 0:
                raise RuntimeError("supervised batch requires positive accumulation token count and weight mass")

            backward_loss = loss * (
                supervised_weight_mass / accumulation_weight_mass
            )
            backward_loss.backward()
            # backward 已完成，立即解除缩放 loss 对 autograd 图的引用。
            del backward_loss

            if prefix_boundary is not None:
                if prefix_cotangent_accumulator is None:
                    raise RuntimeError(
                        "a differentiable prefix boundary requires a cotangent accumulator"
                    )
                # backward_loss 已包含窗口 token 归一化；这里只复制 leaf.grad，绝不能再次除以累积步数。
                prefix_cotangent_accumulator.capture_leaf_grads(prefix_boundary)

    # anomaly 模式只在当前 step 开启，无论本批是否执行 backward 都在这里恢复。
    if anomaly_enabled:
        torch.autograd.set_detect_anomaly(False)

    # ------------------------------- 提前释放前向与反向激活 -------------------------------

    # backward 后立刻释放激活图和大张量引用，避免 CPU AdamW 执行期间继续占用整步激活显存。
    with profiler.stage("train_step.release_activations"):
        del loss
        del unweighted_loss_tensor
        del hidden_states
        del position_embeddings
        del position_ids
        del rope_position_ids
        del text_position_ids
        del input_ids
        del labels
        del attention_mask

    # ------------------------------- 在累积窗口末尾更新 Resident 参数 -------------------------------

    # resident_update_params 统计视觉/非主干模块更新参数数。
    update = finalize_qwen_resident_window(
        model=model, resident_optimizer=resident_optimizer, profiler=profiler,
        apply_resident_optimizer=apply_resident_optimizer,
        accumulation_supervised_tokens=accumulation_supervised_tokens,
        before_resident_optimizer_step=before_resident_optimizer_step,
        no_visual_dependency=no_visual_dependency)

    # ------------------------------- 归还本 Step 参数 Slot 并返回指标 -------------------------------

    # 当前 Step 完成后只归还全局 Bucket Slot；永久 Module Hook 与固定 Ring 保持到 Runtime close。
    with profiler.stage("train_step.manager_reset"):
        manager.reset_execution_state()

    # 返回本 step 的 loss、更新统计和 batch 形状；Profile 由调用方持有的同一对象统一输出。
    return _QwenTrainStepInternalResult(
        loss=loss_value,
        **update,
        resident_optimizer_state_tensors=optimizer_state_tensor_count(resident_optimizer),
        resident_optimizer_state_numel=optimizer_state_numel(resident_optimizer),
        seq_len=seq_len,
        batch_size=batch_size,
        loss_skipped=not has_supervised_labels,
        gradient_accumulation_scale=accumulation_scale,
        supervised_token_count=supervised_token_count,
        gradient_accumulation_supervised_tokens=accumulation_supervised_tokens,
        idle_cache_trims=idle_cache_trims,
        unweighted_loss=unweighted_loss_value,
        supervised_weight_mass=supervised_weight_mass,
        gradient_accumulation_weight_mass=accumulation_weight_mass,
        history_only_no_visual_dependency=no_visual_dependency,
    )


def prepare_qwen_training_inputs(
        model: GuiVLAModel,
        batch: GuiTextPairBatch,
        *,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        device: torch.device,
        cache_params: QwenContinuousCache | QwenReadOnlyTrainingCache | None,
        position_offset: int,
) -> tuple[torch.Tensor, torch.LongTensor | None]:
    # ------------------------------- 准备 Openpilot 历史视觉 -------------------------------

    # 没有历史视觉压缩时，clip 和对应源 step 序号都为空。
    if batch.history_clips is None:
        history_clips = None

        frame_indices = None

    else:
        # Keep authoritative pixels on CPU. The history encoder uploads only
        # its current checkpoint chunk, not the entire M-frame allocation.
        history_clips = batch.history_clips

        # frame_indices 形状为 [B, M]，每个有效 slot 保存累计窗口末 turn 的录制 source_step。
        frame_indices = (
            None
            if batch.frame_indices is None
            else cast(torch.LongTensor, batch.frame_indices.to(device=device))
        )

    # ------------------------------- 解析模型输入精度 -------------------------------

    # embedding_weight 用来确定 Qwen 输入 embedding 的目标浮点 dtype。
    embedding_weight = model.qwen.get_input_embeddings().weight

    # embedding_dtype 通常是 bf16/fp16；非浮点 embedding 权重使用 fp32 视觉输入。
    embedding_dtype = (
        embedding_weight.dtype
        if torch.is_floating_point(embedding_weight)
        else torch.float32
    )

    # ------------------------------- 准备 Qwen 原生视觉输入 -------------------------------

    # pixel_values 形状为 [sum_i(T_i*H_i*W_i), C*T_patch*P_h*P_w]，第一维拼接本批所有图像的 Patch 行。
    # 静态图像的 T_i=1；当前 Qwen3.6 配置 C=3、T_patch=2、P_h=P_w=16，因此每行宽度为 1536。
    # None 表示本批没有 Qwen 原生图像输入。
    pixel_values = (
        None
        if batch.pixel_values is None
        else batch.pixel_values.to(device=device, dtype=embedding_dtype)
    )

    # pixel_values_videos 形状同样为 [sum_i(T_i*H_i*W_i), C*T_patch*P_h*P_w]。
    # 视频时间网格 T_i 已与 H_i、W_i 一起折叠到第一维；当前 Qwen3.6 配置下每行宽度同为 1536。
    # None 表示本批没有 Qwen 原生视频输入。
    pixel_values_videos = (
        None
        if batch.pixel_values_videos is None
        else batch.pixel_values_videos.to(device=device, dtype=embedding_dtype)
    )

    # mm_token_type_ids 形状为 [B, T]，标记文本与原生视觉 Token 类型。
    mm_token_type_ids = (
        None
        if batch.mm_token_type_ids is None
        else cast(torch.IntTensor, batch.mm_token_type_ids.to(device=device))
    )

    # ------------------------------- 构造统一多模态 Embedding -------------------------------

    # 调用统一输入构造器，输出 hidden_states [B, T, hidden] 和 position_ids。
    return prepare_gui_vla_inputs_embeds(
        # model 提供文本 Embedding、Qwen 原生视觉塔和 Openpilot 历史视觉模块。
        model,

        # 当前实际执行的 Token 与 Padding Mask，形状均为 [B, T]。
        input_ids=input_ids,
        attention_mask=attention_mask,

        # cache_params 和显式 position_offset 共同定义全局位置，避免共享 rope_deltas 串样本。
        past_key_values=cache_params,
        position_offset=position_offset,

        # Openpilot 历史视觉输入，slot 维度 M 与 frame_indices 一一对应。
        history_clips=history_clips,
        frame_indices=frame_indices,
        **({'history_memory_mask':batch.history_memory_mask.to(device=device)}
           if getattr(batch,'history_memory_mask',None) is not None else {}),
        **({'vision_sources':batch.vision_sources} if getattr(batch, 'vision_sources', ()) else {}),

        # Qwen 当前原生图像/视频特征已经搬到训练设备并转换为模型输入精度。
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,

        # grid_thw 是小型 CPU 元数据；视觉塔只在 Cache Miss 时搬到计算设备。
        image_grid_thw=batch.image_grid_thw,
        video_grid_thw=batch.video_grid_thw,

        # 多模态 Token 类型 ID 与 input_ids 使用相同的 [B, T] 坐标。
        mm_token_type_ids=mm_token_type_ids,
    )


def recompute_qwen_prefix_transition(
        *,
        model: GuiVLAModel,
        manager: ParameterBucketResidentManager,
        schedule: TrainingScheduleConfig,
        checkpoint_recompute_layers: int,
        device: torch.device,
        layer_types: Sequence[str],
        transition: QwenPrefixReplayTransition,
        base_boundary: QwenPrefixBoundary | None,
        profiler: _TrainStepProfiler | None = None,
) -> QwenPrefixBoundary:
    """Recompute one recorded prefix transition for a deferred cache VJP."""

    batch = transition.batch
    input_ids = cast(torch.LongTensor, batch.input_ids.to(device=device))
    attention_mask = batch.attention_mask.to(device=device)
    if int(input_ids.shape[0]) != 1:
        raise ValueError("prefix VJP transition recompute requires batch size 1")
    position_offset = 0 if base_boundary is None else int(base_boundary.identity.token_count)
    functional_cache = _QwenDifferentiableTransitionCache(
        layer_types=layer_types,
        output_identity=transition.output_identity,
        base_boundary=base_boundary,
    )
    # Prefix transitions contain historical memory but never the current
    # native image.  Checkpoint the whole embedding/vision preparation so the
    # from-scratch history encoder is recomputed during VJP instead of keeping
    # every visual activation live alongside the decoder replay.
    input_checkpoint_anchor = torch.zeros(
        (),
        dtype=model.qwen.get_input_embeddings().weight.dtype,
        device=device,
        requires_grad=True,
    )

    def prepare_checkpointed_inputs(anchor: torch.Tensor) -> torch.Tensor:
        prepared_hidden, prepared_position_ids = prepare_qwen_training_inputs(
            model,
            batch,
            input_ids=input_ids,
            attention_mask=attention_mask,
            device=device,
            cache_params=cast(Any, functional_cache),
            position_offset=position_offset,
        )
        if prepared_position_ids is not None:
            raise RuntimeError(
                "prefix VJP replay unexpectedly contains native-image position IDs"
            )
        return prepared_hidden + anchor.to(dtype=prepared_hidden.dtype) * 0

    hidden_states = checkpoint(
        prepare_checkpointed_inputs,
        input_checkpoint_anchor,
        use_reentrant=True,
    )
    position_ids = None
    text_position_ids, rope_position_ids = split_qwen_text_and_rope_position_ids(
        position_ids=position_ids,
        batch_size=1,
        seq_len=int(input_ids.shape[1]),
        device=device,
        position_offset=position_offset,
    )
    text_model = model.qwen.model.language_model
    position_embeddings = qwen_rotary_position_embeddings(
        text_model,
        hidden_states,
        rope_position_ids,
    )
    resolved_layer_types = tuple(str(value) for value in layer_types)
    segments = layer_span_chunks(
        start=0,
        end_exclusive=schedule.num_layers,
        chunk_size=checkpoint_recompute_layers,
        layer_types=resolved_layer_types,
    )
    boundary = run_qwen_checkpointed_prefix_transition(
        manager=manager,
        text_model=text_model,
        hidden_states=hidden_states,
        segments=segments,
        layer_types=resolved_layer_types,
        attention_mask=attention_mask,
        text_position_ids=text_position_ids,
        position_embeddings=position_embeddings,
        output_identity=transition.output_identity,
        base_boundary=base_boundary,
        profiler=profiler,
    )
    for name, tensor in boundary.tensors:
        if name.endswith((".full_key", ".full_value")):
            if int(tensor.shape[0]) != int(transition.output_identity.token_count):
                raise RuntimeError(
                    f"recomputed prefix KV length mismatch for {name}: "
                    f"actual={tensor.shape[0]} expected={transition.output_identity.token_count}"
                )
    return boundary


def module_has_meta_parameters(module: torch.nn.Module) -> bool:
    # 只要存在 meta 参数，就说明模块还没有真实分配存储。
    return any(parameter.is_meta for parameter in module.parameters())


def cycler_batch_for_training_step(
        cycler: SessionTrainingBatchCycler,
        *,
        reusable_prefix_state: _QwenReusableContinuousPrefixState | None,
) -> tuple[GuiTextPairBatch, _QwenReusableContinuousPrefixState | None]:
    # ------------------------------- 无可复用 Cache 的完整 Batch 路径 -------------------------------

    # 没有 reusable prefix token 时直接按普通 step 构造 batch。

    # state=None 表示尚未 replay 任何 prefix；context_token_count<=0 表示 state 不包含可省略 token。
    if reusable_prefix_state is None or int(reusable_prefix_state.committed_state.context_token_count) <= 0:
        # batch_for_step 会按生产 batch 计划构造完整输入，并在成功后自行推进 cycler cursor。
        return cycler.batch_for_step(), None

    # ------------------------------- 预览下一批并构造增量候选 Batch -------------------------------

    # 先预览同段样本下标，避免失败后再次调用 batch_for_step 导致 cursor 跳过样本。

    # raw_cursor 是尚未提交的生产游标；sample_indices 是 compact/session 同段内下一批真实样本下标。
    raw_cursor, sample_indices = cycler.next_batch_indices()

    # 先按 reusable history_count 跳过已经在 base_state 中的历史视觉 slot。

    # candidate 只加载 committed prefix 之后的 token/history delta，减少重复 token 展开和历史图片解码。
    candidate = cycler.build_batch_for_indices(
        # sample_indices 固定本次预览的样本，后续回退重建仍必须使用同一组下标。
        sample_indices,

        # loaded_history_start 表示前多少个视觉 history slot 已存在于 reusable state。
        loaded_history_start=int(reusable_prefix_state.history_count),

        # loaded_prefix_token_count 表示前多少个 context token 已存在于 reusable state。
        loaded_prefix_token_count=int(reusable_prefix_state.committed_state.context_token_count),
    )

    # ------------------------------- 校验候选 Batch 与 Reusable State -------------------------------

    # 如果 state 可复用，candidate 可以直接进入 continuous cache prepare。

    # usable 校验覆盖 segment、prefix token 数、history slot 数和 batch metadata，防止旧 state 与新样本错配。
    usable_prefix_state = usable_reusable_prefix_state(reusable_prefix_state, candidate)
    candidate_fits_working_pool = (
        usable_prefix_state is not None
        and int(candidate.input_ids.shape[1]) <= int(cycler.max_continuous_suffix_tokens)
    )
    if usable_prefix_state is not None and candidate_fits_working_pool:
        # candidate 已成功构造且 cache metadata 匹配，此时才原子提交预览游标。
        cycler.commit_batch_indices(raw_cursor, sample_indices)

        # 返回仅包含 prefix delta 与当前训练 suffix 的增量 batch。
        return candidate, usable_prefix_state

    if usable_prefix_state is not None:
        # Delta 过大时保持 Runtime KV Pool 固定容量，对同一批样本改走完整 Prefix Replay。
        LOG.debug(
            "连续缓存增量超过 Working Pool 上限，回退完整 Replay | 当前：%d | 上限：%d",
            int(candidate.input_ids.shape[1]),
            int(cycler.max_continuous_suffix_tokens),
        )

    # ------------------------------- 判断 Cycler 是否已自动回退完整 Replay -------------------------------

    # cycler 在 segment/epoch 切换时会自动取消 prefix 省略；若 candidate 已是完整 replay batch，无需再次加载图片。

    # 完整 Replay 要求每行 Token 和视觉历史都没有省略；复用统一 helper，避免再次实现坐标换算。
    candidate_is_full_replay = all(
        batch_omitted_prefix_token_count(candidate, row) == 0
        for row in range(int(candidate.input_ids.shape[0]))
    ) and all(start == 0 for start in loaded_history_start_lengths(candidate))

    # segment/epoch 边界可能让 cycler 主动构造完整 batch，此时原 candidate 已满足 replay 要求。
    if candidate_is_full_replay:
        # 完整 candidate 构造成功后提交原预览游标，保证每个样本只消费一次。
        cycler.commit_batch_indices(raw_cursor, sample_indices)

        # 直接返回可避免重复展开 token、重复读取当前图像和历史帧。
        return candidate, None

    # ------------------------------- State 失配后的完整 Replay 重建 -------------------------------

    # state 不可复用时，必须重新加载完整 history；否则 prefix replay 会缺少早期 memory slots。

    # candidate 仍持有增量 token、图片 tensor 和 history clips；重建前先解除引用降低瞬时 CPU 内存峰值。
    del candidate

    # rebuilt 使用同一批 sample_indices，但不提供 loaded history/prefix 起点，因此构造完整 replay 输入。
    rebuilt = cycler.build_batch_for_indices(
        # 回退路径绝不能重新调用 next_batch_indices，否则可能选择下一批并跳过当前样本。
        sample_indices,

        # None 表示从第 0 个视觉 history slot 开始加载；prefix token 同样使用函数默认的完整路径。
        loaded_history_start=None,
    )

    # 完整重建成功后才提交之前预览的 raw_cursor；失败时生产 cursor 保持原位，可安全终止或重试。
    cycler.commit_batch_indices(raw_cursor, sample_indices)

    # 返回与当前 reusable state 无关的完整 replay batch，continuous cache prepare 会用它重建新 state。
    return rebuilt, None


def collect_resident_qwen_text_modules(model: GuiVLAModel) -> tuple[tuple[str, torch.nn.Module], ...]:
    # 返回顺序同时决定 ModuleDict 注册顺序和 resident CPU store 参数遍历顺序，不应随意调整。
    # Qwen 文本侧非主干模块是生产模型的固定组成部分，缺失时应直接暴露结构错误。
    return (
        ("qwen_input_embeddings", model.qwen.get_input_embeddings()),
        ("qwen_final_norm", model.qwen.model.language_model.norm),
        ("qwen_lm_head", model.qwen.lm_head),
    )


class _ResidentLoRAParameterBindings(torch.nn.Module):
    """Register adapter Parameters without re-registering their frozen bases."""

    def __init__(self, bindings: Sequence[Any]) -> None:
        super().__init__()
        for binding in bindings:
            encoded_name = str(binding.name).replace(".", "__")
            if encoded_name in self._parameters:
                raise RuntimeError(f"Duplicate resident LoRA binding: {binding.name}")
            self.register_parameter(encoded_name, binding.parameter)


def build_resident_trainable_modules(
        model: GuiVLAModel,
) -> torch.nn.ModuleDict:
    # ------------------------------- 注册 Qwen 文本侧 Resident 参数 -------------------------------

    # resident_modules 收集需要常驻训练设备的 Qwen 非主干模块、GUI 模块和 LoRA adapter。
    resident_modules: dict[str, torch.nn.Module] = {}

    # Qwen token embedding/final norm/lm_head 是输出 token 正确收敛所需的非主干参数。
    # 它们不在 decoder layer 轮转主干里，必须作为 resident 训练参数常驻。
    resident_modules.update(dict(collect_resident_qwen_text_modules(model)))

    # ------------------------------- 注册 GUI 与 Qwen 视觉模块 -------------------------------

    # openpilot_like 历史视觉编码器和 bridge 默认参与生产训练。
    # memory_encoder 把历史帧压缩为 memory 向量，属于 GUI VLA 自有视觉参数。
    if getattr(model, "memory_encoder", None) is not None:
        resident_modules["memory_encoder"] = model.memory_encoder

    # memory_bridge 把 openpilot_like memory 投影到 Qwen hidden token 空间，也属于必训 resident 参数。
    if getattr(model, "memory_bridge", None) is not None:
        resident_modules["memory_bridge"] = model.memory_bridge

    # qwen_visual 是原生视觉 tower；真实 Qwen-VL 模型存在时默认参与生产训练。
    resident_modules["qwen_visual"] = model.qwen.model.visual

    # Head adapters and trainable embedding rows are already reachable through
    # the direct resident modules above.  Register only the remaining decoder
    # and raw stacked-expert adapter Parameters by identity.
    directly_registered_parameter_ids = {
        id(parameter)
        for module in resident_modules.values()
        for parameter in module.parameters()
    }
    remaining_lora_bindings = tuple(
        binding
        for binding in iter_lora_parameter_bindings(model)
        if id(binding.parameter) not in directly_registered_parameter_ids
    )
    if remaining_lora_bindings:
        resident_modules["qwen_lora_parameters"] = _ResidentLoRAParameterBindings(
            remaining_lora_bindings
        )

    # 至少需要一个模块，否则配置无效。
    if not resident_modules:
        raise ValueError("At least one resident trainable module must be available")

    # ModuleDict 方便整体 to(device/dtype) 和 state_dict。
    # 后续 resident optimizer 通过参数名映射，把这些参数对齐到已有 CPU master store。
    return torch.nn.ModuleDict(resident_modules)


def resident_module_parameter_store_name(module_parameter_name: str) -> str:
    # ------------------------------- 还原 Qwen 文本模块路径 -------------------------------

    # qwen_input_embeddings 是 build_resident_trainable_modules 中给 embedding 取的 resident key。
    if module_parameter_name.startswith("qwen_input_embeddings."):
        return "qwen.model.language_model.embed_tokens." + module_parameter_name.removeprefix(
            "qwen_input_embeddings.")

    # qwen_final_norm 对应完整模型中的 qwen.model.language_model.norm。
    if module_parameter_name.startswith("qwen_final_norm."):
        return "qwen.model.language_model.norm." + module_parameter_name.removeprefix("qwen_final_norm.")

    # qwen_lm_head 对应完整模型中的 qwen.lm_head。
    if module_parameter_name.startswith("qwen_lm_head."):
        return "qwen.lm_head." + module_parameter_name.removeprefix("qwen_lm_head.")

    # ------------------------------- 还原 Qwen 视觉与 LoRA 路径 -------------------------------

    # qwen_visual 对应完整模型中的 qwen.model.visual。
    if module_parameter_name.startswith("qwen_visual."):
        return "qwen.model.visual." + module_parameter_name.removeprefix("qwen_visual.")

    # qwen_text_lora 的内层 key 把原模块路径中的点替换成双下划线；这里恢复为完整模型参数名。
    if module_parameter_name.startswith("qwen_text_lora."):
        # encoded_lora_name 形如 qwen__model__...__q_proj.lora_a。
        encoded_lora_name = module_parameter_name.removeprefix("qwen_text_lora.")

        # encoded_module_name 是双下划线编码的原模块路径，parameter_leaf 是 lora_a 或 lora_b。
        encoded_module_name, parameter_leaf = encoded_lora_name.rsplit(".", 1)

        # 双下划线恢复为模型参数路径中的点号，得到 CPU master store 使用的完整名称。
        return f"{encoded_module_name.replace('__', '.')}.{parameter_leaf}"

    if module_parameter_name.startswith("qwen_lora_parameters."):
        encoded_name = module_parameter_name.removeprefix("qwen_lora_parameters.")
        return encoded_name.replace("__", ".")

    # memory_encoder/memory_bridge 等 GUI 自有模块在 ModuleDict 和完整模型中使用同一参数名前缀。
    return module_parameter_name


def prepare_resident_training(
        model: GuiVLAModel,
        *,
        device: torch.device,
        dtype: torch.dtype,
        learning_rate: float,
        resident_parameter_store: CpuMasterParameterStore,
        resident_gradient_arena: Any | None = None,
        host_parameters: bool = False,
) -> tuple[torch.nn.ModuleDict, CpuResidentOptimizer]:
    """校验常驻参数已加载，并构造共享 CPU master store 的训练模块集合与 optimizer。"""

    # ------------------------------- 确认 Resident 参数已经 Materialize -------------------------------

    # resident_qwen_text_modules 保存 Qwen 文本侧需要常驻训练的 embedding/final norm/lm_head。
    resident_qwen_text_modules = collect_resident_qwen_text_modules(model)

    # Qwen 文本 resident 模块是必训集合，任一模块仍在 meta 上都说明参数加载未完成。
    for module_name, module in resident_qwen_text_modules:
        # meta 参数说明 resident parameter store 没有正确写入该模块。
        if module_has_meta_parameters(module):
            # 不能为 meta 参数构造 CPU master 或优化器。
            raise RuntimeError(
                f"Qwen resident text module must be materialized before training: {module_name}"
            )

    # openpilot_like 视觉模块属于常驻非主干训练集合，必须已经 materialize。
    if (
            (getattr(model, "memory_encoder", None) is not None and module_has_meta_parameters(model.memory_encoder))
            or (getattr(model, "memory_bridge", None) is not None and module_has_meta_parameters(model.memory_bridge))
    ):
        raise RuntimeError("GUI visual modules must be materialized before resident training")

    # qwen_visual 是 Qwen 原生视觉 tower，属于必训非主干集合，必须已经 materialize。
    qwen_visual = model.qwen.model.visual

    if module_has_meta_parameters(qwen_visual):
        raise RuntimeError("Qwen native visual module must be materialized before resident training")

    # Every adapter kind, including raw 3D expert Parameters, must be resident.
    for binding in iter_lora_parameter_bindings(model):
        if binding.parameter.is_meta:
            raise RuntimeError(
                f"Qwen LoRA parameter must be materialized before training: {binding.name}"
            )

    # ------------------------------- 构造 Resident 训练模块集合 -------------------------------

    # 构造需要 resident 训练的模块集合。
    # resident_trainable_modules (ModuleDict)
    # ├── qwen_input_embeddings
    # ├── qwen_final_norm
    # ├── qwen_lm_head
    # ├── qwen_text_lora
    # │   ├── qwen__...__self_attn__<q/k/v_proj>
    # │   │   └── lora_a / lora_b
    # │   └── qwen__...__linear_attn__in_proj_qkv
    # │       └── lora_a / lora_b
    # ├── memory_encoder
    # ├── memory_bridge
    # └── qwen_visual
    resident_trainable_modules = build_resident_trainable_modules(model)

    # resident loader 已按目标设备 materialize 全部参数；这里统一确认 ModuleDict 的 device/dtype，通常是 no-op。
    if not host_parameters:
        resident_trainable_modules.to(device=device, dtype=dtype)
    else:
        for module in resident_trainable_modules.modules():
            for key, tensor in module.named_buffers(recurse=False):
                module._buffers[key] = tensor.to(device=device, dtype=dtype if tensor.is_floating_point() else None)

    # Resident modules may deliberately contain frozen base weights (old input
    # rows and lm_head base).  Only the explicit trainable subset enters the
    # optimizer; no later step is allowed to turn frozen bases back on.
    trainable_resident_names = tuple(
        name
        for name, parameter in resident_trainable_modules.named_parameters()
        if parameter.requires_grad
    )
    if not trainable_resident_names:
        raise RuntimeError("Resident training recipe selected no trainable parameters")

    # ------------------------------- 构建 Resident CPU AdamW -------------------------------

    # 使用 CPU AdamW 管理全部 resident 参数更新，包括 LoRA、文本非主干和视觉模块。
    resident_optimizer = CpuResidentOptimizer(
        resident_trainable_modules,
        host_parameters=host_parameters,
        learning_rate=learning_rate,
        resident_parameter_store=resident_parameter_store,
        resident_gradient_arena=resident_gradient_arena,
    )

    # 初始化后清空梯度。
    resident_optimizer.zero_grad(set_to_none=True)

    # 返回模块集合和对应 CPU optimizer。
    return resident_trainable_modules, resident_optimizer


class RoutedExpertQATMaterializeHook:
    """在冻结 routed expert 参数进入 GPU slot 后执行 W4A16 fake quant。"""

    def __init__(self, config: W4A16QATConfig = W4A16QATConfig()) -> None:
        # config 控制 W4A16 fake quant 的量化参数。
        self.config = config

        # quantized_tensors 累计已量化张量数。
        self.quantized_tensors = 0

        # quantized_params 累计已量化参数元素数。
        self.quantized_params = 0

        # calls 统计 hook 被调用次数。
        self.calls = 0

    def __call__(
            self,
            model: torch.nn.Module,
            window: LayerWindow,
            names: tuple[str, ...],
    ) -> None:
        # ------------------------------- 处理当前 Materialize 参数窗口 -------------------------------

        # model 是已经把当前冻结参数窗口 materialize 到设备 slot 的完整 GUI VLA 模型。
        # window 当前未使用，hook 只依赖 materialized 参数名。
        del window

        # names 是当前窗口实际进入设备的参数名；fake quant 只处理其中的 routed expert 权重。
        # 对 routed expert 参数原地 fake quant。
        summary = fake_quantize_routed_expert_parameters_inplace_(model, names, self.config)

        # ------------------------------- 累计 QAT 诊断统计 -------------------------------

        # 累计调用次数。
        self.calls += 1

        # 累计量化张量数。
        self.quantized_tensors += summary.quantized_tensors

        # 累计量化参数元素数。
        self.quantized_params += summary.quantized_params


def build_routed_expert_qat_post_materialize_hook(
        config: W4A16QATConfig = W4A16QATConfig(),
) -> RoutedExpertQATMaterializeHook:
    # 返回可传给 resident manager 的 materialize 后处理 hook。
    return RoutedExpertQATMaterializeHook(config)


def optimizer_state_tensor_count(optimizer: CpuResidentOptimizer) -> int:
    # 生产 resident optimizer 直接维护状态张量计数，读取属性不会展开或复制 moment。
    return int(optimizer.state_tensor_count)


def optimizer_state_numel(optimizer: CpuResidentOptimizer) -> int:
    # 生产 resident optimizer 直接维护状态元素数，避免递归构造完整 state_dict。
    return int(optimizer.state_numel)


class _ChunkedLoRALinearCrossEntropy(torch.autograd.Function):
    """Exact linear cross entropy for a frozen base plus LoRA head.

    Vocabulary chunks bound the temporary logits memory in both passes.  The
    backward recomputes probabilities from the saved row log-sum-exp instead
    of retaining every chunk's logits graph from the forward pass.
    """

    @staticmethod
    def forward(
            ctx: Any,
            weight: torch.Tensor,
            lora_a: torch.Tensor,
            lora_b: torch.Tensor,
            hidden_states: torch.Tensor,
            labels: torch.Tensor,
            scaling: float,
            chunk_size: int,
            token_weights: torch.Tensor | None,
            normalization_mass: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        accumulation_dtype = (
            torch.float64
            if hidden_states.dtype == torch.float64
            else torch.float32
        )
        hidden = hidden_states.to(dtype=accumulation_dtype)
        a = lora_a.to(dtype=accumulation_dtype)
        low_rank_hidden = hidden @ a.T
        token_count = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])

        row_max = torch.full(
            (token_count,),
            -torch.inf,
            dtype=accumulation_dtype,
            device=hidden.device,
        )
        row_sum = torch.zeros_like(row_max)
        for start in range(0, vocab_size, int(chunk_size)):
            end = min(start + int(chunk_size), vocab_size)
            logits = (
                hidden @ weight[start:end].to(dtype=accumulation_dtype).T
                + float(scaling)
                * (low_rank_hidden @ lora_b[start:end].to(dtype=accumulation_dtype).T)
            )
            chunk_max = logits.amax(dim=-1)
            next_max = torch.maximum(row_max, chunk_max)
            row_sum = (
                row_sum * torch.exp(row_max - next_max)
                + torch.exp(logits - next_max[:, None]).sum(dim=-1)
            )
            row_max = next_max

        logsumexp = row_max + torch.log(row_sum)
        selected_weight = weight.index_select(0, labels).to(dtype=accumulation_dtype)
        selected_lora_b = lora_b.index_select(0, labels).to(dtype=accumulation_dtype)
        target_logits = (
            (hidden * selected_weight).sum(dim=-1)
            + float(scaling) * (low_rank_hidden * selected_lora_b).sum(dim=-1)
        )
        row_losses = logsumexp - target_logits
        unweighted_loss = row_losses.mean()
        row_weights = (torch.ones_like(row_losses) if token_weights is None
                       else token_weights.to(device=hidden.device, dtype=accumulation_dtype))
        loss = (unweighted_loss if token_weights is None else
                (row_weights * row_losses).sum() / float(normalization_mass))
        # A second scalar reports ordinary CE without retaining a second graph.
        diagnostic = unweighted_loss.detach()
        ctx.mark_non_differentiable(diagnostic)

        ctx.save_for_backward(
            weight,
            lora_a,
            lora_b,
            hidden_states,
            labels,
            logsumexp,
            row_weights,
        )
        ctx.scaling = float(scaling)
        ctx.chunk_size = int(chunk_size)
        ctx.accumulation_dtype = accumulation_dtype
        ctx.normalization_mass = float(normalization_mass)
        return loss, diagnostic

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _diagnostic_gradient: torch.Tensor | None):
        weight, lora_a, lora_b, hidden_states, labels, logsumexp, row_weights = ctx.saved_tensors
        accumulation_dtype = ctx.accumulation_dtype
        hidden = hidden_states.to(dtype=accumulation_dtype)
        a = lora_a.to(dtype=accumulation_dtype)
        b = lora_b.to(dtype=accumulation_dtype)
        low_rank_hidden = hidden @ a.T
        vocab_size = int(weight.shape[0])
        grad_scale = grad_output.to(dtype=accumulation_dtype) * row_weights / ctx.normalization_mass

        grad_hidden = torch.zeros_like(hidden)
        grad_low_rank_hidden = torch.zeros_like(low_rank_hidden)
        grad_lora_b = torch.empty_like(b)
        for start in range(0, vocab_size, int(ctx.chunk_size)):
            end = min(start + int(ctx.chunk_size), vocab_size)
            weight_chunk = weight[start:end].to(dtype=accumulation_dtype)
            b_chunk = b[start:end]
            logits = (
                hidden @ weight_chunk.T
                + ctx.scaling * (low_rank_hidden @ b_chunk.T)
            )
            grad_logits = torch.exp(logits - logsumexp[:, None]) * grad_scale[:, None]
            selected_rows = (
                (labels >= start) & (labels < end)
            ).nonzero(as_tuple=False).flatten()
            if selected_rows.numel() > 0:
                selected_columns = labels.index_select(0, selected_rows) - start
                grad_logits[selected_rows, selected_columns] -= grad_scale.index_select(0, selected_rows)

            grad_hidden.add_(grad_logits @ weight_chunk)
            grad_low_rank_hidden.add_(
                grad_logits @ b_chunk,
                alpha=ctx.scaling,
            )
            grad_lora_b[start:end].copy_(
                ctx.scaling * (grad_logits.T @ low_rank_hidden)
            )

        grad_lora_a = grad_low_rank_hidden.T @ hidden
        grad_hidden.add_(grad_low_rank_hidden @ a)
        return (
            None,
            grad_lora_a.to(dtype=lora_a.dtype),
            grad_lora_b.to(dtype=lora_b.dtype),
            grad_hidden.to(dtype=hidden_states.dtype),
            None,
            None,
            None,
            None,
            None,
        )


def chunked_lora_linear_cross_entropy(
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        scaling: float,
        chunk_size: int | None = None,
        token_weights: torch.Tensor | None = None,
        return_unweighted_loss: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute exact frozen-base + LoRA head CE with bounded logits memory."""

    if weight.requires_grad:
        raise ValueError("LoRA lm_head base weight must be frozen")
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise ValueError("hidden_states and lm_head weight must be matrices")
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lm_head LoRA A/B must be matrices")
    if tuple(lora_a.shape[1:]) != (int(weight.shape[1]),):
        raise ValueError("lm_head LoRA A input width does not match base weight")
    if tuple(lora_b.shape) != (int(weight.shape[0]), int(lora_a.shape[0])):
        raise ValueError("lm_head LoRA B shape does not match base weight and rank")
    if labels.ndim != 1 or int(labels.shape[0]) != int(hidden_states.shape[0]):
        raise ValueError("lm_head labels must have one entry per hidden state")
    if labels.numel() <= 0:
        raise ValueError("lm_head LoRA loss requires at least one target")
    if int(labels.amin().item()) < 0 or int(labels.amax().item()) >= int(weight.shape[0]):
        raise ValueError("lm_head target is outside the vocabulary")
    resolved_chunk_size = int(
        chunk_size
        if chunk_size is not None
        else os.environ.get("GUIPILOT_HEAD_LORA_VOCAB_CHUNK", "4096")
    )
    if resolved_chunk_size <= 0:
        raise ValueError("lm_head vocabulary chunk size must be positive")
    normalized_weights, mass = _validated_loss_weights(token_weights, labels, hidden_states)
    weighted, unweighted = _ChunkedLoRALinearCrossEntropy.apply(
        weight,
        lora_a,
        lora_b,
        hidden_states,
        labels,
        float(scaling),
        resolved_chunk_size,
        normalized_weights,
        mass,
    )
    return (weighted, unweighted) if return_unweighted_loss else weighted


def _validated_loss_weights(
        token_weights: torch.Tensor | None, labels: torch.Tensor, hidden_states: torch.Tensor,
) -> tuple[torch.Tensor | None, float]:
    """Fixed target-position weights only; no predicted-token or group weighting."""
    if token_weights is None:
        return None, float(labels.numel())
    if (token_weights.shape != labels.shape or not token_weights.is_floating_point()
            or token_weights.requires_grad):
        raise ValueError("loss weights must be fixed floating values with one entry per target")
    weights = token_weights.detach().to(device=hidden_states.device)
    if not bool(torch.isfinite(weights).all().item()) or bool((weights <= 0).any().item()):
        raise ValueError("every supervised target must have a finite positive loss weight")
    # Float64 sums of the frozen FP32 lookup values match CPU preview masses.
    mass = float(weights.sum(dtype=torch.float64).item())
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("supervised loss weight mass must be finite and positive")
    return weights, mass


def masked_causal_lm_loss_from_hidden(
        hidden_states: torch.Tensor,
        lm_head: torch.nn.Module,
        labels: torch.Tensor,
        *,
        ignore_index: int = -100,
        require_fused: bool = False,
        prevalidated_supervised_token_count: int | None = None,
        token_weights: torch.Tensor | None = None,
        return_unweighted_loss: bool = False,
        negative_rows: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # ------------------------------- 校验 Hidden 与 Label 布局 -------------------------------

    # hidden_states 必须是 [B, T, hidden]。
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [batch, seq, hidden]")
    # labels 必须是 [B, T]。
    if labels.ndim != 2:
        raise ValueError("labels must have shape [batch, seq]")
    # hidden_states 和 labels 的 B/T 维必须一致。
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError("hidden_states and labels must share batch and sequence dimensions")
    # causal shift 至少需要两个 token。
    if hidden_states.shape[1] <= 1:
        raise ValueError("sequence length must be greater than 1")

    # ------------------------------- 提取真正受监督的 Causal Token -------------------------------

    # shifted_hidden 形状为 [B, T-1, hidden]。
    shifted_hidden = hidden_states[:, :-1, :]
    # shifted_labels 形状为 [B, T-1]。
    shifted_labels = labels[:, 1:]
    # supervised_mask 标记真正参与 loss 的位置。
    supervised_mask = shifted_labels != ignore_index
    # 生产调用方已在 CPU 上统计标签；独立调用时才在当前设备计算监督数量。
    supervised_token_count = (
        int(supervised_mask.sum().item())
        if prevalidated_supervised_token_count is None
        else int(prevalidated_supervised_token_count)
    )
    # 必须至少有一个监督位置。
    if supervised_token_count <= 0:
        raise ValueError("labels contain no supervised token after causal shift")
    # supervised_hidden 形状为 [N, hidden]，N 是监督 token 数。
    supervised_hidden = shifted_hidden[supervised_mask].contiguous()
    # supervised_labels 形状为 [N]。
    supervised_labels = shifted_labels[supervised_mask].contiguous()
    supervised_weights = None
    if token_weights is not None:
        if token_weights.shape != labels.shape:
            raise ValueError("loss weights must have the same shape as labels")
        supervised_weights = token_weights[:, 1:].to(device=labels.device)[supervised_mask].contiguous()
        supervised_weights, _ = _validated_loss_weights(supervised_weights, supervised_labels, supervised_hidden)
    # CPU 预统计值必须与设备侧 mask 完全一致，否则 batch 在迁移前后已经错位。
    if int(supervised_labels.numel()) != supervised_token_count:
        raise RuntimeError(
            "prevalidated supervised token count does not match labels: "
            f"expected={supervised_token_count} actual={supervised_labels.numel()}"
        )

    # ------------------------------- 校验 LM Head 与标签词表 -------------------------------

    # lm_head.weight 是 fused CE 直接使用的分类矩阵。
    weight = lm_head.weight
    # vocab_size 是输出词表大小。
    vocab_size = int(weight.shape[0])
    # 独立调用时在当前设备校验范围；生产路径已经在 H2D 之前完成同一校验。
    if prevalidated_supervised_token_count is None:
        min_label = int(supervised_labels.detach().amin().cpu())
        max_label = int(supervised_labels.detach().amax().cpu())
        if min_label < 0 or max_label >= vocab_size:
            raise RuntimeError(
                f"Supervised label outside lm_head vocab: min={min_label} max={max_label} vocab={vocab_size}"
            )
    # 当前 fused 路径要求 lm_head 无 bias。
    bias = lm_head.bias
    # 有 bias 时 logits 语义不匹配。
    if bias is not None:
        raise RuntimeError("Fused linear cross entropy path requires a bias-free lm_head")

    # Both output recipes need their effective weights, not just the frozen
    # .weight snapshot. Never send a partitioned head to base-only fused CE.
    if getattr(lm_head,'native_frozen_vocab',False):
        from guipilot.training.frozen_head_loss import chunked_frozen_linear_cross_entropy
        from guipilot.subtask_text import THINK_OPEN_ID
        return chunked_frozen_linear_cross_entropy(
            weight, supervised_hidden, supervised_labels,
            workspace=getattr(lm_head, "phase_workspace", None),
            negative_rows=negative_rows, negative_token=THINK_OPEN_ID,
            token_weights=supervised_weights, return_unweighted_loss=return_unweighted_loss)
    if negative_rows is not None:
        raise ValueError("think suppression requires the native frozen head")
    partitioned_components = getattr(lm_head, "partitioned_loss_components", None)
    if callable(partitioned_components):
        from guipilot.training.partitioned_head_loss import chunked_partitioned_linear_cross_entropy
        base_weight, trainable_rows, boundary = partitioned_components()
        if base_weight is not weight:
            raise RuntimeError("Partitioned head components returned a different base weight")
        return chunked_partitioned_linear_cross_entropy(
            base_weight, trainable_rows, supervised_hidden, supervised_labels,
            base_vocab_size=boundary, token_weights=supervised_weights,
            return_unweighted_loss=return_unweighted_loss,
        )

    # ------------------------------- 选择 Head LoRA 分块路径 -------------------------------

    # Head LoRA 不能走只读取 base weight 的旧 Liger 接口，否则 adapter 会完全没有梯度。
    lora_loss_components = getattr(lm_head, "lora_loss_components", None)
    if callable(lora_loss_components):
        base_weight, lora_a, lora_b, scaling = lora_loss_components()
        if base_weight is not weight:
            raise RuntimeError("lm_head LoRA components returned a different base weight")
        return chunked_lora_linear_cross_entropy(
            base_weight,
            lora_a,
            lora_b,
            supervised_hidden,
            supervised_labels,
            scaling=float(scaling),
            token_weights=supervised_weights,
            return_unweighted_loss=return_unweighted_loss,
        )

    # ------------------------------- 选择 CUDA Fused 或 CPU 测试路径 -------------------------------

    # CUDA 训练强制使用 Liger fused linear CE，避免完整 logits 峰值显存。
    if supervised_hidden.device.type == "cuda":
        if supervised_weights is not None:
            raise RuntimeError("Weighted CUDA loss requires a chunked output head; full logits fallback is forbidden")
        loss = liger_fused_linear_cross_entropy(
            weight,
            supervised_hidden,
            supervised_labels,
            ignore_index=ignore_index,
        )
        return (loss, loss.detach()) if return_unweighted_loss else loss
    # 调用方要求 fused 时，CPU fallback 不允许静默发生。
    if require_fused:
        raise RuntimeError("Fused linear cross entropy requires CUDA tensors")
    # CPU 测试路径构造 logits，形状为 [N, vocab]。
    logits = lm_head(supervised_hidden)
    row_losses = F.cross_entropy(logits, supervised_labels, ignore_index=ignore_index, reduction="none")
    raw_loss = row_losses.mean()
    if supervised_weights is None:
        loss = raw_loss
    else:
        mass = float(supervised_weights.sum(dtype=torch.float64).item())
        loss = (row_losses * supervised_weights).sum() / mass
    return (loss, raw_loss.detach()) if return_unweighted_loss else loss


def liger_fused_linear_cross_entropy(
        weight: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int,
) -> torch.Tensor:
    # ------------------------------- 延迟加载 Liger CUDA Kernel -------------------------------

    # Liger import 放在函数内，避免 CPU 单测强依赖 CUDA 扩展。
    try:
        # Liger 内部需要 torch.distributed.tensor 符号存在。
        import torch.distributed.tensor
        # Liger fused linear CE 将 matmul、softmax 和 CE 合并。
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    except ImportError as exc:
        # 生产 CUDA 训练不允许 fallback 到慢速完整 logits。
        raise RuntimeError("liger_kernel fused linear cross entropy is required for CUDA training") from exc
    # loss_fn 使用 fp32 accumulator 保持数值稳定。
    loss_fn = LigerFusedLinearCrossEntropyLoss(
        ignore_index=ignore_index,
        reduction="mean",
        accum_dtype=torch.float32,
    )
    # 输入 weight [vocab, hidden]、hidden_states [N, hidden]、labels [N]。
    return loss_fn(weight, hidden_states, labels)


def resolve_device(device: torch.device | str) -> torch.device:
    # ------------------------------- 解析并校验训练设备 -------------------------------

    # 规范化调用方传入的 device。
    resolved_device = torch.device(device)

    # CUDA 不可用时立即报错。
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")

    # CUDA 路径确保 Triton allocator 已安装。
    if resolved_device.type == "cuda":
        # allocator 绑定必须先于任何 Runtime CUDA storage 分配。
        ensure_triton_allocator_for_cuda(resolved_device)

    # 返回可用 device。
    return resolved_device


# ------------------------------- PyTorch CUDA Allocator 指标 -------------------------------


def cuda_peak_allocated_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA allocated 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch allocator 记录的峰值 allocated 字节数。
    return int(torch.cuda.max_memory_allocated(device))


def cuda_allocated_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA allocated 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch allocator 当前 allocated 字节数。
    return int(torch.cuda.memory_allocated(device))


def cuda_peak_reserved_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA reserved 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch caching allocator 历史峰值 reserved 字节数。
    return int(torch.cuda.max_memory_reserved(device))


def cuda_reserved_bytes(device: torch.device) -> int:
    # 非 CUDA 设备没有 CUDA reserved 统计。
    if device.type != "cuda":
        return 0
    # 返回 PyTorch caching allocator 当前 reserved 字节数。
    return int(torch.cuda.memory_reserved(device))


def cuda_process_used_bytes(device: torch.device) -> int:
    # ------------------------------- 选择当前进程显存数据源 -------------------------------

    # 非 CUDA 设备没有进程显存统计。
    if device.type != "cuda":
        return 0
    # 优先使用 NVML 当前进程 usedGpuMemory。
    try:
        return cuda_process_used_bytes_from_nvml(device)
    except RuntimeError as exc:
        # Windows 某些驱动不暴露 usedGpuMemory，退回 PDH Dedicated Usage。
        if os.name == "nt" and "usedGpuMemory" in str(exc):
            return windows_gpu_process_dedicated_used_bytes(os.getpid())
        # 其他错误不能吞掉。
        raise


def cuda_process_used_bytes_from_nvml(device: torch.device) -> int:
    # ------------------------------- 定位当前 CUDA 设备与进程 -------------------------------

    # 确保 pynvml 已初始化。
    pynvml = ensure_pynvml()
    # handle 对应当前 torch CUDA device。
    handle = nvml_handle_for_torch_device(pynvml, device)
    # current_pid 是当前训练进程 id。
    current_pid = os.getpid()
    # matched 标记 NVML 是否找到当前进程。
    matched = False
    # used_values 收集 compute/graphics API 返回的当前进程显存。
    used_values: list[int] = []

    # ------------------------------- 汇总 NVML 进程显存 -------------------------------

    # 遍历 NVML 返回的运行进程。
    for info in nvml_running_processes(pynvml, handle):
        # 只关心当前训练进程。
        if int(getattr(info, "pid", -1)) != current_pid:
            continue
        # 已匹配当前进程。
        matched = True
        # used 是 NVML 报告的该进程显存字节数。
        used = getattr(info, "usedGpuMemory", None)
        # unavailable 是 NVML 对不可用值的哨兵。
        unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
        # 当前进程显存不可用时显式报错，由上层决定 Windows fallback。
        if used is None or (unavailable is not None and used == unavailable) or int(used) < 0:
            raise RuntimeError("NVML did not expose usedGpuMemory for the current training process")
        # 保存有效 used 字节数。
        used_values.append(int(used))
    # NVML 没有当前进程时按 0 处理。
    if not matched:
        return 0
    # 同时查到 compute/graphics 时取最大值，避免双计数。
    return max(used_values)


def windows_gpu_process_dedicated_used_bytes(pid: int) -> int:
    # 使用全局 PDH counter，避免每次采样重复创建 query。
    global _WINDOWS_GPU_PROCESS_COUNTER
    # PDH counter 不是线程安全对象，创建和访问都加锁。
    with _WINDOWS_GPU_PROCESS_COUNTER_LOCK:
        # 首次使用时创建 Windows GPU Process Memory counter。
        if _WINDOWS_GPU_PROCESS_COUNTER is None:
            _WINDOWS_GPU_PROCESS_COUNTER = _WindowsGpuProcessMemoryCounter()
        # 返回指定 pid 的 Dedicated Usage 字节数。
        return _WINDOWS_GPU_PROCESS_COUNTER.dedicated_used_bytes(pid)


class _PdhCounterValueUnion(ctypes.Union):
    # PDH formatted counter 的 union 值布局。
    _fields_ = [
        ("longValue", ctypes.c_long),
        ("doubleValue", ctypes.c_double),
        ("largeValue", ctypes.c_longlong),
        ("AnsiStringValue", ctypes.c_char_p),
        ("WideStringValue", ctypes.c_wchar_p),
    ]


class _PdhFmtCounterValue(ctypes.Structure):
    # PDH formatted counter 的状态和值。
    _fields_ = [
        ("CStatus", ctypes.c_ulong),
        ("Value", _PdhCounterValueUnion),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    # PDH counter array 的单项结构，包含实例名和值。
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PdhFmtCounterValue),
    ]


class _WindowsGpuProcessMemoryCounter:
    """复用单个 Windows PDH Query，读取当前进程的 GPU Dedicated Usage。"""

    # PDH 成功状态码。
    _ERROR_SUCCESS = 0x00000000
    # 第一次查询 array 时 PDH 会返回需要更多 buffer。
    _PDH_MORE_DATA = 0x800007D2
    # 以 large integer 读取 Dedicated Usage。
    _PDH_FMT_LARGE = 0x00000400

    def __init__(self) -> None:
        # ------------------------------- 加载 PDH 并声明 C API 签名 -------------------------------

        # 该 fallback 只在 Windows 可用。
        if os.name != "nt":
            raise RuntimeError("Windows GPU process memory counter is only available on Windows")
        # 加载 Windows PDH 动态库。
        self._pdh = ctypes.WinDLL("pdh.dll")
        # _query 保存 PDH query handle。
        self._query = ctypes.c_void_p()
        # _counter 保存 GPU Process Memory counter handle。
        self._counter = ctypes.c_void_p()
        # 声明 PdhOpenQueryW 参数类型。
        self._pdh.PdhOpenQueryW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        # 声明 PdhOpenQueryW 返回值类型。
        self._pdh.PdhOpenQueryW.restype = ctypes.c_ulong
        # 声明 PdhAddEnglishCounterW 参数类型。
        self._pdh.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        # 声明 PdhAddEnglishCounterW 返回值类型。
        self._pdh.PdhAddEnglishCounterW.restype = ctypes.c_ulong
        # 声明 PdhCollectQueryData 参数类型。
        self._pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        # 声明 PdhCollectQueryData 返回值类型。
        self._pdh.PdhCollectQueryData.restype = ctypes.c_ulong
        # 声明 PdhGetFormattedCounterArrayW 参数类型。
        self._pdh.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_void_p,
        ]
        # 声明 PdhGetFormattedCounterArrayW 返回值类型。
        self._pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_ulong
        # 声明 PdhCloseQuery 参数类型。
        self._pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        # 声明 PdhCloseQuery 返回值类型。
        self._pdh.PdhCloseQuery.restype = ctypes.c_ulong

        # ------------------------------- 创建并配置长生命周期 Query -------------------------------

        # 打开 PDH query。
        self.check(self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)), "PdhOpenQueryW")
        # 添加 GPU Process Memory\Dedicated Usage counter。
        try:
            self.check(
                self._pdh.PdhAddEnglishCounterW(
                    self._query,
                    r"\GPU Process Memory(*)\Dedicated Usage",
                    0,
                    ctypes.byref(self._counter),
                ),
                "PdhAddEnglishCounterW",
            )
        except BaseException:
            # 添加 counter 失败时关闭已打开的 query。
            self.close()
            raise

    def dedicated_used_bytes(self, pid: int) -> int:
        # ------------------------------- 采集一次 PDH Counter 快照 -------------------------------

        # 先采集一次 query 数据。
        status = self._pdh.PdhCollectQueryData(self._query)
        # 采集失败则抛出 PDH 错误。
        if status != self._ERROR_SUCCESS:
            self.check(status, "PdhCollectQueryData")
        # buffer_size 接收所需字节数。
        buffer_size = ctypes.c_ulong(0)
        # item_count 接收 counter item 数量。
        item_count = ctypes.c_ulong(0)
        # 第一次调用只查询所需 buffer 大小。
        status = self._pdh.PdhGetFormattedCounterArrayW(
            self._counter,
            self._PDH_FMT_LARGE,
            ctypes.byref(buffer_size),
            ctypes.byref(item_count),
            None,
        )
        # 正常情况下应返回 PDH_MORE_DATA。
        if status != self._PDH_MORE_DATA:
            self.check(status, "PdhGetFormattedCounterArrayW(size)")

        # ------------------------------- 分配 Buffer 并读取 Counter 数组 -------------------------------

        # 按 PDH 返回的大小分配原始 buffer。
        raw_buffer = ctypes.create_string_buffer(buffer_size.value)
        # 将 buffer 解释为 counter item 数组。
        items = ctypes.cast(raw_buffer, ctypes.POINTER(_PdhFmtCounterValueItemW))
        # 第二次调用读取实际数据。
        self.check(
            self._pdh.PdhGetFormattedCounterArrayW(
                self._counter,
                self._PDH_FMT_LARGE,
                ctypes.byref(buffer_size),
                ctypes.byref(item_count),
                ctypes.cast(items, ctypes.c_void_p),
            ),
            "PdhGetFormattedCounterArrayW(data)",
        )
        # PDH GPU process 实例名形如 pid_1234_luid_...。
        prefix = f"pid_{int(pid)}_"

        # ------------------------------- 汇总目标 PID 的所有 GPU Engine 实例 -------------------------------

        # total 累计该 pid 所有实例的 dedicated usage。
        total = 0
        # matched 标记是否找到该 pid。
        matched = False
        # 遍历 PDH 返回的 item。
        for index in range(int(item_count.value)):
            # item 是当前 counter 实例。
            item = items[index]
            # name 是实例名。
            name = item.szName or ""
            # 只匹配目标 pid。
            if not name.startswith(prefix):
                continue
            # 已找到目标 pid。
            matched = True
            # 单项状态不成功时跳过。
            if item.FmtValue.CStatus != self._ERROR_SUCCESS:
                continue
            # Dedicated Usage 是 largeValue 字节数。
            total += max(0, int(item.FmtValue.Value.largeValue))
        # 没找到目标 pid 时返回 0。
        if not matched:
            return 0
        # 返回该 pid 的进程显存占用。
        return total

    def close(self) -> None:
        # ------------------------------- 释放 Windows Query Handle -------------------------------

        # query handle 存在时关闭。
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            # 清空 handle，避免重复关闭。
            self._query = ctypes.c_void_p()

    def check(self, status: int, api: str) -> None:
        # PDH 返回非成功状态时抛出十六进制错误码。
        if int(status) != self._ERROR_SUCCESS:
            raise RuntimeError(f"{api} failed with PDH status 0x{int(status) & 0xFFFFFFFF:08X}")


def ensure_pynvml() -> Any:
    # ------------------------------- 读取进程级 NVML 单例 -------------------------------

    # _NVML_MODULE 是进程级 pynvml 模块缓存。
    global _NVML_MODULE
    # 已初始化时直接返回缓存。
    if _NVML_MODULE is not None:
        return _NVML_MODULE
    # 初始化 pynvml 需要加锁，避免并发 nvmlInit。
    with _NVML_LOCK:
        # 进入锁后再次检查缓存。
        if _NVML_MODULE is not None:
            return _NVML_MODULE
        # ------------------------------- 延迟导入并初始化 NVML -------------------------------

        # 延迟导入 pynvml，非 CUDA/非 profile 路径不强依赖。
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError as exc:
            # 生产显存 profile 需要 nvidia-ml-py。
            raise RuntimeError(
                "Current-process GPU memory metrics require nvidia-ml-py; install requirements-win.txt before training"
            ) from exc
        # 初始化 NVML 运行时。
        pynvml.nvmlInit()
        # 缓存模块对象。
        _NVML_MODULE = pynvml
        # 返回初始化后的模块。
        return pynvml


def nvml_handle_for_torch_device(pynvml: Any, device: torch.device) -> Any:
    # index 使用显式 device index，否则使用 torch 当前 CUDA device。
    index = int(device.index if device.index is not None else torch.cuda.current_device())
    # 返回 NVML device handle。
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def nvml_running_processes(pynvml: Any, handle: Any) -> tuple[Any, ...]:
    # ------------------------------- 定义 Compute 与 Graphics API 降级链 -------------------------------

    # processes 收集 compute 和 graphics 两类运行进程。
    processes: list[Any] = []
    # supported 表示至少有一个 NVML API 能成功返回。
    supported = False
    # compute/graphics 各自只调用驱动支持的最高版本，避免一次采样重复查询同一类进程三次。
    api_groups = (
        (
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses",
        ),
        (
            "nvmlDeviceGetGraphicsRunningProcesses_v3",
            "nvmlDeviceGetGraphicsRunningProcesses_v2",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ),
    )

    # ------------------------------- 每组只调用首个可用 API 版本 -------------------------------

    for function_names in api_groups:
        # 同组 API 从新到旧尝试；任一版本成功后不再调用同组旧版本。
        for function_name in function_names:
            # 获取当前 API 函数。
            function = getattr(pynvml, function_name, None)
            # 该 pynvml 版本没有这个函数时跳过。
            if function is None:
                continue
            # 调用 API 并收集进程列表。
            try:
                processes.extend(tuple(function(handle)))
                supported = True
                break
            # 设备或驱动不支持该 API 时尝试同组下一个版本。
            except pynvml.NVMLError_NotSupported:
                continue
            # 权限不足时尝试同组下一个版本。
            except pynvml.NVMLError_NoPermission:
                continue
    # 没有任何 API 成功时显式报错。
    if not supported:
        raise RuntimeError("NVML does not expose running-process GPU memory on this device")
    # 返回所有可见运行进程。
    return tuple(processes)
