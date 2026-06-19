from __future__ import annotations

import json
import copy
import itertools
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.integrations import use_experts_implementation
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.utils.generic import is_flash_attention_requested
from transformers.vision_utils import (
    get_vision_bilinear_indices_and_weights,
    get_vision_cu_seqlens,
    get_vision_position_ids,
)

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn = None
    causal_conv1d_update = None

try:
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
except ImportError:
    FusedRMSNormGated = None
    chunk_gated_delta_rule = None
    fused_recurrent_gated_delta_rule = None

try:
    from transformers import PretrainedConfig
except ImportError as exc:
    raise RuntimeError("transformers PretrainedConfig is required by the transitional local Qwen layer base") from exc


class LocalQwen3_5MoeTextConfig(PretrainedConfig):
    """Project-owned Qwen text config used to instantiate the transitional layer graph."""

    model_type = "qwen3_5_moe_text"

    def __init__(self, payload: dict[str, Any] | None = None, **kwargs: Any) -> None:
        payload = _merge_config_payload(_default_text_payload(), payload, kwargs)
        self.payload = copy.deepcopy(payload)
        super().__init__(**_pretrained_common_kwargs(payload))
        _assign_public_config_fields(self, payload)
        _normalize_runtime_config_fields(self, payload)
        self.layer_types = tuple(str(item) for item in payload.get("layer_types", ()))
        self._attn_implementation = payload.get("_attn_implementation", "flash_attention_2")
        self._experts_implementation = payload.get("_experts_implementation", "grouped_mm")

    def to_dict(self) -> dict[str, Any]:
        output = copy.deepcopy(self.payload)
        output["model_type"] = self.model_type
        output["_attn_implementation"] = self._attn_implementation
        output["_experts_implementation"] = self._experts_implementation
        output["layer_types"] = list(self.layer_types)
        return output


class LocalQwen3_5MoeVisionConfig(PretrainedConfig):
    """Project-owned Qwen native visual config used by the transitional visual tower."""

    model_type = "qwen3_5_moe_vision"

    def __init__(self, payload: dict[str, Any] | None = None, **kwargs: Any) -> None:
        payload = _merge_config_payload(_default_vision_payload(), payload, kwargs)
        self.payload = copy.deepcopy(payload)
        super().__init__(**_pretrained_common_kwargs(payload))
        _assign_public_config_fields(self, payload)
        _normalize_runtime_config_fields(self, payload)
        self._attn_implementation = payload.get("_attn_implementation", "flash_attention_2")
        self._experts_implementation = payload.get("_experts_implementation", "grouped_mm")

    def to_dict(self) -> dict[str, Any]:
        output = copy.deepcopy(self.payload)
        output["model_type"] = self.model_type
        output["_attn_implementation"] = self._attn_implementation
        output["_experts_implementation"] = self._experts_implementation
        return output


class LocalQwen3_5MoeConfig(PretrainedConfig):
    """Project-owned Qwen top-level config.

    The object satisfies Transformers' PretrainedConfig protocol so the current
    transitional layer classes can still be instantiated, but the Qwen-specific
    configuration class is no longer imported from Transformers.
    """

    model_type = "qwen3_5_moe"
    sub_configs = {
        "text_config": LocalQwen3_5MoeTextConfig,
        "vision_config": LocalQwen3_5MoeVisionConfig,
    }

    def __init__(
            self,
            payload: dict[str, Any] | None = None,
            *,
            model_path: str | Path | None = None,
            text_config: LocalQwen3_5MoeTextConfig | dict[str, Any] | None = None,
            vision_config: LocalQwen3_5MoeVisionConfig | dict[str, Any] | None = None,
            **kwargs: Any,
    ) -> None:
        payload = _merge_config_payload(_default_top_payload(), payload, kwargs)
        self.model_path = Path(model_path) if model_path is not None else Path(payload.get("model_path", ""))
        if text_config is None:
            text_config = payload.get("text_config", {})
        if vision_config is None:
            vision_config = payload.get("vision_config", {})
        self.text_config = (
            text_config
            if isinstance(text_config, LocalQwen3_5MoeTextConfig)
            else LocalQwen3_5MoeTextConfig(text_config)
        )
        self.vision_config = (
            vision_config
            if isinstance(vision_config, LocalQwen3_5MoeVisionConfig)
            else LocalQwen3_5MoeVisionConfig(vision_config)
        )
        payload["text_config"] = self.text_config.to_dict()
        payload["vision_config"] = self.vision_config.to_dict()
        self.payload = copy.deepcopy(payload)
        super().__init__(**_pretrained_common_kwargs(payload))
        _assign_public_config_fields(self, payload, skip={"text_config", "vision_config"})
        _normalize_runtime_config_fields(self, payload)
        self.text_config._attn_implementation = payload.get("_attn_implementation", self.text_config._attn_implementation)
        self.text_config._experts_implementation = payload.get(
            "_experts_implementation",
            self.text_config._experts_implementation,
        )
        self.vision_config._attn_implementation = payload.get(
            "_attn_implementation",
            self.vision_config._attn_implementation,
        )
        self.vision_config._experts_implementation = payload.get(
            "_experts_implementation",
            self.vision_config._experts_implementation,
        )
        self._attn_implementation = payload.get("_attn_implementation", "flash_attention_2")
        self._experts_implementation = payload.get("_experts_implementation", "grouped_mm")
        self.vocab_size = self.text_config.vocab_size

    def to_dict(self) -> dict[str, Any]:
        output = copy.deepcopy(self.payload)
        output["model_type"] = self.model_type
        output["model_path"] = str(self.model_path) if str(self.model_path) else ""
        output["text_config"] = self.text_config.to_dict()
        output["vision_config"] = self.vision_config.to_dict()
        output["_attn_implementation"] = self._attn_implementation
        output["_experts_implementation"] = self._experts_implementation
        output["vocab_size"] = self.text_config.vocab_size
        return output


def _default_text_payload() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_moe_text",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "use_cache": True,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
        },
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 256,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts_per_tok": 8,
        "num_experts": 256,
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
    }


def _default_vision_payload() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5_moe_vision",
        "depth": 27,
        "hidden_size": 1152,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": 4304,
        "num_heads": 16,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 3584,
        "num_position_embeddings": 2304,
        "initializer_range": 0.02,
    }


def _default_top_payload() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": False,
        "text_config": _default_text_payload(),
        "vision_config": _default_vision_payload(),
    }


def _merge_config_payload(
        defaults: dict[str, Any],
        payload: dict[str, Any] | None,
        kwargs: dict[str, Any],
) -> dict[str, Any]:
    merged = copy.deepcopy(defaults)
    if payload is not None:
        merged.update(copy.deepcopy(payload))
    if kwargs:
        merged.update(copy.deepcopy(kwargs))
    return merged


def _pretrained_common_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    common_keys = {
        "transformers_version",
        "architectures",
        "output_hidden_states",
        "return_dict",
        "dtype",
        "chunk_size_feed_forward",
        "is_encoder_decoder",
        "id2label",
        "label2id",
        "problem_type",
        "tie_word_embeddings",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    }
    return {key: copy.deepcopy(payload[key]) for key in common_keys if key in payload}


def _assign_public_config_fields(
        config: PretrainedConfig,
        payload: dict[str, Any],
        *,
        skip: set[str] | None = None,
) -> None:
    skipped = {"_attn_implementation", "_experts_implementation", *(skip or set())}
    for key, value in payload.items():
        if key in skipped:
            continue
        setattr(config, key, copy.deepcopy(value))


def _normalize_runtime_config_fields(config: PretrainedConfig, payload: dict[str, Any]) -> None:
    dtype_value = payload.get("dtype", payload.get("torch_dtype", getattr(config, "dtype", None)))
    if dtype_value is not None:
        config.dtype = _torch_dtype_from_config(dtype_value)


def _torch_dtype_from_config(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    normalized = str(value).removeprefix("torch.").lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported Qwen config dtype: {value!r}")
    return mapping[normalized]


def _set_local_qwen_training_backends(
        config: LocalQwen3_5MoeConfig,
        *,
        attn_implementation: str | None,
        experts_implementation: str | None,
) -> LocalQwen3_5MoeConfig:
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation
        config.text_config._attn_implementation = attn_implementation
        config.vision_config._attn_implementation = attn_implementation
        config.payload["_attn_implementation"] = attn_implementation
        config.text_config.payload["_attn_implementation"] = attn_implementation
        config.vision_config.payload["_attn_implementation"] = attn_implementation
    if experts_implementation is not None:
        config._experts_implementation = experts_implementation
        config.text_config._experts_implementation = experts_implementation
        config.vision_config._experts_implementation = experts_implementation
        config.payload["_experts_implementation"] = experts_implementation
        config.text_config.payload["_experts_implementation"] = experts_implementation
        config.vision_config.payload["_experts_implementation"] = experts_implementation
    return config


def load_local_qwen3_5_moe_config(
        model_path: str | Path,
        *,
        local_files_only: bool = True,
) -> LocalQwen3_5MoeConfig:
    """读取本地 Qwen config.json，并返回项目内配置对象。"""

    # local_files_only 只保留调用兼容；本地 loader 不会访问网络。
    del local_files_only

    # model_path 是本地模型目录。
    model_path = Path(model_path)

    # config_path 是本地配置文件。
    config_path = model_path / "config.json"

    # 缺少 config.json 时不能推断模型结构。
    if not config_path.exists():
        raise FileNotFoundError(f"Qwen local config.json was not found: {config_path}")

    # 读取完整 JSON payload。
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    # 当前本地构造路径只支持 qwen3_5_moe。
    if payload.get("model_type") != "qwen3_5_moe":
        raise ValueError(f"Unsupported Qwen model_type: {payload.get('model_type')!r}")

    # text_payload 必须存在并为对象。
    text_payload = payload.get("text_config")
    if not isinstance(text_payload, dict):
        raise ValueError("Qwen config.json must contain text_config object")

    # vision_payload 必须存在并为对象。
    vision_payload = payload.get("vision_config")
    if not isinstance(vision_payload, dict):
        raise ValueError("Qwen config.json must contain vision_config object")

    # 返回项目内配置对象，后续构造/算子路径优先依赖它。
    return LocalQwen3_5MoeConfig(
        model_path=model_path,
        payload=payload,
        text_config=text_payload,
        vision_config=vision_payload,
    )


def load_qwen3_5_moe_config_from_local_json(
        model_path: str | Path,
        *,
        local_files_only: bool = True,
        attn_implementation: str | None = "flash_attention_2",
        experts_implementation: str | None = "grouped_mm",
) -> Any:
    """从本地 config.json 构造 Qwen3.5/3.6 MoE 配置对象。"""

    # local_config 是项目内本地配置对象。
    local_config = load_local_qwen3_5_moe_config(model_path, local_files_only=local_files_only)

    # 返回项目内本地 config；训练后端显式写入 top/text/vision 三层配置。
    return _set_local_qwen_training_backends(
        local_config,
        attn_implementation=attn_implementation,
        experts_implementation=experts_implementation,
    )


class GuiPilotQwen3_5MoeRMSNorm(nn.Module):
    """Project-owned Qwen RMSNorm implementation with Qwen3.5-MoE weight semantics."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class GuiPilotQwen3_5MoeTextRotaryEmbedding(nn.Module):
    """Project-owned text RoPE module for Qwen3.5/3.6 MoE default MRoPE."""

    inv_freq: torch.Tensor

    def __init__(self, config: LocalQwen3_5MoeTextConfig, device: torch.device | None = None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_type = self.config.rope_parameters["rope_type"]
        if self.rope_type != "default":
            raise ValueError(f"Unsupported local Qwen RoPE type: {self.rope_type}")
        inv_freq, self.attention_scaling = self.compute_default_rope_parameters(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(
            config: LocalQwen3_5MoeTextConfig,
            device: torch.device | None = None,
            seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        del seq_len
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def apply_interleaved_mrope(freqs: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t


class GuiPilotQwen3_5MoeRMSNormGated(nn.Module):
    """Project-owned gated RMSNorm used by the linear-attention block."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs: Any):
        del kwargs
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        if gate is None:
            raise ValueError("gate is required for Qwen gated RMSNorm")
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


def _apply_mask_to_padding_states(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


def _torch_causal_conv1d_update(
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
) -> torch.Tensor:
    del activation
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    return F.silu(out[:, :, -seq_len:]).to(hidden_states.dtype)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _torch_chunk_gated_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        chunk_size: int = 64,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    del kwargs
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


def _torch_recurrent_gated_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(
        batch_size,
        num_heads,
        sequence_length,
        v_head_dim,
        dtype=value.dtype,
        device=value.device,
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)
        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


class GuiPilotQwen3_5MoeGatedDeltaNet(nn.Module):
    """Project-owned Qwen gated-delta linear-attention block."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        a = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(a))
        self.norm = (
            GuiPilotQwen3_5MoeRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
            if FusedRMSNormGated is None
            else FusedRMSNormGated(
                self.head_v_dim,
                eps=self.layer_norm_epsilon,
                activation=self.activation,
                device=torch.cuda.current_device(),
                dtype=config.dtype if config.dtype is not None else torch.get_default_dtype(),
            )
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.causal_conv1d_fn = causal_conv1d_fn
        self.causal_conv1d_update = causal_conv1d_update or _torch_causal_conv1d_update
        self.chunk_gated_delta_rule = chunk_gated_delta_rule or _torch_chunk_gated_delta_rule
        self.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule or _torch_recurrent_gated_delta_rule
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
            self,
            hidden_states: torch.Tensor,
            cache_params: Any | None = None,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
    ) -> torch.Tensor:
        hidden_states = _apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)

        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if use_precomputed_states and seq_len == 1:
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            if use_precomputed_states:
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
            if cache_params is not None:
                new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.update_conv_state(new_conv_state, self.layer_idx)
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=kwargs.get("seq_idx"),
                )
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
            if use_precomputed_states:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if use_precomputed_states and seq_len == 1:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=kwargs.get("cu_seq_lens_q"),
            )

        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


class GuiPilotQwen3_5MoeVisionRotaryEmbedding(nn.Module):
    """Project-owned Qwen native visual rotary embedding."""

    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class GuiPilotQwen3_5MoeVisionPatchEmbed(nn.Module):
    """Project-owned Qwen native visual patch embedding."""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        return self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)


class GuiPilotQwen3_5MoeVisionPatchMerger(nn.Module):
    """Project-owned Qwen native visual patch merger."""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig, use_postshuffle_norm: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size ** 2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class GuiPilotQwen3_5MoeVisionMLP(nn.Module):
    """Project-owned Qwen native visual MLP."""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _qwen_eager_attention_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    del kwargs
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def _apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class GuiPilotQwen3_5MoeVisionAttention(nn.Module):
    """Project-owned Qwen native visual attention module."""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim ** -0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
            self,
            hidden_states: torch.Tensor,
            cu_seqlens: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            **kwargs: Any,
    ) -> torch.Tensor:
        if position_embeddings is None:
            raise ValueError("position_embeddings is required for Qwen native visual attention")
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            _qwen_eager_attention_forward,
        )

        if is_flash_attention_requested(self.config):
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class GuiPilotQwen3_5MoeAttention(nn.Module):
    """Project-owned Qwen full-attention block."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = GuiPilotQwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GuiPilotQwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values: Any | None = None,
            **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            _qwen_eager_attention_forward,
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output), attn_weights


class GuiPilotQwen3_5MoeMLP(nn.Module):
    """Project-owned Qwen dense MLP used by the shared expert."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, intermediate_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@use_experts_implementation
class GuiPilotQwen3_5MoeExperts(nn.Module):
    """Project-owned collection of routed expert weights."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


class GuiPilotQwen3_5MoeTopKRouter(nn.Module):
    """Project-owned Qwen top-k expert router."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


class GuiPilotQwen3_5MoeSparseMoeBlock(nn.Module):
    """Project-owned Qwen sparse-MoE block."""

    def __init__(self, config: LocalQwen3_5MoeTextConfig):
        super().__init__()
        self.gate = GuiPilotQwen3_5MoeTopKRouter(config)
        self.experts = GuiPilotQwen3_5MoeExperts(config)
        self.shared_expert = GuiPilotQwen3_5MoeMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        shared_expert_output = torch.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
        expert_output = expert_output + shared_expert_output
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)


class GuiPilotQwen3_5MoeVisionBlock(nn.Module):
    """Project-owned Qwen native visual block container."""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = GuiPilotQwen3_5MoeVisionAttention(config=config)
        self.mlp = GuiPilotQwen3_5MoeVisionMLP(config=config)

    def forward(
            self,
            hidden_states: torch.Tensor,
            cu_seqlens: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            **kwargs: Any,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class GuiPilotQwen3_5MoeDecoderLayer(nn.Module):
    """Project-owned Qwen decoder-layer container.

    The layer shell, normalization, and residual flow are local. The complex
    attention, linear-attention, and sparse-MoE compute blocks are still
    transitional dependencies until the project owns optimized kernels for them.
    """

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GuiPilotQwen3_5MoeGatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = GuiPilotQwen3_5MoeAttention(config, layer_idx)
        else:
            raise ValueError(f"Unsupported Qwen layer type: {self.layer_type}")
        self.mlp = GuiPilotQwen3_5MoeSparseMoeBlock(config)
        self.input_layernorm = GuiPilotQwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GuiPilotQwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Any | None = None,
            **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        elif self.layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        return residual + hidden_states


class GuiPilotQwen3_5MoeTextModel(nn.Module):
    """Project-owned Qwen text-model container.

    Individual decoder-layer math is still transitional, but the module graph
    that resident scheduling and layerwise training inspect is owned here.
    """

    def __init__(self, config: LocalQwen3_5MoeTextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [GuiPilotQwen3_5MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = GuiPilotQwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GuiPilotQwen3_5MoeTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError(
            "Direct Qwen text model forward is disabled; use gui_vla_layerwise_forward"
        )

    def _update_linear_attn_mask(
            self,
            attention_mask: torch.Tensor | None,
            past_key_values: Any | None,
    ) -> torch.Tensor | None:
        linear_attn_mask = attention_mask
        if (past_key_values is not None and past_key_values.has_previous_state()) or (
                attention_mask is not None and torch.all(attention_mask == 1)
        ):
            linear_attn_mask = None
        return linear_attn_mask


class GuiPilotQwen3_5MoeVisionModel(nn.Module):
    """Project-owned Qwen native visual tower container."""

    input_modalities = ("image", "video")

    def __init__(self, config: LocalQwen3_5MoeVisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
        self.patch_embed = GuiPilotQwen3_5MoeVisionPatchEmbed(config=config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings ** 0.5)
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = GuiPilotQwen3_5MoeVisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList([GuiPilotQwen3_5MoeVisionBlock(config) for _ in range(config.depth)])
        self.merger = GuiPilotQwen3_5MoeVisionPatchMerger(config=config, use_postshuffle_norm=False)
        self.gradient_checkpointing = False

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any) -> BaseModelOutputWithPooling:
        kwargs.pop("return_dict", None)
        bilinear_indices, bilinear_weights = get_vision_bilinear_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.config.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens = get_vision_cu_seqlens(grid_thw, kwargs=kwargs)
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(bilinear_indices) * bilinear_weights[:, :, None]).sum(0)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        rotary_pos_emb = self.rotary_pos_emb(position_ids)
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        merged_hidden_states = self.merger(hidden_states)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )


class GuiPilotQwen3_5MoeModel(nn.Module):
    """Project-owned top-level Qwen model wrapper used by GUI VLA training."""

    def __init__(self, config: LocalQwen3_5MoeConfig):
        super().__init__()
        self.config = config
        self.visual = GuiPilotQwen3_5MoeVisionModel(config.vision_config)
        self.language_model = GuiPilotQwen3_5MoeTextModel(config.text_config)
        self.rope_deltas: torch.Tensor | None = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.language_model.embed_tokens = value

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError(
            "Direct Qwen model forward is disabled in GuiPilot local Qwen; "
            "use GuiVLAModel.forward or gui_vla_layerwise_forward"
        )

    def get_vision_position_ids(
            self,
            start_position: int,
            grid_thw: list[int] | torch.Tensor,
            temp_merge_size: int = 1,
            spatial_merge_size: int = 1,
            time_interval: int = 1,
            device: str | torch.device | None = None,
    ) -> torch.LongTensor:
        llm_grid_t = int(grid_thw[0].item()) // temp_merge_size
        llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
        llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size
        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_width = torch.arange(llm_grid_w, device=device) + start_position
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = position_width.repeat(llm_grid_h * llm_grid_t)
        position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
        position_temporal = position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
        return torch.stack([position_temporal, position_height, position_width], dim=0)

    def get_rope_index(
            self,
            input_ids: torch.LongTensor,
            mm_token_type_ids: torch.IntTensor,
            image_grid_thw: torch.LongTensor | None = None,
            video_grid_thw: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del kwargs
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda item: item[1]):
                group = list(group)
                input_type_group.append((key, group[0][0], group[-1][0] + 1))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos,
                        grid_thw,
                        1,
                        spatial_merge_size,
                        device=input_ids.device,
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += int(max(grid_thw[1], grid_thw[2]).item()) // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        return position_ids, torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)

    def get_video_features(
            self,
            pixel_values_videos: torch.FloatTensor,
            video_grid_thw: torch.LongTensor | None = None,
            **kwargs: Any,
    ) -> Any:
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_image_features(
            self,
            pixel_values: torch.FloatTensor,
            image_grid_thw: torch.LongTensor | None = None,
            **kwargs: Any,
    ) -> Any:
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required for Qwen native visual feature extraction")
        kwargs.pop("return_dict", None)
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output = self.visual(pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        vision_output.pooler_output = torch.split(vision_output.pooler_output, split_sizes)
        return vision_output

    def get_placeholder_mask(
            self,
            input_ids: torch.LongTensor | None,
            inputs_embeds: torch.FloatTensor,
            image_features: torch.FloatTensor | None = None,
            video_features: torch.FloatTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids is None:
            image_token = torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            video_token = torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            special_image_mask = (inputs_embeds == self.get_input_embeddings()(image_token)).all(-1)
            special_video_mask = (inputs_embeds == self.get_input_embeddings()(video_token)).all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if image_features is not None and inputs_embeds[image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}"
            )

        n_video_tokens = special_video_mask.sum()
        video_mask = special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if video_features is not None and inputs_embeds[video_mask].numel() != video_features.numel():
            raise ValueError(
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}"
            )
        return image_mask, video_mask

    def compute_3d_position_ids(
            self,
            input_ids: torch.Tensor | None,
            inputs_embeds: torch.Tensor | None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any | None = None,
            mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        past_key_values_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError("mm_token_type_ids is required when Qwen native multimodal grids are provided")
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal
        if can_compute_mrope and (self.rope_deltas is None or past_key_values_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        elif self.rope_deltas is not None and (past_key_values_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_key_values_length, past_key_values_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            position_ids = None
        return position_ids


class GuiPilotQwen3_5MoeForConditionalGeneration(nn.Module):
    """Project-owned Qwen conditional-generation shell for GUI VLA training."""

    def __init__(self, config: LocalQwen3_5MoeConfig):
        super().__init__()
        self.config = config
        self.model = GuiPilotQwen3_5MoeModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.set_input_embeddings(value)

    def resize_token_embeddings(self, new_num_tokens: int, **kwargs: Any) -> nn.Embedding:
        del kwargs
        old_embed = self.get_input_embeddings()
        old_head = self.lm_head
        hidden = old_embed.embedding_dim
        device = old_embed.weight.device
        dtype = old_embed.weight.dtype
        padding_idx = getattr(self.config.text_config, "pad_token_id", None)
        new_embed = nn.Embedding(new_num_tokens, hidden, padding_idx=padding_idx, device=device, dtype=dtype)
        new_head = nn.Linear(hidden, new_num_tokens, bias=False, device=device, dtype=dtype)
        if not old_embed.weight.is_meta:
            _init_resized_vocab_weights(new_embed.weight, self.config.text_config.initializer_range)
            _init_resized_vocab_weights(new_head.weight, self.config.text_config.initializer_range)
            rows = min(old_embed.num_embeddings, new_num_tokens)
            with torch.no_grad():
                new_embed.weight[:rows].copy_(old_embed.weight[:rows])
                new_head.weight[:rows].copy_(old_head.weight[:rows])
        self.set_input_embeddings(new_embed)
        self.lm_head = new_head
        self.config.text_config.vocab_size = new_num_tokens
        self.config.vocab_size = new_num_tokens
        self.config.payload["vocab_size"] = new_num_tokens
        self.config.payload["text_config"]["vocab_size"] = new_num_tokens
        self.config.text_config.payload["vocab_size"] = new_num_tokens
        return new_embed

    def get_video_features(self, pixel_values_videos: torch.FloatTensor, video_grid_thw: torch.LongTensor | None = None, **kwargs: Any) -> Any:
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: torch.LongTensor | None = None, **kwargs: Any) -> Any:
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError(
            "Direct Qwen forward is disabled in GuiPilot local Qwen; "
            "use GuiVLAModel.forward or gui_vla_layerwise_forward"
        )


def _init_resized_vocab_weights(weight: torch.Tensor, initializer_range: float) -> None:
    with torch.no_grad():
        weight.normal_(mean=0.0, std=float(initializer_range))


def build_local_qwen3_5_moe_for_conditional_generation(
        config: Any,
) -> Any:
    """按项目本地入口构造 Qwen3.5/3.6 MoE 条件生成模型。"""

    return GuiPilotQwen3_5MoeForConditionalGeneration(config)


def local_qwen3_5_moe_model_class() -> type:
    """Return the project-owned Qwen3.5/3.6 MoE model class boundary."""

    return GuiPilotQwen3_5MoeForConditionalGeneration


def build_local_qwen3_5_moe_from_model_path(
        model_path: str | Path,
        *,
        local_files_only: bool = True,
        attn_implementation: str | None = "flash_attention_2",
        experts_implementation: str | None = "grouped_mm",
) -> Any:
    """从本地 Qwen 目录构造模型结构，权重加载由训练 resident/store 流程负责。"""

    # config 由本地 JSON 解析得到，避免 AutoConfig 网络/缓存分发逻辑。
    config = load_qwen3_5_moe_config_from_local_json(
        model_path,
        local_files_only=local_files_only,
        attn_implementation=attn_implementation,
        experts_implementation=experts_implementation,
    )

    # 根据解析后的 config 创建模块图；init_empty_weights 外层可控制是否分配真实参数。
    return build_local_qwen3_5_moe_for_conditional_generation(config)
