from __future__ import annotations

# 本文件实现项目自有的 Qwen3.5/3.6 MoE 模型结构。
# 训练路径不再依赖 HuggingFace 的 Qwen 容器类，但仍复用通用配置协议、激活表和 MoE 装饰器。
import json
import copy
import itertools
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, cast

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.integrations.moe import grouped_mm_experts_forward
from transformers.modeling_outputs import BaseModelOutputWithPooling

from guipilot.models.qwen3_5_moe_runtime import qwen_create_causal_mask
from guipilot.models.qwen_vision_ops import (
    apply_flash_attn_vision_rotary,
    qwen_vision_position_embedding,
)

if TYPE_CHECKING:
    from guipilot.training.continuous_batch import QwenContinuousCache
    from guipilot.training.qwen_lora_resident_training import (
        QwenReadOnlyTrainingCache,
    )

QWEN_PRODUCTION_ATTENTION_IMPL = "flash_attention_2"
QWEN_PRODUCTION_EXPERTS_IMPL = "grouped_mm"

VisionMetadataCacheKey = tuple[
    tuple[str, int | None],
    tuple[tuple[int, ...], ...],
    int,
    int,
    int,
]


def _force_qwen_production_backend_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # 本地 Qwen 生产路径固定使用 flash-attn 全注意力和 grouped-mm MoE，不再从外部参数切换。
    payload["_attn_implementation"] = QWEN_PRODUCTION_ATTENTION_IMPL
    payload["_experts_implementation"] = QWEN_PRODUCTION_EXPERTS_IMPL
    return payload


try:
    # causal-conv1d 是线性注意力卷积状态更新的快速 CUDA 路径。
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    # 置空后在构造线性注意力层时硬失败，生产训练不提供慢速替代路径。
    causal_conv1d_fn = None
    causal_conv1d_update = None

try:
    # flash-linear-attention 提供 gated-delta rule 与 fused gated RMSNorm。
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )
except ImportError:
    # 置空后在构造线性注意力层时硬失败，生产训练不提供慢速替代路径。
    FusedRMSNormGated = None
    chunk_gated_delta_rule = None
    fused_recurrent_gated_delta_rule = None

try:
    # flash_attn_func 是文本 full attention 的生产 CUDA 接口；flash_attn_varlen_func 是 packed 视觉/补齐序列接口。
    from flash_attn import flash_attn_func, flash_attn_varlen_func
except ImportError:
    # 生产训练不允许 attention 回退到 HF/eager 路径；真正调用时会硬失败。
    flash_attn_func = None
    flash_attn_varlen_func = None

try:
    # PretrainedConfig 是通用配置协议，不代表这里继续使用 HF Qwen 模型实现。
    from transformers import PretrainedConfig
except ImportError as exc:
    raise RuntimeError(
        "transformers PretrainedConfig is required by the local Qwen config objects"
    ) from exc


class LocalQwen3_5MoeTextConfig(PretrainedConfig):
    """项目自有的 Qwen 文本主干配置。"""

    # model_type 用于区分顶层、文本和视觉三类配置。
    model_type = "qwen3_5_moe_text"

    def __init__(self, payload: dict[str, Any] | None = None, **kwargs: Any) -> None:
        # ------------------------------- 合并并保存文本配置 -------------------------------

        # 合并默认值后再解析，保证测试小配置也具备完整文本字段。
        payload = _merge_config_payload(_default_text_payload(), payload, kwargs)
        payload = _force_qwen_production_backend_payload(payload)
        # payload 保留完整配置副本，后续导出和后端字段同步都以它为源。
        self.payload = copy.deepcopy(payload)
        # PretrainedConfig 只接收通用字段，Qwen 私有字段由本类自己维护。
        super().__init__(**_pretrained_common_kwargs(payload))
        self.model_type = str(payload.get("model_type", "qwen3_5_moe_text"))
        self.feed_forward_kind = "dense" if self.model_type == "qwen3_5_text" else "moe"

        # ------------------------------- 文本主干基础结构 -------------------------------

        # vocab_size 是文本 embedding/lm_head 的词表行数。
        self.vocab_size = int(payload["vocab_size"])
        # hidden_size 是语言模型主干 hidden 维度 D。
        self.hidden_size = int(payload["hidden_size"])
        self.intermediate_size = int(payload.get("intermediate_size", payload["moe_intermediate_size"]))
        # num_hidden_layers 是 decoder layer 层数。
        self.num_hidden_layers = int(payload["num_hidden_layers"])
        # num_attention_heads 是 full attention 的 query head 数。
        self.num_attention_heads = int(payload["num_attention_heads"])
        # num_key_value_heads 是 full attention 的 key/value head 数。
        self.num_key_value_heads = int(payload["num_key_value_heads"])
        # hidden_act 是 MLP/MoE 专家激活函数名。
        self.hidden_act = str(payload["hidden_act"])
        # max_position_embeddings 是文本 RoPE 最大位置长度。
        self.max_position_embeddings = int(payload["max_position_embeddings"])
        # initializer_range 是新增权重初始化标准差。
        self.initializer_range = float(payload["initializer_range"])
        # rms_norm_eps 是 RMSNorm 数值稳定项。
        self.rms_norm_eps = float(payload["rms_norm_eps"])
        # use_cache 控制推理时是否启用 KV/recurrent cache。
        self.use_cache = bool(payload.get("use_cache", True))
        # tie_word_embeddings 表示 embedding 和 lm_head 是否共享权重；当前生产路径为 False。
        self.tie_word_embeddings = bool(payload.get("tie_word_embeddings", False))
        # rope_parameters 保存 RoPE/MRoPE 的 theta、rotary factor 等参数。
        self.rope_parameters = copy.deepcopy(payload["rope_parameters"])
        # attention_bias 控制 q/k/v/o projection 是否带 bias。
        self.attention_bias = bool(payload["attention_bias"])
        # attention_dropout 是 attention probability dropout。
        self.attention_dropout = float(payload["attention_dropout"])

        # ------------------------------- Linear Attention 结构 -------------------------------

        # head_dim 是每个 full attention head 的维度 Dh。
        self.head_dim = int(payload["head_dim"])
        # linear_conv_kernel_dim 是线性注意力 causal conv 的 kernel 长度。
        self.linear_conv_kernel_dim = int(payload["linear_conv_kernel_dim"])
        # linear_key_head_dim 是 gated-delta key/query 每个 head 的维度。
        self.linear_key_head_dim = int(payload["linear_key_head_dim"])
        # linear_value_head_dim 是 gated-delta value 每个 head 的维度。
        self.linear_value_head_dim = int(payload["linear_value_head_dim"])
        # linear_num_key_heads 是 gated-delta key/query head 数。
        self.linear_num_key_heads = int(payload["linear_num_key_heads"])
        # linear_num_value_heads 是 gated-delta value head 数。
        self.linear_num_value_heads = int(payload["linear_num_value_heads"])

        # ------------------------------- MoE 专家与路由结构 -------------------------------

        # moe_intermediate_size 是每个路由专家的中间维度 I。
        self.moe_intermediate_size = int(payload["moe_intermediate_size"])
        # shared_expert_intermediate_size 是共享专家 dense MLP 中间维度。
        self.shared_expert_intermediate_size = int(
            payload["shared_expert_intermediate_size"]
        )
        # num_experts_per_tok 是每个 token 路由到的专家数 top_k。
        self.num_experts_per_tok = int(payload["num_experts_per_tok"])
        # num_experts 是全部路由专家数量 E。
        self.num_experts = int(payload["num_experts"])
        if self.feed_forward_kind == "dense":
            self.moe_intermediate_size = self.shared_expert_intermediate_size = 0
            self.num_experts = self.num_experts_per_tok = 0
        # output_router_logits 控制是否导出 router logits。
        self.output_router_logits = bool(payload.get("output_router_logits", False))
        # router_aux_loss_coef 是 MoE 辅助 loss 系数。
        self.router_aux_loss_coef = float(payload.get("router_aux_loss_coef", 0.0))
        # pad/bos/eos token id 允许为 None。
        self.pad_token_id = payload.get("pad_token_id")
        self.bos_token_id = payload.get("bos_token_id")
        self.eos_token_id = payload.get("eos_token_id")
        # dtype 字段统一转成 torch.dtype，避免构造参数时遇到字符串。
        _normalize_runtime_config_fields(self, payload)
        # layer_types 决定每层使用 linear attention 还是 full attention。
        self.layer_types = tuple(str(item) for item in payload.get("layer_types", ()))
        # 注意力后端名称由 attention 模块读取；本地生产路径固定为 flash-attn。
        self._attn_implementation = QWEN_PRODUCTION_ATTENTION_IMPL
        # 专家后端名称由 MoE 装饰器读取；本地生产路径固定为 grouped-mm。
        self._experts_implementation = QWEN_PRODUCTION_EXPERTS_IMPL

    def to_dict(self) -> dict[str, Any]:
        # 导出副本，避免调用方修改返回值影响配置对象内部状态。
        output = copy.deepcopy(self.payload)
        # 确保导出配置带有明确的文本配置标识。
        output["model_type"] = self.model_type
        # 同步当前注意力后端，保证 checkpoint/config 能复现训练路径。
        output["_attn_implementation"] = self._attn_implementation
        # 同步当前专家后端。
        output["_experts_implementation"] = self._experts_implementation
        # tuple 不能直接作为稳定 JSON 结构，导出时转为 list。
        output["layer_types"] = list(self.layer_types)
        if self.feed_forward_kind == "dense":
            output["intermediate_size"] = self.intermediate_size
            for key in ("moe_intermediate_size", "shared_expert_intermediate_size", "num_experts",
                        "num_experts_per_tok", "router_aux_loss_coef", "output_router_logits"):
                output.pop(key, None)
        # 返回完整文本子配置。
        return output


class LocalQwen3_5MoeVisionConfig(PretrainedConfig):
    """项目自有的 Qwen 原生视觉塔配置。"""

    # model_type 用于标记该对象是视觉子配置。
    model_type = "qwen3_5_moe_vision"

    def __init__(self, payload: dict[str, Any] | None = None, **kwargs: Any) -> None:
        # ------------------------------- 合并并保存视觉配置 -------------------------------

        # 视觉默认值用于补齐 patch、merge、depth 等构图必需字段。
        payload = _merge_config_payload(_default_vision_payload(), payload, kwargs)
        payload = _force_qwen_production_backend_payload(payload)
        # 保存原始字段副本，便于后续导出配置。
        self.payload = copy.deepcopy(payload)
        # 只把通用字段交给 PretrainedConfig。
        super().__init__(**_pretrained_common_kwargs(payload))

        # ------------------------------- Patch 与视觉 Transformer 结构 -------------------------------

        # depth 是 Qwen 原生视觉 Transformer block 层数。
        self.depth = int(payload["depth"])
        # hidden_size 是视觉塔 hidden 维度 Dv。
        self.hidden_size = int(payload["hidden_size"])
        # hidden_act 是视觉 MLP 激活函数名。
        self.hidden_act = str(payload["hidden_act"])
        # intermediate_size 是视觉 MLP 中间维度 Iv。
        self.intermediate_size = int(payload["intermediate_size"])
        # num_heads 是视觉 attention head 数。
        self.num_heads = int(payload["num_heads"])
        # in_channels 通常为 RGB 三通道。
        self.in_channels = int(payload["in_channels"])
        # patch_size 是空间 patch 边长。
        self.patch_size = int(payload["patch_size"])
        # spatial_merge_size 是视觉 token 合并到语言 token 前的空间合并比例。
        self.spatial_merge_size = int(payload["spatial_merge_size"])
        # temporal_patch_size 是视频/图像时间维 patch 长度。
        self.temporal_patch_size = int(payload["temporal_patch_size"])
        # out_hidden_size 是视觉 merger 输出到语言主干的 hidden 维度。
        self.out_hidden_size = int(payload["out_hidden_size"])
        # num_position_embeddings 是视觉二维 position table 行数。
        self.num_position_embeddings = int(payload["num_position_embeddings"])
        # initializer_range 是视觉塔新增权重初始化标准差。
        self.initializer_range = float(payload["initializer_range"])
        # 规范化 dtype 字段，保持视觉塔参数创建逻辑统一。
        _normalize_runtime_config_fields(self, payload)
        # 视觉 attention 读取该字段确认 flash-attn 后端。
        self._attn_implementation = QWEN_PRODUCTION_ATTENTION_IMPL
        # 视觉塔不使用专家路由，但保留该字段以便三层配置同步。
        self._experts_implementation = QWEN_PRODUCTION_EXPERTS_IMPL

    def to_dict(self) -> dict[str, Any]:
        # 从 payload 副本导出，避免外部修改内部状态。
        output = copy.deepcopy(self.payload)
        # 明确写入视觉配置类型。
        output["model_type"] = self.model_type
        # 同步注意力后端字段。
        output["_attn_implementation"] = self._attn_implementation
        # 同步专家后端字段，保持与顶层/text 一致。
        output["_experts_implementation"] = self._experts_implementation
        # 返回完整视觉子配置。
        return output


class LocalQwen3_5MoeConfig(PretrainedConfig):
    """项目自有的 Qwen 顶层配置。"""

    # 顶层 model_type 与真实 config.json 保持一致，加载时用它校验模型类型。
    model_type = "qwen3_5_moe"
    # sub_configs 保留 PretrainedConfig 协议需要的子配置类型描述。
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
        # ------------------------------- 合并顶层配置与来源路径 -------------------------------

        # 顶层 payload 合并默认值，补齐视觉 token id、tie_word_embeddings 等全局字段。
        payload = _merge_config_payload(_default_top_payload(), payload, kwargs)
        payload = _force_qwen_production_backend_payload(payload)
        # model_path 记录本地模型目录，供日志、权重加载和 checkpoint 追踪来源。
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else Path(payload.get("model_path", ""))
        )
        # 未显式传入文本配置时，从顶层 JSON payload 读取。
        if text_config is None:
            text_config = payload.get("text_config", {})
        # 未显式传入视觉配置时，从顶层 JSON payload 读取。
        if vision_config is None:
            vision_config = payload.get("vision_config", {})
        architecture = str(payload.get("model_type", "qwen3_5_moe"))
        if architecture not in ("qwen3_5_moe", "qwen3_5"):
            raise ValueError(f"Unsupported Qwen architecture: {architecture!r}")
        if architecture == "qwen3_5" and isinstance(text_config, dict):
            text_config = dict(text_config)
            text_config["model_type"] = "qwen3_5_text"

        # ------------------------------- 构造文本与视觉子配置 -------------------------------

        # 文本子配置统一转换为项目本地配置对象。
        self.text_config = (
            text_config
            if isinstance(text_config, LocalQwen3_5MoeTextConfig)
            else LocalQwen3_5MoeTextConfig(text_config)
        )
        # 视觉子配置统一转换为项目本地配置对象。
        self.vision_config = (
            vision_config
            if isinstance(vision_config, LocalQwen3_5MoeVisionConfig)
            else LocalQwen3_5MoeVisionConfig(vision_config)
        )
        # payload 内嵌规范化后的文本配置，避免保留半解析状态。
        payload["text_config"] = self.text_config.to_dict()
        # payload 内嵌规范化后的视觉配置。
        payload["vision_config"] = self.vision_config.to_dict()
        # 保存完整顶层配置副本，词表扩展时会同步更新。
        self.payload = copy.deepcopy(payload)
        # 顶层只把通用字段交给 PretrainedConfig。
        super().__init__(**_pretrained_common_kwargs(payload))
        self.model_type = architecture

        # ------------------------------- 同步多模态协议字段 -------------------------------

        # architectures 保留导出时的模型架构标记。
        self.architectures = copy.deepcopy(payload.get("architectures", []))
        # image_token_id 是文本序列中当前图像 placeholder token。
        self.image_token_id = int(payload["image_token_id"])
        # video_token_id 是文本序列中当前视频 placeholder token。
        self.video_token_id = int(payload["video_token_id"])
        # vision_start_token_id 是 Qwen 原生视觉片段起始 token。
        self.vision_start_token_id = int(payload["vision_start_token_id"])
        # vision_end_token_id 是 Qwen 原生视觉片段结束 token。
        self.vision_end_token_id = int(payload["vision_end_token_id"])
        # tie_word_embeddings 顶层字段跟随文本配置，当前生产路径为 False。
        self.tie_word_embeddings = bool(payload.get("tie_word_embeddings", False))
        # 规范化顶层 dtype。
        _normalize_runtime_config_fields(self, payload)
        # 顶层后端字段统一覆盖 top/text/vision，避免三处配置跑出不同训练路径。
        _enforce_qwen_production_backend_fields(
            (self, self.text_config, self.vision_config)
        )
        # 顶层词表大小跟随文本 embedding 词表大小。
        self.vocab_size = self.text_config.vocab_size

    def to_dict(self) -> dict[str, Any]:
        # 从 payload 副本开始导出，避免外部修改内部状态。
        output = copy.deepcopy(self.payload)
        # 顶层模型类型必须保留，用于后续本地加载校验。
        output["model_type"] = self.model_type
        # Path 转字符串，保持 JSON 可序列化。
        output["model_path"] = str(self.model_path) if str(self.model_path) else ""
        # 文本子配置从本地对象导出，包含当前后端和 layer_types。
        output["text_config"] = self.text_config.to_dict()
        # 视觉子配置从本地对象导出，包含视觉塔结构字段。
        output["vision_config"] = self.vision_config.to_dict()
        # 同步当前注意力后端。
        output["_attn_implementation"] = self._attn_implementation
        # 同步当前专家后端。
        output["_experts_implementation"] = self._experts_implementation
        # 顶层词表大小以文本配置为准。
        output["vocab_size"] = self.text_config.vocab_size
        # 返回完整顶层配置。
        return output


def _default_text_payload() -> dict[str, Any]:
    # 默认文本配置对应 Qwen3.6-35B-A3B 的主干结构，用于缺字段兜底和小模型测试。
    return {
        # model_type 标明这是 Qwen MoE 文本子配置。
        "model_type": "qwen3_5_moe_text",
        # vocab_size 是 Qwen3.6 基座原生词表大小；GUI 特殊 token 会在 GuiVLAModel 中继续扩展。
        "vocab_size": 248320,
        # hidden_size=2048 是文本主干每个 token hidden state 的宽度。
        "hidden_size": 2048,
        # num_hidden_layers=40 是 Qwen3.6-35B-A3B 文本 decoder 层数。
        "num_hidden_layers": 40,
        # num_attention_heads=16 是 full attention 层的 query head 数。
        "num_attention_heads": 16,
        # num_key_value_heads=2 表示 full attention 使用 GQA，KV head 少于 query head。
        "num_key_value_heads": 2,
        # hidden_act=silu 用于文本 MLP、MoE 专家和线性注意力内部激活。
        "hidden_act": "silu",
        # max_position_embeddings 是文本 RoPE 的默认最大位置表长度。
        "max_position_embeddings": 32768,
        # initializer_range 是新增参数沿用的 Qwen 初始化标准差。
        "initializer_range": 0.02,
        # rms_norm_eps 是 RMSNorm 数值稳定项。
        "rms_norm_eps": 1e-6,
        # use_cache=True 表示推理时默认允许 KV/recurrent cache。
        "use_cache": True,
        # Qwen3.6 这里不共享 embedding 和 lm_head 权重。
        "tie_word_embeddings": False,
        # rope_parameters 控制 MRoPE/文本 RoPE 的频率和旋转比例。
        "rope_parameters": {
            # rope_theta 是 RoPE 频率底数。
            "rope_theta": 10000.0,
            # partial_rotary_factor=0.25 表示每个 head 只有 1/4 维度参与旋转。
            "partial_rotary_factor": 0.25,
            # default 表示标准 RoPE 类型，不启用 YaRN/longrope 等扩展。
            "rope_type": "default",
        },
        # attention_bias=False 表示 q/k/v/o projection 默认不带 bias。
        "attention_bias": False,
        # attention_dropout=0 表示训练 attention 概率不做 dropout。
        "attention_dropout": 0.0,
        # head_dim=256，所以 full attention query 总宽度为 16*256=4096，再由 gate 调制回 hidden。
        "head_dim": 256,
        # linear_conv_kernel_dim 是 linear attention 输入 qkv 前的 causal depthwise conv 窗口。
        "linear_conv_kernel_dim": 4,
        # linear_key_head_dim 是 gated-delta query/key 每个 head 的维度。
        "linear_key_head_dim": 128,
        # linear_value_head_dim 是 gated-delta value 每个 head 的维度。
        "linear_value_head_dim": 128,
        # linear_num_key_heads 是 gated-delta query/key head 数。
        "linear_num_key_heads": 16,
        # linear_num_value_heads 是 gated-delta value head 数。
        "linear_num_value_heads": 32,
        # moe_intermediate_size 是每个路由专家的 hidden -> intermediate 宽度。
        "moe_intermediate_size": 512,
        # shared_expert_intermediate_size 是每层共享专家的中间宽度。
        "shared_expert_intermediate_size": 512,
        # num_experts_per_tok=8 表示每个 token 路由到 top-8 专家。
        "num_experts_per_tok": 8,
        # num_experts=256 是每层 MoE 的路由专家总数。
        "num_experts": 256,
        # output_router_logits=False 表示默认不把 router logits 放入输出对象。
        "output_router_logits": False,
        # router_aux_loss_coef 是 MoE 负载均衡辅助 loss 系数。
        "router_aux_loss_coef": 0.001,
        # Qwen3.6 layer pattern: 每 4 层中前 3 层 linear attention，第 4 层 full attention。
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
        * 10,
        # pad/bos/eos 由 tokenizer 或外部训练样本决定，本地默认保持 None。
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
    }


def _default_vision_payload() -> dict[str, Any]:
    # 默认视觉配置对应 Qwen 原生视觉塔，用于构造当前高保真图像分支。
    return {
        # model_type 标明这是 Qwen 原生视觉塔子配置。
        "model_type": "qwen3_5_moe_vision",
        # depth=27 是 Qwen3.6 原生视觉 Transformer block 数。
        "depth": 27,
        # hidden_size=1152 是视觉 token hidden 维度 Dv。
        "hidden_size": 1152,
        # gelu_pytorch_tanh 是 Qwen 视觉 MLP 使用的 GELU 近似实现。
        "hidden_act": "gelu_pytorch_tanh",
        # intermediate_size=4304 是视觉 MLP 的扩展维度 Iv。
        "intermediate_size": 4304,
        # num_heads=16，所以视觉 attention 每个 head 维度为 1152/16=72。
        "num_heads": 16,
        # in_channels=3 表示 Qwen 原生视觉塔输入 RGB patch。
        "in_channels": 3,
        # patch_size=16 表示空间上每 16x16 像素形成一个 patch。
        "patch_size": 16,
        # spatial_merge_size=2 表示 2x2 个视觉 token merge 成一个语言侧视觉 token。
        "spatial_merge_size": 2,
        # temporal_patch_size=2 表示视频/图像时间维每 2 帧合成一个 3D patch；单图通常由预处理补齐。
        "temporal_patch_size": 2,
        # The fallback matches the 3.6 text width; loaded models provide their own value.
        "out_hidden_size": 2048,
        # num_position_embeddings=2304，对应 48x48 二维视觉位置表。
        "num_position_embeddings": 2304,
        # initializer_range 是视觉塔新增参数初始化标准差。
        "initializer_range": 0.02,
    }


def _default_top_payload() -> dict[str, Any]:
    # 顶层默认配置保存多模态 token id，并嵌入 text/vision 两个子配置。
    return {
        # architectures 与 Qwen 原 config.json 保持兼容，导出时可识别条件生成模型形态。
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        # model_type 是顶层 Qwen3.5/3.6 MoE 配置标识。
        "model_type": "qwen3_5_moe",
        # image_token_id 是文本序列中被当前图像 embedding 替换的 placeholder。
        "image_token_id": 248056,
        # video_token_id 是文本序列中被当前视频 embedding 替换的 placeholder。
        "video_token_id": 248057,
        # vision_start_token_id 标记原生视觉片段开始。
        "vision_start_token_id": 248053,
        # vision_end_token_id 标记原生视觉片段结束。
        "vision_end_token_id": 248054,
        # 顶层同样声明不共享 embedding/lm_head 权重。
        "tie_word_embeddings": False,
        # text_config 内嵌 Qwen3.6-35B-A3B 文本主干默认配置。
        "text_config": _default_text_payload(),
        # vision_config 内嵌 Qwen 原生视觉塔默认配置。
        "vision_config": _default_vision_payload(),
    }


def _merge_config_payload(
    defaults: dict[str, Any],
    payload: dict[str, Any] | None,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    # defaults 先深拷贝，避免 payload 覆盖时污染默认配置。
    merged = copy.deepcopy(defaults)
    # payload 来自 config.json 或测试输入，优先级高于默认值。
    if payload is not None:
        merged.update(copy.deepcopy(payload))
    # kwargs 是构造函数显式传入参数，优先级最高。
    if kwargs:
        merged.update(copy.deepcopy(kwargs))
    # 返回独立的合并结果。
    return merged


def _pretrained_common_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    # common_keys 只列出 PretrainedConfig 稳定支持的通用字段。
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
    # Qwen 私有字段由本地配置对象维护，不传给 PretrainedConfig。
    return {key: copy.deepcopy(payload[key]) for key in common_keys if key in payload}


def _normalize_runtime_config_fields(
    config: PretrainedConfig, payload: dict[str, Any]
) -> None:
    # dtype_value 兼容 dtype、torch_dtype 和基类已有 dtype 三种来源。
    dtype_value = payload.get(
        "dtype", payload.get("torch_dtype", getattr(config, "dtype", None))
    )
    # 未指定 dtype 时保持默认行为。
    if dtype_value is not None:
        # 指定 dtype 时统一转成 torch.dtype，供参数构造直接使用。
        config.dtype = _torch_dtype_from_config(dtype_value)


def _torch_dtype_from_config(value: object) -> torch.dtype:
    # 已经是 torch.dtype 时直接返回。
    if isinstance(value, torch.dtype):
        return value
    # 配置文件里可能写成 torch.bfloat16，这里统一成小写短名。
    normalized = str(value).removeprefix("torch.").lower()
    # mapping 限定当前训练路径明确支持的 dtype。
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
    # 不支持的 dtype 直接报错，避免后续隐式转换出错。
    if normalized not in mapping:
        raise ValueError(f"Unsupported Qwen config dtype: {value!r}")
    # 返回标准 torch.dtype。
    return mapping[normalized]


def _enforce_qwen_production_backend_fields(
        configs: tuple[
            LocalQwen3_5MoeConfig
            | LocalQwen3_5MoeTextConfig
            | LocalQwen3_5MoeVisionConfig,
            ...,
        ],
) -> None:
    # 后端字段必须同时写入配置属性和 payload，保证运行时读取与导出配置一致。
    for config in configs:
        # 每个 config 可能是 top/text/vision 中任意一个本地配置对象。
        for key, value in (
            ("_attn_implementation", QWEN_PRODUCTION_ATTENTION_IMPL),
            ("_experts_implementation", QWEN_PRODUCTION_EXPERTS_IMPL),
        ):
            # 属性供 attention/MoE 模块运行时读取。
            setattr(config, key, value)
            # payload 供 to_dict、日志和 checkpoint 配置导出读取。
            payload = getattr(config, "payload", None)
            if isinstance(payload, dict):
                payload[key] = value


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

    # Dispatch by architecture, never by the model's marketing version string.
    from guipilot.models.backbone import BACKBONE_ADAPTERS, ModelSpec
    if payload.get("model_type") not in BACKBONE_ADAPTERS:
        raise ValueError(f"Unsupported Qwen model_type: {payload.get('model_type')!r}")
    model_spec = ModelSpec.from_payload(payload)
    payload = copy.deepcopy(payload)
    payload["text_config"]["layer_types"] = list(model_spec.layer_types)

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
) -> LocalQwen3_5MoeConfig:
    """从本地 config.json 构造 Qwen3.5/3.6 MoE 配置对象。"""

    # local_config 是项目内本地配置对象。
    local_config = load_local_qwen3_5_moe_config(
        model_path, local_files_only=local_files_only
    )

    # 训练后端显式写入 top/text/vision 三层配置。
    _enforce_qwen_production_backend_fields(
        (local_config, local_config.text_config, local_config.vision_config)
    )
    # 返回已完成后端同步的项目内本地 config。
    return local_config


def _qwen_vision_bilinear_indices_and_weights(
    grid_thw: torch.Tensor,
    *,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # side 是视觉位置 embedding 原始方形网格边长。
    side = int(num_grid_per_side)

    # merge_size 是 Qwen 原生视觉塔的空间合并步长。
    merge_size = int(spatial_merge_size)

    # device 跟随 grid_thw，保证索引和权重直接可用于当前视觉塔设备。
    device = grid_thw.device

    # idx_parts 按四个双线性角点分别累积每个图像/视频片段的索引。
    idx_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]

    # weight_parts 按四个双线性角点分别累积每个图像/视频片段的权重。
    weight_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]

    # grid_thw 每行是一个视觉片段的 [T, H, W] patch 网格。
    for temporal, height, width in grid_thw.tolist():
        # temporal/height/width 转成 Python int，便于 reshape 和 repeat 计算。
        temporal, height, width = int(temporal), int(height), int(width)

        # h_grid 把当前高度网格线性映射到原始位置表坐标。
        h_grid = torch.linspace(0, side - 1, height, device=device)

        # w_grid 把当前宽度网格线性映射到原始位置表坐标。
        w_grid = torch.linspace(0, side - 1, width, device=device)

        # h_floor 是高度方向左/上角点坐标。
        h_floor = h_grid.int()

        # w_floor 是宽度方向左/上角点坐标。
        w_floor = w_grid.int()

        # h_ceil 是高度方向右/下角点坐标，边界处钳制到 side-1。
        h_ceil = (h_floor + 1).clamp(max=side - 1)

        # w_ceil 是宽度方向右/下角点坐标，边界处钳制到 side-1。
        w_ceil = (w_floor + 1).clamp(max=side - 1)

        # h_frac 是高度方向插值小数部分。
        h_frac = h_grid - h_floor

        # w_frac 是宽度方向插值小数部分。
        w_frac = w_grid - w_floor

        # h_floor_offset 把二维表行号转成一维位置表 offset。
        h_floor_offset = h_floor * side

        # h_ceil_offset 把二维表行号转成一维位置表 offset。
        h_ceil_offset = h_ceil * side

        # corner_indices 保存左上、右上、左下、右下四个角点的一维位置表索引。
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]

        # corner_weights 保存四个角点的双线性插值权重。
        corner_weights = [
            ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
            ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
            (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
            (h_frac[:, None] * w_frac[None, :]).flatten(),
        ]

        # h_idx 按空间合并块重排高度索引，匹配 patch merger 前的 token 顺序。
        h_idx = torch.arange(height, device=device).view(
            height // merge_size, merge_size
        )

        # w_idx 按空间合并块重排宽度索引。
        w_idx = torch.arange(width, device=device).view(width // merge_size, merge_size)

        # reorder 把原始 H*W 顺序改成 Qwen merge block 顺序，并复制到 temporal 帧。
        reorder = (
            (h_idx[:, :, None, None] * width + w_idx[None, None, :, :])
            .transpose(1, 2)
            .flatten()
            .repeat(temporal)
        )

        # 四个角点分别按 reorder 收集索引和权重。
        for corner_index in range(4):
            # 当前角点位置索引追加到累积列表。
            idx_parts[corner_index].append(corner_indices[corner_index][reorder])
            # 当前角点插值权重追加到累积列表。
            weight_parts[corner_index].append(corner_weights[corner_index][reorder])

    # bilinear_indices: [4, S_total]，四个角点各一行。
    bilinear_indices = torch.stack([torch.cat(parts) for parts in idx_parts])

    # bilinear_weights: [4, S_total]，与 indices 对齐。
    bilinear_weights = torch.stack([torch.cat(parts) for parts in weight_parts])

    # 返回本地计算的视觉位置插值索引和权重。
    return bilinear_indices, bilinear_weights


def _qwen_vision_position_ids(
    grid_thw: torch.Tensor,
    spatial_merge_size: int | torch.Tensor,
) -> torch.Tensor:
    # device 跟随 grid_thw，确保后续 RoPE 表在同一设备上索引。
    device = grid_thw.device

    # spatial_merge_size 支持 int 或按图像提供的 tensor。
    if isinstance(spatial_merge_size, int):
        # int 形式扩展为每个视觉片段一个 merge size。
        spatial_merge_size = torch.tensor([spatial_merge_size], device=device).expand(
            len(grid_thw)
        )

    # position_parts 收集每个视觉片段的 [S_i, 2] row/col 位置。
    position_parts: list[torch.Tensor] = []

    # 同步遍历每个视觉片段的 grid 和对应 merge size。
    for grid, merge_size_value in zip(grid_thw.tolist(), spatial_merge_size.tolist()):
        # temporal/height/width 是当前视觉片段的 patch 网格。
        temporal, height, width = (int(grid[0]), int(grid[1]), int(grid[2]))

        # merge_size_value 是当前片段使用的空间合并步长。
        merge_size = int(merge_size_value)

        # hpos_ids: [H, W]，每个 patch 的高度坐标。
        hpos_ids = torch.arange(height, device=device).unsqueeze(1).expand(-1, width)

        # hpos_ids 按 merge block 顺序重排成 [H*W]。
        hpos_ids = (
            hpos_ids.reshape(
                height // merge_size,
                merge_size,
                width // merge_size,
                merge_size,
            )
            .transpose(1, 2)
            .flatten()
        )

        # wpos_ids: [H, W]，每个 patch 的宽度坐标。
        wpos_ids = torch.arange(width, device=device).unsqueeze(0).expand(height, -1)

        # wpos_ids 按 merge block 顺序重排成 [H*W]。
        wpos_ids = (
            wpos_ids.reshape(
                height // merge_size,
                merge_size,
                width // merge_size,
                merge_size,
            )
            .transpose(1, 2)
            .flatten()
        )

        # 当前片段 position_ids: [T*H*W, 2]，时间帧复用同一空间位置表。
        position_parts.append(
            torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(temporal, 1)
        )

    # 拼接全部图像/视频片段，得到 packed 视觉 token 的位置表。
    # [S_total, 2]
    return torch.cat(position_parts, dim=0)


def _qwen_vision_cu_seqlens(
    grid_thw: torch.Tensor,
) -> torch.Tensor:
    # 每个时间帧是一段视觉 attention 序列，长度为 H*W。
    # 示例 1: grid_thw=[[2, 3, 4]] 表示 T=2、H=3、W=4，
    # 每帧 12 个 token，因此 per_frame_lengths=[12, 12]，cu_seqlens=[0, 12, 24]。
    # 示例 2: grid_thw=[[1, 2, 2], [2, 3, 3]] 表示三段帧序列长度 [4, 9, 9]，
    # cu_seqlens=[0, 4, 13, 22]，flash-attn 据此得到 packed token 的帧边界。
    per_frame_lengths = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    )

    # 累加得到每段视觉序列的右边界，dtype 与 flash attention cu_seqlens 约定一致。
    cu_seqlens = per_frame_lengths.cumsum(dim=0, dtype=torch.int32)

    # 左侧补 0，得到 packed cu_seqlens。
    return F.pad(cu_seqlens, (1, 0), value=0)


class GuiPilotQwen3_5MoeRMSNorm(nn.Module):
    """项目自有的 Qwen RMSNorm，保持 Qwen3.5-MoE 的 1+weight 语义。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        # 初始化 nn.Module，确保 weight 参数能被 PyTorch 注册。
        super().__init__()
        # eps 防止均方归一化时除零。
        self.eps = eps
        # Qwen3.5-MoE 的 RMSNorm 权重以 0 初始化，forward 中使用 1 + weight。
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]，按最后一维计算 RMS 并保持原形状。
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 归一化先转 float32，避免 bf16/fp16 下均方统计精度不足。
        output = self._norm(x.float())
        # 使用 1 + weight 保持 Qwen 原始 RMSNorm 参数语义。
        output = output * (1.0 + self.weight.float())
        # 输出 dtype 恢复到输入 dtype，兼容 bf16 训练。
        return output.type_as(x)

    def extra_repr(self) -> str:
        # extra_repr 让打印模型结构时能看到权重形状和 eps。
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class GuiPilotQwen3_5MoeTextRotaryEmbedding(nn.Module):
    """项目自有的文本 RoPE/MRoPE 模块。"""

    # inv_freq 是 RoPE 频率表，注册为 buffer 后会跟随设备移动。
    inv_freq: torch.Tensor

    def __init__(
        self, config: LocalQwen3_5MoeTextConfig, device: torch.device | None = None
    ) -> None:
        # ------------------------------- 初始化 RoPE 配置 -------------------------------

        # 初始化 nn.Module，确保 buffer 能正确注册。
        super().__init__()

        # max_seq_len_cached 保留与 Qwen 原实现兼容的最大上下文长度字段。
        self.max_seq_len_cached = config.max_position_embeddings

        # original_max_seq_len 用于记录原始上下文长度，当前默认 RoPE 不动态扩展。
        self.original_max_seq_len = config.max_position_embeddings

        # config 保存 RoPE 参数、head_dim 和 mrope_section。
        self.config = config

        # rope_type 当前只允许 default，避免未实现的 RoPE 变体静默进入训练。
        self.rope_type = self.config.rope_parameters["rope_type"]

        if self.rope_type != "default":
            raise ValueError(f"Unsupported local Qwen RoPE type: {self.rope_type}")

        # ------------------------------- 构造并注册频率 Buffer -------------------------------

        # inv_freq: [D_rope/2]，attention_scaling 默认 RoPE 为 1.0。
        inv_freq, self.attention_scaling = self.compute_default_rope_parameters(
            config, device
        )

        # inv_freq 不作为 checkpoint 参数保存，跟随 config 可重新生成。
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # original_inv_freq 保留初始频率表，便于未来支持 dynamic rope 时恢复。
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

        # ------------------------------- 保存 MRoPE 频率分区 -------------------------------

        # mrope_section 控制 T/H/W 三个维度的频率交错方式。
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(
        config: LocalQwen3_5MoeTextConfig,
        device: torch.device | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        # ------------------------------- 解析默认 RoPE 参数 -------------------------------

        # 默认 RoPE 不依赖 seq_len，这里删除参数避免误用。
        del seq_len

        # base 是 RoPE theta，决定频率衰减尺度。
        base = config.rope_parameters["rope_theta"]

        # partial_rotary_factor 决定每个 head 里参与旋转的位置维度比例。
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)

        # head_dim 优先读取显式配置，缺失时由 hidden_size / num_heads 推导。
        head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )

        # dim 是实际参与 RoPE 的维度。
        dim = int(head_dim * partial_rotary_factor)

        # ------------------------------- 生成逆频率表 -------------------------------

        # inv_freq: [dim/2]，用于 position_ids 与频率相乘生成相位。
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(
                    device=device, dtype=torch.float
                )
                / dim
            )
        )

        # 默认 RoPE 不做额外 attention scaling。
        return inv_freq, 1.0

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # ------------------------------- 统一三轴 Position 布局 -------------------------------

        # position_ids 为 [B, T] 时扩展成 [3, B, T]，对应 MRoPE 的 T/H/W 三轴。
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        # ------------------------------- 扩展频率与位置矩阵 -------------------------------

        # inv_freq_expanded: [3, B, D_rope/2, 1]，准备与 position_ids 做矩阵乘。
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
            .to(x.device)
        )

        # position_ids_expanded: [3, B, 1, T]，与频率相乘得到每个 token 的相位。
        position_ids_expanded = position_ids[:, :, None, :].float()

        # ------------------------------- 计算 MRoPE Cos/Sin -------------------------------

        # RoPE 计算强制 float32，避免低精度三角函数造成位置误差。
        with torch.autocast(device_type=x.device.type, enabled=False):

            # freqs: [3, B, T, D_rope/2]，三轴位置分别得到频率相位。
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(2, 3)

            # 按 Qwen MRoPE 规则把 H/W 频率交错写入 T 轴频率布局。
            freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)

            # emb: [B, T, D_rope]，复制一份频率以匹配 rotate_half 形式。
            emb = torch.cat((freqs, freqs), dim=-1)

            # cos: [B, T, D_rope]，供 attention q/k 旋转。
            cos = emb.cos() * self.attention_scaling

            # sin: [B, T, D_rope]，供 attention q/k 旋转。
            sin = emb.sin() * self.attention_scaling

        # ------------------------------- 恢复模型计算精度 -------------------------------

        # cos/sin 恢复输入 dtype，减少后续 attention 显存。
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def apply_interleaved_mrope(
        freqs: torch.Tensor, mrope_section: list[int]
    ) -> torch.Tensor:
        # ------------------------------- 初始化 Temporal 基础布局 -------------------------------

        # freqs_t 以 T 轴频率作为基础布局，形状 [B, T, D_rope/2]。
        freqs_t = freqs[0].clone()

        # ------------------------------- 写入 Height/Width 频率槽 -------------------------------

        # H/W 两个轴按 Qwen 的 interleaved 规则写入指定频率槽。
        for dim, offset in enumerate((1, 2), start=1):
            # length 限定当前轴需要覆盖的频率范围。
            length = mrope_section[dim] * 3

            # idx 每隔 3 个位置取一次，对应 T/H/W 交错布局。
            idx = slice(offset, length, 3)

            # 将 H 或 W 轴频率写入 T 基础布局。
            freqs_t[..., idx] = freqs[dim, ..., idx]

        # ------------------------------- 返回交错频率 -------------------------------

        # 返回交错后的 MRoPE 频率。
        return freqs_t


def _apply_mask_to_padding_states(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    # attention_mask 非空且 batch/seq 都大于 1 时，按 padding mask 清零隐藏状态。
    if (
        attention_mask is not None
        and attention_mask.shape[1] > 1
        and attention_mask.shape[0] > 1
    ):
        # 保存 dtype，mask 后恢复，避免 bool/int mask 改变计算 dtype。
        dtype = hidden_states.dtype

        # hidden_states: [B, T, D]，attention_mask: [B, T] 广播到最后一维。
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    # 没有 padding 或单样本 decode 时直接返回原状态。
    return hidden_states


class GuiPilotQwen3_5MoeCausalConv1d(nn.Conv1d):
    """通过标准 Module Forward 调用 causal-conv1d CUDA Kernel。"""

    def __init__(
            self,
            channels: int,
            kernel_size: int,
            *,
            activation: str,
    ) -> None:
        # 参数布局保持为 conv1d.weight=[channels, 1, kernel]，兼容现有模型权重名称和形状。
        super().__init__(
            in_channels=channels,
            out_channels=channels,
            bias=False,
            kernel_size=kernel_size,
            groups=channels,
            padding=kernel_size - 1,
        )

        # 生产路径只允许 causal-conv1d 的 Chunk 与单 Token Update Kernel。
        if causal_conv1d_fn is None or causal_conv1d_update is None:
            raise RuntimeError(
                "Qwen linear attention requires causal-conv1d CUDA operators"
            )

        # activation 是 causal-conv1d Kernel 内执行的门控激活名称。
        self.activation = activation

        # chunk_kernel 处理多 Token Prefill；调用 self(...) 时仍会先触发 Module Forward Pre-Hook。
        self.chunk_kernel = cast(Callable[..., torch.Tensor], causal_conv1d_fn)

        # update_kernel 处理带历史 Conv State 的单 Token Decode。
        self.update_kernel = cast(Callable[..., torch.Tensor], causal_conv1d_update)

    def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # state 非空表示单 Token 增量路径；Kernel 会原位滚动调用方提供的工作状态。
        if state is not None:
            if int(hidden_states.shape[-1]) != 1:
                raise ValueError(
                    "causal-conv1d state update requires exactly one input token"
                )

            return self.update_kernel(
                hidden_states,
                state,
                self.weight.squeeze(1),
                self.bias,
                self.activation,
            )

        # 多 Token 路径使用 fused causal convolution，输出时间长度与输入一致。
        return self.chunk_kernel(
            x=hidden_states,
            weight=self.weight.squeeze(1),
            bias=self.bias,
            activation=self.activation,
            seq_idx=None,
        )


class GuiPilotQwen3_5MoeGatedDeltaNet(nn.Module):
    """项目自有的 Qwen gated-delta 线性注意力层。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int) -> None:
        # ------------------------------- 初始化层身份与维度 -------------------------------

        # 初始化 nn.Module，确保所有投影层和状态参数被注册。
        super().__init__()

        # hidden_size 是输入/输出 token hidden 维度 D。
        self.hidden_size = config.hidden_size

        # num_v_heads 是 value/recurrent state 的 head 数。
        self.num_v_heads = config.linear_num_value_heads

        # num_k_heads 是 key/query 原始 head 数。
        self.num_k_heads = config.linear_num_key_heads

        # head_k_dim 是每个 key/query head 的维度 K。
        self.head_k_dim = config.linear_key_head_dim

        # head_v_dim 是每个 value head 的维度 V。
        self.head_v_dim = config.linear_value_head_dim

        # key_dim 是全部 key/query head 展平后的维度。
        self.key_dim = self.head_k_dim * self.num_k_heads

        # value_dim 是全部 value head 展平后的维度。
        self.value_dim = self.head_v_dim * self.num_v_heads

        # conv_kernel_size 控制 causal depthwise conv 的历史窗口。
        self.conv_kernel_size = config.linear_conv_kernel_dim

        # layer_idx 用于从 KV/linear cache 中读取本层状态。
        self.layer_idx = layer_idx

        # activation 传给 causal_conv1d fast path。
        self.activation = config.hidden_act

        # act 保留本地激活函数引用，后续扩展时可直接使用。
        self.act = ACT2FN[config.hidden_act]

        # layer_norm_epsilon 传给 gated RMSNorm。
        self.layer_norm_epsilon = config.rms_norm_eps

        # conv_dim 对应 q/k/v 拼接后的 depthwise conv 通道数。
        self.conv_dim = self.key_dim * 2 + self.value_dim

        # conv1d 对 q/k/v 拼接通道做 causal depthwise conv。
        # groups=self.conv_dim 让每个输入通道对应一个独立卷积组：
        # - in_channels=out_channels=groups=conv_dim；
        # - 每个 q/k/v 通道只沿时间维使用自己的 kernel；
        # - 不同通道之间不会在 Conv1d 内互相混合。
        # 自定义 Module Forward 内调用 fused Kernel，保证 conv1d.weight 的参数 H2D 由永久 Hook 触发。
        self.conv1d = GuiPilotQwen3_5MoeCausalConv1d(
            self.conv_dim,
            self.conv_kernel_size,
            activation=self.activation,
        )

        # dt_bias 参与衰减门 g 的时间步离散化。
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        # A 初始化为正数后取 log，forward 中再 exp 回正衰减系数。
        a = torch.empty(self.num_v_heads).uniform_(0, 16)

        # A_log 是可训练衰减参数。
        self.A_log = nn.Parameter(torch.log(a))

        # ------------------------------- 校验并绑定生产 CUDA 算子 -------------------------------

        if FusedRMSNormGated is None:
            raise RuntimeError(
                "Qwen linear attention requires flash-linear-attention FusedRMSNormGated"
            )
        if chunk_gated_delta_rule is None or fused_recurrent_gated_delta_rule is None:
            raise RuntimeError(
                "Qwen linear attention requires flash-linear-attention gated-delta operators"
            )

        # norm 使用 flash-linear-attention 的 fused RMSNormGated，生产路径不提供本地 fallback。
        # Follow the module's construction device. Explicitly choosing CUDA here
        # would allocate real GPU weights even inside a meta-only shape audit.
        norm_device = self.dt_bias.device
        norm_dtype = (
            _torch_dtype_from_config(config.dtype)
            if config.dtype is not None
            else torch.get_default_dtype()
        )
        self.norm = FusedRMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=self.activation,
            device=norm_device,
            dtype=norm_dtype,
        )

        # out_proj 将 [B, T, value_dim] 投回模型 hidden_size。
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        # chunk_gated_delta_rule 处理训练/prefill 的多 token 线性注意力。
        self.chunk_gated_delta_rule = cast(
            Callable[..., tuple[torch.Tensor, torch.Tensor]],
            chunk_gated_delta_rule,
        )

        # recurrent_gated_delta_rule 处理带历史状态的单 token decode。
        self.recurrent_gated_delta_rule = cast(
            Callable[..., tuple[torch.Tensor, torch.Tensor]],
            fused_recurrent_gated_delta_rule,
        )

        # ------------------------------- 构造输入与输出投影 -------------------------------

        # in_proj_qkv: [D] -> [K + K + V]，生成线性注意力的 q/k/v 基础通道。
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )

        # in_proj_z 生成 gated RMSNorm 的 value gate。
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)

        # in_proj_b 生成 beta 写入强度。
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        # in_proj_a 生成 g 衰减门的输入。
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ------------------------------- 准备输入与历史状态 -------------------------------

        # hidden_states: [B, T, D]，先根据 padding mask 清零无效 token。
        hidden_states = _apply_mask_to_padding_states(hidden_states, attention_mask)

        # batch_size 是 B，seq_len 是当前 step 输入 token 数 T。
        batch_size, seq_len, _ = hidden_states.shape

        # read_only_cache 只出现在训练 Suffix：读取 Committed Prefix State，但不推进该 Base State。
        read_only_cache = (
            cast("QwenReadOnlyTrainingCache", cache_params)
            if (
                cache_params is not None
                and bool(getattr(cache_params, "read_only_training_cache", False))
            )
            else None
        )

        # Prefix-VJP replay uses a functional cache: even a one-token delta
        # must expose the updated conv state as an autograd output.  The normal
        # inference/training fast path keeps using the in-place update kernel.
        differentiable_transition_cache = bool(
            getattr(cache_params, "differentiable_transition_cache", False)
        )

        # use_precomputed_states 表示 cache 中已有本层 conv/recurrent 历史。
        use_precomputed_states = (
            cache_params is not None and cache_params.has_previous_state(self.layer_idx)
        )

        # conv_state/recurrent_state 仅在确认 cache 已有本层历史后绑定。
        conv_state: torch.Tensor | None = None
        recurrent_state: torch.Tensor | None = None

        # 有历史状态时，从 cache 中取出本层 conv_state 和 recurrent_state。
        if use_precomputed_states:
            if cache_params is None:
                raise RuntimeError("precomputed linear state requires cache_params")
            conv_state = cache_params.layers[self.layer_idx].conv_states
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

        # projected_qkv: [B, T, K+K+V] -> [B, K+K+V, T]，保留未卷积值供 Safe Boundary 捕获。
        projected_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)

        # mixed_qkv 初始引用当前 Suffix 投影，后续加入历史窗口并执行 Causal Conv。
        mixed_qkv = projected_qkv

        # z: [B, T, value_dim] -> [B, T, Hv, V]，作为 gated RMSNorm 的 gate。
        z = self.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, -1, self.head_v_dim
        )

        # b: [B, T, Hv]，后续 sigmoid 得到 beta，用于控制当前 value 写入 recurrent state 的强度。
        b = self.in_proj_b(hidden_states)

        # a: [B, T, Hv]，后续与 A_log/dt_bias 组合得到衰减 g。
        a = self.in_proj_a(hidden_states)

        # ------------------------------- 更新 Causal Conv 历史 -------------------------------

        # 单 Token 且有历史时，使用 Conv State 增量更新路径。
        if (
                use_precomputed_states
                and seq_len == 1
                and not differentiable_transition_cache
        ):
            if conv_state is None:
                raise RuntimeError("single-token linear update requires conv_state")

            # Read-only Wrapper 返回私有 Conv State；可写 Cache 返回 Store View 并由 Kernel 原位推进。
            mixed_qkv = self.conv1d(
                mixed_qkv,
                state=conv_state,
            )
        else:
            # 多 token 且有历史时，把 conv_state 拼到左侧，保证 causal conv 看到历史窗口。
            if use_precomputed_states:
                if conv_state is None:
                    raise RuntimeError("linear prefill requires conv_state")
                mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)

            # 可写 Replay Cache 保存最终 Conv 窗口；训练 Suffix 的 Read-only Base 不在这里更新。
            if cache_params is not None and read_only_cache is None:
                # 在线图回放可能有右侧填充。此时按真实终点取窗口，而不是
                # 物理张量末尾。普通训练和精确长度推理不进入该分支。
                if getattr(cache_params, "conv_indices", None) is not None:
                    new_conv_state = cache_params.prefill_conv_window(mixed_qkv)
                else:
                    new_conv_state = F.pad(
                        mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0)
                    )
                cache_params.update_conv_state(new_conv_state, self.layer_idx)

            # 调用 Conv Module 而不是直接读取 weight，参数 Runtime 的 Forward Pre-Hook 会负责 H2D。
            mixed_qkv = self.conv1d(mixed_qkv)

            # 有历史拼接时，只保留当前 seq_len 对应的输出。
            if use_precomputed_states:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        # mixed_qkv 恢复到 [B, T, K+K+V]，准备切分 q/k/v。
        mixed_qkv = mixed_qkv.transpose(1, 2)

        # ------------------------------- 构造 Gated Delta Q/K/V -------------------------------

        # query/key/value 分别是 [B, T, key_dim]、[B, T, key_dim]、[B, T, value_dim]。
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )

        # query: [B, T, Hk, K]。
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)

        # key: [B, T, Hk, K]。
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)

        # value: [B, T, Hv, V]。
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        # beta: [B, T, Hv]，控制 delta 写入强度。
        beta = b.sigmoid()

        # g: [B, T, Hv]，负值衰减门，A_log 用 float32 避免低精度下溢。
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if getattr(cache_params, "conv_indices", None) is not None:
            g, beta = cache_params.prefill_gates(g, beta)

        # 当 value head 多于 key head 时，复制 q/k 以对齐 Hv。
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        # ------------------------------- 捕获训练 Safe Boundary -------------------------------

        # Activation Checkpoint 首次 no_grad Forward 可把非空候选边界写入独立槽，但始终保留旧 Base State。
        if (
                read_only_cache is not None
                and not torch.is_grad_enabled()
                and read_only_cache.boundary_delta_tokens > 0
        ):
            self.capture_read_only_boundary(
                cache=read_only_cache,
                projected_qkv=projected_qkv,
                query=query,
                key=key,
                value=value,
                g=g,
                beta=beta,
                conv_state=conv_state,
                recurrent_state=recurrent_state,
            )

        # ------------------------------- 执行 Recurrent 或 Chunk Kernel -------------------------------

        # 只有可写 Replay Cache 需要返回最终 Recurrent State；Read-only Suffix 只计算当前输出。
        output_final_state = cache_params is not None and read_only_cache is None

        # 单 token 且有历史时走 recurrent kernel，只更新一个时间步。
        if (
                use_precomputed_states
                and seq_len == 1
                and not differentiable_transition_cache
        ):
            if recurrent_state is None:
                raise RuntimeError(
                    "single-token linear update requires recurrent_state"
                )
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            # 多 token 训练/prefill 走 chunk kernel，可一次处理当前 suffix。
            normalize_qk = getattr(cache_params, "normalize_linear_attention_qk", None)
            use_kernel_norm = True
            if callable(normalize_qk):
                query, key, use_kernel_norm = normalize_qk(query, key)
            # FLA 仅凭 T < H 猜测 head-first；本路径已经显式构造 [B, T, H, D]，短 prefix 下该警告是误报。
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Input tensor shape suggests potential format mismatch:.*",
                    category=UserWarning,
                )
                core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=recurrent_state if use_precomputed_states else None,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_kernel_norm,
                    cu_seqlens=None,
                )

        # 可写 Replay Cache 发布最终 Recurrent State；Read-only Suffix 禁止覆盖 Committed Base。
        if cache_params is not None and read_only_cache is None:
            if last_recurrent_state is None:
                raise RuntimeError(
                    "Qwen gated delta kernel did not return the requested final state"
                )

            cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

        # ------------------------------- 归一化并投影输出 -------------------------------

        # core_attn_out: [B, T, Hv, V] -> [B*T*Hv, V]，便于 gated RMSNorm。
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)

        # z 同样展平到 [B*T*Hv, V]，与 core_attn_out 一一对应。
        z = z.reshape(-1, self.head_v_dim)

        # gated RMSNorm 对 value head 输出做归一化和 gate 调制。
        normalize_output = getattr(cache_params, "normalize_linear_attention_output", None)
        if (callable(normalize_output) and FusedRMSNormGated is not None
                and type(self.norm) is FusedRMSNormGated
                and self.norm.activation in ("silu", "swish") and self.norm.bias is None):
            core_attn_out = normalize_output(core_attn_out, z, self.norm)
        else:
            core_attn_out = self.norm(core_attn_out, z)

        # 恢复为 [B, T, value_dim]。
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        # 投影回 [B, T, D]，交给 decoder residual。
        return self.out_proj(core_attn_out)

    def capture_read_only_boundary(
            self,
            *,
            cache: QwenReadOnlyTrainingCache,
            projected_qkv: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            conv_state: torch.Tensor | None,
            recurrent_state: torch.Tensor | None,
    ) -> None:
        # 反向重算不得再次捕获；只有 Checkpoint 首次 no_grad Forward 可以写候选边界槽。
        if torch.is_grad_enabled() or cache.boundary_delta_tokens <= 0:
            return

        # boundary_tokens 是当前 Suffix 中需要追加到下一版 Prefix 的 Token 数。
        boundary_tokens = min(
            int(cache.boundary_delta_tokens),
            int(projected_qkv.shape[-1]),
        )

        if boundary_tokens <= 0:
            return

        # Streaming cache commits exactly one canonical history row. Slice
        # before the snapshot-only state calculation, not after a full-B FLA
        # call. The main prediction tensors and their gradient path are never
        # changed by these local views. Legacy caches retain the full-B API.
        selected_row = getattr(cache, "boundary_capture_row", None)
        if selected_row is not None:
            batch_size = int(projected_qkv.shape[0])
            if (
                    isinstance(selected_row, bool)
                    or not isinstance(selected_row, int)
                    or not 0 <= selected_row < batch_size
            ):
                raise ValueError("boundary_capture_row must be an integer in [0,batch_size)")
            if not callable(getattr(cache, "capture_selected_linear_attention_boundary", None)):
                raise TypeError("selected-row boundary capture requires the selected callback")
            if any(int(tensor.shape[0]) != batch_size for tensor in (query, key, value, g, beta)):
                raise ValueError("selected-row boundary inputs must share the prediction batch")

            def select_initial_state(state, name):
                if state is None or int(state.shape[0]) == 1:
                    return state
                if int(state.shape[0]) != batch_size:
                    raise ValueError(f"{name} boundary state batch must be 1 or prediction batch")
                return state[selected_row:selected_row+1]

            conv_state = select_initial_state(conv_state, "conv")
            recurrent_state = select_initial_state(recurrent_state, "recurrent")
            projected_qkv = projected_qkv[selected_row:selected_row+1, :, :boundary_tokens]
            query, key, value, g, beta = (
                tensor[selected_row:selected_row+1, :boundary_tokens]
                for tensor in (query, key, value, g, beta)
            )

        # Conv Boundary 需要包含旧 Prefix 窗口和当前待提交 Token，再保留末尾 kernel 个位置。
        boundary_conv_input = (
            projected_qkv[:, :, :boundary_tokens]
            if conv_state is None
            else torch.cat(
                (conv_state, projected_qkv[:, :, :boundary_tokens]),
                dim=-1,
            )
        )
        boundary_conv_state = F.pad(
            boundary_conv_input,
            (self.conv_kernel_size - boundary_conv_input.shape[-1], 0),
        )

        # CUDA 使用生产 FLA Kernel；CPU 单测使用等价 PyTorch 状态递推。
        if query.device.type == "cuda":
            boundary_query, boundary_key = query[:, :boundary_tokens], key[:, :boundary_tokens]
            normalize_qk = getattr(cache, "normalize_linear_attention_qk", None)
            use_kernel_norm = True
            if callable(normalize_qk):
                boundary_query, boundary_key, use_kernel_norm = normalize_qk(boundary_query, boundary_key)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Input tensor shape suggests potential format mismatch:.*",
                    category=UserWarning,
                )
                _, boundary_recurrent_state = self.chunk_gated_delta_rule(
                    boundary_query,
                    boundary_key,
                    value[:, :boundary_tokens],
                    g=g[:, :boundary_tokens],
                    beta=beta[:, :boundary_tokens],
                    initial_state=(
                        None
                        if recurrent_state is None
                        else recurrent_state.contiguous()
                    ),
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=use_kernel_norm,
                    cu_seqlens=None,
                )

            if boundary_recurrent_state is None:
                raise RuntimeError(
                    "Qwen boundary gated delta kernel did not return final state"
                )
        else:
            boundary_recurrent_state = qwen_boundary_gated_delta_state(
                query[:, :boundary_tokens],
                key[:, :boundary_tokens],
                value[:, :boundary_tokens],
                g[:, :boundary_tokens],
                beta[:, :boundary_tokens],
                initial_state=recurrent_state,
                use_qk_l2norm_in_kernel=True,
            )

        # Wrapper 将选定样本的候选状态写入 Runtime 双槽中的非 Base 槽。
        if selected_row is None:
            cache.capture_linear_attention_boundary(
                layer_idx=self.layer_idx,
                conv_states=boundary_conv_state,
                recurrent_states=boundary_recurrent_state,
            )
        else:
            cache.capture_selected_linear_attention_boundary(
                layer_idx=self.layer_idx,
                selected_row=selected_row,
                conv_states=boundary_conv_state,
                recurrent_states=boundary_recurrent_state,
            )


def qwen_boundary_gated_delta_state(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        use_qk_l2norm_in_kernel: bool,
        chunk_size: int = 64,
) -> torch.Tensor:
    """计算 CPU 测试路径使用的 Gated Delta Boundary State。"""

    # ------------------------------- 校验并规范化输入 -------------------------------

    # query/key/value 使用 [B, T, H, D]，beta/g 使用 [B, T, H]。
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "query, key, and value must have shape [batch, tokens, heads, dim]"
        )
    if beta.ndim != 3 or g.ndim != 3:
        raise ValueError("beta and g must have shape [batch, tokens, heads]")

    # Qwen 生产 Kernel 会在内部对 Q/K 做 L2 Norm；参考实现保持相同数值语义。
    if use_qk_l2norm_in_kernel:
        query = qwen_l2norm(query, dim=-1, eps=1e-6)
        key = qwen_l2norm(key, dim=-1, eps=1e-6)

    # Boundary State 只依赖 K/V/Beta/G；全部转为 [B, H, T, ...] 的 fp32 Detached 张量。
    del query
    key, value, beta, g = [
        tensor.detach().transpose(1, 2).contiguous().to(torch.float32)
        for tensor in (key, value, beta, g)
    ]

    # ------------------------------- 切分固定宽度 Chunk -------------------------------

    batch_size, head_count, token_count, key_head_dim = key.shape
    value_head_dim = int(value.shape[-1])
    pad_size = (chunk_size - token_count % chunk_size) % chunk_size

    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))

    padded_tokens = token_count + pad_size
    value_beta = value * beta.unsqueeze(-1)
    key_beta = key * beta.unsqueeze(-1)

    key_chunks = key.reshape(
        batch_size,
        head_count,
        -1,
        chunk_size,
        key_head_dim,
    )
    value_chunks = value.reshape(
        batch_size,
        head_count,
        -1,
        chunk_size,
        value_head_dim,
    )
    key_beta_chunks = key_beta.reshape(
        batch_size,
        head_count,
        -1,
        chunk_size,
        key_head_dim,
    )
    value_beta_chunks = value_beta.reshape(
        batch_size,
        head_count,
        -1,
        chunk_size,
        value_head_dim,
    )
    g_chunks = g.reshape(
        batch_size,
        head_count,
        -1,
        chunk_size,
    ).cumsum(dim=-1)

    # ------------------------------- 计算 Chunk 内 Delta 修正 -------------------------------

    causal_with_diag = torch.triu(
        torch.ones(
            chunk_size,
            chunk_size,
            dtype=torch.bool,
            device=key.device,
        ),
        diagonal=0,
    )
    decay_mask = (
        (g_chunks.unsqueeze(-1) - g_chunks.unsqueeze(-2))
        .tril()
        .exp()
        .float()
        .tril()
    )
    attention = -(
        (key_beta_chunks @ key_chunks.transpose(-1, -2)) * decay_mask
    ).masked_fill(causal_with_diag, 0)

    for token_index in range(1, chunk_size):
        row = attention[..., token_index, :token_index].clone()
        previous = attention[..., :token_index, :token_index].clone()
        attention[..., token_index, :token_index] = (
            row + (row.unsqueeze(-1) * previous).sum(-2)
        )

    attention = attention + torch.eye(
        chunk_size,
        dtype=attention.dtype,
        device=attention.device,
    )
    value_chunks = attention @ value_beta_chunks
    cumulative_decay_keys = attention @ (
        key_beta_chunks * g_chunks.exp().unsqueeze(-1)
    )

    # ------------------------------- 递推到目标 Boundary -------------------------------

    recurrent_state = (
        torch.zeros(
            batch_size,
            head_count,
            key_head_dim,
            value_head_dim,
            dtype=value.dtype,
            device=value.device,
        )
        if initial_state is None
        else initial_state.detach().to(
            device=value.device,
            dtype=value.dtype,
        ).clone()
    )

    for chunk_index in range(padded_tokens // chunk_size):
        current_keys = key_chunks[:, :, chunk_index]
        current_values = value_chunks[:, :, chunk_index]
        predicted_values = (
            cumulative_decay_keys[:, :, chunk_index] @ recurrent_state
        )
        value_delta = current_values - predicted_values
        final_chunk_decay = g_chunks[:, :, chunk_index, -1]
        relative_decay = (
            final_chunk_decay[..., None]
            - g_chunks[:, :, chunk_index]
        )
        recurrent_state = (
            recurrent_state * final_chunk_decay[..., None, None].exp()
            + (
                current_keys * relative_decay.exp()[..., None]
            ).transpose(-1, -2)
            @ value_delta
        )

    return recurrent_state.contiguous()


def qwen_l2norm(
        tensor: torch.Tensor,
        *,
        dim: int = -1,
        eps: float = 1e-6,
) -> torch.Tensor:
    # fp32 范数避免低精度平方和溢出；结果再转换回输入精度。
    inverse_norm = torch.rsqrt(
        (tensor * tensor).sum(
            dim=dim,
            keepdim=True,
        ).to(torch.float32)
        + eps
    )
    return tensor * inverse_norm.to(dtype=tensor.dtype)


class GuiPilotQwen3_5MoeVisionRotaryEmbedding(nn.Module):
    """Qwen 原生视觉塔使用的二维位置旋转频率表。"""

    # inv_freq 是视觉位置编码频率表。
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        # 初始化 nn.Module，保证 inv_freq buffer 被注册。
        super().__init__()

        # dim 是参与视觉 RoPE 的 head 维度。
        self.dim = dim

        # theta 控制频率衰减尺度。
        self.theta = theta

        # inv_freq: [dim/2]，用于 position_ids 生成视觉 RoPE 相位。
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))

        # inv_freq 可由 config 重建，不作为持久 checkpoint 参数。
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        # position_ids: [S, 2] 或类似布局，输出展平后的视觉 RoPE 频率。
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class GuiPilotQwen3_5MoeVisionPatchEmbed(nn.Module):
    """Qwen 原生视觉塔的 3D patch embedding。"""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        # 初始化 nn.Module，注册 Conv3d 权重。
        super().__init__()

        # patch_size 是空间 patch 边长。
        self.patch_size = config.patch_size

        # temporal_patch_size 是时间维 patch 长度。
        self.temporal_patch_size = config.temporal_patch_size

        # in_channels 通常为 RGB 三通道。
        self.in_channels = config.in_channels

        # embed_dim 是视觉塔 hidden_size。
        self.embed_dim = config.hidden_size

        # kernel_size 同时覆盖时间、高、宽三个维度。
        kernel_size = (
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )

        # Conv3d 将每个 3D patch 投影到视觉 hidden 维度。
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # target_dtype 跟随 patch embedding 权重，避免输入 dtype 与权重不一致。
        target_dtype = self.proj.weight.dtype

        # hidden_states: [N_patch, C*T*H*W] -> [N_patch, C, T, H, W]。
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )

        # Conv3d 输出 [N_patch, embed_dim, 1, 1, 1]，再展平为 [N_patch, embed_dim]。
        return self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)


class GuiPilotQwen3_5MoeVisionPatchMerger(nn.Module):
    """视觉塔输出合并层，将空间 merge 后的视觉 token 投到文本 hidden 维度。"""

    def __init__(
        self, config: LocalQwen3_5MoeVisionConfig, use_postshuffle_norm: bool = False
    ) -> None:
        # 初始化 nn.Module，注册 norm 和两层 MLP。
        super().__init__()
        # hidden_size 是 spatial_merge_size^2 个视觉 token 拼接后的维度。
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        # use_postshuffle_norm 控制 norm 放在 shuffle 前还是后，当前按 Qwen 默认关闭。
        self.use_postshuffle_norm = use_postshuffle_norm
        # norm 输入维度根据是否 post-shuffle 决定。
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        # 第一层 MLP 保持 merged hidden 维度。
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        # GELU 是视觉 merger 的激活函数。
        self.act_fn = nn.GELU()
        # 第二层 MLP 输出到文本 hidden 维度。
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [S, Dv]，S 必须已经按 spatial merge 顺序排列，连续 merge^2 个 token 会被拼成一个输出 token。
        if self.use_postshuffle_norm:
            # post-shuffle norm: 先拼成 [S/(merge^2), Dv*(merge^2)]，再在 merged hidden 维度做 LayerNorm。
            x = self.norm(x.reshape(-1, self.hidden_size))
        else:
            # Qwen 默认路径: 先在每个视觉 token 的 Dv 维度做 LayerNorm，再拼成 merged hidden。
            x = self.norm(x).reshape(-1, self.hidden_size)

        # 输出: [S/(merge^2), D_text]，可替换到 image/video token 位置。
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class GuiPilotQwen3_5MoeVisionMLP(nn.Module):
    """视觉 block 内部的前馈 MLP。"""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        # 初始化 nn.Module，注册两层线性层。
        super().__init__()
        # hidden_size 是视觉 block 输入输出维度。
        self.hidden_size = config.hidden_size
        # intermediate_size 是视觉 MLP 扩展维度。
        self.intermediate_size = config.intermediate_size
        # linear_fc1 将 hidden 扩展到 intermediate。
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        # linear_fc2 将 intermediate 投回 hidden。
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        # act_fn 根据配置选择视觉 MLP 激活函数。
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        # hidden_state: [S, Dv]，S 是 packed 视觉 token 数。
        # linear_fc1: [S, Dv] -> [S, Iv]。
        hidden_state = self.linear_fc1(hidden_state)
        # act_fn 保持 [S, Iv]。
        hidden_state = self.act_fn(hidden_state)
        # linear_fc2: [S, Iv] -> [S, Dv]。
        return self.linear_fc2(hidden_state)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # x1/x2 平分最后一维，配合 RoPE 做二维旋转。
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    # 返回 [-x2, x1]，等价于复数平面旋转中的 90 度旋转。
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    # cos/sin 扩展到 query/key 的 head 维。
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # Qwen3.6 使用 partial_rotary_factor，只有每个 head 前 D_rope 维参与 RoPE。
    rotary_dim = int(cos.shape[-1])
    if rotary_dim > int(q.shape[-1]) or rotary_dim > int(k.shape[-1]):
        raise ValueError(
            f"RoPE rotary_dim={rotary_dim} exceeds q/k head dims: q={q.shape[-1]} k={k.shape[-1]}"
        )
    # 切出参与旋转的前缀维度，剩余维度不进入 RoPE。
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    # 对 query/key 的 RoPE 前缀维应用文本 RoPE。
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    # partial RoPE 后把未旋转维度原样拼回，恢复 [B, H, T, head_dim]。
    if q_pass.numel() > 0:
        q_embed = torch.cat((q_embed, q_pass), dim=-1)
    if k_pass.numel() > 0:
        k_embed = torch.cat((k_embed, k_pass), dim=-1)
    # 返回旋转后的 q/k。
    return q_embed, k_embed


def _is_flash_attention_configured(
        config: LocalQwen3_5MoeTextConfig | LocalQwen3_5MoeVisionConfig,
) -> bool:
    # 本地 Qwen 只允许当前生产验证过的 flash-attn 后端名；不再接受 eager/sdpa 或未来占位名。
    return (
        str(getattr(config, "_attn_implementation", ""))
        == QWEN_PRODUCTION_ATTENTION_IMPL
    )


def _require_flash_attention_symbols() -> None:
    # 文本 full attention 需要普通 batch 接口，视觉和 padding 场景需要 varlen 接口。
    if flash_attn_func is None or flash_attn_varlen_func is None:
        raise RuntimeError(
            "Qwen attention requires flash_attn.flash_attn_func and flash_attn.flash_attn_varlen_func"
        )


def _expand_flash_attention_mask_for_cached_kv(
    attention_mask: torch.Tensor,
    *,
    batch_size: int,
    query_length: int,
    key_value_length: int,
    device: torch.device,
) -> torch.Tensor:
    # attention_mask 来自当前 suffix 时形状为 [B, Q]；带 full KV cache 时 flash-attn 需要 [B, KV]。
    mask = attention_mask.to(device=device, dtype=torch.bool)

    # 已经是完整 KV mask 时直接使用。
    if tuple(mask.shape) == (batch_size, key_value_length):
        return mask

    # continuous cache 下 prefix KV 已经是 committed 有效历史；这里给 prefix 补全 True，再拼接 suffix mask。
    if (
        tuple(mask.shape) == (batch_size, query_length)
        and key_value_length > query_length
    ):
        prefix_length = key_value_length - query_length
        prefix_mask = torch.ones(
            (batch_size, prefix_length), device=device, dtype=torch.bool
        )
        return torch.cat((prefix_mask, mask), dim=1)

    raise ValueError(
        f"Qwen flash attention_mask shape must be {(batch_size, key_value_length)} "
        f"or suffix-only {(batch_size, query_length)}, got {tuple(mask.shape)}"
    )


def _flash_attention_direct(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    dropout: float,
    scaling: float,
    causal: bool,
) -> torch.Tensor:
    # 输入 q/k/v 来自本地 attention 层，布局为 [B, H, T, Dh]。
    _require_flash_attention_symbols()

    # require 已保证两个符号可调用；cast 只收紧第三方可选导入的静态类型。
    resolved_flash_attn = cast(Callable[..., torch.Tensor], flash_attn_func)
    resolved_flash_attn_varlen = cast(
        Callable[..., torch.Tensor],
        flash_attn_varlen_func,
    )

    # flash-attn Python 接口使用 [B, T, H, Dh]。
    query = query_states.transpose(1, 2).contiguous()
    key = key_states.transpose(1, 2).contiguous()
    value = value_states.transpose(1, 2).contiguous()

    # 无 padding 时走 flash_attn_func；它原生支持 GQA/MQA，即 Hq 可以是 Hkv 的整数倍。
    if attention_mask is None:
        output = resolved_flash_attn(
            query,
            key,
            value,
            dropout_p=dropout,
            softmax_scale=scaling,
            causal=causal,
            return_attn_probs=False,
        )
        # 部分 flash-attn 版本在 return_attn_probs=False 时仍可能返回 tuple，统一取输出张量。
        return output[0] if isinstance(output, tuple) else output

    # 本地 runtime 只允许 2D bool padding mask；不接收 HF additive 4D mask。
    if attention_mask.ndim != 2:
        raise ValueError("Qwen flash attention_mask must be 2D bool padding mask")

    batch_size, query_length, num_query_heads, head_dim = query.shape
    key_value_length = key.shape[1]
    mask = _expand_flash_attention_mask_for_cached_kv(
        attention_mask,
        batch_size=batch_size,
        query_length=query_length,
        key_value_length=key_value_length,
        device=query.device,
    )

    # query 只对应 KV 右侧 query_length 个位置；若 query 位置被 padding，则不送入 varlen kernel。
    query_mask = mask[:, -query_length:]
    query_lengths = query_mask.sum(dim=1, dtype=torch.int32)
    key_lengths = mask.sum(dim=1, dtype=torch.int32)

    # 空序列不属于生产训练输入；直接失败能暴露数据构造问题。
    if bool((query_lengths == 0).any().item()) or bool((key_lengths == 0).any().item()):
        raise ValueError(
            "Qwen flash attention does not accept empty query/key sequences"
        )

    # packed_q/k/v 分别是去除 padding 后的 [sum(T), H, Dh]。
    packed_query = query.reshape(batch_size * query_length, num_query_heads, head_dim)[
        query_mask.reshape(-1)
    ]
    packed_key = key.reshape(batch_size * key_value_length, key.shape[2], head_dim)[
        mask.reshape(-1)
    ]
    packed_value = value.reshape(
        batch_size * key_value_length, value.shape[2], head_dim
    )[mask.reshape(-1)]

    # cu_seqlens 是 flash-attn varlen 约定的 packed 序列边界。
    cu_seqlens_q = F.pad(query_lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
    cu_seqlens_k = F.pad(key_lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
    max_query_length = int(query_lengths.max().item())
    max_key_length = int(key_lengths.max().item())

    # varlen 接口隔离 batch 内不同样本，causal=True 时由 flash-attn 处理前缀 KV 与当前 query 的对齐。
    packed_output = resolved_flash_attn_varlen(
        packed_query,
        packed_key,
        packed_value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_query_length,
        max_seqlen_k=max_key_length,
        dropout_p=dropout,
        softmax_scale=scaling,
        causal=causal,
        return_attn_probs=False,
    )
    if isinstance(packed_output, tuple):
        packed_output = packed_output[0]

    # scatter 回 [B, Tq, Hq, Dh]；padding query 的输出保持 0。
    output = torch.zeros_like(query)
    output.reshape(batch_size * query_length, num_query_heads, head_dim)[
        query_mask.reshape(-1)
    ] = packed_output
    return output


class GuiPilotQwen3_5MoeVisionAttention(nn.Module):
    """Qwen 原生视觉塔 attention 模块。"""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        # 初始化 nn.Module，注册 qkv/proj 权重。
        super().__init__()

        # dim 是视觉 hidden 维度。
        self.dim = config.hidden_size

        # num_heads 是视觉 attention head 数。
        self.num_heads = config.num_heads

        # head_dim 是每个 head 的维度。
        self.head_dim = self.dim // self.num_heads

        # 视觉 attention 的 key/value head 与 query head 数一致。
        self.num_key_value_groups = 1

        # qkv 一次性生成 query/key/value 三组投影。
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)

        # proj 将 attention 输出投回视觉 hidden 维度。
        self.proj = nn.Linear(self.dim, self.dim)

        # scaling 是 attention logits 的缩放系数。
        self.scaling = self.head_dim**-0.5

        # config 提供 attention 后端实现名。
        self.config = config

        # 视觉 attention 默认不使用 dropout。
        self.attention_dropout = 0.0

        # 视觉 patch attention 不是 causal attention。
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # 视觉 attention 必须有视觉 RoPE 位置编码。
        if position_embeddings is None:
            raise ValueError(
                "position_embeddings is required for Qwen native visual attention"
            )

        # 生产训练要求 Qwen 原生视觉 attention 必须走 flash attention，不能回退到 eager 慢路径。
        if not _is_flash_attention_configured(self.config):
            raise RuntimeError(
                "Qwen native visual attention requires flash_attention_2"
            )

        # flash-attn Python 包必须直接提供 varlen CUDA 接口。
        _require_flash_attention_symbols()

        # require 已排除 None；局部 callable 避免可选导入类型扩散到后续计算。
        resolved_flash_attn_varlen = cast(
            Callable[..., torch.Tensor],
            flash_attn_varlen_func,
        )

        # seq_length 是视觉 token 总数 S。
        seq_length = hidden_states.shape[0]

        # qkv: [S, Dv] -> [3, S, H, Dh]。
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )

        # position_embeddings 是 flash-attn RoPE 需要的 half-dim cos/sin。
        cos, sin = position_embeddings

        # 对视觉 q/k 应用 flash-attn 的可反向 RoPE kernel。
        query_states, key_states = apply_flash_attn_vision_rotary(
            query_states, key_states, cos, sin
        )

        # flash_attn_varlen_func 原生接受 packed 视觉布局 [S, H, Dh]，不需要转成 HF 的 [B, H, S, Dh]。
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()

        # 单张截图的边界是 [0, S]，S 已在张量形状中。逐层 .item() 会
        # 让 CPU 等待 GPU，且不能被 CUDA Graph 捕获。多帧仍取真实最长段。
        max_seqlen = (seq_length if cu_seqlens.numel() == 2
                      else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()))

        # flash-attn varlen 接口直接使用 cu_seqlens 隔离多张图/视频 patch，输出 [S, H, Dh]。
        attn_output = resolved_flash_attn_varlen(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            softmax_scale=self.scaling,
            causal=False,
            return_attn_probs=False,
        )

        # attn_output: [S, H, Dh] -> [S, Dv]。
        attn_output = attn_output.reshape(seq_length, -1).contiguous()

        # 输出投影回视觉 hidden 维度。
        return self.proj(attn_output)


class GuiPilotQwen3_5MoeAttention(nn.Module):
    """文本主干中的 full-attention 层。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int) -> None:
        # 初始化 nn.Module，注册 q/k/v/o 投影和 q/k norm。
        super().__init__()
        # config 提供 head 数、后端实现和 dropout。
        self.config = config
        # layer_idx 用于从 full KV cache 中读写本层 key/value。
        self.layer_idx = layer_idx
        # head_dim 优先使用配置显式值。
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        # num_key_value_groups 用于把 kv head 复制到 query head 数。
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        # attention logits 缩放系数。
        self.scaling = self.head_dim**-0.5
        # attention_dropout 只在训练时生效。
        self.attention_dropout = config.attention_dropout
        # full attention 是 causal attention。
        self.is_causal = True
        # q_proj 同时输出 query 和 gate，所以输出维度是 2 倍 query 维。
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        # k_proj 输出 key/value head 数对应的 key。
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        # v_proj 输出 key/value head 数对应的 value。
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        # o_proj 将所有 query head 拼接结果投回 hidden_size。
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        # q_norm 对每个 query head 的 head_dim 做 RMSNorm。
        self.q_norm = GuiPilotQwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # k_norm 对每个 key head 的 head_dim 做 RMSNorm。
        self.k_norm = GuiPilotQwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # input_shape 通常是 [B, T]，用于后续恢复 batch/seq 布局。
        input_shape = hidden_states.shape[:-1]
        # hidden_shape: [B, T, H, Dh]，用于 q/k/v 分 head。
        hidden_shape = (*input_shape, -1, self.head_dim)
        # q_proj 输出拆成 query 和 gate 两部分。
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2),
            2,
            dim=-1,
        )
        # gate: [B, T, H*Dh]，后续 sigmoid 调制 attention 输出。
        gate = gate.reshape(*input_shape, -1)
        # query_states: [B, T, Hq, Dh] -> [B, Hq, T, Dh]。
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        # key_states: [B, T, Hkv, Dh] -> [B, Hkv, T, Dh]。
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        # value_states: [B, T, Hkv, Dh] -> [B, Hkv, T, Dh]。
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # position_embeddings 是文本 MRoPE 生成的 cos/sin。
        cos, sin = position_embeddings
        # 对 full attention 的 q/k 应用 RoPE。
        query_states, key_states = _apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        # 本地 full attention 直接调用第三方 flash-attn，不再经过 HF attention registry。
        if not _is_flash_attention_configured(self.config):
            raise RuntimeError("Qwen full attention requires flash_attention_2")
        dropout = 0.0 if not self.training else self.attention_dropout
        # Cache-aware training reads one shared prefix and writes its delayed
        # VJP into the leased gradient arena, without expand/cat or packed KV.
        shared = getattr(past_key_values, "try_shared_prefix_attention", None)
        attn_output = (shared(
            query_states, key_states, value_states, layer_idx=self.layer_idx,
            attention_mask=attention_mask, dropout=dropout, scaling=self.scaling,
        ) if callable(shared) else None)
        if attn_output is None:
            # Native Flash remains the BF16 no-prefix/vision/general-cache path.
            if past_key_values is not None:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx)
            attn_output = _flash_attention_direct(
                query_states, key_states, value_states, attention_mask,
                dropout=dropout, scaling=self.scaling, causal=True,
            )
        # 拼接所有 head，恢复到 [B, T, Hq*Dh]。
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        # gate 通过 sigmoid 调制 attention 输出。
        attn_output = attn_output * torch.sigmoid(gate)
        # 输出投回 [B, T, D]；flash-attn 生产路径不返回 attention weights。
        return self.o_proj(attn_output), None


class GuiPilotQwen3_5MoeMLP(nn.Module):
    """MoE 共享专家使用的 dense MLP。"""

    def __init__(
        self, config: LocalQwen3_5MoeTextConfig, intermediate_size: int
    ) -> None:
        # 初始化 nn.Module，注册三层专家投影。
        super().__init__()
        # 保存配置供调试和后续初始化逻辑读取。
        self.config = config
        # hidden_size 是输入输出维度 D。
        self.hidden_size = config.hidden_size
        # intermediate_size 是专家中间维度。
        self.intermediate_size = intermediate_size
        # gate_proj 生成激活门。
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # up_proj 生成被门控的上投影分支。
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # down_proj 将专家中间维度投回 hidden_size。
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        # act_fn 使用 Qwen 配置中的激活函数。
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, D]，N 是展平后的 token 数。
        # gate_proj: [N, D] -> [N, I]，再经过激活函数形成门控分支。
        gate = self.act_fn(self.gate_proj(x))
        # up_proj: [N, D] -> [N, I]，提供被门控的内容分支。
        up = self.up_proj(x)
        # Hadamard 乘法保持 [N, I]，down_proj 再投回 [N, D]。
        return self.down_proj(gate * up)


class GuiPilotQwen3_5MoeExperts(nn.Module):
    """路由专家权重集合，参数布局兼容 grouped-mm fast path。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig) -> None:
        # 初始化 nn.Module，注册专家参数。
        super().__init__()
        # num_experts 是专家总数。
        self.num_experts = config.num_experts
        # hidden_dim 是 token hidden 维度 D。
        self.hidden_dim = config.hidden_size
        # intermediate_dim 是每个专家的中间维度。
        self.intermediate_dim = config.moe_intermediate_size
        # gate_up_proj: [E, 2*I, D]，把 gate/up 两个投影拼在一起。
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        # down_proj: [E, D, I]，每个专家独立下投影。
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        # act_fn 用于专家 gate 分支。
        self.act_fn = ACT2FN[config.hidden_act]
        self.config = config
        self.has_gate, self.has_bias = True, False
        self.is_concatenated, self.is_transposed = True, False

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # hidden_states: [N, D]，top_k_index/top_k_weights: [N, top_k]。
        if hasattr(self, "gate_up_lora_a"):
            from guipilot.models.expert_lora import routed_expert_lora_forward
            return routed_expert_lora_forward(self, hidden_states, top_k_index, top_k_weights)
        if hidden_states.device.type == "cuda" and self.config._experts_implementation == "grouped_mm":
            return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        # final_hidden_states: [N, D]，按 token 累加多个专家贡献。
        final_hidden_states = torch.zeros_like(hidden_states)
        # expert_mask 只用于路由索引，不需要梯度。
        with torch.no_grad():
            # expert_mask: [N, top_k, E]，标识每个 token 命中的专家。
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            # expert_mask: [E, top_k, N]，方便按专家遍历命中的 token。
            expert_mask = expert_mask.permute(2, 1, 0)
            # expert_hit 只包含实际被命中的专家，减少空专家计算。
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # fallback 路径逐专家处理；生产 grouped-mm 会由装饰器替换 forward 实现。
        for expert_idx in expert_hit:
            # expert_idx 从 [1] 张量取出标量索引。
            expert_idx = expert_idx[0]
            # 防御性跳过非法专家索引。
            if expert_idx == self.num_experts:
                continue
            # top_k_pos/token_idx 定位当前专家命中的 token 和 top-k 槽位。
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            # current_state: [N_hit, D]。
            current_state = hidden_states[token_idx]
            # gate/up: [N_hit, I]，来自同一个拼接投影。
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(
                2, dim=-1
            )
            # 当前专家中间表示: [N_hit, I]。
            current_hidden_states = self.act_fn(gate) * up
            # 下投影回 [N_hit, D]。
            current_hidden_states = F.linear(
                current_hidden_states, self.down_proj[expert_idx]
            )
            # 乘对应 top-k 路由权重。
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            # 按 token_idx 累加回 final_hidden_states，处理一个 token 命中多个专家的情况。
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        # 返回 [N, D] 专家聚合输出。
        return final_hidden_states


class GuiPilotQwen3_5MoeTopKRouter(nn.Module):
    """Qwen MoE 的 top-k 专家路由器。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig) -> None:
        # 初始化 nn.Module，注册 router weight。
        super().__init__()
        # top_k 是每个 token 选择的专家数量。
        self.top_k = config.num_experts_per_tok
        # num_experts 是专家总数。
        self.num_experts = config.num_experts
        # hidden_dim 是 router 输入维度 D。
        self.hidden_dim = config.hidden_size
        # weight: [E, D]，router logits 由 F.linear 计算。
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # hidden_states: [B, T, D] 或 [N, D]，统一展平为 [N, D]。
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        # router_logits: [N, E]。
        router_logits = F.linear(hidden_states, self.weight)
        # router_probs: [N, E]，softmax 使用 float32 保持路由稳定。
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        # router_top_value/router_indices: [N, top_k]。
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # top-k 权重重新归一化，确保所选专家权重和为 1。
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        # router_scores 恢复 logits dtype，供专家输出加权。
        router_scores = router_top_value.to(router_logits.dtype)
        # 返回 router_logits=[N, E]、router_scores=[N, top_k]、router_indices=[N, top_k]。
        return router_logits, router_scores, router_indices


class GuiPilotQwen3_5MoeSparseMoeBlock(nn.Module):
    """Qwen sparse-MoE block，包含 router、路由专家和共享专家。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig) -> None:
        # 初始化 nn.Module，注册 router、专家集合和共享专家。
        super().__init__()
        # gate 负责为每个 token 选择 top-k 专家。
        self.gate = GuiPilotQwen3_5MoeTopKRouter(config)
        # experts 保存全部路由专家权重。
        self.experts = GuiPilotQwen3_5MoeExperts(config)
        # shared_expert 是每个 token 都会经过的 dense 专家。
        self.shared_expert = GuiPilotQwen3_5MoeMLP(
            config, intermediate_size=config.shared_expert_intermediate_size
        )
        # shared_expert_gate 控制共享专家输出强度。
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, T, D]。
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        # MoE 路由按 token 处理，将 [B, T, D] 展平成 [N, D]。
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        # shared_expert_output: [N, D]。
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        # routing_weights/selected_experts: [N, top_k]。
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        # expert_output: [N, D]，由 top-k 路由专家聚合得到。
        expert_output = self.experts(
            hidden_states_reshaped, selected_experts, routing_weights
        )
        # 共享专家输出通过单独 gate 调制。
        shared_expert_output = (
            torch.sigmoid(self.shared_expert_gate(hidden_states_reshaped))
            * shared_expert_output
        )
        # 路由专家输出和共享专家输出相加。
        expert_output = expert_output + shared_expert_output
        # 恢复为 [B, T, D]。
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)


class GuiPilotQwen3_5MoeVisionBlock(nn.Module):
    """Qwen 原生视觉塔中的单个 Transformer block。"""

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        # 初始化 nn.Module，注册视觉 attention 和视觉 MLP 子模块。
        super().__init__()

        # norm1 用于 attention 前归一化，保持视觉塔 PreNorm 结构。
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)

        # norm2 用于 MLP 前归一化。
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)

        # attn 处理同一张图或视频片段内的视觉 patch 关系。
        self.attn = GuiPilotQwen3_5MoeVisionAttention(config=config)

        # mlp 提供视觉 token 的逐位置非线性变换。
        self.mlp = GuiPilotQwen3_5MoeVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # hidden_states: [S, Dv]，S 是 packed 视觉 token 总数。
        # norm1 保持 [S, Dv]；attn 输出 [S, Dv]。
        attn_output = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        # attention 残差合并后仍为 [S, Dv]。
        hidden_states = hidden_states + attn_output

        # norm2 保持 [S, Dv]；MLP 执行 [S, Dv] -> [S, Iv] -> [S, Dv]。
        mlp_output = self.mlp(self.norm2(hidden_states))
        # MLP 残差分支输出仍为 [S, Dv]，供下一层视觉 block 使用。
        return hidden_states + mlp_output


class GuiPilotQwen3_5MoeDecoderLayer(nn.Module):
    """Qwen 文本主干中的 decoder layer，按 layer_types 选择线性注意力或全注意力。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig, layer_idx: int) -> None:
        # 初始化 nn.Module，注册当前层的 attention、MoE 和 RMSNorm。
        super().__init__()

        # hidden_size 供外部调度器和调试逻辑读取当前层宽度。
        self.hidden_size = config.hidden_size

        # layer_type 决定本层走 linear_attention 还是 full_attention。
        self.layer_type = config.layer_types[layer_idx]

        # 线性注意力层使用 gated delta net，并携带 layer_idx 对齐 cache。
        if self.layer_type == "linear_attention":
            self.linear_attn = GuiPilotQwen3_5MoeGatedDeltaNet(config, layer_idx)
        # 全注意力层使用标准 causal self-attention，并携带 layer_idx 对齐 full KV cache。
        elif self.layer_type == "full_attention":
            self.self_attn = GuiPilotQwen3_5MoeAttention(config, layer_idx)
        # 未知 layer_type 代表配置与本地实现不匹配，必须立即失败。
        else:
            raise ValueError(f"Unsupported Qwen layer type: {self.layer_type}")

        # mlp 是 Qwen MoE block，attention 后每个 token 都会进入专家路由。
        self.mlp = (GuiPilotQwen3_5MoeMLP(config, intermediate_size=config.intermediate_size)
                    if config.feed_forward_kind == "dense"
                    else GuiPilotQwen3_5MoeSparseMoeBlock(config))

        # input_layernorm 用于 attention 前 PreNorm。
        self.input_layernorm = GuiPilotQwen3_5MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # post_attention_layernorm 用于 MoE 前 PreNorm。
        self.post_attention_layernorm = GuiPilotQwen3_5MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
    ) -> torch.Tensor:
        # residual 保存 attention 前输入，形状为 [B, T, D]。
        residual = hidden_states

        # attention 前归一化，输出形状保持 [B, T, D]。
        hidden_states = self.input_layernorm(hidden_states)

        # 线性注意力层消费线性注意力 cache state，不使用文本 RoPE。
        if self.layer_type == "linear_attention":
            # linear_attn: [B, T, D] -> [B, T, D]。
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
            )
        # 全注意力层消费 full KV cache 和 MRoPE position embeddings。
        elif self.layer_type == "full_attention":
            # self_attn: [B, T, D] -> [B, T, D]，attention weights 在训练主路径不使用。
            # position_ids 已经在 Decoder 外部转换为 position_embeddings，Full Attention 不再重复接收原坐标。
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
            )

        # attention 残差合并，形状保持 [B, T, D]。
        hidden_states = residual + hidden_states

        # residual 保存 MoE 前状态，用于第二个残差分支。
        residual = hidden_states

        # MoE 前归一化，输出形状保持 [B, T, D]。
        hidden_states = self.post_attention_layernorm(hidden_states)

        # 稀疏 MoE 输出 [B, T, D]；某些专家实现可能返回 tuple。
        hidden_states = self.mlp(hidden_states)

        # 兼容 grouped-mm 装饰器可能返回的附加信息，只保留 hidden states。
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states

        # 合并 MoE 残差，得到当前 decoder layer 输出 [B, T, D]。
        return residual + hidden_states


def _qwen_text_and_rope_position_ids(
    *,
    position_ids: torch.LongTensor | None,
    inputs_embeds: torch.Tensor,
    past_key_values: (
        DynamicCache
        | QwenContinuousCache
        | QwenReadOnlyTrainingCache
        | None
    ),
) -> tuple[torch.LongTensor | None, torch.LongTensor]:
    # inputs_embeds: [B, T, D]，用于生成缺省位置和 batch 展开。
    batch_size, seq_len, _ = inputs_embeds.shape
    device = inputs_embeds.device

    # position_ids 缺失时按已有 cache 长度继续生成普通文本位置。
    if position_ids is None:
        # past_seen_tokens 是当前 suffix 前的历史 token 数。
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        # DynamicCache 可能返回 tensor，这里转成同设备标量。
        if isinstance(past_seen_tokens, torch.Tensor):
            past_seen_tokens = past_seen_tokens.to(device=device)
        # text_position_ids: [B, T]。
        text_position_ids = (
            torch.arange(seq_len, device=device, dtype=torch.long) + past_seen_tokens
        )
        text_position_ids = cast(
            torch.LongTensor,
            text_position_ids.view(1, -1).expand(batch_size, -1),
        )
        # rope_position_ids: [3, B, T]，三维 RoPE 默认复用文本位置。
        rope_position_ids = cast(
            torch.LongTensor,
            text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len),
        )
        return text_position_ids, rope_position_ids

    # 2D position_ids 表示普通文本位置 [B, T]。
    if position_ids.ndim == 2:
        # text_position_ids 直接使用输入。
        text_position_ids = cast(torch.LongTensor, position_ids.to(device=device))
        # rope_position_ids 扩展为 [3, B, T]。
        rope_position_ids = cast(
            torch.LongTensor,
            text_position_ids.unsqueeze(0).expand(
                3,
                text_position_ids.shape[0],
                text_position_ids.shape[1],
            ),
        )
        return text_position_ids, rope_position_ids

    # [4, B, T] 表示 [text, temporal, height, width]。
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        return (
            cast(torch.LongTensor, position_ids[0].to(device=device)),
            cast(torch.LongTensor, position_ids[1:].to(device=device)),
        )

    # [3, B, T] 或其它 RoPE 专用形状没有独立 text position。
    return None, cast(torch.LongTensor, position_ids.to(device=device))


class GuiPilotQwen3_5MoeTextModel(nn.Module):
    """Qwen 文本主干容器，暴露训练调度器需要遍历的本地层级结构。"""

    def __init__(self, config: LocalQwen3_5MoeTextConfig) -> None:
        # 初始化 nn.Module，注册 embedding、decoder layers、final norm 和 RoPE 模块。
        super().__init__()

        # config 供训练调度器、GUI VLA forward 和导出逻辑读取。
        self.config = config

        # embed_tokens 将 token id 映射为 [B, T, D] 文本 embedding。
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )

        # layers 按配置的 num_hidden_layers 构造完整 decoder 主干。
        self.layers = nn.ModuleList(
            [
                GuiPilotQwen3_5MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # norm 是语言模型输出前的 final RMSNorm。
        self.norm = GuiPilotQwen3_5MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # rotary_emb 生成文本 full attention 使用的 MRoPE cos/sin。
        self.rotary_emb = GuiPilotQwen3_5MoeTextRotaryEmbedding(config=config)

        # gradient_checkpointing 字段保留给外部训练控制读取。
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
    ) -> SimpleNamespace:
        # TextModel.forward 只负责 Qwen 文本主干，不处理 GUI openpilot 历史视觉构造。
        # GUI VLA 的 resident 训练路径仍可绕过这里，使用训练器的显式逐层调度。
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError(
                    "input_ids or inputs_embeds is required for Qwen text model forward"
                )
            # input_ids: [B, T] -> inputs_embeds: [B, T, D]。
            inputs_embeds = self.embed_tokens(input_ids)

        # 上述分支保证后续文本位置、Mask 和 Decoder 前向始终取得真实 Embedding。
        if inputs_embeds is None:
            raise RuntimeError("Qwen text inputs_embeds initialization failed")

        # use_cache=True 且没有外部 cache 时创建通用 DynamicCache。
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        # 拆分普通文本位置和 RoPE/MRoPE 位置。
        text_position_ids, rope_position_ids = _qwen_text_and_rope_position_ids(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
        )

        # full attention mask 和 linear attention mask 分开计算。
        causal_mask = qwen_create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        linear_attn_mask = self._update_linear_attn_mask(
            attention_mask,
            past_key_values,
            query_length=int(inputs_embeds.shape[1]),
        )

        # hidden_states 初始为 token/native visual/openpilot visual 融合后的 embedding。
        hidden_states = inputs_embeds
        # position_embeddings 供所有 full_attention layer 复用。
        position_embeddings = self.rotary_emb(hidden_states, rope_position_ids)

        # 按配置层类型执行 decoder layers。
        for layer_index, decoder_layer in enumerate(
            self.layers[: int(self.config.num_hidden_layers)]
        ):
            layer_type = (
                self.config.layer_types[layer_index]
                if self.config.layer_types
                else decoder_layer.layer_type
            )
            layer_mask = (
                linear_attn_mask if layer_type == "linear_attention" else causal_mask
            )
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
            )

        # final norm 输出 [B, T, D]。
        hidden_states = self.norm(hidden_states)

        # 返回轻量对象，保持调用方能按 HF 风格读取 last_hidden_state/past_key_values。
        return SimpleNamespace(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=None,
            attentions=None,
            router_logits=None,
        )

    def _update_linear_attn_mask(
        self,
        attention_mask: torch.Tensor | None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ),
        *,
        query_length: int,
    ) -> torch.Tensor | None:
        # ------------------------------- 校验当前 Query 长度 -------------------------------

        # query_length 是本次真正进入线性注意力的 token 数，不包含已压缩进 recurrent state 的 Prefix。
        if query_length <= 0:
            raise ValueError("query_length must be positive")

        # 没有 padding mask 时直接走无 mask 路径。
        if attention_mask is None:
            return None

        # 线性注意力只接受逐 token 的二维 padding mask，形状为 [B, T_mask]。
        if attention_mask.ndim != 2:
            raise ValueError("linear attention mask must be 2D")

        # mask 至少要覆盖当前 query；更短说明调用方的 token 与 mask 坐标已经错位。
        if int(attention_mask.shape[1]) < query_length:
            raise ValueError(
                "linear attention mask is shorter than the current query: "
                f"mask={attention_mask.shape[1]} query={query_length}"
            )

        # ------------------------------- 对齐当前 Query 的 Padding Mask -------------------------------

        # 这里的 mask 只负责清零 padding，不负责 causal 约束；
        # Gated Delta Net 按时间顺序递推，本身已经保证当前位置不会读取未来 token。
        has_recurrent_prefix = (
            past_key_values is not None and past_key_values.has_previous_state()
        )

        if has_recurrent_prefix:
            # 历史 Prefix 已压缩进 recurrent state，不再具有可逐 token mask 的时间轴。
            # 标准缓存解码传入的 attention_mask 通常覆盖 [Prefix, Query]，因此只保留末尾 Query 区间。
            linear_attn_mask = attention_mask[:, -query_length:]
        else:
            # 首次 Prefill 没有历史 state，mask 与当前完整输入使用同一 token 坐标。
            if int(attention_mask.shape[1]) != query_length:
                raise ValueError(
                    "linear attention prefill mask must match the current query length: "
                    f"mask={attention_mask.shape[1]} query={query_length}"
                )
            linear_attn_mask = attention_mask

        # 当前 Query 全部有效时无需把 mask 送入线性注意力；含 padding 时必须保留并清零对应输入。
        return (
            None
            if bool(torch.all(linear_attn_mask == 1).item())
            else linear_attn_mask
        )


class GuiPilotQwen3_5MoeVisionModel(nn.Module):
    """Qwen 原生视觉塔容器，用于当前帧高保真图像编码。"""

    # input_modalities 与 Qwen 多模态接口保持一致，标明该塔支持 image/video。
    input_modalities = ("image", "video")

    def __init__(self, config: LocalQwen3_5MoeVisionConfig) -> None:
        # 初始化 nn.Module，注册视觉 patch、位置、block 和 merger。
        super().__init__()

        # config 保存视觉塔结构参数。
        self.config = config

        # spatial_merge_size 决定视觉 patch 合并比例。
        self.spatial_merge_size = config.spatial_merge_size

        # patch_size 是输入像素切 patch 的空间边长。
        self.patch_size = config.patch_size

        # spatial_merge_unit 是一个合并 token 覆盖的 patch 数。
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        # patch_embed 将像素 patch 投影为视觉 hidden states。
        self.patch_embed = GuiPilotQwen3_5MoeVisionPatchEmbed(config=config)

        # pos_embed 提供视觉塔的二维插值位置 embedding。
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )

        # num_grid_per_side 是位置 embedding 的原始方形网格边长。
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        # head_dim 是每个视觉 attention head 的维度。
        head_dim = config.hidden_size // config.num_heads

        # rotary_pos_emb 生成视觉 attention 的二维 RoPE。
        self.rotary_pos_emb = GuiPilotQwen3_5MoeVisionRotaryEmbedding(head_dim // 2)

        # blocks 是完整视觉 Transformer depth。
        self.blocks = nn.ModuleList(
            [GuiPilotQwen3_5MoeVisionBlock(config) for _ in range(config.depth)]
        )

        # merger 将视觉塔 token 压缩到语言模型 hidden size。
        self.merger = GuiPilotQwen3_5MoeVisionPatchMerger(
            config=config, use_postshuffle_norm=False
        )

        # gradient_checkpointing 字段保留给外部训练控制读取。
        self.gradient_checkpointing = False

        # _metadata_cache 缓存只依赖 grid/device/配置的视觉 metadata，避免每步重复构造索引和 cu_seqlens。
        self._metadata_cache: dict[
            VisionMetadataCacheKey,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

        # _metadata_cache_limit 防止极端多分辨率输入无限增长；GUI 录制训练通常只有少量固定 grid。
        self._metadata_cache_limit = 64

    @property
    def dtype(self) -> torch.dtype:
        # 以 patch projection 权重 dtype 作为整个视觉塔的运行 dtype。
        return self.patch_embed.proj.weight.dtype

    def _metadata_cache_key(
        self,
        grid_thw: torch.Tensor,
        *,
        target_device: torch.device,
    ) -> VisionMetadataCacheKey:
        # grid_tuple 记录当前 batch 中每个视觉片段的 T/H/W，作为 metadata 缓存的主要区分项。
        grid_tuple = tuple(
            tuple(int(value) for value in row)
            for row in grid_thw.detach().cpu().tolist()
        )

        # device_key 跟随视觉 patch 张量目标设备，而不是 grid 元数据所在设备。
        device_key = (target_device.type, target_device.index)

        # 缓存 key 同时包含影响 metadata 的视觉塔配置。
        return (
            device_key,
            grid_tuple,
            int(self.num_grid_per_side),
            int(self.config.spatial_merge_size),
            int(self.spatial_merge_size),
        )

    def _get_or_build_metadata(
        self,
        grid_thw: torch.Tensor,
        *,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # ------------------------------- 查询视觉 Metadata Cache -------------------------------

        # cache_key 只依赖 grid/device/配置，不依赖图像像素或训练权重。
        cache_key = self._metadata_cache_key(grid_thw, target_device=target_device)

        # 命中缓存时直接返回同设备 metadata tensor。
        cached = self._metadata_cache.get(cache_key)

        if cached is not None:
            return cached

        # ------------------------------- Cache Miss：构造设备侧 Metadata -------------------------------

        # grid_thw 通常保留在 CPU；只有缓存未命中时才把这几个整数搬到视觉计算设备。
        metadata_grid_thw = grid_thw.to(device=target_device)

        # 未命中缓存时构造四项视觉 metadata。
        bilinear_indices, bilinear_weights = _qwen_vision_bilinear_indices_and_weights(
            metadata_grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.config.spatial_merge_size,
        )

        position_ids = _qwen_vision_position_ids(
            metadata_grid_thw, self.spatial_merge_size
        )

        cu_seqlens = _qwen_vision_cu_seqlens(metadata_grid_thw)

        metadata = (bilinear_indices, bilinear_weights, position_ids, cu_seqlens)

        # ------------------------------- 限制 Cache 数量并发布结果 -------------------------------

        # 简单 FIFO 上限足够覆盖当前 GUI 固定分辨率场景，避免引入复杂 LRU 逻辑。
        if len(self._metadata_cache) >= self._metadata_cache_limit:
            self._metadata_cache.pop(next(iter(self._metadata_cache)))
        self._metadata_cache[cache_key] = metadata

        # 返回新构造并已缓存的 metadata。
        return metadata

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        return_dict: bool = True,
    ) -> BaseModelOutputWithPooling:
        # ------------------------------- 读取 Packed Patch 与视觉网格 -------------------------------

        # hidden_states 是 Qwen native 视觉 patch 输入，布局为 [S, C*T_patch*H_patch*W_patch]。
        # grid_thw: [N_media, 3]，每行是一个图像/视频片段的 [T_grid, H_grid, W_grid]。
        # 本地视觉塔固定返回 BaseModelOutputWithPooling，不支持 tuple 返回。
        if not return_dict:
            raise ValueError("Qwen native visual tower requires return_dict=True")

        # ------------------------------- 准备位置插值与 Packed 序列边界 -------------------------------

        # 视觉 metadata 只依赖 grid/device/配置，可缓存复用。
        bilinear_indices, bilinear_weights, position_ids, cu_seqlens = (
            self._get_or_build_metadata(
                grid_thw,
                target_device=hidden_states.device,
            )
        )

        # pos_embeds: [S, Dv]，通过带 backward 的视觉 position interpolation 算子得到。
        pos_embeds = qwen_vision_position_embedding(
            self.pos_embed.weight, bilinear_indices, bilinear_weights
        )

        # patch_embed: [S, C*T_patch*H_patch*W_patch] -> [S, Dv]。
        hidden_states = self.patch_embed(hidden_states)

        # 将视觉位置 embedding 加到 patch embedding 上。
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)

        # ------------------------------- 构造视觉 RoPE -------------------------------

        # seq_len 是 packed 视觉 token 总数。
        seq_len, _ = hidden_states.size()

        # hidden_states 保持二维 [S, Dv] 布局，适配视觉 block。
        hidden_states = hidden_states.reshape(seq_len, -1)

        # rotary_pos_emb: [S, Dh/2]，供视觉 attention 旋转 q/k。
        rotary_pos_emb = self.rotary_pos_emb(position_ids)

        # rotary_pos_emb 也整理成 [S, Dh/2]。
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

        # position_embeddings 是 flash-attn RoPE 需要的 half-dim cos/sin。
        position_embeddings = (rotary_pos_emb.cos(), rotary_pos_emb.sin())

        residency = getattr(self, "phase_residency", None)
        if residency is not None and torch.is_grad_enabled():
            last, merged = residency.run(hidden_states, cu_seqlens, position_embeddings)
            return BaseModelOutputWithPooling(last_hidden_state=last, pooler_output=merged)

        # ------------------------------- 执行视觉 Transformer Blocks -------------------------------

        # 逐层执行视觉 Transformer block。
        for block in self.blocks:
            # 每层保持 packed 视觉 token 布局，并复用相同 cu_seqlens 和 RoPE。
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                # Pass the concrete block, not a late-bound loop closure. Visual
                # weights in this non-streaming path remain resident during recompute.
                hidden_states = checkpoint(block, hidden_states, cu_seqlens,
                                           position_embeddings, use_reentrant=False)
            else:
                hidden_states = block(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                )

        # ------------------------------- 合并 Patch 并投影到文本 Hidden 空间 -------------------------------

        # merger: [S, Dv] -> [S/(merge^2), D_text]。
        merged_hidden_states = self.merger(hidden_states)

        # last_hidden_state=[S, Dv]，pooler_output=[S/(merge^2), D_text]。
        return BaseModelOutputWithPooling(
            last_hidden_state=cast(torch.FloatTensor, hidden_states),
            pooler_output=cast(torch.FloatTensor, merged_hidden_states),
        )


class GuiPilotQwen3_5MoeModel(nn.Module):
    """Qwen 顶层模型包装，组合原生视觉塔与文本主干。"""

    def __init__(self, config: LocalQwen3_5MoeConfig) -> None:
        # 初始化 nn.Module，注册视觉塔和文本主干。
        super().__init__()

        # config 保存顶层多模态 token id 和子配置。
        self.config = config

        # visual 是 Qwen 原生视觉塔，用于当前帧高保真图像分支。
        self.visual = GuiPilotQwen3_5MoeVisionModel(config.vision_config)

        # language_model 是 Qwen 文本 MoE 主干。
        self.language_model = GuiPilotQwen3_5MoeTextModel(config.text_config)

    def get_input_embeddings(self) -> nn.Embedding:
        # 返回文本 embedding，供 GUI VLA 构造输入 embedding 和扩展词表使用。
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        # 替换文本 embedding，resize_token_embeddings 会通过它写回新词表。
        self.language_model.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> SimpleNamespace:
        # ------------------------------- 初始化请求 Cache 与 Embedding -------------------------------

        # QwenModel.forward 负责原生 Qwen 文本/视觉路径。
        # GUI openpilot 历史视觉 memory 仍由 GuiVLAModel 在调用本模块前写入 inputs_embeds。
        if use_cache and past_key_values is None:
            # 多模态位置计算发生在文本主干之前，因此必须先创建当前请求独占的 cache。
            past_key_values = DynamicCache(config=self.language_model.config)

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError(
                    "input_ids or inputs_embeds is required for Qwen model forward"
                )
            # input_ids: [B, T] -> inputs_embeds: [B, T, D]。
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # 上述分支完成后，原生视觉替换和文本主干都必须使用真实 Embedding。
        if inputs_embeds is None:
            raise RuntimeError("Qwen model inputs_embeds initialization failed")

        # ------------------------------- 注入 Qwen 原生图像特征 -------------------------------

        # 原生图像输入存在时，先通过 Qwen native visual tower 得到图像 token embedding。
        if pixel_values is not None:
            # image_embeds: [N_image_tokens, D]。
            image_embeds = self.get_image_features(
                pixel_values,
                image_grid_thw,
            ).pooler_output
            # get_image_features 返回按图像拆分的 tuple，这里恢复为连续 token 矩阵。
            image_embeds = torch.cat(tuple(image_embeds), dim=0)
            # image_mask: [B, T, D]，标记 image placeholder embedding 位置。
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds, image_features=image_embeds
            )
            # 将视觉 embedding 写入 placeholder token 位置。
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            )

        # 原生视频输入复用视觉塔路径。
        if pixel_values_videos is not None:
            # ------------------------------- 注入 Qwen 原生视频特征 -------------------------------

            # video_embeds: [N_video_tokens, D]。
            video_embeds = self.get_video_features(
                pixel_values_videos,
                video_grid_thw,
            ).pooler_output
            # get_video_features 返回按视频片段拆分的 tuple，这里恢复为连续 token 矩阵。
            video_embeds = torch.cat(tuple(video_embeds), dim=0)
            # video_mask: [B, T, D]，标记 video placeholder embedding 位置。
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds, video_features=video_embeds
            )
            # 将视频 embedding 写入 placeholder token 位置。
            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask, video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            )

        # 原生 Qwen 视觉输入会影响 MRoPE 位置；未显式传入时由模型自己计算。
        if position_ids is None and any(
            value is not None
            for value in (
                pixel_values,
                pixel_values_videos,
                image_grid_thw,
                video_grid_thw,
            )
        ):
            position_ids = cast(
                torch.LongTensor | None,
                self.compute_3d_position_ids(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    mm_token_type_ids=mm_token_type_ids,
                ),
            )

        # ------------------------------- 执行文本 MoE 主干 -------------------------------

        # 文本主干 forward 返回 last_hidden_state/past_key_values。
        return self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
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
        # ------------------------------- 计算合并后的视觉网格 -------------------------------

        # llm_grid_t 是合并 temporal patch 后的时间网格长度。
        llm_grid_t = int(grid_thw[0]) // temp_merge_size

        # llm_grid_h 是合并 spatial patch 后的高度网格长度。
        llm_grid_h = int(grid_thw[1]) // spatial_merge_size

        # llm_grid_w 是合并 spatial patch 后的宽度网格长度。
        llm_grid_w = int(grid_thw[2]) // spatial_merge_size

        # ------------------------------- 构造三个位置轴 -------------------------------

        # position_temporal 记录每个视觉 token 的时间位置。
        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval

        # position_width 记录视觉 token 的宽度位置，并从当前文本位置偏移开始。
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        # position_height 记录视觉 token 的高度位置，并从当前文本位置偏移开始。
        position_height = torch.arange(llm_grid_h, device=device) + start_position

        # ------------------------------- 展开为 T*H*W Token 顺序 -------------------------------

        # width 维重复到完整 T*H*W token 序列。
        position_width = position_width.repeat(llm_grid_h * llm_grid_t)

        # height 维按宽度展开，再重复到全部时间帧。
        position_height = position_height.repeat_interleave(llm_grid_w).repeat(
            llm_grid_t
        )

        # temporal 维按每个时间帧覆盖的 H*W token 展开。
        position_temporal = (
            position_temporal.repeat_interleave(llm_grid_h * llm_grid_w)
            + start_position
        )

        # ------------------------------- 组合三维 MRoPE 坐标 -------------------------------

        # 返回 [3, S] 的 MRoPE t/h/w 位置。
        return cast(
            torch.LongTensor,
            torch.stack([position_temporal, position_height, position_width], dim=0),
        )

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        # ------------------------------- 规范化视觉网格输入 -------------------------------

        # video_grid_thw 原始 T 维会拆成逐帧视觉网格，匹配 Qwen 原生处理方式。
        if video_grid_thw is not None:
            video_grid_thw = cast(
                torch.LongTensor,
                torch.repeat_interleave(
                    video_grid_thw,
                    video_grid_thw[:, 0],
                    dim=0,
                ),
            )

            # 拆分后的每个视频网格只表示一帧，因此时间维统一改为 1。
            video_grid_thw[:, 0] = 1

        # ------------------------------- 初始化 MRoPE 输出 -------------------------------

        # spatial_merge_size 控制视觉 token 的空间合并步长。
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        # mrope_position_deltas 记录每个 batch 样本的 RoPE 偏移。
        mrope_position_deltas = []

        # position_ids: [3, B, T]，分别保存 temporal/height/width 三个位置轴。
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        # grid_iters 让 image/video token 段按出现顺序消费对应的 grid_thw。
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        # ------------------------------- 逐样本划分连续模态段 -------------------------------

        # 逐 batch 样本计算 MRoPE 位置，避免不同样本的视觉段互相影响。
        for batch_idx, current_input_ids in enumerate(input_ids):
            # input_token_type 标记当前位置是文本、图像还是视频 token。
            input_token_type = mm_token_type_ids[batch_idx]

            # valid_token_mask 为 None 表示当前 Batch 没有 Padding；否则形状为 [T]。
            valid_token_mask = (
                None if attention_mask is None else attention_mask[batch_idx].bool()
            )

            # attention_mask 存在时，只对有效 token 计算位置。
            if valid_token_mask is not None:
                # 过滤后两个序列保持相同的 [T_valid] 坐标。
                current_input_ids = current_input_ids[valid_token_mask]
                input_token_type = input_token_type[valid_token_mask]

            # input_type_group 保存连续同类型 Token 段，格式为 (模态类型, 起点, 终点)。
            # 例如 [0, 0, 1, 1, 0, 2] 会得到：
            # [(0, 0, 2), (1, 2, 4), (0, 4, 5), (2, 5, 6)]。
            input_type_group = []

            # enumerate 生成 (Token 下标, 模态类型)，lambda 使用模态类型作为分组键。
            # itertools.groupby 只合并相邻且类型相同的元素，不会合并前后分离的同类型区域。
            for key, group in itertools.groupby(
                enumerate(input_token_type.tolist()), lambda item: item[1]
            ):
                # group 是一次性迭代器，实体化后才能同时取得该连续区域的首尾 Token 下标。
                group = list(group)

                # group[0][0] 是起点；末尾下标加 1 后得到左闭右开区间 [start, end)。
                input_type_group.append((key, group[0][0], group[-1][0] + 1))

            # ------------------------------- 生成当前样本三维位置 -------------------------------

            # current_pos 是当前样本在逻辑 MRoPE 轴上的推进位置。
            current_pos = 0

            # llm_pos_ids_list 收集每个连续段对应的 [3, S_i] 位置。
            llm_pos_ids_list = []

            # 按原始顺序处理文本段和视觉段，保持交错上下文位置语义。
            for modality_type, start_idx, end_idx in input_type_group:
                # modality_type == 0 表示普通文本 token。
                if modality_type == 0:
                    # text_len 是当前连续文本段长度。
                    text_len = end_idx - start_idx

                    # 文本 token 在 t/h/w 三个轴上使用同一递增位置。
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device)
                        .view(1, -1)
                        .expand(3, -1)
                        + current_pos
                    )

                    # 文本段消耗 text_len 个逻辑位置。
                    current_pos += text_len

                # 非 0 类型是视觉占位段，需要按对应 grid 生成三维位置。
                else:
                    # 当前视觉段消费一个 image 或 video grid_thw。
                    grid_iter = grid_iters[modality_type]

                    if grid_iter is None:
                        raise ValueError(
                            f"missing grid_thw for visual modality type {modality_type}"
                        )

                    # grid_thw 形状 [3]，依次表示当前视觉段的 T/H/W Patch 网格。
                    grid_thw = next(grid_iter)

                    # vision_position_ids: [3, S_v]，保存视觉 token 的 t/h/w 位置。
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos,
                        grid_thw,
                        1,
                        spatial_merge_size,
                        device=input_ids.device,
                    )

                    # 将当前视觉段位置追加到样本位置列表。
                    llm_pos_ids_list.append(vision_position_ids)

                    # 视觉段逻辑位置推进按合并后的最大空间边长计算。
                    merged_max_spatial_size = (
                        int(max(grid_thw[1], grid_thw[2]).item()) // spatial_merge_size
                    )

                    current_pos += merged_max_spatial_size

            # ------------------------------- 写回 Batch 坐标并计算偏移 -------------------------------

            # llm_positions: [3, T_valid]，拼接当前样本所有文本/视觉段位置。
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)

            # 有 mask 时只把有效 token 的位置写回原始 batch 序列。
            if valid_token_mask is not None:
                position_ids[:, batch_idx, valid_token_mask] = llm_positions.to(
                    position_ids.device
                )

            # 无 mask 时当前位置完整覆盖当前样本。
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)

            # delta 记录 MRoPE 最大位置与 token 序列长度之间的偏移。
            mrope_position_deltas.append(
                llm_positions.max() + 1 - len(current_input_ids)
            )

        # ------------------------------- 返回 Position 与 Delta -------------------------------

        # 返回 [3, B, T] position_ids 和 [B, 1] rope delta。
        return (
            cast(torch.LongTensor, position_ids),
            cast(
                torch.LongTensor,
                torch.tensor(
                    mrope_position_deltas,
                    device=input_ids.device,
                    dtype=torch.long,
                ).unsqueeze(1),
            ),
        )

    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None = None,
        *,
        return_dict: bool = True,
    ) -> BaseModelOutputWithPooling:
        # pixel_values_videos 使用与图像相同的二维 Patch 矩阵布局，时间网格已折叠进第一维。
        # Qwen 原生视频复用同一视觉塔，video_grid_thw 负责恢复每段视频的 T/H/W 边界。
        return self.get_image_features(
            pixel_values_videos,
            video_grid_thw,
            return_dict=return_dict,
        )

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None = None,
        *,
        return_dict: bool = True,
    ) -> BaseModelOutputWithPooling:
        # ------------------------------- 校验并规范化 Packed Patch -------------------------------

        # pixel_values 形状为 [sum_i(T_i*H_i*W_i), patch_dim]。
        # image_grid_thw 形状为 [N_visual, 3]，同时适用于静态图像和视频输入。
        # 原生视觉特征提取必须知道每张图的 T/H/W patch 网格。
        if image_grid_thw is None:
            raise ValueError(
                "image_grid_thw is required for Qwen native visual feature extraction"
            )

        # 本地视觉塔固定返回 BaseModelOutputWithPooling，不支持 tuple 返回。
        if not return_dict:
            raise ValueError("Qwen native visual features require return_dict=True")

        # 像素输入转换为视觉塔参数 dtype，避免 projection 发生 dtype 不匹配。
        pixel_values = pixel_values.type(self.visual.dtype)

        # ------------------------------- 执行视觉塔并按样本拆分 -------------------------------

        # visual.last_hidden_state 形状为 [sum_i(S_i), D_vision]，保留空间合并前的全部 Patch Token。
        # visual.pooler_output 形状为 [sum_i(S_i / merge^2), D_qwen]，此时仍是跨媒体拼接的二维张量。
        residency = getattr(self.visual, "phase_residency", None)
        if residency is not None:
            with residency.phase():
                vision_output = self.visual(pixel_values, grid_thw=image_grid_thw, return_dict=True)
        else:
            vision_output = self.visual(pixel_values, grid_thw=image_grid_thw, return_dict=True)

        # image_grid_thw.prod(-1) 得到每项 S_i=T_i*H_i*W_i，形状 [N_visual]。
        # split_sizes 是长度 N_visual 的 Python list，第 i 项为 S_i / spatial_merge_size^2。
        split_sizes = (
            image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2
        ).tolist()

        # torch.split 沿 Token 维把二维 pooler_output 拆成 tuple；第 i 项形状 [split_sizes[i], D_qwen]。
        vision_output.pooler_output = torch.split(
            vision_output.pooler_output, split_sizes
        )

        # 返回视觉特征对象。
        return vision_output

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # ------------------------------- 定位文本序列中的视觉占位 -------------------------------

        # input_ids 缺失时，通过 embedding 值反查图像/视频占位 token。
        if input_ids is None:
            # image_token 是图像占位 token id。
            image_token = torch.tensor(
                self.config.image_token_id,
                dtype=torch.long,
                device=inputs_embeds.device,
            )

            # video_token 是视频占位 token id。
            video_token = torch.tensor(
                self.config.video_token_id,
                dtype=torch.long,
                device=inputs_embeds.device,
            )

            # 比较结果原为 [B, T, D_qwen]，all(-1) 后得到图像占位 Mask [B, T]。
            special_image_mask = (
                inputs_embeds == self.get_input_embeddings()(image_token)
            ).all(-1)

            # 视频占位同样沿 Hidden 维归约，得到 [B, T]。
            special_video_mask = (
                inputs_embeds == self.get_input_embeddings()(video_token)
            ).all(-1)

        # input_ids 存在时，直接按 token id 构造占位 mask。
        else:
            # special_image_mask: [B, T]。
            special_image_mask = input_ids == self.config.image_token_id

            # special_video_mask: [B, T]。
            special_video_mask = input_ids == self.config.video_token_id

        # ------------------------------- 校验图像占位与特征数量 -------------------------------

        # n_image_tokens 用于错误信息，帮助定位图像特征与占位数不一致。
        n_image_tokens = special_image_mask.sum()

        # [B, T] -> unsqueeze [B, T, 1] -> expand [B, T, D_qwen]，不分配重复 Mask storage。
        image_mask = (
            special_image_mask.unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )

        # 布尔索引 inputs_embeds[image_mask] 会展平成 [N_image_tokens*D_qwen]。
        # 其元素数必须等于 image_features [N_image_tokens, D_qwen] 的元素数。
        if (
            image_features is not None
            and inputs_embeds[image_mask].numel() != image_features.numel()
        ):
            raise ValueError(
                "Image features and image tokens do not match, "
                f"tokens: {n_image_tokens}, features: {image_features.shape[0]}"
            )

        # ------------------------------- 校验视频占位与特征数量 -------------------------------

        # n_video_tokens 用于错误信息，帮助定位视频特征与占位数不一致。
        n_video_tokens = special_video_mask.sum()

        # [B, T] -> [B, T, 1] -> [B, T, D_qwen]，与输入 Embedding 坐标完全一致。
        video_mask = (
            special_video_mask.unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )

        # inputs_embeds[video_mask] 与 video_features 必须包含相同数量的标量元素。
        if (
            video_features is not None
            and inputs_embeds[video_mask].numel() != video_features.numel()
        ):
            raise ValueError(
                "Video features and video tokens do not match, "
                f"tokens: {n_video_tokens}, features: {video_features.shape[0]}"
            )

        # 返回图像和视频两类占位 mask。
        return image_mask, video_mask

    def compute_3d_position_ids(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.LongTensor | None:
        # ------------------------------- 读取当前请求的 Cache 位置状态 -------------------------------

        # past_key_values_length 是当前增量 forward 之前已有的 KV 长度。
        past_key_values_length = (
            0 if past_key_values is None else past_key_values.get_seq_length()
        )
        # rope_deltas 属于单个请求的 MRoPE 状态，必须保存在该请求自己的 cache，不能挂在共享模型上。
        rope_deltas = (
            None
            if past_key_values is None
            else getattr(past_key_values, "guipilot_mrope_deltas", None)
        )
        # has_multimodal 表示本次输入是否包含 Qwen 原生图像或视频网格。
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        # 有原生多模态网格时必须提供 mm_token_type_ids 才能区分文本/视觉段。
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "mm_token_type_ids is required when Qwen native multimodal grids are provided"
            )
        # can_compute_mrope 表示当前输入信息足够重新计算完整 MRoPE。
        can_compute_mrope = (
            input_ids is not None and mm_token_type_ids is not None and has_multimodal
        )

        # ------------------------------- 首次输入：完整计算 M-RoPE -------------------------------

        # 首次多模态输入或 cache 重新开始时，完整计算 position_ids 和 rope_deltas。
        if can_compute_mrope and (rope_deltas is None or past_key_values_length == 0):
            if input_ids is None or mm_token_type_ids is None:
                raise RuntimeError(
                    "complete MRoPE calculation requires token ids and token types"
                )
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            # cache 存在时保存当前请求的偏移，后续增量 token 只复用自己的 MRoPE 状态。
            if past_key_values is not None:
                past_key_values.guipilot_mrope_deltas = rope_deltas

        # ------------------------------- 增量输入：沿用请求自身的 M-RoPE Delta -------------------------------

        # 增量阶段已有 rope_deltas 时，按文本长度继续推进位置。
        elif rope_deltas is not None and (
            past_key_values_length > 0 or input_ids is None
        ):
            if inputs_embeds is None:
                raise ValueError("incremental MRoPE calculation requires inputs_embeds")
            # inputs_embeds: [B, T, D]，用于取得 batch 和当前增量长度。
            batch_size, seq_length, _ = inputs_embeds.shape
            # attention_mask 存在时，用有效 token 累加得到位置，padding 位置置 0。
            if attention_mask is not None:
                if attention_mask.ndim != 2 or attention_mask.shape[0] != batch_size:
                    raise ValueError("attention_mask must have shape [batch, sequence]")
                if attention_mask.shape[1] < seq_length:
                    raise ValueError(
                        "attention_mask sequence length cannot be shorter than the current input"
                    )
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                # generation 通常传入完整 prefix+suffix mask；这里只保留当前增量 token 对应的尾部位置。
                position_ids = position_ids[:, -seq_length:]
                position_ids = cast(
                    torch.LongTensor,
                    position_ids.unsqueeze(0)
                    .expand(3, batch_size, -1)
                    .to(inputs_embeds.device),
                )
            # 无 mask 时，增量位置从 past_key_values_length 继续顺序递增。
            else:
                position_ids = torch.arange(
                    past_key_values_length,
                    past_key_values_length + seq_length,
                )
                position_ids = cast(
                    torch.LongTensor,
                    position_ids.view(1, 1, -1)
                    .expand(3, batch_size, -1)
                    .to(inputs_embeds.device),
                )

            # delta 扩展到当前 batch，处理 beam/重复 batch 场景。
            delta_batch_size = int(rope_deltas.shape[0])
            if delta_batch_size <= 0 or batch_size % delta_batch_size != 0:
                raise ValueError(
                    "cached MRoPE delta batch must divide the current batch: "
                    f"delta_batch={delta_batch_size} current_batch={batch_size}"
                )
            delta = rope_deltas.repeat_interleave(batch_size // delta_batch_size, dim=0)
            # 叠加 MRoPE delta，恢复多模态位置偏移。
            position_ids = cast(
                torch.LongTensor,
                position_ids + delta.to(device=inputs_embeds.device),
            )
        # 纯文本且无历史 delta 时不需要三维 position_ids。
        else:
            position_ids = None
        # 返回 position_ids 或 None，由 GUI VLA forward 决定是否生成 RoPE。
        return position_ids


class GuiPilotQwen3_5MoeForConditionalGeneration(nn.Module):
    """Qwen 条件生成外壳，提供 lm_head 与词表扩展接口。"""

    def __init__(self, config: LocalQwen3_5MoeConfig) -> None:
        # 初始化 nn.Module，注册底层模型和 lm_head。
        super().__init__()

        # config 保存顶层和文本词表大小。
        self.config = config

        # model 包含视觉塔与文本主干。
        self.model = GuiPilotQwen3_5MoeModel(config)

        # lm_head 将 final hidden state 映射到词表 logits。
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )

    def get_input_embeddings(self) -> nn.Embedding:
        # 读取底层文本 embedding。
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        # 替换底层文本 embedding。
        self.model.set_input_embeddings(value)

    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        # old_embed 是扩展前的 token embedding。
        old_embed = self.get_input_embeddings()

        # old_head 是扩展前的 lm_head。
        old_head = self.lm_head

        # hidden 是 embedding/lm_head 共享的 hidden 维度。
        hidden = old_embed.embedding_dim

        # 新权重沿用旧 embedding 所在 device。
        device = old_embed.weight.device

        # 新权重沿用旧 embedding dtype。
        dtype = old_embed.weight.dtype

        # padding_idx 保持文本配置中的 pad token 语义。
        padding_idx = getattr(self.config.text_config, "pad_token_id", None)

        # new_embed 以新词表大小创建 embedding。
        new_embed = nn.Embedding(
            new_num_tokens, hidden, padding_idx=padding_idx, device=device, dtype=dtype
        )

        # new_head 以新词表大小创建输出投影。
        new_head = nn.Linear(
            hidden, new_num_tokens, bias=False, device=device, dtype=dtype
        )

        # meta 参数没有真实存储，不能执行初始化和拷贝。
        if not old_embed.weight.is_meta:
            # 初始化新增 embedding 行。
            _init_resized_vocab_weights(
                new_embed.weight, self.config.text_config.initializer_range
            )
            # 初始化新增 lm_head 行。
            _init_resized_vocab_weights(
                new_head.weight, self.config.text_config.initializer_range
            )
            # rows 是旧词表和新词表的重叠行数。
            rows = min(old_embed.num_embeddings, new_num_tokens)
            # 拷贝旧权重不需要梯度记录。
            with torch.no_grad():
                # 保留旧 embedding 的已有词表行。
                new_embed.weight[:rows].copy_(old_embed.weight[:rows])
                # 保留旧 lm_head 的已有词表行。
                new_head.weight[:rows].copy_(old_head.weight[:rows])

        # 替换底层文本 embedding。
        self.set_input_embeddings(new_embed)

        # 替换输出 lm_head。
        self.lm_head = new_head

        # 同步文本配置词表大小。
        self.config.text_config.vocab_size = new_num_tokens

        # 同步顶层配置词表大小。
        self.config.vocab_size = new_num_tokens

        # 同步顶层 payload 词表大小，保证导出配置正确。
        self.config.payload["vocab_size"] = new_num_tokens

        # 同步嵌套 text_config payload 词表大小。
        self.config.payload["text_config"]["vocab_size"] = new_num_tokens

        # 同步文本子配置 payload 词表大小。
        self.config.text_config.payload["vocab_size"] = new_num_tokens

        # 返回新的 embedding，供调用方确认当前输入词表已经切换到新对象。
        return new_embed

    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None = None,
        *,
        return_dict: bool = True,
    ) -> BaseModelOutputWithPooling:
        # 外壳接口透传到底层模型的视频特征提取。
        return self.model.get_video_features(
            pixel_values_videos,
            video_grid_thw,
            return_dict=return_dict,
        )

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None = None,
        *,
        return_dict: bool = True,
    ) -> BaseModelOutputWithPooling:
        # 外壳接口透传到底层模型的图像特征提取。
        return self.model.get_image_features(
            pixel_values,
            image_grid_thw,
            return_dict=return_dict,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
    ) -> SimpleNamespace:
        # ForConditionalGeneration.forward 负责 Qwen 原生前向和 lm_head/loss。
        # GUI VLA 可传入已经融合 openpilot 历史视觉 memory 的 inputs_embeds。
        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        # hidden_states: [B, T, D]。
        hidden_states = model_output.last_hidden_state
        # logits_to_keep 控制只计算尾部 token logits；0 表示保留完整序列。
        if isinstance(logits_to_keep, int):
            slice_indices = (
                slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
            )
        else:
            slice_indices = logits_to_keep
        # lm_head: [B, T_keep, D] -> [B, T_keep, vocab]。
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        # labels 存在时计算 causal LM loss。
        loss = None
        if labels is not None:
            loss = _qwen_local_causal_lm_loss(
                logits, labels, vocab_size=self.config.text_config.vocab_size
            )

        # 返回轻量 CausalLM 输出对象。
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            past_key_values=model_output.past_key_values,
            hidden_states=hidden_states,
            attentions=getattr(model_output, "attentions", None),
            router_logits=getattr(model_output, "router_logits", None),
            last_hidden_state=hidden_states,
        )


def _qwen_local_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    vocab_size: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    # logits: [B, T_keep, vocab]；labels: [B, T_full]。
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, seq, vocab]")
    if labels.ndim != 2:
        raise ValueError("labels must have shape [batch, seq]")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits and labels must share batch dimension")
    if logits.shape[-1] != int(vocab_size):
        raise ValueError("logits vocab dimension does not match vocab_size")
    if logits.shape[1] > labels.shape[1]:
        raise ValueError("logits sequence length cannot exceed labels sequence length")

    # causal LM 目标右移：当前位置 logits 预测下一个 token。
    shifted_labels = F.pad(labels.to(device=logits.device), (0, 1), value=ignore_index)[
        ..., 1:
    ]
    # logits 只保留尾部时，labels 也只取尾部对齐。
    shifted_labels = shifted_labels[..., -logits.shape[1] :].contiguous()
    if not torch.any(shifted_labels != ignore_index):
        raise ValueError("labels contain no supervised token after causal shift")

    # 使用 PyTorch CE；生产训练的 fused CE 仍在训练器路径中处理，不在普通 module forward 中接管。
    return F.cross_entropy(
        logits.float().reshape(-1, int(vocab_size)),
        shifted_labels.reshape(-1),
        ignore_index=ignore_index,
    )


def _init_resized_vocab_weights(weight: torch.Tensor, initializer_range: float) -> None:
    with torch.no_grad():
        weight.normal_(mean=0.0, std=float(initializer_range))


def build_local_qwen3_5_moe_for_conditional_generation(
    config: LocalQwen3_5MoeConfig,
) -> GuiPilotQwen3_5MoeForConditionalGeneration:
    """按项目本地入口构造 Qwen3.5/3.6 MoE 条件生成模型。"""

    return GuiPilotQwen3_5MoeForConditionalGeneration(config)


def local_qwen3_5_moe_model_class() -> type[GuiPilotQwen3_5MoeForConditionalGeneration]:
    """Return the project-owned Qwen3.5/3.6 MoE model class boundary."""

    return GuiPilotQwen3_5MoeForConditionalGeneration


def build_local_qwen3_5_moe_from_model_path(
    model_path: str | Path,
    *,
    local_files_only: bool = True,
) -> GuiPilotQwen3_5MoeForConditionalGeneration:
    """从本地 Qwen 目录构造模型结构，权重加载由训练 resident/store 流程负责。"""

    # config 由本地 JSON 解析得到，避免 AutoConfig 网络/缓存分发逻辑。
    config = load_qwen3_5_moe_config_from_local_json(
        model_path,
        local_files_only=local_files_only,
    )

    # 根据解析后的 config 创建模块图；init_empty_weights 外层可控制是否分配真实参数。
    return build_local_qwen3_5_moe_for_conditional_generation(config)
