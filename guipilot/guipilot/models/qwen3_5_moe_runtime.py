from __future__ import annotations

# dataclass 用于封装当前仍由第三方实现提供的 Qwen runtime helper。
from dataclasses import dataclass
# Any 兼容 Transformers 内部 helper 的具体类型。
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class Qwen3_5MoeRuntime:
    # DynamicCache 负责持有 Qwen full/linear attention 的 prefix cache 状态。
    DynamicCache: Any
    # create_causal_mask 负责生成 full attention 层使用的 causal mask。
    create_causal_mask: Any
    # apply_mask_to_padding_states 负责在 linear attention 前屏蔽 padding token hidden states。
    apply_mask_to_padding_states: Any
    # update_linear_attention_mask 负责生成 linear attention 层使用的 mask。
    update_linear_attention_mask: Any
    # rotary_position_embeddings 负责生成每层 attention 共享的 RoPE/M-RoPE cos/sin。
    rotary_position_embeddings: Any
    # decoder_layer_forward 负责执行单个 Qwen decoder layer。
    decoder_layer_forward: Any
    # final_norm 负责执行 Qwen text_model 的最终 norm。
    final_norm: Any
    # native_image_embeds 负责调用 Qwen 原生图像塔并返回 token embedding。
    native_image_embeds: Any
    # native_video_embeds 负责调用 Qwen 原生视频塔并返回 token embedding。
    native_video_embeds: Any
    # placeholder_mask 负责定位 image/video placeholder token 位置。
    placeholder_mask: Any
    # compute_3d_position_ids 负责 Qwen native visual 的 M-RoPE 位置编码。
    compute_3d_position_ids: Any


def require_qwen3_5_moe_runtime() -> Qwen3_5MoeRuntime:
    """返回 Qwen3.5/3.6 MoE 运行期 helper 的项目内适配对象。"""

    # DynamicCache 仍是过渡边界：它是通用 cache 协议，不再从 qwen3_5_moe modeling 模块导入。
    try:
        # transformers.cache_utils 提供 Qwen layer 当前仍接受的 cache 协议对象。
        from transformers.cache_utils import DynamicCache
    except ImportError as exc:
        # 缺少 cache 协议时，use_cache=True 的过渡路径不能正确执行。
        raise RuntimeError("Qwen3.5 MoE runtime helpers are required") from exc

    # 返回不可变适配对象，mask helper 已经由项目本地实现接管。
    return Qwen3_5MoeRuntime(
        DynamicCache=DynamicCache,
        create_causal_mask=qwen_create_causal_mask,
        apply_mask_to_padding_states=qwen_apply_mask_to_padding_states,
        update_linear_attention_mask=qwen_update_linear_attention_mask,
        rotary_position_embeddings=qwen_rotary_position_embeddings,
        decoder_layer_forward=qwen_decoder_layer_forward,
        final_norm=qwen_final_norm,
        native_image_embeds=qwen_native_image_embeds,
        native_video_embeds=qwen_native_video_embeds,
        placeholder_mask=qwen_placeholder_mask,
        compute_3d_position_ids=qwen_compute_3d_position_ids,
    )


def qwen_apply_mask_to_padding_states(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mask padding hidden states before Qwen linear attention."""

    # hidden_states: [B, T, D]；attention_mask: [B, T]，输出仍为 [B, T, D]。
    # Qwen 原实现只在 batch>1 且 seq>1 时处理 padding；这里保持同一语义，避免单样本推理额外改值。
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        # attention_mask 是 [B, T]，扩展到 [B, T, 1] 后按 hidden dtype 恢复。
        return (hidden_states * attention_mask.to(device=hidden_states.device)[:, :, None]).to(hidden_states.dtype)
    # 无 padding 或无需处理时返回原 hidden_states。
    return hidden_states


def qwen_update_linear_attention_mask(
        text_model: torch.nn.Module,
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None = None,
) -> torch.Tensor | None:
    """Return the mask used by a Qwen linear-attention layer."""

    # 当前过渡期仍调用 text_model 的实现，但调用点已收敛到项目 runtime helper。
    if not hasattr(text_model, "_update_linear_attn_mask"):
        raise NotImplementedError("Qwen text model must expose _update_linear_attn_mask")
    return text_model._update_linear_attn_mask(attention_mask, past_key_values)


def qwen_rotary_position_embeddings(
        text_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        rope_position_ids: torch.Tensor | None,
) -> Any:
    """Return Qwen RoPE/M-RoPE position embeddings for decoder layers."""

    # hidden_states: [B, T, D]；rope_position_ids 通常为 [3, B, T]，返回每层 attention 使用的 cos/sin。
    # rotary_emb 是 Qwen text_model 的位置编码入口；后续本地实现只需替换这里。
    if not hasattr(text_model, "rotary_emb"):
        raise NotImplementedError("Qwen text model must expose rotary_emb")
    return text_model.rotary_emb(hidden_states, rope_position_ids)


def qwen_decoder_layer_forward(
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: Any,
        attention_mask: torch.Tensor | None,
        text_position_ids: torch.Tensor | None,
        past_key_values: Any | None,
        use_cache: bool | None = None,
        **kwargs: Any,
) -> torch.Tensor:
    """Run one Qwen decoder layer through the project runtime boundary."""

    # hidden_states: [B, T, D]；layer 输出仍为 [B, T, D]。
    # 当前过渡期仍调用 layer.forward；训练主路径不再在各处手写这组参数。
    return layer(
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=text_position_ids,
        past_key_values=past_key_values,
        use_cache=bool(past_key_values is not None) if use_cache is None else use_cache,
        **kwargs,
    )


def qwen_final_norm(text_model: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply Qwen language-model final normalization."""

    # hidden_states: [B, T, D]；final norm 不改变形状。
    # final norm 是 logits/loss 前的固定边界。
    if not hasattr(text_model, "norm"):
        raise NotImplementedError("Qwen text model must expose norm")
    return text_model.norm(hidden_states)


def qwen_native_image_embeds(
        qwen: torch.nn.Module,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        **kwargs: Any,
) -> torch.Tensor:
    """Encode current native Qwen image inputs into token embeddings."""

    # pixel_values 是 Qwen native vision patch 输入；inputs_embeds: [B, T, D_qwen] 只用于 device/dtype 对齐。
    # image_grid_thw 是 Qwen vision tower 需要的图像网格元数据。
    if image_grid_thw is None:
        raise ValueError("image_grid_thw is required when pixel_values are provided")
    # 当前过渡期仍调用 qwen.get_image_features，但入口已收敛到 runtime helper。
    if not hasattr(qwen, "get_image_features"):
        raise NotImplementedError("native Qwen visual inputs require qwen.get_image_features")
    # 确保 Qwen native visual tower 与 pixel_values 在同一设备。
    qwen_ensure_native_visual_device(qwen, pixel_values.device)
    # image_outputs.pooler_output 是按图像分组的视觉 token embedding 列表。
    image_outputs = qwen.get_image_features(pixel_values, image_grid_thw, return_dict=True, **kwargs)
    # 拼接为 [N_image_tokens, D_qwen] 并对齐到输入 embedding 的 device/dtype。
    return torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def qwen_native_video_embeds(
        qwen: torch.nn.Module,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        **kwargs: Any,
) -> torch.Tensor:
    """Encode current native Qwen video inputs into token embeddings."""

    # pixel_values_videos 是 Qwen native video patch 输入；inputs_embeds: [B, T, D_qwen] 只用于 device/dtype 对齐。
    # video_grid_thw 是 Qwen video tower 需要的视频网格元数据。
    if video_grid_thw is None:
        raise ValueError("video_grid_thw is required when pixel_values_videos are provided")
    # 当前过渡期仍调用 qwen.get_video_features，但入口已收敛到 runtime helper。
    if not hasattr(qwen, "get_video_features"):
        raise NotImplementedError("native Qwen visual inputs require qwen.get_video_features")
    # 确保 Qwen native visual tower 与 pixel_values_videos 在同一设备。
    qwen_ensure_native_visual_device(qwen, pixel_values_videos.device)
    # video_outputs.pooler_output 是按视频分组的视觉 token embedding 列表。
    video_outputs = qwen.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True, **kwargs)
    # 拼接为 [N_video_tokens, D_qwen] 并对齐到输入 embedding 的 device/dtype。
    return torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def qwen_placeholder_mask(
        qwen_model: torch.nn.Module | None,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        *,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Qwen image/video placeholder masks for native visual embeddings."""

    # input_ids: [B, T]，inputs_embeds: [B, T, D_qwen]；返回 mask 与 embedding 布局对齐。
    # qwen_model 必须提供 placeholder mask 计算。
    if qwen_model is None or not hasattr(qwen_model, "get_placeholder_mask"):
        raise NotImplementedError("native Qwen visual inputs require qwen.model.get_placeholder_mask")
    # 返回 image_mask 和 video_mask。
    return qwen_model.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=image_features,
        video_features=video_features,
    )


def qwen_compute_3d_position_ids(
        qwen_model: torch.nn.Module | None,
        *,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_grid_thw: torch.LongTensor | None,
        video_grid_thw: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None,
        mm_token_type_ids: torch.IntTensor | None,
) -> torch.LongTensor:
    """Compute Qwen native visual 3D position ids through the runtime boundary."""

    # input_ids: [B, T]，inputs_embeds: [B, T, D_qwen]；输出通常为 [4, B, T]。
    # Qwen native visual 位置编码依赖 compute_3d_position_ids。
    if qwen_model is None or not hasattr(qwen_model, "compute_3d_position_ids"):
        raise NotImplementedError("native Qwen visual inputs require qwen.model.compute_3d_position_ids")
    return qwen_model.compute_3d_position_ids(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        mm_token_type_ids=mm_token_type_ids,
    )


def qwen_ensure_native_visual_device(qwen: torch.nn.Module, device: torch.device) -> None:
    """Move Qwen native visual tower to the target device when needed."""

    # qwen_model 是 Qwen 内部模型。
    qwen_model = getattr(qwen, "model", None)
    # visual 是 Qwen native visual tower。
    visual = getattr(qwen_model, "visual", None)
    # 没有 visual tower 时无需处理。
    if visual is None:
        return
    # visual 参数不能仍在 meta 设备。
    if any(parameter.is_meta for parameter in visual.parameters()):
        raise RuntimeError("Qwen native visual parameters are still on meta device")
    # 如果 visual 参数或 buffer 不在目标设备，则整体迁移。
    if _qwen_module_needs_device_transfer(visual, device):
        visual.to(device=device)


def _qwen_module_needs_device_transfer(module: torch.nn.Module, device: torch.device) -> bool:
    # 遍历参数和 buffer。
    for tensor in tuple(module.parameters()) + tuple(module.buffers()):
        # meta tensor 表示模块尚未 materialize。
        if tensor.is_meta:
            return True
        # 任一 tensor 不在目标设备都需要迁移。
        if tensor.device != device:
            return True
    return False


def qwen_layer_type(text_model: torch.nn.Module, layer_index: int, *, default: str = "unknown") -> str:
    """Return the attention layer type for one Qwen layer."""

    # layer_type 当前存放在每个 decoder layer 上。
    return str(getattr(text_model.layers[layer_index], "layer_type", default))


def qwen_layer_types(text_model: torch.nn.Module) -> tuple[str, ...]:
    """Return all Qwen decoder layer types."""

    # 统一收集 full_attention/linear_attention 标记，供 schedule/cache/chunk 使用。
    return tuple(qwen_layer_type(text_model, index) for index in range(len(text_model.layers)))


def qwen_create_causal_mask(
        config: Any,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None,
        position_ids: torch.Tensor | None = None,
        or_mask_function: Any | None = None,
        and_mask_function: Any | None = None,
        block_sequence_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Create the Qwen full-attention mask without importing Transformers masking helpers."""

    # inputs_embeds: [B, Q, D]；attention_mask 若存在通常为 [B, KV]。
    # 当前生产训练不使用额外 mask factory；遇到复杂模式直接失败，避免样本间可见性错误。
    if or_mask_function is not None or and_mask_function is not None or block_sequence_ids is not None:
        raise NotImplementedError("custom Qwen mask functions are not supported by the local runtime helper")
    # 4D mask 视为调用方已构造好的 additive/block mask，直接传递。
    if attention_mask is not None and attention_mask.ndim == 4:
        return attention_mask
    # Qwen3.6 GUI VLA 是 decoder-only causal 模型；双向模式不属于当前生产训练路径。
    if not bool(getattr(config, "is_causal", True)):
        raise NotImplementedError("non-causal Qwen masks are not supported by the local runtime helper")

    # 统一基础元数据。
    batch_size = int(inputs_embeds.shape[0])
    query_length = int(inputs_embeds.shape[1])
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    attention_impl = str(getattr(config, "_attn_implementation", "eager"))

    # 2D padding mask 转成当前设备上的 bool mask，语义为 True=可见 token。
    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError("Qwen attention_mask must be 2D or 4D")
        attention_mask = attention_mask.to(device=device, dtype=torch.bool)

    # cache 存在时，kv 长度优先由 cache 协议决定。
    if past_key_values is not None:
        query_offset = past_key_values.get_seq_length()
        # 静态 cache 可能返回 tensor 长度，转换到当前设备方便后续广播。
        if isinstance(query_offset, torch.Tensor):
            query_offset = query_offset.to(device=device)
        # hybrid/full cache 若提供 get_mask_sizes，则使用它给出的 kv 长度和偏移。
        if hasattr(past_key_values, "get_mask_sizes"):
            key_value_length, key_value_offset = past_key_values.get_mask_sizes(query_length, 0)
        else:
            key_value_length = int(query_offset) + query_length
            key_value_offset = 0
    else:
        query_offset = 0
        key_value_offset = 0
        key_value_length = query_length if attention_mask is None else int(attention_mask.shape[-1])

    # FlashAttention 接收 None 或 2D padding mask；全可见时返回 None，让 FA2 走 is_causal fast path。
    if attention_impl in {"flash_attention_2", "flash_attention_3", "flash_attention_4"}:
        # packing 需要额外 block mask，当前本地 helper 不允许静默忽略。
        if _qwen_position_ids_indicate_packing(position_ids, batch_size=batch_size):
            raise NotImplementedError("packed position_ids are not supported with FlashAttention local causal mask")
        if attention_mask is None:
            return None
        # 右侧切到 kv 长度，flash_mask: [B, KV]；若没有 padding，返回 None。
        flash_mask = attention_mask[:, -int(key_value_length):]
        return None if bool(flash_mask.all().item()) else flash_mask

    # eager/sdpa 测试或调试路径构造 additive 4D mask：[B, 1, Q, KV]。
    return _qwen_additive_causal_mask(
        batch_size=batch_size,
        query_length=query_length,
        key_value_length=int(key_value_length),
        query_offset=query_offset,
        key_value_offset=key_value_offset,
        dtype=dtype,
        device=device,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )


def _qwen_additive_causal_mask(
        *,
        batch_size: int,
        query_length: int,
        key_value_length: int,
        query_offset: int | torch.Tensor,
        key_value_offset: int | torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
) -> torch.Tensor:
    # query_length=Q，key_value_length=KV，输出 additive mask [B, 1, Q, KV]。
    # query/key 逻辑位置用于构造 causal 可见性：key_position <= query_position。
    query_positions = torch.arange(query_length, device=device) + query_offset
    key_positions = torch.arange(key_value_length, device=device) + key_value_offset
    # allowed 形状 [Q, KV]，True 表示该 query 可以看到该 key。
    allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
    # 扩展到 batch 维。
    allowed = allowed.view(1, 1, query_length, key_value_length).expand(batch_size, 1, -1, -1).clone()

    # 无 cache 且 position_ids 呈 packed 序列时，禁止不同 packed segment 互相可见。
    packed_sequence_ids = _qwen_packed_sequence_ids(position_ids, batch_size=batch_size)
    if packed_sequence_ids is not None:
        same_sequence = packed_sequence_ids[:, :, None] == packed_sequence_ids[:, None, :]
        allowed = allowed & same_sequence[:, None, :, :]

    # padding mask 只作用于 key 维。
    if attention_mask is not None:
        key_padding_mask = attention_mask[:, -key_value_length:]
        allowed = allowed & key_padding_mask[:, None, None, :]

    # additive mask 用 0 表示可见，用 dtype 最小值表示不可见。
    min_dtype = torch.finfo(dtype).min
    return torch.where(allowed, torch.tensor(0.0, device=device, dtype=dtype), min_dtype)


def _qwen_position_ids_indicate_packing(
        position_ids: torch.Tensor | None,
        *,
        batch_size: int,
) -> bool:
    # 没有 position_ids 时无法表示 packed segment。
    if position_ids is None:
        return False
    # 只检测 [B, T] 文本 position；[4, B, T] 会在调用层拆出 text_position_ids。
    if position_ids.ndim != 2:
        return False
    # 获取 packed ids；存在非零 segment 即认为发生 packing。
    packed_ids = _qwen_packed_sequence_ids(position_ids, batch_size=batch_size)
    return packed_ids is not None


def _qwen_packed_sequence_ids(
        position_ids: torch.Tensor | None,
        *,
        batch_size: int,
) -> torch.Tensor | None:
    # 无 position_ids 或非 2D position 不检测 packing。
    if position_ids is None or position_ids.ndim != 2:
        return None
    # HF helper 允许 position_ids 未展开到 batch，这里保持兼容。
    if position_ids.shape[0] != batch_size:
        position_ids = position_ids.expand(batch_size, -1)
    # 相邻 position 差值不是 1 时认为进入新的 packed segment。
    first_dummy_value = position_ids[:, :1] - 1
    position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
    packed_ids = (position_diff != 1).cumsum(-1)
    # 全部为 0 表示每个 batch item 内只有一个普通序列。
    if bool((packed_ids[:, -1] == 0).all().item()):
        return None
    return packed_ids
