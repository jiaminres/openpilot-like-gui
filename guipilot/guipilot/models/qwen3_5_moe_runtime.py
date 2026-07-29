from __future__ import annotations

# dataclass 用于封装当前仍由第三方实现提供的 Qwen runtime helper。
from collections.abc import Callable
from dataclasses import dataclass

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache

    # 仅供静态分析和 IDE 跳转；qwen3_5_moe_local 的部分方法会在运行期反向导入本 Runtime。
    from guipilot.models.qwen3_5_moe_local import (
        GuiPilotQwen3_5MoeForConditionalGeneration,
        GuiPilotQwen3_5MoeModel,
        GuiPilotQwen3_5MoeTextModel,
        LocalQwen3_5MoeTextConfig,
    )

    from guipilot.training.continuous_batch import QwenContinuousCache
    from guipilot.training.qwen_lora_resident_training import (
        QwenReadOnlyTrainingCache,
    )


@dataclass(frozen=True, slots=True)
class Qwen3_5MoeRuntime:
    # DynamicCache 负责持有 Qwen full/linear attention 的 prefix cache 状态。
    DynamicCache: type[DynamicCache]
    # create_causal_mask 负责生成 full attention 层使用的 causal mask。
    create_causal_mask: Callable[..., torch.Tensor | None]
    # apply_mask_to_padding_states 负责在 linear attention 前屏蔽 padding token hidden states。
    apply_mask_to_padding_states: Callable[
        [torch.Tensor, torch.Tensor | None],
        torch.Tensor,
    ]
    # update_linear_attention_mask 负责生成 linear attention 层使用的 mask。
    update_linear_attention_mask: Callable[..., torch.Tensor | None]
    # rotary_position_embeddings 负责生成每层 attention 共享的 RoPE/M-RoPE cos/sin。
    rotary_position_embeddings: Callable[
        ...,
        tuple[torch.Tensor, torch.Tensor],
    ]
    # final_norm 负责执行 Qwen text_model 的最终 norm。
    final_norm: Callable[
        [GuiPilotQwen3_5MoeTextModel, torch.Tensor],
        torch.Tensor,
    ]
    # native_image_embeds 负责调用 Qwen 原生图像塔并返回 token embedding。
    native_image_embeds: Callable[..., torch.Tensor]
    # native_video_embeds 负责调用 Qwen 原生视频塔并返回 token embedding。
    native_video_embeds: Callable[..., torch.Tensor]
    # placeholder_mask 负责定位 image/video placeholder token 位置。
    placeholder_mask: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    # compute_3d_position_ids 负责 Qwen native visual 的 M-RoPE 位置编码。
    compute_3d_position_ids: Callable[..., torch.LongTensor]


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
        text_model: GuiPilotQwen3_5MoeTextModel,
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
    """Return the mask used by a Qwen linear-attention layer."""

    return text_model._update_linear_attn_mask(
        attention_mask,
        past_key_values,
        query_length=query_length,
    )


def qwen_rotary_position_embeddings(
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
        rope_position_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Qwen RoPE/M-RoPE position embeddings for decoder layers."""

    # hidden_states: [B, T, D_qwen]；rope_position_ids 通常为 [3, B, T]。
    # 返回 (cos, sin)，两个张量形状均为 [B, T, D_rope]，并与 hidden_states 使用相同 device/dtype。
    return text_model.rotary_emb(hidden_states, rope_position_ids)


def qwen_final_norm(
        text_model: GuiPilotQwen3_5MoeTextModel,
        hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Apply Qwen language-model final normalization."""

    # hidden_states: [B, T, D]；final norm 不改变形状。
    return text_model.norm(hidden_states)


def qwen_native_image_embeds(
        qwen: GuiPilotQwen3_5MoeForConditionalGeneration,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
) -> torch.Tensor:
    """Encode current native Qwen image inputs into token embeddings."""

    # ------------------------------- 校验图像 Patch 元数据 -------------------------------

    # pixel_values 形状为 [sum_i(T_i*H_i*W_i), C*T_patch*P_h*P_w]，第一维拼接全部图像 Patch。
    # image_grid_thw 形状为 [N_image, 3]，每行依次保存当前图像的 T_i、H_i、W_i 网格大小。
    if image_grid_thw is None:
        raise ValueError("image_grid_thw is required when pixel_values are provided")

    # ------------------------------- 执行 Qwen 原生视觉塔 -------------------------------

    # 确保 Qwen native visual tower 与 pixel_values 在同一设备。
    qwen_ensure_native_visual_device(qwen, pixel_values.device)

    # 视觉塔先把 Packed Patch [sum_i(S_i), D_patch] 编码为 [sum_i(S_i), D_vision]，其中 S_i=T_i*H_i*W_i。
    # 经过 spatial_merge_size x spatial_merge_size 合并和语言维投影后，pooler_output 是长度 N_image 的 tuple。
    # 第 i 项形状为 [S_i / spatial_merge_size^2, D_qwen]；当前 merge=2，因此视觉 Token 数缩为原来的 1/4。
    image_outputs = qwen.get_image_features(
        pixel_values,
        image_grid_thw,
        return_dict=True,
    )

    # cat 沿 Token 维重新拼接各图像，形状变为 [sum_i(S_i / spatial_merge_size^2), D_qwen]。
    # 该第一维等于文本序列中的图像占位 Token 总数；to 只对齐 device/dtype，不改变形状。
    return torch.cat(image_outputs.pooler_output, dim=0).to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )


def qwen_native_video_embeds(
        qwen: GuiPilotQwen3_5MoeForConditionalGeneration,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
) -> torch.Tensor:
    """Encode current native Qwen video inputs into token embeddings."""

    # ------------------------------- 校验视频 Patch 元数据 -------------------------------

    # pixel_values_videos 形状为 [sum_i(T_i*H_i*W_i), C*T_patch*P_h*P_w]，时间网格已折叠进第一维。
    # video_grid_thw 形状为 [N_video, 3]，每行依次保存当前视频的 T_i、H_i、W_i 网格大小。
    if video_grid_thw is None:
        raise ValueError("video_grid_thw is required when pixel_values_videos are provided")

    # ------------------------------- 执行 Qwen 原生视觉塔 -------------------------------

    # 确保 Qwen native visual tower 与 pixel_values_videos 在同一设备。
    qwen_ensure_native_visual_device(qwen, pixel_values_videos.device)

    # 视觉塔先把 Packed Patch [sum_i(S_i), D_patch] 编码为 [sum_i(S_i), D_vision]，其中 S_i=T_i*H_i*W_i。
    # Merger 合并空间 Patch 并投影到语言维后，pooler_output 第 i 项为
    # [S_i / spatial_merge_size^2, D_qwen]；时间网格 T_i 不参与 spatial merge。
    video_outputs = qwen.get_video_features(
        pixel_values_videos,
        video_grid_thw,
        return_dict=True,
    )

    # cat 沿 Token 维拼成 [sum_i(S_i / spatial_merge_size^2), D_qwen]；to 不改变形状。
    return torch.cat(video_outputs.pooler_output, dim=0).to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )


def qwen_placeholder_mask(
        qwen_model: GuiPilotQwen3_5MoeModel,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        *,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Qwen image/video placeholder masks for native visual embeddings."""

    # input_ids 形状为 [B, T]；先按 image/video token id 得到两类布尔占位 Mask [B, T]。
    # 每个 Mask 再沿 Hidden 维广播为 [B, T, D_qwen]，与 inputs_embeds 使用完全相同的坐标。
    # image_features/video_features 分别为 [N_visual_tokens, D_qwen]
    return qwen_model.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=image_features,
        video_features=video_features,
    )


def qwen_compute_3d_position_ids(
        qwen_model: GuiPilotQwen3_5MoeModel,
        *,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_grid_thw: torch.LongTensor | None,
        video_grid_thw: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ),
        mm_token_type_ids: torch.IntTensor | None,
) -> torch.LongTensor:
    """Compute Qwen native visual 3D position ids through the runtime boundary."""

    # input_ids、attention_mask 和 mm_token_type_ids 形状均为 [B, T]；grid_thw 形状为 [N_media, 3]。
    # 当前本地 Qwen 返回 position_ids [3, B, T]，第一维依次是 temporal、height、width 三组 M-RoPE 坐标。
    # 文本 Token 在三组坐标上使用相同顺序位置；视觉 Token 根据对应媒体的 T/H/W 网格展开位置。
    return qwen_model.compute_3d_position_ids(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        mm_token_type_ids=mm_token_type_ids,
    )


def qwen_ensure_native_visual_device(
        qwen: GuiPilotQwen3_5MoeForConditionalGeneration,
        device: torch.device,
) -> None:
    """Move Qwen native visual tower to the target device when needed."""

    # visual 是 Qwen native visual tower。
    visual = qwen.model.visual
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


def qwen_layer_type(text_model: GuiPilotQwen3_5MoeTextModel, layer_index: int) -> str:
    """返回指定 Qwen decoder layer 的 attention 类型。"""

    # layers[layer_index].layer_type 由本地 Qwen 构图阶段写入，值为 full_attention 或 linear_attention。
    return str(text_model.layers[layer_index].layer_type)


def qwen_layer_types(text_model: GuiPilotQwen3_5MoeTextModel) -> tuple[str, ...]:
    """按 decoder layer 下标返回完整 attention 类型表。"""

    # range(len(layers)) 保证结果下标与模型层下标严格一致，供 schedule、KV cache 和 chunk 调度复用。
    return tuple(qwen_layer_type(text_model, index) for index in range(len(text_model.layers)))


def qwen_create_causal_mask(
        config: LocalQwen3_5MoeTextConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ),
) -> torch.Tensor | None:
    """构造 Qwen Full Attention 使用的 Causal/Padding Mask。"""

    # ------------------------------- 校验生产 Attention 协议 -------------------------------

    # inputs_embeds 形状为 [B, Q, D]；attention_mask 若存在，通常为 [B, KV]。
    # 生产 flash-attn 路径不接收 HF additive/block 4D mask。
    if attention_mask is not None and attention_mask.ndim == 4:
        raise ValueError("Qwen flash attention does not accept additive 4D masks")

    # Qwen3.6 GUI VLA 是 decoder-only causal 模型；双向模式不属于当前生产训练路径。
    if not bool(getattr(config, "is_causal", True)):
        raise NotImplementedError(
            "non-causal Qwen masks are not supported by the local runtime helper"
        )

    # ------------------------------- 解析 Attention 基础元数据 -------------------------------

    # query_length 对应输入的 Q 维。
    query_length = int(inputs_embeds.shape[1])

    # device 是 Mask 最终参与 Attention 计算的设备。
    device = inputs_embeds.device

    # attention_impl 固定生产 Attention 后端；当前仅支持 flash_attention_2。
    attention_impl = str(
        getattr(config, "_attn_implementation", "flash_attention_2")
    )

    # ------------------------------- 规范化二维 Padding Mask -------------------------------

    # 2D Padding Mask 转成当前设备上的 bool Mask，语义为 True=可见 Token。
    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError("Qwen flash attention_mask must be 2D")

        attention_mask = attention_mask.to(device=device, dtype=torch.bool)

    # ------------------------------- 解析 Key/Value 序列长度 -------------------------------

    # Cache 存在时，KV 长度优先由 Cache 协议决定。
    if past_key_values is not None:
        # query_offset 是当前 Query 之前已经提交到 Cache 的 Token 数。
        query_offset = past_key_values.get_seq_length()

        # 静态 Cache 可能返回 Tensor 长度，转换到当前设备方便后续广播。
        if isinstance(query_offset, torch.Tensor):
            query_offset = query_offset.to(device=device)

        # Hybrid/Full Cache 若提供 get_mask_sizes，则使用 Cache 计算出的真实 KV 长度。
        if hasattr(past_key_values, "get_mask_sizes"):
            key_value_length, _ = past_key_values.get_mask_sizes(query_length, 0)

        # 通用 Cache 没有 get_mask_sizes 时，KV 长度等于已有 Prefix 加当前 Query。
        else:
            key_value_length = int(query_offset) + query_length

    # 没有 Cache 时，KV 长度来自当前 Query 或显式 Padding Mask 宽度。
    else:
        key_value_length = (
            query_length
            if attention_mask is None
            else int(attention_mask.shape[-1])
        )

    # ------------------------------- 构造 FlashAttention Mask -------------------------------

    # FlashAttention 接收 None 或 2D padding mask；全可见时返回 None，让 FA2 走 is_causal fast path。
    if attention_impl == "flash_attention_2":
        # 没有 Padding 时不构造显式 Mask，由 FlashAttention 直接执行 causal fast path。
        if attention_mask is None:
            return None

        # 生产路径的 Mask 通常只覆盖当前 Suffix，宽度小于逻辑 KV 总长，因此该切片基本原样返回。
        # 只有 Mask 宽于真实 KV 序列时，才会从右侧截取与 key_value_length 对齐的部分。
        flash_mask = attention_mask[:, -int(key_value_length):]

        # 全部 Token 可见时返回 None；存在 Padding 时返回二维 bool Mask。
        return None if bool(flash_mask.all().item()) else flash_mask

    # ------------------------------- 拒绝非生产 Attention 后端 -------------------------------

    # 当前本地 Runtime 只实现 FlashAttention 2 的 Mask 协议。
    raise RuntimeError("Qwen full attention mask generation requires flash_attention_2")
