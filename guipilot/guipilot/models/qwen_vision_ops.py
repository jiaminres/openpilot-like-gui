from __future__ import annotations

# 本文件只放 Qwen 原生视觉塔的训练关键算子包装。
# CUDA 生产路径要求显式使用 flash-attn/Triton；CPU native 只用于单元测试和数学参考。

from typing import Any

import torch
import torch.nn.functional as F

try:
    # flash-attn 的 RoPE 包装是 torch.autograd.Function，forward/backward 都走 Triton kernel。
    from flash_attn.layers.rotary import apply_rotary_emb as _flash_apply_rotary_emb
except ImportError:
    # CUDA 视觉训练调用时会硬失败；这里不在 import 阶段打断 CPU 单测。
    _flash_apply_rotary_emb = None

try:
    # triton 提供 position embedding 插值的 forward/backward 自定义 kernel。
    import triton
    import triton.language as tl
except ImportError:
    # CUDA 生产路径会硬失败；CPU reference 不依赖 Triton。
    triton = None
    tl = None


def apply_flash_attn_vision_rotary(
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用 flash-attn 的可反向 RoPE kernel 旋转 Qwen 视觉 q/k。"""

    # ------------------------------- 校验 CUDA Kernel 前提 -------------------------------

    # query_states/key_states: [S, H, Dh]，cos_half/sin_half: [S, Dh/2]。
    # 视觉训练生产路径必须在 CUDA 上执行，否则 flash-attn kernel 不具备意义。
    if not query_states.is_cuda or not key_states.is_cuda:
        raise RuntimeError("Qwen native visual RoPE requires CUDA tensors")

    # flash-attn RoPE 包缺失时直接失败，不回退到 Python 乘加路径。
    if _flash_apply_rotary_emb is None:
        raise RuntimeError("Qwen native visual RoPE requires flash_attn.layers.rotary.apply_rotary_emb")

    # q/k 必须同设备同 dtype，避免隐式拷贝或混合精度错误。
    if query_states.device != key_states.device:
        raise RuntimeError("Qwen native visual RoPE query/key tensors must be on the same device")

    if query_states.dtype != key_states.dtype:
        raise RuntimeError("Qwen native visual RoPE query/key tensors must have the same dtype")

    # ------------------------------- 校验 RoPE 张量布局 -------------------------------

    # flash-attn 需要 half rotary dim 的 cos/sin，形状为 [S, Dh/2]。
    if cos_half.shape != sin_half.shape:
        raise RuntimeError("Qwen native visual RoPE cos/sin tensors must have the same shape")

    if cos_half.ndim != 2 or cos_half.shape[0] != query_states.shape[0]:
        raise RuntimeError("Qwen native visual RoPE cos/sin must have shape [S, Dh/2]")

    if cos_half.shape[-1] * 2 > query_states.shape[-1]:
        raise RuntimeError("Qwen native visual RoPE rotary dimension exceeds query/key head dimension")

    # ------------------------------- 旋转 Query 与 Key -------------------------------

    # interleaved=False 表示 GPT-NeoX/Qwen 风格：前半维和后半维配对旋转。
    # 例如 Dh=8 时配对为 (0,4),(1,5),(2,6),(3,7)，不是 (0,1),(2,3) 的逐维交替配对。
    # flash-attn 接口使用 [B, S, H, Dh]；视觉塔这里是 packed [S, H, Dh]，所以临时补 batch 维。
    query_rotated = _flash_apply_rotary_emb(
        query_states.unsqueeze(0).contiguous(),
        cos_half.to(device=query_states.device, dtype=query_states.dtype).contiguous(),
        sin_half.to(device=query_states.device, dtype=query_states.dtype).contiguous(),
        interleaved=False,
        inplace=False,
    ).squeeze(0)

    # key 使用同一组视觉二维 RoPE，并保持同样的前半/后半维配对语义。
    key_rotated = _flash_apply_rotary_emb(
        key_states.unsqueeze(0).contiguous(),
        cos_half.to(device=key_states.device, dtype=key_states.dtype).contiguous(),
        sin_half.to(device=key_states.device, dtype=key_states.dtype).contiguous(),
        interleaved=False,
        inplace=False,
    ).squeeze(0)

    # 返回 [S, H, Dh]，后续 attention 分发接口继续消费原布局。
    return query_rotated, key_rotated


def qwen_vision_position_embedding_native(
        pos_embed_weight: torch.Tensor,
        bilinear_indices: torch.Tensor,
        bilinear_weights: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference: 根据四角索引和权重生成视觉 position embedding。"""

    # ------------------------------- Gather 四角位置并加权 -------------------------------

    # pos_embed_weight: [P, D]，bilinear_indices/bilinear_weights: [4, S]。
    # F.embedding 保持和原 self.pos_embed(bilinear_indices) 语义一致。
    gathered = F.embedding(bilinear_indices.to(dtype=torch.long), pos_embed_weight)
    # gathered: [4, S, D]；按四角权重求和后输出 [S, D]。
    return (gathered * bilinear_weights[:, :, None].to(gathered.dtype)).sum(0).to(pos_embed_weight.dtype)


def qwen_vision_position_embedding(
        pos_embed_weight: torch.Tensor,
        bilinear_indices: torch.Tensor,
        bilinear_weights: torch.Tensor,
) -> torch.Tensor:
    """生产入口：CUDA 使用带 backward 的 Triton 算子，CPU 使用 reference。"""

    # ------------------------------- CPU 数学参考路径 -------------------------------

    # 输入: position table [P, D] + 双线性 metadata [4, S]；输出视觉 position embedding [S, D]。
    # CPU 路径只用于单测和数学参考；生产训练在 CUDA 上会进入下面的 Triton 分支。
    if not pos_embed_weight.is_cuda:
        return qwen_vision_position_embedding_native(pos_embed_weight, bilinear_indices, bilinear_weights)

    # ------------------------------- 校验 CUDA Triton 输入 -------------------------------

    # CUDA 上必须具备 Triton runtime，不允许静默回退到 eager gather。
    if triton is None or tl is None:
        raise RuntimeError("Qwen native visual position interpolation requires Triton on CUDA")

    # metadata 必须已经位于同一 CUDA 设备，避免训练中隐藏 H2D 同步。
    if not bilinear_indices.is_cuda or not bilinear_weights.is_cuda:
        raise RuntimeError("Qwen native visual position interpolation metadata must be CUDA tensors")

    if bilinear_indices.device != pos_embed_weight.device or bilinear_weights.device != pos_embed_weight.device:
        raise RuntimeError("Qwen native visual position interpolation tensors must be on the same CUDA device")

    # Triton kernel 要求四角索引/权重形状为 [4, S]。
    if bilinear_indices.ndim != 2 or bilinear_weights.ndim != 2 or bilinear_indices.shape[0] != 4:
        raise RuntimeError("Qwen native visual position interpolation expects bilinear_indices with shape [4, S]")

    if bilinear_weights.shape != bilinear_indices.shape:
        raise RuntimeError("Qwen native visual position interpolation weights must match indices shape")

    # ------------------------------- 调用可反向 Triton Function -------------------------------

    # contiguous 元数据让 Triton pointer arithmetic 可预测。
    return _QwenVisionPositionEmbeddingFunction.apply(
        pos_embed_weight,
        bilinear_indices.to(dtype=torch.long).contiguous(),
        bilinear_weights.to(dtype=torch.float32).contiguous(),
    )


if triton is not None and tl is not None:
    @triton.jit
    def _qwen_vision_position_embedding_fwd_kernel(
            weight_ptr,
            indices_ptr,
            weights_ptr,
            output_ptr,
            token_count: tl.constexpr,
            hidden_dim: tl.constexpr,
            block_tokens: tl.constexpr,
            block_dim: tl.constexpr,
    ):
        # 一个 Triton program 负责输出矩阵 [S, D] 的一个 [block_tokens, block_dim] tile。
        # pid_token/pid_dim 将输出矩阵 [S, D] 切成二维 tile。
        pid_token = tl.program_id(0)

        pid_dim = tl.program_id(1)

        # token_offsets 是当前 tile 覆盖的视觉 token 下标。
        token_offsets = pid_token * block_tokens + tl.arange(0, block_tokens)

        # dim_offsets 是当前 tile 覆盖的 hidden 维度下标。
        dim_offsets = pid_dim * block_dim + tl.arange(0, block_dim)

        # mask 标记 tile 内有效的 [token, dim] 元素。
        token_mask = token_offsets < token_count

        dim_mask = dim_offsets < hidden_dim

        mask = token_mask[:, None] & dim_mask[None, :]

        # 四个角点的 position table 行号。
        idx0 = tl.load(indices_ptr + token_offsets, mask=token_mask, other=0)
        idx1 = tl.load(indices_ptr + token_count + token_offsets, mask=token_mask, other=0)
        idx2 = tl.load(indices_ptr + token_count * 2 + token_offsets, mask=token_mask, other=0)
        idx3 = tl.load(indices_ptr + token_count * 3 + token_offsets, mask=token_mask, other=0)

        # 四个角点对应的双线性插值权重。
        w0 = tl.load(weights_ptr + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w1 = tl.load(weights_ptr + token_count + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w2 = tl.load(weights_ptr + token_count * 2 + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w3 = tl.load(weights_ptr + token_count * 3 + token_offsets, mask=token_mask, other=0.0).to(tl.float32)

        # 读取 position table 四角 embedding。
        v0 = tl.load(
            weight_ptr + idx0[:, None] * hidden_dim + dim_offsets[None, :],
            mask=mask,
            other=0.0).to(tl.float32)

        v1 = tl.load(
            weight_ptr + idx1[:, None] * hidden_dim + dim_offsets[None, :],
            mask=mask,
            other=0.0).to(tl.float32)

        v2 = tl.load(
            weight_ptr + idx2[:, None] * hidden_dim + dim_offsets[None, :],
            mask=mask,
            other=0.0).to(tl.float32)

        v3 = tl.load(
            weight_ptr + idx3[:, None] * hidden_dim + dim_offsets[None, :],
            mask=mask,
            other=0.0).to(tl.float32)

        # 双线性加权求和，结果写入 [S, D]。
        out = v0 * w0[:, None] + v1 * w1[:, None] + v2 * w2[:, None] + v3 * w3[:, None]

        tl.store(
            output_ptr + token_offsets[:, None] * hidden_dim + dim_offsets[None, :],
            out,
            mask=mask)


    @triton.jit
    def _qwen_vision_position_embedding_bwd_kernel(
            grad_output_ptr,
            indices_ptr,
            weights_ptr,
            grad_weight_ptr,
            token_count: tl.constexpr,
            hidden_dim: tl.constexpr,
            block_tokens: tl.constexpr,
            block_dim: tl.constexpr,
    ):
        # 一个 Triton program 负责 grad_output [S, D] 的一个 [block_tokens, block_dim] tile。
        # pid_token/pid_dim 将 grad_output [S, D] 切成二维 tile。
        pid_token = tl.program_id(0)
        pid_dim = tl.program_id(1)

        # token_offsets 是当前 tile 的视觉 token 下标。
        token_offsets = pid_token * block_tokens + tl.arange(0, block_tokens)

        # dim_offsets 是当前 tile 的 hidden 维度下标。
        dim_offsets = pid_dim * block_dim + tl.arange(0, block_dim)

        # mask 标记有效元素。
        token_mask = token_offsets < token_count
        dim_mask = dim_offsets < hidden_dim
        mask = token_mask[:, None] & dim_mask[None, :]

        # grad_output 是 loss 对插值后 position embedding 的梯度。
        grad_output = tl.load(
            grad_output_ptr + token_offsets[:, None] * hidden_dim + dim_offsets[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        # 四个角点索引。
        idx0 = tl.load(indices_ptr + token_offsets, mask=token_mask, other=0)
        idx1 = tl.load(indices_ptr + token_count + token_offsets, mask=token_mask, other=0)
        idx2 = tl.load(indices_ptr + token_count * 2 + token_offsets, mask=token_mask, other=0)
        idx3 = tl.load(indices_ptr + token_count * 3 + token_offsets, mask=token_mask, other=0)

        # 四个角点权重。
        w0 = tl.load(weights_ptr + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w1 = tl.load(weights_ptr + token_count + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w2 = tl.load(weights_ptr + token_count * 2 + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        w3 = tl.load(weights_ptr + token_count * 3 + token_offsets, mask=token_mask, other=0.0).to(tl.float32)

        # 多个视觉 token 可能引用同一 position row，必须 atomic_add 回 position table 梯度。
        tl.atomic_add(
            grad_weight_ptr + idx0[:, None] * hidden_dim + dim_offsets[None, :],
            grad_output * w0[:, None],
            sem="relaxed",
            mask=mask,
        )
        tl.atomic_add(
            grad_weight_ptr + idx1[:, None] * hidden_dim + dim_offsets[None, :],
            grad_output * w1[:, None],
            sem="relaxed",
            mask=mask,
        )
        tl.atomic_add(
            grad_weight_ptr + idx2[:, None] * hidden_dim + dim_offsets[None, :],
            grad_output * w2[:, None],
            sem="relaxed",
            mask=mask,
        )
        tl.atomic_add(
            grad_weight_ptr + idx3[:, None] * hidden_dim + dim_offsets[None, :],
            grad_output * w3[:, None],
            sem="relaxed",
            mask=mask,
        )


class _QwenVisionPositionEmbeddingFunction(torch.autograd.Function):
    """Triton autograd Function：forward 插值，backward 回写 position table 梯度。"""

    @staticmethod
    def forward(
            ctx: Any,
            pos_embed_weight: torch.Tensor,
            bilinear_indices: torch.Tensor,
            bilinear_weights: torch.Tensor,
    ) -> torch.Tensor:
        # ------------------------------- 分配输出与规划 Triton Grid -------------------------------

        # pos_embed_weight: [P, D]；bilinear_indices/bilinear_weights: [4, S]。
        # token_count 是输出视觉 token 数，hidden_dim 是 position embedding 宽度。
        token_count = int(bilinear_indices.shape[1])

        hidden_dim = int(pos_embed_weight.shape[1])

        # 输出与 position table dtype 一致。
        output = torch.empty(
            (token_count, hidden_dim),
            device=pos_embed_weight.device,
            dtype=pos_embed_weight.dtype,
        )

        # tile 大小固定，覆盖 Qwen 视觉塔常见 hidden_dim，同时保持寄存器压力可控。
        block_tokens = 16

        block_dim = min(64, triton.next_power_of_2(hidden_dim))

        grid = (triton.cdiv(token_count, block_tokens), triton.cdiv(hidden_dim, block_dim))

        # ------------------------------- 执行 Forward Kernel -------------------------------

        # 启动 forward kernel。
        _qwen_vision_position_embedding_fwd_kernel[grid](
            pos_embed_weight,
            bilinear_indices,
            bilinear_weights,
            output,
            token_count,
            hidden_dim,
            block_tokens,
            block_dim,
        )

        # backward 只需要 indices/weights 和 position table 形状。
        ctx.save_for_backward(bilinear_indices, bilinear_weights)
        ctx.num_embeddings = int(pos_embed_weight.shape[0])
        ctx.hidden_dim = hidden_dim
        ctx.block_tokens = block_tokens
        ctx.block_dim = block_dim

        # 返回插值后的 [S, D] position embedding。
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        # ------------------------------- 恢复 Forward Metadata -------------------------------

        # grad_output: [S, D]，需要按四角索引累计回 grad_weight: [P, D]。
        # 取回 forward 保存的四角索引和权重。
        bilinear_indices, bilinear_weights = ctx.saved_tensors
        token_count = int(bilinear_indices.shape[1])
        hidden_dim = int(ctx.hidden_dim)

        # grad_weight 是 loss 对 position table 的梯度。
        grad_weight = torch.zeros(
            (int(ctx.num_embeddings), hidden_dim),
            device=grad_output.device,
            dtype=grad_output.dtype,
        )

        # ------------------------------- 执行 Backward Atomic-Add Kernel -------------------------------

        # backward tile 与 forward 对齐。
        grid = (
            triton.cdiv(token_count, int(ctx.block_tokens)),
            triton.cdiv(hidden_dim, int(ctx.block_dim)),
        )

        # 启动 backward kernel，按四角权重 atomic_add 回 position table 梯度。
        _qwen_vision_position_embedding_bwd_kernel[grid](
            grad_output.contiguous(),
            bilinear_indices,
            bilinear_weights,
            grad_weight,
            token_count,
            hidden_dim,
            int(ctx.block_tokens),
            int(ctx.block_dim),
        )

        # bilinear_indices/bilinear_weights 是非训练 metadata，不回传梯度。
        return grad_weight, None, None
