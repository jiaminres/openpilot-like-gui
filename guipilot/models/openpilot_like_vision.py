from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True, slots=True)
class OpenpilotLikeVisionConfig:
    # 该配置描述“第二视觉编码器”：它只处理历史帧压缩 memory，不处理当前高保真 Qwen 原生图像。
    # One action-source RGB picture becomes six YUV420 planes; never a two-picture pair.
    input_channels: int = 6

    # image_height/image_width 是 openpilot_like 历史视觉编码器固定训练分辨率。
    image_height: int = 384
    image_width: int = 672

    # stem_channels 是第一层 stride=4 卷积后的通道宽度 C0。
    stem_channels: int = 192

    # stage0_blocks 是 stem 分辨率上的 ConvMixer block 数。
    stage0_blocks: int = 4

    # stage1_channels/stage1_blocks 是 H/8,W/8 分辨率上的卷积混合阶段。
    stage1_channels: int = 384
    stage1_blocks: int = 12

    # stage2_channels/stage2_blocks/stage2_heads 是 H/16,W/16 分辨率上的 attention 阶段。
    stage2_channels: int = 768
    stage2_blocks: int = 12
    stage2_heads: int = 24

    # stage3_channels/stage3_blocks/stage3_heads 是 H/32,W/32 分辨率上的最终 attention 阶段。
    stage3_channels: int = 1024
    stage3_blocks: int = 8
    stage3_heads: int = 32

    # output_hidden_dim 是每个历史 clip 编码后的 memory 向量宽度 D_mem。
    output_hidden_dim: int = 4096

    # encoder_mlp_dim 是最终池化向量进入输出 MLP 的中间维度。
    encoder_mlp_dim: int = 8192

    # 保留既有配置字段名；>0 同时限制训练/推理每次编码的 clip 数，0 表示整批编码。
    training_clip_chunk_size: int = 4


@dataclass(frozen=True, slots=True)
class VisualMemoryBridgeConfig:
    # bridge 负责把 openpilot_like 输出的 D_mem 向量转成 Qwen 文本 hidden 维度的 memory token。
    # memory_hidden_dim 必须等于 OpenpilotLikeVisionConfig.output_hidden_dim。
    memory_hidden_dim: int = 4096
    # qwen_hidden_dim 是 bridge 输出宽度，必须与目标 Qwen 文本 embedding hidden 对齐。
    qwen_hidden_dim: int = 2048
    # bridge_hidden_dim 是 memory -> Qwen hidden 两层投影之间的中间维度。
    bridge_hidden_dim: int = 4096
    # 历史 token 的序列位置由主干处理；bridge 不再建立独立的帧号查表参数。
    # 该标记写入模型配置，使结构变化可被 checkpoint 迁移和恢复显式识别。
    history_position_encoding: str = "backbone_only"

    def __post_init__(self) -> None:
        if self.history_position_encoding != "backbone_only":
            raise ValueError("history_position_encoding must be backbone_only")


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        # weight/bias 只对应通道维 C；空间 H/W 和 batch 维不拥有独立参数。
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def reset_parameters(self) -> None:
        # LayerNorm 缩放参数恢复为 1，偏置恢复为 0，与构造函数初始化保持一致。
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]，LayerNorm 只能直接规范化最后一维，所以先换成 [B, H, W, C]。
        x = x.permute(0, 2, 3, 1)
        # 在通道维 C 上做 LayerNorm，形状保持 [B, H, W, C]。
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        # 还原卷积路径布局，输出 [B, C, H, W]。
        return x.permute(0, 3, 1, 2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # RMSNorm 只保留缩放参数，不使用 bias；dim 对应最后一维 hidden 宽度。
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        # RMSNorm 初始只做单位缩放。
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]，最后一维做 RMSNorm，前面的 batch/token 维保持不变。
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        # 输出形状仍为 [..., D]。
        return x * torch.rsqrt(variance + self.eps) * self.weight


class ConvMixerBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        expanded = channels * 2

        # token_mixer 分两类混合：
        # 1x1 Conv 负责跨通道混合并升维 C -> 2C；
        # depthwise 7x7 Conv 设置 groups=2C，每个通道只看自己的 7x7 空间邻域，不跨通道混合；
        # 最后的 1x1 Conv 再做跨通道混合并投回 2C -> C。
        self.token_norm = LayerNorm2d(channels)

        self.token_mixer = nn.Sequential(
            nn.Conv2d(channels, expanded, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(expanded, expanded, kernel_size=7, padding=3, groups=expanded),
            nn.GELU(),
            nn.Conv2d(expanded, channels, kernel_size=1),
        )

        # channel_mlp 只使用 1x1 Conv，所以每个空间位置独立执行通道 MLP: C -> 4C -> C。
        # 它不扩大空间感受野，只负责重新组合每个像素位置上的通道特征。
        self.channel_norm = LayerNorm2d(channels)

        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]；token_mixer 是 1x1 -> depthwise 7x7 -> 1x1，输出仍为 [B, C, H, W]。
        y = x + self.token_mixer(self.token_norm(x))
        # channel_mlp 只混合通道维 C，空间 H/W 不变，最终输出 [B, C, H, W]。
        return y + self.channel_mlp(self.channel_norm(y))


class NonOverlappingPatchConv2d(nn.Module):
    """Conv2d 等价实现：仅用于 kernel_size == stride、padding=0、groups=1 的非重叠块卷积。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool = True):
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (int(kernel_size), int(kernel_size))
        self.stride = self.kernel_size
        self.padding = (0, 0)
        self.groups = 1
        self.input_size = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.weight = nn.Parameter(torch.empty(self.out_channels, self.in_channels, *self.kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 初始化策略与 nn.Conv2d 保持一致，方便替换现有 downsample 卷积。
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _fan_out = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]；该层只处理非重叠 patch，所以 H/W 必须能被 kernel_size 整除。
        if x.ndim != 4:
            raise ValueError("NonOverlappingPatchConv2d expects input shape [B, C, H, W]")
        batch, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {channels}")
        kernel_h, kernel_w = self.kernel_size
        if height % kernel_h != 0 or width % kernel_w != 0:
            raise ValueError(f"height and width must be divisible by kernel_size={self.kernel_size}")
        out_h, out_w = height // kernel_h, width // kernel_w
        # unfold 按 stride=kernel_size 切非重叠块: [B,C,H,W] -> [B,C,out_h,out_w,Kh,Kw]。
        patches = x.unfold(2, kernel_h, kernel_h).unfold(3, kernel_w, kernel_w)
        # 每个 patch 展平成一行: [B,out_h,out_w,C,Kh,Kw] -> [B*out_h*out_w, C*Kh*Kw]。
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, self.input_size)
        # 卷积核同样展平成线性层权重，执行与 Conv2d 完全等价的矩阵乘。
        output = F.linear(patches, self.weight.view(self.out_channels, self.input_size), self.bias)
        # 还原卷积输出布局: [B*out_h*out_w,C_out] -> [B,C_out,out_h,out_w]。
        return output.view(batch, out_h, out_w, self.out_channels).permute(0, 3, 1, 2).contiguous()


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int):
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}")
        # channels=C，heads=H，head_dim=Dh；必须满足 C=H*Dh。
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        # AttentionBlock 在展平后的空间 token 序列上工作，输入/输出都是 [B, N, C]。
        self.attn_norm = nn.LayerNorm(channels)
        # qkv 一次线性投影生成三组向量，避免三次独立 Linear 调用。
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.mlp_norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]，N 是展平后的空间 token 数，C 是当前 stage 通道宽度。
        batch, tokens, channels = x.shape
        # attention 前 LayerNorm 保持 [B, N, C]。
        a = self.attn_norm(x)
        # qkv: [B, N, C] -> [B, N, 3, H, Dh]。
        qkv = self.qkv(a).view(batch, tokens, 3, self.heads, self.head_dim)
        # q/k/v: [B, H, N, Dh]，适配 scaled_dot_product_attention。
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # attention 输出 [B, H, N, Dh]。
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        # 合并 head，恢复为 [B, N, C]。
        a = a.transpose(1, 2).contiguous().view(batch, tokens, channels)
        # attention 残差后仍为 [B, N, C]。
        y = x + self.proj(a)
        # MLP 按 token 逐位置执行 [B, N, C] -> [B, N, 4C] -> [B, N, C]。
        return y + self.mlp(self.mlp_norm(y))


class OpenpilotLikeVisionEncoder(nn.Module):
    def __init__(self, config: OpenpilotLikeVisionConfig = OpenpilotLikeVisionConfig()):
        super().__init__()
        self.config = config
        # stem 用 stride=4 快速降低历史 clip 的空间分辨率，输出 [N, C0, H/4, W/4]。
        self.stem = nn.Conv2d(
            config.input_channels,
            config.stem_channels,
            kernel_size=7,
            stride=4,
            padding=3
        )

        # stage0 仍在 H/4,W/4 上做轻量卷积混合，避免过早进入高成本全局 attention。
        self.stage0 = nn.Sequential(
            *(ConvMixerBlock(config.stem_channels) for _ in range(config.stage0_blocks))
        )

        # down1 是 kernel=stride=2 的非重叠块卷积，可用 unfold + linear 避免通用 Conv2d 调度开销。
        self.down1 = NonOverlappingPatchConv2d(
            config.stem_channels,
            config.stage1_channels,
            kernel_size=2,
        )

        self.stage1 = nn.Sequential(
            *(ConvMixerBlock(config.stage1_channels) for _ in range(config.stage1_blocks))
        )

        # down2 同样是非重叠块卷积，进入 H/16,W/16；从这里开始展平成 token 序列执行全局 attention。
        self.down2 = NonOverlappingPatchConv2d(
            config.stage1_channels,
            config.stage2_channels,
            kernel_size=2,
        )

        # 默认 384x672 在 stride=16 后得到 24x42 个 stage2 token。
        h2, w2 = self._conv_hw(config.image_height, config.image_width, total_stride=16)

        # stage2_pos 是可训练空间位置表，形状 [1, H2*W2, C2]，与展平 token 逐位置相加。
        self.stage2_pos = nn.Parameter(torch.zeros(1, h2 * w2, config.stage2_channels))

        self.stage2 = nn.ModuleList(
            AttentionBlock(config.stage2_channels, config.stage2_heads) for _ in range(config.stage2_blocks)
        )

        # down3 进入 H/32,W/32；默认 384x672 对应 12x21 个 stage3 token。
        self.down3 = NonOverlappingPatchConv2d(config.stage2_channels, config.stage3_channels, kernel_size=2)
        h3, w3 = h2 // 2, w2 // 2
        if h3 <= 0 or w3 <= 0:
            raise ValueError("Vision input is too small after down3")

        # stage3_pos 只覆盖固定训练分辨率的最终空间 token 表。
        self.stage3_pos = nn.Parameter(torch.zeros(1, h3 * w3, config.stage3_channels))
        self.stage3 = nn.ModuleList(
            AttentionBlock(config.stage3_channels, config.stage3_heads) for _ in range(config.stage3_blocks)
        )

        # out_mlp 把最终空间平均池化后的 C3 向量映射到 D_mem，供 VisualMemoryBridge 消费。
        self.out_norm = nn.LayerNorm(config.stage3_channels)
        self.out_mlp = nn.Sequential(
            nn.Linear(config.stage3_channels, config.encoder_mlp_dim),
            nn.GELU(),
            nn.Linear(config.encoder_mlp_dim, config.output_hidden_dim),
        )

    def reset_parameters(self) -> None:
        # stage2/stage3 位置表是 OpenpilotLikeVisionEncoder 自己持有的裸 Parameter。
        # 子模块 Linear/Conv/Norm 的初始化由各自 reset_parameters 负责。
        nn.init.zeros_(self.stage2_pos)
        nn.init.zeros_(self.stage3_pos)

    @staticmethod
    def _conv_hw(height: int, width: int, total_stride: int) -> tuple[int, int]:
        # 位置表是固定网格参数，所以输入尺寸必须能被累计 stride 整除。
        if height % total_stride != 0 or width % total_stride != 0:
            raise ValueError(f"height and width must be divisible by {total_stride}")
        return height // total_stride, width // total_stride

    def forward(self, history_clips: torch.Tensor) -> torch.Tensor:
        # ------------------------------- 规范化历史视觉 Batch 布局 -------------------------------

        # 历史视觉允许两种布局：带 memory 维的 [B, M, C, H, W]，或已经展平的 [N, C, H, W]。
        if history_clips.ndim == 5:
            # history_clips: [B, M, C, H, W]，先把历史槽位 M 合并到 batch 维做视觉编码。
            batch, memory, channels, height, width = history_clips.shape
            # x: [B*M, C, H, W]。
            x = history_clips.reshape(batch * memory, channels, height, width)
        elif history_clips.ndim == 4:
            # 已经是扁平输入 [B*M, C, H, W] 时，按 M=1 处理。
            batch, memory = history_clips.shape[0], 1
            x = history_clips
        else:
            raise ValueError("history_clips must be B x M x C x H x W or BM x C x H x W")

        if x.shape[1] != self.config.input_channels:
            raise ValueError(f"Expected {self.config.input_channels} channels, got {x.shape[1]}")

        # 生产 forward 必须发生在参数已经 materialize 之后；meta 权重说明加载/驻留流程有错误。
        if self.stem.weight.is_meta:
            raise RuntimeError("OpenpilotLikeVisionEncoder.forward called before parameters are materialized")

        # ------------------------------- 决定历史视觉分块策略 -------------------------------

        # 历史视觉输入统一转换到编码器权重 dtype，避免混用 uint8/float32/bf16 造成隐式转换。
        compute_dtype = self.stem.weight.dtype

        # 分块不会减少总计算量，也不会改变最终要编码的历史 clip 数，只会降低单次 forward 的峰值。
        configured_chunk_size = int(self.config.training_clip_chunk_size)
        if configured_chunk_size < 0:
            raise ValueError("training_clip_chunk_size must be non-negative")

        # Eval must retain this cap as well: a long recorded history is not a
        # single current image, and flattening all of its clips into one conv
        # batch can exceed VRAM before text prefill starts. Layers here have
        # only per-clip/channel/token normalization (no batch statistics), so
        # chunking does not mix or discard observations. _forward_flat keeps
        # CPU pixel inputs on the host until their own chunk needs uploading;
        # callers must not eagerly upload the complete history beforehand.
        # Only training+grad enables activation checkpointing below; eval mode
        # is never changed to train in order to obtain this memory bound.
        chunk_size = configured_chunk_size if configured_chunk_size > 0 else int(x.shape[0])

        if int(x.shape[0]) > chunk_size:
            # 每个 chunk 输入 [chunk, C, H, W]，输出 [chunk, D_mem]，最后拼回 [B*M, D_mem]。
            encoded = [
                self._forward_flat_checkpointed(chunk, compute_dtype=compute_dtype)
                for chunk in x.split(chunk_size, dim=0)
            ]

            x = torch.cat(encoded, dim=0)
        else:
            # x: [B*M, C, H, W] -> [B*M, D_mem]。
            x = self._forward_flat_checkpointed(x, compute_dtype=compute_dtype)

        if memory == 1 and history_clips.ndim == 4:
            return x

        # 恢复历史槽位维度，输出 [B, M, D_mem]。
        return x.reshape(batch, memory, self.config.output_hidden_dim)

    def _forward_flat_checkpointed(self, x: torch.Tensor, *, compute_dtype: torch.dtype) -> torch.Tensor:
        # checkpoint 只包住单个 flat chunk 的视觉编码，反向时重算该 chunk 以减少激活显存。
        if self.training and torch.is_grad_enabled():
            def run(chunk: torch.Tensor, device_anchor: torch.Tensor) -> torch.Tensor:
                del device_anchor
                return self._forward_flat(chunk, compute_dtype=compute_dtype)

            # The saved pixel input stays on CPU. A zero-length target-device
            # argument preserves CUDA RNG/device bookkeeping when run uploads
            # that chunk; it owns no image-sized GPU storage.
            anchor = torch.empty(0, device=self.stem.weight.device, dtype=compute_dtype)
            return checkpoint(run, x, anchor, use_reentrant=False)

        return self._forward_flat(x, compute_dtype=compute_dtype)

    def _forward_flat(self, x: torch.Tensor, *, compute_dtype: torch.dtype) -> torch.Tensor:
        # ------------------------------- 归一化输入数值 -------------------------------

        # x: [N, C_in, H, W]，N=B*M。
        # 整数输入通常来自 uint8 截图/帧缓存，数值范围是 [0, 255]。
        if not torch.is_floating_point(x):
            # uint8/整数帧归一化到 [-1, 1]，形状不变。
            x = x.to(device=self.stem.weight.device, dtype=compute_dtype).div(127.5).sub(1.0)
        else:
            # 浮点输入视为上游已经完成归一化，这里只对齐到编码器参数 dtype。
            x = x.to(device=self.stem.weight.device, dtype=compute_dtype)

        # ------------------------------- 卷积 Stem 与低分辨率混合 -------------------------------

        # stem stride=4: [N, C_in, H, W] -> [N, C0, H/4, W/4]；stage0 保持该形状。
        x = self._run_blocks(self.stage0, self.stem(x))

        # down1 stride=2: [N, C0, H/4, W/4] -> [N, C1, H/8, W/8]；stage1 保持该形状。
        x = self._run_blocks(self.stage1, self.down1(x))

        # down2 stride=2: [N, C1, H/8, W/8] -> [N, C2, H/16, W/16]。
        x = self.down2(x)

        # ------------------------------- Stage 2 空间 Attention -------------------------------

        bmix, channels, height, width = x.shape

        # flatten 空间网格: [N, C2, H2, W2] -> [N, H2*W2, C2]，进入 transformer-style attention。
        # flatten(2) 把 H2/W2 合并为 token 维；transpose 把通道 C2 移到最后一维作为 hidden。
        x = x.flatten(2).transpose(1, 2)

        if x.shape[1] != self.stage2_pos.shape[1]:
            raise ValueError(f"Stage2 token count {x.shape[1]} != positional table {self.stage2_pos.shape[1]}")

        # stage2_pos: [1, H2*W2, C2]，按 batch 维 broadcast 到 [N, H2*W2, C2]。
        x = x + self.stage2_pos.to(device=x.device, dtype=x.dtype)

        # stage2 attention blocks 保持 [N, H2*W2, C2]。
        x = self._run_blocks(self.stage2, x)

        # 还原卷积布局: [N, H2*W2, C2] -> [N, C2, H2, W2]。
        # 这里复用 flatten 前记录的 channels/height/width，确保 token 数恢复到同一个空间网格。
        x = x.transpose(1, 2).reshape(bmix, channels, height, width)

        # down3 stride=2: [N, C2, H2, W2] -> [N, C3, H3, W3]。
        x = self.down3(x)

        # ------------------------------- Stage 3 空间 Attention -------------------------------

        # 更新 C/H/W 到 stage3 网格，供后续位置表检查和注释语义使用。
        bmix, channels, height, width = x.shape

        # 再次展平为 token 序列: [N, C3, H3, W3] -> [N, H3*W3, C3]。
        # stage3 attention 在更低分辨率、更宽通道的空间 token 序列上执行。
        x = x.flatten(2).transpose(1, 2)

        if x.shape[1] != self.stage3_pos.shape[1]:
            raise ValueError(f"Stage3 token count {x.shape[1]} != positional table {self.stage3_pos.shape[1]}")

        # stage3_pos: [1, H3*W3, C3]，与 stage3 token 一一对应。
        x = x + self.stage3_pos.to(device=x.device, dtype=x.dtype)

        # stage3 attention blocks 保持 [N, H3*W3, C3]。
        x = self._run_blocks(self.stage3, x)

        # ------------------------------- 汇聚为单个历史 Memory 向量 -------------------------------

        # 对空间 token 做平均池化: [N, H3*W3, C3] -> [N, C3]。
        # 这里把整张历史 clip 压成一个全局视觉向量，不保留空间 token 序列。
        x = x.mean(dim=1)

        # 输出 MLP: [N, C3] -> [N, encoder_mlp_dim] -> [N, D_mem]。
        # out_norm 先稳定 C3 向量尺度，out_mlp 再投影到 bridge 需要的 D_mem。
        x = self.out_mlp(self.out_norm(x))

        # L2 normalize 不改变形状，输出 [N, D_mem]。
        # 归一化让不同历史 clip 的 memory 向量尺度稳定，便于后续 bridge 投影与类型提示相加。
        x = F.normalize(x, p=2, dim=-1)
        return x

    def _run_blocks(self, blocks: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # blocks 可能是 Sequential 或 ModuleList；这里统一顺序执行，形状由各 block 自身保持。
        for block in blocks:
            x = block(x)
        return x


class VisualMemoryBridge(nn.Module):
    def __init__(self, config: VisualMemoryBridgeConfig = VisualMemoryBridgeConfig()):
        super().__init__()
        # config 保存 bridge 的输入/输出 hidden 宽度与主干位置编码约定。
        self.config = config

        # norm/proj1/proj2 把 openpilot_like memory 向量投影到 Qwen hidden 维度。
        self.norm = nn.LayerNorm(config.memory_hidden_dim)

        # proj1 先把 D_mem 投影到中间宽度 D_bridge。
        self.proj1 = nn.Linear(config.memory_hidden_dim, config.bridge_hidden_dim)

        # proj2 再把 D_bridge 投影到 Qwen hidden 宽度 D_qwen。
        self.proj2 = nn.Linear(config.bridge_hidden_dim, config.qwen_hidden_dim)

        # out_norm 稳定投影后的 Qwen memory token 尺度。
        self.out_norm = RMSNorm(config.qwen_hidden_dim)

        # type_embedding 标识“这是压缩历史视觉 token”，区别于普通文本 embedding。
        self.type_embedding = nn.Parameter(torch.zeros(config.qwen_hidden_dim))

    def reset_parameters(self) -> None:
        # type_embedding 是 bridge 自己持有的裸 Parameter，初始为 0 表示不扰动投影输出。
        # 其它 Linear/Norm 子模块由各自 reset_parameters 初始化。
        nn.init.zeros_(self.type_embedding)

    def forward(
            self,
            visual_memory_raw: torch.Tensor,
            frame_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ------------------------------- 校验历史 Memory 坐标 -------------------------------

        # visual_memory_raw: [B, M, D_mem]，M 是历史视觉槽位数。
        if visual_memory_raw.ndim != 3:
            raise ValueError("visual_memory_raw must be B x M x D")

        # batch=B，memory=M，最后一维必须是 D_mem。
        batch, memory, _ = visual_memory_raw.shape

        # 类型提示跟随视觉内容所在设备。
        device = visual_memory_raw.device

        # frame_indices 仍是调用方用于关联录制来源的元数据，不再参与视觉向量计算。
        # 只检查布局和索引类型；无需生成默认帧号、上传元数据或读取其数值。
        if frame_indices is not None:
            if frame_indices.shape != (batch, memory):
                raise ValueError(f"frame_indices shape {tuple(frame_indices.shape)} != {(batch, memory)}")
            if frame_indices.dtype not in (torch.int32, torch.int64):
                raise ValueError("frame_indices must use an integer index dtype")

        # ------------------------------- 投影到 Qwen Hidden 空间 -------------------------------

        # norm 保持 [B, M, D_mem]。
        v = self.norm(visual_memory_raw)

        # proj1: [B, M, D_mem] -> [B, M, D_bridge]。
        # silu 提供非线性门控，使 bridge 不只是单纯线性投影。
        v = F.silu(self.proj1(v))

        # proj2: [B, M, D_bridge] -> [B, M, D_qwen]。
        v = self.proj2(v)

        # out_norm 保持 [B, M, D_qwen]。
        v = self.out_norm(v)

        # ------------------------------- 注入 Memory 类型 -------------------------------

        # type_embedding 原始形状 [D_qwen]，会沿 B/M 两维自动 broadcast。
        # 每个 memory token 在主干中的位置仍由其真实序列位置决定。
        v = v + self.type_embedding.to(device=device, dtype=v.dtype)

        # 输出 [B, M, D_qwen]，可直接写入 GUI memory pad token 的 embedding 位置。
        return v
