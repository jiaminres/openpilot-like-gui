from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True, slots=True)
class OpenpilotLikeVisionConfig:
  input_channels: int = 12
  image_height: int = 384
  image_width: int = 672
  stem_channels: int = 192
  stage0_blocks: int = 4
  stage1_channels: int = 384
  stage1_blocks: int = 12
  stage2_channels: int = 768
  stage2_blocks: int = 12
  stage2_heads: int = 24
  stage3_channels: int = 1024
  stage3_blocks: int = 8
  stage3_heads: int = 32
  output_hidden_dim: int = 4096
  encoder_mlp_dim: int = 8192
  training_clip_chunk_size: int = 1


@dataclass(frozen=True, slots=True)
class VisualMemoryBridgeConfig:
  memory_hidden_dim: int = 4096
  qwen_hidden_dim: int = 2048
  bridge_hidden_dim: int = 4096
  max_memory_slots: int = 4096
  dt_bucket_count: int = 11


class LayerNorm2d(nn.Module):
  def __init__(self, channels: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(channels))
    self.bias = nn.Parameter(torch.zeros(channels))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x.permute(0, 2, 3, 1)
    x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
    return x.permute(0, 3, 1, 2)


class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + self.eps) * self.weight


class ConvMixerBlock(nn.Module):
  def __init__(self, channels: int):
    super().__init__()
    expanded = channels * 2
    self.token_norm = LayerNorm2d(channels)
    self.token_mixer = nn.Sequential(
      nn.Conv2d(channels, expanded, kernel_size=1),
      nn.GELU(),
      nn.Conv2d(expanded, expanded, kernel_size=7, padding=3, groups=expanded),
      nn.GELU(),
      nn.Conv2d(expanded, channels, kernel_size=1),
    )
    self.channel_norm = LayerNorm2d(channels)
    self.channel_mlp = nn.Sequential(
      nn.Conv2d(channels, channels * 4, kernel_size=1),
      nn.GELU(),
      nn.Conv2d(channels * 4, channels, kernel_size=1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = x + self.token_mixer(self.token_norm(x))
    return y + self.channel_mlp(self.channel_norm(y))


class AttentionBlock(nn.Module):
  def __init__(self, channels: int, heads: int):
    super().__init__()
    if channels % heads != 0:
      raise ValueError(f"channels={channels} must be divisible by heads={heads}")
    self.channels = channels
    self.heads = heads
    self.head_dim = channels // heads
    self.attn_norm = nn.LayerNorm(channels)
    self.qkv = nn.Linear(channels, channels * 3)
    self.proj = nn.Linear(channels, channels)
    self.mlp_norm = nn.LayerNorm(channels)
    self.mlp = nn.Sequential(
      nn.Linear(channels, channels * 4),
      nn.GELU(),
      nn.Linear(channels * 4, channels),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    batch, tokens, channels = x.shape
    a = self.attn_norm(x)
    qkv = self.qkv(a).view(batch, tokens, 3, self.heads, self.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    a = a.transpose(1, 2).contiguous().view(batch, tokens, channels)
    y = x + self.proj(a)
    return y + self.mlp(self.mlp_norm(y))


class OpenpilotLikeVisionEncoder(nn.Module):
  def __init__(self, config: OpenpilotLikeVisionConfig = OpenpilotLikeVisionConfig()):
    super().__init__()
    self.config = config
    self.stem = nn.Conv2d(config.input_channels, config.stem_channels, kernel_size=7, stride=4, padding=3)
    self.stage0 = nn.Sequential(*(ConvMixerBlock(config.stem_channels) for _ in range(config.stage0_blocks)))
    self.down1 = nn.Conv2d(config.stem_channels, config.stage1_channels, kernel_size=2, stride=2)
    self.stage1 = nn.Sequential(*(ConvMixerBlock(config.stage1_channels) for _ in range(config.stage1_blocks)))
    self.down2 = nn.Conv2d(config.stage1_channels, config.stage2_channels, kernel_size=2, stride=2)

    h2, w2 = self._conv_hw(config.image_height, config.image_width, total_stride=16)
    self.stage2_pos = nn.Parameter(torch.zeros(1, h2 * w2, config.stage2_channels))
    self.stage2 = nn.ModuleList(
      AttentionBlock(config.stage2_channels, config.stage2_heads) for _ in range(config.stage2_blocks)
    )

    self.down3 = nn.Conv2d(config.stage2_channels, config.stage3_channels, kernel_size=2, stride=2)
    h3, w3 = h2 // 2, w2 // 2
    if h3 <= 0 or w3 <= 0:
      raise ValueError("Vision input is too small after down3")
    self.stage3_pos = nn.Parameter(torch.zeros(1, h3 * w3, config.stage3_channels))
    self.stage3 = nn.ModuleList(
      AttentionBlock(config.stage3_channels, config.stage3_heads) for _ in range(config.stage3_blocks)
    )

    self.out_norm = nn.LayerNorm(config.stage3_channels)
    self.out_mlp = nn.Sequential(
      nn.Linear(config.stage3_channels, config.encoder_mlp_dim),
      nn.GELU(),
      nn.Linear(config.encoder_mlp_dim, config.output_hidden_dim),
    )

  @staticmethod
  def _conv_hw(height: int, width: int, total_stride: int) -> tuple[int, int]:
    if height % total_stride != 0 or width % total_stride != 0:
      raise ValueError(f"height and width must be divisible by {total_stride}")
    return height // total_stride, width // total_stride

  def forward(self, history_clips: torch.Tensor) -> torch.Tensor:
    if history_clips.ndim == 5:
      batch, memory, channels, height, width = history_clips.shape
      x = history_clips.reshape(batch * memory, channels, height, width)
    elif history_clips.ndim == 4:
      batch, memory = history_clips.shape[0], 1
      x = history_clips
    else:
      raise ValueError("history_clips must be B x M x C x H x W or BM x C x H x W")

    if x.shape[1] != self.config.input_channels:
      raise ValueError(f"Expected {self.config.input_channels} channels, got {x.shape[1]}")

    compute_dtype = self.stem.weight.dtype if not self.stem.weight.is_meta else torch.float32
    chunk_size = int(self.config.training_clip_chunk_size) if self.training else int(x.shape[0])
    if chunk_size <= 0:
      raise ValueError("training_clip_chunk_size must be positive")
    if int(x.shape[0]) > chunk_size:
      encoded = [self._forward_flat_checkpointed(chunk, compute_dtype=compute_dtype) for chunk in x.split(chunk_size, dim=0)]
      x = torch.cat(encoded, dim=0)
    else:
      x = self._forward_flat_checkpointed(x, compute_dtype=compute_dtype)
    if memory == 1 and history_clips.ndim == 4:
      return x
    return x.reshape(batch, memory, self.config.output_hidden_dim)

  def _forward_flat_checkpointed(self, x: torch.Tensor, *, compute_dtype: torch.dtype) -> torch.Tensor:
    if self.training and torch.is_grad_enabled():
      def run(chunk: torch.Tensor) -> torch.Tensor:
        return self._forward_flat(chunk, compute_dtype=compute_dtype)

      return checkpoint(run, x, use_reentrant=False)
    return self._forward_flat(x, compute_dtype=compute_dtype)

  def _forward_flat(self, x: torch.Tensor, *, compute_dtype: torch.dtype) -> torch.Tensor:
    if not torch.is_floating_point(x):
      x = x.to(dtype=compute_dtype).div(127.5).sub(1.0)
    else:
      x = x.to(dtype=compute_dtype)
    x = self._run_blocks(self.stage0, self.stem(x))
    x = self._run_blocks(self.stage1, self.down1(x))
    x = self.down2(x)

    bmix, channels, height, width = x.shape
    x = x.flatten(2).transpose(1, 2)
    if x.shape[1] != self.stage2_pos.shape[1]:
      raise ValueError(f"Stage2 token count {x.shape[1]} != positional table {self.stage2_pos.shape[1]}")
    x = x + self.stage2_pos.to(device=x.device, dtype=x.dtype)
    x = self._run_blocks(self.stage2, x)

    x = x.transpose(1, 2).reshape(bmix, channels, height, width)
    x = self.down3(x)
    bmix, channels, height, width = x.shape
    x = x.flatten(2).transpose(1, 2)
    if x.shape[1] != self.stage3_pos.shape[1]:
      raise ValueError(f"Stage3 token count {x.shape[1]} != positional table {self.stage3_pos.shape[1]}")
    x = x + self.stage3_pos.to(device=x.device, dtype=x.dtype)
    x = self._run_blocks(self.stage3, x)

    x = x.mean(dim=1)
    x = self.out_mlp(self.out_norm(x))
    x = F.normalize(x, p=2, dim=-1)
    return x

  def _run_blocks(self, blocks: nn.Module, x: torch.Tensor) -> torch.Tensor:
    for block in blocks:
      x = block(x)
    return x


class VisualMemoryBridge(nn.Module):
  def __init__(self, config: VisualMemoryBridgeConfig = VisualMemoryBridgeConfig()):
    super().__init__()
    self.config = config
    self.norm = nn.LayerNorm(config.memory_hidden_dim)
    self.proj1 = nn.Linear(config.memory_hidden_dim, config.bridge_hidden_dim)
    self.proj2 = nn.Linear(config.bridge_hidden_dim, config.qwen_hidden_dim)
    self.out_norm = RMSNorm(config.qwen_hidden_dim)
    self.type_embedding = nn.Parameter(torch.zeros(config.qwen_hidden_dim))
    self.frame_index_embedding = nn.Embedding(config.max_memory_slots, config.qwen_hidden_dim)
    self.frame_dt_embedding = nn.Embedding(config.dt_bucket_count, config.qwen_hidden_dim)

  def forward(
    self,
    visual_memory_raw: torch.Tensor,
    frame_indices: torch.Tensor | None = None,
    dt_buckets: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if visual_memory_raw.ndim != 3:
      raise ValueError("visual_memory_raw must be B x M x D")
    batch, memory, _ = visual_memory_raw.shape
    device = visual_memory_raw.device

    if frame_indices is None:
      frame_indices = torch.arange(memory, device=device).unsqueeze(0).expand(batch, memory)
    if dt_buckets is None:
      dt_buckets = torch.zeros((batch, memory), dtype=torch.long, device=device)

    if frame_indices.shape != (batch, memory):
      raise ValueError(f"frame_indices shape {tuple(frame_indices.shape)} != {(batch, memory)}")
    if dt_buckets.shape != (batch, memory):
      raise ValueError(f"dt_buckets shape {tuple(dt_buckets.shape)} != {(batch, memory)}")

    v = self.norm(visual_memory_raw)
    v = F.silu(self.proj1(v))
    v = self.proj2(v)
    v = self.out_norm(v)
    v = v + self.type_embedding.to(device=device, dtype=v.dtype)
    v = v + self.frame_index_embedding(frame_indices.clamp(0, self.config.max_memory_slots - 1)).to(dtype=v.dtype)
    v = v + self.frame_dt_embedding(dt_buckets.clamp(0, self.config.dt_bucket_count - 1)).to(dtype=v.dtype)
    return v
