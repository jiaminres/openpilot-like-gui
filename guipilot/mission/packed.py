"""Preview-only dense projections: keep supplied W4 words or pack a BF16 base."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from guipilot.executor.plan import ActionPlanCancelled
from guipilot.models.qwen_lora import LoRALinear
from guipilot.training.layers import is_lora_parameter_name, parameter_layer_index


@torch.no_grad()
def pack_int4(weight):
    """Round-to-nearest, symmetric per 128 columns. Low nibble first, zero-point 8."""
    if (weight.ndim != 2 or not weight.is_floating_point() or weight.shape[1] % 128
            or weight.shape[0] % 16 or weight.shape[1] > 32768 or min(weight.shape) == 0):
        raise ValueError("不支持此 INT4 投影的形状或精度")
    n, k = weight.shape
    out = torch.empty((n, k//8), dtype=torch.int32, device=weight.device)
    scale = torch.empty((n, k//128), dtype=torch.bfloat16, device=weight.device)
    # Bound conversion temporaries separately from persistent model storage.
    for start in range(0, n, 512):
        data = weight[start:start+512].reshape(-1, k//128, 128).float()
        s = (data.abs().amax(-1) / 7).clamp_min(1e-12).bfloat16()
        scale[start:start+512].copy_(s)
        codes = data.div(s.float().unsqueeze(-1)).round_().clamp_(-7, 7).add_(8).byte().view(len(data), k)
        packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        out[start:start+512].copy_(packed.contiguous().view(torch.int32))
    if not bool(torch.isfinite(scale).all()):
        raise ValueError("无法量化含非有限值的权重")
    return out, scale


class PackedProjection(nn.Module):
    """Quantize the selected checkpoint's base, not an unrelated rotated QDA checkpoint."""
    def __init__(self, original, weight, *, supplied_scales=None):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        if supplied_scales is None:
            packed, scales = pack_int4(weight)
        else:
            packed, scales = weight, supplied_scales
            if (packed.dtype != torch.int32 or scales.dtype != torch.bfloat16
                    or tuple(packed.shape) != (self.out_features, self.in_features // 8)
                    or tuple(scales.shape) != (self.out_features, self.in_features // 128)
                    or self.in_features % 128):
                raise ValueError("W4 检查点矩阵布局不匹配")
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.bias = original.bias
        self._pearl = None
        if isinstance(original, LoRALinear):
            self.lora_a, self.lora_b = original.lora_a, original.lora_b
            self.scaling = original.scaling

    def bind_pearl(self, projection):
        """Caller supplies a registered, same-checkpoint projection. No automatic discovery."""
        if projection is not None:
            state = projection.state
            if ((state.n, state.k) != (self.out_features, self.in_features)
                    or state.weight.device != self.packed.device):
                raise ValueError("Pearl 投影与当前本地矩阵不匹配")
        self._pearl = projection

    def _local_base(self, x, bias):
        from guipilot.inference.w4a8_ops import w4a8_linear
        base = w4a8_linear(x, self.packed, self.scales, fast_unpack=True)
        return base + bias if bias is not None else base

    def forward(self, x):
        base = (self._local_base(x, self.bias) if self._pearl is None else
                self._pearl(x, self.bias, fallback=self._local_base))
        if hasattr(self, "lora_a"):
            delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
            base = base + delta.to(base.dtype) * self.scaling
        return base


class PackedResidentManager:
    """Single-load dense projections. The streamed loader and its addresses are never reused."""
    def __init__(self, model, path: Path, device, *, cancel=None, progress=None):
        from safetensors import safe_open
        from guipilot.training.safetensors_manifest import build_safetensors_manifest

        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("当前本地 W4A8 预演需要 SM120 GPU")
        manifest = build_safetensors_manifest(path)
        jobs = defaultdict(list)
        size = 0
        projections = 0
        self.model = model
        self._restore = []
        self._others = []
        for name, param in model.named_parameters():
            if parameter_layer_index(name) is None or is_lora_parameter_name(name):
                continue
            entry = manifest.entry(name.removeprefix("qwen."))
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            if tuple(param.shape) != entry.shape:
                raise ValueError(f"模型参数与权重形状不匹配：{name}")
            if "experts." in name:
                raise ValueError("本地 W4A8 暂只支持稠密模型")
            if attr in ("weight_scale", "weight_shape") and hasattr(parent, "weight_packed"):
                continue
            quantize = attr == "weight_packed" or (attr == "weight" and type(parent) in (nn.Linear, LoRALinear)
                        and 128 <= param.shape[1] <= 32768 and param.shape[1] % 128 == 0
                        and not parent_name.endswith((".in_proj_a", ".in_proj_b"))
                        and param.shape[0] % 16 == 0)
            if quantize:
                projections += 1
                elements = param.numel() * (8 if attr == "weight_packed" else 1)
                size += elements//2 + elements//64
            else:
                size += 2 * param.numel()
            jobs[entry.shard_file].append((entry.name, parent_name, attr, quantize))
        if not projections:
            raise ValueError("此模型没有可用于 W4A8 的稠密投影")
        free = torch.cuda.mem_get_info(device)[0]
        if free < size + 4 * 1024**3:
            raise RuntimeError(f"可用显存 {free/1024**3:.1f} GiB，量化主干估算 {size/1024**3:.1f} GiB，"
                               "另需至少 4 GiB 临时余量")
        count = 0
        try:
            for shard, items in sorted(jobs.items()):
                if Path(shard).name != shard:
                    raise ValueError("无效的模型分片路径")
                with safe_open(str(path / shard), framework="pt", device="cpu") as f:
                    for key, module_path, attr, pack in items:
                        if cancel is not None and cancel.is_set():
                            raise ActionPlanCancelled("已停止转换")
                        owner = model.get_submodule(module_path)
                        scales = None
                        if attr == "weight_packed":
                            stem = key.removesuffix(".weight_packed")
                            def component(suffix):
                                # Full training exports may place scales in the next shard.
                                entry = manifest.entry(stem + suffix)
                                other = entry.shard_file
                                if Path(other).name != other or not other.endswith(".safetensors"):
                                    raise ValueError("无效的 W4 分片路径")
                                if other == shard:
                                    return f.get_tensor(entry.name)
                                with safe_open(str(path / other), framework="pt", device="cpu") as other_file:
                                    return other_file.get_tensor(entry.name)
                            if component(".weight_shape").tolist() != [owner.out_features, owner.in_features]:
                                raise ValueError("W4 预演矩阵的逻辑形状不符")
                            scales = component(".weight_scale").to(device)
                            value = f.get_tensor(key).to(device)
                        else:
                            value = f.get_tensor(key).to(device=device, dtype=torch.bfloat16)
                        if pack:
                            packed = PackedProjection(owner, value, supplied_scales=scales).eval()
                            self._restore.append((module_path, owner))
                            model.set_submodule(module_path, packed, strict=True)
                            count += 1
                            if progress and (count % 16 == 0 or count == projections):
                                progress(count, projections)
                        else:
                            self._others.append((module_path, attr, getattr(owner, attr)))
                            setattr(owner, attr, nn.Parameter(value, requires_grad=False))
                        del value
            if any(p.is_meta for p in model.parameters()):
                raise RuntimeError("W4A8 运行时存在未加载的模型参数")
        except BaseException:
            self.close()
            raise

    def ensure_layer_resident(self, layer_index):
        # Match the layer-resident forward; no materialization or per-token disk I/O.
        if not self._restore:
            raise RuntimeError("已释放本地 W4A8 权重")

    def close(self):
        for module_path, owner in reversed(self._restore):
            self.model.set_submodule(module_path, owner, strict=True)
        self._restore.clear()
        for module_path, attr, old in reversed(self._others):
            setattr(self.model.get_submodule(module_path), attr, old)
        self._others.clear()
