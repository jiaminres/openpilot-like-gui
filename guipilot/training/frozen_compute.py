"""MXFP8 for immutable base projections. LoRA remains on ordinary autograd."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import os
import weakref

import torch
from torch.nn import functional as F

from guipilot.models.qwen_lora import LoRALinear
from guipilot.quant.packed_base import unpack_weight
from guipilot.training.training_work import TrainingWork


DEFAULT_SCALE_CACHE_MIB = 256


def validate_backend(mode, device, model_spec, *, probe_gpu=True):
    if mode != "mxfp8":
        raise ValueError("未知的冻结矩阵计算模式")
    if device.type != "cuda" or (probe_gpu and torch.cuda.get_device_capability(device) != (12, 0)):
        raise ValueError("当前 MXFP8 路径只在 SM120 上启用")
    if model_spec.adapter.feed_forward_kind != "dense":
        raise ValueError("当前 MXFP8 训练仅支持稠密主干")
    if not 32 <= model_spec.head_dim <= 256 or model_spec.head_dim % 32:
        raise ValueError("MXFP8 文本全注意力要求头宽为 32 的倍数且不超过 256")
    if os.getenv("GUIPILOT_SHARED_PREFIX_ATTENTION", "1") != "1":
        raise ValueError("MXFP8 训练必须启用共享前缀注意力，请移除 GUIPILOT_SHARED_PREFIX_ATTENTION 覆盖")
    scale_budget()


@dataclass(frozen=True)
class Geometry:
    k: int
    n: int


@lru_cache(maxsize=256)
def geometry(k, n, vision):
    """The MX kernel contracts complete K=128 tiles; retain small BF16 gates."""
    if vision:
        k = 4352 if k == 4304 else k
        n = 4352 if n == 4304 else n
    if k < 128 or k % 128 or n < 128 or n % 128:
        return None
    return Geometry(k, n)


class _FrozenProjection(torch.autograd.Function):
    # 只定义冻结分支的求导规则。apply 调用 forward，PyTorch 在需要 dX 时调用 backward。
    # ctx 属于本次调用；base 是 FrozenCompute 实例，不是权重矩阵。
    @staticmethod
    def forward(ctx, x, weight, scales, base, vision, name):
        # W4 路径：保存的是打包的 INT32 权重和原始每 128 个数一组的 BF16 缩放，
        # 不是 multiply 内临时展开的 FP8 矩阵。冻结分支只求 dX，不必为 dW 保存 X。
        ctx.save_for_backward(weight, scales)
        ctx.base, ctx.vision, ctx.name = base, vision, name
        return base.multiply(x, weight, scales, vision=vision, transpose=False, name=name)

    @staticmethod
    def backward(ctx, dy):
        # dy 是后续计算传回的 dL/dY，与本次投影输出同形状；无需在此重新计算损失。
        weight, scales = ctx.saved_tensors
        # W[N,K]：前向 Y = X @ W.T，反向 dX = dY @ W。底层总算 A @ B.T，
        # 所以这里让 B 按 W.T 的方向重新量化。LoRA 的梯度由另一条分支计算。
        dx = ctx.base.multiply(dy, weight, scales, vision=ctx.vision, transpose=True, name=ctx.name)
        # 逐项对应 apply 的 x、weight、scales、base、vision、name（不含 ctx）。
        # None 表示不返回该输入的梯度，不是分配一个同形状的全零张量。
        return dx, None, None, None, None, None


class _ScaleCache:
    """FP32 row factors, owned by one training runtime. Never key on a reusable H2D address.

    The store's immutable CPU views outlive swapping and checkpoint replay.
    For standalone modules, validate tensor identity AND version on every hit.
    The two orientations use different reductions, even for square matrices.
    """
    def __init__(self, limit):
        if not isinstance(limit, int) or limit < 0:
            raise ValueError("Invalid MXFP8 scale cache budget")
        self.limit = limit
        self.size = 0
        self.sources = {}
        self.entries = {}
        self.stats = Counter()

    def bind(self, name, layer, store):
        if store is None or not self.limit:
            return
        attrs = ("weight_packed", "weight_scale") if layer.weight is None else ("weight",)
        # A weak store binding cannot retain the frozen CPU model on close.
        self.sources[name] = (weakref.ref(store), tuple(f"{name}.{a}" for a in attrs))

    def get(self, key, weight, scale):
        if not self.limit or key[0] is None:
            return None, None
        binding = self.sources.get(key[0])
        if binding is not None:
            store = binding[0]()
            if store is None:
                raise RuntimeError("Frozen parameter store was released before projection")
            tensors = tuple(store.tensor(n) for n in binding[1])
        else:
            tensors = (weight,) if scale is None else (weight, scale)
        if any(t.is_inference() or t.requires_grad for t in tensors):
            return None, None
        old = self.entries.get(key)
        if old is not None:
            stamp, value = old
            if (value.device == weight.device and len(tensors) == len(stamp)
                    and all(ref() is t and version == t._version
                            for t, (ref, version) in zip(tensors, stamp))):
                self.stats["dx_hits" if key[1] else "forward_hits"] += 1
                return value, None
            self.size -= value.nbytes
            del self.entries[key]
            self.stats["invalidations"] += 1
        return None, tensors

    def put(self, key, tensors, value):
        if tensors is None:
            return
        if value.nbytes > self.limit - self.size:
            self.stats["budget_skips"] += 1
            return
        stamp = tuple((weakref.ref(t), t._version) for t in tensors)
        self.entries[key] = (stamp, value)
        self.size += value.nbytes
        self.stats["dx_builds" if key[1] else "forward_builds"] += 1

    def metrics(self):
        return dict(self.stats, bytes=self.size, limit_bytes=self.limit, entries=len(self.entries))

    def clear(self):
        self.sources.clear()
        self.entries.clear()
        self.size = 0


def scale_budget():
    """Optional diagnostic cap. Zero is the uncached numerical reference."""
    value = os.getenv("GUIPILOT_MX_SCALE_CACHE_MIB", str(DEFAULT_SCALE_CACHE_MIB))
    if not value.isascii() or not value.isdecimal():
        raise ValueError("GUIPILOT_MX_SCALE_CACHE_MIB must be a nonnegative integer")
    return int(value) * 1024**2


class FrozenCompute:
    def __init__(self, mode, *, cache_bytes=None):
        if mode != "mxfp8":
            raise ValueError("Training supports MXFP8 only")
        self.mode = mode
        self.training_work = TrainingWork()
        self.summary_decode = False
        self.counts = Counter()
        self.work_mac = Counter()
        self.audit = os.getenv("GUIPILOT_PROJECTION_AUDIT") == "1"
        self.cache = _ScaleCache(scale_budget() if cache_bytes is None else cache_bytes)
        self._model = None

    def attach(self, model, *, backbone_store=None, vision_store=None):
        if self._model is not None:
            raise RuntimeError("Frozen compute is already attached")
        self._model = weakref.ref(model)
        for name, layer in model.named_modules():
            if not isinstance(layer, LoRALinear) or layer.adapter_role == "lm_head":
                continue
            if layer.weight is not None and layer.weight.requires_grad:
                raise ValueError(f"Cannot quantize a trainable base: {name}")
            layer.frozen_compute = self
            layer.compute_label = name
            store = vision_store if layer.adapter_role.startswith("vision_") else backbone_store
            self.cache.bind(name, layer, store)
        model.frozen_compute = self
        self.training_work.attach(model)

    def project(self, layer, x):
        # Only a temporary eval-only decode, never training or checkpoint replay.
        if self.summary_decode and layer.weight is None and x.numel() == x.shape[-1]:
            if torch.is_grad_enabled() or layer.training:
                raise RuntimeError("Summary projection is inference-only")
            from guipilot.inference.w4a8_ops import w4a8_linear
            out = w4a8_linear(x, layer.weight_packed, layer.weight_scale, fast_unpack=True, unit_mx=True)
            return out if layer.bias is None else out + layer.bias
        # 这里只统计 LoRA 计算量，实际的两次 F.linear 在 LoRALinear.forward 内。
        self.training_work.lora(layer, x)
        # bind_packed_layout 把普通 weight 置空，改用下列两个张量表示同一份 W。
        packed = layer.weight is None
        weight = layer.weight_packed if packed else layer.weight
        scales = layer.weight_scale if packed else None
        if self.audit and not torch.isfinite(x).all():
            raise RuntimeError(f"Nonfinite input to {layer.compute_label}, shape={tuple(x.shape)}")
        y = _FrozenProjection.apply(x, weight, scales, self, layer.adapter_role.startswith("vision_"),
                                    layer.compute_label)
        if self.audit:
            maximum = y.detach().abs().max().item()
            if not torch.isfinite(torch.tensor(maximum)) or maximum > 1e8:
                raise RuntimeError(f"Abnormal frozen output {layer.compute_label} {tuple(x.shape)} "
                                   f"inputs={x.detach().abs().max().item()} peak={maximum}")
        return y if layer.bias is None else y + layer.bias

    def multiply(self, x, weight, scales, *, vision, transpose, name=None):
        # 以 up_proj 为例：打包后 [17408,640]，还原逻辑形状为 [17408,5120]。
        # 反向交换 n、k 后，此函数的 x 是 dY，最后一维为 17408，返回 dX 的宽度为 5120。
        n, k = weight.shape
        if scales is not None:
            k *= 8
        if transpose:
            n, k = k, n
        if x.shape[-1] != k:
            raise ValueError("Projection and activation sizes differ")
        mac = x.numel() * n
        self.work_mac["total"] += mac
        self.work_mac["vision" if vision else "text"] += mac
        plan = geometry(k, n, vision)
        if plan is None or not x.numel():
            w = (unpack_weight(weight, scales, transpose=transpose) if scales is not None
                 else weight.T if transpose else weight)
            self.counts["bf16"] += 1
            self.work_mac["bf16"] += mac
            return F.linear(x, w.to(x.dtype))
        if not x.is_cuda or x.dtype != torch.bfloat16 or weight.device != x.device:
            raise ValueError("MXFP8 projections require CUDA weights and BF16 inputs on the same GPU")
        from guipilot.quant.training_kernels import mx_packed, mx_quant, mx_apply
        inputs = x.reshape(-1, k)
        # 同一个投影的两份缓存都是 FP32 行缩放：前向按 W 的 N 行，反向按 W 的 K 列。
        # W4 路径下 b 是本次乘法的 FP8 权重；下面放进缓存的是 sb，不是 b。
        key = (name, transpose)
        cached, sources = self.cache.get(key, weight, scales)
        if scales is not None:
            b, sb = mx_packed(weight, scales, transpose, cached=cached)
            self.counts["mx_fused_w4"] += 1
        else:
            if weight.dtype != torch.bfloat16:
                raise ValueError("Unpacked MXFP8 weights must be BF16")
            w = weight.T if transpose else weight
            if plan.k != k or plan.n != n:
                w = F.pad(w, (0, plan.k - k, 0, plan.n - n))
            b, sb = mx_quant(w, cached=cached)
        self.cache.put(key, sources, sb)
        if plan.k != k:
            inputs = F.pad(inputs, (0, plan.k - k))
        y = mx_apply(inputs, b, sb)
        self.counts["mx"] += 1
        self.counts["mx_dx" if transpose else "mx_forward"] += 1
        self.work_mac["mx"] += mac
        return y[:, :n].reshape(*x.shape[:-1], n)

    def metrics(self):
        return {"frozen_compute": self.mode, "projection_counts": dict(self.counts),
                "frozen_projection_mac": dict(self.work_mac),
                "mx_weight_cache": self.cache.metrics(),
                "training_flops": self.training_work.metrics(self.work_mac)}

    def close(self):
        self.cache.clear()
        self.training_work.close()
        model = self._model() if self._model is not None else None
        if model is not None:
            for layer in model.modules():
                if getattr(layer, "frozen_compute", None) is self:
                    del layer.frozen_compute
        self._model = None
