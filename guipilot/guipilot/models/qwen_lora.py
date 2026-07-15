from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


# DEFAULT_QWEN36_QKV_LORA_RANK 是生产默认 LoRA rank，目标总参数量约按 Qwen qkv 投影规模设置。
DEFAULT_QWEN36_QKV_LORA_RANK = 2816


@dataclass(frozen=True, slots=True)
class QwenQkvLoRAAttachSummary:
    # rank 是每个目标 qkv 投影使用的低秩 adapter 宽度。
    rank: int

    # module_names 记录已经挂载 LoRA 的完整模块路径，供日志和训练参数分组检查。
    module_names: tuple[str, ...]

    # parameter_count 是全部可训练 LoRA 参数元素数量，用于显存/内存预算。
    parameter_count: int


class LoRALinear(nn.Module):
    """带常驻可训练 LoRA delta 的 Linear 包装层。

    base weight 和 bias 保持原 nn.Linear 的本地参数名 `weight` / `bias`，
    这样不会破坏已有 safetensors 权重名和 resident manager 参数映射；
    新增的可训练参数只有 `lora_a` 和 `lora_b`。
    """

    def __init__(
            self,
            base_linear: nn.Linear,
            *,
            rank: int,
            alpha: float | None = None,
            lora_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        # 先初始化 nn.Module，随后才能注册复用的 base 参数和新增 LoRA 参数。
        super().__init__()

        # rank<=0 会让 adapter 实际消失，生产训练中必须直接报错。
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")

        # 从原始 Linear 读取输入/输出维度，后续 forward 和参数初始化都依赖它们。
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)

        # 复用原始 Parameter 对象，并保持局部名字不变：weight / bias。
        self.weight = base_linear.weight
        self.bias = base_linear.bias

        # LoRA 缩放遵循 alpha/rank 规则；alpha 默认等于 rank，此时初始缩放为 1。
        self.rank = int(rank)

        # alpha 是 LoRA delta 的缩放分子，未指定时与 rank 相同。
        self.alpha = float(rank if alpha is None else alpha)

        # scaling 在 forward 中乘到 LoRA 分支，避免 rank 改变时无控制地放大输出。
        self.scaling = self.alpha / float(self.rank)

        # LoRA 参数跟随 base weight 的 device；meta 构图时只注册形状，不提前分配真实 storage。
        lora_device = base_linear.weight.device

        # lora_a: [rank, in_features]，把输入 hidden 投影到低秩空间；设备侧默认 bf16。
        self.lora_a = nn.Parameter(torch.empty((self.rank, self.in_features), device=lora_device, dtype=lora_dtype))

        # lora_b: [out_features, rank]，把低秩空间投回原 Linear 输出维度；CPU master 另存 fp32。
        self.lora_b = nn.Parameter(torch.empty((self.out_features, self.rank), device=lora_device, dtype=lora_dtype))

        # 非 meta 路径直接初始化；meta 路径由 resident bucket loader 在 CPU master 创建阶段初始化。
        if not self.lora_a.is_meta:
            # A 随机、B 置零，使初始 LoRA delta 精确为 0，不改变 base 模型初始输出。
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

            nn.init.zeros_(self.lora_b)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # base_output: [..., in_features] -> [..., out_features]，走冻结 base 权重。
        base_output = F.linear(input_tensor, self.weight, self.bias)

        # LoRA 分支使用设备侧 LoRA 参数 dtype 计算；CPU master/Adam 状态在 optimizer 内保持 fp32。
        lora_input = input_tensor.to(dtype=self.lora_a.dtype)

        # lora_hidden: [..., in_features] -> [..., rank]。
        lora_hidden = F.linear(lora_input, self.lora_a)

        # lora_output: [..., rank] -> [..., out_features]。
        lora_output = F.linear(lora_hidden, self.lora_b)

        # LoRA delta 转回 base 输出 dtype 后再加回，保证外部模块看到的 dtype 不变。
        return base_output + lora_output.to(dtype=base_output.dtype) * self.scaling


def is_lora_linear(module: nn.Module) -> bool:
    # 统一封装 isinstance，训练代码不需要依赖类名字符串或具体实现细节。
    return isinstance(module, LoRALinear)


def iter_lora_module_names(model: nn.Module) -> tuple[str, ...]:
    # 返回所有 LoRA 投影模块的稳定路径，供 checkpoint、日志和参数分组使用。
    return tuple(name for name, module in model.named_modules() if isinstance(module, LoRALinear))


def iter_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    # 只遍历 LoRA 可训练参数，不返回冻结的 base weight/bias。
    for module in model.modules():
        if isinstance(module, LoRALinear):
            # lora_a/lora_b 是训练参数，优化器和常驻参数统计都只消费它们。
            yield module.lora_a
            yield module.lora_b


def qwen_qkv_lora_parameter_count(model: nn.Module) -> int:
    # 统计 resident LoRA 参数元素数，用于 metrics 和显存/内存预算。
    return sum(parameter.numel() for parameter in iter_lora_parameters(model))


def attach_qwen_text_qkv_lora(
        model: nn.Module,
        *,
        rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
) -> QwenQkvLoRAAttachSummary:
    """给 Qwen 文本主干的非 MoE qkv 投影挂载 LoRA。

    目标模块：
      - full attention: self_attn.q_proj, self_attn.k_proj, self_attn.v_proj
      - linear attention: linear_attn.in_proj_qkv

    MoE、MLP、output projection、embedding、lm_head 和视觉模块不在这里代理。
    非主干模块由 resident trainable-module 路径直接训练。
    """

    # 先校验 rank，避免模型已经部分替换后才失败。
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")

    # GuiVLAModel 中 Qwen 文本层路径固定为 qwen.model.language_model.layers。
    text_model = model.qwen.model.language_model

    # layers 是 Qwen decoder layer 列表。
    layers = text_model.layers

    # attached_module_names 收集成功挂载 LoRA 的完整模块路径。
    attached_module_names: list[str] = []

    # 按 decoder layer 原始顺序挂载 adapter，保持参数名和 resident bucket 排序稳定。
    for layer_index, layer in enumerate(layers):
        # full_attention 层暴露独立 q/k/v projection。
        if layer.layer_type == "full_attention":
            # self_attn 持有 q_proj/k_proj/v_proj 三个独立 Linear。
            self_attn = layer.self_attn

            # 三个输入投影都需要 LoRA，o_proj 保持冻结 base 参数。
            for projection_name in ("q_proj", "k_proj", "v_proj"):
                _replace_linear_with_lora(
                    self_attn,
                    projection_name,
                    full_name=(
                        f"qwen.model.language_model.layers.{layer_index}."
                        f"self_attn.{projection_name}"
                    ),
                    rank=rank,
                    attached_module_names=attached_module_names,
                )

            # full_attention 已处理完成，不再进入 linear_attention 分支。
            continue

        # linear_attention 层使用一个 packed qkv projection：in_proj_qkv。
        if layer.layer_type == "linear_attention":
            # linear_attn 持有打包后的 qkv 输入投影。
            linear_attn = layer.linear_attn

            _replace_linear_with_lora(
                linear_attn,
                "in_proj_qkv",
                full_name=f"qwen.model.language_model.layers.{layer_index}.linear_attn.in_proj_qkv",
                rank=rank,
                attached_module_names=attached_module_names,
            )

            # linear_attention 已处理完成，继续下一层。
            continue

        # 未识别 layer_type 无法确定 qkv 投影位置，禁止静默漏挂 LoRA。
        raise RuntimeError(f"Unsupported Qwen layer_type for LoRA attachment: {layer.layer_type}")

    # 没有任何目标模块说明模型结构不符合当前 LoRA 训练策略。
    if not attached_module_names:
        raise RuntimeError("No Qwen text qkv projections were found for LoRA attachment")

    # 返回挂载摘要，调用方会把它写入 metrics 和训练配置记录。
    return QwenQkvLoRAAttachSummary(
        rank=int(rank),
        module_names=tuple(attached_module_names),
        parameter_count=qwen_qkv_lora_parameter_count(model),
    )


def _replace_linear_with_lora(
        parent: nn.Module,
        attribute_name: str,
        *,
        full_name: str,
        rank: int,
        attached_module_names: list[str],
) -> None:
    # 目标属性必须是 nn.Linear，或者已经挂载过的 LoRALinear。
    projection = getattr(parent, attribute_name)

    # 已经是 LoRALinear 时，允许同 rank 重入，便于 resume 或测试重复调用。
    if isinstance(projection, LoRALinear):
        if projection.rank != rank:
            raise ValueError(f"{full_name} already has LoRA rank {projection.rank}, requested {rank}")
        # 同 rank 重入仍计入挂载摘要，保证摘要完整反映模型中的 LoRA 模块。
        attached_module_names.append(full_name)
        return

    # 目标不是 Linear 说明模型结构和预期 qkv 投影不一致。
    if not isinstance(projection, nn.Linear):
        raise TypeError(f"{full_name} must be nn.Linear before LoRA attachment")

    # 用 LoRALinear 替换原 projection；base weight/bias 参数对象会被原样复用。
    setattr(parent, attribute_name, LoRALinear(projection, rank=rank))

    # 记录成功替换的完整模块名。
    attached_module_names.append(full_name)
