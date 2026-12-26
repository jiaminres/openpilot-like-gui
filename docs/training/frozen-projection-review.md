# 源码导读：一份 FP8 权重能活多久？

范围：正常训练中稠密主干的 W4 冻结投影，不含无梯度摘要解码。用函数名搜索即可定位；下面代码行摘自对应函数，省略了校验和统计。

## 先看现状

1. [LoRALinear.forward](../../guipilot/models/qwen_lora.py) 调用 `compute.project(self, input_tensor)` 得到基础投影；LoRA 分支单独计算。冻结基础权重只是不求它的梯度，误差仍要传回输入。
2. [_FrozenProjection.forward / backward](../../guipilot/training/frozen_compute.py) 中的 `ctx.save_for_backward(weight, scales)` 保存打包的 W4 与原始 BF16 分组缩放。反向调用同一个 `multiply`，但 `transpose=True`。
3. [FrozenCompute.multiply](../../guipilot/training/frozen_compute.py) 中，读这几行时注意最后存的是哪个变量：

   ```python
   key = (name, transpose)
   cached, sources = self.cache.get(key, weight, scales)
   if scales is not None:
       b, sb = mx_packed(weight, scales, transpose, cached=cached)
   # 省略其他分支
   self.cache.put(key, sources, sb)
   # 省略补齐逻辑
   y = mx_apply(inputs, b, sb)
   ```

4. [mx_packed → _mx_unpack → _mx_mm](../../guipilot/quant/training_kernels.py)：`b` 是临时 FP8 矩阵，`sb` 是 FP32 行缩放。即使缓存命中，`mx_packed` 仍在条件分支外分配并写出 `q`，即调用方的 `b`。乘法完毕后本路径不再保留它；分配器仍可能保留显存供后续复用。

以原始 `W[17408,5120]` 为例，前向缓存 17408 个行系数，反向缓存 5120 个列系数。每次展开的权重都是 85 MiB，两次生成不等于两份同时常驻。

## 下周实验一：只在重算前向与紧随其后的反向之间复用 FP8 权重

**状态：计划，未启用。** 入口是 [_segment_vjp](../../guipilot/training/qwen_streaming_cache.py) 内的 `call.compute(hidden, grad=True)` 和紧随其后的 `torch.autograd.backward(outputs, gradients)`。首次无梯度前向不留权重，不能只凭 R=1 就假定所有分支都只存一层，需实测张量存活区间。

- 对照：现有路径从 W4 独立量化转置权重。候选：保存此次重算的 `W8[N,K]` 和 `s[N]`，先把 `dY[M,N]` 的第 j 列乘 `s[j]`，再按行量化，计算 `dX ≈ (dY * s) @ W8`，恢复梯度行缩放。式中不含 LoRA 分支。
- 注意：当前 `_mx_mm` 固定读连续的右操作数并计算 `A @ B.T`。不能原样传入 `W8`；应验证改读布局能否避免 `W8.T.contiguous()` 产生整份副本。缩放移项在舍入前成立，不保证 FP8 梯度相同。
- 固定同一模型、样本、初始状态和随机种子，B=8、G=6、R=1，历史上限 32768。比较重算加反向及完整窗口耗时、显存峰值、权重展开次数，以及 dX 和可训练参数梯度的相对 L2 误差与方向余弦。对照现有实现，并用小矩阵高精度参考判定两路误差。结果出来前不改默认路径。
