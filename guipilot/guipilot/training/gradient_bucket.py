from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index


@dataclass(frozen=True, slots=True)
class GradientBucketSlot:
  # slot_id 是梯度桶中的唯一槽位编号，用于后续查询和释放。
  slot_id: int
  # layer_index 标记该槽位保存的是哪一层主干参数的梯度。
  layer_index: int
  # layer_type 保存 full/linear attention 类型，便于日志和调度排查。
  layer_type: str
  # tensor_count 是该层实际捕获到的梯度张量数量。
  tensor_count: int
  # numel 是该槽位内所有梯度张量的元素总数。
  numel: int
  # bucket_index 是 Megatron-style 参数 bucket 编号；旧 layer 路径为 None。
  bucket_index: int | None = None


class LayerGradientBucket:
  """保存整层 CPU mirror 梯度的有限容量桶。"""

  def __init__(self, capacity_layers: int):
    # 梯度桶容量必须和窗口调度的 4 层分组约束一致。
    if capacity_layers < 4 or capacity_layers % 4 != 0:
      # 非法容量会破坏 CPU/GPU bucket ring 的层数对齐。
      raise ValueError("capacity_layers must be a multiple of 4 and >= 4")
    # capacity_layers 表示最多同时缓存多少层的 CPU 梯度。
    self.capacity_layers = capacity_layers
    # _slots 保存 slot 元数据和该 slot 内的参数名到 CPU 梯度张量映射。
    self._slots: dict[int, tuple[GradientBucketSlot, dict[str, torch.Tensor]]] = {}
    # _next_slot_id 单调递增，避免释放后复用编号造成日志歧义。
    self._next_slot_id = 0

  @property
  def used_slots(self) -> int:
    # 已用槽位数等于当前保存梯度的 layer 数。
    return len(self._slots)

  @property
  def free_slots(self) -> int:
    # 空闲槽位数用于反向阶段判断是否还能继续 D2H 捕获梯度。
    return self.capacity_layers - len(self._slots)

  def has_free_slot(self) -> bool:
    # 返回是否还能接收一层新的梯度。
    return self.free_slots > 0

  def acquire_from_model(
    self,
    model: nn.Module,
    *,
    layer_index: int,
    layer_type: str,
    clear_model_grads: bool = False,
  ) -> GradientBucketSlot:
    # 捕获前必须确认还有空槽，否则继续 D2H 会覆盖未消费梯度。
    if not self.has_free_slot():
      # 槽位耗尽说明 CPU optimizer 或释放逻辑落后于反向产生速度。
      raise RuntimeError("No free gradient bucket slots")

    # gradients 保存当前 layer 的 CPU 梯度副本，键为完整参数名。
    gradients: dict[str, torch.Tensor] = {}
    # numel 累计当前 slot 内所有梯度张量的元素数量。
    numel = 0
    # 遍历模型参数，筛选属于目标 layer 的梯度。
    for name, parameter in model.named_parameters():
      # 非当前 layer 的参数梯度不属于本 slot，继续扫描。
      if parameter_layer_index(name) != layer_index:
        # 跳过其他层，保证一个 slot 只保存一层梯度。
        continue
      # 没有梯度的参数不需要写入 CPU mirror。
      if parameter.grad is None:
        # 这通常表示该参数未参与当前窗口反向或被冻结。
        continue
      # grad: 与 parameter.grad 同形状，复制到 CPU 作为 optimizer 可消费的镜像。
      grad = parameter.grad.detach().to(device="cpu", dtype=parameter.grad.dtype)
      # 用参数名保存 CPU 梯度，后续 optimizer 可以按名字匹配主参数。
      gradients[name] = grad
      # 累计元素数，用于日志显示该 layer 捕获梯度规模。
      numel += grad.numel()
      # clear_model_grads=True 时释放模型侧梯度，降低后续显存/内存持有压力。
      if clear_model_grads:
        # 清空模型参数上的 grad 引用，CPU mirror 已经保存了需要的数据。
        parameter.grad = None

    # 构造 slot 元数据，记录本次捕获的 layer、类型和梯度规模。
    slot = GradientBucketSlot(
      slot_id=self._next_slot_id,
      layer_index=layer_index,
      layer_type=layer_type,
      tensor_count=len(gradients),
      numel=numel,
    )
    # 下一次捕获使用新的 slot_id，避免释放后编号复用。
    self._next_slot_id += 1
    # 把 slot 和梯度映射写入桶内，等待 optimizer 读取或释放。
    self._slots[slot.slot_id] = (slot, gradients)
    # 返回 slot 元数据，调用方用 slot_id 关联后续消费流程。
    return slot

  def gradients(self, slot_id: int) -> dict[str, torch.Tensor]:
    # 返回浅拷贝，防止调用方直接替换桶内 gradients 字典。
    return dict(self._slots[slot_id][1])

  def release(self, slot_id: int) -> None:
    # 释放前确认 slot 存在，避免重复释放掩盖调度错误。
    if slot_id not in self._slots:
      # 未知 slot_id 说明调用方状态机已经和桶状态不同步。
      raise KeyError(f"Unknown gradient bucket slot {slot_id}")
    # 删除 slot 后，CPU 梯度张量引用随之释放给垃圾回收器。
    del self._slots[slot_id]

  def clear(self) -> None:
    # 清空所有槽位，用于训练结束或异常收尾时释放 CPU 梯度引用。
    self._slots.clear()
