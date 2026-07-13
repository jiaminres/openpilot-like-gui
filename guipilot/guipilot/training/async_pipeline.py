from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from queue import Empty, Queue
from collections.abc import Mapping
from typing import Protocol

import torch
from torch import nn

from guipilot.training.parameter_store import ParameterBucketTensorSpec


class ReadyEvent(Protocol):
    def wait(self) -> None:
        # 等待异步传输或同步 CPU 操作完成。
        ...


class LayerSlotStatus(str, Enum):
    # EMPTY 表示参数 slot 从未装载或已经完全空闲。
    EMPTY = "empty"
    # H2D_PENDING 表示 CPU 参数正在向 GPU slot 传输。
    H2D_PENDING = "h2d_pending"
    # READY 表示 H2D 完成，slot 可绑定模型并参与计算。
    READY = "ready"
    # IN_FORWARD 表示该 slot 正在前向中使用。
    IN_FORWARD = "in_forward"
    # NEEDED_FOR_BACKWARD 表示前向结束后该 slot 仍需保留到反向。
    NEEDED_FOR_BACKWARD = "needed_for_backward"
    # REUSABLE 表示该 slot 可重新用于下一层 H2D。
    REUSABLE = "reusable"


@dataclass(frozen=True, slots=True)
class LayerParameterSlot:
    # slot_id 是参数传输 ring 中的槽位编号。
    slot_id: int
    # layer_index 是当前绑定的模型层；空闲时为 None。
    layer_index: int | None
    # status 是该 slot 在 H2D/forward/backward/D2H 生命周期中的状态。
    status: LayerSlotStatus


@dataclass(frozen=True, slots=True)
class StagedTensorSpec:
    # name 是模型参数名。
    name: str
    # shape 是原始张量形状，例如 [out_features, in_features]。
    shape: tuple[int, ...]
    # dtype 是原始张量 dtype。
    dtype: torch.dtype
    # offset_bytes 是该张量在扁平 uint8 storage 中的字节偏移。
    offset_bytes: int
    # num_bytes 是该张量占用的字节数。
    num_bytes: int


@dataclass(frozen=True, slots=True)
class LayerParameterTransferResult:
    # slot 是已完成 H2D 并标记 READY 的参数 slot。
    slot: LayerParameterSlot
    # names 是本次加载进 slot 的参数名列表。
    names: tuple[str, ...]
    # specs 描述每个参数在 slot storage 中的 view 位置和形状。
    specs: tuple[StagedTensorSpec, ...]
    # bytes_used 是该层参数实际占用的 slot 字节数。
    bytes_used: int
    # staged_tensor_count 是经过 pinned staging buffer 的张量数量。
    staged_tensor_count: int
    # direct_tensor_count 是直接从 pinned CPU master H2D 的张量数量。
    direct_tensor_count: int
    # ready_event 是 H2D 完成事件。
    ready_event: ReadyEvent
    # staging_slot_id 是占用的 staging ring 槽位；直接传输时为 None。
    staging_slot_id: int | None = None
    # bucket_index 是 Megatron 风格参数 bucket 编号；旧 layer 路径为 None。
    bucket_index: int | None = None


class CpuReadyEvent:
    def __init__(self) -> None:
        # CPU 路径使用 threading.Event 统一 ReadyEvent 接口。
        self._event = threading.Event()
        # CPU 同步 copy 在返回前已经完成，因此事件直接置位。
        self._event.set()

    def wait(self) -> None:
        # 等待 CPU 事件；通常立即返回。
        self._event.wait()


class CudaReadyEvent:
    def __init__(self, event: torch.cuda.Event) -> None:
        # event 是 CUDA stream 上记录的完成事件。
        self._event = event

    def wait(self) -> None:
        # synchronize 等待对应 CUDA stream 上此前的异步 copy 完成。
        self._event.synchronize()


class LayerParameterSlotPool:
    """参数 H2D/计算/D2H 生命周期的有界 slot 状态机。"""

    # _ALLOWED 定义每个状态允许转到的后继状态，防止 slot 被错误复用。
    _ALLOWED: dict[LayerSlotStatus, tuple[LayerSlotStatus, ...]] = {
        # 空 slot 只能进入 H2D_PENDING。
        LayerSlotStatus.EMPTY: (LayerSlotStatus.H2D_PENDING,),
        # H2D 完成后进入 READY。
        LayerSlotStatus.H2D_PENDING: (LayerSlotStatus.READY,),
        # READY slot 被前向使用时进入 IN_FORWARD。
        LayerSlotStatus.READY: (LayerSlotStatus.IN_FORWARD,),
        # 前向结束后若反向仍需要参数，进入 NEEDED_FOR_BACKWARD。
        LayerSlotStatus.IN_FORWARD: (LayerSlotStatus.NEEDED_FOR_BACKWARD,),
        # 梯度 D2H 完成后进入 REUSABLE。
        # REUSABLE 可以重新 H2D，测试或清理路径也允许回 EMPTY。
        # Frozen backbone slots become reusable once backward no longer needs them.
        LayerSlotStatus.NEEDED_FOR_BACKWARD: (LayerSlotStatus.REUSABLE,),
        LayerSlotStatus.REUSABLE: (LayerSlotStatus.H2D_PENDING, LayerSlotStatus.EMPTY),
    }

    def __init__(self, bucket_slot_count: int) -> None:
        # bucket_slot_count 是 GPU 参数 bucket slot ring 容量，单位为 slot。
        if bucket_slot_count < 1:
            # 至少需要一个 bucket slot。
            raise ValueError("bucket_slot_count must be positive")

        # 保存 bucket slot 容量。
        self.bucket_slot_count = bucket_slot_count

        # _slots 保存每个 slot 的当前状态。
        self._slots = {
            slot_id: LayerParameterSlot(
                slot_id=slot_id,
                layer_index=None,
                status=LayerSlotStatus.EMPTY
            )
            for slot_id in range(bucket_slot_count)
        }

        # _empty_slots 是可被 H2D acquire 的 slot 队列。
        self._empty_slots: Queue[int] = Queue(maxsize=bucket_slot_count)

        # 初始化时所有 slot 都可用。
        for slot_id in range(bucket_slot_count):
            # 将空 slot 放入可用队列。
            self._empty_slots.put(slot_id)

        # _lock 保护 _slots 状态转换。
        self._lock = threading.Lock()

    @property
    def free_slots(self) -> int:
        # 返回当前可 acquire 的 slot 数。
        return self._empty_slots.qsize()

    def acquire_for_h2d(self, *, layer_index: int | None, block: bool = True) -> LayerParameterSlot:
        # 从可用队列拿一个 slot；队列为空时根据 block 决定等待或抛错。
        try:
            # slot_id 是即将接收 layer 参数的槽位。
            slot_id = self._empty_slots.get(block=block)
        # 非阻塞且无 slot 时 Queue 抛 Empty。
        except Empty as exc:
            # 转成 RuntimeError，说明 H2D ring 已满。
            raise RuntimeError("No reusable parameter bucket slots available") from exc
        # 状态检查和写入需要持锁。
        with self._lock:
            # current 是该 slot 的当前状态。
            current = self._slots[slot_id]
            # 只有 EMPTY/REUSABLE 可重新用于 H2D。
            if current.status not in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE):
                # 状态不符时归还队列，避免吞掉 slot。
                self._empty_slots.put(slot_id)
                # 抛出非法复用错误。
                raise RuntimeError(f"Slot {slot_id} is not reusable: {current.status.value}")
            # 标记该 slot 正在为 layer_index H2D。
            slot = LayerParameterSlot(slot_id=slot_id, layer_index=layer_index, status=LayerSlotStatus.H2D_PENDING)
            # 写入状态表。
            self._slots[slot_id] = slot
            # 返回 caller-owned slot。
            return slot

    def mark_ready(self, slot_id: int) -> LayerParameterSlot:
        # H2D 完成后转 READY。
        return self._transition(slot_id, LayerSlotStatus.READY)

    def mark_in_forward(self, slot_id: int) -> LayerParameterSlot:
        # 前向开始时转 IN_FORWARD。
        return self._transition(slot_id, LayerSlotStatus.IN_FORWARD)

    def mark_needed_for_backward(self, slot_id: int) -> LayerParameterSlot:
        # 前向结束后标记反向仍需要该层参数。
        return self._transition(slot_id, LayerSlotStatus.NEEDED_FOR_BACKWARD)

    def mark_reusable(self, slot_id: int) -> LayerParameterSlot:
        # D2H 完成后转 REUSABLE。
        slot = self._transition(slot_id, LayerSlotStatus.REUSABLE)
        # 放回可 acquire 队列。
        self._empty_slots.put(slot_id)
        # 返回新状态。
        return slot

    def release(self, slot_id: int, *, allow_h2d_pending: bool = False) -> LayerParameterSlot:
        """将调用方持有的参数 slot 归还到可复用队列。"""

        # 修改 slot 状态需要持锁。
        with self._lock:
            # current 是当前 slot 状态。
            current = self._slots[slot_id]
            # EMPTY slot 不能释放。
            if current.status == LayerSlotStatus.EMPTY:
                # 说明调用方重复释放或 slot_id 错误。
                raise RuntimeError(f"Cannot release empty parameter bucket slot {slot_id}")
            # 默认不允许释放仍在 H2D 的 slot。
            if current.status == LayerSlotStatus.H2D_PENDING and not allow_h2d_pending:
                # H2D 未完成就释放会导致后续 slot 数据不可信。
                raise RuntimeError(f"Cannot release H2D-pending parameter bucket slot {slot_id}")
            # 已经 REUSABLE 时直接返回，避免重复入队。
            if current.status == LayerSlotStatus.REUSABLE:
                # 不再次 put，防止队列出现重复 slot_id。
                return current
            # 将 slot 标记为 REUSABLE，并清空 layer_index。
            slot = LayerParameterSlot(slot_id=slot_id, layer_index=None, status=LayerSlotStatus.REUSABLE)
            # 写入状态表。
            self._slots[slot_id] = slot
        # 将 slot_id 放回空闲队列。
        self._empty_slots.put(slot_id)
        # 返回新状态。
        return slot

    def slot(self, slot_id: int) -> LayerParameterSlot:
        # 读取 slot 状态需要持锁。
        with self._lock:
            # 返回当前 LayerParameterSlot。
            return self._slots[slot_id]

    def _transition(self, slot_id: int, status: LayerSlotStatus) -> LayerParameterSlot:
        # 状态转换需要持锁。
        with self._lock:
            # current 是转换前状态。
            current = self._slots[slot_id]
            # allowed 是该状态允许的后继集合。
            allowed = self._ALLOWED[current.status]
            # 检查目标状态是否合法。
            if status not in allowed:
                # 非法转换通常表示调度顺序错误。
                raise RuntimeError(f"Invalid layer slot transition: {current.status.value} -> {status.value}")
            # 默认保留当前 layer_index。
            slot = LayerParameterSlot(slot_id=slot_id, layer_index=current.layer_index, status=status)
            # EMPTY 状态必须清空 layer_index。
            if status == LayerSlotStatus.EMPTY:
                # 清空绑定层号。
                slot = LayerParameterSlot(slot_id=slot_id, layer_index=None, status=status)
            # 写入状态表。
            self._slots[slot_id] = slot
            # 返回新状态。
            return slot


class PinnedTensorStagingBuffer:
    """固定大小 CPU uint8 staging buffer，用于把参数打包后再 H2D。"""

    def __init__(self, capacity_bytes: int, *, pin_memory: bool = True) -> None:
        # capacity_bytes 是 staging buffer 总字节容量。
        if capacity_bytes <= 0:
            # 非正容量无法分配 storage。
            raise ValueError("capacity_bytes must be positive")

        # pin_memory=True 时必须有 CUDA 支持。
        if pin_memory and not torch.cuda.is_available():
            # pinned memory 主要服务 CUDA H2D。
            raise RuntimeError("Pinned staging buffer requires CUDA-enabled torch")

        # 保存容量。
        self.capacity_bytes = int(capacity_bytes)

        # storage 是扁平 CPU uint8 buffer，形状 [capacity_bytes]。
        self.storage = torch.empty(
            self.capacity_bytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin_memory,
        )

        # 要求 pinned 时验证实际分配结果。
        if pin_memory and not self.storage.is_pinned():
            # pinned 分配失败时必须暴露，不允许 silently fallback。
            raise RuntimeError("Staging buffer allocation is not pinned")

        # _cursor 是当前已使用字节数。
        self._cursor = 0

    @property
    def used_bytes(self) -> int:
        # 返回当前 cursor 位置，也就是已写入字节数。
        return self._cursor

    @property
    def free_bytes(self) -> int:
        # 返回剩余可写字节数。
        return self.capacity_bytes - self._cursor

    def reset(self) -> None:
        # 重置 cursor，不清零 storage 内容。
        self._cursor = 0

    def stage_tensors(self, tensors: Mapping[str, torch.Tensor], *, reset: bool = True) -> tuple[StagedTensorSpec, ...]:
        # reset=True 时从 buffer 开头重新打包。
        if reset:
            # 清空逻辑 cursor。
            self.reset()
        # specs 记录每个张量在 storage 中的字节位置。
        specs: list[StagedTensorSpec] = []
        # 按传入顺序打包张量。
        for name, tensor in tensors.items():
            # staging 只接受 CPU tensor。
            if tensor.device.type != "cpu":
                # GPU tensor 不应再进入 CPU staging。
                raise RuntimeError(f"Cannot stage non-CPU tensor {name}")
            # source 是 contiguous CPU tensor，形状与 tensor 相同。
            source = tensor.detach().contiguous()
            # byte_view 是 source 的 uint8 扁平视图，形状 [num_bytes]。
            byte_view = source.view(torch.uint8).view(-1)
            # num_bytes 是该张量占用字节数。
            num_bytes = int(byte_view.numel())
            # offset 是该张量写入 storage 的起始字节。
            offset = self._cursor
            # end 是该张量写入后的结束字节。
            end = offset + num_bytes
            # 写入不能超过 buffer 容量。
            if end > self.capacity_bytes:
                # 容量不足说明 staging buffer 配置太小。
                raise RuntimeError(
                    "Staging buffer capacity exceeded: "
                    f"needed={end} capacity={self.capacity_bytes}"
                )
            # 将 uint8 字节写入 staging storage。
            self.storage[offset:end].copy_(byte_view)
            # 保存该张量的 view 规格。
            specs.append(
                StagedTensorSpec(
                    name=name,
                    shape=tuple(tensor.shape),
                    dtype=tensor.dtype,
                    offset_bytes=offset,
                    num_bytes=num_bytes,
                )
            )
            # cursor 前进到 end。
            self._cursor = end
        # 返回不可变 specs。
        return tuple(specs)

    def view(self, spec: StagedTensorSpec) -> torch.Tensor:
        # end 是 spec 对应的结束字节。
        end = spec.offset_bytes + spec.num_bytes
        # spec 必须落在 buffer 容量内。
        if spec.offset_bytes < 0 or end > self.capacity_bytes:
            # 越界 spec 说明打包元数据错误。
            raise ValueError(f"Staged tensor spec is outside buffer: {spec}")
        # 返回按 spec dtype/shape 解释的 storage view。
        return self.storage[spec.offset_bytes:end].view(spec.dtype).view(spec.shape)


class LayerParameterTransferPool:
    """预分配参数 bucket 传输 slot；每个 slot 持有目标设备上的扁平 uint8 参数区。"""

    def __init__(
            self,
            model: nn.Module,
            *,
            bucket_slot_count: int,
            max_bucket_bytes: int,
            device: torch.device | str = "cuda",
            h2d_stream: torch.cuda.Stream | None = None,
            staging_buffer: PinnedTensorStagingBuffer | None = None,
            force_staging: bool = False,
    ) -> None:
        # max_bucket_bytes 是单个参数 bucket slot 的最大字节容量。
        if max_bucket_bytes <= 0:
            # 非正容量无法分配 slot storage。
            raise ValueError("max_bucket_bytes must be positive")

        # 保存被替换参数 view 的模型对象。
        self.model = model

        # device 是参数 slot storage 的目标设备，生产通常是 cuda。
        self.device = torch.device(device)

        # CUDA slot 要求 CUDA 可用。
        if self.device.type == "cuda" and not torch.cuda.is_available():
            # 不 fallback 到 CPU 参数 slot。
            raise RuntimeError("CUDA layer transfer pool requires CUDA-enabled torch")

        # 保存单 bucket slot 字节容量。
        self.max_bucket_bytes = int(max_bucket_bytes)

        # slot_pool 管理参数 bucket slot 生命周期。
        self.slot_pool = LayerParameterSlotPool(bucket_slot_count)

        # h2d_stream 是参数 H2D copy 使用的 CUDA stream。
        self.h2d_stream = h2d_stream

        # force_staging=True 时，即便 source 已 pinned 也走 staging buffer。
        self.force_staging = force_staging

        # bucket_slot_count 是统一 slot 数：GPU resident slot 与 CPU H2D staging slot 固定 1:1。
        self.bucket_slot_count = int(bucket_slot_count)

        # staging_buffer 是 CPU pinned 打包区。
        self.staging_buffer = staging_buffer

        # 未提供 staging_buffer 且 CUDA/force_staging 需要时自动创建。
        if (self.staging_buffer is None and
                (self.device.type == "cuda" or self.force_staging)):
            # 容量为 max_bucket_bytes * bucket_slot_count。
            self.staging_buffer = PinnedTensorStagingBuffer(
                self.max_bucket_bytes * self.bucket_slot_count,
                pin_memory=self.device.type == "cuda",
            )

        # CUDA H2D staging buffer 必须是 pinned。
        if (self.device.type == "cuda" and
                self.staging_buffer is not None and
                not self.staging_buffer.storage.is_pinned()):
            # pageable staging 无法保证异步 H2D。
            raise RuntimeError("CUDA H2D staging buffer must be pinned")

        # 如果传入外部 staging_buffer，检查容量是否覆盖整个 staging ring。
        if self.staging_buffer is not None:
            # required_staging_bytes 是 staging ring 总需求。
            required_staging_bytes = self.max_bucket_bytes * self.bucket_slot_count

            # 外部 buffer 容量不能小于需求。
            if self.staging_buffer.capacity_bytes < required_staging_bytes:
                # 容量不足会让后续 staging_slot 越界。
                raise RuntimeError(
                    "H2D staging buffer is smaller than the transfer slot ring: "
                    f"capacity={self.staging_buffer.capacity_bytes} required={required_staging_bytes}"
                )

        # _empty_staging_slots 是可用 staging 槽队列。
        self._empty_staging_slots: Queue[int] | None = None

        # 有 staging_buffer 时初始化 staging ring。
        if self.staging_buffer is not None:
            # 创建 staging slot 队列。
            self._empty_staging_slots = Queue(maxsize=self.bucket_slot_count)

            # 初始化所有 staging slot 为空。
            for staging_slot_id in range(self.bucket_slot_count):
                # 放入可用队列。
                self._empty_staging_slots.put(staging_slot_id)

        # _active_staging_keys 记录仍被异步 H2D event 占用的 staging slot。
        self._active_staging_keys: set[tuple[int, int, int]] = set()

        # _staging_lock 保护 active staging 集合。
        self._staging_lock = threading.Lock()

        # _slot_reuse_events 记录参数 slot 复用前需要等待的事件。
        self._slot_reuse_events: dict[int, ReadyEvent] = {}

        # _slot_reuse_lock 保护 reuse event 表。
        self._slot_reuse_lock = threading.Lock()

        # _slot_storage_base 是目标设备上的连续参数 bucket ring，形状 [bucket_slot_count * max_bucket_bytes]。
        self._slot_storage_base = torch.empty(
            self.max_bucket_bytes * self.bucket_slot_count,
            dtype=torch.uint8,
            device=self.device,
        )

        # _slot_storage 是从连续 ring 切出的每个 bucket slot view，形状为 bucket_slot_count 个 [max_bucket_bytes]。
        self._slot_storage = tuple(
            self._slot_storage_base[
                slot_id * self.max_bucket_bytes: (slot_id + 1) * self.max_bucket_bytes
            ]
            for slot_id in range(bucket_slot_count)
        )

        # _slot_specs 记录每个已加载 slot 内参数 view 的规格。
        self._slot_specs: dict[int, tuple[StagedTensorSpec, ...]] = {}

        # _closed 保证 transfer pool 的显存和 pinned storage 只释放一次。
        self._closed = False

    @property
    def free_parameter_slots(self) -> int:
        # 返回可用于新 H2D 的参数 slot 数。
        return self.slot_pool.free_slots

    def load_layer(
            self,
            parameter_store,
            *,
            layer_index: int,
            names: tuple[str, ...] | None = None,
            bind_to_model: bool = True,
            block: bool = True,
    ) -> LayerParameterTransferResult:
        # selected_names 是本次要加载到 bucket slot 的参数名列表。
        selected_names = names if names is not None else parameter_store.names_for_layers([layer_index])
        # 目标层必须至少有一个参数。
        if not selected_names:
            # 参数名为空通常表示 layer_index 分类错误。
            raise ValueError(f"No parameter names found for layer {layer_index}")
        # tensors 是 CPU master 参数映射，形状与模型参数原始形状一致。
        tensors = {name: parameter_store.tensor(name) for name in selected_names}
        # specs 描述每个参数在 flat bucket slot storage 内的字节偏移和形状。
        specs = _build_staged_specs(tensors)
        # bytes_used 是当前参数集合占用的最大结束字节。
        bytes_used = max((spec.offset_bytes + spec.num_bytes for spec in specs), default=0)
        # 当前参数集合不能超过单 bucket slot 容量。
        if bytes_used > self.max_bucket_bytes:
            # 超出说明 max_bucket_bytes 配置太小。
            raise RuntimeError(
                "Parameter bucket slot capacity exceeded: "
                f"needed={bytes_used} capacity={self.max_bucket_bytes}"
            )

        # acquire 一个参数 bucket slot，并标记为 H2D_PENDING。
        slot = self.slot_pool.acquire_for_h2d(layer_index=layer_index, block=block)
        # copy 返回前保持 None；提交成功后异常清理必须等待 event 并归还 staging slot。
        ready_event: ReadyEvent | None = None
        staging_slot_id: int | None = None
        # 出错时必须释放 slot，避免 ring 死锁。
        try:
            # 如果该 slot 上次复用还挂着事件，则先等待事件完成；失败也由本 try 归还参数 slot。
            self._wait_slot_reuse_event(slot.slot_id)
            # storage 是目标设备上的 flat uint8 bucket slot，形状 [max_bucket_bytes]。
            storage = self._slot_storage[slot.slot_id]
            # 发起 CPU->device copy，可能走 direct pinned H2D 或 staging H2D。
            ready_event, staged_count, direct_count, staging_slot_id = self._copy_tensors_to_slot(
                slot.slot_id,
                storage,
                tensors,
                specs,
                block=block,
            )
            # copy 请求提交后，slot 状态转 READY。
            ready_slot = self.slot_pool.mark_ready(slot.slot_id)
            # 记录 bucket slot 内参数布局，后续 bind_slot_to_model 用它生成 view。
            self._slot_specs[slot.slot_id] = specs
            # 需要时立即把模型参数替换为 slot storage view。
            if bind_to_model:
                # 绑定后的 nn.Parameter 直接引用目标设备 slot view。
                self.bind_slot_to_model(ready_slot.slot_id)
            # 返回 H2D 结果和 ready event。
            return LayerParameterTransferResult(
                slot=ready_slot,
                names=selected_names,
                specs=specs,
                bytes_used=bytes_used,
                staged_tensor_count=staged_count,
                direct_tensor_count=direct_count,
                ready_event=ready_event,
                staging_slot_id=staging_slot_id,
            )
        # 任何部分 copy 异常都要释放参数 bucket slot。
        except BaseException:
            # copy 已提交后必须先等 H2D 完成并归还 staging，不能让新请求覆盖仍在传输的 storage。
            self._abort_failed_transfer(slot.slot_id, ready_event, staging_slot_id)
            self._slot_specs.pop(slot.slot_id, None)
            self.release_loaded_slot(slot.slot_id, allow_h2d_pending=True)
            # 保留原异常。
            raise

    def load_bucket(
            self,
            parameter_store,
            *,
            bucket_index: int,
            bind_to_model: bool = True,
            block: bool = True,
    ) -> LayerParameterTransferResult:
        # bucket_names 是该 bucket 中当前 store 可见的参数名。
        selected_names = parameter_store.bucket_names(bucket_index)
        # bucket 必须至少包含一个可见参数。
        if not selected_names:
            # 空 bucket 不应该进入 H2D 调度链。
            raise ValueError(f"No parameter names found for bucket {bucket_index}")
        # bucket_specs 直接复用 CPU master bucket 的 offset，保证 CPU/GPU view 布局一致。
        bucket_specs = parameter_store.bucket_tensor_specs(bucket_index)
        # staged specs 是 GPU slot 内 view 元数据。
        specs = tuple(_bucket_tensor_spec_to_staged_spec(spec) for spec in bucket_specs)
        # bytes_used 是整段 bucket storage 要搬运的字节数。
        bytes_used = max((spec.offset_bytes + spec.num_bytes for spec in specs), default=0)
        # bucket 不能超过单个 GPU slot 容量。
        if bytes_used > self.max_bucket_bytes:
            # 这说明 resident 参数预算推导出的 bucket slot 太小。
            raise RuntimeError(
                "Parameter bucket slot capacity exceeded: "
                f"bucket={bucket_index} needed={bytes_used} capacity={self.max_bucket_bytes}"
            )

        # 使用 bucket 覆盖的第一层作为可选调试层号；bucket 本身才是调度单位。
        bucket = parameter_store.bucket_layout.buckets[bucket_index]
        layer_index = int(bucket.layer_indices[0]) if bucket.layer_indices else None
        # acquire 一个参数 bucket slot，并标记为 H2D_PENDING。
        slot = self.slot_pool.acquire_for_h2d(layer_index=layer_index, block=block)
        # copy 返回前保持 None；mark/bind 异常时需要按真实异步状态收尾。
        ready_event: ReadyEvent | None = None
        staging_slot_id: int | None = None
        # 出错时释放 slot。
        try:
            # 复用 slot 前等待上一次 kernel/reuse event 完成；等待失败也必须归还参数 slot。
            self._wait_slot_reuse_event(slot.slot_id)
            # storage 是目标设备上的 flat uint8 bucket slot。
            storage = self._slot_storage[slot.slot_id]
            # 从 CPU 连续 bucket storage 到 GPU slot 进行整段 H2D。
            ready_event, staged_count, direct_count, staging_slot_id = self._copy_bucket_storage_to_slot(
                slot.slot_id,
                storage,
                parameter_store.bucket_storage(bucket_index),
                bytes_used=bytes_used,
                tensor_count=len(selected_names),
                block=block,
            )
            # H2D 提交后标记 READY。
            ready_slot = self.slot_pool.mark_ready(slot.slot_id)
            # 记录 bucket slot 内参数布局。
            self._slot_specs[slot.slot_id] = specs
            # 立即把模型参数绑定到 GPU bucket slot view。
            if bind_to_model:
                self.bind_slot_to_model(ready_slot.slot_id)
            # 返回 transfer 结果。
            return LayerParameterTransferResult(
                slot=ready_slot,
                names=selected_names,
                specs=specs,
                bytes_used=bytes_used,
                staged_tensor_count=staged_count,
                direct_tensor_count=direct_count,
                ready_event=ready_event,
                staging_slot_id=staging_slot_id,
                bucket_index=bucket_index,
            )
        except BaseException:
            # 等待可能已提交的 H2D，再归还 staging/参数 slot，避免异步覆盖和 staging 泄漏。
            self._abort_failed_transfer(slot.slot_id, ready_event, staging_slot_id)
            self._slot_specs.pop(slot.slot_id, None)
            self.release_loaded_slot(slot.slot_id, allow_h2d_pending=True)
            raise

    def bind_slot_to_model(self, slot_id: int) -> None:
        # specs 是该 bucket slot 内参数布局。
        specs = self._slot_specs[slot_id]
        # storage 是该 bucket slot 的目标设备 flat uint8 参数区。
        storage = self._slot_storage[slot_id]

        # replacements 先完成全部路径解析、view 校验和 Parameter 构造；任一项失败时模型保持原状。
        replacements: list[tuple[nn.Module, str, nn.Parameter]] = []
        for spec in specs:
            # _storage_view 返回按 dtype/shape 解释的参数 view。
            view = _storage_view(storage, spec)
            owner, parameter_name, existing = _resolve_model_parameter_owner(
                self.model,
                spec.name,
            )

            # 新 Parameter 继承旧参数 requires_grad，并继续共享 bucket slot storage。
            replacement = nn.Parameter(view, requires_grad=bool(existing.requires_grad))
            replacements.append((owner, parameter_name, replacement))

        # 全部 replacement 都准备完成后再提交，避免半绑定模型引用随后被回收的 slot。
        for owner, parameter_name, replacement in replacements:
            owner._parameters[parameter_name] = replacement

    def wait_ready(self, result: LayerParameterTransferResult) -> None:
        # 等待 H2D ready event 完成。
        result.ready_event.wait()
        # H2D 完成后释放该 result 占用的 staging slot。
        self._release_result_staging_slot(result)

    def slot_storage(self, slot_id: int) -> torch.Tensor:
        # 返回目标设备 flat uint8 bucket slot storage，形状 [max_bucket_bytes]。
        return self._slot_storage[slot_id]

    def slot_view(self, slot_id: int, spec: StagedTensorSpec) -> torch.Tensor:
        # 返回指定参数在 bucket slot storage 中的 dtype/shape view。
        return _storage_view(self._slot_storage[slot_id], spec)

    def mark_in_forward(self, slot_id: int) -> LayerParameterSlot:
        # 参数 bucket slot 进入前向使用状态。
        return self.slot_pool.mark_in_forward(slot_id)

    def mark_needed_for_backward(self, slot_id: int) -> LayerParameterSlot:
        # 前向完成后保留 slot 给反向使用。
        return self.slot_pool.mark_needed_for_backward(slot_id)

    def mark_reusable(self, slot_id: int) -> LayerParameterSlot:
        # 该层反向/D2H 完成后将 bucket slot 标记可复用。
        return self.slot_pool.mark_reusable(slot_id)

    def release_loaded_slot(
            self,
            slot_id: int,
            *,
            allow_h2d_pending: bool = False,
            reuse_ready_event: ReadyEvent | None = None,
    ) -> LayerParameterSlot:
        # 删除该 bucket slot 的参数布局记录。
        self._slot_specs.pop(slot_id, None)
        # 如果释放后还需要等待某个事件才能复用，则记录 reuse event。
        if reuse_ready_event is not None:
            # 写入 reuse event 表需要持锁。
            with self._slot_reuse_lock:
                # 下一次 acquire 同一 bucket slot 时会等待该事件。
                self._slot_reuse_events[slot_id] = reuse_ready_event
        # 通过 slot_pool 释放状态并入队。
        return self.slot_pool.release(slot_id, allow_h2d_pending=allow_h2d_pending)

    def _wait_slot_reuse_event(self, slot_id: int) -> None:
        # 取出该 slot 上一次释放时登记的 reuse event。
        with self._slot_reuse_lock:
            # pop 保证只等待一次。
            event = self._slot_reuse_events.pop(slot_id, None)
        # 有事件时必须等待完成。
        if event is not None:
            # 防止覆盖仍被异步操作读取的 slot storage。
            event.wait()

    def _copy_tensors_to_slot(
            self,
            slot_id: int,
            storage: torch.Tensor,
            tensors: Mapping[str, torch.Tensor],
            specs: tuple[StagedTensorSpec, ...],
            *,
            block: bool,
    ) -> tuple[ReadyEvent, int, int, int | None]:
        # staged_count 统计经过 staging buffer 的张量数量。
        staged_count = 0
        # direct_count 统计直接 copy 到目标 slot 的张量数量。
        direct_count = 0
        # CUDA 下若 source 非 pinned，或 force_staging=True，则需要 staging slot。
        needs_staging = self.force_staging or (
                self.device.type == "cuda" and any(not tensor.is_pinned() for tensor in tensors.values())
        )
        # staging_slot_id 是 staging ring 中的槽位编号。
        staging_slot_id: int | None = self._acquire_staging_slot(block=block) if needs_staging else None
        # CUDA 目标设备路径使用异步 H2D stream。
        if self.device.type == "cuda":
            # stream 是 H2D 专用 CUDA stream。
            stream = self.h2d_stream
            # 未提供 stream 时创建一个。
            if stream is None:
                # stream 绑定目标 CUDA device。
                stream = torch.cuda.Stream(device=self.device)
                # 缓存供后续 layer 复用。
                self.h2d_stream = stream
            # 出错时需要释放 staging slot。
            try:
                # 所有 H2D copy 都排到 h2d_stream 上。
                with torch.cuda.stream(stream):
                    # 逐参数发起 copy。
                    for spec in specs:
                        # source 是 CPU master 参数。
                        source = tensors[spec.name]
                        # target 是 GPU slot storage view，形状等于 source.shape。
                        target = _storage_view(storage, spec)
                        # source 已 pinned 且不强制 staging 时直接 H2D。
                        if not self.force_staging and source.is_pinned():
                            # non_blocking=True 允许 H2D 与计算重叠。
                            target.copy_(source, non_blocking=True)
                            # 统计直接传输张量数。
                            direct_count += 1
                            # 当前参数处理完成。
                            continue
                        # 需要 staging 时必须已经 acquire staging slot。
                        if staging_slot_id is None:
                            # 没有 staging slot 说明调用方配置错误。
                            raise RuntimeError(f"Parameter {spec.name} requires pinned staging before H2D")
                        # staging_view 是 CPU pinned staging buffer 中该参数的 view。
                        staging_view = self._staging_view(staging_slot_id, spec)
                        # 先把 pageable/普通 CPU 参数同步写入 staging_view。
                        staging_view.copy_(source)
                        # 再从 pinned staging_view 异步 H2D 到 GPU slot。
                        target.copy_(staging_view, non_blocking=True)
                        # 统计 staging 传输张量数。
                        staged_count += 1
                    # event 记录全部参数 H2D copy 之后。
                    event = torch.cuda.Event()
                    # 训练循环等待该 event 判断参数是否可用。
                    event.record(stream)
                # ready_event 封装 CUDA event。
                ready_event = CudaReadyEvent(event)
                # 有 staging slot 时，必须等 H2D 完成后才能释放 staging slot。
                if staging_slot_id is not None:
                    # 登记 active staging key。
                    self._register_staging_slot(slot_id, staging_slot_id, ready_event)
                # 返回 ready event 和 copy 统计。
                return ready_event, staged_count, direct_count, staging_slot_id
            # 异常路径释放 staging slot。
            except BaseException:
                # 前面的 H2D 可能已经进入专用 stream；异常清理前必须等它们停止读取 staging/slot。
                stream.synchronize()
                # 如果已经 acquire staging slot，需要归还。
                if staging_slot_id is not None:
                    # 释放 staging slot。
                    self._release_staging_slot(staging_slot_id)
                # 保留原异常。
                raise

        # CPU 目标路径用于测试或 CPU fallback 单元测试，不涉及 CUDA event。
        try:
            # 逐参数复制到 CPU slot storage。
            for spec in specs:
                # source 是 CPU master 参数。
                source = tensors[spec.name]
                # target 是 CPU slot storage view。
                target = _storage_view(storage, spec)
                # force_staging=True 时先经过 staging buffer。
                if self.force_staging:
                    # 强制 staging 必须有 staging slot。
                    if staging_slot_id is None:
                        # 没有 staging slot 说明配置错误。
                        raise RuntimeError("force_staging requires a staging buffer")
                    # staging_view 是 staging buffer 中该参数的 view。
                    staging_view = self._staging_view(staging_slot_id, spec)
                    # CPU source -> staging。
                    staging_view.copy_(source)
                    # staging -> target。
                    target.copy_(staging_view)
                    # 统计 staging 张量。
                    staged_count += 1
                # 普通 CPU 路径直接 copy。
                else:
                    # source -> target。
                    target.copy_(source)
                    # 统计直接 copy 张量。
                    direct_count += 1
            # CPU copy 同步完成，返回 ready event。
            return CpuReadyEvent(), staged_count, direct_count, None
        # CPU 路径使用完 staging slot 后立即释放。
        finally:
            # 有 staging slot 时归还。
            if staging_slot_id is not None:
                # CPU copy 已完成，可以立即释放。
                self._release_staging_slot(staging_slot_id)

    def _copy_bucket_storage_to_slot(
            self,
            slot_id: int,
            storage: torch.Tensor,
            source_storage: torch.Tensor,
            *,
            bytes_used: int,
            tensor_count: int,
            block: bool,
    ) -> tuple[ReadyEvent, int, int, int | None]:
        # source_storage 必须是 CPU uint8 bucket storage。
        if source_storage.device.type != "cpu":
            # CPU master bucket 不能来自 GPU。
            raise RuntimeError("Parameter bucket source storage must be on CPU")
        # 只搬运有效字节前缀。
        source_slice = source_storage[:bytes_used]
        target_slice = storage[:bytes_used]
        # CUDA 下 pageable source 或强制 staging 时需要 pinned staging slot。
        needs_staging = self.force_staging or (self.device.type == "cuda" and not source_storage.is_pinned())
        # 获取 staging slot。
        staging_slot_id: int | None = self._acquire_staging_slot(block=block) if needs_staging else None
        # CUDA 目标路径。
        if self.device.type == "cuda":
            # 获取 H2D stream。
            stream = self.h2d_stream
            if stream is None:
                # 延迟创建并复用。
                stream = torch.cuda.Stream(device=self.device)
                self.h2d_stream = stream
            try:
                # H2D copy 入专用 stream。
                with torch.cuda.stream(stream):
                    # 直接从 pinned CPU bucket H2D。
                    if staging_slot_id is None:
                        target_slice.copy_(source_slice, non_blocking=True)
                        staged_count = 0
                        direct_count = tensor_count
                    # 先同步写入 pinned staging，再异步 H2D。
                    else:
                        staging_offset = staging_slot_id * self.max_bucket_bytes
                        staging_end = staging_offset + bytes_used
                        if staging_end > self.staging_buffer.capacity_bytes:  # type: ignore[union-attr]
                            # staging ring 容量不足。
                            raise RuntimeError(
                                "Parameter bucket exceeds H2D staging slot capacity: "
                                f"needed={bytes_used} capacity={self.max_bucket_bytes}"
                            )
                        staging_slice = self.staging_buffer.storage[
                            staging_offset:staging_end]  # type: ignore[union-attr]
                        staging_slice.copy_(source_slice)
                        target_slice.copy_(staging_slice, non_blocking=True)
                        staged_count = tensor_count
                        direct_count = 0
                    # event 记录整段 bucket H2D 完成。
                    event = torch.cuda.Event()
                    event.record(stream)
                ready_event = CudaReadyEvent(event)
                if staging_slot_id is not None:
                    # staging slot 需要等待 H2D 完成后释放。
                    self._register_staging_slot(slot_id, staging_slot_id, ready_event)
                return ready_event, staged_count, direct_count, staging_slot_id
            except BaseException:
                # copy 后续步骤失败时，先等待已经提交到专用 stream 的 H2D，避免复用仍被读取的 storage。
                stream.synchronize()
                # 异常路径归还 staging slot。
                if staging_slot_id is not None:
                    self._release_staging_slot(staging_slot_id)
                raise

        # CPU 目标路径用于单元测试。
        try:
            if staging_slot_id is None:
                target_slice.copy_(source_slice)
                return CpuReadyEvent(), 0, tensor_count, None
            # CPU force_staging 路径。
            staging_offset = staging_slot_id * self.max_bucket_bytes
            staging_end = staging_offset + bytes_used
            if self.staging_buffer is None or staging_end > self.staging_buffer.capacity_bytes:
                # staging buffer 不足。
                raise RuntimeError("Parameter bucket exceeds H2D staging slot capacity")
            staging_slice = self.staging_buffer.storage[staging_offset:staging_end]
            staging_slice.copy_(source_slice)
            target_slice.copy_(staging_slice)
            return CpuReadyEvent(), tensor_count, 0, None
        finally:
            # CPU copy 同步完成，可立即释放 staging slot。
            if staging_slot_id is not None:
                self._release_staging_slot(staging_slot_id)

    def _acquire_staging_slot(self, *, block: bool) -> int:
        # staging_buffer 和队列必须存在。
        if self.staging_buffer is None or self._empty_staging_slots is None:
            # 调用方要求 staging 但未配置 buffer。
            raise RuntimeError("H2D staging buffer is not configured")
        # 从 staging ring 获取一个空 slot。
        try:
            # 根据 block 决定等待或立即失败。
            return self._empty_staging_slots.get(block=block)
        # staging ring 无空位时 Queue 抛 Empty。
        except Empty as exc:
            # 转成 RuntimeError，说明 H2D staging 背压耗尽。
            raise RuntimeError("No reusable H2D staging slots available") from exc

    def _register_staging_slot(self, slot_id: int, staging_slot_id: int, ready_event: ReadyEvent) -> None:
        # 登记 active staging slot 需要持锁。
        with self._staging_lock:
            # key 包含参数 slot、staging slot 和 event id，避免错误释放新一轮事件。
            self._active_staging_keys.add((slot_id, staging_slot_id, id(ready_event)))

    def _release_result_staging_slot(self, result: LayerParameterTransferResult) -> None:
        # direct H2D 没有 staging slot。
        if result.staging_slot_id is None:
            # 无需释放。
            return
        self._release_registered_staging_slot(
            result.slot.slot_id,
            result.staging_slot_id,
            result.ready_event,
        )

    def _release_registered_staging_slot(
            self,
            slot_id: int,
            staging_slot_id: int,
            ready_event: ReadyEvent,
    ) -> None:
        # key 必须和 register 时一致。
        key = (slot_id, staging_slot_id, id(ready_event))
        # 修改 active set 需要持锁。
        with self._staging_lock:
            # 如果 key 已被释放或不存在，直接返回。
            if key not in self._active_staging_keys:
                # 防止重复 release。
                return
            # 移除 active key。
            self._active_staging_keys.remove(key)
        # 将 staging slot 放回空闲队列。
        self._release_staging_slot(staging_slot_id)

    def _abort_failed_transfer(
            self,
            slot_id: int,
            ready_event: ReadyEvent | None,
            staging_slot_id: int | None,
    ) -> None:
        # copy 尚未成功返回时，底层函数负责归还自己取得的 staging slot。
        if ready_event is None:
            return
        # 已提交异步 copy 时先等待完成，随后才能复用 GPU 参数 slot 和 CPU staging slot。
        ready_event.wait()
        if staging_slot_id is not None:
            self._release_registered_staging_slot(slot_id, staging_slot_id, ready_event)

    def _release_staging_slot(self, staging_slot_id: int) -> None:
        # 没有 staging 队列时无需处理。
        if self._empty_staging_slots is None:
            # CPU direct 或无 staging 模式。
            return
        # 归还 staging slot。
        self._empty_staging_slots.put(staging_slot_id)

    def _staging_view(self, staging_slot_id: int, spec: StagedTensorSpec) -> torch.Tensor:
        # staging_buffer 必须存在。
        if self.staging_buffer is None:
            # 调用方要求 staging view 但未配置 buffer。
            raise RuntimeError("H2D staging buffer is not configured")
        # offset 是 slot-local 偏移转换到全局 staging buffer 偏移。
        offset = staging_slot_id * self.max_bucket_bytes + spec.offset_bytes
        # end 是 view 结束字节。
        end = offset + spec.num_bytes
        # view 必须落在 staging buffer 容量内。
        if offset < 0 or end > self.staging_buffer.capacity_bytes:
            # 越界说明 staging slot 或 spec 计算错误。
            raise RuntimeError(
                "Staged tensor spec is outside slot-local H2D staging buffer: "
                f"staging_slot={staging_slot_id} name={spec.name}"
            )
        # 返回 staging buffer 的 dtype/shape view。
        return self.staging_buffer.storage[offset:end].view(spec.dtype).view(spec.shape)

    def close(self) -> None:
        # close 可由正常结束和异常 finally 重复调用。
        if self._closed:
            return

        # H2D stream 上可能仍有已提交 copy；先同步后才能释放 staging 和 GPU ring。
        if self.h2d_stream is not None:
            self.h2d_stream.synchronize()

        # 已释放参数 slot 可能仍带计算侧 reuse event，逐个等待后清空事件表。
        with self._slot_reuse_lock:
            reuse_events = tuple(self._slot_reuse_events.values())
            self._slot_reuse_events.clear()
        for event in reuse_events:
            event.wait()

        # manager.close() 必须先归还所有参数 slot；否则模型仍可能引用 ring 内参数。
        busy_slots = tuple(
            slot_id
            for slot_id in range(self.bucket_slot_count)
            if self.slot_pool.slot(slot_id).status not in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE)
        )
        if busy_slots:
            raise RuntimeError(f"Cannot close parameter transfer pool with active bucket slots: {busy_slots}")

        # H2D 已同步，active staging 标记不再代表在途 DMA。
        with self._staging_lock:
            self._active_staging_keys.clear()

        # 解除连续 GPU ring、参数 view 和 pinned staging 强引用。
        self._slot_specs.clear()
        self._slot_storage = ()
        self._slot_storage_base = None
        self.staging_buffer = None
        self._empty_staging_slots = None
        self.h2d_stream = None
        self._closed = True


def _build_staged_specs(tensors: Mapping[str, torch.Tensor]) -> tuple[StagedTensorSpec, ...]:
    # 参数 H2D 只接受 CPU master tensor。
    return _build_staged_specs_from_tensors(tensors, require_cpu=True)


def _bucket_tensor_spec_to_staged_spec(spec: ParameterBucketTensorSpec) -> StagedTensorSpec:
    # GPU slot 使用与 CPU master bucket 完全相同的 offset/shape/dtype。
    return StagedTensorSpec(
        name=spec.name,
        shape=spec.shape,
        dtype=spec.dtype,
        offset_bytes=spec.offset_bytes,
        num_bytes=spec.num_bytes,
    )


def _build_staged_specs_from_tensors(
        tensors: Mapping[str, torch.Tensor],
        *,
        require_cpu: bool,
) -> tuple[StagedTensorSpec, ...]:
    # specs 累积每个张量的扁平 storage 布局。
    specs: list[StagedTensorSpec] = []
    # offset 是下一个张量可用的字节偏移。
    offset = 0
    # 按参数字典顺序构造布局。
    for name, tensor in tensors.items():
        # require_cpu=True 时，源参数必须在 CPU。
        if require_cpu and tensor.device.type != "cpu":
            # 非 CPU master 不能进入 H2D 参数 store。
            raise RuntimeError(f"Cannot transfer non-CPU master tensor {name}")
        # 当前布局要求张量已 contiguous。
        if not tensor.is_contiguous():
            # 非 contiguous 张量需要调用方先整理，避免隐式 copy。
            raise RuntimeError(f"Parameter tensor {name} must be contiguous")
        # item_size 是该 dtype 每元素字节数。
        item_size = tensor.element_size()
        # offset 按 dtype 字节数对齐，保证 view(dtype) 合法。
        offset = _align_to(offset, item_size)
        # num_bytes 是该张量总字节数。
        num_bytes = tensor.numel() * item_size
        # 记录该张量在 flat uint8 storage 中的 layout。
        specs.append(
            StagedTensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                offset_bytes=offset,
                num_bytes=num_bytes,
            )
        )
        # offset 前进到下一个可写位置。
        offset += num_bytes
    # 返回不可变 specs。
    return tuple(specs)


def _align_to(value: int, alignment: int) -> int:
    # alignment <= 1 时无需对齐。
    if alignment <= 1:
        # 直接返回原值。
        return value
    # remainder 是当前 value 除以 alignment 的余数。
    remainder = value % alignment
    # 已对齐时返回原值，否则补齐到下一个 alignment 边界。
    return value if remainder == 0 else value + alignment - remainder


def _storage_view(storage: torch.Tensor, spec: StagedTensorSpec) -> torch.Tensor:
    # end 是该 spec 的结束字节。
    end = spec.offset_bytes + spec.num_bytes
    # spec 不能超过 flat storage 长度。
    if end > storage.numel():
        # 越界说明 max_bucket_bytes 或 spec 构造错误。
        raise RuntimeError(f"Spec {spec.name} exceeds slot storage")
    # 将 uint8 storage 切片解释回 spec.dtype/spec.shape。
    return storage[spec.offset_bytes:end].view(spec.dtype).view(spec.shape)


def _resolve_model_parameter_owner(
        model: nn.Module,
        name: str,
) -> tuple[nn.Module, str, nn.Parameter]:
    # module 从根模型开始逐级定位参数所属子模块。
    module = model
    # 带点号的参数名需要先拆出 module path。
    if "." in name:
        # module_path 是子模块路径，parameter_name 是最终参数名。
        module_path, parameter_name = name.rsplit(".", 1)
        # 逐级 getattr 找到目标子模块。
        for part in module_path.split("."):
            # module 更新为下一层子模块。
            module = getattr(module, part)
    # 顶层参数没有 module path。
    else:
        # parameter_name 直接使用 name。
        parameter_name = name
    # parameter_name 必须是目标 module 的直接参数。
    if parameter_name not in module._parameters:
        # 不允许替换 buffer 或间接属性。
        raise KeyError(f"{name} is not a direct parameter of {module.__class__.__name__}")
    # existing 是旧 nn.Parameter 或 None。
    existing = module._parameters[parameter_name]
    if existing is None:
        raise KeyError(f"{name} is registered as an empty parameter")

    # 返回参数归属模块和当前 Parameter；调用方在全部参数验证成功后统一替换。
    return module, parameter_name, existing
