from __future__ import annotations

import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from queue import Empty, Queue
from types import MappingProxyType

import torch
from torch import nn

from guipilot.training.parameter_store import (
    CpuMasterParameterStore,
    ParameterBucketTensorSpec,
)


class ParameterStagingBackpressure(RuntimeError):
    """Retry after a required parameter home or staging DMA becomes reusable."""


class LayerSlotStatus(str, Enum):
    """参数 Bucket Slot 在一次装载与复用周期内的状态。"""

    # EMPTY 表示参数 slot 从未装载或已经完全空闲。
    EMPTY = "empty"

    # H2D_PENDING 表示 CPU 参数正在向 GPU slot 传输。
    H2D_PENDING = "h2d_pending"

    # READY 表示 H2D 已提交且 ReadyEvent 已建立；计算 Stream 等待该事件后才能读取 Slot。
    READY = "ready"

    # REUSABLE 表示该 slot 可重新用于下一层 H2D。
    REUSABLE = "reusable"


@dataclass(frozen=True, slots=True)
class LayerParameterSlot:
    """单个参数 Slot 的不可变状态快照。"""

    # slot_id 是参数传输 ring 中的槽位编号。
    slot_id: int

    # bucket_index 是当前绑定的连续参数 bucket；空闲时为 None。
    bucket_index: int | None

    # status 是该 slot 在 H2D、ready 和复用生命周期中的状态。
    status: LayerSlotStatus


@dataclass(frozen=True, slots=True)
class StagedTensorSpec:
    """一个参数在扁平 Bucket Storage 中的视图规格。"""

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
    """一次 Bucket 装载提交后交给计算调度器的结果。"""

    # slot_id 是本次 H2D 占用的参数 Ring 槽位。
    slot_id: int

    # bucket_index 是该槽位当前绑定的 CPU 参数 Bucket。
    bucket_index: int

    # specs 描述各参数在 Slot Storage 中的 View 布局。
    specs: tuple[StagedTensorSpec, ...]

    # bytes_used 是该 Bucket 实际占用的 Slot 字节数。
    bytes_used: int

    # ready_event 是 H2D 完成事件。
    ready_event: ReadyEvent


class CpuReadyEvent:
    """把已经完成的 CPU 同步复制包装成 ReadyEvent。"""

    def __init__(self) -> None:
        # CPU 路径使用 threading.Event 统一 ReadyEvent 接口。
        self._event = threading.Event()

        # CPU 同步 copy 在返回前已经完成，因此事件直接置位。
        self._event.set()

    def wait(self) -> None:
        # 等待 CPU 事件；通常立即返回。
        self._event.wait()


class CudaReadyEvent:
    """封装 CUDA Event，并同时支持主线程同步和 Stream 间依赖。"""

    def __init__(self, event: torch.cuda.Event) -> None:
        # event 是 CUDA stream 上记录的完成事件。
        self._event = event

    def wait(self) -> None:
        # synchronize 等待对应 CUDA stream 上此前的异步 copy 完成。
        self._event.synchronize()

    def wait_on_stream(self, stream: torch.cuda.Stream) -> None:
        # 只把依赖插入计算 stream，不阻塞 Python 主线程，后续 kernel 会在 H2D 完成后自动执行。
        stream.wait_event(self._event)

    def is_complete(self) -> bool:
        # query 只读取 Event 状态，不同步 CUDA Stream 或阻塞 Python 主线程。
        return bool(self._event.query())


# ReadyEvent 是传输结果实际可能持有的两种完成事件。
ReadyEvent = CpuReadyEvent | CudaReadyEvent


class LayerParameterSlotPool:
    """连续参数 bucket 的 H2D、ready 和复用有界 slot 状态机。"""

    def __init__(self, bucket_slot_count: int) -> None:
        # ------------------------------- 校验 Slot 容量 -------------------------------

        # bucket_slot_count 是 GPU 参数 bucket slot ring 容量，单位为 slot。
        if isinstance(bucket_slot_count, bool) or not isinstance(bucket_slot_count, int) or bucket_slot_count < 1:
            # 至少需要一个 bucket slot。
            raise ValueError("bucket_slot_count must be positive")

        # ------------------------------- 初始化 Slot 状态 -------------------------------

        # 保存 bucket slot 容量。
        self.bucket_slot_count = int(bucket_slot_count)

        # _slots 保存每个 slot 的当前状态。
        self._slots: dict[int, LayerParameterSlot] = {
            slot_id: LayerParameterSlot(
                slot_id=slot_id,
                bucket_index=None,
                status=LayerSlotStatus.EMPTY,
            )
            for slot_id in range(self.bucket_slot_count)
        }

        # Home acquisition must remove one specific free slot atomically.
        self._empty_slots: deque[int] = deque(range(self.bucket_slot_count))

        # _lock 保护 _slots 状态转换。
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    @property
    def free_slots(self) -> int:
        # 返回当前可 acquire 的 slot 数。
        with self._lock:
            return len(self._empty_slots)

    def acquire_for_h2d(
            self,
            *,
            bucket_index: int,
            block: bool = True,
            slot_id: int | None = None,
    ) -> LayerParameterSlot:
        # ------------------------------- 取得空闲 Slot -------------------------------

        if slot_id is not None and (
                isinstance(slot_id, bool) or not isinstance(slot_id, int)
                or not 0 <= slot_id < self.bucket_slot_count
        ):
            raise ValueError("parameter home slot is outside the pool")

        # ------------------------------- 提交 H2D_PENDING 状态 -------------------------------

        # 状态检查和写入需要持锁。
        with self._condition:
            if slot_id is not None:
                # Never borrow a different home or wait while its current
                # owner may need this same scheduler thread to finish.
                if slot_id not in self._empty_slots:
                    raise ParameterStagingBackpressure(
                        f"Parameter home slot {slot_id} is busy for bucket {bucket_index}"
                    )
                self._empty_slots.remove(slot_id)
            else:
                while not self._empty_slots:
                    if not block:
                        raise RuntimeError("No reusable parameter bucket slots available")
                    self._condition.wait()
                slot_id = self._empty_slots.popleft()
            # current 是该 slot 的当前状态。
            current = self._slots[slot_id]

            # 只有 EMPTY/REUSABLE 可重新用于 H2D。
            if current.status not in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE):
                # 状态不符时归还队列，避免吞掉 slot。
                self._empty_slots.append(slot_id)
                self._condition.notify_all()

                # 抛出非法复用错误。
                raise RuntimeError(
                    f"Slot {slot_id} is not reusable: {current.status.value}"
                )

            # 标记该 slot 正在接收指定连续参数 bucket。
            slot = LayerParameterSlot(
                slot_id=slot_id,
                bucket_index=int(bucket_index),
                status=LayerSlotStatus.H2D_PENDING,
            )

            # 写入状态表。
            self._slots[slot_id] = slot

            # 返回 caller-owned slot。
            return slot

    def mark_ready(self, slot_id: int) -> LayerParameterSlot:
        # ------------------------------- 提交 READY 状态 -------------------------------

        # H2D 和 ReadyEvent 提交后，只允许把 Slot 从 H2D_PENDING 转为 READY。
        with self._condition:
            # current 是指定 Slot 当前的状态快照。
            current = self._slots[slot_id]

            # 非 H2D_PENDING 状态说明调用顺序或 Slot 所有权已经错位。
            if current.status != LayerSlotStatus.H2D_PENDING:
                # READY 只能由一次有效的 H2D_PENDING 状态产生。
                raise RuntimeError(
                    f"Invalid bucket slot transition: {current.status.value} -> {LayerSlotStatus.READY.value}"
                )

            # 新状态保留原 Bucket 归属，只把状态推进到 READY。
            slot = LayerParameterSlot(
                slot_id=slot_id,
                bucket_index=current.bucket_index,
                status=LayerSlotStatus.READY,
            )

            # 用不可变快照替换状态表中的旧对象。
            self._slots[slot_id] = slot

            # 返回可绑定模型的 Slot 状态；计算前仍必须等待对应 ReadyEvent。
            return slot

    def release(
            self, slot_id: int, *, allow_h2d_pending: bool = False
    ) -> LayerParameterSlot:
        """将调用方持有的参数 slot 归还到可复用队列。"""

        # ------------------------------- 校验并提交 REUSABLE 状态 -------------------------------

        # 修改 slot 状态需要持锁。
        with self._lock:
            # current 是当前 slot 状态。
            current = self._slots[slot_id]

            # EMPTY slot 不能释放。
            if current.status == LayerSlotStatus.EMPTY:
                # 说明调用方重复释放或 slot_id 错误。
                raise RuntimeError(
                    f"Cannot release empty parameter bucket slot {slot_id}"
                )

            # 默认不允许释放仍在 H2D 的 slot。
            if current.status == LayerSlotStatus.H2D_PENDING and not allow_h2d_pending:
                # H2D 未完成就释放会导致后续 slot 数据不可信。
                raise RuntimeError(
                    f"Cannot release H2D-pending parameter bucket slot {slot_id}"
                )

            # 已经 REUSABLE 时直接返回，避免重复入队。
            if current.status == LayerSlotStatus.REUSABLE:
                # 不再次 put，防止队列出现重复 slot_id。
                return current

            # 将 slot 标记为 REUSABLE，并清空 bucket 归属。
            slot = LayerParameterSlot(
                slot_id=slot_id,
                bucket_index=None,
                status=LayerSlotStatus.REUSABLE,
            )

            # 写入状态表。
            self._slots[slot_id] = slot
            self._empty_slots.append(slot_id)
            self._condition.notify_all()

        # 返回新状态。
        return slot

    def slot(self, slot_id: int) -> LayerParameterSlot:
        # 读取 slot 状态需要持锁。
        with self._lock:
            # 返回当前 LayerParameterSlot。
            return self._slots[slot_id]


class PinnedTensorStagingBuffer:
    """固定大小 CPU uint8 staging ring，按连续参数 bucket slot 切片后执行 H2D。"""

    def __init__(self, capacity_bytes: int) -> None:
        # ------------------------------- 校验分配条件 -------------------------------

        # capacity_bytes 是 staging buffer 总字节容量。
        if capacity_bytes <= 0:
            # 非正容量无法分配 storage。
            raise ValueError("capacity_bytes must be positive")

        # 该类只服务生产 CUDA H2D staging；没有 CUDA 时不能创建伪 pageable buffer。
        if not torch.cuda.is_available():
            # pinned memory 主要服务 CUDA H2D。
            raise RuntimeError("Pinned staging buffer requires CUDA-enabled torch")

        # ------------------------------- 分配 Pinned Storage -------------------------------

        # 保存容量。
        self.capacity_bytes = int(capacity_bytes)

        # storage 是扁平 CPU uint8 buffer，形状 [capacity_bytes]。
        self.storage = torch.empty(
            self.capacity_bytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

        # 生产 H2D staging 必须实际分配为 pinned storage。
        if not self.storage.is_pinned():
            # pinned 分配失败时必须暴露，不允许 silently fallback。
            raise RuntimeError("Staging buffer allocation is not pinned")


class LayerParameterTransferPool:
    """预分配参数 bucket 传输 slot；每个 slot 持有目标设备上的扁平 uint8 参数区。"""

    def __init__(
            self,
            model: nn.Module,
            *,
            bucket_slot_count: int,
            max_bucket_bytes: int | None = None,
            slot_capacities_bytes: Sequence[int] | None = None,
            bucket_home_slots: Mapping[int, int] | None = None,
            device: torch.device | str = "cuda",
            defer_storage: bool = False,
    ) -> None:
        # ------------------------------- 校验 Slot 几何与目标设备 -------------------------------

        # pool 使用两个容量相同、但编号独立分配的 ring：
        # CPU pinned staging  [slot 0 | slot 1 | ... | slot N-1]
        # GPU parameter ring  [slot 0 | slot 1 | ... | slot N-1]
        # 两侧 slot 数量和单槽字节宽度一致；一次传输可占用不同编号的 CPU/GPU Slot。

        # max_bucket_bytes 是单个参数 bucket slot 的最大字节容量。
        if max_bucket_bytes is not None and (
                isinstance(max_bucket_bytes, bool)
                or not isinstance(max_bucket_bytes, int) or max_bucket_bytes <= 0
        ):
            # 非正容量无法分配 slot storage。
            raise ValueError("max_bucket_bytes must be positive")

        # bucket_slot_count 是 GPU 参数 Slot Ring 的固定槽位数。
        if isinstance(bucket_slot_count, bool) or not isinstance(bucket_slot_count, int) or bucket_slot_count <= 0:
            # 空 Ring 无法承载任何参数 Bucket。
            raise ValueError("bucket_slot_count must be positive")

        if slot_capacities_bytes is None:
            if max_bucket_bytes is None:
                raise ValueError("max_bucket_bytes or slot_capacities_bytes is required")
            capacities = (max_bucket_bytes,) * bucket_slot_count
        else:
            capacities = tuple(slot_capacities_bytes)
            if len(capacities) != bucket_slot_count or any(
                    isinstance(value, bool) or not isinstance(value, int) or value <= 0
                    for value in capacities
            ):
                raise ValueError("slot_capacities_bytes must contain one positive integer per slot")
            if max_bucket_bytes is not None and max_bucket_bytes != max(capacities):
                raise ValueError("max_bucket_bytes must equal the largest explicit slot capacity")
        homes = None if bucket_home_slots is None else dict(bucket_home_slots)
        if homes is not None and any(
                isinstance(bucket, bool) or not isinstance(bucket, int) or bucket < 0
                or isinstance(home, bool) or not isinstance(home, int)
                or not 0 <= home < bucket_slot_count
                for bucket, home in homes.items()
        ):
            raise ValueError("bucket_home_slots must map nonnegative buckets to valid slot IDs")
        self.slot_capacities_bytes = capacities
        self.bucket_home_slots = None if homes is None else MappingProxyType(homes)
        self._variable_slot_capacities = slot_capacities_bytes is not None
        self._staging_offsets = tuple(sum(capacities[:index]) for index in range(bucket_slot_count))

        # 保存被替换参数 view 的模型对象。
        self.model = model

        # device 是参数 slot storage 的目标设备，生产通常是 cuda。
        self.device = torch.device(device)

        # CUDA slot 要求 CUDA 可用。
        if self.device.type == "cuda" and not torch.cuda.is_available():
            # 不 fallback 到 CPU 参数 slot。
            raise RuntimeError("CUDA layer transfer pool requires CUDA-enabled torch")

        # ------------------------------- 初始化 Bucket Slot 调度状态 -------------------------------

        # 保存单 bucket slot 字节容量。
        # Kept as a compatibility summary, not a per-slot allocation request.
        self.max_bucket_bytes = max(capacities)

        # slot_pool 管理参数 bucket slot 生命周期。
        # 生命周期状态覆盖 EMPTY、H2D_PENDING、READY 和 REUSABLE，避免在途或在用 Slot 被提前覆盖。
        self.slot_pool = LayerParameterSlotPool(bucket_slot_count)

        # h2d_stream 在第一次 CUDA H2D 时创建，并由整个 pool 生命周期复用。
        # 延迟创建避免 CPU 测试路径或尚未发生传输时提前初始化 CUDA stream。
        self.h2d_stream: torch.cuda.Stream | None = None

        # bucket_slot_count 是统一 slot 数：GPU resident slot 与 CPU H2D staging slot 固定 1:1。
        self.bucket_slot_count = int(bucket_slot_count)

        # ------------------------------- 分配 CPU Pinned Staging Ring -------------------------------

        # CUDA 路径固定创建与 GPU bucket slot 1:1 的 CPU pinned staging ring。
        # Staging is one CPU allocation; prefix-sum offsets reserve exactly
        # each GPU home's capacity, not R times the largest layer's size.
        self.staging_buffer: PinnedTensorStagingBuffer | None = (
            PinnedTensorStagingBuffer(
                sum(self.slot_capacities_bytes),
            )
            if self.device.type == "cuda"
            else None
        )

        # CUDA H2D staging buffer 必须是 pinned。
        if (
                self.device.type == "cuda"
                and self.staging_buffer is not None
                and not self.staging_buffer.storage.is_pinned()
        ):
            # pageable staging 无法保证异步 H2D。
            raise RuntimeError("CUDA H2D staging buffer must be pinned")

        # ------------------------------- 初始化 Staging Slot 并发状态 -------------------------------

        # _empty_staging_slots 是可用 staging 槽队列。
        # Queue 同时提供线程安全和容量约束；异步 H2D 完成前对应 slot 不会重新入队。
        self._empty_staging_slots: Queue[int] | None = None

        # 有 staging_buffer 时初始化 staging ring。
        if self.staging_buffer is not None:
            # 创建 staging slot 队列。
            self._empty_staging_slots = Queue(maxsize=self.bucket_slot_count)

            # 初始化所有 staging slot 为空。
            for staging_slot_id in range(self.bucket_slot_count):
                # 放入可用队列。
                self._empty_staging_slots.put(staging_slot_id)
        # Variable-size staging is tied to the GPU home of the same size.
        # Its leases remain busy until DMA completion, independently of the
        # parameter lease's lifetime. No larger/smaller staging slot is borrowed.
        self._fixed_staging_slot_pool = (
            LayerParameterSlotPool(bucket_slot_count)
            if self._variable_slot_capacities else None
        )

        # _active_staging_transfers 按提交顺序保存仍被异步 H2D Event 占用的 Staging Slot。
        # value 保留 Event 引用，使后续 acquire 可以先非阻塞回收已完成 Slot；只有 Ring 用尽时才等待最早 Event。
        self._active_staging_transfers: dict[
            tuple[int, int, int],
            CudaReadyEvent,
        ] = {}

        # _staging_lock 保护 active staging 集合。
        # 传输提交、计算前查询回收和 Ring 满载等待可能来自不同调度线程。
        self._staging_lock = threading.Lock()

        # ------------------------------- 初始化 GPU Slot 复用同步 -------------------------------

        # _slot_reuse_events 记录参数 slot 复用前需要等待的事件。
        # forward/backward kernel 仍引用旧参数 view 时，下一次 H2D 必须先等待对应 ReadyEvent。
        self._slot_reuse_events: dict[int, ReadyEvent] = {}

        # _slot_reuse_lock 保护 reuse event 表。
        # 参数调度线程和计算完成回调都可能更新该表。
        self._slot_reuse_lock = threading.Lock()
        # A failed synchronization leaves DMA ownership unknown. Such a home
        # cannot be released/reloaded by normal manager cleanup; only a later
        # successful close synchronization can retire it.
        self._quarantined_parameter_slots: set[int] = set()

        # ------------------------------- 分配固定 GPU Parameter Slot Ring -------------------------------

        # 每个 Slot 在 Runtime 构造期独立分配一次，后续 Bucket 轮转只覆盖已有 Storage。
        # Slot 不能是同一 Base Tensor 的切片，否则覆盖空闲 Slot 会提升其他活跃参数的 autograd 版本号。
        self._slot_storage: tuple[torch.Tensor, ...] = () if defer_storage else tuple(
            torch.empty(
                capacity,
                dtype=torch.uint8,
                device=self.device,
            )
            for capacity in self.slot_capacities_bytes
        )

        # ------------------------------- 初始化 Slot 元数据与关闭状态 -------------------------------

        # _slot_specs 记录每个已加载 slot 内参数 view 的规格。
        # bind/evict 使用这里保存的 offset、shape 和 dtype 从 flat uint8 slot 重建模型 Parameter view。
        self._slot_specs: dict[int, tuple[StagedTensorSpec, ...]] = {}

        # _closed 保证 transfer pool 的显存和 pinned storage 只释放一次。
        # close() 和异常清理路径可能重复进入，因此必须使用幂等标记。
        self._closed = False

    @property
    def free_parameter_slots(self) -> int:
        # 返回可用于新 H2D 的参数 slot 数。
        return self.slot_pool.free_slots

    def bind_workspace(self, slots):
        """Bind the already sized, idle layer homes exactly once at startup."""
        slots = tuple(slots)
        if (self._closed or self._slot_storage or self.free_parameter_slots != self.bucket_slot_count
                or tuple(slot.numel() for slot in slots) != self.slot_capacities_bytes
                or any(slot.dtype != torch.uint8 or not slot.is_contiguous()
                       or slot.device.type != self.device.type
                       or (self.device.index is not None and slot.device != self.device) for slot in slots)):
            raise RuntimeError("invalid deferred layer workspace")
        self._slot_storage = slots

    def home_slot_for_bucket(self, bucket_index: int) -> int | None:
        if self.bucket_home_slots is None:
            return None
        try:
            return self.bucket_home_slots[bucket_index]
        except KeyError as exc:
            raise ValueError(f"No parameter home configured for bucket {bucket_index}") from exc

    def is_bucket_home_available(self, bucket_index: int) -> bool:
        home = self.home_slot_for_bucket(bucket_index)
        if home is None:
            return self.free_parameter_slots > 0
        return self.slot_pool.slot(home).status in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE)

    def load_bucket(
            self,
            parameter_store: CpuMasterParameterStore,
            *,
            bucket_index: int,
            block: bool = True,
    ) -> LayerParameterTransferResult:
        # ------------------------------- 解析 Bucket 布局 -------------------------------

        # bucket_specs 直接复用 CPU master bucket 的 offset，保证 CPU/GPU View 布局一致。
        bucket_specs = parameter_store.bucket_tensor_specs(bucket_index)

        # bucket 必须至少包含一个可见参数。
        if not bucket_specs:
            # 空 bucket 不应该进入 H2D 调度链。
            raise ValueError(f"No parameter names found for bucket {bucket_index}")

        # staged specs 是 GPU slot 内 view 元数据。
        specs = tuple(_bucket_tensor_spec_to_staged_spec(spec) for spec in bucket_specs)

        # bytes_used 是整段 bucket storage 要搬运的字节数。
        bytes_used = max(
            (spec.offset_bytes + spec.num_bytes for spec in specs), default=0
        )

        home = self.home_slot_for_bucket(bucket_index)
        if self._variable_slot_capacities and home is None:
            raise ValueError("Variable-capacity parameter slots require a bucket home mapping")
        capacity = self.max_bucket_bytes if home is None else self.slot_capacities_bytes[home]
        # Validate against this bucket's home, never the largest other slot.
        if bytes_used > capacity:
            # 这说明 resident 参数预算推导出的 bucket slot 太小。
            raise RuntimeError(
                "Parameter bucket slot capacity exceeded: "
                f"bucket={bucket_index} needed={bytes_used} capacity={capacity}"
            )

        # ------------------------------- 取得 Parameter Slot -------------------------------

        # acquire 一个参数 bucket slot，并标记为 H2D_PENDING。
        slot = self.slot_pool.acquire_for_h2d(
            bucket_index=bucket_index,
            block=block,
            slot_id=home,
        )

        # ready_event 在 Copy 成功提交后保存完成事件；此前保持 None。
        ready_event: ReadyEvent | None = None

        # staging_slot_id 记录 Pageable CPU Bucket 临时占用的 Pinned Slot。
        staging_slot_id: int | None = None

        # ------------------------------- 传输并绑定模型参数 -------------------------------

        # 该 try 覆盖复用等待、H2D、状态提交和模型绑定，任一步失败都统一回收 Slot。
        try:
            # 复用 slot 前等待上一次 kernel/reuse event 完成；等待失败也必须归还参数 slot。
            self._wait_slot_reuse_event(slot.slot_id)

            # storage 是目标设备上的 flat uint8 bucket slot。
            storage = self._slot_storage[slot.slot_id]

            # 从 CPU 连续 bucket storage 到 GPU slot 进行整段 H2D。
            ready_event, staging_slot_id = (
                self._copy_bucket_storage_to_slot(
                    slot.slot_id,
                    storage,
                    parameter_store.bucket_storage(bucket_index),
                    bytes_used=bytes_used,
                    block=block,
                )
            )

            # H2D 和 ReadyEvent 成功提交后，把 Slot 状态推进到 READY。
            ready_slot = self.slot_pool.mark_ready(slot.slot_id)

            # 记录 bucket slot 内参数布局。
            self._slot_specs[slot.slot_id] = specs

            # 生产路径立即把模型参数绑定到 GPU bucket slot view。
            self.bind_slot_to_model(ready_slot.slot_id)

            # ------------------------------- 发布传输结果 -------------------------------

            # 返回值只发布计算调度需要的槽位身份、布局、字节数和完成事件。
            return LayerParameterTransferResult(
                # slot_id 是当前 Bucket 占用的 GPU/CPU Parameter Slot 编号。
                slot_id=ready_slot.slot_id,
                # bucket_index 标识该 Slot 当前承载的源参数 Bucket。
                bucket_index=bucket_index,
                # specs 用于把扁平 Slot Storage 解释为各个参数 View。
                specs=specs,
                # bytes_used 是该 Bucket 实际覆盖的 Slot 字节前缀长度。
                bytes_used=bytes_used,
                # ready_event 表示本次异步 H2D 的完成边界；CPU 路径是已置位事件。
                ready_event=ready_event,
            )
        except BaseException as primary_error:
            # ------------------------------- 原子清理失败传输 -------------------------------

            # 等待可能已提交的 H2D；失败时保留原始传输/绑定异常，并禁止把状态不明的 slot 重新投入使用。
            transfer_quiesced = False

            try:
                # 停稳在途 Copy，并归还可能已经登记的 Pinned Staging Slot。
                self._abort_failed_transfer(slot.slot_id, ready_event, staging_slot_id)

                # 只有清理成功后，Parameter Slot 才能确认可以归还。
                transfer_quiesced = True
            except BaseException as cleanup_error:
                # 清理错误作为附加诊断挂到原始异常，不能覆盖真正失败原因。
                primary_error.add_note(
                    f"failed transfer cleanup also failed: {cleanup_error}"
                )

            # 无论绑定完成到哪一步，都先移除该 Slot 的布局元数据。
            self._slot_specs.pop(slot.slot_id, None)

            # 传输已经停稳时，允许把仍标记 H2D_PENDING 的 Slot 一并归还。
            slot_recovered = False
            if transfer_quiesced:
                try:
                    self.release_loaded_slot(slot.slot_id, allow_h2d_pending=True)
                    slot_recovered = True
                except BaseException as cleanup_error:
                    # Slot 释放失败同样附加到原始异常。
                    primary_error.add_note(
                        f"parameter slot release also failed: {cleanup_error}"
                    )

            # 可延后的背压必须保证尚未提交的 GPU Slot 已完整归还；清理失败是
            # 真正的状态机错误，不能仍以“稍后重试”交给上层吞掉。
            if isinstance(primary_error, ParameterStagingBackpressure) and not slot_recovered:
                raise RuntimeError("Failed to recover parameter slot after staging backpressure") from primary_error

            # 继续抛出最初的传输或模型绑定异常。
            raise

    def bind_slot_to_model(self, slot_id: int) -> None:
        # ------------------------------- 准备全部 Parameter Replacement -------------------------------

        # specs 是该 bucket slot 内参数布局。
        specs = self._slot_specs[slot_id]

        # storage 是该 bucket slot 的目标设备 flat uint8 参数区。
        storage = self._slot_storage[slot_id]

        # replacements 先完成全部路径解析、view 校验和 Parameter 构造；任一项失败时模型保持原状。
        replacements: list[tuple[nn.Module, str, nn.Parameter]] = []

        # 逐个参数构造候选 View，但暂不修改模型注册表。
        for spec in specs:
            # _storage_view 返回按 dtype/shape 解释的参数 view。
            view = _storage_view(storage, spec)

            # owner/parameter_name 定位 Parameter 注册位置，existing 提供原 requires_grad。
            owner, parameter_name, existing = _resolve_model_parameter_owner(
                self.model,
                spec.name,
            )

            # 新 Parameter 继承旧参数 requires_grad，并继续共享 bucket slot storage。
            replacement = nn.Parameter(view, requires_grad=bool(existing.requires_grad))

            # 保存候选替换，等全部参数验证成功后一次提交。
            replacements.append((owner, parameter_name, replacement))

        # ------------------------------- 原子提交 Parameter Replacement -------------------------------

        # 全部 replacement 都准备完成后再提交，避免半绑定模型引用随后被回收的 slot。
        for owner, parameter_name, replacement in replacements:
            # 直接更新 _parameters，保留原模块参数名及 PyTorch 注册语义。
            owner._parameters[parameter_name] = replacement

    def wait_ready(self, result: LayerParameterTransferResult) -> None:
        # ------------------------------- CUDA Stream 依赖路径 -------------------------------

        # Direct Pinned 和 Staging H2D 都只需让当前计算 Stream 等待 Copy Event。
        # Staging Slot 的 CPU 生命周期由后续非阻塞回收处理，不应迫使训练主线程在这里同步。
        if (
                self.device.type == "cuda"
                and isinstance(result.ready_event, CudaReadyEvent)
        ):
            # 当前计算 Stream 后续读取 Parameter View 前会先等待 H2D Event。
            result.ready_event.wait_on_stream(torch.cuda.current_stream(self.device))

            # 顺便归还此前已经完成的 Staging Slot；query 不会同步设备。
            self._reclaim_completed_staging_slots()

            # Stream 依赖已经建立，Python 线程可以立即继续提交后续工作。
            return

        # ------------------------------- CPU 同步路径 -------------------------------

        # CPU Copy 在 load_bucket 返回前已经完成，统一事件通常会立即返回。
        result.ready_event.wait()

    def release_loaded_slot(
            self,
            slot_id: int,
            *,
            allow_h2d_pending: bool = False,
            reuse_ready_event: ReadyEvent | None = None,
    ) -> LayerParameterSlot:
        # ------------------------------- 清除 Slot 布局绑定 -------------------------------

        with self._slot_reuse_lock:
            if slot_id in self._quarantined_parameter_slots:
                raise RuntimeError(
                    f"Parameter home slot {slot_id} is quarantined until close synchronizes H2D"
                )

        # 删除该 bucket slot 的参数布局记录。
        self._slot_specs.pop(slot_id, None)

        # ------------------------------- 登记计算侧复用依赖 -------------------------------

        # 如果释放后还需要等待某个事件才能复用，则记录 reuse event。
        if reuse_ready_event is not None:
            # 写入 reuse event 表需要持锁。
            with self._slot_reuse_lock:
                # 下一次 acquire 同一 bucket slot 时会等待该事件。
                self._slot_reuse_events[slot_id] = reuse_ready_event

        # ------------------------------- 归还 Parameter Slot -------------------------------

        # 通过 slot_pool 释放状态并入队。
        return self.slot_pool.release(
            slot_id,
            allow_h2d_pending=allow_h2d_pending,
        )

    def _wait_slot_reuse_event(self, slot_id: int) -> None:
        # ------------------------------- 取得并消费复用依赖 -------------------------------

        # 取出该 slot 上一次释放时登记的 reuse event。
        with self._slot_reuse_lock:
            # pop 保证只等待一次。
            event = self._slot_reuse_events.pop(slot_id, None)

        # 没有复用依赖时可立即向该 slot 提交下一次传输。
        if event is None:
            return

        # ------------------------------- 等待旧计算停止读取 Slot -------------------------------

        try:
            # CUDA 计算 event 由 H2D stream 异步等待，避免 Python 主线程在每次 slot 轮转时同步阻塞。
            if self.device.type == "cuda" and isinstance(event, CudaReadyEvent):
                # 后续覆盖同一 Slot 的 H2D 会排在该计算 Event 之后。
                event.wait_on_stream(self.h2d_transfer_stream())

                # 依赖已进入 H2D Stream，无需同步阻塞主线程。
                return

            # CPU event 或非 CUDA 验证路径继续同步等待。
            event.wait()
        except BaseException:
            # ------------------------------- 恢复失败依赖 -------------------------------

            # 等待失败时依赖尚未被证明完成；放回原事件，禁止后续重试绕过仍在使用该 slot 的计算。
            with self._slot_reuse_lock:
                # setdefault 避免覆盖并发路径可能登记的新一代事件。
                self._slot_reuse_events.setdefault(slot_id, event)

            # 保留原始等待异常。
            raise

    def h2d_transfer_stream(self) -> torch.cuda.Stream:
        # ------------------------------- 校验设备类型 -------------------------------

        # 非 CUDA pool 不应请求 H2D stream。
        if self.device.type != "cuda":
            raise RuntimeError(
                "H2D transfer stream is only available for CUDA parameter pools"
            )

        # ------------------------------- 延迟创建并复用 Stream -------------------------------

        # stream 在第一次传输或复用依赖出现时延迟创建，随后贯穿整个 pool 生命周期。
        stream = self.h2d_stream

        if stream is None:
            # Stream 绑定到 Parameter Slot 所在 CUDA Device。
            stream = torch.cuda.Stream(device=self.device)

            # 保存唯一 H2D Stream，后续 Copy 与复用等待共享同一时间线。
            self.h2d_stream = stream

        # 返回已存在或刚创建的 H2D Stream。
        return stream

    def _copy_bucket_storage_to_slot(
            self,
            slot_id: int,
            storage: torch.Tensor,
            source_storage: torch.Tensor,
            *,
            bytes_used: int,
            block: bool,
    ) -> tuple[ReadyEvent, int | None]:
        # ------------------------------- 校验并切出有效字节区间 -------------------------------

        # source_storage 必须是 CPU uint8 bucket storage。
        if source_storage.device.type != "cpu":
            # CPU master bucket 不能来自 GPU。
            raise RuntimeError("Parameter bucket source storage must be on CPU")
        if bytes_used < 0 or bytes_used > storage.numel() or bytes_used > source_storage.numel():
            raise RuntimeError("Parameter bucket exceeds source or destination storage capacity")

        # 只搬运有效字节前缀。
        source_slice = source_storage[:bytes_used]

        # 目标 Slot 同样只覆盖本 Bucket 实际使用的字节。
        target_slice = storage[:bytes_used]

        # ------------------------------- 选择 Direct 或 Staging 路径 -------------------------------

        # CUDA 下 pageable source 必须先进入 pinned staging slot；已 pinned source 直接 H2D。
        needs_staging = self.device.type == "cuda" and not source_storage.is_pinned()

        # staging_buffer 保存局部稳定引用，同时让类型检查明确后续非空条件。
        staging_buffer = self.staging_buffer

        # 需要中转却没有 Pinned Ring，说明 Pool 已关闭或初始化状态损坏。
        if needs_staging and staging_buffer is None:
            raise RuntimeError("H2D staging buffer is not configured")

        # Pageable 源取得一个 Pinned Staging Slot；Direct 路径保持 None。
        staging_slot_id: int | None = (
            self._acquire_staging_slot(
                block=block,
                slot_id=(slot_id if self._variable_slot_capacities else None),
            ) if needs_staging else None
        )

        # ------------------------------- CUDA 异步传输路径 -------------------------------

        # CUDA 目标使用专用 H2D Stream，并用 Event 表达完成边界。
        if self.device.type == "cuda":
            # 所有 slot 复用依赖和 H2D copy 使用同一 stream，保证等待与覆盖严格有序。
            stream = self.h2d_transfer_stream()

            try:
                # H2D copy 入专用 stream。
                with torch.cuda.stream(stream):
                    # 直接从 pinned CPU bucket H2D。
                    if staging_slot_id is None:
                        # non_blocking=True 让 Copy 与主计算 Stream 并行。
                        target_slice.copy_(source_slice, non_blocking=True)

                    else:
                        # 先同步写入 pinned staging，再异步 H2D。
                        if staging_buffer is None:
                            # 该分支理论上已由 needs_staging 校验保证，保留防御性错误。
                            raise RuntimeError("H2D staging buffer is not configured")

                        # staging_offset 是当前 Staging Slot 在连续 Pinned Ring 中的起始字节。
                        staging_offset = self._staging_offsets[staging_slot_id]

                        # staging_end 是本 Bucket 实际使用区间的右开边界。
                        staging_end = staging_offset + bytes_used

                        # 当前 Bucket 的有效字节区间不能越过整个 Pinned Ring。
                        if (
                                bytes_used > self.slot_capacities_bytes[staging_slot_id]
                                or staging_end > staging_buffer.capacity_bytes
                        ):
                            # staging ring 容量不足。
                            raise RuntimeError(
                                "Parameter bucket exceeds H2D staging slot capacity: "
                                f"needed={bytes_used} capacity={self.slot_capacities_bytes[staging_slot_id]}"
                            )

                        # staging_slice 是当前 Slot 对应的连续 Pinned CPU 字节 View。
                        staging_slice = staging_buffer.storage[
                            staging_offset:staging_end
                        ]

                        # Pageable CPU Bucket 先同步复制到 Pinned Storage，返回后 DMA 源内容保持稳定。
                        staging_slice.copy_(source_slice)

                        # 从 Pinned Staging View 异步复制到目标 Parameter Slot。
                        target_slice.copy_(staging_slice, non_blocking=True)

                    # event 记录整段 bucket H2D 完成。
                    event = torch.cuda.Event()

                    # Event 位于本次 Copy 之后，等待它即可确认目标 Slot 数据可读。
                    event.record(stream)

                # 用统一 ReadyEvent 接口包装 CUDA Event。
                ready_event = CudaReadyEvent(event)

                if staging_slot_id is not None:
                    # staging slot 需要等待 H2D 完成后释放。
                    self._register_staging_slot(slot_id, staging_slot_id, ready_event)

                # 返回完成事件和内部 Staging Slot 标识；后者只用于异常回滚。
                return ready_event, staging_slot_id
            except BaseException as primary_error:
                # ------------------------------- 清理 CUDA 提交失败 -------------------------------

                # copy 后续步骤失败时先等待已提交 H2D；同步失败意味着 DMA 状态未知，不能归还 staging slot。
                stream_quiesced = False

                try:
                    # 同步整个专用 H2D Stream，确认不再读取本次 Staging Slot。
                    stream.synchronize()

                    # 只有同步成功才能安全归还 Staging Slot。
                    stream_quiesced = True
                except BaseException as cleanup_error:
                    with self._slot_reuse_lock:
                        self._quarantined_parameter_slots.add(slot_id)
                    # 同步失败作为附加诊断，不覆盖最初的 Copy 错误。
                    primary_error.add_note(
                        f"H2D stream cleanup also failed: {cleanup_error}"
                    )

                # 只有确认 H2D 已停止读取后，staging slot 才能安全复用。
                if stream_quiesced and staging_slot_id is not None:
                    try:
                        # 此时结果尚未发布，直接归还局部取得的 Staging Slot。
                        self._release_staging_slot(staging_slot_id)
                    except BaseException as cleanup_error:
                        # Staging 释放失败同样附加到原始异常。
                        primary_error.add_note(
                            f"H2D staging slot release also failed: {cleanup_error}"
                        )

                # 保留最初的传输异常。
                raise

        # ------------------------------- CPU 同步验证路径 -------------------------------

        # CPU 验证路径执行同一段连续 bucket copy，不维护另一套逐张量传输语义。
        target_slice.copy_(source_slice)

        # CPU Copy 返回时已经完成，因此使用已置位事件。
        return CpuReadyEvent(), None

    def _acquire_staging_slot(self, *, block: bool, slot_id: int | None = None) -> int:
        # ------------------------------- 校验 Staging Ring -------------------------------

        # staging_buffer 和队列必须存在。
        if self.staging_buffer is None or (
                self._empty_staging_slots is None and self._fixed_staging_slot_pool is None
        ):
            # 调用方要求 staging 但未配置 buffer。
            raise RuntimeError("H2D staging buffer is not configured")

        # ------------------------------- 回收已完成传输 -------------------------------

        # 先通过 CUDA Event query 非阻塞回收所有已完成 DMA 的 Slot。
        self._reclaim_completed_staging_slots()

        if self._fixed_staging_slot_pool is not None:
            if slot_id is None:
                raise ValueError("Variable-capacity staging requires its parameter home slot")
            while True:
                try:
                    acquired = self._fixed_staging_slot_pool.acquire_for_h2d(
                        bucket_index=slot_id, slot_id=slot_id, block=False,
                    )
                    return acquired.slot_id
                except ParameterStagingBackpressure as exc:
                    if not block:
                        raise ParameterStagingBackpressure(
                            f"No reusable H2D staging home slot {slot_id} available"
                        ) from exc
                # A parameter home cannot be acquired concurrently by another
                # transfer, so an earlier staging lease at this same home has
                # already registered its DMA before the parameter was released.
                with self._staging_lock:
                    pending = next((
                        (key, event) for key, event in self._active_staging_transfers.items()
                        if key[1] == slot_id
                    ), None)
                if pending is None:
                    raise RuntimeError("H2D staging home is busy without an active transfer")
                key, event = pending
                event.wait()
                self._release_registered_staging_transfer(key)

        # ------------------------------- 取得空闲 Staging Slot -------------------------------

        while True:
            try:
                # 先尝试立即取得空位；Ring 尚有容量时不会等待任何 H2D。
                return self._empty_staging_slots.get_nowait()
            except Empty as exc:
                if not block:
                    raise ParameterStagingBackpressure(
                        "No reusable H2D staging slots available"
                    ) from exc

            # Ring 全部仍被 DMA 占用时才等待最早提交的 Event，形成必要的 Staging 背压。
            oldest_transfer = self._oldest_active_staging_transfer()

            if oldest_transfer is None:
                raise RuntimeError(
                    "H2D staging ring is empty without an active transfer"
                )

            key, ready_event = oldest_transfer
            ready_event.wait()
            self._release_registered_staging_transfer(key)

    def _register_staging_slot(
            self,
            slot_id: int,
            staging_slot_id: int,
            ready_event: CudaReadyEvent,
    ) -> None:
        # key 绑定 Parameter Slot、Staging Slot 和本代 ReadyEvent。
        key = (slot_id, staging_slot_id, id(ready_event))

        # 登记 active staging slot 需要持锁。
        with self._staging_lock:
            # dict 保持提交顺序；Ring 耗尽时据此只等待最早在途 Copy。
            self._active_staging_transfers[key] = ready_event

    def _release_registered_staging_slot(
            self,
            slot_id: int,
            staging_slot_id: int,
            ready_event: ReadyEvent,
    ) -> None:
        # ------------------------------- 验证 Staging 所有权 -------------------------------

        # key 必须和 register 时一致。
        key = (slot_id, staging_slot_id, id(ready_event))

        # 只有登记时的同一 Event 才能释放本代 Staging Slot。
        with self._staging_lock:
            registered_event = self._active_staging_transfers.get(key)

            if registered_event is not ready_event:
                return

        self._release_registered_staging_transfer(key)

    def _reclaim_completed_staging_slots(self) -> None:
        # ------------------------------- 查询已完成 CUDA Event -------------------------------

        # 复制快照后在锁外调用 CUDA Event query，缩短并发注册/释放的锁持有时间。
        with self._staging_lock:
            active_transfers = tuple(self._active_staging_transfers.items())

        completed_keys = tuple(
            key
            for key, ready_event in active_transfers
            if ready_event.is_complete()
        )

        # ------------------------------- 归还对应 Staging Slot -------------------------------

        for key in completed_keys:
            self._release_registered_staging_transfer(key)

    def _oldest_active_staging_transfer(
            self,
    ) -> tuple[tuple[int, int, int], CudaReadyEvent] | None:
        # dict 保留提交顺序，第一个元素就是最早可能完成并解除背压的传输。
        with self._staging_lock:
            return next(iter(self._active_staging_transfers.items()), None)

    def _release_registered_staging_transfer(
            self,
            key: tuple[int, int, int],
    ) -> None:
        # key=(parameter_slot_id, staging_slot_id, event_id)；这里只需要中间的 Staging Slot ID。
        staging_slot_id = int(key[1])

        # 先原子移除所有权，防止 wait_ready、acquire 和异常清理重复归还同一 Slot。
        with self._staging_lock:
            ready_event = self._active_staging_transfers.pop(key, None)

        if ready_event is None:
            return

        self._release_staging_slot(staging_slot_id)

    def _abort_failed_transfer(
            self,
            slot_id: int,
            ready_event: ReadyEvent | None,
            staging_slot_id: int | None,
    ) -> None:
        # ------------------------------- 判断 Copy 是否已经提交 -------------------------------

        # copy 尚未成功返回时，底层函数负责归还自己取得的 staging slot。
        if ready_event is None:
            with self._slot_reuse_lock:
                if slot_id in self._quarantined_parameter_slots:
                    raise RuntimeError(
                        f"Parameter home slot {slot_id} has an unquiesced H2D transfer"
                    )
            return

        # ------------------------------- 停稳传输并归还 Staging -------------------------------

        # 已提交异步 copy 时先等待完成，随后才能复用 GPU 参数 slot 和 CPU staging slot。
        try:
            ready_event.wait()
        except BaseException:
            with self._slot_reuse_lock:
                self._quarantined_parameter_slots.add(slot_id)
            raise

        # 只有 Pageable 源路径持有 Staging Slot。
        if staging_slot_id is not None:
            # 使用原 ReadyEvent 身份精确注销 Active Staging 记录。
            self._release_registered_staging_slot(slot_id, staging_slot_id, ready_event)

    def _release_staging_slot(self, staging_slot_id: int) -> None:
        if self._fixed_staging_slot_pool is not None:
            self._fixed_staging_slot_pool.release(staging_slot_id, allow_h2d_pending=True)
            return
        # 没有 staging 队列时无需处理。
        if self._empty_staging_slots is None:
            # CPU direct 或无 staging 模式。
            return

        # 归还 staging slot。
        self._empty_staging_slots.put(staging_slot_id)

    def close(self) -> None:
        # ------------------------------- 幂等关闭保护 -------------------------------

        # close 可由正常结束和异常 finally 重复调用。
        if self._closed:
            return

        # ------------------------------- 停稳 H2D Stream -------------------------------

        # H2D stream 上可能仍有已提交 copy；先同步后才能释放 staging 和 GPU slot ring。
        if self.h2d_stream is not None:
            # synchronize 返回后，所有已提交参数 Copy 都不再读取 CPU Staging。
            self.h2d_stream.synchronize()

        # ------------------------------- 等待计算侧 Slot 复用依赖 -------------------------------

        # 已释放参数 slot 可能仍带计算侧 reuse event，逐个等待；失败事件必须保留供 close 重试。
        with self._slot_reuse_lock:
            # 复制当前表，避免等待期间长期持锁阻塞其他清理回调。
            reuse_events = tuple(self._slot_reuse_events.items())

        # reuse_wait_errors 收集全部等待失败，但不会提前丢弃其他已完成依赖。
        reuse_wait_errors: list[BaseException] = []

        # 逐 Slot 等待最后一个仍可能读取旧参数 View 的计算事件。
        for slot_id, event in reuse_events:
            try:
                event.wait()
            except BaseException as error:
                # 当前 slot 的复用安全性仍未知，不清除该依赖。
                reuse_wait_errors.append(error)

                # 继续等待其他 Slot，尽量完成可确定的资源清理。
                continue

            # 只删除刚刚成功等待的同一事件，避免覆盖并发登记的新一代依赖。
            with self._slot_reuse_lock:
                # 身份比较保证这里只消费快照中的原事件。
                if self._slot_reuse_events.get(slot_id) is event:
                    self._slot_reuse_events.pop(slot_id, None)

        # 任一复用依赖等待失败时保留 Pool Storage，允许调用方稍后重试 close。
        if reuse_wait_errors:
            raise RuntimeError(
                f"Failed to wait for {len(reuse_wait_errors)} parameter slot reuse event(s)"
            ) from reuse_wait_errors[0]

        # ------------------------------- 校验 Parameter Slot 已全部归还 -------------------------------

        # manager.close() 必须先归还所有参数 slot；否则模型仍可能引用 ring 内参数。
        with self._slot_reuse_lock:
            quarantined = frozenset(self._quarantined_parameter_slots)
        if quarantined and self.h2d_stream is None:
            raise RuntimeError("Cannot retire quarantined parameter homes without an H2D stream synchronization")
        busy_slots = tuple(
            slot_id
            for slot_id in range(self.bucket_slot_count)
            if self.slot_pool.slot(slot_id).status
            not in (LayerSlotStatus.EMPTY, LayerSlotStatus.REUSABLE)
            and slot_id not in quarantined
        )

        # 活跃 Slot 存在时不能释放其底层 Storage。
        if busy_slots:
            raise RuntimeError(
                f"Cannot close parameter transfer pool with active bucket slots: {busy_slots}"
            )

        # H2D and all compute reuse dependencies have now synchronized. Failed
        # transfers were never published, so their quarantined homes can be
        # retired safely as part of closing, not returned to a running pool.
        for slot_id in quarantined:
            self.slot_pool.release(slot_id, allow_h2d_pending=True)
        with self._slot_reuse_lock:
            self._quarantined_parameter_slots.clear()

        # ------------------------------- 解除全部 Storage 强引用 -------------------------------

        # H2D 已同步，所有 active staging 记录都可以直接归还。
        with self._staging_lock:
            # 先取得全部 Slot ID，再清空所有权表，防止后续重复归还。
            active_staging_slot_ids = tuple(
                int(key[1])
                for key in self._active_staging_transfers
            )
            self._active_staging_transfers.clear()

        # 将已停稳 DMA 的 Staging Slot 归还队列，保持关闭前状态机完整。
        for staging_slot_id in active_staging_slot_ids:
            self._release_staging_slot(staging_slot_id)

        # 解除 GPU Slot Ring、参数 view 和 pinned staging 强引用。
        self._slot_specs.clear()

        # 空 tuple 释放 Pool 对所有固定目标设备 Slot Tensor 的引用。
        self._slot_storage = ()

        # 释放连续 Pinned CPU Staging Storage。
        self.staging_buffer = None

        # 释放 Staging 空闲队列。
        self._empty_staging_slots = None

        # 释放专用 CUDA H2D Stream Python 引用。
        self.h2d_stream = None

        # 标记关闭完成，使后续 close 直接返回。
        self._closed = True


def _bucket_tensor_spec_to_staged_spec(
        spec: ParameterBucketTensorSpec,
) -> StagedTensorSpec:
    # ------------------------------- 复制 Bucket View 元数据 -------------------------------

    # GPU slot 使用与 CPU master bucket 完全相同的 offset/shape/dtype。
    return StagedTensorSpec(
        # name 保持完整模型参数路径。
        name=spec.name,
        # shape 保持原 Parameter 的逻辑形状。
        shape=spec.shape,
        # dtype 决定从 uint8 Storage 重新解释元素的方式。
        dtype=spec.dtype,
        # offset_bytes 保持参数在连续 Bucket 中的起始字节。
        offset_bytes=spec.offset_bytes,
        # num_bytes 保持参数 View 覆盖的总字节数。
        num_bytes=spec.num_bytes,
    )


def _storage_view(storage: torch.Tensor, spec: StagedTensorSpec) -> torch.Tensor:
    # ------------------------------- 校验字节区间 -------------------------------

    # end 是该 spec 的结束字节。
    end = spec.offset_bytes + spec.num_bytes

    # spec 不能超过 flat storage 长度。
    if end > storage.numel():
        # 越界说明 max_bucket_bytes 或 spec 构造错误。
        raise RuntimeError(f"Spec {spec.name} exceeds slot storage")

    # ------------------------------- 恢复 Parameter View -------------------------------

    # 将 uint8 storage 切片解释回 spec.dtype/spec.shape。
    byte_view = storage[spec.offset_bytes: end]

    # typed_view 只改变元素解释方式，仍与原 Slot 共用底层 Storage。
    typed_view = byte_view.view(spec.dtype)

    # 返回原 Parameter 形状的 View，不产生参数数据复制。
    return typed_view.view(spec.shape)


def _resolve_model_parameter_owner(
        model: nn.Module,
        name: str,
) -> tuple[nn.Module, str, nn.Parameter]:
    # ------------------------------- 拆分参数注册路径 -------------------------------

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
    else:
        # 顶层参数没有 module path。
        # parameter_name 直接使用 name。
        parameter_name = name

    # ------------------------------- 校验直接 Parameter 注册 -------------------------------

    # parameter_name 必须是目标 module 的直接参数。
    if parameter_name not in module._parameters:
        # 不允许替换 buffer 或间接属性。
        raise KeyError(
            f"{name} is not a direct parameter of {module.__class__.__name__}"
        )

    # existing 是旧 nn.Parameter 或 None。
    existing = module._parameters[parameter_name]

    # 注册为 None 的占位参数不能提供 requires_grad，也不能作为原子替换目标。
    if existing is None:
        raise KeyError(f"{name} is registered as an empty parameter")

    # ------------------------------- 返回替换位置 -------------------------------

    # 返回参数归属模块和当前 Parameter；调用方在全部参数验证成功后统一替换。
    return module, parameter_name, existing
