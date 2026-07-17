from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from queue import Empty, Queue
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
    # REUSABLE 表示该 slot 可重新用于下一层 H2D。
    REUSABLE = "reusable"


@dataclass(frozen=True, slots=True)
class LayerParameterSlot:
    # slot_id 是参数传输 ring 中的槽位编号。
    slot_id: int
    # bucket_index 是当前绑定的连续参数 bucket；空闲时为 None。
    bucket_index: int | None
    # status 是该 slot 在 H2D、ready 和复用生命周期中的状态。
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
    # bucket_index 是本次传输的连续参数 bucket 编号。
    bucket_index: int
    # staging_slot_id 是占用的 staging ring 槽位；直接传输时为 None。
    staging_slot_id: int | None = None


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

    def wait_on_stream(self, stream: torch.cuda.Stream) -> None:
        # 只把依赖插入计算 stream，不阻塞 Python 主线程，后续 kernel 会在 H2D 完成后自动执行。
        stream.wait_event(self._event)


class LayerParameterSlotPool:
    """连续参数 bucket 的 H2D、ready 和复用有界 slot 状态机。"""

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
                bucket_index=None,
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

    def acquire_for_h2d(self, *, bucket_index: int, block: bool = True) -> LayerParameterSlot:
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
        # H2D 提交后只允许从 H2D_PENDING 转为 READY。
        with self._lock:
            current = self._slots[slot_id]
            if current.status != LayerSlotStatus.H2D_PENDING:
                raise RuntimeError(
                    f"Invalid bucket slot transition: {current.status.value} -> {LayerSlotStatus.READY.value}"
                )
            slot = LayerParameterSlot(
                slot_id=slot_id,
                bucket_index=current.bucket_index,
                status=LayerSlotStatus.READY,
            )
            self._slots[slot_id] = slot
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
            # 将 slot 标记为 REUSABLE，并清空 bucket 归属。
            slot = LayerParameterSlot(slot_id=slot_id, bucket_index=None, status=LayerSlotStatus.REUSABLE)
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

class PinnedTensorStagingBuffer:
    """固定大小 CPU uint8 staging ring，按连续参数 bucket slot 切片后执行 H2D。"""

    def __init__(self, capacity_bytes: int) -> None:
        # capacity_bytes 是 staging buffer 总字节容量。
        if capacity_bytes <= 0:
            # 非正容量无法分配 storage。
            raise ValueError("capacity_bytes must be positive")

        # 该类只服务生产 CUDA H2D staging；没有 CUDA 时不能创建伪 pageable buffer。
        if not torch.cuda.is_available():
            # pinned memory 主要服务 CUDA H2D。
            raise RuntimeError("Pinned staging buffer requires CUDA-enabled torch")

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
            max_bucket_bytes: int,
            device: torch.device | str = "cuda",
    ) -> None:
        # ------------------------------- 校验 Slot 几何与目标设备 -------------------------------

        # pool 使用两侧对称 ring：
        # CPU pinned staging  [slot 0 | slot 1 | ... | slot N-1]
        # GPU parameter ring  [slot 0 | slot 1 | ... | slot N-1]
        # 两侧 slot 数量和单槽字节宽度完全一致，bucket 在同编号 staging/GPU slot 之间执行整段 H2D。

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

        # ------------------------------- 初始化 Bucket Slot 调度状态 -------------------------------

        # 保存单 bucket slot 字节容量。
        # 所有 slot 统一采用最大 bucket 宽度，小 bucket 只使用 view 的前 bytes_used 字节。
        self.max_bucket_bytes = int(max_bucket_bytes)

        # slot_pool 管理参数 bucket slot 生命周期。
        # 生命周期状态覆盖 FREE、H2D_PENDING、READY 和 IN_USE，避免未完成 H2D 的 slot 被提前复用。
        self.slot_pool = LayerParameterSlotPool(bucket_slot_count)

        # h2d_stream 在第一次 CUDA H2D 时创建，并由整个 pool 生命周期复用。
        # 延迟创建避免 CPU 测试路径或尚未发生传输时提前初始化 CUDA stream。
        self.h2d_stream: torch.cuda.Stream | None = None

        # bucket_slot_count 是统一 slot 数：GPU resident slot 与 CPU H2D staging slot 固定 1:1。
        self.bucket_slot_count = int(bucket_slot_count)

        # ------------------------------- 分配 CPU Pinned Staging Ring -------------------------------

        # CUDA 路径固定创建与 GPU bucket slot 1:1 的 CPU pinned staging ring。
        # staging_buffer 是一整块连续 uint8 storage，总容量为单槽宽度乘 slot 数，后续按 slot_id 切片复用。
        self.staging_buffer: PinnedTensorStagingBuffer | None = (
            PinnedTensorStagingBuffer(
                self.max_bucket_bytes * self.bucket_slot_count,
            )
            if self.device.type == "cuda"
            else None
        )

        # CUDA H2D staging buffer 必须是 pinned。
        if (self.device.type == "cuda" and
                self.staging_buffer is not None and
                not self.staging_buffer.storage.is_pinned()):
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

        # _active_staging_keys 记录仍被异步 H2D event 占用的 staging slot。
        # key 由 GPU slot、staging slot 和 ReadyEvent 身份组成，用于 completion callback 精确释放当前传输。
        self._active_staging_keys: set[tuple[int, int, int]] = set()

        # _staging_lock 保护 active staging 集合。
        # H2D completion 可能从后台 callback 进入，因此不能依赖训练主线程串行访问。
        self._staging_lock = threading.Lock()

        # ------------------------------- 初始化 GPU Slot 复用同步 -------------------------------

        # _slot_reuse_events 记录参数 slot 复用前需要等待的事件。
        # forward/backward kernel 仍引用旧参数 view 时，下一次 H2D 必须先等待对应 ReadyEvent。
        self._slot_reuse_events: dict[int, ReadyEvent] = {}

        # _slot_reuse_lock 保护 reuse event 表。
        # 参数调度线程和计算完成回调都可能更新该表。
        self._slot_reuse_lock = threading.Lock()

        # ------------------------------- 分配连续 GPU Parameter Ring -------------------------------

        # _slot_storage_base 是目标设备上的连续参数 bucket ring，形状 [bucket_slot_count * max_bucket_bytes]。
        # 只做一次大块分配可以减少 allocator 碎片，并保证所有参数 slot 拥有稳定的底层 storage 生命周期。
        self._slot_storage_base = torch.empty(
            self.max_bucket_bytes * self.bucket_slot_count,
            dtype=torch.uint8,
            device=self.device,
        )

        # _slot_storage 是从连续 ring 切出的每个 bucket slot view，形状为 bucket_slot_count 个 [max_bucket_bytes]。
        # 每个 view 与 CPU staging ring 的同编号区间对应，但它们分别位于 CPU pinned memory 和目标设备。
        self._slot_storage = tuple(
            self._slot_storage_base[
                slot_id * self.max_bucket_bytes: (slot_id + 1) * self.max_bucket_bytes
            ]
            for slot_id in range(bucket_slot_count)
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

    def load_bucket(
            self,
            parameter_store,
            *,
            bucket_index: int,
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

        # acquire 一个参数 bucket slot，并标记为 H2D_PENDING。
        slot = self.slot_pool.acquire_for_h2d(bucket_index=bucket_index, block=block)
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
            # 生产路径立即把模型参数绑定到 GPU bucket slot view。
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
                bucket_index=bucket_index,
                staging_slot_id=staging_slot_id,
            )
        except BaseException as primary_error:
            # 等待可能已提交的 H2D；失败时保留原始传输/绑定异常，并禁止把状态不明的 slot 重新投入使用。
            transfer_quiesced = False
            try:
                self._abort_failed_transfer(slot.slot_id, ready_event, staging_slot_id)
                transfer_quiesced = True
            except BaseException as cleanup_error:
                primary_error.add_note(f"failed transfer cleanup also failed: {cleanup_error}")
            self._slot_specs.pop(slot.slot_id, None)
            if transfer_quiesced:
                try:
                    self.release_loaded_slot(slot.slot_id, allow_h2d_pending=True)
                except BaseException as cleanup_error:
                    primary_error.add_note(f"parameter slot release also failed: {cleanup_error}")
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
        # 直接 pinned H2D 不占 staging；把 event 依赖插入当前计算 stream 即可，无需阻塞训练主线程。
        if (
                self.device.type == "cuda"
                and result.staging_slot_id is None
                and isinstance(result.ready_event, CudaReadyEvent)
        ):
            result.ready_event.wait_on_stream(torch.cuda.current_stream(self.device))
            return

        # staging 源在 H2D 完成前不能被覆盖，因此该路径等待完成后再归还 staging slot。
        result.ready_event.wait()
        self._release_result_staging_slot(result)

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
        # 没有复用依赖时可立即向该 slot 提交下一次传输。
        if event is None:
            return

        try:
            # CUDA 计算 event 由 H2D stream 异步等待，避免 Python 主线程在每次 slot 轮转时同步阻塞。
            if self.device.type == "cuda" and isinstance(event, CudaReadyEvent):
                event.wait_on_stream(self.h2d_transfer_stream())
                return

            # CPU event 或非 CUDA 验证路径继续同步等待。
            event.wait()
        except BaseException:
            # 等待失败时依赖尚未被证明完成；放回原事件，禁止后续重试绕过仍在使用该 slot 的计算。
            with self._slot_reuse_lock:
                self._slot_reuse_events.setdefault(slot_id, event)
            raise

    def h2d_transfer_stream(self) -> torch.cuda.Stream:
        # 非 CUDA pool 不应请求 H2D stream。
        if self.device.type != "cuda":
            raise RuntimeError("H2D transfer stream is only available for CUDA parameter pools")

        # stream 在第一次传输或复用依赖出现时延迟创建，随后贯穿整个 pool 生命周期。
        stream = self.h2d_stream
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self.h2d_stream = stream
        return stream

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
        # CUDA 下 pageable source 必须先进入 pinned staging slot；已 pinned source 直接 H2D。
        needs_staging = self.device.type == "cuda" and not source_storage.is_pinned()
        # 获取 staging slot。
        staging_slot_id: int | None = self._acquire_staging_slot(block=block) if needs_staging else None
        # CUDA 目标路径。
        if self.device.type == "cuda":
            # 所有 slot 复用依赖和 H2D copy 使用同一 stream，保证等待与覆盖严格有序。
            stream = self.h2d_transfer_stream()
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
            except BaseException as primary_error:
                # copy 后续步骤失败时先等待已提交 H2D；同步失败意味着 DMA 状态未知，不能归还 staging slot。
                stream_quiesced = False
                try:
                    stream.synchronize()
                    stream_quiesced = True
                except BaseException as cleanup_error:
                    primary_error.add_note(f"H2D stream cleanup also failed: {cleanup_error}")
                # 只有确认 H2D 已停止读取后，staging slot 才能安全复用。
                if stream_quiesced and staging_slot_id is not None:
                    try:
                        self._release_staging_slot(staging_slot_id)
                    except BaseException as cleanup_error:
                        primary_error.add_note(f"H2D staging slot release also failed: {cleanup_error}")
                raise

        # CPU 验证路径执行同一段连续 bucket copy，不维护另一套逐张量传输语义。
        target_slice.copy_(source_slice)
        return CpuReadyEvent(), 0, tensor_count, None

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

    def close(self) -> None:
        # close 可由正常结束和异常 finally 重复调用。
        if self._closed:
            return

        # H2D stream 上可能仍有已提交 copy；先同步后才能释放 staging 和 GPU ring。
        if self.h2d_stream is not None:
            self.h2d_stream.synchronize()

        # 已释放参数 slot 可能仍带计算侧 reuse event，逐个等待；失败事件必须保留供 close 重试。
        with self._slot_reuse_lock:
            reuse_events = tuple(self._slot_reuse_events.items())

        reuse_wait_errors: list[BaseException] = []
        for slot_id, event in reuse_events:
            try:
                event.wait()
            except BaseException as error:
                # 当前 slot 的复用安全性仍未知，不清除该依赖。
                reuse_wait_errors.append(error)
                continue

            # 只删除刚刚成功等待的同一事件，避免覆盖并发登记的新一代依赖。
            with self._slot_reuse_lock:
                if self._slot_reuse_events.get(slot_id) is event:
                    self._slot_reuse_events.pop(slot_id, None)

        if reuse_wait_errors:
            raise RuntimeError(
                f"Failed to wait for {len(reuse_wait_errors)} parameter slot reuse event(s)"
            ) from reuse_wait_errors[0]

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


def _bucket_tensor_spec_to_staged_spec(spec: ParameterBucketTensorSpec) -> StagedTensorSpec:
    # GPU slot 使用与 CPU master bucket 完全相同的 offset/shape/dtype。
    return StagedTensorSpec(
        name=spec.name,
        shape=spec.shape,
        dtype=spec.dtype,
        offset_bytes=spec.offset_bytes,
        num_bytes=spec.num_bytes,
    )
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
