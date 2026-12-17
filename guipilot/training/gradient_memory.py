"""Opt-in, read-only allocator/parameter-gradient storage attribution.

No tensor values, addresses, raw stream handles or stack traces are returned.
The grad-only estimate is an upper bound, not a promise about another layout:
unseen non-gradient aliases of the same storage cannot be ruled out here.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from typing import Any

import torch


def _integer(value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("invalid allocator metadata integer")
    return value


def _union_bytes(intervals: list[tuple[int, int]]) -> int:
    total, end = 0, -1
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop-max(start, end)
            end = stop
    return total


def _summarize(model: Any, snapshot: list[dict[str, Any]], device_index: int) -> dict[str, Any]:
    result = dict(
        status="ok", device_index=device_index,
        scope="point_in_time_native_allocator_grad_storage_attribution",
        grad_parameter_count=0, grad_tensor_logical_bytes=0,
        unique_grad_storage_count=0, unique_grad_storage_bytes=0,
        matched_grad_storage_count=0, unmatched_grad_storage_count=0,
        unmatched_grad_storage_bytes=0, unsupported_grad_count=0, other_device_grad_count=0,
        snapshot_segment_count=0, snapshot_total_bytes=0, snapshot_active_allocated_bytes=0,
        snapshot_active_awaiting_free_bytes=0, snapshot_inactive_bytes=0,
        snapshot_inactive_split_bytes=0, snapshot_unused_whole_segment_bytes=0,
        grad_only_active_segment_count=0, grad_only_segment_inactive_bytes_upper_bound=0,
        mixed_grad_segment_count=0, mixed_grad_segment_inactive_bytes=0,
        uncertain_grad_segment_count=0, uncertain_grad_segment_inactive_bytes=0,
        malformed_segment_count=0, unknown_device_segment_count=0,
        unknown_block_state_bytes=0,
    )
    storages: set[tuple[int, int]] = set()
    for _name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if grad.device.type != "cuda" or grad.device.index != device_index:
            result["other_device_grad_count"] += 1
            continue
        result["grad_parameter_count"] += 1
        try:
            if grad.layout != torch.strided:
                raise ValueError("non-strided gradient storage is unsupported")
            count, width = _integer(grad.numel()), _integer(grad.element_size(), minimum=1)
            result["grad_tensor_logical_bytes"] += count*width
            storage = grad.untyped_storage()
            size = _integer(storage.nbytes())
            if size:
                start = _integer(storage.data_ptr(), minimum=1)
                storages.add((start, start+size))
            elif count:
                raise ValueError("nonempty gradient has empty storage")
        except Exception:
            result["unsupported_grad_count"] += 1
    result["unique_grad_storage_count"] = len(storages)
    result["unique_grad_storage_bytes"] = _union_bytes(list(storages))

    segments, active = [], []
    for raw in snapshot:
        if not isinstance(raw, Mapping) or type(raw.get("device")) is not int:
            result["unknown_device_segment_count"] += 1
            continue
        if raw["device"] != device_index:
            continue
        try:
            start, size = _integer(raw["address"], minimum=1), _integer(raw["total_size"], minimum=1)
            blocks, cursor = [], start
            for item in raw["blocks"]:
                if not isinstance(item, Mapping):
                    raise ValueError("allocator block must be a mapping")
                address, length = _integer(item["address"], minimum=1), _integer(item["size"], minimum=1)
                if address != cursor:
                    raise ValueError("allocator blocks must exactly partition a segment")
                state = item["state"]
                # Free/coalesced blocks may retain the previous allocation's
                # requested_size, even when the current split is smaller.
                # Only a live allocation's request establishes grad ownership.
                request = item.get("requested_size") if state == "active_allocated" else None
                if request is not None:
                    request = _integer(request)
                    if request > length:
                        raise ValueError("requested size exceeds allocator block")
                blocks.append(dict(start=address, end=address+length, size=length,
                                   requested_size=request, state=state, grad_storages=set(), full_grad=False))
                cursor += length
            if cursor != start+size or not blocks:
                raise ValueError("allocator segment geometry is incomplete")
            stream = raw.get("stream")
            if type(stream) is not int or stream < 0:
                stream = None
            segment = dict(start=start, end=cursor, total=size, blocks=blocks, stream=stream)
            segments.append(segment)
            active.extend(block for block in blocks if block["state"] == "active_allocated")
        except Exception:
            result["malformed_segment_count"] += 1

    # Snapshot segments must not overlap. Otherwise attribution is ambiguous,
    # so fail closed rather than call either interval a gradient-owned block.
    ranges = sorted((part["start"], part["end"]) for part in segments)
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("overlapping allocator snapshot segments")
    active.sort(key=lambda block: block["start"])
    addresses = [block["start"] for block in active]
    unmatched = []
    for storage_start, storage_end in storages:
        index = bisect_right(addresses, storage_start)-1
        if index < 0 or storage_end > active[index]["end"]:
            unmatched.append((storage_start, storage_end))
            continue
        block = active[index]
        block["grad_storages"].add((storage_start, storage_end))
        if storage_start == block["start"] and storage_end-storage_start == block["requested_size"]:
            block["full_grad"] = True
        result["matched_grad_storage_count"] += 1
    result["unmatched_grad_storage_count"] = len(unmatched)
    result["unmatched_grad_storage_bytes"] = _union_bytes(unmatched)

    streams: dict[int | None, dict[str, Any]] = {}
    fields = (
        "snapshot_segment_count", "snapshot_total_bytes", "snapshot_active_allocated_bytes",
        "snapshot_active_awaiting_free_bytes", "snapshot_inactive_bytes", "snapshot_inactive_split_bytes",
        "snapshot_unused_whole_segment_bytes", "grad_only_active_segment_count",
        "grad_only_segment_inactive_bytes_upper_bound", "mixed_grad_segment_count",
        "mixed_grad_segment_inactive_bytes", "uncertain_grad_segment_count", "uncertain_grad_segment_inactive_bytes",
        "unknown_block_state_bytes",
    )
    for segment in segments:
        aggregate = {key: 0 for key in fields}
        blocks = segment["blocks"]
        inactive = sum(block["size"] for block in blocks if block["state"] == "inactive")
        live = [block for block in blocks if block["state"] == "active_allocated"]
        pending = sum(block["size"] for block in blocks if block["state"] == "active_awaiting_free")
        unknown = sum(block["size"] for block in blocks if block["state"] not in
                      {"active_allocated", "active_awaiting_free", "inactive"})
        aggregate.update(snapshot_segment_count=1, snapshot_total_bytes=segment["total"],
                         snapshot_active_allocated_bytes=sum(block["size"] for block in live),
                         snapshot_active_awaiting_free_bytes=pending, snapshot_inactive_bytes=inactive,
                         unknown_block_state_bytes=unknown)
        wholly_free = not live and not pending and not unknown
        if wholly_free:
            aggregate["snapshot_unused_whole_segment_bytes"] = segment["total"]
        elif not unknown and len(blocks) > 1:
            aggregate["snapshot_inactive_split_bytes"] = inactive
        if any(block["grad_storages"] for block in live):
            if pending or unknown or any(block["grad_storages"] and not block["full_grad"] for block in live):
                aggregate["uncertain_grad_segment_count"] = 1
                aggregate["uncertain_grad_segment_inactive_bytes"] = inactive
            elif all(block["full_grad"] for block in live):
                aggregate["grad_only_active_segment_count"] = 1
                aggregate["grad_only_segment_inactive_bytes_upper_bound"] = inactive
            else:
                aggregate["mixed_grad_segment_count"] = 1
                aggregate["mixed_grad_segment_inactive_bytes"] = inactive
        group = streams.setdefault(segment["stream"], {key: 0 for key in fields})
        for key, amount in aggregate.items():
            result[key] += amount
            group[key] += amount
    result["streams"] = [dict(stream_group=f"stream_{index}", is_default_stream=stream == 0,
                              stream_known=stream is not None, **values)
                         for index, (stream, values) in enumerate(streams.items())]
    if any(result[key] for key in ("unsupported_grad_count", "unmatched_grad_storage_count",
                                  "malformed_segment_count", "unknown_device_segment_count",
                                  "unknown_block_state_bytes", "uncertain_grad_segment_count")):
        result["status"] = "partial"
    result["notes"] = (
        "Snapshot/grad metadata are sampled separately; concurrent changes can be unmatched. "
        "Grad-only means every active block's requested allocation matches gradient storage, not exclusive ownership. "
        "Its inactive bytes are a conservative avoidable upper bound, not guaranteed savings. "
        "Awaiting-free blocks are active, not wholly releasable. Stream labels are local anonymous groups. "
        "Whole-inactive occupancy alone does not prove a graph-private pool or driver can release it. "
        "Snapshot-derived inactive-split bytes describe the native allocator; driver/context memory is excluded."
    )
    return result


def cuda_gradient_memory_summary(model: Any, *, enabled: bool, device: torch.device) -> dict[str, Any] | None:
    """Read metadata only, only for already-initialized opt-in CUDA debugging."""
    if not enabled:
        return None
    try:
        resolved = torch.device(device)
        if resolved.type != "cuda" or not torch.cuda.is_initialized():
            return None
        index = resolved.index if resolved.index is not None else torch.cuda.current_device()
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
        return _summarize(model, snapshot, index)
    except Exception as error:
        # Never print the exception text: a backend error can embed addresses.
        return dict(status="error", scope="point_in_time_native_allocator_grad_storage_attribution",
                    error_type=type(error).__name__)
