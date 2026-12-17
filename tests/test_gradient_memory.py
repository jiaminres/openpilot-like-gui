"""Allocator attribution uses fake CUDA metadata only, never GPU allocation."""
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.training.gradient_memory import cuda_gradient_memory_summary


class Storage:
    def __init__(self, pointer, size):
        self.pointer, self.size = pointer, size

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


class Grad:
    def __init__(self, pointer, size, *, logical_bytes=None, device="cuda:0", layout=torch.strided):
        self.storage, self.logical_bytes = Storage(pointer, size), size if logical_bytes is None else logical_bytes
        self.device, self.layout = torch.device(device), layout

    def untyped_storage(self):
        return self.storage

    def numel(self):
        return self.logical_bytes//4

    def element_size(self):
        return 4


class Model:
    def __init__(self, *gradients):
        self.parameters = [SimpleNamespace(grad=gradient) for gradient in gradients]

    def named_parameters(self):
        return ((f"parameter{index}", parameter) for index, parameter in enumerate(self.parameters))


def block(address, size, state, requested=None):
    return dict(address=address, size=size, state=state,
                requested_size=size if requested is None else requested)


def segment(address, *blocks, stream=0, device=0):
    return dict(address=address, total_size=sum(item["size"] for item in blocks),
                device=device, stream=stream, blocks=list(blocks))


@pytest.fixture
def fake_cuda(monkeypatch):
    data = SimpleNamespace(snapshot=[], calls=0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    def snapshot(*, include_traces):
        assert include_traces is False
        data.calls += 1
        return data.snapshot
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: pytest.fail("diagnostic must not synchronize"))
    return data


def summarize(model):
    return cuda_gradient_memory_summary(model, enabled=True, device=torch.device("cuda:0"))


def test_grad_only_mixed_whole_free_and_pending_are_separate(fake_cuda):
    fake_cuda.snapshot = [
        segment(1000, block(1000, 512, "active_allocated", 400), block(1512, 512, "inactive")),
        segment(3000, block(3000, 256, "active_allocated", 200), block(3256, 256, "inactive"),
                block(3512, 512, "active_allocated"), stream=123456789),
        segment(5000, block(5000, 1024, "inactive"), stream=123456789),
        segment(7000, block(7000, 512, "active_awaiting_free"), block(7512, 512, "inactive")),
    ]
    result = summarize(Model(Grad(1000, 400), Grad(3000, 200)))
    assert result["status"] == "ok" and fake_cuda.calls == 1
    assert result["grad_parameter_count"] == result["unique_grad_storage_count"] == 2
    assert result["unique_grad_storage_bytes"] == result["grad_tensor_logical_bytes"] == 600
    assert result["matched_grad_storage_count"] == 2 and result["unmatched_grad_storage_count"] == 0
    assert result["grad_only_active_segment_count"] == 1
    assert result["grad_only_segment_inactive_bytes_upper_bound"] == 512
    assert result["mixed_grad_segment_count"] == 1 and result["mixed_grad_segment_inactive_bytes"] == 256
    assert result["snapshot_unused_whole_segment_bytes"] == 1024  # pending is not a free whole segment
    assert result["snapshot_active_awaiting_free_bytes"] == 512
    assert result["snapshot_inactive_split_bytes"] == 1280
    assert result["snapshot_total_bytes"] == 4096
    assert result["snapshot_active_allocated_bytes"] == 1280
    assert result["snapshot_inactive_bytes"] == 2304
    assert len(result["streams"]) == 2
    assert result["streams"][0]["is_default_stream"] is True
    assert result["streams"][0]["snapshot_active_awaiting_free_bytes"] == 512
    assert result["streams"][1]["snapshot_unused_whole_segment_bytes"] == 1024
    encoded = json.dumps(result)
    assert "123456789" not in encoded and '"address"' not in encoded and '"pointer"' not in encoded


def test_shared_storage_and_overlapping_substorage_metadata_do_not_double_count_payload(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400), block(1512, 512, "inactive"))]
    result = summarize(Model(Grad(1000, 400, logical_bytes=200), Grad(1000, 400, logical_bytes=200),
                             Grad(1000, 200)))
    assert result["grad_parameter_count"] == 3
    assert result["grad_tensor_logical_bytes"] == 600
    assert result["unique_grad_storage_count"] == 2  # Two distinct storage intervals, one overlaps the other.
    assert result["unique_grad_storage_bytes"] == 400
    assert result["matched_grad_storage_count"] == 2
    assert result["grad_only_segment_inactive_bytes_upper_bound"] == 512


def test_partial_storage_cannot_explain_the_whole_active_allocation(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400), block(1512, 512, "inactive"))]
    result = summarize(Model(Grad(1016, 200)))
    assert result["status"] == "partial"
    assert result["matched_grad_storage_count"] == 1
    assert result["grad_only_segment_inactive_bytes_upper_bound"] == 0
    assert result["mixed_grad_segment_inactive_bytes"] == 0
    assert result["uncertain_grad_segment_inactive_bytes"] == 512


def test_pending_block_pointer_and_unmatched_storage_never_gain_grad_only_attribution(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_awaiting_free"), block(1512, 512, "inactive"))]
    result = summarize(Model(Grad(1000, 200), Grad(9000, 400)))
    assert result["status"] == "partial" and result["unmatched_grad_storage_count"] == 2
    assert result["unmatched_grad_storage_bytes"] == 600
    assert result["grad_only_active_segment_count"] == 0
    assert result["snapshot_unused_whole_segment_bytes"] == 0
    assert result["snapshot_active_awaiting_free_bytes"] == 512


def test_pending_or_unknown_neighbors_keep_grad_segment_uncertain(fake_cuda):
    for state in ("active_awaiting_free", "unknown_backend_state"):
        fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400),
                                      block(1512, 256, state), block(1768, 256, "inactive"))]
        result = summarize(Model(Grad(1000, 400)))
        assert result["status"] == "partial"
        assert result["grad_only_active_segment_count"] == 0
        assert result["uncertain_grad_segment_inactive_bytes"] == 256
        assert result["snapshot_unused_whole_segment_bytes"] == 0


def test_requested_size_missing_is_unknown_not_whole_block_gradient_ownership(fake_cuda):
    value = block(1000, 512, "active_allocated")
    value.pop("requested_size")
    fake_cuda.snapshot = [segment(1000, value, block(1512, 512, "inactive"))]
    result = summarize(Model(Grad(1000, 512)))
    assert result["status"] == "partial"
    assert result["grad_only_active_segment_count"] == 0 and result["uncertain_grad_segment_count"] == 1


@pytest.mark.parametrize("stale_request", [4096, -1, "stale"])
def test_inactive_requested_size_is_not_current_block_geometry(fake_cuda, stale_request):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400),
                                  block(1512, 512, "inactive", stale_request))]
    result = summarize(Model(Grad(1000, 400)))
    assert result["status"] == "ok" and result["malformed_segment_count"] == 0
    assert result["grad_only_active_segment_count"] == 1
    assert result["grad_only_segment_inactive_bytes_upper_bound"] == result["snapshot_inactive_split_bytes"] == 512
    assert result["matched_grad_storage_count"] == 1


def test_pending_stale_request_is_ignored_but_pending_remains_nonreleasable(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400),
                                  block(1512, 256, "active_awaiting_free", 4096),
                                  block(1768, 256, "inactive", 2048))]
    result = summarize(Model(Grad(1000, 400)))
    assert result["malformed_segment_count"] == 0 and result["matched_grad_storage_count"] == 1
    assert result["grad_only_active_segment_count"] == 0 and result["uncertain_grad_segment_count"] == 1
    assert result["snapshot_active_awaiting_free_bytes"] == 256
    assert result["snapshot_unused_whole_segment_bytes"] == 0


def test_active_requested_size_larger_than_allocation_still_fails_closed(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 4000),
                                  block(1512, 512, "inactive"))]
    result = summarize(Model(Grad(1000, 400)))
    assert result["status"] == "partial" and result["malformed_segment_count"] == 1
    assert result["matched_grad_storage_count"] == result["grad_only_active_segment_count"] == 0


def test_device_filtering_unsupported_gradient_layout_and_zero_storage(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400)),
                          segment(9000, block(9000, 1024, "inactive"), device=1)]
    result = summarize(Model(Grad(1000, 400), Grad(9000, 100, device="cuda:1"),
                             Grad(11000, 100, device="cpu"), Grad(12000, 100, layout=torch.sparse_coo),
                             Grad(0, 0), None))
    assert result["status"] == "partial" and result["unsupported_grad_count"] == 1
    assert result["other_device_grad_count"] == 2 and result["snapshot_segment_count"] == 1
    assert result["unique_grad_storage_count"] == 1 and result["grad_parameter_count"] == 3


def test_malformed_snapshot_is_not_silently_attributed_to_gradient_storage(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400),
                                  block(1600, 512, "inactive")), {"blocks": []}]
    result = summarize(Model(Grad(1000, 400)))
    assert result["status"] == "partial"
    assert result["malformed_segment_count"] == 1 and result["unknown_device_segment_count"] == 1
    assert result["unmatched_grad_storage_count"] == 1
    assert result["grad_only_active_segment_count"] == result["snapshot_unused_whole_segment_bytes"] == 0


def test_ambiguous_overlapping_segments_fail_closed_without_addresses(fake_cuda):
    fake_cuda.snapshot = [segment(1000, block(1000, 512, "active_allocated", 400)),
                          segment(1100, block(1100, 512, "active_allocated", 400))]
    result = summarize(Model(Grad(1000, 400)))
    assert result["status"] == "error" and result["error_type"] == "ValueError"
    assert "1000" not in json.dumps(result) and "1100" not in json.dumps(result)


def test_snapshot_exception_is_diagnostic_only_and_message_is_not_exposed(fake_cuda, monkeypatch):
    def unavailable(**_kwargs):
        raise RuntimeError("backend address=0x12345678 tensor=[secrets]")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", unavailable)
    result = summarize(Model())
    assert result == dict(status="error", scope="point_in_time_native_allocator_grad_storage_attribution",
                         error_type="RuntimeError")


@pytest.mark.parametrize("enabled,device,initialized", [(False, "cuda:0", True),
                                                       (True, "cpu", True), (True, "cuda:0", False)])
def test_disabled_cpu_and_uninitialized_cuda_have_no_snapshot_or_model_access(monkeypatch, enabled, device, initialized):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **_kwargs: pytest.fail("snapshot must not be called"))
    model = SimpleNamespace(named_parameters=lambda: pytest.fail("model must not be inspected"))
    assert cuda_gradient_memory_summary(model, enabled=enabled, device=torch.device(device)) is None


def test_current_device_default_and_empty_snapshot_are_valid(fake_cuda):
    result = cuda_gradient_memory_summary(Model(), enabled=True, device=torch.device("cuda"))
    assert result["status"] == "ok" and result["device_index"] == 0
    assert result["snapshot_total_bytes"] == result["unique_grad_storage_bytes"] == 0
    assert result["streams"] == []
@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny real allocator snapshot compatibility")
def test_real_cuda_snapshot_matches_live_gradients_without_mutating_them():
    layer = torch.nn.Linear(7, 11, device="cuda")
    inputs = torch.ones((2, 7), device="cuda")
    layer(inputs).sum().backward()
    gradients = {name: value.grad.clone() for name, value in layer.named_parameters()}
    pointers = {name: value.grad.data_ptr() for name, value in layer.named_parameters()}
    summary = cuda_gradient_memory_summary(layer, enabled=True, device=torch.device("cuda"))
    assert summary["status"] in {"ok", "partial"}
    assert summary["grad_parameter_count"] == summary["matched_grad_storage_count"] == 2
    assert summary["unique_grad_storage_bytes"] == 4*(7*11+11)
    for name, value in layer.named_parameters():
        assert value.grad.data_ptr() == pointers[name]
        torch.testing.assert_close(value.grad, gradients[name], rtol=0, atol=0)
