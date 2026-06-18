from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from guipilot.training.triton_runtime import ensure_triton_allocator_for_cuda


def test_triton_allocator_setup_is_noop_for_cpu():
  assert ensure_triton_allocator_for_cuda(torch.device("cpu")) is False


def test_triton_allocator_setup_requires_allocator_api(monkeypatch):
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

  class FakeTriton:
    pass

  monkeypatch.setitem(__import__("sys").modules, "triton", FakeTriton())

  with pytest.raises(RuntimeError, match="triton.set_allocator"):
    ensure_triton_allocator_for_cuda(torch.device("cuda"))


def test_triton_allocator_setup_registers_callable(monkeypatch):
  captured = {}
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  fake_triton = SimpleNamespace(set_allocator=lambda allocator: captured.setdefault("allocator", allocator))
  monkeypatch.setitem(__import__("sys").modules, "triton", fake_triton)

  assert ensure_triton_allocator_for_cuda(torch.device("cuda")) is True
  assert callable(captured["allocator"])
