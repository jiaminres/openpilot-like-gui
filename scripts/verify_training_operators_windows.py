from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
GUI_PACKAGE_ROOT = ROOT / "guipilot"
if str(GUI_PACKAGE_ROOT) not in sys.path:
  sys.path.insert(0, str(GUI_PACKAGE_ROOT))

import torch

from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore
from guipilot.training.gradient_bucket import LayerGradientBucket
from guipilot.training.operators import require_training_operator_stack
from guipilot.training.parameter_store import CpuMasterParameterStore


class TinyLayeredModel(torch.nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.qwen = torch.nn.Module()
    self.qwen.model = torch.nn.Module()
    self.qwen.model.language_model = torch.nn.Module()
    self.qwen.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False)])


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Verify Windows training operators with real forward/backward calls.")
  parser.add_argument("--triton-cache-dir", type=Path, default=Path("outputs") / "triton_cache")
  parser.add_argument("--skip-qwen-linear-attention", action="store_true")
  parser.add_argument("--verbose-errors", action="store_true")
  args = parser.parse_args(argv)

  args.triton_cache_dir.mkdir(parents=True, exist_ok=True)
  os.environ["TRITON_CACHE_DIR"] = str(args.triton_cache_dir.resolve())

  results: list[tuple[str, bool, float, str]] = []

  def run(name: str, fn) -> None:
    start = time.perf_counter()
    try:
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
      detail = str(fn())
      if torch.cuda.is_available():
        torch.cuda.synchronize()
      results.append((name, True, time.perf_counter() - start, detail))
      print(f"PASS {name} {results[-1][2]:.3f}s {detail}")
    except Exception as exc:
      if torch.cuda.is_available():
        torch.cuda.synchronize()
      detail = f"{type(exc).__name__}: {exc}"
      results.append((name, False, time.perf_counter() - start, detail))
      print(f"FAIL {name} {results[-1][2]:.3f}s {detail}")
      if args.verbose_errors:
        traceback.print_exc()

  run(
    "production_operator_stack_imports",
    lambda: require_training_operator_stack(
      require_qwen_linear_attention=not args.skip_qwen_linear_attention,
    ),
  )
  run("flash_attn_bf16_causal_hdim128", _verify_flash_attn_bf16_causal)
  run("flash_attn_fp16_bf16_noncausal_hdim64_128", _verify_flash_attn_noncausal_matrix)
  run("liger_rms_norm", _verify_liger_rms_norm)
  run("liger_fused_add_rms_norm", _verify_liger_fused_add_rms_norm)
  run("liger_swiglu", _verify_liger_swiglu)
  run("liger_rope", _verify_liger_rope)
  run("liger_qwen2vl_mrope", _verify_liger_qwen2vl_mrope)
  run("liger_fused_linear_cross_entropy", _verify_liger_fused_linear_cross_entropy)
  run("qwen_linear_attention_chunk_bwd", _verify_qwen_linear_attention_chunk_bwd)
  run("qwen_fla_fused_rms_norm_gated", _verify_qwen_fla_fused_rms_norm_gated)
  run("cpu_adamw", _verify_cpu_adamw)
  run("gradient_bucket", _verify_gradient_bucket)

  failed = [name for name, ok, _, _ in results if not ok]
  print(f"operator_verification_passed={len(results) - len(failed)}")
  print(f"operator_verification_failed={len(failed)}")
  if failed:
    print("operator_verification_failed_names=" + ",".join(failed))
    return 1
  return 0


def _require_cuda() -> None:
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required")


def _verify_flash_attn_bf16_causal() -> tuple[tuple[int, ...], torch.dtype, bool, bool, bool]:
  _require_cuda()
  from flash_attn.flash_attn_interface import flash_attn_func

  q = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  k = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  v = torch.randn(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  out = flash_attn_func(q, k, v, dropout_p=0.0, causal=True)
  out.float().pow(2).mean().backward()
  return tuple(out.shape), out.dtype, q.grad is not None, k.grad is not None, v.grad is not None


def _verify_flash_attn_noncausal_matrix() -> tuple[str, ...]:
  _require_cuda()
  from flash_attn.flash_attn_interface import flash_attn_func

  passed: list[str] = []
  for dtype in (torch.float16, torch.bfloat16):
    for head_dim in (64, 128):
      q = torch.randn(1, 32, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)
      k = torch.randn(1, 32, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)
      v = torch.randn(1, 32, 2, head_dim, device="cuda", dtype=dtype, requires_grad=True)
      out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
      out.float().sum().backward()
      if q.grad is None or k.grad is None or v.grad is None:
        raise RuntimeError(f"missing gradients for dtype={dtype} head_dim={head_dim}")
      passed.append(f"{str(dtype).removeprefix('torch.')}:{head_dim}")
  return tuple(passed)


def _verify_liger_rms_norm() -> tuple[bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.rms_norm import LigerRMSNorm

  x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  mod = LigerRMSNorm(4096, eps=1e-6, in_place=False).to(device="cuda", dtype=torch.bfloat16)
  mod(x).float().pow(2).mean().backward()
  return x.grad is not None, mod.weight.grad is not None


def _verify_liger_fused_add_rms_norm() -> tuple[bool, bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.fused_add_rms_norm import LigerFusedAddRMSNorm

  hidden = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  residual = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  mod = LigerFusedAddRMSNorm(4096, eps=1e-6, in_place=False).to(device="cuda", dtype=torch.bfloat16)
  out, new_residual = mod(hidden, residual)
  (out.float().pow(2).mean() + new_residual.float().pow(2).mean()).backward()
  return hidden.grad is not None, residual.grad is not None, mod.weight.grad is not None


def _verify_liger_swiglu() -> tuple[bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.swiglu import LigerSiLUMulFunction

  a = torch.randn(32, 11008, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  b = torch.randn(32, 11008, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  LigerSiLUMulFunction.apply(a, b).float().pow(2).mean().backward()
  return a.grad is not None, b.grad is not None


def _verify_liger_rope() -> tuple[bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.rope import liger_rotary_pos_emb

  q = torch.randn(2, 8, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  k = torch.randn(2, 8, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  cos = torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16)
  sin = torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16)
  out_q, out_k = liger_rotary_pos_emb(q, k, cos, sin)
  (out_q.float().pow(2).mean() + out_k.float().pow(2).mean()).backward()
  return q.grad is not None, k.grad is not None


def _verify_liger_qwen2vl_mrope() -> tuple[bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb

  q = torch.randn(2, 8, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  k = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  cos = torch.randn(3, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
  sin = torch.randn(3, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
  out_q, out_k = liger_multimodal_rotary_pos_emb(q, k, cos, sin, [16, 24, 24])
  (out_q.float().pow(2).mean() + out_k.float().pow(2).mean()).backward()
  return q.grad is not None, k.grad is not None


def _verify_liger_fused_linear_cross_entropy() -> tuple[bool, bool]:
  _require_cuda()
  import torch.distributed.tensor  # noqa: F401
  from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

  x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  weight = (torch.randn(8192, 1024, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()
  target = torch.randint(0, 8192, (64,), device="cuda", dtype=torch.long)
  loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean", accum_dtype=torch.float32)
  loss_fn(weight, x, target).backward()
  return x.grad is not None, weight.grad is not None


def _verify_qwen_linear_attention_chunk_bwd() -> tuple[tuple[int, ...], torch.dtype, torch.dtype, bool, bool, bool, bool, bool]:
  _require_cuda()
  import torch.nn.functional as F
  from fla.ops.gated_delta_rule import chunk_gated_delta_rule

  batch, seq_len, heads, key_dim, value_dim = 1, 32, 2, 32, 32
  query = torch.randn(
    batch,
    seq_len,
    heads,
    key_dim,
    device="cuda",
    dtype=torch.bfloat16,
    requires_grad=True,
  )
  key = F.normalize(
    torch.randn(batch, seq_len, heads, key_dim, device="cuda", dtype=torch.bfloat16),
    p=2,
    dim=-1,
  ).requires_grad_()
  value = torch.randn(
    batch,
    seq_len,
    heads,
    value_dim,
    device="cuda",
    dtype=torch.bfloat16,
    requires_grad=True,
  )
  gate = F.logsigmoid(
    torch.randn(batch, seq_len, heads, device="cuda", dtype=torch.float32)
  ).requires_grad_()
  beta = torch.rand(batch, seq_len, heads, device="cuda", dtype=torch.bfloat16).sigmoid().requires_grad_()

  output, final_state = chunk_gated_delta_rule(
    query,
    key,
    value,
    g=gate,
    beta=beta,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
  )
  (output.float().pow(2).mean() + final_state.float().pow(2).mean()).backward()
  return (
    tuple(output.shape),
    output.dtype,
    final_state.dtype,
    query.grad is not None,
    key.grad is not None,
    value.grad is not None,
    gate.grad is not None,
    beta.grad is not None,
  )


def _verify_qwen_fla_fused_rms_norm_gated() -> tuple[tuple[int, ...], torch.dtype, bool, bool, bool]:
  _require_cuda()
  from fla.modules import FusedRMSNormGated

  hidden = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  gate = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
  module = FusedRMSNormGated(128, eps=1e-6, dtype=torch.bfloat16, device="cuda")
  output = module(hidden, gate)
  output.float().pow(2).mean().backward()
  return tuple(output.shape), output.dtype, hidden.grad is not None, gate.grad is not None, module.weight.grad is not None


def _verify_cpu_adamw() -> tuple[int, int, int]:
  model = torch.nn.Linear(4, 3, bias=False)
  store = CpuMasterParameterStore.from_model(model, dtype=torch.bfloat16)
  optimizer = CpuAdamWStateStore(
    store,
    ("weight",),
    CpuAdamWConfig(learning_rate=1e-3, update_chunk_numel=8),
  )
  gradient = {"weight": torch.ones_like(store.tensor("weight"), dtype=torch.bfloat16)}
  summary = optimizer.apply_gradients(gradient)
  return summary.updated_tensors, summary.updated_params, optimizer.state_tensor_count


def _verify_gradient_bucket() -> tuple[int, int, int]:
  model = TinyLayeredModel()
  layer = model.qwen.model.language_model.layers[0]
  output = layer(torch.ones(2, 4)).sum()
  output.backward()
  bucket = LayerGradientBucket(capacity_layers=4)
  slot = bucket.acquire_from_model(model, layer_index=0, layer_type="full_attention", clear_model_grads=True)
  grads = bucket.gradients(slot.slot_id)
  bucket.release(slot.slot_id)
  return slot.tensor_count, slot.numel, len(grads)


if __name__ == "__main__":
  raise SystemExit(main(sys.argv[1:]))
