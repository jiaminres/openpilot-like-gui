# 2026-06-15 Windows Training Operator Stack Log

## Decision

Production training should not contain a development-style operator preflight
phase or silent fallback path.

The project rule is:

- During development, compile and verify every operator that production training
  is expected to use.
- During production training startup, run only a strict availability check.
- If a required operator is missing or has the wrong package layout, raise a
  hard error.
- Do not silently fall back to slower PyTorch reference implementations for the
  production path.

## Production Check

Added:

- `guipilot/guipilot/training/operators.py`
- `require_training_operator_stack(...)`

The check reports and requires:

- CUDA availability
- `flash-attn`
- `flash_attn_2_cuda`
- `triton`
- `triton-windows`
- `liger-kernel`
- `torch.distributed.tensor`
- `flash-linear-attention`
- `causal-conv1d`

For Qwen linear attention, package metadata is not enough. The check now
requires the exact imports used by the current Transformers Qwen code:

- `fla.modules.FusedRMSNormGated`
- `fla.ops.gated_delta_rule.chunk_gated_delta_rule`
- `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`
- `causal_conv1d.causal_conv1d_fn`
- `causal_conv1d.causal_conv1d_update`

This caught a real package-layout issue: `flash-linear-attention==0.5.0` and
`0.4.x` installed successfully, but did not expose `fla.ops.gated_delta_rule`.

## Verified Local Stack

Current verified Windows stack:

- OS: Windows 11
- GPU: `NVIDIA GeForce RTX 5090`
- CUDA capability: `sm_120`
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Torch CUDA runtime: `13.0`
- Host CUDA toolkit: `13.1`
- FlashAttention: `2.8.4+winfull`
- Triton Windows: `3.7.0.post26`
- Triton metadata shim: `triton==3.7.0`
- Liger Kernel: `0.8.0`
- Flash Linear Attention: `0.3.1`
- causal-conv1d: `1.6.2.post1+win120`
- Transformers: `5.10.2`

`flash-linear-attention==0.3.1` is the highest package version tested here that
matches the current Transformers Qwen import layout.

## causal-conv1d Windows Build

Added:

- `scripts/build_causal_conv1d_windows.ps1`
- `third_party/patches/causal-conv1d-windows-build.patch`

The local `third_party/causal-conv1d` submodule is the official
`Dao-AILab/causal-conv1d` repository at tag `v1.6.2.post1`.

The patch does two Windows-specific things:

- Use `nvcc.exe` on Windows when detecting the CUDA toolkit version.
- Add `CAUSAL_CONV1D_CUDA_ARCHS` so the build can target only `sm_120`.

Observed built wheel:

- `third_party/causal-conv1d/dist/causal_conv1d-1.6.2.post1+win120-cp312-cp312-win_amd64.whl`

Build/install command shape:

```powershell
.\scripts\build_causal_conv1d_windows.ps1 -CudaArchs 120 -LocalVersion win120 -MaxJobs 4 -Install
```

## Development Verification

Added:

- `scripts/verify_training_operators_windows.py`

The script performs real forward/backward checks for the training-relevant
operator stack.

Latest result:

```text
operator_verification_passed=13
operator_verification_failed=0
```

Passing checks:

- `production_operator_stack_imports`
- `flash_attn_bf16_causal_hdim128`
- `flash_attn_fp16_bf16_noncausal_hdim64_128`
- `liger_rms_norm`
- `liger_fused_add_rms_norm`
- `liger_swiglu`
- `liger_rope`
- `liger_qwen2vl_mrope`
- `liger_fused_linear_cross_entropy`
- `qwen_linear_attention_chunk_bwd`
- `qwen_fla_fused_rms_norm_gated`
- `cpu_adamw`
- `gradient_bucket`

The Qwen linear attention training check used:

- `chunk_gated_delta_rule`
- bf16 `q/k/v`
- float32 gate tensor
- bf16 beta tensor
- `use_qk_l2norm_in_kernel=True`
- full backward through `q/k/v/g/beta`

## Qwen Linear Attention Training Rule

The current Transformers Qwen implementation chooses:

- `chunk_gated_delta_rule` for multi-token training / chunk inputs.
- `fused_recurrent_gated_delta_rule` for single-token recurrent-state use.

Local verification found:

- `chunk_gated_delta_rule` supports forward and backward on this Windows stack.
- `fused_recurrent_gated_delta_rule` imports and runs forward, but upstream raises
  `NotImplementedError` for backward.

Therefore:

- Training must use the chunk linear attention path.
- Recurrent linear attention is valid only for inference-style single-token
  state update unless upstream adds backward support.
- Production training must fail loudly if it cannot use the required chunk path.

## Requirements

`requirements-win.txt` now pins:

- `flash-linear-attention==0.3.1`

`causal-conv1d` remains a local patched Windows build instead of a plain PyPI
requirement because the project needs deterministic `sm_120` Windows build
behavior.

## Tests

Added:

- `tests/test_training_operators.py`

Result:

```text
.\.venv\Scripts\python.exe -m pytest tests\test_training_operators.py -q
... [100%]
```
