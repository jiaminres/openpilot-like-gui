# GUI VLA Training Memory Budget Draft

Date: 2026-06-08

Status: draft confirmed for logging by user.

## Scope

This log records the current GPU memory budget draft for training
`Qwen3.6-35B-A3B` plus the additional openpilot-like visual encoder.

The current plan excludes MTP from both training and inference.

## Model Facts

Local measured `Qwen3.6-35B-A3B` facts:

```text
total parameters: 35.952B
bf16/fp16 total weight size: 71.90 GB
main language backbone: 40 layers
```

Non-40-layer resident components considered here:

```text
Qwen native vision encoder
openpilot_like second vision encoder, large profile
token embedding
lm_head
small final/non-layer parameters
```

## Resident Non-Backbone Budget

Current resident GPU budget:

```text
non-backbone bf16 parameters + bf16 gradients = 7.74 GB
```

Baseline usable GPU memory:

```text
usable GPU memory = 31.00 GB
```

After resident non-backbone parameter and gradient budget:

```text
31.00 GB - 7.74 GB = 23.26 GB
remaining before activation budget = 23.26 GB
```

## Activation Budget Assumption

Base activation unit:

```text
U = batch_size x seq_len x hidden_size x bytes
hidden_size = 2048
bf16 bytes = 2
batch_size = 1
```

Per-layer activation estimate:

```text
16U per layer
```

Checkpoint granularity:

```text
2 main backbone layers per checkpoint segment
```

For 40 main backbone layers:

```text
activation peak ~= (ceil(40 / 2) + 1)U + 2 x 16U
                 = 21U + 32U
                 = 53U
```

Loss assumption:

```text
Only prediction/action target tokens compute logits loss.
Full-context vocab logits loss is not included.
```

Estimated main-backbone intermediate activations:

```text
16K context:
  U = 64 MiB
  53U ~= 3.47 GiB ~= 3.73 GB

32K context:
  U = 128 MiB
  53U ~= 6.63 GiB ~= 7.11 GB
```

Conservative activation reserve:

```text
activation reserve = 8.00 GB
```

After conservative activation reserve:

```text
23.26 GB - 8.00 GB = 15.26 GB
remaining after activation reserve = 15.26 GB
```

## Rotation CLI Names

Layer rotation window size:

```text
--train-layer-window-size
```

Meaning:

```text
Number of consecutive 40-layer main-backbone layers trained in one rotation.
```

Layer rotation steps:

```text
--train-layer-window-steps
```

Meaning:

```text
Number of optimizer steps before rotating to the next layer window.
```

Current default:

```text
--train-layer-window-steps 100
```

Gradient bucket layer capacity:

```text
--gradient-bucket-layers
```

Meaning:

```text
GPU gradient bucket capacity measured in main-backbone layers.
This does not mean every trainable layer in the current window owns a resident
GPU gradient tensor at the same time.
```

Constraints:

```text
--gradient-bucket-layers must be a multiple of 4
--gradient-bucket-layers must be >= 4
```

Reason:

```text
The Qwen3.6-35B-A3B main backbone repeats a 4-layer structure:
linear_attention
linear_attention
linear_attention
full_attention
```

Current 40-layer type distribution:

```text
linear_attention: 30 layers, 75%
full_attention:  10 layers, 25%
```

Layer type indices:

```text
linear_attention:
  0, 1, 2,
  4, 5, 6,
  8, 9, 10,
  12, 13, 14,
  16, 17, 18,
  20, 21, 22,
  24, 25, 26,
  28, 29, 30,
  32, 33, 34,
  36, 37, 38

full_attention:
  3, 7, 11, 15, 19, 23, 27, 31, 35, 39
```

Gradient bucket slot metadata:

```text
Each gradient bucket layer slot must record its layer type:
  linear_attention
  full_attention
```

This is required because gradient tensor layout, temporary workspace planning,
and scheduling pressure may differ between linear-attention and full-attention
layers.

Gradient bucket behavior:

```text
1. During backward, a layer that needs gradient storage requests a free GPU
   gradient bucket slot.

2. The layer writes or aliases its parameter gradients into that GPU bucket
   slot.

3. The gradient data is asynchronously copied D2H into a matching CPU mirror
   gradient bucket slot.

4. The CPU mirror slot must be free before D2H copy starts. "Free" means the
   previous gradient data in that CPU mirror slot has already completed its
   optimizer update.

5. After the GPU-to-CPU copy has completed, the GPU gradient bucket slot is
   marked free and can be reused by later backward layers.

6. If no GPU gradient bucket slot is free, backward blocks.

7. If no CPU mirror gradient bucket slot is free, D2H/slot-release blocks,
   which may indirectly block backward once GPU bucket slots are exhausted.
```

Example:

```text
--train-layer-window-size 8
--gradient-bucket-layers 4
```

Meaning:

```text
The current rotation trains 8 main-backbone layers, but GPU memory only reserves
gradient tensor capacity for 4 main-backbone layers at one time.
```

Backbone GPU residency chunk:

```text
--gpu-resident-chunk-layers
```

Meaning:

```text
Maximum main-backbone parameter materialization chunk size, measured in layers.
```

This applies to both trainable and non-trainable main-backbone layers:

```text
The 40 main-backbone layers do not permanently reside on GPU.
They are streamed/prefetched between CPU memory and GPU memory.
```

Example:

```text
--gpu-resident-chunk-layers 4
```

Meaning:

```text
Each materialize/evict unit may contain up to 4 main-backbone layers.
```

Current default:

```text
--gpu-resident-chunk-layers 4
```

Forward scheduling concept:

```text
When computing a resident chunk:
  materialize up to --gpu-resident-chunk-layers
  run those layers
  evict the chunk when it is no longer needed

The last chunk may be shorter.
```

Backward scheduling concept:

```text
During checkpoint recompute, a larger checkpoint segment may be replayed through
multiple smaller GPU-resident chunks.
```

Checkpoint recompute segment:

```text
--checkpoint-recompute-layers
```

Meaning:

```text
Autograd checkpoint segment size, measured in main-backbone layers.
Backward can rerun this many layers instead of storing all intermediate
activations from the original forward pass.
```

Example:

```text
--gpu-resident-chunk-layers 1
--checkpoint-recompute-layers 4
```

Meaning:

```text
One checkpoint segment covers 4 backbone layers.
That segment is internally executed as four 1-layer materialization chunks.
```

Gradient accumulation:

```text
--gradient-accumulation-steps
```

Meaning:

```text
Number of micro steps accumulated before optimizer update.
```

Current default:

```text
--gradient-accumulation-steps 1
```

## CLI Concept Boundaries

The following four CLI parameters are distinct and must not be conflated:

```text
--train-layer-window-size
```

Controls:

```text
Which/how many main-backbone layers are trainable in the current rotation.
```

Does not control:

```text
How many layer parameters are resident on GPU.
How many layer gradients are resident on GPU.
```

```text
--gpu-resident-chunk-layers
```

Controls:

```text
How many main-backbone layers are materialized as one GPU residency chunk.
```

Does not control:

```text
Which layers are trainable.
How many layer gradient tensors can exist on GPU.
How many layers are grouped into one checkpoint recompute segment.
```

```text
--checkpoint-recompute-layers
```

Controls:

```text
How many main-backbone layers are grouped into one autograd checkpoint segment.
```

Does not control:

```text
Which layers are trainable.
How many layer parameters are materialized per GPU chunk.
How many layer gradient tensors can exist on GPU.
```

```text
--gradient-bucket-layers
```

Controls:

```text
How many main-backbone layers' gradient tensors may occupy GPU gradient bucket
space at the same time.
```

Does not control:

```text
Which layers are trainable.
How many layer parameters are resident on GPU.
```

Example combined configuration:

```text
--train-layer-window-size 8
--gpu-resident-chunk-layers 4
--checkpoint-recompute-layers 4
--gradient-bucket-layers 4
--gradient-accumulation-steps 1
```

Interpretation:

```text
8 main-backbone layers are trainable in the current rotation.
Backbone parameters are materialized in chunks of at most 4 layers.
Checkpointed recompute runs in segments of at most 4 layers.
At most 4 main-backbone layers' gradients are resident in GPU gradient buckets
at once.
Gradients are not accumulated across multiple micro steps in the initial
configuration.
```

Implementation note:

```text
--backbone-prefetch-layers is retained only as a deprecated compatibility alias.
If used, it fills both --gpu-resident-chunk-layers and
--checkpoint-recompute-layers when the new arguments are not supplied.
```

## Current Open Items

Remaining open items:

```text
1. Exact Windows CUDA/C++ extension implementation for required kernels.
2. Exact linear-attention kernel compatibility with the selected Qwen variant.
3. Detached/prefilled-context training correctness validation.
4. Deployment-time mixed GPTQ/bf16 loader validation.
```

## CPU Memory Storage Rules

Host-side memory baseline:

```text
total system memory planning target = 160 GB
training process is planned to run on Windows, not inside WSL
usable pinned host memory observed/expected ~= 50-60 GB
```

Parameter storage rule:

```text
40 main-backbone bf16 parameters are stored in host memory.
Non-backbone bf16 parameters are resident on GPU and are not additionally
mirrored in host memory for this budget.
```

Precision rule:

```text
main/master parameters: bf16
GPU gradients: bf16
CPU mirror gradient bucket: bf16
optimizer state: fp32 AdamW m/v
weight_decay: 0
```

Optimizer state rule:

```text
Only the currently trainable main-backbone layer window owns fp32 Adam m/v
optimizer state.
Non-backbone trainable parameters own fp32 Adam m/v optimizer state.
Frozen/non-window main-backbone layers do not own optimizer state.
```

Gradient bucket buffering rule:

```text
CPU mirror gradient bucket uses single buffering.
No double buffering is assumed.
```

Single buffering means:

```text
One CPU mirror bucket is used for D2H gradient transfer and CPU optimizer
update. A bucket slot cannot receive new gradient data until the previous data
in that slot has completed optimizer update and the slot is marked free.
```

## Candidate CPU Memory Budgets

Shared fixed terms:

```text
40-layer main-backbone bf16 host parameters: 67.29 GB
non-backbone fp32 Adam m/v optimizer state: 15.49 GB
CPU mirror gradient bucket, 4 layers bf16: 6.73 GB
```

### Candidate A

```text
--train-layer-window-size 5
--gradient-bucket-layers 4
```

Main-backbone optimizer state:

```text
5-layer train window fp32 Adam m/v: ~33.66 GB
```

Estimated CPU memory:

```text
67.29 GB + 33.66 GB + 15.49 GB + 6.73 GB
= 123.17 GB
```

Remaining system memory from 160 GB target:

```text
160 GB - 123.17 GB = 36.83 GB
```

### Candidate B

```text
--train-layer-window-size 6
--gradient-bucket-layers 4
```

Main-backbone optimizer state:

```text
6-layer train window fp32 Adam m/v: ~40.35 GB
```

Estimated CPU memory:

```text
67.29 GB + 40.35 GB + 15.49 GB + 6.73 GB
= 129.86 GB
```

Remaining system memory from 160 GB target:

```text
160 GB - 129.86 GB = 30.14 GB
```

Current interpretation:

```text
window=5 is the safer memory tier.
window=6 is the higher-throughput tier with less CPU headroom.
Both candidates keep --gradient-bucket-layers fixed at 4.
```

Current selected training tier:

```text
--train-layer-window-size 6
--train-layer-window-steps 100
--gradient-bucket-layers 4
--gpu-resident-chunk-layers 4
--checkpoint-recompute-layers 4
--gradient-accumulation-steps 1
```

Layer-window rotation policy:

```text
stride = --train-layer-window-size
```

With the current selected window size:

```text
0-5
6-11
12-17
18-23
24-29
30-35
36-39
```

Interpretation:

```text
The rotation walks forward through the 40 main-backbone layers by simple
non-overlapping windows. The last window may contain fewer than 6 layers.

Each window trains for --train-layer-window-steps optimizer steps before moving
to the next window.
```

## QAT Scope

Confirmed QAT direction:

```text
Only routed MoE expert parameters are quantization-aware trained.
Non-MoE parameters remain bf16.
```

Motivation:

```text
The storage bottleneck is routed MoE expert parameters, not the active
non-MoE backbone.

Inference uses roughly:
  non-MoE active path ~= 3B params
  active MoE expert path ~= 1B params

But routed MoE experts occupy most stored parameters:
  main 40-layer routed experts ~= 32.21B params
  bf16/fp16 size ~= 64.42 GB
```

Expected deployment memory effect:

```text
main 40-layer routed experts int4:
  raw int4 ~= 16.11 GB
  with scales/metadata ~= 16.5-17.5 GB, approximate

non-MoE / vision / embedding / lm_head bf16:
  kept bf16
```

Latency target rationale:

```text
The target desktop automation loop only needs roughly one action instruction
every 100-200 ms.

For RTX 5090-class hardware, a roughly 3B non-MoE active path is not expected
to be the main latency bottleneck. Therefore the first quantization target is
stored MoE expert memory, not all non-MoE compute.
```

QAT target modules:

```text
main 40-layer routed experts only:
  model.language_model.layers.*.mlp.experts.gate_up_proj
  model.language_model.layers.*.mlp.experts.down_proj
```

QAT quantization format:

```text
W4A16
weight: int4 fake quantization
activation: bf16
group_size: 128
symmetric: true
group axis: Linear input/K dimension
granularity: independent per routed expert weight matrix
target: routed MoE experts only
```

Not targeted by QAT in the current plan:

```text
attention / linear attention projections
router gate
shared_expert
LayerNorm
embedding
lm_head
Qwen native vision encoder
openpilot_like second vision encoder
MTP
```

Training-time QAT behavior:

```text
CPU bf16 expert master weight
-> prefetch current expert/layer to GPU
-> forward uses temporary fake-int4 expert weight
-> backward returns gradient to bf16 master weight path
-> gradient is copied through GPU/CPU gradient bucket flow
-> CPU optimizer updates bf16 master weight
```

QDQ/STE rule:

```text
QDQ = Quantize-DeQuantize fake quantization.
STE = Straight-Through Estimator used so the fake-quantized forward path can
still return useful gradients to the bf16 master-weight path.
```

QAT tensor materialization rule:

```text
Do not keep fake-quantized expert tensors resident across layers.
Fake quantization is materialized only for the current computation and released
after use.
```

In-place GPU working-copy rule:

```text
The CPU bf16 master weight is never overwritten by quantized or dequantized
data.

The H2D-loaded GPU working copy for the current layer/expert may be quantized
and dequantized in-place, because it is temporary forward state.

Do not keep a second full-layer dequantized workspace unless a specific kernel
requires it.

Checkpoint recomputation must start from the CPU bf16 master weight or a clean
GPU working copy, then apply QDQ exactly once. Never apply QDQ again to an
already-QDQ-mutated working copy.
```

Autograd requirement:

```text
Even if the GPU working copy is QDQ-mutated in-place, the implementation must
preserve a valid gradient path or explicit gradient association back to the CPU
bf16 master parameter. This can be done with a custom autograd Function, STE
wrapper, or an equivalent manual gradient handoff.
```

Deployment path:

```text
1. Train with bf16 master expert weights and routed-expert-only QAT.
2. Save bf16 checkpoint.
3. Run post-training GPTQ/int4 export only for routed expert weights.
4. Keep non-MoE weights bf16.
5. Deploy mixed checkpoint in SGLang or a patched SGLang loader.
```

Open deployment validation:

```text
Verify whether SGLang can directly load a mixed checkpoint where only routed
experts are GPTQ/int4 and all other modules remain bf16.

If not supported directly, implement a local loader/quantization patch that
replaces only routed expert Linear paths with the selected int4 execution path.
```

Deployment note:

```text
Deployment and mixed GPTQ/bf16 SGLang loading are deferred.
The current document focuses on the training plan only.
```

## Training Kernel Source Policy

Confirmed training framework:

```text
Standard PyTorch training on Windows.
```

This does not require every performance-critical kernel to be implemented by
PyTorch native eager ops.

Kernel source policy:

```text
PyTorch provides:
  module orchestration
  autograd integration
  optimizer scheduling
  tensor lifecycle control

Performance-critical kernels may be borrowed, adapted, or reimplemented from:
  vLLM
  SGLang
  FlashInfer
  torchao
  Triton reference kernels
  custom CUDA/C++ extensions
```

Windows portability policy:

```text
If a required kernel already has CUDA/C++ source, it can be ported into a
Windows-compatible PyTorch extension.

If a required kernel is written in Triton, an equivalent CUDA/C++ kernel can be
implemented when needed.
```

Confirmed porting assumption:

```text
vLLM Triton implementations are acceptable as reference implementations.
When a required Triton kernel is not directly usable on the target Windows
training stack, implement an equivalent CUDA/C++ PyTorch extension.
```

Priority kernel areas:

```text
1. full_attention training kernel
2. linear_attention training kernel
3. MoE routing / dispatch / grouped expert GEMM
4. routed-expert fake-int4 QAT kernel
5. CPU<->GPU parameter prefetch and gradient D2H copy helpers
```

Confirmed initial kernel preference:

```text
linear_attention training kernel: first borrow/port from vLLM where possible
```

Initial correctness policy:

```text
When possible, first implement a PyTorch eager fallback for correctness.
Then replace bottlenecks with borrowed/adapted CUDA kernels.
```

## Host Pinned Memory Placement Rule

Current host parameter placement rule:

```text
Main-backbone parameters are stored in host memory.
Pinned memory is assigned from the beginning of the backbone layer order.
Continue assigning layers to pinned memory until the pinned-memory budget is
exhausted.
Remaining layers stay in pageable host memory.
```

Rationale:

```text
The host copy is the main-backbone parameter store, so pinned/pageable placement
does not change parameter ownership. It only affects transfer speed.
```

## Training Sample / Loss Mask Assumption

Current training sample assumption:

```text
ordinary text pair format + loss mask
```

Loss mask rule:

```text
Only masked target/prediction tokens contribute logits loss.
Context tokens do not contribute logits loss.
```

Initial sequence setting:

```text
max_context_tokens = 32768
max_target_loss_tokens_per_step = 1024
micro_batch_size = 1
```

Segmented target training rule:

```text
Training proceeds over target/loss tokens in 1K-token chunks.
Already-prefilled context may be retained as KV/cache state and extended
chunk by chunk.
```

Gradient scope rule:

```text
The already-prefilled historical context does not need to recompute gradients.
Only the current target/loss chunk participates in the current backward pass.
```

Important caveat:

```text
This is detached/prefilled-context training. It is not full end-to-end
backpropagation through all previous context tokens.
```

## Verified Qwen Backward Smoke Baselines

The following baselines were verified on Windows with RTX 5090 using the local
Qwen3.6-35B-A3B checkpoint.

Single-layer backward smoke:

```text
mode: qwen single-layer-backward-smoke
seq_len: 4
batch_size: 1

layer 0:
  type: linear_attention
  materialized_params: 842700992
  gradient_tensors: 18
  gradient_params: 842700992
  cpu_adamw_state: 6.7416 GB
  cuda_peak_allocated: 3.8499 GB
  cuda_allocated_after_close: 0.0170 GB

layer 3:
  type: full_attention
  materialized_params: 836246016
  gradient_tensors: 15
  gradient_params: 836246016
  cpu_adamw_state: 6.6900 GB
  cuda_peak_allocated: 3.8370 GB
  cuda_allocated_after_close: 0.0170 GB
```

Two-layer window backward smoke:

```text
mode: qwen window-backward-smoke
window_size: 2
train_window_index: 1
layer_indices: 2, 3
layer_types: linear_attention, full_attention
seq_len: 4
batch_size: 1

materialized_params: 1678947008
gradient_slots: 2
gradient_tensors: 33
gradient_params: 1678947008
cpu_adamw_state: 13.4316 GB
cuda_peak_allocated: 6.7330 GB
cuda_allocated_after_close: 0.0170 GB
```

Confirmed training rule:

```text
After loss.backward(), gradients must be copied into the CPU gradient bucket
and model .grad tensors must be cleared before window eviction.
CPU AdamW state must not hold GPU parameter references.
Window-local PyTorch optimizers must call release_optimizer_references before
their parameters are evicted.
```

Verified short-sequence training-step smoke:

```text
mode: qwen train-step-smoke
window_size: 2
train_window_index: 17
train_layers: 34, 35
train_layer_types: linear_attention, full_attention
prefix_windows: 17
suffix_windows: 2
seq_len: 4
batch_size: 1

non_backbone_materialized_params: 1482558192
train_window_params: 1678947008
gradient_slots: 2
gradient_tensors: 33
gradient_params: 1678947008
cpu_update_params: 1678947008
cpu_adamw_state: 13.4316 GB
cuda_peak_allocated: 10.8060 GB
cuda_allocated_after_close: 0.0170 GB
```

Confirmed short-sequence training step order:

```text
1. Load non-backbone resident weights.
2. Run prefix windows with no_grad and evict each prefix window.
3. Keep the train window resident and run it with autograd.
4. Run suffix windows through checkpointed dynamic materialize/recompute.
5. Compute final norm + lm_head loss for the current target token.
6. Backward through suffix recompute into the train window.
7. Copy train-window gradients to CPU buckets and clear model .grad.
8. Apply CPU AdamW to CPU master params.
9. Reload updated train-window params once.
10. Evict train window and non-backbone weights.
```

Verified repeated short-sequence training loop smoke:

```text
mode: qwen train-loop-smoke
window_size: 2
train_window_index: 17
train_layers: 34, 35
train_layer_types: linear_attention, full_attention
steps: 2
seq_len: 4
batch_size: 1

losses: 17.125, 6.84375
cpu_adamw_steps: 1, 2
non_backbone_materialized_params: 1482558192
train_window_params: 1678947008
gradient_slots_per_step: 2, 2
gradient_params: 1678947008
cpu_adamw_state: 13.4316 GB
cuda_peak_allocated: 10.8061 GB
cuda_allocated_after_close: 0.0170 GB
```

Confirmed loop rule:

```text
The train window remains resident across loop steps.
The train-window CPU master store and CPU AdamW state persist across loop steps.
Prefix and suffix windows remain transient and are loaded/evicted per step.
```

## 2026-06-08 Qwen Text-Pair Batch Training Smoke

The short Qwen training-step and training-loop probes now use the project
`GuiTextPairBatch` format instead of ad-hoc synthetic final-token targets.

Training batch rule:

```text
input_ids:       context tokens + target tokens
labels:          -100 for context/pad tokens, target ids for supervised tokens
attention_mask:  1 for real tokens, 0 for pad tokens
loss:            causal LM loss after shifting logits and labels
```

This preserves the production supervision semantics:

```text
context tokens are visible but not supervised.
target tokens are supervised through the shifted causal LM objective.
pad tokens are ignored.
```

Verified repeated short-sequence training loop smoke after this change:

```text
mode: qwen train-loop-smoke
window_size: 2
train_window_index: 17
train_layers: 34, 35
train_layer_types: linear_attention, full_attention
steps: 2
seq_len: 4
batch_size: 1

losses: 11.875, 5.8125
cpu_adamw_steps: 1, 2
non_backbone_materialized_params: 1482558192
train_window_params: 1678947008
gradient_slots_per_step: 2, 2
gradient_params: 1678947008
cpu_adamw_state: 13.4316 GB
cuda_peak_allocated: 10.8076 GB
cuda_allocated_after_close: 0.0170 GB
```

Validation:

```text
pytest: 87 passed
```

## 2026-06-08 JSONL Text-Pair Dataset Entry

Added the first production-oriented text-pair dataset entrypoint:

```text
format: JSONL
required fields:
  context_ids: list[int]
  target_ids: list[int]
optional fields:
  metadata: object
```

Packing behavior:

```text
TextPairBatchCycler builds deterministic training batches from samples.
Long target sequences are split into max_target_loss_tokens chunks.
Each sample in a micro-batch can use an independent target_chunk_start.
Context tokens are retained up to max_context_tokens after reserving target space.
```

CLI entry:

```text
--text-pair-jsonl <path>
--dataset-limit <N>
```

When `--text-pair-jsonl` is not provided, Qwen smoke probes keep using the
internal synthetic short sample. When it is provided, `train-step-smoke` and
`train-loop-smoke` use JSONL-backed `GuiTextPairBatch` samples.

Verified real Qwen JSONL training loop smoke:

```text
mode: qwen train-loop-smoke
batch_source: jsonl
dataset: tests/fixtures/qwen_text_pair_smoke.jsonl
max_context_tokens: 4
max_target_loss_tokens: 2
micro_batch_size: 1
window_size: 2
train_window_index: 17
train_layers: 34, 35
train_layer_types: linear_attention, full_attention
steps: 2
seq_len: 4

losses: 11.875, 5.8125
cpu_adamw_steps: 1, 2
non_backbone_materialized_params: 1482558192
train_window_params: 1678947008
gradient_slots_per_step: 2, 2
gradient_params: 1678947008
cpu_adamw_state: 13.4316 GB
cuda_peak_allocated: 10.8076 GB
cuda_allocated_after_close: 0.0170 GB
gpu_after_process: 1377 MiB used, 30811 MiB free
```

Validation:

```text
pytest: 95 passed
```

Added dataset preflight inspection:

```text
mode: qwen dataset-inspect
required: --text-pair-jsonl <path>
purpose: validate JSONL loading, text-pair packing, target chunking, and first
         batch tensor shapes before loading the 35B model.
```

Verified command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode dataset-inspect \
  --text-pair-jsonl tests/fixtures/qwen_text_pair_smoke.jsonl \
  --max-context-tokens 4 \
  --max-target-loss-tokens 2 \
  --micro-batch-size 1 \
  --device cpu
```

Observed:

```text
qwen_backend_mode=dataset-inspect
qwen_dataset_records=2
qwen_dataset_target_chunks=2
qwen_dataset_first_batch_input_shape=(1, 4)
qwen_dataset_first_batch_label_shape=(1, 4)
qwen_dataset_first_batch_attention_shape=(1, 4)
qwen_dataset_first_batch_context_lengths=(2,)
qwen_dataset_first_batch_target_lengths=(2,)
qwen_dataset_first_batch_target_chunk_starts=(0,)
qwen_dataset_inspect=ok
```

Validation:

```text
pytest: 98 passed
```

## 2026-06-08 Qwen Window Checkpoint And Resume

Added Qwen train-window checkpoint support for the CPU-resident training path.

Checkpoint contents:

```text
format: guipilot.qwen_window_training
version: 1
metadata:
  model_path
  train_window_index
  window_size
  layer_indices
  layer_types
  global_step
  losses
  dtype
  batch_source
  parameter_names
  optimizer_names
parameter_store:
  CPU master tensors for the active train window
optimizer:
  CPU AdamW step, config, exp_avg, exp_avg_sq
```

Resume rule:

```text
--resume-from points to a Qwen window checkpoint.
--max-steps is treated as target global step count.
If checkpoint global_step is 1 and --max-steps is 2, resume runs one more step.
After loading CPU master tensors, the active train window is reloaded to GPU.
```

Save rule:

```text
--checkpoint-interval 0 keeps the current no-checkpoint smoke behavior.
When --checkpoint-interval N is positive, train-loop-smoke writes a checkpoint
after every global step divisible by N into --output-dir.
```

The default remains no checkpoint to avoid accidentally writing very large
files. A real two-layer Qwen checkpoint includes both bf16 CPU master parameters
and fp32 AdamW states, so it can be close to 20 GB for the verified 2-layer
window.

Verified unit checkpoint roundtrip:

```text
CPU master parameter tensor is restored.
CPU AdamW step and moment tensors are restored.
Window mismatch is rejected during resume.
Checkpoint files are written atomically through a temporary file and rename.
```

Verified real Qwen default path after adding checkpoint support:

```text
mode: qwen train-loop-smoke
batch_source: jsonl
checkpoint_interval: 0
checkpoint_paths: []
train_window_index: 17
window_size: 2
train_layers: 34, 35
steps: 2
start_step: 0
end_step: 2
losses: 11.875, 5.8125
cuda_peak_allocated: 10.8076 GB
cuda_allocated_after_close: 0.0170 GB
gpu_after_process: 1382 MiB used, 30806 MiB free
```

Validation:

```text
pytest: 101 passed
```

Checkpoint metadata sidecar:

```text
Every saved Qwen window checkpoint also writes:
  <checkpoint>.metadata.json

The sidecar contains only lightweight metadata:
  format
  version
  checkpoint_path
  model_path
  train_window_index
  window_size
  layer_indices
  layer_types
  global_step
  losses
  dtype
  batch_source
  parameter_names
  optimizer_names
  parameter_count
  optimizer_state_tensors
  optimizer_state_numel
```

Purpose:

```text
Inspect checkpoint identity, step, window, loss history, and expected state size
without loading a multi-GB torch checkpoint.
```

Validation:

```text
checkpoint sidecar unit test: passed
pytest: 101 passed
```

## 2026-06-08 Qwen Train Loop Metrics JSONL

Added structured per-step metrics for the Qwen train-loop path.

CLI entry:

```text
--metrics-jsonl <path>
```

When the path is omitted, no metrics file is written. When provided,
`train-loop-smoke` writes one JSONL record after each completed global step.

Metrics record schema:

```text
schema: guipilot.training_metrics
version: 1
time_unix
run
step
loss
metrics:
  batch_source
  train_window_index
  window_size
  layer_indices
  layer_types
  seq_len
  batch_size
  step_seconds
  cpu_optimizer_step
  cpu_update_tensors
  cpu_update_params
  gradient_slots
  gradient_tensors
  gradient_params
  checkpoint_path
  cuda_allocated_bytes
  cuda_peak_allocated_bytes
```

Append rule:

```text
fresh run:  overwrite metrics file
resume run: append to existing metrics file
```

Verified real Qwen metrics command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode train-loop-smoke \
  --train-window-index 17 \
  --qwen-backward-window-size 2 \
  --text-pair-jsonl tests/fixtures/qwen_text_pair_smoke.jsonl \
  --max-context-tokens 4 \
  --max-target-loss-tokens 2 \
  --micro-batch-size 1 \
  --max-steps 2 \
  --metrics-jsonl outputs/train/qwen-loop-smoke-metrics.jsonl \
  --device cuda
```

Observed:

```text
qwen_train_loop_batch_source=jsonl
qwen_train_loop_start_step=0
qwen_train_loop_end_step=2
qwen_train_loop_losses=[11.875, 5.8125]
qwen_train_loop_checkpoints=[]
qwen_train_loop_metrics_jsonl=outputs/train/qwen-loop-smoke-metrics.jsonl
qwen_cuda_peak_allocated_gb=10.8076
qwen_cuda_allocated_after_close_gb=0.0170
gpu_after_process: 1376 MiB used, 30812 MiB free
```

Parsed metrics:

```text
record_count: 2
step 1 loss 11.875 window 17 grad_params 1678947008 checkpoint None
step 2 loss 5.8125 window 17 grad_params 1678947008 checkpoint None
```

Validation:

```text
pytest: 104 passed
```

## 2026-06-08 Formal Qwen Train-Window Mode

Added the first non-smoke Qwen training CLI mode:

```text
--backend qwen --qwen-mode train-window
```

Scope:

```text
This mode trains one selected backbone window.
It reuses the verified Qwen window training path, but no longer presents the
entrypoint as a smoke probe.
Full multi-window rotation is still a later step.
```

Required:

```text
--text-pair-jsonl <path>
```

Metrics:

```text
--metrics-jsonl <path> can be provided explicitly.
If omitted, train-window writes:
  <output_dir>/qwen-train-window-<window_index>-metrics.jsonl
```

The metrics run name is:

```text
qwen_train_window
```

Verified real Qwen train-window command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode train-window \
  --train-window-index 17 \
  --qwen-backward-window-size 2 \
  --text-pair-jsonl tests/fixtures/qwen_text_pair_smoke.jsonl \
  --max-context-tokens 4 \
  --max-target-loss-tokens 2 \
  --micro-batch-size 1 \
  --max-steps 2 \
  --metrics-jsonl outputs/train/qwen-train-window-smoke-metrics.jsonl \
  --device cuda
```

Observed:

```text
qwen_backend_mode=train-window
qwen_train_window_dataset=tests/fixtures/qwen_text_pair_smoke.jsonl
qwen_train_window_start_step=0
qwen_train_window_end_step=2
qwen_train_window_index=17
qwen_train_window_size=2
qwen_train_window_layer_indices=(34, 35)
qwen_train_window_layer_types=('linear_attention', 'full_attention')
qwen_train_window_losses=[11.875, 5.8125]
qwen_train_window_checkpoints=[]
qwen_train_window_metrics_jsonl=outputs/train/qwen-train-window-smoke-metrics.jsonl
qwen_train_window_gradient_params=1678947008
qwen_cpu_optimizer_state_gb=13.4316
qwen_cuda_peak_allocated_gb=10.8076
qwen_cuda_allocated_after_close_gb=0.0170
qwen_train_window=ok
gpu_after_process: 1376 MiB used, 30812 MiB free
```

Parsed metrics:

```text
record_count: 2
run qwen_train_window step 1 loss 11.875 window 17
run qwen_train_window step 2 loss 5.8125 window 17
```

Validation:

```text
pytest: 106 passed
```

## 2026-06-08 Formal Qwen Train-Schedule Mode

Added the first schedule-level Qwen training CLI mode:

```text
--backend qwen --qwen-mode train-schedule
```

Purpose:

```text
Rotate through one or more training windows using the configured layer schedule.
This is the first step beyond single-window training.
```

Window selection:

```text
window size:        --train-layer-window-size
steps per window:  --train-layer-window-steps
start window:      --train-window-index
window count:      --train-window-count
```

Required:

```text
--text-pair-jsonl <path>
```

Metrics:

```text
--metrics-jsonl <path> can be provided explicitly.
If omitted, train-schedule writes:
  <output_dir>/qwen-train-schedule-metrics.jsonl

All selected windows append to the same metrics file.
Each metrics record includes train_window_index.
The metrics run name is qwen_train_schedule.
```

Checkpoint rule:

```text
--checkpoint-interval N writes per-window checkpoints into --output-dir.
Checkpoint filenames already include train_window_index and global step.
```

Verified real Qwen train-schedule command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode train-schedule \
  --train-layer-window-size 2 \
  --train-layer-window-steps 2 \
  --train-window-index 17 \
  --train-window-count 1 \
  --text-pair-jsonl tests/fixtures/qwen_text_pair_smoke.jsonl \
  --max-context-tokens 4 \
  --max-target-loss-tokens 2 \
  --micro-batch-size 1 \
  --metrics-jsonl outputs/train/qwen-train-schedule-smoke-metrics.jsonl \
  --device cuda
```

Observed:

```text
qwen_backend_mode=train-schedule
qwen_train_schedule_start_window_index=17
qwen_train_schedule_window_count=1
qwen_train_schedule_window_indices=(17,)
qwen_train_schedule_steps_per_window=2
qwen_train_schedule_metrics_jsonl=outputs/train/qwen-train-schedule-smoke-metrics.jsonl
qwen_train_schedule_checkpoints=[]
qwen_train_schedule_losses_by_window=[[11.875, 5.8125]]
qwen_train_schedule_cuda_peak_allocated_gb=10.8076
qwen_train_schedule=ok
gpu_after_process: 1380 MiB used, 30808 MiB free
```

Parsed metrics:

```text
record_count: 2
run qwen_train_schedule step 1 loss 11.875 window 17
run qwen_train_schedule step 2 loss 5.8125 window 17
```

Validation:

```text
pytest: 109 passed
```

## 2026-06-08 Train-Schedule Resume Discovery

Added schedule-level resume discovery based on lightweight checkpoint sidecars.

Checkpoint discovery:

```text
scan directory:
  qwen-window-<window_index>-step-*.pt.metadata.json

filter by:
  train_window_index
  window_size
  layer_indices

select:
  highest global_step
```

Resume behavior:

```text
if no checkpoint exists for a selected window:
  train the window from step 0

if latest checkpoint global_step < train_layer_window_steps:
  resume that window from the checkpoint

if latest checkpoint global_step >= train_layer_window_steps:
  skip that window
```

CLI:

```text
--backend qwen --qwen-mode train-schedule --resume-from <checkpoint_dir>
```

Result fields added:

```text
skipped_window_indices
resumed_checkpoint_paths
```

Validation:

```text
unit: checkpoint sidecar metadata loading
unit: latest checkpoint discovery by sidecar
unit: train_qwen_schedule skips completed windows
unit: train_qwen_schedule resumes partial windows
unit: train-schedule CLI passes --resume-from as resume_checkpoint_dir
pytest: 111 passed
```

Dry-run command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode train-schedule \
  --train-layer-window-size 2 \
  --train-layer-window-steps 2 \
  --train-window-index 17 \
  --train-window-count 1 \
  --text-pair-jsonl tests/fixtures/qwen_text_pair_smoke.jsonl \
  --max-context-tokens 4 \
  --max-target-loss-tokens 2 \
  --micro-batch-size 1 \
  --resume-from outputs/train \
  --dry-run \
  --device cpu
```

This turn did not write a real multi-GB Qwen checkpoint. The resume discovery
path is covered through sidecar-level tests; real checkpoint resume should be
run deliberately when disk budget is available.

## 2026-06-08 Qwen Schedule Inspect Preflight

Timestamp:

```text
2026-06-08 18:34:23 +08:00
```

Added a non-training preflight mode:

```text
--backend qwen --qwen-mode schedule-inspect
```

Purpose:

```text
print selected training windows
print layer ranges for each window
print resume/skip/train action for each window
print checkpoint step and remaining steps when a sidecar exists
avoid loading the 35B model before schedule correctness is checked
```

Action meanings:

```text
train:
  no matching checkpoint sidecar was found; start this window from step 0

resume:
  checkpoint sidecar exists and global_step < train_layer_window_steps

skip_completed:
  checkpoint sidecar exists and global_step >= train_layer_window_steps
```

Validated command:

```text
python scripts/train_gui_vla.py \
  --backend qwen \
  --qwen-mode schedule-inspect \
  --train-layer-window-size 2 \
  --train-layer-window-steps 2 \
  --train-window-index 17 \
  --train-window-count 1 \
  --resume-from outputs/train \
  --device cpu
```

Observed output:

```text
qwen_schedule_inspect_window_indices=(17,)
qwen_schedule_window_plan=index:17,layers:34-35,action:train,checkpoint_step:0,remaining_steps:2,checkpoint:None
qwen_schedule_inspect=ok
```

Validation:

```text
targeted: 28 passed
full pytest: 113 passed
gpu after validation: RTX 5090, 1376 MiB used, 30812 MiB free
```

## 2026-06-08 Production Preflight And Checkpoint Integrity

Timestamp:

```text
2026-06-08 18:43:23 +08:00
```

Preflight entry:

```text
python scripts/preflight.py
```

Implemented checks:

```text
project_local_venv:
  default requires Python executable under <project>/.venv
  --allow-external-python disables this requirement

cuda_free_vram:
  --min-free-vram-gb N can require a minimum free VRAM budget

qwen_linear_attention_fast_path:
  reports flash-linear-attention and causal-conv1d availability
  default is advisory
  --require-fast-linear-attention makes missing fast path a failure

qwen_local_files:
  checks config, tokenizer, and safetensors index presence

tokenizer_extension:
  checks final GUI vocab size and GUI frame memory pad token id

safetensors_manifest:
  checks shard count, tensor count, total params, and QAT target tensors

safetensors_selective_load:
  loads one bf16 tensor from safetensors without loading the full model

model_meta:
  builds final openpilot-like + Qwen graph on meta device
```

Current full preflight result:

```text
overall: ok
project_local_venv: ok
torch_cuda: ok, torch 2.10.0+cu130, CUDA 13.0, RTX 5090
cuda_free_vram: ok, required 20.0 GB, observed about 30.2 GB
qwen_linear_attention_fast_path: ok, flash_linear_attention=False, causal_conv1d=False, required=False
tokenizer_extension: ok, tokenizer_len=252926, frame_memory_pad_id=248349
safetensors_manifest: ok, tensor_count=1045, shard_count=26
model_meta: ok, layer_windows=['0-5', '6-11', '12-17', '18-23', '24-29', '30-35', '36-39']
```

Important operational note:

```text
Qwen linear-attention fast path is not installed yet.
Correctness is not blocked because transformers falls back to torch implementation.
Long-context training speed remains a risk until fast kernels are installed or ported.
```

Checkpoint integrity hardening:

```text
find_latest_qwen_window_training_checkpoint now fails fast when:
  a matching .metadata.json sidecar exists
  but the referenced .pt checkpoint file is missing

metadata loader now recovers a stale relative checkpoint_path when:
  the .pt file exists next to the sidecar
```

Validation:

```text
unit: preflight quick JSON inside project .venv
unit: preflight fails outside project .venv
unit: preflight strict fast-linear-attention failure
unit: checkpoint orphan sidecar failure
unit: stale relative checkpoint path resolves to sibling checkpoint
targeted checkpoint/schedule/CLI: 30 passed
full pytest: 118 passed
gpu after validation: RTX 5090, 1521 MiB used, 30667 MiB free
```

## 2026-06-08 GUI Action Token Replay Loop

Timestamp:

```text
2026-06-08 18:53:38 +08:00
```

Implemented the first Qwen-token action execution loop:

```text
GUI action token ids
  -> parse_gui_action_tokens
  -> GuiActionTokenController
  -> NativeActionGuard safety clamp
  -> GuiControl
  -> DryRunKeyboardMouseExecutor
```

New runtime entry:

```text
python scripts/replay_gui_action_tokens.py
```

Supported inputs:

```text
--token-id <absolute_token_id>
--token-offset <gui_token_offset>
--token-file <file containing JSON array or comma/whitespace separated token ids>
```

Control semantics added:

```text
GuiControl.abs_x_norm / abs_y_norm:
  normalized absolute pointer target from abs_x/abs_y action tokens

GuiControl.keys_down:
  desired held keyboard state for this action step

GuiControl.mouse_buttons_down:
  desired held mouse-button state for this action step

GuiControl.release_all:
  release all held keyboard and mouse buttons

GuiControl.scroll_x:
  horizontal wheel action token support
```

Dry-run executor is now stateful:

```text
first step with held key/button:
  KEY_DOWN ...
  MOUSE_DOWN ...

next step without them:
  KEY_UP ...
  MOUSE_UP ...

release_all:
  releases all tracked held states and emits RELEASE_ALL
```

Validated command:

```text
python scripts/replay_gui_action_tokens.py \
  --max-mouse-delta 20 \
  --token-offset 11 \
  --token-offset 27 \
  --token-offset 4399 \
  --token-offset 34 \
  --token-offset 13 \
  --token-offset 43 \
  --token-offset 14 \
  --token-offset 16 \
  --token-offset 164 \
  --token-offset 17 \
  --token-offset 2757 \
  --token-offset 3753 \
  --token-offset 21 \
  --token-offset 28 \
  --token-offset 12
```

Observed output:

```text
control[0]=mode=POINT abs=(None,None) move=(20,0) scroll=(0,0) ... keys_down=['gui_key_007'] mouse_down=['left']
event=MOVE dx=20 dy=0 duration=50ms
event=KEY_DOWN gui_key_007
event=MOUSE_DOWN left
gui_action_replay=ok
```

Validation:

```text
unit: action-token controller plans safe relative mouse control
unit: dry-run executor applies hold state and release_all
unit: action cancel becomes stop control
unit: absolute pointer tokens become normalized coordinates
unit: replay script accepts token offsets and token files
targeted action replay/parser tests: 9 passed
full pytest: 124 passed
gpu after validation: RTX 5090, 1525 MiB used, 30663 MiB free
```

Scope note:

```text
This is not real OS-level input injection yet.
It is the offline production path needed before real execution:
model/action tokens -> parser -> safety -> deterministic executor events.
```

## 2026-06-08 GUI Action Constrained Decode

Timestamp:

```text
2026-06-08 19:00:49 +08:00
```

Implemented constrained decoding for GUI action logits:

```text
per-position logits or sparse top-k scores
  -> grammar-constrained token selection
  -> legal GUI action token sequence
  -> GuiActionTokenController
  -> NativeActionGuard
  -> DryRunKeyboardMouseExecutor
```

New library API:

```text
GuiActionConstrainedDecoder
GuiActionDecodeConfig
decode_gui_action_logits
```

Decoder strategy:

```text
The decoder emits a canonical one-or-more-step action grammar.
Structural tokens are forced:
  action_begin
  action_step_begin
  action_step_end
  action_end

For semantic fields, the decoder selects the highest-scoring token only from
the legal token set for the current state.

Illegal high-score tokens are ignored by construction.
```

Canonical single-step order:

```text
action_begin
action_step_begin
dt
mode_or_operation
keys block
mouse button block
mode-specific motion tokens
exec token
action_step_end
action_end
```

Supported mode-specific fields:

```text
absolute_pointer:
  abs_x, abs_y

relative_mouse:
  dx, dy

wheel:
  wheel_x, wheel_y

idle:
  no motion fields
```

Runtime entry:

```text
python scripts/decode_gui_action_logits.py \
  --logits-json tests/fixtures/gui_action_logits_offsets.json \
  --scores-are-offsets \
  --max-mouse-delta 20
```

Observed output:

```text
token_offsets=[11, 27, 4399, 34, 13, 43, 14, 16, 164, 17, 2757, 3753, 21, 28, 12]
control[0]=mode=POINT abs=(None,None) move=(20,0) scroll=(0,0) ... keys_down=['gui_key_007'] mouse_down=['left']
event=MOVE dx=20 dy=0 duration=50ms
event=KEY_DOWN gui_key_007
event=MOUSE_DOWN left
gui_action_decode=ok
```

Validation:

```text
unit: constrained decoder outputs valid relative mouse action
unit: release_all skips motion fields
unit: key block force-closes at max key limit
unit: cancel stops multi-step decode
unit: short logits sequence fails clearly
unit: decode CLI accepts offset sparse logits JSON
targeted decoder/action/replay tests: 16 passed
full pytest: 131 passed
gpu after validation: RTX 5090, 1525 MiB used, 30663 MiB free
```

Scope note:

```text
This still uses offline sparse logits/top-k score inputs.
The next production step is wiring real Qwen last-token logits into the
constrained decoder loop.
```

## 2026-06-08 Provider-Based GUI Action Generation

Timestamp:

```text
2026-06-08 19:09:44 +08:00
```

Implemented the provider form needed by real Qwen inference:

```text
prompt tokens + generated GUI action prefix
  -> model(..., logits_to_keep=1)
  -> last-token logits
  -> constrained decoder allowed-token selection
  -> next GUI action token
  -> repeat until action_end
  -> safety + dry-run executor
```

New library API:

```text
GuiActionLogitsRequest
GuiActionLogitsProvider
decode_gui_action_from_provider
QwenActionLogitsProvider
generate_gui_action_from_model
```

Provider request contract:

```text
state:
  current grammar state, for observability/debugging

prefix_token_ids:
  already generated GUI action tokens, including forced structural tokens

allowed_token_ids:
  legal next-token set for this grammar state
```

Qwen provider behavior:

```text
input_ids = prompt_token_ids + prefix_token_ids
attention_mask = ones_like(input_ids)
model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1)
return logits[0, -1, :]
```

Smoke runtime entry:

```text
python scripts/generate_gui_action_smoke.py --max-mouse-delta 4
```

Observed output:

```text
token_offsets=[11, 27, 4399, 34, 15, 18, 2737, 3753, 21, 28, 12]
model_call_count=7
event=MOVE dx=4 dy=0 duration=50ms
gui_action_provider_smoke=ok
```

JSON smoke confirms prefix growth:

```text
first_input_ids=[101, 102, 103, 248331, 248347]
last_input_ids=[101, 102, 103, 248331, 248347, 252719, 248354, 248335, 248338, 251057, 252073]
```

Validation:

```text
unit: provider decoder receives current prefix and allowed token set
unit: QwenActionLogitsProvider uses prompt + generated prefix
unit: provider rejects empty prompt
unit: provider rejects malformed logits shape
unit: smoke CLI text and JSON outputs
targeted provider/inference tests: 11 passed
full pytest: 137 passed
gpu after validation: RTX 5090, 1512 MiB used, 30676 MiB free
```

Scope note:

```text
This does not load Qwen3.6-35B yet.
It fixes the production inference contract so a real Qwen/SGLang backend can
replace the scripted model without changing the constrained decoder or executor
path.
```

## 2026-06-08 Structured GUI Prompt Builder

Timestamp:

```text
2026-06-08 19:18:46 +08:00
```

Implemented the canonical prompt builder for Qwen-side GUI inference:

```text
build_gui_prompt
GuiPrompt
GuiVisualMemorySlot
gui_dt_bucket_index_for_ms
gui_dt_token_id_for_ms
generate_gui_action_from_prompt
```

Prompt order:

```text
<|gui_context_begin|>
<|gui_task_begin|>
  task_token_ids
<|gui_task_end|>
<|gui_visual_memory_begin|>
  repeated visual memory slots:
    <|gui_frame_hidden|>
    <|gui_frame_dt|>
    <|gui_dt_*|>
    <|gui_frame_memory_pad|>
    <|gui_frame_sep|>
<|gui_visual_memory_end|>
optional:
  <|gui_current_image_begin|>
  current_image_token_ids
  <|gui_current_image_end|>
<|gui_action_history_begin|>
  prior GUI action tokens
<|gui_action_history_end|>
<|gui_context_end|>
```

Visual memory contract:

```text
Each GuiVisualMemorySlot emits exactly one <|gui_frame_memory_pad|> token.
The returned visual_memory_pad_positions must match the number of memory slots
encoded by openpilot_like vision.

frame_indices and dt_bucket_indices are returned as side metadata for
VisualMemoryBridge. The frame index is not emitted as text because no dedicated
frame-index value token range has been finalized.
```

DT behavior:

```text
raw dt_ms is mapped to the nearest supported GUI dt bucket:
8, 16, 25, 33, 50, 67, 100, 150, 200, 300, 500
```

Provider update:

```text
QwenActionLogitsProvider.from_prompt accepts GuiPrompt directly.
generate_gui_action_from_prompt runs:
  structured prompt -> Qwen last-token logits -> constrained action decode
```

## 2026-06-08 Provider Visual Memory Tensor Wiring

Timestamp:

```text
2026-06-08 19:22:30 +08:00
```

Extended the provider path so the structured prompt can carry actual
openpilot-like visual memory into `GuiVLAModel`:

```text
generate_gui_action_from_prompt(
  model,
  prompt,
  history_clips=...,
  model_kwargs=...
)
```

Provider-managed model inputs:

```text
input_ids:
  prompt.token_ids + generated GUI action prefix

attention_mask:
  ones_like(input_ids)

history_clips:
  B x M x C x H x W or B x C x H x W tensor passed to GuiVLAModel

frame_indices:
  1 x M tensor from prompt.frame_indices

dt_buckets:
  1 x M tensor from prompt.dt_bucket_indices
```

Validation rules:

```text
history_clips batch size must be 1 for this provider.
history_clips memory slot count must equal prompt.visual_memory_count.
provider-managed kwargs cannot be overridden through model_kwargs:
  input_ids, attention_mask, logits_to_keep,
  history_clips, frame_indices, dt_buckets
```

Purpose:

```text
This completes the first production-shaped inference input path:
structured GUI prompt + openpilot-like visual memory + Qwen last-token logits.
```

Validation:

```text
targeted prompt/provider/smoke tests: 14 passed
full pytest: 146 passed
```

## 2026-06-08 Tiny GuiVLA Provider Integration

Timestamp:

```text
2026-06-08 19:26:11 +08:00
```

Added an integration test that runs the production-shaped provider against the
project's tiny `GuiVLAModel`:

```text
structured prompt
history_clips
QwenActionLogitsProvider
GuiVLAModel.prepare_inputs_embeds
OpenpilotLikeVisionEncoder
VisualMemoryBridge
Qwen logits
```

Bug fixed:

```text
OpenpilotLikeVisionEncoder returns B x D for 4D single-frame input.
GuiVLAModel now normalizes that case to B x 1 x D before visual-memory
injection.
```

Covered input shapes:

```text
B x M x C x H x W
B x C x H x W
```

Validation:

```text
targeted provider/model integration tests: 14 passed
full pytest: 148 passed
```

Validated smoke command:

```text
python scripts/generate_gui_action_smoke.py --max-mouse-delta 4
```

Observed output:

```text
prompt_token_count=18
visual_memory_pad_positions=[10]
model_call_count=7
event=MOVE dx=4 dy=0 duration=50ms
gui_action_provider_smoke=ok
```

## 2026-06-08 RGB To Openpilot-Like YUV420 Preprocess

Timestamp:

```text
2026-06-08 19:38:57 +08:00
```

Added screenshot preprocessing for the openpilot-like visual encoder:

```text
rgb_to_yuv420_6ch(frame)
rgb_pair_to_yuv420_12ch(previous_frame, current_frame)
rgb_frames_to_yuv420_history_clips(frames)
```

Single-frame conversion:

```text
RGB H x W x 3, H/W even
-> YUV420 6 x H/2 x W/2

channel order:
  Y00
  Y01
  Y10
  Y11
  U
  V
```

Clip conversion:

```text
previous RGB + current RGB
-> 12 x H/2 x W/2

For the current default vision config:
  input RGB:  768 x 1344 x 3
  model clip: 12 x 384 x 672
```

History conversion:

```text
N RGB frames
-> N x 12 x H/2 x W/2

Each clip pairs the current frame with the previous frame.
The first clip pairs the first frame with itself.
```

Manual shape check:

```text
768 x 1344 RGB pair -> clip_shape=(12, 384, 672), dtype=uint8
```

Integration coverage:

```text
preprocessed RGB history
-> QwenActionLogitsProvider
-> tiny GuiVLAModel
-> OpenpilotLikeVisionEncoder
-> VisualMemoryBridge
-> Qwen logits
```

Validation:

```text
targeted capture/provider integration tests: 7 passed
full pytest: 160 passed
```

## 2026-06-08 Windows Native Executor

Timestamp:

```text
2026-06-08 20:12:42 +08:00
```

Added the first real OS input executor:

```text
WindowsKeyboardMouseExecutor
WindowsKeyboardMouseExecutorConfig
WindowsSendInputBackend
build_keyboard_mouse_executor
```

Default behavior:

```text
All CLI entrypoints still default to:
  --executor dry-run

Native execution requires:
  --executor native
  --allow-real-input
  --real-input-arming-phrase I_UNDERSTAND_THIS_SENDS_REAL_INPUT
```

Reason:

```text
Model-generated GUI actions can move the pointer and press keys/buttons.
Real input must not be reachable by accidental default arguments.
```

Native executor behavior:

```text
Uses Windows SendInput.
Keeps keyboard and mouse button target-down state.
Computes KEY_DOWN/KEY_UP and MOUSE_DOWN/MOUSE_UP transitions.
Supports:
  relative mouse move
  virtual-desktop absolute mouse move
  vertical and horizontal wheel
  left/right/middle/x1/x2 mouse buttons
  mapped gui_key_000..gui_key_076 subset
  release_all
  safety_stop releasing held state
```

Initial GUI key mapping:

```text
gui_key_000..025 -> A..Z
gui_key_026..035 -> 0..9
gui_key_036..047 -> F1..F12
gui_key_048..066 -> Ctrl, Alt, Shift, Enter, Esc, Tab, Space,
                    Backspace, arrows, Delete, Insert, Home, End,
                    PageUp, PageDown, CapsLock
gui_key_067..076 -> numpad 0..9
```

CLI entrypoints updated:

```text
scripts/replay_gui_action_tokens.py
scripts/decode_gui_action_logits.py
scripts/generate_gui_action_smoke.py
```

Safety:

```text
Native executor applies SafetyLimits before sending input.
Tests use a fake backend; no test sends real OS input.
Unarmed native executor raises RuntimeError before constructing SendInput.
```

Validated smoke command:

```text
python scripts/generate_gui_action_smoke.py --max-mouse-delta 4
```

Observed:

```text
executor=dry-run
event=MOVE dx=4 dy=0 duration=50ms
gui_action_provider_smoke=ok
```

Validation:

```text
targeted executor/script tests: 12 passed
full pytest: 176 passed
```

## 2026-06-08 Online GUI Agent Runtime

Timestamp:

```text
2026-06-08 20:21:04 +08:00
```

Added the first end-to-end online runtime loop:

```text
RGB frame
  -> GuiVisualMemoryBuffer
  -> rgb_frames_to_yuv420_history_clips
  -> build_gui_prompt
  -> generate_gui_action_from_prompt
  -> GuiActionTokenController
  -> KeyboardMouseExecutor
  -> action history token feedback
```

Runtime components:

```text
GuiAgentRuntimeConfig
GuiAgentStepResult
GuiVisualMemoryBuffer
GuiAgentRuntime
```

Runtime behavior:

```text
Maintains a fixed-size visual memory window.
Pads early visual memory slots by repeating the earliest available frame.
Converts RGB frames to B x M x 12 x H/2 x W/2 YUV420 clips.
Builds the same structured GUI prompt used by provider inference.
Passes history_clips, frame_indices, and dt_buckets into the model path.
Executes decoded controls through dry-run or native executor.
Feeds generated GUI action tokens back into bounded action history.
```

Smoke entrypoint:

```text
python scripts/run_gui_agent_smoke.py --steps 2 --width 16 --height 8 --max-mouse-delta 4
```

Observed:

```text
executor=dry-run
model_call_count=14
step=0,history_shape=(1, 2, 12, 4, 8),action_history=0->11,events=['MOVE dx=4 dy=0 duration=50ms']
step=1,history_shape=(1, 2, 12, 4, 8),action_history=11->22,events=['MOVE dx=4 dy=0 duration=50ms']
gui_agent_runtime_smoke=ok
```

Validation:

```text
targeted runtime/provider tests: 15 passed
full pytest: 181 passed
preflight --skip-model-checks --json: ok
```

## Resident Visual Module Training

Confirmed implementation direction:

```text
openpilot_like memory_encoder parameters: GPU resident
openpilot_like memory_encoder gradients:  GPU resident
visual_memory_bridge parameters:          GPU resident
visual_memory_bridge gradients:           GPU resident
```

These modules are not part of the Qwen main-backbone layer window system.

They do not use:

```text
--train-layer-window-size
--gpu-resident-chunk-layers
--checkpoint-recompute-layers
--gradient-bucket-layers
```

Those parameters only control the 40 Qwen language-model backbone layers.

Current training behavior:

```text
if batch has no recorded visual memory:
  visual modules remain disabled for the Qwen window training step

if batch has recorded visual memory:
  materialize memory_encoder and visual_memory_bridge on the training device
  set visual module parameters requires_grad=True
  build a resident AdamW optimizer over visual module parameters
  keep visual parameters resident across steps
  keep visual gradients resident until optimizer.step()
```

Important autograd rule:

```text
When visual modules are trainable, prefix Qwen layers must not run through
no_grad + detach.

Prefix Qwen layers are frozen, but they must still be replayed through
checkpointed autograd so loss gradients can flow back into visual memory
tokens and then into memory_encoder / visual_memory_bridge.
```

Checkpoint rule:

```text
Qwen train-window checkpoints are format version 2.

They continue to save:
  Qwen train-window CPU master parameters
  Qwen train-window CPU AdamW state

When visual memory training is active, they also save:
  resident visual module state_dict
  resident visual optimizer state_dict
  resident visual parameter names and parameter count in sidecar metadata
```

Resume compatibility rule:

```text
If a checkpoint contains resident visual module parameters, resume must be run
with active resident visual modules.

If a checkpoint does not contain resident visual module parameters, resume must
not be run with active resident visual modules.

Both mismatches fail before loading tensor state, so Qwen CPU master parameters
are not partially restored from an incompatible checkpoint.
```

This keeps the conceptual split clear:

```text
Qwen backbone:
  CPU master + GPU chunk materialization + CPU gradient bucket

openpilot_like visual modules:
  GPU resident parameters + GPU resident gradients + resident optimizer path
```

Verified gates:

```text
unit: checkpoint v2 resident module roundtrip
unit: qwen train-loop checkpoint/resume restores resident visual optimizer state
unit: checkpoint rejects resident/non-resident resume mismatches
unit: resident visual modules receive gradients and update through AdamW
unit: qwen checkpoint / qwen training CLI / qwen training probe target tests
full pytest: passed
preflight: passed
```

Real full-size visual training smoke:

```text
visual clip:
  shape: 12 x 384 x 672
  dtype: uint8

model:
  Qwen3.6-35B-A3B
  openpilot_like memory_encoder
  visual_memory_bridge

schedule:
  train_layer_window_size: 6
  gradient_bucket_layers: 4
  gpu_resident_chunk_layers: 1
  checkpoint_recompute_layers: 4
  train_window_index: 0
```

Verified `train-step-smoke`:

```text
batch_source: gui-action-jsonl
seq_len: 22
loss: 13.375
train_window_params: 5049750976
gradient_params: 5049750976
cpu_optimizer_state: 40.3980 GB
resident_update_params: 290750016
resident_optimizer_state_tensors: 1470
resident_optimizer_state_numel: 581500522
cuda_peak_allocated: 25.7579 GB
cuda_allocated_after_close: 1.8089 GB
```

Verified `train-window` one-step loop without writing a large checkpoint:

```text
metrics:
  outputs/real_qwen_full_vision_train_window/metrics.jsonl

loss: 14.5625
step_seconds: 52.136572
cpu_optimizer_step: 1
resident_update_params: 290750016
resident_optimizer_state_tensors: 1470
resident_optimizer_state_numel: 581500522
cuda_peak_allocated_bytes: 25757897728
```

Checkpoint note:

```text
A real window-6 checkpoint was intentionally not written in this smoke because
it would include the 6-layer CPU master store plus CPU AdamW state and the
resident visual module / optimizer state. This is expected to be tens of GB.
The checkpoint wiring is covered by unit tests; real checkpoint policy still
needs a production storage/retention decision.
```

Import stability fix:

```text
Timestamp: 2026-06-08 20:24:13 +08:00

guipilot.capture now lazy-loads recording exports.
Reason: avoid data.gui_action -> inference -> runtime -> capture -> recording
circular import during preflight and training imports.
```

## 2026-06-08 Screen Source And Live Loop

Timestamp:

```text
2026-06-08 20:29:34 +08:00
```

Added desktop frame source:

```text
ScreenCaptureRegion
PillowScreenSource
```

Capture behavior:

```text
Uses Pillow ImageGrab for Windows desktop capture.
Optional region maps to bbox=(left, top, left + width, top + height).
Optional target_size resizes captured frames before runtime ingestion.
Output is H x W x 3 uint8 RGB.
Requires even frame width and height so YUV420 preprocessing is well-defined.
```

Live entrypoint:

```text
python scripts/run_gui_agent_live.py --steps 1 --width 16 --height 8 --max-mouse-delta 4
```

Observed with real screen source and dry-run executor:

```text
source=screen executor=dry-run target_size=(16, 8)
model_call_count=7
step=0,frame_shape=(8, 16, 3),history_shape=(1, 2, 12, 4, 8),action_history=0->11,events=['MOVE dx=4 dy=0 duration=50ms']
gui_agent_live=ok
```

Deterministic live test mode:

```text
python scripts/run_gui_agent_live.py --source synthetic --steps 2 --width 16 --height 8
```

Validation:

```text
targeted screen/live/runtime tests: 12 passed
full pytest: 188 passed
preflight --skip-model-checks --json: ok
```

## 2026-06-08 Tiny VLA Runtime Model Path

Timestamp:

```text
2026-06-08 20:46:13 +08:00
```

Added reusable runtime model factory:

```text
RuntimeModelHandle
build_runtime_model
ScriptedRuntimeModel
InstrumentedRuntimeModel
```

Supported runtime model modes:

```text
scripted:
  deterministic logits for stable control-path smoke tests

tiny-vla:
  build_tiny_gui_vla_model
  openpilot-like vision encoder
  visual memory bridge
  tiny Qwen-like model forward
```

Tiny VLA expected input:

```text
RGB frame: 64 x 128 x 3
YUV420 visual memory clips: 1 x M x 12 x 32 x 64
```

Reason:

```text
scripted mode proves prompt/decode/executor plumbing.
tiny-vla mode proves the real model graph path without loading 35B Qwen.
The tiny model is untrained; safe stop/pause outputs are acceptable.
```

Validated commands:

```text
python scripts/run_gui_agent_smoke.py --model tiny-vla --steps 1 --width 128 --height 64 --json
python scripts/run_gui_agent_live.py --source synthetic --model tiny-vla --steps 1 --width 128 --height 64 --json
```

Observed:

```text
model=tiny-vla
history_clips_shape=[1, 2, 12, 32, 64]
model_call_count=9
events=["STOP"]
```

Validation:

```text
targeted runtime model/live/provider tests: 17 passed
full pytest: 201 passed
preflight --skip-model-checks --json: ok
```

## 2026-06-08 23:25:29 +08:00 - Qwen Window Checkpoint Retention

Confirmed storage rule:

```text
Two visual modules remain resident trainable modules.
Their parameters, gradients, and optimizer state are part of the Qwen window
training checkpoint state.
```

Added retention concept:

```text
--checkpoint-interval N
  controls how often a Qwen window checkpoint is written.

--checkpoint-keep-last K
  controls how many matching checkpoints are retained per train window.

default:
  checkpoint_keep_last = 0
  retention disabled; no existing behavior changes.
```

Retention scope:

```text
match train_window_index
match window_size
match layer_indices
sort by global_step
delete older checkpoint .pt files and their .metadata.json sidecars
do not delete checkpoints from other windows
do not delete artifacts outside checkpoint_dir
```

Resume rule:

```text
Schedule resume still discovers latest checkpoints through sidecar metadata.
Retention only changes how many old matching checkpoints remain on disk.
The latest retained checkpoint remains discoverable by the existing resume plan.
```

## 2026-06-08 23:33:06 +08:00 - Routed Expert QAT Training Hook

Implemented QAT entrypoint:

```text
--qat-routed-experts
```

Default behavior:

```text
qat_routed_experts = false
No existing training path changes unless the flag is explicit.
```

Execution point:

```text
CPU bf16 master store
  -> materialize selected layer chunk to GPU/CPU working copy
  -> post_materialize hook
  -> routed expert W4A16 QDQ on working copy only
  -> forward/backward
  -> gradient bucket copies gradients to CPU
  -> CPU AdamW updates bf16 master parameters
```

Scope:

```text
Targets only routed MoE expert weights:
  .mlp.experts.gate_up_proj
  .mlp.experts.down_proj

Does not target:
  shared_expert
  router/gate tensors
  attention tensors
  non-backbone tensors
  visual modules
```

Invariant:

```text
CPU bf16 master weights are not overwritten by the fake-quantized/dequantized
working copy. QDQ mutates only the transient materialized parameters used for
the current computation.
```

Integration:

```text
resident manager accepts a post_materialize hook.
Qwen train-step, train-loop, train-window, and train-schedule install the
routed-expert QAT hook when --qat-routed-experts is set.
The hook also applies to prefix/suffix chunks because all Qwen chunks pass
through the same resident materialization path.
The hook records qat_materialized_tensors and qat_materialized_params so CLI
and metrics can prove the QAT path actually executed.
```

Validation:

```text
unit: W4A16 QAT helper mutates only routed expert targets
unit: resident manager post_materialize hook mutates working copy only
unit: Qwen train-step passes QAT post_materialize hook
unit: Qwen train-loop passes QAT post_materialize hook
unit: CLI passes --qat-routed-experts to train-step/train-loop/train-window/train-schedule
targeted QAT/resident/probe/CLI tests: 55 passed
```

Real Qwen35B QAT train-step smoke:

```text
time: 2026-06-08 23:44:26 +08:00
command:
  train_gui_vla.py
    --backend qwen
    --qwen-mode train-step-smoke
    --train-layer-window-size 6
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --train-window-index 0
    --qwen-smoke-seq-len 2
    --device cuda
    --cuda-safety-margin-gb 2
    --qat-routed-experts

result:
  qwen_train_step_smoke=ok
  train_window_layers=(0, 1, 2, 3, 4, 5)
  train_window_params=5,049,750,976
  gradient_tensors=105
  gradient_params=5,049,750,976
  cpu_update_tensors=105
  cpu_update_params=5,049,750,976
  cpu_optimizer_state_gb=40.3980
  qwen_qat_materialized_tensors=160
  qwen_qat_materialized_params=64,424,509,440
  cuda_peak_allocated_gb=23.1840
  cuda_allocated_after_close_gb=0.0170
  loss=7.59375
```

Correction note:

```text
An earlier train-step smoke only printed qat_routed_experts=True from CLI config.
That was not sufficient evidence that train-step installed the QAT hook.
The corrected run above includes non-zero qwen_qat_materialized_tensors/params,
which proves the materialize-time QDQ hook executed on the real Qwen35B path.
```

Final validation for this change:

```text
full pytest: passed
preflight --skip-model-checks --json: ok
```

## 2026-06-08 visual residency boundary correction

Training design target:

```text
Qwen native visual tower parameters:              GPU resident
Qwen native visual tower gradients:               GPU resident when native current-image training is enabled

openpilot-like visual memory encoder parameters:  GPU resident
openpilot-like visual memory bridge parameters:   GPU resident
openpilot-like visual memory gradients:           GPU resident when history_clips are present
```

Current implementation status:

```text
openpilot-like history_clips path:
  implemented
  memory_encoder + visual_memory_bridge are materialized on device
  parameters require_grad=True
  resident AdamW optimizer updates them
  checkpoints save/restore their module state and optimizer state

Qwen native current-image path:
  non-backbone loader can keep Qwen native visual parameters resident
  layerwise Qwen training does not yet accept pixel_values/image_grid_thw
  therefore Qwen native visual-tower gradients are not active in the current
  window-training path
```

Contract added:

```text
GuiTextPairBatch now has explicit Qwen native visual fields:
  pixel_values
  pixel_values_videos
  image_grid_thw
  video_grid_thw
  mm_token_type_ids

The generic supervised path forwards these fields to model.forward.

The Qwen layerwise/window training path rejects batches containing native Qwen
visual fields instead of silently ignoring them. This prevents a false positive
where a batch contains current-image tensors but only the openpilot-like visual
memory path is actually trained.
```

Implementation invariant:

```text
history_clips             -> openpilot-like memory_encoder + memory_bridge
pixel_values/image_grid   -> Qwen native visual tower

These two visual paths must remain explicitly separated in batch/schema,
training metrics, and checkpoint metadata.
```

Validation:

```text
unit: generic supervised batch kwargs forwards native Qwen visual fields
unit: Qwen window training rejects native visual inputs until layerwise pixel
      embedding injection is implemented
unit: runtime/import tests pass after lazy-loading runtime_models to avoid
      data -> inference -> training circular imports
targeted tests:
  tests/test_supervised_trainer.py
  tests/test_qwen_window_training_probe.py
  tests/test_layerwise_forward.py
  tests/test_runtime_models.py
  tests/test_run_gui_agent_smoke.py
  tests/test_run_gui_agent_live.py
  tests/test_gui_action_batch.py
  tests/test_gui_prompt.py
```

## 2026-06-08 qwen-layerwise runtime bridge smoke

Runtime bridge added:

```text
--model qwen-layerwise

Purpose:
  run the real Qwen3.6-35B-A3B language backbone through the project layerwise
  resident loader from the GUI runtime model interface.

Scope:
  validates real Qwen layerwise logits path
  does not yet validate native Qwen current-image pixel_values
  does not yet merge trained Qwen window checkpoints into deployment weights
```

Real forward smoke:

```text
command:
  build_runtime_model("qwen-layerwise", device="cuda", qwen_window_size=6,
                      cuda_safety_margin_gb=2.0)
  one forward with input_ids shape 1 x 2

result:
  qwen_layerwise_runtime_forward=ok
  device=cuda
  logits_shape=(1, 1, 252926)
  model_call_count=1
  cuda_peak_allocated_gb=13.2538
  cuda_allocated_after_close_gb=0.0090

note:
  transformers reported that flash-linear-attention / causal-conv1d fast path
  is not installed, so this smoke used the torch fallback implementation.
```

Full validation after the visual-boundary and runtime-import fixes:

```text
pytest -q: passed
preflight --skip-model-checks --json: ok
```
