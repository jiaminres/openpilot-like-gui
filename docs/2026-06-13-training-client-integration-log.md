# 2026-06-13 Training Client Integration Log

Date: 2026-06-13

Status: requirements confirmation before implementation.

This log records the currently confirmed production-training direction before
integrating training controls into the desktop client.

## Confirmed Training Scope

The production training path is the Qwen3.6 path.

```text
backend: qwen
model: Qwen3.6-35B-A3B
training mode: layerwise / train-window / train-schedule
```

## 2026-06-18 Training Performance Optimization Note 8

```text
This note supersedes older default-window conclusions in this file. Earlier
records are kept as experiment history, but the current production default is
chosen from the latest CLI profile evidence below.

Pinned host-parameter order correction:
  The current code defers the active train window to the end of the host-param
  pinning preference order:
    layers after current train window
    layers before current train window
    current train window

  This corrects the older Note 7 wording that said the current train window was
  prioritized. The current policy keeps limited pinned memory useful for the
  H2D-heavy frozen prefix/suffix path.

Failed CPU Adam hot-path attempt:
  Tried removing the explicit bf16-gradient -> fp32 scratch copy and feeding
  bf16 gradient views directly into the fp32 Adam state update.

  Result:
    The CPU kernels became slower and memory-bandwidth contention worsened:
      captured-gradient CPU Adam: ~10-12s -> ~14s
      warmed layer-0 train_step:  ~25s    -> ~28s

  Decision:
    Reverted the implementation. Keep the explicit grad_fp32 scratch path.
    Added a bf16 AdamW formula test so future optimizer changes preserve the
    intended fp32-state semantics.

Failed CPU Adam worker-throttle attempt:
  Tried capping default CPU Adam workers to 8 on a 16 physical-core CPU.

  Result:
    Wall-clock did not improve:
      warmed layer-0 train_step: ~26.7s
      captured-gradient CPU Adam wait increased in some steps

  Decision:
    Reverted to physical-core worker count. CPU Adam is mostly overlapped with
    backward at the current pipeline shape, so reducing worker count is not a
    reliable wall-clock win.

Layer train-window size profile:
  Common settings:
    sessions: D:\dnf-session + D:\dnf-session2
    micro_batch_size=4
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    gradient_bucket_layers=4
    continuous_cache_block_size_tokens=128
    full_save_interval_steps=0
    train_window_index=0

  train_layer_window_size=6:
    warmed train_step_seconds: ~25.1s
    warmed step_seconds:       ~26.4s
    updated params/step:       ~5.049B
    process peak VRAM:         ~25.5GiB

  train_layer_window_size=2:
    warmed train_step_seconds: ~18.8-19.1s
    warmed step_seconds:       ~19.8-20.1s
    updated params/step:       ~1.685B
    process peak VRAM:         ~25.5GiB

  train_layer_window_size=1:
    debug-profile warmed train_step_seconds: ~16.9-18.5s
    debug-profile warmed step_seconds:       ~18.0-20.5s
    non-debug warmed train_step_seconds:     ~17.1-18.1s
    non-debug warmed step_seconds:           ~18.4-19.0s
    updated params/step:                     ~0.843B
    process peak VRAM:                       ~24.9GiB
    short-run loss:                          15.62 -> 13.22 over 3 steps

  Interpretation:
    Increasing the train window improves per-step layer coverage, but on the
    current Windows CPU-optimizer + H2D/recompute pipeline it increases the
    worst layer-0 step more than it helps throughput. The user explicitly
    prioritized reducing step time, and allowed reducing the train parameter
    window to free CPU/memory pressure for later deeper optimizations.

Current production default update:
  train_layer_window_size = 1

  GUI and CLI still expose the field, so larger windows can be manually tested
  later when the optimizer / cache / H2D pipeline is improved.

Validation:
  Non-debug production-session-train accepted the new default without passing
  --train-layer-window-size and printed:
    train_layer_window_size=1

  Test suite:
    python -m pytest tests/test_qwen_window_training_probe.py \
      tests/test_training_cli.py tests/test_training_schedule.py \
      tests/test_gui_recorder_app.py tests/test_cpu_adamw.py -q

  Result:
    passed
```

## 2026-06-18 Training Performance Optimization Note 10

```text
Visual module device-transfer cleanup:
  Found two prepare-input paths that called Module.to(...) every training step
  even when the visual modules were already resident on the target device:

    Qwen native visual:
      guipilot.training.layerwise_forward._ensure_qwen_native_visual_device

    openpilot_like visual memory modules:
      guipilot.training.qwen_window_training_probe._prepare_qwen_training_inputs

  The implementation now checks parameters and buffers first. Module.to(...) is
  called only when a tensor is on the wrong device or, for floating tensors in
  openpilot_like modules, on the wrong dtype.

  This does not change training semantics. It only removes repeated traversal of
  already-resident visual modules from the per-step prepare path.

Profile attempt:
  A 4-step non-debug production-session profile was run after the change with:
    train_layer_window_size=1
    micro_batch_size=4
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    continuous suffix bucket=128

  The measured warmed step was about 32s, but this run is not comparable with
  the previous 17-18s clean-GPU profile because nvidia-smi showed an external
  lpminer.exe process driving GPU utilization to 100% during/after the run.
  The miner was not started or stopped by the training optimization process.

  Decision:
    Keep the code cleanup because it removes deterministic redundant work and
    has focused tests. Do not use this particular profile as speed evidence.
    Re-run the same non-debug profile when the GPU is not externally saturated.

Validation:
  Added tests:
    tests/test_layerwise_forward.py
      test_prepare_qwen_layerwise_inputs_embeds_skips_redundant_visual_to

    tests/test_qwen_window_training_probe.py
      test_prepare_qwen_training_inputs_skips_redundant_visual_module_to

  Test command:
    python -m pytest tests/test_layerwise_forward.py \
      tests/test_qwen_window_training_probe.py -q

  Result:
    passed
```

## 2026-06-18 Training Performance Optimization Note 9

```text
This note continues the window=1 production optimization from Note 8.

Resident chunk pressure test:
  Tested:
    train_layer_window_size=1
    micro_batch_size=4
    gpu_resident_chunk_layers=3
    checkpoint_recompute_layers=3

  Result:
    Rejected. The run failed before completing step 1 because a 3-layer
    materialize needed about 5.043GB while only about 4.040GB CUDA memory was
    free at that point.

  Decision:
    Keep:
      gpu_resident_chunk_layers=2
      checkpoint_recompute_layers=2

Batch pressure test:
  Tested:
    train_layer_window_size=1
    micro_batch_size=5
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2

  Result:
    Rejected. Batch=5 failed before completing step 1 because the larger
    activations left only about 2.295GB free while the next 2-layer materialize
    needed about 3.371GB.

  Decision:
    Keep:
      micro_batch_size=4

Continuous suffix padding bucket:
  Previous default:
    continuous suffix SDPA alignment bucket = 256 tokens

  Tested with the current window=1 / batch=4 / r=2 / c=2 profile:
    bucket=128:
      actual suffix seq_len:       896
      warmed train_step_seconds:   ~16.5-17.3s
      warmed step_seconds:         ~17.4-18.2s
      process peak VRAM:           ~25.2GiB

    bucket=64:
      actual suffix seq_len:       still 896 for the tested production batch
      warmed train_step_seconds:   ~17.2-17.7s
      warmed step_seconds:         ~18.4-19.8s

  Comparison against the previous 256-token bucket:
    previous warmed train_step_seconds: ~17.1-18.1s
    previous warmed step_seconds:       ~18.4-19.0s

  Decision:
    Change the default continuous suffix padding bucket to 128 tokens. It is
    measurably faster on the current production sample stream and keeps fewer
    runtime shapes than smaller ad-hoc buckets.

Current evidence-backed production defaults:
  train_layer_window_size     = 1
  micro_batch_size            = 4
  gpu_resident_chunk_layers   = 2
  checkpoint_recompute_layers = 2
  gradient_bucket_layers      = 4
  continuous suffix bucket    = 128 tokens

Validation:
  Added a unit test that distinguishes the default 128-token bucket from the
  older 256-token bucket by padding a 257-token suffix to 384.

  Test suite:
    python -m pytest tests/test_qwen_window_training_probe.py \
      tests/test_training_cli.py tests/test_training_schedule.py \
      tests/test_gui_recorder_app.py tests/test_cpu_adamw.py -q

  Result:
    passed
```

## 2026-06-18 Training Performance Optimization Note 7

```text
Startup self-check / hard-detection removal:
  Per the current optimization requirement, startup self-check and hard
  detection code paths were removed from production training code.

  Removed:
    guipilot.training.resource_self_check module
    tests/test_resource_self_check.py
    CLI startup static resource-profile call
    GUI status/resource parsing for resource_profile / probe output

  Remaining behavior:
    Runtime training code still raises real exceptions on allocation,
    materialization, operator, or transfer failure. There is no fallback to a
    slow path and no startup self-check pass/fail gate.

Pinned host parameter budget:
  Removing the old pinned-memory probe exposed a bad assumption: available CPU
  RAM is not a safe proxy for the maximum practical CUDA pinned allocation.
  Using that value pinned all ~71.9GB host parameters, then later pinned
  captured-gradient slot allocation failed with CUDA OOM.

  New default:
    pinned_memory_budget_gb=0 means auto_capped
    transfer buffers are reserved first
    bf16 host-parameter pinning is capped at 48GiB by default
    explicit --pinned-memory-budget-gb still overrides the cap

  The pinned plan now prioritizes layers starting at the requested
  train_window_index, then wraps around. This keeps limited pinned budget useful
  for focused CLI profiles such as tail-window profiling.

Sequential batch prefetch:
  Added a one-worker sequential session batch prefetcher for production session
  cyclers. It builds the next batch without mutating the cycler, then consumes
  it only if cursor and reusable-prefix history count still match.

  Enabled only when resident visual optimizer is inactive. Layer-0 / visual
  windows keep synchronous batch construction because background batch building
  was measured to contend with resident visual CPU Adam.

Profile evidence:
  Tail window, batch=4, c/r=2, external GPU process present:
    auto_capped pinned host params: 32.000GiB
    startup.pin_host_params:       ~7.2s
    step 2: step_seconds ~11.0s, batch_for_step ~0.001s
    step 3: step_seconds ~10.7s, batch_for_step ~0.001s

  Tail bottleneck after prefetch:
    train_step.prefix_forward:               ~7.32s
    train_step.layers.prefix.nograd.compute: ~4.20s
    train_step.layers.prefix.nograd.materialize: ~3.02s
    captured-gradient CPU Adam:              ~1.71s

  Layer-0 / visual window, batch=4, c/r=2:
    step 2: step_seconds ~24.8s, batch_for_step ~0.77s
    step 3: step_seconds ~24.6s, batch_for_step ~0.81s

  Layer-0 bottleneck:
    train_step.backward:          ~12.9s
    train_step.suffix_forward:    ~7.1s
    resident visual optimizer:    ~2.4s
    captured-gradient CPU Adam:   ~2.1s

  gpu_resident_chunk_layers=4 was tested under the same external GPU pressure
  and failed the resident-window materialize free-memory check. Keep production
  default at gpu_resident_chunk_layers=2.

Follow-up profile:
  Explicit pinned_memory_budget_gb=64 yielded an effective host-parameter pin
  budget of ~47.7GiB and ran successfully. It reduced layer-0 suffix
  materialize time by about 0.8s/step versus the 32GiB cap, so the auto_capped
  default was raised to 48GiB.

  train_layer_window_size=2 was retested after the pinned-memory fix:
    layer-0/visual window, batch=4:
      warmed step_seconds: ~25.0s
      updated layers:      0,1
      updated params:      ~1.685B

    tail window, batch=4:
      warmed step_seconds: ~12.3s
      updated layers:      38,39

  train_layer_window_size=3 and 4 were then tested:
    window=3 layer-0, batch=4:
      warmed step_seconds: ~27.2s
      updated layers:      0,1,2
      per-layer coverage:  ~9.1s/layer

    window=3 tail, batch=4:
      warmed step_seconds: ~14.4s
      updated layers:      36,37,38
      per-layer coverage:  ~4.8s/layer

    window=4 layer-0, batch=4:
      warmed step_seconds: ~28.5s
      updated layers:      0,1,2,3
      per-layer coverage:  ~7.1s/layer
      process peak:        ~25.8GiB

    window=4 tail, batch=4:
      warmed step_seconds: ~15.9s
      updated layers:      36,37,38,39
      per-layer coverage:  ~4.0s/layer

  Additional train_layer_window_size=5/6 tests were then run with the same
  production knobs:
    micro_batch_size:              4
    gpu_resident_chunk_layers:     2
    checkpoint_recompute_layers:   2
    gradient_bucket_layers:        4
    max_context_tokens:            32768
    continuous_cache_block_tokens: 128
    pinned host parameter cap:     48GiB

    window=5 layer-0, batch=4:
      warmed step_seconds: ~31.0s
      updated layers:      0,1,2,3,4
      per-layer coverage:  ~6.2s/layer
      process peak:        ~25.8GiB

    window=5 tail, batch=4:
      warmed step_seconds: ~17.1s
      updated layers:      35,36,37,38,39
      per-layer coverage:  ~3.4s/layer
      process peak:        ~13.2GiB

    window=6 layer-0, batch=4:
      warmed step_seconds: ~28.7s
      updated layers:      0,1,2,3,4,5
      per-layer coverage:  ~4.8s/layer
      process peak:        ~25.3GiB

    window=6 mid/tail, batch=4:
      warmed step_seconds: ~20.0s
      updated layers:      30,31,32,33,34,35
      per-layer coverage:  ~3.3s/layer
      process peak:        ~14.0GiB

  Compared with train_layer_window_size=1/2/3/4/5, window=6 has the best
  measured full-backbone coverage throughput while keeping the measured
  layer-0 GPU process peak within the same ~25GiB envelope. Production GUI
  default is therefore changed to:
    train_layer_window_size = 6

Step-loop cleanup and startup-data optimization:
  The train loop previously forced gc.collect(), torch.cuda.empty_cache(), and
  torch.cuda.synchronize() in every step finally block. This is no longer a
  production default. The existing explicit cleanup env flags still control
  aggressive cleanup when needed:
    GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP
    GUIPILOT_TRAIN_FORCE_GC_EACH_STEP
    GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP
    GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP

  Rationale:
    unconditional empty_cache/sync breaks CUDA allocator reuse and makes the
    GUI-observed step wall time larger without changing training semantics.

  Validation profile:
    layer-0 window=6, batch=4, c/r=2, 3-step debug profile:
      step 2: step_seconds ~28.9s
      step 3: step_seconds ~27.8s
      process used/peak stayed in the ~25.2-25.5GiB band

  Session sample construction also had an O(n^2) history-length scan:
    each turn summed all previous history entry token lengths before truncation.
    The truncation code now scans recent history only until the full-history
    limit is exceeded, then applies the existing 30% recent-history retention
    rule. This preserves the previous token-sequence semantics while avoiding
    repeated full-history scans on long sessions.

  Inspect-time evidence on D:\dnf-session + D:\dnf-session2:
    before early-stop truncation scan: production-session-inspect ~41.6s
    after early-stop truncation scan:  production-session-inspect ~20.9s

Pinned host parameter order:
  The 48GiB auto-capped pinned host-parameter budget remains useful for H2D
  materialization, but updating the current train window directly on pinned
  host tensors can slow CPU Adam. The pinned-layer preference now defers the
  current train window to the end of the pinning order:

    preferred order =
      layers after current train window,
      layers before current train window,
      current train window

  This keeps most non-training H2D materialization on pinned memory while
  reducing the chance that CPU Adam updates the active train window in pinned
  host memory.

  Validation profile:
    layer-0 window=6, batch=4, c/r=2:
      previous warmed step band: ~27.8-28.9s
      train-window-last pin order step 3: ~26.8s
      train_step_seconds step 3: ~24.6s
      process peak: ~25.5GiB

    mid/tail window=6, batch=4:
      previous warmed step: ~20.0s
      train-window-last pin order step 2: ~20.1s
      process peak: ~14.0GiB

  Conclusion:
    keep train-window-last pin preference as a stage optimization for the
    layer-0 / visual window. This is not the final memory-transfer design; the
    stronger long-term direction is still bounded pinned staging buffers instead
    of relying on pinned CPU master parameters.

CPU Adam worker sizing:
  CPU Adam is memory-bandwidth dominated on the current 9950X3D host. Using all
  logical SMT threads as Adam workers can increase contention without increasing
  memory throughput. The default worker selection now uses physical CPU cores
  when available, with logical-core fallback only when the physical count cannot
  be queried.

  Validation profile:
    layer-0 window=6, batch=4, c/r=2:
      physical-core worker cap: 16 workers on the current host
      step 2: ~23.2s, CPU Adam ~8.2s
      step 3: ~26.8s, CPU Adam ~11.9s
      process peak: ~26.2GiB

  Conclusion:
    keep physical-core worker sizing. It is neutral to positive on the measured
    warmed layer-0 window and reduces CPU oversubscription risk for long
    production runs.

CUDA memory metrics sampling:
  The confirmed GUI/runtime peak-memory definition is the current training
  process GPU memory peak, not whole-device usage that includes other processes.
  The per-step global CUDA memory sampler has therefore been removed from the
  production training loop. Metrics keep the legacy global fields at zero, while
  `cuda_process_peak_used_bytes` remains the live GUI peak-memory source.

  Validation profile:
    layer-0 window=6, batch=4, c/r=2:
      process sampler remained active
      process peak remained populated at ~25.5GiB
      global sample count is no longer used
      warmed step remained in the ~27s band

  Rationale:
    avoid an extra per-step sampling thread and whole-device memory polling that
    does not match the GUI/process-peak definition.

Process peak sampler interval:
  The remaining process-memory sampler default interval is changed from 10ms to
  100ms. The sampler still reports the current training process peak used by the
  GUI, but it avoids roughly a thousand NVML/PDH process-memory polls per
  25-second step. Developers can still override the interval with:

    GUIPILOT_CUDA_PROCESS_MEMORY_SAMPLE_MS=<milliseconds>

  The older GUIPILOT_CUDA_GLOBAL_MEMORY_SAMPLE_MS name remains accepted as a
  compatibility fallback, but the process-name variant is the preferred name
  after removing global-device sampling from the production loop.

  Validation profile:
    layer-0 window=6, batch=4, c/r=2, non-debug production path:
      10ms default baseline:
        step 2: ~28.5s, process samples ~1057
        step 3: ~26.5s, process samples ~1097
      100ms sampler:
        step 2: ~26.7s, process samples ~200
        step 3: ~26.8s, process samples ~212
        process peak remained populated in the ~25.5-26.4GiB band

  Conclusion:
    keep the 100ms default. It reduces sampling overhead without changing the
    GUI memory metric semantics.

Window-size 8 profile:
  train_layer_window_size=8 was tested as a possible higher-throughput
  alternative to the current window=6 default.

  layer-0 window=8, batch=4, c/r=2, non-debug production path:
    step 2: ~29.1s, 8 layers, ~3.64s/layer
    step 3: ~29.9s, 8 layers, ~3.74s/layer
    process peak: ~26.2GiB

  Interpretation:
    window=8 improves per-layer coverage throughput versus window=6, but it
    makes the important layer-0 / visual step slower in wall time. A tail
    window=8 cold profile also failed to produce a first metrics record before
    the 15-minute CLI timeout and was terminated.

  Conclusion:
    do not change the production default from window=6. Keep window=8 only as a
    future high-throughput experiment after the prefix/suffix replay path is
    improved.

Rejected experiments:
  gpu_resident_chunk_layers=3 / checkpoint_recompute_layers=3:
    rejected for current production default because layer-0 window=6 could not
    fit under the current external GPU pressure. The resident-window check
    needed ~5.06GB additional free VRAM but only ~4.06GB was free.

  checkpoint use_reentrant=False:
    rejected because the safe-commit full-attention cache side-effect was not
    captured. The current training cache semantics require reentrant checkpoint
    behavior.

  CPU Adam update_chunk_numel=32M:
    rejected. The layer-0 window=6 warmed step regressed to ~41.6s versus the
    ~28s band, and scratch memory pressure inflated other stages. Keep the
    default at 16M.

  Visual resident optimizer / backbone CPU Adam overlap:
    rejected. Running the resident visual optimizer before
    captured_gradient_async_finish made finish_async appear free, but CPU
    contention moved the cost into backward/CPU Adam and did not improve the
    warmed step.

  Explicit pinned_memory_budget_gb=12:
    rejected. It avoided pinning bf16 host parameters and made CPU Adam faster,
    but H2D materialization slowed enough that layer-0 window=6 step 3 regressed
    to ~32.8s.

  Batch-internal parallel image loading:
    rejected. Parallel PNG/native-image preprocessing reduced some
    batch_for_step samples but did not reduce the total warmed layer-0 step; the
    measured step 3 stayed around ~28.0s and added implementation complexity.
    Keep the synchronous batch image path until a broader data-loader/prefetch
    design is implemented.

Validation:
  Passed:
    tests/test_session_training.py
    tests/test_parameter_store.py
    tests/test_qwen_window_training_probe.py
    tests/test_cpu_adamw.py
    tests/test_training_cli.py
    tests/test_gui_recorder_app.py
```

The current training foundation is:

```text
scripts/train_gui_vla.py --backend qwen --qwen-mode train-window
scripts/train_gui_vla.py --backend qwen --qwen-mode train-schedule
```

These modes train selected Qwen backbone layer windows instead of keeping the
full 35B model resident on GPU.

## Production Model Rule

Production code should target the Qwen3.6 training and runtime path.

Tiny-model and scripted-model code was useful for early smoke testing, but it is
not the production target. Future cleanup should remove tiny/scripted paths from
the production training and client workflows, leaving only production-grade
Qwen3.6 training, evaluation, and runtime surfaces.

## Direct Session Training Rule

Production training must read the authoritative recording session directly:

```text
session.json
steps.jsonl
frames/*.png
annotation fields in session.json / steps.jsonl
```

The session timeline is one long trajectory. Training should consume it
progressively, like a continuous sequence:

```text
step 0 -> step 1 -> step 2 -> ... -> step N
```

The trainer may create internal context windows, target chunks, masks, and
micro-batches for memory management. Those are internal training-reader details.
They must not require a separate authoritative converted dataset artifact.

## Conversation-Order Training Rule

The production training sequence must follow the same order as runtime
inference.

The model is not trained by placing all text in one block and all images in
another block. Qwen already supports interleaved text and image inputs, with
visual position handling through its multimodal position scheme. Training should
therefore preserve the temporal conversation order:

Token and role formatting should use the native Qwen3.6 chat/multimodal format
wherever Qwen already defines the semantics.

Production training format is composed from:

```text
Qwen3.6 native chat / role / multimodal special tokens
project openpilot_like visual-memory special tokens
project GUI action special tokens
```

Do not invent a separate incompatible role-token protocol when Qwen3.6 already
provides the required chat and image/video structure.

The sequence is interleaved by turn. Historical visual observations and
assistant outputs must remain in chronological order:

```text
role=user:
  user task + current/latest observation frame

role=assistant:
  assistant intent text + GUI operation token text

role=tool/observation:
  historical observation represented by one openpilot_like visual-memory token

role=assistant:
  assistant intent text + GUI operation token text

role=tool/observation:
  historical observation represented by one openpilot_like visual-memory token

role=assistant:
  assistant intent text + GUI operation token text

role=tool/observation:
  current/latest observation represented by Qwen native visual tokens

role=assistant:
  current assistant intent text + current GUI operation token text
```

The low-level transition `step_t -> step_t+1` remains useful only for deriving
the operation tokens from adjacent recorded input states. It is not the
production sample-organization rule.

Production loss should supervise assistant turns:

```text
assistant intent text
GUI action tokens
final next-task suggestion when the task segment ends
```

Context should include the preceding user/tool observation turns in the same
order that the runtime loop will see them.

The production trainer must not train only GUI action tokens.

Assistant supervision includes both language and action:

```text
ordinary assistant turn:
  intent text
  GUI action token text

task-terminal assistant turn:
  intent text
  GUI action token text
  suggested next task
```

The next-task suggestion is supervised only when the current turn closes a task
segment and the annotation/session data provides the task-transition target.

The old prompt shape that groups visual memory pads into a single block is not
the production training format:

```text
<|gui_visual_memory_begin|>
<|gui_frame_memory_pad|>
<|gui_frame_memory_pad|>
<|gui_visual_memory_end|>
```

Production format places each historical visual-memory token at its own
observation turn, interleaved with the assistant output that followed it.

Final token-sequence construction must be treated as a correctness-critical
component.

Before using a generated training sequence for real training, tests must inspect
and verify the final model input sequence:

```text
Qwen3.6 native role/chat/image intent is preserved
openpilot_like visual-memory tokens appear at the intended observation turns
GUI action tokens appear only in assistant outputs
assistant intent text, action tokens, and task-transition text have the intended
loss labels
excluded turns remain visible in context but have masked labels
```

This verification should check actual tokenizer outputs, token ids, special
token placement, visual placeholder counts, and label masks. The production
trainer must not rely on an assumed prompt shape that has not been inspected
against the Qwen3.6 tokenizer.

## Long-History Visual Rule

Long video history should not be represented by inserting every historical frame
as full Qwen native image tokens.

The visual split is fixed:

```text
latest/current observation frame:
  Qwen native visual input for high-fidelity current-state perception

historical frames:
  openpilot_like second visual encoder
  -> visual memory bridge
  -> compact visual memory embeddings/tokens
```

This is not merely an overflow policy after the Qwen context is full. It is the
intended model split for both training and inference: current frame high
fidelity through Qwen native vision, historical frames through the second visual
memory model.

Text, assistant outputs, observation markers, current-frame image tokens, and
historical visual-memory tokens still appear in the same chronological context
order.

## Current-Frame Replacement And KV Cache Rule

Qwen native visual tokens are only valid for the current/latest observation of
the current training or inference step.

After a step has been trained or inferred, that same observation becomes
history. At that point it must be represented as an openpilot_like compressed
visual-memory token in later context.

The conversion boundary is the completion of the assistant turn:

```text
latest Qwen-native observation
-> assistant intent/action output is trained or inferred
-> observation is converted to openpilot_like visual memory
-> compressed observation plus assistant output are appended to history_context
```

Therefore the KV cache containing Qwen native visual embeddings for the current
frame cannot be blindly reused as the historical KV cache for the next step.

Reason:

```text
current step representation:
  observation -> Qwen native visual embedding

next step historical representation:
  same observation -> openpilot_like compressed visual-memory embedding
```

These embeddings are different, so their KV cache entries are not
interchangeable.

Training and runtime code must respect this turn boundary:

```text
1. Use Qwen native visual encoding for the latest observation while predicting
   the current assistant output.

2. After the current assistant output is trained/inferred, convert that
   observation into openpilot_like visual memory before it becomes historical
   context.

3. Only KV cache built from the historical compressed representation can be
   merged into the continuing history cache for later steps.
```

This means the long-trajectory trainer cannot treat native-image KV cache as a
simple append-only history cache across observation turns.

## Trainer Turn State Rule

The long-trajectory trainer should maintain an explicit turn boundary.

At each training turn:

```text
latest_observation:
  current frame represented by Qwen native visual inputs

history_context:
  prior user/task text
  prior observation turns represented by openpilot_like visual-memory tokens
  prior assistant intent text
  prior assistant GUI action tokens
  prior task-transition text when present
```

After the current assistant output has been trained:

```text
1. Do not append the Qwen-native current-observation KV cache directly to
   history.

2. Convert the current observation into an openpilot_like compressed visual
   memory representation.

3. Append that compressed observation turn into the chronological
   history_context.

4. Append the current assistant intent/action turn into the same
   history_context.

5. Advance the next frame to latest_observation and encode it through Qwen
   native visual inputs for the next turn.
```

Important:

```text
history_context is one interleaved chronological sequence.
It is not a separate text-history list plus a separate visual-history list.
```

The history order must remain:

```text
compressed observation
assistant intent/action
compressed observation
assistant intent/action
...
```

with task/user context retained according to the max-context policy.

## Context Length Configuration

Production training should expose one user-configurable context length
parameter:

```text
max_context_tokens
```

`max_context_tokens` is the total retained context budget. It covers the full
interleaved conversation context:

```text
task/user text
assistant intent text
assistant GUI action tokens
tool/observation markers
current-frame Qwen native image tokens
historical openpilot_like visual memory tokens
structure tokens
```

Do not expose or name this setting as `prefill`.

Reason:

```text
In long-running training/inference, previously processed history already has
KV cache. Only newly appended prediction/observation spans need to be forwarded
and connected to the existing KV cache. "Prefill" is an execution detail, not
the user-facing configuration concept.
```

This setting must exist as program configuration and must be exposed in the
desktop client's future training view so the user can tune it before starting
training.

Do not expose `max_target_loss_tokens` in the production trainer.

Reason:

```text
Because each turn alternates Qwen native visual encoding for the current frame
and openpilot_like compressed visual memory for historical frames, the trainer
does not naturally batch multiple assistant supervision targets into one long
target span.

Each training step supervises one assistant turn:
  current intent text
  current GUI action tokens
  optional current next-task suggestion
```

If a single assistant turn is unexpectedly too long for the remaining context
budget, that is a data/configuration issue to surface explicitly, not something
to silently split through a separate target-loss chunk parameter.

When the interleaved context exceeds `max_context_tokens`, truncation should
primarily remove old trajectory turns:

```text
old historical observation turns
old historical assistant intent text
old historical GUI action tokens
old task-transition text after it is no longer needed as immediate context
```

The trainer should preserve high-priority instruction context:

```text
role=system system-level instructions, when present
role=user task input / current user objective
current/latest observation turn
current assistant target turn
```

In other words, context truncation is a sliding-window policy over the old
interleaved history, not a policy that drops the user task or system
instructions first.

When truncation happens, do not delete all historical frames or all historical
intent/action turns. The model still needs near-history continuity.

Initial default policy:

```text
after context overflow, compress retained near-history trajectory to about
30% of max_context_tokens, after preserving system/user instructions and the
current turn requirements.
```

The retained 30% near-history must remain interleaved:

```text
historical compressed observation
historical assistant intent/action
historical compressed observation
historical assistant intent/action
...
```

Do not keep only text history or only visual history.

## gui_actions.jsonl Conversion Removal Rule

The old conversion path that exports session data into `gui_actions.jsonl` is
not the production training path.

Historical/debug path:

```text
recording session
-> export_recording_session_actions.py
-> gui_actions.jsonl
-> load_gui_action_jsonl
-> GuiActionBatchCycler
```

Confirmed direction:

```text
Do not use gui_actions.jsonl as a required production training artifact.
Do not build the client training workflow around exporting gui_actions.jsonl.
Do not treat gui_actions.jsonl records as the canonical training dataset.
```

Future implementation should clear this conversion path from production code and
client surfaces. If any export remains temporarily, it must be explicitly marked
as a legacy/debug compatibility tool, not a production training dependency.

## Current Implementation Gap

The codebase already has a partial direct-session path:

```text
--recording-session-dir
```

Current behavior converts session steps in memory into supervised action sample
objects. This avoids writing `gui_actions.jsonl`, but it is still conceptually
closer to a per-sample cycler than to a true long-trajectory training reader.

Required production behavior:

```text
direct session trajectory reader
source-step training-validity resolution
context-preserving loss masks
current-frame Qwen native visual preprocessing inside the reader
future historical openpilot-like visual clip construction inside the reader
```

## Training Validity Rule

Training validity is a loss-mask concept whose authoritative source is the
session annotation data itself.

For a source step `step_t`:

```text
include:
  action target for step_t -> step_t+1 participates in loss
  frame/state remains available in context

exclude:
  the full assistant turn for step_t does not participate in loss
  frame/state remains available in context
```

Equivalent training behavior:

```text
resolved mode = exclude -> all labels for that source step's assistant turn are masked
resolved mode = include -> assistant intent/action/next-task labels are supervised
```

The training reader should resolve the mode directly from the session data:

```text
frame_training_overrides[step_t]
latest matching training_segments entry
default include
```

Do not maintain a second authoritative flag such as `metadata.exclude_from_loss`
inside the production training path. Derived fields such as `exclude_from_loss`
or `keep_in_context` may appear in legacy/debug reports temporarily, but the
production trainer should not depend on them.

## Metadata Removal Rule

The old sample-conversion path creates per-record `metadata` as a side channel
for debugging and JSONL export.

Examples:

```text
step_index
target_step_index
frame_path
task_segment
intent_segment
training_validity
input_state
target_input_state
```

For production long-trajectory training this is unnecessary. The trainer should
read the authoritative session and step structures directly instead of carrying
duplicated metadata through intermediate sample objects.

Future cleanup should remove the production dependency on this metadata layer.
The resulting training code should be simpler:

```text
session timeline -> trajectory reader -> tensors and label masks
```

When a source step resolves to `exclude`, the mask applies to the entire
assistant turn:

```text
assistant intent text: masked
GUI action tokens: masked
task-terminal next-task suggestion: masked
```

The observation and surrounding history still remain in context. Exclusion
removes supervision, not chronology.

For excluded turns, the history still keeps the full recorded turn content:

```text
observation / frame representation
assistant intent text
GUI action token text
task-transition text when present
```

Those tokens/embeddings remain visible to later context so the model can
understand what happened in the recorded trajectory. They simply do not produce
loss at the excluded turn.

## Training Window Client Configuration

The earlier training memory budget already defined the layer-rotation terms:

```text
train_layer_window_size:
  number of consecutive Qwen backbone layers trained in one rotation

train_layer_window_steps:
  number of optimizer steps before rotating to the next layer window
```

These remain the production concepts for full Qwen training.

The desktop client should expose:

```text
train_layer_window_size
train_layer_window_steps
```

Meaning:

```text
train_layer_window_size:
  how many Qwen layers are trainable at the same time in the current training
  window

train_layer_window_steps:
  how many optimizer steps the current window runs before the trainer rotates
  to the next window
```

The desktop client should not expose:

```text
train_window_index
train_window_count
train_layers_per_run
```

Reason:

```text
The production target is full-parameter training through automatic window
rotation. The user should not manually choose the starting window or how many
windows to cover. The trainer should determine progress from checkpoints and
continue rotating through the full Qwen backbone.
```

Resume behavior should be checkpoint-driven:

```text
if a matching checkpoint exists:
  resume the corresponding layer window and step

if no matching checkpoint exists:
  start from the first required production window

after train_layer_window_steps:
  rotate automatically to the next layer window
```

Base model dependency during resume:

```text
if no full epoch checkpoint or full production artifact exists:
  use base_model_path as the source for original Qwen parameters

if a full epoch checkpoint or full production artifact exists:
  resume directly from that full artifact
  ignore base_model_path for parameter loading
```

Full production parameters means:

```text
Qwen backbone layers
Qwen token embedding
Qwen lm_head
Qwen native visual tower
Qwen non-layer language parameters
openpilot_like memory encoder
visual memory bridge
tokenizer and added GUI/openpilot_like special-token configuration
```

The final production export must be self-contained for inference. It should not
require an external base Qwen directory to recover trained parameters.

## Checkpoint Manifest Rule

Every production training output directory must contain a manifest that declares
whether the artifact is a full epoch checkpoint or a final full production
model.

The desktop client and trainer should not infer this from loose file existence.
They should read the manifest.

```text
artifact_type:
  full_epoch_checkpoint | full_production_model

if artifact_type == full_epoch_checkpoint:
  resume must load directly from this artifact
  base_model_path is ignored for parameter loading

if artifact_type == full_production_model:
  resume and inference must load directly from this artifact
  base_model_path is ignored for parameter loading
```

Production checkpoint retention should be epoch-level and full-weight:

```text
after one complete epoch over the concatenated selected sessions:
  save a full-weight checkpoint
  verify the new checkpoint manifest and required files
  delete the previous full-weight checkpoint to save disk space

normal resume:
  resume from the latest verified full epoch checkpoint

mid-epoch interruption:
  current incomplete epoch progress does not need to become a user-facing
  checkpoint in the simplified production GUI
```

Stop behavior:

```text
Stop means stop immediately.

The trainer does not need to finish the current epoch before stopping.
The current incomplete epoch's training effect may be lost.
The next resume starts from the latest verified full epoch checkpoint.
```

Start / resume behavior:

```text
Start:
  initialize from base_model_path
  create or reset the selected output_dir training state
  begin at completed_epochs = 0

Resume:
  if a latest verified full epoch checkpoint exists:
    load it and continue from completed_epochs recorded in its manifest
    ignore base_model_path for parameter loading

  if no verified full epoch checkpoint exists:
    initialize from base_model_path
    begin at completed_epochs = 0
```

This simplifies the user-facing progress model:

```text
epoch = one full pass over all selected sessions
checkpoint = full weights at an epoch boundary
step = local counter for the current layer-window execution and loss logging
```

The manifest must record enough tokenizer / special-token identity to prevent
token-id mismatches between training, resume, and inference:

```text
final_vocab_size
embedding_rows
lm_head_rows
tokenizer_vocab_hash
added_tokens_hash
gui_token_schema_version
openpilot_like_visual_token_schema_version
qwen_chat_multimodal_token_compatibility
```

For full production exports, the actual tokenizer files must be included in the
artifact:

```text
tokenizer.json
tokenizer_config.json
added_tokens.json, if present
special_tokens_map.json, if present
other tokenizer files required by the base Qwen tokenizer
```

The manifest should also record training resume state:

```text
completed_epochs
current_epoch_sequence_position
current_layer_window
steps_in_current_window
train_layer_window_size
train_layer_window_steps
optimizer_state_location: cpu
base_model_fingerprint, if a base model was used as a source
```

## Memory Configuration Rule

The desktop client should not expose or actively set direct VRAM cap fields in
the first production training view.

Do not expose:

```text
cuda_safety_margin_gb
resident_vram_limit_gb
```

Reason:

```text
If training runs out of GPU memory, the preferred controls are the actual
training-memory-shaping parameters:
  max_context_tokens
  gradient_bucket_layers
  gpu_resident_chunk_layers
  checkpoint_recompute_layers

Do not treat a user-facing VRAM limit as the primary way to make training fit.
```

Production optimizer placement rule:

```text
All optimizer state lives in CPU memory.

Do not use "resident optimizer" as a production concept. Earlier log entries
that mention resident visual optimizer / resident optimizer state are historical
experiment notes and should not define the production trainer.
```

CPU budget candidate B remains the current reference budget for this design:

```text
40-layer main-backbone bf16 host params: 67.29 GB
6-layer train window fp32 Adam m/v:       40.35 GB
non-backbone fp32 Adam m/v:              15.49 GB
CPU mirror gradient bucket, 4 layers:     6.73 GB
total:                                  129.86 GB
```

Advanced memory settings may expose:

```text
gradient_bucket_layers
gpu_resident_chunk_layers
checkpoint_recompute_layers
```

Meanings:

```text
gradient_bucket_layers:
  GPU gradient bucket capacity measured in Qwen backbone layers

gpu_resident_chunk_layers:
  number of Qwen layers materialized/resident on GPU per chunk

checkpoint_recompute_layers:
  autograd checkpoint recompute granularity measured in Qwen layers
```

Initial production defaults should follow the real full-size visual training
smoke that was already recorded in the training memory log:

```text
train_layer_window_size: 6
gradient_bucket_layers: 4
gpu_resident_chunk_layers: 1
checkpoint_recompute_layers: 4
```

The previously documented default `train_layer_window_steps` remains:

```text
train_layer_window_steps: 100
```

## Client Integration Direction

The desktop client should get a dedicated production training area only after
the training rules above are implemented or explicitly surfaced as blocked.

The client training area should be a dedicated production training tab/section.
It must not expose the tiny model path as a production option.

The initial training GUI should be built around:

```text
select/open recording session
show session/video duration as the training data timeline
select/show base_model_path
select output/resume directory
edit production training parameters
start training
pause/stop training
resume training
show logs and metrics
show checkpoints/exports
run production evaluation
```

Training parameter grouping:

```text
default settings:
  session_dirs
  base_model_path
  output_or_resume_dir
  target_epochs
  max_context_tokens
  train_layer_window_size
  train_layer_window_steps

advanced memory/window settings:
  gradient_bucket_layers
  gpu_resident_chunk_layers
  checkpoint_recompute_layers
```

The GUI should include a loss table / loss curve for training inspection:

```text
x-axis / row key: local metric step
primary value: loss
optional context: epoch, sequence position, session id, layer window
```

Purpose:

```text
make it easy to inspect whether the current 50-minute or multi-session training
run is learning or diverging
```

The loss table may use a monotonically increasing metric row internally, but
user-facing training progress should be represented by completed epochs and the
current position on the concatenated video/session timeline.

The GUI should include a runtime status panel:

```text
current_layer_window
steps_in_current_window
completed_epochs
current_epoch_sequence_position
current_session_id
gpu_peak_memory
gpu_current_memory, if available
cpu_memory_estimate
cpu_current_memory, if available
last_checkpoint_time
last_checkpoint_path
artifact_type: full_epoch_checkpoint | full_production_model
```

Progress should be shown against the original long training sequence, not
against exported JSONL batches.

```text
timeline unit: video time / minutes from the selected recording sessions
selected sessions are concatenated into one logical training sequence
target_epochs: number of complete passes requested for this training run
epoch_count: number of complete passes over all selected sessions
current_epoch_position: current time position inside the concatenated sequence
progress display: completed_epochs / target_epochs + current epoch progress bar
```

Example interpretation:

```text
selected training data: 50 minutes across one or more sessions
completed epochs: 2
current epoch position: 17.5 / 50 minutes
display: epoch 3, 35% through the concatenated selected sequence
```

The progress bar should preserve session boundaries for readability:

```text
session_1: 0.0 - 12.0 minutes
session_2: 12.0 - 34.5 minutes
session_3: 34.5 - 50.0 minutes
```

An epoch is complete only after the trainer has consumed every selected session
once in sequence.

When completed_epochs reaches target_epochs:

```text
save/verify the final full production model artifact
mark artifact_type = full_production_model
stop training automatically
```

Training data selection should therefore support multiple session directories:

```text
session_dirs:
  - path/to/session_1
  - path/to/session_2
  - path/to/session_3
```

The data path remains the direct session path:

```text
select/open current session or multiple sessions
run dataset/session inspection
show trajectory and loss-mask statistics
start/resume Qwen train-schedule
show metrics and checkpoints
run production evaluation
```

It must not start by exporting `gui_actions.jsonl`.

## 2026-06-14 First Production Session Training Implementation Pass

Implemented first production-session training foundation:

```text
guipilot.data.session_training
  reads session.json + steps.jsonl + frames directly
  supports multiple session directories as one concatenated sequence
  resolves training mode directly from:
    frame_training_overrides
    training_segments
    default include
  keeps excluded turns in context while masking their labels
  builds current Qwen native image tensors from raw PNG frames
  builds historical openpilot_like visual memory clips from raw PNG frame pairs
  preserves historical assistant intent/action token text in context
```

Added Qwen CLI modes:

```text
--qwen-mode production-session-inspect
--qwen-mode production-session-train
--session-dir <path> may be repeated
--target-epochs <n>
```

The production GUI training tab was added to `scripts/gui_recorder_app.py`.
It follows the selected B / Loss-first draft:

```text
left rail:
  session dirs
  base model
  output/resume dir
  target epochs
  max context tokens
  train layer window size
  train layer window steps
  advanced memory parameters

center:
  loss curve
  loss table
  epoch/session timeline without keyframe thumbnails

right:
  status/output panel
  memory bars
  resume/stop controls
  checkpoint/status text
```

Updated default memory-shaping parameter:

```text
gpu_resident_chunk_layers: 1
checkpoint_recompute_layers: 4
gradient_bucket_layers: 4
```

Direct D drive session inspection was verified:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-inspect
    --session-dir D:\dnf-session
    --dataset-limit 2
    --max-context-tokens 4096

result:
  qwen_production_turn_count=26709
  qwen_production_included_turn_count=26249
  qwen_production_excluded_turn_count=460
  qwen_production_total_duration_ms=3484491
  qwen_production_first_batch_input_shape=(1, 779)
  qwen_production_first_batch_target_lengths=(11,)
  qwen_production_first_batch_supervised_tokens=11
  qwen_production_first_batch_pixel_values_shape=(2880, 1536)
  qwen_production_first_batch_image_grid_thw=((1, 40, 72),)
  qwen_production_first_batch_mm_image_tokens=720
```

Minimal Qwen production-session loss smoke was verified on `D:\dnf-session`:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-train
    --session-dir D:\dnf-session
    --dataset-limit 1
    --target-epochs 3
    --max-steps 3
    --train-layer-window-steps 3
    --max-context-tokens 2048
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --learning-rate 0.00001
    --output-dir outputs\train\production-session-loss-smoke-3step
    --metrics-jsonl outputs\train\production-session-loss-smoke-3step\metrics.jsonl

result:
  qwen_production_losses_by_window=[[20.125, 19.125, 16.0]]
```

This confirms the first direct-session Qwen training path can run and the loss
can decrease on a repeated tiny slice of the D drive recording data.

Known remaining production gaps:

```text
full epoch checkpoint/export is not complete yet
existing Qwen checkpoint implementation is still window-level
production-session-train currently uses the existing Qwen window trainer as a
  bridge, so exact epoch-boundary full-weight export still needs implementation
tiny/legacy training code still exists in the repository and must be cleaned or
  moved out of production surfaces in a later pass
strict Qwen chat-template token inspection still needs a dedicated test pass
```

## 2026-06-14 Production Session Shared Store And Rotating Schedule Pass

Implemented the next production-training closure layer:

```text
production artifact manifest module:
  guipilot.training.production_checkpoint

manifest format:
  guipilot.production_training_artifact

supported artifact_type:
  full_epoch_checkpoint
  full_production_model

verified full artifact rule:
  manifest must declare full_weight_coverage = true
  manifest must list weight files
  every listed weight file must exist inside the artifact directory
```

The production resume decision is now manifest-driven:

```text
production-session-train resume source:
  if a verified full production artifact exists under --resume-from or output_dir:
    load its safetensors parameter store
    report qwen_production_parameter_source=full_artifact

  otherwise:
    load the base Qwen safetensors into a shared CPU master backbone store
    report qwen_production_parameter_source=base_model
```

The Qwen schedule training path now supports a shared CPU master parameter
store:

```text
current train window optimizer:
  receives only the selected layer-window subset

resident manager:
  receives the shared master store
  can materialize already-updated prior windows as later context
```

This fixes the earlier bridge limitation where each trained window could reload
from the original base safetensors and lose updates from previous windows.

Production session training now uses a rotating schedule instead of a one-pass
window list:

```text
total_steps = selected_session_turn_count * remaining_epochs
remaining_epochs = target_epochs - resume_completed_epochs

for each segment:
  train current window for up to train_layer_window_steps
  advance to the next Qwen layer window
  wrap back to window 0 when all windows have been visited
  continue until total_steps are consumed
```

This matches the confirmed semantics:

```text
epoch = one complete pass over the concatenated selected sessions
step = one supervised assistant turn
train_layer_window_steps = local number of steps before rotating the train window
```

Client command rule:

```text
The production GUI "start training" command must pass:
  --max-steps 0

Reason:
  the historical CLI default max_steps=10 is a smoke-test default
  production GUI training must consume target_epochs over all selected sessions
  max_steps=0 means no step cap in production-session-train
```

Added tests for:

```text
production manifest verification and latest artifact discovery
safe pruning of older verified full epoch artifacts
safetensors save/load roundtrip for a CPU parameter store
shared master store propagation into train windows
rotating schedule step consumption and window wraparound
production-session CLI use of the shared master store
```

Verified full test suite:

```text
python -m pytest -q
result: passed
```


## 2026-06-14 Startup Memory And Time Profiling Requirement

The next production-training update should focus on training efficiency and
memory observability before adding more training features.

The memory profile should not be a noisy per-step dump by default. It should be
a startup self-check, similar in spirit to an inference engine memory planner.
The trainer should prove that the selected configuration can fit before the
long training run starts.

Startup memory self-check requirements:

```text
1. Allocate and report static GPU memory first.

   This includes:
     GPU-resident non-backbone parameters
     GPU-resident gradients for non-backbone parameters
     current Qwen resident / prefetch window parameter space
     GPU gradient bucket space
     any persistent visual-module GPU state

   Optimizer state remains CPU-resident by design and must not be reported as a
   GPU resident optimizer budget.

2. Pre-allocate training KV-cache blocks at startup.

   This requires an explicit training-side KV-cache block data structure, not
   an accidental DynamicCache created inside a single forward.

   The allocation must be based on:
     configured maximum context length
     configured maximum prediction chunk length
     selected Qwen layer count / hidden shape / dtype
     selected batch construction mode

3. Run an extreme memory pressure check before real training.

   The check should simulate the worst supported case for the current config:
     full retained history context
     maximum current prediction chunk
     current Qwen native visual frame
     compressed historical visual memory tokens
     active trainable layer window
     active gradient bucket

   If this fails, fail fast with a useful report instead of entering training.

4. Estimate per-layer forward activation pressure under the extreme case.

   Run a controlled forward pass and record the memory delta at each layer
   boundary after explicit cleanup. This is used to estimate activations that
   survive to backward.

5. Record peak temporary pressure without explicit cleanup.

   Repeat or sample the same extreme path without aggressive cleanup and record
   CUDA allocated/reserved/peak values. This exposes temporary workspace,
   attention kernel pressure, tensor copies, fragmentation, and allocator
   behavior.

6. Record attention backend status.

   The report must state whether the Qwen attention path is using the intended
   fast kernels or a fallback implementation. At minimum record:
     flash-linear-attention availability
     causal-conv1d availability
     PyTorch CUDA SDPA backend flags where relevant
```

The static GPU memory report should expose a clear breakdown:

```text
resident_params_bytes
resident_gradients_bytes
prefetch_window_params_bytes
gradient_bucket_bytes
kv_cache_reserved_bytes
visual_persistent_bytes
cuda_allocated_after_static_init_bytes
cuda_reserved_after_static_init_bytes
cuda_free_after_static_init_bytes
cuda_total_bytes
```

The pressure-check report should expose:

```text
max_context_tokens
max_prediction_chunk_tokens
effective_sequence_tokens
layer_forward_activation_estimate_bytes
temporary_peak_bytes
cuda_peak_allocated_bytes
cuda_peak_reserved_bytes
fits_config: true / false
failure_reason, when false
```

Time profiling is separate from the startup memory self-check. It should be
recorded for selected steps or when profiling is explicitly enabled.

Per-step time profile should split one training step into:

```text
data_prepare_seconds
visual_prepare_seconds
qwen_window_materialize_seconds
forward_seconds
backward_seconds
gradient_bucket_seconds
cpu_optimizer_seconds
evict_seconds
metrics_seconds
cuda_sync_overhead_seconds
step_seconds_total
```

CUDA timing must synchronize at stage boundaries when profiling is enabled, so
asynchronous kernels do not shift work into later stages.

Future contiguous/continuous batch training:

```text
The future trainer should support one step containing multiple consecutive
supervision points from the same long trajectory:

  sample 1 predicts t+1
  sample 2 starts from known t+1 state and predicts t+2
  sample 3 starts from known t+2 state and predicts t+3

This is not a random JSONL batch. It is a continuous trajectory chunk whose
history, model outputs, visual observations, and action text remain ordered.

The startup memory self-check must include this future maximum prediction chunk
shape when computing whether the configured context and KV-cache allocation fit.
```

Confirmed current gap:

```text
The current production probe only reports coarse CUDA allocated / peak allocated
values in training metrics. It does not yet implement startup memory planning,
KV-cache block preallocation, stage memory attribution, per-layer activation
pressure measurement, or attention backend reporting in training metrics.
```

## 2026-06-14 Stage CUDA Training Probe

A real production-session training probe was run against:

```text
session_dir: D:\dnf-session
duration: 58:04.491
production samples / epoch: 26709
target_epochs: 10
planned total steps: 267090
```

Important runtime finding:

```text
The environment initially had CPU-only torch installed.
The trainer accepted --device cuda but silently fell back to CPU.
This produced misleading high Windows PrivateMemory readings and violated the
planned GPU-resident training design.
```

Fixes applied:

```text
1. CUDA requests now fail fast when torch.cuda.is_available() is false.
   production-session-train checks this before loading large weights.

2. The base-model production master store now loads backbone layers only.
   This matches the documented 40-layer main-backbone bf16 host budget.

3. CPU AdamW updates are chunked with update_chunk_numel=1,048,576.
   This avoids large full-parameter fp32 temporary tensors during updates.

4. Layer gradient transfer no longer performs an extra CPU clone after D2H copy.

5. Qwen training step applies gradients in groups bounded by
   gradient_bucket_layers, while preserving one Adam step per training step.

6. The training GUI can be launched directly into the training tab with
   --start-tab training, --training-output-dir, --training-target-epochs, and
   --training-metrics-path for inspection.

7. GUI training status now reads latest metrics for current window, window step,
   current session, epoch position, checkpoint, CUDA current, and CUDA peak.
```

Environment correction:

```text
installed torch: 2.11.0+cu128
torch.cuda.is_available(): true
GPU: NVIDIA GeForce RTX 5090
CUDA runtime reported by torch: 12.8
```

CUDA probe command shape:

```text
python scripts\train_gui_vla.py
  --backend qwen
  --qwen-mode production-session-train
  --model-path C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B
  --session-dir D:\dnf-session
  --target-epochs 10
  --max-steps 2
  --max-context-tokens 32768
  --train-layer-window-size 6
  --train-layer-window-steps 100
  --gradient-bucket-layers 4
  --gpu-resident-chunk-layers 1
  --checkpoint-recompute-layers 4
  --learning-rate 0.00001
```

Probe output:

```text
output_dir:
  outputs\train\stage-epoch10-cuda-probe-20260614_044044

metrics:
  outputs\train\stage-epoch10-cuda-probe-20260614_044044\qwen-production-session-metrics.jsonl

GUI screenshot:
  outputs\train\stage-epoch10-cuda-probe-20260614_044044\gui_training_tab_screenshot_final.png
```

Measured result:

```text
step 1 loss: 18.125
step 2 loss: 15.875
loss direction: decreased

step 1 seconds: 39.0319
step 2 seconds: 35.4104
average step seconds: about 37.22

CUDA peak allocated:
  step 1: 29.784 GB
  step 2: 31.444 GB

metrics target_steps: 267090
metrics epoch_steps: 26709
latest epoch_position: 2
```

Memory interpretation:

```text
Windows PrivateMemory includes CUDA/WDDM committed memory and should not be
used alone as the CPU host-memory budget signal.

During the CUDA probe, process WorkingSet was close to the documented CPU budget
tier, while CUDA peak was reported separately by torch metrics.
```

GUI verification:

```text
Loss chart rendered the two metrics points and the downward line.
Loss table rendered step, epoch, position, window, loss, and session.
Epoch/session timeline rendered current position and total planned steps.
Right status panel rendered current_window, window_step, session id,
epoch_position, and checkpoint.
GPU current / GPU peak bars are driven by metrics cuda_allocated_bytes and
cuda_peak_allocated_bytes.
```

Full 10-epoch caution:

```text
The probe validated the end-to-end GUI -> trainer -> metrics -> GUI path under
target_epochs=10, but intentionally used --max-steps 2.

At the measured early-step average, 267090 steps would be on the order of
115 days before later optimization. A full 10-epoch run is not practical yet
without further throughput work.
```

Re-verified direct D drive session inspection:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-inspect
    --session-dir D:\dnf-session
    --dataset-limit 2
    --max-context-tokens 4096
    --device cpu

result:
  qwen_production_turn_count=26709
  qwen_production_included_turn_count=26249
  qwen_production_excluded_turn_count=460
  qwen_production_total_duration_ms=3484491
  qwen_production_sample_count=2
  qwen_production_first_batch_input_shape=(1, 779)
  qwen_production_first_batch_supervised_tokens=11
  qwen_production_first_batch_pixel_values_shape=(2880, 1536)
```

Verified shared-store production training smoke on `D:\dnf-session`:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-train
    --session-dir D:\dnf-session
    --dataset-limit 1
    --target-epochs 3
    --max-steps 3
    --train-layer-window-steps 3
    --max-context-tokens 2048
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --learning-rate 0.00001
    --output-dir outputs\train\production-session-shared-store-loss-smoke-3step
    --metrics-jsonl outputs\train\production-session-shared-store-loss-smoke-3step\metrics.jsonl

result:
  qwen_production_parameter_source=base_model
  qwen_production_requested_steps=3
  qwen_production_window_segment_count=1
  qwen_production_window_indices=(0,)
  qwen_production_losses_by_window=[[20.125, 19.125, 16.0]]
```

The metrics JSONL was written at:

```text
outputs\train\production-session-shared-store-loss-smoke-3step\metrics.jsonl
```

Known remaining production gaps after this pass:

```text
epoch-boundary full production export is still not connected to the trainer
custom openpilot_like visual module state is still not preserved as a
  production CPU optimizer state across all rotating segments
Qwen native visual / non-backbone full-parameter CPU optimizer is still not
  converted to the final CPU-only optimizer rule
CUDA memory metrics in the existing metrics writer still report 0 in the smoke
tiny/legacy code still exists outside the production GUI path
strict Qwen chat-template token inspection still needs a dedicated test pass
```

## 2026-06-14 Epoch Artifact Callback And History Vision Fix

Implemented epoch-boundary artifact callback wiring for
`production-session-train`:

```text
train_qwen_rotating_schedule now accepts:
  epoch_steps
  initial_completed_epochs
  on_epoch_complete
  resident_training_state

when completed_steps reaches an epoch boundary:
  on_epoch_complete(completed_epoch) is called
```

The production CLI callback now saves a production artifact at epoch boundaries:

```text
if completed_epoch < target_epochs:
  artifact_type = full_epoch_checkpoint

if completed_epoch >= target_epochs:
  artifact_type = full_production_model
```

Artifact files currently written:

```text
qwen_model.safetensors
gui_resident_modules.safetensors, when resident visual modules were used
tokenizer/* copied from the base model when present
guipilot_production_manifest.json
```

Manifest verification remains strict:

```text
verified requires:
  full_weight_coverage = true
  qwen_model.safetensors exists
  gui_resident_modules.safetensors exists when listed
  all listed weight files exist

full_weight_coverage currently requires:
  Qwen store covers every base Qwen safetensors key
  memory_encoder state exists
  memory_bridge state exists
```

This prevents a first-frame-only smoke run from being mislabeled as a complete
production artifact.

Resident visual state is now carried across rotating schedule segments:

```text
resident_training_state.module_state
resident_training_state.optimizer_state
resident_training_state.parameter_names
resident_training_state.parameter_count
```

This fixes the earlier issue where Qwen native visual / openpilot_like visual
updates could be lost when each layer-window segment rebuilt the model.

Production training CLI cleanup:

```text
scripts/train_gui_vla.py / guipilot.training.cli now accepts only:
  --backend qwen

removed from the production training entrypoint:
  --backend tiny
  --backend tiny-windowed
  --backend tiny-layerwise-window
```

The tiny modules and their unit tests still exist as dev/test helpers, but they
are no longer exposed through the production training CLI.

Fixed a direct-session history vision bug:

```text
problem:
  the first session sample has no history frame
  later samples do have history frames
  train-loop previously inspected only the first batch
  therefore GUI visual modules could remain on meta device

fix:
  SessionTrainingBatchCycler exposes may_use_visual_memory
  train-loop materializes GUI visual modules if any selected session sample has
  history_frame_pairs
```

Fixed openpilot_like visual memory input sizing:

```text
openpilot_like encoder expects:
  history_clips shape: 12 x 384 x 672
  stage2 tokens: 24 x 42 = 1008

rgb_pair_to_yuv420_12ch halves RGB height/width

therefore session_training now loads historical RGB frames at:
  768 x 1344

after YUV420 conversion:
  12 x 384 x 672
```

Verified D drive history-vision smoke:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-train
    --session-dir D:\dnf-session
    --dataset-limit 3
    --target-epochs 1
    --max-steps 2
    --train-layer-window-steps 2
    --max-context-tokens 2048
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --learning-rate 0.00001
    --output-dir outputs\train\production-session-history-smoke-2step
    --metrics-jsonl outputs\train\production-session-history-smoke-2step\metrics.jsonl

result:
  qwen_production_parameter_source=base_model
  qwen_production_requested_steps=2
  qwen_production_window_indices=(0,)
  qwen_production_saved_artifacts=[]
  qwen_production_losses_by_window=[[19.625, 18.0]]
```

This smoke intentionally used `max_steps=2 < epoch_steps=3`, so no artifact was
saved. It verifies that the second step can pass through historical
openpilot_like visual memory without crashing and that loss decreases on the
D-drive recording slice.

Verified tests:

```text
python -m pytest -q
result: passed
```

Known remaining production gaps after this pass:

```text
full-epoch artifact callback is wired, but a real full D-drive epoch artifact
  has not been produced because that would write very large safetensors
non-backbone/native visual optimization still uses a resident torch optimizer
  internally; state is persisted across segments, but this is not yet the final
  all-CPU optimizer rule
strict Qwen chat-template token inspection still needs a dedicated test pass
tiny/dev helper modules still exist outside the production training CLI
CUDA memory metrics in the existing metrics writer still report 0 in smoke logs
```

## 2026-06-14 Production Role Sequence And D-Drive Smoke Retest

Implemented the production session token sequence pass.

Direct-session training samples now build the model input in Qwen role order:

```text
<|im_start|>system
system prompt
<|im_end|>

<|im_start|>user
<|gui_context_begin|>
<|gui_task_begin|> task text <|gui_task_end|>
<|gui_context_end|>
<|im_end|>

historical turns, repeated when retained:
  <|im_start|>observation
  <|gui_context_begin|>
  <|gui_visual_memory_begin|>
  <|gui_frame_hidden|> <|gui_frame_dt|> <dt_token>
  <|gui_frame_memory_pad|> <|gui_frame_sep|>
  <|gui_visual_memory_end|>
  <|gui_context_end|>
  <|im_end|>

  <|im_start|>assistant
  historical intent text
  <|gui_action_begin|> ... <|gui_action_end|>
  <|im_end|>

current turn:
  <|im_start|>observation
  <|gui_context_begin|>
  <|gui_current_image_begin|>
  <|vision_start|><|image_pad|>...<|image_pad|><|vision_end|>
  <|gui_current_image_end|>
  <|gui_context_end|>
  <|im_end|>

  <|im_start|>assistant
```

The supervised target is only the current assistant payload:

```text
current intent text
<|gui_action_begin|> ... <|gui_action_end|>
<|im_end|>
```

Loss masking remains unchanged:

```text
context tokens: labels = -100
included target tokens: labels = target token ids
excluded target tokens: labels = -100
```

History truncation now retains whole historical observation/assistant turns.
It no longer cuts the middle of a role block, visual memory block, or GUI action
block. System, user task, current observation, and current assistant start are
kept fixed. Older history is retained from the nearest past turns within the
configured `history_context_ratio` budget.

Added sequence inspection support:

```text
inspect_session_training_sample_markers(sample)
```

The inspection marks Qwen role tokens, Qwen native vision tokens, GUI context
tokens, openpilot_like memory pad tokens, and GUI action begin/end tokens. This
is intended for tests and for the future client-side/debug sequence view.

Verified marker order on `D:\dnf-session` with the real local Qwen tokenizer:

```text
sample=0:
  context_len=767
  target_len=13
  image_tokens=720
  history_slots=0
  image_pad_count=720

sample=1:
  context_len=797
  target_len=13
  image_tokens=720
  history_slots=1
  sequence contains:
    <|gui_visual_memory_begin|>
    <|gui_frame_memory_pad|>
    <|gui_visual_memory_end|>
    <|gui_action_begin|> ... <|gui_action_end|>
    <|gui_current_image_begin|>
    <|vision_start|> 720 x <|image_pad|> <|vision_end|>
```

Retested D-drive production session smoke after the sequence change:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-train
    --session-dir D:\dnf-session
    --dataset-limit 3
    --target-epochs 1
    --max-steps 2
    --train-layer-window-steps 2
    --max-context-tokens 2048
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --learning-rate 0.00001
    --output-dir outputs\train\production-session-sequence-smoke-2step
    --metrics-jsonl outputs\train\production-session-sequence-smoke-2step\metrics.jsonl

result:
  qwen_production_parameter_source=base_model
  qwen_production_requested_steps=2
  qwen_production_window_indices=(0,)
  qwen_production_saved_artifacts=[]
  qwen_production_losses_by_window=[[18.25, 16.625]]
```

This verifies that the role-ordered production sequence still runs through the
real Qwen window training path and that loss decreases on the selected D-drive
slice.

Verified tests after this pass:

```text
python -m pytest tests\test_session_training.py -q
result: passed

python -m pytest -q
result: passed
```

Known remaining production gaps after this pass:

```text
full-epoch artifact callback is wired, but a real full D-drive epoch artifact
  has not been produced because that would write very large safetensors
runtime inference still has older prompt helpers and should be aligned with this
  production role sequence before live client inference is trusted
tiny/dev helper modules still exist outside the production training CLI
CUDA memory metrics in the existing metrics writer still report 0 in smoke logs
```

## 2026-06-14 Long Task Change Workflow Rule

For upcoming larger tasks, follow this order:

```text
1. Write the requirement, confirmed assumptions, open boundaries, and expected
   verification result into the project log first.
2. Only after the log captures the intended behavior, start code changes.
3. Keep implementation scoped to the logged requirement.
4. After implementation, run relevant tests and record any important result or
   remaining gap back into the log when it affects the training/client workflow.
```

This is now the default workflow for long training/client integration tasks.

## 2026-06-14 Intention Tag Requirement

Problem observed during manual annotation:

```text
large-scale video data may be tens, hundreds, or thousands of hours
complete intent annotation for every frame/turn is not realistic
many training turns will only have action supervision and no human intent text
```

Runtime requirement:

```text
the model should still be able to emit explicit intent/thought text when useful
before emitting GUI action tokens
the intent text improves action prediction and gives the upper agent a readable
next-step signal for autonomous loop execution
```

Training/inference sequence rule:

```text
assistant output before action:
  <intention>
  intent text, when present
  </intention>
  <|gui_action_begin|> ... <|gui_action_end|>

GUI action token text is not inside the intention tags.
```

No-intent training turns:

```text
if a turn has no human intent annotation, the trainer should still produce a
valid action-only assistant target
the action remains supervised normally
the intention tag block may be omitted for empty intent text
```

Tokenizer rule:

```text
<intention> and </intention> are production special tokens
they are separate from GUI action tokens and are used only to bracket natural
language intent text before the action block
```

Implementation order:

```text
1. Add stable tokenizer support for the two intention tags.
2. Wrap session-training assistant intent text with the tags.
3. Keep labels/loss masking unchanged: context masked, target supervised only
   for included turns.
4. Add tests that inspect the final target token order and verify GUI action
   tokens are outside the intention block.
5. Align inference prompt/runtime output expectations with the same format.
```

## 2026-06-14 CPU Visual Optimizer Pass

Replaced the resident visual/non-backbone torch optimizer in the production Qwen
window training path with a CPU AdamW wrapper.

New behavior:

```text
resident module parameters:
  materialized on active device for forward/backward

resident module gradients:
  copied to CPU after backward

resident optimizer state:
  CpuAdamWStateStore on CPU

resident master parameters:
  CpuMasterParameterStore on CPU

after CPU update:
  updated resident parameters are copied back to the active resident module
```

This covers:

```text
openpilot_like memory_encoder
openpilot_like memory_bridge
Qwen native visual tower, when current-image training is active
```

The wrapper keeps the old training/checkpoint call surface:

```text
zero_grad(...)
step()
state_dict()
load_state_dict(...)
param_groups
```

so the rotating schedule and checkpoint restore flow did not need a large
rewrite. Checkpointed resident optimizer state is now CPU AdamW state rather than
torch AdamW state.

Production CLI output was also corrected for `production-session-train`:

```text
use_cpu_optimizer=True
optimizer_state_location=cpu
```

Retested D-drive production session smoke after the CPU visual optimizer change:

```text
command:
  python scripts/train_gui_vla.py
    --backend qwen
    --qwen-mode production-session-train
    --session-dir D:\dnf-session
    --dataset-limit 3
    --target-epochs 1
    --max-steps 2
    --train-layer-window-steps 2
    --max-context-tokens 2048
    --gpu-resident-chunk-layers 1
    --checkpoint-recompute-layers 4
    --learning-rate 0.00001
    --output-dir outputs\train\production-session-cpu-visual-smoke-2step
    --metrics-jsonl outputs\train\production-session-cpu-visual-smoke-2step\metrics.jsonl

result:
  qwen_production_parameter_source=base_model
  qwen_production_requested_steps=2
  qwen_production_window_indices=(0,)
  qwen_production_saved_artifacts=[]
  qwen_production_losses_by_window=[[17.375, 17.25]]
```

Verified tests after this pass:

```text
python -m pytest tests\test_qwen_window_training_probe.py tests\test_qwen_window_checkpoint.py -q
result: passed

python -m pytest tests\test_training_cli.py tests\test_qwen_window_training_probe.py -q
result: passed

python -m pytest -q
result: passed
```

Known remaining production gaps after this pass:

```text
full-epoch artifact callback is wired, but a real full D-drive epoch artifact
  has not been produced because that would write very large safetensors
runtime inference still has older prompt helpers and should be aligned with this
  production role sequence before live client inference is trusted
tiny/dev helper modules still exist outside the production training CLI
CUDA memory metrics in the existing metrics writer still report 0 in smoke logs
```

## 2026-06-14 Intention Tag Implementation Pass

Implemented the production intention tag tokens and wired them into the current
training and inference paths.

Tokenizer/vocab behavior:

```text
<intention>  -> GUI offset 4406
</intention> -> GUI offset 4407

The final GUI vocab size is unchanged.
The two tokens occupy the first two slots of the previous GUI reserved range.
```

Session-training target construction now uses:

```text
if assistant_intent_text is non-empty:
  <intention>
  assistant_intent_text
  </intention>
  newline
  <|gui_action_begin|> ... <|gui_action_end|>
  <|im_end|>

if assistant_intent_text is empty:
  <|gui_action_begin|> ... <|gui_action_end|>
  <|im_end|>
```

The GUI action token block is deliberately outside the intention tags.

Loss masking remains unchanged:

```text
context labels stay ignored
included target turns supervise the whole target sequence
excluded target turns remain ignored, but still enter later history context
```

Inference behavior:

```text
generate_gui_action_from_model / generate_gui_action_from_prompt default to an
empty intention block before constrained GUI action decoding:

  <intention></intention><|gui_action_begin|>...

GuiActionDecodeConfig.pre_action_token_ids can carry a generated intention
prefix before constrained action decoding.

The decode result keeps the full token sequence, including intention tokens.
The control plan parser only receives the GUI action block beginning at
<|gui_action_begin|>.
```

Action-only evaluation behavior:

```text
legacy GUI action JSONL targets remain action-only
token exact accuracy compares the predicted action block against the target
predicted_offsets in eval reports remain action-block offsets
```

Verified tests:

```text
python -m py_compile guipilot\guipilot\models\gui_tokens.py \
  guipilot\guipilot\data\session_training.py \
  guipilot\guipilot\actions\decoder.py \
  guipilot\guipilot\inference\qwen_action.py \
  guipilot\guipilot\eval.py
result: passed

python -m pytest tests\test_gui_tokens.py tests\test_session_training.py \
  tests\test_action_decoder.py tests\test_qwen_action_inference.py -q
result: passed

python -m pytest tests\test_generate_gui_action_smoke.py \
  tests\test_gui_agent_runtime.py tests\test_run_gui_agent_smoke.py \
  tests\test_run_gui_agent_live.py tests\test_gui_action_eval.py -q
result: passed

python -m pytest -q
result: passed
```

## 2026-06-15 Training History Cache And Continuous Batch Requirement

The next training-efficiency design should not treat all history reuse as one
generic KV cache.

Confirmed cache/state split:

```text
Full attention layers:
  store and reuse K/V blocks.

Linear attention layers:
  store and reuse recurrent / convolution state snapshots.
```

Both structures serve historical context reuse, but their data structures and
correctness rules are different. The training implementation may expose one
high-level history-cache abstraction, but internally it must keep full-attention
KV blocks and linear-attention state snapshots separate.

Continuous batch semantics:

```text
Continuous batch is a staircase over one long trajectory, not a random batch of
independent JSONL-like samples.

sample 1:
  committed history cache/state
  + current Qwen-native frame
  + predict <intention>...</intention> and GUI action

sample 2:
  same committed history base
  + sample 1 frame converted to openpilot_like compressed history form
  + sample 1 intention/action text
  + current Qwen-native frame
  + predict <intention>...</intention> and GUI action

sample N:
  can see only the staircase prefix that belongs to sample N.
  It must not see future samples in the same continuous batch.
```

Therefore the trainer must carry explicit metadata for sample visibility,
logical positions, cache reads, and cache writes. It is not sufficient to
flatten tokens from multiple samples and rely on a default causal mask.

Full-attention cache rule:

```text
committed historical K/V blocks:
  shared read-only base across samples

per-sample train-forward K/V:
  private working blocks for the current supervised path

per-sample commit K/V:
  blocks generated from the openpilot_like historical representation
  eligible to become the next committed history
```

The current Qwen-native frame path remains non-committable. K/V generated from:

```text
committed history + current Qwen-native frame + current intention/action
```

must not be appended to the long-term history cache.

Linear-attention state rule:

```text
base_state:
  detached state snapshot produced by already committed history

working_state:
  per-sample state used for current supervised forward

commit_state:
  detached state produced by the separate history-commit path
```

For the supervised path:

```text
committed history + current Qwen-native frame + current intention/action
```

the only committable boundary is the state at the end of the already committed
history. States produced after consuming the Qwen-native current frame are not
valid history states.

To advance history, run a separate commit path:

```text
committed history
+ current frame represented as openpilot_like compressed visual history
+ current <intention>...</intention>
+ current GUI action text
```

The commit path is history maintenance, not the supervised loss path. It should
run detached / no-grad by default, and the resulting full-attention K/V blocks
and linear-attention state snapshots become the next base history.

Backward boundary:

```text
base history cache/state:
  detached context only
  no gradient through previous history

current supervised path:
  current Qwen-native frame
  current <intention>...</intention>
  current GUI action tokens
  participates in forward/backward according to labels

historical tokens:
  remain visible in context
  labels stay ignored

excluded turns:
  remain visible in later context
  labels are fully ignored for the excluded assistant turn
```

The current supervised labels cover only the current assistant output span,
including the intention tag text and the GUI action block when the turn is
included.

Training batch structure:

```text
TrainingScheduleBatch:
  CPU-side semantic plan.

TrainingForwardBatch:
  GPU-side execution tensors and attention/cache metadata.
```

Minimum `TrainingScheduleBatch` fields:

```text
session_id
source_step
sample_index
base_history_id
visible_history_token_count
train_sequence_parts
commit_sequence_parts
loss_spans
position_base
context_token_count_after_commit
```

`position_base` means the logical starting token position of the current
appended train span. For example, if committed history has 12000 tokens, the new
tokens begin at position 12000.

`context_token_count_after_commit` means the historical context length after
the commit path is applied. This is based on the openpilot_like compressed
history representation, not the longer Qwen-native current-image token count.

Minimum `TrainingForwardBatch` fields:

```text
input_ids / input_embeds
positions
cu_seqlens
extend_lens
prefix_lens
full_kv_block_table
out_cache_loc
linear_state_indices
linear_state_commit_indices
labels
loss_mask
```

Position ids must be computed from each sample's logical prefix length and
append length. They must not be computed from the flattened continuous-batch
order alone.

Context truncation rule update:

The long context is a sequence of multiple user tasks and their following
trajectory spans, not one initial user task plus one action history.

Typical context:

```text
system, if present
user task A
  frame / intention / action ...
user task B
  frame / intention / action ...
user task C
  frame / intention / action ...
```

Truncation must preserve:

```text
system, if present
all user task turns
recent interleaved trajectory content
```

When the committed-history context exceeds `max_context_tokens`, deletion should
start from the oldest task trajectory content:

```text
old compressed history frames
old intention text
old GUI action text
```

The user task turns themselves remain as task-boundary anchors. The retained
near-history trajectory should still default to roughly 30% of full context
after overflow, and retained content must remain interleaved in chronological
order.

## 2026-06-15 Continuous Batch Parallel Semantics Correction

The continuous-batch design is corrected to preserve real batching.

Do not run:

```text
train_forward_1 -> commit_1 -> train_forward_2 -> commit_2 -> ...
```

That degenerates into single-sample sequential training and loses the purpose of
continuous batching.

Correct continuous-batch training:

```text
All samples in one continuous batch share the same base history H0.

Each sample has a private suffix after H0.
Later samples may redundantly include earlier known trajectory content inside
their private suffix.

All samples can be forwarded as one batch.
Only each sample's current target span contributes loss.
```

Example:

```text
sample 1:
  H0
  + Qwen-native frame1
  + target intention/action1

sample 2:
  H0
  + openpilot_like frame1
  + known intention/action1
  + Qwen-native frame2
  + target intention/action2

sample 3:
  H0
  + openpilot_like frame1
  + known intention/action1
  + openpilot_like frame2
  + known intention/action2
  + Qwen-native frame3
  + target intention/action3
```

The repeated known trajectory content in later sample suffixes is intentional.
It is redundant compute, but it allows the supervised paths to run as a real
batch while preserving each sample's correct chronological context.

Forward-batch cache/state semantics:

```text
base_history_id:
  one shared H0 for the whole continuous batch

full_kv_base_block_table:
  shared read-only full-attention K/V blocks for H0

full_kv_working_block_table:
  per-sample temporary suffix K/V blocks for the current training forward
  not a commit table
  released after the batch

linear_base_state_indices:
  shared read-only linear-attention state snapshot for H0

linear_working_state_indices:
  per-sample temporary working state slots
  initialized from H0
  released after the batch
```

The working K/V blocks and working linear states are necessary for the attention
kernels to process suffix tokens and suffix-internal causal context. They are
not eligible to become long-term history because the supervised path contains
Qwen-native current-frame representations.

Updated minimum forward-batch fields:

```text
base_history_id
batch_size
sample_suffix_input_ids / sample_suffix_input_embeds
sample_prefix_lens
sample_suffix_lens
sample_positions
full_kv_base_block_table
full_kv_working_block_table
linear_base_state_indices
linear_working_state_indices
labels
loss_mask
sample_loss_spans
```

`sample_suffix_lens` records how many tokens / visual placeholders each sample
adds after the shared H0. These lengths may differ because later samples include
more redundant known trajectory content.

`sample_positions` records each suffix token's logical position in that sample's
own context. Positions start from `sample_prefix_lens[i]` for each sample. They
must not continue globally across flattened batch order.

Batch-level detached commit:

After the parallel supervised batch succeeds, the trainer advances long-term
history with one detached commit path over the real trajectory segment:

```text
H0
+ openpilot_like frame1 + intention/action1
+ openpilot_like frame2 + intention/action2
+ ...
+ openpilot_like frameK + intention/actionK
-> Hk
```

This commit path is no-grad / detached and does not contribute loss. It writes
the long-term full-attention K/V cache and linear-attention state snapshots that
will become the next batch's base history.

Execution order:

```text
parallel supervised forward over samples 1..K
combine/average supervised losses
backward
CPU AdamW update
detached batch-level commit from H0 to Hk
advance reader cursor
```

Failure behavior:

```text
if forward/backward/optimizer step fails:
  do not commit
  do not advance reader cursor
  stop with an error

if optimizer step succeeds but detached commit fails:
  stop with an error
  do not advance reader cursor
  do not save a full epoch checkpoint
  next resume starts from the previous verified full epoch checkpoint
```

This matches the simplified production rule that incomplete epoch effects may
be discarded.

## 2026-06-15 H2D D2H Transfer And Compute Pipeline Requirement

Confirmed scope:

The trainer must treat H2D parameter transfer, GPU compute, D2H gradient
transfer, and CPU AdamW update as one coordinated asynchronous pipeline. The
implementation must not be a set of scattered `.to(..., non_blocking=True)`
calls, and it must not rely on global `torch.cuda.synchronize()` in the steady
training path.

Production correctness rule:

```text
required async transfer path unavailable -> stop with error
required pinned memory path unavailable  -> stop with error
required extension / kernel unavailable  -> stop with error
```

There is no production fallback to a wrong path or a slow synchronous path. A
program that runs in production must be running on the designed path.

Persistent CPU memory ownership:

```text
CPU host params:
  the parameter store owns one bf16 main parameter copy

CPU Adam m/v:
  optimizer owns two fp32 state tensors per trainable parameter

gradient buckets:
  bounded by gradient_bucket_layers

H2D/D2H staging:
  bounded pinned transfer buffers
```

The CPU optimizer must not keep an additional full fp32 master-parameter copy.
It may use bounded chunk scratch buffers while updating, but these scratch
buffers must not scale as another full-model parameter copy.

Pinned memory allocation:

`pinned_memory_budget_gb = 0` means startup probes the maximum pinned memory the
current Windows/CUDA system can successfully allocate and uses that value as the
budget. If the user sets a nonzero value, that amount is requested directly.
Allocation failure is fatal.

Pinned memory is assigned in this order:

```text
1. required H2D staging ring
2. required D2H gradient bucket pool
3. small metadata buffers
4. remaining budget for bf16 CPU host params, preferably layer-granular
```

Pinned bf16 host params are the owner tensors in the parameter store, not an
extra pinned cache. Layers whose host params are pinned transfer directly:

```text
pinned bf16 host param -> GPU layer slot
```

Layers whose host params are pageable use the designed staging path:

```text
pageable bf16 host param -> pinned H2D staging -> GPU layer slot
```

This staged path is not a fallback; it is the intended path for host parameters
that did not fit into the remaining pinned budget. Adam `m/v` tensors are not
pinned by default because they are CPU-compute state, not regular H2D/D2H DMA
sources.

Forward / recompute parameter prefetch:

The trainer owns explicit streams and events:

```text
compute_stream
h2d_stream
d2h_stream
ready / done events per layer slot and gradient bucket
```

`gpu_resident_chunk_layers` defines how many GPU layer parameter slots are
preallocated and simultaneously resident. `h2d_prefetch_distance_layers`
controls how far ahead the H2D stream tries to prefetch.

Training must preallocate GPU layer slots, H2D staging, D2H buckets, and small
metadata buffers at startup. The steady path should use `copy_`, views, events,
and queue state transitions. It should not repeatedly create new GPU parameter
tensors with `source.to(device)`, replace `Parameter.data` with freshly
allocated tensors, or call `empty_cache()` as scheduling logic.

The same slot/event mechanism must serve both first forward and checkpoint
recompute. If `checkpoint_recompute_layers` is enabled, backward recompute must
request the needed layer parameters through the same resident scheduler before
the recompute forward reads them.

GPU layer slot lifecycle:

```text
empty
-> h2d_pending
-> ready
-> in_forward
-> needed_for_backward / recompute
-> grad_d2h_pending
-> reusable
```

A layer slot cannot be overwritten until all compute that may read the
parameters has finished and the layer's gradients have been safely enqueued for
D2H.

D2H gradient bucket and CPU AdamW:

`gradient_bucket_layers` is a cross CPU/GPU capacity, not only a CPU tensor
count. It limits how many layer-gradient buckets may be in flight between GPU
D2H and CPU AdamW.

Flow:

```text
GPU backward produces layer gradients
-> acquire empty gradient bucket slot
-> enqueue GPU grad -> pinned CPU bucket on d2h_stream
-> record bucket_ready CUDA event
-> CPU Adam scheduler waits for that bucket event
-> CPU Adam worker pool updates host params by parameter chunks
-> bucket recycle only after all chunk updates complete
```

If no empty bucket is available, the D2H scheduling point waits for a bucket.
GPU backward may continue until it reaches a layer whose gradients require a
bucket and all buckets are full. This is the intended backpressure behavior.

CPU AdamW must be implemented and tested as a multithreaded production path.
The scheduler should split ready buckets into layer / parameter chunk update
tasks. Different chunks write disjoint parameter ranges. The program chooses
worker count and chunk size from current CPU capability and benchmarked defaults;
these are not exposed as normal GUI configuration.

C++ extension boundary:

The first production scheduler remains Python/PyTorch stream-event driven. C++
extensions are for hotspots:

```text
CPU pack/scatter into pinned staging
batched copy helpers that reduce Python copy loop overhead
optional fused CPU AdamW chunk update if Python/Torch chunks are too slow
```

The scheduler itself should not be moved into C++ in the first version.

Profile and logs:

Normal production training logs only high-level training status such as loss,
epoch progress, throughput, checkpoint state, startup self-check summary, and
errors.

Fine-grained pipeline timing is debug/profile-only and must use `log.debug` or
a dedicated debug profile JSONL. Examples include H2D wait by layer, D2H wait
by layer, compute time by layer, bucket-empty wait, slot-reuse wait, and CPU
Adam update time. These metrics are for development tuning and must not flood
production logs.

Production configuration surface for this requirement:

```text
gpu_resident_chunk_layers
gradient_bucket_layers
checkpoint_recompute_layers
pinned_memory_budget_gb
h2d_prefetch_distance_layers
```

No `require_async_transfer` option is needed because the async path is always
required. `cpu_adam_threads` and `adam_update_chunk_numel` are not exposed as
user-facing production settings; the program selects them according to the
current CPU and internal benchmark/default policy.

## 2026-06-15 Training Startup Resource Self-Check Requirement

Confirmed role:

The upcoming trainer update is organized around four major layers:

```text
1. kernel / operator layer
2. cache + continuous batch layer
3. H2D + D2H asynchronous transfer layer
4. startup resource self-check layer
```

This section records the fourth layer. Remaining implementation details may be
decided during development and testing as long as they preserve the resource
contract below.

Self-check scope:

Startup self-check runs before real training. Its purpose is not byte-perfect
prediction, but proving that the selected configuration fits the required
resource contract before the trainer enters a long run.

It has two levels:

```text
static budget calculation:
  estimate persistent and bounded temporary CPU RAM, pinned RAM, and VRAM

extreme dry-run:
  allocate / exercise the maximum configured training shape enough to observe
  forward, backward/recompute, and D2H enqueue peaks
```

If self-check fails, training must stop before the real epoch begins and report
which resource class or dry-run stage failed. It should not continue and wait
for a later training-step OOM.

Normal successful output:

If configuration parameters have already been printed, successful self-check
must only add a concise memory summary. It should not emit a long report in
normal production logs.

The summary should include:

```text
CPU RAM estimated:
  host params, Adam m/v, gradient buckets, scratch/metadata, total

Pinned RAM allocated:
  H2D staging, D2H buckets, metadata, pinned host params, total

VRAM estimated / measured:
  static reserved, measured peak extra, total peak
```

Detailed per-stage timings and breakdowns are debug/profile-only.

CPU RAM budget:

CPU RAM is computed as persistent memory plus bounded temporary memory:

```text
host_param_bytes:
  one bf16 main parameter copy owned by the parameter store

adam_state_bytes:
  two fp32 state tensors per trainable parameter

gradient_bucket_bytes:
  gradient_bucket_layers * max_layer_grad_bytes
  also counts as pinned RAM and physical RAM

h2d_stage_bytes:
  bounded H2D staging ring
  also counts as pinned RAM and physical RAM

metadata_and_reader_bytes:
  data reader buffers, batch metadata, queues, tensor descriptors

adam_scratch_bytes:
  bounded CPU Adam chunk scratch selected by the program
```

There must be no additional full fp32 master-parameter copy in the CPU budget.
If such a full-model fp32 parameter copy appears in the design, it is considered
a design error.

Pinned RAM self-check:

Pinned RAM is verified by actual allocation, not only estimation.

When `pinned_memory_budget_gb = 0`, startup probes the maximum pinned memory
that the current Windows/CUDA system can successfully allocate and treats that
as the available pinned budget. When the user provides a nonzero value, startup
requests that amount directly. Allocation failure is fatal.

Pinned memory is allocated in the previously confirmed order:

```text
1. H2D staging ring
2. D2H gradient bucket pool
3. small metadata pinned buffers
4. remaining budget for bf16 host params
```

VRAM static budget:

The startup VRAM budget first accounts for fixed / reserved allocations:

```text
non_backbone_resident_bytes:
  embedding, lm_head, native visual tower, openpilot_like visual components,
  and other non-windowed resident GPU parameters

gpu_layer_slot_bytes:
  gpu_resident_chunk_layers * max_layer_param_bytes, plus required layout /
  packing buffers

kv_cache_bytes:
  shared long-history full-attention KV-cache and linear state capacity,
  sized by max_context_tokens; this does not scale with continuous batch size

working_kv_state_bytes:
  per-sample temporary continuous-batch suffix KV/state, sized by
  continuous_batch_size * max_suffix_tokens_per_sample and released after the
  batch

gradient_gpu_staging_bytes:
  bounded GPU-side gradient references / staging before D2H is safely enqueued
```

The long-term KV cache is shared by all samples in a continuous batch because
the batch shares the same base history. Batch size affects the private working
suffix cache, not the shared base cache.

VRAM dry-run:

Self-check must include an extreme dry-run shaped by the maximum configured
case:

```text
full max_context_tokens shared history cache
maximum continuous batch private working suffix
current Qwen-native high-fidelity visual input
historical openpilot_like compressed visual input
gpu_resident_chunk_layers layer slots
gradient_bucket_layers D2H path pressure
current checkpoint_recompute_layers setting
```

The dry-run must reach enough of the graph to measure forward peak,
backward/recompute peak, and D2H enqueue peak. If it OOMs, startup fails and
reports the failing phase.

VRAM reporting:

The normal production summary should separate:

```text
static_reserved_vram:
  startup preallocated / resident GPU memory

measured_peak_extra_vram:
  additional dry-run peak beyond the static reserved baseline, such as
  activation, attention/MLP workspace, loss/softmax temporary tensors, and
  backward temporary references
```

The pass condition is:

```text
static_reserved_vram + measured_peak_extra_vram <= available_vram
```

Operator and async-path correctness:

The resource self-check does not need a separate verbose checklist for kernels,
C++ extensions, pinned path health, or async transfer support. These must be
guaranteed by the production implementation itself. If a required kernel,
extension, pinned path, or async transfer precondition is missing at runtime,
the code must raise an exception and stop. It must not silently fall back to a
wrong or slow path.

## 2026-06-15 Training Pipeline Implementation Pass 1

Implemented first-pass infrastructure for the four confirmed layers.

Resource self-check:

- Added a static resource self-check module.
- The self-check can estimate CPU RAM, pinned RAM, and static VRAM from the
  CPU master parameter store, schedule, and sequence configuration.
- Production session training now prints a concise static self-check summary
  when a real `CpuMasterParameterStore` is available.
- Successful output is intentionally short:

```text
resource_self_check=ok
cpu_ram_estimated=...
pinned_ram_allocated=...
vram_estimated=...
```

Pinned host-parameter planning:

- Added a layer-ordered pinning plan on `CpuMasterParameterStore`.
- The plan assigns remaining pinned budget to owner bf16 host parameter tensors
  without creating a second pinned cache.
- Actual pinning is a separate execution step so CPU-only tests can validate
  budget selection without requiring CUDA pinned allocation.

H2D / D2H infrastructure:

- Added an async gradient bucket pool with explicit ready/recycle semantics.
- The pool models `gradient_bucket_layers` as cross CPU/GPU capacity.
- Added a layer parameter slot state machine:

```text
empty
-> h2d_pending
-> ready
-> in_forward
-> needed_for_backward
-> grad_d2h_pending
-> reusable
```

- Added a fixed-size tensor staging buffer for packing CPU tensors into a
  contiguous uint8 staging region before H2D transfer.

CPU AdamW:

- Added a parallel CPU AdamW update path.
- It splits ready gradients into disjoint parameter chunks and updates chunks
  through a CPU worker pool.
- The worker count is selected internally from CPU capability and task count;
  it is not exposed as a GUI setting.

Training probe integration:

- The Qwen window training probe now collects layer gradients through the async
  bucket pool and applies updates through the parallel CPU AdamW path.
- Existing probe result structures remain compatible with previous tests.

Configuration:

- Added `h2d_prefetch_distance_layers`.
- Added `pinned_memory_budget_gb`.
- CLI dry-run prints both values.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest -q
result: 337 passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully, including h2d_prefetch_distance_layers and pinned_memory_budget_gb

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756

.\.venv\Scripts\python.exe scripts\verify_training_operators_windows.py --triton-cache-dir outputs\triton_cache --verbose-errors
result: operator_verification_passed=13, operator_verification_failed=0
```

Remaining work:

- Replace the old resident window materialization path with real preallocated
  GPU layer slots and H2D stream/event copies.
- Add the extreme resource dry-run that measures forward, backward/recompute,
  and D2H enqueue peaks.
- Implement the confirmed continuous-batch cache/state data structures and the
  detached commit path.

## 2026-06-16 Training Pipeline Implementation Pass 2

Implemented the next resident-parameter transfer step.

Preallocated parameter transfer pool:

- Added `LayerParameterTransferPool`.
- Each transfer slot owns a preallocated flat uint8 storage tensor on the target
  device.
- Loading a layer copies CPU master parameters into the slot and binds model
  parameters to views of that slot storage.
- The transfer result records:

```text
slot
names
staged tensor count
direct tensor count
bytes used
ready event
```

- CPU tests verify that the model parameter data pointer is the slot view, not a
  freshly allocated target tensor.

H2D staging support:

- `LayerParameterTransferPool` can force staging through a fixed-size staging
  buffer.
- CUDA path uses a H2D stream and CUDA event.
- CPU tests cover direct copy, staged copy, and slot-capacity errors.

Resident manager integration:

- `LayerWindowResidentManager` and `MultiLayerWindowResidentManager` now support
  `use_parameter_transfer_slots=True`.
- Default behavior remains unchanged until CUDA / real Qwen window validation is
  complete.
- When enabled, resident materialization uses the transfer pool instead of
  `CpuMasterParameterStore.load_to_model` creating fresh target tensors.
- Active resident windows keep the transfer pool alive so the parameter views
  remain valid until eviction.
- Existing sync and eviction behavior remains compatible.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest -q
result: 343 passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)

inline CUDA transfer-slot smoke
result: cuda_transfer_slot_smoke=ok
transfer_results=1
staged=1
direct=0
bytes_used=16

tests/test_async_pipeline.py
result: CUDA pinned direct H2D path passed
pinned host param -> GPU layer slot
direct_tensor_count=1
staged_tensor_count=0
```

Remaining work after pass 2:

- Validate `use_parameter_transfer_slots=True` on a real Qwen safetensors window
  before switching production defaults.
- Replace per-window slot allocation with startup-owned reusable GPU layer
  slots sized from self-check.
- Connect H2D prefetch distance scheduling to the Qwen layer execution order.
- Add the extreme resource dry-run.
- Implement the continuous-batch cache/state structures and detached commit
  path.

## 2026-06-16 Training Pipeline Implementation Pass 3

Implemented the reusable layer-slot lifecycle needed by startup-owned resident
parameter pools.

Layer transfer slot lifecycle:

- Added an explicit release path for `LayerParameterSlotPool`.
- `LayerParameterTransferPool.release_loaded_slot(...)` returns a caller-owned
  slot to the reusable queue after the resident window has been evicted from
  the model.
- Release clears the slot tensor specs so stale parameter views cannot be
  rebound accidentally.
- H2D failure cleanup now uses the same release path with pending-transfer
  cleanup enabled, so partial copies do not deadlock the pool.

Resident manager integration:

- `LayerWindowResidentManager` and `MultiLayerWindowResidentManager` now accept
  an optional shared `LayerParameterTransferPool`.
- When `use_parameter_transfer_slots=True` and a shared pool is supplied,
  materialization loads each layer into that pool instead of allocating a new
  pool per window.
- Window eviction first replaces model parameters with meta tensors, then
  releases the corresponding transfer slots.
- The old per-window pool path remains available for compatibility until the
  production trainer constructs the startup-owned pool from resource self-check.

Tests added:

- Single-window manager reuses the same shared slot after evicting window 0 and
  materializing window 1.
- Multi-window manager keeps two shared slots resident concurrently, evicts one
  window, then reuses the freed slot for a later window.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resident_window.py tests/test_async_pipeline.py -q
result: 24 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756

.\.venv\Scripts\python.exe scripts\verify_training_operators_windows.py --triton-cache-dir outputs\triton_cache --verbose-errors
result: operator_verification_passed=13, operator_verification_failed=0
torch=2.11.0+cu130
flash_attn=2.8.4+winfull
liger_kernel=0.8.0
flash_linear_attention=0.3.1
causal_conv1d=1.6.2.post1+win120
```

Remaining work after pass 3:

- Construct the production shared `LayerParameterTransferPool` during startup
  self-check using the configured resident/prefetch layer capacity and maximum
  per-layer byte estimate.
- Connect `h2d_prefetch_distance_layers` to the Qwen layer execution order so
  future layers can enter H2D transfer while the current layer computes.
- Add the extreme resource dry-run.
- Implement the continuous-batch cache/state structures and detached commit
  path.

## 2026-06-16 Training Pipeline Implementation Pass 4

Connected the reusable layer-slot pool to the production Qwen session training
path and corrected the static GPU parameter-slot estimate.

Slot budget correction:

- Added `estimate_resident_parameter_slot_layers(...)`.
- Static GPU parameter slots are now estimated as:

```text
train_layer_window_size
+ gpu_resident_chunk_layers
+ h2d_prefetch_distance_layers
```

- This matches the current execution semantics:
  the train window can remain resident for backward, while one transient chunk
  and one H2D prefetch layer need separate workspace.
- Default config therefore reserves 8 layer slots:

```text
6 train layers + 1 transient layer + 1 H2D prefetch layer
```

Production transfer-pool path:

- `train_qwen_window`, `train_qwen_schedule`, and
  `train_qwen_rotating_schedule` now accept `use_parameter_transfer_slots`.
- `probe_qwen_train_loop_smoke` builds one shared `LayerParameterTransferPool`
  after the model object exists.
- Pool capacity uses the shared slot-count helper.
- Pool max layer bytes are computed from the full CPU master store when one is
  available, which is the production-session-train path.
- `production-session-train` now forces `use_parameter_transfer_slots=True`.
- If the shared pool cannot be created because the parameter store has no
  backbone tensors, training raises instead of falling back to the old path.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_training_schedule.py tests/test_resource_self_check.py tests/test_resident_window.py tests/test_qwen_window_training_probe.py tests/test_training_cli.py -q
result: all selected tests passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756

.\.venv\Scripts\python.exe scripts\verify_training_operators_windows.py --triton-cache-dir outputs\triton_cache --verbose-errors
result: operator_verification_passed=13, operator_verification_failed=0
torch=2.11.0+cu130
flash_attn=2.8.4+winfull
liger_kernel=0.8.0
flash_linear_attention=0.3.1
causal_conv1d=1.6.2.post1+win120
```

Remaining work after pass 4:

- Connect `h2d_prefetch_distance_layers` to the Qwen layer execution order so
  H2D transfer can overlap current-layer compute.
- Add the extreme resource dry-run for full-context and max-prediction stress.
- Implement the continuous-batch cache/state structures and detached commit
  path.

## 2026-06-16 Training Pipeline Implementation Pass 5

Connected `h2d_prefetch_distance_layers` to the Qwen layer execution path.

Resident manager prefetch lifecycle:

- `MultiLayerWindowResidentManager` now tracks both active and prefetched
  windows.
- `prefetch_layer_window(...)` requires:

```text
use_parameter_transfer_slots=True
shared LayerParameterTransferPool present
```

- Prefetch loads the target layer window into the shared transfer pool and
  records CUDA/CPU ready events without marking the window active.
- Later `materialize_layer_window(...)` detects the prefetched window, waits for
  ready events, runs the post-materialize hook, validates materialized tensors,
  and moves it to active.
- `close()` and `evict_window(...)` can release prefetched windows, ensuring
  their slots return to the pool.

Qwen execution prefetch:

- `_run_qwen_no_grad_chunks(...)` now submits future chunk prefetch immediately
  after materializing the current chunk and before running current-layer compute.
- `_CheckpointedQwenWindow.__call__(...)` does the same for checkpointed
  forward/recompute chunks.
- Prefetch is only attempted when the manager reports `prefetch_enabled`.
- Prefetch distance is interpreted in layers. A future chunk is prefetched only
  if its full layer count fits inside the remaining
  `h2d_prefetch_distance_layers` budget.
- Default production settings use one-layer resident chunks and one-layer H2D
  distance, so the next layer can be transferred while the current layer
  computes.

Strict path behavior:

- If production enables prefetch but the shared transfer pool is missing,
  `prefetch_layer_window(...)` raises.
- If the pool has no free slot during non-blocking prefetch, the transfer pool
  raises instead of silently falling back to synchronous materialization.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resident_window.py tests/test_qwen_window_training_probe.py tests/test_training_schedule.py tests/test_resource_self_check.py -q
result: 50 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756

.\.venv\Scripts\python.exe scripts\verify_training_operators_windows.py --triton-cache-dir outputs\triton_cache --verbose-errors
result: operator_verification_passed=13, operator_verification_failed=0
```

Remaining work after pass 5:

- Add the extreme resource dry-run for full-context and max-prediction stress.
- Implement the continuous-batch cache/state structures and detached commit
  path.

## 2026-06-16 Training Pipeline Implementation Pass 6

Added the startup extreme-resource estimate path.

Scope:

- This pass adds a conservative `extreme_resource_estimate`, not a full
  allocation/forward/backward stress run yet.
- A real stress run still depends on the confirmed training KV-cache block and
  continuous-batch state structures, because those structures define what must
  be preallocated and reused.

Implemented:

- Added `ExtremeResourceEstimate`.
- Added `estimate_extreme_resource_usage(...)`.
- Added `format_extreme_resource_estimate(...)`.
- `production-session-train` startup self-check now prints:

```text
extreme_resource_estimate=ok
extreme_resource_tokens=...
extreme_resource_vram_extra=...
```

- CUDA production startup validates the estimate against available extra VRAM
  after static reserved VRAM is subtracted.
- The estimate includes:

```text
max context tokens
max prediction tokens
hidden state bytes
checkpoint activation bytes
fused linear cross entropy workspace bytes
full-attention workspace bytes
estimated peak extra VRAM
```

Notes:

- The estimate assumes fused linear cross entropy is the production path.
- Current Python training code still has places that materialize logits; those
  must be replaced by the verified fused loss path before long-context
  production training.
- `max_target_loss_tokens` still exists in current config and is used as the
  temporary max prediction token estimate. It remains slated for removal once
  the one-supervised-turn training path and continuous-batch chunking are fully
  implemented.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resource_self_check.py tests/test_training_cli.py -q
result: 42 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756
```

Remaining work after pass 6:

- Replace current logits materialization with the verified fused linear cross
  entropy path.
- Implement the continuous-batch cache/state structures and detached commit
  path.
- Upgrade the estimate into a real startup allocation/stress probe after KV
  cache blocks exist.

## 2026-06-16 Training Pipeline Implementation Pass 7

Replaced Qwen training-step logits materialization with the fused linear cross
entropy path.

Implemented:

- Added `_masked_causal_lm_loss_from_hidden(...)`.
- CUDA tensors use `LigerFusedLinearCrossEntropyLoss`.
- CPU tensors keep a small fallback path for unit tests and CPU-only smoke
  checks.
- CUDA production behavior is strict:

```text
CUDA hidden states -> require liger_kernel fused linear cross entropy
missing liger_kernel -> RuntimeError
biased lm_head -> RuntimeError
```

- The helper applies the causal shift before loss:

```text
hidden[:, :-1, :] predicts labels[:, 1:]
```

- It filters to supervised positions before calling the fused loss, so ignored
  context tokens do not enter the fused CE workload.
- Updated Qwen train-step paths no longer build `[batch, seq, vocab]` logits
  before loss.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: 23 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\verify_training_operators_windows.py --triton-cache-dir outputs\triton_cache --verbose-errors
result: operator_verification_passed=13, operator_verification_failed=0
liger_fused_linear_cross_entropy=PASS

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756
```

Remaining work after pass 7:

- Implement the continuous-batch cache/state structures and detached commit
  path.
- Upgrade the extreme estimate into a real startup allocation/stress probe
  after KV-cache blocks exist.

## 2026-06-16 Training Pipeline Implementation Pass 8

Added the first continuous-batch cache/state metadata layer.

Implemented:

- Added `BaseKVState`.
- Added `ContinuousBatchSamplePlan`.
- Added `ContinuousBatchPlan`.
- Added `CommitStateSource`.
- Added `CommitStateUpdate`.
- Added `build_continuous_batch_plan(...)`.
- Added `build_commit_state_update(...)`.

Semantics encoded:

- A continuous batch has one shared `base_state`.
- Each sample has:

```text
sample_prefix_len
sample_suffix_len
sample_positions
full_kv_working_block_table
loss_token_indices
```

- All samples must share the same `base_state_id`.
- All sample suffixes start from the same logical prefix position.
- Sample suffix KV blocks are private; samples cannot share working blocks.
- This encodes the confirmed redundant-suffix batch design:

```text
sample 1: base_state + suffix_1
sample 2: base_state + redundant suffix_1 + suffix_2
sample 3: base_state + redundant suffix_1 + suffix_2 + suffix_3
```

while preserving the rule that samples must not attend to each other's private
working KV.

Commit-state rule:

- Commit updates are only valid from `CommitStateSource.DETACHED_REPLAY`.
- `WORKING_BATCH` and `QWEN_NATIVE_FRAME` commit attempts raise.
- This matches the confirmed requirement that the current working batch and
  current Qwen native frame cannot directly update `base_state`.

Scope:

- This pass is metadata only.
- It does not yet allocate real full-attention KV tensors or linear-attention
  recurrent states.
- It provides the shape and validation contract that the real tensor cache
  manager must follow.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py tests/test_resource_self_check.py -q
result: 11 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 8:

- Implement real full-attention KV block allocation and ownership.
- Add linear-attention recurrent state storage.
- Connect continuous-batch metadata to the Qwen train step.
- Upgrade the extreme estimate into a real startup allocation/stress probe
  after KV-cache tensors exist.

## 2026-06-16 Training Pipeline Implementation Pass 9

Added real tensor owners for the first cache/state implementation layer.

Full-attention KV block pool:

- Added `FullAttentionKVCacheSpec`.
- Added `FullAttentionKVBlockPool`.
- The pool owns separate K and V tensors with shape:

```text
[layer_count, block_count, block_size_tokens, kv_heads, head_dim]
```

- Supports:

```text
allocate(block_count)
release(blocks)
layer_block_view(layer_index, block_id)
validate_block_table(block_table)
```

- Invalid access to unallocated blocks raises.
- Pool exhaustion raises.

Linear-attention state store:

- Added `LinearAttentionStateSpec`.
- Added `LinearAttentionStateStore`.
- The store owns per-layer recurrent state tensors with shape:

```text
[layer_count, *state_shape]
```

- Supports:

```text
state_view(layer_index)
zero_layer(layer_index)
```

Scope:

- These are real tensor owners and can allocate on CPU or CUDA.
- They are not yet wired into Qwen forward or the continuous-batch training
  loop.
- The next integration step is to map `ContinuousBatchPlan.full_kv_working_block_table`
  onto `FullAttentionKVBlockPool` and to attach linear recurrent state refs to
  `BaseKVState`.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py -q
result: 8 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 9:

- Connect continuous-batch metadata and KV/linear state tensors to the Qwen
  train step.
- Upgrade the extreme estimate into a real startup allocation/stress probe
  after KV-cache tensors are connected.

## 2026-06-16 Training Pipeline Implementation Pass 10

Added the first real cache allocation probe and corrected Qwen full-attention
KV sizing from model config.

Qwen config correction:

- `production-session-train` startup self-check now reads Qwen text config from
  `config.json`.
- Full-attention KV sizing now uses:

```text
num_key_value_heads
head_dim
hidden_size
```

- For the current Qwen3.6 config this means:

```text
num_key_value_heads = 2
head_dim = 256
hidden_size = 2048
```

- This fixes the earlier conservative-code bug where the default head dim was
  128 and full-attention KV memory could be underestimated.

Real allocation probe:

- Added `CacheAllocationProbeResult`.
- Added `run_cache_allocation_probe(...)`.
- Added `format_cache_allocation_probe(...)`.
- The probe allocates a real `FullAttentionKVBlockPool` sized from:

```text
max_context_tokens
kv_block_size_tokens
full_attention_layer_count
num_key_value_heads
head_dim
dtype
```

- The probe allocates all KV blocks, validates the block table, releases them,
  and reports actual allocated bytes.
- Optional linear-attention state allocation exists behind an explicit
  `linear_state_shape`; it is not enabled from CLI yet because the exact
  production recurrent-state shape must be wired from the model/operator path,
  not guessed.

CLI behavior:

- CUDA `production-session-train` runs the real cache allocation probe during
  startup self-check.
- CPU mode prints:

```text
cache_allocation_probe=skipped,device:cpu
```

- This avoids treating CPU smoke tests as production VRAM allocation checks.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resource_self_check.py tests/test_training_cli.py -q
result: 43 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756
```

Remaining work after pass 10:

- Wire the exact linear-attention recurrent state shape from Qwen/Fla operator
  semantics.
- Connect continuous-batch metadata and KV/linear state tensors to the Qwen
  train step.
- After train-step cache usage is connected, extend the startup probe from
  allocation-only to real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 11

Added Qwen-specific linear-attention cache ownership and wired it into the
startup cache allocation probe.

Confirmed implementation source:

- Transformers `Qwen3_5MoeGatedDeltaNet` uses two cached states:

```text
conv_state
recurrent_state
```

- FLA gated-delta recurrent state shape is:

```text
[N, H, K, V]
```

- For current Qwen3.6 config:

```text
linear_num_key_heads   = 16
linear_num_value_heads = 32
linear_key_head_dim    = 128
linear_value_head_dim  = 128
linear_conv_kernel_dim = 4
```

Derived Qwen linear cache shapes:

```text
conv_dim = 2 * (linear_num_key_heads * linear_key_head_dim)
         + (linear_num_value_heads * linear_value_head_dim)

conv_state:
[linear_layer_count, batch, conv_dim, linear_conv_kernel_dim]

recurrent_state:
[linear_layer_count, batch, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim]
```

Implemented:

- Added `QwenLinearAttentionCacheSpec`.
- Added `QwenLinearAttentionCacheStore`.
- `run_cache_allocation_probe(...)` can now allocate Qwen linear conv and
  recurrent states in addition to full-attention KV blocks.
- CUDA `production-session-train` startup cache allocation probe now builds the
  Qwen linear cache spec from model config and allocates it.

Important boundary:

- This pass owns and validates the correct tensors.
- The tensors are not yet connected to Qwen forward/cache_params.
- The next step is to adapt Qwen train step to read/write these states through
  the confirmed continuous-batch metadata.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py tests/test_resource_self_check.py tests/test_training_cli.py -q
result: 52 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --qwen-mode production-session-inspect --session-dir D:\dnf-session2 --dataset-limit 5 --device cpu
result: parsed D:\dnf-session2 successfully
turn_count=15276
included_turn_count=15113
excluded_turn_count=163
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756
```

Remaining work after pass 11:

- Connect continuous-batch metadata and KV/linear state tensors to Qwen
  `cache_params`.
- Add detached replay commit updates into `BaseKVState`.
- After cache usage is connected, extend startup probe from allocation-only to
  real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 12

Connected continuous-batch working block metadata to full-attention KV tensor
ownership.

Implemented:

- Added `FullAttentionKVBlockPool.write_sequence(...)`.
- Added `FullAttentionKVBlockPool.read_sequence(...)`.
- The methods operate through a `block_table` such as
  `ContinuousBatchSamplePlan.full_kv_working_block_table`.
- Sequence tensors use shape:

```text
[tokens, kv_heads, head_dim]
```

- The pool writes sequence tokens across fixed-size KV blocks and zero-fills
  unused positions in the last block.
- Reads gather the exact requested token count back from the block table.
- Capacity, dtype, device, head count, head dim, and allocation ownership are
  validated.

Why this matters:

- `ContinuousBatchPlan` is no longer only metadata for private suffix blocks.
- Its working block tables now directly address real KV tensor storage.
- This is the required lower-level bridge before Qwen `cache_params` can be
  adapted to block-table-backed storage.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py -q
result: 11 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 12:

- Implement a Qwen-compatible cache adapter that exposes:

```text
layers[layer_idx].conv_states
layers[layer_idx].recurrent_states
has_previous_state(layer_idx)
update_conv_state(...)
update_recurrent_state(...)
update(...)
get_seq_length(...)
```

- Connect the adapter to Qwen train-step forward.
- Add detached replay commit updates into `BaseKVState`.
- After cache usage is connected, extend startup probe from allocation-only to
  real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 13

Added the first Qwen-compatible continuous cache adapter layer.

Implemented:

- Added `QwenCacheLayerAdapter`.
- Added `QwenContinuousCacheAdapter`.
- The adapter exposes the Qwen cache surface needed by Qwen3.6 linear and full
  attention layers:

```text
layers[layer_idx].conv_states
layers[layer_idx].recurrent_states
has_previous_state(layer_idx)
update_conv_state(...)
update_recurrent_state(...)
update(...)
get_seq_length(...)
```

- Full-attention `update(...)` now writes `[batch, heads, tokens, head_dim]`
  key/value states into the block-table-backed `FullAttentionKVBlockPool` and
  reads the exact token count back.
- Linear-attention conv/recurrent states now write through
  `QwenLinearAttentionCacheStore`.
- The adapter validates Qwen `layer_types` against available full-attention KV
  layers and linear-attention cache layers.
- The adapter is exported from `guipilot.training`.

Current boundary:

- Full-attention cache adapter currently accepts batch size 1 only.
- This is intentional for the first strict adapter pass.
- Real continuous-batch multi-sample execution still needs explicit QKV
  metadata so samples cannot see each other.
- The adapter is not yet connected to the production Qwen train-step forward.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py -q
result: 14 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 13:

- Connect `QwenContinuousCacheAdapter` to the Qwen train-step forward path.
- Extend adapter/full-attention metadata for real continuous-batch suffixes.
- Add detached replay commit updates into `BaseKVState`.
- After cache usage is connected, extend startup probe from allocation-only to
  real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 14

Extended the continuous cache implementation from allocation-only storage toward
prefix-aware Qwen forward usage.

Implemented:

- Added offset-aware full-attention KV writes through
  `FullAttentionKVBlockPool.write_sequence_at(...)`.
- Extended `FullAttentionKVBlockPool.read_sequence(...)` with `token_offset`.
- Kept the existing `write_sequence(...)` behavior as full block-table rewrite
  with zeroed backing blocks.
- Extended `QwenContinuousCacheAdapter` with committed prefix metadata:

```text
base_full_kv_block_table
base_full_kv_token_count
```

- Full-attention cache updates now return:

```text
committed prefix KV + current working suffix KV
```

- `get_seq_length(...)` and `get_mask_sizes(...)` now report committed prefix
  length, not the current suffix written by an earlier layer in the same
  forward. This avoids treating the current suffix as historical context when
  masks are rebuilt layer by layer.
- Threaded an explicit `cache_params` argument through the non-checkpointed Qwen
  window layer runner:

```text
_qwen_layer_attention_mask(...)
_run_qwen_window_layers(...)
_run_qwen_no_grad_chunks(...)
```

Strict boundary:

- `_run_qwen_checkpointed_chunks(..., cache_params=...)` now raises.
- Reason: checkpointed training replays forward; mutating Qwen linear cache state
  during the first no-grad checkpoint pass would make backward recompute see the
  wrong historical state.
- Production training must not silently use this path until replay-safe cache
  mutation is implemented.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run
result: config printed successfully
```

Remaining work after pass 14:

- Implement replay-safe cache mutation for checkpointed training, or restructure
  the cached train window to avoid mutable cache writes during checkpoint replay.
- Add detached replay commit updates into `BaseKVState`.
- Connect real continuous-batch sample metadata to production session training.
- After real cache usage is connected, extend startup probe from allocation-only
  to real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 15

Implemented replay-safe cache handling for checkpointed Qwen window execution.

Implemented:

- Added `QwenCacheLayerSnapshot`.
- Added per-layer snapshot/restore support to `QwenCacheLayerAdapter`.
- Added adapter-level:

```text
snapshot_layers(layer_indices)
restore_layers(snapshots)
```

- Linear-attention snapshots clone only the selected layer's conv/recurrent
  state.
- Full-attention snapshots restore adapter metadata such as current written
  token count; full KV working blocks are overwritten by the next cache update.
- Linear-attention layers now start with `has_previous_state=true` when a
  committed prefix token count is provided.
- `_run_qwen_checkpointed_chunks(..., cache_params=...)` now accepts cache only
  when it supports replay-safe `snapshot_layers/restore_layers`.
- `_CheckpointedQwenWindow` snapshots the current resident chunk's cache state
  before layer execution and restores it in `finally`.

Why this is required:

- Torch checkpoint replays forward during backward.
- Qwen linear attention mutates conv/recurrent cache state during forward.
- Without restore, backward recompute would see the first forward's mutated
  state and compute with the wrong context.

Current boundary:

- Snapshot scope is the current resident chunk only, not the full model cache.
- This is acceptable for correctness and keeps temporary memory bounded by the
  checkpoint resident chunk.
- Real production continuous-batch metadata is still not connected to session
  training.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 15:

- Add detached replay commit updates into `BaseKVState`.
- Connect real continuous-batch sample metadata to production session training.
- Add a cache-enabled train-step smoke path that uses the replay-safe adapter.
- Extend startup probe from allocation-only to real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 16

Threaded cache parameters through the internal Qwen train-step path without
changing default production behavior.

Implemented:

- Added optional `cache_params` to `_qwen_train_step_once(...)`.
- Passed `cache_params` through prefix, train-window, and suffix layer runners.
- Added `restore_cache_after_forward` to `_run_qwen_no_grad_chunks(...)`.
- When a train step uses cache, no-grad chunks can now snapshot and restore the
  cache after forward so the current working suffix does not leak into the next
  use of the adapter.

Boundary:

- Default calls still pass `cache_params=None`.
- Production session training still does not construct a real
  `QwenContinuousCacheAdapter`.
- This pass only makes the existing train-step call chain cache-capable.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 16:

- Add a cache-enabled train-step smoke path that constructs a real
  `QwenContinuousCacheAdapter`.
- Add detached replay commit updates into `BaseKVState`.
- Connect real continuous-batch sample metadata to production session training.
- Extend startup probe from allocation-only to real forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 17

Added a reusable Qwen continuous-cache adapter builder and an explicit
cache-enabled train-loop smoke switch.

Implemented:

- Added `QwenContinuousCacheAdapterBuildResult`.
- Added `build_qwen_continuous_cache_adapter(...)`.
- The builder derives from Qwen text config:

```text
layer_types
num_key_value_heads
head_dim
linear_num_key_heads
linear_num_value_heads
linear_key_head_dim
linear_value_head_dim
linear_conv_kernel_dim
```

- The builder allocates:

```text
FullAttentionKVBlockPool
QwenLinearAttentionCacheStore
QwenContinuousCacheAdapter
base_full_kv_block_table
full_kv_working_block_table
```

- Added explicit `use_continuous_cache_adapter` and
  `continuous_cache_block_size_tokens` to `probe_qwen_train_loop_smoke(...)`.
- When enabled, each step builds a fresh adapter and passes it into
  `_qwen_train_step_once(...)`.

Strict boundary:

- Default behavior remains unchanged.
- The cache-enabled train-loop smoke currently supports batch size 1 only.
- The adapter is per-step working state; it must not be reused as committed
  state across steps.
- Production session training still does not enable this switch.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 17:

- Add detached replay commit updates into `BaseKVState`.
- Connect real continuous-batch sample metadata to production session training.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 18

Added explicit detached-replay commit metadata handling for `BaseKVState`.

Implemented:

- Added `apply_detached_replay_commit_to_base_state(...)`.
- The function accepts only a validated `CommitStateUpdate`, which already
  requires:

```text
source == CommitStateSource.DETACHED_REPLAY
```

- The function verifies that the update belongs to the current `BaseKVState`.
- The resulting committed state records:

```text
new state_id
context_token_count_after_commit
new full_kv_block_table
new linear_state_ref
```

Strict boundary:

- This is metadata/state-reference commit only.
- It does not generate KV tensors.
- It does not generate Qwen linear conv/recurrent states.
- Those tensors must come from the later detached replay path.
- Working batch output and current Qwen native frame output remain invalid
  commit sources.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py -q
result: 20 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 18:

- Connect real continuous-batch sample metadata to production session training.
- Implement detached replay that materializes committed full KV and linear
  state tensors.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 19

Exposed the cache-enabled train-loop smoke path through explicit CLI flags.

Implemented:

- Added CLI flag:

```text
--use-continuous-cache-adapter
```

- Added CLI parameter:

```text
--continuous-cache-block-size-tokens
```

- The flags are passed to `probe_qwen_train_loop_smoke(...)`.
- Dry-run now prints both values.

Boundary:

- Default remains disabled.
- This is a development/smoke validation switch.
- `production-session-train` still does not enable the continuous cache adapter.
- No fallback path is introduced.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed

.\.venv\Scripts\python.exe scripts\train_gui_vla.py --dry-run --use-continuous-cache-adapter --continuous-cache-block-size-tokens 16
result: config printed successfully, use_continuous_cache_adapter=True
```

Remaining work after pass 19:

- Connect real continuous-batch sample metadata to production session training.
- Implement detached replay that materializes committed full KV and linear
  state tensors.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 20

Connected real session training samples to explicit continuous-batch boundary
metadata.

Implemented:

- Extended `SessionTrainingSample` with:

```text
continuous_prefix_token_count
current_context_suffix_token_count
continuous_suffix_token_count
```

- Extended `GuiTextPairBatch` with:

```text
continuous_prefix_lengths
current_context_suffix_lengths
continuous_suffix_lengths
```

- The production session reader now computes:

```text
continuous_prefix_token_count
  = retained context before the current observation/assistant suffix

current_context_suffix_token_count
  = current observation role + native Qwen current image + assistant start

continuous_suffix_token_count
  = current_context_suffix_token_count + assistant target tokens
```

- `SessionTrainingBatchCycler.metrics_for_last_batch()` now emits:

```text
continuous_prefix_tokens
current_context_suffix_tokens
continuous_suffix_tokens
```

Why this matters:

- The real session reader now exposes the exact prefix/suffix boundary needed by
  continuous batch and KV-cache training.
- Training metrics JSONL already merges cycler metrics into each step, so these
  fields are now available to the client training view and later cache commit
  logic.

Boundary:

- This pass does not yet split Qwen train-step input into committed prefix cache
  plus working suffix input.
- Detached replay still needs to materialize committed full KV and Qwen linear
  state tensors before the trainer can use nonzero committed prefix cache.
- Until then, cache-enabled smoke can only safely use full-sequence working
  mode with committed prefix length zero.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_session_training.py tests/test_text_pair_batch.py tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 20:

- Split the Qwen train-step into committed prefix cache plus working suffix
  execution for real session batches.
- Implement detached replay that materializes committed full KV and linear
  state tensors.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 21

Added the data-level working-suffix batch splitter needed by future
prefix-cache training.

Implemented:

- Added `build_continuous_suffix_batch(...)`.
- Exported it from `guipilot.data`.
- The function accepts a full `GuiTextPairBatch` that carries continuous
  boundary metadata and returns only the working suffix:

```text
current observation context suffix + assistant target tokens
```

- The returned suffix batch:

```text
keeps current Qwen native image tensors
keeps sliced mm_token_type_ids
keeps target labels
clears history_clips/frame_indices/dt_buckets
preserves continuous prefix/suffix length metadata
```

Why this matters:

- Once detached replay has materialized the committed prefix KV/linear state,
  Qwen train-step can use this suffix batch instead of reprocessing the full
  retained context.
- This is the required data split before real nonzero committed prefix cache can
  be enabled.

Boundary:

- The production train path still uses the full batch.
- This splitter must not be used unless the committed prefix cache/state is
  already valid.
- Without detached replay, dropping the prefix would train on an incomplete
  context.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_session_training.py tests/test_text_pair_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 21:

- Implement detached replay that materializes committed full KV and linear
  state tensors.
- Wire suffix batches into train-step only when committed prefix cache/state is
  valid.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 22

Added a strict guard against using the cache adapter with nonzero session prefix
before detached replay exists.

Implemented:

- `probe_qwen_train_loop_smoke(..., use_continuous_cache_adapter=True)` now
  checks session batch continuous boundary metadata.
- If a batch reports `continuous_prefix_lengths[0] > 0`, the cache adapter path
  raises immediately.

Reason:

- A nonzero prefix means the model should read committed history from valid
  full KV and Qwen linear state.
- That state is not materialized yet.
- Running the cache adapter on the full sequence would be a misleading smoke
  path, not production-equivalent continuous-cache training.

Boundary:

- Full-sequence training remains available with the cache adapter disabled.
- Cache adapter smoke remains valid only for zero committed-prefix cases.
- Detached replay remains the next required step before enabling real
  prefix-cache training.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 22:

- Implement detached replay that materializes committed full KV and linear
  state tensors.
- Wire suffix batches into train-step only when committed prefix cache/state is
  valid.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 23

Added committed cache-state lifecycle primitives for detached replay.

Implemented:

- Added `QwenCommittedCacheState`.
- Added `commit_qwen_cache_adapter_working_state(...)`.
- Added `build_qwen_continuous_cache_adapter_from_committed_state(...)`.
- Added `additional_full_kv_blocks` to
  `build_qwen_continuous_cache_adapter(...)` so a replay allocation can reserve
  future working KV blocks in the same pool.

Confirmed behavior:

- Detached replay can run into a working block table.
- That working block table can be promoted to the committed base block table.
- The next adapter can allocate fresh working blocks from the same
  `FullAttentionKVBlockPool`.
- Full-attention updates in the next adapter return:

```text
committed base KV + current working suffix KV
```

Boundary:

- This pass defines cache-state ownership and block reuse.
- It does not yet run the actual detached replay forward.
- It does not yet persist committed cache state across process restarts.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py -q
result: 21 passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 23:

- Run actual detached replay forward into `QwenContinuousCacheAdapter`.
- Wire suffix batches into train-step only when committed prefix cache/state is
  valid.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 24

Added the internal detached replay forward entry that writes into the continuous
cache adapter.

Implemented:

- Added `_QwenDetachedReplayCacheResult`.
- Added `_run_qwen_detached_replay_to_cache(...)`.
- The function:

```text
prepares Qwen inputs for a full replay batch
builds a QwenContinuousCacheAdapter with committed prefix length zero
runs all Qwen layers under torch.no_grad()
passes cache_params into the no-grad layer runner
commits the replay working blocks into QwenCommittedCacheState
```

Why this matters:

- Detached replay now has a concrete execution entry rather than only metadata
  and cache-state primitives.
- The replay result can become the committed base state for the next suffix
  training step.

Boundary:

- The function is internal and not yet called by production training.
- It currently supports batch size 1.
- It does not persist committed cache state across process restarts.
- It does not yet choose which replay prefix to run from the session trajectory;
  that orchestration remains to be connected.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 24:

- Wire session trajectory replay orchestration to
  `_run_qwen_detached_replay_to_cache(...)`.
- Wire suffix batches into train-step only when committed prefix cache/state is
  valid.
- Extend startup probe from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 25

Added the internal session continuous-cache preparation boundary.

Implemented:

- Added `build_continuous_prefix_replay_batch(...)` for constructing a replay
  batch from the committed session prefix.
- Added `_QwenPreparedContinuousCacheBatch`.
- Added `_prepare_qwen_session_continuous_cache_training_batch(...)`.
- The preparation function now performs:

```text
full session sample
  -> prefix replay batch
  -> detached replay writes committed prefix KV/linear state
  -> suffix training batch
  -> suffix cache adapter built from committed prefix state
```

Confirmed behavior:

- Batch size is currently strict `1`.
- Prefix replay masks all labels and rejects Qwen native current-image tokens in
  the replay prefix.
- Suffix batch keeps only current Qwen-native frame inputs and supervised
  current intention/action labels.
- Detached replay receives enough extra full-attention KV blocks for the suffix
  working table before suffix adapter allocation.
- Suffix adapter starts from the committed prefix length; the suffix working KV
  blocks remain private and are not committed by this function.

Boundary:

- This is still an internal training-probe orchestration point.
- Production session training is not yet switched to this path.
- Committed cache state is still in-process only and is not persisted across
  restarts.
- Continuous batch still supports only one session sample in this implementation
  pass; multi-sample redundant suffix batching remains a later pass.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py tests/test_session_training.py tests/test_text_pair_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 25:

- Switch the session training path from allocation-only continuous cache to
  prefix replay + suffix training.
- Add real train-step execution with `suffix_cache_build.adapter`.
- Extend cache preparation to the planned continuous batch shape where multiple
  suffix samples share the same committed base state.
- Extend startup self-check from allocation-only to real cache-enabled
  forward/backward stress.

## 2026-06-16 Training Pipeline Implementation Pass 26

Connected the Qwen train-loop continuous-cache branch to the session prefix
replay/suffix training boundary.

Implemented:

- `probe_qwen_train_loop_smoke(..., use_continuous_cache_adapter=True)` now
  checks the incoming batch continuous-prefix metadata.
- When `continuous_prefix_lengths[0] > 0`, the loop now calls
  `_prepare_qwen_session_continuous_cache_training_batch(...)`.
- The train step receives:

```text
batch = prepared suffix batch only
cache_params = suffix cache adapter built from committed prefix replay state
```

- The old guard that rejected nonzero session prefixes was removed from this
  enabled path.
- Zero-prefix batches still use the allocation-only adapter path.

Confirmed behavior:

- A session sample with a committed prefix is no longer sent whole into the
  train step.
- The prefix is replayed first and committed to cache state.
- The train step sees only the current context suffix + current supervised
  intention/action span.
- The cache state id is deterministic per step:

```text
step-{step_index}-prefix
```

Boundary:

- This path is still gated behind `use_continuous_cache_adapter=True`.
- Production session CLI has not yet forced this switch on by default.
- Multi-sample continuous batching remains a later implementation pass.
- The replay/suffix execution still shares the same in-process manager/cache
  lifecycle; restart persistence is not included.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_cli.py tests/test_continuous_batch.py tests/test_session_training.py tests/test_text_pair_batch.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 26:

- Make `production-session-train` enable the continuous-cache replay/suffix path
  by default.
- Update CLI tests for the new production default.
- Extend startup self-check from allocation-only to real cache-enabled
  forward/backward stress.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 27

Enabled the continuous-cache replay/suffix path for production session training.

Implemented:

- `train_qwen_rotating_schedule(...)` now accepts:

```text
use_continuous_cache_adapter
continuous_cache_block_size_tokens
```

- The rotating schedule forwards those values to
  `probe_qwen_train_loop_smoke(...)` for every window segment.
- `production-session-train` now calls `train_qwen_rotating_schedule(...)` with:

```text
use_continuous_cache_adapter=True
continuous_cache_block_size_tokens=<CLI value, default 128>
```

- Top-level CLI config output now prints the effective continuous-cache setting,
  so `production-session-train` reports `use_continuous_cache_adapter=True`
  even when the user did not pass the smoke-mode flag.
- Production session output now includes:

```text
qwen_production_continuous_cache_adapter=True
qwen_production_continuous_cache_block_size_tokens=<value>
```

Confirmed behavior:

- Smoke train-loop mode still defaults to `use_continuous_cache_adapter=False`.
- Production session training always uses the continuous-cache path.
- Rotating window segmentation no longer drops the cache settings.

Boundary:

- The production path is now connected to the replay/suffix cache branch, but
  multi-sample continuous batching is still not implemented.
- Startup self-check still needs a real cache-enabled forward/backward stress
  pass, not only allocation checks.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 27:

- Extend startup self-check from allocation-only to real cache-enabled
  forward/backward stress.
- Add production metrics for continuous prefix/suffix token counts if the GUI
  needs to display them separately.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 28

Extended startup self-check with a real cache-enabled forward/backward stress
probe.

Implemented:

- Added `CacheForwardBackwardStressProbeResult`.
- Added `run_cache_forward_backward_stress_probe(...)`.
- Added `format_cache_forward_backward_stress_probe(...)`.
- Exported the new probe through `guipilot.training`.
- `production-session-train` CUDA startup self-check now runs:

```text
static resource estimate
extreme resource estimate
cache allocation probe
cache forward/backward stress probe
```

The stress probe performs:

```text
allocate continuous cache adapter
allocate committed base full-attention KV blocks
write base KV data
write suffix working KV data through QwenContinuousCacheAdapter
update one Qwen linear-attention conv/recurrent state
run attention-like softmax over base + suffix KV
run backward through a small projection loss
verify required gradients exist
report CUDA peak memory when running on CUDA
```

Confirmed behavior:

- CUDA requested but unavailable still fails through the existing device
  resolver.
- CUDA stress-probe failure raises directly; there is no slow fallback path.
- CPU production self-check prints:

```text
cache_forward_backward_stress_probe=skipped,device:cpu
```

Boundary:

- This probe validates the cache data structure, attention workspace, and
  backward memory path.
- It is not yet a full Qwen layer forward/backward with real model weights.
- It does not replace the production train-step; it is a startup safety check.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resource_self_check.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py tests/test_training_cli.py tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 28:

- Add production metrics fields for continuous prefix/suffix token counts so the
  GUI can inspect actual replay/suffix behavior.
- Continue toward multi-sample continuous batch support.
- Connect client GUI controls/status fields to the production training defaults.

## 2026-06-16 Training Pipeline Implementation Pass 29

Added continuous-cache observability fields to per-step training metrics.

Implemented:

- `probe_qwen_train_loop_smoke(...)` now writes explicit continuous-cache fields
  into `TrainingMetricsRecord.metrics`.
- The metrics are emitted for both zero-prefix and prefix-replay paths.

New metrics fields:

```text
continuous_cache_adapter
continuous_cache_block_size_tokens
full_batch_seq_len
full_batch_nonpad_tokens
continuous_cache_prefix_replayed
cache_replay_prefix_tokens
cache_train_suffix_tokens
cache_base_seq_len
cache_working_kv_blocks
```

Confirmed behavior:

- Existing `seq_len` remains the actual train-step sequence length.
- For replay/suffix session training, `seq_len` is the suffix train batch length,
  while `full_batch_seq_len` preserves the original full session sample length.
- `cache_base_seq_len` reports the committed prefix length seen by the suffix
  adapter.
- The cycler-provided fields remain available:

```text
continuous_prefix_tokens
current_context_suffix_tokens
continuous_suffix_tokens
```

Boundary:

- Metrics are written to JSONL; client rendering still needs to read/display
  the new fields.
- Multi-sample continuous batch metrics are not implemented yet.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_metrics.py tests/test_session_training.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 29:

- Connect client GUI controls/status fields to the production training defaults.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 30

Connected the client training tab to the production continuous-cache setting and
status metrics.

Implemented:

- Added a training GUI variable:

```text
training_continuous_cache_block_size
```

- Added a `Cache block tokens` input in the training tab advanced parameter
  area.
- `_training_command(...)` now passes:

```text
--continuous-cache-block-size-tokens <GUI value>
```

- The training status box now displays:

```text
cache: enabled=<bool> replay=<bool>
cache_tokens: base=<tokens> suffix=<tokens> full=<tokens>
kv_blocks: working=<count> block_tokens=<tokens>
```

Why this matters:

- The GUI can now launch production training with the same cache block size used
  by startup self-check and the replay/suffix train path.
- The GUI can inspect whether a step actually used prefix replay and how much of
  the current train step was suffix vs committed base context.

Boundary:

- The GUI displays the metrics that already exist in JSONL.
- It does not yet expose multi-sample continuous batch controls because that
  training path is not implemented yet.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 30:

- Continue toward multi-sample continuous batch support.
- Run a real client-launched production session training smoke once the current
  environment has the target CUDA stack and model weights available.

## 2026-06-16 Training Pipeline Implementation Pass 31

Closed the first real CUDA production-session single-step smoke against the
D-drive session data and the local Qwen3.6 model.

Implemented/fixed:

- Corrected production CPU RAM self-check so Adam m/v memory is estimated from
  the active train window, not from all 40 backbone layers.
- Corrected CUDA cache store device canonicalization so `cuda` allocations report
  the actual device such as `cuda:0`.
- Added Triton allocator setup for CUDA training and checkpoint backward paths.
- Made linear-attention cache restore replace cache tensor storage instead of
  in-place copying over tensors that may still be referenced by autograd.
- For zero-prefix session batches, the train loop now skips the continuous-cache
  adapter and records `cache_skipped_reason=zero_prefix`.
- For replay/suffix batches, suffix input is padded to a 4-token multiple on CUDA
  so full-attention SDPA/flash mask layouts stay aligned.
- Added saved-tensor CPU offload around eager suffix segments that need backward
  through frozen layers after resident parameter eviction.
- Switched Qwen construction to require `flash_attention_2` by default. Missing
  `flash_attn_2_cuda` now raises immediately instead of falling back to SDPA or a
  slow attention path.

Real CUDA smoke command:

```text
.\.venv\Scripts\python.exe scripts\train_gui_vla.py --backend qwen --qwen-mode production-session-train --model-path "$HOME\.cache\huggingface\manual_models\Qwen3.6-35B-A3B" --session-dir D:\dnf-session2 --output-dir outputs\train\client-production-smoke --target-epochs 1 --dataset-limit 1 --max-steps 1 --max-context-tokens 2048 --train-layer-window-size 1 --train-layer-window-steps 1 --gradient-bucket-layers 4 --gpu-resident-chunk-layers 1 --checkpoint-recompute-layers 4 --continuous-cache-block-size-tokens 128 --learning-rate 0.00001 --metrics-jsonl outputs\train\client-production-smoke\qwen-production-session-metrics.jsonl --device cuda
```

Observed result:

```text
loss=16.956754684448242
step_seconds=82.5245077998843
train_window_index=0
layer_types=["linear_attention"]
seq_len=788
full_batch_seq_len=817
full_batch_nonpad_tokens=817
cache_replay_prefix_tokens=32
cache_train_suffix_tokens=788
cache_base_seq_len=32
cache_working_kv_blocks=7
cuda_peak_allocated_bytes=13388533760
cpu_update_params=842700992
resident_update_params=446571248
```

Startup self-check printed:

```text
resource_self_check=ok
cache_allocation_probe=ok
cache_forward_backward_stress_probe=ok
```

The epoch-boundary production artifact was written:

```text
outputs\train\client-production-smoke\production-000001\qwen_model.safetensors
outputs\train\client-production-smoke\production-000001\gui_resident_modules.safetensors
outputs\train\client-production-smoke\production-000001\guipilot_production_manifest.json
```

Artifact notes:

- `qwen_model.safetensors` is about 67.29 GB.
- `gui_resident_modules.safetensors` is about 0.89 GB.
- The manifest reports `artifact_type=full_production_model` and
  `completed_epochs=1`.
- The manifest currently reports `full_weight_coverage=false`; this remains a
  correctness gap before declaring a final inference-ready full artifact.

Important runtime note:

- The training step itself completed and metrics were written.
- The full-artifact export made the command exceed the 10-minute tool timeout.
  Client status should treat export as a separate visible phase instead of only
  showing train-step progress.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_continuous_batch.py tests/test_training_cli.py tests/test_resource_self_check.py tests/test_triton_runtime.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 31:

- Surface the post-epoch export phase clearly in the client training status.
- Verify a client-launched run, not only direct CLI.
- Continue toward multi-sample continuous batch support.
- Resolve `full_weight_coverage=false` before treating exported artifacts as
  final production inference artifacts.

## 2026-06-16 Training Pipeline Implementation Pass 32

Surfaced the epoch artifact export phase for the client training view.

Reason:

- A real single-step production smoke completed the train step and wrote metrics,
  then spent a long time exporting the full Qwen artifact.
- Without explicit export-phase output, the GUI can look stuck after the final
  step of an epoch even though it is writing large safetensors files.

Implemented:

- `production-session-train` now prints and flushes:

```text
qwen_production_artifact_export=started,epoch:<n>,type:<artifact_type>
qwen_production_artifact_export=finished,epoch:<n>,type:<artifact_type>,path:<artifact_dir>,verified:<bool>
```

- The desktop client training subprocess now sets:

```text
PYTHONUNBUFFERED=1
```

so training status output reaches the GUI immediately through the pipe.

- Added `training_status_from_output_lines(...)`.
- The GUI training status text now reports:

```text
Exporting production artifact
Production artifact export finished
```

when the corresponding CLI lines are present.

Boundary:

- This does not change the production artifact export policy.
- It only makes the long export phase visible to the client.
- The GUI still reads progress/loss from metrics JSONL; artifact export progress
  is phase-level, not byte-level.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 32:

- Verify a client-launched production-session smoke.
- Continue toward multi-sample continuous batch support.
- Resolve `full_weight_coverage=false` before treating exported artifacts as
  final production inference artifacts.

## 2026-06-16 Training Pipeline Implementation Pass 33

Corrected the production Qwen master-store coverage rule.

Problem found:

- The real smoke artifact from pass 31 wrote `qwen_model.safetensors`, but that
  file contained only language-model layer parameters.
- It did not contain non-layer Qwen weights such as:

```text
lm_head.weight
model.language_model.embed_tokens.weight
model.language_model.norm.weight
model.visual.*
```

- Therefore `full_weight_coverage=false` was a real coverage failure, not only a
  manifest bug.

Confirmed local model manifest:

```text
Qwen safetensors tensor count: 1045
layer tensor count: 705
non-layer tensor count: 340
total params: 35.951822704B
backbone params: 33.643489920B
non-backbone params: 2.308332784B
```

Implemented:

- `_load_production_backbone_master_store(...)` now loads the complete Qwen
  safetensors manifest into the CPU master store.
- The rotating layer trainer still extracts only the active layer window with
  `master_store.names_for_layers(...)`.
- This keeps GPU residency windowed while allowing the epoch/full-production
  export to write complete Qwen weights.

Updated production invariant:

```text
CPU master store: complete Qwen parameters
train window store: active language layer subset
resident GUI/openpilot modules: saved separately in gui_resident_modules.safetensors
full_weight_coverage: true only when complete Qwen store and required GUI modules are present
```

Tests added/updated:

- The production base-model master store test now asserts no `layer_indices` or
  `names` filter is passed when loading the base model.
- Added a regression test proving a layer-only store cannot produce a verified
  full-coverage artifact.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_production_checkpoint.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Boundary:

- The existing `outputs\train\client-production-smoke\production-000001`
  artifact was produced before this fix and remains a non-full-coverage artifact.
- A new production-session run is required to verify `full_weight_coverage=true`
  end to end on disk.

Remaining work after pass 33:

- Verify a new production-session artifact generated after this fix.
- Verify a client-launched production-session smoke.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 34

Connected resident module weights to production artifact resume.

Problem found:

- `production-session-train` could discover a verified full/epoch artifact and
  load `qwen_model.safetensors`.
- It did not load `gui_resident_modules.safetensors` back into
  `resident_training_state`.
- Continuing training from a full epoch artifact would therefore keep Qwen
  weights but reinitialize resident GUI/openpilot/Qwen-visual modules.

Implemented:

- Added `load_tensor_state_safetensors(...)`.
- Added artifact helper logic to find:

```text
gui_resident_modules.safetensors
```

- When resuming from a production artifact, the backend now initializes:

```text
resident_training_state.module_state
resident_training_state.parameter_names
resident_training_state.parameter_count
```

from the resident safetensors file when it exists.

Resume semantics after this pass:

```text
Qwen full weights: loaded from qwen_model.safetensors
resident module weights: loaded from gui_resident_modules.safetensors
optimizer state: reinitialized at epoch boundary
```

This matches the simplified confirmed rule that epoch artifacts are complete
weight restore points, while incomplete in-epoch optimizer progress may be
dropped.

Implementation detail:

- `_load_resident_training_state(...)` now accepts module-only resident state.
- If an optimizer state is present, it is loaded.
- If no optimizer state is present, the newly created resident CPU optimizer
  starts fresh.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_production_checkpoint.py tests/test_training_cli.py tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 34:

- Verify a new production-session artifact generated after pass 33/34.
- Verify a client-launched production-session smoke.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 35

Made the client training command path testable and locked it to the production
Qwen session trainer.

Implemented:

- Added a pure GUI-side command builder:

```text
build_production_training_command(...)
```

- The desktop training tab now calls this builder from `_training_command(...)`.
- The builder always launches:

```text
scripts/train_gui_vla.py
--backend qwen
--qwen-mode production-session-train | production-session-inspect
```

- For `production-session-train`, the builder adds:

```text
--max-steps 0
```

so the client production path means "run the selected full epoch plan" rather
than an old step-capped smoke path.

- The command includes the production settings already exposed in the GUI:

```text
--max-context-tokens
--train-layer-window-size
--train-layer-window-steps
--gradient-bucket-layers
--gpu-resident-chunk-layers
--checkpoint-recompute-layers
--continuous-cache-block-size-tokens
--learning-rate
--metrics-jsonl
--session-dir ...
```

Regression tests now assert:

- Training mode is `production-session-train`.
- Inspect mode is `production-session-inspect`.
- Continuous-cache block tokens are passed.
- Training mode passes `--max-steps 0`.
- Inspect mode does not force train-step execution.
- Legacy text/gui action JSONL flags are absent from the GUI production command.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 35:

- Verify a new production-session artifact generated after pass 33/34.
- Verify a real client-launched production-session smoke.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 36

Forced openpilot visual resident modules into production session artifacts.

Problem found:

- A short production-session smoke may start from a sample with no historical
  visual memory.
- In that case the training probe could materialize only the Qwen native visual
  resident module and omit:

```text
memory_encoder.*
memory_bridge.*
```

- This made `gui_resident_modules.safetensors` incomplete for production
  restore, even though those modules are required by the confirmed
  openpilot_like historical visual path.

Implemented:

- Added the old openpilot visual resident override.
- `production-session-train` enabled that override unconditionally at that stage.
- The training probe now materializes and saves the openpilot visual memory
  resident modules even when the first/current sample has no historical frames.

Production rule after this pass:

```text
Qwen full weights: qwen_model.safetensors
Qwen native visual resident state: gui_resident_modules.safetensors
openpilot_like memory encoder/bridge state: gui_resident_modules.safetensors
```

The artifact is not considered full production coverage unless both the complete
Qwen store and the required GUI/openpilot resident modules are present.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_cli.py tests/test_production_checkpoint.py -q
result: passed
```

Remaining work after pass 36:

- Generate a new real production-session artifact after passes 33-36.
- Verify the new artifact reports `full_weight_coverage=true`.
- Verify a real client-launched production-session smoke.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Pipeline Implementation Pass 37

Fixed production artifact manifest path verification for relative output paths
and verified a new real CUDA production-session artifact.

Problem found during the first post-pass-36 smoke:

- The training/export path produced full weights and full resident module
  coverage.
- The manifest still reported `verified=false`.
- Root cause: when `output_dir` was relative, `weight_files` could be written
  as an output-prefixed path inside the artifact manifest. Manifest loading then
  joined that path with `artifact_dir` again and failed file existence checks.

Implemented:

- Artifact weight paths are now normalized against the resolved artifact
  directory.
- Relative paths returned by local save calls are treated as process-relative
  first.
- Plain artifact-local names such as `model.safetensors` remain supported.

Production manifest rule after this pass:

```text
weight_files:
  - qwen_model.safetensors
  - gui_resident_modules.safetensors
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_production_checkpoint.py tests/test_training_cli.py -q
result: passed
```

Real CUDA smoke:

```text
command: production-session-train, cuda, D:\dnf-session2, dataset-limit=1, max-steps=1
output: outputs\train\client-production-smoke-pass37\production-000001
result: qwen_production_session_train=ok
artifact verified: true
full_weight_coverage: true
loss: 16.956754684448242
step_seconds: 80.62020750006195
cuda_peak_allocated_bytes: 13982371328
```

Artifact file coverage:

```text
qwen_model.safetensors: 1045 keys, includes embeddings, lm_head, Qwen native visual tower
gui_resident_modules.safetensors: 823 keys, includes qwen_visual, memory_encoder, memory_bridge
```

Remaining work after pass 37:

- Verify a real client-launched production-session smoke from the GUI training
  tab.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Client Integration Pass 38

Hardened the client training tab for production-session training output.

Implemented:

- GUI status parsing now recognizes:

```text
resource_self_check=ok
extreme_resource_estimate=ok
cache_allocation_probe=ok
cache_forward_backward_stress_probe=ok
qwen_production_artifact_export=started
qwen_production_artifact_export=finished,...,verified:True|False
qwen_production_session_inspect=ok
qwen_production_session_train=ok
```

- The training tab now parses resource self-check lines into a compact memory
  summary instead of using hard-coded memory budget bars.
- The memory panel can show:

```text
GPU current / peak from metrics
planned VRAM from startup self-check
planned CPU RAM
planned pinned RAM
KV-cache allocation
linear-cache allocation
```

- The epoch/session timeline now uses
  `SessionTrainingSummary.session_boundaries` and real
  `sequence_position_ms`, so selected sessions are drawn by actual duration
  instead of equal-width placeholders.
- Session sequence inspection is cached by selected session list, so live
  status refresh does not repeatedly rescan sessions.
- Metrics JSONL reading now tails the file instead of rereading the entire file
  every GUI refresh. This keeps long training runs responsive while preserving
  the recent loss curve/table view.
- During subprocess output updates, the GUI now refreshes loss, timeline, and
  memory panels together.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 38:

- Verify a real client-launched production-session smoke from the GUI training
  tab or an equivalent subprocess path driven by the GUI command builder.
- Continue toward multi-sample continuous batch support.

## 2026-06-16 Training Client Integration Pass 39

Verified the GUI training command path with a real CUDA production-session
training smoke.

Implemented before the smoke:

- The GUI production command builder now passes:

```text
--device cuda
```

explicitly. The training CLI default is also CUDA, but the GUI command should
not rely on implicit production device selection.

Smoke method:

- Created a tiny two-frame recording session under:

```text
outputs\train\gui-builder-smoke-session-pass39
```

- Built the training command only through:

```text
build_production_training_command(...)
```

- Ran that command as the training tab subprocess would run it, including:

```text
PYTHONUNBUFFERED=1
--qwen-mode production-session-train
--max-steps 0
--device cuda
--session-dir outputs\train\gui-builder-smoke-session-pass39
```

Result:

```text
output: outputs\train\client-builder-smoke-pass39\production-000001
qwen_production_session_train=ok
qwen_production_saved_artifacts_verified=[True]
manifest verified: true
full_weight_coverage: true
loss: 18.1597957611084
step_seconds: 49.57180420000009
cuda_peak_allocated_bytes: 11307511808
```

Artifact file coverage:

```text
qwen_model.safetensors: 1045 keys, includes embeddings, lm_head, Qwen native visual tower
gui_resident_modules.safetensors: 823 keys, includes qwen_visual, memory_encoder, memory_bridge
```

This verifies that the GUI command path is connected to the production session
trainer, uses the real session reader, writes production metrics, performs
startup resource/cache checks, and exports a verified full production artifact.

Remaining work after pass 39:

- Continue toward multi-sample continuous batch support.
- Continue H2D/D2H async pipeline production hardening beyond the current
  startup self-check and resident/prefetch scaffolding.

## 2026-06-16 Training Pipeline Implementation Pass 40

Implemented the first production data/cache foundation for multi-sample
continuous batch.

Confirmed semantic rule implemented in this pass:

```text
one continuous batch = one shared base prefix/replay state
sample_i = shared base prefix + private redundant suffix_i
private suffix_i may include:
  historical openpilot_like frame memory tokens
  previous assistant intention/action text
  current Qwen native frame
  current supervised intention/action target
samples must not share private working KV blocks
only detached replay output may become committed base state
```

Implemented:

- `GuiTextPairBatch` now carries history split metadata:

```text
continuous_prefix_history_lengths
continuous_suffix_history_lengths
```

- `build_continuous_prefix_replay_batch(...)` now:
  - validates shared prefix tokens across samples;
  - returns a single replay row for the shared base prefix;
  - keeps only prefix/base visual memory.

- `build_continuous_suffix_batch(...)` now:
  - supports batch size > 1;
  - keeps each sample's private suffix;
  - pads shorter suffix rows with attention/loss masking;
  - carries private suffix visual-memory clips when the suffix itself contains
    openpilot_like memory tokens.

- Session training batch construction now uses the first selected sample as the
  shared base prefix. Later samples may carry additional historical
  frame/intention/action context in their private suffix, matching the confirmed
  redundant continuous batch design.

- Session cycler supports `micro_batch_size > 1`.
  - Sequential production cycling no longer wraps inside the final epoch batch.
  - The final epoch batch may be smaller than `micro_batch_size`.

- Production CLI now passes `micro_batch_size` into the session cycler.
  - `epoch_steps` and `target_steps` use `ceil(sample_count / micro_batch_size)`.

- Qwen continuous full-attention cache adapter now supports multi-sample suffix
  batches:
  - all samples share the same base full-KV table;
  - each sample writes to private working KV block tables;
  - returned K/V tensors preserve per-sample isolation.

- Qwen linear-attention cache state can now expand a detached replay base state
  from batch size 1 to suffix batch size N, so every sample starts from the same
  committed linear state and then updates independently.

- GUI/openpilot memory token injection now allows padded visual memory slots.
  Only actual `<|gui_frame_memory_pad|>` token positions are injected; padded
  slots are ignored.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_session_training.py tests/test_text_pair_batch.py tests/test_continuous_batch.py tests/test_qwen_window_training_probe.py tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 40:

- Run a real CUDA micro-batch production smoke when enough time/disk budget is
  acceptable.
- Continue H2D/D2H async pipeline production hardening beyond the current
  startup self-check and resident/prefetch scaffolding.

## 2026-06-16 Training Pipeline Implementation Pass 41

H2D / D2H async pipeline hardening.

Implemented:

- `LayerParameterTransferPool` now allocates H2D staging as a slot-local ring:

```text
slot_0 staging range -> layer slot 0 H2D
slot_1 staging range -> layer slot 1 H2D
...
```

This prevents one prefetched layer from overwriting another layer's pinned
staging bytes while CUDA H2D copies are still queued on the H2D stream.

- CUDA H2D staging now validates that the staging buffer is pinned.
- A provided H2D staging buffer must be large enough for the whole transfer-slot
  ring, not only one layer.
- `AsyncLayerGradientBucketPool` can now preallocate flat CPU gradient bucket
  slot storage. In CUDA mode this storage is pinned and failure is fatal.
- The Qwen train-step gradient path now sizes gradient bucket slots from the
  active train-window layers.
- Gradient bucket slots are released only after CPU AdamW has consumed the
  bucket and updated host parameters. This matches the confirmed rule:

```text
D2H bucket ready -> CPU AdamW updates host params -> bucket recycle
```

- Production session training now applies the pinned host-parameter plan from
  the startup self-check to the owner `CpuMasterParameterStore`.
  - If CUDA pinning fails, training raises immediately.
  - The pinned tensors are the bf16 owner tensors; no second pinned cache is
    created.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_async_pipeline.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_resident_window.py tests/test_resource_self_check.py tests/test_parameter_store.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 41:

- D2H/CPU Adam overlap is now slot-safe, but still conservative because the
  current train step waits for each bucket before passing it to CPU AdamW.
- Run a real CUDA production smoke for this H2D/D2H hardening pass when time and
  disk budget allow.

## 2026-06-16 Training Pipeline Implementation Pass 42

Pinned-memory startup budget resolution.

Implemented:

- Added startup pinned-memory budget resolution:

```text
user pinned_memory_budget_gb > 0
  -> request exactly that many bytes
  -> allocation failure is fatal

user pinned_memory_budget_gb = 0
  -> probe the largest useful pinned-memory budget
  -> upper bound = required H2D/D2H/metadata buffers + owner host params
```

- The auto probe does not chase an unlimited system-wide number. It stops at
  the maximum amount that can improve this trainer's transfer path.
- The probe validates that the required pinned transfer buffers can be acquired.
  If not, startup fails before training.
- Production session self-check now runs in two phases:
  - estimate required pinned buffers;
  - resolve/probe pinned budget;
  - rebuild and print the final CPU/pinned/VRAM summary.
- The final summary's remaining pinned budget is then applied to
  `CpuMasterParameterStore.pin_by_plan(...)`.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_async_pipeline.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 42:

- Run a real CUDA production smoke for the H2D/D2H and pinned-memory changes
  when time and disk budget allow.

## 2026-06-16 Training Pipeline Implementation Pass 43

D2H bucket consumption and CPU Adam overlap refinement.

Implemented:

- The Qwen train-step gradient path no longer collects all pending bucket
  tensors into one dictionary before CPU AdamW.
- It now enqueues buckets, then consumes bucket-ready events one slot at a time:

```text
enqueue bucket 0 D2H
enqueue bucket 1 D2H
wait bucket 0 -> CPU AdamW bucket 0 -> release bucket 0
wait bucket 1 -> CPU AdamW bucket 1 -> release bucket 1
```

- This allows CPU AdamW for an earlier bucket to overlap with D2H copies for
  later buckets already queued on the D2H stream.
- Bucket storage is still recycled only after CPU AdamW has completed for that
  bucket.
- Optimizer step semantics remain one logical training step:
  - first non-empty bucket advances Adam step;
  - later buckets update with the same step.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_async_pipeline.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 43:

- Run a real CUDA production smoke for the H2D/D2H and pinned-memory changes
  when time and disk budget allow.

## 2026-06-16 Training Pipeline Implementation Pass 44

Resource self-check correction for H2D staging ring.

Issue found during CUDA-smoke preparation:

After pass 41, H2D staging was made slot-local:

```text
required H2D staging bytes = max_layer_param_bytes * concurrent_h2d_staging_slots
```

The resource self-check was still estimating H2D staging from
`h2d_prefetch_distance_layers`, which under-counted pinned memory once the
transfer pool used dedicated staging ranges.

Implemented:

- Added `estimate_h2d_staging_slot_layers(schedule)`.
- `estimate_resource_self_check_from_store(...)` now estimates H2D staging with
  the concurrent staging slot count:

```text
max(gpu_resident_chunk_layers, h2d_prefetch_distance_layers, 1)
```

- `LayerParameterTransferPool` now separates GPU parameter slots from H2D
  staging slots.
- Staging slots are released after the H2D ready event is consumed.
- This makes pinned required memory match the actual transfer pool allocation:

```text
concurrent H2D staging slots
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_gui_recorder_app.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 44:

- Run a real CUDA production smoke for the H2D/D2H and pinned-memory changes
  when time and disk budget allow.

## 2026-06-16 Training Pipeline Implementation Pass 45

Pinned-memory pressure fix during real CUDA smoke.

CUDA smoke preparation found one more pinned-memory consumer:

```text
torch.autograd.graph.save_on_cpu(pin_memory=True)
```

This path offloaded checkpoint/recompute activations into pinned CPU memory, but
activation offload was not part of the confirmed pinned-memory ownership model:

```text
required H2D staging ring
required D2H gradient bucket pool
small metadata buffers
remaining pinned budget for bf16 owner host params
```

Result from the failed smoke before the fix:

```text
output_dir=outputs\train\client-h2d-d2h-smoke-pass45
resource_self_check=ok
pinned_ram_allocated=h2d_stage:1.570GiB,d2h_buckets:6.279GiB,metadata:0.062GiB,host_params:2.089GiB,total:10.000GiB
failure=torch.AcceleratorError CUDA out of memory
location=torch.autograd.graph.save_on_cpu(pin_memory=True)
```

Implemented:

- Qwen checkpoint/recompute activation offload now uses pageable CPU memory:

```text
torch.autograd.graph.save_on_cpu(pin_memory=False)
```

- Pinned memory remains reserved for the explicit H2D/D2H/host-param transfer
  pipeline. If activation offload needs a pinned fast path later, it must be
  added as a separately budgeted owner.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_async_pipeline.py tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

## 2026-06-16 Training Pipeline Implementation Pass 46

Real CUDA production smoke after H2D/D2H and pinned-memory hardening.

Command shape:

```text
.\.venv\Scripts\python.exe scripts\train_gui_vla.py
  --backend qwen
  --qwen-mode production-session-train
  --session-dir D:\dnf-session2
  --target-epochs 1
  --dataset-limit 2
  --max-steps 1
  --output-dir outputs\train\client-h2d-d2h-smoke-pass46
  --metrics-jsonl outputs\train\client-h2d-d2h-smoke-pass46\qwen-production-session-metrics.jsonl
  --device cuda
  --pinned-memory-budget-gb 10
```

Notes:

- `dataset-limit=2` and `max-steps=1` intentionally avoid completing an epoch,
  so this smoke does not export a 67GB full checkpoint.
- This validates the real production session train path through self-check,
  continuous cache replay, H2D/D2H transfer slots, gradient buckets, and CPU
  AdamW.

Startup resource output:

```text
resource_self_check=ok
cpu_ram_estimated=host_params:66.965GiB,adam_mv:37.624GiB,gradient_buckets:6.279GiB,scratch_metadata:0.500GiB,total:112.937GiB
pinned_ram_allocated=h2d_stage:1.570GiB,d2h_buckets:6.279GiB,metadata:0.062GiB,host_params:2.089GiB,total:10.000GiB
vram_estimated=static_reserved:14.752GiB,measured_peak_extra:0.000GiB,total_peak:14.752GiB
cache_allocation_probe=ok
cache_forward_backward_stress_probe=ok
pinned_host_params_applied=bytes:2243299456,tensors:198,skipped_bytes:69660345952,skipped_tensors:847
```

Training result:

```text
qwen_production_requested_steps=1
qwen_production_window_indices=(0,)
qwen_production_saved_artifacts=[]
qwen_production_losses_by_window=[[13.922072410583496]]
qwen_production_session_train=ok
```

Metrics:

```text
loss=13.922072410583496
step_seconds=124.04514840000047
seq_len=792
batch_size=1
continuous_cache_prefix_replayed=true
cache_replay_prefix_tokens=64
cache_train_suffix_tokens=792
cache_working_kv_blocks=7
cpu_optimizer_step=1
cpu_update_params=5049750976
gradient_slots=6
gradient_tensors=105
cuda_peak_allocated_bytes=30801944064
cuda_allocated_bytes=17161742848
```

Verification after the CUDA smoke:

```text
.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Remaining work after pass 46:

- The production training path now runs end-to-end for a real CUDA 1-step
  session smoke without exporting a full checkpoint.
- Longer multi-epoch GUI-driven experiments can now focus on speed and loss
  behavior rather than basic wiring correctness.

## 2026-06-16 Resident Layer Ring Design Correction

Confirmed correction:

`train_layer_window_size` must not imply that train-window weights stay resident
on GPU until backward finishes.

The train window only defines which Qwen backbone layers are trainable and will
produce gradients in this optimizer pass. It must not define a separate resident
weight lifetime.

Unified resident rule:

```text
forward layer weight load
recompute layer weight load
trainable layer weight load
non-trainable layer weight load

all use the same layer-wise H2D ring/prefetch scheduler
```

The GPU resident parameter ring size is controlled by:

```text
gpu_resident_chunk_layers
```

H2D staging is also fixed by:

```text
gpu_resident_chunk_layers
```

and H2D still operates in layer units:

```text
CPU layer params
-> H2D staging ring slot
-> GPU resident layer slot
-> layer compute
-> evict/reuse slot
```

`h2d_prefetch_distance_layers` controls how far ahead the scheduler attempts to
enqueue future layer transfers, but it must not expand the fundamental resident
chunk/window size beyond `gpu_resident_chunk_layers`.

Important consequence:

The previous formula:

```text
train_window_layers
+ gpu_resident_chunk_layers
+ h2d_prefetch_distance_layers
```

is not the desired production resident weight model.

The desired model is:

```text
resident GPU layer slots ~= gpu_resident_chunk_layers
H2D staging slots         ~= gpu_resident_chunk_layers
```

Training layers are not special in residency:

```text
if layer is trainable:
  prefetch -> compute -> keep only what autograd/grad path requires -> evict
  later recompute/backward requests it again through the same ring

if layer is not trainable:
  prefetch -> compute -> evict
```

The implementation must therefore remove the current distinction where
train-window layers are treated as long-lived GPU parameter slots. Forward and
recompute should share the same ring-prefetch path for all Qwen backbone layers.

## 2026-06-16 Continuous Cache Commit Optimization Requirement

Additional requirement / optimization direction:

The earlier cache design assumed:

```text
train forward/backward
-> optimizer update
-> run a separate detached replay forward
-> commit new KV/cache state
```

This may force an extra forward per training step and can become a major source
of the current 100s-level step time.

New optimization to evaluate and implement if semantically valid:

During one continuous batch, commit the farthest already-determined prefix state
directly from the batch's forward path instead of always replaying after the
training step.

Example:

```text
batch has sample_1, sample_2, sample_3
sample_3 is the latest supervised target
```

For `sample_3`, the latest native Qwen frame plus current intention/action
target is not safe to commit as future history. However, the earlier part of
`sample_3` may already be represented as:

```text
openpilot_like compressed historical frame
+ historical intention text
+ historical action text
```

Those deterministic historical tokens can be candidates for direct cache commit.

Desired cache commit boundary:

```text
commit all tokens up to the farthest deterministic historical prefix
do not commit:
  current native Qwen high-fidelity frame
  current supervised intention/action target
  any token whose state depends on still-unfinalized current prediction
```

This changes the cache strategy from:

```text
always replay after every train step
```

to:

```text
use in-batch forward results to advance committed cache when the boundary is
already represented by stable openpilot_like history
only replay when no safe in-batch commit boundary exists
```

Implementation implications:

- Batch construction must expose a `commit_boundary` or equivalent metadata.
- The boundary is per sequence/sample and marks the last token that can become
  committed historical cache.
- For multi-sample continuous batch, later samples may contain redundant
  historical suffix tokens. These redundant historical tokens can potentially be
  used to advance the committed state without a second replay.
- Latest native Qwen observation and current supervised assistant output remain
  working-cache only.

Important caveat:

If a cache state is committed before the optimizer update, the cache was produced
by the previous parameter version. A post-update replay gives weight-consistent
cache; direct in-batch commit trades that consistency for speed. The
implementation must make this policy explicit and test it. If exact
weight-version consistency is required, direct commit may only be valid within
the same optimization step or must be followed by a lower-cost refresh strategy.

Next design work:

- Add explicit commit-boundary metadata to session/continuous batches.
- Profile whether `continuous_cache_prepare` is dominated by replay.
- Implement and test direct commit from in-batch deterministic prefix.
- Compare:

```text
post-step replay commit
vs direct in-batch prefix commit
```

on step time, loss behavior, and cache correctness.

## 2026-06-16 Pinned Memory System Limit Requirement

Confirmed correction:

`pinned_memory_budget_gb = 0` must probe the current Windows/CUDA system pinned
allocation limit, even for smoke runs.

The previous pass 42 implementation stopped probing at:

```text
required H2D/D2H/metadata pinned buffers
+ owner host parameter bytes
```

This is no longer the desired behavior.

New rule:

```text
pinned_memory_budget_gb > 0
  -> request exactly the user value
  -> failure is fatal

pinned_memory_budget_gb = 0
  -> probe the largest pinned allocation the current system can satisfy
  -> probe upper bound is current available physical RAM
  -> failure to allocate required transfer buffers is fatal
```

Runtime output must distinguish:

```text
pinned_memory_budget_resolved
  the probed or explicit pinned budget limit

pinned_ram_allocated
  the portion the trainer actually plans to use:
    H2D staging
    D2H gradient buckets
    metadata
    pinned owner host params
```

If the system pinned limit is larger than the trainer can use, the extra budget
is reported as resolved budget but not allocated into a useless cache.

Implementation update:

- `resolve_pinned_memory_budget_bytes(...)` now probes to current available
  physical RAM when `requested_budget_bytes` is zero/None.
- The old `maximum_useful_bytes` cap was removed.
- Production session self-check now prints:

```text
pinned_memory_budget_resolved=mode:auto_system_limit,bytes:...,gib:...
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_async_pipeline.py tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

## 2026-06-16 Training Runtime Profile Pass 1

Implemented:

- Added debug-only train-step profiling.
- Enable with:

```text
GUIPILOT_TRAIN_PROFILE=1
```

- Default production metrics remain quiet.
- When enabled, metrics JSONL includes:

```text
metrics.profile.stage_seconds
metrics.profile.stage_cuda_allocated_bytes
metrics.profile.stage_cuda_peak_allocated_bytes
```

Tracked first-stage buckets:

```text
continuous_cache_prepare
train_step.batch_to_device
train_step.prepare_inputs_embeds
train_step.position_embeddings
train_step.prefix_forward
train_step.train_window_forward
train_step.suffix_forward
train_step.loss_forward
train_step.backward
train_step.loss_to_cpu
train_step.gradient_d2h_and_cpu_adam
train_step.resident_visual_optimizer
train_step.cleanup
train_step.manager_close
```

Also fixed pinned system-limit probe:

- System-limit probe now runs in a subprocess.
- The subprocess uses CUDA Runtime `cudaHostAlloc/cudaFreeHost`.
- This prevents the probe from polluting the main training process CUDA/pinned
  allocation state.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_resource_self_check.py tests/test_async_pipeline.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest -q
result: all tests passed
```

Real CUDA profile smoke:

```text
output_dir=outputs\train\client-profile-system-limit-smoke-pass50
GUIPILOT_TRAIN_PROFILE=1
pinned_memory_budget_gb=0
dataset_limit=2
max_steps=1
```

Startup result:

```text
pinned_memory_budget_resolved=mode:auto_system_limit,bytes:83684753408,gib:77.938
resource_self_check=ok
cpu_ram_estimated=host_params:66.965GiB,adam_mv:37.624GiB,gradient_buckets:6.279GiB,scratch_metadata:0.500GiB,total:112.937GiB
pinned_ram_allocated=h2d_stage:1.570GiB,d2h_buckets:6.279GiB,metadata:0.062GiB,host_params:66.965GiB,total:74.876GiB
cache_allocation_probe=ok
cache_forward_backward_stress_probe=ok
pinned_host_params_applied=bytes:71903645408,tensors:1045,skipped_bytes:0,skipped_tensors:0
```

Training result:

```text
loss=13.564675331115723
step_seconds=112.1100374000016
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=30801944064
```

Top profile buckets:

```text
train_step.suffix_forward:             37.217s
train_step.backward:                   34.566s
train_step.gradient_d2h_and_cpu_adam:  26.922s
continuous_cache_prepare:              20.978s
train_step.resident_visual_optimizer:   6.268s
train_step.train_window_forward:        4.977s
```

Initial diagnosis:

1. `continuous_cache_prepare` is too expensive for a 64-token prefix. The
   current implementation still rebuilds/replays the prefix cache per step
   instead of carrying a persistent committed cache state through the sequential
   session stream.

2. `suffix_forward` and `backward` dominate. With train window 0-5, the suffix
   contains layers 6-39, and the checkpoint/recompute path forces substantial
   suffix forward and backward/recompute work. This needs finer per-layer timing
   and operator-path validation.

3. `gradient_d2h_and_cpu_adam` is also too high. The current profile bucket
   combines D2H wait and CPU AdamW update, so the next pass must split it into:

```text
gradient bucket acquire / D2H enqueue
D2H wait
CPU Adam chunk update
bucket release
```

4. Full pinned host params are now used in the system-limit smoke, so H2D should
   not be the only explanation for 112s/step. The next profile pass must add
   per-layer resident materialize / H2D wait / compute timing.

Next required fixes:

- Persist and reuse committed continuous cache state across sequential session
  samples instead of replaying the prefix from scratch each step.
- Split D2H and CPU AdamW timing, then optimize the dominant side.
- Add per-layer/per-window timing in resident manager and Qwen layer execution.
- Verify efficient kernels used by suffix/attention/MoE paths during the slow
  buckets.
- Re-run CUDA profile after each change and target 10s-20s step time for this
  small smoke shape.

## 2026-06-16 Training Runtime Efficiency Requirement

Problem observed:

The latest successful real CUDA production smoke completed one train step in
about 124 seconds:

```text
step_seconds=124.04514840000047
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=30801944064
```

This is not acceptable for a production client training flow.

Expected direction:

Given current pinned-memory bandwidth can approach roughly 60GB/s, one training
step should not stretch to the 100s level merely because weights move H2D/D2H.
Even with:

```text
forward H2D of needed layer weights
backward/recompute H2D of needed layer weights
train-gradient D2H
CPU optimizer update
```

the target should be closer to the 10s-20s range for this small smoke shape,
unless profiling proves a real model-kernel bottleneck.

New requirement:

The next implementation phase must add and use stage-level profiling to identify
where time and memory are actually spent. Required profile buckets:

```text
startup / model load
static resource self-check
pinned budget probing
host parameter pinning
session batch construction
continuous prefix replay / KV-cache build
native Qwen visual encoding
openpilot_like visual memory encoding
H2D parameter transfer wait
forward compute
checkpoint recompute
backward compute
D2H gradient transfer wait
CPU AdamW update
resident visual optimizer update
cache commit / cleanup
metrics write
```

The profiler must be available in debug/development mode without making normal
production logs noisy.

Memory and operator checks:

The same phase must evaluate abnormal VRAM/CPU/pinned usage:

```text
static VRAM parameter slots
KV-cache allocation and hit/use state
activation/recompute peak
attention workspace peak
fused linear cross entropy workspace
H2D staging
D2H buckets
pinned host params
CPU Adam m/v
CPU temporary scratch
```

If VRAM peak is unexpectedly high, the investigation must check whether required
efficient kernels are actually active:

```text
Flash Attention / SDPA path
linear attention kernels
fused linear cross entropy
MROPE / Qwen visual path
grouped MoE kernels
checkpoint/recompute behavior
KV-cache reuse behavior
```

Production goal:

The training process exposed by the client must become genuinely efficient and
usable:

```text
GPU compute should be kept busy
VRAM should be used intentionally, not wasted by stale resident weights
CPU RAM should be bounded and explainable
pinned RAM should follow the system-limit policy but only useful owner buffers
  should remain allocated
CPU AdamW should use available CPU parallelism
continuous batch should support large batch throughput
KV-cache should reduce repeated prefix work
```

The client training tab must remain a production entrypoint, not only a smoke
runner. Longer experiments should be able to show meaningful throughput, stable
resource use, and a visible loss curve.

## 2026-06-16 Continuous Cache Commit Boundary Requirement

Additional training-cache requirement:

The previous continuous-cache direction was:

```text
train forward/backward
optimizer update
run a separate detached replay forward
commit replayed KV/cache state for later steps
```

This is semantically clean, but it risks adding an extra forward pass to every
training step.

Updated requirement:

When a continuous batch contains multiple samples from the same trajectory, all
samples share the same committed base prefix, but later samples may redundantly
contain additional already-determined history:

```text
sample 1 = base_state + current Qwen frame + target intention/action
sample 2 = base_state + stable openpilot_like history for sample 1
         + current Qwen frame + target intention/action
sample 3 = base_state + stable openpilot_like history for sample 1
         + stable openpilot_like history for sample 2
         + current Qwen frame + target intention/action
```

For the farthest sample in the batch, the stable part before its current native
Qwen observation is allowed to become the next committed cache state. The latest
native Qwen frame and the current supervised intention/action must not be
committed.

The code must therefore track a safe commit boundary per sample:

```text
continuous_safe_commit_lengths:
  token count from the beginning of the full sample row through the last stable
  history token that may enter long-lived cache.

continuous_safe_commit_history_lengths:
  history-memory slot count covered by the same stable boundary.

safe suffix length:
  continuous_safe_commit_lengths[i] - shared continuous_prefix_lengths[i].
```

Important implementation caveat:

Full-attention KV blocks can be committed from a selected sample working table
up to the safe token boundary, but Qwen linear-attention recurrent/conv state
cannot use the final state after the sample has already continued through the
current Qwen observation and supervised target. Direct in-batch commit must
either capture the linear cache state exactly at the safe boundary or add an
explicit no-loss commit row whose suffix ends at the safe boundary.

Current code status:

```text
implemented:
  GuiTextPairBatch carries continuous_safe_commit_lengths and
  continuous_safe_commit_history_lengths.

implemented:
  Session training batch construction sets the safe boundary to each sample's
  own stable prefix, i.e. before the current native Qwen observation.

implemented:
  Continuous suffix batches preserve the safe boundary metadata.

implemented:
  Qwen continuous-cache preparation reports the farthest safe commit candidate
  in metrics:
    cache_safe_commit_sample_index
    cache_safe_commit_total_tokens
    cache_safe_commit_suffix_tokens
    cache_safe_commit_history_slots
    cache_safe_commit_suffix_history_slots

not yet implemented:
  Long-lived committed cache state reuse across training steps.

not yet implemented:
  Direct commit from multi-sample working cache with correct linear-attention
  boundary state.
```

## 2026-06-16 Resident Ring Capacity Code Correction

Confirmed design:

```text
train_layer_window_size:
  Only controls how many layers are trainable in the current rotating training
  window.

gpu_resident_chunk_layers:
  The only parameter that controls the GPU layer-parameter resident ring size.

h2d_prefetch_distance_layers:
  Controls how far ahead scheduling may look; it must not increase GPU resident
  parameter slot capacity.
```

Code correction completed:

```text
estimate_resident_parameter_slot_layers(config)
  now returns config.gpu_resident_chunk_layers.

estimate_h2d_staging_slot_layers(config)
  now returns config.gpu_resident_chunk_layers.

resource self-check
  now estimates GPU layer slot bytes and pinned H2D staging bytes from the same
  resident chunk ring size.

prefetch scheduling
  checks free GPU parameter slots before trying to enqueue a future layer
  transfer. If the ring is full, it does not allocate extra resident slots.
```

Important remaining implementation work:

The current correction prevents hidden VRAM expansion from prefetch. It does
not yet implement the final high-throughput H2D design where CPU pinned staging
can run ahead while GPU parameter slots remain bounded by
gpu_resident_chunk_layers. That requires a staging-only prefetch state that is
later bound into a reusable GPU slot exactly when the compute ring advances.

Follow-up finding:

The current train-window autograd path still calls checkpointed Qwen chunks with
`keep_resident_on_grad=True`. That means trainable layer parameters are kept
resident after forward until backward can accumulate gradients on the same live
parameter objects. This is the old hidden-residency assumption and conflicts
with the corrected ring rule above.

Therefore the next required implementation step is not another CUDA smoke with
the old backward path. It is a train-window backward redesign where trainable
layers use the same bounded ring as non-trainable layers:

```text
forward/recompute loads layer through gpu_resident_chunk_layers ring
layer gradients are captured before the GPU slot is reused
D2H gradient bucket transfer owns gradient lifetime
CPU AdamW updates the CPU master store
model parameters can be evicted/reused without waiting for the whole train
window to finish backward
```

Until that layerwise backward/offload path exists, running production training
with the corrected resident slot estimate would either fail due to no free slot
or require restoring the old hidden train-window residency, which is explicitly
not allowed.

## 2026-06-16 Bounded Train-Window Backward Pass 1

Implemented the first bounded-ring train-window backward path.

Code changes:

```text
_EvictedParameterGradientCapture
  registers hooks on materialized train-window Parameter objects
  copies their gradients to CPU when autograd produces them
  clears post-accumulate .grad when the PyTorch API is available
  exposes GradientBucketSlot-compatible summaries per layer

train-window forward/recompute
  now passes keep_resident_on_grad=False
  passes gradient_capture=<capture object>

_CheckpointedQwenWindow
  wraps grad-enabled recompute with save_on_cpu(pin_memory=False)
  before evicting the layer slot

_run_qwen_grad_window_without_checkpoint
  registers the same gradient capture for linear-attention cache paths

step optimizer update
  uses captured CPU gradients when available
  falls back to the old model.grad bucket path only when no captured gradients
  exist
```

This removes the old assumption that train-window parameters must remain GPU
resident until the entire backward pass finishes.

Current boundary:

```text
implemented:
  train layers can now be evicted like other layers after forward/recompute.

implemented:
  CPU master parameters can be updated from gradients captured from evicted
  Parameter objects.

not final:
  hook capture currently copies gradients to CPU directly. The next performance
  pass should route these captures through the explicit async D2H gradient
  bucket/ring so D2H wait, CPU AdamW, and backward compute can overlap more
  aggressively.
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py::test_checkpointed_train_chunks_capture_gradients_while_evicting_backward_layers tests/test_qwen_window_training_probe.py::test_checkpoint_segment_can_stream_smaller_resident_chunks tests/test_qwen_window_training_probe.py::test_checkpointed_chunks_runs_linear_attention_cache_without_checkpoint -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_schedule.py tests/test_resource_self_check.py tests/test_async_pipeline.py tests/test_resident_window.py -q
result: passed
```

Real CUDA production-session smoke after the hook OOM fix:

```text
session_dir: D:\dnf-session2
dataset_limit: 2
micro_batch_size: 1
max_steps: 1
output_dir: outputs\train\client-bounded-ring-profile-pass1
```

Initial attempt failed inside the gradient hook with CUDA OOM because the hook
returned `torch.zeros_like(gradient)`, allocating an extra CUDA tensor the size
of each captured gradient. The hook was changed to:

```text
copy gradient to CPU with blocking copy
gradient.zero_()
return the same gradient tensor
```

Retest result:

```text
qwen_production_session_train=ok
loss=13.872961044311523
step_seconds=134.75358620000043
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=10995758080
cpu_update_tensors=105
cpu_update_params=5049750976
cache_replay_prefix_tokens=64
cache_train_suffix_tokens=792
cache_safe_commit_suffix_tokens=0
```

Top profile buckets:

```text
train_step.backward:                    50.163s
train_step.suffix_forward:              44.724s
train_step.captured_gradient_cpu_adam_update: 23.343s
continuous_cache_prepare:               20.140s
train_step.resident_visual_optimizer:    7.530s
train_step.train_window_forward:         7.131s
```

Interpretation:

```text
fixed:
  CUDA peak dropped from the previous ~30.8GB profile to ~11.0GB because the
  train window is no longer held resident until backward completes.

not fixed:
  step time is still far above the 10s-20s target.

next targets:
  replace hook-level blocking CPU gradient copies with explicit async D2H
  bucket ownership;
  overlap captured-gradient D2H/CPU AdamW with remaining backward work;
  remove repeated continuous prefix replay by carrying committed cache state;
  profile suffix/backward by layer and operator path.
```

Cleanup:

The temporary output directory for this smoke run was deleted after extracting
the metrics summary, per the requirement to avoid leaving development test
artifacts in the workspace.

## 2026-06-16 Async Captured-Gradient Profile Pass 1

Implemented an async consumer for gradients captured from evicted train-window
parameters.

Behavior:

```text
autograd hook
  allocates a CPU pinned destination for the produced CUDA gradient
  enqueues non-blocking D2H copy on a capture stream
  clears the CUDA gradient tensor in-place
  queues the captured gradient state

consumer thread
  waits for the D2H event
  runs CPU AdamW on the bounded captured-gradient slot
  releases the slot for reuse
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py::test_async_captured_gradient_consumer_updates_cpu_store_with_bounded_bucket -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_schedule.py tests/test_async_pipeline.py tests/test_resource_self_check.py tests/test_resident_window.py -q
result: passed
```

Real CUDA production-session smoke:

```text
session_dir: D:\dnf-session2
dataset_limit: 2
micro_batch_size: 1
max_steps: 1
output_dir: outputs\train\client-async-captured-gradient-profile-pass1
```

Result:

```text
qwen_production_session_train=ok
loss=13.905436515808105
step_seconds=128.42495509999935
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=10995758080
cpu_update_tensors=105
cpu_update_params=5049750976
cache_replay_prefix_tokens=64
cache_train_suffix_tokens=792
cache_safe_commit_suffix_tokens=0
```

Top profile buckets:

```text
train_step.backward:                    72.213s
train_step.suffix_forward:              43.815s
continuous_cache_prepare:               19.726s
train_step.train_window_forward:         6.853s
train_step.resident_visual_optimizer:    4.576s
train_step.cleanup:                      0.524s
train_step.loss_forward:                 0.329s
train_step.captured_gradient_async_finish: 0.001s
```

Interpretation:

```text
good:
  CPU AdamW no longer appears as a long post-backward wait.

not good enough:
  total step time only improved from ~134.8s to ~128.4s.
  backward increased from ~50.2s to ~72.2s, which means the D2H copies now
  contend inside the autograd backward path instead of being a separate visible
  update bucket.

next target:
  replace per-gradient hook allocation/copy with the explicit D2H gradient
  bucket pool. Hook code should hand off ownership into bounded bucket storage;
  D2H event scheduling and CPU AdamW must be slot/layer ordered and observable
  separately from backward compute.

also still open:
  continuous cache state is not yet reducing this smoke sample because the
  batch has no safe commit suffix. The continuous-batch cache commit path must
  commit the farthest already-safe suffix inside a batch when such a suffix
  exists, instead of requiring an extra post-step full forward.
```

Cleanup:

The temporary output directory for this smoke run was deleted after extracting
the metrics summary. Python cache and pytest cache produced by the verification
runs were also deleted.

## 2026-06-16 Preallocated Captured-Gradient Bucket Pass

Implemented a bounded preallocated captured-gradient slot path.

Correction:

```text
previous async capture:
  each autograd hook allocated a new CPU pinned destination tensor

current async capture:
  startup creates gradient_bucket_layers reusable CPU slots
  each slot is max train-layer bytes
  each hook copies into a view of one reusable slot
  CPU AdamW releases the slot after consuming it
```

Sparse MoE note:

The slot is currently consumed per produced gradient tensor, not by waiting for
all tensors in a layer. This avoids deadlock with sparse MoE experts whose
unused expert parameters may not produce gradients for a given batch. The memory
capacity is still bounded by:

```text
gradient_bucket_layers * max_single_layer_gradient_bytes
```

Failed conservative attempt:

```text
change: allocate captured-gradient buckets with at least fp32 bytes per param
result: CUDA OOM during pinned slot allocation
reason: 4 gradient buckets doubled the intended bf16 bucket budget
fix: use the current CPU master parameter dtype for bucket sizing; if a future
     path produces a larger gradient dtype, fail explicitly at slot view time
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py::test_async_captured_gradient_consumer_updates_cpu_store_with_bounded_bucket tests/test_qwen_window_training_probe.py::test_checkpointed_train_chunks_capture_gradients_while_evicting_backward_layers -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_schedule.py tests/test_async_pipeline.py tests/test_resource_self_check.py tests/test_resident_window.py -q
result: passed
```

Real CUDA production-session smoke:

```text
session_dir: D:\dnf-session2
dataset_limit: 2
micro_batch_size: 1
max_steps: 1
output_dir: outputs\train\client-prealloc-gradient-bucket-profile-pass2
```

Result:

```text
qwen_production_session_train=ok
loss=13.11892318725586
step_seconds=112.00564499999746
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=10995758080
cpu_update_tensors=105
cpu_update_params=5049750976
cache_replay_prefix_tokens=64
cache_train_suffix_tokens=792
cache_safe_commit_suffix_tokens=0
```

Top profile buckets:

```text
train_step.backward:                    63.973s
train_step.suffix_forward:              25.457s
continuous_cache_prepare:               19.815s
train_step.train_window_forward:        15.935s
train_step.resident_visual_optimizer:    4.935s
train_step.cleanup:                      0.544s
train_step.loss_forward:                 0.322s
train_step.captured_gradient_async_finish: 0.001s
```

Interpretation:

```text
improved:
  total step time improved from ~128.4s to ~112.0s.
  hook-level pinned allocation OOM risk was removed.
  CUDA peak stayed near ~11.0GB.

not good enough:
  the run is still far above the 10s-20s target.
  the current coarse profile cannot distinguish layer materialize/H2D wait,
  layer compute, checkpoint recompute, D2H enqueue, and CPU AdamW contention.

next target:
  add debug-only per-layer/per-transfer timing under GUIPILOT_TRAIN_PROFILE.
  Do not emit this in normal production logs. Use it to determine whether the
  remaining 112s is dominated by H2D staging/direct copy, Qwen layer compute,
  checkpoint recompute, D2H stream contention, or CPU AdamW worker throughput.
```

Cleanup:

The temporary output directory for the failed conservative pass and the
successful pass2 smoke run were deleted after extracting the relevant result.
Python cache and pytest cache produced during the verification runs were also
deleted.

## 2026-06-16 Layer-Level Debug Profile Pass

Implemented debug-only layer timing under `GUIPILOT_TRAIN_PROFILE=1`.

Profile scopes:

```text
layers.cache_replay.nograd.*
train_step.layers.prefix.*
train_step.layers.train.*
train_step.layers.suffix.*

sub-stages:
  materialize
  prefetch
  prefetch_enqueue
  cache_snapshot
  compute
  cache_restore
  evict
```

This profile is intentionally not for normal production logs. It adds extra
CUDA synchronization points and is only used during development optimization.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_schedule.py tests/test_async_pipeline.py tests/test_resource_self_check.py tests/test_resident_window.py -q
result: passed
```

Real CUDA debug-profile smoke:

```text
session_dir: D:\dnf-session2
dataset_limit: 2
micro_batch_size: 1
max_steps: 1
output_dir: outputs\train\client-layer-profile-pass1
```

Result:

```text
qwen_production_session_train=ok
loss=14.272780418395996
step_seconds=123.97390140000061
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=10995758080
```

Top profile buckets:

```text
train_step.backward:                      70.881s
train_step.suffix_forward:                39.233s
train_step.layers.suffix.grad.compute:    31.791s
continuous_cache_prepare:                 20.147s
layers.cache_replay.nograd.compute:       11.542s
train_step.train_window_forward:           7.517s
layers.cache_replay.nograd.evict:          6.537s
train_step.layers.train.grad.compute:      6.229s
train_step.layers.suffix.grad.evict:       6.173s
train_step.resident_visual_optimizer:      4.860s
layers.cache_replay.nograd.materialize:    1.352s
train_step.layers.suffix.grad.materialize: 1.241s
train_step.layers.train.grad.evict:        1.003s
```

Interpretation:

```text
important finding:
  H2D/materialize is not the dominant bottleneck in the current smoke.
  materialize for cache replay and suffix is around 1s each, while layer compute
  and checkpoint recompute dominate the step.

major bottlenecks now:
  Qwen suffix compute / backward recompute
  continuous cache replay compute
  evict synchronization / empty_cache behavior

next targets:
  1. make continuous cache state actually carry across samples/steps so prefix
     replay is not repeated when a safe commit exists;
  2. reduce checkpoint recompute and suffix compute cost, likely by validating
     operator paths for linear attention/full attention and by increasing useful
     continuous batch throughput;
  3. remove avoidable per-layer `torch.cuda.empty_cache()` / synchronize from
     the hot evict path when slot ownership already guarantees reuse.
```

Cleanup:

The temporary output directory for this debug-profile smoke run was deleted
after extracting the metrics summary. Python cache and pytest cache produced by
the verification run were also deleted.

## 2026-06-16 Resident Evict Hot-Path Correction

Implemented a resident evict hot-path correction.

Previous behavior:

```text
per layer evict:
  replace materialized parameters with meta tensors
  torch.cuda.synchronize(device)
  release transfer slot
  gc.collect()
  torch.cuda.empty_cache()
  torch.cuda.synchronize(device)
```

Corrected behavior:

```text
per layer evict:
  replace materialized parameters with meta tensors
  synchronize the current CUDA stream before releasing the reusable slot
  release transfer slot

step cleanup:
  owns gc.collect(), torch.cuda.empty_cache(), and final synchronization
```

Reason:

The layer slot cannot be reused until the current compute stream no longer uses
its storage. A current-stream synchronization is still required until slot reuse
is guarded by CUDA events, but per-layer `empty_cache()` and full cleanup are
not part of the hot path.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_resident_window.py tests/test_async_pipeline.py tests/test_qwen_window_training_probe.py -q
result: passed
```

Real CUDA debug-profile smoke:

```text
session_dir: D:\dnf-session2
dataset_limit: 2
micro_batch_size: 1
max_steps: 1
output_dir: outputs\train\client-layer-profile-evict-pass1
```

Result:

```text
qwen_production_session_train=ok
loss=14.019810676574707
step_seconds=128.79112990000067
seq_len=792
batch_size=1
cuda_peak_allocated_bytes=10995688448
```

Key comparison against the previous layer debug profile:

```text
layers.cache_replay.nograd.evict:
  before: 6.537s
  after:  0.103s

train_step.layers.suffix.grad.evict:
  before: 6.173s
  after:  0.149s

train_step.layers.train.grad.evict:
  before: 1.003s
  after:  0.019s
```

Interpretation:

```text
fixed:
  per-layer evict no longer spends seconds in cache clearing and global cleanup.

not fixed:
  total debug-profile step time did not improve because Qwen compute/backward
  varied upward in this pass. The remaining dominant costs are:
    train_step.backward:                   ~74.9s
    train_step.layers.suffix.grad.compute: ~39.7s
    continuous_cache_prepare:              ~13.4s
    layers.cache_replay.nograd.compute:    ~11.2s

next priority:
  continuous cache commit and continuous batch throughput. Repeated prefix
  replay and single-sample training are now more important than H2D or evict.
```

Cleanup:

The temporary output directory for this debug-profile smoke run was deleted
after extracting the metrics summary. Python cache and pytest cache were also
deleted.

## 2026-06-16 Micro-Batch 2 Continuous Batch Smoke

Ran a real CUDA production-session smoke with `micro_batch_size=2`.

Important result:

```text
qwen_production_session_train=ok
loss=15.235002517700195
step_seconds=191.92359450000004
batch_size=2
seq_len=824
cuda_peak_allocated_bytes=17958500352
cache_safe_commit_sample_index=1
cache_safe_commit_total_tokens=64
cache_safe_commit_suffix_tokens=32
cache_safe_commit_history_slots=1
cache_safe_commit_suffix_history_slots=1
```

Top profile buckets:

```text
train_step.backward:                       122.130s
train_step.suffix_forward:                  47.266s
train_step.layers.suffix.grad.compute:      45.765s
train_step.train_window_forward:            14.433s
continuous_cache_prepare:                   14.295s
train_step.layers.train.grad.compute:       14.114s
layers.cache_replay.nograd.compute:         12.784s
train_step.resident_visual_optimizer:        4.814s
```

Interpretation:

```text
confirmed:
  existing micro-batch continuous batch path can run on CUDA.
  throughput improves by sample count, but absolute step time is still too high.
  batch-level safe commit metadata is present for the farther sample.

not implemented yet:
  safe commit is currently only reported in metrics.
  The trainer does not yet update a persistent base KV state from this boundary.

important constraint:
  full-attention KV can commit a prefix of a sample working block table by using
  the committed context token count.
  linear-attention state cannot be committed from the final suffix state if the
  suffix continued past the safe boundary, because the recurrent state would
  include unsafe current-sample tokens.

required next implementation:
  split suffix execution at the farthest safe commit boundary, snapshot/commit
  the cache state at that boundary, then continue the rest of the suffix for the
  supervised loss. This avoids the extra post-step full forward while preserving
  correct linear-attention state semantics.
```

Cleanup:

Because this run completed one epoch, it exported a full test production model:

```text
outputs\train\client-microbatch2-profile-pass1\production-000001
```

The output directory was about 73.4GB and was deleted immediately after
extracting the metrics summary, per the requirement to clean development test
models and data.

## 2026-06-16 Per-Layer And Two-Step Warm Profile

Added optional per-layer debug timing.

Configuration:

```text
GUIPILOT_TRAIN_PROFILE=1
  enables normal coarse stage timing

GUIPILOT_TRAIN_LAYER_PROFILE=1
  additionally enables per-layer mask/forward timing
```

Per-layer profile is intentionally separate because it adds many CUDA
synchronization points and produces large metrics records.

Per-layer one-step result:

```text
step_seconds=103.70322400000077
seq_len=792
cuda_peak_allocated_bytes=10995688448
```

Top per-layer forward timings:

```text
layers.cache_replay.nograd.layer_0.linear_attention.forward: 14.393s
train_step.layers.train.grad.layer_0.linear_attention.forward: 6.193s
train_step.layers.train.grad.layer_3.full_attention.forward:   5.724s
train_step.layers.train.grad.layer_1.linear_attention.forward: 4.516s
```

Finding:

```text
there is obvious first-use / kernel initialization / JIT-like cost.
cache replay layer 0 took 14.4s while most following replay layers took about
5ms in the same run.
```

However, a two-step warm run without per-layer timing showed that first-use cost
is not the whole issue.

Two-step normal profile:

```text
dataset_limit=3
max_steps=2
micro_batch_size=1
```

Results:

```text
step 1:
  loss=13.334798812866211
  step_seconds=132.74711399999796
  cache_prepare=16.264s
  suffix_forward=42.536s
  backward=76.111s
  train_window_forward=7.580s

step 2:
  loss=15.839581489562988
  step_seconds=131.91639889999715
  cache_prepare=13.167s
  suffix_forward=44.495s
  backward=75.143s
  train_window_forward=2.421s
```

Interpretation:

```text
confirmed:
  part of step 1 is first-use overhead.
  train-window forward improves after warmup.

still dominant:
  suffix forward and backward remain around 44s and 75s.

key reason:
  even though suffix layers are not the train window, they must participate in
  backward so gradients can reach the train window hidden states.
  The current implementation checkpoints suffix layers, so backward recomputes
  the large suffix stack.

next validation:
  disable checkpointing for non-trainable suffix layers when memory allows.
  The current smoke peaks at only about 10.25GB, so there is room to keep suffix
  activations for this scenario and avoid recomputing 34 suffix layers.
```

Cleanup:

Temporary output directories for the per-layer and two-step warm profile runs
were deleted after extracting metrics. Python cache and pytest cache were also
deleted.

## 2026-06-16 Operator Path Fail-Fast And MoE Timing Split

User concern:

```text
The 100s-level step time is more likely caused by required fast operators not
being used correctly, causing a silent fallback to slow operators.
Operator usage must be checked carefully during performance diagnosis.
```

Code changes made for this requirement:

```text
guipilot.training.operators.require_training_operator_stack:
  now also checks PyTorch grouped_mm availability for Qwen MoE.

guipilot.training.operators.require_qwen_model_operator_paths:
  new model-level fail-fast check.
  It verifies:
    Qwen full_attention resolves to flash_attention_2 / flash_attention_forward.
    Qwen linear_attention layers bind causal_conv1d and FLA functions, not torch fallback functions.
    Qwen linear_attention norm is FusedRMSNormGated.
    Qwen MoE config uses experts_implementation='grouped_mm'.

probe_qwen_train_loop_smoke / production-session-train CUDA path:
  calls the strict operator stack check before training.
  calls the instantiated Qwen model operator-path check after meta model build.

GUIPILOT_TRAIN_LAYER_PROFILE=1:
  per-layer debug profile now splits decoder layer forward into:
    input_norm
    token_mixer
    residual_after_mixer
    post_norm
    mlp
    residual_after_mlp
```

Strict rule:

```text
Production CUDA training must fail loudly if a required fast operator path is
missing or resolves to a known fallback. It must not silently continue on eager,
slow, or semantically different paths.
```

Actual operator introspection on the current Windows CUDA environment:

```text
torch=2.11.0+cu130
torch_cuda=13.0
gpu=NVIDIA GeForce RTX 5090
flash_attn=2.8.4+winfull
flash_attn_2_cuda=present
flash_linear_attention=0.3.1
causal_conv1d=1.6.2.post1+win120
liger_kernel=0.8.0
triton-windows=3.7.0.post26
grouped_mm_available=True

Qwen class:
  transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeForConditionalGeneration

text config:
  _attn_implementation=flash_attention_2
  _experts_implementation=grouped_mm

full attention interface:
  transformers.integrations.flash_attention.flash_attention_forward

linear_attention layers:
  causal_conv1d_fn -> causal_conv1d.causal_conv1d_interface.causal_conv1d_fn
  causal_conv1d_update -> causal_conv1d.causal_conv1d_interface.causal_conv1d_update
  chunk_gated_delta_rule -> fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule
  recurrent_gated_delta_rule -> fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule
  norm -> fla.modules.fused_norm_gate.FusedRMSNormGated

MoE experts:
  experts_implementation resolves to grouped_mm.
```

Interpretation:

```text
The current slowdown is not explained by flash-attn / FLA / causal-conv1d /
Liger fused loss being absent.

The user's fallback concern was valid and is now protected by code, but the
current measured bottleneck points elsewhere.
```

Suffix no-checkpoint validation:

```text
step_seconds=116.30864
seq_len=792
cuda_peak_allocated_bytes=10995688448

continuous_cache_prepare=14.093s
train_window_forward=11.892s
suffix_forward=33.828s
backward=63.812s
resident_visual_optimizer=4.912s
```

Finding:

```text
Disabling checkpoint recompute for suffix layers helps versus the worst runs,
but it does not bring step time into the expected 10s-20s range.
The dominant cost remains forward/backward compute, not H2D materialization.
```

Layer substage profile with operator-path checks enabled:

```text
step_seconds=139.770435

Important: this run enables per-layer substage CUDA synchronization, so the
absolute step time includes debug overhead and must not be treated as production
throughput.
```

Coarse buckets:

```text
continuous_cache_prepare:       14.121s
train_step.train_window_forward: 6.273s
train_step.suffix_forward:      43.023s
train_step.backward:            83.038s
train_step.loss_forward:         1.275s
resident_visual_optimizer:       4.987s
```

Substage aggregation:

```text
train window forward, layers 0-5:
  total layer forward: 5.944s
  token_mixer:         4.723s
  mlp:                 1.161s

suffix forward, layers 6-39:
  total layer forward: 41.542s
  token_mixer:          2.617s
  mlp:                 38.520s

cache replay, layers 0-39:
  total layer forward: 11.833s
  token_mixer:         11.533s
  mlp:                  0.250s
```

Top substage spikes:

```text
train_step.layers.suffix.grad.layer_9.linear_attention.forward: 12.189s
train_step.layers.suffix.grad.layer_9.linear_attention.mlp:     11.042s
layers.cache_replay.nograd.layer_0.linear_attention.forward:    11.531s
layers.cache_replay.nograd.layer_0.linear_attention.token_mixer:11.434s
train_step.layers.suffix.grad.layer_12.linear_attention.mlp:     5.631s
train_step.layers.suffix.grad.layer_39.full_attention.mlp:       5.241s
train_step.layers.train.grad.layer_0.linear_attention.token_mixer:4.563s
```

Current performance conclusion:

```text
Attention operator fallback is not the main measured bottleneck.

For suffix forward, MoE/MLP dominates:
  38.5s MLP/MoE vs 2.6s token_mixer.

For cache replay, first-use linear attention/token_mixer initialization is still
visible, especially layer 0.

Backward remains the largest bucket and is not yet split by submodule. Given the
forward split, the next likely target is MoE/MLP backward and grouped_mm backward
behavior, plus first-use kernel warmup.
```

Required next direction:

```text
1. Keep fail-fast operator checks in the production training path.
2. Add focused debug profiling for MoE grouped_mm forward/backward, without
   enabling it in production logs.
3. Evaluate whether current Transformers grouped_mm is sufficient on Windows
   for training, or whether a dedicated fused MoE/CUTLASS/Triton path is needed.
4. Add startup warmup for required kernels if first-use spikes continue to
   distort early training steps.
5. Continue to delete all development training output and test model artifacts
   immediately after metrics extraction.
```
## 2026-06-16 Operator Bottleneck Recheck And Cache-Aware Backward Requirement

User requirement:

```text
RTX 5090 cannot spend tens or hundreds of seconds on a short-prefill 32B-class
Qwen3.6/Qwen3.5-MoE step. CFIE can prefill a larger 122B-class model in seconds
excluding H2D, so the training path must prove where the blockage is and remove
slow/fallback routes.
```

Focused CUDA microbenchmarks were run on the installed stack:

```text
torch=2.11.0+cu130
cuda=13.0
device=NVIDIA GeForce RTX 5090
Qwen text config:
  hidden_size=2048
  moe_intermediate_size=512
  num_experts=256
  num_experts_per_tok=8
  layers=40
  layer_types=30 linear_attention + 10 full_attention
```

Key result: HuggingFace Qwen3.5-MoE `grouped_mm` itself is not the source of
the tens-of-seconds forward time.

```text
Qwen3_5MoeExperts, grouped_mm, 792 tokens:
  weight_grad=False forward:          ~7.2 ms
  weight_grad=False forward+backward: ~15.6 ms
  weight_grad=True  forward+backward: ~24.2 ms

Qwen3_5MoeExperts, eager fallback, 128 tokens:
  forward:          ~83.7 ms
  forward+backward: ~129.8 ms
```

Full decoder layer microbench also shows the raw layer compute is milliseconds:

```text
linear_attention decoder layer, 792 tokens, no cache, no CPU save:
  forward+backward: ~7.8 ms

full_attention decoder layer, 792 tokens, no cache, no CPU save:
  forward+backward: ~7.0 ms
```

The pathological multiplier is `torch.autograd.graph.save_on_cpu(...)` around
grad-enabled layer execution:

```text
single Qwen3.5-MoE decoder layer, 792 tokens:
  no save_on_cpu:                 ~7-8 ms
  save_on_cpu(pin_memory=False):  ~296-400 ms
  save_on_cpu(pin_memory=True):   ~80-110 ms
```

Interpretation:

```text
The current production suffix path with continuous cache cannot be treated as
"slow Qwen compute". It is primarily an autograd storage/offload strategy
problem. The training code makes layer weights/activations participate in CPU
roundtrips so evicted GPU layer slots can be reused before backward.
```

Attempted checkpoint change:

```text
- Removing save_on_cpu from checkpoint recompute requires the checkpoint
  segment size to be no larger than gpu_resident_chunk_layers; otherwise a
  reused GPU parameter slot overwrites tensors that autograd still references.
- The code now clamps checkpoint segmenting to
  min(checkpoint_recompute_layers, gpu_resident_chunk_layers) for the
  checkpoint path.
- Direct PyTorch checkpoint over QwenContinuousCacheAdapter remains unsafe:
  full/linear cache mutation can trigger version-mismatch or saved-tensor
  reuse errors during checkpoint backward.
- Therefore production suffix is kept on the existing no-checkpoint path until
  a cache-aware custom backward/recompute path lands.
```

Production requirement after this finding:

```text
Do not solve performance by accepting save_on_cpu as a normal production route.
The next major implementation must add a cache-aware, layerwise custom
forward/backward scheduler:

1. Forward may evict/reuse GPU layer slots after recording only bounded metadata.
2. Backward re-materializes each needed layer through the same H2D ring.
3. Qwen full-attention current K/V must not be committed into mutable working
   cache in a way that creates autograd graph aliasing across checkpoint passes.
4. Linear-attention conv/recurrent cache updates must be replay-safe and must
   not require saving whole layer weights to CPU.
5. If a required fast operator path is unavailable, raise immediately; do not
   fallback to eager/slow behavior.
```

Verification in this pass:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_operators.py tests/test_training_schedule.py -q
result: passed

Temporary CUDA smoke output:
  outputs\train\perf-checkpoint-fix
result:
  deleted after failed checkpoint experiments; no test model artifact retained.
```

## 2026-06-16 Read-Only Training Cache Checkpoint Fix

Implemented a cache-safe training wrapper for grad-enabled Qwen layer execution.

Reason:

```text
The continuous-cache adapter is needed to read the committed prefix state, but
the current train/suffix forward does not need to commit the current working
state after the step. Direct writes of current full-attention K/V or
linear-attention recurrent/conv states into the mutable working cache made
PyTorch checkpoint unsafe.
```

Implementation:

```text
_ReadOnlyQwenTrainingCache
_ReadOnlyQwenTrainingCacheLayer

full_attention:
  returns base prefix K/V + current K/V directly
  does not write current K/V into working cache

linear_attention:
  exposes base conv/recurrent states
  ignores current state updates during train/suffix recompute

checkpoint_safe=True:
  allows train/suffix checkpoint with continuous cache
```

The checkpoint path also clamps actual checkpoint segment size:

```text
effective_checkpoint_segment_layers =
  min(checkpoint_recompute_layers, gpu_resident_chunk_layers)
```

This prevents one GPU layer slot from being reused inside a single checkpoint
graph before autograd has consumed the previous layer's saved tensors.

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_operators.py tests/test_training_schedule.py -q
result: passed
```

CUDA production smoke:

```text
command:
  production-session-train
  session-dir D:\dnf-session2
  dataset-limit=1
  max-steps=1
  train_layer_window_size=1
  gpu_resident_chunk_layers=1
  checkpoint_recompute_layers=4
  continuous_cache_block_size_tokens=128
  GUIPILOT_TRAIN_PROFILE=1

result:
  qwen_production_session_train=ok
  loss=17.22174644470215
  step_seconds=20.64169640000182
  seq_len=788
  cuda_peak_allocated_bytes=10026845184
```

Important timing comparison against the previous two-step warm run:

```text
before:
  suffix_forward: ~42-44s
  backward:       ~75-76s
  step:           ~132s

after:
  suffix_forward: 1.819s
  backward:       11.373s
  step:           20.642s
```

Remaining bottlenecks:

```text
continuous_cache_prepare: 13.134s
train_window_forward:     5.072s
backward:                11.373s
```

The step now proves that the catastrophic tens-of-seconds suffix forward was
not raw Qwen/MoE compute. Remaining work should focus on:

```text
1. Cache replay / continuous_cache_prepare: avoid replaying prefix through all
   layers when an already committed base_state exists.
2. First-use/warmup timing: separate one-time kernel/library initialization from
   steady-state per-step compute.
3. Backward H2D/recompute overlap: reduce the remaining 11s backward path by
   overlapping layer H2D, recompute, VJP, gradient D2H, and CPU Adam.
4. Production smoke should avoid exporting a full model when the goal is timing;
   the full export dominated wall-clock outside step timing and was deleted.
```

Temporary output:

```text
outputs\train\perf-checkpoint-fix
deleted after reading metrics; no test model artifact retained.
```

## 2026-06-16 Two-Step Warm Timing After Read-Only Cache

Ran a two-step CUDA smoke without completing an epoch, so no full model artifact
was exported:

```text
production-session-train
session-dir D:\dnf-session2
dataset-limit=3
max-steps=2
train_layer_window_size=1
train_layer_window_steps=2
gpu_resident_chunk_layers=1
checkpoint_recompute_layers=4
continuous_cache_block_size_tokens=128
GUIPILOT_TRAIN_PROFILE=1
```

Timing:

```text
step 1:
  loss=14.218017578125
  step_seconds=20.542916699996567
  continuous_cache_prepare=14.753s
  cache_replay_compute=12.524s
  train_window_forward=4.713s
  suffix_forward=1.836s
  backward=11.640s
  peak_vram=9.322GiB

step 2:
  loss=NaN
  step_seconds=6.873310200004198
  continuous_cache_prepare=6.798s
  cache_replay_compute=5.039s
  train_window_forward=0.045s
  suffix_forward=1.631s
  backward=3.778s
  peak_vram=9.332GiB
```

Interpretation:

```text
The catastrophic 100s+ step is removed. Warm steady-state compute is now in the
single-digit seconds range, but this still needs improvement.

Remaining performance target:
  continuous_cache_prepare/cache_replay_compute is now the largest visible
  bottleneck. It replays a short prefix through all 40 layers to rebuild cache
  instead of reusing an already committed base_state.

Correctness risk:
  step 2 produced NaN loss. This must be treated as a blocker before long
  training. Likely areas to inspect:
    - CPU Adam update magnitude / bf16 master update path
    - train-window gradient scale
    - malformed sample labels or all-invalid target slice
    - read-only training cache mismatch with mutable-cache forward semantics
```

Implemented immediate guard:

```text
If Qwen training loss is not finite, training raises RuntimeError immediately.
NaN/Inf loss must not be reported as a successful training step.
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_training_operators.py tests/test_training_schedule.py -q
result: passed
```

Temporary output:

```text
outputs\train\perf-warm2
deleted after reading metrics; no model artifact retained.
```

## 2026-06-16 Delta-Merged Continuous Cache Training

Clarified training semantics:

```text
Given an existing base_state(A), the next step must train one continuous suffix:

  B(delta history) + C(current observation + current intention/action)

not:

  no_grad replay B first, then train C separately.

B is part of the model forward for this training step, but all B labels remain
IGNORE_INDEX / -100, so B contributes context and cache semantics without direct
loss.
```

Implementation:

```text
_QwenReusableContinuousPrefixState
  stores committed base_state(A), prefix token ids, and prefix history metadata.

_prepare_qwen_session_continuous_cache_training_batch
  when current prefix starts with reusable A:
    builds a merged train batch from current_prefix[len(A):] + current suffix
    sets delta labels to -100 by preserving the original label mask
    builds the Qwen cache adapter from base_state(A)
    does not no_grad replay the full prefix

metrics:
  continuous_cache_prefix_reused
  cache_delta_tokens
```

Strict correctness guard:

```text
If cached prefix tokens or prefix history metadata do not match the current
prefix, the reusable state is rejected and the code falls back to the existing
full-prefix replay path.
```

Working KV lifecycle:

```text
Suffix/private working full-attention KV blocks are released after the training
step. Committed base KV blocks are not released.
```

NaN gradient root-cause guard:

```text
CPU Adam now rejects non-finite gradients before applying updates.
This caught the previous step-2 NaN source as a step-1 non-finite gradient:

  qwen.model.language_model.layers.0.input_layernorm.weight
```

Fix for the NaN path:

```text
Read-only training cache now uses a dedicated Qwen linear-attention forward path.
For Qwen3.5-MoE gated-delta linear attention:
  base conv/recurrent states are used as initial state
  output_final_state=False
  cache update is not requested

This avoids invoking the decode/cache-update final-state path during training
recompute, while still using FLA / causal_conv1d production kernels.
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_qwen_window_training_probe.py tests/test_cpu_adamw.py tests/test_training_operators.py tests/test_training_schedule.py -q
result: passed
```

CUDA production 2-step smoke:

```text
session-dir: D:\dnf-session2
dataset-limit=3
max-steps=2
train_layer_window_size=1
gpu_resident_chunk_layers=1
checkpoint_recompute_layers=4
continuous_cache_block_size_tokens=128
learning_rate=1e-12
GUIPILOT_TRAIN_PROFILE=1
```

Result:

```text
qwen_production_session_train=ok
losses=[13.952556610107422, 17.0178165435791]
no non-finite loss
no non-finite gradient
no full model artifact exported
```

Step profile:

```text
step 1:
  prefix_reused=false
  cache_delta_tokens=64
  continuous_cache_prepare=13.532s
  cache_replay_compute=11.273s
  train_window_forward=3.887s
  suffix_forward=2.059s
  backward=24.265s
  step_seconds=32.423s
  peak_vram=10.009GB

step 2:
  prefix_reused=true
  cache_base_seq_len=64
  cache_replay_prefix_tokens=102
  cache_delta_tokens=38
  train_seq_len=824
  continuous_cache_prepare=0.000871s
  train_window_forward=0.212s
  suffix_forward=1.793s
  backward=5.245s
  step_seconds=8.988s
  peak_vram=11.712GB
```

Interpretation:

```text
The repeated full-prefix replay bottleneck is removed for the next sequential
step when a reusable base_state exists. Delta history is now included in the
same grad-enabled training forward as the current supervised prediction, with
loss masked out on the delta positions.

Remaining work:
  committed base_state advancement after a reused-prefix step still needs a
  cache-boundary design that can obtain the linear-attention recurrent state at
  the safe delta boundary without committing current Qwen-native/supervised
  tokens. Until that lands, reuse is conservative and anchored at the latest
  full-prefix committed state.
```

Cleanup:

```text
outputs\train\perf-delta-merged
outputs\train\perf-delta-merged.stdout.log
outputs\train\perf-delta-merged.stderr.log
deleted after metrics extraction.
```

## 2026-06-16 Delta-Merged Safe Commit And Async D2H Fix

Clarified and implemented the continuous-cache training semantics:

```text
Given a reusable base_state A and the current sample prefix A+B:

  training input = B(delta history) + C(current observation + current intention/action)

B and C are processed by the same grad-enabled forward/backward. B is not
preprocessed as a separate prefix replay. B labels stay -100, so B enters the
model context and cache semantics but does not directly contribute loss.
Only the safe B boundary may be committed back into reusable base_state.
Current Qwen-native observation tokens and supervised intention/action tokens
must not be committed.
```

Implementation notes:

```text
- Reused-prefix batches now build one delta-merged training batch.
- Safe commit captures full-attention KV for the delta boundary in the working
  KV table and captures linear-attention conv/recurrent state at the same
  boundary.
- After a successful optimizer step, only the safe delta boundary is committed
  into the reusable prefix state.
- Uncommitted working KV blocks are released; committed delta blocks are kept.
- Initial detached replay now reserves KV pool capacity for both current suffix
  working blocks and the configured maximum committed context, so future safe
  commits cannot exhaust the suffix work area.
```

Fixed an async gradient D2H race:

```text
Bug:
  The gradient hook copied CUDA gradients into pinned CPU buckets on a D2H
  stream, then immediately zeroed the source gradient on the current stream.
  The D2H stream waited for the current stream, but the current stream did not
  wait for the D2H copy before zeroing. CPU Adam could then observe corrupted
  or non-finite bucket data.

Fix:
  The D2H stream now waits for the source stream before copy, records a copy
  event, and the source stream waits for that event before gradient.zero_().
  CPU Adam still waits on the D2H ready event before reading the pinned bucket.
```

Verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_continuous_batch.py tests/test_qwen_window_training_probe.py tests/test_cpu_adamw.py tests/test_training_operators.py tests/test_training_schedule.py -q
result: passed
```

CUDA production 3-step smoke:

```text
session-dir: D:\dnf-session2
dataset-limit=4
max-steps=3
train_layer_window_size=1
gpu_resident_chunk_layers=1
checkpoint_recompute_layers=4
continuous_cache_block_size_tokens=128
learning_rate=1e-12
GUIPILOT_TRAIN_PROFILE=1
```

Result:

```text
qwen_production_session_train=ok
losses=[14.164833068847656, 16.32271957397461, 16.646610260009766]
no non-finite loss
no non-finite gradient
no full model artifact exported
```

Step profile:

```text
step 1:
  prefix_replayed=true
  prefix_reused=false
  base_seq=64
  delta_tokens=64
  safe_commit=false
  continuous_cache_prepare=13.6575s
  train_window_forward=4.6443s
  suffix_forward=1.7333s
  backward=11.7357s
  step_seconds=20.931s
  peak_vram=9.356GiB

step 2:
  prefix_replayed=false
  prefix_reused=true
  base_seq=64
  delta_tokens=38
  safe_commit=true
  committed_base=102
  kept_working_kv_blocks=1
  continuous_cache_prepare=0.0017s
  train_window_forward=0.2898s
  suffix_forward=1.9902s
  backward=8.4504s
  step_seconds=12.595s
  peak_vram=10.997GiB

step 3:
  prefix_replayed=false
  prefix_reused=true
  base_seq=102
  delta_tokens=32
  safe_commit=true
  committed_base=134
  kept_working_kv_blocks=1
  continuous_cache_prepare=0.0011s
  train_window_forward=0.2141s
  suffix_forward=1.8874s
  backward=4.5772s
  step_seconds=8.534s
  peak_vram=11.063GiB
```

Interpretation:

```text
The repeated full-prefix replay bottleneck is removed after the first committed
base_state. Safe commit advances the reusable base across sequential samples,
so later steps replay only the new delta inside the same training forward as
the supervised current prediction. continuous_cache_prepare dropped from
13.6575s on the initial replay step to about 1-2ms on reused-prefix steps.
```

## 2026-06-17 Client Production Training Integration Goal

This goal is to turn the training tab from a prototype launcher into the
production training entry point.

Confirmed scope:

```text
1. GUI starts scripts/train_gui_vla.py with qwen_mode=production-session-train.
2. GUI training uses raw session directories directly; no gui_actions.jsonl or
   pre-converted batch jsonl path is allowed.
3. production-session-train runs full epoch semantics:
   - one epoch means all selected sessions are consumed once as one continuous
     sequence;
   - --max-steps 0 means train until the requested epoch count is complete;
   - a verified full/epoch artifact is exported only at epoch boundaries;
   - Stop may terminate immediately, and unfinished current-epoch progress may
     be lost.
4. GUI exposes the production parameters users are expected to tune:
   - target_epochs
   - max_context_tokens
   - train_layer_window_size
   - train_layer_window_steps
   - gradient_bucket_layers
   - gpu_resident_chunk_layers
   - checkpoint_recompute_layers
   - continuous_cache_block_size_tokens
   - learning_rate
5. The default production resource policy is:
   - device=cuda;
   - CPU optimizer enabled by production-session-train;
   - parameter transfer slots enabled by production-session-train;
   - continuous cache enabled by production-session-train;
   - pinned_memory_budget_gb=0, meaning probe and use the Windows system pinned
     memory limit;
   - no manual resident_vram_limit_gb cap from the client;
   - H2D staging and GPU parameter slot ring size are driven by
     gpu_resident_chunk_layers;
   - gradient_bucket_layers controls both GPU gradient staging and pinned CPU
     D2H bucket capacity.
6. Startup self-check must happen before training and must fail loudly instead
   of silently falling back to slow or wrong paths.
7. GUI must continuously display:
   - loss curve and recent loss table;
   - epoch/session timeline;
   - current window, epoch position, cache state and latest artifact;
   - estimated CPU RAM, pinned RAM, VRAM and KV-cache footprint from startup
     self-check;
   - recent process output and nonzero exit codes.
8. Stop must terminate the whole training process tree on Windows, not only the
   parent process.
9. Test runs must clean temporary output artifacts unless a final verified model
   artifact is intentionally kept.
```

Acceptance target for this goal:

```text
- unit tests cover GUI command construction, process-tree stop handling,
  resource-summary parsing and production CLI wiring;
- client can run production-session-inspect and production-session-train from
  the training tab;
- metrics JSONL drives the GUI loss curve/timeline/memory panes during training;
- startup output shows resolved pinned memory, static CPU/VRAM estimates, KV
  cache allocation and stress-probe status;
- production training defaults are usable on the current machine and are meant
  to saturate pinned memory / H2D-D2H transfer / CUDA compute within the already
  confirmed safety constraints.
```

Implementation pass:

```text
- GUI command construction now explicitly passes:
  --device cuda
  --pinned-memory-budget-gb 0
  --resident-vram-limit-gb 0
  --micro-batch-size <GUI value>
  --max-steps 0 for production-session-train only
- GUI exposes Micro batch in the training parameter rail.
- GUI Stop and window close now terminate the Windows process tree by using
  taskkill /PID <pid> /T /F.
- GUI loss/timeline/memory panes now poll metrics JSONL while training is
  running, so they refresh even if the subprocess is quiet.
- GUI status panel is split into:
  training/cache/artifact summary from metrics;
  recent subprocess stdout/stderr output.
- Training CLI now supports optional startup timing under
  GUIPILOT_TRAIN_PROFILE=1:
  startup.load_parameter_store
  startup.resource_self_check
  startup.pin_host_params
  startup.build_dataset_cycler
  train_loop.total
  startup_and_train.total
```

Unit verification:

```text
.\.venv\Scripts\python.exe -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py tests/test_resource_self_check.py -q
result: passed

.\.venv\Scripts\python.exe -m pytest tests/test_training_cli.py tests/test_gui_recorder_app.py -q
result: passed
```

Production inspect verification:

```text
session-dir: D:\dnf-session2
qwen_mode: production-session-inspect
max_context_tokens: 2048
micro_batch_size: 1

qwen_production_session_inspect=ok
qwen_production_session_count=1
qwen_production_turn_count=15276
qwen_production_included_turn_count=15113
qwen_production_excluded_turn_count=163
qwen_production_sample_count=15276
first_batch_input_shape=(1, 873)
first_batch_supervised_tokens=15
first_batch_pixel_values_shape=(3024, 1536)
first_batch_mm_image_tokens=756
```

Production 2-step CUDA smoke:

```text
session-dir: D:\dnf-session2
dataset-limit=3
max-steps=2
target_epochs=1
max_context_tokens=2048
train_layer_window_size=1
gpu_resident_chunk_layers=1
checkpoint_recompute_layers=4
micro_batch_size=1
learning_rate=1e-12
GUIPILOT_TRAIN_PROFILE=1

qwen_production_session_train=ok
losses_by_window=[[13.431055068969727], [16.887842178344727]]
saved_artifacts=[]
```

Startup/resource output from the same smoke:

```text
pinned_memory_budget_resolved=mode:auto_system_limit,bytes:81856561152,gib:76.235
cpu_ram_estimated=host_params:66.965GiB,adam_mv:6.279GiB,gradient_buckets:6.279GiB,scratch_metadata:0.500GiB,total:81.592GiB
pinned_ram_allocated=h2d_stage:1.570GiB,d2h_buckets:6.279GiB,metadata:0.062GiB,host_params:66.965GiB,total:74.876GiB
vram_estimated=static_reserved:3.178GiB,measured_peak_extra:0.000GiB,total_peak:3.178GiB
cache_allocation_full_kv=device:cuda,layers:10,blocks:16,block_tokens:128,bytes:0.039GiB
cache_allocation_state=linear_state:0.000GiB,qwen_linear_conv:0.002GiB,qwen_linear_recurrent:0.059GiB,total:0.099GiB,cuda_peak:0.099GiB
cache_forward_backward_stress_probe=ok
pinned_host_params_applied=bytes:71903645408,tensors:1045,skipped_bytes:0,skipped_tensors:0
```

Smoke metrics:

```text
step 1:
  step_seconds=25.6485
  continuous_cache_prepare=17.6333
  suffix_forward=1.9849
  backward=14.6759
  cuda_peak_allocated=9.356GiB

step 2:
  step_seconds=8.7969
  continuous_cache_prepare=2.4911
  suffix_forward=2.0229
  backward=4.9624
  cuda_peak_allocated=9.498GiB
```

Interpretation:

```text
The production path runs end-to-end from raw session data through resource
self-check, pinned host parameter placement, continuous cache allocation,
training, metrics JSONL and clean exit.

The 188.5s wall time for the two-step smoke is not representative of steady
per-step training time. The metrics show about 34.45s of actual train steps;
the remainder is startup cost dominated by loading the 66.965GiB host parameter
store, pinned-memory probing, and pinning 66.965GiB of host parameters. The new
startup profile lines should be used in later optimization passes to separate
startup cost from step cost.
```

Cleanup:

```text
outputs\train\production-client-verify
outputs\train\production-client-verify-smoke

Both verification directories were removed after extracting metrics. No test
model artifact was kept.
```

## 2026-06-17 Production Parameter Sweep Goal

The previous client integration smoke used conservative verification settings:

```text
train_layer_window_size=1
gpu_resident_chunk_layers=1
micro_batch_size=1
max_context_tokens=2048
```

This was useful for proving that the GUI-to-training path works, but it is not
a production performance configuration. On a 32GB GPU it only reached about
9.5GiB peak VRAM, so it underutilized the device. With
`gpu_resident_chunk_layers=1`, the H2D stage and GPU layer-parameter slot ring
are also only one layer deep, which leaves too little room for asynchronous H2D
prefetch to overlap with compute.

Confirmed tuning objective:

```text
1. Find a production configuration that uses the 32GB GPU much more fully.
   Target actual training peak VRAM: roughly 26-29GiB, leaving several GiB for
   Windows, CUDA allocator fragmentation, and temporary workspace.

2. Increase GPU utilization mainly through:
   - gpu_resident_chunk_layers
   - train_layer_window_size
   - max_context_tokens
   - micro_batch_size, only if the current continuous-batch path is stable

3. Track host RAM at the same time:
   - larger train_layer_window_size increases CPU Adam m/v state;
   - gradient_bucket_layers increases CPU/GPU gradient bucket capacity;
   - pinned_memory_budget_gb remains 0 so the program probes the Windows pinned
     memory limit;
   - the chosen default must avoid exhausting available host RAM and making the
     machine unusable.

4. Use a staged experiment:
   - resource/self-check and short CUDA training sweeps;
   - choose one practical production default;
   - write the default into the client GUI;
   - estimate a full D:\dnf-session2 epoch duration from measured steady step
     time;
   - run an approximately two-hour real training segment and evaluate whether
     loss trends downward.

5. Keep development output clean:
   - short sweeps should not export full model artifacts;
   - any temporary metrics/output directories must be deleted after results are
     recorded;
   - if a long run exports a model artifact only because an epoch completes, it
     must be intentionally reviewed before keeping it.
```

Sweep result summary:

```text
Stable candidate:
  train_layer_window_size=6
  gpu_resident_chunk_layers=5
  checkpoint_recompute_layers=5
  gradient_bucket_layers=4
  micro_batch_size=1
  max_context_tokens=32768
  pinned_memory_budget_gb=0, with a runtime pinned margin

Confirmed GUI default update:
  gpu_resident_chunk_layers: 5
  checkpoint_recompute_layers: 5
```

Important implementation fix:

```text
Auto pinned budget previously consumed nearly all probed pinned memory for
planned buffers and pinned host parameters. Larger chunk settings then failed
when runtime D2H/captured-gradient buffers needed large pinned allocations.

The CLI now reserves a runtime pinned-memory margin before building the pinned
host-parameter plan:
  margin = max(4GiB, 10% of resolved pinned budget), capped so required buffers
  are still preserved.
```

Measured sweep table:

```text
w6 c4 r4 ctx2048 mb1 auto pinned:
  CPU total: about 117.6GiB
  max peak VRAM: 16.227GiB
  warm step: 22.327s

w6 c5 r5 ctx2048 mb1 auto pinned:
  CPU total: about 119.2GiB
  max peak VRAM: 17.969GiB
  warm step: 20.371s

w6 c5 r5 ctx32768 mb1 auto pinned:
  CPU total: about 119.2GiB
  static VRAM estimate: 10.043GiB
  KV cache: 0.625GiB
  cache stress peak: 2.144GiB
  max train peak VRAM: 18.555GiB
  warm step: 22.261s

w6 c6 r6 ctx2048 mb1 pinned_budget_gb=60:
  CPU total: about 120.8GiB
  max peak VRAM: 19.724GiB
  warm step: 24.224s

w8 c4 r4 ctx2048 mb1 auto pinned:
  CPU total: about 130.2GiB
  max peak VRAM: 16.243GiB
  warm step: 29.585s
```

Rejected settings:

```text
w6 c6 r6 with auto pinned:
  failed while allocating runtime pinned captured-gradient slots.
  Cause: required pinned buffers were planned but allocated after host-parameter
  pinning, so large pinned blocks can still fail if budget is too tight.

w6 c7 r7 pinned_budget_gb=60:
  failed during backward recompute materialization:
  additional ~= 11.77GiB, free ~= 11.04GiB.

w6 c8 r8 pinned_budget_gb=60:
  failed during detached replay materialization:
  additional ~= 13.46GiB, free ~= 13.41GiB.

micro_batch_size=2:
  not selected for production default. The path reached training but failed
  safe commit with missing linear-attention boundary state. This is a separate
  continuous-batch correctness task, not a production default.
```

Interpretation:

```text
The current implementation cannot safely target 26-29GiB peak VRAM by parameter
settings alone. The stable production ceiling is currently about 18-20GiB.
Higher GPU residency reaches materialization limits during replay/backward, and
multi-sample continuous batch still needs a correctness fix before it can be
used to raise activation/KV pressure.

Therefore the production default prioritizes stable throughput:
  w6 c5 r5 ctx32768 mb1

Further VRAM utilization requires implementation work, not just parameter
tuning:
  - multi-sample continuous batch safe commit for linear-attention state;
  - earlier/preallocated pinned D2H buckets rather than late pinned allocation;
  - improved resident materialization scheduling for c7/c8.
```

Full-session estimate for D:\dnf-session2:

```text
production turns: 15276
micro_batch_size: 1
estimated epoch steps: 15276
warm step observed with selected config: about 22.3s

rough epoch estimate:
  15276 * 22.3s = about 340,655s = about 94.6 hours

This is a rough estimate because later windows and longer histories may shift
step time. It is good enough to size the next two-hour run.
```

## 2026-06-17 Production Defaults And Two-Hour Run Goal

This goal continues the production parameter sweep and turns the selected
settings into the client default, then runs a bounded real training segment.

Confirmed requirements:

```text
1. Integrate the selected stable defaults into the client:
   train_layer_window_size=6
   train_layer_window_steps=100
   gradient_bucket_layers=4
   gpu_resident_chunk_layers=5
   checkpoint_recompute_layers=5
   max_context_tokens=32768
   continuous_cache_block_size_tokens=128

2. micro_batch_size must be tested separately.
   - Batch values 2, 3, 4 and 5 should be evaluated because the current stable
     single-sample peak is only about 18GiB on a 32GB GPU.
   - A batch value can become the production default only after a CUDA
     production smoke proves safe commit and linear-attention state handling.
   - If multi-sample batch still fails, production default remains batch=1 and
     the failure is recorded as a separate implementation task.
   - No fallback to a slow/wrong path is allowed.

3. Before the long run, estimate how many steps fit in about two hours from
   measured warm-step seconds.

4. Start a bounded production training segment from the client-compatible CLI
   path.
   - Use --max-steps so the run does not complete an epoch and does not export
     a full model artifact.
   - Use metrics JSONL to evaluate whether loss trends downward.
   - Keep outputs only long enough to inspect metrics; remove test artifacts
     after recording results.
```

### 2026-06-17 Batch-2 Two-Hour Test Decision

Short CUDA sweeps after fixing continuous safe-commit capture produced the
following result:

```text
Implementation fix:
  The first prefix-replay branch now also configures safe boundary capture on
  the suffix continuous-cache adapter. Without this, batch>1 can know the safe
  boundary sample but still fail to capture the linear-attention boundary state.

Passed:
  train_layer_window_size=6
  gpu_resident_chunk_layers=3
  checkpoint_recompute_layers=3
  gradient_bucket_layers=4
  micro_batch_size=2
  max_context_tokens=32768
  continuous_cache_block_size_tokens=128

  2-step production-session CUDA smoke:
    step1: loss=15.8083, peak=20.56GiB, seconds=38.46
    step2: loss=16.0079, peak=21.25GiB, seconds=20.36
    safe_commit_applied=true on both steps

Rejected for this two-hour run:
  batch=2 with c5/r5:
    failed forward materialization, additional ~= 7.84GiB, free ~= 7.08GiB.
  batch=2 with c4/r4:
    failed backward materialization, additional ~= 6.27GiB, free ~= 6.12GiB.
  batch=3 with c3/r3:
    failed forward materialization, additional ~= 4.71GiB, free ~= 1.47GiB.
  batch=3 with c2/r2:
    failed forward materialization, additional ~= 3.14GiB, free ~= 2.99GiB.
  batch=3 with c1/r1:
    failed backward materialization, additional ~= 1.57GiB, free ~= 1.31GiB.

Decision:
  Do not continue batch=4/5 sweeps in this round. They have higher activation
  and working-set pressure than batch=3, which already fails at c1/r1.

Two-hour bounded run settings:
  micro_batch_size=2
  gpu_resident_chunk_layers=3
  checkpoint_recompute_layers=3
  train_layer_window_size=6
  train_layer_window_steps=100
  gradient_bucket_layers=4
  max_context_tokens=32768
  continuous_cache_block_size_tokens=128
  max_steps=330
  dataset_limit=800

Estimate:
  warm step ~= 20.36s, 330 steps ~= 6719s ~= 1.87h.
  With startup resource checks and first-step warmup, wall time is expected to
  land close to two hours without completing an epoch or exporting a full model.
```

Follow-up correction:

```text
The first two-hour attempt exposed another batch>1 cache bug:
  safe commit chose sample_index=1, but reusable prefix state was rebuilt from
  batch row 0. The next batch could not match the committed prefix, so
  continuous_cache_prefix_reused stayed false and every step replayed a longer
  prefix until materialization failed.

Fix:
  _make_reusable_prefix_state_at_boundary now accepts sample_index and copies
  input_ids/frame_indices/dt_buckets from the safe-commit sample row.

Validation:
  6-step CUDA smoke with batch=2, c2/r2, g4 passed.
  step1: prefix_reused=false, prefix_replayed=true
  steps2-6: prefix_reused=true, prefix_replayed=false
  warm step ~= 20.8-21.0s
  peak ~= 21.7GiB

Adjusted two-hour bounded run settings:
  micro_batch_size=2
  gpu_resident_chunk_layers=2
  checkpoint_recompute_layers=2
  train_layer_window_size=6
  train_layer_window_steps=100
  gradient_bucket_layers=4
  max_context_tokens=32768
  continuous_cache_block_size_tokens=128
  max_steps=330
  dataset_limit=800
```

Second follow-up correction:

```text
The next long-run attempt reached the first excluded training segment and
failed because the batch labels contained no supervised token after causal
shift.

Confirmed data shape:
  first 800 samples:
    include=781
    exclude=19
    ranges:
      samples 0-37: include
      samples 38-56: exclude
      samples 57-799: include

Required behavior:
  Excluded batches still enter context/cache and may safe-commit history, but
  they must not run loss/backward/optimizer.

Fix:
  _qwen_train_step_once detects all-mask labels before lm_head/loss.
  For all-mask batches it:
    - keeps forward/cache capture;
    - skips lm_head loss, backward, CPU Adam, and visual optimizer step;
    - still calls captured-gradient finish_async() so pinned gradient slots and
      the consumer thread are released;
    - writes metrics.loss_skipped=true and loss=0.0.

GUI fix:
  Training progress reads all metrics, including skipped steps.
  Loss curve and loss table filter out metrics.loss_skipped=true so exclude
  ranges do not draw misleading zero-loss points.

Validation:
  22-step CUDA smoke with batch=2, c2/r2, g4 passed.
  supervised steps: 18
  skipped steps: 4
  avg supervised step: 21.365s
  avg skipped step: 2.549s
  first supervised loss: 15.7005
  last supervised loss before exclude range: 14.5816
  max peak: 21.73GiB
```

## 2026-06-17 Max-Context Dummy Train Self-Check

```text
Problem found during two-hour launch:
  External GPU processes can occupy VRAM before training starts. If startup
  self-check only estimates or allocates partial buffers, the trainer may run
  several real steps and then OOM when context/cache pressure grows.

Confirmed requirement:
  Production training must fail at startup when the configured max context and
  current batch settings do not fit current VRAM.

Startup self-check behavior:
  1. Construct a dummy committed Qwen continuous-cache base state whose logical
     context length reaches max_context_tokens after adding the train suffix.
  2. The dummy state has no semantic meaning; KV blocks are initialized only to
     make the memory path valid.
  3. Build a dummy supervised suffix batch using the configured micro batch size
     and max_target_loss_tokens.
  4. Run one real Qwen train step through the production path:
       resident manager
       H2D layer materialization
       continuous cache read path
       forward
       fused loss
       backward/recompute
       captured gradient D2H path
  5. Use a no-op CPU optimizer sink for this self-check so gradients are
     received and copied, but CPU Adam m/v is not duplicated and real weights
     are not updated.
  6. If the dummy max-context train step OOMs or any required operator/path
     fails, raise immediately before real dataset training begins. No fallback
     to a slow or partial path is allowed.

Implementation:
  production-session-train passes:
    max_context_dummy_self_check_tokens=max_context_tokens
    max_context_dummy_self_check_suffix_tokens=max_target_loss_tokens

  The self-check currently runs before the first rotating-window segment. It
  prints:
    qwen_max_context_dummy_train_self_check=started
    qwen_max_context_dummy_train_self_check=ok

  The ok line must not report a single ambiguous "GPU peak" value. It now
  includes separate memory counters:
    cuda_peak_allocated_gib
      PyTorch active CUDA tensor allocation peak for this process.
    cuda_peak_reserved_gib
      PyTorch caching allocator reserved-memory peak for this process.
    cuda_allocated_gib / cuda_reserved_gib
      post-step PyTorch active/reserved memory.
    gpu_global_used_gib / gpu_global_free_gib
      torch.cuda.mem_get_info derived whole-device used/free memory, closer to
      nvidia-smi's global view.

  Interpretation:
    max_memory_allocated is not total process VRAM and is not whole-device VRAM.
    A real training metric such as cuda_peak_allocated_bytes ~= 24GiB means the
    real train step had roughly 24GiB of active PyTorch CUDA tensors. A lower
    dummy self-check allocated peak only describes that dummy pressure step.

Validation:
  production-session-train short startup smoke passed with:
    session_dir=D:\dnf-session2
    max_context_tokens=32768
    max_target_loss_tokens=1024
    micro_batch_size=2
    train_layer_window_size=6
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    gradient_bucket_layers=4

  Printed:
    qwen_max_context_dummy_train_self_check=started,context:32768,base:31744,suffix:1024,batch:2,window:0
    qwen_max_context_dummy_train_self_check=ok,...,loss:8.587370,cuda_peak_allocated_gib:9.292,seconds:39.736

  Note:
    This historical validation was collected before reserved/global memory
    counters were added. It proves the code path ran, but it should not be used
    as the full VRAM peak estimate.

  The following real one-step production train also passed:
    qwen_production_losses_by_window=[[16.456470489501953]]

  Temporary smoke output directory was removed after validation.

Follow-up correction:
  Training metrics now include:
    cuda_allocated_bytes
    cuda_peak_allocated_bytes
    cuda_reserved_bytes
    cuda_peak_reserved_bytes
    cuda_global_used_bytes
    cuda_global_free_bytes
    cuda_global_peak_used_bytes
    cuda_global_min_free_bytes
    cuda_global_total_bytes
    cuda_global_sample_count

  The client training memory panel now prioritizes whole-device used, reserved
  peak, reserved, allocated, allocated peak, and whole-device free so GUI memory
  display no longer conflates allocated peak with total VRAM pressure.

Second follow-up correction:
  The startup max-context train self-check now prefers the first real production
  batch suffix when available:

    full dummy committed KV base
    + first real batch suffix
    + real current Qwen native image tensors
    + real openpilot_like history tensors
    + real resident visual backward path
    + no-op CPU/visual optimizers

  It prints suffix_source:
    reference_batch
    dummy_tokens

  This avoids underestimating peak VRAM with a pure-token dummy suffix.

Whole-device peak validation while lpminer.exe was running:
  configuration:
    max_context_tokens=32768
    micro_batch_size=2
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    train_layer_window_size=6
    gradient_bucket_layers=4

  startup self-check:
    suffix_source=reference_batch
    base=31944
    suffix=824
    cuda_peak_allocated_gib=18.423
    cuda_peak_reserved_gib=19.330
    gpu_global_peak_used_gib=26.573
    gpu_global_min_free_gib=5.269
    seconds=50.793

  following real train step:
    loss=15.84455680847168
    cuda_peak_allocated_bytes=19864391680 ~= 18.50GiB
    cuda_peak_reserved_bytes=20784873472 ~= 19.36GiB
    cuda_global_peak_used_bytes=28566028288 ~= 26.61GiB
    cuda_global_min_free_bytes=5624430592 ~= 5.24GiB
    step_seconds=31.417

  Interpretation:
    c/r=2, batch=2 can pass this short run even with lpminer.exe running, but
    whole-device free memory margin is only about 5.2GiB. A longer run should
    watch cuda_global_peak_used_bytes and cuda_global_min_free_bytes for monotonic
    drift; monotonic growth at equivalent batch/context shape would indicate a
    likely leak or unreleased cache.

  Temporary validation output directory was removed after reading metrics.
```

## 2026-06-17 CUDA Reserved Cache Leak Probe And Fix

```text
User requirement:
  Training VRAM must not leak or drift monotonically upward. Long-running
  production training must not exceed the startup max-context pressure envelope
  merely because steps have accumulated. Verification must keep:
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    micro_batch_size=2
  and must run with lpminer.exe still occupying the GPU.

Bug found:
  The resident manager checked torch.cuda.mem_get_info().free before
  materializing a layer window. After step 1, PyTorch's caching allocator still
  held released memory as reserved memory. That reserved cache reduced global
  free memory even though it was reusable/releasable, so step 2 could fail before
  materializing a recompute window.

Failure evidence before fix:
  max_steps=3, c/r/batch=2, lpminer.exe running.
  step 1 wrote metrics, then step 2 failed in backward recompute:

    additional=3357894016
    free=1957105664
    active_windows=()
    prefetched_windows=()
    cuda_allocated=21476908032
    cuda_reserved=24528289792
    cuda_global_used=32233353216
    cuda_global_free=1957105664

  This proved the immediate failure was not an unevicted resident window. It was
  memory pressure from active autograd tensors plus unreleased allocator cache.

Fix:
  1. Resident-window fit checks now do a second chance cleanup:
       if required > mem_get_info.free:
         torch.cuda.empty_cache()
         synchronize
         re-read mem_get_info.free
       only then raise if still insufficient.

  2. The training loop now runs gc.collect(), torch.cuda.empty_cache(), and
     synchronize after continuous-cache working blocks are released. This
     prevents released KV/cache blocks from reducing the next step's global free
     memory.

  3. Batch peeking no longer advances sequential training data:
       _peek_cycler_batch saves/restores _cursor and _last_sample_indices.
     This fixes the bug where startup inspection/self-check consumed the first
     batch and real training started at sample 2.

  4. Startup self-check reference selection now peeks the first 8 batches and
     uses the largest continuous suffix batch as the reference pressure suffix.

Validation after fix:
  tests passed:
    tests/test_resident_window.py
    tests/test_qwen_window_training_probe.py
    tests/test_gui_recorder_app.py
    tests/test_training_cli.py
    tests/test_resource_self_check.py

  3-step CUDA run with lpminer.exe, c/r/batch=2 passed.

  8-step CUDA leak probe with lpminer.exe, c/r/batch=2 passed.
    end_used did not grow monotonically.
    reserved_end did not grow monotonically.

  32-step CUDA leak probe with lpminer.exe, c/r/batch=2 passed:
    max global peak:        29.916GiB
    step 32 global peak:    29.755GiB
    step 1 end used:        12.250GiB
    step 32 end used:       11.183GiB
    step 1 reserved_end:    9.568GiB
    step 32 reserved_end:   8.500GiB
    first supervised loss:  15.7757
    last supervised loss:   12.8180
    min supervised loss:    11.9671

  Interpretation:
    The original step-2/step-20 style OOM was reproducible as a reserved-cache
    pressure bug and is fixed for this 32-step probe. The probe does not show
    monotonic VRAM leakage under c/r/batch=2 with lpminer.exe running. Longer
    two-hour validation is still required before marking production training
    stable.
```

## 2026-06-17 Production GUI Training Checkpoint Policy Update

```text
User requirement update:
  The previous "save full artifact only at epoch boundary" policy is no longer
  acceptable for production GUI training. Current measured throughput is about
  20-30 seconds per optimization step, or roughly 10-15 seconds per sample with
  micro_batch_size=2. A full epoch over selected long sessions may take days.
  Losing all in-progress epoch work after an unexpected interruption or manual
  pause is unacceptable.

New checkpoint/export policy:
  1. Production training must support fixed-step full-model saves.
  2. Default fixed-step save interval:
       100 training steps
  3. Early unstable development may lower this value from the GUI, for example:
       10 training steps
  4. A fixed-step save is a full restorable model artifact, not a partial
     train-window checkpoint. It must include all parameters needed to restore
     the model without the previous training process state:
       - trained backbone parameters from the CPU master store;
       - non-backbone parameters;
       - embedding and lm_head parameters;
       - Qwen native visual tower parameters;
       - openpilot_like visual memory encoder and bridge parameters;
       - tokenizer / special-token configuration version;
       - training progress metadata.
  5. After a new fixed-step full artifact is verified, older fixed-step full
     artifacts from the same output_dir should be deleted. Keep only the latest
     verified fixed-step artifact unless a different explicit retention policy
     is added later.
  6. Epoch-boundary full exports may still exist as final/epoch milestones, but
     the production resume guarantee depends on the fixed-step full artifact.

Resume requirement:
  If training is interrupted by crash, OOM, process stop, or user pause/stop
  after a fixed-step full save, resume must:
    - load the latest verified fixed-step full artifact when present;
    - ignore base_model for parameters already present in that full artifact;
    - continue from the first unsaved training step after the saved
      current-epoch step position;
    - preserve epoch progress semantics, meaning the current epoch resumes from
      the saved step position rather than restarting from epoch beginning.
    - not derive the resume cursor by taking global_step modulo the current
      epoch step count. The training data may be appended to or corrected while
      training is paused. Example: if the previous run completed epoch 1 and
      saved at step 100 of epoch 2 when an epoch had 500 steps, and later the
      selected sessions expand to 550 steps per epoch, resume must continue
      from epoch 2 step 100, not from step 50.

  A full artifact may still record global_step as a monotonically useful save
  number and log/debug field, but resume position is completed_epochs plus
  current_epoch_step.

GUI requirement:
  The client training GUI must expose the fixed-step full save interval.
  Default GUI value:
    100
  Development/testing may set:
    10

  The GUI must show the latest full save step/artifact and whether resume is
  available from it.

Testing discipline requirement:
  Production-side development and validation must use the GUI by real mouse
  interaction wherever the requirement concerns client integration:
    - open the client;
    - click/select session1 and session2 as training material;
    - set training parameters through the GUI;
    - start/stop/resume through the GUI;
    - take screenshots or inspect the rendered GUI state when needed.

  Command-line-only runs may still be used for narrow unit or backend probes,
  but they do not replace final GUI integration validation.

Development run discipline:
  During unstable production-training development, prefer fixed-step full save
  interval 10 so progress is flushed often. If a bug appears after a save,
  stop, fix the bug, then resume from the saved artifact instead of discarding
  all useful training work.

Miner-process constraint:
  The user may choose whether to start or stop the mining program. The assistant
  must not start or stop the user's miner during this phase. If a miner process
  was started by the assistant during prior diagnostics, it must be stopped and
  not restarted automatically.
```

## 2026-06-17 GUI Training Integration Runtime Note

```text
GUI-triggered production training was started by actual mouse click with:
  sessions:
    D:\dnf-session
    D:\dnf-session2
  target_epochs: 10
  micro_batch_size: 2
  full_save_interval_steps: 10
  max_context_tokens: 32768

The first run failed during startup max-context dummy train self-check before
real training. This is the intended fail-fast path, not a silent fallback.

Failure condition:
  gpu_resident_chunk_layers: 5
  checkpoint_recompute_layers: 5
  batch: 2
  context: 32768

Observed self-check failure:
  additional materialization needed: 8401190016 bytes
  CUDA free at that moment:        8333033472 bytes

Conclusion:
  The c/r=5 default is too close to the RTX 5090 32GB limit under full-context
  batch=2 pressure. GUI production default is changed to:
    gpu_resident_chunk_layers: 4
    checkpoint_recompute_layers: 4

The setting remains explicit and fail-fast. This is not a fallback path.
```

## 2026-06-17 GUI Training Integration Runtime Note 2

```text
After changing GUI default to c/r=4, the max-context dummy train self-check
passed:
  qwen_max_context_dummy_train_self_check=ok
  context: 32768
  batch: 2
  cuda_peak_allocated: 21.941GiB
  gpu_global_peak_used: 25.394GiB

However, the real training forward/backward path still failed during
checkpointed chunk materialization:
  additional materialization needed: 6728697984 bytes
  CUDA free at that moment:        6297944064 bytes
  cuda_global_used:               27892514816 bytes

Conclusion:
  c/r=4 is still too close to the actual runtime peak for batch=2 and full
  32768 context. The startup dummy self-check is useful but still underestimates
  the real train-loop pressure by roughly 2.5GiB in this configuration.

Updated GUI production default:
  gpu_resident_chunk_layers: 3
  checkpoint_recompute_layers: 3

This remains a fail-fast explicit setting, not fallback behavior.

Validation:
  A direct backend 2-step debug run with c/r=3, batch=2, context=32768 passed.
  Observed losses:
    step 1: 13.60346794128418
    step 2: 14.693990707397461
  The run completed without resident-window materialization OOM.
```

## 2026-06-17 Fixed-Step Resume Cache State Correction

```text
During GUI production training validation, a full step artifact was saved at:
  completed_epochs: 0
  current_epoch_step: 10
  global_step: 10

The artifact contained full model weights and progress metadata, but it did not
contain the committed continuous Qwen cache state. Resuming from that artifact
therefore had to replay the historical prefix from the beginning of the epoch.
At step 10 this replay already OOMed in the visual memory encoder path, and
later steps would be worse.

Correction:
  Fixed-step full artifacts now include:
    qwen_continuous_cache_state.safetensors
    training_state.continuous_cache_state metadata

  The cache state stores:
    - committed full-attention KV blocks, compacted in committed order;
    - committed Qwen linear-attention conv state;
    - committed Qwen linear-attention recurrent state;
    - committed input_ids used to validate prefix reuse;
    - history_count plus optional frame_indices and dt_buckets.

Resume rule:
  Resume position remains:
    completed_epochs + current_epoch_step

  It must not be derived from global_step modulo the current epoch length,
  because selected sessions may be appended to or corrected while training is
  paused.

  If current_epoch_step > 0 and the selected resume artifact lacks continuous
  cache state, production training must fail fast with a clear error. It must
  not silently replay the full historical prefix or fall back to a slow/unsafe
  path.

Block-pool restore rule:
  Restored cache uses a new KV block pool. Saved committed blocks are remapped
  into the new pool, and additional free blocks are reserved for future
  continuous-batch suffix working tables. The artifact does not depend on the
  old runtime block ids.

Compatibility note:
  Full step artifacts created before this correction, including the step-10
  artifact from the first GUI validation run, are full-weight artifacts but are
  not valid mid-epoch resume points because they lack continuous cache state.
```

## 2026-06-17 GUI Training Runtime Note 3

```text
After adding continuous cache state to fixed-step artifacts, a new GUI-triggered
production run was started with:
  sessions:
    D:\dnf-session
    D:\dnf-session2
  micro_batch_size: 2
  full_save_interval_steps: 10
  max_context_tokens: 32768
  gpu_resident_chunk_layers: 3
  checkpoint_recompute_layers: 3

The run reached step 10 and wrote a verified full step artifact:
  artifact: outputs\train\gui-production-session-cache\step-000000010
  qwen_model.safetensors: 71903785040 bytes
  gui_resident_modules.safetensors: 1474734488 bytes
  qwen_continuous_cache_state.safetensors: 93722480 bytes
  verified: true
  completed_epochs: 0
  current_epoch_step: 10
  global_step: 10
  cache_context_token_count: 633
  cache_history_count: 19

The same c/r=3 run later exited at step 18 during checkpointed chunk
materialization:
  additional materialization needed: 5056205952 bytes
  CUDA free at that moment:        3130314752 bytes
  cuda_global_used:               31060144128 bytes

Conclusion:
  c/r=3 can pass a short debug run and can save a step-10 artifact, but it is
  not a safe production default for the real sustained training/resume path on
  this 32GB GPU.

Correction:
  GUI production default is changed to:
    gpu_resident_chunk_layers: 2
    checkpoint_recompute_layers: 2

  Startup max-context dummy train self-check now also checks global minimum
  free VRAM during the stress run. The minimum sampled free VRAM must be large
  enough to materialize one more gpu_resident_chunk_layers resident chunk plus
  a 512MiB margin. This makes low-margin settings fail during startup instead
  of after useful training has already begun.

Resume validation:
  A direct backend resume probe from the new step-10 artifact with c/r=2
  completed 3 training steps successfully.

  Resume output:
    qwen_production_parameter_source=full_artifact
    qwen_production_resume_artifact=outputs\train\gui-production-session-cache\step-000000010
    qwen_production_resume_completed_epochs=0
    qwen_production_resume_epoch_step=10

  Observed resumed losses:
    step 11: 14.302993774414062
    step 12: 16.128002166748047
    step 13: 16.383785247802734

This validates that fixed-step full artifacts now carry enough cache state to
resume from completed_epochs + current_epoch_step without replaying the full
historical prefix.
```

## 2026-06-17 GUI Training Runtime Note 4

```text
Final GUI validation for this phase:
  The client was restarted after changing GUI defaults to c/r=2.
  Resume was started by actual mouse click in the GUI.

Runtime command confirmed from process list:
  --gpu-resident-chunk-layers 2
  --checkpoint-recompute-layers 2
  --micro-batch-size 2
  --full-save-interval-steps 10
  --max-context-tokens 32768
  --session-dir D:\dnf-session
  --session-dir D:\dnf-session2

External condition:
  The user's lpminer process was running and kept GPU utilization/power high.
  The assistant did not start or stop it.

Result:
  The GUI run resumed from the verified step-10 artifact and appended metrics
  from step 11 onward with continuous cache reuse enabled.

  New GUI-run losses after resume:
    step 11: 15.135412216186523
    step 12: 15.150604248046875
    step 13: 14.52049446105957
    step 14: 15.051778793334961
    step 15: 14.8880615234375
    step 16: 15.590681076049805
    step 17: 14.476030349731445
    step 18: 15.46111011505127
    step 19: 16.021488189697266
    step 20: 15.522843360900879

  Per-step runtime under the external miner was roughly 29-33 seconds after the
  first resumed step. Global GPU peak during these steps was about 30.0GiB.

  At step 20 the GUI-triggered training wrote and verified:
    outputs\train\gui-production-session-cache\step-000000020

  Manifest:
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 20
    global_step: 20
    gpu_resident_chunk_layers: 2
    checkpoint_recompute_layers: 2
    qwen_model.safetensors: 71903785040 bytes
    gui_resident_modules.safetensors: 1474734488 bytes
    qwen_continuous_cache_state.safetensors: 119942064 bytes
    cache_context_token_count: 1241
    cache_history_count: 39

  Old verified step checkpoint pruning worked: step-000000010 was removed after
  step-000000020 verified.

  After step 20 was saved, training continued to step 23 before the assistant
  clicked GUI Stop. Per the confirmed stop policy, steps after the last full
  save may be lost. The preserved recovery point is step 20.

Client diagnostic improvement:
  GUI training subprocess output is now appended to:
    <training-output-dir>\training-subprocess.log

  The GUI still shows only recent lines, but full stdout/stderr and return code
  are retained for debugging.
```

## 2026-06-17 GUI Training Runtime Note 5

```text
Confirmed production memory metric rule:
  GUI and training runtime "peak GPU memory" now means the current training
  process actual dedicated GPU memory peak.

  It must not include external GPU processes such as mining programs.
  Static resource estimates, global free/headroom checks, PyTorch allocated and
  reserved memory may remain as backend diagnostics, but they are not the GUI
  peak-memory number.

Implementation:
  Training metrics now include:
    cuda_process_used_bytes
    cuda_process_peak_used_bytes
    cuda_process_sample_count

  The preferred source is NVML per-process usedGpuMemory. On the current Windows
  driver NVML can enumerate processes but usedGpuMemory is not exposed, so the
  production Windows path uses the PDH counter:
    \GPU Process Memory(*)\Dedicated Usage

  The PDH query sums entries for the current training PID. This matches the
  required process-local dedicated VRAM definition and excludes other GPU
  processes.

GUI behavior:
  The training memory canvas renders only one value:
    Train process peak: <GiB>

  It no longer renders global GPU used/free, PyTorch allocated/reserved peaks,
  planned VRAM, CPU, pinned RAM, or KV-cache as competing peak-memory rows.

Resume / epoch behavior:
  target_epochs may be changed at any time.

  Resume position is still read from artifact training_state:
    completed_epochs
    current_epoch_step

  global_step is not used to derive the resume cursor because session data can
  be appended or edited between runs.

  If completed_epochs is already greater than or equal to target_epochs, the
  training backend prints:
    qwen_production_already_complete=True
  and exits as noop. To continue training, set a larger target_epochs value.

  Different selected session combinations share the same artifact progress and
  state. If the selected combination becomes shorter than a saved
  current_epoch_step, the backend normalizes the overflow into completed_epochs.
  If the data becomes longer, current_epoch_step is kept unchanged.

Validation:
  Added nvidia-ml-py dependency.
  Verified Windows PDH process metric with a small CUDA allocation.
  Tests passed:
    python -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py
      tests/test_qwen_window_training_probe.py tests/test_production_checkpoint.py -q
```

## 2026-06-17 GUI Training Runtime Note 6

```text
Storage migration:
  The production GUI training run was stopped through the GUI after the next
  fixed-step full artifact completed.

  Preserved recovery point before migration:
    source: outputs\train\gui-production-session-cache\step-000000040
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 40
    global_step: 40
    epoch_steps_at_save: 20993

  The C-drive training output directory was copied to the D-drive high-speed
  training directory:
    from: C:\Users\13642\PycharmProjects\openpilot-like-gui\outputs\train\gui-production-session-cache
    to:   D:\openpilot-like-gui-train\gui-production-session-cache

  Copy verification:
    file_count: 10
    bytes:      73573952398
    robocopy_exit: 1

  After verification, the C-drive source directory was deleted.

GUI default:
  If --training-output-dir is not provided and D:\ exists, the GUI now defaults
  training output to:
    D:\openpilot-like-gui-train\production-session

  Explicit --training-output-dir still overrides the default. The restarted GUI
  was launched with:
    --training-output-dir D:\openpilot-like-gui-train\gui-production-session-cache

  The restarted GUI correctly read D-drive metrics and displayed:
    step: 40 / 20993
    Train process peak: about 24.59 GiB

Validation:
  Tests passed:
    python -m pytest tests/test_gui_recorder_app.py tests/test_training_cli.py
      tests/test_production_checkpoint.py -q
```

## 2026-06-17 GUI Training Runtime Note 7

```text
GUI resume run:
  The GUI was brought to the foreground and Resume was clicked in the GUI.
  The training command was not launched directly from the shell.

  Output directory:
    D:\openpilot-like-gui-train\gui-production-session-cache

  Resume source before clicking:
    step-000000040
    verified: true
    completed_epochs: 0
    current_epoch_step: 40
    global_step: 40
    epoch_steps_at_save: 20993

Resume validation:
  The first new metrics record after GUI Resume was:
    step: 41
    epoch_position: 41 / 20993

  This confirms the backend resumed from current_epoch_step=40 instead of
  restarting the epoch from zero.

Runtime supervision:
  Startup max-context dummy train self-check passed.
  Steps 41-50 completed.

  Loss / process peak VRAM samples:
    step 41: loss 15.9824, process peak 24.353 GiB
    step 42: loss 15.5358, process peak 24.513 GiB
    step 43: loss 18.0308, process peak 24.511 GiB
    step 44: loss 17.4976, process peak 24.533 GiB
    step 45: loss 15.6544, process peak 24.535 GiB
    step 46: loss 15.2201, process peak 24.543 GiB
    step 47: loss 15.6378, process peak 24.560 GiB
    step 48: loss 15.4997, process peak 24.525 GiB
    step 49: loss 14.9374, process peak 24.513 GiB
    step 50: loss 15.7042, process peak 24.517 GiB

  No monotonic process-VRAM leak was observed in this window.

Fixed-step save:
  step-000000050 was saved on D: and verified:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000050

  The previous verified step artifact was pruned, leaving step-000000050 as the
  current resume point.
```

## 2026-06-17 GUI Training Runtime Note 8

```text
Continued GUI-launched training supervision:
  The training process remained active after the step-50 checkpoint.
  Steps 51-60 completed and the fixed-step full artifact at step 60 was
  saved and verified.

  Latest verified resume point:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000060

  Manifest:
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 60
    global_step: 60
    epoch_steps_at_save: 20993

  The previous step-50 artifact was pruned.

Runtime supervision:
  Loss / process peak VRAM samples:
    step 51: loss 16.0101, process peak 24.443 GiB
    step 52: loss 15.5204, process peak 24.543 GiB
    step 53: loss 15.0870, process peak 24.572 GiB
    step 54: loss 15.2865, process peak 24.586 GiB
    step 55: loss 17.3109, process peak 24.590 GiB
    step 56: loss 15.7265, process peak 24.607 GiB
    step 57: loss 17.4084, process peak 24.617 GiB
    step 58: loss 16.4368, process peak 24.605 GiB
    step 59: loss 16.8092, process peak 24.595 GiB
    step 60: loss 14.3550, process peak 24.615 GiB

  Process peak VRAM remains in the same band as earlier checkpoints; no
  monotonic leak was observed in this interval.
```

## 2026-06-17 GUI Training Runtime Note 9

```text
Continued GUI-launched training supervision:
  Steps 61-70 completed and the fixed-step full artifact at step 70 was
  saved and verified.

  Latest verified resume point:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000070

  Manifest:
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 70
    global_step: 70
    epoch_steps_at_save: 20993

Runtime supervision:
  Loss / process peak VRAM samples:
    step 61: loss 17.3582, process peak 24.439 GiB
    step 62: loss 17.6468, process peak 24.580 GiB
    step 63: loss 17.0602, process peak 24.588 GiB
    step 64: loss 16.1152, process peak 24.549 GiB
    step 65: loss 18.4697, process peak 24.592 GiB
    step 66: loss 17.0170, process peak 24.584 GiB
    step 67: loss 17.2426, process peak 24.553 GiB
    step 68: loss 15.8077, process peak 24.562 GiB
    step 69: loss 16.0052, process peak 24.613 GiB
    step 70: loss 16.0615, process peak 24.560 GiB

  No monotonic process-VRAM leak was observed in this interval.
```

## 2026-06-17 GUI Training Runtime Note 10

```text
Continued GUI-launched training supervision:
  Steps 71-90 completed. The latest verified artifact currently present is:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090

  Manifest:
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 90
    global_step: 90
    epoch_steps_at_save: 20993

Runtime supervision:
  Loss / process peak VRAM samples:
    step 71: loss 15.5673, process peak 24.437 GiB
    step 72: loss 15.7860, process peak 24.523 GiB
    step 73: loss 15.3100, process peak 24.603 GiB
    step 74: loss 15.2627, process peak 24.633 GiB
    step 75: loss 16.6170, process peak 24.607 GiB
    step 76: loss 12.8007, process peak 24.613 GiB
    step 77: loss 15.8866, process peak 24.603 GiB
    step 78: loss 16.9403, process peak 24.621 GiB
    step 79: loss 15.7814, process peak 24.556 GiB
    step 80: loss 16.1283, process peak 24.617 GiB
    step 81: loss 15.8526, process peak 24.445 GiB
    step 82: loss 14.1109, process peak 24.523 GiB
    step 83: loss 15.3143, process peak 24.594 GiB
    step 84: loss 16.2554, process peak 24.592 GiB
    step 85: loss 17.1117, process peak 24.660 GiB
    step 86: loss 14.9850, process peak 24.594 GiB
    step 87: loss 16.2331, process peak 24.646 GiB
    step 88: loss 16.0783, process peak 24.642 GiB
    step 89: loss 15.8814, process peak 24.586 GiB
    step 90: loss 14.7746, process peak 24.607 GiB

  Process peak VRAM remained bounded in the same operating range.
```

## 2026-06-17 GUI Training Runtime Note 11

```text
Runtime anomaly:
  A later GUI-launched training process exited during startup max-context dummy
  train self-check before real training resumed.

  Error:
    Qwen max-context dummy train self-check left insufficient global VRAM margin
    for the next resident materialization.

  Values:
    min_free: 3258802176 bytes
    required_min_free: 3907674880 bytes
    next_materialize: 3370803968 bytes
    margin: 536870912 bytes
    gpu_resident_chunk_layers: 2

  This is not a missing resume-state fallback and not historical prefix replay.
  The failure occurred before real training because global free VRAM was below
  the configured startup safety margin.

  Latest verified recovery point remains:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090

  Metrics written after step 90 but before the failure are not part of a
  verified full-step artifact and may be discarded on resume.
```

## 2026-06-17 GUI Training Runtime Note 12

```text
Resume-state clarification after inspecting the latest production artifact:
  Latest verified artifact:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090

  Artifact manifest:
    file: guipilot_production_manifest.json
    artifact_type: full_step_checkpoint
    verified: true
    completed_epochs: 0
    current_epoch_step: 90
    global_step: 90
    epoch_steps_at_save: 20993
    continuous_cache_state.file: qwen_continuous_cache_state.safetensors
    continuous_cache_state.context_token_count: 5586

  The resume path must load qwen_continuous_cache_state.safetensors from the
  verified full artifact. It must not rebuild the historical prefix by replaying
  prior frames / intentions / actions during resume. If a mid-epoch artifact is
  missing this cache state, resume must fail loudly instead of falling back to
  historical replay.

Current startup failure classification:
  The repeated failure is not caused by resume-state replay. It occurs in the
  startup max-context dummy train self-check before real training, because the
  global free VRAM after the stress step is below the required next
  materialization margin.

  Observed second failure values:
    min_free: 3220336640 bytes
    required_min_free: 3907674880 bytes
    next_materialize: 3370803968 bytes
    margin: 536870912 bytes
    gpu_resident_chunk_layers: 2

External GPU pressure at inspection time:
  lpminer.exe was using about 4.179 GiB dedicated GPU memory.
  The training supervisor must not start or stop the user's miner process.

Resume consequence:
  Metrics for steps 91-93 exist, but no verified step-100 artifact exists.
  The next valid production resume remains step-000000090 and should continue
  from current_epoch_step=90.
```

## 2026-06-17 GUI Training Runtime Note 13

```text
User-triggered GUI resume attempt:
  The user clicked Resume in the desktop training tab. The training command was
  launched by the GUI with the intended production parameters:
    session_dirs: D:\dnf-session ; D:\dnf-session2
    output_dir: D:\openpilot-like-gui-train\gui-production-session-cache
    target_epochs: 1
    max_context_tokens: 32768
    train_layer_window_size: 6
    gradient_bucket_layers: 4
    gpu_resident_chunk_layers: 2
    checkpoint_recompute_layers: 2
    micro_batch_size: 2
    full_save_interval_steps: 10
    continuous_cache_block_size_tokens: 128

Startup self-check result:
  The process again failed before real training while running the
  max-context dummy train self-check.

  Error:
    Qwen max-context dummy train self-check left insufficient global VRAM
    margin for the next resident materialization.

  Values from this GUI-launched attempt:
    min_free: 3188809728 bytes
    required_min_free: 3907674880 bytes
    next_materialize: 3370803968 bytes
    margin: 536870912 bytes
    gpu_resident_chunk_layers: 2

Interpretation:
  This repeats the same blocker as Runtime Notes 11 and 12. The failure is
  caused by insufficient global VRAM headroom under the current external GPU
  pressure and production c/r/batch settings. It is not caused by replaying
  resume state: the latest verified artifact contains
  qwen_continuous_cache_state.safetensors and remains the only valid recovery
  point.

Latest verified recovery point:
  D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090

No new verified full-step artifact was written by this attempt.
```

## 2026-06-17 GUI Training Runtime Note 14

```text
Self-check VRAM requirement correction:
  The max-context dummy train self-check does run one full train step through the
  real forward/backward path. It uses a no-op CPU Adam wrapper so the check does
  not mutate model weights, but it still exercises the Qwen layer materialize /
  cache / forward / backward / gradient path.

  Therefore, a successful max-context dummy train step is the authoritative
  startup VRAM stress result. The previously added post-check condition:
    min_free_after_stress >= next_materialize + margin
  was removed because it double-counts layer materialization space after the
  stress step has already exercised the resident/prefetch path. It also maps
  poorly to complex allocator and async-transfer states.

New runtime rule:
  If the max-context dummy train step completes normally, self-check passes.
  The process VRAM peak observed during that step is printed as:
    runtime_process_peak_limit_bytes
    runtime_process_peak_limit_gib

  Subsequent real training steps must not exceed that process peak. If a later
  step reports cuda_process_peak_used_bytes greater than the self-check limit,
  training raises an error instead of continuing silently.

Printed self-check line:
  qwen_max_context_dummy_train_self_check_vram_requirement=...

Important fields:
  measured_required_startup_free_bytes:
    Global free-memory drop observed during the max-context stress step.
  runtime_process_peak_limit_bytes:
    Current training process peak used memory during the max-context stress
    step. This is the hard runtime process-VRAM ceiling.
  runtime_global_peak_limit_bytes:
    Whole-GPU peak used memory during the max-context stress step. This is
    diagnostic only because unrelated external GPU processes can change it.

Validation:
  tests/test_qwen_window_training_probe.py passed.
  tests/test_gui_recorder_app.py tests/test_training_cli.py
  tests/test_resource_self_check.py passed.
```

## 2026-06-18 Compute-Time-Only Optimization Direction

```text
Updated user direction:
  Further frame/sample compression optimization is paused for now. The current
  edge-frame supervision compression, roughly cutting the supervised sample
  count by about half while keeping buffer frames in history context, is enough
  for this stage.

Primary optimization target:
  The long-running goal is now compute time itself. The trainer should be
  iteratively profiled and optimized until the per-step runtime approaches the
  few-second class on the target Windows workstation, without changing the
  already confirmed training primitives.

Non-negotiable constraints:
  - Do not remove buffer frames from history context.
  - Do not change the interleaved training semantics.
  - Do not silently fallback to slow or semantically wrong kernels/paths.
  - Any required high-performance path that is unavailable must fail loudly.

Optimization scope:
  - Split and observe every meaningful time cost: batch construction,
    continuous-cache preparation, layer materialization, H2D, forward,
    backward/recompute, gradient D2H, CPU AdamW, checkpoint save, cleanup.
  - Reduce Python hot-path overhead where it is measurable.
  - Move repeated hot loops to C++/CUDA/native extensions when Python/Torch
    dispatch overhead or memory traffic is the bottleneck.
  - Add bounded buffers, stream/event reuse, pinned staging, multithreaded CPU
    workers, and asynchronous overlap where they preserve the same training
    semantics.
  - Keep GPU, CPU, memory bandwidth, H2D/D2H bandwidth, and pinned memory
    utilization visible enough to guide optimization.

Current development posture:
  Keyframe supervision remains available and is not the active optimization
  front. The next passes should concentrate on proving the dominant compute
  blocker with detailed profile data, then removing that blocker one by one.
```

## 2026-06-18 CPU Adam Hot-Path Cleanup

```text
Goal alignment:
  This pass targets compute-time overhead, not dataset compression. Training
  semantics and optimizer math are unchanged.

CPU Adam hot-path changes:
  1. CpuAdamWStateStore now builds a managed-name set and parameter tensor /
     shape / numel cache during construction. Per-bucket updates no longer
     rebuild set(self.names) or repeatedly call parameter_store.tensor(name)
     for each gradient bucket.

  2. Adam bias-correction scalars are computed once per optimizer step and
     passed to all chunk workers. The previous path recomputed beta1**step,
     beta2**step, step_size, and weight-decay scale for every chunk.

  3. CpuAdamWUpdateSummary now reports task_count, worker_count, and
     update_chunk_numel. The async captured-gradient consumer aggregates these
     into profile.captured_gradient_async:
       adam_task_count
       adam_worker_count_max
       adam_update_chunk_numel

GUI observability:
  The training status panel now renders:
    adam_async: buckets=<n> tasks=<n> workers=<n> chunk=<n>

  This makes the next real GUI profile more useful: if CPU Adam is still slow,
  the metrics will show whether it is caused by excessive task fragmentation,
  insufficient workers, or real memory-bandwidth/native-kernel limits.

Validation:
  tests/test_cpu_adamw.py passed.
  tests/test_gui_recorder_app.py tests/test_qwen_window_training_probe.py
  tests/test_cpu_adamw.py passed.
```

## 2026-06-18 Steady-State Synchronization Reduction

```text
Goal alignment:
  This pass removes avoidable per-step/per-layer synchronization from the
  training hot path. It does not change the interleaved data semantics, loss
  mask, optimizer math, or checkpoint/resume behavior.

Step cleanup:
  _qwen_train_step_once previously ended every step with:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

  That is safe for emergency debugging but hostile to steady-state throughput:
  it forces Python GC, releases CUDA allocator cache, and globally synchronizes
  every train step.

  Production default now only drops the local Python references owned by the
  step. Aggressive cleanup remains available explicitly:
    GUIPILOT_TRAIN_AGGRESSIVE_CLEANUP_EACH_STEP=1

  Individual debug flags are also available:
    GUIPILOT_TRAIN_FORCE_GC_EACH_STEP=1
    GUIPILOT_TRAIN_EMPTY_CACHE_EACH_STEP=1
    GUIPILOT_TRAIN_SYNC_CLEANUP_EACH_STEP=1

  Profile mode still synchronizes at profile stage boundaries for timing
  accuracy; production mode does not pay that cost.

Transfer-slot evict:
  Resident window eviction previously synchronized the current CUDA stream
  after replacing layer parameters with meta tensors. This avoided slot reuse
  races but serialized the layer pipeline.

  For parameter transfer slots, eviction now records a CUDA event on the
  current stream and releases the slot with that reuse event. The next H2D load
  that acquires the same slot waits for the event before copying into that
  storage. This preserves the safety invariant:

    no H2D overwrite of a parameter slot before prior compute using that slot
    has completed

  while moving the wait from "every evict" to "actual slot reuse". Non-transfer
  paths keep the conservative synchronization.

Validation:
  tests/test_qwen_window_training_probe.py passed.
  tests/test_async_pipeline.py tests/test_resident_window.py passed.
```

## 2026-06-18 Evidence-Gated Performance Work

```text
User challenge:
  Future optimization must be based on measured step timing and profile data,
  not only on plausible hot-path inspection.

Policy:
  Before further non-trivial optimization passes, inspect real metrics first:
    1. reported step_seconds
    2. adjacent metrics write intervals as GUI-observable wall time
    3. profile.stage_seconds when Debug profile is enabled
    4. Detailed layer profile when layer-level attribution is needed

  If profile.stage_seconds is missing, the evidence is insufficient to claim a
  specific internal bottleneck. In that case the next correct action is to run
  a short real GUI training profile with Debug profile and, when needed,
  Detailed layer profile enabled.

Tooling:
  Added scripts/summarize_training_metrics.py. It reads a training metrics
  JSONL and reports:
    - loss first/last/delta
    - reported step_seconds summary
    - train_step_seconds summary when available
    - adjacent metrics write interval summary
    - wall minus reported step_seconds summary
    - top profile.stage_seconds by total time
    - notes when no profile stage data is present

Current production metrics evidence from:
  D:\openpilot-like-gui-train\gui-production-session-cache\qwen-production-session-metrics.jsonl

  records: 142
  steps:   1..120
  step_seconds:
    mean   32.048s
    median 32.780s
    min    20.360s
    max    57.649s

  adjacent metrics write interval:
    mean   185.340s
    median 57.853s
    min    22.447s
    max    6332.548s

  profile_records: 0
  notes:
    no_profile_stage_seconds
    wall_record_interval_exceeds_reported_step_seconds

Interpretation:
  The existing production metrics prove that the real step cadence is still far
  from the target and that GUI-observed wall intervals can exceed reported
  step_seconds. They do not prove which internal stage dominates because the
  run did not include Debug profile stage_seconds.

Next required measurement:
  Run a short GUI production resume with Debug profile enabled. Enable Detailed
  layer profile only if the coarse stage profile points at layer compute,
  materialize, prefetch, recompute, or evict as the bottleneck.

GUI guard:
  The GUI training status now prints:

    profile_missing: enable Debug profile for bottleneck stages

  when a metrics record has step_seconds but no profile.stage_seconds. This
  keeps future optimization work evidence-gated: reported step time alone is
  not enough to identify the internal bottleneck.

Short profile sampling:
  Debug profile is now step-gated by:

    GUIPILOT_TRAIN_PROFILE_STEPS=<n>

  The GUI exposes this as Profile steps and defaults it to 3. When Debug
  profile or Detailed layer profile is enabled from the GUI, the subprocess
  receives both:

    GUIPILOT_TRAIN_PROFILE=1
    GUIPILOT_TRAIN_PROFILE_STEPS=<Profile steps>

  Detailed layer profile still requires:

    GUIPILOT_TRAIN_LAYER_PROFILE=1

  Rationale:
    Profile mode synchronizes around measured stages and can materially slow
    training. It should be used as a short evidence-gathering pass, not as the
    steady-state production mode. After the sampled steps, training continues
    without profile-stage synchronization.

Profile sample summary in GUI:
  Because profile is intentionally step-limited, the latest metrics record after
  the sampled steps may not contain profile.stage_seconds. The GUI now scans the
  recent metrics records and reports the sampled profile evidence separately:

    profile_summary: records=<n> profiled=<n>
    profile_bottleneck: <stage> total=<s>s mean=<s>s max=<s>s

  If any recent sampled profile exists, the latest unprofiled step no longer
  prints profile_missing. profile_missing is reserved for the case where no
  usable profile.stage_seconds has been sampled at all.

Grouped profile attribution:
  Detailed layer profile can emit many per-layer stage names such as:

    train_step.layers.train.grad.layer_0.linear_attention.token_mixer
    train_step.layers.train.grad.layer_1.linear_attention.token_mixer
    train_step.layers.train.grad.layer_1.linear_attention.mlp

  The metrics summary now also reports stage_group_top by replacing layer_N
  with layer.* while preserving the surrounding semantic path:

    train_step.layers.train.grad.layer.*.linear_attention.token_mixer

  The GUI displays these as:

    profile_group: <group> total=<s>s mean=<s>s max=<s>s

  followed by raw stage evidence:

    profile_bottleneck: <stage> total=<s>s mean=<s>s max=<s>s

  Diagnostic rule:
    Use profile_group first to identify whether the bottleneck is attention,
    MLP, materialize, prefetch, recompute, evict, CPU Adam, D2H, or cache
    preparation. Use profile_bottleneck second to identify the specific raw
    stage/layer instance when needed.

Profile run visibility:
  The training status box now also prints:

    profile_config: debug=<bool> layer=<bool> steps=<n>

  This makes the short-profile behavior visible before and during a GUI run.
  It prevents confusion between "no profile has been sampled" and "profile was
  intentionally sampled for only the configured first N steps".

## 2026-06-18 CLI-First Profiling Direction

```text
Updated direction:
  Performance optimization does not need more GUI work. It is developer-facing
  and should be driven from CLI measurements and metrics summaries.

CLI profile controls:
  The training CLI now accepts:

    --debug-profile
    --layer-profile
    --profile-steps <n>

  These map to the existing training environment flags only for the duration of
  the CLI run:

    GUIPILOT_TRAIN_PROFILE=1
    GUIPILOT_TRAIN_LAYER_PROFILE=1
    GUIPILOT_TRAIN_PROFILE_STEPS=<n>

  The environment is restored after the command exits, so profile settings do
  not leak into later commands.

Usage shape for short evidence-gathering runs:

  $env:PYTHONPATH="$PWD\guipilot;$PWD"
  .\.venv\Scripts\python.exe -m guipilot.training.cli `
    --qwen-mode production-session-train `
    --session-dir <session> `
    --output-dir <train-output> `
    --debug-profile `
    --profile-steps 3

  Add --layer-profile only when the coarse profile points at layer compute,
  materialize, prefetch, recompute, or evict.

Validation:
  CLI dry-run with --debug-profile --layer-profile --profile-steps 2 printed:
    debug_profile=True
    layer_profile=True
    profile_steps=2
```
```

## 2026-06-18 Compute Throughput Priority Note

```text
Priority change:
  Further frame/sample compression is paused. The current edge/keyframe policy
  is acceptable for now even if it only reduces the DNF session samples by
  roughly half. Intermediate buffer frames must continue to enter history
  context; do not pursue more sample reduction by deleting chronology.

Long-running optimization goal:
  The core bottleneck is per-step compute/transfer wall-clock time. Continue
  iterating without treating the current implementation as final until GUI
  production training can run at a few-seconds-per-step class on the target
  machine.

Optimization directions allowed:
  - progressively split timing by stage, layer, H2D, D2H, CPU Adam, backward,
    checkpoint recompute, visual modules, cleanup, and save/resume boundaries;
  - reduce Python hot-path work where measurable;
  - move hot loops to C++/CUDA/native extensions when Python/Torch dispatch is
    the limiting factor;
  - add bounded CPU/GPU/pinned buffers and scratch regions when they improve
    throughput without changing training semantics;
  - overlap H2D, D2H, CPU optimizer, and GPU compute more aggressively;
  - use multithreading for CPU work when it improves throughput;
  - reduce train-layer window size only when it improves wall-clock throughput
    or frees memory for buffers that improve throughput.

Non-negotiable constraints:
  - do not change the training primitive semantics;
  - do not silently fall back to slow/wrong kernels;
  - keep resume/checkpoint correctness;
  - keep GUI production observability strong enough to identify the next
    bottleneck from real runs.
```

## 2026-06-18 GUI Training Throughput Optimization Note 2

```text
Keyframe supervision compression implementation rule:
  Compression changes only which source turns produce supervised training
  samples. It must not remove intermediate buffer frames from chronological
  history context.

Implemented policy:
  supervision_policy=all:
    Preserve legacy behavior. Every parsed turn produces one training sample.
    Turns marked exclude still produce all-mask labels.

  supervision_policy=keyframes:
    Produce supervised samples only for loss-enabled key turns:
      - key press edge
      - key release edge
      - mouse press edge
      - mouse release edge
      - frame-level explicit assistant intent overrides
      - task/intent segment boundaries

  Non-key buffer turns are still appended to history_entries. Later keyframe
  samples therefore see the full interleaved history:
    compressed history frame + assistant intention/action text
    compressed history frame + assistant intention/action text
    ...
    current Qwen-native frame + supervised assistant output

Important consequence:
  A press/hold/release sequence such as:
    press RIGHT -> five 130 ms buffer frames -> release RIGHT

  emits supervised samples for the press and release turns, but the five middle
  buffer turns remain in the release sample's history context. Their action
  tokens include the dt token, so elapsed hold time remains represented in the
  model input even though those buffer turns do not each create a separate loss
  step.

  Long task/intent segments do not make every covered frame a key supervised
  frame. Only their boundaries are keyframes. This prevents broad annotation
  spans from defeating the compression ratio.

GUI/CLI integration:
  - train_gui_vla.py accepts --supervision-policy all|keyframes.
  - GUI production training passes --supervision-policy keyframes by default.
  - Inspect/train startup prints qwen_production_sample_count and
    qwen_production_epoch_steps, which now refer to the compressed supervised
    sample sequence, not the raw frame/turn count.
  - inspect_session_training_sequence reports keyframe_included_turn_count.
    GUI uses this value to estimate planned steps before metrics exist.

Regression requirement:
  Tests must verify that a release keyframe sample keeps intermediate hold
  buffer frames in history_frame_indices and keeps their action token text in
  context with labels masked.

Observed D:\ session1+session2 compression check:
  raw turns: 41985
  included turns: 41362
  keyframe turns: 19544
  keyframe included turns / samples after policy: 19410

  Top causes were real input edges:
    key_press: 8775
    key_release: 8315
    key_press+key_release: 783
    mouse_release: 449
    mouse_press: 440

  This means the implemented policy is no longer defeated by broad intent
  segments, but the DNF recordings contain many short key press/release events.
  Further sample-count reduction would require a separate action-sequence
  compression design, not dropping buffer frames from history.

Priority after this implementation:
  Step wall-clock time is the first optimization target. Dataset compression
  reduces the number of supervised steps, but it does not make an individual
  training step fast enough. Production usefulness requires pushing the long
  prefix step time from tens of seconds toward a few seconds through compute
  and transfer optimization:
    - smaller train_layer_window_size if it improves throughput and reduces
      CPU optimizer pressure
    - better bounded CPU pinned/staging buffers
    - H2D/D2H overlap and gradient bucket scheduling
    - CPU Adam/backward bottleneck removal
    - no silent fallback to slow/wrong kernels
```

## 2026-06-18 GUI Training Throughput Optimization Note 3

```text
Step-time priority:
  Reducing CPU optimizer memory pressure is useful only because it frees host
  memory for acceleration buffers: pinned H2D/D2H staging, gradient buckets,
  parameter double buffering, data caches, and async queues. A smaller training
  parameter window is acceptable only when it improves wall-clock throughput or
  creates memory headroom for these buffers; lower memory alone is not the goal.

Async D2H captured-gradient correction:
  Previous hook behavior enqueued a CUDA -> pinned-CPU gradient copy on a D2H
  stream, then immediately made the current backward stream wait on the D2H copy
  event. That serialized backward with every captured gradient transfer and
  made the D2H path effectively synchronous.

  Updated behavior:
    - D2H stream waits for the source backward stream before copying.
    - Gradient storage records the D2H stream to keep the CUDA gradient alive
      until the copy completes.
    - The backward stream does not wait for the D2H event inside the hook.
    - CPU Adam consumer still waits for the layer bucket's D2H ready event
      before reading pinned gradients.

  This uses the already allocated D2H bucket memory as the synchronization
  boundary and lets remaining backward/recompute work overlap with gradient
  transfer and CPU Adam when bucket capacity is sufficient.

Regression:
  A narrow test asserts that the CUDA captured-gradient hook uses record_stream
  and does not reintroduce source_stream.wait_event(copy_event).

Debug profile addition:
  When GUIPILOT_TRAIN_PROFILE=1, metrics.profile.stage_seconds now includes:
    captured_gradient_async.d2h_event_wait
    captured_gradient_async.cpu_adam

  These are consumer-thread accumulated times. They may overlap with GPU
  backward wall-clock, so they are diagnostic counters rather than additive
  wall-clock stages. Their purpose is to identify whether remaining slow steps
  are dominated by D2H readiness, CPU Adam math/memory bandwidth, or GPU
  backward/recompute.

CPU Adam worker-pool correction:
  CpuAdamWStateStore.apply_gradients_parallel no longer creates a new
  ThreadPoolExecutor for every gradient bucket. The optimizer now lazily creates
  and reuses a worker pool sized from the current CPU/task count, and exposes
  close() so the training loop can release the pool on exit.

  This reduces per-bucket thread creation overhead and keeps CPU worker
  scheduling stable during long GUI-launched training. It does not add a user
  setting; worker count remains automatically derived from the current machine.

CPU Adam task grouping:
  Parallel AdamW no longer submits one future per update chunk. It partitions
  chunks into worker groups and submits one future per active worker, while each
  worker processes its assigned chunks sequentially. Chunk size still bounds
  temporary fp32 scratch size, but Python/future scheduling overhead is reduced
  for large layer buckets.

CPU Adam scratch reuse:
  Each CPU Adam worker now reuses thread-local fp32 scratch buffers for
  grad_fp32, param_fp32, and denom. Scratch grows only when a larger chunk is
  seen, then remains bounded by update_chunk_numel for that worker. This avoids
  allocating multiple large temporary tensors for every update chunk while
  preserving the CPU optimizer state layout:
    bf16/fp32 host parameters in CpuMasterParameterStore
    fp32 Adam m/v
    bounded per-worker scratch

CPU Adam local benchmark after these changes:
  8,000,000 bf16 params, update_chunk_numel=1,000,000, workers=8
  five measured updates after warmup:
    0.0095s, 0.0085s, 0.0085s, 0.0087s, 0.0092s
  mean: 0.0089s

  This benchmark is CPU-only and does not prove full Qwen step time. It shows
  the optimized Python/Torch CPU Adam path is now low-overhead at small scale;
  the production bottleneck must still be verified with GPU profile counters
  for backward, D2H wait, CPU Adam, H2D, and cleanup.

GUI runtime visibility:
  The training status panel now shows:
    step_time: total=<step_seconds> train=<train_step_seconds>
    profile_top: <top profile stages>

  The profile_top line is populated only when metrics contain debug profile
  stage_seconds, for example when GUIPILOT_TRAIN_PROFILE=1 is inherited by the
  training subprocess. Production runs without profile remain concise.

  The GUI training advanced section now has a Debug profile checkbox. It is off
  by default. When enabled, the launched training subprocess receives
  GUIPILOT_TRAIN_PROFILE=1, allowing GUI-driven production profiling without
  restarting the GUI from a specially prepared shell environment.

  A separate Detailed layer profile checkbox is also available. It is off by
  default. When enabled, the subprocess receives both:
    GUIPILOT_TRAIN_PROFILE=1
    GUIPILOT_TRAIN_LAYER_PROFILE=1

  This records per-layer materialize/prefetch/compute/evict style stages where
  the trainer already exposes them. It is expected to perturb timing because it
  adds more synchronization points, so use it for diagnosis, not for measuring
  final production throughput.

  The status panel now also shows layer_top when layer-level profile stages are
  present, making GUI-driven profiling sufficient to identify the next specific
  bottleneck before moving code into C++/CUDA or changing buffering.

Production output-dir lock:
  production-session-train now creates an atomic output_dir/training.lock before
  loading weights or writing metrics/checkpoints. A second GUI instance or CLI
  process targeting the same output_dir fails immediately if the lock pid is
  still alive. If the pid is stale, the lock is removed and replaced.

  This protects long-running GUI production training from concurrent writes to
  the same resume/checkpoint directory. The lock is owned by the training CLI
  path, not only by the GUI, so command-line launches follow the same rule.

Hard failure instead of fallback:
  The async captured-gradient path now requires
  register_post_accumulate_grad_hook. This hook clears parameter.grad after
  accumulation so CUDA gradients do not remain resident after their D2H copy has
  been enqueued. If the runtime PyTorch build lacks this hook, training fails
  immediately instead of silently retaining GPU gradients and degrading memory
  stability/speed.

CPU gradient finite-scan policy:
  CpuAdamWConfig now has validate_gradients, default false. The previous
  production path scanned every CPU gradient bucket with torch.isfinite before
  AdamW. For multi-billion-parameter windows this adds a full extra read of
  the D2H gradient memory before the optimizer's own memory-bandwidth-heavy
  update.

  Production default disables this extra scan to prioritize step time. Debug or
  targeted tests can set validate_gradients=true to retain the old hard
  non-finite gradient check.

D2H stream reuse:
  Captured-gradient CUDA D2H streams are now preallocated per gradient bucket
  slot and reused when the slot cycles to another layer. The gradient hook no
  longer creates torch.cuda.Stream objects on the hot path. If a CUDA gradient
  arrives without a preallocated D2H stream, training fails immediately.

D2H ready-event reuse:
  Captured-gradient ready events are now preallocated per gradient bucket slot
  and re-recorded as tensors are copied into the same layer bucket. The gradient
  hook no longer creates torch.cuda.Event objects on the hot path; the CPU Adam
  consumer still synchronizes on the bucket's final ready event before reading
  pinned gradients.

Masked fused-loss copy reduction:
  _masked_causal_lm_loss_from_hidden no longer makes the entire shifted hidden
  suffix contiguous before applying the labels mask. It now selects supervised
  hidden positions first and only makes that compact supervised slice
  contiguous before Liger fused linear cross entropy. This preserves the
  "loss only on current assistant output" semantics and avoids copying masked
  suffix tokens through the loss path.
```

## 2026-06-18 GUI Training Throughput Optimization Note 1

```text
User-facing performance target:
  Long-prefix GUI production training must be optimized toward a 5-second class
  step time on the target Windows workstation. The current GUI-observed cadence
  of roughly 50-70 seconds per visible loss update is not acceptable.

Measurement rule:
  GUI wall-clock step time must be measured from adjacent metrics timestamps,
  not only from the internal train_step timer. The internal step_seconds value
  currently starts after batch construction and may omit expensive data
  preparation work. Runtime profile must split at least:
    batch/sample construction
    continuous-cache preparation
    train step forward/backward/update
    checkpoint/full artifact save

Optimization order:
  1. Program-side data path:
       avoid repeated decoding/resizing/conversion of history frames already
       committed into reusable prefix KV/cache state;
       avoid loading full prefix visual history when the next train step only
       needs the new delta/suffix history;
       keep raw session data as the source of truth, with process-local caches
       allowed for runtime speed.

  2. Transfer path:
       audit H2D/D2H pinned staging, gradient buckets, and overlap with compute.

  3. Compute path:
       audit CPU AdamW, GPU backward, gradient bucket slot usage, and required
       fast kernels. Slow or incorrect fallback paths must fail loudly.

Training-set compression requirement:
  Dataset compression reduces the number of supervised loss samples; it must
  not delete the visual/text history available to the model.

  For long hold/move spans, train only key supervised frames such as press_edge,
  release, click, and task handoff frames. Intermediate buffer frames between
  those key frames still enter the interleaved history context as compressed
  openpilot_like visual observations plus the corresponding historical text/
  action/delay information, but their assistant outputs are masked from loss.

  Example:
    press RIGHT -> five 130 ms buffer frames -> release RIGHT

  The supervised targets are the press and release key frames. The five middle
  frames remain visible to history/context, and their elapsed time is expressed
  with delay/dt token information instead of creating five redundant supervised
  action-loss steps.

Implementation progress:
  1. Per-step profile now records batch_for_step as an outer stage. The metrics
     field step_seconds now covers the full train iteration wall clock, while
     train_step_seconds records the old inner model-train section.

  2. SessionTrainingBatchCycler can build a batch with
     loaded_history_start_count(s). The full input token sequence, prefix
     lengths, safe-commit lengths, and history-count metadata remain in full
     context coordinates, but history_clips/frame_indices/dt_buckets may carry
     only the visual history slots after the already committed reusable prefix.

  3. Real session benchmark around the previous resume area:
       cursor 200: full history batch 21.705s -> tail history batch 0.081s
       cursor 220: full history batch 18.754s -> tail history batch 0.051s
       cursor 222: full history batch 19.286s -> tail history batch 0.075s
       cursor 224: full history batch 18.214s -> tail history batch 0.050s
       cursor 240: full history batch 20.181s -> tail history batch 0.051s

     The token sequence stayed identical; only the redundant already-committed
     visual history tensor construction was removed.

  4. _EvictedParameterGradientCapture now groups captured gradients by layer.
     A gradient bucket slot is acquired once per layer, stores all parameter
     gradients for that layer using byte offsets, and is enqueued to CPU AdamW
     only after all expected tensors for the layer have arrived. This matches
     the gradient_bucket_layers contract and avoids treating every tensor as a
     separate layer bucket.

Validation:
  tests/test_session_training.py passed.
  tests/test_qwen_window_training_probe.py passed.
  tests/test_training_cli.py tests/test_resource_self_check.py passed.

Additional performance findings:
  A GUI-equivalent 1-step diagnostic run after the tail-history data fix
  completed successfully from:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000110

  With train_layer_window_size=6:
    step_seconds:             28.958s
    train_step_seconds:       28.845s
    batch_for_step:            0.110s
    loaded_history_start:    219 slots
    loaded_history_slots:      2 slots
    backward:                 12.425s
    captured_gradient_finish:  8.315s
    suffix_forward:            4.451s
    resident_visual_optimizer: 1.908s

  The original GUI-observed 50-70s cadence was therefore partly caused by
  repeated full-prefix history construction. That part is removed. Remaining
  step time is dominated by backward through the frozen suffix and CPU AdamW
  consumption of captured gradients.

  train_layer_window_size=2 did not improve the step:
    step_seconds:             36.677s
    captured_gradient_finish: 18.534s

  This indicates that shrinking the trained window alone is not a reliable
  speed solution because shorter backward gives CPU AdamW less overlap time.

  Rejected experiments:
    - Increasing CpuAdamW update_chunk_numel and forcing torch intra-op threads
      to 1 inside the Adam worker pool made the measured step worse
      (31.432s vs 28.958s), so it was reverted.

    - Merging multiple ready layer gradient buckets into a single CPU AdamW
      call made backward block more heavily and worsened the measured step
      (40.310s), so it was reverted.

    - Switching PyTorch checkpoint to use_reentrant=False broke the resident
      window materialize/evict and replay-safe cache semantics in tests, so it
      was reverted before production testing.

Current retained optimization:
  The retained production changes are:
    - full-iteration step_seconds + train_step_seconds split
    - batch_for_step profile stage
    - tail-only history tensor construction after reusable prefix commit
    - layer-level captured-gradient buckets instead of tensor-level buckets

Next optimization target:
  CPU AdamW and backward still need a deeper implementation change, likely
  either a fused/native CPU Adam path, better gradient lifetime/D2H overlap, or
  a training schedule that reduces lower-layer suffix-backward pressure without
  losing full-model coverage.
```

## 2026-06-17 GUI Training Runtime Note 15

```text
GUI resume after self-check correction:
  The user started resume from the GUI after stopping the external GPU workload.
  The process used the updated self-check behavior and completed the max-context
  dummy train step.

Observed self-check output:
  qwen_max_context_dummy_train_self_check_vram_requirement=...

Important values:
  measured_required_startup_free: 13.328 GiB
  runtime_process_peak_limit:     21.865 GiB
  runtime_global_peak_limit:      22.878 GiB
  cuda_peak_allocated:            19.637 GiB
  cuda_peak_reserved:             20.199 GiB
  global_start_free:              22.292 GiB
  global_min_free:                8.964 GiB

Self-check passed:
  qwen_max_context_dummy_train_self_check=ok
  loss: 10.509329
  seconds: 27.813

Hard-limit validation result:
  The first real training step exceeded the self-check process peak limit:
    step_peak: 26092515328 bytes
    limit:     23477346304 bytes
    step:      1
    window:    0

Interpretation:
  The new hard-limit check correctly caught that the self-check still
  under-stressed runtime VRAM. The cause was that the reference batch suffix was
  only 792 tokens, while production training may use longer suffixes. The
  self-check reference batch path was updated to extend the suffix to the
  configured max dummy suffix length before SDPA alignment. Extra self-check
  tokens participate in attention/hidden compute but remain excluded from loss.

Validation after this fix:
  tests/test_qwen_window_training_probe.py passed.
  tests/test_gui_recorder_app.py tests/test_training_cli.py
  tests/test_resource_self_check.py passed.

Latest verified recovery point remains:
  D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090
```

## 2026-06-17 GUI Training Runtime Note 16

```text
Self-check under-stress root-cause correction:
  After extending the max-context dummy suffix to the configured 1024 tokens,
  the GUI-launched resume still showed that the first real training step used
  more process VRAM than the max-context dummy check.

Observed values from the GUI-launched attempt:
  qwen_max_context_dummy_train_self_check=started
    context: 32768
    base:    31744
    suffix:  1024
    batch:   2

  qwen_max_context_dummy_train_self_check_vram_requirement:
    measured_required_startup_free: 13.643 GiB
    runtime_process_peak_limit:     22.179 GiB
    runtime_global_peak_limit:      23.193 GiB
    cuda_peak_allocated:            19.656 GiB
    cuda_peak_reserved:             20.514 GiB

  First real training step:
    step_peak: 26092515328 bytes
    limit:     23814991872 bytes

Correct interpretation:
  This means the dummy self-check itself was still missing parts of the real
  production training path. The fix must not be a looser threshold. The fix is
  to make startup self-check cover the same code path and same pressure data
  shape as real training.

Implemented corrections:
  1. The startup reference batch is no longer chosen from fixed step 0..7.
     A first implementation tried to scan high-pressure samples across the
     dataset, but the GUI-launched test showed that this can load too many
     historical frames and can select an invalid continuous batch near trajectory
     boundaries. The final rule is to select from the current resume cursor and
     the next few real sequential batches only. The current batch must be valid;
     invalid non-current candidates are skipped.

     Candidate batches are scored by:
       history visual slot count
       native Qwen image token count
       continuous suffix length
       non-padding sequence length
       continuous prefix length

  2. Startup self-check now includes a real continuous-cache path dummy train
     step. This path calls:
       _prepare_qwen_session_continuous_cache_training_batch
       _qwen_train_step_once
       _commit_qwen_safe_boundary_working_state
       _release_qwen_suffix_working_blocks

     It therefore covers prefix reuse/replay, delta+suffix construction,
     visual history tensors, safe-commit capture, and release behavior.

  3. The resident visual optimizer no-op used by self-check now performs
     gradient D2H and reloads current CPU master parameters into the resident
     module without Adam mutation. This keeps the self-check non-mutating while
     preserving resident visual optimizer memory pressure.

  4. The hard runtime peak check now uses the maximum process peak observed
     across startup self-check paths. Later training steps must not exceed this
     measured startup peak.

Printed self-check lines:
  qwen_max_context_dummy_train_self_check_vram_requirement=...
  qwen_continuous_cache_path_dummy_train_self_check_vram_requirement=...

Validation:
  tests/test_qwen_window_training_probe.py passed.
  tests/test_gui_recorder_app.py tests/test_training_cli.py
  tests/test_resource_self_check.py passed.

Latest verified recovery point remains:
  D:\openpilot-like-gui-train\gui-production-session-cache\step-000000090

Follow-up GUI test:
  The user-facing GUI Stop button was used to stop an intermediate attempt after
  CPU memory rose above 130 GiB while selecting all-dataset pressure candidates.
  The resulting error confirmed the candidate-selection issue:
    ValueError: sample 1 context is shorter than shared prefix

  Candidate selection was corrected to the current cursor window and tests were
  rerun successfully.

Additional GUI resume finding:
  The continuous-cache path self-check completed and correctly reported a higher
  process VRAM peak than the max-context dummy check:
    qwen_max_context_dummy_train_self_check peak:        22.179 GiB
    qwen_continuous_cache_path_dummy_train_self_check:   24.568 GiB

  However, the next real training prepare failed because the self-check cleanup
  released KV blocks belonging to the restored reusable prefix state:
    RuntimeError: block_table references unallocated KV blocks

  Root cause:
    The committed safe state returned by the self-check safe-commit path can
    reference both pre-existing resume prefix blocks and newly allocated suffix
    working blocks. Releasing committed_safe_state.full_kv_block_table therefore
    incorrectly releases external resume prefix KV blocks.

  Fix:
    The self-check cleanup now releases only the suffix working blocks allocated
    by its own suffix cache build. If the prefix was replayed inside self-check,
    the replay prefix blocks are released as owned self-check state. If the
    prefix was reused from the resume artifact, those blocks are left intact.

  Validation after this fix:
    tests/test_qwen_window_training_probe.py passed.
    tests/test_gui_recorder_app.py tests/test_training_cli.py
    tests/test_resource_self_check.py passed.
```

## 2026-06-17 GUI Training Runtime Note 17

```text
Self-check vs real-training difference audit:
  The correct debugging direction is to compare startup self-check against the
  actual production training path. A max-context self-check peak lower than a
  shorter real training step is not acceptable; it means the self-check omitted
  runtime work or the runtime hard limit was not preserved.

Observed GUI-launched run:
  qwen_max_context_dummy_train_self_check:
    process peak: 22.179 GiB

  qwen_continuous_cache_path_dummy_train_self_check:
    process peak: 24.568 GiB

  Real training steps 91-100 stayed under the continuous-cache path peak and
  produced a verified fixed-step full artifact:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000100

  After the fixed-step save split the schedule into the next segment, metrics
  showed cuda_process_peak_limit_bytes=0 for steps 101+. This is a bug: the
  startup self-check result was local to a single segment and was not carried
  by the rotating schedule. Step 102 then reached a process peak slightly above
  the previously measured 24.568 GiB self-check peak, but the missing limit
  prevented the hard guard from catching it.

Root causes confirmed:
  1. The max-context dummy path allocated long KV context but did not execute
     the safe-boundary capture + commit path used by real continuous-cache
     training.

  2. The startup peak result was not returned from probe_qwen_train_loop_smoke
     and was not passed into later rotating-schedule segments. Fixed-step full
     saves therefore caused later metrics and hard checks to lose the limit.

Corrections implemented:
  1. QwenTrainLoopSmokeResult now carries startup_self_check_peak_result.

  2. train_qwen_rotating_schedule stores the startup peak once, passes it into
     every later segment, and keeps max-context self-check as a startup-only
     operation.

  3. Per-step metrics keep reporting cuda_process_peak_limit_bytes after
     fixed-step save boundaries. Later real steps must still stay below the
     startup process peak.

  4. The max-context dummy train self-check now configures safe-boundary
     capture and runs _commit_qwen_safe_boundary_working_state after its dummy
     train step. This closes a known gap between "long KV context" and the real
     continuous-cache training path.

  5. A regression test now verifies that rotating-schedule segments inherit the
     startup self-check peak instead of dropping the limit to zero.

Operational action:
  The old GUI-launched training run was stopped through the GUI because it was
  running with the flawed segment-local limit. The latest verified recovery
  point is:
    D:\openpilot-like-gui-train\gui-production-session-cache\step-000000100

Validation:
  tests/test_qwen_window_training_probe.py passed.
  tests/test_gui_recorder_app.py tests/test_training_cli.py
  tests/test_resource_self_check.py passed.
```

## 2026-06-18 Training Performance Optimization Note 1

```text
Scope change:
  The current stage is no longer focused on GUI display or repeated startup
  memory self-checks. The priority is CLI-first performance optimization:
  profile a short real training run, identify the dominant stage, optimize that
  path, then run a short regression profile.

Startup self-check / hard peak guard:
  Per the latest requirement, the production training path no longer runs the
  max-context dummy self-check or continuous-cache dummy train self-check before
  real training. The runtime hard check against a startup-measured process-VRAM
  limit is also disabled in production metrics:
    cuda_process_peak_limit_bytes = 0

  Rationale:
    The old self-check path consumed development time and still risked
    diverging from real training behavior. During this optimization stage, real
    step profile data is the source of truth. Memory regressions should be found
    through real training/profile runs, not through a separate synthetic gate.

Current verified optimization changes:
  1. Rotating schedule now honors train_window_index. This fixes production
     runs accidentally starting at window 0 even when the GUI/CLI requested a
     later window.

  2. Openpilot/Qwen visual resident modules are trained only when the current
     train window starts at layer 0. Later Qwen layer windows still load the
     needed visual modules for forward, but they are frozen and do not allocate
     a resident visual optimizer.

  3. Continuous suffix batches are padded to a 256-token bucket by default.
     This avoids producing a new Triton/FLA runtime shape every step and removes
     the repeated first-layer linear-attention compile/autotune cost that was
     dominating short training steps.

  4. CPU Adam chunk size was increased to 16,777,216 elements. This reduces task
     fragmentation overhead, though CPU Adam is still a real bottleneck when a
     larger train window is used.

  5. GUI production defaults were changed to:
       train_layer_window_size = 1
       micro_batch_size        = 2
     The existing defaults remain:
       gpu_resident_chunk_layers = 2
       checkpoint_recompute_layers = 2
       gradient_bucket_layers = 4

Measured CLI profile evidence:
  Baseline with train_window=6, batch=2:
    steady train_step_seconds: ~49-58s
    dominant stages: Qwen backward/recompute, suffix/prefix forward, CPU Adam.

  train_window=2, start_window=19, after freezing visual modules for nonzero
  windows:
    train_step_seconds: ~23.9s
    prefix_forward:     ~12.1s
    backward:           ~9.1s
    CPU Adam:           ~3.5s

  train_window=2, start_window=19, after 256-token suffix bucketing:
    train_step_seconds: ~10.2s
    prefix_forward:     ~5.4s
    backward:           ~1.0s
    CPU Adam:           ~3.5s

  train_window=1, start_window=39:
    train_step_seconds: ~8.5s
    step_seconds:       ~9.2s
    prefix_forward:     ~5.6s
    backward:           ~0.3s
    CPU Adam:           ~1.8s

  train_window=1, start_window=0:
    train_step_seconds: ~17.2s
    suffix_forward:     ~5.3s
    backward:           ~8.9s
    CPU Adam:           ~1.9s
    resident visual optimizer: ~2.2s

Rejected parameter change:
  gpu_resident_chunk_layers=4 and checkpoint_recompute_layers=4 caused OOM in
  the layer-0 visual-training window. The current production default remains
  2/2 until the memory path is redesigned or verified with real runs.

Current recommended production-speed profile:
  train_layer_window_size     = 1
  micro_batch_size            = 2
  gpu_resident_chunk_layers   = 2
  checkpoint_recompute_layers = 2
  gradient_bucket_layers      = 4
  continuous suffix bucket    = 256 tokens

Remaining dominant bottlenecks:
  1. Frozen-prefix forward is still around 5-6s per step in short profiles.
  2. Layer-0 window remains much slower because visual modules are trained there
     and early layers carry high suffix-backward pressure.
  3. CPU Adam is around 1.8s for a 1-layer window and scales with the number of
     trainable parameters in the active window.
  4. The first step for a new bucket/window can still include one-time cache
     replay and kernel compile/autotune cost. Optimization decisions should be
     based on warmed steady steps, not only the first sampled step.

Validation:
  Targeted regression tests passed:
    tests/test_qwen_window_training_probe.py::test_pad_continuous_suffix_batch_uses_bucket_alignment
    tests/test_qwen_window_training_probe.py::test_qwen_rotating_schedule_trains_visual_resident_only_on_first_window
    tests/test_qwen_window_training_probe.py::test_qwen_rotating_schedule_honors_start_window_index
    tests/test_training_cli.py::test_qwen_production_session_train_uses_shared_master_store
    tests/test_gui_recorder_app.py
```

## 2026-06-18 Training Performance Optimization Note 2

```text
Self-check / hard-limit cleanup completed:
  The Qwen max-context dummy train self-check code has been removed from the
  training core. This includes:
    - dummy suffix extension for self-check pressure
    - no-op CPU Adam / no-op visual optimizer used only by self-check
    - max-context dummy train self-check
    - continuous-cache path dummy train self-check
    - self-check VRAM requirement formatter
    - startup self-check peak result plumbing

  The step metrics no longer emit cuda_process_peak_limit_bytes. The remaining
  process/global CUDA memory sampling records real step usage only:
    cuda_process_used_bytes
    cuda_process_peak_used_bytes
    cuda_global_used_bytes
    cuda_global_peak_used_bytes
    cuda_global_min_free_bytes

  Static resource estimation remains available as resource_profile=estimated.
  It is not a blocking dummy train self-check and does not create a hard runtime
  peak guard.

Validation:
  Targeted regression tests passed after cleanup:
    tests/test_qwen_window_training_probe.py::test_pad_continuous_suffix_batch_uses_bucket_alignment
    tests/test_qwen_window_training_probe.py::test_qwen_rotating_schedule_trains_visual_resident_only_on_first_window
    tests/test_qwen_window_training_probe.py::test_qwen_rotating_schedule_honors_start_window_index
    tests/test_qwen_window_training_probe.py::test_qwen_rotating_schedule_consumes_total_steps_and_wraps_windows
    tests/test_training_cli.py::test_qwen_production_session_train_uses_shared_master_store
    tests/test_gui_recorder_app.py
```

## 2026-06-18 Training Performance Optimization Note 3

```text
Additional cleanup:
  Removed dead pressure-reference helpers that only served the deleted startup
  self-check path. Qwen dummy self-check and hard peak guard keywords are no
  longer present in guipilot/scripts/tests production paths, except the legacy
  static resource-estimate module name.

  Production wording was adjusted:
    "pinned-memory self-check" -> "pinned-memory resource profile"

  The static resource estimate remains non-blocking with respect to real dummy
  training. It estimates CPU RAM, pinned RAM, and static VRAM, then production
  training continues to real step profile.

CLI profile results after cleanup:
  Common settings:
    train_layer_window_size     = 1
    gpu_resident_chunk_layers   = 2 unless noted
    checkpoint_recompute_layers = 2
    gradient_bucket_layers      = 4
    continuous suffix bucket    = 256 tokens
    session                     = D:\dnf-session2

  Tail window, batch=2, window=39:
    step 1 included cache replay / warmup:
      step_seconds: ~46.1s
      continuous_cache_prepare: ~24.8s
      cache_replay compute: ~23.2s
    warmed steady steps:
      step_seconds: ~8.9s
      train_step_seconds: ~8.2-8.6s
      prefix_forward: ~5.4-5.8s
      CPU Adam: ~1.7s
      process VRAM peak: ~10.7GiB

  Tail window, batch=4, window=39:
    warmed steady steps:
      step_seconds: ~9.5-11.2s
      samples/second: ~0.36-0.42
      prefix_forward: ~5.4-5.8s
      batch_for_step: ~0.9-2.0s
      prepare_inputs_embeds: ~0.75s
      process VRAM peak: ~11.6GiB

  Tail window, batch=8, window=39:
    warmed steady steps:
      step_seconds: ~12.9-13.5s
      samples/second: ~0.59-0.62
      prefix_forward: ~5.4-5.8s
      batch_for_step: ~2.8-2.9s
      prepare_inputs_embeds: ~2.1s
      process VRAM peak: ~13.6GiB

  Interpretation:
    batch=8 gives better throughput, but data construction and native/current
    visual embedding preparation become visible bottlenecks. batch=4 is the
    current balanced GUI default. batch=8 can be a throughput-priority profile
    after the data path is optimized further.

  Tail window, gpu_resident_chunk_layers=4:
    warmed steady steps: ~9.2-9.5s
    process VRAM peak: ~13.8GiB
    This is not faster than resident chunk=2, so the default remains 2.

  Layer-0 window, batch=4:
    warmed steady steps:
      step_seconds: ~20.8-21.4s
      train_step_seconds: ~20.0-20.5s
      backward: ~11.0-11.4s
      suffix_forward: ~5.3-5.6s
      resident visual optimizer: ~2.2s
      CPU Adam: ~1.8s
      process VRAM peak: ~25.4GiB

  Detailed layer profile for layer-0:
    The first step still contains FLA/Triton warmup for layer-0 linear attention.
    Warmed steady step shows the core bottleneck is not H2D/D2H; it is backward
    through the suffix stack plus visual/CPU optimizer work. Directly switching
    PyTorch checkpoint from reentrant to non-reentrant is not valid for the
    current CUDA materialize/evict path because non-reentrant runs the original
    forward with grad enabled.

Current default update:
  GUI production micro batch default:
    2 -> 4

  Reason:
    batch=4 keeps steady step time close to batch=2 while increasing sample
    throughput. batch=8 is promising but starts to expose data-preparation
    bottlenecks and has not yet been validated for the slow layer-0 window.

Remaining optimization targets:
  1. Data construction / visual input preparation for larger continuous batch.
  2. Layer-0 backward through suffix stack.
  3. Resident visual optimizer and CPU AdamW bandwidth.
  4. First-step FLA/Triton warmup for new runtime shapes.

Validation:
  The following suites passed after cleanup and default update:
    tests/test_qwen_window_training_probe.py
    tests/test_cpu_adamw.py
    tests/test_training_cli.py
    tests/test_gui_recorder_app.py
    tests/test_resource_self_check.py
```

## 2026-06-18 Training Performance Optimization Note 4

```text
Native image tensor transfer adjustment:
  The runtime session data currently stores frames as PNG files. For each
  training batch, the current Qwen-native image payload is built at runtime from
  PNG and produces pixel_values with shape roughly:
    [3024, 1536] float32
    about 17.7MiB per frame before batching

  The training input preparation now transfers native image/video pixel_values
  to the model device using the target embedding dtype instead of leaving them
  as float32:
    pixel_values.to(device=device, dtype=target_dtype)

  This is consistent with the resident bf16 visual tower and avoids carrying
  unnecessary float32 visual inputs into the GPU path.

Measured result:
  Tail window, batch=4, window=39 after the dtype-transfer adjustment:
    warmed step_seconds:       ~9.69s
    train_step_seconds:        ~8.81s
    prepare_inputs_embeds:     ~0.77s
    prefix_forward:            ~5.44s
    CPU Adam:                  ~1.76s
    process VRAM peak:         ~11.64GiB

  This did not materially improve steady step time versus the previous batch=4
  profile. It remains a sensible memory/transfer cleanup, but not a main
  performance breakthrough.

Current bottleneck ranking:
  1. Layer-0 backward through suffix stack and resident visual training.
  2. Tail/mid-window prefix_forward through frozen prefix layers.
  3. CPU Adam bandwidth.
  4. Data construction and current image preprocessing as batch size increases.

Validation:
  The following suites passed after this change:
    tests/test_qwen_window_training_probe.py
    tests/test_cpu_adamw.py
    tests/test_training_cli.py
    tests/test_gui_recorder_app.py
    tests/test_resource_self_check.py
```

## 2026-06-18 Training Performance Optimization Note 5

```text
Layer-window size experiment:
  Hypothesis:
    train_layer_window_size=1 might be too small for layer-0 because it leaves
    39 suffix layers behind the train window. A larger window might reduce
    suffix backward enough to improve the worst step.

  Test:
    layer window starting at 0
    micro_batch_size=4
    gpu_resident_chunk_layers=2
    checkpoint_recompute_layers=2
    gradient_bucket_layers=4

  Result for train_layer_window_size=2:
    warmed step_seconds:        ~23.1s
    train_step_seconds:         ~22.2s
    backward:                   ~13.3s
    suffix_forward:             ~5.2s
    CPU Adam:                   ~3.9s
    resident visual optimizer:  ~2.2s
    updated params:             ~1.685B

  Comparison:
    train_layer_window_size=1 layer-0 warmed step was about 20.8-21.4s, with
    CPU Adam about 1.8s. The suffix reduction from a 2-layer window does not
    offset the doubled CPU optimizer work. The production default remains:
      train_layer_window_size=1

Suffix bucket experiment:
  Hypothesis:
    Reducing continuous suffix padding bucket from 256 to 128 might avoid
    padding ~800-token suffixes up to 1024 and reduce compute.

  Result:
    With alignment=128, early samples produced both 896-token and 1024-token
    suffix shapes. The run paid an extra warmup/compile cost when the second
    shape appeared:
      step 1: seq=896, train_step_seconds ~21.9s
      step 2: seq=1024, train_step_seconds ~15.8s
      step 3: seq=1024, train_step_seconds ~8.9s
      step 4: seq=1024, train_step_seconds ~8.7s

  Interpretation:
    The 128-token bucket did not improve warmed 1024-token steady state and
    introduced more runtime shapes. For production stability on Windows Triton /
    FLA, the default remains:
      continuous suffix bucket = 256 tokens

Current evidence-backed defaults:
  train_layer_window_size     = 1
  micro_batch_size            = 4
  gpu_resident_chunk_layers   = 2
  checkpoint_recompute_layers = 2
  gradient_bucket_layers      = 4
  continuous suffix bucket    = 256 tokens

Validation:
  The following suites passed after reverting suffix bucket to 256:
    tests/test_qwen_window_training_probe.py
    tests/test_cpu_adamw.py
    tests/test_training_cli.py
    tests/test_gui_recorder_app.py
    tests/test_resource_self_check.py
```

## 2026-06-18 Training Performance Optimization Note 6

```text
CPU Adam thread experiment:
  Observation:
    PyTorch CPU intra-op threads default to 16 while CpuAdamW uses up to 32
    Python worker threads. This could have caused thread oversubscription.

  Test:
    A CLI wrapper set:
      torch.set_num_threads(1)
      torch.set_num_interop_threads(1)
    before starting production-session-train.

  Result:
    Tail window batch=4 steady CPU Adam changed only slightly:
      before: ~1.70-1.76s
      with torch CPU threads=1: ~1.69s

    Startup model/parameter loading became much slower:
      startup.load_parameter_store: ~63.7s

  Decision:
    Do not set global torch CPU threads to 1 in production. The CPU Adam path
    appears mainly memory-bandwidth limited rather than oversubscription limited
    at the current 16M chunk size and 32 worker cap.

Resident visual optimizer profile split:
  Added debug-profile substages inside resident visual optimizer:
    resident_visual_optimizer.grad_d2h
    resident_visual_optimizer.cpu_adam
    resident_visual_optimizer.reload_h2d

  Layer-0 batch=4 warmed step showed:
    resident_visual_optimizer total:      ~2.27s
    resident_visual_optimizer.cpu_adam:   ~1.56s
    resident_visual_optimizer.reload_h2d: ~0.68s
    resident_visual_optimizer.grad_d2h:   ~0.03s after warmup

  This confirms resident visual optimizer cost is mostly CPU Adam plus H2D reload
  of updated resident visual parameters.

Parallel visual/backbone CPU Adam attempt:
  Hypothesis:
    Start resident visual optimizer before waiting for captured-gradient async
    finish, so visual CPU Adam can overlap with backbone CPU Adam.

  Result:
    It became slower because both optimizers compete for CPU memory bandwidth:
      visual cpu_adam: ~1.56s -> ~4.42s
      captured backbone cpu_adam: ~2.04s -> ~2.77s
      layer-0 warmed step: ~20s -> ~27.5s

  Decision:
    Reverted the execution-order change. Keep backbone captured-gradient finish
    and resident visual optimizer sequential. The debug-profile split remains.

Validation:
  The following suites passed after reverting the failed overlap attempt:
    tests/test_qwen_window_training_probe.py
    tests/test_cpu_adamw.py
    tests/test_training_cli.py
    tests/test_gui_recorder_app.py
    tests/test_resource_self_check.py
```

## 2026-06-19 Production Non-Backbone Resident Training Requirement

```text
Confirmed correction:
  The current production trainer must not train only Qwen layer windows while
  leaving output/input non-backbone parameters frozen. Loss reduction depends on
  the final token classifier and the newly designed GUI/action token rows, and
  visual grounding depends on both the current-frame Qwen native visual tower
  and the openpilot_like historical visual encoder/bridge.

Required production behavior:
  Qwen main backbone:
    trained by rotating layer windows as before.

  Non-backbone resident production parameters:
    Qwen input embedding / token embedding
    Qwen final norm
    Qwen lm_head
    Qwen native visual tower when native image/video inputs are present
    openpilot_like memory_encoder
    openpilot_like memory_bridge

  These non-backbone parameters must be resident on GPU for forward/backward and
  must be trainable during production training. They are no longer controlled by
  the openpilot_like second-vision switch alone.

Gradient/storage rule:
  Non-backbone resident parameters must not reuse the main-backbone layer
  gradient bucket. Their tensor shapes differ from the layer-window weights, and
  using the same flat bucket would require shape packing/unpacking that hurts
  direct H2D/D2H copies.

  The implementation should maintain a separate resident non-backbone optimizer
  and separate resident non-backbone gradient staging path. This means there are
  two gradient staging families in memory:
    1. main-backbone layer gradient buckets
    2. resident non-backbone parameter-shaped gradient staging

Implementation direction:
  Replace the narrow "resident visual optimizer" semantics with "resident
  non-backbone optimizer" semantics. The existing CPU AdamW resident updater can
  be reused, but its module selection must include embedding/final norm/lm_head
  and the visual modules listed above.

  The old behavior where visual modules are trained only on layer window 0 is
  no longer compliant for production. Resident non-backbone parameters should
  train on every production step that has supervised labels.
```

## 2026-06-19 Resident Non-Backbone Always-Train Correction

```text
Confirmed correction:
  The previous resident/non-backbone training switches were still too verbose.
  Production training does not need a user or code path decision for whether
  non-backbone parameters train.

Required behavior:
  Resident non-backbone parameters always participate in production training:
    Qwen input embedding
    Qwen final norm
    Qwen lm_head
    Qwen native visual tower when the model has one
    openpilot_like memory_encoder / memory_bridge

  The only parameter-training strategy that should remain configurable is the
  oversized Qwen main-backbone strategy, because the backbone requires rotating
  windows/resident bucket scheduling for memory reasons.

Implementation correction:
  Remove public and internal boolean switches that decide whether resident
  non-backbone modules train.

  Remove the frozen resident forward-only branch from the production training
  loop. A resident non-backbone optimizer is mandatory in the Qwen production
  step.

  Prefix execution keeps autograd so loss can flow back to Qwen embeddings,
  Qwen native visual parameters, and openpilot_like visual memory modules.
```

## 2026-06-19 Megatron-LM Bucket Overlap Reference And Resident Slot Correction

```text
Reference:
  Downloaded NVIDIA Megatron-LM into third_party/Megatron-LM for implementation
  reference.

  Source commit:
    d1410e15e164923f23b8e1a3384bf22c29640fcc

  Relevant implementation points:
    megatron/core/distributed/distributed_data_parallel.py
      - links bucket groups so the next parameter gather can be dispatched while
        the current bucket is used for compute.

    megatron/core/distributed/param_and_grad_buffer.py
      - groups parameters and gradients into buckets and tracks asynchronous
        param gather / grad sync handles.

    megatron/core/distributed/fsdp/src/megatron_fsdp/param_and_grad_buffer.py
      - uses bucket_status, param_gather_event_map, wait_bucket_ready, and
        release_bucket to keep current/future parameter buckets separate and
        to avoid releasing buckets that are still communicating or in use.

Correction for this project:
  The previous implementation made gpu_resident_chunk_layers serve both as:
    1. current compute/materialize chunk size
    2. total GPU parameter slot capacity

  This makes H2D prefetch ineffective. With chunk=4 and total slot capacity=4,
  the current chunk occupies all slots, so the next chunk has no room to be
  prefetched and the pipeline degenerates toward synchronous materialize/compute.

  New rule:
    gpu_resident_chunk_layers:
      current compute/materialize chunk size only.

    h2d_prefetch_distance_layers:
      future layer budget that may be prefetched while current chunk computes.

    resident parameter slot capacity:
      gpu_resident_chunk_layers + h2d_prefetch_distance_layers

    H2D staging slot capacity:
      same as resident parameter slot capacity.

  Prefetch scheduler rule:
    Only enqueue a future chunk when free_parameter_transfer_slots is at least
    future_chunk.size. This avoids starting a block=False H2D prefetch that
    acquires some layer slots and then blocks waiting for the remaining slots.

Expected effect:
  current chunk and future chunk can coexist, allowing H2D to overlap with GPU
  compute instead of waiting until current chunk eviction.
```

## 2026-06-19 Production Training Control Surface Simplification

```text
Confirmed correction:
  Public GUI/CLI training controls must not expose the old low-level knobs:
    train_layer_window_size
    train_layer_window_steps
    gradient_bucket_layers
    gpu_resident_chunk_layers
    checkpoint_recompute_layers
    h2d_prefetch_distance_layers
    backbone_prefetch_layers
    pinned_memory_budget_gb
    resident_vram_limit_gb
    cuda_safety_margin_gb

  The only user-facing resource control retained for the production training
  parameter pipeline is:
    max_resident_parameter_gb

Meaning:
  max_resident_parameter_gb defines the maximum main-backbone parameter bytes
  that may be resident/materialized for the GPU parameter pipeline. A value of
  0 means automatic derivation.

Internal derivation:
  The trainer derives the actual bucket window, H2D prefetch distance,
  checkpoint recompute chunk, and gradient bucket capacity from:
    - contiguous parameter bucket layout;
    - largest bucket byte size;
    - max_resident_parameter_gb when provided;
    - conservative internal defaults when max_resident_parameter_gb is 0.

Implementation requirement:
  Old public parameters and compatibility aliases are removed from the GUI and
  production CLI. They may remain only as internal schedule fields needed by
  the training implementation, not as client-visible controls.
```

## 2026-06-19 Megatron-Style Parameter Bucket/View Implementation

```text
Implementation direction:
  CPU master parameters are packed into contiguous bucket storages. Individual
  parameter tensors are views into those storages, similar to Megatron's
  param-and-grad-buffer design.

  The GPU transfer path loads by bucket instead of copying every parameter
  tensor independently:
    CPU bucket storage -> GPU slot storage -> parameter views bound into model

  Subset stores created for a layer/window must preserve views into the parent
  bucket storage rather than repacking tensors. This keeps the chain suitable
  for H2D/D2H bucket traversal and avoids scattered copies.

Production rule:
  Parameter residency is controlled by bucket bytes and max_resident_parameter_gb.
  The client does not manually decide layer chunk size, prefetch distance, or
  recompute granularity. Those values are derived by the trainer and printed as
  a concise derived schedule line for diagnosis.

Verification requirement:
  After code changes, run unit tests and one short training-main-process test.
  The purpose is to ensure the production training process still starts, builds
  its parameter store, derives the schedule, and enters the train loop normally.
```

## 2026-06-19 Production Bucket Gradient Path And Resident Limit Enforcement

```text
Implemented correction:
  The production Qwen training step now treats the async D2H gradient path as
  the only valid main-backbone optimizer path.

  Gradient capture groups parameters by CpuMasterParameterStore bucket layout:
    parameter name -> bucket_index -> preallocated CPU/pinned gradient slot

  GradientBucketSlot metrics now include:
    bucket_index

  layer_index and layer_type remain as readable metadata only. They no longer
  define the production D2H/CPU Adam grouping boundary.

Removed path:
  The explicit layer-gradient fallback in qwen_window_training was deleted.
  If a supervised step produces no captured gradients, the trainer raises an
  error instead of silently using a slower or semantically different path.

Resident hard limit:
  production-session-train now passes a concrete max_materialized_bytes value
  into train_qwen_rotating_schedule.

  The value is derived from:
    estimate_resident_parameter_slot_layers(derived_schedule)
    * max(backbone_parameter_bucket_bytes)

  This makes the internally derived max_resident_parameter_gb schedule an
  enforceable resident manager limit, not only a printed diagnostic.

Verification requirement:
  Unit tests must cover:
    async captured gradient bucket_index output;
    multi-tensor bucket capture;
    production CLI passing resident max_materialized_bytes.

  After these tests pass, run a short production-session-train process against
  local session data to confirm the training main process still starts and
  completes a minimal train loop.
```

## 2026-06-19 Byte-Capacity Parameter Buckets

```text
Confirmed implementation update:
  CpuMasterParameterStore now defaults to byte-capacity parameter buckets instead
  of layer-count buckets.

  Default bucket capacity:
    DEFAULT_PARAMETER_BUCKET_MAX_BYTES = 512 MiB

  Bucket construction rule:
    - preserve model.named_parameters() order;
    - append tensors into the current contiguous CPU uint8 bucket until the next
      tensor would exceed bucket_max_bytes;
    - if one tensor is larger than bucket_max_bytes, that tensor owns a bucket by
      itself;
    - bucket prev/next links follow this byte bucket chain.

Resident/H2D update:
  Resident materialization with transfer slots now asks the current store subset
  for visible_bucket_indices() instead of deriving buckets directly from
  window.layer_indices.

  LayerWindow still defines which model layers are being visited/trained, but
  the H2D transfer unit is now the contiguous parameter bucket.

Compatibility boundary:
  The Qwen layer execution path still enters resident materialization by layer
  chunk. Therefore the resident hard limit must be no smaller than the larger of:
    - resident_bucket_slots * max(parameter_bucket_bytes);
    - the maximum currently materialized layer-window parameter bytes.

  This keeps the current production path honest while the next optimization
  stage moves parameter gather/evict closer to per-module/per-bucket hooks.

CLI/log wording:
  The derived schedule log now reports:
    resident_bucket_slots
    current_bucket_slots
    prefetch_bucket_slots

  Old helper names remain only as compatibility aliases inside Python code.
```

## 2026-06-19 Megatron-Like Lazy Parameter Bucket Runtime

```text
Confirmed goal:
  Move the Qwen training compute path closer to Megatron-style parameter gather:
  parameters should be gathered when the current compute module needs them,
  while later parameter buckets are prefetched by the runtime.

Implemented scope:
  The first production implementation uses contiguous CpuMasterParameterStore
  parameter buckets as the gather unit.

  It does not yet split every individual nn.Parameter into an independent slot.
  The current unit is:
    contiguous parameter bucket -> GPU slot -> module direct-parameter demand

Runtime behavior:
  MultiLayerWindowResidentManager now exposes lazy_parameter_window().

  Entering a lazy window:
    - loads the CPU master store and bucket layout;
    - registers forward_pre_hook on modules that directly own parameters in the
      current window;
    - does not immediately H2D all parameters in the window.

  When a module is about to compute:
    - runtime waits for the buckets that contain that module's direct
      parameters;
    - post_materialize runs for those ready bucket names only;
    - gradient capture is registered after a bucket becomes real;
    - the next visible bucket is prefetched if a transfer slot is free.

  Closing the lazy window:
    - waits pending bucket transfers;
    - evicts all window parameters back to meta;
    - records the slot reuse event and releases transfer slots.

Qwen integration:
  Lazy bucket runtime is now wired into:
    - no_grad prefix/suffix chunk replay;
    - non-checkpoint grad window execution when keep_resident_on_grad is false;
    - checkpoint forward and checkpoint recompute paths.

  The normal eager materialize path remains for configurations without shared
  parameter transfer slots, and for keep_resident_on_grad cases that still need
  cross-backward resident semantics.

Manual Qwen linear-attention path:
  The read-only training cache path manually reads Qwen linear-attention
  parameters such as A_log, dt_bias, conv1d.weight and conv1d.bias.

  Because these reads can bypass PyTorch child-module forward hooks, the Qwen
  hand-written paths now receive a parameter runtime and explicitly call
  ensure_module() before direct parameter access.

Current boundary:
  This stage overlaps H2D with compute at bucket/module granularity but still
  keeps the resident hard-limit estimate conservative for the whole active
  window. The next deeper Megatron step can lower the hard limit by making
  bucket eviction happen immediately after safe module-level use and by adding
  per-parameter/per-bucket autograd hooks for backward-side gather/evict.

Verification:
  Added a resident-manager unit test where a single layer owns two modules split
  across two parameter buckets. The lazy window enters with both parameters on
  meta and only loads buckets when the module is executed.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\training\resident_window.py guipilot\guipilot\training\qwen_window_training.py
    .\.venv\Scripts\python.exe -m pytest tests\test_resident_window.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_window_training.py -q
    .\.venv\Scripts\python.exe -m pytest -q
```

## 2026-06-19 Megatron-Like Rolling Linked-List Bucket Runtime

```text
Finalized requirement:
  The production resident parameter path must behave like a bounded rolling
  linked-list of contiguous parameter buckets.

  It must not wait for a whole layer window to materialize, and it must not keep
  every bucket in the active window resident until the end if there is a safe
  earlier release point.

Forward H2D rule:
  On lazy window enter, the runtime walks visible_bucket_indices() in bucket
  chain order and starts H2D until the GPU parameter slot ring is full.

  When compute reaches a module:
    - ensure_module() waits for the bucket(s) directly owned by that module;
    - after a slot is released, the prefetch cursor continues walking the bucket
      chain until the slot ring is full again.

no_grad / replay release rule:
  no_grad forward does not need parameter values for autograd.

  Therefore, before computing bucket N, all earlier loaded buckets in the same
  lazy window may be evicted to meta and their GPU parameter slots may be
  released with a CUDA reuse event.

  The H2D stream must wait on that reuse event before overwriting the slot.

grad-enabled release rule:
  A grad-enabled forward cannot blindly release and overwrite a weight slot
  after the module forward, because PyTorch backward may need that same weight
  value to compute grad_input.

  The implemented solution uses torch.autograd.graph.saved_tensors_hooks:
    - pack_hook detects tensors backed by a resident parameter bucket slot;
    - instead of saving the GPU tensor directly, it stores a bucket token:
        bucket_index, dtype, shape, stride, offset_elements;
    - the forward bucket can then be evicted/released after the module is
      crossed;
    - unpack_hook re-H2D loads the original bucket from CPU master and returns
      an as_strided view matching the saved tensor.

  This preserves autograd semantics while still allowing forward-side slot
  reuse.

Backward release rule:
  _EvictedParameterGradientCapture now supports register_bucket_complete_callback().

  When all gradients for a parameter bucket have arrived:
    - the callback releases the reloaded parameter bucket slot;
    - the release records a CUDA event before the slot can be reused;
    - the CPU AdamW consumer receives only complete parameter buckets.

  Incomplete active buckets are no longer silently enqueued at finish_async().
  Closing an incomplete bucket raises an error, because partial CPU Adam updates
  would violate training semantics.

Qwen integration:
  saved_tensors_context() is active around lazy grad-enabled compute in:
    - non-checkpoint grad window execution;
    - checkpoint backward recompute execution.

  no_grad prefix/replay paths use rolling release without saved tensor hooks.

Test coverage:
  Added resident runtime test:
    capacity=1, two parameter buckets in one layer, no_grad forward releases the
    first bucket before loading the second.

  Added resident backward test:
    capacity=1, grad-enabled forward saves bucket tokens, releases forward
    buckets, backward reloads required bucket values, and gradient hooks release
    buckets after completion.

  Added Qwen checkpoint test:
    checkpoint recompute with capacity=1 and two parameter buckets completes
    backward, updates CPU AdamW for both buckets, releases all GPU parameter
    slots, and leaves model parameters on meta.

Verification:
  Passed:
    .\.venv\Scripts\python.exe -m pytest tests\test_resident_window.py tests\test_qwen_window_training.py -q
    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_window_training.py::test_qwen_train_loop_uses_shared_master_store_for_manager_and_optimizer -q
```

## 2026-06-19 Local Qwen3.6 Model Construction Migration

```text
Confirmed requirement:
  The production training path should not depend on HuggingFace AutoConfig /
  AutoModelForImageTextToText to build the Qwen3.6 model graph.

  The project needs a local construction boundary so Qwen layer layout,
  resident parameter scheduling, KV cache semantics, continuous batch metadata,
  native visual tower handling, lm_head / embedding training and future custom
  kernels can be modified inside this repository.

Migration rule:
  Stage 1 removes AutoConfig / AutoModelForImageTextToText.from_config from the
  training model construction path.

  The project now directly reads local config.json and explicitly constructs
  the concrete qwen3_5_moe module graph through a local builder entry:
    guipilot.models.qwen3_5_moe_local

  This keeps parameter names compatible with current safetensors, resident
  manager, CPU master store, checkpoint and production artifact code:
    model.language_model.embed_tokens.weight
    model.language_model.layers.N.*
    model.visual.*
    lm_head.weight

Backend hard requirements:
  The local builder sets:
    attn_implementation = flash_attention_2
    experts_implementation = grouped_mm

  These are still validated by the existing production operator stack checks.
  The training program must fail loudly if kernels are unavailable; it must not
  fallback to eager/sdpa/manual slow paths.

Current boundary:
  This stage changes construction ownership but intentionally preserves module
  shapes and parameter names.

  Some Qwen mathematical implementation pieces are still provided by the
  installed Transformers qwen3_5_moe classes and helper functions. The next
  migration stages should progressively move those pieces into project-owned
  modules or project-owned adapter layers:
    - DynamicCache and causal mask creation;
    - Qwen full attention and linear attention forward bindings;
    - Qwen MoE grouped expert execution;
    - native visual tower forward and M-RoPE position helpers;
    - loss / logits path when it blocks resident scheduling.

Verification:
  Added tests for local Qwen config loading and local model graph construction.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\qwen_gui_vla.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_layerwise_forward.py tests\test_runtime_models.py tests\test_training_layers.py tests\test_training_operators.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_window_training.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_training_cli.py -q
    PYTHONPATH=guipilot python - << real local Qwen meta graph check

  Real local Qwen meta graph check:
    type(model.qwen).__name__ = Qwen3_5MoeForConditionalGeneration
    len(model.qwen.model.language_model.layers) = 40
    text config _attn_implementation = flash_attention_2
    text config _experts_implementation = grouped_mm
    first layer parameter is_meta = True
```

## 2026-06-19 Local Qwen Weight Name Mapping Boundary

```text
Confirmed requirement:
  Qwen weight loading/export must have a project-owned name mapping boundary.

  The current base model safetensors use upstream Qwen parameter names:
    model.language_model.layers.N.*
    model.language_model.embed_tokens.weight
    model.visual.*
    lm_head.weight

  The current GuiVLAModel local parameter names add the wrapper prefix:
    qwen.model.language_model.layers.N.*
    qwen.model.language_model.embed_tokens.weight
    qwen.model.visual.*
    qwen.lm_head.weight

  This mapping must not remain scattered as ad-hoc string concatenation in the
  training code.

Implemented:
  Added guipilot.models.qwen_weight_mapping.QwenWeightNameMapping.

  The mapping currently encodes:
    external Qwen safetensors name -> local GuiVLAModel parameter name
    local GuiVLAModel parameter name -> external Qwen safetensors name
    resident qwen_visual.* module state -> local qwen.model.visual.* master name

  load_cpu_master_store_from_safetensors now accepts name_mapping while keeping
  the old model_name_prefix argument for compatibility.

  load_non_backbone_resident_from_manifest uses the same mapping for model
  parameter existence checks and store loading.

  production artifact overlay and full base-manifest coverage checks use the
  mapping instead of direct qwen. string construction.

  save_parameter_store_safetensors keeps local names by default for existing
  resume artifacts, and can explicitly export external/base Qwen names with:
    export_external_names=True

Current boundary:
  Existing production resume artifacts remain local-name artifacts because they
  are intended for this trainer.

  The explicit external-name export path is available for future HF-compatible
  or local-Qwen standalone export, but the GUI production artifact still saves
  qwen_model.safetensors with local project parameter names unless that artifact
  format is intentionally changed later.

Verification:
  Added tests for:
    - custom Qwen model prefix mapping during safetensors load;
    - resident qwen_visual.* to qwen.model.visual.* mapping;
    - non-backbone resident load using a custom mapping;
    - save_parameter_store_safetensors external Qwen-name export.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen_weight_mapping.py guipilot\guipilot\training\safetensors_manifest.py guipilot\guipilot\training\non_backbone.py guipilot\guipilot\training\production_checkpoint.py
    .\.venv\Scripts\python.exe -m pytest tests\test_production_checkpoint.py tests\test_safetensors_manifest.py tests\test_non_backbone.py tests\test_training_cli.py -q
```

## 2026-06-19 Project-Owned Local Qwen Config Object

```text
Confirmed requirement:
  Reading local config.json should not only produce a Transformers config.

  The project needs its own Qwen config object so future local attention, MoE,
  visual tower, KV cache and resident scheduling code can depend on stable
  project-owned fields rather than on Transformers config internals.

Implemented:
  Added project-owned local config views in
  guipilot.models.qwen3_5_moe_local:
    LocalQwen3_5MoeConfig
    LocalQwen3_5MoeTextConfig
    LocalQwen3_5MoeVisionConfig

  load_local_qwen3_5_moe_config() reads config.json directly and validates:
    model_type == qwen3_5_moe
    text_config is present
    vision_config is present

  The local config exposes the fields needed by current and upcoming local
  implementation work:
    text hidden_size
    text num_hidden_layers
    text layer_types
    text vocab_size
    vision hidden_size
    vision out_hidden_size
    vision depth
    image/video/vision boundary token ids

  local_qwen3_5_moe_config_to_transformers() is the explicit transitional
  bridge from project-owned config to the current Transformers-backed module
  class. This keeps the compatibility layer visible and easy to delete later.

Compatibility:
  load_qwen3_5_moe_config_from_local_json() still returns the transitional
  Transformers config for current callers, but it now does so through the
  project-owned LocalQwen3_5MoeConfig path.

Verification:
  Added tests that load a local config JSON into the project-owned config,
  inspect key fields, and convert it to the transitional config with
  flash_attention_2/grouped_mm enabled.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Project-Owned Qwen Causal LM Loss

```text
Confirmed requirement:
  Layerwise production forward must not depend on qwen.loss_function.

  The Qwen implementation is being moved under project control, so loss
  calculation must also be project-owned. This avoids keeping a hidden
  dependency on Transformers model internals after local Qwen construction and
  forward paths are replaced.

Implemented:
  Added guipilot.training.losses.qwen_causal_lm_loss().

  The helper owns:
    - causal shift semantics;
    - ignore_index=-100 handling;
    - tail logits_to_keep alignment against the full label sequence;
    - explicit no-supervised-token failure.

  qwen_moe layerwise forward now calls qwen_causal_lm_loss() instead of
  qwen.loss_function(...).

  _masked_causal_lm_loss remains as a compatibility wrapper for existing
  training tests and internal callers, but delegates to the same project-owned
  loss helper.

Current boundary:
  This removes one more Transformers runtime dependency from the training
  forward path.

  The bottom Qwen layer modules and several mask/cache helpers are still in the
  transitional adapter layer and must be migrated in later stages of this
  larger update.

Verification:
  Added tests for:
    - full-sequence causal LM shift;
    - tail logits_to_keep alignment;
    - all-ignore labels failure;
    - qwen_moe layerwise forward not calling qwen.loss_function.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\training\losses.py guipilot\guipilot\training\layerwise_forward.py tests\test_training_losses.py tests\test_layerwise_forward.py
    .\.venv\Scripts\python.exe -m pytest tests\test_training_losses.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Project-Owned Qwen Runtime Mask Helpers

```text
Confirmed requirement:
  Qwen layerwise training should not keep directly importing
  transformers.models.qwen3_5_moe.modeling_qwen3_5_moe for mask helpers.

  Runtime helper ownership needs to move into the project so later local Qwen
  layers, resident scheduling, KV cache and continuous batch code can evolve
  without hidden Transformers module dependencies.

Implemented:
  qwen3_5_moe_runtime now provides project-owned:
    qwen_create_causal_mask()
    qwen_apply_mask_to_padding_states()

  require_qwen3_5_moe_runtime() now returns those local helpers.

  DynamicCache remains an explicit transitional boundary and is imported from
  transformers.cache_utils, not from Qwen's modeling module. Replacing the cache
  object requires a separate cache-protocol migration because Qwen layers call
  cache update/get-mask-size methods directly.

Mask behavior:
  FlashAttention path:
    - returns None when no padding exists, preserving the causal FA fast path;
    - returns a 2D bool padding mask when padding exists;
    - rejects packed position_ids instead of silently allowing cross-segment
      visibility.

  eager/sdpa test/debug path:
    - builds a 4D additive causal mask [B, 1, Q, KV];
    - applies padding on the key dimension;
    - blocks packed segments when position_ids indicate multiple packed
      sequences inside one row.

Verification:
  Added tests for:
    - Qwen padding hidden-state masking semantics;
    - FlashAttention no-padding and padding masks;
    - eager additive causal/padding mask;
    - packed segment blocking;
    - runtime adapter exposing project-owned helpers.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_runtime.py tests\test_qwen_runtime.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Local GuiVLAModel.from_pretrained Path

```text
Confirmed requirement:
  GuiVLAModel.from_pretrained should not use
  AutoModelForImageTextToText.from_pretrained.

  Even the convenience loading path should go through the project-owned local
  Qwen builder so the codebase has one explicit model construction boundary.

Implemented:
  GuiVLAModel.from_pretrained now:
    - rejects unsupported HuggingFace AutoModel kwargs;
    - requires local_files_only=True;
    - rejects device_map="auto" and complex HF device maps;
    - resolves dtype from explicit torch_dtype or local config.json;
    - constructs Qwen through build_local_qwen3_5_moe_from_model_path();
    - streams local safetensors shards with safe_open;
    - copies tensors into the constructed Qwen module before GUI vocab resize;
    - verifies unexpected, missing and shape-mismatched tensors instead of
      silently accepting a partial load.

  The loader prefers model.safetensors.index.json when available, so base Qwen
  shards are selected from the official weight map. Without an index, it falls
  back to all *.safetensors files in the model directory.

Current boundary:
  This removes the AutoModel construction/loading path from GuiVLAModel.

  The underlying transitional Qwen module class is still provided by
  transformers.models.qwen3_5_moe through the local builder. Replacing the
  actual layer class implementation remains a later stage.

Verification:
  Added a tiny local safetensors test showing that from_pretrained uses the
  local builder, loads saved base rows, and then preserves those rows through
  GUI vocab resize.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen_gui_vla.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_layerwise_forward.py tests\test_qwen_runtime.py -q
```

## 2026-06-19 Default GUI VLA Forward Uses Project Layerwise Path

```text
Confirmed requirement:
  GUI VLA default forward should not call self.qwen(...) and silently re-enter
  the underlying HuggingFace Qwen forward path.

  The training main path must converge on the project-owned layerwise forward
  because that path is where resident scheduling, local loss, local masks,
  continuous cache and future custom kernels are controlled.

Implemented:
  GuiVLAModel.forward now routes to:
    guipilot.training.layerwise_forward.gui_vla_layerwise_forward()

  It passes through:
    input_ids
    attention_mask
    labels
    openpilot_like history visual inputs
    Qwen native current image/video inputs
    logits_to_keep
    remaining runtime kwargs

  The previous eager prepare_inputs_embeds call was removed from
  GuiVLAModel.forward so visual memory encoding is not performed twice.

Boundary:
  This removes the default self.qwen(...) call from the GUI VLA wrapper.

  The underlying layer modules may still be transitional Qwen classes, but the
  top-level VLA forward surface now enters the project-controlled layerwise
  execution path by default.

Verification:
  Added a test with a fake Qwen module whose forward() raises immediately.
  GuiVLAModel.forward still produces logits/loss through layerwise forward,
  proving it does not call qwen.forward.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen_gui_vla.py tests\test_layerwise_forward.py
    .\.venv\Scripts\python.exe -m pytest tests\test_layerwise_forward.py tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_training_losses.py -q
```

## 2026-06-19 Local Qwen Model Class Boundary

```text
Confirmed requirement:
  The local Qwen construction path must not leave an easy fallback where code
  can call the underlying Qwen model directly and re-enter the original
  HuggingFace forward path.

Implemented:
  build_local_qwen3_5_moe_for_conditional_generation() now constructs a
  project-owned subclass boundary:
    GuiPilotQwen3_5MoeForConditionalGeneration

  The class currently inherits the transitional Qwen3_5Moe module structure so
  safetensors names, resident parameter paths and native visual helper methods
  remain compatible.

  Its direct forward() is disabled and raises:
    Direct Qwen forward is disabled in GuiPilot local Qwen

  This forces callers to use:
    GuiVLAModel.forward()
    gui_vla_layerwise_forward()

Boundary:
  This does not yet replace every Qwen layer math module with project-native
  implementations. It creates a project-owned class boundary and hard-blocks
  the main fallback path that would bypass resident scheduling, local loss,
  local masks and future local KV/cache logic.

Verification:
  Added tests that:
    - local builder returns GuiPilotQwen3_5MoeForConditionalGeneration;
    - parameter names still match expected Qwen safetensors paths;
    - direct model(input_ids=...) raises instead of running HF forward.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\__init__.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_layerwise_forward.py -q
```

## 2026-06-19 Transformers Qwen Transition Bridge Isolation

```text
Confirmed requirement:
  Remaining unavoidable Transformers Qwen imports should be isolated behind a
  clearly named transition bridge, not spread through local model construction
  code.

Implemented:
  Added:
    guipilot.models.qwen3_5_moe_hf_bridge

  The bridge is now the only production-code file that directly imports:
    transformers.models.qwen3_5_moe.configuration_qwen3_5_moe
    transformers.models.qwen3_5_moe.modeling_qwen3_5_moe

  qwen3_5_moe_local now depends on project-named bridge helpers:
    build_transformers_qwen3_5_moe_config()
    transformers_qwen3_5_moe_conditional_generation_base_class()

Boundary:
  This does not remove the transitional dependency yet.

  It makes the remaining dependency explicit and localized, so replacing the
  actual Qwen config/model class implementation later does not require hunting
  through training, VLA wrapper, safetensors, resident or runtime code.

Verification:
  Search after the change shows direct qwen3_5_moe Transformers imports only in
  the bridge file; the remaining test reference is an operator fallback string.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_hf_bridge.py guipilot\guipilot\models\qwen3_5_moe_local.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_layerwise_forward.py -q
```

## 2026-06-19 Qwen Layer Execution Runtime Boundary

```text
Confirmed requirement:
  Training code should not scatter direct calls to Qwen implementation details
  such as:
    text_model._update_linear_attn_mask()
    text_model.rotary_emb()
    decoder_layer(...)
    text_model.norm()

  These calls are part of the execution contract that future local Qwen layer,
  cache and custom-kernel implementations need to own.

Implemented:
  Extended guipilot.models.qwen3_5_moe_runtime with project-owned execution
  helpers:
    qwen_update_linear_attention_mask()
    qwen_rotary_position_embeddings()
    qwen_decoder_layer_forward()
    qwen_final_norm()
    qwen_layer_type()
    qwen_layer_types()

  require_qwen3_5_moe_runtime() now exposes these execution helpers along with
  cache/mask helpers.

  Updated:
    guipilot.training.layerwise_forward
    guipilot.training.qwen_window_training

  The ordinary layerwise forward path and the Qwen window training path now use
  runtime helpers for linear masks, RoPE generation, decoder layer forward,
  layer type collection and final norm.

Boundary:
  Profile-only code that intentionally expands a Qwen layer into norm,
  attention and MLP sub-stages is still explicit by design because it measures
  internal performance hotspots.

  The normal production execution route is now narrower: replacing Qwen layer
  execution behavior later can be done at the runtime helper boundary rather
  than by editing every training loop.

Verification:
  Added runtime helper tests for:
    - linear mask helper;
    - rotary position embedding helper;
    - decoder layer forward helper;
    - final norm helper;
    - runtime adapter exposing those helpers.

  Search after the change shows no remaining direct calls to:
    text_model._update_linear_attn_mask
    text_model.rotary_emb
    text_model.norm(
    direct layer(...) fallback in the normal Qwen training path

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_runtime.py guipilot\guipilot\training\layerwise_forward.py guipilot\guipilot\training\qwen_window_training.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Qwen Native Visual Runtime Boundary

```text
Confirmed requirement:
  Native Qwen visual and M-RoPE preparation must also pass through the project
  runtime boundary. The layerwise training path should not keep its own copied
  helper implementations for:
    Qwen image feature extraction
    Qwen video feature extraction
    placeholder mask computation
    Qwen native visual 3D position id computation
    native visual tower device placement

Implemented:
  Extended guipilot.models.qwen3_5_moe_runtime with:
    qwen_native_image_embeds()
    qwen_native_video_embeds()
    qwen_placeholder_mask()
    qwen_compute_3d_position_ids()
    qwen_ensure_native_visual_device()

  require_qwen3_5_moe_runtime() now exposes the native visual helpers along with
  the existing local mask and layer execution helpers.

  Updated guipilot.training.layerwise_forward so prepare_qwen_layerwise_inputs_embeds()
  calls the runtime helpers instead of keeping duplicate local implementations.

Boundary:
  The helpers still call transitional Qwen methods such as get_image_features(),
  get_video_features(), get_placeholder_mask() and compute_3d_position_ids().
  The important change is that these calls are now centralized in the runtime
  adapter, so future project-native visual tower / M-RoPE replacement does not
  require rewriting the training input-preparation path.

Verification:
  Added runtime tests that:
    - require_qwen3_5_moe_runtime() exposes the native visual helpers;
    - image/video helper outputs are aligned to inputs_embeds device and dtype;
    - placeholder mask and 3D position helper calls pass through the runtime
      boundary with the expected metadata.

  Search after the change shows layerwise_forward no longer defines the old
  _qwen_native_image_embeds / _qwen_native_video_embeds /
  _qwen_placeholder_mask / _ensure_qwen_native_visual_device helpers.

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_runtime.py guipilot\guipilot\training\layerwise_forward.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Local Qwen Config Ownership

```text
Confirmed requirement:
  Local Qwen construction should be controlled by project code rather than
  HuggingFace AutoConfig / AutoModel or the Qwen-specific HF config class.

Implemented:
  LocalQwen3_5MoeConfig, LocalQwen3_5MoeTextConfig and
  LocalQwen3_5MoeVisionConfig are now project-owned PretrainedConfig
  subclasses.

  load_qwen3_5_moe_config_from_local_json() now returns the project config
  directly. It no longer converts the JSON payload into
  transformers.models.qwen3_5_moe.configuration_qwen3_5_moe.Qwen3_5MoeConfig.

  Removed the old local_qwen3_5_moe_config_to_transformers() public export and
  removed the Qwen3_5MoeConfig import from the HF transition bridge.

  The remaining HF bridge now imports only the transitional model class:
    transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeForConditionalGeneration

  The project-owned dynamic subclass explicitly allows grouped_mm expert
  implementation selection. This avoids the HF source-code decorator heuristic
  rejecting the project subclass.

  Runtime dtype fields from local JSON are normalized for module construction:
    "bfloat16" -> torch.bfloat16
    "float16"  -> torch.float16
    "float32"  -> torch.float32

Boundary:
  This still uses the transitional HF Qwen model/layer classes as the bottom
  implementation. The config object, builder entry, direct forward policy,
  masks, loss, layerwise execution route and native visual preparation are now
  project-owned surfaces.

Verification:
  Search after the change shows no production import of:
    transformers.models.qwen3_5_moe.configuration_qwen3_5_moe
    Qwen3_5MoeConfig
    local_qwen3_5_moe_config_to_transformers

  Real local Qwen meta graph check passed against:
    C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B

  Result:
    config_class=LocalQwen3_5MoeConfig
    text_class=LocalQwen3_5MoeTextConfig
    vision_class=LocalQwen3_5MoeVisionConfig
    text_dtype=torch.bfloat16
    model_class=GuiPilotQwen3_5MoeForConditionalGeneration
    layers=40
    vision_depth=27
    first_layer=Qwen3_5MoeDecoderLayer

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\qwen3_5_moe_hf_bridge.py guipilot\guipilot\models\__init__.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
```

## 2026-06-19 Local Qwen Top-Level Model Ownership

```text
Confirmed requirement:
  The project should not depend on the HuggingFace Qwen top-level
  ForConditionalGeneration wrapper. That class contains forward/generation
  policy that the GUI VLA training path must not accidentally re-enter.

Implemented:
  Added project-owned top-level model classes:
    GuiPilotQwen3_5MoeModel
    GuiPilotQwen3_5MoeForConditionalGeneration

  build_local_qwen3_5_moe_for_conditional_generation() now returns the project
  class directly instead of dynamically subclassing HF
  Qwen3_5MoeForConditionalGeneration.

  GuiPilotQwen3_5MoeModel owns the current training-facing top-level behavior:
    - model.visual
    - model.language_model
    - get_input_embeddings()
    - get_image_features()
    - get_video_features()
    - get_placeholder_mask()
    - get_rope_index()
    - compute_3d_position_ids()

  GuiPilotQwen3_5MoeForConditionalGeneration owns:
    - model
    - lm_head
    - get_input_embeddings()
    - resize_token_embeddings()
    - disabled direct forward()

  GuiPilotQwen3_5MoeModel.forward() is also disabled. Training must enter
  through GuiVLAModel.forward() / gui_vla_layerwise_forward(), not through the
  root Qwen model wrapper.

  resize_token_embeddings() preserves meta-device construction semantics. If
  the old embedding is on meta, the resized embedding/lm_head are also created
  on meta and no real large tensor is allocated.

  The HF transition bridge now exposes only the current bottom block classes:
    Qwen3_5MoeTextModel
    Qwen3_5MoeVisionModel

Boundary:
  The project still borrows the Qwen text and native visual block
  implementations for now. The top-level model shell, direct-forward policy,
  native visual preparation, M-RoPE helper and vocab resize behavior are now
  project-owned.

Verification:
  Search after the change shows no bridge import of:
    Qwen3_5MoeForConditionalGeneration

  Real local Qwen meta graph check passed against:
    C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B

  Result:
    model_class=GuiPilotQwen3_5MoeForConditionalGeneration
    root_class=GuiPilotQwen3_5MoeModel
    layers=40
    vision_depth=27
    first_layer=Qwen3_5MoeDecoderLayer
    first_param=model.visual.patch_embed.proj.weight
    embedding=torch.Size([248320, 2048])
    lm_head=torch.Size([248320, 2048])

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\qwen3_5_moe_hf_bridge.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Local Qwen Text Container Ownership

```text
Confirmed requirement:
  The Qwen text-model container should be project-owned so resident scheduling,
  KV cache, continuous batch and layerwise training can attach to a stable local
  module graph instead of a HuggingFace TextModel wrapper.

Implemented:
  Added:
    GuiPilotQwen3_5MoeTextModel

  The local text container owns:
    - embed_tokens
    - layers
    - norm
    - rotary_emb
    - gradient_checkpointing flag
    - _update_linear_attn_mask()
    - disabled direct forward()

  GuiPilotQwen3_5MoeModel now constructs:
    self.language_model = GuiPilotQwen3_5MoeTextModel(config.text_config)

  The HF transition bridge no longer imports:
    Qwen3_5MoeTextModel

  It now imports only the bottom text building blocks still being migrated:
    Qwen3_5MoeDecoderLayer
    Qwen3_5MoeRMSNorm
    Qwen3_5MoeTextRotaryEmbedding

Boundary:
  Individual decoder-layer math, RMSNorm math and RoPE implementation are still
  transitional. The text model container and all paths inspected by resident
  scheduling now belong to the project.

Verification:
  Search after the change shows no bridge import of:
    Qwen3_5MoeTextModel

  Real local Qwen meta graph check passed against:
    C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B

  Result:
    model_class=GuiPilotQwen3_5MoeForConditionalGeneration
    root_class=GuiPilotQwen3_5MoeModel
    text_class=GuiPilotQwen3_5MoeTextModel
    layers=40
    vision_depth=27
    first_layer=Qwen3_5MoeDecoderLayer
    first_param=model.visual.patch_embed.proj.weight
    embedding=torch.Size([248320, 2048])
    lm_head=torch.Size([248320, 2048])

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\qwen3_5_moe_hf_bridge.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Local Qwen Native Visual Container Ownership

```text
Confirmed requirement:
  The Qwen native visual tower should be a project-owned container. The
  training path must not rely on HuggingFace Qwen3_5MoeVisionModel as a black
  box because resident scheduling, native image/video feature extraction, future
  KV/cache metadata, and custom visual-token handling need stable local module
  ownership.

Implemented:
  Added:
    GuiPilotQwen3_5MoeVisionModel

  The local native visual container owns:
    - patch_embed
    - pos_embed
    - rotary_pos_emb
    - blocks
    - merger
    - spatial_merge_size / patch_size / spatial_merge_unit
    - dtype property
    - gradient_checkpointing flag
    - local forward(hidden_states, grid_thw, **kwargs)

  GuiPilotQwen3_5MoeModel now constructs:
    self.visual = GuiPilotQwen3_5MoeVisionModel(config.vision_config)

  GuiPilotQwen3_5MoeModel.get_image_features() and get_video_features() now call
  the project-owned visual container and only keep the bottom visual block math
  as a transitional dependency.

  The HF transition bridge no longer imports:
    Qwen3_5MoeVisionModel

  It now imports only the bottom visual building blocks still being migrated:
    Qwen3_5MoeVisionPatchEmbed
    Qwen3_5MoeVisionRotaryEmbedding
    Qwen3_5MoeVisionBlock
    Qwen3_5MoeVisionPatchMerger

Boundary:
  The native visual container, feature extraction split logic, and module graph
  ownership are now local. Individual visual block math, patch embedding,
  rotary embedding, and patch merger kernels remain transitional HF bottom
  blocks until the project has its own optimized implementations.

Verification:
  Search after the change shows no bridge import of:
    Qwen3_5MoeVisionModel

  Unit coverage added:
    - project local Qwen class keeps visual attribute path
    - direct Qwen forward remains disabled
    - native visual container can encode a tiny image and returns pooler output

  Real local Qwen meta graph check passed against:
    C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B

  Result through GuiVLAModel.from_config_on_meta:
    model_class=GuiPilotQwen3_5MoeForConditionalGeneration
    root_class=GuiPilotQwen3_5MoeModel
    text_class=GuiPilotQwen3_5MoeTextModel
    vision_class=GuiPilotQwen3_5MoeVisionModel
    layers=40
    vision_depth=27
    first_layer=Qwen3_5MoeDecoderLayer
    first_visual_block=Qwen3_5MoeVisionBlock
    first_param=model.visual.patch_embed.proj.weight
    visual_patch=torch.Size([1152, 3, 2, 16, 16])
    embedding=torch.Size([252926, 2048])
    lm_head=torch.Size([252926, 2048])

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py guipilot\guipilot\models\qwen3_5_moe_hf_bridge.py guipilot\guipilot\models\qwen3_5_moe_runtime.py guipilot\guipilot\training\layerwise_forward.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```

## 2026-06-19 Local Qwen Model Implementation Ownership

```text
Confirmed requirement:
  The training project should own the Qwen3.6 GUI VLA model implementation
  instead of constructing or forwarding through HuggingFace Qwen model classes.
  This is required so resident scheduling, KV-cache, continuous batch,
  H2D/D2H transfer, operator enforcement and future custom training kernels can
  be modified in project code without chasing upstream Qwen container internals.

Implemented:
  Removed the transitional qwen3_5_moe_hf_bridge module.

  Production code no longer imports:
    transformers.models.qwen3_5_moe

  Project-owned Qwen modules now include:
    LocalQwen3_5MoeConfig
    LocalQwen3_5MoeTextConfig
    LocalQwen3_5MoeVisionConfig
    GuiPilotQwen3_5MoeForConditionalGeneration
    GuiPilotQwen3_5MoeModel
    GuiPilotQwen3_5MoeTextModel
    GuiPilotQwen3_5MoeDecoderLayer
    GuiPilotQwen3_5MoeGatedDeltaNet
    GuiPilotQwen3_5MoeAttention
    GuiPilotQwen3_5MoeSparseMoeBlock
    GuiPilotQwen3_5MoeTopKRouter
    GuiPilotQwen3_5MoeExperts
    GuiPilotQwen3_5MoeMLP
    GuiPilotQwen3_5MoeRMSNorm
    GuiPilotQwen3_5MoeRMSNormGated
    GuiPilotQwen3_5MoeTextRotaryEmbedding
    GuiPilotQwen3_5MoeVisionModel
    GuiPilotQwen3_5MoeVisionPatchEmbed
    GuiPilotQwen3_5MoeVisionRotaryEmbedding
    GuiPilotQwen3_5MoeVisionAttention
    GuiPilotQwen3_5MoeVisionMLP
    GuiPilotQwen3_5MoeVisionBlock
    GuiPilotQwen3_5MoeVisionPatchMerger

  The local implementation preserves Qwen-compatible parameter paths such as:
    model.language_model.layers.N.linear_attn.*
    model.language_model.layers.N.self_attn.*
    model.language_model.layers.N.mlp.experts.*
    model.visual.blocks.N.*
    model.visual.patch_embed.*
    lm_head.weight

  Local from_pretrained / from_config_on_meta now construct this project-owned
  module graph directly from local config.json and safetensors. The direct Qwen
  forward methods remain disabled; training and inference must enter through the
  GUI VLA layerwise/runtime path.

Boundary:
  The project still reuses generic ecosystem utilities and kernels:
    - transformers PretrainedConfig protocol
    - transformers ACT2FN activation map
    - transformers ALL_ATTENTION_FUNCTIONS attention dispatch
    - transformers use_experts_implementation grouped-mm dispatch
    - transformers vision_utils position/grid helpers
    - causal-conv1d optional fast path
    - flash-linear-attention optional gated-delta fast path

  These are utilities/operator dispatch points, not HuggingFace Qwen model
  containers. Production training remains responsible for requiring the fast
  operator stack and failing loudly when required kernels are unavailable.

Verification:
  Search after the change shows no production import of:
    transformers.models.qwen3_5_moe
    qwen3_5_moe_hf_bridge

  Real local Qwen meta graph check passed against:
    C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B

  Result through GuiVLAModel.from_config_on_meta:
    model_class=GuiPilotQwen3_5MoeForConditionalGeneration
    root_class=GuiPilotQwen3_5MoeModel
    text_class=GuiPilotQwen3_5MoeTextModel
    vision_class=GuiPilotQwen3_5MoeVisionModel
    layers=40
    vision_depth=27
    first_layer=GuiPilotQwen3_5MoeDecoderLayer
    first_linear_attn=GuiPilotQwen3_5MoeGatedDeltaNet
    first_moe=GuiPilotQwen3_5MoeSparseMoeBlock
    first_visual_block=GuiPilotQwen3_5MoeVisionBlock
    first_visual_attn=GuiPilotQwen3_5MoeVisionAttention
    first_param=model.visual.patch_embed.proj.weight
    visual_patch=torch.Size([1152, 3, 2, 16, 16])
    embedding=torch.Size([252926, 2048])
    lm_head=torch.Size([252926, 2048])

  Passed:
    .\.venv\Scripts\python.exe -m py_compile guipilot\guipilot\models\qwen3_5_moe_local.py tests\test_qwen_local_model.py
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py -q
    .\.venv\Scripts\python.exe -m pytest tests\test_qwen_local_model.py tests\test_qwen_runtime.py tests\test_layerwise_forward.py tests\test_qwen_window_training.py -q
```
## 2026-06-20 LoRA resident training strategy update

The Windows layer-rotation training strategy is no longer the production
training target. Rotating and prefetching the full Qwen backbone remains useful
for forward/backward compute, but the backbone base parameters must be frozen
and must not be updated through layer-window gradient buckets.

Confirmed production strategy:

- Qwen main-backbone base parameters are frozen.
- Main-backbone parameters are still stored on host as bf16 and are still
  materialized/evicted through the resident parameter prefetch path for compute.
- The main-backbone gradient bucket design is canceled for production training.
- Trainable adaptation is provided by resident LoRA parameters.
- LoRA is attached only to non-MoE qkv projection paths:
  - full attention: q_proj, k_proj, v_proj;
  - linear attention: in_proj_qkv.
- LoRA is not attached to MoE experts, shared experts, routers, MLP projections,
  output projections, embeddings, lm_head, or visual modules.
- CLI and GUI must expose the LoRA rank. The production default rank targets
  roughly the same parameter scale as the Qwen non-MoE attention qkv projection
  weights, about 1.28B LoRA parameters on the 35B-A3B Qwen3.6 config.
- LoRA parameters, resident non-backbone parameters, and their gradients stay
  resident on GPU.
- CPU memory remains responsible for optimizer state and trainable master
  parameters.
- Frozen backbone host parameters are bf16.
- Trainable resident parameters, optimizer m/v, and CPU gradient staging are
  fp32.
- Pinned host memory priority:
  1. trainable resident parameter gradients;
  2. frozen backbone bf16 host parameters as much as the OS pinned-memory budget
     allows.

Implementation direction:

- Production training should set requires_grad only for resident LoRA and
  resident non-backbone parameters.
- The Qwen layer execution path should run all layers as frozen base compute,
  while LoRA branches receive gradients through the normal autograd graph.
- Metrics must not keep layer-window compatibility fields. Production metrics
  should describe LoRA/resident training segments and frozen-backbone resident
  chunks directly.

## 2026-06-20 Legacy training code cleanup

After switching the production trainer to frozen Qwen backbone + resident LoRA
and resident non-backbone training, the old layer-window gradient-update code
must not remain as an alternative production path.

Cleanup completed:

- Removed old standalone trainer modules:
  - `training/gradient_bucket.py`
  - `training/windowed_trainer.py`
  - `training/layerwise_window_trainer.py`
  - `training/optimizer.py`
- Removed the old tests for those paths:
  - `tests/test_gradient_bucket.py`
  - `tests/test_windowed_trainer.py`
  - `tests/test_layerwise_window_trainer.py`
  - `tests/test_window_optimizer.py`
- Removed public exports for:
  - `train_qwen_window`
  - `train_qwen_schedule`
  - `build_qwen_schedule_resume_plan`
  - `set_trainability_for_layer_window`
  - old windowed/tiny trainer helpers
  - old main-backbone gradient bucket classes
- Removed old CLI modes `train-window` and `train-schedule`.
- Removed `gradient_bucket_layers` from production schedule config and tests.
- Removed runtime wiring for `gradient_capture`, `gradient_slots`,
  `captured_gradient_async`, and old CPU/GPU main-backbone gradient buckets.
- Removed the old lightweight/tiny training fallback path:
  - deleted `training/trainer.py`;
  - removed tiny supervised trainer exports from `training.__init__`;
  - removed the lightweight fallback branch from `GuiVLAModel.forward`;
  - removed `tests/tiny_vla.py` and tests that depended on that substitute
    model instead of the production Qwen runtime.
- `LayerParameterTransferPool` remains because frozen Qwen backbone compute still
  needs host-to-device resident parameter transfer.
- The current production CLI remains:
  - `production-session-inspect`
  - `production-session-train`
  - `dataset-inspect`

Verification after cleanup:

- Old-code keyword scan over `guipilot`, `tests`, and `scripts` returned no
  matches for the removed trainer/bucket entry points.
- Full pytest passed after the cleanup.

## 2026-06-20 Remove HF attention dispatch fallback

The local Qwen3.5/3.6 MoE implementation must not route full attention through
HuggingFace `ALL_ATTENTION_FUNCTIONS.get_interface`.

Confirmed production rule:

- Text full attention calls `flash_attn.flash_attn_func` directly when there is
  no padding mask.
- Text full attention calls `flash_attn.flash_attn_varlen_func` directly when a
  2D padding mask is present.
- Qwen native visual attention continues to call `flash_attn_varlen_func`
  directly for packed visual tokens.
- The local runtime no longer builds or accepts eager/additive 4D attention
  masks for Qwen full attention.
- Linear attention construction fails if `causal-conv1d` or
  `flash-linear-attention` gated-delta symbols are missing; local torch fallback
  functions were removed.
- Operator-path checks now validate direct third-party symbols instead of the HF
  attention registry.

Verification:

- `python -m py_compile` passed for the local Qwen model, runtime helper, and
  operator stack files.
- `pytest tests/test_qwen_runtime.py tests/test_training_operators.py -q`
  passed.
- `pytest tests/test_qwen_local_model.py -q` passed.
- Direct CUDA smoke for text full attention passed for both no-mask
  `flash_attn_func` and 2D-padding-mask `flash_attn_varlen_func` forward/backward
  paths.

## 2026-06-21 Restore module-owned forward boundaries

The local Qwen modules should own their normal `forward` methods. Disabling
`forward` at the module boundary made source reading and debugging confusing,
because some computation lived inside modules while the top-level model forward
was externally reimplemented.

Confirmed boundary:

- `GuiPilotQwen3_5MoeTextModel.forward` owns the normal text-backbone path:
  embedding, position splitting, full/linear masks, decoder layer execution, and
  final norm.
- `GuiPilotQwen3_5MoeModel.forward` owns the normal Qwen native text/image/video
  path and delegates to the text model.
- `GuiPilotQwen3_5MoeForConditionalGeneration.forward` owns lm_head projection
  and ordinary causal LM loss.
- `GuiVLAModel.forward` still owns GUI-specific input construction, including
  openpilot_like historical visual memory.
- Non-resident GUI VLA forward delegates to the local Qwen module forward after
  it has constructed GUI-specific embeddings.
- Resident training keeps the existing explicit per-layer management path so
  resident materialization, cache handling, and profiling semantics are not
  changed.

Verification:

- `python -m py_compile guipilot/guipilot/models/qwen3_5_moe_local.py
  guipilot/guipilot/models/qwen_gui_vla.py` passed.
- `pytest tests/test_qwen_local_model.py tests/test_gui_vla_forward.py -q`
  passed.
- `pytest tests/test_qwen_runtime.py tests/test_training_operators.py
  tests/test_qwen_window_training.py tests/test_continuous_batch.py -q`
  passed.

## 2026-06-21 Hard-code local Qwen production operator backends

The local Qwen3.5/3.6 MoE builder no longer exposes attention or expert backend
strings as caller-facing configuration.

Confirmed rule:

- `build_local_qwen3_5_moe_from_model_path` and
  `load_qwen3_5_moe_config_from_local_json` do not accept
  `attn_implementation` or `experts_implementation`.
- `GuiVLAModel.from_pretrained` and `GuiVLAModel.from_config_on_meta` do not
  accept an attention backend argument.
- Local Qwen config objects still export `_attn_implementation` and
  `_experts_implementation`, but those fields are internal hard constraints:
  `flash_attention_2` and `grouped_mm`.
- The runtime mask path only accepts `flash_attention_2`; future or placeholder
  backend names are not treated as valid until the project explicitly validates
  them.
- Tests should not express `eager` as a valid construction-time option for the
  production local Qwen model.

## 2026-06-21 Remove legacy train-window schedule semantics

The production trainer now follows the frozen-backbone + resident LoRA +
resident non-backbone strategy only. The previous layer train-window schedule is
not a supported compatibility path.

Confirmed cleanup:

- `TrainingScheduleConfig` no longer exposes `train_layer_window_size` or
  `train_layer_window_steps`.
- The schedule config keeps only resident/prefetch controls needed for frozen
  backbone compute:
  - `gpu_resident_chunk_layers`;
  - `checkpoint_recompute_layers`;
  - `h2d_prefetch_distance_layers`.
- The Qwen production schedule no longer rotates train windows. It splits work
  only on remaining steps, epoch boundaries, and fixed-step full-save
  boundaries.
- Old per-window checkpoint/resume code was deleted:
  - `training/qwen_window_checkpoint.py`;
  - `tests/test_qwen_window_checkpoint.py`.
- CLI no longer accepts or validates:
  - `--train-window-index`;
  - `--train-window-count`;
  - `--checkpoint-interval`;
  - `--checkpoint-keep-last`;
  - Qwen `schedule-inspect` mode.
- Live runtime no longer exposes `qwen_window_size`; the parameter is now named
  `qwen_resident_chunk_layers` / `--qwen-resident-chunk-layers`.
- Metrics now report LoRA/resident training segments and frozen-backbone
  resident chunks, not train-window indices or window-local losses.
- Fixed-step full checkpoints remain the production resume boundary. Resume
  uses completed epoch count plus current epoch step, not global step arithmetic
  and not old train-window state.

Verification:

- `python -m py_compile` passed for:
  - `training/schedule.py`;
  - `training/qwen_lora_resident_training.py`;
  - `training/cli.py`;
  - `training/__init__.py`;
  - `inference/runtime_models.py`;
  - `scripts/gui_recorder_app.py`.
- `pytest tests/test_training_schedule.py tests/test_training_metrics.py
  tests/test_resident_window.py tests/test_qwen_lora_resident_training.py
  tests/test_training_cli.py tests/test_production_checkpoint.py -q` passed.
- `pytest tests/test_run_gui_agent_live.py tests/test_training_schedule.py
  tests/test_training_metrics.py tests/test_resident_window.py
  tests/test_qwen_lora_resident_training.py tests/test_training_cli.py
  tests/test_production_checkpoint.py -q` passed after the runtime argument
  rename.
- Old public API keyword scan over `guipilot`, `scripts`, and `tests` now only
  finds negative assertions and resident-manager internal naming; no production
  train-window CLI or checkpoint path remains.
- The production trainer module itself was renamed from
  `training/qwen_window_training.py` to
  `training/qwen_lora_resident_training.py`.

## 2026-06-23 Megatron-style continuous bucket transfer target

The LoRA production trainer must not treat frozen Qwen backbone materialization
as a per-layer lazy safetensors operation. A measured `materialize` stage around
0.5s for one Qwen layer is not an acceptable pure H2D number: a single 35B-A3B
layer is about 1.56-1.57GiB bf16, so 0.5s means only about 3GiB/s effective
throughput and indicates Python / safetensors / pageable copy / scheduling
overhead in the path.

Confirmed production target:

- Follow the Megatron-style model more strictly:
  - load frozen backbone bf16 parameters into startup-time CPU continuous
    parameter buckets;
  - expose model parameters as views into those bucket storages;
  - traverse buckets with a rolling H2D chain rather than rebuilding CPU stores
    or materializing by safetensors shard during each step;
  - keep the GPU resident budget as a hard cap for how many bucket slots may be
    live, but do not make layer count the primary transfer unit.
- Trainable parameters are resident GPU parameters:
  - LoRA qkv adapters;
  - Qwen native visual tower;
  - openpilot_like visual encoder and bridge;
  - lm_head, embedding, final norm, and other non-backbone trainable modules.
- Estimated trainable scale is about 3B parameters. CPU budget should be planned
  at roughly:
  - trainable fp32 master parameters;
  - trainable fp32 Adam m/v state;
  - trainable bf16 gradient staging;
  - frozen backbone bf16 parameter buckets.
  This is expected to be about 100GB order-of-magnitude host memory, not a small
  resident optimizer path.
- Pinned memory allocation policy:
  - use the practical Windows/CUDA pinned-memory upper limit;
  - first reserve required trainable gradient D2H staging;
  - then reserve required H2D staging buffers;
  - use the remaining pinned budget for frozen backbone bf16 parameter buckets;
  - pageable frozen buckets must pass through pinned staging before H2D.
- Transfer throughput target:
  - pageable host path should be treated as roughly 15GB/s order-of-magnitude;
  - pinned host path should be treated as roughly 50GB/s order-of-magnitude;
  - measured effective H2D must be reported against transferred bucket bytes, so
    slow Python or safetensors work cannot be hidden inside "H2D" timing.
- The implementation must reduce Python interpreter involvement in the hot
  training step:
  - no per-step safetensors reopen/reload for frozen backbone;
  - no per-step reconstruction of CPU master stores;
  - no layer-window training code path;
  - transfer scheduling should be bucket-chain based and asynchronous where CUDA
    stream semantics allow it.
- Validation must include both:
  - startup memory accounting for frozen bucket store, trainable CPU master,
    optimizer state, gradient staging, and pinned allocation;
  - steady-step timing that separates bucket H2D bytes/seconds from compute,
    backward, optimizer, and D2H.

## 2026-06-23 LoRA resident transfer tuning result

Short production-session CLI measurements used:

- sessions: `D:\dnf-session` and `D:\dnf-session2`;
- supervision policy: `keyframes`;
- sample limit: `1`;
- steps: `2`;
- context: `max_context_tokens=2048`;
- test LoRA rank: `64`;
- checkpoint saving disabled.

Confirmed implementation details:

- Frozen Qwen backbone is loaded once at startup into contiguous CPU parameter
  buckets and reused by the resident manager. The hot step must not reopen
  safetensors or rebuild a per-step CPU store.
- The runtime H2D unit is a parameter bucket, not a layer. Current Qwen layers
  may require multiple buckets; measured worst case is 4 buckets per layer.
- Checkpoint recompute span must be capped by bucket pressure:
  `resident_bucket_slots // max_buckets_per_layer`.
  With 8 resident bucket slots and 4 buckets per layer, the safe recompute span
  is 2 layers, not 4.
- Grad recompute bucket lifetime is now controlled by module backward hooks:
  during checkpoint recompute, bucket slots are kept after forward and released
  when the module backward hook confirms that bucket is no longer needed.
- Backward hook release must not trigger forward-style prefetch. Prefetch after
  backward release can refill the ring with buckets that the completed forward
  will never use, causing deadlock.

Measured tuning results:

- Previous hot step baseline after CPU Adam/foreach copy optimization:
  about `11.42s` per hot step, process peak about `21.31GiB`.
- Checkpoint recompute by bucket pressure (`checkpoint_recompute_layers=2`)
  reduced the hot step to about `10.79s`.
- Raising resident parameter slots from 8GiB to 12GiB did not improve hot-step
  time; hot step measured about `11.23s`, with process peak about `25.34GiB`.
  Current default should remain 8GiB resident bucket budget unless a later
  workload shows real overlap benefit.
- Raising frozen pinned host parameter budget from 48GiB to 56GiB reduced hot
  step to about `9.89s`.
- Raising frozen pinned host parameter budget to 64GiB was stable on the current
  machine. Actual applied frozen pinned parameters were about `60.7GiB`, with
  about `2.0GiB` still pageable. Hot step measured about `9.09s`; process peak
  stayed about `21.34GiB`.
- Reducing CPU Adam chunk size from `16,777,216` to `8,388,608` elements did
  not improve the resident optimizer stage. Hot step measured about `9.46s`,
  and `cpu_adam` remained about `2.18s`. Keep the 16M default; further Adam
  improvement should come from a lower-level fused/contiguous optimizer state
  implementation rather than smaller Python-scheduled chunks.

Current default decision:

- Use `DEFAULT_AUTO_PINNED_HOST_PARAM_BYTES = 64GiB`.
- Keep `DEFAULT_AUTO_RESIDENT_PARAMETER_BYTES = 8GiB`.
- Reserve at least `9GiB` pinned memory for resident trainable gradient staging
  before assigning remaining pinned memory to frozen backbone buckets.

Latest hot-step profile at pinned-host 64GiB:

- `train_step_seconds`: about `9.09s`;
- `backbone_forward`: about `3.51s`;
- `backbone.nograd.materialize`: about `1.46s`;
- `backbone.grad.materialize`: about `1.48s`;
- `backward`: about `2.38s`;
- `resident_non_backbone_optimizer`: about `2.92s`;
- `cpu_adam`: about `2.20s`;
- `reload_h2d`: about `0.57s`;
- `grad_d2h`: about `0.15s`.

Remaining optimization priority:

- The dominant irreducible-looking cost is still repeated frozen-backbone H2D
  caused by activation checkpointing. To reach the 5s target, the next
  optimization must reduce one of:
  - no-grad checkpoint forward compute/materialize;
  - backward materialize;
  - CPU Adam resident update.
- Disabling checkpoint without a saved-tensor bucket-token mechanism is not
  allowed, because forward would need too many bucket slots alive until
  backward. A future implementation may add true saved-tensor bucket tokens or
  a lower-level C++/CUDA resident scheduler.

## 2026-06-23 Resident Transfer Optimization Direction

Confirmed optimization scope:

- Pinned memory priority is now:
  1. resident trainable bf16 gradient receive buffers;
  2. resident trainable bf16 H2D reload staging buffers;
  3. frozen-backbone H2D staging buckets;
  4. remaining pinned budget for frozen-backbone host parameter buckets.
- Resident trainable gradients should D2H as bf16, not fp32. CPU AdamW may cast
  each chunk to fp32 scratch during update, but PCIe/D2H traffic must keep the
  original bf16 width.
- Resident trainable parameter reload should not H2D fp32 master tensors
  directly. CPU fp32 master parameters are first cast into pinned bf16 staging
  buffers; H2D then transfers bf16 bytes into resident GPU parameters.
- Frozen backbone remains bf16 in CPU bucket storage and GPU resident bucket
  storage. It continues to use bucket-level H2D and pinned host buckets where
  budget allows.
- Gradient accumulation is a production performance lever. Multiple
  micro-batches can accumulate gradients on resident GPU trainable parameters;
  D2H, CPU AdamW, and H2D reload occur only at the accumulation boundary.
- Reported throughput should include both:
  - optimizer step time for one full update;
  - average sample time, e.g. `micro_batch_size=4` and
    `gradient_accumulation_steps=4` means one update covers 16 samples.

Implementation note:

- This follows the Megatron-style split between compute dtype model weights and
  fp32 master/optimizer state. The current project still uses Python-level
  foreach copies for resident trainable parameter staging; a later lower-level
  C++/CUDA path can replace the same staging buffers without changing training
  semantics.
- Startup validation showed that pinning the whole frozen backbone
  (`~62.7GiB`) before allocating H2D staging can starve CUDA pinned-memory
  allocation. The automatic frozen host parameter cap is therefore tightened to
  `60GiB` so bf16 gradient/reload staging remains the first priority.

Validation run after implementation:

- Test runs used `lora_rank=64`, `max_context_tokens=2048`, no checkpoint save,
  and session data from `D:\dnf-session` plus `D:\dnf-session2`.
- Throughput statistics below exclude the first cold-start / prefix-replay step.
  The first step is useful for startup diagnostics but must not be used as the
  steady-state training speed baseline.
- `micro_batch=1`, `gradient_accumulation_steps=2`:
  - warm steps: 3 steps / 3 samples / 2 updates;
  - warm average training time about `9.10s/sample`;
  - warm average training time about `13.66s/update`;
  - update boundary D2H about `0.056s`, CPU Adam about `3.15s`, reload H2D
    about `0.37s`;
  - process peak about `24.24GiB`.
- `micro_batch=2`, `gradient_accumulation_steps=2`:
  - warm steps: 3 steps / 6 samples / 2 updates;
  - warm average training time about `5.04s/sample`;
  - warm average training time about `15.11s/update`;
  - update boundary D2H about `0.067s`, CPU Adam about `3.68s`, reload H2D
    about `0.34s`;
  - process peak about `28.33GiB`.
- `micro_batch=2`, `gradient_accumulation_steps=4`:
  - warm steps: 3 steps / 6 samples / 1 update;
  - warm average training time about `5.05s/sample`;
  - warm average training time about `30.29s/update`;
  - update boundary D2H about `0.068s`, CPU Adam about `5.73s`, reload H2D
    about `1.15s`;
  - process peak about `28.33GiB`.
- `micro_batch=4`, `gradient_accumulation_steps=2` does not currently fit the
  32GiB GPU at this context/profile. The failed run needed about `1.69GB` extra
  resident materialization while global free memory was about `1.36GB`.

Current stable tuning point:

- Use `micro_batch=2` as the current GPU-safe batch ceiling.
- Use `gradient_accumulation_steps=4` when maximizing average sample
  throughput is more important than frequent parameter updates.
- Use `gradient_accumulation_steps=2` when more frequent updates and clearer
  short-run loss movement are desired.

## 2026-06-23 CPU AdamW Bottleneck Follow-up

Confirmed after focused benchmark:

- The observed CPU AdamW cost is not from scalar arithmetic throughput. It is
  dominated by memory traffic and tensor scheduling overhead.
- A C++ extension prototype was added for the production dtype pattern:
  `bf16 gradient + fp32 master parameter + fp32 Adam m/v`.
- The prototype includes a fused C++ update and a vectorized `at::vec` variant.
  On a 128M-parameter hot benchmark, the fused/vectorized path was slower than
  the existing PyTorch foreach/chunk path:
  - existing Python/PyTorch path: about `0.26s` hot time;
  - fused vector C++ path: about `0.43s` hot time.
- Therefore the fused CPU AdamW extension must not be enabled by default.
  It is gated behind `GUIPILOT_CPU_ADAMW_FUSED=1` for future experiments only.

Next optimization direction:

- Do not keep optimizing the Adam formula as isolated C++ scalar/vector code
  until profiling shows a clear win.
- The next real target is continuous-buffer optimizer layout:
  - fp32 master parameters already use `CpuMasterParameterStore` buckets;
  - Adam `exp_avg` / `exp_avg_sq` should be bucketed with the same execution
    order;
  - resident bf16 gradient receive buffers should be bucketed instead of being
    separate per-parameter tensors;
  - resident bf16 H2D reload staging should also be bucketed.
- Once gradients, master params, moments, and reload staging are bucket-aligned,
  CPU AdamW can update large contiguous spans with fewer Python calls and fewer
  small-tensor foreach entries. This matches the intended Megatron-style memory
  layout more closely than only fusing the per-element formula.

## 2026-06-23 CPU AdamW Bucket-Aligned State Result

Implemented resident trainable optimizer state alignment:

- CPU AdamW `exp_avg` and `exp_avg_sq` now share the same parameter bucket
  order as the fp32 CPU master parameter store.
- Resident bf16 gradient receive buffers are allocated as bucket-aligned
  contiguous CPU storages, then exposed as per-parameter tensor views.
- Resident bf16 reload staging buffers use the same bucket-aligned allocation
  pattern.
- CPU AdamW can consume a whole gradient bucket when a bucket is composed of
  many small tensors. Large tensor buckets still fall back to the existing
  per-parameter parallel path, because synthetic tests showed whole-bucket
  single-thread update is slower for large matrix buckets.
- The experimental C++ fused AdamW extension remains disabled by default. It is
  only enabled by `GUIPILOT_CPU_ADAMW_FUSED=1`, because the local hot benchmark
  showed it slower than the PyTorch chunk path.

Focused validation:

- Unit tests:
  - `python -m pytest tests/test_cpu_adamw.py tests/test_qwen_lora_resident_training.py -q`
  - result: `61 passed`.
- Synthetic optimizer benchmark:
  - many small tensors (`512 x 32768` elements): bucket path about `0.023s`
    hot, plain per-parameter path about `0.072s`;
  - larger tensors (`256 x 262144` elements): heuristic falls back to
    per-parameter parallel path, about `0.064s` hot.

Short production-session validation:

- command shape:
  - sessions: `D:\dnf-session` and `D:\dnf-session2`;
  - `supervision_policy=keyframes`;
  - `lora_rank=64`;
  - `max_context_tokens=2048`;
  - checkpoint saving disabled by `full_save_interval_steps=0`.
- `micro_batch=2`, `gradient_accumulation_steps=4` did not complete in the
  current desktop/GPU environment. It OOMed in `loss_forward` after two
  profiled steps, while `lpminer.exe` was present on the GPU. The partial run
  therefore is only evidence that this environment was not stable for the old
  `mb=2` comparison point at that moment.
- `micro_batch=1`, `gradient_accumulation_steps=4` completed 5 profiled steps:
  - metrics path:
    `D:\openpilot-like-gui-train\cli-lora-bucketaligned-mb1ga4-20260623_182109\metrics.jsonl`;
  - losses:
    `[11.8387, 13.5988, 14.4927, 13.1653, 12.8176]`;
  - update-boundary CPU AdamW: about `3.07s` to `3.08s`;
  - update-boundary gradient D2H: about `0.068s`;
  - update-boundary reload H2D: about `0.346s` to `0.350s`;
  - resident optimizer total: about `3.49s` to `3.50s`;
  - process peak: about `25.9GiB`.

Interpretation:

- Bucket-aligned state improves the pathological many-small-tensor optimizer
  case, but it does not materially reduce the production resident optimizer
  update. The production trainable set is dominated by large tensors, where the
  previous parallel per-parameter update was already close to the better path.
- Current remaining wall-clock bottleneck is not CPU AdamW. In the successful
  `mb=1,ga=4` run, profiled steps were dominated by:
  - backbone forward;
  - backbone backward;
  - loss forward on longer suffix/prefix states.
- Further speed work should return to model execution and resident bucket
  scheduling: reduce repeated no-grad checkpoint forward, reduce backward
  materialization pressure, and investigate why full/linear attention compute
  time rises sharply under the current desktop GPU load.

## 2026-06-23 Large LoRA Resident Budget Restart

User request:

- Stop the previous long training run.
- Increase LoRA size to the about-1B-parameter class.
- Reduce maximum resident frozen-parameter prefetch/materialization budget from
  8GiB to 4GiB, so the larger always-resident LoRA/gradient footprint can fit.
- Restart production training and monitor both loss and CUDA OOM.

Chosen runtime configuration:

- output:
  `D:\openpilot-like-gui-train\longrun-lora1b-res4g-20260623_224550`;
- sessions:
  `D:\dnf-session`, `D:\dnf-session2`;
- `lora_rank=2176`, observed `lora_parameter_count=1,002,700,800`;
- observed total trainable parameters:
  `2,776,009,008`;
- `max_resident_parameter_gb=4`;
- derived resident schedule:
  `max_resident_parameter_bytes=4294967296`,
  `resident_bucket_slots=4`, `current_bucket_slots=1`,
  `prefetch_bucket_slots=3`;
- `micro_batch_size=2`, `gradient_accumulation_steps=4`;
- `max_context_tokens=2048`;
- `supervision_policy=keyframes`;
- checkpoint full-save disabled for this probe:
  `full_save_interval_steps=0`;
- learning rate:
  `1e-5`.

Initial monitoring result:

- Process is running without CUDA OOM through at least step 134.
- Samples consumed at step 134:
  `268`.
- First 10 loss average:
  `13.066099`.
- Last 10 loss average at step 134:
  `6.799359`.
- Best observed loss by step 134:
  `5.844988`.
- Latest loss at step 134:
  `6.829176`.
- Average training time:
  about `4.864s/sample`.
- Average full step wall time:
  about `7.799s/sample` from metrics and about `7.601s/sample` from wall clock.
- Process peak GPU memory reported by current process accounting:
  about `29.899GiB`.
- `nvidia-smi` at the same monitoring point reported whole-GPU usage around
  `27441MiB` used and `4747MiB` free.

Interpretation:

- The larger LoRA rank is active and has moved the resident trainable footprint
  into the intended about-1B LoRA scale.
- Lowering resident frozen-parameter budget to 4GiB still allows progress.
- Loss is already clearly below the early-run average, so the run is useful for
  continued loss/OOM observation.

Continued monitoring at step 168:

- Process still running without CUDA OOM.
- Samples consumed:
  `336`.
- Last 20 loss average:
  `6.381574`.
- Last 10 loss average:
  `6.296901`.
- Latest loss:
  `6.387100`.
- Best observed loss remains:
  `5.844988`.
- Average training time remains about `4.802s/sample`; full metric step time
  remains about `7.687s/sample`.
- Process peak GPU memory remains in the same band, about `29.5GiB`; no
  monotonic leak-like rise was observed in this window.

Manual stop result:

- User concluded that this training method is sufficient to prove GUI training
  feasibility and requested the process stop.
- Process was stopped after step 218.
- Samples consumed before stop:
  `436`.
- Latest loss before stop:
  `5.703759`.
- Best observed loss before stop:
  `5.023344`.
- Last 10 loss average before stop:
  `5.644985`.
- Last 20 loss average before stop:
  `5.634739`.
- Average training time before stop:
  about `4.732s/sample`.
- Average full metric step time before stop:
  about `7.610s/sample`.
- Process peak GPU memory before stop:
  about `29.908GiB`.
- After stopping, `nvidia-smi` reported about `344MiB` GPU memory used, meaning
  the training CUDA allocation was released.

## 2026-06-25 transfer pool hard path and model folder checkpoint format

Confirmed production constraint:

- Frozen Qwen backbone parameters must use the shared parameter transfer pool.
- The old branch that allowed disabling `parameter_transfer_pool` and falling
  back to direct `load_to_model()` materialization is no longer a production
  path.
- Frozen backbone H2D is therefore always bucket/slot based, with rolling
  transfer storage managed by the resident window runtime.

Confirmed model source and resume rule:

- Training accepts one `model_path` only.
- If `model_path` points to the original Qwen3.6 folder, the run starts from the
  base model.
- If `model_path` points to a previous training artifact folder, the run resumes
  from that folder.
- The separate `backbone_weight_path` / `resume-from` style weight source is
  removed from the production path to avoid mixed source semantics.

Confirmed exported artifact format:

- A saved production artifact is a complete HuggingFace-style model folder.
- It writes `model.safetensors.index.json` plus `model-xxxxx-of-yyyyy.safetensors`
  shards.
- The folder contains frozen backbone weights, trained resident non-backbone
  weights, LoRA weights, Qwen native visual weights, openpilot_like memory
  encoder weights, and memory bridge weights.
- The old split files `qwen_model.safetensors` and
  `gui_resident_modules.safetensors` are no longer produced by the production
  save path.
- Metadata/tokenizer/config side files are copied into the artifact folder so
  the same folder can be passed back as the next `model_path`.

Validation after the change:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\test_resident_window.py `
  tests\test_qwen_lora_resident_training.py `
  tests\test_training_cli.py `
  tests\test_production_checkpoint.py `
  tests\test_non_backbone.py `
  tests\test_safetensors_manifest.py `
  tests\test_qwen_lora.py -q
```

Result:

- `117 passed`.
- Only existing Torch JIT deprecation warnings were reported.

## 2026-06-26 explicit resident parameter budget

Confirmed production constraint:

- Production training must explicitly provide the frozen-backbone resident
  parameter budget.
- `max_resident_parameter_bytes` must be positive.
- `--max-resident-parameter-gb 0` / `None` no longer means automatic resident
  slot derivation.
- The old default 8GiB auto-resident branch was removed from the production
  schedule derivation path.

Implementation rule:

- Resident bucket slots are derived from the user-provided maximum resident
  parameter bytes and the actual frozen-backbone bucket layout.
- If the configured budget cannot hold the largest single current-layer
  execution window, startup fails immediately.
- Tests and GUI command construction must pass an explicit positive resident
  parameter budget for real training runs.

## 2026-06-26 resident buffer accounting from optimizer storage

Confirmed production constraint:

- Resident trainable gradient buffer size must not be estimated from LoRA rank.
- Resident reload staging buffer size must not be estimated from LoRA rank.
- `CpuResidentNonBackboneOptimizer` creates both buffers before frozen-backbone
  pinned host parameter planning.
- Pinned planning now reads the actual allocated optimizer bucket storages:
  `gradient_bucket_storages` and `reload_staging_bucket_storages`.

Implementation rule:

- Frozen-backbone H2D staging capacity is still derived from the scheduled
  bucket slots, because that transfer pool is created after pinned host
  parameter planning.
- Resident optimizer buffers are already allocated at that point, so they are
  accounted from real storage bytes and are not subtracted from available RAM a
  second time when deciding how much frozen backbone memory can be pinned.
- The training log line now uses `pinned_transfer_buffers_accounted` instead of
  the old estimated wording.

## 2026-06-26 production CLI logging and pinned frozen parameter budget

Confirmed production constraint:

- Training CLI/runtime output should use the standard `logging` module, not
  scattered `print` calls.
- INFO logs should stay concise for interview/demo use: startup configuration,
  data scale, resume state, save events, derived resident schedule, pinned
  budget, and final result.
- Profile and bucket-live diagnostics should use DEBUG logs and only appear
  when the corresponding debug/profile flags or environment variables are
  enabled.
- Stable event message bodies such as `qwen_production_session_train=ok` and
  `qwen_production_fixed_step_artifact=...` must remain intact so the GUI can
  continue parsing training status from subprocess output.

Confirmed pinned memory rule:

- `pinned_frozen_parameter_gb` is exposed as `--pinned-frozen-parameter-gb`.
- Default value is 60GiB, matching the current machine's previously validated
  pinned frozen-backbone parameter budget.
- `pinned_frozen_parameter_gb=0` is allowed and means do not pin frozen
  backbone parameters.
- No runtime pinned margin is added. If the user configures more pinned memory
  than Windows/CUDA can allocate, startup should fail clearly and the user
  should lower `--pinned-frozen-parameter-gb`.

Client integration:

- The training tab passes `--pinned-frozen-parameter-gb` to the CLI.
- GUI status parsing now searches for the stable event substring because log
  lines have a timestamp/level prefix.
- GUI default `training_max_resident_parameter_gb` is 4GiB so production
  training does not accidentally launch with the invalid zero resident budget.

Validation:

- `python -m py_compile` passed for the training CLI, LoRA resident runtime,
  resident window manager, and GUI client.
- `pytest tests/test_training_cli.py tests/test_qwen_lora_resident_training.py
  tests/test_gui_recorder_app.py -q` passed.
- CLI dry-run with session1+session2 printed the structured INFO startup
  summary and included `max_resident_parameter_gb=4` and
  `pinned_frozen_parameter_gb=60`.
- `production-session-inspect` confirmed:
  - `qwen_production_session_count=2`
  - `qwen_production_keyframe_included_turn_count=19410`
  - first batch input/label shape `(1, 857)`
  - first batch native Qwen visual pixel shape `(2880, 1536)`
- A real one-step CLI smoke run completed without saving test weights:
  - `loss=14.308409690856934`
  - `batch_size=4`
  - `lora_parameter_count=1297612800`
  - `trainable_parameter_count=3070921008`
  - `resident_bucket_slots=4`
  - `prefetch_bucket_slots=3`
  - `cuda_process_peak_used_bytes=31794155520`
  - `step_seconds=81.1360594999278`
  - `train_step_seconds=57.056789099937305`
- The temporary one-step smoke output directory was deleted after extracting
  metrics because it was only validation data.
