# openpilot-like-gui

Openpilot-inspired GUI VLA research project.

The current stable development path is Windows + project-local `.venv`.
Do not run Qwen training from a global Python environment.

## Environment

```powershell
.\.venv\Scripts\python.exe scripts\preflight.py --min-free-vram-gb 20
```

Expected high-level result:

```text
overall: ok
project_local_venv: ok
torch_cuda: ok
qwen_local_files: ok
tokenizer_extension: ok
safetensors_manifest: ok
model_meta: ok
```

`qwen_linear_attention_fast_path` is advisory by default. Use the strict form
only when fast linear-attention kernels are required:

```powershell
.\.venv\Scripts\python.exe scripts\preflight.py --require-fast-linear-attention
```

## Dataset Check

Recorded session:

```powershell
.\.venv\Scripts\python.exe scripts\train_gui_vla.py `
  --backend qwen `
  --qwen-mode production-session-inspect `
  --session-dir outputs\dnf-session `
  --max-context-tokens 64 `
  --micro-batch-size 1 `
  --device cpu
```

## Schedule Preflight

Run this before long training. It does not load the 35B model.

```powershell
.\.venv\Scripts\python.exe scripts\train_gui_vla.py `
  --backend qwen `
  --qwen-mode schedule-inspect `
  --train-layer-window-size 6 `
  --train-layer-window-steps 100 `
  --train-window-index 0 `
  --train-window-count 1 `
  --resume-from outputs\train `
  --device cpu
```

Actions:

```text
train           start selected window from step 0
resume          resume selected window from latest matching checkpoint
skip_completed  matching checkpoint has already reached the configured step target
```

## Qwen Production Session Training

Use `production-session-train` for the current production path. It consumes
recorded sessions directly, writes production checkpoints, and resumes from the
saved epoch/step state.

```powershell
.\.venv\Scripts\python.exe scripts\train_gui_vla.py `
  --backend qwen `
  --qwen-mode production-session-train `
  --session-dir outputs\dnf-session `
  --target-epochs 1 `
  --max-steps 0 `
  --train-layer-window-size 1 `
  --train-layer-window-steps 100 `
  --gradient-bucket-layers 4 `
  --gpu-resident-chunk-layers 2 `
  --checkpoint-recompute-layers 4 `
  --full-save-interval-steps 100 `
  --resume-from D:\gui-training `
  --output-dir D:\gui-training `
  --metrics-jsonl D:\gui-training\qwen-production-session-metrics.jsonl `
  --device cuda
```

## Constrained Action Decode

Use this to decode sparse logits or top-k token scores into a legal GUI action
token sequence, then run the result through safety and the dry-run executor.

```powershell
.\.venv\Scripts\python.exe scripts\decode_gui_action_logits.py `
  --logits-json tests\fixtures\gui_action_logits_offsets.json `
  --scores-are-offsets `
  --max-mouse-delta 20
```

Expected shape:

```text
token_offsets=[11, 27, 4399, 34, ... 21, 28, 12]
control[0]=mode=POINT ...
event=MOVE ...
gui_action_decode=ok
```

## Live Screen Dry Run

Use this to run the same online loop against the Windows desktop screenshot
source. The default executor is still `dry-run`.

```powershell
.\.venv\Scripts\python.exe scripts\run_gui_agent_live.py `
  --steps 1 `
  --width 16 `
  --height 8 `
  --max-mouse-delta 4
```

Expected shape:

```text
source=screen executor=dry-run target_size=(16, 8)
step=0,frame_shape=(8, 16, 3),history_shape=(1, 2, 12, 4, 8),...
gui_agent_live=ok
```

For deterministic tests without reading the desktop:

```powershell
.\.venv\Scripts\python.exe scripts\run_gui_agent_live.py `
  --source synthetic `
  --steps 2 `
  --width 16 `
  --height 8
```

To exercise the real tiny VLA model path in live mode:

```powershell
.\.venv\Scripts\python.exe scripts\run_gui_agent_live.py `
  --source synthetic `
  --model tiny-vla `
  --steps 1 `
  --width 128 `
  --height 64 `
  --json
```

## Vision Preprocess

The openpilot-like encoder consumes `12 x 384 x 672` clips. Convert two
`768 x 1344` RGB frames into that layout with:

```text
rgb_pair_to_yuv420_12ch(previous_frame, current_frame)
```

The 12 channels are two concatenated 6-channel YUV420 frames:

```text
previous: Y00 Y01 Y10 Y11 U V
current:  Y00 Y01 Y10 Y11 U V
```

## GUI Recorder Studio

Use the unified desktop app as the public recorder entrypoint. It contains the
resizable recording viewport, post-recording task/intent annotation, and the
reserved playback tab.

```powershell
.\.venv\Scripts\python.exe scripts\gui_recorder_app.py `
  --output-dir outputs\dnf-session `
  --stop-key KEY_F12 `
  --pause-key KEY_F11 `
  --resume-key KEY_F10 `
  --overwrite
```

Recording is continuous by default and has no maximum step count. Use the
desktop control window's pause, resume, and end buttons during recording;
hotkeys are a backup path. The optional low-level `--max-steps` argument exists
only for debugging or automated tests; it is not a training sample count and
does not slice the session.

It writes:

```text
outputs/dnf-session/session.json
outputs/dnf-session/steps.jsonl
outputs/dnf-session/frames/frame_*.png
outputs/dnf-session/thumbnails/frame_*.png
```

The training path can consume a recorded session directly:

```powershell
.\.venv\Scripts\python.exe scripts\train_gui_vla.py `
  --backend qwen `
  --qwen-mode dataset-inspect `
  --recording-session-dir outputs\dnf-session `
  --max-context-tokens 64 `
  --max-target-loss-tokens 8 `
  --micro-batch-size 1 `
  --device cpu
```

Low-level scripts such as `record_session.py`, `recording_viewport_client.py`,
and `recording_client.py` remain available for debugging, but they are no
longer the recommended user-facing workflow.

`run_gui_agent_live.py --executor native` requires an eval report before it
constructs the Windows input executor. The default live gate requires:

```text
sample_count >= 1
token_exact_accuracy >= 0.0
control_exact_accuracy >= 1.0
report model/checkpoint matches the requested model/checkpoint
```

## Action Token Replay

Use this to replay model-generated GUI action tokens through the parser, safety
guard, and dry-run keyboard/mouse executor.

```powershell
.\.venv\Scripts\python.exe scripts\replay_gui_action_tokens.py `
  --max-mouse-delta 20 `
  --token-offset 11 `
  --token-offset 27 `
  --token-offset 4399 `
  --token-offset 34 `
  --token-offset 13 `
  --token-offset 43 `
  --token-offset 14 `
  --token-offset 16 `
  --token-offset 164 `
  --token-offset 17 `
  --token-offset 2757 `
  --token-offset 3753 `
  --token-offset 21 `
  --token-offset 28 `
  --token-offset 12
```

Expected shape:

```text
control[0]=mode=POINT ...
event=MOVE ...
event=KEY_DOWN gui_key_007
event=MOUSE_DOWN left
gui_action_replay=ok
```

## Native Executor

`dry-run` is the default executor everywhere. Real Windows input requires both
the native executor and the arming phrase:

```powershell
.\.venv\Scripts\python.exe scripts\replay_gui_action_tokens.py `
  --executor native `
  --allow-real-input `
  --real-input-arming-phrase I_UNDERSTAND_THIS_SENDS_REAL_INPUT `
  --token-offset 11 `
  --token-offset 27 `
  --token-offset 4399 `
  --token-offset 19 `
  --token-offset 21 `
  --token-offset 28 `
  --token-offset 12
```

The native executor uses Windows `SendInput`, clamps actions through
`SafetyLimits`, keeps key/button hold state, and releases held inputs on stop or
`<|gui_release_all|>`.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Current validated status is recorded in:

```text
docs/2026-06-08-training-memory-budget-draft-v0.1.md
```
