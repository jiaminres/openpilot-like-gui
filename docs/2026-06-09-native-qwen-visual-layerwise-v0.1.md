# 2026-06-09 native Qwen visual layerwise training path

Goal:

```text
Close the gap between the training memory design and implementation:
  Qwen native current-image visual tower
  + openpilot-like historical visual memory encoder
  + Qwen layerwise resident language backbone
```

Implemented:

```text
GuiTextPairBatch native visual fields:
  pixel_values
  pixel_values_videos
  image_grid_thw
  video_grid_thw
  mm_token_type_ids

layerwise forward:
  input_ids -> token embeddings
  history_clips -> openpilot-like memory_encoder -> memory_bridge -> GUI memory token replacement
  pixel_values -> Qwen native visual tower -> image_features
  image_features -> replace Qwen image_token_id positions
  mm_token_type_ids + image_grid_thw -> Qwen 3D position ids
  resident controller -> stream Qwen language layers
  lm_head -> logits
```

Native Qwen image token contract:

```text
image_token_id:        248056
video_token_id:        248057
vision_start_token_id: 248053
vision_end_token_id:   248054

mm_token_type_ids:
  0 = text
  1 = image
  2 = video
```

Important implementation detail:

```text
Qwen non-backbone materialization loads parameters but not all non-persistent
buffers. The native visual forward now ensures qwen.model.visual is on the
pixel input device before calling get_image_features/get_video_features.

This fixes the real-device failure where visual rotary inv_freq stayed on CPU
while position_ids were on CUDA.
```

Resident visual optimizer:

```text
if batch has history_clips:
  train memory_encoder + memory_bridge

if batch has pixel_values/image_grid_thw:
  train qwen.model.visual

optimizer is created after Qwen non-backbone materialization so qwen.model.visual
is no longer on meta.
```

Validation:

```text
unit: native image features replace image token embedding in layerwise inputs
unit: generic supervised path forwards native Qwen visual fields
unit: resident visual optimizer can select and update qwen.model.visual only
unit: tiny mock raises clear error when native Qwen visual methods are absent
targeted pytest groups: passed
full pytest -q: passed
preflight --skip-model-checks --json: ok
```

Real Qwen35B native visual layerwise smoke:

```text
input:
  input_ids = [[image_token_id, 10]]
  mm_token_type_ids = [[1, 0]]
  image_grid_thw = [[1, 2, 2]]
  pixel_values shape = 4 x 3 x 2 x 16 x 16

result:
  qwen_native_visual_layerwise_forward=ok
  device=cuda
  non_backbone_params=1,482,558,192
  logits_shape=(1, 1, 252926)
  cuda_peak_allocated_gb=14.1502
  cuda_allocated_after_close_gb=0.0101

note:
  flash-linear-attention / causal-conv1d fast path is still not installed, so
  this smoke used the torch fallback implementation.
```

Current remaining gap:

```text
Dataset/recorder still needs to produce native Qwen processor outputs
pixel_values/image_grid_thw/mm_token_type_ids for current screenshots.

The model path can now consume them; the data pipeline is the next missing
piece for full two-visual-model training on recorded GUI samples.
```
