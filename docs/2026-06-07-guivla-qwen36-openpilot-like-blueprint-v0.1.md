# GUI-VLA Qwen3.6 + Openpilot-Like Vision Blueprint v0.1

Goal: build a GUI automation VLA model whose main policy backbone is Qwen3.6-35B-A3B and whose long visual history is supplied by an openpilot-like compressed vision encoder.

This document is implementation-oriented. Shapes use:

```text
B  = batch size
M  = number of historical visual memory clips
S  = final Qwen token sequence length
Hq = Qwen processed image height, multiple of 32
Wq = Qwen processed image width, multiple of 32
Cq = Qwen text hidden size = 2048
Dv = openpilot-like visual hidden size = 4096
```

## Fixed Model Facts

Reference model: `Qwen/Qwen3.6-35B-A3B`

Observed local tokenizer/config facts:

```text
base BPE token ids:          0..248043
Qwen added token ids:        248044..248069
Qwen text_config.vocab_size: 248320
Qwen hidden size:            2048
Qwen text layers:            40
Qwen total / active params:  35B total, 3B activated
Qwen native context:         262144 tokens
```

Qwen native vision token ids:

```text
<|vision_start|> = 248053
<|vision_end|>   = 248054
<|image_pad|>    = 248056
<|video_pad|>    = 248057
```

GUI tokenizer extension:

```text
GUI_BASE = 248320
GUI token offsets = 0..4605
final vocab size = 252926
```

All GUI tokens are appended tokens. Do not reuse Qwen token ids.

## Top-Level Dataflow

```text
historical screen clips
  -> openpilot_like_vision_encoder
  -> B x M x 4096 visual_memory_raw
  -> visual_memory_bridge
  -> B x M x 2048 visual_memory_tokens

latest screenshot
  -> Qwen3.6 native vision encoder
  -> B x Nq x 2048 current_image_tokens

text task + GUI section tokens + historical action tokens
  -> extended Qwen tokenizer
  -> input_ids
  -> token embeddings, B x S x 2048

replace <|gui_frame_memory_pad|> embedding positions with visual_memory_tokens
replace Qwen image placeholder positions with Qwen native current_image_tokens

multimodal embeddings
  -> Qwen3.6 text/MoE backbone
  -> lm_head
  -> logits over 252926 tokens
  -> GUI action tokens
  -> executor
```

## Runtime Inputs

### Historical Visual Memory Input

Each memory item is a short 4-frame RGB clip.

```text
history_clips: uint8, B x M x 12 x 384 x 672
```

The 12 channels are:

```text
frame[t-3].RGB
frame[t-2].RGB
frame[t-1].RGB
frame[t].RGB
```

Normalize before convolution:

```text
x = float(history_clips) / 127.5 - 1.0
```

Flatten batch and memory before the encoder:

```text
x: (B*M) x 12 x 384 x 672
```

### Current Image Input

Current image is processed by the standard Qwen3.6 image processor.

```text
current_image: RGB image
Qwen processor -> pixel_values / image grid metadata
Qwen native vision output -> B x Nq x 2048
```

For Qwen vision, effective spatial token density after patch merge is approximately one token per `32 x 32` image area:

```text
Nq ~= (Hq / 32) * (Wq / 32)
```

Exact `Nq` must follow Qwen processor grid metadata.

### Text and Action Token Input

Input text is the user task plus structured GUI context tokens.

Historical actions are stored as GUI action tokens, not as separate numeric tensors.

## Openpilot-Like Vision Memory Encoder

This encoder is independent from Qwen native vision. It compresses a 4-frame screen clip into one 4096-d vector.

Input:

```text
x0: (B*M) x 12 x 384 x 672
```

Layer table:

| Layer | Operation | Output Shape |
|---|---|---|
| normalize | `x / 127.5 - 1` | `(B*M) x 12 x 384 x 672` |
| stem | Conv2d `12 -> 192`, kernel `7`, stride `4`, pad `3` | `(B*M) x 192 x 96 x 168` |
| stage0 | ConvMixerBlock x 4, `C=192` | `(B*M) x 192 x 96 x 168` |
| down1 | Conv2d `192 -> 384`, kernel `2`, stride `2` | `(B*M) x 384 x 48 x 84` |
| stage1 | ConvMixerBlock x 12, `C=384` | `(B*M) x 384 x 48 x 84` |
| down2 | Conv2d `384 -> 768`, kernel `2`, stride `2` | `(B*M) x 768 x 24 x 42` |
| pos2 | add learned pos `1 x 1008 x 768` after flatten | `(B*M) x 1008 x 768` |
| stage2 | AttentionBlock x 12, `C=768`, heads `24`, head_dim `32` | `(B*M) x 1008 x 768` |
| down3 | reshape then Conv2d `768 -> 1024`, kernel `2`, stride `2` | `(B*M) x 1024 x 12 x 21` |
| pos3 | add learned pos `1 x 252 x 1024` after flatten | `(B*M) x 252 x 1024` |
| stage3 | AttentionBlock x 8, `C=1024`, heads `32`, head_dim `32` | `(B*M) x 252 x 1024` |
| pool | mean over spatial tokens | `(B*M) x 1024` |
| encoder | MLP `1024 -> 8192 -> 4096` | `(B*M) x 4096` |
| reshape | restore memory axis | `B x M x 4096` |

### ConvMixerBlock

Input:

```text
x: Bm x C x H x W
```

Token mixer:

```text
a = LayerNorm2d(x)
a = Conv1x1(a, C -> 2C)
a = GELU(a)
a = DepthwiseConv7x7(a, groups = 2C, padding = 3)
a = GELU(a)
a = Conv1x1(a, 2C -> C)
y = x + a
```

Channel MLP:

```text
b = LayerNorm2d(y)
b = Conv1x1(b, C -> 4C)
b = GELU(b)
b = Conv1x1(b, 4C -> C)
out = y + b
```

### AttentionBlock

Input:

```text
x: Bm x N x C
```

Attention:

```text
a = LayerNorm(x)
qkv = Linear(a, C -> 3C)
q, k, v = split(qkv)
q, k, v -> Bm x heads x N x head_dim
attn = softmax((q @ k.T) / sqrt(head_dim))
a = attn @ v
a = transpose/reshape to Bm x N x C
a = Linear(a, C -> C)
y = x + a
```

MLP:

```text
b = LayerNorm(y)
b = Linear(b, C -> 4C)
b = GELU(b)
b = Linear(b, 4C -> C)
out = y + b
```

### Vision Encoder Output MLP

```text
z = LayerNorm(pool)
z = Linear(z, 1024 -> 8192)
z = GELU(z)
z = Linear(z, 8192 -> 4096)
visual_memory_raw = L2Normalize(z)
```

Output:

```text
visual_memory_raw: B x M x 4096
```

## Visual Memory Bridge

Purpose: map openpilot-like hidden states into Qwen token embedding space.

Input:

```text
visual_memory_raw: B x M x 4096
```

Computation:

```text
v = LayerNorm(visual_memory_raw)
v = Linear(v, 4096 -> 4096)
v = SiLU(v)
v = Linear(v, 4096 -> 2048)
v = RMSNorm(v)
v = v + gui_visual_memory_type_embedding
v = v + frame_index_embedding[index]
v = v + frame_dt_embedding[dt_bucket]
```

Output:

```text
visual_memory_tokens: B x M x 2048
```

Insertion rule:

```text
For every <|gui_frame_memory_pad|> token position,
replace the normal token embedding with one row from visual_memory_tokens.
```

The surrounding token pattern is:

```text
<|gui_visual_memory_begin|>
  <|gui_frame_hidden|> <|gui_frame_dt|> <dt_token> <|gui_frame_index|> <index_token> <|gui_frame_memory_pad|> <|gui_frame_sep|>
  ...
<|gui_visual_memory_end|>
```

`<index_token>` can be omitted in v0 if index is supplied only by `frame_index_embedding`.

## Qwen3.6 Native Vision Encoder

Config facts:

```text
depth = 27
hidden_size = 1152
intermediate_size = 4304
num_heads = 16
patch_size = 16
temporal_patch_size = 2
spatial_merge_size = 2
out_hidden_size = 2048
activation = gelu_pytorch_tanh
```

### Patch Embed

Qwen uses a 3D patch embedding:

```text
input patch tensor: Npre x 3 x 2 x 16 x 16
Conv3d: 3 -> 1152, kernel = stride = (2,16,16)
patch_embeddings: Npre x 1152
```

### VisionBlock x 27

Input:

```text
x: Npre x 1152
```

Non-causal self-attention over each image/video segment:

```text
a = LayerNorm(x)
qkv = Linear(a, 1152 -> 3456)
q, k, v = split(qkv)
q, k, v -> heads = 16, head_dim = 72
q, k = apply vision rotary embedding
attn = softmax((q @ k.T) / sqrt(72))
a = attn @ v
a = Linear(a, 1152 -> 1152)
y = x + a
```

MLP:

```text
b = LayerNorm(y)
b = Linear(b, 1152 -> 4304)
b = GELU_Tanh(b)
b = Linear(b, 4304 -> 1152)
out = y + b
```

### Patch Merger

Spatial merge groups `2 x 2` visual patches.

```text
x: Npre x 1152
x = LayerNorm(x)
x = view(-1, 1152 * 4)      # 4608
x = Linear(x, 4608 -> 4608)
x = GELU(x)
x = Linear(x, 4608 -> 2048)
current_image_tokens: Nq x 2048
```

where:

```text
Nq = Npre / 4
```

Qwen native image tokens are inserted by the normal Qwen multimodal path between:

```text
<|vision_start|> <|image_pad|> <|vision_end|>
```

## Qwen3.6 Text / MoE Backbone

The text backbone is the main policy model.

Config/model-card facts:

```text
hidden_size = 2048
num_layers = 40
layout = 10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Gated Attention -> MoE))
linear attention heads: V heads = 32, QK heads = 16
linear attention head dim = 128
full attention Q heads = 16
full attention KV heads = 2
full attention head dim = 256
RoPE dim = 64
num_experts = 256
activated experts = 8 routed + 1 shared
expert intermediate dim = 512
activation = SiLU
```

Input:

```text
inputs_embeds: B x S x 2048
attention_mask: B x S
```

Embedding table after GUI extension:

```text
embed_tokens: 252926 x 2048
lm_head:      2048 -> 252926
```

### Layer Schedule

For group `g = 0..9`:

```text
layer 4g + 0: GatedDeltaNet + MoE
layer 4g + 1: GatedDeltaNet + MoE
layer 4g + 2: GatedDeltaNet + MoE
layer 4g + 3: GatedAttention + MoE
```

Every layer has:

```text
residual
RMSNorm
token mixer
residual add
RMSNorm
MoE
residual add
```

### Gated DeltaNet Layer

Input:

```text
x: B x S x 2048
```

Projection constants:

```text
num_k_heads = 16
num_v_heads = 32
head_k_dim = 128
head_v_dim = 128
key_dim = 16 * 128 = 2048
value_dim = 32 * 128 = 4096
conv_dim = key_dim * 2 + value_dim = 8192
```

Projections:

```text
mixed_qkvz = Linear(x, 2048 -> 12288)
mixed_ba   = Linear(x, 2048 -> 64)
```

Split:

```text
q: B x S x 16 x 128
k: B x S x 16 x 128
v: B x S x 32 x 128
z: B x S x 32 x 128
b: B x S x 32
a: B x S x 32
```

Causal depthwise convolution on concatenated `q,k,v`:

```text
mixed_qkv = concat(q_flat, k_flat, v_flat)      # B x S x 8192
mixed_qkv = transpose to B x 8192 x S
mixed_qkv = depthwise Conv1d kernel=4, groups=8192, causal
mixed_qkv = SiLU(mixed_qkv)
mixed_qkv = transpose to B x S x 8192
```

After convolution:

```text
q: B x S x 16 x 128
k: B x S x 16 x 128
v: B x S x 32 x 128
```

Repeat `q,k` from 16 heads to 32 heads:

```text
q,k: B x S x 32 x 128
```

DeltaNet gates:

```text
beta = sigmoid(b)
g = -exp(A_log) * softplus(a + dt_bias)
```

Linear recurrent mixing:

```text
core = gated_delta_rule(q, k, v, g, beta)
core: B x S x 32 x 128
```

Output gate and projection:

```text
core = RMSNormGated(core, gate=z)
core = reshape(core, B x S x 4096)
out = Linear(core, 4096 -> 2048)
```

Residual:

```text
y = x + out
```

### Gated Attention Layer

Input:

```text
x: B x S x 2048
```

Projection:

```text
q_and_gate = Linear(x, 2048 -> 8192)
q, gate = split(q_and_gate, each 4096)
k = Linear(x, 2048 -> 512)
v = Linear(x, 2048 -> 512)
```

Reshape:

```text
q: B x 16 x S x 256
k: B x 2  x S x 256
v: B x 2  x S x 256
```

Apply per-head RMSNorm on q/k, then RoPE on q/k. Repeat KV heads:

```text
k,v -> B x 16 x S x 256
```

Causal attention:

```text
attn = softmax((q @ k.T) / sqrt(256) + causal_mask)
o = attn @ v
o = reshape(o, B x S x 4096)
o = o * sigmoid(gate)
out = Linear(o, 4096 -> 2048)
y = x + out
```

### MoE Block

Input:

```text
y: B x S x 2048
```

Router:

```text
router_logits = Linear(y, 2048 -> 256)
router_probs = softmax(router_logits)
top8_probs, top8_ids = topk(router_probs, k=8)
top8_probs = top8_probs / sum(top8_probs)
```

Each routed expert is a gated MLP:

```text
expert_i(h):
  g = Linear(h, 2048 -> 512)
  u = Linear(h, 2048 -> 512)
  e = SiLU(g) * u
  e = Linear(e, 512 -> 2048)
```

Shared expert:

```text
shared = expert_shared(h)
shared_gate = sigmoid(Linear(h, 2048 -> 1))
shared_out = shared_gate * shared
```

MoE output:

```text
moe_out = sum_j(top8_probs[j] * expert_top8[j](h)) + shared_out
out = y + moe_out
```

Final backbone:

```text
hidden = RMSNorm(last_layer_output)
logits = Linear(hidden, 2048 -> 252926)
```

## Sequence Assembly

Recommended input skeleton:

```text
<|im_start|>system
You are a GUI action model.
<|im_end|>

<|im_start|>user
<|gui_context_begin|>

<|gui_task_begin|>
natural language task
<|gui_task_end|>

<|gui_visual_memory_begin|>
  <|gui_frame_hidden|> <|gui_frame_dt|> <dt_token> <|gui_frame_memory_pad|> <|gui_frame_sep|>
  ...
<|gui_visual_memory_end|>

<|gui_current_image_begin|>
<|vision_start|><|image_pad|><|vision_end|>
<|gui_current_image_end|>

<|gui_action_history_begin|>
previous action tokens
<|gui_action_history_end|>

<|gui_action_begin|>
<|im_end|>
```

During embedding construction:

```text
1. Embed all input_ids through extended Qwen embedding table.
2. Replace each <|gui_frame_memory_pad|> embedding with bridge output.
3. Let Qwen's native multimodal path replace <|image_pad|> with current image tokens.
4. Feed final inputs_embeds into Qwen text backbone.
```

## GUI Token ID Summary

GUI token ids use:

```text
token_id = 248320 + offset
```

Ranges:

| Offset Range | Count | Meaning |
|---:|---:|---|
| `0..31` | 32 | structure, section, control, safety |
| `32..35` | 4 | action modes |
| `36..163` | 128 | keyboard target-down states |
| `164..168` | 5 | mouse button target-down states |
| `169..1192` | 1024 | absolute pointer X bins |
| `1193..2216` | 1024 | absolute pointer Y bins |
| `2217..3240` | 1024 | relative mouse DX bins |
| `3241..4264` | 1024 | relative mouse DY bins |
| `4265..4329` | 65 | wheel X bins, `-32..+32` |
| `4330..4394` | 65 | wheel Y bins, `-32..+32` |
| `4395..4405` | 11 | dt tokens |
| `4406..4605` | 200 | future reserved |

Important structure offsets:

```text
0  <|gui_context_begin|>
1  <|gui_context_end|>
2  <|gui_task_begin|>
3  <|gui_task_end|>
4  <|gui_visual_memory_begin|>
5  <|gui_visual_memory_end|>
6  <|gui_frame_hidden|>
7  <|gui_frame_dt|>
8  <|gui_frame_index|>
9  <|gui_action_history_begin|>
10 <|gui_action_history_end|>
11 <|gui_action_begin|>
12 <|gui_action_end|>
13 <|gui_keys_begin|>
14 <|gui_keys_end|>
15 <|gui_keys_none|>
16 <|gui_mouse_buttons_begin|>
17 <|gui_mouse_buttons_end|>
18 <|gui_mouse_buttons_none|>
19 <|gui_noop|>
20 <|gui_release_all|>
21 <|gui_exec_commit|>
22 <|gui_exec_cancel|>
23 <|gui_exec_pause|>
24 <|gui_exec_resume|>
25 <|gui_current_image_begin|>
26 <|gui_current_image_end|>
27 <|gui_action_step_begin|>
28 <|gui_action_step_end|>
29 <|gui_frame_memory_pad|>
30 <|gui_frame_sep|>
31 <|gui_reserved_struct_00|>
```

## Action Encoding

Each generated action step should use:

```text
<|gui_action_step_begin|>
dt_token
mode_token
keyboard target state block
mouse button target state block
pointer or delta tokens
wheel tokens if needed
<|gui_exec_commit|>
<|gui_action_step_end|>
```

Keyboard state:

```text
<|gui_keys_begin|> key tokens... <|gui_keys_end|>
```

Missing keys are target-up. Listed keys are target-down.

Mouse button state:

```text
<|gui_mouse_buttons_begin|> button tokens... <|gui_mouse_buttons_end|>
```

Missing buttons are target-up. Listed buttons are target-down.

Executor derives:

```text
previous target-up, current target-down -> press
previous target-down, current target-down -> hold
previous target-down, current target-up -> release
```

## Training Objective

Train all components jointly:

```text
Qwen native vision encoder: trainable
Qwen text/MoE backbone: trainable
openpilot_like_vision_encoder: trainable
visual_memory_bridge: trainable
extended token embeddings: trainable
extended lm_head rows: trainable
```

Primary loss:

```text
cross_entropy(logits, target_gui_action_tokens)
```

Label mask:

```text
task text tokens:             ignore_index = -100
visual memory section tokens: ignore_index = -100
current image tokens:         ignore_index = -100
action history tokens:        ignore_index = -100
generated GUI action tokens:  supervised
```

MoE router auxiliary loss:

```text
router_aux_loss_coef = 0.001
```

New token initialization:

```text
new_embedding_rows ~ Normal(mean=0, std=initializer_range)
new_lm_head_rows   ~ Normal(mean=0, std=initializer_range)
initializer_range  = 0.02
```

## Inference Loop

At every control step:

```text
1. Capture latest screenshot.
2. Build / update M historical clips for openpilot-like encoder.
3. Encode M history clips -> B x M x 4096.
4. Bridge -> B x M x 2048.
5. Process latest screenshot through Qwen native vision.
6. Build token sequence with task, visual memory pads, current image, action history.
7. Generate GUI action tokens until <|gui_action_end|> or max action token budget.
8. Parse action tokens.
9. Executor applies target key/button states, pointer movement, wheel movement, dt.
10. Append executed action tokens to action history.
```

Executor safety state is outside the model and must always track currently pressed keys/buttons.

## Verification Pending After Full Weight Download

The architecture above uses:

```text
Qwen3.6 config.json
Qwen3.6 tokenizer.json
Qwen3.6 model card
Transformers 4.57.1 Qwen3Next/Qwen3VL-style implementation
```

After `model-00001..00026.safetensors` download completes, run a second verification pass:

```text
1. Load config with the exact local Transformers version intended for training.
2. Instantiate the model on meta device or CPU without loading full tensors if possible.
3. Dump named modules and parameter shapes.
4. Confirm text layer classes match:
   - Gated DeltaNet layers
   - Gated Attention layers
   - Sparse MoE blocks
5. Confirm vision module classes and patch merger shapes.
6. Update this document if actual class names differ from the Qwen3Next-style implementation.
```

