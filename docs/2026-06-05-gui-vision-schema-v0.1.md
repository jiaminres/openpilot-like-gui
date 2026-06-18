# 2026-06-05 GUI Vision Schema v0.1 架构草案

## 定位

本草案只定义 GUI 自动化系统中的 vision 模块。

参考 openpilot `big_driving_vision.onnx` 的核心结构：

```text
image input
→ vision backbone
→ global representation
→ grouped task heads
→ concat structured outputs
→ global hidden_state
```

区别：

```text
openpilot 输出道路/车辆/驾驶状态
GUI vision 输出屏幕/对象/文本/实体/状态/slot embedding
```

模型架构沿用 openpilot-like 设计，主要通过扩大通道、增加层数、扩大 hidden 和输出 schema 来提升容量。

参数预算：

```text
standard: 约 3 亿参数
large:    约 5 亿参数
上限:     不超过 6 亿参数
```

## 输入

### 图像输入

```text
screen:
  shape = B × 12 × 384 × 672
  dtype = uint8
```

含义：

```text
B    = batch
12   = 4 帧 × RGB 3 通道
384  = height
672  = width
```

通道排列：

```text
[frame_t-3 RGB, frame_t-2 RGB, frame_t-1 RGB, frame_t RGB]
```

### 辅助状态输入

```text
aux_state:
  shape = B × 16
  dtype = fp16 / fp32
```

字段：

```text
cursor_x, cursor_y       2
window_w, window_h       2
screen_w, screen_h       2
dpi_scale                1
is_fullscreen            1
dt_0, dt_1, dt_2, dt_3   4
reserved                 4
```

无辅助信息时填 0。

## 预处理

```text
x = cast(screen, fp16/fp32)
x = (x - mean) / std
```

输出：

```text
x: B × 12 × 384 × 672
```

## Backbone

### 总览

```text
input:
  B × 12 × 384 × 672

stem:
  B × 128 × 96 × 168

stage0:
  B × 128 × 96 × 168

stage1:
  B × 256 × 48 × 84

stage2:
  B × 512 × 24 × 42

stage3:
  B × 768 × 12 × 21

global_pool:
  B × 768

encoder:
  B × 4096
```

### Stem

```text
Conv2d:
  in_channels  = 12
  out_channels = 128
  kernel       = 7 × 7
  stride       = 4
  padding      = 3

LayerNorm:
  normalized over channels
```

计算：

```text
x = Conv7x7Stride4(x)
x = LayerNorm(x)
```

形状：

```text
B × 12 × 384 × 672
→ B × 128 × 96 × 168
```

## Conv Mixer Block

用于：

```text
stage0
stage1
```

输入：

```text
x: B × C × H × W
```

计算：

```text
a = LayerNorm(x)
a = Conv1x1(a, C → 2C)
a = StarReLU(a)
a = DepthwiseConv7x7(a, 2C → 2C)
a = Conv1x1(a, 2C → C)
y = x + a

b = LayerNorm(y)
b = Conv1x1(b, C → 4C)
b = StarReLU(b)
b = Conv1x1(b, 4C → C)
out = y + b
```

`StarReLU`：

```text
StarReLU(x) = scale * ReLU(x)^2 + bias
```

形状：

```text
B × C × H × W → B × C × H × W
```

残差连接：

```text
Residual 1:
  input  = x
  branch = ConvMixer(LayerNorm(x))
  output = y

Residual 2:
  input  = y
  branch = MLP(LayerNorm(y))
  output = out
```

## Attention Block

用于：

```text
stage2
stage3
```

输入：

```text
x: B × C × H × W
N = H × W
```

先展平成 token：

```text
x_seq: B × N × C
```

计算：

```text
a = LayerNorm(x_seq)
qkv = Linear(a, C → 3C)
q, k, v = reshape(qkv, B, N, 3, heads, head_dim)

attn = Softmax((q @ k^T) / sqrt(head_dim))
a = attn @ v
a = ConcatHeads(a)
a = Linear(a, C → C)
y = x_seq + a

b = LayerNorm(y)
b = Linear(b, C → 4C)
b = StarReLU(b)
b = Linear(b, 4C → C)
out_seq = y + b
```

再还原：

```text
out: B × C × H × W
```

残差连接：

```text
Residual 1:
  input  = x_seq
  branch = MultiHeadSelfAttention(LayerNorm(x_seq))
  output = y

Residual 2:
  input  = y
  branch = MLP(LayerNorm(y))
  output = out_seq
```

## Stage 0

```text
input:
  B × 128 × 96 × 168

blocks:
  Conv Mixer Block × 3

channels:
  C = 128

output:
  B × 128 × 96 × 168
```

单个 block 内部维度：

```text
Token mixer:
  128 → 256 → 256 → 128

MLP:
  128 → 512 → 128
```

## Stage 1

### Downsample

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 128
  out_channels = 256
```

形状：

```text
B × 128 × 96 × 168
→ B × 256 × 48 × 84
```

### Blocks

```text
blocks:
  Conv Mixer Block × 12

channels:
  C = 256

output:
  B × 256 × 48 × 84
```

单个 block 内部维度：

```text
Token mixer:
  256 → 512 → 512 → 256

MLP:
  256 → 1024 → 256
```

## Stage 2

### Downsample

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 256
  out_channels = 512
```

形状：

```text
B × 256 × 48 × 84
→ B × 512 × 24 × 42
```

### Blocks

```text
blocks:
  Attention Block × 18

channels:
  C = 512

tokens:
  N = 24 × 42 = 1008

heads:
  16

head_dim:
  32

output:
  B × 512 × 24 × 42
```

单个 block 内部维度：

```text
QKV:
  512 → 1536

Q/K/V:
  16 heads × 32 dim

Output projection:
  512 → 512

MLP:
  512 → 2048 → 512
```

## Stage 3

### Downsample

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 512
  out_channels = 768
```

形状：

```text
B × 512 × 24 × 42
→ B × 768 × 12 × 21
```

### Blocks

```text
blocks:
  Attention Block × 6

channels:
  C = 768

tokens:
  N = 12 × 21 = 252

heads:
  24

head_dim:
  32

output:
  B × 768 × 12 × 21
```

单个 block 内部维度：

```text
QKV:
  768 → 2304

Q/K/V:
  24 heads × 32 dim

Output projection:
  768 → 768

MLP:
  768 → 3072 → 768
```

## Global Encoder

### Global Pool

```text
x = MeanPool(x, over H and W)
```

形状：

```text
B × 768 × 12 × 21
→ B × 768
```

### Encoder Head

```text
x = LayerNorm(x)
x = Linear(x, 768 → 3072)
x = StarReLU(x)
x = LayerNorm(x)
x = Linear(x, 3072 → 4096)
```

输出：

```text
global_representation:
  B × 4096
```

### Aux Fusion

```text
aux = Linear(aux_state, 16 → 256)
aux = SiLU(aux)
aux = Linear(aux, 256 → 4096)

global_context = global_representation + aux
```

输出：

```text
global_context:
  B × 4096
```

## Head 结构

所有 heads 从 `global_context` 出发。

不使用单个巨型层：

```text
4096 → 90560
```

而是使用 openpilot-like 分组结构：

```text
global_context
→ group summarizer
→ group residual blocks
→ task-specific heads
→ concat
```

### Group Summarizer

`GroupSummarizer` 参考 openpilot vision head 中的 summarizer 思路：

```text
输入:
  x: B × 4096

输出:
  group_feature: B × H
```

计算：

```text
s = Linear(x, 4096 → H)
s = StarReLU(s)

a = LayerNorm(s)
a = Linear(a, H → 2H)
a = StarReLU(a)
a = Linear(a, 2H → H)
s = s + a

b = LayerNorm(s)
b = Linear(b, H → 2H)
b = StarReLU(b)
b = Linear(b, 2H → H)
s = s + b

group_feature = s
```

结构等价于：

```text
Linear projection
→ residual MLP block
→ residual MLP block
```

作用：

```text
global_context
→ 转换成某一组 heads 共享的专用特征
```

例如：

```text
global_context → layout_ui_summarizer → layout_ui_feature
global_context → entity_summarizer    → entity_feature
global_context → text_summarizer      → text_feature
```

### Group Residual MLP Block

输入：

```text
x: B × H
```

计算：

```text
a = LayerNorm(x)
a = Linear(a, H → 2H)
a = StarReLU(a)
a = Linear(a, 2H → H)
y = x + a

b = LayerNorm(y)
b = Linear(b, H → 2H)
b = StarReLU(b)
b = Linear(b, 2H → H)
out = y + b
```

该 block 用在 `GroupSummarizer` 之后，用于继续增强组内共享特征。

### Task Head

输入：

```text
x: B × H
```

计算：

```text
t = Linear(x, H → M)
t = StarReLU(t)
out = Linear(t, M → O)
```

其中：

```text
M = task hidden dim
O = task output dim
```

## Head Groups

### state_group

```text
summarizer:
  GroupSummarizer(4096 → 1024)

residual blocks:
  GroupResidualMLPBlock × 1

tasks:
  meta_head:
    M = 128
    O = 64

  scene_head:
    M = 256
    O = 128

  cursor_focus_head:
    M = 256
    O = 256
```

### layout_ui_group

```text
summarizer:
  GroupSummarizer(4096 → 1536)

residual blocks:
  GroupResidualMLPBlock × 1

tasks:
  region_head:
    M = 512
    O = 4096

  ui_head:
    M = 1024
    O = 24576

  meter_head:
    M = 512
    O = 4096
```

### entity_group

```text
summarizer:
  GroupSummarizer(4096 → 2048)

residual blocks:
  GroupResidualMLPBlock × 2

tasks:
  entity_head:
    M = 1536
    O = 32768
```

### text_group

```text
summarizer:
  GroupSummarizer(4096 → 1536)

residual blocks:
  GroupResidualMLPBlock × 1

tasks:
  text_head:
    M = 1024
    O = 16384
```

### domain_hidden_group

```text
summarizer:
  GroupSummarizer(4096 → 4096)

residual blocks:
  GroupResidualMLPBlock × 1

tasks:
  domain_aux_head:
    M = 1024
    O = 4096

  global_hidden_head:
    M = 4096
    O = 4096
    postprocess = L2Normalize
```

## 输出

最终输出：

```text
outputs:
  B × 90560
```

拼接顺序：

```text
meta_head
scene_head
region_slots
ui_slots
entity_slots
text_slots
meter_slots
cursor_focus_head
domain_aux_head
global_hidden_state
```

## 输出切片

```text
meta_head:
  slice = [0, 64)
  shape = B × 64

scene_head:
  slice = [64, 192)
  shape = B × 128

region_slots:
  slice = [192, 4288)
  shape = B × 32 × 128

ui_slots:
  slice = [4288, 28864)
  shape = B × 128 × 192

entity_slots:
  slice = [28864, 61632)
  shape = B × 128 × 256

text_slots:
  slice = [61632, 78016)
  shape = B × 64 × 256

meter_slots:
  slice = [78016, 82112)
  shape = B × 32 × 128

cursor_focus_head:
  slice = [82112, 82368)
  shape = B × 256

domain_aux_head:
  slice = [82368, 86464)
  shape = B × 4096

global_hidden_state:
  slice = [86464, 90560)
  shape = B × 4096
```

## Slot 字段定义

### region_slot

```text
slot_dim = 128
slot_count = 32

exists_logit:   1
class_logits:  32
bbox:           4
state_logits:  16
confidence:     1
embedding:     74
```

`bbox`：

```text
[cx, cy, w, h]
```

坐标归一化到：

```text
[0, 1]
```

### ui_slot

```text
slot_dim = 192
slot_count = 128

exists_logit:      1
class_logits:     48
bbox:              4
click_point:       2
state_logits:     24
affordance_logits:24
confidence:        1
embedding:        88
```

`click_point`：

```text
[x, y]
```

坐标归一化到：

```text
[0, 1]
```

### entity_slot

```text
slot_dim = 256
slot_count = 128

exists_logit:   1
class_logits:  64
bbox:           4
keypoints:      8
state_logits:  32
motion:         8
relation:      16
confidence:     1
embedding:    122
```

### text_slot

```text
slot_dim = 256
slot_count = 64

exists_logit:            1
bbox:                    4
text_type_logits:       32
ocr_confidence:          1
state_logits:           16
text_visual_embedding:  96
text_semantic_embedding:106
```

说明：

```text
vision 模型不直接生成文字 token。
text_slot 只输出文本区域和文本 embedding。
```

### meter_slot

```text
slot_dim = 128
slot_count = 32

exists_logit:      1
meter_type_logits:32
bbox:              4
value:             1
trend:             8
state_logits:     16
confidence:        1
embedding:        65
```

### cursor_focus_head

```text
dim = 256

cursor_xy:              2
cursor_visible_logit:   1
cursor_type_logits:    16
focus_bbox:             4
selected_bbox:          4
hovered_ref_logits:   128
active_input_logit:     1
dragging_logit:         1
confidence:             1
embedding:             98
```

## Parser 约定

模型原始输出为 logits / raw values。解析时：

```text
exists_logit:
  sigmoid

confidence:
  sigmoid

class_logits:
  softmax

state_logits:
  sigmoid

affordance_logits:
  sigmoid

bbox / click_point / cursor_xy:
  sigmoid 或 clamp 到 [0, 1]

global_hidden_state:
  L2 normalized
```

## 历史上下文保存

默认长期历史只保存：

```text
global_hidden_state: 4096
selected slot summaries
action history
task state summary
```

不保存外部 `spatial_hidden`。

原因：

```text
防止历史上下文膨胀
防止 policy prefill 过重
维持 100ms 级别响应目标
```

FP16 下：

```text
global_hidden_state:
  4096 × 2 bytes = 8 KB / frame

3000 frames:
  约 24 MB
```

## v0.1 固定决策

```text
1. 沿用 openpilot-like backbone。
2. 沿用 openpilot-like grouped heads。
3. 不暴露 spatial_hidden。
4. 坐标由 heads 直接回归。
5. 每类 slot 预留 embedding。
6. global_hidden_state 扩大到 4096。
7. 总输出固定为 90560 维。
8. 参数规模目标为 3 亿到 5 亿，上限 6 亿。
```
