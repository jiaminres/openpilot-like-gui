# 2026-06-07 GUI Vision Hidden-Only v0.2 架构草案

## 定位

本草案替代 `2026-06-05 GUI Vision Schema v0.1` 中的大量显式 GUI heads 设计。

v0.2 决策：

```text
删除 meta / scene / ui_slots / entity_slots / text_slots / meter_slots 等显式 heads
vision 模型只输出 global_hidden_state
policy 模型沿用 openpilot policy 思路，吃 hidden_state history
```

原因：

```text
GUI / 游戏场景不固定
显式 heads 很难统一设计
显式 heads 训练标签难以从录制数据中稳定获得
policy 真正需要的是可学习的视觉状态表示
```

因此 v0.2 结构为：

```text
screen frames
→ vision backbone
→ global encoder
→ global_hidden_state
```

不输出：

```text
spatial_hidden
structured GUI heads
slot embeddings
```

## 输入

### screen

```text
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

### aux_state

```text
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

## 输出

### standard profile

```text
global_hidden_state:
  shape = B × 4096
  postprocess = L2Normalize
```

### large profile

```text
global_hidden_state:
  shape = B × 8192
  postprocess = L2Normalize
```

该输出就是 policy 的视觉输入 token。

长期历史保存：

```text
feature_buffer:
  B × T × hidden_dim
```

## 通用模块

### StarReLU

```text
StarReLU(x) = scale * ReLU(x)^2 + bias
```

### Conv Mixer Block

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

输出：

```text
out: B × C × H × W
```

### Attention Block

输入：

```text
x: B × C × H × W
N = H × W
x_seq = reshape(x, B × N × C)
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

还原：

```text
out = reshape(out_seq, B × C × H × W)
```

## Standard Profile

参数量粗算：

```text
约 2.64 亿参数
FP16 权重约 0.53 GB
FP32 权重约 1.05 GB
```

### Stem

```text
Conv2d:
  in_channels  = 12
  out_channels = 192
  kernel       = 7 × 7
  stride       = 4
  padding      = 3

LayerNorm
```

形状：

```text
B × 12 × 384 × 672
→ B × 192 × 96 × 168
```

### Stage 0

```text
type = Conv Mixer Block
blocks = 4
C = 192
```

形状：

```text
B × 192 × 96 × 168
→ B × 192 × 96 × 168
```

### Stage 1

Downsample：

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 192
  out_channels = 384
```

Blocks：

```text
type = Conv Mixer Block
blocks = 12
C = 384
```

形状：

```text
B × 192 × 96 × 168
→ B × 384 × 48 × 84
```

### Stage 2

Downsample：

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 384
  out_channels = 768
```

Blocks：

```text
type = Attention Block
blocks = 12
C = 768
heads = 24
head_dim = 32
tokens = 24 × 42 = 1008
```

形状：

```text
B × 384 × 48 × 84
→ B × 768 × 24 × 42
```

### Stage 3

Downsample：

```text
LayerNorm
Conv2d:
  kernel       = 3 × 3
  stride       = 2
  padding      = 1
  in_channels  = 768
  out_channels = 1024
```

Blocks：

```text
type = Attention Block
blocks = 8
C = 1024
heads = 32
head_dim = 32
tokens = 12 × 21 = 252
```

形状：

```text
B × 768 × 24 × 42
→ B × 1024 × 12 × 21
```

### Global Encoder

Global pool：

```text
x = MeanPool(x, over H and W)
```

形状：

```text
B × 1024 × 12 × 21
→ B × 1024
```

Encoder：

```text
h = LayerNorm(x)
h = Linear(h, 1024 → 8192)
h = StarReLU(h)
h = Linear(h, 8192 → 4096)
```

Aux fusion：

```text
a = Linear(aux_state, 16 → 512)
a = SiLU(a)
a = Linear(a, 512 → 4096)

h = h + a
global_hidden_state = L2Normalize(h)
```

输出：

```text
B × 4096
```

## Large Profile

参数量粗算：

```text
约 4.72 亿参数
FP16 权重约 0.95 GB
FP32 权重约 1.89 GB
```

Large profile 与 standard profile 的差异：

```text
Stage 2:
  Attention Block × 24

Stage 3:
  Attention Block × 12

Global Encoder:
  1024 → 12288 → 8192

Aux fusion:
  16 → 512 → 8192

Output:
  global_hidden_state = B × 8192
```

其余结构不变。

## 与 Policy 的接口

vision 输出不再被解析成 GUI heads。

policy 输入直接使用：

```text
feature_buffer:
  B × T × hidden_dim
```

其中：

```text
standard hidden_dim = 4096
large hidden_dim    = 8192
```

policy 仍沿用 openpilot policy 结构：

```text
feature_buffer
+ task / language intent embedding
+ app / environment context
+ action history
→ temporal transformer
→ latest token
→ hydra action-plan heads
```

## v0.2 固定决策

```text
1. vision 只输出 global_hidden_state。
2. 删除显式 GUI heads。
3. 删除 spatial_hidden 外部输出。
4. 删除 slot embedding 外部输出。
5. 不要求录制阶段提供大量 GUI heads 标签。
6. policy 负责从 hidden history 中学习任务执行状态。
7. language / task embedding 后续接入 policy，不接入 vision 输出 schema。
8. standard profile 约 2.64 亿参数。
9. large profile 约 4.72 亿参数。
```
