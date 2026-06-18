# 2026-06-07 GUI Policy Openpilot-Like v0.1 架构草案

## 定位

本草案定义 GUI 自动化系统中的 policy 模型。

参考 openpilot `big_driving_policy.onnx`：

```text
feature history
+ intent
+ action history
→ temporal transformer
→ latest token
→ hydra action-plan head
```

v0.1 固定决策：

```text
1. 不使用 app_context。
2. 不使用 runtime_state。
3. 当前键鼠状态由 action_history 最后一帧表示。
4. 输入只包含 feature_buffer、task_intent、action_history。
5. 输出只包含 future action_plan。
6. 键盘和鼠标按钮均输出“目标按住状态”，不直接输出 press/release edge。
```

## Profile

### Standard

```text
vision_hidden_dim = 4096
task_dim          = 4096
model_dim         = 1024
transformer_layers = 8
heads             = 16
head_dim          = 64
```

参数量粗算：

```text
约 1.35 亿参数
FP16 权重约 0.27 GB
FP32 权重约 0.54 GB
```

### Large

```text
vision_hidden_dim = 8192
task_dim          = 8192
model_dim         = 1536
transformer_layers = 12
heads             = 24
head_dim          = 64
```

参数量粗算：

```text
约 4.21 亿参数
FP16 权重约 0.84 GB
FP32 权重约 1.68 GB
```

## 输入

### feature_buffer

```text
shape = B × 64 × Dv
dtype = fp16 / fp32
```

其中：

```text
standard Dv = 4096
large    Dv = 8192
```

含义：

```text
最近 64 帧 vision global_hidden_state
```

### task_intent

```text
shape = B × Dt
dtype = fp16 / fp32
```

其中：

```text
standard Dt = 4096
large    Dt = 8192
```

含义：

```text
用户任务 / 自然语言指令 / 当前阶段目标的文本嵌入
```

`app_context` 不单独建模。环境描述、游戏规则、软件上下文由 `task_intent` 承载。

### action_history

```text
shape = B × 64 × 144
dtype = fp16 / fp32
```

每个时间步字段：

```text
dt:                   1
keys_down:          128
mouse_buttons_down:   5
mouse_abs_xy:         2
mouse_delta_xy:       2
wheel_delta_xy:       2
action_mode:          4
```

合计：

```text
1 + 128 + 5 + 2 + 2 + 2 + 4 = 144
```

`keys_down`：

```text
128 个固定键盘 scan code / HID key 的按住状态
```

`mouse_buttons_down`：

```text
[left, right, middle, x1, x2]
```

`action_mode`：

```text
0 hold_state
1 absolute_pointer
2 relative_mouse
3 wheel_scroll
```

说明：

```text
press/release edge 不作为输入字段。
edge 可由相邻两帧 down state 差分获得。
```

## 输出

### action_plan

```text
shape = B × 16 × 150
```

含义：

```text
未来 16 个控制步的动作计划
```

如果 policy 以 20Hz 运行：

```text
1 step = 50ms
16 steps = 800ms
```

执行时通常只执行第 1 个 step，下一帧重新推理。

### action_step

```text
dim = 150
```

字段：

```text
key_down_logits:             128
mouse_button_down_logits:      5

pointer_xy_mean:               2
pointer_xy_logstd:             2

mouse_delta_mean:              2
mouse_delta_logstd:            2

wheel_delta_mean:              2
wheel_delta_logstd:            2

action_mode_logits:            4
step_confidence_logit:         1
```

合计：

```text
128 + 5 + 2 + 2 + 2 + 2 + 2 + 2 + 4 + 1 = 150
```

最终输出：

```text
outputs:
  shape = B × 2400
```

切片：

```text
action_plan:
  slice = [0, 2400)
  reshape = B × 16 × 150
```

## 输出解析

### 键盘

```text
key_down = sigmoid(key_down_logits)
```

含义：

```text
每个键在该 step 的目标按住状态
```

执行器根据当前状态和目标状态推导：

```text
0 → 1: press
1 → 1: hold
1 → 0: release
0 → 0: idle
```

### 鼠标按钮

```text
mouse_button_down = sigmoid(mouse_button_down_logits)
```

含义：

```text
每个鼠标按钮在该 step 的目标按住状态
```

点击：

```text
step t:   left_down = 1
step t+1: left_down = 0
```

拖动：

```text
step t:   left_down = 1, pointer_xy = start
step t+1: left_down = 1, pointer_xy = middle
step t+2: left_down = 1, pointer_xy = end
step t+3: left_down = 0
```

### 连续鼠标输出

```text
pointer_xy = sigmoid(pointer_xy_mean)
```

用于：

```text
absolute_pointer
```

范围：

```text
[0, 1]
```

```text
mouse_delta = tanh(mouse_delta_mean) * max_mouse_delta
```

用于：

```text
relative_mouse
```

```text
wheel_delta = tanh(wheel_delta_mean) * max_wheel_delta
```

用于：

```text
wheel_scroll
```

`logstd` 表示连续动作不确定性，用于训练 loss 和置信度评估。

### action_mode

```text
action_mode = softmax(action_mode_logits)
```

定义：

```text
0 hold_state:
  不使用 pointer_xy / mouse_delta / wheel_delta
  只更新键盘和鼠标按钮目标状态

1 absolute_pointer:
  使用 pointer_xy
  用于普通 GUI、浏览器、菜单、2D UI

2 relative_mouse:
  使用 mouse_delta
  用于 FPS / 3D 游戏视角控制

3 wheel_scroll:
  使用 wheel_delta
  用于页面滚动、地图缩放、列表滚动
```

键盘和鼠标按钮状态不受 `action_mode` 限制，任何 mode 下都可以输出目标按住状态。

## 输入编码

以下用：

```text
C = model_dim
```

### Feature Encoder

输入：

```text
feature_buffer: B × 64 × Dv
```

计算：

```text
f = Linear(feature_buffer, Dv → C)
f = SiLU(f)
f = Linear(f, C → C)
```

输出：

```text
feature_tokens: B × 64 × C
```

### Action Encoder

输入：

```text
action_history: B × 64 × 144
```

计算：

```text
a = Linear(action_history, 144 → C)
a = SiLU(a)
a = Linear(a, C → C)
```

输出：

```text
action_tokens: B × 64 × C
```

### Task Encoder

输入：

```text
task_intent: B × Dt
```

计算：

```text
g = Linear(task_intent, Dt → C)
g = SiLU(g)
g = Linear(g, C → C)
g = Unsqueeze(g, dim=1)
```

输出：

```text
task_token: B × 1 × C
```

### Temporal Position Embedding

```text
pos_embedding:
  shape = 1 × 64 × C
  learnable = true
```

### Token Fusion

计算：

```text
x = feature_tokens
  + action_tokens
  + task_token
  + pos_embedding
```

广播规则：

```text
task_token: B × 1 × C
→ B × 64 × C
```

输出：

```text
x: B × 64 × C
```

## Temporal Transformer

### 总览

```text
input:
  B × 64 × C

blocks:
  standard: 8
  large:    12

output:
  B × 64 × C
```

### Transformer Block

输入：

```text
x: B × 64 × C
```

#### Causal Self-Attention

```text
n = LayerNorm(x)
qkv = Linear(n, C → 3C)
q, k, v = reshape(qkv, B, 64, 3, heads, head_dim)
```

其中：

```text
standard:
  C = 1024
  heads = 16
  head_dim = 64

large:
  C = 1536
  heads = 24
  head_dim = 64
```

计算：

```text
score = (q @ k^T) / sqrt(head_dim)
score = ApplyCausalMask(score)
attn = Softmax(score)
z = attn @ v
z = ConcatHeads(z)
z = Linear(z, C → C)
y = x + z
```

形状：

```text
score: B × heads × 64 × 64
z:     B × 64 × C
y:     B × 64 × C
```

#### MLP

```text
m = LayerNorm(y)
m = Linear(m, C → 4C)
m = GELU(m)
m = Linear(m, 4C → C)
out = y + m
```

输出：

```text
out: B × 64 × C
```

## Latest Token Select

Transformer 输出：

```text
x: B × 64 × C
```

取最后一个时间步：

```text
current_token = x[:, -1, :]
```

输出：

```text
current_token: B × C
```

含义：

```text
当前时刻的时序摘要
```

## Temporal Hydra Head

### Hydra Residual Block

输入：

```text
x: B × C
```

计算：

```text
a = Linear(x, C → 2C)
a = ReLU(a)
a = Linear(a, 2C → C)
y = ReLU(x + a)

b = Linear(y, C → 2C)
b = ReLU(b)
b = Linear(b, 2C → C)
out = ReLU(y + b)
```

输出：

```text
out: B × C
```

### Shared Hydra

输入：

```text
current_token: B × C
```

计算：

```text
h = HydraResidualBlock(current_token)
h = HydraResidualBlock(h)
```

输出：

```text
h: B × C
```

### Action Plan Head

设：

```text
M = C
O = 2400
```

计算：

```text
p = Linear(h, C → M)
p = ReLU(p)

r = Linear(p, M → M)
r = ReLU(r)
r = Linear(r, M → M)
p = ReLU(p + r)

action_plan_raw = Linear(p, M → O)
```

输出：

```text
action_plan_raw: B × 2400
```

reshape：

```text
action_plan: B × 16 × 150
```

## 形状汇总

### Standard

```text
feature_buffer:
  B × 64 × 4096

task_intent:
  B × 4096

action_history:
  B × 64 × 144

feature_tokens:
  B × 64 × 1024

action_tokens:
  B × 64 × 1024

task_token:
  B × 1 × 1024

transformer:
  B × 64 × 1024

current_token:
  B × 1024

action_plan_raw:
  B × 2400

action_plan:
  B × 16 × 150
```

### Large

```text
feature_buffer:
  B × 64 × 8192

task_intent:
  B × 8192

action_history:
  B × 64 × 144

feature_tokens:
  B × 64 × 1536

action_tokens:
  B × 64 × 1536

task_token:
  B × 1 × 1536

transformer:
  B × 64 × 1536

current_token:
  B × 1536

action_plan_raw:
  B × 2400

action_plan:
  B × 16 × 150
```

## 训练标签构造

从录制数据构造：

```text
feature_buffer:
  来自 vision hidden_state history

task_intent:
  来自用户任务文本 encoder

action_history:
  过去 64 个动作步的实际键鼠状态

action_plan label:
  未来 16 个动作步的实际键鼠状态
```

键盘/鼠标按钮标签使用：

```text
down state
```

不使用：

```text
press edge
release edge
```

连续鼠标标签：

```text
absolute_pointer:
  pointer_xy

relative_mouse:
  mouse_delta_xy

wheel_scroll:
  wheel_delta_xy
```

## v0.1 固定决策

```text
1. 输入只保留 feature_buffer、task_intent、action_history。
2. 删除 app_context。
3. 删除 runtime_state。
4. action_history 只记录按住状态，不记录 press/release edge。
5. 输出只包含 future action_plan。
6. 键盘输出为目标 keys_down。
7. 鼠标按钮输出为目标 mouse_buttons_down。
8. 点击、拖动、长按都由连续 step 的 down state 变化表示。
9. policy 主干沿用 openpilot temporal transformer + latest token + hydra head。
10. standard 约 1.35 亿参数，large 约 4.21 亿参数。
```
