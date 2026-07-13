# 训练流程全面审计暂停交接日志

日期：2026-07-11
状态：按用户要求暂停，当前工作树尚未提交
本轮开始时基准提交：`fcb0c3a 对齐会话增量批次与连续缓存`

## 一、暂停时的工作树约束

- 当前有 28 个已修改文件，包含训练数据、continuous cache、参数传输、checkpoint、CLI、模型和测试代码。
- 不要使用 `git reset --hard`、`git checkout --` 或 `git clean` 清理现场。
- `guipilot/guipilot/capture/preprocess.py`、`guipilot/guipilot/models/gui_tokens.py` 中包含用户已有修改，后续必须基于当前内容继续处理。
- `third_party/causal-conv1d` 子模块处于 dirty 状态，不属于本轮清理范围。
- `tmp/` 是未跟踪目录，不属于本轮清理范围。
- 本轮没有创建 commit；恢复工作后应先重新审阅 `git diff`，再按功能目标拆分提交。

## 二、本轮已经完成的关键修复

### 1. continuous cache 与位置编码

- 修复 suffix 使用 committed KV cache 时 RoPE 位置仍从 0 开始的问题。
- `prepare_gui_vla_inputs_embeds` 新增显式 `position_offset`；生产训练路径根据 cache 当前长度生成局部、无状态的位置编号。
- 新增 `qwen_local_sequence_position_ids`，直接根据当前 batch 生成 `[3, B, T]` 位置，不读写共享的 `qwen_model.rope_deltas`。
- padding token 的位置保持为 0，真实 suffix token 才叠加 committed prefix 长度。
- 保留普通推理调用原有 Qwen generation 状态机，训练路径不再依赖其跨调用可变状态。

### 2. gated-delta recurrent state 正确性

- 修复 `_torch_qwen_boundary_gated_delta_state` 在完成 chunk 内 value 变换后，仍使用原始 `value_chunks` 更新 recurrent state 的错误。
- 现在边界状态使用实际参与 attention 的变换后 value。
- 新增逐 token 朴素递推对照测试，验证 chunk 边界状态数值一致。

### 3. 梯度累积归一化

- 修复 supervised-token denominator 预览发生在 cycler cursor 前进之后的问题。
- 现在先规划当前 accumulation window 和监督 token 总数，再获取当前 batch，避免漏掉窗口首 batch 并错误包含后续 batch。
- 短 accumulation window 仍按其真实监督 token 数归一化。

### 4. KV block pool 完整性

- `FullAttentionKVBlockPool.release` 在修改 free/allocated 状态前先拒绝重复 block id，避免部分释放后才失败。
- block table 校验拒绝重复 id，避免不同逻辑位置别名到同一 KV 存储区。
- CUDA suffix 预留容量按 128-token SDPA 对齐边界向上取整，再换算为 KV blocks，避免 block size 与 kernel padding 粒度不一致时池容量不足。

### 5. runtime 清理顺序

- `_QwenLoraResidentTrainingRuntime.close()` 改为逐阶段清理并聚合异常。
- 清理顺序覆盖 manager、参数传输池、CUDA 同步、resident optimizer、模型参数驱逐和 allocator cache。
- 即使前一个清理阶段报错，也会继续执行剩余阶段，降低线程池、CUDA event 和设备 storage 遗留风险。

### 6. 生产路径收紧与死代码清理

- 删除已经失效的 CUDA global sampler 指标、采样环境变量兼容别名及辅助函数。
- 删除 session training 中不再使用的完整 context/history 兼容 helper 和单样本图像构造路径。
- 删除 `CpuResidentVisualOptimizer` 旧别名。
- 清理本轮核心模块无效 import 和局部变量；核心文件 Ruff 检查已通过。

### 7. GUI recorder 回调异常

- 修复 `except ... as exc` 中的异常变量被延迟 Tk callback 捕获后失效的问题。
- callback 现在在创建时绑定格式化后的错误字符串，不会在稍后执行时触发 `NameError`。

## 三、当前工作树中较早已完成但尚未提交的改动

这些改动也在同一 dirty worktree 中，恢复任务时不能误删：

- 训练样本改为 linked history/segment 结构，避免每个 sample 常驻展开一份完整历史 token。
- compact/session 边界禁止混入同一 micro batch，并使用流式 prefix metadata。
- resident 参数 CPU bucket、GPU bucket view、H2D staging 和 transfer slot 路径收紧。
- resident CPU optimizer 的 fp32 master、bf16 gradient/reload staging 及 bucket 对齐处理。
- 生产 checkpoint 改为模型目录语义，并增加 HF 风格 sharded safetensors、训练状态 manifest 和校验逻辑。
- CLI、日志、session 数据源和生产训练入口的兼容分支清理。
- GUI token/action 协议、意图标注和 history frame sampling 设计调整。

## 四、验证结果

### 已通过

```powershell
.\.venv\Scripts\ruff.exe check `
  guipilot\guipilot\data\session_training.py `
  guipilot\guipilot\models\qwen_gui_vla.py `
  guipilot\guipilot\training\async_pipeline.py `
  guipilot\guipilot\training\cli.py `
  guipilot\guipilot\training\continuous_batch.py `
  guipilot\guipilot\training\qwen_lora_resident_training.py
```

结果：核心修改文件全部通过。

```powershell
.\.venv\Scripts\python.exe -m compileall -q guipilot\guipilot scripts tests
```

结果：通过。

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_gui_vla_forward.py `
  tests\test_qwen_lora_resident_training.py `
  tests\test_continuous_batch.py `
  tests\test_session_training.py --tb=short
```

结果：111 项定向回归全部通过；只有 PyTorch `torch.jit` 弃用警告。

```powershell
.\.venv\Scripts\python.exe -m pytest -q --tb=short
```

结果：完整 461 项测试全部通过；只有 PyTorch `torch.jit` 弃用警告。

```powershell
git diff --check
```

结果：通过；只有 Git 提示未来可能把 LF 转为 CRLF，没有空白错误。

### 本轮未执行

- 没有运行真实 Qwen 35B、CUDA、session 数据的 CLI 冒烟训练。该验证需要大模型目录、训练数据和完整 GPU 资源，应在继续审计并补齐下列问题后执行。

## 五、已经发现但尚未完成的问题

### P0：继续前优先处理

1. **删除 reusable cache 的 full-batch delta 兼容路径**

   生产 `SessionTrainingBatchCycler` 在 reusable state 有效时已经按 committed prefix 构造 delta 输入，但 `_prepare_qwen_session_continuous_cache_training_batch` 仍接受 omitted prefix 为 0，并调用 `_build_continuous_delta_suffix_batch` 二次切分完整 batch。

   建议：生产路径强制所有 omitted prefix length 等于 committed base length；删除 `_build_continuous_delta_suffix_batch`、`_right_pad_1d`、`_slice_delta_suffix_history` 及对应旧测试。该旧函数此前还残留未使用的 history start 变量，说明路径已经与当前数据模型脱节。

2. **runtime 构造失败时的确定性回收**

   `_build_qwen_lora_resident_training_runtime` 返回前会依次创建模型、CPU store、optimizer、manager、transfer pool 等对象。中途异常目前主要依赖 Python 局部引用释放，尚未统一使用 `ExitStack` 做所有权转移。

   建议：构建阶段把已创建资源逐项注册到 `ExitStack`；runtime 成功接管后再 `pop_all()`，保证任一初始化阶段失败都能关闭线程池、stream/event 和 storage。

3. **checkpoint segment 与梯度累积边界**

   `run_qwen_lora_resident_training_loop` 每个 segment 重新规划 accumulation window。固定 step 保存间隔已要求能被 accumulation steps 整除，但 epoch callback 或 resume 后到下次保存的任意短 segment 仍可能提前形成一次参数更新。

   当前归一化数值是正确的，不会直接造成 loss 缩放错误，但 optimizer update cadence 会改变。建议把 accumulation 状态跨 segment 保存，或让 checkpoint callback 不再通过拆分训练 loop 实现。

4. **并发推理中的 `rope_deltas` 状态**

   生产训练已经使用无状态位置编号；普通 `GuiVLAModel.forward` 仍沿用 Qwen generation 的共享 `rope_deltas`。单生成流符合原模型设计，但多客户端/多 session 共用一个模型对象时需要确认该状态是否按请求隔离。

### P1：性能与内存优化

1. **full-attention cache 仍会物化 dense K/V**

   read-only committed cache 在每层仍会生成 dense base K/V 并与 suffix K/V 拼接。它不是泄漏，但会增加峰值显存和 copy。若要替换，需要支持训练反向的 paged/blocked attention；vLLM 推理 paged attention 不能直接替代该训练路径。

2. **linear cache 的 batch 扩展每 step 分配**

   `_linear_cache_store_for_batch` 在 `B > 1` 时会创建并复制新的 GPU cache store。引用会释放，不属于泄漏，但会产生 allocator 和 copy 开销。后续可按最大 batch 预分配复用 store/ring。

3. **初次 replay 的历史图片重复解码**

   多样本共享历史在初次 replay 时仍可能逐样本解码相同 frame pair。现有缓存能限制部分开销，但仍可按 frame path/frame pair 在 batch 构造阶段去重，再建立 view/index 映射。

4. **full-attention mask API 注释不清晰**

   `qwen_create_causal_mask` 在 suffix-only 输入时先产生 `[B, Q]` mask，后续 `_expand_flash_attention_mask_for_cached_kv` 再补 committed prefix。行为当前正确，但注释容易让维护者误以为函数直接返回 `[B, KV]`，需要统一契约说明。

### P2：缺少的聚焦测试

- 增加 gradient preview 必须发生在 cycler cursor 前进之前的直接断言测试。
- 增加 runtime close 即使中间阶段失败仍继续清理，以及清理顺序的测试。
- 增加 `continuous_cache_block_size_tokens != 128` 时 suffix 对齐预留容量的边界测试。
- 增加多 session/并发推理位置状态隔离测试。

### P3：全仓静态检查遗留

全仓 Ruff 当前还有 44 项，核心训练文件已清零。剩余主要位于 `scripts/`：

- annotation 辅助脚本的未使用 import、变量和无占位符 f-string。
- 多个可执行脚本先调整 `sys.path` 再 import 项目模块，因此触发 E402；需要决定统一入口方式或按行显式豁免，不能盲目自动修复。
- `scripts/gui_recorder_app.py` 还有一个未使用局部变量，以及 `render_mouse`、`render_keyboard` 嵌套函数重复定义，需要单独审阅 UI 行为后整理。

## 六、恢复任务时的建议顺序

1. 确认现场，不做清理：

   ```powershell
   git status --short
   git diff --check
   git diff -- guipilot/guipilot/training/qwen_lora_resident_training.py
   ```

2. 先完成 P0-1，彻底删除 full-batch delta 兼容路径并更新测试。
3. 用 `ExitStack` 收紧 runtime 构建失败回收，并补 close/failure 测试。
4. 处理 accumulation 跨 segment 状态，再验证 checkpoint/resume 的 update cadence。
5. 执行完整单元测试。
6. 在真实 CUDA 环境运行 3 至 5 个 step 的 CLI 冒烟训练，检查 loss、KV pool、显存峰值、optimizer step 和 shutdown。
7. 审阅所有 diff 后，按“数据与 token 协议”“continuous cache/训练循环”“参数与优化器”“checkpoint/CLI”“测试”拆分中文 commit。

## 七、恢复时的验证命令

```powershell
.\.venv\Scripts\python.exe -m compileall -q guipilot\guipilot scripts tests
.\.venv\Scripts\ruff.exe check guipilot\guipilot scripts --output-format concise
.\.venv\Scripts\python.exe -m pytest -q --tb=short
git diff --check
```

说明：本轮为运行 Ruff 在现有 `.venv` 中安装了 `ruff 0.15.21`，未修改项目依赖文件。

## 八、2026-07-11 续审结果（最新状态，以本节为准）

### 已完成

1. 删除 reusable cache 的 full-batch delta 兼容路径，生产批次只接受与 committed prefix 对齐的增量输入。
2. runtime 构建改用 `ExitStack`，初始化中途失败会按依赖顺序关闭 manager、transfer pool、optimizer 和设备参数。
3. schedule 只运行一个连续训练 loop；epoch/checkpoint 回调不再切断梯度累积窗口。
4. M-RoPE delta 从共享模型字段迁移到每个请求自己的 cache，修复并发请求相互污染；增量位置只取完整 attention mask 的当前 suffix。
5. 单 step 清理改为独立执行，采样器或 cache 释放失败不会覆盖原始训练异常。
6. Qwen 视觉 grid metadata 保持在 CPU，缓存未命中时才搬运少量整数到 GPU，避免命中路径 GPU -> CPU 同步。
7. session compact 的 `history_context_ratio` 改为非关键历史软目标；关键历史允许超过比例，但仍严格受总上下文硬上限约束。
8. history frame pair 在同一 batch 内按路径和尺寸去重解码；full-attention 只读 base K/V 改为批量读取后一次拼接。
9. 修复 checkpoint 完整性：本地模型未实例化的 19 个 Qwen MTP 冻结权重进入独立 passthrough CPU store，不进入 H2D、pinning、optimizer 或显存生命周期，但会原样导出。
10. 生产保存若 `verified=False` 立即失败，不再把不可恢复 artifact 当训练成功。
11. checkpoint 先写隐藏 `.incomplete` staging，完整校验后再发布正式目录；旧正式目录通过 `.previous` 备份完成失败回滚，半成品不会被误识别为原生模型目录。
12. FLA 短 prefix 在 `T < H` 时产生的 head-first 启发式误报已在两个确认使用 `[B,T,H,D]` 的 chunk 调用点局部屏蔽；其它告警仍保留。

原第五节列出的 P0-1 至 P0-4 已全部完成，不再是待办项。

### 最新验证

```powershell
.\.venv\Scripts\python.exe -m compileall -q guipilot\guipilot scripts tests
.\.venv\Scripts\python.exe -m ruff check guipilot
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
```

- `compileall`：通过。
- `ruff check guipilot`：通过。
- 全量 pytest：470 项通过；只有 PyTorch `torch.jit` 弃用警告。
- `git diff --check`：通过；只有 Git 的 LF/CRLF 提示。

真实 CUDA CLI 冒烟使用 Qwen3.6-35B-A3B、`D:\dnf-session`、`D:\dnf-session2`，参数为 micro batch 1、gradient accumulation 1、LoRA rank 64、resident 4 GiB、pinned frozen 16 GiB、1 step：

- 数据样本 41,985，真实 epoch steps 41,985。
- loss `9.409698`。
- train step `30.703s`，完整 step `50.020s`。
- 训练进程峰值显存 `17.820 GiB`。
- checkpoint 写盘与校验约 60 秒，完整 artifact 约 `90.64 GB`。
- 模型 tensor 1,654 个，optimizer tensor 1,890 个，MTP tensor 19 个。
- 对原生模型 index 比对：缺失权重 0。
- manifest API 校验、`full_weight_coverage` 和 `verified` 均为 `True`。
- staging 在发布后消失，正式目录存在，训练锁已删除，进程退出码为 0。
- 三轮测试 artifact 已全部删除，约回收 179.6 GB。

本次真实训练发生在 FLA 误报局部屏蔽之前；屏蔽修改随后通过全量测试，但没有为一条日志再次生成 90 GB checkpoint。

### 尚未完成

1. **训练版 paged full attention**：read-only committed cache 仍会把 block pool 物化为 dense base K/V，再与 suffix 拼接。需要支持反向的 paged/blocked attention，不能直接套用 vLLM 推理 kernel。
2. **linear recurrent workspace 复用**：`B > 1` 时 batch-expanded linear state 仍会每 step 分配和复制；应按最大 batch 建立与 cache 生命周期一致的持久 workspace。
3. **M-RoPE 元数据同步**：`get_rope_index` 的 `mm_token_type_ids.tolist()` 在元数据已上 GPU 时仍可能触发一次小同步；可保留 CPU metadata 副本构造位置。
4. **显存采样线程开销**：`_CudaProcessMemorySampler` 每个 CUDA step 创建/回收线程并以 10ms 轮询 NVML/PDH。可改为 runtime 生命周期内的持久采样器。
5. **cache commit 的完全事务性**：full-KV committed tail 在最终状态发布前仍可能原位打包。当前前置校验降低了失败概率，但严格事务需要 copy-on-write tail block。
6. **writable replay 批处理**：detached replay 的 full-attention writable 路径仍按样本 write/read/stack，可进一步合并批量操作。
7. **真实 resume 冒烟**：本轮验证了完整 checkpoint 文件、manifest 和恢复身份字段，但没有从刚保存的 90 GB artifact 再启动一次 runtime；下一轮应至少执行一次 `max_steps=1` resume。
8. **生产规模配置验证**：真实冒烟使用 LoRA rank 64，尚未用目标 rank 2816、micro batch 2、gradient accumulation 4 复测当前最终代码。
9. **全仓 Ruff 遗留**：`scripts/` 和少量测试仍有 E402、未使用 import/局部变量及 recorder 重复嵌套函数；包目录 `guipilot` 已清零。应单独审阅脚本入口后处理，避免破坏可执行脚本的 `sys.path` 初始化。

### 下次恢复顺序

1. 先读本节并检查 `git status --short`，不要清理用户文件、dirty 子模块或 `tmp/`。
2. 优先做一次已验证 artifact 的真实 resume 冒烟，确认 optimizer step、epoch cursor、MTP passthrough 和 resident store 均能恢复。
3. 再处理 persistent linear-state workspace 和 persistent CUDA process sampler，这两项风险低于训练版 paged attention。
4. paged full attention 单独立项，先建立数值与梯度对照测试，再替换 dense K/V 路径。
5. 审阅 28 个 tracked diff 后，按功能目标拆分中文 commit；当前仍未提交。
