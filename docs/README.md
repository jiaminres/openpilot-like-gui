# 文档导航

当前训练入口见 [训练与恢复](training.md)。QDA W4、视觉 LoRA、冻结投影加速与验证方法见 [单卡 MXFP8 训练与容量验证](mxfp8-training.md)。

这里同时保存两类资料：

- **当前手册**：跟随现有代码维护，可以直接照着操作。
- **设计记录**：保留方案演进、实验过程和审计结论，适合追溯背景，不一定代表当前接口。

第一次接触项目，先读当前手册。遇到某个实现为什么存在，再去翻对应日期的设计记录。

新录制、标注和原生 Qwen 训练请先读 [事件合并与原生动作](prediction-windows.md)。下方带日期的决策帧、旧标签和扩词表实验属于历史方案，不能据此解释新训练的样本游标。

2026-11-15的实验从原始Qwen3.8 fresh训练，使用严格全局逆词频目标、程序固定入口/格式换行mask，正文换行仍监督。2026-11-16增加共享操作协议后改为从该路线的117模型／Adam40衔接独立新阶段、Session2从头；不是恢复旧1364或把原游标1863当成新阶段进度。录制场景提示词不改，协议自动附加并保存全文与校验值，训练／评估／执行统一恢复；旧产物缺字段保持legacy。这是旧扩词表的历史实验；当前原生训练目标见[训练与恢复](training.md)。

## 当前手册

当前默认使用原生词表、十进制绝对坐标与键鼠短码。扩词表、语义初始化、分阶段训练等内容是旧实验或兼容路径。

| 文档 | 适合解决的问题 |
| --- | --- |
| [录制与标注](recording.md) | 如何启动工作台、选择桌面区域、录制、续录和检查 Session |
| [训练与恢复](training.md) | 当前样本合同、共享操作协议、损失配置、资源预算、严格恢复与新阶段衔接 |
| [动作时序与合并](prediction-windows.md) · [短码速查](window_action_pairs.md) | 如何表示键鼠状态、拖拽轨迹和排队动作 |
| [执行页与多轮会话](execution-missions.md) | 常驻模型、桌面取框、发送与暂停、文字历史和规则授权 |
| [DNF 子任务意图工作要求](recorder/dnf-intention-guidelines.md) | F7 切段、技能和键位核实、NPC 对话、异常恢复与验收示例 |

## 架构与协议记录

这些文档说明项目最初的模型结构、视觉路径、动作词表和内存方案。文件名中的日期和版本号就是它们的有效时间点。

- [GUI VLA 总体蓝图](2026-06-07-guivla-qwen36-openpilot-like-blueprint-v0.1.md)
- [GUI policy 与 openpilot-like 视觉方案](2026-06-07-gui-policy-openpilot-like-v0.1.md)
- [历史视觉输入协议](2026-06-05-gui-vision-schema-v0.1.md)
- [GUI action token 词表](2026-06-07-gui-action-token-vocab-qwen36-v0.1.md)
- [训练内存预算草案](2026-06-08-training-memory-budget-draft-v0.1.md)
- [Recorder Session 设计记录](recorder/2026-06-09-recorder-session-design-v0.1.md)

## 实施、构建与审计记录

这部分主要用于复盘问题，不建议把其中的命令直接当作今天的安装步骤。当前命令以根目录 README、现行手册和 `--help` 为准。

- [客户端训练生产测试](2026-11-11-client-training-production-test.md)：旧合同的客户端A/B、续训、损失和资源证据，不等于现行合同验收。
- [客户端生产前检查](2026-11-10-client-preproduction-review.md)：较早四页检查与GPU失败记录。
- [七项修整实施与验证](2026-11-10-renewal-implementation.md)：当时的默认值、代码和CPU/GPU边界。
- [Recorder 需求实施日志](recorder/2026-06-10-recorder-requirements-implementation-log.md)
- [训练客户端整合日志](2026-06-13-training-client-integration-log.md)
- [训练代码审计交接](2026-07-10-training-audit-handoff.md)
- [Windows 训练算子整合记录](training/2026-06-15-training-operator-stack-windows-log.md)
- [FlashAttention Windows 构建记录](training/2026-06-15-flash-attn-windows-build-log.md)
- [Liger Kernel Windows 整合记录](training/2026-06-15-liger-kernel-windows-build-log.md)
- [代码注释工作记录](代码注释工作文档.md)

## 判断信息是否仍然有效

出现冲突时，按下面的顺序判断：

1. 当前代码和测试。
2. 命令的 `--help` 输出。
3. 本目录中的当前手册。
4. 带日期的设计稿、构建日志和审计记录。

历史文档不会为了追随代码而反复改写。保留旧结论，才能看清一次调度、缓存或数据协议为什么发生过变化。
