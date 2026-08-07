# 文档导航

这里同时保存两类资料：

- **当前手册**：跟随现有代码维护，可以直接照着操作。
- **设计记录**：保留方案演进、实验过程和审计结论，适合追溯背景，不一定代表当前接口。

第一次接触项目，先读当前手册。遇到某个实现为什么存在，再去翻对应日期的设计记录。

## 当前手册

| 文档 | 适合解决的问题 |
| --- | --- |
| [录制与标注](recording.md) | 如何启动工作台、选择桌面区域、录制、续录和检查 Session |
| [训练与恢复](training.md) | 如何准备模型、配置显存与内存、启动训练、读指标和恢复 Checkpoint |
| [DNF 标注规范](recorder/2026-06-12-dnf-annotation-guidelines-v0.1.md) | DNF 数据应按什么粒度划分局部任务和意图 |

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
