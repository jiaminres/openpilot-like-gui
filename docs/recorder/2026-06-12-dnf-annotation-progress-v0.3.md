# DNF 标注进展 v0.3

日期：2026-06-12

本文记录 `D:\dnf-session` 当前人工/半自动标注进展。它不是最终规范文件，而是当前数据集的标注状态日志。

## 当前数据状态

录制目录：

```text
D:\dnf-session
```

当前已写入：

```text
steps: 26710
task_segments: 42
frame_intent_overrides: 233
intent_segments: 2
training_segments: 2
```

训练导出探针：

```text
outputs/dnf_annotation_work/gui_action_records_v0.3_probe.jsonl
records: 26709
excluded records: 458
records with task_segment: 26709
records with intent_segment: 652
```

## 任务段切分

当前任务段已经覆盖完整录制：

```text
0 -> 26710
```

一致性检查：

```text
outputs/dnf_annotation_work/task_segments_v0.3_consistency_report.json
issue_count: 0
```

重要切分节点：

```text
0-9252:
  保留 v0.2 已复核的技能整理、任务接取、早期主线地下城、06:43-20:06 主线地下城循环。

9252-9554:
  地下城后背包与装备整理，优先高名望装备。

9554-9699:
  录制中断/外部窗口覆盖片段，不参与 loss。

9699-10350:
  城镇任务交接、任务面板、剧情过场、进入雪山区域前准备。

10350-14025:
  雪山区域主线地下城组。

14025-14718:
  城镇任务对话、地图选择、剧情过场，进入下一片主线区域。

14718-18421:
  红色城镇与战场区域主线地下城组。

18421-18956:
  任务面板进入下一地下城阶段。

18956-19306:
  集中装备/背包处理。

19306-23006:
  后续主线地下城推进、任务面板、区域选择和火山/荒地相关地下城组。

23006-26396:
  剧情过场、城镇任务交接、竹林区域、工业设施区域地下城组。

26396-26710:
  录制收尾噪声和外部窗口覆盖片段，不参与 loss。
```

每个任务段的 `end_step - 1` 都已写入任务交接意图，统一以前缀开始：

```text
任务完成：下一步...
```

## 训练有效性

当前写入两个训练废弃区间：

```json
[
  {
    "start_step": 9554,
    "end_step": 9699,
    "mode": "exclude",
    "reason": "external_overlay_or_recording_discontinuity"
  },
  {
    "start_step": 26396,
    "end_step": 26710,
    "mode": "exclude",
    "reason": "external_overlay_or_recording_discontinuity"
  }
]
```

口径：

```text
废弃片段仍保留在上下文中。
训练时不对这些 source step 的动作/意图计算 loss。
```

## 意图标注

当前普通单帧意图：

```text
191 条非任务交接意图帧通过质量扫描。
```

新增起点意图：

```text
v0.3 批量补充 30 条任务段起点意图。
不覆盖已有手工标注。
```

当前区间意图：

```text
9252-9554:
  集中整理背包和装备，优先保留高名望装备，低价值装备可出售或丢弃。

18956-19306:
  集中处理地下城掉落装备和背包空间，保留高名望装备并清理低价值物品。
```

## 关键帧修正

已执行一次普通意图帧质量扫描：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v0.3_after_fix.json
checked: 191
issue_count: 0
```

已修正：

```text
step 683 的“进入下个地图”没有动作变化。
已移动到 step 681，对应 KEY_UP press_edge。
```

## 当前仍需继续

后续标注仍需继续完善：

```text
1. 06:55 之后的刷图细粒度 press_edge 意图仍较稀疏。
2. 需要继续补充地下城内关键房间入口、领主房、拾取金币、异常路线修正等普通意图。
3. 需要继续抽查新补任务段起点的鼠标位置和按键状态，必要时手工修正 input_state。
4. 需要结合用户后续标注习惯，回填和调整已有 v0.3 半自动意图。
```

## 2026-06-12 普通意图批量补充 v0.4-v0.8

已追加 5 个普通意图批次：

```text
v0.4: 06:56-08:45，高置信清怪/地图选择/结算跳过，新增 20 条。
v0.5: 08:50-10:41，高置信清怪/对话跳过，新增 34 条。
v0.6: 10:45-12:33，高置信清怪/对话跳过，新增 42 条。
v0.7: 12:36-14:29，高置信清怪/对话跳过，新增 41 条。
v0.8: 14:31-16:43，地下城清怪 + 城镇任务交接/地图选择，新增 51 条。
```

累计状态：

```text
frame_intent_overrides: 421
intent_segments: 2
task_segments: 42
training_segments: 2
```

最新普通意图机械质量扫描：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v0.8.json
checked: 379
issue_count: 0
```

当前进度口径：

```text
06:55-16:43 的抽样 press_edge 候选已完成一轮高置信补充。
16:43-20:06 尚未进行细粒度普通意图补充。
原始 press_edge 数量很高，不应逐帧全标；刷怪段只保留稀疏短标签，语义/异常/任务交接帧优先更详细。
```

## 2026-06-12 普通意图批量补充 v0.9

已追加：

```text
v0.9: 16:44-20:04，紫色空间、工业设施、火山区域地下城清怪 + 少量 NPC 对话跳过，新增 71 条。
```

累计状态：

```text
frame_intent_overrides: 492
intent_segments: 2
task_segments: 42
training_segments: 2
```

最新普通意图机械质量扫描：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v0.9.json
checked: 450
issue_count: 0
```

当前进度口径更新：

```text
06:55-20:06 的抽样 press_edge 候选已完成一轮高置信补充。
20:06 之后尚未进行同等粒度普通意图补充。
20:06 之后混有背包整理、外部窗口覆盖、城镇任务交接、地图选择和多段地下城，后续应分场景处理，不能简单批量标为清怪。
```

## 2026-06-12 普通意图批量补充 v1.0

已追加：

```text
v1.0: 20:07-24:41，背包/装备整理、城镇任务交接、地图确认、雪山地下城清怪和少量 NPC 对话跳过，高置信度新增 97 条。
```

累计状态：

```text
frame_intent_overrides: 589
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.0.json
checked: 547
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.0_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 589
issue_count: 0
```

同步修补训练进食链路：

```text
guipilot.data.recording_session.iter_recording_session_action_records
新增 metadata.assistant_intent：
  1. 单帧文字覆盖优先；
  2. 单帧显式置空会屏蔽区间意图；
  3. 没有单帧覆盖时继承 intent_segment。
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 588
with_assistant_intent: 1221
assistant_intent_sources:
  frame_override: 588
  intent_segment: 633
```

已验证：

```text
.\.venv\Scripts\python.exe -m pytest tests\test_recording_session_export.py -q
6 passed
```

## 2026-06-12 普通意图批量补充 v1.1

已追加：

```text
v1.1: 24:43-31:59，雪山地下城清怪、结算确认、回城任务交接、世界地图选择、区域传送、背包装备整理等高置信度稀疏意图，新增 166 条。
```

累计状态：

```text
frame_intent_overrides: 755
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.1.json
checked: 713
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.1_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 755
issue_count: 0
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 754
with_assistant_intent: 1387
assistant_intent_sources:
  frame_override: 754
  intent_segment: 633
```

当前进度口径更新：

```text
06:55-31:59 的抽样 press_edge 候选已完成一轮高置信度稀疏意图补充。
32:00 之后仍需生成候选页并继续审阅。
```

## 2026-06-12 普通意图批量补充 v1.2

已追加：

```text
v1.2: 32:00-40:05，红色场景地下城、夜间竹林/墓地地下城、回城任务交接、任务手册确认、地图选择、背包装备查看等高置信度稀疏意图，新增 100 条。
```

本轮新增了标注辅助脚本：

```text
scripts/annotation_press_edge_sheets.py
用途：按训练目标口径生成未标注 press_edge 候选 contact sheet。
原则：排除已有 frame_intent_overrides 和训练废弃段，只展示当前帧到下一帧出现新按下的键盘/鼠标按键。
```

累计状态：

```text
frame_intent_overrides: 855
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.2.json
checked: 813
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.2_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 855
issue_count: 0
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 854
with_assistant_intent: 1487
assistant_intent_sources:
  frame_override: 854
  intent_segment: 633
```

当前进度口径更新：

```text
06:55-40:05 的抽样 press_edge 候选已完成一轮高置信度稀疏意图补充。
40:05 之后仍需生成候选页并继续审阅。
```

## 2026-06-12 普通意图批量补充 v1.3

已追加：

```text
v1.3: 40:05-42:30，任务手册确认、地图选择夜间溪流、夜间溪流清怪、集中装备处理、室内地下城起始清怪等高置信度稀疏意图，新增 33 条。
```

累计状态：

```text
frame_intent_overrides: 888
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.3.json
checked: 846
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.3_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 888
issue_count: 0
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 887
with_assistant_intent: 1514
assistant_intent_sources:
  frame_override: 887
  intent_segment: 627
```

当前进度口径更新：

```text
06:55-42:30 的抽样 press_edge 候选已完成一轮高置信度稀疏意图补充。
42:30 之后仍需生成候选页并继续审阅。
```

## 2026-06-12 普通意图批量补充 v1.4

已追加：

```text
v1.4: 42:30-50:00，补充地下城结算/对话、背包装备查看、角色/任务/地图入口、火山/荒地/石桥/洞穴地下城推进等高置信度稀疏意图，新增 132 条。
```

累计状态：

```text
frame_intent_overrides: 1020
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.4.json
checked: 978
skipped: 42
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.4_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 1020
issue_count: 0
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 1019
with_assistant_intent: 1646
assistant_intent_sources:
  frame_override: 1019
  intent_segment: 627
```

当前进度口径更新：

```text
06:55-50:00 的抽样 press_edge 候选已完成一轮高置信度稀疏意图补充。
50:00 之后仍需生成候选页并继续审阅。
```

## 2026-06-12 普通意图批量补充 v1.5

已追加：

```text
v1.5: 50:00-57:24，补充剧情/城镇/任务面板衔接、竹林短地下城、工业设施多段地下城、地图选择、结算/背包和录制排除段前交接等高置信度稀疏意图，新增 168 条。
```

累计状态：

```text
frame_intent_overrides: 1188
intent_segments: 2
task_segments: 42
training_segments: 2
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v1.5.json
checked: 1146
skipped: 42
issue_count: 0

outputs/dnf_annotation_work/task_segments_v1.5_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 1188
issue_count: 0
```

真实数据 loader 统计：

```text
records: 26709
excluded: 458
with_task: 26709
with_intent_segment: 652
frame_intent_override: 1187
with_assistant_intent: 1814
assistant_intent_sources:
  frame_override: 1187
  intent_segment: 627
```

最终进度口径：

```text
06:55-57:24 的抽样 press_edge 候选已完成一轮高置信度稀疏意图补充。
57:23-58:04 已标记为录制收尾噪声/外部覆盖排除段，保留上下文但不参与 loss。
当前 session.json 任务段覆盖 0-26710，训练排除段、一致性检查和 loader 消费检查均通过。
```

## 2026-06-12 第二轮精细化标注 v2.0-v2.1

已针对粗粒度普通意图和点击时序做第二轮精修：

```text
v2.0:
  生成现有标注复核 contact sheet：
    scripts/annotation_refinement_sheets.py
    outputs/dnf_annotation_work/refine_v2_coarse_4200_5724_*.png
    outputs/dnf_annotation_work/refine_v2_task_ui_full_*.png
    outputs/dnf_annotation_work/refine_v2_clicks_after_*.png

  写入批次：
    outputs/dnf_annotation_work/intent_refinement_batch_v2.0_utf8.json

  替换 625 条：
    597 条原“清怪。”/“清怪”粗标签改为房间起始、房内方向移动/站位、释放技能清怪、普通攻击补刀、清怪后根据右上角小地图/房间出口进入下个房间。
    28 条任务手册、地图入口、任务段衔接、具体主线任务文本补充。

v2.1:
  写入批次：
    outputs/dnf_annotation_work/intent_refinement_batch_v2.1_click_timing_utf8.json

  替换 24 条：
    将没有 MOUSE_LEFT press_edge 的“点击...”文字改为“从结算页继续”“靠近 NPC/交互点”“右键选择装备”等真实动作语义。

  训练排除段向前扩 1 帧：
    9554-9699 -> 9553-9699
    26396-26710 -> 26395-26710
    原因：这两个源帧的下一帧已进入录制中断/外部覆盖，鼠标坐标越界，不应对该动作计算 loss。
```

本轮补充的具体任务语义包括：

```text
午夜行动 -> 击退杂技团
到达心脏的利刃
寻找线索：前往新皇都根特找皇帝艾丽婕谈谈
决战哈尔特山
哈尔特山追击战：前往哈尔特山敌人据点找回研究资料
苦恼加深
坚强的意志：进入泽尔峡谷并与琳赛·罗森继续推进
```

累计状态：

```text
frame_intent_overrides: 1188
unique intent texts: 380
exact "清怪。": 0
exact "清怪": 0
右上角地图/小地图相关意图: 36
task_segments: 42
intent_segments: 2
training_segments: 2
excluded records: 460
```

本轮检查结果：

```text
outputs/dnf_annotation_work/intent_frame_quality_report_v2.1.json
checked: 1146
skipped:
  task_terminal: 42
issue_count: 0

outputs/dnf_annotation_work/click_position_timing_report_v2.1.json
checked_click_like_frames: 118
skipped:
  task_terminal_checked: 26
  excluded: 3
issue_count: 0

outputs/dnf_annotation_work/task_segments_v2.1_consistency_report.json
steps: 26710
task_segments: 42
frame_intents: 1188
issue_count: 0

outputs/dnf_annotation_work/loader_stats_v2.1.json
records: 26709
excluded: 460
with_task: 26709
with_intent_segment: 652
frame_intent_override: 1187
with_assistant_intent: 1814
assistant_intent_sources:
  frame_override: 1187
  intent_segment: 627
```

已验证：

```text
.\.venv\Scripts\python.exe -m pytest tests\test_recording_session_export.py tests\test_gui_recorder_app.py -q
30 passed
```
