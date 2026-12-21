# 实时实验数据精细裁剪报告（2026-12-21）

- 原始目录（只读）：`C:\MineApp\Code\Multimodal_Imitation_Learning\Data\Yang_Realtime\three_model_live_20261221_141058_995563`
- 导出目录：`C:\MineApp\Code\Multimodal_Imitation_Learning\Data\Yang_Realtime\three_model_live_20261221_141058_995563_trimmed`
- 原始目录全部 1921 个文件前后哈希一致：True
- 导出校验通过：174 / 174

## 规则

- 起点：距离开始下降或开度开始张开（取较早者），之前保留15帧静止。
- 终点：从抓取闭合后开度和距离都稳定的第一帧算起，保留15帧；若更早重新张开或距离持续回升，在回升第一帧之前截断。
- 原始值和实时预测值原样保留，只增加 `trim_frame`、`trim_elapsed_s`。视频重新编码（mp4v），帧率不变。
- `synchronized_demo.mp4` 右侧曲线是录制时画好的，仍从原始第一帧画起，时间标签也是原始时间。

## 数量

| 尺寸 | 合格 | 待检查 |
|---|---|---|
| 20 mm | 52 | 4 |
| 30 mm | 59 | 2 |
| 40 mm | 55 | 2 |

## 待检查

| trial | 尺寸 | 保留帧 / 原始帧数 | 原因 |
|---|---|---|---|
| trial_20261221_142758_763360 | 20 mm | 5–65 / 66 | detection lost: 9 invalid frame(s), longest run 2 |
| trial_20261221_142839_453466 | 20 mm | 7–62 / 70 | detection lost: 5 invalid frame(s), longest run 2 |
| trial_20261221_142952_281169 | 20 mm | 11–83 / 89 | small movement at frame 26, then the hand pauses 8 frames before the approach; onset uncertain |
| trial_20261221_143234_554956 | 20 mm | 40–89 / 102 | hand not at rest before onset |
| trial_20261221_142307_760865 | 30 mm | 1–60 / 73 | timestamp gap 0.122 s |
| trial_20261221_142403_221511 | 30 mm | 8–86 / 332 | 2 separate approaches in one trial; only the first is exported |
| trial_20261221_141623_879624 | 40 mm | 19–104 / 119 | hand closes and re-opens before the final closure (repeated grasp) |
| trial_20261221_141827_220921 | 40 mm | 17–96 / 110 | small movement at frame 32, then the hand pauses 18 frames before the approach; onset uncertain |

## 合格但有备注

- trial_20261221_142803_380028（20 mm）：detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_142851_530254（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames); detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_142856_711988（20 mm）：detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_142937_540943（20 mm）：closure plateau has 13 frames (recording ends before 15 plateau frames)
- trial_20261221_143037_535253（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_143042_085900（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_143100_545833（20 mm）：closure plateau has 13 frames (recording ends before 15 plateau frames)
- trial_20261221_143123_288514（20 mm）：closure plateau has 12 frames (recording ends before 15 plateau frames)
- trial_20261221_143151_547123（20 mm）：closure plateau has 13 frames (recording ends before 15 plateau frames)
- trial_20261221_143253_845820（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_143320_567867（20 mm）：closure plateau has 12 frames (recording ends before 15 plateau frames)
- trial_20261221_143324_813769（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_143329_214719（20 mm）：closure plateau has 13 frames (recording ends before 15 plateau frames)
- trial_20261221_143405_626490（20 mm）：closure plateau has 12 frames (recording ends before 15 plateau frames)
- trial_20261221_143420_743568（20 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_143448_378760（20 mm）：closure plateau has 10 frames (recording ends before 15 plateau frames)
- trial_20261221_142010_494688（30 mm）：only 14 rest frames were recorded before onset; all kept; closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_142031_971467（30 mm）：closure plateau has 12 frames (recording ends before 15 plateau frames)
- trial_20261221_142056_067227（30 mm）：closure plateau has 13 frames (recording ends before 15 plateau frames)
- trial_20261221_142135_888301（30 mm）：closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_142533_546978（30 mm）：only 8 rest frames were recorded before onset; all kept; closure plateau has 14 frames (recording ends before 15 plateau frames)
- trial_20261221_142538_124910（30 mm）：only 14 rest frames were recorded before onset; all kept
- trial_20261221_141216_810533（40 mm）：detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_141244_940333（40 mm）：detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_141455_667382（40 mm）：detection lost: 1 invalid frame(s), longest run 1
- trial_20261221_141501_940372（40 mm）：detection lost: 1 invalid frame(s), longest run 1

## 裁剪前后指标（所有 common_valid 帧合并计算）

| 范围 | 尺寸 | 模型 | trial | 帧数 前→后 | MAE 前→后 | RMSE 前→后 | R² 前→后 |
|---|---|---|---|---|---|---|---|
| 合格 | all | Function | 166 | 12418→9214 | 3.721→3.942 | 5.604→5.967 | 0.8938→0.8837 |
| 合格 | all | MLP 5f | 166 | 12418→9214 | 3.155→3.357 | 5.003→5.274 | 0.9153→0.9091 |
| 合格 | all | LSTM Full | 166 | 12418→9214 | 3.472→3.771 | 5.569→5.937 | 0.8951→0.8849 |
| 合格 | 2 | Function | 52 | 3406→2865 | 3.207→3.358 | 4.356→4.552 | 0.8418→0.8372 |
| 合格 | 2 | MLP 5f | 52 | 3406→2865 | 2.529→2.712 | 3.751→4.005 | 0.8828→0.8740 |
| 合格 | 2 | LSTM Full | 52 | 3406→2865 | 2.697→2.927 | 4.104→4.399 | 0.8596→0.8479 |
| 合格 | 3 | Function | 59 | 4200→3250 | 3.462→3.509 | 5.354→5.351 | 0.8855→0.8922 |
| 合格 | 3 | MLP 5f | 59 | 4200→3250 | 3.131→2.918 | 4.876→4.309 | 0.9050→0.9301 |
| 合格 | 3 | LSTM Full | 59 | 4200→3250 | 3.488→3.321 | 5.414→4.887 | 0.8829→0.9101 |
| 合格 | 4 | Function | 55 | 4812→3099 | 4.311→4.936 | 6.526→7.528 | 0.8951→0.8701 |
| 合格 | 4 | MLP 5f | 55 | 4812→3099 | 3.619→4.414 | 5.820→6.957 | 0.9166→0.8891 |
| 合格 | 4 | LSTM Full | 55 | 4812→3099 | 4.007→5.023 | 6.520→7.864 | 0.8953→0.8582 |
| 全部174段 | all | Function | 174 | 13300→9714 | 3.967→3.996 | 6.141→6.045 | 0.8741→0.8812 |
| 全部174段 | all | MLP 5f | 174 | 13300→9714 | 3.407→3.423 | 5.635→5.366 | 0.8940→0.9064 |
| 全部174段 | all | LSTM Full | 174 | 13300→9714 | 3.711→3.844 | 6.171→6.019 | 0.8729→0.8822 |
| 全部174段 | 2 | Function | 56 | 3674→3067 | 3.169→3.333 | 4.306→4.516 | 0.8467→0.8408 |
| 全部174段 | 2 | MLP 5f | 56 | 3674→3067 | 2.512→2.687 | 3.693→3.947 | 0.8873→0.8784 |
| 全部174段 | 2 | LSTM Full | 56 | 3674→3067 | 2.681→2.913 | 4.049→4.350 | 0.8645→0.8523 |
| 全部174段 | 3 | Function | 61 | 4593→3382 | 4.223→3.685 | 6.888→5.616 | 0.8191→0.8833 |
| 全部174段 | 3 | MLP 5f | 61 | 4593→3382 | 3.852→3.104 | 6.594→4.646 | 0.8342→0.9201 |
| 全部174段 | 3 | LSTM Full | 61 | 4593→3382 | 4.157→3.503 | 7.074→5.188 | 0.8092→0.9004 |
| 全部174段 | 4 | Function | 57 | 5033→3265 | 4.316→4.943 | 6.544→7.542 | 0.8948→0.8696 |
| 全部174段 | 4 | MLP 5f | 57 | 5033→3265 | 3.655→4.444 | 5.853→6.976 | 0.9158→0.8884 |
| 全部174段 | 4 | LSTM Full | 57 | 5033→3265 | 4.057→5.070 | 6.556→7.883 | 0.8943→0.8575 |

## 元数据不一致

每个 trial 的 `recording_settings.object_id` 都是 blue_3cm，与顶层 `size_cm` 不符的有 113 段。本次按顶层 `size_cm` 分尺寸，settings.json 未修改。

## 图

- 裁剪边界：`Report/Trim_Realtime_20261221/boundaries_1..3.png`
- 按尺寸叠加：`Report/Trim_Realtime_20261221/overlay_by_size.png`
