# 1206Yang（第四位参与者）散点图 + 距离—开度叠加图

生成：2026-12-12 14:15。只读数据，未移动、重命名、筛选、裁剪或改写任何试次。

## 数据路径
`C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1206Yang\{2,3,4}` 直属试次的 `camera.csv`
（2 = 20 mm，3 = 30 mm，4 = 40 mm）。

- 排除：各尺寸目录下的 `backup/`。当前目录中没有 review_required、历史副本或报告子目录。
- 不按 R² 或 segment.json 状态筛选。
- 实际纳入：20 mm 200 组（199 组 trial_20261207_* + 1 组 20261205_*），30 mm 200 组（全部 trial_20261207_*），
  40 mm 200 组（147 组 trial_20261207_* + 33 组 20261205_* + 20 组 trial_20261210_*）。
- 40 mm 的 20 组 `trial_20261210_*` 按此前记录（Report/DistanceAperture_Overlay_1206Yang_20261212/README.md）来自
  `Data/Simulated_40mm_20261210`（settings.json 标注 SIMULATED）。本次与其他试次同样绘制，`included_trials.csv` 的 `source` 列有标记。

## 散点图
- 时长 = `t_camera[-1] - t_camera[4]`（第 5 帧到最后一帧，单位 s）。
- 初始距离 = 第 5 帧（第 4 行，0 起计）的 `index_mcp_object_distance_mm`。
- 第 5 帧有效条件：`valid == 1`、`index_mcp_distance_valid == 1`、距离为有限正数。
- 不足 5 帧或第 5 帧距离无效的试次：0 组（不换用其他帧）。
- 全部有效点均显示；超出 250–350 mm 的 77 组、超出 1–3 s 的 14 组只在 `anomalies.csv` 中标为 info，未隐藏。

## 叠加图
- x = L / L₀，L = `index_mcp_object_distance_mm`；y = d = `finger_width_mm`。
- L₀ 沿用 Report/R2_Consistency_1206Yang/method.json 的定义：第一个满足 `valid == 1`、`index_mcp_distance_valid == 1`
  且 L、d 均有限的行的 L。本次 600 组均为第 0 行（各组 frame 编号见 `included_trials.csv` 的 `L0_frame`）。
- 按 camera.csv 原始行序连线，不排序、不平滑、不插值；无效帧处断开（本批无无效帧）。
- 四张图坐标范围相同。

## 文件
- `scatter_duration_vs_initial_distance.png/.svg`
- `overlay_all.png/.svg`、`overlay_20mm/30mm/40mm.png/.svg`（PNG 300 dpi）
- `scatter_points.csv`：散点点位
- `included_trials.csv`：纳入试次清单（含来源、L0 行/帧/值、L/L0 与开度范围）
- `anomalies.csv`：异常清单（plot 列：scatter/overlay = 未纳入；info = 已绘制但值得注意）
- `plot_scatter_overlay_1206Yang.py`
