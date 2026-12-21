# 距离—开度叠加图（1206Yang，20/30/40 mm）

生成：2026-12-12（12:40 按当前 40 mm 目录重新生成，四张图统一重出以保持坐标一致）。只读数据，未移动、重命名、裁剪或改写任何数据文件。

## 数据来源
- `Data/1206Yang/2`（20 mm）、`3`（30 mm）、`4`（40 mm）各尺寸目录下的**直属试次**，读取各试次的 `camera.csv`。
- 排除：各尺寸目录下的 `backup/` 子目录。目录中没有 review_required、历史副本或报告子目录。
- 未按 R² 额外筛选。
- 实际绘制：20 mm 200 组（199 组 1207 + 1 组 1205），30 mm 200 组（全部 1207），40 mm 200 组（147 组 1207 + 33 组 1205 + 20 组 `trial_20261210_*`）。
- 40 mm 的 20 组 `trial_20261210_*` 来自 `Data/Simulated_40mm_20261210`，其 settings.json 标注 `"SIMULATED": true`。按用户选择，图中与其他试次同样绘制、不做区分；`inclusion_list.csv` 的 `source` 列有记录。

## 变量
- 横轴 x = L / L₀，L = `index_mcp_object_distance_mm`
- 纵轴 d = `finger_width_mm`（mm）

## L₀ 定义（沿用 Report/R2_Consistency_1206Yang/method.json）
- 有效帧：`valid == 1` 且 `index_mcp_distance_valid == 1`，且 L、d 均为有限值。
- L₀ = 每个试次**第一个有效帧**的 L。
- 本次 600 组的第 0 行全部有效，L₀ 均取第 0 行；每组对应的 `frame` 编号见 `inclusion_list.csv` 的 `L0_frame` 列。

## 绘图方式
- 按原始时间顺序连接采样点，不按距离排序，不平滑、不插值、不修改测量值；无效帧处断开曲线（本批没有无效帧）。
- 颜色：20 mm 粉红，30 mm 蓝，40 mm 灰；细线（0.6 pt），低透明度。
- 四张图坐标范围相同（覆盖全部有效数据），便于对比。

## 异常清单（anomaly_list.csv）
检查项：无效帧、首帧无效、L/L₀ > 1.05、L/L₀ < 0、csv 中 size_cm 与目录尺寸不符、无有效帧。
结果：600 组均未触发，清单为空。每组的 L/L₀ 范围、开度范围、相邻帧最大距离变化等数值在 `inclusion_list.csv` 中，可自行查看。

## 文件
- `distance_aperture_overlay_all.png/.svg`：三种尺寸合并
- `distance_aperture_overlay_20mm/30mm/40mm.png/.svg`
- PNG 为 300 dpi
- `inclusion_list.csv`、`anomaly_list.csv`、`plot_distance_aperture_overlay.py`
