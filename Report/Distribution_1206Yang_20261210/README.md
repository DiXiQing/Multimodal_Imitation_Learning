# 1206Yang 时长-初始距离散点图与距离-开度叠加图（2026-12-10）

- 脚本：`Program/Distribution_1206Yang_20261210.py`
- 数据：`Data/1206Yang/{2,3,4}` = 20 / 30 / 40 mm
- 只读取数据，未移动、重命名、裁剪或改写任何文件。

## 纳入范围（核对时的实际目录）

只读取各尺寸目录下直属的试次文件夹。`2/backup`（130 组）不读取。各尺寸目录下没有 review_required 子目录或报告子目录。所有纳入的文件夹都有 `segment.json`，都是已分段的单次抓取，没有原始连续录像。

| 尺寸 | 纳入 | 其中 12-07 自动分段 | 其中 12-05 手动裁剪 | 排除 |
|---|---|---|---|---|
| 20 mm | 200 | 199 | 1 | `backup/` 目录 |
| 30 mm | 362 | 325 | 37 | 无 |
| 40 mm | 347 | 295 | 52 | `20261205_113555`：只有 1 行（少于 5 帧） |

逐条清单见 `inclusion_exclusion_list.csv`。

## 定义

- **Trial duration (s)** = `t_camera[-1] − t_camera[4]`，即从第 5 个采样帧（行索引 4）到末帧。不足 5 帧的试次排除。
- **Initial hand-object distance (mm)**：第 5 帧（行索引 4）的 `index_mcp_object_distance_mm`，与时长起点一致。
  - 若该帧无效（valid≠1 或 index_mcp_distance_valid≠1），只标记，不换用其他帧。
  - 本次 909 组中，该帧全部有效。
  - 采用的帧号记录在 `scatter_points.csv` 的 `start_frame` 列。
- **L₀**：读自此前 R² 分析的记录 `Report/R2_Consistency_1206Yang/B_AllDirect/per_trial_r2.csv` 中的 `L0_mm`（定义：首个有效行的距离）。
  - 909 组全部有记录，且都是第 0 行。
  - 注意：L₀ 取第 0 行，散点图的初始距离取第 4 行，两者定义不同，这是按要求分别设置的。
- **叠加图**：横轴 L/L₀，纵轴 `finger_width_mm`。
  - 按原始时间顺序连线，不排序、不平滑、不插值。
  - 无效行留空（断线），不填补。

## 与旧脚本的口径核对

旧脚本 `Program/Export_Ferina_Realtime_9Examples_Updated_20261204.py`：
- 时长同样用 `t[-1] − t[4]`。
- 初始距离用的是第 0 行，本次按要求改为第 4 行。

本次图中的数据和数量全部从当前数据重新计算，没有沿用旧图。

## 值得注意的点（均保留在图中，未裁剪）

- 20 mm `trial_20261207_160442_000384`：时长 5.87 s，181 行。segment.json 标记为 review_required，原因包括"两次张开""接近过程 163 帧"。
- 20 mm `trial_20261207_161019_010495`：时长 2.03 s。
- 30 mm `trial_20261207_155039_001444`：时长 2.64 s。
- 30 mm `trial_20261207_155746_001324`：初始距离 187 mm，是所有点中最低的。该片段开始时手已张开，此前 R² 为 −184。
- 叠加图中 L/L₀ > 1 的线：少数试次在接近过程中距离先回升，是原始数据，没有改动。

## 文件

- `scatter_duration_vs_initial_distance.png`（300 dpi）和 `.svg`
- `overlay_distance_aperture.png`（300 dpi）和 `.svg`
- `scatter_points.csv`：文件夹名、尺寸、批次、时长、初始距离、起始行和帧号、该帧是否有效、L₀ 及其来源
- `inclusion_exclusion_list.csv`
