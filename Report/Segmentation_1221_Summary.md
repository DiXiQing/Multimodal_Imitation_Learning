# 1221 连续抓取数据分段与完整性检查

生成时间：2026-12-21T17:52:10+09:00　脚本：`Program/Segment_1221_Recordings.py`（1221-v1）

只做真实动作分段与数据完整性检查；未训练模型，未按R²/误差筛选；测量值、帧号、时间戳原样保留，未平滑/插值/拉伸。

## 按尺寸汇总

| 尺寸 | 录制段 | 分段数 | 合格 | 待检查 | 导出目录 |
|---|---|---|---|---|---|
| 20mm | 1 | 46 | 34 | 12 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Collected\2` |
| 30mm | 1 | 46 | 38 | 8 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Collected\3` |
| 40mm | 4 | 57 | 42 | 15 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Collected\4` |

待检查原因计数（一个片段可有多个原因）：

- **20mm**: pre-action segment not quiet (distance/aperture moving) ×9; distance rises # mm during approach (interrupted/repeated reach) ×3; pre-action rest only # frames (< #) ×1
- **30mm**: pre-action segment not quiet (distance/aperture moving) ×4; distance rises # mm during approach (interrupted/repeated reach) ×3; no stationary far rest before approach ×1; previous withdrawal not settled before approach ×1; no closure plateau (# stable frames near object) found ×1; pre-action rest only # frames (< #) ×1
- **40mm**: detection lost: # invalid frames (longest run #) ×6; pre-action segment not quiet (distance/aperture moving) ×6; no closure plateau (# stable frames near object) found ×4; pre-action rest only # frames (< #) ×2; distance rises # mm during approach (interrupted/repeated reach) ×2; closest distance # mm much larger than recording near level # mm ×1; no stationary far rest before approach ×1; previous withdrawal not settled before approach ×1; aperture changed # frames before the hand started approaching (hesitation/early opening); onset uncertain ×1

## 校验

- 导出 CSV行数=图片数=解码视频帧数、原始字段逐值一致、JPEG字节一致：全部通过
- 原始录制目录未改动（顶层文件SHA256、frames目录名/大小/mtime前后一致）：是
- 重名：无；同源重叠：无

## 原始录制核对

| 录制 | 行数 | 时长s | 实际Hz | 最大间隔s | 视频帧 | 图片 | 有效率 | 标定 | 物体边长mm | 分段 | 合格 | 待查 | 问题 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| black_Size_2cm_20261221_162705_449652 | 5372 | 179.0 | 30.00 | 0.049 | 5372 | 5372 | 98.5% | 1.2 ✓ | 16.8 | 46 | 34 | 12 | — |
| black_Size_4cm_20261221_161721_649425 | 346 | 11.5 | 29.89 | 0.099 | 346 | 346 | 52.0% | 1.2 ✓ | 30.8 | 3 | 0 | 3 | detection usable rate 52.0% |
| black_Size_4cm_20261221_161735_184575 | 2353 | 78.4 | 30.00 | 0.049 | 2353 | 2353 | 100.0% | 1.2 ✓ | 39.5 | 15 | 15 | 0 | — |
| black_Size_4cm_20261221_161901_147204 | 3473 | 115.7 | 30.00 | 0.049 | 3473 | 3473 | 99.6% | 1.2 ✓ | 37.2 | 22 | 17 | 5 | — |
| black_Size_4cm_20261221_162102_169758 | 2588 | 86.2 | 30.00 | 0.048 | 2588 | 2588 | 97.6% | 1.2 ✓ | 36.6 | 17 | 10 | 7 | — |
| blue_Size_3cm_20261221_162309_046752 | 6037 | 201.2 | 30.00 | 0.049 | 6037 | 6037 | 98.9% | 1.2 ✓ | 24.0 | 46 | 38 | 8 | — |

## 异常清单（片段级）

- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162727_000668` 帧668-722: distance rises 20.4 mm during approach (interrupted/repeated reach); pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162731_000781` 帧781-830: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162745_001192` 帧1192-1246: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162756_001524` 帧1524-1581: distance rises 20.9 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162759_001631` 帧1631-1688: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162809_001911` 帧1911-1954: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162824_002359` 帧2359-2407: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162840_002847` 帧2847-2881: pre-action rest only 4 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162851_003191` 帧3191-3252: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162856_003320` 帧3320-3370: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162914_003875` 帧3875-3922: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261221_162705_449652 `trial_20261221_162945_004806` 帧4806-4865: distance rises 16.3 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261221_161721_649425 `trial_20261221_161723_000053` 帧53-241: no closure plateau (5 stable frames near object) found; detection lost: 145 invalid frames (longest run 125)
- TRIAL_Color_black_Size_4cm_20261221_161721_649425 `trial_20261221_161730_000257` 帧257-270: no closure plateau (5 stable frames near object) found; detection lost: 6 invalid frames (longest run 6); closest distance 117.5 mm much larger than recording near level 35.4 mm; pre-action rest only 4 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261221_161721_649425 `trial_20261221_161731_000275` 帧275-288: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261221_161901_147204 `trial_20261221_161922_000626` 帧626-690: detection lost: 14 invalid frames (longest run 14)
- TRIAL_Color_black_Size_4cm_20261221_161901_147204 `trial_20261221_161959_001743` 帧1743-1798: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261221_161901_147204 `trial_20261221_162023_002471` 帧2471-2540: aperture changed 16 frames before the hand started approaching (hesitation/early opening); onset uncertain; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261221_161901_147204 `trial_20261221_162042_003047` 帧3047-3103: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261221_161901_147204 `trial_20261221_162051_003323` 帧3323-3391: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162104_000064` 帧64-114: detection lost: 4 invalid frames (longest run 3)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162135_000986` 帧986-1047: distance rises 16.6 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162139_001115` 帧1115-1167: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162200_001741` 帧1741-1804: distance rises 23.0 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162208_001987` 帧1987-2069: no closure plateau (5 stable frames near object) found; detection lost: 32 invalid frames (longest run 32)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162219_002327` 帧2327-2404: detection lost: 23 invalid frames (longest run 19)
- TRIAL_Color_black_Size_4cm_20261221_162102_169758 `trial_20261221_162224_002465` 帧2465-2532: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162335_000782` 帧782-831: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162402_001606` 帧1606-1666: distance rises 20.9 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162406_001737` 帧1737-1797: distance rises 22.5 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162415_001983` 帧1983-2043: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162436_002627` 帧2627-2676: distance rises 19.6 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162453_003138` 帧3138-3188: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162611_005470` 帧5470-5472: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; pre-action rest only 0 frames (< 6)
- TRIAL_Color_blue_Size_3cm_20261221_162309_046752 `trial_20261221_162617_005641` 帧5641-5696: pre-action segment not quiet (distance/aperture moving)

## 方法

- 每段录制用 index MCP–物体距离（mm）的滞回阈值（近/远分位数区间的35%/65%）识别每次接近；不按固定秒数裁剪。
- 起点：动作开始帧 = 距离低于远端静止基线5.0 mm 与开度高于静止开度4.0 mm 中较早者；向前保留至多10帧静止段，但不早于上一动作撤手稳定点。
- 闭合：开度峰值后，首个连续5帧开度波动≤3.0 mm、距离波动≤4.0 mm、贴近物体且开度降到近端25分位+3.0 mm 内的位置。
- 终点：闭合确认后保留至多10帧稳定平台；若开度重新张开（>平台+6.0 mm 连续2帧）或距离持续回升（>近端基线+6.0 mm 连续4帧且上升）更早出现，则在其前一帧截断。
- 待检查：多次开合、接近中距离回升、距离突跳、检测丢失（连续>2帧或合计>3帧）、无闭合平台、平台过短、动作前静止不足/不静、边界不确定等。待检查片段导出到各尺寸目录的 `review_required/`，未删除。
- 导出命名 `trial_YYYYMMDD_HHMMSS_<起始原始帧号>`（JST），与 Review.py 识别规则兼容；`Review.py` 可直接指向 `Data\1221_Collected\<n>` 或其 `review_required` 子目录。

## 图

- 叠加图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1221\overlay_*mm_qualified.png`、`overlay_*mm_all.png`
- 裁剪边界预览（整段时间轴，绿=合格，橙=待检查）：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1221\boundary_previews`
- 起点/峰值/闭合/终点帧图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1221\contact_sheets`
