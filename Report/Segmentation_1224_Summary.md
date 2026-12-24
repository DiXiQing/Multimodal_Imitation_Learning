# 1224 连续抓取数据分段与完整性检查

生成时间：2026-12-24T16:36:03+09:00　脚本：`Program/Segment_1224_Recordings.py`（1224-v1 (detection = 1221-v1)）

只做真实动作分段与数据完整性检查；未训练模型，未按R²/误差筛选；测量值、帧号、时间戳原样保留，未平滑/插值/拉伸。

## 按尺寸汇总

| 尺寸 | 录制段 | 分段数 | 合格 | 待检查 | 导出目录 |
|---|---|---|---|---|---|
| 20mm | 6 | 290 | 261 | 29 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Li\2` |
| 30mm | 2 | 272 | 255 | 17 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Li\3` |
| 40mm | 1 | 271 | 251 | 20 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1221_Li\4` |

待检查原因计数（一个片段可有多个原因）：

- **20mm**: no closure plateau (# stable frames near object) found ×14; pre-action rest only # frames (< #) ×10; pre-action segment not quiet (distance/aperture moving) ×10; no stationary far rest before approach ×8; previous withdrawal not settled before approach ×8; distance jump # mm/frame (> #) ×6; closest distance # mm much larger than recording near level # mm ×6; empty segment ×5; closure plateau too short (# frames after confirmation) ×3; distance rises # mm during approach (interrupted/repeated reach) ×3; detection lost: # invalid frames (longest run #) ×2; one-frame aperture spike # mm (> #); possible landmark glitch ×1
- **30mm**: pre-action segment not quiet (distance/aperture moving) ×10; distance rises # mm during approach (interrupted/repeated reach) ×4; no stationary far rest before approach ×1; previous withdrawal not settled before approach ×1; no closure plateau (# stable frames near object) found ×1; pre-action rest only # frames (< #) ×1; recording ends during near phase ×1; closure plateau too short (# frames after confirmation) ×1; aperture changed # frames before the hand started approaching (hesitation/early opening); onset uncertain ×1
- **40mm**: distance rises # mm during approach (interrupted/repeated reach) ×8; pre-action segment not quiet (distance/aperture moving) ×5; closure plateau too short (# frames after confirmation) ×4; no closure plateau (# stable frames near object) found ×2; pre-action rest only # frames (< #) ×1; distance jump # mm/frame (> #) ×1; closest distance # mm much larger than recording near level # mm ×1; timestamp gap # s inside segment ×1; two separate aperture openings before closure (repeated action?) ×1

## 校验

- 导出 CSV行数=图片数=解码视频帧数、原始字段逐值一致、JPEG字节一致：全部通过
- 原始录制目录未改动（顶层文件SHA256、frames目录名/大小/mtime前后一致）：是
- 重名：无；同源重叠：无

## 原始录制核对

| 录制 | 行数 | 时长s | 实际Hz | 最大间隔s | 视频帧 | 图片 | 有效率 | 标定 | 物体边长mm | 分段 | 合格 | 待查 | 问题 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| black_Size_2cm_20261224_133446_187891 | 410 | 13.7 | 29.85 | 0.111 | 410 | 410 | 100.0% | 1.2 ✓ | 16.2 | 0 | 0 | 0 | 1 timestamp gaps >0.1 s (max 0.111 s) |
| black_Size_2cm_20261224_133501_391237 | 146 | 5.0 | 29.10 | 0.046 | 146 | 146 | 100.0% | 1.2 ✓ | 16.2 | 8 | 0 | 8 | — |
| black_Size_2cm_20261224_133517_690712 | 1231 | 41.0 | 29.99 | 0.048 | 1231 | 1231 | 100.0% | 1.2 ✓ | 16.8 | 15 | 13 | 2 | — |
| black_Size_2cm_20261224_133609_017720 | 3382 | 112.9 | 29.94 | 0.049 | 3382 | 3382 | 100.0% | 1.2 ✓ | 16.8 | 30 | 28 | 2 | — |
| black_Size_2cm_20261224_133802_698780 | 10990 | 366.6 | 29.98 | 0.054 | 10990 | 10990 | 96.0% | 1.2 ✓ | 16.8 | 91 | 88 | 3 | — |
| black_Size_2cm_20261224_135525_436580 | 15536 | 518.2 | 29.98 | 0.073 | 15536 | 15536 | 98.6% | 1.2 ✓ | 16.6 | 146 | 132 | 14 | — |
| black_Size_4cm_20261224_145005_456882 | 25186 | 841.6 | 29.93 | 0.477 | 25186 | 25186 | 99.8% | 1.2 ✓ | 36.6 | 271 | 251 | 20 | 1 timestamp gaps >0.1 s (max 0.477 s) |
| blue_Size_3cm_20261224_141213_355190 | 92 | 3.0 | 30.03 | 0.044 | 92 | 92 | 90.2% | 1.2 ✓ | 25.8 | 1 | 0 | 1 | detection usable rate 90.2%; very short recording (92 rows) |
| blue_Size_3cm_20261224_141217_324559 | 25529 | 852.2 | 29.95 | 0.101 | 25529 | 25529 | 99.4% | 1.2 ✓ | 24.6 | 271 | 255 | 16 | 1 timestamp gaps >0.1 s (max 0.101 s) |

## 异常清单（片段级）

- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133502_000034` 帧34-63: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133503_000065` 帧65-65: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; empty segment; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133503_000067` 帧67-67: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; empty segment; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133503_000069` 帧69-69: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; empty segment; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133503_000073` 帧73-75: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133503_000077` 帧77-82: no closure plateau (5 stable frames near object) found; distance jump 243.1 mm/frame (> 54.0); pre-action rest only 4 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133504_000084` 帧84-84: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; empty segment; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133501_391237 `trial_20261224_133504_000086` 帧86-86: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; empty segment; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_133517_690712 `trial_20261224_133518_000026` 帧26-63: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_2cm_20261224_133517_690712 `trial_20261224_133525_000224` 帧224-267: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_133609_017720 `trial_20261224_133631_000685` 帧685-741: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_133609_017720 `trial_20261224_133635_000790` 帧790-844: distance rises 15.7 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_2cm_20261224_133802_698780 `trial_20261224_134015_003974` 帧3974-4023: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_133802_698780 `trial_20261224_134037_004629` 帧4629-5550: no closure plateau (5 stable frames near object) found; detection lost: 373 invalid frames (longest run 373); closest distance 99.4 mm much larger than recording near level 31.6 mm; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_133802_698780 `trial_20261224_134302_008998` 帧8998-9041: closure plateau too short (0 frames after confirmation)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_135708_003090` 帧3090-3137: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_135726_003629` 帧3629-3678: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_135920_007051` 帧7051-7109: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_135923_007152` 帧7152-7210: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_135934_007460` 帧7460-7519: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140027_009051` 帧9051-9083: no stationary far rest before approach; previous withdrawal not settled before approach; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140052_009809` 帧9809-9988: no closure plateau (5 stable frames near object) found; distance jump 201.2 mm/frame (> 54.0); closest distance 106.1 mm much larger than recording near level 29.5 mm
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140204_011969` 帧11969-12110: no closure plateau (5 stable frames near object) found; distance jump 154.3 mm/frame (> 54.0); closest distance 121.8 mm much larger than recording near level 29.5 mm
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140216_012314` 帧12314-12462: no closure plateau (5 stable frames near object) found; detection lost: 85 invalid frames (longest run 71); distance jump 237.2 mm/frame (> 54.0); one-frame aperture spike 10.6 mm (> 10.0); possible landmark glitch; distance rises 59.4 mm during approach (interrupted/repeated reach); closest distance 85.7 mm much larger than recording near level 29.5 mm; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140250_013341` 帧13341-13417: no closure plateau (5 stable frames near object) found; distance jump 157.8 mm/frame (> 54.0); closest distance 116.1 mm much larger than recording near level 29.5 mm
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140254_013465` 帧13465-13519: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140258_013581` 帧13581-13618: no stationary far rest before approach; previous withdrawal not settled before approach; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140317_014154` 帧14154-14254: no closure plateau (5 stable frames near object) found; distance jump 187.2 mm/frame (> 54.0); closest distance 126.2 mm much larger than recording near level 29.5 mm; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261224_135525_436580 `trial_20261224_140322_014299` 帧14299-14358: distance rises 24.7 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145012_000199` 帧199-233: closure plateau too short (1 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145039_001032` 帧1032-1070: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145051_001389` 帧1389-1420: closure plateau too short (2 frames after confirmation); pre-action rest only 5 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145053_001442` 帧1442-1476: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145105_001797` 帧1797-1959: no closure plateau (5 stable frames near object) found; distance jump 63.9 mm/frame (> 54.0); closest distance 120.3 mm much larger than recording near level 28.1 mm
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145311_005574` 帧5574-5640: distance rises 15.6 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145346_006626` 帧6626-6690: distance rises 24.1 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145407_007254` 帧7254-7297: timestamp gap 0.477 s inside segment; distance rises 16.2 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145414_007438` 帧7438-7492: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145423_007731` 帧7731-7785: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145529_009684` 帧9684-9729: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145622_011300` 帧11300-11339: closure plateau too short (0 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145655_012282` 帧12282-12341: distance rises 16.8 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145725_013162` 帧13162-13227: distance rises 26.2 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145728_013259` 帧13259-13321: distance rises 18.8 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145738_013553` 帧13553-13616: distance rises 15.7 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145817_014736` 帧14736-14791: distance rises 15.4 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145827_015020` 帧15020-15069: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_145833_015197` 帧15197-15257: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261224_145005_456882 `trial_20261224_150005_017953` 帧17953-18028: two separate aperture openings before closure (repeated action?)
- TRIAL_Color_blue_Size_3cm_20261224_141213_355190 `trial_20261224_141214_000045` 帧45-91: no stationary far rest before approach; previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; pre-action rest only 0 frames (< 6); recording ends during near phase
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141442_004348` 帧4348-4393: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141459_004859` 帧4859-4911: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141543_006177` 帧6177-6237: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141552_006459` 帧6459-6516: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141608_006940` 帧6940-7000: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141650_008209` 帧8209-8256: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141742_009749` 帧9749-9789: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141842_011560` 帧11560-11606: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141845_011638` 帧11638-11694: distance rises 31.5 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141851_011820` 帧11820-11865: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141936_013183` 帧13183-13235: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_141953_013666` 帧13666-13725: distance rises 17.7 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_142009_014159` 帧14159-14210: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_142019_014447` 帧14447-14505: distance rises 20.0 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_142025_014643` 帧14643-14701: distance rises 33.0 mm during approach (interrupted/repeated reach)
- TRIAL_Color_blue_Size_3cm_20261224_141217_324559 `trial_20261224_142542_024108` 帧24108-24187: aperture changed 18 frames before the hand started approaching (hesitation/early opening); onset uncertain

## 方法

- 每段录制用 index MCP–物体距离（mm）的滞回阈值（近/远分位数区间的35%/65%）识别每次接近；不按固定秒数裁剪。
- 起点：动作开始帧 = 距离低于远端静止基线5.0 mm 与开度高于静止开度4.0 mm 中较早者；向前保留至多10帧静止段，但不早于上一动作撤手稳定点。
- 闭合：开度峰值后，首个连续5帧开度波动≤3.0 mm、距离波动≤4.0 mm、贴近物体且开度降到近端25分位+3.0 mm 内的位置。
- 终点：闭合确认后保留至多10帧稳定平台；若开度重新张开（>平台+6.0 mm 连续2帧）或距离持续回升（>近端基线+6.0 mm 连续4帧且上升）更早出现，则在其前一帧截断。
- 待检查：多次开合、接近中距离回升、距离突跳、检测丢失（连续>2帧或合计>3帧）、无闭合平台、平台过短、动作前静止不足/不静、边界不确定等。待检查片段导出到各尺寸目录的 `review_required/`，未删除。
- 导出命名 `trial_YYYYMMDD_HHMMSS_<起始原始帧号>`（JST），与 Review.py 识别规则兼容；`Review.py` 可直接指向 `Data\1221_Li\<n>` 或其 `review_required` 子目录。

## 图

- 叠加图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1224\overlay_*mm_qualified.png`、`overlay_*mm_all.png`
- 裁剪边界预览（整段时间轴，绿=合格，橙=待检查）：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1224\boundary_previews`
- 起点/峰值/闭合/终点帧图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1224\contact_sheets`
