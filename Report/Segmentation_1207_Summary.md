# 1207 连续抓取数据分段与完整性检查

生成时间：2026-12-10T11:37:11+09:00　脚本：`Program/Segment_1207_Recordings.py`（1207-v1）

只做真实动作分段与数据完整性检查；未训练模型，未按R²/误差筛选；测量值、帧号、时间戳原样保留，未平滑/插值/拉伸。

## 按尺寸汇总

| 尺寸 | 录制段 | 分段数 | 合格 | 待检查 | 导出目录 |
|---|---|---|---|---|---|
| 20mm | 3 | 279 | 266 | 13 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1207_Collected\2` |
| 30mm | 8 | 326 | 299 | 27 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1207_Collected\3` |
| 40mm | 13 | 325 | 295 | 30 | `C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1207_Collected\4` |

待检查原因计数（一个片段可有多个原因）：

- **20mm**: pre-action segment not quiet (distance/aperture moving) ×7; aperture changed # frames before the hand started approaching (hesitation/early opening); onset uncertain ×4; distance rises # mm during approach (interrupted/repeated reach) ×3; two separate aperture openings before closure (repeated action?) ×2; approach-to-closure lasts # frames (> #); boundary uncertain ×2; closure plateau too short (# frames after confirmation) ×2; one-frame aperture spike # mm (> #); possible landmark glitch ×1; no closure plateau (# stable frames near object) found ×1; detection lost: # invalid frames (longest run #) ×1; previous withdrawal not settled before approach ×1; aperture excursion # mm < # mm ×1; pre-action rest only # frames (< #) ×1
- **30mm**: pre-action segment not quiet (distance/aperture moving) ×17; no closure plateau (# stable frames near object) found ×5; closest distance # mm much larger than recording near level # mm ×3; pre-action rest only # frames (< #) ×3; closure plateau too short (# frames after confirmation) ×2; distance rises # mm during approach (interrupted/repeated reach) ×2; no stationary far rest before approach ×2; previous withdrawal not settled before approach ×2; recording ends during near phase ×1; aperture excursion # mm < # mm ×1; detection lost: # invalid frames (longest run #) ×1; two separate aperture openings before closure (repeated action?) ×1; aperture changed # frames before the hand started approaching (hesitation/early opening); onset uncertain ×1; timestamp gap # s inside segment ×1
- **40mm**: no closure plateau (# stable frames near object) found ×10; pre-action segment not quiet (distance/aperture moving) ×8; closure plateau too short (# frames after confirmation) ×7; aperture excursion # mm < # mm ×5; pre-action rest only # frames (< #) ×3; aperture varies # mm within kept closure plateau ×2; detection lost: # invalid frames (longest run #) ×2; one-frame aperture spike # mm (> #); possible landmark glitch ×2; previous withdrawal not settled before approach ×1; closest distance # mm much larger than recording near level # mm ×1

## 校验

- 导出 CSV行数=图片数=解码视频帧数、原始字段逐值一致、JPEG字节一致：全部通过
- 原始录制目录未改动（顶层文件SHA256、frames目录名/大小/mtime前后一致）：是
- 重名：无；同源重叠：无

## 原始录制核对

| 录制 | 行数 | 时长s | 实际Hz | 最大间隔s | 视频帧 | 图片 | 有效率 | 标定 | 物体边长mm | 分段 | 合格 | 待查 | 问题 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| black_Size_2cm_20261207_160430_042975 | 12887 | 429.5 | 30.00 | 0.049 | 12887 | 12887 | 93.6% | 1.2 ✓ | 17.4 | 152 | 144 | 8 | detection usable rate 93.6% |
| black_Size_2cm_20261207_161146_644179 | 5923 | 197.4 | 30.00 | 0.049 | 5923 | 5923 | 57.4% | 1.2 ✓ | 17.4 | 33 | 30 | 3 | detection usable rate 57.4% |
| black_Size_2cm_20261207_161627_072692 | 7739 | 257.9 | 30.00 | 0.049 | 7739 | 7739 | 99.8% | 1.2 ✓ | 17.4 | 94 | 92 | 2 | — |
| black_Size_4cm_20261207_151000_706031 | 2275 | 75.8 | 29.99 | 0.066 | 2275 | 2275 | 97.8% | 1.2 ✓ | 41.9 | 26 | 21 | 5 | — |
| black_Size_4cm_20261207_151131_734717 | 2973 | 99.1 | 30.00 | 0.049 | 2973 | 2973 | 99.3% | 1.2 ✓ | 40.7 | 32 | 31 | 1 | — |
| black_Size_4cm_20261207_151325_398240 | 1383 | 46.1 | 30.01 | 0.048 | 1383 | 1383 | 100.0% | 1.2 ✓ | 40.2 | 15 | 15 | 0 | — |
| black_Size_4cm_20261207_151543_136906 | 814 | 27.1 | 30.01 | 0.049 | 814 | 814 | 100.0% | 1.2 ✓ | 40.7 | 11 | 10 | 1 | — |
| black_Size_4cm_20261207_151758_364656 | 880 | 29.3 | 30.00 | 0.049 | 880 | 880 | 100.0% | 1.2 ✓ | 40.7 | 10 | 10 | 0 | — |
| black_Size_4cm_20261207_151837_565305 | 4213 | 140.4 | 30.00 | 0.049 | 4213 | 4213 | 74.5% | 1.2 ✓ | 39.6 | 31 | 26 | 5 | detection usable rate 74.5% |
| black_Size_4cm_20261207_152126_455409 | 1192 | 39.7 | 29.99 | 0.049 | 1192 | 1192 | 99.7% | 1.2 ✓ | 40.2 | 15 | 14 | 1 | — |
| black_Size_4cm_20261207_152211_853997 | 1229 | 40.9 | 30.01 | 0.049 | 1229 | 1229 | 99.9% | 1.2 ✓ | 39.6 | 15 | 15 | 0 | — |
| black_Size_4cm_20261207_152253_552016 | 37 | 1.2 | 29.99 | 0.048 | 37 | 37 | 100.0% | 1.2 ✓ | 39.5 | 0 | 0 | 0 | very short recording (37 rows) |
| black_Size_4cm_20261207_152317_822549 | 1269 | 42.3 | 30.01 | 0.049 | 1269 | 1269 | 100.0% | 1.2 ✓ | 41.4 | 15 | 14 | 1 | — |
| black_Size_4cm_20261207_152431_820677 | 3734 | 124.4 | 30.00 | 0.049 | 3734 | 3734 | 100.0% | 1.2 ✓ | 40.7 | 46 | 43 | 3 | — |
| black_Size_4cm_20261207_152743_416751 | 3541 | 118.0 | 30.00 | 0.049 | 3541 | 3541 | 100.0% | 1.2 ✓ | 40.7 | 46 | 41 | 5 | — |
| black_Size_4cm_20261207_153050_948031 | 5157 | 171.9 | 30.00 | 0.049 | 5157 | 5157 | 99.7% | 1.2 ✓ | 40.7 | 63 | 55 | 8 | — |
| blue_Size_3cm_20261207_153511_610693 | 2483 | 82.7 | 30.00 | 0.049 | 2483 | 2483 | 100.0% | 1.2 ✓ | 26.4 | 31 | 30 | 1 | — |
| blue_Size_3cm_20261207_153709_662091 | 1367 | 45.5 | 30.01 | 0.049 | 1367 | 1367 | 100.0% | 1.2 ✓ | 24.6 | 15 | 13 | 2 | — |
| blue_Size_3cm_20261207_154008_674066 | 5559 | 185.3 | 30.00 | 0.049 | 5559 | 5559 | 99.3% | 1.2 ✓ | 25.8 | 57 | 49 | 8 | — |
| blue_Size_3cm_20261207_154511_366159 | 400 | 13.3 | 30.00 | 0.048 | 400 | 400 | 98.2% | 1.2 ✓ | 25.8 | 5 | 5 | 0 | — |
| blue_Size_3cm_20261207_154537_238689 | 4538 | 151.2 | 30.00 | 0.049 | 4538 | 4538 | 99.9% | 1.2 ✓ | 25.2 | 50 | 49 | 1 | — |
| blue_Size_3cm_20261207_154951_794539 | 9587 | 321.1 | 29.86 | 1.055 | 9587 | 9587 | 100.0% | 1.2 ✓ | 26.4 | 115 | 104 | 11 | 4 timestamp gaps >0.1 s (max 1.055 s) |
| blue_Size_3cm_20261207_155616_064284 | 393 | 13.1 | 29.99 | 0.048 | 393 | 393 | 99.0% | 1.2 ✓ | 26.4 | 4 | 2 | 2 | — |
| blue_Size_3cm_20261207_155702_301052 | 5068 | 168.9 | 30.00 | 0.049 | 5068 | 5068 | 100.0% | 1.2 ✓ | 27.0 | 49 | 47 | 2 | — |

## 异常清单（片段级）

- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_160442_000384` 帧384-564: two separate aperture openings before closure (repeated action?); aperture changed 143 frames before the hand started approaching (hesitation/early opening); onset uncertain; approach-to-closure lasts 163 frames (> 90); boundary uncertain; one-frame aperture spike 13.2 mm (> 10.0); possible landmark glitch; distance rises 103.2 mm during approach (interrupted/repeated reach)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_160820_006913` 帧6913-6958: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_160907_008332` 帧8332-8366: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_160948_009549` 帧9549-9591: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_161019_010495` 帧10495-10560: two separate aperture openings before closure (repeated action?); aperture changed 25 frames before the hand started approaching (hesitation/early opening); onset uncertain; distance rises 18.7 mm during approach (interrupted/repeated reach); pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_161045_011276` 帧11276-11330: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_161105_011870` 帧11870-11915: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_160430_042975 `trial_20261207_161108_011947` 帧11947-11991: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_161146_644179 `trial_20261207_161146_000002` 帧2-70: aperture changed 27 frames before the hand started approaching (hesitation/early opening); onset uncertain
- TRIAL_Color_black_Size_2cm_20261207_161146_644179 `trial_20261207_161310_002507` 帧2507-2830: aperture changed 277 frames before the hand started approaching (hesitation/early opening); onset uncertain; approach-to-closure lasts 303 frames (> 90); boundary uncertain; detection lost: 228 invalid frames (longest run 227); distance rises 115.5 mm during approach (interrupted/repeated reach); pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_161146_644179 `trial_20261207_161327_003011` 帧3011-3045: previous withdrawal not settled before approach; aperture excursion 9.7 mm < 10.0 mm; pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_2cm_20261207_161627_072692 `trial_20261207_161628_000036` 帧36-73: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_2cm_20261207_161627_072692 `trial_20261207_161751_002541` 帧2541-2580: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_151000_706031 `trial_20261207_151002_000039` 帧39-83: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_151000_706031 `trial_20261207_151010_000303` 帧303-335: closure plateau too short (0 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_151000_706031 `trial_20261207_151023_000674` 帧674-721: aperture varies 9.4 mm within kept closure plateau
- TRIAL_Color_black_Size_4cm_20261207_151000_706031 `trial_20261207_151032_000942` 帧942-978: previous withdrawal not settled before approach; no closure plateau (5 stable frames near object) found; detection lost: 26 invalid frames (longest run 25); pre-action rest only 0 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261207_151000_706031 `trial_20261207_151039_001154` 帧1154-1201: aperture varies 8.1 mm within kept closure plateau
- TRIAL_Color_black_Size_4cm_20261207_151131_734717 `trial_20261207_151214_001284` 帧1284-1316: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_151543_136906 `trial_20261207_151608_000753` 帧753-782: no closure plateau (5 stable frames near object) found; closest distance 81.2 mm much larger than recording near level 37.7 mm
- TRIAL_Color_black_Size_4cm_20261207_151837_565305 `trial_20261207_151840_000085` 帧85-127: aperture excursion 9.4 mm < 10.0 mm
- TRIAL_Color_black_Size_4cm_20261207_151837_565305 `trial_20261207_151901_000722` 帧722-766: aperture excursion 9.4 mm < 10.0 mm
- TRIAL_Color_black_Size_4cm_20261207_151837_565305 `trial_20261207_151922_001351` 帧1351-1404: aperture excursion 8.3 mm < 10.0 mm
- TRIAL_Color_black_Size_4cm_20261207_151837_565305 `trial_20261207_151952_002235` 帧2235-2288: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_151837_565305 `trial_20261207_152004_002597` 帧2597-2646: aperture excursion 9.2 mm < 10.0 mm; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_152126_455409 `trial_20261207_152152_000780` 帧780-823: one-frame aperture spike 12.5 mm (> 10.0); possible landmark glitch
- TRIAL_Color_black_Size_4cm_20261207_152317_822549 `trial_20261207_152356_001152` 帧1152-1189: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_152431_820677 `trial_20261207_152539_002019` 帧2019-2066: closure plateau too short (0 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_152431_820677 `trial_20261207_152549_002342` 帧2342-2379: aperture excursion 8.2 mm < 10.0 mm; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_152431_820677 `trial_20261207_152629_003530` 帧3530-3579: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_152743_416751 `trial_20261207_152803_000612` 帧612-657: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_152743_416751 `trial_20261207_152817_001012` 帧1012-1055: no closure plateau (5 stable frames near object) found; one-frame aperture spike 27.8 mm (> 10.0); possible landmark glitch; pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_152743_416751 `trial_20261207_152843_001797` 帧1797-1836: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_152743_416751 `trial_20261207_152909_002573` 帧2573-2622: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_black_Size_4cm_20261207_152743_416751 `trial_20261207_152911_002651` 帧2651-2702: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153054_000096` 帧96-130: pre-action rest only 5 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153114_000719` 帧719-758: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153128_001121` 帧1121-1153: closure plateau too short (2 frames after confirmation); pre-action rest only 5 frames (< 6)
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153137_001403` 帧1403-1437: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153217_002598` 帧2598-2651: no closure plateau (5 stable frames near object) found
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153238_003219` 帧3219-3275: no closure plateau (5 stable frames near object) found; detection lost: 14 invalid frames (longest run 14); pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153258_003826` 帧3826-3874: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_black_Size_4cm_20261207_153050_948031 `trial_20261207_153313_004262` 帧4262-4313: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_153511_610693 `trial_20261207_153633_002446` 帧2446-2482: no closure plateau (5 stable frames near object) found; recording ends during near phase
- TRIAL_Color_blue_Size_3cm_20261207_153709_662091 `trial_20261207_153715_000165` 帧165-210: aperture excursion 9.7 mm < 10.0 mm
- TRIAL_Color_blue_Size_3cm_20261207_153709_662091 `trial_20261207_153745_001063` 帧1063-1109: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154010_000047` 帧47-82: closure plateau too short (2 frames after confirmation)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154024_000484` 帧484-537: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154041_000992` 帧992-1024: no closure plateau (5 stable frames near object) found; distance rises 41.7 mm during approach (interrupted/repeated reach); closest distance 83.4 mm much larger than recording near level 40.9 mm
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154044_001064` 帧1064-1097: no stationary far rest before approach; previous withdrawal not settled before approach; pre-action rest only 0 frames (< 6)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154113_001949` 帧1949-1991: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154130_002466` 帧2466-2504: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154208_003594` 帧3594-3640: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154008_674066 `trial_20261207_154218_003905` 帧3905-3967: closure plateau too short (2 frames after confirmation); detection lost: 9 invalid frames (longest run 9); pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154537_238689 `trial_20261207_154635_001750` 帧1750-1793: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155039_001444` 帧1444-1527: two separate aperture openings before closure (repeated action?); aperture changed 46 frames before the hand started approaching (hesitation/early opening); onset uncertain; distance rises 39.3 mm during approach (interrupted/repeated reach); pre-action rest only 3 frames (< 6)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155044_001594` 帧1594-1635: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155135_003114` 帧3114-3155: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155224_004589` 帧4589-4633: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155231_004803` 帧4803-4858: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155319_006222` 帧6222-6265: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155353_007248` 帧7248-7273: no closure plateau (5 stable frames near object) found; timestamp gap 1.055 s inside segment
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155425_008167` 帧8167-8214: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155442_008667` 帧8667-8716: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155501_009247` 帧9247-9295: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_154951_794539 `trial_20261207_155504_009328` 帧9328-9377: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_155616_064284 `trial_20261207_155622_000187` 帧187-229: pre-action segment not quiet (distance/aperture moving)
- TRIAL_Color_blue_Size_3cm_20261207_155616_064284 `trial_20261207_155624_000260` 帧260-288: no closure plateau (5 stable frames near object) found; closest distance 82.2 mm much larger than recording near level 38.1 mm
- TRIAL_Color_blue_Size_3cm_20261207_155702_301052 `trial_20261207_155744_001271` 帧1271-1302: no closure plateau (5 stable frames near object) found; closest distance 80.4 mm much larger than recording near level 44.7 mm
- TRIAL_Color_blue_Size_3cm_20261207_155702_301052 `trial_20261207_155746_001324` 帧1324-1358: no stationary far rest before approach; previous withdrawal not settled before approach; pre-action rest only 0 frames (< 6)

## 方法

- 每段录制用 index MCP–物体距离（mm）的滞回阈值（近/远分位数区间的35%/65%）识别每次接近；不按固定秒数裁剪。
- 起点：动作开始帧 = 距离低于远端静止基线5.0 mm 与开度高于静止开度4.0 mm 中较早者；向前保留至多10帧静止段，但不早于上一动作撤手稳定点。
- 闭合：开度峰值后，首个连续5帧开度波动≤3.0 mm、距离波动≤4.0 mm、贴近物体且开度降到近端25分位+3.0 mm 内的位置。
- 终点：闭合确认后保留至多10帧稳定平台；若开度重新张开（>平台+6.0 mm 连续2帧）或距离持续回升（>近端基线+6.0 mm 连续4帧且上升）更早出现，则在其前一帧截断。
- 待检查：多次开合、接近中距离回升、距离突跳、检测丢失（连续>2帧或合计>3帧）、无闭合平台、平台过短、动作前静止不足/不静、边界不确定等。待检查片段导出到各尺寸目录的 `review_required/`，未删除。
- 导出命名 `trial_YYYYMMDD_HHMMSS_<起始原始帧号>`（JST），与 Review.py 识别规则兼容；`Review.py` 可直接指向 `Data\1207_Collected\<n>` 或其 `review_required` 子目录。

## 图

- 叠加图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1207\overlay_*mm_qualified.png`、`overlay_*mm_all.png`
- 裁剪边界预览（整段时间轴，绿=合格，橙=待检查）：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1207\boundary_previews`
- 起点/峰值/闭合/终点帧图：`C:\MineApp\Code\Multimodal_Imitation_Learning\Report\Segmentation_1207\contact_sheets`
