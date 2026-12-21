# 1206Yang 散点图（2026-12-12 21:00 按当前数据重新生成）

口径同 14:15 / 14:50 版：2/3/4 直属试次（排除 backup），时长 = t_camera[-1] − t_camera[4]，
初始距离 = 第 5 帧 index_mcp_object_distance_mm。纳入 20/30/40 mm 各 200 组，无排除。

## 数据变化
- 14:50 之后又有 80 组 camera.csv 被改（约 15:04–15:09）：40 组 +18 帧（+0.6 s），40 组 +39 帧（+1.3 s），
  原时长均在 1.15–1.60 s。初始距离未变。明细：changed_since_1450.csv。
- 连同 14:29 的 50 组，当前共 130 组（20 mm 45、30 mm 43、40 mm 42）被时间拉伸：
  第 5 帧之后 t_camera 为严格均匀的 1/30 s，数值为插值结果，与 TopView 原始录像同编号帧不一致；
  segment.json、frames、视频未同步。这 130 组不是原始测量。

## 文件
- scatter_duration_vs_initial_distance.png/.svg：按要求的样式，未区分
- scatter_duration_vs_initial_distance_marked.png/.svg：空心圈 = 时间拉伸试次
- scatter_points.csv（modified 列标记）、included_trials.csv、anomalies.csv、changed_since_1415.csv、changed_since_1450.csv
