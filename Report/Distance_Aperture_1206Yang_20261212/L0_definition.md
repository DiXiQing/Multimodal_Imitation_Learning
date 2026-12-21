# 1206Yang normalized distance and grip aperture

Data root: C:\MineApp\Code\Multimodal_Imitation_Learning\Data\1206Yang

Current data verification: the final size directories are 2, 3 and 4. See
Report/R2_Consistency_1206Yang/*mm_Top200_AllDirect/move_log_20261210.csv
and Report/Manual_Trim_20261210/trim_log.csv. The latter documents edits
to the current trials and locates originals under a report directory.

20 mm: 200 current direct trials; new vs kept list: ['trial_20261207_160545_002265', 'trial_20261207_160551_002451', 'trial_20261207_160729_005370', 'trial_20261207_160736_005603', 'trial_20261207_160758_006258', 'trial_20261207_160918_008667', 'trial_20261207_161213_000818', 'trial_20261207_161727_001804', 'trial_20261207_161846_004182']; removed: ['trial_20261207_160442_000384', 'trial_20261207_160959_009890', 'trial_20261207_161019_010495', 'trial_20261207_161033_010907', 'trial_20261207_161628_000036', 'trial_20261207_161630_000095', 'trial_20261207_161751_002541', 'trial_20261207_161754_002621', 'trial_20261207_161907_004806']
30 mm: 200 current direct trials; new vs kept list: ['trial_20261207_153518_000221', 'trial_20261207_153541_000899', 'trial_20261207_153620_002067', 'trial_20261207_154211_003678', 'trial_20261207_154249_004821', 'trial_20261207_154702_002559', 'trial_20261207_155008_000514', 'trial_20261207_155022_000927', 'trial_20261207_155111_002386', 'trial_20261207_155335_006699', 'trial_20261207_155915_003982', 'trial_20261207_155940_004754']; removed: ['trial_20261207_153633_002446', 'trial_20261207_154012_000110', 'trial_20261207_154121_002179', 'trial_20261207_154223_004037', 'trial_20261207_154512_000024', 'trial_20261207_154514_000089', 'trial_20261207_154516_000160', 'trial_20261207_154521_000305', 'trial_20261207_154605_000839', 'trial_20261207_155224_004589', 'trial_20261207_155353_007248', 'trial_20261207_155622_000187']
40 mm: 200 current direct trials; new vs kept list: []; removed: []

Only direct segmented trial directories were considered. Backup and other
non-trial entries were not traversed. Direct trials marked review_required in
segment.json were excluded (12). No R-squared filter was applied.

## L0 definition

Source: Report/R2_Consistency_1206Yang/method.json and
Program/R2_Consistency_1206Yang.py (load and curve).

For each current camera.csv, L0 is the distance on the first row satisfying
valid == 1, index_mcp_distance_valid == 1 and finite values for both
index_mcp_object_distance_mm and finger_width_mm. L0 must be positive.
included_trials.csv records its zero-based row, original frame and value in mm.
L/L0 is computed from index_mcp_object_distance_mm. Aperture is finger_width_mm.

Samples retain camera.csv order, verified against t_camera. Invalid rows and
missing frame intervals break the line. Isolated valid samples appear as dots.
The shared axes cover the global finite data range, with a small margin.
The x-axis decreases left to right to match the existing R-squared plots.

anomalies.csv records exclusions, invalid or missing frames, segmentation
flags and the existing R-squared diagnostic thresholds (aperture range < 10 mm,
minimum L/L0 > 0.50, maximum L/L0 > 1.15, or distance step > 54 mm between
valid rows). Diagnostic flags alone do not remove plotted trials.

Plotted trial counts: {20: 196, 30: 192, 40: 200}. PNG: 360 dpi. SVG: vector.
