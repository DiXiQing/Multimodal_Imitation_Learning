Real-time metrics over ALL valid live trials (no performance-based selection).

Read-only with respect to existing data: every input file is only read; all
outputs go to a new folder Report/Realtime_AllValid_<timestamp>/.

Rules
- Only live predictions (predicted_function_mm / predicted_mlp_mm /
  predicted_lstm_mm) are used. Replay columns are never used.
- A trial is included if it has >= MIN_FRAMES common valid frames
  (common_valid == True and all three predictions and the measured aperture
  finite). No selection by model performance.
- Per-trial RMSE / R^2 on common valid frames; NRMSE = RMSE / range of the
  measured aperture over all common frames of the included trials of that
  participant (or P1 model-version group) * 100.
- Participant summary: mean +- sample SD over trials. Three-participant summary:
  mean +- sample SD of participant means.

Sources
- P1 (1101_D): Data/1101_D/Realtime/** (cropped grasp segments) and
  Data/1101_D/Realtime_New/** (12/07 sessions, not cropped). Model version is
  taken from the raw session folder (New/Result/RealTime_Joint_Three_Models_*/
  <session>/model_sources.json) that contains the same trial; cropped copies are
  checked to be exact row subsets of that raw trial.
- P2 (1115_Song): Data/1115_Song/Realtime/** excluding backup/crop_history
  (older crop versions of the same trials).
- P3 (1118_ferina): the 183 trials of the formal session
  Data/Ferina_Realtime/three_model_live_20261203_143434_370846, cropped with the
  boundaries in Data/1118_ferina/RealTime/three_model_live_..._cropped183/
  crop_manifest.json (raw originals; the time-stretched copies made on 12/04
  are not used).
