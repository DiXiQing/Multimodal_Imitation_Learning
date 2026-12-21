# Swap two flagged 20 mm trials into backup and bring back the next two clean ones by R2 rank.
# Appends each move to the existing move log. Run from anywhere.
$Root = Split-Path $PSScriptRoot -Parent
$D = Join-Path $Root 'Data\1206Yang\2'
$log = Join-Path $Root 'Report\R2_Consistency_1206Yang\20mm_Top200_AllDirect\move_log_20261210.csv'
$moves = @(
  @("$D\trial_20261207_160442_000384", "$D\backup\trial_20261207_160442_000384", "0.809279196600507"),
  @("$D\trial_20261207_161019_010495", "$D\backup\trial_20261207_161019_010495", "0.8811479034907564"),
  @("$D\backup\trial_20261207_160918_008667", "$D\trial_20261207_160918_008667", "0.6925187387072733"),
  @("$D\backup\trial_20261207_160758_006258", "$D\trial_20261207_160758_006258", "0.6892612088222313")
)
foreach ($m in $moves) {
  if (-not (Test-Path -LiteralPath $m[0])) { throw "missing $($m[0])" }
  if (Test-Path -LiteralPath $m[1]) { throw "already exists $($m[1])" }
  Move-Item -LiteralPath $m[0] -Destination $m[1] -ErrorAction Stop
  Add-Content -LiteralPath $log -Value ($m -join ',') -Encoding utf8
}
"20 mm kept: " + (Get-ChildItem $D -Directory | Where-Object Name -ne 'backup').Count
"backup:     " + (Get-ChildItem "$D\backup" -Directory).Count
