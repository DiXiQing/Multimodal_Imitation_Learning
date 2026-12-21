# 40 mm: move the 20 lowest-R2 kept trials (original R2, reference = all 347) from Data\1206Yang\4 to 4\backup.
# List: Report\R2_Consistency_1206Yang\40mm_Top200_AllDirect\lowest20_to_backup_20261212.csv. Appends to the 40 mm move log.
$Root = Split-Path $PSScriptRoot -Parent
$D = Join-Path $Root 'Data\1206Yang\4'
$O = Join-Path $Root 'Report\R2_Consistency_1206Yang\40mm_Top200_AllDirect'
$log = Join-Path $O 'move_log_20261210.csv'
$list = Import-Csv (Join-Path $O 'lowest20_to_backup_20261212.csv') -Encoding UTF8
if ($list.Count -ne 20) { throw "expected 20 rows, got $($list.Count)" }
$kept = (Get-ChildItem $D -Directory | Where-Object Name -ne 'backup').Count
if ($kept -ne 200) { throw "expected 200 kept trials before moving, found $kept" }
foreach ($r in $list) {
  if (-not (Test-Path -LiteralPath "$D\$($r.folder)")) { throw "missing $($r.folder)" }
  if (Test-Path -LiteralPath "$D\backup\$($r.folder)") { throw "already in backup: $($r.folder)" }
}
foreach ($r in $list) {
  $s = "$D\$($r.folder)"; $t = "$D\backup\$($r.folder)"
  Move-Item -LiteralPath $s -Destination $t -ErrorAction Stop
  Add-Content -LiteralPath $log -Value "$s,$t,$($r.r2_original_ref),lowest 20 of kept 200 (user request 2026-12-12)" -Encoding utf8
}
"40 mm kept: " + (Get-ChildItem $D -Directory | Where-Object Name -ne 'backup').Count
"backup:     " + (Get-ChildItem "$D\backup" -Directory).Count
