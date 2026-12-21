# 40 mm: keep top 200 by R2 (6 broken + 1 uncomputable excluded) in Data\1206Yang\4, move the other 148 to 4\backup.
# List comes from Report\R2_Consistency_1206Yang\40mm_Top200_AllDirect\dropped_148.csv. Every move is logged. Run from anywhere.
$Root = Split-Path $PSScriptRoot -Parent
$D = Join-Path $Root 'Data\1206Yang\4'
$O = Join-Path $Root 'Report\R2_Consistency_1206Yang\40mm_Top200_AllDirect'
$log = Join-Path $O 'move_log_20261210.csv'
$drop = Import-Csv (Join-Path $O 'dropped_148.csv') -Encoding UTF8
if ($drop.Count -ne 148) { throw "expected 148 rows, got $($drop.Count)" }
if (Test-Path "$D\backup") { throw 'backup already exists' }
if (Test-Path $log) { throw 'log already exists' }
foreach ($r in $drop) { if (-not (Test-Path -LiteralPath "$D\$($r.folder)")) { throw "missing $($r.folder)" } }
New-Item -ItemType Directory "$D\backup" | Out-Null
Set-Content -LiteralPath $log -Value 'source,destination,r2_all347_ref,reason' -Encoding utf8
foreach ($r in $drop) {
  $s = "$D\$($r.folder)"; $t = "$D\backup\$($r.folder)"
  Move-Item -LiteralPath $s -Destination $t -ErrorAction Stop
  Add-Content -LiteralPath $log -Value "$s,$t,$($r.r2),$($r.drop_reason)" -Encoding utf8
}
"40 mm kept: " + (Get-ChildItem $D -Directory | Where-Object Name -ne 'backup').Count
"backup:     " + (Get-ChildItem "$D\backup" -Directory).Count
