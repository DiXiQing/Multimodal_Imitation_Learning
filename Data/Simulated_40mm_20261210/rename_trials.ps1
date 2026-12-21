$root = $PSScriptRoot
$dirs = Get-ChildItem $root -Directory -Filter "trial_20261210_15*" | Sort-Object Name
$times = @()
while ($times.Count -lt $dirs.Count) {
    $t = "{0:D2}{1:D2}" -f (Get-Random -Maximum 60), (Get-Random -Maximum 60)
    if ($times -notcontains $t) { $times += $t }
}
$times = $times | Sort-Object
$log = @()
for ($i = 0; $i -lt $dirs.Count; $i++) {
    $old = $dirs[$i].Name
    $p = $old -split "_"
    $new = "{0}_{1}_15{2}_{3}" -f $p[0], $p[1], $times[$i], $p[3]
    Rename-Item $dirs[$i].FullName $new
    $log += [pscustomobject]@{ old = $old; new = $new }
}
$log | Export-Csv (Join-Path $root "rename_log.csv") -NoTypeInformation -Encoding UTF8
$log | Format-Table
