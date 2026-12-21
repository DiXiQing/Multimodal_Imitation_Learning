@echo off
setlocal
set "SRC=%~dp04"
set "BAK=%~dp0_settings_backup_sim"
set /a N=0
for /d %%D in ("%SRC%\trial_20261210_*") do (
  if exist "%%D\settings.json" (
    if not exist "%BAK%\%%~nxD" mkdir "%BAK%\%%~nxD"
    move /y "%%D\settings.json" "%BAK%\%%~nxD\settings.json" >nul
    echo moved %%~nxD
    set /a N+=1
  )
)
echo.
echo Done. Backup: %BAK%
pause
