@echo off
setlocal
set "SRC=%~dp04"
set "BAK=%~dp0_settings_backup_sim"
for /d %%D in ("%BAK%\trial_*") do (
  if exist "%%D\settings.json" (
    move /y "%%D\settings.json" "%SRC%\%%~nxD\settings.json" >nul
    echo restored %%~nxD
  )
)
echo.
echo Done.
pause
