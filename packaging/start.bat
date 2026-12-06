@echo off
rem Starts Shamwari with its bundled runtime (nothing to install). Settings: shamwari.cfg
setlocal
cd /d "%~dp0"
title Shamwari

rem KEY=VALUE lines from shamwari.cfg; variables already set in the environment take precedence.
if exist shamwari.cfg for /f "usebackq eol=# tokens=1,* delims==" %%a in ("shamwari.cfg") do if not defined %%a set "%%a=%%b"
if not defined SHAMWARI_PORT set SHAMWARI_PORT=8000

if not exist "runtime\python.exe" (
    echo The runtime folder is missing. Copy the whole Shamwari folder, not just this file.
    pause
    exit /b 1
)

echo Starting Shamwari. The first start takes up to a minute while the models load.
echo Keep this window open while you use Shamwari; close it to stop.
echo.
"runtime\python.exe" -m app.server
if errorlevel 1 (
    echo.
    echo Shamwari stopped with an error, shown above. Logs from the model servers are in the logs folder.
    echo If port %SHAMWARI_PORT% is already in use, change SHAMWARI_PORT in shamwari.cfg.
    pause
)
