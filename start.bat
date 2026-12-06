@echo off
rem Starts Shamwari at http://127.0.0.1:8000
cd /d "%~dp0"
".venv\Scripts\python.exe" -m app.server
rem If it stops (error, or the port is already taken), keep the window open so the message can be read.
if errorlevel 1 pause
if not errorlevel 1 (echo. & echo Shamwari stopped. & pause)
