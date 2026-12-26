@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
".venv-rocm\Scripts\python.exe" -m hangul_core.live_lab %*
if errorlevel 1 pause
