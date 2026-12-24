@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set PYTHONPATH=%CD%\src;%PYTHONPATH%
start "" pythonw -m unjello
if errorlevel 1 (
    python -m unjello
    pause
)
