@echo off
setlocal
cd /d "%~dp0"
title CME GUI
if not exist ".venv\setup_ok.txt" (
    echo First run on this machine: setting up the Python environment ...
    call "%~dp0setup_env.bat" --from-launcher
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" scripts\launch\desktop_launcher.py gui
if errorlevel 1 pause
