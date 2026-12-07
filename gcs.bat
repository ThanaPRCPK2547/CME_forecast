@echo off
setlocal
cd /d "%~dp0"
title GCS Fitting Tool
if not exist ".venv\setup_ok.txt" (
    call "%~dp0setup_env.bat" --from-launcher
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
set "PYTHONIOENCODING=utf-8"
set "QT_QPA_PLATFORM="
set "CME_LIMB_MODEL_PATH="
set "CME_HALO_MODEL_PATH="
set "CME_STEREO_MODEL_PATH="
".venv\Scripts\python.exe" -m gcs.gcs_gui
if errorlevel 1 pause
