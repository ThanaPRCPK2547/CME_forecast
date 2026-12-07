@echo off
cd /d "%~dp0"
if not exist ".venv\setup_ok.txt" (
    echo First run on this machine: setting up the Python environment ...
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
set "CME_TEMPORAL=1"
".venv\Scripts\python.exe" -m cme.main_cme_gui --select-range
if errorlevel 1 pause
