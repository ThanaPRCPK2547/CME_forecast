@echo off
setlocal
cd /d "%~dp0"
title CME setup
set "ARGS="
set "WAIT=1"
:parse
if "%~1"=="" goto run
if /i "%~1"=="--from-launcher" set "WAIT="
if /i "%~1"=="--cpu" set "ARGS=%ARGS% -Cpu"
if /i "%~1"=="--force" set "ARGS=%ARGS% -Force"
shift
goto parse
:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup\setup_env.ps1" %ARGS%
set "RC=%ERRORLEVEL%"
if defined WAIT pause
exit /b %RC%
