@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
if not exist ".env-act\Scripts\python.exe" (
    echo The .env-act Python environment is missing.
    if "%~1"=="" pause
    exit /b 1
)
".env-act\Scripts\python.exe" -u -m act_demo.odsc.simulation.run_sim %*
set "ACT_EXIT=%errorlevel%"
if not "%ACT_EXIT%"=="0" if "%~1"=="" pause
exit /b %ACT_EXIT%
