@echo off
setlocal
set "SO101_PYTHON=D:\software\anaconda3\envs\yolov8\python.exe"
set "SO101_PREVIEW=E:\leafhe\code\code_learning\grasp_web-main\docs\lerobot-mujoco\teleop_preview.py"
if not exist "%SO101_PYTHON%" (
  echo Python not found: %SO101_PYTHON%
  pause
  exit /b 1
)
if not exist "%SO101_PREVIEW%" (
  echo Preview script not found: %SO101_PREVIEW%
  pause
  exit /b 1
)
"%SO101_PYTHON%" "%SO101_PREVIEW%" --project-root "%~dp0." --robot so101
if errorlevel 1 pause
endlocal
