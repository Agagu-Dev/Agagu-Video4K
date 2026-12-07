@echo off
chcp 65001 >nul
set "PY=%~dp0runtime\python\python.exe"
if not exist "%PY%" (
  echo 還沒安裝。請先雙擊「安裝.bat」。
  pause
  exit /b 1
)
"%PY%" -s "%~dp0restore.py" %*
pause
