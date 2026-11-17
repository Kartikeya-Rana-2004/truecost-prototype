@echo off
rem Start TrueCost on Windows. Close this window (or press Ctrl+C) to stop it.
set "EXE=%LOCALAPPDATA%\TrueCost\venv\Scripts\truecost.exe"
if not exist "%EXE%" (
  echo TrueCost is not installed yet. Running install_windows.bat first...
  call "%~dp0install_windows.bat" || exit /b 1
)
"%EXE%" %*
pause
