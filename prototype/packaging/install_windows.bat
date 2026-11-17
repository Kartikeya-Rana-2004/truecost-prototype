@echo off
rem TrueCost installer for Windows. Double-click it, or run it from Command Prompt.
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\TrueCost\venv"

set "PY="
for %%V in (3.13 3.12 3.11 3.10 3.9) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo TrueCost needs Python 3.9 to 3.13.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/ and tick "Add python.exe to PATH", then run this again.
  pause & exit /b 1
)
echo ==^> Using !PY!
set "WHL="
for %%W in (truecost-*.whl) do set "WHL=%%W"
if not defined WHL ( echo No truecost-*.whl file next to this script. & pause & exit /b 1 )

echo ==^> Creating environment in %VENV%
!PY! -m venv "%VENV%" || goto :fail
"%VENV%\Scripts\python.exe" -m pip install -q --upgrade pip || goto :fail
echo ==^> Installing !WHL! and its libraries (a few minutes the first time)
"%VENV%\Scripts\python.exe" -m pip install -q "!WHL!" || goto :fail
"%VENV%\Scripts\python.exe" -m pip install -q --force-reinstall --no-deps "!WHL!" || goto :fail
"%VENV%\Scripts\truecost.exe" --where >nul || goto :fail
echo.
echo Installed. Start TrueCost by double-clicking start_windows.bat
echo It opens http://127.0.0.1:8766 in your browser. Live runs need Ollama; see INSTALL.md.
pause
exit /b 0

:fail
echo.
echo Install failed. See the messages above.
pause
exit /b 1
