@echo off
rem One-time setup on Windows: creates .venv, installs the pinned libraries, runs the tests and an end-to-end check.
rem The trained models ship in artifacts\. To retrain them and compare: .venv\Scripts\python reproduce.py
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "PY="
for %%V in (3.13 3.12 3.11 3.10 3.9) do (
  if not defined PY ( py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V" )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.9 to 3.13 is needed. Install Python 3.12 from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH", then run this again.
  pause & exit /b 1
)
echo ==^> Using !PY!
echo ==^> Creating virtual environment (.venv)
!PY! -m venv .venv || goto :fail
.venv\Scripts\python.exe -m pip install -q --upgrade pip || goto :fail
.venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :fail
echo ==^> Running tests
.venv\Scripts\python.exe -m pytest -q tests || goto :fail
echo ==^> End-to-end check (no Ollama needed)
.venv\Scripts\python.exe smoke_test.py || goto :fail
echo ==^> Setup complete. Start the app with run_windows.bat
pause
exit /b 0
:fail
echo Setup failed. See the messages above.
pause
exit /b 1
