@echo off
rem Start TrueCost on http://127.0.0.1:8766. Close this window (or press Ctrl+C) to stop it.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run setup_windows.bat first. & pause & exit /b 1 )
if not defined OLLAMA_URL set "OLLAMA_URL=http://127.0.0.1:11434"
if not defined PORT set "PORT=8766"
start "" "http://127.0.0.1:%PORT%"
.venv\Scripts\python.exe -m truecost.app --artifacts artifacts --ollama "%OLLAMA_URL%" --port %PORT%
pause
