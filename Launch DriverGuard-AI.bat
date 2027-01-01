@echo off
cd /d "%~dp0"
echo Starting DriverGuard-AI... (this takes a few seconds)
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "driverguard_app.py"
if errorlevel 1 pause
