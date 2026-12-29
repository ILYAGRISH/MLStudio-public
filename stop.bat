@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ML Studio is not installed in this folder.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 launch.py --stop
if errorlevel 1 (
    pause
    exit /b 1
)
