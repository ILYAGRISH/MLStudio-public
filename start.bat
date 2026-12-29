@echo off
cd /d "%~dp0"
if not exist "frontend\dist\index.html" call install.bat
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" launch.py
if errorlevel 1 pause
