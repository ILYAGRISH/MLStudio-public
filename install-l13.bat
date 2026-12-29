@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-nn\Scripts\python.exe" call install-l05.bat %1
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X utf8 -m tools.download_fashion
exit /b %errorlevel%
