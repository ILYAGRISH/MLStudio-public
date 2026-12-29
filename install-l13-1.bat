@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    exit /b 1
)
if not exist ".venv-nn\Scripts\python.exe" call install-l05.bat %1
if errorlevel 1 exit /b 1
uv pip install --python .venv "pillow>=11" || exit /b 1
uv pip install --python .venv-nn "pillow>=11" || exit /b 1
if /I "%~1"=="images" exit /b 0
uv pip install --python .venv-nn -r requirements-sd.txt || exit /b 1
".venv\Scripts\python.exe" -X utf8 -m tools.download_sd
exit /b %errorlevel%
