@echo off
cd /d "%~dp0"
call install-live.bat || exit /b 1
uv pip install --python .venv-live -r requirements-live-l03.txt || exit /b 1
.venv-live\Scripts\python.exe -X utf8 -m tools.download_live_l03
