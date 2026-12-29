@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe uv venv --python 3.12 .venv || exit /b 1
if not exist .venv-ml\Scripts\python.exe uv venv --python 3.12 .venv-ml || exit /b 1
uv pip install --python .venv -r requirements.txt || exit /b 1
uv pip install --python .venv-ml -r requirements-ml.txt || exit /b 1
.venv-ml\Scripts\python.exe -X utf8 -m tools.download_l04 --examples-only || exit /b 1
.venv\Scripts\python.exe -X utf8 -m tools.download_coco11 --photos-only || exit /b 1
pushd frontend
call npm.cmd ci --no-fund --no-audit || exit /b 1
call npm.cmd run build || exit /b 1
popd
