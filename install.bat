@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"

if defined UV_LINK_MODE goto install
set "MS_UV_CACHE="
set "MS_UV_CACHE_OK="
for /f "usebackq delims=" %%I in (`uv cache dir 2^>nul ^&^& echo MS_UV_CACHE_OK`) do if not defined MS_UV_CACHE (set "MS_UV_CACHE=%%I") else if "%%I"=="MS_UV_CACHE_OK" set "MS_UV_CACHE_OK=1"
if not defined MS_UV_CACHE_OK goto install
if not defined MS_UV_CACHE goto install
set "MS_PROJECT_DRIVE=%~d0"
if not "%MS_PROJECT_DRIVE:~1,1%"==":" goto install
set "MS_CACHE_DRIVE=%MS_UV_CACHE:~0,2%"
if not "%MS_CACHE_DRIVE:~1,1%"==":" goto install
if /I "%MS_PROJECT_DRIVE%"=="%MS_CACHE_DRIVE%" goto install
set "UV_LINK_MODE=copy"

:install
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
