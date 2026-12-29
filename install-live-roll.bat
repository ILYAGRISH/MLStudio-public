@echo off
setlocal
cd /d "%~dp0"

set "GROUP=%~1"
if "%GROUP%"=="" set "GROUP=base"
if /I "%GROUP%"=="help" goto usage
if /I "%GROUP%"=="-h" goto usage
if /I "%GROUP%"=="--help" goto usage
if /I "%GROUP%"=="/?" goto usage

set "KNOWN=0"
for %%G in (base torch l06-start l04 vision l05 l06 l07 l08 l09 l10 l11 l12 l13 l14 l15) do if /I "%GROUP%"=="%%G" set "KNOWN=1"
if "%KNOWN%"=="0" (
    echo [live-roll] Unknown group: %GROUP%
    goto usage_error
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [live-roll] uv was not found in PATH. Install uv first.
    exit /b 1
)

if defined UV_LINK_MODE goto after_link_mode
set "MS_UV_CACHE="
set "MS_UV_CACHE_OK="
for /f "usebackq delims=" %%I in (`uv cache dir 2^>nul ^&^& echo MS_UV_CACHE_OK`) do if not defined MS_UV_CACHE (set "MS_UV_CACHE=%%I") else if "%%I"=="MS_UV_CACHE_OK" set "MS_UV_CACHE_OK=1"
if not defined MS_UV_CACHE_OK goto after_link_mode
if not defined MS_UV_CACHE goto after_link_mode
set "MS_PROJECT_DRIVE=%~d0"
if not "%MS_PROJECT_DRIVE:~1,1%"==":" goto after_link_mode
set "MS_CACHE_DRIVE=%MS_UV_CACHE:~0,2%"
if not "%MS_CACHE_DRIVE:~1,1%"==":" goto after_link_mode
if /I "%MS_PROJECT_DRIVE%"=="%MS_CACHE_DRIVE%" goto after_link_mode
set "UV_LINK_MODE=copy"

:after_link_mode

if not exist ".venv-live\Scripts\python.exe" (
    echo [live-roll] Creating .venv-live with Python 3.12...
    uv venv --python 3.12 .venv-live || exit /b 1
)

set "REQ="
if /I "%GROUP%"=="torch" set "REQ=requirements-live-roll-torch.txt"
if /I "%GROUP%"=="l04" set "REQ=requirements-live-roll-l04.txt"
if /I "%GROUP%"=="l06-start" set "REQ=requirements-live-roll-l06-start.txt"
if /I "%GROUP%"=="vision" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l05" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l06" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l07" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l08" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l12" set "REQ=requirements-live-roll-vision.txt"
if /I "%GROUP%"=="l09" set "REQ=requirements-live-roll-l09.txt"
if /I "%GROUP%"=="l10" set "REQ=requirements-live-roll-l10.txt"
if /I "%GROUP%"=="l11" set "REQ=requirements-live-roll-l11.txt"
if /I "%GROUP%"=="l13" set "REQ=requirements-live-roll-l13.txt"
if /I "%GROUP%"=="l14" set "REQ=requirements-live-roll-l14.txt"
if /I "%GROUP%"=="l15" set "REQ=requirements-live-roll-l15.txt"

if /I "%GROUP%"=="base" (
    echo [live-roll] Installing base into .venv-live...
    uv pip install --python .venv-live -r requirements-live-roll.txt || exit /b 1
    .venv-live\Scripts\python.exe -X utf8 -m tools.live_roll_setup --group base --require base
) else (
    echo [live-roll] Installing base + %GROUP% together into .venv-live...
    uv pip install --python .venv-live -r requirements-live-roll.txt -r "%REQ%" || exit /b 1
    .venv-live\Scripts\python.exe -X utf8 -m tools.live_roll_setup --group base --group %GROUP% --require base --require %GROUP%
)
if errorlevel 1 (
    echo [live-roll] Diagnostics failed. See messages above.
    exit /b 1
)

if /I "%GROUP%"=="l06-start" (
    echo [live-roll] L06 first example: packages are installed; model weights are separate.
    echo [live-roll]   .\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt
)

echo [live-roll] Done. No datasets, model weights or notebook cells were downloaded or executed.
echo [live-roll] Start ML Studio with start.bat and open the course there.
exit /b 0

:usage
echo Usage: install-live-roll.bat [group]
echo   base (default)  shared base libraries in .venv-live (no torch/models)
echo   torch           CPU torch==2.16.0 (pinned version, no models)
echo   l06-start       minimal L06 first example: base + torch + torchvision only
echo   l04             torch + CatBoost + tabular L04 packages
echo   vision          L05-L08 and L12 (aliases: l05 l06 l07 l08 l12)
echo   l09 l10 l11 l13 l14 l15  per-lecture optional extras
echo Groups are installed together with the base in one uv resolution.
echo l06-start installs only base + torch + torchvision and does not download data or weights.
echo For the L06 first example, prepare the weight separately after installing l06-start:
echo     .\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt
echo Start the course with start.bat (no separate Jupyter server is needed).
exit /b 0

:usage_error
exit /b 1
