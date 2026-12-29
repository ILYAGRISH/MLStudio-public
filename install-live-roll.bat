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
for %%G in (base torch l04 vision l05 l06 l07 l08 l09 l10 l11 l12 l13 l14 l15) do if /I "%GROUP%"=="%%G" set "KNOWN=1"
if "%KNOWN%"=="0" (
    echo [live-roll] Unknown group: %GROUP%
    goto usage_error
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [live-roll] uv was not found in PATH. Install uv first.
    exit /b 1
)

if not exist ".venv-live\Scripts\python.exe" (
    echo [live-roll] Creating .venv-live with Python 3.12...
    uv venv --python 3.12 .venv-live || exit /b 1
)

set "REQ="
if /I "%GROUP%"=="torch" set "REQ=requirements-live-roll-torch.txt"
if /I "%GROUP%"=="l04" set "REQ=requirements-live-roll-l04.txt"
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

echo [live-roll] Done. No datasets, model weights or notebook cells were downloaded or executed.
echo [live-roll] Start ML Studio with start.bat and open the course there.
exit /b 0

:usage
echo Usage: install-live-roll.bat [group]
echo   base (default)  shared base libraries in .venv-live (no torch/models)
echo   torch           CPU torch==2.16.0 (pinned version, no models)
echo   l04             torch + CatBoost + tabular L04 packages
echo   vision          L05-L08 and L12 (aliases: l05 l06 l07 l08 l12)
echo   l09 l10 l11 l13 l14 l15  per-lecture optional extras
echo Groups are installed together with the base in one uv resolution.
echo Start the course with start.bat (no separate Jupyter server is needed).
exit /b 0

:usage_error
exit /b 1
