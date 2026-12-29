@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem Commands: no args or --source colab|github (network install);
rem --check, --help, --from-folder PATH, --backup PATH, --source bundled are offline.
rem --source bundled never enables network; with .venv present batch uses it directly.
rem Offline by default; online uv is allowed only for a valid install request:
rem no arguments, or a single --source colab/github (also --source=colab/github).
set "NETWORK=0"
if "%~1"=="" set "NETWORK=1"
if "%~1"=="" goto after_args
if /I "%~1"=="--source" goto check_source
if /I "%~1"=="--source=colab" goto check_source_equals
if /I "%~1"=="--source=github" goto check_source_equals
goto after_args

:check_source
if not "%~3"=="" goto after_args
if /I "%~2"=="colab" set "NETWORK=1"
if /I "%~2"=="github" set "NETWORK=1"
goto after_args

:check_source_equals
if not "%~2"=="" goto after_args
set "NETWORK=1"

:after_args
if not exist ".venv\Scripts\python.exe" goto use_uv

".venv\Scripts\python.exe" -X utf8 "%~dp0tools\install_course.py" %*
exit /b %errorlevel%

:use_uv
where uv >nul 2>nul
if errorlevel 1 goto no_python
if "%NETWORK%"=="1" goto uv_online
goto uv_offline

:uv_online
uv run --no-project --python 3.12 python -X utf8 "%~dp0tools\install_course.py" %*
exit /b %errorlevel%

:uv_offline
uv run --offline --no-python-downloads --no-project --python 3.12 python -X utf8 -c "import sys" >nul 2>nul
if errorlevel 1 goto no_python_offline
uv run --offline --no-python-downloads --no-project --python 3.12 python -X utf8 "%~dp0tools\install_course.py" %*
exit /b %errorlevel%

:no_python
echo [install-course] Не найден .venv\Scripts\python.exe и команда uv.
echo [install-course] Нужен установленный Python 3.12 и uv (или .venv с Python 3.12).
echo [install-course] Пример: uv venv --python 3.12 .venv
echo [install-course] Подробная справка: install-course.bat --help
exit /b 1

:no_python_offline
echo [install-course] Нужен установленный Python 3.12: без .venv и без сети uv не смог его найти.
echo [install-course] Офлайн-режим включён по умолчанию; сетевой uv --no-project --python 3.12 используется только для установки без аргументов или с --source colab/github.
echo [install-course] Установите Python 3.12 или создайте .venv (uv venv --python 3.12 .venv) и повторите запуск.
exit /b 1
