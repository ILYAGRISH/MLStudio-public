@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
call "%~dp0install-course.bat" --source bundled
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo Курс проверен. Недостающие лекции добавлены из резерва.
  echo Существующие файлы не изменялись.
  echo Перезапустите ML Studio: stop.bat, затем start.bat.
) else (
  echo Установка не завершена, код выхода: %RC%.
)
echo.
pause
exit /b %RC%
