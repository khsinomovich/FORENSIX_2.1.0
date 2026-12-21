@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
  start "FORENSIX local server" cmd /k "py -3 -m http.server 8000 --bind 127.0.0.1"
) else (
  where python >nul 2>&1
  if errorlevel 1 (
    echo Python 3 not found. Opening manual mode. For AI install Python 3 or use VS Code Live Server.
    start "" "%~dp0index.html"
    pause
    exit /b
  )
  start "FORENSIX local server" cmd /k "python -m http.server 8000 --bind 127.0.0.1"
)
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:8000/
