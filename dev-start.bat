@echo off
title CleanWave Dev Launcher
echo =============================================
echo  CleanWave Dev Stack
echo =============================================
echo.

REM Check Redis is running
"C:\laragon\bin\redis\redis-x64-5.0.14.1\redis-cli.exe" ping >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Redis is not running. Start it from Laragon first.
    pause
    exit /b 1
)
echo [OK] Redis is running

REM Check required dirs exist
if not exist "C:\laragon\www\cleanwave-files" mkdir "C:\laragon\www\cleanwave-files"
if not exist "C:\laragon\tmp\cleanwave" mkdir "C:\laragon\tmp\cleanwave"
echo [OK] Directories ready

echo.
echo Starting services...
echo.

start "CleanWave: FastAPI Worker" cmd /k "cd /d %~dp0worker && call venv\Scripts\activate && set PYTHONPATH=. && set PYTHONUTF8=1 && uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload"
timeout /t 3 /nobreak >nul

start "CleanWave: Celery Worker" cmd /k "cd /d %~dp0worker && call venv\Scripts\activate && set PYTHONPATH=. && set PYTHONUTF8=1 && celery -A tasks worker --loglevel=info --concurrency=2 --pool=solo"
timeout /t 3 /nobreak >nul

start "CleanWave: Node Gateway" cmd /k "cd /d %~dp0api && node src/server.js"
timeout /t 3 /nobreak >nul

start "CleanWave: React Dev" cmd /k "cd /d %~dp0frontend && npm run dev"
timeout /t 2 /nobreak >nul

echo.
echo =============================================
echo  All services started!
echo  Open http://cleanwave.test  or  http://localhost:5173
echo =============================================
echo.
pause
