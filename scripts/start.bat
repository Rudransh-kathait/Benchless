@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run scripts\setup.bat first.
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend node_modules not found. Run scripts\setup.bat first.
    exit /b 1
)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [WARNING] Port 8000 is already in use. Stop the existing process or backend may fail to bind.
)

netstat -ano | findstr ":3000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [WARNING] Port 3000 is already in use. Next.js may choose an alternate port.
)

echo Starting Benchless Backend on http://127.0.0.1:8000 ...
start "Benchless Backend (FastAPI)" cmd /k "cd /d "%CD%" && .venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000"

echo Starting Benchless Frontend on http://localhost:3000 ...
start "Benchless Frontend (Next.js)" cmd /k "cd /d "%CD%\frontend" && npm run dev"

echo.
echo Benchless is launching in two windows:
echo   Frontend UI : http://localhost:3000
echo   Backend API : http://127.0.0.1:8000/docs
echo.
