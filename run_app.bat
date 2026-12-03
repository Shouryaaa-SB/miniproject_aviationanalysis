@echo off
setlocal EnableDelayedExpansion

REM ============================================================================
REM FlightSense - AI-Powered Aviation Intelligence Platform
REM Predict Smarter. Fly Better.
REM Windows Dual-Server Launch Script (FastAPI Port 8000 + Vite Port 5173)
REM ============================================================================

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
set "BACKEND_DIR=%ROOT_DIR%\backend"
set "VENV_PYTHON=%BACKEND_DIR%\.venv\Scripts\python.exe"

echo ============================================================================
echo   FlightSense - Launching Backend (Port 8000) ^& Frontend (Port 5173)
echo ============================================================================
echo.

REM --- 1. Verify Backend Environment ---
if not exist "%BACKEND_DIR%\main.py" (
    echo [ERROR] Backend entrypoint not found: "%BACKEND_DIR%\main.py"
    echo         Ensure run_app.bat is located inside C:\project131\
    pause
    exit /b 1
)

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Backend virtual environment not found at:
    echo         "%VENV_PYTHON%"
    echo.
    echo [FIX]   Create and configure the virtual environment first:
    echo           cd /d "%BACKEND_DIR%"
    echo           python -m venv .venv
    echo           .\.venv\Scripts\activate
    echo           pip install -r requirements.txt
    pause
    exit /b 1
)

"%VENV_PYTHON%" -c "import uvicorn, fastapi, lightgbm" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Required Python packages (uvicorn / fastapi / lightgbm^) failed to import.
    echo.
    echo [FIX]   Install backend requirements inside .venv:
    echo           cd /d "%BACKEND_DIR%"
    echo           .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

REM --- 2. Verify Frontend Environment & Node/npm PATH ---
if not exist "%ROOT_DIR%\package.json" (
    echo [ERROR] Frontend package.json not found in "%ROOT_DIR%".
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    REM Check fnm node installation directories and standard nodejs directory
    if exist "%APPDATA%\fnm\node-versions" (
        for /d %%D in ("%APPDATA%\fnm\node-versions\v*") do (
            if exist "%%~D\installation\npm.cmd" (
                set "PATH=%%~D\installation;!PATH!"
            )
        )
    )
    where npm >nul 2>&1
    if errorlevel 1 (
        if exist "%ProgramFiles%\nodejs\npm.cmd" (
            set "PATH=%ProgramFiles%\nodejs;!PATH!"
        )
    )
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm was not found on PATH or in standard fnm/nodejs locations.
    echo.
    echo [FIX]   Install Node.js ^(v18+^) or ensure fnm/nodejs is added to your PATH.
    pause
    exit /b 1
)

if not exist "%ROOT_DIR%\node_modules" (
    echo [ERROR] Frontend dependencies are not installed ^(missing node_modules^).
    echo.
    echo [FIX]   Install frontend packages first:
    echo           cd /d "%ROOT_DIR%"
    echo           npm install
    pause
    exit /b 1
)

REM --- 3. Check for Already Running Instances (Prevent Duplicates) ---
set "BACKEND_RUNNING=0"
netstat -ano -p TCP | findstr /C:":8000 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    set "BACKEND_RUNNING=1"
)

set "FRONTEND_RUNNING=0"
netstat -ano -p TCP | findstr /C:":5173 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    set "FRONTEND_RUNNING=1"
)

REM --- 4. Launch Missing Services in Separate Terminal Windows ---
if "%BACKEND_RUNNING%"=="1" (
    echo [SKIP] FastAPI backend is already listening on port 8000 ^(avoiding duplicate^).
) else (
    echo [START] Launching FastAPI Backend in new window on http://127.0.0.1:8000 ...
    start "FlightSense - FastAPI Backend (Port 8000)" /D "%BACKEND_DIR%" cmd /k ".venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000"
)

if "%FRONTEND_RUNNING%"=="1" (
    echo [SKIP] React Vite dev server is already listening on port 5173 ^(avoiding duplicate^).
) else (
    echo [START] Launching React Vite Frontend in new window on http://127.0.0.1:5173 ...
    start "FlightSense - React Vite Frontend (Port 5173)" /D "%ROOT_DIR%" cmd /k "npm run dev -- --host 127.0.0.1 --port 5173"
)

echo.
echo ============================================================================
echo   Application URLs:
echo     - Frontend Dashboard : http://127.0.0.1:5173
echo     - Backend API Docs   : http://127.0.0.1:8000/docs
echo     - Backend Health     : http://127.0.0.1:8000/api/v1/health
echo ============================================================================
echo.

endlocal
exit /b 0
