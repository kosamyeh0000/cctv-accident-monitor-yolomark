@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] .venv not found. Please create venv and install dependencies first.
    pause
    exit /b 1
)

where git >nul 2>&1
if errorlevel 1 (
    echo [WARN] Git not found in PATH. Skipping auto-update.
    goto RUN_APP
)

if not exist ".git" (
    echo [WARN] Not a Git repository. Skipping auto-update.
    goto RUN_APP
)

set "OLD_HEAD="
for /f %%i in ('git rev-parse HEAD 2^>nul') do set "OLD_HEAD=%%i"

echo [INFO] Checking for updates from GitHub...
git pull --ff-only origin main
if errorlevel 1 (
    echo [WARN] Git update failed - offline or local conflict. Starting current version...
    echo.
    goto RUN_APP
)

set "NEW_HEAD="
for /f %%i in ('git rev-parse HEAD 2^>nul') do set "NEW_HEAD=%%i"

if defined OLD_HEAD if defined NEW_HEAD if not "%OLD_HEAD%"=="%NEW_HEAD%" (
    echo [INFO] Updated from %OLD_HEAD:~0,7% to %NEW_HEAD:~0,7%.
    git diff --name-only "%OLD_HEAD%" "%NEW_HEAD%" | findstr /i /c:"requirements.txt" >nul
    if not errorlevel 1 (
        echo [INFO] requirements.txt changed. Updating packages...
        ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    )
)

:RUN_APP
call ".venv\Scripts\activate.bat"
python app.py

if errorlevel 1 (
    echo.
    echo [ERROR] App exited with error. Check logs\app.log for details.
    pause
)