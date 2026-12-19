@echo off
cd /d "%~dp0"

where git >nul 2>&1
if errorlevel 1 (
    echo [WARN] Git not found in PATH. Skipping auto-update.
    goto CHECK_ENV
)

if not exist ".git" (
    echo [WARN] Not a Git repository. Skipping auto-update.
    goto CHECK_ENV
)

set "OLD_HEAD="
for /f %%i in ('git rev-parse HEAD 2^>nul') do set "OLD_HEAD=%%i"

echo [INFO] Checking for updates from GitHub...
git pull --ff-only origin main
if errorlevel 1 (
    echo [WARN] Git update failed - offline or local conflict. Continuing...
    echo.
    goto CHECK_ENV
)

set "NEW_HEAD="
for /f %%i in ('git rev-parse HEAD 2^>nul') do set "NEW_HEAD=%%i"

if defined OLD_HEAD if defined NEW_HEAD if not "%OLD_HEAD%"=="%NEW_HEAD%" (
    echo [INFO] Updated from %OLD_HEAD:~0,7% to %NEW_HEAD:~0,7%.
    git diff --name-only "%OLD_HEAD%" "%NEW_HEAD%" | findstr /i /c:"requirements.txt" >nul
    if not errorlevel 1 (
        if exist ".venv\Scripts\python.exe" (
            ".venv\Scripts\python.exe" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)" >nul 2>&1
            if not errorlevel 1 (
                echo [INFO] requirements.txt changed. Updating packages...
                ".venv\Scripts\python.exe" -m pip install -r requirements.txt
            )
        )
    )
)

:CHECK_ENV
if not exist ".venv\Scripts\python.exe" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python not found in PATH. Please install Python 3.10-3.12 first.
        pause
        exit /b 1
    )
    echo [INFO] .venv not found. Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)" >nul 2>&1
if errorlevel 1 goto SETUP_TORCH

".venv\Scripts\python.exe" -c "import importlib.util, sys; mods=('PySide6','ultralytics','cv2','numpy','psutil','pynvml','winotify'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)" >nul 2>&1
if errorlevel 1 goto INSTALL_REQS

goto RUN_APP

:SETUP_TORCH
echo.
echo [INFO] PyTorch is not installed in .venv. Select your hardware:
echo   [1] RTX 50 series - sm_120 (Nightly CUDA 12.8)
echo   [2] GTX 16xx / RTX 10-40 series (Stable CUDA 12.6)
echo   [3] CPU only
echo   [4] Cancel
echo.
choice /c 1234 /n /m "Select option [1-4]: "
if errorlevel 4 exit /b 0
if errorlevel 3 goto INSTALL_REQS
if errorlevel 2 goto INSTALL_CU126
if errorlevel 1 goto INSTALL_CU128

:INSTALL_CU128
echo [INFO] Installing PyTorch Nightly cu128...
".venv\Scripts\python.exe" -m pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
if errorlevel 1 (
    echo [ERROR] PyTorch cu128 install failed.
    pause
    exit /b 1
)
goto INSTALL_REQS

:INSTALL_CU126
echo [INFO] Installing PyTorch Stable cu126...
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 (
    echo [ERROR] PyTorch cu126 install failed.
    pause
    exit /b 1
)
goto INSTALL_REQS

:INSTALL_REQS
echo [INFO] Installing packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install packages from requirements.txt.
    pause
    exit /b 1
)

:RUN_APP
call ".venv\Scripts\activate.bat"
python app.py

if errorlevel 1 (
    echo.
    echo [ERROR] App exited with error. Check logs\app.log for details.
    pause
)