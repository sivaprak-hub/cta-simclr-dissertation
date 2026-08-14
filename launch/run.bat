@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo.
echo  ============================================================
echo   CTA-SimCLR  --  Calcium Transient Analyzer
echo  ============================================================
echo.

REM ---------------------------------------------------------------
REM 1. Make sure Python is available
REM ---------------------------------------------------------------
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo  ERROR: Python not found on PATH.
    echo.
    echo  Install Python 3.10, 3.11, or 3.12 from:
    echo    https://www.python.org/downloads/
    echo.
    echo  During installation, tick "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PY_VER=%%v
echo  Python found: %PY_VER%
echo.

REM ---------------------------------------------------------------
REM 2. Create virtual environment (only on first run)
REM ---------------------------------------------------------------
if not exist "venv\Scripts\activate.bat" (
    echo  Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo.
        echo  ERROR: Could not create the virtual environment.
        echo  Make sure the "venv" module is available (it ships with Python 3.3+).
        pause
        exit /b 1
    )
    echo  Done.
    echo.
)

REM ---------------------------------------------------------------
REM 3. Activate the virtual environment
REM ---------------------------------------------------------------
call venv\Scripts\activate.bat

REM ---------------------------------------------------------------
REM 4. Install / update dependencies
REM    requirements.txt lives two levels up at the repo root.
REM    PyTorch is installed as CPU-only to keep the download small.
REM    If you have a CUDA GPU, see HOW_TO_RUN.md.
REM ---------------------------------------------------------------
echo  Checking dependencies (this only downloads on first run)...
echo.

python -m pip install --quiet --upgrade pip

REM Install everything except torch first (avoids the 2 GB PyPI default wheel)
python -m pip install --quiet ^
    numpy ^
    pandas ^
    scipy ^
    scikit-image ^
    scikit-learn ^
    tifffile ^
    hdbscan ^
    networkx ^
    python-louvain ^
    napari ^
    qtpy ^
    PyQt5 ^
    matplotlib

REM CPU-only torch (much smaller than the default PyPI wheel)
python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

echo  Dependencies OK.
echo.

REM ---------------------------------------------------------------
REM 5. Launch the app
REM ---------------------------------------------------------------
echo  Starting CTA-SimCLR...
echo.

python launch.py

if %errorlevel% neq 0 (
    echo.
    echo  ============================================================
    echo   Something went wrong. Read the error above.
    echo   See HOW_TO_RUN.md for common fixes.
    echo  ============================================================
    echo.
    pause
)

endlocal
