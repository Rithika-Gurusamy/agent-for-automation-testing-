@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"

REM Optional: set a specific spreadsheet filename here to override BATCH_FILE in main.py
REM Example: set "SPREADSHEET_FILE=other-tests.ods"
REM Leave empty to use whatever filename is set in main.py (BATCH_FILE).
set "SPREADSHEET_FILE="

REM If a spreadsheet file is dragged onto this .bat file, use it
if not "%~1"=="" set "SPREADSHEET_FILE=%~1"

REM Activate a local virtual environment if one exists
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

REM Locate Python without Docker
set "PYTHON_CMD="
where python >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_CMD=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_CMD=py -3"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python was not found in PATH. Please install Python 3.10+ and try again.
    echo.
    pause
    exit /b 1
)

if not exist "main.py" (
    echo [ERROR] main.py was not found in "%~dp0".
    echo.
    pause
    exit /b 1
)

echo ============================================================
echo   Autonomous AI Browser Agent - Local Launcher
echo   Directory: %CD%
if "%SPREADSHEET_FILE%"=="" (
    echo   Target: BATCH_FILE configured in main.py
) else (
    echo   Target: %SPREADSHEET_FILE%
)
echo ============================================================
echo.

if "%SPREADSHEET_FILE%"=="" (
    %PYTHON_CMD% main.py
) else (
    %PYTHON_CMD% main.py --batch "%SPREADSHEET_FILE%"
)
set "EXIT_CODE=%errorlevel%"

echo.
echo ============================================================
echo   Execution finished with exit code: %EXIT_CODE%
echo ============================================================
echo.
pause
exit /b %EXIT_CODE%
