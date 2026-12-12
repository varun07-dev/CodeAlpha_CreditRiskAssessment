@echo off
setlocal
cd /d "%~dp0"

title CREDITWISE - Credit Risk Assessment Tool

echo ============================================================
echo   CREDITWISE - Credit Risk Assessment Tool
echo ============================================================
echo Project directory: %CD%
echo.

set "VENV_PYTHON=%~dp0venv\Scripts\python.exe"
set "APP_ENTRY=%~dp0app.py"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment Python executable not found:
    echo         "%VENV_PYTHON%"
    echo.
    echo Please create or restore the project virtual environment in "venv\"
    echo before launching CREDITWISE.
    echo.
    pause
    exit /b 1
)

if not exist "%APP_ENTRY%" (
    echo [ERROR] Application entry point not found:
    echo         "%APP_ENTRY%"
    echo.
    echo Please make sure "app.py" exists in the project root directory.
    echo.
    pause
    exit /b 1
)

echo Starting CREDITWISE with the project virtual environment...
echo Streamlit will open the application in your default browser.
echo Keep this window open while using the app. Press Ctrl+C to stop.
echo.

"%VENV_PYTHON%" -m streamlit run "%APP_ENTRY%"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] CREDITWISE exited with error code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

echo.
echo CREDITWISE has stopped.
pause
exit /b 0
