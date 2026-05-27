@echo off
title HeartGuard Pro - Starting System
color 0A

echo.
echo ================================================
echo    🫀 HeartGuard Pro - Complete System
echo ================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    echo Please install Python 3.7+ and try again
    pause
    exit /b 1
)

REM Check if required files exist
if not exist "login.html" (
    echo ❌ login.html not found
    pause
    exit /b 1
)

if not exist "main_advanced.py" (
    echo ❌ main_advanced.py not found
    pause
    exit /b 1
)

if not exist "serve_login.py" (
    echo ❌ serve_login.py not found
    pause
    exit /b 1
)

echo ✅ All required files found
echo.

REM Install required packages if needed
echo 📦 Checking dependencies...
pip install streamlit plotly pandas numpy scikit-learn joblib pillow seaborn matplotlib >nul 2>&1

echo 🚀 Starting HeartGuard Pro...
echo.

REM Start the complete system
python start_heartguard_complete.py

pause