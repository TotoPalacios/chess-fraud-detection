@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "src\player_window.py"
) else (
    python "src\player_window.py"
)

if %errorlevel% neq 0 (
    echo.
    echo [!] Lookup window closed with an error.
    pause
)