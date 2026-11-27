@echo off
rem  EchoEye - one-click acceptance suite
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [EchoEye] .venv missing - creating it with Python 3.11 ...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo [EchoEye] ERROR: "py -3.11" not available. Install Python 3.11 first:  py install 3.11
        exit /b 1
    )
    echo [EchoEye] installing requirements ...
    ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt
)
.venv\Scripts\python.exe -m pytest tests/ -v %*
