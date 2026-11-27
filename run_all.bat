@echo off
rem  EchoEye - full pipeline: venv -> S4 parent -> S5 ladder -> 292 tests -> S6..S9 demos -> E06 rotor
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
if not exist "data\processed\iq.h5" (
    echo [EchoEye] generating the S4 parent record iq.h5 - about 330 MB, deterministic ...
    ".venv\Scripts\python.exe" src\echoeye\channel\synthesis.py const_v
)
if not exist "data\processed\iq_L2.h5" (
    echo [EchoEye] running the S5 realism ladder iq_L1/L2/L3.h5 ...
    ".venv\Scripts\python.exe" src\echoeye\realism\pipeline.py
)
echo [EchoEye] acceptance suite - 292 tests ...
.venv\Scripts\python.exe -m pytest tests/ -v
if errorlevel 1 exit /b 1
echo [EchoEye] S6 demo tour ...
.venv\Scripts\python.exe tools\demo_s6_dsp.py
echo [EchoEye] S7 demo - Range-Doppler map ...
.venv\Scripts\python.exe tools\demo_s7_range_doppler.py
echo [EchoEye] S8 demo - CFAR Monte-Carlo ...
.venv\Scripts\python.exe tools\demo_s8_cfar.py
echo [EchoEye] S9 demo - Micro-Doppler / rotor ablation ...
.venv\Scripts\python.exe tools\demo_s9_microdoppler.py
set E06_ARGS=--skip-main
if not exist "data\processed\rotor\iq_rotor.h5" set E06_ARGS=
if not exist "data\processed\rotor\iq_L2.h5" set E06_ARGS=
if "%E06_ARGS%"=="--skip-main" (
    echo [EchoEye] E06 Phase 2 - reusing the physical rotor record ...
) else (
    echo [EchoEye] E06 Phase 2 - building physical rotor record + S5 ladder ...
)
.venv\Scripts\python.exe tools\run_e06_rotor.py --config experiments\E06\config.yaml %E06_ARGS%
