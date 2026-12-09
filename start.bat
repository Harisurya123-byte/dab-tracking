@echo off
REM Windows launcher for Dab Tracking.
cd /d "%~dp0"
if not exist .venv (
  py -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
python dab_tracking.py %*
pause
