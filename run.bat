@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe forge.py
) else (
  python forge.py
)
if errorlevel 1 pause
