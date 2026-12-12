@echo off
cd /d "%~dp0"
runtime\python.exe -B -X utf8 -m unittest -v test_forge test_mcp test_research
if errorlevel 1 echo Diagnostics failed. Check the errors above.
pause
