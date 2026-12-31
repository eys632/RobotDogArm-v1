@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" "launch_interactive_viewer.py"
if errorlevel 1 pause