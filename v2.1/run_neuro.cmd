@echo off
cd /d "%~dp0"
chcp 65001 >nul
echo FlyGym + FlyWire / Qwen3 14B
echo Example: 0.5초 앞으로 걷고 0.5초 왼쪽으로 돌아. 0.5초 오른쪽으로 돌고 0.5초 멈춰.
".venv\Scripts\python.exe" -X utf8 -u "run_neuro.py" --viewer --open
pause
