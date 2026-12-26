@echo off
setlocal
cd /d "%~dp0"
echo Starting THERMA Global Heat-Mortality Early-Warning Platform at http://127.0.0.1:8772/
start "" "http://127.0.0.1:8772/"
python scripts\05_serve.py --port 8772
endlocal
