@echo off
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH=%~dp0..\..\OG-CAD"
set "RECON_CONFIG=%~dp0..\console\config.json"
set "PATH=D:\Anaconda\envs\2d-sugar\Library\bin;D:\Anaconda\envs\2d-sugar\bin;D:\Anaconda\Library\bin;%PATH%"
"D:\Anaconda\python.exe" console.py
pause
