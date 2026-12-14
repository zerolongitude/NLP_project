@echo off
pushd "%~dp0"
python -B pilot.py
if errorlevel 1 pause
popd
