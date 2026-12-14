@echo off
pushd "%~dp0"
python -B experiments\01_pilot\pilot.py
if errorlevel 1 pause
popd
