@echo off
cd /d "%~dp0"
title OrderWeave
uv run python -m api.start_demo
if errorlevel 1 pause
