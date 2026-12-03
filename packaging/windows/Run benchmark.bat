@echo off
rem Measures how fast this PC can caption and saves a report in this folder.
cd /d "%~dp0"
echo This takes about three minutes.
echo.
lite.exe bench %*
echo.
pause
