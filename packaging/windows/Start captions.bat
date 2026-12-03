@echo off
rem Starts LITE Captions. Anything you add after the file name is passed on.
cd /d "%~dp0"
lite.exe run %*
echo.
pause
