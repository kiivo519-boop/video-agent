@echo off
rem Run the tool from any folder: va.bat hits, va.bat look 3.74 ...
py -3 --version >nul 2>&1 && (py -3 "%~dp0va.py" %* & exit /b)
python "%~dp0va.py" %*
