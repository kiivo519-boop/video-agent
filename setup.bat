@echo off
chcp 65001 >nul
rem Двойной щелчок: ставит библиотеки для video-agent и проверяет, что всё на месте.
rem PowerShell-скрипты не нужны, политику выполнения менять не надо.
cd /d "%~dp0"
set PY=
py -3 --version >nul 2>&1 && set PY=py -3
if not defined PY python --version >nul 2>&1 && set PY=python
if not defined PY (
  echo Python не найден.
  echo Поставь Python 3.12 с https://www.python.org/downloads/ и отметь галочку "Add python.exe to PATH".
  echo Или открой Терминал и введи: winget install Python.Python.3.12
  pause
  exit /b 1
)
%PY% "%~dp0va.py" doctor --install
pause
