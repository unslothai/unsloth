@echo off
rem The unsloth command of the version named in app\current.txt. Unsloth.exe opens the window.
setlocal
set "BUILD="
set "PYTHONPATH="
set "PYTHONHOME="
set /p BUILD=<"%~dp0app\current.txt"
if not defined BUILD exit /b 1
"%~dp0app\%BUILD%\python\python.exe" -P -s -B -m unsloth_cli %*
exit /b %ERRORLEVEL%
