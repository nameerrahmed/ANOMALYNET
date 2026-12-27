@echo off
rem Builds the desktop app: dist\AnomalyNet\AnomalyNet.exe. Close AnomalyNet first.
cd /d "%~dp0"
if not exist backend\.venv\Scripts\python.exe python -m venv backend\.venv || goto :fail
backend\.venv\Scripts\python -m pip install -q -r backend\requirements-desktop.txt || goto :fail
pushd frontend
if not exist node_modules call npm install || goto :fail
call npm run build || goto :fail
popd
backend\.venv\Scripts\python -m PyInstaller --noconfirm --distpath dist --workpath backend\build backend\desktop.spec || goto :fail
echo.
echo Done: %~dp0dist\AnomalyNet\AnomalyNet.exe
if /i not "%~1"=="quiet" pause
exit /b 0
:fail
echo The desktop app could not be built. See the message above.
if /i not "%~1"=="quiet" pause
exit /b 1
