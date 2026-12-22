@echo off
rem Starts AnomalyNet at http://127.0.0.1:8000 (installs what is missing on the first run).
cd /d "%~dp0"
curl -s -o nul http://127.0.0.1:8000/api/meta
if not errorlevel 1 (
  echo AnomalyNet is already running.
  if /i not "%~2"=="quiet" start "" http://127.0.0.1:8000
  exit /b 0
)
if not exist backend\.venv\Scripts\python.exe (
  python -m venv backend\.venv || goto :fail
  backend\.venv\Scripts\python -m pip install -r backend\requirements.txt || goto :fail
)
if not exist frontend\node_modules (
  pushd frontend
  call npm install || goto :fail
  popd
)
if not exist frontend\dist\index.html (
  pushd frontend
  call npm run build || goto :fail
  popd
)
cd backend
if /i "%~1"=="background" goto :background
echo Keep this window open while you use AnomalyNet. The first start takes up to three minutes.
start "" http://127.0.0.1:8000
.venv\Scripts\python -m uvicorn anomalynet.api:app --port 8000
if errorlevel 1 goto :fail
exit /b 0
:background
if not exist data mkdir data
powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath '.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','anomalynet.api:app','--port','8000','--no-access-log' -RedirectStandardError 'data\server.log' -RedirectStandardOutput 'data\server.out.log'" || goto :fail
echo AnomalyNet is starting in the background. You can close this window. Use stop.bat to end it.
if /i not "%~2"=="quiet" start "" http://127.0.0.1:8000/#live
exit /b 0
:fail
echo AnomalyNet could not start. See the message above.
pause
exit /b 1
