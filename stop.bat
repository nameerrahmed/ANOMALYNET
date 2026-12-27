@echo off
rem Ends AnomalyNet, whether it was started with or without a window. Touches no other program.
powershell -NoProfile -Command "$p = @(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*uvicorn*anomalynet.api:app*' }); if ($p) { $p | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; 'AnomalyNet was stopped.' } else { 'AnomalyNet is not running.' }"
