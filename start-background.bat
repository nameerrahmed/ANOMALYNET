@echo off
rem Starts AnomalyNet without a window. An adapter that was being watched is watched again.
rem "start-background.bat quiet" does not open the browser.
call "%~dp0start.bat" background %1
