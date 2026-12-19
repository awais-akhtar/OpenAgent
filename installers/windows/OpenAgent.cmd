@echo off
setlocal
set "OPENAGENT_INSTALL=%LOCALAPPDATA%\OpenAgent"
set "OPENAGENT_DESKTOP=%OPENAGENT_INSTALL%\.venv\Scripts\openagent-desktop.exe"
set "OPENAGENT_DATA=%OPENAGENT_INSTALL%\data"
rem Prefer the checked-out source when it is present. This keeps the desktop
rem launcher aligned with the current application instead of an older wheel.
for %%I in ("%~dp0..\..") do set "OPENAGENT_CHECKOUT=%%~fI"
if exist "%OPENAGENT_CHECKOUT%\openagent\desktop.py" if exist "%OPENAGENT_CHECKOUT%\.venv\Scripts\python.exe" (
  set "OPENAGENT_RUNTIME_DIR=%OPENAGENT_CHECKOUT%\.runtime-desktop"
  "%OPENAGENT_CHECKOUT%\.venv\Scripts\python.exe" -m openagent.desktop --data-dir "%OPENAGENT_CHECKOUT%\data" %*
  exit /b
)

if exist "%OPENAGENT_DESKTOP%" (
  "%OPENAGENT_DESKTOP%" --data-dir "%OPENAGENT_DATA%" %*
  exit /b
)

python -m openagent.desktop --data-dir "%OPENAGENT_DATA%" %*
