@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

rem ------------------------------------------------------------
rem  Restart the Grid Maker web server.
rem  Host and port are read from .env through App.config,
rem  exactly as the server itself reads them.
rem
rem  Usage:
rem    restart_web.bat        restart
rem    restart_web.bat stop   stop only
rem
rem  Set NO_PAUSE=1 for unattended runs.
rem ------------------------------------------------------------

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv\Scripts\python.exe not found.
    echo Run this file from the project root.
    set "RC=1"
    goto :done
)

set "HOST=127.0.0.1"
set "PORT=8019"
set "CFG_OK="
for /f "usebackq tokens=1,2 delims=|" %%A in (`.venv\Scripts\python.exe -c "from App.config import setting,positive_int; print(setting('OCR_WEB_HOST','127.0.0.1')+'|'+str(positive_int('OCR_WEB_PORT',8019)))"`) do (
    set "CFG_OK=1"
    set "HOST=%%A"
    set "PORT=%%B"
)
if not defined CFG_OK (
    echo WARNING: could not read OCR_WEB_HOST / OCR_WEB_PORT from .env.
    echo Using %HOST%:%PORT%.
)

rem 0.0.0.0 and :: are bind addresses; check the loopback address.
set "CHECK_HOST=%HOST%"
if "%CHECK_HOST%"=="0.0.0.0" set "CHECK_HOST=127.0.0.1"
if "%CHECK_HOST%"=="::" set "CHECK_HOST=[::1]"

echo Config: %HOST%:%PORT%

if /i "%~1"=="stop" goto :stop_only

call :stop_server
if errorlevel 1 (
    set "RC=1"
    goto :done
)

if not exist "logs" mkdir "logs"
set "LOG=logs\web_server.log"
> "%LOG%" echo [%DATE% %TIME%] restart

rem Change this line to "scripts\grid_server.py" if you prefer that entry point.
set "START_CMD=.venv\Scripts\python.exe -m App --no-reload"
echo Starting: %START_CMD%
start "Grid Maker Web" /min cmd /c "%START_CMD% >> %LOG% 2>&1"

call :wait_ready
if errorlevel 1 (
    set "RC=1"
    goto :failed
)

echo.
echo Server is ready.
echo   URL:  http://%CHECK_HOST%:%PORT%/
echo   Bind: %HOST%:%PORT%
echo   Log:  %LOG%
set "RC=0"
goto :done

:stop_only
call :stop_server
if errorlevel 1 (
    set "RC=1"
    goto :done
)
echo Server stopped.
set "RC=0"
goto :done

rem ------------------------------------------------------------
rem Stop the listener on PORT. Refuse to kill a process that
rem does not look like this project's server.
rem ------------------------------------------------------------
:stop_server
set "FOUND="
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique"`) do (
    set "FOUND=1"
    set "CMDLINE="
    for /f "usebackq delims=" %%C in (`powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter 'ProcessId=%%P').CommandLine"`) do set "CMDLINE=%%C"
    echo "!CMDLINE!" | findstr /I /C:"-m App" /C:"App.web_server" /C:"grid_server.py" >nul
    if errorlevel 1 (
        echo ERROR: PID %%P on port %PORT% is not this project's server.
        echo Command line: !CMDLINE!
        echo Stop it manually if needed.
        exit /b 1
    )
    echo Stopping PID %%P...
    taskkill /PID %%P /T /F >nul 2>&1
)
if not defined FOUND (
    echo No server is listening on port %PORT%.
    exit /b 0
)
for /l %%I in (1,1,10) do (
    netstat -ano -p tcp | findstr /C:":%PORT%" | findstr /C:"LISTENING" >nul || exit /b 0
    ping -n 2 127.0.0.1 >nul
)
echo ERROR: port %PORT% is still busy.
exit /b 1

rem ------------------------------------------------------------
rem Wait until GET /api/status returns 200.
rem ------------------------------------------------------------
:wait_ready
for /l %%I in (1,1,30) do (
    curl.exe -s -o nul -w "%%{http_code}" "http://%CHECK_HOST%:%PORT%/api/status" 2>nul | findstr /C:"200" >nul && exit /b 0
    ping -n 2 127.0.0.1 >nul
)
exit /b 1

:failed
echo.
echo ERROR: server did not become ready on port %PORT%.
if exist "%LOG%" (
    echo Last log lines:
    powershell -NoProfile -Command "Get-Content '%LOG%' -Tail 25 -Encoding UTF8"
)
set "RC=1"
goto :done

:done
if not defined NO_PAUSE (
    echo.
    echo "%cmdcmdline%" | findstr /I /C:"/c" >nul && pause
)
endlocal & exit /b %RC%
