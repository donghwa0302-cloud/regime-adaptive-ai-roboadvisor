@echo off
setlocal
pushd "%~dp0" || (
    echo [REGIME AI] Cannot open the project directory.
    if not defined REGIME_AI_NONINTERACTIVE pause
    exit /b 1
)
set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [REGIME AI] Python was not found in .venv\Scripts.
    set "EXIT_CODE=1"
    goto :failed
)
if not defined STREAMLIT_SERVER_PORT set "STREAMLIT_SERVER_PORT=8501"
echo [REGIME AI] Open the local URL printed by Streamlit in Edge.
rem Use the Windows selector loop for stable local socket acceptance.
"%PYTHON%" -B -c "import asyncio, runpy; asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()); runpy.run_module('streamlit', run_name='__main__')" run app.py --server.address 127.0.0.1 --server.headless true
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :failed
popd
exit /b 0

:failed
echo [REGIME AI] Startup failed ^(exit code %EXIT_CODE%^). Review the output above.
popd
if not defined REGIME_AI_NONINTERACTIVE pause
exit /b %EXIT_CODE%
