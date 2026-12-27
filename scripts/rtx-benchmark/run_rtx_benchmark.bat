@echo off
setlocal
cd /d "%~dp0"
title CrowdGPT v2 - RTX / GPU Benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_rtx_benchmark.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [NOTE] The benchmark script exited with code %RC%.
    echo See rtx_benchmark_report.txt in this folder for full details.
)
echo Press any key to close...
pause >nul
exit /b %RC%
