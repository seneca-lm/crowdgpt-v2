@echo off
setlocal
cd /d "%~dp0"
title CrowdGPT v2 - RTX / GPU Benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_rtx_benchmark.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [HINWEIS] Das Benchmark-Skript wurde mit Code %RC% beendet.
    echo Details findest du in rtx_benchmark_report.txt im selben Ordner.
)
echo Druecke eine beliebige Taste zum Schliessen...
pause >nul
exit /b %RC%
