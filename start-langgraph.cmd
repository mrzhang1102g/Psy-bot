@echo off
setlocal

chcp 65001>nul

set PORT=%1
if "%PORT%"=="" set PORT=2024

set MODE=%2
if "%MODE%"=="" set MODE=local

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

if not "%NODE_BINARY%"=="" (
  for %%I in ("%NODE_BINARY%") do set NODEJS_DIR=%%~dpI
)
if "%NODEJS_DIR%"=="" if exist "D:\DevelopSoftware\Nodejs\node.exe" set NODEJS_DIR=D:\DevelopSoftware\Nodejs
if not "%NODEJS_DIR%"=="" set PATH=%NODEJS_DIR%;%PATH%

if /I "%MODE%"=="tunnel" (
  langgraph dev --port %PORT% --tunnel
) else (
  langgraph dev --port %PORT% --no-browser
)
