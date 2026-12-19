@echo off
rem Starts the .ene viewer (eneview) and opens it in the browser.
rem
rem   eneview.bat                      the remembered workspace; on the very first run, the folders of this project
rem   eneview.bat <folders and files>  adds them to the workspace (a folder or .ene files can be dropped on this file)
rem   eneview.bat --fresh <paths>      only what is given, nothing remembered
rem   eneview.bat --help               every option
rem
rem Stop it with Ctrl+C in this window, or by closing the window.
setlocal
title .ene viewer
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  echo uv was not found on PATH. Install it from https://docs.astral.sh/uv/ and run this file again.
  pause
  exit /b 1
)

set "STATE=%LOCALAPPDATA%\eneview\workspace.json"
if defined ENEVIEW_HOME set "STATE=%ENEVIEW_HOME%\workspace.json"

rem With no arguments and nothing remembered yet, start from the sample and the titles kept in this project.
rem (No parenthesized block here: inside one, %FIRST% would be expanded before the first "set" ran.)
set "FIRST="
set "EMPTY="
if "%~1"=="" if not exist "%STATE%" set "EMPTY=1"
if defined EMPTY if exist "samples" set FIRST=%FIRST% "samples"
if defined EMPTY if exist "private-titles" set FIRST=%FIRST% "private-titles"

uv run python -m eneview %FIRST% %*
if errorlevel 1 (
  echo.
  echo The viewer stopped with an error ^(see above^). If the port is taken, try: eneview.bat --port 8767
  pause
)
endlocal
