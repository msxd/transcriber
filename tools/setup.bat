@echo off
setlocal DisableDelayedExpansion
if not defined VIDEO_TRANSCRIBER_PYTHON set "VIDEO_TRANSCRIBER_PYTHON=python.exe"
set "mapped="
set "scripts=%~dp0"
if "%scripts:~0,2%"=="\\" (
    pushd "%~dp0.." || exit /b 1
    set "mapped=yes"
)
"%VIDEO_TRANSCRIBER_PYTHON%" -B -X utf8 -u "%~dp0windows_setup.py" %*
set "rc=%errorlevel%"
if defined mapped popd
if "%rc%"=="9009" echo Install 64-bit Python 3.10+ or set VIDEO_TRANSCRIBER_PYTHON to python.exe.
exit /b %rc%
