@echo off
rem Installs OneEighty Motion Blur for Premiere Pro / After Effects (all users).
rem Copies OneEighty.aex, its RIFE model (rife-v4.6, for Quality High) and, when
rem this package has it, NVIDIA's TensorRT runtime (tensorrt-rtx: see the
rem notice inside that folder) into Adobe's shared plug-in folder. Needs
rem administrator rights (asks for them).
setlocal

net session >nul 2>&1
if errorlevel 1 (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "SRC=%~dp0OneEighty.aex"
set "DEST=%ProgramFiles%\Adobe\Common\Plug-ins\7.0\MediaCore\OneEighty"

if not exist "%SRC%" (
    echo OneEighty.aex was not found next to this script.
    goto :fail
)

for %%P in ("Adobe Premiere Pro.exe" "AfterFX.exe" "Adobe Media Encoder.exe") do (
    tasklist /fi "imagename eq %%~P" 2>nul | find /i "%%~P" >nul && (
        echo Please close %%~P first, then run this installer again.
        goto :fail
    )
)

rem A developer setup links this folder to a build directory: don't touch it.
fsutil reparsepoint query "%DEST%" >nul 2>&1 && (
    echo "%DEST%" is a link to a development build. Remove it first if you want the release version.
    goto :fail
)

if not exist "%DEST%" mkdir "%DEST%" || goto :fail
copy /y "%SRC%" "%DEST%\OneEighty.aex" >nul || goto :fail
if exist "%~dp0rife-v4.6\flownet.bin" (
    if not exist "%DEST%\rife-v4.6" mkdir "%DEST%\rife-v4.6" || goto :fail
    copy /y "%~dp0rife-v4.6\flownet.*" "%DEST%\rife-v4.6\" >nul || goto :fail
)
rem an earlier version's TensorRT files go first (another runtime version, or this package has none)
if exist "%DEST%\tensorrt-rtx" rmdir /s /q "%DEST%\tensorrt-rtx"
if exist "%~dp0tensorrt-rtx\tensorrt_rtx_1_7.dll" (
    mkdir "%DEST%\tensorrt-rtx" || goto :fail
    copy /y "%~dp0tensorrt-rtx\*" "%DEST%\tensorrt-rtx\" >nul || goto :fail
)

echo.
echo OneEighty Motion Blur installed to:
echo   %DEST%
echo.
echo Start Premiere Pro and find it under Effects ^> Video Effects ^> OneEighty.
echo.
pause
exit /b 0

:fail
echo.
echo Installation did not complete.
pause
exit /b 1
