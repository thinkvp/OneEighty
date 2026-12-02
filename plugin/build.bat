@echo off
rem Builds build\OneEighty.aex (x64 Release) plus the offline test tools, with
rem the VS 2022 Build Tools and the CUDA toolkit.
rem One-time setup: ..\deps\setup_opencv.bat (OpenCV, ncnn) and ..\deps\setup_rife.bat (model).
setlocal
cd /d "%~dp0"
set "PATH=%PATH%;C:\Program Files (x86)\Microsoft Visual Studio\Installer"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

rem Adobe After Effects SDK (not in git, Adobe licence): sdk\ae
set "SDK=%~dp0..\sdk\ae\Examples"
set "CV=%~dp0..\deps\vcpkg\installed\x64-windows-static-md"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "OUT=%~dp0build"
set "OBJ=%~dp0build\obj"
if not exist "%OBJ%" mkdir "%OBJ%"

set CFLAGS=/nologo /c /O2 /EHsc /MD /W3 /WX /std:c++17 /DMSWindows /DWIN32 /D_WINDOWS /DNOMINMAX /I "%CV%\include\opencv4"
set AEINC=/I "%SDK%\Headers" /I "%SDK%\Headers\SP" /I "%SDK%\Util" /I "%SDK%\Resources"
rem Premiere SDK headers, for PremiereGpu.cpp only (they clash with the AE SDK headers; they define NOMINMAX themselves)
set PRINC=/I "%~dp0..\sdk\premiere\Examples\Headers"
set CVLIBS="%CV%\lib\opencv_video4.lib" "%CV%\lib\opencv_imgproc4.lib" "%CV%\lib\opencv_core4.lib" "%CV%\lib\zs.lib"
set CUDALIBS="%CUDA_PATH%\lib\x64\cudart_static.lib" "%CUDA_PATH%\lib\x64\cuda.lib"
rem ncnn with Vulkan (loads the driver's vulkan-1.dll at runtime) + glslang for its shaders
set NCNNINC=/I "%CV%\include\ncnn"
set NCNNLIBS="%CV%\lib\ncnn.lib" "%CV%\lib\glslang.lib" "%CV%\lib\SPIRV.lib" "%CV%\lib\MachineIndependent.lib" ^
   "%CV%\lib\GenericCodeGen.lib" "%CV%\lib\OSDependent.lib" "%CV%\lib\glslang-default-resource-limits.lib"

rem EXPERIMENT, offline tool only: RIFE through NVIDIA TensorRT for RTX (rife\RifeTrt.cpp), built in
rem when its SDK is unpacked under ..\deps\tensorrt-rtx. The plugin itself never links it.
set "TRT=%~dp0..\deps\tensorrt-rtx\TensorRT-RTX-1.7.1.116"
set TRTDEF=
set TRTOBJ=
set TRTLIBS=
set TRTDELAY=
if exist "%TRT%\include\NvInfer.h" (
    set TRTDEF=/DOE_TRT
    set TRTOBJ="%OBJ%\RifeTrt.obj"
    set TRTLIBS="%TRT%\lib\tensorrt_rtx_1_7.lib" "%TRT%\lib\tensorrt_onnxparser_rtx_1_7.lib"
    rem (the plugin loads TensorRT's DLLs itself, from its tensorrt-rtx folder, and works without them)
    set TRTDELAY=/DELAYLOAD:tensorrt_rtx_1_7.dll /DELAYLOAD:tensorrt_onnxparser_rtx_1_7.dll delayimp.lib
)

echo [1/5] PiPL resource
cl /nologo /I "%SDK%\Headers" /EP OneEightyPiPL.r > "%OBJ%\OneEightyPiPL.rr" || exit /b 1
"%SDK%\Resources\PiPLtool.exe" "%OBJ%\OneEightyPiPL.rr" "%OBJ%\OneEightyPiPL.rrc" || exit /b 1
cl /nologo /D "MSWindows" /EP "%OBJ%\OneEightyPiPL.rrc" > "%OBJ%\OneEightyPiPL.rc" || exit /b 1
rc /nologo /fo "%OBJ%\OneEightyPiPL.res" "%OBJ%\OneEightyPiPL.rc" || exit /b 1

echo [2/5] Compile C++
cl %CFLAGS% %TRTDEF% %AEINC% /Fo"%OBJ%\\" OneEighty.cpp MotionBlur.cpp Log.cpp Platform_win.cpp UpdateCheck.cpp tools\oe_offline.cpp tools\oe_gpu_offline.cpp tools\oe_update_test.cpp || exit /b 1
cl %CFLAGS% %NCNNINC% /Fo"%OBJ%\\" rife\RifeFlow.cpp rife\RifeShutter.cpp || exit /b 1
if defined TRTDEF (
    cl %CFLAGS% /wd4996 /I "%TRT%\include" /I "%CUDA_PATH%\include" /Fo"%OBJ%\\" rife\RifeTrt.cpp || exit /b 1
)
cl %CFLAGS% %PRINC% /Fo"%OBJ%\\" PremiereGpu.cpp || exit /b 1

echo [3/5] Compile CUDA
rem Per-thread default stream: in Premiere's CUDA context our work must not queue behind (or hold up)
rem Premiere's own streams, as the legacy default stream would.
"%CUDA_PATH%\bin\nvcc.exe" -c -O3 -std=c++17 --default-stream per-thread -Xcompiler "/MD /EHsc /W3" ^
   -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 ^
   -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 ^
   -o "%OBJ%\GpuMotionBlur.obj" gpu\GpuMotionBlur.cu || exit /b 1

echo [4/5] Link offline test tools
link /nologo /OUT:"%OUT%\oe_offline.exe" "%OBJ%\oe_offline.obj" "%OBJ%\MotionBlur.obj" %CVLIBS% || exit /b 1
link /nologo /OUT:"%OUT%\oe_update_test.exe" "%OBJ%\oe_update_test.obj" "%OBJ%\UpdateCheck.obj" "%OBJ%\Log.obj" "%OBJ%\Platform_win.obj" || exit /b 1
link /nologo /OUT:"%OUT%\oe_gpu_offline.exe" "%OBJ%\oe_gpu_offline.obj" "%OBJ%\GpuMotionBlur.obj" "%OBJ%\MotionBlur.obj" ^
   "%OBJ%\RifeFlow.obj" "%OBJ%\RifeShutter.obj" %TRTOBJ% %CVLIBS% %CUDALIBS% %NCNNLIBS% %TRTLIBS% %TRTDELAY% || exit /b 1

rem RIFE model for Quality High, next to the plugin
if exist "%~dp0..\deps\rife\rife-v4.6\flownet.bin" (
    if not exist "%OUT%\rife-v4.6" mkdir "%OUT%\rife-v4.6"
    copy /y "%~dp0..\deps\rife\rife-v4.6\flownet.*" "%OUT%\rife-v4.6\" >nul || exit /b 1
) else (
    echo WARNING: ..\deps\setup_rife.bat not run: Quality High will render as Normal
)

echo [5/5] Link plugin
rem CUDA 13's cuda.lib/cudart_static load the NVIDIA driver at runtime (no nvcuda.dll import),
rem so the plugin still loads, CPU-only, on machines without NVIDIA.
link /nologo /DLL /OUT:"%OUT%\OneEighty.aex" /IMPLIB:"%OBJ%\OneEighty.lib" ^
   "%OBJ%\OneEighty.obj" "%OBJ%\MotionBlur.obj" "%OBJ%\Log.obj" "%OBJ%\Platform_win.obj" "%OBJ%\UpdateCheck.obj" "%OBJ%\GpuMotionBlur.obj" "%OBJ%\PremiereGpu.obj" ^
   "%OBJ%\RifeFlow.obj" "%OBJ%\RifeShutter.obj" "%OBJ%\OneEightyPiPL.res" %TRTOBJ% %CVLIBS% %CUDALIBS% %NCNNLIBS% ^
   %TRTLIBS% %TRTDELAY% kernel32.lib user32.lib shell32.lib winhttp.lib || exit /b 1

rem TensorRT for RTX ("High engine" in Advanced): next to the plugin go NVIDIA's runtime DLL and the RIFE
rem engine, prebuilt here with NVIDIA's tool from the reworked model (..\deps\make_rife_trt_models.py), so
rem neither the model nor TensorRT's ONNX parser DLL has to ship. An engine belongs to one TensorRT
rem version: delete it when the SDK changes (the conversion script deletes it when it writes a new model).
set "TRTMODELS=%~dp0..\deps\tensorrt-rtx\models"
if defined TRTDEF (
    if not exist "%OUT%\tensorrt-rtx" mkdir "%OUT%\tensorrt-rtx"
    xcopy /D /Y /Q "%TRT%\bin\tensorrt_rtx_1_7.dll" "%OUT%\tensorrt-rtx\" >nul || exit /b 1
    if exist "%OUT%\tensorrt-rtx\tensorrt_onnxparser_rtx_1_7.dll" del "%OUT%\tensorrt-rtx\tensorrt_onnxparser_rtx_1_7.dll"
    if exist "%OUT%\tensorrt-rtx\rife46_fields_fp16.onnx" del "%OUT%\tensorrt-rtx\rife46_fields_fp16.onnx"
    if exist "%TRTMODELS%\rife46_fields_fp16.onnx" (
        if not exist "%TRTMODELS%\rife46_fields_fp16.engine" (
            echo Building the TensorRT engine for RIFE
            "%TRT%\bin\tensorrt_rtx.exe" --onnx="%TRTMODELS%\rife46_fields_fp16.onnx" --saveEngine="%TRTMODELS%\rife46_fields_fp16.engine" --minShapes=frames:1x6x32x32 --optShapes=frames:1x6x1080x1920 --maxShapes=frames:1x6x2560x2560 --skipInference > "%OBJ%\trt_engine.log" 2>&1 || exit /b 1
        )
        xcopy /D /Y /Q "%TRTMODELS%\rife46_fields_fp16.engine" "%OUT%\tensorrt-rtx\" >nul || exit /b 1
        rem what a release has to carry with NVIDIA's runtime: our notice of its licence, NVIDIA's open-source notices
        copy /y "%~dp0..\release\NVIDIA-TensorRT-RTX-NOTICE.txt" "%OUT%\tensorrt-rtx\" >nul || exit /b 1
        copy /y "%TRT%\doc\Acknowledgements.txt" "%OUT%\tensorrt-rtx\NVIDIA-TensorRT-RTX-Acknowledgements.txt" >nul || exit /b 1
    ) else (
        echo WARNING: no reworked RIFE model in ..\deps\tensorrt-rtx\models: "High engine" TensorRT will use the standard engine
    )
)

echo BUILD OK: %OUT%\OneEighty.aex
