@echo off
rem Offline-compile the GPU kernels to native Xe2 (bmg_g21 = Arc B570/B580) binaries.
rem Output: kernels\prebuilt\<name>_bmg.bin  (embedded into haomana-kernels-l0 via include_bytes!)
setlocal
set "OCLOC=%ONEAPI_ROOT%\2026.2\bin\ocloc.exe"
set "HERE=%~dp0"
if not exist "%HERE%prebuilt" mkdir "%HERE%prebuilt"
"%OCLOC%" compile -file "%HERE%src\haomana.cl" -device bmg_g21 -output "%HERE%prebuilt\haomana"
if errorlevel 1 exit /b 1
"%OCLOC%" compile -file "%HERE%src\gemv_bf16.cl" -device bmg_g21 -output "%HERE%prebuilt\gemv_bf16"
if errorlevel 1 exit /b 1
dir /b "%HERE%prebuilt"
