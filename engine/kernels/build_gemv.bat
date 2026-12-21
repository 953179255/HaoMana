@echo off
rem Build the SYCL/ESIMD dense GEMV kernel module for Xe2 (bmg_g21).
rem Output: kernels\prebuilt\haomana_gemv_bmg.bin (native ELF container, loaded
rem by haomana-kernels-l0 as a separate L0 module next to the XMX one).
setlocal
set "HERE=%~dp0"
if not exist "%HERE%prebuilt" mkdir "%HERE%prebuilt"
set "MSVC=%ProgramFiles(x86)%\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.50.35717"
if not defined HAOMANA_SDK (
  for %%D in (C D E F G) do if exist "%%D:\Windows Kits\10\Lib\10.0.26100.0\um\x64" set "HAOMANA_SDK=%%D:\Windows Kits\10"
)
if not defined HAOMANA_SDK set "HAOMANA_SDK=%ProgramFiles(x86)%\Windows Kits\10"
set "SDK=%HAOMANA_SDK%"
set "SDKVER=10.0.26100.0"
set "TMPOBJ=%TEMP%\hm_esimd_gemv.obj"
set "TMPIMG=%TEMP%\hm_esimd_gemv.img"
set "PATH=%ONEAPI_ROOT%\2026.2\bin;%ONEAPI_ROOT%\compiler\latest\bin;%MSVC%\bin\Hostx64\x64;%PATH%"
set "LIB=%MSVC%\lib\x64;%SDK%\Lib\%SDKVER%\um\x64;%SDK%\Lib\%SDKVER%\ucrt\x64;%LIB%"
set "INCLUDE=%MSVC%\include;%SDK%\Include\%SDKVER%\ucrt;%SDK%\Include\%SDKVER%\um;%SDK%\Include\%SDKVER%\shared;%INCLUDE%"
icx-cl -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend "-device bmg_g21" -fno-sycl-rdc -O3 -ffast-math -c "%HERE%src\esimd_gemv.cpp" -Fo:"%TMPOBJ%"
if errorlevel 1 exit /b 1
"%ONEAPI_ROOT%\2026.2\bin\compiler\clang-offload-bundler.exe" --unbundle -type=o -input="%TMPOBJ%" -targets=sycl-spir64_gen_image-unknown-unknown -output="%TMPIMG%"
if errorlevel 1 exit /b 1
python "%HERE%xmx_extract.py" "%TMPIMG%" "%HERE%prebuilt\haomana_gemv_bmg.bin" "%HERE%prebuilt\gemv_ze_info.yaml"
if errorlevel 1 exit /b 1
