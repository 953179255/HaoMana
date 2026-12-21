@echo off
rem Build the HaoMana SYCL/ESIMD kernel DLL for Xe2 (bmg_g21) with icx-cl.
rem Output: kernels\prebuilt\haomana_kernels.dll (plus .lib/.pdb next to it).
rem Sets the MSVC/SDK/oneAPI environment explicitly (vcvarsall/reg.exe is blocked here).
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
set "ONEAPI=%ONEAPI_ROOT%"
if not defined ONEAPI set "ONEAPI=%ProgramFiles(x86)%\Intel\oneAPI"
if not defined HAOMANA_L0_INC (
  for %%D in (C D E F G) do if exist "%%D:\LevelZeroSDK\1.36.0\include\level_zero\ze_api.h" set "HAOMANA_L0_INC=%%D:\LevelZeroSDK\1.36.0\include"
)
if not defined HAOMANA_L0_INC set "HAOMANA_L0_INC=%ProgramFiles%\LevelZeroSDK\1.36.0\include"
set "L0INC=%HAOMANA_L0_INC%"
set "PATH=%ONEAPI%\2026.2\bin;%ONEAPI%\compiler\latest\bin;%MSVC%\bin\Hostx64\x64;%PATH%"
set "LIB=%MSVC%\lib\x64;%SDK%\Lib\%SDKVER%\um\x64;%SDK%\Lib\%SDKVER%\ucrt\x64;%ONEAPI%\2026.2\lib;%LIB%"
set "INCLUDE=%MSVC%\include;%SDK%\Include\%SDKVER%\ucrt;%SDK%\Include\%SDKVER%\um;%SDK%\Include\%SDKVER%\shared;%L0INC%;%INCLUDE%"
icx-cl /nologo /TP /LD -DHM_SYCL_BUILD=1 -DNOMINMAX -DWIN32_LEAN_AND_MEAN ^
  -fsycl -fsycl-targets=spir64_gen -fno-sycl-rdc -fsycl-device-code-split=per_kernel ^
  -Xs "-device bmg_g21" ^
  -O3 -ffast-math /Qstd=c++17 /EHsc /Qftz -MD ^
  -I"%HERE%sycl" ^
  "%HERE%sycl\sycl_dll.cpp" ^
  /Fe:"%HERE%prebuilt\haomana_kernels.dll" ^
  /link /IMPLIB:"%HERE%prebuilt\haomana_kernels.lib" /OUT:"%HERE%prebuilt\haomana_kernels.dll"
if errorlevel 1 exit /b 1
echo [build_sycl] built %HERE%prebuilt\haomana_kernels.dll
