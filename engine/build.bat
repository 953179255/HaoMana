@echo off
rem Build helper for this machine: set MSVC + Windows SDK paths and run cargo.
rem (Does not call vcvars64.bat: that needs reg.exe, which is blocked here.)
set "MSVC=%ProgramFiles(x86)%\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.50.35717"
set "SDK=<Windows Kits>\10"
set "SDKVER=10.0.26100.0"
set "PATH=%CARGO_HOME%\bin;%MSVC%\bin\Hostx64\x64;%PATH%"
set "LIB=%MSVC%\lib\x64;%SDK%\Lib\%SDKVER%\um\x64;%SDK%\Lib\%SDKVER%\ucrt\x64;%LIB%"
set "INCLUDE=%MSVC%\include;%SDK%\Include\%SDKVER%\ucrt;%SDK%\Include\%SDKVER%\um;%SDK%\Include\%SDKVER%\shared;%INCLUDE%"
cargo %*
