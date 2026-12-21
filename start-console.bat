@echo off
chcp 65001 >nul
setlocal
rem HaoMana launcher: start the local inference server (GPU worker) and open the web console.
rem Edit HAOMANA_MODEL / HAOMANA_MODEL_NAME / HAOMANA_PORT below if your paths differ.

set "ROOT=%~dp0"
set "SERVER=%ROOT%engine\target\release\haomana-server.exe"
set "NATIVE=%ROOT%engine\target\release\haomana-native.exe"
rem Optional local override (not tracked): start-console.local.bat may set HAOMANA_MODEL etc.
if exist "%ROOT%start-console.local.bat" call "%ROOT%start-console.local.bat"
if not defined HAOMANA_MODEL set "HAOMANA_MODEL=%ROOT%models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf"
if not defined HAOMANA_MODEL_NAME set "HAOMANA_MODEL_NAME=qwen4-35b-a3b"
if not defined HAOMANA_PORT set "HAOMANA_PORT=8800"
set "URL=http://127.0.0.1:%HAOMANA_PORT%/"

if not exist "%SERVER%" (
  echo [HaoMana] 找不到服务程序: "%SERVER%"
  echo 请先在 engine 目录构建: build.bat build --release --bins
  pause
  exit /b 1
)
if not exist "%NATIVE%" (
  echo [HaoMana] 找不到引擎 worker: "%NATIVE%"
  echo 请先在 engine 目录构建: build.bat build --release --bins
  pause
  exit /b 1
)
if not exist "%HAOMANA_MODEL%" (
  echo [HaoMana] 找不到模型文件: "%HAOMANA_MODEL%"
  echo 请用记事本打开本文件，修改 HAOMANA_MODEL 为实际的 trunk GGUF 路径。
  pause
  exit /b 1
)

rem If the server is already running, just open the console page.
curl -s --max-time 1 -o nul "%URL%health"
if not errorlevel 1 (
  start "" "%URL%"
  exit /b 0
)

echo 正在启动 HaoMana 推理服务（首次需要加载模型到显存，约 10-20 秒）...
set "HAOMANA_GPU=1"
start "HaoMana Server" "%SERVER%" --host 0.0.0.0 --port %HAOMANA_PORT% --backend worker --preload --exe "%NATIVE%" --model "%HAOMANA_MODEL%" --ctx 8192 --model-name %HAOMANA_MODEL_NAME%

rem Wait for the HTTP endpoint, then open the console in the default browser.
for /l %%i in (1,1,120) do (
  curl -s --max-time 1 -o nul "%URL%health"
  if not errorlevel 1 goto :open
  ping -n 2 127.0.0.1 >nul
)
echo [HaoMana] 服务启动超时，请查看 "HaoMana Server" 窗口中的日志。
pause
exit /b 1

:open
start "" "%URL%"
exit /b 0
