# HaoMana engine/（Rust 自研引擎，方案 A）

服务层与引擎本体用 Rust；GPU 内核不用 Rust（C++/DPC++ ESIMD，构建期离线编译为
SPIR-V / ocloc 原生二进制，运行期经 `ze_loader.dll` 走 Level Zero）。
方案与任务书见 `../docs/Rust引擎方案-方案A与方案B.md`（§11 是开工任务书）。

## 目录

```
engine/
  build.bat                      本机构建包装（设置 MSVC + Windows SDK 环境后调 cargo，不依赖 vcvars64/reg.exe）
  crates/
    haomana-server/              tokio + axum：OpenAI 兼容 HTTP（/health /v1/models /v1/chat/completions，SSE）
      src/main.rs                路由、SSE、非流式、自检、CLI
      src/backend.rs             oneshot / worker 后端（子进程 JSONL 协议、kill tree、崩溃检测）
      src/translate.rs           OpenAI 请求 -> 引擎请求（thinking 默认关）
      examples/mock_engine.rs    纯 CPU 假引擎（协议测试用，不占 GPU）
    haomana-engine/              引擎核心（当前：GGUF 元数据 -> ModelConfig；40 层循环待 T5/T6）
    haomana-gguf/                GGUF 解析 + mmap + 张量表 + tokenizer 元数据
      examples/inspect.rs        打印任意 GGUF 的结构
    haomana-kernels/             trait KernelBackend + CPU 参考算子（数值对拍用）
    haomana-kernels-l0/          方案 A 后端（T1 起实现：Level Zero FFI、AOT 模块加载）
  scripts/cpu_smoke.py           纯 CPU 验收（mock 引擎，覆盖 /health、SSE、取消、崩溃重启）
```

## 构建

```bat
cd engine
build.bat build
build.bat test --workspace
```

`build.bat` 里写死了本机的 MSVC 14.50.35717 与 `<Windows Kits>\10\10.0.26100.0`；
换机器时改那三个变量即可（或直接 `cargo build`，只要 MSVC 环境已就绪）。
注意 Bash 工具里 Git 自带的 `link.exe` 会抢先被找到，构建要走 `build.bat`（或把 MSVC
`bin\Hostx64\x64` 放到 PATH 最前）。

## 运行

```bat
:: 1) 纯 CPU 验收（不需要 GPU / 模型；先 build --examples）
build.bat build --examples
python scripts\cpu_smoke.py --port 8899

:: 2) 对接 Aila（需要 GPU；与 Python 服务层同契约）
target\debug\haomana-server.exe --port 8800 --backend worker --preload ^
  --exe ../aila/Aila/build-dbg/Aila.exe --model models/Qwen4-35B-A3B-BNB-NF4 --ctx 8192
:: 三套现有验收脚本（脚本只认 HTTP）：
set HAOMANA_SERVER_BIN=engine/target/debug/haomana-server.exe
python scripts\smoke_api.py --port 8801
python scripts\test_session.py --rounds 20
python scripts\test_crash_recovery.py

:: 3) 查看 GGUF 结构（CPU）
build.bat run -q -p haomana-gguf --example inspect -- ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf
```

与 Python 服务层的差别：Rust 版没有 `--selftest` 的 `engine-log` 追踪（只测 SSE 事件到达），
其余端点、SSE 帧顺序（错误帧在 `[DONE]` 之前）、取消语义、崩溃重启计数均对齐。
`HAOMANA_SERVER_BIN` 设置后 `scripts/api_server.py` 会直接 `execv` 到 Rust 二进制，
让现有验收脚本原样驱动 Rust 服务。

## 状态（2026-12-15）

| 任务 | 状态 |
|---|---|
| T0 建工程 | ✅ workspace 5 crate，`cargo test` 通过 |
| T2 服务层 Rust 化 | ✅ 代码完成；mock 引擎 CPU 全链路 PASS；Aila 真机三脚本待 GPU 时段 |
| T3 GGUF | ✅ 解析头/元数据/张量表/tokenizer 表，`inspect` 已读通 `trunk40`（1021 张量，qwen4exp） |
| T3 解包 | ✅ F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/IQ4_XS 标量参考 + 单测（`haomana-gguf::dequant`） |
| T1 L0 FFI + 首内核 | ✅ `l0_poc`：数值 PASS、设备时间戳 51.5 ns/tick、64MiB GEMV 228 μs≈295 GB/s；pinned H2D 13.9 GB/s（判据 15 未达，证据为链路上限） |
| T2 真机三脚本 | ✅ `smoke_api.py` / `test_session.py --rounds 20` / `test_crash_recovery.py` 全 PASS（设 `HAOMANA_SERVER_BIN`） |
| T4–T7 | ⏳ 内核集 → 40 层前向 → 接进服务端 |
