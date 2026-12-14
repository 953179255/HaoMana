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
    haomana-engine/              引擎核心 + 日立可运行前向
      src/cpu.rs                 完整 40 层 CPU 参考前向（HC / GDN / QSA+indexer / MoE / PLE / lm_head）
      src/weight.rs              GGUF 权重视图 + 并行 GEMV（全 9 种量化按行解包）
      src/bin/haomana-native.rs  原生引擎 worker（与 haomana-server 同一 JSONL 协议，可跑 QQwen4-35B-A3B）
      examples/cpu_gen.rs        单机 CPU 生成/计时/导出 logits
    haomana-gguf/                GGUF 解析 + mmap + 张量表 + 分词器 + 解包
      src/dequant.rs             9 种量化格式的标量参考解包 + 单测
      src/tokenizer.rs           GPT-2 字节级 BPE（含特殊 token 切分，对齐参考实现）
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
| T4–T7（CPU 路径先行） | ✅ **完整 40 层前向在 CPU 上跑通 Qwen4-35B-A3B**；同题对照参考引擎（Aila `received` 相同；Strata 同量化 top-1 logprob 仅前二近并列 0.08 差反转，其余吻合）；`test_crash_recovery.py`（`HAOMANA_ENGINE_IMAGE=haomana-native.exe`）PASS；`test_session.py` 需 GPU 内核（CPU 0.49 s/token，12 s 门限）（`trunk40-UD-IQ4_XS.gguf` + 第二分片 PLE 表）：`cpu_gen` 贪心生成连贯回答（~0.5 s/token，release，16 线程）；与参考引擎同题对比输出一致（`只回答两个字：收到` → `收到` 后 EOS）；`smoke_api.py` 通过 Rust 服务 + 原生 worker 全链路 PASS（流式 32 块、首块 25.5 s、块间隔 ~670 ms，纯 CPU mmap 读取模式） |
| 下一步（GPU 内核） | ⏳ 把 CPU 参考前向中的 GEMV（量化）、HC、GDN、QSA、MoE 逐步搬到 Level Zero 内核（T4→T7 性能路线）；CPU 版作为数值 oracle |

## 原生 CPU 引擎（Haomana-native，2026-12-15 跑通）

`haomana-engine/src/cpu.rs` 实现 qwen4exp 全部结构：
- 4 路 hyper-connection（读/写、sigmoid 注入、hc=4 / 低秩 256）
- 36 层 GDN（conv 状态、L2 归一、`ssm_a`×softplus 门、delta 规则 128 维状态、输出 RMS+sigmoid(z)）
- 12 层 QSA（16/2 头、q_norm/k_norm、partial NEOX RoPE 前 64 维、4 head indexer + 4-token 池化 + top-2048 选择、sigmoid gate）
- MoE（256 专家 top-8 + 共享专家/sigmoid gate，router bf16 权重）
- 第 1 层 PLE（3-gram 哈希的 16 个 head × 128 维查表、gate、grouped RMSNorm、dilation=3 的 conv1d + SiLU + 残差）
- 输出 `output_hc_*` 混合 + Q6_K lm_head

运行（release 构建）：

```bat
cd ./engine
build.bat build --release --bins --examples

:: 单机生成（--prompt 原文续写 / --tokens 指定 token id 序列）
target\release\examples\cpu_gen.exe ^
  --model ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf ^
  --ple   ../strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf ^
  --prompt "The capital of France is" --max-new 4 --greedy

:: 原生 worker 接 Rust HTTP 服务（OpenAI 兼容契约，脚本只认 HTTP）
target\release\haomana-server.exe --port 8800 --backend worker --preload ^
  --exe target/release/haomana-native.exe ^
  --model ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf --ctx 8192
```

也可以让现有 Python 验收脚本直接驱动 Rust 服务（`api_server.py` 检测到
`HAOMANA_SERVER_BIN` 就 `execv`）：

```bat
set HAOMANA_SERVER_BIN=./engine/target/release/haomana-server.exe
set HAOMANA_EXE=./engine/target/release/haomana-native.exe
set HAOMANA_MODEL=../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf
set PYTHONIOENCODING=utf-8
python scripts\smoke_api.py --port 8811
```

CPU 参考前向的已知限制（不是 bug）：每请求从零重算整个 prompt（无前缀 KV 缓存），
约 0.5 s/token（release，16 逻辑核），`test_session` 的 20 轮增长对话与 12 s TTFT 门限
需要 GPU 内核路线才能通过；流式输出、thinking 默认关、`<|im_end|>`/EOS 停止、
abort 协议（`{"abort":true}` → `{"type":"aborted"}`）已实现。
