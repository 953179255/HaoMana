# HaoMana engine/（Rust 自研引擎，方案 A）

服务层与引擎本体用 Rust；GPU 内核不用 Rust（OpenCL C / DPC++ ESIMD 体系，构建期用
`ocloc` 离线编译为 bmg_g21 原生二进制，运行期经 `ze_loader.dll` 走 Level Zero，不需要
oneAPI 运行环境）。

方案与任务书见 `../docs/Rust引擎方案-方案A与方案B.md`（§11 是开工任务书）。

## 目录

```
engine/
  build.bat                      本机构建包装（设置 MSVC + Windows SDK 环境后调 cargo，不依赖 vcvars64/reg.exe）
  kernels/
    src/haomana.cl               GPU 内核集：量化 GEMV（BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS）+ T1 验证内核
    src/gemv_bf16.cl             T1 管线验证内核（旧）
    build_kernels.bat            ocloc 离线编译 -> prebuilt/*_bmg.bin（嵌入 Rust 二进制）
  crates/
    haomana-server/              tokio + axum：OpenAI 兼容 HTTP（/health /v1/models /v1/chat/completions，SSE）
      src/main.rs                路由、SSE、非流式、自检、CLI
      src/backend.rs             oneshot / worker 后端（子进程 JSONL 协议、Job Object、崩溃检测）
      src/translate.rs           OpenAI 请求 -> 引擎请求（thinking 默认关）
      examples/mock_engine.rs    纯 CPU 假引擎（协议测试用，不占 GPU）
    haomana-engine/
      src/cpu.rs                 完整 40 层 CPU 参考前向（30 GDN + 10 QSA；数值 oracle）
      src/gpu.rs                 GPU 引擎：设备常驻稠密权重 + 专家显存缓存 + Level Zero 批量 GEMV
      src/weight.rs              GGUF 权重视图 + CPU 并行 GEMV
      src/bin/haomana-native.rs  原生引擎 worker（JSONL 协议；--gpu/HAOMANA_GPU=1 启用 GPU；跨请求前缀复用）
      examples/cpu_gen.rs        单机 CPU 生成/计时/导出 logits
      examples/gpu_gen.rs        单机 GPU 生成/计时/缓存命中率/导出 logits
      examples/gpu_kernels_check.rs  各量化格式 GPU GEMV vs CPU 参考逐格式对拍
      examples/gpu_batch_check.rs    同内核多任务批量提交对拍
    haomana-gguf/                GGUF 解析 + mmap + 张量表 + 分词器 + 解包
      src/dequant.rs             9 种量化格式的标量参考解包 + 单测
      src/tokenizer.rs           GPT-2 字节级 BPE（含特殊 token 切分，对齐参考实现）
      examples/inspect.rs        打印任意 GGUF 的结构
    haomana-kernels/             trait KernelBackend + CPU 参考算子（数值对拍用）
    haomana-kernels-l0/          方案 A 后端：Level Zero FFI、AOT 模块加载、多内核注册与通用 launch、barrier
  scripts/cpu_smoke.py           纯 CPU 验收（mock 引擎，覆盖 /health、SSE、取消、崩溃重启）
```

## 构建

```bat
cd engine
build.bat build --release --bins --examples
build.bat test --workspace --release

:: 重新生成 GPU 内核二进制（改了 kernels/src/*.cl 后）
kernels\build_kernels.bat
```

`build.bat` 写死了本机的 MSVC 14.50.35717 与 `<Windows Kits>\10\10.0.26100.0`；
换机器时改那三个变量即可。Bash 里 Git 自带的 `link.exe` 会抢先，构建请走 `build.bat`。

## 运行

```bat
:: 1) 纯 CPU 验收（不需要 GPU / 模型）
python scripts\cpu_smoke.py --port 8899

:: 2) GPU 内核数值对拍（6 种权重格式）
target\release\examples\gpu_kernels_check.exe

:: 3) 单机 GPU 生成
target\release\examples\gpu_gen.exe ^
  --model ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf ^
  --ple   ../strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf ^
  --tokens "9419" --max-new 8 --greedy

:: 4) 原生 worker + Rust HTTP 服务（OpenAI 兼容契约）
set HAOMANA_GPU=1
target\release\haomana-server.exe --port 8800 --backend worker --preload ^
  --exe target\release\haomana-native.exe ^
  --model ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf --ctx 8192

:: 5) 现有三套验收脚本直接驱动 Rust 服务 + GPU 引擎
set HAOMANA_SERVER_BIN=engine/target/release/haomana-server.exe
set HAOMANA_EXE=engine/target/release/haomana-native.exe
set HAOMANA_MODEL=../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf
set HAOMANA_GPU=1
set HAOMANA_ENGINE_IMAGE=haomana-native.exe
set PYTHONIOENCODING=utf-8
python scripts\smoke_api.py --port 8811
python scripts\test_crash_recovery.py --port 8813
python scripts\test_session.py --rounds 20 --port 8814

:: 6) 查看 GGUF 结构（CPU）
build.bat run -q -p haomana-gguf --example inspect -- ../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf
```

## GPU 引擎（2026-12-15 跑通）

**内核集**（`kernels/src/haomana.cl`，ocloc 离线编译为 `haomana_bmg.bin`，经 Level Zero 加载）：
- 量化 GEMV：`hm_gemv_bf16` / `hm_gemv_q8_0` / `hm_gemv_q4_k` / `hm_gemv_q5_k` /
  `hm_gemv_q6_k` / `hm_gemv_iq4_xs`。统一签名 `y[N] = W[N,K] · x[K]`，f32 激活，解码在寄存器内完成。
  每个输出行一个 64 线程工作组，每个线程处理 32 元素块，最后工作组归约。
- 数值对拍（`gpu_kernels_check`，真实张量）：全部格式 rel_l2 3e-7 以内，PASS。
- 关键坑：Level Zero 立即命令列表里 H2D 拷贝 / kernel / D2H 拷贝跨拷贝引擎与计算引擎**不会自动保序**
  （实测 launch 紧跟 d2h 有 19/20 次读到旧数据）；必须在拷贝与 kernel 之间、kernel 与回拷之间插
  `zeCommandListAppendBarrier`。

**引擎**（`haomana-engine/src/gpu.rs`）：
- 稠密权重（1.92 GiB，含 lm_head 417 MB）一次上传常驻显存（9.71 GiB 堆）。
- MoE 专家总重 17 GiB，采用显存专家缓存：4608 个槽位（7.31 GiB，约 45% 专家容量），
  clock 淘汰；命中零拷贝，未命中从 mmap 并行拷入 pinned 暂存区后 14 GB/s H2D 进槽。
  权重布局 `[gate|up|down]` 每次专家记录 1.62 MiB。
- 每个 batch 的 GEMV 一次提交（H2D→barrier→多 kernel→barrier→D2H→sync），MoE 每层
  3 个 batch（router+共享 gate/up、路由专家 gate/up、9 个 down 任务合并）。
- 本轮只把矩阵乘（占绝大部分计算量）搬到 GPU；GR 归一、GDN 递推、QSA indexer/注意力、PLE
  仍在 host 上算，作为下一批内核的端口。

**实测（B570 10 GB，release）**：
| 指标 | CPU 参考引擎 | GPU 引擎 |
|---|---|---|
| 解码速度 | ~500 ms/token | **~95 ms/token**（约 5.2x） |
| 首 token（30 token 聊天 prompt，热缓存） | 14.6 s | **1.8 s** |
| 流式 32 块总耗时 | ~15.5 s | **~2.3 s**（块间隔中位 77 ms） |
| `smoke_api.py` | PASS | **PASS**（TTFT 1.8 s） |
| `test_crash_recovery.py` | PASS | **PASS**（杀引擎 1.16 s 收到错误帧→自动重启） |
| `test_session.py --rounds 20` | 未过（12 s 门限） | **PASS**（TTFT 2.5–3.6 s，取消后 2.1 s 收到「收到」） |

**前缀复用**：`haomana-native` 在循环模式保存上一个请求的完整状态（GDN 状态、QSA KV/原始键、
PLE 环、token 历史）。新请求编码后若与缓存 token 历史完全同前缀，则从断点续算，只 prefill
新增后缀（20 轮会话里每轮 prefill 约 18–30 token）。若助手回复重新分词后与缓存不一致则
自动回退全量重算。

## 已知限制 / 下一步

- 仍是混合执行：host 控制逻辑 + GPU 矩阵乘。下一步把 GR 读/写（rmsnorm+sigmoid 混合）、
  GDN 递推、QSA attention/indexer 写成 GPU 内核并合并同步点（当前每 token 约 400 次
  batch/sync，GR 18 ms + GDN 18 ms 可再压）。
- 专家缓存命中率随负载变化（短测 ~55–65%，更长解码会升高）；可用更大容量 / 热度预取改善。
- `api_server.py` 的 `execv` 转发在 Windows 上会留下 Rust 服务进程（Python 子进程句柄退出后
  `terminate()` 杀不到新进程），跑验收脚本后建议 `taskkill /F /IM haomana-server.exe /IM
  haomana-native.exe` 清理。
- 环境变量：`HAOMANA_GPU=1` 启用 GPU 后端；`HAOMANA_TRACE=1` 逐层打印 hidden 校验；
  `HAOMANA_PROFILE=1` 分阶段计时；`HAOMANA_MOE_TRACE=1` 看 MoE 各子步耗时。
