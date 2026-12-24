# HaoMana

在 **Intel Arc B570（Xe2，10 GB 显存）** 上运行 **Qwen4-35B-A3B** 的自研推理引擎：Rust 引擎 + OpenCL C / DPC++ ESIMD 内核，对外提供 OpenAI 兼容接口。

![License](https://img.shields.io/badge/license-MIT-green)
![Engine](https://img.shields.io/badge/engine-Rust%20%2B%20OpenCL%20C%20%2F%20SYCL-orange)
![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20B570%20%C2%B7%20bmg__g21-blue)
![API](https://img.shields.io/badge/API-OpenAI%20compatible-6f42c1)

> 当前阶段（2026-12-20）：**Rust 自研引擎（方案 A）已跑通并成为主线**——7.8K 上下文预填充约 9 秒（~860 tok/s）、稳态解码 31–33 ms/token，服务端与三套验收全 PASS。旧引擎 [Aila](https://github.com/Blackwood416/Aila) 的改动以补丁形式存档在 `patches/`，不再作为主线。

---

## ✨ 项目概览

- **全栈自研**：HTTP 服务、推理引擎、GGUF 解析与分词器均为 Rust；GPU 内核用 OpenCL C 与 DPC++ ESIMD（XMX/DPAS）编写，构建期离线编译为 `bmg_g21` 原生二进制并内嵌进可执行文件，**运行时不依赖 oneAPI**，只走驱动自带的 Level Zero。
- **性能对标**：同机同题 7.8K 提示，预填充 **9.0–9.2 s**（Aila 10.1 s）；无 MTP 解码 **31–33 ms/token**（Aila 32.69 ms/token），已处在同一量级。
- **为 10 GB 显存设计**：稠密权重常驻 + 专家显存缓存（LFU + 热专家预载 + 暂存泵）+ 每 token 工作区相位复用（138 KiB/token），显存预算自动按 DXGI 探测并留出 WDDM 安全余量。
- **OpenAI 兼容服务**：`/health`、`/v1/models`、`/v1/chat/completions`（SSE 流式、`reasoning_content`、思考默认关闭、**工具调用** `tools`/`tool_calls`/`role=tool` 全链路支持），worker 常驻模型并支持跨请求前缀复用、崩溃自动重启。

## 📊 实测性能

B570（10 GB）、`trunk40-UD-IQ4_XS.gguf`、release 构建、`HAOMANA_VRAM_BUDGET_MB` 默认（DXGI 上限 7000 MiB）：

| 场景 | 结果 | 备注 |
|---|---:|---|
| 预填充 7837 token | **9.0–9.2 s**（约 850–870 tok/s） | 默认分块 4096 |
| 预填充 3887 token | 4.2–4.8 s | |
| 预填充 530 token | 1.9–2.0 s | |
| 7.8K 上下文解码（160 token） | **31–33 ms/token**（约 30–32 tok/s） | 无 MTP |
| 7.8K 上下文 MTP 解码（160 token） | 35 ms/token | `HAOMANA_MTP=1`，drafts=2 |
| 530 token 解码 | 29 ms/token（普通）/ 30–32（MTP） | |
| 单 token 提示解码（59 token） | 34 ms/token（约 29 tok/s） | 专家缓存命中 80.2% |

同机 Aila 对照（`bench.py --filler 400 --ctx 8192`，7860 token 提示）：预填充 777.7 tok/s（10.1 s），无 MTP 解码 32.69 ms/token，MTP 解码 21.48 ms/token。HaoMana 使用 IQ4_XS GGUF、Aila 使用 BNB-NF4，量化与模板不同，**仅作量级参考**。

> 所有数字均来自本机实测，原始记录与逐轮变化见 [`engine/README.md`](engine/README.md) 与 [`docs/项目进度与参考项目台账.md`](docs/项目进度与参考项目台账.md)。

## 🧱 架构

```
客户端 ──HTTP/SSE──▶ haomana-server (Rust · axum)
                       │  oneshot / worker 子进程（JSONL 协议、Job Object、崩溃检测）
                       ▼
                    haomana-native（原生 worker：分词、模板、采样、前缀复用、MTP）
                       │
                       ▼
                    haomana-engine（GPU 引擎：权重常驻、QSA KV、GDN 状态、专家缓存、分块预填充）
                       │  Level Zero（ze_loader.dll）
                       ▼
                    Intel Arc B570（Xe2）
                      ├─ haomana.cl        OpenCL C：量化 GEMV×6、GR/GDN/MoE/PLE、QSA/indexer/attention
                      └─ xmx_gemm.cpp      DPC++ ESIMD：SLM 瓦片稠密 GEMM、分组 MoE、BF16 grouped GEMM
```

**核心设计**

| 模块 | 做法 |
|---|---|
| 权重与状态 | 稠密权重 1.92 GiB 一次上传常驻；GDN 递推状态、PLE 状态环、QSA KV/raw 缓存全部常驻显存 |
| 专家（MoE） | 40 层 × 256 专家，显存 LFU 缓存 + 共享溢出池；加载后按热度预载；未命中经 pinned 暂存与暂存泵异步补入 |
| 预填充 | 默认分块 4096、每 token 工作区 138 KiB（纯相位复用）；大块走按层流式 MoE（pinned 生产 + 独立拷贝队列 + 双 VRAM 层缓冲），稠密矩阵走 `xmx_dequant + xmx_gg_bf16` |
| 解码 | 设备常驻状态 + 融合命令流；QSA 解码注意力分片（flash-decoding 式）；GDN 多 token 递推零工作组屏障 |
| 投机解码 | 内置 MTP 草稿层 + verify 窗口 + 状态回滚，默认 2 草稿（3 行验证窗），按需开启 |
| 量化格式 | GGUF：BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL 等，内核解包，不落盘反量化副本 |

## 📁 目录结构

```
HaoMana/
├─ engine/                     Rust 自研引擎（主线）
│  ├─ crates/
│  │  ├─ haomana-server/       OpenAI 兼容 HTTP 服务（SSE、自检、worker 管理、崩溃重启）
│  │  ├─ haomana-engine/       引擎本体：CPU 参考前向、GPU 引擎、MTP、原生 worker、检查与基准示例
│  │  ├─ haomana-gguf/         GGUF 解析 + mmap + 分词器（GPT-2 字节级 BPE）+ 量化解包
│  │  ├─ haomana-kernels/      内核 trait + CPU 参考算子（数值对拍用）
│  │  └─ haomana-kernels-l0/   Level Zero FFI、AOT 模块加载、多内核注册与 launch/barrier
│  ├─ kernels/                 GPU 内核源码（OpenCL C / DPC++ ESIMD）+ 预编译 bmg_g21 二进制
│  ├─ scripts/cpu_smoke.py     纯 CPU 协议验收（mock 引擎，不需要 GPU 与模型）
│  ├─ tools/route_sim.py       MoE 路由 trace 离线模拟器
│  ├─ build.bat                构建包装（自动设置 MSVC + Windows SDK 环境）
│  └─ README.md                引擎逐轮变更记录、完整环境变量表
├─ scripts/                    HTTP 层验收脚本、基准脚手架与早期 Python 门面 api_server.py（纯标准库）
├─ docs/                       方案、台账、交接、诊断与借鉴笔记
├─ patches/                    旧 Aila 引擎改动补丁（历史存档，不含上游源码）
├─ LICENSE / THIRD_PARTY_NOTICES.md
```

## 🚀 快速开始

### 1. 环境要求

| 项 | 要求 |
|---|---|
| 系统 | Windows 10/11 x64（依赖 DXGI、Job Object、pinned 内存） |
| GPU | Intel Arc B570（Xe2，`bmg_g21`，10 GB 显存）；预编译内核绑定 `bmg_g21` |
| 驱动 | 安装 Intel 显卡驱动即可，Level Zero 运行时（`ze_loader.dll`）随驱动提供 |
| 内存 / 磁盘 | 建议 32 GB 内存；模型文件约 30 GB 量级 |
| 构建 | Rust stable + MSVC Build Tools + Windows SDK（`build.bat` 会处理环境变量） |
| 仅重编内核时 | oneAPI 2026.2（`ocloc`、`icx-cl`）；**日常构建与运行不需要** |
| 验收脚本 | Python 3（仅标准库） |

### 2. 准备模型

模型权重不入库，按下面的布局放到任意目录（示例为 `../strata/models/qwen4-35b-a3b/`，可按实际位置调整）：

```
qwen4-35b-a3b/
├─ trunk40-UD-IQ4_XS.gguf                        主干（40 层，IQ4_XS）
├─ Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf  PLE 词表分片（文件名含 00002-of，自动识别）
└─ mtp-rt/                                       MTP 草稿层（可选；启用 MTP 时读取）
```

> worker 会自动在主干同目录查找 PLE 分片；MTP 草稿目录默认是 `<模型目录>/mtp-rt`，也可用 `HAOMANA_MTP_DIR` 指定。

### 3. 构建

```bat
cd engine
build.bat build --release --bins --examples
build.bat test --workspace --release

rem 仅在修改内核源码后需要（oneAPI 2026.2 + MSVC）：
rem   kernels\build_kernels.bat    OpenCL C    -> prebuilt\haomana_bmg.bin
rem   kernels\build_xmx.bat        DPC++ ESIMD -> prebuilt\haomana_xmx_bmg.bin
```

`build.bat` 自动探测 MSVC 与 Windows SDK（可用 `HAOMANA_SDK` 覆盖）；在 Git Bash 里请走 `build.bat`，不要直接 `cargo build`（Git 自带的 `link.exe` 会抢先）。

### 4. 运行

**单机 GPU 生成（不经 HTTP，适合验证内核与计时）**

```bat
cd engine
target\release\examples\gpu_gen.exe ^
  --model ..\strata\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf ^
  --ple   ..\strata\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf ^
  --tokens "9419" --max-new 8 --greedy
```

> 会话水合（P2-1，2026-12-23）：`--save-session <file>` 在 prefill 后保存整段序列状态（含专家缓存映射），
> 之后用 `--load-session <file>` 可跳过全量 prefill（f400 7837-token 实测 ~0.63 s vs ~6.5 s）；文件损坏/指纹不符
> 会自动回退到正常 prefill。MTP/DFlash 活跃的会话不支持水合（长上下文会自动不载 MTP）。

**起 OpenAI 兼容服务（推荐：后台预加载，加载期间 `/health` 已可用）**

```bat
cd engine
set HAOMANA_GPU=1
rem 可选：开启 MTP 投机解码（默认关闭）
set HAOMANA_MTP=1
target\release\haomana-server.exe --port 8800 --backend worker --preload ^
  --exe target\release\haomana-native.exe ^
  --model ..\strata\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf ^
  --ctx 8192 --model-name qwen4-35b-a3b
```

```bash
# 健康检查：model_resident 表示模型是否已常驻
curl http://127.0.0.1:8800/health

# 流式对话
curl http://127.0.0.1:8800/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

> 单卡单引擎，请求串行排队；思考模式默认关闭，可在请求里用 `chat_template_kwargs.enable_thinking: true` 打开，思考内容走 `reasoning_content` 字段。
>
> **工具调用（Agent 客户端）**：请求带 `tools` 时，服务端按模型 GGUF 里的 Qwen4 chat template 渲染工具清单（`<tools>…</tools>` + 调用格式说明），历史里的 assistant `tool_calls` 与 `role: "tool"` 结果按模板回填（消息数据以“不识别特殊 token”方式分词，工具输出无法注入控制 token）；模型输出的 `<tool_call><function=…><parameter=…>` 会被解析成 OpenAI 的 `tool_calls`（流式以 `delta.tool_calls` 下发），`finish_reason` 置为 `tool_calls`。不带 `tools` 的请求不做解析，原文照常输出。默认 `max_tokens` 为 4096。可用 `haomana-native --render-chat-json <req.json>` 离线打印渲染后的完整提示词。

**网页控制台（服务自带，浏览器打开 `http://127.0.0.1:8800/`）**

`haomana-server` 内置静态控制台（三个页签：监控 / 模型 / 接口），无需额外构建或客户端：

- **监控**：模型状态、速度（解码 tok/s / 预填充 tok/s，来自引擎逐 token 事件与 `HAOMANA_STATS` 统计）、
  显卡使用率与核心频率（Level Zero sysman 引擎活动 / 频率域）、显卡温度（D3DKMT 适配器性能数据）、
  显存（DXGI 进程本地段 + 引擎槽位表）、专家缓存命中率、系统 CPU / 内存；
  专家驻留图用真实槽位表（`cache_slot_key`）绘制：横轴 40 层、纵向 16 组，每格 = 同层连续 16 个专家，
  色块深浅 = 组内驻留数，悬停显示“第 N 层 · 专家 a–b · k/16 驻留”。
- **模型**：选择文件夹后只列出该文件夹内的模型（主干 GGUF 自动与同目录 PLE 分片、`mtp-rt` 草稿配对，
  不做全盘扫描）；加载参数（显存预算、MTP、上下文长度预设按钮 4K/8K/16K/32K/自定义）仅保存，
  点模型名右侧的“重新加载”后生效；“卸载模型”释放显存。
- **接口**：服务地址、OpenAI Base URL / 局域网地址 / 模型名 / 健康检查的复制按钮与调用示例；
  模型名、访问密钥保存后需重新加载。

控制台调用的接口（与 OpenAI 兼容接口并存）：

| 路径 | 说明 |
| --- | --- |
| `GET /api/telemetry` | 服务状态、引擎遥测（元数据 / 专家驻留位图 / 近期请求 / 统计 / 日志）、主机指标 |
| `GET /api/config` / `POST /api/config` | 读取 / 保存控制台设置（写入 exe 同级 `haomana-ui.json`，可用 `HAOMANA_UI_CONFIG` 指定路径） |
| `GET /api/models?folder=...` | 只列出指定文件夹中的模型（主干 + PLE 分片 + MTP 草稿配对） |
| `POST /api/reload` | 用已保存设置（可带 `{ctx, mtp, vram_mb, model, model_name}` 覆盖）重启引擎 worker |
| `POST /api/unload` | 停止引擎进程并释放显存（下一次请求会自动重新加载） |

> 控制台设置优先于启动参数：一旦通过控制台保存过设置，启动时会使用其中的模型、上下文长度、MTP 与显存预算。

### 5. 验收

**内核与单测（`engine/` 目录下）**

```bat
build.bat test -p haomana-engine --lib --release

rem 内核数值对拍（全部 exit 0 为通过）
target\release\examples\gpu_kernels_check.exe
target\release\examples\mt_check.exe
target\release\examples\qsa_attn_check.exe
target\release\examples\batch_check.exe
target\release\examples\gpu_batch_check.exe
target\release\examples\slm_gemm_check.exe
target\release\examples\split_check.exe
target\release\examples\gg_bf16_check.exe
target\release\examples\gdn_step_check.exe
target\release\examples\moe_tq_check.exe
target\release\examples\qsa_score_check.exe

rem 纯 CPU 协议验收（不需要 GPU / 模型）
python scripts\cpu_smoke.py --port 8899
```

**服务三套验收（仓库根目录下，直接驱动 Rust 服务 + GPU 引擎）**

```bat
set HAOMANA_SERVER_BIN=engine\target\release\haomana-server.exe
set HAOMANA_EXE=engine\target\release\haomana-native.exe
set HAOMANA_MODEL=..\strata\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
set HAOMANA_GPU=1
set HAOMANA_ENGINE_IMAGE=haomana-native.exe
set PYTHONIOENCODING=utf-8

rem 接口 + 真流式（逐帧测 SSE 到达）
python scripts\smoke_api.py --port 8811
rem 杀引擎，验收尾与自动重启
python scripts\test_crash_recovery.py --port 8813
rem 多轮 + 取消
python scripts\test_session.py --rounds 20 --port 8814
```

## ⚙️ 常用环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `HAOMANA_GPU` | 关 | `1` 启用 GPU 后端（worker） |
| `HAOMANA_MODEL` | — | worker 的模型路径（服务端用 `--model` 传入） |
| `HAOMANA_EXE` | `../aila/Aila/build-dbg/Aila.exe` | 服务端拉起的子进程（用 Rust 引擎时指向 `haomana-native.exe`） |
| `HAOMANA_MTP` / `HAOMANA_MTP_DIR` | 关 | 开启 MTP 投机解码 / 指定草稿目录（默认 `<模型目录>/mtp-rt`） |
| `HAOMANA_MTP_DRAFTS` | 1 | 每轮草稿数（1–3）；2026-12-21 P0 重扫后默认由 2 改为 1 |
| `HAOMANA_PREFILL_BATCH` | 4096 | 预填充分块大小（1–4096，`=1` 回退逐 token） |
| `HAOMANA_PREFILL_KEEP` | 关 | `=1` 保留 prefill 专属缓冲（arena/pinned 镜像/评分/job 表）不释放（对照用） |
| `HAOMANA_PREFILL_MEM_PROF` | 关 | `=1` 打印 prefill 缓冲分配/释放日志 |
| `HAOMANA_TRIM_WS` | 开 | 默认开启后台空闲工作集裁剪（空闲 `HAOMANA_TRIM_IDLE_MS` 毫秒后把 mmap 专家页从进程工作集退回 OS 缓存，不丢页、不阻塞请求；`=0` 关闭） |
| `HAOMANA_HYD_PROF` | 关 | `=1` 打印会话水合分阶段耗时（read/hash/kv_grow/state/cache） |
| `HAOMANA_MOE_TAIL` | 关 | `=1` 实验性 MoE 尾部同小核（f400 实测 +0.30 s，负结果，默认关） |
| `HAOMANA_MOE_MEGA` | 关 | `=1` 实验性单次 launch 融合 MoE decode mega-kernel（gu/down/combine 一个常驻网格 + 设备内栅栏 + CPU miss 部分走 pinned host 标志等待；gate 逐 token 一致，但默认 decode 因 CPU 专家 miss 主导实测 +~1 ms/tok，负结果，默认关） |
| `HAOMANA_MOE_MEGA_GRID` | 32 | mega-kernel 常驻 work-group 数（1–36，实机最大同驻 36） |
| `HAOMANA_MOE_MEGA_SPINS` | 50000000 | mega-kernel 栅栏/标志等待自旋上限（诊断用） |
| `HAOMANA_CACHE_GROW` | 开 | prefill 结束把刚释放的 stream/prefill 显存回收成专家缓存池槽（每个会话 +433 槽；`=0` 关闭） |
| `HAOMANA_GR_UPMIX` | 2 | GR up-mix Q6_K 核每线程行数（2/4；`=0` 回退单行核） |
| `HAOMANA_MOE_GU_R4` | 关 | `=1` 实验性 MoE gu_act 4 行/线程核（实测 29.4 µs 慢于 2 行核 27.7 µs，默认关） |
| `HAOMANA_FINE_LAYER` | 0 | `HAOMANA_FINE=1` 时逐层时间线剖面的目标层号 |
| `HAOMANA_HOST_KV` | 自动 | rk4v4 长上下文 KV/raw/pooled 放 pinned host（`=1` 强制开/`=0` 关；默认 长 ctx≥16K 且长提示/无提示时自动开，短 prompt 不启用） |
| `HAOMANA_MAX_SEQ` | 8192 | 仅供 gpu_gen 测试：覆盖模型上下文容量（配合 host KV/长上下文验证） |
| `HAOMANA_GEMV_R2` | 开 | Q8_0 单矩阵解码 GEMV 用 2 行/线程核 `esimd_q8_r2`（+11~19% 带宽；`=0` 回退单行核） |
| `HAOMANA_BATCH_R2` | 开 | 大批量同型 Q8_0/Q5_K 解码 run 用 2 行/线程批量核（`=0` 回退） |
| `HAOMANA_BATCH_R2_MIN` | 2048 | 批量 2 行核启用的最小总行数 |
| `HAOMANA_GDN_SPLIT_N` | 2 | GDN step5 预填充 split 数（`=4` 试验；实测持平，默认 2） |
| `HAOMANA_PFILL_NO_FILL` / `HAOMANA_CACHE_FREEZE` | 关 | 水合/缓存对照诊断：跳过快照 prefill 缓存填充 / 冻结 LFU 增删槽 |
| `HAOMANA_VRAM_BUDGET_MB` | 自动（DXGI，上限 7000） | 显存预算；显存用太满会触发 WDDM 换出导致变慢 |
| `HAOMANA_QKV_CTX` | `min(ctx, 2048)` | QSA KV/raw 初始容量，超出时惰性增长 |
| `HAOMANA_PRELOAD_HOT` | 开 | 加载后按热度预载专家（`=0` 关闭） |
| `HAOMANA_STAGE_PUMP` | 开 | 暂存泵：把专家拷贝藏进下一层计算窗口，DMA 由后台线程异步提交（`=0` 关闭） |
| `HAOMANA_MOE_TQ_BM` | 自动 | 预填充 MoE tiled 内核的 M 分块（16/32/64/128；默认按平均 rows/expert 自动选，≥48 用 128） |
| `HAOMANA_MOE_TQ32` | 开 | 预填充 MoE tiled 用 BK=32 内核（每 32 k 一次屏障，+12~15%；`=0` 回退 BK=16） |
| `HAOMANA_XMX_GG32` | 开 | dense BF16 grouped GEMM（m≥128 的所有投影，含 hc down/inject/up）用 BK=32（`=0` 回退 BK=16） |
| `HAOMANA_QSA_SPARSE_XMX` | 开 | 长上下文稀疏 QSA 注意力用 ESIMD DPAS + bf16 K/V 核（`=0` 回退 f32 分组核） |
| `HAOMANA_QSA_SPARSE_XMX_DENSE` | 1 | `=0` 时稀疏块内 top-k 宽度内的行仍走 f32 核（默认整块走 bf16 核） |
| `HAOMANA_QSA_ATTN_OLD` | 关 | `=1` 回退旧 64 线程 QSA attention 内核 |
| `HAOMANA_PREFAULT_MB` | 2048 | 加载时预触的热表前 N MiB 专家页（降低常驻工作集）；`all` 预触全部 ~16 GiB 专家页（旧行为），`0` 不预触 |
| `HAOMANA_PREFILL_RECENCY` | 开 | 预填充结束时按近期加权（holdout 自选 uniform/hl16/hl8）选专家填缓存；`=0` 回退按整块频率 |
| `HAOMANA_KV_QUANT` | f32 | `int8` / `k8v4` 量化 QSA KV 缓存（长上下文省显存，质量待验） |
| `HAOMANA_GEMV_FUSE` | 开 | verify 窗融合 GDN 四投影 / HC down+inject（`=0` 关闭） |
| `HAOMANA_VERIFY_MOE_MT` | 开 | verify 窗多 token MoE 单次发射（`=0` 回退逐 token） |
| `HAOMANA_ARGMAX_SPLIT` | 开 | verify/draft 词表 argmax 分块并行（`=0` 回退单工作组） |
| `HAOMANA_MISS_PROF` / `HAOMANA_MEM_PROF` | 关 | `=1` 打印每轮按行 miss 分布 / 进程内存（WS、commit）诊断 |

其余开关（诊断计时、KV 量化、DFlash、XMX 变体等）见 [`engine/README.md`](engine/README.md) 的环境变量汇总。

## 📚 文档导航

| 文档 | 内容 |
|---|---|
| [`engine/README.md`](engine/README.md) | 引擎逐轮变更日志（内核集、每轮实测、负结果、完整环境变量表） |
| [`docs/Rust引擎方案-方案A与方案B.md`](docs/Rust引擎方案-方案A与方案B.md) | 自研引擎定稿方案（方案 A）与开工任务书，方案 B 留档 |
| [`docs/GPU引擎性能优化实施方案-P0-P3.md`](docs/GPU引擎性能优化实施方案-P0-P3.md) | GPU 引擎 P0–P3 优化清单、验收判据与模块地图 |
| [`docs/项目进度与参考项目台账.md`](docs/项目进度与参考项目台账.md) | 主线台账：决策记录、实施进度 1–34、参考项目血缘、常用命令、常见坑 |
| [`docs/产品线方案.md`](docs/产品线方案.md) | 产品层三层架构、MVP 范围与验收 |
| [`docs/诊断-与Aila-Strata差距分析-2026-12-17.md`](docs/诊断-与Aila-Strata差距分析-2026-12-17.md) | 与 Aila / Strata 的差距诊断 |
| [`docs/V1-预填充注意力计时与草稿接受率.md`](docs/V1-预填充注意力计时与草稿接受率.md) | 预填充分解实测、DFlash2 无损性调查 |
| [`docs/借鉴-engine-tuning-kit-可迁移思路-2026-12-20.md`](docs/借鉴-engine-tuning-kit-可迁移思路-2026-12-20.md) | 外部调优方法论借鉴：投机盈亏模型、4-bit KV、会话水合、快筛工装 |
| `docs/交接-*.md` | 各阶段交接与专项记录（MoE/CPU 专家、P0–P2 实施、工作区压缩验收） |

## 🧭 已知限制与下一步

**已知限制**

1. **MTP 目前不划算**：7.8K 上下文 35 ms/token，慢于普通解码的 31–33 ms/token（Aila MTP 为 21.48）。瓶颈是验证窗 MoE 与每 token 权重解码吞吐，默认关闭。
2. **长上下文（>2051）**：QSA 进入 indexer 选择分支后每层有一次主机同步；top-k 是离散选择，近并列块可能因 bf16 舍入在 CPU/GPU 间翻转（实测仅边界 1 个块受影响）。
3. **`temperature=0` 非 bit 级可复现**：未命中专家走 CPU 多线程归约，顺序随调度变化，在近平分处可能翻转 token。
4. **请求串行**：单卡单引擎，并发客户端排队；预填充阶段不可取消，abort 在解码 token 边界生效。
5. **WDDM 显存墙**：显存占用越过约 7.5 GiB 后驱动会把稠密权重换出到共享内存（head 段从 4 ms 级恶化到 26 ms 级）；预算由代码与 `HAOMANA_VRAM_BUDGET_MB` 控制。
6. **强杀服务端可能残留引擎子进程**（仍占显存），启动时会告警但不自动清理；验收后可 `taskkill /F /IM haomana-server.exe /IM haomana-native.exe`。
7. **仅验证 Windows + B570**：预编译内核绑定 `bmg_g21`，其他 Xe2 型号与 Linux 未测试。

**下一步方向**（详见借鉴笔记）

- 压低 MTP 验证窗开销（目标 TE ≤ 1.3），让投机解码真正快于普通解码；
- 4-bit KV（rk4v4）离线原型与质量门，进一步释放显存给专家缓存与上下文；
- 会话水合（整序列状态镜像），消除 7.8K 上下文约 9 s 的冷启动预填充；
- kernel 快筛工装与同会话 ABBA 测量纪律，减少无效优化轮次；
- MoE grouped 内核与长上下文 QSA 仍是与 Aila 差距的主要来源。

## 🗂️ 不在本仓库里的内容

- **模型权重**（约 30 GB 量级）—— 体积与授权都不适合入库
- **日志 / 基准结果**（`logs/`、`results/`）与运行期 trace（`engine/trace_*.bin`）—— 运行产物
- **Rust 构建产物**（`engine/target/`）
- **Aila 上游源码** —— `patches/` 只保存对上游的改动补丁
- **本地协作与 Agent 笔记**（`.workbuddy/`、`.workbuddy-ai/`）

## 📄 许可与致谢

- 本项目自有代码（Rust 引擎、OpenCL/XMX 内核、服务端与脚本）采用 **MIT License**，见 [`LICENSE`](LICENSE)。
- `engine/kernels/src/xmx_gemm.cpp` 中的 BF16 grouped GEMM 移植自 [Aila](https://github.com/Blackwood416/Aila) 的 Aurex 内核库（MIT，Copyright (c) 2026 Blackwood416）；`patches/` 中的补丁针对 Aila 引擎树。第三方许可全文见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

---

**路径说明**：文档与脚本中的路径（如 `../strata/models/...`、`engine\target\...`）均为相对仓库根目录或上级目录的相对路径；换机器时按实际布局调整 `--model` / `--exe` 或对应环境变量（`HAOMANA_MODEL`、`HAOMANA_EXE`、`HAOMANA_SDK`、`ONEAPI_ROOT`）。
