# HaoMana

在 Intel Arc B570（Battlefield Xe2，10 GB）上跑 Qwen4-35B-A3B 的推理引擎与产品化配套。
当前阶段：**产品层（P0–P3）已跑通；开始自研引擎本体（Rust）**——方案见
`docs/Rust引擎方案-方案A与方案B.md`，对标 Strata 的 prefill ≥1000 / decode ≥70 tok/s。

现有可用的引擎是 [Aila](https://github.com/Blackwood416/Aila)（C++/SYCL/Level Zero）的定制分支，
本仓库**不含引擎源码**，只含它的改动补丁、产品层脚本与全部交接文档。

## 目录

```
scripts/     OpenAI 兼容服务 + 四套验收脚本 + 基准脚手架 bench.py / bench_strata.py（纯 Python 标准库，无第三方依赖）
docs/        交接文档、实测数据、决策记录、产品线方案
patches/     对 Aila 引擎的改动补丁（引擎源码不在本仓库）
```

`patches/20261214-engine-full-delta.patch` 是**从上游 `origin/main` 到本机引擎工作区的全量 delta**
（33 个文件、3554 增 / 123 删）。拿到 Aila 上游代码后，在该树里 `git apply` 这一个文件，就能重建出
这台机器上跑的引擎状态——包括那些从没提交过的改动。其余 `20261213-*` / `20261214-engine-resident-loop`
是阶段性切片，按主题读比按顺序叠更合适。

## 现状（全部为本机实测，非估算）

| 项 | 数值 | 说明 |
|---|---:|---|
| 预填充 | 778 tok/s | 7860 token prompt；**不是上限**（Strata 同机可达 905–1114） |
| 解码 | 40 tok/s | **不是上限**（Strata 实测峰值 70+）；旧版"物理上限"结论已撤回 |
| 热态首字延迟 | **0.55–0.64 s** | 模型常驻后 |
| 模型加载 | 约 30 s | 每个进程只付一次 |
| 多轮 | 20 轮不崩 | 40 条历史时 TTFT 仍 0.59 s（前缀复用生效） |
| 取消 | 0.7 s 停止 | 客户端断连后引擎在下一个 token 边界停下 |
| 崩溃收尾 | 1.28 s 报错 | 之后下一次请求自动重拉引擎 |

## 跑起来需要什么

1. 引擎可执行文件：`Aila.exe`（由 Aila 源码构建，见 `patches/`），默认找 `../aila/Aila/build-dbg/Aila.exe`
2. 模型目录：`Qwen4-35B-A3B-BNB-NF4`（约 20 GB），默认 `models/...`
3. Intel oneAPI 运行时（`%ONEAPI_ROOT%\...`）在 PATH 上

三处路径都可用参数覆盖：

```bat
python scripts/api_server.py --exe <Aila.exe> --model <模型目录> --ctx 8192
```

## 用法

```bat
:: 起服务（推荐：后台预加载，加载期间 /health 就可用，model_resident=false）
python scripts/api_server.py --port 8800 --backend worker --preload

:: 四套验收
python scripts/smoke_api.py --port 8801          :: 接口 + 真流式（逐帧测 SSE 到达）
python scripts/test_session.py --rounds 20       :: 多轮 + 取消
python scripts/test_crash_recovery.py            :: 杀引擎，验收尾与重启

:: 自检（不启 HTTP，直接量首字与 flush）
python scripts/api_server.py --backend worker --selftest --selftest-rounds 2

:: 基准（上面那些数字就是它跑出来的；日志落 logs/，结果追加到 results/results.jsonl）
python scripts/bench.py --tag base --filler 400 --ctx 8192 --gen 64 --echo 1200 --engine-args --mtp

:: Strata 对照（874 锚点就是这么量的：同一道题打到 Strata 的 OpenAI 端口，默认 8082；
:: 参数依次是 端口 生成 token 数 填充行数）
python scripts/bench_strata.py 8082 96 400
```

`bench.py` 的完整跑法（注意力计时、DFlash2、环境臂对照）见
`docs/项目进度与参考项目台账.md` §4「常用命令」。
`bench_strata.py` 只量墙钟首字与预填充速率（`prefill_tok_s_wall`），用于和 Aila 侧对读——
它不跑引擎，需要先把 Strata 服务起在该端口上。

接口是 OpenAI 兼容：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（`stream` 支持 SSE）。

## 不在本仓库里的东西

- **引擎源码**（Aila 及其 Aurex 内核库）—— 只放改动补丁，避免把上游代码混进来
- **模型权重**（约 20 GB）—— 体积与授权都不适合进仓库
- **日志 / 基准结果**（`logs/`、`results/`）—— 运行产物
- **`.workbuddy/`** —— 本地协作状态，与代码无关
- `patches/20261213-repo-full-uncommitted-snapshot.patch` —— 改动前对整个引擎仓库的备份快照，
  属于上游代码快照，不适合入库，仅留在本机做安全垫

## 文档

| 文件 | 内容 |
|---|---|
| `docs/Rust引擎方案-方案A与方案B.md` | **自研引擎（Rust）方案**：A（Level Zero + SPIR-V/ESIMD）与 B（Vulkan + coopmat）双路线、共用底座、里程碑、POC 判据 |
| `docs/产品线方案.md` | 三层架构、MVP 范围、P0–P3 全部实测与验收判据 |
| `docs/项目进度与参考项目台账.md` | 交接台账：参考项目血缘与可取项、决策记录 D-1~D-5、待办、常见坑 |
| `docs/V1-预填充注意力计时与草稿接受率.md` | 预填充分解实测、DFlash2 无损性调查全过程 |

## 已知限制

1. **Aila 当前 decode 40 tok/s 是它自己的实现上限，不是硬件上限**：旧文档说"物理上限"已撤回。
   10 GB 显存装不下 16.1 GB 专家是事实，但正确做法是 pinned host 镜像 + 专家流式
   （Strata `--stream-experts` 实测解码峰值 70+、预填充 1000+）；自研引擎目标见 Rust 方案文档。
2. **`temperature=0` 也不是 bit 级可复现**：冷专家走 CPU 池，多线程归约顺序随调度变化，
   在近平分处翻转 token。
3. **请求串行**：单卡单引擎，并发客户端排队。
4. **预填充阶段不可取消**：abort 只在解码的 token 边界生效。
5. **强杀服务端会留下引擎子进程**（Aila 会派 `--ffi-worker` 子进程并继承句柄），
   它会继续占显存；服务端启动时检测到会告警，但不会自动杀。

## 路径说明

文档与脚本里出现 `../aila`、`models` 等绝对路径，都是作者本机的实际布局，
换机器时需要改 `--exe` / `--model` 或对应环境变量（`HAOMANA_MODEL`、`AILA_BENCH_MODEL`）。
