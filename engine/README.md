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
    src/haomana.cl               GPU 内核集：量化 GEMV（6 种）+ GR/GDN/MoE/PLE 状态与逐元素内核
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
      src/gpu.rs                 GPU 引擎：设备常驻权重/激活/GDN 状态 + 专家显存缓存 + 融合命令流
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
- 量化 GEMV（6 个）：`hm_gemv_bf16` / `q8_0` / `q4_k` / `q5_k` / `q6_k` / `iq4_xs`。统一签名
  `y[N] = W[N,K] · x[K]`，f32 激活，寄存器内解包；64 线程工作组/输出行。
- GR 读写：`hm_gr_norm`（per-stream RMSNorm，f64 平方和归约，同时产出未舍入 xn 与 bf16 xq）、
  `hm_gr_lo`（silu/scale/bf16）、`hm_gr_inject`、`hm_gr_mix`（sigmoid 门混合 /hc）、
  `hm_gr_write`（gated residual，bf16）。
- GDN 递推：`hm_gdn_conv`（深度可分离膨胀卷积 + SiLU + 状态环滑动）、`hm_gdn_l2`（q/k
  每头 L2 归一 + q 缩放）、`hm_gdn_gate`（`ssm_a*softplus(alpha+dt)` 衰减与 beta）、
  `hm_gdn_step`（每 v-head 一个工作组：衰减、`sk=Sᵀk`、delta 更新与输出累积、输出 RMSNorm×
  ssm_norm×sigmoid(z)，全在设备显存内的 `[hv,S,S]` 状态上完成）。
- MoE：`hm_act_routed`（路由专家 SiLU*up）、`hm_silu_mul_bf16`（共享专家）、`hm_dot_gate`
  （共享专家门 `sigmoid(dot(x,gil))`）、`hm_moe_combine`（共享+路由加权合并 bf16）。
- PLE：`hm_ple_prep`（key/query 分组 RMSNorm + bf16）、`hm_ple_gate`（gate-value）、
  `hm_ple_norm`、`hm_ple_commit`（3 抽头膨胀卷积 + SiLU + gated 残差写入 r、状态环写入）。
- 辅助：`hm_zero`（会话状态清零）、`hm_bf16_round`。
- 数值对拍：GEMV 六种格式 rel_l2 ≤ 4.3e-7（`gpu_kernels_check` PASS）；端到端与 CPU 参考
  逐层 trace L0–L3 完全一致（L4 起偶发 bf16 舍入边界差异，与旧引擎行为一致），top-6 候选
  与排序一致。

**引擎**（`haomana-engine/src/gpu.rs`）：
- 稠密权重 1.92 GiB 一次上传常驻；激活（r/xn/xq/lo/gate/mixed/block_out/qkv/z/gy/gu/acts/
  downs 等）、GDN 状态（30 层 conv 环 + 30×2 MiB 的 `[32,128,128]` 递推状态，共约 63 MiB）与
  PLE 状态环（288 KiB）全部常驻显存。会话首次使用/重建（`Session::gpu_tag` 变化）时用
  `hm_zero` 内核清零设备状态。
- 设备流水线：一层内 GR 读 → GDN 递推 → GR 写 → GR 读 → MoE(shard/路由/合并) → GR 写
  全在设备上连续执行；主机只在需要控制流数据处同步——每层一次取 256 个 router logits
  （选专家），以及 token 末取 1 MB logits。每 token 主机同步从旧版约 400 次降到约 75 次
  （40 次 MoE router + 10 层 QSA 主机路径 + PLE/最终）。
- MoE 专家总重 17 GiB：显存缓存 3328 槽 × 1.62 MiB（5.28 GiB，clock 淘汰，权重布局
  `[gate|up|down]`）；未命中从 mmap 并行拷入 pinned 暂存区（12.8 MB）再 14 GB/s H2D。
- **WDDM 驻留坑**：显存用满超过 ~7.5 GiB 后驱动会把稠密权重（尤其 417 MB Q6_K lm_head）
  换出到共享系统内存，实测 head GEMV 从 4.4 ms 恶化到 26 ms/token；缓存容量改为按预算
  （总常驻 ~7.2 GiB，3328 槽）计算，并实测全槽位写脏后仍保持 4.4 ms。
- QSA attention/indexer 与 PLE 表行 3-gram 查找仍在 host（QSA 约 5 ms/token，PLE 表行
  gather 约 0.1 ms）；PLE 的投影/归约/卷积已迁到 GPU，不再产生主机同步。

**实测（B570 10 GB，release）**：
| 指标 | CPU 参考引擎 | GPU 引擎（旧） | GPU 引擎（本轮内核集） |
|---|---|---|---|
| 解码速度 | ~500 ms/token | ~95 ms/token | **~88–92 ms/token**（稳态 0.088–0.092 s） |
| 分段（设备时间戳） | — | moe 42–57 / gr 18 / gdn 18 / qsa 4–5 / head 5 ms | moe ~40–53 / gr ~14 / gdn ~11 / qsa ~5 / head ~4.3 / ple <0.3 ms |
| `smoke_api.py` | PASS | PASS | **PASS**（warm TTFT 2.1–2.7 s，32 块，块间隔中位 ~62–80 ms） |
| `test_crash_recovery.py` | PASS | PASS | **PASS**（杀引擎后 1.11 s 收到错误帧且先于 [DONE]→resident=False→重启 restarts 1→2，回复「收到」） |
| `test_session.py --rounds 20` | 未过（12 s 门限） | PASS | **PASS**（20 轮 TTFT 2.8–4.4 s，取消后 1.7–2.5 s 收到「收到」） |

**前缀复用**：`haomana-native` 在循环模式保存上一个请求的完整状态（GDN 状态、QSA KV/原始键、
PLE 环、token 历史）。新请求编码后若与缓存 token 历史完全同前缀，则从断点续算，只 prefill
新增后缀（20 轮会话里每轮 prefill 约 18–30 token）。若助手回复重新分词后与缓存不一致则
自动回退全量重算。

## 已知限制 / 下一步

- QSA（10 层）仍在 host：QSA 投影/注意力/indexer 约 5 ms/token，是下一批可搬到 GPU 的
  剩余路径（含 KV cache 设备化与 indexer top-k）。
- MoE 未命中专家 staging 的主机侧 mmap→pinned 拷贝约 0.5 ms/层（40 层共 ~20 ms），受限于
  G: 盘随机读 ~1.3 GB/s 与页错误开销；可尝试主机侧专家二级缓存 / 与 H2D 流水重叠。
- 计算内核之间保留 `zeCommandListAppendBarrier`：单项依赖 200 次对比测试通过，但批量去掉
  后完整模型输出错误，未再定位到具体哪条依赖，因此保留全部依赖 barrier；拷贝↔计算引擎之间
  更必须加 barrier。
- 专家缓存命中率随负载变化（短测 ~55–65%）；增大显存缓存会触发 WDDM 换出，反而更慢。
- `api_server.py` 的 `execv` 转发在 Windows 上会留下 Rust 服务进程（Python 子进程句柄退出后
  `terminate()` 杀不到新进程），跑验收脚本后建议 `taskkill /F /IM haomana-server.exe /IM
  haomana-native.exe` 清理。
- 环境变量：`HAOMANA_GPU=1` 启用 GPU 后端；`HAOMANA_TRACE=1` 逐层打印 hidden 校验；
  `HAOMANA_PROFILE=1` 分阶段计时（会插入同步）；`HAOMANA_SEG=1` 设备时间戳分段统计；
  `HAOMANA_NO_WARMUP=1` 跳过启动预热前向。
