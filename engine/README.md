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
    src/haomana.cl               GPU 内核集：量化 GEMV（6 种）+ GR/GDN/MoE/PLE + QSA/indexer/attention 内核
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
      src/gpu.rs                 GPU 引擎：设备常驻权重/激活/GDN 状态/QSA KV 缓存 + 专家显存缓存 + 融合命令流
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
- QSA / indexer / attention：`hm_qsa_norm_rope`（每头加权 RMSNorm + NEOX 部分 RoPE；`src_stride`
  支持 Q 工程读取 `[q | gate]` 的前半段，`gamma`/`inv_freq` 常驻显存）、`hm_qsa_pool_block`
  （每 4 token 块均值 → RMSNorm → RoPE，写入 pooled 缓存）、`hm_qsa_idx_score`（每块得分
  `sum_h max(dot(q_idx_h, key), 0)`，含 spare dead key）、`hm_qsa_attn`（GQA 16 头 × 64 线
  程：连续/ID gather 两种模式、在线两遍 softmax、gate×sigmoid、bf16 输出）。
- 辅助：`hm_zero`（会话状态清零）、`hm_bf16_round`。
- 数值对拍：GEMV 六种格式 rel_l2 ≤ 4.3e-7（`gpu_kernels_check` PASS）；端到端与 CPU 参考
  逐层 trace L0–L3 完全一致（L4 起偶发 bf16 舍入边界差异，与旧引擎行为一致），top-6 候选
  与排序一致（logits max_abs 0.805）。

**引擎**（`haomana-engine/src/gpu.rs`）：
- 稠密权重 1.92 GiB 一次上传常驻；激活（r/xn/xq/lo/gate/mixed/block_out/qkv/z/gy/gu/acts/
  downs 等）、GDN 状态（30 层 conv 环 + 30×2 MiB 的 `[32,128,128]` 递推状态，共约 63 MiB）与
  PLE 状态环（288 KiB）全部常驻显存。会话首次使用/重建（`Session::gpu_tag` 变化）时用
  `hm_zero` 内核清零设备状态。
- 设备流水线：一层内 GR 读 → GDN 递推或 QSA 注意力 → GR 写 → GR 读 → MoE(shard/路由/
  合并) → GR 写 全在设备上连续执行；主机只在需要控制流数据处同步——每层一次取 256 个
  router logits（选专家），以及 token 末取 1 MB logits。QSA 层在上下文 ≤ indexer 宽度
  （`idx_top_k + idx_block - 1 = 2051`）时不再有任何主机同步，每 token 再少 20 次（从约
  75 次降到约 55 次）。
- QSA 设备状态：10 个 QSA 层各有设备 KV/raw 缓存（`[8192][2,256]` K/V + `[8192][128]`
  raw + 2048 块 pooled + dead key）= 37 MiB/层，共约 370 MiB；注意力 logits 暂存
  `[16][8192]` 0.5 MiB。会话内按 token 追加；新会话由 `pos==0` 重写槽位并在第 0 个 token
  重算 dead key，无需清零。上下文超过 2051 时走 indexer 选择分支：设备算全部块得分 →
  D2H `n_bid+1` 个块分（≤8 KiB）→ host 按参考比较器选 `width_cap` 个 cell（同分取小索引）
  → 上传升序 ids → 设备 attention gather。
- MoE 专家总重 17 GiB：显存缓存 3072 槽 × 1.62 MiB（4.88 GiB，clock 淘汰，权重布局
  `[gate|up|down]`）；未命中从 mmap 并行拷入 pinned 暂存区（13 MB）再 14 GB/s H2D。
- **WDDM 驻留坑**：显存用满超过 ~7.5 GiB 后驱动会把稠密权重（尤其 417 MB Q6_K lm_head）
  换出到共享系统内存，实测 head GEMV 从 4.4 ms 恶化到 26 ms/token；缓存容量按总预算
  7130 MiB（已扣 QSA KV 370 MiB；稠密 1.92 + 缓存 4.88 + 状态/工作区 ≈7.3 GiB）计算，
  head 保持 4.3–4.6 ms。
- PLE 表行 3-gram 查找仍在 host（约 0.1 ms）；PLE 投影/归约/卷积已在 GPU。

**实测（B570 10 GB，release）**：
| 指标 | CPU 参考引擎 | GPU 引擎（旧） | GPU 引擎（GR/GDN/PLE 内核集） | GPU 引擎（QSA 迁 GPU 后） |
|---|---|---|---|---|
| 解码速度 | ~500 ms/token | ~95 ms/token | ~88–92 ms/token | **~78–79 ms/token**（15 decode token 热态） |
| 分段（设备时间戳） | — | moe 42–57 / gr 18 / gdn 18 / qsa 4–5 / head 5 ms | moe ~40–53 / gr ~14 / gdn ~11 / qsa ~5 / head ~4.3 / ple <0.3 ms | gr1 7.0–7.4 / gdn 11.2–12.0 / **qsa 3.7–4.4** / gr2 6.7–7.4 / moe 40–53 / head 4.3–4.6 ms |
| `smoke_api.py` | PASS | PASS | PASS（warm TTFT 2.1–2.7 s，块间隔中位 ~62–80 ms） | **PASS**（warm TTFT 1.90 s，32 块，块间隔中位 54.3 ms） |
| `test_crash_recovery.py` | PASS | PASS | PASS（1.11 s 错误帧先于 [DONE]，restarts 1→2） | **PASS**（杀引擎后 1.01 s 收到错误帧且先于 [DONE]→resident=False→restarts 1→2，回复「收到」3.39 s） |
| `test_session.py --rounds 20` | 未过（12 s 门限） | PASS | PASS（TTFT 2.8–4.4 s） | **PASS**（20 轮 TTFT 1.9–3.1 s，取消后 1.82 s 收到「收到」） |

**前缀复用**：`haomana-native` 在循环模式保存上一个请求的完整状态（GDN 状态、QSA KV/原始键、
PLE 环、token 历史）。新请求编码后若与缓存 token 历史完全同前缀，则从断点续算，只 prefill
新增后缀（20 轮会话里每轮 prefill 约 18–30 token）。若助手回复重新分词后与缓存不一致则
自动回退全量重算。


## GPU 引擎性能优化 P0–P3（2026-12-16，按 `docs/GPU引擎性能优化实施方案-P0-P3.md` 实施）

**P0 显存预算动态化 + 埋点**
- 新增 `engine/crates/haomana-engine/src/vram.rs`：手写 COM vtable 调 `CreateDXGIFactory1` →
  `IDXGIAdapter1::GetDesc1`（挑 Intel 适配器）→ `IDXGIAdapter3::QueryVideoMemoryInfo`
  （注意 vtable 里 `QueryVideoMemoryInfo` 在索引 14，前面有 2 个内容保护方法）取 `Budget/CurrentUsage`，
  `budget = min(Budget - CurrentUsage - 384 MiB, 7200 MiB)`；`HAOMANA_VRAM_BUDGET_MB` 覆盖；
  失败回退默认 6500 MiB（日志追加预算来源 env/dxgi/default）。实测本机空闲时 DXGI 预算 7200 MiB
  → 3072 槽；`head` 段保持 ≤2 ms。
- `GpuModel::load_with_ctx(trunk, ple, max_ctx)`：QSA KV/raw/pooled/logits/ids/pinned_scores 全部按
  实际 `max_ctx`（钳制 256..65536）分配；`load()` 仍用 8192。`haomana-native` 解析 `-s/--max-seq`
  （原先丢弃）传给 `load_with_ctx`，服务端 `-s ctx` 直接生效。
- `HAOMANA_STATS=1`：`PerfCounters` 汇总每 token 的命中/未命中、miss 字节、staging 拷贝 ns、
  H2D 入队 ns、CPU 专家 ns、launch/barrier 数、设备分段时间戳；`gpu_gen` 结束与
  `haomana-native` 每请求结束向 stderr 打印一行 `[gpu-stats] {...}`；`HAOMANA_STATS_VERBOSE=1`
  每 token 一行 `[gpu-stats-t]`。关闭时无输出、无计时开销。

**P1 GEMV v2 + 批处理融合**
- `haomana.cl` 新增 6 个 v2 GEMV（`hm_gemv_{bf16,q8_0,q4_k,q5_k,q6_k,iq4_xs}_v2`）：1 warp/输出行、
  256 线程 workgroup 处理最多 32 行（4 批×8 行，按 `gridDim*8` 跨步，小 N 保持并行度），激活 x
  按 2048 元素 tile 缓存在 local memory；Q8_0（34B 块）/Q6_K（210B 块）/IQ4_XS 行先以 16B 对齐
  合并 load 暂存 local 再解码；`flags` bit0 = 输出融合 bf16 舍入（GDN out_proj、QSA o_proj 用它
  省掉 `hm_bf16_round`），bit1 = 融合 `bf16(silu(v*aux))`（GR down）。`HAOMANA_GEMV_V1=1` 回退 v1；
  N<64 的小矩阵（hc inject N=4、alpha/beta N=32）自动走 v1（延迟更低）。
- P1.2 融合：`hm_gemv_batch`（每层静态描述符，`grid.y` = 描述符下标；GDN qkv+z+alpha+beta、
  QSA q/k/v/iq/ik、GR down+inject、MoE router+shared gate/up 各 1 次 launch；QSA K/V/raw 用
  `y_pos_stride*pos` 直写缓存槽）、`hm_moe_gu_routed_v2`（topk 专家 gate/up 一次 launch，
  IQ4_XS 暂存 local）、`hm_moe_down_routed_v2`（路由 down Q4_K 4 行/warp×8 lane/行 + 共享 down
  Q8_0 一次 launch）、`hm_moe_act_all`（路由/共享 SiLU*up + dot_gate 一次）、`hm_moe_combine_v2`、
  `hm_gr_norm_w`（把上一次 GR 写回 r 融合进下一次读的 norm）、`hm_gdn_conv_gate`、
  `hm_gdn_step3`（256 线程/v-head，内联 q/k L2 归一，去掉独立 l2 内核）、`hm_qsa_norm_rope_m`
  （K/Q/IQ norm+RoPE、pos0 dead key、indexer 块池化一次 launch）。
- 实测 launch/barrier：2313/963 → **约 690/734 每 token**（目标 ≤600/≤700 接近；barrier 达标）。

**P2 CPU 专家 + 选择性入缓存**
- 新增 `engine/crates/haomana-engine/src/cpu_gemv.rs`：手写 AVX2+FMA intrinsics（`is_x86_feature_detected!`
  运行时检测 + 标量回退）实现 IQ4_XS / Q4_K 行点积与 GEMV；单测与 `dequant_row`+dot 参考对比
  rel < 1e-5（PASS）。
- `moe_layer_dev`：wave1 后一次同步同时取 router logits 与 `mixed` 副本；命中专家（h 个）按
  `[gate(h)|up(h)]` 压缩布局由 GPU 算，未命中专家用 rayon 一次并行覆盖全部 miss 行
  （gate/up 并行 → act 串行/并行 → down 并行 → 加权求和 partial）在 host 算，与 GPU 计算重叠，
  `hm_moe_combine_v2` 合并共享+命中+CPU partial。`HAOMANA_CPU_EXPERT=0` 回退旧 streaming 路径
  （warmup 与回退共用 `resolve_experts_stream`）。
- 缓存准入：`heat[layer][e]`（u16，每 32 token 衰减 `>>=1`）；仅当 `heat >= HAOMANA_CACHE_ADMIT`
  （默认 2）、每 token 准入预算 `HAOMANA_CACHE_ADMIT_MAX`（**默认 64**；方案基线 16，实测 40 token
  平均命中率 16→26.6%、64→65.3%，稳态 64 下 ~87–90%）、有可驱逐槽位时才换入；准入专家本 token
  仍走 CPU，token 末尾（head 之后、最终 sync 之前，先加 barrier）统一 mmap→pinned 并行拷贝 +
  H2D 填充。

**P3 路由 trace + 离线模拟**
- `HAOMANA_ROUTE_TRACE=<path>`：每个 token 每层把 topk 个专家 id（u8，路由顺序）写入文件
  （40×8=320 B/token，CPU 侧零 GPU 开销）。
- `engine/tools/route_sim.py`：回放 trace 对比 clock LRU（原 streaming）、全局/按层 LRU、
  P2 heat 准入、按层配额+热度钉住（pin_ratio 0.1–0.4、decay 0.95–0.99、重排 64/256）等策略，
  输出 hit_rate / miss/token / evictions per 1k / admits per token。
  520 token（temp 0.7）trace 结果（skip 32 预热）：streaming 86.27%/44.0 miss/tok/37.7k evict；
  lru_global 89.74%/32.8/26.6k；P2 heat_admit(thr=2,budget=64) 84.56%/49.4/**11.5k** evict/
  17.6 admit（H2D 减少 2.5 倍）；按层配额+钉住最好 85.37%（pin 0.4）仅 +0.8pt 且 admit 28.9/tok，
  收益不足以抵消复杂度 → 保持 P2 准入策略不启用钉住。真机同 trace `HAOMANA_STATS` 命中率
  87.17% vs 模拟 84.74%（差值来自 warmup 预热 token 已填充缓存）。

**新增环境变量**：`HAOMANA_VRAM_BUDGET_MB`、`HAOMANA_STATS`、`HAOMANA_STATS_VERBOSE`、
`HAOMANA_GEMV_V1`、`HAOMANA_CPU_EXPERT`、`HAOMANA_CACHE_ADMIT`、`HAOMANA_CACHE_ADMIT_MAX`、
`HAOMANA_ROUTE_TRACE`、`HAOMANA_DXGI_DEBUG`（DXGI 查询调试打印）。

**实测（B570 10 GB，release，固定 prompt `9419,11,353,2688` greedy）**：
| 指标 | 基线（P0 前） | +P0 | +P1.1 | +P1.2/step3 | +P2/P3（稳态） |
|---|---|---|---|---|---|
| token_ms（7 token 平均） | 88.9 | 88.9 | 81.5 | 70.3→(73) | **~39–45**（80 token 稳态 39–44；523 token 平均 44.7） |
| dense 段（gr1+gdn+qsa+grw+gr2+grw2） | 30.8 | 30.8 | 21.0 | 17.4 | 17.9–18.8 |
| 分段 gr1 / gdn / qsa / gr2 / moe / head (ms) | 7.35/11.51/3.76/6.99/52.1/4.60 | 同左 | 4.69/8.73/2.05/4.26/57.3/1.95 | 4.70/6.03/2.12/4.44/50.0/1.92 | 4.8–4.9/6.0–6.5/2.1–2.7/4.5/15–19/1.9 |
| launches / barriers per token | 2353.6 / 1003.1 | 2353.6 / 1003.1 | 2313.6 / 963.1 | 699.7 / 733.1 | 691 / 734 |
| 专家缓存命中率（稳态） | 60%（短测） | 60% | 60% | 60% | **87–90%**（523 token 全程 87.2%） |
| staging ms / H2D ms（稳态） | 22.8 / 1.28 | 22.8 / 1.28 | 26.8 / 1.2 | 21.1 / 1.18 | **1.5–2.5 / 0.1–0.2**（准入填充期 10ms/109MB） |
| cpu_ms（稳态） | — | — | — | — | ~0.6–1.1 ms/层按 miss 数（1 miss≈0.08 ms） |

**GEMV 微基准（`gemv_bench`，20 次中位，真实 GGUF 张量）**：
| 形状 | v1 ms / GB/s | v2 ms / GB/s | rel_l2 |
|---|---|---|---|
| Q6_K head 248320×2048 | 4.56 / 91.5 | **1.82 / 229** | 2.7e-7 |
| Q5_K 8192×2048 (gdn qkv) | 0.076 / 153 | **0.057–0.060 / 192–202** | 3.2e-7 |
| Q8_0 8192×2048 (q_proj) | 0.198 / 90 | **0.080–0.088 / 203–224** | 3.1e-7 |
| Q8_0 256×8192 (hc down) | 0.034 / 65 | 0.024 / 94 | 6.7e-7 |
| Q8_0 8192×256 (hc up) | 0.035 / 63 | 0.029 / 76 | 1.7e-7 |
| BF16 512×2048 (indexer q) | 0.011 / 196 | 0.010 / 210 | 3.3e-7 |
| IQ4_XS 512×2048 (expert) | 0.014 / 40 | 0.013 / 43 | 3.0e-7 |
| Q4_K 2048×512 (expert) | 0.017 / 34 | 0.016 / 37 | 1.7e-7 |
| 小 N=4/32 Q8_0 | 0.011 / 0.007 | 0.020 / 0.011（自动回退 v1） | — |
| Q6_K 256×8192 | 0.109 | 0.049 | 1.5e-7 |
- `gpu_kernels_check` 6 格式 v1+v2 全 PASS（rel_l2 ≤ 4.2e-7）；`batch_check` 6 格式 + flags
  bit0/bit1 + y_pos_stride + 多描述符（含 QSA 5 描述符）全 PASS；`cargo test --workspace --release`
  全 PASS（含 cpu_gemv 2 项）。

**验收脚本（Rust 服务 + `HAOMANA_GPU=1`，release）**：
- `smoke_api.py` **PASS**（warm TTFT 994 ms，32 块，块间隔中位 32.2 ms）。
- `test_crash_recovery.py` **PASS**（杀引擎后 991 ms 收到错误帧且先于 [DONE] → resident=False →
  restarts 1→2，重启后 3.5 s 答「收到」）。
- `test_session.py --rounds 20` **PASS**（20 轮 TTFT 1.54–1.82 s < 12 s，取消后 1.13 s 返回「收到」，
  resident 保持）。

**实现坑记录**：
- 在当前驱动/ocloc 下，**从设备端结构体读出的 ulong 直接转成写入指针**（`(float*)d.y`）会在部分
  USM 设备分配上触发 device lost（`0x70000001`）；同一地址作为 kernel 参数传入或用于读都正常。
  `hm_gemv_batch` 因此把 y 指针作为 8 个 kernel 参数传入，结构体只保留元数据与读指针。
- `half` 在 OpenCL 内核里是保留字（`hm_gdn_step3`/`hm_gemv_q6_k_v2` 变量已改名）。
- IQ4_XS 的 KVALUES 表用 `__constant` 动态下标会串行化，改为 local memory 表（`hm_kv4f` 拷到
  `__local float kv[16]`）。
- Q8_0/Q6_K/IQ4_XS 行暂存 local 用对齐 16B load，行长度均为 16 的倍数（K=256 的 Q6_K 210B 块
  走字节拷贝分支）。
- P2 CPU 归约顺序与参考 `moe_layer` 有差异（partial 按 miss 顺序加权求和后再与 GPU 和合并，
  参考按 sel 顺序逐项加）；对拍 baseline logits max_abs 0.477、argmax/top-8 一致、4 token greedy
  序列一致（baseline 与 CPU oracle 本身 max_abs 0.805）。

## 已知限制 / 下一步

- QSA 设备 KV/raw 缓存固定按 8192 token 分配（与服务默认 `--ctx 8192` 匹配）；更长的上下文
  会报错（需扩大 `QSA_MAX_CTX`，每 +1024 token 约 +46 MiB 显存，需同步下调专家缓存预算）。
- 当上下文 > 2051 进入 indexer 选择分支时，块得分的 D2H 与 host top-k 仍会产生每层一次
  同步；且 top-k 是离散选择，层间 hidden 的 bf16 舍入差异可能让近并列块在 GPU 与 CPU 间
  翻转（真实 `idx_top_k=2048` 下 2051 个 cell 中仅边界 1 个块受影响；已用
  `HAOMANA_IDX_TOPK=8` 强制小宽度验证选择/注意力路径）。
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
  `HAOMANA_NO_WARMUP=1` 跳过启动预热前向；`HAOMANA_IDX_TOPK=N` 覆盖 indexer `top_k`
  （同时作用于 CPU oracle 与 GPU，用于在短上下文强制触发选择分支测试）。
