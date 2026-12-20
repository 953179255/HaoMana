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

`build.bat` 默认用 `%ProgramFiles(x86)%` 下的 MSVC 14.50.35717 与 `%HAOMANA_SDK%`（未设置时自动探测 `<盘>:\Windows Kits\10`，再回退 `%ProgramFiles(x86)%\Windows Kits\10`）；
换机器时改脚本顶部几个变量或设 `HAOMANA_SDK` 即可。Bash 里 Git 自带的 `link.exe` 会抢先，构建请走 `build.bat`。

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
  （**默认 1**，旧默认 2 需等专家第二次被选中才换入）、每 token 准入预算
  `HAOMANA_CACHE_ADMIT_MAX`（**默认 128**，旧默认 64）、有可驱逐槽位时才换入；准入专家本 token
  仍走 CPU，token 末尾（head 之后、最终 sync 之前，先加 barrier）统一 mmap→pinned 并行拷贝 +
  H2D 填充。更积极准入让 3072 槽缓存前几 token 就预热：45 token 贪心命中率 65.9%→79.9%、
  `cpu_ms` 17.0→8.2 ms/tok（`stage_ms` 1.8→5.8 ms/tok，净收益约 4–5 ms/tok）。
  加载时还会在首次 forward 前对 host_pool→VRAM 拷一次 1 个槽：该驱动首次从 8 GiB pinned 池
  做 DMA 会有一次 ~220 ms 停顿（原本落在第一次换入专家的 token 上），预热后首 token 恢复正常。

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

## 预填充批量化（2026-12-16）

**目标**：压缩长 prompt 的 TTFT（此前逐 token `forward_token`，每 token 必读 1.92 GiB 稠密权重）。

- **内核（`kernels/src/haomana.cl`）**：新增多 token GEMV `hm_gemv_bf16_mt` /
  `hm_gemv_q8_0_mt` / `hm_gemv_q5_k_mt` 与 `hm_gr_up_mix_mt`，一次读权重行同时算
  `M<=4` 个 token 的激活（`x`/`y` 按 token stride 布局，flags/aux 语义与 v2 相同）。
  内核名已加入 `KERNEL_NAMES` 并重新生成 `prebuilt/haomana_bmg.bin`。
- **引擎（`gpu.rs`）**：
  - 新增 `GpuModel::prefill_tokens(&mut Session, &[i32])`：按 `PREFILL_MAX_BATCH=4`
    分块做 **层主序** 前向（同一层内 GR/GDN/QSA/MoE 的稠密投影一次处理 4 个 token），
    仅对块内最后一个 token 计算 out_hc + lm_head，其余 token 跳过 head。
  - 为 4 个 token 复用同一 `Ws` 布局，放在一块连续设备 arena（字段按 16 float 对齐，
    共享 `logits`/`qsa_logits`/`qsa_scores`/`qsa_ids`/`ple_ring`），由 `ws_view(b)` 生成切片视图。
  - GDN 递推（conv + delta-rule step）与 QSA attention/indexer 评分/选块仍按 token
    顺序逐 token 执行（状态有跨 token 依赖），MoE 路由/专家计算/combine 也按 token 顺序；
    路由、共享专家 gate/up、GR down/inject/up-mix、GDN 投影/out、QSA q/k/v 投影、
    PLE 投影等稠密矩阵乘全部跨 token 批量。
  - **数值一致性**：BF16 稠密投影（router、indexer iq/ik）与 PLE 使用按 slot 预生成的
    `BatchDesc` 走同一个 `hm_gemv_batch` 内核（避免 v2/mt 的 FMA 舍入差），多 token
    Q8_0/Q5_K mt 内核与 v2/batch 逐位一致 —— `HAOMANA_CPU_EXPERT=0` 下批处理与逐 token
    路径的 logits 实测 **max_abs=0.0**；默认 CPU 专家路径因缓存准入/命中顺序不同产生
    与既往 P2 同量级的数值漂移（顶层候选集与 argmax 一致），贪心后续 token 在近并列处可能不同。
  - `HAOMANA_PREFILL_BATCH=N`：1..4（默认 4）；`=1` 或 `HAOMANA_TRACE=1` 回退逐 token 路径。
    `haomana-native` 的前缀复用后缀与 `gpu_gen` 的 `--prompt`/`--tokens` 均走批处理。
- **实测（B570 10 GB，release，`gpu_gen --prompt` 265 token，CPU 专家默认路径）**：
  | 项 | 逐 token（`HAOMANA_PREFILL_BATCH=1`） | 批处理（默认） |
  |---|---|---|
  | prefill 总耗时 | 10.56 s（39.8 ms/tok） | **7.20 s（27.2 ms/tok，1.47×）** |
  | 其余 | 单 token 解码基准不变：45 token 45.3 ms/tok、输出逐字一致（`tokens` 45 / hit 65.78%） | |
  - 稠密段落已从 13.7 ms/tok 压到约 3.4 ms/tok（4 token 共享权重读的 4× 收益基本兑现），
    剩余耗时主要是 MoE 专家取数/CPU 计算（~10.6 ms/tok）、H2D（~1.7 ms/tok）与逐 token
    的 MoE 路由同步/小内核开销；继续压 TTFT 需要跨 token 合并 MoE 专家（去重/批量 GEMV）
    与路由同步批处理。
- **诊断**：新增 `examples/mt_check.rs`（mt 内核 vs v2/batch 对拍，实测全部逐位一致）；
  重新生成内核后须 `build_kernels.bat` 再重编 Rust。
- **验证**：`gpu_kernels_check` PASS、`batch_check` PASS、`cargo test -p haomana-engine --lib`
  3/3 PASS；`smoke_api.py`（warm TTFT 588 ms，块间隔中位 24.9 ms）/`test_crash_recovery.py`/
  `test_session.py --rounds 20` 全 PASS。

## MTP 草稿层 + 投机 verify + 状态回滚（2026-12-16）

- **草稿层（`crates/haomana-engine/src/gpu/mtp.rs`，新文件）**：读取本机 `mtp-rt/`
  （`dense.bin/txt` Q8_0/BF16/F32 + `experts.bin/txt` 256 个 IQ 原生 Q8_0 专家 blob），
  在显存常驻全部权重（约 1043 MiB：dense 69 MiB + experts 855 MiB + KV/快照/工作区）。
  草稿单元 i 用主模型最终 residual R_i + token i+1 在 RoPE 位置 i 做一层前向（embedding/fc →
  attention HC → 自有 K/V 的 dense QSA attention → MLP HC → MoE(top-8 + 共享专家) →
  最终 mixer → 主模型 Q6_K head argmax），输出 token 即位置 i+2 的草稿，自身 residual 串下一草稿步。
  主模型 prefill 时顺带填充 prompt 内的 K/V cell（`mtp_prefill_begin/after`），最后一个 prompt
  token 的 cell 在首轮草稿中写入（front 阶段只做 K/V，不接受 attention/MLP/head 计算）。
- **新内核（`kernels/src/haomana.cl`，已加入 `KERNEL_NAMES` 并重编 `prebuilt/haomana_bmg.bin`）**：
  - `hm_gr_up_mix` / `hm_gr_up_mix_mt` 增加 BF16（ty=30, K=256）分支（MTP HC up 权重为 bf16）；
  - `hm_gemv_q6_k_mt`：Q6_K 多 token head（verify 窗口一次读 417 MB head 权重量化权重，实测与
    `hm_gemv_q6_k_v2` 逐位一致）；
  - `hm_mtp_moe_q8_gu` / `hm_mtp_moe_q8_down`：MTP 256 常驻 Q8_0 专家的路由 gate/up 与
    down+共享专家 down；`hm_argmax_rows`（设备端逐行贪心 argmax，平局取小下标，省去 2.4 MB D2H）；
    `hm_add_streams`（h2 + e2 广播合并）。
  - `haomana-kernels-l0` 新增 `L0Backend::copy_d2d_async`（`zeCommandListAppendMemoryCopy` 设备到设备）。
- **verify + 回滚（`gpu.rs::verify_chunk` / `gpu/mtp.rs::spec_step`）**：
  - 主模型用既有层主序 4-token 批量路径处理 verify 窗口（`[pending, d1, ..., d_m]`，窗口 ≤4）；
    每行在设备端做 out_hc + Q6_K head + `hm_argmax_rows`，主机仅取回 m 个 u32 argmax。
  - 窗口处理中按前缀把 GDN 的 conv_state/ssm state（30 层）与 PLE ring 以 D2D 拷贝写入快照槽
    （每个前缀一份，最多 `max_drafts` 份 = 125 MiB @ drafts=2）；接受数 a < m 时整槽 D2D 回滚，
    QSA KV/raw/pooled 由重放覆盖，无需快照；MTP 自有 KV 由 catch-up front cell 重写。
  - 接受前缀后用 `wsbs[a].r` 作为下一轮草稿起点 residual（`spec_r`），并把接受行的真正主模型
    residual 回填 MTP K/V（catch-up front-only cell）。
  - 仅支持贪心（`temp<=0`）；非贪心仍走原逐 token 解码。
- **接入**：`gpu_gen` 新增 `--mtp` / `--mtp-dir` / `--mtp-drafts N`；`haomana-native` 读取
  `HAOMANA_MTP=1` / `HAOMANA_MTP_DIR`（服务端遗留的 `--mtp` 开关默认不加载 MTP，
  避免非贪心请求白付 1 GiB 显存与缓存槽损失；`HAOMANA_MTP=0` 可显式关闭）。
  `HAOMANA_MTP_DRAFTS=1..3`（默认 1，即 2-token verify 窗口；实测比 2 草稿更快）；诊断：`HAOMANA_MTP_DEBUG=1` 每轮接受明细、
  `HAOMANA_MTP_TIMING=1` draft/verify/commit 分段耗时（会插入同步，仅诊断）。
- **验证**：
  - 新增内核对拍：`mt_check` 追加 Q6_K mt vs v2 `max_abs=0.0`、bf16 `gr_up_mix(_mt)` 与
    CPU 参考一致、`argmax_rows` 平局取小下标、`add_streams` `max_abs=0.0`，全部通过；
    `gpu_kernels_check` PASS、`batch_check` PASS、`cargo test -p haomana-engine --lib` 3/3 PASS。
  - **贪心输出对拍**：`HAOMANA_CPU_EXPERT=0` 下 `gpu_gen --tokens 9419 --max-new 40` 与
    `--prompt "Explain briefly why the sky is blue." --max-new 30` 的 MTP 输出与普通逐 token
    解码 **逐 token 完全一致**（含多次拒绝回滚）；默认 CPU 专家路径因 GPU/CPU 专家拆分随
    缓存顺序变化仍有近并列 token 漂移（与既有 prefill 批处理漂移同源；本轮 30/80 token 实测一致，
    但 1-token prompt 早期曾出现 use→make 的已知漂移）。
  - 服务验收：`smoke_api.py` / `test_crash_recovery.py` / `test_session.py --rounds 20`
    默认（MTP 关）全 PASS；`HAOMANA_MTP=1` 下 `smoke_api.py` 也 PASS（33 prompt token 答对 9+4=13）。
- **实测与现状（B570 10 GB，release，`gpu_gen --prompt "Explain briefly why the sky is blue." --max-new 80 --greedy`）**：
  | 配置 | decode | 接受/轮 | 说明 |
  |---|---|---|---|
  | 普通逐 token（默认 CPU 专家） | 4.17 s（79 tok，53 ms/tok） | – | 命中 71.1% |
  | MTP drafts=2 | 4.45 s（80 tok，56 ms/tok） | 80 tok / 33 轮 = 2.42 | draft ~11.7 ms/轮，verify 3 行 ~122 ms |
  | MTP drafts=1 | 4.32 s（80 tok，54 ms/tok） | 80 tok / 44 轮 = 1.82 | draft ~5.5 ms/轮 |
  - 当前 MTP 尚未跑赢普通解码（约慢 2–6%）：主因 verify 窗口里 **MoE 仍按 token 顺序串行**
    （cpu_ms 占比最大，3 行 verify 只比 3 次普通 decode 省去稠密 6–8 ms/行），且 MTP 常驻
    1.04 GiB 显存使主专家缓存槽从 3072 降到 2304；草稿侧每步还要读一次 417 MB Q6_K head。
    下一步应做「verify 窗口跨 token 合并 MoE（router 一次同步、专家去重/批量 GEMV、CPU miss 合并）」
    与可选的 MTP 专家主机驻留/更小 draft head；在此之前保持 MTP 默认关闭（opt-in）。
- **后续：verify 窗口跨 token 合并 MoE（2026-12-16）**：
  - `gpu.rs::moe_layer_mt`：prefill/verify 窗口（≤4 token）的 MoE 合并——每层一次
    router logits + mixed 的 D2H/一次 host sync（原每 token 一次），host 侧批量 softmax/top-k；
    按 token 顺序保持 heat/cache 准入语义；GPU 的 gu/act/down/combine 按阶段批量 launch
    （barrier 从每 token 一组降到每阶段一组）；命中专家 bases/weights 上传用按 slot 分离的
    pinned 缓冲；CPU miss 计算与 GPU routed 内核全面重叠；接受专家（inflight，直到 chunk 结束
    才可用）的 DMA 推迟到阶段末尾，避免其 barrier 阻塞 GPU 内核。
  - `flush_staging`：pinned 暂存成为默认路径（mmap→pinned rayon 拷贝 + pinned→VRAM 异步 H2D），
    并按 `pinned_exp` 容量分块（超出时 sync 后再复用）保证合并路径 pending > 64 时安全；
    原直接 mmap→VRAM 路径保留为 `HAOMANA_STAGE_DIRECT=1`。
  - 诊断/回退：`HAOMANA_MOE_LEGACY=1` 回到逐 token `moe_layer_dev_post`；
    `HAOMANA_MOE_PROF=1` 每 verify chunk 输出各阶段 wall time 与 miss/hit 去重计数
    （`calls/sync/route/resolve/upload/launch/cpu/combine/gpu_routed/gpu_comb ms misses=x/y hits=x/y`，
    hit `x/y` 显示 3 token 窗口内 40% 命中专家被重复选中）；`HAOMANA_MOE_GPU_PROF=1` 额外在
    GPU 阶段插入 host sync 测 GPU routed/combine 时间。
  - 实测（B570，80 token，prompt=why sky blue，默认 CPU 专家，同一时段三次连跑）：
    普通逐 token 3.73 s（47 ms/tok）；MTP drafts=2 旧逐 token MoE 4.65 s（58 ms/tok）；
    MTP drafts=2 合并 MoE 4.26 s（**53 ms/tok，verify 路径快约 8%**），输出与普通解码
    逐 token 一致；prefill 0.59→0.58 s。`HAOMANA_CPU_EXPERT=0` 下 40 token 对拍仍逐 token 一致。
    验证阶段耗时仍以 CPU miss 计算（含 mmap 页开销）与 GPU routed 为主；下一步可做
    GPU 命中专家跨 token 共享权重的 grouped kernel（窗口内 ~40% 命中重复）、CPU miss 去重
    以及主机专家镜像/预取，目标是让 MTP 由当前慢 ~13% 转为净加速。

## 速度瓶颈排查与采样/verify 优化（2026-12-16 晚）

- **重大发现：非贪心采样每 token 对 248320 个 logits 全排序**（`haomana-native.rs::sample` 与
  `gpu_gen.rs::sample`：`Vec<usize> = (0..V)` + `sort_by`，实测 ~27.7 ms/token，占总墙钟 40%+）。
  改为 `select_nth_unstable_by(19)` 只取 top-20 再排序（`thread_local` 复用索引缓冲），
  结果与旧实现逐 token 等价（同集合/同顺序/同 rng 消耗）。
  300 token、temp=0.7、prompt "why sky is blue"：总墙钟 **20.04 s → 11.94 s**（decode 35 ms/tok，
  含采样；此前看起来的"21 tok/s"大部分是这条 host 排序开销，而非 GPU 推理）。贪心路径不变。
- **MTP verify CPU miss 跨 token 去重共享**（`gpu.rs::cpu_experts_partial_mt`）：窗口内多个 token
  选到同一未命中专家时，权重行只从 RAM 读一遍并同时计算所有选中它的 token；每层一次 rayon 派发
  （gu/act/down 三阶段），每 token 数值与单 token 路径逐位一致。`HAOMANA_MOE_PROF` 实测冷窗口
  miss 重复约 24%（717 选中 / 544 唯一，3 token）。60 token 贪心 MTP：verify 稳态 ~78 ms（cpu
  46→37 ms），decode 2.59 s（43 ms/tok），原先 ~52 ms/tok。**MTP 仍略慢于普通解码**
  （80 token：普通 38 ms/tok，drafts=1 40 ms/tok，drafts=2 42 ms/tok），保持默认关闭（opt-in）。
- **已实现但默认关闭的选项**（`HAOMANA_CACHE_LRU=1` / `HAOMANA_STAGE_PUMP=1`）：
  - 全局 LRU 专家缓存（替代 heat≥2 准入 + clock）：128 token 实测命中率 75.3%→81.4%，CPU miss
    14.3→7.0 ms，但更多准入使 stage 3.0→7.9 ms，总耗时持平（38.5 vs 38.2 ms），且 MTP 因每 chunk
    准入膨胀变慢（4.63 s vs 3.39 s），故默认关闭。
  - 暂存泵：在下一层 GPU dense+router 窗口内把上一层的 mmap→pinned 拷贝提前，并在 router sync
    之后发 H2D。实测单 token 无收益（host 已是关键路径，CPU 无处可藏）；保留作后续 GPU 瓶颈场景
    的选项。
  - 结论：在 3072 槽、host 计算 miss 的架构下，**每次准入的拷贝/页错误成本 ≈ 一次 CPU miss 的
    计算成本**，靠调缓存策略无法显著提升；需要降低内核耗时或把 miss 计算搬到 GPU。
- **主机 pinned 直读可行性实验**（临时示例，已删除）：GPU 内核可直接读写 `zeMemAllocHost`
  分配的主机内存（`hm_bf16_round` 写入后值正确）；但 256 MiB 流式读取仅 **9.2 GB/s**
  （同测试 device 读约 400 GB/s），单专家 1.62 MiB ≈ 0.176 ms，与 CPU 热算 ~0.10–0.12 ms 相比
  并无优势（冷算 ~0.18–0.3 ms 才有优势空间），仅靠 GPU 读 pinned 替代 CPU 路径不足以提速，
  需与 CPU 并行分流才可能有收益。
- **同机对照口径**：Strata 复测报告（2026-12-13，同款 IQ4_XS + MTP）实测整段平均 **43.7 tok/s**
  （195 generated in 4654 ms），其配置为 `--stream-experts --pcie-frac 0`、专家缓存 1439 槽、
  命中率 82.8%、9.66 GiB pinned 主机镜像（启动预载 14.5 s），冷专家由 CPU AVX2 计算；AILA 的
  decode 约 25 ms/tok（~40 tok/s）。本引擎当前稳态 35–38 ms/tok（26–28 tok/s）。差距拆账
  （稳态，pos ~300）：dense 13.8 ms（有效 ~114–125 GB/s，对比设备峰值 ~400 GB/s）、MoE 17.2 ms
  （CPU miss 10.1 + stage 2.2 + GPU routed/同步/barrier 4.9）、head 2.8 ms；且 QSA attention 随
  pos 增长（pos=300 时 qsa 4.4 ms，pos<50 约 2.7 ms）。

## QSA attention 块并行 + GEMV 带宽尝试（2026-12-16 深夜）

- **QSA attention 块并行（已落地，默认启用）**：新增 `hm_qsa_attn_v2`（`kernels/src/haomana.cl`，
  已加入 `KERNEL_NAMES` 并重编 `prebuilt/haomana_bmg.bin`），替换默认的 64 线程/头版本：
  - 每头一个 256 线程工作组（原 64 线程 × 16 头 = 1024 线程 → 现 4096 线程）。
  - Phase 1 打分：一个 warp 负责一个 key cell，`float4` 向量读将 head_dim=256 的 dot 沿 32 lane
    合并（原实现每线程串行循环 d=0..255 且按 key 行跨步读，全局访存不合并）；统一迭代次数 +
    `hm_warp_sum` 保证 barrier 齐步。
  - Phase 2/3 softmax：max/exp/sum 由 256 线程分片 + 本地树归约。
  - Phase 4 输出：256 线程覆盖 d，连续读 V 行并乘 gate + bf16 舍入，内存合并。
  - 引擎 `qsa_post_proj` 用 `launch_wg(..., 256)` 启动；`HAOMANA_QSA_ATTN_OLD=1` 可回退旧内核
    （旧内核保留注册）。数值：新增 `examples/qsa_attn_check.rs` 对比旧内核/新内核/CPU 参考，
    n_sel=9/80 合成数据上 **新旧逐位一致**（与 CPU 参考 rel_l2≈5.9e-5，差异来自 bf16 边界舍入）；
    真机逐层 trace 在 L11 出现 1 个 bf16 ulp 级差（dot 归约顺序不同导致的已知 bf16 边界漂移），
    长贪心生成可能在近并列 token 上与旧内核不同（与既有 P2/prefill 批漂移同源）。
  - 实测（交替 A/B，120 token 贪心，prompt why sky blue）：新内核 4.81–4.84 s（40–41 ms/tok）
    vs 旧内核 5.13–5.17 s（43 ms/tok），**约 6.5% 提速**；300 token 运行 13.15 s vs 13.99 s
    （~6%），上下文越长收益越大（pos=306 时 qsa 段约 3.5–4.3 ms，旧版典型 4.4–6.8 ms）。
- **head/dense GEMV 带宽尝试（负结果，已回退，勿重复）**：针对 Q6_K 每块 210B 但旧 lane-8
  读 ~544B（2.6× 冗余）做了两版改法并全部数值对拍通过：
  1) 每行 superblock 协作拷入本地内存（216B 对齐块），本地 64-bit 对齐读：head GEMV
     3.80–4.15 ms（100–110 GB/s）比原 2.95 ms（141 GB/s）更慢——本地内存从 9 KB→26.5 KB/
     WG 导致占用率下降，加上每行/每块 barrier 开销。
  2) 改为每 lane 负责相邻两个 l 组、用对齐 ushort 读使每 warp 恰好读满 210B（零冗余）：
     3.85 ms（108 GB/s）仍更慢——每元素需要跨 4 个 scale 分组乘加且字节提取指令更多，
     原内核在该形状下实际是 ALU/占用率受限，而不仅是全局带宽受限。
  两版已全部回退到原 `hm_row_q6_k_lane8`（并保留 `gpu_kernels_check` 新增的
  `Q6_K 2048->256` 对拍用例）。`hm_gemv_q6_k_mt`/`hm_gemv_batch ty=14`/`hm_gr_up_mix(_mt)`
  均已恢复原路径且通过 `mt_check`/`gpu_kernels_check`。
- dense 现状拆账（层 0 fine 时间戳，µs）：`gdn.batch 91–93`（`hm_gemv_batch` 多描述符并行，
  29.4 MB 约 **323 GB/s**，已接近峰值）、`gdn.out 44–49`（Q8_0 8.9 MB ≈ 200 GB/s）、
  `gr1.down 21` / `gr1.upmix 23–25`（2.2 MB / 1.7 MB，小 N=256/8192×256，约 75–106 GB/s，
  受 grid/占用率限制）、`moe.batch1 ~20`。后续要再压 dense/head 需要改内核设计而非局部调参：
  Q6_K 用 `reqd_sub_group_size(32)` + warp shuffle 共享 ql/qh（避免本地 staging 占用率问题）、
  Q8_0/int8 向量化或 DPAS/XMX、小 N 矩阵（N=256/2048）做 split-K 或每行更多 WG 并行。
- 验证：`cargo test -p haomana-engine --lib` 3/3 PASS；`gpu_kernels_check`（含新 Q6_K 用例）、
  `batch_check`、`mt_check` 全 PASS；`HAOMANA_CPU_EXPERT=0` 下 MTP vs 普通贪心 40 token
  `MATCH=True`；服务三套 `smoke_api.py`（warm TTFT 553 ms）/`test_crash_recovery.py`/
  `test_session.py --rounds 20` 全 PASS。未 commit/push。

## 线程池默认与专家路径对照实验（2026-12-16）

- `init_default_thread_pool()`（`lib.rs`）在未设置 `RAYON_NUM_THREADS` 时把 rayon 全局池设为
  物理核数（逻辑核数 >=8 时取一半；本机 16 逻辑核 → 8 线程），可通过环境变量覆盖。实测 150 token
  解码：16 线程 37.1 ms vs 8 线程 35.0 ms（约 6%），改造后 45 token / 150 token 实测
  43.2 ms（23.1 tok/s）/ 34.8 ms（28.7 tok/s）（机器状态不同会有 35–47 ms 波动）。
- 负结果（已回退，勿重复）：把非驻留专家的 miss 全部改走 GPU 暂存槽（直接从 mmap
  `copy_h2d_async`，不使用 pinned 主机镜像）在 45 token 实测 **80.5 ms/token**（`h2d_ms` 48 ms
  搬运 172 MB，pageable mmap 直拷约 3.6 GB/s），明显慢于 CPU AVX2 路径；把 decode 暂存拷贝延后到
  token 末尾与 head GEMV 重叠也未带来总耗时收益；`HAOMANA_CACHE_ADMIT=0/1` 提高准入量反而因
  H2D 增加变慢（`admit=2, max=64` 仍最优）。

## 同机 AILA 实测对照 + 主机专家热池（2026-12-17）

- **同机 AILA 实测**（本机 B570，`../aila推理引擎/scripts/bench.py`，Qwen4-35B-A3B-BNB-NF4，
  filler=400 → prompt 7860 token，gen 48，greedy）：
  - `--engine-args --no-mtp`：decode **26.6 tok/s**（37.5 ms/tok），prefill 666 tok/s；
  - `--engine-args --mtp`：decode **36.3 tok/s**（27.6 ms/tok），prefill 641 tok/s；历史日志短生成
    24 token 时 40–45 tok/s（`tokens_per_step≈1.92–1.97` 即单草稿接受率 92–97%）。
  - 内置 DFlash2 草稿器在该模型/显卡上不可用：`--dflash` 仅 17.3 tok/s、accept_rate=0.193，
    输出错误。
  - 结论：AILA 的基线单 token 速度（37.5 ms）与本引擎（热池后 36–38 ms）基本持平；差距主要在
    **MTP 窗口效率/接受率**（我们 2-token verify ≈1.7× 单 token 且单草稿接受 ~80%，AILA ≈1.4× /
    ~95%）与 **prefill**（AILA 640–780 tok/s vs 本引擎 ~30 tok/s）、以及长上下文 QSA。
- **主机专家热池（已默认启用，`HAOMANA_HOST_POOL_MB`，默认 8192，`0` 关闭）**：
  - 新增 `crates/haomana-engine/data/hot_experts_40x256.bin`（由 `tools/trace_t0.7_520.bin`
    统计的 40×256 专家热度降序表，`HMHP` 头 + u16 `(layer<<8)|expert`）。
  - 模型加载时按热度表把前 N 个专家以 `[gate|up|down]` 连续 blob 预载到 **pinned host memory**
    （`zeMemAllocHost`，8 GiB ≈ 5041 槽，加载约 1–2 s）；CPU miss 计算直接用池内地址
    （`expert_host_bases`），准入暂存对池内专家改为 **单次 DMA 直接 pinned→VRAM**
    （`flush_staging`，省掉 CPU staging 拷贝），未入池的尾部专家仍走 mmap。
  - 实测（120 token 贪心，pool=0 vs 8192）：decode 41→36 ms/tok（**约 +12%**，26→27.5 tok/s）；
    stats 显示 cpu_ms 13.0→9.7 ms、stage_ms 2.8→~1（DMA 直拷）。输出逐 token 与 pool=0 **一致**。
  - 注意：10 GiB pinned 分配失败（`zeMemAllocHost` OOM），12 GiB 普通匿名池会因系统内存压力
    反而变慢；8 GiB pinned 可用。
- **MTP 数值对齐与注意力改进**（默认生效）：
  - 草稿层 `fc_embedding/fc_hidden` 改用 bf16 舍入后的 norm 结果（`enq/hnq`）并 bf16 舍入输出，
    `hm_add_streams` 改为 bf16 舍入（对齐 AILA/训练 bf16 语义），`o_proj` 输出 bf16 舍入；
  - 草稿层 attention 改用 `hm_qsa_attn_v2`（`HAOMANA_QSA_ATTN_OLD=1` 回退）。
  - 接受率实测（why sky blue 80 token 贪心）：drafts=2 首选接受 78–79%（无变化），重复 prompt
    88%；MTP 总速度仍略慢于普通解码（pool 8G 后 d1 40–46 ms/tok vs plain 36–38 ms/tok），保持 opt-in。
- **未成功尝试（已回退）**：把热池中的 CPU miss 按比例交给 GPU 通过 `bases` 指针直接读 pinned
  内存计算（复用 routed 内核），加速前系统失败：`flush_staging` h2d 报错 0x70000003（疑似内核
  向量化读 pinned 地址触发设备异常），已全部移除。热池 + LRU 组合也实测变慢（stage 从池拷贝
  反而只有 ~7 GB/s，72 MB 需 9.7 ms），保持默认 `HAOMANA_CACHE_LRU=0`。
- 验证：lib 单测 3/3、`gpu_kernels_check`/`batch_check`/`mt_check` PASS；pool=0 与默认 8192
  输出逐 token 一致；`HAOMANA_CPU_EXPERT=0` 下 MTP 40 token `MATCH=True`；服务三套
  （smoke warm TTFT 560 ms / crash 731 ms 答「收到」/ session 20 轮）全 PASS。未 commit/push。

## MTP verify 路径与 MoE 专家缓存优化（2026-12-17 第二轮）

- **缓存准入策略（默认改为 `HAOMANA_CACHE_ADMIT=1`、`HAOMANA_CACHE_ADMIT_MAX=128`）**：
  45 token 贪心（`--tokens 9419`）命中率 65.9%→79.9%，`cpu_ms` 17.0→8.2 ms/tok、
  `stage_ms` 1.8→5.8 ms/tok，统计平均 48→42 ms/token（21→23.8 tok/s）。输出的贪心 token
  序列与旧默认逐 token 一致。`HAOMANA_CACHE_LRU=1` / 缩小准入预算仍更慢，已验证后保持默认。
- **host_pool 首拷预热**：加载阶段在 warmup 前做一次 `host_pool -> dev_cache` 1 槽 DMA，
  消除驱动首次主机 pinned→VRAM 拷贝的 ~220 ms 一次性停顿；此前它落在首次换入专家的 token
  （旧默认是第 2 个解码 token，积极准入时是第 1 个/首 token）上，导致平均速度与 TTFT 抖动。
- **MTP verify 路径**：
  - verify_chunk 与 prefill 一样在每层调用 `stage_pump_copy`，并修复单 token 路径
    `moe_layer_dev_post` 在 pump 开启时仍无条件 `flush_staging` 的问题（默认 pump 仍关闭，
    实测开启后 stage 降到 ~3.4 ms 但 cpu 时间上升，净收益不足）。
  - 配合缓存准入，MTP verify 的 `cpu_ms` 13–19→7.5–8.7 ms/tok、命中率 67→78%；
    45 token MTP（28 轮）由 55–65 ms/tok 降到 ~50 ms/tok（verify 统计 36.8 ms/验证 token），
    但仍略慢于普通解码 42 ms/tok（接受率约 61%），默认继续关闭 `HAOMANA_MTP`。
    `HAOMANA_CPU_EXPERT=0` 下 MTP vs 普通 30 token 对拍仍 `MATCH=True`。
  - 尝试过的 Q8 多 token 共享反量化（`hm_gemv_q8_0_mt`）虽可省重复解码，但浮点舍入变化会
    在近并列 token 漂移并破坏 MTP `MATCH`，已恢复原实现。
- 验证：lib 3/3、`gpu_kernels_check`/`batch_check`/`mt_check` PASS；默认路径 MTP vs 普通 30
  token `MATCH=True`；`smoke_api.py` PASS（warm TTFT 703 ms，流式 gap 中位 24.4 ms）。未 commit/push。

## Expert-major 批量 CPU GEMV（2026-12-17，第一阶段）

- 在 `cpu_gemv.rs` 新增 **expert-major 多 token GEMV**（AVX2）：
  `gemv_iq4_xs_q8_multi` / `gemv_q4_k_q8_multi`，一个专家权重行只加载/解包一次，同时对
  最多 4 个 token 的 Q8 激活向量做点积（每个 token 的计算顺序与单 token 版本一致，逐位等价）。
- `gpu.rs::cpu_experts_partial_mt` 的 gu/down 阶段对同一专家被多个 token 选中的情况改走 multi
  版本（单 token 使用仍走原单路），覆盖 prefill 与 MTP verify 的 CPU miss 路径。
- 验证：lib 单测 3/3、`batch_check`/`gpu_kernels_check` PASS、`HAOMANA_CPU_EXPERT=0` 下
  MTP vs 普通 30 token `MATCH=True`。
- 未完成（原因）：把 `PREFILL_MAX_BATCH` 从 4 提到 8 需要把 `HM_MT_MAXM` 提到 8，同时
  `HM_MT_TILE=2048` 会使本地激活缓冲从 32KB→64KB（加 staging 超 64KB 限制）；若把 tile 降到
  1024 会改变 K>1024 权重累加顺序，导致 verify 与单 token v2 路径出现 bf16 舍入漂移、破坏
  MTP `MATCH` 一致性。因此 batch>4 / GPU expert-major GEMM（XMX 或小 tile 专用内核）留作下一阶段。
- **第二阶段（内核已落地，待接入引擎）**：新增 GPU grouped 内核（已加入 `KERNEL_NAMES` 并重编）
  - `hm_moe_gu_uses_v2(y, x_ptrs, bases, k, ff, up_off, row_bytes)`：grid.y = 每个
    (token, expert) 使用槽；每个 use 有自己的 VRAM 专家 base 与 token 输入指针，一次 launch
    覆盖整批 prefill 的所有 use；输出 `[use][2*ff]`。
  - `hm_moe_down_uses_v2(y, x_ptrs, bases, down_off, ff, n, row_bytes_down)`：同样的
    grid.y use 划分，Q4_K 32 行/WG 分块，输出 `[use][n]`。
  - `cpu_gemv` 的 multi 版本已支持 >4 token（自动按 4 个一组循环）。
  - 下一步接入：prefill batch=16/32 的持久 per-token 缓冲（r/mixed/block_out/router 等）、
    4-token 分组的稠密层调用、路由器 host 路由与 use 表构建、GPU grouped 命中专家与 CPU
    multi-x miss 并行、以及 combine/shared expert 适配。

## Prefill batch 16/32（2026-12-17，已落地）

- `PREFILL_MAX_BATCH` 4→**32**（`HAOMANA_PREFILL_BATCH` 默认 16，可设 1..32）：
  - ws arena、pinned router/mixed/bases/weights/partial 扩到 32 槽；PLE/router/qsa 索引器描述符
    表按 32 槽预建。
  - 多 token 稠密内核仍为 4-token（保持逐位数值与 verify 一致），host 侧 `launch_gemv_mt`
    与 `gr_up_mix_mt` 自动按 4-token 分组并偏移 x/y 指针；`hm_gemv_batch`（router、QSA 索引器
    iq/ik）同样按 4-token 分组（8 个 y 指针上限）；GQA/QSA/GDN/MoE 状态与路由仍覆盖整个 32-token
    层主序 chunk。
  - `cpu_experts_partial_mt` 对 >4 token 自动按 4-token 子组处理，保持 scratch 体积有界；
    MTP 预填充自动限制回 4-token，MTP verify 缓冲改用 `MTP_MAX_ROWS=4`（drafts max 3）。
- **实测**（同 prompt，热池 8GB 默认开）：
  - 171 token 默认 CPU 专家路径：batch4 4.11s（24 ms/tok）→ batch16 3.92s（23）→ batch32
    3.81s（22，约 **+8%**）；输出逐 token 与 batch4 一致。
  - 69 token `HAOMANA_CPU_EXPERT=0`：batch4 2.28s（33 ms/tok）→ batch32 1.93s（28 ms/tok，
    约 **+15%**）；输出逐 token 与 batch4 一致。
  - 瓶颈定位：171-token prefill 中 CPU miss 计算仅 ~6.5 ms/tok，其余主要是 4-token 稠密
    GPU 内核（同 FLOPs/token，因 `HM_MT_MAXM=4` 与 tile=2048 本地内存限制无法随 batch 线性
    摊薄）+ 逐 token routed 启动/sync。`hm_moe_gu_uses_v2` / `hm_moe_down_uses_v2` 已编译但
    尚未接入，且即使接入收益也只有数 ms/token；要让 prefill 接近 AILA 的 640+ tok/s 需要
    XMX/DPAS（或 int8 向量化）稠密 GEMM 内核，属下一大阶段。
- 验证：lib 3/3、`gpu_kernels_check`/`batch_check`/`mt_check` PASS；`HAOMANA_CPU_EXPERT=0`
  MTP 30 token `MATCH=True`；服务 smoke（warm TTFT 442 ms）/crash（4930 ms reload 答「收到」）
  /session 20 轮全 PASS；未 commit/push。

## XMX/DPAS 稠密 GEMM（SYCL/ESIMD 模块已接入，默认关闭实验开关）

- 新增 `kernels/src/xmx_gemm.cpp`（ESIMD `xmx::dpas<8,8>`）与 `kernels/build_xmx.bat`
  + `kernels/xmx_extract.py`：用 `icx-cl -fsycl -fsycl-targets=spir64_gen -device bmg_g21`
  AOT 编译，`clang-offload-bundler` 解包后提取 native ELF 到
  `kernels/prebuilt/haomana_xmx_bmg.bin`（`.ze_info` 同时输出到 `prebuilt/xmx_ze_info.yaml`）。
  内核 `_ZTSN5hmxmx11HmGemmQ8XmxE` / `_ZTSN5hmxmx12HmGemmQ5KXmxE`，输入 f32 转 bf16（mixed/xq
  本身已是 bf16 可表示值），支持 `flags` 的 bf16 舍入 / silu*aux 后处理。
  SYCL AOT 镜像会把每个内核放进独立 ELF，因此 `xmx_extract.py` 提取全部 ELF 并写入
  `u32 count + [u64 len + ELF]*` 容器；`haomana-kernels-l0` 逐个 `zeModuleCreate` 加载
  （`_xmx_modules: Vec`）并汇总到 `xmx_kernels` 名表，`launch/launch_wg` 在主模块找不到时回退查表。
  `.ze_info` 显示显式参数与 functor 字段一一对应（10 个参数，无隐式全局偏移参数），
  直接 `zeKernelSetArgumentValue` 即可启动（本地工作组=1，每个 work-item 一个 DPAS tile）。
- **Q8_0 DPAS（`kernels/src/xmx_gemm.cpp` + `gpu.rs::upload_weight`）**：
  - 由于原生 Q8_0 34 字节块步长无法做对齐向量读，加载稠密权重时为 `n>=1024` 的 Q8_0 权重
    （attn_q / attn_o / ssm_out / shared_down 等）额外构建 XMX 布局：quants 按
    `ceil(N/16) x (K/16)` 个 16k×16col 的 DPAS VNNI 顺序 tile（每 tile 256 字节，int8），
    scales 按 `ceil(N/16) x (K/32)` 个 16 列 fp16 tile（32 字节）；原 raw 副本保留给 decode 路径，
    因此 `HAOMANA_XMX=1` 时 dense 1.92→2.46 GiB、专家缓存 3072→2816 槽。
  - kernel 每个 work-item 处理 8 行 ×16 列（`kRowTiles=1`，16 行/grid_y 用 2 个 work-item；
    实测比 `kRowTiles=2` 快约 2×，因为寄存器占用更低、并发 work-item 更多），每 16-k step
    一次 256B `block_load<int8_t,256>`（顺序读，无 scatter），quants 精确转为 bf16 后做 DPAS，
    再把 fp16 列 scale 在 f32 累加器上按列乘加；`h2f` 修复了 subnormal fp16 指数错误。
  - 仅对 `N>=1024` 且 `M>=8` 的 Q8_0 走 XMX；小 N（256/512）仍走旧多 token GEMV 更快。
    Q5_K DPAS 实测在当前形状比旧 GEMV 慢，保留内核但改由 `HAOMANA_XMX_Q5K=1` 显式试跑。
  - 微基准（m=16，旧 mt vs XMX，ms）：Q8 attn_q 8192x2048 **1.04→0.18**、
    attn_out/ssm_out 2048x4096 **0.47→0.26**、shared_down 2048x512 **0.14→0.04**；
    N=512/256 未启用。所有对拍 rel_l2≈1.4e-3~2.1e-3（bf16 舍入量级）。
  - 端到端（batch16、热池 8GB）：181 token 默认 CPU 专家路径 prefill **3.71→3.59 s**
    （20.5→19.8 ms/tok，约 +3%；缓存槽 3072→2816 抵消了部分收益），9 token prompt
    0.53→0.50 s；输出文本与默认路径一致且流畅。
  - 默认仍保持 `HAOMANA_XMX=0`：DPAS bf16 舍入会改变 prefill logits，默认关闭保证
    MTP vs 普通解码逐 token 对拍 `MATCH=True`；需要 prefill 提速时设 `HAOMANA_XMX=1`。
- 验证：lib 3/3、`gpu_kernels_check`/`batch_check`/`mt_check` PASS；
  默认路径 MTP（`HAOMANA_MTP=1`）vs 普通 30 token `MATCH=True`；
  `HAOMANA_XMX=1` 9/181 token 输出文本正常。

## XMX/DPAS 可行性调研（2026-12-17，历史记录）

- 现有引擎内核走 **ocloc OpenCL C AOT**（`haomana_bmg.bin`）。实测 `ocloc` 的 opencl-c.h 只提供
  sub_group shuffle/block-read 等，**没有** `intel_sub_group_matrix_multiply_accumulate` /
  joint_matrix / `__spirv_SubgroupMatrixMultiplyAccumulateINTEL` 等 XMX DPAS 内建：
  - `intel_sub_group_matrix_multiply_accumulate(...)` → implicit declaration 编译失败；
  - `__builtin_intel_sub_group_matrix_multiply_accumulate(...)` → unknown builtin。
  结论：当前 OpenCL C 工具链**无法直接生成 DPAS 指令**，必须在引擎里引入 SYCL/ESIMD 内核编译链。
- 已打通可行性验证（临时实验，未入库）：
  - 用 `<VS Build Tools>\VC\Auxiliary\Build\vcvarsall.bat x64` +
    `%ONEAPI_ROOT%\setvars.bat` 后，`icx-cl -fsycl -fsycl-targets=spir64_gen
    -Xsycl-target-backend "-device bmg_g21" -fno-sycl-rdc -c` 可编译 ESIMD/SYCL 内核；
  - 用 `%ONEAPI_ROOT%\2026.2\bin\compiler\clang-offload-bundler.exe --unbundle
    -targets=sycl-spir64_gen_image-unknown-unknown` 可剥出含 `e_machine=205` 的 native ELF，
    理论上可加为第二个 `zeModuleCreate` 模块。
  - 参考：Aila 的 Aurex `src/kernels/gemm_bf16_xe2.cpp` 给出 B570 可用的 `xmx::dpas<8,8>` 形状：
    A=8行×16k row-major bf16，B=16k×16列 VNNI bf16，C=8×16 f32 row-major；
    量化权重在 kernel 内反量化成 bf16 后参与 DPAS（非 int8 直接 DPAS）。
- 阻塞点（接入前必须解决）：SYCL AOT 内核带隐式 payload 参数（`global_id_offset`、
  `enqueued_local_size`、`global_size`）和 functor 捕获字段的 by-value 打包，L0 的
  `zeKernelSetArgumentValue` 需要按 `.ze_info` payload 布局传参；另外 bf16 舍入后的量化权重
  会带来与 f32 反量化不同的数值漂移，需要单独验证 MTP `MATCH`/服务验收。
- 建议的落地顺序：
  1. 新增 `kernels/src/xmx_gemm.cpp`（ESIMD `dpas<8,8>`，支持 Q8_0/Q5_K/BF16 稠密矩阵、
     输入 f32→bf16、M 分块=8、N 分块=16×8，融合 flags 的 bf16/silu 输出）；
  2. 构建脚本 `kernels/build_kernels.bat` 追加 icx-cl AOT + bundler 提取 ELF 步骤，产物
     `prebuilt/haomana_xmx_bmg.bin`，`haomana-kernels-l0` 增加第二个模块加载；
  3. 通过 `.ze_info` 合成正确参数包后，在 `launch_gemv_mt` 中对 m>=8 的稠密投影走 XMX 路径，
     保留 4-token 旧路径兜底。

## 解码 / PLE / 预填充优化（2026-12-17 第三轮）

- **PLE n-gram 行预取（最大隐藏瓶颈）**：layer 1 PLE 的 16 个随机行查找
  （`per_layer_token_embd.weight`，11.5 GB 文件 mmap）每 token 触发 ~16 次串行缺页，实测约
  **5.6 ms/token**（此前被 seg 归到 `gr1`）。现在 in `forward_token`/prefill chunk/verify chunk
  开头用 `PrefetchVirtualMemory` 并行预取这些行，等 layer 0 GPU 执行完再读取；
  `gr1` 段 7.9→2.6 ms，普通解码约消耗少 5 ms/token。
- **主机专家镜像**：默认改为 `HAOMANA_HOST_POOL_MB=0`（不再预载 pinned 池），加载时
  `prefault_expert_pages()` 把非驻留专家 mmap 页读入进程页表（热盘缓存约 1.2 s）。80 token
  贪心 35.4 ms/token，对比 8 GiB pinned 池 37–50 ms/token、加载 1.4 s vs 7–15 s；pinned 池保留
  opt-in（`=8192`）。`HAOMANA_HOST_POOL_ALL=1` 全量匿名镜像在 32 GiB 机器上因内存压力更慢
  （cpu 18 ms、加载 20 s），默认关闭。
- **按层 LFU 专家缓存（默认 `HAOMANA_CACHE_LFU=1`）**：每层固定槽位区间（3072/40≈76 槽），
  按路由使用次数准入/淘汰（`HAOMANA_CACHE_MARGIN` 默认 1；`HAOMANA_CACHE_DECAY_EVERY` 默认
  每 64 token 频率折半以跟随当前话题），替代 clock+heat 的高准入 churn；修复窗口内
  in-flight 专家被重复插入 map 的 key 冲突 bug。80 token 贪心命中 81%、`cpu_ms` 7.6、
  `stage_ms` 4.4 ms/tok。`HAOMANA_CACHE_LRU=1` 仍为旧 LRU 选项。
- **Q6_K 多 token 权重共享**：`hm_row_q6_k_lane8_m` 每块权重只解码一次同时点乘最多 4 个激活，
  用于 `hm_gemv_q6_k_mt`（verify head）与 `hm_gr_up_mix_mt`（GR up）；`mt_check` 对拍误差 0.0。
  MTP verify 31.6→29.0 ms/验证 token，80 token MTP 42→37 ms/token（仍略慢于普通 35.4，
  保持 opt-in；`HAOMANA_MTP_DRAFTS=2/3` 更慢）。
- **CPU 专家路径**：行块大小自适应（~16–24 个并行任务）；`cpu_experts_partial_mt` 取消
  4-token 分组拆分，全窗口按 unique 专家去重，并按 (expert, token) 对上界分配紧凑缓冲，
  数值逐 token 不变。
- **Prefill**：`PREFILL_MAX_BATCH` 32→64（默认 `HAOMANA_PREFILL_BATCH=64`；workspace/
  描述符/pinned 缓冲按 64 扩容）。736-token prompt：prefill 19.1→14.4 ms/token
  （**52→69 tok/s，+33%**），命中率 73.9→83.2%，`cpu_ms` 7.8→3.2 ms/tok；`HAOMANA_XMX=1`
  在该 prompt 仅 +2.6%（Q5_K/Q6_K/小 N 未走 XMX，且 DPAS 布局额外占 0.54 GiB 缓存槽）。
- **实测（默认配置）**：
  - 普通解码（`--tokens 9419 --max-new 80 --greedy`）**35.4–36.0 ms/token（27.8–28.3 tok/s）**：
    dense 12.0（gr1 2.6 含 PLE / gdn 5.0 / qsa 2.0 / gr2 2.1）+ moe 19.7（cpu 7.6 / stage 4.4 /
    其余 7.7）+ head 3.0。
  - MTP drafts=1：**37 ms/token（27 tok/s）**，47 轮/80 token，命中 75.5%，verify 29.0 ms/验证 token。
  - 736-token prefill：**13–15 ms/token（67–69 tok/s）**；101-token 短 prompt 首次 prefill
    约 25 ms/token（缓存冷）。
  - 距离 50 tok/s 解码 / 700 tok/s prefill 仍有较大差距：剩余瓶颈为 dense GEMV 有效带宽
    130–190 GB/s（峰值 ~380）、QSA attention 随上下文增长（长 prompt prefill 约 3–4 ms/tok）、
    CPU miss ~0.13 ms/专家、MTP 接受率（63–76% vs AILA 92–97%）与 verify 固定开销。
  - DFlash2 参考：本地 `models/Qwen4-35B-A3B-Dflash2` 是 5 层 BF16 draft
    （790 MB、block=8、selector rank256/topk16、taps=[19,23,27,31,35]），官方 SGLang 评测
    AL 3.0–5.8；AILA 本机内置 DFlash2 输出错误/accept 0.193。移植需 safetensors 加载、
    BF16 批量 GEMM/滑窗 GQA、selector/conv 等内核，属下一大阶段。
- 验证：lib 3/3、`gpu_kernels_check`/`batch_check`/`mt_check`/`qsa_attn_check` PASS；
  `HAOMANA_CPU_EXPERT=0` 与默认路径 MTP vs 普通 30 token 输出逐 token 一致；
  `smoke_api.py` PASS（warm TTFT 612 ms，流式 gap 中位 23.9 ms）。未 commit/push。

## DFlash2 块并行草稿接入（2026-12-17 第四轮）

- **新增 `gpu/dflash.rs`**：直接加载本地 `Qwen4-35B-A3B-Dflash2` 的 `model.safetensors`（5 层 GQA、395M 参数、80 个 BF16 tensor），线性层在加载时量化为 **Q8_0**（常驻 277 MiB；`HAOMANA_DFLASH_QUANT=bf16` 可回退 510 MiB BF16）；selector 的两张 codebook（各约 127 MB）和前向小算子放在 host。
- **目标特征注入**：在 prefill / verify / 单 token 前向的层 20/24/28/32/36 入口（即 `target_layer_ids [19,23,27,31,35]` 的 +1 层输入，对应 `hc_stream_mean`）捕获 residual，`[5][n]` 特征经 `fc [2048,10240]` + `hidden_norm` 后逐层投影 K/V，写入 host 侧 2048 槽 sliding-window KV ring；验证接受的 token 用本次 verify 捕获的 tap 回写，拒绝的后缀随主模型 snapshot 回滚。
- **草稿块前向**：`[anchor, MASK×7]` 走完 5 层（动态 2-tap conv + SwiGLU MLP + GQA attention），行 1..7 经目标 Q6_K head 取 logits，再由 rank-256 predecessor/successor codebook 贪心链选出 7 个草稿 token；大块线性通过 `hm_gemv_q8_0_mt`/`hm_gemv_bf16_mt` 按 4 行一组在设备上执行。
- **与现有 verify 打通**：`verify_chunk` 复用 MTP 的 snapshot/回滚与 4-token 路径；DFlash 默认 `block=8`（7 草稿）时拆成两段 4 行 verify（先 `[pending,d0,d1,d2]`，前 3 个全中且 `ids[3]==d3` 再验 `[d3,d4,d5,d6]`），不需要扩内核的 M 上限；`HAOMANA_DFLASH_BLOCK=4` 则走单段。启用 DFlash 时会释放 MTP 草稿权重（约 1 GiB），只保留其 verify buffer 与 snapshot（短测命中率 44.8%→51.5%）。
- **接受率实测（参考贪心目标 + 离线 `--dflash-eval`，Q8_0 草稿，causal attention）**：
  - chat 模板 prompt（25 token）：block=8 top-1 草稿命中 **75.0%**，逐位 70.8→20.8%，平均接受 1.29/7，**AL=2.29**；实际 spec 循环 24 token 11 轮，接受 13/77（16.9%），**AL=2.18**，输出与普通贪心一致。
  - 非 chat 短 prompt：AL=1.88–2.18；block=4 时 AL=1.5–1.9。
  - 同一 prompt BF16 草稿 AL=2.50、Q8_0 2.29，non-causal 2.38（差异在小样本噪声内；默认 causal）。
  - 官方 DFlash2（BF16 draft + NVFP4 target）MT-Bench greedy AL≈3.0；我们的目标量化（UD-IQ4_XS）与草稿训练目标不一致，且未做 MobiInfer 式 on-policy 对齐训练，是当前差距的主要来源。
- **速度现状**：block=8 DFlash 24 token 解码 1.43 s（约 **59–62 ms/token，16–17 tok/s**），慢于普通解码 35 ms/token。每轮 `draft≈40 ms`（约 50 次同步/块前向开销 + 2 次 Q6_K head 读 417 MB）、`verify≈89 ms`（4 行 verify 仍按行分摊 CPU miss/同步）是主因，需后续内核/批处理优化。
- **用法**：`gpu_gen ... --dflash models/Qwen4-35B-A3B-Dflash2`（或 `HAOMANA_DFLASH_DIR`）；离线接受率：`--dflash-eval 24 --greedy`；诊断：`HAOMANA_DFLASH_DEBUG=1`、`HAOMANA_DFLASH_NONCAUSAL=1`。
- **①②③ 进度与阻塞**：
  - ① DFlash2 已接通并完成 Q8_0 量化与接受率测量；draft 速度/verify 效率待优化。
  - ② 暂阻塞：本机仅有 Unsloth UD-IQ4_XS（专家 IQ4_XS、稠密 Q8_0/Q5_K/Q6_K），没有 Qwen4 Q2_K imatrix 权重或 imatrix 文件，MobiInfer 的 hexagon-tiled 专家包布局也不能直接接入；从现有 IQ4_XS 反量化再量化到 Q2_K 属二次量化，不能用于可信质量评估，需先获取/生成 Q2_K imatrix 包并补 Q2_K 反量化与 GEMV/grouped 内核后再做质量对比。
  - ③ 未开始：现有 dense 权重类型分布（MiB）：Q8_0 840、Q5_K 828、Q6_K 529、F32 87、BF16 65；XMX/DPAS 目前只覆盖 Q8_0 且 N>=1024，需扩到 Q5_K/Q6_K/BF16/小 N，并把 prefill batch 从 64 提升到 128/256/512 并接入 `hm_moe_gu_uses_v2`/`hm_moe_down_uses_v2` 的 expert-major grouped 路径。

## ③ 第一批：启动合并 + 小 N DPAS + MoE 批量发射（2026-12-17 第五轮，当前模型不变）

- **保持模型不变**：不换 Q2_K/Q4_0 权重，只在当前 `trunk40-UD-IQ4_XS.gguf`（专家 IQ4_XS gate/up + Q4_K down，稠密 Q8_0/Q5_K/Q6_K）上优化运行时。
- **`hm_gr_norm_w_mt`**（`haomana.cl`）：grid=[hc,m,1] + 工作区 float 步长，prefill/verify 的逐 token GR norm 合并为每层每半层 1 次发射；601-token prefill 发射数 470→392/token。
- **MoE 批量发射（v3）**：新增 `hm_moe_gu_uses_v3`（每 use gate/up 输出指针，写回每 token 固定 `topk_cfg` 布局）、`hm_moe_down_uses_v3`（每 use down 输出指针）、`hm_moe_act_uses_mt`（grid=[topk_cfg+2,m] 同时算 routed act/shared act/g_gate）、`hm_moe_combine_uses_mt`（grid=[ceil(n/256),m]）；shared down 改走 `launch_gemv_mt` 一次批量算完。修复 grid 过发射（每 use 32 行/WG）：601-token prefill 发射数 392→248/token，XMX=1 时 187/token。
- **小 N Q8_0 XMX 覆盖**：`upload_weight`/`launch_gemv_mt` 的 Q8_0 DPAS 门槛从 `N≥1024` 降到 `N≥256`（仍默认 `HAOMANA_XMX=0`，opt-in）。
- **实测（601 token 重复文本 prompt，budget 6500 MiB）**：
  - 默认（XMX=0）：15.87→15.37 ms/tok（63.0→65.0 tok/s，+3%）；发射 470→248/token。
  - `HAOMANA_XMX=1`：13.49 ms/tok（**74.2 tok/s**，相对本轮前 +17%）；稠密权重 1.92→2.74 GiB，专家槽 2560→2048，长任务/解码需权衡。
  - 负结果：`PREFILL_MAX_BATCH=128` 实测 17.0 ms/tok（慢于 64 的 15.9），已回退；仅小 N DPAS（N≥64）收益为零且多占显存，收敛到 N≥256。
- **正确性**：lib 3/3 PASS、`gpu_kernels_check` PASS；默认 `/ MTP / DFlash` 三条路径输出一致（`"\u{002c} I'm trying to make a simple"`）。
- **注意**：本轮测试期间默认 dxgi 7200 MiB 预算在 warmup 触发 `zeCommandListHostSynchronize 0x70000001`（device lost，疑似当前桌面显存压力/驱动状态），使用 `HAOMANA_VRAM_BUDGET_MB=6500` 正常；代码默认值未改。
- **③ 第二批（expert-major 权重共享 + draft 选择器并行）**：
  - 新增 `hm_moe_gu_grouped_iq4`（grid.y=unique expert job，每个 job 最多 4 个 token 共用同一份 IQ4_XS gate/up 权重解码）与 `hm_moe_down_grouped_q4k`（同样 4 token 共用 Q4_K down 权重）；host 侧按 expert base 分组、每 4 个 use 打包成 job，指针表 7 个设备数组一次上传。
  - 601-token prefill：默认 **15.37→14.78 ms/tok（65.0→67.7 tok/s）**；`HAOMANA_XMX=1` **13.49→12.86 ms/tok（74.2→77.8 tok/s）**；累计相对本轮前（15.87/14.07）约 +7.4% / +9.4%。
  - DFlash draft：selector 的 top-k 候选 + gate 投影改 rayon 按行并行（每轮 3.8→1.1 ms），q/k/v 与 gate/up 改 `linear_host_multi` 合并上传/同步一次；draft 总耗时 40→~35 ms（其中 head Q6_K 2 chunks 约 13 ms、5 层约 19 ms 仍为同步/小 N 占用率瓶颈，需后续 GPU 化 draft 小算子 + head 单次读取）。
- **③ 未完成**：Q5_K/Q6_K 稠密 DPAS（当前大头）；verify（4 行）约 95–160 ms/轮仍受 CPU miss/缓存命中率影响；DFlash draft 仍 ~35 ms/轮；prefill 距 700 tok/s 仍远。

## 第七轮：② DFlash GPU 化 + ① Q5_K/Q6_K 稠密 DPAS + ③ Verify 准入/窗口（2026-12-17）

- **② DFlash draft 全设备流水线**（`gpu/dflash.rs` + `haomana.cl`）：
  - 新增 9 个内核：`hm_df_rmsnorm` / `hm_df_conv` / `hm_df_qkv_rope` / `hm_df_attn`（32 线程/头 causal 在线 softmax 滑窗）/ `hm_df_swiglu` / `hm_df_kv_inject` / `hm_df_gemv_q8` / `hm_df_gemv_bf16`（M≤8 单次发射，float4 本地 x）/ `hm_gemv_q6_k_m8`（7 行 head 单次 launch，TILE 1024 float4 local x）。
  - 5 层 draft + 目标 tap 注入全部 GPU 端衔接（KV ring 20 MiB 迁至 VRAM，norm/rope/base/rope_inv 小参数驻留显存），每轮 draft 仅 1 次主同步；`inject_ms/round=0.5`。
  - 实测（sky prompt）：draft **35→18.1 ms/轮**（layers 7.3 + head 9.5 + sel 0.9）；`HAOMANA_XMX=1` 时 head 走 Q6_K→Q8 packed DPAS，head **9.5→3.9 ms**、draft **12.1 ms/轮**（offline eval AL 2.83/前 12 步，与 m8 路径 AL 2.75 相当）。
- **① Q5_K/Q6_K 稠密 DPAS**（复用现有 `xmx_q8` ESIMD 内核，`gpu.rs::pack_xmx_q8_reencoded`）：
  - 加载期把 Q5_K（`N≥1024, K%256==0`：30 层 `attn_qkv` N=8192、`attn_gate` N=4096）与 Q6_K `output.weight`（仅 DFlash 启用时）按 32 元素块对称 int8 重编码为现有 DPAS VNNI 打包布局（rayon 按 16 列 tile 并行；Q5_K/Q6_K 原 5-6 bit 量化步长远大于 8 bit 对称量化误差）；`launch_gemv_mt` 对 ty=13 走 `xmx_q8`，DFlash head 在 `HAOMANA_XMX=1` 且存在 packed 副本时走 `xmx_q8`。旧 raw Q5_K DPAS 实验分支移除（实测 8.50s 慢于 7.68s）。Q6_K `hc_*_up`（N=256）保留 GEMV（小 N DPAS 无收益）。
  - 593 token prefill（budget 6500）：默认 **7.73s（13.04 ms/tok，76.7 tok/s）**；`HAOMANA_XMX=1` **6.82s（11.50 ms/tok，87.0 tok/s）**，相对 XMX 仅 Q8 的 77.2 tok/s **+13.4%**；代价 dense 1.92→3.48 GiB、专家槽 1536（XMX=1 + Q5_K 打包；DFlash 再 +Q6_K head 打包 3.99 GiB/1024 槽）。默认 `HAOMANA_XMX=0` 路径不变。
  - 正确性：`HAOMANA_XMX=1` 16 token 输出与默认贪心一致（`", I'm trying to make a simple"` 同款文本）；DPAS bf16 舍入仍为 opt-in。
- **③ Verify 准入/窗口**：
  - `verify_chunk` 准入预算只给 anchor 行（`b==0`，`admit_max*m`），草稿行不准入（`HAOMANA_VERIFY_ADMIT_ALL=1` 可回退旧全行策略做 A/B）：40 token DFlash 2.29→2.17s（-5%），`stage_ms/tok` 9.97→2.77、`miss_mb/tok` 137→36、hit 62–67%。
  - 修复 tap 捕获 D2H 拷贝与后续计算内核竞争：`capture_tap_copies`/`capture_tap_single` 之后补 `append_barrier`（prefill/verify/单 token 三处），草稿输出跨运行稳定。
  - `HAOMANA_DFLASH_BLOCK` 默认 8→**3**（2 草稿、m=3 verify；verify 每行成本 ~30 ms，短窗更划算）：sky prompt 54→**42 ms/tok**（40 token 跑 41 ms/tok），48 token 长 prompt 41→**34 ms/tok**（block 2/3/4/8 分别 33/34/37/41 ms/tok）；block=8 仍可用 env 恢复。
  - 实测 DFlash 默认（sky 24 token）：draft 9.1 + verify 67.7 + inject 0.5 ms/轮，decode **42 ms/tok**（33 tok/s，原 16–17 tok/s），仍慢于普通解码 33 ms/tok；verify 剩余大头为 MoE CPU miss（~33 ms/相位）与 GPU/router sync（~23 ms/相位），CPU_EXPERT=0 流式路径更慢（65 vs 63 ms/tok），16 线程无收益。
- **正确性/验证**：lib 3/3 PASS；`gpu_kernels_check` / `mt_check` / `batch_check` PASS；普通解码与 DFlash（8 次重复）输出文本逐字一致；MTP 在 `HAOMANA_CPU_EXPERT=0` 下与贪心一致（默认 CPU 专家路径下 MTP 投机输出偏差为既有现象，本轮未改其数值路径）。未 commit/push。

## 第八轮：CPU miss / 批大小实验 + QSA KV 量化（int8 / K8V4）（2026-12-17）

- **Prefill batch 128/256（实验后保持 64）**：临时把 `PREFILL_MAX_BATCH` 放到 256 实测 593 token：
  64 → 8.15s（78.2% hit）、128 → 8.91s（62.9% hit）、256 → 10.61s（30.7% hit）。
  批越大单层唯一 miss 越多而显存缓存槽固定，命中率崩塌、CPU miss/staging 反增；结论是 batch 上限保持 64。
- **CPU miss 流水重叠（多项尝试，收益不显著/负）**：
  - 现有 mt 路径中 CPU miss 已与 GPU hit-expert kernels（~11 ms/相位）及 staging 重叠；瓶颈是 CPU miss 本身 ~39 ms/相位（8 线程 AVX2），GPU 命中核跑完即空闲。
  - 试过：`HAOMANA_STAGE_PUMP=1`（移后 commit 仍与默认持平/略慢）、`HAOMANA_STAGE_DIRECT=1`（45–47 vs 40–42 ms/tok，慢）、
    独立线程并发 staging 拷贝 + CPU miss（CPU 争用使 cpu_ms 8.2→11.0，慢）、`pick_chunks` 更均衡分块（8.26→8.53 ms/tok，慢）、
    单 token flush 后移（慢）。均未启用/已回退；仅把 mt 路径的 pump commit 挪到 GPU kernel 发射之后（pump 默认仍关闭）。
  - 当前默认 DFlash 40 token：decode 1.61–1.62s（40 ms/tok），verify 64–65 ms/轮，cpu_ms ≈8.0，stage_ms ≈3.1。
- **QSA KV Cache 量化（参考本地 STRATA `../strata` 源码 `kv_q8.hpp`/`kv_q4.hpp`/`kv_stream.hpp`）**：
  - HAOMana 之前只有 f32 KV；现新增 `HAOMANA_KV_QUANT=int8|k8v4`（默认 f32）：
    - `int8`：K/V 存 int8 code + fp16 scale/64 值（同 STRATA `kv_q8` 思路）；
    - `k8v4`：K=int8，V 做 256 点 FWHT 旋转后存 q4_0 块（32 值：fp16 scale + 16B nibble），attention 输出再做逆 FWHT（同 STRATA hybrid 思路）。
  - 新内核 `hm_qsa_kv_quant`（grid=[nkv], 256 线程）与 `hm_qsa_attn_v2_q8`（读量化 K/V，支持全量/id 选择两条路径）；
    QSA K/V 投影先写每 token 的 f32 暂存 `ws.qsa_kf/qsa_vf`，norm+rope 后量化写入缓存；decode batch 描述符也改写到该暂存。
  - 显存：10 层 QSA × ctx8192 f32 KV ≈336 MiB → int8 ≈87 MiB / k8v4 ≈67 MiB（省 ~249 / ~269 MiB；当前未计入自动增加专家槽）。
  - 实测：9 token prompt 16 token 贪心、38 token prompt 16 token 贪心、`HAOMANA_IDX_TOPK=8` 强制 indexer 选择路径下，f32/int8/k8v4 输出文本一致；prefill logits 相对误差 rel_l2：9 token 3.5%/5.3%，38 token 11.5%/16.0%，74 token 20.9%/21.5%（top1 一致）。默认仍 f32，量化作为 opt-in（质量敏感场景需谨慎）。
- **验证**：lib 3/3 PASS；`gpu_kernels_check` PASS；默认路径输出与之前一致；未 commit/push。

## 第九轮：miss 专家 GPU 卸载实验 + CPU miss 压缩/专家槽回收（2026-12-17）

- **CPU miss 剖析（verify m=3 相位，`HAOMANA_CPU_PROF=1`）**：nu=271 个唯一 miss 专家，
  gu 15.46 ms / acts 2.03 ms / dn 9.05 ms / partial 合并 0.62 ms = 27.2 ms；约 480 MB 权重 →
  ~18 GB/s，处于 AVX2 指令吞吐 + 页缓存读混合受限（优化的 AVX2 int8 内核每次 32 元素已接近最少指令）。
  将 `acts` 计算循环改为 rayon 并行（原串行约 2 ms/相位）。
- **miss 专家计算迁 GPU（`HAOMANA_GPU_MISS_SLOTS`，默认 0 关闭）**：新增 `offload_gpu_misses`：
  每层把最多 N 个唯一 miss 专家经 pinned 镜像拷到显存临时槽 `dev_tmp`（不污染缓存、保持 LFU），
  追加到各 token 的 `hit_bases/weights` 由现有 grouped GPU 内核与命中专家一起按 expert-major 共享权重计算。
  实测（DFlash 40 token，budget 6500）：
  | gpu_miss_slots | verify ms/轮 | decode ms/tok | cpu_ms/tok | stage_ms/tok | miss_mb/tok |
  |---|---|---|---|---|---|
  | 0 | 78.6 | 49 | 10.4 | 3.58 | 45.8 |
  | 16 | 109.1 | 69 | 1.5 | 11.2 | 154.5 |
  | 32 | 106.8 | 67 | 0.4 | 12.3 | 164.3 |
  CPU 计算确实几乎清零，但 CPU 路径是 AVX2 直接从 mmap 读（无拷贝），而 GPU 卸载必须对每个 miss 做
  mmap→pinned 拷贝 + PCIe DMA，多出一份带宽且 PCIe 吞吐低于本地页缓存读，净亏损；保持默认关闭。
- **专家槽回收**：`cache_slots` 分配粒度 256→16，回收旧取整浪费的显存（budget 6500：普通解码
  2304→**2720** 槽，DFlash f32 2304→**2416** 槽）；`HAOMANA_KV_QUANT=int8` 的 KV 显存节省
  （约 249 MiB）计入预算后 DFlash 槽再 +144 → **2560** 槽。设备测试稳定（6500 下无 device lost）。
- 注：`int8` KV 在 40 token 生成时已出现与 f32 不同的贪心文本（"...caused by a phenomenon known as
  Rayleigh scattering..."），默认仍 f32；DFlash 默认仍 block=3。
- **验证**：lib 3/3 PASS；默认路径输出与之前一致；未 commit/push。

## 第十轮：verify 接受行路由延迟提交 + CPU 专家 AVX2 内核重写（2026-12-17）

- **专家缓存命中：接受行路由延迟提交**
  - `verify_chunk` 在 `moe_layer_mt` 的 verify 模式（`bump_all=false`）下，把每层每行 token 选中的专家记录到 `GpuModel::verify_routes`（`[layer][m][topk]`，`HAOMANA_MOE_LEGACY`/非 CPU 路径不记录）。
  - `dflash_spec_step` / MTP `spec_step` 在确定接受前缀后调用 `commit_verify_routes(accepted_drafts)`：对 verify 行 `1..=accepted`（被接受的草稿 token）补 `bump_freq`，并用与 `resolve_experts_lfu` 相同的 LFU 规则（优先空槽，否则仅当频率超过受害者 `cache_margin` 才驱逐）准入，逐行预算 `admit_max`；被拒绝的行不提交。DFlash block=8 两段 verify 在 phase2 前先提交 phase1 的 3 行，phase2 结束再提交其接受行；MTP verify 同理。
  - 提交后立即 `flush_staging + sync + stage_wait`，使新准入专家在下一轮 verify 即可命中（`inflight` 保护不残留）。
  - 实测 DFlash 40 token（sky，budget 6500）：命中率 67.6%→**68.4%**，`miss_mb/tok` 47.2→**40.3**，`stage_ms/tok` 3.31–3.36（基线 3.58–8.5 随环境），`cpu_ms/tok` 9.4–9.5（基线 10.4–17.0）。
- **CPU 专家内核重写（保持逐位一致）**
  - `cpu_gemv.rs`：`gemv_iq4_xs_q8_avx2` / `gemv_q4_k_q8_avx2` 改为 **2 行展开**（`dot2_iq4_xs_row_q8_avx2` / `dot2_q4_k_row_q8_avx2`），两行共享同一组 activation q8 加载与 scale，双独立 FMA 累加器隐藏 FMA 延迟；每行算术顺序与原单行 kernel 完全相同。
  - `gemv_iq4_xs_q8_multi` / `gemv_q4_k_q8_multi` 改为 **const generic `N=2/3/4`** 特化（内部 token 循环展开、raw pointer 读写，消除运行时循环/栈数组开销），`N=1` 走 2 行展开单向量路径；超过 4 个 token 按 4 分组。
  - 单 token `cpu_experts_partial` 的 acts+quantize 改 rayon 按专家并行；mt 路径的 partial 合并改按 token 并行（保持每 token 内 pair 升序，数值逐位一致）。
  - 单测 `q8_paths_match_f32_reference` 新增 multi(N=2/3/4) 与单行路径 `to_bits()` 全等断言。
- **实测（同机同命令，budget 6500，sky prompt；本机环境波动较大，给出前后同会话对比与最终值）**
  - DFlash 40 token：改前 decode **2.71–2.79 s（68–70 ms/tok）**、verify 112–115 ms/轮、cpu 16.9–17.0 ms/tok；改后 **2.00–2.02 s（50–51 ms/tok，≈19.6–20 tok/s）**、verify **84.9–86.2 ms/轮**、draft 10.1–10.3 ms/轮（接受 20/42，AL=1.95，47.6%）。
  - 普通解码 24 token：改前 decode 1.66 s（72 ms/tok，cpu 23.6 ms/tok）；改后 **1.12 s（49 ms/tok，cpu 11.7 ms/tok）**，两次命中/未命中完全相同（6073/4167，59.3%）为内核/环境纯对比。
  - Prefill 重复文本：530 token 改前 9.38 s（56.5 tok/s）→ **8.45 s（62.7 tok/s）**；594 token **9.40 s（15.8 ms/tok，63.2 tok/s，命中 86.1%，cpu 1.89 ms/tok）**。注：此前文档记录的 593 token 7.73 s（76.7 tok/s）是在当时机器较轻负载下；今天同会话基线即明显偏慢，故以同会话前后对比为准。
- **正确性/验证**：lib 3/3 PASS；`gpu_kernels_check` PASS；MTP smoke 16 token 正常（`--mtp` 9 轮/16 token）；DFlash 输出跨多次运行确定一致。**注意**：接受行更多进入 GPU 常驻缓存后，部分专家由 CPU q8 近似路径切到 GPU 内核，近并列贪心 token 与改前文本出现漂移（"Rayleigh scattering of sunlight..." → "Rayleigh scattering. When sunlight..."），与既有缓存顺序变化导致的 token 漂移同源。未 commit/push。

## 第十一轮：Q6_K head 加速 + 自适应 verify 窗口 + 动态 KV/专家池配额（2026-12-17）

- **① Q6_K head（draft/verify/plain/prefill 共用）**：
  - `haomana.cl`：`hm_gemv_q6_k_m8` / `hm_gemv_q6_k_mt` 改为直接从 global 读激活 x（去掉 32 KiB local x tile 与 barrier）、每 team 两行权重共享一次 x 加载（`hm_row2_q6_k_gx_add`，算术顺序不变）。
  - 新增默认开启的 **head-only XMX 打包**（`HAOMANA_XMX_HEAD=0` 可关）：仅把 `output.weight`（Q6_K）重编码为 Q8 DPAS VNNI 布局（+123 MiB），其他稠密权重不打包；打包成功后释放原始 417 MiB Q6_K 副本，净增约 123 MiB（约 -80 专家槽）。draft head、verify head、plain/prefill head（新增 `enqueue_head`）统一走 `xmx_q8`。
  - 实测 draft head **6.3→3.1 ms/轮**，verify 尾部 sync **8.0→4.6 ms/轮**；plain head 约 1.16 ms/tok。MTP draft head 同样切到 `enqueue_head`。
- **② 自适应草稿/verify 窗口**：
  - DFlash selector 每行记录 `(selector margin, target head top1-top2 logit gap, chosen_rank)`（`DflashDev::last_conf`）。
  - 窗口 ≤4 行时，从第 2 个草稿起仅在「chosen_rank==0 且 logit_gap >= HAOMANA_DFLASH_CONF_GAP(默认 1.0)」时保留；否则截断尾随草稿，只验高置信前缀（`HAOMANA_DFLASH_ADAPTIVE=0` 关闭）。
  - 80 token sky A/B：decode 4.46→**4.15 s**、4.37→**4.15 s**（约 -5~7%），verify_ms/round 95–100→82–85；block 扫描（40t）：block2/3/4 = 52/56–64/58 ms/tok，自适应使 block=3 动态取 1–2 草稿。
  - 复测 BF16 draft：AL 与 Q8 接近（1.90 vs 1.95），draft 时间相当，保持 Q8 默认；`HAOMANA_DFLASH_QUANT=bf16` 仍可用。
- **③ 动态 KV/缓存池配额**：
  - **按层配额 + 共享溢出池**：LFU 每层保留基础配额（`HAOMANA_CACHE_POOL` 默认 25% 为共享池），层内满/不够时可用池内空槽或按相同 LFU margin 淘汰池内最低频驻留；池分配为 16 槽/块独立设备块。相同 2336 槽下命中率 68.8→**71.3%**。
  - **QSA KV/raw 惰性分配**：初始按 `min(max_ctx, HAOMANA_QKV_CTX=2048)` 分配，超出时按 2× 增长（逐层 D2D 拷贝+释放旧块，峰值约一层 33 MiB），增长前按字节数释放缓存池尾块并驱逐其中 key，保持总显存不超预算；省出容量计入专家槽。
  - 同步更新单 token QSA batch launch 为动态 y 指针（避免 KV 增长后重建描述符）。默认 6500 预算：专家槽 2416→**2512**，DFlash 命中 68.4→**72.0%**，`miss_mb/tok` 40.3→44.3（apative rounds 增多）/ `stage_ms` 4.4。`HAOMANA_QKV_CTX=256` 下 594 token prefill 触发 256→512→1024 增长并释放池块（2800→2768 槽），输出正常；`QKV_CTX=16` 下 decode/verify 路径增长正常。
- **④ 复测（sky，budget 6500；机器状态波动大，以下为同一稳定时段最终值）**：
  - DFlash 40 token（默认 block3/adaptive/head-xmx/kv2048/pool25）：decode **1.65–1.72 s（41–43 ms/tok，≈23–24 tok/s）**、verify **65–68 ms/轮**、draft **6.7–6.9 ms/轮**、AL=1.74（23 轮/40 token）、命中 72.0%。
  - 普通解码 24 token：decode **0.83 s（36 ms/tok）**、命中 61.8%、head 1.16 ms/tok、cpu 11.2 ms/tok（冷缓存 staging 9.6）。
  - Prefill 594 token：**7.33 s（12.3 ms/tok，81.1 tok/s）**、命中 87.1%、cpu 1.98、stage 0.95。
  - 剖析（16t cold，带 prof 开销）：`verify-prof` total 66.4 ms（prelude 1.1 / layers 61.8 / tail sync 3.3）；`moe-prof` sync≈20–29 ms、host route+resolve+upload+launch+combine≈5.7 ms、CPU miss（`cpu-prof-mt`：gu 21.7+acts 1.56+dn 10.2+sum 0.82≈34.3 ms/轮，热缓存约 20–30 ms）；`dflash-prof` 7.9 ms（head≈3 + layers 4.9 + sel 0.8）。新瓶颈：verify GPU dense+router 等待（~20–29 ms）、CPU miss（gu/dn 为主）、以及 draft/verify 每轮固定同步。
- **正确性/验证**：lib 3/3 PASS；`gpu_kernels_check` PASS；`mt_check` Q6_K mt-vs-v2 `max_abs=0`、argmax/gr_up_mix PASS；DFlash 多次运行同配置一致（40 token 两次均 17/34、72.0% 命中）。注意：head XMX 重编码（Q6_K→int8 Q8 packed）与缓存/批处理变化在近并列 token 上可能改变贪心文本（`HAOMANA_XMX_HEAD=0` 可关闭 head 打包），属既有数值漂移同类；未 commit/push。

## P0–P2 第一轮（2026-12-17/18 第十二轮：离线实现 → GPU 复验）

- 交接文档：`docs/交接-P0-P2实施记录-2026-12-17.md`；差距诊断：`docs/诊断-与Aila-Strata差距分析-2026-12-17.md`。
- 上一轮（同日晚些时候、用户游戏占用 GPU，未加载模型）落地的改动见交接文档 §1：
  `hm_qsa_attn_v2_mt`（预填充批量注意力）、多 token 内核 `HM_MT_MAXM=8`（Q8_0/BF16/Q5_K mt 与 router）、
  XMX 多行瓦片稠密 `xmx_q8_m32`/`xmx_q5k_m32`、L0 独立拷贝队列（`copyq_sync`/`has_copy_queue`）、
  主机 pinned 专家池后台预载（`HAOMANA_HOST_POOL_MB`）。开关：`HAOMANA_QSA_ATTN_MT=0`、
  `HAOMANA_QSA_ATTN_OLD=1`、`HAOMANA_HOST_POOL_MB=0`、`HAOMANA_XMX=0`（默认）。
- 离线新增并已上 GPU 验证：
  - **QSA 预填充注意力 V 累加并行化（`hm_qsa_attn_v2_mt`，`haomana.cl`）**：原实现每线程负责 1 个
    head dim、串行循环 256 个 key 累加 `o_run`；现改为每 warp 一组 float4 累加器（hd=128/256 快路径，
    每 lane 2×float4），8 个 warp 按 key 分片并行读 V，块级 `rescale` 同样乘到各 warp 部分和，全部块
    结束后经 `__local` 8×256 归约；score 阶段 q 在每个 work-item 开头只读一次进寄存器。通用 hd 保持
    原路径。`qsa_attn_check` mt 用例改 m=5、pos0=300（两个 256-key 在线 softmax 块 + rescale）：
    GPU 实测 vs CPU `max_abs=9.537e-7, max_rel=9.537e-4`（bf16 舍入级）；`qsa_attn_check` 其余用例
    PASS。
- **GPU 复验结果（2026-12-18 00:xx，B570，budget 6500）**：
  - 内核级：`gpu_kernels_check` 全 PASS（6 格式 v1/v2，max_abs ≤1.4e-6）；`mt_check` 全通过
    （Q5_K mt vs v2 max_abs=4.77e-7，其余 0~6e-7，Q6_K head 1.79e-7，argmax/GR up-mix 一致）；
    `qsa_attn_check` PASS；`batch_check` PASS；`gpu_batch_check` single max_diff=1.43e-6。
  - 设备/拷贝队列：B570 确认拿到独立 COPY-only 队列（新增启动日志
    `[gpu] copy queue: dedicated COPY-only queue`）。
  - 端到端普通贪心 30 token（`--tokens 9419 --max-new 30 --greedy`）：默认（主机池默认已改回 0）与
    `HAOMANA_HOST_POOL_MB=4096` 输出逐 token 一致；`HAOMANA_QSA_ATTN_MT=0` 在 530-token prompt
    上生成 8 token 与默认一致；`HAOMANA_XMX=1` 输出也一致（预填充 5.88s vs 6.52s，快约 10%，
    但专家槽 2816→1824、命中 85.8%→79.4%）。
  - 预填充 530-token 重复文本（66×"Explain briefly why the sky is blue."，`--max-new 8 --greedy`，
    默认）：**6.52s / 12 ms/tok ≈81.3 tok/s**（`HAOMANA_QSA_ATTN_MT=0`：6.91s，即批量注意力本轮约
    -5.6%；与之前 594t 7.33s/81.1 tok/s 同水平；本 prompt 更短且无池预载干扰）。
  - 解码：冷启动 30 token 平均 42–46 ms/tok（hit 75.9%）；160 token 热态解码 **24.9–29.3 ms/tok**
    （命中 87.2%）；`HAOMANA_CPU_EXPERT=0` 30 token 37.7 ms/tok。
  - MTP vs 普通贪心（30 token，`CPU_EXPERT=0`、无主机池）：前 16 token 完全一致，第 17 个 token
    plain→3037 ("button") vs MTP→2100 ("target")。导出分歧位置 logits：3037=17.15132 vs
    2100=17.13186，**间隔仅 0.0195**（占 top1 约 0.1%），属交接文档预期的近并列漂移（mt 多 token
    核 vs v2 单 token 核的 bf16/f32 舍入差），不是 token 逻辑错误。MTP 实测 51 ms/tok（20 轮/30 token，
    AL≈1.5，冷缓存），当前仍慢于普通解码。
  - 服务三套验收（`smoke_api` / `test_crash_recovery` / `test_session --rounds 20`，`HAOMANA_SERVER_BIN`
    → `haomana-server.exe`，`HAOMANA_GPU=1`，无主机池）：**全部 PASS**。smoke warm TTFT 326–332 ms
    （旧记录 612 ms）、流式 gap 中位 22–24 ms；crash：杀引擎后 2071 ms 结束流并报错，下一请求
    4043 ms 内自动重启引擎答"收到"；session 20 轮（40 条历史）不崩，TTFT 354–389 ms，取消 608 ms
    停止，取消后仍常驻。
- **负结果（已回退/关闭默认，保留开关供实验）**：
  - **主机 pinned 专家池默认 4096 MiB（后台预载）**：短/中会话净负。同配置 160 token：
    默认池 vs `HAOMANA_HOST_POOL_MB=0`：解码 39.8 vs 29.3 ms/tok（tok 1–10：100.9 vs 51.9 ms；
    tok 131–160 稳态 25.8 vs 24.9 ms），命中率/未命中完全一致（87.19%），加载 4.12 vs 2.95s，
    4 GiB pinned 拷贝期间 staging 抢内存带宽（stage_ms 9.26 vs 2.04），30 token 时预载仅完成
    1526/2520 就因退出停止。**已把 `HAOMANA_HOST_POOL_MB` 默认改回 0**（opt-in 仍可用）。
  - **MoE 路由专家 XMX DPAS grouped GEMM（自研 per-column dequant 版）**：独立 GPU 校验通过
    （`xmx_moe_check` 临时示例 gu/down rel_l2≈2e-3，与 bf16 舍入一致），但吞吐完全不达标：
    K=256/ff=256 单 job gu 0.280 ms/down 0.094 ms → 外推到真实 2048 维度每 job 约 18 ms，
    真实 prefill 启用即触发 TDR/device lost（`stage admitted expert ... 0x70000003`，约 2s 超时）。
    已移除该实验内核与 `HAOMANA_XMX_MOE` 开关，不改默认路径。结论：MoE DPAS 必须做 SLM 协作
    反量化瓦片（参考 Aila `GroupedGemmBf16Xe2SlmKernel`）而不是每 work-item 串行解包，需另立专项。
- 已 commit（本地，未 push）。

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
- 环境变量：`HAOMANA_GPU=1` 启用 GPU 后端；`HAOMANA_MTP=1`（或 `HAOMANA_MTP_DIR=<dir>`）启用 MTP 投机解码（`gpu_gen --mtp` 亦可；`HAOMANA_MTP_DRAFTS=1..3` 默认 1；`HAOMANA_MTP=0` 关闭）；`HAOMANA_CACHE_ADMIT`（默认 1，旧 heat 准入阈值）、`HAOMANA_CACHE_ADMIT_MAX`（默认 128，每 token 准入预算）；`HAOMANA_CACHE_LFU`（默认 1，按层 LFU 缓存）、`HAOMANA_CACHE_MARGIN`（默认 1）、`HAOMANA_CACHE_DECAY_EVERY`（默认 64）、`HAOMANA_CACHE_LRU=1` 全局 LRU（默认关闭，旧策略）；`HAOMANA_PREFAULT_EXPERTS`（默认 1，加载时预触专家 mmap 页）、`HAOMANA_HOST_POOL_ALL`（默认 0，加载全量匿名专家镜像，需大内存）、`HAOMANA_HOST_POOL_RESERVE_MB`（默认 4096）；`HAOMANA_STAGE_PUMP=1` 暂存泵（默认关闭）；`HAOMANA_PREFILL_BATCH=N`（1..64，默认 64）预填充批大小，`=1` 回退逐 token；`HAOMANA_VERIFY_PROF=1` verify 分段计时（`HAOMANA_SEG_LAYERS=1` 逐层 seg 诊断）；`HAOMANA_STAGE_DIRECT=1` 专家暂存回退直接 mmap→VRAM（默认走 pinned 缓冲，`HAOMANA_STAGE_PINNED` 旧开关不再生效）；`HAOMANA_MOE_LEGACY=1` 合并 MoE 回退逐 token；`HAOMANA_MOE_PROF=1` / `HAOMANA_MOE_GPU_PROF=1` 合并 MoE 分段诊断；`RAYON_NUM_THREADS` 覆盖默认物理核线程池（本机默认 8）；`HAOMANA_TRACE=1` 逐层打印 hidden 校验；
  `HAOMANA_PROFILE=1` 分阶段计时（会插入同步）；`HAOMANA_SEG=1` 设备时间戳分段统计；
  `HAOMANA_QSA_ATTN_OLD=1` 回到旧 64 线程 QSA attention 内核（默认用 256 线程块并行 `hm_qsa_attn_v2`）；
  `HAOMANA_HOST_POOL_MB` 主机 pinned 专家热池大小（MiB，**默认 0**——2026-12-18 实测默认 4096 会因后台预载抢带宽拖慢早期解码，已改回 opt-in；设为 4096/8192 可启用后台预载）；
  `HAOMANA_QSA_ATTN_MT=0` 关闭预填充批量注意力（回退逐 token）；`HAOMANA_QSA_ATTN_OLD=1` 同前；
  `HAOMANA_DFLASH_DIR` / `HAOMANA_DFLASH=1` 启用 DFlash2 块并行草稿（`gpu_gen --dflash <dir>` 亦可），`HAOMANA_DFLASH_BLOCK`（2..8，默认 3）、`HAOMANA_DFLASH_QUANT=bf16`（默认 q8_0）、`HAOMANA_DFLASH_NONCAUSAL=1`、`HAOMANA_DFLASH_DEBUG=1`、`HAOMANA_DFLASH_PROF=1`；`HAOMANA_VERIFY_ADMIT_ALL=1` 恢复 verify 全行专家准入（默认仅 anchor 行准入）；`HAOMANA_XMX=1` 启用 Q8/Q5_K/Q6_K(head) 稠密 DPAS（opt-in，dense 显存相应增加）；`HAOMANA_KV_QUANT=int8|k8v4` 启用 QSA KV 量化（默认 f32）；`HAOMANA_GPU_MISS_SLOTS=N`（默认 0）实验性把 miss 专家卸载到 GPU 临时槽；`HAOMANA_XMX_HEAD=0` 关闭 Q6_K head 的 XMX 打包（默认开启，仅打包 output.weight 并释放原始副本）；`HAOMANA_DFLASH_ADAPTIVE=0` 关闭自适应 verify 窗口（默认开启），`HAOMANA_DFLASH_CONF_GAP`（默认 1.0）设定保留后续草稿所需的目标 head top1-top2 logit 间隔；`HAOMANA_CACHE_POOL`（默认 25，0 关闭）LFU 共享溢出池百分比；`HAOMANA_QKV_CTX`（默认 min(max_ctx,2048)）QSA KV/raw 初始容量，超出时惰性增长并释放缓存池尾块；
  `HAOMANA_NO_WARMUP=1` 跳过启动预热前向；`HAOMANA_IDX_TOPK=N` 覆盖 indexer `top_k`
  （同时作用于 CPU oracle 与 GPU，用于在短上下文强制触发选择分支测试）。


## 2026-12-18 第三轮：剩余 P0–P2 项（GPU 实测）

- **预填充 530 token**：默认 **5.75 s（11 ms/tok ≈ 92 tok/s）**（旧 6.52–6.75 s，约 -15%）；`HAOMANA_XMX=1` **4.88 s（≈ 109 tok/s，-28%）**；两者贪心输出与基线逐 token 相同。
- **诊断（新增 env）**：`HAOMANA_PREFILL_TS=1` 逐层 20 个 GPU 时间戳（`[prefill-gpu]`：gr1+ple / att[gdn proj-recur-out, qsa proj-rope+o-attn] / gr2 / pre / routeh / jobprep / gu / act / down / cpu+comb）；`HAOMANA_MOE_PROF=1` 同时打印 `[prefill-phases]`（主机侧阶段）与 `[moe-prof]`。warm 64-token chunk 约 500 ms（XMX=1）：att 163（gdn proj 80、out 33、recur 21；qsa proj 13、rope+o 14、attn 2–7）、routed gu 115 + down 58、gr1 36 + gr2 38、ple 14、pre 21、routeh 28、sync 9。
- **多 token 内核 grid.y 分组**：`hm_gemv_bf16_mt`/`q8_0_mt`/`q5_k_mt`/`q6_k_mt`/`hm_gr_up_mix_mt` 增加 token 切片维（`grid.y = ceil(M/8)`，每切片 ≤ HM_MT_MAXM），主机 `launch_gemv_mt`/`gr_read_mt` 一次 launch 覆盖整 chunk，同权重行在 L2 共享；`mt_check` PASS、530t 文本一致。
- **MoE 标量 grouped 内核 8 token/job**：`HM_MOE_MAXM=8`、`HM_MOE_GU_TILE=1024`、`HM_MOE_DN_TILE=512`、job 指针表 8 槽（`ptr_entries = max_uses*8`）：gu 115→107、down 58→49 ms/chunk，文本一致。实测瓶颈是 per-token ALU（IQ4 查表），不是权重读取量。
- **XMX 稠密覆盖（P0-5 / P1-4）**：`HAOMANA_XMX=1` 时 Q5_K 改走原始块 `xmx_q5k(_m32)`（不再生成 Q8 重编码副本，省 ~550 MiB）；Q8_0 仅对 N,K≥1024 打包（+0.5 GiB 而非 1.56 GiB，专家缓存 2816→2496）；瓦片数 `grid_n*grid_y<128` 的小形状（hc_down N=256、k/v、shexp N=512）回退 OpenCL mt（旧 XMX 下 gr1/gr2 53→115 ms 的回归消除）。gdn proj 141→78、gdn out 46→33、qsa proj 40→13、rope+o 20→14。默认仍关闭（XMX 使解码缓存槽减少，160t 解码 31.8→33.6 ms/tok、命中 87%→81%）。新增 opt-in `HAOMANA_XMX_DECODE=1`（解码 M=1 走 `xmx_q5k`/`xmx_q8`）：实测无收益（DPAS 8 行瓦片 M=1 浪费 7/8），默认关闭。
- **负结果（均已回退/保持原状）**：预填充 chunk 64→128（每 token 成本不变、冷启动更慢 6.21 vs 5.75 s）；`HAOMANA_CPU_EXPERT=0`（总时长仅持平）；`HAOMANA_GPU_MISS_SLOTS=64`（冷 chunk routeh 28→467 ms，总 5.97 vs 5.62 s）；解码 up-mix 拆 GEMV+apply（性能持平但归约顺序变化导致第 6 个 token 分歧）；IQ4 查表提到 token 循环外（gu 无变化）。
- **KV 量化评估（P2-3）**：`HAOMANA_KV_QUANT=1|2` 预填充 5.86 vs 5.94 s、解码持平；前 18 token 与 f32 一致、第 19 个分歧（舍入级漂移），int8 与 k8v4 输出相同；维持默认 f32。
- **验收**：`gpu_kernels_check`/`mt_check`/`qsa_attn_check`/`batch_check`/`gpu_batch_check` 全 PASS；`cargo test -p haomana-engine --lib` 3/3；MTP `--mtp` 16 token 正常；服务 `smoke_api`（warm TTFT 297–298 ms）/ `test_crash_recovery` / `test_session --rounds 20` 全 PASS。
- **仍未实施**：P0-1 MoE SLM 协作反量化 DPAS grouped GEMM；P0-2 大 chunk（待 SLM MoE 后再评估）；P0-4 QSA 解码长上下文 split-K；P1-1 整 token L0 命令单（解码每层 ~16 个 barrier×3 µs ≈ 1.9 ms/token，去 barrier 有风险）；P1-2 解码 GEMV 带宽重写（实测 dense ~175 GB/s、MoE ~110 GB/s、up-mix ~50 GB/s、head XMX 318 GB/s）；P1-3 verify 窗口；P2-2 小算子融合。

## 第四轮：SLM 瓦片 XMX 稠密/分组 MoE + 热专家预载（2026-12-18 上午）

- **预填充（530t 重复文本，贪心 8，`HAOMANA_VRAM_BUDGET_MB=6500`，`HAOMANA_XMX_SLM=1`）**：2.94–2.96 s（6 ms/tok ≈180 tok/s；本轮开始时 3.35 s，P0–P2 交接时默认 6.52 s），贪心 token 与基线逐一致；短提示 `Explain briefly why the sky is blue.`（9 tok）预填充 0.49→0.38 s；解码 27–30 ms/tok 保持不变。
- **SLM 瓦片 XMX 内核（`kernels/src/xmx_gemm.cpp`，opt-in `HAOMANA_XMX_SLM=1`）**：
  - 稠密 `xmx_tile_q5k` / `xmx_tile_q8` / `xmx_tile32_q8` / `xmx_tile_q6k`：BM=64（Q8 小 N 用 BM=32）×BN=256×BK=32，32 线程 WG 协作把 A 与 VNNI B 直接由原始 GGUF 反量化进 SLM 双缓冲，`grf_size<256>`；`slm_gemm_check` 三格式 vs CPU 参考 rel_l2 ≤6.9e-7。
  - split-K `xmx_split_q8` + `hm_splitk_reduce`（N=256、K%512==0 的 hc_down，splits=16）；`split_check` rel_l2 5.3e-7。
  - MoE `xmx_moe_gu`（IQ4_XS）/ `xmx_moe_down`（Q4_K）：expert-major 分组 16 token/job，BN=512，BM=16，K 步 32；64-token chunk 下 gu 68–73 ms / down 30 ms（原标量 grouped 110/50 ms）。
  - 实测 chunk 64 分项（ms）：gr1+ple 21.5、att 52、gr2 7.4、pre 9.8、sync 8.6、routeh 7.5、gu 73、down 31；温 chunk 约 220 ms。
- **多 token GDN**：`hm_gdn_conv_gate_mt` / `hm_gdn_step3_mt`（m≥2 且 ssm_state=128 且无 MTP），recur 21→11 ms/chunk，输出逐 token 一致。
- **主机侧**：MoE 路由按 token rayon 并行（routeh 25→7.5 ms/chunk）；路由权重改一次紧凑 H2D 拷贝；PLE 去每 token `sync_inner`（持久化 pinned 槽）。`HAOMANA_PREFILL_BATCH` 运行时可调 chunk（1..1024，默认 64）。
- **热专家缓存预载（默认开，`HAOMANA_PRELOAD_HOT=0` 关闭）**：load 时 warmup 之后按 `data/hot_experts_40x256.bin` 顺序把每层配额槽填满（2816 槽中 2080 个分区槽，约 0.5 s / 3.3 GiB H2D；预载专家频次初始 0，用得少会被 LFU 替换）。注意必须在 warmup 之后预载并重置缓存簿记：warmup 的 streaming 路径会与预载槽并发（预载在 warmup 前会导致 `stage admitted expert` TDR 0x70000003）。
- **负结果（已回退，勿重复）**：
  - MoE 内核 SLM 双缓冲（67.6 KiB SLM）：gu 73→97 ms、down 31→48 ms（占用率下降/无收益）。
  - MoE 去 SLM 纯寄存器直喂 DPAS（权重寄存器转置 + 激活 L1 广播、无 barrier）：能编译（slm_size=0、grf 128）但真实 prefill TDR 0x70000003。
  - verify 窗口（m=2）启用 SLM MoE：verify 层耗时略降但端到端 MTP 仍 34 ms/tok（瓶颈是每层 CPU miss 与路由同步），已恢复 `m>=32` 门控。
  - 上轮遗留：`HAOMANA_CPU_EXPERT=0` + 大 chunk 曾在 `slot_addr` 越界 panic（`resolve_experts_stream` 时钟淘汰未限制在 `cache_pool_end` 内），本轮未修，仍建议保持 CPU miss 路径。
- **验收**：lib 单测 3/3 PASS；`gpu_kernels_check`、`mt_check`、`qsa_attn_check`、`batch_check`、`gpu_batch_check`、`slm_gemm_check`、`split_check` 全 PASS；530t 贪心输出与基线一致。新增示例 `slm_gemm_check.rs`、`split_check.rs`。

## 第五轮：直接移植 Aila/Aurex 的 BF16 grouped GEMM（2026-12-18 上午，里程碑 1）

用户明确要求照抄 Aila 架构。Aila（MIT）把预填充算力做在 **BF16 预反量化 + 大 chunk + GPU 流式专家** 上，其核心算子是 Aurex 的 `GroupedGemmBf16Xe2SlmKernel`（BM=128、BN=256、BK=16、32 线程 WG、双缓冲 24 KiB SLM → 每 Xe 核 2 个 WG）。

- **已移植内核**（`kernels/src/xmx_gemm.cpp`，注明 MIT 来源）：
  - `xmx_gg_bf16`（`HmGgBf16Xmx`）：在 Aurex 内核基础上增加 f32 输入行（加载时转 bf16，数值语义与原 GEMV 一致）、显式 `x_stride`/`y_stride`、`flags&2` silu(aux·x) 与 `flags&3` bf16 舍入尾声，f32 输出；一次发射由设备 `offsets` 解析每个专家的行区间。
  - `xmx_dequant`（`HmDequantXmx`）：GGUF Q5_K/Q8_0/Q6_K/IQ4_XS/Q4_K 原始块 → bf16 行主序；复用已对拍过的 `slm_decode32` / `decode_iq4_32` / `decode_q4k_32`，`gg_bf16_check` 验证 max_abs=0（逐位一致）。
- **实测（B570，`examples/gg_bf16_check.rs`）**：
  - 数值：跨专家/空专家/边界行/奇异 stride 全部 PASS（f32 输出 rel_l2 ≤6.4e-7）。
  - 性能：dense 形 M=512 N=8192 K=2048 **20.6 TFLOPS**；MoE band 8×256 行 N=1024 K=2048 **23.9 TFLOPS**；16×64 行 **25.1 TFLOPS（按 128 行补齐计）**；M=64 时因 BM=128 补齐为 **8.1 TFLOPS（有效）/16.2（补齐）**——比现有 SLM 瓦片内核（3.9 TFLOPS）高一个量级。
- **已接入但默认关闭的稠密路径**（`HAOMANA_XMX_GG=1`，`launch_gemv_mt` 顶部）：去量化到 48 MiB bf16 scratch 后跑 `xmx_gg_bf16`，逐 token 输出与基线一致；但 **chunk=64 下反而变慢**（530t 4.37 s vs 3.0 s）：每 64 token 都要重付全部稠密权重的去量化写回（~6 GB/chunk）+ M=64→128 补齐 + 每个 GEMM 后必须等 scratch 释放。因此保持 opt-in，等大 chunk 管线一起启用。默认路径回归 530t 3.09 s、输出与基线一致。
- **下一步（里程碑 2，Aila 真正拉开差距的地方）**：抄 Aila 的预填充主循环——chunk 1024–8192、每 token 工作区从 ~600 KiB 压到 ~90 KiB（bf16 激活 + 复用 PLE/QSA 临时区）、专家按层 band（≤16 专家）从 pinned 主机池经独立 copy 队列流式进 VRAM、`xmx_dequant` 一次 → `xmx_gg_bf16` 跑完该 band 的所有行、双 bank 重叠；dense 走同一 `xmx_dequant`+`xmx_gg_bf16`。这是把有效算力从当前 ~1 TFLOPS 推到 4 TFLOPS 级、把 180 tok/s 拉向 600+ 的唯一路径。
- **验收**：`gg_bf16_check` PASS；默认 530t 输出与基线逐 token 一致；原有内核检查保持通过（本轮未改其内核）。

## 第六轮：大 chunk + 层专家预取 + BF16 grouped GEMM 稠密（2026-12-18）

- **默认变化**：`HAOMANA_XMX_SLM` 改为默认开启（`=0` 可关）；`PREFILL_MAX_BATCH` 默认 64→1024（`HAOMANA_PREFILL_BATCH` 可调，上限 4096）；热专家预载现在填满整个缓存（含共享溢出池，2528 槽）。
- **大 chunk 流式 MoE（`moe_layer_stream_mt` + `stream_prefetch_layer`，m≥128）**：
  - 每层入口（`moe_pre_mt` 后）把该层全部专家的原始 GGUF 分片经 CPU memcpy 到 pinned、再由独立 copy 队列 DMA 到 VRAM 层缓冲（布局：全部 gate / 全部 up / 全部 down 三个连续区），生产线程与 DMA 重叠，且与当前层已排队的 dense/attention 内核并行。
  - 两层 ping-pong VRAM 缓冲（2×416 MiB；pinned 416 MiB），下一层预取覆盖上一层 MoE 计算，去掉层首同步。
  - 专属 MoE 内核 `HmMoeGuIq4Xmx` 新增独立的 `up_bases` 指针数组（模板参数第 5 个，内核 11 参数；down 未使用该参数被编译器裁剪仍为 10 参数），gate/up 可来自不同基址的连续区；`HmMoeDownQ4KXmx` 走 down 区基址。
  - 仅 GPU 计算：路由仍在主机（一次 D2H + rayon top-k），之后一次提交 16-token 专家 job 表，顺序排队 gate/up → act → down → shared down → combine，无 CPU miss、无缓存准入。
- **稠密 GG 默认化**：`HAOMANA_XMX_GG` 在 SLM 开启且 m≥128 时自动启用（ty 8/12/13/14）；530 token 预填充 profile 中全部稠密矩阵都走 `xmx_dequant + xmx_gg_bf16`。
- **实测（B570，budget 6500 MiB，贪心）**：
  - 530-token 重复提示 8 token：默认预填充 **1.96–2.12 s**（原 2.94–2.97 s，1.45×；交接初 6.52 s），输出与基线逐 token 一致；解码冷启动 60 token 33 ms/tok（74.7% 命中）。
  - 1712-token 重复提示：**4.39 s（约 390 tok/s）** vs 旧 chunk64 7.29 s（1.66×）。
  - 1088-token（chunk 1024 + 尾块 64 走旧 SLM 路径）：3.30 s vs 纯旧路径 4.71 s，输出逐 token 一致（验证新 `up_bases` 内核的旧 10 参回退路径）。
  - 验收：lib 单测 3/3；`gpu_kernels_check / mt_check / qsa_attn_check / batch_check / gpu_batch_check / slm_gemm_check / split_check / gg_bf16_check` 全 PASS。
- **负结果（已回退/避免）**：
  - 跳过缓存命中专家做紧凑分片拷贝：memcpy 任务碎片化，层耗时反而 42→45 ms（已改回全量连续拷贝）。
  - 直接 pageable mmap→VRAM copyq（不经 pinned）：层耗时 58–73 ms，远慢于 pinned 管线。
  - chunk 2048（1.28 GiB 工作区）：超出 WDDM 实际可用上限，稠密/专家被挤出后 1712 token 反而 8.5 s。
- **与 Aila 剩余差距（诚实）**：Aila 的 641–766 tok/s 来自 chunk 8192 + 745 MiB 工作区（约 91 KiB/token）；本引擎单 token 工作区仍约 653 KiB，chunk 只到 1024。当前每层预取 436 MiB 有效约 10.4 GiB/s（pinned 读写与 DMA 争主机内存带宽），单 chunk 固定 1.6–1.7 s；MoE gu/down 内核约 2.7 TFLOPS（job 按专家切分、平均行数不足 16 造成填充浪费）。要再上一个台阶需要工作区压缩（bf16/相位复用）把 chunk 提到 4096–8192、以及更高效的 MoE grouped 内核/更大 host pinned 专家池。

## 第七轮：每 token 工作区相位复用压缩 + 流式 MoE 同步修复（2026-12-18）

- **工作区压缩（纯相位复用，不改算术）**：每 token 槽位只保留跨阶段存活的 `r`、`mixed==block_out`、`inject/weights/g_gate/bases/cpu_partial`；其余阶段临时量（GR/PLE/GDN/QSA/MoE）共用 scratch pool，同阶段内 `qkv==h`、`gu==downs`、`router==acts`、`ple_key==ple_key_n==ple_normed` 等按相位复用；删除死字段 `inj_raw/q/k`。
  - 1024 槽工作区 **638.8 → 138.2 MiB（约 138 KiB/token）**；4096 槽 **553.0 MiB**，启动日志无 WDDM 驱逐。
- **修复流式 MoE 同步缺失**：在 `moe_layer_stream_mt` 的 `copyq_sync()` 之后、`xmx_moe_gu` 之前，以及 `copy_h2d_async(moe_meta_dev)` 之后、`hm_moe_act_uses_mt` 之前补 `self.bar()`（与非流式 `moe_layer_mt` 对齐）。此前缺失 barrier 让内核可能读到未就绪的任务表/meta，导致大 chunk 首 token 随机错误；补后 530t chunk1024 连跑 6 次全部与基线逐 token 一致。
- **验收（B570，`HAOMANA_VRAM_BUDGET_MB=6500`）**：
  - lib 单测 3/3；8 个内核检查示例全部 exit 0。
  - 530t（单 chunk）、1050t 混合块（1024+26，尾块 legacy）、1t 提示 60 token 解码、MTP `--mtp-drafts 1/2`（530t 首 8 token）全部与提交版基线二进制逐 token 一致。
  - 1t 解码 59 token 2.04 s（34 ms/tok，29 tok/s，缓存命中 80.2%）。
- **速度与 Aila 同机对照（B570；HaoMana=IQ4_XS GGUF，Aila=BNB-NF4，量化和提示模板不同，仅作量级参考）**：
  - HaoMana：530t chunk1024 预填充 2.21 s（240 tok/s）；1712t chunk2048/4096 预填充 3.76–3.80 s（450–455 tok/s）；4120t 预填充 36.7–38.2 s（约 108–112 tok/s，受长上下文 QSA 影响，与 chunk 1024/2048/4096 关系不大）；7837t（bench.py filler=400 原文）默认 chunk1024 预填充 96.39 s（81.3 tok/s），47 token 解码 56 ms/tok。
  - Aila（`aila推理引擎/scripts/bench.py --filler 400 --ctx 8192 --gen 48`，7860t 提示）：no-MTP 预填充 777.7 tok/s（TTFT 10.1 s），解码 30.59 tok/s（32.69 ms/tok）；`--mtp` 预填充 760.8 tok/s，解码 46.56 tok/s（21.48 ms/tok）。
  - 短提示（530t 合成 bench）：Aila pp ≈360 tok/s、tg ≈78 tok/s；HaoMana 530t 预填充 240 tok/s、解码 34 ms/tok（29 tok/s）。差距主要在长上下文 QSA 与 MoE/稠密内核有效算力。
- **负结果/观察**：chunk 4096 相对 2048/1024 在 530t/1712t/4120t 上没有显著预填充收益；不发散改 clamp（8192 需 1.1 GiB 工作区且收益未知）。长上下文（>2048）耗时随 QSA 二次增长，是下一步重点。

## 第八轮：MTP 预填充批大小修复 + 验证窗提交/缓存优化（2026-12-18）

- **根因**：`prefill_tokens` 在 MTP 开启时把预填充 chunk 强制压到 `batch=4`（`mtp_prefill_after` 的 pinned embedding 只有 5 槽），导致 530t 预填充从正常 2.0 s 膨胀到 **11.7 s**（132 个小 chunk 逐个做 MoE 路由/CPU miss）。
- **修复**：
  - 去掉 MTP 下的 `batch.min(4)` 限制；`load_mtp` 按 `max(5, prefill_batch)` 分配 pinned embedding 槽（默认 1024 槽多占约 8 MiB pinned host），`mtp_cell_run` 校验槽位。
  - `commit_verify_routes` 不再每轮同步等待 staging DMA（`sync_inner + stage_wait`），改为只入队；在下一轮 `spec_step` 的 draft 链之后统一 `stage_wait`，把等待藏进 draft 时间。
  - 大 chunk 流式 MoE 虽然不写专家缓存，但预填充路由本身是强热度信号：开启 LFU 时把 prompt 路由频率记入 `cache_freq`，首个解码 token 优先准入 prompt 热点专家。
- **实测（B570，530t 提示，贪心，MTP drafts=1）**：
  - 预填充：**11.7 s → 2.23 s（约 5.3×）**；同条件非 MTP 为 1.92 s，MTP 额外开销从 +9.7 s 降到 **+0.31 s**。
  - 预填充后 60 token 解码：普通 1.87 s（32 ms/tok，81.6% 命中）；MTP 2.07 s（35 ms/tok，80.4% 命中）。MTP 稳态每轮约 draft 4.0 ms + verify 48–50 ms + commit 0.5–1.5 ms，连续 100% 接受时 ≈26.5 ms/token，与非 MTP 稳态基本持平；冷启动缓存预热阶段仍略慢。
  - 200 token 连续生成：普通 27 ms/tok（92.0% 命中）vs MTP 30 ms/tok（91.0% 命中）。
- **验收**：lib 单测 3/3；8 个内核检查全部 exit 0；530t 普通/MTP drafts1/2 前 8 token、1050t 混合块、1t 提示 60 token 解码均与基线逐 token 一致。
- **负结果（已回退）**：把 SLM XMX grouped MoE 门槛降到 m=2 反而慢（m=2 verify 49 vs 44 ms/tok）；小窗口改为逐行 decode v2 内核（共享一次 router 同步）也慢（37 vs 30 ms/tok，且命中降到 74%）。Aila 的 MTP 优势来自其 grouped XMX 专家内核 + L0 命令回放 + CPU miss 异步重叠，使 width=2 验证只有单 token 的约 1.2× 耗时；本引擎验证窗约 1.8×，当前受每 token MoE 专家权重解码吞吐限制，需内核级突破才能让 MTP 稳定快于普通解码。


## 第九轮（续）：GDN 无屏障递推 + QSA 分片解码注意力 + 默认 4096 分块 + 显存预算核算（2026-12-19）

- **GDN 多 token 递推改为三次发射、token 路径零工作组屏障**（`hm_gdn_qk_norm_mt` / `hm_gdn_step5_mt` / `hm_gdn_out_norm_mt`，`haomana.cl`）：
  旧 `hm_gdn_step3_mt` 每个 token 步约 17 道工作组屏障（两个 RMSNorm 的 f64 归约树 + 规约），实测约 6 µs/token；新写法每线程穿一格状态列（行 0..95 在 SLM、96..127 在寄存器），通信只在 16 线程子组内，每 token 5 道屏障。
  与旧内核逐位一致（`examples/gdn_step_check`：4096 token、输出 16.7M + 状态 52 万值 0 位差），4096 token 递推 24.6 ms → 10.6 ms（6.0 → 2.35 µs/token）。
- **QSA 解码注意力分片（flash-decoding 式）**：`hm_qsa_attn_dec`（grid `[nh, nsplits]`，每片 ≤288 格，亚组宽归约打分、片内 softmax 与 V 部分和）+ `hm_qsa_attn_dec_merge`（片上在线 softmax 合并 + gate）。
  旧单头内核每头只有 1 个 256 线程工作组、冷 KV 缓存下 1.2 ms/层；分片后冷缓存 0.13–0.15 ms/层，热/冷都远快于旧路径。解码头与 MTP verify 小块（m ≤ 4）都用它；MTP draft 层的稠密草案注意力同样走分片（`use_ids=0`），4.15 ms → 0.56 ms/次。
  数值：分片输出与 f64 参考误差 0（个别 bf16 末位按分片顺序不同）；解码输出文字仍正确（“Answer: 7419.”）。
- **默认预填充分块 1024 → 4096**（`PREFILL_MAX_BATCH=4096`，工作区 553 MiB）。
- **显存预算核算补上预填充工作区**（`ws_arena_bytes`：4096 槽 arena + split partial + gg scratch + mt qsa 缓冲），dxgi 路径上限 7200 → 7000 MiB；不设 `HAOMANA_VRAM_BUDGET_MB` 时 7.8K 上下文不再在第 1 个解码 token 撞 out-of-device-memory。
- **暂存泵默认开启**（`HAOMANA_STAGE_PUMP` 默认 1）：把准入专家的 mmap→pinned 拷贝藏进下一层稠密窗口，普通解码 35 → 31 ms/tok。
- **MTP 默认 drafts=2**（3 行验证窗）：验证窗 MoE 仍占 ~52 ms，但第二张草案接受率高，7.8K 上下文 160 token 解码 35 ms/tok（drafts=1 为 37）。
- **清理**：移除 `MOE_TQ_HOST` 计时、`HAOMANA_MOE_TQ_FLAGS`/`HAOMANA_MOE_TQ_DEBUG`、`qsa_debug_dump_attn`/`qsa_debug_scores` 与 XMX tiled MoE 内核里的 benchmark flag 钩子；修正 prefill 时间戳里 QSA 子阶段的标记（`qsa[proj/attn/o]`）。
- **实测（B570 10 GB，默认 `dxgi` 预算 7000 MiB，`HAOMANA_VRAM_BUDGET_MB=6500` 亦可）**：
  - 7837 token 预填充：**9.0–9.2 s**（约 850–870 tok/s；Aila 同机同题 10.1 s / 777.7 tok/s）。
  - 7.8K 上下文稳态解码（160 token）：**31–33 ms/tok**（约 30–32 tok/s）；Aila no-MTP 32.69 ms/tok。
  - 7.8K 上下文 MTP 解码（160 token）：**35 ms/tok**（Aila MTP 21.48 ms/tok）。
  - 3887 token 预填充 4.2–4.8 s；530 token 预填充 1.9–2.0 s、解码 29 ms/tok（普通）/ 30–32（MTP）。
- **检查**：lib 单测 3/3；`moe_tq_check`、`qsa_score_check`、`gpu_kernels_check`、`mt_check`、`qsa_attn_check`、`batch_check`、`gpu_batch_check`、`slm_gemm_check`、`split_check`、`gdn_step_check` 全部 PASS；`gpu_gen` 输出正确（“Answer: 7419.”）。
