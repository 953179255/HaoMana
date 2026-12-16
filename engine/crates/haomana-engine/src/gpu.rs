//! GPU engine path (plan A): Rust host + Level Zero AOT kernels.
//!
//! Dense weights are uploaded once and stay resident in device memory. The
//! hyper-connection (GR) read/write, GDN convolution + delta-rule recurrence
//! and the MoE activations/combine run as Level Zero kernels on device-resident
//! buffers and state, so a token only syncs the host where the control flow
//! needs a value: MoE router logits (expert selection), the final logits and
//! (past the indexer top-k width) the indexer block scores. PLE, QSA attention
//! and the indexer projections/pooling/scoring run on the device with a
//! per-layer KV/raw cache in VRAM.
//!
//! Expert weights (16 GiB total, 8 of 256 used per layer) live in a VRAM cache
//! with clock eviction; misses stream through a pinned staging buffer.

use crate::cpu::{self, Model, Session};
use crate::cpu_gemv;
use crate::weight::{round_bf16, round_bf16_inplace, Weight};
use haomana_gguf::{dequant, Gguf};
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::io::Write;
use std::time::Instant;

const WG: usize = 64;
/// Default device KV/indexer cache capacity (tokens) for `GpuModel::load`.
const QSA_MAX_CTX: usize = 8192;
const QSA_MIN_CTX: usize = 256;
const QSA_MAX_CTX_LIMIT: usize = 65536;
/// Fine-grained device timestamp tracing (HAOMANA_FINE=1): records marks for
/// layer 0 into pinned_seq[1024..] while active (usize::MAX = off).
const FINE_BASE: usize = 1024;
thread_local! {
    static FINE: Cell<usize> = Cell::new(usize::MAX);
}
#[inline]
fn fine_active() -> bool {
    FINE.with(|c| c.get() != usize::MAX)
}

/// Per-token / cumulative performance counters (P0.2). Enabled by
/// `HAOMANA_STATS=1`; verbose per-token lines by `HAOMANA_STATS_VERBOSE=1`.
struct PerfCounters {
    enabled: bool,
    verbose: bool,
    tok_hits: Cell<u64>,
    tok_misses: Cell<u64>,
    tok_miss_bytes: Cell<u64>,
    tok_stage_ns: Cell<u64>,
    tok_h2d_ns: Cell<u64>,
    tok_cpu_ns: Cell<u64>,
    tokens: Cell<u64>,
    sum_hits: Cell<u64>,
    sum_misses: Cell<u64>,
    sum_miss_bytes: Cell<u64>,
    sum_stage_ns: Cell<u64>,
    sum_h2d_ns: Cell<u64>,
    sum_cpu_ns: Cell<u64>,
    sum_token_ns: Cell<u64>,
    sum_seg_ns: [Cell<u64>; 8],
    sum_launches: Cell<u64>,
    sum_barriers: Cell<u64>,
    token_index: Cell<u64>,
}

impl PerfCounters {
    fn new(enabled: bool, verbose: bool) -> Self {
        PerfCounters {
            enabled,
            verbose,
            tok_hits: Cell::new(0),
            tok_misses: Cell::new(0),
            tok_miss_bytes: Cell::new(0),
            tok_stage_ns: Cell::new(0),
            tok_h2d_ns: Cell::new(0),
            tok_cpu_ns: Cell::new(0),
            tokens: Cell::new(0),
            sum_hits: Cell::new(0),
            sum_misses: Cell::new(0),
            sum_miss_bytes: Cell::new(0),
            sum_stage_ns: Cell::new(0),
            sum_h2d_ns: Cell::new(0),
            sum_cpu_ns: Cell::new(0),
            sum_token_ns: Cell::new(0),
            sum_seg_ns: std::array::from_fn(|_| Cell::new(0)),
            sum_launches: Cell::new(0),
            sum_barriers: Cell::new(0),
            token_index: Cell::new(0),
        }
    }
}

#[inline]
fn wg(n: usize) -> u32 {
    (n.div_ceil(WG)).max(1) as u32
}

#[derive(Clone, Copy, Debug)]
pub struct DevWeight {
    pub ptr: u64,
    pub ty: u32,
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
}

#[derive(Clone, Copy)]
enum AttnW {
    Gdn {
        qkv: DevWeight,
        gate: DevWeight,
        out: DevWeight,
        alpha: DevWeight,
        beta: DevWeight,
    },
    Qsa {
        q: DevWeight,
        k: DevWeight,
        v: DevWeight,
        o: DevWeight,
        iq: DevWeight,
        ik: DevWeight,
    },
}

#[derive(Clone, Copy)]
struct MoeW {
    router: DevWeight,
    gate: DevWeight,
    up: DevWeight,
    down: DevWeight,
}

/// P1.2 batch GEMV descriptor (must match `HmBatchDesc` in haomana.cl: 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BatchDesc {
    y: u64,
    x: u64,
    w: u64,
    k: u32,
    n: u32,
    row_bytes: u32,
    ty: u32,
    row_start: u32,
    flags: u32,
    aux: u32,
    y_pos_stride: u32,
    pad: u32,
}

fn desc_of(w: &DevWeight, x: u64, y: u64, flags: u32, aux: f32, y_pos_stride: u32) -> BatchDesc {
    BatchDesc {
        y,
        x,
        w: w.ptr,
        k: w.k as u32,
        n: w.n as u32,
        row_bytes: w.row_bytes as u32,
        ty: w.ty,
        row_start: 0,
        flags,
        aux: aux.to_bits(),
        y_pos_stride,
        pad: 0,
    }
}

fn upload_descs(be: &L0Backend, descs: &[BatchDesc]) -> Result<u64, String> {
    let bytes = descs.len() * std::mem::size_of::<BatchDesc>();
    let ptr = be.alloc_device(bytes).map_err(|e| format!("alloc batch descs: {e}"))?;
    be.copy_h2d(ptr, descs.as_ptr() as *const u8, bytes)
        .map_err(|e| format!("h2d batch descs: {e}"))?;
    Ok(ptr)
}

#[derive(Clone, Copy)]
struct BatchRef {
    desc_buf: u64,
    ndesc: u32,
    max_n: usize,
    ys: [u64; 8],
}

impl BatchRef {
    fn new(desc_buf: u64, max_n: usize, ys: &[u64]) -> Self {
        let mut a = [0u64; 8];
        for (i, &y) in ys.iter().enumerate() {
            a[i] = y;
        }
        BatchRef { desc_buf, ndesc: ys.len() as u32, max_n, ys: a }
    }
}

#[derive(Clone, Copy)]
struct LayerBatches {
    gr_attn: BatchRef,
    gr_ffn: BatchRef,
    gdn: Option<BatchRef>,
    qsa: Option<BatchRef>,
    moe1: BatchRef,
}

/// Device-side GDN layer: small host-side parameters plus persistent state.
#[derive(Clone, Copy)]
struct GdnDev {
    conv_w: u64,     // f32 [conv_c, dc]
    ssm_norm: u64,   // f32 [s_dim]
    dt: u64,         // f32 [hv]
    ssm_a: u64,      // f32 [hv]
    conv_state: u64, // f32 [dc-1, conv_c]
    state: u64,      // f32 [hv, s_dim, s_dim]
}

#[derive(Clone, Copy)]
struct LayerW {
    hc_attn_down: DevWeight,
    hc_attn_up: DevWeight,
    hc_attn_inject: DevWeight,
    hc_ffn_down: DevWeight,
    hc_ffn_up: DevWeight,
    hc_ffn_inject: DevWeight,
    hc_attn_norm: u64,
    hc_ffn_norm: u64,
    gil: u64, // bf16-rounded f32 [hidden]
    gdn: Option<GdnDev>,
    attn: AttnW,
    moe: MoeW,
}

#[derive(Clone, Copy)]
struct QsaDev {
    q_norm: u64,
    k_norm: u64,
    iq_norm: u64,
    ik_norm: u64,
    k_cache: u64,   // [max_ctx][nkv*hd]
    v_cache: u64,   // [max_ctx][nkv*hd]
    raw_cache: u64, // [max_ctx][idim] raw indexer keys
    pooled: u64,    // [max_bid][idim] pooled+normed+roped indexer keys
    dead: u64,      // [idim] normed+roped key of token 0 (spare for tail cells)
}

struct ExpertInfo {
    gate_name: String,
    up_name: String,
    down_name: String,
    gate_ty: u32,
    up_ty: u32,
    down_ty: u32,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    /// Raw addresses of the mmap'd expert tensors (all experts contiguous);
    /// avoids a linear tensor-name lookup on every layer/token.
    gate_addr: usize,
    up_addr: usize,
    down_addr: usize,
    gate_rb: usize,
    up_rb: usize,
    down_rb: usize,
    ff: usize,
    hidden: usize,
}

#[inline]
unsafe fn row_slice<'a>(addr: usize, row: usize, row_bytes: usize, nrows: usize) -> &'a [u8] {
    std::slice::from_raw_parts((addr + row * row_bytes) as *const u8, nrows * row_bytes)
}

struct PleDev {
    key: DevWeight,
    value: DevWeight,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv_w: u64,
}

/// Device-resident activation workspace.
struct Ws {
    r: u64,         // [hc, n]
    xn: u64,        // [hc, n]
    xq: u64,        // [hc, n]
    gate: u64,      // [hc, n]
    lo: u64,        // [lo_len]
    inj_raw: u64,   // [hc]
    inject: u64,    // [hc]
    mixed: u64,     // [n]
    block_out: u64, // [n]
    qkv: u64,       // [conv_c]
    z: u64,         // [v_dim]
    alpha: u64,     // [hv]
    beta_raw: u64,  // [hv]
    dec: u64,       // [hv]
    beta: u64,      // [hv]
    h: u64,         // [conv_c]
    q: u64,         // [qk_dim]
    k: u64,         // [qk_dim]
    gy: u64,        // [v_dim]
    router: u64,    // [n_expert]
    gu: u64,        // [(2*topk+2)*ff]
    acts: u64,      // [(topk+1)*ff]
    downs: u64,     // [(topk+1)*n]
    weights: u64,   // [topk]
    g_gate: u64,    // [1]
    logits: u64,    // [vocab]
    ple_emb: u64,      // [n]
    ple_key: u64,      // [hc, n]
    ple_value: u64,    // [n]
    ple_key_n: u64,    // [hc, n]
    ple_query_n: u64,  // [hc, n]
    ple_gated: u64,    // [hc, n]
    ple_normed: u64,   // [hc, n]
    ple_ring: u64,     // [state_len, hc, n]
    qsa_qfull: u64,    // [nh, 2*hd] q projection (q | gate)
    qsa_qn: u64,       // [nh, hd] normed+roped q
    qsa_iq: u64,       // [ikh, idim] normed+roped indexer q
    qsa_attn: u64,     // [nh, hd] gated attention output
    qsa_scores: u64,   // [max_bid + 1] indexer block scores (+ dead key)
    qsa_logits: u64,   // [nh, max_ctx] attention score scratch
    qsa_ids: u64,      // [max_ctx] selected indexer cell ids (u32)
    bases: u64,        // [topk] device pointers of selected experts (u64)
    cpu_partial: u64,  // [n] weighted sum of CPU-computed (non-resident) experts
}

fn kernel_for(ty: u32, v2: bool) -> Result<&'static str, String> {
    match (ty, v2) {
        (30, false) => Ok("hm_gemv_bf16"),
        (8, false) => Ok("hm_gemv_q8_0"),
        (12, false) => Ok("hm_gemv_q4_k"),
        (13, false) => Ok("hm_gemv_q5_k"),
        (14, false) => Ok("hm_gemv_q6_k"),
        (23, false) => Ok("hm_gemv_iq4_xs"),
        (30, true) => Ok("hm_gemv_bf16_v2"),
        (8, true) => Ok("hm_gemv_q8_0_v2"),
        (12, true) => Ok("hm_gemv_q4_k_v2"),
        (13, true) => Ok("hm_gemv_q5_k_v2"),
        (14, true) => Ok("hm_gemv_q6_k_v2"),
        (23, true) => Ok("hm_gemv_iq4_xs_v2"),
        (other, _) => Err(format!("no GPU GEMV kernel for ggml type {other}")),
    }
}

/// Grid size for the v2 GEMV kernels (8 rows/warp-team, up to 4 batches per
/// workgroup strided by gridDim*8; keep >=144 workgroups when N allows).
#[inline]
pub fn v2_grid(n: usize) -> u32 {
    let n = n as u32;
    n.div_ceil(8).max(1).min(n.div_ceil(32).max(144))
}

fn f32_to_bf16_u16(v: f32) -> u16 {
    let b = v.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 {
        return (b >> 16) as u16;
    }
    let r = 0x7fff_u32 + ((b >> 16) & 1);
    (b.wrapping_add(r) >> 16) as u16
}

fn host_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    Weight::new(g, name)?.dequant_all()
}

fn upload_f32_vec(be: &L0Backend, v: &[f32]) -> Result<u64, String> {
    let bytes = v.len().max(1) * 4;
    let ptr = be.alloc_device(bytes).map_err(|e| format!("alloc f32 vec: {e}"))?;
    if !v.is_empty() {
        be.copy_h2d(ptr, v.as_ptr() as *const u8, v.len() * 4)
            .map_err(|e| format!("h2d f32 vec: {e}"))?;
    }
    Ok(ptr)
}

fn upload_weight(be: &L0Backend, g: &Gguf, name: &str, as_bf16: bool) -> Result<DevWeight, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let ne0 = *t.dims.first().ok_or_else(|| format!("{name}: no dims"))? as usize;
    let nrows: usize = t.dims.iter().skip(1).product::<u64>().max(1) as usize;
    let data = g.tensor_bytes(t);
    if as_bf16 {
        let n = nrows * ne0;
        if t.ggml_type != 0 || data.len() < n * 4 {
            return Err(format!("{name}: expected F32 for bf16 upload"));
        }
        let mut out = vec![0u16; n];
        for i in 0..n {
            let v = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            out[i] = f32_to_bf16_u16(v);
        }
        let bytes = n * 2;
        let ptr = be.alloc_device(bytes).map_err(|e| format!("alloc {name}: {e}"))?;
        be.copy_h2d(ptr, out.as_ptr() as *const u8, bytes)
            .map_err(|e| format!("h2d {name}: {e}"))?;
        return Ok(DevWeight { ptr, ty: 30, k: ne0, n: nrows, row_bytes: ne0 * 2 });
    }
    let row_bytes = dequant::row_byte_size(t.ggml_type, ne0)
        .ok_or_else(|| format!("{name}: unsupported type {}", t.ggml_type))?;
    let bytes = row_bytes * nrows;
    if data.len() < bytes {
        return Err(format!("{name}: short tensor data {} < {bytes}", data.len()));
    }
    let ptr = be
        .alloc_device(bytes)
        .map_err(|e| format!("alloc {name} ({bytes} B): {e}"))?;
    be.copy_h2d(ptr, data.as_ptr(), bytes)
        .map_err(|e| format!("h2d {name}: {e}"))?;
    Ok(DevWeight { ptr, ty: t.ggml_type, k: ne0, n: nrows, row_bytes })
}

static NEXT_STATE_TAG: AtomicU64 = AtomicU64::new(1);

/// GPU-backed Qwen4-Exp model.
pub struct GpuModel {
    pub model: Model,
    be: L0Backend,
    layers: Vec<LayerW>,
    batches: Vec<LayerBatches>,
    batch_gr_out: BatchRef,
    batch_ple: Option<BatchRef>,
    qsa_devs: Vec<Option<QsaDev>>,
    rope_inv: u64, // [n_rot/2] f64 RoPE inverse frequencies
    expert_info: Vec<ExpertInfo>,
    head: DevWeight,
    out_hc_norm: u64,
    out_hc_down: DevWeight,
    out_hc_up: DevWeight,
    ple: Option<PleDev>,
    // activation / state workspace for the device pipeline
    ws: Ws,
    pinned_router: u64,
    pinned_bases: u64,
    pinned_cpu_partial: u64,
    pinned_mixed: u64,
    pinned_r: u64,
    pinned_logits: u64,
    pinned_seq: u64,
    pinned_scores: u64,
    // expert staging + cache
    pinned_exp: u64,
    _pinned_exp_bytes: usize,
    pub dense_bytes: usize,
    slot_bytes: usize,
    cache_slots: usize,
    dev_cache: u64,
    cache_map: RefCell<HashMap<u32, usize>>,
    cache_slot_key: RefCell<Vec<Option<u32>>>,
    cache_ref: RefCell<Vec<bool>>,
    cache_inflight: RefCell<Vec<bool>>,
    cache_hand: Cell<usize>,
    cache_hits: Cell<u64>,
    cache_misses: Cell<u64>,
    state_tag: u64,
    quiet: Cell<bool>,
    qsa_max_ctx: usize,
    gemv_v1: bool,
    perf: PerfCounters,
    // P2: CPU expert path + selective cache admission
    cpu_expert: bool,
    admit_threshold: u16,
    admit_max: usize,
    admit_left: Cell<usize>,
    heat: RefCell<Vec<Vec<u16>>>,
    token_count: Cell<u64>,
    pending_staging: RefCell<Vec<(u32, u32, u32)>>,
    route_order: RefCell<Vec<usize>>,
    route_trace: RefCell<Option<std::fs::File>>,
}

impl GpuModel {
    pub fn load(trunk: impl AsRef<std::path::Path>, ple_path: Option<impl AsRef<std::path::Path>>) -> Result<Self, String> {
        Self::load_with_ctx(trunk, ple_path, QSA_MAX_CTX)
    }

    /// Load with an explicit device KV/indexer cache capacity (`max_ctx`, clamped
    /// to [256, 65536]); `load` keeps the default 8192 used by the examples.
    pub fn load_with_ctx(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        // Query the WDDM budget before our own allocations so CurrentUsage only
        // reflects other desktop applications.
        let (budget, budget_src) = crate::vram::effective_budget();
        let model = Model::load(trunk, ple_path)?;
        let cfg = model.cfg.clone();
        let g = &model.g;
        let be = L0Backend::new().map_err(|e| format!("Level Zero init: {e}"))?;
        eprintln!(
            "[gpu] device: {:?} (init {:.2}s), memory heaps: {:?}",
            be.device_info().map(|i| i.name).unwrap_or_default(),
            t0.elapsed().as_secs_f32(),
            be.memory_properties().iter().map(|(n, b)| format!("{n}={:.2}GiB", *b as f64 / 1073741824.0)).collect::<Vec<_>>()
        );

        let mut dense_bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut qsa_devs = Vec::with_capacity(cfg.n_layer);
        let mut expert_info = Vec::with_capacity(cfg.n_layer);
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let hc_dim = cfg.hc * n;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let ikh = cfg.idx_heads;
        let idim = cfg.idx_dim;
        let max_ctx = max_ctx_req.clamp(QSA_MIN_CTX, QSA_MAX_CTX_LIMIT);
        let max_bid = max_ctx / cfg.idx_block.max(1);
        let inv_freq: Vec<f64> = (0..cfg.n_rot / 2)
            .map(|i| (cfg.rope_theta as f64).powf(-2.0 * i as f64 / cfg.n_rot as f64))
            .collect();
        let inv_freq_bytes = inv_freq.len() * 8;
        let rope_inv = be
            .alloc_device(inv_freq_bytes.max(1))
            .map_err(|e| format!("alloc rope inv freq: {e}"))?;
        be.copy_h2d(rope_inv, inv_freq.as_ptr() as *const u8, inv_freq_bytes)
            .map_err(|e| format!("h2d rope inv freq: {e}"))?;

        for layer in 0..cfg.n_layer {
            let up = |suffix: &str| -> Result<DevWeight, String> {
                let name = format!("blk.{layer}.{suffix}");
                upload_weight(&be, g, &name, false)
            };
            let hc_attn_down = up("hc_attn_down.weight")?;
            let hc_attn_up = up("hc_attn_up.weight")?;
            let hc_attn_inject = up("hc_attn_inject.weight")?;
            let hc_ffn_down = up("hc_ffn_down.weight")?;
            let hc_ffn_up = up("hc_ffn_up.weight")?;
            let hc_ffn_inject = up("hc_ffn_inject.weight")?;
            let hc_attn_norm =
                upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.hc_attn_norm.weight"))?)?;
            let hc_ffn_norm =
                upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.hc_ffn_norm.weight"))?)?;
            let mut gil_v = host_vec(g, &format!("blk.{layer}.ffn_gate_inp_shexp.weight"))?;
            round_bf16_inplace(&mut gil_v);
            let gil = upload_f32_vec(&be, &gil_v)?;

            let (attn, gdn, qdev) = if cfg.recurrent_layers[layer] {
                let qkv = up("attn_qkv.weight")?;
                let gate = up("attn_gate.weight")?;
                let out = up("ssm_out.weight")?;
                let alpha = up("ssm_alpha.weight")?;
                let beta = up("ssm_beta.weight")?;
                let conv_w = upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.ssm_conv1d.weight"))?)?;
                let ssm_norm = upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.ssm_norm.weight"))?)?;
                let dt = upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.ssm_dt.bias"))?)?;
                let ssm_a = upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.ssm_a"))?)?;
                let conv_state = be
                    .alloc_device((cfg.ssm_d_conv - 1) * cfg.ssm_conv_channels * 4)
                    .map_err(|e| format!("alloc conv state L{layer}: {e}"))?;
                let sn = cfg.ssm_v_heads * cfg.ssm_state * cfg.ssm_state;
                let state = be
                    .alloc_device(sn * 4)
                    .map_err(|e| format!("alloc ssm state L{layer} ({} MiB): {e}", sn * 4 / 1048576))?;
                (
                    AttnW::Gdn { qkv, gate, out, alpha, beta },
                    Some(GdnDev { conv_w, ssm_norm, dt, ssm_a, conv_state, state }),
                    None,
                )
            } else {
                let q = up("attn_q.weight")?;
                let k = up("attn_k.weight")?;
                let v = up("attn_v.weight")?;
                let o = up("attn_output.weight")?;
                let iq = up("indexer.q_proj.weight")?;
                let ik = up("indexer.k_proj.weight")?;
                let q_norm =
                    upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.attn_q_norm.weight"))?)?;
                let k_norm =
                    upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.attn_k_norm.weight"))?)?;
                let iq_norm =
                    upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.indexer.q_norm.weight"))?)?;
                let ik_norm =
                    upload_f32_vec(&be, &host_vec(g, &format!("blk.{layer}.indexer.k_norm.weight"))?)?;
                let k_cache = be
                    .alloc_device(max_ctx * nkv * hd * 4)
                    .map_err(|e| format!("alloc qsa k cache L{layer}: {e}"))?;
                let v_cache = be
                    .alloc_device(max_ctx * nkv * hd * 4)
                    .map_err(|e| format!("alloc qsa v cache L{layer}: {e}"))?;
                let raw_cache = be
                    .alloc_device(max_ctx * idim * 4)
                    .map_err(|e| format!("alloc qsa raw cache L{layer}: {e}"))?;
                let pooled = be
                    .alloc_device(max_bid * idim * 4)
                    .map_err(|e| format!("alloc qsa pooled L{layer}: {e}"))?;
                let dead = be
                    .alloc_device(idim * 4)
                    .map_err(|e| format!("alloc qsa dead key L{layer}: {e}"))?;
                (
                    AttnW::Qsa { q, k, v, o, iq, ik },
                    None,
                    Some(QsaDev {
                        q_norm,
                        k_norm,
                        iq_norm,
                        ik_norm,
                        k_cache,
                        v_cache,
                        raw_cache,
                        pooled,
                        dead,
                    }),
                )
            };
            qsa_devs.push(qdev);

            let router = upload_weight(&be, g, &format!("blk.{layer}.ffn_gate_inp.weight"), true)?;
            let sgate = up("ffn_gate_shexp.weight")?;
            let sup = up("ffn_up_shexp.weight")?;
            let sdown = up("ffn_down_shexp.weight")?;
            let moe = MoeW { router, gate: sgate, up: sup, down: sdown };

            // Expert tensor geometry (weights stay in the mmap; staged per token).
            let find_expert = |suffix: &str| -> Result<(String, u32, usize, usize), String> {
                let name = format!("blk.{layer}.{suffix}");
                let w = Weight::new(g, &name)?;
                Ok((name, w.ty, w.ne0, w.nrows / cfg.n_expert))
            };
            let (gate_name, gate_ty, gate_k, gate_rows) = find_expert("ffn_gate_exps.weight")?;
            let (up_name, up_ty, up_k, up_rows) = find_expert("ffn_up_exps.weight")?;
            let (down_name, down_ty, down_k, down_rows) = find_expert("ffn_down_exps.weight")?;
            if gate_k != n || gate_rows != ff || up_k != n || up_rows != ff || down_k != ff || down_rows != n {
                return Err(format!(
                    "experts L{layer}: unexpected geometry gate({gate_k}x{gate_rows}) up({up_k}x{up_rows}) down({down_k}x{down_rows})"
                ));
            }
            let gate_rb = dequant::row_byte_size(gate_ty, gate_k).unwrap();
            let up_rb = dequant::row_byte_size(up_ty, up_k).unwrap();
            let down_rb = dequant::row_byte_size(down_ty, down_k).unwrap();
            let gate_bytes = gate_rows * gate_rb;
            let up_bytes = up_rows * up_rb;
            let down_bytes = down_rows * down_rb;
            let gate_addr = g.tensor(&gate_name).map(|t| g.tensor_bytes(t).as_ptr() as usize).unwrap_or(0);
            let up_addr = g.tensor(&up_name).map(|t| g.tensor_bytes(t).as_ptr() as usize).unwrap_or(0);
            let down_addr = g.tensor(&down_name).map(|t| g.tensor_bytes(t).as_ptr() as usize).unwrap_or(0);
            if gate_addr == 0 || up_addr == 0 || down_addr == 0 {
                return Err(format!("experts L{layer}: empty tensor mapping"));
            }
            expert_info.push(ExpertInfo {
                gate_name,
                up_name,
                down_name,
                gate_ty,
                up_ty,
                down_ty,
                gate_bytes,
                up_bytes,
                down_bytes,
                gate_addr,
                up_addr,
                down_addr,
                gate_rb,
                up_rb,
                down_rb,
                ff,
                hidden: n,
            });
            layers.push(LayerW {
                hc_attn_down,
                hc_attn_up,
                hc_attn_inject,
                hc_ffn_down,
                hc_ffn_up,
                hc_ffn_inject,
                hc_attn_norm,
                hc_ffn_norm,
                gil,
                gdn,
                attn,
                moe,
            });
        }

        let head = upload_weight(&be, g, "output.weight", false)?;
        let out_hc_norm = upload_f32_vec(&be, &host_vec(g, "output_hc_norm.weight")?)?;
        let out_hc_down = upload_weight(&be, g, "output_hc_down.weight", false)?;
        let out_hc_up = upload_weight(&be, g, "output_hc_up.weight", false)?;

        let ple = if let Some(pl) = cfg.ple_layer {
            let key = upload_weight(&be, g, &format!("blk.{pl}.ple_key.weight"), false)?;
            let value = upload_weight(&be, g, &format!("blk.{pl}.ple_value.weight"), false)?;
            let norm_key = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_key.weight"))?)?;
            let norm_query = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_query.weight"))?)?;
            let norm_conv = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_conv.weight"))?)?;
            let conv_w = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_conv1d.weight"))?)?;
            Some(PleDev { key, value, norm_key, norm_query, norm_conv, conv_w })
        } else {
            None
        };

        // Sum up everything uploaded (for the VRAM report).
        let mut acc = |w: &DevWeight| dense_bytes += w.row_bytes * w.n;
        for l in &layers {
            acc(&l.hc_attn_down);
            acc(&l.hc_attn_up);
            acc(&l.hc_attn_inject);
            acc(&l.hc_ffn_down);
            acc(&l.hc_ffn_up);
            acc(&l.hc_ffn_inject);
            match &l.attn {
                AttnW::Gdn { qkv, gate, out, alpha, beta } => {
                    for w in [qkv, gate, out, alpha, beta] {
                        acc(w);
                    }
                }
                AttnW::Qsa { q, k, v, o, iq, ik } => {
                    for w in [q, k, v, o, iq, ik] {
                        acc(w);
                    }
                }
            }
            acc(&l.moe.router);
            acc(&l.moe.gate);
            acc(&l.moe.up);
            acc(&l.moe.down);
        }
        acc(&head);
        acc(&out_hc_down);
        acc(&out_hc_up);
        if let Some(p) = &ple {
            acc(&p.key);
            acc(&p.value);
        }

        let topk = cfg.n_expert_used;
        let env_flag = |name: &str, default: bool| -> bool {
            std::env::var(name)
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(default)
        };
        let cpu_expert = env_flag("HAOMANA_CPU_EXPERT", true);
        let admit_threshold = std::env::var("HAOMANA_CACHE_ADMIT")
            .ok()
            .and_then(|v| v.trim().parse::<u16>().ok())
            .unwrap_or(2);
        // Default 64 (plan baseline 16): with 40 layers x 8 experts = 320
        // selections per token, a 16/token budget needs ~192 tokens to fill the
        // 3072-slot cache; measured 40-token ablation: 16 -> 26.6% hit,
        // 64 -> 65.3% (warmup included) and ~90% steady state.
        let admit_max = std::env::var("HAOMANA_CACHE_ADMIT_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(1);
        let slot_bytes = expert_info[0].gate_bytes + expert_info[0].up_bytes + expert_info[0].down_bytes;
        let pinned_slots = topk.max(admit_max);
        let pinned_exp_bytes = pinned_slots * slot_bytes;
        let pinned_exp = be.alloc_host_pinned(pinned_exp_bytes).map_err(|e| format!("alloc pinned experts: {e}"))?;

        // Device activation workspace.
        let f32buf = |count: usize, what: &str| -> Result<u64, String> {
            be.alloc_device(count.max(1) * 4).map_err(|e| format!("alloc ws {what}: {e}"))
        };
        let s_dim = cfg.ssm_state;
        let hv = cfg.ssm_v_heads;
        let hk = cfg.ssm_k_heads;
        let conv_c = cfg.ssm_conv_channels;
        let v_dim = cfg.ssm_value_dim;
        let lr = cfg.hc_lr;
        let lo_len = layers
            .iter()
            .map(|l| l.hc_attn_down.n.max(l.hc_ffn_down.n))
            .max()
            .unwrap_or(lr)
            .max(lr)
            .max(out_hc_down.n);
        let ws = Ws {
            r: f32buf(hc_dim, "r")?,
            xn: f32buf(hc_dim, "xn")?,
            xq: f32buf(hc_dim, "xq")?,
            gate: f32buf(hc_dim, "gate")?,
            lo: f32buf(lo_len, "lo")?,
            inj_raw: f32buf(cfg.hc, "inj_raw")?,
            inject: f32buf(cfg.hc, "inject")?,
            mixed: f32buf(n, "mixed")?,
            block_out: f32buf(n, "block_out")?,
            qkv: f32buf(conv_c, "qkv")?,
            z: f32buf(v_dim, "z")?,
            alpha: f32buf(hv, "alpha")?,
            beta_raw: f32buf(hv, "beta_raw")?,
            dec: f32buf(hv, "dec")?,
            beta: f32buf(hv, "beta")?,
            h: f32buf(conv_c, "h")?,
            q: f32buf(hk * s_dim, "q")?,
            k: f32buf(hk * s_dim, "k")?,
            gy: f32buf(v_dim, "gy")?,
            router: f32buf(cfg.n_expert, "router")?,
            gu: f32buf((2 * topk + 2) * ff, "gu")?,
            acts: f32buf((topk + 1) * ff, "acts")?,
            downs: f32buf((topk + 1) * n, "downs")?,
            weights: f32buf(topk, "weights")?,
            g_gate: f32buf(1, "g_gate")?,
            logits: f32buf(cfg.vocab_size, "logits")?,
            ple_emb: f32buf(n, "ple_emb")?,
            ple_key: f32buf(hc_dim, "ple_key")?,
            ple_value: f32buf(n, "ple_value")?,
            ple_key_n: f32buf(hc_dim, "ple_key_n")?,
            ple_query_n: f32buf(hc_dim, "ple_query_n")?,
            ple_gated: f32buf(hc_dim, "ple_gated")?,
            ple_normed: f32buf(hc_dim, "ple_normed")?,
            ple_ring: f32buf((cfg.ple_conv_kernel.max(1) - 1).max(1) * cfg.ple_dilation * hc_dim, "ple_ring")?,
            qsa_qfull: f32buf(nh * 2 * hd, "qsa_qfull")?,
            qsa_qn: f32buf(nh * hd, "qsa_qn")?,
            qsa_iq: f32buf(ikh * idim, "qsa_iq")?,
            qsa_attn: f32buf(nh * hd, "qsa_attn")?,
            qsa_scores: f32buf(max_bid + 2, "qsa_scores")?,
            qsa_logits: f32buf(nh * max_ctx, "qsa_logits")?,
            qsa_ids: f32buf(max_ctx, "qsa_ids")?,
            bases: be.alloc_device(topk * 8).map_err(|e| format!("alloc ws bases: {e}"))?,
            cpu_partial: f32buf(n, "cpu_partial")?,
        };
        let pinned_router = be.alloc_host_pinned(cfg.n_expert * 4).map_err(|e| format!("alloc pinned_router: {e}"))?;
        let pinned_bases = be.alloc_host_pinned(topk * 8).map_err(|e| format!("alloc pinned_bases: {e}"))?;
        let pinned_cpu_partial = be.alloc_host_pinned(n * 4).map_err(|e| format!("alloc pinned_cpu_partial: {e}"))?;
        let pinned_mixed = be.alloc_host_pinned(n * 4).map_err(|e| format!("alloc pinned_mixed: {e}"))?;
        let pinned_r = be.alloc_host_pinned(hc_dim * 4).map_err(|e| format!("alloc pinned_r: {e}"))?;
        let pinned_logits = be.alloc_host_pinned(cfg.vocab_size * 4).map_err(|e| format!("alloc pinned_logits: {e}"))?;
        let pinned_seq = be.alloc_host_pinned(2048 * 8).map_err(|e| format!("alloc pinned_seq: {e}"))?;
        let pinned_scores = be
            .alloc_host_pinned((max_bid + 2) * 4)
            .map_err(|e| format!("alloc pinned_scores: {e}"))?;

        // P1.2 batch descriptors (static per layer; QSA K/V/raw use y_pos_stride*pos).
        // y pointers are also kept host-side: the kernel receives them as pointer
        // arguments (see hm_gemv_batch).
        let mk_batch = |descs: &[BatchDesc], max_n: usize| -> Result<BatchRef, String> {
            let buf = upload_descs(&be, descs)?;
            let ys: Vec<u64> = descs.iter().map(|d| d.y).collect();
            Ok(BatchRef::new(buf, max_n, &ys))
        };
        let mut batches: Vec<LayerBatches> = Vec::with_capacity(cfg.n_layer);
        for layer in 0..cfg.n_layer {
            let lw = &layers[layer];
            let inv_hc = 1.0f32 / cfg.hc as f32;
            let gr_attn = mk_batch(
                &[
                    desc_of(&lw.hc_attn_down, ws.xq, ws.lo, 2, inv_hc, 0),
                    desc_of(&lw.hc_attn_inject, ws.xq, ws.inject, 1, 0.0, 0),
                ],
                256,
            )?;
            let gr_ffn = mk_batch(
                &[
                    desc_of(&lw.hc_ffn_down, ws.xq, ws.lo, 2, inv_hc, 0),
                    desc_of(&lw.hc_ffn_inject, ws.xq, ws.inject, 1, 0.0, 0),
                ],
                256,
            )?;
            let gdn = match lw.attn {
                AttnW::Gdn { qkv, gate, out: _, alpha, beta } => Some(mk_batch(
                    &[
                        desc_of(&qkv, ws.mixed, ws.qkv, 0, 0.0, 0),
                        desc_of(&gate, ws.mixed, ws.z, 0, 0.0, 0),
                        desc_of(&alpha, ws.mixed, ws.alpha, 0, 0.0, 0),
                        desc_of(&beta, ws.mixed, ws.beta_raw, 0, 0.0, 0),
                    ],
                    8192,
                )?),
                _ => None,
            };
            let qsa = match (lw.attn, qsa_devs[layer]) {
                (AttnW::Qsa { q, k, v, o: _, iq, ik }, Some(qd)) => Some(mk_batch(
                    &[
                        desc_of(&q, ws.mixed, ws.qsa_qfull, 0, 0.0, 0),
                        desc_of(&k, ws.mixed, qd.k_cache, 0, 0.0, (nkv * hd * 4) as u32),
                        desc_of(&v, ws.mixed, qd.v_cache, 0, 0.0, (nkv * hd * 4) as u32),
                        desc_of(&iq, ws.mixed, ws.qsa_iq, 0, 0.0, 0),
                        desc_of(&ik, ws.mixed, qd.raw_cache, 0, 0.0, (idim * 4) as u32),
                    ],
                    8192,
                )?),
                _ => None,
            };
            let gu_sg = ws.gu + ((2 * topk) * ff) as u64 * 4;
            let gu_su = ws.gu + ((2 * topk + 1) * ff) as u64 * 4;
            let moe1 = mk_batch(
                &[
                    desc_of(&lw.moe.router, ws.mixed, ws.router, 0, 0.0, 0),
                    desc_of(&lw.moe.gate, ws.mixed, gu_sg, 0, 0.0, 0),
                    desc_of(&lw.moe.up, ws.mixed, gu_su, 0, 0.0, 0),
                ],
                512,
            )?;
            batches.push(LayerBatches { gr_attn, gr_ffn, gdn, qsa, moe1 });
        }
        let batch_gr_out = mk_batch(&[desc_of(&out_hc_down, ws.xq, ws.lo, 2, 1.0f32 / cfg.hc as f32, 0)], 256)?;
        let batch_ple = match &ple {
            Some(p) => Some(mk_batch(
                &[
                    desc_of(&p.key, ws.ple_emb, ws.ple_key, 0, 0.0, 0),
                    desc_of(&p.value, ws.ple_emb, ws.ple_value, 0, 0.0, 0),
                ],
                8192,
            )?),
            None => None,
        };

        // Expert VRAM cache: keep the total resident working set (~8.9 GiB with
        // 4352 slots) inside the WDDM residency budget; past ~9 GiB the driver
        // starts evicting dense weights to shared system memory (the 417 MB
        // Q6_K head GEMV was measured 4.5 ms resident vs 26 ms evicted).
        let extra = 96u64 * 1024 * 1024; // states + workspace + small weights + logits
        let avail = budget.saturating_sub(dense_bytes as u64 + extra);
        let mut want = ((avail / slot_bytes as u64) as usize / 256) * 256;
        let mut cache_slots = 0usize;
        let mut dev_cache = 0u64;
        while want >= 64 {
            let bytes = want * slot_bytes;
            match be.alloc_device(bytes) {
                Ok(p) => {
                    cache_slots = want;
                    dev_cache = p;
                    break;
                }
                Err(e) => {
                    eprintln!("[gpu] expert cache alloc {want} slots failed: {e}");
                    want -= 256;
                }
            }
        }
        if cache_slots == 0 {
            return Err("cannot allocate any expert cache slots".into());
        }

        let cache_map = RefCell::new(HashMap::new());
        let cache_slot_key = RefCell::new(vec![None; cache_slots]);
        let cache_ref = RefCell::new(vec![false; cache_slots]);
        let cache_inflight = RefCell::new(vec![false; cache_slots]);
        let cache_hand = Cell::new(0usize);

        eprintln!(
            "[gpu] dense weights resident: {:.2} GiB; expert cache: {} slots x {:.2} MiB = {:.2} GiB ({} of {} experts); staging {:.2} MiB; budget {:.0} MiB ({}); ctx {}; load {:.2}s",
            dense_bytes as f64 / 1073741824.0,
            cache_slots,
            slot_bytes as f64 / 1048576.0,
            (cache_slots * slot_bytes) as f64 / 1073741824.0,
            cache_slots,
            cfg.n_layer * cfg.n_expert,
            pinned_exp_bytes as f64 / 1048576.0,
            budget as f64 / 1048576.0,
            budget_src,
            max_ctx,
            t0.elapsed().as_secs_f32()
        );
        eprintln!(
            "[gpu] expert path: cpu_expert={} admit_threshold={} admit_max={} pinned_slots={}",
            cpu_expert, admit_threshold, admit_max, pinned_slots
        );
        let m = GpuModel {
            model,
            be,
            layers,
            batches,
            batch_gr_out,
            batch_ple,
            qsa_devs,
            rope_inv,
            expert_info,
            head,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            ple,
            ws,
            pinned_router,
            pinned_bases,
            pinned_cpu_partial,
            pinned_mixed,
            pinned_r,
            pinned_logits,
            pinned_seq,
            pinned_scores,
            pinned_exp,
            _pinned_exp_bytes: pinned_exp_bytes,
            dense_bytes,
            slot_bytes,
            cache_slots,
            dev_cache,
            cache_map,
            cache_slot_key,
            cache_ref,
            cache_inflight,
            cache_hand,
            cache_hits: Cell::new(0),
            cache_misses: Cell::new(0),
            state_tag: NEXT_STATE_TAG.fetch_add(1, AtomicOrdering::SeqCst),
            quiet: Cell::new(true),
            qsa_max_ctx: max_ctx,
            gemv_v1: std::env::var_os("HAOMANA_GEMV_V1")
                .map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | ""))
                .unwrap_or(false),
            cpu_expert,
            admit_threshold,
            admit_max,
            admit_left: Cell::new(admit_max),
            heat: RefCell::new(vec![vec![0u16; cfg.n_expert]; cfg.n_layer]),
            token_count: Cell::new(0),
            pending_staging: RefCell::new(Vec::new()),
            route_order: RefCell::new(Vec::with_capacity(cfg.n_expert)),
            route_trace: RefCell::new(match std::env::var("HAOMANA_ROUTE_TRACE") {
                Ok(p) if !p.trim().is_empty() => match std::fs::File::create(p.trim()) {
                    Ok(f) => {
                        eprintln!("[gpu] route trace -> {}", p.trim());
                        Some(f)
                    }
                    Err(e) => {
                        eprintln!("[gpu] route trace open failed: {e}");
                        None
                    }
                },
                _ => None,
            }),
            perf: PerfCounters::new(
                std::env::var_os("HAOMANA_STATS").map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | "")).unwrap_or(false),
                std::env::var_os("HAOMANA_STATS_VERBOSE").map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | "")).unwrap_or(false),
            ),
        };
        // Warm up every kernel (first launch sets up pipelines) and the expert
        // cache with one dummy forward; the scratch session's state is zeroed
        // again for the first real session (fresh state tag).
        if std::env::var_os("HAOMANA_NO_WARMUP").is_none() {
            let t = Instant::now();
            let mut scratch = Session::new(&m.model);
            m.forward_token(&mut scratch, 0)?;
            m.cache_hits.set(0);
            m.cache_misses.set(0);
            eprintln!("[gpu] warmup forward {:.2}s", t.elapsed().as_secs_f32());
        }
        m.quiet.set(false);
        Ok(m)
    }

    #[inline]
    fn bar(&self) -> Result<(), String> {
        self.be.append_barrier().map_err(|e| e.to_string())
    }

    fn seq_mark(&self, idx: usize) -> Result<(), String> {
        self.be
            .append_timestamp(self.pinned_seq + (idx as u64) * 8)
            .map_err(|e| format!("timestamp: {e}"))
    }

    /// Record a fine-grained device timestamp when fine tracing is active.
    #[inline]
    fn fm(&self) {
        let i = FINE.with(|c| c.get());
        if i != usize::MAX {
            let _ = self.be.append_timestamp(self.pinned_seq + ((FINE_BASE + i) as u64) * 8);
            FINE.with(|c| c.set(i + 1));
        }
    }

    #[inline]
    fn gemv_v2_active(&self, w: &DevWeight) -> bool {
        !self.gemv_v1 && w.n >= 64
    }

    fn enqueue_gemv(&self, w: &DevWeight, x: u64, y: u64) -> Result<(), String> {
        self.enqueue_gemv_flags(w, x, y, 0)
    }

    /// GEMV with v2 `flags` (bit0 = round output to bf16). Small matrices and
    /// `HAOMANA_GEMV_V1=1` fall back to the v1 kernel (flags must then be 0).
    fn enqueue_gemv_flags(&self, w: &DevWeight, x: u64, y: u64, flags: u32) -> Result<(), String> {
        let v2 = self.gemv_v2_active(w);
        let name = kernel_for(w.ty, v2)?;
        if v2 {
            self.be
                .launch_wg(
                    name,
                    &[
                        KernelArg::Ptr(y),
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(w.ptr),
                        KernelArg::U32(w.n as u32),
                        KernelArg::U32(w.k as u32),
                        KernelArg::U32(flags),
                    ],
                    [v2_grid(w.n), 1, 1],
                    256,
                )
                .map_err(|e| format!("launch {name}: {e}"))
        } else {
            debug_assert_eq!(flags, 0);
            self.be
                .launch(
                    name,
                    &[
                        KernelArg::Ptr(y),
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(w.ptr),
                        KernelArg::U32(w.n as u32),
                        KernelArg::U32(w.k as u32),
                    ],
                    [w.n as u32, 1, 1],
                )
                .map_err(|e| format!("launch {name}: {e}"))
        }
    }

    fn launch_batch(&self, b: &BatchRef, pos: u32) -> Result<(), String> {
        self.be
            .launch_wg(
                "hm_gemv_batch",
                &[
                    KernelArg::Ptr(b.desc_buf),
                    KernelArg::U32(b.ndesc),
                    KernelArg::U32(pos),
                    KernelArg::Ptr(b.ys[0]),
                    KernelArg::Ptr(b.ys[1]),
                    KernelArg::Ptr(b.ys[2]),
                    KernelArg::Ptr(b.ys[3]),
                    KernelArg::Ptr(b.ys[4]),
                    KernelArg::Ptr(b.ys[5]),
                    KernelArg::Ptr(b.ys[6]),
                    KernelArg::Ptr(b.ys[7]),
                ],
                [v2_grid(b.max_n), b.ndesc, 1],
                256,
            )
            .map_err(|e| format!("hm_gemv_batch: {e}"))
    }

    // -------------------------------------------------------- device GR kernels

    /// Hyper-connection read on device: optional fused previous write (r update
    /// from block_out/inject) + RMSNorm -> xn/xq -> batch GEMV (down -> lo with
    /// silu/bf16 rounding fused, inject -> inject bf16) -> up GEMV -> mix.
    fn gr_read_core(&self, gamma: u64, batch: &BatchRef, w_up: &DevWeight, fuse_write: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let ws = &self.ws;
        self.be
            .launch_wg(
                "hm_gr_norm_w",
                &[
                    KernelArg::Ptr(ws.xn),
                    KernelArg::Ptr(ws.xq),
                    KernelArg::Ptr(ws.r),
                    KernelArg::Ptr(gamma),
                    KernelArg::Ptr(ws.block_out),
                    KernelArg::Ptr(ws.inject),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                    KernelArg::U32(if fuse_write { 1 } else { 0 }),
                ],
                [hc as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_gr_norm_w: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        self.launch_batch(batch, 0)?;
        self.fm();
        self.bar()?;
        self.fm();
        self.be
            .launch_wg(
                "hm_gr_up_mix",
                &[
                    KernelArg::Ptr(ws.mixed),
                    KernelArg::Ptr(ws.lo),
                    KernelArg::Ptr(w_up.ptr),
                    KernelArg::Ptr(ws.xn),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(w_up.k as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::U32(w_up.ty),
                    KernelArg::U32(w_up.row_bytes as u32),
                ],
                [n.div_ceil(8) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_gr_up_mix: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        Ok(())
    }

    fn gr_read_dev(&self, layer: usize, ffn: bool, fuse_write: bool) -> Result<(), String> {
        let lw = &self.layers[layer];
        let b = self.batches[layer];
        if ffn {
            self.gr_read_core(lw.hc_ffn_norm, &b.gr_ffn, &lw.hc_ffn_up, fuse_write)
        } else {
            self.gr_read_core(lw.hc_attn_norm, &b.gr_attn, &lw.hc_attn_up, fuse_write)
        }
    }

    fn gr_read_out_dev(&self, fuse_write: bool) -> Result<(), String> {
        self.gr_read_core(self.out_hc_norm, &self.batch_gr_out, &self.out_hc_up, fuse_write)
    }

    /// r[c, d] = bf16(r[c, d] + block_out[d] * 2*sigmoid(inject[c] / hc)).
    fn gr_write_dev(&self) -> Result<(), String> {
        let cfg = &self.model.cfg;
        self.be
            .launch(
                "hm_gr_write",
                &[
                    KernelArg::Ptr(self.ws.r),
                    KernelArg::Ptr(self.ws.block_out),
                    KernelArg::Ptr(self.ws.inject),
                    KernelArg::U32(cfg.hidden_size as u32),
                    KernelArg::U32(cfg.hc as u32),
                ],
                [cfg.hc as u32, 1, 1],
            )
            .map_err(|e| format!("hm_gr_write: {e}"))?;
        self.bar()
    }

    // -------------------------------------------------------- device GDN layer

    fn gdn_layer_dev(&self, layer: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let s_dim = cfg.ssm_state;
        let hk = cfg.ssm_k_heads;
        let hv = cfg.ssm_v_heads;
        let conv_c = cfg.ssm_conv_channels;
        let dc = cfg.ssm_d_conv;
        let lw = &self.layers[layer];
        let gd = lw.gdn.ok_or_else(|| format!("gdn L{layer}: missing device state"))?;
        let out_w = match lw.attn {
            AttnW::Gdn { out, .. } => out,
            _ => return Err(format!("gdn_layer_dev called on non-recurrent layer {layer}")),
        };
        let ws = &self.ws;
        let desc = self.batches[layer]
            .gdn
            .ok_or_else(|| format!("gdn L{layer}: missing batch desc"))?;
        // qkv + z + alpha + beta in one batch launch
        self.launch_batch(&desc, 0)?;
        self.fm();
        self.bar()?;
        self.fm();
        // conv + gate (extra workgroup) in one launch
        let ncg = wg(conv_c);
        self.be
            .launch(
                "hm_gdn_conv_gate",
                &[
                    KernelArg::Ptr(ws.h),
                    KernelArg::Ptr(ws.qkv),
                    KernelArg::Ptr(gd.conv_state),
                    KernelArg::Ptr(gd.conv_w),
                    KernelArg::U32(conv_c as u32),
                    KernelArg::U32(dc as u32),
                    KernelArg::Ptr(ws.dec),
                    KernelArg::Ptr(ws.beta),
                    KernelArg::Ptr(ws.alpha),
                    KernelArg::Ptr(ws.beta_raw),
                    KernelArg::Ptr(gd.ssm_a),
                    KernelArg::Ptr(gd.dt),
                    KernelArg::U32(hv as u32),
                ],
                [ncg + 1, 1, 1],
            )
            .map_err(|e| format!("hm_gdn_conv_gate: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        // delta-rule step with inline q/k L2 normalisation
        let q_scale = 1.0f32 / (s_dim as f32).sqrt();
        let (step_kernel, step_wg) = if s_dim == 128 { ("hm_gdn_step3", 512u32) } else { ("hm_gdn_step3_gen", 256u32) };
        self.be
            .launch_wg(
                step_kernel,
                &[
                    KernelArg::Ptr(ws.gy),
                    KernelArg::Ptr(gd.state),
                    KernelArg::Ptr(ws.h),
                    KernelArg::Ptr(ws.dec),
                    KernelArg::Ptr(ws.beta),
                    KernelArg::Ptr(ws.z),
                    KernelArg::Ptr(gd.ssm_norm),
                    KernelArg::F32(cfg.rms_eps),
                    KernelArg::U32(s_dim as u32),
                    KernelArg::U32(hk as u32),
                    KernelArg::U32(hv as u32),
                    KernelArg::F32(q_scale),
                ],
                [hv as u32, 1, 1],
                step_wg,
            )
            .map_err(|e| format!("{step_kernel}: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        if self.gemv_v2_active(&out_w) {
            self.enqueue_gemv_flags(&out_w, ws.gy, ws.block_out, 1)?;
            self.fm();
            self.bar()?;
            self.fm();
        } else {
            self.enqueue_gemv(&out_w, ws.gy, ws.block_out)?;
            self.bar()?;
            self.be
                .launch(
                    "hm_bf16_round",
                    &[KernelArg::Ptr(ws.block_out), KernelArg::U32(n as u32)],
                    [wg(n), 1, 1],
                )
                .map_err(|e| format!("hm_bf16_round: {e}"))?;
            self.fm();
            self.bar()?;
            self.fm();
        }
        Ok(())
    }

    // -------------------------------------------------------- device QSA layer

    /// Full QSA attention/indexer layer on device: projections, per-head
    /// weighted RMSNorm + RoPE, KV/raw cache append, indexer block pooling and
    /// scoring, top-k selection (host only past the top-k cell width) and
    /// gated GQA attention. Everything is device-resident; within the indexer
    /// width there is no host synchronisation at all.
    fn qsa_layer_dev(&self, layer: usize, pos: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_rot = cfg.n_rot;
        let ikh = cfg.idx_heads;
        let idim = cfg.idx_dim;
        let rblock = cfg.idx_block;
        let n_kv = pos + 1;
        let max_ctx = self.qsa_max_ctx;
        if n_kv > max_ctx {
            return Err(format!(
                "QSA: position {pos} exceeds device KV cache capacity {max_ctx}"
            ));
        }
        let (q_w, k_w, v_w, o_w, iq_w, ik_w) = match self.layers[layer].attn {
            AttnW::Qsa { q, k, v, o, iq, ik } => (q, k, v, o, iq, ik),
            _ => return Err(format!("qsa_layer_dev called on recurrent layer {layer}")),
        };
        let qd = self.qsa_devs[layer].ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let ws = &self.ws;
        // Q/K/V/indexer projections in one batch launch (K/V/raw write straight
        // into their cache slots via y_pos_stride * pos).
        let kslot = qd.k_cache + (pos * nkv * hd) as u64 * 4;
        if nkv == 0 || idim == 0 {
            return Err(format!("qsa L{layer}: zero geometry"));
        }
        let desc = self.batches[layer]
            .qsa
            .ok_or_else(|| format!("qsa L{layer}: missing batch desc"))?;
        self.launch_batch(&desc, pos as u32)?;
        self.bar()?;

        // Norms + RoPE for K/Q/IQ (+ dead key at pos 0) and indexer block pooling
        // in a single kernel launch.
        let invf = self.rope_inv;
        let eps = cfg.rms_eps;
        let n_bid = n_kv / rblock;
        let do_dead = pos == 0;
        let do_pool = n_kv % rblock == 0;
        let pool_b = if do_pool { n_bid - 1 } else { 0 };
        let grid_n = (nkv + nh + ikh + do_dead as usize + do_pool as usize) as u32;
        self.be
            .launch(
                "hm_qsa_norm_rope_m",
                &[
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(qd.k_norm),
                    KernelArg::Ptr(ws.qsa_qn),
                    KernelArg::Ptr(ws.qsa_qfull),
                    KernelArg::Ptr(qd.q_norm),
                    KernelArg::Ptr(ws.qsa_iq),
                    KernelArg::Ptr(ws.qsa_iq),
                    KernelArg::Ptr(qd.iq_norm),
                    KernelArg::Ptr(qd.dead),
                    KernelArg::Ptr(qd.raw_cache),
                    KernelArg::Ptr(qd.ik_norm),
                    KernelArg::Ptr(invf),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(nh as u32),
                    KernelArg::U32(ikh as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(idim as u32),
                    KernelArg::U32(n_rot as u32),
                    KernelArg::U32(pos as u32),
                    KernelArg::F32(eps),
                    KernelArg::U32(do_dead as u32),
                    KernelArg::Ptr(qd.pooled),
                    KernelArg::Ptr(qd.raw_cache),
                    KernelArg::U32(pool_b as u32),
                    KernelArg::U32((pool_b * rblock) as u32),
                    KernelArg::U32(rblock as u32),
                    KernelArg::U32(do_pool as u32),
                ],
                [grid_n, 1, 1],
            )
            .map_err(|e| format!("hm_qsa_norm_rope_m: {e}"))?;
        self.bar()?;

        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        let width_cap = cfg.idx_top_k + rblock - 1;
        let lstride = max_ctx as u32;
        if width_cap >= n_kv {
            // Every cell is attended: contiguous ids, no host round trip.
            self.be
                .launch(
                    "hm_qsa_attn",
                    &[
                        KernelArg::Ptr(ws.qsa_attn),
                        KernelArg::Ptr(ws.qsa_logits),
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::Ptr(ws.qsa_qfull),
                        KernelArg::Ptr(qd.k_cache),
                        KernelArg::Ptr(qd.v_cache),
                        KernelArg::Ptr(ws.qsa_ids),
                        KernelArg::U32(0),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(lstride),
                        KernelArg::F32(scale),
                    ],
                    [nh as u32, 1, 1],
                )
                .map_err(|e| format!("hm_qsa_attn (all): {e}"))?;
        } else {
            // Indexer: score pooled blocks (and the spare dead key), then select
            // the top `width_cap` cells on the host from the small block score
            // vector, exactly mirroring the reference ordering.
            self.be
                .launch(
                    "hm_qsa_idx_score",
                    &[
                        KernelArg::Ptr(ws.qsa_scores),
                        KernelArg::Ptr(ws.qsa_iq),
                        KernelArg::Ptr(qd.pooled),
                        KernelArg::Ptr(qd.dead),
                        KernelArg::U32(idim as u32),
                        KernelArg::U32(ikh as u32),
                        KernelArg::U32(n_bid as u32),
                    ],
                    [(n_bid + 1) as u32, 1, 1],
                )
                .map_err(|e| format!("hm_qsa_idx_score: {e}"))?;
            self.bar()?;
            self.be
                .copy_d2h_async(
                    self.pinned_scores as *mut u8,
                    ws.qsa_scores,
                    (n_bid + 1) * 4,
                )
                .map_err(|e| format!("d2h indexer scores: {e}"))?;
            self.be.sync_inner().map_err(|e| e.to_string())?;
            let bs = unsafe { std::slice::from_raw_parts(self.pinned_scores as *const f32, n_bid + 1) };
            let tail_start = n_bid * rblock;
            let mut scores = vec![0f32; n_kv];
            for (j, slot) in scores.iter_mut().enumerate() {
                *slot = if j < tail_start {
                    bs[j / rblock]
                } else {
                    bs[n_bid] + 1e9
                };
            }
            let width = width_cap.min(n_kv);
            let mut idx: Vec<usize> = (0..n_kv).collect();
            idx.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            idx.truncate(width);
            idx.sort_unstable();
            let ids: Vec<u32> = idx.iter().map(|&v| v as u32).collect();
            self.be
                .copy_h2d_async(ws.qsa_ids, ids.as_ptr() as *const u8, width * 4)
                .map_err(|e| format!("upload qsa ids: {e}"))?;
            self.bar()?;
            self.be
                .launch(
                    "hm_qsa_attn",
                    &[
                        KernelArg::Ptr(ws.qsa_attn),
                        KernelArg::Ptr(ws.qsa_logits),
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::Ptr(ws.qsa_qfull),
                        KernelArg::Ptr(qd.k_cache),
                        KernelArg::Ptr(qd.v_cache),
                        KernelArg::Ptr(ws.qsa_ids),
                        KernelArg::U32(1),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(width as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(lstride),
                        KernelArg::F32(scale),
                    ],
                    [nh as u32, 1, 1],
                )
                .map_err(|e| format!("hm_qsa_attn (selected): {e}"))?;
        }
        self.bar()?;
        if self.gemv_v2_active(&o_w) {
            self.enqueue_gemv_flags(&o_w, ws.qsa_attn, ws.block_out, 1)?;
            self.bar()
        } else {
            self.enqueue_gemv(&o_w, ws.qsa_attn, ws.block_out)?;
            self.bar()?;
            self.be
                .launch(
                    "hm_bf16_round",
                    &[KernelArg::Ptr(ws.block_out), KernelArg::U32(n as u32)],
                    [wg(n), 1, 1],
                )
                .map_err(|e| format!("hm_bf16_round block_out: {e}"))?;
            self.bar()
        }
    }

    // -------------------------------------------------------- device MoE layer

    /// Resolve the selected experts for `layer` in the VRAM expert cache.
    /// Returns the device base address of each expert record (layout
    /// `[gate | up | down]`). Misses are copied from the mmap'd GGUF into the
    /// pinned staging buffer in parallel and enqueued as H2D copies; callers
    /// must have a barrier before launching kernels that read them.
    fn resolve_experts_stream(&self, layer: usize, sel: &[usize]) -> Result<Vec<u64>, String> {
        let info = &self.expert_info[layer];
        if info.gate_rb * info.ff != info.gate_bytes
            || info.up_rb * info.ff != info.up_bytes
            || info.down_rb * info.hidden != info.down_bytes
        {
            return Err(format!("experts L{layer}: byte geometry mismatch"));
        }
        let sb = self.slot_bytes;
        let mut bases = vec![0u64; sel.len()];
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut refs = self.cache_ref.borrow_mut();
        let mut hand = self.cache_hand.get();
        let mut used: Vec<usize> = Vec::with_capacity(sel.len());
        let mut misses: Vec<(usize, usize)> = Vec::new();

        for (i, &e) in sel.iter().enumerate() {
            let key = ((layer as u32) << 8) | e as u32;
            if let Some(&slot) = map.get(&key) {
                refs[slot] = true;
                used.push(slot);
                bases[i] = self.dev_cache + (slot * sb) as u64;
                self.cache_hits.set(self.cache_hits.get() + 1);
                if self.perf.enabled {
                    self.perf.tok_hits.set(self.perf.tok_hits.get() + 1);
                }
            } else {
                self.cache_misses.set(self.cache_misses.get() + 1);
                if self.perf.enabled {
                    self.perf.tok_misses.set(self.perf.tok_misses.get() + 1);
                }
                let mut victim = None;
                // Clock: first pass clears reference bits, second pass picks a victim.
                for _ in 0..self.cache_slots * 2 {
                    let s = hand % self.cache_slots;
                    hand = (s + 1) % self.cache_slots;
                    if used.contains(&s) {
                        continue;
                    }
                    if refs[s] {
                        refs[s] = false;
                        continue;
                    }
                    victim = Some(s);
                    break;
                }
                let slot = victim.ok_or_else(|| "expert cache: no free slot".to_string())?;
                if let Some(old) = slot_key[slot].take() {
                    map.remove(&old);
                }
                map.insert(key, slot);
                slot_key[slot] = Some(key);
                refs[slot] = true;
                used.push(slot);
                bases[i] = self.dev_cache + (slot * sb) as u64;
                misses.push((slot, e));
            }
        }
        self.cache_hand.set(hand);
        drop(map);
        drop(slot_key);
        drop(refs);

        if !misses.is_empty() {
            let base_addr = self.pinned_exp as usize;
            let mut copies: Vec<(usize, &[u8])> = Vec::with_capacity(3 * misses.len());
            for (mi, &(_, e)) in misses.iter().enumerate() {
                let dst = mi * sb;
                copies.push((dst, unsafe { row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff) }));
                copies.push((dst + info.gate_bytes, unsafe { row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff) }));
                copies.push((dst + info.gate_bytes + info.up_bytes, unsafe { row_slice(info.down_addr, e * info.hidden, info.down_rb, info.hidden) }));
            }
            let stats = self.perf.enabled;
            let t_stage = if stats { Some(Instant::now()) } else { None };
            use rayon::prelude::*;
            copies.par_iter().for_each(|(off, src)| unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
            });
            let t_h2d = if stats {
                let ns = t_stage.unwrap().elapsed().as_nanos() as u64;
                self.perf.tok_stage_ns.set(self.perf.tok_stage_ns.get() + ns);
                self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + (misses.len() * sb) as u64);
                Some(Instant::now())
            } else {
                None
            };
            for (mi, &(slot, _)) in misses.iter().enumerate() {
                self.be
                    .copy_h2d_async(
                        self.dev_cache + (slot * sb) as u64,
                        (base_addr + mi * sb) as *const u8,
                        sb,
                    )
                    .map_err(|e| format!("stage experts L{layer}: {e}"))?;
            }
            if let Some(t) = t_h2d {
                self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
            }
        }
        Ok(bases)
    }


    /// P2 resolve: experts already in the VRAM cache are returned as GPU hits
    /// (bases + weights); the rest are computed on the CPU this token. A miss
    /// is admitted into a cache slot only when its per-layer heat is at least
    /// `admit_threshold`, the per-token admission budget is not exhausted and a
    /// victim slot exists; admitted experts are staged at token end.
    fn resolve_experts_cpu(&self, layer: usize, sel: &[usize], weights: &[f32]) -> (Vec<u64>, Vec<f32>, Vec<(usize, f32)>) {
        let sb = self.slot_bytes;
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut refs = self.cache_ref.borrow_mut();
        let mut inflight = self.cache_inflight.borrow_mut();
        let mut hand = self.cache_hand.get();
        let mut used: Vec<usize> = Vec::with_capacity(sel.len());
        let mut hit_bases: Vec<u64> = Vec::with_capacity(sel.len());
        let mut hit_weights: Vec<f32> = Vec::with_capacity(sel.len());
        let mut misses: Vec<(usize, f32)> = Vec::new();
        let heat = self.heat.borrow();
        let mut admit_left = self.admit_left.get();
        let mut pending = Vec::new();
        for (i, &e) in sel.iter().enumerate() {
            let key = ((layer as u32) << 8) | e as u32;
            // A slot only counts as a hit once its staging copy has completed
            // (in-flight slots are protected from eviction until token end).
            let hit_slot = map.get(&key).copied().filter(|&s| !inflight[s]);
            if let Some(slot) = hit_slot {
                refs[slot] = true;
                used.push(slot);
                hit_bases.push(self.dev_cache + (slot * sb) as u64);
                hit_weights.push(weights[i]);
                self.cache_hits.set(self.cache_hits.get() + 1);
                if self.perf.enabled {
                    self.perf.tok_hits.set(self.perf.tok_hits.get() + 1);
                }
            } else {
                if self.perf.enabled {
                    self.perf.tok_misses.set(self.perf.tok_misses.get() + 1);
                }
                misses.push((e, weights[i]));
                self.cache_misses.set(self.cache_misses.get() + 1);
                if admit_left > 0
                    && heat[layer][e] >= self.admit_threshold
                    && !map.contains_key(&key)
                {
                    let mut victim = None;
                    for _ in 0..self.cache_slots * 2 {
                        let s = hand % self.cache_slots;
                        hand = (s + 1) % self.cache_slots;
                        if used.contains(&s) || inflight[s] {
                            continue;
                        }
                        if refs[s] {
                            refs[s] = false;
                            continue;
                        }
                        victim = Some(s);
                        break;
                    }
                    if let Some(slot) = victim {
                        if let Some(old) = slot_key[slot].take() {
                            map.remove(&old);
                        }
                        map.insert(key, slot);
                        slot_key[slot] = Some(key);
                        refs[slot] = true;
                        inflight[slot] = true;
                        used.push(slot);
                        admit_left -= 1;
                        pending.push((layer as u32, e as u32, slot as u32));
                    }
                }
            }
        }
        drop(heat);
        drop(inflight);
        drop(map);
        drop(slot_key);
        drop(refs);
        self.cache_hand.set(hand);
        self.admit_left.set(admit_left);
        if !pending.is_empty() {
            self.pending_staging.borrow_mut().extend(pending);
        }
        (hit_bases, hit_weights, misses)
    }

    /// Issue the mmap -> VRAM staging copies for experts admitted into the
    /// cache since the last flush. Called right after routing resolves misses
    /// so the DMA runs concurrently with the rest of the token's compute.
    fn flush_staging(&self) -> Result<(), String> {
        let pending = std::mem::take(&mut *self.pending_staging.borrow_mut());
        if pending.is_empty() {
            return Ok(());
        }
        let sb = self.slot_bytes;
        let stats = self.perf.enabled;
        let direct = !matches!(
            std::env::var("HAOMANA_STAGE_PINNED").as_deref(),
            Ok("1") | Ok("true")
        );
        if direct {
            let t_h2d = if stats { Some(Instant::now()) } else { None };
            for &(layer, e, slot) in pending.iter() {
                let info = &self.expert_info[layer as usize];
                let e = e as usize;
                let dst = self.dev_cache + (slot as usize * sb) as u64;
                let gs = unsafe { row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff) };
                let us = unsafe { row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff) };
                let ds = unsafe { row_slice(info.down_addr, e * info.hidden, info.down_rb, info.hidden) };
                self.be
                    .copy_h2d_async(dst, gs.as_ptr(), gs.len())
                    .map_err(|e| format!("stage expert gate: {e}"))?;
                self.be
                    .copy_h2d_async(dst + info.gate_bytes as u64, us.as_ptr(), us.len())
                    .map_err(|e| format!("stage expert up: {e}"))?;
                self.be
                    .copy_h2d_async(
                        dst + (info.gate_bytes + info.up_bytes) as u64,
                        ds.as_ptr(),
                        ds.len(),
                    )
                    .map_err(|e| format!("stage expert down: {e}"))?;
            }
            if let Some(t) = t_h2d {
                self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
            }
            if stats {
                self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + (pending.len() * sb) as u64);
            }
        } else {
            let base_addr = self.pinned_exp as usize;
            let t_stage = if stats { Some(Instant::now()) } else { None };
            {
                use rayon::prelude::*;
                let mut tasks: Vec<(usize, &[u8])> = Vec::with_capacity(pending.len() * 3);
                for (pi, &(layer, e, _slot)) in pending.iter().enumerate() {
                    let info = &self.expert_info[layer as usize];
                    let e = e as usize;
                    let dst = pi * sb;
                    tasks.push((dst, unsafe { row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff) }));
                    tasks.push((dst + info.gate_bytes, unsafe { row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff) }));
                    tasks.push((dst + info.gate_bytes + info.up_bytes, unsafe { row_slice(info.down_addr, e * info.hidden, info.down_rb, info.hidden) }));
                }
                tasks.par_iter().for_each(|(off, src)| unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
                });
            }
            if let Some(t) = t_stage {
                self.perf.tok_stage_ns.set(self.perf.tok_stage_ns.get() + t.elapsed().as_nanos() as u64);
                self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + (pending.len() * sb) as u64);
            }
            let t_h2d = if stats { Some(Instant::now()) } else { None };
            for (pi, &(_layer, _e, slot)) in pending.iter().enumerate() {
                self.be
                    .copy_h2d_async(
                        self.dev_cache + (slot as usize * sb) as u64,
                        (base_addr + pi * sb) as *const u8,
                        sb,
                    )
                    .map_err(|e| format!("stage admitted expert: {e}"))?;
            }
            if let Some(t) = t_h2d {
                self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
            }
        }
        Ok(())
    }

    /// CPU expert computation for the misses of one layer: parallel GEMV over
    /// all miss rows (IQ4_XS gate/up, Q4_K down) with the reference bf16
    /// rounding points, returning the routing-weighted partial sum [n].
    /// Expert bytes come from the host RAM pool when present (loading missing
    /// experts from the mmap in parallel first), otherwise straight from the
    /// mmap.
    fn cpu_experts_partial(&self, layer: usize, mixed: &[f32], misses: &[(usize, f32)]) -> Result<Vec<f32>, String> {
        use rayon::prelude::*;
        let info = &self.expert_info[layer];
        if info.gate_ty != 23 || info.up_ty != 23 || info.down_ty != 12 {
            return Err(format!(
                "cpu experts L{layer}: unexpected types gate={} up={} down={}",
                info.gate_ty, info.up_ty, info.down_ty
            ));
        }
        let ff = info.ff;
        let n = info.hidden;
        let nm = misses.len();
        if nm == 0 {
            return Ok(vec![0f32; n]);
        }
        let x = &mixed[..n];
        let cprof = std::env::var_os("HAOMANA_CPU_PROF").is_some();
        let tc0 = Instant::now();
        let xq = cpu_gemv::quantize_q8(x);
        let tq = tc0.elapsed();
        let gate_rb = info.gate_rb;
        let up_rb = info.up_rb;
        let down_rb = info.down_rb;

        // Per-expert source pointers: (gate, up, down), each pointing at the
        // expert's first row inside the mmap'd tensors.
        let mut bases: Vec<(usize, usize, usize)> = Vec::with_capacity(nm);
        for &(e, _) in misses {
            bases.push((
                info.gate_addr + e * ff * gate_rb,
                info.up_addr + e * ff * up_rb,
                info.down_addr + e * n * down_rb,
            ));
        }

        let tg0 = Instant::now();
        // Rows are grouped into chunks (a power-of-two divisor of ff / n) so
        // each rayon task streams a block of consecutive rows.
        let chunk = {
            let mut c = 32usize;
            while c > 1 && ff % c != 0 {
                c /= 2;
            }
            c
        };
        let mut gu = vec![0f32; nm * 2 * ff];
        let gu_chunks_per_mat = ff / chunk;
        {
            let bases = &bases;
            gu.par_chunks_mut(chunk).enumerate().for_each(|(ci, chunk_out)| {
                let m = ci / gu_chunks_per_mat;
                let r0 = (ci % gu_chunks_per_mat) * chunk;
                let mi = m / 2;
                let (gp, up_p, _) = bases[mi];
                let (ptr, rb) = if m & 1 == 0 { (gp, gate_rb) } else { (up_p, up_rb) };
                let slice = unsafe { std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb) };
                cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xq, chunk_out);
            });
        }
        let tgu = tg0.elapsed();
        let ta0 = Instant::now();
        let acts: Vec<f32> = (0..nm * ff)
            .map(|idx| {
                let mi = idx / ff;
                let j = idx % ff;
                let gv = gu[mi * 2 * ff + j];
                let uv = gu[mi * 2 * ff + ff + j];
                round_bf16(crate::weight::silu(gv) * uv)
            })
            .collect();
        let acts_q: Vec<cpu_gemv::Q8Vec> = (0..nm)
            .map(|mi| cpu_gemv::quantize_q8(&acts[mi * ff..(mi + 1) * ff]))
            .collect();
        let tacts = ta0.elapsed();
        let td0 = Instant::now();
        let dchunk = {
            let mut c = 64usize;
            while c > 1 && n % c != 0 {
                c /= 2;
            }
            c
        };
        let mut downs = vec![0f32; nm * n];
        let dn_chunks_per_mat = n / dchunk;
        {
            let bases = &bases;
            downs.par_chunks_mut(dchunk).enumerate().for_each(|(ci, chunk_out)| {
                let mi = ci / dn_chunks_per_mat;
                let r0 = (ci % dn_chunks_per_mat) * dchunk;
                let (_, _, dp) = bases[mi];
                let slice = unsafe {
                    std::slice::from_raw_parts((dp + r0 * down_rb) as *const u8, dchunk * down_rb)
                };
                cpu_gemv::gemv_q4_k_q8(slice, dchunk, &acts_q[mi], chunk_out);
            });
        }
        let tdn = td0.elapsed();
        if cprof {
            eprintln!(
                "[cpu-prof] L{layer} nm={nm} q={:.2} gu={:.2} acts={:.2} dn={:.2} ms",
                tq.as_secs_f64() * 1e3,
                tgu.as_secs_f64() * 1e3,
                tacts.as_secs_f64() * 1e3,
                tdn.as_secs_f64() * 1e3,
            );
        }
        let mut partial = vec![0f32; n];
        for (mi, &(_, w)) in misses.iter().enumerate() {
            let d = &downs[mi * n..(mi + 1) * n];
            for j in 0..n {
                partial[j] += w * d[j];
            }
        }
        Ok(partial)
    }

    /// Await all staged copies for this token and release the in-flight slot
    /// guards. With the background worker a Finish message drains the staging
    /// queue; otherwise drain any lists submitted directly.
    /// Release the per-token in-flight slot guards once all synchronous
    /// staging copies have completed.
    fn stage_wait(&self) -> Result<(), String> {
        let mut inflight = self.cache_inflight.borrow_mut();
        for f in inflight.iter_mut() {
            *f = false;
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache_hits.get(), self.cache_misses.get())
    }

    /// Whether P0.2 counters are enabled (`HAOMANA_STATS=1`).
    pub fn stats_enabled(&self) -> bool {
        self.perf.enabled
    }

    /// Human/JSON stats line for the tokens since the last call (resets the
    /// accumulators so `haomana-native` can report per request). `None` when
    /// stats are disabled.
    pub fn stats_take(&self) -> Option<String> {
        if !self.perf.enabled {
            return None;
        }
        let p = &self.perf;
        let n = p.tokens.get().max(1) as f64;
        let tot = (p.sum_hits.get() + p.sum_misses.get()).max(1) as f64;
        let token_ms = p.sum_token_ns.get() as f64 / n / 1e6;
        let seg: Vec<f64> = (0..8).map(|i| p.sum_seg_ns[i].get() as f64 / n / 1e6).collect();
        let dense_ms = seg[0] + seg[1] + seg[2] + seg[3] + seg[4] + seg[6];
        let line = format!(
            "{{\"tokens\":{},\"token_ms\":{:.3},\"tok_s\":{:.2},\"hit_rate\":{:.4},\"stage_ms\":{:.3},\"h2d_ms\":{:.3},\"cpu_ms\":{:.3},\"head_ms\":{:.3},\"moe_ms\":{:.3},\"dense_ms\":{:.3},\"miss_mb_per_tok\":{:.2},\"launches\":{:.1},\"barriers\":{:.1},\"seg_ms\":{{\"gr1\":{:.3},\"gdn\":{:.3},\"qsa\":{:.3},\"grw1\":{:.3},\"gr2\":{:.3},\"moe\":{:.3},\"grw2\":{:.3},\"head\":{:.3}}}}}",
            p.tokens.get(),
            token_ms,
            1000.0 / token_ms.max(1e-9),
            p.sum_hits.get() as f64 / tot,
            p.sum_stage_ns.get() as f64 / n / 1e6,
            p.sum_h2d_ns.get() as f64 / n / 1e6,
            p.sum_cpu_ns.get() as f64 / n / 1e6,
            seg[7],
            seg[5],
            dense_ms,
            p.sum_miss_bytes.get() as f64 / n / 1048576.0,
            p.sum_launches.get() as f64 / n,
            p.sum_barriers.get() as f64 / n,
            seg[0], seg[1], seg[2], seg[3], seg[4], seg[5], seg[6], seg[7],
        );
        p.tokens.set(0);
        p.sum_hits.set(0);
        p.sum_misses.set(0);
        p.sum_miss_bytes.set(0);
        p.sum_stage_ns.set(0);
        p.sum_h2d_ns.set(0);
        p.sum_cpu_ns.set(0);
        p.sum_token_ns.set(0);
        for i in 0..8 {
            p.sum_seg_ns[i].set(0);
        }
        p.sum_launches.set(0);
        p.sum_barriers.set(0);
        Some(line)
    }

    fn moe_layer_dev(&self, layer: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let n_exp = cfg.n_expert;
        let lw = &self.layers[layer];
        let mw = lw.moe;
        let ws = &self.ws;

        // Wave 1: router + shared gate/up in one batch launch; the host waits
        // for the router logits (and a copy of `mixed` on the CPU-expert path).
        self.launch_batch(&self.batches[layer].moe1, 0)?;
        self.fm();
        self.bar()?;
        self.fm();
        self.be
            .copy_d2h_async(self.pinned_router as *mut u8, ws.router, n_exp * 4)
            .map_err(|e| format!("copy router logits: {e}"))?;
        let cpu_path = self.cpu_expert && !self.quiet.get();
        if cpu_path {
            self.be
                .copy_d2h_async(self.pinned_mixed as *mut u8, ws.mixed, n * 4)
                .map_err(|e| format!("copy mixed: {e}"))?;
        }
        self.fm();
        self.be.sync_inner().map_err(|e| e.to_string())?;
        self.fm();

        // Router logits are already in pinned host memory: softmax in place and
        // select the top-k with a partial selection over a reused index buffer
        // (full sort of 256 indices per layer cost ~20 us/layer).
        let logits = unsafe { std::slice::from_raw_parts_mut(self.pinned_router as *mut f32, n_exp) };
        cpu::softmax_inplace(logits);
        let mut order = self.route_order.borrow_mut();
        order.clear();
        order.extend(0..n_exp);
        let cmp = |a: &usize, b: &usize| {
            logits[*b]
                .partial_cmp(&logits[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        };
        if topk < n_exp {
            order.select_nth_unstable_by(topk - 1, cmp);
        }
        order[..topk].sort_unstable_by(cmp);
        let sel = &order[..topk];
        let wsum: f32 = sel.iter().map(|&e| logits[e]).sum();
        let weights: Vec<f32> = sel.iter().map(|&e| logits[e] / wsum).collect();
        // P3 route trace: topk expert ids (u8 each, routing order) per layer/token
        if !self.quiet.get() {
            if let Some(f) = self.route_trace.borrow_mut().as_mut() {
                let mut buf = [0u8; 8];
                let k = topk.min(8);
                for i in 0..k {
                    buf[i] = sel[i] as u8;
                }
                let _ = f.write_all(&buf[..k]);
            }
        }

        if cpu_path {
            let mut heat = self.heat.borrow_mut();
            for &e in sel {
                let h = &mut heat[layer][e];
                *h = h.saturating_add(1);
            }
        }
        self.fm();

        // Resolve selected experts: GPU hits (bases + weights) and misses.
        let info = &self.expert_info[layer];
        let (hit_bases, hit_weights, misses): (Vec<u64>, Vec<f32>, Vec<(usize, f32)>) = if cpu_path {
            self.resolve_experts_cpu(layer, sel, &weights)
        } else {
            let bases = self.resolve_experts_stream(layer, sel)?;
            (bases, weights.clone(), Vec::new())
        };
        self.fm();
        let h = hit_bases.len();
        let use_cpu = !misses.is_empty();
        // Kick off the DMA for experts admitted this layer right away so the
        // copy overlaps the GPU routed compute and the CPU expert path.
        if use_cpu {
            self.flush_staging()?;
        }

        if h > 0 {
            unsafe {
                let pb = self.pinned_bases as *mut u64;
                for i in 0..h {
                    *pb.add(i) = hit_bases[i];
                }
            }
            self.be
                .copy_h2d_async(ws.bases, self.pinned_bases as *const u8, h * 8)
                .map_err(|e| format!("copy expert bases: {e}"))?;
            self.be
                .copy_h2d_async(ws.weights, hit_weights.as_ptr() as *const u8, h * 4)
                .map_err(|e| format!("copy routing weights: {e}"))?;
        }
        self.bar()?;
        self.fm();

        // routed gate/up for the h resident experts (compressed [gate(h)|up(h)])
        if h > 0 {
            self.be
                .launch_wg(
                    "hm_moe_gu_routed_v2",
                    &[
                        KernelArg::Ptr(ws.gu),
                        KernelArg::Ptr(ws.mixed),
                        KernelArg::Ptr(ws.bases),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(ff as u32),
                        KernelArg::U32(h as u32),
                        KernelArg::U32(info.gate_bytes as u32),
                        KernelArg::U32((info.gate_bytes / ff) as u32),
                    ],
                    [v2_grid(h * 2 * ff), 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_moe_gu_routed_v2: {e}"))?;
            self.fm();
            self.bar()?;
            self.fm();
        }
        // routed act (h) + shared act + shared gate in one launch
        let sg_off = (2 * topk * ff) as u32;
        let shared_act_off = (h * ff) as u32;
        self.be
            .launch(
                "hm_moe_act_all",
                &[
                    KernelArg::Ptr(ws.acts),
                    KernelArg::Ptr(ws.gu),
                    KernelArg::Ptr(ws.mixed),
                    KernelArg::Ptr(lw.gil),
                    KernelArg::Ptr(ws.g_gate),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(h as u32),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(sg_off),
                    KernelArg::U32(shared_act_off),
                ],
                [(h + 2) as u32, 1, 1],
            )
            .map_err(|e| format!("hm_moe_act_all: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        // routed down (h experts, Q4_K) + shared down (Q8_0) in one launch
        self.be
            .launch_wg(
                "hm_moe_down_routed_v2",
                &[
                    KernelArg::Ptr(ws.downs),
                    KernelArg::Ptr(ws.acts),
                    KernelArg::Ptr(ws.bases),
                    KernelArg::U32((info.gate_bytes + info.up_bytes) as u32),
                    KernelArg::Ptr(mw.down.ptr),
                    KernelArg::U32(mw.down.row_bytes as u32),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(h as u32),
                    KernelArg::U32((info.down_bytes / n) as u32),
                ],
                [((h + 1) * n).div_ceil(32) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_moe_down_routed_v2: {e}"))?;
        self.fm();

        // CPU computes the non-resident experts in parallel with the GPU work
        if use_cpu {
            let t_cpu = Instant::now();
            let mixed_host = unsafe { std::slice::from_raw_parts(self.pinned_mixed as *const f32, n) };
            let partial = self.cpu_experts_partial(layer, mixed_host, &misses)?;
            if self.perf.enabled {
                self.perf.tok_cpu_ns.set(self.perf.tok_cpu_ns.get() + t_cpu.elapsed().as_nanos() as u64);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(partial.as_ptr(), self.pinned_cpu_partial as *mut f32, n);
            }
            self.be
                .copy_h2d_async(ws.cpu_partial, self.pinned_cpu_partial as *const u8, n * 4)
                .map_err(|e| format!("copy cpu partial: {e}"))?;
        }
        self.fm();
        self.bar()?;
        self.fm();
        self.be
            .launch(
                "hm_moe_combine_v2",
                &[
                    KernelArg::Ptr(ws.block_out),
                    KernelArg::Ptr(ws.downs),
                    KernelArg::Ptr(ws.weights),
                    KernelArg::Ptr(ws.g_gate),
                    KernelArg::Ptr(ws.cpu_partial),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(h as u32),
                    KernelArg::U32(use_cpu as u32),
                ],
                [wg(n), 1, 1],
            )
            .map_err(|e| format!("hm_moe_combine_v2: {e}"))?;
        self.fm();
        self.bar()?;
        self.fm();
        Ok(())
    }

    // ------------------------------------------------------------------ PLE (device)

    /// PLE update on device: host only gathers the 3-gram table rows into `emb`;
    /// projections, grouped norms, the gate-value and the dilated-conv residual
    /// all run as kernels on the device-resident r and ple_ring.
    fn ple_update_dev(&self, s: &mut Session) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let table = self
            .model
            .ple_table
            .as_ref()
            .ok_or_else(|| "PLE layer present but no PLE table shard loaded".to_string())?;
        let n_heads = cfg.ple_heads_per_ngram * (cfg.ple_ngram - 1);
        let head_dim = cfg.ple_head_dim;
        if n_heads * head_dim != n {
            return Err(format!("PLE: {n_heads} heads x {head_dim} != n_embd {n}"));
        }
        let eos = cfg.ple_eos;
        let t0 = s.last_token.ok_or_else(|| "PLE: no current token".to_string())?;
        let p1 = s.tokens.last().copied().unwrap_or(-1);
        let p2 = if s.tokens.len() >= 2 { s.tokens[s.tokens.len() - 2] } else { -1 };
        let s1 = if p1 < 0 || p1 == eos { eos } else { p1 };
        let s2 = if p2 < 0 || p2 == eos || s1 == eos { eos } else { p2 };
        let mut rows = vec![0u64; n_heads];
        for h in 0..n_heads {
            let (mixed, vocab) = if h < cfg.ple_heads_per_ngram {
                let m = (t0 as i64 as u64).wrapping_mul(cfg.ple_mult[0])
                    ^ (s1 as i64 as u64).wrapping_mul(cfg.ple_mult[1]);
                (m, cfg.ple_vocab[h])
            } else {
                let m = (t0 as i64 as u64).wrapping_mul(cfg.ple_mult[0])
                    ^ (s1 as i64 as u64).wrapping_mul(cfg.ple_mult[1])
                    ^ (s2 as i64 as u64).wrapping_mul(cfg.ple_mult[2]);
                (m, cfg.ple_vocab[h])
            };
            rows[h] = mixed % vocab + cfg.ple_offsets[h];
        }
        let tw = Weight::new(table, "per_layer_token_embd.weight")?;
        if tw.ne0 != head_dim {
            return Err(format!("PLE table row width {} != {head_dim}", tw.ne0));
        }
        let mut emb = vec![0f32; n];
        for h in 0..n_heads {
            let row = rows[h] as usize;
            if row >= tw.nrows {
                return Err(format!("PLE row {row} out of range {}", tw.nrows));
            }
            let mut buf = vec![0f32; head_dim];
            tw.dequant_row(row, &mut buf)?;
            for v in buf.iter_mut() {
                *v = round_bf16(*v);
            }
            emb[h * head_dim..(h + 1) * head_dim].copy_from_slice(&buf);
        }
        let ple = self.ple.as_ref().ok_or_else(|| "PLE: device weights not loaded".to_string())?;
        let ws = &self.ws;

        self.be
            .copy_h2d_async(ws.ple_emb, emb.as_ptr() as *const u8, n * 4)
            .map_err(|e| format!("upload ple emb: {e}"))?;
        self.bar()?;
        if let Some(pb) = self.batch_ple {
            self.launch_batch(&pb, 0)?;
        } else {
            self.enqueue_gemv(&ple.key, ws.ple_emb, ws.ple_key)?;
            self.enqueue_gemv(&ple.value, ws.ple_emb, ws.ple_value)?;
        }
        self.bar()?;
        self.be
            .launch(
                "hm_ple_prep",
                &[
                    KernelArg::Ptr(ws.ple_key_n),
                    KernelArg::Ptr(ws.ple_query_n),
                    KernelArg::Ptr(ws.ple_key),
                    KernelArg::Ptr(ws.r),
                    KernelArg::Ptr(ple.norm_key),
                    KernelArg::Ptr(ple.norm_query),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                ],
                [hc as u32, 1, 1],
            )
            .map_err(|e| format!("hm_ple_prep: {e}"))?;
        self.bar()?;
        let inv_sqrt = 1.0f32 / (n as f32).sqrt();
        self.be
            .launch(
                "hm_ple_gate",
                &[
                    KernelArg::Ptr(ws.ple_gated),
                    KernelArg::Ptr(ws.ple_key_n),
                    KernelArg::Ptr(ws.ple_query_n),
                    KernelArg::Ptr(ws.ple_value),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(inv_sqrt),
                ],
                [hc as u32, 1, 1],
            )
            .map_err(|e| format!("hm_ple_gate: {e}"))?;
        self.bar()?;
        self.be
            .launch(
                "hm_ple_norm",
                &[
                    KernelArg::Ptr(ws.ple_normed),
                    KernelArg::Ptr(ws.ple_gated),
                    KernelArg::Ptr(ple.norm_conv),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                ],
                [hc as u32, 1, 1],
            )
            .map_err(|e| format!("hm_ple_norm: {e}"))?;
        self.bar()?;
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation;
        let head = s.ple_head;
        self.be
            .launch(
                "hm_ple_commit",
                &[
                    KernelArg::Ptr(ws.r),
                    KernelArg::Ptr(ws.ple_ring),
                    KernelArg::Ptr(ws.ple_gated),
                    KernelArg::Ptr(ws.ple_normed),
                    KernelArg::Ptr(ple.conv_w),
                    KernelArg::U32(head as u32),
                    KernelArg::U32(state_len as u32),
                    KernelArg::U32(hc_dim as u32),
                    KernelArg::U32(cfg.ple_conv_kernel as u32),
                    KernelArg::U32(cfg.ple_dilation as u32),
                ],
                [wg(hc_dim), 1, 1],
            )
            .map_err(|e| format!("hm_ple_commit: {e}"))?;
        self.bar()?;
        s.ple_head = (head + 1) % state_len;
        Ok(())
    }

    // ------------------------------------------------------------- forward

    pub fn forward_token(&self, s: &mut Session, token: i32) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let pos = s.pos;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let quiet = self.quiet.get();
        let prof = !quiet && std::env::var_os("HAOMANA_PROFILE").is_some();
        let trace = !quiet && std::env::var_os("HAOMANA_TRACE").is_some();
        let seg = !quiet && std::env::var_os("HAOMANA_SEG").is_some();
        let fine = !quiet && std::env::var_os("HAOMANA_FINE").is_some();
        let mut fine_n = 0usize;
        let stats_on = !quiet && self.perf.enabled;
        let seg_ts = seg || stats_on;
        if stats_on {
            self.perf.tok_hits.set(0);
            self.perf.tok_misses.set(0);
            self.perf.tok_miss_bytes.set(0);
            self.perf.tok_stage_ns.set(0);
            self.perf.tok_h2d_ns.set(0);
            self.perf.tok_cpu_ns.set(0);
        }
        let tok_start = Instant::now();
        let (launch0, barrier0) = self.be.launch_counters();
        self.admit_left.set(self.admit_max);
        let mut seq_idx = 0usize;
        if seg_ts {
            self.seq_mark(seq_idx)?;
            seq_idx += 1;
        }

        // embedding on the host (one row from the mmap'd table), broadcast to all hc streams
        let emb_w = Weight::new(&self.model.g, "token_embd.weight")?;
        let mut emb = vec![0f32; n];
        if token < 0 || token as usize >= emb_w.nrows {
            return Err(format!("token {token} outside vocab {}", emb_w.nrows));
        }
        emb_w.dequant_row(token as usize, &mut emb)?;
        round_bf16_inplace(&mut emb);
        let mut r_host = vec![0f32; hc_dim];
        for c in 0..hc {
            r_host[c * n..(c + 1) * n].copy_from_slice(&emb);
        }

        // (re)initialise device-side recurrent state for a fresh session
        if s.gpu_tag != self.state_tag || pos == 0 {
            self.stage_wait()?;
            let conv_len = (cfg.ssm_d_conv - 1) * cfg.ssm_conv_channels;
            let st_len = cfg.ssm_v_heads * cfg.ssm_state * cfg.ssm_state;
            for lw in &self.layers {
                if let Some(gd) = lw.gdn {
                    self.be
                        .launch(
                            "hm_zero",
                            &[KernelArg::Ptr(gd.conv_state), KernelArg::U32(conv_len as u32)],
                            [wg(conv_len), 1, 1],
                        )
                        .map_err(|e| format!("zero conv state: {e}"))?;
                    self.be
                        .launch("hm_zero", &[KernelArg::Ptr(gd.state), KernelArg::U32(st_len as u32)], [wg(st_len), 1, 1])
                        .map_err(|e| format!("zero ssm state: {e}"))?;
                }
            }
            if self.ple.is_some() {
                let ring_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation * hc_dim;
                self.be
                    .launch(
                        "hm_zero",
                        &[KernelArg::Ptr(self.ws.ple_ring), KernelArg::U32(ring_len as u32)],
                        [wg(ring_len), 1, 1],
                    )
                    .map_err(|e| format!("zero ple ring: {e}"))?;
            }
            self.bar()?;
            s.gpu_tag = self.state_tag;
        }
        self.be
            .copy_h2d_async(self.ws.r, r_host.as_ptr() as *const u8, hc_dim * 4)
            .map_err(|e| format!("upload r: {e}"))?;
        self.bar()?;

        s.last_token = Some(token);
        let (mut t_ple, mut t_gr, mut t_gdn, mut t_qsa, mut t_moe, mut t_head) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let t_all = Instant::now();

        // Hyper-connection writes are fused into the next read's norm kernel
        // (hm_gr_norm_w); trace mode keeps the explicit write for its dumps.
        let fuse_ok = !trace;
        let mut pending_write = false;
        for layer in 0..cfg.n_layer {
            if cfg.ple_layer == Some(layer) {
                if pending_write {
                    self.gr_write_dev()?;
                    pending_write = false;
                }
                let t = Instant::now();
                self.ple_update_dev(s)?;
                if prof {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    t_ple += t.elapsed().as_secs_f64();
                }
            }
            let t = Instant::now();
            if fine && layer == 0 {
                FINE.with(|c| c.set(0));
            }
            self.gr_read_dev(layer, false, fuse_ok && pending_write)?;
            pending_write = false;
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if cfg.recurrent_layers[layer] {
                if prof {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    t_gr += t.elapsed().as_secs_f64();
                }
                let t = Instant::now();
                self.gdn_layer_dev(layer)?;
                if prof {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    t_gdn += t.elapsed().as_secs_f64();
                }
            } else {
                if prof {
                    t_gr += t.elapsed().as_secs_f64();
                }
                let t = Instant::now();
                self.qsa_layer_dev(layer, pos)?;
                if prof {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    t_qsa += t.elapsed().as_secs_f64();
                }
            }
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            let mut trace_attn0 = 0f32;
            if fuse_ok {
                pending_write = true;
            } else {
                self.gr_write_dev()?;
            }
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if trace {
                self.bar()?;
                self.be
                    .copy_d2h_async(self.pinned_mixed as *mut u8, self.ws.block_out, 4)
                    .map_err(|e| format!("trace attn block_out: {e}"))?;
                self.be.sync_inner().map_err(|e| e.to_string())?;
                trace_attn0 = unsafe { *(self.pinned_mixed as *const f32) };
            }
            let t_gr2 = Instant::now();
            self.gr_read_dev(layer, true, fuse_ok && pending_write)?;
            pending_write = false;
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if prof {
                self.be.sync_inner().map_err(|e| e.to_string())?;
                t_gr += t_gr2.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            self.moe_layer_dev(layer)?;
            if fine && layer == 0 {
                fine_n = FINE.with(|c| c.replace(usize::MAX));
            }
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if prof {
                self.be.sync_inner().map_err(|e| e.to_string())?;
                t_moe += t.elapsed().as_secs_f64();
            }
            if fuse_ok {
                pending_write = true;
            } else {
                self.gr_write_dev()?;
            }
            if trace {
                self.bar()?;
                self.be
                    .copy_d2h_async(self.pinned_r as *mut u8, self.ws.r, hc_dim * 4)
                    .map_err(|e| format!("trace r: {e}"))?;
                self.be
                    .copy_d2h_async(self.pinned_mixed as *mut u8, self.ws.block_out, n * 4)
                    .map_err(|e| format!("trace block_out: {e}"))?;
                self.be.sync_inner().map_err(|e| e.to_string())?;
                let rr = unsafe { std::slice::from_raw_parts(self.pinned_r as *const f32, hc_dim) };
                let bo = unsafe { std::slice::from_raw_parts(self.pinned_mixed as *const f32, n) };
                let norm: f64 = rr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                eprintln!(
                    "[trace-gpu] L{layer} attn0={:.6} ffn0={:.6} r0={:.6} r1={:.6} |r|={:.4}",
                    trace_attn0, bo[0], rr[0], rr[1], norm
                );
            }
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
        }
        let t = Instant::now();
        self.gr_read_out_dev(fuse_ok && pending_write)?;
        self.enqueue_gemv(&self.head, self.ws.mixed, self.ws.logits)?;
        self.bar()?;
        if seg_ts { self.seq_mark(seq_idx)?; }
        seq_idx += 1;
        self.be
            .copy_d2h_async(self.pinned_logits as *mut u8, self.ws.logits, cfg.vocab_size * 4)
            .map_err(|e| format!("copy logits: {e}"))?;
        self.be
            .copy_d2h_async(self.pinned_r as *mut u8, self.ws.r, hc_dim * 4)
            .map_err(|e| format!("copy final r: {e}"))?;
        // P2: stage any experts admitted this token that have not been flushed yet.
        self.flush_staging()?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        self.stage_wait()?;
        if fine && fine_n > 1 {
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, FINE_BASE + fine_n) };
            let names = [
                "gr1.bar", "gr1.down", "gr1.bar2", "gr1.upmix", "gr1.bar3",
                "gdn.batch", "gdn.bar", "gdn.conv", "gdn.bar2", "gdn.step3", "gdn.bar3", "gdn.out", "gdn.bar4",
                "gr2.norm", "gr2.bar", "gr2.down", "gr2.bar2", "gr2.upmix", "gr2.bar3",
                "moe.batch1", "moe.bar", "moe.copy", "moe.sync", "moe.route", "moe.resolve", "moe.h2d",
                "moe.gu", "moe.bar2", "moe.act", "moe.bar3", "moe.down", "moe.cpu", "moe.bar4", "moe.combine", "moe.bar5",
            ];
            let mut line = String::from("[fine]");
            let mut tot = 0f64;
            for i in 0..(fine_n - 1).min(names.len() - 1) {
                let d = (ts[FINE_BASE + i + 1].wrapping_sub(ts[FINE_BASE + i])) as f64 * 0.0515;
                tot += d;
                line.push_str(&format!(" {}={:.1}", names[i], d));
            }
            eprintln!("{line} | total={:.1}us", tot);
        }
        let logits = unsafe { std::slice::from_raw_parts(self.pinned_logits as *const f32, cfg.vocab_size) }.to_vec();
        let r_final = unsafe { std::slice::from_raw_parts(self.pinned_r as *const f32, hc_dim) }.to_vec();
        t_head += t.elapsed().as_secs_f64();
        if seg {
            let n_slots = seq_idx;
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, n_slots) };
            let per = 6usize;
            let (mut g_gr1, mut g_grw1, mut g_gr2, mut g_moe, mut g_grw2) = (0f64, 0f64, 0f64, 0f64, 0f64);
            let (mut g_gdn, mut g_qsa) = (0f64, 0f64);
            for l in 0..cfg.n_layer {
                let b = 1 + l * per;
                let d = |i: usize| (ts[b + i] as f64 - ts[b + i - 1] as f64) * 0.0515;
                g_gr1 += d(0);
                if cfg.recurrent_layers[l] { g_gdn += d(1); } else { g_qsa += d(1); }
                g_grw1 += d(2);
                g_gr2 += d(3);
                g_moe += d(4);
                g_grw2 += d(5);
            }
            let total_us = (ts[n_slots - 1] as f64 - ts[0] as f64) * 0.0515;
            eprintln!(
                "[seg] pos={pos} gr1={:.1} gdn={:.1} qsa={:.1} grw1={:.1} gr2={:.1} moe={:.1} grw2={:.1} head={:.1} total={:.2}ms",
                g_gr1, g_gdn, g_qsa, g_grw1, g_gr2, g_moe, g_grw2,
                (ts[n_slots - 1] as f64 - ts[n_slots - 2] as f64) * 0.0515, total_us / 1000.0
            );
        }
        if prof {
            eprintln!(
                "[gpu-prof] pos={pos} ple={:.3} gr={:.3} gdn={:.3} qsa={:.3} moe={:.3} head={:.3} total={:.3} (wall {:.3})",
                t_ple,
                t_gr,
                t_gdn,
                t_qsa,
                t_moe,
                t_head,
                t_ple + t_gr + t_gdn + t_qsa + t_moe + t_head,
                t_all.elapsed().as_secs_f64()
            );
        }
        let _ = &t_all;
        if stats_on {
            let n_slots = seq_idx;
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, n_slots) };
            let per = 6usize;
            let mut segv = [0u64; 8];
            for l in 0..cfg.n_layer {
                let b = 1 + l * per;
                let d = |i: usize| (ts[b + i].wrapping_sub(ts[b + i - 1])) * 51500 / 1000; // 0.0515 us -> ns
                segv[0] += d(0);
                if cfg.recurrent_layers[l] { segv[1] += d(1); } else { segv[2] += d(1); }
                segv[3] += d(2);
                segv[4] += d(3);
                segv[5] += d(4);
                segv[6] += d(5);
            }
            segv[7] = ts[n_slots - 1].wrapping_sub(ts[n_slots - 2]) * 51500 / 1000;
            let token_ns = tok_start.elapsed().as_nanos() as u64;
            let (l1, b1) = self.be.launch_counters();
            let p = &self.perf;
            p.tokens.set(p.tokens.get() + 1);
            p.sum_hits.set(p.sum_hits.get() + p.tok_hits.get());
            p.sum_misses.set(p.sum_misses.get() + p.tok_misses.get());
            p.sum_miss_bytes.set(p.sum_miss_bytes.get() + p.tok_miss_bytes.get());
            p.sum_stage_ns.set(p.sum_stage_ns.get() + p.tok_stage_ns.get());
            p.sum_h2d_ns.set(p.sum_h2d_ns.get() + p.tok_h2d_ns.get());
            p.sum_cpu_ns.set(p.sum_cpu_ns.get() + p.tok_cpu_ns.get());
            p.sum_token_ns.set(p.sum_token_ns.get() + token_ns);
            for i in 0..8 {
                p.sum_seg_ns[i].set(p.sum_seg_ns[i].get() + segv[i]);
            }
            p.sum_launches.set(p.sum_launches.get() + (l1 - launch0));
            p.sum_barriers.set(p.sum_barriers.get() + (b1 - barrier0));
            let idx = p.token_index.get();
            p.token_index.set(idx + 1);
            if p.verbose {
                let tot = (p.tok_hits.get() + p.tok_misses.get()).max(1);
                eprintln!(
                    "[gpu-stats-t] tok={} token_ms={:.2} hits={}/{} miss_bytes={} stage_ms={:.3} h2d_ms={:.3} moe_ms={:.2} head_ms={:.2} launches={} barriers={}",
                    idx,
                    token_ns as f64 / 1e6,
                    p.tok_hits.get(),
                    p.tok_misses.get(),
                    p.tok_miss_bytes.get(),
                    p.tok_stage_ns.get() as f64 / 1e6,
                    p.tok_h2d_ns.get() as f64 / 1e6,
                    segv[5] as f64 / 1e6,
                    segv[7] as f64 / 1e6,
                    l1 - launch0,
                    b1 - barrier0,
                );
                let _ = tot;
            }
        }

        if !quiet && self.cpu_expert {
            let ntok = self.token_count.get() + 1;
            self.token_count.set(ntok);
            if ntok % 32 == 0 {
                let mut heat = self.heat.borrow_mut();
                for layer_heat in heat.iter_mut() {
                    for h in layer_heat.iter_mut() {
                        *h >>= 1;
                    }
                }
            }
        }
        s.tokens.push(token);
        s.pos = pos + 1;
        // gr_write already rounds every r element to bf16, same as the CPU reference tail.
        s.last_r = r_final;
        Ok(logits)
    }
}
